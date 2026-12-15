// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_OLAP_H
#define BAREMETAL_OLAP_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal columnar relational analytics and OLAP query engine
// across 10-core ARM64 NEON CPU, Metal GPU (MTLMathModeSafe), and zero-copy
// unified-memory concurrent GPU + CPU execution:
//   1. Vectorized multi-predicate filter and order-preserving stream compaction
//      (uint32_t and float32 columns, optional secondary predicate and byte
//      mask, dense matching row indices and/or gathered payload values).
//   2. Fused partitioned hash-aggregation (GROUP BY SUM/MIN/MAX/COUNT) over
//      dense [0, G) keys or arbitrary 32-bit keys (including 0x00000000 and
//      0xFFFFFFFF), with exact uint64_t count, exact int64_t / IEEE-754 double
//      sum, and exact min/max.
//   3. Exact equi-join (INNER, SEMI, and ANTI hash-join) over arbitrary 32-bit
//      keys supporting both unique PK-FK and duplicate many-to-many tables.
//   4. Single-pass zero-materialization fused filtered aggregation
//      (SELECT SUM/MIN/MAX/COUNT WHERE ...).

#define BM_OLAP_MAX_THREADS 16u

// Exact byte sizes written to count/summary buffers by composable _encode APIs:
//   - filter_{u32,f32}_encode count_buf:   uint32_t[1] (4 bytes)
//   - group_agg_encode        n_groups_buf: uint32_t[1] (4 bytes)
//   - hash_join_encode        count_buf:    uint64_t[1] (8 bytes)
//   - filter_agg_encode       out_buf:      bm_olap_agg_result (40 bytes)
#define BM_OLAP_FILTER_COUNT_BYTES 4u
#define BM_OLAP_GROUP_COUNT_BYTES 4u
#define BM_OLAP_JOIN_COUNT_BYTES 8u
#define BM_OLAP_AGG_RESULT_BYTES 40u

typedef enum bm_olap_mode {
    BM_OLAP_AUTO = 0,
    BM_OLAP_GPU = 1,
    BM_OLAP_CPU = 2,
    BM_OLAP_HETERO = 3
} bm_olap_mode;

typedef enum bm_olap_dtype {
    BM_OLAP_F32 = 0,
    BM_OLAP_I32 = 1,
    BM_OLAP_U32 = 2
} bm_olap_dtype;

typedef enum bm_olap_cmp {
    BM_OLAP_CMP_BETWEEN = 0, // lo <= x <= hi (inclusive)
    BM_OLAP_CMP_EQ = 1,      // x == lo
    BM_OLAP_CMP_NE = 2,      // x != lo
    BM_OLAP_CMP_LT = 3,      // x < lo
    BM_OLAP_CMP_LE = 4,      // x <= lo
    BM_OLAP_CMP_GT = 5,      // x > lo
    BM_OLAP_CMP_GE = 6       // x >= lo
} bm_olap_cmp;

typedef enum bm_olap_group_mode {
    BM_OLAP_GROUP_DENSE = 0, // keys in [0, num_groups); rows >= num_groups skipped
    BM_OLAP_GROUP_HASH = 1   // arbitrary uint32_t keys; output sorted ascending
} bm_olap_group_mode;

typedef enum bm_olap_join_kind {
    BM_OLAP_JOIN_INNER = 0, // matching (build_idx, probe_idx) pairs
    BM_OLAP_JOIN_SEMI = 1,  // probe_idx matching >= 1 build row (ascending)
    BM_OLAP_JOIN_ANTI = 2   // probe_idx matching 0 build rows (ascending)
} bm_olap_join_kind;

// ---------------------------------------------------------------------------
// 1. Vectorized Multi-Predicate Filter & Order-Preserving Stream Compaction
// ---------------------------------------------------------------------------
// Evaluates primary predicate on col[0..n), optionally ANDed with secondary
// predicate on col2[0..n) (when has_col2 != 0) and/or byte mask[0..n) != 0
// (when has_mask != 0). Writes matching row indices in strictly ascending
// input order [0..n) into out_idx (optional) and/or gathered col[idx] values
// into out_val (optional). At least one of out_idx or out_val must be non-NULL
// and sized for n elements.

typedef struct bm_olap_filter_u32_desc {
    uint32_t n;
    bm_olap_cmp cmp;
    uint32_t lo;
    uint32_t hi;
    uint32_t has_col2;
    bm_olap_cmp cmp2;
    uint32_t lo2;
    uint32_t hi2;
    uint32_t has_mask;
} bm_olap_filter_u32_desc;

typedef struct bm_olap_filter_f32_desc {
    uint32_t n;
    bm_olap_cmp cmp;
    float lo;
    float hi;
    uint32_t has_col2;
    bm_olap_cmp cmp2;
    float lo2;
    float hi2;
    uint32_t has_mask;
} bm_olap_filter_f32_desc;

typedef struct bm_olap_filter_info {
    uint32_t count;     // total matching rows written
    uint32_t gpu_count; // matches produced by GPU partition (0 on CPU-only)
    uint32_t cpu_count; // matches produced by CPU partition (0 on GPU-only)
} bm_olap_filter_info;

bm_status bm_olap_filter_u32_desc_check(const bm_olap_filter_u32_desc *desc);
bm_status bm_olap_filter_f32_desc_check(const bm_olap_filter_f32_desc *desc);

// ---------------------------------------------------------------------------
// 2. Fused Partitioned Hash-Aggregation (GROUP BY SUM/MIN/MAX/COUNT)
// ---------------------------------------------------------------------------
// Groups n rows by uint32_t keys[i] and aggregates payload values val[i]
// (float for BM_OLAP_F32, int32_t for BM_OLAP_I32):
//   - BM_OLAP_GROUP_DENSE: outputs indexed directly by 0 .. num_groups - 1.
//     Empty groups receive count=0, sum=0, min=+INF/INT32_MAX,
//     max=-INF/INT32_MIN. out_keys is optional (writes 0..num_groups-1 if set).
//   - BM_OLAP_GROUP_HASH: arbitrary uint32_t keys (including 0x00000000 and
//     0xFFFFFFFF). out_keys is required and receives distinct keys in strictly
//     ascending uint32_t order. num_groups is the output capacity; if distinct
//     keys exceed num_groups, out_num_groups receives the true distinct count
//     and blocking calls return BM_ERR_RANGE (encode calls cap writes safely).
//
// Output types:
//   - out_keys:  uint32_t[num_groups]
//   - out_count: uint64_t[num_groups] (optional)
//   - out_sum:   double[num_groups] for F32, int64_t[num_groups] for I32 (opt)
//   - out_min:   float[num_groups]  for F32, int32_t[num_groups] for I32 (opt)
//   - out_max:   float[num_groups]  for F32, int32_t[num_groups] for I32 (opt)
// At least one of out_count, out_sum, out_min, out_max must be non-NULL.

typedef struct bm_olap_group_desc {
    uint32_t n;
    uint32_t num_groups;
    bm_olap_group_mode mode;
    bm_olap_dtype val_dtype; // BM_OLAP_F32 or BM_OLAP_I32
} bm_olap_group_desc;

bm_status bm_olap_group_desc_check(const bm_olap_group_desc *desc);

// ---------------------------------------------------------------------------
// 3. Exact Equi-Join (INNER / SEMI / ANTI Partitioned Hash-Join)
// ---------------------------------------------------------------------------
// Builds a hash index over build_keys[0..n_build) and probes with
// probe_keys[0..n_probe). Supports all 2^32 uint32_t keys (including
// 0x00000000 and 0xFFFFFFFF), empty build tables (n_build == 0), unique
// PK-FK keys, and arbitrary duplicate many-to-many keys.
//
//   - INNER: requires out_build_idx[out_cap] and out_probe_idx[out_cap].
//     Emits all exact matching (build_idx, probe_idx) pairs (multiset-exact
//     against a sorted-merge join; pair order is deterministic per execution
//     path).
//   - SEMI / ANTI: requires out_probe_idx[out_cap]; out_build_idx ignored.
//     Emits matching / non-matching probe indices in ascending probe_idx order.
//
// If total matches exceed out_cap, out_count receives the true total match
// count, writes never exceed out_cap, and blocking calls return BM_ERR_RANGE.

typedef struct bm_olap_join_desc {
    uint32_t n_build;
    uint32_t n_probe;
    uint32_t out_cap;
    bm_olap_join_kind kind;
} bm_olap_join_desc;

bm_status bm_olap_join_desc_check(const bm_olap_join_desc *desc);

// ---------------------------------------------------------------------------
// 4. Single-Pass Fused Filtered Aggregation (SELECT SUM/MIN/MAX/COUNT WHERE)
// ---------------------------------------------------------------------------
// Evaluates predicate on col_a (pred_dtype: F32 or U32), optionally ANDed with
// predicate on col_b (same pred_dtype, when has_col_b != 0), and aggregates
// payload val (val_dtype: F32 or I32) in one streaming pass with zero
// intermediate index/bitmask materialization. If val is NULL, pred_dtype and
// val_dtype must both be BM_OLAP_F32 and col_a is aggregated directly.

typedef struct bm_olap_filter_agg_desc {
    uint32_t n;
    bm_olap_dtype pred_dtype; // BM_OLAP_F32 or BM_OLAP_U32
    bm_olap_dtype val_dtype;  // BM_OLAP_F32 or BM_OLAP_I32
    bm_olap_cmp cmp_a;
    float lo_a_f32;
    float hi_a_f32;
    uint32_t lo_a_u32;
    uint32_t hi_a_u32;
    uint32_t has_col_b;
    bm_olap_cmp cmp_b;
    float lo_b_f32;
    float hi_b_f32;
    uint32_t lo_b_u32;
    uint32_t hi_b_u32;
} bm_olap_filter_agg_desc;

typedef struct bm_olap_agg_result {
    uint64_t count;
    double sum_f64;
    int64_t sum_i64;
    float min_f32;
    float max_f32;
    int32_t min_i32;
    int32_t max_i32;
} bm_olap_agg_result;

bm_status bm_olap_filter_agg_desc_check(const bm_olap_filter_agg_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core ARM64 NEON)
// threads == 0 selects automatic sizing; threads > BM_OLAP_MAX_THREADS returns
// BM_ERR_RANGE. Safe for concurrent callers.
// ---------------------------------------------------------------------------

bm_status bm_cpu_olap_filter_u32(const bm_olap_filter_u32_desc *desc,
                                 const uint32_t *col, const uint32_t *col2,
                                 const uint8_t *mask, uint32_t *out_idx,
                                 uint32_t *out_val,
                                 bm_olap_filter_info *info_out,
                                 uint32_t threads);

bm_status bm_cpu_olap_filter_f32(const bm_olap_filter_f32_desc *desc,
                                 const float *col, const float *col2,
                                 const uint8_t *mask, uint32_t *out_idx,
                                 float *out_val, bm_olap_filter_info *info_out,
                                 uint32_t threads);

bm_status bm_cpu_olap_group_agg(const bm_olap_group_desc *desc,
                                const uint32_t *keys, const void *val,
                                uint32_t *out_keys, uint64_t *out_count,
                                void *out_sum, void *out_min, void *out_max,
                                uint32_t *out_num_groups, uint32_t threads);

bm_status bm_cpu_olap_hash_join(const bm_olap_join_desc *desc,
                                const uint32_t *build_keys,
                                const uint32_t *probe_keys,
                                uint32_t *out_build_idx,
                                uint32_t *out_probe_idx, uint64_t *out_count,
                                uint32_t threads);

bm_status bm_cpu_olap_filter_agg(const bm_olap_filter_agg_desc *desc,
                                 const void *col_a, const void *col_b,
                                 const void *val, bm_olap_agg_result *out,
                                 uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) OLAP Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_olap bm_gpu_olap;

// Creates a thread-safe Metal GPU and whole-machine OLAP engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device (else BM_ERR_ARG). Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_olap_create(void *device, void *queue, bm_olap_mode mode,
                             bm_gpu_olap **out, char *message,
                             size_t message_size);

// Releases all Metal resources and scratch pools owned by eng. Accepts NULL.
void bm_gpu_olap_free(bm_gpu_olap *eng);

// Configures the GPU work fraction for BM_OLAP_HETERO: gpu_frac in
// (0.0f, 1.0f) pins the split ratio, gpu_frac == 0.0f restores automatic
// adaptive balancing, and any non-finite or out-of-range value returns
// BM_ERR_ARG.
bm_status bm_gpu_olap_set_split(bm_gpu_olap *eng, float gpu_frac);

// Composable single-command-buffer GPU encoders (zero host waits). Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (8-byte-aligned for 64-bit count/sum/agg buffers). Recycle
// temporary scratch via a per-slot MTLSharedEvent pool.

bm_status bm_gpu_olap_filter_u32_encode(
    bm_gpu_olap *eng, void *command_buffer, const bm_olap_filter_u32_desc *desc,
    void *col_buf, size_t col_off, void *col2_buf, size_t col2_off,
    void *mask_buf, size_t mask_off, void *out_idx_buf, size_t out_idx_off,
    void *out_val_buf, size_t out_val_off, void *count_buf, size_t count_off);

bm_status bm_gpu_olap_filter_f32_encode(
    bm_gpu_olap *eng, void *command_buffer, const bm_olap_filter_f32_desc *desc,
    void *col_buf, size_t col_off, void *col2_buf, size_t col2_off,
    void *mask_buf, size_t mask_off, void *out_idx_buf, size_t out_idx_off,
    void *out_val_buf, size_t out_val_off, void *count_buf, size_t count_off);

bm_status bm_gpu_olap_group_agg_encode(
    bm_gpu_olap *eng, void *command_buffer, const bm_olap_group_desc *desc,
    void *keys_buf, size_t keys_off, void *val_buf, size_t val_off,
    void *out_keys_buf, size_t out_keys_off, void *out_count_buf,
    size_t out_count_off, void *out_sum_buf, size_t out_sum_off,
    void *out_min_buf, size_t out_min_off, void *out_max_buf,
    size_t out_max_off, void *n_groups_buf, size_t n_groups_off);

bm_status bm_gpu_olap_hash_join_encode(
    bm_gpu_olap *eng, void *command_buffer, const bm_olap_join_desc *desc,
    void *build_keys_buf, size_t build_keys_off, void *probe_keys_buf,
    size_t probe_keys_off, void *out_build_buf, size_t out_build_off,
    void *out_probe_buf, size_t out_probe_off, void *count_buf,
    size_t count_off);

bm_status bm_gpu_olap_filter_agg_encode(
    bm_gpu_olap *eng, void *command_buffer,
    const bm_olap_filter_agg_desc *desc, void *col_a_buf, size_t col_a_off,
    void *col_b_buf, size_t col_b_off, void *val_buf, size_t val_off,
    void *out_buf, size_t out_off);

// Blocking execution APIs honoring the mode chosen at bm_gpu_olap_create.
// Strictly reject MTLStorageModePrivate buffers (BM_ERR_ARG) on every active
// buffer slot when mode is BM_OLAP_CPU or BM_OLAP_HETERO; BM_OLAP_AUTO routes
// private buffers to GPU. Safe for concurrent callers sharing eng.
// When gpu_ns_out is non-NULL and GPU execution occurred, writes pure GPU
// timestamp duration in nanoseconds (0.0 on pure CPU runs).

bm_status bm_gpu_olap_filter_u32(bm_gpu_olap *eng,
                                 const bm_olap_filter_u32_desc *desc,
                                 void *col_buf, void *col2_buf, void *mask_buf,
                                 void *out_idx_buf, void *out_val_buf,
                                 bm_olap_filter_info *info_out,
                                 double *gpu_ns_out);

bm_status bm_gpu_olap_filter_f32(bm_gpu_olap *eng,
                                 const bm_olap_filter_f32_desc *desc,
                                 void *col_buf, void *col2_buf, void *mask_buf,
                                 void *out_idx_buf, void *out_val_buf,
                                 bm_olap_filter_info *info_out,
                                 double *gpu_ns_out);

bm_status bm_gpu_olap_group_agg(bm_gpu_olap *eng,
                                const bm_olap_group_desc *desc, void *keys_buf,
                                void *val_buf, void *out_keys_buf,
                                void *out_count_buf, void *out_sum_buf,
                                void *out_min_buf, void *out_max_buf,
                                uint32_t *out_num_groups, double *gpu_ns_out);

bm_status bm_gpu_olap_hash_join(bm_gpu_olap *eng, const bm_olap_join_desc *desc,
                                void *build_keys_buf, void *probe_keys_buf,
                                void *out_build_buf, void *out_probe_buf,
                                uint64_t *out_count, double *gpu_ns_out);

bm_status bm_gpu_olap_filter_agg(bm_gpu_olap *eng,
                                 const bm_olap_filter_agg_desc *desc,
                                 void *col_a_buf, void *col_b_buf,
                                 void *val_buf, bm_olap_agg_result *out,
                                 double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
