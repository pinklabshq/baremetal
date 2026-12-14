// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_KNN_H
#define BAREMETAL_KNN_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Exact zero-materialization dense vector similarity search (Top-K KNN) for
// FP32 and FP16 embeddings across multi-threaded ARM64 NEON + dual-SME2 CPU,
// Metal GPU, and whole-machine unified-memory execution.
//
// Numerical and determinism contracts:
//   - Strict float32 accumulation on every FP16 and FP32 path (MTLMathModeSafe
//     on Metal GPU; widening FP16->FP32 FMOPA on SME2; never 16-bit sums).
//   - BM_KNN_IP: score(q, d) = sum_t q_t * d_t; highest-K wins, sorted
//     descending by score.
//   - BM_KNN_COSINE: score(q, d) = (q . d) / (||q||_2 * ||d||_2); highest-K
//     wins, sorted descending by score. Zero-norm vectors yield 0.0 (never
//     NaN).
//   - BM_KNN_L2: dist(q, d) = sum_t (q_t - d_t)^2 >= 0.0; lowest-K wins,
//     sorted ascending by squared distance. Exact duplicates yield 0.0f and
//     never go negative; near-cancellation queries refine/fall back to direct
//     difference-of-squares summation.
//   - Tie-breaking: equal scores always break ties by lowest database index
//     first across CPU, GPU, and whole-machine execution.
//   - Output scores are always float32 [m, topk] and indices uint32_t [m, topk]
//     with unique indices in [0, db_count).

#define BM_KNN_MAX_TOPK 128u

typedef enum bm_knn_metric {
    BM_KNN_IP = 0,
    BM_KNN_COSINE = 1,
    BM_KNN_L2 = 2
} bm_knn_metric;

typedef enum bm_knn_dtype {
    BM_KNN_F32 = 0,
    BM_KNN_F16 = 1
} bm_knn_dtype;

typedef enum bm_knn_mode {
    BM_KNN_AUTO = 0,
    BM_KNN_GPU = 1,
    BM_KNN_CPU = 2,
    BM_KNN_HETERO = 3
} bm_knn_mode;

typedef struct bm_knn_desc {
    bm_knn_metric metric;
    bm_knn_dtype dtype;
    uint32_t dim;      // vector dimension D >= 1
    uint32_t db_count; // database vector count N >= 1
    uint32_t topk;     // default top-K, 1 <= topk <= min(128, db_count)
} bm_knn_desc;

// Validates desc: non-NULL, valid metric and dtype enums, dim >= 1,
// db_count >= 1, 1 <= topk <= BM_KNN_MAX_TOPK, topk <= db_count, and
// overflow-free database byte length. Returns BM_OK or BM_ERR_ARG.
bm_status bm_knn_desc_check(const bm_knn_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core NEON streaming + Dual-SME2 FMOPA fused Top-K)
// ---------------------------------------------------------------------------

typedef struct bm_cpu_knn bm_cpu_knn;

// Creates a CPU KNN index over row-major database db [desc->db_count,
// desc->dim] (float for BM_KNN_F32, IEEE-754 binary16 encoded as uint16_t for
// BM_KNN_F16). Copies db and precomputes database norms once so repeated
// searches incur zero norm overhead and caller buffers need not outlive create.
// threads == 0 selects automatically; threads > BM_SME_MAX_THREADS returns
// BM_ERR_RANGE. Leaves *out untouched on failure.
bm_status bm_cpu_knn_create(const bm_knn_desc *desc, const void *db,
                            uint32_t threads, bm_cpu_knn **out);

// Releases all resources owned by idx. Accepts NULL.
void bm_cpu_knn_free(bm_cpu_knn *idx);

// Searches all database vectors [0, db_count) for m row-major queries [m, dim].
// Writes topk float32 scores and topk uint32_t indices per query, sorted
// best-first with lowest-index tie-breaking. Requires m >= 1,
// 1 <= topk <= min(BM_KNN_MAX_TOPK, db_count), and non-overlapping output
// buffers. Safe for concurrent calls sharing idx.
bm_status bm_cpu_knn_search(bm_cpu_knn *idx, uint32_t m, const void *queries,
                            uint32_t topk, float *scores_out,
                            uint32_t *indices_out);

// Searches the contiguous database slice [db_start, db_start + db_count) and
// writes global indices in [db_start, db_start + db_count). Never touches
// outputs outside [0, m * topk). Requires db_count >= 1,
// db_start + db_count <= idx->db_count, and 1 <= topk <= min(128, db_count).
bm_status bm_cpu_knn_search_range(bm_cpu_knn *idx, uint32_t m,
                                  const void *queries, uint32_t db_start,
                                  uint32_t db_count, uint32_t topk,
                                  float *scores_out, uint32_t *indices_out);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + Dual-SME2 CPU) KNN Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_knn bm_gpu_knn;

// Creates a Metal GPU and whole-machine KNN index over row-major db
// [db_count, dim], precomputing database norms into a Private GPU buffer once.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_knn_create(void *device, void *queue,
                            const bm_knn_desc *desc, const void *db,
                            bm_gpu_knn **out, char *message,
                            size_t message_size);

// Releases all Metal resources, scratch buffers, and paired CPU index owned by
// idx. Accepts NULL.
void bm_gpu_knn_free(bm_gpu_knn *idx);

// Precompiles Metal compute pipelines, allocates private GPU scratch, and
// initializes the paired CPU index as needed for mode.
bm_status bm_gpu_knn_prepare(bm_gpu_knn *idx, bm_knn_mode mode, char *message,
                             size_t message_size);

// Appends all Metal search and merge passes onto command_buffer with zero host
// waits. Accepts MTLStorageModePrivate and MTLStorageModeShared buffers with
// 4-byte-aligned byte offsets q_off, scores_off, and indices_off. Rejects
// undersized or overlapping buffer ranges with BM_ERR_ARG.
bm_status bm_gpu_knn_encode(bm_gpu_knn *idx, void *command_buffer, uint32_t m,
                            void *q_buf, size_t q_off, uint32_t topk,
                            void *scores_buf, size_t scores_off,
                            void *indices_buf, size_t indices_off);

// Executes search in mode (AUTO, GPU, CPU, or HETERO). Strictly rejects
// MTLStorageModePrivate buffers (BM_ERR_ARG) on every active buffer slot
// (q_buf, scores_buf, indices_buf) when mode is BM_KNN_CPU or BM_KNN_HETERO;
// BM_KNN_AUTO falls back to GPU for private buffers. Safe for concurrent calls
// sharing idx. When gpu_ns_out is non-NULL and GPU execution occurred, writes
// GPU timestamp duration in nanoseconds (0.0 on pure CPU runs).
bm_status bm_gpu_knn_search(bm_gpu_knn *idx, uint32_t m, void *q_buf,
                            uint32_t topk, void *scores_buf, void *indices_buf,
                            bm_knn_mode mode, double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
