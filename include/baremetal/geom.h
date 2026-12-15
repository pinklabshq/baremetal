// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GEOM_H
#define BAREMETAL_GEOM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal 3D computational geometry, Karras 2012 Morton-code
// LBVH spatial acceleration, watertight Moller-Trumbore ray-triangle tracing,
// exact 3D point-cloud nearest-neighbor and ball-radius search, and fused
// rigid 3D Kabsch ICP registration across 10-core normal-mode ARM64 NEON CPU,
// Metal GPU (MTLMathModeSafe), and zero-copy unified-memory concurrent
// GPU + CPU execution.

#define BM_GEOM_MAX_THREADS 16u
#define BM_GEOM_MAX_LEAF_SIZE 16u
#define BM_GEOM_MAX_PRIMS 67108863u
#define BM_GEOM_INVALID_IDX 0xFFFFFFFFu

// Execution placement for bm_gpu_geom.
typedef enum bm_geom_mode {
    BM_GEOM_AUTO = 0,
    BM_GEOM_GPU = 1,
    BM_GEOM_CPU = 2,
    BM_GEOM_HETERO = 3
} bm_geom_mode;

// Primitive geometry layout stored in a BVH or query buffer.
typedef enum bm_geom_prim_kind {
    BM_GEOM_PRIM_TRIS = 0,         // packed bm_geom_tri[n_prims] (36 B/tri)
    BM_GEOM_PRIM_INDEXED_TRIS = 1, // float vertices + uint32_t indices[3*T]
    BM_GEOM_PRIM_POINTS_F3 = 2,    // packed float[n_prims * 3] (12 B/pt)
    BM_GEOM_PRIM_POINTS_F4 = 3     // packed bm_geom_vec4f[n_prims] (16 B/pt)
} bm_geom_prim_kind;

// Execution flags for bm_geom_ray_params.flags.
enum {
    // Reject triangles whose geometric normal faces away from the ray
    // (det <= 0). Default 0 performs double-sided intersection.
    BM_GEOM_RAY_BACKFACE_CULL = 1u << 0
};

// Execution flags for bm_geom_icp_params.flags.
enum {
    // Execute exactly max_iters ICP updates without early tolerance stop.
    BM_GEOM_ICP_FIXED_ITERS = 1u << 0,
    // Source point cloud is packed as bm_geom_vec4f[n_src] (xyz used, w
    // ignored) instead of float[n_src * 3].
    BM_GEOM_ICP_SRC_F4 = 1u << 1
};

// 12-byte packed 3D float vector.
typedef struct bm_geom_vec3f {
    float x;
    float y;
    float z;
} bm_geom_vec3f;

// 16-byte packed 4D float vector (xyz coordinates, w padding/metadata).
typedef struct bm_geom_vec4f {
    float x;
    float y;
    float z;
    float w;
} bm_geom_vec4f;

// 36-byte packed triangle with three 3D vertices.
typedef struct bm_geom_tri {
    float v0[3];
    float v1[3];
    float v2[3];
} bm_geom_tri;

// 32-byte 16B-aligned ray: R(t) = origin + t * dir for t in [t_min, t_max].
typedef struct bm_geom_ray {
    float origin[3];
    float t_min;
    float dir[3];
    float t_max;
} bm_geom_ray;

// 16-byte closest-hit ray-triangle result.
// On miss: tri_idx == BM_GEOM_INVALID_IDX, t == ray.t_max, u == 0, v == 0.
// On hit: lowest t (breaking exact ties by lowest original tri_idx), with
// barycentric coordinates (1 - u - v, u, v) over (v0, v1, v2).
typedef struct bm_geom_hit {
    float t;
    float u;
    float v;
    uint32_t tri_idx;
} bm_geom_hit;

// Axis-aligned 3D bounding box.
typedef struct bm_geom_aabb {
    float bmin[3];
    float bmax[3];
} bm_geom_aabb;

// LBVH build descriptor.
//   - n_prims must be in [1, BM_GEOM_MAX_PRIMS].
//   - For BM_GEOM_PRIM_INDEXED_TRIS: n_vertices >= 3 and vertex_stride in
//     {0, 3, 4} (0 selects 3 floats per vertex).
//   - leaf_size == 0 selects defaults (2 for triangles, 4 for points);
//     explicit values must be in [1, BM_GEOM_MAX_LEAF_SIZE].
//   - threads == 0 selects all performance cores; > BM_GEOM_MAX_THREADS
//     returns BM_ERR_RANGE.
typedef struct bm_geom_bvh_desc {
    bm_geom_prim_kind kind;
    uint32_t n_prims;
    uint32_t n_vertices;
    uint32_t vertex_stride;
    uint32_t leaf_size;
    uint32_t threads;
} bm_geom_bvh_desc;

// Per-call ray traversal controls. NULL selects defaults (threads = 0,
// flags = 0).
typedef struct bm_geom_ray_params {
    uint32_t threads;
    uint32_t flags;
} bm_geom_ray_params;

// Per-call point-cloud search controls. NULL selects defaults (threads = 0,
// flags = 0).
typedef struct bm_geom_query_params {
    uint32_t threads;
    uint32_t flags;
} bm_geom_query_params;

// Per-call rigid ICP controls. NULL selects defaults (max_iters = 10 for fit
// or 1 for step, max_dist = 0.0f disabled, tol = 1e-6, threads = 0,
// flags = 0).
typedef struct bm_geom_icp_params {
    uint32_t max_iters;
    float max_dist;
    double tol;
    uint32_t threads;
    uint32_t flags;
} bm_geom_icp_params;

// Optional diagnostics returned by BVH build/refit and traversal calls when
// info != NULL. Pass NULL on hot GPU paths to keep steady-state shared-event
// waits without timestamp readbacks.
typedef struct bm_geom_info {
    double gpu_ns;
    uint32_t n_prims;
    uint32_t n_nodes;
    uint32_t leaf_size;
    uint32_t pad;
    bm_geom_aabb root_aabb;
} bm_geom_info;

// Rigid ICP output transform and diagnostics.
// Aligns source points p to target points q via p_aligned = R * p + t, where
// R is stored row-major and strictly enforces proper rotation det(R) == +1.
typedef struct bm_geom_icp_info {
    float R[9];
    float t[3];
    double rmse;
    uint32_t inliers;
    uint32_t iters;
    int converged;
    double gpu_ns;
} bm_geom_icp_info;

// Descriptor and parameter validators. Parameter validators accept NULL.
bm_status bm_geom_bvh_desc_check(const bm_geom_bvh_desc *desc);
bm_status bm_geom_ray_params_check(const bm_geom_ray_params *params);
bm_status bm_geom_query_params_check(const bm_geom_query_params *params);
bm_status bm_geom_icp_params_check(const bm_geom_icp_params *params);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// ---------------------------------------------------------------------------

typedef struct bm_cpu_geom_bvh bm_cpu_geom_bvh;

// Builds a parallel Karras 2012 30-bit Morton-code LBVH over triangles or 3D
// points. Caller buffers need not outlive creation. Leaves *out untouched on
// failure.
bm_status bm_cpu_geom_bvh_create(const bm_geom_bvh_desc *desc,
                                 const void *geom_data,
                                 const uint32_t *indices,
                                 bm_cpu_geom_bvh **out, bm_geom_info *info);

// Updates primitive geometry and refits all BVH node AABBs in place while
// preserving the Morton tree topology. Not safe concurrently with queries on
// the same bvh handle.
bm_status bm_cpu_geom_bvh_refit(bm_cpu_geom_bvh *bvh, const void *geom_data,
                                const uint32_t *indices, bm_geom_info *info);

// Releases a CPU BVH handle. NULL is a no-op.
void bm_cpu_geom_bvh_free(bm_cpu_geom_bvh *bvh);

// Exact watertight Moller-Trumbore closest-hit ray-triangle traversal over a
// triangle BVH. Deterministic lowest-t and lowest-tri_idx tie-breaking.
// Thread-safe across concurrent callers sharing the same immutable bvh.
bm_status bm_cpu_geom_raycast(const bm_cpu_geom_bvh *bvh, uint32_t n_rays,
                              const bm_geom_ray *rays, bm_geom_hit *hits,
                              const bm_geom_ray_params *params,
                              bm_geom_info *info);

// Exact watertight Moller-Trumbore any-hit occlusion traversal over a triangle
// BVH. Writes 1 to hit_mask[r] if any triangle intersects [t_min, t_max], else
// 0. Thread-safe across concurrent callers sharing the same immutable bvh.
bm_status bm_cpu_geom_anyhit(const bm_cpu_geom_bvh *bvh, uint32_t n_rays,
                             const bm_geom_ray *rays, uint32_t *hit_mask,
                             const bm_geom_ray_params *params,
                             bm_geom_info *info);

// Exact 3D Euclidean 1-NN search over a point-cloud BVH. Writes original
// target point index to best_idx[q] (breaking exact distance ties by lowest
// target index) and optional squared distance to best_dist_sq[q] (may be
// NULL). query_kind must be BM_GEOM_PRIM_POINTS_F3 or BM_GEOM_PRIM_POINTS_F4.
// Thread-safe across concurrent callers sharing the same immutable bvh.
bm_status bm_cpu_geom_point_nn(const bm_cpu_geom_bvh *bvh, uint32_t n_queries,
                               const void *queries,
                               bm_geom_prim_kind query_kind, uint32_t *best_idx,
                               float *best_dist_sq,
                               const bm_geom_query_params *params,
                               bm_geom_info *info);

// Exact 3D Euclidean ball-radius neighbor count over a point-cloud BVH.
// Writes the exact count of target points p with ||p - q||_2 <= radius to
// counts[q]. Requires finite radius >= 0.0f. Thread-safe across concurrent
// callers sharing the same immutable bvh.
bm_status bm_cpu_geom_radius_count(const bm_cpu_geom_bvh *bvh,
                                   uint32_t n_queries, const void *queries,
                                   bm_geom_prim_kind query_kind, float radius,
                                   uint32_t *counts,
                                   const bm_geom_query_params *params,
                                   bm_geom_info *info);

// Single-iteration rigid 3D ICP correspondence + float64 Kabsch SVD step
// aligning src_points[n_src] to target_bvh. r_init (9 floats, row-major) and
// t_init (3 floats) may be NULL for identity initialization. Enforces proper
// rotation det(R) == +1. Thread-safe.
bm_status bm_cpu_geom_icp_step(const bm_cpu_geom_bvh *target_bvh,
                               uint32_t n_src, const void *src_points,
                               const float *r_init, const float *t_init,
                               const bm_geom_icp_params *params,
                               bm_geom_icp_info *out);

// Multi-iteration rigid 3D ICP registration aligning src_points[n_src] to
// target_bvh up to max_iters (or tolerance convergence). Enforces proper
// rotation det(R) == +1. Thread-safe.
bm_status bm_cpu_geom_icp_fit(const bm_cpu_geom_bvh *target_bvh, uint32_t n_src,
                              const void *src_points, const float *r_init,
                              const float *t_init,
                              const bm_geom_icp_params *params,
                              bm_geom_icp_info *out);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Geometry Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_geom bm_gpu_geom;
typedef struct bm_gpu_geom_bvh bm_gpu_geom_bvh;

// Creates a thread-safe Metal GPU / whole-machine 3D geometry context. Either
// or both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_geom_create(void *device, void *queue, bm_geom_mode mode,
                             bm_gpu_geom **out, char *message,
                             size_t message_size);

// Releases all resources owned by ctx. NULL is a no-op.
void bm_gpu_geom_free(bm_gpu_geom *ctx);

// Overrides the GPU query fraction in (0, 1] for BM_GEOM_HETERO splits, or
// restores automatic adaptive calibration when gpu_frac <= 0.0f.
bm_status bm_gpu_geom_set_split(bm_gpu_geom *ctx, float gpu_frac);

// Builds a Karras 2012 30-bit Morton-code LBVH from Metal buffers honoring
// ctx's configured mode:
//   - BM_GEOM_GPU: builds immutable MTLStorageModePrivate GPU BVH on GPU
//     (accepts private or shared input buffers).
//   - BM_GEOM_CPU: builds CPU BVH (rejects MTLStorageModePrivate with
//     BM_ERR_ARG).
//   - BM_GEOM_HETERO: builds both private GPU BVH and paired CPU BVH (rejects
//     MTLStorageModePrivate with BM_ERR_ARG).
//   - BM_GEOM_AUTO: builds both for shared inputs, or GPU-only for private
//     inputs.
bm_status bm_gpu_geom_bvh_create(bm_gpu_geom *ctx, const bm_geom_bvh_desc *desc,
                                 void *geom_buf, void *indices_buf,
                                 bm_gpu_geom_bvh **out, bm_geom_info *info);

// Re-runs a complete end-to-end LBVH build (bounds, Morton codes, radix sort,
// Karras topology, primitive gather, and bottom-up AABB refit) into an
// existing bvh of matching descriptor without reallocating destination buffers.
bm_status bm_gpu_geom_bvh_rebuild(bm_gpu_geom *ctx, bm_gpu_geom_bvh *bvh,
                                  void *geom_buf, void *indices_buf,
                                  bm_geom_info *info);

// Refits primitive geometry and all AABBs in place while preserving Morton
// topology. Strictly rejects MTLStorageModePrivate under CPU and HETERO.
bm_status bm_gpu_geom_bvh_refit(bm_gpu_geom *ctx, bm_gpu_geom_bvh *bvh,
                                void *geom_buf, void *indices_buf,
                                bm_geom_info *info);

// Releases a GPU/hetero BVH handle. NULL is a no-op.
void bm_gpu_geom_bvh_free(bm_gpu_geom_bvh *bvh);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with element-aligned
// byte offsets (4-byte aligned for floats/uint32, 16-byte aligned for
// bm_geom_ray, bm_geom_hit, and bm_geom_vec4f). Recycle temporary scratch via
// a per-slot MTLSharedEvent pool with zero completion handlers.
bm_status bm_gpu_geom_bvh_refit_encode(bm_gpu_geom *ctx, void *cb,
                                       bm_gpu_geom_bvh *bvh, void *geom_buf,
                                       size_t geom_off, void *indices_buf,
                                       size_t indices_off);

bm_status bm_gpu_geom_raycast_encode(bm_gpu_geom *ctx, void *cb,
                                     const bm_gpu_geom_bvh *bvh,
                                     uint32_t n_rays, void *rays_buf,
                                     size_t rays_off, void *hits_buf,
                                     size_t hits_off,
                                     const bm_geom_ray_params *params);

bm_status bm_gpu_geom_anyhit_encode(bm_gpu_geom *ctx, void *cb,
                                    const bm_gpu_geom_bvh *bvh, uint32_t n_rays,
                                    void *rays_buf, size_t rays_off,
                                    void *hit_mask_buf, size_t hit_mask_off,
                                    const bm_geom_ray_params *params);

bm_status bm_gpu_geom_point_nn_encode(
    bm_gpu_geom *ctx, void *cb, const bm_gpu_geom_bvh *bvh, uint32_t n_queries,
    void *queries_buf, size_t queries_off, bm_geom_prim_kind query_kind,
    void *best_idx_buf, size_t best_idx_off, void *best_dist_sq_buf,
    size_t best_dist_sq_off, const bm_geom_query_params *params);

bm_status bm_gpu_geom_radius_count_encode(
    bm_gpu_geom *ctx, void *cb, const bm_gpu_geom_bvh *bvh, uint32_t n_queries,
    void *queries_buf, size_t queries_off, bm_geom_prim_kind query_kind,
    float radius, void *counts_buf, size_t counts_off,
    const bm_geom_query_params *params);

// Synchronous operations honoring ctx's configured bm_geom_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_GEOM_CPU and BM_GEOM_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_GEOM_GPU and BM_GEOM_AUTO (routing to
// GPU). Passing info == NULL uses steady-state MTLSharedEvent spin waits after
// initial hetero calibration. Thread-safe across concurrent callers.
bm_status bm_gpu_geom_raycast(bm_gpu_geom *ctx, const bm_gpu_geom_bvh *bvh,
                              uint32_t n_rays, void *rays_buf, void *hits_buf,
                              const bm_geom_ray_params *params,
                              bm_geom_info *info);

bm_status bm_gpu_geom_anyhit(bm_gpu_geom *ctx, const bm_gpu_geom_bvh *bvh,
                             uint32_t n_rays, void *rays_buf,
                             void *hit_mask_buf,
                             const bm_geom_ray_params *params,
                             bm_geom_info *info);

bm_status bm_gpu_geom_point_nn(bm_gpu_geom *ctx, const bm_gpu_geom_bvh *bvh,
                               uint32_t n_queries, void *queries_buf,
                               bm_geom_prim_kind query_kind, void *best_idx_buf,
                               void *best_dist_sq_buf,
                               const bm_geom_query_params *params,
                               bm_geom_info *info);

bm_status bm_gpu_geom_radius_count(bm_gpu_geom *ctx, const bm_gpu_geom_bvh *bvh,
                                   uint32_t n_queries, void *queries_buf,
                                   bm_geom_prim_kind query_kind, float radius,
                                   void *counts_buf,
                                   const bm_geom_query_params *params,
                                   bm_geom_info *info);

bm_status bm_gpu_geom_icp_step(bm_gpu_geom *ctx,
                               const bm_gpu_geom_bvh *target_bvh,
                               uint32_t n_src, void *src_buf,
                               const float *r_init, const float *t_init,
                               const bm_geom_icp_params *params,
                               bm_geom_icp_info *out);

bm_status bm_gpu_geom_icp_fit(bm_gpu_geom *ctx,
                              const bm_gpu_geom_bvh *target_bvh, uint32_t n_src,
                              void *src_buf, const float *r_init,
                              const float *t_init,
                              const bm_geom_icp_params *params,
                              bm_geom_icp_info *out);

#ifdef __cplusplus
}
#endif

#endif
