// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_MESH_H
#define BAREMETAL_MESH_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Discrete Differential Geometry and 3D Triangle
// Surface Mesh Processing Engine across 10-core normal-mode ARM64 NEON CPU,
// runtime-compiled Metal GPU (MTLMathModeSafe), and unified-memory concurrent
// GPU + CPU execution (zero Apple compute framework dependencies):
//   1. Exact Cotangent Laplacian & Surface Curvature:
//      - Ring-ordered vertex-to-edge and vertex-to-face CSR topology builder
//        supporting arbitrary manifold, boundary, and non-manifold triangle
//        meshes (V >= 3, F >= 1).
//      - Exact Meyer et al. mixed Voronoi / barycentric vertex areas A_i
//        (sum_i A_i == Total Surface Area across acute and obtuse triangles),
//        symmetric clamped cotangent weights w_ij = clamp(0.5*(cot alpha_ij +
//        cot beta_ij), 0, cot_clamp) with exact L == L^T and L * 1 == 0,
//        area-weighted normalized vertex normals, discrete mean curvature
//        H_i = ||(L x)_i|| / (2 A_i), and angle-defect Gaussian curvature
//        K_i = (2*pi - sum theta_f) / A_i satisfying discrete Gauss-Bonnet.
//   2. Matrix-Free / CSR Cotangent Laplacian SpMV:
//      - 1-channel or 3-channel operator Y = alpha * M * X + beta * L * X
//        with whole-machine 128B cache-line-disjoint GPU + 10-core NEON split.
//   3. Single-CB Surface Smoothing:
//      - Explicit Taubin (lambda/mu shrinkage-free fairing) and single-CB
//        zero-host-sync indirect-dispatch 3-channel Jacobi PCG implicit
//        Desbrun mean-curvature flow (M + dt * L) X' = M X with optional
//        Dirichlet pinned vertices and dedicated early-exit indirect slots.
//   4. Single-CB Crane's Geodesics-in-Heat Multi-Source Distance Engine:
//      - Stage 1: Backward-Euler heat diffusion (M + t * L) u = delta_S
//        (t = time_scale * h_mean^2, indirect-dispatch PCG).
//      - Stage 2: Per-triangle normalized negative gradient X_f =
//        -grad_f(u) / ||grad_f(u)||_2 and zero-atomic vertex divergence
//        div_i(X).
//      - Stage 3: Pinned or screened Poisson solve L phi = -div(X) shifted
//        so min_{i in S} phi_i == 0.
//   5. Single-CB Sorkine-Alexa Local-Global ARAP Surface Deformation:
//      - Local step: exact 3x3 covariance S_i = sum_j w_ij (p_i - p_j)
//        (p'_i - p'_j)^T and right-handed polar SVD R_i = V_i diag(1, 1,
//        det(V_i U_i^T)) U_i^T (R_i^T R_i == I, det(R_i) == +1).
//      - Global step: pinned-handle RHS b_i = 0.5 sum_j w_ij (R_i + R_j)
//        (p_i - p_j) and indirect-dispatch 3-channel Jacobi PCG solve of the
//        SPD cotangent system with Dirichlet handle constraints.
//
// Dense layout & composable Metal _encode API conventions:
//   - Vertex positions, normals, displacements: [V, 3] row-major float32.
//   - Triangle indices faces:                   [F, 3] row-major uint32_t.
//   - Rotation matrices rotations_out:          [V, 9] row-major 3x3 float32.
//   - Optional Dirichlet fixed masks:           [V] uint8_t (0 = free, != 0 fixed).
//   - All float and uint32_t buffer byte offsets passed to _encode APIs must
//     be 4-byte aligned (off4 = 4u is supported on every float/uint32 slot);
//     uint8_t mask offsets may be 1-byte aligned.
//   - Every _encode API accepts an optional summary_buf (16 bytes, 4 floats)
//     reporting distinct status codes in summary_out[3]:
//       0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE.

#define BM_MESH_MAX_THREADS 16u
#define BM_MESH_SUMMARY_FLOATS 4u
#define BM_MESH_DEFAULT_COT_CLAMP 1.0e6f
#define BM_MESH_MAX_PCG_ITERS 8192u
#define BM_MESH_MAX_SMOOTH_ITERS 2048u
#define BM_MESH_MAX_ARAP_ITERS 512u

// Operation flag bits (validated per operation; unknown bits return BM_ERR_ARG).
#define BM_MESH_FLAG_PCG_FIXED_ITERS (1u << 0)
#define BM_MESH_FLAG_BOUNDARY_GAUSS_PI (1u << 1)

// Execution placement for bm_gpu_mesh.
typedef enum bm_mesh_mode {
    BM_MESH_AUTO = 0,
    BM_MESH_GPU = 1,
    BM_MESH_CPU = 2,
    BM_MESH_HETERO = 3
} bm_mesh_mode;

// Surface smoothing algorithm selector.
typedef enum bm_mesh_smooth_method {
    BM_MESH_SMOOTH_TAUBIN = 0,
    BM_MESH_SMOOTH_IMPLICIT = 1
} bm_mesh_smooth_method;

// Vertex 1-ring classification stored in bm_mesh_topo.ring_kind[i]:
//   0 = closed interior manifold 1-ring (d neighbors, d incident triangles)
//   1 = open boundary manifold 1-ring (d neighbors, d - 1 incident triangles)
//   2 = general / non-manifold / isolated vertex (uses vf_ptr/vf_fc fallback)
typedef enum bm_mesh_ring_kind {
    BM_MESH_RING_CLOSED = 0,
    BM_MESH_RING_OPEN = 1,
    BM_MESH_RING_GENERAL = 2
} bm_mesh_ring_kind;

// Immutable host-side CSR triangle mesh topology built by bm_mesh_topo_build.
//   - adj_ptr[n_verts + 1], adj_col[nnz_off]: symmetric off-diagonal vertex
//     adjacency (for ring_kind 0/1, ordered CCW around each vertex i).
//   - adj_opp0[nnz_off], adj_opp1[nnz_off]: opposite vertex indices across
//     directed edge (i -> j) on manifold edges (UINT32_MAX when absent).
//   - vf_ptr[n_verts + 1], vf_fc[3 * n_faces]: vertex-to-face CSR storing
//     packed (face_idx << 2) | corner_idx (0, 1, or 2) for every triangle.
//   - faces[3 * n_faces]: owned copy of triangle vertex indices.
//   - ring_kind[n_verts]: bm_mesh_ring_kind per vertex.
//   - is_boundary[n_verts]: 1 if vertex touches a boundary edge, else 0.
typedef struct bm_mesh_topo {
    uint32_t n_verts;
    uint32_t n_faces;
    uint32_t n_edges;
    uint32_t nnz_off;
    uint32_t has_non_manifold;
    uint32_t *faces;
    uint32_t *adj_ptr;
    uint32_t *adj_col;
    uint32_t *adj_opp0;
    uint32_t *adj_opp1;
    uint32_t *vf_ptr;
    uint32_t *vf_fc;
    uint8_t *ring_kind;
    uint8_t *is_boundary;
} bm_mesh_topo;

// General controls for cotangent Laplacian and curvature kernels.
// Passing NULL selects defaults (cot_clamp = 1e6f, threads = 0, flags = 0).
typedef struct bm_mesh_params {
    float cot_clamp;  // 0.0f -> BM_MESH_DEFAULT_COT_CLAMP; must be finite >= 0
    uint32_t threads; // 0 -> all performance cores
    uint32_t flags;   // 0 (or BM_MESH_FLAG_BOUNDARY_GAUSS_PI for curvature)
} bm_mesh_params;

// Matrix-free / CSR cotangent Laplacian SpMV controls:
//   Y = alpha * M * X + beta * L * X
// Passing NULL selects defaults (channels = 3, alpha = 0.0f, beta = 1.0f).
typedef struct bm_mesh_spmv_params {
    uint32_t channels; // 0 -> 3; allowed values: 1 or 3
    float alpha;       // finite mass multiplier (area may be NULL iff 0.0f)
    float beta;        // finite Laplacian multiplier
    uint32_t threads;  // 0 -> all performance cores
    uint32_t flags;    // must be 0
} bm_mesh_spmv_params;

// Surface smoothing controls (Taubin fairing or Implicit Mean-Curvature Flow).
// Passing NULL selects Taubin defaults (n_iters = 10, lambda = 0.5f,
// mu = -0.53f).
typedef struct bm_mesh_smooth_params {
    bm_mesh_smooth_method method;
    uint32_t n_iters;       // Taubin iters (0 -> 10) or Implicit steps (0 -> 1)
    float lambda;           // Taubin shrinking factor in (0, 1); 0 -> 0.5f
    float mu;               // Taubin inflating factor < 0; 0 -> -0.53f
    float dt;               // Implicit MCF time step > 0; 0 -> 1e-3f
    uint32_t max_pcg_iters; // Implicit PCG max iters; 0 -> 100
    double pcg_rtol;        // Implicit PCG relative tol in (0, 1); 0 -> 1e-5
    float cot_clamp;        // 0.0f -> BM_MESH_DEFAULT_COT_CLAMP
    uint32_t threads;       // 0 -> all performance cores
    uint32_t flags;         // 0 or BM_MESH_FLAG_PCG_FIXED_ITERS
} bm_mesh_smooth_params;

// Crane's Geodesics-in-Heat controls. Passing NULL selects defaults
// (time_scale = 1.0f, dt = 0.0f [auto h_mean^2], poisson_reg = 0.0f [pin s0],
// max_heat_iters = 100, max_poisson_iters = 500, rtol = 1e-5).
typedef struct bm_mesh_geodesic_params {
    float time_scale;           // 0 -> 1.0f; must be finite >= 0
    float dt;                   // > 0 overrides t = time_scale * h_mean^2
    float poisson_reg;          // 0 -> pin sources[0]; > 0 -> L + reg * M
    uint32_t max_heat_iters;    // 0 -> 100
    uint32_t max_poisson_iters; // 0 -> 500
    double rtol;                // 0 -> 1e-5; must be in (0, 1)
    float cot_clamp;            // 0.0f -> BM_MESH_DEFAULT_COT_CLAMP
    uint32_t threads;           // 0 -> all performance cores
    uint32_t flags;             // 0 or BM_MESH_FLAG_PCG_FIXED_ITERS
} bm_mesh_geodesic_params;

// Sorkine-Alexa Local-Global ARAP deformation controls. Passing NULL selects
// defaults (n_iters = 10, max_pcg_iters = 100, pcg_rtol = 1e-5,
// energy_rtol = 0.0).
typedef struct bm_mesh_arap_params {
    uint32_t n_iters;       // outer local-global iterations; 0 -> 10
    uint32_t max_pcg_iters; // inner PCG max iterations; 0 -> 100
    double pcg_rtol;        // inner PCG relative tol in (0, 1); 0 -> 1e-5
    double energy_rtol;     // >= 0; 0 runs exact n_iters, > 0 early stops
    float cot_clamp;        // 0.0f -> BM_MESH_DEFAULT_COT_CLAMP
    uint32_t threads;       // 0 -> all performance cores
    uint32_t flags;         // 0 or BM_MESH_FLAG_PCG_FIXED_ITERS
} bm_mesh_arap_params;

// Optional execution diagnostics returned when info != NULL. Pass NULL on hot
// GPU paths to keep steady-state MTLSharedEvent spin waits without timestamp
// readback overhead.
typedef struct bm_mesh_info {
    uint32_t iters;
    uint32_t aux_iters;
    int converged;
    uint32_t gpu_verts;
    uint32_t cpu_verts;
    double rel_residual;
    double energy;
    double euler_integral;
    double heat_dt;
    double gpu_ns;
} bm_mesh_info;

// ---------------------------------------------------------------------------
// Topology Construction & Parameter Validation
// ---------------------------------------------------------------------------

// Builds ring-ordered vertex-to-edge and vertex-to-face CSR topology from
// faces[n_faces * 3]. Rejects n_verts < 3, n_faces < 1, out-of-range vertex
// indices (BM_ERR_RANGE), or self-degenerate triangles with repeated vertex
// indices (BM_ERR_RANGE). Leaves *out zero-initialized on failure.
bm_status bm_mesh_topo_build(uint32_t n_verts, uint32_t n_faces,
                             const uint32_t *faces, bm_mesh_topo *out);

// Releases memory owned by topo. Safe on NULL or zero-initialized structs.
void bm_mesh_topo_free(bm_mesh_topo *topo);

// Validates all structural CSR invariants of topo.
bm_status bm_mesh_topo_check(const bm_mesh_topo *topo);

bm_status bm_mesh_params_check(const bm_mesh_params *params,
                               uint32_t allowed_flags);
bm_status bm_mesh_spmv_params_check(const bm_mesh_spmv_params *params);
bm_status bm_mesh_smooth_params_check(const bm_mesh_smooth_params *params);
bm_status bm_mesh_geodesic_params_check(const bm_mesh_geodesic_params *params);
bm_status bm_mesh_arap_params_check(const bm_mesh_arap_params *params);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

// Computes exact symmetric clamped cotangent edge weights edge_w_out[nnz_off],
// diagonal row sums diag_out[V] = sum_j w_ij, and optional Meyer mixed Voronoi
// vertex areas area_out[V]. Returns BM_ERR_NONFINITE on non-finite coordinates
// and BM_ERR_RANGE on degenerate triangles or zero-area vertices.
bm_status bm_cpu_mesh_cotan_laplacian_f32(const bm_mesh_topo *topo,
                                          const float *verts,
                                          float *edge_w_out, float *diag_out,
                                          float *area_out,
                                          const bm_mesh_params *params,
                                          bm_mesh_info *info);

// Computes exact Meyer mixed Voronoi areas area_out[V], normalized area-weighted
// vertex normals normals_out[V * 3], discrete mean curvature
// mean_curv_out[V] = ||(L x)_i|| / (2 A_i), angle-defect Gaussian curvature
// gauss_curv_out[V] = (2*pi - sum theta_f) / A_i, and optional Laplacian
// vector laplacian_out[V * 3] = (L x)_i. Any subset of outputs may be NULL
// provided at least one output is non-NULL.
bm_status bm_cpu_mesh_curvature_f32(const bm_mesh_topo *topo,
                                    const float *verts, float *area_out,
                                    float *normals_out, float *mean_curv_out,
                                    float *gauss_curv_out, float *laplacian_out,
                                    const bm_mesh_params *params,
                                    bm_mesh_info *info);

// Evaluates Y = alpha * M * X + beta * L * X for 1 or 3 channels.
// area may be NULL iff alpha == 0.0f.
bm_status bm_cpu_mesh_laplacian_spmv_f32(const bm_mesh_topo *topo,
                                         const float *edge_w, const float *diag,
                                         const float *area, const float *x,
                                         float *y_out,
                                         const bm_mesh_spmv_params *params,
                                         bm_mesh_info *info);

// Runs explicit Taubin fairing or implicit mean-curvature flow PCG smoothing.
// (edge_w, diag) [and area for IMPLICIT] may all be NULL to compute weights
// from verts_in automatically, or all non-NULL to reuse precomputed weights.
// fixed[V] and x_pin[V * 3] are optional (x_pin requires fixed != NULL).
bm_status bm_cpu_mesh_smooth_f32(const bm_mesh_topo *topo,
                                 const float *verts_in, const float *edge_w,
                                 const float *diag, const float *area,
                                 const uint8_t *fixed, const float *x_pin,
                                 float *verts_out,
                                 const bm_mesh_smooth_params *params,
                                 bm_mesh_info *info);

// Computes Crane's Geodesics-in-Heat multi-source geodesic distance dist_out[V]
// shifted so min_{i in sources} dist_out[i] == 0. (edge_w, diag, area) may all
// be NULL or all non-NULL.
bm_status bm_cpu_mesh_geodesic_heat_f32(const bm_mesh_topo *topo,
                                        const float *verts, const float *edge_w,
                                        const float *diag, const float *area,
                                        uint32_t n_sources,
                                        const uint32_t *sources,
                                        float *dist_out,
                                        const bm_mesh_geodesic_params *params,
                                        bm_mesh_info *info);

// Runs Sorkine-Alexa Local-Global ARAP 3D surface deformation, writing
// deformed coordinates verts_out[V * 3] and optional 3x3 rotations
// rotations_out[V * 9] (det(R_i) == +1, R_i^T R_i == I). verts_init is
// optional (NULL starts from verts_rest). (edge_w, diag) may both be NULL or
// both non-NULL. fixed[V] must pin at least one vertex.
bm_status bm_cpu_mesh_arap_f32(const bm_mesh_topo *topo,
                               const float *verts_rest, const float *verts_init,
                               const float *edge_w, const float *diag,
                               const uint8_t *fixed, const float *handle_pos,
                               float *verts_out, float *rotations_out,
                               const bm_mesh_arap_params *params,
                               bm_mesh_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Mesh Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_mesh bm_gpu_mesh;
typedef struct bm_gpu_mesh_topo bm_gpu_mesh_topo;

// Creates a thread-safe Metal GPU / whole-machine mesh processing context.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles all Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_mesh_create(void *device, void *queue, bm_mesh_mode mode,
                             bm_gpu_mesh **out, char *message,
                             size_t message_size);

// Releases all Metal resources, host scratch caches, and scratch pools owned
// by ctx. NULL is a no-op.
void bm_gpu_mesh_free(bm_gpu_mesh *ctx);

// Overrides the GPU workload fraction in (0.0f, 1.0f) for BM_MESH_HETERO
// splits, or restores shape-key-aware adaptive calibration when
// gpu_frac == 0.0f.
bm_status bm_gpu_mesh_set_split(bm_gpu_mesh *ctx, float gpu_frac);

// Uploads an immutable bm_mesh_topo into GPU private VRAM (and retains an
// immutable host copy for CPU/HETERO paths). Thread-safe and reusable across
// concurrent calls on ctx.
bm_status bm_gpu_mesh_topo_create(bm_gpu_mesh *ctx,
                                  const bm_mesh_topo *host_topo,
                                  bm_gpu_mesh_topo **out);

// Releases GPU and host copies owned by topo. NULL is a no-op.
void bm_gpu_mesh_topo_free(bm_gpu_mesh_topo *topo);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// float/uint32 offsets (off4 = 4u supported everywhere) and 1-byte-aligned
// uint8 mask offsets. Validate all bounds, full M x M and M x N overlaps, and
// exact pipeline threadgroup limits, and pre-allocate ALL scratch BEFORE
// opening any compute encoder on cb. Recycle temporary scratch via a per-slot
// MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - cotan_laplacian_f32_encode: edge_w (nnz_off * 4 B), diag (V * 4 B),
//                                 optional area (V * 4 B), optional summary (16 B)
//   - curvature_f32_encode:       optional area (V * 4 B),
//                                 optional normals (V * 12 B),
//                                 optional mean_curv (V * 4 B),
//                                 optional gauss_curv (V * 4 B),
//                                 optional laplacian (V * 12 B),
//                                 optional summary (16 B)
//   - laplacian_spmv_f32_encode:  y_out (V * channels * 4 B),
//                                 optional summary (16 B)
//   - smooth_f32_encode:          verts_out (V * 12 B), optional summary (16 B)
//   - geodesic_heat_f32_encode:   dist_out (V * 4 B), optional summary (16 B)
//   - arap_f32_encode:            verts_out (V * 12 B),
//                                 optional rotations_out (V * 36 B),
//                                 optional summary (16 B)

bm_status bm_gpu_mesh_cotan_laplacian_f32_encode(
    bm_gpu_mesh *ctx, void *cb, const bm_gpu_mesh_topo *topo, void *verts_buf,
    size_t verts_off, void *edge_w_buf, size_t edge_w_off, void *diag_buf,
    size_t diag_off, void *area_buf, size_t area_off, void *summary_buf,
    size_t summary_off, const bm_mesh_params *params);

bm_status bm_gpu_mesh_curvature_f32_encode(
    bm_gpu_mesh *ctx, void *cb, const bm_gpu_mesh_topo *topo, void *verts_buf,
    size_t verts_off, void *area_buf, size_t area_off, void *normals_buf,
    size_t normals_off, void *mean_curv_buf, size_t mean_curv_off,
    void *gauss_curv_buf, size_t gauss_curv_off, void *laplacian_buf,
    size_t laplacian_off, void *summary_buf, size_t summary_off,
    const bm_mesh_params *params);

bm_status bm_gpu_mesh_laplacian_spmv_f32_encode(
    bm_gpu_mesh *ctx, void *cb, const bm_gpu_mesh_topo *topo, void *edge_w_buf,
    size_t edge_w_off, void *diag_buf, size_t diag_off, void *area_buf,
    size_t area_off, void *x_buf, size_t x_off, void *y_out_buf,
    size_t y_out_off, void *summary_buf, size_t summary_off,
    const bm_mesh_spmv_params *params);

bm_status bm_gpu_mesh_smooth_f32_encode(
    bm_gpu_mesh *ctx, void *cb, const bm_gpu_mesh_topo *topo,
    void *verts_in_buf, size_t verts_in_off, void *edge_w_buf,
    size_t edge_w_off, void *diag_buf, size_t diag_off, void *area_buf,
    size_t area_off, void *fixed_buf, size_t fixed_off, void *x_pin_buf,
    size_t x_pin_off, void *verts_out_buf, size_t verts_out_off,
    void *summary_buf, size_t summary_off, const bm_mesh_smooth_params *params);

bm_status bm_gpu_mesh_geodesic_heat_f32_encode(
    bm_gpu_mesh *ctx, void *cb, const bm_gpu_mesh_topo *topo, void *verts_buf,
    size_t verts_off, void *edge_w_buf, size_t edge_w_off, void *diag_buf,
    size_t diag_off, void *area_buf, size_t area_off, uint32_t n_sources,
    void *sources_buf, size_t sources_off, void *dist_out_buf,
    size_t dist_out_off, void *summary_buf, size_t summary_off,
    const bm_mesh_geodesic_params *params);

bm_status bm_gpu_mesh_arap_f32_encode(
    bm_gpu_mesh *ctx, void *cb, const bm_gpu_mesh_topo *topo,
    void *verts_rest_buf, size_t verts_rest_off, void *verts_init_buf,
    size_t verts_init_off, void *edge_w_buf, size_t edge_w_off, void *diag_buf,
    size_t diag_off, void *fixed_buf, size_t fixed_off, void *handle_pos_buf,
    size_t handle_pos_off, void *verts_out_buf, size_t verts_out_off,
    void *rotations_out_buf, size_t rotations_out_off, void *summary_buf,
    size_t summary_off, const bm_mesh_arap_params *params);

// Synchronous operations honoring ctx's configured bm_mesh_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_MESH_CPU and BM_MESH_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_MESH_GPU and BM_MESH_AUTO (including
// minimal single-triangle meshes V = 3, F = 1). Safe for concurrent callers
// sharing ctx.

bm_status bm_gpu_mesh_cotan_laplacian_f32(bm_gpu_mesh *ctx,
                                          const bm_gpu_mesh_topo *topo,
                                          void *verts_buf, void *edge_w_buf,
                                          void *diag_buf, void *area_buf,
                                          const bm_mesh_params *params,
                                          bm_mesh_info *info);

bm_status bm_gpu_mesh_curvature_f32(bm_gpu_mesh *ctx,
                                    const bm_gpu_mesh_topo *topo,
                                    void *verts_buf, void *area_buf,
                                    void *normals_buf, void *mean_curv_buf,
                                    void *gauss_curv_buf, void *laplacian_buf,
                                    const bm_mesh_params *params,
                                    bm_mesh_info *info);

bm_status bm_gpu_mesh_laplacian_spmv_f32(bm_gpu_mesh *ctx,
                                         const bm_gpu_mesh_topo *topo,
                                         void *edge_w_buf, void *diag_buf,
                                         void *area_buf, void *x_buf,
                                         void *y_out_buf,
                                         const bm_mesh_spmv_params *params,
                                         bm_mesh_info *info);

bm_status bm_gpu_mesh_smooth_f32(bm_gpu_mesh *ctx, const bm_gpu_mesh_topo *topo,
                                 void *verts_in_buf, void *edge_w_buf,
                                 void *diag_buf, void *area_buf,
                                 void *fixed_buf, void *x_pin_buf,
                                 void *verts_out_buf,
                                 const bm_mesh_smooth_params *params,
                                 bm_mesh_info *info);

bm_status bm_gpu_mesh_geodesic_heat_f32(bm_gpu_mesh *ctx,
                                        const bm_gpu_mesh_topo *topo,
                                        void *verts_buf, void *edge_w_buf,
                                        void *diag_buf, void *area_buf,
                                        uint32_t n_sources, void *sources_buf,
                                        void *dist_out_buf,
                                        const bm_mesh_geodesic_params *params,
                                        bm_mesh_info *info);

bm_status bm_gpu_mesh_arap_f32(bm_gpu_mesh *ctx, const bm_gpu_mesh_topo *topo,
                               void *verts_rest_buf, void *verts_init_buf,
                               void *edge_w_buf, void *diag_buf,
                               void *fixed_buf, void *handle_pos_buf,
                               void *verts_out_buf, void *rotations_out_buf,
                               const bm_mesh_arap_params *params,
                               bm_mesh_info *info);

#ifdef __cplusplus
}
#endif

#endif
