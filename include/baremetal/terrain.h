// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_TERRAIN_H
#define BAREMETAL_TERRAIN_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal geospatial terrain and DEM hydrology engine across
// 10-core pure normal-mode ARM64 NEON CPU (src/cpu_terrain.c), 20-core
// runtime-compiled Metal GPU (src/gpu_terrain.m, MTLMathModeSafe), and
// zero-copy unified-memory concurrent GPU + CPU execution (BM_TERRAIN_HETERO),
// with zero Apple compute framework dependencies:
//   1. Exact WGS84 Ellipsoidal Geodesic Inverse Distance & Azimuth Matrix
//      via cancellation-free compensated 48-bit (float2) / IEEE-double Vincenty
//      with safeguarded Karney antipodal fallback, plus spherical Haversine.
//   2. Single-Pass Tiled Topographic Morphometry: 3x3 Horn slope & aspect,
//      Zevenbergen-Thorne plan/profile/mean curvature, single- and 4-direction
//      analytical hillshade, and Riley Terrain Ruggedness Index (TRI).
//   3. Single-Command-Buffer Parallel Planchon-Darboux / Barnes Depression
//      Filling via coalesced cardinal sweeps + active-tile local-fixpoint
//      indirect dispatch, matching sequential Priority-Flood with optional
//      minimum epsilon-gradient carving.
//   4. Single-Command-Buffer D8 & Tarboton D-Infinity Flow Direction, Exact
//      Upstream Flow Accumulation (active-tile Kahn level peeling with exact
//      outlet mass conservation sum(outlets) == H * W), and optional
//      Topographic Wetness Index (TWI).
//   5. Whole-Machine 3D Viewshed & Horizon-Angle Line-of-Sight Analysis with
//      exact hierarchical max-elevation pyramid skipping, Earth curvature and
//      atmospheric refraction correction z' = z - (1 - k) d^2 / (2 R), binary
//      or cumulative multi-observer counts, and optional elevation clearance.
//   6. Whole-Machine Batched Point-in-Polygon (PIP) & Spatial Bounding-Box
//      Range Join via Morton-sorted balanced 2D BVH and 48-bit exact Dekker
//      integer winding numbers supporting concave and multi-ring hole polygons.
//
// Buffer & composable Metal _encode conventions:
//   - All buffer byte offsets passed to _encode APIs must be 4-byte aligned
//     (off = 4 is supported on every buffer slot; guarded against 32-bit
//     shader-offset wraparound).
//   - Every _encode API accepts an optional summary buffer
//     (BM_TERRAIN_SUMMARY_WORDS 32-bit words = 48 bytes):
//       words[0..2]  (float):    operation metrics {total, aux, peak}
//       words[3]     (float):    status code: 0.0f = BM_OK,
//                                1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE,
//                                3.0f = BM_ERR_MEMORY
//       words[4..7]  (uint32_t): primary exact counts
//       words[8]     (uint32_t): iteration / sweep / level count
//       words[9..10] (float):    scaled sum-of-squares pair {sc, ss}
//       words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE,
//                                4 = MEMORY)

#define BM_TERRAIN_MAX_THREADS 16u
#define BM_TERRAIN_MAX_DEM_AXIS 16384u
#define BM_TERRAIN_MAX_VIEWSHED_OBS 256u
#define BM_TERRAIN_SUMMARY_WORDS 12u
#define BM_TERRAIN_D8_OUTLET 0u

#define BM_TERRAIN_WGS84_A 6378137.0
#define BM_TERRAIN_WGS84_F (1.0 / 298.257223563)
#define BM_TERRAIN_WGS84_R_MEAN 6371008.7714

// Execution placement for bm_gpu_terrain.
typedef enum bm_terrain_mode {
    BM_TERRAIN_AUTO = 0,
    BM_TERRAIN_GPU = 1,
    BM_TERRAIN_CPU = 2,
    BM_TERRAIN_HETERO = 3
} bm_terrain_mode;

// Geodesic inverse distance model.
typedef enum bm_terrain_geodesic_kind {
    BM_TERRAIN_GEOD_WGS84 = 0,
    BM_TERRAIN_GEOD_HAVERSINE = 1
} bm_terrain_geodesic_kind;

// Hydrological flow routing scheme.
// D8 direction encoding (dir_d8_out):
//   0 = outlet / boundary / no strictly lower neighbor
//   1 = E (+1,0), 2 = NE (+1,-1), 3 = N (0,-1), 4 = NW (-1,-1),
//   5 = W (-1,0), 6 = SW (-1,+1), 7 = S (0,+1), 8 = SE (+1,+1).
typedef enum bm_terrain_flow_kind {
    BM_TERRAIN_FLOW_D8 = 0,
    BM_TERRAIN_FLOW_DINF = 1
} bm_terrain_flow_kind;

// Multi-observer viewshed output aggregation.
typedef enum bm_terrain_viewshed_mode {
    BM_TERRAIN_VIEW_CUMULATIVE = 0,
    BM_TERRAIN_VIEW_PER_OBSERVER = 1
} bm_terrain_viewshed_mode;

// Point-in-polygon fill rule over multi-ring polygons.
typedef enum bm_terrain_pip_rule {
    BM_TERRAIN_PIP_NONZERO = 0,
    BM_TERRAIN_PIP_EVEN_ODD = 1
} bm_terrain_pip_rule;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_terrain_buf {
    void *buf;
    size_t off;
} bm_terrain_buf;

// 1. Exact WGS84 / Haversine all-pairs geodesic distance & azimuth parameters.
// Coordinates in pts_a (M x 2) and pts_b (N x 2) are [lat_deg, lon_deg] with
// lat in [-90, 90] and lon in [-360, 360].
typedef struct bm_terrain_geodesic_params {
    uint32_t m;
    uint32_t n;
    bm_terrain_geodesic_kind kind;
    double semi_major;  // > 0 finite (default BM_TERRAIN_WGS84_A)
    double flattening;  // in [0, 0.5) finite (default BM_TERRAIN_WGS84_F)
    uint32_t max_iters; // 0 = default (64), <= 256
    uint32_t threads;   // 0 = auto, <= BM_TERRAIN_MAX_THREADS
    uint32_t flags;     // must be 0
} bm_terrain_geodesic_params;

// 2. Topographic morphometry parameters (Horn 3x3 slope/aspect, Zevenbergen-
// Thorne curvature, single/multidirectional hillshade, and Riley TRI).
typedef struct bm_terrain_morph_params {
    uint32_t height;             // H in [3, BM_TERRAIN_MAX_DEM_AXIS]
    uint32_t width;              // W in [3, BM_TERRAIN_MAX_DEM_AXIS]
    float cell_x;                // > 0 finite East-West cell spacing (m)
    float cell_y;                // > 0 finite North-South cell spacing (m)
    float z_factor;              // > 0 finite vertical exaggeration
    float sun_azimuth_deg;       // finite clockwise degrees from North
    float sun_altitude_deg;      // finite in [0, 90] degrees above horizon
    uint32_t multidir_hillshade; // 0 = single source, 1 = 4-direction weighted
    uint32_t threads;            // 0 = auto, <= BM_TERRAIN_MAX_THREADS
    uint32_t flags;              // must be 0
} bm_terrain_morph_params;

// 3. Depression filling parameters (Planchon-Darboux / Barnes Priority-Flood).
typedef struct bm_terrain_fill_params {
    uint32_t height;     // H in [3, BM_TERRAIN_MAX_DEM_AXIS]
    uint32_t width;      // W in [3, BM_TERRAIN_MAX_DEM_AXIS]
    float epsilon;       // >= 0 finite minimum downstream elevation increment
    uint32_t max_sweeps; // 0 = auto exact convergence, <= 1000000
    uint32_t threads;    // 0 = auto, <= BM_TERRAIN_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_terrain_fill_params;

// 4. D8 / Tarboton D-Infinity flow direction, upstream accumulation, and TWI.
typedef struct bm_terrain_flow_params {
    uint32_t height; // H in [3, BM_TERRAIN_MAX_DEM_AXIS]
    uint32_t width;  // W in [3, BM_TERRAIN_MAX_DEM_AXIS]
    float cell_x;    // > 0 finite
    float cell_y;    // > 0 finite
    bm_terrain_flow_kind kind;
    float min_slope; // > 0 finite floor on tan(beta) for TWI
    uint32_t threads;
    uint32_t flags;
} bm_terrain_flow_params;

// 5. 3D Viewshed and horizon line-of-sight analysis parameters.
// observers (K x 4) holds [obs_x, obs_y, obs_height_agl, max_radius_m] where
// obs_x in [0, W - 1], obs_y in [0, H - 1], obs_height_agl >= 0, and
// max_radius_m >= 0 (0 = unlimited).
typedef struct bm_terrain_viewshed_params {
    uint32_t height;      // H in [2, BM_TERRAIN_MAX_DEM_AXIS]
    uint32_t width;       // W in [2, BM_TERRAIN_MAX_DEM_AXIS]
    uint32_t n_observers; // K in [1, BM_TERRAIN_MAX_VIEWSHED_OBS]
    float cell_x;         // > 0 finite
    float cell_y;         // > 0 finite
    float target_height_agl; // >= 0 finite
    float earth_radius;      // > 0 finite when use_curvature != 0, else >= 0
    float refraction_coeff;  // finite in [-1, 1] (standard 0.13)
    uint32_t use_curvature;  // 0 = flat, 1 = apply z' = z - (1-k) d^2 / (2R)
    bm_terrain_viewshed_mode view_mode;
    uint32_t threads;
    uint32_t flags;
} bm_terrain_viewshed_params;

// 6. Batched Point-in-Polygon (PIP) & bounding-box spatial range join.
typedef struct bm_terrain_pip_params {
    uint32_t n_points;        // >= 1 query coordinates (N_pts x 2)
    uint32_t n_polys;         // >= 1 polygons
    uint32_t n_rings;         // >= n_polys total closed rings
    uint32_t n_verts;         // >= 3 * n_rings total vertices (N_verts x 2)
    bm_terrain_pip_rule rule; // NONZERO or EVEN_ODD
    uint32_t boundary_inside; // 0 = boundary outside, 1 = boundary inside
    uint32_t threads;
    uint32_t flags;
} bm_terrain_pip_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep steady-state MTLSharedEvent spin waits without timestamp
// readback overhead. Exact uint32_t counts are populated even when output
// buffers use MTLStorageModePrivate.
typedef struct bm_terrain_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t counts[4];
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_terrain_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

bm_terrain_geodesic_params bm_terrain_geodesic_params_default(uint32_t m,
                                                              uint32_t n);
bm_terrain_morph_params bm_terrain_morph_params_default(uint32_t height,
                                                        uint32_t width,
                                                        float cell_x,
                                                        float cell_y);
bm_terrain_fill_params bm_terrain_fill_params_default(uint32_t height,
                                                      uint32_t width);
bm_terrain_flow_params bm_terrain_flow_params_default(uint32_t height,
                                                      uint32_t width,
                                                      float cell_x,
                                                      float cell_y);
bm_terrain_viewshed_params bm_terrain_viewshed_params_default(
    uint32_t height, uint32_t width, uint32_t n_observers, float cell_x,
    float cell_y);
bm_terrain_pip_params bm_terrain_pip_params_default(uint32_t n_points,
                                                    uint32_t n_polys,
                                                    uint32_t n_rings,
                                                    uint32_t n_verts);

bm_status bm_terrain_geodesic_params_check(const bm_terrain_geodesic_params *p);
bm_status bm_terrain_morph_params_check(const bm_terrain_morph_params *p);
bm_status bm_terrain_fill_params_check(const bm_terrain_fill_params *p);
bm_status bm_terrain_flow_params_check(const bm_terrain_flow_params *p);
bm_status bm_terrain_viewshed_params_check(const bm_terrain_viewshed_params *p);
bm_status bm_terrain_pip_params_check(const bm_terrain_pip_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_terrain_geodesic_f32(
    const float *pts_a, const float *pts_b, float *dist_out, float *fwd_az_out,
    float *back_az_out, const bm_terrain_geodesic_params *params,
    bm_terrain_info *info);

bm_status bm_cpu_terrain_morphometry_f32(
    const float *dem, float *slope_out, float *aspect_out, float *plan_curv_out,
    float *prof_curv_out, float *mean_curv_out, float *hillshade_out,
    float *tri_out, const bm_terrain_morph_params *params,
    bm_terrain_info *info);

bm_status bm_cpu_terrain_fill_sinks_f32(
    const float *dem, float *filled_out, const bm_terrain_fill_params *params,
    bm_terrain_info *info);

bm_status bm_cpu_terrain_flow_accum_f32(
    const float *dem, float *accum_out, uint32_t *dir_d8_out,
    float *dir_dinf_out, float *twi_out, const bm_terrain_flow_params *params,
    bm_terrain_info *info);

bm_status bm_cpu_terrain_viewshed_f32(
    const float *dem, const float *observers, float *vis_out,
    float *clearance_out, const bm_terrain_viewshed_params *params,
    bm_terrain_info *info);

bm_status bm_cpu_terrain_pip_join_f32(
    const float *points, const float *poly_verts, const uint32_t *ring_offsets,
    const uint32_t *poly_ring_offsets, int32_t *poly_id_out,
    uint32_t *hit_count_out, uint32_t *bbox_hit_count_out,
    const bm_terrain_pip_params *params, bm_terrain_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Terrain Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_terrain bm_gpu_terrain;

bm_status bm_gpu_terrain_create(void *device, void *queue,
                                bm_terrain_mode mode, bm_gpu_terrain **out,
                                char *message, size_t message_size);
void bm_gpu_terrain_free(bm_gpu_terrain *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_TERRAIN_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Values
// outside [0.0f, 1.0f) return BM_ERR_RANGE; non-finite values return
// BM_ERR_NONFINITE.
bm_status bm_gpu_terrain_set_split(bm_gpu_terrain *ctx, float gpu_frac);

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
//   - geodesic_f32_encode:    dist_out (M*N*4 B), fwd_az_out (M*N*4 B, opt),
//                             back_az_out (M*N*4 B, opt), summary (48 B, opt)
//   - morphometry_f32_encode: each non-NULL output (H*W*4 B, at least 1),
//                             summary (48 B, opt)
//   - fill_sinks_f32_encode:  filled_out (H*W*4 B), summary (48 B, opt)
//   - flow_accum_f32_encode:  accum_out (H*W*4 B), dir_d8_out (H*W*4 B, opt),
//                             dir_dinf_out (H*W*4 B, opt),
//                             twi_out (H*W*4 B, opt), summary (48 B, opt)
//   - viewshed_f32_encode:    vis_out (L*H*W*4 B, L=1 cumulative else K),
//                             clearance_out (L*H*W*4 B, opt),
//                             summary (48 B, opt)
//   - pip_join_f32_encode:    poly_id_out (N_pts*4 B),
//                             hit_count_out (N_pts*4 B, opt),
//                             bbox_hit_count_out (N_pts*4 B, opt),
//                             summary (48 B, opt)

bm_status bm_gpu_terrain_geodesic_f32_encode(
    bm_gpu_terrain *ctx, void *cb, bm_terrain_buf pts_a, bm_terrain_buf pts_b,
    bm_terrain_buf dist_out, bm_terrain_buf fwd_az_out,
    bm_terrain_buf back_az_out, bm_terrain_buf summary,
    const bm_terrain_geodesic_params *params);

bm_status bm_gpu_terrain_morphometry_f32_encode(
    bm_gpu_terrain *ctx, void *cb, bm_terrain_buf dem, bm_terrain_buf slope_out,
    bm_terrain_buf aspect_out, bm_terrain_buf plan_curv_out,
    bm_terrain_buf prof_curv_out, bm_terrain_buf mean_curv_out,
    bm_terrain_buf hillshade_out, bm_terrain_buf tri_out,
    bm_terrain_buf summary, const bm_terrain_morph_params *params);

bm_status bm_gpu_terrain_fill_sinks_f32_encode(
    bm_gpu_terrain *ctx, void *cb, bm_terrain_buf dem,
    bm_terrain_buf filled_out, bm_terrain_buf summary,
    const bm_terrain_fill_params *params);

bm_status bm_gpu_terrain_flow_accum_f32_encode(
    bm_gpu_terrain *ctx, void *cb, bm_terrain_buf dem, bm_terrain_buf accum_out,
    bm_terrain_buf dir_d8_out, bm_terrain_buf dir_dinf_out,
    bm_terrain_buf twi_out, bm_terrain_buf summary,
    const bm_terrain_flow_params *params);

bm_status bm_gpu_terrain_viewshed_f32_encode(
    bm_gpu_terrain *ctx, void *cb, bm_terrain_buf dem, bm_terrain_buf observers,
    bm_terrain_buf vis_out, bm_terrain_buf clearance_out,
    bm_terrain_buf summary, const bm_terrain_viewshed_params *params);

bm_status bm_gpu_terrain_pip_join_f32_encode(
    bm_gpu_terrain *ctx, void *cb, bm_terrain_buf points,
    bm_terrain_buf poly_verts, bm_terrain_buf ring_offsets,
    bm_terrain_buf poly_ring_offsets, bm_terrain_buf poly_id_out,
    bm_terrain_buf hit_count_out, bm_terrain_buf bbox_hit_count_out,
    bm_terrain_buf summary, const bm_terrain_pip_params *params);

// Synchronous operations honoring ctx's configured bm_terrain_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_TERRAIN_CPU and BM_TERRAIN_HETERO with BM_ERR_ARG;
// accept MTLStorageModePrivate cleanly under BM_TERRAIN_GPU and
// BM_TERRAIN_AUTO (routing to GPU whenever any buffer is private). Safe for
// concurrent callers sharing ctx.

bm_status bm_gpu_terrain_geodesic_f32(
    bm_gpu_terrain *ctx, bm_terrain_buf pts_a, bm_terrain_buf pts_b,
    bm_terrain_buf dist_out, bm_terrain_buf fwd_az_out,
    bm_terrain_buf back_az_out, const bm_terrain_geodesic_params *params,
    bm_terrain_info *info);

bm_status bm_gpu_terrain_morphometry_f32(
    bm_gpu_terrain *ctx, bm_terrain_buf dem, bm_terrain_buf slope_out,
    bm_terrain_buf aspect_out, bm_terrain_buf plan_curv_out,
    bm_terrain_buf prof_curv_out, bm_terrain_buf mean_curv_out,
    bm_terrain_buf hillshade_out, bm_terrain_buf tri_out,
    const bm_terrain_morph_params *params, bm_terrain_info *info);

bm_status bm_gpu_terrain_fill_sinks_f32(
    bm_gpu_terrain *ctx, bm_terrain_buf dem, bm_terrain_buf filled_out,
    const bm_terrain_fill_params *params, bm_terrain_info *info);

bm_status bm_gpu_terrain_flow_accum_f32(
    bm_gpu_terrain *ctx, bm_terrain_buf dem, bm_terrain_buf accum_out,
    bm_terrain_buf dir_d8_out, bm_terrain_buf dir_dinf_out,
    bm_terrain_buf twi_out, const bm_terrain_flow_params *params,
    bm_terrain_info *info);

bm_status bm_gpu_terrain_viewshed_f32(
    bm_gpu_terrain *ctx, bm_terrain_buf dem, bm_terrain_buf observers,
    bm_terrain_buf vis_out, bm_terrain_buf clearance_out,
    const bm_terrain_viewshed_params *params, bm_terrain_info *info);

bm_status bm_gpu_terrain_pip_join_f32(
    bm_gpu_terrain *ctx, bm_terrain_buf points, bm_terrain_buf poly_verts,
    bm_terrain_buf ring_offsets, bm_terrain_buf poly_ring_offsets,
    bm_terrain_buf poly_id_out, bm_terrain_buf hit_count_out,
    bm_terrain_buf bbox_hit_count_out, const bm_terrain_pip_params *params,
    bm_terrain_info *info);

#ifdef __cplusplus
}
#endif

#endif
