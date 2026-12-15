// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SPLAT_H
#define BAREMETAL_SPLAT_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal 3D Gaussian Splatting and differentiable tiled
// rasterizer across 10-core normal-mode ARM64 NEON CPU, 20-core Metal GPU
// (MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution:
//   1. Exact 3D Gaussian EWA perspective projection, 3D covariance
//      Sigma = R S S^T R^T -> Sigma_2d = J W Sigma W^T J^T + eps * I
//      (eps = 0.3f), exact 2x2 inverse conic (a, b, c), 3-sigma eigenvalue
//      bounding radius, 16x16 tile bounding box, frustum/near-plane culling,
//      and real degree-0..3 Spherical Harmonics RGB evaluation.
//   2. Exact tile-Gaussian intersection prefix scan, 64-bit
//      (tile_id << 32) | ordered_depth stable radix sort, and per-tile
//      sorted [start, end) range extraction.
//   3. Exact front-to-back 16x16 tiled alpha-blending forward rasterizer with
//      per-pixel final transmittance (final_T), last contributing splat offset
//      (n_contrib), and collaborative early-T termination.
//   4. Exact differentiable back-to-front 16x16 tiled backward rasterizer
//      accumulating exact analytical gradients (d_rgb, d_opacity, d_mean2d,
//      d_conic) with internal gradient zeroing, plus a single-command-buffer
//      end-to-end render pipeline (project -> bin_sort -> raster_fwd).

#define BM_SPLAT_MAX_THREADS 16u
#define BM_SPLAT_TILE_SIZE 16u
#define BM_SPLAT_MAX_SH_DEGREE 3u
#define BM_SPLAT_MAX_DIM 16384u
#define BM_SPLAT_COV2D_EPS 0.3f
#define BM_SPLAT_ALPHA_MAX 0.99f
#define BM_SPLAT_ALPHA_MIN (1.0f / 255.0f)
#define BM_SPLAT_T_MIN 1e-4f

// Exact element byte widths of documented _encode output buffers (verified
// with 0xA5 offset guard canaries placed immediately at off + bytes):
//   - project_encode:
//       mean2d:        N * 8 bytes   (float[2]: u, v)
//       conic:         N * 12 bytes  (float[3]: a, b, c)
//       rgb:           N * 12 bytes  (float[3]: r, g, b)
//       depths:        N * 4 bytes   (float)
//       radii:         N * 4 bytes   (uint32_t)
//       tile_bboxes:   N * 16 bytes  (bm_splat_tile_bbox)
//       tiles_touched: N * 4 bytes   (uint32_t)
//   - bin_sort_encode:
//       sorted_keys:   min(M, max_isects) * 8 bytes (uint64_t, optional NULL)
//       sorted_vals:   min(M, max_isects) * 4 bytes (uint32_t)
//       tile_ranges:   num_tiles * 8 bytes          (bm_splat_tile_range)
//       isect_count:   4 bytes                      (uint32_t[1]: exact M)
//   - raster_fwd_encode:
//       out_rgb:       H * W * 12 bytes (float[3])
//       final_T:       H * W * 4 bytes  (float, optional NULL)
//       n_contrib:     H * W * 4 bytes  (uint32_t, optional NULL)
//   - raster_bwd_encode:
//       d_rgb:         N * 12 bytes (float[3])
//       d_opacity:     N * 4 bytes  (float)
//       d_mean2d:      N * 8 bytes  (float[2])
//       d_conic:       N * 12 bytes (float[3])
#define BM_SPLAT_MEAN2D_BYTES 8u
#define BM_SPLAT_CONIC_BYTES 12u
#define BM_SPLAT_RGB_BYTES 12u
#define BM_SPLAT_TILE_BBOX_BYTES 16u
#define BM_SPLAT_TILE_RANGE_BYTES 8u
#define BM_SPLAT_COUNT_U32_BYTES 4u

typedef enum bm_splat_mode {
    BM_SPLAT_AUTO = 0,
    BM_SPLAT_GPU = 1,
    BM_SPLAT_CPU = 2,
    BM_SPLAT_HETERO = 3
} bm_splat_mode;

// Camera extrinsics (row-major 4x4 world-to-camera matrix [W | t; 0 0 0 1])
// and pinhole intrinsics. Camera world position used for SH view direction is
// cam_pos = -W^T * t. Pixel (px, py) has center (px + 0.5f, py + 0.5f).
// tile_size must be 0 (defaults to BM_SPLAT_TILE_SIZE = 16) or 16.
typedef struct bm_splat_camera {
    float view[16];
    float fx;
    float fy;
    float cx;
    float cy;
    uint32_t width;
    uint32_t height;
    float near_z;
    uint32_t tile_size;
} bm_splat_camera;

// Half-open 16x16 screen-tile bounding box [tx_min, tx_max) x [ty_min, ty_max).
// Culled Gaussians store {0, 0, 0, 0} and tiles_touched = 0.
typedef struct bm_splat_tile_bbox {
    uint32_t tx_min;
    uint32_t ty_min;
    uint32_t tx_max;
    uint32_t ty_max;
} bm_splat_tile_bbox;

// Half-open sorted intersection range [start, end) for one 16x16 screen tile.
// Empty tiles store {0, 0}.
typedef struct bm_splat_tile_range {
    uint32_t start;
    uint32_t end;
} bm_splat_tile_range;

// Stage 1: 3D Gaussian EWA projection + degree-0..3 Spherical Harmonics.
typedef struct bm_splat_project_desc {
    uint32_t n_gaussians; // >= 1
    uint32_t sh_degree;   // 0..3 -> K = (sh_degree + 1)^2 in {1, 4, 9, 16}
    bm_splat_camera cam;
} bm_splat_project_desc;

// Stage 2: Tile-binning, 64-bit (tile_id, ordered_depth) stable radix sort,
// and tile range extraction.
typedef struct bm_splat_bin_sort_desc {
    uint32_t n_gaussians; // >= 1
    uint32_t width;       // 1 .. BM_SPLAT_MAX_DIM
    uint32_t height;      // 1 .. BM_SPLAT_MAX_DIM
    uint32_t tile_size;   // 0 or 16
    uint32_t max_isects;  // caller capacity of sorted_keys / sorted_vals
} bm_splat_bin_sort_desc;

// Stage 3 & 4: 16x16 tiled forward and backward alpha-blending rasterizers.
typedef struct bm_splat_raster_desc {
    uint32_t n_gaussians; // >= 1
    uint32_t n_isects;    // sorted_vals element capacity (>= max tile_range.end)
    uint32_t width;       // 1 .. BM_SPLAT_MAX_DIM
    uint32_t height;      // 1 .. BM_SPLAT_MAX_DIM
    uint32_t tile_size;   // 0 or 16
    float bg_rgb[3];      // finite background RGB color
} bm_splat_raster_desc;

// End-to-end render pipeline (project -> bin_sort -> raster_fwd).
// max_isects == 0 enables automatic capacity sizing; max_isects > 0 enforces
// a strict capacity bound and returns BM_ERR_RANGE if total M > max_isects.
typedef struct bm_splat_render_desc {
    uint32_t n_gaussians; // >= 1
    uint32_t sh_degree;   // 0..3
    uint32_t max_isects;  // 0 (auto) or explicit intersection cap
    bm_splat_camera cam;
    float bg_rgb[3];
} bm_splat_render_desc;

// Descriptor helpers and validators.
uint32_t bm_splat_sh_basis_count(uint32_t sh_degree);
uint32_t bm_splat_grid_x(uint32_t width);
uint32_t bm_splat_grid_y(uint32_t height);
uint32_t bm_splat_num_tiles(uint32_t width, uint32_t height);

// Exact IEEE-754 float32 to order-preserving uint32 bijection used in the low
// 32 bits of 64-bit tile-depth sort keys: (uint64_t(tile_id) << 32) | ord.
uint32_t bm_splat_depth_to_ordered_u32(float depth);

bm_status bm_splat_camera_check(const bm_splat_camera *cam);
bm_status bm_splat_project_desc_check(const bm_splat_project_desc *desc);
bm_status bm_splat_bin_sort_desc_check(const bm_splat_bin_sort_desc *desc);
bm_status bm_splat_raster_desc_check(const bm_splat_raster_desc *desc);
bm_status bm_splat_render_desc_check(const bm_splat_render_desc *desc);

// ---------------------------------------------------------------------------
// Direct CPU C11 Buffer Structs & API (10-Core Normal-Mode ARM64 NEON)
// threads == 0 selects automatic sizing; threads > BM_SPLAT_MAX_THREADS
// returns BM_ERR_RANGE. Safe for concurrent callers.
// ---------------------------------------------------------------------------

typedef struct bm_splat_project_cpu_in {
    const float *means3d;   // [N, 3]
    const float *quats;     // [N, 4] scalar-first (w, x, y, z)
    const float *scales;    // [N, 3] positive (sx, sy, sz)
    const float *opacities; // [N]
    const float *sh_coeffs; // [N, K, 3]
} bm_splat_project_cpu_in;

typedef struct bm_splat_project_cpu_out {
    float *mean2d;                   // [N, 2]
    float *conic;                    // [N, 3] (a, b, c)
    float *rgb;                      // [N, 3]
    float *depths;                   // [N]
    uint32_t *radii;                 // [N]
    bm_splat_tile_bbox *tile_bboxes; // [N]
    uint32_t *tiles_touched;         // [N]
} bm_splat_project_cpu_out;

typedef struct bm_splat_bin_sort_cpu_in {
    const float *depths;                   // [N]
    const bm_splat_tile_bbox *tile_bboxes; // [N]
    const uint32_t *tiles_touched;         // [N]
} bm_splat_bin_sort_cpu_in;

typedef struct bm_splat_bin_sort_cpu_out {
    uint64_t *sorted_keys;            // [max_isects] (optional NULL)
    uint32_t *sorted_vals;            // [max_isects]
    bm_splat_tile_range *tile_ranges; // [num_tiles]
} bm_splat_bin_sort_cpu_out;

typedef struct bm_splat_raster_fwd_cpu_in {
    const float *mean2d;                    // [N, 2]
    const float *conic;                     // [N, 3]
    const float *rgb;                       // [N, 3]
    const float *opacities;                 // [N]
    const uint32_t *sorted_vals;            // [n_isects] (may be NULL if 0)
    const bm_splat_tile_range *tile_ranges; // [num_tiles]
} bm_splat_raster_fwd_cpu_in;

typedef struct bm_splat_raster_fwd_cpu_out {
    float *out_rgb;      // [H, W, 3]
    float *final_T;      // [H, W] (optional NULL)
    uint32_t *n_contrib; // [H, W] (optional NULL)
} bm_splat_raster_fwd_cpu_out;

typedef struct bm_splat_raster_bwd_cpu_in {
    const float *mean2d;                    // [N, 2]
    const float *conic;                     // [N, 3]
    const float *rgb;                       // [N, 3]
    const float *opacities;                 // [N]
    const uint32_t *sorted_vals;            // [n_isects] (may be NULL if 0)
    const bm_splat_tile_range *tile_ranges; // [num_tiles]
    const float *final_T;                   // [H, W]
    const uint32_t *n_contrib;              // [H, W]
    const float *dL_dout;                   // [H, W, 3]
} bm_splat_raster_bwd_cpu_in;

// Gradient outputs are always zeroed internally by bm_*_splat_raster_bwd_f32.
typedef struct bm_splat_raster_bwd_cpu_out {
    float *d_rgb;     // [N, 3]
    float *d_opacity; // [N]
    float *d_mean2d;  // [N, 2]
    float *d_conic;   // [N, 3]
} bm_splat_raster_bwd_cpu_out;

bm_status bm_cpu_splat_project_f32(const bm_splat_project_desc *desc,
                                   const bm_splat_project_cpu_in *in,
                                   const bm_splat_project_cpu_out *out,
                                   uint32_t threads);

bm_status bm_cpu_splat_bin_sort(const bm_splat_bin_sort_desc *desc,
                                const bm_splat_bin_sort_cpu_in *in,
                                const bm_splat_bin_sort_cpu_out *out,
                                uint32_t *out_isect_count, uint32_t threads);

bm_status bm_cpu_splat_raster_fwd_f32(const bm_splat_raster_desc *desc,
                                      const bm_splat_raster_fwd_cpu_in *in,
                                      const bm_splat_raster_fwd_cpu_out *out,
                                      uint32_t threads);

bm_status bm_cpu_splat_raster_bwd_f32(const bm_splat_raster_desc *desc,
                                      const bm_splat_raster_bwd_cpu_in *in,
                                      const bm_splat_raster_bwd_cpu_out *out,
                                      uint32_t threads);

bm_status bm_cpu_splat_render_f32(const bm_splat_render_desc *desc,
                                  const bm_splat_project_cpu_in *in,
                                  const bm_splat_raster_fwd_cpu_out *out,
                                  uint32_t *out_isect_count, uint32_t threads);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core CPU) 3DGS Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_splat bm_gpu_splat;

typedef struct bm_splat_project_gpu_bufs {
    void *means3d;
    size_t means3d_off;
    void *quats;
    size_t quats_off;
    void *scales;
    size_t scales_off;
    void *opacities;
    size_t opacities_off;
    void *sh_coeffs;
    size_t sh_coeffs_off;

    void *mean2d;
    size_t mean2d_off;
    void *conic;
    size_t conic_off;
    void *rgb;
    size_t rgb_off;
    void *depths;
    size_t depths_off;
    void *radii;
    size_t radii_off;
    void *tile_bboxes;
    size_t tile_bboxes_off;
    void *tiles_touched;
    size_t tiles_touched_off;
} bm_splat_project_gpu_bufs;

typedef struct bm_splat_bin_sort_gpu_bufs {
    void *depths;
    size_t depths_off;
    void *tile_bboxes;
    size_t tile_bboxes_off;
    void *tiles_touched;
    size_t tiles_touched_off;

    void *sorted_keys; // optional NULL
    size_t sorted_keys_off;
    void *sorted_vals;
    size_t sorted_vals_off;
    void *tile_ranges;
    size_t tile_ranges_off;
    void *isect_count; // uint32_t[1] (4 B), optional NULL on blocking calls
    size_t isect_count_off;
} bm_splat_bin_sort_gpu_bufs;

typedef struct bm_splat_raster_fwd_gpu_bufs {
    void *mean2d;
    size_t mean2d_off;
    void *conic;
    size_t conic_off;
    void *rgb;
    size_t rgb_off;
    void *opacities;
    size_t opacities_off;
    void *sorted_vals; // may be NULL when desc->n_isects == 0
    size_t sorted_vals_off;
    void *tile_ranges;
    size_t tile_ranges_off;

    void *out_rgb;
    size_t out_rgb_off;
    void *final_T; // optional NULL
    size_t final_T_off;
    void *n_contrib; // optional NULL
    size_t n_contrib_off;
} bm_splat_raster_fwd_gpu_bufs;

typedef struct bm_splat_raster_bwd_gpu_bufs {
    void *mean2d;
    size_t mean2d_off;
    void *conic;
    size_t conic_off;
    void *rgb;
    size_t rgb_off;
    void *opacities;
    size_t opacities_off;
    void *sorted_vals; // may be NULL when desc->n_isects == 0
    size_t sorted_vals_off;
    void *tile_ranges;
    size_t tile_ranges_off;
    void *final_T;
    size_t final_T_off;
    void *n_contrib;
    size_t n_contrib_off;
    void *dL_dout;
    size_t dL_dout_off;

    void *d_rgb;
    size_t d_rgb_off;
    void *d_opacity;
    size_t d_opacity_off;
    void *d_mean2d;
    size_t d_mean2d_off;
    void *d_conic;
    size_t d_conic_off;
} bm_splat_raster_bwd_gpu_bufs;

typedef struct bm_splat_render_gpu_bufs {
    void *means3d;
    size_t means3d_off;
    void *quats;
    size_t quats_off;
    void *scales;
    size_t scales_off;
    void *opacities;
    size_t opacities_off;
    void *sh_coeffs;
    size_t sh_coeffs_off;

    void *out_rgb;
    size_t out_rgb_off;
    void *final_T; // optional NULL
    size_t final_T_off;
    void *n_contrib; // optional NULL
    size_t n_contrib_off;
} bm_splat_render_gpu_bufs;

// Creates a thread-safe Metal GPU and whole-machine 3D Gaussian Splatting
// engine. Either or both of device and queue may be NULL; passing both
// requires queue.device == device (else BM_ERR_ARG). Shaders compile at
// runtime under MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_splat_create(void *device, void *queue, bm_splat_mode mode,
                              bm_gpu_splat **out, char *message,
                              size_t message_size);

// Releases all Metal resources and scratch pools owned by eng. Accepts NULL.
void bm_gpu_splat_free(bm_gpu_splat *eng);

// Configures the GPU work fraction for BM_SPLAT_HETERO: gpu_frac in
// (0.0f, 1.0f) pins the split ratio, gpu_frac == 0.0f restores automatic
// adaptive balancing, and any non-finite or out-of-range value returns
// BM_ERR_ARG.
bm_status bm_gpu_splat_set_split(bm_gpu_splat *eng, float gpu_frac);

// Composable single-command-buffer GPU encoders (zero host waits). Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with aligned byte
// offsets (4-byte aligned for float/uint32 buffers, 8-byte aligned for
// sorted_keys uint64_t buffers). Recycle temporary scratch via a per-slot
// MTLSharedEvent pool with zero completion callbacks.

bm_status bm_gpu_splat_project_f32_encode(
    bm_gpu_splat *eng, void *command_buffer,
    const bm_splat_project_desc *desc,
    const bm_splat_project_gpu_bufs *bufs);

bm_status bm_gpu_splat_bin_sort_encode(
    bm_gpu_splat *eng, void *command_buffer,
    const bm_splat_bin_sort_desc *desc,
    const bm_splat_bin_sort_gpu_bufs *bufs);

bm_status bm_gpu_splat_raster_fwd_f32_encode(
    bm_gpu_splat *eng, void *command_buffer,
    const bm_splat_raster_desc *desc,
    const bm_splat_raster_fwd_gpu_bufs *bufs);

bm_status bm_gpu_splat_raster_bwd_f32_encode(
    bm_gpu_splat *eng, void *command_buffer,
    const bm_splat_raster_desc *desc,
    const bm_splat_raster_bwd_gpu_bufs *bufs);

// Blocking execution APIs honoring the mode chosen at bm_gpu_splat_create.
// Strictly reject MTLStorageModePrivate buffers (BM_ERR_ARG) on every active
// buffer slot when mode is BM_SPLAT_CPU or BM_SPLAT_HETERO; BM_SPLAT_AUTO
// routes private buffers to GPU. Safe for concurrent callers sharing eng.
// When gpu_ns_out is non-NULL and GPU execution occurred, writes pure GPU
// timestamp duration in nanoseconds (0.0 on pure CPU runs).

bm_status bm_gpu_splat_project_f32(bm_gpu_splat *eng,
                                   const bm_splat_project_desc *desc,
                                   const bm_splat_project_gpu_bufs *bufs,
                                   double *gpu_ns_out);

bm_status bm_gpu_splat_bin_sort(bm_gpu_splat *eng,
                                const bm_splat_bin_sort_desc *desc,
                                const bm_splat_bin_sort_gpu_bufs *bufs,
                                uint32_t *out_isect_count, double *gpu_ns_out);

bm_status bm_gpu_splat_raster_fwd_f32(bm_gpu_splat *eng,
                                      const bm_splat_raster_desc *desc,
                                      const bm_splat_raster_fwd_gpu_bufs *bufs,
                                      double *gpu_ns_out);

bm_status bm_gpu_splat_raster_bwd_f32(bm_gpu_splat *eng,
                                      const bm_splat_raster_desc *desc,
                                      const bm_splat_raster_bwd_gpu_bufs *bufs,
                                      double *gpu_ns_out);

bm_status bm_gpu_splat_render_f32(bm_gpu_splat *eng,
                                  const bm_splat_render_desc *desc,
                                  const bm_splat_render_gpu_bufs *bufs,
                                  uint32_t *out_isect_count,
                                  double *gpu_ns_out);

#ifdef __cplusplus
}
#endif

#endif
