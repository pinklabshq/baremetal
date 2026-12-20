// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_PBR_H
#define BAREMETAL_PBR_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Physically based Monte Carlo rendering across the 10-core NEON CPU, the
// runtime-compiled Metal GPU, and both at once on unified memory:
//
//   1. build_bvh: a flattened BVH2 over a triangle soup. Every node holds the
//      boxes of both children, so a traversal step tests two boxes from one
//      64-byte record. The CPU builds top-down with a 16-bin surface area
//      heuristic (leaves of up to BM_PBR_LEAF_MAX triangles, object-median
//      splits below depth 40); the GPU sorts 30-bit Morton codes of the
//      centroids, links a Karras radix tree and refits the boxes bottom-up
//      (one triangle a leaf, max(1, n_tri - 1) nodes). Both write the
//      triangles in leaf order as bm_pbr_tri records and the permutation from
//      leaf order back to input order.
//
//   2. trace_primary: one camera ray (or caller ray) a pixel through the BVH
//      into a G-buffer: hit distance, triangle, barycentrics, normal, view
//      direction, material channels, world position and motion vectors.
//      Closest hits break ties on equal t by the lower input triangle index,
//      so every tree, device and traversal order reports the same triangle.
//
//   3. direct_mis: direct light at every G-buffer hit from the emissive
//      triangles: next-event estimation picks a light from a Walker alias
//      table in proportion to its power and a point uniformly on it, the BSDF
//      samples the GGX visible normals (Heitz 2018) or the cosine, and the
//      two combine under Veach's power heuristic. Shadow and BSDF rays use the
//      BVH.
//
//   4. restir_di: reservoir resampling for many lights (Bitterli et al. 2020):
//      candidates initial candidates per pixel resampled by the unshadowed
//      target luminance(f Le G), a shadow ray on the survivor, temporal reuse
//      through the motion vectors and one spatial pass over n_spatial
//      neighbours. Reservoirs combine under the generalized balance heuristic
//      with visibility in every target, so occluded neighbours cannot bias the
//      estimate; the extra shadow rays are what that costs.
//
//   5. pathtrace: multi-bounce path tracing (1 to 8 bounces) with Lambertian,
//      GGX metal/dielectric and mirror materials, next-event estimation with
//      power-heuristic MIS at every non-delta vertex and Russian roulette on
//      the throughput from the third vertex on.
//
//   6. svgf_denoise: spatiotemporal variance-guided filtering (Schied et al.
//      2017): reprojection with normal and depth rejection, luminance moment
//      history, a 3x3 spatial variance estimate while the history is shorter
//      than four frames, and five 5x5 a-trous passes (steps 1, 2, 4, 8, 16)
//      with normal, depth and luminance edge-stopping weights. The output of
//      the first pass becomes the colour history.
//
//   7. BM_PBR_HETERO splits pixel rows (operations 2-6) between the GPU and
//      the CPU. The split row and every output's row stride land on 128-byte
//      boundaries; when no row step does, the call runs whole on one device.
//      Resampling and denoising read neighbours, so each device also computes
//      the rows of halo around its share that its own rows depend on. The
//      fraction is calibrated from GPU timestamps and CPU wall time and
//      recalibrated every 64 calls; a fraction below 0.1, or a split whose
//      wall time does not beat the CPU alone, runs the call on the CPU, and
//      while the CPU keeps winning the re-probe interval doubles up to 4096
//      calls. build_bvh runs whole on the GPU under BM_PBR_HETERO.
//
// Arithmetic: both engines evaluate the same expressions in the same order
// with contraction off and explicit fused multiply-adds, use correctly
// rounded division and square root, and use their own polynomial exp, log
// and sincos, so the CPU and the GPU agree bit for bit on every output except
// where the Metal GPU flushes a subnormal intermediate to zero.
//
// Random numbers: Philox-4x32-10 keyed by the view seed, with the counter
// (pixel, frame, sample, draw) giving every pixel and sample its own stream.
//
// Conventions: triangles are two-sided for hits, shading (the normal faces
// the incoming ray) and emission. Images are row-major from the top-left
// pixel. Radiance outputs are 4 floats a pixel (rgb, then 1 for a hit and 0
// for a miss). Material indices past n_mat read material n_mat - 1.
//
// Status priority, first match wins: BM_ERR_ARG (NULL handle or pointer,
// command buffer of another device), BM_ERR_RANGE (params, sizes, counts,
// enumerations or configuration out of range), BM_ERR_ARG
// (MTLStorageModePrivate buffer under BM_PBR_CPU or BM_PBR_HETERO, buffer
// too small, misaligned offset, overlapping input and output),
// BM_ERR_NONFINITE (a non-finite or out-of-range vertex, camera or
// material value).

#define BM_PBR_MAX_THREADS 16u
#define BM_PBR_MAX_TRIS 4194304u
#define BM_PBR_MAX_MATERIALS 65536u
#define BM_PBR_MAX_LIGHTS 1048576u
#define BM_PBR_MAX_DIM 16384u
#define BM_PBR_MAX_PIXELS 33554432u
#define BM_PBR_MAX_SPP 4096u
#define BM_PBR_MAX_BOUNCES 8u
#define BM_PBR_LEAF_MAX 4u
#define BM_PBR_MAX_DEPTH 64u
#define BM_PBR_MAX_CANDIDATES 32u
#define BM_PBR_MAX_SPATIAL 4u
#define BM_PBR_MAX_RADIUS 64.0f
#define BM_PBR_INVALID 0xFFFFFFFFu
// Vertex and camera coordinates must lie in [-BM_PBR_COORD_MAX,
// BM_PBR_COORD_MAX].
#define BM_PBR_COORD_MAX 1.0e6f
// GGX roughness is the microfacet alpha, in [BM_PBR_MIN_ROUGHNESS, 1].
#define BM_PBR_MIN_ROUGHNESS 0.02f

typedef enum bm_pbr_mode {
    BM_PBR_AUTO = 0,
    BM_PBR_GPU = 1,
    BM_PBR_CPU = 2,
    BM_PBR_HETERO = 3
} bm_pbr_mode;

// bm_pbr_material.type
enum {
    BM_PBR_LAMBERT = 0, // albedo / pi
    BM_PBR_GGX = 1,     // metallic blend of a conductor and a dielectric
    BM_PBR_MIRROR = 2   // perfect specular reflection, the alpha -> 0 limit
};

// bm_pbr_material.flags: add the Kulla-Conty multiple-scattering lobe to the
// GGX specular lobes, so a white conductor reflects all light at any
// roughness.
#define BM_PBR_MAT_MULTISCATTER 1u

// direct_mis strategies.
enum {
    BM_PBR_MIS = 0,       // light and BSDF samples, power heuristic
    BM_PBR_BSDF_ONLY = 1, // BSDF samples alone
    BM_PBR_NEE_ONLY = 2   // light samples alone
};

// bm_pbr_view.flags
#define BM_PBR_VIEW_PREV 1u   // prev holds last frame's camera
#define BM_PBR_VIEW_JITTER 2u // pathtrace jitters each sample in its pixel

// restir_di flags
#define BM_PBR_RESTIR_TEMPORAL 1u

// NULL selects defaults. threads == 0 uses every performance core; values
// above BM_PBR_MAX_THREADS return BM_ERR_RANGE. flags must be 0.
typedef struct bm_pbr_params {
    uint32_t threads;
    uint32_t flags;
} bm_pbr_params;

// Filled by synchronous bm_gpu_pbr_* calls when info != NULL. Asking for it
// makes the call wait for GPU timestamps; pass NULL in timed loops.
// gpu_items and cpu_items count triangles (build_bvh) or image rows run on
// each device.
typedef struct bm_pbr_info {
    double gpu_ns;
    uint64_t bytes_in;
    uint64_t bytes_out;
    uint64_t gpu_items;
    uint64_t cpu_items;
} bm_pbr_info;

// One BVH2 node: the boxes of both children. A child with count > 0 is a
// leaf of count triangles from index first (left/right) of the packed
// triangles; count == 0 makes left/right a node index, and BM_PBR_INVALID
// marks a missing child (only the root of a one-leaf tree has one). Node 0
// is the root.
typedef struct bm_pbr_bvh_node {
    float lmin[3];
    uint32_t left;
    float lmax[3];
    uint32_t lcount;
    float rmin[3];
    uint32_t right;
    float rmax[3];
    uint32_t rcount;
} bm_pbr_bvh_node;

// A triangle in leaf order: first vertex, the two edges from it (the
// Moller-Trumbore form), its input index and its material index.
typedef struct bm_pbr_tri {
    float v0[3];
    uint32_t id;
    float e1[3];
    uint32_t mat;
    float e2[3];
    uint32_t pad;
} bm_pbr_tri;

// albedo in [0, 1]; roughness is the GGX alpha (BM_PBR_GGX only); emission
// is non-negative radiance; metallic in [0, 1] blends the conductor
// (F0 = albedo) with the dielectric (F0 from ior over a Lambertian base);
// ior in [1, 3]; flags is 0 or BM_PBR_MAT_MULTISCATTER.
typedef struct bm_pbr_material {
    float albedo[3];
    float roughness;
    float emission[3];
    float metallic;
    float ior;
    uint32_t type;
    uint32_t flags;
    uint32_t pad;
} bm_pbr_material;

// An emissive triangle and its Walker alias entry: picking light i means
// drawing j uniformly, then j with probability q and alias otherwise. prob
// is the light's share of the total power luminance(le) * area.
typedef struct bm_pbr_light {
    float v0[3];
    float area;
    float e1[3];
    float prob;
    float e2[3];
    float q;
    float le[3];
    uint32_t alias;
} bm_pbr_light;

// A pinhole (aperture == 0) or thin-lens camera. vfov is the vertical field
// of view in radians, in (0, 3); aperture is the lens radius and focus_dist
// the distance to the plane in focus.
typedef struct bm_pbr_camera {
    float eye[3];
    float vfov;
    float target[3];
    float aperture;
    float up[3];
    float focus_dist;
} bm_pbr_camera;

// A caller ray: hits are searched for in [tmin, tmax].
typedef struct bm_pbr_ray {
    float org[3];
    float tmin;
    float dir[3];
    float tmax;
} bm_pbr_ray;

// One G-buffer pixel. A miss has tri_id BM_PBR_INVALID, hit_t -1 and zeros
// elsewhere except wo. normal is the geometric normal facing the viewer, wo
// the direction back to the viewer, motion the offset in pixels from this
// pixel's centre to where its point was in the previous view (0 without
// one; 2^30 in both components when the point was behind that camera).
typedef struct bm_pbr_gbuffer {
    float pos[3];
    float hit_t;
    float normal[3];
    uint32_t tri_id;
    float wo[3];
    uint32_t mat_id;
    float albedo[3];
    float roughness;
    float bary[2];
    float metallic;
    float pad0;
    float motion[2];
    float pad1[2];
} bm_pbr_gbuffer;

// A ReSTIR reservoir: the chosen light and barycentric point on it, its
// contribution weight W, its confidence M and its target at the owning
// pixel. light == BM_PBR_INVALID is empty.
typedef struct bm_pbr_reservoir {
    uint32_t light;
    float u;
    float v;
    float W;
    float M;
    float p_hat;
    float pad[2];
} bm_pbr_reservoir;

// SVGF history a pixel: accumulated colour (rgb, then 1) and the luminance
// moments (mean, mean of squares, history length, 0).
typedef struct bm_pbr_svgf_history {
    float color[4];
    float moments[4];
} bm_pbr_svgf_history;

// The image and its random streams. width * height <= BM_PBR_MAX_PIXELS.
typedef struct bm_pbr_view {
    uint32_t width;
    uint32_t height;
    uint64_t seed;
    uint32_t frame;
    uint32_t flags;
    bm_pbr_camera cam;
    bm_pbr_camera prev;
} bm_pbr_view;

// candidates in [1, BM_PBR_MAX_CANDIDATES]; n_spatial in
// [0, BM_PBR_MAX_SPATIAL]; radius in [1, BM_PBR_MAX_RADIUS] pixels;
// history_cap in [1, 64] caps a reused reservoir's M at history_cap *
// candidates; flags 0 or BM_PBR_RESTIR_TEMPORAL.
typedef struct bm_pbr_restir_cfg {
    uint32_t candidates;
    uint32_t n_spatial;
    float radius;
    uint32_t history_cap;
    uint32_t flags;
} bm_pbr_restir_cfg;

// alpha_color and alpha_moments in (0, 1] are the exponential blend floors;
// sigma_l > 0 scales the luminance stop by the filtered standard deviation;
// sigma_z > 0 scales the depth stop by the depth gradient; the normal stop
// is max(0, dot)^128; levels in [1, 5] a-trous passes.
typedef struct bm_pbr_svgf_cfg {
    float alpha_color;
    float alpha_moments;
    float sigma_l;
    float sigma_z;
    uint32_t levels;
} bm_pbr_svgf_cfg;

// A scene on the host: the BVH and packed triangles of build_bvh, the
// materials, and the alias-table lights of bm_pbr_lights_build (light_power
// is the total it returns). env is the radiance of rays that leave the scene.
typedef struct bm_pbr_scene {
    uint32_t n_tri;
    uint32_t n_nodes;
    uint32_t n_mat;
    uint32_t n_light;
    const bm_pbr_bvh_node *nodes;
    const bm_pbr_tri *tris;
    const bm_pbr_material *mats;
    const bm_pbr_light *lights;
    float light_power;
    float env[3];
} bm_pbr_scene;

// The same scene in Metal buffers (bridged id<MTLBuffer>) at byte offsets
// that are multiples of 4. lights may be NULL when n_light == 0.
typedef struct bm_pbr_gpu_scene {
    uint32_t n_tri;
    uint32_t n_nodes;
    uint32_t n_mat;
    uint32_t n_light;
    void *nodes;
    size_t nodes_off;
    void *tris;
    size_t tris_off;
    void *mats;
    size_t mats_off;
    void *lights;
    size_t lights_off;
    float light_power;
    float env[3];
} bm_pbr_gpu_scene;

// ---------------------------------------------------------------------------
// Pure helpers
// ---------------------------------------------------------------------------

bm_status bm_pbr_params_check(const bm_pbr_params *params);
bm_status bm_pbr_material_check(const bm_pbr_material *mat);
bm_status bm_pbr_view_check(const bm_pbr_view *view);
bm_status bm_pbr_restir_cfg_check(const bm_pbr_restir_cfg *cfg);
bm_status bm_pbr_svgf_cfg_check(const bm_pbr_svgf_cfg *cfg);
bm_pbr_restir_cfg bm_pbr_restir_cfg_default(void);
bm_pbr_svgf_cfg bm_pbr_svgf_cfg_default(void);

// Philox-4x32-10.
void bm_pbr_philox4x32(const uint32_t ctr[4], const uint32_t key[2],
                       uint32_t out[4]);

// Two-sided Moller-Trumbore against a packed triangle with the engines'
// arithmetic. Returns 1 and fills t, u, v for a hit in [tmin, tmax].
int bm_pbr_intersect(const bm_pbr_tri *tri, const float org[3],
                     const float dir[3], float tmin, float tmax, float *t,
                     float *u, float *v);

// The engines' camera ray through pixel (x, y): the pixel centre, and for a
// thin lens the lens point of the pixel's stream. dir is normalized.
bm_status bm_pbr_camera_ray(const bm_pbr_view *view, uint32_t x, uint32_t y,
                            float org[3], float dir[3]);

// Directional albedo of the single-scattering GGX lobe with F = 1 at
// cos_o in (0, 1] and alpha in [BM_PBR_MIN_ROUGHNESS, 1], interpolated from
// the table the multiple-scattering lobe uses, and that table's
// cosine-weighted hemispherical average.
float bm_pbr_ggx_albedo(float cos_o, float alpha);
float bm_pbr_ggx_albedo_avg(float alpha);

// Packed triangle of input triangle tri (9 floats) with material mat.
void bm_pbr_pack_tri(const float tri[9], uint32_t id, uint32_t mat,
                     bm_pbr_tri *out);

// Lights of a triangle soup: every triangle whose material emits, in input
// order, with a Walker alias table over luminance(emission) * area. With
// out == NULL only *n_light and *power are written; otherwise cap must hold
// them. Zero-area emitters are skipped.
bm_status bm_pbr_lights_build(uint32_t n_tri, const float *tri,
                              const uint32_t *tri_mat, uint32_t n_mat,
                              const bm_pbr_material *mats, bm_pbr_light *out,
                              uint32_t cap, uint32_t *n_light, float *power);

// Structural check of a BVH over the n_tri input triangles: perm is a
// permutation of [0, n_tri), tris[i] packs input triangle perm[i], every
// triangle lies inside its leaf box, every child box lies inside the box its
// parent stores for it, every node is reached once from the root, leaves
// cover [0, n_tri) once, and no path is deeper than BM_PBR_MAX_DEPTH.
// Writes the deepest leaf depth to depth when it is not NULL. Returns
// BM_ERR_MISMATCH on the first violation.
bm_status bm_pbr_bvh_check(uint32_t n_tri, const float *tri,
                           uint32_t n_nodes, const bm_pbr_bvh_node *nodes,
                           const bm_pbr_tri *tris, const uint32_t *perm,
                           uint32_t *depth);

// ---------------------------------------------------------------------------
// CPU (10-core NEON)
// ---------------------------------------------------------------------------

// tri: n_tri * 9 floats (v0, v1, v2); tri_mat: n_tri material indices or
// NULL for 0. nodes holds max(1, n_tri - 1) entries, tris and perm n_tri.
bm_status bm_cpu_pbr_build_bvh_f32(uint32_t n_tri, const float *tri,
                                   const uint32_t *tri_mat,
                                   bm_pbr_bvh_node *nodes, bm_pbr_tri *tris,
                                   uint32_t *perm, uint32_t *n_nodes,
                                   const bm_pbr_params *params);

// rays == NULL traces view->cam; otherwise width * height caller rays.
bm_status bm_cpu_pbr_trace_primary_f32(const bm_pbr_scene *scene,
                                       const bm_pbr_view *view,
                                       const bm_pbr_ray *rays,
                                       bm_pbr_gbuffer *gbuf,
                                       const bm_pbr_params *params);

// spp in [1, BM_PBR_MAX_SPP]; radiance holds width * height * 4 floats.
bm_status bm_cpu_pbr_direct_mis_f32(const bm_pbr_scene *scene,
                                    const bm_pbr_view *view, uint32_t spp,
                                    uint32_t strategy,
                                    const bm_pbr_gbuffer *gbuf,
                                    float *radiance,
                                    const bm_pbr_params *params);

// prev_gbuf and prev_res are last frame's G-buffer and reservoirs (both
// NULL, or BM_PBR_RESTIR_TEMPORAL clear, for no temporal reuse). res_out
// receives this frame's reservoirs for the next call.
bm_status bm_cpu_pbr_restir_di_f32(const bm_pbr_scene *scene,
                                   const bm_pbr_view *view,
                                   const bm_pbr_restir_cfg *cfg,
                                   const bm_pbr_gbuffer *gbuf,
                                   const bm_pbr_gbuffer *prev_gbuf,
                                   const bm_pbr_reservoir *prev_res,
                                   bm_pbr_reservoir *res_out, float *radiance,
                                   const bm_pbr_params *params);

// max_bounces in [1, BM_PBR_MAX_BOUNCES] scattering events a path.
bm_status bm_cpu_pbr_pathtrace_f32(const bm_pbr_scene *scene,
                                   const bm_pbr_view *view, uint32_t spp,
                                   uint32_t max_bounces, float *radiance,
                                   const bm_pbr_params *params);

// color: width * height * 4 floats of noisy radiance. prev_gbuf and hist_in
// are both NULL on a first frame. hist_out and out must not overlap the
// inputs.
bm_status bm_cpu_pbr_svgf_denoise_f32(
    uint32_t width, uint32_t height, const bm_pbr_svgf_cfg *cfg,
    const float *color, const bm_pbr_gbuffer *gbuf,
    const bm_pbr_gbuffer *prev_gbuf, const bm_pbr_svgf_history *hist_in,
    bm_pbr_svgf_history *hist_out, float *out, const bm_pbr_params *params);

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine engine (void * takes bridged id<MTLDevice>,
// id<MTLCommandQueue>, id<MTLCommandBuffer> and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_pbr bm_gpu_pbr;

// device and queue may be NULL; when both are given queue.device must be
// device. Shaders compile at runtime into a per-device cache.
bm_status bm_gpu_pbr_create(void *device, void *queue, bm_pbr_mode mode,
                            bm_gpu_pbr **out, char *message,
                            size_t message_size);

void bm_gpu_pbr_free(bm_gpu_pbr *ctx);

// 0 < gpu_frac < 1 fixes the HETERO GPU share; gpu_frac == 0 restores
// adaptive calibration. Anything else returns BM_ERR_ARG.
bm_status bm_gpu_pbr_set_split(bm_gpu_pbr *ctx, float gpu_frac);

// Single-command-buffer encoders. They never wait: temporary state comes
// from a per-slot pool whose slots are released by an MTLSharedEvent the
// command buffer signals, and every scratch buffer is reserved before the
// first compute encoder opens, so a failure leaves the command buffer
// untouched. Private and shared buffers are both accepted; every byte offset
// must be a multiple of 4. The GPU BVH always has max(1, n_tri - 1) nodes.
// Non-finite vertices give an unspecified tree here; the synchronous call
// reports them.

bm_status bm_gpu_pbr_build_bvh_f32_encode(
    bm_gpu_pbr *ctx, void *cb, uint32_t n_tri, void *tri_buf, size_t tri_off,
    void *mat_buf, size_t mat_off, void *nodes_buf, size_t nodes_off,
    void *tris_buf, size_t tris_off, void *perm_buf, size_t perm_off);

bm_status bm_gpu_pbr_trace_primary_f32_encode(
    bm_gpu_pbr *ctx, void *cb, const bm_pbr_gpu_scene *scene,
    const bm_pbr_view *view, void *rays_buf, size_t rays_off, void *gbuf_buf,
    size_t gbuf_off);

bm_status bm_gpu_pbr_direct_mis_f32_encode(
    bm_gpu_pbr *ctx, void *cb, const bm_pbr_gpu_scene *scene,
    const bm_pbr_view *view, uint32_t spp, uint32_t strategy, void *gbuf_buf,
    size_t gbuf_off, void *rad_buf, size_t rad_off);

bm_status bm_gpu_pbr_restir_di_f32_encode(
    bm_gpu_pbr *ctx, void *cb, const bm_pbr_gpu_scene *scene,
    const bm_pbr_view *view, const bm_pbr_restir_cfg *cfg, void *gbuf_buf,
    size_t gbuf_off, void *prev_gbuf_buf, size_t prev_gbuf_off,
    void *prev_res_buf, size_t prev_res_off, void *res_buf, size_t res_off,
    void *rad_buf, size_t rad_off);

bm_status bm_gpu_pbr_pathtrace_f32_encode(bm_gpu_pbr *ctx, void *cb,
                                          const bm_pbr_gpu_scene *scene,
                                          const bm_pbr_view *view,
                                          uint32_t spp, uint32_t max_bounces,
                                          void *rad_buf, size_t rad_off);

bm_status bm_gpu_pbr_svgf_denoise_f32_encode(
    bm_gpu_pbr *ctx, void *cb, uint32_t width, uint32_t height,
    const bm_pbr_svgf_cfg *cfg, void *color_buf, size_t color_off,
    void *gbuf_buf, size_t gbuf_off, void *prev_gbuf_buf, size_t prev_gbuf_off,
    void *hist_in_buf, size_t hist_in_off, void *hist_out_buf,
    size_t hist_out_off, void *out_buf, size_t out_off);

// Synchronous calls in the context's mode. Image and BVH buffers start at
// offset 0; scene buffers at their offsets. BM_PBR_CPU and BM_PBR_HETERO
// reject MTLStorageModePrivate buffers with BM_ERR_ARG; BM_PBR_GPU and
// BM_PBR_AUTO run them on the GPU. Contexts are safe to share between
// threads.

// mat_buf may be NULL. n_nodes receives the node count of the tree built.
bm_status bm_gpu_pbr_build_bvh_f32(bm_gpu_pbr *ctx, uint32_t n_tri,
                                   void *tri_buf, void *mat_buf,
                                   void *nodes_buf, void *tris_buf,
                                   void *perm_buf, uint32_t *n_nodes,
                                   const bm_pbr_params *params,
                                   bm_pbr_info *info);

bm_status bm_gpu_pbr_trace_primary_f32(bm_gpu_pbr *ctx,
                                       const bm_pbr_gpu_scene *scene,
                                       const bm_pbr_view *view, void *rays_buf,
                                       void *gbuf_buf,
                                       const bm_pbr_params *params,
                                       bm_pbr_info *info);

bm_status bm_gpu_pbr_direct_mis_f32(bm_gpu_pbr *ctx,
                                    const bm_pbr_gpu_scene *scene,
                                    const bm_pbr_view *view, uint32_t spp,
                                    uint32_t strategy, void *gbuf_buf,
                                    void *rad_buf, const bm_pbr_params *params,
                                    bm_pbr_info *info);

bm_status bm_gpu_pbr_restir_di_f32(
    bm_gpu_pbr *ctx, const bm_pbr_gpu_scene *scene, const bm_pbr_view *view,
    const bm_pbr_restir_cfg *cfg, void *gbuf_buf, void *prev_gbuf_buf,
    void *prev_res_buf, void *res_buf, void *rad_buf,
    const bm_pbr_params *params, bm_pbr_info *info);

bm_status bm_gpu_pbr_pathtrace_f32(bm_gpu_pbr *ctx,
                                   const bm_pbr_gpu_scene *scene,
                                   const bm_pbr_view *view, uint32_t spp,
                                   uint32_t max_bounces, void *rad_buf,
                                   const bm_pbr_params *params,
                                   bm_pbr_info *info);

bm_status bm_gpu_pbr_svgf_denoise_f32(
    bm_gpu_pbr *ctx, uint32_t width, uint32_t height,
    const bm_pbr_svgf_cfg *cfg, void *color_buf, void *gbuf_buf,
    void *prev_gbuf_buf, void *hist_in_buf, void *hist_out_buf, void *out_buf,
    const bm_pbr_params *params, bm_pbr_info *info);

#ifdef __cplusplus
}
#endif

#endif
