// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CAD_H
#define BAREMETAL_CAD_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine NURBS / B-spline CAD geometry, adaptive chordal-error surface
// tessellation, damped Newton closest-point projection, direct analytical
// ray-NURBS intersection, and CSG signed-distance-field + Marching Cubes
// isosurface extraction across 10-core normal-mode ARM64 NEON CPU, runtime-
// compiled Metal GPU (MTLMathModeSafe), and unified-memory concurrent
// execution (BM_CAD_HETERO), with zero Apple compute framework dependencies:
//
//   1. Batched Rational NURBS Curve Evaluation (bm_{cpu,gpu}_cad_curve_eval_f32):
//      Evaluates C(u) = (sum_i N_{i,p}(u) w_i P_i) / (sum_i N_{i,p}(u) w_i)
//      for degree p in [1, 7] via Cox-de Boor Algorithm A2.3 and rational
//      quotient rules up to 3rd derivative (C, C', C'', C'''), outputting
//      positions, derivatives, normalized tangent T, curvature kappa =
//      ||C' x C''|| / ||C'||^3, and torsion tau = ((C' x C'') . C''') /
//      ||C' x C''||^2.
//
//   2. Batched Tensor-Product Rational NURBS Surface Evaluation
//      (bm_{cpu,gpu}_cad_surf_eval_f32):
//      Evaluates S(u, v) for degrees p, q in [1, 7], computing S, partial
//      derivatives S_u, S_v, S_uu, S_uv, S_vv, normalized outward normal
//      n = (S_u x S_v) / ||S_u x S_v||, first and second fundamental forms
//      (E, F, G) and (L, M, N), Gaussian curvature K = (L N - M^2) /
//      (E G - F^2), mean curvature H = (E N - 2 F M + G L) / (2 (E G - F^2)),
//      and principal curvatures kappa1 >= kappa2.
//
//   3. Adaptive Chordal-Error NURBS Surface Tessellation
//      (bm_{cpu,gpu}_cad_surf_tessellate_f32):
//      Computes deterministic per-patch (nu, nv) subdivision counts from
//      curvature bounds so triangle midpoints stay within chord_tol, performs
//      deterministic prefix-sum compaction, and emits a watertight CCW indexed
//      triangle mesh with analytical surface normals inside one command buffer.
//
//   4. Damped Gauss-Newton / Newton-Raphson Closest-Point Projection
//      (bm_{cpu,gpu}_cad_closest_point_f32):
//      Projects 3D query points onto batched rational NURBS patches to minimize
//      0.5 * ||S(u, v) - P||^2 using convex-hull AABB lower-bound pruning,
//      precomputed multi-seed grid initialization, and active-set damped 2x2
//      Newton-Raphson with SPD Gauss-Newton fallback and backtracking.
//
//   5. Direct Analytical Ray-NURBS Surface Intersection
//      (bm_{cpu,gpu}_cad_ray_nurbs_f32):
//      Intersects 3D rays r(t) = o + t d directly against rational NURBS
//      patches without proxy-mesh tessellation using convex-hull BVH2 culling,
//      conservative curvature-padded sub-patch AABBs (-Infinity-safe slab
//      padding), and orthogonal-plane Kajiya / Martin 2D Newton-Raphson.
//
//   6. CSG Signed-Distance-Field Evaluation & Parallel Marching Cubes
//      (bm_{cpu,gpu}_cad_csg_sdf_mc_f32):
//      Evaluates flat RPN CSG trees (sphere, box, rounded box, cylinder,
//      capped cone, torus, capsule, plane; exact and smooth Boolean union,
//      intersection, difference; rigid + uniform-scale affine scopes) on a 3D
//      grid and extracts a closed-manifold indexed triangle mesh via a
//      complement-consistent 256-case Marching Cubes table, bracketed edge
//      secant zero-crossing refinement, and central-difference SDF normals
//      inside one command buffer.
//
// Control-point contract:
//   - Every NURBS control point is a 4-float tuple (x, y, z, w) storing 3D
//     Euclidean coordinates (x, y, z) and a strictly positive rational weight
//     w > 0 (non-rational B-splines use w = 1.0f). Internally the engine forms
//     homogeneous coordinates with exact power-of-two ldexp scaling so extreme
//     scales (1e-18f .. 1e18f) evaluate without float32 overflow or FTZ zeroing.
//
// Knot-vector contract:
//   - Non-decreasing finite float32 arrays of length n_ctrl + degree + 1 with
//     strictly positive domain U[degree] < U[n_ctrl]. Clamped, open, periodic,
//     and general non-decreasing knot vectors are all supported.
//
// Status priority:
//   - Structural / NULL / alignment / bounds / overlap errors return BM_ERR_ARG
//     (descriptor out-of-range fields return BM_ERR_RANGE).
//   - Data validation errors inside buffers strictly prioritize
//     BM_ERR_NONFINITE over BM_ERR_RANGE across all modes and whether info is
//     NULL or non-NULL.

#define BM_CAD_MAX_THREADS 16u
#define BM_CAD_MAX_DEGREE 7u
#define BM_CAD_MAX_CURVES 1048576u
#define BM_CAD_MAX_CURVE_CTRL 65536u
#define BM_CAD_MAX_PATCHES 65536u
#define BM_CAD_MAX_SURF_CTRL 256u
#define BM_CAD_MAX_SURF_CTRL_TOTAL 16384u
#define BM_CAD_MAX_EVALS 16777216u
#define BM_CAD_MAX_TESS_DIV 1024u
#define BM_CAD_MAX_NEWTON_ITERS 64u
#define BM_CAD_MAX_SEED_GRID 32u
#define BM_CAD_MAX_RAY_SUBGRID 16u
#define BM_CAD_MAX_CSG_OPS 128u
#define BM_CAD_MAX_CSG_STACK 32u
#define BM_CAD_MAX_CSG_XFORM 8u
#define BM_CAD_MAX_GRID_DIM 1024u
#define BM_CAD_MAX_GRID_VOXELS 67108864u
#define BM_CAD_INVALID 0xFFFFFFFFu
#define BM_CAD_SUMMARY_FLOATS 4u

// Common flags for NURBS descriptors:
// When set, knots (or knots_u and knots_v) hold one knot vector shared by
// every curve or patch in the batch instead of one per curve/patch.
#define BM_CAD_FLAG_SHARED_KNOTS (1u << 0)

// CSG Marching Cubes flags:
// When set, skip the 2-step bracketed edge secant polish and use pure linear
// edge interpolation.
#define BM_CAD_CSG_FLAG_LINEAR_ONLY (1u << 0)

typedef enum bm_cad_mode {
    BM_CAD_AUTO = 0,
    BM_CAD_GPU = 1,
    BM_CAD_CPU = 2,
    BM_CAD_HETERO = 3
} bm_cad_mode;

// Flat RPN CSG opcodes.
// Primitives push 1 signed distance using the current transformed point p and
// subtract the inline center (params[4], params[5], params[6]):
//   SPHERE:       p0 = radius (> 0)
//   BOX:          (p0, p1, p2) = half-extents (> 0)
//   ROUNDED_BOX:  (p0, p1, p2) = inner half-extents (> 0), p3 = corner radius (>= 0)
//   CYLINDER:     p0 = radius (> 0), p1 = half-height (> 0) along Z
//   CONE:         p0 = base radius (> 0), p1 = height (> 0), base at -h/2, apex at +h/2
//   TORUS:        p0 = major radius R (> 0), p1 = minor radius r (> 0) in XY plane
//   CAPSULE:      p0 = radius (> 0), p1 = half-segment length (>= 0) along Z
//   PLANE:        (p0, p1, p2) = non-zero normal (auto-normalized), p3 = offset
// Boolean ops pop b then a and push the combined distance:
//   UNION:        min(a, b)
//   INTERSECT:    max(a, b)
//   DIFF:         max(a, -b)  (A minus B)
//   SMOOTH_UNION: p0 = k (> 0) quadratic polynomial smin(a, b, k)
//   SMOOTH_INTER: p0 = k (> 0) quadratic polynomial smax(a, b, k)
//   SMOOTH_DIFF:  p0 = k (> 0) quadratic polynomial smax(a, -b, k)
// Affine transform scope:
//   PUSH_XFORM:   params[0..11] = row-major 3x4 inverse transform (R_inv | t_inv),
//                 params[12] = uniform scale (> 0; 0.0f selects 1.0f)
//   POP_XFORM:    restores point stack and multiplies top distance by popped scale
typedef enum bm_cad_csg_opcode {
    BM_CAD_CSG_SPHERE = 0,
    BM_CAD_CSG_BOX = 1,
    BM_CAD_CSG_ROUNDED_BOX = 2,
    BM_CAD_CSG_CYLINDER = 3,
    BM_CAD_CSG_CONE = 4,
    BM_CAD_CSG_TORUS = 5,
    BM_CAD_CSG_CAPSULE = 6,
    BM_CAD_CSG_PLANE = 7,
    BM_CAD_CSG_UNION = 8,
    BM_CAD_CSG_INTERSECT = 9,
    BM_CAD_CSG_DIFF = 10,
    BM_CAD_CSG_SMOOTH_UNION = 11,
    BM_CAD_CSG_SMOOTH_INTER = 12,
    BM_CAD_CSG_SMOOTH_DIFF = 13,
    BM_CAD_CSG_PUSH_XFORM = 14,
    BM_CAD_CSG_POP_XFORM = 15
} bm_cad_csg_opcode;

// Threads (0 = every performance core; > BM_CAD_MAX_THREADS -> BM_ERR_RANGE)
// and flags (must be 0). Passing NULL selects defaults.
typedef struct bm_cad_params {
    uint32_t threads;
    uint32_t flags;
} bm_cad_params;

// Synchronous diagnostics filled when info != NULL. Pass NULL in timed loops
// to avoid synchronous GPU timestamp waits.
typedef struct bm_cad_info {
    uint64_t gpu_items;
    uint64_t cpu_items;
    double gpu_ns;
    double output_rms;
    double output_peak;
    uint32_t total_verts;
    uint32_t total_tris;
    uint32_t hit_or_conv_count;
    uint32_t pad;
} bm_cad_info;

// First and second fundamental forms of a surface point (32 bytes).
typedef struct bm_cad_surf_ff {
    float E;
    float F;
    float G;
    float L;
    float M;
    float N;
    float pad0;
    float pad1;
} bm_cad_surf_ff;

// A 3D ray for direct ray-NURBS intersection (32 bytes).
typedef struct bm_cad_ray {
    float org[3];
    float tmin;
    float dir[3];
    float tmax;
} bm_cad_ray;

// One direct ray-NURBS intersection result (48 bytes).
// On miss: patch == BM_CAD_INVALID, t == -1.0f, pos/normal/uv zeroed.
typedef struct bm_cad_ray_hit {
    float pos[3];
    float t;
    float normal[3];
    uint32_t patch;
    float uv[2];
    uint32_t iters;
    uint32_t pad;
} bm_cad_ray_hit;

// One flat RPN CSG instruction (80 bytes).
typedef struct bm_cad_csg_op {
    uint32_t opcode;
    uint32_t pad[3];
    float params[16];
} bm_cad_csg_op;

// 1. Batched rational NURBS curve evaluation descriptor.
typedef struct bm_cad_curve_desc {
    uint32_t n_curves;
    uint32_t n_ctrl;
    uint32_t degree;
    uint32_t n_eval;
    uint32_t flags;
} bm_cad_curve_desc;

// 2. Batched tensor-product rational NURBS surface evaluation descriptor.
typedef struct bm_cad_surf_desc {
    uint32_t n_patches;
    uint32_t nu_ctrl;
    uint32_t nv_ctrl;
    uint32_t deg_u;
    uint32_t deg_v;
    uint32_t n_eval;
    uint32_t flags;
} bm_cad_surf_desc;

// 3. Adaptive chordal-error NURBS surface tessellation descriptor.
typedef struct bm_cad_tess_desc {
    uint32_t n_patches;
    uint32_t nu_ctrl;
    uint32_t nv_ctrl;
    uint32_t deg_u;
    uint32_t deg_v;
    float chord_tol;
    uint32_t min_div;
    uint32_t max_div;
    uint32_t max_verts;
    uint32_t max_tris;
    uint32_t flags;
} bm_cad_tess_desc;

// 4. Damped Newton point-to-NURBS-surface closest-point descriptor.
typedef struct bm_cad_closest_desc {
    uint32_t n_patches;
    uint32_t nu_ctrl;
    uint32_t nv_ctrl;
    uint32_t deg_u;
    uint32_t deg_v;
    uint32_t n_queries;
    uint32_t seed_grid;
    uint32_t max_iters;
    float tol;
    uint32_t flags;
} bm_cad_closest_desc;

// 5. Direct analytical ray-NURBS intersection descriptor.
typedef struct bm_cad_ray_desc {
    uint32_t n_patches;
    uint32_t nu_ctrl;
    uint32_t nv_ctrl;
    uint32_t deg_u;
    uint32_t deg_v;
    uint32_t n_rays;
    uint32_t sub_grid;
    uint32_t max_iters;
    float tol;
    uint32_t flags;
} bm_cad_ray_desc;

// 6. CSG SDF evaluation + parallel Marching Cubes descriptor.
typedef struct bm_cad_csg_desc {
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_ops;
    float origin[3];
    float spacing[3];
    float iso_level;
    uint32_t max_verts;
    uint32_t max_tris;
    uint32_t flags;
} bm_cad_csg_desc;

// ---------------------------------------------------------------------------
// Validation & pure CAD geometry helpers
// ---------------------------------------------------------------------------

bm_status bm_cad_params_check(const bm_cad_params *params);
bm_status bm_cad_curve_desc_check(const bm_cad_curve_desc *desc);
bm_status bm_cad_surf_desc_check(const bm_cad_surf_desc *desc);
bm_status bm_cad_tess_desc_check(const bm_cad_tess_desc *desc);
bm_status bm_cad_closest_desc_check(const bm_cad_closest_desc *desc);
bm_status bm_cad_ray_desc_check(const bm_cad_ray_desc *desc);
bm_status bm_cad_csg_desc_check(const bm_cad_csg_desc *desc);
bm_status bm_cad_csg_ops_check(uint32_t n_ops, const bm_cad_csg_op *ops);

// Evaluates Cox-de Boor B-spline basis functions and derivatives up to
// max_deriv (<= 3) at parameter u in [knots[degree], knots[n_ctrl]].
// Writes the active knot span to *span_out and (max_deriv + 1) * (degree + 1)
// values into ders_out[k * (degree + 1) + j].
bm_status bm_cad_bspline_basis_f32(uint32_t degree, uint32_t n_ctrl,
                                   const float *knots, float u,
                                   uint32_t max_deriv, uint32_t *span_out,
                                   float *ders_out);

// Exact Boehm knot insertion in rational homogeneous space: inserts knot u_bar
// in [knots_in[degree], knots_in[n_ctrl]] into a curve of n_ctrl control
// points (x, y, z, w), producing (n_ctrl + 1) control points in ctrl_out and
// (n_ctrl + degree + 2) knots in knots_out.
bm_status bm_cad_curve_insert_knot_f32(uint32_t degree, uint32_t n_ctrl,
                                       const float *ctrl_in,
                                       const float *knots_in, float u_bar,
                                       float *ctrl_out, float *knots_out);

// Exact 9-point quadratic NURBS circle in the XY plane:
// writes 9 * 4 floats to ctrl_out (x, y, z, w) and 12 floats to knots_out.
bm_status bm_cad_make_circle_f32(const float center[3], float radius,
                                 float *ctrl_out, float *knots_out);

// Exact 6-patch pole-free Cobb biquartic rational sphere (degree 4 x 4,
// 5 x 5 control net per patch, outward normals everywhere):
// writes 6 * 25 * 4 floats to ctrl_out and 10 shared knots to knots_out.
bm_status bm_cad_make_sphere_cube6_f32(const float center[3], float radius,
                                       float *ctrl_out, float *knots_out);

// Exact 9 x 9 biquadratic rational NURBS torus (degree 2 x 2, outward normals):
// writes 81 * 4 floats to ctrl_out and 12 floats each to knots_u_out and
// knots_v_out.
bm_status bm_cad_make_torus_f32(const float center[3], float major_r,
                                float minor_r, float *ctrl_out,
                                float *knots_u_out, float *knots_v_out);

// ---------------------------------------------------------------------------
// CPU engine (10-core pure normal-mode ARM64 NEON)
// ---------------------------------------------------------------------------

// ctrl: [n_curves, n_ctrl, 4] float32 (x, y, z, w);
// knots: [1 or n_curves, n_ctrl + degree + 1] float32;
// u: [n_eval] float32; curve_ids: [n_eval] uint32_t or NULL;
// pos_out: [n_eval, 4] (required); d1_out, d2_out, tangent_out: [n_eval, 4] or NULL;
// kappa_out, tau_out: [n_eval] or NULL.
bm_status bm_cpu_cad_curve_eval_f32(const bm_cad_curve_desc *desc,
                                    const float *ctrl, const float *knots,
                                    const float *u, const uint32_t *curve_ids,
                                    float *pos_out, float *d1_out,
                                    float *d2_out, float *tangent_out,
                                    float *kappa_out, float *tau_out,
                                    const bm_cad_params *params,
                                    bm_cad_info *info);

// ctrl: [n_patches, nu_ctrl, nv_ctrl, 4] float32 (x, y, z, w);
// knots_u: [1 or n_patches, nu_ctrl + deg_u + 1];
// knots_v: [1 or n_patches, nv_ctrl + deg_v + 1];
// uv: [n_eval, 2] float32; patch_ids: [n_eval] uint32_t or NULL;
// pos_out: [n_eval, 4] (required);
// normal_out, du_out, dv_out, duu_out, duv_out, dvv_out: [n_eval, 4] or NULL;
// ff_out: [n_eval] bm_cad_surf_ff or NULL;
// curv_out: [n_eval, 4] {K, H, kappa1, kappa2} or NULL.
bm_status bm_cpu_cad_surf_eval_f32(
    const bm_cad_surf_desc *desc, const float *ctrl, const float *knots_u,
    const float *knots_v, const float *uv, const uint32_t *patch_ids,
    float *pos_out, float *normal_out, float *du_out, float *dv_out,
    float *duu_out, float *duv_out, float *dvv_out, bm_cad_surf_ff *ff_out,
    float *curv_out, const bm_cad_params *params, bm_cad_info *info);

// verts_out, normals_out: [max_verts, 4] (required);
// uvs_out: [max_verts, 2] or NULL;
// indices_out: [max_tris, 3] uint32_t (required);
// patch_divs_out: [n_patches, 2] uint32_t (nu, nv) or NULL;
// counts_out: [2] uint32_t {total_verts, total_tris} (required).
bm_status bm_cpu_cad_surf_tessellate_f32(
    const bm_cad_tess_desc *desc, const float *ctrl, const float *knots_u,
    const float *knots_v, float *verts_out, float *normals_out, float *uvs_out,
    uint32_t *indices_out, uint32_t *patch_divs_out, uint32_t *counts_out,
    const bm_cad_params *params, bm_cad_info *info);

// queries: [n_queries, 4] float32 (x, y, z, pad);
// patch_ids: [n_queries] uint32_t (per-query patch) or NULL (search all patches);
// uv_out: [n_queries, 2] (required);
// pos_out: [n_queries, 4] {Sx, Sy, Sz, dist} (required);
// normal_out: [n_queries, 4] or NULL;
// patch_out, iters_out: [n_queries] uint32_t or NULL.
bm_status bm_cpu_cad_closest_point_f32(
    const bm_cad_closest_desc *desc, const float *ctrl, const float *knots_u,
    const float *knots_v, const float *queries, const uint32_t *patch_ids,
    float *uv_out, float *pos_out, float *normal_out, uint32_t *patch_out,
    uint32_t *iters_out, const bm_cad_params *params, bm_cad_info *info);

// rays: [n_rays] bm_cad_ray; hits_out: [n_rays] bm_cad_ray_hit.
bm_status bm_cpu_cad_ray_nurbs_f32(const bm_cad_ray_desc *desc,
                                   const float *ctrl, const float *knots_u,
                                   const float *knots_v,
                                   const bm_cad_ray *rays,
                                   bm_cad_ray_hit *hits_out,
                                   const bm_cad_params *params,
                                   bm_cad_info *info);

// ops: [n_ops] bm_cad_csg_op;
// sdf_out: [nx * ny * nz] float32 (Z-major: (iz * ny + iy) * nx + ix) or NULL;
// verts_out, normals_out: [max_verts, 4] (required);
// indices_out: [max_tris, 3] uint32_t (required);
// counts_out: [2] uint32_t {total_verts, total_tris} (required).
bm_status bm_cpu_cad_csg_sdf_mc_f32(const bm_cad_csg_desc *desc,
                                    const bm_cad_csg_op *ops, float *sdf_out,
                                    float *verts_out, float *normals_out,
                                    uint32_t *indices_out,
                                    uint32_t *counts_out,
                                    const bm_cad_params *params,
                                    bm_cad_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine HETERO engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
// id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------
//
// Buffer semantics:
//   - BM_CAD_CPU and BM_CAD_HETERO require MTLStorageModeShared buffers and
//     reject MTLStorageModePrivate buffers with BM_ERR_ARG.
//   - BM_CAD_GPU, BM_CAD_AUTO, and all composable _encode APIs accept both
//     MTLStorageModeShared and MTLStorageModePrivate buffers.
//   - All _encode byte offsets must be multiples of 4 and satisfy 32-bit range
//     bounds; all scratch is validated and reserved before opening any compute
//     encoder so a failed call leaves the caller's command buffer untouched.
//   - Optional 16-byte summary_buf on _encode receives 4 float32 values:
//     {rms, peak, aux_count, status_code} where status_code is 0.0f (BM_OK),
//     1.0f (BM_ERR_NONFINITE), or 2.0f (BM_ERR_RANGE).

typedef struct bm_gpu_cad bm_gpu_cad;

bm_status bm_gpu_cad_create(void *device, void *queue, bm_cad_mode mode,
                            bm_gpu_cad **out, char *message,
                            size_t message_size);
void bm_gpu_cad_free(bm_gpu_cad *ctx);

// Fixes the GPU fraction of BM_CAD_HETERO calls at gpu_frac in (0, 1), or
// restores adaptive warm-clock calibration when gpu_frac == 0.0f.
bm_status bm_gpu_cad_set_split(bm_gpu_cad *ctx, float gpu_frac);

// Synchronous GPU / AUTO / CPU / HETERO entry points (buffers at offset 0).
bm_status bm_gpu_cad_curve_eval_f32(bm_gpu_cad *ctx,
                                    const bm_cad_curve_desc *desc,
                                    void *ctrl_buf, void *knots_buf,
                                    void *u_buf, void *curve_ids_buf,
                                    void *pos_out_buf, void *d1_out_buf,
                                    void *d2_out_buf, void *tangent_out_buf,
                                    void *kappa_out_buf, void *tau_out_buf,
                                    const bm_cad_params *params,
                                    bm_cad_info *info);

bm_status bm_gpu_cad_surf_eval_f32(
    bm_gpu_cad *ctx, const bm_cad_surf_desc *desc, void *ctrl_buf,
    void *knots_u_buf, void *knots_v_buf, void *uv_buf, void *patch_ids_buf,
    void *pos_out_buf, void *normal_out_buf, void *du_out_buf, void *dv_out_buf,
    void *duu_out_buf, void *duv_out_buf, void *dvv_out_buf, void *ff_out_buf,
    void *curv_out_buf, const bm_cad_params *params, bm_cad_info *info);

bm_status bm_gpu_cad_surf_tessellate_f32(
    bm_gpu_cad *ctx, const bm_cad_tess_desc *desc, void *ctrl_buf,
    void *knots_u_buf, void *knots_v_buf, void *verts_out_buf,
    void *normals_out_buf, void *uvs_out_buf, void *indices_out_buf,
    void *patch_divs_out_buf, void *counts_out_buf,
    const bm_cad_params *params, bm_cad_info *info);

bm_status bm_gpu_cad_closest_point_f32(
    bm_gpu_cad *ctx, const bm_cad_closest_desc *desc, void *ctrl_buf,
    void *knots_u_buf, void *knots_v_buf, void *queries_buf,
    void *patch_ids_buf, void *uv_out_buf, void *pos_out_buf,
    void *normal_out_buf, void *patch_out_buf, void *iters_out_buf,
    const bm_cad_params *params, bm_cad_info *info);

bm_status bm_gpu_cad_ray_nurbs_f32(bm_gpu_cad *ctx, const bm_cad_ray_desc *desc,
                                   void *ctrl_buf, void *knots_u_buf,
                                   void *knots_v_buf, void *rays_buf,
                                   void *hits_out_buf,
                                   const bm_cad_params *params,
                                   bm_cad_info *info);

bm_status bm_gpu_cad_csg_sdf_mc_f32(bm_gpu_cad *ctx,
                                    const bm_cad_csg_desc *desc, void *ops_buf,
                                    void *sdf_out_buf, void *verts_out_buf,
                                    void *normals_out_buf,
                                    void *indices_out_buf, void *counts_out_buf,
                                    const bm_cad_params *params,
                                    bm_cad_info *info);

// Single-command-buffer composable encoders (zero host waits, zero completion
// handlers, per-slot MTLSharedEvent scratch recycling, pre-encoder atomicity).
bm_status bm_gpu_cad_curve_eval_f32_encode(
    bm_gpu_cad *ctx, void *cb, const bm_cad_curve_desc *desc, void *ctrl_buf,
    size_t ctrl_off, void *knots_buf, size_t knots_off, void *u_buf,
    size_t u_off, void *curve_ids_buf, size_t curve_ids_off, void *pos_out_buf,
    size_t pos_out_off, void *d1_out_buf, size_t d1_out_off, void *d2_out_buf,
    size_t d2_out_off, void *tangent_out_buf, size_t tangent_out_off,
    void *kappa_out_buf, size_t kappa_out_off, void *tau_out_buf,
    size_t tau_out_off, void *summary_buf, size_t summary_off);

bm_status bm_gpu_cad_surf_eval_f32_encode(
    bm_gpu_cad *ctx, void *cb, const bm_cad_surf_desc *desc, void *ctrl_buf,
    size_t ctrl_off, void *knots_u_buf, size_t knots_u_off, void *knots_v_buf,
    size_t knots_v_off, void *uv_buf, size_t uv_off, void *patch_ids_buf,
    size_t patch_ids_off, void *pos_out_buf, size_t pos_out_off,
    void *normal_out_buf, size_t normal_out_off, void *du_out_buf,
    size_t du_out_off, void *dv_out_buf, size_t dv_out_off, void *duu_out_buf,
    size_t duu_out_off, void *duv_out_buf, size_t duv_out_off,
    void *dvv_out_buf, size_t dvv_out_off, void *ff_out_buf, size_t ff_out_off,
    void *curv_out_buf, size_t curv_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_cad_surf_tessellate_f32_encode(
    bm_gpu_cad *ctx, void *cb, const bm_cad_tess_desc *desc, void *ctrl_buf,
    size_t ctrl_off, void *knots_u_buf, size_t knots_u_off, void *knots_v_buf,
    size_t knots_v_off, void *verts_out_buf, size_t verts_out_off,
    void *normals_out_buf, size_t normals_out_off, void *uvs_out_buf,
    size_t uvs_out_off, void *indices_out_buf, size_t indices_out_off,
    void *patch_divs_out_buf, size_t patch_divs_out_off, void *counts_out_buf,
    size_t counts_out_off, void *summary_buf, size_t summary_off);

bm_status bm_gpu_cad_closest_point_f32_encode(
    bm_gpu_cad *ctx, void *cb, const bm_cad_closest_desc *desc, void *ctrl_buf,
    size_t ctrl_off, void *knots_u_buf, size_t knots_u_off, void *knots_v_buf,
    size_t knots_v_off, void *queries_buf, size_t queries_off,
    void *patch_ids_buf, size_t patch_ids_off, void *uv_out_buf,
    size_t uv_out_off, void *pos_out_buf, size_t pos_out_off,
    void *normal_out_buf, size_t normal_out_off, void *patch_out_buf,
    size_t patch_out_off, void *iters_out_buf, size_t iters_out_off,
    void *summary_buf, size_t summary_off);

bm_status bm_gpu_cad_ray_nurbs_f32_encode(
    bm_gpu_cad *ctx, void *cb, const bm_cad_ray_desc *desc, void *ctrl_buf,
    size_t ctrl_off, void *knots_u_buf, size_t knots_u_off, void *knots_v_buf,
    size_t knots_v_off, void *rays_buf, size_t rays_off, void *hits_out_buf,
    size_t hits_out_off, void *summary_buf, size_t summary_off);

bm_status bm_gpu_cad_csg_sdf_mc_f32_encode(
    bm_gpu_cad *ctx, void *cb, const bm_cad_csg_desc *desc, void *ops_buf,
    size_t ops_off, void *sdf_out_buf, size_t sdf_out_off, void *verts_out_buf,
    size_t verts_out_off, void *normals_out_buf, size_t normals_out_off,
    void *indices_out_buf, size_t indices_out_off, void *counts_out_buf,
    size_t counts_out_off, void *summary_buf, size_t summary_off);

#ifdef __cplusplus
}
#endif

#endif
