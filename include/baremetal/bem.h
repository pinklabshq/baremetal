// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_BEM_H
#define BAREMETAL_BEM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine 3D Boundary Element Method (BEM) engine for the Laplace and
// Helmholtz equations on closed flat-triangle surfaces, across a 10-core
// normal-mode ARM64 NEON CPU, a runtime-compiled Metal GPU (MTLMathModeSafe),
// and unified-memory concurrent GPU + CPU execution, with zero Apple compute
// framework dependencies:
//   1. Layer-potential assembly of the single-layer matrix
//      S_ij = int_{T_j} G(x_i, y) dS_y and the double-layer matrix
//      D_ij = int_{T_j} dG(x_i, y)/dn_y dS_y with collocation at panel
//      centroids x_i, piecewise-constant densities, and
//        Laplace:   G = 1 / (4 pi r)            (real float32)
//        Helmholtz: G = exp(i k r) / (4 pi r)   (interleaved complex float32)
//   2. Matrix-free operator application y = (alpha I + beta S + gamma D) x
//      with no N x N storage, including the combined-field Brakhage-Werner /
//      Burton-Miller operator (1/2 I + D - i eta S).
//   3. Morton-ordered treecode y ~= (alpha I + beta S + gamma D) x with
//      order-4 Cartesian Taylor moments, a group multipole acceptance test,
//      and exact near-field panel interactions.
//   4. Matrix-free restarted GMRES(m) with diagonal right preconditioning.
//   5. Exterior potential, field, scattered pressure, and far-field amplitude
//      evaluation from solved surface densities.
//
// Panel integration rule, by the distance d = |x - c_j| from the observation
// point x to source centroid c_j and the panel's longest edge h_j:
//   x on panel j:          exact flat-triangle 1/r integral (D_jj = 0), plus
//                          8-point-per-edge polar quadrature of the smooth
//                          Helmholtz remainder (exp(i k r) - 1) / r;
//   d < near_ratio * h_j:  exact 1/r integral and exact solid angle, plus
//                          7-point degree-5 quadrature of the smooth
//                          Helmholtz remainders;
//   d < far_ratio * h_j:   3-point degree-2 Gauss rule;
//   otherwise:             centroid (midpoint) rule.
//
// Mesh layout: panels is [n_panels, 9] float32 holding the three vertices
// (x0 y0 z0 x1 y1 z1 x2 y2 z2) of each triangle, ordered counter-clockwise
// when viewed from the exterior, so that n = (v1 - v0) x (v2 - v0) points
// outward. On a closed surface sum_j D_ij = -1/2 and, for a harmonic phi,
// 1/2 phi + D phi = S dphi/dn.
//
// Complex float32 arrays store interleaved {re, im} pairs (8 bytes). Real
// float32 arrays are used for every Laplace density and output.
//
// Composable Metal _encode conventions:
//   - Every buffer byte offset passed to _encode APIs must be 4-byte aligned
//     (off4 = 4u is supported on every buffer slot).
//   - Every _encode API accepts an optional summary_buf (16 bytes, 4 floats):
//       summary_out[0] = RMS magnitude of the primary output
//       summary_out[1] = peak magnitude of the primary output
//       summary_out[2] = GMRES iterations used (0 for other operations)
//       summary_out[3] = 0.0f BM_OK, 1.0f BM_ERR_NONFINITE, 2.0f BM_ERR_RANGE

#define BM_BEM_MAX_THREADS 16u
#define BM_BEM_MAX_PANELS 4194304u
#define BM_BEM_MAX_TARGETS 16777216u
#define BM_BEM_MAX_RESTART 32u
#define BM_BEM_MAX_ITERS 4096u
#define BM_BEM_MIN_LEAF 4u
#define BM_BEM_MAX_LEAF 64u
#define BM_BEM_SUMMARY_FLOATS 4u
#define BM_BEM_MAX_COORD 1.0e15f
#define BM_BEM_MIN_AREA 1.0e-30f
#define BM_BEM_MAX_WAVENUMBER 1.0e4f
#define BM_BEM_DEFAULT_NEAR_RATIO 3.0f
#define BM_BEM_DEFAULT_FAR_RATIO 10.0f
#define BM_BEM_DEFAULT_THETA 0.5f
#define BM_BEM_DEFAULT_LEAF 32u
#define BM_BEM_DEFAULT_RESTART 30u
#define BM_BEM_DEFAULT_RTOL 1.0e-5f

// Operation flag bits (validated per operation; unknown bits return BM_ERR_ARG).
#define BM_BEM_FLAG_NO_PRECOND (1u << 0)  // solve: disable diagonal scaling
#define BM_BEM_FLAG_FIXED_ITERS (1u << 1) // solve: run exactly max_iters steps
#define BM_BEM_FLAG_FAR_FIELD (1u << 2)   // eval: Helmholtz far-field amplitude
#define BM_BEM_FLAG_FIELD (1u << 3)       // eval: Laplace field E = -grad phi

// Execution placement for bm_gpu_bem.
typedef enum bm_bem_mode {
    BM_BEM_AUTO = 0,
    BM_BEM_GPU = 1,
    BM_BEM_CPU = 2,
    BM_BEM_HETERO = 3
} bm_bem_mode;

// Green's function family.
typedef enum bm_bem_kernel {
    BM_BEM_LAPLACE = 0,
    BM_BEM_HELMHOLTZ = 1
} bm_bem_kernel;

// Shared kernel fields:
//   wavenumber: 0 for Laplace; k in (0, 1e4] for Helmholtz.
//   near_ratio: 0 -> 3.0; else in [1, 64].
//   far_ratio:  0 -> 10.0; else in [near_ratio, 1000].
//   threads:    0 -> all performance cores.

// 1. Assembly. panels: [n, 9]; s_out, d_out: [n, n] row-major (row i is the
//    collocation point of panel i), real for Laplace, complex for Helmholtz.
//    Either output may be NULL, not both.
typedef struct bm_bem_assemble_params {
    uint32_t n_panels;
    bm_bem_kernel kernel;
    float wavenumber;
    float near_ratio;
    float far_ratio;
    uint32_t threads;
    uint32_t flags; // reserved (must be 0)
} bm_bem_assemble_params;

// 2. Matrix-free operator y = alpha x + beta S x + gamma D x.
//    x, y: [n] real (Laplace) or complex (Helmholtz). Coefficients are
//    {re, im}; their imaginary parts must be 0 for Laplace.
typedef struct bm_bem_matvec_params {
    uint32_t n_panels;
    bm_bem_kernel kernel;
    float wavenumber;
    float alpha[2];
    float beta[2];
    float gamma[2];
    float near_ratio;
    float far_ratio;
    uint32_t threads;
    uint32_t flags; // reserved (must be 0)
} bm_bem_matvec_params;

// 3. Treecode operator: same operator as matvec. A source cluster of radius r
//    at distance d from a target group (both measured from bounding-sphere
//    centers, d reduced by the group radius) is expanded when r < theta * d,
//    d - r >= far_ratio * (longest edge in the cluster), and, for Helmholtz,
//    k r < 2 theta.
typedef struct bm_bem_fmm_params {
    uint32_t n_panels;
    bm_bem_kernel kernel;
    float wavenumber;
    float alpha[2];
    float beta[2];
    float gamma[2];
    float near_ratio;
    float far_ratio;
    float theta;        // 0 -> 0.5; else in (0, 0.95]
    uint32_t leaf_size; // 0 -> 32; else in [4, 64]
    uint32_t threads;
    uint32_t flags; // reserved (must be 0)
} bm_bem_fmm_params;

// 4. Restarted GMRES(m) for (alpha I + beta S + gamma D) x = b with zero
//    initial guess. b, x: [n] real (Laplace) or complex (Helmholtz).
//    Right preconditioner: diag(alpha + beta S_ii) unless NO_PRECOND or a
//    diagonal entry is 0.
typedef struct bm_bem_solve_params {
    uint32_t n_panels;
    bm_bem_kernel kernel;
    float wavenumber;
    float alpha[2];
    float beta[2];
    float gamma[2];
    float near_ratio;
    float far_ratio;
    uint32_t restart;   // 0 -> 30; else in [1, 32]
    uint32_t max_iters; // total Arnoldi steps in [1, 4096]
    float rtol;         // 0 -> 1e-5; else in (0, 1)
    uint32_t threads;
    uint32_t flags; // 0, NO_PRECOND, FIXED_ITERS
} bm_bem_solve_params;

// 5. Exterior evaluation at n_targets points:
//      u(x) = beta S[sigma](x) + gamma D[mu](x)
//    sigma, mu: [n] densities (real or complex), each optional when its
//    coefficient is 0. targets: [m, 3]. value_out: [m] real or complex.
//    BM_BEM_FLAG_FIELD (Laplace): field_out [m, 3] receives E = -grad u;
//    field_out is given exactly when this flag is set.
//    BM_BEM_FLAG_FAR_FIELD (Helmholtz): targets are directions (normalized
//    internally) and value_out receives the far-field amplitude
//      f(d) = 1/(4 pi) int (beta sigma(y) - i k gamma (d . n_y) mu(y))
//             exp(-i k d . y) dS_y,
//    so that u(r d) ~ f(d) exp(i k r) / r.
//    Points should lie off the surface; a point on a panel gets the
//    principal value of that panel's double layer.
typedef struct bm_bem_eval_params {
    uint32_t n_panels;
    uint32_t n_targets;
    bm_bem_kernel kernel;
    float wavenumber;
    float beta[2];
    float gamma[2];
    float near_ratio;
    float far_ratio;
    uint32_t threads;
    uint32_t flags; // 0, FIELD (Laplace), FAR_FIELD (Helmholtz)
} bm_bem_eval_params;

// Optional execution diagnostics returned by synchronous CPU/GPU calls.
// Pass NULL on timed GPU loops to stay on shared-event spin-wait without
// timestamp readback overhead.
typedef struct bm_bem_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t restarts;
    uint32_t converged;
    uint32_t tree_leaves;
    uint32_t tree_levels;
    uint32_t pad0;
    double mean_direct_pairs;
    double mean_expansions;
    double final_rel_res;
    double output_norm;
    double output_peak;
    double gpu_ns;
} bm_bem_info;

// Mesh generators (pure C). panels_out holds [count, 9] floats, outward
// oriented and watertight (shared vertices are bit-identical).
//   Icosphere of radius r: count = 20 * 4^level, level in [0, 8]
//   (bm_bem_icosphere_count returns 0 past 8).
//   Torus with major radius R, minor radius r (0 < r < R): count =
//   2 * n_u * n_v <= BM_BEM_MAX_PANELS, n_u, n_v in [3, 65535].
uint32_t bm_bem_icosphere_count(uint32_t level);
bm_status bm_bem_gen_icosphere_f32(float *panels_out, uint32_t level,
                                   float radius);
bm_status bm_bem_gen_torus_f32(float *panels_out, uint32_t n_u, uint32_t n_v,
                               float major_radius, float minor_radius);

// Parameter validators.
bm_status bm_bem_assemble_params_check(const bm_bem_assemble_params *params);
bm_status bm_bem_matvec_params_check(const bm_bem_matvec_params *params);
bm_status bm_bem_fmm_params_check(const bm_bem_fmm_params *params);
bm_status bm_bem_solve_params_check(const bm_bem_solve_params *params);
bm_status bm_bem_eval_params_check(const bm_bem_eval_params *params);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Safe for concurrent callers sharing no mutable output ranges.
// ---------------------------------------------------------------------------

bm_status bm_cpu_bem_assemble_f32(const float *panels, float *s_out,
                                  float *d_out,
                                  const bm_bem_assemble_params *params,
                                  bm_bem_info *info);

bm_status bm_cpu_bem_matvec_f32(const float *panels, const float *x, float *y,
                                const bm_bem_matvec_params *params,
                                bm_bem_info *info);

bm_status bm_cpu_bem_fmm_f32(const float *panels, const float *x, float *y,
                             const bm_bem_fmm_params *params,
                             bm_bem_info *info);

bm_status bm_cpu_bem_solve_f32(const float *panels, const float *b, float *x,
                               const bm_bem_solve_params *params,
                               bm_bem_info *info);

bm_status bm_cpu_bem_eval_field_f32(const float *panels, const float *sigma,
                                    const float *mu, const float *targets,
                                    float *value_out, float *field_out,
                                    const bm_bem_eval_params *params,
                                    bm_bem_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) BEM Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_bem bm_gpu_bem;

// Creates a thread-safe Metal GPU / whole-machine BEM engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Shaders compile at runtime under MTLMathModeSafe
// into a per-device cached MTLLibrary.
bm_status bm_gpu_bem_create(void *device, void *queue, bm_bem_mode mode,
                            bm_gpu_bem **out, char *message,
                            size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_bem_free(bm_gpu_bem *ctx);

// Overrides the GPU workload fraction in (0.0f, 1.0f) for BM_BEM_HETERO splits,
// or restores shape-key-aware adaptive calibration when gpu_frac == 0.0f.
bm_status bm_gpu_bem_set_split(bm_gpu_bem *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets (off4 = 4u supported everywhere). Validate all bounds, overlaps,
// and pipeline threadgroup limits, and pre-allocate ALL scratch BEFORE opening
// any compute encoder on cb. Recycle scratch via a per-slot MTLSharedEvent
// pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes), with e = 4 (Laplace) or
// e = 8 (Helmholtz):
//   - assemble_f32_encode:   s_out (n * n * e B), d_out (n * n * e B)
//   - matvec_f32_encode:     y (n * e B)
//   - fmm_f32_encode:        y (n * e B)
//   - solve_f32_encode:      x (n * e B)
//   - eval_field_f32_encode: value (m * e B), optional field (m * 12 B)
//   - every encoder:         optional summary (16 B)

bm_status bm_gpu_bem_assemble_f32_encode(
    bm_gpu_bem *ctx, void *cb, void *panels_buf, size_t panels_off,
    void *s_out_buf, size_t s_out_off, void *d_out_buf, size_t d_out_off,
    void *summary_buf, size_t summary_off,
    const bm_bem_assemble_params *params);

bm_status bm_gpu_bem_matvec_f32_encode(bm_gpu_bem *ctx, void *cb,
                                       void *panels_buf, size_t panels_off,
                                       void *x_buf, size_t x_off, void *y_buf,
                                       size_t y_off, void *summary_buf,
                                       size_t summary_off,
                                       const bm_bem_matvec_params *params);

bm_status bm_gpu_bem_fmm_f32_encode(bm_gpu_bem *ctx, void *cb,
                                    void *panels_buf, size_t panels_off,
                                    void *x_buf, size_t x_off, void *y_buf,
                                    size_t y_off, void *summary_buf,
                                    size_t summary_off,
                                    const bm_bem_fmm_params *params);

bm_status bm_gpu_bem_solve_f32_encode(bm_gpu_bem *ctx, void *cb,
                                      void *panels_buf, size_t panels_off,
                                      void *b_buf, size_t b_off, void *x_buf,
                                      size_t x_off, void *summary_buf,
                                      size_t summary_off,
                                      const bm_bem_solve_params *params);

bm_status bm_gpu_bem_eval_field_f32_encode(
    bm_gpu_bem *ctx, void *cb, void *panels_buf, size_t panels_off,
    void *sigma_buf, size_t sigma_off, void *mu_buf, size_t mu_off,
    void *targets_buf, size_t targets_off, void *value_buf, size_t value_off,
    void *field_buf, size_t field_off, void *summary_buf, size_t summary_off,
    const bm_bem_eval_params *params);

// Synchronous operations honoring ctx's configured bm_bem_mode (AUTO, GPU, CPU,
// or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer slot
// under BM_BEM_CPU and BM_BEM_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_BEM_GPU and BM_BEM_AUTO. HETERO splits
// assembly rows, operator rows, treecode target groups, and evaluation targets
// between the GPU and the CPU (solve runs on the GPU). Safe for concurrent
// callers sharing ctx.

bm_status bm_gpu_bem_assemble_f32(bm_gpu_bem *ctx, void *panels_buf,
                                  void *s_out_buf, void *d_out_buf,
                                  const bm_bem_assemble_params *params,
                                  bm_bem_info *info);

bm_status bm_gpu_bem_matvec_f32(bm_gpu_bem *ctx, void *panels_buf, void *x_buf,
                                void *y_buf, const bm_bem_matvec_params *params,
                                bm_bem_info *info);

bm_status bm_gpu_bem_fmm_f32(bm_gpu_bem *ctx, void *panels_buf, void *x_buf,
                             void *y_buf, const bm_bem_fmm_params *params,
                             bm_bem_info *info);

bm_status bm_gpu_bem_solve_f32(bm_gpu_bem *ctx, void *panels_buf, void *b_buf,
                               void *x_buf, const bm_bem_solve_params *params,
                               bm_bem_info *info);

bm_status bm_gpu_bem_eval_field_f32(bm_gpu_bem *ctx, void *panels_buf,
                                    void *sigma_buf, void *mu_buf,
                                    void *targets_buf, void *value_buf,
                                    void *field_buf,
                                    const bm_bem_eval_params *params,
                                    bm_bem_info *info);

#ifdef __cplusplus
}
#endif

#endif
