// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_VORONOI_H
#define BAREMETAL_VORONOI_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Exact 3D Voronoi and power (Laguerre) diagrams, centroidal Voronoi
// tessellation, semi-discrete optimal transport, and the exact 3D Euclidean
// distance transform across the 10-core normal-mode NEON CPU, the
// runtime-compiled Metal GPU (MTLMathModeSafe), and concurrent
// unified-memory GPU + CPU execution, with no Apple compute framework
// underneath:
//   1. Voronoi cells of n sites in the box [0, L_x] x [0, L_y] x [0, L_z],
//      bounded by its walls or periodic (the 3-torus).
//   2. Power cells V_i(psi) = {x : |x - p_i|^2 - psi_i <= |x - p_j|^2 - psi_j
//      for all j} and the sparse derivative of their volumes in psi.
//   3. Lloyd relaxation toward a centroidal Voronoi tessellation.
//   4. Semi-discrete optimal transport: the weights whose power cells hold
//      prescribed volumes, by damped Newton steps on the Kantorovich dual.
//   5. The squared Euclidean distance transform of a voxel mask on an
//      anisotropic grid and the nearest feature voxel of every voxel.
//
// Cells. Each cell starts as the box (bounded) or as the box of side L
// centred on its site (periodic: the bisectors of the site's own images)
// and is clipped by the bisector (power) plane of every other site, or
// periodic image, that can reach it. Sites come from a uniform grid in ring
// order, and the search stops once no further site can cut the cell: with
// R the largest distance from p_i to a vertex of the cell so far and d the
// distance from p_i to the next untouched ring, once d >= R and
// d^2 - 2 R d + psi_i - max_j psi_j >= 0 (for Voronoi cells, d >= 2 R).
// When the site set is confined to a slab, so that a cell is left tall and
// thin across it, R is instead the reach implied by the cell's extent along
// each axis and the sites' extent along the axes they are flat in, whichever
// is smaller: such a cell keeps a large radius for a long while, and the
// radius alone would scan every site for every cell.
// A cell is kept as its vertices, each the meeting point of three planes,
// in float32; volumes, centroids, areas and moments come from fans of
// tetrahedra from the site over each face. Vertices joined by an edge
// shorter than 2^-17 R are counted once, and faces left with fewer than
// three distinct vertices are dropped, so lattice cells whose vertices meet
// four or more planes report their true counts; every non-empty cell
// satisfies V - E + F = 2. Two sites at the same point (and, for power
// cells, with equal weights) give the whole cell to the lower index.
//
// Values. Inputs must be finite (BM_ERR_NONFINITE) and inside their ranges
// (BM_ERR_RANGE). Every array is checked in full on every path and, across
// array values, BM_ERR_NONFINITE takes priority over BM_ERR_RANGE, so the
// CPU, GPU and HETERO paths return the same status. Parameters are checked
// before arrays. Once every input passes, a cell that needs more than
// BM_VORONOI_MAX_CELL_PLANES planes or BM_VORONOI_MAX_CELL_VERTS vertices,
// or more neighbour faces than the table holds, returns BM_ERR_RANGE. A
// failing call leaves its outputs unspecified.

#define BM_VORONOI_MAX_SITES (1u << 20)
#define BM_VORONOI_MIN_LEN 1.0e-3f
#define BM_VORONOI_MAX_LEN 1.0e4f
#define BM_VORONOI_MAX_NBR 128u
#define BM_VORONOI_MAX_CELL_PLANES 128u
#define BM_VORONOI_MAX_CELL_VERTS 252u
#define BM_VORONOI_MAX_THREADS 16u
#define BM_VORONOI_MAX_ITERS 256u
#define BM_VORONOI_MAX_OMEGA 1.8f
#define BM_VORONOI_MAX_NEWTON 64u
#define BM_VORONOI_MAX_CG 1024u
#define BM_VORONOI_SDOT_NBR 64u
#define BM_VORONOI_SDOT_TRIALS 8u
#define BM_VORONOI_EDT_MAX_DIM 2048u
#define BM_VORONOI_EDT_MAX_VOXELS (1u << 27)
#define BM_VORONOI_EDT_MIN_H 1.0e-6f
#define BM_VORONOI_EDT_MAX_H 1.0e6f
#define BM_VORONOI_EDT_MAX_RATIO 1024.0f
#define BM_VORONOI_NONE 0xFFFFFFFFu
#define BM_VORONOI_SUMMARY_WORDS 8u

#define BM_VORONOI_FLAG_PERIODIC 1u

typedef enum bm_voronoi_mode {
    BM_VORONOI_AUTO = 0,
    BM_VORONOI_GPU = 1,
    BM_VORONOI_CPU = 2,
    BM_VORONOI_HETERO = 3
} bm_voronoi_mode;

// The domain and the neighbour table of the cell calls.
typedef struct bm_voronoi_params {
    float length[3];  // L_x, L_y, L_z in [BM_VORONOI_MIN_LEN, MAX_LEN]
    uint32_t flags;   // 0 (bounded) or BM_VORONOI_FLAG_PERIODIC
    uint32_t max_nbr; // neighbour table width, 0..BM_VORONOI_MAX_NBR
    uint32_t threads; // CPU threads, 0 -> all performance cores
} bm_voronoi_params;

// ---------------------------------------------------------------------------
// 1-2. Voronoi and power cells
//
// sites [n, 3] (x, y, z) lie in the box: 0 <= x <= L_x and so on, in both
// modes (periodic coordinates L_a and 0 are the same point). weights [n]
// (power cells) satisfy |psi_i| <= L_x^2 + L_y^2 + L_z^2. A power cell may
// be empty (V_i = 0, A_i = 0, moment 0, centroid p_i, all counts 0) and
// need not contain its site.
//
// Per cell i, every output optional except volume:
//   volume   [n]     V_i
//   centroid [n, 3]  the centre of mass of the cell (periodic: wrapped
//                    into [0, L))
//   area     [n]     the surface area A_i, walls included
//   moment   [n]     the second moment int_{V_i} |x - p_i|^2 dx
//   topo     [n, 4]  vertices, edges, faces, and neighbour faces
//   nbr      [n, max_nbr]  the site across each neighbour face (walls, and
//                    periodic faces with the site's own images, are not
//                    neighbour faces), ascending, one entry per face (a
//                    site met through two periodic images has two)
//   nbr_area [n, max_nbr]  the face area A_ij
//   nbr_hess [n, max_nbr]  h_ij = A_ij / (2 |p_i - p_j|) with p_j the image
//                    across that face
// Table rows hold topo[3] entries; the rest of a row is BM_VORONOI_NONE and
// 0. The table outputs need max_nbr > 0 and may be NULL then too.
//
// The volume derivative is the weighted graph Laplacian of the faces:
// dV_i/dpsi_j = -h_ij for j != i and dV_i/dpsi_i = sum_j h_ij, so the
// volumes sum to the box volume for every psi and V(psi + c) = V(psi).
// ---------------------------------------------------------------------------

typedef struct bm_voronoi_cells_out {
    float *volume;
    float *centroid;
    float *area;
    float *moment;
    uint32_t *topo;
    uint32_t *nbr;
    float *nbr_area;
    float *nbr_hess;
} bm_voronoi_cells_out;

// ---------------------------------------------------------------------------
// 3. Centroidal Voronoi tessellation
//
// n_iters Lloyd steps p <- (1 - omega) p + omega c(p), with c the cell
// centroids, clamped into the box (bounded) or wrapped (periodic). Outputs
// the final sites, the volumes of their cells, and optionally the energy
// history energy [n_iters + 1], E_k = sum_i int_{V_i} |x - p_i^(k)|^2 dx of
// the sites after k steps. With omega = 1 the energy never rises.
// ---------------------------------------------------------------------------

typedef struct bm_voronoi_cvt_params {
    float length[3];
    uint32_t flags;
    uint32_t n_iters; // 1..BM_VORONOI_MAX_ITERS
    float omega;      // in (0, BM_VORONOI_MAX_OMEGA]
    uint32_t threads;
} bm_voronoi_cvt_params;

// ---------------------------------------------------------------------------
// 4. Semi-discrete optimal transport
//
// For sites p_i and masses nu_i > 0 summing to the box volume (within
// 1e-4 relative; each nu_i at least 1e-6 Vol / n), finds weights psi with
// sum_i psi_i = 0 and V_i(psi) = nu_i: the maximizer of the concave dual
//   Phi(psi) = sum_i int_{V_i(psi)} (|x - p_i|^2 - psi_i) dx + sum_i nu_i psi_i,
// whose gradient is nu - V(psi). Each Newton step solves H delta = nu - V
// with the volume derivative H above by Jacobi-preconditioned conjugate
// gradients in the zero-mean subspace (at most max_cg iterations, stopping
// at |r| <= cg_tol |nu - V|), then tries step lengths 1, 1/2, ... (at most
// BM_VORONOI_SDOT_TRIALS) and takes the first that keeps every cell at
// least half the smallest of the masses and the starting volumes and
// shrinks |V - nu|_1 by the factor 1 - alpha / 2 (Kitagawa, Merigot and
// Thibert). The solve starts from the weights passed in (shifted to zero
// mean) and stops once |V - nu|_2 <= tol |nu|_2 (tol > 0), after max_newton
// steps, or when no trial step is accepted. A starting cell that is empty
// returns BM_ERR_RANGE. Neighbour faces per cell are limited to
// BM_VORONOI_SDOT_NBR.
// ---------------------------------------------------------------------------

typedef struct bm_voronoi_sdot_params {
    float length[3];
    uint32_t flags;
    uint32_t max_newton; // 1..BM_VORONOI_MAX_NEWTON
    uint32_t max_cg;     // 1..BM_VORONOI_MAX_CG
    float tol;           // 0 or in [1e-7, 1)
    float cg_tol;        // in [1e-8, 1)
    uint32_t threads;
} bm_voronoi_sdot_params;

// ---------------------------------------------------------------------------
// 5. Exact 3D Euclidean distance transform
//
// mask [nz, ny, nx] uint8, x fastest: a nonzero voxel is a feature. For
// every voxel v = (z, y, x), dist [nz, ny, nx] receives
//   D(v) = min over features s of W_x dx^2 + W_y dy^2 + W_z dz^2
// times 2^-e (a squared length), and index [nz, ny, nx] the linear index
// (z ny + y) nx + x of the feature attaining it, the smallest index among
// ties. The spacings enter as integer weights W_a, each the integer
// nearest h_a^2 2^e, with e chosen so that the largest weight lies in
// [2^37, 2^38) (so a weight is within 2^-38 of the largest weight of
// h_a^2 2^e): the sum is exact in 64-bit integers, ties are true ties,
// and D = float32(sum) 2^-e rounded to nearest even, identical on every
// path to a brute-force minimum over all features. The three passes (rows
// along x, then lower envelopes of parabolas along y and along z) are
// exact. With no feature, D = +inf and index = BM_VORONOI_NONE.
// ---------------------------------------------------------------------------

typedef struct bm_voronoi_edt_params {
    uint32_t dims[3];  // n_x, n_y, n_z, each 1..BM_VORONOI_EDT_MAX_DIM
    float spacing[3];  // h_x, h_y, h_z in [EDT_MIN_H, EDT_MAX_H], max/min <=
                       // BM_VORONOI_EDT_MAX_RATIO
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_voronoi_edt_params;

// Optional diagnostics from the synchronous calls. Pass NULL in hot loops.
//   gpu_items, cpu_items: the sites (cells, power, CVT, SDOT) or voxels
//     (EDT) each side ran.
//   iterations: Lloyd steps or Newton steps.
//   events: cells: empty cells; SDOT: 1 when converged.
//   cg_iters: SDOT conjugate gradient iterations, all steps.
//   residual: SDOT |V - nu|_2 / |nu|_2 at the end.
//   totals:
//     cells, power: [0] sum V_i, [1] sum A_i, [2] sum of moments, [3] the
//       smallest V_i, [4] the largest V_i, [5] sum of face counts, [6] the
//       largest face count, [7] cells with V - E + F != 2.
//     cvt:  [0] sum V_i, [1] E_0, [2] E_final, [3] the largest rise
//           E_{k+1} - E_k (negative when the energy only fell).
//     sdot: [0] sum V_i, [1] max_i |V_i - nu_i| / nu_i, [2] sum psi_i,
//           [3] |V - nu|_1.
//     edt:  [0] features, [1] the largest finite D, [2] sum of finite D.
typedef struct bm_voronoi_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iterations;
    uint32_t events;
    uint32_t cg_iters;
    float residual;
    double totals[8];
    double gpu_ns;
} bm_voronoi_info;

bm_status bm_voronoi_params_check(const bm_voronoi_params *p);
bm_status bm_voronoi_cvt_params_check(const bm_voronoi_cvt_params *p);
bm_status bm_voronoi_sdot_params_check(const bm_voronoi_sdot_params *p);
bm_status bm_voronoi_edt_params_check(const bm_voronoi_edt_params *p);

// The integer weights W_a and the exponent e of the distance transform.
bm_status bm_voronoi_edt_metric(const bm_voronoi_edt_params *p,
                                uint64_t weight[3], int32_t *exponent);

// float32(d2) 2^-e, rounded to nearest even, as the distance transform
// converts its exact sums.
float bm_voronoi_edt_to_f32(uint64_t d2, int32_t exponent);

// ---------------------------------------------------------------------------
// CPU API (performance cores, normal-mode NEON). Safe for concurrent callers
// sharing no outputs. Outputs may not overlap inputs or each other.
// ---------------------------------------------------------------------------

bm_status bm_cpu_voronoi_cells3d_f32(uint32_t n, const float *sites,
                                     const bm_voronoi_cells_out *out,
                                     const bm_voronoi_params *params,
                                     bm_voronoi_info *info);

bm_status bm_cpu_voronoi_power3d_f32(uint32_t n, const float *sites,
                                     const float *weights,
                                     const bm_voronoi_cells_out *out,
                                     const bm_voronoi_params *params,
                                     bm_voronoi_info *info);

bm_status bm_cpu_voronoi_cvt3d_f32(uint32_t n, const float *sites,
                                   float *sites_out, float *volume,
                                   float *energy,
                                   const bm_voronoi_cvt_params *params,
                                   bm_voronoi_info *info);

// weights [n] holds the starting weights and receives the solution; volume
// [n] (optional) receives the final cell volumes.
bm_status bm_cpu_voronoi_sdot3d_f32(uint32_t n, const float *sites,
                                    const float *mass, float *weights,
                                    float *volume,
                                    const bm_voronoi_sdot_params *params,
                                    bm_voronoi_info *info);

bm_status bm_cpu_voronoi_edt3d_f32(const uint8_t *mask, float *dist,
                                   uint32_t *index,
                                   const bm_voronoi_edt_params *params,
                                   bm_voronoi_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine API
// (void * takes bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_voronoi bm_gpu_voronoi;

// A buffer and the byte offset of its data (4-byte aligned). A NULL buf
// leaves an optional output out.
typedef struct bm_voronoi_buf {
    void *buf;
    size_t off;
} bm_voronoi_buf;

typedef struct bm_voronoi_gpu_cells_out {
    bm_voronoi_buf volume;
    bm_voronoi_buf centroid;
    bm_voronoi_buf area;
    bm_voronoi_buf moment;
    bm_voronoi_buf topo;
    bm_voronoi_buf nbr;
    bm_voronoi_buf nbr_area;
    bm_voronoi_buf nbr_hess;
} bm_voronoi_gpu_cells_out;

// Creates a thread-safe engine. device and queue may be NULL; both given
// requires queue.device == device. Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached library.
bm_status bm_gpu_voronoi_create(void *device, void *queue,
                                bm_voronoi_mode mode, bm_gpu_voronoi **out,
                                char *message, size_t message_size);

void bm_gpu_voronoi_free(bm_gpu_voronoi *ctx);

// Fixes the BM_VORONOI_HETERO GPU share in (0, 1), or restores the adaptive
// per-shape split when gpu_frac == 0. The adaptive mode refits the split
// from measured GPU and CPU rates, times the GPU alone and the CPU alone
// against it, and recalibrates every 64 calls. A fixed share also keeps the
// CVT and SDOT solves on the GPU.
bm_status bm_gpu_voronoi_set_split(bm_gpu_voronoi *ctx, float gpu_frac);

// Composable encoders onto the caller's command buffer. Each encodes its
// whole operation, grid build included, into cb. Buffers may be private or
// shared. Bounds, overlaps and pipeline limits are checked and all scratch
// is allocated before any encoder opens; scratch recycles through a
// per-slot MTLSharedEvent pool with no completion handlers. summary_buf
// (optional, BM_VORONOI_SUMMARY_WORDS uint32_t words) receives
//   [0] items, [1] 0, [2] 0 = BM_OK, 1 = BM_ERR_NONFINITE,
//   2 = BM_ERR_RANGE, [3] iterations, [4] float bits of the residual,
//   [5] events, [6] conjugate gradient iterations, [7] 0,
// as bm_voronoi_info describes them. Exact bytes written: the outputs
// given, at their sizes above, and nothing past them.

bm_status bm_gpu_voronoi_cells3d_f32_encode(
    bm_gpu_voronoi *ctx, void *cb, uint32_t n, bm_voronoi_buf sites,
    const bm_voronoi_gpu_cells_out *out, bm_voronoi_buf summary,
    const bm_voronoi_params *params);

bm_status bm_gpu_voronoi_power3d_f32_encode(
    bm_gpu_voronoi *ctx, void *cb, uint32_t n, bm_voronoi_buf sites,
    bm_voronoi_buf weights, const bm_voronoi_gpu_cells_out *out,
    bm_voronoi_buf summary, const bm_voronoi_params *params);

bm_status bm_gpu_voronoi_cvt3d_f32_encode(
    bm_gpu_voronoi *ctx, void *cb, uint32_t n, bm_voronoi_buf sites,
    bm_voronoi_buf sites_out, bm_voronoi_buf volume, bm_voronoi_buf energy,
    bm_voronoi_buf summary, const bm_voronoi_cvt_params *params);

bm_status bm_gpu_voronoi_sdot3d_f32_encode(
    bm_gpu_voronoi *ctx, void *cb, uint32_t n, bm_voronoi_buf sites,
    bm_voronoi_buf mass, bm_voronoi_buf weights, bm_voronoi_buf volume,
    bm_voronoi_buf summary, const bm_voronoi_sdot_params *params);

bm_status bm_gpu_voronoi_edt3d_f32_encode(
    bm_gpu_voronoi *ctx, void *cb, bm_voronoi_buf mask, bm_voronoi_buf dist,
    bm_voronoi_buf index, bm_voronoi_buf summary,
    const bm_voronoi_edt_params *params);

// Synchronous calls in ctx's mode. BM_VORONOI_CPU and BM_VORONOI_HETERO
// reject a private buffer in any active slot with BM_ERR_ARG;
// BM_VORONOI_GPU and BM_VORONOI_AUTO run private buffers on the GPU.
// BM_VORONOI_HETERO splits the cell calls by site and the distance
// transform by z slab (rows and y columns) and by y row (z columns), at
// points that keep GPU and CPU outputs off shared 128-byte lines. The CVT
// and SDOT solves run whole on one side, the GPU in one command buffer or
// the CPU, whichever ran the shape faster: every 64 calls on a shape try
// the other side for three calls when its last time, aged 5% a window, is
// unknown or within 25% of the current side's.

bm_status bm_gpu_voronoi_cells3d_f32(bm_gpu_voronoi *ctx, uint32_t n,
                                     bm_voronoi_buf sites,
                                     const bm_voronoi_gpu_cells_out *out,
                                     const bm_voronoi_params *params,
                                     bm_voronoi_info *info);

bm_status bm_gpu_voronoi_power3d_f32(bm_gpu_voronoi *ctx, uint32_t n,
                                     bm_voronoi_buf sites,
                                     bm_voronoi_buf weights,
                                     const bm_voronoi_gpu_cells_out *out,
                                     const bm_voronoi_params *params,
                                     bm_voronoi_info *info);

bm_status bm_gpu_voronoi_cvt3d_f32(bm_gpu_voronoi *ctx, uint32_t n,
                                   bm_voronoi_buf sites,
                                   bm_voronoi_buf sites_out,
                                   bm_voronoi_buf volume,
                                   bm_voronoi_buf energy,
                                   const bm_voronoi_cvt_params *params,
                                   bm_voronoi_info *info);

bm_status bm_gpu_voronoi_sdot3d_f32(bm_gpu_voronoi *ctx, uint32_t n,
                                    bm_voronoi_buf sites, bm_voronoi_buf mass,
                                    bm_voronoi_buf weights,
                                    bm_voronoi_buf volume,
                                    const bm_voronoi_sdot_params *params,
                                    bm_voronoi_info *info);

bm_status bm_gpu_voronoi_edt3d_f32(bm_gpu_voronoi *ctx, bm_voronoi_buf mask,
                                   bm_voronoi_buf dist, bm_voronoi_buf index,
                                   const bm_voronoi_edt_params *params,
                                   bm_voronoi_info *info);

#ifdef __cplusplus
}
#endif

#endif
