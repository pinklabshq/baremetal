// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_DG_H
#define BAREMETAL_DG_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// High-order nodal discontinuous Galerkin spectral element method (DG-SEM) on
// hexahedra across the 10-core normal-mode NEON CPU, the runtime-compiled
// Metal GPU (MTLMathModeSafe), and concurrent unified-memory GPU + CPU
// execution, with no Apple compute framework underneath:
//   1. The sum-factorized curvilinear volume operator of linear advection.
//   2. A matrix-free symmetric interior-penalty (SIPG) Poisson/Helmholtz
//      operator and its Jacobi-preconditioned conjugate gradient solve.
//   3. First-order acoustics with exact upwind or central fluxes and the
//      five-stage fourth-order low-storage Runge-Kutta method (LSERK4).
//   4. Compressible Euler with split-form (Kennedy-Gruber or Pirozzoli)
//      volume fluxes, Rusanov or HLL surface fluxes, a Persson-Peraire
//      modal sensor driving element-local artificial viscosity, and
//      three-stage SSP-RK3.
//   5. The nodal-modal Legendre transform, an exponential spectral filter,
//      and the Persson-Peraire smoothness indicator.
//
// Basis. Polynomial order p in [1, 7]; each element carries (p + 1)^3 nodes
// at the tensor-product Gauss-Lobatto-Legendre (GLL) points xi_i of [-1, 1],
// node n = (k (p + 1) + j) (p + 1) + i at (xi_i, xi_j, xi_k). D_ij =
// l_j'(xi_i) is the GLL differentiation matrix; its diagonal is the negative
// sum of its row, so D applied to a constant is exactly zero. Integrals are
// GLL quadrature with weights w_i w_j w_k.
//
// Arrays. An element field is [n_elem, n_comp, (p + 1)^3] float32, element
// major. Geometry is [n_elem, BM_DG_GEOM_ROWS, (p + 1)^3]: rows 3 a + b hold
// the contravariant metric terms J a^a_b = J d(xi_a)/d(x_b) (a = xi, eta,
// zeta; b = x, y, z) and row 9 holds the Jacobian J > 0, as
// bm_dg_geometry_f32 computes them from node coordinates.
//
// Mesh. The coupled operators (2, 3, 4) run on a structured brick of nex x
// ney x nez elements, element e = (ez ney + ey) nex + ex; the +xi face of
// element (ex, ey, ez) meets the -xi face of (ex + 1, ey, ez) node for node,
// and likewise in eta (ey) and zeta (ez). Each axis is PERIODIC (wrapping)
// or has a boundary condition on both of its walls. Geometry must be
// conforming: neighbors place their shared face nodes at the same points.
//
// Values. Every input must be finite (BM_ERR_NONFINITE otherwise) and inside
// the range its operation states (BM_ERR_RANGE otherwise). Arrays are checked
// in full on every path, and across array values BM_ERR_NONFINITE takes
// priority over BM_ERR_RANGE, so CPU, GPU and HETERO return the same status.
// Parameters are checked first, then input arrays; only when every input
// passes does a computed value decide the status: a non-finite one
// (overflow) returns BM_ERR_NONFINITE, and the time steppers treat each
// stage's state as their input, so a stage state that leaves its range
// returns BM_ERR_RANGE ahead of any overflow it causes. A failing call
// leaves its outputs unspecified.

#define BM_DG_MIN_P 1u
#define BM_DG_MAX_P 7u
#define BM_DG_MAX_NP1 8u
#define BM_DG_MAX_NODES 512u
#define BM_DG_MAX_THREADS 16u
#define BM_DG_MAX_ELEMS (1u << 21)
#define BM_DG_MAX_MESH_DIM 1024u
#define BM_DG_MAX_COMPS 8u
#define BM_DG_MAX_ENTRIES (1u << 28) // n_elem * n_comp * (p + 1)^3
#define BM_DG_GEOM_ROWS 10u
#define BM_DG_MAX_ABS 1.0e15f   // state, sources, coordinates
#define BM_DG_MAX_GEOM 1.0e8f   // |J a^a_b|
#define BM_DG_MIN_JAC 1.0e-18f  // J
#define BM_DG_MAX_JAC 1.0e12f   // J
#define BM_DG_MAX_SPEED 1.0e6f  // advection velocity components
#define BM_DG_MIN_COEF 1.0e-6f  // rho, c, kappa
#define BM_DG_MAX_COEF 1.0e6f   // rho, c, kappa
#define BM_DG_MAX_LAMBDA 1.0e12f
#define BM_DG_MAX_DT 1.0e6f
#define BM_DG_MAX_STEPS 4096u
#define BM_DG_MAX_ITERS 2048u
#define BM_DG_SENSOR_FLOOR (-10.0f)
#define BM_DG_SUMMARY_WORDS 6u

typedef enum bm_dg_mode {
    BM_DG_AUTO = 0,
    BM_DG_GPU = 1,
    BM_DG_CPU = 2,
    BM_DG_HETERO = 3
} bm_dg_mode;

// Boundary condition of an axis, on both of its walls.
typedef enum bm_dg_bc {
    BM_DG_BC_PERIODIC = 0,
    BM_DG_BC_DIRICHLET = 1, // SIPG: u = 0
    BM_DG_BC_FREE = 2,      // acoustics: pressure-release, p = 0
    BM_DG_BC_RIGID = 3,     // acoustics: v.n = 0; Euler: slip wall
    BM_DG_BC_ABSORBING = 4  // acoustics: no incoming wave; Euler: outflow
} bm_dg_bc;

typedef enum bm_dg_flux {
    BM_DG_FLUX_CENTRAL = 0, // acoustics
    BM_DG_FLUX_UPWIND = 1,  // acoustics: exact Riemann solution
    BM_DG_FLUX_RUSANOV = 2, // Euler
    BM_DG_FLUX_HLL = 3      // Euler
} bm_dg_flux;

typedef enum bm_dg_split {
    BM_DG_SPLIT_KG = 0,       // Kennedy-Gruber
    BM_DG_SPLIT_PIROZZOLI = 1 // Pirozzoli
} bm_dg_split;

typedef struct bm_dg_mesh {
    uint32_t p;             // BM_DG_MIN_P..BM_DG_MAX_P
    uint32_t nex, ney, nez; // each in [1, BM_DG_MAX_MESH_DIM]
} bm_dg_mesh;

// ---------------------------------------------------------------------------
// Basis and geometry (pure, double precision where it says so)
// ---------------------------------------------------------------------------

// GLL nodes [p + 1], weights [p + 1] and the differentiation matrix
// [(p + 1)^2] (row i, column j: l_j'(xi_i)), each optional.
bm_status bm_dg_gll_f64(uint32_t p, double *nodes, double *weights,
                        double *deriv);

// The Legendre Vandermonde matrix V [(p + 1)^2], V[i][k] = P_k(xi_i) for the
// Legendre polynomial P_k (P_k(1) = 1), and its inverse, each optional.
// Modal coefficients are u_hat = V^-1 u per axis; P_k has squared norm
// 2 / (2 k + 1) on [-1, 1].
bm_status bm_dg_legendre_f64(uint32_t p, double *vander, double *vander_inv);

// Geometry [n_elem, 10, (p + 1)^3] of elements whose nodes sit at xyz
// [n_elem, 3, (p + 1)^3] (coordinates bounded by BM_DG_MAX_ABS). The metric
// terms take Kopriva's conservative curl form, J a^a_n = -x_a . curl_xi(
// X_l grad_xi X_m) for (n, m, l) cyclic, differentiated with D, so the
// discrete metric identities sum_a D_a (J a^a_n) = 0 hold to rounding and a
// constant state stays constant; J = X_xi . (X_eta x X_zeta). Computed in
// double. Returns BM_ERR_RANGE when J or a metric term leaves its range.
bm_status bm_dg_geometry_f32(uint32_t p, uint32_t n_elem, const float *xyz,
                             float *geom, uint32_t threads);

// Pure validators.
bm_status bm_dg_mesh_check(const bm_dg_mesh *mesh);

// ---------------------------------------------------------------------------
// 1. Volume operator
//
// For n_comp fields u [n_elem, n_comp, nodes] advected by the constant
// velocity a, the strong-form DG-SEM volume term
//   r = -(1 / J) sum_a D_a ((J a^a . a) u)
// with D_a the GLL differentiation along reference axis a, in O((p + 1)^4)
// work per element by sum factorization. r [n_elem, n_comp, nodes].
// ---------------------------------------------------------------------------

typedef struct bm_dg_volume_params {
    uint32_t p;
    uint32_t n_comp;   // 1..BM_DG_MAX_COMPS
    float velocity[3]; // |a_b| <= BM_DG_MAX_SPEED
    uint32_t threads;  // CPU threads, 0 -> all performance cores
    uint32_t flags;    // must be 0
} bm_dg_volume_params;

// ---------------------------------------------------------------------------
// 2. SIPG elliptic solve
//
// On the affine brick [0, L_x] x [0, L_y] x [0, L_z] of equal elements
// (h_a = L_a / ne_a), with kappa [n_elem] piecewise constant
// (BM_DG_MIN_COEF..BM_DG_MAX_COEF), the symmetric interior-penalty form
//   a(u, v) = (kappa grad u, grad v) + (lambda u, v)
//           - <{kappa grad u} . n, [v]> - <{kappa grad v} . n, [u]>
//           + <sigma [u], [v]>
// over elements and faces by GLL quadrature, sigma = penalty (p + 1)^2
// max(kappa-, kappa+) / h on each face. DIRICHLET walls take u = 0 by the
// same terms with a zero exterior state and one-sided averages. A [u]_n =
// a(u, phi_n) for the nodal basis phi_n is symmetric; it is positive
// definite when the penalty is large enough (penalty >= 2 suffices in
// practice) and lambda > 0 or some axis is DIRICHLET.
//
// The solve runs Jacobi-preconditioned conjugate gradients on A u = M f,
// M = J w_i w_j w_k the diagonal GLL mass, from the initial guess in u
// [n_elem, nodes] (in place), with the exact diagonal of A as the
// preconditioner. It stops once |r| <= tol |M f| (tol > 0) or after
// max_iters iterations; tol = 0 runs max_iters iterations unless r becomes
// exactly zero. When M f = 0, u becomes 0 and the solve reports convergence
// at 0 iterations. A diagonal entry of A or p . A p (p != 0) that is not
// positive returns BM_ERR_RANGE (the operator is not positive definite).
// f [n_elem, nodes] and the initial u are bounded by BM_DG_MAX_ABS.
// PERIODIC axes need at least 2 elements.
// ---------------------------------------------------------------------------

typedef struct bm_dg_sipg_params {
    bm_dg_mesh mesh;
    float length[3];    // L_x, L_y, L_z in [1e-6, 1e6]
    bm_dg_bc bc[3];     // PERIODIC or DIRICHLET per axis
    float lambda;       // 0..BM_DG_MAX_LAMBDA
    float penalty;      // in [1, 1e4]
    uint32_t max_iters; // 1..BM_DG_MAX_ITERS
    float tol;          // 0 or in [1e-7, 1)
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_dg_sipg_params;

// ---------------------------------------------------------------------------
// 3. Acoustics
//
// q = (p, v_x, v_y, v_z) [n_elem, 4, nodes] obeys
//   dp/dt + rho c^2 div v = 0,   rho dv/dt + grad p = 0,
// with material [n_elem, 2] = (rho, c) per element (BM_DG_MIN_COEF..
// BM_DG_MAX_COEF). The strong-form DG-SEM right-hand side is
//   J dq/dt = -sum_a D_a F~^a(q) - sum_faces (s / w) (F* - F(q-)) . n
// at face nodes (w the end GLL weight, s n the outward scaled normal, the
// mean of the two elements' J a^a there), with the numerical flux from the
// face states (p*, v_n*): UPWIND takes the exact Riemann solution with
// impedances Z = rho c on either side, CENTRAL their means; the pressure
// equation takes rho- c-^2 (v_n* - v_n-) and the velocity (p* - p-) / rho-
// along n. Walls take a mirror state: FREE (p+ = -p-, so p* = 0), RIGID
// (v_n+ = -v_n-, so v_n* = 0), ABSORBING (zero exterior state, always the
// upwind flux). With central fluxes on an affine periodic mesh the
// semi-discrete energy
//   E = 1/2 sum J w (p^2 / (rho c^2) + rho |v|^2)
// is conserved exactly; upwind fluxes and absorbing walls dissipate it.
// A step advances q by dt with the five-stage, fourth-order low-storage
// Runge-Kutta method of Carpenter and Kennedy.
// ---------------------------------------------------------------------------

typedef struct bm_dg_acoustic_params {
    bm_dg_mesh mesh;
    bm_dg_bc bc[3];   // PERIODIC, FREE, RIGID or ABSORBING per axis
    bm_dg_flux flux;  // CENTRAL or UPWIND
    float dt;         // in (0, BM_DG_MAX_DT]
    uint32_t n_steps; // 1..BM_DG_MAX_STEPS (ignored by the RHS calls)
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_dg_acoustic_params;

// ---------------------------------------------------------------------------
// 4. Compressible Euler
//
// u = (rho, rho v_x, rho v_y, rho v_z, E) [n_elem, 5, nodes], pressure p =
// (gamma - 1) (E - rho |v|^2 / 2), sound speed c = sqrt(gamma p / rho). The
// right-hand side in flux-differencing form,
//   J du/dt = -sum_a 2 sum_m D_a[n][m] F#(u_n, u_m) . (J a^a_n + J a^a_m)/2
//             - sum_faces (s / w) (F* - F(u-)) . n + J AV(u),
// uses the symmetric two-point flux F# of Kennedy-Gruber ({rho}{v_n}
// {E / rho} energy flux) or Pirozzoli ({rho}{v_n}{(E + p) / rho}), with
// {rho}{v_n} mass flux and {rho}{v_n}{v} + {p} n momentum flux in both, so
// mass, momentum and energy are conserved to rounding. F* is Rusanov (local
// Lax-Friedrichs, max |v_n| + c) or HLL, evaluated once per face node pair.
// RIGID walls mirror the normal velocity; ABSORBING walls copy the interior
// state.
//
// AV is element-local artificial viscosity on the Legendre modes,
//   AV(u) = eps_e (1 / J) V (-sum_a k_a (k_a + 1)) V^-1 (J u),
// which keeps each element's integral and so global conservation. eps_e
// ramps from 0 to av_max over [s0 - kappa, s0 + kappa] of the
// Persson-Peraire indicator of the element's density (section 5),
//   eps_e = av_max / 2 (1 + sin(pi (S_e - s0) / (2 kappa))).
// With av_max > 0, dt av_max 3 p (p + 1) must be at most 2.5.
// A step is SSP-RK3 (Shu-Osher) of size dt. Every stage state, the input
// and the final state need rho >= FLT_MIN and p >= FLT_MIN at every node
// (normal floats: the GPU flushes subnormals to zero); otherwise
// BM_ERR_RANGE, and the steps stop at the first stage that fails.
// ---------------------------------------------------------------------------

typedef struct bm_dg_euler_params {
    bm_dg_mesh mesh;
    bm_dg_bc bc[3];      // PERIODIC, RIGID or ABSORBING per axis
    float gamma;         // in (1, 3]
    bm_dg_split split;   // KG or PIROZZOLI
    bm_dg_flux flux;     // RUSANOV or HLL
    float dt;            // in (0, BM_DG_MAX_DT]
    uint32_t n_steps;    // 1..BM_DG_MAX_STEPS (ignored by the RHS calls)
    float av_max;        // 0 (off) or in (0, 1e6]
    float sensor_s0;     // in [-20, 0]
    float sensor_kappa;  // in (0, 10]
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_dg_euler_params;

// ---------------------------------------------------------------------------
// 5. Modal filter and smoothness indicator
//
// Per element and component, u_hat = (V^-1 x V^-1 x V^-1) u, each mode k =
// (k_x, k_y, k_z) scaled by sigma(k_x) sigma(k_y) sigma(k_z),
//   sigma(k) = 1 (k <= cutoff), exp(-alpha ((k - cutoff) / (p - cutoff))^s),
// and u_out = (V x V x V) u_hat. alpha = 0 leaves u_out = u to rounding.
// sensor [n_elem] (optional) receives the Persson-Peraire indicator of
// component sensor_comp of the input,
//   S_e = log10(|u - u~|^2 / |u|^2),
// where u~ drops the modes with max(k_x, k_y, k_z) = p and |.| is the exact
// L2 norm on the reference cube (Legendre norms 2 / (2 k + 1) per axis),
// clamped below at BM_DG_SENSOR_FLOOR (also when |u| = 0). u_out may be u.
// ---------------------------------------------------------------------------

typedef struct bm_dg_filter_params {
    uint32_t p;
    uint32_t n_comp;      // 1..BM_DG_MAX_COMPS
    float alpha;          // 0..1e3
    float order;          // s in [1, 64]
    uint32_t cutoff;      // 0..p-1
    uint32_t sensor_comp; // below n_comp
    uint32_t threads;
    uint32_t flags; // must be 0
} bm_dg_filter_params;

// Optional diagnostics from the synchronous calls. Pass NULL in hot loops.
//   gpu_elems, cpu_elems: the elements each side ran.
//   iterations: PCG iterations, or time steps.
//   events: SIPG converged (1) or not (0); Euler elements with eps_e > 0 in
//     the last stage; filter elements with S_e above BM_DG_SENSOR_FLOOR.
//   residual: the final relative PCG residual |r| / |M f|.
//   totals:
//     volume:   [0] sum over components of sum J w r, [1] max |r|.
//     sipg:     [0] |M f|^2, [1] |r|^2 at the end, [2] u . M f.
//     acoustic: [0] energy before, [1] energy after (the RHS calls: [0]
//               the energy of q, [1] its rate sum J w (p r_p / (rho c^2) +
//               rho v . r_v)).
//     euler:    [0..4] sum J w u per component after, [5] the smallest
//               density, [6] the smallest pressure, [7] the largest eps_e
//               (the RHS calls: [0..4] sum J w rhs, [5] and [6] of the
//               input).
//     filter:   [0] sum |u|^2 before, [1] after (exact L2 norms, all
//               components), [2] the mean S_e, [3] the largest S_e.
typedef struct bm_dg_info {
    uint32_t gpu_elems;
    uint32_t cpu_elems;
    uint32_t iterations;
    uint32_t events;
    float residual;
    double totals[8];
    double gpu_ns;
} bm_dg_info;

bm_status bm_dg_volume_params_check(const bm_dg_volume_params *p);
bm_status bm_dg_sipg_params_check(const bm_dg_sipg_params *p);
bm_status bm_dg_acoustic_params_check(const bm_dg_acoustic_params *p);
bm_status bm_dg_euler_params_check(const bm_dg_euler_params *p);
bm_status bm_dg_filter_params_check(const bm_dg_filter_params *p);

// ---------------------------------------------------------------------------
// CPU API (performance cores, normal-mode NEON). Safe for concurrent callers
// sharing no outputs. Outputs may not overlap inputs or each other, except
// the in-place u of the solve and the steps and u_out == u of the filter.
// ---------------------------------------------------------------------------

bm_status bm_cpu_dg_volume_rhs_f32(uint32_t n_elem, const float *u,
                                   const float *geom, float *r,
                                   const bm_dg_volume_params *params,
                                   bm_dg_info *info);

// A u for the SIPG operator, as the solve applies it.
bm_status bm_cpu_dg_sipg_apply_f32(const float *kappa, const float *u,
                                   float *au,
                                   const bm_dg_sipg_params *params);

bm_status bm_cpu_dg_sipg_solve_f32(const float *kappa, const float *f,
                                   float *u, const bm_dg_sipg_params *params,
                                   bm_dg_info *info);

bm_status bm_cpu_dg_acoustic_rhs_f32(const float *q, const float *material,
                                     const float *geom, float *rhs,
                                     const bm_dg_acoustic_params *params,
                                     bm_dg_info *info);

bm_status bm_cpu_dg_acoustic_step_f32(float *q, const float *material,
                                      const float *geom,
                                      const bm_dg_acoustic_params *params,
                                      bm_dg_info *info);

bm_status bm_cpu_dg_euler_rhs_f32(const float *u, const float *geom,
                                  float *rhs, const bm_dg_euler_params *params,
                                  bm_dg_info *info);

bm_status bm_cpu_dg_euler_step_f32(float *u, const float *geom,
                                   const bm_dg_euler_params *params,
                                   bm_dg_info *info);

bm_status bm_cpu_dg_modal_filter_f32(uint32_t n_elem, const float *u,
                                     float *u_out, float *sensor,
                                     const bm_dg_filter_params *params,
                                     bm_dg_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine API
// (void * takes bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_dg bm_gpu_dg;

// Creates a thread-safe engine. device and queue may be NULL; both given
// requires queue.device == device. Shaders compile at runtime under
// MTLMathModeSafe into a per-device cached library; pipelines specialize on
// p when first used.
bm_status bm_gpu_dg_create(void *device, void *queue, bm_dg_mode mode,
                           bm_gpu_dg **out, char *message,
                           size_t message_size);

void bm_gpu_dg_free(bm_gpu_dg *ctx);

// Fixes the BM_DG_HETERO GPU share of the elements in (0, 1), or restores
// the adaptive per-shape split when gpu_frac == 0. The adaptive mode refits
// the split from measured GPU and CPU rates, times the GPU alone and the CPU
// alone against it, and recalibrates every 64 calls. A fixed share also
// keeps the solve and the time steps on the GPU.
bm_status bm_gpu_dg_set_split(bm_gpu_dg *ctx, float gpu_frac);

// Composable encoders onto the caller's command buffer. Buffers may be
// private or shared; offsets are 4-byte aligned. Bounds, overlaps, and
// pipeline threadgroup limits are checked and all scratch is allocated
// before any encoder opens, and scratch recycles through a per-slot
// MTLSharedEvent pool with no completion handlers. summary_buf (optional,
// BM_DG_SUMMARY_WORDS uint32_t words) receives
//   [0] elements, [1] 0, [2] 0 = BM_OK, 1 = BM_ERR_NONFINITE,
//   2 = BM_ERR_RANGE, [3] iterations, [4] float bits of the residual,
//   [5] events,
// as bm_dg_info describes them. Exact output bytes written (nothing past
// off + bytes is touched; nodes = (p + 1)^3):
//   volume:   r n_elem*n_comp*nodes*4
//   sipg:     u n_elem*nodes*4
//   acoustic: q n_elem*4*nodes*4, rhs the same
//   euler:    u n_elem*5*nodes*4, rhs the same
//   filter:   u_out n_elem*n_comp*nodes*4, sensor n_elem*4

bm_status bm_gpu_dg_volume_rhs_f32_encode(
    bm_gpu_dg *ctx, void *cb, uint32_t n_elem, void *u_buf, size_t u_off,
    void *geom_buf, size_t geom_off, void *r_buf, size_t r_off,
    void *summary_buf, size_t summary_off, const bm_dg_volume_params *params);

bm_status bm_gpu_dg_sipg_solve_f32_encode(
    bm_gpu_dg *ctx, void *cb, void *kappa_buf, size_t kappa_off, void *f_buf,
    size_t f_off, void *u_buf, size_t u_off, void *summary_buf,
    size_t summary_off, const bm_dg_sipg_params *params);

bm_status bm_gpu_dg_acoustic_rhs_f32_encode(
    bm_gpu_dg *ctx, void *cb, void *q_buf, size_t q_off, void *mat_buf,
    size_t mat_off, void *geom_buf, size_t geom_off, void *rhs_buf,
    size_t rhs_off, void *summary_buf, size_t summary_off,
    const bm_dg_acoustic_params *params);

bm_status bm_gpu_dg_acoustic_step_f32_encode(
    bm_gpu_dg *ctx, void *cb, void *q_buf, size_t q_off, void *mat_buf,
    size_t mat_off, void *geom_buf, size_t geom_off, void *summary_buf,
    size_t summary_off, const bm_dg_acoustic_params *params);

bm_status bm_gpu_dg_euler_rhs_f32_encode(
    bm_gpu_dg *ctx, void *cb, void *u_buf, size_t u_off, void *geom_buf,
    size_t geom_off, void *rhs_buf, size_t rhs_off, void *summary_buf,
    size_t summary_off, const bm_dg_euler_params *params);

bm_status bm_gpu_dg_euler_step_f32_encode(
    bm_gpu_dg *ctx, void *cb, void *u_buf, size_t u_off, void *geom_buf,
    size_t geom_off, void *summary_buf, size_t summary_off,
    const bm_dg_euler_params *params);

bm_status bm_gpu_dg_modal_filter_f32_encode(
    bm_gpu_dg *ctx, void *cb, uint32_t n_elem, void *u_buf, size_t u_off,
    void *out_buf, size_t out_off, void *sensor_buf, size_t sensor_off,
    void *summary_buf, size_t summary_off, const bm_dg_filter_params *params);

// Synchronous calls in ctx's mode. BM_DG_CPU and BM_DG_HETERO reject a
// private buffer in any active slot with BM_ERR_ARG; BM_DG_GPU and BM_DG_AUTO
// run private buffers on the GPU. BM_DG_HETERO splits the volume operator,
// the filter and the acoustic and Euler right-hand sides by element at
// points that keep GPU and CPU outputs off shared 128-byte lines. The solve
// and the time steps run whole on one side, the GPU in one command buffer or
// the CPU, whichever ran the shape faster: every 64 calls on a shape try the
// other side for three calls when its last time, aged 5% a window, is
// unknown or within 25% of the current side's.

bm_status bm_gpu_dg_volume_rhs_f32(bm_gpu_dg *ctx, uint32_t n_elem,
                                   void *u_buf, void *geom_buf, void *r_buf,
                                   const bm_dg_volume_params *params,
                                   bm_dg_info *info);

bm_status bm_gpu_dg_sipg_solve_f32(bm_gpu_dg *ctx, void *kappa_buf,
                                   void *f_buf, void *u_buf,
                                   const bm_dg_sipg_params *params,
                                   bm_dg_info *info);

bm_status bm_gpu_dg_acoustic_rhs_f32(bm_gpu_dg *ctx, void *q_buf,
                                     void *mat_buf, void *geom_buf,
                                     void *rhs_buf,
                                     const bm_dg_acoustic_params *params,
                                     bm_dg_info *info);

bm_status bm_gpu_dg_acoustic_step_f32(bm_gpu_dg *ctx, void *q_buf,
                                      void *mat_buf, void *geom_buf,
                                      const bm_dg_acoustic_params *params,
                                      bm_dg_info *info);

bm_status bm_gpu_dg_euler_rhs_f32(bm_gpu_dg *ctx, void *u_buf,
                                  void *geom_buf, void *rhs_buf,
                                  const bm_dg_euler_params *params,
                                  bm_dg_info *info);

bm_status bm_gpu_dg_euler_step_f32(bm_gpu_dg *ctx, void *u_buf,
                                   void *geom_buf,
                                   const bm_dg_euler_params *params,
                                   bm_dg_info *info);

bm_status bm_gpu_dg_modal_filter_f32(bm_gpu_dg *ctx, uint32_t n_elem,
                                     void *u_buf, void *out_buf,
                                     void *sensor_buf,
                                     const bm_dg_filter_params *params,
                                     bm_dg_info *info);

#ifdef __cplusplus
}
#endif

#endif
