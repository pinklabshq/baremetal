// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_SPECTRAL_H
#define BAREMETAL_SPECTRAL_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Pseudospectral PDE & Chebyshev/Fourier Fluid/Wave
// Solver Engine across 10-core normal-mode ARM64 NEON CPU, runtime-compiled
// Metal GPU (MTLMathModeSafe), and zero-copy unified-memory concurrent
// GPU + CPU execution (zero Apple compute framework dependencies):
//
//   1. Exact 1D & 2D Chebyshev-Gauss-Lobatto (DCT-I) Transform & Spectral
//      Differentiation (bm_{cpu,gpu}_spectral_cheb_diff_f32 + _encode):
//        - Exact O(N log N) DCT-I transform via baremetal Stockham FFT on
//          Gauss-Lobatto nodes x_j = cos(pi * j / (N - 1)) (N = M + 1 with
//          power-of-two M in [4, 4096]) plus exact backward three-term
//          Chebyshev derivative recurrence for 1st and 2nd derivatives, 1D
//          batched and 2D (X, Y, and 2D Laplacian).
//   2. Exact O(N^2 log N) Spectral Helmholtz & Poisson Solver
//      (bm_{cpu,gpu}_spectral_poisson2d_f32 + _encode):
//        - Solves (alpha - Delta) u = f (alpha >= 0) directly in spectral
//          space with zero iterative sweeps on both 2D periodic Fourier
//          domains (fused R2C/C2R + in-SRAM column Green's function + zero-mean
//          gauge for alpha == 0 + optional 2/3 Orszag dealiasing) and 2D mixed
//          Chebyshev-Fourier domains (homogeneous Dirichlet u(+-lx/2, y) = 0
//          via exact decoupled quasi-tridiagonal Chebyshev-Tau elimination).
//   3. Single-CB 2D Incompressible Navier-Stokes Vorticity-Streamfunction
//      Pseudospectral Solver (bm_{cpu,gpu}_spectral_ns2d_f32 + _encode):
//        - Advances dw/dt + (u . grad) w = nu Delta w, Delta psi = -w,
//          u = (dpsi/dy, -dpsi/dx) on [0, lx) x [0, ly) for n_steps inside one
//          MTLCommandBuffer using exact Integrating-Factor RK4 (IFRK4) and
//          exact 2/3-rule Orszag dealiasing, with optional velocity output.
//   4. Single-CB 2D Split-Step Fourier Nonlinear Schrodinger / Gross-Pitaevskii
//      (bm_{cpu,gpu}_spectral_nls2d_f32 + _encode) & Batched 1D
//      Kuramoto-Sivashinsky ETDRK4 (bm_{cpu,gpu}_spectral_ks1d_f32 + _encode):
//        - 2D Strang split-step Fourier solver for
//          i dpsi/dt = -0.5 Delta psi + V(x,y) psi + g |psi|^2 psi with
//          coalesced interior nonlinear steps and unitary L2 mass conservation.
//        - Batched 1D Kuramoto-Sivashinsky u_t + u u_x + u_xx + u_xxxx = 0
//          via Cox-Matthews ETDRK4 with 32-point Kassam-Trefethen complex
//          contour-integral phi-function weights and exact mass conservation.
//   5. Whole-Machine Unified-Memory BM_SPECTRAL_HETERO Engine:
//        - Shape-key-aware adaptive GPU + 10-core NEON CPU execution on strict
//          128-byte cache-line-disjoint batch partitions, honoring frac <= 0.0
//          on CPU with 64-call periodic recalibration.
//
// Complex layout & composable Metal _encode conventions:
//   - Complex float32 arrays (psi_in, psi_out in nls2d) use interleaved
//     {re, im} float32 pairs (2 floats = 8 bytes per complex sample).
//   - Every buffer offset passed to _encode APIs must be 4-byte aligned
//     (off = 4u is supported on every buffer slot, including complex buffers).
//   - Every _encode API accepts an optional summary_buf (16 bytes, 4 floats)
//     reporting unambiguous status codes at summary_out[3]:
//       0.0f = BM_OK
//       1.0f = BM_ERR_NONFINITE
//       2.0f = BM_ERR_RANGE

#define BM_SPECTRAL_MAX_THREADS 16u
#define BM_SPECTRAL_MIN_CHEB_M 4u
#define BM_SPECTRAL_MAX_CHEB_M 4096u
#define BM_SPECTRAL_MIN_FFT 16u
#define BM_SPECTRAL_MAX_FFT_1D 4096u
#define BM_SPECTRAL_MAX_FFT_2D 2048u
#define BM_SPECTRAL_MAX_STEPS 4096u
#define BM_SPECTRAL_MAX_BATCH 65536u
#define BM_SPECTRAL_SUMMARY_FLOATS 4u

// Execution placement for bm_gpu_spectral.
typedef enum bm_spectral_mode {
    BM_SPECTRAL_AUTO = 0,
    BM_SPECTRAL_GPU = 1,
    BM_SPECTRAL_CPU = 2,
    BM_SPECTRAL_HETERO = 3
} bm_spectral_mode;

// Differentiation/transform axis for Chebyshev-Gauss-Lobatto grids.
typedef enum bm_spectral_cheb_axis {
    BM_SPECTRAL_CHEB_AXIS_X = 0,
    BM_SPECTRAL_CHEB_AXIS_Y = 1,
    BM_SPECTRAL_CHEB_AXIS_LAPLACIAN = 2
} bm_spectral_cheb_axis;

// Domain boundary type for 2D spectral Helmholtz/Poisson solves.
typedef enum bm_spectral_domain {
    BM_SPECTRAL_DOMAIN_PERIODIC_2D = 0,
    BM_SPECTRAL_DOMAIN_CHEB_FOURIER_2D = 1
} bm_spectral_domain;

// Operation flags (validated per descriptor; unknown bits return BM_ERR_ARG).
enum {
    // cheb_diff: with order == 0, run inverse DCT-I (coeffs -> nodal values).
    BM_SPECTRAL_CHEB_INVERSE = 1u << 0,

    // poisson2d: apply exact 2/3-rule Orszag dealiasing to spectral solution.
    BM_SPECTRAL_POISSON_DEALIAS = 1u << 0,

    // ks1d: disable 2/3-rule Orszag dealiasing (enabled by default).
    BM_SPECTRAL_KS_NO_DEALIAS = 1u << 0
};

// Per-call threading and flags controls. NULL selects defaults (threads = 0
// uses all performance cores, flags = 0).
typedef struct bm_spectral_params {
    uint32_t threads;
    uint32_t flags;
} bm_spectral_params;

// ---------------------------------------------------------------------------
// Operation Descriptors
// ---------------------------------------------------------------------------

// 1D / 2D Chebyshev-Gauss-Lobatto (DCT-I) transform & differentiation.
// - batch in [1, BM_SPECTRAL_MAX_BATCH].
// - nx = M_x + 1 where M_x is a power of two in [4, 4096].
// - ny >= 1; for AXIS_Y and AXIS_LAPLACIAN, ny = M_y + 1 with M_y a power of
//   two in [4, 4096].
// - order in {0, 1, 2}; AXIS_LAPLACIAN requires order == 2.
// - lx > 0 (2.0f for canonical [-1, 1]); ly > 0 required when axis != AXIS_X
//   (finite >= 0.0f otherwise).
// - flags: BM_SPECTRAL_CHEB_INVERSE allowed only when order == 0 and
//   axis != AXIS_LAPLACIAN.
typedef struct bm_spectral_cheb_diff_desc {
    uint32_t batch;
    uint32_t ny;
    uint32_t nx;
    uint32_t order;
    bm_spectral_cheb_axis axis;
    float lx;
    float ly;
    uint32_t flags;
} bm_spectral_cheb_diff_desc;

// 2D Spectral Helmholtz / Poisson solver: (alpha - Delta) u = f.
// - batch in [1, BM_SPECTRAL_MAX_BATCH].
// - ny: power of two in [16, 2048] (periodic Fourier y-direction).
// - nx: for PERIODIC_2D, power of two in [16, 2048]; for CHEB_FOURIER_2D,
//   M_x + 1 with power-of-two M_x in [4, 2048] (Dirichlet u(+-lx/2, y) = 0).
// - alpha >= 0.0f (0.0f = Poisson -Delta u = f; periodic alpha == 0 sets
//   zero-mean gauge u_hat(0, 0) = 0).
// - lx > 0, ly > 0 (e.g. 2*pi for periodic, 2.0f for canonical [-1, 1]).
// - flags: BM_SPECTRAL_POISSON_DEALIAS (0 or 1).
typedef struct bm_spectral_poisson2d_desc {
    uint32_t batch;
    uint32_t ny;
    uint32_t nx;
    bm_spectral_domain domain;
    float alpha;
    float lx;
    float ly;
    uint32_t flags;
} bm_spectral_poisson2d_desc;

// 2D Periodic Incompressible Navier-Stokes (Vorticity-Streamfunction IFRK4
// with exact 2/3-rule Orszag dealiasing).
// - batch in [1, BM_SPECTRAL_MAX_BATCH].
// - ny, nx: powers of two in [16, 2048].
// - n_steps in [1, BM_SPECTRAL_MAX_STEPS].
// - dt > 0, nu >= 0 (0 = inviscid 2D Euler), lx > 0, ly > 0.
// - flags: 0 (reserved).
typedef struct bm_spectral_ns2d_desc {
    uint32_t batch;
    uint32_t ny;
    uint32_t nx;
    uint32_t n_steps;
    float dt;
    float nu;
    float lx;
    float ly;
    uint32_t flags;
} bm_spectral_ns2d_desc;

// 2D Periodic Nonlinear Schrodinger / Gross-Pitaevskii (Strang Split-Step
// Fourier): i dpsi/dt = -0.5 Delta psi + V(x,y) psi + g |psi|^2 psi.
// - batch in [1, BM_SPECTRAL_MAX_BATCH].
// - ny, nx: powers of two in [16, 2048].
// - n_steps in [1, BM_SPECTRAL_MAX_STEPS].
// - dt > 0, g finite, lx > 0, ly > 0.
// - flags: 0 (reserved).
typedef struct bm_spectral_nls2d_desc {
    uint32_t batch;
    uint32_t ny;
    uint32_t nx;
    uint32_t n_steps;
    float dt;
    float g;
    float lx;
    float ly;
    uint32_t flags;
} bm_spectral_nls2d_desc;

// Batched 1D Periodic Kuramoto-Sivashinsky ETDRK4 (Kassam-Trefethen contour
// weights): u_t + u u_x + u_xx + u_xxxx = 0.
// - batch in [1, BM_SPECTRAL_MAX_BATCH].
// - n: power of two in [16, 4096].
// - n_steps in [1, BM_SPECTRAL_MAX_STEPS].
// - dt > 0, lx > 0 (e.g. 32*pi).
// - flags: 0 or BM_SPECTRAL_KS_NO_DEALIAS.
typedef struct bm_spectral_ks1d_desc {
    uint32_t batch;
    uint32_t n;
    uint32_t n_steps;
    float dt;
    float lx;
    uint32_t flags;
} bm_spectral_ks1d_desc;

// ---------------------------------------------------------------------------
// Optional Diagnostics (pass NULL in hot GPU loops to avoid timestamp sync)
// ---------------------------------------------------------------------------

typedef struct bm_spectral_cheb_diff_info {
    double out_l2;
    double max_abs;
    double gpu_ns;
} bm_spectral_cheb_diff_info;

typedef struct bm_spectral_poisson2d_info {
    double out_l2;
    double max_abs;
    double rhs_mean;
    double gpu_ns;
} bm_spectral_poisson2d_info;

typedef struct bm_spectral_ns2d_info {
    double kinetic_energy;
    double enstrophy;
    double max_abs_omega;
    double gpu_ns;
} bm_spectral_ns2d_info;

typedef struct bm_spectral_nls2d_info {
    double mass_l2;
    double max_abs;
    double gpu_ns;
} bm_spectral_nls2d_info;

typedef struct bm_spectral_ks1d_info {
    double mean_mass;
    double out_l2;
    double max_abs;
    double gpu_ns;
} bm_spectral_ks1d_info;

// ---------------------------------------------------------------------------
// Pure Validators & Chebyshev-Gauss-Lobatto Grid Node Generators
// ---------------------------------------------------------------------------

bm_status bm_spectral_params_check(const bm_spectral_params *params,
                                   uint32_t allowed_flags);
bm_status bm_spectral_cheb_diff_desc_check(
    const bm_spectral_cheb_diff_desc *desc);
bm_status bm_spectral_poisson2d_desc_check(
    const bm_spectral_poisson2d_desc *desc);
bm_status bm_spectral_ns2d_desc_check(const bm_spectral_ns2d_desc *desc);
bm_status bm_spectral_nls2d_desc_check(const bm_spectral_nls2d_desc *desc);
bm_status bm_spectral_ks1d_desc_check(const bm_spectral_ks1d_desc *desc);

// Writes n Chebyshev-Gauss-Lobatto nodes mapped to [a, b] (a < b):
//   x_j = 0.5 * (a + b) + 0.5 * (b - a) * cos(pi * j / (n - 1)), j = 0..n-1.
bm_status bm_spectral_cheb_nodes_f32(uint32_t n, float a, float b,
                                     float *x_out);
bm_status bm_spectral_cheb_nodes_f64(uint32_t n, double a, double b,
                                     double *x_out);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

// 1D / 2D Chebyshev-Gauss-Lobatto (DCT-I) transform & spectral differentiation.
// - in, out: [batch * ny * nx] float32 (disjoint buffers required).
bm_status bm_cpu_spectral_cheb_diff_f32(const bm_spectral_cheb_diff_desc *desc,
                                        const float *in, float *out,
                                        const bm_spectral_params *params,
                                        bm_spectral_cheb_diff_info *info);

// 2D Spectral Helmholtz / Poisson solver (periodic Fourier or Chebyshev-Fourier).
// - rhs, u_out: [batch * ny * nx] float32 (disjoint buffers required).
bm_status bm_cpu_spectral_poisson2d_f32(const bm_spectral_poisson2d_desc *desc,
                                        const float *rhs, float *u_out,
                                        const bm_spectral_params *params,
                                        bm_spectral_poisson2d_info *info);

// 2D Periodic Incompressible Navier-Stokes vorticity-streamfunction IFRK4.
// - omega_in, omega_out: [batch * ny * nx] float32 (disjoint).
// - ux_out, uy_out:      optional [batch * ny * nx] float32 (both NULL or both
//                        non-NULL; disjoint from all other buffers).
bm_status bm_cpu_spectral_ns2d_f32(const bm_spectral_ns2d_desc *desc,
                                   const float *omega_in, float *omega_out,
                                   float *ux_out, float *uy_out,
                                   const bm_spectral_params *params,
                                   bm_spectral_ns2d_info *info);

// 2D Periodic Split-Step Fourier Nonlinear Schrodinger / Gross-Pitaevskii.
// - psi_in, psi_out: [batch * ny * nx * 2] interleaved {re, im} float32.
// - potential:       optional [ny * nx] real float32 V(x, y) (NULL -> V == 0).
bm_status bm_cpu_spectral_nls2d_f32(const bm_spectral_nls2d_desc *desc,
                                    const float *psi_in, const float *potential,
                                    float *psi_out,
                                    const bm_spectral_params *params,
                                    bm_spectral_nls2d_info *info);

// Batched 1D Periodic Kuramoto-Sivashinsky ETDRK4 (Kassam-Trefethen weights).
// - u_in, u_out: [batch * n] float32 (disjoint buffers required).
bm_status bm_cpu_spectral_ks1d_f32(const bm_spectral_ks1d_desc *desc,
                                   const float *u_in, float *u_out,
                                   const bm_spectral_params *params,
                                   bm_spectral_ks1d_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_spectral bm_gpu_spectral;

// Creates a thread-safe Metal GPU / whole-machine spectral solver context.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Shaders compile at runtime under MTLMathModeSafe
// into a per-device cached MTLLibrary.
bm_status bm_gpu_spectral_create(void *device, void *queue,
                                 bm_spectral_mode mode, bm_gpu_spectral **out,
                                 char *message, size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_spectral_free(bm_gpu_spectral *ctx);

// Configures the GPU workload fraction for BM_SPECTRAL_HETERO: gpu_frac in
// (0.0f, 1.0f) pins the split ratio, gpu_frac == 0.0f restores shape-key-aware
// adaptive calibration, and any non-finite or out-of-range value returns
// BM_ERR_ARG.
bm_status bm_gpu_spectral_set_split(bm_gpu_spectral *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets (including off = 4u on every buffer slot). Validate all bounds,
// overlaps, parameters, and pipeline threadgroup limits and pre-allocate all
// scratch BEFORE opening any compute encoder on cb. Recycle scratch via a
// per-slot MTLSharedEvent pool with zero completion handlers.
//
// Exact documented output byte lengths (verified with 0xA5 guard canaries):
//   - cheb_diff_f32_encode:  out: batch * ny * nx * 4 B, summary (opt): 16 B
//   - poisson2d_f32_encode:  u_out: batch * ny * nx * 4 B, summary (opt): 16 B
//   - ns2d_f32_encode:       omega_out: batch * ny * nx * 4 B,
//                            ux_out / uy_out (opt pair): batch * ny * nx * 4 B,
//                            summary (opt): 16 B
//   - nls2d_f32_encode:      psi_out: batch * ny * nx * 8 B,
//                            summary (opt): 16 B
//   - ks1d_f32_encode:       u_out: batch * n * 4 B, summary (opt): 16 B

bm_status bm_gpu_spectral_cheb_diff_f32_encode(
    bm_gpu_spectral *ctx, void *cb, const bm_spectral_cheb_diff_desc *desc,
    void *in_buf, size_t in_off, void *out_buf, size_t out_off,
    void *summary_buf, size_t summary_off, const bm_spectral_params *params);

bm_status bm_gpu_spectral_poisson2d_f32_encode(
    bm_gpu_spectral *ctx, void *cb, const bm_spectral_poisson2d_desc *desc,
    void *rhs_buf, size_t rhs_off, void *u_out_buf, size_t u_out_off,
    void *summary_buf, size_t summary_off, const bm_spectral_params *params);

bm_status bm_gpu_spectral_ns2d_f32_encode(
    bm_gpu_spectral *ctx, void *cb, const bm_spectral_ns2d_desc *desc,
    void *omega_in_buf, size_t omega_in_off, void *omega_out_buf,
    size_t omega_out_off, void *ux_out_buf, size_t ux_out_off, void *uy_out_buf,
    size_t uy_out_off, void *summary_buf, size_t summary_off,
    const bm_spectral_params *params);

bm_status bm_gpu_spectral_nls2d_f32_encode(
    bm_gpu_spectral *ctx, void *cb, const bm_spectral_nls2d_desc *desc,
    void *psi_in_buf, size_t psi_in_off, void *potential_buf,
    size_t potential_off, void *psi_out_buf, size_t psi_out_off,
    void *summary_buf, size_t summary_off, const bm_spectral_params *params);

bm_status bm_gpu_spectral_ks1d_f32_encode(
    bm_gpu_spectral *ctx, void *cb, const bm_spectral_ks1d_desc *desc,
    void *u_in_buf, size_t u_in_off, void *u_out_buf, size_t u_out_off,
    void *summary_buf, size_t summary_off, const bm_spectral_params *params);

// Synchronous operations honoring ctx's configured bm_spectral_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_SPECTRAL_CPU and BM_SPECTRAL_HETERO with BM_ERR_ARG; execute
// MTLStorageModePrivate buffers cleanly on-device under BM_SPECTRAL_GPU and
// BM_SPECTRAL_AUTO (including minimal 1-item shapes without CPU shortcutting).
// Thread-safe for concurrent callers sharing ctx.

bm_status bm_gpu_spectral_cheb_diff_f32(bm_gpu_spectral *ctx,
                                        const bm_spectral_cheb_diff_desc *desc,
                                        void *in_buf, void *out_buf,
                                        const bm_spectral_params *params,
                                        bm_spectral_cheb_diff_info *info);

bm_status bm_gpu_spectral_poisson2d_f32(bm_gpu_spectral *ctx,
                                        const bm_spectral_poisson2d_desc *desc,
                                        void *rhs_buf, void *u_out_buf,
                                        const bm_spectral_params *params,
                                        bm_spectral_poisson2d_info *info);

bm_status bm_gpu_spectral_ns2d_f32(bm_gpu_spectral *ctx,
                                   const bm_spectral_ns2d_desc *desc,
                                   void *omega_in_buf, void *omega_out_buf,
                                   void *ux_out_buf, void *uy_out_buf,
                                   const bm_spectral_params *params,
                                   bm_spectral_ns2d_info *info);

bm_status bm_gpu_spectral_nls2d_f32(bm_gpu_spectral *ctx,
                                    const bm_spectral_nls2d_desc *desc,
                                    void *psi_in_buf, void *potential_buf,
                                    void *psi_out_buf,
                                    const bm_spectral_params *params,
                                    bm_spectral_nls2d_info *info);

bm_status bm_gpu_spectral_ks1d_f32(bm_gpu_spectral *ctx,
                                   const bm_spectral_ks1d_desc *desc,
                                   void *u_in_buf, void *u_out_buf,
                                   const bm_spectral_params *params,
                                   bm_spectral_ks1d_info *info);

#ifdef __cplusplus
}
#endif

#endif
