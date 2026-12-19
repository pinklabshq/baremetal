// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_TNS_H
#define BAREMETAL_TNS_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Tensor Network engine across a 10-core pure
// normal-mode ARM64 NEON CPU, a runtime-compiled Metal GPU (MTLMathModeSafe),
// and zero-copy unified-memory concurrent GPU + CPU execution, with zero Apple
// compute framework dependencies:
//
//   1. Batched MPS Inner Product, MPO Expectation, Variance, Local Observables,
//      and Two-Point Spatial Correlators (bm_{cpu,gpu}_tns_expect_f32 + _encode):
//        - Contracts batched real or interleaved-complex Matrix Product States
//          |psi_b> (and optional <phi_b|) of length L, physical dimension
//          d in {2, 3, 4}, bond dimension chi in [1, 64], and Matrix Product
//          Operators W (bond dimension D_W in [1, 16]) inside one command
//          buffer using fused simdgroup_float8x8 MMA / NEON transfer-matrix
//          contractions.
//   2. Batched MPS Canonicalization & Optimal TT-SVD Truncation
//      (bm_{cpu,gpu}_tns_canonicalize_f32 + _encode):
//        - Performs batched left/right Householder QR orthogonalization and
//          optimal Schmidt-value TT-SVD truncation (chi_in -> chi_out with
//          optional relative singular-value cutoff eps) across B chains using
//          pure-baremetal Householder QR + bidiagonal Golub-Kahan SVD inside
//          one command buffer, outputting canonicalized MPS tensors, per-bond
//          von Neumann entanglement entropies S_vN(i) = -sum_k s_k^2 ln s_k^2,
//          exact discarded weight sum_disc s_k^2, and post-truncation norms.
//   3. Batched MPO-MPS Zip-Up Compression
//      (bm_{cpu,gpu}_tns_mpo_apply_f32 + _encode):
//        - Applies an MPO W (bond dimension D_W) to a batch of B MPS chains
//          |psi_b> and compresses the output to bond dimension chi_out in a
//          single fused zip-up LQ + SVD sweep inside one command buffer.
//   4. Batched Two-Site Time-Evolving Block Decimation (TEBD)
//      (bm_{cpu,gpu}_tns_tebd_f32 + _encode):
//        - Advances a batch of B real or complex quantum spin chains over
//          n_steps 2nd-order Suzuki-Trotter even-odd sweeps (fused interior
//          even steps + arbitrary 2-site nearest-neighbor gates + two-site SVD
//          truncation) in real or imaginary time inside one command buffer.
//   5. Batched Two-Site DMRG Effective-Hamiltonian Contraction
//      (bm_{cpu,gpu}_tns_heff_matvec_f32 + _encode):
//        - Applies H_eff * Theta = L_{i-1} W_i W_{i+1} R_{i+2} Theta across B
//          batched two-site tensors (chi up to 128, D_W up to 16) in optimal
//          O(D_W d^2 chi^3 + D_W^2 d^3 chi^2) fused simdgroup_float8x8 MMA
//          contractions inside one command buffer.
//   6. Batched Two-Site Variational DMRG Lanczos Sweep Engine
//      (bm_{cpu,gpu}_tns_dmrg_sweep_f32 + _encode):
//        - Executes full single-command-buffer two-site DMRG sweeps (initial
//          right-canonicalization, environment builds, full-reorthogonalized
//          Krylov/Lanczos lowest-eigenpair solver with Rayleigh-Ritz
//          variational safeguard, two-site SVD split, and left/right
//          environment updates).
//   7. Whole-Machine Unified-Memory BM_TNS_HETERO:
//        - Splits batched chains B across 20-core Metal GPU and 10-core NEON
//          CPU on strict 128-byte cache-line-disjoint boundaries with warm-
//          clock EMA calibration, frac <= 0.0 CPU fallback, and 64-call
//          periodic recalibration.
//
// Tensor memory layouts & open-boundary conventions:
//   - Real tensors use float32; complex tensors (BM_TNS_FLAG_COMPLEX) use
//     interleaved {re, im} float32 pairs (8 bytes/element).
//   - MPS tensor psi: [B, L, d, chi, chi] row-major, indexed
//       psi[b, i, s, al, ar] = ((((b * L + i) * d + s) * chi + al) * chi + ar).
//     Open-boundary convention: at site i = 0 only al = 0 is active; at site
//     i = L - 1 only ar = 0 is active. Unused boundary entries are still
//     validated for finiteness on input and zeroed on output.
//   - MPO tensor W: [L, dw, dw, d, d] (or [B, L, dw, dw, d, d] when
//     BM_TNS_FLAG_MPO_BATCHED is set), indexed
//       W[i, wl, wr, s_bra, s_ket] = (((i * dw + wl) * dw + wr) * d + s_bra) * d + s_ket.
//     Open-boundary convention: at site i = 0 only wl = 0 is active; at site
//     i = L - 1 only wr = 0 is active.
//   - Local operator O: [d, d] indexed O[s_bra, s_ket].
//   - Two-site TEBD gates: [L - 1, d*d, d*d] (or [B, L - 1, d*d, d*d] with
//     BM_TNS_FLAG_MPO_BATCHED), indexed
//       G[bond, s1_out * d + s2_out, s1_in * d + s2_in].
//   - DMRG two-site tensor Theta: [B, d, d, chi, chi], indexed
//       Theta[b, s1, s2, al, ar].
//   - DMRG environments L_env / R_env: [B, dw, chi, chi], indexed
//       L_env[b, wl, al_bra, al_ket], R_env[b, wr, ar_bra, ar_ket].
//
// Composable Metal _encode & error conventions:
//   - Every buffer byte offset passed to _encode APIs must be 4-byte aligned
//     (off = 4u is supported on every buffer slot).
//   - Optional 16-byte summary_buf (4 floats):
//       summary[0] = RMS magnitude of primary output
//       summary[1] = peak magnitude of primary output
//       summary[2] = auxiliary scalar (e.g. mean energy / discarded weight)
//       summary[3] = 0.0f BM_OK, 1.0f BM_ERR_NONFINITE, 2.0f BM_ERR_RANGE
//   - Error priority across CPU, GPU, HETERO, and _encode (for both info == NULL
//     and info != NULL): BM_ERR_NONFINITE strictly outranks BM_ERR_RANGE.

#define BM_TNS_MAX_THREADS 16u
#define BM_TNS_MIN_L 2u
#define BM_TNS_MAX_L 512u
#define BM_TNS_MIN_D 2u
#define BM_TNS_MAX_D 4u
#define BM_TNS_MAX_CHI 64u
#define BM_TNS_MAX_HEFF_CHI 128u
#define BM_TNS_MAX_DW 16u
#define BM_TNS_MAX_BATCH 4096u
#define BM_TNS_MAX_STEPS 1024u
#define BM_TNS_MAX_SWEEPS 64u
#define BM_TNS_MAX_LANCZOS 32u
#define BM_TNS_DEFAULT_LANCZOS 12u
#define BM_TNS_SUMMARY_FLOATS 4u

// Execution placement for bm_gpu_tns.
typedef enum bm_tns_mode {
    BM_TNS_AUTO = 0,
    BM_TNS_GPU = 1,
    BM_TNS_CPU = 2,
    BM_TNS_HETERO = 3
} bm_tns_mode;

// Operation flags (validated per descriptor; unknown bits return BM_ERR_ARG).
enum {
    // Use interleaved complex {re, im} float32 tensors (expect, tebd).
    BM_TNS_FLAG_COMPLEX = 1u << 0,

    // MPO or 2-site gates carry a leading batch dimension [B, ...]
    // (expect, mpo_apply, tebd, heff_matvec, dmrg_sweep).
    BM_TNS_FLAG_MPO_BATCHED = 1u << 1,

    // Normalize each output MPS chain to Euclidean norm ||psi_b|| = 1
    // (canonicalize, mpo_apply, tebd).
    BM_TNS_FLAG_NORMALIZE = 1u << 2,

    // canonicalize: output right-canonical form (orthogonality center at site 0)
    // instead of default left-canonical form (orthogonality center at site L-1).
    BM_TNS_FLAG_RIGHT_CANON = 1u << 3,

    // tebd: imaginary-time evolution (renormalize each bond after SVD to avoid
    // exponential overflow/underflow; final chain normalized to ||psi|| = 1).
    BM_TNS_FLAG_IMAG_TIME = 1u << 4,

    // tebd: distribute singular values symmetrically as U*sqrt(S), sqrt(S)*V^H
    // instead of U, S*V^H (default uses symmetric split for balanced bond norms).
    BM_TNS_FLAG_ASYMM_SPLIT = 1u << 5
};

// Per-call CPU threading control. Passing NULL selects defaults (threads = 0
// uses all performance cores, flags = 0).
typedef struct bm_tns_params {
    uint32_t threads;
    uint32_t flags;
} bm_tns_params;

// ---------------------------------------------------------------------------
// Operation Descriptors
// ---------------------------------------------------------------------------

// 1. Batched MPS inner product, MPO expectation, variance, local observables,
//    and spatial two-point correlators.
//    - batch:       1 .. BM_TNS_MAX_BATCH
//    - L:           2 .. BM_TNS_MAX_L
//    - d:           2 .. BM_TNS_MAX_D
//    - chi:         1 .. BM_TNS_MAX_CHI
//    - dw:          1 .. BM_TNS_MAX_DW (ignored if mpo == NULL, must be >= 1 if mpo != NULL)
//    - corr_site_i: reference site i_0 in [0, L) for correlator <O1_{i0} O2_j>
//    - flags:       0, BM_TNS_FLAG_COMPLEX, BM_TNS_FLAG_MPO_BATCHED
typedef struct bm_tns_expect_desc {
    uint32_t batch;
    uint32_t L;
    uint32_t d;
    uint32_t chi;
    uint32_t dw;
    uint32_t corr_site_i;
    uint32_t flags;
} bm_tns_expect_desc;

// 2. Batched MPS canonicalization & TT-SVD truncation.
//    - batch:   1 .. BM_TNS_MAX_BATCH
//    - L:       2 .. BM_TNS_MAX_L
//    - d:       2 .. BM_TNS_MAX_D
//    - chi_in:  1 .. BM_TNS_MAX_CHI
//    - chi_out: 1 .. chi_in
//    - cutoff:  finite >= 0.0f relative singular value truncation threshold
//               (values < cutoff * sigma_0 are truncated, keeping rank >= 1)
//    - flags:   0, BM_TNS_FLAG_NORMALIZE, BM_TNS_FLAG_RIGHT_CANON
typedef struct bm_tns_canon_desc {
    uint32_t batch;
    uint32_t L;
    uint32_t d;
    uint32_t chi_in;
    uint32_t chi_out;
    float cutoff;
    uint32_t flags;
} bm_tns_canon_desc;

// 3. Batched MPO-MPS zip-up application & SVD compression.
//    - batch:   1 .. BM_TNS_MAX_BATCH
//    - L:       2 .. BM_TNS_MAX_L
//    - d:       2 .. BM_TNS_MAX_D
//    - chi_in:  1 .. BM_TNS_MAX_CHI
//    - chi_out: 1 .. BM_TNS_MAX_CHI
//    - dw:      1 .. BM_TNS_MAX_DW
//    - cutoff:  finite >= 0.0f relative singular value cutoff
//    - flags:   0, BM_TNS_FLAG_MPO_BATCHED, BM_TNS_FLAG_NORMALIZE
typedef struct bm_tns_mpo_apply_desc {
    uint32_t batch;
    uint32_t L;
    uint32_t d;
    uint32_t chi_in;
    uint32_t chi_out;
    uint32_t dw;
    float cutoff;
    uint32_t flags;
} bm_tns_mpo_apply_desc;

// 4. Batched two-site Time-Evolving Block Decimation (TEBD).
//    - batch:   1 .. BM_TNS_MAX_BATCH
//    - L:       2 .. BM_TNS_MAX_L
//    - d:       2 .. BM_TNS_MAX_D
//    - chi:     1 .. BM_TNS_MAX_CHI
//    - n_steps: 1 .. BM_TNS_MAX_STEPS
//    - cutoff:  finite >= 0.0f relative singular value cutoff
//    - flags:   0, BM_TNS_FLAG_COMPLEX, BM_TNS_FLAG_MPO_BATCHED,
//               BM_TNS_FLAG_NORMALIZE, BM_TNS_FLAG_IMAG_TIME,
//               BM_TNS_FLAG_ASYMM_SPLIT
typedef struct bm_tns_tebd_desc {
    uint32_t batch;
    uint32_t L;
    uint32_t d;
    uint32_t chi;
    uint32_t n_steps;
    float cutoff;
    uint32_t flags;
} bm_tns_tebd_desc;

// 5. Batched two-site DMRG effective-Hamiltonian operator application
//    Y = H_eff * Theta = L * W1 * W2 * R * Theta.
//    - batch: 1 .. BM_TNS_MAX_BATCH
//    - d:     2 .. BM_TNS_MAX_D
//    - chi:   1 .. BM_TNS_MAX_HEFF_CHI (up to 128)
//    - dw:    1 .. BM_TNS_MAX_DW
//    - flags: 0, BM_TNS_FLAG_MPO_BATCHED
typedef struct bm_tns_heff_desc {
    uint32_t batch;
    uint32_t d;
    uint32_t chi;
    uint32_t dw;
    uint32_t flags;
} bm_tns_heff_desc;

// 6. Batched two-site variational DMRG Lanczos sweep engine.
//    - batch:         1 .. BM_TNS_MAX_BATCH
//    - L:             2 .. BM_TNS_MAX_L
//    - d:             2 .. BM_TNS_MAX_D
//    - chi:           1 .. BM_TNS_MAX_CHI
//    - dw:            1 .. BM_TNS_MAX_DW
//    - n_sweeps:      1 .. BM_TNS_MAX_SWEEPS
//    - lanczos_iters: 0 -> BM_TNS_DEFAULT_LANCZOS (12), else 2 .. BM_TNS_MAX_LANCZOS
//    - cutoff:        finite >= 0.0f relative SVD cutoff
//    - flags:         0, BM_TNS_FLAG_MPO_BATCHED
typedef struct bm_tns_dmrg_desc {
    uint32_t batch;
    uint32_t L;
    uint32_t d;
    uint32_t chi;
    uint32_t dw;
    uint32_t n_sweeps;
    uint32_t lanczos_iters;
    float cutoff;
    uint32_t flags;
} bm_tns_dmrg_desc;

// Optional execution diagnostics returned by synchronous CPU/GPU calls.
// Pass NULL in timed loops to avoid timestamp wait overhead.
typedef struct bm_tns_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    double output_rms;
    double output_peak;
    double aux_value; // mean energy (dmrg/expect), max disc weight (canon/mpo/tebd)
    double gpu_ns;
} bm_tns_info;

// ---------------------------------------------------------------------------
// Descriptor Validators & Pure-Baremetal Hamiltonian/Gate Builders
// ---------------------------------------------------------------------------

bm_status bm_tns_params_check(const bm_tns_params *params);
bm_status bm_tns_expect_desc_check(const bm_tns_expect_desc *desc);
bm_status bm_tns_canon_desc_check(const bm_tns_canon_desc *desc);
bm_status bm_tns_mpo_apply_desc_check(const bm_tns_mpo_apply_desc *desc);
bm_status bm_tns_tebd_desc_check(const bm_tns_tebd_desc *desc);
bm_status bm_tns_heff_desc_check(const bm_tns_heff_desc *desc);
bm_status bm_tns_dmrg_desc_check(const bm_tns_dmrg_desc *desc);

// Builds exact open-boundary spin-1/2 (d = 2, D_W = 5) 1D Heisenberg XXZ MPO:
//   H = sum_{i=0}^{L-2} [J_xy (S_i^x S_{i+1}^x + S_i^y S_{i+1}^y)
//                        + J_z S_i^z S_{i+1}^z] - h_z sum_{i=0}^{L-1} S_i^z
// Output buffer size: L * 5 * 5 * 2 * 2 floats (L * 100 floats).
bm_status bm_tns_mpo_heisenberg_xxz_f32(uint32_t L, float jxy, float jz,
                                        float hz, float *mpo_out);

// Builds exact open-boundary spin-1/2 (d = 2, D_W = 3) 1D Transverse-Field
// Ising MPO:
//   H = -J_z sum_{i=0}^{L-2} sigma_i^z sigma_{i+1}^z - h_x sum_{i=0}^{L-1} sigma_i^x
// Output buffer size: L * 3 * 3 * 2 * 2 floats (L * 36 floats).
bm_status bm_tns_mpo_tfim_f32(uint32_t L, float jz, float hx, float *mpo_out);

// Builds a single 2-site evolution gate G = exp(-dt * h) (real, imag_time != 0)
// or G = exp(-i * dt * h) (complex interleaved, imag_time == 0) from a real
// symmetric d^2 x d^2 bond Hamiltonian h_mat via pure-baremetal eigensolve.
// Output buffer size: d^4 floats (real) or 2 * d^4 floats (complex).
bm_status bm_tns_tebd_gate_exp_f32(uint32_t d, const float *h_mat, float dt,
                                   int imag_time, float *gate_out);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

// 1. Batched MPS overlap, MPO expectation, variance, local observables, and
//    two-point correlators. At least one output pointer must be non-NULL.
//    - psi:         [B, L, d, chi, chi] (real or complex)
//    - phi:         optional [B, L, d, chi, chi] (NULL -> phi = psi)
//    - mpo:         optional [L, dw, dw, d, d] (or [B, ...]); required for
//                   expect_out or var_out
//    - op1:         optional [d, d]; required for local_out or corr_out
//    - op2:         optional [d, d]; if NULL for corr_out, defaults to op1
//    - overlap_out: optional [B] (real or complex) = <phi_b | psi_b>
//    - expect_out:  optional [B] (real or complex) = <phi_b | W | psi_b>
//    - var_out:     optional [B] (real) = Re(<psi|W^2|psi>/n2) - |<psi|W|psi>/n2|^2
//                   (requires phi == NULL and mpo != NULL)
//    - local_out:   optional [B, L] (real or complex) = <phi_b | O1_i | psi_b>
//    - corr_out:    optional [B, L] (real or complex) = <phi_b | O1_{i0} O2_j | psi_b>
bm_status bm_cpu_tns_expect_f32(const bm_tns_expect_desc *desc,
                                const float *psi, const float *phi,
                                const float *mpo, const float *op1,
                                const float *op2, float *overlap_out,
                                float *expect_out, float *var_out,
                                float *local_out, float *corr_out,
                                const bm_tns_params *params,
                                bm_tns_info *info);

// 2. Batched MPS canonicalization & TT-SVD truncation.
//    - psi_in:          [B, L, d, chi_in, chi_in] float32
//    - psi_out:         [B, L, d, chi_out, chi_out] float32 (disjoint)
//    - entropy_out:     optional [B, L - 1] float32 von Neumann bond entropies
//    - disc_weight_out: optional [B] float32 total discarded singular weight
//    - norm_out:        optional [B] float32 pre-normalization state 2-norm
bm_status bm_cpu_tns_canonicalize_f32(const bm_tns_canon_desc *desc,
                                      const float *psi_in, float *psi_out,
                                      float *entropy_out,
                                      float *disc_weight_out, float *norm_out,
                                      const bm_tns_params *params,
                                      bm_tns_info *info);

// 3. Batched MPO-MPS zip-up application & SVD compression.
//    - psi_in:          [B, L, d, chi_in, chi_in] float32
//    - mpo:             [L, dw, dw, d, d] (or [B, ...]) float32
//    - psi_out:         [B, L, d, chi_out, chi_out] float32 (disjoint)
//    - disc_weight_out: optional [B] float32 total discarded singular weight
bm_status bm_cpu_tns_mpo_apply_f32(const bm_tns_mpo_apply_desc *desc,
                                   const float *psi_in, const float *mpo,
                                   float *psi_out, float *disc_weight_out,
                                   const bm_tns_params *params,
                                   bm_tns_info *info);

// 4. Batched two-site Time-Evolving Block Decimation (TEBD).
//    - psi_in:          [B, L, d, chi, chi] (real or complex)
//    - gates_full:      [L - 1, d^2, d^2] (or [B, ...]) full-step bond gates
//    - gates_half:      optional [L - 1, d^2, d^2] (or [B, ...]) half-step
//                       gates for 2nd-order Suzuki-Trotter (NULL -> 1st-order)
//    - psi_out:         [B, L, d, chi, chi] (real or complex, disjoint)
//    - disc_weight_out: optional [B] float32 total discarded singular weight
//    - entropy_out:     optional [B, L - 1] float32 final bond entropies
bm_status bm_cpu_tns_tebd_f32(const bm_tns_tebd_desc *desc, const float *psi_in,
                              const float *gates_full, const float *gates_half,
                              float *psi_out, float *disc_weight_out,
                              float *entropy_out, const bm_tns_params *params,
                              bm_tns_info *info);

// 5. Batched two-site DMRG effective-Hamiltonian contraction H_eff * Theta.
//    - L_env:     [B, dw, chi, chi] float32
//    - R_env:     [B, dw, chi, chi] float32
//    - W1, W2:    [dw, dw, d, d] (or [B, ...]) float32
//    - theta_in:  [B, d, d, chi, chi] float32
//    - theta_out: [B, d, d, chi, chi] float32 (disjoint)
bm_status bm_cpu_tns_heff_matvec_f32(const bm_tns_heff_desc *desc,
                                     const float *L_env, const float *R_env,
                                     const float *W1, const float *W2,
                                     const float *theta_in, float *theta_out,
                                     const bm_tns_params *params,
                                     bm_tns_info *info);

// 6. Batched two-site variational DMRG Lanczos sweep engine.
//    - psi_in:             [B, L, d, chi, chi] float32
//    - mpo:                [L, dw, dw, d, d] (or [B, ...]) float32
//    - psi_out:            [B, L, d, chi, chi] float32 (disjoint)
//    - energy_out:         [B] float32 final ground-state energy per chain
//    - sweep_energies_out: optional [B, n_sweeps] float32 per-sweep energies
//    - entropy_out:        optional [B, L - 1] float32 final bond entropies
bm_status bm_cpu_tns_dmrg_sweep_f32(const bm_tns_dmrg_desc *desc,
                                    const float *psi_in, const float *mpo,
                                    float *psi_out, float *energy_out,
                                    float *sweep_energies_out,
                                    float *entropy_out,
                                    const bm_tns_params *params,
                                    bm_tns_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_tns bm_gpu_tns;

bm_status bm_gpu_tns_create(void *device, void *queue, bm_tns_mode mode,
                            bm_gpu_tns **out, char *message,
                            size_t message_size);
void bm_gpu_tns_free(bm_gpu_tns *ctx);

// Overrides the GPU workload fraction in (0.0f, 1.0f) for BM_TNS_HETERO splits,
// or restores shape-keyed adaptive EMA calibration when gpu_frac == 0.0f.
bm_status bm_gpu_tns_set_split(bm_gpu_tns *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with any 4-byte-
// aligned byte offset (off = 4u supported on every slot). Validate descriptors,
// buffer bounds, overlaps, and pipeline threadgroup limits and pre-allocate all
// scratch BEFORE opening any compute encoder on cb. Scratch is recycled through
// a per-slot MTLSharedEvent pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries):
//   - expect_f32_encode:       elem_b = complex ? 8 : 4;
//                              overlap_out/expect_out (B*elem_b), var_out (B*4),
//                              local_out/corr_out (B*L*elem_b), summary (16)
//   - canonicalize_f32_encode: psi_out (B*L*d*chi_out^2*4),
//                              entropy_out (B*(L-1)*4), disc_weight_out (B*4),
//                              norm_out (B*4), summary (16)
//   - mpo_apply_f32_encode:    psi_out (B*L*d*chi_out^2*4),
//                              disc_weight_out (B*4), summary (16)
//   - tebd_f32_encode:         elem_b = complex ? 8 : 4;
//                              psi_out (B*L*d*chi^2*elem_b),
//                              disc_weight_out (B*4), entropy_out (B*(L-1)*4),
//                              summary (16)
//   - heff_matvec_f32_encode:  theta_out (B*d^2*chi^2*4), summary (16)
//   - dmrg_sweep_f32_encode:   psi_out (B*L*d*chi^2*4), energy_out (B*4),
//                              sweep_energies_out (B*n_sweeps*4),
//                              entropy_out (B*(L-1)*4), summary (16)

bm_status bm_gpu_tns_expect_f32_encode(
    bm_gpu_tns *ctx, void *cb, const bm_tns_expect_desc *desc, void *psi_buf,
    size_t psi_off, void *phi_buf, size_t phi_off, void *mpo_buf,
    size_t mpo_off, void *op1_buf, size_t op1_off, void *op2_buf,
    size_t op2_off, void *overlap_out_buf, size_t overlap_out_off,
    void *expect_out_buf, size_t expect_out_off, void *var_out_buf,
    size_t var_out_off, void *local_out_buf, size_t local_out_off,
    void *corr_out_buf, size_t corr_out_off, void *summary_buf,
    size_t summary_off, const bm_tns_params *params);

bm_status bm_gpu_tns_canonicalize_f32_encode(
    bm_gpu_tns *ctx, void *cb, const bm_tns_canon_desc *desc, void *psi_in_buf,
    size_t psi_in_off, void *psi_out_buf, size_t psi_out_off,
    void *entropy_out_buf, size_t entropy_out_off, void *disc_weight_out_buf,
    size_t disc_weight_out_off, void *norm_out_buf, size_t norm_out_off,
    void *summary_buf, size_t summary_off, const bm_tns_params *params);

bm_status bm_gpu_tns_mpo_apply_f32_encode(
    bm_gpu_tns *ctx, void *cb, const bm_tns_mpo_apply_desc *desc,
    void *psi_in_buf, size_t psi_in_off, void *mpo_buf, size_t mpo_off,
    void *psi_out_buf, size_t psi_out_off, void *disc_weight_out_buf,
    size_t disc_weight_out_off, void *summary_buf, size_t summary_off,
    const bm_tns_params *params);

bm_status bm_gpu_tns_tebd_f32_encode(
    bm_gpu_tns *ctx, void *cb, const bm_tns_tebd_desc *desc, void *psi_in_buf,
    size_t psi_in_off, void *gates_full_buf, size_t gates_full_off,
    void *gates_half_buf, size_t gates_half_off, void *psi_out_buf,
    size_t psi_out_off, void *disc_weight_out_buf, size_t disc_weight_out_off,
    void *entropy_out_buf, size_t entropy_out_off, void *summary_buf,
    size_t summary_off, const bm_tns_params *params);

bm_status bm_gpu_tns_heff_matvec_f32_encode(
    bm_gpu_tns *ctx, void *cb, const bm_tns_heff_desc *desc, void *L_env_buf,
    size_t L_env_off, void *R_env_buf, size_t R_env_off, void *W1_buf,
    size_t W1_off, void *W2_buf, size_t W2_off, void *theta_in_buf,
    size_t theta_in_off, void *theta_out_buf, size_t theta_out_off,
    void *summary_buf, size_t summary_off, const bm_tns_params *params);

bm_status bm_gpu_tns_dmrg_sweep_f32_encode(
    bm_gpu_tns *ctx, void *cb, const bm_tns_dmrg_desc *desc, void *psi_in_buf,
    size_t psi_in_off, void *mpo_buf, size_t mpo_off, void *psi_out_buf,
    size_t psi_out_off, void *energy_out_buf, size_t energy_out_off,
    void *sweep_energies_out_buf, size_t sweep_energies_out_off,
    void *entropy_out_buf, size_t entropy_out_off, void *summary_buf,
    size_t summary_off, const bm_tns_params *params);

// Synchronous operations honoring ctx's configured bm_tns_mode (AUTO, GPU, CPU,
// or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer slot
// under BM_TNS_CPU and BM_TNS_HETERO with BM_ERR_ARG; execute
// MTLStorageModePrivate buffers cleanly on-device under BM_TNS_GPU and
// BM_TNS_AUTO (including minimal 1-chain shapes without CPU shortcutting).
// Safe for concurrent callers sharing ctx.

bm_status bm_gpu_tns_expect_f32(
    bm_gpu_tns *ctx, const bm_tns_expect_desc *desc, void *psi_buf,
    void *phi_buf, void *mpo_buf, void *op1_buf, void *op2_buf,
    void *overlap_out_buf, void *expect_out_buf, void *var_out_buf,
    void *local_out_buf, void *corr_out_buf, const bm_tns_params *params,
    bm_tns_info *info);

bm_status bm_gpu_tns_canonicalize_f32(
    bm_gpu_tns *ctx, const bm_tns_canon_desc *desc, void *psi_in_buf,
    void *psi_out_buf, void *entropy_out_buf, void *disc_weight_out_buf,
    void *norm_out_buf, const bm_tns_params *params, bm_tns_info *info);

bm_status bm_gpu_tns_mpo_apply_f32(
    bm_gpu_tns *ctx, const bm_tns_mpo_apply_desc *desc, void *psi_in_buf,
    void *mpo_buf, void *psi_out_buf, void *disc_weight_out_buf,
    const bm_tns_params *params, bm_tns_info *info);

bm_status bm_gpu_tns_tebd_f32(
    bm_gpu_tns *ctx, const bm_tns_tebd_desc *desc, void *psi_in_buf,
    void *gates_full_buf, void *gates_half_buf, void *psi_out_buf,
    void *disc_weight_out_buf, void *entropy_out_buf,
    const bm_tns_params *params, bm_tns_info *info);

bm_status bm_gpu_tns_heff_matvec_f32(
    bm_gpu_tns *ctx, const bm_tns_heff_desc *desc, void *L_env_buf,
    void *R_env_buf, void *W1_buf, void *W2_buf, void *theta_in_buf,
    void *theta_out_buf, const bm_tns_params *params, bm_tns_info *info);

bm_status bm_gpu_tns_dmrg_sweep_f32(
    bm_gpu_tns *ctx, const bm_tns_dmrg_desc *desc, void *psi_in_buf,
    void *mpo_buf, void *psi_out_buf, void *energy_out_buf,
    void *sweep_energies_out_buf, void *entropy_out_buf,
    const bm_tns_params *params, bm_tns_info *info);

#ifdef __cplusplus
}
#endif

#endif
