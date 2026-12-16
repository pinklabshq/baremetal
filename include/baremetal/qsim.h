// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_QSIM_H
#define BAREMETAL_QSIM_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal quantum circuit statevector simulator, fused
// multi-qubit gate-block executor, Pauli-string Hamiltonian expectation,
// Born-rule measurement sampler, and exact adjoint-state differentiation
// engine across 10-core normal-mode ARM64 NEON CPU, 20-core Metal GPU
// (MTLMathModeSafe), and unified-memory heterogeneous execution.
//
// Statevector layout & qubit conventions:
//   - Interleaved complex64 amplitudes (bm_qsim_c32 = {float re, float im},
//     8 bytes per amplitude) of length N = 2^n_qubits (1 <= n_qubits <= 30).
//   - Little-endian qubit indexing: qubit q (0 <= q < n_qubits) corresponds
//     to bit q of basis index idx in [0, 2^n_qubits).
//   - 1-qubit gate U(2) on qubit q uses row/col index b = (idx >> q) & 1.
//   - 2-qubit gate U(4) on (q0, q1) uses textbook row/col index
//     r = (((idx >> q0) & 1) << 1) | ((idx >> q1) & 1) so q0 is the control
//     qubit for CNOT, CZ, CPHASE, CRX, CRY, and CRZ.
//   - Diagonal table on targets[0..k-1] uses row index
//     sum_{j=0..k-1} (((idx >> targets[j]) & 1) << (k - 1 - j)).
//   - Alignment for composable Metal _encode APIs: complex64 buffers require
//     8-byte-aligned byte offsets; scalar float and uint32_t buffers require
//     4-byte-aligned byte offsets.

#define BM_QSIM_MAX_QUBITS 30u
#define BM_QSIM_MAX_THREADS 16u
#define BM_QSIM_MAX_FUSED_K 6u
#define BM_QSIM_MAX_DIAG_TABLE_QUBITS 12u
#define BM_QSIM_MAX_CIRCUIT_GATES 65536u
#define BM_QSIM_MAX_PAULI_TERMS 65536u
#define BM_QSIM_MAX_PARAMS 65536u
#define BM_QSIM_SUMMARY_FLOATS 4u

// Interleaved complex64 amplitude.
typedef struct bm_qsim_c32 {
    float re;
    float im;
} bm_qsim_c32;

// Execution placement for bm_gpu_qsim.
typedef enum bm_qsim_mode {
    BM_QSIM_AUTO = 0,
    BM_QSIM_GPU = 1,
    BM_QSIM_CPU = 2,
    BM_QSIM_HETERO = 3
} bm_qsim_mode;

// Quantum gate kinds supported by the circuit and adjoint engines.
typedef enum bm_qsim_gate_kind {
    BM_QSIM_GATE_U2 = 0,
    BM_QSIM_GATE_H = 1,
    BM_QSIM_GATE_X = 2,
    BM_QSIM_GATE_Y = 3,
    BM_QSIM_GATE_Z = 4,
    BM_QSIM_GATE_S = 5,
    BM_QSIM_GATE_SDG = 6,
    BM_QSIM_GATE_T = 7,
    BM_QSIM_GATE_TDG = 8,
    BM_QSIM_GATE_RX = 9,
    BM_QSIM_GATE_RY = 10,
    BM_QSIM_GATE_RZ = 11,
    BM_QSIM_GATE_PHASE = 12,
    BM_QSIM_GATE_U3 = 13,
    BM_QSIM_GATE_U4 = 14,
    BM_QSIM_GATE_CNOT = 15,
    BM_QSIM_GATE_CZ = 16,
    BM_QSIM_GATE_SWAP = 17,
    BM_QSIM_GATE_ISWAP = 18,
    BM_QSIM_GATE_CPHASE = 19,
    BM_QSIM_GATE_CRX = 20,
    BM_QSIM_GATE_CRY = 21,
    BM_QSIM_GATE_CRZ = 22,
    BM_QSIM_GATE_RXX = 23,
    BM_QSIM_GATE_RYY = 24,
    BM_QSIM_GATE_RZZ = 25,
    BM_QSIM_GATE_TOFFOLI = 26,
    BM_QSIM_GATE_MCPHASE = 27
} bm_qsim_gate_kind;

// Single circuit gate specification.
// For adjoint differentiation, param_idx >= 0 marks a parameterized rotation
// gate (RX, RY, RZ, PHASE, CPHASE, CRX, CRY, CRZ, RXX, RYY, RZZ, MCPHASE)
// whose gradient d<H>/dtheta accumulates into grad[param_idx]; param_idx < 0
// marks a fixed (non-differentiated) gate.
typedef struct bm_qsim_gate {
    bm_qsim_gate_kind kind;
    uint32_t q0;
    uint32_t q1;
    uint32_t q2;
    uint32_t ctrl_mask;
    int32_t param_idx;
    float theta;
    float phi;
    float lam;
    bm_qsim_c32 u[16];
} bm_qsim_gate;

// Diagonal / multi-controlled phase operator modes.
typedef enum bm_qsim_diag_kind {
    BM_QSIM_DIAG_MCPHASE = 0,
    BM_QSIM_DIAG_TABLE = 1,
    BM_QSIM_DIAG_FULL = 2
} bm_qsim_diag_kind;

typedef struct bm_qsim_diag_desc {
    bm_qsim_diag_kind kind;
    uint32_t n_qubits;
    uint32_t ctrl_mask;
    uint32_t n_targets;
    uint32_t targets[BM_QSIM_MAX_DIAG_TABLE_QUBITS];
    float phase;
    uint32_t threads;
    uint32_t flags;
} bm_qsim_diag_desc;

// Circuit & adjoint control flags.
enum {
    // Disable multi-qubit gate fusion (execute one gate per pass).
    BM_QSIM_CIRCUIT_NO_FUSE = 1u << 0
};

typedef struct bm_qsim_circuit_params {
    uint32_t n_qubits;
    uint32_t n_gates;
    uint32_t max_block_qubits;
    uint32_t threads;
    uint32_t flags;
} bm_qsim_circuit_params;

typedef struct bm_qsim_circuit_info {
    uint32_t n_blocks;
    uint32_t n_diag_batches;
    uint32_t gates_fused;
    double gpu_ns;
} bm_qsim_circuit_info;

// Multi-qubit Pauli-string term c_m * P_m in symplectic (x_mask, z_mask) form:
// bit q: (0,0)=I, (1,0)=X, (0,1)=Z, (1,1)=Y.
typedef struct bm_qsim_pauli_term {
    uint32_t x_mask;
    uint32_t z_mask;
    float coeff;
    uint32_t pad;
} bm_qsim_pauli_term;

typedef struct bm_qsim_pauli_params {
    uint32_t n_qubits;
    uint32_t n_terms;
    uint32_t threads;
    uint32_t flags;
} bm_qsim_pauli_params;

typedef struct bm_qsim_pauli_info {
    double expectation;
    double state_norm2;
    double gpu_ns;
} bm_qsim_pauli_info;

typedef struct bm_qsim_sample_params {
    uint32_t n_qubits;
    uint32_t n_shots;
    uint64_t seed;
    uint32_t threads;
    uint32_t flags;
} bm_qsim_sample_params;

typedef struct bm_qsim_sample_info {
    double total_prob;
    double gpu_ns;
} bm_qsim_sample_info;

typedef struct bm_qsim_adjoint_params {
    uint32_t n_qubits;
    uint32_t n_gates;
    uint32_t n_terms;
    uint32_t n_params;
    uint32_t max_block_qubits;
    uint32_t threads;
    uint32_t flags;
} bm_qsim_adjoint_params;

typedef struct bm_qsim_adjoint_info {
    double expectation;
    uint32_t fwd_blocks;
    uint32_t bwd_blocks;
    double gpu_ns;
} bm_qsim_adjoint_info;

// Pure parameter & gate validators and matrix conversion helpers.
bm_status bm_qsim_gate_check(const bm_qsim_gate *gate, uint32_t n_qubits,
                             int allow_param, uint32_t n_params);
bm_status bm_qsim_diag_desc_check(const bm_qsim_diag_desc *desc);
bm_status bm_qsim_circuit_check(const bm_qsim_gate *gates,
                                const bm_qsim_circuit_params *params);
bm_status bm_qsim_pauli_check(const bm_qsim_pauli_term *terms,
                              const bm_qsim_pauli_params *params);
bm_status bm_qsim_sample_params_check(const bm_qsim_sample_params *params);
bm_status bm_qsim_adjoint_params_check(const bm_qsim_gate *gates,
                                       const bm_qsim_pauli_term *terms,
                                       const bm_qsim_adjoint_params *params);

bm_status bm_qsim_gate_to_matrix_1q(const bm_qsim_gate *gate,
                                    bm_qsim_c32 u_out[4]);
bm_status bm_qsim_gate_to_matrix_2q(const bm_qsim_gate *gate,
                                    bm_qsim_c32 u_out[16]);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

// Initializes psi[2^n_qubits] to computational basis state |basis_state>.
bm_status bm_cpu_qsim_init_basis_f32(bm_qsim_c32 *psi, uint32_t n_qubits,
                                     uint32_t basis_state, uint32_t threads);

// Applies an arbitrary 2x2 complex matrix u[4] on target qubit q.
// Supports exact in-place (psi_out == psi_in) or disjoint out-of-place.
bm_status bm_cpu_qsim_apply_1q_f32(const bm_qsim_c32 *psi_in,
                                   bm_qsim_c32 *psi_out, uint32_t n_qubits,
                                   uint32_t q, const bm_qsim_c32 u[4],
                                   uint32_t threads);

// Applies an arbitrary 4x4 complex matrix u[16] on distinct qubits (q0, q1).
// Supports exact in-place (psi_out == psi_in) or disjoint out-of-place.
bm_status bm_cpu_qsim_apply_2q_f32(const bm_qsim_c32 *psi_in,
                                   bm_qsim_c32 *psi_out, uint32_t n_qubits,
                                   uint32_t q0, uint32_t q1,
                                   const bm_qsim_c32 u[16], uint32_t threads);

// Applies a diagonal or multi-controlled phase operator described by desc.
// diag_vals is NULL for BM_QSIM_DIAG_MCPHASE, length 2^n_targets for
// BM_QSIM_DIAG_TABLE, and length 2^n_qubits for BM_QSIM_DIAG_FULL.
// Supports exact in-place (psi_out == psi_in) or disjoint out-of-place.
bm_status bm_cpu_qsim_apply_diag_f32(const bm_qsim_c32 *psi_in,
                                     bm_qsim_c32 *psi_out,
                                     const bm_qsim_c32 *diag_vals,
                                     const bm_qsim_diag_desc *desc);

// Executes a quantum circuit of params->n_gates gates with automatic DAG
// multi-qubit gate-block and diagonal-phase fusion. If psi_in is NULL, starts
// from |0...0>. Supports exact in-place (psi_out == psi_in). info is optional.
bm_status bm_cpu_qsim_run_circuit_f32(const bm_qsim_c32 *psi_in,
                                      bm_qsim_c32 *psi_out,
                                      const bm_qsim_gate *gates,
                                      const bm_qsim_circuit_params *params,
                                      bm_qsim_circuit_info *info);

// Evaluates Hamiltonian expectation <psi| H |psi> = sum_m c_m <psi| P_m |psi>
// in a single fused pass without allocating H|psi>. term_out[n_terms] and
// info are optional.
bm_status bm_cpu_qsim_pauli_expect_f32(const bm_qsim_c32 *psi,
                                       const bm_qsim_pauli_term *terms,
                                       const bm_qsim_pauli_params *params,
                                       float *expect_out, float *term_out,
                                       bm_qsim_pauli_info *info);

// Draws params->n_shots independent computational-basis bitstrings from the
// exact Born distribution p_i = |psi_i|^2 / ||psi||_2^2 using deterministic
// counter-based Philox4x32-10 with 48-bit compensated CDF normalization.
// info is optional.
bm_status bm_cpu_qsim_sample_shots_f32(const bm_qsim_c32 *psi,
                                       uint32_t *shots_out,
                                       const bm_qsim_sample_params *params,
                                       bm_qsim_sample_info *info);

// Computes exact expectation <psi(theta)| H |psi(theta)> and gradient vector
// grad_out[params->n_params] via O(2)-statevector fused adjoint-state
// differentiation. psi_in (NULL => |0...0>), psi_out (optional final state),
// expect_out, and info are optional; grad_out is required.
bm_status bm_cpu_qsim_adjoint_grad_f32(const bm_qsim_c32 *psi_in,
                                       bm_qsim_c32 *psi_out,
                                       const bm_qsim_gate *gates,
                                       const bm_qsim_pauli_term *terms,
                                       float *expect_out, float *grad_out,
                                       const bm_qsim_adjoint_params *params,
                                       bm_qsim_adjoint_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Quantum Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_qsim bm_gpu_qsim;

// Creates a thread-safe Metal GPU / whole-machine quantum simulator context.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles all Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_qsim_create(void *device, void *queue, bm_qsim_mode mode,
                             bm_gpu_qsim **out, char *message,
                             size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_qsim_free(bm_gpu_qsim *ctx);

// Overrides the GPU workload fraction in (0.0f, 1.0f) for BM_QSIM_HETERO
// splits, or restores shape-key-aware adaptive calibration when
// gpu_frac == 0.0f.
bm_status bm_gpu_qsim_set_split(bm_gpu_qsim *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers. Validate all
// dimensions, alignments (8 B for complex64, 4 B for float/uint32_t), bounds,
// overlaps, and pipeline threadgroup limits and pre-allocate all scratch
// BEFORE opening any compute encoder on cb. Recycle temporary scratch via a
// per-slot MTLSharedEvent pool with zero completion handlers.
//
// Documented output byte lengths (for canary / range verification):
//   - apply_1q_f32_encode:     psi_out (2^n_qubits * 8 B)
//   - apply_2q_f32_encode:     psi_out (2^n_qubits * 8 B)
//   - apply_diag_f32_encode:   psi_out (2^n_qubits * 8 B)
//   - run_circuit_f32_encode:  psi_out (2^n_qubits * 8 B)
//   - pauli_expect_f32_encode: expect_out (4 B), optional term_out (n_terms*4 B),
//                              optional summary_out (16 B: [expect, norm2, 0, nf])
//   - sample_shots_f32_encode: shots_out (n_shots * 4 B),
//                              optional summary_out (16 B: [total_prob, 0, 0, status])
//   - adjoint_grad_f32_encode: grad_out (n_params * 4 B),
//                              optional psi_out (2^n_qubits * 8 B),
//                              optional expect_out (4 B),
//                              optional summary_out (16 B: [expect, 0, 0, nf])

bm_status bm_gpu_qsim_apply_1q_f32_encode(bm_gpu_qsim *ctx, void *cb,
                                          void *psi_in_buf, size_t psi_in_off,
                                          void *psi_out_buf, size_t psi_out_off,
                                          uint32_t n_qubits, uint32_t q,
                                          const bm_qsim_c32 u[4]);

bm_status bm_gpu_qsim_apply_2q_f32_encode(bm_gpu_qsim *ctx, void *cb,
                                          void *psi_in_buf, size_t psi_in_off,
                                          void *psi_out_buf, size_t psi_out_off,
                                          uint32_t n_qubits, uint32_t q0,
                                          uint32_t q1,
                                          const bm_qsim_c32 u[16]);

bm_status bm_gpu_qsim_apply_diag_f32_encode(bm_gpu_qsim *ctx, void *cb,
                                            void *psi_in_buf, size_t psi_in_off,
                                            void *psi_out_buf,
                                            size_t psi_out_off,
                                            void *diag_buf, size_t diag_off,
                                            const bm_qsim_diag_desc *desc);

bm_status bm_gpu_qsim_run_circuit_f32_encode(
    bm_gpu_qsim *ctx, void *cb, void *psi_in_buf, size_t psi_in_off,
    void *psi_out_buf, size_t psi_out_off, const bm_qsim_gate *gates,
    const bm_qsim_circuit_params *params);

bm_status bm_gpu_qsim_pauli_expect_f32_encode(
    bm_gpu_qsim *ctx, void *cb, void *psi_buf, size_t psi_off,
    const bm_qsim_pauli_term *terms, void *expect_buf, size_t expect_off,
    void *term_out_buf, size_t term_out_off, void *summary_buf,
    size_t summary_off, const bm_qsim_pauli_params *params);

bm_status bm_gpu_qsim_sample_shots_f32_encode(
    bm_gpu_qsim *ctx, void *cb, void *psi_buf, size_t psi_off, void *shots_buf,
    size_t shots_off, void *summary_buf, size_t summary_off,
    const bm_qsim_sample_params *params);

bm_status bm_gpu_qsim_adjoint_grad_f32_encode(
    bm_gpu_qsim *ctx, void *cb, void *psi_in_buf, size_t psi_in_off,
    void *psi_out_buf, size_t psi_out_off, const bm_qsim_gate *gates,
    const bm_qsim_pauli_term *terms, void *expect_buf, size_t expect_off,
    void *grad_buf, size_t grad_off, void *summary_buf, size_t summary_off,
    const bm_qsim_adjoint_params *params);

// Synchronous operations honoring ctx's configured bm_qsim_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_QSIM_CPU and BM_QSIM_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_QSIM_GPU and BM_QSIM_AUTO (including
// minimal n_qubits = 1, 2). Thread-safe for concurrent callers sharing ctx.

bm_status bm_gpu_qsim_apply_1q_f32(bm_gpu_qsim *ctx, void *psi_in_buf,
                                   void *psi_out_buf, uint32_t n_qubits,
                                   uint32_t q, const bm_qsim_c32 u[4],
                                   uint32_t threads);

bm_status bm_gpu_qsim_apply_2q_f32(bm_gpu_qsim *ctx, void *psi_in_buf,
                                   void *psi_out_buf, uint32_t n_qubits,
                                   uint32_t q0, uint32_t q1,
                                   const bm_qsim_c32 u[16], uint32_t threads);

bm_status bm_gpu_qsim_apply_diag_f32(bm_gpu_qsim *ctx, void *psi_in_buf,
                                     void *psi_out_buf, void *diag_buf,
                                     const bm_qsim_diag_desc *desc);

bm_status bm_gpu_qsim_run_circuit_f32(bm_gpu_qsim *ctx, void *psi_in_buf,
                                      void *psi_out_buf,
                                      const bm_qsim_gate *gates,
                                      const bm_qsim_circuit_params *params,
                                      bm_qsim_circuit_info *info);

bm_status bm_gpu_qsim_pauli_expect_f32(bm_gpu_qsim *ctx, void *psi_buf,
                                       const bm_qsim_pauli_term *terms,
                                       const bm_qsim_pauli_params *params,
                                       float *expect_out, void *term_out_buf,
                                       bm_qsim_pauli_info *info);

bm_status bm_gpu_qsim_sample_shots_f32(bm_gpu_qsim *ctx, void *psi_buf,
                                       void *shots_buf,
                                       const bm_qsim_sample_params *params,
                                       bm_qsim_sample_info *info);

bm_status bm_gpu_qsim_adjoint_grad_f32(bm_gpu_qsim *ctx, void *psi_in_buf,
                                       void *psi_out_buf,
                                       const bm_qsim_gate *gates,
                                       const bm_qsim_pauli_term *terms,
                                       float *expect_out, void *grad_buf,
                                       const bm_qsim_adjoint_params *params,
                                       bm_qsim_adjoint_info *info);

#ifdef __cplusplus
}
#endif

#endif
