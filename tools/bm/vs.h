// SPDX-License-Identifier: Apache-2.0
#ifndef BM_TOOL_VS_H
#define BM_TOOL_VS_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/results.h>
#include <baremetal/status.h>

// The two implementations a head-to-head times: the base, which is Apple's
// library or the reference the case names, and ours.
enum { VS_BASE = 0, VS_OURS = 1 };

// One (case, size) to set up.
#define VS_MAX_DIMS 5
typedef struct vs_request {
    const char *name;
    uint64_t dims[VS_MAX_DIMS];
    int dim_count;
    // VS_BASE or VS_OURS to replace that side's first output with a NaN
    // before its check, so the check must fail; -1 for neither.
    int corrupt;
} vs_request;

// What a case's prepare hands back: both sides set up on the same input values,
// each with its own copy of the inputs and its own outputs, and both outputs
// already checked once.
typedef struct vs_pair {
    void *state;
    // Runs calls back-to-back calls of side and stores the nanoseconds they
    // took in *ns: the CPU counter around the calls, or a GPU case's own
    // timestamps.
    bm_status (*sample)(void *state, int side, uint32_t calls, uint64_t *ns);
    // Releases state. Called once, after the run.
    void (*release)(void *state);
    // The ideal work of one call: one pass over the inputs and outputs, and
    // the arithmetic the result needs.
    double bytes;
    double flops;
    // Calls one hot sample times. A cold sample times one.
    uint32_t calls;
    // The call the base side makes. Against Apple's library it is the fastest
    // of the public calls that compute the case, picked by a short timed trial
    // of each; trials lists every candidate's median per call in ns.
    char base_call[48];
    char trials[192];
    int check_pass[2];
    char check[2][160];
} vs_pair;

// 1 when both sides' outputs passed their checks. A run in which either side,
// ours included, gave a wrong output fails.
int vs_checks_pass(const vs_pair *pair);

// The base's time over ours: above 1 means ours is faster.
double vs_ratio(double base_ns, double ours_ns);

// The side whose block comes first in a turn: the base in even turns, ours
// in odd ones, so each side follows the other equally often.
int vs_first_side(uint64_t turn);

// The most timed samples one block takes, and the most samples one warm-up
// window keeps for its median.
#define VS_MAX_BLOCK 4096

// How a run times the two sides. Hot: a sample is pair->calls back-to-back
// calls. Cold: a sample is one call after idle_ns asleep, long enough for the
// pool's threads to stop spinning and sleep.
typedef struct vs_block_policy {
    int cold;
    // A turn's first block takes timed samples until they number at least
    // block_samples and cover at least block_ns, at most VS_MAX_BLOCK; the
    // second block takes as many.
    uint32_t block_samples;
    uint64_t block_ns;
    // Before its timed samples a block runs untimed samples of its own side
    // in windows covering warm_ns each, at least one sample per window. It
    // stops once the last three windows' median sample times agree within
    // the fraction stable and the windows cover min_warm_ns, or once they
    // cover max_warm_ns. A stable of 0 stops after one window.
    uint64_t warm_ns;
    double stable;
    uint64_t min_warm_ns;
    uint64_t max_warm_ns;
    uint64_t idle_ns;
} vs_block_policy;

vs_block_policy vs_block_policy_hot(void);
vs_block_policy vs_block_policy_cold(void);

// The state of one run, for bm_run_samples through vs_runner_sample. Zero it,
// then set pair and policy.
typedef struct vs_runner {
    vs_pair *pair;
    vs_block_policy policy;
    // Every timed base sample, in order.
    bm_samples base;
    // Ours' timed samples of the last turn not yet handed out, and the
    // base's block of that turn before it joins base.
    uint64_t queue[VS_MAX_BLOCK];
    uint64_t base_block[VS_MAX_BLOCK];
    uint32_t queued;
    uint32_t next;
    uint64_t turns;
    // Untimed warm-up time per side, and the blocks whose warm-up hit
    // max_warm_ns before the windows agreed.
    uint64_t warm_ns[2];
    uint64_t unsettled[2];
    // Process CPU time, every thread, over each side's timed samples (and, in
    // a cold run, the idle time after each, where the pool spins down), and
    // the calls those samples made.
    uint64_t cpu_ns[2];
    uint64_t calls[2];
} vs_runner;

// A bm_run_samples workload that hands out ours' samples one at a time and
// runs a turn whenever none is left: one block of each side, in the order
// vs_first_side gives. Alternating blocks instead of single calls lets each
// side be timed with its own buffers in cache and its own threads in the
// state its previous calls left, whatever the other side did. The base's
// samples go to runner->base.
bm_status vs_runner_sample(void *ctx, uint64_t *ns);

// Trims runner->base to the samples taken in step with ours' sampled ones:
// drops the first warmup and keeps count.
void vs_runner_trim(vs_runner *runner, uint32_t warmup, size_t count);

// Sets up request, runs each side once on fresh inputs and checks its output
// against a CPU reference, and fills pair. Returns BM_OK, or an error with the
// reason in message; a failed prepare leaves nothing to release.
typedef bm_status (*vs_prepare)(const vs_request *request, vs_pair *pair,
                                char *message, size_t message_size);

// Accelerate against our CPU routines, and ours single-threaded against ours
// split, for the cases in cmd_vs.c that name it.
bm_status vs_cpu_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// The GPU cases: a chain of elementwise ops by our fused kernel against
// MPSGraph's chain of the same ops, our chain of one dispatch per op against
// the fused kernel, our indirect command buffer against that chain, and one
// tiny op against MPSGraph and MPS. Each side is timed end to end, from the
// clock before its call to the return of its wait, and each side waits the way
// its own short trial found faster.
//
// The split product is the other way in: the fastest of the four public calls
// that compute one float32 matrix product on a single device, against ours with
// the product cut across the CPU and the GPU at once.
bm_status vs_gpu_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// CPU SME2 int8 outer-product GEMM (bm_sme_igemm_f32) raced head to head
// against Apple GPU MPSMatrixMultiplication (MPSDataTypeInt8 -> Float32).
bm_status vs_igemm_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Standalone Metal GPU int8 GEMM (BM_GEMM_I8_F32) raced head to head against
// Apple GPU MPSMatrixMultiplication (MPSDataTypeInt8 -> Float32).
bm_status vs_gpu_igemm_prepare(const vs_request *request, vs_pair *pair,
                               char *message, size_t message_size);

// Whole-machine int8 GEMM (bm_igemm_f32_hetero: Metal GPU int8 + CPU SME2
// SMOPA) raced head to head against Apple GPU MPSMatrixMultiplication.
bm_status vs_hetero_igemm_prepare(const vs_request *request, vs_pair *pair,
                                  char *message, size_t message_size);

// Quantized W4A16 GEMM/GEMV cases (gpu.w4a16, sme.w4a16, gemm.hetero.w4a16)
// raced head to head against Apple's fastest MPSGraph UInt4 dequantize +
// matmul formulation.
bm_status vs_qgemm_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Fused Metal GPU scaled dot-product attention (bm_sdpa: FlashAttention
// prefill, causal, GQA, split-KV FlashDecoding, PagedAttention, and quantized
// Int8/Q4 KV-cache FlashDecoding) raced head to head against Apple's fastest
// MPSGraph SDPA / gather / dequantizeTensor path.
bm_status vs_sdpa_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Fused Transformer elementwise and reduction ops (GPU FP16 against MPSGraph /
// MPSMatrixSoftMax and CPU FP32 against Accelerate vDSP / cblas / BNNS).
bm_status vs_mlops_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// CPU SME2 1-bit binary outer-product GEMM (sme.bgemm: bm_sme_bgemm_f32 vs
// fastest of Accelerate cblas_sgemm, MPS FP16, and MPS Int8) and binary
// Hamming distance matrix (sme.hamming: bm_sme_hamming vs 10-core tiled NEON
// vcnt popcount).
bm_status vs_bgemm_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// End-to-end quantized W4A16 Llama-3 Transformer layer decode and prefill
// raced head to head against Apple's fastest single-graph MPSGraph layer.
bm_status vs_transformer_prepare(const vs_request *request, vs_pair *pair,
                                 char *message, size_t message_size);

// BitNet b1.58 2-bit ternary GEMM/GEMV cases (gpu.bitnet, sme.bitnet,
// sme.bitnet.a4, gemm.hetero.bitnet, gemm.hetero.bitnet.a4) raced head to head
// against Apple's fastest exact matmul (Accelerate cblas_sgemm, MPS FP16/Int8,
// and MPSGraph UInt4 dequantize + matmul).
bm_status vs_bitnet_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Complete 16-layer quantized W4A16 Llama-3.2 1B model (embedding -> 16 layers
// -> final RMSNorm -> 128,256-vocab W4A16 LM head -> logits + argmax) raced
// head to head against Apple's fastest 16-layer MPSGraph model.
bm_status vs_llm_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// End-to-end BitNet b1.58 ternary Llama-3 Transformer layer (W1.58A8 and
// W1.58A4, decode and prefill) raced head to head against Apple's fastest
// single-graph MPSGraph layer (FP16 and UInt4 ternary, L1/L0/executable).
bm_status vs_transformer_bitnet_prepare(const vs_request *request,
                                        vs_pair *pair, char *message,
                                        size_t message_size);

// Complete 16-layer BitNet b1.58 ternary Llama-3.2 1B model (W1.58A8 and
// W1.58A4, decode and prefill: embedding -> 16 SubLN ternary layers -> final
// RMSNorm -> 128,256-vocab W4A16 LM head -> logits + argmax) raced head to head
// against Apple's fastest 16-layer MPSGraph model.
bm_status vs_llm_bitnet_prepare(const vs_request *request, vs_pair *pair,
                                char *message, size_t message_size);

// Exact int16 GEMM cases: CPU SME2 (sme.i16gemm.i32 / sme.i16gemm.i64),
// standalone Metal GPU (gpu.i16gemm.i32 / gpu.i16gemm.i64), and whole-machine
// Metal GPU + CPU SME2 (gemm.hetero.i16.i32 / gemm.hetero.i16.i64) raced head
// to head against every working exact Apple baseline plus 10-core NEON.
bm_status vs_i16gemm_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size);

// Quantized W4A16 Mixture-of-Experts FFN layers (Qwen3-30B-A3B and Mixtral-8x7B,
// decode and prefill) raced head to head against Apple's fastest passing exact
// MPSGraph formulation.
bm_status vs_moe_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// End-to-end quantized W4A16 sparse MoE Transformer layers (Qwen3-30B-A3B and
// Mixtral-8x7B) and multi-layer Qwen3-30B-A3B MoE LLM (L=8 distinct layers +
// 151,936-vocab W4A16 LM head + GPU argmax, decode and prefill) raced head to
// head against Apple's fastest exact MPSGraph formulations.
bm_status vs_llm_moe_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size);

// Baremetal speculative decoding (4-layer Llama-3.2 1B-width draft + 8-layer
// Llama-3.1 8B-width target, tied W4A16 embed/LM head, 1-CB GPU-chained) on
// strided FP16 and paged Q4 KV caches raced head to head against Apple's
// fastest exact MPSGraph speculative step.
bm_status vs_spec_decode_prepare(const vs_request *request, vs_pair *pair,
                                 char *message, size_t message_size);

// Single-precision 1D C2C, 1D R2C, 2D C2C, and whole-machine (Metal GPU +
// 10-core NEON CPU) FFT cases raced head to head against Apple's fastest
// Accelerate vDSP (pure split-complex) and MPSGraph (+ shared-event spin-wait)
// formulations.
bm_status vs_fft_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Baremetal 2D and depthwise convolution cases (GPU FP16/FP32 Winograd +
// Implicit-GEMM, GPU FP16 7x7 halo-tiled depthwise, CPU FP32 SME2/NEON, and
// whole-machine GPU + CPU hetero) raced head to head against Apple's fastest
// passing MPSGraph, MPSCNNConvolution, and Accelerate BNNS/cblas baselines.
bm_status vs_conv2d_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Single-precision parallel radix sort, ArgSort, inclusive prefix scan,
// batched Top-K, and whole-machine (Metal GPU + 10-core NEON CPU) cases raced
// head to head against Apple Accelerate vDSP / qsort and MPSGraph (+ shared
// event spin-wait).
bm_status vs_sort_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Baremetal dense linear algebra solver cases (CPU FP64 SME2+NEON POTRF,
// GETRF, TRSM; Metal GPU FP32 TRSM; whole-machine GPU+CPU FP32 POTRF and
// GETRF) raced head to head against Apple's fastest Accelerate $NEWLAPACK,
// legacy LAPACK, CBLAS, and MPSMatrixDecomposition / MPSMatrixSolveTriangular
// baselines with zero layout tax.
bm_status vs_lapack_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Baremetal sparse linear algebra cases (CSR FP64/FP32 SpMV on uniform and
// power-law hub-row matrices, CSR FP32 SpMM, 32x32 BSR FP16/FP32 SpMM on Metal
// GPU and CPU SME2, and whole-machine NNZ-balanced GPU + CPU SME2 BSR FP16
// SpMM) raced head to head against Apple Accelerate Sparse BLAS, cblas_sgemm,
// and MPS / MPSGraph (+ shared-event spin-wait).
bm_status vs_sparse_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Baremetal vector transcendental math cases (CPU FP64 NEON exp and sincos,
// Metal GPU FP32 exp, sincos, and erf, and whole-machine GPU+CPU FP32 pow)
// raced head to head against Apple's fastest Accelerate vForce, libm, and
// MPSGraph (L1/L0/executable with symmetric shared-event spin-wait) baselines.
bm_status vs_vmath_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Baremetal orthogonal factorization and least-squares cases (CPU FP64
// SME2+NEON GEQRF, TSQR, GELS; Metal GPU FP32 GEQRF, TSQR; whole-machine
// lookahead GPU+CPU FP32 GEQRF) raced head to head against Apple's fastest
// passing Accelerate $NEWLAPACK (dgeqrf_/dgeqrt_/dlatsqr_/dgels_ and FP32
// equivalents) and legacy LAPACK baselines with zero layout tax.
bm_status vs_qr_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size);

// Baremetal fused zero-materialization dense vector similarity search (KNN)
// cases (CPU NEON+SME2 FP32 L2, Metal GPU FP16 IP/Cosine/L2 and FP32 L2, and
// whole-machine GPU + dual-SME2 FP16) raced head to head against Apple's
// fastest passing Accelerate cblas, MPSMatrixMultiplication, and MPSGraph
// (L1/L0/executable with symmetric shared-event spin-wait) baselines.
bm_status vs_knn_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Baremetal symmetric eigensolver, exact SVD, and randomized SVD cases
// (CPU FP64 SME2+NEON SYEVD/GESVD, pure Metal GPU FP32 SYEVD, and whole-
// machine GPU+CPU FP32 SYEVD/GESVD/RSVD) raced head to head against Apple's
// fastest passing Accelerate $NEWLAPACK, legacy LAPACK, and MPSMatrix +
// $NEWLAPACK HMT RSVD baselines with zero layout tax.
bm_status vs_eigen_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Baremetal Mamba-2 / State-Space Model (SSM) cases (Metal GPU FP16 recurrent
// step, Metal GPU FP16/FP32 chunked SSD, CPU Dual-SME2 + NEON FP32 chunked SSD,
// Metal GPU FP16 causal Conv1d + SiLU, and whole-machine GPU + Dual-SME2 FP16
// chunked SSD) raced head to head against Apple's fastest passing MPSGraph
// (L1/L0/executable with symmetric shared-event spin-wait) and Accelerate
// cblas_sgemm baselines.
bm_status vs_ssm_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Baremetal image and vision processing cases (GPU single-pass halo Gaussian
// blur, edge-preserving 2D bilateral filter, AA Lanczos-3 resize; 10-core NEON
// L1-strip-fused CPU Gaussian blur; whole-machine GPU+CPU row-band histogram
// and Gaussian blur) raced head to head against Apple Accelerate vImage,
// MPSImage (zero-copy linear and pre-uploaded private textures + .ev), and
// MPSGraph (+ .ev) baselines with zero layout or copy tax.
bm_status vs_img_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Baremetal audio and digital signal processing cases (CPU NEON parallel
// prefix-scan biquad IIR, Metal GPU parallel affine-scan biquad IIR, Metal GPU
// direct + fused overlap-save FIR convolution, fused Metal GPU STFT and
// Whisper-scale Log-Mel spectrogram, and whole-machine GPU + 10-core CPU
// Log-Mel) raced head to head against Apple Accelerate vDSP (single-threaded
// and GCD multi-threaded, plus cblas_sgemm + vvlogf) and MPSGraph
// (L1/L0/executable with symmetric shared-event spin-wait).
bm_status vs_dsp_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Baremetal fused ML training and optimization cases (GPU online FP16
// cross-entropy loss+dLogits, GPU and whole-machine GPU+CPU FP32 decoupled
// AdamW, GPU atomic-free FlashAttention-2 backward, GPU persistent RMSNorm
// backward, and GPU fused SwiGLU backward) raced head to head against Apple's
// fastest passing MPSGraph (autograd and manual L1/L0/exL1/exL0 + .ev) and
// 10-core Accelerate vDSP baselines.
bm_status vs_train_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Baremetal iterative sparse linear solver cases (10-core NEON single-epoch
// fused CPU PCG and BiCGSTAB in FP64, single-command-buffer batched Metal GPU
// PCG, BiCGSTAB, and restarted GMRES(30) in FP32, and whole-machine mixed-
// precision FP64 iterative-refinement PCG) raced head to head against Apple
// Accelerate SparseSolve (SparseConjugateGradient and SparseGMRES with
// pre-built SparsePreconditionerDiagonal) to the exact same pure-double true
// relative residual across 100% of rows.
bm_status vs_solver_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Whole-machine counter-based PRNG, Quasi-Monte Carlo, and fused Monte Carlo
// cases (10-core NEON and Metal GPU Philox-4x32-10 Uniform and Box-Muller
// Normal, whole-machine GPU + 10-core CPU Normal, single-pass Gumbel-Max
// Categorical sampling, and zero-materialization GBM option pricing) raced
// head to head against Apple MPSMatrixRandom, MPSGraph (L1/L0/executable +
// shared-event spin-wait), and Accelerate BNNSRandom / vForce / vDSP.
bm_status vs_rand_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal 3D volumetric compute cases (3D C2C FFT, 2.5D
// Z-streaming 7-pt and 27-pt 3D stencils, whole-machine GPU + 10-core NEON
// 7-pt 3D stencil, multi-step temporal-blocked 3D Acoustic Wave FDTD, and
// 3x3x3 depthwise 3D convolution) raced head to head against Apple's fastest
// passing MPSGraph (L1/L0/exL1/exL0 + .ev) and 10-core Accelerate vDSP.
bm_status vs_grid3d_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Whole-machine parallel graph analytics and shortest-path cases (Metal GPU
// and whole-machine GPU + 10-core CPU PageRank, 10-core CPU Beamer push-pull
// BFS, Metal GPU batched-frontier SSSP, Metal GPU Afforest/SV connected
// components, and whole-machine GPU + 10-core CPU degree-ordered DAG triangle
// counting) raced head to head against Apple Accelerate Sparse BLAS, vDSP,
// MPSGraph (L1/L0/executable + shared-event spin-wait), and 10-core Apple GCD.
bm_status vs_graph_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Whole-machine baremetal classical particle physics, N-Body & molecular
// dynamics cases (direct all-pairs Plummer N-Body in GPU FP32, whole-machine
// GPU + 10-core NEON FP32, and 10-core NEON FP64; single-command-buffer
// multi-step Velocity-Verlet; and O(N) periodic 3D cell-list Lennard-Jones
// 12-6 MD forces on GPU and whole-machine GPU + 10-core NEON) raced head to
// head against Apple's fastest passing MPSGraph (L1/L0/exL1/exL0 + .ev) and
// 10-core Accelerate vForce/vDSP baselines.
bm_status vs_nbody_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Whole-machine baremetal clustering and statistical ML cases (GPU and
// whole-machine GPU+CPU K-Means assignment and 10-iteration Lloyd's fit,
// Dual-SME2 FP64 K-Means assignment, GPU and whole-machine GPU+CPU diagonal
// GMM EM, and single-pass fused GPU L2 logistic regression) raced head to head
// against Apple MPSGraph (L1/L0/exL1/exL0 + .ev) and 10-core Accelerate.
bm_status vs_cluster_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size);

// Whole-machine baremetal 3D computational geometry, Karras LBVH ray-tracing,
// exact 3D point-cloud 1-NN and ball-radius search, and rigid 3D ICP
// registration cases raced head to head against Apple Metal hardware
// raytracing (MTLAccelerationStructure / raytracing::intersector), MPSGraph,
// Accelerate, and 10-core GCD LBVH baselines.
bm_status vs_geom_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal numerical optimization, Kalman filtering, and
// quadratic programming cases (GPU and whole-machine GPU + 10-core NEON
// batched Joseph-form Kalman filter, GPU and whole-machine batched convex
// ADMM QP solver, 10-core Dual-SME2/NEON FP64 multi-RHS NNLS, and fused GPU
// box-constrained L-BFGS-B logistic regression) raced head to head against
// Apple's fastest verified Accelerate ($NEWLAPACK/cblas/vDSP/vForce) and
// MPSGraph (L1/L0/exL1/exL0 + .ev) baselines.
bm_status vs_opt_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal data compression, columnar SIMD bit-packing, Parquet
// BYTE_STREAM_SPLIT, hardware Castagnoli CRC32C, and parallel BLAKE3-256
// hashing cases raced head to head against Apple Compression.framework
// (COMPRESSION_LZ4_RAW), CommonCrypto (CC_SHA256), Accelerate (vImage / vDSP),
// and 10-core GCD baselines.
bm_status vs_codec_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Whole-machine baremetal columnar relational analytics and OLAP query engine
// cases (GPU predicate filter & order-preserving index compaction, GPU and
// whole-machine GPU + 10-core CPU GROUP BY SUM/MIN/MAX/COUNT, GPU and
// whole-machine PK-FK inner equi-join, and whole-machine single-pass fused
// filtered aggregation) raced head to head against Apple MPSGraph
// (L1/L0/exL1/exL0 + .ev), Accelerate vDSP, and 10-core GCD baselines.
bm_status vs_olap_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal N-D tensor algebra, zero-copy permute, batched
// strided GEMM (GPU, HETERO, and 10-core Dual-SME2 FP64), fused mode-n TTM,
// and single-pass 3D MTTKRP cases raced head to head against Apple
// MPSMatrixMultiplication, MPSGraph (L1/L0/exL1/exL0 + .ev), and Accelerate
// (1T and 10-core GCD cblas / vDSP) baselines.
bm_status vs_tensor_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Whole-machine baremetal computational genomics and sequence alignment cases
// (GPU and whole-machine GPU + 10-core NEON affine-gap DNA Smith-Waterman,
// GPU and whole-machine multi-word bit-parallel Myers edit distance, whole-
// machine canonical (w, k)-minimizer extraction, and whole-machine checkpointed
// DNA FM-Index backward search) raced head to head against 10-core GCD scalar
// Gotoh DP, Wagner-Fischer DP, monotonic-deque sliding-window, and FM-Index
// baselines.
bm_status vs_bio_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal cryptography, authenticated encryption, and
// post-quantum NTT cases (10-core ARMv8 Crypto AES-256-GCM, whole-machine
// ChaCha20-Poly1305 AEAD, Metal GPU batched SHA-256, whole-machine binary
// SHA-256 Merkle tree, and whole-machine FIPS 203 ML-KEM Kyber & 32-bit FHE
// negacyclic NTT) raced head to head against Apple CommonCrypto (1T & 10-core
// GCD) and 10-core GCD reference implementations.
bm_status vs_crypto_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Whole-machine baremetal 3D Gaussian Splatting and differentiable tiled
// rasterizer cases (whole-machine GPU + 10-core NEON degree-3 SH EWA
// projection, GPU 64-bit tile-depth radix sort and range extraction, GPU and
// whole-machine 16x16 tiled forward alpha-blending rasterizer, GPU
// differentiable back-to-front backward rasterizer, and single-command-buffer
// end-to-end render pipeline) raced head to head against Apple MPSGraph
// (L1/L0/exL1/exL0 + .ev), Accelerate vForce, and 10-core GCD baselines.
bm_status vs_splat_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Whole-machine baremetal 3D Computational Fluid Dynamics cases (GPU 4-step
// and whole-machine single-step D3Q19 Lattice-Boltzmann BGK, whole-machine
// 3D MacCormack velocity advection, GPU 2-V-cycle 3D Geometric Multigrid
// pressure Poisson, whole-machine 3D divergence + pressure-gradient
// projection, and single-CB 3D Navier-Stokes Chorin projection step) raced
// head to head against Apple MPSGraph (L1/L0/exL1/exL0 + .ev) and 1T/10-core
// GCD reference implementations.
bm_status vs_cfd_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal 256-bit BN254 Montgomery prime-field arithmetic
// (Fr mul & O(N) batch inversion), large single-polynomial BN254 Fr NTT,
// GPU and whole-machine BN254 G1 signed-window Pippenger MSM, and whole-
// machine Poseidon2 binary ZK Merkle tree cases raced head to head against
// 1T and strong zero-malloc 10-core GCD reference baselines.
bm_status vs_zk_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size);

// Whole-machine baremetal histogram GBDT and forest inference cases (GPU and
// whole-machine GPU + 10-core NEON 256-bin histogram build, whole-machine
// quantile binning & transposition, single-CB GPU multi-tree L2 histogram
// training with exact sibling subtraction, and GPU & whole-machine batched
// tree-ensemble inference) raced head to head against Apple MPSGraph
// (L1/L0/exL1/exL0 + .ev), Accelerate vDSP, and 1T/10-core GCD baselines.
bm_status vs_gbdt_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal Optimal Transport cases (zero-materialization GPU
// and whole-machine Flash-Sinkhorn log-domain OT, Flash barycentric transport
// map, explicit dense-cost Sinkhorn, whole-machine Sliced Wasserstein-2, and
// parallel Bertsekas epsilon-scaling Auction assignment) raced head to head
// against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate (cblas_sgemm,
// vForce, vDSP_vsort), and 10-core GCD / exact Hungarian baselines.
bm_status vs_ot_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size);

// Whole-machine baremetal sequence dynamic programming and structured
// prediction cases (GPU and whole-machine log-domain CTC loss+grad, GPU and
// whole-machine anti-diagonal Soft-DTW forward+backward, single-CB GPU linear-
// chain CRF marginals + Viterbi decoding, and whole-machine CTC prefix beam
// search) raced head to head against Apple MPSGraph (L1/L0/exL1/exL0 + .ev)
// and zero-malloc 10-core Accelerate/GCD baselines.
bm_status vs_seq_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal 3D Matrix-Free Tetrahedral FEM & Hyperelastic Solid
// Mechanics cases (GPU and whole-machine Stable Neo-Hookean forces + energy,
// GPU and whole-machine matrix-free linear elasticity K * u, single-CB GPU
// 3x3 Block-Jacobi PCG static elasticity solve, and single-CB multi-step
// explicit Velocity-Verlet hyperelastic dynamics) raced head to head against
// Apple Accelerate Sparse BLAS (SparseMultiply / SparseSolve), MPSGraph
// (L1/L0/exL1/exL0 + .ev), and zero-malloc 10-core GCD baselines.
bm_status vs_fem_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal computed tomography and inverse Radon reconstruction
// cases (2D parallel-beam Radon forward projection, single-CB 2D Filtered
// Back-Projection with baremetal FFT ramp filter, single-CB iterative SIRT,
// GPU and whole-machine 3D circular cone-beam FDK, and single-CB 3D
// Chambolle-Pock isotropic TV denoising) raced head to head against Apple
// Accelerate vDSP, MPSGraph (L1/L0/exL1/exL0 + .ev), and zero-malloc 10-core
// GCD baselines.
bm_status vs_tomo_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal Bayesian inference and MCMC cases (single-CB GPU
// dense-precision MVN HMC, whole-machine Bayesian logistic regression HMC,
// whole-machine stack-free iterative NUTS, zero-materialization online-tiled
// GPU SVGD, single-CB Parallel-Tempering MALA on multi-modal GMM, and
// whole-machine Split-R_hat + Geyer-IPS FFT ESS diagnostics) raced head to
// head against Apple Accelerate (cblas_sgemm, vDSP_fft, vForce), MPSGraph
// (L1/L0/exL1/exL0 + .ev), and zero-malloc 10-core GCD baselines.
bm_status vs_mcmc_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal 3D Yee Maxwell FDTD electromagnetics, uniaxial CPML
// absorbing boundaries, Drude-Lorentz ADE dispersion, and running DFT /
// Poynting flux cases (GPU multi-step and whole-machine Z-slab 3D Yee curl
// leapfrog, GPU 6-face compact-psi CPML leapfrog, GPU 2-pole Drude-Lorentz ADE
// dispersive leapfrog, GPU multi-frequency planar running DFT accumulation,
// and whole-machine complex Poynting vector + flux reduction) raced head to
// head against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate
// (cblas_sgemm / vDSP), and zero-malloc 10-core GCD baselines.
bm_status vs_em_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size);

// Whole-machine baremetal quantum circuit statevector simulator and adjoint
// differentiation cases (arbitrary U(4) 2-qubit gate, fused GPU and
// whole-machine brickwork VQE/QAOA circuits, full QFT circuit, whole-machine
// multi-term Pauli Hamiltonian expectation, and single-CB O(2)-statevector
// adjoint-state gradient) raced head to head against Apple MPSGraph
// (L1/L0/exL1/exL0 + .ev), Accelerate (cblas_cgemm, vDSP), and zero-malloc
// 10-core GCD baselines.
bm_status vs_qsim_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal quantitative finance, PDE pricing (1D Crank-Nicolson
// + Rannacher American PDE, 2D Heston Craig-Sneyd ADI), Longstaff-Schwartz
// American Monte Carlo, and correlated Portfolio VaR/CVaR cases raced head to
// head against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate (vForce,
// cblas_sgemm, vDSP_vsort, $NEWLAPACK), and zero-malloc 10-core GCD baselines.
bm_status vs_fin_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal articulated rigid-body dynamics (RNEA, CRBA, O(N)
// ABA), single-CB multi-step PGS Coulomb contact LCP rollout, and batched
// finite-horizon Riccati iLQR trajectory optimization cases raced head to head
// against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate ($NEWLAPACK /
// cblas), and zero-malloc 10-core GCD baselines.
bm_status vs_robotics_prepare(const vs_request *request, vs_pair *pair,
                              char *message, size_t message_size);

// Whole-machine baremetal Visual-Inertial Odometry, Matrix-Free Schur-
// Complement Sparse Bundle Adjustment, and SE(3) Pose-Graph SLAM cases
// (whole-machine Forster IMU preintegration, GPU and whole-machine
// Brown-Conrady IRLS reprojection & analytic Jacobians, GPU and whole-machine
// matrix-free Schur-complement LM Bundle Adjustment, and single-CB GPU SE(3)
// Pose-Graph Optimization) raced head to head against Apple MPSGraph
// (L1/L0/exL1/exL0 + .ev), Accelerate ($NEWLAPACK dense Schur & SparseSolve),
// and zero-malloc 10-core GCD baselines.
bm_status vs_slam_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal multi-level 1D/2D/3D lifting-scheme DWT/IDWT
// (CDF 9/7 and CDF 5/3), single-CB 2D wavelet denoising (MAD + VisuShrink),
// and single-CB FISTA compressive-sensing MRI reconstruction cases raced head
// to head against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate vDSP
// (vDSP_fft_zipt / vDSP_vsma / vDSP_vsort), and zero-malloc 10-core GCD.
bm_status vs_wavelet_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size);

// Whole-machine baremetal stiff and non-stiff batched ODE (DOPRI5/Tsit5,
// Rosenbrock4, SDIRK34), O(1)-memory continuous-depth Neural-ODE adjoint, and
// antithetic coupled Milstein SDE cases raced head to head against Apple
// MPSGraph (L1/L0/exL1/exL0 + .ev, including autodiff), Accelerate
// ($NEWLAPACK, cblas_sgemm, vForce), and zero-malloc 10-core GCD baselines.
bm_status vs_ode_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal phased-array radar/sonar beamforming, matched-filter
// pulse compression, Range-Doppler cube, 2D CFAR + 3x3 NMS, and MVDR/MUSIC DoA
// cases raced head to head against Apple MPSGraph (L1/L0/exL1/exL0 + .ev),
// Accelerate (vDSP_fft_zipt, cblas_cgemm, cblas_ctrsm, $NEWLAPACK cpotrf_ /
// cheevd_ / cheev_, vForce), and zero-malloc 10-core GCD baselines.
bm_status vs_rf_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size);

// Whole-machine baremetal Gaussian Processes, RBF/Matern kernel matrices,
// Flash-GP matrix-free kernel-vector products, exact Cholesky LML + analytic
// hyperparameter gradients, Titsias VFE/FITC inducing-point SGPR, single-CB
// pivoted-Cholesky PCG, and Bayesian Optimization acquisition functions (LogEI
// and batched qEI) raced head to head against Apple MPSGraph (L1/L0/exL1/exL0
// + .ev), MPSMatrixDecompositionCholesky, Accelerate ($NEWLAPACK, cblas_sgemm,
// vForce), and zero-malloc 10-core GCD baselines.
bm_status vs_gp_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size);

// Whole-machine baremetal discrete differential geometry and 3D triangle
// surface mesh processing cases (cotangent Laplacian & mixed Voronoi curvature,
// 3-channel Laplacian SpMV, single-CB Taubin fairing, single-CB implicit MCF
// PCG, single-CB 3-stage Crane Geodesics-in-Heat, and single-CB Sorkine-Alexa
// Local-Global ARAP deformation) raced head to head against Apple MPSGraph
// (L1/L0/exL1/exL0 + .ev), Accelerate (SparseMultiply, SparseSolve, $NEWLAPACK
// sgesvd_), and zero-malloc 10-core GCD baselines.
bm_status vs_mesh_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal sparse-dense graph neural network cases (GCN SpMM
// and multi-head SDDMM split across GPU and CPU, and GPU GraphSAGE, GATv2
// forward and analytical backward, and segmented edge softmax) raced head to
// head against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate (Sparse
// BLAS, SparseMultiply, cblas_sgemm, vForce, vDSP), and zero-malloc 10-core
// GCD baselines on Barabasi-Albert power-law graphs.
bm_status vs_gnn_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal computer vision geometry, pyramidal Lucas-Kanade
// sparse tracking, single-CB dense TV-L1 optical flow, single-CB and batched
// Census + 8-path SGM stereo matching, and batched Homography / Fundamental
// Matrix RANSAC + exact LM refinement cases raced head to head against Apple
// MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate (vImage, vDSP, $NEWLAPACK),
// and zero-malloc 10-core GCD baselines.
bm_status vs_vision_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Whole-machine baremetal wireless baseband and 5G NR channel coding cases
// (OFDM RX with CP-strip, FFT, pilot LS/Wiener LMMSE channel estimation and
// 1-tap MMSE equalization; Gray QAM exact Log-MAP LLR demapping; batched
// complex MIMO Hermitian Cholesky MMSE + unbiased SINR detection on GPU and
// HETERO; 5G NR QC-LDPC Normalized Min-Sum BP with early syndrome exit; and
// 5G NR CRC-aided Polar Successive-Cancellation List decoding) raced head to
// head against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate (vDSP,
// vForce, $NEWLAPACK), and zero-malloc 10-core GCD baselines.
bm_status vs_comm_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal pseudospectral PDE and Chebyshev/Fourier fluid/wave
// solver cases (whole-machine batched 1D Chebyshev-Gauss-Lobatto DCT-I
// differentiation, whole-machine batched 2D periodic spectral Helmholtz/Poisson,
// single-CB 2D incompressible Navier-Stokes IFRK4 + 2/3 dealiasing, single-CB
// 2D Strang split-step NLS/Gross-Pitaevskii, whole-machine batched 1D
// Kuramoto-Sivashinsky ETDRK4, and single-CB 2D Chebyshev-Fourier mixed-BC
// Helmholtz/Poisson) raced head to head against Apple MPSGraph (L1/L0/exL1/exL0
// + .ev) and zero-malloc 10-core Accelerate vDSP/vForce/GCD baselines.
bm_status vs_spectral_prepare(const vs_request *request, vs_pair *pair,
                              char *message, size_t message_size);

// Whole-machine baremetal Smoothed Particle Hydrodynamics (WCSPH & DFSPH)
// free-surface fluid cases (3D uniform-grid Morton spatial hash + radix sort +
// SoA reorder; whole-machine Wendland-C2 density & Tait pressure; whole-machine
// symmetric pressure + Morris viscosity + Akinci surface-tension forces;
// single-CB multi-substep WCSPH dam-break; single-CB indirect-dispatch DFSPH
// incompressible solver; and whole-machine K-channel Shepard neighbor queries)
// raced head to head against Apple MPSGraph (L1/L0/exL1/exL0 + .ev),
// Accelerate (vDSP, vForce), and zero-malloc 10-core GCD baselines.
bm_status vs_sph_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal MLS-MPM cases (the snow constitutive update, G2P,
// and grid update split across GPU and CPU, and GPU P2G and multi-substep
// elastic and Drucker-Prager sand steps) raced head to head against Apple
// MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate ($NEWLAPACK sgesvd_), and
// zero-malloc 10-core GCD baselines.
bm_status vs_mpm_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal satellite astrodynamics cases (HETERO universal-
// variable Kepler, HETERO and GPU J2/J3/J4 Yoshida propagation, HETERO Izzo
// Lambert, GPU conjunction screening, and GPU batch Levenberg-Marquardt orbit
// determination) raced head to head against Apple MPSGraph (L1/L0/exL1/exL0 +
// .ev) where the computation has a graph form and zero-malloc 10-core GCD
// baselines in double and, where the algorithm has one, float32.
bm_status vs_astro_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Whole-machine baremetal quantum chemistry cases (contracted GTO 1-electron
// S/T/V integrals, batched 4-center Cartesian Gaussian ERI quartets, direct
// Schwarz-screened J/K Fock build on GPU and HETERO, single-CB RHF-SCF + Pulay
// DIIS convergence, and molecular Becke-grid PBE GGA DFT XC assembly) raced
// head to head against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate
// ($NEWLAPACK ssyevd_, cblas_sgemm, vForce, vDSP), MPSMatrixMultiplication,
// and zero-malloc 10-core GCD baselines.
bm_status vs_chem_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal computational seismology cases (single-CB 8th-order
// 3D acoustic FDTD with CFS-CPML, single-CB 4th-order 3D Virieux staggered-
// grid elastic velocity-stress FDTD, single-CB boundary-reconstructed Reverse-
// Time Migration, single-CB 3D upwind Godunov Eikonal, whole-machine 3D
// Kirchhoff Pre-Stack Depth Migration, and whole-machine multi-shot 3D
// acoustic wave propagation) raced head to head against Apple MPSGraph
// (L1/L0/exL1/exL0 + .ev), Accelerate (vDSP / vForce), and zero-malloc
// 10-core GCD baselines.
bm_status vs_geo_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal particle-in-cell plasma cases (the TSC Yee field
// gather, CIC gather + relativistic Boris push, and Takizuka-Abe collisions
// split across GPU and CPU, and GPU CIC Esirkepov current deposition and
// multi-substep electromagnetic and electrostatic FFT-Poisson steps) raced
// head to head against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate
// (vDSP FFT, vForce), and zero-malloc 10-core GCD baselines.
bm_status vs_plasma_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Whole-machine baremetal sparse linear, convex quadratic, and second-order
// cone optimization cases (whole-machine batched product-cone projection,
// single-CB Ruiz + Pock-Chambolle CSR equilibration, single-CB restarted
// adaptive PDLP, single-CB matrix-free ADMM-QP with Jacobi-PCG, single-CB
// sparse SOCP, and whole-machine batched multi-scenario PDLP) raced head to
// head against Apple MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate
// (SparseMultiply, vDSP, vForce), and zero-malloc 10-core GCD baselines.
bm_status vs_lp_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size);

// Radiation and neutron transport cases (the ray optical depth with
// Woodcock and ratio tracking and the Monte Carlo photon transport with
// Henyey-Greenstein scattering and next-event estimation split across GPU and
// CPU, the GPU 4-group k-eigenvalue power iteration, the GPU and
// whole-machine S_N source iteration sweeps, and the GPU flux-limited
// diffusion steps) raced head to head against Apple MPSGraph
// (L1/L0/exL1/exL0 + .ev), Accelerate (vForce, vDSP, sparse conjugate
// gradients), and zero-malloc 10-core GCD baselines.
bm_status vs_transport_prepare(const vs_request *request, vs_pair *pair,
                               char *message, size_t message_size);

// Whole-machine baremetal compressible Euler and ideal MHD cases (HETERO
// HLLC and HLLD Riemann batches, HETERO WENO5-Z reconstruction, single-CB GPU
// SSPRK3 WENO5-Z Euler and HLLD constrained-transport MHD steps, and a
// HETERO batched Euler ensemble) raced head to head against Apple MPSGraph
// (L1/L0/exL1/exL0 + .ev), Accelerate vDSP/vForce, and zero-malloc 10-core
// GCD baselines.
bm_status vs_mhd_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal Synthetic Aperture Radar (SAR) imaging, migration,
// autofocus, and interferometry cases (whole-machine matched-filter LFM range
// compression, whole-machine and pure-GPU arbitrary-trajectory 3D time-domain
// backprojection, single-CB Omega-K Stolt migration, single-CB iterative
// Wahl-Eichel PGA autofocus, and whole-machine InSAR coherence + Goldstein +
// 2D DCT WLS-PCG phase unwrapping) raced head to head against Apple MPSGraph
// (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP FFT, vForce), and zero-malloc
// 10-core GCD baselines.
bm_status vs_sar_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal computational diffractive optics, phase retrieval,
// ptychography, sequential aspheric ray-tracing, and Zernike wavefront cases
// (HETERO and pure-GPU band-limited Angular-Spectrum diffraction, single-CB
// GPU Gerchberg-Saxton holographic phase retrieval, single-CB GPU ePIE
// ptychography, HETERO sequential even-asphere optical ray-tracing & OPD, and
// HETERO Noll Zernike wavefront synthesis + Fraunhofer PSF & MTF) raced head
// to head against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate
// (vDSP_fft2d, cblas_sgemm, vForce), and zero-malloc 10-core GCD baselines.
bm_status vs_optics_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Whole-machine baremetal high-order nodal DG-SEM cases (HETERO and GPU
// sum-factorized volume terms, a HETERO modal filter with a smoothness sensor,
// and single-CB GPU SIPG Poisson Jacobi-PCG, LSERK4 acoustic and SSP-RK3
// split-form Euler steps) raced head to head against Apple MPSGraph
// (L1/L0/exL1/exL0 + .ev), Accelerate cblas_sgemm/vDSP/vForce, and zero-malloc
// 10-core GCD baselines.
bm_status vs_dg_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size);

// Whole-machine 3D boundary element cases on torus meshes (N = 2 n_u n_v):
// whole-machine Helmholtz S/D assembly, Burton-Miller matrix-free operator,
// single-CB treecode for Laplace and Helmholtz, single-CB GMRES scattering
// solve, and whole-machine exterior field evaluation, raced against Apple
// MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate (cblas_cgemv/sgemv on the
// pre-assembled operator, $NEWLAPACK cgesv, vForce), and zero-malloc 10-core
// GCD baselines.
bm_status vs_bem_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal atmospheric and ocean geophysical fluid dynamics
// cases (HETERO forward and inverse normalized associated-Legendre spherical-
// harmonic transforms, single-CB rotating-sphere pseudospectral shallow-water
// RK4 integration, HETERO 3D semi-Lagrangian tricubic advection with Bermejo-
// Staniforth quasi-monotone clipping, single-CB 3D hydrostatic baroclinic
// primitive-equation C-grid + vertical Thomas tridiagonal stepper, and HETERO
// Local Ensemble Transform Kalman Filter data assimilation) raced head to head
// against Apple MPSGraph (L1/L0/exL1/exL0 + .ev), Accelerate (vDSP_fft_zipt,
// cblas_sgemm, $NEWLAPACK ssyevd_/ssyev_), and zero-malloc 10-core GCD.
bm_status vs_gfd_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine analog SPICE circuit simulation cases (whole-machine batched
// nonlinear MOSFET/diode/BJT device evaluation, whole-machine & pure-GPU
// batched nonlinear Newton-Raphson DC MNA solver, single-CB L-stable TR-BDF2
// transient integrator, whole-machine batched complex small-signal AC sweep,
// and single-CB indirect-dispatch 2D on-chip PDN IR-drop PCG solver) raced
// against Apple MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate ($NEWLAPACK
// sgesv_/cgesv_, SparseSolve CG, vDSP/vForce), and zero-malloc 10-core GCD
// baselines.
bm_status vs_circuit_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size);

// Whole-machine baremetal statistical mechanics and lattice gauge theory
// cases (HETERO 3D Ising checkerboard Metropolis and 3D classical Heisenberg
// overrelaxation + heatbath replica batches, single-device 4D SU(2) Kennedy-
// Pendleton and SU(3) Cabibbo-Marinari heatbath + overrelaxation sweeps, a
// HETERO SU(2) replica batch, and GPU SU(3) stout smearing with Wilson loop,
// plaquette and Polyakov loop measurement) raced against Apple MPSGraph
// (exL1/exL0 + .ev), Accelerate vForce, and zero-malloc 10-core GCD with libm.
bm_status vs_lattice_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size);

// Whole-machine baremetal Voronoi cases (HETERO and GPU Voronoi cells, HETERO
// power cells, single-CB GPU Lloyd steps and semi-discrete transport solves,
// and a HETERO exact 3D distance transform) raced against zero-malloc 10-core
// GCD baselines, with Accelerate SparseMultiply and vDSP in the transport
// solve.
bm_status vs_voronoi_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size);

// Whole-machine baremetal tensor network cases (whole-machine batched MPS/MPO
// expectation, canonicalization & TT-SVD, MPO-MPS zip-up, real-time complex
// 2nd-order Suzuki-Trotter TEBD, and Metal GPU two-site DMRG H_eff matvec &
// Lanczos variational sweep) raced head to head against Apple MPSGraph
// (exL1/exL0/L1/L0 + .ev) and 10-core zero-malloc Accelerate (cblas_sgemm,
// cblas_cgemm, $NEWLAPACK sgeqrf_/sorgqr_/sgesdd_/sgesvd_/cgesdd_/cgesvd_/
// sstevd_).
bm_status vs_tns_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal arbitrary-precision BigInt cases (Metal GPU 3-prime
// CRT NTT multiplication, single-CB Newton-Raphson Euclidean division, and
// HETERO 512/2048-bit batched Montgomery ModExp, 128..1024-bit binary-matrix
// batch GCD, and 64..1024-bit compacted Miller-Rabin primality) raced against
// Apple Accelerate vDSP_fft_zripD balanced-digit FP64 FFT and zero-malloc
// 10-core GCD baselines.
bm_status vs_bigint_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Whole-machine Galois-field coding cases (HETERO Cauchy Reed-Solomon encode
// and erasure rebuild over GF(2^8), additive-FFT Reed-Solomon encode and
// rebuild over GF(2^16), batched RS(n, k) errors-only decoding, and batched
// GF(2^8) linear solves) raced against Apple MPSGraph GF(2) bit-matrix
// products (exL1/exL0/L1/L0 + .ev) where the arithmetic is expressible, and
// zero-malloc 10-core GCD with NEON split-nibble tables or scalar log tables.
bm_status vs_coding_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Whole-machine baremetal direct sparse solver cases (HETERO supernodal
// multifrontal Cholesky factor and multi-RHS solve, pivoted LDL^T on a
// shifted Helmholtz operator, threshold partial-pivoting LU on
// convection-diffusion, a single-CB GPU batched Cholesky factor and solve,
// and a single-CB GPU level-set triangular solve) raced against Apple
// Accelerate SparseSolvers (SparseFactor/SparseRefactor with Cholesky,
// LDLT/LDLTTPP/LDLTSBK/LDLTUnpivoted, LU/LUTPP/LUSPP/LUUnpivoted and QR,
// every ordering including ours, and SparseSolve), 10-core GCD splits of
// them, $NEWLAPACK spotrf_/spotrs_ and MPSGraph (exL1/exL0/L1/L0 + .ev)
// dense baselines where they fit.
bm_status vs_dss_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal RNS-CKKS/BFV/BGV homomorphic encryption cases
// (HETERO batched 64-bit Harvey negacyclic RNS-NTT, GPU single-CB exact
// 128-bit FastBConv, HETERO fused RLWE mul_relin + rescale, HETERO Galois
// automorphism + key-switching rotation, GPU single-CB Paterson-Stockmeyer
// Chebyshev EvalPoly, and HETERO hoisted Halevi-Shoup BSGS encrypted matvec)
// raced against zero-malloc 10-core GCD baselines (with Accelerate
// vDSP_fft_zopD CKKS canonical embedding for plaintext diagonal encoding).
bm_status vs_hom_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine physically-based Monte Carlo rendering cases (single-CB Metal
// LBVH2 builder, HETERO primary G-buffer ray-caster, GGX-VNDF + Walker-alias
// NEE power-heuristic MIS direct lighting, ReSTIR DI spatiotemporal resampling,
// multi-bounce Monte Carlo path tracer, and 5-level a-trous SVGF denoiser)
// raced against Apple MPSGraph 5-level a-trous SVGF (exL1/exL0/L1/L0 + .ev)
// and zero-malloc 10-core GCD NEON baselines.
bm_status vs_pbr_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal combinatorial optimization cases (HETERO Simulated
// Bifurcation QUBO, Parallel Tempering Ising MCMC, batched 2-Opt TSP, exact
// primal-dual Jonker-Volgenant LAP, batched multi-restart ProbSAT 3-SAT, and
// GPU parallel Push-Relabel Max-Flow / Min-Cut) raced against Apple MPSGraph
// (exL1/exL0 + .ev), Accelerate cblas_sgemm, and zero-malloc 10-core GCD
// baselines.
bm_status vs_comb_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal Discrete Element Method (DEM) granular physics cases
// (GPU deterministic 3D spatial-hash broad-phase, HETERO Hertz-Mindlin-Tsuji +
// Coulomb tangential history + rolling-resistance contact forces & torques,
// single-CB GPU multi-substep Velocity-Verlet + drum/silo walls, HETERO batched
// granular ensembles, HETERO multi-sphere rigid clump quaternion dynamics, and
// HETERO Love-Weber Cauchy stress, fabric tensor, coordination & granular
// temperature diagnostics) raced against Apple MPSGraph (exL1/exL0/L1/L0 + .ev),
// 10-core Accelerate vDSP, and zero-malloc 10-core GCD baselines.
bm_status vs_dem_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal computer algebra and fast polynomial engine cases
// (HETERO batched 64-bit Harvey/Montgomery NTT multiplication, single-CB GPU
// Newton reciprocal Euclidean divrem, HETERO subproduct-tree multipoint
// evaluation, single-CB GPU O(N log^2 N) fast Lagrange interpolation, HETERO
// batched extended polynomial GCD + Bezout cofactors, and HETERO parallel
// Aberth-Ehrlich complex root-finding) raced against Apple Accelerate
// $NEWLAPACK sgeev_/cgeev_ companion eigenvalues and zero-malloc 10-core GCD
// baselines.
bm_status vs_poly_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal NURBS/B-spline CAD geometry and CSG solid modeling
// cases (HETERO rational curve evaluation, HETERO tensor-product rational
// surface evaluation, single-CB GPU adaptive chordal-error surface
// tessellation, HETERO damped Newton closest-point projection, HETERO direct
// analytical Ray-NURBS intersection, and single-CB GPU CSG SDF + watertight
// Marching Cubes) raced against Apple MPSGraph (exL1/exL0/L1/L0 + .ev),
// Accelerate vForce, and zero-malloc 10-core GCD baselines.
bm_status vs_cad_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal biomolecular electrostatics, solvation, docking, and
// trajectory analysis cases (HETERO Shrake-Rupley SASA, HETERO 2-pass OBC-II
// GBSA radii + polar energy + exact analytical Born-radius chain-rule forces,
// single-CB GPU 3D Nonlinear Poisson-Boltzmann Red-Black Full-Multigrid V-cycle
// solver, single-CB GPU 3D FFT rigid-body protein docking + Top-K extraction,
// HETERO Horn quaternion Kabsch proper SO(3) superposition & RMSD, and HETERO
// batched trajectory contact map + Q(b) + RDF) raced against Apple MPSGraph
// (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP 3D FFT, vForce, $NEWLAPACK sgesvd_,
// cblas_sgemm), and zero-malloc 10-core GCD baselines.
bm_status vs_mol_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal Non-Uniform FFT (Type 1/2/3 in 1D/2D/3D), batched
// prime-length Chirp-Z / Bluestein zoom FFT, and Pipe-Menon + Toeplitz-embedded
// CG-NUFFT 2D inverse reconstruction cases raced against Apple MPSGraph
// (exL1/exL0 + shared-event spin-wait) and zero-malloc 10-core GCD + Accelerate
// vDSP FFT baselines.
bm_status vs_nufft_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Whole-machine baremetal VLSI physical design and EDA engine cases (HETERO
// HPWL + WA/LSE netlist gradient, single-CB GPU 2D DCT Neumann Poisson density
// & eField, single-CB GPU multi-step Nesterov ePlace global placement, HETERO
// quadratic-displacement Abacus row legalization, HETERO multi-corner
// levelized DAG STA, and single-CB GPU congestion-aware L/Z/C-detour global
// routing) raced against Apple MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate
// (vDSP FFT, vForce), and zero-malloc 10-core GCD baselines.
bm_status vs_eda_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal Topological Data Analysis and persistent homology
// cases (HETERO batched H0 Vietoris-Rips persistence, single-CB GPU
// Vietoris-Rips clique filtration & boundary assembly, single-CB GPU Ripser-
// style apparent-pair + clearing F2 persistent homology reduction, single-CB
// GPU 3D Robins-Wood-Sheppard cubical discrete Morse persistence, HETERO
// batched Persistence Images + Persistence Landscapes, and HETERO batched
// exact Bottleneck & 2-Wasserstein diagram distance matrices) raced against
// Apple MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate (vForce + cblas_sgemm),
// and zero-malloc 10-core GCD baselines.
bm_status vs_tda_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal computational phylogenetics and evolutionary
// inference cases (HETERO 4-state DNA GTR+Gamma4 and 20-state AA REV20+Gamma4
// Felsenstein pruning, HETERO parallel NNI topology scoring + branch-length
// Newton-Raphson, HETERO bit-packed K2P/JC69 all-pairs evolutionary distance
// matrix, single-CB GPU exact Saitou-Nei Neighbor-Joining, and HETERO batched
// diploid Wright-Fisher selection-mutation simulation) raced against Apple
// MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate (cblas_sgemm, vForce), and
// zero-malloc 10-core GCD baselines.
bm_status vs_phylo_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Whole-machine baremetal geospatial terrain and DEM hydrology cases (HETERO
// exact WGS84 geodesic inverse distance matrix, HETERO Horn + Zevenbergen-
// Thorne morphometry and hillshade, single-CB GPU Planchon-Darboux depression
// filling, single-CB GPU D8 flow direction and topological upstream
// accumulation, HETERO Hi-Z Earth-curvature 3D viewshed, and HETERO balanced
// 2D BVH exact winding-number Point-in-Polygon spatial join) raced against
// Apple MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP/vForce), exact
// Barnes Priority-Flood, and zero-malloc 10-core GCD baselines.
bm_status vs_terrain_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size);

// Whole-machine baremetal bulk electric power systems and transmission grid
// simulation engine cases (HETERO CSR Y_bus assembly & Kirchhoff power
// mismatch, HETERO batched Stott-Alsac FDLF / polar NR AC power flow, HETERO
// Woodbury N-1 LODF/PTDF contingency screening, HETERO batched DC-OPF economic
// dispatch & LMPs, HETERO single-CB multi-machine RK4 electromechanical swing
// stability, and HETERO all-bus symmetrical-component 3-phase & SLG short-
// circuit screening) raced against Apple MPSGraph (exL1/exL0/L1/L0 + .ev),
// Accelerate ($NEWLAPACK / cblas_sgemm / cblas_cgemm / vForce), and zero-
// malloc 10-core GCD baselines.
bm_status vs_power_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Whole-machine baremetal time-series analytics and forecasting cases (GPU
// exact Z-normalized STOMP Matrix Profile, HETERO batched exact PELT
// changepoints, HETERO batched generalized Lomb-Scargle periodogram, HETERO
// batched exact rank-r DMD + Koopman forecast, HETERO batched Holt-Winters
// (A,Ad,A) state-space ETS grid search + forecasting, and HETERO batched ACF +
// Durbin-Levinson PACF + robust Loess STL) raced against Apple MPSGraph
// (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP FFT, vForce, cblas_sgemm,
// $NEWLAPACK sgesdd_/sgeev_), and zero-malloc 10-core GCD baselines.
bm_status vs_ts_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size);

// Whole-machine baremetal control theory cases (HETERO batched DARE Riccati
// Structure-Preserving Doubling, HETERO batched Lyapunov doubling, HETERO
// constrained stage-wise Riccati-ADMM MPC, HETERO batched Balanced Truncation
// MOR + Hankel singular values, HETERO multi-step Zonotope reachability with
// Girard order reduction & safety verification, and HETERO bit-identical
// batched MPPI stochastic optimal control) raced against Apple MPSGraph
// (exL1/exL0/L1/L0 + .ev), Accelerate (cblas_sgemm, $NEWLAPACK sgesdd_,
// vForce), and zero-malloc 10-core GCD baselines.
bm_status vs_ctrl_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal computational neuroscience engine cases (single-CB
// GPU Hodgkin-Huxley + sparse CSR SNN, HETERO branched-tree Hines dendritic
// cables, HETERO pair-based STDP + Tsodyks-Markram plasticity, HETERO
// multi-channel probe spike template matching, HETERO sLORETA EEG/MEG inverse
// source localization, and HETERO whole-brain Kuramoto connectome RK4) raced
// against Apple MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate ($NEWLAPACK /
// cblas_sgemm / vForce / vDSP), and zero-malloc 10-core GCD baselines.
bm_status vs_neuro_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Whole-machine baremetal computational thermodynamics, cubic EOS VLE flash,
// NASA-7 chemical kinetics, stiff 0D autoignition reactor, Chapman-Enskog gas
// transport, NASA CEA Gibbs chemical equilibrium, and gray diffuse enclosure
// radiosity cases raced head to head against Apple MPSGraph (exL1/exL0/L1/L0
// + .ev), Accelerate ($NEWLAPACK / cblas / vForce), and zero-malloc 10-core
// GCD baselines.
bm_status vs_thermo_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Whole-machine baremetal high-dimensional statistics cases (HETERO IRLS
// Logistic/Poisson GLM, HETERO strong-rule Coordinate-Descent Elastic-Net
// path, HETERO Cox Proportional-Hazards Efron/Breslow survival, HETERO
// Ordinary/Universal Spatial Kriging BLUP & variance, HETERO batched spectral
// LMM exact REML/ML & BLUP, and HETERO bit-identical Philox4x32-10 Wild
// Bootstrap & Westfall-Young max-T) raced against Apple MPSGraph
// (exL1/exL0/L1/L0 + .ev), Accelerate (cblas_sgemm, $NEWLAPACK, vForce), and
// zero-malloc 10-core GCD baselines.
bm_status vs_stat_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal computational materials science and microstructure
// physics engine cases (single-CB GPU semi-implicit spectral Cahn-Hilliard,
// single-CB GPU temporal-blocked multi-order-parameter Allen-Cahn, single-CB
// GPU FFT Lippmann-Schwinger elastic homogenization, HETERO batched FCC
// Taylor-Voce crystal plasticity, HETERO periodic 3D many-body EAM forces and
// virial, and HETERO Debye scattering powder XRD) raced against Apple
// MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP / vForce / cblas_sgemm),
// and zero-malloc 10-core GCD baselines.
bm_status vs_mat_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal GNSS satellite navigation cases (HETERO 2D Doppler-
// delay FFT PCPS acquisition, multi-channel EPL tracking, broadcast ephemeris
// & Klobuchar/Saastamoinen atmosphere, weighted IRLS ECEF positioning & DOP,
// exact LAMBDA integer ambiguity resolution, and double-difference RTK/RAIM)
// raced head to head against Apple MPSGraph (exL1/exL0/L1/L0 + .ev),
// Accelerate (vDSP FFT / vForce / $NEWLAPACK), and zero-malloc 10-core GCD.
bm_status vs_gnss_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal probabilistic graphical models cases (HETERO batched
// exact tree sum-product + max-product, HETERO single-CB damped log-domain LBP
// on 2D grids, HETERO single-CB parallel TRW-S/MPLP dual-decomposition MAP,
// HETERO batched Graphical Lasso BCD, HETERO batched LDA variational E-step
// CAVI, and HETERO batched pairwise MI + Chow-Liu MST) raced against Apple
// MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate ($NEWLAPACK/BLAS, vForce), and
// zero-malloc 10-core GCD baselines.
bm_status vs_pgm_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal subsurface reservoir simulation and poromechanics
// engine cases (single-CB GPU 3D heterogeneous TPFA Darcy elliptic pressure +
// face flux solve, single-CB GPU two-phase oil-water IMPES + Buckley-Leverett
// simulator, single-CB GPU coupled 2D Biot poroelastic consolidation, HETERO
// batched Warren-Root dual-porosity transient solver, single-CB GPU 3D TVD
// reactive advection-dispersion-sorption plume transport, and HETERO batched
// Peaceman wellbore + ES-MDA history matching) raced against Apple MPSGraph
// (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP / vForce / cblas_sgemm /
// $NEWLAPACK), and zero-malloc 10-core GCD baselines.
bm_status vs_porous_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Whole-machine baremetal semiconductor TCAD, quantum transport & computational
// lithography cases (single-CB 2D Scharfetter-Gummel nonlinear drift-diffusion,
// HETERO batched self-consistent 1D Schrodinger-Poisson, HETERO batched NEGF
// Recursive Green's Function, single-CB 2D/3D nonlinear Fickian dopant
// diffusion, HETERO bit-identical Philox4x32-10 Ensemble Monte Carlo, and
// single-CB Hopkins SOCS EUV/DUV aerial image & adjoint OPC) raced head to head
// against Apple MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate ($NEWLAPACK /
// vDSP / vForce), and zero-malloc 10-core GCD.
bm_status vs_semi_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal computational acoustics cases (single-CB 2D nonlinear
// k-space Westervelt ultrasound solver, HETERO medical ultrasound DAS +
// Coherence-Factor B-mode beamformer, HETERO 3D ISM + Philox late-tail room
// RIR & Schroeder decay, HETERO HOA Order-7 spherical-harmonic encoding +
// Wigner-D SO(3) rotation + decoding, single-CB underwater wide-angle
// Thomson-Chapman Split-Step Fourier Parabolic-Equation solver, and HETERO
// stratified-medium RK4 Hamiltonian acoustic ray tracing) raced against Apple
// MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP / vForce / cblas_sgemm),
// and zero-malloc 10-core GCD baselines.
bm_status vs_acoustics_prepare(const vs_request *request, vs_pair *pair,
                               char *message, size_t message_size);

// Whole-machine baremetal nuclear reactor core physics and neutronics cases
// (single-CB 3D multi-group diffusion k_eff eigenvalue solve, HETERO batched
// CRAM-16 Bateman nuclide depletion, HETERO batched stiff 6-group delayed-
// precursor + Doppler kinetics, single-CB 3D two-group Nodal Expansion Method
// core solve, HETERO batched axial thermal-hydraulic subchannel + 5-ring fuel
// conduction + DNBR, and single-CB 3D multi-group adjoint importance + batched
// perturbation reactivity worth) raced head to head against Apple MPSGraph
// (ex1/ex0/l1/l0 + .ev), Accelerate ($NEWLAPACK / vDSP / vForce), and
// zero-malloc 10-core GCD.
bm_status vs_nuclear_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size);

// Whole-machine baremetal computational aerodynamics and aeroelasticity engine
// cases (HETERO 3D horseshoe Vortex-Lattice AIC assembly + batched multi-
// condition solve, HETERO batched 2D linear-strength airfoil vortex-panel
// compressible sweep, HETERO batched Thwaites + Michel + Head integral
// boundary-layer march, HETERO batched nonlinear Prandtl lifting-line Newton
// solver, HETERO batched rotor/turbine Ning BEMT sweep, and HETERO batched
// Theodorsen p-k aeroelastic flutter eigensolver) raced against Apple
// MPSGraph + MPSMatrixLU (exL1/exL0/L1/L0 + .ev), Accelerate ($NEWLAPACK /
// cblas / vForce), and zero-malloc 10-core GCD baselines.
bm_status vs_aero_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal numerical relativity and gravitational-wave
// astrophysics cases (HETERO Kerr black-hole null geodesic ray-tracing &
// Novikov-Thorne disk imaging, single-CB 3D 3+1 BSSNOK vacuum evolution +
// constraints, HETERO batched 3.5PN TaylorT4 binary inspiral waveform bank,
// single-CB batched LIGO FFT matched-filter SNR + Allen chi^2 veto, HETERO
// batched TOV neutron-star structure + tidal Love k_2 / Lambda EOS sweep, and
// single-CB 2D Valencia GRHD HLLE + bracketed Newton C2P) raced against Apple
// MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP / vForce), and
// zero-malloc 10-core GCD baselines.
bm_status vs_gr_prepare(const vs_request *request, vs_pair *pair,
                        char *message, size_t message_size);

// Whole-machine baremetal electrochemical energy storage and lithium-ion
// battery physics engine cases (HETERO batched SPMe, single-CB GPU DFN P2D,
// HETERO batched complex EIS P2D/Randles/Warburg spectra, HETERO batched SEI +
// lithium-plating aging, single-CB GPU 3D anisotropic conduction + 4-stage
// Arrhenius thermal runaway, and HETERO batched 2-RC Thevenin ECM + Joseph-form
// EKF BMS SoC/SoH estimator) raced against Apple MPSGraph (exL1/exL0/L1/L0 +
// .ev), Accelerate (vDSP / vForce), and zero-malloc 10-core GCD baselines.
bm_status vs_battery_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size);

// Whole-machine baremetal computational macroeconomics, dynamic programming,
// heterogeneous-agent general equilibrium, rational-expectations DSGE, and
// mean-field games cases (HETERO batched stochastic VFI + Howard, HETERO
// batched Carroll EGM, HETERO batched Aiyagari GE + Young lottery histogram,
// HETERO batched DSGE Klein QZ + IRF + discrete Lyapunov, single-CB GPU
// continuous-time Achdou-Moll MFG HJB + adjoint KFE, and HETERO batched
// Arrow-Debreu CES/CD Walrasian equilibrium) raced head to head against Apple
// MPSGraph (ex1/ex0/l1/l0 + .ev), Accelerate ($NEWLAPACK sgges_/sgesv_,
// vForce, vDSP), and zero-malloc 10-core GCD.
bm_status vs_econ_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal computational biomechanics, cardiac
// electrophysiology, hemodynamics, soft-tissue HGO hyperelasticity, PBPK/PD,
// musculoskeletal dynamics, and 3D Pennes bio-heat cases raced against Apple
// MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate (vForce / $NEWLAPACK), and
// zero-malloc 10-core GCD baselines.
bm_status vs_biomed_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Whole-machine baremetal computational geodynamics, tectonics, and planetary
// mantle physics cases (single-CB GPU variable-viscosity mantle Stokes
// convection, HETERO Okada rectangular fault elastic dislocation + stress +
// Coulomb CFS, single-CB GPU heterogeneous-rigidity 2D lithospheric flexure,
// single-CB GPU 2D subduction-zone corner-flow thermal advection-diffusion,
// HETERO batched Maxwell/Burgers viscoelastic relaxation + rate-and-state
// fault friction, and single-CB GPU spectral Glacial Isostatic Adjustment +
// viscoelastic sea-level equation) raced head to head against Apple MPSGraph
// (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP / vForce), and zero-malloc
// 10-core GCD baselines.
bm_status vs_geodyn_prepare(const vs_request *request, vs_pair *pair,
                            char *message, size_t message_size);

// Whole-machine baremetal computational structural mechanics engine cases
// (HETERO batched 3D Timoshenko space-frames, single-CB GPU Mindlin-Reissner
// MITC4 plate bending PCG, HETERO batched nonlinear seismic HHT-alpha +
// Bouc-Wen hysteresis, HETERO batched structural linear/geometric buckling
// eigenanalysis, single-CB GPU 2D SIMP minimum-compliance topology
// optimization, and HETERO batched Nigam-Jennings seismic response spectra +
// Der Kiureghian CQC/SRSS) raced head to head against Apple MPSGraph
// (ex1/ex0/l1/l0 + .ev), Accelerate ($NEWLAPACK sposv_/ssygv_, vForce, vDSP),
// and zero-malloc 10-core GCD.
bm_status vs_mech_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal computational micromagnetics and spintronics cases
// (single-CB GPU 3D LLG+STT RK4, single-CB GPU 2D/3D FFT Newell-Williams-Dunlop
// demagnetization, single-CB GPU 2D chiral DMI skyrmion + SOT + Berg-Luscher Q,
// HETERO batched Stoner-Wohlfarth hysteresis, HETERO batched CI-GNEB barriers,
// and HETERO batched stochastic thermal Brown-LLG) raced against Apple
// MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP / vForce), and
// zero-malloc 10-core GCD baselines.
bm_status vs_mag_prepare(const vs_request *request, vs_pair *pair,
                         char *message, size_t message_size);

// Whole-machine baremetal computational hydrology, 2D well-balanced
// shallow-water flood hydraulics, 1D Saint-Venant river routing, Richards
// vadose infiltration, unconfined/confined aquifer seepage, watershed
// rainfall-runoff + snowmelt + Muskingum-Cunge routing, and 2D solute
// advection-dispersion + Exner bedload sediment cases raced head to head
// against Apple MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP / vForce),
// and zero-malloc 10-core GCD baselines.
bm_status vs_hydro_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);
// Whole-machine baremetal integrated photonics and fiber optics cases
// (HETERO batched Redheffer multilayer optical TMM stacks, single-CB GPU 2D
// semi-vectorial FDFD waveguide eigenmodes, single-CB GPU 2D wide-angle
// Pade(1,1) Crank-Nicolson BPM, HETERO batched SSFM-GNLSE fiber optics with
// delayed Blow-Wood Raman, HETERO batched 2D photonic-crystal PWE Bloch bands,
// and HETERO batched silicon PIC Clements MZI + microring filter banks) raced
// head to head against Apple MPSGraph (ex1/ex0/l1/l0 + .ev), Accelerate
// ($NEWLAPACK cheevd_, vForce, vDSP FFT/vector), and zero-malloc 10-core GCD.
bm_status vs_photonics_prepare(const vs_request *request, vs_pair *pair,
                               char *message, size_t message_size);

// Whole-machine baremetal computational condensed matter physics cases
// (HETERO batched tight-binding Bloch bands + Hellmann-Feynman velocities,
// HETERO batched Fukui-Hatsugai Berry curvature + Chern phase sweeps,
// single-CB GPU KPM Chebyshev moments + DOS, HETERO batched Sancho-Rubio +
// RGF Landauer-Buttiker NEGF quantum transport, HETERO batched harmonic
// lattice phonon dispersion + Bose-Einstein thermodynamics, and HETERO
// batched self-consistent BdG superconductivity + BCS gap sweeps) raced head
// to head against Apple MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate
// ($NEWLAPACK cheevd_/cgesv_/ssyevd_, vDSP), and zero-malloc 10-core GCD.
bm_status vs_condmat_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size);

// Whole-machine baremetal computational combustion, detailed gas-phase
// chemical kinetics (NASA-7 / Arrhenius / Troe), stiff 0D ROS2 autoignition,
// Gordon-McBride Gibbs equilibrium, 1D laminar flames & Peters flamelets,
// reactive compressible Euler CJ/ZND detonation, and evaporating fuel spray +
// MOMIC soot cases raced head to head against Apple MPSGraph
// (exL1/exL0/L1/L0 + .ev), Accelerate (vForce / vDSP / $NEWLAPACK sgesv_),
// and zero-malloc 10-core GCD baselines.
bm_status vs_combust_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size);
// Whole-machine baremetal computational fracture mechanics, phase-field
// brittle cracks, bond/state-based peridynamics, LEFM J/M-integral SIFs,
// NASGRO/Wheeler fatigue RUL, cohesive-zone interfaces, and 2D FFT
// Boussinesq-Cerruti elastic contact cases raced head to head against Apple
// MPSGraph (ex1/ex0/l1/l0 + .ev), Accelerate (vDSP FFT/vector, vForce), and
// zero-malloc 10-core GCD.
bm_status vs_fracture_prepare(const vs_request *request, vs_pair *pair,
                              char *message, size_t message_size);

// Whole-machine baremetal computational cosmology & astrophysics cases
// (HETERO batched curved w0-waCDM FLRW distances & linear growth, HETERO
// batched Mandel-Agol quadratic limb-darkening transit + eccentric RV,
// single-CB GPU 3D Particle-Mesh CIC + R2C/C2R FFT Poisson + KDK leapfrog,
// HETERO batched POINT/SIE/NFW gravitational lensing maps, HETERO batched
// Eisenstein-Hu BAO P(k) + Limber C_ell + spherical-Bessel xi_0/xi_2, and
// HETERO batched Emden/Chandrasekhar polytropes + gray atmospheres) raced head
// to head against Apple MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate (vForce /
// vDSP / cblas), and zero-malloc 10-core GCD.
bm_status vs_cosmo_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);

// Whole-machine baremetal computational game theory, zero-sum OMWU/RM+ saddle
// point, extensive-form CFR+/DCFR, general-sum bimatrix logit QRE continuation,
// Correlated Equilibrium PDHG, evolutionary replicator-mutator ODE, and exact
// hypercube Shapley & Banzhaf power index cases raced head to head against
// Apple MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate (vForce / vDSP /
// $NEWLAPACK sgesv_), and zero-malloc 10-core GCD baselines.
bm_status vs_game_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal computational crystallography, Bragg structure
// factors, Debye total scattering I(Q) & PDF G(r), powder XRD Rietveld
// refinement, single-CB 3D CDI phase retrieval, N-beam dynamical electron
// diffraction (Bloch-wave), and polydisperse SAXS/SANS + Percus-Yevick cases
// raced head to head against Apple MPSGraph (ex1/ex0/l1/l0 + .ev), Accelerate
// ($NEWLAPACK cheevd_/cheev_/dposv_, vDSP FFT, vForce, cblas), and zero-malloc
// 10-core GCD.
bm_status vs_xray_prepare(const vs_request *request, vs_pair *pair,
                          char *message, size_t message_size);

// Whole-machine baremetal computational polymer physics, soft matter &
// viscoelastic rheology cases (HETERO Kremer-Grest FENE+WCA+bending Langevin
// bead-spring MD, single-CB GPU 2D pseudo-spectral FFT AB-diblock SCFT with
// Anderson acceleration, HETERO multicomponent Flory-Huggins spinodal/binodal
// phase equilibria, HETERO Rouse/Zimm/Likhtman-McLeish entangled tube
// rheology, HETERO Bouchiat extensible eWLC/FJC + OSF/Manning force-extension,
// and HETERO log-conformation SPD Oldroyd-B/Giesekus/FENE-P/Rolie-Poly
// constitutive ODE trajectories) raced head to head against Apple MPSGraph
// (exL1/exL0/L1/L0 + .ev), Accelerate (vDSP / vForce / cblas / $NEWLAPACK),
// and zero-malloc 10-core GCD.
bm_status vs_polymer_prepare(const vs_request *request, vs_pair *pair,
                             char *message, size_t message_size);

// Medical ultrasound and photoacoustic imaging: delay-and-sum with coherence
// factor, plane-wave compounding, Stolt f-k migration, Westervelt propagation,
// Kasai Doppler and universal back-projection, raced against Apple MPSGraph
// (exL1/exL0/L1/L0 + .ev), Accelerate (vForce / vDSP) on 10 GCD workers, and
// zero-malloc 10-core GCD.
bm_status vs_ultrasound_prepare(const vs_request *request, vs_pair *pair,
                                char *message, size_t message_size);

// Whole-machine baremetal autonomous LiDAR perception cases (HETERO ground
// plane RANSAC + PCA, PCA normals + FPFH descriptors, NDT and plane-to-plane
// GICP SE(3) registration, PointPillars BEV scatter-encode, and full-waveform
// multi-echo Gaussian decomposition) raced head to head against Apple
// MPSGraph (exL1/exL0/L1/L0 + .ev), Accelerate (cblas / vForce / $NEWLAPACK),
// and zero-malloc 10-core GCD baselines.
bm_status vs_lidar_prepare(const vs_request *request, vs_pair *pair,
                           char *message, size_t message_size);
#endif
