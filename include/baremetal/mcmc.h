// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_MCMC_H
#define BAREMETAL_MCMC_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Bayesian Inference, Hamiltonian Monte Carlo (HMC),
// Stack-Free Iterative No-U-Turn Sampler (NUTS), Zero-Materialization Stein
// Variational Gradient Descent (SVGD), Parallel-Tempering Replica-Exchange
// MALA (PT-MALA), and Multi-Chain Convergence Diagnostics (Split-R_hat &
// Geyer Initial-Positive-Sequence ESS) across 10-core normal-mode ARM64 NEON
// CPU, 20-core Metal GPU (MTLMathModeSafe), and unified-memory heterogeneous
// execution:
//   1. Structured target posteriors expressed via potential energy
//      U(q) = -log p(q) and gradient g(q) = grad U(q):
//        - BM_MCMC_MODEL_MVN_DIAG:     U(q) = 0.5 * sum_j prec[j] * (q_j - mu_j)^2
//        - BM_MCMC_MODEL_MVN_PREC:     U(q) = 0.5 * (q - mu)^T P (q - mu)
//        - BM_MCMC_MODEL_BAYES_LOGREG: U(q) = sum_i [softplus(x_i . q) - y_i (x_i . q)]
//                                             + 0.5 * prior_prec * ||q||^2
//        - BM_MCMC_MODEL_ROSENBROCK:   pairwise coupled banana posterior
//                                      0.5 * a * (x - c)^2 + 0.5 * b * (y - x^2)^2
//        - BM_MCMC_MODEL_FUNNEL:       Neal's hierarchical funnel
//                                      v ~ N(0, sigma_v^2), x_j | v ~ N(0, exp(v))
//        - BM_MCMC_MODEL_GMM:          K-component isotropic Gaussian mixture
//                                      log p(q) = logsumexp_k(log w_k + 0.5*D*log(tau_k)
//                                                             - 0.5*tau_k*||q - m_k||^2)
//   2. Batched Multi-Chain HMC with deterministic counter-based Philox4x32-10
//      momentum sampling, diagonal inverse mass matrix inv_mass[D], exact
//      Velocity-Verlet symplectic leapfrog, exact Metropolis-Hastings
//      accept/reject, and optional dual-averaging step-size adaptation during
//      warmup.
//   3. Zero-Recursion Iterative Multi-Chain NUTS with binary trajectory
//      doubling (max_depth <= 10, up to 1024 leapfrog steps per draw),
//      Betancourt progressive multinomial trajectory sampling, and generalized
//      U-turn termination across both sub-subtrees and full trees.
//   4. Zero-Materialization SVGD with online tiled RBF kernel (0 MiB M x M
//      kernel allocation), fixed or deterministic median-heuristic bandwidth h,
//      and fused SGD / AdaGrad / RMSProp particle updates.
//   5. Parallel-Tempering Replica-Exchange MALA over C ensembles x R inverse
//      temperatures (beta_0 = 1 > ... > beta_{R-1} > 0) with exact MALA
//      proposal ratios and alternating even/odd adjacent replica swaps.
//   6. Exact Multi-Chain Convergence Diagnostics over draws[C x S x D]:
//      splits each chain into 2C halves of length N = S / 2, computes
//      compensated-precision within-chain variance W, between-chain variance
//      B, Split-R_hat = sqrt(var_plus / W), lag-k autocovariance via baremetal
//      zero-padded power-of-2 FFT, and Geyer Initial-Positive-Sequence Bulk
//      ESS.
//
// Dense layout conventions:
//   - Chain states q_init / q_final:  [C, D] row-major float32
//   - Draw tensors draws:             [C, S, D] row-major float32
//   - PT-MALA states:                 [C, R, D] row-major float32
//   - SVGD particles x_init/x_final:  [M, D] row-major float32
//   - MVN precision matrix prec:      [D, D] row-major float32 (SPD)
//   - LogReg dataset x_data / y_data: [N, D] / [N] row-major float32
//   - GMM means gmm_means:            [K, D] row-major float32

#define BM_MCMC_MAX_THREADS 16u
#define BM_MCMC_MAX_NUTS_DEPTH 10u

#define BM_MCMC_HMC_SUMMARY_FLOATS 4u
#define BM_MCMC_NUTS_SUMMARY_FLOATS 4u
#define BM_MCMC_SVGD_SUMMARY_FLOATS 4u
#define BM_MCMC_PT_SUMMARY_FLOATS 4u
#define BM_MCMC_DIAG_SUMMARY_U32 4u

// Distinct status flags separating clean completion from numerical breakdown.
enum {
    BM_MCMC_STATUS_OK = 0u,
    BM_MCMC_STATUS_CONVERGED = 1u,
    BM_MCMC_STATUS_BREAKDOWN = 2u
};

// Execution placement for bm_gpu_mcmc.
typedef enum bm_mcmc_mode {
    BM_MCMC_AUTO = 0,
    BM_MCMC_GPU = 1,
    BM_MCMC_CPU = 2,
    BM_MCMC_HETERO = 3
} bm_mcmc_mode;

// Built-in target posterior model families.
typedef enum bm_mcmc_model_kind {
    BM_MCMC_MODEL_MVN_DIAG = 0,
    BM_MCMC_MODEL_MVN_PREC = 1,
    BM_MCMC_MODEL_BAYES_LOGREG = 2,
    BM_MCMC_MODEL_ROSENBROCK = 3,
    BM_MCMC_MODEL_FUNNEL = 4,
    BM_MCMC_MODEL_GMM = 5
} bm_mcmc_model_kind;

// Particle optimizer for SVGD updates.
typedef enum bm_mcmc_svgd_opt {
    BM_MCMC_SVGD_OPT_SGD = 0,
    BM_MCMC_SVGD_OPT_ADAGRAD = 1,
    BM_MCMC_SVGD_OPT_RMSPROP = 2
} bm_mcmc_svgd_opt;

// Sampler control flags.
enum {
    // Enable per-chain dual-averaging step-size adaptation during warmup.
    BM_MCMC_FLAG_ADAPT_STEP = 1u << 0,
    // Skip Metropolis-Hastings rejection in HMC (always accept leapfrog end).
    BM_MCMC_FLAG_NO_MH = 1u << 1
};

// Target posterior metadata and scalar hyperparameters.
typedef struct bm_mcmc_model_desc {
    bm_mcmc_model_kind kind;
    uint32_t dim;
    uint32_t n_data;
    uint32_t n_components;
    float prior_prec;
    float param_a;
    float param_b;
    float param_c;
} bm_mcmc_model_desc;

// Host pointers for model parameters. Unused slots for the selected kind may
// be NULL.
typedef struct bm_mcmc_cpu_model {
    const float *mu;
    const float *prec;
    const float *x_data;
    const float *y_data;
    const float *gmm_means;
    const float *gmm_inv_vars;
    const float *gmm_log_weights;
} bm_mcmc_cpu_model;

// Metal buffer bundle for model parameters (void * accepts bridged
// id<MTLBuffer>). All active byte offsets must be 4-byte aligned.
typedef struct bm_mcmc_gpu_model {
    void *mu_buf;
    size_t mu_off;
    void *prec_buf;
    size_t prec_off;
    void *x_data_buf;
    size_t x_data_off;
    void *y_data_buf;
    size_t y_data_off;
    void *gmm_means_buf;
    size_t gmm_means_off;
    void *gmm_inv_vars_buf;
    size_t gmm_inv_vars_off;
    void *gmm_log_weights_buf;
    size_t gmm_log_weights_off;
} bm_mcmc_gpu_model;

// Batched multi-chain HMC controls.
typedef struct bm_mcmc_hmc_params {
    uint32_t n_chains;
    uint32_t n_draws;
    uint32_t n_warmup;
    uint32_t n_leapfrog;
    float step_size;
    float target_accept;
    uint64_t seed;
    uint32_t threads;
    uint32_t flags;
} bm_mcmc_hmc_params;

typedef struct bm_mcmc_hmc_info {
    double mean_accept_prob;
    double mean_step_size;
    double mean_abs_energy_err;
    uint32_t divergent_transitions;
    uint32_t status_flag;
    double gpu_ns;
} bm_mcmc_hmc_info;

// Iterative multi-chain NUTS controls.
typedef struct bm_mcmc_nuts_params {
    uint32_t n_chains;
    uint32_t n_draws;
    uint32_t n_warmup;
    uint32_t max_depth;
    float step_size;
    float target_accept;
    float max_delta_h;
    uint64_t seed;
    uint32_t threads;
    uint32_t flags;
} bm_mcmc_nuts_params;

typedef struct bm_mcmc_nuts_info {
    double mean_accept_prob;
    double mean_tree_depth;
    double mean_leapfrog_steps;
    double mean_step_size;
    uint32_t divergent_transitions;
    uint32_t status_flag;
    double gpu_ns;
} bm_mcmc_nuts_info;

// Zero-materialization SVGD controls.
typedef struct bm_mcmc_svgd_params {
    uint32_t n_particles;
    uint32_t n_iters;
    float step_size;
    float bandwidth;
    bm_mcmc_svgd_opt opt;
    float rms_alpha;
    float rms_eps;
    uint32_t threads;
    uint32_t flags;
} bm_mcmc_svgd_params;

typedef struct bm_mcmc_svgd_info {
    double final_bandwidth;
    double final_grad_rms;
    double mean_potential;
    uint32_t status_flag;
    double gpu_ns;
} bm_mcmc_svgd_info;

// Parallel-tempering replica-exchange MALA controls.
typedef struct bm_mcmc_pt_mala_params {
    uint32_t n_ensembles;
    uint32_t n_replicas;
    uint32_t n_steps;
    uint32_t n_warmup;
    uint32_t swap_interval;
    float step_size;
    float min_beta;
    uint64_t seed;
    uint32_t threads;
    uint32_t flags;
} bm_mcmc_pt_mala_params;

typedef struct bm_mcmc_pt_mala_info {
    double cold_accept_prob;
    double mean_swap_rate;
    double cold_mean_potential;
    uint32_t status_flag;
    double gpu_ns;
} bm_mcmc_pt_mala_info;

// Multi-chain convergence diagnostics (Split-R_hat and Geyer IPS ESS) controls.
typedef struct bm_mcmc_diag_params {
    uint32_t n_chains;
    uint32_t n_draws;
    uint32_t dim;
    uint32_t threads;
    uint32_t flags;
} bm_mcmc_diag_params;

typedef struct bm_mcmc_diag_info {
    double max_rhat;
    double min_ess;
    uint32_t n_nonfinite;
    uint32_t status_flag;
    double gpu_ns;
} bm_mcmc_diag_info;

// Pure parameter validators.
bm_status bm_mcmc_model_desc_check(const bm_mcmc_model_desc *desc);
bm_status bm_mcmc_hmc_params_check(const bm_mcmc_hmc_params *params);
bm_status bm_mcmc_nuts_params_check(const bm_mcmc_nuts_params *params);
bm_status bm_mcmc_svgd_params_check(const bm_mcmc_svgd_params *params);
bm_status bm_mcmc_pt_mala_params_check(const bm_mcmc_pt_mala_params *params);
bm_status bm_mcmc_diag_params_check(const bm_mcmc_diag_params *params);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

// Evaluates potential energy u_out[n_states] and gradient
// grad_out[n_states * dim] for a batch of states q[n_states * dim].
// Either u_out or grad_out may be NULL, but not both.
bm_status bm_cpu_mcmc_potential_f32(const bm_mcmc_model_desc *model,
                                    const bm_mcmc_cpu_model *data,
                                    uint32_t n_states, const float *q,
                                    float *u_out, float *grad_out,
                                    uint32_t threads);

// Integrates (q_init, p_init) -> (q_out, p_out) via exact Velocity-Verlet
// symplectic leapfrog for n_steps steps of size step_size with optional
// diagonal inverse mass inv_mass[dim] (NULL => identity). u_out is optional.
bm_status bm_cpu_mcmc_leapfrog_f32(const bm_mcmc_model_desc *model,
                                   const bm_mcmc_cpu_model *data,
                                   uint32_t n_states, uint32_t n_steps,
                                   float step_size, const float *inv_mass,
                                   const float *q_init, const float *p_init,
                                   float *q_out, float *p_out, float *u_out,
                                   uint32_t threads);

// Runs batched multi-chain HMC from q_init[C * D] into q_final[C * D].
// inv_mass[D], draws_out[C * n_draws * D], accept_out[C], and info are
// optional.
bm_status bm_cpu_mcmc_hmc_f32(const bm_mcmc_model_desc *model,
                              const bm_mcmc_cpu_model *data,
                              const float *inv_mass, const float *q_init,
                              float *q_final, float *draws_out,
                              float *accept_out,
                              const bm_mcmc_hmc_params *params,
                              bm_mcmc_hmc_info *info);

// Runs stack-free iterative multi-chain NUTS from q_init[C * D] into
// q_final[C * D]. inv_mass[D], draws_out[C * n_draws * D], accept_out[C],
// depth_out[C], and info are optional.
bm_status bm_cpu_mcmc_nuts_f32(const bm_mcmc_model_desc *model,
                               const bm_mcmc_cpu_model *data,
                               const float *inv_mass, const float *q_init,
                               float *q_final, float *draws_out,
                               float *accept_out, uint32_t *depth_out,
                               const bm_mcmc_nuts_params *params,
                               bm_mcmc_nuts_info *info);

// Evolves M interacting particles x_init[M * D] -> x_final[M * D] via
// zero-materialization SVGD. acc_io[M * D] (initial/final AdaGrad or RMSProp
// squared-gradient accumulator) and info are optional.
bm_status bm_cpu_mcmc_svgd_f32(const bm_mcmc_model_desc *model,
                               const bm_mcmc_cpu_model *data,
                               const float *x_init, float *x_final,
                               float *acc_io, const bm_mcmc_svgd_params *params,
                               bm_mcmc_svgd_info *info);

// Runs parallel-tempering replica-exchange MALA over C ensembles x R replicas
// from q_init[C * R * D] into q_final[C * R * D]. betas[R] (strictly
// decreasing in (0, 1] with betas[0] == 1), step_sizes[R],
// cold_draws_out[C * n_steps * D], accept_out[C * R], swap_rate_out[R - 1],
// and info are optional.
bm_status bm_cpu_mcmc_pt_mala_f32(
    const bm_mcmc_model_desc *model, const bm_mcmc_cpu_model *data,
    const float *betas, const float *step_sizes, const float *q_init,
    float *q_final, float *cold_draws_out, float *accept_out,
    float *swap_rate_out, const bm_mcmc_pt_mala_params *params,
    bm_mcmc_pt_mala_info *info);

// Computes exact Split-R_hat (rhat_out[D]) and Geyer IPS Bulk ESS (ess_out[D])
// from draws[C * S * D] (S >= 4). mean_out[D], var_out[D], and info are
// optional.
bm_status bm_cpu_mcmc_diagnostics_f32(const float *draws, float *rhat_out,
                                      float *ess_out, float *mean_out,
                                      float *var_out,
                                      const bm_mcmc_diag_params *params,
                                      bm_mcmc_diag_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) MCMC Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_mcmc bm_gpu_mcmc;

// Creates a thread-safe Metal GPU / whole-machine Bayesian inference context.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Compiles all Metal shaders at runtime under
// MTLMathModeSafe into a per-device cached MTLLibrary.
bm_status bm_gpu_mcmc_create(void *device, void *queue, bm_mcmc_mode mode,
                             bm_gpu_mcmc **out, char *message,
                             size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_mcmc_free(bm_gpu_mcmc *ctx);

// Overrides the GPU workload fraction in (0.0f, 1.0f) for BM_MCMC_HETERO
// splits, or restores shape-key-aware adaptive calibration when
// gpu_frac == 0.0f.
bm_status bm_gpu_mcmc_set_split(bm_gpu_mcmc *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets. Validate all bounds, overlaps, and pipeline threadgroup limits and
// pre-allocate all scratch BEFORE opening any compute encoder on cb. Recycle
// temporary scratch via a per-slot MTLSharedEvent pool with zero completion
// handlers.
//
// Documented output byte lengths (for canary / range verification):
//   - hmc_f32_encode:         q_final (C*D*4), optional draws (C*n_draws*D*4),
//                             optional accept (C*4), optional summary (16 B)
//   - nuts_f32_encode:        q_final (C*D*4), optional draws (C*n_draws*D*4),
//                             optional accept (C*4), optional depth (C*4),
//                             optional summary (16 B)
//   - svgd_f32_encode:        x_final (M*D*4), optional acc_io (M*D*4),
//                             optional summary (16 B)
//   - pt_mala_f32_encode:     q_final (C*R*D*4), optional cold_draws
//                             (C*n_steps*D*4), optional accept (C*R*4),
//                             optional swap_rate ((R > 1 ? R - 1 : 0)*4),
//                             optional summary (16 B)
//   - diagnostics_f32_encode: rhat_out (D*4), ess_out (D*4),
//                             optional mean_out (D*4), optional var_out (D*4),
//                             optional summary (16 B)

bm_status bm_gpu_mcmc_hmc_f32_encode(
    bm_gpu_mcmc *ctx, void *cb, const bm_mcmc_model_desc *model,
    const bm_mcmc_gpu_model *data, void *inv_mass_buf, size_t inv_mass_off,
    void *q_init_buf, size_t q_init_off, void *q_final_buf, size_t q_final_off,
    void *draws_buf, size_t draws_off, void *accept_buf, size_t accept_off,
    void *summary_buf, size_t summary_off, const bm_mcmc_hmc_params *params);

bm_status bm_gpu_mcmc_nuts_f32_encode(
    bm_gpu_mcmc *ctx, void *cb, const bm_mcmc_model_desc *model,
    const bm_mcmc_gpu_model *data, void *inv_mass_buf, size_t inv_mass_off,
    void *q_init_buf, size_t q_init_off, void *q_final_buf, size_t q_final_off,
    void *draws_buf, size_t draws_off, void *accept_buf, size_t accept_off,
    void *depth_buf, size_t depth_off, void *summary_buf, size_t summary_off,
    const bm_mcmc_nuts_params *params);

bm_status bm_gpu_mcmc_svgd_f32_encode(
    bm_gpu_mcmc *ctx, void *cb, const bm_mcmc_model_desc *model,
    const bm_mcmc_gpu_model *data, void *x_init_buf, size_t x_init_off,
    void *x_final_buf, size_t x_final_off, void *acc_io_buf, size_t acc_io_off,
    void *summary_buf, size_t summary_off, const bm_mcmc_svgd_params *params);

bm_status bm_gpu_mcmc_pt_mala_f32_encode(
    bm_gpu_mcmc *ctx, void *cb, const bm_mcmc_model_desc *model,
    const bm_mcmc_gpu_model *data, void *betas_buf, size_t betas_off,
    void *step_sizes_buf, size_t step_sizes_off, void *q_init_buf,
    size_t q_init_off, void *q_final_buf, size_t q_final_off,
    void *cold_draws_buf, size_t cold_draws_off, void *accept_buf,
    size_t accept_off, void *swap_rate_buf, size_t swap_rate_off,
    void *summary_buf, size_t summary_off,
    const bm_mcmc_pt_mala_params *params);

bm_status bm_gpu_mcmc_diagnostics_f32_encode(
    bm_gpu_mcmc *ctx, void *cb, void *draws_buf, size_t draws_off,
    void *rhat_buf, size_t rhat_off, void *ess_buf, size_t ess_off,
    void *mean_buf, size_t mean_off, void *var_buf, size_t var_off,
    void *summary_buf, size_t summary_off, const bm_mcmc_diag_params *params);

// Synchronous operations honoring ctx's configured bm_mcmc_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_MCMC_CPU and BM_MCMC_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_MCMC_GPU and BM_MCMC_AUTO (including
// C == 1, M == 1, D == 1). Thread-safe for concurrent callers sharing ctx.

bm_status bm_gpu_mcmc_hmc_f32(bm_gpu_mcmc *ctx, const bm_mcmc_model_desc *model,
                              const bm_mcmc_gpu_model *data, void *inv_mass_buf,
                              void *q_init_buf, void *q_final_buf,
                              void *draws_buf, void *accept_buf,
                              const bm_mcmc_hmc_params *params,
                              bm_mcmc_hmc_info *info);

bm_status bm_gpu_mcmc_nuts_f32(bm_gpu_mcmc *ctx,
                               const bm_mcmc_model_desc *model,
                               const bm_mcmc_gpu_model *data,
                               void *inv_mass_buf, void *q_init_buf,
                               void *q_final_buf, void *draws_buf,
                               void *accept_buf, void *depth_buf,
                               const bm_mcmc_nuts_params *params,
                               bm_mcmc_nuts_info *info);

bm_status bm_gpu_mcmc_svgd_f32(bm_gpu_mcmc *ctx,
                               const bm_mcmc_model_desc *model,
                               const bm_mcmc_gpu_model *data, void *x_init_buf,
                               void *x_final_buf, void *acc_io_buf,
                               const bm_mcmc_svgd_params *params,
                               bm_mcmc_svgd_info *info);

bm_status bm_gpu_mcmc_pt_mala_f32(
    bm_gpu_mcmc *ctx, const bm_mcmc_model_desc *model,
    const bm_mcmc_gpu_model *data, void *betas_buf, void *step_sizes_buf,
    void *q_init_buf, void *q_final_buf, void *cold_draws_buf, void *accept_buf,
    void *swap_rate_buf, const bm_mcmc_pt_mala_params *params,
    bm_mcmc_pt_mala_info *info);

bm_status bm_gpu_mcmc_diagnostics_f32(bm_gpu_mcmc *ctx, void *draws_buf,
                                      void *rhat_buf, void *ess_buf,
                                      void *mean_buf, void *var_buf,
                                      const bm_mcmc_diag_params *params,
                                      bm_mcmc_diag_info *info);

#ifdef __cplusplus
}
#endif

#endif
