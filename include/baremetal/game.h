// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_GAME_H
#define BAREMETAL_GAME_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal Computational Game Theory, Multi-Agent Equilibrium &
// Cooperative Allocation Engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_game.c), 20-core runtime-compiled Metal GPU kernels (src/gpu_game.m,
// MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU execution
// (BM_GAME_HETERO), with zero Apple compute framework dependencies:
//
//   1. Batched Zero-Sum Matrix Game Saddle-Point Solver
//      (bm_{cpu,gpu}_game_zerosum_f32):
//      Solves batched M x N zero-sum matrix games min_{x in Delta_M}
//      max_{y in Delta_N} x^T A y via Optimistic Multiplicative Weights Update
//      (OMWU) or alternating Regret Matching+ (RM+) with affine-equivariant
//      normalization, linearly-weighted / uniform / last-iterate strategies,
//      and exact duality-gap certificates delta = max_j (x^T A)_j - min_i (Ay)_i.
//
//   2. Batched Extensive-Form Counterfactual Regret Minimization
//      (bm_{cpu,gpu}_game_cfr_f32):
//      Evaluates batched imperfect-information extensive-form game trees
//      (chance nodes, player-1 / player-2 information sets, action edges,
//      per-game terminal payoffs) via level-order bottom-up counterfactual
//      value propagation with CFR+ and Discounted CFR (DCFR), outputting
//      average strategies, game value, and exact best-response exploitability.
//
//   3. Batched General-Sum Bimatrix Logit Quantal Response Equilibrium (QRE)
//      Continuation & Approximate Nash Solver (bm_{cpu,gpu}_game_qre_f32):
//      Tracks the smooth logit QRE fixed-point correspondence
//      sigma_1 = softmax(lambda * A * sigma_2),
//      sigma_2 = softmax(lambda * B^T * sigma_1) from lambda = 0 to lambda_max
//      via tangent predictor-corrector damped Schur-complement Newton
//      continuation, reporting exact logit fixed-point residual and Nash
//      exploitability epsilon.
//
//   4. Batched Correlated Equilibrium (CE) & Coarse Correlated Equilibrium
//      (CCE) Solver (bm_{cpu,gpu}_game_ce_f32):
//      Computes correlated equilibria mu in Delta_{M x N} satisfying internal
//      swap-regret incentive compatibility sum_j mu_{ij}(A_{ij} - A_{i'j}) >= 0
//      and sum_i mu_{ij}(B_{ij} - B_{ij'}) >= 0 (with optional utilitarian
//      welfare maximization max sum_{ij} mu_{ij}(A_{ij} + B_{ij})) via
//      restarted Primal-Dual Hybrid Gradient with exact Newton simplex
//      projection, CCE PDHG, or Swap-Regret Matching.
//
//   5. Batched Evolutionary Replicator-Mutator Dynamics & ESS Stability Engine
//      (bm_{cpu,gpu}_game_replicator_f32):
//      Integrates continuous-time symmetric and asymmetric two-population
//      replicator-mutator ODEs dx_i/dt = x_i((Ax)_i - x^T A x) +
//      sum_j Q_{ji} x_j - x_i via positivity-preserving geometric log-simplex
//      RK4 Strang-split with exact non-negative Poisson-Taylor / analytical
//      mutation flows.
//
//   6. Batched Exact Coalitional Shapley Value, Banzhaf Power Index &
//      Stratified Antithetic Monte-Carlo Cooperative Game Engine
//      (bm_{cpu,gpu}_game_shapley_f32):
//      Computes exact coalitional Shapley values and Banzhaf power indices
//      over the 2^n coalition hypercube (n <= 20) via coalesced block-sliced
//      compensated TwoSum sweeps, plus deterministic bit-identical CPU == GPU
//      Philox4x32-10 antithetic permutation Monte-Carlo Shapley for structured
//      airport, weighted-voting, and pairwise-synergy games (n <= 512).
//
// Status priority:
//   - Structural / NULL / alignment / device / bounds / overlap / invalid enum
//     or flag errors return BM_ERR_ARG.
//   - Non-finite floats return BM_ERR_NONFINITE strictly before range checks
//     return BM_ERR_RANGE across descriptors, shared buffers, and private
//     buffers, whether info is NULL or non-NULL.
//
// Optional _encode summary buffer (BM_GAME_SUMMARY_WORDS = 12 words = 48 B):
//   words[0..2]  (float):    {total_value, aux_value, output_peak}
//   words[3]     (float):    status code: 0.0f = BM_OK,
//                            1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4..7]  (uint32_t): {items_processed, aux_count, iters_used, 0}
//   words[8..9]  (float):    scaled sum-of-squares pair {ssq_sc, ssq_ss}
//   words[10]    (float):    output_rms
//   words[11]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)

#define BM_GAME_MAX_THREADS 16u
#define BM_GAME_SUMMARY_WORDS 12u
#define BM_GAME_DIAG_STRIDE 4u

// Pillar 1: Batched Zero-Sum Matrix Game (OMWU / RM+)
#define BM_GAME_ZS_MAX_GAMES 262144u
#define BM_GAME_ZS_MIN_DIM 2u
#define BM_GAME_ZS_MAX_DIM 64u
#define BM_GAME_ZS_MAX_ITERS 8192u
#define BM_GAME_ZS_FLAG_LAST_ITER 1u
#define BM_GAME_ZS_FLAG_UNIFORM_AVG 2u
#define BM_GAME_ZS_FLAG_FIXED_ITERS 4u

// Pillar 2: Batched Extensive-Form CFR+ / DCFR
#define BM_GAME_CFR_MAX_GAMES 65536u
#define BM_GAME_CFR_MIN_NODES 3u
#define BM_GAME_CFR_MAX_NODES 512u
#define BM_GAME_CFR_MIN_LEVELS 2u
#define BM_GAME_CFR_MAX_LEVELS 32u
#define BM_GAME_CFR_MAX_INFOSETS 256u
#define BM_GAME_CFR_MAX_ACTIONS 512u
#define BM_GAME_CFR_MAX_ITERS 8192u
#define BM_GAME_CFR_NODE_META_STRIDE 4u
#define BM_GAME_CFR_INFO_META_STRIDE 4u
#define BM_GAME_CFR_FLAG_SKIP_EXPLOIT 1u

// Pillar 3: Batched General-Sum Bimatrix Logit QRE Continuation
#define BM_GAME_QRE_MAX_GAMES 262144u
#define BM_GAME_QRE_MIN_DIM 2u
#define BM_GAME_QRE_MAX_DIM 64u
#define BM_GAME_QRE_MAX_STEPS 256u
#define BM_GAME_QRE_MAX_NEWTON 32u
#define BM_GAME_QRE_FLAG_FIXED_NEWTON 1u
#define BM_GAME_QRE_FLAG_NO_PREDICTOR 2u

// Pillar 4: Batched Correlated Equilibrium (CE / CCE)
#define BM_GAME_CE_MAX_GAMES 65536u
#define BM_GAME_CE_MIN_DIM 2u
#define BM_GAME_CE_MAX_DIM 32u
#define BM_GAME_CE_MAX_ITERS 8192u
#define BM_GAME_CE_FLAG_FIXED_ITERS 1u

// Pillar 5: Batched Evolutionary Replicator-Mutator Dynamics
#define BM_GAME_REP_MAX_GAMES 262144u
#define BM_GAME_REP_MIN_DIM 2u
#define BM_GAME_REP_MAX_DIM 64u
#define BM_GAME_REP_MAX_STEPS 8192u

// Pillar 6: Batched Exact Hypercube & Antithetic MC Shapley / Banzhaf
#define BM_GAME_SHAP_MAX_GAMES 65536u
#define BM_GAME_SHAP_MAX_EXACT_PLAYERS 20u
#define BM_GAME_SHAP_MAX_EXACT_ELEMS 67108864u
#define BM_GAME_SHAP_MAX_MC_PLAYERS 512u
#define BM_GAME_SHAP_MAX_MC_SAMPLES 65536u

// Execution placement for bm_gpu_game.
typedef enum bm_game_mode {
    BM_GAME_AUTO = 0,
    BM_GAME_GPU = 1,
    BM_GAME_CPU = 2,
    BM_GAME_HETERO = 3
} bm_game_mode;

// Zero-sum saddle-point algorithm.
typedef enum bm_game_zerosum_algo {
    BM_GAME_ZEROSUM_OMWU = 0,
    BM_GAME_ZEROSUM_RM_PLUS = 1
} bm_game_zerosum_algo;

// Extensive-form tree node type stored in node_meta_in[v*4 + 0].
typedef enum bm_game_cfr_node_type {
    BM_GAME_CFR_NODE_TERMINAL = 0,
    BM_GAME_CFR_NODE_CHANCE = 1,
    BM_GAME_CFR_NODE_PLAYER1 = 2,
    BM_GAME_CFR_NODE_PLAYER2 = 3
} bm_game_cfr_node_type;

// Extensive-form regret-minimization algorithm.
typedef enum bm_game_cfr_algo {
    BM_GAME_CFR_PLUS = 0,
    BM_GAME_CFR_DCFR = 1
} bm_game_cfr_algo;

// Correlated equilibrium solver algorithm.
typedef enum bm_game_ce_algo {
    BM_GAME_CE_PDHG = 0,
    BM_GAME_CE_CCE_PDHG = 1,
    BM_GAME_CE_SWAP_RM = 2
} bm_game_ce_algo;

// Replicator-mutator population symmetry mode.
typedef enum bm_game_rep_mode {
    BM_GAME_REP_SYMMETRIC = 0,
    BM_GAME_REP_ASYMMETRIC = 1
} bm_game_rep_mode;

// Cooperative Shapley / Banzhaf evaluation mode.
typedef enum bm_game_shapley_mode {
    BM_GAME_SHAPLEY_EXACT = 0,
    BM_GAME_SHAPLEY_MC_AIRPORT = 1,
    BM_GAME_SHAPLEY_MC_VOTING = 2,
    BM_GAME_SHAPLEY_MC_SYNERGY = 3
} bm_game_shapley_mode;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL omits an
// optional buffer.
typedef struct bm_game_buf {
    void *buf;
    size_t off;
} bm_game_buf;

// 1. Batched Zero-Sum Matrix Game Saddle-Point Solver (min_x max_y x^T A y).
//    a_in uses [n_games][m][n] row-major layout.
//    x_out uses [n_games][m], y_out uses [n_games][n].
//    optional diag_out[g*4 + 0..3] = [v_game, v_low, v_high, duality_gap].
typedef struct bm_game_zerosum_params {
    uint32_t n_games; // [1, 262144]
    uint32_t m;       // [2, 64] (row player, minimizer)
    uint32_t n;       // [2, 64] (column player, maximizer)
    uint32_t n_iters; // [1, 8192]
    float step_size;  // >= 0 (0 -> 0.5f on normalized payoff matrix)
    float tol;        // >= 0 (0 -> run full n_iters)
    uint32_t algo;    // bm_game_zerosum_algo (OMWU=0, RM_PLUS=1)
    uint32_t threads; // 0 = auto, <= BM_GAME_MAX_THREADS
    uint32_t flags;   // bitmask of BM_GAME_ZS_FLAG_*
} bm_game_zerosum_params;

// 2. Batched Extensive-Form CFR+ / DCFR Solver.
//    node_meta_in[v*4 + 0..3] = {node_type, infoset_id, child_off, child_cnt}.
//    edge_child_in[0..n_edges-1] gives child node index at level(parent)+1.
//    edge_prob_in[0..n_edges-1] gives chance probability on CHANCE edges.
//    level_off_in[0..n_levels] partitions nodes [0, n_nodes) by tree depth.
//    infoset_meta_in[I*4 + 0..3] = {player (1 or 2), act_off, act_cnt, 0}.
//    payoffs_in uses [n_games][n_nodes] (Player 1 terminal utility; u2 = -u1).
//    strat_out uses [n_games][total_actions].
//    optional diag_out[g*4 + 0..3] = [v1_avg, v1_br, v2_br_u1, exploitability].
typedef struct bm_game_cfr_params {
    uint32_t n_games;       // [1, 65536]
    uint32_t n_nodes;       // [3, 512]
    uint32_t n_edges;       // [2, 511], must equal n_nodes - 1
    uint32_t n_levels;      // [2, 32]
    uint32_t n_infosets;    // [1, 256]
    uint32_t total_actions; // [2, 512]
    uint32_t n_iters;       // [1, 8192]
    float dcfr_alpha;       // [0, 10] (0 -> 1.5f in DCFR)
    float dcfr_beta;        // [-10, 10] (default 0.0f in DCFR)
    float dcfr_gamma;       // [0, 10] (0 -> 2.0f in DCFR)
    uint32_t algo;          // bm_game_cfr_algo (CFR_PLUS=0, DCFR=1)
    uint32_t threads;       // 0 = auto, <= BM_GAME_MAX_THREADS
    uint32_t flags;         // bitmask of BM_GAME_CFR_FLAG_*
} bm_game_cfr_params;

// 3. Batched General-Sum Bimatrix Logit QRE Continuation Solver.
//    a_in, b_in use [n_games][m][n] row-major layout.
//    x_out uses [n_games][m], y_out uses [n_games][n].
//    optional diag_out[g*4 + 0..3] = [qre_res_inf, nash_eps, u1, u2].
typedef struct bm_game_qre_params {
    uint32_t n_games;    // [1, 262144]
    uint32_t m;          // [2, 64]
    uint32_t n;          // [2, 64]
    uint32_t n_steps;    // [1, 256] continuation steps from 0 to lambda_max
    uint32_t max_newton; // [0, 32] (0 -> 6)
    float lambda_max;    // >= 0 (0 -> uniform centroid; default 10.0f)
    float tol;           // >= 0 (0 -> 1.0e-6f)
    float damping;       // >= 0 (0 -> 1.0e-6f)
    uint32_t threads;    // 0 = auto, <= BM_GAME_MAX_THREADS
    uint32_t flags;      // bitmask of BM_GAME_QRE_FLAG_*
} bm_game_qre_params;

// 4. Batched Correlated Equilibrium (CE) & Coarse Correlated Equilibrium (CCE).
//    a_in, b_in, mu_out use [n_games][m][n] row-major layout.
//    optional diag_out[g*4 + 0..3] = [max_regret, u1, u2, welfare].
typedef struct bm_game_ce_params {
    uint32_t n_games;     // [1, 65536]
    uint32_t m;           // [2, 32]
    uint32_t n;           // [2, 32]
    uint32_t n_iters;     // [1, 8192]
    float welfare_weight; // >= 0 (0 -> feasibility CE/CCE; >0 -> utilitarian)
    float tol;            // >= 0 (0 -> 1.0e-5f)
    float step_scale;     // >= 0 (0 -> 1.0f)
    uint32_t algo;        // bm_game_ce_algo
    uint32_t threads;     // 0 = auto, <= BM_GAME_MAX_THREADS
    uint32_t flags;       // bitmask of BM_GAME_CE_FLAG_*
} bm_game_ce_params;

// 5. Batched Evolutionary Replicator-Mutator Dynamics & ESS Stability Engine.
//    a_in uses [n_games][m][m] (symmetric) or [n_games][m][n] (asymmetric).
//    x0_in, x_out use [n_games][m].
//    b_in ([n_games][m][n]), y0_in ([n_games][n]), y_out ([n_games][n]) are
//    required in BM_GAME_REP_ASYMMETRIC mode and ignored in SYMMETRIC mode.
//    optional q1_in ([n_games][m][m]), q2_in ([n_games][n][n]) are row-
//    stochastic mutation matrices.
//    optional diag_out[g*4 + 0..3] = [mean_fit, max_inv_adv, entropy, speed_l1].
typedef struct bm_game_replicator_params {
    uint32_t n_games;  // [1, 262144]
    uint32_t m;        // [2, 64]
    uint32_t n;        // [2, 64] (must equal m in SYMMETRIC mode)
    uint32_t n_steps;  // [1, 8192]
    float dt;          // > 0 (step size)
    float mut_rate;    // [0, 1] uniform mutation rate when q_in == NULL
    uint32_t rep_mode; // bm_game_rep_mode
    uint32_t threads;  // 0 = auto, <= BM_GAME_MAX_THREADS
    uint32_t flags;    // reserved (must be 0)
} bm_game_replicator_params;

// 6. Batched Exact Coalitional Shapley Value, Banzhaf Power Index & Stratified
//    Antithetic Philox4x32-10 Monte-Carlo Cooperative Game Engine.
//    data_in: [n_games][1u << n_players] characteristic values v(S) in EXACT
//             mode, or [n_games][n_players] player weights in MC_* modes.
//    optional aux_in: [n_games] per-game quotas in MC_VOTING (uses quota if
//                     NULL); ignored in other modes.
//    phi_out: [n_games][n_players] Shapley values.
//    optional banzhaf_out: [n_games][n_players] Banzhaf power indices.
//    optional diag_out[g*4 + 0..3] = [grand_v, phi_sum, eff_err, banzhaf_sum].
typedef struct bm_game_shapley_params {
    uint32_t n_games;   // [1, 65536]
    uint32_t n_players; // [1, 20] EXACT; [1, 512] MC_*
    uint32_t n_samples; // [1, 65536] antithetic pairs in MC_* (ignored EXACT)
    uint64_t seed;      // Philox4x32-10 deterministic seed for MC_*
    float quota;        // > 0 in MC_VOTING when aux_in == NULL
    float synergy_scale;// finite in MC_SYNERGY
    uint32_t coop_mode; // bm_game_shapley_mode
    uint32_t threads;   // 0 = auto, <= BM_GAME_MAX_THREADS
    uint32_t flags;     // reserved (must be 0)
} bm_game_shapley_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to keep zero-overhead MTLSharedEvent spin waits.
typedef struct bm_game_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_game_info;

// ---------------------------------------------------------------------------
// Default Constructors & Parameter Validators (ARG -> NONFINITE -> RANGE)
// ---------------------------------------------------------------------------

bm_game_zerosum_params bm_game_zerosum_params_default(uint32_t n_games,
                                                      uint32_t m, uint32_t n,
                                                      uint32_t n_iters);
bm_game_cfr_params bm_game_cfr_params_default(uint32_t n_games,
                                              uint32_t n_nodes,
                                              uint32_t n_edges,
                                              uint32_t n_levels,
                                              uint32_t n_infosets,
                                              uint32_t total_actions,
                                              uint32_t n_iters);
bm_game_qre_params bm_game_qre_params_default(uint32_t n_games, uint32_t m,
                                              uint32_t n, uint32_t n_steps,
                                              float lambda_max);
bm_game_ce_params bm_game_ce_params_default(uint32_t n_games, uint32_t m,
                                            uint32_t n, uint32_t n_iters);
bm_game_replicator_params bm_game_replicator_params_default(uint32_t n_games,
                                                            uint32_t m,
                                                            uint32_t n_steps,
                                                            float dt);
bm_game_shapley_params bm_game_shapley_params_default(uint32_t n_games,
                                                      uint32_t n_players);

bm_status bm_game_zerosum_params_check(const bm_game_zerosum_params *p);
bm_status bm_game_cfr_params_check(const bm_game_cfr_params *p);
bm_status bm_game_qre_params_check(const bm_game_qre_params *p);
bm_status bm_game_ce_params_check(const bm_game_ce_params *p);
bm_status bm_game_replicator_params_check(const bm_game_replicator_params *p);
bm_status bm_game_shapley_params_check(const bm_game_shapley_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_game_zerosum_f32(const float *a_in, float *x_out, float *y_out,
                                  float *diag_out,
                                  const bm_game_zerosum_params *params,
                                  bm_game_info *info);

bm_status bm_cpu_game_cfr_f32(const uint32_t *node_meta_in,
                              const uint32_t *edge_child_in,
                              const float *edge_prob_in,
                              const uint32_t *level_off_in,
                              const uint32_t *infoset_meta_in,
                              const float *payoffs_in, float *strat_out,
                              float *diag_out, const bm_game_cfr_params *params,
                              bm_game_info *info);

bm_status bm_cpu_game_qre_f32(const float *a_in, const float *b_in,
                              float *x_out, float *y_out, float *diag_out,
                              const bm_game_qre_params *params,
                              bm_game_info *info);

bm_status bm_cpu_game_ce_f32(const float *a_in, const float *b_in,
                             float *mu_out, float *diag_out,
                             const bm_game_ce_params *params,
                             bm_game_info *info);

bm_status bm_cpu_game_replicator_f32(
    const float *a_in, const float *x0_in, const float *b_in,
    const float *y0_in, const float *q1_in, const float *q2_in, float *x_out,
    float *y_out, float *diag_out, const bm_game_replicator_params *params,
    bm_game_info *info);

bm_status bm_cpu_game_shapley_f32(const float *data_in, const float *aux_in,
                                  float *phi_out, float *banzhaf_out,
                                  float *diag_out,
                                  const bm_game_shapley_params *params,
                                  bm_game_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Game Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_game bm_gpu_game;

bm_status bm_gpu_game_create(void *device, void *queue, bm_game_mode mode,
                             bm_gpu_game **out, char *message,
                             size_t message_size);
void bm_gpu_game_free(bm_gpu_game *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_GAME_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_game_set_split(bm_gpu_game *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// shader-offset wraparound). Never inspect shared input contents on CPU so
// upstream GPU kernels in the same command buffer may safely produce inputs.
// Validate ALL arguments, device ownership, bounds, full M x M and M x N
// overlaps, PSO threadgroup/simdgroup invariants, and pre-allocate ALL scratch
// (UINT32_MAX per-buffer, 4 GiB total) BEFORE opening [cb computeCommandEncoder].

bm_status bm_gpu_game_zerosum_f32_encode(bm_gpu_game *ctx, void *cb,
                                         bm_game_buf a_in, bm_game_buf x_out,
                                         bm_game_buf y_out,
                                         bm_game_buf diag_out,
                                         bm_game_buf summary,
                                         const bm_game_zerosum_params *params);

bm_status bm_gpu_game_cfr_f32_encode(
    bm_gpu_game *ctx, void *cb, bm_game_buf node_meta_in,
    bm_game_buf edge_child_in, bm_game_buf edge_prob_in,
    bm_game_buf level_off_in, bm_game_buf infoset_meta_in,
    bm_game_buf payoffs_in, bm_game_buf strat_out, bm_game_buf diag_out,
    bm_game_buf summary, const bm_game_cfr_params *params);

bm_status bm_gpu_game_qre_f32_encode(bm_gpu_game *ctx, void *cb,
                                     bm_game_buf a_in, bm_game_buf b_in,
                                     bm_game_buf x_out, bm_game_buf y_out,
                                     bm_game_buf diag_out, bm_game_buf summary,
                                     const bm_game_qre_params *params);

bm_status bm_gpu_game_ce_f32_encode(bm_gpu_game *ctx, void *cb,
                                    bm_game_buf a_in, bm_game_buf b_in,
                                    bm_game_buf mu_out, bm_game_buf diag_out,
                                    bm_game_buf summary,
                                    const bm_game_ce_params *params);

bm_status bm_gpu_game_replicator_f32_encode(
    bm_gpu_game *ctx, void *cb, bm_game_buf a_in, bm_game_buf x0_in,
    bm_game_buf b_in, bm_game_buf y0_in, bm_game_buf q1_in, bm_game_buf q2_in,
    bm_game_buf x_out, bm_game_buf y_out, bm_game_buf diag_out,
    bm_game_buf summary, const bm_game_replicator_params *params);

bm_status bm_gpu_game_shapley_f32_encode(bm_gpu_game *ctx, void *cb,
                                         bm_game_buf data_in,
                                         bm_game_buf aux_in,
                                         bm_game_buf phi_out,
                                         bm_game_buf banzhaf_out,
                                         bm_game_buf diag_out,
                                         bm_game_buf summary,
                                         const bm_game_shapley_params *params);

// Synchronous operations honoring ctx's configured bm_game_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_GAME_CPU and BM_GAME_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_GAME_GPU and BM_GAME_AUTO (routing to
// GPU whenever any buffer is private). Safe for concurrent callers sharing ctx.

bm_status bm_gpu_game_zerosum_f32(bm_gpu_game *ctx, bm_game_buf a_in,
                                  bm_game_buf x_out, bm_game_buf y_out,
                                  bm_game_buf diag_out,
                                  const bm_game_zerosum_params *params,
                                  bm_game_info *info);

bm_status bm_gpu_game_cfr_f32(bm_gpu_game *ctx, bm_game_buf node_meta_in,
                              bm_game_buf edge_child_in,
                              bm_game_buf edge_prob_in,
                              bm_game_buf level_off_in,
                              bm_game_buf infoset_meta_in,
                              bm_game_buf payoffs_in, bm_game_buf strat_out,
                              bm_game_buf diag_out,
                              const bm_game_cfr_params *params,
                              bm_game_info *info);

bm_status bm_gpu_game_qre_f32(bm_gpu_game *ctx, bm_game_buf a_in,
                              bm_game_buf b_in, bm_game_buf x_out,
                              bm_game_buf y_out, bm_game_buf diag_out,
                              const bm_game_qre_params *params,
                              bm_game_info *info);

bm_status bm_gpu_game_ce_f32(bm_gpu_game *ctx, bm_game_buf a_in,
                             bm_game_buf b_in, bm_game_buf mu_out,
                             bm_game_buf diag_out,
                             const bm_game_ce_params *params,
                             bm_game_info *info);

bm_status bm_gpu_game_replicator_f32(
    bm_gpu_game *ctx, bm_game_buf a_in, bm_game_buf x0_in, bm_game_buf b_in,
    bm_game_buf y0_in, bm_game_buf q1_in, bm_game_buf q2_in, bm_game_buf x_out,
    bm_game_buf y_out, bm_game_buf diag_out,
    const bm_game_replicator_params *params, bm_game_info *info);

bm_status bm_gpu_game_shapley_f32(bm_gpu_game *ctx, bm_game_buf data_in,
                                  bm_game_buf aux_in, bm_game_buf phi_out,
                                  bm_game_buf banzhaf_out, bm_game_buf diag_out,
                                  const bm_game_shapley_params *params,
                                  bm_game_info *info);

#ifdef __cplusplus
}
#endif

#endif
