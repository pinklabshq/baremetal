// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_PHYLO_H
#define BAREMETAL_PHYLO_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal computational phylogenetics and evolutionary
// inference engine across 10-core pure normal-mode ARM64 NEON CPU
// (src/cpu_phylo.c), 20-core runtime-compiled Metal GPU (src/gpu_phylo.m,
// MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution, with zero Apple compute framework dependencies:
//   1. Continuous-Time Markov Substitution Transition Matrices P(t) = exp(Q t)
//      and analytic branch-length derivatives P'(t) = r Q P(t),
//      P''(t) = r^2 Q^2 P(t) across 4-state DNA (JC69, HKY85, GTR) and
//      20-state Amino-Acid (LG, WAG, REV20) models via similarity-symmetrized
//      eigendecomposition and scaling-and-squaring Pade fallback for
//      non-reversible generators.
//   2. BEAGLE-class single-command-buffer Felsenstein pruning site
//      log-likelihoods with Sethi-Ullman O(log N) stack scheduling and exact
//      per-node per-site power-of-two exponent rescaling (immune to underflow
//      on 4096-taxa deep trees).
//   3. Parallel analytical branch-length derivatives (dL/dt_e, d^2L/dt_e^2),
//      all 2*(N_taxa - 3) Nearest-Neighbor Interchange (NNI) topology move
//      scoring, and safeguarded monotonic Newton-Raphson branch-length
//      optimization.
//   4. Whole-machine bit-packed DNA all-pairs evolutionary distance matrices
//      (p-distance, Jukes-Cantor JC69, Kimura 2-parameter K2P) with gap
//      masking and saturation clamping.
//   5. Exact Saitou-Nei Neighbor-Joining (NJ) and UPGMA distance-tree
//      reconstruction with deterministic canonical tie-breaking.
//   6. Batched diploid multi-locus Wright-Fisher population-genetics
//      simulation (selection, dominance, bidirectional mutation, migration)
//      and Kingman coalescent simulation driven by bit-reproducible
//      counter-based Philox-4x32-10 PRNG and exact BINS/BTRS binomial draws.
//
// DNA / Amino-Acid site encoding conventions:
//   - DNA (n_states == 4): 4-bit IUPAC bitmask in [1, 15] where bit 0 = A,
//     bit 1 = C, bit 2 = G, bit 3 = T, and 15 = N / gap / fully ambiguous
//     (0 is rejected with BM_ERR_RANGE).
//   - Amino Acid (n_states == 20): state index 0..19 for the 20 standard
//     amino acids, and 20..255 for X / gap / fully ambiguous.
//   - tip_states arrays are stored in taxon-major [n_taxa, n_sites] uint8_t
//     order.

#define BM_PHYLO_MAX_THREADS 16u
#define BM_PHYLO_MAX_STATES 20u
#define BM_PHYLO_MAX_RATES 16u
#define BM_PHYLO_MAX_TAXA 8192u
#define BM_PHYLO_MAX_TREE_TAXA 4096u
#define BM_PHYLO_MAX_DEMES 16u
#define BM_PHYLO_MAX_SFS_BINS 1024u
#define BM_PHYLO_MAX_NR_ITERS 8u
#define BM_PHYLO_SUMMARY_WORDS 8u

// Distance correction model for pairwise DNA evolutionary distances.
typedef enum bm_phylo_dist_model {
    BM_PHYLO_DIST_P = 0,
    BM_PHYLO_DIST_JC69 = 1,
    BM_PHYLO_DIST_K2P = 2
} bm_phylo_dist_model;

// Execution placement for bm_gpu_phylo.
typedef enum bm_phylo_mode {
    BM_PHYLO_AUTO = 0,
    BM_PHYLO_GPU = 1,
    BM_PHYLO_CPU = 2,
    BM_PHYLO_HETERO = 3
} bm_phylo_mode;

// Metal buffer handle + 4-byte-aligned byte offset. buf == NULL leaves an
// optional buffer omitted.
typedef struct bm_phylo_buf {
    void *buf;
    size_t off;
} bm_phylo_buf;

// Bit-packed DNA sequence storage format for pairwise distance computation.
//   - BM_PHYLO_PACK_PLANAR: [n_taxa, 3, ceil(n_sites / 32)] uint32_t words
//     with plane 0 = purine/pyrimidine (hi: A/G=0, C/T=1),
//     plane 1 = within-class bit (lo: A/C=0, G/T=1),
//     plane 2 = valid mask (A/C/G/T=1, gap/ambiguous=0).
//   - BM_PHYLO_PACK_4BIT: [n_taxa, ceil(n_sites / 8)] uint32_t words storing
//     8 4-bit IUPAC nibbles per word (1=A, 2=C, 4=G, 8=T, any other = gap).
typedef enum bm_phylo_pack_fmt {
    BM_PHYLO_PACK_PLANAR = 0,
    BM_PHYLO_PACK_4BIT = 1
} bm_phylo_pack_fmt;

// Distance-matrix phylogenetic tree reconstruction method.
typedef enum bm_phylo_tree_method {
    BM_PHYLO_TREE_NJ = 0,
    BM_PHYLO_TREE_UPGMA = 1
} bm_phylo_tree_method;

// Flag for bm_phylo_nj_params: clamp negative NJ branch lengths to 0.0f.
#define BM_PHYLO_NJ_FLAG_CLAMP_NEG 1u

// One internal binary merge in postorder traversal (24 bytes).
typedef struct bm_phylo_postorder_op {
    uint32_t parent;     // internal node id in [n_taxa, 2 * n_taxa - 2]
    uint32_t left;       // child node id in [0, 2 * n_taxa - 2]
    uint32_t right;      // child node id in [0, 2 * n_taxa - 2]
    uint32_t left_edge;  // branch / P-matrix index in [0, n_branches - 1]
    uint32_t right_edge; // branch / P-matrix index in [0, n_branches - 1]
    uint32_t reserved;   // must be 0
} bm_phylo_postorder_op;

// Describes one unrooted internal edge (u, v) and its four incident subtrees
// ((a, b), (c, d)) for NNI move 0 ((a, c), (b, d)) and move 1 ((a, d), (c, b))
// (32 bytes).
typedef struct bm_phylo_nni_edge {
    uint32_t node_u;
    uint32_t node_v;
    uint32_t child_a;
    uint32_t child_b;
    uint32_t child_c;
    uint32_t child_d;
    uint32_t edge_id;
    uint32_t edge_id2; // right root edge when merged across root, else UINT32_MAX
} bm_phylo_nni_edge;

// One internal binary merge emitted by Neighbor-Joining or UPGMA (24 bytes).
typedef struct bm_phylo_nj_merge {
    uint32_t parent;   // internal node id: n_taxa + step (step in 0..n_taxa-2)
    uint32_t left;     // left child cluster id
    uint32_t right;    // right child cluster id
    float left_len;    // branch length parent -> left
    float right_len;   // branch length parent -> right
    float height;      // cluster height (UPGMA) or merged pair distance (NJ)
} bm_phylo_nj_merge;

// 1. Batched substitution transition probability matrix parameters.
typedef struct bm_phylo_trans_params {
    uint32_t n_states;   // 4 (DNA) or 20 (AA)
    uint32_t n_branches; // E >= 1
    uint32_t n_rates;    // C in [1, BM_PHYLO_MAX_RATES]
    uint32_t threads;    // 0 = auto, <= BM_PHYLO_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_phylo_trans_params;

// 2. Felsenstein pruning site log-likelihood parameters.
typedef struct bm_phylo_felsenstein_params {
    uint32_t n_taxa;     // in [2, BM_PHYLO_MAX_TREE_TAXA]
    uint32_t n_branches; // >= 2 * (n_taxa - 1)
    uint32_t n_sites;    // >= 1 alignment patterns
    uint32_t n_rates;    // C in [1, BM_PHYLO_MAX_RATES]
    uint32_t n_states;   // 4 (DNA) or 20 (AA)
    uint32_t threads;    // 0 = auto, <= BM_PHYLO_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_phylo_felsenstein_params;

// 3. Parallel branch-length derivative, Newton-Raphson & NNI scoring params.
typedef struct bm_phylo_nni_params {
    uint32_t n_taxa;      // in [4, BM_PHYLO_MAX_TREE_TAXA]
    uint32_t n_branches;  // >= 2 * (n_taxa - 1)
    uint32_t n_sites;     // >= 1 alignment patterns
    uint32_t n_rates;     // C in [1, BM_PHYLO_MAX_RATES]
    uint32_t n_states;    // 4 (DNA) or 20 (AA)
    uint32_t n_nr_iters;  // Newton-Raphson passes in [0, BM_PHYLO_MAX_NR_ITERS]
    float min_branch_len; // > 0 (0 -> 1e-6f)
    float max_branch_len; // > min_branch_len (0 -> 10.0f)
    uint32_t threads;     // 0 = auto, <= BM_PHYLO_MAX_THREADS
    uint32_t flags;       // must be 0
} bm_phylo_nni_params;

// 4. Bit-packed pairwise evolutionary distance matrix parameters.
typedef struct bm_phylo_dist_params {
    uint32_t n_taxa;           // in [2, BM_PHYLO_MAX_TAXA]
    uint32_t n_sites;          // in [1, 1048576]
    bm_phylo_dist_model model; // P, JC69, or K2P
    bm_phylo_pack_fmt pack_fmt;// PLANAR or 4BIT
    float max_dist;            // > 0 saturation clamp (0 -> 10.0f)
    uint32_t threads;          // 0 = auto, <= BM_PHYLO_MAX_THREADS
    uint32_t flags;            // must be 0
} bm_phylo_dist_params;

// 5. Neighbor-Joining / UPGMA distance-tree reconstruction parameters.
typedef struct bm_phylo_nj_params {
    uint32_t n_taxa;             // in [3, BM_PHYLO_MAX_TREE_TAXA]
    bm_phylo_tree_method method; // NJ or UPGMA
    uint32_t threads;            // 0 = auto, <= BM_PHYLO_MAX_THREADS
    uint32_t flags;              // 0 or BM_PHYLO_NJ_FLAG_CLAMP_NEG
} bm_phylo_nj_params;

// 6. Batched diploid Wright-Fisher population-genetics simulator parameters.
// Fitnesses follow Kimura's diploid convention: w_AA = 1 + 2*s,
// w_Aa = 1 + 2*h*s, w_aa = 1 (additive h = 0.5 gives Kimura 4*N_e*s).
typedef struct bm_phylo_wf_params {
    uint32_t n_loci;     // B >= 1 independent loci / populations
    uint32_t n_gens;     // G >= 1 generations
    uint32_t n_demes;    // D in [1, BM_PHYLO_MAX_DEMES]
    uint32_t n_e;        // diploid effective population size N_e >= 1
    float sel_s;         // selection coefficient (1 + 2*s > 0, 1 + 2*h*s > 0)
    float dom_h;         // dominance coefficient (additive = 0.5f)
    float mut_u;         // forward mutation rate mu (A -> a) in [0, 1]
    float mut_v;         // backward mutation rate nu (a -> A) in [0, 1]
    uint32_t n_sfs_bins; // in [0, BM_PHYLO_MAX_SFS_BINS]
    uint64_t seed;       // deterministic Philox-4x32-10 seed
    uint32_t threads;    // 0 = auto, <= BM_PHYLO_MAX_THREADS
    uint32_t flags;      // must be 0
} bm_phylo_wf_params;

// Optional execution diagnostics populated when info != NULL. Pass NULL inside
// timed loops to avoid timestamp readback overhead.
typedef struct bm_phylo_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t aux_count;
    double total_value;
    double aux_value;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_phylo_info;

// ---------------------------------------------------------------------------
// Pure Evolutionary Model Constructors, Packing Helpers & Validators
// ---------------------------------------------------------------------------

// Builds 4x4 Jukes-Cantor (JC69) generator Q with off-diagonal rate mu > 0
// (pass mu = 1/3 for normalized mean rate 1.0) and uniform pi = 0.25.
bm_status bm_phylo_rate_matrix_jc69(float mu, float *q_out, float *pi_out);

// Builds 4x4 HKY85 generator Q in (A, C, G, T) order for transition/transversion
// ratio kappa > 0 and stationary frequencies pi[4] (> 0, sum == 1). When
// normalize != 0, scales Q so -sum_i pi_i Q_ii = 1.
bm_status bm_phylo_rate_matrix_hky85(float kappa, const float pi[4],
                                     int normalize, float *q_out);

// Builds 4x4 GTR generator Q from 6 symmetric exchangeabilities
// {AC, AG, AT, CG, CT, GT} >= 0 and stationary frequencies pi[4].
bm_status bm_phylo_rate_matrix_gtr(const float rates6[6], const float pi[4],
                                   int normalize, float *q_out);

// Builds 20x20 general time-reversible Amino-Acid generator Q from 190
// strict upper-triangular symmetric exchangeabilities (row-major i < j) and
// stationary frequencies pi[20].
bm_status bm_phylo_rate_matrix_rev20(const float exchange190[190],
                                     const float pi[20], int normalize,
                                     float *q_out);

// Computes n_cats equal-weight Yang (1994) discrete Gamma rate categories for
// shape alpha > 0, normalized to mean 1.0, writing rates_out[n_cats] and
// optional weights_out[n_cats].
bm_status bm_phylo_discrete_gamma_rates(float alpha, uint32_t n_cats,
                                        float *rates_out, float *weights_out);

// Packs [n_taxa, n_sites] 4-bit IUPAC DNA states (1=A, 2=C, 4=G, 8=T,
// other=gap) into BM_PHYLO_PACK_PLANAR ([n_taxa, 3, ceil(n_sites/32)] uint32)
// or BM_PHYLO_PACK_4BIT ([n_taxa, ceil(n_sites/8)] uint32).
bm_status bm_phylo_pack_dna_planar(const uint8_t *states, uint32_t n_taxa,
                                   uint32_t n_sites, uint32_t *packed_out);
bm_status bm_phylo_pack_dna_4bit(const uint8_t *states, uint32_t n_taxa,
                                 uint32_t n_sites, uint32_t *packed_out);

// Converts NJ/UPGMA merge records ([n_taxa - 1]) into postorder Felsenstein
// ops ([n_taxa - 1]) and branch lengths ([2 * (n_taxa - 1)]).
bm_status bm_phylo_nj_to_postorder(const bm_phylo_nj_merge *merges,
                                   uint32_t n_taxa,
                                   bm_phylo_postorder_op *ops_out,
                                   float *branch_lens_out);

// Computes exact all-pairs patristic distance matrix ([n_taxa, n_taxa]) from
// NJ/UPGMA merge records.
bm_status bm_phylo_patristic_dist_f32(const bm_phylo_nj_merge *merges,
                                      uint32_t n_taxa, float *patristic_out);

// Simulates n_reps independent Kingman coalescent genealogies for n_samples
// lineages under diploid effective size n_e using Philox-4x32-10, outputting
// time to MRCA (tmrca_out) and total tree branch length (tree_len_out).
bm_status bm_phylo_kingman_coalescent_f32(uint32_t n_samples, uint32_t n_reps,
                                          float n_e, uint64_t seed,
                                          float *tmrca_out,
                                          float *tree_len_out);

bm_status bm_phylo_trans_params_check(const bm_phylo_trans_params *p);
bm_status bm_phylo_felsenstein_params_check(const bm_phylo_felsenstein_params *p);
bm_status bm_phylo_nni_params_check(const bm_phylo_nni_params *p);
bm_status bm_phylo_dist_params_check(const bm_phylo_dist_params *p);
bm_status bm_phylo_nj_params_check(const bm_phylo_nj_params *p);
bm_status bm_phylo_wf_params_check(const bm_phylo_wf_params *p);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs.
// ---------------------------------------------------------------------------

bm_status bm_cpu_phylo_trans_probs_f32(const float *q_mat, const float *pi,
                                       const float *branch_lens,
                                       const float *rate_cats, float *p_out,
                                       float *dp_out, float *d2p_out,
                                       const bm_phylo_trans_params *params,
                                       bm_phylo_info *info);

bm_status bm_cpu_phylo_felsenstein_f32(
    const bm_phylo_postorder_op *ops, const uint8_t *tip_states,
    const float *site_weights, const float *trans_probs, const float *pi,
    const float *rate_weights, float *site_logl_out, double *total_logl_out,
    const bm_phylo_felsenstein_params *params, bm_phylo_info *info);

bm_status bm_cpu_phylo_nni_score_f32(
    const bm_phylo_postorder_op *ops, const uint8_t *tip_states,
    const float *site_weights, const float *q_mat, const float *pi,
    const float *branch_lens, const float *rate_cats, const float *rate_weights,
    float *grad_out, float *hess_out, float *nni_delta_out,
    float *opt_branch_lens_out, bm_phylo_nni_edge *nni_edges_out,
    double *base_logl_out, const bm_phylo_nni_params *params,
    bm_phylo_info *info);

bm_status bm_cpu_phylo_dist_matrix_f32(const uint32_t *packed_seq,
                                       float *dist_out,
                                       const bm_phylo_dist_params *params,
                                       bm_phylo_info *info);

bm_status bm_cpu_phylo_neighbor_join_f32(const float *dist_mat,
                                         bm_phylo_nj_merge *merges_out,
                                         const bm_phylo_nj_params *params,
                                         bm_phylo_info *info);

bm_status bm_cpu_phylo_wf_sim_f32(const float *init_freq, const float *mig_mat,
                                  float *final_freq_out, float *het_traj_out,
                                  uint32_t *sfs_out, float *traj_out,
                                  double *fix_prob_out,
                                  const bm_phylo_wf_params *params,
                                  bm_phylo_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Phylo Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_phylo bm_gpu_phylo;

bm_status bm_gpu_phylo_create(void *device, void *queue, bm_phylo_mode mode,
                              bm_gpu_phylo **out, char *message,
                              size_t message_size);
void bm_gpu_phylo_free(bm_gpu_phylo *ctx);

// Overrides GPU fraction in (0.0f, 1.0f) for BM_PHYLO_HETERO splits, or
// restores adaptive shape-keyed calibration when gpu_frac == 0.0f. Non-finite
// values return BM_ERR_NONFINITE; values outside [0.0f, 1.0f) return
// BM_ERR_RANGE.
bm_status bm_gpu_phylo_set_split(bm_gpu_phylo *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// byte offsets (off = 4 supported on every buffer slot, guarded against 32-bit
// offset wraparound). Pre-allocate ALL scratch (enforcing UINT32_MAX per-buffer
// and 4 GiB total caps) and validate ALL bounds, full M x M and M x N overlaps,
// and exact PSO threadgroup / simdgroup limits BEFORE opening any compute
// encoder on cb. Recycle scratch via a per-slot MTLSharedEvent pool with zero
// completion handlers.
//
// Optional summary buffer (BM_PHYLO_SUMMARY_WORDS 32-bit words = 32 bytes):
//   words[0..2] (float):    operation metrics (total / aux / peak or RMS)
//   words[3]    (float):    status code: 0.0f = BM_OK,
//                           1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE
//   words[4]    (uint32_t): exact count (branches, sites, merges, loci)
//   words[5]    (uint32_t): raw status bitmask (1 = NONFINITE, 2 = RANGE)
//   words[6..7] (uint32_t): auxiliary / reserved (0)

bm_status bm_gpu_phylo_trans_probs_f32_encode(
    bm_gpu_phylo *ctx, void *cb, bm_phylo_buf q_mat, bm_phylo_buf pi,
    bm_phylo_buf branch_lens, bm_phylo_buf rate_cats, bm_phylo_buf p_out,
    bm_phylo_buf dp_out, bm_phylo_buf d2p_out, bm_phylo_buf summary,
    const bm_phylo_trans_params *params);

bm_status bm_gpu_phylo_felsenstein_f32_encode(
    bm_gpu_phylo *ctx, void *cb, bm_phylo_buf ops, bm_phylo_buf tip_states,
    bm_phylo_buf site_weights, bm_phylo_buf trans_probs, bm_phylo_buf pi,
    bm_phylo_buf rate_weights, bm_phylo_buf site_logl_out, bm_phylo_buf summary,
    const bm_phylo_felsenstein_params *params);

bm_status bm_gpu_phylo_nni_score_f32_encode(
    bm_gpu_phylo *ctx, void *cb, bm_phylo_buf ops, bm_phylo_buf tip_states,
    bm_phylo_buf site_weights, bm_phylo_buf q_mat, bm_phylo_buf pi,
    bm_phylo_buf branch_lens, bm_phylo_buf rate_cats, bm_phylo_buf rate_weights,
    bm_phylo_buf grad_out, bm_phylo_buf hess_out, bm_phylo_buf nni_delta_out,
    bm_phylo_buf opt_branch_lens_out, bm_phylo_buf nni_edges_out,
    bm_phylo_buf summary, const bm_phylo_nni_params *params);

bm_status bm_gpu_phylo_dist_matrix_f32_encode(
    bm_gpu_phylo *ctx, void *cb, bm_phylo_buf packed_seq, bm_phylo_buf dist_out,
    bm_phylo_buf summary, const bm_phylo_dist_params *params);

bm_status bm_gpu_phylo_neighbor_join_f32_encode(
    bm_gpu_phylo *ctx, void *cb, bm_phylo_buf dist_mat, bm_phylo_buf merges_out,
    bm_phylo_buf summary, const bm_phylo_nj_params *params);

bm_status bm_gpu_phylo_wf_sim_f32_encode(
    bm_gpu_phylo *ctx, void *cb, bm_phylo_buf init_freq, bm_phylo_buf mig_mat,
    bm_phylo_buf final_freq_out, bm_phylo_buf het_traj_out,
    bm_phylo_buf sfs_out, bm_phylo_buf traj_out, bm_phylo_buf summary,
    const bm_phylo_wf_params *params);

// Synchronous operations honoring ctx's configured bm_phylo_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active
// buffer slot under BM_PHYLO_CPU and BM_PHYLO_HETERO with BM_ERR_ARG; accept
// MTLStorageModePrivate cleanly under BM_PHYLO_GPU and BM_PHYLO_AUTO (routing
// directly to GPU even for 1-item inputs). Safe for concurrent callers sharing
// ctx.

bm_status bm_gpu_phylo_trans_probs_f32(
    bm_gpu_phylo *ctx, bm_phylo_buf q_mat, bm_phylo_buf pi,
    bm_phylo_buf branch_lens, bm_phylo_buf rate_cats, bm_phylo_buf p_out,
    bm_phylo_buf dp_out, bm_phylo_buf d2p_out,
    const bm_phylo_trans_params *params, bm_phylo_info *info);

bm_status bm_gpu_phylo_felsenstein_f32(
    bm_gpu_phylo *ctx, bm_phylo_buf ops, bm_phylo_buf tip_states,
    bm_phylo_buf site_weights, bm_phylo_buf trans_probs, bm_phylo_buf pi,
    bm_phylo_buf rate_weights, bm_phylo_buf site_logl_out,
    double *total_logl_out, const bm_phylo_felsenstein_params *params,
    bm_phylo_info *info);

bm_status bm_gpu_phylo_nni_score_f32(
    bm_gpu_phylo *ctx, bm_phylo_buf ops, bm_phylo_buf tip_states,
    bm_phylo_buf site_weights, bm_phylo_buf q_mat, bm_phylo_buf pi,
    bm_phylo_buf branch_lens, bm_phylo_buf rate_cats, bm_phylo_buf rate_weights,
    bm_phylo_buf grad_out, bm_phylo_buf hess_out, bm_phylo_buf nni_delta_out,
    bm_phylo_buf opt_branch_lens_out, bm_phylo_buf nni_edges_out,
    double *base_logl_out, const bm_phylo_nni_params *params,
    bm_phylo_info *info);

bm_status bm_gpu_phylo_dist_matrix_f32(bm_gpu_phylo *ctx,
                                       bm_phylo_buf packed_seq,
                                       bm_phylo_buf dist_out,
                                       const bm_phylo_dist_params *params,
                                       bm_phylo_info *info);

bm_status bm_gpu_phylo_neighbor_join_f32(bm_gpu_phylo *ctx,
                                         bm_phylo_buf dist_mat,
                                         bm_phylo_buf merges_out,
                                         const bm_phylo_nj_params *params,
                                         bm_phylo_info *info);

bm_status bm_gpu_phylo_wf_sim_f32(bm_gpu_phylo *ctx, bm_phylo_buf init_freq,
                                  bm_phylo_buf mig_mat,
                                  bm_phylo_buf final_freq_out,
                                  bm_phylo_buf het_traj_out,
                                  bm_phylo_buf sfs_out, bm_phylo_buf traj_out,
                                  double *fix_prob_out,
                                  const bm_phylo_wf_params *params,
                                  bm_phylo_info *info);

#ifdef __cplusplus
}
#endif

#endif
