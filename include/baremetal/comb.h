// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_COMB_H
#define BAREMETAL_COMB_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine combinatorial optimization engine across 10-core normal-mode
// ARM64 NEON CPU (+ optional Dual-SME2 bm_sme_sgemm), runtime-compiled Metal
// GPU (MTLMathModeSafe), and unified-memory concurrent GPU + CPU execution
// (BM_COMB_HETERO), with zero Apple compute framework dependencies:
//
//   1. Ballistic & Discrete Simulated Bifurcation QUBO / Ising optimizer
//      (bm_{cpu,gpu}_comb_sb_f32, + _encode): minimizes
//      E(s) = -0.5 * s^T J s - h^T s over s in {-1, +1}^N across R parallel
//      trajectories for T symplectic Euler steps inside one command buffer.
//
//   2. Multi-replica Parallel Tempering (Replica-Exchange MCMC) QUBO / Ising
//      optimizer (bm_{cpu,gpu}_comb_pt_f32, + _encode): runs R replicas across
//      a geometric inverse-temperature ladder beta_0 <= ... <= beta_{R-1} with
//      deterministic Philox-4x32-10 Metropolis single-spin sweeps, O(N)
//      incremental local-field updates, and alternating even/odd adjacent
//      replica-exchange swaps inside one command buffer.
//
//   3. Batched multi-start 2-Opt + optional Or-Opt1 Traveling Salesman (TSP)
//      local search (bm_{cpu,gpu}_comb_tsp_2opt_f32, + _encode): optimizes B
//      independent tours of N cities over 2D/3D Euclidean coordinates or an
//      explicit symmetric non-negative distance matrix inside one command
//      buffer.
//
//   4. Batched exact primal-dual Linear Sum Assignment (LAP) solver
//      (bm_{cpu,gpu}_comb_lap_f32, + _encode): solves B independent dense
//      N x N minimum-weight linear assignment problems exactly via Jonker-
//      Volgenant / Hungarian shortest augmenting paths, outputting optimal
//      permutations pi, dual potentials (u, v), and total costs satisfying
//      u_i + v_j <= C_ij and sum C_{i,pi(i)} == sum u_i + sum v_j.
//
//   5. Batched multi-restart ProbSAT / WalkSAT k-SAT solver
//      (bm_{cpu,gpu}_comb_sat_u32, + _encode): solves R parallel stochastic
//      local-search restarts over a CSR CNF formula using polynomial or
//      exponential break-count ProbSAT or WalkSAT/SKC with deterministic
//      Philox-4x32-10 RNG inside one command buffer.
//
//   6. Parallel Push-Relabel Maximum Flow / Minimum s-t Cut engine
//      (bm_{cpu,gpu}_comb_maxflow_f32, + _encode): computes exact maximum s-t
//      flow and minimum cut partitions on CSR directed capacitated graphs
//      (single or batched) using wavefront push-relabel + global BFS
//      relabeling + Phase-2 flow-conservation return inside one command buffer.
//
// Buffer and status semantics:
//   - BM_COMB_CPU and BM_COMB_HETERO require MTLStorageModeShared buffers and
//     reject MTLStorageModePrivate buffers with BM_ERR_ARG.
//   - BM_COMB_GPU, BM_COMB_AUTO, and all composable _encode APIs accept both
//     MTLStorageModeShared and MTLStorageModePrivate buffers.
//   - All _encode byte offsets must be multiples of 4; scratch is validated
//     and reserved before opening any compute encoder so a failed call leaves
//     the caller's command buffer untouched.
//   - Optional 16-byte summary_buf on _encode receives 4 float32 values:
//     {rms, peak, best_or_total, status_code} where status_code is 0.0f
//     (BM_OK), 1.0f (BM_ERR_NONFINITE), or 2.0f (BM_ERR_RANGE).
//   - Status priority on data validation: BM_ERR_NONFINITE strictly outranks
//     BM_ERR_RANGE across CPU, GPU, AUTO, HETERO, and _encode, regardless of
//     whether info is NULL.

#define BM_COMB_MAX_THREADS 16u
#define BM_COMB_MAX_BATCH 65536u
#define BM_COMB_SB_MAX_N 32768u
#define BM_COMB_PT_MAX_N 32768u
#define BM_COMB_TSP_MAX_N 8192u
#define BM_COMB_LAP_MAX_N 2048u
#define BM_COMB_SAT_MAX_VARS 65536u
#define BM_COMB_SAT_MAX_CLAUSES 1048576u
#define BM_COMB_SAT_MAX_NNZ 16777216u
#define BM_COMB_MF_MAX_VERTS 1048576u
#define BM_COMB_MF_MAX_EDGES 16777216u
#define BM_COMB_SUMMARY_FLOATS 4u

typedef enum bm_comb_mode {
    BM_COMB_AUTO = 0,
    BM_COMB_GPU = 1,
    BM_COMB_CPU = 2,
    BM_COMB_HETERO = 3
} bm_comb_mode;

typedef enum bm_comb_sb_variant {
    BM_COMB_SB_BALLISTIC = 0,
    BM_COMB_SB_DISCRETE = 1
} bm_comb_sb_variant;

typedef enum bm_comb_tsp_input_kind {
    BM_COMB_TSP_COORDS_2D = 0,
    BM_COMB_TSP_COORDS_3D = 1,
    BM_COMB_TSP_DIST_MAT = 2
} bm_comb_tsp_input_kind;

typedef enum bm_comb_sat_mode {
    BM_COMB_SAT_PROBSAT_POLY = 0,
    BM_COMB_SAT_PROBSAT_EXP = 1,
    BM_COMB_SAT_WALKSAT_SKC = 2
} bm_comb_sat_mode;

enum {
    // TSP: run Or-Opt 1-node relocation passes after 2-Opt convergence.
    BM_COMB_TSP_FLAG_OR_OPT1 = 1u << 0,
    // TSP: use first-improvement instead of best-improvement 2-Opt.
    BM_COMB_TSP_FLAG_FIRST_IMP = 1u << 1,
    // TSP: geom holds [batch][...] per-tour geometries instead of one shared.
    BM_COMB_TSP_FLAG_BATCHED_GEOM = 1u << 2
};

// Threads (0 = every performance core; > BM_COMB_MAX_THREADS -> BM_ERR_RANGE)
// and flags (must be 0). Passing NULL selects defaults.
typedef struct bm_comb_params {
    uint32_t threads;
    uint32_t flags;
} bm_comb_params;

// Synchronous diagnostics filled when info != NULL. Pass NULL in timed loops
// to avoid synchronous GPU timestamp waits.
typedef struct bm_comb_info {
    uint64_t gpu_items;
    uint64_t cpu_items;
    double gpu_ns;
    double output_rms;
    double output_peak;
    double best_value;
    uint32_t best_index;
    uint32_t converged_count;
} bm_comb_info;

// 1. Simulated Bifurcation descriptor.
//   - n:        spins in [1, BM_COMB_SB_MAX_N]
//   - replicas: parallel trajectories in [1, BM_COMB_MAX_BATCH]
//   - steps:    symplectic Euler steps in [1, 65536]
//   - variant:  bm_comb_sb_variant (ballistic or discrete)
//   - dt:       time step > 0 (0.0f selects default 1.0f)
//   - a0:       detuning ceiling > 0 (0.0f selects default 1.0f)
//   - c0:       coupling constant > 0 (0.0f auto-scales from J)
//   - seed:     deterministic Philox-4x32-10 seed
//   - flags:    0
typedef struct bm_comb_sb_desc {
    uint32_t n;
    uint32_t replicas;
    uint32_t steps;
    uint32_t variant;
    float dt;
    float a0;
    float c0;
    uint64_t seed;
    uint32_t flags;
} bm_comb_sb_desc;

// 2. Parallel Tempering descriptor.
//   - n:             spins in [1, BM_COMB_PT_MAX_N]
//   - replicas:      temperature ladder count in [1, BM_COMB_MAX_BATCH]
//   - sweeps:        full N-spin Metropolis sweeps in [1, 65536]
//   - swap_interval: sweeps between even/odd adjacent swaps (0 -> 1)
//   - beta_min:      hottest inverse temperature (> 0, finite)
//   - beta_max:      coldest inverse temperature (>= beta_min, finite)
//   - seed:          deterministic Philox-4x32-10 seed
//   - flags:         0
typedef struct bm_comb_pt_desc {
    uint32_t n;
    uint32_t replicas;
    uint32_t sweeps;
    uint32_t swap_interval;
    float beta_min;
    float beta_max;
    uint64_t seed;
    uint32_t flags;
} bm_comb_pt_desc;

// 3. Batched 2-Opt + Or-Opt1 TSP descriptor.
//   - n:          cities in [3, BM_COMB_TSP_MAX_N]
//   - batch:      independent tours in [1, BM_COMB_MAX_BATCH]
//   - max_iters:  maximum improving moves per tour (0 -> 4 * n)
//   - input_kind: bm_comb_tsp_input_kind (2D coords, 3D coords, or dist mat)
//   - seed:       deterministic Philox-4x32-10 seed (used when init_tours==NULL)
//   - flags:      bitwise OR of BM_COMB_TSP_FLAG_*
typedef struct bm_comb_tsp_desc {
    uint32_t n;
    uint32_t batch;
    uint32_t max_iters;
    uint32_t input_kind;
    uint64_t seed;
    uint32_t flags;
} bm_comb_tsp_desc;

// 4. Batched exact Linear Sum Assignment descriptor.
//   - n:     matrix order in [1, BM_COMB_LAP_MAX_N]
//   - batch: independent N x N instances in [1, BM_COMB_MAX_BATCH]
//   - flags: 0
typedef struct bm_comb_lap_desc {
    uint32_t n;
    uint32_t batch;
    uint32_t flags;
} bm_comb_lap_desc;

// 5. Batched ProbSAT / WalkSAT k-SAT descriptor.
//   - n_vars:    variables in [1, BM_COMB_SAT_MAX_VARS] (literals +-1..+-n_vars)
//   - n_clauses: clauses in [1, BM_COMB_SAT_MAX_CLAUSES]
//   - nnz:       total literal count == clause_ptr[n_clauses] in [n_clauses, BM_COMB_SAT_MAX_NNZ]
//   - replicas:  parallel restarts in [1, BM_COMB_MAX_BATCH]
//   - max_flips: maximum variable flips per restart (0 .. 10000000)
//   - mode:      bm_comb_sat_mode
//   - param_cb:  ProbSAT cb (> 0; 0 -> 2.3f poly / 2.06f exp) or WalkSAT noise in [0, 1]
//   - param_eps: ProbSAT poly eps (> 0; 0 -> 1.0f)
//   - seed:      deterministic Philox-4x32-10 seed
//   - flags:     0
typedef struct bm_comb_sat_desc {
    uint32_t n_vars;
    uint32_t n_clauses;
    uint32_t nnz;
    uint32_t replicas;
    uint32_t max_flips;
    uint32_t mode;
    float param_cb;
    float param_eps;
    uint64_t seed;
    uint32_t flags;
} bm_comb_sat_desc;

// 6. Parallel Push-Relabel Max-Flow / Min-Cut descriptor.
//   - n_verts:   vertices V per graph in [2, BM_COMB_MF_MAX_VERTS]
//   - n_edges:   directed edges E per graph in [0, BM_COMB_MF_MAX_EDGES]
//   - batch:     graphs sharing one CSR topology with [B][E] capacities in [1, BM_COMB_MAX_BATCH]
//   - source:    source vertex s in [0, V)
//   - sink:      sink vertex t in [0, V), sink != source
//   - max_waves: push-relabel wave cap (0 -> auto)
//   - flags:     0
typedef struct bm_comb_maxflow_desc {
    uint32_t n_verts;
    uint32_t n_edges;
    uint32_t batch;
    uint32_t source;
    uint32_t sink;
    uint32_t max_waves;
    uint32_t flags;
} bm_comb_maxflow_desc;

// ---------------------------------------------------------------------------
// Descriptor validation helpers
// ---------------------------------------------------------------------------

bm_status bm_comb_params_check(const bm_comb_params *params);
bm_status bm_comb_sb_desc_check(const bm_comb_sb_desc *desc);
bm_status bm_comb_pt_desc_check(const bm_comb_pt_desc *desc);
bm_status bm_comb_tsp_desc_check(const bm_comb_tsp_desc *desc);
bm_status bm_comb_lap_desc_check(const bm_comb_lap_desc *desc);
bm_status bm_comb_sat_desc_check(const bm_comb_sat_desc *desc);
bm_status bm_comb_maxflow_desc_check(const bm_comb_maxflow_desc *desc);

// ---------------------------------------------------------------------------
// CPU engine (10-core normal-mode ARM64 NEON + optional Dual-SME2 SGEMM)
// ---------------------------------------------------------------------------

// J: [n, n] row-major symmetric float32; h: [n] float32 or NULL.
// spins_out: [replicas, n] int8_t in {-1, +1}; energies_out: [replicas] float.
// best_spins_out: [n] int8_t or NULL; best_energy_out: float* or NULL.
bm_status bm_cpu_comb_sb_f32(const bm_comb_sb_desc *desc, const float *J,
                             const float *h, int8_t *spins_out,
                             float *energies_out, int8_t *best_spins_out,
                             float *best_energy_out,
                             const bm_comb_params *params, bm_comb_info *info);

// J: [n, n] symmetric float32; h: [n] float32 or NULL;
// init_spins: [replicas, n] int8_t in {-1, +1} or NULL (Philox random init).
// Outputs are ordered by temperature slot 0 .. replicas - 1 (hottest to coldest):
// spins_out: [replicas, n] int8_t; energies_out: [replicas] float;
// mean_energies_out: [replicas] float or NULL (sweep-averaged energy per beta);
// best_spins_out: [n] int8_t or NULL; best_energy_out: float* or NULL.
bm_status bm_cpu_comb_pt_f32(const bm_comb_pt_desc *desc, const float *J,
                             const float *h, const int8_t *init_spins,
                             int8_t *spins_out, float *energies_out,
                             float *mean_energies_out, int8_t *best_spins_out,
                             float *best_energy_out,
                             const bm_comb_params *params, bm_comb_info *info);

// geom: [N, 2], [N, 3], or [N, N] float32 (or batch * that with BATCHED_GEOM).
// init_tours: [batch, N] uint32_t permutations of [0, N) or NULL (Philox init).
// tours_out: [batch, N] uint32_t; lengths_out: [batch] float;
// converged_out: [batch] uint32_t or NULL; iters_out: [batch] uint32_t or NULL.
bm_status bm_cpu_comb_tsp_2opt_f32(const bm_comb_tsp_desc *desc,
                                   const float *geom,
                                   const uint32_t *init_tours,
                                   uint32_t *tours_out, float *lengths_out,
                                   uint32_t *converged_out,
                                   uint32_t *iters_out,
                                   const bm_comb_params *params,
                                   bm_comb_info *info);

// cost: [batch, n, n] row-major float32.
// assign_out: [batch, n] uint32_t optimal column per row;
// u_out: [batch, n] float or NULL; v_out: [batch, n] float or NULL;
// total_cost_out: [batch] float.
bm_status bm_cpu_comb_lap_f32(const bm_comb_lap_desc *desc, const float *cost,
                              uint32_t *assign_out, float *u_out, float *v_out,
                              float *total_cost_out,
                              const bm_comb_params *params, bm_comb_info *info);

// clause_ptr: [n_clauses + 1] uint32_t (starts at 0, ends at nnz, strictly ascending).
// clause_lits: [nnz] int32_t signed DIMACS literals in [-n_vars, -1] U [1, n_vars].
// assign_out: [replicas, n_vars] uint8_t in {0, 1}; unsat_out: [replicas] uint32_t;
// flips_out: [replicas] uint32_t or NULL; best_assign_out: [n_vars] uint8_t or NULL;
// best_unsat_out: uint32_t* or NULL.
bm_status bm_cpu_comb_sat_u32(const bm_comb_sat_desc *desc,
                              const uint32_t *clause_ptr,
                              const int32_t *clause_lits, uint8_t *assign_out,
                              uint32_t *unsat_out, uint32_t *flips_out,
                              uint8_t *best_assign_out,
                              uint32_t *best_unsat_out,
                              const bm_comb_params *params, bm_comb_info *info);

// row_ptr: [n_verts + 1] uint32_t; col_idx: [n_edges] uint32_t (< n_verts);
// cap: [batch, n_edges] non-negative finite float32.
// flow_out: [batch, n_edges] float; max_flow_out: [batch] float;
// cut_mask_out: [batch, n_verts] uint8_t or NULL (1 in S-side, 0 in T-side).
bm_status bm_cpu_comb_maxflow_f32(const bm_comb_maxflow_desc *desc,
                                  const uint32_t *row_ptr,
                                  const uint32_t *col_idx, const float *cap,
                                  float *flow_out, float *max_flow_out,
                                  uint8_t *cut_mask_out,
                                  const bm_comb_params *params,
                                  bm_comb_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and whole-machine HETERO engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
// id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_comb bm_gpu_comb;

bm_status bm_gpu_comb_create(void *device, void *queue, bm_comb_mode mode,
                             bm_gpu_comb **out, char *message,
                             size_t message_size);
void bm_gpu_comb_free(bm_gpu_comb *ctx);

// Fixes the GPU fraction of BM_COMB_HETERO calls at gpu_frac in (0, 1), or
// restores adaptive warm-clock calibration when gpu_frac == 0.0f.
bm_status bm_gpu_comb_set_split(bm_gpu_comb *ctx, float gpu_frac);

// Synchronous GPU / AUTO / CPU / HETERO entry points (buffers at offset 0).
bm_status bm_gpu_comb_sb_f32(bm_gpu_comb *ctx, const bm_comb_sb_desc *desc,
                             void *J_buf, void *h_buf, void *spins_out_buf,
                             void *energies_out_buf, void *best_spins_out_buf,
                             void *best_energy_out_buf,
                             const bm_comb_params *params, bm_comb_info *info);

bm_status bm_gpu_comb_pt_f32(bm_gpu_comb *ctx, const bm_comb_pt_desc *desc,
                             void *J_buf, void *h_buf, void *init_spins_buf,
                             void *spins_out_buf, void *energies_out_buf,
                             void *mean_energies_out_buf,
                             void *best_spins_out_buf,
                             void *best_energy_out_buf,
                             const bm_comb_params *params, bm_comb_info *info);

bm_status bm_gpu_comb_tsp_2opt_f32(bm_gpu_comb *ctx,
                                   const bm_comb_tsp_desc *desc, void *geom_buf,
                                   void *init_tours_buf, void *tours_out_buf,
                                   void *lengths_out_buf,
                                   void *converged_out_buf, void *iters_out_buf,
                                   const bm_comb_params *params,
                                   bm_comb_info *info);

bm_status bm_gpu_comb_lap_f32(bm_gpu_comb *ctx, const bm_comb_lap_desc *desc,
                              void *cost_buf, void *assign_out_buf,
                              void *u_out_buf, void *v_out_buf,
                              void *total_cost_out_buf,
                              const bm_comb_params *params, bm_comb_info *info);

bm_status bm_gpu_comb_sat_u32(bm_gpu_comb *ctx, const bm_comb_sat_desc *desc,
                              void *clause_ptr_buf, void *clause_lits_buf,
                              void *assign_out_buf, void *unsat_out_buf,
                              void *flips_out_buf, void *best_assign_out_buf,
                              void *best_unsat_out_buf,
                              const bm_comb_params *params, bm_comb_info *info);

bm_status bm_gpu_comb_maxflow_f32(bm_gpu_comb *ctx,
                                  const bm_comb_maxflow_desc *desc,
                                  void *row_ptr_buf, void *col_idx_buf,
                                  void *cap_buf, void *flow_out_buf,
                                  void *max_flow_out_buf,
                                  void *cut_mask_out_buf,
                                  const bm_comb_params *params,
                                  bm_comb_info *info);

// Single-command-buffer composable encoders. Never wait and never install
// completion handlers; temporary scratch is recycled via per-slot
// MTLSharedEvent and reserved before opening any compute encoder. Every byte
// offset must be a multiple of 4. summary_buf (16 bytes, may be NULL) writes
// {rms, peak, best_or_total, status_code}.
bm_status bm_gpu_comb_sb_f32_encode(
    bm_gpu_comb *ctx, void *cb, const bm_comb_sb_desc *desc, void *J_buf,
    size_t J_off, void *h_buf, size_t h_off, void *spins_out_buf,
    size_t spins_out_off, void *energies_out_buf, size_t energies_out_off,
    void *best_spins_out_buf, size_t best_spins_out_off,
    void *best_energy_out_buf, size_t best_energy_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_comb_pt_f32_encode(
    bm_gpu_comb *ctx, void *cb, const bm_comb_pt_desc *desc, void *J_buf,
    size_t J_off, void *h_buf, size_t h_off, void *init_spins_buf,
    size_t init_spins_off, void *spins_out_buf, size_t spins_out_off,
    void *energies_out_buf, size_t energies_out_off,
    void *mean_energies_out_buf, size_t mean_energies_out_off,
    void *best_spins_out_buf, size_t best_spins_out_off,
    void *best_energy_out_buf, size_t best_energy_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_comb_tsp_2opt_f32_encode(
    bm_gpu_comb *ctx, void *cb, const bm_comb_tsp_desc *desc, void *geom_buf,
    size_t geom_off, void *init_tours_buf, size_t init_tours_off,
    void *tours_out_buf, size_t tours_out_off, void *lengths_out_buf,
    size_t lengths_out_off, void *converged_out_buf, size_t converged_out_off,
    void *iters_out_buf, size_t iters_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_comb_lap_f32_encode(
    bm_gpu_comb *ctx, void *cb, const bm_comb_lap_desc *desc, void *cost_buf,
    size_t cost_off, void *assign_out_buf, size_t assign_out_off,
    void *u_out_buf, size_t u_out_off, void *v_out_buf, size_t v_out_off,
    void *total_cost_out_buf, size_t total_cost_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_comb_sat_u32_encode(
    bm_gpu_comb *ctx, void *cb, const bm_comb_sat_desc *desc,
    void *clause_ptr_buf, size_t clause_ptr_off, void *clause_lits_buf,
    size_t clause_lits_off, void *assign_out_buf, size_t assign_out_off,
    void *unsat_out_buf, size_t unsat_out_off, void *flips_out_buf,
    size_t flips_out_off, void *best_assign_out_buf, size_t best_assign_out_off,
    void *best_unsat_out_buf, size_t best_unsat_out_off, void *summary_buf,
    size_t summary_off);

bm_status bm_gpu_comb_maxflow_f32_encode(
    bm_gpu_comb *ctx, void *cb, const bm_comb_maxflow_desc *desc,
    void *row_ptr_buf, size_t row_ptr_off, void *col_idx_buf,
    size_t col_idx_off, void *cap_buf, size_t cap_off, void *flow_out_buf,
    size_t flow_out_off, void *max_flow_out_buf, size_t max_flow_out_off,
    void *cut_mask_out_buf, size_t cut_mask_out_off, void *summary_buf,
    size_t summary_off);

#ifdef __cplusplus
}
#endif

#endif
