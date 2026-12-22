// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_NEURO_H
#define BAREMETAL_NEURO_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine baremetal computational neuroscience engine across 10-core
// pure normal-mode ARM64 NEON CPU (with baremetal SME2 GEMM acceleration where
// present), runtime-compiled Metal GPU (MTLMathModeSafe), and unified-memory
// concurrent execution (BM_NEURO_HETERO), with zero Apple compute framework
// dependencies:
//
//   1. Biophysical Conductance-Based Hodgkin-Huxley & Adaptive Exponential
//      Integrate-and-Fire (AdEx) Spiking Neural Network Stepper
//      (bm_{cpu,gpu}_neuro_snn_step_f32):
//      Advances N conductance-based neurons coupled through a sparse CSR
//      synaptic connectome over T timesteps using singularity-safe Rush-Larsen
//      exponential-Euler integration, upward threshold detection, refractory
//      countdowns, event-driven synaptic scatter, spike counts, and optional
//      bit-packed spike trains.
//
//   2. Batched Multi-Compartment Dendritic Cable Equation Solver via Exact
//      Branched-Tree Hines Algorithm (bm_{cpu,gpu}_neuro_hines_f32):
//      Solves B independent multi-compartment branched dendritic trees (each
//      with C compartments and topological parent[i] < i, parent[0] = -1) over
//      T Backward-Euler or staggered Crank-Nicolson steps in exact O(B * C * T)
//      time with zero fill-in via leaf-to-root Gaussian elimination and
//      root-to-leaf back-substitution.
//
//   3. Pair-Based STDP Plasticity & Tsodyks-Markram Short-Term Synaptic
//      Dynamics (bm_{cpu,gpu}_neuro_stdp_f32):
//      Updates E sparse CSR synapses across T timesteps using exact exponential
//      eligibility traces (x_pre, y_post), causal LTP and acausal LTD updates,
//      hard weight bounds [w_min, w_max], and optional Tsodyks-Markram
//      facilitation/depression resource variables (u, x).
//
//   4. High-Density Multi-Channel Neural Probe Whitened Spatial-Temporal Spike
//      Template Matching (bm_{cpu,gpu}_neuro_spike_match_f32):
//      Computes exact 2D spatio-temporal matched-filter inner-product score
//      maps across C channels, T recording samples, and K waveform templates
//      of width W (optionally normalized by template Frobenius norm) and
//      extracts deterministic non-maximum-suppressed spike detections above
//      threshold.
//
//   5. EEG/MEG Inverse Source Localization (MNE, dSPM, sLORETA & LCMV Spatial
//      Beamformer, bm_{cpu,gpu}_neuro_source_loc_f32):
//      Solves (L L^T + lambda C)^{-1} or (C + lambda I)^{-1} via baremetal
//      Cholesky factorization across M sensors, D cortical dipoles, and B
//      timepoints, producing Minimum-Norm, noise-normalized dSPM, zero-bias
//      sLORETA, and linearly constrained minimum-variance beamformer estimates.
//
//   6. Whole-Brain Coupled Kuramoto & Wilson-Cowan Neural-Mass Connectome +
//      Balloon-Windkessel BOLD Simulator (bm_{cpu,gpu}_neuro_connectome_f32):
//      Integrates B batched whole-brain connectome realizations of N coupled
//      cortical regions over T RK4 steps, computing phase/activity dynamics,
//      exact Kuramoto synchronization order parameter R(t) in [0, 1], and
//      optional Friston Balloon-Windkessel hemodynamic BOLD signals.
//
// Status priority:
//   - Structural / NULL / alignment / bounds / overlap errors return
//     BM_ERR_ARG.
//   - Descriptor non-finite floats return BM_ERR_NONFINITE before checking
//     descriptor range bounds (BM_ERR_RANGE).
//   - Buffer data validation strictly prioritizes BM_ERR_NONFINITE over
//     BM_ERR_RANGE across all modes and whether info is NULL or non-NULL.

#define BM_NEURO_MAX_THREADS 16u
#define BM_NEURO_MAX_NEURONS 262144u
#define BM_NEURO_MAX_SYNAPSES 33554432u
#define BM_NEURO_MAX_STEPS 8192u
#define BM_NEURO_MAX_TREES 16384u
#define BM_NEURO_MAX_COMPARTMENTS 4096u
#define BM_NEURO_MAX_CHANNELS 512u
#define BM_NEURO_MAX_SAMPLES 1048576u
#define BM_NEURO_MAX_TEMPLATES 512u
#define BM_NEURO_MAX_WIDTH 256u
#define BM_NEURO_MAX_SENSORS 512u
#define BM_NEURO_MAX_DIPOLES 65536u
#define BM_NEURO_MAX_TIMEPOINTS 16384u
#define BM_NEURO_MAX_REGIONS 2048u
#define BM_NEURO_MAX_REALIZATIONS 4096u
#define BM_NEURO_SUMMARY_FLOATS 4u

// Enables Tsodyks-Markram short-term synaptic facilitation and depression
// updates (tm_u, tm_x) during STDP plasticity.
#define BM_NEURO_STDP_TM (1u << 0)

// Normalizes each template's matched-filter score map by its Frobenius norm
// ||Phi_k||_F so detection thresholds correspond to whitened SNR scores.
#define BM_NEURO_MATCH_NORMALIZE (1u << 0)

// Enables Friston Balloon-Windkessel hemodynamic BOLD integration during
// Wilson-Cowan connectome simulation.
#define BM_NEURO_CONN_BOLD (1u << 0)

typedef enum bm_neuro_mode {
    BM_NEURO_AUTO = 0,
    BM_NEURO_GPU = 1,
    BM_NEURO_CPU = 2,
    BM_NEURO_HETERO = 3
} bm_neuro_mode;

typedef enum bm_neuro_snn_model {
    BM_NEURO_SNN_HH = 0,
    BM_NEURO_SNN_ADEX = 1
} bm_neuro_snn_model;

typedef enum bm_neuro_hines_scheme {
    BM_NEURO_HINES_BE = 0,
    BM_NEURO_HINES_CN = 1
} bm_neuro_hines_scheme;

typedef enum bm_neuro_source_method {
    BM_NEURO_SOURCE_MNE = 0,
    BM_NEURO_SOURCE_DSPM = 1,
    BM_NEURO_SOURCE_SLORETA = 2,
    BM_NEURO_SOURCE_LCMV = 3
} bm_neuro_source_method;

typedef enum bm_neuro_conn_model {
    BM_NEURO_CONN_KURAMOTO = 0,
    BM_NEURO_CONN_WILSON_COWAN = 1
} bm_neuro_conn_model;

// Threads (0 = every performance core; > BM_NEURO_MAX_THREADS -> BM_ERR_RANGE)
// and flags (must be 0). Passing NULL selects defaults.
typedef struct bm_neuro_params {
    uint32_t threads;
    uint32_t flags;
} bm_neuro_params;

// Synchronous diagnostics filled when info != NULL. Pass NULL in timed loops
// to avoid synchronous GPU timestamp waits.
typedef struct bm_neuro_info {
    uint64_t gpu_items;
    uint64_t cpu_items;
    double gpu_ns;
    double output_rms;
    double output_peak;
    uint64_t total_spikes;
    double mean_firing_rate;
    double max_voltage;
    double min_voltage;
    double mean_weight;
    uint32_t detected_spikes;
    double max_score;
    double mean_order_param;
    double final_order_param;
} bm_neuro_info;

// 1. Biophysical Hodgkin-Huxley / AdEx SNN stepper descriptor.
typedef struct bm_neuro_snn_desc {
    uint32_t n_neurons;
    uint32_t n_synapses;
    uint32_t n_steps;
    bm_neuro_snn_model model;
    uint32_t refrac_steps;
    float dt;
    float c_m;
    float g_l;
    float e_l;
    float g_na;
    float e_na;
    float g_k;
    float e_k;
    float e_exc;
    float e_inh;
    float tau_exc;
    float tau_inh;
    float v_thresh;
    float v_reset;
    float v_t;
    float delta_t;
    float tau_w;
    float a_adapt;
    float b_adapt;
    uint32_t flags;
} bm_neuro_snn_desc;

// 2. Batched branched-tree Hines dendritic cable solver descriptor.
typedef struct bm_neuro_hines_desc {
    uint32_t n_trees;
    uint32_t n_compartments;
    uint32_t n_steps;
    bm_neuro_hines_scheme scheme;
    float dt;
    uint32_t flags;
} bm_neuro_hines_desc;

// 3. Pair-based STDP & Tsodyks-Markram synaptic plasticity descriptor.
typedef struct bm_neuro_stdp_desc {
    uint32_t n_neurons;
    uint32_t n_synapses;
    uint32_t n_steps;
    float dt;
    float tau_plus;
    float tau_minus;
    float a_plus;
    float a_minus;
    float w_min;
    float w_max;
    float tm_u0;
    float tm_tau_rec;
    float tm_tau_fac;
    uint32_t flags;
} bm_neuro_stdp_desc;

// 4. Multi-channel neural probe spatio-temporal spike template matching
// descriptor.
typedef struct bm_neuro_spike_match_desc {
    uint32_t n_channels;
    uint32_t n_samples;
    uint32_t n_templates;
    uint32_t width;
    uint32_t nms_radius;
    uint32_t max_spikes;
    float threshold;
    uint32_t flags;
} bm_neuro_spike_match_desc;

// 5. EEG/MEG inverse source localization descriptor.
typedef struct bm_neuro_source_loc_desc {
    uint32_t n_sensors;
    uint32_t n_dipoles;
    uint32_t n_timepoints;
    bm_neuro_source_method method;
    float lambda;
    uint32_t flags;
} bm_neuro_source_loc_desc;

// 6. Whole-brain coupled Kuramoto & Wilson-Cowan connectome descriptor.
typedef struct bm_neuro_connectome_desc {
    uint32_t n_realizations;
    uint32_t n_regions;
    uint32_t n_steps;
    bm_neuro_conn_model model;
    float dt;
    float coupling_k;
    float tau_e;
    float tau_i;
    float c_ee;
    float c_ei;
    float c_ie;
    float c_ii;
    float sig_a;
    float sig_theta;
    uint32_t flags;
} bm_neuro_connectome_desc;

// ---------------------------------------------------------------------------
// Descriptor Initialization & Validation Helpers
// ---------------------------------------------------------------------------

// Populates canonical biophysical defaults for Hodgkin-Huxley (V_rest = -65 mV)
// or Adaptive Exponential Integrate-and-Fire (AdEx).
bm_neuro_snn_desc bm_neuro_snn_desc_default(uint32_t n_neurons,
                                            uint32_t n_synapses,
                                            uint32_t n_steps,
                                            bm_neuro_snn_model model);

// Populates canonical defaults for Kuramoto or Wilson-Cowan neural-mass models.
bm_neuro_connectome_desc bm_neuro_connectome_desc_default(
    uint32_t n_realizations, uint32_t n_regions, uint32_t n_steps,
    bm_neuro_conn_model model);

// Computes exact Hodgkin-Huxley steady-state gating values (m_inf, h_inf,
// n_inf) at membrane voltage v_mv using singularity-safe L'Hopital limits.
void bm_neuro_hh_steady_state(float v_mv, float *m_inf, float *h_inf,
                              float *n_inf);

bm_status bm_neuro_params_check(const bm_neuro_params *params);
bm_status bm_neuro_snn_desc_check(const bm_neuro_snn_desc *desc);
bm_status bm_neuro_hines_desc_check(const bm_neuro_hines_desc *desc);
bm_status bm_neuro_stdp_desc_check(const bm_neuro_stdp_desc *desc);
bm_status bm_neuro_spike_match_desc_check(
    const bm_neuro_spike_match_desc *desc);
bm_status bm_neuro_source_loc_desc_check(const bm_neuro_source_loc_desc *desc);
bm_status bm_neuro_connectome_desc_check(const bm_neuro_connectome_desc *desc);

// ---------------------------------------------------------------------------
// CPU Engine (10-Core Pure Normal-Mode ARM64 NEON)
// ---------------------------------------------------------------------------

// Advances N biophysical Hodgkin-Huxley or AdEx neurons coupled via outgoing
// CSR connectome (row_ptr[N+1], col_idx[E], weight[E], is_inhib[E] in {0, 1}).
// In HH mode, m/h/n input and output arrays [N] are required and w_in/w_out
// are ignored. In AdEx mode, w_in/w_out [N] are required and m/h/n are ignored.
// spike_bits_out: optional [n_steps * ((n_neurons + 31) / 32)] uint32_t bitmask
// (NULL to omit).
bm_status bm_cpu_neuro_snn_step_f32(
    const bm_neuro_snn_desc *desc, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *weight, const uint32_t *is_inhib,
    const float *i_ext, const float *v_in, const float *m_in, const float *h_in,
    const float *n_in, const float *w_in, const float *g_e_in,
    const float *g_i_in, const uint32_t *refrac_in, float *v_out, float *m_out,
    float *h_out, float *n_out, float *w_out, float *g_e_out, float *g_i_out,
    uint32_t *refrac_out, uint32_t *spike_count_out, uint32_t *spike_bits_out,
    const bm_neuro_params *params, bm_neuro_info *info);

// Solves B independent C-compartment branched dendritic cable trees over T
// Backward-Euler or Crank-Nicolson steps.
// parent: [C] int32_t with parent[0] == -1 and 0 <= parent[i] < i.
// g_ax, c_m, g_l, e_l, v_init: [B * C] required.
// g_syn, e_syn: [B * C] optional (NULL g_syn means zero synaptic conductance;
// e_syn required when g_syn != NULL).
// i_inj: [B * C] optional (NULL means zero injected current).
// v_out: [B * C] required. v_traj_out: [B * T * C] optional (NULL to omit).
bm_status bm_cpu_neuro_hines_f32(
    const bm_neuro_hines_desc *desc, const int32_t *parent, const float *g_ax,
    const float *c_m, const float *g_l, const float *e_l, const float *g_syn,
    const float *e_syn, const float *i_inj, const float *v_init, float *v_out,
    float *v_traj_out, const bm_neuro_params *params, bm_neuro_info *info);

// Updates E sparse CSR synapses across T timesteps using pair-based STDP and
// optional Tsodyks-Markram facilitation/depression (when BM_NEURO_STDP_TM is
// set in desc->flags).
// row_ptr: [N + 1], col_idx: [E], weight_in / weight_out: [E].
// pre_spikes / post_spikes: [T * ((N + 31) / 32)] uint32_t bitmasks.
// x_pre_in / y_post_in / x_pre_out / y_post_out: [N].
// tm_u_in / tm_x_in / tm_u_out / tm_x_out: [E] (required iff BM_NEURO_STDP_TM
// is set; ignored otherwise).
bm_status bm_cpu_neuro_stdp_f32(
    const bm_neuro_stdp_desc *desc, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *weight_in, const float *tm_u_in,
    const float *tm_x_in, const uint32_t *pre_spikes,
    const uint32_t *post_spikes, const float *x_pre_in, const float *y_post_in,
    float *weight_out, float *tm_u_out, float *tm_x_out, float *x_pre_out,
    float *y_post_out, const bm_neuro_params *params, bm_neuro_info *info);

// Evaluates 2D spatio-temporal matched-filter inner-product score maps
// score_out[t * K + k] (for t in 0 .. T - W) from recording[C * T] and
// templates[K * C * W], and optionally extracts deterministic NMS peaks above
// desc->threshold into spike_count_out[1] and spike_{time,tpl,amp}_out.
bm_status bm_cpu_neuro_spike_match_f32(
    const bm_neuro_spike_match_desc *desc, const float *recording,
    const float *templates, float *score_out, uint32_t *spike_count_out,
    uint32_t *spike_time_out, uint32_t *spike_tpl_out, float *spike_amp_out,
    const bm_neuro_params *params, bm_neuro_info *info);

// Computes EEG/MEG inverse source localization (MNE, dSPM, sLORETA, or LCMV)
// from lead_field[M * D], symmetric positive-definite covariance cov[M * M],
// and sensor_data[M * B], writing source_out[D * B] and optional norm_out[D].
bm_status bm_cpu_neuro_source_loc_f32(
    const bm_neuro_source_loc_desc *desc, const float *lead_field,
    const float *cov, const float *sensor_data, float *source_out,
    float *norm_out, const bm_neuro_params *params, bm_neuro_info *info);

// Integrates B whole-brain connectome realizations of N coupled regions over T
// RK4 timesteps using Kuramoto phase oscillators or Wilson-Cowan neural masses
// with optional Balloon-Windkessel BOLD hemodynamics.
// weights: [N * N], state0_in / state1_in: [B * N],
// ext_e_in / ext_i_in: [B * N] optional (WC only; ignored in Kuramoto),
// state0_out: [B * N], state1_out: [B * N] (WC only; ignored in Kuramoto),
// order_param_out: [B * T], bold_out: [B * N] (iff BM_NEURO_CONN_BOLD),
// traj_out: [B * T * N] optional (NULL to omit).
bm_status bm_cpu_neuro_connectome_f32(
    const bm_neuro_connectome_desc *desc, const float *weights,
    const float *state0_in, const float *state1_in, const float *ext_e_in,
    const float *ext_i_in, float *state0_out, float *state1_out,
    float *order_param_out, float *bold_out, float *traj_out,
    const bm_neuro_params *params, bm_neuro_info *info);

// ---------------------------------------------------------------------------
// Metal GPU and Whole-Machine HETERO Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
// id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------
//
// Buffer semantics:
//   - BM_NEURO_CPU and BM_NEURO_HETERO require MTLStorageModeShared buffers
//     and reject MTLStorageModePrivate buffers with BM_ERR_ARG.
//   - BM_NEURO_GPU, BM_NEURO_AUTO, and all composable _encode APIs accept both
//     MTLStorageModeShared and MTLStorageModePrivate buffers.
//   - All _encode byte offsets must be multiples of 4 and satisfy 32-bit range
//     bounds; all scratch is validated and reserved before opening any compute
//     encoder so a failed call leaves the caller's command buffer untouched.
//   - Optional 16-byte summary_buf on _encode receives 4 float32 values:
//     {rms, peak, primary_metric, status_code} where status_code is 0.0f
//     (BM_OK), 1.0f (BM_ERR_NONFINITE), or 2.0f (BM_ERR_RANGE).

typedef struct bm_gpu_neuro bm_gpu_neuro;

bm_status bm_gpu_neuro_create(void *device, void *queue, bm_neuro_mode mode,
                              bm_gpu_neuro **out, char *message,
                              size_t message_size);
void bm_gpu_neuro_free(bm_gpu_neuro *ctx);

// Fixes the GPU fraction of BM_NEURO_HETERO calls at gpu_frac in (0, 1), or
// restores adaptive warm-clock calibration when gpu_frac == 0.0f.
bm_status bm_gpu_neuro_set_split(bm_gpu_neuro *ctx, float gpu_frac);

// Synchronous GPU / AUTO / CPU / HETERO entry points (buffers at offset 0).
bm_status bm_gpu_neuro_snn_step_f32(
    bm_gpu_neuro *ctx, const bm_neuro_snn_desc *desc, void *row_ptr_buf,
    void *col_idx_buf, void *weight_buf, void *is_inhib_buf, void *i_ext_buf,
    void *v_in_buf, void *m_in_buf, void *h_in_buf, void *n_in_buf,
    void *w_in_buf, void *g_e_in_buf, void *g_i_in_buf, void *refrac_in_buf,
    void *v_out_buf, void *m_out_buf, void *h_out_buf, void *n_out_buf,
    void *w_out_buf, void *g_e_out_buf, void *g_i_out_buf, void *refrac_out_buf,
    void *spike_count_out_buf, void *spike_bits_out_buf,
    const bm_neuro_params *params, bm_neuro_info *info);

bm_status bm_gpu_neuro_hines_f32(
    bm_gpu_neuro *ctx, const bm_neuro_hines_desc *desc, void *parent_buf,
    void *g_ax_buf, void *c_m_buf, void *g_l_buf, void *e_l_buf,
    void *g_syn_buf, void *e_syn_buf, void *i_inj_buf, void *v_init_buf,
    void *v_out_buf, void *v_traj_out_buf, const bm_neuro_params *params,
    bm_neuro_info *info);

bm_status bm_gpu_neuro_stdp_f32(
    bm_gpu_neuro *ctx, const bm_neuro_stdp_desc *desc, void *row_ptr_buf,
    void *col_idx_buf, void *weight_in_buf, void *tm_u_in_buf,
    void *tm_x_in_buf, void *pre_spikes_buf, void *post_spikes_buf,
    void *x_pre_in_buf, void *y_post_in_buf, void *weight_out_buf,
    void *tm_u_out_buf, void *tm_x_out_buf, void *x_pre_out_buf,
    void *y_post_out_buf, const bm_neuro_params *params, bm_neuro_info *info);

bm_status bm_gpu_neuro_spike_match_f32(
    bm_gpu_neuro *ctx, const bm_neuro_spike_match_desc *desc,
    void *recording_buf, void *templates_buf, void *score_out_buf,
    void *spike_count_out_buf, void *spike_time_out_buf,
    void *spike_tpl_out_buf, void *spike_amp_out_buf,
    const bm_neuro_params *params, bm_neuro_info *info);

bm_status bm_gpu_neuro_source_loc_f32(
    bm_gpu_neuro *ctx, const bm_neuro_source_loc_desc *desc,
    void *lead_field_buf, void *cov_buf, void *sensor_data_buf,
    void *source_out_buf, void *norm_out_buf, const bm_neuro_params *params,
    bm_neuro_info *info);

bm_status bm_gpu_neuro_connectome_f32(
    bm_gpu_neuro *ctx, const bm_neuro_connectome_desc *desc, void *weights_buf,
    void *state0_in_buf, void *state1_in_buf, void *ext_e_in_buf,
    void *ext_i_in_buf, void *state0_out_buf, void *state1_out_buf,
    void *order_param_out_buf, void *bold_out_buf, void *traj_out_buf,
    const bm_neuro_params *params, bm_neuro_info *info);

// Single-command-buffer composable encoders (zero host waits, zero completion
// handlers, per-slot MTLSharedEvent scratch recycling, pre-encoder atomicity).
bm_status bm_gpu_neuro_snn_step_f32_encode(
    bm_gpu_neuro *ctx, void *cb, const bm_neuro_snn_desc *desc,
    void *row_ptr_buf, size_t row_ptr_off, void *col_idx_buf,
    size_t col_idx_off, void *weight_buf, size_t weight_off, void *is_inhib_buf,
    size_t is_inhib_off, void *i_ext_buf, size_t i_ext_off, void *v_in_buf,
    size_t v_in_off, void *m_in_buf, size_t m_in_off, void *h_in_buf,
    size_t h_in_off, void *n_in_buf, size_t n_in_off, void *w_in_buf,
    size_t w_in_off, void *g_e_in_buf, size_t g_e_in_off, void *g_i_in_buf,
    size_t g_i_in_off, void *refrac_in_buf, size_t refrac_in_off,
    void *v_out_buf, size_t v_out_off, void *m_out_buf, size_t m_out_off,
    void *h_out_buf, size_t h_out_off, void *n_out_buf, size_t n_out_off,
    void *w_out_buf, size_t w_out_off, void *g_e_out_buf, size_t g_e_out_off,
    void *g_i_out_buf, size_t g_i_out_off, void *refrac_out_buf,
    size_t refrac_out_off, void *spike_count_out_buf,
    size_t spike_count_out_off, void *spike_bits_out_buf,
    size_t spike_bits_out_off, void *summary_buf, size_t summary_off);

bm_status bm_gpu_neuro_hines_f32_encode(
    bm_gpu_neuro *ctx, void *cb, const bm_neuro_hines_desc *desc,
    void *parent_buf, size_t parent_off, void *g_ax_buf, size_t g_ax_off,
    void *c_m_buf, size_t c_m_off, void *g_l_buf, size_t g_l_off, void *e_l_buf,
    size_t e_l_off, void *g_syn_buf, size_t g_syn_off, void *e_syn_buf,
    size_t e_syn_off, void *i_inj_buf, size_t i_inj_off, void *v_init_buf,
    size_t v_init_off, void *v_out_buf, size_t v_out_off, void *v_traj_out_buf,
    size_t v_traj_out_off, void *summary_buf, size_t summary_off);

bm_status bm_gpu_neuro_stdp_f32_encode(
    bm_gpu_neuro *ctx, void *cb, const bm_neuro_stdp_desc *desc,
    void *row_ptr_buf, size_t row_ptr_off, void *col_idx_buf,
    size_t col_idx_off, void *weight_in_buf, size_t weight_in_off,
    void *tm_u_in_buf, size_t tm_u_in_off, void *tm_x_in_buf,
    size_t tm_x_in_off, void *pre_spikes_buf, size_t pre_spikes_off,
    void *post_spikes_buf, size_t post_spikes_off, void *x_pre_in_buf,
    size_t x_pre_in_off, void *y_post_in_buf, size_t y_post_in_off,
    void *weight_out_buf, size_t weight_out_off, void *tm_u_out_buf,
    size_t tm_u_out_off, void *tm_x_out_buf, size_t tm_x_out_off,
    void *x_pre_out_buf, size_t x_pre_out_off, void *y_post_out_buf,
    size_t y_post_out_off, void *summary_buf, size_t summary_off);

bm_status bm_gpu_neuro_spike_match_f32_encode(
    bm_gpu_neuro *ctx, void *cb, const bm_neuro_spike_match_desc *desc,
    void *recording_buf, size_t recording_off, void *templates_buf,
    size_t templates_off, void *score_out_buf, size_t score_out_off,
    void *spike_count_out_buf, size_t spike_count_out_off,
    void *spike_time_out_buf, size_t spike_time_out_off,
    void *spike_tpl_out_buf, size_t spike_tpl_out_off, void *spike_amp_out_buf,
    size_t spike_amp_out_off, void *summary_buf, size_t summary_off);

bm_status bm_gpu_neuro_source_loc_f32_encode(
    bm_gpu_neuro *ctx, void *cb, const bm_neuro_source_loc_desc *desc,
    void *lead_field_buf, size_t lead_field_off, void *cov_buf, size_t cov_off,
    void *sensor_data_buf, size_t sensor_data_off, void *source_out_buf,
    size_t source_out_off, void *norm_out_buf, size_t norm_out_off,
    void *summary_buf, size_t summary_off);

bm_status bm_gpu_neuro_connectome_f32_encode(
    bm_gpu_neuro *ctx, void *cb, const bm_neuro_connectome_desc *desc,
    void *weights_buf, size_t weights_off, void *state0_in_buf,
    size_t state0_in_off, void *state1_in_buf, size_t state1_in_off,
    void *ext_e_in_buf, size_t ext_e_in_off, void *ext_i_in_buf,
    size_t ext_i_in_off, void *state0_out_buf, size_t state0_out_off,
    void *state1_out_buf, size_t state1_out_off, void *order_param_out_buf,
    size_t order_param_out_off, void *bold_out_buf, size_t bold_out_off,
    void *traj_out_buf, size_t traj_out_off, void *summary_buf,
    size_t summary_off);

#ifdef __cplusplus
}
#endif

#endif
