// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_CIRCUIT_H
#define BAREMETAL_CIRCUIT_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine analog SPICE circuit simulation engine across a 10-core
// normal-mode ARM64 NEON CPU, a runtime-compiled Metal GPU (MTLMathModeSafe),
// and unified-memory concurrent GPU + CPU execution, with zero Apple compute
// framework dependencies:
//   1. Batched nonlinear semiconductor device evaluation: Shockley PN-diode
//      with C1 exponential continuation, optional SPICE pnjlim voltage
//      limiting, and C1 depletion + diffusion capacitance; smooth C-infinity
//      EKV / Shichman-Hodges Level-1+ NMOS and PMOS MOSFET across cutoff,
//      subthreshold, triode, and channel-length-modulated saturation with
//      exact analytical (gm, gds, gmb) and Meyer capacitances (Cgs, Cgd, Cgb);
//      and Ebers-Moll NPN and PNP BJT with smooth Early effect and exact
//      hybrid-pi derivatives (gpi, gm, go, gmu).
//   2. Batched nonlinear DC operating-point Newton-Raphson Modified Nodal
//      Analysis (MNA) solver (N_mna in [1, 48]) with partial-pivoted LU,
//      optional SPICE pnjlim step damping, and optional Gmin continuation.
//   3. Multi-step nonlinear transient SPICE DAE integrator supporting Bank's
//      L-stable 2nd-order TR-BDF2 (gamma = 2 - sqrt(2)) and Backward Euler
//      with Newton-Raphson MNA solves and optional probe-node waveform output.
//   4. Batched multi-frequency complex small-signal AC MNA sweep solving
//      (G_c + j * 2 * pi * f_k * C_c) * V_{c,k} = I_c via complex partial-
//      pivoted LU, with optional probe-node Bode magnitude (dB) and phase.
//   5. Large-scale 2D on-chip Power-Delivery Network (PDN) IR-drop and
//      implicit Backward-Euler / BDF2 transient RC-grid solver via matrix-free
//      Jacobi or symmetric degree-3 Chebyshev preconditioned Conjugate
//      Gradient with 48-bit Knuth TwoSum inner products and indirect early
//      exit inside one command buffer.
//
// Composable Metal _encode conventions:
//   - Every buffer byte offset passed to _encode APIs must be 4-byte aligned
//     (off4 = 4u is supported on every buffer slot).
//   - Every _encode API accepts an optional summary_buf (16 bytes, 4 floats):
//       summary_out[0] = RMS magnitude of the primary output
//       summary_out[1] = peak magnitude of the primary output
//       summary_out[2] = iterations used (PDN PCG iters or max NR iters, 0
//                        for device_eval and ac_sweep)
//       summary_out[3] = 0.0f BM_OK, 1.0f BM_ERR_NONFINITE, 2.0f BM_ERR_RANGE
//   - Error priority across CPU, GPU, HETERO, and _encode (both info == NULL
//     and info != NULL): BM_ERR_NONFINITE strictly outranks BM_ERR_RANGE.

#define BM_CIRCUIT_MAX_THREADS 16u
#define BM_CIRCUIT_MAX_DEVICES 16777216u
#define BM_CIRCUIT_MAX_CIRCUITS 1048576u
#define BM_CIRCUIT_MAX_MNA 48u
#define BM_CIRCUIT_MAX_CKT_DEVS 64u
#define BM_CIRCUIT_MAX_STEPS 4096u
#define BM_CIRCUIT_MAX_FREQS 4096u
#define BM_CIRCUIT_MAX_NR_ITERS 128u
#define BM_CIRCUIT_MAX_PDN_DIM 4096u
#define BM_CIRCUIT_MAX_PDN_NODES 16777216u
#define BM_CIRCUIT_MAX_PDN_ITERS 4096u
#define BM_CIRCUIT_SUMMARY_FLOATS 4u
#define BM_CIRCUIT_MIN_PIVOT 1.0e-30f
#define BM_CIRCUIT_DEFAULT_NR_ITERS 40u
#define BM_CIRCUIT_DEFAULT_TR_NR_ITERS 20u
#define BM_CIRCUIT_DEFAULT_VTOL 1.0e-5f
#define BM_CIRCUIT_DEFAULT_ITOL 1.0e-5f
#define BM_CIRCUIT_DEFAULT_VSTEP_MAX 2.0f
#define BM_CIRCUIT_DEFAULT_PDN_RTOL 1.0e-5f

// Operation flag bits (validated per operation; unknown bits return BM_ERR_ARG).
#define BM_CIRCUIT_FLAG_PNJLIM (1u << 0)        // device_eval, dc_solve, transient
#define BM_CIRCUIT_FLAG_GMIN_STEP (1u << 1)     // dc_solve: Gmin continuation
#define BM_CIRCUIT_FLAG_SHARED_TOPO (1u << 2)   // dc_solve, transient: [n_nl] shared topo
#define BM_CIRCUIT_FLAG_UNWRAP_PHASE (1u << 3)  // ac_sweep: unwrap Bode phase
#define BM_CIRCUIT_FLAG_FIXED_ITERS (1u << 4)   // pdn_solve: run exactly max_iters
#define BM_CIRCUIT_FLAG_PDN_CHEBYSHEV (1u << 5) // pdn_solve: degree-3 Chebyshev precond

// Execution placement for bm_gpu_circuit.
typedef enum bm_circuit_mode {
    BM_CIRCUIT_AUTO = 0,
    BM_CIRCUIT_GPU = 1,
    BM_CIRCUIT_CPU = 2,
    BM_CIRCUIT_HETERO = 3
} bm_circuit_mode;

// Semiconductor device model type codes.
typedef enum bm_circuit_dev_type {
    BM_CIRCUIT_DEV_DIODE = 0,
    BM_CIRCUIT_DEV_NMOS = 1,
    BM_CIRCUIT_DEV_PMOS = 2,
    BM_CIRCUIT_DEV_NPN = 3,
    BM_CIRCUIT_DEV_PNP = 4
} bm_circuit_dev_type;

// Transient DAE integration method.
typedef enum bm_circuit_integrator {
    BM_CIRCUIT_INTEG_TRBDF2 = 0,
    BM_CIRCUIT_INTEG_BE = 1
} bm_circuit_integrator;

// Nonlinear device terminal topology within a circuit MNA vector (-1 = ground).
//   DIODE: n0 = anode,     n1 = cathode, n2 = -1,     n3 = -1
//   MOS:   n0 = gate,      n1 = drain,   n2 = source, n3 = bulk
//   BJT:   n0 = collector, n1 = base,    n2 = emitter, n3 = -1
typedef struct bm_circuit_nl_topo {
    uint32_t type;
    int32_t n0;
    int32_t n1;
    int32_t n2;
    int32_t n3;
} bm_circuit_nl_topo;

// 1. Batched nonlinear device evaluation.
//    types:    [n_dev] uint32_t (bm_circuit_dev_type)
//    voltages: [n_dev, 4] float32:
//      DIODE: {V_d, V_d_prev, 0, 0}
//      MOS:   {V_g, V_d, V_s, V_b}
//      BJT:   {V_c, V_b, V_e, 0}
//    model:    [n_dev, 8] float32:
//      DIODE: {Is (>0), nVt (>0), gmin (>=0), vmax (>0), Cj0 (>=0), Vj (>0), mj in (0,0.9], tau_t (>=0)}
//      MOS:   {kp_wl (>0), Vth0 (>0), lambda (>=0), gamma (>=0), phi_f2 (>0), n_sub_vt (>0), Cox_wl (>=0), gmin (>=0)}
//      BJT:   {Is (>0), beta_f (>0), beta_r (>0), nVt (>0), Vaf (>=0), vmax (>0), gmin (>=0), Cje (>=0)}
//    out:      [n_dev, 8] float32:
//      DIODE: {Id, gd, Cj, Vd_eff, 0, 0, 0, 0}
//      MOS:   {Ids, gm, gds, gmb, Cgs, Cgd, Cgb, Vth_eff}
//      BJT:   {Ic, Ib, gpi, gm, go, gmu, Ie, Cbe}
typedef struct bm_circuit_device_params {
    uint32_t n_dev;
    uint32_t threads;
    uint32_t flags; // 0 or BM_CIRCUIT_FLAG_PNJLIM
} bm_circuit_device_params;

// 2. Batched nonlinear DC operating-point Newton-Raphson MNA solver.
//    Solves G_lin * v + i_nl(v) = i_src for each circuit c in [0, n_ckt).
//    g_lin:     [n_ckt, n_mna, n_mna] float32 row-major
//    i_src:     [n_ckt, n_mna] float32
//    nl_topo:   [n_nl] if SHARED_TOPO, else [n_ckt, n_nl] bm_circuit_nl_topo (NULL if n_nl == 0)
//    nl_params: [n_ckt, n_nl, 8] float32 (NULL if n_nl == 0)
//    v_init:    optional [n_ckt, n_mna] float32 initial guess (NULL -> zero)
//    v_out:     [n_ckt, n_mna] float32 solved MNA vector
typedef struct bm_circuit_dc_params {
    uint32_t n_ckt;
    uint32_t n_mna;
    uint32_t n_nl;      // [0, BM_CIRCUIT_MAX_CKT_DEVS]
    uint32_t n_vnodes;  // 0 -> n_mna; else in [1, n_mna]
    uint32_t max_iters; // 0 -> 40; else in [1, BM_CIRCUIT_MAX_NR_ITERS]
    float vtol;         // 0 -> 1e-5; else in (0, 1)
    float itol;         // 0 -> 1e-5; else in (0, 1)
    float vstep_max;    // 0 -> 2.0; else in (0, 1e6]
    uint32_t threads;
    uint32_t flags;     // 0, PNJLIM, GMIN_STEP, SHARED_TOPO
} bm_circuit_dc_params;

// 3. Multi-step nonlinear transient SPICE DAE integrator.
//    Integrates C * dx/dt + G_lin * x + i_nl(x) = u_dc + u_ac * sin(omega_src * t + phi_src)
//    over n_steps steps of size dt via TR-BDF2 or Backward Euler.
//    g_lin:     [n_ckt, n_mna, n_mna] float32
//    c_mat:     [n_ckt, n_mna, n_mna] float32
//    u_dc:      [n_ckt, n_mna] float32
//    u_ac:      optional [n_ckt, n_mna] float32 (NULL -> zero AC drive)
//    nl_topo:   [n_nl] if SHARED_TOPO, else [n_ckt, n_nl] (NULL if n_nl == 0)
//    nl_params: [n_ckt, n_nl, 8] float32 (NULL if n_nl == 0)
//    x0:        [n_ckt, n_mna] float32 initial state at t = 0
//    x_out:     [n_ckt, n_mna] float32 final state at t = n_steps * dt
//    probe_out: optional [n_ckt, n_steps] float32 recording x[probe_node] at step s+1
typedef struct bm_circuit_transient_params {
    uint32_t n_ckt;
    uint32_t n_mna;
    uint32_t n_nl;      // [0, BM_CIRCUIT_MAX_CKT_DEVS]
    uint32_t n_steps;   // [1, BM_CIRCUIT_MAX_STEPS]
    bm_circuit_integrator integrator;
    float dt;           // > 0
    float omega_src;    // finite angular frequency (rad/s)
    float phi_src;      // finite phase (rad)
    uint32_t max_nr_iters; // 0 -> 20; else in [1, BM_CIRCUIT_MAX_NR_ITERS]
    float vtol;         // 0 -> 1e-5; else in (0, 1)
    float itol;         // 0 -> 1e-5; else in (0, 1)
    float vstep_max;    // 0 -> 2.0; else in (0, 1e6]
    uint32_t probe_node;// in [0, n_mna)
    uint32_t threads;
    uint32_t flags;     // 0, PNJLIM, SHARED_TOPO
} bm_circuit_transient_params;

// 4. Batched multi-frequency complex small-signal AC MNA sweep.
//    Solves (G_c + j * 2*pi*f_k * C_c) * V_{c,k} = I_c for c in [0, n_ckt),
//    k in [0, n_freq).
//    g_mat:    [n_ckt, n_mna, n_mna] real float32
//    c_mat:    [n_ckt, n_mna, n_mna] real float32
//    i_rhs:    [n_ckt, n_mna, 2] interleaved complex float32
//    freqs_hz: [n_freq] real float32 (>= 0)
//    v_out:    [n_ckt, n_freq, n_mna, 2] interleaved complex float32
//    bode_out: optional [n_ckt, n_freq, 2] float32 ({mag_db, phase_rad} at probe_node)
typedef struct bm_circuit_ac_params {
    uint32_t n_ckt;
    uint32_t n_freq;
    uint32_t n_mna;
    uint32_t probe_node; // in [0, n_mna)
    uint32_t threads;
    uint32_t flags;      // 0 or BM_CIRCUIT_FLAG_UNWRAP_PHASE
} bm_circuit_ac_params;

// 5. Large-scale 2D on-chip Power-Delivery Network (PDN) IR-drop & implicit
//    transient RC-grid solver via matrix-free PCG.
//    g_x:     [ny, nx] float32 (>= 0; edge (y,x)-(y,x+1), x == nx-1 unused)
//    g_y:     [ny, nx] float32 (>= 0; edge (y,x)-(y+1,x), y == ny-1 unused)
//    g_tap:   [ny, nx] float32 (>= 0; regulator bump tap conductance)
//    v_tap:   [ny, nx] float32 (regulator bump tap voltage)
//    i_load:  [ny, nx] float32 (load current sink)
//    c_node:  [ny, nx] float32 (>= 0, required when dt > 0, NULL when dt == 0)
//    v_prev:  [ny, nx] float32 (required when dt > 0, NULL when dt == 0)
//    v_prev2: optional [ny, nx] float32 (when dt > 0: non-NULL -> BDF2, NULL -> BE)
//    v_out:   [ny, nx] float32 solved node voltages
typedef struct bm_circuit_pdn_params {
    uint32_t ny;
    uint32_t nx;
    uint32_t max_iters; // [1, BM_CIRCUIT_MAX_PDN_ITERS]
    float rtol;         // 0 -> 1e-5; else in (0, 1)
    float dt;           // 0 -> DC IR-drop; > 0 -> implicit transient step
    uint32_t threads;
    uint32_t flags;     // 0, FIXED_ITERS, PDN_CHEBYSHEV
} bm_circuit_pdn_params;

// Optional execution diagnostics returned by synchronous CPU/GPU calls.
// Pass NULL on timed GPU loops to stay on shared-event spin-wait without
// timestamp readback overhead.
typedef struct bm_circuit_info {
    uint32_t gpu_items;
    uint32_t cpu_items;
    uint32_t iters_used;
    uint32_t converged_count;
    uint32_t total_nr_iters;
    uint32_t pad0;
    double final_rel_res;
    double output_rms;
    double output_peak;
    double gpu_ns;
} bm_circuit_info;

// Parameter validators.
bm_status bm_circuit_device_params_check(const bm_circuit_device_params *params);
bm_status bm_circuit_dc_params_check(const bm_circuit_dc_params *params);
bm_status bm_circuit_transient_params_check(
    const bm_circuit_transient_params *params);
bm_status bm_circuit_ac_params_check(const bm_circuit_ac_params *params);
bm_status bm_circuit_pdn_params_check(const bm_circuit_pdn_params *params);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Pure Normal-Mode ARM64 NEON)
// Safe for concurrent callers sharing no mutable output ranges.
// ---------------------------------------------------------------------------

bm_status bm_cpu_circuit_device_eval_f32(
    const uint32_t *types, const float *voltages, const float *model,
    float *out, const bm_circuit_device_params *params, bm_circuit_info *info);

bm_status bm_cpu_circuit_dc_solve_f32(
    const float *g_lin, const float *i_src, const bm_circuit_nl_topo *nl_topo,
    const float *nl_params, const float *v_init, float *v_out,
    const bm_circuit_dc_params *params, bm_circuit_info *info);

bm_status bm_cpu_circuit_transient_f32(
    const float *g_lin, const float *c_mat, const float *u_dc,
    const float *u_ac, const bm_circuit_nl_topo *nl_topo,
    const float *nl_params, const float *x0, float *x_out, float *probe_out,
    const bm_circuit_transient_params *params, bm_circuit_info *info);

bm_status bm_cpu_circuit_ac_sweep_f32(
    const float *g_mat, const float *c_mat, const float *i_rhs,
    const float *freqs_hz, float *v_out, float *bode_out,
    const bm_circuit_ac_params *params, bm_circuit_info *info);

bm_status bm_cpu_circuit_pdn_solve_f32(
    const float *g_x, const float *g_y, const float *g_tap, const float *v_tap,
    const float *i_load, const float *c_node, const float *v_prev,
    const float *v_prev2, float *v_out, const bm_circuit_pdn_params *params,
    bm_circuit_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Circuit Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_circuit bm_gpu_circuit;

// Creates a thread-safe Metal GPU / whole-machine circuit engine.
// Either or both of device and queue may be NULL; passing both requires
// queue.device == device. Shaders compile at runtime under MTLMathModeSafe
// into a per-device cached MTLLibrary.
bm_status bm_gpu_circuit_create(void *device, void *queue,
                                bm_circuit_mode mode, bm_gpu_circuit **out,
                                char *message, size_t message_size);

// Releases all Metal resources and scratch pools owned by ctx. NULL is a no-op.
void bm_gpu_circuit_free(bm_gpu_circuit *ctx);

// Overrides the GPU workload fraction in (0.0f, 1.0f) for BM_CIRCUIT_HETERO
// splits, or restores shape-key-aware adaptive calibration when gpu_frac == 0.
bm_status bm_gpu_circuit_set_split(bm_gpu_circuit *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer Metal encoders. Accept both
// MTLStorageModePrivate and MTLStorageModeShared buffers with 4-byte-aligned
// offsets (off4 = 4u supported everywhere). Validate all bounds, overlaps,
// and pipeline threadgroup limits, and pre-allocate ALL scratch BEFORE opening
// any compute encoder on cb. Recycle scratch via a per-slot MTLSharedEvent
// pool with zero completion handlers.
//
// Documented exact output byte lengths (verified with 0xA5 guard canaries
// immediately following off + documented_bytes):
//   - device_eval_f32_encode: out (n_dev * 32 B)
//   - dc_solve_f32_encode:    v_out (n_ckt * n_mna * 4 B)
//   - transient_f32_encode:   x_out (n_ckt * n_mna * 4 B),
//                             optional probe_out (n_ckt * n_steps * 4 B)
//   - ac_sweep_f32_encode:    v_out (n_ckt * n_freq * n_mna * 8 B),
//                             optional bode_out (n_ckt * n_freq * 8 B)
//   - pdn_solve_f32_encode:   v_out (ny * nx * 4 B)
//   - every encoder:          optional summary (16 B)

bm_status bm_gpu_circuit_device_eval_f32_encode(
    bm_gpu_circuit *ctx, void *cb, void *types_buf, size_t types_off,
    void *voltages_buf, size_t voltages_off, void *model_buf, size_t model_off,
    void *out_buf, size_t out_off, void *summary_buf, size_t summary_off,
    const bm_circuit_device_params *params);

bm_status bm_gpu_circuit_dc_solve_f32_encode(
    bm_gpu_circuit *ctx, void *cb, void *g_lin_buf, size_t g_lin_off,
    void *i_src_buf, size_t i_src_off, void *nl_topo_buf, size_t nl_topo_off,
    void *nl_params_buf, size_t nl_params_off, void *v_init_buf,
    size_t v_init_off, void *v_out_buf, size_t v_out_off, void *summary_buf,
    size_t summary_off, const bm_circuit_dc_params *params);

bm_status bm_gpu_circuit_transient_f32_encode(
    bm_gpu_circuit *ctx, void *cb, void *g_lin_buf, size_t g_lin_off,
    void *c_mat_buf, size_t c_mat_off, void *u_dc_buf, size_t u_dc_off,
    void *u_ac_buf, size_t u_ac_off, void *nl_topo_buf, size_t nl_topo_off,
    void *nl_params_buf, size_t nl_params_off, void *x0_buf, size_t x0_off,
    void *x_out_buf, size_t x_out_off, void *probe_out_buf,
    size_t probe_out_off, void *summary_buf, size_t summary_off,
    const bm_circuit_transient_params *params);

bm_status bm_gpu_circuit_ac_sweep_f32_encode(
    bm_gpu_circuit *ctx, void *cb, void *g_mat_buf, size_t g_mat_off,
    void *c_mat_buf, size_t c_mat_off, void *i_rhs_buf, size_t i_rhs_off,
    void *freqs_buf, size_t freqs_off, void *v_out_buf, size_t v_out_off,
    void *bode_out_buf, size_t bode_out_off, void *summary_buf,
    size_t summary_off, const bm_circuit_ac_params *params);

bm_status bm_gpu_circuit_pdn_solve_f32_encode(
    bm_gpu_circuit *ctx, void *cb, void *g_x_buf, size_t g_x_off,
    void *g_y_buf, size_t g_y_off, void *g_tap_buf, size_t g_tap_off,
    void *v_tap_buf, size_t v_tap_off, void *i_load_buf, size_t i_load_off,
    void *c_node_buf, size_t c_node_off, void *v_prev_buf, size_t v_prev_off,
    void *v_prev2_buf, size_t v_prev2_off, void *v_out_buf, size_t v_out_off,
    void *summary_buf, size_t summary_off,
    const bm_circuit_pdn_params *params);

// Synchronous operations honoring ctx's configured bm_circuit_mode (AUTO, GPU,
// CPU, or HETERO). Strictly reject MTLStorageModePrivate on EVERY active buffer
// slot under BM_CIRCUIT_CPU and BM_CIRCUIT_HETERO with BM_ERR_ARG; support
// MTLStorageModePrivate cleanly under BM_CIRCUIT_GPU and BM_CIRCUIT_AUTO.
// HETERO splits device arrays (device_eval), independent circuits (dc_solve,
// transient), and circuits/frequency slices (ac_sweep) on 128-byte cache-line
// boundaries between Metal GPU and 10-core NEON CPU (pdn_solve runs on GPU).
// Safe for concurrent callers sharing ctx.

bm_status bm_gpu_circuit_device_eval_f32(
    bm_gpu_circuit *ctx, void *types_buf, void *voltages_buf, void *model_buf,
    void *out_buf, const bm_circuit_device_params *params,
    bm_circuit_info *info);

bm_status bm_gpu_circuit_dc_solve_f32(
    bm_gpu_circuit *ctx, void *g_lin_buf, void *i_src_buf, void *nl_topo_buf,
    void *nl_params_buf, void *v_init_buf, void *v_out_buf,
    const bm_circuit_dc_params *params, bm_circuit_info *info);

bm_status bm_gpu_circuit_transient_f32(
    bm_gpu_circuit *ctx, void *g_lin_buf, void *c_mat_buf, void *u_dc_buf,
    void *u_ac_buf, void *nl_topo_buf, void *nl_params_buf, void *x0_buf,
    void *x_out_buf, void *probe_out_buf,
    const bm_circuit_transient_params *params, bm_circuit_info *info);

bm_status bm_gpu_circuit_ac_sweep_f32(
    bm_gpu_circuit *ctx, void *g_mat_buf, void *c_mat_buf, void *i_rhs_buf,
    void *freqs_buf, void *v_out_buf, void *bode_out_buf,
    const bm_circuit_ac_params *params, bm_circuit_info *info);

bm_status bm_gpu_circuit_pdn_solve_f32(
    bm_gpu_circuit *ctx, void *g_x_buf, void *g_y_buf, void *g_tap_buf,
    void *v_tap_buf, void *i_load_buf, void *c_node_buf, void *v_prev_buf,
    void *v_prev2_buf, void *v_out_buf, const bm_circuit_pdn_params *params,
    bm_circuit_info *info);

#ifdef __cplusplus
}
#endif

#endif
