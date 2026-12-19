// SPDX-License-Identifier: Apache-2.0
#ifndef BAREMETAL_LATTICE_H
#define BAREMETAL_LATTICE_H

#include <stddef.h>
#include <stdint.h>

#include <baremetal/status.h>

#ifdef __cplusplus
extern "C" {
#endif

// Whole-machine statistical mechanics and lattice gauge theory engine across
// 10-core normal-mode ARM64 NEON CPU, runtime-compiled Metal GPU
// (MTLMathModeSafe), and zero-copy unified-memory concurrent GPU + CPU
// execution (zero Apple compute framework dependencies):
//
//   1. Multi-replica 2D/3D checkerboard Ising and q-state Potts models
//      (bm_{cpu,gpu}_lattice_ising_sweep_f32, + _encode): red-black
//      Metropolis or heatbath sweeps driven by counter-based Philox-4x32-10.
//      Acceptance uses integer thresholds precomputed in double, so spins are
//      bitwise identical across thread counts, CPU, GPU, and HETERO.
//
//   2. Multi-replica XY (O(2)) and classical Heisenberg (O(3)) models
//      (bm_{cpu,gpu}_lattice_heisenberg_sweep_f32, + _encode): microcanonical
//      overrelaxation s' = 2 (s.h) h / |h|^2 - s combined with exact heatbath
//      (O(3): inverse CDF of exp(a cos theta); O(2): Best-Fisher von Mises)
//      or Metropolis updates.
//
//   3. 4D SU(2) Wilson-action lattice gauge theory
//      (bm_{cpu,gpu}_lattice_su2_sweep_f32, + _encode): normalized-quaternion links,
//      8-color (4 directions x 2 site parities) checkerboard Kennedy-Pendleton
//      heatbath (Creutz sampling below alpha = 2) and Creutz overrelaxation.
//
//   4. 4D SU(3) Wilson-action lattice gauge theory
//      (bm_{cpu,gpu}_lattice_su3_sweep_f32, + _encode): Cabibbo-Marinari
//      heatbath and overrelaxation over the three SU(2) subgroups with
//      Gram-Schmidt reunitarization after every link update.
//
//   5. Observables (bm_{cpu,gpu}_lattice_measure_f32, + _encode): energy,
//      magnetization, staggered magnetization and 2-point correlations C(r)
//      for spin models; plaquettes, 1x2 rectangles, Polyakov loops, mean link
//      and planar R x T Wilson loops for gauge fields, optionally after
//      Morningstar-Peardon stout smearing. GPU sums use 48-bit double-float
//      (Knuth TwoSum) accumulation; CPU sums use double.
//
//   6. BM_LATTICE_HETERO: splits independent replicas across the Metal GPU
//      and the NEON CPU on 128-byte cache-line-disjoint boundaries with
//      adaptive EMA calibration, frac <= 0 CPU fallback, and 64-call periodic
//      recalibration.
//
// Geometry and layouts:
//   - Spin lattices are nx (1D), nx x ny (2D), or nx x ny x nz (3D) with
//     periodic boundaries; unused trailing extents are 1 (ny == 1 implies
//     nz == 1). Every used extent is even and >= 2. Site index
//     v = x + nx * (y + ny * z); color c(v) = (x + y + z) & 1.
//   - Gauge lattices are nx x ny x nz x nt, every extent even and >= 2,
//     v = x + nx * (y + ny * (z + nz * t)), directions mu = 0..3 = x, y, z, t.
//   - Ising spins: int8 {-1, +1}, [R][N]. Potts spins: int8 {0..q-1}, [R][N].
//   - O(n) spins: float32 [R][N][n_comp] vectors of norm 1.
//   - SU(2) links: float32 [R][4][V][4] normalized quaternions (a0, a1, a2, a3) with
//     U = a0 I + i (a1 sigma1 + a2 sigma2 + a3 sigma3).
//   - SU(3) links: float32 [R][4][V][18], row-major 3x3, interleaved
//     {re, im}: U[i][j] = (e[2 (3 i + j)], e[2 (3 i + j) + 1]).
//
// Energies and actions:
//   - Ising:   E = -J sum_<ij> s_i s_j - h sum_i s_i.
//   - Potts:   E = -J sum_<ij> delta(s_i, s_j) - h sum_i delta(s_i, 0).
//   - O(n):    E = -J sum_<ij> s_i . s_j - h sum_i s_i^(0) (field along the
//              first spin component).
//   - SU(N):   S = beta sum_P (1 - Re Tr U_P / N); plaquette
//              P = <Re Tr U_P> / N.
//
// Philox-4x32-10 streams (key = {seed low 32 bits, seed high 32 bits}; s is
// the sweep index inside the call, r the global replica index):
//   - Ising/Potts: j = (x >> 1) + (nx / 2) (y + ny z) indexes the sites of one
//     color; with w words per site (Potts Metropolis w = 2: proposal then
//     acceptance; otherwise w = 1), word m = j w comes from counter
//     {m >> 2, r, 2 (sweep_offset + s) + color, 0}, output word m & 3.
//   - O(n): counter {v, r, sweep_offset + s, t} with trial t (heatbath O(3)
//     and Metropolis use t = 0). Metropolis proposes the isotropic (hence
//     symmetric) move s' = (s + metro_step u(w2) n) / |...| with n uniform on
//     the circle (w0) or sphere (w0, w1), and accepts on u(w3).
//   - Gauge: counter {v, r, 16 (sweep_offset + s) + 4 mu + g, t} with SU(2)
//     subgroup g (0 for SU(2); 0, 1, 2 = (0,1), (1,2), (0,2) for SU(3)),
//     rejection trial t < BM_LATTICE_MAX_TRIALS, and t = BM_LATTICE_MAX_TRIALS
//     for the direction of the new SU(2) element.
//   - Uniforms: u(w) = ((w >> 8) | 1) * 2^-24, exactly representable in
//     float32 and in (0, 1).
//
// Discrete acceptance thresholds (Ising and Potts): for acceptance
// probability p computed in double, thr = 0xFFFFFFFF when
// p >= 1 - 2^-32, else floor(p * 2^32); a 32-bit word w accepts when
// thr == 0xFFFFFFFF or w < thr.
//   - Ising Metropolis:  p = exp(-beta dE), dE = 2 s (J n + h), n = sum of
//                        neighbor spins.
//   - Ising heatbath:    new s = +1 with p = 1 / (1 + exp(-2 beta (J n + h))).
//   - Potts Metropolis:  proposal s' = (s + 1 + mulhi(w0, q - 1)) mod q,
//                        p = exp(-beta dE), dE = -J (n_s' - n_s)
//                        - h (delta(s', 0) - delta(s, 0)).
//   - Potts heatbath:    state k drawn from integer weights
//                        W(n_k - n_max, delta(k, 0)) =
//                        floor(2^24 exp(beta (J (n_k - n_max) + h delta) - c))
//                        (c the largest exponent of the table), selecting the
//                        first k whose running weight sum exceeds
//                        (w * sum W) >> 32; a site whose weights all floor to
//                        zero keeps its state.
//
// Buffer and status conventions:
//   - Every _encode buffer offset must be 4-byte aligned (off = 4u works on
//     every slot).
//   - Optional 16-byte summary_buf (4 floats): [0] mean over replicas of obs
//     column 0, [1] mean order-parameter magnitude, [2] mean of obs column 3,
//     [3] status: 0.0f = BM_OK, 1.0f = BM_ERR_NONFINITE, 2.0f = BM_ERR_RANGE.
//   - Non-finite spins, links, beta or field return BM_ERR_NONFINITE. Finite
//     but invalid data (Ising spin not +-1, Potts state >= q, O(n) spin with
//     | |s|^2 - 1 | > 1e-3, link with unitarity defect > 1e-3, beta < 0, or a
//     reported energy beyond FLT_MAX) returns BM_ERR_RANGE. BM_ERR_NONFINITE
//     strictly outranks BM_ERR_RANGE on every execution path.

#define BM_LATTICE_MAX_THREADS 16u
#define BM_LATTICE_MAX_REPLICAS 65536u
#define BM_LATTICE_MAX_EXTENT 4096u
#define BM_LATTICE_MAX_SITES (1u << 26)
#define BM_LATTICE_MAX_ELEMS (1ull << 31)
#define BM_LATTICE_MAX_SWEEPS 256u
#define BM_LATTICE_MAX_SWEEP_COUNTER (1u << 27)
#define BM_LATTICE_MAX_OVERRELAX 16u
#define BM_LATTICE_MAX_POTTS_Q 64u
#define BM_LATTICE_MAX_TRIALS 64u
#define BM_LATTICE_MAX_CORR 256u
#define BM_LATTICE_MAX_LOOP 8u
#define BM_LATTICE_MAX_SMEAR 64u
#define BM_LATTICE_SWEEP_OBS 4u
#define BM_LATTICE_SPIN_OBS_HEAD 6u
#define BM_LATTICE_GAUGE_OBS_HEAD 8u
#define BM_LATTICE_SUMMARY_FLOATS 4u

// Execution placement for bm_gpu_lattice.
typedef enum bm_lattice_mode {
    BM_LATTICE_AUTO = 0,
    BM_LATTICE_GPU = 1,
    BM_LATTICE_CPU = 2,
    BM_LATTICE_HETERO = 3
} bm_lattice_mode;

// Discrete spin model.
typedef enum bm_lattice_spin_model {
    BM_LATTICE_ISING = 0,
    BM_LATTICE_POTTS = 1
} bm_lattice_spin_model;

// Local update rule. BM_LATTICE_UPDATE_NONE runs only overrelaxation
// (microcanonical) and needs n_overrelax >= 1.
typedef enum bm_lattice_update {
    BM_LATTICE_METROPOLIS = 0,
    BM_LATTICE_HEATBATH = 1,
    BM_LATTICE_UPDATE_NONE = 2
} bm_lattice_update;

// Field kind for bm_{cpu,gpu}_lattice_measure_f32.
typedef enum bm_lattice_field {
    BM_LATTICE_FIELD_ISING = 0,
    BM_LATTICE_FIELD_POTTS = 1,
    BM_LATTICE_FIELD_XY = 2,
    BM_LATTICE_FIELD_HEISENBERG = 3,
    BM_LATTICE_FIELD_SU2 = 4,
    BM_LATTICE_FIELD_SU3 = 5
} bm_lattice_field;

// Measurement flags (validated; unknown bits return BM_ERR_ARG).
enum {
    // Smear only spatial links (mu = 0..2) with spatial staples.
    BM_LATTICE_SMEAR_SPATIAL = 1u << 0
};

// Per-call threading controls. NULL selects defaults (threads = 0 uses all
// performance cores, flags = 0).
typedef struct bm_lattice_params {
    uint32_t threads;
    uint32_t flags;
} bm_lattice_params;

// ---------------------------------------------------------------------------
// Operation Descriptors
// ---------------------------------------------------------------------------

// 1. Ising / q-state Potts checkerboard sweeps.
// - replicas: 1 .. BM_LATTICE_MAX_REPLICAS.
// - nx, ny, nz: lattice extents (see geometry rules above), each
//               <= BM_LATTICE_MAX_EXTENT, nx * ny * nz <= BM_LATTICE_MAX_SITES.
// - n_sweeps: 1 .. BM_LATTICE_MAX_SWEEPS.
// - model:    BM_LATTICE_ISING or BM_LATTICE_POTTS.
// - q:        Ising: 2; Potts: 2 .. BM_LATTICE_MAX_POTTS_Q.
// - update:   BM_LATTICE_METROPOLIS or BM_LATTICE_HEATBATH.
// - coupling: J, finite.
// - sweep_offset: first sweep counter; sweep_offset + n_sweeps <=
//                 BM_LATTICE_MAX_SWEEP_COUNTER. Pass the previous offset plus
//                 n_sweeps to continue a chain on fresh random numbers.
// - flags:    must be 0.
typedef struct bm_lattice_ising_desc {
    uint32_t replicas;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_sweeps;
    bm_lattice_spin_model model;
    uint32_t q;
    bm_lattice_update update;
    float coupling;
    uint32_t sweep_offset;
    uint64_t seed;
    uint32_t flags;
} bm_lattice_ising_desc;

// 2. XY / classical Heisenberg sweeps. Each sweep runs n_overrelax
// overrelaxation passes, then one heatbath or Metropolis pass (unless update
// is BM_LATTICE_UPDATE_NONE); every pass visits both colors.
// - replicas, nx, ny, nz, n_sweeps, sweep_offset: as for Ising.
// - n_comp:      2 (XY) or 3 (Heisenberg).
// - n_overrelax: 0 .. BM_LATTICE_MAX_OVERRELAX (>= 1 when update is NONE).
// - update:      METROPOLIS, HEATBATH, or UPDATE_NONE.
// - coupling:    J, finite.
// - metro_step:  Metropolis proposal radius in (0, 2] (ignored otherwise).
// - flags:       must be 0.
typedef struct bm_lattice_heisenberg_desc {
    uint32_t replicas;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t n_comp;
    uint32_t n_sweeps;
    uint32_t n_overrelax;
    bm_lattice_update update;
    float coupling;
    float metro_step;
    uint32_t sweep_offset;
    uint64_t seed;
    uint32_t flags;
} bm_lattice_heisenberg_desc;

// 3/4. SU(2) / SU(3) gauge sweeps. Each sweep runs one heatbath pass (unless
// update is BM_LATTICE_UPDATE_NONE), then n_overrelax overrelaxation passes;
// every pass visits the 8 colors (mu = 0..3, parity 0..1) in order.
// - replicas:    1 .. BM_LATTICE_MAX_REPLICAS independent configurations.
// - nx, ny, nz, nt: even, 2 .. BM_LATTICE_MAX_EXTENT,
//                   product <= BM_LATTICE_MAX_SITES.
// - n_sweeps, sweep_offset: as for Ising.
// - n_overrelax: 0 .. BM_LATTICE_MAX_OVERRELAX (>= 1 when update is NONE).
// - update:      HEATBATH or UPDATE_NONE.
// - flags:       must be 0.
typedef struct bm_lattice_gauge_desc {
    uint32_t replicas;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t nt;
    uint32_t n_sweeps;
    uint32_t n_overrelax;
    bm_lattice_update update;
    uint32_t sweep_offset;
    uint64_t seed;
    uint32_t flags;
} bm_lattice_gauge_desc;

// 5. Observables. obs_out holds bm_lattice_measure_count(desc) floats per
// replica:
//   - Spin fields (ISING, POTTS, XY, HEISENBERG; nt must be 1):
//       [0] E / N, [1..3] m = sum phi(s) / N (Ising phi = (s, 0, 0);
//       Potts phi = (cos 2 pi s / q, sin 2 pi s / q, 0); O(n) phi = s),
//       [4] |m|, [5] |m_st| with m_st = sum (-1)^(x+y+z) phi(s) / N,
//       [6 + r] C(r) for r = 0..r_max: the mean over sites and used axes of
//       s(x) . s(x + r e_a) (Potts: (q delta - 1) / (q - 1)).
//   - Gauge fields (SU2, SU3), measured on the smeared links when
//     n_smear > 0:
//       [0] plaquette P, [1] spatial plaquette, [2] temporal plaquette,
//       [3] 1x2 rectangle, [4] Re L, [5] Im L (Polyakov loop averaged over
//       spatial sites, Tr / N), [6] plaquette of the unsmeared input,
//       [7] mean link Re Tr U / N, [8 + (R - 1) t_max + (T - 1)] W(R, T) for
//       R = 1..r_max, T = 1..t_max (spatial x temporal planar loops averaged
//       over sites and the three spatial directions, Re Tr / N).
// - replicas, nx, ny, nz: as for the sweeps; gauge fields also take nt.
// - q:         Potts state count (2 .. 64), 0 for other fields.
// - coupling:  J for spin energies, finite; must be 0 for gauge fields.
// - r_max:     spin: 0 .. min(BM_LATTICE_MAX_CORR, smallest used extent / 2);
//              gauge: 0 .. min(BM_LATTICE_MAX_LOOP, nx, ny, nz), zero iff
//              t_max is zero.
// - t_max:     gauge: 0 .. min(BM_LATTICE_MAX_LOOP, nt); spin: 0.
// - n_smear:   gauge: 0 .. BM_LATTICE_MAX_SMEAR stout steps; spin: 0.
// - smear_rho: stout weight in (0, 1] when n_smear > 0, else 0.
// - flags:     0 or BM_LATTICE_SMEAR_SPATIAL (gauge with n_smear > 0 only).
typedef struct bm_lattice_measure_desc {
    bm_lattice_field field;
    uint32_t replicas;
    uint32_t nx;
    uint32_t ny;
    uint32_t nz;
    uint32_t nt;
    uint32_t q;
    float coupling;
    uint32_t r_max;
    uint32_t t_max;
    uint32_t n_smear;
    float smear_rho;
    uint32_t flags;
} bm_lattice_measure_desc;

// ---------------------------------------------------------------------------
// Optional Diagnostics (pass NULL in timed loops to avoid readback)
// ---------------------------------------------------------------------------

// Sweeps fill obs_out (when given) with BM_LATTICE_SWEEP_OBS floats per
// replica after the last sweep: spin models {E / N, m0, |m|, |m_st|} with the
// measurement definitions above; gauge models {P, Re L, Im L, mean link}.
typedef struct bm_lattice_info {
    double mean_energy; // mean over replicas of obs column 0 (E / N or P)
    double mean_order;  // mean over replicas of |m| (spins) or |L| (gauge)
    double gpu_ns;
} bm_lattice_info;

// ---------------------------------------------------------------------------
// Pure Validators & Helpers
// ---------------------------------------------------------------------------

bm_status bm_lattice_params_check(const bm_lattice_params *params);
bm_status bm_lattice_ising_desc_check(const bm_lattice_ising_desc *desc);
bm_status bm_lattice_heisenberg_desc_check(
    const bm_lattice_heisenberg_desc *desc);
bm_status bm_lattice_gauge_desc_check(const bm_lattice_gauge_desc *desc);
bm_status bm_lattice_measure_desc_check(const bm_lattice_measure_desc *desc);

// Floats per replica written by measure (0 when desc is invalid).
uint32_t bm_lattice_measure_count(const bm_lattice_measure_desc *desc);

// Salmon et al. (SC11) Philox-4x32-10: 128-bit counter ctr[4] and 64-bit key
// key[2] to four 32-bit words out[4].
void bm_lattice_philox4x32_10(const uint32_t ctr[4], const uint32_t key[2],
                              uint32_t out[4]);

// ---------------------------------------------------------------------------
// Direct CPU C11 API (10-Core Normal-Mode ARM64 NEON)
// Thread-safe for concurrent callers with disjoint mutable outputs. beta and
// field hold one value per replica; field may be NULL (zero field).
// obs_out is optional ([R][BM_LATTICE_SWEEP_OBS]); info is optional.
// ---------------------------------------------------------------------------

// 1. Ising / Potts: spins_in, spins_out int8 [R][N] (disjoint).
bm_status bm_cpu_lattice_ising_sweep_f32(const bm_lattice_ising_desc *desc,
                                         const int8_t *spins_in,
                                         int8_t *spins_out, const float *beta,
                                         const float *field, float *obs_out,
                                         const bm_lattice_params *params,
                                         bm_lattice_info *info);

// 2. XY / Heisenberg: spins_in, spins_out float [R][N][n_comp] (disjoint).
bm_status bm_cpu_lattice_heisenberg_sweep_f32(
    const bm_lattice_heisenberg_desc *desc, const float *spins_in,
    float *spins_out, const float *beta, const float *field, float *obs_out,
    const bm_lattice_params *params, bm_lattice_info *info);

// 3. SU(2): links_in, links_out float [R][4][V][4] (disjoint).
bm_status bm_cpu_lattice_su2_sweep_f32(const bm_lattice_gauge_desc *desc,
                                       const float *links_in,
                                       float *links_out, const float *beta,
                                       float *obs_out,
                                       const bm_lattice_params *params,
                                       bm_lattice_info *info);

// 4. SU(3): links_in, links_out float [R][4][V][18] (disjoint).
bm_status bm_cpu_lattice_su3_sweep_f32(const bm_lattice_gauge_desc *desc,
                                       const float *links_in,
                                       float *links_out, const float *beta,
                                       float *obs_out,
                                       const bm_lattice_params *params,
                                       bm_lattice_info *info);

// 5. Observables: config is int8 spins, float spins, or float links per
// desc->field; field may be non-NULL only for spin fields; obs_out
// [R][bm_lattice_measure_count(desc)] is required.
bm_status bm_cpu_lattice_measure_f32(const bm_lattice_measure_desc *desc,
                                     const void *config, const float *field,
                                     float *obs_out,
                                     const bm_lattice_params *params,
                                     bm_lattice_info *info);

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine (Metal GPU + 10-Core NEON CPU) Engine
// (void * accepts bridged id<MTLDevice>, id<MTLCommandQueue>,
//  id<MTLCommandBuffer>, and id<MTLBuffer>; beta and field stay host arrays)
// ---------------------------------------------------------------------------

typedef struct bm_gpu_lattice bm_gpu_lattice;

bm_status bm_gpu_lattice_create(void *device, void *queue,
                                bm_lattice_mode mode, bm_gpu_lattice **out,
                                char *message, size_t message_size);
void bm_gpu_lattice_free(bm_gpu_lattice *ctx);

// Fixes the GPU replica fraction for BM_LATTICE_HETERO to gpu_frac in (0, 1),
// or restores shape-keyed adaptive calibration when gpu_frac == 0.0f.
bm_status bm_gpu_lattice_set_split(bm_gpu_lattice *ctx, float gpu_frac);

// Composable zero-wait single-command-buffer encoders. Accept
// MTLStorageModePrivate and MTLStorageModeShared buffers with any 4-byte-
// aligned offset. Validate bounds, overlaps, descriptors, beta and field, and
// pre-allocate scratch BEFORE opening any compute encoder on cb; scratch is
// recycled through a per-slot MTLSharedEvent pool (zero completion handlers).
// Data errors found on the GPU are reported only through summary_buf[3].
//
// Exact output byte lengths:
//   - ising_sweep:      spins_out R*N, obs_out R*16, summary 16
//   - heisenberg_sweep: spins_out R*N*n_comp*4, obs_out R*16, summary 16
//   - su2_sweep:        links_out R*4*V*16, obs_out R*16, summary 16
//   - su3_sweep:        links_out R*4*V*72, obs_out R*16, summary 16
//   - measure:          obs_out R*count*4, summary 16

bm_status bm_gpu_lattice_ising_sweep_f32_encode(
    bm_gpu_lattice *ctx, void *cb, const bm_lattice_ising_desc *desc,
    void *spins_in_buf, size_t spins_in_off, void *spins_out_buf,
    size_t spins_out_off, const float *beta, const float *field,
    void *obs_out_buf, size_t obs_out_off, void *summary_buf,
    size_t summary_off, const bm_lattice_params *params);

bm_status bm_gpu_lattice_heisenberg_sweep_f32_encode(
    bm_gpu_lattice *ctx, void *cb, const bm_lattice_heisenberg_desc *desc,
    void *spins_in_buf, size_t spins_in_off, void *spins_out_buf,
    size_t spins_out_off, const float *beta, const float *field,
    void *obs_out_buf, size_t obs_out_off, void *summary_buf,
    size_t summary_off, const bm_lattice_params *params);

bm_status bm_gpu_lattice_su2_sweep_f32_encode(
    bm_gpu_lattice *ctx, void *cb, const bm_lattice_gauge_desc *desc,
    void *links_in_buf, size_t links_in_off, void *links_out_buf,
    size_t links_out_off, const float *beta, void *obs_out_buf,
    size_t obs_out_off, void *summary_buf, size_t summary_off,
    const bm_lattice_params *params);

bm_status bm_gpu_lattice_su3_sweep_f32_encode(
    bm_gpu_lattice *ctx, void *cb, const bm_lattice_gauge_desc *desc,
    void *links_in_buf, size_t links_in_off, void *links_out_buf,
    size_t links_out_off, const float *beta, void *obs_out_buf,
    size_t obs_out_off, void *summary_buf, size_t summary_off,
    const bm_lattice_params *params);

bm_status bm_gpu_lattice_measure_f32_encode(
    bm_gpu_lattice *ctx, void *cb, const bm_lattice_measure_desc *desc,
    void *config_buf, size_t config_off, const float *field,
    void *obs_out_buf, size_t obs_out_off, void *summary_buf,
    size_t summary_off, const bm_lattice_params *params);

// Synchronous operations honoring ctx's bm_lattice_mode. BM_LATTICE_CPU and
// BM_LATTICE_HETERO reject MTLStorageModePrivate on every active buffer slot
// with BM_ERR_ARG; BM_LATTICE_GPU and BM_LATTICE_AUTO run private buffers on
// the device at every shape. Thread-safe for concurrent callers sharing ctx.

bm_status bm_gpu_lattice_ising_sweep_f32(bm_gpu_lattice *ctx,
                                         const bm_lattice_ising_desc *desc,
                                         void *spins_in_buf,
                                         void *spins_out_buf,
                                         const float *beta, const float *field,
                                         void *obs_out_buf,
                                         const bm_lattice_params *params,
                                         bm_lattice_info *info);

bm_status bm_gpu_lattice_heisenberg_sweep_f32(
    bm_gpu_lattice *ctx, const bm_lattice_heisenberg_desc *desc,
    void *spins_in_buf, void *spins_out_buf, const float *beta,
    const float *field, void *obs_out_buf, const bm_lattice_params *params,
    bm_lattice_info *info);

bm_status bm_gpu_lattice_su2_sweep_f32(bm_gpu_lattice *ctx,
                                       const bm_lattice_gauge_desc *desc,
                                       void *links_in_buf, void *links_out_buf,
                                       const float *beta, void *obs_out_buf,
                                       const bm_lattice_params *params,
                                       bm_lattice_info *info);

bm_status bm_gpu_lattice_su3_sweep_f32(bm_gpu_lattice *ctx,
                                       const bm_lattice_gauge_desc *desc,
                                       void *links_in_buf, void *links_out_buf,
                                       const float *beta, void *obs_out_buf,
                                       const bm_lattice_params *params,
                                       bm_lattice_info *info);

bm_status bm_gpu_lattice_measure_f32(bm_gpu_lattice *ctx,
                                     const bm_lattice_measure_desc *desc,
                                     void *config_buf, const float *field,
                                     void *obs_out_buf,
                                     const bm_lattice_params *params,
                                     bm_lattice_info *info);

#ifdef __cplusplus
}
#endif

#endif
