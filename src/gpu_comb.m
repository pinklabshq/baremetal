// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include "linalg_pool.h"
#include <baremetal/comb.h>
#include <baremetal/timing.h>

#define HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range workers from src/cpu_comb.c.
HIDDEN bm_status bm_comb_sb_prepare_inputs(
    uint32_t n, const float *J, const float *h, float c0_user, int need_c0,
    const float **J_use_out, const float **h_use_out, float **J_owned_out,
    float **h_owned_out, int *scale_exp_out, float *c0_scaled_out);
HIDDEN bm_status bm_comb_cpu_sb_range(const bm_comb_sb_desc *desc,
                                      const float *J_s, const float *h_s,
                                      int scale_exp, float c0_s, uint32_t r0,
                                      uint32_t r1, int8_t *spins_out,
                                      float *energies_out, uint32_t threads);
HIDDEN void bm_comb_cpu_pt_init_range(uint32_t n, uint64_t seed,
                                      const float *J_s, const float *h_s,
                                      const int8_t *init_spins, uint32_t r0,
                                      uint32_t r1, int8_t *spins, float *h_loc,
                                      double *energies);
HIDDEN double bm_comb_cpu_pt_exact_energy(uint32_t n, const float *J_s,
                                          const float *h_s, const int8_t *s);
HIDDEN bm_status bm_comb_cpu_pt_epoch_range(
    uint32_t n, uint64_t seed, int scale_exp, const float *J_s,
    const float *h_s, const double *beta_of_rep, const uint32_t *temp_of_rep,
    uint32_t r0, uint32_t r1, uint32_t sweep_base, uint32_t n_sweeps,
    int8_t *spins, float *h_loc, double *energies, double *mean_e_acc,
    uint32_t threads);
HIDDEN void bm_comb_pt_swap_step(uint32_t R, uint64_t seed, uint32_t swap_idx,
                                 int scale_exp, const double *betas,
                                 const double *energies, uint32_t *rep_of_temp,
                                 uint32_t *temp_of_rep, double *beta_of_rep);
HIDDEN bm_status bm_comb_cpu_tsp_range(const bm_comb_tsp_desc *desc,
                                       const float *geom,
                                       const uint32_t *init_tours,
                                       int shared_se, uint32_t b0, uint32_t b1,
                                       uint32_t *tours_out, float *lengths_out,
                                       uint32_t *converged_out,
                                       uint32_t *iters_out, uint32_t threads);
HIDDEN bm_status bm_comb_cpu_lap_range(uint32_t n, const float *cost,
                                       uint32_t b0, uint32_t b1,
                                       uint32_t *assign_out, float *u_out,
                                       float *v_out, float *total_cost_out,
                                       uint32_t threads);
HIDDEN bm_status bm_comb_cpu_sat_range(const bm_comb_sat_desc *desc,
                                       const uint32_t *clause_ptr,
                                       const int32_t *clause_lits, uint32_t r0,
                                       uint32_t r1, uint8_t *assign_out,
                                       uint32_t *unsat_out, uint32_t *flips_out,
                                       uint32_t threads);
HIDDEN bm_status bm_comb_cpu_maxflow_range(
    const bm_comb_maxflow_desc *desc, const uint32_t *row_ptr,
    const uint32_t *col_idx, const float *cap, uint32_t b0, uint32_t b1,
    float *flow_out, float *max_flow_out, uint8_t *cut_mask_out,
    uint32_t threads);

// ---------------------------------------------------------------------------
// Constants, helpers, and validation
// ---------------------------------------------------------------------------

#define COMB_SPIN_TIMEOUT_NS 60000000000ull
#define COMB_TG 256u
#define COMB_ST_RANGE 1u
#define COMB_ST_NONFIN 2u

#define COMB_HETERO_CAL_CALLS 2u
#define COMB_HETERO_RATE_WEIGHT 0.25
#define COMB_HETERO_SNAP_RATIO 1.35
#define COMB_HETERO_OH_CAP_NS 200000ull
#define COMB_HETERO_MIN_FRAC 0.08
#define COMB_HETERO_MAX_FRAC 0.992
#define COMB_HETERO_HYSTERESIS 0.015
#define COMB_HETERO_INIT_FRAC 0.72
#define COMB_HETERO_RECAL_CALLS 64u
#define COMB_HETERO_PROBE_SHIFT_MAX 6u
#define COMB_HETERO_CLEAR_WIN 0.60
#define COMB_HETERO_WALL_CREEP 1.0625

enum {
    COP_SB = 0,
    COP_PT = 1,
    COP_TSP = 2,
    COP_LAP = 3,
    COP_SAT = 4,
    COP_MF = 5,
    COP_COUNT = 6
};

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_comb_mode m)
{
    return m >= BM_COMB_AUTO && m <= BM_COMB_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// 4-byte aligned range check with strict 32-bit offset wraparound guard.
static inline int check_range(id<MTLBuffer> buf, id<MTLDevice> dev, size_t off,
                              uint64_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > (uint64_t)(buf.length - off)) return 0;
    if (need > (uint64_t)UINT32_MAX || off > (uint64_t)UINT32_MAX - need) {
        return 0;
    }
    return 1;
}

typedef struct comb_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    uint64_t len;
} comb_mtl_range;

static inline int mtl_ranges_overlap(comb_mtl_range a, comb_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0ull || b.len == 0ull ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (uint64_t)(b.off - a.off) < a.len;
    return (uint64_t)(a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const comb_mtl_range *outs, size_t n_outs,
                              const comb_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0ull) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static inline uint32_t div_up_u32(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
}

static inline uint64_t align_up_u64(uint64_t v, uint64_t a)
{
    return (v + a - 1ull) / a * a;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        const uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    const uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return 0ull;
    return (a / gcd_u64(a, b)) * b;
}

static uint64_t mix_key(uint64_t a, uint64_t b, uint64_t c, uint64_t d)
{
    uint64_t h = a * 0x9e3779b97f4a7c15ull;
    h ^= (b + 0xbf58476d1ce4e5b9ull + (h << 6) + (h >> 2));
    h ^= (c + 0x94d049bb133111ebull + (h << 6) + (h >> 2));
    h ^= (d + 0x517cc1b727220a95ull + (h << 6) + (h >> 2));
    h ^= h >> 30;
    h *= 0xbf58476d1ce4e5b9ull;
    h ^= h >> 27;
    return h == 0ull ? 1ull : h;
}

static uint32_t resolve_threads(const bm_comb_params *params, uint64_t work)
{
    if (params != NULL && params->threads > 0u) return params->threads;
    uint32_t nt = bm_linalg_parts_for((size_t)(work > (1ull << 30) ? (1ull << 30) : work));
    if (nt == 0u) nt = 1u;
    if (nt > BM_COMB_MAX_THREADS) nt = BM_COMB_MAX_THREADS;
    return nt;
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_status(uint32_t f)
{
    if ((f & COMB_ST_NONFIN) != 0u) return BM_ERR_NONFINITE;
    if ((f & COMB_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static void host_stats_f32(const float *vals, uint32_t count, double *rms_out,
                           double *peak_out)
{
    double pk = 0.0;
    for (uint32_t i = 0u; i < count; i++) {
        const double a = fabs((double)vals[i]);
        if (a > pk) pk = a;
    }
    double rms = 0.0;
    if (pk > 0.0 && count > 0u) {
        double ssq = 0.0;
        for (uint32_t i = 0u; i < count; i++) {
            const double r = (double)vals[i] / pk;
            ssq += r * r;
        }
        rms = pk * sqrt(ssq / (double)count);
    }
    *rms_out = rms;
    *peak_out = pk;
}

static void host_stats_u32(const uint32_t *vals, uint32_t count,
                           double *rms_out, double *peak_out)
{
    double pk = 0.0;
    for (uint32_t i = 0u; i < count; i++) {
        const double a = (double)vals[i];
        if (a > pk) pk = a;
    }
    double rms = 0.0;
    if (pk > 0.0 && count > 0u) {
        double ssq = 0.0;
        for (uint32_t i = 0u; i < count; i++) {
            const double r = (double)vals[i] / pk;
            ssq += r * r;
        }
        rms = pk * sqrt(ssq / (double)count);
    }
    *rms_out = rms;
    *peak_out = pk;
}

// ---------------------------------------------------------------------------
// Host / MSL parameter blocks
// ---------------------------------------------------------------------------

typedef struct comb_sb_p {
    uint32_t n;
    uint32_t r;
    uint32_t r_base;
    uint32_t steps;
    uint32_t variant;
    uint32_t has_h;
    float dt;
    float a0;
    float c0_user;
    float a_diff;
    uint32_t k0;
    uint32_t k1;
} comb_sb_p;

typedef struct comb_pt_p {
    uint32_t n;
    uint32_t r;
    uint32_t r_base;
    uint32_t total_sweeps;
    uint32_t sweep_base;
    uint32_t epoch_sweeps;
    uint32_t swap_idx;
    uint32_t has_h;
    uint32_t has_init;
    uint32_t has_mean;
    float beta_min;
    float beta_max;
    uint32_t k0;
    uint32_t k1;
} comb_pt_p;

typedef struct comb_tsp_p {
    uint32_t n;
    uint32_t batch;
    uint32_t b_base;
    uint32_t max_iters;
    uint32_t kind;
    uint32_t flags;
    uint32_t has_init;
    uint32_t has_conv;
    uint32_t has_iters;
    uint32_t k0;
    uint32_t k1;
    uint32_t pad;
} comb_tsp_p;

typedef struct comb_lap_p {
    uint32_t n;
    uint32_t batch;
    uint32_t has_u;
    uint32_t has_v;
} comb_lap_p;

typedef struct comb_sat_p {
    uint32_t n_vars;
    uint32_t n_clauses;
    uint32_t nnz;
    uint32_t replicas;
    uint32_t r_base;
    uint32_t max_flips;
    uint32_t mode;
    uint32_t has_flips;
    float param_cb;
    float param_eps;
    uint32_t k0;
    uint32_t k1;
} comb_sat_p;

typedef struct comb_mf_p {
    uint32_t V;
    uint32_t E;
    uint32_t batch;
    uint32_t source;
    uint32_t sink;
    uint32_t q_shift;
    uint32_t phase; // 0 = phase 1 (to t), 1 = phase 2 (return to s)
    uint32_t bfs_lvl;
    uint32_t has_cut;
    uint32_t n_blocks;
    uint32_t pad0;
    uint32_t pad1;
} comb_mf_p;

typedef struct comb_sum_p {
    uint32_t count;
    uint32_t vec_bytes;
    uint32_t mode; // 0 = min f32, 1 = max f32, 2 = min u32
    uint32_t has_best_vec;
    uint32_t has_best_val;
    uint32_t has_summary;
    uint32_t pad0;
    uint32_t pad1;
} comb_sum_p;

_Static_assert(sizeof(comb_sb_p) == 48u, "comb_sb_p layout");
_Static_assert(sizeof(comb_pt_p) == 56u, "comb_pt_p layout");
_Static_assert(sizeof(comb_tsp_p) == 48u, "comb_tsp_p layout");
_Static_assert(sizeof(comb_lap_p) == 16u, "comb_lap_p layout");
_Static_assert(BM_COMB_LAP_MAX_N <= 2048u,
               "LAP_TG_MAX_N in the lap_global MSL must cover BM_COMB_LAP_MAX_N");
_Static_assert(sizeof(comb_sat_p) == 48u, "comb_sat_p layout");
_Static_assert(sizeof(comb_mf_p) == 48u, "comb_mf_p layout");
_Static_assert(sizeof(comb_sum_p) == 32u, "comb_sum_p layout");

// ---------------------------------------------------------------------------
// Runtime-compiled MSL shaders (MTLMathModeSafe)
// ---------------------------------------------------------------------------

static NSString *comb_msl_common(void)
{
    return @
    "#include <metal_stdlib>\n"
    "#include <metal_simdgroup_matrix>\n"
    "using namespace metal;\n"
    "\n"
    "#define TG 256u\n"
    "#define ST_RANGE 1u\n"
    "#define ST_NONFIN 2u\n"
    "\n"
    "struct SbP {\n"
    "    uint n, r, r_base, steps, variant, has_h;\n"
    "    float dt, a0, c0_user, a_diff;\n"
    "    uint k0, k1;\n"
    "};\n"
    "struct PtP {\n"
    "    uint n, r, r_base, total_sweeps, sweep_base, epoch_sweeps;\n"
    "    uint swap_idx, has_h, has_init, has_mean;\n"
    "    float beta_min, beta_max;\n"
    "    uint k0, k1;\n"
    "};\n"
    "struct TspP {\n"
    "    uint n, batch, b_base, max_iters, kind, flags;\n"
    "    uint has_init, has_conv, has_iters, k0, k1, pad;\n"
    "};\n"
    "struct LapP { uint n, batch, has_u, has_v; };\n"
    "struct SatP {\n"
    "    uint n_vars, n_clauses, nnz, replicas, r_base, max_flips;\n"
    "    uint mode, has_flips;\n"
    "    float param_cb, param_eps;\n"
    "    uint k0, k1;\n"
    "};\n"
    "struct MfP {\n"
    "    uint V, E, batch, source, sink, q_shift, phase, bfs_lvl;\n"
    "    uint has_cut, n_blocks, pad0, pad1;\n"
    "};\n"
    "struct SumP {\n"
    "    uint count, vec_bytes, mode, has_best_vec;\n"
    "    uint has_best_val, has_summary, pad0, pad1;\n"
    "};\n"
    "\n"
    "static inline uint4 philox4x32_10(uint c0, uint c1, uint c2, uint c3,\n"
    "                                  uint k0, uint k1)\n"
    "{\n"
    "    const uint M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;\n"
    "    const uint W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;\n"
    "    for (uint s = 0u; s < 10u; s++) {\n"
    "        const uint p0_lo = M0 * c0, p0_hi = mulhi(M0, c0);\n"
    "        const uint p1_lo = M1 * c2, p1_hi = mulhi(M1, c2);\n"
    "        const uint n0 = p1_hi ^ c1 ^ k0;\n"
    "        const uint n1 = p1_lo;\n"
    "        const uint n2 = p0_hi ^ c3 ^ k1;\n"
    "        const uint n3 = p0_lo;\n"
    "        c0 = n0; c1 = n1; c2 = n2; c3 = n3;\n"
    "        k0 += W0; k1 += W1;\n"
    "    }\n"
    "    return uint4(c0, c1, c2, c3);\n"
    "}\n"
    "\n"
    "static inline float u32_to_u01(uint w)\n"
    "{\n"
    "    return float((w >> 8) | 1u) * 5.9604644775390625e-8f;\n"
    "}\n"
    "\n"
    "static inline uint ballot_u32(bool p)\n"
    "{\n"
    "    return uint(static_cast<simd_vote::vote_t>(simd_ballot(p)));\n"
    "}\n"
    "\n"
    "static inline void two_sum(thread float &hi, thread float &lo, float v)\n"
    "{\n"
    "    const float s = hi + v;\n"
    "    const float bp = s - hi;\n"
    "    lo += (hi - (s - bp)) + (v - bp);\n"
    "    hi = s;\n"
    "}\n"
    "\n"
    "static inline void ssq_add(thread float &sc, thread float &ssq, float v)\n"
    "{\n"
    "    const float a = fabs(v);\n"
    "    if (!isfinite(a) || !isfinite(sc)) {\n"
    "        sc = (isnan(a) || isnan(sc)) ? NAN : INFINITY;\n"
    "        ssq = 1.0f;\n"
    "        return;\n"
    "    }\n"
    "    if (a == 0.0f) return;\n"
    "    if (a > sc) {\n"
    "        const float r = sc / a;\n"
    "        ssq = fma(ssq, r * r, 1.0f);\n"
    "        sc = a;\n"
    "    } else {\n"
    "        const float r = a / sc;\n"
    "        ssq = fma(r, r, ssq);\n"
    "    }\n"
    "}\n"
    "\n"
    "static inline void ssq_merge(thread float &sc, thread float &ssq,\n"
    "                             float s2, float q2)\n"
    "{\n"
    "    if (!isfinite(sc) || !isfinite(s2)) {\n"
    "        sc = (isnan(sc) || isnan(s2)) ? NAN : INFINITY;\n"
    "        ssq = 1.0f;\n"
    "        return;\n"
    "    }\n"
    "    if (s2 == 0.0f) return;\n"
    "    if (s2 > sc) {\n"
    "        const float r = sc / s2;\n"
    "        ssq = fma(ssq, r * r, q2);\n"
    "        sc = s2;\n"
    "    } else if (sc > 0.0f) {\n"
    "        const float r = s2 / sc;\n"
    "        ssq = fma(q2, r * r, ssq);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Unified summary & best-element extractor (scaled ssq_add/ssq_merge).\n"
    "kernel void comb_summary(device const float *vals_f [[buffer(0)]],\n"
    "                         device const uint *vals_u [[buffer(1)]],\n"
    "                         device const uchar *vecs [[buffer(2)]],\n"
    "                         device uchar *best_vec [[buffer(3)]],\n"
    "                         device float *best_val_f [[buffer(4)]],\n"
    "                         device uint *best_val_u [[buffer(5)]],\n"
    "                         device float *sum_out [[buffer(6)]],\n"
    "                         device const uint *status_buf [[buffer(7)]],\n"
    "                         constant SumP &P [[buffer(8)]],\n"
    "                         uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const uint pre_st = status_buf[0];\n"
    "    if (pre_st != 0u) {\n"
    "        if (tid == 0u && P.has_summary != 0u) {\n"
    "            sum_out[0] = 0.0f;\n"
    "            sum_out[1] = 0.0f;\n"
    "            sum_out[2] = 0.0f;\n"
    "            sum_out[3] = (pre_st & ST_NONFIN) != 0u ? 1.0f : 2.0f;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    threadgroup float t_pk[TG], t_sq[TG], t_bf[TG];\n"
    "    threadgroup uint t_bu[TG], t_bi[TG];\n"
    "    float pk = 0.0f, sq = 0.0f;\n"
    "    float bf = (P.mode == 1u) ? -INFINITY : INFINITY;\n"
    "    uint bu = 0xFFFFFFFFu;\n"
    "    uint bi = 0xFFFFFFFFu;\n"
    "    uint bad = 0u;\n"
    "    for (uint i = tid; i < P.count; i += TG) {\n"
    "        if (P.mode == 2u) {\n"
    "            const uint vu = vals_u[i];\n"
    "            ssq_add(pk, sq, float(vu));\n"
    "            if (vu < bu || (vu == bu && i < bi)) { bu = vu; bi = i; }\n"
    "        } else {\n"
    "            const float vf = vals_f[i];\n"
    "            if (!isfinite(vf)) bad = ST_NONFIN;\n"
    "            ssq_add(pk, sq, vf);\n"
    "            if (P.mode == 0u) {\n"
    "                if (bi == 0xFFFFFFFFu || vf < bf || (vf == bf && i < bi)) {\n"
    "                    bf = vf; bi = i;\n"
    "                }\n"
    "            } else {\n"
    "                if (bi == 0xFFFFFFFFu || vf > bf || (vf == bf && i < bi)) {\n"
    "                    bf = vf; bi = i;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    t_pk[tid] = pk; t_sq[tid] = sq;\n"
    "    t_bf[tid] = bf; t_bu[tid] = bu; t_bi[tid] = bi;\n"
    "    threadgroup uint t_bad[TG];\n"
    "    t_bad[tid] = bad;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    threadgroup uint win_idx;\n"
    "    if (tid == 0u) {\n"
    "        float gpk = 0.0f, gsq = 0.0f;\n"
    "        float gbf = (P.mode == 1u) ? -INFINITY : INFINITY;\n"
    "        uint gbu = 0xFFFFFFFFu, gbi = 0u;\n"
    "        uint gbad = status_buf[0];\n"
    "        bool has_any = false;\n"
    "        for (uint q = 0u; q < TG; q++) {\n"
    "            ssq_merge(gpk, gsq, t_pk[q], t_sq[q]);\n"
    "            gbad |= t_bad[q];\n"
    "            if (t_bi[q] == 0xFFFFFFFFu) continue;\n"
    "            if (P.mode == 2u) {\n"
    "                if (!has_any || t_bu[q] < gbu || (t_bu[q] == gbu && t_bi[q] < gbi)) {\n"
    "                    gbu = t_bu[q]; gbi = t_bi[q]; has_any = true;\n"
    "                }\n"
    "            } else if (P.mode == 0u) {\n"
    "                if (!has_any || t_bf[q] < gbf || (t_bf[q] == gbf && t_bi[q] < gbi)) {\n"
    "                    gbf = t_bf[q]; gbi = t_bi[q]; has_any = true;\n"
    "                }\n"
    "            } else {\n"
    "                if (!has_any || t_bf[q] > gbf || (t_bf[q] == gbf && t_bi[q] < gbi)) {\n"
    "                    gbf = t_bf[q]; gbi = t_bi[q]; has_any = true;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        win_idx = gbi;\n"
    "        if (P.has_best_val != 0u) {\n"
    "            if (P.mode == 2u) best_val_u[0] = gbu;\n"
    "            else best_val_f[0] = gbf;\n"
    "        }\n"
    "        if (P.has_summary != 0u) {\n"
    "            const float rms = gpk * sqrt(gsq / float(max(P.count, 1u)));\n"
    "            sum_out[0] = rms;\n"
    "            sum_out[1] = gpk;\n"
    "            sum_out[2] = (P.mode == 2u) ? float(gbu) : gbf;\n"
    "            sum_out[3] = (gbad & ST_NONFIN) != 0u ? 1.0f\n"
    "                       : ((gbad & ST_RANGE) != 0u ? 2.0f : 0.0f);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (P.has_best_vec != 0u && P.vec_bytes > 0u) {\n"
    "        const ulong base = (ulong)win_idx * (ulong)P.vec_bytes;\n"
    "        for (uint k = tid; k < P.vec_bytes; k += TG) {\n"
    "            best_vec[k] = vecs[base + k];\n"
    "        }\n"
    "    }\n"
    "}\n";
}

static NSString *comb_msl_sb_pt(void)
{
    return @
    "\n"
    "// -------------------------------------------------------------------\n"
    "// 1 & 2. Shared J/h multi-TG scanner + Simulated Bifurcation + Parallel Tempering\n"
    "// meta_i[0]=flags, meta_i[1]=scale_exp, meta_f[0]=c0_s\n"
    "// -------------------------------------------------------------------\n"
    "kernel void sb_scan_jh_blk(device const float *J [[buffer(0)]],\n"
    "                           device const float *h [[buffer(1)]],\n"
    "                           device float4 *blk_out [[buffer(2)]],\n"
    "                           constant SbP &P [[buffer(3)]],\n"
    "                           uint tgid [[threadgroup_position_in_grid]],\n"
    "                           uint ntgs [[threadgroups_per_grid]],\n"
    "                           uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const uint N = P.n;\n"
    "    const bool want_sq = (P.c0_user == 0.0f && N > 1u);\n"
    "    float mx = 0.0f, sc = 0.0f, sq = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    for (uint i = tgid; i < N; i += ntgs) {\n"
    "        device const float *jr = J + (ulong)i * N;\n"
    "        for (uint j = tid; j < N; j += TG) {\n"
    "            const float v = jr[j];\n"
    "            if (!isfinite(v)) bad |= ST_NONFIN;\n"
    "            else {\n"
    "                mx = fmax(mx, fabs(v));\n"
    "                if (want_sq && j != i) ssq_add(sc, sq, v);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (tgid == 0u && P.has_h != 0u) {\n"
    "        for (uint i = tid; i < N; i += TG) {\n"
    "            const float v = h[i];\n"
    "            if (!isfinite(v)) bad |= ST_NONFIN;\n"
    "            else mx = fmax(mx, fabs(v));\n"
    "        }\n"
    "    }\n"
    "    threadgroup float t_mx[TG], t_sc[TG], t_sq[TG];\n"
    "    threadgroup uint t_bad[TG];\n"
    "    t_mx[tid] = mx; t_sc[tid] = sc; t_sq[tid] = sq; t_bad[tid] = bad;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float gmx = 0.0f, gsc = 0.0f, gsq = 0.0f;\n"
    "        uint gbad = 0u;\n"
    "        for (uint q = 0u; q < TG; q++) {\n"
    "            gmx = fmax(gmx, t_mx[q]);\n"
    "            gbad |= t_bad[q];\n"
    "            ssq_merge(gsc, gsq, t_sc[q], t_sq[q]);\n"
    "        }\n"
    "        blk_out[tgid] = float4(gmx, gsc, gsq, as_type<float>(gbad));\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void sb_scan_jh_fin(device const float4 *blk_in [[buffer(0)]],\n"
    "                           device atomic_uint *meta_i [[buffer(1)]],\n"
    "                           device float *meta_f [[buffer(2)]],\n"
    "                           constant SbP &P [[buffer(3)]],\n"
    "                           constant uint &n_blk [[buffer(4)]],\n"
    "                           uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (tid != 0u) return;\n"
    "    float gmx = 0.0f, gsc = 0.0f, gsq = 0.0f;\n"
    "    uint gbad = 0u;\n"
    "    for (uint q = 0u; q < n_blk; q++) {\n"
    "        const float4 b = blk_in[q];\n"
    "        gmx = fmax(gmx, b.x);\n"
    "        ssq_merge(gsc, gsq, b.y, b.z);\n"
    "        gbad |= as_type<uint>(b.w);\n"
    "    }\n"
    "    int se = 0;\n"
    "    if (gmx > 0.0f && (gmx < 1e-8f || gmx > 1e8f)) {\n"
    "        (void)frexp(gmx, se);\n"
    "    }\n"
    "    float c0_s = 0.5f;\n"
    "    if (!isfinite(P.dt * P.a0)) gbad |= ST_NONFIN;\n"
    "    if (P.c0_user > 0.0f) {\n"
    "        c0_s = ldexp(P.c0_user, se);\n"
    "        if (!isfinite(c0_s)) gbad |= ST_NONFIN;\n"
    "    } else if (gbad == 0u && P.n > 1u && gsc > 0.0f && gsq > 0.0f) {\n"
    "        const float sc_s = ldexp(gsc, -se);\n"
    "        const float rms_off = sc_s * sqrt((gsq / float(P.n)) / float(P.n - 1u));\n"
    "        if (rms_off > 0.0f) c0_s = 0.5f / (rms_off * sqrt(float(P.n)));\n"
    "    }\n"
    "    atomic_store_explicit(&meta_i[0], gbad, memory_order_relaxed);\n"
    "    atomic_store_explicit(&meta_i[1], as_type<uint>(se), memory_order_relaxed);\n"
    "    meta_f[0] = c0_s;\n"
    "}\n"
    "\n"
    "kernel void sb_scale_init(device const float *J [[buffer(0)]],\n"
    "                          device const float *h [[buffer(1)]],\n"
    "                          device float *J_s [[buffer(2)]],\n"
    "                          device float *h_s [[buffer(3)]],\n"
    "                          device float *X [[buffer(4)]],\n"
    "                          device float *Y [[buffer(5)]],\n"
    "                          device const uint *meta_i [[buffer(6)]],\n"
    "                          constant SbP &P [[buffer(7)]],\n"
    "                          uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (meta_i[0] != 0u) return;\n"
    "    const int se = as_type<int>(meta_i[1]);\n"
    "    const ulong stride = (ulong)TG * 256u;\n"
    "    if (se != 0) {\n"
    "        const ulong nn = (ulong)P.n * (ulong)P.n;\n"
    "        for (ulong k = gid; k < nn; k += stride) {\n"
    "            J_s[k] = ldexp(J[k], -se);\n"
    "        }\n"
    "        if (P.has_h != 0u) {\n"
    "            for (uint i = gid; i < P.n; i += uint(stride)) {\n"
    "                h_s[i] = ldexp(h[i], -se);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    const ulong nr = (ulong)P.n * (ulong)P.r;\n"
    "    for (ulong k = gid; k < nr; k += stride) {\n"
    "        const uint i = uint(k / P.r);\n"
    "        const uint loc = uint(k - (ulong)i * P.r);\n"
    "        const uint4 rw = philox4x32_10(i, P.r_base + loc, 0x53423031u, 0u, P.k0, P.k1);\n"
    "        X[k] = 0.0f;\n"
    "        Y[k] = 0.2f * u32_to_u01(rw.x) - 0.1f;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Fused simdgroup_float8x8 GEMM (32x32x16, 4 simdgroups) + symplectic Euler + walls.\n"
    "kernel void sb_step_mma32(device const float *J [[buffer(0)]],\n"
    "                          device const float *h [[buffer(1)]],\n"
    "                          device const float *J_s [[buffer(2)]],\n"
    "                          device const float *h_s [[buffer(3)]],\n"
    "                          device const float *X_in [[buffer(4)]],\n"
    "                          device float *X_out [[buffer(5)]],\n"
    "                          device float *Y [[buffer(6)]],\n"
    "                          device atomic_uint *meta_i [[buffer(7)]],\n"
    "                          device const float *meta_f [[buffer(8)]],\n"
    "                          constant SbP &P [[buffer(9)]],\n"
    "                          uint2 tg [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]],\n"
    "                          uint sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    if (atomic_load_explicit(&meta_i[0], memory_order_relaxed) != 0u) return;\n"
    "    const int se = as_type<int>(atomic_load_explicit(&meta_i[1], memory_order_relaxed));\n"
    "    device const float *Jp = (se == 0) ? J : J_s;\n"
    "    device const float *hp = (se == 0) ? h : h_s;\n"
    "    const uint row0 = tg.y * 32u;\n"
    "    const uint col0 = tg.x * 32u;\n"
    "    const uint N = P.n, R = P.r;\n"
    "    const bool disc = (P.variant == 1u);\n"
    "    threadgroup float As[32][20];\n"
    "    threadgroup float Bs[16][36];\n"
    "    threadgroup float Cs[32][36];\n"
    "\n"
    "    const uint sg_r = (sg >> 1) * 16u;\n"
    "    const uint sg_c = (sg & 1u) * 16u;\n"
    "    simdgroup_float8x8 acc00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 acc01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 acc10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 acc11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    for (uint k0 = 0u; k0 < N; k0 += 16u) {\n"
    "        for (uint e = tid; e < 512u; e += 128u) {\n"
    "            const uint lr = e >> 4, lc = e & 15u;\n"
    "            const uint gr = row0 + lr, gc = k0 + lc;\n"
    "            As[lr][lc] = (gr < N && gc < N) ? Jp[(ulong)gr * N + gc] : 0.0f;\n"
    "        }\n"
    "        for (uint e = tid; e < 512u; e += 128u) {\n"
    "            const uint lr = e >> 5, lc = e & 31u;\n"
    "            const uint gr = k0 + lr, gc = col0 + lc;\n"
    "            float v = (gr < N && gc < R) ? X_in[(ulong)gr * R + gc] : 0.0f;\n"
    "            if (disc && gr < N && gc < R) v = (v >= 0.0f) ? 1.0f : -1.0f;\n"
    "            Bs[lr][lc] = v;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "            simdgroup_float8x8 a0, a1, b0, b1;\n"
    "            simdgroup_load(a0, &As[sg_r][kk], 20u);\n"
    "            simdgroup_load(a1, &As[sg_r + 8u][kk], 20u);\n"
    "            simdgroup_load(b0, &Bs[kk][sg_c], 36u);\n"
    "            simdgroup_load(b1, &Bs[kk][sg_c + 8u], 36u);\n"
    "            simdgroup_multiply_accumulate(acc00, a0, b0, acc00);\n"
    "            simdgroup_multiply_accumulate(acc01, a0, b1, acc01);\n"
    "            simdgroup_multiply_accumulate(acc10, a1, b0, acc10);\n"
    "            simdgroup_multiply_accumulate(acc11, a1, b1, acc11);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    simdgroup_store(acc00, &Cs[sg_r][sg_c], 36u);\n"
    "    simdgroup_store(acc01, &Cs[sg_r][sg_c + 8u], 36u);\n"
    "    simdgroup_store(acc10, &Cs[sg_r + 8u][sg_c], 36u);\n"
    "    simdgroup_store(acc11, &Cs[sg_r + 8u][sg_c + 8u], 36u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    const float c0 = meta_f[0];\n"
    "    const float dt = P.dt, dt_a0 = dt * P.a0, nad = -P.a_diff;\n"
    "    uint bad = 0u;\n"
    "    for (uint e = tid; e < 1024u; e += 128u) {\n"
    "        const uint lr = e >> 5, lc = e & 31u;\n"
    "        const uint gr = row0 + lr, gc = col0 + lc;\n"
    "        if (gr >= N || gc >= R) continue;\n"
    "        const ulong idx = (ulong)gr * R + gc;\n"
    "        const float xv = X_in[idx];\n"
    "        const float hi = (P.has_h != 0u) ? hp[gr] : 0.0f;\n"
    "        const float force = fma(nad, xv, c0 * (Cs[lr][lc] + hi));\n"
    "        float yn = fma(dt, force, Y[idx]);\n"
    "        float xn = fma(dt_a0, yn, xv);\n"
    "        if (fabs(xn) > 1.0f) {\n"
    "            xn = (xn >= 0.0f) ? 1.0f : -1.0f;\n"
    "            yn = 0.0f;\n"
    "        }\n"
    "        if (!isfinite(xn) || !isfinite(yn)) bad = ST_NONFIN;\n"
    "        Y[idx] = yn;\n"
    "        X_out[idx] = xn;\n"
    "    }\n"
    "    if (bad != 0u) atomic_fetch_or_explicit(&meta_i[0], ST_NONFIN, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// Fused simdgroup_float8x8 GEMM (64x32x16, 4 simdgroups) for general / dSB N >= 512.\n"
    "kernel void sb_step_mma64(device const float *J [[buffer(0)]],\n"
    "                          device const float *h [[buffer(1)]],\n"
    "                          device const float *J_s [[buffer(2)]],\n"
    "                          device const float *h_s [[buffer(3)]],\n"
    "                          device const float *X_in [[buffer(4)]],\n"
    "                          device float *X_out [[buffer(5)]],\n"
    "                          device float *Y [[buffer(6)]],\n"
    "                          device atomic_uint *meta_i [[buffer(7)]],\n"
    "                          device const float *meta_f [[buffer(8)]],\n"
    "                          constant SbP &P [[buffer(9)]],\n"
    "                          uint2 tg [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]],\n"
    "                          uint sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    if (atomic_load_explicit(&meta_i[0], memory_order_relaxed) != 0u) return;\n"
    "    const int se = as_type<int>(atomic_load_explicit(&meta_i[1], memory_order_relaxed));\n"
    "    device const float *Jp = (se == 0) ? J : J_s;\n"
    "    device const float *hp = (se == 0) ? h : h_s;\n"
    "    const uint row0 = tg.y * 64u;\n"
    "    const uint col0 = tg.x * 32u;\n"
    "    const uint N = P.n, R = P.r;\n"
    "    const bool disc = (P.variant == 1u);\n"
    "    threadgroup float As[64][20];\n"
    "    threadgroup float Bs[16][36];\n"
    "    threadgroup float Cs[64][36];\n"
    "\n"
    "    const uint sg_r = (sg >> 1) * 32u;\n"
    "    const uint sg_c = (sg & 1u) * 16u;\n"
    "    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    const bool full_row = (row0 + 64u <= N);\n"
    "    const bool full_col = (col0 + 32u <= R);\n"
    "    for (uint k0 = 0u; k0 < N; k0 += 16u) {\n"
    "        const bool full_k = (k0 + 16u <= N);\n"
    "        if (full_row && full_k) {\n"
    "            for (uint q = 0u; q < 2u; q++) {\n"
    "                const uint idx4 = tid + q * 128u;\n"
    "                const uint lr = idx4 >> 2, lc4 = (idx4 & 3u) << 2;\n"
    "                device const float *src = Jp + (ulong)(row0 + lr) * N + k0 + lc4;\n"
    "                As[lr][lc4] = src[0]; As[lr][lc4 + 1u] = src[1];\n"
    "                As[lr][lc4 + 2u] = src[2]; As[lr][lc4 + 3u] = src[3];\n"
    "            }\n"
    "        } else {\n"
    "            for (uint e = tid; e < 1024u; e += 128u) {\n"
    "                const uint lr = e >> 4, lc = e & 15u;\n"
    "                const uint gr = row0 + lr, gc = k0 + lc;\n"
    "                As[lr][lc] = (gr < N && gc < N) ? Jp[(ulong)gr * N + gc] : 0.0f;\n"
    "            }\n"
    "        }\n"
    "        if (full_col && full_k) {\n"
    "            const uint lr = tid >> 3, lc4 = (tid & 7u) << 2;\n"
    "            device const float *src = X_in + (ulong)(k0 + lr) * R + col0 + lc4;\n"
    "            float v0 = src[0], v1 = src[1], v2 = src[2], v3 = src[3];\n"
    "            if (disc) {\n"
    "                v0 = (v0 >= 0.0f) ? 1.0f : -1.0f;\n"
    "                v1 = (v1 >= 0.0f) ? 1.0f : -1.0f;\n"
    "                v2 = (v2 >= 0.0f) ? 1.0f : -1.0f;\n"
    "                v3 = (v3 >= 0.0f) ? 1.0f : -1.0f;\n"
    "            }\n"
    "            Bs[lr][lc4] = v0; Bs[lr][lc4 + 1u] = v1;\n"
    "            Bs[lr][lc4 + 2u] = v2; Bs[lr][lc4 + 3u] = v3;\n"
    "        } else {\n"
    "            for (uint e = tid; e < 512u; e += 128u) {\n"
    "                const uint lr = e >> 5, lc = e & 31u;\n"
    "                const uint gr = k0 + lr, gc = col0 + lc;\n"
    "                float v = (gr < N && gc < R) ? X_in[(ulong)gr * R + gc] : 0.0f;\n"
    "                if (disc && gr < N && gc < R) v = (v >= 0.0f) ? 1.0f : -1.0f;\n"
    "                Bs[lr][lc] = v;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (uint kk = 0u; kk < 16u; kk += 8u) {\n"
    "            simdgroup_float8x8 a0, a1, a2, a3, b0, b1;\n"
    "            simdgroup_load(a0, &As[sg_r][kk], 20u);\n"
    "            simdgroup_load(a1, &As[sg_r + 8u][kk], 20u);\n"
    "            simdgroup_load(a2, &As[sg_r + 16u][kk], 20u);\n"
    "            simdgroup_load(a3, &As[sg_r + 24u][kk], 20u);\n"
    "            simdgroup_load(b0, &Bs[kk][sg_c], 36u);\n"
    "            simdgroup_load(b1, &Bs[kk][sg_c + 8u], 36u);\n"
    "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "            simdgroup_multiply_accumulate(c20, a2, b0, c20);\n"
    "            simdgroup_multiply_accumulate(c21, a2, b1, c21);\n"
    "            simdgroup_multiply_accumulate(c30, a3, b0, c30);\n"
    "            simdgroup_multiply_accumulate(c31, a3, b1, c31);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    simdgroup_store(c00, &Cs[sg_r][sg_c], 36u);\n"
    "    simdgroup_store(c01, &Cs[sg_r][sg_c + 8u], 36u);\n"
    "    simdgroup_store(c10, &Cs[sg_r + 8u][sg_c], 36u);\n"
    "    simdgroup_store(c11, &Cs[sg_r + 8u][sg_c + 8u], 36u);\n"
    "    simdgroup_store(c20, &Cs[sg_r + 16u][sg_c], 36u);\n"
    "    simdgroup_store(c21, &Cs[sg_r + 16u][sg_c + 8u], 36u);\n"
    "    simdgroup_store(c30, &Cs[sg_r + 24u][sg_c], 36u);\n"
    "    simdgroup_store(c31, &Cs[sg_r + 24u][sg_c + 8u], 36u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    const float c0 = meta_f[0];\n"
    "    const float dt = P.dt, dt_a0 = dt * P.a0, nad = -P.a_diff;\n"
    "    uint bad = 0u;\n"
    "    for (uint e = tid; e < 2048u; e += 128u) {\n"
    "        const uint lr = e >> 5, lc = e & 31u;\n"
    "        const uint gr = row0 + lr, gc = col0 + lc;\n"
    "        if (gr >= N || gc >= R) continue;\n"
    "        const ulong idx = (ulong)gr * R + gc;\n"
    "        const float xv = X_in[idx];\n"
    "        const float hi = (P.has_h != 0u) ? hp[gr] : 0.0f;\n"
    "        const float force = fma(nad, xv, c0 * (Cs[lr][lc] + hi));\n"
    "        float yn = fma(dt, force, Y[idx]);\n"
    "        float xn = fma(dt_a0, yn, xv);\n"
    "        if (fabs(xn) > 1.0f) {\n"
    "            xn = (xn >= 0.0f) ? 1.0f : -1.0f;\n"
    "            yn = 0.0f;\n"
    "        }\n"
    "        if (!isfinite(xn) || !isfinite(yn)) bad = ST_NONFIN;\n"
    "        Y[idx] = yn;\n"
    "        X_out[idx] = xn;\n"
    "    }\n"
    "    if (bad != 0u) atomic_fetch_or_explicit(&meta_i[0], ST_NONFIN, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// Direct-load 64x64 simdgroup_float8x8 bSB kernel: ZERO K-loop barriers,\n"
    "// 4 simdgroups x (32x32) = 16 accumulators/sg, requires N%8==0 and R%8==0.\n"
    "kernel void sb_step_mma64_dir(device const float *J [[buffer(0)]],\n"
    "                              device const float *h [[buffer(1)]],\n"
    "                              device const float *J_s [[buffer(2)]],\n"
    "                              device const float *h_s [[buffer(3)]],\n"
    "                              device const float *X_in [[buffer(4)]],\n"
    "                              device float *X_out [[buffer(5)]],\n"
    "                              device float *Y [[buffer(6)]],\n"
    "                              device atomic_uint *meta_i [[buffer(7)]],\n"
    "                              device const float *meta_f [[buffer(8)]],\n"
    "                              constant SbP &P [[buffer(9)]],\n"
    "                              uint2 tg [[threadgroup_position_in_grid]],\n"
    "                              uint tid [[thread_index_in_threadgroup]],\n"
    "                              uint sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    if (atomic_load_explicit(&meta_i[0], memory_order_relaxed) != 0u) return;\n"
    "    const int se = as_type<int>(atomic_load_explicit(&meta_i[1], memory_order_relaxed));\n"
    "    device const float *Jp = (se == 0) ? J : J_s;\n"
    "    device const float *hp = (se == 0) ? h : h_s;\n"
    "    const uint row0 = tg.y * 64u;\n"
    "    const uint col0 = tg.x * 64u;\n"
    "    const uint N = P.n, R = P.r;\n"
    "    const uint sg_r = (sg >> 1) * 32u;\n"
    "    const uint sg_c = (sg & 1u) * 32u;\n"
    "    const uint r0 = row0 + sg_r, c0_b = col0 + sg_c;\n"
    "\n"
    "    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c20 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c21 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c22 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c23 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c30 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c31 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c32 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c33 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    if (r0 + 32u <= N && c0_b + 32u <= R) {\n"
    "        device const float *a_p0 = Jp + (ulong)(r0 + 0u) * N;\n"
    "        device const float *a_p1 = Jp + (ulong)(r0 + 8u) * N;\n"
    "        device const float *a_p2 = Jp + (ulong)(r0 + 16u) * N;\n"
    "        device const float *a_p3 = Jp + (ulong)(r0 + 24u) * N;\n"
    "        device const float *b_p = X_in + c0_b;\n"
    "        for (uint k0 = 0u; k0 < N; k0 += 8u) {\n"
    "            simdgroup_float8x8 a0, a1, a2, a3, b0, b1, b2, b3;\n"
    "            simdgroup_load(a0, a_p0 + k0, N);\n"
    "            simdgroup_load(a1, a_p1 + k0, N);\n"
    "            simdgroup_load(a2, a_p2 + k0, N);\n"
    "            simdgroup_load(a3, a_p3 + k0, N);\n"
    "            device const float *bk = b_p + (ulong)k0 * R;\n"
    "            simdgroup_load(b0, bk + 0u, R);\n"
    "            simdgroup_load(b1, bk + 8u, R);\n"
    "            simdgroup_load(b2, bk + 16u, R);\n"
    "            simdgroup_load(b3, bk + 24u, R);\n"
    "            simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "            simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "            simdgroup_multiply_accumulate(c02, a0, b2, c02);\n"
    "            simdgroup_multiply_accumulate(c03, a0, b3, c03);\n"
    "            simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "            simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "            simdgroup_multiply_accumulate(c12, a1, b2, c12);\n"
    "            simdgroup_multiply_accumulate(c13, a1, b3, c13);\n"
    "            simdgroup_multiply_accumulate(c20, a2, b0, c20);\n"
    "            simdgroup_multiply_accumulate(c21, a2, b1, c21);\n"
    "            simdgroup_multiply_accumulate(c22, a2, b2, c22);\n"
    "            simdgroup_multiply_accumulate(c23, a2, b3, c23);\n"
    "            simdgroup_multiply_accumulate(c30, a3, b0, c30);\n"
    "            simdgroup_multiply_accumulate(c31, a3, b1, c31);\n"
    "            simdgroup_multiply_accumulate(c32, a3, b2, c32);\n"
    "            simdgroup_multiply_accumulate(c33, a3, b3, c33);\n"
    "        }\n"
    "    } else {\n"
    "        const bool or0 = (r0 + 0u < N), or1 = (r0 + 8u < N);\n"
    "        const bool or2 = (r0 + 16u < N), or3 = (r0 + 24u < N);\n"
    "        const bool oc0 = (c0_b + 0u < R), oc1 = (c0_b + 8u < R);\n"
    "        const bool oc2 = (c0_b + 16u < R), oc3 = (c0_b + 24u < R);\n"
    "        if ((or0 || or1 || or2 || or3) && (oc0 || oc1 || oc2 || oc3)) {\n"
    "            for (uint k0 = 0u; k0 < N; k0 += 8u) {\n"
    "                simdgroup_float8x8 a0 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "                simdgroup_float8x8 a1 = a0, a2 = a0, a3 = a0;\n"
    "                simdgroup_float8x8 b0 = a0, b1 = a0, b2 = a0, b3 = a0;\n"
    "                if (or0) simdgroup_load(a0, Jp + (ulong)(r0 + 0u) * N + k0, N);\n"
    "                if (or1) simdgroup_load(a1, Jp + (ulong)(r0 + 8u) * N + k0, N);\n"
    "                if (or2) simdgroup_load(a2, Jp + (ulong)(r0 + 16u) * N + k0, N);\n"
    "                if (or3) simdgroup_load(a3, Jp + (ulong)(r0 + 24u) * N + k0, N);\n"
    "                device const float *bk = X_in + (ulong)k0 * R + c0_b;\n"
    "                if (oc0) simdgroup_load(b0, bk + 0u, R);\n"
    "                if (oc1) simdgroup_load(b1, bk + 8u, R);\n"
    "                if (oc2) simdgroup_load(b2, bk + 16u, R);\n"
    "                if (oc3) simdgroup_load(b3, bk + 24u, R);\n"
    "                simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "                simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "                simdgroup_multiply_accumulate(c02, a0, b2, c02);\n"
    "                simdgroup_multiply_accumulate(c03, a0, b3, c03);\n"
    "                simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "                simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "                simdgroup_multiply_accumulate(c12, a1, b2, c12);\n"
    "                simdgroup_multiply_accumulate(c13, a1, b3, c13);\n"
    "                simdgroup_multiply_accumulate(c20, a2, b0, c20);\n"
    "                simdgroup_multiply_accumulate(c21, a2, b1, c21);\n"
    "                simdgroup_multiply_accumulate(c22, a2, b2, c22);\n"
    "                simdgroup_multiply_accumulate(c23, a2, b3, c23);\n"
    "                simdgroup_multiply_accumulate(c30, a3, b0, c30);\n"
    "                simdgroup_multiply_accumulate(c31, a3, b1, c31);\n"
    "                simdgroup_multiply_accumulate(c32, a3, b2, c32);\n"
    "                simdgroup_multiply_accumulate(c33, a3, b3, c33);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    threadgroup float Cs[64][64];\n"
    "    simdgroup_store(c00, &Cs[sg_r + 0u][sg_c + 0u], 64u);\n"
    "    simdgroup_store(c01, &Cs[sg_r + 0u][sg_c + 8u], 64u);\n"
    "    simdgroup_store(c02, &Cs[sg_r + 0u][sg_c + 16u], 64u);\n"
    "    simdgroup_store(c03, &Cs[sg_r + 0u][sg_c + 24u], 64u);\n"
    "    simdgroup_store(c10, &Cs[sg_r + 8u][sg_c + 0u], 64u);\n"
    "    simdgroup_store(c11, &Cs[sg_r + 8u][sg_c + 8u], 64u);\n"
    "    simdgroup_store(c12, &Cs[sg_r + 8u][sg_c + 16u], 64u);\n"
    "    simdgroup_store(c13, &Cs[sg_r + 8u][sg_c + 24u], 64u);\n"
    "    simdgroup_store(c20, &Cs[sg_r + 16u][sg_c + 0u], 64u);\n"
    "    simdgroup_store(c21, &Cs[sg_r + 16u][sg_c + 8u], 64u);\n"
    "    simdgroup_store(c22, &Cs[sg_r + 16u][sg_c + 16u], 64u);\n"
    "    simdgroup_store(c23, &Cs[sg_r + 16u][sg_c + 24u], 64u);\n"
    "    simdgroup_store(c30, &Cs[sg_r + 24u][sg_c + 0u], 64u);\n"
    "    simdgroup_store(c31, &Cs[sg_r + 24u][sg_c + 8u], 64u);\n"
    "    simdgroup_store(c32, &Cs[sg_r + 24u][sg_c + 16u], 64u);\n"
    "    simdgroup_store(c33, &Cs[sg_r + 24u][sg_c + 24u], 64u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    const float c0 = meta_f[0];\n"
    "    const float dt = P.dt, dt_a0 = dt * P.a0, nad = -P.a_diff;\n"
    "    uint bad = 0u;\n"
    "    // 64 rows x 16 float4 cols = 1024 float4s -> 8 float4s per thread.\n"
    "    for (uint e4 = tid; e4 < 1024u; e4 += 128u) {\n"
    "        const uint lr = e4 >> 4, lc = (e4 & 15u) << 2;\n"
    "        const uint gr = row0 + lr, gc = col0 + lc;\n"
    "        if (gr >= N || gc >= R) continue;\n"
    "        const ulong idx4 = ((ulong)gr * R + gc) >> 2;\n"
    "        const float4 xv = (reinterpret_cast<device const float4 *>(X_in))[idx4];\n"
    "        const float4 yv = (reinterpret_cast<device const float4 *>(Y))[idx4];\n"
    "        const float4 uv = float4(Cs[lr][lc], Cs[lr][lc + 1u], Cs[lr][lc + 2u], Cs[lr][lc + 3u]);\n"
    "        const float hi = (P.has_h != 0u) ? hp[gr] : 0.0f;\n"
    "        const float4 force = fma(float4(nad), xv, float4(c0) * (uv + float4(hi)));\n"
    "        float4 yn = fma(float4(dt), force, yv);\n"
    "        float4 xn = fma(float4(dt_a0), yn, xv);\n"
    "        const bool4 hit = (fabs(xn) > float4(1.0f));\n"
    "        const float4 sgn = select(float4(-1.0f), float4(1.0f), xn >= float4(0.0f));\n"
    "        xn = select(xn, sgn, hit);\n"
    "        yn = select(yn, float4(0.0f), hit);\n"
    "        if (!all(isfinite(xn)) || !all(isfinite(yn))) bad = ST_NONFIN;\n"
    "        (reinterpret_cast<device float4 *>(Y))[idx4] = yn;\n"
    "        (reinterpret_cast<device float4 *>(X_out))[idx4] = xn;\n"
    "    }\n"
    "    if (bad != 0u) atomic_fetch_or_explicit(&meta_i[0], ST_NONFIN, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// TG-SRAM 32x64x32 simdgroup_float8x8 SB kernel: 1x J read, coalesced float4,\n"
    "// 4 simdgroups x (16x32) = 8 accumulators/sg (zero register spills, high occupancy).\n"
    "// P.variant==0: bSB step, P.variant==1: dSB step, P.variant==2: final GEMM (Y=J*S, X_out=S).\n"
    "kernel void sb_step_mma32x64(device const float *J [[buffer(0)]],\n"
    "                             device const float *h [[buffer(1)]],\n"
    "                             device const float *J_s [[buffer(2)]],\n"
    "                             device const float *h_s [[buffer(3)]],\n"
    "                             device const float *X_in [[buffer(4)]],\n"
    "                             device float *X_out [[buffer(5)]],\n"
    "                             device float *Y [[buffer(6)]],\n"
    "                             device atomic_uint *meta_i [[buffer(7)]],\n"
    "                             device const float *meta_f [[buffer(8)]],\n"
    "                             constant SbP &P [[buffer(9)]],\n"
    "                             uint2 tg [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_index_in_threadgroup]],\n"
    "                             uint sg [[simdgroup_index_in_threadgroup]])\n"
    "{\n"
    "    if (atomic_load_explicit(&meta_i[0], memory_order_relaxed) != 0u) return;\n"
    "    const int se = as_type<int>(atomic_load_explicit(&meta_i[1], memory_order_relaxed));\n"
    "    device const float *Jp = (se == 0) ? J : J_s;\n"
    "    device const float *hp = (se == 0) ? h : h_s;\n"
    "    const uint row0 = tg.y * 32u;\n"
    "    const uint col0 = tg.x * 64u;\n"
    "    const uint N = P.n, R = P.r;\n"
    "    const uint sg_r = (sg >> 1) * 16u;\n"
    "    const uint sg_c = (sg & 1u) * 32u;\n"
    "\n"
    "    threadgroup float As[32u * 36u];\n"
    "    threadgroup float Bs[32u * 68u];\n"
    "\n"
    "    simdgroup_float8x8 c00 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c01 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c02 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c03 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c10 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c11 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c12 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "    simdgroup_float8x8 c13 = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
    "\n"
    "    const uint ar = tid >> 3, ac = (tid & 7u) << 2;\n"
    "    const uint br = tid >> 4, bc = (tid & 15u) << 2;\n"
    "    const bool col_ok = (col0 + bc + 4u <= R);\n"
    "    const bool disc = (P.variant != 0u);\n"
    "    device const float *ap0 = Jp + (ulong)(row0 + ar) * N + ac;\n"
    "    device const float *ap1 = Jp + (ulong)(row0 + ar + 16u) * N + ac;\n"
    "    device const float *bp = X_in + (col0 + bc);\n"
    "    threadgroup float *as_d0 = As + ar * 36u + ac;\n"
    "    threadgroup float *as_d1 = As + (ar + 16u) * 36u + ac;\n"
    "    threadgroup float *bs_d0 = Bs + (br + 0u) * 68u + bc;\n"
    "    threadgroup float *bs_d1 = Bs + (br + 8u) * 68u + bc;\n"
    "    threadgroup float *bs_d2 = Bs + (br + 16u) * 68u + bc;\n"
    "    threadgroup float *bs_d3 = Bs + (br + 24u) * 68u + bc;\n"
    "\n"
    "    if (!disc && (col0 + 64u <= R)) {\n"
    "        for (uint k0 = 0u; k0 < N; k0 += 32u) {\n"
    "            *reinterpret_cast<threadgroup float4 *>(as_d0) =\n"
    "                *reinterpret_cast<device const float4 *>(ap0 + k0);\n"
    "            *reinterpret_cast<threadgroup float4 *>(as_d1) =\n"
    "                *reinterpret_cast<device const float4 *>(ap1 + k0);\n"
    "            *reinterpret_cast<threadgroup float4 *>(bs_d0) =\n"
    "                *reinterpret_cast<device const float4 *>(bp + (ulong)(k0 + br + 0u) * R);\n"
    "            *reinterpret_cast<threadgroup float4 *>(bs_d1) =\n"
    "                *reinterpret_cast<device const float4 *>(bp + (ulong)(k0 + br + 8u) * R);\n"
    "            *reinterpret_cast<threadgroup float4 *>(bs_d2) =\n"
    "                *reinterpret_cast<device const float4 *>(bp + (ulong)(k0 + br + 16u) * R);\n"
    "            *reinterpret_cast<threadgroup float4 *>(bs_d3) =\n"
    "                *reinterpret_cast<device const float4 *>(bp + (ulong)(k0 + br + 24u) * R);\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#pragma unroll\n"
    "            for (uint ks = 0u; ks < 32u; ks += 8u) {\n"
    "                simdgroup_float8x8 a0, a1, b0, b1, b2, b3;\n"
    "                simdgroup_load(a0, As + (sg_r + 0u) * 36u + ks, 36u);\n"
    "                simdgroup_load(a1, As + (sg_r + 8u) * 36u + ks, 36u);\n"
    "                simdgroup_load(b0, Bs + ks * 68u + sg_c + 0u, 68u);\n"
    "                simdgroup_load(b1, Bs + ks * 68u + sg_c + 8u, 68u);\n"
    "                simdgroup_load(b2, Bs + ks * 68u + sg_c + 16u, 68u);\n"
    "                simdgroup_load(b3, Bs + ks * 68u + sg_c + 24u, 68u);\n"
    "                simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "                simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "                simdgroup_multiply_accumulate(c02, a0, b2, c02);\n"
    "                simdgroup_multiply_accumulate(c03, a0, b3, c03);\n"
    "                simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "                simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "                simdgroup_multiply_accumulate(c12, a1, b2, c12);\n"
    "                simdgroup_multiply_accumulate(c13, a1, b3, c13);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    } else {\n"
    "        for (uint k0 = 0u; k0 < N; k0 += 32u) {\n"
    "            *reinterpret_cast<threadgroup float4 *>(as_d0) =\n"
    "                *reinterpret_cast<device const float4 *>(ap0 + k0);\n"
    "            *reinterpret_cast<threadgroup float4 *>(as_d1) =\n"
    "                *reinterpret_cast<device const float4 *>(ap1 + k0);\n"
    "            if (col_ok) {\n"
    "                float4 v0 = *reinterpret_cast<device const float4 *>(bp + (ulong)(k0 + br + 0u) * R);\n"
    "                float4 v1 = *reinterpret_cast<device const float4 *>(bp + (ulong)(k0 + br + 8u) * R);\n"
    "                float4 v2 = *reinterpret_cast<device const float4 *>(bp + (ulong)(k0 + br + 16u) * R);\n"
    "                float4 v3 = *reinterpret_cast<device const float4 *>(bp + (ulong)(k0 + br + 24u) * R);\n"
    "                if (disc) {\n"
    "                    v0 = select(float4(-1.0f), float4(1.0f), v0 >= float4(0.0f));\n"
    "                    v1 = select(float4(-1.0f), float4(1.0f), v1 >= float4(0.0f));\n"
    "                    v2 = select(float4(-1.0f), float4(1.0f), v2 >= float4(0.0f));\n"
    "                    v3 = select(float4(-1.0f), float4(1.0f), v3 >= float4(0.0f));\n"
    "                }\n"
    "                *reinterpret_cast<threadgroup float4 *>(bs_d0) = v0;\n"
    "                *reinterpret_cast<threadgroup float4 *>(bs_d1) = v1;\n"
    "                *reinterpret_cast<threadgroup float4 *>(bs_d2) = v2;\n"
    "                *reinterpret_cast<threadgroup float4 *>(bs_d3) = v3;\n"
    "            } else {\n"
    "                *reinterpret_cast<threadgroup float4 *>(bs_d0) = float4(0.0f);\n"
    "                *reinterpret_cast<threadgroup float4 *>(bs_d1) = float4(0.0f);\n"
    "                *reinterpret_cast<threadgroup float4 *>(bs_d2) = float4(0.0f);\n"
    "                *reinterpret_cast<threadgroup float4 *>(bs_d3) = float4(0.0f);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "#pragma unroll\n"
    "            for (uint ks = 0u; ks < 32u; ks += 8u) {\n"
    "                simdgroup_float8x8 a0, a1, b0, b1, b2, b3;\n"
    "                simdgroup_load(a0, As + (sg_r + 0u) * 36u + ks, 36u);\n"
    "                simdgroup_load(a1, As + (sg_r + 8u) * 36u + ks, 36u);\n"
    "                simdgroup_load(b0, Bs + ks * 68u + sg_c + 0u, 68u);\n"
    "                simdgroup_load(b1, Bs + ks * 68u + sg_c + 8u, 68u);\n"
    "                simdgroup_load(b2, Bs + ks * 68u + sg_c + 16u, 68u);\n"
    "                simdgroup_load(b3, Bs + ks * 68u + sg_c + 24u, 68u);\n"
    "                simdgroup_multiply_accumulate(c00, a0, b0, c00);\n"
    "                simdgroup_multiply_accumulate(c01, a0, b1, c01);\n"
    "                simdgroup_multiply_accumulate(c02, a0, b2, c02);\n"
    "                simdgroup_multiply_accumulate(c03, a0, b3, c03);\n"
    "                simdgroup_multiply_accumulate(c10, a1, b0, c10);\n"
    "                simdgroup_multiply_accumulate(c11, a1, b1, c11);\n"
    "                simdgroup_multiply_accumulate(c12, a1, b2, c12);\n"
    "                simdgroup_multiply_accumulate(c13, a1, b3, c13);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "    }\n"
    "    simdgroup_store(c00, Bs + (sg_r + 0u) * 68u + sg_c + 0u, 68u);\n"
    "    simdgroup_store(c01, Bs + (sg_r + 0u) * 68u + sg_c + 8u, 68u);\n"
    "    simdgroup_store(c02, Bs + (sg_r + 0u) * 68u + sg_c + 16u, 68u);\n"
    "    simdgroup_store(c03, Bs + (sg_r + 0u) * 68u + sg_c + 24u, 68u);\n"
    "    simdgroup_store(c10, Bs + (sg_r + 8u) * 68u + sg_c + 0u, 68u);\n"
    "    simdgroup_store(c11, Bs + (sg_r + 8u) * 68u + sg_c + 8u, 68u);\n"
    "    simdgroup_store(c12, Bs + (sg_r + 8u) * 68u + sg_c + 16u, 68u);\n"
    "    simdgroup_store(c13, Bs + (sg_r + 8u) * 68u + sg_c + 24u, 68u);\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    if (!col_ok) return;\n"
    "    const uint gc = col0 + bc;\n"
    "    if (P.variant == 2u) {\n"
    "#pragma unroll\n"
    "        for (uint s = 0u; s < 32u; s += 8u) {\n"
    "            const uint lr = br + s;\n"
    "            const ulong off = (ulong)(row0 + lr) * R + gc;\n"
    "            const float4 xv = *reinterpret_cast<device const float4 *>(X_in + off);\n"
    "            const float4 sv = select(float4(-1.0f), float4(1.0f), xv >= float4(0.0f));\n"
    "            const float4 uv = *reinterpret_cast<threadgroup const float4 *>(Bs + lr * 68u + bc);\n"
    "            *reinterpret_cast<device float4 *>(X_out + off) = sv;\n"
    "            *reinterpret_cast<device float4 *>(Y + off) = uv;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    const float c0 = meta_f[0];\n"
    "    const float dt = P.dt, dt_a0 = P.dt * P.a0, nad = -P.a_diff;\n"
    "    uint bad = 0u;\n"
    "#pragma unroll\n"
    "    for (uint s = 0u; s < 32u; s += 8u) {\n"
    "        const uint lr = br + s;\n"
    "        const uint gr = row0 + lr;\n"
    "        const ulong off = (ulong)gr * R + gc;\n"
    "        const float4 xv = *reinterpret_cast<device const float4 *>(X_in + off);\n"
    "        const float4 yv = *reinterpret_cast<device const float4 *>(Y + off);\n"
    "        const float4 uv = *reinterpret_cast<threadgroup const float4 *>(Bs + lr * 68u + bc);\n"
    "        const float hi = (P.has_h != 0u) ? hp[gr] : 0.0f;\n"
    "        const float4 force = fma(float4(nad), xv, float4(c0) * (uv + float4(hi)));\n"
    "        float4 yn = fma(float4(dt), force, yv);\n"
    "        float4 xn = fma(float4(dt_a0), yn, xv);\n"
    "        const bool4 hit = (fabs(xn) > float4(1.0f));\n"
    "        const float4 sgn = select(float4(-1.0f), float4(1.0f), xn >= float4(0.0f));\n"
    "        xn = select(xn, sgn, hit);\n"
    "        yn = select(yn, float4(0.0f), hit);\n"
    "        if (!all(isfinite(xn)) || !all(isfinite(yn))) bad = ST_NONFIN;\n"
    "        *reinterpret_cast<device float4 *>(Y + off) = yn;\n"
    "        *reinterpret_cast<device float4 *>(X_out + off) = xn;\n"
    "    }\n"
    "    if (bad != 0u) atomic_fetch_or_explicit(&meta_i[0], ST_NONFIN, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "// Fast GEMM-backed SB finalize: reduces precomputed S (X_out) and U=J*S (Y).\n"
    "kernel void sb_fin_dot(device const float *h [[buffer(0)]],\n"
    "                       device const float *h_s [[buffer(1)]],\n"
    "                       device const float *S [[buffer(2)]],\n"
    "                       device const float *U [[buffer(3)]],\n"
    "                       device char *spins_out [[buffer(4)]],\n"
    "                       device float *energies_out [[buffer(5)]],\n"
    "                       device atomic_uint *meta_i [[buffer(6)]],\n"
    "                       constant SbP &P [[buffer(7)]],\n"
    "                       uint r [[threadgroup_position_in_grid]],\n"
    "                       uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (atomic_load_explicit(&meta_i[0], memory_order_relaxed) != 0u) return;\n"
    "    const uint N = P.n, R = P.r;\n"
    "    const int se = as_type<int>(atomic_load_explicit(&meta_i[1], memory_order_relaxed));\n"
    "    device const float *hp = (se == 0) ? h : h_s;\n"
    "    device char *sp = spins_out + (ulong)r * N;\n"
    "    float q_hi = 0.0f, q_lo = 0.0f, l_hi = 0.0f, l_lo = 0.0f;\n"
    "    for (uint i = tid; i < N; i += TG) {\n"
    "        const ulong off = (ulong)i * R + r;\n"
    "        const float si = S[off];\n"
    "        sp[i] = (si >= 0.0f) ? char(1) : char(-1);\n"
    "        two_sum(q_hi, q_lo, si * U[off]);\n"
    "        if (P.has_h != 0u) two_sum(l_hi, l_lo, hp[i] * si);\n"
    "    }\n"
    "    threadgroup float sh_hi[TG], sh_lo[TG];\n"
    "    sh_hi[tid] = -0.5f * q_hi - l_hi;\n"
    "    sh_lo[tid] = -0.5f * q_lo - l_lo;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float ghi = 0.0f, glo = 0.0f;\n"
    "        for (uint q = 0u; q < TG; q++) {\n"
    "            two_sum(ghi, glo, sh_hi[q]);\n"
    "            glo += sh_lo[q];\n"
    "        }\n"
    "        const float ef = ldexp(ghi + glo, se);\n"
    "        energies_out[r] = ef;\n"
    "        if (!isfinite(ef)) atomic_fetch_or_explicit(&meta_i[0], ST_NONFIN, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Finalize SB: extract spins {-1,+1} and exact energy E = -0.5 s^T J s - h^T s.\n"
    "kernel void sb_finalize(device const float *J [[buffer(0)]],\n"
    "                        device const float *h [[buffer(1)]],\n"
    "                        device const float *J_s [[buffer(2)]],\n"
    "                        device const float *h_s [[buffer(3)]],\n"
    "                        device const float *X [[buffer(4)]],\n"
    "                        device char *spins_out [[buffer(5)]],\n"
    "                        device float *energies_out [[buffer(6)]],\n"
    "                        device atomic_uint *meta_i [[buffer(7)]],\n"
    "                        constant SbP &P [[buffer(8)]],\n"
    "                        uint r [[threadgroup_position_in_grid]],\n"
    "                        uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (atomic_load_explicit(&meta_i[0], memory_order_relaxed) != 0u) return;\n"
    "    const uint N = P.n, R = P.r;\n"
    "    const int se = as_type<int>(atomic_load_explicit(&meta_i[1], memory_order_relaxed));\n"
    "    device const float *Jp = (se == 0) ? J : J_s;\n"
    "    device const float *hp = (se == 0) ? h : h_s;\n"
    "    device char *sp = spins_out + (ulong)r * N;\n"
    "    for (uint i = tid; i < N; i += TG) {\n"
    "        sp[i] = (X[(ulong)i * R + r] >= 0.0f) ? char(1) : char(-1);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    float q_hi = 0.0f, q_lo = 0.0f, l_hi = 0.0f, l_lo = 0.0f;\n"
    "    const bool vec4 = ((N & 3u) == 0u);\n"
    "    for (uint i = tid; i < N; i += TG) {\n"
    "        device const float *ji = Jp + (ulong)i * N;\n"
    "        float row_d = 0.0f;\n"
    "        if (vec4) {\n"
    "            device const float4 *ji4 = reinterpret_cast<device const float4 *>(ji);\n"
    "            float4 acc4 = float4(0.0f);\n"
    "            const uint n4 = N >> 2;\n"
    "            for (uint j4 = 0u; j4 < n4; j4++) {\n"
    "                const uint j = j4 << 2;\n"
    "                const float4 sv = float4(float(sp[j]), float(sp[j + 1u]),\n"
    "                                         float(sp[j + 2u]), float(sp[j + 3u]));\n"
    "                acc4 = fma(ji4[j4], sv, acc4);\n"
    "            }\n"
    "            row_d = (acc4.x + acc4.y) + (acc4.z + acc4.w);\n"
    "        } else {\n"
    "            float d_hi = 0.0f, d_lo = 0.0f;\n"
    "            for (uint j = 0u; j < N; j++) two_sum(d_hi, d_lo, ji[j] * float(sp[j]));\n"
    "            row_d = d_hi + d_lo;\n"
    "        }\n"
    "        const float si = float(sp[i]);\n"
    "        two_sum(q_hi, q_lo, si * row_d);\n"
    "        if (P.has_h != 0u) two_sum(l_hi, l_lo, hp[i] * si);\n"
    "    }\n"
    "    threadgroup float sh_hi[TG], sh_lo[TG];\n"
    "    sh_hi[tid] = -0.5f * q_hi - l_hi;\n"
    "    sh_lo[tid] = -0.5f * q_lo - l_lo;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float ghi = 0.0f, glo = 0.0f;\n"
    "        for (uint q = 0u; q < TG; q++) {\n"
    "            two_sum(ghi, glo, sh_hi[q]);\n"
    "            glo += sh_lo[q];\n"
    "        }\n"
    "        const float ef = ldexp(ghi + glo, se);\n"
    "        energies_out[r] = ef;\n"
    "        if (!isfinite(ef)) atomic_fetch_or_explicit(&meta_i[0], ST_NONFIN, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "// ---------------- Parallel Tempering kernels ----------------\n"
    "kernel void pt_scale_jh(device const float *J [[buffer(0)]],\n"
    "                        device const float *h [[buffer(1)]],\n"
    "                        device float *J_s [[buffer(2)]],\n"
    "                        device float *h_s [[buffer(3)]],\n"
    "                        device const uint *meta_i [[buffer(4)]],\n"
    "                        constant PtP &P [[buffer(5)]],\n"
    "                        uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (meta_i[0] != 0u) return;\n"
    "    const int se = as_type<int>(meta_i[1]);\n"
    "    if (se == 0) return;\n"
    "    const ulong nn = (ulong)P.n * (ulong)P.n;\n"
    "    const ulong stride = (ulong)TG * 256u;\n"
    "    for (ulong k = gid; k < nn; k += stride) J_s[k] = ldexp(J[k], -se);\n"
    "    if (P.has_h != 0u) {\n"
    "        for (uint i = gid; i < P.n; i += uint(stride)) h_s[i] = ldexp(h[i], -se);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void pt_init(device const float *J [[buffer(0)]],\n"
    "                    device const float *h [[buffer(1)]],\n"
    "                    device const float *J_s [[buffer(2)]],\n"
    "                    device const float *h_s [[buffer(3)]],\n"
    "                    device const char *init_spins [[buffer(4)]],\n"
    "                    device char *spins [[buffer(5)]],\n"
    "                    device float *h_loc [[buffer(6)]],\n"
    "                    device float2 *energies [[buffer(7)]],\n"
    "                    device float *betas [[buffer(8)]],\n"
    "                    device uint *rep_of_temp [[buffer(9)]],\n"
    "                    device uint *temp_of_rep [[buffer(10)]],\n"
    "                    device float *mean_acc [[buffer(11)]],\n"
    "                    device atomic_uint *meta_i [[buffer(12)]],\n"
    "                    constant PtP &P [[buffer(13)]],\n"
    "                    uint r [[threadgroup_position_in_grid]],\n"
    "                    uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const uint N = P.n;\n"
    "    device char *sp = spins + (ulong)r * N;\n"
    "    uint bad = 0u;\n"
    "    if (P.has_init != 0u) {\n"
    "        device const char *src = init_spins + (ulong)r * N;\n"
    "        for (uint i = tid; i < N; i += TG) {\n"
    "            const char v = src[i];\n"
    "            if (v != char(-1) && v != char(1)) bad = ST_RANGE;\n"
    "            sp[i] = v;\n"
    "        }\n"
    "    } else {\n"
    "        for (uint i = tid; i < N; i += TG) {\n"
    "            const uint4 rw = philox4x32_10(i >> 2, P.r_base + r, 0u, 0x5054494Eu, P.k0, P.k1);\n"
    "            const uint w = (i & 3u) == 0u ? rw.x : ((i & 3u) == 1u ? rw.y : ((i & 3u) == 2u ? rw.z : rw.w));\n"
    "            sp[i] = (w & 1u) != 0u ? char(1) : char(-1);\n"
    "        }\n"
    "    }\n"
    "    if (bad != 0u) atomic_fetch_or_explicit(&meta_i[0], bad, memory_order_relaxed);\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    if (atomic_load_explicit(&meta_i[0], memory_order_relaxed) != 0u) return;\n"
    "\n"
    "    const int se = as_type<int>(atomic_load_explicit(&meta_i[1], memory_order_relaxed));\n"
    "    device const float *Jp = (se == 0) ? J : J_s;\n"
    "    device const float *hp = (se == 0) ? h : h_s;\n"
    "    device float *fl = h_loc + (ulong)r * N;\n"
    "    float q_hi = 0.0f, q_lo = 0.0f, l_hi = 0.0f, l_lo = 0.0f;\n"
    "    const bool vec4 = ((N & 3u) == 0u);\n"
    "    for (uint i = tid; i < N; i += TG) {\n"
    "        device const float *ji = Jp + (ulong)i * N;\n"
    "        float full_dot = 0.0f;\n"
    "        if (vec4) {\n"
    "            device const float4 *ji4 = reinterpret_cast<device const float4 *>(ji);\n"
    "            float4 acc4 = float4(0.0f);\n"
    "            const uint n4 = N >> 2;\n"
    "            for (uint j4 = 0u; j4 < n4; j4++) {\n"
    "                const uint j = j4 << 2;\n"
    "                const float4 sv = float4(float(sp[j]), float(sp[j + 1u]),\n"
    "                                         float(sp[j + 2u]), float(sp[j + 3u]));\n"
    "                acc4 = fma(ji4[j4], sv, acc4);\n"
    "            }\n"
    "            full_dot = (acc4.x + acc4.y) + (acc4.z + acc4.w);\n"
    "        } else {\n"
    "            float a_hi = 0.0f, a_lo = 0.0f;\n"
    "            for (uint j = 0u; j < N; j++) two_sum(a_hi, a_lo, ji[j] * float(sp[j]));\n"
    "            full_dot = a_hi + a_lo;\n"
    "        }\n"
    "        const float si = float(sp[i]);\n"
    "        const float hi_v = (P.has_h != 0u) ? hp[i] : 0.0f;\n"
    "        fl[i] = (full_dot - ji[i] * si) + hi_v;\n"
    "        two_sum(q_hi, q_lo, si * full_dot);\n"
    "        two_sum(l_hi, l_lo, hi_v * si);\n"
    "    }\n"
    "    threadgroup float sh_hi[TG], sh_lo[TG];\n"
    "    sh_hi[tid] = -0.5f * q_hi - l_hi;\n"
    "    sh_lo[tid] = -0.5f * q_lo - l_lo;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float ghi = 0.0f, glo = 0.0f;\n"
    "        for (uint q = 0u; q < TG; q++) {\n"
    "            two_sum(ghi, glo, sh_hi[q]);\n"
    "            glo += sh_lo[q];\n"
    "        }\n"
    "        energies[r] = float2(ghi, glo);\n"
    "        rep_of_temp[r] = r;\n"
    "        temp_of_rep[r] = r;\n"
    "        mean_acc[r] = 0.0f;\n"
    "        if (P.r == 1u || P.beta_min == P.beta_max) {\n"
    "            betas[r] = P.beta_min;\n"
    "        } else {\n"
    "            const float ratio = log(P.beta_max / P.beta_min);\n"
    "            betas[r] = P.beta_min * exp(ratio * (float(r) / float(P.r - 1u)));\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "// Zero-barrier 1-simdgroup-per-replica PT epoch kernel for N <= 2048.\n"
    "// Uses dynamic TG-SRAM (1..8 KiB for s_fl, 0.25..2 KiB for s_sp) and float4 FMAs.\n"
    "kernel void pt_epoch_simd(device const float *J [[buffer(0)]],\n"
    "                          device const float *h [[buffer(1)]],\n"
    "                          device const float *J_s [[buffer(2)]],\n"
    "                          device const float *h_s [[buffer(3)]],\n"
    "                          device char *spins [[buffer(4)]],\n"
    "                          device float *h_loc [[buffer(5)]],\n"
    "                          device float2 *energies [[buffer(6)]],\n"
    "                          device const float *betas [[buffer(7)]],\n"
    "                          device const uint *temp_of_rep [[buffer(8)]],\n"
    "                          device float *mean_acc [[buffer(9)]],\n"
    "                          device const uint *meta_i [[buffer(10)]],\n"
    "                          constant PtP &P [[buffer(11)]],\n"
    "                          threadgroup float *s_fl [[threadgroup(0)]],\n"
    "                          threadgroup char *s_sp [[threadgroup(1)]],\n"
    "                          uint r [[threadgroup_position_in_grid]],\n"
    "                          uint sgl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (meta_i[0] != 0u) return;\n"
    "    const uint N = P.n;\n"
    "    const int se = as_type<int>(meta_i[1]);\n"
    "    device const float *Jp = (se == 0) ? J : J_s;\n"
    "    device const float *hp = (se == 0) ? h : h_s;\n"
    "    const uint tslot = temp_of_rep[r];\n"
    "    const float beta = betas[tslot];\n"
    "    device char *g_sp = spins + (ulong)r * N;\n"
    "    device float *g_fl = h_loc + (ulong)r * N;\n"
    "    const bool vec4 = ((N & 3u) == 0u);\n"
    "    const uint n4 = N >> 2;\n"
    "\n"
    "    for (uint i = sgl; i < N; i += 32u) {\n"
    "        s_sp[i] = g_sp[i];\n"
    "        s_fl[i] = g_fl[i];\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    float e_hi = energies[r].x, e_lo = energies[r].y;\n"
    "    float m_hi = 0.0f, m_lo = 0.0f;\n"
    "    const uint gr = P.r_base + r;\n"
    "    threadgroup float4 *s_fl4 = reinterpret_cast<threadgroup float4 *>(s_fl);\n"
    "\n"
    "    for (uint sw = 0u; sw < P.epoch_sweeps; sw++) {\n"
    "        const uint gsw = P.sweep_base + sw;\n"
    "        for (uint i = 0u; i < N; i++) {\n"
    "            float delta = 0.0f;\n"
    "            float fi = 0.0f;\n"
    "            if (sgl == 0u) {\n"
    "                const char si = s_sp[i];\n"
    "                fi = s_fl[i];\n"
    "                const float dE = 2.0f * float(si) * fi;\n"
    "                bool acc = false;\n"
    "                if (dE <= 0.0f) {\n"
    "                    acc = true;\n"
    "                } else if (se == 0) {\n"
    "                    const float x = beta * dE;\n"
    "                    if (x < 88.0f) {\n"
    "                        const uint4 rw = philox4x32_10(i >> 2, gr, gsw, 0x50543031u, P.k0, P.k1);\n"
    "                        const uint w = (i & 3u) == 0u ? rw.x : ((i & 3u) == 1u ? rw.y : ((i & 3u) == 2u ? rw.z : rw.w));\n"
    "                        if (u32_to_u01(w) < exp(-x)) acc = true;\n"
    "                    }\n"
    "                } else {\n"
    "                    int eb = 0, ed = 0;\n"
    "                    const float mb = frexp(beta, eb);\n"
    "                    const float md = frexp(dE, ed);\n"
    "                    const int et = eb + ed + se;\n"
    "                    if (et < 7) {\n"
    "                        const float x = ldexp(mb * md, et);\n"
    "                        if (x < 88.0f) {\n"
    "                            const uint4 rw = philox4x32_10(i >> 2, gr, gsw, 0x50543031u, P.k0, P.k1);\n"
    "                            const uint w = (i & 3u) == 0u ? rw.x : ((i & 3u) == 1u ? rw.y : ((i & 3u) == 2u ? rw.z : rw.w));\n"
    "                            if (u32_to_u01(w) < exp(-x)) acc = true;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                if (acc) {\n"
    "                    const char sn = -si;\n"
    "                    s_sp[i] = sn;\n"
    "                    delta = 2.0f * float(sn);\n"
    "                    two_sum(e_hi, e_lo, dE);\n"
    "                }\n"
    "            }\n"
    "            const float dl = simd_broadcast(delta, 0u);\n"
    "            if (dl != 0.0f) {\n"
    "                device const float *jr = Jp + (ulong)i * N;\n"
    "                if (vec4) {\n"
    "                    device const float4 *jr4 = reinterpret_cast<device const float4 *>(jr);\n"
    "                    const float4 vdl = float4(dl);\n"
    "                    for (uint j4 = sgl; j4 < n4; j4 += 32u) {\n"
    "                        s_fl4[j4] = fma(vdl, jr4[j4], s_fl4[j4]);\n"
    "                    }\n"
    "                } else {\n"
    "                    for (uint j = sgl; j < N; j += 32u) {\n"
    "                        s_fl[j] = fma(dl, jr[j], s_fl[j]);\n"
    "                    }\n"
    "                }\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                if (sgl == 0u) s_fl[i] = fi;\n"
    "                simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            }\n"
    "        }\n"
    "        if (((gsw + 1u) & 63u) == 0u) {\n"
    "            float q_hi = 0.0f, q_lo = 0.0f, l_hi = 0.0f, l_lo = 0.0f;\n"
    "            for (uint i = sgl; i < N; i += 32u) {\n"
    "                device const float *ji = Jp + (ulong)i * N;\n"
    "                float full_dot = 0.0f;\n"
    "                if (vec4) {\n"
    "                    device const float4 *ji4 = reinterpret_cast<device const float4 *>(ji);\n"
    "                    float4 acc4 = float4(0.0f);\n"
    "                    for (uint j4 = 0u; j4 < n4; j4++) {\n"
    "                        const uint j = j4 << 2;\n"
    "                        const float4 sv = float4(float(s_sp[j]), float(s_sp[j + 1u]),\n"
    "                                                 float(s_sp[j + 2u]), float(s_sp[j + 3u]));\n"
    "                        acc4 = fma(ji4[j4], sv, acc4);\n"
    "                    }\n"
    "                    full_dot = (acc4.x + acc4.y) + (acc4.z + acc4.w);\n"
    "                } else {\n"
    "                    float a_hi = 0.0f, a_lo = 0.0f;\n"
    "                    for (uint j = 0u; j < N; j++) two_sum(a_hi, a_lo, ji[j] * float(s_sp[j]));\n"
    "                    full_dot = a_hi + a_lo;\n"
    "                }\n"
    "                const float si = float(s_sp[i]);\n"
    "                const float hi_v = (P.has_h != 0u) ? hp[i] : 0.0f;\n"
    "                s_fl[i] = (full_dot - ji[i] * si) + hi_v;\n"
    "                two_sum(q_hi, q_lo, si * full_dot);\n"
    "                two_sum(l_hi, l_lo, hi_v * si);\n"
    "            }\n"
    "            const float part_e = (-0.5f * q_hi - l_hi) + (-0.5f * q_lo - l_lo);\n"
    "            const float tot_e = simd_sum(part_e);\n"
    "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (sgl == 0u) { e_hi = tot_e; e_lo = 0.0f; }\n"
    "        }\n"
    "        if (sgl == 0u) two_sum(m_hi, m_lo, e_hi + e_lo);\n"
    "    }\n"
    "    for (uint i = sgl; i < N; i += 32u) {\n"
    "        g_sp[i] = s_sp[i];\n"
    "        g_fl[i] = s_fl[i];\n"
    "    }\n"
    "    if (sgl == 0u) {\n"
    "        energies[r] = float2(e_hi, e_lo);\n"
    "        mean_acc[tslot] += (m_hi + m_lo);\n"
    "    }\n"
    "}\n"
    "\n"
    "// General device-memory PT epoch kernel for N > 2048.\n"
    "kernel void pt_epoch_global(device const float *J [[buffer(0)]],\n"
    "                            device const float *h [[buffer(1)]],\n"
    "                            device const float *J_s [[buffer(2)]],\n"
    "                            device const float *h_s [[buffer(3)]],\n"
    "                            device char *spins [[buffer(4)]],\n"
    "                            device float *h_loc [[buffer(5)]],\n"
    "                            device float2 *energies [[buffer(6)]],\n"
    "                            device const float *betas [[buffer(7)]],\n"
    "                            device const uint *temp_of_rep [[buffer(8)]],\n"
    "                            device float *mean_acc [[buffer(9)]],\n"
    "                            device const uint *meta_i [[buffer(10)]],\n"
    "                            constant PtP &P [[buffer(11)]],\n"
    "                            uint r [[threadgroup_position_in_grid]],\n"
    "                            uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (meta_i[0] != 0u) return;\n"
    "    const uint N = P.n;\n"
    "    const int se = as_type<int>(meta_i[1]);\n"
    "    device const float *Jp = (se == 0) ? J : J_s;\n"
    "    device const float *hp = (se == 0) ? h : h_s;\n"
    "    const uint tslot = temp_of_rep[r];\n"
    "    const float beta = betas[tslot];\n"
    "    device char *sp = spins + (ulong)r * N;\n"
    "    device float *fl = h_loc + (ulong)r * N;\n"
    "    threadgroup float s_delta;\n"
    "    threadgroup uint s_acc;\n"
    "    threadgroup float sh_hi[TG], sh_lo[TG];\n"
    "    float e_hi = energies[r].x, e_lo = energies[r].y;\n"
    "    float m_hi = 0.0f, m_lo = 0.0f;\n"
    "    const uint gr = P.r_base + r;\n"
    "    const bool vec4 = ((N & 3u) == 0u);\n"
    "    const uint n4 = N >> 2;\n"
    "    for (uint sw = 0u; sw < P.epoch_sweeps; sw++) {\n"
    "        const uint gsw = P.sweep_base + sw;\n"
    "        for (uint i = 0u; i < N; i++) {\n"
    "            if (tid == 0u) {\n"
    "                const char si = sp[i];\n"
    "                const float fi = fl[i];\n"
    "                const float dE = 2.0f * float(si) * fi;\n"
    "                uint acc = 0u;\n"
    "                if (dE <= 0.0f) {\n"
    "                    acc = 1u;\n"
    "                } else {\n"
    "                    int eb = 0, ed = 0;\n"
    "                    const float mb = frexp(beta, eb);\n"
    "                    const float md = frexp(dE, ed);\n"
    "                    const int et = eb + ed + se;\n"
    "                    if (et < 7) {\n"
    "                        const float x = ldexp(mb * md, et);\n"
    "                        if (x < 88.0f) {\n"
    "                            const uint4 rw = philox4x32_10(i >> 2, gr, gsw, 0x50543031u, P.k0, P.k1);\n"
    "                            const uint w = (i & 3u) == 0u ? rw.x : ((i & 3u) == 1u ? rw.y : ((i & 3u) == 2u ? rw.z : rw.w));\n"
    "                            if (u32_to_u01(w) < exp(-x)) acc = 1u;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                s_acc = acc;\n"
    "                if (acc != 0u) {\n"
    "                    const char sn = -si;\n"
    "                    sp[i] = sn;\n"
    "                    s_delta = 2.0f * float(sn);\n"
    "                    two_sum(e_hi, e_lo, dE);\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (s_acc != 0u) {\n"
    "                const float dl = s_delta;\n"
    "                const float fi_save = (tid == 0u) ? fl[i] : 0.0f;\n"
    "                device const float *jr = Jp + (ulong)i * N;\n"
    "                for (uint j = tid; j < N; j += TG) {\n"
    "                    fl[j] = fma(dl, jr[j], fl[j]);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                if (tid == 0u) fl[i] = fi_save;\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "            }\n"
    "        }\n"
    "        if (((gsw + 1u) & 63u) == 0u) {\n"
    "            float q_hi = 0.0f, q_lo = 0.0f, l_hi = 0.0f, l_lo = 0.0f;\n"
    "            for (uint i = tid; i < N; i += TG) {\n"
    "                device const float *ji = Jp + (ulong)i * N;\n"
    "                float full_dot = 0.0f;\n"
    "                if (vec4) {\n"
    "                    device const float4 *ji4 = reinterpret_cast<device const float4 *>(ji);\n"
    "                    float4 acc4 = float4(0.0f);\n"
    "                    for (uint j4 = 0u; j4 < n4; j4++) {\n"
    "                        const uint j = j4 << 2;\n"
    "                        const float4 sv = float4(float(sp[j]), float(sp[j + 1u]),\n"
    "                                                 float(sp[j + 2u]), float(sp[j + 3u]));\n"
    "                        acc4 = fma(ji4[j4], sv, acc4);\n"
    "                    }\n"
    "                    full_dot = (acc4.x + acc4.y) + (acc4.z + acc4.w);\n"
    "                } else {\n"
    "                    float a_hi = 0.0f, a_lo = 0.0f;\n"
    "                    for (uint j = 0u; j < N; j++) two_sum(a_hi, a_lo, ji[j] * float(sp[j]));\n"
    "                    full_dot = a_hi + a_lo;\n"
    "                }\n"
    "                const float si = float(sp[i]);\n"
    "                const float hi_v = (P.has_h != 0u) ? hp[i] : 0.0f;\n"
    "                fl[i] = (full_dot - ji[i] * si) + hi_v;\n"
    "                two_sum(q_hi, q_lo, si * full_dot);\n"
    "                two_sum(l_hi, l_lo, hi_v * si);\n"
    "            }\n"
    "            sh_hi[tid] = -0.5f * q_hi - l_hi;\n"
    "            sh_lo[tid] = -0.5f * q_lo - l_lo;\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            if (tid == 0u) {\n"
    "                float ghi = 0.0f, glo = 0.0f;\n"
    "                for (uint q = 0u; q < TG; q++) {\n"
    "                    two_sum(ghi, glo, sh_hi[q]);\n"
    "                    glo += sh_lo[q];\n"
    "                }\n"
    "                e_hi = ghi; e_lo = glo;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        }\n"
    "        if (tid == 0u) two_sum(m_hi, m_lo, e_hi + e_lo);\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        energies[r] = float2(e_hi, e_lo);\n"
    "        mean_acc[tslot] += (m_hi + m_lo);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void pt_swap(device const float2 *energies [[buffer(0)]],\n"
    "                    device const float *betas [[buffer(1)]],\n"
    "                    device uint *rep_of_temp [[buffer(2)]],\n"
    "                    device uint *temp_of_rep [[buffer(3)]],\n"
    "                    device const uint *meta_i [[buffer(4)]],\n"
    "                    constant PtP &P [[buffer(5)]],\n"
    "                    uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (tid != 0u || meta_i[0] != 0u || P.r < 2u) return;\n"
    "    const int se = as_type<int>(meta_i[1]);\n"
    "    const uint start = P.swap_idx & 1u;\n"
    "    for (uint t = start; t + 1u < P.r; t += 2u) {\n"
    "        const uint r0 = rep_of_temp[t], r1 = rep_of_temp[t + 1u];\n"
    "        const float db = betas[t + 1u] - betas[t];\n"
    "        const float dE = (energies[r1].x - energies[r0].x) + (energies[r1].y - energies[r0].y);\n"
    "        bool do_swap = false;\n"
    "        if (db * dE >= 0.0f) {\n"
    "            do_swap = true;\n"
    "        } else {\n"
    "            int eb = 0, ed = 0;\n"
    "            const float mb = frexp(db, eb);\n"
    "            const float md = frexp(-dE, ed);\n"
    "            const int et = eb + ed + se;\n"
    "            if (et < 7) {\n"
    "                const float x = ldexp(mb * md, et);\n"
    "                if (x < 88.0f) {\n"
    "                    const uint4 rw = philox4x32_10(t >> 1, P.swap_idx, 0x50545357u, 0u, P.k0, P.k1);\n"
    "                    if (u32_to_u01(rw.x) < exp(-x)) do_swap = true;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        if (do_swap) {\n"
    "            rep_of_temp[t] = r1;\n"
    "            rep_of_temp[t + 1u] = r0;\n"
    "            temp_of_rep[r0] = t + 1u;\n"
    "            temp_of_rep[r1] = t;\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void pt_finalize(device const float *J [[buffer(0)]],\n"
    "                        device const float *h [[buffer(1)]],\n"
    "                        device const float *J_s [[buffer(2)]],\n"
    "                        device const float *h_s [[buffer(3)]],\n"
    "                        device const char *spins [[buffer(4)]],\n"
    "                        device const uint *rep_of_temp [[buffer(5)]],\n"
    "                        device const float *mean_acc [[buffer(6)]],\n"
    "                        device char *spins_out [[buffer(7)]],\n"
    "                        device float *energies_out [[buffer(8)]],\n"
    "                        device float *mean_out [[buffer(9)]],\n"
    "                        device atomic_uint *meta_i [[buffer(10)]],\n"
    "                        constant PtP &P [[buffer(11)]],\n"
    "                        uint t [[threadgroup_position_in_grid]],\n"
    "                        uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (atomic_load_explicit(&meta_i[0], memory_order_relaxed) != 0u) return;\n"
    "    const uint N = P.n;\n"
    "    const int se = as_type<int>(atomic_load_explicit(&meta_i[1], memory_order_relaxed));\n"
    "    device const float *Jp = (se == 0) ? J : J_s;\n"
    "    device const float *hp = (se == 0) ? h : h_s;\n"
    "    const uint r = rep_of_temp[t];\n"
    "    device const char *src = spins + (ulong)r * N;\n"
    "    device char *dst = spins_out + (ulong)t * N;\n"
    "    for (uint i = tid; i < N; i += TG) dst[i] = src[i];\n"
    "    float q_hi = 0.0f, q_lo = 0.0f, l_hi = 0.0f, l_lo = 0.0f;\n"
    "    const bool vec4 = ((N & 3u) == 0u);\n"
    "    for (uint i = tid; i < N; i += TG) {\n"
    "        device const float *ji = Jp + (ulong)i * N;\n"
    "        float row_d = 0.0f;\n"
    "        if (vec4) {\n"
    "            device const float4 *ji4 = reinterpret_cast<device const float4 *>(ji);\n"
    "            float4 acc4 = float4(0.0f);\n"
    "            const uint n4 = N >> 2;\n"
    "            for (uint j4 = 0u; j4 < n4; j4++) {\n"
    "                const uint j = j4 << 2;\n"
    "                const float4 sv = float4(float(src[j]), float(src[j + 1u]),\n"
    "                                         float(src[j + 2u]), float(src[j + 3u]));\n"
    "                acc4 = fma(ji4[j4], sv, acc4);\n"
    "            }\n"
    "            row_d = (acc4.x + acc4.y) + (acc4.z + acc4.w);\n"
    "        } else {\n"
    "            float d_hi = 0.0f, d_lo = 0.0f;\n"
    "            for (uint j = 0u; j < N; j++) two_sum(d_hi, d_lo, ji[j] * float(src[j]));\n"
    "            row_d = d_hi + d_lo;\n"
    "        }\n"
    "        const float si = float(src[i]);\n"
    "        two_sum(q_hi, q_lo, si * row_d);\n"
    "        if (P.has_h != 0u) two_sum(l_hi, l_lo, hp[i] * si);\n"
    "    }\n"
    "    threadgroup float sh_hi[TG], sh_lo[TG];\n"
    "    sh_hi[tid] = -0.5f * q_hi - l_hi;\n"
    "    sh_lo[tid] = -0.5f * q_lo - l_lo;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float ghi = 0.0f, glo = 0.0f;\n"
    "        for (uint q = 0u; q < TG; q++) {\n"
    "            two_sum(ghi, glo, sh_hi[q]);\n"
    "            glo += sh_lo[q];\n"
    "        }\n"
    "        const float ef = ldexp(ghi + glo, se);\n"
    "        energies_out[t] = ef;\n"
    "        if (!isfinite(ef)) atomic_fetch_or_explicit(&meta_i[0], ST_NONFIN, memory_order_relaxed);\n"
    "        if (P.has_mean != 0u) {\n"
    "            const float mf = ldexp(mean_acc[t] / float(P.total_sweeps), se);\n"
    "            mean_out[t] = mf;\n"
    "            if (!isfinite(mf)) atomic_fetch_or_explicit(&meta_i[0], ST_NONFIN, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n";
}

static NSString *comb_msl_tsp_lap(void)
{
    return @
    "\n"
    "// LAP threadgroup scratch bound: one uchar per column, so it must cover\n"
    "// BM_COMB_LAP_MAX_N (checked by _Static_assert below).\n"
    "#define LAP_TG_MAX_N 2048u\n"

    "// -------------------------------------------------------------------\n"
    "// 3. Batched 2-Opt + Or-Opt1 TSP\n"
    "// -------------------------------------------------------------------\n"
    "static inline float tsp_d2(float x0, float y0, float x1, float y1)\n"
    "{\n"
    "    const float dx = x0 - x1, dy = y0 - y1;\n"
    "    return sqrt(fma(dx, dx, dy * dy));\n"
    "}\n"
    "static inline float tsp_d3(float x0, float y0, float z0, float x1, float y1, float z1)\n"
    "{\n"
    "    const float dx = x0 - x1, dy = y0 - y1, dz = z0 - z1;\n"
    "    return sqrt(fma(dx, dx, fma(dy, dy, dz * dz)));\n"
    "}\n"
    "\n"
    "kernel void tsp_scan_geom(device const float *geom [[buffer(0)]],\n"
    "                          device int *se_out [[buffer(1)]],\n"
    "                          device atomic_uint *st_buf [[buffer(2)]],\n"
    "                          constant TspP &P [[buffer(3)]],\n"
    "                          uint g_idx [[threadgroup_position_in_grid]],\n"
    "                          uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const ulong one = (P.kind == 0u) ? (ulong)P.n * 2ul\n"
    "                    : ((P.kind == 1u) ? (ulong)P.n * 3ul : (ulong)P.n * P.n);\n"
    "    device const float *g = geom + (ulong)g_idx * one;\n"
    "    float mx = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    for (ulong k = tid; k < one; k += TG) {\n"
    "        const float v = g[k];\n"
    "        if (!isfinite(v)) bad |= ST_NONFIN;\n"
    "        else {\n"
    "            if (P.kind == 2u && v < 0.0f) bad |= ST_RANGE;\n"
    "            mx = fmax(mx, fabs(v));\n"
    "        }\n"
    "    }\n"
    "    threadgroup float t_mx[TG];\n"
    "    threadgroup uint t_bad[TG];\n"
    "    t_mx[tid] = mx; t_bad[tid] = bad;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float gmx = 0.0f;\n"
    "        uint gbad = 0u;\n"
    "        for (uint q = 0u; q < TG; q++) {\n"
    "            gmx = fmax(gmx, t_mx[q]);\n"
    "            gbad |= t_bad[q];\n"
    "        }\n"
    "        int se = 0;\n"
    "        if (gmx > 0.0f) (void)frexp(gmx, se);\n"
    "        se_out[g_idx] = se;\n"
    "        if (gbad != 0u) atomic_fetch_or_explicit(&st_buf[0], gbad, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "// TG-SRAM 2-Opt + Or-Opt1 TSP for N <= 1024 (2D/3D/DistMat).\n"
    "kernel void tsp_solve_tg(device const float *geom [[buffer(0)]],\n"
    "                         device const uint *init_tours [[buffer(1)]],\n"
    "                         device const int *se_arr [[buffer(2)]],\n"
    "                         device uint *tours_out [[buffer(3)]],\n"
    "                         device float *lengths_out [[buffer(4)]],\n"
    "                         device uint *conv_out [[buffer(5)]],\n"
    "                         device uint *iters_out [[buffer(6)]],\n"
    "                         device atomic_uint *st_buf [[buffer(7)]],\n"
    "                         constant TspP &P [[buffer(8)]],\n"
    "                         uint b [[threadgroup_position_in_grid]],\n"
    "                         uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    const uint N = P.n;\n"
    "    const bool batched_g = (P.flags & 4u) != 0u;\n"
    "    const ulong one = (P.kind == 0u) ? (ulong)N * 2ul\n"
    "                    : ((P.kind == 1u) ? (ulong)N * 3ul : (ulong)N * N);\n"
    "    device const float *gb = geom + (batched_g ? (ulong)b * one : 0ul);\n"
    "    const int se = se_arr[batched_g ? b : 0u];\n"
    "    const bool do_or1 = (P.flags & 1u) != 0u;\n"
    "    const bool first_imp = (P.flags & 2u) != 0u;\n"
    "\n"
    "    threadgroup ushort pi[1028];\n"
    "    threadgroup float cx[1028], cy[1028], cz[1028], elen[1028];\n"
    "    threadgroup atomic_uint seen[36];\n"
    "    threadgroup uint sh_bad;\n"
    "    threadgroup float red_g[TG];\n"
    "    threadgroup uint red_i[TG], red_j[TG];\n"
    "    threadgroup uint sh_move_type, sh_mi, sh_mj;\n"
    "\n"
    "    if (tid < 36u) atomic_store_explicit(&seen[tid], 0u, memory_order_relaxed);\n"
    "    if (tid == 0u) sh_bad = 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    if (P.has_init != 0u) {\n"
    "        device const uint *it = init_tours + (ulong)b * N;\n"
    "        uint lbad = 0u;\n"
    "        for (uint i = tid; i < N; i += TG) {\n"
    "            const uint c = it[i];\n"
    "            if (c >= N) { lbad = 1u; } else {\n"
    "                const uint prev = atomic_fetch_or_explicit(&seen[c >> 5], 1u << (c & 31u), memory_order_relaxed);\n"
    "                if ((prev & (1u << (c & 31u))) != 0u) lbad = 1u;\n"
    "                pi[i] = ushort(c);\n"
    "            }\n"
    "        }\n"
    "        if (lbad != 0u) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], ST_RANGE, memory_order_relaxed);\n"
    "            sh_bad = 1u;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (sh_bad != 0u) return;\n"
    "    } else {\n"
    "        if (tid == 0u) {\n"
    "            for (uint i = 0u; i < N; i++) pi[i] = ushort(i);\n"
    "            for (uint i = N - 1u; i > 0u; i--) {\n"
    "                const uint4 rw = philox4x32_10(i >> 2, P.b_base + b, 0x54535031u, 0u, P.k0, P.k1);\n"
    "                const uint w = (i & 3u) == 0u ? rw.x : ((i & 3u) == 1u ? rw.y : ((i & 3u) == 2u ? rw.z : rw.w));\n"
    "                const uint j = mulhi(w, i + 1u);\n"
    "                const ushort tmp = pi[i]; pi[i] = pi[j]; pi[j] = tmp;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "\n"
    "    // Load tour-ordered coordinates & edge lengths into TG-SRAM.\n"
    "    if (P.kind == 0u) {\n"
    "        for (uint k = tid; k < N; k += TG) {\n"
    "            const uint c = pi[k];\n"
    "            cx[k] = ldexp(gb[c * 2u], -se);\n"
    "            cy[k] = ldexp(gb[c * 2u + 1u], -se);\n"
    "        }\n"
    "    } else if (P.kind == 1u) {\n"
    "        for (uint k = tid; k < N; k += TG) {\n"
    "            const uint c = pi[k];\n"
    "            cx[k] = ldexp(gb[c * 3u], -se);\n"
    "            cy[k] = ldexp(gb[c * 3u + 1u], -se);\n"
    "            cz[k] = ldexp(gb[c * 3u + 2u], -se);\n"
    "        }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u && P.kind != 2u) {\n"
    "        cx[N] = cx[0]; cy[N] = cy[0];\n"
    "        if (P.kind == 1u) cz[N] = cz[0];\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint k = tid; k < N; k += TG) {\n"
    "        const uint kn = (k + 1u == N) ? 0u : (k + 1u);\n"
    "        if (P.kind == 0u) elen[k] = tsp_d2(cx[k], cy[k], cx[kn], cy[kn]);\n"
    "        else if (P.kind == 1u) elen[k] = tsp_d3(cx[k], cy[k], cz[k], cx[kn], cy[kn], cz[kn]);\n"
    "        else elen[k] = ldexp(gb[(ulong)pi[k] * N + pi[kn]], -se);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    uint iters = 0u;\n"
    "    uint converged = 0u;\n"
    "    const uint half_rows = (N - 1u) / 2u;\n"
    "    while (iters < P.max_iters) {\n"
    "        float bg = 0.0f;\n"
    "        uint bi = 0xFFFFFFFFu, bj = 0xFFFFFFFFu;\n"
    "        // Balanced triangular row pairing: row p + row (N - 3 - p).\n"
    "        for (uint p = tid; p < half_rows; p += TG) {\n"
    "            for (uint side = 0u; side < 2u; side++) {\n"
    "                const uint i = (side == 0u) ? p : (N - 3u - p);\n"
    "                if (side == 1u && i == p) continue;\n"
    "                if (i + 2u >= N) continue;\n"
    "                const uint j_end = (i == 0u) ? (N - 1u) : N;\n"
    "                const float ei = elen[i];\n"
    "                if (P.kind == 0u) {\n"
    "                    const float ax = cx[i], ay = cy[i], bx = cx[i + 1u], by = cy[i + 1u];\n"
    "                    for (uint j = i + 2u; j < j_end; j++) {\n"
    "                        const float cur = ei + elen[j];\n"
    "                        const float alt = tsp_d2(ax, ay, cx[j], cy[j]) + tsp_d2(bx, by, cx[j + 1u], cy[j + 1u]);\n"
    "                        const float gain = cur - alt;\n"
    "                        if (gain > 1e-6f * cur) {\n"
    "                            if (first_imp) {\n"
    "                                if (bi == 0xFFFFFFFFu || i < bi || (i == bi && j < bj)) { bg = gain; bi = i; bj = j; }\n"
    "                                break;\n"
    "                            } else if (gain > bg || (gain == bg && (i < bi || (i == bi && j < bj)))) {\n"
    "                                bg = gain; bi = i; bj = j;\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                } else if (P.kind == 1u) {\n"
    "                    const float ax = cx[i], ay = cy[i], az = cz[i];\n"
    "                    const float bx = cx[i + 1u], by = cy[i + 1u], bz = cz[i + 1u];\n"
    "                    for (uint j = i + 2u; j < j_end; j++) {\n"
    "                        const float cur = ei + elen[j];\n"
    "                        const float alt = tsp_d3(ax, ay, az, cx[j], cy[j], cz[j]) + tsp_d3(bx, by, bz, cx[j + 1u], cy[j + 1u], cz[j + 1u]);\n"
    "                        const float gain = cur - alt;\n"
    "                        if (gain > 1e-6f * cur) {\n"
    "                            if (first_imp) {\n"
    "                                if (bi == 0xFFFFFFFFu || i < bi || (i == bi && j < bj)) { bg = gain; bi = i; bj = j; }\n"
    "                                break;\n"
    "                            } else if (gain > bg || (gain == bg && (i < bi || (i == bi && j < bj)))) {\n"
    "                                bg = gain; bi = i; bj = j;\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                } else {\n"
    "                    device const float *da = gb + (ulong)pi[i] * N;\n"
    "                    device const float *db = gb + (ulong)pi[i + 1u] * N;\n"
    "                    for (uint j = i + 2u; j < j_end; j++) {\n"
    "                        const uint jn = (j + 1u == N) ? 0u : (j + 1u);\n"
    "                        const float cur = ei + elen[j];\n"
    "                        const float alt = ldexp(da[pi[j]], -se) + ldexp(db[pi[jn]], -se);\n"
    "                        const float gain = cur - alt;\n"
    "                        if (gain > 1e-6f * cur) {\n"
    "                            if (first_imp) {\n"
    "                                if (bi == 0xFFFFFFFFu || i < bi || (i == bi && j < bj)) { bg = gain; bi = i; bj = j; }\n"
    "                                break;\n"
    "                            } else if (gain > bg || (gain == bg && (i < bi || (i == bi && j < bj)))) {\n"
    "                                bg = gain; bi = i; bj = j;\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        red_g[tid] = bg; red_i[tid] = bi; red_j[tid] = bj;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float gbg = 0.0f;\n"
    "            uint gbi = 0xFFFFFFFFu, gbj = 0xFFFFFFFFu;\n"
    "            for (uint q = 0u; q < TG; q++) {\n"
    "                if (red_i[q] == 0xFFFFFFFFu) continue;\n"
    "                if (first_imp) {\n"
    "                    if (gbi == 0xFFFFFFFFu || red_i[q] < gbi || (red_i[q] == gbi && red_j[q] < gbj)) {\n"
    "                        gbg = red_g[q]; gbi = red_i[q]; gbj = red_j[q];\n"
    "                    }\n"
    "                } else if (red_g[q] > gbg || (red_g[q] == gbg && (red_i[q] < gbi || (red_i[q] == gbi && red_j[q] < gbj)))) {\n"
    "                    gbg = red_g[q]; gbi = red_i[q]; gbj = red_j[q];\n"
    "                }\n"
    "            }\n"
    "            sh_move_type = (gbi != 0xFFFFFFFFu) ? 1u : 0u;\n"
    "            sh_mi = gbi; sh_mj = gbj;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const uint mtype = sh_move_type;\n"
    "        const uint mi = sh_mi, mj = sh_mj;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (mtype == 1u) {\n"
    "            const uint seg_len = mj - mi;\n"
    "            const uint half_seg = seg_len >> 1;\n"
    "            for (uint d = tid; d < half_seg; d += TG) {\n"
    "                const uint l = mi + 1u + d, r = mj - d;\n"
    "                const ushort tp = pi[l]; pi[l] = pi[r]; pi[r] = tp;\n"
    "                if (P.kind != 2u) {\n"
    "                    const float tx = cx[l]; cx[l] = cx[r]; cx[r] = tx;\n"
    "                    const float ty = cy[l]; cy[l] = cy[r]; cy[r] = ty;\n"
    "                    if (P.kind == 1u) { const float tz = cz[l]; cz[l] = cz[r]; cz[r] = tz; }\n"
    "                }\n"
    "            }\n"
    "            if (seg_len > 2u) {\n"
    "                const uint half_el = (seg_len - 1u) >> 1;\n"
    "                for (uint d = tid; d < half_el; d += TG) {\n"
    "                    const uint l = mi + 1u + d, r = mj - 1u - d;\n"
    "                    const float te = elen[l]; elen[l] = elen[r]; elen[r] = te;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid == 0u) {\n"
    "                if (P.kind == 0u) {\n"
    "                    cx[N] = cx[0]; cy[N] = cy[0];\n"
    "                    elen[mi] = tsp_d2(cx[mi], cy[mi], cx[mi + 1u], cy[mi + 1u]);\n"
    "                    elen[mj] = tsp_d2(cx[mj], cy[mj], cx[mj + 1u], cy[mj + 1u]);\n"
    "                } else if (P.kind == 1u) {\n"
    "                    cx[N] = cx[0]; cy[N] = cy[0]; cz[N] = cz[0];\n"
    "                    elen[mi] = tsp_d3(cx[mi], cy[mi], cz[mi], cx[mi + 1u], cy[mi + 1u], cz[mi + 1u]);\n"
    "                    elen[mj] = tsp_d3(cx[mj], cy[mj], cz[mj], cx[mj + 1u], cy[mj + 1u], cz[mj + 1u]);\n"
    "                } else {\n"
    "                    const uint jn = (mj + 1u == N) ? 0u : (mj + 1u);\n"
    "                    elen[mi] = ldexp(gb[(ulong)pi[mi] * N + pi[mi + 1u]], -se);\n"
    "                    elen[mj] = ldexp(gb[(ulong)pi[mj] * N + pi[jn]], -se);\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            iters++;\n"
    "            continue;\n"
    "        }\n"
    "        if (do_or1 && N >= 4u) {\n"
    "            float og = 0.0f;\n"
    "            uint oi = 0xFFFFFFFFu, op = 0xFFFFFFFFu;\n"
    "            for (uint i = tid; i < N; i += TG) {\n"
    "                const uint pr = (i == 0u) ? (N - 1u) : (i - 1u);\n"
    "                const uint nx = (i + 1u == N) ? 0u : (i + 1u);\n"
    "                float d_pn;\n"
    "                if (P.kind == 0u) d_pn = tsp_d2(cx[pr], cy[pr], cx[nx], cy[nx]);\n"
    "                else if (P.kind == 1u) d_pn = tsp_d3(cx[pr], cy[pr], cz[pr], cx[nx], cy[nx], cz[nx]);\n"
    "                else d_pn = ldexp(gb[(ulong)pi[pr] * N + pi[nx]], -se);\n"
    "                const float rsave = elen[pr] + elen[i] - d_pn;\n"
    "                for (uint p = 0u; p < N; p++) {\n"
    "                    if (p == i || p == pr) continue;\n"
    "                    const uint pn = (p + 1u == N) ? 0u : (p + 1u);\n"
    "                    float d1, d2;\n"
    "                    if (P.kind == 0u) {\n"
    "                        d1 = tsp_d2(cx[p], cy[p], cx[i], cy[i]);\n"
    "                        d2 = tsp_d2(cx[i], cy[i], cx[pn], cy[pn]);\n"
    "                    } else if (P.kind == 1u) {\n"
    "                        d1 = tsp_d3(cx[p], cy[p], cz[p], cx[i], cy[i], cz[i]);\n"
    "                        d2 = tsp_d3(cx[i], cy[i], cz[i], cx[pn], cy[pn], cz[pn]);\n"
    "                    } else {\n"
    "                        d1 = ldexp(gb[(ulong)pi[p] * N + pi[i]], -se);\n"
    "                        d2 = ldexp(gb[(ulong)pi[i] * N + pi[pn]], -se);\n"
    "                    }\n"
    "                    const float cur = elen[pr] + elen[i] + elen[p];\n"
    "                    const float gain = rsave + elen[p] - d1 - d2;\n"
    "                    if (gain > 1e-6f * cur && gain > og) { og = gain; oi = i; op = p; }\n"
    "                }\n"
    "            }\n"
    "            red_g[tid] = og; red_i[tid] = oi; red_j[tid] = op;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid == 0u) {\n"
    "                float gog = 0.0f;\n"
    "                uint goi = 0xFFFFFFFFu, gop = 0xFFFFFFFFu;\n"
    "                for (uint q = 0u; q < TG; q++) {\n"
    "                    if (red_i[q] != 0xFFFFFFFFu && red_g[q] > gog) {\n"
    "                        gog = red_g[q]; goi = red_i[q]; gop = red_j[q];\n"
    "                    }\n"
    "                }\n"
    "                sh_move_type = (goi != 0xFFFFFFFFu) ? 2u : 0u;\n"
    "                sh_mi = goi; sh_mj = gop;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            const uint om = sh_move_type, omi = sh_mi, omp = sh_mj;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (om == 2u) {\n"
    "                if (tid == 0u) {\n"
    "                    const ushort city = pi[omi];\n"
    "                    const float vx = cx[omi], vy = cy[omi], vz = cz[omi];\n"
    "                    if (omi < omp) {\n"
    "                        for (uint k = omi; k < omp; k++) {\n"
    "                            pi[k] = pi[k + 1u];\n"
    "                            if (P.kind != 2u) { cx[k] = cx[k + 1u]; cy[k] = cy[k + 1u]; if (P.kind == 1u) cz[k] = cz[k + 1u]; }\n"
    "                        }\n"
    "                        pi[omp] = city;\n"
    "                        if (P.kind != 2u) { cx[omp] = vx; cy[omp] = vy; if (P.kind == 1u) cz[omp] = vz; }\n"
    "                    } else {\n"
    "                        const uint dst = omp + 1u;\n"
    "                        for (uint k = omi; k > dst; k--) {\n"
    "                            pi[k] = pi[k - 1u];\n"
    "                            if (P.kind != 2u) { cx[k] = cx[k - 1u]; cy[k] = cy[k - 1u]; if (P.kind == 1u) cz[k] = cz[k - 1u]; }\n"
    "                        }\n"
    "                        pi[dst] = city;\n"
    "                        if (P.kind != 2u) { cx[dst] = vx; cy[dst] = vy; if (P.kind == 1u) cz[dst] = vz; }\n"
    "                    }\n"
    "                    if (P.kind != 2u) { cx[N] = cx[0]; cy[N] = cy[0]; if (P.kind == 1u) cz[N] = cz[0]; }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                for (uint k = tid; k < N; k += TG) {\n"
    "                    const uint kn = (k + 1u == N) ? 0u : (k + 1u);\n"
    "                    if (P.kind == 0u) elen[k] = tsp_d2(cx[k], cy[k], cx[kn], cy[kn]);\n"
    "                    else if (P.kind == 1u) elen[k] = tsp_d3(cx[k], cy[k], cz[k], cx[kn], cy[kn], cz[kn]);\n"
    "                    else elen[k] = ldexp(gb[(ulong)pi[k] * N + pi[kn]], -se);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                iters++;\n"
    "                continue;\n"
    "            }\n"
    "        }\n"
    "        converged = 1u;\n"
    "        break;\n"
    "    }\n"
    "\n"
    "    device uint *tout = tours_out + (ulong)b * N;\n"
    "    float s_hi = 0.0f, s_lo = 0.0f;\n"
    "    for (uint k = tid; k < N; k += TG) {\n"
    "        tout[k] = uint(pi[k]);\n"
    "        two_sum(s_hi, s_lo, elen[k]);\n"
    "    }\n"
    "    red_g[tid] = s_hi;\n"
    "    threadgroup float red_lo[TG];\n"
    "    red_lo[tid] = s_lo;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float ghi = 0.0f, glo = 0.0f;\n"
    "        for (uint q = 0u; q < TG; q++) {\n"
    "            two_sum(ghi, glo, red_g[q]);\n"
    "            glo += red_lo[q];\n"
    "        }\n"
    "        const float lf = ldexp(ghi + glo, se);\n"
    "        lengths_out[b] = lf;\n"
    "        if (!isfinite(lf)) atomic_fetch_or_explicit(&st_buf[0], ST_NONFIN, memory_order_relaxed);\n"
    "        if (P.has_conv != 0u) conv_out[b] = converged;\n"
    "        if (P.has_iters != 0u) iters_out[b] = iters;\n"
    "    }\n"
    "}\n"
    "\n"
    "// General device-memory 2-Opt TSP fallback for N > 1024.\n"
    "kernel void tsp_solve_global(device const float *geom [[buffer(0)]],\n"
    "                             device const uint *init_tours [[buffer(1)]],\n"
    "                             device const int *se_arr [[buffer(2)]],\n"
    "                             device uint *tours_out [[buffer(3)]],\n"
    "                             device float *lengths_out [[buffer(4)]],\n"
    "                             device uint *conv_out [[buffer(5)]],\n"
    "                             device uint *iters_out [[buffer(6)]],\n"
    "                             device atomic_uint *st_buf [[buffer(7)]],\n"
    "                             device float *work [[buffer(8)]],\n"
    "                             device atomic_uint *seen_g [[buffer(9)]],\n"
    "                             constant TspP &P [[buffer(10)]],\n"
    "                             uint b [[threadgroup_position_in_grid]],\n"
    "                             uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    const uint N = P.n;\n"
    "    const bool batched_g = (P.flags & 4u) != 0u;\n"
    "    const ulong one = (P.kind == 0u) ? (ulong)N * 2ul\n"
    "                    : ((P.kind == 1u) ? (ulong)N * 3ul : (ulong)N * N);\n"
    "    device const float *gb = geom + (batched_g ? (ulong)b * one : 0ul);\n"
    "    const int se = se_arr[batched_g ? b : 0u];\n"
    "    device uint *pi = tours_out + (ulong)b * N;\n"
    "    const ulong wstride = (ulong)(N + 4u) * 4ul;\n"
    "    device float *cx = work + (ulong)b * wstride;\n"
    "    device float *cy = cx + (N + 4u);\n"
    "    device float *cz = cy + (N + 4u);\n"
    "    device float *elen = cz + (N + 4u);\n"
    "    const uint sw_words = (N + 31u) / 32u;\n"
    "    device atomic_uint *seen = seen_g + (ulong)b * sw_words;\n"
    "\n"
    "    threadgroup uint sh_bad, sh_m, sh_mi, sh_mj;\n"
    "    threadgroup float red_g[TG], red_lo[TG];\n"
    "    threadgroup uint red_i[TG], red_j[TG];\n"
    "    for (uint w = tid; w < sw_words; w += TG) atomic_store_explicit(&seen[w], 0u, memory_order_relaxed);\n"
    "    if (tid == 0u) sh_bad = 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    if (P.has_init != 0u) {\n"
    "        device const uint *it = init_tours + (ulong)b * N;\n"
    "        uint lbad = 0u;\n"
    "        for (uint i = tid; i < N; i += TG) {\n"
    "            const uint c = it[i];\n"
    "            if (c >= N) lbad = 1u;\n"
    "            else {\n"
    "                const uint prev = atomic_fetch_or_explicit(&seen[c >> 5], 1u << (c & 31u), memory_order_relaxed);\n"
    "                if ((prev & (1u << (c & 31u))) != 0u) lbad = 1u;\n"
    "                pi[i] = c;\n"
    "            }\n"
    "        }\n"
    "        if (lbad != 0u) { atomic_fetch_or_explicit(&st_buf[0], ST_RANGE, memory_order_relaxed); sh_bad = 1u; }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        if (sh_bad != 0u) return;\n"
    "    } else {\n"
    "        if (tid == 0u) {\n"
    "            for (uint i = 0u; i < N; i++) pi[i] = i;\n"
    "            for (uint i = N - 1u; i > 0u; i--) {\n"
    "                const uint4 rw = philox4x32_10(i >> 2, P.b_base + b, 0x54535031u, 0u, P.k0, P.k1);\n"
    "                const uint w = (i & 3u) == 0u ? rw.x : ((i & 3u) == 1u ? rw.y : ((i & 3u) == 2u ? rw.z : rw.w));\n"
    "                const uint j = mulhi(w, i + 1u);\n"
    "                const uint tmp = pi[i]; pi[i] = pi[j]; pi[j] = tmp;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "    }\n"
    "    if (P.kind == 0u) {\n"
    "        for (uint k = tid; k < N; k += TG) { const uint c = pi[k]; cx[k] = ldexp(gb[c * 2u], -se); cy[k] = ldexp(gb[c * 2u + 1u], -se); }\n"
    "    } else if (P.kind == 1u) {\n"
    "        for (uint k = tid; k < N; k += TG) { const uint c = pi[k]; cx[k] = ldexp(gb[c * 3u], -se); cy[k] = ldexp(gb[c * 3u + 1u], -se); cz[k] = ldexp(gb[c * 3u + 2u], -se); }\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    if (tid == 0u && P.kind != 2u) { cx[N] = cx[0]; cy[N] = cy[0]; if (P.kind == 1u) cz[N] = cz[0]; }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    for (uint k = tid; k < N; k += TG) {\n"
    "        const uint kn = (k + 1u == N) ? 0u : (k + 1u);\n"
    "        if (P.kind == 0u) elen[k] = tsp_d2(cx[k], cy[k], cx[kn], cy[kn]);\n"
    "        else if (P.kind == 1u) elen[k] = tsp_d3(cx[k], cy[k], cz[k], cx[kn], cy[kn], cz[kn]);\n"
    "        else elen[k] = ldexp(gb[(ulong)pi[k] * N + pi[kn]], -se);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    uint iters = 0u, converged = 0u;\n"
    "    const bool do_or1 = (P.flags & 1u) != 0u;\n"
    "    const bool first_imp = (P.flags & 2u) != 0u;\n"
    "    const uint half_rows = (N - 1u) / 2u;\n"
    "    while (iters < P.max_iters) {\n"
    "        float bg = 0.0f; uint bi = 0xFFFFFFFFu, bj = 0xFFFFFFFFu;\n"
    "        for (uint p = tid; p < half_rows; p += TG) {\n"
    "            for (uint side = 0u; side < 2u; side++) {\n"
    "                const uint i = (side == 0u) ? p : (N - 3u - p);\n"
    "                if (side == 1u && i == p) continue;\n"
    "                if (i + 2u >= N) continue;\n"
    "                const uint j_end = (i == 0u) ? (N - 1u) : N;\n"
    "                const float ei = elen[i];\n"
    "                for (uint j = i + 2u; j < j_end; j++) {\n"
    "                    const float cur = ei + elen[j];\n"
    "                    float alt;\n"
    "                    if (P.kind == 0u) alt = tsp_d2(cx[i], cy[i], cx[j], cy[j]) + tsp_d2(cx[i + 1u], cy[i + 1u], cx[j + 1u], cy[j + 1u]);\n"
    "                    else if (P.kind == 1u) alt = tsp_d3(cx[i], cy[i], cz[i], cx[j], cy[j], cz[j]) + tsp_d3(cx[i + 1u], cy[i + 1u], cz[i + 1u], cx[j + 1u], cy[j + 1u], cz[j + 1u]);\n"
    "                    else { const uint jn = (j + 1u == N) ? 0u : (j + 1u); alt = ldexp(gb[(ulong)pi[i] * N + pi[j]], -se) + ldexp(gb[(ulong)pi[i + 1u] * N + pi[jn]], -se); }\n"
    "                    const float gain = cur - alt;\n"
    "                    if (gain > 1e-6f * cur) {\n"
    "                        if (first_imp) {\n"
    "                            if (bi == 0xFFFFFFFFu || i < bi || (i == bi && j < bj)) { bg = gain; bi = i; bj = j; }\n"
    "                            break;\n"
    "                        } else if (gain > bg || (gain == bg && (i < bi || (i == bi && j < bj)))) {\n"
    "                            bg = gain; bi = i; bj = j;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "        red_g[tid] = bg; red_i[tid] = bi; red_j[tid] = bj;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float gbg = 0.0f; uint gbi = 0xFFFFFFFFu, gbj = 0xFFFFFFFFu;\n"
    "            for (uint q = 0u; q < TG; q++) {\n"
    "                if (red_i[q] == 0xFFFFFFFFu) continue;\n"
    "                if (first_imp) {\n"
    "                    if (gbi == 0xFFFFFFFFu || red_i[q] < gbi || (red_i[q] == gbi && red_j[q] < gbj)) { gbg = red_g[q]; gbi = red_i[q]; gbj = red_j[q]; }\n"
    "                } else if (red_g[q] > gbg || (red_g[q] == gbg && (red_i[q] < gbi || (red_i[q] == gbi && red_j[q] < gbj)))) {\n"
    "                    gbg = red_g[q]; gbi = red_i[q]; gbj = red_j[q];\n"
    "                }\n"
    "            }\n"
    "            sh_m = (gbi != 0xFFFFFFFFu) ? 1u : 0u; sh_mi = gbi; sh_mj = gbj;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const uint mv = sh_m, mi = sh_mi, mj = sh_mj;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (mv == 1u) {\n"
    "            const uint seg_len = mj - mi;\n"
    "            for (uint d = tid; d < (seg_len >> 1); d += TG) {\n"
    "                const uint l = mi + 1u + d, r = mj - d;\n"
    "                const uint tp = pi[l]; pi[l] = pi[r]; pi[r] = tp;\n"
    "                if (P.kind != 2u) {\n"
    "                    const float tx = cx[l]; cx[l] = cx[r]; cx[r] = tx;\n"
    "                    const float ty = cy[l]; cy[l] = cy[r]; cy[r] = ty;\n"
    "                    if (P.kind == 1u) { const float tz = cz[l]; cz[l] = cz[r]; cz[r] = tz; }\n"
    "                }\n"
    "            }\n"
    "            if (seg_len > 2u) {\n"
    "                for (uint d = tid; d < ((seg_len - 1u) >> 1); d += TG) {\n"
    "                    const uint l = mi + 1u + d, r = mj - 1u - d;\n"
    "                    const float te = elen[l]; elen[l] = elen[r]; elen[r] = te;\n"
    "                }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "            if (tid == 0u) {\n"
    "                if (P.kind == 0u) { cx[N] = cx[0]; cy[N] = cy[0]; elen[mi] = tsp_d2(cx[mi], cy[mi], cx[mi + 1u], cy[mi + 1u]); elen[mj] = tsp_d2(cx[mj], cy[mj], cx[mj + 1u], cy[mj + 1u]); }\n"
    "                else if (P.kind == 1u) { cx[N] = cx[0]; cy[N] = cy[0]; cz[N] = cz[0]; elen[mi] = tsp_d3(cx[mi], cy[mi], cz[mi], cx[mi + 1u], cy[mi + 1u], cz[mi + 1u]); elen[mj] = tsp_d3(cx[mj], cy[mj], cz[mj], cx[mj + 1u], cy[mj + 1u], cz[mj + 1u]); }\n"
    "                else { const uint jn = (mj + 1u == N) ? 0u : (mj + 1u); elen[mi] = ldexp(gb[(ulong)pi[mi] * N + pi[mi + 1u]], -se); elen[mj] = ldexp(gb[(ulong)pi[mj] * N + pi[jn]], -se); }\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device);\n"
    "            iters++;\n"
    "            continue;\n"
    "        }\n"
    "        if (do_or1 && N >= 4u) {\n"
    "            float og = 0.0f; uint oi = 0xFFFFFFFFu, op = 0xFFFFFFFFu;\n"
    "            for (uint i = tid; i < N; i += TG) {\n"
    "                const uint pr = (i == 0u) ? (N - 1u) : (i - 1u);\n"
    "                const uint nx = (i + 1u == N) ? 0u : (i + 1u);\n"
    "                float d_pn;\n"
    "                if (P.kind == 0u) d_pn = tsp_d2(cx[pr], cy[pr], cx[nx], cy[nx]);\n"
    "                else if (P.kind == 1u) d_pn = tsp_d3(cx[pr], cy[pr], cz[pr], cx[nx], cy[nx], cz[nx]);\n"
    "                else d_pn = ldexp(gb[(ulong)pi[pr] * N + pi[nx]], -se);\n"
    "                const float rsave = elen[pr] + elen[i] - d_pn;\n"
    "                for (uint p = 0u; p < N; p++) {\n"
    "                    if (p == i || p == pr) continue;\n"
    "                    const uint pn = (p + 1u == N) ? 0u : (p + 1u);\n"
    "                    float d1, d2;\n"
    "                    if (P.kind == 0u) { d1 = tsp_d2(cx[p], cy[p], cx[i], cy[i]); d2 = tsp_d2(cx[i], cy[i], cx[pn], cy[pn]); }\n"
    "                    else if (P.kind == 1u) { d1 = tsp_d3(cx[p], cy[p], cz[p], cx[i], cy[i], cz[i]); d2 = tsp_d3(cx[i], cy[i], cz[i], cx[pn], cy[pn], cz[pn]); }\n"
    "                    else { d1 = ldexp(gb[(ulong)pi[p] * N + pi[i]], -se); d2 = ldexp(gb[(ulong)pi[i] * N + pi[pn]], -se); }\n"
    "                    const float cur = elen[pr] + elen[i] + elen[p];\n"
    "                    const float gain = rsave + elen[p] - d1 - d2;\n"
    "                    if (gain > 1e-6f * cur && gain > og) { og = gain; oi = i; op = p; }\n"
    "                }\n"
    "            }\n"
    "            red_g[tid] = og; red_i[tid] = oi; red_j[tid] = op;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid == 0u) {\n"
    "                float gog = 0.0f; uint goi = 0xFFFFFFFFu, gop = 0xFFFFFFFFu;\n"
    "                for (uint q = 0u; q < TG; q++) if (red_i[q] != 0xFFFFFFFFu && red_g[q] > gog) { gog = red_g[q]; goi = red_i[q]; gop = red_j[q]; }\n"
    "                sh_m = (goi != 0xFFFFFFFFu) ? 2u : 0u; sh_mi = goi; sh_mj = gop;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            const uint om = sh_m, omi = sh_mi, omp = sh_mj;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (om == 2u) {\n"
    "                if (tid == 0u) {\n"
    "                    const uint city = pi[omi];\n"
    "                    const float vx = cx[omi], vy = cy[omi], vz = cz[omi];\n"
    "                    if (omi < omp) {\n"
    "                        for (uint k = omi; k < omp; k++) {\n"
    "                            pi[k] = pi[k + 1u];\n"
    "                            if (P.kind != 2u) { cx[k] = cx[k + 1u]; cy[k] = cy[k + 1u]; if (P.kind == 1u) cz[k] = cz[k + 1u]; }\n"
    "                        }\n"
    "                        pi[omp] = city;\n"
    "                        if (P.kind != 2u) { cx[omp] = vx; cy[omp] = vy; if (P.kind == 1u) cz[omp] = vz; }\n"
    "                    } else {\n"
    "                        const uint dst = omp + 1u;\n"
    "                        for (uint k = omi; k > dst; k--) {\n"
    "                            pi[k] = pi[k - 1u];\n"
    "                            if (P.kind != 2u) { cx[k] = cx[k - 1u]; cy[k] = cy[k - 1u]; if (P.kind == 1u) cz[k] = cz[k - 1u]; }\n"
    "                        }\n"
    "                        pi[dst] = city;\n"
    "                        if (P.kind != 2u) { cx[dst] = vx; cy[dst] = vy; if (P.kind == 1u) cz[dst] = vz; }\n"
    "                    }\n"
    "                    if (P.kind != 2u) { cx[N] = cx[0]; cy[N] = cy[0]; if (P.kind == 1u) cz[N] = cz[0]; }\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                for (uint k = tid; k < N; k += TG) {\n"
    "                    const uint kn = (k + 1u == N) ? 0u : (k + 1u);\n"
    "                    if (P.kind == 0u) elen[k] = tsp_d2(cx[k], cy[k], cx[kn], cy[kn]);\n"
    "                    else if (P.kind == 1u) elen[k] = tsp_d3(cx[k], cy[k], cz[k], cx[kn], cy[kn], cz[kn]);\n"
    "                    else elen[k] = ldexp(gb[(ulong)pi[k] * N + pi[kn]], -se);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device);\n"
    "                iters++;\n"
    "                continue;\n"
    "            }\n"
    "        }\n"
    "        converged = 1u;\n"
    "        break;\n"
    "    }\n"
    "    float s_hi = 0.0f, s_lo = 0.0f;\n"
    "    for (uint k = tid; k < N; k += TG) two_sum(s_hi, s_lo, elen[k]);\n"
    "    red_g[tid] = s_hi; red_lo[tid] = s_lo;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float ghi = 0.0f, glo = 0.0f;\n"
    "        for (uint q = 0u; q < TG; q++) { two_sum(ghi, glo, red_g[q]); glo += red_lo[q]; }\n"
    "        const float lf = ldexp(ghi + glo, se);\n"
    "        lengths_out[b] = lf;\n"
    "        if (!isfinite(lf)) atomic_fetch_or_explicit(&st_buf[0], ST_NONFIN, memory_order_relaxed);\n"
    "        if (P.has_conv != 0u) conv_out[b] = converged;\n"
    "        if (P.has_iters != 0u) iters_out[b] = iters;\n"
    "    }\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------\n"
    "// 4. Batched Exact Primal-Dual Linear Sum Assignment (Jonker-Volgenant)\n"
    "//    Tier 1: 1 simdgroup (32 threads) per instance for N <= 128\n"
    "//    (zero threadgroup_barrier; 100% registers + simd_shuffle!)\n"
    "// -------------------------------------------------------------------\n"
    "template <uint COLS>\n"
    "static inline void lap_simd_impl(device const float *cost,\n"
    "                                 device uint *assign_out,\n"
    "                                 device float *u_out,\n"
    "                                 device float *v_out,\n"
    "                                 device float *total_out,\n"
    "                                 device atomic_uint *st_buf,\n"
    "                                 constant LapP &P,\n"
    "                                 uint b, uint sid)\n"
    "{\n"
    "    if (b >= P.batch) return;\n"
    "    const uint N = P.n;\n"
    "    device const float *C = cost + (ulong)b * (ulong)N * (ulong)N;\n"
    "    float mx = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    for (uint i = 0u; i < N; i++) {\n"
    "        device const float *row = C + (ulong)i * N;\n"
    "        for (uint k = 0u; k < COLS; k++) {\n"
    "            const uint j = sid + k * 32u;\n"
    "            if (j < N) {\n"
    "                const float val = row[j];\n"
    "                if (!isfinite(val)) bad = ST_NONFIN;\n"
    "                else mx = fmax(mx, fabs(val));\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    bad = simd_or(bad);\n"
    "    if (bad != 0u) {\n"
    "        if (sid == 0u) atomic_fetch_or_explicit(&st_buf[0], ST_NONFIN, memory_order_relaxed);\n"
    "        return;\n"
    "    }\n"
    "    mx = simd_max(mx);\n"
    "    if (mx == 0.0f) {\n"
    "        for (uint k = 0u; k < COLS; k++) {\n"
    "            const uint j = sid + k * 32u;\n"
    "            if (j < N) {\n"
    "                assign_out[(ulong)b * N + j] = j;\n"
    "                if (P.has_u != 0u) u_out[(ulong)b * N + j] = 0.0f;\n"
    "                if (P.has_v != 0u) v_out[(ulong)b * N + j] = 0.0f;\n"
    "            }\n"
    "        }\n"
    "        if (sid == 0u) total_out[b] = 0.0f;\n"
    "        return;\n"
    "    }\n"
    "    int se = 0;\n"
    "    (void)frexp(mx, se);\n"
    "\n"
    "    float u[COLS], v[COLS], mv[COLS];\n"
    "    int r2c[COLS], c2r[COLS], pred[COLS];\n"
    "    uchar sr[COLS], sc[COLS];\n"
    "    for (uint k = 0u; k < COLS; k++) {\n"
    "        u[k] = 0.0f; v[k] = INFINITY;\n"
    "        r2c[k] = -1; c2r[k] = -1;\n"
    "    }\n"
    "\n"
    "    // Step 1 & 2: Row reduction + Column reduction.\n"
    "    for (uint i = 0u; i < N; i++) {\n"
    "        device const float *row = C + (ulong)i * N;\n"
    "        float rmin = INFINITY;\n"
    "        float vals[COLS];\n"
    "        for (uint k = 0u; k < COLS; k++) {\n"
    "            const uint j = sid + k * 32u;\n"
    "            vals[k] = (j < N) ? ldexp(row[j], -se) : INFINITY;\n"
    "            rmin = fmin(rmin, vals[k]);\n"
    "        }\n"
    "        const float ui = simd_min(rmin);\n"
    "        const uint ik = i >> 5, il = i & 31u;\n"
    "        if (sid == il) u[ik] = ui;\n"
    "        for (uint k = 0u; k < COLS; k++) {\n"
    "            const uint j = sid + k * 32u;\n"
    "            if (j < N) v[k] = fmin(v[k], vals[k] - ui);\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Step 3: Greedy initial matching on tight edges.\n"
    "    for (uint i = 0u; i < N; i++) {\n"
    "        const uint ik = i >> 5, il = i & 31u;\n"
    "        const float ui = simd_broadcast(u[ik], ushort(il));\n"
    "        device const float *row = C + (ulong)i * N;\n"
    "        int picked = -1;\n"
    "        for (uint k = 0u; k < COLS; k++) {\n"
    "            const uint j = sid + k * 32u;\n"
    "            const bool ok = (j < N && c2r[k] == -1 && (ldexp(row[j], -se) - ui - v[k]) <= 0.0f);\n"
    "            const uint mask = ballot_u32(ok);\n"
    "            if (mask != 0u) {\n"
    "                const uint wln = ctz(mask);\n"
    "                picked = int(wln + k * 32u);\n"
    "                if (sid == wln) c2r[k] = int(i);\n"
    "                break;\n"
    "            }\n"
    "        }\n"
    "        if (picked >= 0 && sid == il) r2c[ik] = picked;\n"
    "    }\n"
    "\n"
    "    // Step 4: Crouse shortest augmenting path for each unmatched row.\n"
    "    for (uint r0 = 0u; r0 < N; r0++) {\n"
    "        const uint r0k = r0 >> 5, r0l = r0 & 31u;\n"
    "        if (simd_broadcast(r2c[r0k], ushort(r0l)) != -1) continue;\n"
    "        for (uint k = 0u; k < COLS; k++) {\n"
    "            mv[k] = INFINITY; sc[k] = 0u; sr[k] = 0u; pred[k] = -1;\n"
    "        }\n"
    "        uint i = r0;\n"
    "        float minVal = 0.0f;\n"
    "        int sink = -1;\n"
    "        while (sink == -1) {\n"
    "            const uint ik = i >> 5, il = i & 31u;\n"
    "            if (sid == il) sr[ik] = 1u;\n"
    "            const float ui = simd_broadcast(u[ik], ushort(il));\n"
    "            device const float *row = C + (ulong)i * N;\n"
    "            float lbest = INFINITY;\n"
    "            int lk = -1;\n"
    "            for (uint k = 0u; k < COLS; k++) {\n"
    "                const uint j = sid + k * 32u;\n"
    "                if (j >= N || sc[k] != 0u) continue;\n"
    "                float rc = ldexp(row[j], -se) - ui - v[k];\n"
    "                if (rc < 0.0f) rc = 0.0f;\n"
    "                const float d = minVal + rc;\n"
    "                if (d < mv[k]) { mv[k] = d; pred[k] = int(i); }\n"
    "                if (mv[k] < lbest) { lbest = mv[k]; lk = int(k); }\n"
    "            }\n"
    "            const float gmin = simd_min(lbest);\n"
    "            const uint mask = ballot_u32(lk >= 0 && lbest == gmin);\n"
    "            const uint wln = ctz(mask);\n"
    "            const uint wk = uint(simd_broadcast(lk, ushort(wln)));\n"
    "            minVal = gmin;\n"
    "            if (sid == wln) sc[wk] = 1u;\n"
    "            const int nxt = simd_broadcast(c2r[wk], ushort(wln));\n"
    "            if (nxt == -1) sink = int(wln + wk * 32u);\n"
    "            else i = uint(nxt);\n"
    "        }\n"
    "\n"
    "        // Single dual update across all 32 SIMD slots.\n"
    "        if (sid == r0l) u[r0k] += minVal;\n"
    "        for (uint k = 0u; k < COLS; k++) {\n"
    "            const uint r = sid + k * 32u;\n"
    "            const int jc = r2c[k];\n"
    "            const ushort jln = ushort(jc >= 0 ? (uint(jc) & 31u) : 0u);\n"
    "            const uint jbk = jc >= 0 ? (uint(jc) >> 5) : 0u;\n"
    "            float mv_rc = 0.0f;\n"
    "            for (uint bk = 0u; bk < COLS; bk++) {\n"
    "                const float tmp = simd_shuffle(mv[bk], jln);\n"
    "                if (bk == jbk) mv_rc = tmp;\n"
    "            }\n"
    "            if (r < N && sr[k] != 0u && r != r0) {\n"
    "                u[k] += (minVal - mv_rc);\n"
    "            }\n"
    "        }\n"
    "        for (uint k = 0u; k < COLS; k++) {\n"
    "            const uint j = sid + k * 32u;\n"
    "            if (j < N && sc[k] != 0u) v[k] -= (minVal - mv[k]);\n"
    "        }\n"
    "\n"
    "        // Augment backwards from sink to r0.\n"
    "        int j = sink;\n"
    "        for (;;) {\n"
    "            const uint jk = uint(j) >> 5, jl = uint(j) & 31u;\n"
    "            const int p = simd_broadcast(pred[jk], ushort(jl));\n"
    "            if (sid == jl) c2r[jk] = p;\n"
    "            const uint pk = uint(p) >> 5, pl = uint(p) & 31u;\n"
    "            const int prev_j = simd_broadcast(r2c[pk], ushort(pl));\n"
    "            if (sid == pl) r2c[pk] = j;\n"
    "            if (uint(p) == r0) break;\n"
    "            j = prev_j;\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Write outputs & compute TwoSum total cost.\n"
    "    float s_hi = 0.0f, s_lo = 0.0f;\n"
    "    uint out_bad = 0u;\n"
    "    for (uint k = 0u; k < COLS; k++) {\n"
    "        const uint r = sid + k * 32u;\n"
    "        if (r < N) {\n"
    "            const uint c = uint(r2c[k]);\n"
    "            assign_out[(ulong)b * N + r] = c;\n"
    "            two_sum(s_hi, s_lo, ldexp(C[(ulong)r * N + c], -se));\n"
    "            if (P.has_u != 0u) {\n"
    "                const float uf = ldexp(u[k], se);\n"
    "                u_out[(ulong)b * N + r] = uf;\n"
    "                if (!isfinite(uf)) out_bad = ST_NONFIN;\n"
    "            }\n"
    "            if (P.has_v != 0u) {\n"
    "                const float vf = ldexp(v[k], se);\n"
    "                v_out[(ulong)b * N + r] = vf;\n"
    "                if (!isfinite(vf)) out_bad = ST_NONFIN;\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    const float sum_hi = simd_sum(s_hi);\n"
    "    const float sum_lo = simd_sum(s_lo);\n"
    "    out_bad = simd_or(out_bad);\n"
    "    if (sid == 0u) {\n"
    "        const float tf = ldexp(sum_hi + sum_lo, se);\n"
    "        total_out[b] = tf;\n"
    "        if (!isfinite(tf) || out_bad != 0u) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], ST_NONFIN, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void lap_simd32(device const float *cost [[buffer(0)]],\n"
    "                       device uint *assign_out [[buffer(1)]],\n"
    "                       device float *u_out [[buffer(2)]],\n"
    "                       device float *v_out [[buffer(3)]],\n"
    "                       device float *total_out [[buffer(4)]],\n"
    "                       device atomic_uint *st_buf [[buffer(5)]],\n"
    "                       constant LapP &P [[buffer(6)]],\n"
    "                       uint tg [[threadgroup_position_in_grid]],\n"
    "                       uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                       uint sid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    lap_simd_impl<1u>(cost, assign_out, u_out, v_out, total_out, st_buf, P, tg * 4u + sg, sid);\n"
    "}\n"
    "\n"
    "kernel void lap_simd64(device const float *cost [[buffer(0)]],\n"
    "                       device uint *assign_out [[buffer(1)]],\n"
    "                       device float *u_out [[buffer(2)]],\n"
    "                       device float *v_out [[buffer(3)]],\n"
    "                       device float *total_out [[buffer(4)]],\n"
    "                       device atomic_uint *st_buf [[buffer(5)]],\n"
    "                       constant LapP &P [[buffer(6)]],\n"
    "                       uint tg [[threadgroup_position_in_grid]],\n"
    "                       uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                       uint sid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    lap_simd_impl<2u>(cost, assign_out, u_out, v_out, total_out, st_buf, P, tg * 4u + sg, sid);\n"
    "}\n"
    "\n"
    "kernel void lap_simd128(device const float *cost [[buffer(0)]],\n"
    "                        device uint *assign_out [[buffer(1)]],\n"
    "                        device float *u_out [[buffer(2)]],\n"
    "                        device float *v_out [[buffer(3)]],\n"
    "                        device float *total_out [[buffer(4)]],\n"
    "                        device atomic_uint *st_buf [[buffer(5)]],\n"
    "                        constant LapP &P [[buffer(6)]],\n"
    "                        uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                        uint sid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    lap_simd_impl<4u>(cost, assign_out, u_out, v_out, total_out, st_buf, P, tg * 4u + sg, sid);\n"
    "}\n"
    "\n"
    "// Tier 2: 1 TG of 256 threads per instance for 129 <= N <= 512 (TG-SRAM).\n"
    "kernel void lap_tg512(device const float *cost [[buffer(0)]],\n"
    "                      device uint *assign_out [[buffer(1)]],\n"
    "                      device float *u_out [[buffer(2)]],\n"
    "                      device float *v_out [[buffer(3)]],\n"
    "                      device float *total_out [[buffer(4)]],\n"
    "                      device atomic_uint *st_buf [[buffer(5)]],\n"
    "                      constant LapP &P [[buffer(6)]],\n"
    "                      uint b [[threadgroup_position_in_grid]],\n"
    "                      uint tid [[thread_index_in_threadgroup]],\n"
    "                      uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                      uint sid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    const uint N = P.n;\n"
    "    device const float *C = cost + (ulong)b * (ulong)N * (ulong)N;\n"
    "    threadgroup float u[512], v[512], mv[512];\n"
    "    threadgroup int r2c[512], c2r[512], pred[512];\n"
    "    threadgroup uchar sr[512], sc[512];\n"
    "    threadgroup float sg_val[8];\n"
    "    threadgroup uint sg_idx[8];\n"
    "    threadgroup float sh_minv;\n"
    "    threadgroup int sh_sink, sh_cur;\n"
    "    threadgroup int sh_se;\n"
    "    threadgroup uint sh_bad;\n"
    "\n"
    "    float mx = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    const ulong nn = (ulong)N * (ulong)N;\n"
    "    for (ulong k = tid; k < nn; k += TG) {\n"
    "        const float val = C[k];\n"
    "        if (!isfinite(val)) bad = ST_NONFIN;\n"
    "        else mx = fmax(mx, fabs(val));\n"
    "    }\n"
    "    mx = simd_max(mx);\n"
    "    bad = simd_or(bad);\n"
    "    if (sid == 0u) { sg_val[sg] = mx; sg_idx[sg] = bad; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float gmx = 0.0f; uint gbad = 0u;\n"
    "        for (uint q = 0u; q < 8u; q++) { gmx = fmax(gmx, sg_val[q]); gbad |= sg_idx[q]; }\n"
    "        sh_bad = gbad;\n"
    "        int se = 0;\n"
    "        if (gmx > 0.0f) (void)frexp(gmx, se);\n"
    "        sh_se = se;\n"
    "        sg_val[0] = gmx;\n"
    "        if (gbad != 0u) atomic_fetch_or_explicit(&st_buf[0], ST_NONFIN, memory_order_relaxed);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sh_bad != 0u) return;\n"
    "    if (sg_val[0] == 0.0f) {\n"
    "        for (uint i = tid; i < N; i += TG) {\n"
    "            assign_out[(ulong)b * N + i] = i;\n"
    "            if (P.has_u != 0u) u_out[(ulong)b * N + i] = 0.0f;\n"
    "            if (P.has_v != 0u) v_out[(ulong)b * N + i] = 0.0f;\n"
    "        }\n"
    "        if (tid == 0u) total_out[b] = 0.0f;\n"
    "        return;\n"
    "    }\n"
    "    const int se = sh_se;\n"
    "    for (uint j = tid; j < N; j += TG) { v[j] = INFINITY; r2c[j] = -1; c2r[j] = -1; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint i = 0u; i < N; i++) {\n"
    "        device const float *row = C + (ulong)i * N;\n"
    "        float rm = INFINITY;\n"
    "        for (uint j = tid; j < N; j += TG) rm = fmin(rm, ldexp(row[j], -se));\n"
    "        rm = simd_min(rm);\n"
    "        if (sid == 0u) sg_val[sg] = rm;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            float m = INFINITY;\n"
    "            for (uint q = 0u; q < 8u; q++) m = fmin(m, sg_val[q]);\n"
    "            u[i] = m;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const float ui = u[i];\n"
    "        for (uint j = tid; j < N; j += TG) v[j] = fmin(v[j], ldexp(row[j], -se) - ui);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    // Greedy initial matching.\n"
    "    for (uint i = 0u; i < N; i++) {\n"
    "        device const float *row = C + (ulong)i * N;\n"
    "        const float ui = u[i];\n"
    "        uint best_j = 0xFFFFFFFFu;\n"
    "        for (uint j = tid; j < N; j += TG) {\n"
    "            if (c2r[j] == -1 && (ldexp(row[j], -se) - ui - v[j]) <= 0.0f) {\n"
    "                best_j = min(best_j, j);\n"
    "            }\n"
    "        }\n"
    "        best_j = simd_min(best_j);\n"
    "        if (sid == 0u) sg_idx[sg] = best_j;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            uint g = 0xFFFFFFFFu;\n"
    "            for (uint q = 0u; q < 8u; q++) g = min(g, sg_idx[q]);\n"
    "            if (g != 0xFFFFFFFFu) { r2c[i] = int(g); c2r[g] = int(i); }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    // Dijkstra shortest augmenting path for unmatched rows.\n"
    "    for (uint r0 = 0u; r0 < N; r0++) {\n"
    "        if (r2c[r0] != -1) continue;\n"
    "        for (uint j = tid; j < N; j += TG) { mv[j] = INFINITY; sc[j] = 0u; sr[j] = 0u; pred[j] = -1; }\n"
    "        if (tid == 0u) { sh_minv = 0.0f; sh_sink = -1; sh_cur = int(r0); }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        for (;;) {\n"
    "            const int cur_i = sh_cur;\n"
    "            const float cur_mv = sh_minv;\n"
    "            if (tid == 0u) sr[cur_i] = 1u;\n"
    "            const float ui = u[cur_i];\n"
    "            device const float *row = C + (ulong)cur_i * N;\n"
    "            float lb = INFINITY; uint lj = 0xFFFFFFFFu;\n"
    "            for (uint j = tid; j < N; j += TG) {\n"
    "                if (sc[j] != 0u) continue;\n"
    "                float rc = ldexp(row[j], -se) - ui - v[j];\n"
    "                if (rc < 0.0f) rc = 0.0f;\n"
    "                const float d = cur_mv + rc;\n"
    "                if (d < mv[j]) { mv[j] = d; pred[j] = cur_i; }\n"
    "                if (mv[j] < lb || (mv[j] == lb && j < lj)) { lb = mv[j]; lj = j; }\n"
    "            }\n"
    "            const float sm = simd_min(lb);\n"
    "            const uint smask = ballot_u32(lj != 0xFFFFFFFFu && lb == sm);\n"
    "            const uint wln = smask != 0u ? ctz(smask) : 0u;\n"
    "            const uint sj = smask != 0u ? simd_broadcast(lj, ushort(wln)) : 0xFFFFFFFFu;\n"
    "            if (sid == 0u) { sg_val[sg] = sm; sg_idx[sg] = sj; }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid == 0u) {\n"
    "                float gm = INFINITY; uint gj = 0xFFFFFFFFu;\n"
    "                for (uint q = 0u; q < 8u; q++) {\n"
    "                    if (sg_idx[q] != 0xFFFFFFFFu && (sg_val[q] < gm || (sg_val[q] == gm && sg_idx[q] < gj))) {\n"
    "                        gm = sg_val[q]; gj = sg_idx[q];\n"
    "                    }\n"
    "                }\n"
    "                sh_minv = gm;\n"
    "                sc[gj] = 1u;\n"
    "                if (c2r[gj] == -1) sh_sink = int(gj);\n"
    "                else sh_cur = c2r[gj];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            const int done_sink = sh_sink;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (done_sink != -1) break;\n"
    "        }\n"
    "        const float minVal = sh_minv;\n"
    "        if (tid == 0u) u[r0] += minVal;\n"
    "        for (uint r = tid; r < N; r += TG) {\n"
    "            if (sr[r] != 0u && r != r0) u[r] += (minVal - mv[r2c[r]]);\n"
    "        }\n"
    "        for (uint j = tid; j < N; j += TG) {\n"
    "            if (sc[j] != 0u) v[j] -= (minVal - mv[j]);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            int j = sh_sink;\n"
    "            for (;;) {\n"
    "                const int p = pred[j];\n"
    "                c2r[j] = p;\n"
    "                const int prev_j = r2c[p];\n"
    "                r2c[p] = j;\n"
    "                if (uint(p) == r0) break;\n"
    "                j = prev_j;\n"
    "            }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    float s_hi = 0.0f, s_lo = 0.0f;\n"
    "    uint ob = 0u;\n"
    "    for (uint i = tid; i < N; i += TG) {\n"
    "        const uint c = uint(r2c[i]);\n"
    "        assign_out[(ulong)b * N + i] = c;\n"
    "        two_sum(s_hi, s_lo, ldexp(C[(ulong)i * N + c], -se));\n"
    "        if (P.has_u != 0u) { const float uf = ldexp(u[i], se); u_out[(ulong)b * N + i] = uf; if (!isfinite(uf)) ob = ST_NONFIN; }\n"
    "        if (P.has_v != 0u) { const float vf = ldexp(v[i], se); v_out[(ulong)b * N + i] = vf; if (!isfinite(vf)) ob = ST_NONFIN; }\n"
    "    }\n"
    "    if (ob != 0u) atomic_fetch_or_explicit(&st_buf[0], ST_NONFIN, memory_order_relaxed);\n"
    "    threadgroup float r_hi[TG], r_lo[TG];\n"
    "    r_hi[tid] = s_hi; r_lo[tid] = s_lo;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float ghi = 0.0f, glo = 0.0f;\n"
    "        for (uint q = 0u; q < TG; q++) { two_sum(ghi, glo, r_hi[q]); glo += r_lo[q]; }\n"
    "        const float tf = ldexp(ghi + glo, se);\n"
    "        total_out[b] = tf;\n"
    "        if (!isfinite(tf)) atomic_fetch_or_explicit(&st_buf[0], ST_NONFIN, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Tier 3: General device-memory LAP fallback for 513 <= N <= 2048.\n"
    "kernel void lap_global(device const float *cost [[buffer(0)]],\n"
    "                       device uint *assign_out [[buffer(1)]],\n"
    "                       device float *u_out [[buffer(2)]],\n"
    "                       device float *v_out [[buffer(3)]],\n"
    "                       device float *total_out [[buffer(4)]],\n"
    "                       device atomic_uint *st_buf [[buffer(5)]],\n"
    "                       device float *work_f [[buffer(6)]],\n"
    "                       device int *work_i [[buffer(7)]],\n"
    "                       constant LapP &P [[buffer(8)]],\n"
    "                       uint b [[threadgroup_position_in_grid]],\n"
    "                       uint tid [[thread_index_in_threadgroup]],\n"
    "                       uint sg [[simdgroup_index_in_threadgroup]],\n"
    "                       uint sid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    const uint N = P.n;\n"
    "    device const float *C = cost + (ulong)b * (ulong)N * (ulong)N;\n"
    "    device float *u = work_f + (ulong)b * (ulong)N * 3ul;\n"
    "    device float *v = u + N;\n"
    "    device float *mv = v + N;\n"
    "    device int *r2c = work_i + (ulong)b * (ulong)N * 5ul;\n"
    "    device int *c2r = r2c + N;\n"
    "    device int *pred = c2r + N;\n"
    "    device int *sr = pred + N;\n"
    "    device int *sc = sr + N;\n"
    "    threadgroup float sg_val[8], r_hi[TG], r_lo[TG];\n"
    "    threadgroup uint sg_idx[8];\n"
    "    threadgroup uchar taken[LAP_TG_MAX_N];\n"
    "    threadgroup uint sh_greedy_miss;\n"
    "    threadgroup float sh_minv;\n"
    "    threadgroup int sh_sink, sh_cur, sh_se;\n"
    "    threadgroup uint sh_bad;\n"
    "\n"
    "    float mx = 0.0f; uint bad = 0u;\n"
    "    const ulong nn = (ulong)N * (ulong)N;\n"
    "    for (ulong k = tid; k < nn; k += TG) {\n"
    "        const float val = C[k];\n"
    "        if (!isfinite(val)) bad = ST_NONFIN; else mx = fmax(mx, fabs(val));\n"
    "    }\n"
    "    mx = simd_max(mx); bad = simd_or(bad);\n"
    "    if (sid == 0u) { sg_val[sg] = mx; sg_idx[sg] = bad; }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float gmx = 0.0f; uint gbad = 0u;\n"
    "        for (uint q = 0u; q < 8u; q++) { gmx = fmax(gmx, sg_val[q]); gbad |= sg_idx[q]; }\n"
    "        sh_bad = gbad; int se = 0; if (gmx > 0.0f) (void)frexp(gmx, se);\n"
    "        sh_se = se; sg_val[0] = gmx;\n"
    "        if (gbad != 0u) atomic_fetch_or_explicit(&st_buf[0], ST_NONFIN, memory_order_relaxed);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (sh_bad != 0u) return;\n"
    "    if (sg_val[0] == 0.0f) {\n"
    "        for (uint i = tid; i < N; i += TG) {\n"
    "            assign_out[(ulong)b * N + i] = i;\n"
    "            if (P.has_u != 0u) u_out[(ulong)b * N + i] = 0.0f;\n"
    "            if (P.has_v != 0u) v_out[(ulong)b * N + i] = 0.0f;\n"
    "        }\n"
    "        if (tid == 0u) total_out[b] = 0.0f;\n"
    "        return;\n"
    "    }\n"
    "    const int se = sh_se;\n"
    "    for (uint j = tid; j < N; j += TG) { v[j] = INFINITY; r2c[j] = -1; c2r[j] = -1; taken[j] = 0u; }\n"
    "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "    for (uint i = 0u; i < N; i++) {\n"
    "        device const float *row = C + (ulong)i * N;\n"
    "        float rm = INFINITY;\n"
    "        for (uint j = tid; j < N; j += TG) rm = fmin(rm, ldexp(row[j], -se));\n"
    "        rm = simd_min(rm);\n"
    "        if (sid == 0u) sg_val[sg] = rm;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) { float m = INFINITY; for (uint q = 0u; q < 8u; q++) m = fmin(m, sg_val[q]); u[i] = m; }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        const float ui = u[i];\n"
    "        for (uint j = tid; j < N; j += TG) v[j] = fmin(v[j], ldexp(row[j], -se) - ui);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    // Greedy initial matching on tight zero-reduced-cost edges, which is\n"
    "    // what turns a tie-heavy cost matrix from one augmenting path per row\n"
    "    // into none. The sweep costs one pass over the row per row matched, so\n"
    "    // it is abandoned once N/64 rows have failed: a cost matrix with wide\n"
    "    // ties misses a handful of rows late and keeps the whole win, while a\n"
    "    // continuous one misses a third of the rows early and stops within a\n"
    "    // few hundred. What it matched before stopping stays matched.\n"
    "    const uint miss_lim = N / 64u;\n"
    "    if (tid == 0u) sh_greedy_miss = 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    for (uint i = 0u; i < N; i++) {\n"
    "        if (sh_greedy_miss >= miss_lim) break;\n"
    "        device const float *row = C + (ulong)i * N;\n"
    "        const float ui = u[i];\n"
    "        uint best_j = 0xFFFFFFFFu;\n"
    "        for (uint j = tid; j < N; j += TG) {\n"
    "            if (taken[j] == 0u && (ldexp(row[j], -se) - ui - v[j]) <= 0.0f) best_j = min(best_j, j);\n"
    "        }\n"
    "        best_j = simd_min(best_j);\n"
    "        if (sid == 0u) sg_idx[sg] = best_j;\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            uint g = 0xFFFFFFFFu;\n"
    "            for (uint q = 0u; q < 8u; q++) g = min(g, sg_idx[q]);\n"
    "            if (g != 0xFFFFFFFFu) { r2c[i] = int(g); c2r[g] = int(i); taken[g] = 1u; } else sh_greedy_miss++;\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_device);\n"
    "    for (uint r0 = 0u; r0 < N; r0++) {\n"
    "        if (r2c[r0] != -1) continue;\n"
    "        for (uint j = tid; j < N; j += TG) { mv[j] = INFINITY; sc[j] = 0; sr[j] = 0; pred[j] = -1; }\n"
    "        if (tid == 0u) { sh_minv = 0.0f; sh_sink = -1; sh_cur = int(r0); }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        for (;;) {\n"
    "            const int cur_i = sh_cur;\n"
    "            const float cur_mv = sh_minv;\n"
    "            if (tid == 0u) sr[cur_i] = 1;\n"
    "            const float ui = u[cur_i];\n"
    "            device const float *row = C + (ulong)cur_i * N;\n"
    "            float lb = INFINITY; uint lj = 0xFFFFFFFFu;\n"
    "            for (uint j = tid; j < N; j += TG) {\n"
    "                if (sc[j] != 0) continue;\n"
    "                float rc = ldexp(row[j], -se) - ui - v[j];\n"
    "                if (rc < 0.0f) rc = 0.0f;\n"
    "                const float d = cur_mv + rc;\n"
    "                if (d < mv[j]) { mv[j] = d; pred[j] = cur_i; }\n"
    "                if (mv[j] < lb || (mv[j] == lb && j < lj)) { lb = mv[j]; lj = j; }\n"
    "            }\n"
    "            const float sm = simd_min(lb);\n"
    "            const uint smask = ballot_u32(lj != 0xFFFFFFFFu && lb == sm);\n"
    "            const uint wln = smask != 0u ? ctz(smask) : 0u;\n"
    "            const uint sj = smask != 0u ? simd_broadcast(lj, ushort(wln)) : 0xFFFFFFFFu;\n"
    "            if (sid == 0u) { sg_val[sg] = sm; sg_idx[sg] = sj; }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (tid == 0u) {\n"
    "                float gm = INFINITY; uint gj = 0xFFFFFFFFu;\n"
    "                for (uint q = 0u; q < 8u; q++) if (sg_idx[q] != 0xFFFFFFFFu && (sg_val[q] < gm || (sg_val[q] == gm && sg_idx[q] < gj))) { gm = sg_val[q]; gj = sg_idx[q]; }\n"
    "                sh_minv = gm; sc[gj] = 1;\n"
    "                if (c2r[gj] == -1) sh_sink = int(gj); else sh_cur = c2r[gj];\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            const int done_sink = sh_sink;\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            if (done_sink != -1) break;\n"
    "        }\n"
    "        const float minVal = sh_minv;\n"
    "        if (tid == 0u) u[r0] += minVal;\n"
    "        for (uint r = tid; r < N; r += TG) if (sr[r] != 0 && r != r0) u[r] += (minVal - mv[r2c[r]]);\n"
    "        for (uint j = tid; j < N; j += TG) if (sc[j] != 0) v[j] -= (minVal - mv[j]);\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "        if (tid == 0u) {\n"
    "            int j = sh_sink;\n"
    "            for (;;) { const int p = pred[j]; c2r[j] = p; const int pj = r2c[p]; r2c[p] = j; if (uint(p) == r0) break; j = pj; }\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device);\n"
    "    }\n"
    "    float s_hi = 0.0f, s_lo = 0.0f; uint ob = 0u;\n"
    "    for (uint i = tid; i < N; i += TG) {\n"
    "        const uint c = uint(r2c[i]);\n"
    "        assign_out[(ulong)b * N + i] = c;\n"
    "        two_sum(s_hi, s_lo, ldexp(C[(ulong)i * N + c], -se));\n"
    "        if (P.has_u != 0u) { const float uf = ldexp(u[i], se); u_out[(ulong)b * N + i] = uf; if (!isfinite(uf)) ob = ST_NONFIN; }\n"
    "        if (P.has_v != 0u) { const float vf = ldexp(v[i], se); v_out[(ulong)b * N + i] = vf; if (!isfinite(vf)) ob = ST_NONFIN; }\n"
    "    }\n"
    "    if (ob != 0u) atomic_fetch_or_explicit(&st_buf[0], ST_NONFIN, memory_order_relaxed);\n"
    "    r_hi[tid] = s_hi; r_lo[tid] = s_lo;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float ghi = 0.0f, glo = 0.0f;\n"
    "        for (uint q = 0u; q < TG; q++) { two_sum(ghi, glo, r_hi[q]); glo += r_lo[q]; }\n"
    "        const float tf = ldexp(ghi + glo, se);\n"
    "        total_out[b] = tf;\n"
    "        if (!isfinite(tf)) atomic_fetch_or_explicit(&st_buf[0], ST_NONFIN, memory_order_relaxed);\n"
    "    }\n"
    "}\n";
}

static NSString *comb_msl_sat_mf(void)
{
    return @
    "\n"
    "// -------------------------------------------------------------------\n"
    "// 5. Batched Multi-Restart Parallel ProbSAT / WalkSAT\n"
    "// -------------------------------------------------------------------\n"
    "static inline uint sat_lit_idx(int lit)\n"
    "{\n"
    "    const uint v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "    return (v << 1) | (lit > 0 ? 1u : 0u);\n"
    "}\n"
    "\n"
    "kernel void sat_prep_clauses(device const uint *c_ptr [[buffer(0)]],\n"
    "                             device const int *c_lits [[buffer(1)]],\n"
    "                             device int *clean_lits [[buffer(2)]],\n"
    "                             device uint *clean_len [[buffer(3)]],\n"
    "                             device atomic_uint *occ_cnt [[buffer(4)]],\n"
    "                             device float *w_tab [[buffer(5)]],\n"
    "                             device atomic_uint *st_buf [[buffer(6)]],\n"
    "                             constant SatP &P [[buffer(7)]],\n"
    "                             uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid == 0u) {\n"
    "        if (c_ptr[0] != 0u || c_ptr[P.n_clauses] != P.nnz) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], ST_RANGE, memory_order_relaxed);\n"
    "        }\n"
    "        const float cb = P.param_cb > 0.0f ? P.param_cb\n"
    "                       : (P.mode == 0u ? 2.3f : (P.mode == 1u ? 2.06f : 0.5f));\n"
    "        const float eps = P.param_eps > 0.0f ? P.param_eps : 1.0f;\n"
    "        for (uint b = 0u; b < 64u; b++) {\n"
    "            if (P.mode == 0u) w_tab[b] = pow(eps + float(b), -cb);\n"
    "            else if (P.mode == 1u) w_tab[b] = pow(cb, -float(b));\n"
    "            else w_tab[b] = 1.0f;\n"
    "        }\n"
    "    }\n"
    "    if (gid >= P.n_clauses) return;\n"
    "    const uint p0 = c_ptr[gid], p1 = c_ptr[gid + 1u];\n"
    "    if (p1 <= p0 || p1 > P.nnz) {\n"
    "        atomic_fetch_or_explicit(&st_buf[0], ST_RANGE, memory_order_relaxed);\n"
    "        clean_len[gid] = 0u;\n"
    "        return;\n"
    "    }\n"
    "    uint out_n = 0u;\n"
    "    bool taut = false;\n"
    "    for (uint k = p0; k < p1; k++) {\n"
    "        const int lit = c_lits[k];\n"
    "        if (lit == 0 || lit == INT_MIN) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], ST_RANGE, memory_order_relaxed);\n"
    "            clean_len[gid] = 0u;\n"
    "            return;\n"
    "        }\n"
    "        const uint v = uint(lit > 0 ? lit : -lit);\n"
    "        if (v == 0u || v > P.n_vars) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], ST_RANGE, memory_order_relaxed);\n"
    "            clean_len[gid] = 0u;\n"
    "            return;\n"
    "        }\n"
    "        bool dup = false;\n"
    "        for (uint q = 0u; q < out_n; q++) {\n"
    "            const int prev = clean_lits[p0 + q];\n"
    "            if (prev == lit) { dup = true; break; }\n"
    "            if (prev == -lit) { taut = true; break; }\n"
    "        }\n"
    "        if (taut) break;\n"
    "        if (!dup) clean_lits[p0 + out_n++] = lit;\n"
    "    }\n"
    "    if (taut) {\n"
    "        clean_len[gid] = 0u;\n"
    "    } else {\n"
    "        clean_len[gid] = out_n;\n"
    "        for (uint q = 0u; q < out_n; q++) {\n"
    "            atomic_fetch_add_explicit(&occ_cnt[sat_lit_idx(clean_lits[p0 + q])], 1u, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void sat_occ_scan(device const uint *occ_cnt [[buffer(0)]],\n"
    "                         device uint *occ_ptr [[buffer(1)]],\n"
    "                         device uint *occ_cur [[buffer(2)]],\n"
    "                         constant SatP &P [[buffer(3)]],\n"
    "                         uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const uint nl = 2u * P.n_vars;\n"
    "    const uint chunk = (nl + TG - 1u) / TG;\n"
    "    const uint lo = tid * chunk;\n"
    "    const uint hi = min(lo + chunk, nl);\n"
    "    uint sum = 0u;\n"
    "    for (uint i = lo; i < hi; i++) sum += occ_cnt[i];\n"
    "    threadgroup uint t_sum[TG], t_off[TG];\n"
    "    t_sum[tid] = sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint run = 0u;\n"
    "        for (uint q = 0u; q < TG; q++) { t_off[q] = run; run += t_sum[q]; }\n"
    "        occ_ptr[nl] = run;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint cur = t_off[tid];\n"
    "    for (uint i = lo; i < hi; i++) {\n"
    "        occ_ptr[i] = cur;\n"
    "        occ_cur[i] = cur;\n"
    "        cur += occ_cnt[i];\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void sat_occ_scatter(device const uint *c_ptr [[buffer(0)]],\n"
    "                            device const int *clean_lits [[buffer(1)]],\n"
    "                            device const uint *clean_len [[buffer(2)]],\n"
    "                            device atomic_uint *occ_cur [[buffer(3)]],\n"
    "                            device uint *occ_clause [[buffer(4)]],\n"
    "                            device const uint *st_buf [[buffer(5)]],\n"
    "                            constant SatP &P [[buffer(6)]],\n"
    "                            uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (st_buf[0] != 0u || gid >= P.n_clauses) return;\n"
    "    const uint len = clean_len[gid];\n"
    "    if (len == 0u) return;\n"
    "    const uint p0 = c_ptr[gid];\n"
    "    for (uint q = 0u; q < len; q++) {\n"
    "        const uint li = sat_lit_idx(clean_lits[p0 + q]);\n"
    "        const uint pos = atomic_fetch_add_explicit(&occ_cur[li], 1u, memory_order_relaxed);\n"
    "        occ_clause[pos] = gid;\n"
    "    }\n"
    "}\n"
    "\n"
    "// 1 simdgroup (32 threads) per restart, dynamic TG-SRAM (M <= 12288, N <= 4096).\n"
    "kernel void sat_solve_tg(device const uint *c_ptr [[buffer(0)]],\n"
    "                         device const int *clean_lits [[buffer(1)]],\n"
    "                         device const uint *clean_len [[buffer(2)]],\n"
    "                         device const uint *occ_ptr [[buffer(3)]],\n"
    "                         device const uint *occ_clause [[buffer(4)]],\n"
    "                         device const float *w_tab [[buffer(5)]],\n"
    "                         device uchar *assign_out [[buffer(6)]],\n"
    "                         device uint *unsat_out [[buffer(7)]],\n"
    "                         device uint *flips_out [[buffer(8)]],\n"
    "                         device const uint *st_buf [[buffer(9)]],\n"
    "                         constant SatP &P [[buffer(10)]],\n"
    "                         threadgroup uchar *tg_raw [[threadgroup(0)]],\n"
    "                         uint r [[threadgroup_position_in_grid]],\n"
    "                         uint sid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (st_buf[0] != 0u) return;\n"
    "    const uint N = P.n_vars, M = P.n_clauses;\n"
    "    const uint v_words = (N + 31u) / 32u;\n"
    "    const uint u_words = (M + 31u) / 32u;\n"
    "    const uint n_blks = (u_words + 31u) / 32u;\n"
    "    const uint off_v = 0u;\n"
    "    const uint off_u = ((v_words * 4u) + 15u) & ~15u;\n"
    "    const uint off_b = off_u + (((u_words * 4u) + 15u) & ~15u);\n"
    "    const uint off_s = off_b + (((n_blks * 4u) + 15u) & ~15u);\n"
    "    threadgroup uint *val_bits = (threadgroup uint *)(tg_raw + off_v);\n"
    "    threadgroup atomic_uint *unsat_bits = (threadgroup atomic_uint *)(tg_raw + off_u);\n"
    "    threadgroup atomic_uint *blk_cnt = (threadgroup atomic_uint *)(tg_raw + off_b);\n"
    "    threadgroup ushort *sat_cnt = (threadgroup ushort *)(tg_raw + off_s);\n"
    "\n"
    "    const uint gr = P.r_base + r;\n"
    "    for (uint w = sid; w < v_words; w += 32u) {\n"
    "        uint bits = 0u;\n"
    "        const uint v0 = w * 32u;\n"
    "        for (uint b4 = 0u; b4 < 8u; b4++) {\n"
    "            const uint v = v0 + b4 * 4u;\n"
    "            if (v >= N) break;\n"
    "            const uint4 rw = philox4x32_10(v >> 2, gr, 0u, 0x53415449u, P.k0, P.k1);\n"
    "            if ((rw.x & 1u) != 0u) bits |= 1u << (b4 * 4u);\n"
    "            if (v + 1u < N && (rw.y & 1u) != 0u) bits |= 1u << (b4 * 4u + 1u);\n"
    "            if (v + 2u < N && (rw.z & 1u) != 0u) bits |= 1u << (b4 * 4u + 2u);\n"
    "            if (v + 3u < N && (rw.w & 1u) != 0u) bits |= 1u << (b4 * 4u + 3u);\n"
    "        }\n"
    "        val_bits[w] = bits;\n"
    "    }\n"
    "    for (uint w = sid; w < u_words; w += 32u) atomic_store_explicit(&unsat_bits[w], 0u, memory_order_relaxed);\n"
    "    for (uint b = sid; b < n_blks; b += 32u) atomic_store_explicit(&blk_cnt[b], 0u, memory_order_relaxed);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    uint local_unsat = 0u;\n"
    "    for (uint c = sid; c < M; c += 32u) {\n"
    "        const uint len = clean_len[c];\n"
    "        if (len == 0u) { sat_cnt[c] = ushort(1u); continue; }\n"
    "        const uint p0 = c_ptr[c];\n"
    "        uint cnt = 0u;\n"
    "        for (uint q = 0u; q < len; q++) {\n"
    "            const int lit = clean_lits[p0 + q];\n"
    "            const uint v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "            const uint bv = (val_bits[v >> 5] >> (v & 31u)) & 1u;\n"
    "            if ((lit > 0 && bv != 0u) || (lit < 0 && bv == 0u)) cnt++;\n"
    "        }\n"
    "        sat_cnt[c] = ushort(cnt);\n"
    "        if (cnt == 0u) {\n"
    "            atomic_fetch_or_explicit(&unsat_bits[c >> 5], 1u << (c & 31u), memory_order_relaxed);\n"
    "            atomic_fetch_add_explicit(&blk_cnt[c >> 10], 1u, memory_order_relaxed);\n"
    "            local_unsat++;\n"
    "        }\n"
    "    }\n"
    "    uint n_unsat = simd_sum(local_unsat);\n"
    "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "\n"
    "    const float cb = P.param_cb > 0.0f ? P.param_cb\n"
    "                   : (P.mode == 0u ? 2.3f : (P.mode == 1u ? 2.06f : 0.5f));\n"
    "    const float eps = P.param_eps > 0.0f ? P.param_eps : 1.0f;\n"
    "    uint flips = 0u;\n"
    "    while (n_unsat > 0u && flips < P.max_flips) {\n"
    "        const uint4 rw = philox4x32_10(flips, gr, 0x53415446u, 0u, P.k0, P.k1);\n"
    "        const uint target = mulhi(rw.x, n_unsat);\n"
    "        // O(1) SIMD uniform selection from unsat_bits.\n"
    "        const uint bc = (sid < n_blks) ? atomic_load_explicit(&blk_cnt[sid], memory_order_relaxed) : 0u;\n"
    "        const uint bpfx = simd_prefix_exclusive_sum(bc);\n"
    "        const uint bmask = ballot_u32(sid < n_blks && bpfx <= target && target < bpfx + bc);\n"
    "        const uint win_b = ctz(bmask);\n"
    "        const uint rem = target - simd_broadcast(bpfx, ushort(win_b));\n"
    "        const uint wi = win_b * 32u + sid;\n"
    "        const uint word = (wi < u_words) ? atomic_load_explicit(&unsat_bits[wi], memory_order_relaxed) : 0u;\n"
    "        const uint pc = popcount(word);\n"
    "        const uint wpfx = simd_prefix_exclusive_sum(pc);\n"
    "        const uint wmask = ballot_u32(wi < u_words && wpfx <= rem && rem < wpfx + pc);\n"
    "        const uint win_w = ctz(wmask);\n"
    "        const uint brank = rem - simd_broadcast(wpfx, ushort(win_w));\n"
    "        uint win_word = simd_broadcast(word, ushort(win_w));\n"
    "        uint bit = 0u;\n"
    "        if (sid == 0u) {\n"
    "            for (uint t = 0u; t < brank; t++) win_word &= (win_word - 1u);\n"
    "            bit = ctz(win_word);\n"
    "        }\n"
    "        bit = simd_broadcast(bit, 0u);\n"
    "        const uint cl = (win_b * 32u + win_w) * 32u + bit;\n"
    "        const uint p0 = c_ptr[cl];\n"
    "        const uint klen = clean_len[cl];\n"
    "\n"
    "        uint chosen_v = 0u;\n"
    "        if (klen == 1u) {\n"
    "            const int lit = clean_lits[p0];\n"
    "            chosen_v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "        } else if (klen == 3u && P.mode != 2u) {\n"
    "            // 3-SAT fast path: evaluate all 3 literals' break counts simultaneously.\n"
    "            const uint grp = sid / 10u;\n"
    "            const uint loc = sid - grp * 10u;\n"
    "            uint b_cnt = 0u;\n"
    "            if (grp < 3u) {\n"
    "                const int lit = clean_lits[p0 + grp];\n"
    "                const uint v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "                const uint bv = (val_bits[v >> 5] >> (v & 31u)) & 1u;\n"
    "                const uint tli = (v << 1) | bv;\n"
    "                const uint o0 = occ_ptr[tli], o1 = occ_ptr[tli + 1u];\n"
    "                for (uint t = o0 + loc; t < o1; t += 10u) {\n"
    "                    if (sat_cnt[occ_clause[t]] == ushort(1u)) b_cnt++;\n"
    "                }\n"
    "            }\n"
    "            // Reduce within each 10-slot group using simd_shuffle.\n"
    "            const uint b0 = (sid < 10u) ? b_cnt : 0u;\n"
    "            const uint b1 = (sid >= 10u && sid < 20u) ? b_cnt : 0u;\n"
    "            const uint b2 = (sid >= 20u && sid < 30u) ? b_cnt : 0u;\n"
    "            const uint brk0 = simd_sum(b0);\n"
    "            const uint brk1 = simd_sum(b1);\n"
    "            const uint brk2 = simd_sum(b2);\n"
    "            if (sid == 0u) {\n"
    "                const float w0 = brk0 < 64u ? w_tab[brk0] : (P.mode == 0u ? pow(eps + float(brk0), -cb) : pow(cb, -float(brk0)));\n"
    "                const float w1 = brk1 < 64u ? w_tab[brk1] : (P.mode == 0u ? pow(eps + float(brk1), -cb) : pow(cb, -float(brk1)));\n"
    "                const float w2 = brk2 < 64u ? w_tab[brk2] : (P.mode == 0u ? pow(eps + float(brk2), -cb) : pow(cb, -float(brk2)));\n"
    "                const float tgt = u32_to_u01(rw.y) * (w0 + w1 + w2);\n"
    "                const uint pick = (tgt <= w0) ? 0u : ((tgt <= w0 + w1) ? 1u : 2u);\n"
    "                const int lit = clean_lits[p0 + pick];\n"
    "                chosen_v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "            }\n"
    "            chosen_v = simd_broadcast(chosen_v, 0u);\n"
    "        } else if (P.mode == 2u) {\n"
    "            uint min_brk = 0xFFFFFFFFu, min_v = 0u, zcnt = 0u, zv = 0u;\n"
    "            for (uint q = 0u; q < klen; q++) {\n"
    "                const int lit = clean_lits[p0 + q];\n"
    "                const uint v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "                const uint bv = (val_bits[v >> 5] >> (v & 31u)) & 1u;\n"
    "                const uint tli = (v << 1) | bv;\n"
    "                const uint o0 = occ_ptr[tli], o1 = occ_ptr[tli + 1u];\n"
    "                uint lb = 0u;\n"
    "                for (uint t = o0 + sid; t < o1; t += 32u) if (sat_cnt[occ_clause[t]] == ushort(1u)) lb++;\n"
    "                const uint brk = simd_sum(lb);\n"
    "                if (sid == 0u) {\n"
    "                    if (brk == 0u) {\n"
    "                        zcnt++;\n"
    "                        if (zcnt == 1u || mulhi(rw.y, zcnt) == 0u) zv = v;\n"
    "                    }\n"
    "                    if (brk < min_brk) { min_brk = brk; min_v = v; }\n"
    "                }\n"
    "            }\n"
    "            if (sid == 0u) {\n"
    "                if (zcnt > 0u) chosen_v = zv;\n"
    "                else if (u32_to_u01(rw.z) < cb) {\n"
    "                    const int lit = clean_lits[p0 + mulhi(rw.w, klen)];\n"
    "                    chosen_v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "                } else chosen_v = min_v;\n"
    "            }\n"
    "            chosen_v = simd_broadcast(chosen_v, 0u);\n"
    "        } else {\n"
    "            float sum_w = 0.0f;\n"
    "            float ws[16];\n"
    "            for (uint q = 0u; q < klen; q++) {\n"
    "                const int lit = clean_lits[p0 + q];\n"
    "                const uint v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "                const uint bv = (val_bits[v >> 5] >> (v & 31u)) & 1u;\n"
    "                const uint tli = (v << 1) | bv;\n"
    "                const uint o0 = occ_ptr[tli], o1 = occ_ptr[tli + 1u];\n"
    "                uint lb = 0u;\n"
    "                for (uint t = o0 + sid; t < o1; t += 32u) if (sat_cnt[occ_clause[t]] == ushort(1u)) lb++;\n"
    "                const uint brk = simd_sum(lb);\n"
    "                float w = brk < 64u ? w_tab[brk] : (P.mode == 0u ? pow(eps + float(brk), -cb) : pow(cb, -float(brk)));\n"
    "                if (!isfinite(w)) w = 1.0f;\n"
    "                if (q < 16u) ws[q] = w;\n"
    "                sum_w += w;\n"
    "            }\n"
    "            const float tgt = u32_to_u01(rw.y) * sum_w;\n"
    "            if (klen <= 16u) {\n"
    "                if (sid == 0u) {\n"
    "                    float acc = 0.0f;\n"
    "                    uint pick = klen - 1u;\n"
    "                    for (uint q = 0u; q < klen; q++) {\n"
    "                        acc += ws[q];\n"
    "                        if (acc >= tgt) { pick = q; break; }\n"
    "                    }\n"
    "                    const int lit = clean_lits[p0 + pick];\n"
    "                    chosen_v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "                }\n"
    "            } else {\n"
    "                float acc = 0.0f;\n"
    "                uint pick = klen - 1u;\n"
    "                for (uint q = 0u; q < klen; q++) {\n"
    "                    float w = 0.0f;\n"
    "                    if (q < 16u) {\n"
    "                        w = ws[q];\n"
    "                    } else {\n"
    "                        const int lit = clean_lits[p0 + q];\n"
    "                        const uint v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "                        const uint bv = (val_bits[v >> 5] >> (v & 31u)) & 1u;\n"
    "                        const uint tli = (v << 1) | bv;\n"
    "                        const uint o0 = occ_ptr[tli], o1 = occ_ptr[tli + 1u];\n"
    "                        uint lb = 0u;\n"
    "                        for (uint t = o0 + sid; t < o1; t += 32u) if (sat_cnt[occ_clause[t]] == ushort(1u)) lb++;\n"
    "                        const uint brk = simd_sum(lb);\n"
    "                        w = brk < 64u ? w_tab[brk] : (P.mode == 0u ? pow(eps + float(brk), -cb) : pow(cb, -float(brk)));\n"
    "                        if (!isfinite(w)) w = 1.0f;\n"
    "                    }\n"
    "                    acc += w;\n"
    "                    if (acc >= tgt) { pick = q; break; }\n"
    "                }\n"
    "                if (sid == 0u) {\n"
    "                    const int lit = clean_lits[p0 + pick];\n"
    "                    chosen_v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "                }\n"
    "            }\n"
    "            chosen_v = simd_broadcast(chosen_v, 0u);\n"
    "        }\n"
    "\n"
    "        // Flip chosen_v in parallel across all 32 slots.\n"
    "        const uint old_b = (val_bits[chosen_v >> 5] >> (chosen_v & 31u)) & 1u;\n"
    "        const uint new_b = old_b ^ 1u;\n"
    "        if (sid == 0u) val_bits[chosen_v >> 5] ^= (1u << (chosen_v & 31u));\n"
    "        const uint nt_li = (chosen_v << 1) | new_b;\n"
    "        const uint nf_li = (chosen_v << 1) | old_b;\n"
    "        uint d_dec = 0u, d_inc = 0u;\n"
    "        const uint t0 = occ_ptr[nt_li], t1 = occ_ptr[nt_li + 1u];\n"
    "        for (uint t = t0 + sid; t < t1; t += 32u) {\n"
    "            const uint c = occ_clause[t];\n"
    "            const ushort prev = sat_cnt[c];\n"
    "            sat_cnt[c] = prev + ushort(1u);\n"
    "            if (prev == ushort(0u)) {\n"
    "                atomic_fetch_and_explicit(&unsat_bits[c >> 5], ~(1u << (c & 31u)), memory_order_relaxed);\n"
    "                atomic_fetch_sub_explicit(&blk_cnt[c >> 10], 1u, memory_order_relaxed);\n"
    "                d_dec++;\n"
    "            }\n"
    "        }\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        const uint f0 = occ_ptr[nf_li], f1 = occ_ptr[nf_li + 1u];\n"
    "        for (uint t = f0 + sid; t < f1; t += 32u) {\n"
    "            const uint c = occ_clause[t];\n"
    "            const ushort nv = sat_cnt[c] - ushort(1u);\n"
    "            sat_cnt[c] = nv;\n"
    "            if (nv == ushort(0u)) {\n"
    "                atomic_fetch_or_explicit(&unsat_bits[c >> 5], 1u << (c & 31u), memory_order_relaxed);\n"
    "                atomic_fetch_add_explicit(&blk_cnt[c >> 10], 1u, memory_order_relaxed);\n"
    "                d_inc++;\n"
    "            }\n"
    "        }\n"
    "        n_unsat = n_unsat - simd_sum(d_dec) + simd_sum(d_inc);\n"
    "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        flips++;\n"
    "    }\n"
    "\n"
    "    device uchar *aout = assign_out + (ulong)r * N;\n"
    "    for (uint v = sid; v < N; v += 32u) {\n"
    "        aout[v] = uchar((val_bits[v >> 5] >> (v & 31u)) & 1u);\n"
    "    }\n"
    "    if (sid == 0u) {\n"
    "        unsat_out[r] = n_unsat;\n"
    "        if (P.has_flips != 0u) flips_out[r] = flips;\n"
    "    }\n"
    "}\n"
    "\n"
    "// General device-memory SAT solver fallback for N > 4096 or M > 12288.\n"
    "kernel void sat_solve_global(device const uint *c_ptr [[buffer(0)]],\n"
    "                             device const int *clean_lits [[buffer(1)]],\n"
    "                             device const uint *clean_len [[buffer(2)]],\n"
    "                             device const uint *occ_ptr [[buffer(3)]],\n"
    "                             device const uint *occ_clause [[buffer(4)]],\n"
    "                             device const float *w_tab [[buffer(5)]],\n"
    "                             device uchar *assign_out [[buffer(6)]],\n"
    "                             device uint *unsat_out [[buffer(7)]],\n"
    "                             device uint *flips_out [[buffer(8)]],\n"
    "                             device const uint *st_buf [[buffer(9)]],\n"
    "                             device uint *work_u32 [[buffer(10)]],\n"
    "                             constant SatP &P [[buffer(11)]],\n"
    "                             uint r [[threadgroup_position_in_grid]],\n"
    "                             uint sid [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (st_buf[0] != 0u) return;\n"
    "    const uint N = P.n_vars, M = P.n_clauses;\n"
    "    const ulong stride = (ulong)M * 3ul;\n"
    "    device uint *sat_cnt = work_u32 + (ulong)r * stride;\n"
    "    device uint *ulist = sat_cnt + M;\n"
    "    device uint *upos = ulist + M;\n"
    "    device uchar *val = assign_out + (ulong)r * N;\n"
    "    const uint gr = P.r_base + r;\n"
    "\n"
    "    for (uint v = sid; v < N; v += 32u) {\n"
    "        const uint4 rw = philox4x32_10(v >> 2, gr, 0u, 0x53415449u, P.k0, P.k1);\n"
    "        const uint w = (v & 3u) == 0u ? rw.x : ((v & 3u) == 1u ? rw.y : ((v & 3u) == 2u ? rw.z : rw.w));\n"
    "        val[v] = uchar(w & 1u);\n"
    "    }\n"
    "    simdgroup_barrier(mem_flags::mem_device);\n"
    "    uint n_unsat = 0u;\n"
    "    if (sid == 0u) {\n"
    "        for (uint c = 0u; c < M; c++) {\n"
    "            const uint len = clean_len[c];\n"
    "            if (len == 0u) { sat_cnt[c] = 1u; upos[c] = 0xFFFFFFFFu; continue; }\n"
    "            const uint p0 = c_ptr[c];\n"
    "            uint cnt = 0u;\n"
    "            for (uint q = 0u; q < len; q++) {\n"
    "                const int lit = clean_lits[p0 + q];\n"
    "                const uint v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "                if ((lit > 0 && val[v] != 0u) || (lit < 0 && val[v] == 0u)) cnt++;\n"
    "            }\n"
    "            sat_cnt[c] = cnt;\n"
    "            if (cnt == 0u) { upos[c] = n_unsat; ulist[n_unsat++] = c; }\n"
    "            else upos[c] = 0xFFFFFFFFu;\n"
    "        }\n"
    "    }\n"
    "    n_unsat = simd_broadcast(n_unsat, 0u);\n"
    "    const float cb = P.param_cb > 0.0f ? P.param_cb\n"
    "                   : (P.mode == 0u ? 2.3f : (P.mode == 1u ? 2.06f : 0.5f));\n"
    "    const float eps = P.param_eps > 0.0f ? P.param_eps : 1.0f;\n"
    "    uint flips = 0u;\n"
    "    while (n_unsat > 0u && flips < P.max_flips) {\n"
    "        const uint4 rw = philox4x32_10(flips, gr, 0x53415446u, 0u, P.k0, P.k1);\n"
    "        const uint cl = ulist[mulhi(rw.x, n_unsat)];\n"
    "        const uint p0 = c_ptr[cl], klen = clean_len[cl];\n"
    "        uint chosen_v = 0u;\n"
    "        if (klen == 1u) {\n"
    "            const int lit = clean_lits[p0];\n"
    "            chosen_v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "        } else {\n"
    "            float sum_w = 0.0f;\n"
    "            uint min_brk = 0xFFFFFFFFu, min_v = 0u, zcnt = 0u, zv = 0u;\n"
    "            float ws[16];\n"
    "            for (uint q = 0u; q < klen; q++) {\n"
    "                const int lit = clean_lits[p0 + q];\n"
    "                const uint v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "                const uint tli = (v << 1) | uint(val[v]);\n"
    "                const uint o0 = occ_ptr[tli], o1 = occ_ptr[tli + 1u];\n"
    "                uint lb = 0u;\n"
    "                for (uint t = o0 + sid; t < o1; t += 32u) if (sat_cnt[occ_clause[t]] == 1u) lb++;\n"
    "                const uint brk = simd_sum(lb);\n"
    "                if (P.mode == 2u) {\n"
    "                    if (sid == 0u) {\n"
    "                        if (brk == 0u) { zcnt++; if (zcnt == 1u || mulhi(rw.y, zcnt) == 0u) zv = v; }\n"
    "                        if (brk < min_brk) { min_brk = brk; min_v = v; }\n"
    "                    }\n"
    "                } else {\n"
    "                    float w = brk < 64u ? w_tab[brk] : (P.mode == 0u ? pow(eps + float(brk), -cb) : pow(cb, -float(brk)));\n"
    "                    if (!isfinite(w)) w = 1.0f;\n"
    "                    if (q < 16u) ws[q] = w;\n"
    "                    sum_w += w;\n"
    "                }\n"
    "            }\n"
    "            if (P.mode == 2u) {\n"
    "                if (sid == 0u) {\n"
    "                    if (zcnt > 0u) chosen_v = zv;\n"
    "                    else if (u32_to_u01(rw.z) < cb) {\n"
    "                        const int lit = clean_lits[p0 + mulhi(rw.w, klen)];\n"
    "                        chosen_v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "                    } else chosen_v = min_v;\n"
    "                }\n"
    "            } else {\n"
    "                const float tgt = u32_to_u01(rw.y) * sum_w;\n"
    "                float acc = 0.0f; uint pick = klen - 1u;\n"
    "                if (klen <= 16u) {\n"
    "                    for (uint q = 0u; q < klen; q++) { acc += ws[q]; if (acc >= tgt) { pick = q; break; } }\n"
    "                } else {\n"
    "                    for (uint q = 0u; q < klen; q++) {\n"
    "                        float w = 0.0f;\n"
    "                        if (q < 16u) {\n"
    "                            w = ws[q];\n"
    "                        } else {\n"
    "                            const int lit = clean_lits[p0 + q];\n"
    "                            const uint v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "                            const uint tli = (v << 1) | uint(val[v]);\n"
    "                            const uint o0 = occ_ptr[tli], o1 = occ_ptr[tli + 1u];\n"
    "                            uint lb = 0u;\n"
    "                            for (uint t = o0 + sid; t < o1; t += 32u) if (sat_cnt[occ_clause[t]] == 1u) lb++;\n"
    "                            const uint brk = simd_sum(lb);\n"
    "                            w = brk < 64u ? w_tab[brk] : (P.mode == 0u ? pow(eps + float(brk), -cb) : pow(cb, -float(brk)));\n"
    "                            if (!isfinite(w)) w = 1.0f;\n"
    "                        }\n"
    "                        acc += w;\n"
    "                        if (acc >= tgt) { pick = q; break; }\n"
    "                    }\n"
    "                }\n"
    "                if (sid == 0u) {\n"
    "                    const int lit = clean_lits[p0 + pick];\n"
    "                    chosen_v = uint(lit > 0 ? (lit - 1) : (-lit - 1));\n"
    "                }\n"
    "            }\n"
    "            chosen_v = simd_broadcast(chosen_v, 0u);\n"
    "        }\n"
    "        if (sid == 0u) {\n"
    "            const uint ob = uint(val[chosen_v]);\n"
    "            const uint nb = ob ^ 1u;\n"
    "            val[chosen_v] = uchar(nb);\n"
    "            const uint nt_li = (chosen_v << 1) | nb;\n"
    "            const uint nf_li = (chosen_v << 1) | ob;\n"
    "            for (uint t = occ_ptr[nt_li]; t < occ_ptr[nt_li + 1u]; t++) {\n"
    "                const uint c = occ_clause[t];\n"
    "                if (sat_cnt[c]++ == 0u) {\n"
    "                    const uint pos = upos[c];\n"
    "                    const uint lc = ulist[--n_unsat];\n"
    "                    ulist[pos] = lc; upos[lc] = pos; upos[c] = 0xFFFFFFFFu;\n"
    "                }\n"
    "            }\n"
    "            for (uint t = occ_ptr[nf_li]; t < occ_ptr[nf_li + 1u]; t++) {\n"
    "                const uint c = occ_clause[t];\n"
    "                if (--sat_cnt[c] == 0u) { upos[c] = n_unsat; ulist[n_unsat++] = c; }\n"
    "            }\n"
    "        }\n"
    "        n_unsat = simd_broadcast(n_unsat, 0u);\n"
    "        flips++;\n"
    "    }\n"
    "    if (sid == 0u) {\n"
    "        unsat_out[r] = n_unsat;\n"
    "        if (P.has_flips != 0u) flips_out[r] = flips;\n"
    "    }\n"
    "}\n"
    "\n"
    "// -------------------------------------------------------------------\n"
    "// 6. Parallel Push-Relabel Maximum Flow / Minimum s-t Cut\n"
    "//    Wait-free 64-bit fixed-point capacities + active/touched compaction\n"
    "// -------------------------------------------------------------------\n"
    "static inline void atomic_add_u64(device atomic_uint *lo, device atomic_uint *hi, ulong val)\n"
    "{\n"
    "    const uint vlo = uint(val);\n"
    "    uint vhi = uint(val >> 32);\n"
    "    const uint old = atomic_fetch_add_explicit(lo, vlo, memory_order_relaxed);\n"
    "    if (old + vlo < old) vhi += 1u;\n"
    "    if (vhi != 0u) atomic_fetch_add_explicit(hi, vhi, memory_order_relaxed);\n"
    "}\n"
    "\n"
    "static inline ulong f32_to_q64(float c, int se, uint q)\n"
    "{\n"
    "    if (c <= 0.0f) return 0ul;\n"
    "    const float cs = ldexp(c, -se);\n"
    "    const uint lo_bits = (q > 24u) ? (q - 24u) : 0u;\n"
    "    const float scaled_hi = cs * float(1u << min(q, 24u));\n"
    "    const float fl = floor(scaled_hi);\n"
    "    ulong res = (ulong)uint(fl) << lo_bits;\n"
    "    if (lo_bits > 0u) {\n"
    "        const float rem = (scaled_hi - fl) * float(1u << lo_bits);\n"
    "        res += (ulong)uint(rint(rem));\n"
    "    }\n"
    "    return res;\n"
    "}\n"
    "\n"
    "static inline float q64_to_f32(ulong v, int se, uint q)\n"
    "{\n"
    "    if (v == 0ul) return 0.0f;\n"
    "    const uint hi = uint(v >> 32);\n"
    "    const uint lo = uint(v);\n"
    "    const float f = ldexp(float(hi), 32) + float(lo);\n"
    "    return ldexp(f, se - int(q));\n"
    "}\n"
    "\n"
    "static inline uint mf_find_row(device const uint *row_ptr, uint V, uint e)\n"
    "{\n"
    "    uint lo = 0u, hi = V;\n"
    "    while (lo < hi) {\n"
    "        const uint mid = (lo + hi) >> 1;\n"
    "        if (row_ptr[mid] <= e) lo = mid + 1u;\n"
    "        else hi = mid;\n"
    "    }\n"
    "    return (lo > 0u) ? (lo - 1u) : 0u;\n"
    "}\n"
    "\n"
    "static inline void sg_append_u32(bool emit, uint val, device uint *dst,\n"
    "                                 device atomic_uint *counter, uint sgl)\n"
    "{\n"
    "    const uint mask = ballot_u32(emit);\n"
    "    if (mask == 0u) return;\n"
    "    const uint first = ctz(mask);\n"
    "    uint base = 0u;\n"
    "    if (sgl == first) {\n"
    "        base = atomic_fetch_add_explicit(counter, popcount(mask), memory_order_relaxed);\n"
    "    }\n"
    "    base = simd_broadcast(base, first);\n"
    "    if (emit) {\n"
    "        const uint rank = popcount(mask & ((1u << sgl) - 1u));\n"
    "        dst[base + rank] = val;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void mf_zero_u32(device uint *buf [[buffer(0)]],\n"
    "                        constant uint &cnt [[buffer(1)]],\n"
    "                        uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid < cnt) buf[gid] = 0u;\n"
    "}\n"
    "\n"
    "kernel void mf_val_rp(device const uint *row_ptr [[buffer(0)]],\n"
    "                      device uint *deg [[buffer(1)]],\n"
    "                      device atomic_uint *st_buf [[buffer(2)]],\n"
    "                      constant MfP &P [[buffer(3)]],\n"
    "                      uint u [[thread_position_in_grid]])\n"
    "{\n"
    "    if (u == 0u) {\n"
    "        if (row_ptr[0] != 0u || row_ptr[P.V] != P.E) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], ST_RANGE, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "    if (u >= P.V) return;\n"
    "    const uint e0 = row_ptr[u], e1 = row_ptr[u + 1u];\n"
    "    if (e1 < e0 || e1 > P.E) {\n"
    "        atomic_fetch_or_explicit(&st_buf[0], ST_RANGE, memory_order_relaxed);\n"
    "        deg[u] = 0u;\n"
    "        return;\n"
    "    }\n"
    "    deg[u] = e1 - e0;\n"
    "}\n"
    "\n"
    "kernel void mf_val_edges(device const uint *row_ptr [[buffer(0)]],\n"
    "                         device const uint *col_idx [[buffer(1)]],\n"
    "                         device atomic_uint *deg [[buffer(2)]],\n"
    "                         device uint *edge_to_arc [[buffer(3)]],\n"
    "                         device atomic_uint *st_buf [[buffer(4)]],\n"
    "                         constant MfP &P [[buffer(5)]],\n"
    "                         uint e [[thread_position_in_grid]],\n"
    "                         uint sgl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    bool valid = (atomic_load_explicit(&st_buf[0], memory_order_relaxed) == 0u && e < P.E);\n"
    "    uint v = 0u;\n"
    "    if (valid) {\n"
    "        const uint u = mf_find_row(row_ptr, P.V, e);\n"
    "        v = col_idx[e];\n"
    "        if (v >= P.V) {\n"
    "            atomic_fetch_or_explicit(&st_buf[0], ST_RANGE, memory_order_relaxed);\n"
    "            valid = false;\n"
    "        } else if (u == v) {\n"
    "            edge_to_arc[e] = 0xFFFFFFFFu;\n"
    "            valid = false;\n"
    "        } else {\n"
    "            edge_to_arc[e] = u;\n"
    "        }\n"
    "    }\n"
    "    const bool is_sink = valid && (v == P.sink);\n"
    "    const uint smask = ballot_u32(is_sink);\n"
    "    if (smask != 0u && sgl == ctz(smask)) {\n"
    "        atomic_fetch_add_explicit(&deg[P.sink], popcount(smask), memory_order_relaxed);\n"
    "    }\n"
    "    if (valid && !is_sink) {\n"
    "        atomic_fetch_add_explicit(&deg[v], 1u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void mf_scan_cap(device const float *cap [[buffer(0)]],\n"
    "                        device atomic_uint *max_bits [[buffer(1)]],\n"
    "                        device atomic_uint *st_buf [[buffer(2)]],\n"
    "                        constant MfP &P [[buffer(3)]],\n"
    "                        uint2 tgid [[threadgroup_position_in_grid]],\n"
    "                        uint2 ntgs [[threadgroups_per_grid]],\n"
    "                        uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const uint b = tgid.x;\n"
    "    if (b >= P.batch) return;\n"
    "    const uint chunks = ntgs.y;\n"
    "    const uint per = (P.E + chunks - 1u) / chunks;\n"
    "    const uint e0 = tgid.y * per;\n"
    "    const uint e1 = min(e0 + per, P.E);\n"
    "    device const float *cb = cap + (ulong)b * P.E;\n"
    "    float mx = 0.0f;\n"
    "    uint bad = 0u;\n"
    "    for (uint e = e0 + tid; e < e1; e += TG) {\n"
    "        const float c = cb[e];\n"
    "        if (!isfinite(c)) bad |= ST_NONFIN;\n"
    "        else if (c < 0.0f) bad |= ST_RANGE;\n"
    "        else mx = fmax(mx, c);\n"
    "    }\n"
    "    threadgroup float t_mx[TG];\n"
    "    threadgroup uint t_bad[TG];\n"
    "    t_mx[tid] = mx; t_bad[tid] = bad;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        float gmx = 0.0f; uint gbad = 0u;\n"
    "        for (uint q = 0u; q < TG; q++) { gmx = fmax(gmx, t_mx[q]); gbad |= t_bad[q]; }\n"
    "        if (gmx > 0.0f) atomic_fetch_max_explicit(&max_bits[b], as_type<uint>(gmx), memory_order_relaxed);\n"
    "        if (gbad != 0u) atomic_fetch_or_explicit(&st_buf[0], gbad, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void mf_scan_cap_fin(device uint *se_and_max [[buffer(0)]],\n"
    "                            device uint *has_cap [[buffer(1)]],\n"
    "                            constant MfP &P [[buffer(2)]],\n"
    "                            uint b [[thread_position_in_grid]])\n"
    "{\n"
    "    if (b >= P.batch) return;\n"
    "    const float gmx = as_type<float>(se_and_max[b]);\n"
    "    int se = 0;\n"
    "    if (gmx > 0.0f) (void)frexp(gmx, se);\n"
    "    se_and_max[b] = as_type<uint>(se);\n"
    "    has_cap[b] = (gmx > 0.0f) ? 1u : 0u;\n"
    "}\n"
    "\n"
    "// 3-level exclusive scan of deg[0..V-1] -> head[0..V] (up to V <= 1M).\n"
    "kernel void mf_scan_blk(device const uint *deg [[buffer(0)]],\n"
    "                        device uint *head [[buffer(1)]],\n"
    "                        device uint *blk_sums [[buffer(2)]],\n"
    "                        constant MfP &P [[buffer(3)]],\n"
    "                        uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const uint base = tg * TG;\n"
    "    const uint idx = base + tid;\n"
    "    threadgroup uint s[TG];\n"
    "    s[tid] = (idx < P.V) ? deg[idx] : 0u;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint run = 0u;\n"
    "        for (uint q = 0u; q < TG; q++) { const uint v = s[q]; s[q] = run; run += v; }\n"
    "        blk_sums[tg] = run;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (idx < P.V) head[idx] = s[tid];\n"
    "}\n"
    "\n"
    "kernel void mf_scan_top(device uint *blk_sums [[buffer(0)]],\n"
    "                        device uint *head [[buffer(1)]],\n"
    "                        constant MfP &P [[buffer(2)]],\n"
    "                        uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    const uint nb = P.n_blocks;\n"
    "    const uint chunk = (nb + TG - 1u) / TG;\n"
    "    const uint lo = tid * chunk, hi = min(lo + chunk, nb);\n"
    "    uint sum = 0u;\n"
    "    for (uint i = lo; i < hi; i++) sum += blk_sums[i];\n"
    "    threadgroup uint t_s[TG], t_o[TG];\n"
    "    t_s[tid] = sum;\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    if (tid == 0u) {\n"
    "        uint run = 0u;\n"
    "        for (uint q = 0u; q < TG; q++) { t_o[q] = run; run += t_s[q]; }\n"
    "        head[P.V] = run;\n"
    "    }\n"
    "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "    uint cur = t_o[tid];\n"
    "    for (uint i = lo; i < hi; i++) { const uint v = blk_sums[i]; blk_sums[i] = cur; cur += v; }\n"
    "}\n"
    "\n"
    "kernel void mf_scan_add(device uint *head [[buffer(0)]],\n"
    "                        device uint *cur [[buffer(1)]],\n"
    "                        device const uint *blk_sums [[buffer(2)]],\n"
    "                        device const uint *row_ptr [[buffer(3)]],\n"
    "                        device const uint *st_buf [[buffer(4)]],\n"
    "                        constant MfP &P [[buffer(5)]],\n"
    "                        uint tg [[threadgroup_position_in_grid]],\n"
    "                        uint tid [[thread_index_in_threadgroup]])\n"
    "{\n"
    "    if (st_buf[0] != 0u) return;\n"
    "    const uint idx = tg * TG + tid;\n"
    "    if (idx < P.V) {\n"
    "        const uint v = head[idx] + blk_sums[tg];\n"
    "        head[idx] = v;\n"
    "        cur[idx] = v + (row_ptr[idx + 1u] - row_ptr[idx]);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void mf_build_arcs(device const uint *row_ptr [[buffer(0)]],\n"
    "                          device const uint *col_idx [[buffer(1)]],\n"
    "                          device const uint *head [[buffer(2)]],\n"
    "                          device atomic_uint *cur [[buffer(3)]],\n"
    "                          device uint *res_to [[buffer(4)]],\n"
    "                          device uint *res_rev [[buffer(5)]],\n"
    "                          device uchar *res_is_rev [[buffer(6)]],\n"
    "                          device uint *edge_to_arc [[buffer(7)]],\n"
    "                          device const uint *st_buf [[buffer(8)]],\n"
    "                          constant MfP &P [[buffer(9)]],\n"
    "                          uint e [[thread_position_in_grid]],\n"
    "                          uint sgl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    bool active = (st_buf[0] == 0u && e < P.E);\n"
    "    uint u = 0u, v = 0u, fa = 0u;\n"
    "    if (active) {\n"
    "        const uint raw_u = edge_to_arc[e];\n"
    "        if (raw_u == 0xFFFFFFFFu) {\n"
    "            const uint us = mf_find_row(row_ptr, P.V, e);\n"
    "            const uint sfa = head[us] + (e - row_ptr[us]);\n"
    "            res_to[sfa] = us;\n"
    "            res_rev[sfa] = sfa;\n"
    "            res_is_rev[sfa] = 1u;\n"
    "            edge_to_arc[e] = sfa | 0x80000000u;\n"
    "            active = false;\n"
    "        } else {\n"
    "            u = raw_u;\n"
    "            v = col_idx[e];\n"
    "            fa = head[u] + (e - row_ptr[u]);\n"
    "        }\n"
    "    }\n"
    "    const bool is_sink = active && (v == P.sink);\n"
    "    const uint smask = ballot_u32(is_sink);\n"
    "    uint sbase = 0u;\n"
    "    if (smask != 0u) {\n"
    "        const uint first = ctz(smask);\n"
    "        if (sgl == first) {\n"
    "            sbase = atomic_fetch_add_explicit(&cur[P.sink], popcount(smask), memory_order_relaxed);\n"
    "        }\n"
    "        sbase = simd_broadcast(sbase, first);\n"
    "    }\n"
    "    if (active) {\n"
    "        const uint ra = is_sink\n"
    "            ? (sbase + popcount(smask & ((1u << sgl) - 1u)))\n"
    "            : atomic_fetch_add_explicit(&cur[v], 1u, memory_order_relaxed);\n"
    "        res_to[fa] = v; res_to[ra] = u;\n"
    "        res_rev[fa] = ra; res_rev[ra] = fa;\n"
    "        res_is_rev[fa] = 0u; res_is_rev[ra] = 1u;\n"
    "        edge_to_arc[e] = fa;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Initialize per-graph residual capacities and saturate source s.\n"
    "kernel void mf_init_arcs(device const float *cap [[buffer(0)]],\n"
    "                         device const uint *edge_to_arc [[buffer(1)]],\n"
    "                         device const uint *res_rev [[buffer(2)]],\n"
    "                         device const int *se_arr [[buffer(3)]],\n"
    "                         device ulong *res_cap [[buffer(4)]],\n"
    "                         device const uint *head [[buffer(5)]],\n"
    "                         device const uint *st_buf [[buffer(6)]],\n"
    "                         constant MfP &P [[buffer(7)]],\n"
    "                         uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (st_buf[0] != 0u) return;\n"
    "    const ulong tot = (ulong)P.batch * (ulong)P.E;\n"
    "    if ((ulong)gid >= tot) return;\n"
    "    const uint b = uint((ulong)gid / P.E);\n"
    "    const uint e = uint((ulong)gid - (ulong)b * P.E);\n"
    "    const uint raw = edge_to_arc[e];\n"
    "    const ulong n_arcs = (ulong)head[P.V];\n"
    "    const ulong base = (ulong)b * n_arcs;\n"
    "    if ((raw & 0x80000000u) != 0u) {\n"
    "        res_cap[base + (raw & 0x7FFFFFFFu)] = 0ul;\n"
    "        return;\n"
    "    }\n"
    "    const ulong q = f32_to_q64(cap[gid], se_arr[b], P.q_shift);\n"
    "    res_cap[base + raw] = q;\n"
    "    res_cap[base + res_rev[raw]] = 0ul;\n"
    "}\n"
    "\n"
    "kernel void mf_init_verts(device ulong *excess [[buffer(0)]],\n"
    "                          device uint *ex_lo [[buffer(1)]],\n"
    "                          device uint *ex_hi [[buffer(2)]],\n"
    "                          device uint *h [[buffer(3)]],\n"
    "                          device uint *h_new [[buffer(4)]],\n"
    "                          device uint *t_flag [[buffer(5)]],\n"
    "                          device const uint *head [[buffer(6)]],\n"
    "                          device uint *ind [[buffer(7)]],\n"
    "                          device const uint *st_buf [[buffer(8)]],\n"
    "                          constant MfP &P [[buffer(9)]],\n"
    "                          uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid == 0u) {\n"
    "        const uint sd = (st_buf[0] == 0u) ? (head[P.source + 1u] - head[P.source]) : 0u;\n"
    "        const uint tot_s = P.batch * sd;\n"
    "        ind[6] = (tot_s > 0u) ? ((tot_s + TG - 1u) / TG) : 0u;\n"
    "        ind[7] = 1u; ind[8] = 1u;\n"
    "    }\n"
    "    const ulong tot_v = (ulong)P.batch * (ulong)P.V;\n"
    "    if ((ulong)gid >= tot_v) return;\n"
    "    excess[gid] = 0ul;\n"
    "    ex_lo[gid] = 0u;\n"
    "    ex_hi[gid] = 0u;\n"
    "    h[gid] = P.V;\n"
    "    h_new[gid] = P.V;\n"
    "    t_flag[gid] = 0u;\n"
    "}\n"
    "\n"
    "// Arc-parallel source saturation across all P.batch * deg(source) arcs.\n"
    "kernel void mf_saturate_s(device const uint *head [[buffer(0)]],\n"
    "                          device const uint *res_to [[buffer(1)]],\n"
    "                          device const uint *res_rev [[buffer(2)]],\n"
    "                          device const uchar *res_is_rev [[buffer(3)]],\n"
    "                          device ulong *res_cap [[buffer(4)]],\n"
    "                          device atomic_uint *ex_lo [[buffer(5)]],\n"
    "                          device atomic_uint *ex_hi [[buffer(6)]],\n"
    "                          device const uint *st_buf [[buffer(7)]],\n"
    "                          constant MfP &P [[buffer(8)]],\n"
    "                          uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (st_buf[0] != 0u) return;\n"
    "    const uint a0 = head[P.source], sd = head[P.source + 1u] - a0;\n"
    "    const uint tot = P.batch * sd;\n"
    "    if (sd == 0u || gid >= tot) return;\n"
    "    const uint b = gid / sd;\n"
    "    const uint a = a0 + (gid - b * sd);\n"
    "    if (res_is_rev[a] != 0u) return;\n"
    "    const ulong n_arcs = (ulong)head[P.V];\n"
    "    const ulong abase = (ulong)b * n_arcs;\n"
    "    const ulong c = res_cap[abase + a];\n"
    "    if (c > 0ul) {\n"
    "        const uint v = res_to[a];\n"
    "        const ulong gv = (ulong)b * P.V + v;\n"
    "        res_cap[abase + a] = 0ul;\n"
    "        res_cap[abase + res_rev[a]] += c;\n"
    "        atomic_add_u64(&ex_lo[gv], &ex_hi[gv], c);\n"
    "    }\n"
    "}\n"
    "\n"
    "// Apply saturated source excess.\n"
    "kernel void mf_apply_init(device ulong *excess [[buffer(0)]],\n"
    "                          device uint *ex_lo [[buffer(1)]],\n"
    "                          device uint *ex_hi [[buffer(2)]],\n"
    "                          device const uint *st_buf [[buffer(3)]],\n"
    "                          constant MfP &P [[buffer(4)]],\n"
    "                          uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (st_buf[0] != 0u) return;\n"
    "    const ulong tot_v = (ulong)P.batch * (ulong)P.V;\n"
    "    if ((ulong)gid >= tot_v) return;\n"
    "    const ulong d = (ulong)ex_lo[gid] | ((ulong)ex_hi[gid] << 32);\n"
    "    if (d != 0ul) {\n"
    "        excess[gid] += d;\n"
    "        ex_lo[gid] = 0u;\n"
    "        ex_hi[gid] = 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Gate marker for single-CB fast path: ctl[5]=p1_done, ctl[6]=p2_done, ctl[7]=cut_done.\n"
    "kernel void mf_gate_mark(device uint *ctl [[buffer(0)]],\n"
    "                         device uint *ind [[buffer(1)]],\n"
    "                         device const uint *st_buf [[buffer(2)]],\n"
    "                         constant MfP &P [[buffer(3)]],\n"
    "                         uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid != 0u) return;\n"
    "    if (P.phase == 3u) {\n"
    "        const bool ok0 = (st_buf[0] == 0u);\n"
    "        const bool p1 = ok0 && (ctl[5] == 0u);\n"
    "        const bool p2 = p1 && (ctl[6] == 0u);\n"
    "        const bool pc = p2 && (ctl[7] == 0u);\n"
    "        ctl[5] = p1 ? 1u : 0u;\n"
    "        ctl[6] = p2 ? 1u : 0u;\n"
    "        ctl[7] = pc ? 1u : 0u;\n"
    "        return;\n"
    "    }\n"
    "    const uint slot = P.pad0;\n"
    "    const uint prev = P.pad1;\n"
    "    const bool prev_ok = (prev == 0u) || (ctl[prev] != 0u);\n"
    "    bool ok = prev_ok && (st_buf[0] == 0u);\n"
    "    if (slot == 5u || slot == 6u) ok = ok && (ctl[0] == 0u);\n"
    "    else ok = ok && (ctl[3] == 0u);\n"
    "    ctl[slot] = ok ? 1u : 0u;\n"
    "    if (!ok) {\n"
    "        ind[0] = 0u; ind[3] = 0u; ind[6] = 0u; ind[9] = 0u; ind[12] = 0u;\n"
    "    }\n"
    "}\n"
    "\n"
    "// BFS reset: mode in P.phase (0=P1 rev from t, 1=P2 rev from s, 2=Cut fwd from s).\n"
    "// ctl[0]=active_cnt, ctl[1]=next_active, ctl[2]=touched, ctl[3]=f_a_cnt, ctl[4]=f_b_cnt\n"
    "// ind[0..2]=active_ind, ind[3..5]=touch_ind, ind[6..8]=bfs_ind, ind[9..11]=swap_act, ind[12..14]=bfs_swap\n"
    "kernel void mf_bfs_reset(device uint *h [[buffer(0)]],\n"
    "                         device uint *h_new [[buffer(1)]],\n"
    "                         device const uint *head [[buffer(2)]],\n"
    "                         device uint *ctl [[buffer(3)]],\n"
    "                         device uint *ind [[buffer(4)]],\n"
    "                         device const uint *st_buf [[buffer(5)]],\n"
    "                         constant MfP &P [[buffer(6)]],\n"
    "                         uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    const bool gate_fail = (P.pad0 != 0u && ctl[P.pad0] == 0u);\n"
    "    const bool skip = gate_fail || (st_buf[0] != 0u) ||\n"
    "                      (P.bfs_lvl == 1u && ctl[0] == 0u);\n"
    "    if (skip) {\n"
    "        if (gid == 0u && !gate_fail) {\n"
    "            ctl[3] = 0u; ctl[4] = 0u;\n"
    "            ind[6] = 0u; ind[7] = 1u; ind[8] = 1u;\n"
    "            ind[12] = 0u; ind[13] = 1u; ind[14] = 1u;\n"
    "        }\n"
    "        return;\n"
    "    }\n"
    "    const uint seed_v = (P.phase == 0u) ? P.sink : P.source;\n"
    "    const ulong tot_v = (ulong)P.batch * (ulong)P.V;\n"
    "    if ((ulong)gid < tot_v) {\n"
    "        const uint b = uint((ulong)gid / P.V);\n"
    "        const uint u = uint((ulong)gid - (ulong)b * P.V);\n"
    "        const uint hv = (u == seed_v) ? 0u : P.V;\n"
    "        h[gid] = hv;\n"
    "        h_new[gid] = hv;\n"
    "    }\n"
    "    if (gid == 0u) {\n"
    "        const uint sd = head[seed_v + 1u] - head[seed_v];\n"
    "        const uint tot_s = P.batch * sd;\n"
    "        ctl[3] = tot_s;\n"
    "        ctl[4] = 0u;\n"
    "        ind[6] = (tot_s > 0u) ? ((tot_s + TG - 1u) / TG) : 0u;\n"
    "        ind[7] = 1u; ind[8] = 1u;\n"
    "        ind[12] = (tot_s > 0u) ? 1u : 0u;\n"
    "        ind[13] = 1u; ind[14] = 1u;\n"
    "    }\n"
    "}\n"
    "\n"
    "// Arc-parallel depth-1 BFS seed from high-degree source/sink hub.\n"
    "kernel void mf_bfs_seed(device const uint *head [[buffer(0)]],\n"
    "                        device const uint *res_to [[buffer(1)]],\n"
    "                        device const uint *res_rev [[buffer(2)]],\n"
    "                        device const uchar *res_is_rev [[buffer(3)]],\n"
    "                        device const ulong *res_cap [[buffer(4)]],\n"
    "                        device atomic_uint *h [[buffer(5)]],\n"
    "                        device uint *h_new [[buffer(6)]],\n"
    "                        device uint *f_out [[buffer(7)]],\n"
    "                        device atomic_uint *ctl [[buffer(8)]],\n"
    "                        constant MfP &P [[buffer(9)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint sgl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    const uint seed_v = (P.phase == 0u) ? P.sink : P.source;\n"
    "    const uint a0 = head[seed_v], sd = head[seed_v + 1u] - a0;\n"
    "    const uint tot = P.batch * sd;\n"
    "    bool emit = false;\n"
    "    uint gu = 0u;\n"
    "    if (sd > 0u && gid < tot) {\n"
    "        const uint b = gid / sd;\n"
    "        const uint a = a0 + (gid - b * sd);\n"
    "        const uint u = res_to[a];\n"
    "        const ulong abase = (ulong)b * (ulong)head[P.V];\n"
    "        bool ok = true;\n"
    "        if (P.phase == 0u) {\n"
    "            if (u == P.source || res_cap[abase + res_rev[a]] == 0ul) ok = false;\n"
    "        } else if (P.phase == 1u) {\n"
    "            if (u == P.sink || res_is_rev[a] != 0u || res_cap[abase + res_rev[a]] == 0ul) ok = false;\n"
    "        } else {\n"
    "            if (res_cap[abase + a] == 0ul) ok = false;\n"
    "        }\n"
    "        if (ok) {\n"
    "            gu = b * P.V + u;\n"
    "            uint expected = P.V;\n"
    "            while (expected == P.V) {\n"
    "                if (atomic_compare_exchange_weak_explicit(&h[gu], &expected, 1u,\n"
    "                        memory_order_relaxed, memory_order_relaxed)) {\n"
    "                    h_new[gu] = 1u;\n"
    "                    emit = true;\n"
    "                    break;\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    sg_append_u32(emit, gu, f_out, &ctl[4], sgl);\n"
    "}\n"
    "\n"
    "kernel void mf_bfs_step(device const uint *head [[buffer(0)]],\n"
    "                        device const uint *res_to [[buffer(1)]],\n"
    "                        device const uint *res_rev [[buffer(2)]],\n"
    "                        device const uchar *res_is_rev [[buffer(3)]],\n"
    "                        device const ulong *res_cap [[buffer(4)]],\n"
    "                        device atomic_uint *h [[buffer(5)]],\n"
    "                        device uint *h_new [[buffer(6)]],\n"
    "                        device const uint *f_in [[buffer(7)]],\n"
    "                        device uint *f_out [[buffer(8)]],\n"
    "                        device atomic_uint *ctl [[buffer(9)]],\n"
    "                        constant MfP &P [[buffer(10)]],\n"
    "                        uint gid [[thread_position_in_grid]],\n"
    "                        uint sgl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    const uint fcnt = atomic_load_explicit(&ctl[3], memory_order_relaxed);\n"
    "    uint lq[8];\n"
    "    uint lcnt = 0u;\n"
    "    if (gid < fcnt) {\n"
    "        const uint gv = f_in[gid];\n"
    "        const uint b = gv / P.V;\n"
    "        const uint v = gv - b * P.V;\n"
    "        const uint nh = atomic_load_explicit(&h[gv], memory_order_relaxed) + 1u;\n"
    "        if (nh < P.V) {\n"
    "            const ulong n_arcs = (ulong)head[P.V];\n"
    "            const ulong abase = (ulong)b * n_arcs;\n"
    "            const ulong vbase = (ulong)b * P.V;\n"
    "            const uint a0 = head[v], a1 = head[v + 1u];\n"
    "            for (uint a = a0; a < a1; a++) {\n"
    "                const uint u = res_to[a];\n"
    "                if (P.phase == 0u) {\n"
    "                    if (u == P.source) continue;\n"
    "                    if (res_cap[abase + res_rev[a]] == 0ul) continue;\n"
    "                } else if (P.phase == 1u) {\n"
    "                    if (u == P.sink || res_is_rev[a] != 0u) continue;\n"
    "                    if (res_cap[abase + res_rev[a]] == 0ul) continue;\n"
    "                } else {\n"
    "                    if (res_cap[abase + a] == 0ul) continue;\n"
    "                }\n"
    "                const uint gu = uint(vbase) + u;\n"
    "                uint expected = P.V;\n"
    "                bool won = false;\n"
    "                while (expected == P.V) {\n"
    "                    if (atomic_compare_exchange_weak_explicit(&h[gu], &expected, nh,\n"
    "                            memory_order_relaxed, memory_order_relaxed)) {\n"
    "                        won = true;\n"
    "                        break;\n"
    "                    }\n"
    "                }\n"
    "                if (won) {\n"
    "                    h_new[gu] = nh;\n"
    "                    if (lcnt < 8u) {\n"
    "                        lq[lcnt++] = gu;\n"
    "                    } else {\n"
    "                        const uint pos = atomic_fetch_add_explicit(&ctl[4], 1u, memory_order_relaxed);\n"
    "                        f_out[pos] = gu;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    const uint sg_sum = simd_sum(lcnt);\n"
    "    const uint sg_off = simd_prefix_exclusive_sum(lcnt);\n"
    "    uint base = 0u;\n"
    "    if (sgl == 0u && sg_sum > 0u) {\n"
    "        base = atomic_fetch_add_explicit(&ctl[4], sg_sum, memory_order_relaxed);\n"
    "    }\n"
    "    base = simd_broadcast(base, 0u);\n"
    "    for (uint k = 0u; k < lcnt; k++) f_out[base + sg_off + k] = lq[k];\n"
    "}\n"
    "\n"
    "kernel void mf_bfs_swap(device uint *ctl [[buffer(0)]],\n"
    "                        device uint *ind [[buffer(1)]],\n"
    "                        constant MfP &P [[buffer(2)]],\n"
    "                        uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid != 0u) return;\n"
    "    if (P.pad0 != 0u && ctl[P.pad0] == 0u) return;\n"
    "    const uint nxt = ctl[4];\n"
    "    ctl[3] = nxt;\n"
    "    ctl[4] = 0u;\n"
    "    ind[6] = (nxt > 0u) ? ((nxt + TG - 1u) / TG) : 0u;\n"
    "    ind[7] = 1u; ind[8] = 1u;\n"
    "    ind[12] = (nxt > 0u) ? 1u : 0u;\n"
    "    ind[13] = 1u; ind[14] = 1u;\n"
    "}\n"
    "\n"
    "// Valid height clamping for bounded-depth initial BFS: if frontier non-empty,\n"
    "// clamp unvisited vertices != source to P.bfs_lvl (<= K+2 < V).\n"
    "kernel void mf_bfs_clamp(device uint *h [[buffer(0)]],\n"
    "                         device uint *h_new [[buffer(1)]],\n"
    "                         device const uint *ctl [[buffer(2)]],\n"
    "                         device const uint *st_buf [[buffer(3)]],\n"
    "                         constant MfP &P [[buffer(4)]],\n"
    "                         uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (P.pad0 != 0u && ctl[P.pad0] == 0u) return;\n"
    "    if (st_buf[0] != 0u || ctl[3] == 0u || P.bfs_lvl >= P.V) return;\n"
    "    const ulong tot_v = (ulong)P.batch * (ulong)P.V;\n"
    "    if ((ulong)gid >= tot_v) return;\n"
    "    const uint b = uint((ulong)gid / P.V);\n"
    "    const uint u = uint((ulong)gid - (ulong)b * P.V);\n"
    "    if (u != P.source && u != P.sink && h[gid] == P.V) {\n"
    "        h[gid] = P.bfs_lvl;\n"
    "        h_new[gid] = P.bfs_lvl;\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void mf_rebuild_active(device const ulong *excess [[buffer(0)]],\n"
    "                              device const uint *h [[buffer(1)]],\n"
    "                              device uint *act_list [[buffer(2)]],\n"
    "                              device atomic_uint *ctl [[buffer(3)]],\n"
    "                              device const uint *st_buf [[buffer(4)]],\n"
    "                              constant MfP &P [[buffer(5)]],\n"
    "                              uint gid [[thread_position_in_grid]],\n"
    "                              uint sgl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    const bool gated = (P.pad0 != 0u && atomic_load_explicit(&ctl[P.pad0], memory_order_relaxed) == 0u);\n"
    "    const ulong tot_v = (ulong)P.batch * (ulong)P.V;\n"
    "    bool emit = false;\n"
    "    if (!gated && st_buf[0] == 0u && (ulong)gid < tot_v) {\n"
    "        const uint b = uint((ulong)gid / P.V);\n"
    "        const uint u = uint((ulong)gid - (ulong)b * P.V);\n"
    "        if (u != P.source && u != P.sink && excess[gid] > 0ul && h[gid] < P.V) {\n"
    "            emit = true;\n"
    "        }\n"
    "    }\n"
    "    sg_append_u32(emit, gid, act_list, &ctl[0], sgl);\n"
    "}\n"
    "\n"
    "kernel void mf_prep_act_ind(device uint *ctl [[buffer(0)]],\n"
    "                            device uint *ind [[buffer(1)]],\n"
    "                            device const uint *st_buf [[buffer(2)]],\n"
    "                            constant MfP &P [[buffer(3)]],\n"
    "                            uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid != 0u) return;\n"
    "    if (P.pad0 != 0u && ctl[P.pad0] == 0u) return;\n"
    "    const uint cnt = (st_buf[0] != 0u) ? 0u : ctl[0];\n"
    "    ctl[0] = cnt;\n"
    "    ctl[1] = 0u;\n"
    "    ctl[2] = 0u;\n"
    "    ind[0] = (cnt > 0u) ? ((cnt + TG - 1u) / TG) : 0u;\n"
    "    ind[1] = 1u; ind[2] = 1u;\n"
    "    ind[3] = 0u; ind[4] = 1u; ind[5] = 1u;\n"
    "    ind[9] = (cnt > 0u) ? 1u : 0u;\n"
    "    ind[10] = 1u; ind[11] = 1u;\n"
    "}\n"
    "\n"
    "kernel void mf_push(device const uint *head [[buffer(0)]],\n"
    "                    device const uint *res_to [[buffer(1)]],\n"
    "                    device const uint *res_rev [[buffer(2)]],\n"
    "                    device const uchar *res_is_rev [[buffer(3)]],\n"
    "                    device ulong *res_cap [[buffer(4)]],\n"
    "                    device ulong *excess [[buffer(5)]],\n"
    "                    device atomic_uint *ex_lo [[buffer(6)]],\n"
    "                    device atomic_uint *ex_hi [[buffer(7)]],\n"
    "                    device const uint *h [[buffer(8)]],\n"
    "                    device const uint *act_list [[buffer(9)]],\n"
    "                    device atomic_uint *t_flag [[buffer(10)]],\n"
    "                    device uint *t_list [[buffer(11)]],\n"
    "                    device atomic_uint *ctl [[buffer(12)]],\n"
    "                    constant MfP &P [[buffer(13)]],\n"
    "                    uint gid [[thread_position_in_grid]],\n"
    "                    uint sgl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    const uint acnt = atomic_load_explicit(&ctl[0], memory_order_relaxed);\n"
    "    uint lq[8];\n"
    "    uint lcnt = 0u;\n"
    "    if (gid < acnt) {\n"
    "        const uint gu = act_list[gid];\n"
    "        ulong rem = excess[gu];\n"
    "        const uint hu = h[gu];\n"
    "        if (rem > 0ul && hu < P.V) {\n"
    "            const uint b = gu / P.V;\n"
    "            const uint u = gu - b * P.V;\n"
    "            const ulong n_arcs = (ulong)head[P.V];\n"
    "            const ulong abase = (ulong)b * n_arcs;\n"
    "            const ulong vbase = (ulong)b * P.V;\n"
    "            const uint a0 = head[u], a1 = head[u + 1u];\n"
    "            for (uint a = a0; a < a1 && rem > 0ul; a++) {\n"
    "                if (P.phase == 1u && res_is_rev[a] == 0u) continue;\n"
    "                const ulong ra = res_cap[abase + a];\n"
    "                if (ra == 0ul) continue;\n"
    "                const uint v = res_to[a];\n"
    "                if (P.phase == 1u && v == P.sink) continue;\n"
    "                const uint gv = uint(vbase) + v;\n"
    "                if (hu != h[gv] + 1u) continue;\n"
    "                const ulong d = (rem < ra) ? rem : ra;\n"
    "                res_cap[abase + a] = ra - d;\n"
    "                res_cap[abase + res_rev[a]] += d;\n"
    "                rem -= d;\n"
    "                atomic_add_u64(&ex_lo[gv], &ex_hi[gv], d);\n"
    "                if (atomic_exchange_explicit(&t_flag[gv], 1u, memory_order_relaxed) == 0u) {\n"
    "                    if (lcnt < 8u) lq[lcnt++] = gv;\n"
    "                    else {\n"
    "                        const uint pos = atomic_fetch_add_explicit(&ctl[2], 1u, memory_order_relaxed);\n"
    "                        t_list[pos] = gv;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            excess[gu] = rem;\n"
    "            if (rem > 0ul) {\n"
    "                if (atomic_exchange_explicit(&t_flag[gu], 1u, memory_order_relaxed) == 0u) {\n"
    "                    if (lcnt < 8u) lq[lcnt++] = gu;\n"
    "                    else {\n"
    "                        const uint pos = atomic_fetch_add_explicit(&ctl[2], 1u, memory_order_relaxed);\n"
    "                        t_list[pos] = gu;\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    const uint sg_sum = simd_sum(lcnt);\n"
    "    const uint sg_off = simd_prefix_exclusive_sum(lcnt);\n"
    "    uint base = 0u;\n"
    "    if (sgl == 0u && sg_sum > 0u) {\n"
    "        base = atomic_fetch_add_explicit(&ctl[2], sg_sum, memory_order_relaxed);\n"
    "    }\n"
    "    base = simd_broadcast(base, 0u);\n"
    "    for (uint k = 0u; k < lcnt; k++) t_list[base + sg_off + k] = lq[k];\n"
    "}\n"
    "\n"
    "kernel void mf_relabel(device const uint *head [[buffer(0)]],\n"
    "                       device const uint *res_to [[buffer(1)]],\n"
    "                       device const uchar *res_is_rev [[buffer(2)]],\n"
    "                       device const ulong *res_cap [[buffer(3)]],\n"
    "                       device const ulong *excess [[buffer(4)]],\n"
    "                       device const uint *h [[buffer(5)]],\n"
    "                       device uint *h_new [[buffer(6)]],\n"
    "                       device const uint *act_list [[buffer(7)]],\n"
    "                       device const uint *ctl [[buffer(8)]],\n"
    "                       device uint *ind [[buffer(9)]],\n"
    "                       constant MfP &P [[buffer(10)]],\n"
    "                       uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid == 0u) {\n"
    "        const uint tc = ctl[2];\n"
    "        ind[3] = (tc > 0u) ? ((tc + TG - 1u) / TG) : 0u;\n"
    "        ind[4] = 1u; ind[5] = 1u;\n"
    "    }\n"
    "    if (gid >= ctl[0]) return;\n"
    "    const uint gu = act_list[gid];\n"
    "    if (excess[gu] == 0ul || h[gu] >= P.V) return;\n"
    "    const uint b = gu / P.V;\n"
    "    const uint u = gu - b * P.V;\n"
    "    const ulong n_arcs = (ulong)head[P.V];\n"
    "    const ulong abase = (ulong)b * n_arcs;\n"
    "    const ulong vbase = (ulong)b * P.V;\n"
    "    uint best = P.V;\n"
    "    for (uint a = head[u]; a < head[u + 1u]; a++) {\n"
    "        if (P.phase == 1u && res_is_rev[a] == 0u) continue;\n"
    "        if (res_cap[abase + a] == 0ul) continue;\n"
    "        const uint v = res_to[a];\n"
    "        if (P.phase == 1u && v == P.sink) continue;\n"
    "        const uint hv = h[uint(vbase) + v];\n"
    "        if (hv + 1u < best) best = hv + 1u;\n"
    "    }\n"
    "    h_new[gu] = best;\n"
    "}\n"
    "\n"
    "kernel void mf_apply(device ulong *excess [[buffer(0)]],\n"
    "                     device uint *ex_lo [[buffer(1)]],\n"
    "                     device uint *ex_hi [[buffer(2)]],\n"
    "                     device uint *h [[buffer(3)]],\n"
    "                     device const uint *h_new [[buffer(4)]],\n"
    "                     device uint *t_flag [[buffer(5)]],\n"
    "                     device const uint *t_list [[buffer(6)]],\n"
    "                     device uint *next_act [[buffer(7)]],\n"
    "                     device atomic_uint *ctl [[buffer(8)]],\n"
    "                     constant MfP &P [[buffer(9)]],\n"
    "                     uint gid [[thread_position_in_grid]],\n"
    "                     uint sgl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    const uint tc = atomic_load_explicit(&ctl[2], memory_order_relaxed);\n"
    "    bool emit = false;\n"
    "    uint gv = 0u;\n"
    "    if (gid < tc) {\n"
    "        gv = t_list[gid];\n"
    "        const ulong d = (ulong)ex_lo[gv] | ((ulong)ex_hi[gv] << 32);\n"
    "        ex_lo[gv] = 0u;\n"
    "        ex_hi[gv] = 0u;\n"
    "        t_flag[gv] = 0u;\n"
    "        const ulong ex = excess[gv] + d;\n"
    "        excess[gv] = ex;\n"
    "        const uint hv = h_new[gv];\n"
    "        h[gv] = hv;\n"
    "        const uint b = gv / P.V;\n"
    "        const uint u = gv - b * P.V;\n"
    "        if (u != P.source && u != P.sink && ex > 0ul && hv < P.V) {\n"
    "            emit = true;\n"
    "        }\n"
    "    }\n"
    "    sg_append_u32(emit, gv, next_act, &ctl[1], sgl);\n"
    "}\n"
    "\n"
    "kernel void mf_swap_act(device uint *ctl [[buffer(0)]],\n"
    "                        device uint *ind [[buffer(1)]],\n"
    "                        constant MfP &P [[buffer(2)]],\n"
    "                        uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (gid != 0u) return;\n"
    "    if (P.pad0 != 0u && ctl[P.pad0] == 0u) return;\n"
    "    const uint na = ctl[1];\n"
    "    ctl[0] = na;\n"
    "    ctl[1] = 0u;\n"
    "    ctl[2] = 0u;\n"
    "    ind[0] = (na > 0u) ? ((na + TG - 1u) / TG) : 0u;\n"
    "    ind[1] = 1u; ind[2] = 1u;\n"
    "    ind[3] = 0u; ind[4] = 1u; ind[5] = 1u;\n"
    "    ind[9] = (na > 0u) ? 1u : 0u;\n"
    "    ind[10] = 1u; ind[11] = 1u;\n"
    "}\n"
    "\n"
    "static inline void sg_append_tg(bool emit, uint val, device uint *dst,\n"
    "                                threadgroup atomic_uint *cnt, uint sgl)\n"
    "{\n"
    "    const uint mask = ballot_u32(emit);\n"
    "    if (mask == 0u) return;\n"
    "    const uint total = popcount(mask);\n"
    "    const uint off = popcount(mask & ((1u << sgl) - 1u));\n"
    "    uint base = 0u;\n"
    "    if (sgl == 0u) base = atomic_fetch_add_explicit(cnt, total, memory_order_relaxed);\n"
    "    base = simd_broadcast(base, 0u);\n"
    "    if (emit) dst[base + off] = val;\n"
    "}\n"
    "\n"
    "// Single-TG per graph Push-Relabel solver (Phase 1 + Phase 2 + Cut BFS in 1 dispatch,\n"
    "// 20 ns threadgroup_barrier instead of 8 us kernel dispatch barriers).\n"
    "kernel void mf_solve_tg(device const uint *head [[buffer(0)]],\n"
    "                        device const uint *res_to [[buffer(1)]],\n"
    "                        device const uint *res_rev [[buffer(2)]],\n"
    "                        device const uchar *res_is_rev [[buffer(3)]],\n"
    "                        device ulong *res_cap [[buffer(4)]],\n"
    "                        device ulong *excess [[buffer(5)]],\n"
    "                        device atomic_uint *ex_lo [[buffer(6)]],\n"
    "                        device atomic_uint *ex_hi [[buffer(7)]],\n"
    "                        device atomic_uint *h [[buffer(8)]],\n"
    "                        device uint *h_new [[buffer(9)]],\n"
    "                        device atomic_uint *t_flag [[buffer(10)]],\n"
    "                        device uint *t_list [[buffer(11)]],\n"
    "                        device uint *act_a [[buffer(12)]],\n"
    "                        device uint *act_b [[buffer(13)]],\n"
    "                        device uchar *cut_out [[buffer(14)]],\n"
    "                        device const uint *st_buf [[buffer(15)]],\n"
    "                        device atomic_uint *ctl [[buffer(16)]],\n"
    "                        constant MfP &P [[buffer(17)]],\n"
    "                        uint b [[threadgroup_position_in_grid]],\n"
    "                        uint tid [[thread_index_in_threadgroup]],\n"
    "                        uint nt [[threads_per_threadgroup]],\n"
    "                        uint sgl [[thread_index_in_simdgroup]])\n"
    "{\n"
    "    if (st_buf[0] != 0u || b >= P.batch) return;\n"
    "    const uint V = P.V;\n"
    "    const ulong n_arcs = (ulong)head[V];\n"
    "    const ulong abase = (ulong)b * n_arcs;\n"
    "    const ulong vbase = (ulong)b * (ulong)V;\n"
    "    device uint *la = act_a + vbase;\n"
    "    device uint *lb = act_b + vbase;\n"
    "    device uint *lt = t_list + vbase;\n"
    "    device atomic_uint *hb = h + vbase;\n"
    "    device uint *hnb = h_new + vbase;\n"
    "    device ulong *exb = excess + vbase;\n"
    "    device atomic_uint *elob = ex_lo + vbase;\n"
    "    device atomic_uint *ehib = ex_hi + vbase;\n"
    "    device atomic_uint *tfb = t_flag + vbase;\n"
    "    threadgroup atomic_uint tg_cnt;\n"
    "    threadgroup uint tg_saved;\n"
    "    const uint v_lim = ((V + nt - 1u) / nt) * nt;\n"
    "\n"
    "    // Run Phase 1 (ph=0) then Phase 2 (ph=1).\n"
    "    bool phase_ok[2] = {false, false};\n"
    "    for (uint ph = 0u; ph < 2u; ph++) {\n"
    "        if (ph == 1u && !phase_ok[0]) break;\n"
    "        const uint seed_v = (ph == 0u) ? P.sink : P.source;\n"
    "        const uint max_ep = (ph == 0u) ? (P.pad0 > 0u ? P.pad0 : 32u) : 16u;\n"
    "        for (uint ep = 0u; ep < max_ep; ep++) {\n"
    "            // Exact reverse BFS from seed_v.\n"
    "            for (uint u = tid; u < V; u += nt) {\n"
    "                const uint hv = (u == seed_v) ? 0u : V;\n"
    "                atomic_store_explicit(&hb[u], hv, memory_order_relaxed);\n"
    "                hnb[u] = hv;\n"
    "            }\n"
    "            if (tid == 0u) atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            const uint sa0 = head[seed_v], sd = head[seed_v + 1u] - sa0;\n"
    "            const uint sd_lim = ((sd + nt - 1u) / nt) * nt;\n"
    "            device uint *fa = la, *fb = lb;\n"
    "            for (uint k = tid; k < sd_lim; k += nt) {\n"
    "                bool emit = false;\n"
    "                uint u = 0u;\n"
    "                if (k < sd) {\n"
    "                    const uint a = sa0 + k;\n"
    "                    u = res_to[a];\n"
    "                    bool ok = true;\n"
    "                    if (ph == 0u) {\n"
    "                        if (u == P.source || res_cap[abase + res_rev[a]] == 0ul) ok = false;\n"
    "                    } else {\n"
    "                        if (u == P.sink || res_is_rev[a] != 0u || res_cap[abase + res_rev[a]] == 0ul) ok = false;\n"
    "                    }\n"
    "                    if (ok) {\n"
    "                        uint expv = V;\n"
    "                        while (expv == V) {\n"
    "                            if (atomic_compare_exchange_weak_explicit(&hb[u], &expv, 1u,\n"
    "                                    memory_order_relaxed, memory_order_relaxed)) {\n"
    "                                hnb[u] = 1u; emit = true; break;\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                sg_append_tg(emit, u, fa, &tg_cnt, sgl);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            if (tid == 0u) {\n"
    "                tg_saved = atomic_load_explicit(&tg_cnt, memory_order_relaxed);\n"
    "                atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint fcnt = tg_saved;\n"
    "            uint depth = 1u;\n"
    "            while (fcnt > 0u && depth < V) {\n"
    "                const uint nh = depth + 1u;\n"
    "                const uint flim = ((fcnt + nt - 1u) / nt) * nt;\n"
    "                for (uint idx = tid; idx < flim; idx += nt) {\n"
    "                    uint q0 = 0u, q1 = 0u;\n"
    "                    uint lcnt = 0u;\n"
    "                    if (idx < fcnt) {\n"
    "                        const uint v = fa[idx];\n"
    "                        const uint a0 = head[v], a1 = head[v + 1u];\n"
    "                        for (uint a = a0; a < a1; a++) {\n"
    "                            const uint u = res_to[a];\n"
    "                            if (ph == 0u) {\n"
    "                                if (u == P.source || res_cap[abase + res_rev[a]] == 0ul) continue;\n"
    "                            } else {\n"
    "                                if (u == P.sink || res_is_rev[a] != 0u || res_cap[abase + res_rev[a]] == 0ul) continue;\n"
    "                            }\n"
    "                            uint expv = V;\n"
    "                            bool won = false;\n"
    "                            while (expv == V) {\n"
    "                                if (atomic_compare_exchange_weak_explicit(&hb[u], &expv, nh,\n"
    "                                        memory_order_relaxed, memory_order_relaxed)) {\n"
    "                                    won = true; break;\n"
    "                                }\n"
    "                            }\n"
    "                            if (won) {\n"
    "                                hnb[u] = nh;\n"
    "                                if (lcnt == 0u) { q0 = u; lcnt = 1u; }\n"
    "                                else if (lcnt == 1u) { q1 = u; lcnt = 2u; }\n"
    "                                else {\n"
    "                                    const uint pos = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);\n"
    "                                    fb[pos] = u;\n"
    "                                }\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                    const uint sg_sum = simd_sum(lcnt);\n"
    "                    const uint sg_off = simd_prefix_exclusive_sum(lcnt);\n"
    "                    uint base = 0u;\n"
    "                    if (sgl == 0u && sg_sum > 0u) base = atomic_fetch_add_explicit(&tg_cnt, sg_sum, memory_order_relaxed);\n"
    "                    base = simd_broadcast(base, 0u);\n"
    "                    if (lcnt > 0u) fb[base + sg_off] = q0;\n"
    "                    if (lcnt > 1u) fb[base + sg_off + 1u] = q1;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                if (tid == 0u) {\n"
    "                    tg_saved = atomic_load_explicit(&tg_cnt, memory_order_relaxed);\n"
    "                    atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                fcnt = tg_saved;\n"
    "                device uint *tmp = fa; fa = fb; fb = tmp;\n"
    "                depth++;\n"
    "            }\n"
    "\n"
    "            // Rebuild active list (tg_cnt is already 0 from last handoff).\n"
    "            for (uint u = tid; u < v_lim; u += nt) {\n"
    "                bool emit = false;\n"
    "                if (u < V && u != P.source && u != P.sink && exb[u] > 0ul &&\n"
    "                    atomic_load_explicit(&hb[u], memory_order_relaxed) < V) {\n"
    "                    emit = true;\n"
    "                }\n"
    "                sg_append_tg(emit, u, la, &tg_cnt, sgl);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            if (tid == 0u) {\n"
    "                tg_saved = atomic_load_explicit(&tg_cnt, memory_order_relaxed);\n"
    "                atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            uint acnt = tg_saved;\n"
    "            if (acnt == 0u) { phase_ok[ph] = true; break; }\n"
    "\n"
    "            device uint *cur_a = la, *nxt_a = lb;\n"
    "            const uint w_ep = (ep == 0u) ? 4u : ((ep == 1u) ? 8u : 16u);\n"
    "            for (uint w = 0u; w < w_ep && acnt > 0u; w++) {\n"
    "                const uint alim = ((acnt + nt - 1u) / nt) * nt;\n"
    "                // Push (tg_cnt is already 0 from last handoff).\n"
    "                for (uint idx = tid; idx < alim; idx += nt) {\n"
    "                    uint q0 = 0u, q1 = 0u;\n"
    "                    uint lcnt = 0u;\n"
    "                    if (idx < acnt) {\n"
    "                        const uint u = cur_a[idx];\n"
    "                        ulong rem = exb[u];\n"
    "                        const uint hu = atomic_load_explicit(&hb[u], memory_order_relaxed);\n"
    "                        if (rem > 0ul && hu < V) {\n"
    "                            const uint a0 = head[u], a1 = head[u + 1u];\n"
    "                            for (uint a = a0; a < a1 && rem > 0ul; a++) {\n"
    "                                if (ph == 1u && res_is_rev[a] == 0u) continue;\n"
    "                                const ulong ra = res_cap[abase + a];\n"
    "                                if (ra == 0ul) continue;\n"
    "                                const uint v = res_to[a];\n"
    "                                if (ph == 1u && v == P.sink) continue;\n"
    "                                if (hu != atomic_load_explicit(&hb[v], memory_order_relaxed) + 1u) continue;\n"
    "                                const ulong d = (rem < ra) ? rem : ra;\n"
    "                                res_cap[abase + a] = ra - d;\n"
    "                                res_cap[abase + res_rev[a]] += d;\n"
    "                                rem -= d;\n"
    "                                atomic_add_u64(&elob[v], &ehib[v], d);\n"
    "                                if (atomic_exchange_explicit(&tfb[v], 1u, memory_order_relaxed) == 0u) {\n"
    "                                    if (lcnt == 0u) { q0 = v; lcnt = 1u; }\n"
    "                                    else if (lcnt == 1u) { q1 = v; lcnt = 2u; }\n"
    "                                    else {\n"
    "                                        const uint pos = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);\n"
    "                                        lt[pos] = v;\n"
    "                                    }\n"
    "                                }\n"
    "                            }\n"
    "                            exb[u] = rem;\n"
    "                            if (rem > 0ul) {\n"
    "                                if (atomic_exchange_explicit(&tfb[u], 1u, memory_order_relaxed) == 0u) {\n"
    "                                    if (lcnt == 0u) { q0 = u; lcnt = 1u; }\n"
    "                                    else if (lcnt == 1u) { q1 = u; lcnt = 2u; }\n"
    "                                    else {\n"
    "                                        const uint pos = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);\n"
    "                                        lt[pos] = u;\n"
    "                                    }\n"
    "                                }\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                    const uint sg_sum = simd_sum(lcnt);\n"
    "                    const uint sg_off = simd_prefix_exclusive_sum(lcnt);\n"
    "                    uint base = 0u;\n"
    "                    if (sgl == 0u && sg_sum > 0u) base = atomic_fetch_add_explicit(&tg_cnt, sg_sum, memory_order_relaxed);\n"
    "                    base = simd_broadcast(base, 0u);\n"
    "                    if (lcnt > 0u) lt[base + sg_off] = q0;\n"
    "                    if (lcnt > 1u) lt[base + sg_off + 1u] = q1;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                if (tid == 0u) {\n"
    "                    tg_saved = atomic_load_explicit(&tg_cnt, memory_order_relaxed);\n"
    "                    atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                const uint tcnt = tg_saved;\n"
    "                // Relabel\n"
    "                for (uint idx = tid; idx < acnt; idx += nt) {\n"
    "                    const uint u = cur_a[idx];\n"
    "                    if (exb[u] == 0ul || atomic_load_explicit(&hb[u], memory_order_relaxed) >= V) continue;\n"
    "                    uint best = V;\n"
    "                    for (uint a = head[u]; a < head[u + 1u]; a++) {\n"
    "                        if (ph == 1u && res_is_rev[a] == 0u) continue;\n"
    "                        if (res_cap[abase + a] == 0ul) continue;\n"
    "                        const uint v = res_to[a];\n"
    "                        if (ph == 1u && v == P.sink) continue;\n"
    "                        const uint hv = atomic_load_explicit(&hb[v], memory_order_relaxed);\n"
    "                        if (hv + 1u < best) best = hv + 1u;\n"
    "                    }\n"
    "                    hnb[u] = best;\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                // Apply (tg_cnt is already 0 from last handoff).\n"
    "                const uint tlim = ((tcnt + nt - 1u) / nt) * nt;\n"
    "                for (uint idx = tid; idx < tlim; idx += nt) {\n"
    "                    bool emit = false;\n"
    "                    uint v = 0u;\n"
    "                    if (idx < tcnt) {\n"
    "                        v = lt[idx];\n"
    "                        const ulong d = (ulong)atomic_load_explicit(&elob[v], memory_order_relaxed) |\n"
    "                                        ((ulong)atomic_load_explicit(&ehib[v], memory_order_relaxed) << 32);\n"
    "                        atomic_store_explicit(&elob[v], 0u, memory_order_relaxed);\n"
    "                        atomic_store_explicit(&ehib[v], 0u, memory_order_relaxed);\n"
    "                        atomic_store_explicit(&tfb[v], 0u, memory_order_relaxed);\n"
    "                        const ulong ex = exb[v] + d;\n"
    "                        exb[v] = ex;\n"
    "                        const uint hv = hnb[v];\n"
    "                        atomic_store_explicit(&hb[v], hv, memory_order_relaxed);\n"
    "                        if (v != P.source && v != P.sink && ex > 0ul && hv < V) emit = true;\n"
    "                    }\n"
    "                    sg_append_tg(emit, v, nxt_a, &tg_cnt, sgl);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "                if (tid == 0u) {\n"
    "                    tg_saved = atomic_load_explicit(&tg_cnt, memory_order_relaxed);\n"
    "                    atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);\n"
    "                }\n"
    "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "                acnt = tg_saved;\n"
    "                device uint *tmp = cur_a; cur_a = nxt_a; nxt_a = tmp;\n"
    "            }\n"
    "            if (acnt == 0u) { phase_ok[ph] = true; break; }\n"
    "        }\n"
    "    }\n"
    "\n"
    "    // Forward Cut-BFS from source (when Phase 2 converged, or forced by _encode).\n"
    "    bool cut_ok = phase_ok[1];\n"
    "    if ((phase_ok[1] || P.pad1 != 0u) && P.has_cut != 0u) {\n"
    "        for (uint u = tid; u < V; u += nt) {\n"
    "            const uint hv = (u == P.source) ? 0u : V;\n"
    "            atomic_store_explicit(&hb[u], hv, memory_order_relaxed);\n"
    "            hnb[u] = hv;\n"
    "        }\n"
    "        if (tid == 0u) atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        const uint sa0 = head[P.source], sd = head[P.source + 1u] - sa0;\n"
    "        const uint sd_lim = ((sd + nt - 1u) / nt) * nt;\n"
    "        device uint *fa = la, *fb = lb;\n"
    "        for (uint k = tid; k < sd_lim; k += nt) {\n"
    "            bool emit = false;\n"
    "            uint u = 0u;\n"
    "            if (k < sd) {\n"
    "                const uint a = sa0 + k;\n"
    "                if (res_cap[abase + a] > 0ul) {\n"
    "                    u = res_to[a];\n"
    "                    uint expv = V;\n"
    "                    while (expv == V) {\n"
    "                        if (atomic_compare_exchange_weak_explicit(&hb[u], &expv, 1u,\n"
    "                                memory_order_relaxed, memory_order_relaxed)) {\n"
    "                            hnb[u] = 1u; emit = true; break;\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "            }\n"
    "            sg_append_tg(emit, u, fa, &tg_cnt, sgl);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "        if (tid == 0u) {\n"
    "            tg_saved = atomic_load_explicit(&tg_cnt, memory_order_relaxed);\n"
    "            atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);\n"
    "        }\n"
    "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "        uint fcnt = tg_saved;\n"
    "        uint depth = 1u;\n"
    "        while (fcnt > 0u && depth < V) {\n"
    "            const uint nh = depth + 1u;\n"
    "            const uint flim = ((fcnt + nt - 1u) / nt) * nt;\n"
    "            for (uint idx = tid; idx < flim; idx += nt) {\n"
    "                uint q0 = 0u, q1 = 0u;\n"
    "                uint lcnt = 0u;\n"
    "                if (idx < fcnt) {\n"
    "                    const uint v = fa[idx];\n"
    "                    const uint a0 = head[v], a1 = head[v + 1u];\n"
    "                    for (uint a = a0; a < a1; a++) {\n"
    "                        if (res_cap[abase + a] == 0ul) continue;\n"
    "                        const uint u = res_to[a];\n"
    "                        uint expv = V;\n"
    "                        bool won = false;\n"
    "                        while (expv == V) {\n"
    "                            if (atomic_compare_exchange_weak_explicit(&hb[u], &expv, nh,\n"
    "                                    memory_order_relaxed, memory_order_relaxed)) {\n"
    "                                won = true; break;\n"
    "                            }\n"
    "                        }\n"
    "                        if (won) {\n"
    "                            hnb[u] = nh;\n"
    "                            if (lcnt == 0u) { q0 = u; lcnt = 1u; }\n"
    "                            else if (lcnt == 1u) { q1 = u; lcnt = 2u; }\n"
    "                            else {\n"
    "                                const uint pos = atomic_fetch_add_explicit(&tg_cnt, 1u, memory_order_relaxed);\n"
    "                                fb[pos] = u;\n"
    "                            }\n"
    "                        }\n"
    "                    }\n"
    "                }\n"
    "                const uint sg_sum = simd_sum(lcnt);\n"
    "                const uint sg_off = simd_prefix_exclusive_sum(lcnt);\n"
    "                uint base = 0u;\n"
    "                if (sgl == 0u && sg_sum > 0u) base = atomic_fetch_add_explicit(&tg_cnt, sg_sum, memory_order_relaxed);\n"
    "                base = simd_broadcast(base, 0u);\n"
    "                if (lcnt > 0u) fb[base + sg_off] = q0;\n"
    "                if (lcnt > 1u) fb[base + sg_off + 1u] = q1;\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
    "            if (tid == 0u) {\n"
    "                tg_saved = atomic_load_explicit(&tg_cnt, memory_order_relaxed);\n"
    "                atomic_store_explicit(&tg_cnt, 0u, memory_order_relaxed);\n"
    "            }\n"
    "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
    "            fcnt = tg_saved;\n"
    "            device uint *tmp = fa; fa = fb; fb = tmp;\n"
    "            depth++;\n"
    "        }\n"
    "        device uchar *cm = cut_out + vbase;\n"
    "        for (uint u = tid; u < V; u += nt) {\n"
    "            cm[u] = (atomic_load_explicit(&hb[u], memory_order_relaxed) < V) ? uchar(1u) : uchar(0u);\n"
    "        }\n"
    "        cut_ok = (fcnt == 0u);\n"
    "    }\n"
    "    if (tid == 0u) {\n"
    "        if (!phase_ok[0]) atomic_fetch_add_explicit(&ctl[5], 1u, memory_order_relaxed);\n"
    "        if (!phase_ok[1]) atomic_fetch_add_explicit(&ctl[6], 1u, memory_order_relaxed);\n"
    "        if (!cut_ok) atomic_fetch_add_explicit(&ctl[7], 1u, memory_order_relaxed);\n"
    "    }\n"
    "}\n"
    "\n"
    "kernel void mf_write_cut(device const uint *h [[buffer(0)]],\n"
    "                         device uchar *cut_out [[buffer(1)]],\n"
    "                         device const uint *st_buf [[buffer(2)]],\n"
    "                         device const uint *ctl [[buffer(3)]],\n"
    "                         constant MfP &P [[buffer(4)]],\n"
    "                         uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (P.pad0 != 0u && ctl[P.pad0] == 0u) return;\n"
    "    if (st_buf[0] != 0u || P.has_cut == 0u) return;\n"
    "    const ulong tot_v = (ulong)P.batch * (ulong)P.V;\n"
    "    if ((ulong)gid >= tot_v) return;\n"
    "    cut_out[gid] = (h[gid] < P.V) ? uchar(1u) : uchar(0u);\n"
    "}\n"
    "\n"
    "kernel void mf_finalize(device const uint *head [[buffer(0)]],\n"
    "                        device const uint *edge_to_arc [[buffer(1)]],\n"
    "                        device const uint *res_rev [[buffer(2)]],\n"
    "                        device const ulong *res_cap [[buffer(3)]],\n"
    "                        device const ulong *excess [[buffer(4)]],\n"
    "                        device const int *se_arr [[buffer(5)]],\n"
    "                        device const uint *has_cap [[buffer(6)]],\n"
    "                        device float *flow_out [[buffer(7)]],\n"
    "                        device float *mf_out [[buffer(8)]],\n"
    "                        device atomic_uint *st_buf [[buffer(9)]],\n"
    "                        device const uint *ctl [[buffer(10)]],\n"
    "                        constant MfP &P [[buffer(11)]],\n"
    "                        uint gid [[thread_position_in_grid]])\n"
    "{\n"
    "    if (P.pad0 != 0u && ctl[P.pad0] == 0u) return;\n"
    "    if (atomic_load_explicit(&st_buf[0], memory_order_relaxed) != 0u) return;\n"
    "    const ulong n_arcs = (ulong)head[P.V];\n"
    "    const ulong tot_e = (ulong)P.batch * (ulong)P.E;\n"
    "    if ((ulong)gid < tot_e) {\n"
    "        const uint b = uint((ulong)gid / P.E);\n"
    "        const uint e = uint((ulong)gid - (ulong)b * P.E);\n"
    "        if (has_cap[b] == 0u) {\n"
    "            flow_out[gid] = 0.0f;\n"
    "        } else {\n"
    "            const uint raw = edge_to_arc[e];\n"
    "            if ((raw & 0x80000000u) != 0u) {\n"
    "                flow_out[gid] = 0.0f;\n"
    "            } else {\n"
    "                const ulong fq = res_cap[(ulong)b * n_arcs + res_rev[raw]];\n"
    "                const float fv = q64_to_f32(fq, se_arr[b], P.q_shift);\n"
    "                flow_out[gid] = fv;\n"
    "                if (!isfinite(fv)) atomic_fetch_or_explicit(&st_buf[0], ST_NONFIN, memory_order_relaxed);\n"
    "            }\n"
    "        }\n"
    "    }\n"
    "    if (gid < P.batch) {\n"
    "        if (has_cap[gid] == 0u) {\n"
    "            mf_out[gid] = 0.0f;\n"
    "        } else {\n"
    "            const ulong mq = excess[(ulong)gid * P.V + P.sink];\n"
    "            const float mv = q64_to_f32(mq, se_arr[gid], P.q_shift);\n"
    "            mf_out[gid] = mv;\n"
    "            if (!isfinite(mv)) atomic_fetch_or_explicit(&st_buf[0], ST_NONFIN, memory_order_relaxed);\n"
    "        }\n"
    "    }\n"
    "}\n";
}

// ---------------------------------------------------------------------------
// Per-device pipeline cache (ARC-safe destructor cleanup)
// ---------------------------------------------------------------------------

enum {
    K_SUMMARY = 0,
    K_SB_SCAN_JH_BLK,
    K_SB_SCAN_JH_FIN,
    K_SB_SCALE_INIT,
    K_SB_STEP_MMA32,
    K_SB_STEP_MMA64,
    K_SB_STEP_MMA64_DIR,
    K_SB_STEP_MMA32X64,
    K_SB_FIN_DOT,
    K_SB_FINALIZE,
    K_PT_SCALE_JH,
    K_PT_INIT,
    K_PT_EPOCH_SIMD,
    K_PT_EPOCH_GLOBAL,
    K_PT_SWAP,
    K_PT_FINALIZE,
    K_TSP_SCAN,
    K_TSP_TG,
    K_TSP_GLOBAL,
    K_LAP_SIMD32,
    K_LAP_SIMD64,
    K_LAP_SIMD128,
    K_LAP_TG512,
    K_LAP_GLOBAL,
    K_SAT_PREP,
    K_SAT_SCAN,
    K_SAT_SCATTER,
    K_SAT_TG,
    K_SAT_GLOBAL,
    K_MF_ZERO,
    K_MF_VAL_RP,
    K_MF_VAL_EDGES,
    K_MF_SCAN_CAP,
    K_MF_SCAN_CAP_FIN,
    K_MF_SCAN_BLK,
    K_MF_SCAN_TOP,
    K_MF_SCAN_ADD,
    K_MF_BUILD_ARCS,
    K_MF_INIT_ARCS,
    K_MF_INIT_VERTS,
    K_MF_SAT_S,
    K_MF_APPLY_INIT,
    K_MF_GATE_MARK,
    K_MF_BFS_RESET,
    K_MF_BFS_SEED,
    K_MF_BFS_STEP,
    K_MF_BFS_SWAP,
    K_MF_BFS_CLAMP,
    K_MF_REBUILD_ACT,
    K_MF_PREP_ACT_IND,
    K_MF_PUSH,
    K_MF_RELABEL,
    K_MF_APPLY,
    K_MF_SWAP_ACT,
    K_MF_SOLVE_TG,
    K_MF_WRITE_CUT,
    K_MF_FINALIZE,
    K_COUNT
};

static const char *const k_comb_names[K_COUNT] = {
    "comb_summary",     "sb_scan_jh_blk",   "sb_scan_jh_fin",   "sb_scale_init",
    "sb_step_mma32",    "sb_step_mma64",    "sb_step_mma64_dir","sb_step_mma32x64",
    "sb_fin_dot",       "sb_finalize",      "pt_scale_jh",      "pt_init",
    "pt_epoch_simd",    "pt_epoch_global",  "pt_swap",          "pt_finalize",
    "tsp_scan_geom",    "tsp_solve_tg",     "tsp_solve_global", "lap_simd32",
    "lap_simd64",       "lap_simd128",      "lap_tg512",        "lap_global",
    "sat_prep_clauses", "sat_occ_scan",     "sat_occ_scatter",  "sat_solve_tg",
    "sat_solve_global", "mf_zero_u32",      "mf_val_rp",        "mf_val_edges",
    "mf_scan_cap",      "mf_scan_cap_fin",  "mf_scan_blk",      "mf_scan_top",
    "mf_scan_add",      "mf_build_arcs",    "mf_init_arcs",     "mf_init_verts",
    "mf_saturate_s",    "mf_apply_init",    "mf_gate_mark",     "mf_bfs_reset",
    "mf_bfs_seed",      "mf_bfs_step",      "mf_bfs_swap",      "mf_bfs_clamp",
    "mf_rebuild_active","mf_prep_act_ind",  "mf_push",          "mf_relabel",
    "mf_apply",         "mf_swap_act",      "mf_solve_tg",      "mf_write_cut",
    "mf_finalize"};

typedef struct comb_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
} comb_gpu_cache;

static pthread_mutex_t g_comb_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static comb_gpu_cache *g_comb_caches[8];
static size_t g_comb_cache_count = 0u;

static void free_comb_cache(comb_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    c->dev = nil;
    free(c);
}

static __attribute__((destructor)) void gpu_comb_cache_cleanup(void)
{
    pthread_mutex_lock(&g_comb_cache_lock);
    for (size_t i = 0u; i < g_comb_cache_count; i++) {
        free_comb_cache(g_comb_caches[i]);
        g_comb_caches[i] = NULL;
    }
    g_comb_cache_count = 0u;
    pthread_mutex_unlock(&g_comb_cache_lock);
}

static comb_gpu_cache *get_or_build_cache(id<MTLDevice> dev, char *msg,
                                          size_t msz)
{
    pthread_mutex_lock(&g_comb_cache_lock);
    for (size_t i = 0u; i < g_comb_cache_count; i++) {
        if (g_comb_caches[i] != NULL && g_comb_caches[i]->dev == dev) {
            comb_gpu_cache *hit = g_comb_caches[i];
            pthread_mutex_unlock(&g_comb_cache_lock);
            return hit;
        }
    }
    if (g_comb_cache_count >= 8u) {
        set_msg(msg, msz, "too many Metal devices for comb shader cache");
        pthread_mutex_unlock(&g_comb_cache_lock);
        return NULL;
    }
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSString *src = [NSString stringWithFormat:@"%@%@%@%@", comb_msl_common(),
                                               comb_msl_sb_pt(),
                                               comb_msl_tsp_lap(),
                                               comb_msl_sat_mf()];
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        if (msg != NULL && msz > 0u) {
            snprintf(msg, msz, "Metal shader compile failed: %s",
                     err ? err.localizedDescription.UTF8String : "unknown");
        }
        pthread_mutex_unlock(&g_comb_cache_lock);
        return NULL;
    }
    comb_gpu_cache *c = (comb_gpu_cache *)calloc(1u, sizeof *c);
    if (c == NULL) {
        set_msg(msg, msz, "out of memory for comb shader cache");
        pthread_mutex_unlock(&g_comb_cache_lock);
        return NULL;
    }
    c->dev = dev;
    c->lib = lib;
    for (int i = 0; i < K_COUNT; i++) {
        id<MTLFunction> fn = [lib newFunctionWithName:@(k_comb_names[i])];
        id<MTLComputePipelineState> pso = nil;
        if (fn != nil) {
            pso = [dev newComputePipelineStateWithFunction:fn error:&err];
        }
        if (pso == nil) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s unavailable", k_comb_names[i]);
            }
            free_comb_cache(c);
            pthread_mutex_unlock(&g_comb_cache_lock);
            return NULL;
        }
        if (i != K_SUMMARY && i != K_SB_SCAN_JH_BLK && i != K_SB_SCAN_JH_FIN &&
            i != K_SB_SCALE_INIT && i != K_SB_FIN_DOT && i != K_SB_FINALIZE &&
            i != K_PT_SCALE_JH && i != K_PT_INIT && i != K_PT_EPOCH_GLOBAL &&
            i != K_PT_SWAP && i != K_PT_FINALIZE && i != K_TSP_SCAN &&
            i != K_TSP_TG && i != K_TSP_GLOBAL && i != K_SAT_PREP &&
            i != K_SAT_SCAN && i != K_SAT_SCATTER && i != K_MF_ZERO &&
            i != K_MF_VAL_RP && i != K_MF_SCAN_CAP && i != K_MF_SCAN_CAP_FIN &&
            i != K_MF_SCAN_BLK && i != K_MF_SCAN_TOP && i != K_MF_SCAN_ADD &&
            i != K_MF_INIT_ARCS && i != K_MF_INIT_VERTS && i != K_MF_SAT_S &&
            i != K_MF_APPLY_INIT && i != K_MF_GATE_MARK && i != K_MF_BFS_RESET &&
            i != K_MF_BFS_SWAP && i != K_MF_BFS_CLAMP &&
            i != K_MF_PREP_ACT_IND && i != K_MF_RELABEL && i != K_MF_SWAP_ACT &&
            i != K_MF_WRITE_CUT && i != K_MF_FINALIZE &&
            pso.threadExecutionWidth != 32u) {
            if (msg != NULL && msz > 0u) {
                snprintf(msg, msz, "pipeline %s requires 32-wide simdgroups",
                         k_comb_names[i]);
            }
            free_comb_cache(c);
            pthread_mutex_unlock(&g_comb_cache_lock);
            return NULL;
        }
        c->pso[i] = pso;
    }
    g_comb_caches[g_comb_cache_count++] = c;
    pthread_mutex_unlock(&g_comb_cache_lock);
    return c;
}

// ---------------------------------------------------------------------------
// Per-slot MTLSharedEvent scratch pool (zero addCompletedHandler)
// ---------------------------------------------------------------------------

enum {
    SC_P_0 = 0,
    SC_P_1,
    SC_P_2,
    SC_P_3,
    SC_P_4,
    SC_P_5,
    SC_P_6,
    SC_P_7,
    SC_P_8,
    SC_P_9,
    SC_P_10,
    SC_P_11,
    SC_P_12,
    SC_P_13,
    SC_P_14,
    SC_P_15,
    SC_P_16,
    SC_P_17,
    SC_P_18,
    SC_P_CNT
};

enum {
    SC_S_META_I = 0, // 64 bytes: status flags, scale_exp, etc.
    SC_S_META_F,     // 64 bytes: c0_s, etc.
    SC_S_SUMMARY,    // 64 bytes: summary_out
    SC_S_CTL,        // 64 bytes: maxflow ctl counters
    SC_S_AUX,        // flexible shared aux (betas, etc.)
    SC_S_DUMMY,      // 64 bytes dummy binding for optional nil buffers
    SC_S_CNT
};

@interface BmCombScratch : NSObject {
@public
    id<MTLBuffer> _priv[SC_P_CNT];
    id<MTLBuffer> _sh[SC_S_CNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic) uint64_t doneSig;
@end

@implementation BmCombScratch
@end

#define COMB_MAX_SCRATCH_TOTAL ((uint64_t)4u << 30)

static inline int scratch_add(uint64_t *tot, uint64_t bytes)
{
    if (bytes < 64ull) bytes = 64ull;
    if (bytes > (uint64_t)UINT32_MAX || *tot > COMB_MAX_SCRATCH_TOTAL - bytes) {
        return 0;
    }
    *tot += bytes;
    return 1;
}

static id<MTLBuffer> ensure_priv(BmCombScratch *sc, id<MTLDevice> dev, int idx,
                                 uint64_t bytes)
{
    if (bytes < 64ull) bytes = 64ull;
    if (bytes > (uint64_t)UINT32_MAX) return nil;
    if (sc->_priv[idx] != nil && sc->_priv[idx].length >= bytes) {
        return sc->_priv[idx];
    }
    sc->_priv[idx] = nil;
    sc->_priv[idx] = [dev newBufferWithLength:(NSUInteger)bytes
                                      options:MTLResourceStorageModePrivate];
    return sc->_priv[idx];
}

static id<MTLBuffer> ensure_sh(BmCombScratch *sc, id<MTLDevice> dev, int idx,
                               uint64_t bytes)
{
    if (bytes < 64ull) bytes = 64ull;
    if (bytes > (uint64_t)UINT32_MAX) return nil;
    if (sc->_sh[idx] != nil && sc->_sh[idx].length >= bytes) {
        return sc->_sh[idx];
    }
    sc->_sh[idx] = nil;
    sc->_sh[idx] = [dev newBufferWithLength:(NSUInteger)bytes
                                    options:MTLResourceStorageModeShared];
    return sc->_sh[idx];
}

@interface BmCombScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmCombScratch *> *_slots;
}
- (BmCombScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmCombScratch *)sc;
@end

@implementation BmCombScratchPool
- (instancetype)init
{
    self = [super init];
    if (self != nil) {
        pthread_mutex_init(&_lock, NULL);
        _slots = [[NSMutableArray alloc] initWithCapacity:16u];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmCombScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    BmCombScratch *sc = nil;
    pthread_mutex_lock(&_lock);
    for (NSUInteger i = _slots.count; i > 0u; i--) {
        BmCombScratch *cand = _slots[i - 1u];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            sc = cand;
            [_slots removeObjectAtIndex:i - 1u];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (sc == nil) {
        sc = [[BmCombScratch alloc] init];
        sc.doneEvent = [dev newSharedEvent];
        sc.doneSig = 0ull;
        if (sc.doneEvent == nil) return nil;
    }
    return sc;
}
- (void)recycle:(BmCombScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_slots.count < 16u) [_slots addObject:sc];
    pthread_mutex_unlock(&_lock);
}
@end

// ---------------------------------------------------------------------------
// Handle & warm-clock EMA HETERO calibration tracker
// ---------------------------------------------------------------------------

typedef struct comb_hetero_tr {
    uint64_t key;
    double gpu_frac;
    double gpu_rate;
    double cpu_rate;
    double gpu_oh_ns;
    double cpu_alone_ns;
    double split_wall_ns;
    uint32_t calls;
    uint32_t probe_shift;
    uint32_t next_probe_call;
    int cpu_only;
} comb_hetero_tr;

struct bm_gpu_comb {
    bm_comb_mode mode;
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    id<MTLSharedEvent> event;
    uint64_t signal;
    comb_gpu_cache *cache;
    BmCombScratch *sync_sc;
    BmCombScratchPool *enc_pool;
    float user_split_frac;
    comb_hetero_tr hetero[COP_COUNT];
    pthread_mutex_t lock;
};

static pthread_mutex_t g_comb_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static comb_gpu_cache *lazy_cache_build(bm_gpu_comb *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    comb_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_comb_build_lock);
    if (c->cache == NULL) {
        comb_gpu_cache *built = get_or_build_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    comb_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_comb_build_lock);
    return out;
}

static comb_gpu_cache *lazy_cache_get(const bm_gpu_comb *ctx_in)
{
    return lazy_cache_build((bm_gpu_comb *)ctx_in, NULL, 0u);
}

static uint64_t choose_gpu_items(uint64_t items, double frac, uint64_t step)
{
    if (step == 0ull || items <= step || frac <= 0.0) return 0ull;
    const uint64_t max_g = ((items - 1ull) / step) * step;
    if (max_g < step) return 0ull;
    double want = frac * (double)items;
    uint64_t g = (uint64_t)floor(want / (double)step + 0.5) * step;
    if (g < step) g = step;
    if (g > max_g) g = max_g;
    return g;
}

static void hetero_reset_if_key(comb_hetero_tr *tr, uint64_t key)
{
    if (tr->key != key) {
        memset(tr, 0, sizeof *tr);
        tr->key = key;
        tr->gpu_frac = COMB_HETERO_INIT_FRAC;
    }
}

static uint64_t choose_gpu_items_or_full(bm_gpu_comb *ctx, uint32_t op,
                                         uint64_t key, uint64_t items,
                                         double work, double frac,
                                         uint64_t step)
{
    if (ctx->user_split_frac > 0.0f) return choose_gpu_items(items, frac, step);
    if (step == 0ull || items <= step || frac <= 0.0) return 0ull;
    comb_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->calls >= COMB_HETERO_CAL_CALLS &&
        (tr->calls & (COMB_HETERO_RECAL_CALLS - 1u)) != 0u &&
        tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double best_t = work / tr->cpu_rate;
        uint64_t best_g = 0ull;
        const double g_full = work / tr->gpu_rate + tr->gpu_oh_ns;
        if (g_full < best_t) {
            best_t = g_full;
            best_g = items;
        }
        for (uint64_t g = step; g < items; g += step) {
            const double fg = (double)g / (double)items;
            const double tg = (work * fg) / tr->gpu_rate + tr->gpu_oh_ns;
            const double tc = (work * (1.0 - fg)) / tr->cpu_rate;
            const double tw = tg > tc ? tg : tc;
            if (tw < best_t) {
                best_t = tw;
                best_g = g;
            }
        }
        return best_g;
    }
    return choose_gpu_items(items, frac, step);
}

static int hetero_want_cal_wait(bm_gpu_comb *ctx, uint32_t op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) return 0;
    comb_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->calls < COMB_HETERO_CAL_CALLS) return 1;
    if ((tr->calls & (COMB_HETERO_RECAL_CALLS - 1u)) == 0u) return 1;
    return 0;
}

static int hetero_alone_probe_due(bm_gpu_comb *ctx, uint32_t op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) return 0;
    comb_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->calls < COMB_HETERO_CAL_CALLS) return 0;
    if ((tr->calls & (COMB_HETERO_RECAL_CALLS - 1u)) == 32u) {
        if (tr->cpu_alone_ns <= 0.0 ||
            tr->split_wall_ns > tr->cpu_alone_ns * COMB_HETERO_CLEAR_WIN) {
            return 1;
        }
    }
    return 0;
}

static double hetero_choose_frac(bm_gpu_comb *ctx, uint32_t op, uint64_t key)
{
    if (ctx->user_split_frac > 0.0f) return (double)ctx->user_split_frac;
    comb_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    if (tr->cpu_only) {
        if (tr->calls >= tr->next_probe_call) {
            return tr->gpu_frac > COMB_HETERO_MIN_FRAC ? tr->gpu_frac
                                                       : COMB_HETERO_INIT_FRAC;
        }
        return 0.0;
    }
    return tr->gpu_frac;
}

static void hetero_record_cpu_only(bm_gpu_comb *ctx, uint32_t op, uint64_t key,
                                   double work, uint64_t cpu_ns)
{
    if (ctx->user_split_frac > 0.0f) return;
    comb_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    const double t = (double)(cpu_ns > 0ull ? cpu_ns : 1ull);
    tr->cpu_alone_ns =
        tr->cpu_alone_ns <= 0.0 ? t : (0.5 * tr->cpu_alone_ns + 0.5 * t);
    tr->cpu_rate = work / tr->cpu_alone_ns;
    tr->calls++;
}

static void hetero_record_split(bm_gpu_comb *ctx, uint32_t op, uint64_t key,
                                double work, uint64_t split, uint64_t items,
                                uint64_t gpu_ns, uint64_t cpu_ns,
                                uint64_t wall_ns, int has_gpu_ts)
{
    if (ctx->user_split_frac > 0.0f) return;
    comb_hetero_tr *tr = &ctx->hetero[op];
    hetero_reset_if_key(tr, key);
    const double f_used = (double)split / (double)items;
    const double w_g = work * f_used;
    const double w_c = work * (1.0 - f_used);
    const double c_t = (double)(cpu_ns > 0ull ? cpu_ns : 1ull);
    const double w_t = (double)(wall_ns > 0ull ? wall_ns : 1ull);
    const double cr_new = w_c / c_t;
    tr->cpu_rate =
        tr->cpu_rate <= 0.0
            ? cr_new
            : ((cr_new > tr->cpu_rate * COMB_HETERO_SNAP_RATIO ||
                tr->cpu_rate > cr_new * COMB_HETERO_SNAP_RATIO)
                   ? cr_new
                   : (1.0 - COMB_HETERO_RATE_WEIGHT) * tr->cpu_rate +
                         COMB_HETERO_RATE_WEIGHT * cr_new);
    tr->split_wall_ns =
        tr->split_wall_ns <= 0.0 ? w_t : (0.5 * tr->split_wall_ns + 0.5 * w_t);

    if (has_gpu_ts && gpu_ns > 0ull) {
        const double gr_new = w_g / (double)gpu_ns;
        tr->gpu_rate =
            tr->gpu_rate <= 0.0
                ? gr_new
                : ((gr_new > tr->gpu_rate * COMB_HETERO_SNAP_RATIO ||
                    tr->gpu_rate > gr_new * COMB_HETERO_SNAP_RATIO)
                       ? gr_new
                       : (1.0 - COMB_HETERO_RATE_WEIGHT) * tr->gpu_rate +
                             COMB_HETERO_RATE_WEIGHT * gr_new);
        if (w_t > c_t + 5e4 && w_t > (double)gpu_ns) {
            double oh = w_t - (double)gpu_ns;
            if (oh > (double)COMB_HETERO_OH_CAP_NS) oh = (double)COMB_HETERO_OH_CAP_NS;
            tr->gpu_oh_ns = tr->gpu_oh_ns <= 0.0 ? oh : (0.5 * tr->gpu_oh_ns + 0.5 * oh);
        }
    }

    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        const double num = work / tr->cpu_rate - tr->gpu_oh_ns;
        const double den = work * (1.0 / tr->gpu_rate + 1.0 / tr->cpu_rate);
        double nf = den > 0.0 ? num / den : COMB_HETERO_INIT_FRAC;
        if (nf < COMB_HETERO_MIN_FRAC) {
            tr->cpu_only = 1;
            if (tr->probe_shift < COMB_HETERO_PROBE_SHIFT_MAX) tr->probe_shift++;
            tr->next_probe_call =
                tr->calls + (COMB_HETERO_RECAL_CALLS << tr->probe_shift);
        } else {
            if (nf > COMB_HETERO_MAX_FRAC) nf = COMB_HETERO_MAX_FRAC;
            if (fabs(nf - tr->gpu_frac) > COMB_HETERO_HYSTERESIS) {
                tr->gpu_frac = nf;
            }
            if (tr->cpu_alone_ns > 0.0 &&
                w_t > tr->cpu_alone_ns * COMB_HETERO_WALL_CREEP) {
                tr->cpu_only = 1;
                if (tr->probe_shift < COMB_HETERO_PROBE_SHIFT_MAX) tr->probe_shift++;
                tr->next_probe_call =
                    tr->calls + (COMB_HETERO_RECAL_CALLS << tr->probe_shift);
            } else {
                tr->cpu_only = 0;
                tr->probe_shift = 0u;
            }
        }
    }
    tr->calls++;
}

bm_status bm_gpu_comb_create(void *device, void *queue, bm_comb_mode mode,
                             bm_gpu_comb **out, char *message,
                             size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_comb_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev != nil && q != nil && q.device != dev) {
            set_msg(message, message_size, "command queue device mismatch");
            return BM_ERR_ARG;
        }
        if (dev == nil) {
            dev = q != nil ? q.device : MTLCreateSystemDefaultDevice();
        }
        if (dev == nil) {
            set_msg(message, message_size, "no Metal device available");
            return BM_ERR_METAL;
        }
        if (q == nil) q = [dev newCommandQueue];
        if (q == nil) {
            set_msg(message, message_size, "Metal refused a command queue");
            return BM_ERR_METAL;
        }
        id<MTLSharedEvent> ev = [dev newSharedEvent];
        BmCombScratch *sc = [[BmCombScratch alloc] init];
        BmCombScratchPool *pool = [[BmCombScratchPool alloc] init];
        if (ev == nil || sc == nil || pool == nil) {
            set_msg(message, message_size, "failed to allocate Metal scratch");
            return BM_ERR_METAL;
        }
        sc.doneEvent = [dev newSharedEvent];
        if (sc.doneEvent == nil) {
            set_msg(message, message_size, "failed to allocate scratch event");
            return BM_ERR_METAL;
        }
        bm_gpu_comb *ctx = (bm_gpu_comb *)calloc(1u, sizeof *ctx);
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory");
            return BM_ERR_MEMORY;
        }
        ctx->mode = mode;
        ctx->dev = dev;
        ctx->queue = q;
        ctx->event = ev;
        ctx->sync_sc = sc;
        ctx->enc_pool = pool;
        pthread_mutex_init(&ctx->lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_COMB_CPU && mode != BM_COMB_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_comb_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_comb_free(bm_gpu_comb *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->lock);
        ctx->enc_pool = nil;
        ctx->sync_sc = nil;
        ctx->event = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_comb_set_split(bm_gpu_comb *ctx, float gpu_frac)
{
    if (ctx == NULL || !isfinite(gpu_frac) || gpu_frac < 0.0f ||
        gpu_frac >= 1.0f) {
        return BM_ERR_ARG;
    }
    pthread_mutex_lock(&ctx->lock);
    ctx->user_split_frac = gpu_frac;
    if (gpu_frac == 0.0f) memset(ctx->hetero, 0, sizeof ctx->hetero);
    pthread_mutex_unlock(&ctx->lock);
    return BM_OK;
}

static bm_status wait_event_spin(bm_gpu_comb *ctx, uint64_t sig)
{
    const uint64_t deadline = bm_cpu_now_ns() + COMB_SPIN_TIMEOUT_NS;
    while (ctx->event.signaledValue < sig) {
        if (bm_cpu_now_ns() >= deadline) return BM_ERR_GPU;
        __asm__ volatile("yield");
    }
    return BM_OK;
}

static bm_status commit_and_wait_locked(bm_gpu_comb *ctx, id<MTLCommandBuffer> cb,
                                        int need_ts, double *gpu_ns_out)
{
    if (need_ts) {
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) return BM_ERR_GPU;
        if (gpu_ns_out != NULL) {
            const CFTimeInterval gs = cb.GPUStartTime, ge = cb.GPUEndTime;
            *gpu_ns_out = (ge > gs && gs > 0.0) ? (ge - gs) * 1e9 : 0.0;
        }
        return BM_OK;
    }
    const uint64_t sig = ++ctx->signal;
    [cb encodeSignalEvent:ctx->event value:sig];
    [cb commit];
    bm_status st = wait_event_spin(ctx, sig);
    if (st != BM_OK) {
        [cb waitUntilCompleted];
        return BM_ERR_GPU;
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static void encode_summary(id<MTLComputeCommandEncoder> enc, comb_gpu_cache *c,
                           id<MTLBuffer> dummy, id<MTLBuffer> vals_f,
                           size_t vf_off, id<MTLBuffer> vals_u, size_t vu_off,
                           id<MTLBuffer> vecs, size_t vec_off,
                           id<MTLBuffer> best_vec, size_t bv_off,
                           id<MTLBuffer> best_val_f, size_t bvf_off,
                           id<MTLBuffer> best_val_u, size_t bvu_off,
                           id<MTLBuffer> sum_out, size_t sum_off,
                           id<MTLBuffer> st_buf, comb_sum_p sp)
{
    [enc setComputePipelineState:c->pso[K_SUMMARY]];
    [enc setBuffer:(vals_f != nil ? vals_f : dummy)
            offset:(vals_f != nil ? vf_off : 0u)
           atIndex:0];
    [enc setBuffer:(vals_u != nil ? vals_u : dummy)
            offset:(vals_u != nil ? vu_off : 0u)
           atIndex:1];
    [enc setBuffer:(vecs != nil ? vecs : dummy)
            offset:(vecs != nil ? vec_off : 0u)
           atIndex:2];
    [enc setBuffer:(best_vec != nil ? best_vec : dummy)
            offset:(best_vec != nil ? bv_off : 0u)
           atIndex:3];
    [enc setBuffer:(best_val_f != nil ? best_val_f : dummy)
            offset:(best_val_f != nil ? bvf_off : 0u)
           atIndex:4];
    [enc setBuffer:(best_val_u != nil ? best_val_u : dummy)
            offset:(best_val_u != nil ? bvu_off : 0u)
           atIndex:5];
    [enc setBuffer:(sum_out != nil ? sum_out : dummy)
            offset:(sum_out != nil ? sum_off : 0u)
           atIndex:6];
    [enc setBuffer:st_buf offset:0u atIndex:7];
    [enc setBytes:&sp length:sizeof sp atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
}

// ---------------------------------------------------------------------------
// 1. Simulated Bifurcation GPU / _encode / HETERO
// ---------------------------------------------------------------------------

typedef struct sb_prep_s {
    id<MTLBuffer> j_s, h_s, x0, x1, y, scan_blk, meta_i, meta_f, dummy;
} sb_prep_s;

static bm_status sb_prep(id<MTLDevice> dev, BmCombScratch *sc, uint32_t n,
                         uint32_t r, int has_h, sb_prep_s *out)
{
    const uint64_t j_bytes = (uint64_t)n * (uint64_t)n * 4ull;
    const uint64_t h_bytes = has_h ? (uint64_t)n * 4ull : 64ull;
    const uint64_t nr_bytes = (uint64_t)n * (uint64_t)r * 4ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, j_bytes) || !scratch_add(&tot, h_bytes) ||
        !scratch_add(&tot, nr_bytes) || !scratch_add(&tot, nr_bytes) ||
        !scratch_add(&tot, nr_bytes) || !scratch_add(&tot, 256ull * 16ull) ||
        !scratch_add(&tot, 192ull)) {
        return BM_ERR_MEMORY;
    }
    out->j_s = ensure_priv(sc, dev, SC_P_0, j_bytes);
    out->h_s = ensure_priv(sc, dev, SC_P_1, h_bytes);
    out->x0 = ensure_priv(sc, dev, SC_P_2, nr_bytes);
    out->x1 = ensure_priv(sc, dev, SC_P_3, nr_bytes);
    out->y = ensure_priv(sc, dev, SC_P_4, nr_bytes);
    out->scan_blk = ensure_priv(sc, dev, SC_P_5, 256ull * 16ull);
    out->meta_i = ensure_sh(sc, dev, SC_S_META_I, 64ull);
    out->meta_f = ensure_sh(sc, dev, SC_S_META_F, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    if (out->j_s == nil || out->h_s == nil || out->x0 == nil ||
        out->x1 == nil || out->y == nil || out->scan_blk == nil ||
        out->meta_i == nil || out->meta_f == nil || out->dummy == nil) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static void encode_sb_scan_jh(id<MTLComputeCommandEncoder> enc,
                              comb_gpu_cache *c, id<MTLBuffer> scan_blk,
                              id<MTLBuffer> meta_i, id<MTLBuffer> meta_f,
                              id<MTLBuffer> dummy, id<MTLBuffer> j_buf,
                              size_t j_off, id<MTLBuffer> h_buf, size_t h_off,
                              const comb_sb_p *sbp)
{
    uint32_t n_blk = sbp->n < 256u ? sbp->n : 256u;
    if (n_blk == 0u) n_blk = 1u;
    [enc setComputePipelineState:c->pso[K_SB_SCAN_JH_BLK]];
    [enc setBuffer:j_buf offset:j_off atIndex:0];
    [enc setBuffer:(h_buf != nil ? h_buf : dummy)
            offset:(h_buf != nil ? h_off : 0u)
           atIndex:1];
    [enc setBuffer:scan_blk offset:0u atIndex:2];
    [enc setBytes:sbp length:sizeof *sbp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(n_blk, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_SB_SCAN_JH_FIN]];
    [enc setBuffer:scan_blk offset:0u atIndex:0];
    [enc setBuffer:meta_i offset:0u atIndex:1];
    [enc setBuffer:meta_f offset:0u atIndex:2];
    [enc setBytes:sbp length:sizeof *sbp atIndex:3];
    [enc setBytes:&n_blk length:sizeof n_blk atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

static void sb_encode_body(id<MTLComputeCommandEncoder> enc, comb_gpu_cache *c,
                           const sb_prep_s *pr, const bm_comb_sb_desc *desc,
                           uint32_t r_cnt, uint32_t r_base, id<MTLBuffer> j_buf,
                           size_t j_off, id<MTLBuffer> h_buf, size_t h_off,
                           id<MTLBuffer> sp_buf, size_t sp_off,
                           id<MTLBuffer> en_buf, size_t en_off,
                           id<MTLBuffer> bsp_buf, size_t bsp_off,
                           id<MTLBuffer> ben_buf, size_t ben_off,
                           id<MTLBuffer> sum_buf, size_t sum_off)
{
    const uint32_t n = desc->n;
    const float dt = desc->dt > 0.0f ? desc->dt : 1.0f;
    const float a0 = desc->a0 > 0.0f ? desc->a0 : 1.0f;
    comb_sb_p p = {n,
                   r_cnt,
                   r_base,
                   desc->steps,
                   desc->variant,
                   h_buf != nil ? 1u : 0u,
                   dt,
                   a0,
                   desc->c0,
                   a0,
                   (uint32_t)(desc->seed & 0xFFFFFFFFull),
                   (uint32_t)(desc->seed >> 32)};

    // 1. Multi-TG scan of J and h for finiteness, max_abs, scale_exp, and auto c0.
    encode_sb_scan_jh(enc, c, pr->scan_blk, pr->meta_i, pr->meta_f, pr->dummy,
                      j_buf, j_off, h_buf, h_off, &p);

    // 2. Power-of-2 scale J, h (skipped when se==0) and Philox-initialize X, Y.
    [enc setComputePipelineState:c->pso[K_SB_SCALE_INIT]];
    [enc setBuffer:j_buf offset:j_off atIndex:0];
    [enc setBuffer:(h_buf != nil ? h_buf : pr->dummy)
            offset:(h_buf != nil ? h_off : 0u)
           atIndex:1];
    [enc setBuffer:pr->j_s offset:0u atIndex:2];
    [enc setBuffer:pr->h_s offset:0u atIndex:3];
    [enc setBuffer:pr->x0 offset:0u atIndex:4];
    [enc setBuffer:pr->y offset:0u atIndex:5];
    [enc setBuffer:pr->meta_i offset:0u atIndex:6];
    [enc setBytes:&p length:sizeof p atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    // 3. T symplectic Euler steps with fused simdgroup_float8x8 GEMM + walls.
    const int use_32x64 = ((n & 31u) == 0u && (r_cnt & 3u) == 0u && n >= 64u &&
                           r_cnt >= 16u);
    const int use_dir = (!use_32x64 && desc->variant == BM_COMB_SB_BALLISTIC &&
                         (n & 7u) == 0u && (r_cnt & 7u) == 0u && n >= 64u &&
                         r_cnt >= 32u);
    const int use64 = (!use_32x64 && !use_dir && n >= 512u && r_cnt >= 32u);
    const int kidx = use_32x64 ? K_SB_STEP_MMA32X64
                               : (use_dir ? K_SB_STEP_MMA64_DIR
                                          : (use64 ? K_SB_STEP_MMA64
                                                   : K_SB_STEP_MMA32));
    [enc setComputePipelineState:c->pso[kidx]];
    const uint32_t bm = (use_dir || use64) ? 64u : 32u;
    const uint32_t bn = (use_32x64 || use_dir) ? 64u : 32u;
    const MTLSize grid =
        MTLSizeMake(div_up_u32(r_cnt, bn), div_up_u32(n, bm), 1u);
    const MTLSize tg = MTLSizeMake(128u, 1u, 1u);
    [enc setBuffer:j_buf offset:j_off atIndex:0];
    [enc setBuffer:(h_buf != nil ? h_buf : pr->dummy)
            offset:(h_buf != nil ? h_off : 0u)
           atIndex:1];
    [enc setBuffer:pr->j_s offset:0u atIndex:2];
    [enc setBuffer:pr->h_s offset:0u atIndex:3];
    [enc setBuffer:pr->y offset:0u atIndex:6];
    [enc setBuffer:pr->meta_i offset:0u atIndex:7];
    [enc setBuffer:pr->meta_f offset:0u atIndex:8];

    id<MTLBuffer> x_in = pr->x0, x_out = pr->x1;
    for (uint32_t t = 0u; t < desc->steps; t++) {
        p.a_diff = a0 * (1.0f - (float)t / (float)desc->steps);
        [enc setBuffer:x_in offset:0u atIndex:4];
        [enc setBuffer:x_out offset:0u atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:9];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];
        id<MTLBuffer> tmp = x_in;
        x_in = x_out;
        x_out = tmp;
    }

    // 4. Finalize spins {-1, +1} and exact energies.
    if (use_32x64 && n >= 128u) {
        comb_sb_p pf = p;
        pf.variant = 2u;
        [enc setBuffer:x_in offset:0u atIndex:4];
        [enc setBuffer:x_out offset:0u atIndex:5];
        [enc setBytes:&pf length:sizeof pf atIndex:9];
        [enc dispatchThreadgroups:grid threadsPerThreadgroup:tg];

        [enc setComputePipelineState:c->pso[K_SB_FIN_DOT]];
        [enc setBuffer:(h_buf != nil ? h_buf : pr->dummy)
                offset:(h_buf != nil ? h_off : 0u)
               atIndex:0];
        [enc setBuffer:pr->h_s offset:0u atIndex:1];
        [enc setBuffer:x_out offset:0u atIndex:2];
        [enc setBuffer:pr->y offset:0u atIndex:3];
        [enc setBuffer:sp_buf offset:sp_off atIndex:4];
        [enc setBuffer:en_buf offset:en_off atIndex:5];
        [enc setBuffer:pr->meta_i offset:0u atIndex:6];
        [enc setBytes:&p length:sizeof p atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(r_cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_SB_FINALIZE]];
        [enc setBuffer:j_buf offset:j_off atIndex:0];
        [enc setBuffer:(h_buf != nil ? h_buf : pr->dummy)
                offset:(h_buf != nil ? h_off : 0u)
               atIndex:1];
        [enc setBuffer:pr->j_s offset:0u atIndex:2];
        [enc setBuffer:pr->h_s offset:0u atIndex:3];
        [enc setBuffer:x_in offset:0u atIndex:4];
        [enc setBuffer:sp_buf offset:sp_off atIndex:5];
        [enc setBuffer:en_buf offset:en_off atIndex:6];
        [enc setBuffer:pr->meta_i offset:0u atIndex:7];
        [enc setBytes:&p length:sizeof p atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(r_cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
    }

    // 5. Optional best replica + scaled summary.
    if (bsp_buf != nil || ben_buf != nil || sum_buf != nil) {
        comb_sum_p sp = {r_cnt,
                         n,
                         0u,
                         bsp_buf != nil ? 1u : 0u,
                         ben_buf != nil ? 1u : 0u,
                         sum_buf != nil ? 1u : 0u,
                         0u,
                         0u};
        encode_summary(enc, c, pr->dummy, en_buf, en_off, nil, 0u, sp_buf,
                       sp_off, bsp_buf, bsp_off, ben_buf, ben_off, nil, 0u,
                       sum_buf, sum_off, pr->meta_i, sp);
    }
}

bm_status bm_gpu_comb_sb_f32_encode(
    bm_gpu_comb *ctx, void *cb_ptr, const bm_comb_sb_desc *desc, void *J_ptr,
    size_t J_off, void *h_ptr, size_t h_off, void *sp_ptr, size_t sp_off,
    void *en_ptr, size_t en_off, void *bsp_ptr, size_t bsp_off, void *ben_ptr,
    size_t ben_off, void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || J_ptr == NULL ||
        sp_ptr == NULL || en_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_sb_desc_check(desc);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> j_buf = (__bridge id<MTLBuffer>)J_ptr;
        id<MTLBuffer> h_buf = (__bridge id<MTLBuffer>)h_ptr;
        id<MTLBuffer> sp_buf = (__bridge id<MTLBuffer>)sp_ptr;
        id<MTLBuffer> en_buf = (__bridge id<MTLBuffer>)en_ptr;
        id<MTLBuffer> bsp_buf = (__bridge id<MTLBuffer>)bsp_ptr;
        id<MTLBuffer> ben_buf = (__bridge id<MTLBuffer>)ben_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t j_b = (uint64_t)desc->n * desc->n * 4ull;
        const uint64_t h_b = (uint64_t)desc->n * 4ull;
        const uint64_t sp_b = (uint64_t)desc->replicas * desc->n;
        const uint64_t en_b = (uint64_t)desc->replicas * 4ull;
        if (!check_range(j_buf, ctx->dev, J_off, j_b) ||
            (h_buf != nil && !check_range(h_buf, ctx->dev, h_off, h_b)) ||
            !check_range(sp_buf, ctx->dev, sp_off, sp_b) ||
            !check_range(en_buf, ctx->dev, en_off, en_b) ||
            (bsp_buf != nil && !check_range(bsp_buf, ctx->dev, bsp_off, desc->n)) ||
            (ben_buf != nil && !check_range(ben_buf, ctx->dev, ben_off, 4ull)) ||
            (sum_buf != nil && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const comb_mtl_range outs[5] = {
            {sp_buf, sp_off, sp_b},
            {en_buf, en_off, en_b},
            {bsp_buf, bsp_off, bsp_buf != nil ? (uint64_t)desc->n : 0ull},
            {ben_buf, ben_off, ben_buf != nil ? 4ull : 0ull},
            {sum_buf, sum_off, sum_buf != nil ? 16ull : 0ull}};
        const comb_mtl_range ins[2] = {
            {j_buf, J_off, j_b},
            {h_buf, h_off, h_buf != nil ? h_b : 0ull}};
        if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

        // Pre-encoder scratch reservation atomicity.
        BmCombScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        sb_prep_s pr;
        st = sb_prep(ctx->dev, sc, desc->n, desc->replicas, h_buf != nil, &pr);
        if (st != BM_OK) {
            [ctx->enc_pool recycle:sc];
            return st;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        sb_encode_body(enc, lazy_cache_get(ctx), &pr, desc, desc->replicas, 0u, j_buf,
                       J_off, h_buf, h_off, sp_buf, sp_off, en_buf, en_off,
                       bsp_buf, bsp_off, ben_buf, ben_off, sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_comb_sb_f32(bm_gpu_comb *ctx, const bm_comb_sb_desc *desc,
                             void *J_ptr, void *h_ptr, void *sp_ptr,
                             void *en_ptr, void *bsp_ptr, void *ben_ptr,
                             const bm_comb_params *params, bm_comb_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || J_ptr == NULL || sp_ptr == NULL ||
        en_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_params_check(params);
    if (st != BM_OK) return st;
    st = bm_comb_sb_desc_check(desc);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> j_buf = (__bridge id<MTLBuffer>)J_ptr;
        id<MTLBuffer> h_buf = (__bridge id<MTLBuffer>)h_ptr;
        id<MTLBuffer> sp_buf = (__bridge id<MTLBuffer>)sp_ptr;
        id<MTLBuffer> en_buf = (__bridge id<MTLBuffer>)en_ptr;
        id<MTLBuffer> bsp_buf = (__bridge id<MTLBuffer>)bsp_ptr;
        id<MTLBuffer> ben_buf = (__bridge id<MTLBuffer>)ben_ptr;

        const uint64_t j_b = (uint64_t)desc->n * desc->n * 4ull;
        const uint64_t h_b = (uint64_t)desc->n * 4ull;
        const uint64_t sp_b = (uint64_t)desc->replicas * desc->n;
        const uint64_t en_b = (uint64_t)desc->replicas * 4ull;
        if (!check_range(j_buf, ctx->dev, 0u, j_b) ||
            (h_buf != nil && !check_range(h_buf, ctx->dev, 0u, h_b)) ||
            !check_range(sp_buf, ctx->dev, 0u, sp_b) ||
            !check_range(en_buf, ctx->dev, 0u, en_b) ||
            (bsp_buf != nil && !check_range(bsp_buf, ctx->dev, 0u, desc->n)) ||
            (ben_buf != nil && !check_range(ben_buf, ctx->dev, 0u, 4ull))) {
            return BM_ERR_ARG;
        }
        const comb_mtl_range outs[4] = {
            {sp_buf, 0u, sp_b},
            {en_buf, 0u, en_b},
            {bsp_buf, 0u, bsp_buf != nil ? (uint64_t)desc->n : 0ull},
            {ben_buf, 0u, ben_buf != nil ? 4ull : 0ull}};
        const comb_mtl_range ins[2] = {
            {j_buf, 0u, j_b},
            {h_buf, 0u, h_buf != nil ? h_b : 0ull}};
        if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(j_buf) || is_private_buf(h_buf) ||
                             is_private_buf(sp_buf) || is_private_buf(en_buf) ||
                             is_private_buf(bsp_buf) || is_private_buf(ben_buf);
        if (has_priv &&
            (ctx->mode == BM_COMB_CPU || ctx->mode == BM_COMB_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work =
            (uint64_t)desc->n * desc->n * desc->replicas * desc->steps * 2ull;
        const uint32_t nt = resolve_threads(params, work);
        bm_comb_mode eff = ctx->mode;
        if (eff == BM_COMB_AUTO) {
            eff = (!has_priv && work < 4000000ull) ? BM_COMB_CPU : BM_COMB_GPU;
        }
        const uint64_t step = lcm_u64(cacheline_step_u64(desc->n), 32ull);
        if (eff == BM_COMB_HETERO &&
            (desc->replicas <= step ||
             (ctx->user_split_frac == 0.0f && desc->n >= 1024u &&
              desc->replicas <= 64u))) {
            eff = (work < 4000000ull) ? BM_COMB_CPU : BM_COMB_GPU;
        }

        if (eff == BM_COMB_CPU) {
            return bm_cpu_comb_sb_f32(
                desc, (const float *)j_buf.contents,
                h_buf != nil ? (const float *)h_buf.contents : NULL,
                (int8_t *)sp_buf.contents, (float *)en_buf.contents,
                bsp_buf != nil ? (int8_t *)bsp_buf.contents : NULL,
                ben_buf != nil ? (float *)ben_buf.contents : NULL, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        int bump_hetero_calls = 0;
        if (eff == BM_COMB_HETERO) {
            const uint64_t key =
                mix_key(COP_SB, ((uint64_t)desc->n << 32) | desc->replicas,
                        ((uint64_t)desc->steps << 2) | desc->variant,
                        ((uint64_t)nt << 1) | (info != NULL ? 1ull : 0ull));
            const int cal_wait = hetero_want_cal_wait(ctx, COP_SB, key);
            const double frac = hetero_choose_frac(ctx, COP_SB, key);
            uint64_t split = choose_gpu_items_or_full(
                ctx, COP_SB, key, desc->replicas, (double)work, frac, step);
            if (split != 0ull && split < desc->replicas &&
                hetero_alone_probe_due(ctx, COP_SB, key)) {
                split = 0ull;
            }
            if (split == desc->replicas) {
                bump_hetero_calls = 1;
            } else if (split == 0ull) {
                const uint64_t ct0 = bm_cpu_now_ns();
                st = bm_cpu_comb_sb_f32(
                    desc, (const float *)j_buf.contents,
                    h_buf != nil ? (const float *)h_buf.contents : NULL,
                    (int8_t *)sp_buf.contents, (float *)en_buf.contents,
                    bsp_buf != nil ? (int8_t *)bsp_buf.contents : NULL,
                    ben_buf != nil ? (float *)ben_buf.contents : NULL, params,
                    info);
                const uint64_t ct1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, COP_SB, key, (double)work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            } else {
                sb_prep_s pr;
                st = sb_prep(ctx->dev, ctx->sync_sc, desc->n, (uint32_t)split,
                             h_buf != nil, &pr);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                id<MTLComputeCommandEncoder> enc =
                    cb != nil ? [cb computeCommandEncoder] : nil;
                if (enc == nil) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_METAL;
                }
                sb_encode_body(enc, lazy_cache_get(ctx), &pr, desc, (uint32_t)split, 0u,
                               j_buf, 0u, h_buf, 0u, sp_buf, 0u, en_buf, 0u,
                               nil, 0u, nil, 0u, nil, 0u);
                [enc endEncoding];

                const uint64_t t_wall0 = bm_cpu_now_ns();
                const int need_ts = cal_wait || (info != NULL);
                const uint64_t sig = need_ts ? 0ull : ++ctx->signal;
                if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                [cb commit];

                const uint64_t ct0 = bm_cpu_now_ns();
                const float *J_s = NULL, *h_s = NULL;
                float *J_own = NULL, *h_own = NULL;
                int se = 0;
                float c0_s = 0.0f;
                bm_status cst = bm_comb_sb_prepare_inputs(
                    desc->n, (const float *)j_buf.contents,
                    h_buf != nil ? (const float *)h_buf.contents : NULL,
                    desc->c0, 1, &J_s, &h_s, &J_own, &h_own, &se, &c0_s);
                if (cst == BM_OK) {
                    cst = bm_comb_cpu_sb_range(
                        desc, J_s, h_s, se, c0_s, (uint32_t)split,
                        desc->replicas, (int8_t *)sp_buf.contents,
                        (float *)en_buf.contents, nt);
                }
                const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;
                free(J_own);
                free(h_own);

                double gns = 0.0;
                bm_status gst = BM_OK;
                if (need_ts) {
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) {
                        gst = BM_ERR_GPU;
                    } else if (cb.GPUEndTime > cb.GPUStartTime &&
                               cb.GPUStartTime > 0.0) {
                        gns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                    }
                } else {
                    gst = wait_event_spin(ctx, sig);
                    if (gst != BM_OK) [cb waitUntilCompleted];
                    else if (cb.status == MTLCommandBufferStatusError) gst = BM_ERR_GPU;
                }
                const uint64_t wall_ns = bm_cpu_now_ns() - t_wall0;
                if (gst == BM_OK) {
                    const uint32_t gfl = ((const uint32_t *)pr.meta_i.contents)[0];
                    gst = flags_status(gfl);
                }
                st = merge_err(gst, cst);
                if (st == BM_OK) {
                    hetero_record_split(ctx, COP_SB, key, (double)work, split,
                                        desc->replicas, (uint64_t)gns, cpu_ns,
                                        wall_ns, need_ts);
                }
                pthread_mutex_unlock(&ctx->lock);
                if (st != BM_OK) return st;

                const float *en = (const float *)en_buf.contents;
                uint32_t best_idx = 0u;
                float best_e = en[0];
                for (uint32_t r = 1u; r < desc->replicas; r++) {
                    if (en[r] < best_e) {
                        best_e = en[r];
                        best_idx = r;
                    }
                }
                if (ben_buf != nil) *(float *)ben_buf.contents = best_e;
                if (bsp_buf != nil) {
                    memcpy(bsp_buf.contents,
                           (const uint8_t *)sp_buf.contents +
                               (size_t)best_idx * desc->n,
                           desc->n);
                }
                if (info != NULL) {
                    info->gpu_items = split;
                    info->cpu_items = desc->replicas - split;
                    info->gpu_ns = gns;
                    host_stats_f32(en, desc->replicas, &info->output_rms,
                                   &info->output_peak);
                    info->best_value = (double)best_e;
                    info->best_index = best_idx;
                    info->converged_count = desc->replicas;
                }
                return BM_OK;
            }
        }

        // Pure GPU path (accepts Private buffers!).
        sb_prep_s pr;
        st = sb_prep(ctx->dev, ctx->sync_sc, desc->n, desc->replicas,
                     h_buf != nil, &pr);
        id<MTLBuffer> sum_sc =
            (st == BM_OK && info != NULL)
                ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                : nil;
        if (st != BM_OK || (info != NULL && sum_sc == nil)) {
            pthread_mutex_unlock(&ctx->lock);
            return st != BM_OK ? st : BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        sb_encode_body(enc, lazy_cache_get(ctx), &pr, desc, desc->replicas, 0u, j_buf,
                       0u, h_buf, 0u, sp_buf, 0u, en_buf, 0u, bsp_buf, 0u,
                       ben_buf, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        if (st == BM_OK) {
            const uint32_t gfl = ((const uint32_t *)pr.meta_i.contents)[0];
            st = flags_status(gfl);
        }
        if (st == BM_OK && bump_hetero_calls) ctx->hetero[COP_SB].calls++;
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = desc->replicas;
            info->cpu_items = 0u;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->best_value = (double)sm[2];
            info->converged_count = desc->replicas;
            if (!is_private_buf(en_buf)) {
                const float *en = (const float *)en_buf.contents;
                uint32_t bi = 0u;
                for (uint32_t r = 1u; r < desc->replicas; r++) {
                    if (en[r] < en[bi]) bi = r;
                }
                info->best_index = bi;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 2. Parallel Tempering GPU / _encode / HETERO
// ---------------------------------------------------------------------------

typedef struct pt_prep_s {
    id<MTLBuffer> j_s, h_s, spins, h_loc, energies, betas, r2t, t2r, mean_acc;
    id<MTLBuffer> scan_blk, meta_i, meta_f, dummy;
} pt_prep_s;

static bm_status pt_prep(id<MTLDevice> dev, BmCombScratch *sc, uint32_t n,
                         uint32_t r, int has_h, int shared_state,
                         pt_prep_s *out)
{
    const uint64_t j_b = (uint64_t)n * n * 4ull;
    const uint64_t h_b = has_h ? (uint64_t)n * 4ull : 64ull;
    const uint64_t sp_b = (uint64_t)r * n;
    const uint64_t fl_b = (uint64_t)r * n * 4ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, j_b) || !scratch_add(&tot, h_b) ||
        !scratch_add(&tot, align_up_u64(sp_b, 64ull)) ||
        !scratch_add(&tot, fl_b) ||
        !scratch_add(&tot, (uint64_t)r * 8ull + 64ull) ||
        !scratch_add(&tot, (uint64_t)r * 4ull + 64ull) ||
        !scratch_add(&tot, (uint64_t)r * 12ull) ||
        !scratch_add(&tot, 256ull * 16ull) || !scratch_add(&tot, 192ull)) {
        return BM_ERR_MEMORY;
    }
    out->j_s = ensure_priv(sc, dev, SC_P_0, j_b);
    out->h_s = ensure_priv(sc, dev, SC_P_1, h_b);
    if (shared_state) {
        out->spins = ensure_sh(sc, dev, SC_S_AUX, align_up_u64(sp_b, 64ull));
        out->energies = ensure_sh(sc, dev, SC_S_CTL, (uint64_t)r * 8ull + 64ull);
        out->betas = ensure_sh(sc, dev, SC_S_SUMMARY, (uint64_t)r * 4ull + 64ull);
        out->t2r = ensure_priv(sc, dev, SC_P_6, (uint64_t)r * 4ull);
        out->r2t = ensure_priv(sc, dev, SC_P_5, (uint64_t)r * 4ull);
        out->mean_acc = ensure_priv(sc, dev, SC_P_7, (uint64_t)r * 4ull);
    } else {
        out->spins = ensure_priv(sc, dev, SC_P_2, sp_b);
        out->energies = ensure_priv(sc, dev, SC_P_4, (uint64_t)r * 8ull);
        out->betas = ensure_priv(sc, dev, SC_P_5, (uint64_t)r * 4ull);
        out->r2t = ensure_priv(sc, dev, SC_P_6, (uint64_t)r * 4ull);
        out->t2r = ensure_priv(sc, dev, SC_P_7, (uint64_t)r * 4ull);
        out->mean_acc = ensure_priv(sc, dev, SC_P_8, (uint64_t)r * 4ull);
    }
    out->h_loc = ensure_priv(sc, dev, SC_P_3, fl_b);
    out->scan_blk = ensure_priv(sc, dev, SC_P_9, 256ull * 16ull);
    out->meta_i = ensure_sh(sc, dev, SC_S_META_I, 64ull);
    out->meta_f = ensure_sh(sc, dev, SC_S_META_F, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    if (out->j_s == nil || out->h_s == nil || out->spins == nil ||
        out->h_loc == nil || out->energies == nil || out->betas == nil ||
        out->r2t == nil || out->t2r == nil || out->mean_acc == nil ||
        out->scan_blk == nil || out->meta_i == nil || out->meta_f == nil ||
        out->dummy == nil) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static void pt_encode_body(id<MTLComputeCommandEncoder> enc, comb_gpu_cache *c,
                           const pt_prep_s *pr, const bm_comb_pt_desc *desc,
                           id<MTLBuffer> j_buf, size_t j_off,
                           id<MTLBuffer> h_buf, size_t h_off,
                           id<MTLBuffer> init_buf, size_t init_off,
                           id<MTLBuffer> sp_buf, size_t sp_off,
                           id<MTLBuffer> en_buf, size_t en_off,
                           id<MTLBuffer> mn_buf, size_t mn_off,
                           id<MTLBuffer> bsp_buf, size_t bsp_off,
                           id<MTLBuffer> ben_buf, size_t ben_off,
                           id<MTLBuffer> sum_buf, size_t sum_off)
{
    const uint32_t n = desc->n, R = desc->replicas;
    comb_sb_p sbp = {n, R, 0u, 1u, 0u, h_buf != nil ? 1u : 0u, 1.0f, 1.0f,
                     1.0f, 1.0f, 0u, 0u};
    encode_sb_scan_jh(enc, c, pr->scan_blk, pr->meta_i, pr->meta_f, pr->dummy,
                      j_buf, j_off, h_buf, h_off, &sbp);

    comb_pt_p p = {n,
                   R,
                   0u,
                   desc->sweeps,
                   0u,
                   0u,
                   0u,
                   h_buf != nil ? 1u : 0u,
                   init_buf != nil ? 1u : 0u,
                   mn_buf != nil ? 1u : 0u,
                   desc->beta_min,
                   desc->beta_max,
                   (uint32_t)(desc->seed & 0xFFFFFFFFull),
                   (uint32_t)(desc->seed >> 32)};
    [enc setComputePipelineState:c->pso[K_PT_SCALE_JH]];
    [enc setBuffer:j_buf offset:j_off atIndex:0];
    [enc setBuffer:(h_buf != nil ? h_buf : pr->dummy)
            offset:(h_buf != nil ? h_off : 0u)
           atIndex:1];
    [enc setBuffer:pr->j_s offset:0u atIndex:2];
    [enc setBuffer:pr->h_s offset:0u atIndex:3];
    [enc setBuffer:pr->meta_i offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(256u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_PT_INIT]];
    [enc setBuffer:j_buf offset:j_off atIndex:0];
    [enc setBuffer:(h_buf != nil ? h_buf : pr->dummy)
            offset:(h_buf != nil ? h_off : 0u)
           atIndex:1];
    [enc setBuffer:pr->j_s offset:0u atIndex:2];
    [enc setBuffer:pr->h_s offset:0u atIndex:3];
    [enc setBuffer:(init_buf != nil ? init_buf : pr->dummy)
            offset:(init_buf != nil ? init_off : 0u)
           atIndex:4];
    [enc setBuffer:pr->spins offset:0u atIndex:5];
    [enc setBuffer:pr->h_loc offset:0u atIndex:6];
    [enc setBuffer:pr->energies offset:0u atIndex:7];
    [enc setBuffer:pr->betas offset:0u atIndex:8];
    [enc setBuffer:pr->r2t offset:0u atIndex:9];
    [enc setBuffer:pr->t2r offset:0u atIndex:10];
    [enc setBuffer:pr->mean_acc offset:0u atIndex:11];
    [enc setBuffer:pr->meta_i offset:0u atIndex:12];
    [enc setBytes:&p length:sizeof p atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(R, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    const uint32_t sw_int = desc->swap_interval == 0u ? 1u : desc->swap_interval;
    const int use_simd = (n <= 2048u);
    const NSUInteger tg_fl = (NSUInteger)align_up_u64((uint64_t)n * 4ull, 16ull);
    const NSUInteger tg_sp = (NSUInteger)align_up_u64((uint64_t)n, 16ull);
    uint32_t sw = 0u, swap_idx = 0u;
    while (sw < desc->sweeps) {
        const uint32_t step =
            (desc->sweeps - sw < sw_int) ? (desc->sweeps - sw) : sw_int;
        p.sweep_base = sw;
        p.epoch_sweeps = step;
        [enc setComputePipelineState:c->pso[use_simd ? K_PT_EPOCH_SIMD
                                                     : K_PT_EPOCH_GLOBAL]];
        [enc setBuffer:j_buf offset:j_off atIndex:0];
        [enc setBuffer:(h_buf != nil ? h_buf : pr->dummy)
                offset:(h_buf != nil ? h_off : 0u)
               atIndex:1];
        [enc setBuffer:pr->j_s offset:0u atIndex:2];
        [enc setBuffer:pr->h_s offset:0u atIndex:3];
        [enc setBuffer:pr->spins offset:0u atIndex:4];
        [enc setBuffer:pr->h_loc offset:0u atIndex:5];
        [enc setBuffer:pr->energies offset:0u atIndex:6];
        [enc setBuffer:pr->betas offset:0u atIndex:7];
        [enc setBuffer:pr->t2r offset:0u atIndex:8];
        [enc setBuffer:pr->mean_acc offset:0u atIndex:9];
        [enc setBuffer:pr->meta_i offset:0u atIndex:10];
        [enc setBytes:&p length:sizeof p atIndex:11];
        if (use_simd) {
            [enc setThreadgroupMemoryLength:tg_fl atIndex:0];
            [enc setThreadgroupMemoryLength:tg_sp atIndex:1];
            [enc dispatchThreadgroups:MTLSizeMake(R, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        } else {
            [enc dispatchThreadgroups:MTLSizeMake(R, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
        }
        sw += step;
        if (sw < desc->sweeps && sw_int <= desc->sweeps && R >= 2u) {
            p.swap_idx = swap_idx++;
            [enc setComputePipelineState:c->pso[K_PT_SWAP]];
            [enc setBuffer:pr->energies offset:0u atIndex:0];
            [enc setBuffer:pr->betas offset:0u atIndex:1];
            [enc setBuffer:pr->r2t offset:0u atIndex:2];
            [enc setBuffer:pr->t2r offset:0u atIndex:3];
            [enc setBuffer:pr->meta_i offset:0u atIndex:4];
            [enc setBytes:&p length:sizeof p atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        }
    }

    [enc setComputePipelineState:c->pso[K_PT_FINALIZE]];
    [enc setBuffer:j_buf offset:j_off atIndex:0];
    [enc setBuffer:(h_buf != nil ? h_buf : pr->dummy)
            offset:(h_buf != nil ? h_off : 0u)
           atIndex:1];
    [enc setBuffer:pr->j_s offset:0u atIndex:2];
    [enc setBuffer:pr->h_s offset:0u atIndex:3];
    [enc setBuffer:pr->spins offset:0u atIndex:4];
    [enc setBuffer:pr->r2t offset:0u atIndex:5];
    [enc setBuffer:pr->mean_acc offset:0u atIndex:6];
    [enc setBuffer:sp_buf offset:sp_off atIndex:7];
    [enc setBuffer:en_buf offset:en_off atIndex:8];
    [enc setBuffer:(mn_buf != nil ? mn_buf : pr->dummy)
            offset:(mn_buf != nil ? mn_off : 0u)
           atIndex:9];
    [enc setBuffer:pr->meta_i offset:0u atIndex:10];
    [enc setBytes:&p length:sizeof p atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(R, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    if (bsp_buf != nil || ben_buf != nil || sum_buf != nil) {
        comb_sum_p sp = {R,
                         n,
                         0u,
                         bsp_buf != nil ? 1u : 0u,
                         ben_buf != nil ? 1u : 0u,
                         sum_buf != nil ? 1u : 0u,
                         0u,
                         0u};
        encode_summary(enc, c, pr->dummy, en_buf, en_off, nil, 0u, sp_buf,
                       sp_off, bsp_buf, bsp_off, ben_buf, ben_off, nil, 0u,
                       sum_buf, sum_off, pr->meta_i, sp);
    }
}

bm_status bm_gpu_comb_pt_f32_encode(
    bm_gpu_comb *ctx, void *cb_ptr, const bm_comb_pt_desc *desc, void *J_ptr,
    size_t J_off, void *h_ptr, size_t h_off, void *init_ptr, size_t init_off,
    void *sp_ptr, size_t sp_off, void *en_ptr, size_t en_off, void *mn_ptr,
    size_t mn_off, void *bsp_ptr, size_t bsp_off, void *ben_ptr, size_t ben_off,
    void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || J_ptr == NULL ||
        sp_ptr == NULL || en_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_pt_desc_check(desc);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> j_buf = (__bridge id<MTLBuffer>)J_ptr;
        id<MTLBuffer> h_buf = (__bridge id<MTLBuffer>)h_ptr;
        id<MTLBuffer> init_buf = (__bridge id<MTLBuffer>)init_ptr;
        id<MTLBuffer> sp_buf = (__bridge id<MTLBuffer>)sp_ptr;
        id<MTLBuffer> en_buf = (__bridge id<MTLBuffer>)en_ptr;
        id<MTLBuffer> mn_buf = (__bridge id<MTLBuffer>)mn_ptr;
        id<MTLBuffer> bsp_buf = (__bridge id<MTLBuffer>)bsp_ptr;
        id<MTLBuffer> ben_buf = (__bridge id<MTLBuffer>)ben_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t j_b = (uint64_t)desc->n * desc->n * 4ull;
        const uint64_t h_b = (uint64_t)desc->n * 4ull;
        const uint64_t sp_b = (uint64_t)desc->replicas * desc->n;
        const uint64_t en_b = (uint64_t)desc->replicas * 4ull;
        if (!check_range(j_buf, ctx->dev, J_off, j_b) ||
            (h_buf != nil && !check_range(h_buf, ctx->dev, h_off, h_b)) ||
            (init_buf != nil && !check_range(init_buf, ctx->dev, init_off, sp_b)) ||
            !check_range(sp_buf, ctx->dev, sp_off, sp_b) ||
            !check_range(en_buf, ctx->dev, en_off, en_b) ||
            (mn_buf != nil && !check_range(mn_buf, ctx->dev, mn_off, en_b)) ||
            (bsp_buf != nil && !check_range(bsp_buf, ctx->dev, bsp_off, desc->n)) ||
            (ben_buf != nil && !check_range(ben_buf, ctx->dev, ben_off, 4ull)) ||
            (sum_buf != nil && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const comb_mtl_range outs[6] = {
            {sp_buf, sp_off, sp_b},
            {en_buf, en_off, en_b},
            {mn_buf, mn_off, mn_buf != nil ? en_b : 0ull},
            {bsp_buf, bsp_off, bsp_buf != nil ? (uint64_t)desc->n : 0ull},
            {ben_buf, ben_off, ben_buf != nil ? 4ull : 0ull},
            {sum_buf, sum_off, sum_buf != nil ? 16ull : 0ull}};
        const comb_mtl_range ins[3] = {
            {j_buf, J_off, j_b},
            {h_buf, h_off, h_buf != nil ? h_b : 0ull},
            {init_buf, init_off, init_buf != nil ? sp_b : 0ull}};
        if (check_mtl_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;

        BmCombScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        pt_prep_s pr;
        st = pt_prep(ctx->dev, sc, desc->n, desc->replicas, h_buf != nil, 0, &pr);
        if (st != BM_OK) {
            [ctx->enc_pool recycle:sc];
            return st;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        pt_encode_body(enc, lazy_cache_get(ctx), &pr, desc, j_buf, J_off, h_buf, h_off,
                       init_buf, init_off, sp_buf, sp_off, en_buf, en_off,
                       mn_buf, mn_off, bsp_buf, bsp_off, ben_buf, ben_off,
                       sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

// One threadgroup per replica with a threadgroup_barrier between spins, so the
// GPU cost is nearly flat in replicas once the grid is wider than the machine
// (n=256, 64 sweeps: 9.6 ms at 8 replicas, 10.1 ms at 256) while the CPU engine
// grows with replicas over its ten threads and keeps an incrementally updated
// local field. The CPU engine is faster on 40 of the 44 measured shapes (n
// 64..4096, replicas 1..1024, sweeps 16..256, swap_interval 1 and 20, random /
// ferromagnetic / frustrated / dilute / chain couplings): by 1.10x at n=256
// with 256 replicas, 6.4x at n=4096, 20.1x with a ferromagnetic coupling at
// n=2048 and 34x with a single replica. The GPU only wins for lattices of a few
// hundred spins with a ladder the CPU runs in many waves, and that window is
// narrow: measured at 128 spins with 512 replicas the CPU is 1.85x ahead and at
// 192 it is 1.08-1.42x ahead, at 256 the GPU is 1.44-1.70x ahead and at 320 it
// is 1.32x ahead, from 384 up the CPU is ahead again. Hence the band below;
// outside it the CPU engine runs every replica.
#define PT_GPU_MIN_REPLICAS 512u
#define PT_GPU_MIN_N 256u
#define PT_GPU_MAX_N 320u

static int pt_wants_gpu(const bm_comb_pt_desc *desc)
{
    return desc->n >= PT_GPU_MIN_N && desc->n <= PT_GPU_MAX_N &&
           (uint64_t)desc->replicas >= (uint64_t)PT_GPU_MIN_REPLICAS;
}

bm_status bm_gpu_comb_pt_f32(bm_gpu_comb *ctx, const bm_comb_pt_desc *desc,
                             void *J_ptr, void *h_ptr, void *init_ptr,
                             void *sp_ptr, void *en_ptr, void *mn_ptr,
                             void *bsp_ptr, void *ben_ptr,
                             const bm_comb_params *params, bm_comb_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || J_ptr == NULL || sp_ptr == NULL ||
        en_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_params_check(params);
    if (st != BM_OK) return st;
    st = bm_comb_pt_desc_check(desc);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> j_buf = (__bridge id<MTLBuffer>)J_ptr;
        id<MTLBuffer> h_buf = (__bridge id<MTLBuffer>)h_ptr;
        id<MTLBuffer> init_buf = (__bridge id<MTLBuffer>)init_ptr;
        id<MTLBuffer> sp_buf = (__bridge id<MTLBuffer>)sp_ptr;
        id<MTLBuffer> en_buf = (__bridge id<MTLBuffer>)en_ptr;
        id<MTLBuffer> mn_buf = (__bridge id<MTLBuffer>)mn_ptr;
        id<MTLBuffer> bsp_buf = (__bridge id<MTLBuffer>)bsp_ptr;
        id<MTLBuffer> ben_buf = (__bridge id<MTLBuffer>)ben_ptr;

        const uint64_t j_b = (uint64_t)desc->n * desc->n * 4ull;
        const uint64_t h_b = (uint64_t)desc->n * 4ull;
        const uint64_t sp_b = (uint64_t)desc->replicas * desc->n;
        const uint64_t en_b = (uint64_t)desc->replicas * 4ull;
        if (!check_range(j_buf, ctx->dev, 0u, j_b) ||
            (h_buf != nil && !check_range(h_buf, ctx->dev, 0u, h_b)) ||
            (init_buf != nil && !check_range(init_buf, ctx->dev, 0u, sp_b)) ||
            !check_range(sp_buf, ctx->dev, 0u, sp_b) ||
            !check_range(en_buf, ctx->dev, 0u, en_b) ||
            (mn_buf != nil && !check_range(mn_buf, ctx->dev, 0u, en_b)) ||
            (bsp_buf != nil && !check_range(bsp_buf, ctx->dev, 0u, desc->n)) ||
            (ben_buf != nil && !check_range(ben_buf, ctx->dev, 0u, 4ull))) {
            return BM_ERR_ARG;
        }
        const comb_mtl_range outs[5] = {
            {sp_buf, 0u, sp_b},
            {en_buf, 0u, en_b},
            {mn_buf, 0u, mn_buf != nil ? en_b : 0ull},
            {bsp_buf, 0u, bsp_buf != nil ? (uint64_t)desc->n : 0ull},
            {ben_buf, 0u, ben_buf != nil ? 4ull : 0ull}};
        const comb_mtl_range ins[3] = {
            {j_buf, 0u, j_b},
            {h_buf, 0u, h_buf != nil ? h_b : 0ull},
            {init_buf, 0u, init_buf != nil ? sp_b : 0ull}};
        if (check_mtl_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(j_buf) || is_private_buf(h_buf) ||
                             is_private_buf(init_buf) || is_private_buf(sp_buf) ||
                             is_private_buf(en_buf) || is_private_buf(mn_buf) ||
                             is_private_buf(bsp_buf) || is_private_buf(ben_buf);
        if (has_priv &&
            (ctx->mode == BM_COMB_CPU || ctx->mode == BM_COMB_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint32_t n = desc->n, R = desc->replicas;
        const uint64_t work = (uint64_t)n * n * R * desc->sweeps;
        const uint32_t nt = resolve_threads(params, work);
        const int gpu_ok = pt_wants_gpu(desc);
        bm_comb_mode eff = ctx->mode;
        if (eff == BM_COMB_AUTO) {
            eff = (!has_priv && !gpu_ok) ? BM_COMB_CPU : BM_COMB_GPU;
        }
        const uint64_t step = lcm_u64(cacheline_step_u64(n), 32ull);
        const uint32_t sw_int =
            desc->swap_interval == 0u ? 1u : desc->swap_interval;
        if (eff == BM_COMB_HETERO && !gpu_ok) {
            eff = BM_COMB_CPU;
        }
        if (eff == BM_COMB_HETERO &&
            (R <= step || (ctx->user_split_frac == 0.0f && sw_int < 8u &&
                           desc->sweeps >= 32u))) {
            eff = BM_COMB_CPU;
        }

        if (eff == BM_COMB_CPU) {
            return bm_cpu_comb_pt_f32(
                desc, (const float *)j_buf.contents,
                h_buf != nil ? (const float *)h_buf.contents : NULL,
                init_buf != nil ? (const int8_t *)init_buf.contents : NULL,
                (int8_t *)sp_buf.contents, (float *)en_buf.contents,
                mn_buf != nil ? (float *)mn_buf.contents : NULL,
                bsp_buf != nil ? (int8_t *)bsp_buf.contents : NULL,
                ben_buf != nil ? (float *)ben_buf.contents : NULL, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        int bump_hetero_calls = 0;
        if (eff == BM_COMB_HETERO) {
            const uint64_t key =
                mix_key(COP_PT, ((uint64_t)n << 32) | R,
                        ((uint64_t)desc->sweeps << 16) | sw_int,
                        ((uint64_t)nt << 1) | (info != NULL ? 1ull : 0ull));
            const int cal_wait = hetero_want_cal_wait(ctx, COP_PT, key);
            const double frac = hetero_choose_frac(ctx, COP_PT, key);
            uint64_t split = choose_gpu_items_or_full(
                ctx, COP_PT, key, R, (double)work, frac, step);
            if (split != 0ull && split < R &&
                hetero_alone_probe_due(ctx, COP_PT, key)) {
                split = 0ull;
            }
            if (split == R) {
                bump_hetero_calls = 1;
            } else if (split == 0ull) {
                const uint64_t ct0 = bm_cpu_now_ns();
                st = bm_cpu_comb_pt_f32(
                    desc, (const float *)j_buf.contents,
                    h_buf != nil ? (const float *)h_buf.contents : NULL,
                    init_buf != nil ? (const int8_t *)init_buf.contents : NULL,
                    (int8_t *)sp_buf.contents, (float *)en_buf.contents,
                    mn_buf != nil ? (float *)mn_buf.contents : NULL,
                    bsp_buf != nil ? (int8_t *)bsp_buf.contents : NULL,
                    ben_buf != nil ? (float *)ben_buf.contents : NULL, params,
                    info);
                const uint64_t ct1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, COP_PT, key, (double)work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            } else {
                // Concurrent epoch-coupled HETERO PT: GPU owns [0, split), CPU owns [split, R).
                const float *J_s = NULL, *h_s = NULL;
                float *J_own = NULL, *h_own = NULL;
                int se = 0;
                float dummy_c0 = 0.0f;
                st = bm_comb_sb_prepare_inputs(
                    n, (const float *)j_buf.contents,
                    h_buf != nil ? (const float *)h_buf.contents : NULL, 0.0f,
                    0, &J_s, &h_s, &J_own, &h_own, &se, &dummy_c0);
                if (st != BM_OK) {
                    pthread_mutex_unlock(&ctx->lock);
                    return st;
                }
                if (init_buf != nil) {
                    const int8_t *isp = (const int8_t *)init_buf.contents;
                    for (uint64_t k = 0ull; k < sp_b; k++) {
                        if (isp[k] != (int8_t)-1 && isp[k] != (int8_t)1) {
                            free(J_own);
                            free(h_own);
                            pthread_mutex_unlock(&ctx->lock);
                            return BM_ERR_RANGE;
                        }
                    }
                }

                pt_prep_s pr;
                st = pt_prep(ctx->dev, ctx->sync_sc, n, (uint32_t)split,
                             h_buf != nil, 1, &pr);
                const uint64_t off_sp = 0ull;
                const uint64_t off_en = align_up_u64(split * n > 64ull ? split * n : 64ull, 64ull);
                const uint64_t off_bt = off_en + align_up_u64(split * 8ull + 64ull, 64ull);
                const uint64_t off_t2r = off_bt + align_up_u64((uint64_t)R * 4ull + 64ull, 64ull);
                const uint64_t off_macc = off_t2r + align_up_u64(split * 4ull + 64ull, 64ull);
                const uint64_t aux_tot = off_macc + align_up_u64((uint64_t)R * 4ull + 64ull, 64ull);
                id<MTLBuffer> sh_aux =
                    ensure_sh(ctx->sync_sc, ctx->dev, SC_S_AUX, aux_tot);
                int8_t *cpu_sp = (int8_t *)malloc((size_t)R * n);
                float *cpu_fl = (float *)malloc((size_t)R * n * sizeof(float));
                double *betas_d = (double *)malloc((size_t)R * sizeof(double));
                double *beta_of_rep = (double *)malloc((size_t)R * sizeof(double));
                double *energies_d = (double *)malloc((size_t)R * sizeof(double));
                double *cpu_macc = (double *)calloc((size_t)R, sizeof(double));
                uint32_t *r2t = (uint32_t *)malloc((size_t)R * sizeof(uint32_t));
                uint32_t *t2r = (uint32_t *)malloc((size_t)R * sizeof(uint32_t));
                if (st != BM_OK || sh_aux == nil ||
                    cpu_sp == NULL || cpu_fl == NULL || betas_d == NULL ||
                    beta_of_rep == NULL || energies_d == NULL || cpu_macc == NULL ||
                    r2t == NULL || t2r == NULL) {
                    free(J_own);
                    free(h_own);
                    free(cpu_sp);
                    free(cpu_fl);
                    free(betas_d);
                    free(beta_of_rep);
                    free(energies_d);
                    free(cpu_macc);
                    free(r2t);
                    free(t2r);
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_MEMORY;
                }
                uint8_t *aux_base = (uint8_t *)sh_aux.contents;

                if (R == 1u || desc->beta_min == desc->beta_max) {
                    for (uint32_t r = 0u; r < R; r++) betas_d[r] = (double)desc->beta_min;
                } else {
                    const double lo = (double)desc->beta_min;
                    const double rat = log((double)desc->beta_max / lo);
                    for (uint32_t r = 0u; r < R; r++) {
                        betas_d[r] = lo * exp(rat * ((double)r / (double)(R - 1u)));
                    }
                }
                float *bt_f = (float *)(aux_base + off_bt);
                for (uint32_t r = 0u; r < R; r++) {
                    r2t[r] = r;
                    t2r[r] = r;
                    beta_of_rep[r] = betas_d[r];
                    bt_f[r] = (float)betas_d[r];
                }
                memset(aux_base + off_macc, 0, (size_t)R * sizeof(float));

                // Initialize GPU [0, split) + CPU [split, R) concurrently.
                {
                    id<MTLCommandBuffer> cb0 = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc0 =
                        cb0 != nil ? [cb0 computeCommandEncoder] : nil;
                    if (enc0 == nil) {
                        st = BM_ERR_METAL;
                    } else {
                        comb_sb_p sbp = {n, (uint32_t)split, 0u, 1u, 0u,
                                         h_buf != nil ? 1u : 0u, 1.0f, 1.0f,
                                         1.0f, 1.0f, 0u, 0u};
                        encode_sb_scan_jh(enc0, lazy_cache_get(ctx), pr.scan_blk,
                                          pr.meta_i, pr.meta_f, pr.dummy, j_buf,
                                          0u, h_buf, 0u, &sbp);

                        comb_pt_p pp = {n,
                                        (uint32_t)split,
                                        0u,
                                        desc->sweeps,
                                        0u,
                                        0u,
                                        0u,
                                        h_buf != nil ? 1u : 0u,
                                        init_buf != nil ? 1u : 0u,
                                        mn_buf != nil ? 1u : 0u,
                                        desc->beta_min,
                                        desc->beta_max,
                                        (uint32_t)(desc->seed & 0xFFFFFFFFull),
                                        (uint32_t)(desc->seed >> 32)};
                        [enc0 setComputePipelineState:lazy_cache_get(ctx)->pso[K_PT_SCALE_JH]];
                        [enc0 setBuffer:j_buf offset:0u atIndex:0];
                        [enc0 setBuffer:(h_buf != nil ? h_buf : pr.dummy) offset:0u atIndex:1];
                        [enc0 setBuffer:pr.j_s offset:0u atIndex:2];
                        [enc0 setBuffer:pr.h_s offset:0u atIndex:3];
                        [enc0 setBuffer:pr.meta_i offset:0u atIndex:4];
                        [enc0 setBytes:&pp length:sizeof pp atIndex:5];
                        [enc0 dispatchThreadgroups:MTLSizeMake(256u, 1u, 1u)
                             threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

                        [enc0 setComputePipelineState:lazy_cache_get(ctx)->pso[K_PT_INIT]];
                        [enc0 setBuffer:j_buf offset:0u atIndex:0];
                        [enc0 setBuffer:(h_buf != nil ? h_buf : pr.dummy) offset:0u atIndex:1];
                        [enc0 setBuffer:pr.j_s offset:0u atIndex:2];
                        [enc0 setBuffer:pr.h_s offset:0u atIndex:3];
                        [enc0 setBuffer:(init_buf != nil ? init_buf : pr.dummy) offset:0u atIndex:4];
                        [enc0 setBuffer:sh_aux offset:(NSUInteger)off_sp atIndex:5];
                        [enc0 setBuffer:pr.h_loc offset:0u atIndex:6];
                        [enc0 setBuffer:sh_aux offset:(NSUInteger)off_en atIndex:7];
                        [enc0 setBuffer:pr.betas offset:0u atIndex:8];
                        [enc0 setBuffer:pr.r2t offset:0u atIndex:9];
                        [enc0 setBuffer:sh_aux offset:(NSUInteger)off_t2r atIndex:10];
                        [enc0 setBuffer:sh_aux offset:(NSUInteger)off_macc atIndex:11];
                        [enc0 setBuffer:pr.meta_i offset:0u atIndex:12];
                        [enc0 setBytes:&pp length:sizeof pp atIndex:13];
                        [enc0 dispatchThreadgroups:MTLSizeMake(split, 1u, 1u)
                             threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
                        [enc0 endEncoding];
                        const uint64_t sig0 = ++ctx->signal;
                        [cb0 encodeSignalEvent:ctx->event value:sig0];
                        [cb0 commit];
                        bm_comb_cpu_pt_init_range(
                            n, desc->seed, J_s, h_s,
                            init_buf != nil ? (const int8_t *)init_buf.contents : NULL,
                            (uint32_t)split, R, cpu_sp, cpu_fl, energies_d);
                        st = wait_event_spin(ctx, sig0);
                        if (st != BM_OK) [cb0 waitUntilCompleted];
                        else if (cb0.status == MTLCommandBufferStatusError) st = BM_ERR_GPU;
                    }
                }

                const uint64_t t_wall0 = bm_cpu_now_ns();
                uint64_t tot_cpu_ns = 0ull;
                double tot_gns = 0.0;
                const int need_ts = cal_wait || (info != NULL);
                const int use_simd = (n <= 2048u);
                const NSUInteger tg_fl = (NSUInteger)align_up_u64((uint64_t)n * 4ull, 16ull);
                const NSUInteger tg_sp = (NSUInteger)align_up_u64((uint64_t)n, 16ull);
                uint32_t sw = 0u, swap_idx = 0u;
                while (st == BM_OK && sw < desc->sweeps) {
                    const uint32_t step_sw =
                        (desc->sweeps - sw < sw_int) ? (desc->sweeps - sw) : sw_int;
                    memcpy(aux_base + off_t2r, t2r, (size_t)split * sizeof(uint32_t));
                    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc =
                        cb != nil ? [cb computeCommandEncoder] : nil;
                    if (enc == nil) {
                        st = BM_ERR_METAL;
                        break;
                    }
                    comb_pt_p pp = {n,
                                    (uint32_t)split,
                                    0u,
                                    desc->sweeps,
                                    sw,
                                    step_sw,
                                    0u,
                                    h_buf != nil ? 1u : 0u,
                                    0u,
                                    mn_buf != nil ? 1u : 0u,
                                    desc->beta_min,
                                    desc->beta_max,
                                    (uint32_t)(desc->seed & 0xFFFFFFFFull),
                                    (uint32_t)(desc->seed >> 32)};
                    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[use_simd
                                                                    ? K_PT_EPOCH_SIMD
                                                                    : K_PT_EPOCH_GLOBAL]];
                    [enc setBuffer:j_buf offset:0u atIndex:0];
                    [enc setBuffer:(h_buf != nil ? h_buf : pr.dummy) offset:0u atIndex:1];
                    [enc setBuffer:pr.j_s offset:0u atIndex:2];
                    [enc setBuffer:pr.h_s offset:0u atIndex:3];
                    [enc setBuffer:sh_aux offset:(NSUInteger)off_sp atIndex:4];
                    [enc setBuffer:pr.h_loc offset:0u atIndex:5];
                    [enc setBuffer:sh_aux offset:(NSUInteger)off_en atIndex:6];
                    [enc setBuffer:sh_aux offset:(NSUInteger)off_bt atIndex:7];
                    [enc setBuffer:sh_aux offset:(NSUInteger)off_t2r atIndex:8];
                    [enc setBuffer:sh_aux offset:(NSUInteger)off_macc atIndex:9];
                    [enc setBuffer:pr.meta_i offset:0u atIndex:10];
                    [enc setBytes:&pp length:sizeof pp atIndex:11];
                    if (use_simd) {
                        [enc setThreadgroupMemoryLength:tg_fl atIndex:0];
                        [enc setThreadgroupMemoryLength:tg_sp atIndex:1];
                        [enc dispatchThreadgroups:MTLSizeMake(split, 1u, 1u)
                            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
                    } else {
                        [enc dispatchThreadgroups:MTLSizeMake(split, 1u, 1u)
                            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
                    }
                    [enc endEncoding];

                    const uint64_t sig = need_ts ? 0ull : ++ctx->signal;
                    if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
                    [cb commit];

                    const uint64_t ct0 = bm_cpu_now_ns();
                    bm_status cst = bm_comb_cpu_pt_epoch_range(
                        n, desc->seed, se, J_s, h_s, beta_of_rep, t2r,
                        (uint32_t)split, R, sw, step_sw, cpu_sp, cpu_fl,
                        energies_d, cpu_macc, nt);
                    tot_cpu_ns += bm_cpu_now_ns() - ct0;

                    if (need_ts) {
                        [cb waitUntilCompleted];
                        if (cb.status != MTLCommandBufferStatusCompleted) {
                            st = BM_ERR_GPU;
                        } else if (cb.GPUEndTime > cb.GPUStartTime &&
                                   cb.GPUStartTime > 0.0) {
                            tot_gns += (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                        }
                    } else {
                        st = wait_event_spin(ctx, sig);
                        if (st != BM_OK) [cb waitUntilCompleted];
                        else if (cb.status == MTLCommandBufferStatusError) st = BM_ERR_GPU;
                    }
                    st = merge_err(st, cst);
                    if (st != BM_OK) break;

                    // Gather GPU replica energies for exact full-ladder replica exchange.
                    const float *gen = (const float *)(aux_base + off_en);
                    for (uint32_t r = 0u; r < (uint32_t)split; r++) {
                        energies_d[r] = (double)gen[2u * r] + (double)gen[2u * r + 1u];
                    }
                    sw += step_sw;
                    if (sw < desc->sweeps && sw_int <= desc->sweeps) {
                        bm_comb_pt_swap_step(R, desc->seed, swap_idx++, se, betas_d,
                                             energies_d, r2t, t2r, beta_of_rep);
                    }
                }
                const uint64_t wall_ns = bm_cpu_now_ns() - t_wall0;

                if (st == BM_OK) {
                    const int8_t *gsp = (const int8_t *)(aux_base + off_sp);
                    const float *gmacc = (const float *)(aux_base + off_macc);
                    int8_t *sp_out = (int8_t *)sp_buf.contents;
                    float *en_out = (float *)en_buf.contents;
                    float *mn_out = mn_buf != nil ? (float *)mn_buf.contents : NULL;
                    for (uint32_t t = 0u; t < R; t++) {
                        const uint32_t r = r2t[t];
                        const int8_t *sr = (r < (uint32_t)split)
                                               ? (gsp + (size_t)r * n)
                                               : (cpu_sp + (size_t)r * n);
                        memcpy(sp_out + (size_t)t * n, sr, n);
                        const double exact_e =
                            bm_comb_cpu_pt_exact_energy(n, J_s, h_s, sr);
                        const float ef = (float)ldexp(exact_e, se);
                        en_out[t] = ef;
                        if (!isfinite(ef)) st = BM_ERR_NONFINITE;
                        if (mn_out != NULL) {
                            const float mf = (float)ldexp(
                                ((double)gmacc[t] + cpu_macc[t]) /
                                    (double)desc->sweeps,
                                se);
                            mn_out[t] = mf;
                            if (!isfinite(mf)) st = BM_ERR_NONFINITE;
                        }
                    }
                    if (st == BM_OK) {
                        hetero_record_split(ctx, COP_PT, key, (double)work, split,
                                            R, (uint64_t)tot_gns, tot_cpu_ns,
                                            wall_ns, need_ts);
                    }
                }
                free(J_own);
                free(h_own);
                free(cpu_sp);
                free(cpu_fl);
                free(betas_d);
                free(beta_of_rep);
                free(energies_d);
                free(cpu_macc);
                free(r2t);
                free(t2r);
                pthread_mutex_unlock(&ctx->lock);
                if (st != BM_OK) return st;

                const float *en = (const float *)en_buf.contents;
                uint32_t bi = 0u;
                for (uint32_t t = 1u; t < R; t++) {
                    if (en[t] < en[bi]) bi = t;
                }
                if (ben_buf != nil) *(float *)ben_buf.contents = en[bi];
                if (bsp_buf != nil) {
                    memcpy(bsp_buf.contents,
                           (const uint8_t *)sp_buf.contents + (size_t)bi * n, n);
                }
                if (info != NULL) {
                    info->gpu_items = split;
                    info->cpu_items = R - split;
                    info->gpu_ns = tot_gns;
                    host_stats_f32(en, R, &info->output_rms, &info->output_peak);
                    info->best_value = (double)en[bi];
                    info->best_index = bi;
                    info->converged_count = R;
                }
                return BM_OK;
            }
        }

        // Pure single-CB GPU path (supports Private buffers!).
        pt_prep_s pr;
        st = pt_prep(ctx->dev, ctx->sync_sc, n, R, h_buf != nil, 0, &pr);
        id<MTLBuffer> sum_sc =
            (st == BM_OK && info != NULL)
                ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                : nil;
        if (st != BM_OK || (info != NULL && sum_sc == nil)) {
            pthread_mutex_unlock(&ctx->lock);
            return st != BM_OK ? st : BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        pt_encode_body(enc, lazy_cache_get(ctx), &pr, desc, j_buf, 0u, h_buf, 0u,
                       init_buf, 0u, sp_buf, 0u, en_buf, 0u, mn_buf, 0u,
                       bsp_buf, 0u, ben_buf, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        if (st == BM_OK) {
            st = flags_status(((const uint32_t *)pr.meta_i.contents)[0]);
        }
        if (st == BM_OK && bump_hetero_calls) ctx->hetero[COP_PT].calls++;
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = R;
            info->cpu_items = 0u;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->best_value = (double)sm[2];
            info->converged_count = R;
            if (!is_private_buf(en_buf)) {
                const float *en = (const float *)en_buf.contents;
                uint32_t bi = 0u;
                for (uint32_t r = 1u; r < R; r++) {
                    if (en[r] < en[bi]) bi = r;
                }
                info->best_index = bi;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 3. Batched 2-Opt + Or-Opt1 TSP GPU / _encode / HETERO
// ---------------------------------------------------------------------------

static inline uint64_t tsp_g_floats(uint32_t n, uint32_t kind)
{
    if (kind == BM_COMB_TSP_COORDS_2D) return (uint64_t)n * 2ull;
    if (kind == BM_COMB_TSP_COORDS_3D) return (uint64_t)n * 3ull;
    return (uint64_t)n * (uint64_t)n;
}

typedef struct tsp_prep_s {
    id<MTLBuffer> se_arr, work, seen_g, st_buf, dummy;
} tsp_prep_s;

static bm_status tsp_prep(id<MTLDevice> dev, BmCombScratch *sc, uint32_t n,
                          uint32_t b_cnt, int batched_g, tsp_prep_s *out)
{
    const uint64_t n_geom = batched_g ? (uint64_t)b_cnt : 1ull;
    const uint64_t w_b =
        (n > 1024u) ? (uint64_t)b_cnt * ((uint64_t)n + 4ull) * 16ull : 64ull;
    const uint64_t s_b =
        (n > 1024u) ? (uint64_t)b_cnt * div_up_u32(n, 32u) * 4ull : 64ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, n_geom * 4ull) || !scratch_add(&tot, w_b) ||
        !scratch_add(&tot, s_b) || !scratch_add(&tot, 128ull)) {
        return BM_ERR_MEMORY;
    }
    out->se_arr = ensure_priv(sc, dev, SC_P_0, n_geom * 4ull);
    out->work = ensure_priv(sc, dev, SC_P_1, w_b);
    out->seen_g = ensure_priv(sc, dev, SC_P_2, s_b);
    out->st_buf = ensure_sh(sc, dev, SC_S_META_I, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    if (out->se_arr == nil || out->work == nil || out->seen_g == nil ||
        out->st_buf == nil || out->dummy == nil) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static void tsp_encode_body(id<MTLComputeCommandEncoder> enc, comb_gpu_cache *c,
                            const tsp_prep_s *pr, const bm_comb_tsp_desc *desc,
                            uint32_t b_cnt, uint32_t b_base,
                            id<MTLBuffer> g_buf, size_t g_off,
                            id<MTLBuffer> it_buf, size_t it_off,
                            id<MTLBuffer> t_buf, size_t t_off,
                            id<MTLBuffer> l_buf, size_t l_off,
                            id<MTLBuffer> cv_buf, size_t cv_off,
                            id<MTLBuffer> ir_buf, size_t ir_off,
                            id<MTLBuffer> sum_buf, size_t sum_off)
{
    const uint32_t n = desc->n;
    const uint32_t zcnt = 4u;
    [enc setComputePipelineState:c->pso[K_MF_ZERO]];
    [enc setBuffer:pr->st_buf offset:0u atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    const int batched_g = (desc->flags & BM_COMB_TSP_FLAG_BATCHED_GEOM) != 0u;
    comb_tsp_p p = {n,
                    b_cnt,
                    b_base,
                    desc->max_iters == 0u ? 4u * n : desc->max_iters,
                    desc->input_kind,
                    desc->flags,
                    it_buf != nil ? 1u : 0u,
                    cv_buf != nil ? 1u : 0u,
                    ir_buf != nil ? 1u : 0u,
                    (uint32_t)(desc->seed & 0xFFFFFFFFull),
                    (uint32_t)(desc->seed >> 32),
                    0u};
    [enc setComputePipelineState:c->pso[K_TSP_SCAN]];
    [enc setBuffer:g_buf offset:g_off atIndex:0];
    [enc setBuffer:pr->se_arr offset:0u atIndex:1];
    [enc setBuffer:pr->st_buf offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(batched_g ? b_cnt : 1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    if (n <= 1024u) {
        [enc setComputePipelineState:c->pso[K_TSP_TG]];
        [enc setBuffer:g_buf offset:g_off atIndex:0];
        [enc setBuffer:(it_buf != nil ? it_buf : pr->dummy)
                offset:(it_buf != nil ? it_off : 0u)
               atIndex:1];
        [enc setBuffer:pr->se_arr offset:0u atIndex:2];
        [enc setBuffer:t_buf offset:t_off atIndex:3];
        [enc setBuffer:l_buf offset:l_off atIndex:4];
        [enc setBuffer:(cv_buf != nil ? cv_buf : pr->dummy)
                offset:(cv_buf != nil ? cv_off : 0u)
               atIndex:5];
        [enc setBuffer:(ir_buf != nil ? ir_buf : pr->dummy)
                offset:(ir_buf != nil ? ir_off : 0u)
               atIndex:6];
        [enc setBuffer:pr->st_buf offset:0u atIndex:7];
        [enc setBytes:&p length:sizeof p atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(b_cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_TSP_GLOBAL]];
        [enc setBuffer:g_buf offset:g_off atIndex:0];
        [enc setBuffer:(it_buf != nil ? it_buf : pr->dummy)
                offset:(it_buf != nil ? it_off : 0u)
               atIndex:1];
        [enc setBuffer:pr->se_arr offset:0u atIndex:2];
        [enc setBuffer:t_buf offset:t_off atIndex:3];
        [enc setBuffer:l_buf offset:l_off atIndex:4];
        [enc setBuffer:(cv_buf != nil ? cv_buf : pr->dummy)
                offset:(cv_buf != nil ? cv_off : 0u)
               atIndex:5];
        [enc setBuffer:(ir_buf != nil ? ir_buf : pr->dummy)
                offset:(ir_buf != nil ? ir_off : 0u)
               atIndex:6];
        [enc setBuffer:pr->st_buf offset:0u atIndex:7];
        [enc setBuffer:pr->work offset:0u atIndex:8];
        [enc setBuffer:pr->seen_g offset:0u atIndex:9];
        [enc setBytes:&p length:sizeof p atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(b_cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
    }

    if (sum_buf != nil) {
        comb_sum_p sp = {b_cnt, 0u, 0u, 0u, 0u, 1u, 0u, 0u};
        encode_summary(enc, c, pr->dummy, l_buf, l_off, nil, 0u, nil, 0u, nil,
                       0u, nil, 0u, nil, 0u, sum_buf, sum_off, pr->st_buf, sp);
    }
}

bm_status bm_gpu_comb_tsp_2opt_f32_encode(
    bm_gpu_comb *ctx, void *cb_ptr, const bm_comb_tsp_desc *desc,
    void *geom_ptr, size_t geom_off, void *init_ptr, size_t init_off,
    void *tours_ptr, size_t tours_off, void *len_ptr, size_t len_off,
    void *conv_ptr, size_t conv_off, void *it_ptr, size_t it_off,
    void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || geom_ptr == NULL ||
        tours_ptr == NULL || len_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_tsp_desc_check(desc);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> g_buf = (__bridge id<MTLBuffer>)geom_ptr;
        id<MTLBuffer> init_buf = (__bridge id<MTLBuffer>)init_ptr;
        id<MTLBuffer> t_buf = (__bridge id<MTLBuffer>)tours_ptr;
        id<MTLBuffer> l_buf = (__bridge id<MTLBuffer>)len_ptr;
        id<MTLBuffer> cv_buf = (__bridge id<MTLBuffer>)conv_ptr;
        id<MTLBuffer> ir_buf = (__bridge id<MTLBuffer>)it_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const int batched_g = (desc->flags & BM_COMB_TSP_FLAG_BATCHED_GEOM) != 0u;
        const uint64_t g_b = tsp_g_floats(desc->n, desc->input_kind) *
                             (batched_g ? (uint64_t)desc->batch : 1ull) * 4ull;
        const uint64_t t_b = (uint64_t)desc->batch * desc->n * 4ull;
        const uint64_t b_b = (uint64_t)desc->batch * 4ull;
        if (!check_range(g_buf, ctx->dev, geom_off, g_b) ||
            (init_buf != nil && !check_range(init_buf, ctx->dev, init_off, t_b)) ||
            !check_range(t_buf, ctx->dev, tours_off, t_b) ||
            !check_range(l_buf, ctx->dev, len_off, b_b) ||
            (cv_buf != nil && !check_range(cv_buf, ctx->dev, conv_off, b_b)) ||
            (ir_buf != nil && !check_range(ir_buf, ctx->dev, it_off, b_b)) ||
            (sum_buf != nil && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const comb_mtl_range outs[5] = {
            {t_buf, tours_off, t_b},
            {l_buf, len_off, b_b},
            {cv_buf, conv_off, cv_buf != nil ? b_b : 0ull},
            {ir_buf, it_off, ir_buf != nil ? b_b : 0ull},
            {sum_buf, sum_off, sum_buf != nil ? 16ull : 0ull}};
        const comb_mtl_range ins[2] = {
            {g_buf, geom_off, g_b},
            {init_buf, init_off, init_buf != nil ? t_b : 0ull}};
        if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

        BmCombScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        tsp_prep_s pr;
        st = tsp_prep(ctx->dev, sc, desc->n, desc->batch, batched_g, &pr);
        if (st != BM_OK) {
            [ctx->enc_pool recycle:sc];
            return st;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        tsp_encode_body(enc, lazy_cache_get(ctx), &pr, desc, desc->batch, 0u, g_buf,
                        geom_off, init_buf, init_off, t_buf, tours_off, l_buf,
                        len_off, cv_buf, conv_off, ir_buf, it_off, sum_buf,
                        sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_comb_tsp_2opt_f32(bm_gpu_comb *ctx,
                                   const bm_comb_tsp_desc *desc, void *geom_ptr,
                                   void *init_ptr, void *tours_ptr,
                                   void *len_ptr, void *conv_ptr, void *it_ptr,
                                   const bm_comb_params *params,
                                   bm_comb_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || geom_ptr == NULL || tours_ptr == NULL ||
        len_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_params_check(params);
    if (st != BM_OK) return st;
    st = bm_comb_tsp_desc_check(desc);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> g_buf = (__bridge id<MTLBuffer>)geom_ptr;
        id<MTLBuffer> init_buf = (__bridge id<MTLBuffer>)init_ptr;
        id<MTLBuffer> t_buf = (__bridge id<MTLBuffer>)tours_ptr;
        id<MTLBuffer> l_buf = (__bridge id<MTLBuffer>)len_ptr;
        id<MTLBuffer> cv_buf = (__bridge id<MTLBuffer>)conv_ptr;
        id<MTLBuffer> ir_buf = (__bridge id<MTLBuffer>)it_ptr;

        const int batched_g = (desc->flags & BM_COMB_TSP_FLAG_BATCHED_GEOM) != 0u;
        const uint64_t g_one = tsp_g_floats(desc->n, desc->input_kind);
        const uint64_t g_b =
            g_one * (batched_g ? (uint64_t)desc->batch : 1ull) * 4ull;
        const uint64_t t_b = (uint64_t)desc->batch * desc->n * 4ull;
        const uint64_t b_b = (uint64_t)desc->batch * 4ull;
        if (!check_range(g_buf, ctx->dev, 0u, g_b) ||
            (init_buf != nil && !check_range(init_buf, ctx->dev, 0u, t_b)) ||
            !check_range(t_buf, ctx->dev, 0u, t_b) ||
            !check_range(l_buf, ctx->dev, 0u, b_b) ||
            (cv_buf != nil && !check_range(cv_buf, ctx->dev, 0u, b_b)) ||
            (ir_buf != nil && !check_range(ir_buf, ctx->dev, 0u, b_b))) {
            return BM_ERR_ARG;
        }
        const comb_mtl_range outs[4] = {
            {t_buf, 0u, t_b},
            {l_buf, 0u, b_b},
            {cv_buf, 0u, cv_buf != nil ? b_b : 0ull},
            {ir_buf, 0u, ir_buf != nil ? b_b : 0ull}};
        const comb_mtl_range ins[2] = {
            {g_buf, 0u, g_b},
            {init_buf, 0u, init_buf != nil ? t_b : 0ull}};
        if (check_mtl_overlaps(outs, 4u, ins, 2u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(g_buf) || is_private_buf(init_buf) ||
                             is_private_buf(t_buf) || is_private_buf(l_buf) ||
                             is_private_buf(cv_buf) || is_private_buf(ir_buf);
        if (has_priv &&
            (ctx->mode == BM_COMB_CPU || ctx->mode == BM_COMB_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)desc->batch * desc->n * desc->n * 4ull;
        const uint32_t nt = resolve_threads(params, work);
        bm_comb_mode eff = ctx->mode;
        if (eff == BM_COMB_AUTO) {
            eff = (!has_priv && work < 1000000ull) ? BM_COMB_CPU : BM_COMB_GPU;
        }
        const uint64_t step = lcm_u64(cacheline_step_u64((uint64_t)desc->n * 4ull), 32ull);
        if (eff == BM_COMB_HETERO && desc->batch <= step) {
            eff = (work < 1000000ull) ? BM_COMB_CPU : BM_COMB_GPU;
        }

        if (eff == BM_COMB_CPU) {
            return bm_cpu_comb_tsp_2opt_f32(
                desc, (const float *)g_buf.contents,
                init_buf != nil ? (const uint32_t *)init_buf.contents : NULL,
                (uint32_t *)t_buf.contents, (float *)l_buf.contents,
                cv_buf != nil ? (uint32_t *)cv_buf.contents : NULL,
                ir_buf != nil ? (uint32_t *)ir_buf.contents : NULL, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_COMB_HETERO) {
            const uint64_t key =
                mix_key(COP_TSP, ((uint64_t)desc->n << 32) | desc->batch,
                        ((uint64_t)desc->input_kind << 16) | desc->flags,
                        ((uint64_t)nt << 1) | (info != NULL ? 1ull : 0ull));
            const int cal_wait = hetero_want_cal_wait(ctx, COP_TSP, key);
            const double frac = hetero_choose_frac(ctx, COP_TSP, key);
            uint64_t split = choose_gpu_items(desc->batch, frac, step);
            if (split != 0ull && hetero_alone_probe_due(ctx, COP_TSP, key)) {
                split = 0ull;
            }
            if (split == 0ull) {
                const uint64_t ct0 = bm_cpu_now_ns();
                st = bm_cpu_comb_tsp_2opt_f32(
                    desc, (const float *)g_buf.contents,
                    init_buf != nil ? (const uint32_t *)init_buf.contents : NULL,
                    (uint32_t *)t_buf.contents, (float *)l_buf.contents,
                    cv_buf != nil ? (uint32_t *)cv_buf.contents : NULL,
                    ir_buf != nil ? (uint32_t *)ir_buf.contents : NULL, params,
                    info);
                const uint64_t ct1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, COP_TSP, key, (double)work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            // Pre-validate shared geometry once for CPU scale_exp.
            int shared_se = 0;
            if (!batched_g) {
                const float *gf = (const float *)g_buf.contents;
                float mx = 0.0f;
                int bad_r = 0;
                for (uint64_t k = 0ull; k < g_one; k++) {
                    const float v = gf[k];
                    if (!isfinite(v)) {
                        pthread_mutex_unlock(&ctx->lock);
                        return BM_ERR_NONFINITE;
                    }
                    if (desc->input_kind == BM_COMB_TSP_DIST_MAT && v < 0.0f) {
                        bad_r = 1;
                    }
                    const float a = fabsf(v);
                    if (a > mx) mx = a;
                }
                if (bad_r) {
                    pthread_mutex_unlock(&ctx->lock);
                    return BM_ERR_RANGE;
                }
                if (mx > 0.0f) (void)frexpf(mx, &shared_se);
            }

            tsp_prep_s pr;
            st = tsp_prep(ctx->dev, ctx->sync_sc, desc->n, (uint32_t)split,
                          batched_g, &pr);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            tsp_encode_body(enc, lazy_cache_get(ctx), &pr, desc, (uint32_t)split, 0u,
                            g_buf, 0u, init_buf, 0u, t_buf, 0u, l_buf, 0u,
                            cv_buf, 0u, ir_buf, 0u, nil, 0u);
            [enc endEncoding];

            const uint64_t t_wall0 = bm_cpu_now_ns();
            const int need_ts = cal_wait || (info != NULL);
            const uint64_t sig = need_ts ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_comb_cpu_tsp_range(
                desc, (const float *)g_buf.contents,
                init_buf != nil ? (const uint32_t *)init_buf.contents : NULL,
                shared_se, (uint32_t)split, desc->batch,
                (uint32_t *)t_buf.contents, (float *)l_buf.contents,
                cv_buf != nil ? (uint32_t *)cv_buf.contents : NULL,
                ir_buf != nil ? (uint32_t *)ir_buf.contents : NULL, nt);
            const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;

            double gns = 0.0;
            bm_status gst = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gst = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) gst = BM_ERR_GPU;
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - t_wall0;
            if (gst == BM_OK) {
                gst = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
            }
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                hetero_record_split(ctx, COP_TSP, key, (double)work, split,
                                    desc->batch, (uint64_t)gns, cpu_ns, wall_ns,
                                    need_ts);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;

            if (info != NULL) {
                const float *lens = (const float *)l_buf.contents;
                const uint32_t *cv =
                    cv_buf != nil ? (const uint32_t *)cv_buf.contents : NULL;
                uint32_t bi = 0u, cc = 0u;
                for (uint32_t b = 0u; b < desc->batch; b++) {
                    if (lens[b] < lens[bi]) bi = b;
                    if (cv != NULL && cv[b] != 0u) cc++;
                }
                info->gpu_items = split;
                info->cpu_items = desc->batch - split;
                info->gpu_ns = gns;
                host_stats_f32(lens, desc->batch, &info->output_rms,
                               &info->output_peak);
                info->best_value = (double)lens[bi];
                info->best_index = bi;
                info->converged_count = cv != NULL ? cc : desc->batch;
            }
            return BM_OK;
        }

        // Pure GPU path.
        tsp_prep_s pr;
        st = tsp_prep(ctx->dev, ctx->sync_sc, desc->n, desc->batch, batched_g,
                      &pr);
        id<MTLBuffer> sum_sc =
            (st == BM_OK && info != NULL)
                ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                : nil;
        if (st != BM_OK || (info != NULL && sum_sc == nil)) {
            pthread_mutex_unlock(&ctx->lock);
            return st != BM_OK ? st : BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        tsp_encode_body(enc, lazy_cache_get(ctx), &pr, desc, desc->batch, 0u, g_buf, 0u,
                        init_buf, 0u, t_buf, 0u, l_buf, 0u, cv_buf, 0u, ir_buf,
                        0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        if (st == BM_OK) {
            st = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
        }
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = desc->batch;
            info->cpu_items = 0u;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->best_value = (double)sm[2];
            info->converged_count = desc->batch;
            if (!is_private_buf(l_buf)) {
                const float *lens = (const float *)l_buf.contents;
                uint32_t bi = 0u;
                for (uint32_t b = 1u; b < desc->batch; b++) {
                    if (lens[b] < lens[bi]) bi = b;
                }
                info->best_index = bi;
            }
            if (cv_buf != nil && !is_private_buf(cv_buf)) {
                const uint32_t *cv = (const uint32_t *)cv_buf.contents;
                uint32_t cc = 0u;
                for (uint32_t b = 0u; b < desc->batch; b++) cc += (cv[b] != 0u);
                info->converged_count = cc;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 4. Batched Exact Primal-Dual LAP GPU / _encode / HETERO
// ---------------------------------------------------------------------------

typedef struct lap_prep_s {
    id<MTLBuffer> work_f, work_i, st_buf, dummy;
} lap_prep_s;

static bm_status lap_prep(id<MTLDevice> dev, BmCombScratch *sc, uint32_t n,
                          uint32_t b_cnt, lap_prep_s *out)
{
    const uint64_t wf_b = (n > 512u) ? (uint64_t)b_cnt * n * 12ull : 64ull;
    const uint64_t wi_b = (n > 512u) ? (uint64_t)b_cnt * n * 20ull : 64ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, wf_b) || !scratch_add(&tot, wi_b) ||
        !scratch_add(&tot, 128ull)) {
        return BM_ERR_MEMORY;
    }
    out->work_f = ensure_priv(sc, dev, SC_P_0, wf_b);
    out->work_i = ensure_priv(sc, dev, SC_P_1, wi_b);
    out->st_buf = ensure_sh(sc, dev, SC_S_META_I, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    if (out->work_f == nil || out->work_i == nil || out->st_buf == nil ||
        out->dummy == nil) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static void lap_encode_body(id<MTLComputeCommandEncoder> enc, comb_gpu_cache *c,
                            const lap_prep_s *pr, uint32_t n, uint32_t b_cnt,
                            id<MTLBuffer> c_buf, size_t c_off,
                            id<MTLBuffer> a_buf, size_t a_off,
                            id<MTLBuffer> u_buf, size_t u_off,
                            id<MTLBuffer> v_buf, size_t v_off,
                            id<MTLBuffer> tot_buf, size_t tot_off,
                            id<MTLBuffer> sum_buf, size_t sum_off)
{
    const uint32_t zcnt = 4u;
    [enc setComputePipelineState:c->pso[K_MF_ZERO]];
    [enc setBuffer:pr->st_buf offset:0u atIndex:0];
    [enc setBytes:&zcnt length:sizeof zcnt atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    comb_lap_p p = {n, b_cnt, u_buf != nil ? 1u : 0u, v_buf != nil ? 1u : 0u};
    if (n <= 128u) {
        const int kid =
            n <= 32u ? K_LAP_SIMD32 : (n <= 64u ? K_LAP_SIMD64 : K_LAP_SIMD128);
        [enc setComputePipelineState:c->pso[kid]];
        [enc setBuffer:c_buf offset:c_off atIndex:0];
        [enc setBuffer:a_buf offset:a_off atIndex:1];
        [enc setBuffer:(u_buf != nil ? u_buf : pr->dummy)
                offset:(u_buf != nil ? u_off : 0u)
               atIndex:2];
        [enc setBuffer:(v_buf != nil ? v_buf : pr->dummy)
                offset:(v_buf != nil ? v_off : 0u)
               atIndex:3];
        [enc setBuffer:tot_buf offset:tot_off atIndex:4];
        [enc setBuffer:pr->st_buf offset:0u atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(b_cnt, 4u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];
    } else if (n <= 512u) {
        [enc setComputePipelineState:c->pso[K_LAP_TG512]];
        [enc setBuffer:c_buf offset:c_off atIndex:0];
        [enc setBuffer:a_buf offset:a_off atIndex:1];
        [enc setBuffer:(u_buf != nil ? u_buf : pr->dummy)
                offset:(u_buf != nil ? u_off : 0u)
               atIndex:2];
        [enc setBuffer:(v_buf != nil ? v_buf : pr->dummy)
                offset:(v_buf != nil ? v_off : 0u)
               atIndex:3];
        [enc setBuffer:tot_buf offset:tot_off atIndex:4];
        [enc setBuffer:pr->st_buf offset:0u atIndex:5];
        [enc setBytes:&p length:sizeof p atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(b_cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_LAP_GLOBAL]];
        [enc setBuffer:c_buf offset:c_off atIndex:0];
        [enc setBuffer:a_buf offset:a_off atIndex:1];
        [enc setBuffer:(u_buf != nil ? u_buf : pr->dummy)
                offset:(u_buf != nil ? u_off : 0u)
               atIndex:2];
        [enc setBuffer:(v_buf != nil ? v_buf : pr->dummy)
                offset:(v_buf != nil ? v_off : 0u)
               atIndex:3];
        [enc setBuffer:tot_buf offset:tot_off atIndex:4];
        [enc setBuffer:pr->st_buf offset:0u atIndex:5];
        [enc setBuffer:pr->work_f offset:0u atIndex:6];
        [enc setBuffer:pr->work_i offset:0u atIndex:7];
        [enc setBytes:&p length:sizeof p atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(b_cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
    }

    if (sum_buf != nil) {
        comb_sum_p sp = {b_cnt, 0u, 0u, 0u, 0u, 1u, 0u, 0u};
        encode_summary(enc, c, pr->dummy, tot_buf, tot_off, nil, 0u, nil, 0u,
                       nil, 0u, nil, 0u, nil, 0u, sum_buf, sum_off, pr->st_buf,
                       sp);
    }
}

bm_status bm_gpu_comb_lap_f32_encode(
    bm_gpu_comb *ctx, void *cb_ptr, const bm_comb_lap_desc *desc,
    void *cost_ptr, size_t cost_off, void *assign_ptr, size_t assign_off,
    void *u_ptr, size_t u_off, void *v_ptr, size_t v_off, void *tot_ptr,
    size_t tot_off, void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || cost_ptr == NULL ||
        assign_ptr == NULL || tot_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_lap_desc_check(desc);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> c_buf = (__bridge id<MTLBuffer>)cost_ptr;
        id<MTLBuffer> a_buf = (__bridge id<MTLBuffer>)assign_ptr;
        id<MTLBuffer> u_buf = (__bridge id<MTLBuffer>)u_ptr;
        id<MTLBuffer> v_buf = (__bridge id<MTLBuffer>)v_ptr;
        id<MTLBuffer> tot_buf = (__bridge id<MTLBuffer>)tot_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        uint64_t c_b = 0ull;
        if (mul_u64_ovf((uint64_t)desc->batch * desc->n,
                        (uint64_t)desc->n * 4ull, &c_b)) {
            return BM_ERR_RANGE;
        }
        const uint64_t vn_b = (uint64_t)desc->batch * desc->n * 4ull;
        const uint64_t b_b = (uint64_t)desc->batch * 4ull;
        if (!check_range(c_buf, ctx->dev, cost_off, c_b) ||
            !check_range(a_buf, ctx->dev, assign_off, vn_b) ||
            (u_buf != nil && !check_range(u_buf, ctx->dev, u_off, vn_b)) ||
            (v_buf != nil && !check_range(v_buf, ctx->dev, v_off, vn_b)) ||
            !check_range(tot_buf, ctx->dev, tot_off, b_b) ||
            (sum_buf != nil && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const comb_mtl_range outs[5] = {
            {a_buf, assign_off, vn_b},
            {u_buf, u_off, u_buf != nil ? vn_b : 0ull},
            {v_buf, v_off, v_buf != nil ? vn_b : 0ull},
            {tot_buf, tot_off, b_b},
            {sum_buf, sum_off, sum_buf != nil ? 16ull : 0ull}};
        const comb_mtl_range ins[1] = {{c_buf, cost_off, c_b}};
        if (check_mtl_overlaps(outs, 5u, ins, 1u)) return BM_ERR_ARG;

        BmCombScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        lap_prep_s pr;
        st = lap_prep(ctx->dev, sc, desc->n, desc->batch, &pr);
        if (st != BM_OK) {
            [ctx->enc_pool recycle:sc];
            return st;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        lap_encode_body(enc, lazy_cache_get(ctx), &pr, desc->n, desc->batch, c_buf,
                        cost_off, a_buf, assign_off, u_buf, u_off, v_buf, v_off,
                        tot_buf, tot_off, sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_comb_lap_f32(bm_gpu_comb *ctx, const bm_comb_lap_desc *desc,
                              void *cost_ptr, void *assign_ptr, void *u_ptr,
                              void *v_ptr, void *tot_ptr,
                              const bm_comb_params *params, bm_comb_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || cost_ptr == NULL || assign_ptr == NULL ||
        tot_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_params_check(params);
    if (st != BM_OK) return st;
    st = bm_comb_lap_desc_check(desc);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> c_buf = (__bridge id<MTLBuffer>)cost_ptr;
        id<MTLBuffer> a_buf = (__bridge id<MTLBuffer>)assign_ptr;
        id<MTLBuffer> u_buf = (__bridge id<MTLBuffer>)u_ptr;
        id<MTLBuffer> v_buf = (__bridge id<MTLBuffer>)v_ptr;
        id<MTLBuffer> tot_buf = (__bridge id<MTLBuffer>)tot_ptr;

        uint64_t c_b = 0ull;
        if (mul_u64_ovf((uint64_t)desc->batch * desc->n,
                        (uint64_t)desc->n * 4ull, &c_b)) {
            return BM_ERR_RANGE;
        }
        const uint64_t vn_b = (uint64_t)desc->batch * desc->n * 4ull;
        const uint64_t b_b = (uint64_t)desc->batch * 4ull;
        if (!check_range(c_buf, ctx->dev, 0u, c_b) ||
            !check_range(a_buf, ctx->dev, 0u, vn_b) ||
            (u_buf != nil && !check_range(u_buf, ctx->dev, 0u, vn_b)) ||
            (v_buf != nil && !check_range(v_buf, ctx->dev, 0u, vn_b)) ||
            !check_range(tot_buf, ctx->dev, 0u, b_b)) {
            return BM_ERR_ARG;
        }
        const comb_mtl_range outs[4] = {
            {a_buf, 0u, vn_b},
            {u_buf, 0u, u_buf != nil ? vn_b : 0ull},
            {v_buf, 0u, v_buf != nil ? vn_b : 0ull},
            {tot_buf, 0u, b_b}};
        const comb_mtl_range ins[1] = {{c_buf, 0u, c_b}};
        if (check_mtl_overlaps(outs, 4u, ins, 1u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(c_buf) || is_private_buf(a_buf) ||
                             is_private_buf(u_buf) || is_private_buf(v_buf) ||
                             is_private_buf(tot_buf);
        if (has_priv &&
            (ctx->mode == BM_COMB_CPU || ctx->mode == BM_COMB_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)desc->batch * desc->n * desc->n * desc->n;
        const uint32_t nt = resolve_threads(params, work);
        bm_comb_mode eff = ctx->mode;
        // One threadgroup per instance, so the GPU's LAP win scales with batch,
        // not with the per-instance n^3: measured, the two engines cross where
        // batch * n reaches 8192 below n = 512 and 16384 above it, because the
        // small matrices are the ones a batch of threadgroups finishes fastest.
        const uint64_t span = (uint64_t)desc->batch * (uint64_t)desc->n;
        const uint64_t span_need = desc->n >= 512u ? 16384ull : 8192ull;
        const int gpu_wins = desc->n >= 32u && desc->batch >= 24u &&
                             span >= span_need;
        if (eff == BM_COMB_AUTO) {
            eff = (!has_priv && gpu_wins) ? BM_COMB_GPU : BM_COMB_CPU;
        }
        const uint64_t step =
            lcm_u64(cacheline_step_u64((uint64_t)desc->n * 4ull), 32ull);
        if (eff == BM_COMB_HETERO && desc->batch <= step) {
            eff = (work < 1000000ull) ? BM_COMB_CPU : BM_COMB_GPU;
        }

        if (eff == BM_COMB_CPU) {
            return bm_cpu_comb_lap_f32(
                desc, (const float *)c_buf.contents, (uint32_t *)a_buf.contents,
                u_buf != nil ? (float *)u_buf.contents : NULL,
                v_buf != nil ? (float *)v_buf.contents : NULL,
                (float *)tot_buf.contents, params, info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_COMB_HETERO) {
            const uint64_t key =
                mix_key(COP_LAP, ((uint64_t)desc->n << 32) | desc->batch,
                        (uint64_t)(u_buf != nil) | ((uint64_t)(v_buf != nil) << 1),
                        ((uint64_t)nt << 1) | (info != NULL ? 1ull : 0ull));
            const int cal_wait = hetero_want_cal_wait(ctx, COP_LAP, key);
            const double frac = hetero_choose_frac(ctx, COP_LAP, key);
            uint64_t split = choose_gpu_items(desc->batch, frac, step);
            if (split != 0ull && hetero_alone_probe_due(ctx, COP_LAP, key)) {
                split = 0ull;
            }
            if (split == 0ull) {
                const uint64_t ct0 = bm_cpu_now_ns();
                st = bm_cpu_comb_lap_f32(
                    desc, (const float *)c_buf.contents,
                    (uint32_t *)a_buf.contents,
                    u_buf != nil ? (float *)u_buf.contents : NULL,
                    v_buf != nil ? (float *)v_buf.contents : NULL,
                    (float *)tot_buf.contents, params, info);
                const uint64_t ct1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, COP_LAP, key, (double)work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            lap_prep_s pr;
            st = lap_prep(ctx->dev, ctx->sync_sc, desc->n, (uint32_t)split, &pr);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            lap_encode_body(enc, lazy_cache_get(ctx), &pr, desc->n, (uint32_t)split,
                            c_buf, 0u, a_buf, 0u, u_buf, 0u, v_buf, 0u, tot_buf,
                            0u, nil, 0u);
            [enc endEncoding];

            const uint64_t t_wall0 = bm_cpu_now_ns();
            const int need_ts = cal_wait || (info != NULL);
            const uint64_t sig = need_ts ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_comb_cpu_lap_range(
                desc->n, (const float *)c_buf.contents, (uint32_t)split,
                desc->batch, (uint32_t *)a_buf.contents,
                u_buf != nil ? (float *)u_buf.contents : NULL,
                v_buf != nil ? (float *)v_buf.contents : NULL,
                (float *)tot_buf.contents, nt);
            const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;

            double gns = 0.0;
            bm_status gst = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gst = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) gst = BM_ERR_GPU;
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - t_wall0;
            if (gst == BM_OK) {
                gst = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
            }
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                hetero_record_split(ctx, COP_LAP, key, (double)work, split,
                                    desc->batch, (uint64_t)gns, cpu_ns, wall_ns,
                                    need_ts);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;

            if (info != NULL) {
                const float *tot = (const float *)tot_buf.contents;
                uint32_t bi = 0u;
                for (uint32_t b = 1u; b < desc->batch; b++) {
                    if (tot[b] < tot[bi]) bi = b;
                }
                info->gpu_items = split;
                info->cpu_items = desc->batch - split;
                info->gpu_ns = gns;
                host_stats_f32(tot, desc->batch, &info->output_rms,
                               &info->output_peak);
                info->best_value = (double)tot[bi];
                info->best_index = bi;
                info->converged_count = desc->batch;
            }
            return BM_OK;
        }

        // Pure GPU path.
        lap_prep_s pr;
        st = lap_prep(ctx->dev, ctx->sync_sc, desc->n, desc->batch, &pr);
        id<MTLBuffer> sum_sc =
            (st == BM_OK && info != NULL)
                ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                : nil;
        if (st != BM_OK || (info != NULL && sum_sc == nil)) {
            pthread_mutex_unlock(&ctx->lock);
            return st != BM_OK ? st : BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        lap_encode_body(enc, lazy_cache_get(ctx), &pr, desc->n, desc->batch, c_buf, 0u,
                        a_buf, 0u, u_buf, 0u, v_buf, 0u, tot_buf, 0u, sum_sc,
                        0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        if (st == BM_OK) {
            st = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
        }
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = desc->batch;
            info->cpu_items = 0u;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->best_value = (double)sm[2];
            info->converged_count = desc->batch;
            if (!is_private_buf(tot_buf)) {
                const float *tot = (const float *)tot_buf.contents;
                uint32_t bi = 0u;
                for (uint32_t b = 1u; b < desc->batch; b++) {
                    if (tot[b] < tot[bi]) bi = b;
                }
                info->best_index = bi;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 5. Batched Multi-Restart ProbSAT / WalkSAT GPU / _encode / HETERO
// ---------------------------------------------------------------------------

static inline size_t sat_tg_bytes(uint32_t nv, uint32_t nc)
{
    const size_t vw = div_up_u32(nv, 32u);
    const size_t uw = div_up_u32(nc, 32u);
    const size_t nb = div_up_u32((uint32_t)uw, 32u);
    const size_t o_u = ((vw * 4u) + 15u) & ~(size_t)15u;
    const size_t o_b = o_u + (((uw * 4u) + 15u) & ~(size_t)15u);
    const size_t o_s = o_b + (((nb * 4u) + 15u) & ~(size_t)15u);
    return ((o_s + (size_t)nc * 2u) + 15u) & ~(size_t)15u;
}

// The threadgroup kernel keeps the whole clause state in SRAM and is the only
// SAT kernel that gets close to the CPU engine; the global kernel carries a
// per-replica weight table instead.
static int sat_tg_fits(uint32_t nv, uint32_t nc)
{
    return nv <= 4096u && nc <= 12288u && sat_tg_bytes(nv, nc) <= 32768u;
}

typedef struct sat_prep_s {
    id<MTLBuffer> clean_lits, clean_len, occ_cnt, occ_ptr, occ_cur, occ_clause;
    id<MTLBuffer> w_tab, work_u32, st_buf, dummy;
    int use_tg;
    size_t tg_len;
} sat_prep_s;

// AUTO / HETERO engine choice. A restart is one 32-lane simdgroup whose flip
// loop runs serial in lane 0, so the GPU only pays once the restart set is
// several times wider than the CPU threads: at ten cores every measured row
// below 256 restarts belongs to the CPU (the CPU costs 12.4x less at 8
// restarts, 5.6x less at 16, and still wins at 128) and the GPU is ahead from
// 256 restarts up, 1.1-3.6x. Two conditions keep the rest with the CPU: the
// global kernel (formula too big for SRAM) is slower than the CPU engine at
// every restart count measured, 128 to 2048, and a formula of nothing but unit
// clauses (nnz == n_clauses) leaves the CPU almost nothing to walk, so the GPU
// loses 2.0x there at 256 restarts.
#define SAT_GPU_MIN_REPLICAS 256u

static int sat_wants_gpu(const bm_comb_sat_desc *desc)
{
    const uint32_t nv = desc->n_vars, nc = desc->n_clauses;
    if (nv == 0u || nc == 0u || desc->replicas < SAT_GPU_MIN_REPLICAS) {
        return 0;
    }
    if (desc->nnz <= nc) return 0;
    return sat_tg_fits(nv, nc);
}

static bm_status sat_prep_gpu(id<MTLDevice> dev, BmCombScratch *sc,
                              const bm_comb_sat_desc *desc, uint32_t r_cnt,
                              sat_prep_s *out)
{
    const uint32_t nv = desc->n_vars, nc = desc->n_clauses, nnz = desc->nnz;
    out->tg_len = sat_tg_bytes(nv, nc);
    out->use_tg = sat_tg_fits(nv, nc);
    const uint64_t w_b =
        (!out->use_tg) ? (uint64_t)r_cnt * nc * 12ull : 64ull;
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, (uint64_t)nnz * 4ull) ||
        !scratch_add(&tot, (uint64_t)nc * 4ull) ||
        !scratch_add(&tot, (uint64_t)2u * nv * 4ull) ||
        !scratch_add(&tot, ((uint64_t)2u * nv + 1ull) * 4ull) ||
        !scratch_add(&tot, (uint64_t)2u * nv * 4ull) ||
        !scratch_add(&tot, (uint64_t)nnz * 4ull) ||
        !scratch_add(&tot, 64ull * 4ull) || !scratch_add(&tot, w_b) ||
        !scratch_add(&tot, 128ull)) {
        return BM_ERR_MEMORY;
    }
    out->clean_lits = ensure_priv(sc, dev, SC_P_0, (uint64_t)nnz * 4ull);
    out->clean_len = ensure_priv(sc, dev, SC_P_1, (uint64_t)nc * 4ull);
    out->occ_cnt = ensure_priv(sc, dev, SC_P_2, (uint64_t)2u * nv * 4ull);
    out->occ_ptr = ensure_priv(sc, dev, SC_P_3, ((uint64_t)2u * nv + 1ull) * 4ull);
    out->occ_cur = ensure_priv(sc, dev, SC_P_4, (uint64_t)2u * nv * 4ull);
    out->occ_clause = ensure_priv(sc, dev, SC_P_5, (uint64_t)nnz * 4ull);
    out->w_tab = ensure_priv(sc, dev, SC_P_6, 64ull * 4ull);
    out->work_u32 = ensure_priv(sc, dev, SC_P_7, w_b);
    out->st_buf = ensure_sh(sc, dev, SC_S_META_I, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);
    if (out->clean_lits == nil || out->clean_len == nil ||
        out->occ_cnt == nil || out->occ_ptr == nil || out->occ_cur == nil ||
        out->occ_clause == nil || out->w_tab == nil || out->work_u32 == nil ||
        out->st_buf == nil || out->dummy == nil) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static void sat_encode_body(id<MTLComputeCommandEncoder> enc, comb_gpu_cache *c,
                            const sat_prep_s *pr, const bm_comb_sat_desc *desc,
                            uint32_t r_cnt, uint32_t r_base,
                            id<MTLBuffer> cp_buf, size_t cp_off,
                            id<MTLBuffer> cl_buf, size_t cl_off,
                            id<MTLBuffer> as_buf, size_t as_off,
                            id<MTLBuffer> un_buf, size_t un_off,
                            id<MTLBuffer> fl_buf, size_t fl_off,
                            id<MTLBuffer> bas_buf, size_t bas_off,
                            id<MTLBuffer> bun_buf, size_t bun_off,
                            id<MTLBuffer> sum_buf, size_t sum_off)
{
    const uint32_t nv = desc->n_vars, nc = desc->n_clauses;
    // Zero st_buf and occ_cnt on GPU.
    uint32_t z1 = 4u, z2 = 2u * nv;
    [enc setComputePipelineState:c->pso[K_MF_ZERO]];
    [enc setBuffer:pr->st_buf offset:0u atIndex:0];
    [enc setBytes:&z1 length:sizeof z1 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    [enc setBuffer:pr->occ_cnt offset:0u atIndex:0];
    [enc setBytes:&z2 length:sizeof z2 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(z2, COMB_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    comb_sat_p p = {nv,
                    nc,
                    desc->nnz,
                    r_cnt,
                    r_base,
                    desc->max_flips,
                    desc->mode,
                    fl_buf != nil ? 1u : 0u,
                    desc->param_cb,
                    desc->param_eps,
                    (uint32_t)(desc->seed & 0xFFFFFFFFull),
                    (uint32_t)(desc->seed >> 32)};
    [enc setComputePipelineState:c->pso[K_SAT_PREP]];
    [enc setBuffer:cp_buf offset:cp_off atIndex:0];
    [enc setBuffer:cl_buf offset:cl_off atIndex:1];
    [enc setBuffer:pr->clean_lits offset:0u atIndex:2];
    [enc setBuffer:pr->clean_len offset:0u atIndex:3];
    [enc setBuffer:pr->occ_cnt offset:0u atIndex:4];
    [enc setBuffer:pr->w_tab offset:0u atIndex:5];
    [enc setBuffer:pr->st_buf offset:0u atIndex:6];
    [enc setBytes:&p length:sizeof p atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nc, COMB_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_SAT_SCAN]];
    [enc setBuffer:pr->occ_cnt offset:0u atIndex:0];
    [enc setBuffer:pr->occ_ptr offset:0u atIndex:1];
    [enc setBuffer:pr->occ_cur offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_SAT_SCATTER]];
    [enc setBuffer:cp_buf offset:cp_off atIndex:0];
    [enc setBuffer:pr->clean_lits offset:0u atIndex:1];
    [enc setBuffer:pr->clean_len offset:0u atIndex:2];
    [enc setBuffer:pr->occ_cur offset:0u atIndex:3];
    [enc setBuffer:pr->occ_clause offset:0u atIndex:4];
    [enc setBuffer:pr->st_buf offset:0u atIndex:5];
    [enc setBytes:&p length:sizeof p atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(nc, COMB_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    if (pr->use_tg) {
        [enc setComputePipelineState:c->pso[K_SAT_TG]];
        [enc setBuffer:cp_buf offset:cp_off atIndex:0];
        [enc setBuffer:pr->clean_lits offset:0u atIndex:1];
        [enc setBuffer:pr->clean_len offset:0u atIndex:2];
        [enc setBuffer:pr->occ_ptr offset:0u atIndex:3];
        [enc setBuffer:pr->occ_clause offset:0u atIndex:4];
        [enc setBuffer:pr->w_tab offset:0u atIndex:5];
        [enc setBuffer:as_buf offset:as_off atIndex:6];
        [enc setBuffer:un_buf offset:un_off atIndex:7];
        [enc setBuffer:(fl_buf != nil ? fl_buf : pr->dummy)
                offset:(fl_buf != nil ? fl_off : 0u)
               atIndex:8];
        [enc setBuffer:pr->st_buf offset:0u atIndex:9];
        [enc setBytes:&p length:sizeof p atIndex:10];
        [enc setThreadgroupMemoryLength:pr->tg_len atIndex:0];
        [enc dispatchThreadgroups:MTLSizeMake(r_cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    } else {
        [enc setComputePipelineState:c->pso[K_SAT_GLOBAL]];
        [enc setBuffer:cp_buf offset:cp_off atIndex:0];
        [enc setBuffer:pr->clean_lits offset:0u atIndex:1];
        [enc setBuffer:pr->clean_len offset:0u atIndex:2];
        [enc setBuffer:pr->occ_ptr offset:0u atIndex:3];
        [enc setBuffer:pr->occ_clause offset:0u atIndex:4];
        [enc setBuffer:pr->w_tab offset:0u atIndex:5];
        [enc setBuffer:as_buf offset:as_off atIndex:6];
        [enc setBuffer:un_buf offset:un_off atIndex:7];
        [enc setBuffer:(fl_buf != nil ? fl_buf : pr->dummy)
                offset:(fl_buf != nil ? fl_off : 0u)
               atIndex:8];
        [enc setBuffer:pr->st_buf offset:0u atIndex:9];
        [enc setBuffer:pr->work_u32 offset:0u atIndex:10];
        [enc setBytes:&p length:sizeof p atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(r_cnt, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    if (bas_buf != nil || bun_buf != nil || sum_buf != nil) {
        comb_sum_p sp = {r_cnt,
                         nv,
                         2u,
                         bas_buf != nil ? 1u : 0u,
                         bun_buf != nil ? 1u : 0u,
                         sum_buf != nil ? 1u : 0u,
                         0u,
                         0u};
        encode_summary(enc, c, pr->dummy, nil, 0u, un_buf, un_off, as_buf,
                       as_off, bas_buf, bas_off, nil, 0u, bun_buf, bun_off,
                       sum_buf, sum_off, pr->st_buf, sp);
    }
}

bm_status bm_gpu_comb_sat_u32_encode(
    bm_gpu_comb *ctx, void *cb_ptr, const bm_comb_sat_desc *desc, void *cp_ptr,
    size_t cp_off, void *cl_ptr, size_t cl_off, void *as_ptr, size_t as_off,
    void *un_ptr, size_t un_off, void *fl_ptr, size_t fl_off, void *bas_ptr,
    size_t bas_off, void *bun_ptr, size_t bun_off, void *sum_ptr,
    size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || cp_ptr == NULL ||
        cl_ptr == NULL || as_ptr == NULL || un_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_sat_desc_check(desc);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> cp_buf = (__bridge id<MTLBuffer>)cp_ptr;
        id<MTLBuffer> cl_buf = (__bridge id<MTLBuffer>)cl_ptr;
        id<MTLBuffer> as_buf = (__bridge id<MTLBuffer>)as_ptr;
        id<MTLBuffer> un_buf = (__bridge id<MTLBuffer>)un_ptr;
        id<MTLBuffer> fl_buf = (__bridge id<MTLBuffer>)fl_ptr;
        id<MTLBuffer> bas_buf = (__bridge id<MTLBuffer>)bas_ptr;
        id<MTLBuffer> bun_buf = (__bridge id<MTLBuffer>)bun_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint64_t cp_b = ((uint64_t)desc->n_clauses + 1ull) * 4ull;
        const uint64_t cl_b = (uint64_t)desc->nnz * 4ull;
        const uint64_t as_b = (uint64_t)desc->replicas * desc->n_vars;
        const uint64_t r_b = (uint64_t)desc->replicas * 4ull;
        if (!check_range(cp_buf, ctx->dev, cp_off, cp_b) ||
            !check_range(cl_buf, ctx->dev, cl_off, cl_b) ||
            !check_range(as_buf, ctx->dev, as_off, as_b) ||
            !check_range(un_buf, ctx->dev, un_off, r_b) ||
            (fl_buf != nil && !check_range(fl_buf, ctx->dev, fl_off, r_b)) ||
            (bas_buf != nil && !check_range(bas_buf, ctx->dev, bas_off, desc->n_vars)) ||
            (bun_buf != nil && !check_range(bun_buf, ctx->dev, bun_off, 4ull)) ||
            (sum_buf != nil && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const comb_mtl_range outs[6] = {
            {as_buf, as_off, as_b},
            {un_buf, un_off, r_b},
            {fl_buf, fl_off, fl_buf != nil ? r_b : 0ull},
            {bas_buf, bas_off, bas_buf != nil ? (uint64_t)desc->n_vars : 0ull},
            {bun_buf, bun_off, bun_buf != nil ? 4ull : 0ull},
            {sum_buf, sum_off, sum_buf != nil ? 16ull : 0ull}};
        const comb_mtl_range ins[2] = {{cp_buf, cp_off, cp_b},
                                       {cl_buf, cl_off, cl_b}};
        if (check_mtl_overlaps(outs, 6u, ins, 2u)) return BM_ERR_ARG;

        BmCombScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        sat_prep_s pr;
        st = sat_prep_gpu(ctx->dev, sc, desc, desc->replicas, &pr);
        if (st != BM_OK) {
            [ctx->enc_pool recycle:sc];
            return st;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        sat_encode_body(enc, lazy_cache_get(ctx), &pr, desc, desc->replicas, 0u, cp_buf,
                        cp_off, cl_buf, cl_off, as_buf, as_off, un_buf, un_off,
                        fl_buf, fl_off, bas_buf, bas_off, bun_buf, bun_off,
                        sum_buf, sum_off);
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

bm_status bm_gpu_comb_sat_u32(bm_gpu_comb *ctx, const bm_comb_sat_desc *desc,
                              void *cp_ptr, void *cl_ptr, void *as_ptr,
                              void *un_ptr, void *fl_ptr, void *bas_ptr,
                              void *bun_ptr, const bm_comb_params *params,
                              bm_comb_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || cp_ptr == NULL || cl_ptr == NULL ||
        as_ptr == NULL || un_ptr == NULL) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_params_check(params);
    if (st != BM_OK) return st;
    st = bm_comb_sat_desc_check(desc);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> cp_buf = (__bridge id<MTLBuffer>)cp_ptr;
        id<MTLBuffer> cl_buf = (__bridge id<MTLBuffer>)cl_ptr;
        id<MTLBuffer> as_buf = (__bridge id<MTLBuffer>)as_ptr;
        id<MTLBuffer> un_buf = (__bridge id<MTLBuffer>)un_ptr;
        id<MTLBuffer> fl_buf = (__bridge id<MTLBuffer>)fl_ptr;
        id<MTLBuffer> bas_buf = (__bridge id<MTLBuffer>)bas_ptr;
        id<MTLBuffer> bun_buf = (__bridge id<MTLBuffer>)bun_ptr;

        const uint64_t cp_b = ((uint64_t)desc->n_clauses + 1ull) * 4ull;
        const uint64_t cl_b = (uint64_t)desc->nnz * 4ull;
        const uint64_t as_b = (uint64_t)desc->replicas * desc->n_vars;
        const uint64_t r_b = (uint64_t)desc->replicas * 4ull;
        if (!check_range(cp_buf, ctx->dev, 0u, cp_b) ||
            !check_range(cl_buf, ctx->dev, 0u, cl_b) ||
            !check_range(as_buf, ctx->dev, 0u, as_b) ||
            !check_range(un_buf, ctx->dev, 0u, r_b) ||
            (fl_buf != nil && !check_range(fl_buf, ctx->dev, 0u, r_b)) ||
            (bas_buf != nil && !check_range(bas_buf, ctx->dev, 0u, desc->n_vars)) ||
            (bun_buf != nil && !check_range(bun_buf, ctx->dev, 0u, 4ull))) {
            return BM_ERR_ARG;
        }
        const comb_mtl_range outs[5] = {
            {as_buf, 0u, as_b},
            {un_buf, 0u, r_b},
            {fl_buf, 0u, fl_buf != nil ? r_b : 0ull},
            {bas_buf, 0u, bas_buf != nil ? (uint64_t)desc->n_vars : 0ull},
            {bun_buf, 0u, bun_buf != nil ? 4ull : 0ull}};
        const comb_mtl_range ins[2] = {{cp_buf, 0u, cp_b}, {cl_buf, 0u, cl_b}};
        if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(cp_buf) || is_private_buf(cl_buf) ||
                             is_private_buf(as_buf) || is_private_buf(un_buf) ||
                             is_private_buf(fl_buf) || is_private_buf(bas_buf) ||
                             is_private_buf(bun_buf);
        if (has_priv &&
            (ctx->mode == BM_COMB_CPU || ctx->mode == BM_COMB_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work =
            (uint64_t)desc->replicas *
            (uint64_t)(desc->max_flips > 0u ? desc->max_flips : 1u) * 16ull;
        const uint32_t nt = resolve_threads(params, work);
        const int gpu_ok = sat_wants_gpu(desc);
        bm_comb_mode eff = ctx->mode;
        if (eff == BM_COMB_AUTO) {
            eff = (!has_priv && !gpu_ok) ? BM_COMB_CPU : BM_COMB_GPU;
        }
        const uint64_t step = lcm_u64(cacheline_step_u64(desc->n_vars), 32ull);
        if (eff == BM_COMB_HETERO && (!gpu_ok || desc->replicas <= step)) {
            eff = gpu_ok ? BM_COMB_GPU : BM_COMB_CPU;
        }

        if (eff == BM_COMB_CPU) {
            return bm_cpu_comb_sat_u32(
                desc, (const uint32_t *)cp_buf.contents,
                (const int32_t *)cl_buf.contents, (uint8_t *)as_buf.contents,
                (uint32_t *)un_buf.contents,
                fl_buf != nil ? (uint32_t *)fl_buf.contents : NULL,
                bas_buf != nil ? (uint8_t *)bas_buf.contents : NULL,
                bun_buf != nil ? (uint32_t *)bun_buf.contents : NULL, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_COMB_HETERO) {
            const uint64_t key =
                mix_key(COP_SAT, ((uint64_t)desc->n_vars << 32) | desc->n_clauses,
                        ((uint64_t)desc->replicas << 16) | desc->mode,
                        ((uint64_t)nt << 1) | (info != NULL ? 1ull : 0ull));
            const int cal_wait = hetero_want_cal_wait(ctx, COP_SAT, key);
            const double frac = hetero_choose_frac(ctx, COP_SAT, key);
            uint64_t split = choose_gpu_items(desc->replicas, frac, step);
            if (split != 0ull && hetero_alone_probe_due(ctx, COP_SAT, key)) {
                split = 0ull;
            }
            if (split == 0ull) {
                const uint64_t ct0 = bm_cpu_now_ns();
                st = bm_cpu_comb_sat_u32(
                    desc, (const uint32_t *)cp_buf.contents,
                    (const int32_t *)cl_buf.contents, (uint8_t *)as_buf.contents,
                    (uint32_t *)un_buf.contents,
                    fl_buf != nil ? (uint32_t *)fl_buf.contents : NULL,
                    bas_buf != nil ? (uint8_t *)bas_buf.contents : NULL,
                    bun_buf != nil ? (uint32_t *)bun_buf.contents : NULL,
                    params, info);
                const uint64_t ct1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, COP_SAT, key, (double)work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            sat_prep_s pr;
            st = sat_prep_gpu(ctx->dev, ctx->sync_sc, desc, (uint32_t)split, &pr);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            sat_encode_body(enc, lazy_cache_get(ctx), &pr, desc, (uint32_t)split, 0u,
                            cp_buf, 0u, cl_buf, 0u, as_buf, 0u, un_buf, 0u,
                            fl_buf, 0u, nil, 0u, nil, 0u, nil, 0u);
            [enc endEncoding];

            const uint64_t t_wall0 = bm_cpu_now_ns();
            const int need_ts = cal_wait || (info != NULL);
            const uint64_t sig = need_ts ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_comb_cpu_sat_range(
                desc, (const uint32_t *)cp_buf.contents,
                (const int32_t *)cl_buf.contents, (uint32_t)split,
                desc->replicas, (uint8_t *)as_buf.contents,
                (uint32_t *)un_buf.contents,
                fl_buf != nil ? (uint32_t *)fl_buf.contents : NULL, nt);
            const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;

            double gns = 0.0;
            bm_status gst = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gst = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) gst = BM_ERR_GPU;
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - t_wall0;
            if (gst == BM_OK) {
                gst = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
            }
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                hetero_record_split(ctx, COP_SAT, key, (double)work, split,
                                    desc->replicas, (uint64_t)gns, cpu_ns,
                                    wall_ns, need_ts);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;

            const uint32_t *un = (const uint32_t *)un_buf.contents;
            uint32_t bi = 0u, solved = 0u;
            for (uint32_t r = 0u; r < desc->replicas; r++) {
                if (un[r] == 0u) solved++;
                if (un[r] < un[bi]) bi = r;
            }
            if (bun_buf != nil) *(uint32_t *)bun_buf.contents = un[bi];
            if (bas_buf != nil) {
                memcpy(bas_buf.contents,
                       (const uint8_t *)as_buf.contents +
                           (size_t)bi * desc->n_vars,
                       desc->n_vars);
            }
            if (info != NULL) {
                info->gpu_items = split;
                info->cpu_items = desc->replicas - split;
                info->gpu_ns = gns;
                host_stats_u32(un, desc->replicas, &info->output_rms,
                               &info->output_peak);
                info->best_value = (double)un[bi];
                info->best_index = bi;
                info->converged_count = solved;
            }
            return BM_OK;
        }

        // Pure GPU path.
        sat_prep_s pr;
        st = sat_prep_gpu(ctx->dev, ctx->sync_sc, desc, desc->replicas, &pr);
        id<MTLBuffer> sum_sc =
            (st == BM_OK && info != NULL)
                ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                : nil;
        if (st != BM_OK || (info != NULL && sum_sc == nil)) {
            pthread_mutex_unlock(&ctx->lock);
            return st != BM_OK ? st : BM_ERR_METAL;
        }
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) {
            pthread_mutex_unlock(&ctx->lock);
            return BM_ERR_METAL;
        }
        sat_encode_body(enc, lazy_cache_get(ctx), &pr, desc, desc->replicas, 0u, cp_buf,
                        0u, cl_buf, 0u, as_buf, 0u, un_buf, 0u, fl_buf, 0u,
                        bas_buf, 0u, bun_buf, 0u, sum_sc, 0u);
        [enc endEncoding];
        double gns = 0.0;
        st = commit_and_wait_locked(ctx, cb, info != NULL, &gns);
        if (st == BM_OK) {
            st = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
        }
        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = desc->replicas;
            info->cpu_items = 0u;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->best_value = (double)sm[2];
            if (!is_private_buf(un_buf)) {
                const uint32_t *un = (const uint32_t *)un_buf.contents;
                uint32_t bi = 0u, solved = 0u;
                for (uint32_t r = 0u; r < desc->replicas; r++) {
                    if (un[r] == 0u) solved++;
                    if (un[r] < un[bi]) bi = r;
                }
                info->best_index = bi;
                info->converged_count = solved;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}

// ---------------------------------------------------------------------------
// 6. Parallel Push-Relabel Maximum Flow / Minimum s-t Cut GPU / _encode / HETERO
// ---------------------------------------------------------------------------

typedef struct mf_prep_s {
    id<MTLBuffer> deg, head, cur, blk_sums, edge_to_arc;
    id<MTLBuffer> res_to, res_rev, res_is_rev, res_cap;
    id<MTLBuffer> excess, ex_lo, ex_hi, h, h_new;
    id<MTLBuffer> t_flag, t_list, act_a, act_b, ind;
    id<MTLBuffer> se_arr, has_cap, st_buf, ctl, dummy;
    uint32_t q_shift;
    uint32_t n_blocks;
} mf_prep_s;

static bm_status mf_prep_gpu(id<MTLDevice> dev, BmCombScratch *sc, uint32_t V,
                             uint32_t E, uint32_t b_cnt, mf_prep_s *out)
{
    const uint64_t n_arcs = (uint64_t)E * 2ull;
    const uint64_t tot_v = (uint64_t)b_cnt * V;
    if (tot_v > (uint64_t)UINT32_MAX || (uint64_t)b_cnt * E > (uint64_t)UINT32_MAX) {
        return BM_ERR_MEMORY;
    }
    uint64_t b_arcs = 0ull, rcap_b = 0ull;
    if (mul_u64_ovf((uint64_t)b_cnt, n_arcs, &b_arcs) ||
        mul_u64_ovf(b_arcs > 0ull ? b_arcs : 1ull, 8ull, &rcap_b)) {
        return BM_ERR_MEMORY;
    }
    out->n_blocks = div_up_u32(V, COMB_TG);
    uint64_t tot = 0ull;
    if (!scratch_add(&tot, (uint64_t)V * 4ull) ||
        !scratch_add(&tot, ((uint64_t)V + 1ull) * 4ull) ||
        !scratch_add(&tot, (uint64_t)V * 4ull) ||
        !scratch_add(&tot, (uint64_t)out->n_blocks * 4ull) ||
        !scratch_add(&tot, (uint64_t)(E > 0u ? E : 1u) * 4ull) ||
        !scratch_add(&tot, (n_arcs > 0ull ? n_arcs : 1ull) * 4ull) ||
        !scratch_add(&tot, (n_arcs > 0ull ? n_arcs : 1ull) * 4ull) ||
        !scratch_add(&tot, n_arcs > 0ull ? n_arcs : 1ull) ||
        !scratch_add(&tot, rcap_b) || !scratch_add(&tot, tot_v * 8ull) ||
        !scratch_add(&tot, tot_v * 4ull) || !scratch_add(&tot, tot_v * 4ull) ||
        !scratch_add(&tot, tot_v * 4ull) || !scratch_add(&tot, tot_v * 4ull) ||
        !scratch_add(&tot, tot_v * 4ull) || !scratch_add(&tot, tot_v * 4ull) ||
        !scratch_add(&tot, tot_v * 4ull) || !scratch_add(&tot, tot_v * 4ull) ||
        !scratch_add(&tot, 64ull) ||
        !scratch_add(&tot, (uint64_t)b_cnt * 8ull + 64ull) ||
        !scratch_add(&tot, 192ull)) {
        return BM_ERR_MEMORY;
    }
    uint32_t l2e = 0u;
    while ((1u << l2e) < (E + 1u) && l2e < 30u) l2e++;
    uint32_t qs = (61u > l2e) ? (61u - l2e) : 24u;
    if (qs > 42u) qs = 42u;
    out->q_shift = qs;

    out->deg = ensure_priv(sc, dev, SC_P_0, (uint64_t)V * 4ull);
    out->head = ensure_priv(sc, dev, SC_P_1, ((uint64_t)V + 1ull) * 4ull);
    out->cur = ensure_priv(sc, dev, SC_P_2, (uint64_t)V * 4ull);
    out->blk_sums = ensure_priv(sc, dev, SC_P_3, (uint64_t)out->n_blocks * 4ull);
    out->edge_to_arc = ensure_priv(sc, dev, SC_P_4, (uint64_t)(E > 0u ? E : 1u) * 4ull);
    out->res_to = ensure_priv(sc, dev, SC_P_5, (n_arcs > 0ull ? n_arcs : 1ull) * 4ull);
    out->res_rev = ensure_priv(sc, dev, SC_P_6, (n_arcs > 0ull ? n_arcs : 1ull) * 4ull);
    out->res_is_rev = ensure_priv(sc, dev, SC_P_7, n_arcs > 0ull ? n_arcs : 1ull);
    out->res_cap = ensure_priv(sc, dev, SC_P_8, rcap_b);
    out->excess = ensure_priv(sc, dev, SC_P_9, tot_v * 8ull);
    out->ex_lo = ensure_priv(sc, dev, SC_P_10, tot_v * 4ull);
    out->ex_hi = ensure_priv(sc, dev, SC_P_11, tot_v * 4ull);
    out->h = ensure_priv(sc, dev, SC_P_12, tot_v * 4ull);
    out->h_new = ensure_priv(sc, dev, SC_P_13, tot_v * 4ull);
    out->t_flag = ensure_priv(sc, dev, SC_P_14, tot_v * 4ull);
    out->t_list = ensure_priv(sc, dev, SC_P_15, tot_v * 4ull);
    out->act_a = ensure_priv(sc, dev, SC_P_16, tot_v * 4ull);
    out->act_b = ensure_priv(sc, dev, SC_P_17, tot_v * 4ull);
    out->ind = ensure_priv(sc, dev, SC_P_18, 64ull);

    out->se_arr = ensure_sh(sc, dev, SC_S_AUX, (uint64_t)b_cnt * 8ull + 64ull);
    out->has_cap = out->se_arr; // second half at offset b_cnt * 4
    out->st_buf = ensure_sh(sc, dev, SC_S_META_I, 64ull);
    out->ctl = ensure_sh(sc, dev, SC_S_CTL, 64ull);
    out->dummy = ensure_sh(sc, dev, SC_S_DUMMY, 64ull);

    if (out->deg == nil || out->head == nil || out->cur == nil ||
        out->blk_sums == nil || out->edge_to_arc == nil ||
        out->res_to == nil || out->res_rev == nil || out->res_is_rev == nil ||
        out->res_cap == nil || out->excess == nil || out->ex_lo == nil ||
        out->ex_hi == nil || out->h == nil || out->h_new == nil ||
        out->t_flag == nil || out->t_list == nil || out->act_a == nil ||
        out->act_b == nil || out->ind == nil || out->se_arr == nil ||
        out->st_buf == nil || out->ctl == nil || out->dummy == nil) {
        return BM_ERR_METAL;
    }
    return BM_OK;
}

static void mf_encode_bfs_steps(id<MTLComputeCommandEncoder> enc,
                                comb_gpu_cache *c, const mf_prep_s *pr,
                                comb_mf_p p, uint32_t max_steps)
{
    if (max_steps == 0u) return;
    // Always run an even number of steps so the active frontier ends in act_a.
    const uint32_t steps = (max_steps + 1u) & ~1u;
    id<MTLBuffer> fa = pr->act_a, fb = pr->act_b;
    for (uint32_t s = 0u; s < steps; s++) {
        [enc setComputePipelineState:c->pso[K_MF_BFS_STEP]];
        [enc setBuffer:pr->head offset:0u atIndex:0];
        [enc setBuffer:pr->res_to offset:0u atIndex:1];
        [enc setBuffer:pr->res_rev offset:0u atIndex:2];
        [enc setBuffer:pr->res_is_rev offset:0u atIndex:3];
        [enc setBuffer:pr->res_cap offset:0u atIndex:4];
        [enc setBuffer:pr->h offset:0u atIndex:5];
        [enc setBuffer:pr->h_new offset:0u atIndex:6];
        [enc setBuffer:fa offset:0u atIndex:7];
        [enc setBuffer:fb offset:0u atIndex:8];
        [enc setBuffer:pr->ctl offset:0u atIndex:9];
        [enc setBytes:&p length:sizeof p atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                               indirectBufferOffset:24u
                              threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_MF_BFS_SWAP]];
        [enc setBuffer:pr->ctl offset:0u atIndex:0];
        [enc setBuffer:pr->ind offset:0u atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                               indirectBufferOffset:48u
                              threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
        id<MTLBuffer> tmp = fa;
        fa = fb;
        fb = tmp;
    }
}

static void mf_encode_bfs(id<MTLComputeCommandEncoder> enc, comb_gpu_cache *c,
                          const mf_prep_s *pr, comb_mf_p p, uint32_t max_steps,
                          int gate_active, uint32_t clamp_lvl)
{
    const uint32_t tot_v = p.batch * p.V;
    p.bfs_lvl = gate_active ? 1u : 0u;
    [enc setComputePipelineState:c->pso[K_MF_BFS_RESET]];
    [enc setBuffer:pr->h offset:0u atIndex:0];
    [enc setBuffer:pr->h_new offset:0u atIndex:1];
    [enc setBuffer:pr->head offset:0u atIndex:2];
    [enc setBuffer:pr->ctl offset:0u atIndex:3];
    [enc setBuffer:pr->ind offset:0u atIndex:4];
    [enc setBuffer:pr->st_buf offset:0u atIndex:5];
    [enc setBytes:&p length:sizeof p atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(tot_v, COMB_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    // Arc-parallel depth-1 seed from high-degree source/sink hub into act_a.
    [enc setComputePipelineState:c->pso[K_MF_BFS_SEED]];
    [enc setBuffer:pr->head offset:0u atIndex:0];
    [enc setBuffer:pr->res_to offset:0u atIndex:1];
    [enc setBuffer:pr->res_rev offset:0u atIndex:2];
    [enc setBuffer:pr->res_is_rev offset:0u atIndex:3];
    [enc setBuffer:pr->res_cap offset:0u atIndex:4];
    [enc setBuffer:pr->h offset:0u atIndex:5];
    [enc setBuffer:pr->h_new offset:0u atIndex:6];
    [enc setBuffer:pr->act_a offset:0u atIndex:7];
    [enc setBuffer:pr->ctl offset:0u atIndex:8];
    [enc setBytes:&p length:sizeof p atIndex:9];
    [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                           indirectBufferOffset:24u
                          threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_MF_BFS_SWAP]];
    [enc setBuffer:pr->ctl offset:0u atIndex:0];
    [enc setBuffer:pr->ind offset:0u atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                           indirectBufferOffset:48u
                          threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    mf_encode_bfs_steps(enc, c, pr, p, max_steps);

    if (clamp_lvl > 0u) {
        comb_mf_p pc = p;
        pc.bfs_lvl = clamp_lvl;
        [enc setComputePipelineState:c->pso[K_MF_BFS_CLAMP]];
        [enc setBuffer:pr->h offset:0u atIndex:0];
        [enc setBuffer:pr->h_new offset:0u atIndex:1];
        [enc setBuffer:pr->ctl offset:0u atIndex:2];
        [enc setBuffer:pr->st_buf offset:0u atIndex:3];
        [enc setBytes:&pc length:sizeof pc atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(tot_v, COMB_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
    }
}

static void mf_encode_rebuild_active(id<MTLComputeCommandEncoder> enc,
                                     comb_gpu_cache *c, const mf_prep_s *pr,
                                     comb_mf_p p)
{
    const uint32_t tot_v = p.batch * p.V;
    const uint32_t zc = 3u;
    [enc setComputePipelineState:c->pso[K_MF_ZERO]];
    [enc setBuffer:pr->ctl offset:0u atIndex:0];
    [enc setBytes:&zc length:sizeof zc atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_MF_REBUILD_ACT]];
    [enc setBuffer:pr->excess offset:0u atIndex:0];
    [enc setBuffer:pr->h offset:0u atIndex:1];
    [enc setBuffer:pr->act_a offset:0u atIndex:2];
    [enc setBuffer:pr->ctl offset:0u atIndex:3];
    [enc setBuffer:pr->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(tot_v, COMB_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_MF_PREP_ACT_IND]];
    [enc setBuffer:pr->ctl offset:0u atIndex:0];
    [enc setBuffer:pr->ind offset:0u atIndex:1];
    [enc setBuffer:pr->st_buf offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

static void mf_encode_waves(id<MTLComputeCommandEncoder> enc, comb_gpu_cache *c,
                            const mf_prep_s *pr, comb_mf_p p, uint32_t n_waves)
{
    id<MTLBuffer> cur_a = pr->act_a, nxt_a = pr->act_b;
    for (uint32_t w = 0u; w < n_waves; w++) {
        [enc setComputePipelineState:c->pso[K_MF_PUSH]];
        [enc setBuffer:pr->head offset:0u atIndex:0];
        [enc setBuffer:pr->res_to offset:0u atIndex:1];
        [enc setBuffer:pr->res_rev offset:0u atIndex:2];
        [enc setBuffer:pr->res_is_rev offset:0u atIndex:3];
        [enc setBuffer:pr->res_cap offset:0u atIndex:4];
        [enc setBuffer:pr->excess offset:0u atIndex:5];
        [enc setBuffer:pr->ex_lo offset:0u atIndex:6];
        [enc setBuffer:pr->ex_hi offset:0u atIndex:7];
        [enc setBuffer:pr->h offset:0u atIndex:8];
        [enc setBuffer:cur_a offset:0u atIndex:9];
        [enc setBuffer:pr->t_flag offset:0u atIndex:10];
        [enc setBuffer:pr->t_list offset:0u atIndex:11];
        [enc setBuffer:pr->ctl offset:0u atIndex:12];
        [enc setBytes:&p length:sizeof p atIndex:13];
        [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_MF_RELABEL]];
        [enc setBuffer:pr->head offset:0u atIndex:0];
        [enc setBuffer:pr->res_to offset:0u atIndex:1];
        [enc setBuffer:pr->res_is_rev offset:0u atIndex:2];
        [enc setBuffer:pr->res_cap offset:0u atIndex:3];
        [enc setBuffer:pr->excess offset:0u atIndex:4];
        [enc setBuffer:pr->h offset:0u atIndex:5];
        [enc setBuffer:pr->h_new offset:0u atIndex:6];
        [enc setBuffer:cur_a offset:0u atIndex:7];
        [enc setBuffer:pr->ctl offset:0u atIndex:8];
        [enc setBuffer:pr->ind offset:0u atIndex:9];
        [enc setBytes:&p length:sizeof p atIndex:10];
        [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                               indirectBufferOffset:0u
                              threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_MF_APPLY]];
        [enc setBuffer:pr->excess offset:0u atIndex:0];
        [enc setBuffer:pr->ex_lo offset:0u atIndex:1];
        [enc setBuffer:pr->ex_hi offset:0u atIndex:2];
        [enc setBuffer:pr->h offset:0u atIndex:3];
        [enc setBuffer:pr->h_new offset:0u atIndex:4];
        [enc setBuffer:pr->t_flag offset:0u atIndex:5];
        [enc setBuffer:pr->t_list offset:0u atIndex:6];
        [enc setBuffer:nxt_a offset:0u atIndex:7];
        [enc setBuffer:pr->ctl offset:0u atIndex:8];
        [enc setBytes:&p length:sizeof p atIndex:9];
        [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                               indirectBufferOffset:12u
                              threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_MF_SWAP_ACT]];
        [enc setBuffer:pr->ctl offset:0u atIndex:0];
        [enc setBuffer:pr->ind offset:0u atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                               indirectBufferOffset:36u
                              threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

        id<MTLBuffer> tmp = cur_a;
        cur_a = nxt_a;
        nxt_a = tmp;
    }
}

static int mf_can_use_tg(uint32_t V, uint32_t E, uint32_t B)
{
    return E > 0u && ((B >= 4u && V <= 16384u) || (B <= 4u && V <= 16384u));
}

static void mf_encode_tg_solve(id<MTLComputeCommandEncoder> enc,
                               comb_gpu_cache *c, const mf_prep_s *pr,
                               const bm_comb_maxflow_desc *desc, uint32_t b_cnt,
                               id<MTLBuffer> cm_buf, size_t cm_off,
                               uint32_t max_ep, uint32_t force_cut)
{
    comb_mf_p p = {desc->n_verts, desc->n_edges, b_cnt,
                   desc->source,  desc->sink,    pr->q_shift,
                   0u,            0u,            cm_buf != nil ? 1u : 0u,
                   pr->n_blocks,  max_ep,        force_cut};
    uint32_t max_tg =
        (uint32_t)c->pso[K_MF_SOLVE_TG].maxTotalThreadsPerThreadgroup;
    uint32_t tpg = (b_cnt <= 4u) ? 1024u : 256u;
    if (tpg > max_tg) tpg = (max_tg & ~31u);
    if (tpg < 32u) tpg = 32u;
    [enc setComputePipelineState:c->pso[K_MF_SOLVE_TG]];
    [enc setBuffer:pr->head offset:0u atIndex:0];
    [enc setBuffer:pr->res_to offset:0u atIndex:1];
    [enc setBuffer:pr->res_rev offset:0u atIndex:2];
    [enc setBuffer:pr->res_is_rev offset:0u atIndex:3];
    [enc setBuffer:pr->res_cap offset:0u atIndex:4];
    [enc setBuffer:pr->excess offset:0u atIndex:5];
    [enc setBuffer:pr->ex_lo offset:0u atIndex:6];
    [enc setBuffer:pr->ex_hi offset:0u atIndex:7];
    [enc setBuffer:pr->h offset:0u atIndex:8];
    [enc setBuffer:pr->h_new offset:0u atIndex:9];
    [enc setBuffer:pr->t_flag offset:0u atIndex:10];
    [enc setBuffer:pr->t_list offset:0u atIndex:11];
    [enc setBuffer:pr->act_a offset:0u atIndex:12];
    [enc setBuffer:pr->act_b offset:0u atIndex:13];
    [enc setBuffer:(cm_buf != nil ? cm_buf : pr->dummy)
            offset:(cm_buf != nil ? cm_off : 0u)
           atIndex:14];
    [enc setBuffer:pr->st_buf offset:0u atIndex:15];
    [enc setBuffer:pr->ctl offset:0u atIndex:16];
    [enc setBytes:&p length:sizeof p atIndex:17];
    [enc dispatchThreadgroups:MTLSizeMake(b_cnt, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tpg, 1u, 1u)];

    p.phase = 3u;
    [enc setComputePipelineState:c->pso[K_MF_GATE_MARK]];
    [enc setBuffer:pr->ctl offset:0u atIndex:0];
    [enc setBuffer:pr->ind offset:0u atIndex:1];
    [enc setBuffer:pr->st_buf offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

static void mf_encode_gate(id<MTLComputeCommandEncoder> enc, comb_gpu_cache *c,
                           const mf_prep_s *pr, comb_mf_p p, uint32_t slot,
                           uint32_t prev_slot)
{
    p.pad0 = slot;
    p.pad1 = prev_slot;
    [enc setComputePipelineState:c->pso[K_MF_GATE_MARK]];
    [enc setBuffer:pr->ctl offset:0u atIndex:0];
    [enc setBuffer:pr->ind offset:0u atIndex:1];
    [enc setBuffer:pr->st_buf offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
}

static void mf_encode_setup(id<MTLComputeCommandEncoder> enc, comb_gpu_cache *c,
                            const mf_prep_s *pr,
                            const bm_comb_maxflow_desc *desc, uint32_t b_cnt,
                            id<MTLBuffer> rp_buf, size_t rp_off,
                            id<MTLBuffer> ci_buf, size_t ci_off,
                            id<MTLBuffer> cap_buf, size_t cap_off)
{
    const uint32_t V = desc->n_verts, E = desc->n_edges;
    const uint32_t tot_v = b_cnt * V;
    const size_t has_cap_off = (size_t)b_cnt * 4u;

    const uint32_t z16 = 16u;
    const uint32_t zse = b_cnt * 2u;
    [enc setComputePipelineState:c->pso[K_MF_ZERO]];
    [enc setBuffer:pr->st_buf offset:0u atIndex:0];
    [enc setBytes:&z16 length:sizeof z16 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    [enc setBuffer:pr->ind offset:0u atIndex:0];
    [enc setBytes:&z16 length:sizeof z16 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    [enc setBuffer:pr->ctl offset:0u atIndex:0];
    [enc setBytes:&z16 length:sizeof z16 atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    [enc setBuffer:pr->se_arr offset:0u atIndex:0];
    [enc setBytes:&zse length:sizeof zse atIndex:1];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(zse, 32u), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];

    comb_mf_p p = {V,         E,  b_cnt, desc->source, desc->sink, pr->q_shift,
                   0u,        0u, 0u,    pr->n_blocks, 0u,         0u};

    // Multi-TG capacity scan + finalizer.
    if (E > 0u) {
        uint32_t chunks = 1u;
        if (b_cnt < 16u && E > 4096u) {
            chunks = div_up_u32(E, 4096u);
            if (chunks > 64u) chunks = 64u;
        }
        [enc setComputePipelineState:c->pso[K_MF_SCAN_CAP]];
        [enc setBuffer:(cap_buf != nil ? cap_buf : pr->dummy)
                offset:(cap_buf != nil ? cap_off : 0u)
               atIndex:0];
        [enc setBuffer:pr->se_arr offset:0u atIndex:1];
        [enc setBuffer:pr->st_buf offset:0u atIndex:2];
        [enc setBytes:&p length:sizeof p atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(b_cnt, chunks, 1u)
            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_MF_SCAN_CAP_FIN]];
        [enc setBuffer:pr->se_arr offset:0u atIndex:0];
        [enc setBuffer:pr->has_cap offset:has_cap_off atIndex:1];
        [enc setBytes:&p length:sizeof p atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(b_cnt, 32u), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(32u, 1u, 1u)];
    }

    // Vertex-parallel row_ptr validation + out-degree initialization.
    [enc setComputePipelineState:c->pso[K_MF_VAL_RP]];
    [enc setBuffer:rp_buf offset:rp_off atIndex:0];
    [enc setBuffer:pr->deg offset:0u atIndex:1];
    [enc setBuffer:pr->st_buf offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(V, COMB_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    // Edge-parallel col_idx validation + in-degree accumulation.
    if (E > 0u) {
        [enc setComputePipelineState:c->pso[K_MF_VAL_EDGES]];
        [enc setBuffer:rp_buf offset:rp_off atIndex:0];
        [enc setBuffer:(ci_buf != nil ? ci_buf : pr->dummy)
                offset:(ci_buf != nil ? ci_off : 0u)
               atIndex:1];
        [enc setBuffer:pr->deg offset:0u atIndex:2];
        [enc setBuffer:pr->edge_to_arc offset:0u atIndex:3];
        [enc setBuffer:pr->st_buf offset:0u atIndex:4];
        [enc setBytes:&p length:sizeof p atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(E, COMB_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
    }

    // 3-level exclusive scan of deg -> head, cur = head + out_deg.
    [enc setComputePipelineState:c->pso[K_MF_SCAN_BLK]];
    [enc setBuffer:pr->deg offset:0u atIndex:0];
    [enc setBuffer:pr->head offset:0u atIndex:1];
    [enc setBuffer:pr->blk_sums offset:0u atIndex:2];
    [enc setBytes:&p length:sizeof p atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(pr->n_blocks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_MF_SCAN_TOP]];
    [enc setBuffer:pr->blk_sums offset:0u atIndex:0];
    [enc setBuffer:pr->head offset:0u atIndex:1];
    [enc setBytes:&p length:sizeof p atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_MF_SCAN_ADD]];
    [enc setBuffer:pr->head offset:0u atIndex:0];
    [enc setBuffer:pr->cur offset:0u atIndex:1];
    [enc setBuffer:pr->blk_sums offset:0u atIndex:2];
    [enc setBuffer:rp_buf offset:rp_off atIndex:3];
    [enc setBuffer:pr->st_buf offset:0u atIndex:4];
    [enc setBytes:&p length:sizeof p atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(pr->n_blocks, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    // Edge-parallel residual CSR construction (0 atomics for forward arcs).
    if (E > 0u) {
        [enc setComputePipelineState:c->pso[K_MF_BUILD_ARCS]];
        [enc setBuffer:rp_buf offset:rp_off atIndex:0];
        [enc setBuffer:(ci_buf != nil ? ci_buf : pr->dummy)
                offset:(ci_buf != nil ? ci_off : 0u)
               atIndex:1];
        [enc setBuffer:pr->head offset:0u atIndex:2];
        [enc setBuffer:pr->cur offset:0u atIndex:3];
        [enc setBuffer:pr->res_to offset:0u atIndex:4];
        [enc setBuffer:pr->res_rev offset:0u atIndex:5];
        [enc setBuffer:pr->res_is_rev offset:0u atIndex:6];
        [enc setBuffer:pr->edge_to_arc offset:0u atIndex:7];
        [enc setBuffer:pr->st_buf offset:0u atIndex:8];
        [enc setBytes:&p length:sizeof p atIndex:9];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(E, COMB_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
    }

    // Init vertices (also sets ind[6..8] for arc-parallel mf_saturate_s).
    [enc setComputePipelineState:c->pso[K_MF_INIT_VERTS]];
    [enc setBuffer:pr->excess offset:0u atIndex:0];
    [enc setBuffer:pr->ex_lo offset:0u atIndex:1];
    [enc setBuffer:pr->ex_hi offset:0u atIndex:2];
    [enc setBuffer:pr->h offset:0u atIndex:3];
    [enc setBuffer:pr->h_new offset:0u atIndex:4];
    [enc setBuffer:pr->t_flag offset:0u atIndex:5];
    [enc setBuffer:pr->head offset:0u atIndex:6];
    [enc setBuffer:pr->ind offset:0u atIndex:7];
    [enc setBuffer:pr->st_buf offset:0u atIndex:8];
    [enc setBytes:&p length:sizeof p atIndex:9];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(tot_v, COMB_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    if (E > 0u) {
        const uint32_t tot_e = b_cnt * E;
        [enc setComputePipelineState:c->pso[K_MF_INIT_ARCS]];
        [enc setBuffer:cap_buf offset:cap_off atIndex:0];
        [enc setBuffer:pr->edge_to_arc offset:0u atIndex:1];
        [enc setBuffer:pr->res_rev offset:0u atIndex:2];
        [enc setBuffer:pr->se_arr offset:0u atIndex:3];
        [enc setBuffer:pr->res_cap offset:0u atIndex:4];
        [enc setBuffer:pr->head offset:0u atIndex:5];
        [enc setBuffer:pr->st_buf offset:0u atIndex:6];
        [enc setBytes:&p length:sizeof p atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(tot_e, COMB_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_MF_SAT_S]];
        [enc setBuffer:pr->head offset:0u atIndex:0];
        [enc setBuffer:pr->res_to offset:0u atIndex:1];
        [enc setBuffer:pr->res_rev offset:0u atIndex:2];
        [enc setBuffer:pr->res_is_rev offset:0u atIndex:3];
        [enc setBuffer:pr->res_cap offset:0u atIndex:4];
        [enc setBuffer:pr->ex_lo offset:0u atIndex:5];
        [enc setBuffer:pr->ex_hi offset:0u atIndex:6];
        [enc setBuffer:pr->st_buf offset:0u atIndex:7];
        [enc setBytes:&p length:sizeof p atIndex:8];
        [enc dispatchThreadgroupsWithIndirectBuffer:pr->ind
                               indirectBufferOffset:24u
                              threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_MF_APPLY_INIT]];
        [enc setBuffer:pr->excess offset:0u atIndex:0];
        [enc setBuffer:pr->ex_lo offset:0u atIndex:1];
        [enc setBuffer:pr->ex_hi offset:0u atIndex:2];
        [enc setBuffer:pr->st_buf offset:0u atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(tot_v, COMB_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
    }
}

static void mf_encode_setup_and_p1(id<MTLComputeCommandEncoder> enc,
                                   comb_gpu_cache *c, const mf_prep_s *pr,
                                   const bm_comb_maxflow_desc *desc,
                                   uint32_t b_cnt, id<MTLBuffer> rp_buf,
                                   size_t rp_off, id<MTLBuffer> ci_buf,
                                   size_t ci_off, id<MTLBuffer> cap_buf,
                                   size_t cap_off, uint32_t n_epochs,
                                   uint32_t waves_per_ep, uint32_t bfs_steps)
{
    mf_encode_setup(enc, c, pr, desc, b_cnt, rp_buf, rp_off, ci_buf, ci_off,
                    cap_buf, cap_off);
    if (desc->n_edges > 0u) {
        comb_mf_p p = {desc->n_verts, desc->n_edges, b_cnt,   desc->source,
                       desc->sink,    pr->q_shift,   0u,      0u,
                       0u,            pr->n_blocks,  0u,      0u};
        for (uint32_t ep = 0u; ep < n_epochs; ep++) {
            const uint32_t stp = (ep == 0u && bfs_steps > 8u) ? 8u : bfs_steps;
            const uint32_t clm = (stp + 2u < desc->n_verts) ? (stp + 2u) : 0u;
            mf_encode_bfs(enc, c, pr, p, stp, ep > 0u, clm);
            mf_encode_rebuild_active(enc, c, pr, p);
            mf_encode_waves(enc, c, pr, p, waves_per_ep);
        }
    }
}

static void mf_encode_cut_and_fin(
    id<MTLComputeCommandEncoder> enc, comb_gpu_cache *c, const mf_prep_s *pr,
    const bm_comb_maxflow_desc *desc, uint32_t b_cnt, id<MTLBuffer> fl_buf,
    size_t fl_off, id<MTLBuffer> mf_buf, size_t mf_off, id<MTLBuffer> cm_buf,
    size_t cm_off, id<MTLBuffer> sum_buf, size_t sum_off, int do_cut_bfs,
    uint32_t bfs_steps, uint32_t fin_gate_slot)
{
    const uint32_t V = desc->n_verts, E = desc->n_edges;
    const uint32_t tot_v = b_cnt * V;
    const size_t has_cap_off = (size_t)b_cnt * 4u;
    comb_mf_p p = {V,
                   E,
                   b_cnt,
                   desc->source,
                   desc->sink,
                   pr->q_shift,
                   2u,
                   0u,
                   cm_buf != nil ? 1u : 0u,
                   pr->n_blocks,
                   fin_gate_slot,
                   0u};

    if (cm_buf != nil) {
        if (do_cut_bfs) {
            if (E > 0u) {
                mf_encode_bfs(enc, c, pr, p, bfs_steps, 0, 0u);
            } else {
                p.bfs_lvl = 0u;
                [enc setComputePipelineState:c->pso[K_MF_BFS_RESET]];
                [enc setBuffer:pr->h offset:0u atIndex:0];
                [enc setBuffer:pr->h_new offset:0u atIndex:1];
                [enc setBuffer:pr->head offset:0u atIndex:2];
                [enc setBuffer:pr->ctl offset:0u atIndex:3];
                [enc setBuffer:pr->ind offset:0u atIndex:4];
                [enc setBuffer:pr->st_buf offset:0u atIndex:5];
                [enc setBytes:&p length:sizeof p atIndex:6];
                [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(tot_v, COMB_TG), 1u, 1u)
                    threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
            }
        }
        [enc setComputePipelineState:c->pso[K_MF_WRITE_CUT]];
        [enc setBuffer:pr->h offset:0u atIndex:0];
        [enc setBuffer:cm_buf offset:cm_off atIndex:1];
        [enc setBuffer:pr->st_buf offset:0u atIndex:2];
        [enc setBuffer:pr->ctl offset:0u atIndex:3];
        [enc setBytes:&p length:sizeof p atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(tot_v, COMB_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];
    }

    // Finalize flows and max_flow values.
    const uint32_t fin_n = (b_cnt * E > b_cnt) ? (b_cnt * E) : b_cnt;
    [enc setComputePipelineState:c->pso[K_MF_FINALIZE]];
    [enc setBuffer:pr->head offset:0u atIndex:0];
    [enc setBuffer:pr->edge_to_arc offset:0u atIndex:1];
    [enc setBuffer:pr->res_rev offset:0u atIndex:2];
    [enc setBuffer:pr->res_cap offset:0u atIndex:3];
    [enc setBuffer:pr->excess offset:0u atIndex:4];
    [enc setBuffer:pr->se_arr offset:0u atIndex:5];
    [enc setBuffer:pr->has_cap offset:has_cap_off atIndex:6];
    [enc setBuffer:(fl_buf != nil ? fl_buf : pr->dummy)
            offset:(fl_buf != nil ? fl_off : 0u)
           atIndex:7];
    [enc setBuffer:mf_buf offset:mf_off atIndex:8];
    [enc setBuffer:pr->st_buf offset:0u atIndex:9];
    [enc setBuffer:pr->ctl offset:0u atIndex:10];
    [enc setBytes:&p length:sizeof p atIndex:11];
    [enc dispatchThreadgroups:MTLSizeMake(div_up_u32(fin_n, COMB_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(COMB_TG, 1u, 1u)];

    if (sum_buf != nil) {
        comb_sum_p sp = {b_cnt, 0u, 1u, 0u, 0u, 1u, 0u, 0u};
        encode_summary(enc, c, pr->dummy, mf_buf, mf_off, nil, 0u, nil, 0u, nil,
                       0u, nil, 0u, nil, 0u, sum_buf, sum_off, pr->st_buf, sp);
    }
}

static void mf_encode_p2_cut_fin(
    id<MTLComputeCommandEncoder> enc, comb_gpu_cache *c, const mf_prep_s *pr,
    const bm_comb_maxflow_desc *desc, uint32_t b_cnt, id<MTLBuffer> fl_buf,
    size_t fl_off, id<MTLBuffer> mf_buf, size_t mf_off, id<MTLBuffer> cm_buf,
    size_t cm_off, id<MTLBuffer> sum_buf, size_t sum_off, uint32_t p2_epochs,
    uint32_t waves_per_ep, uint32_t bfs_steps)
{
    const uint32_t V = desc->n_verts, E = desc->n_edges;
    if (E > 0u) {
        comb_mf_p p2 = {V,         E,  b_cnt, desc->source, desc->sink, pr->q_shift,
                        1u,        0u, 0u,    pr->n_blocks, 0u,         0u};
        const uint32_t clm = (bfs_steps + 2u < V) ? (bfs_steps + 2u) : 0u;
        for (uint32_t ep = 0u; ep < p2_epochs; ep++) {
            mf_encode_bfs(enc, c, pr, p2, bfs_steps, ep > 0u, clm);
            mf_encode_rebuild_active(enc, c, pr, p2);
            mf_encode_waves(enc, c, pr, p2, waves_per_ep);
        }
    }
    mf_encode_cut_and_fin(enc, c, pr, desc, b_cnt, fl_buf, fl_off, mf_buf,
                          mf_off, cm_buf, cm_off, sum_buf, sum_off, 1,
                          bfs_steps, 0u);
}

// Complete an in-progress BFS (ctl[3] > 0) with adaptive doubling chunk size.
static bm_status mf_finish_bfs_locked(bm_gpu_comb *ctx, const mf_prep_s *pr,
                                      comb_mf_p p, uint32_t init_chunk,
                                      int want_ts, double *gns_acc)
{
    p.pad0 = 0u;
    uint32_t chunk = (init_chunk < 16u) ? 16u : ((init_chunk + 1u) & ~1u);
    uint32_t steps_done = 0u;
    while (((const uint32_t *)pr->ctl.contents)[3] != 0u &&
           steps_done < p.V + 256u) {
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        id<MTLComputeCommandEncoder> enc =
            cb != nil ? [cb computeCommandEncoder] : nil;
        if (enc == nil) return BM_ERR_METAL;
        mf_encode_bfs_steps(enc, lazy_cache_get(ctx), pr, p, chunk);
        [enc endEncoding];
        double dt = 0.0;
        bm_status st = commit_and_wait_locked(ctx, cb, want_ts, &dt);
        if (gns_acc != NULL) *gns_acc += dt;
        if (st != BM_OK) return st;
        steps_done += chunk;
        if (chunk < 256u) chunk = (chunk * 2u > 256u) ? 256u : (chunk * 2u);
    }
    return BM_OK;
}

// Run Phase 1 or Phase 2 to provable convergence (1 CB per epoch when BFS <= chunk).
static bm_status mf_finish_phase_locked(bm_gpu_comb *ctx, const mf_prep_s *pr,
                                        comb_mf_p p, uint32_t init_bfs,
                                        uint32_t waves_ep, uint32_t max_ep,
                                        int want_ts, double *gns_acc)
{
    p.pad0 = 0u;
    bm_status st = BM_OK;
    uint32_t bfs_chunk = init_bfs < 16u ? 16u : ((init_bfs + 1u) & ~1u);
    if (bfs_chunk > 256u) bfs_chunk = 256u;
    for (uint32_t ep = 0u; ep < max_ep; ep++) {
        // Run exact BFS (if <= bfs_chunk) + clamp-if-unfinished + rebuild + waves in 1 CB!
        const uint32_t clm = (bfs_chunk + 2u < p.V) ? (bfs_chunk + 2u) : 0u;
        {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) return BM_ERR_METAL;
            mf_encode_bfs(enc, lazy_cache_get(ctx), pr, p, bfs_chunk, 0, clm);
            mf_encode_rebuild_active(enc, lazy_cache_get(ctx), pr, p);
            mf_encode_waves(enc, lazy_cache_get(ctx), pr, p, waves_ep);
            [enc endEncoding];
            double dt = 0.0;
            st = commit_and_wait_locked(ctx, cb, want_ts, &dt);
            if (gns_acc != NULL) *gns_acc += dt;
            if (st != BM_OK) return st;
        }
        const uint32_t *ctlp = (const uint32_t *)pr->ctl.contents;
        // Because heights are valid after mf_bfs_clamp + waves, ctl[0] == 0
        // proves Goldberg-Tarjan optimality (no excess vertex can reach seed).
        if (ctlp[0] == 0u) return BM_OK;
        // If BFS didn't finish in bfs_chunk steps, double chunk for next epoch
        // (and on deep chains, finish exact BFS once so heights jump straight to dist).
        if (ctlp[3] != 0u && bfs_chunk < 256u) {
            bfs_chunk = (bfs_chunk * 2u > 256u) ? 256u : (bfs_chunk * 2u);
        } else if (ctlp[3] != 0u) {
            // Graph diameter > 256: finish exact BFS completely before next waves!
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) return BM_ERR_METAL;
            mf_encode_bfs(enc, lazy_cache_get(ctx), pr, p, 256u, 0, 0u);
            [enc endEncoding];
            double dt = 0.0;
            st = commit_and_wait_locked(ctx, cb, want_ts, &dt);
            if (gns_acc != NULL) *gns_acc += dt;
            if (st != BM_OK) return st;
            st = mf_finish_bfs_locked(ctx, pr, p, 256u, want_ts, gns_acc);
            if (st != BM_OK) return st;
            cb = [ctx->queue commandBuffer];
            enc = cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) return BM_ERR_METAL;
            mf_encode_rebuild_active(enc, lazy_cache_get(ctx), pr, p);
            mf_encode_waves(enc, lazy_cache_get(ctx), pr, p, waves_ep);
            [enc endEncoding];
            dt = 0.0;
            st = commit_and_wait_locked(ctx, cb, want_ts, &dt);
            if (gns_acc != NULL) *gns_acc += dt;
            if (st != BM_OK) return st;
            if (((const uint32_t *)pr->ctl.contents)[0] == 0u) return BM_OK;
        }
    }
    return BM_OK;
}

bm_status bm_gpu_comb_maxflow_f32_encode(
    bm_gpu_comb *ctx, void *cb_ptr, const bm_comb_maxflow_desc *desc,
    void *rp_ptr, size_t rp_off, void *ci_ptr, size_t ci_off, void *cap_ptr,
    size_t cap_off, void *fl_ptr, size_t fl_off, void *mf_ptr, size_t mf_off,
    void *cm_ptr, size_t cm_off, void *sum_ptr, size_t sum_off)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb_ptr == NULL || desc == NULL || rp_ptr == NULL ||
        mf_ptr == NULL ||
        (desc->n_edges > 0u &&
         (ci_ptr == NULL || cap_ptr == NULL || fl_ptr == NULL))) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_maxflow_desc_check(desc);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_ptr;
        if (cb.device != ctx->dev) return BM_ERR_ARG;
        id<MTLBuffer> rp_buf = (__bridge id<MTLBuffer>)rp_ptr;
        id<MTLBuffer> ci_buf = (__bridge id<MTLBuffer>)ci_ptr;
        id<MTLBuffer> cap_buf = (__bridge id<MTLBuffer>)cap_ptr;
        id<MTLBuffer> fl_buf = (__bridge id<MTLBuffer>)fl_ptr;
        id<MTLBuffer> mf_buf = (__bridge id<MTLBuffer>)mf_ptr;
        id<MTLBuffer> cm_buf = (__bridge id<MTLBuffer>)cm_ptr;
        id<MTLBuffer> sum_buf = (__bridge id<MTLBuffer>)sum_ptr;

        const uint32_t V = desc->n_verts, E = desc->n_edges, B = desc->batch;
        const uint64_t rp_b = ((uint64_t)V + 1ull) * 4ull;
        const uint64_t ci_b = (uint64_t)E * 4ull;
        const uint64_t be_b = (uint64_t)B * E * 4ull;
        const uint64_t b_b = (uint64_t)B * 4ull;
        const uint64_t cm_b = (uint64_t)B * V;
        if (!check_range(rp_buf, ctx->dev, rp_off, rp_b) ||
            (E > 0u && !check_range(ci_buf, ctx->dev, ci_off, ci_b)) ||
            (E > 0u && !check_range(cap_buf, ctx->dev, cap_off, be_b)) ||
            (E > 0u && !check_range(fl_buf, ctx->dev, fl_off, be_b)) ||
            !check_range(mf_buf, ctx->dev, mf_off, b_b) ||
            (cm_buf != nil && !check_range(cm_buf, ctx->dev, cm_off, cm_b)) ||
            (sum_buf != nil && !check_range(sum_buf, ctx->dev, sum_off, 16ull))) {
            return BM_ERR_ARG;
        }
        const comb_mtl_range outs[4] = {
            {fl_buf, fl_off, E > 0u ? be_b : 0ull},
            {mf_buf, mf_off, b_b},
            {cm_buf, cm_off, cm_buf != nil ? cm_b : 0ull},
            {sum_buf, sum_off, sum_buf != nil ? 16ull : 0ull}};
        const comb_mtl_range ins[3] = {
            {rp_buf, rp_off, rp_b},
            {ci_buf, ci_off, E > 0u ? ci_b : 0ull},
            {cap_buf, cap_off, E > 0u ? be_b : 0ull}};
        if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;

        BmCombScratch *sc = [ctx->enc_pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_METAL;
        mf_prep_s pr;
        st = mf_prep_gpu(ctx->dev, sc, V, E, B, &pr);
        if (st != BM_OK) {
            [ctx->enc_pool recycle:sc];
            return st;
        }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) {
            [ctx->enc_pool recycle:sc];
            return BM_ERR_METAL;
        }
        if (mf_can_use_tg(V, E, B)) {
            const uint32_t max_ep =
                desc->max_waves > 0u ? div_up_u32(desc->max_waves, 16u) : 64u;
            mf_encode_setup(enc, lazy_cache_get(ctx), &pr, desc, B, rp_buf, rp_off,
                            ci_buf, ci_off, cap_buf, cap_off);
            mf_encode_tg_solve(enc, lazy_cache_get(ctx), &pr, desc, B, cm_buf, cm_off,
                               max_ep, 1u);
            mf_encode_cut_and_fin(enc, lazy_cache_get(ctx), &pr, desc, B, fl_buf, fl_off,
                                  mf_buf, mf_off, nil, 0u, sum_buf, sum_off, 0,
                                  0u, 0u);
        } else {
            const uint32_t bfs_steps = V < 256u ? ((V + 1u) & ~1u) : 256u;
            const uint32_t waves_ep = 16u;
            uint32_t n_ep = desc->max_waves > 0u
                                ? div_up_u32(desc->max_waves, waves_ep)
                                : (V < 128u ? 8u : 16u);
            if (n_ep > 32u) n_ep = 32u;
            const uint32_t p2_ep = V < 128u ? 6u : 12u;
            mf_encode_setup_and_p1(enc, lazy_cache_get(ctx), &pr, desc, B, rp_buf, rp_off,
                                   ci_buf, ci_off, cap_buf, cap_off, n_ep,
                                   waves_ep, bfs_steps);
            mf_encode_p2_cut_fin(enc, lazy_cache_get(ctx), &pr, desc, B, fl_buf, fl_off,
                                 mf_buf, mf_off, cm_buf, cm_off, sum_buf,
                                 sum_off, p2_ep, waves_ep, bfs_steps);
        }
        [enc endEncoding];
        const uint64_t sig = ++sc.doneSig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [ctx->enc_pool recycle:sc];
        return BM_OK;
    }
}

// Max-flow AUTO route. The CPU push-relabel and the GPU wavefront solver
// cross over by graph shape rather than by one size: a sparse graph hands over
// at V ~ 32k, and a matching-shaped one (E ~ 3V, where the CPU's
// augmenting-phase count grows with V) at V ~ 8k. That earlier handover
// depends on the batch: above B = 8 the single-threadgroup GPU solver drops
// from 1024 threads per group to 256 and loses the margin it needs on a
// matching shape. A capacity dynamic range of 256 or more puts the GPU ahead
// at every size, because the CPU pays for it in relabel cascades. Past those
// sizes only local-arc graphs keep the CPU: the GPU solver pays one wavefront
// per step of residual depth, so a chain or a mesh, whose arcs stay next to
// their source vertex, scales the GPU cost with the graph diameter, while a
// random or wide-expander graph of the same size finishes in a handful of
// waves and wins there by up to 4x. Every crossing sits where the two engines
// time within 10% of each other, so a graph landing just past a threshold
// loses at most that much. Private buffers expose no host-side capacities, so
// they stay on the GPU.
#define MF_AUTO_RANGE_SAMPLES 256u
#define MF_AUTO_RANGE_WIDE 256.0f
#define MF_AUTO_V_MATCH 8192u
#define MF_AUTO_V_SPARSE 32768u
#define MF_AUTO_B_MATCH 8u
#define MF_AUTO_SPAN_SAMPLES 256u
#define MF_AUTO_SPAN_DIV 16u

static int mf_cap_range_wide(const float *cap, uint64_t n_cap)
{
    if (cap == NULL || n_cap == 0ull) return 0;
    const uint64_t stride =
        n_cap > MF_AUTO_RANGE_SAMPLES ? n_cap / MF_AUTO_RANGE_SAMPLES : 1ull;
    float lo = 0.0f, hi = 0.0f;
    for (uint64_t i = 0ull; i < n_cap; i += stride) {
        const float c = cap[i];
        if (!(c > 0.0f)) continue;
        if (lo == 0.0f || c < lo) lo = c;
        if (c > hi) hi = c;
    }
    return lo > 0.0f && hi / lo >= MF_AUTO_RANGE_WIDE;
}

// Sampled mean arc span, as a fraction of the vertex count: a chain, a tree or
// a mesh keeps its arcs next to their source vertex, a random or expander
// graph spreads them over the whole index range. Only the sign of the
// comparison matters, so 256 rows of the vertex range are enough.
static int mf_arcs_local(const uint32_t *rp, const uint32_t *ci, uint32_t V,
                         uint32_t E)
{
    if (rp == NULL || ci == NULL || V < 3u || E == 0u) return 0;
    const uint32_t inner = V - 2u;
    const uint32_t samples =
        inner > MF_AUTO_SPAN_SAMPLES ? MF_AUTO_SPAN_SAMPLES : inner;
    const uint32_t step = inner / samples;
    const uint64_t limit = (uint64_t)V / MF_AUTO_SPAN_DIV;
    uint64_t sum = 0ull, n = 0ull;
    for (uint32_t v = 1u; v + 1u < V; v += step) {
        const uint32_t b = rp[v], e = rp[v + 1u];
        if (b >= e) continue;
        const uint32_t to = ci[b + (e - b) / 2u];
        sum += to > v ? (uint64_t)(to - v) : (uint64_t)(v - to);
        n++;
    }
    return n > 0ull && sum <= n * limit;
}

static bm_comb_mode mf_auto_mode(const bm_comb_maxflow_desc *desc,
                                 const float *cap, const uint32_t *rp,
                                 const uint32_t *ci)
{
    const uint32_t V = desc->n_verts, E = desc->n_edges;
    if (E == 0u) return BM_COMB_CPU;
    uint64_t v_cut = (uint64_t)MF_AUTO_V_SPARSE;
    if ((uint64_t)E * 2ull < (uint64_t)V * 7ull &&
        desc->batch <= MF_AUTO_B_MATCH) {
        v_cut = (uint64_t)MF_AUTO_V_MATCH;
    }
    if ((uint64_t)V <= v_cut) {
        if ((uint64_t)E >= (uint64_t)V * 8ull) return BM_COMB_CPU;
        if ((uint64_t)E * 2ull < (uint64_t)V * 5ull) return BM_COMB_CPU;
        if (mf_cap_range_wide(cap, (uint64_t)desc->batch * (uint64_t)E)) {
            return BM_COMB_GPU;
        }
        return BM_COMB_CPU;
    }
    const int deep_shape = (uint64_t)E >= (uint64_t)V * 8ull ||
                           (uint64_t)E * 2ull < (uint64_t)V * 3ull;
    if (deep_shape && mf_arcs_local(rp, ci, V, E)) return BM_COMB_CPU;
    return BM_COMB_GPU;
}

bm_status bm_gpu_comb_maxflow_f32(bm_gpu_comb *ctx,
                                  const bm_comb_maxflow_desc *desc,
                                  void *rp_ptr, void *ci_ptr, void *cap_ptr,
                                  void *fl_ptr, void *mf_ptr, void *cm_ptr,
                                  const bm_comb_params *params,
                                  bm_comb_info *info)
{
    if (info != NULL) memset(info, 0, sizeof *info);
    if (ctx == NULL || desc == NULL || rp_ptr == NULL || mf_ptr == NULL ||
        (desc->n_edges > 0u &&
         (ci_ptr == NULL || cap_ptr == NULL || fl_ptr == NULL))) {
        return BM_ERR_ARG;
    }
    bm_status st = bm_comb_params_check(params);
    if (st != BM_OK) return st;
    st = bm_comb_maxflow_desc_check(desc);
    if (st != BM_OK) return st;

    @autoreleasepool {
        id<MTLBuffer> rp_buf = (__bridge id<MTLBuffer>)rp_ptr;
        id<MTLBuffer> ci_buf = (__bridge id<MTLBuffer>)ci_ptr;
        id<MTLBuffer> cap_buf = (__bridge id<MTLBuffer>)cap_ptr;
        id<MTLBuffer> fl_buf = (__bridge id<MTLBuffer>)fl_ptr;
        id<MTLBuffer> mf_buf = (__bridge id<MTLBuffer>)mf_ptr;
        id<MTLBuffer> cm_buf = (__bridge id<MTLBuffer>)cm_ptr;

        const uint32_t V = desc->n_verts, E = desc->n_edges, B = desc->batch;
        const uint64_t rp_b = ((uint64_t)V + 1ull) * 4ull;
        const uint64_t ci_b = (uint64_t)E * 4ull;
        const uint64_t be_b = (uint64_t)B * E * 4ull;
        const uint64_t b_b = (uint64_t)B * 4ull;
        const uint64_t cm_b = (uint64_t)B * V;
        if (!check_range(rp_buf, ctx->dev, 0u, rp_b) ||
            (E > 0u && !check_range(ci_buf, ctx->dev, 0u, ci_b)) ||
            (E > 0u && !check_range(cap_buf, ctx->dev, 0u, be_b)) ||
            (E > 0u && !check_range(fl_buf, ctx->dev, 0u, be_b)) ||
            !check_range(mf_buf, ctx->dev, 0u, b_b) ||
            (cm_buf != nil && !check_range(cm_buf, ctx->dev, 0u, cm_b))) {
            return BM_ERR_ARG;
        }
        const comb_mtl_range outs[3] = {
            {fl_buf, 0u, E > 0u ? be_b : 0ull},
            {mf_buf, 0u, b_b},
            {cm_buf, 0u, cm_buf != nil ? cm_b : 0ull}};
        const comb_mtl_range ins[3] = {
            {rp_buf, 0u, rp_b},
            {ci_buf, 0u, E > 0u ? ci_b : 0ull},
            {cap_buf, 0u, E > 0u ? be_b : 0ull}};
        if (check_mtl_overlaps(outs, 3u, ins, 3u)) return BM_ERR_ARG;

        const int has_priv = is_private_buf(rp_buf) || is_private_buf(ci_buf) ||
                             is_private_buf(cap_buf) || is_private_buf(fl_buf) ||
                             is_private_buf(mf_buf) || is_private_buf(cm_buf);
        if (has_priv &&
            (ctx->mode == BM_COMB_CPU || ctx->mode == BM_COMB_HETERO)) {
            return BM_ERR_ARG;
        }

        const uint64_t work = (uint64_t)B * ((uint64_t)V + E) * 32ull;
        const uint32_t nt = resolve_threads(params, work);
        const float *cap_host =
            cap_buf != nil ? (const float *)cap_buf.contents : NULL;
        bm_comb_mode eff = ctx->mode;
        if (eff == BM_COMB_AUTO) {
            eff = has_priv
                      ? BM_COMB_GPU
                      : mf_auto_mode(
                            desc, cap_host,
                            rp_buf != nil ? (const uint32_t *)rp_buf.contents
                                          : NULL,
                            ci_buf != nil ? (const uint32_t *)ci_buf.contents
                                          : NULL);
        }
        uint64_t step = lcm_u64(cacheline_step_u64((uint64_t)E * 4ull), 32ull);
        if (cm_buf != nil) step = lcm_u64(step, cacheline_step_u64(V));
        if (eff == BM_COMB_HETERO && B <= step) {
            eff = mf_auto_mode(desc, cap_host,
                               rp_buf != nil ? (const uint32_t *)rp_buf.contents
                                             : NULL,
                               ci_buf != nil ? (const uint32_t *)ci_buf.contents
                                             : NULL);
        }

        if (eff == BM_COMB_CPU) {
            return bm_cpu_comb_maxflow_f32(
                desc, (const uint32_t *)rp_buf.contents,
                ci_buf != nil ? (const uint32_t *)ci_buf.contents : NULL,
                cap_host,
                fl_buf != nil ? (float *)fl_buf.contents : NULL,
                (float *)mf_buf.contents,
                cm_buf != nil ? (uint8_t *)cm_buf.contents : NULL, params,
                info);
        }

        pthread_mutex_lock(&ctx->lock);
        if (eff == BM_COMB_HETERO) {
            const uint64_t key =
                mix_key(COP_MF, ((uint64_t)V << 32) | E, B,
                        ((uint64_t)nt << 1) | (info != NULL ? 1ull : 0ull));
            const int cal_wait = hetero_want_cal_wait(ctx, COP_MF, key);
            const double frac = hetero_choose_frac(ctx, COP_MF, key);
            uint64_t split = choose_gpu_items(B, frac, step);
            if (split != 0ull && hetero_alone_probe_due(ctx, COP_MF, key)) {
                split = 0ull;
            }
            if (split == 0ull) {
                const uint64_t ct0 = bm_cpu_now_ns();
                st = bm_cpu_comb_maxflow_f32(
                    desc, (const uint32_t *)rp_buf.contents,
                    ci_buf != nil ? (const uint32_t *)ci_buf.contents : NULL,
                    cap_buf != nil ? (const float *)cap_buf.contents : NULL,
                    fl_buf != nil ? (float *)fl_buf.contents : NULL,
                    (float *)mf_buf.contents,
                    cm_buf != nil ? (uint8_t *)cm_buf.contents : NULL, params,
                    info);
                const uint64_t ct1 = bm_cpu_now_ns();
                if (st == BM_OK) {
                    hetero_record_cpu_only(ctx, COP_MF, key, (double)work,
                                           ct1 - ct0);
                }
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }

            mf_prep_s pr;
            st = mf_prep_gpu(ctx->dev, ctx->sync_sc, V, E, (uint32_t)split, &pr);
            if (st != BM_OK) {
                pthread_mutex_unlock(&ctx->lock);
                return st;
            }
            const uint32_t bfs_steps = V < 32u ? ((V + 1u) & ~1u) : 32u;
            const uint32_t waves_ep = 16u;
            const uint32_t n_ep = 2u;

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            mf_encode_setup_and_p1(enc, lazy_cache_get(ctx), &pr, desc, (uint32_t)split,
                                   rp_buf, 0u, ci_buf, 0u, cap_buf, 0u, n_ep,
                                   waves_ep, bfs_steps);
            [enc endEncoding];

            const uint64_t t_wall0 = bm_cpu_now_ns();
            const int need_ts = cal_wait || (info != NULL);
            const uint64_t sig = need_ts ? 0ull : ++ctx->signal;
            if (sig != 0ull) [cb encodeSignalEvent:ctx->event value:sig];
            [cb commit];

            const uint64_t ct0 = bm_cpu_now_ns();
            bm_status cst = bm_comb_cpu_maxflow_range(
                desc, (const uint32_t *)rp_buf.contents,
                ci_buf != nil ? (const uint32_t *)ci_buf.contents : NULL,
                cap_buf != nil ? (const float *)cap_buf.contents : NULL,
                (uint32_t)split, B, fl_buf != nil ? (float *)fl_buf.contents : NULL,
                (float *)mf_buf.contents,
                cm_buf != nil ? (uint8_t *)cm_buf.contents : NULL, nt);
            const uint64_t cpu_ns = bm_cpu_now_ns() - ct0;

            double gns = 0.0;
            bm_status gst = BM_OK;
            if (need_ts) {
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    gst = BM_ERR_GPU;
                } else if (cb.GPUEndTime > cb.GPUStartTime &&
                           cb.GPUStartTime > 0.0) {
                    gns = (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
                }
            } else {
                gst = wait_event_spin(ctx, sig);
                if (gst != BM_OK) [cb waitUntilCompleted];
                else if (cb.status == MTLCommandBufferStatusError) gst = BM_ERR_GPU;
            }
            if (gst == BM_OK) {
                gst = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
            }
            if (gst == BM_OK && E > 0u) {
                if (((const uint32_t *)pr.ctl.contents)[0] != 0u) {
                    comb_mf_p p1 = {V, E, (uint32_t)split, desc->source,
                                    desc->sink, pr.q_shift, 0u, 0u, 0u,
                                    pr.n_blocks, 0u, 0u};
                    gst = mf_finish_phase_locked(ctx, &pr, p1, 32u, waves_ep,
                                                 128u, need_ts, &gns);
                }
                if (gst == BM_OK) {
                    comb_mf_p p2 = {V, E, (uint32_t)split, desc->source,
                                    desc->sink, pr.q_shift, 1u, 0u, 0u,
                                    pr.n_blocks, 0u, 0u};
                    gst = mf_finish_phase_locked(ctx, &pr, p2, 16u, waves_ep,
                                                 128u, need_ts, &gns);
                }
            }
            if (gst == BM_OK) {
                int need_cut_inline = 1;
                if (cm_buf != nil && E > 0u) {
                    comb_mf_p pc = {V, E, (uint32_t)split, desc->source,
                                    desc->sink, pr.q_shift, 2u, 0u, 1u,
                                    pr.n_blocks, 0u, 0u};
                    id<MTLCommandBuffer> cb2 = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc2 =
                        cb2 != nil ? [cb2 computeCommandEncoder] : nil;
                    if (enc2 == nil) {
                        gst = BM_ERR_METAL;
                    } else {
                        mf_encode_bfs(enc2, lazy_cache_get(ctx), &pr, pc, 32u, 0, 0u);
                        [enc2 endEncoding];
                        double dt = 0.0;
                        gst = commit_and_wait_locked(ctx, cb2, need_ts, &dt);
                        gns += dt;
                        if (gst == BM_OK) {
                            gst = mf_finish_bfs_locked(ctx, &pr, pc, 64u,
                                                       need_ts, &gns);
                        }
                        need_cut_inline = 0;
                    }
                }
                if (gst == BM_OK) {
                    id<MTLCommandBuffer> cb3 = [ctx->queue commandBuffer];
                    id<MTLComputeCommandEncoder> enc3 =
                        cb3 != nil ? [cb3 computeCommandEncoder] : nil;
                    if (enc3 == nil) {
                        gst = BM_ERR_METAL;
                    } else {
                        mf_encode_cut_and_fin(enc3, lazy_cache_get(ctx), &pr, desc,
                                              (uint32_t)split, fl_buf, 0u,
                                              mf_buf, 0u, cm_buf, 0u, nil, 0u,
                                              need_cut_inline, 32u, 0u);
                        [enc3 endEncoding];
                        double dt = 0.0;
                        gst = commit_and_wait_locked(ctx, cb3, need_ts, &dt);
                        gns += dt;
                        if (gst == BM_OK) {
                            gst = flags_status(
                                ((const uint32_t *)pr.st_buf.contents)[0]);
                        }
                    }
                }
            }
            const uint64_t wall_ns = bm_cpu_now_ns() - t_wall0;
            st = merge_err(gst, cst);
            if (st == BM_OK) {
                hetero_record_split(ctx, COP_MF, key, (double)work, split, B,
                                    (uint64_t)gns, cpu_ns, wall_ns, need_ts);
            }
            pthread_mutex_unlock(&ctx->lock);
            if (st != BM_OK) return st;

            if (info != NULL) {
                const float *mf = (const float *)mf_buf.contents;
                uint32_t bi = 0u;
                for (uint32_t b = 1u; b < B; b++) {
                    if (mf[b] > mf[bi]) bi = b;
                }
                info->gpu_items = split;
                info->cpu_items = B - split;
                info->gpu_ns = gns;
                host_stats_f32(mf, B, &info->output_rms, &info->output_peak);
                info->best_value = (double)mf[bi];
                info->best_index = bi;
                info->converged_count = B;
            }
            return BM_OK;
        }

        // Pure GPU path: single-CB gated fast path (setup + bounded P1 +
        // gated P2 + gated Cut + gated Finalize in 1 CB!) with exact adaptive
        // multi-CB fallback for arbitrarily deep or hard graphs (works with Private buffers!).
        mf_prep_s pr;
        st = mf_prep_gpu(ctx->dev, ctx->sync_sc, V, E, B, &pr);
        id<MTLBuffer> sum_sc =
            (st == BM_OK && info != NULL)
                ? ensure_sh(ctx->sync_sc, ctx->dev, SC_S_SUMMARY, 64ull)
                : nil;
        if (st != BM_OK || (info != NULL && sum_sc == nil)) {
            pthread_mutex_unlock(&ctx->lock);
            return st != BM_OK ? st : BM_ERR_METAL;
        }
        const int want_ts = (info != NULL);
        double gns = 0.0;
        const uint32_t waves_ep = 16u;

        // CB 1: Full single-CB attempt!
        {
            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            id<MTLComputeCommandEncoder> enc =
                cb != nil ? [cb computeCommandEncoder] : nil;
            if (enc == nil) {
                pthread_mutex_unlock(&ctx->lock);
                return BM_ERR_METAL;
            }
            mf_encode_setup(enc, lazy_cache_get(ctx), &pr, desc, B, rp_buf, 0u, ci_buf,
                            0u, cap_buf, 0u);
            if (E == 0u) {
                mf_encode_cut_and_fin(enc, lazy_cache_get(ctx), &pr, desc, B, fl_buf, 0u,
                                      mf_buf, 0u, cm_buf, 0u, sum_sc, 0u, 1, 0u,
                                      0u);
            } else if (mf_can_use_tg(V, E, B)) {
                const uint32_t max_ep =
                    desc->max_waves > 0u ? div_up_u32(desc->max_waves, 16u) : 32u;
                mf_encode_tg_solve(enc, lazy_cache_get(ctx), &pr, desc, B, cm_buf, 0u,
                                   max_ep, 0u);
                const uint32_t fin_gate = (cm_buf != nil) ? 7u : 6u;
                mf_encode_cut_and_fin(enc, lazy_cache_get(ctx), &pr, desc, B, fl_buf, 0u,
                                      mf_buf, 0u, nil, 0u, sum_sc, 0u, 0, 0u,
                                      fin_gate);
            } else {
                // Phase 1 fast start: 8-step bounded BFS (clamp=10) + 16 waves,
                // then 16-step BFS (clamp=18, skipped if already 0 active) + 16 waves.
                comb_mf_p p1 = {V, E, B, desc->source, desc->sink, pr.q_shift,
                                0u, 0u, 0u, pr.n_blocks, 0u, 0u};
                const uint32_t s0 = V < 10u ? ((V + 1u) & ~1u) : 8u;
                const uint32_t c0 = (s0 + 2u < V) ? (s0 + 2u) : 0u;
                mf_encode_bfs(enc, lazy_cache_get(ctx), &pr, p1, s0, 0, c0);
                mf_encode_rebuild_active(enc, lazy_cache_get(ctx), &pr, p1);
                mf_encode_waves(enc, lazy_cache_get(ctx), &pr, p1, 16u);

                const uint32_t s1 = V < 18u ? ((V + 1u) & ~1u) : 16u;
                const uint32_t c1 = (s1 + 2u < V) ? (s1 + 2u) : 0u;
                mf_encode_bfs(enc, lazy_cache_get(ctx), &pr, p1, s1, 1, c1);
                mf_encode_rebuild_active(enc, lazy_cache_get(ctx), &pr, p1);
                mf_encode_waves(enc, lazy_cache_get(ctx), &pr, p1, 16u);
                mf_encode_gate(enc, lazy_cache_get(ctx), &pr, p1, 5u, 0u);

                // Gated Phase 2 (runs iff ctl[5] == 1): 12-step BFS + 12 waves.
                comb_mf_p p2 = {V, E, B, desc->source, desc->sink, pr.q_shift,
                                1u, 0u, 0u, pr.n_blocks, 5u, 0u};
                const uint32_t s2 = V < 14u ? ((V + 1u) & ~1u) : 12u;
                const uint32_t c2 = (s2 + 2u < V) ? (s2 + 2u) : 0u;
                mf_encode_bfs(enc, lazy_cache_get(ctx), &pr, p2, s2, 0, c2);
                mf_encode_rebuild_active(enc, lazy_cache_get(ctx), &pr, p2);
                mf_encode_waves(enc, lazy_cache_get(ctx), &pr, p2, 12u);
                mf_encode_gate(enc, lazy_cache_get(ctx), &pr, p2, 6u, 5u);

                // Gated Cut-BFS (if cm_buf != nil, runs iff ctl[6] == 1).
                uint32_t fin_gate = 6u;
                if (cm_buf != nil) {
                    comb_mf_p pc = {V, E, B, desc->source, desc->sink,
                                    pr.q_shift, 2u, 0u, 1u, pr.n_blocks, 6u, 0u};
                    const uint32_t sc_s = V < 18u ? ((V + 1u) & ~1u) : 16u;
                    mf_encode_bfs(enc, lazy_cache_get(ctx), &pr, pc, sc_s, 0, 0u);
                    mf_encode_gate(enc, lazy_cache_get(ctx), &pr, pc, 7u, 6u);
                    fin_gate = 7u;
                }
                mf_encode_cut_and_fin(enc, lazy_cache_get(ctx), &pr, desc, B, fl_buf, 0u,
                                      mf_buf, 0u, cm_buf, 0u, sum_sc, 0u, 0, 0u,
                                      fin_gate);
            }
            [enc endEncoding];
            double dt = 0.0;
            st = commit_and_wait_locked(ctx, cb, want_ts, &dt);
            gns += dt;
            if (st == BM_OK) {
                st = flags_status(((const uint32_t *)pr.st_buf.contents)[0]);
            }
        }

        // Exact multi-CB continuation ONLY if the 1-CB fast path did not finish.
        if (st == BM_OK && E > 0u) {
            const uint32_t *ctlp = (const uint32_t *)pr.ctl.contents;
            const uint32_t p1_ok = ctlp[5];
            const uint32_t p2_ok = ctlp[6];
            const uint32_t cut_ok = (cm_buf != nil) ? ctlp[7] : p2_ok;
            if (!cut_ok) {
                if (!p1_ok) {
                    comb_mf_p p1 = {V, E, B, desc->source, desc->sink,
                                    pr.q_shift, 0u, 0u, 0u, pr.n_blocks, 0u, 0u};
                    const uint32_t max_p1 =
                        desc->max_waves > 0u
                            ? div_up_u32(desc->max_waves, waves_ep)
                            : 256u;
                    st = mf_finish_phase_locked(ctx, &pr, p1, 32u, waves_ep,
                                                max_p1, want_ts, &gns);
                }
                if (st == BM_OK && !p2_ok) {
                    comb_mf_p p2 = {V, E, B, desc->source, desc->sink,
                                    pr.q_shift, 1u, 0u, 0u, pr.n_blocks, 0u, 0u};
                    st = mf_finish_phase_locked(ctx, &pr, p2, 32u, waves_ep,
                                                128u, want_ts, &gns);
                }
                if (st == BM_OK) {
                    int need_cut_inline = 1;
                    if (cm_buf != nil) {
                        comb_mf_p pc = {V, E, B, desc->source, desc->sink,
                                        pr.q_shift, 2u, 0u, 1u, pr.n_blocks,
                                        0u, 0u};
                        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc =
                            cb != nil ? [cb computeCommandEncoder] : nil;
                        if (enc == nil) {
                            st = BM_ERR_METAL;
                        } else {
                            mf_encode_bfs(enc, lazy_cache_get(ctx), &pr, pc, 32u, 0, 0u);
                            [enc endEncoding];
                            double dt = 0.0;
                            st = commit_and_wait_locked(ctx, cb, want_ts, &dt);
                            gns += dt;
                            if (st == BM_OK) {
                                st = mf_finish_bfs_locked(ctx, &pr, pc, 64u,
                                                          want_ts, &gns);
                            }
                            need_cut_inline = 0;
                        }
                    }
                    if (st == BM_OK) {
                        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
                        id<MTLComputeCommandEncoder> enc =
                            cb != nil ? [cb computeCommandEncoder] : nil;
                        if (enc == nil) {
                            st = BM_ERR_METAL;
                        } else {
                            mf_encode_cut_and_fin(enc, lazy_cache_get(ctx), &pr, desc, B,
                                                  fl_buf, 0u, mf_buf, 0u,
                                                  cm_buf, 0u, sum_sc, 0u,
                                                  need_cut_inline, 32u, 0u);
                            [enc endEncoding];
                            double dt = 0.0;
                            st = commit_and_wait_locked(ctx, cb, want_ts, &dt);
                            gns += dt;
                            if (st == BM_OK) {
                                st = flags_status(
                                    ((const uint32_t *)pr.st_buf.contents)[0]);
                            }
                        }
                    }
                }
            }
        }

        if (st == BM_OK && info != NULL) {
            const float *sm = (const float *)sum_sc.contents;
            info->gpu_items = B;
            info->cpu_items = 0u;
            info->gpu_ns = gns;
            info->output_rms = (double)sm[0];
            info->output_peak = (double)sm[1];
            info->best_value = (double)sm[2];
            info->converged_count = B;
            if (!is_private_buf(mf_buf)) {
                const float *mf = (const float *)mf_buf.contents;
                uint32_t bi = 0u;
                for (uint32_t b = 1u; b < B; b++) {
                    if (mf[b] > mf[bi]) bi = b;
                }
                info->best_index = bi;
            }
        }
        pthread_mutex_unlock(&ctx->lock);
        return st;
    }
}
