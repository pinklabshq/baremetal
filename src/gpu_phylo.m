// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/phylo.h>
#include <baremetal/timing.h>

#define PHYLO_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU range helpers from src/cpu_phylo.c
PHYLO_HIDDEN uint32_t bm_phylo_pcores(void);
PHYLO_HIDDEN bm_status bm_phylo_cpu_trans_range(
    const float *q_mat, const float *pi, const float *branch_lens,
    const float *rate_cats, float *p_out, float *dp_out, float *d2p_out,
    const bm_phylo_trans_params *params, uint32_t b0, uint32_t b1,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out);
PHYLO_HIDDEN bm_status bm_phylo_cpu_felsenstein_range(
    const bm_phylo_postorder_op *ops, const uint8_t *tip_states,
    const float *site_weights, const float *trans_probs, const float *pi,
    const float *rate_weights, float *site_logl_out,
    const bm_phylo_felsenstein_params *params, uint32_t s0, uint32_t s1,
    double *tot_logl_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out);
PHYLO_HIDDEN bm_status bm_phylo_cpu_nni_pass1_range(
    const bm_phylo_postorder_op *ops, const uint8_t *tip_states,
    const float *site_weights, const float *q_mat, const float *pi,
    const float *branch_lens, const float *rate_cats, const float *rate_weights,
    const bm_phylo_nni_params *params, uint32_t s0, uint32_t s1,
    double *grad_sum_out, double *hess_sum_out, double *nni_sum_out,
    double *base_logl_out, bm_phylo_nni_edge *nni_edges_out);
PHYLO_HIDDEN void bm_phylo_nr_build_cands(const float *cur_t,
                                          const double *grad,
                                          const double *hess, uint32_t E,
                                          float tmin, float tmax,
                                          float *cands_out);
PHYLO_HIDDEN bm_status bm_phylo_cpu_nni_eval_cands_range(
    const bm_phylo_postorder_op *ops, const uint8_t *tip_states,
    const float *site_weights, const float *q_mat, const float *pi,
    const float *base_branch_lens, const float *cand_lens,
    const float *rate_cats, const float *rate_weights,
    const bm_phylo_nni_params *params, uint32_t s0, uint32_t s1,
    int want_derivs, double *ll_sum_out, double *g_sum_out, double *h_sum_out);
PHYLO_HIDDEN bm_status bm_phylo_cpu_dist_range(
    const uint32_t *packed_seq, float *dist_out,
    const bm_phylo_dist_params *params, uint32_t r0, uint32_t r1,
    double *ssq_sc_out, double *ssq_ss_out, double *peak_out);
PHYLO_HIDDEN void bm_phylo_cpu_dist_mirror(float *dist_mat, uint32_t n_taxa,
                                           uint32_t split, uint32_t threads,
                                           double *ssq_sc_out,
                                           double *ssq_ss_out);
PHYLO_HIDDEN bm_status bm_phylo_cpu_wf_range(
    const float *init_freq, const float *mig_mat, float *final_freq_out,
    double *het_sum_out, uint32_t *sfs_out, float *traj_out,
    const bm_phylo_wf_params *params, uint32_t b0, uint32_t b1,
    uint64_t *fix_cnt_out, uint64_t *loss_cnt_out, double *ssq_sc_out,
    double *ssq_ss_out, double *peak_out);

#define PHYLO_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define PHYLO_POOL_KEEP 8u
#define PHYLO_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define PHYLO_TG 256u
#define PHYLO_SUM_BYTES ((size_t)BM_PHYLO_SUMMARY_WORDS * sizeof(uint32_t))
#define PHYLO_ST_NONFINITE 1u
#define PHYLO_ST_RANGE 2u
#define PHYLO_MAX_STACK 14u
#define PHYLO_NR_CANDS 6u

#define PHYLO_HETERO_CAL_CALLS 4u
#define PHYLO_HETERO_WINDOW 64u
#define PHYLO_HETERO_ALONE_TICK 32u
#define PHYLO_HETERO_MIN_FRAC 0.05
#define PHYLO_HETERO_MAX_FRAC 0.97
#define PHYLO_HETERO_HYSTERESIS 0.02
#define PHYLO_HETERO_RATE_ALPHA 0.50
#define PHYLO_HETERO_SNAP_RATIO 1.25
#define PHYLO_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_phylo_mode m)
{
    return m >= BM_PHYLO_AUTO && m <= BM_PHYLO_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// 4-byte offset alignment, buffer bounds, and 32-bit shader-offset wrap guard.
static inline int check_range(id<MTLBuffer> buf, size_t off, size_t need)
{
    if (buf == nil || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct phylo_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} phylo_mtl_range;

static inline int mtl_ranges_overlap(phylo_mtl_range a, phylo_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const phylo_mtl_range *outs, size_t n_outs,
                              const phylo_mtl_range *ins, size_t n_ins)
{
    for (size_t i = 0u; i < n_outs; i++) {
        if (outs[i].buf == nil || outs[i].len == 0u) continue;
        for (size_t j = i + 1u; j < n_outs; j++) {
            if (mtl_ranges_overlap(outs[i], outs[j])) return 1;
        }
        for (size_t j = 0u; j < n_ins; j++) {
            if (mtl_ranges_overlap(outs[i], ins[j])) return 1;
        }
    }
    return 0;
}

static inline uint32_t div_up(uint32_t a, uint32_t b)
{
    return (a + b - 1u) / b;
}

static inline int mul_u64_ovf(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0ull && b > UINT64_MAX / a) return 1;
    *out = a * b;
    return 0;
}

static uint64_t gcd_u64(uint64_t a, uint64_t b)
{
    while (b != 0ull) {
        uint64_t t = a % b;
        a = b;
        b = t;
    }
    return a;
}

static uint64_t lcm_u64(uint64_t a, uint64_t b)
{
    if (a == 0ull || b == 0ull) return a > b ? a : b;
    return (a / gcd_u64(a, b)) * b;
}

static uint64_t cacheline_step_u64(uint64_t item_bytes)
{
    uint64_t r = item_bytes & 127ull;
    if (r == 0ull) return 1ull;
    return 128ull / gcd_u64(r, 128ull);
}

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & PHYLO_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & PHYLO_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

// Shared host/device structs (layout-verified via _Static_assert)
typedef struct PhyloSsq {
    float sc;
    float ss;
} PhyloSsq;

typedef struct PhyloStatHost {
    uint32_t status_flags;
    uint32_t count;
    float total;
    float aux;
    PhyloSsq ssq;
    float peak;
    float extra;
} PhyloStatHost;

_Static_assert(sizeof(PhyloSsq) == 8u, "PhyloSsq layout");
_Static_assert(sizeof(PhyloStatHost) == 32u, "PhyloStatHost layout");
_Static_assert(sizeof(bm_phylo_postorder_op) == 24u, "postorder_op layout");
_Static_assert(sizeof(bm_phylo_nni_edge) == 32u, "nni_edge layout");
_Static_assert(sizeof(bm_phylo_nj_merge) == 24u, "nj_merge layout");

typedef struct PhyloQDecompG {
    uint32_t S;
    uint32_t reversible;
    uint32_t pad0, pad1;
    float Q[400];
    float Q2[400];
    float V[400];
    float W[400];
    float lam[20];
    float pi[20];
} PhyloQDecompG;

typedef struct PhyloSchedOpG {
    uint32_t left_is_tip;
    uint32_t right_is_tip;
    uint32_t left_id;
    uint32_t right_id;
    uint32_t left_edge;
    uint32_t right_edge;
    uint32_t dst_slot;
    uint32_t flags;
} PhyloSchedOpG;

_Static_assert(sizeof(PhyloSchedOpG) == 32u, "PhyloSchedOpG layout");

typedef struct PhyloTransP {
    uint32_t S;
    uint32_t n_branches;
    uint32_t n_rates;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t has_pi;
    uint32_t has_rc;
    uint32_t has_dp;
    uint32_t has_d2p;
    uint32_t n_blocks;
    uint32_t pad0, pad1;
} PhyloTransP;

typedef struct PhyloFelsP {
    uint32_t n_taxa;
    uint32_t n_branches;
    uint32_t n_sites;
    uint32_t n_rates;
    uint32_t n_states;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t has_sw;
    uint32_t has_rw;
    uint32_t n_blocks;
    uint32_t pad0, pad1;
} PhyloFelsP;

typedef struct PhyloNniP {
    uint32_t n_taxa;
    uint32_t n_branches;
    uint32_t n_sites;
    uint32_t n_rates;
    uint32_t n_states;
    uint32_t s_start;
    uint32_t s_end;
    uint32_t has_sw;
    uint32_t has_rc;
    uint32_t has_rw;
    uint32_t has_opt;
    uint32_t has_edges_out;
    uint32_t n_workers;
    uint32_t sites_per_worker;
    uint32_t need_derivs;
    uint32_t n_nr_iters;
    float tmin;
    float tmax;
    uint32_t pad0, pad1;
} PhyloNniP;

typedef struct PhyloDistP {
    uint32_t n_taxa;
    uint32_t n_sites;
    uint32_t nw;
    uint32_t tail_mask;
    uint32_t model;
    uint32_t r_start;
    uint32_t r_end;
    float max_dist;
    uint32_t n_blocks;
    uint32_t pad0, pad1, pad2;
} PhyloDistP;

typedef struct PhyloNjCandG {
    float val;
    uint32_t i;
    uint32_t j;
    uint32_t ca;
    uint32_t cb;
    uint32_t pad0;
} PhyloNjCandG;

_Static_assert(sizeof(PhyloNjCandG) == 24u, "PhyloNjCandG layout");

typedef struct PhyloNjP {
    uint32_t N;
    uint32_t stride;
    uint32_t n;
    uint32_t step;
    uint32_t is_upgma;
    uint32_t clamp_neg;
    uint32_t n_blocks;
    uint32_t pad0;
} PhyloNjP;

typedef struct PhyloWfP {
    uint32_t n_loci;
    uint32_t n_gens;
    uint32_t n_demes;
    uint32_t n_e;
    float sel_s;
    float dom_h;
    float mut_u;
    float mut_v;
    uint32_t n_sfs_bins;
    uint32_t k0;
    uint32_t k1;
    uint32_t b_start;
    uint32_t b_end;
    uint32_t has_mig;
    uint32_t has_het;
    uint32_t has_sfs;
    uint32_t has_traj;
    uint32_t n_blocks;
    uint32_t pad0, pad1;
} PhyloWfP;

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shading Language Source (MTLMathModeSafe)
// Part 1: Common Utilities, Op 1 (Trans Probs), Op 2 (Felsenstein Pruning)
// ---------------------------------------------------------------------------

static NSString *phylo_metal_source_part1(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint ST_NONFINITE = 1u;\n"
        "constant uint ST_RANGE = 2u;\n"
        "constant float LN2_HI = 0.693145751953125f;\n"
        "constant float LN2_LO = 1.428606765330187045e-6f;\n"
        "constant float INV_LN2 = 1.44269504088896340736f;\n"
        "constant uint MAX_STACK = 14u;\n"
        "constant uint NR_CANDS = 6u;\n"
        "\n"
        "struct PhyloSsq { float sc; float ss; };\n"
        "struct PhyloStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint count;\n"
        "    float total;\n"
        "    float aux;\n"
        "    PhyloSsq ssq;\n"
        "    float peak;\n"
        "    float extra;\n"
        "};\n"
        "struct PostOp {\n"
        "    uint parent, left, right, left_edge, right_edge, reserved;\n"
        "};\n"
        "struct NniEdge {\n"
        "    uint node_u, node_v, child_a, child_b, child_c, child_d, edge_id, edge_id2;\n"
        "};\n"
        "struct NjMerge {\n"
        "    uint parent, left, right;\n"
        "    float left_len, right_len, height;\n"
        "};\n"
        "struct QDecompG {\n"
        "    uint S, reversible, pad0, pad1;\n"
        "    float Q[400], Q2[400], V[400], W[400], lam[20], pi[20];\n"
        "};\n"
        "struct SchedOpG {\n"
        "    uint left_is_tip, right_is_tip, left_id, right_id;\n"
        "    uint left_edge, right_edge, dst_slot, flags;\n"
        "};\n"
        "struct TransP {\n"
        "    uint S, n_branches, n_rates, b_start, b_end;\n"
        "    uint has_pi, has_rc, has_dp, has_d2p, n_blocks, pad0, pad1;\n"
        "};\n"
        "struct FelsP {\n"
        "    uint n_taxa, n_branches, n_sites, n_rates, n_states;\n"
        "    uint s_start, s_end, has_sw, has_rw, n_blocks, pad0, pad1;\n"
        "};\n"
        "struct NniP {\n"
        "    uint n_taxa, n_branches, n_sites, n_rates, n_states;\n"
        "    uint s_start, s_end, has_sw, has_rc, has_rw, has_opt, has_edges_out;\n"
        "    uint n_workers, sites_per_worker, need_derivs, n_nr_iters;\n"
        "    float tmin, tmax;\n"
        "    uint pad0, pad1;\n"
        "};\n"
        "struct DistP {\n"
        "    uint n_taxa, n_sites, nw, tail_mask, model, r_start, r_end;\n"
        "    float max_dist;\n"
        "    uint n_blocks, pad0, pad1, pad2;\n"
        "};\n"
        "struct NjCandG { float val; uint i, j, ca, cb, pad0; };\n"
        "struct NjP { uint N, stride, n, step, is_upgma, clamp_neg, n_blocks, pad0; };\n"
        "struct WfP {\n"
        "    uint n_loci, n_gens, n_demes, n_e;\n"
        "    float sel_s, dom_h, mut_u, mut_v;\n"
        "    uint n_sfs_bins, k0, k1, b_start, b_end;\n"
        "    uint has_mig, has_het, has_sfs, has_traj, n_blocks, pad0, pad1;\n"
        "};\n"
        "\n"
        "static inline void set_st(device PhyloStat *st, uint bit) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, bit, memory_order_relaxed);\n"
        "}\n"
        "static inline PhyloSsq ssq_add(PhyloSsq a, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f || !isfinite(ax)) return a;\n"
        "    if (a.sc == 0.0f) return PhyloSsq{ax, 1.0f};\n"
        "    if (ax > a.sc) {\n"
        "        float r = a.sc / ax;\n"
        "        return PhyloSsq{ax, fma(a.ss, r * r, 1.0f)};\n"
        "    }\n"
        "    float r = ax / a.sc;\n"
        "    return PhyloSsq{a.sc, fma(r, r, a.ss)};\n"
        "}\n"
        "static inline PhyloSsq ssq_merge(PhyloSsq a, PhyloSsq b) {\n"
        "    if (!isfinite(b.sc) || !isfinite(b.ss) || b.sc == 0.0f) return a;\n"
        "    if (!isfinite(a.sc) || !isfinite(a.ss) || a.sc == 0.0f) return b;\n"
        "    if (b.sc > a.sc) {\n"
        "        float r = a.sc / b.sc;\n"
        "        return PhyloSsq{b.sc, fma(a.ss, r * r, b.ss)};\n"
        "    }\n"
        "    float r = b.sc / a.sc;\n"
        "    return PhyloSsq{a.sc, fma(b.ss, r * r, a.ss)};\n"
        "}\n"
        "static inline void write_summary_words(device uint *sum_out, uint st_flags,\n"
        "                                       float m0, float m1, float m2,\n"
        "                                       uint cnt, uint aux0) {\n"
        "    float st_f = ((st_flags & ST_NONFINITE) != 0u) ? 1.0f\n"
        "               : (((st_flags & ST_RANGE) != 0u) ? 2.0f : 0.0f);\n"
        "    if (st_flags != 0u) { m0 = 0.0f; m1 = 0.0f; m2 = 0.0f; }\n"
        "    sum_out[0] = as_type<uint>(m0);\n"
        "    sum_out[1] = as_type<uint>(m1);\n"
        "    sum_out[2] = as_type<uint>(m2);\n"
        "    sum_out[3] = as_type<uint>(st_f);\n"
        "    sum_out[4] = cnt;\n"
        "    sum_out[5] = st_flags;\n"
        "    sum_out[6] = aux0;\n"
        "    sum_out[7] = 0u;\n"
        "}\n"
        "static inline float pow2_rescale(float m, thread int &de) {\n"
        "    uint bits = as_type<uint>(m);\n"
        "    int e = int((bits >> 23) & 0xFFu) - 127;\n"
        "    if (e >= -125 && e <= 125) {\n"
        "        de = e;\n"
        "        return as_type<float>(uint(127 - e) << 23);\n"
        "    }\n"
        "    int fe = 0;\n"
        "    (void)frexp(m, fe);\n"
        "    de = fe;\n"
        "    return ldexp(1.0f, -fe);\n"
        "}\n"
        "\n"
        "kernel void phylo_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                           constant uint &n [[buffer(1)]],\n"
        "                           uint gid [[thread_position_in_grid]]) {\n"
        "    uint base = gid * 4u;\n"
        "    for (uint k = 0u; k < 4u && base + k < n; k++) buf[base + k] = 0u;\n"
        "}\n"
        "\n"
        "// ---- Op 1: Substitution Matrix Eigendecomposition & Pade [6/6] ----\n"
        "kernel void phylo_trans_decomp(device const float *q_mat [[buffer(0)]],\n"
        "                               device const float *pi [[buffer(1)]],\n"
        "                               device const float *rate_cats [[buffer(2)]],\n"
        "                               device const float *branch_lens [[buffer(3)]],\n"
        "                               device QDecompG *qd [[buffer(4)]],\n"
        "                               device PhyloStat *st [[buffer(5)]],\n"
        "                               constant TransP &p [[buffer(6)]],\n"
        "                               uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint lf = 0u;\n"
        "    for (uint b = tid; b < p.n_branches; b += 256u) {\n"
        "        float tb = branch_lens[b];\n"
        "        if (!isfinite(tb)) lf |= ST_NONFINITE;\n"
        "        else if (tb < 0.0f) lf |= ST_RANGE;\n"
        "    }\n"
        "    if (p.has_rc != 0u) {\n"
        "        for (uint c = tid; c < p.n_rates; c += 256u) {\n"
        "            float rc = rate_cats[c];\n"
        "            if (!isfinite(rc)) lf |= ST_NONFINITE;\n"
        "            else if (rc < 0.0f) lf |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    if (lf != 0u) set_st(st, lf);\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    if (tid != 0u) return;\n"
        "    const uint S = p.S;\n"
        "    qd->S = S;\n"
        "    qd->reversible = 0u;\n"
        "    uint qf = 0u;\n"
        "    float qmax = 0.0f;\n"
        "    for (uint i = 0u; i < S; i++) {\n"
        "        float rsum = 0.0f;\n"
        "        for (uint j = 0u; j < S; j++) {\n"
        "            float v = q_mat[i * S + j];\n"
        "            if (!isfinite(v)) { qf |= ST_NONFINITE; continue; }\n"
        "            qd->Q[i * S + j] = v;\n"
        "            float av = fabs(v);\n"
        "            if (av > qmax) qmax = av;\n"
        "            if (i != j && v < -1e-6f) qf |= ST_RANGE;\n"
        "            rsum += v;\n"
        "        }\n"
        "        if ((qf & ST_NONFINITE) == 0u) {\n"
        "            float rtol = 1e-3f * max(qmax, 1.0f);\n"
        "            if (fabs(rsum) > rtol) qf |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    float pi_sum = 0.0f;\n"
        "    if (p.has_pi != 0u) {\n"
        "        for (uint i = 0u; i < S; i++) {\n"
        "            float v = pi[i];\n"
        "            if (!isfinite(v)) qf |= ST_NONFINITE;\n"
        "            else if (v <= 0.0f) qf |= ST_RANGE;\n"
        "            else { qd->pi[i] = v; pi_sum += v; }\n"
        "        }\n"
        "        if ((qf & ST_NONFINITE) == 0u && fabs(pi_sum - 1.0f) > 1e-3f) qf |= ST_RANGE;\n"
        "    }\n"
        "    if (qf != 0u) { set_st(st, qf); return; }\n"
        "    for (uint i = 0u; i < S; i++) {\n"
        "        for (uint j = 0u; j < S; j++) {\n"
        "            float s = 0.0f;\n"
        "            for (uint k = 0u; k < S; k++) s = fma(qd->Q[i * S + k], qd->Q[k * S + j], s);\n"
        "            qd->Q2[i * S + j] = s;\n"
        "        }\n"
        "    }\n"
        "    uint rev = p.has_pi;\n"
        "    if (rev != 0u) {\n"
        "        float rtol = 1e-4f * max(qmax, 1.0f);\n"
        "        for (uint i = 0u; i < S && rev != 0u; i++) {\n"
        "            for (uint j = i + 1u; j < S; j++) {\n"
        "                if (fabs(qd->pi[i] * qd->Q[i * S + j] - qd->pi[j] * qd->Q[j * S + i]) > rtol) {\n"
        "                    rev = 0u; break;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    qd->reversible = rev;\n"
        "    if (rev == 0u) return;\n"
        "    float sp[20], A[400], U[400];\n"
        "    for (uint i = 0u; i < S; i++) sp[i] = sqrt(qd->pi[i]);\n"
        "    float amax = 0.0f;\n"
        "    for (uint i = 0u; i < S; i++) {\n"
        "        A[i * S + i] = qd->Q[i * S + i];\n"
        "        amax = max(amax, fabs(A[i * S + i]));\n"
        "        for (uint j = i + 1u; j < S; j++) {\n"
        "            float aij = 0.5f * ((sp[i] / sp[j]) * qd->Q[i * S + j] +\n"
        "                                (sp[j] / sp[i]) * qd->Q[j * S + i]);\n"
        "            A[i * S + j] = aij;\n"
        "            A[j * S + i] = aij;\n"
        "            amax = max(amax, fabs(aij));\n"
        "        }\n"
        "        for (uint j = 0u; j < S; j++) U[i * S + j] = (i == j) ? 1.0f : 0.0f;\n"
        "    }\n"
        "    if (amax > 0.0f) {\n"
        "        // Normalize A by direct / amax so tiny/huge Q stay O(1) without FTZ\n"
        "        for (uint k = 0u; k < S * S; k++) A[k] = A[k] / amax;\n"
        "        for (uint sw = 0u; sw < 40u; sw++) {\n"
        "            float off_max = 0.0f;\n"
        "            for (uint ip = 0u; ip < S; ip++) {\n"
        "                for (uint iq = ip + 1u; iq < S; iq++) {\n"
        "                    float apq = A[ip * S + iq];\n"
        "                    float aabs = fabs(apq);\n"
        "                    if (aabs > off_max) off_max = aabs;\n"
        "                    if (aabs <= 1e-7f) continue;\n"
        "                    float app = A[ip * S + ip];\n"
        "                    float aqq = A[iq * S + iq];\n"
        "                    float tau = (aqq - app) / (2.0f * apq);\n"
        "                    float t = (tau >= 0.0f)\n"
        "                        ? (1.0f / (tau + sqrt(fma(tau, tau, 1.0f))))\n"
        "                        : (-1.0f / (-tau + sqrt(fma(tau, tau, 1.0f))));\n"
        "                    float c = 1.0f / sqrt(fma(t, t, 1.0f));\n"
        "                    float s = t * c;\n"
        "                    A[ip * S + ip] = app - t * apq;\n"
        "                    A[iq * S + iq] = aqq + t * apq;\n"
        "                    A[ip * S + iq] = 0.0f;\n"
        "                    A[iq * S + ip] = 0.0f;\n"
        "                    for (uint r = 0u; r < S; r++) {\n"
        "                        if (r == ip || r == iq) continue;\n"
        "                        float arp = A[r * S + ip], arq = A[r * S + iq];\n"
        "                        float np = c * arp - s * arq;\n"
        "                        float nq = s * arp + c * arq;\n"
        "                        A[r * S + ip] = np; A[ip * S + r] = np;\n"
        "                        A[r * S + iq] = nq; A[iq * S + r] = nq;\n"
        "                    }\n"
        "                    for (uint r = 0u; r < S; r++) {\n"
        "                        float urp = U[r * S + ip], urq = U[r * S + iq];\n"
        "                        U[r * S + ip] = c * urp - s * urq;\n"
        "                        U[r * S + iq] = s * urp + c * urq;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            if (off_max <= 1e-7f) break;\n"
        "        }\n"
        "        for (uint k = 0u; k < S; k++) {\n"
        "            float ev = A[k * S + k] * amax;\n"
        "            if (fabs(ev) < 1e-6f * max(amax, 1.0f) || ev > 0.0f) ev = 0.0f;\n"
        "            qd->lam[k] = ev;\n"
        "        }\n"
        "    } else {\n"
        "        for (uint k = 0u; k < S; k++) qd->lam[k] = 0.0f;\n"
        "    }\n"
        "    for (uint i = 0u; i < S; i++) {\n"
        "        for (uint k = 0u; k < S; k++) {\n"
        "            qd->V[i * S + k] = U[i * S + k] / sp[i];\n"
        "            qd->W[k * S + i] = U[i * S + k] * sp[i];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void gpu_mat_mul(uint S, threadgroup const float *A,\n"
        "                               threadgroup const float *B,\n"
        "                               threadgroup float *C) {\n"
        "    for (uint i = 0u; i < S; i++) {\n"
        "        for (uint j = 0u; j < S; j++) {\n"
        "            float s = 0.0f;\n"
        "            for (uint k = 0u; k < S; k++) s = fma(A[i * S + k], B[k * S + j], s);\n"
        "            C[i * S + j] = s;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void gpu_pade66_expm(uint S, device const float *Q, float rt,\n"
        "                                   threadgroup float *B, threadgroup float *B2,\n"
        "                                   threadgroup float *B4, threadgroup float *B6,\n"
        "                                   threadgroup float *U, threadgroup float *V,\n"
        "                                   threadgroup float *D, threadgroup float *N,\n"
        "                                   threadgroup float *X) {\n"
        "    const uint SS = S * S;\n"
        "    float ninf = 0.0f;\n"
        "    for (uint i = 0u; i < S; i++) {\n"
        "        float rs = 0.0f;\n"
        "        for (uint j = 0u; j < S; j++) rs += fabs(Q[i * S + j] * rt);\n"
        "        if (rs > ninf) ninf = rs;\n"
        "    }\n"
        "    int sq = 0;\n"
        "    if (ninf > 0.25f) {\n"
        "        float e = ceil(log2(ninf / 0.25f));\n"
        "        if (e > 30.0f) e = 30.0f;\n"
        "        sq = int(e);\n"
        "    }\n"
        "    float sc = ldexp(1.0f, -sq);\n"
        "    for (uint k = 0u; k < SS; k++) B[k] = (Q[k] * rt) * sc;\n"
        "    gpu_mat_mul(S, B, B, B2);\n"
        "    gpu_mat_mul(S, B2, B2, B4);\n"
        "    gpu_mat_mul(S, B4, B2, B6);\n"
        "    for (uint k = 0u; k < SS; k++) {\n"
        "        float eye = ((k / S) == (k % S)) ? 1.0f : 0.0f;\n"
        "        X[k] = fma(0.5f, eye, fma(1.0f / 66.0f, B2[k], (1.0f / 15840.0f) * B4[k]));\n"
        "        V[k] = fma(1.0f, eye, fma(5.0f / 44.0f, B2[k],\n"
        "                   fma(1.0f / 792.0f, B4[k], (1.0f / 665280.0f) * B6[k])));\n"
        "    }\n"
        "    gpu_mat_mul(S, B, X, U);\n"
        "    for (uint k = 0u; k < SS; k++) { N[k] = V[k] + U[k]; D[k] = V[k] - U[k]; }\n"
        "    for (uint k = 0u; k < S; k++) {\n"
        "        uint piv = k;\n"
        "        float best = fabs(D[k * S + k]);\n"
        "        for (uint r = k + 1u; r < S; r++) {\n"
        "            float av = fabs(D[r * S + k]);\n"
        "            if (av > best) { best = av; piv = r; }\n"
        "        }\n"
        "        if (piv != k) {\n"
        "            for (uint j = 0u; j < S; j++) {\n"
        "                float td = D[k * S + j]; D[k * S + j] = D[piv * S + j]; D[piv * S + j] = td;\n"
        "                float tn = N[k * S + j]; N[k * S + j] = N[piv * S + j]; N[piv * S + j] = tn;\n"
        "            }\n"
        "        }\n"
        "        float diag = D[k * S + k];\n"
        "        for (uint r = k + 1u; r < S; r++) {\n"
        "            float f = D[r * S + k] / diag;\n"
        "            D[r * S + k] = 0.0f;\n"
        "            for (uint j = k + 1u; j < S; j++) D[r * S + j] -= f * D[k * S + j];\n"
        "            for (uint j = 0u; j < S; j++) N[r * S + j] -= f * N[k * S + j];\n"
        "        }\n"
        "    }\n"
        "    for (int r = int(S) - 1; r >= 0; r--) {\n"
        "        float diag = D[uint(r) * S + uint(r)];\n"
        "        for (uint j = 0u; j < S; j++) {\n"
        "            float sv = N[uint(r) * S + j];\n"
        "            for (uint k = uint(r) + 1u; k < S; k++) sv -= D[uint(r) * S + k] * X[k * S + j];\n"
        "            X[uint(r) * S + j] = sv / diag;\n"
        "        }\n"
        "    }\n"
        "    for (int s = 0; s < sq; s++) {\n"
        "        gpu_mat_mul(S, X, X, U);\n"
        "        for (uint k = 0u; k < SS; k++) X[k] = U[k];\n"
        "    }\n"
        "    for (uint i = 0u; i < S; i++) {\n"
        "        float rs = 0.0f;\n"
        "        for (uint j = 0u; j < S; j++) {\n"
        "            float v = X[i * S + j];\n"
        "            if (v < 0.0f && v > -1e-5f) v = 0.0f;\n"
        "            X[i * S + j] = v;\n"
        "            rs += v;\n"
        "        }\n"
        "        if (rs > 0.0f && fabs(rs - 1.0f) < 1e-3f) {\n"
        "            for (uint j = 0u; j < S; j++) X[i * S + j] = X[i * S + j] / rs;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void phylo_trans_eval(device const QDecompG *qd [[buffer(0)]],\n"
        "                             device const float *branch_lens [[buffer(1)]],\n"
        "                             device const float *rate_cats [[buffer(2)]],\n"
        "                             device float *p_out [[buffer(3)]],\n"
        "                             device float *dp_out [[buffer(4)]],\n"
        "                             device float *d2p_out [[buffer(5)]],\n"
        "                             device PhyloStat *st [[buffer(6)]],\n"
        "                             constant TransP &p [[buffer(7)]],\n"
        "                             uint tg_id [[threadgroup_position_in_grid]],\n"
        "                             uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint span = p.b_end - p.b_start;\n"
        "    const uint total_bc = span * p.n_rates;\n"
        "    if (tg_id >= total_bc) return;\n"
        "    const uint b = p.b_start + (tg_id / p.n_rates);\n"
        "    const uint c = tg_id % p.n_rates;\n"
        "    const uint S = p.S;\n"
        "    const uint SS = S * S;\n"
        "    const float tb = branch_lens[b];\n"
        "    const float rc = (p.has_rc != 0u) ? rate_cats[c] : 1.0f;\n"
        "    const float rt = rc * tb;\n"
        "    const ulong base = ((ulong)b * (ulong)p.n_rates + (ulong)c) * (ulong)SS;\n"
        "\n"
        "    if (qd->reversible != 0u) {\n"
        "        threadgroup float e0[20], e1[20], e2[20];\n"
        "        if (tid < S) {\n"
        "            float l = qd->lam[tid];\n"
        "            float arg = l * rt;\n"
        "            float ek = (arg < -88.0f) ? 0.0f : exp(arg);\n"
        "            e0[tid] = ek;\n"
        "            e1[tid] = (rc * l) * ek;\n"
        "            e2[tid] = (rc * rc * l * l) * ek;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < SS; idx += 64u) {\n"
        "            uint i = idx / S, j = idx % S;\n"
        "            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;\n"
        "            for (uint k = 0u; k < S; k++) {\n"
        "                float vw = qd->V[i * S + k] * qd->W[k * S + j];\n"
        "                s0 = fma(vw, e0[k], s0);\n"
        "                if (p.has_dp != 0u) s1 = fma(vw, e1[k], s1);\n"
        "                if (p.has_d2p != 0u) s2 = fma(vw, e2[k], s2);\n"
        "            }\n"
        "            if (s0 < 0.0f && s0 > -1e-5f) s0 = 0.0f;\n"
        "            if (!isfinite(s0)) set_st(st, ST_NONFINITE);\n"
        "            p_out[base + idx] = s0;\n"
        "            if (p.has_dp != 0u) {\n"
        "                if (!isfinite(s1)) set_st(st, ST_NONFINITE);\n"
        "                dp_out[base + idx] = s1;\n"
        "            }\n"
        "            if (p.has_d2p != 0u) {\n"
        "                if (!isfinite(s2)) set_st(st, ST_NONFINITE);\n"
        "                d2p_out[base + idx] = s2;\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    // Non-reversible scaling-and-squaring Pade [6/6] in TG SRAM\n"
        "    threadgroup float B[400], B2[400], B4[400], B6[400];\n"
        "    threadgroup float U[400], V[400], D[400], N[400], X[400];\n"
        "    if (tid == 0u) {\n"
        "        gpu_pade66_expm(S, qd->Q, rt, B, B2, B4, B6, U, V, D, N, X);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = tid; idx < SS; idx += 64u) {\n"
        "        uint i = idx / S, j = idx % S;\n"
        "        float pv = X[idx];\n"
        "        if (!isfinite(pv)) set_st(st, ST_NONFINITE);\n"
        "        p_out[base + idx] = pv;\n"
        "        if (p.has_dp != 0u) {\n"
        "            float s1 = 0.0f;\n"
        "            for (uint k = 0u; k < S; k++) s1 = fma(qd->Q[i * S + k], X[k * S + j], s1);\n"
        "            s1 *= rc;\n"
        "            if (!isfinite(s1)) set_st(st, ST_NONFINITE);\n"
        "            dp_out[base + idx] = s1;\n"
        "        }\n"
        "        if (p.has_d2p != 0u) {\n"
        "            float s2 = 0.0f;\n"
        "            for (uint k = 0u; k < S; k++) s2 = fma(qd->Q2[i * S + k], X[k * S + j], s2);\n"
        "            s2 *= (rc * rc);\n"
        "            if (!isfinite(s2)) set_st(st, ST_NONFINITE);\n"
        "            d2p_out[base + idx] = s2;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void phylo_trans_red_p1(device const float *p_out [[buffer(0)]],\n"
        "                               device float4 *blk [[buffer(1)]],\n"
        "                               device PhyloStat *st [[buffer(2)]],\n"
        "                               constant TransP &p [[buffer(3)]],\n"
        "                               uint tg_id [[threadgroup_position_in_grid]],\n"
        "                               uint tid [[thread_position_in_threadgroup]]) {\n"
        "    const ulong base = (ulong)p.b_start * (ulong)p.n_rates * (ulong)(p.S * p.S);\n"
        "    const ulong cnt = (ulong)(p.b_end - p.b_start) * (ulong)p.n_rates * (ulong)(p.S * p.S);\n"
        "    const ulong stride = (ulong)p.n_blocks * 256ull;\n"
        "    PhyloSsq acc = {0.0f, 0.0f};\n"
        "    float pk = 0.0f;\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) == 0u) {\n"
        "        for (ulong i = (ulong)tg_id * 256ull + tid; i < cnt; i += stride) {\n"
        "            float v = p_out[base + i];\n"
        "            if (isfinite(v)) { acc = ssq_add(acc, v); pk = max(pk, fabs(v)); }\n"
        "        }\n"
        "    }\n"
        "    threadgroup PhyloSsq sh_s[256];\n"
        "    threadgroup float sh_p[256];\n"
        "    sh_s[tid] = acc; sh_p[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "            sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) blk[tg_id] = float4(sh_s[0].sc, sh_s[0].ss, sh_p[0], 0.0f);\n"
        "}\n"
        "\n"
        "kernel void phylo_trans_red_p2(device const float4 *blk [[buffer(0)]],\n"
        "                               device PhyloStat *st [[buffer(1)]],\n"
        "                               device uint *sum_out [[buffer(2)]],\n"
        "                               constant TransP &p [[buffer(3)]],\n"
        "                               constant uint &has_sum [[buffer(4)]],\n"
        "                               uint tid [[thread_position_in_threadgroup]]) {\n"
        "    PhyloSsq acc = {0.0f, 0.0f};\n"
        "    float pk = 0.0f;\n"
        "    for (uint i = tid; i < p.n_blocks; i += 256u) {\n"
        "        float4 b = blk[i];\n"
        "        acc = ssq_merge(acc, PhyloSsq{b.x, b.y});\n"
        "        pk = max(pk, b.z);\n"
        "    }\n"
        "    threadgroup PhyloSsq sh_s[256];\n"
        "    threadgroup float sh_p[256];\n"
        "    sh_s[tid] = acc; sh_p[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "            sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "        st->ssq = sh_s[0];\n"
        "        st->peak = sh_p[0];\n"
        "        ulong cnt = (ulong)(p.b_end - p.b_start) * (ulong)p.n_rates * (ulong)(p.S * p.S);\n"
        "        float rms = (cnt > 0ull && sh_s[0].sc > 0.0f)\n"
        "            ? (sh_s[0].sc * sqrt(sh_s[0].ss / float(cnt))) : 0.0f;\n"
        "        if (has_sum != 0u) {\n"
        "            write_summary_words(sum_out, sf, rms, sh_p[0], 0.0f,\n"
        "                                p.b_end - p.b_start, 0u);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Op 2: BEAGLE-Class Felsenstein Pruning ----\n"
        "kernel void phylo_fels_sched(device const PostOp *ops [[buffer(0)]],\n"
        "                             device const float *trans_probs [[buffer(1)]],\n"
        "                             device const float *pi [[buffer(2)]],\n"
        "                             device const float *rate_weights [[buffer(3)]],\n"
        "                             device const float *site_weights [[buffer(4)]],\n"
        "                             device SchedOpG *sched_out [[buffer(5)]],\n"
        "                             device uint *tmp_buf [[buffer(6)]],\n"
        "                             device PhyloStat *st [[buffer(7)]],\n"
        "                             constant FelsP &p [[buffer(8)]],\n"
        "                             uint tid [[thread_position_in_threadgroup]]) {\n"
        "    const uint S = p.n_states;\n"
        "    const uint total_p = p.n_branches * p.n_rates * S * S;\n"
        "    uint lf = 0u;\n"
        "    for (uint i = tid; i < total_p; i += 256u) {\n"
        "        float v = trans_probs[i];\n"
        "        if (!isfinite(v)) lf |= ST_NONFINITE;\n"
        "        else if (v < -1e-6f) lf |= ST_RANGE;\n"
        "    }\n"
        "    if (p.has_sw != 0u) {\n"
        "        for (uint s = p.s_start + tid; s < p.s_end; s += 256u) {\n"
        "            float v = site_weights[s];\n"
        "            if (!isfinite(v)) lf |= ST_NONFINITE;\n"
        "            else if (v < 0.0f) lf |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    if (lf != 0u) set_st(st, lf);\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    if (tid != 0u) return;\n"
        "    uint sf = 0u;\n"
        "    float pi_sum = 0.0f;\n"
        "    for (uint i = 0u; i < S; i++) {\n"
        "        float v = pi[i];\n"
        "        if (!isfinite(v)) sf |= ST_NONFINITE;\n"
        "        else if (v <= 0.0f) sf |= ST_RANGE;\n"
        "        else pi_sum += v;\n"
        "    }\n"
        "    if ((sf & ST_NONFINITE) == 0u && fabs(pi_sum - 1.0f) > 1e-3f) sf |= ST_RANGE;\n"
        "    if (p.has_rw != 0u) {\n"
        "        float rw_sum = 0.0f;\n"
        "        for (uint c = 0u; c < p.n_rates; c++) {\n"
        "            float v = rate_weights[c];\n"
        "            if (!isfinite(v)) sf |= ST_NONFINITE;\n"
        "            else if (v <= 0.0f) sf |= ST_RANGE;\n"
        "            else rw_sum += v;\n"
        "        }\n"
        "        if ((sf & ST_NONFINITE) == 0u && fabs(rw_sum - 1.0f) > 1e-3f) sf |= ST_RANGE;\n"
        "    }\n"
        "    if (sf != 0u) { set_st(st, sf); return; }\n"
        "    const uint n_taxa = p.n_taxa;\n"
        "    const uint n_int = n_taxa - 1u;\n"
        "    const uint n_nodes = 2u * n_taxa - 1u;\n"
        "    device uint *op_idx = tmp_buf;\n"
        "    device uint *used = tmp_buf + n_nodes;\n"
        "    device uint *su = tmp_buf + 2u * n_nodes;\n"
        "    device uint *slot_of = tmp_buf + 3u * n_nodes;\n"
        "    device uint *stk_node = tmp_buf + 4u * n_nodes;\n"
        "    device uint *stk_base = tmp_buf + 5u * n_nodes;\n"
        "    device uint *stk_st = tmp_buf + 6u * n_nodes;\n"
        "    for (uint i = 0u; i < n_nodes; i++) {\n"
        "        op_idx[i] = 0xFFFFFFFFu; used[i] = 0u; su[i] = 0u; slot_of[i] = 0u;\n"
        "    }\n"
        "    for (uint k = 0u; k < n_int; k++) {\n"
        "        PostOp op = ops[k];\n"
        "        if (op.reserved != 0u || op.parent < n_taxa || op.parent >= n_nodes ||\n"
        "            op.left >= n_nodes || op.right >= n_nodes || op.left == op.right ||\n"
        "            op.left_edge >= p.n_branches || op.right_edge >= p.n_branches ||\n"
        "            op_idx[op.parent] != 0xFFFFFFFFu || used[op.left] != 0u || used[op.right] != 0u) {\n"
        "            set_st(st, ST_RANGE); return;\n"
        "        }\n"
        "        if ((op.left >= n_taxa && op_idx[op.left] == 0xFFFFFFFFu) ||\n"
        "            (op.right >= n_taxa && op_idx[op.right] == 0xFFFFFFFFu)) {\n"
        "            set_st(st, ST_RANGE); return;\n"
        "        }\n"
        "        used[op.left] = 1u; used[op.right] = 1u; op_idx[op.parent] = k;\n"
        "        uint dL = op.left < n_taxa ? 0u : su[op.left];\n"
        "        uint dR = op.right < n_taxa ? 0u : su[op.right];\n"
        "        if (dL == 0u && dR == 0u) su[op.parent] = 1u;\n"
        "        else if (dL == 0u) su[op.parent] = dR;\n"
        "        else if (dR == 0u) su[op.parent] = dL;\n"
        "        else if (dL == dR) su[op.parent] = dL + 1u;\n"
        "        else su[op.parent] = max(dL, dR);\n"
        "    }\n"
        "    uint root = ops[n_int - 1u].parent;\n"
        "    if (su[root] > MAX_STACK) { set_st(st, ST_RANGE); return; }\n"
        "    uint sp = 0u, emit = 0u;\n"
        "    stk_node[0] = root; stk_base[0] = 0u; stk_st[0] = 0u; sp = 1u;\n"
        "    while (sp > 0u) {\n"
        "        uint top = sp - 1u;\n"
        "        uint node = stk_node[top];\n"
        "        uint bslot = stk_base[top];\n"
        "        PostOp op = ops[op_idx[node]];\n"
        "        uint L = op.left, R = op.right;\n"
        "        uint dL = L < n_taxa ? 0u : su[L];\n"
        "        uint dR = R < n_taxa ? 0u : su[R];\n"
        "        if (stk_st[top] == 0u) {\n"
        "            stk_st[top] = 1u;\n"
        "            if (dL > 0u && dR > 0u) {\n"
        "                if (dL >= dR) {\n"
        "                    stk_node[sp] = R; stk_base[sp] = bslot + 1u; stk_st[sp] = 0u; sp++;\n"
        "                    stk_node[sp] = L; stk_base[sp] = bslot;      stk_st[sp] = 0u; sp++;\n"
        "                } else {\n"
        "                    stk_node[sp] = L; stk_base[sp] = bslot + 1u; stk_st[sp] = 0u; sp++;\n"
        "                    stk_node[sp] = R; stk_base[sp] = bslot;      stk_st[sp] = 0u; sp++;\n"
        "                }\n"
        "            } else if (dL > 0u) {\n"
        "                stk_node[sp] = L; stk_base[sp] = bslot; stk_st[sp] = 0u; sp++;\n"
        "            } else if (dR > 0u) {\n"
        "                stk_node[sp] = R; stk_base[sp] = bslot; stk_st[sp] = 0u; sp++;\n"
        "            }\n"
        "        } else {\n"
        "            slot_of[node] = bslot;\n"
        "            SchedOpG so;\n"
        "            so.left_is_tip = L < n_taxa ? 1u : 0u;\n"
        "            so.right_is_tip = R < n_taxa ? 1u : 0u;\n"
        "            so.left_id = L < n_taxa ? L : slot_of[L];\n"
        "            so.right_id = R < n_taxa ? R : slot_of[R];\n"
        "            so.left_edge = op.left_edge;\n"
        "            so.right_edge = op.right_edge;\n"
        "            so.dst_slot = bslot;\n"
        "            so.flags = (node == root) ? 1u : 0u;\n"
        "            sched_out[emit++] = so;\n"
        "            sp--;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void phylo_fels_prep_dna(device const float *trans_probs [[buffer(0)]],\n"
        "                                device float4 *tip_lut [[buffer(1)]],\n"
        "                                device float4 *p_col [[buffer(2)]],\n"
        "                                device PhyloStat *st [[buffer(3)]],\n"
        "                                constant FelsP &p [[buffer(4)]],\n"
        "                                uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint ec_total = p.n_branches * p.n_rates;\n"
        "    if (gid >= ec_total) return;\n"
        "    device const float *P = trans_probs + (ulong)gid * 16ull;\n"
        "    float4 c0 = float4(max(P[0], 0.0f), max(P[4], 0.0f), max(P[8], 0.0f), max(P[12], 0.0f));\n"
        "    float4 c1 = float4(max(P[1], 0.0f), max(P[5], 0.0f), max(P[9], 0.0f), max(P[13], 0.0f));\n"
        "    float4 c2 = float4(max(P[2], 0.0f), max(P[6], 0.0f), max(P[10], 0.0f), max(P[14], 0.0f));\n"
        "    float4 c3 = float4(max(P[3], 0.0f), max(P[7], 0.0f), max(P[11], 0.0f), max(P[15], 0.0f));\n"
        "    p_col[(ulong)gid * 4ull + 0u] = c0;\n"
        "    p_col[(ulong)gid * 4ull + 1u] = c1;\n"
        "    p_col[(ulong)gid * 4ull + 2u] = c2;\n"
        "    p_col[(ulong)gid * 4ull + 3u] = c3;\n"
        "    device float4 *lut = tip_lut + (ulong)gid * 16ull;\n"
        "    lut[0] = float4(0.0f);\n"
        "    for (uint m = 1u; m < 16u; m++) {\n"
        "        float4 acc = float4(0.0f);\n"
        "        if ((m & 1u) != 0u) acc += c0;\n"
        "        if ((m & 2u) != 0u) acc += c1;\n"
        "        if ((m & 4u) != 0u) acc += c2;\n"
        "        if ((m & 8u) != 0u) acc += c3;\n"
        "        lut[m] = acc;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void phylo_fels_prep_aa(device const float *trans_probs [[buffer(0)]],\n"
        "                               device float *p_pad [[buffer(1)]],\n"
        "                               device float *aa_rowsum [[buffer(2)]],\n"
        "                               device PhyloStat *st [[buffer(3)]],\n"
        "                               constant FelsP &p [[buffer(4)]],\n"
        "                               uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint ec_total = p.n_branches * p.n_rates;\n"
        "    if (gid >= ec_total) return;\n"
        "    device const float *P = trans_probs + (ulong)gid * 400ull;\n"
        "    // Store transposed P^T in 24x24 padded layout for simdgroup_float8x8 MMA\n"
        "    device float *Pt = p_pad + (ulong)gid * 576ull;\n"
        "    device float *rs = aa_rowsum + (ulong)gid * 20ull;\n"
        "    for (uint k = 0u; k < 576u; k++) Pt[k] = 0.0f;\n"
        "    for (uint i = 0u; i < 20u; i++) {\n"
        "        float s = 0.0f;\n"
        "        for (uint j = 0u; j < 20u; j++) {\n"
        "            float v = max(P[i * 20u + j], 0.0f);\n"
        "            Pt[j * 24u + i] = v;\n"
        "            s += v;\n"
        "        }\n"
        "        rs[i] = s;\n"
        "    }\n"
        "}\n"
        "\n"
        "// 1 thread = 1 site across all C rate categories; lockstep tree traversal\n"
        "kernel void phylo_fels_dna(device const SchedOpG *sched [[buffer(0)]],\n"
        "                           device const uchar *tip_states [[buffer(1)]],\n"
        "                           device const float4 *tip_lut [[buffer(2)]],\n"
        "                           device const float4 *p_col [[buffer(3)]],\n"
        "                           device const float *pi [[buffer(4)]],\n"
        "                           device const float *rate_weights [[buffer(5)]],\n"
        "                           device float *site_logl_out [[buffer(6)]],\n"
        "                           device PhyloStat *st [[buffer(7)]],\n"
        "                           constant FelsP &p [[buffer(8)]],\n"
        "                           uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint s = p.s_start + gid;\n"
        "    if (s >= p.s_end) return;\n"
        "    const uint n_int = p.n_taxa - 1u;\n"
        "    const uint n_sites = p.n_sites;\n"
        "    const uint C = p.n_rates;\n"
        "    const float4 v_pi = float4(pi[0], pi[1], pi[2], pi[3]);\n"
        "\n"
        "    float4 stk_v[MAX_STACK];\n"
        "    int stk_e[MAX_STACK];\n"
        "    float cat_s[16];\n"
        "    int cat_e[16];\n"
        "    int max_e = -2147483647;\n"
        "    uint any_pos = 0u;\n"
        "    uint lf = 0u;\n"
        "\n"
        "    for (uint c = 0u; c < C; c++) {\n"
        "        for (uint k = 0u; k < n_int; k++) {\n"
        "            SchedOpG op = sched[k];\n"
        "            float4 vL, vR;\n"
        "            int eL = 0, eR = 0;\n"
        "            if (op.left_is_tip != 0u) {\n"
        "                uchar tv = tip_states[(ulong)op.left_id * (ulong)n_sites + (ulong)s];\n"
        "                if (tv == 0u || tv > 15u) { lf |= ST_RANGE; tv = 15u; }\n"
        "                vL = tip_lut[((ulong)op.left_edge * (ulong)C + (ulong)c) * 16ull + (ulong)tv];\n"
        "            } else {\n"
        "                float4 ch = stk_v[op.left_id];\n"
        "                eL = stk_e[op.left_id];\n"
        "                device const float4 *pc = p_col + ((ulong)op.left_edge * (ulong)C + (ulong)c) * 4ull;\n"
        "                vL = fma(pc[0], ch.x, fma(pc[1], ch.y, fma(pc[2], ch.z, pc[3] * ch.w)));\n"
        "            }\n"
        "            if (op.right_is_tip != 0u) {\n"
        "                uchar tv = tip_states[(ulong)op.right_id * (ulong)n_sites + (ulong)s];\n"
        "                if (tv == 0u || tv > 15u) { lf |= ST_RANGE; tv = 15u; }\n"
        "                vR = tip_lut[((ulong)op.right_edge * (ulong)C + (ulong)c) * 16ull + (ulong)tv];\n"
        "            } else {\n"
        "                float4 ch = stk_v[op.right_id];\n"
        "                eR = stk_e[op.right_id];\n"
        "                device const float4 *pc = p_col + ((ulong)op.right_edge * (ulong)C + (ulong)c) * 4ull;\n"
        "                vR = fma(pc[0], ch.x, fma(pc[1], ch.y, fma(pc[2], ch.z, pc[3] * ch.w)));\n"
        "            }\n"
        "            float4 vp = vL * vR;\n"
        "            int esum = (eL <= -268435456 || eR <= -268435456) ? -536870912 : (eL + eR);\n"
        "            float m = max(max(vp.x, vp.y), max(vp.z, vp.w));\n"
        "            if (!isfinite(m)) {\n"
        "                lf |= ST_NONFINITE;\n"
        "                stk_v[op.dst_slot] = float4(0.0f);\n"
        "                stk_e[op.dst_slot] = -536870912;\n"
        "            } else if (m <= 0.0f || esum <= -268435456) {\n"
        "                stk_v[op.dst_slot] = float4(0.0f);\n"
        "                stk_e[op.dst_slot] = -536870912;\n"
        "            } else {\n"
        "                int de = 0;\n"
        "                float sc = pow2_rescale(m, de);\n"
        "                stk_v[op.dst_slot] = vp * sc;\n"
        "                stk_e[op.dst_slot] = esum + de;\n"
        "            }\n"
        "        }\n"
        "        float dotv = dot(stk_v[0], v_pi);\n"
        "        int re = stk_e[0];\n"
        "        float wc = (p.has_rw != 0u) ? rate_weights[c] : (1.0f / float(C));\n"
        "        if (re > -268435456 && dotv > 0.0f && isfinite(dotv)) {\n"
        "            cat_s[c] = wc * dotv;\n"
        "            cat_e[c] = re;\n"
        "            if (re > max_e) max_e = re;\n"
        "            any_pos = 1u;\n"
        "        } else {\n"
        "            cat_s[c] = 0.0f;\n"
        "            cat_e[c] = -536870912;\n"
        "        }\n"
        "    }\n"
        "    if (lf != 0u) set_st(st, lf);\n"
        "    float ll = -INFINITY;\n"
        "    if (any_pos != 0u) {\n"
        "        float mix = 0.0f;\n"
        "        for (uint c = 0u; c < C; c++) {\n"
        "            if (cat_s[c] > 0.0f) {\n"
        "                int diff = cat_e[c] - max_e;\n"
        "                if (diff > -120) mix += ldexp(cat_s[c], diff);\n"
        "            }\n"
        "        }\n"
        "        float em = float(max_e);\n"
        "        ll = fma(em, LN2_HI, fma(em, LN2_LO, log(mix)));\n"
        "    }\n"
        "    site_logl_out[s] = ll;\n"
        "}\n"
        "\n"
        "// 20-state AA Felsenstein via simdgroup_float8x8 MMA: 16 sites x 24 padded states\n"
        "// per threadgroup (TG=128 = 4 simdgroups, threadExecutionWidth == 32u guarded).\n"
        "kernel void phylo_fels_aa_mma(device const SchedOpG *sched [[buffer(0)]],\n"
        "                              device const uchar *tip_states [[buffer(1)]],\n"
        "                              device const float *trans_probs [[buffer(2)]],\n"
        "                              device const float *p_pad [[buffer(3)]],\n"
        "                              device const float *aa_rowsum [[buffer(4)]],\n"
        "                              device const float *pi [[buffer(5)]],\n"
        "                              device float *cat_dot [[buffer(6)]],\n"
        "                              device int *cat_exp [[buffer(7)]],\n"
        "                              device PhyloStat *st [[buffer(8)]],\n"
        "                              constant FelsP &p [[buffer(9)]],\n"
        "                              uint2 tg_pos [[threadgroup_position_in_grid]],\n"
        "                              uint tid [[thread_index_in_threadgroup]],\n"
        "                              uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint s_base = p.s_start + tg_pos.x * 16u;\n"
        "    const uint c = tg_pos.y;\n"
        "    if (s_base >= p.s_end || c >= p.n_rates) return;\n"
        "    const uint n_int = p.n_taxa - 1u;\n"
        "    const uint n_sites = p.n_sites;\n"
        "    const uint C = p.n_rates;\n"
        "    const uint valid_m = min(16u, p.s_end - s_base);\n"
        "\n"
        "    // 13 stack slots * 16 * 24 floats = 19,968 B; resL + resR = 3,072 B;\n"
        "    // sm_P0 + sm_P1 = 4,608 B; stk_e = 896 B => total 28,544 B <= 32 KiB!\n"
        "    threadgroup float stk_v[13u * 384u];\n"
        "    threadgroup int stk_e[13u * 16u];\n"
        "    threadgroup float res_L[384u];\n"
        "    threadgroup float res_R[384u];\n"
        "    threadgroup float sm_PL[576u];\n"
        "    threadgroup float sm_PR[576u];\n"
        "\n"
        "    for (uint k = 0u; k < n_int; k++) {\n"
        "        SchedOpG op = sched[k];\n"
        "        const ulong ecL = (ulong)op.left_edge * (ulong)C + (ulong)c;\n"
        "        const ulong ecR = (ulong)op.right_edge * (ulong)C + (ulong)c;\n"
        "\n"
        "        if (op.left_is_tip != 0u) {\n"
        "            device const float *PL = trans_probs + ecL * 400ull;\n"
        "            device const float *rsL = aa_rowsum + ecL * 20ull;\n"
        "            for (uint idx = tid; idx < 384u; idx += 128u) {\n"
        "                uint m = idx / 24u, state = idx % 24u;\n"
        "                float v = 0.0f;\n"
        "                if (m < valid_m && state < 20u) {\n"
        "                    uchar tv = tip_states[(ulong)op.left_id * (ulong)n_sites + (ulong)(s_base + m)];\n"
        "                    v = (tv < 20u) ? max(PL[state * 20u + tv], 0.0f) : rsL[state];\n"
        "                }\n"
        "                res_L[idx] = v;\n"
        "            }\n"
        "        } else {\n"
        "            device const float *PtL = p_pad + ecL * 576ull;\n"
        "            for (uint idx = tid; idx < 576u; idx += 128u) sm_PL[idx] = PtL[idx];\n"
        "        }\n"
        "        if (op.right_is_tip != 0u) {\n"
        "            device const float *PR = trans_probs + ecR * 400ull;\n"
        "            device const float *rsR = aa_rowsum + ecR * 20ull;\n"
        "            for (uint idx = tid; idx < 384u; idx += 128u) {\n"
        "                uint m = idx / 24u, state = idx % 24u;\n"
        "                float v = 0.0f;\n"
        "                if (m < valid_m && state < 20u) {\n"
        "                    uchar tv = tip_states[(ulong)op.right_id * (ulong)n_sites + (ulong)(s_base + m)];\n"
        "                    v = (tv < 20u) ? max(PR[state * 20u + tv], 0.0f) : rsR[state];\n"
        "                }\n"
        "                res_R[idx] = v;\n"
        "            }\n"
        "        } else {\n"
        "            device const float *PtR = p_pad + ecR * 576ull;\n"
        "            for (uint idx = tid; idx < 576u; idx += 128u) sm_PR[idx] = PtR[idx];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Execute 6 MMA 8x8 tiles per internal child across 4 simdgroups\n"
        "        if (op.left_is_tip == 0u && op.right_is_tip == 0u) {\n"
        "            // 12 tiles total -> exactly 3 tiles per simdgroup!\n"
        "            for (uint t = sg_id; t < 12u; t += 4u) {\n"
        "                uint side = t / 6u;\n"
        "                uint loc = t % 6u;\n"
        "                uint tm = (loc / 3u) * 8u;\n"
        "                uint tn = (loc % 3u) * 8u;\n"
        "                threadgroup const float *srcA = stk_v + (side == 0u ? op.left_id : op.right_id) * 384u;\n"
        "                threadgroup const float *srcB = (side == 0u) ? sm_PL : sm_PR;\n"
        "                threadgroup float *dstC = (side == 0u) ? res_L : res_R;\n"
        "                simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);\n"
        "                for (uint kk = 0u; kk < 24u; kk += 8u) {\n"
        "                    simdgroup_float8x8 mA, mB;\n"
        "                    simdgroup_load(mA, srcA + tm * 24u + kk, 24u);\n"
        "                    simdgroup_load(mB, srcB + kk * 24u + tn, 24u);\n"
        "                    simdgroup_multiply_accumulate(acc, mA, mB, acc);\n"
        "                }\n"
        "                simdgroup_store(acc, dstC + tm * 24u + tn, 24u);\n"
        "            }\n"
        "        } else if (op.left_is_tip == 0u) {\n"
        "            threadgroup const float *srcA = stk_v + op.left_id * 384u;\n"
        "            for (uint loc = sg_id; loc < 6u; loc += 4u) {\n"
        "                uint tm = (loc / 3u) * 8u, tn = (loc % 3u) * 8u;\n"
        "                simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);\n"
        "                for (uint kk = 0u; kk < 24u; kk += 8u) {\n"
        "                    simdgroup_float8x8 mA, mB;\n"
        "                    simdgroup_load(mA, srcA + tm * 24u + kk, 24u);\n"
        "                    simdgroup_load(mB, sm_PL + kk * 24u + tn, 24u);\n"
        "                    simdgroup_multiply_accumulate(acc, mA, mB, acc);\n"
        "                }\n"
        "                simdgroup_store(acc, res_L + tm * 24u + tn, 24u);\n"
        "            }\n"
        "        } else if (op.right_is_tip == 0u) {\n"
        "            threadgroup const float *srcA = stk_v + op.right_id * 384u;\n"
        "            for (uint loc = sg_id; loc < 6u; loc += 4u) {\n"
        "                uint tm = (loc / 3u) * 8u, tn = (loc % 3u) * 8u;\n"
        "                simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);\n"
        "                for (uint kk = 0u; kk < 24u; kk += 8u) {\n"
        "                    simdgroup_float8x8 mA, mB;\n"
        "                    simdgroup_load(mA, srcA + tm * 24u + kk, 24u);\n"
        "                    simdgroup_load(mB, sm_PR + kk * 24u + tn, 24u);\n"
        "                    simdgroup_multiply_accumulate(acc, mA, mB, acc);\n"
        "                }\n"
        "                simdgroup_store(acc, res_R + tm * 24u + tn, 24u);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Multiply L*R and rescale each of the 16 sites (16 threads -> 1 site each)\n"
        "        if (tid < 16u) {\n"
        "            uint m = tid;\n"
        "            int eL = (op.left_is_tip != 0u) ? 0 : stk_e[op.left_id * 16u + m];\n"
        "            int eR = (op.right_is_tip != 0u) ? 0 : stk_e[op.right_id * 16u + m];\n"
        "            int esum = (eL <= -268435456 || eR <= -268435456) ? -536870912 : (eL + eR);\n"
        "            threadgroup float *dst = stk_v + op.dst_slot * 384u + m * 24u;\n"
        "            float vmax = 0.0f;\n"
        "            for (uint j = 0u; j < 20u; j++) {\n"
        "                float v = res_L[m * 24u + j] * res_R[m * 24u + j];\n"
        "                dst[j] = v;\n"
        "                if (!isfinite(v)) { vmax = v; break; }\n"
        "                if (v > vmax) vmax = v;\n"
        "            }\n"
        "            for (uint j = 20u; j < 24u; j++) dst[j] = 0.0f;\n"
        "            if (!isfinite(vmax)) {\n"
        "                if (m < valid_m) set_st(st, ST_NONFINITE);\n"
        "                for (uint j = 0u; j < 20u; j++) dst[j] = 0.0f;\n"
        "                stk_e[op.dst_slot * 16u + m] = -536870912;\n"
        "            } else if (vmax <= 0.0f || esum <= -268435456) {\n"
        "                for (uint j = 0u; j < 20u; j++) dst[j] = 0.0f;\n"
        "                stk_e[op.dst_slot * 16u + m] = -536870912;\n"
        "            } else {\n"
        "                int de = 0;\n"
        "                float sc = pow2_rescale(vmax, de);\n"
        "                for (uint j = 0u; j < 20u; j++) dst[j] *= sc;\n"
        "                stk_e[op.dst_slot * 16u + m] = esum + de;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < valid_m) {\n"
        "        uint m = tid;\n"
        "        float dotv = 0.0f;\n"
        "        for (uint j = 0u; j < 20u; j++) dotv = fma(stk_v[m * 24u + j], pi[j], dotv);\n"
        "        ulong out_idx = (ulong)(s_base + m - p.s_start) * (ulong)C + (ulong)c;\n"
        "        cat_dot[out_idx] = dotv;\n"
        "        cat_exp[out_idx] = stk_e[m];\n"
        "    }\n"
        "}\n"
        "\n"
        "// High-throughput 32-site/TG 20-state AA Felsenstein MMA (exact for N <= 512,\n"
        "// where Sethi-Ullman stack depth <= 9: 9*32*24 + 32*24 + 9*32 = 31,872 B <= 32 KiB).\n"
        "kernel void phylo_fels_aa_mma32(device const SchedOpG *sched [[buffer(0)]],\n"
        "                                device const uchar *tip_states [[buffer(1)]],\n"
        "                                device const float *trans_probs [[buffer(2)]],\n"
        "                                device const float *p_pad [[buffer(3)]],\n"
        "                                device const float *aa_rowsum [[buffer(4)]],\n"
        "                                device const float *pi [[buffer(5)]],\n"
        "                                device float *cat_dot [[buffer(6)]],\n"
        "                                device int *cat_exp [[buffer(7)]],\n"
        "                                device PhyloStat *st [[buffer(8)]],\n"
        "                                constant FelsP &p [[buffer(9)]],\n"
        "                                uint2 tg_pos [[threadgroup_position_in_grid]],\n"
        "                                uint tid [[thread_index_in_threadgroup]],\n"
        "                                uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint s_base = p.s_start + tg_pos.x * 32u;\n"
        "    const uint c = tg_pos.y;\n"
        "    if (s_base >= p.s_end || c >= p.n_rates) return;\n"
        "    const uint n_int = p.n_taxa - 1u;\n"
        "    const uint n_sites = p.n_sites;\n"
        "    const uint C = p.n_rates;\n"
        "    const uint valid_m = min(32u, p.s_end - s_base);\n"
        "\n"
        "    threadgroup float stk_v[9u * 768u];\n"
        "    threadgroup float res_0[768u];\n"
        "    threadgroup int stk_e[9u * 32u];\n"
        "\n"
        "    for (uint k = 0u; k < n_int; k++) {\n"
        "        SchedOpG op = sched[k];\n"
        "        const bool swap_lr = (op.right_is_tip == 0u && op.right_id == op.dst_slot);\n"
        "        const uint c0_tip  = swap_lr ? op.right_is_tip : op.left_is_tip;\n"
        "        const uint c0_id   = swap_lr ? op.right_id     : op.left_id;\n"
        "        const uint c0_edge = swap_lr ? op.right_edge   : op.left_edge;\n"
        "        const uint c1_tip  = swap_lr ? op.left_is_tip  : op.right_is_tip;\n"
        "        const uint c1_id   = swap_lr ? op.left_id      : op.right_id;\n"
        "        const uint c1_edge = swap_lr ? op.left_edge    : op.right_edge;\n"
        "        const ulong ec0 = (ulong)c0_edge * (ulong)C + (ulong)c;\n"
        "        const ulong ec1 = (ulong)c1_edge * (ulong)C + (ulong)c;\n"
        "        threadgroup float *dst_slot_ptr = stk_v + op.dst_slot * 768u;\n"
        "\n"
        "        // Evaluate first child (may read dst_slot!) into res_0\n"
        "        if (c0_tip != 0u) {\n"
        "            device const float *P0 = trans_probs + ec0 * 400ull;\n"
        "            device const float *rs0 = aa_rowsum + ec0 * 20ull;\n"
        "            for (uint idx = tid; idx < 768u; idx += 128u) {\n"
        "                uint m = idx / 24u, state = idx % 24u;\n"
        "                float v = 0.0f;\n"
        "                if (m < valid_m && state < 20u) {\n"
        "                    uchar tv = tip_states[(ulong)c0_id * (ulong)n_sites + (ulong)(s_base + m)];\n"
        "                    v = (tv < 20u) ? max(P0[state * 20u + tv], 0.0f) : rs0[state];\n"
        "                }\n"
        "                res_0[idx] = v;\n"
        "            }\n"
        "        } else {\n"
        "            threadgroup const float *srcA = stk_v + c0_id * 768u;\n"
        "            device const float *srcB = p_pad + ec0 * 576ull;\n"
        "            // 12 tiles (4x3 8x8) -> 3 tiles per simdgroup, 100% occupancy!\n"
        "            for (uint loc = sg_id; loc < 12u; loc += 4u) {\n"
        "                uint tm = (loc / 3u) * 8u, tn = (loc % 3u) * 8u;\n"
        "                simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);\n"
        "                for (uint kk = 0u; kk < 24u; kk += 8u) {\n"
        "                    simdgroup_float8x8 mA, mB;\n"
        "                    simdgroup_load(mA, srcA + tm * 24u + kk, 24u);\n"
        "                    simdgroup_load(mB, srcB + kk * 24u + tn, 24u);\n"
        "                    simdgroup_multiply_accumulate(acc, mA, mB, acc);\n"
        "                }\n"
        "                simdgroup_store(acc, res_0 + tm * 24u + tn, 24u);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Evaluate second child (guaranteed != dst_slot) directly into dst_slot\n"
        "        if (c1_tip != 0u) {\n"
        "            device const float *P1 = trans_probs + ec1 * 400ull;\n"
        "            device const float *rs1 = aa_rowsum + ec1 * 20ull;\n"
        "            for (uint idx = tid; idx < 768u; idx += 128u) {\n"
        "                uint m = idx / 24u, state = idx % 24u;\n"
        "                float v = 0.0f;\n"
        "                if (m < valid_m && state < 20u) {\n"
        "                    uchar tv = tip_states[(ulong)c1_id * (ulong)n_sites + (ulong)(s_base + m)];\n"
        "                    v = (tv < 20u) ? max(P1[state * 20u + tv], 0.0f) : rs1[state];\n"
        "                }\n"
        "                dst_slot_ptr[idx] = v;\n"
        "            }\n"
        "        } else {\n"
        "            threadgroup const float *srcA = stk_v + c1_id * 768u;\n"
        "            device const float *srcB = p_pad + ec1 * 576ull;\n"
        "            for (uint loc = sg_id; loc < 12u; loc += 4u) {\n"
        "                uint tm = (loc / 3u) * 8u, tn = (loc % 3u) * 8u;\n"
        "                simdgroup_float8x8 acc = simdgroup_float8x8(0.0f);\n"
        "                for (uint kk = 0u; kk < 24u; kk += 8u) {\n"
        "                    simdgroup_float8x8 mA, mB;\n"
        "                    simdgroup_load(mA, srcA + tm * 24u + kk, 24u);\n"
        "                    simdgroup_load(mB, srcB + kk * 24u + tn, 24u);\n"
        "                    simdgroup_multiply_accumulate(acc, mA, mB, acc);\n"
        "                }\n"
        "                simdgroup_store(acc, dst_slot_ptr + tm * 24u + tn, 24u);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "        // Multiply dst_slot *= res_0 and rescale across all 32 sites in parallel\n"
        "        if (tid < 32u) {\n"
        "            uint m = tid;\n"
        "            int e0 = (c0_tip != 0u) ? 0 : stk_e[c0_id * 32u + m];\n"
        "            int e1 = (c1_tip != 0u) ? 0 : stk_e[c1_id * 32u + m];\n"
        "            int esum = (e0 <= -268435456 || e1 <= -268435456) ? -536870912 : (e0 + e1);\n"
        "            threadgroup float *dst = dst_slot_ptr + m * 24u;\n"
        "            threadgroup const float *r0 = res_0 + m * 24u;\n"
        "            float vmax = 0.0f;\n"
        "            for (uint j = 0u; j < 20u; j++) {\n"
        "                float v = r0[j] * dst[j];\n"
        "                dst[j] = v;\n"
        "                if (!isfinite(v)) { vmax = v; break; }\n"
        "                if (v > vmax) vmax = v;\n"
        "            }\n"
        "            for (uint j = 20u; j < 24u; j++) dst[j] = 0.0f;\n"
        "            if (!isfinite(vmax)) {\n"
        "                if (m < valid_m) set_st(st, ST_NONFINITE);\n"
        "                for (uint j = 0u; j < 20u; j++) dst[j] = 0.0f;\n"
        "                stk_e[op.dst_slot * 32u + m] = -536870912;\n"
        "            } else if (vmax <= 0.0f || esum <= -268435456) {\n"
        "                for (uint j = 0u; j < 20u; j++) dst[j] = 0.0f;\n"
        "                stk_e[op.dst_slot * 32u + m] = -536870912;\n"
        "            } else {\n"
        "                int de = 0;\n"
        "                float sc = pow2_rescale(vmax, de);\n"
        "                for (uint j = 0u; j < 20u; j++) dst[j] *= sc;\n"
        "                stk_e[op.dst_slot * 32u + m] = esum + de;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid < valid_m) {\n"
        "        uint m = tid;\n"
        "        float dotv = 0.0f;\n"
        "        for (uint j = 0u; j < 20u; j++) dotv = fma(stk_v[m * 24u + j], pi[j], dotv);\n"
        "        ulong out_idx = (ulong)(s_base + m - p.s_start) * (ulong)C + (ulong)c;\n"
        "        cat_dot[out_idx] = dotv;\n"
        "        cat_exp[out_idx] = stk_e[m];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void phylo_fels_aa_combine(device const float *cat_dot [[buffer(0)]],\n"
        "                                  device const int *cat_exp [[buffer(1)]],\n"
        "                                  device const float *rate_weights [[buffer(2)]],\n"
        "                                  device float *site_logl_out [[buffer(3)]],\n"
        "                                  device PhyloStat *st [[buffer(4)]],\n"
        "                                  constant FelsP &p [[buffer(5)]],\n"
        "                                  uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint span = p.s_end - p.s_start;\n"
        "    if (gid >= span) return;\n"
        "    const uint C = p.n_rates;\n"
        "    float cs[16];\n"
        "    int ce[16];\n"
        "    int max_e = -2147483647;\n"
        "    uint any_pos = 0u;\n"
        "    for (uint c = 0u; c < C; c++) {\n"
        "        ulong idx = (ulong)gid * (ulong)C + (ulong)c;\n"
        "        float d = cat_dot[idx];\n"
        "        int e = cat_exp[idx];\n"
        "        float wc = (p.has_rw != 0u) ? rate_weights[c] : (1.0f / float(C));\n"
        "        if (e > -268435456 && d > 0.0f && isfinite(d)) {\n"
        "            cs[c] = wc * d; ce[c] = e;\n"
        "            if (e > max_e) max_e = e;\n"
        "            any_pos = 1u;\n"
        "        } else {\n"
        "            cs[c] = 0.0f; ce[c] = -536870912;\n"
        "        }\n"
        "    }\n"
        "    float ll = -INFINITY;\n"
        "    if (any_pos != 0u) {\n"
        "        float mix = 0.0f;\n"
        "        for (uint c = 0u; c < C; c++) {\n"
        "            if (cs[c] > 0.0f) {\n"
        "                int diff = ce[c] - max_e;\n"
        "                if (diff > -120) mix += ldexp(cs[c], diff);\n"
        "            }\n"
        "        }\n"
        "        float em = float(max_e);\n"
        "        ll = fma(em, LN2_HI, fma(em, LN2_LO, log(mix)));\n"
        "    }\n"
        "    site_logl_out[p.s_start + gid] = ll;\n"
        "}\n"
        "\n"
        "kernel void phylo_fels_red_p1(device const float *site_logl [[buffer(0)]],\n"
        "                              device const float *site_weights [[buffer(1)]],\n"
        "                              device float4 *blk [[buffer(2)]],\n"
        "                              device PhyloStat *st [[buffer(3)]],\n"
        "                              constant FelsP &p [[buffer(4)]],\n"
        "                              uint tg_id [[threadgroup_position_in_grid]],\n"
        "                              uint tid [[thread_position_in_threadgroup]]) {\n"
        "    const uint span = p.s_end - p.s_start;\n"
        "    const uint stride = p.n_blocks * 256u;\n"
        "    float tot = 0.0f;\n"
        "    PhyloSsq acc = {0.0f, 0.0f};\n"
        "    float pk = 0.0f;\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) == 0u) {\n"
        "        for (uint i = tg_id * 256u + tid; i < span; i += stride) {\n"
        "            uint s = p.s_start + i;\n"
        "            float ll = site_logl[s];\n"
        "            float w = (p.has_sw != 0u) ? site_weights[s] : 1.0f;\n"
        "            if (isfinite(ll)) {\n"
        "                tot = fma(w, ll, tot);\n"
        "                acc = ssq_add(acc, ll);\n"
        "                pk = max(pk, fabs(ll));\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup float sh_t[256];\n"
        "    threadgroup PhyloSsq sh_s[256];\n"
        "    threadgroup float sh_p[256];\n"
        "    sh_t[tid] = tot; sh_s[tid] = acc; sh_p[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_t[tid] += sh_t[tid + s];\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "            sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) blk[tg_id] = float4(sh_t[0], sh_s[0].sc, sh_s[0].ss, sh_p[0]);\n"
        "}\n"
        "\n"
        "kernel void phylo_fels_red_p2(device const float4 *blk [[buffer(0)]],\n"
        "                              device PhyloStat *st [[buffer(1)]],\n"
        "                              device uint *sum_out [[buffer(2)]],\n"
        "                              constant FelsP &p [[buffer(3)]],\n"
        "                              constant uint &has_sum [[buffer(4)]],\n"
        "                              uint tid [[thread_position_in_threadgroup]]) {\n"
        "    float tot = 0.0f;\n"
        "    PhyloSsq acc = {0.0f, 0.0f};\n"
        "    float pk = 0.0f;\n"
        "    for (uint i = tid; i < p.n_blocks; i += 256u) {\n"
        "        float4 b = blk[i];\n"
        "        tot += b.x;\n"
        "        acc = ssq_merge(acc, PhyloSsq{b.y, b.z});\n"
        "        pk = max(pk, b.w);\n"
        "    }\n"
        "    threadgroup float sh_t[256];\n"
        "    threadgroup PhyloSsq sh_s[256];\n"
        "    threadgroup float sh_p[256];\n"
        "    sh_t[tid] = tot; sh_s[tid] = acc; sh_p[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_t[tid] += sh_t[tid + s];\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "            sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "        st->total = sh_t[0];\n"
        "        st->ssq = sh_s[0];\n"
        "        st->peak = sh_p[0];\n"
        "        uint span = p.s_end - p.s_start;\n"
        "        float rms = (span > 0u && sh_s[0].sc > 0.0f)\n"
        "            ? (sh_s[0].sc * sqrt(sh_s[0].ss / float(span))) : 0.0f;\n"
        "        if (has_sum != 0u) {\n"
        "            write_summary_words(sum_out, sf, sh_t[0], rms, sh_p[0], span, 0u);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shading Language Source (MTLMathModeSafe)
// Part 2: Op 3 (Parallel Branch Derivatives, NR & NNI) & Op 4 (Dist Matrix)
// ---------------------------------------------------------------------------

static NSString *phylo_metal_source_part2(void)
{
    static const char src[] =
        "// ---- Op 3: Parallel Branch Derivatives, NR & NNI Scoring ----\n"
        "struct NniTopoG {\n"
        "    uint n_taxa, n_int, n_nodes, n_inner, root, has_root_inner;\n"
        "    uint root_edge_l, root_edge_r;\n"
        "};\n"
        "\n"
        "kernel void phylo_nni_topo(device const PostOp *ops [[buffer(0)]],\n"
        "                           device const float *site_weights [[buffer(1)]],\n"
        "                           device const float *rate_weights [[buffer(2)]],\n"
        "                           device NniTopoG *topo [[buffer(3)]],\n"
        "                           device uint *topo_arr [[buffer(4)]],\n"
        "                           device NniEdge *nni_edges [[buffer(5)]],\n"
        "                           device NniEdge *nni_edges_out [[buffer(6)]],\n"
        "                           device PhyloStat *st [[buffer(7)]],\n"
        "                           constant NniP &p [[buffer(8)]],\n"
        "                           uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint lf = 0u;\n"
        "    if (p.has_sw != 0u) {\n"
        "        for (uint s = p.s_start + tid; s < p.s_end; s += 256u) {\n"
        "            float v = site_weights[s];\n"
        "            if (!isfinite(v)) lf |= ST_NONFINITE;\n"
        "            else if (v < 0.0f) lf |= ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    if (lf != 0u) set_st(st, lf);\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    if (tid != 0u) return;\n"
        "    if (p.has_rw != 0u) {\n"
        "        uint rf = 0u;\n"
        "        float rw_sum = 0.0f;\n"
        "        for (uint c = 0u; c < p.n_rates; c++) {\n"
        "            float v = rate_weights[c];\n"
        "            if (!isfinite(v)) rf |= ST_NONFINITE;\n"
        "            else if (v <= 0.0f) rf |= ST_RANGE;\n"
        "            else rw_sum += v;\n"
        "        }\n"
        "        if ((rf & ST_NONFINITE) == 0u && fabs(rw_sum - 1.0f) > 1e-3f) rf |= ST_RANGE;\n"
        "        if (rf != 0u) { set_st(st, rf); return; }\n"
        "    }\n"
        "    const uint n_taxa = p.n_taxa;\n"
        "    const uint n_int = n_taxa - 1u;\n"
        "    const uint n_nodes = 2u * n_taxa - 1u;\n"
        "    const uint n_inner = n_taxa - 3u;\n"
        "    device uint *parent = topo_arr + 0u * n_nodes;\n"
        "    device uint *sibling = topo_arr + 1u * n_nodes;\n"
        "    device uint *left_c = topo_arr + 2u * n_nodes;\n"
        "    device uint *right_c = topo_arr + 3u * n_nodes;\n"
        "    device uint *edge_up = topo_arr + 4u * n_nodes;\n"
        "    device uint *defined = topo_arr + 5u * n_nodes;\n"
        "    device uint *used = topo_arr + 6u * n_nodes;\n"
        "    device uint *pre_node = topo_arr + 7u * n_nodes;\n"
        "    device uint *pre_slots = topo_arr + 8u * n_nodes;\n"
        "    device uint *eused = topo_arr + 9u * n_nodes;\n"
        "    for (uint i = 0u; i < n_nodes; i++) {\n"
        "        parent[i] = 0xFFFFFFFFu; sibling[i] = 0xFFFFFFFFu;\n"
        "        left_c[i] = 0xFFFFFFFFu; right_c[i] = 0xFFFFFFFFu;\n"
        "        edge_up[i] = 0xFFFFFFFFu;\n"
        "        defined[i] = (i < n_taxa) ? 1u : 0u;\n"
        "        used[i] = 0u;\n"
        "    }\n"
        "    for (uint e = 0u; e < p.n_branches; e++) eused[e] = 0u;\n"
        "    for (uint k = 0u; k < n_int; k++) {\n"
        "        PostOp op = ops[k];\n"
        "        if (op.reserved != 0u || op.parent < n_taxa || op.parent >= n_nodes ||\n"
        "            op.left >= n_nodes || op.right >= n_nodes || op.left == op.right ||\n"
        "            op.left_edge >= p.n_branches || op.right_edge >= p.n_branches ||\n"
        "            op.left_edge == op.right_edge || defined[op.parent] != 0u ||\n"
        "            defined[op.left] == 0u || defined[op.right] == 0u ||\n"
        "            used[op.left] != 0u || used[op.right] != 0u ||\n"
        "            eused[op.left_edge] != 0u || eused[op.right_edge] != 0u) {\n"
        "            set_st(st, ST_RANGE); return;\n"
        "        }\n"
        "        defined[op.parent] = 1u; used[op.left] = 1u; used[op.right] = 1u;\n"
        "        eused[op.left_edge] = 1u; eused[op.right_edge] = 1u;\n"
        "        parent[op.left] = op.parent; parent[op.right] = op.parent;\n"
        "        sibling[op.left] = op.right; sibling[op.right] = op.left;\n"
        "        left_c[op.parent] = op.left; right_c[op.parent] = op.right;\n"
        "        edge_up[op.left] = op.left_edge; edge_up[op.right] = op.right_edge;\n"
        "    }\n"
        "    uint root = ops[n_int - 1u].parent;\n"
        "    uint rL = left_c[root], rR = right_c[root];\n"
        "    uint has_ri = (rL >= n_taxa && rR >= n_taxa) ? 1u : 0u;\n"
        "    topo->n_taxa = n_taxa; topo->n_int = n_int; topo->n_nodes = n_nodes;\n"
        "    topo->n_inner = n_inner; topo->root = root; topo->has_root_inner = has_ri;\n"
        "    topo->root_edge_l = edge_up[rL]; topo->root_edge_r = edge_up[rR];\n"
        "    uint idx = 0u;\n"
        "    for (uint k = 0u; k + 1u < n_int; k++) {\n"
        "        uint u = ops[k].parent;\n"
        "        uint par = parent[u];\n"
        "        if (par == root) continue;\n"
        "        NniEdge ne = {u, par, left_c[u], right_c[u], sibling[u], parent[par],\n"
        "                      edge_up[u], 0xFFFFFFFFu};\n"
        "        nni_edges[idx] = ne;\n"
        "        if (p.has_edges_out != 0u) nni_edges_out[idx] = ne;\n"
        "        idx++;\n"
        "    }\n"
        "    if (has_ri != 0u) {\n"
        "        NniEdge ne = {rL, rR, left_c[rL], right_c[rL], left_c[rR], right_c[rR],\n"
        "                      edge_up[rL], edge_up[rR]};\n"
        "        nni_edges[idx] = ne;\n"
        "        if (p.has_edges_out != 0u) nni_edges_out[idx] = ne;\n"
        "        idx++;\n"
        "    }\n"
        "    if (idx != n_inner) { set_st(st, ST_RANGE); return; }\n"
        "    // Reuse defined[] as nni_idx_of[n_nodes] and used[] as subsize[n_nodes]\n"
        "    for (uint i = 0u; i < n_nodes; i++) {\n"
        "        defined[i] = 0xFFFFFFFFu;\n"
        "        used[i] = (i < n_taxa) ? 1u : 0u;\n"
        "    }\n"
        "    for (uint k = 0u; k < n_int; k++) {\n"
        "        PostOp op = ops[k];\n"
        "        used[op.parent] = used[op.left] + used[op.right];\n"
        "    }\n"
        "    for (uint i = 0u; i < n_inner; i++) {\n"
        "        if (nni_edges[i].edge_id2 == 0xFFFFFFFFu) defined[nni_edges[i].node_u] = i;\n"
        "    }\n"
        "    // Emit exact heavy-light preorder DFS schedule (max stack depth <= 12 for N <= 4096)\n"
        "    uint stk_n[16], stk_s[16];\n"
        "    uint sp = 0u, pe = 0u;\n"
        "    uint rsl = 255u, rsr = 255u;\n"
        "    if (rL >= n_taxa && rR >= n_taxa) {\n"
        "        if (used[rL] >= used[rR]) {\n"
        "            rsl = 0u; rsr = 1u;\n"
        "            stk_n[sp] = rL; stk_s[sp] = 0u; sp++;\n"
        "            stk_n[sp] = rR; stk_s[sp] = 1u; sp++;\n"
        "        } else {\n"
        "            rsr = 0u; rsl = 1u;\n"
        "            stk_n[sp] = rR; stk_s[sp] = 0u; sp++;\n"
        "            stk_n[sp] = rL; stk_s[sp] = 1u; sp++;\n"
        "        }\n"
        "    } else if (rL >= n_taxa) {\n"
        "        rsl = 0u; stk_n[sp] = rL; stk_s[sp] = 0u; sp++;\n"
        "    } else if (rR >= n_taxa) {\n"
        "        rsr = 0u; stk_n[sp] = rR; stk_s[sp] = 0u; sp++;\n"
        "    }\n"
        "    pre_slots[n_int - 1u] = rsl | (rsr << 8);\n"
        "    while (sp > 0u) {\n"
        "        sp--;\n"
        "        uint u = stk_n[sp], su = stk_s[sp];\n"
        "        uint cl = left_c[u], cr = right_c[u];\n"
        "        uint sl = 255u, sr = 255u;\n"
        "        if (cl >= n_taxa && cr >= n_taxa) {\n"
        "            if (used[cl] >= used[cr]) {\n"
        "                sl = su; sr = su + 1u;\n"
        "                stk_n[sp] = cl; stk_s[sp] = sl; sp++;\n"
        "                stk_n[sp] = cr; stk_s[sp] = sr; sp++;\n"
        "            } else {\n"
        "                sr = su; sl = su + 1u;\n"
        "                stk_n[sp] = cr; stk_s[sp] = sr; sp++;\n"
        "                stk_n[sp] = cl; stk_s[sp] = sl; sp++;\n"
        "            }\n"
        "        } else if (cl >= n_taxa) {\n"
        "            sl = su; stk_n[sp] = cl; stk_s[sp] = sl; sp++;\n"
        "        } else if (cr >= n_taxa) {\n"
        "            sr = su; stk_n[sp] = cr; stk_s[sp] = sr; sp++;\n"
        "        }\n"
        "        pre_node[pe] = u;\n"
        "        pre_slots[pe] = su | (sl << 8) | (sr << 16);\n"
        "        pe++;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Evaluates merged root edge P(t_L + t_R) into slot E of P_all when has_root_inner\n"
        "kernel void phylo_nni_root_trans(device const QDecompG *qd [[buffer(0)]],\n"
        "                                 device const NniTopoG *topo [[buffer(1)]],\n"
        "                                 device const float *branch_lens [[buffer(2)]],\n"
        "                                 device const float *rate_cats [[buffer(3)]],\n"
        "                                 device float *p_all [[buffer(4)]],\n"
        "                                 device PhyloStat *st [[buffer(5)]],\n"
        "                                 constant NniP &p [[buffer(6)]],\n"
        "                                 uint tg_id [[threadgroup_position_in_grid]],\n"
        "                                 uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (topo->has_root_inner == 0u || tg_id >= p.n_rates) return;\n"
        "    const uint S = p.n_states, SS = S * S, c = tg_id;\n"
        "    const float tb = branch_lens[topo->root_edge_l] + branch_lens[topo->root_edge_r];\n"
        "    const float rc = (p.has_rc != 0u) ? rate_cats[c] : 1.0f;\n"
        "    const float rt = rc * tb;\n"
        "    if (!isfinite(tb) || !isfinite(rt)) { set_st(st, ST_NONFINITE); return; }\n"
        "    const ulong base = ((ulong)p.n_branches * (ulong)p.n_rates + (ulong)c) * (ulong)SS;\n"
        "    if (qd->reversible != 0u) {\n"
        "        threadgroup float e0[20];\n"
        "        if (tid < S) {\n"
        "            float arg = qd->lam[tid] * rt;\n"
        "            e0[tid] = (arg < -88.0f) ? 0.0f : exp(arg);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < SS; idx += 64u) {\n"
        "            uint i = idx / S, j = idx % S;\n"
        "            float s0 = 0.0f;\n"
        "            for (uint k = 0u; k < S; k++) s0 = fma(qd->V[i * S + k] * qd->W[k * S + j], e0[k], s0);\n"
        "            if (s0 < 0.0f && s0 > -1e-5f) s0 = 0.0f;\n"
        "            if (!isfinite(s0)) set_st(st, ST_NONFINITE);\n"
        "            p_all[base + idx] = s0;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    threadgroup float B[400], B2[400], B4[400], B6[400];\n"
        "    threadgroup float U[400], V[400], D[400], N[400], X[400];\n"
        "    if (tid == 0u) {\n"
        "        gpu_pade66_expm(S, qd->Q, rt, B, B2, B4, B6, U, V, D, N, X);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = tid; idx < SS; idx += 64u) {\n"
        "        float pv = X[idx];\n"
        "        if (!isfinite(pv)) set_st(st, ST_NONFINITE);\n"
        "        p_all[base + idx] = pv;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline void nni_rescale_dev(uint S, device float *v, thread int &exp_io,\n"
        "                                   device PhyloStat *st) {\n"
        "    float m = 0.0f;\n"
        "    for (uint i = 0u; i < S; i++) {\n"
        "        float vi = v[i];\n"
        "        if (!isfinite(vi)) {\n"
        "            set_st(st, ST_NONFINITE);\n"
        "            for (uint k = 0u; k < S; k++) v[k] = 0.0f;\n"
        "            exp_io = -536870912; return;\n"
        "        }\n"
        "        if (vi > m) m = vi;\n"
        "    }\n"
        "    if (m <= 0.0f || exp_io <= -268435456) {\n"
        "        for (uint k = 0u; k < S; k++) v[k] = 0.0f;\n"
        "        exp_io = -536870912; return;\n"
        "    }\n"
        "    int de = 0;\n"
        "    float sc = pow2_rescale(m, de);\n"
        "    for (uint i = 0u; i < S; i++) v[i] *= sc;\n"
        "    exp_io += de;\n"
        "}\n"
        "\n"
        "static inline void nni_mul_pv_dev(uint S, device const float *P,\n"
        "                                  device const float *v, device float *out) {\n"
        "    for (uint i = 0u; i < S; i++) {\n"
        "        float s = 0.0f;\n"
        "        for (uint j = 0u; j < S; j++) s = fma(P[i * S + j], v[j], s);\n"
        "        out[i] = s;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float nni_bilinear_dev(uint S, device const float *pi,\n"
        "                                     device const float *u,\n"
        "                                     device const float *P,\n"
        "                                     device const float *v) {\n"
        "    float sum = 0.0f;\n"
        "    for (uint i = 0u; i < S; i++) {\n"
        "        float row = 0.0f;\n"
        "        for (uint j = 0u; j < S; j++) row = fma(P[i * S + j], v[j], row);\n"
        "        sum = fma(pi[i] * u[i], row, sum);\n"
        "    }\n"
        "    return sum;\n"
        "}\n"
        "\n"
        "static inline float nni_bilinear_reg(uint S, device const float *pi,\n"
        "                                     thread const float *u,\n"
        "                                     device const float *P,\n"
        "                                     thread const float *v) {\n"
        "    float sum = 0.0f;\n"
        "    for (uint i = 0u; i < S; i++) {\n"
        "        float row = 0.0f;\n"
        "        for (uint j = 0u; j < S; j++) row = fma(P[i * S + j], v[j], row);\n"
        "        sum = fma(pi[i] * u[i], row, sum);\n"
        "    }\n"
        "    return sum;\n"
        "}\n"
        "\n"
        "// Persistent worker kernel (1 threadgroup = 1 worker owning 1 CLV slice;\n"
        "// 1 thread = 1 site inside the worker's sites_per_worker tile!)\n"
        "kernel void phylo_nni_pass1(device const PostOp *ops [[buffer(0)]],\n"
        "                            device const NniTopoG *topo [[buffer(1)]],\n"
        "                            device const uint *topo_arr [[buffer(2)]],\n"
        "                            device const NniEdge *nni_edges [[buffer(3)]],\n"
        "                            device const uchar *tip_states [[buffer(4)]],\n"
        "                            device const float *site_weights [[buffer(5)]],\n"
        "                            device const float *pi [[buffer(6)]],\n"
        "                            device const float *rate_weights [[buffer(7)]],\n"
        "                            device const float *p_all [[buffer(8)]],\n"
        "                            device const float *dp_all [[buffer(9)]],\n"
        "                            device const float *d2p_all [[buffer(10)]],\n"
        "                            device float *clv_ws [[buffer(11)]],\n"
        "                            device int *exp_ws [[buffer(12)]],\n"
        "                            device float *w_out [[buffer(13)]],\n"
        "                            device PhyloStat *st [[buffer(14)]],\n"
        "                            constant NniP &p [[buffer(15)]],\n"
        "                            uint wid [[threadgroup_position_in_grid]],\n"
        "                            uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (wid >= p.n_workers) return;\n"
        "    const uint S = p.n_states, SS = S * S, C = p.n_rates, E = p.n_branches;\n"
        "    const uint n_taxa = topo->n_taxa, n_int = topo->n_int;\n"
        "    const uint n_nodes = topo->n_nodes, n_inner = topo->n_inner;\n"
        "    const uint root = topo->root;\n"
        "    const uint Bs = p.sites_per_worker;\n"
        "    device const uint *left_c = topo_arr + 2u * n_nodes;\n"
        "    device const uint *right_c = topo_arr + 3u * n_nodes;\n"
        "    device const uint *edge_up = topo_arr + 4u * n_nodes;\n"
        "\n"
        "    // Worker output slice: [2*E + 2*n_inner + 1] floats per worker\n"
        "    const ulong w_stride = (ulong)(2u * E + 2u * n_inner + 1u);\n"
        "    device float *w_grad = w_out + (ulong)wid * w_stride;\n"
        "    device float *w_hess = w_grad + E;\n"
        "    device float *w_nni  = w_hess + E;\n"
        "    device float *w_base = w_nni + 2u * n_inner;\n"
        "    for (uint i = tid; i < uint(w_stride); i += Bs) w_grad[i] = 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    // Worker private CLV slice: 4 arrays of [Bs, n_nodes, C, S] floats\n"
        "    // and 3 arrays of [Bs, n_nodes, C] ints (1 site per thread!)\n"
        "    const ulong site_clv = (ulong)n_nodes * (ulong)C * (ulong)S;\n"
        "    const ulong site_exp = (ulong)n_nodes * (ulong)C;\n"
        "    const ulong slot_id = (ulong)wid * (ulong)Bs + (ulong)tid;\n"
        "    device float *down_clv  = clv_ws + (slot_id * 4ull + 0ull) * site_clv;\n"
        "    device float *prop_down = clv_ws + (slot_id * 4ull + 1ull) * site_clv;\n"
        "    device float *up_clv    = clv_ws + (slot_id * 4ull + 2ull) * site_clv;\n"
        "    device float *prop_up   = clv_ws + (slot_id * 4ull + 3ull) * site_clv;\n"
        "    device int *down_exp    = exp_ws + (slot_id * 3ull + 0ull) * site_exp;\n"
        "    device int *up_exp      = exp_ws + (slot_id * 3ull + 1ull) * site_exp;\n"
        "    device int *pup_exp     = exp_ws + (slot_id * 3ull + 2ull) * site_exp;\n"
        "\n"
        "    threadgroup float sh_acc[64];\n"
        "    float my_base = 0.0f;\n"
        "    const uint span = p.s_end - p.s_start;\n"
        "    const uint step_s = p.n_workers * Bs;\n"
        "    for (uint base_s = wid * Bs; base_s < span; base_s += step_s) {\n"
        "        const uint s_rel = base_s + tid;\n"
        "        const bool active = (s_rel < span);\n"
        "        const uint s = p.s_start + (active ? s_rel : 0u);\n"
        "        const float sw = (active && p.has_sw != 0u) ? site_weights[s] : (active ? 1.0f : 0.0f);\n"
        "\n"
        "        if (active) {\n"
        "            // 1. Up-pass + root logL\n"
        "            for (uint c = 0u; c < C; c++) {\n"
        "                for (uint tip = 0u; tip < n_taxa; tip++) {\n"
        "                    uchar tv = tip_states[(ulong)tip * (ulong)p.n_sites + (ulong)s];\n"
        "                    uint eu = edge_up[tip];\n"
        "                    device const float *P = p_all + ((ulong)eu * (ulong)C + (ulong)c) * (ulong)SS;\n"
        "                    device float *pd = prop_down + ((ulong)tip * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    if (S == 4u) {\n"
        "                        if (tv == 0u || tv > 15u) { set_st(st, ST_RANGE); tv = 15u; }\n"
        "                        for (uint i = 0u; i < 4u; i++) {\n"
        "                            float sv = 0.0f;\n"
        "                            for (uint j = 0u; j < 4u; j++) if ((tv & (1u << j)) != 0u) sv += P[i * 4u + j];\n"
        "                            pd[i] = sv;\n"
        "                        }\n"
        "                    } else {\n"
        "                        if (tv < 20u) {\n"
        "                            for (uint i = 0u; i < 20u; i++) pd[i] = P[i * 20u + tv];\n"
        "                        } else {\n"
        "                            for (uint i = 0u; i < 20u; i++) {\n"
        "                                float sv = 0.0f;\n"
        "                                for (uint j = 0u; j < 20u; j++) sv += P[i * 20u + j];\n"
        "                                pd[i] = sv;\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    down_exp[(ulong)tip * (ulong)C + (ulong)c] = 0;\n"
        "                }\n"
        "                for (uint k = 0u; k < n_int; k++) {\n"
        "                    PostOp op = ops[k];\n"
        "                    uint u = op.parent, l = op.left, r = op.right;\n"
        "                    device const float *pL = prop_down + ((ulong)l * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device const float *pR = prop_down + ((ulong)r * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device float *du = down_clv + ((ulong)u * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    int eL = down_exp[(ulong)l * (ulong)C + (ulong)c];\n"
        "                    int eR = down_exp[(ulong)r * (ulong)C + (ulong)c];\n"
        "                    int eu_e = (eL <= -268435456 || eR <= -268435456) ? -536870912 : (eL + eR);\n"
        "                    for (uint i = 0u; i < S; i++) du[i] = pL[i] * pR[i];\n"
        "                    nni_rescale_dev(S, du, eu_e, st);\n"
        "                    down_exp[(ulong)u * (ulong)C + (ulong)c] = eu_e;\n"
        "                    if (u != root) {\n"
        "                        uint eu = edge_up[u];\n"
        "                        device const float *P = p_all + ((ulong)eu * (ulong)C + (ulong)c) * (ulong)SS;\n"
        "                        nni_mul_pv_dev(S, P, du, prop_down + ((ulong)u * (ulong)C + (ulong)c) * (ulong)S);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            float r_cat[16]; int r_exp[16]; int r_maxe = -2147483647;\n"
        "            for (uint c = 0u; c < C; c++) {\n"
        "                device const float *dr = down_clv + ((ulong)root * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                int re = down_exp[(ulong)root * (ulong)C + (ulong)c];\n"
        "                float dotv = 0.0f;\n"
        "                for (uint i = 0u; i < S; i++) dotv = fma(pi[i], dr[i], dotv);\n"
        "                float wc = (p.has_rw != 0u) ? rate_weights[c] : (1.0f / float(C));\n"
        "                if (re > -268435456 && dotv > 0.0f && isfinite(dotv)) {\n"
        "                    r_cat[c] = wc * dotv; r_exp[c] = re;\n"
        "                    if (re > r_maxe) r_maxe = re;\n"
        "                } else { r_cat[c] = 0.0f; r_exp[c] = -536870912; }\n"
        "            }\n"
        "            if (r_maxe > -268435456) {\n"
        "                float mix = 0.0f;\n"
        "                for (uint c = 0u; c < C; c++) {\n"
        "                    if (r_cat[c] > 0.0f && r_exp[c] - r_maxe > -120) mix += ldexp(r_cat[c], r_exp[c] - r_maxe);\n"
        "                }\n"
        "                if (mix > 0.0f) {\n"
        "                    float em = float(r_maxe);\n"
        "                    my_base = fma(sw, fma(em, LN2_HI, fma(em, LN2_LO, log(mix))), my_base);\n"
        "                }\n"
        "            }\n"
        "            // 2. Down-pass\n"
        "            for (uint c = 0u; c < C; c++) {\n"
        "                uint rL = left_c[root], rR = right_c[root];\n"
        "                for (uint i = 0u; i < S; i++) {\n"
        "                    up_clv[((ulong)rL * (ulong)C + (ulong)c) * (ulong)S + i] =\n"
        "                        prop_down[((ulong)rR * (ulong)C + (ulong)c) * (ulong)S + i];\n"
        "                    up_clv[((ulong)rR * (ulong)C + (ulong)c) * (ulong)S + i] =\n"
        "                        prop_down[((ulong)rL * (ulong)C + (ulong)c) * (ulong)S + i];\n"
        "                }\n"
        "                up_exp[(ulong)rL * (ulong)C + (ulong)c] = down_exp[(ulong)rR * (ulong)C + (ulong)c];\n"
        "                up_exp[(ulong)rR * (ulong)C + (ulong)c] = down_exp[(ulong)rL * (ulong)C + (ulong)c];\n"
        "                for (int k = int(n_int) - 2; k >= 0; k--) {\n"
        "                    uint u = ops[k].parent;\n"
        "                    uint eu = edge_up[u];\n"
        "                    device const float *P = p_all + ((ulong)eu * (ulong)C + (ulong)c) * (ulong)SS;\n"
        "                    device const float *uc = up_clv + ((ulong)u * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device float *pu = prop_up + ((ulong)u * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    nni_mul_pv_dev(S, P, uc, pu);\n"
        "                    int pu_e = up_exp[(ulong)u * (ulong)C + (ulong)c];\n"
        "                    nni_rescale_dev(S, pu, pu_e, st);\n"
        "                    pup_exp[(ulong)u * (ulong)C + (ulong)c] = pu_e;\n"
        "                    uint cl = left_c[u], cr = right_c[u];\n"
        "                    device const float *pR = prop_down + ((ulong)cr * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device const float *pL = prop_down + ((ulong)cl * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    int eR = down_exp[(ulong)cr * (ulong)C + (ulong)c];\n"
        "                    int eL = down_exp[(ulong)cl * (ulong)C + (ulong)c];\n"
        "                    device float *ul = up_clv + ((ulong)cl * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device float *ur = up_clv + ((ulong)cr * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    int ul_e = (pu_e <= -268435456 || eR <= -268435456) ? -536870912 : (pu_e + eR);\n"
        "                    int ur_e = (pu_e <= -268435456 || eL <= -268435456) ? -536870912 : (pu_e + eL);\n"
        "                    for (uint i = 0u; i < S; i++) { ul[i] = pu[i] * pR[i]; ur[i] = pu[i] * pL[i]; }\n"
        "                    nni_rescale_dev(S, ul, ul_e, st);\n"
        "                    nni_rescale_dev(S, ur, ur_e, st);\n"
        "                    up_exp[(ulong)cl * (ulong)C + (ulong)c] = ul_e;\n"
        "                    up_exp[(ulong)cr * (ulong)C + (ulong)c] = ur_e;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        // 3. Branch derivatives reduced across the Bs threads into w_grad / w_hess\n"
        "        float tip_ind[20];\n"
        "        for (uint v = 0u; v < n_nodes; v++) {\n"
        "            if (v == root) continue;\n"
        "            uint ev = edge_up[v];\n"
        "            float lg = 0.0f, lh = 0.0f;\n"
        "            if (active) {\n"
        "                if (v < n_taxa) {\n"
        "                    uchar tv = tip_states[(ulong)v * (ulong)p.n_sites + (ulong)s];\n"
        "                    if (S == 4u) {\n"
        "                        if (tv == 0u || tv > 15u) tv = 15u;\n"
        "                        for (uint i = 0u; i < 4u; i++) tip_ind[i] = ((tv & (1u << i)) != 0u) ? 1.0f : 0.0f;\n"
        "                    } else {\n"
        "                        for (uint i = 0u; i < 20u; i++) tip_ind[i] = (tv < 20u) ? ((i == tv) ? 1.0f : 0.0f) : 1.0f;\n"
        "                    }\n"
        "                }\n"
        "                float f0[16], f1[16], f2[16]; int ex[16]; int max_e = -2147483647;\n"
        "                for (uint c = 0u; c < C; c++) {\n"
        "                    int ue = up_exp[(ulong)v * (ulong)C + (ulong)c];\n"
        "                    int de = (v < n_taxa) ? 0 : down_exp[(ulong)v * (ulong)C + (ulong)c];\n"
        "                    if (ue <= -268435456 || de <= -268435456) { f0[c]=f1[c]=f2[c]=0.0f; ex[c]=-536870912; continue; }\n"
        "                    device const float *uc = up_clv + ((ulong)v * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device const float *P = p_all + ((ulong)ev * (ulong)C + (ulong)c) * (ulong)SS;\n"
        "                    device const float *dP = dp_all + ((ulong)ev * (ulong)C + (ulong)c) * (ulong)SS;\n"
        "                    device const float *d2P = d2p_all + ((ulong)ev * (ulong)C + (ulong)c) * (ulong)SS;\n"
        "                    float wc = (p.has_rw != 0u) ? rate_weights[c] : (1.0f / float(C));\n"
        "                    if (v < n_taxa) {\n"
        "                        float u_reg[20]; for (uint i = 0u; i < S; i++) u_reg[i] = uc[i];\n"
        "                        f0[c] = wc * nni_bilinear_reg(S, pi, u_reg, P, tip_ind);\n"
        "                        f1[c] = wc * nni_bilinear_reg(S, pi, u_reg, dP, tip_ind);\n"
        "                        f2[c] = wc * nni_bilinear_reg(S, pi, u_reg, d2P, tip_ind);\n"
        "                    } else {\n"
        "                        device const float *dc = down_clv + ((ulong)v * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                        f0[c] = wc * nni_bilinear_dev(S, pi, uc, P, dc);\n"
        "                        f1[c] = wc * nni_bilinear_dev(S, pi, uc, dP, dc);\n"
        "                        f2[c] = wc * nni_bilinear_dev(S, pi, uc, d2P, dc);\n"
        "                    }\n"
        "                    ex[c] = ue + de;\n"
        "                    if (ex[c] > max_e) max_e = ex[c];\n"
        "                }\n"
        "                if (max_e > -268435456) {\n"
        "                    float L = 0.0f, dL = 0.0f, d2L = 0.0f;\n"
        "                    for (uint c = 0u; c < C; c++) {\n"
        "                        if (ex[c] > -268435456 && ex[c] - max_e > -120) {\n"
        "                            float s2 = ldexp(1.0f, ex[c] - max_e);\n"
        "                            L = fma(f0[c], s2, L); dL = fma(f1[c], s2, dL); d2L = fma(f2[c], s2, d2L);\n"
        "                        }\n"
        "                    }\n"
        "                    if (L > 0.0f && isfinite(L)) {\n"
        "                        float r1 = dL / L;\n"
        "                        lg = sw * r1;\n"
        "                        lh = sw * (d2L / L - r1 * r1);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            sh_acc[tid] = lg;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint stp = Bs >> 1u; stp > 0u; stp >>= 1u) {\n"
        "                if (tid < stp) sh_acc[tid] += sh_acc[tid + stp];\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (tid == 0u) w_grad[ev] += sh_acc[0];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            sh_acc[tid] = lh;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint stp = Bs >> 1u; stp > 0u; stp >>= 1u) {\n"
        "                if (tid < stp) sh_acc[tid] += sh_acc[tid + stp];\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (tid == 0u) w_hess[ev] += sh_acc[0];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        // 4. NNI move scoring reduced across Bs threads\n"
        "        float ab[20], cd[20];\n"
        "        for (uint idx = 0u; idx < n_inner; idx++) {\n"
        "            NniEdge ne = nni_edges[idx];\n"
        "            bool is_re = (ne.edge_id2 != 0xFFFFFFFFu);\n"
        "            uint p_slot = is_re ? E : ne.edge_id;\n"
        "            float d1 = 0.0f, d2 = 0.0f;\n"
        "            if (active) {\n"
        "                float m0[16], m1[16], m2[16]; int ex[16]; int max_e = -2147483647;\n"
        "                for (uint c = 0u; c < C; c++) {\n"
        "                    device const float *pA = prop_down + ((ulong)ne.child_a * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device const float *pB = prop_down + ((ulong)ne.child_b * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device const float *pC = prop_down + ((ulong)ne.child_c * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device const float *pD = is_re\n"
        "                        ? (prop_down + ((ulong)ne.child_d * (ulong)C + (ulong)c) * (ulong)S)\n"
        "                        : (prop_up + ((ulong)ne.node_v * (ulong)C + (ulong)c) * (ulong)S);\n"
        "                    int eA = down_exp[(ulong)ne.child_a * (ulong)C + (ulong)c];\n"
        "                    int eB = down_exp[(ulong)ne.child_b * (ulong)C + (ulong)c];\n"
        "                    int eC = down_exp[(ulong)ne.child_c * (ulong)C + (ulong)c];\n"
        "                    int eD = is_re ? down_exp[(ulong)ne.child_d * (ulong)C + (ulong)c]\n"
        "                                   : pup_exp[(ulong)ne.node_v * (ulong)C + (ulong)c];\n"
        "                    if (eA <= -268435456 || eB <= -268435456 || eC <= -268435456 || eD <= -268435456) {\n"
        "                        m0[c]=m1[c]=m2[c]=0.0f; ex[c]=-536870912; continue;\n"
        "                    }\n"
        "                    device const float *P = p_all + ((ulong)p_slot * (ulong)C + (ulong)c) * (ulong)SS;\n"
        "                    float wc = (p.has_rw != 0u) ? rate_weights[c] : (1.0f / float(C));\n"
        "                    for (uint i = 0u; i < S; i++) { ab[i] = pA[i] * pB[i]; cd[i] = pC[i] * pD[i]; }\n"
        "                    m0[c] = wc * nni_bilinear_reg(S, pi, ab, P, cd);\n"
        "                    for (uint i = 0u; i < S; i++) { ab[i] = pA[i] * pC[i]; cd[i] = pB[i] * pD[i]; }\n"
        "                    m1[c] = wc * nni_bilinear_reg(S, pi, ab, P, cd);\n"
        "                    for (uint i = 0u; i < S; i++) { ab[i] = pA[i] * pD[i]; cd[i] = pC[i] * pB[i]; }\n"
        "                    m2[c] = wc * nni_bilinear_reg(S, pi, ab, P, cd);\n"
        "                    ex[c] = eA + eB + eC + eD;\n"
        "                    if (ex[c] > max_e) max_e = ex[c];\n"
        "                }\n"
        "                if (max_e > -268435456) {\n"
        "                    float L0 = 0.0f, L1 = 0.0f, L2 = 0.0f;\n"
        "                    for (uint c = 0u; c < C; c++) {\n"
        "                        if (ex[c] > -268435456 && ex[c] - max_e > -120) {\n"
        "                            float s2 = ldexp(1.0f, ex[c] - max_e);\n"
        "                            L0 = fma(m0[c], s2, L0); L1 = fma(m1[c], s2, L1); L2 = fma(m2[c], s2, L2);\n"
        "                        }\n"
        "                    }\n"
        "                    if (L0 > 0.0f && L1 > 0.0f) d1 = sw * log(L1 / L0);\n"
        "                    if (L0 > 0.0f && L2 > 0.0f) d2 = sw * log(L2 / L0);\n"
        "                }\n"
        "            }\n"
        "            sh_acc[tid] = d1;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint stp = Bs >> 1u; stp > 0u; stp >>= 1u) {\n"
        "                if (tid < stp) sh_acc[tid] += sh_acc[tid + stp];\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (tid == 0u) w_nni[2u * idx + 0u] += sh_acc[0];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            sh_acc[tid] = d2;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            for (uint stp = Bs >> 1u; stp > 0u; stp >>= 1u) {\n"
        "                if (tid < stp) sh_acc[tid] += sh_acc[tid + stp];\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            }\n"
        "            if (tid == 0u) w_nni[2u * idx + 1u] += sh_acc[0];\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "    }\n"
        "    sh_acc[tid] = my_base;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint stp = Bs >> 1u; stp > 0u; stp >>= 1u) {\n"
        "        if (tid < stp) sh_acc[tid] += sh_acc[tid + stp];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) *w_base = sh_acc[0];\n"
        "}\n"
        "\n"
        "// Fast coalesced-float4, zero-barrier simd_sum, heavy-light preorder DFS\n"
        "// NNI Pass-1 kernel for 4-state DNA (C <= 4, Bs = 32, threadExecutionWidth == 32).\n"
        "static inline float4 dna_mv4(device const float *P, float4 v) {\n"
        "    float4 r0 = float4(P[0], P[1], P[2], P[3]);\n"
        "    float4 r1 = float4(P[4], P[5], P[6], P[7]);\n"
        "    float4 r2 = float4(P[8], P[9], P[10], P[11]);\n"
        "    float4 r3 = float4(P[12], P[13], P[14], P[15]);\n"
        "    return float4(dot(r0, v), dot(r1, v), dot(r2, v), dot(r3, v));\n"
        "}\n"
        "static inline float4 dna_tip_ind(uchar tv) {\n"
        "    return float4((tv & 1u) ? 1.0f : 0.0f, (tv & 2u) ? 1.0f : 0.0f,\n"
        "                  (tv & 4u) ? 1.0f : 0.0f, (tv & 8u) ? 1.0f : 0.0f);\n"
        "}\n"
        "static inline float4 dna_rescale4(float4 v, thread int &e, device PhyloStat *st) {\n"
        "    float m = max(max(v.x, v.y), max(v.z, v.w));\n"
        "    if (!isfinite(m)) { set_st(st, ST_NONFINITE); e = -536870912; return float4(0.0f); }\n"
        "    if (m <= 0.0f || e <= -268435456) { e = -536870912; return float4(0.0f); }\n"
        "    int de = 0; float sc = pow2_rescale(m, de); e += de; return v * sc;\n"
        "}\n"
        "static inline float4 dna_get_prop(uint node, uint c, uint n_taxa, uint n_sites, uint s,\n"
        "                                  uint C, device const uchar *tip_states,\n"
        "                                  device const uint *edge_up, device const float *p_all,\n"
        "                                  device const float4 *pdown, device const int *dexp,\n"
        "                                  uint tid, device PhyloStat *st, thread int &e_out) {\n"
        "    if (node < n_taxa) {\n"
        "        uchar tv = tip_states[(ulong)node * (ulong)n_sites + (ulong)s];\n"
        "        if (tv == 0u || tv > 15u) { set_st(st, ST_RANGE); tv = 15u; }\n"
        "        e_out = 0;\n"
        "        return dna_mv4(p_all + ((ulong)edge_up[node] * (ulong)C + (ulong)c) * 16ull,\n"
        "                       dna_tip_ind(tv));\n"
        "    }\n"
        "    ulong idx = ((ulong)(node - n_taxa) * (ulong)C + (ulong)c) * 32ull + (ulong)tid;\n"
        "    e_out = dexp[idx];\n"
        "    return pdown[idx];\n"
        "}\n"
        "kernel void phylo_nni_pass1_dna(device const PostOp *ops [[buffer(0)]],\n"
        "                                device const NniTopoG *topo [[buffer(1)]],\n"
        "                                device const uint *topo_arr [[buffer(2)]],\n"
        "                                device const NniEdge *nni_edges [[buffer(3)]],\n"
        "                                device const uchar *tip_states [[buffer(4)]],\n"
        "                                device const float *site_weights [[buffer(5)]],\n"
        "                                device const float *pi [[buffer(6)]],\n"
        "                                device const float *rate_weights [[buffer(7)]],\n"
        "                                device const float *p_all [[buffer(8)]],\n"
        "                                device const float *dp_all [[buffer(9)]],\n"
        "                                device const float *d2p_all [[buffer(10)]],\n"
        "                                device float4 *clv_ws [[buffer(11)]],\n"
        "                                device int *exp_ws [[buffer(12)]],\n"
        "                                device float *w_out [[buffer(13)]],\n"
        "                                device PhyloStat *st [[buffer(14)]],\n"
        "                                constant NniP &p [[buffer(15)]],\n"
        "                                uint wid [[threadgroup_position_in_grid]],\n"
        "                                uint tid [[thread_position_in_threadgroup]]) {\n"
        "    (void)nni_edges;\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (wid >= p.n_workers) return;\n"
        "    const uint C = p.n_rates, E = p.n_branches;\n"
        "    const uint n_taxa = topo->n_taxa, n_int = topo->n_int;\n"
        "    const uint n_nodes = topo->n_nodes, n_inner = topo->n_inner, root = topo->root;\n"
        "    device const uint *left_c = topo_arr + 2u * n_nodes;\n"
        "    device const uint *right_c = topo_arr + 3u * n_nodes;\n"
        "    device const uint *edge_up = topo_arr + 4u * n_nodes;\n"
        "    device const uint *nni_idx_of = topo_arr + 5u * n_nodes;\n"
        "    device const uint *pre_node = topo_arr + 7u * n_nodes;\n"
        "    device const uint *pre_slots = topo_arr + 8u * n_nodes;\n"
        "\n"
        "    const ulong w_stride = (ulong)(2u * E + 2u * n_inner + 1u);\n"
        "    device float *w_grad = w_out + (ulong)wid * w_stride;\n"
        "    device float *w_hess = w_grad + E;\n"
        "    device float *w_nni  = w_hess + E;\n"
        "    device float *w_base = w_nni + 2u * n_inner;\n"
        "    for (uint i = tid; i < uint(w_stride); i += 32u) w_grad[i] = 0.0f;\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    const ulong slots_per_w = (ulong)(n_int + 14u) * (ulong)C * 32ull;\n"
        "    device float4 *pdown = clv_ws + (ulong)wid * slots_per_w;\n"
        "    device float4 *up_stk = pdown + (ulong)n_int * (ulong)C * 32ull;\n"
        "    device int *dexp = exp_ws + (ulong)wid * slots_per_w;\n"
        "    device int *ustk_e = dexp + (ulong)n_int * (ulong)C * 32ull;\n"
        "\n"
        "    const float4 pi4 = float4(pi[0], pi[1], pi[2], pi[3]);\n"
        "    float rw_loc[4];\n"
        "    for (uint c = 0u; c < C; c++) rw_loc[c] = (p.has_rw != 0u) ? rate_weights[c] : (1.0f / float(C));\n"
        "\n"
        "    float my_base = 0.0f;\n"
        "    const uint span = p.s_end - p.s_start;\n"
        "    const uint step_s = p.n_workers * 32u;\n"
        "    for (uint base_s = wid * 32u; base_s < span; base_s += step_s) {\n"
        "        const uint s_rel = base_s + tid;\n"
        "        const bool active = (s_rel < span);\n"
        "        const uint s = p.s_start + (active ? s_rel : 0u);\n"
        "        const float sw = (active && p.has_sw != 0u) ? site_weights[s] : (active ? 1.0f : 0.0f);\n"
        "\n"
        "        // 1. Postorder up-pass (only internal nodes stored in coalesced pdown!)\n"
        "        if (active) {\n"
        "            for (uint k = 0u; k < n_int; k++) {\n"
        "                PostOp op = ops[k];\n"
        "                uint u = op.parent, l = op.left, r = op.right;\n"
        "                if (u != root) {\n"
        "                    uint eu = edge_up[u];\n"
        "                    for (uint c = 0u; c < C; c++) {\n"
        "                        int eL, eR;\n"
        "                        float4 pL = dna_get_prop(l, c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, eL);\n"
        "                        float4 pR = dna_get_prop(r, c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, eR);\n"
        "                        int eu_e = (eL <= -268435456 || eR <= -268435456) ? -536870912 : (eL + eR);\n"
        "                        float4 du = dna_rescale4(pL * pR, eu_e, st);\n"
        "                        ulong idx = ((ulong)(u - n_taxa) * (ulong)C + (ulong)c) * 32ull + (ulong)tid;\n"
        "                        pdown[idx] = dna_mv4(p_all + ((ulong)eu * (ulong)C + (ulong)c) * 16ull, du);\n"
        "                        dexp[idx] = eu_e;\n"
        "                    }\n"
        "                } else {\n"
        "                    float rc_v[4]; int rc_e[4]; int r_maxe = -2147483647;\n"
        "                    for (uint c = 0u; c < C; c++) {\n"
        "                        int eL, eR;\n"
        "                        float4 pL = dna_get_prop(l, c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, eL);\n"
        "                        float4 pR = dna_get_prop(r, c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, eR);\n"
        "                        int eu_e = (eL <= -268435456 || eR <= -268435456) ? -536870912 : (eL + eR);\n"
        "                        float4 du = dna_rescale4(pL * pR, eu_e, st);\n"
        "                        float dv = dot(pi4, du);\n"
        "                        if (eu_e > -268435456 && dv > 0.0f && isfinite(dv)) {\n"
        "                            rc_v[c] = rw_loc[c] * dv; rc_e[c] = eu_e;\n"
        "                            if (eu_e > r_maxe) r_maxe = eu_e;\n"
        "                        } else { rc_v[c] = 0.0f; rc_e[c] = -536870912; }\n"
        "                    }\n"
        "                    if (r_maxe > -268435456) {\n"
        "                        float mix = 0.0f;\n"
        "                        for (uint c = 0u; c < C; c++) {\n"
        "                            if (rc_v[c] > 0.0f && rc_e[c] - r_maxe > -120) mix += ldexp(rc_v[c], rc_e[c] - r_maxe);\n"
        "                        }\n"
        "                        if (mix > 0.0f) {\n"
        "                            float em = float(r_maxe);\n"
        "                            my_base = fma(sw, fma(em, LN2_HI, fma(em, LN2_LO, log(mix))), my_base);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "\n"
        "        // 2. Root children derivatives, root NNI edge, and seed up_stk\n"
        "        uint rL = left_c[root], rR = right_c[root];\n"
        "        uint rsl = pre_slots[n_int - 1u] & 0xFFu;\n"
        "        uint rsr = (pre_slots[n_int - 1u] >> 8) & 0xFFu;\n"
        "        float4 prL[4], prR[4]; int erL[4], erR[4];\n"
        "        if (active) {\n"
        "            for (uint c = 0u; c < C; c++) {\n"
        "                prL[c] = dna_get_prop(rL, c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, erL[c]);\n"
        "                prR[c] = dna_get_prop(rR, c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, erR[c]);\n"
        "                if (rsl < 14u) {\n"
        "                    ulong idx = ((ulong)rsl * (ulong)C + (ulong)c) * 32ull + (ulong)tid;\n"
        "                    up_stk[idx] = prR[c]; ustk_e[idx] = erR[c];\n"
        "                }\n"
        "                if (rsr < 14u) {\n"
        "                    ulong idx = ((ulong)rsr * (ulong)C + (ulong)c) * 32ull + (ulong)tid;\n"
        "                    up_stk[idx] = prL[c]; ustk_e[idx] = erL[c];\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        for (uint side = 0u; side < 2u; side++) {\n"
        "            uint ch = (side == 0u) ? rL : rR;\n"
        "            uint ev = edge_up[ch];\n"
        "            float lg = 0.0f, lh = 0.0f;\n"
        "            if (active) {\n"
        "                float4 tind = (ch < n_taxa) ? dna_tip_ind(tip_states[(ulong)ch * (ulong)p.n_sites + (ulong)s]) : float4(0.0f);\n"
        "                float f0[4], f1[4], f2[4]; int ex[4]; int max_e = -2147483647;\n"
        "                for (uint c = 0u; c < C; c++) {\n"
        "                    float4 uc = (side == 0u) ? prR[c] : prL[c];\n"
        "                    int ue = (side == 0u) ? erR[c] : erL[c];\n"
        "                    float4 dc = tind; int de = 0;\n"
        "                    if (ch >= n_taxa) {\n"
        "                        int ea, eb;\n"
        "                        float4 pa = dna_get_prop(left_c[ch], c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, ea);\n"
        "                        float4 pb = dna_get_prop(right_c[ch], c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, eb);\n"
        "                        de = (ea <= -268435456 || eb <= -268435456) ? -536870912 : (ea + eb);\n"
        "                        dc = dna_rescale4(pa * pb, de, st);\n"
        "                    }\n"
        "                    if (ue <= -268435456 || de <= -268435456) { f0[c]=f1[c]=f2[c]=0.0f; ex[c]=-536870912; continue; }\n"
        "                    ulong bo = ((ulong)ev * (ulong)C + (ulong)c) * 16ull;\n"
        "                    float4 pu = pi4 * uc;\n"
        "                    f0[c] = rw_loc[c] * dot(pu, dna_mv4(p_all + bo, dc));\n"
        "                    f1[c] = rw_loc[c] * dot(pu, dna_mv4(dp_all + bo, dc));\n"
        "                    f2[c] = rw_loc[c] * dot(pu, dna_mv4(d2p_all + bo, dc));\n"
        "                    ex[c] = ue + de; if (ex[c] > max_e) max_e = ex[c];\n"
        "                }\n"
        "                if (max_e > -268435456) {\n"
        "                    float L = 0.0f, dL = 0.0f, d2L = 0.0f;\n"
        "                    for (uint c = 0u; c < C; c++) {\n"
        "                        if (ex[c] > -268435456 && ex[c] - max_e > -120) {\n"
        "                            float s2 = ldexp(1.0f, ex[c] - max_e);\n"
        "                            L = fma(f0[c], s2, L); dL = fma(f1[c], s2, dL); d2L = fma(f2[c], s2, d2L);\n"
        "                        }\n"
        "                    }\n"
        "                    if (L > 0.0f && isfinite(L)) { float r1 = dL / L; lg = sw * r1; lh = sw * (d2L / L - r1 * r1); }\n"
        "                }\n"
        "            }\n"
        "            float sg = simd_sum(lg), sh = simd_sum(lh);\n"
        "            if (tid == 0u) { w_grad[ev] += sg; w_hess[ev] += sh; }\n"
        "        }\n"
        "        if (topo->has_root_inner != 0u) {\n"
        "            uint nidx = n_inner - 1u;\n"
        "            float d1 = 0.0f, d2 = 0.0f;\n"
        "            if (active) {\n"
        "                float m0[4], m1[4], m2[4]; int ex[4]; int max_e = -2147483647;\n"
        "                for (uint c = 0u; c < C; c++) {\n"
        "                    int eA, eB, eC, eD;\n"
        "                    float4 pA = dna_get_prop(left_c[rL], c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, eA);\n"
        "                    float4 pB = dna_get_prop(right_c[rL], c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, eB);\n"
        "                    float4 pC = dna_get_prop(left_c[rR], c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, eC);\n"
        "                    float4 pD = dna_get_prop(right_c[rR], c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, eD);\n"
        "                    if (eA <= -268435456 || eB <= -268435456 || eC <= -268435456 || eD <= -268435456) { m0[c]=m1[c]=m2[c]=0.0f; ex[c]=-536870912; continue; }\n"
        "                    device const float *P = p_all + ((ulong)E * (ulong)C + (ulong)c) * 16ull;\n"
        "                    m0[c] = rw_loc[c] * dot(pi4 * (pA * pB), dna_mv4(P, pC * pD));\n"
        "                    m1[c] = rw_loc[c] * dot(pi4 * (pA * pC), dna_mv4(P, pB * pD));\n"
        "                    m2[c] = rw_loc[c] * dot(pi4 * (pA * pD), dna_mv4(P, pC * pB));\n"
        "                    ex[c] = eA + eB + eC + eD; if (ex[c] > max_e) max_e = ex[c];\n"
        "                }\n"
        "                if (max_e > -268435456) {\n"
        "                    float L0 = 0.0f, L1 = 0.0f, L2 = 0.0f;\n"
        "                    for (uint c = 0u; c < C; c++) {\n"
        "                        if (ex[c] > -268435456 && ex[c] - max_e > -120) {\n"
        "                            float s2 = ldexp(1.0f, ex[c] - max_e);\n"
        "                            L0 = fma(m0[c], s2, L0); L1 = fma(m1[c], s2, L1); L2 = fma(m2[c], s2, L2);\n"
        "                        }\n"
        "                    }\n"
        "                    if (L0 > 0.0f && L1 > 0.0f) d1 = sw * log(L1 / L0);\n"
        "                    if (L0 > 0.0f && L2 > 0.0f) d2 = sw * log(L2 / L0);\n"
        "                }\n"
        "            }\n"
        "            float s1 = simd_sum(d1), s2 = simd_sum(d2);\n"
        "            if (tid == 0u) { w_nni[2u * nidx + 0u] += s1; w_nni[2u * nidx + 1u] += s2; }\n"
        "        }\n"
        "\n"
        "        // 3. Heavy-light preorder DFS: fused down-pass + branch derivs + NNI scoring!\n"
        "        for (uint pe = 0u; pe + 1u < n_int; pe++) {\n"
        "            uint u = pre_node[pe];\n"
        "            uint ps = pre_slots[pe];\n"
        "            uint su = ps & 0xFFu, sl = (ps >> 8) & 0xFFu, sr = (ps >> 16) & 0xFFu;\n"
        "            uint cl = left_c[u], cr = right_c[u], eu = edge_up[u];\n"
        "            float4 pu[4], pL[4], pR[4], ul[4], ur[4];\n"
        "            int pu_e[4], eL[4], eR[4], ul_e[4], ur_e[4];\n"
        "            if (active) {\n"
        "                for (uint c = 0u; c < C; c++) {\n"
        "                    ulong uidx = ((ulong)su * (ulong)C + (ulong)c) * 32ull + (ulong)tid;\n"
        "                    float4 uc = up_stk[uidx];\n"
        "                    int pe_c = ustk_e[uidx];\n"
        "                    pu[c] = dna_rescale4(dna_mv4(p_all + ((ulong)eu * (ulong)C + (ulong)c) * 16ull, uc), pe_c, st);\n"
        "                    pu_e[c] = pe_c;\n"
        "                    pL[c] = dna_get_prop(cl, c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, eL[c]);\n"
        "                    pR[c] = dna_get_prop(cr, c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, eR[c]);\n"
        "                    int ule = (pe_c <= -268435456 || eR[c] <= -268435456) ? -536870912 : (pe_c + eR[c]);\n"
        "                    int ure = (pe_c <= -268435456 || eL[c] <= -268435456) ? -536870912 : (pe_c + eL[c]);\n"
        "                    ul[c] = dna_rescale4(pu[c] * pR[c], ule, st); ul_e[c] = ule;\n"
        "                    ur[c] = dna_rescale4(pu[c] * pL[c], ure, st); ur_e[c] = ure;\n"
        "                }\n"
        "                if (sl < 14u) {\n"
        "                    for (uint c = 0u; c < C; c++) {\n"
        "                        ulong idx = ((ulong)sl * (ulong)C + (ulong)c) * 32ull + (ulong)tid;\n"
        "                        up_stk[idx] = ul[c]; ustk_e[idx] = ul_e[c];\n"
        "                    }\n"
        "                }\n"
        "                if (sr < 14u) {\n"
        "                    for (uint c = 0u; c < C; c++) {\n"
        "                        ulong idx = ((ulong)sr * (ulong)C + (ulong)c) * 32ull + (ulong)tid;\n"
        "                        up_stk[idx] = ur[c]; ustk_e[idx] = ur_e[c];\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            // Evaluate branch derivs (and NNI if internal) for both children cl, cr\n"
        "            for (uint side = 0u; side < 2u; side++) {\n"
        "                uint ch = (side == 0u) ? cl : cr;\n"
        "                uint ev = edge_up[ch];\n"
        "                uint nidx = nni_idx_of[ch];\n"
        "                float lg = 0.0f, lh = 0.0f, d1 = 0.0f, d2 = 0.0f;\n"
        "                if (active) {\n"
        "                    float f0[4], f1[4], f2[4]; int ex[4]; int max_e = -2147483647;\n"
        "                    float m0[4], m1[4], m2[4]; int nex[4]; int nmax_e = -2147483647;\n"
        "                    float4 tind = (ch < n_taxa) ? dna_tip_ind(tip_states[(ulong)ch * (ulong)p.n_sites + (ulong)s]) : float4(0.0f);\n"
        "                    for (uint c = 0u; c < C; c++) {\n"
        "                        float4 uc = (side == 0u) ? ul[c] : ur[c];\n"
        "                        int ue = (side == 0u) ? ul_e[c] : ur_e[c];\n"
        "                        float4 dc = tind; int de = 0;\n"
        "                        float4 pA = float4(0.0f), pB = float4(0.0f);\n"
        "                        int eA = 0, eB = 0;\n"
        "                        if (ch >= n_taxa) {\n"
        "                            pA = dna_get_prop(left_c[ch], c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, eA);\n"
        "                            pB = dna_get_prop(right_c[ch], c, n_taxa, p.n_sites, s, C, tip_states, edge_up, p_all, pdown, dexp, tid, st, eB);\n"
        "                            de = (eA <= -268435456 || eB <= -268435456) ? -536870912 : (eA + eB);\n"
        "                            dc = dna_rescale4(pA * pB, de, st);\n"
        "                        }\n"
        "                        ulong bo = ((ulong)ev * (ulong)C + (ulong)c) * 16ull;\n"
        "                        device const float *P = p_all + bo;\n"
        "                        if (ue <= -268435456 || de <= -268435456) { f0[c]=f1[c]=f2[c]=0.0f; ex[c]=-536870912; }\n"
        "                        else {\n"
        "                            float4 piv = pi4 * uc;\n"
        "                            f0[c] = rw_loc[c] * dot(piv, dna_mv4(P, dc));\n"
        "                            f1[c] = rw_loc[c] * dot(piv, dna_mv4(dp_all + bo, dc));\n"
        "                            f2[c] = rw_loc[c] * dot(piv, dna_mv4(d2p_all + bo, dc));\n"
        "                            ex[c] = ue + de; if (ex[c] > max_e) max_e = ex[c];\n"
        "                        }\n"
        "                        if (nidx != 0xFFFFFFFFu) {\n"
        "                            float4 pC = (side == 0u) ? pR[c] : pL[c];\n"
        "                            int eC = (side == 0u) ? eR[c] : eL[c];\n"
        "                            float4 pD = pu[c]; int eD = pu_e[c];\n"
        "                            if (eA <= -268435456 || eB <= -268435456 || eC <= -268435456 || eD <= -268435456) {\n"
        "                                m0[c]=m1[c]=m2[c]=0.0f; nex[c]=-536870912;\n"
        "                            } else {\n"
        "                                m0[c] = rw_loc[c] * dot(pi4 * (pA * pB), dna_mv4(P, pC * pD));\n"
        "                                m1[c] = rw_loc[c] * dot(pi4 * (pA * pC), dna_mv4(P, pB * pD));\n"
        "                                m2[c] = rw_loc[c] * dot(pi4 * (pA * pD), dna_mv4(P, pC * pB));\n"
        "                                nex[c] = eA + eB + eC + eD; if (nex[c] > nmax_e) nmax_e = nex[c];\n"
        "                            }\n"
        "                        }\n"
        "                    }\n"
        "                    if (max_e > -268435456) {\n"
        "                        float L = 0.0f, dL = 0.0f, d2L = 0.0f;\n"
        "                        for (uint c = 0u; c < C; c++) {\n"
        "                            if (ex[c] > -268435456 && ex[c] - max_e > -120) {\n"
        "                                float s2 = ldexp(1.0f, ex[c] - max_e);\n"
        "                                L = fma(f0[c], s2, L); dL = fma(f1[c], s2, dL); d2L = fma(f2[c], s2, d2L);\n"
        "                            }\n"
        "                        }\n"
        "                        if (L > 0.0f && isfinite(L)) { float r1 = dL / L; lg = sw * r1; lh = sw * (d2L / L - r1 * r1); }\n"
        "                    }\n"
        "                    if (nidx != 0xFFFFFFFFu && nmax_e > -268435456) {\n"
        "                        float L0 = 0.0f, L1 = 0.0f, L2 = 0.0f;\n"
        "                        for (uint c = 0u; c < C; c++) {\n"
        "                            if (nex[c] > -268435456 && nex[c] - nmax_e > -120) {\n"
        "                                float s2 = ldexp(1.0f, nex[c] - nmax_e);\n"
        "                                L0 = fma(m0[c], s2, L0); L1 = fma(m1[c], s2, L1); L2 = fma(m2[c], s2, L2);\n"
        "                            }\n"
        "                        }\n"
        "                        if (L0 > 0.0f && L1 > 0.0f) d1 = sw * log(L1 / L0);\n"
        "                        if (L0 > 0.0f && L2 > 0.0f) d2 = sw * log(L2 / L0);\n"
        "                    }\n"
        "                }\n"
        "                float sg = simd_sum(lg), sh = simd_sum(lh);\n"
        "                if (tid == 0u) { w_grad[ev] += sg; w_hess[ev] += sh; }\n"
        "                if (nidx != 0xFFFFFFFFu) {\n"
        "                    float s1 = simd_sum(d1), s2 = simd_sum(d2);\n"
        "                    if (tid == 0u) { w_nni[2u * nidx + 0u] += s1; w_nni[2u * nidx + 1u] += s2; }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float sb = simd_sum(my_base);\n"
        "    if (tid == 0u) *w_base = sb;\n"
        "}\n"
        "\n"
        "kernel void phylo_nni_reduce(device const float *w_out [[buffer(0)]],\n"
        "                             device const float *branch_lens [[buffer(1)]],\n"
        "                             device float *grad_out [[buffer(2)]],\n"
        "                             device float *hess_out [[buffer(3)]],\n"
        "                             device float *nni_out [[buffer(4)]],\n"
        "                             device float *nr_state [[buffer(5)]],\n"
        "                             device float *opt_out [[buffer(6)]],\n"
        "                             device PhyloStat *st [[buffer(7)]],\n"
        "                             constant NniP &p [[buffer(8)]],\n"
        "                             uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint E = p.n_branches, n_inner = p.n_taxa - 3u;\n"
        "    const ulong w_stride = (ulong)(2u * E + 2u * n_inner + 1u);\n"
        "    if (gid < E) {\n"
        "        float sg = 0.0f, sh = 0.0f;\n"
        "        for (uint w = 0u; w < p.n_workers; w++) {\n"
        "            sg += w_out[(ulong)w * w_stride + gid];\n"
        "            sh += w_out[(ulong)w * w_stride + E + gid];\n"
        "        }\n"
        "        grad_out[gid] = sg;\n"
        "        hess_out[gid] = sh;\n"
        "        // nr_state layout: [0..E-1] cur_t, [E..2E-1] cur_ll, [2E..3E-1] cur_g, [3E..4E-1] cur_h\n"
        "        float tb = branch_lens[gid];\n"
        "        nr_state[0u * E + gid] = tb;\n"
        "        nr_state[2u * E + gid] = sg;\n"
        "        nr_state[3u * E + gid] = sh;\n"
        "        if (p.has_opt != 0u && p.n_nr_iters == 0u) {\n"
        "            float raw = 0.0f;\n"
        "            if (isfinite(sg) && isfinite(sh) && fabs(sg) > 1e-12f) {\n"
        "                if (sh < -1e-6f) {\n"
        "                    raw = -sg / sh;\n"
        "                    float cap = max(2.0f * tb, 0.5f);\n"
        "                    raw = clamp(raw, -cap, cap);\n"
        "                } else {\n"
        "                    float step_sz = max(0.25f * tb, 1e-3f);\n"
        "                    raw = (sg > 0.0f) ? step_sz : -step_sz;\n"
        "                }\n"
        "            }\n"
        "            opt_out[gid] = clamp(tb + raw, p.tmin, p.tmax);\n"
        "        }\n"
        "    }\n"
        "    if (gid < 2u * n_inner) {\n"
        "        float sn = 0.0f;\n"
        "        for (uint w = 0u; w < p.n_workers; w++) sn += w_out[(ulong)w * w_stride + 2u * E + gid];\n"
        "        nni_out[gid] = sn;\n"
        "    }\n"
        "    if (gid == 0u) {\n"
        "        float sb = 0.0f;\n"
        "        for (uint w = 0u; w < p.n_workers; w++) sb += w_out[(ulong)w * w_stride + 2u * E + 2u * n_inner];\n"
        "        st->total = sb;\n"
        "        for (uint b = 0u; b < E; b++) nr_state[1u * E + b] = sb;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void phylo_nni_nr_build(device const QDecompG *qd [[buffer(0)]],\n"
        "                               device const float *nr_state [[buffer(1)]],\n"
        "                               device const float *rate_cats [[buffer(2)]],\n"
        "                               device float *cand_lens [[buffer(3)]],\n"
        "                               device float *p_cand [[buffer(4)]],\n"
        "                               device float *dp_cand [[buffer(5)]],\n"
        "                               device float *d2p_cand [[buffer(6)]],\n"
        "                               device PhyloStat *st [[buffer(7)]],\n"
        "                               constant NniP &p [[buffer(8)]],\n"
        "                               uint tg_id [[threadgroup_position_in_grid]],\n"
        "                               uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint E = p.n_branches, C = p.n_rates, S = p.n_states, SS = S * S;\n"
        "    const uint total = E * NR_CANDS * C;\n"
        "    if (tg_id >= total) return;\n"
        "    const uint b = tg_id / (NR_CANDS * C);\n"
        "    const uint rem = tg_id % (NR_CANDS * C);\n"
        "    const uint ci = rem / C;\n"
        "    const uint c = rem % C;\n"
        "    const float alphas[6] = {1.0f, 0.5f, 0.25f, 0.0625f, 0.01f, 0.001f};\n"
        "    float tb = nr_state[0u * E + b];\n"
        "    float g = nr_state[2u * E + b];\n"
        "    float h = nr_state[3u * E + b];\n"
        "    float raw = 0.0f;\n"
        "    if (isfinite(g) && isfinite(h) && fabs(g) > 1e-12f) {\n"
        "        if (h < -1e-6f) {\n"
        "            raw = -g / h;\n"
        "            float cap = max(2.0f * tb, 0.5f);\n"
        "            raw = clamp(raw, -cap, cap);\n"
        "        } else {\n"
        "            float step_sz = max(0.25f * tb, 1e-3f);\n"
        "            raw = (g > 0.0f) ? step_sz : -step_sz;\n"
        "        }\n"
        "    }\n"
        "    float target = clamp(tb + raw, p.tmin, p.tmax);\n"
        "    float tc = clamp(tb + alphas[ci] * (target - tb), p.tmin, p.tmax);\n"
        "    if (c == 0u && tid == 0u) cand_lens[b * NR_CANDS + ci] = tc;\n"
        "    float rc = (p.has_rc != 0u) ? rate_cats[c] : 1.0f;\n"
        "    float rt = rc * tc;\n"
        "    const ulong base = ((ulong)(b * NR_CANDS + ci) * (ulong)C + (ulong)c) * (ulong)SS;\n"
        "    if (qd->reversible != 0u) {\n"
        "        threadgroup float e0[20], e1[20], e2[20];\n"
        "        if (tid < S) {\n"
        "            float l = qd->lam[tid], arg = l * rt;\n"
        "            float ek = (arg < -88.0f) ? 0.0f : exp(arg);\n"
        "            e0[tid] = ek; e1[tid] = (rc * l) * ek; e2[tid] = (rc * rc * l * l) * ek;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint idx = tid; idx < SS; idx += 64u) {\n"
        "            uint i = idx / S, j = idx % S;\n"
        "            float s0 = 0.0f, s1 = 0.0f, s2 = 0.0f;\n"
        "            for (uint k = 0u; k < S; k++) {\n"
        "                float vw = qd->V[i * S + k] * qd->W[k * S + j];\n"
        "                s0 = fma(vw, e0[k], s0);\n"
        "                if (p.need_derivs != 0u) { s1 = fma(vw, e1[k], s1); s2 = fma(vw, e2[k], s2); }\n"
        "            }\n"
        "            if (s0 < 0.0f && s0 > -1e-5f) s0 = 0.0f;\n"
        "            if (!isfinite(s0)) set_st(st, ST_NONFINITE);\n"
        "            p_cand[base + idx] = s0;\n"
        "            if (p.need_derivs != 0u) {\n"
        "                if (!isfinite(s1) || !isfinite(s2)) set_st(st, ST_NONFINITE);\n"
        "                dp_cand[base + idx] = s1; d2p_cand[base + idx] = s2;\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    threadgroup float B[400], B2[400], B4[400], B6[400];\n"
        "    threadgroup float U[400], V[400], D[400], N[400], X[400];\n"
        "    if (tid == 0u) {\n"
        "        gpu_pade66_expm(S, qd->Q, rt, B, B2, B4, B6, U, V, D, N, X);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint idx = tid; idx < SS; idx += 64u) {\n"
        "        uint i = idx / S, j = idx % S;\n"
        "        float pv = X[idx];\n"
        "        if (!isfinite(pv)) set_st(st, ST_NONFINITE);\n"
        "        p_cand[base + idx] = pv;\n"
        "        if (p.need_derivs != 0u) {\n"
        "            float s1 = 0.0f, s2 = 0.0f;\n"
        "            for (uint k = 0u; k < S; k++) {\n"
        "                s1 = fma(qd->Q[i * S + k], X[k * S + j], s1);\n"
        "                s2 = fma(qd->Q2[i * S + k], X[k * S + j], s2);\n"
        "            }\n"
        "            s1 *= rc; s2 *= (rc * rc);\n"
        "            if (!isfinite(s1) || !isfinite(s2)) set_st(st, ST_NONFINITE);\n"
        "            dp_cand[base + idx] = s1;\n"
        "            d2p_cand[base + idx] = s2;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void phylo_nni_nr_eval(device const PostOp *ops [[buffer(0)]],\n"
        "                              device const NniTopoG *topo [[buffer(1)]],\n"
        "                              device const uint *topo_arr [[buffer(2)]],\n"
        "                              device const uchar *tip_states [[buffer(3)]],\n"
        "                              device const float *site_weights [[buffer(4)]],\n"
        "                              device const float *pi [[buffer(5)]],\n"
        "                              device const float *rate_weights [[buffer(6)]],\n"
        "                              device const float *p_base [[buffer(7)]],\n"
        "                              device const float *p_cand [[buffer(8)]],\n"
        "                              device const float *dp_cand [[buffer(9)]],\n"
        "                              device const float *d2p_cand [[buffer(10)]],\n"
        "                              device float *clv_ws [[buffer(11)]],\n"
        "                              device int *exp_ws [[buffer(12)]],\n"
        "                              device float *w_cand [[buffer(13)]],\n"
        "                              device PhyloStat *st [[buffer(14)]],\n"
        "                              constant NniP &p [[buffer(15)]],\n"
        "                              uint wid [[threadgroup_position_in_grid]],\n"
        "                              uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (wid >= p.n_workers) return;\n"
        "    const uint S = p.n_states, SS = S * S, C = p.n_rates, E = p.n_branches;\n"
        "    const uint n_taxa = topo->n_taxa, n_int = topo->n_int;\n"
        "    const uint n_nodes = topo->n_nodes, root = topo->root;\n"
        "    const uint Bs = p.sites_per_worker;\n"
        "    const uint ec_cnt = E * NR_CANDS;\n"
        "    const ulong w_stride = (ulong)(3u * ec_cnt);\n"
        "    device float *w_ll = w_cand + (ulong)wid * w_stride;\n"
        "    device float *w_cg = w_ll + ec_cnt;\n"
        "    device float *w_ch = w_cg + ec_cnt;\n"
        "    for (uint i = tid; i < uint(w_stride); i += Bs) w_ll[i] = 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "\n"
        "    device const uint *left_c = topo_arr + 2u * n_nodes;\n"
        "    device const uint *right_c = topo_arr + 3u * n_nodes;\n"
        "    device const uint *edge_up = topo_arr + 4u * n_nodes;\n"
        "    const ulong site_clv = (ulong)n_nodes * (ulong)C * (ulong)S;\n"
        "    const ulong site_exp = (ulong)n_nodes * (ulong)C;\n"
        "    const ulong slot_id = (ulong)wid * (ulong)Bs + (ulong)tid;\n"
        "    device float *down_clv  = clv_ws + (slot_id * 4ull + 0ull) * site_clv;\n"
        "    device float *prop_down = clv_ws + (slot_id * 4ull + 1ull) * site_clv;\n"
        "    device float *up_clv    = clv_ws + (slot_id * 4ull + 2ull) * site_clv;\n"
        "    device float *prop_up   = clv_ws + (slot_id * 4ull + 3ull) * site_clv;\n"
        "    device int *down_exp    = exp_ws + (slot_id * 3ull + 0ull) * site_exp;\n"
        "    device int *up_exp      = exp_ws + (slot_id * 3ull + 1ull) * site_exp;\n"
        "\n"
        "    threadgroup float sh_acc[64];\n"
        "    const uint span = p.s_end - p.s_start;\n"
        "    const uint step_s = p.n_workers * Bs;\n"
        "    float tip_ind[20];\n"
        "    for (uint base_s = wid * Bs; base_s < span; base_s += step_s) {\n"
        "        const uint s_rel = base_s + tid;\n"
        "        const bool active = (s_rel < span);\n"
        "        const uint s = p.s_start + (active ? s_rel : 0u);\n"
        "        const float sw = (active && p.has_sw != 0u) ? site_weights[s] : (active ? 1.0f : 0.0f);\n"
        "        if (active) {\n"
        "            for (uint c = 0u; c < C; c++) {\n"
        "                for (uint tip = 0u; tip < n_taxa; tip++) {\n"
        "                    uchar tv = tip_states[(ulong)tip * (ulong)p.n_sites + (ulong)s];\n"
        "                    uint eu = edge_up[tip];\n"
        "                    device const float *P = p_base + ((ulong)eu * (ulong)C + (ulong)c) * (ulong)SS;\n"
        "                    device float *pd = prop_down + ((ulong)tip * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    if (S == 4u) {\n"
        "                        if (tv == 0u || tv > 15u) tv = 15u;\n"
        "                        for (uint i = 0u; i < 4u; i++) {\n"
        "                            float sv = 0.0f;\n"
        "                            for (uint j = 0u; j < 4u; j++) if ((tv & (1u << j)) != 0u) sv += P[i * 4u + j];\n"
        "                            pd[i] = sv;\n"
        "                        }\n"
        "                    } else {\n"
        "                        if (tv < 20u) for (uint i = 0u; i < 20u; i++) pd[i] = P[i * 20u + tv];\n"
        "                        else for (uint i = 0u; i < 20u; i++) {\n"
        "                            float sv = 0.0f;\n"
        "                            for (uint j = 0u; j < 20u; j++) sv += P[i * 20u + j];\n"
        "                            pd[i] = sv;\n"
        "                        }\n"
        "                    }\n"
        "                    down_exp[(ulong)tip * (ulong)C + (ulong)c] = 0;\n"
        "                }\n"
        "                for (uint k = 0u; k < n_int; k++) {\n"
        "                    PostOp op = ops[k];\n"
        "                    uint u = op.parent, l = op.left, r = op.right;\n"
        "                    device const float *pL = prop_down + ((ulong)l * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device const float *pR = prop_down + ((ulong)r * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device float *du = down_clv + ((ulong)u * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    int eL = down_exp[(ulong)l * (ulong)C + (ulong)c];\n"
        "                    int eR = down_exp[(ulong)r * (ulong)C + (ulong)c];\n"
        "                    int eu_e = (eL <= -268435456 || eR <= -268435456) ? -536870912 : (eL + eR);\n"
        "                    for (uint i = 0u; i < S; i++) du[i] = pL[i] * pR[i];\n"
        "                    nni_rescale_dev(S, du, eu_e, st);\n"
        "                    down_exp[(ulong)u * (ulong)C + (ulong)c] = eu_e;\n"
        "                    if (u != root) {\n"
        "                        uint eu = edge_up[u];\n"
        "                        device const float *P = p_base + ((ulong)eu * (ulong)C + (ulong)c) * (ulong)SS;\n"
        "                        nni_mul_pv_dev(S, P, du, prop_down + ((ulong)u * (ulong)C + (ulong)c) * (ulong)S);\n"
        "                    }\n"
        "                }\n"
        "                uint rL = left_c[root], rR = right_c[root];\n"
        "                for (uint i = 0u; i < S; i++) {\n"
        "                    up_clv[((ulong)rL * (ulong)C + (ulong)c) * (ulong)S + i] =\n"
        "                        prop_down[((ulong)rR * (ulong)C + (ulong)c) * (ulong)S + i];\n"
        "                    up_clv[((ulong)rR * (ulong)C + (ulong)c) * (ulong)S + i] =\n"
        "                        prop_down[((ulong)rL * (ulong)C + (ulong)c) * (ulong)S + i];\n"
        "                }\n"
        "                up_exp[(ulong)rL * (ulong)C + (ulong)c] = down_exp[(ulong)rR * (ulong)C + (ulong)c];\n"
        "                up_exp[(ulong)rR * (ulong)C + (ulong)c] = down_exp[(ulong)rL * (ulong)C + (ulong)c];\n"
        "                for (int k = int(n_int) - 2; k >= 0; k--) {\n"
        "                    uint u = ops[k].parent;\n"
        "                    uint eu = edge_up[u];\n"
        "                    device const float *P = p_base + ((ulong)eu * (ulong)C + (ulong)c) * (ulong)SS;\n"
        "                    device const float *uc = up_clv + ((ulong)u * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device float *pu = prop_up + ((ulong)u * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    nni_mul_pv_dev(S, P, uc, pu);\n"
        "                    int pu_e = up_exp[(ulong)u * (ulong)C + (ulong)c];\n"
        "                    nni_rescale_dev(S, pu, pu_e, st);\n"
        "                    uint cl = left_c[u], cr = right_c[u];\n"
        "                    device const float *pR = prop_down + ((ulong)cr * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device const float *pL = prop_down + ((ulong)cl * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    int eR = down_exp[(ulong)cr * (ulong)C + (ulong)c];\n"
        "                    int eL = down_exp[(ulong)cl * (ulong)C + (ulong)c];\n"
        "                    device float *ul = up_clv + ((ulong)cl * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    device float *ur = up_clv + ((ulong)cr * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                    int ul_e = (pu_e <= -268435456 || eR <= -268435456) ? -536870912 : (pu_e + eR);\n"
        "                    int ur_e = (pu_e <= -268435456 || eL <= -268435456) ? -536870912 : (pu_e + eL);\n"
        "                    for (uint i = 0u; i < S; i++) { ul[i] = pu[i] * pR[i]; ur[i] = pu[i] * pL[i]; }\n"
        "                    nni_rescale_dev(S, ul, ul_e, st);\n"
        "                    nni_rescale_dev(S, ur, ur_e, st);\n"
        "                    up_exp[(ulong)cl * (ulong)C + (ulong)c] = ul_e;\n"
        "                    up_exp[(ulong)cr * (ulong)C + (ulong)c] = ur_e;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        for (uint v = 0u; v < n_nodes; v++) {\n"
        "            if (v == root) continue;\n"
        "            uint ev = edge_up[v];\n"
        "            if (active && v < n_taxa) {\n"
        "                uchar tv = tip_states[(ulong)v * (ulong)p.n_sites + (ulong)s];\n"
        "                if (S == 4u) {\n"
        "                    if (tv == 0u || tv > 15u) tv = 15u;\n"
        "                    for (uint i = 0u; i < 4u; i++) tip_ind[i] = ((tv & (1u << i)) != 0u) ? 1.0f : 0.0f;\n"
        "                } else {\n"
        "                    for (uint i = 0u; i < 20u; i++) tip_ind[i] = (tv < 20u) ? ((i == tv) ? 1.0f : 0.0f) : 1.0f;\n"
        "                }\n"
        "            }\n"
        "            for (uint ci = 0u; ci < NR_CANDS; ci++) {\n"
        "                float lv = 0.0f, lg = 0.0f, lh = 0.0f;\n"
        "                if (active) {\n"
        "                    float f0[16], f1[16], f2[16]; int ex[16]; int max_e = -2147483647;\n"
        "                    ulong cb = ((ulong)ev * NR_CANDS + (ulong)ci) * (ulong)C;\n"
        "                    for (uint c = 0u; c < C; c++) {\n"
        "                        int ue = up_exp[(ulong)v * (ulong)C + (ulong)c];\n"
        "                        int de = (v < n_taxa) ? 0 : down_exp[(ulong)v * (ulong)C + (ulong)c];\n"
        "                        if (ue <= -268435456 || de <= -268435456) { f0[c]=f1[c]=f2[c]=0.0f; ex[c]=-536870912; continue; }\n"
        "                        device const float *uc = up_clv + ((ulong)v * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                        device const float *P = p_cand + (cb + (ulong)c) * (ulong)SS;\n"
        "                        float wc = (p.has_rw != 0u) ? rate_weights[c] : (1.0f / float(C));\n"
        "                        if (v < n_taxa) {\n"
        "                            float u_reg[20]; for (uint i = 0u; i < S; i++) u_reg[i] = uc[i];\n"
        "                            f0[c] = wc * nni_bilinear_reg(S, pi, u_reg, P, tip_ind);\n"
        "                            if (p.need_derivs != 0u) {\n"
        "                                f1[c] = wc * nni_bilinear_reg(S, pi, u_reg, dp_cand + (cb + (ulong)c) * (ulong)SS, tip_ind);\n"
        "                                f2[c] = wc * nni_bilinear_reg(S, pi, u_reg, d2p_cand + (cb + (ulong)c) * (ulong)SS, tip_ind);\n"
        "                            }\n"
        "                        } else {\n"
        "                            device const float *dc = down_clv + ((ulong)v * (ulong)C + (ulong)c) * (ulong)S;\n"
        "                            f0[c] = wc * nni_bilinear_dev(S, pi, uc, P, dc);\n"
        "                            if (p.need_derivs != 0u) {\n"
        "                                f1[c] = wc * nni_bilinear_dev(S, pi, uc, dp_cand + (cb + (ulong)c) * (ulong)SS, dc);\n"
        "                                f2[c] = wc * nni_bilinear_dev(S, pi, uc, d2p_cand + (cb + (ulong)c) * (ulong)SS, dc);\n"
        "                            }\n"
        "                        }\n"
        "                        ex[c] = ue + de;\n"
        "                        if (ex[c] > max_e) max_e = ex[c];\n"
        "                    }\n"
        "                    if (max_e > -268435456) {\n"
        "                        float L = 0.0f, dL = 0.0f, d2L = 0.0f;\n"
        "                        for (uint c = 0u; c < C; c++) {\n"
        "                            if (ex[c] > -268435456 && ex[c] - max_e > -120) {\n"
        "                                float s2 = ldexp(1.0f, ex[c] - max_e);\n"
        "                                L = fma(f0[c], s2, L);\n"
        "                                if (p.need_derivs != 0u) { dL = fma(f1[c], s2, dL); d2L = fma(f2[c], s2, d2L); }\n"
        "                            }\n"
        "                        }\n"
        "                        if (L > 0.0f && isfinite(L)) {\n"
        "                            float em = float(max_e);\n"
        "                            lv = sw * fma(em, LN2_HI, fma(em, LN2_LO, log(L)));\n"
        "                            if (p.need_derivs != 0u) { float r1 = dL / L; lg = sw * r1; lh = sw * (d2L / L - r1 * r1); }\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                uint slot = ev * NR_CANDS + ci;\n"
        "                sh_acc[tid] = lv;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                for (uint stp = Bs >> 1u; stp > 0u; stp >>= 1u) {\n"
        "                    if (tid < stp) sh_acc[tid] += sh_acc[tid + stp];\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "                if (tid == 0u) w_ll[slot] += sh_acc[0];\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (p.need_derivs != 0u) {\n"
        "                    sh_acc[tid] = lg;\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    for (uint stp = Bs >> 1u; stp > 0u; stp >>= 1u) {\n"
        "                        if (tid < stp) sh_acc[tid] += sh_acc[tid + stp];\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    }\n"
        "                    if (tid == 0u) w_cg[slot] += sh_acc[0];\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    sh_acc[tid] = lh;\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    for (uint stp = Bs >> 1u; stp > 0u; stp >>= 1u) {\n"
        "                        if (tid < stp) sh_acc[tid] += sh_acc[tid + stp];\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    }\n"
        "                    if (tid == 0u) w_ch[slot] += sh_acc[0];\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void phylo_nni_nr_pick(device const float *w_cand [[buffer(0)]],\n"
        "                              device const float *cand_lens [[buffer(1)]],\n"
        "                              device float *nr_state [[buffer(2)]],\n"
        "                              device float *opt_out [[buffer(3)]],\n"
        "                              device PhyloStat *st [[buffer(4)]],\n"
        "                              constant NniP &p [[buffer(5)]],\n"
        "                              uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint E = p.n_branches;\n"
        "    if (gid >= E) return;\n"
        "    const uint ec_cnt = E * NR_CANDS;\n"
        "    const ulong w_stride = (ulong)(3u * ec_cnt);\n"
        "    float best_ll = nr_state[1u * E + gid];\n"
        "    int best_ci = -1;\n"
        "    float best_g = 0.0f, best_h = 0.0f;\n"
        "    for (uint ci = 0u; ci < NR_CANDS; ci++) {\n"
        "        uint slot = gid * NR_CANDS + ci;\n"
        "        float sl = 0.0f, sg = 0.0f, sh = 0.0f;\n"
        "        for (uint w = 0u; w < p.n_workers; w++) {\n"
        "            sl += w_cand[(ulong)w * w_stride + slot];\n"
        "            if (p.need_derivs != 0u) {\n"
        "                sg += w_cand[(ulong)w * w_stride + ec_cnt + slot];\n"
        "                sh += w_cand[(ulong)w * w_stride + 2u * ec_cnt + slot];\n"
        "            }\n"
        "        }\n"
        "        if (isfinite(sl) && sl > best_ll) {\n"
        "            best_ll = sl; best_ci = int(ci); best_g = sg; best_h = sh;\n"
        "        }\n"
        "    }\n"
        "    if (best_ci >= 0) {\n"
        "        float tc = cand_lens[gid * NR_CANDS + uint(best_ci)];\n"
        "        nr_state[0u * E + gid] = tc;\n"
        "        nr_state[1u * E + gid] = best_ll;\n"
        "        if (p.need_derivs != 0u) {\n"
        "            nr_state[2u * E + gid] = best_g;\n"
        "            nr_state[3u * E + gid] = best_h;\n"
        "        }\n"
        "    } else if (p.need_derivs != 0u) {\n"
        "        nr_state[2u * E + gid] = 0.0f;\n"
        "    }\n"
        "    opt_out[gid] = nr_state[0u * E + gid];\n"
        "}\n"
        "\n"
        "kernel void phylo_nni_summary(device const float *nni_out [[buffer(0)]],\n"
        "                              device PhyloStat *st [[buffer(1)]],\n"
        "                              device uint *sum_out [[buffer(2)]],\n"
        "                              constant NniP &p [[buffer(3)]],\n"
        "                              constant uint &has_sum [[buffer(4)]],\n"
        "                              uint tid [[thread_position_in_threadgroup]]) {\n"
        "    const uint nm = 2u * (p.n_taxa - 3u);\n"
        "    PhyloSsq acc = {0.0f, 0.0f};\n"
        "    float pk = 0.0f;\n"
        "    uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    if (sf == 0u) {\n"
        "        for (uint i = tid; i < nm; i += 256u) {\n"
        "            float v = nni_out[i];\n"
        "            if (isfinite(v)) { acc = ssq_add(acc, v); pk = max(pk, fabs(v)); }\n"
        "        }\n"
        "    }\n"
        "    threadgroup PhyloSsq sh_s[256];\n"
        "    threadgroup float sh_p[256];\n"
        "    sh_s[tid] = acc; sh_p[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "            sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->ssq = sh_s[0];\n"
        "        st->peak = sh_p[0];\n"
        "        float rms = (nm > 0u && sh_s[0].sc > 0.0f)\n"
        "            ? (sh_s[0].sc * sqrt(sh_s[0].ss / float(nm))) : 0.0f;\n"
        "        if (has_sum != 0u) {\n"
        "            write_summary_words(sum_out, sf, st->total, rms, sh_p[0],\n"
        "                                p.s_end - p.s_start, nm);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Op 4: Bit-Packed Pairwise DNA Evolutionary Distance Matrix ----\n"
        "kernel void phylo_dist_unpack4(device const uint *src4 [[buffer(0)]],\n"
        "                               device uint *dst_planar [[buffer(1)]],\n"
        "                               constant DistP &p [[buffer(2)]],\n"
        "                               uint2 gid [[thread_position_in_grid]]) {\n"
        "    const uint w = gid.x, t = gid.y;\n"
        "    if (t >= p.n_taxa || w >= p.nw) return;\n"
        "    const uint nw4 = (p.n_sites + 7u) / 8u;\n"
        "    device const uint *srow = src4 + (ulong)t * (ulong)nw4;\n"
        "    uint hi = 0u, lo = 0u, va = 0u;\n"
        "    uint base = w * 32u;\n"
        "    uint lim = min(32u, p.n_sites - base);\n"
        "    for (uint b = 0u; b < lim; b++) {\n"
        "        uint site = base + b;\n"
        "        uint nib = (srow[site >> 3] >> (4u * (site & 7u))) & 0xFu;\n"
        "        uint bit = 1u << b;\n"
        "        if (nib == 1u) { va |= bit; }\n"
        "        else if (nib == 4u) { lo |= bit; va |= bit; }\n"
        "        else if (nib == 2u) { hi |= bit; va |= bit; }\n"
        "        else if (nib == 8u) { hi |= bit; lo |= bit; va |= bit; }\n"
        "    }\n"
        "    ulong dbase = (ulong)t * 3ull * (ulong)p.nw;\n"
        "    dst_planar[dbase + w] = hi;\n"
        "    dst_planar[dbase + (ulong)p.nw + w] = lo;\n"
        "    dst_planar[dbase + 2ull * (ulong)p.nw + w] = va;\n"
        "}\n"
        "\n"
        "static inline float gpu_dna_dist(uint cv, uint cts, uint ctv, uint model,\n"
        "                                 float max_dist) {\n"
        "    if (cv == 0u) return max_dist;\n"
        "    if (model == 0u) return min(float(cts + ctv) / float(cv), max_dist);\n"
        "    if (model == 1u) {\n"
        "        // Exact integer numerator eliminates float32 cancellation near saturation.\n"
        "        long num = 3l * long(cv) - 4l * long(cts + ctv);\n"
        "        if (num <= 0l) return max_dist;\n"
        "        float a = float(num) / float(3.0f * float(cv));\n"
        "        if (!(a > 1e-7f)) return max_dist;\n"
        "        float d = -0.75f * log(a);\n"
        "        return (!isfinite(d) || d > max_dist) ? max_dist : max(d, 0.0f);\n"
        "    }\n"
        "    long na = long(cv) - 2l * long(cts) - long(ctv);\n"
        "    long nb = long(cv) - 2l * long(ctv);\n"
        "    if (na <= 0l || nb <= 0l) return max_dist;\n"
        "    float a = float(na) / float(cv);\n"
        "    float b = float(nb) / float(cv);\n"
        "    if (!(a > 1e-7f) || !(b > 1e-7f)) return max_dist;\n"
        "    float d = -0.5f * log(a) - 0.25f * log(b);\n"
        "    return (!isfinite(d) || d > max_dist) ? max_dist : max(d, 0.0f);\n"
        "}\n"
        "\n"
        "// 64x64 tile per 16x16 threadgroup (4x4 pairs/thread), K_TILE=8 words (12 KiB SRAM)\n"
        "kernel void phylo_dist_tiled(device const uint *planar [[buffer(0)]],\n"
        "                             device float *dist_out [[buffer(1)]],\n"
        "                             constant DistP &p [[buffer(2)]],\n"
        "                             uint2 tg_pos [[threadgroup_position_in_grid]],\n"
        "                             uint2 lpos [[thread_position_in_threadgroup]]) {\n"
        "    const uint bi = tg_pos.y;\n"
        "    const uint bj = tg_pos.x;\n"
        "    const uint row0 = p.r_start + bi * 64u;\n"
        "    const uint col0 = bj * 64u;\n"
        "    if (row0 >= p.r_end || col0 >= p.n_taxa) return;\n"
        "    if (col0 + 63u < row0) return; // strictly below diagonal\n"
        "\n"
        "    const uint tid = lpos.y * 16u + lpos.x;\n"
        "    const uint nw = p.nw;\n"
        "    const ulong stride = 3ull * (ulong)nw;\n"
        "\n"
        "    threadgroup uint sh_rhi[64 * 8], sh_rlo[64 * 8], sh_rva[64 * 8];\n"
        "    threadgroup uint sh_chi[64 * 8], sh_clo[64 * 8], sh_cva[64 * 8];\n"
        "\n"
        "    uint cv[4][4], cts[4][4], ctv[4][4];\n"
        "    for (uint a = 0u; a < 4u; a++) {\n"
        "        for (uint b = 0u; b < 4u; b++) {\n"
        "            cv[a][b] = 0u; cts[a][b] = 0u; ctv[a][b] = 0u;\n"
        "        }\n"
        "    }\n"
        "    for (uint k0 = 0u; k0 < nw; k0 += 8u) {\n"
        "        // Cooperative load of 64 * 8 = 512 words (2 words/thread across 256 threads)\n"
        "        for (uint idx = tid; idx < 512u; idx += 256u) {\n"
        "            uint lr = idx >> 3;\n"
        "            uint kw = idx & 7u;\n"
        "            uint w = k0 + kw;\n"
        "            uint r_id = row0 + lr;\n"
        "            uint c_id = col0 + lr;\n"
        "            uint tm = (w + 1u == nw) ? p.tail_mask : 0xFFFFFFFFu;\n"
        "            if (r_id < p.r_end && w < nw) {\n"
        "                ulong rb = (ulong)r_id * stride;\n"
        "                sh_rhi[idx] = planar[rb + w];\n"
        "                sh_rlo[idx] = planar[rb + nw + w];\n"
        "                sh_rva[idx] = planar[rb + 2ull * nw + w] & tm;\n"
        "            } else {\n"
        "                sh_rhi[idx] = 0u; sh_rlo[idx] = 0u; sh_rva[idx] = 0u;\n"
        "            }\n"
        "            if (c_id < p.n_taxa && w < nw) {\n"
        "                ulong cb = (ulong)c_id * stride;\n"
        "                sh_chi[idx] = planar[cb + w];\n"
        "                sh_clo[idx] = planar[cb + nw + w];\n"
        "                sh_cva[idx] = planar[cb + 2ull * nw + w] & tm;\n"
        "            } else {\n"
        "                sh_chi[idx] = 0u; sh_clo[idx] = 0u; sh_cva[idx] = 0u;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint klim = min(8u, nw - k0);\n"
        "        uint ra0 = lpos.y * 4u, cb0 = lpos.x * 4u;\n"
        "        for (uint kw = 0u; kw < klim; kw++) {\n"
        "            uint rh[4], rl[4], rv[4], ch[4], cl[4], cva[4];\n"
        "            for (uint a = 0u; a < 4u; a++) {\n"
        "                uint idx = ((ra0 + a) << 3) + kw;\n"
        "                rh[a] = sh_rhi[idx]; rl[a] = sh_rlo[idx]; rv[a] = sh_rva[idx];\n"
        "            }\n"
        "            for (uint b = 0u; b < 4u; b++) {\n"
        "                uint idx = ((cb0 + b) << 3) + kw;\n"
        "                ch[b] = sh_chi[idx]; cl[b] = sh_clo[idx]; cva[b] = sh_cva[idx];\n"
        "            }\n"
        "            for (uint a = 0u; a < 4u; a++) {\n"
        "                for (uint b = 0u; b < 4u; b++) {\n"
        "                    uint v = rv[a] & cva[b];\n"
        "                    uint tv = (rh[a] ^ ch[b]) & v;\n"
        "                    uint ts = (rl[a] ^ cl[b]) & (v & ~tv);\n"
        "                    cv[a][b] += popcount(v);\n"
        "                    ctv[a][b] += popcount(tv);\n"
        "                    cts[a][b] += popcount(ts);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    const uint N = p.n_taxa;\n"
        "    for (uint a = 0u; a < 4u; a++) {\n"
        "        uint i = row0 + lpos.y * 4u + a;\n"
        "        if (i >= p.r_end) continue;\n"
        "        for (uint b = 0u; b < 4u; b++) {\n"
        "            uint j = col0 + lpos.x * 4u + b;\n"
        "            if (j >= N || j < i) continue;\n"
        "            float d = (i == j) ? 0.0f\n"
        "                : gpu_dna_dist(cv[a][b], cts[a][b], ctv[a][b], p.model, p.max_dist);\n"
        "            dist_out[(ulong)i * (ulong)N + (ulong)j] = d;\n"
        "            if (j > i && j < p.r_end) dist_out[(ulong)j * (ulong)N + (ulong)i] = d;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void phylo_dist_red_p1(device const float *dist_out [[buffer(0)]],\n"
        "                              device float4 *blk [[buffer(1)]],\n"
        "                              constant DistP &p [[buffer(2)]],\n"
        "                              uint tg_id [[threadgroup_position_in_grid]],\n"
        "                              uint tid [[thread_position_in_threadgroup]]) {\n"
        "    const ulong base = (ulong)p.r_start * (ulong)p.n_taxa;\n"
        "    const ulong cnt = (ulong)(p.r_end - p.r_start) * (ulong)p.n_taxa;\n"
        "    const ulong stride = (ulong)p.n_blocks * 256ull;\n"
        "    PhyloSsq acc = {0.0f, 0.0f};\n"
        "    float pk = 0.0f;\n"
        "    for (ulong i = (ulong)tg_id * 256ull + tid; i < cnt; i += stride) {\n"
        "        float v = dist_out[base + i];\n"
        "        if (isfinite(v)) { acc = ssq_add(acc, v); pk = max(pk, fabs(v)); }\n"
        "    }\n"
        "    threadgroup PhyloSsq sh_s[256];\n"
        "    threadgroup float sh_p[256];\n"
        "    sh_s[tid] = acc; sh_p[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "            sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) blk[tg_id] = float4(sh_s[0].sc, sh_s[0].ss, sh_p[0], 0.0f);\n"
        "}\n"
        "\n"
        "kernel void phylo_dist_red_p2(device const float4 *blk [[buffer(0)]],\n"
        "                              device PhyloStat *st [[buffer(1)]],\n"
        "                              device uint *sum_out [[buffer(2)]],\n"
        "                              constant DistP &p [[buffer(3)]],\n"
        "                              constant uint &has_sum [[buffer(4)]],\n"
        "                              uint tid [[thread_position_in_threadgroup]]) {\n"
        "    PhyloSsq acc = {0.0f, 0.0f};\n"
        "    float pk = 0.0f;\n"
        "    for (uint i = tid; i < p.n_blocks; i += 256u) {\n"
        "        float4 b = blk[i];\n"
        "        acc = ssq_merge(acc, PhyloSsq{b.x, b.y});\n"
        "        pk = max(pk, b.z);\n"
        "    }\n"
        "    threadgroup PhyloSsq sh_s[256];\n"
        "    threadgroup float sh_p[256];\n"
        "    sh_s[tid] = acc; sh_p[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "            sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "        st->ssq = sh_s[0];\n"
        "        st->peak = sh_p[0];\n"
        "        ulong cnt = (ulong)(p.r_end - p.r_start) * (ulong)p.n_taxa;\n"
        "        float rms = (cnt > 0ull && sh_s[0].sc > 0.0f)\n"
        "            ? (sh_s[0].sc * sqrt(sh_s[0].ss / float(cnt))) : 0.0f;\n"
        "        if (has_sum != 0u) {\n"
        "            write_summary_words(sum_out, sf, rms, sh_p[0], 0.0f,\n"
        "                                p.r_end - p.r_start, 0u);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Runtime-Compiled Metal Shading Language Source (MTLMathModeSafe)
// Part 3: Op 5 (Exact Single-CB NJ / UPGMA) & Op 6 (Wright-Fisher Simulator)
// ---------------------------------------------------------------------------

static NSString *phylo_metal_source_part3(void)
{
    static const char src[] =
        "// ---- Op 5: Single-CB Exact Saitou-Nei Neighbor-Joining & UPGMA ----\n"
        "static inline bool nj_better(NjCandG a, NjCandG b) {\n"
        "    if (a.val < b.val) return true;\n"
        "    if (a.val > b.val) return false;\n"
        "    if (a.ca < b.ca) return true;\n"
        "    if (a.ca > b.ca) return false;\n"
        "    return a.cb < b.cb;\n"
        "}\n"
        "\n"
        "kernel void phylo_nj_init(device const float *dist_in [[buffer(0)]],\n"
        "                          device float *D [[buffer(1)]],\n"
        "                          device uint *cid [[buffer(2)]],\n"
        "                          device uint *csize [[buffer(3)]],\n"
        "                          device float *cheight [[buffer(4)]],\n"
        "                          device PhyloStat *st [[buffer(5)]],\n"
        "                          constant NjP &p [[buffer(6)]],\n"
        "                          uint2 gid [[thread_position_in_grid]]) {\n"
        "    uint j = gid.x, i = gid.y;\n"
        "    if (i >= p.N || j >= p.stride) return;\n"
        "    if (j == 0u) { cid[i] = i; csize[i] = 1u; cheight[i] = 0.0f; }\n"
        "    if (j >= p.N) { D[(ulong)i * (ulong)p.stride + j] = 0.0f; return; }\n"
        "    float v1 = dist_in[(ulong)i * (ulong)p.N + j];\n"
        "    float v2 = dist_in[(ulong)j * (ulong)p.N + i];\n"
        "    uint lf = 0u;\n"
        "    if (!isfinite(v1) || !isfinite(v2)) lf |= ST_NONFINITE;\n"
        "    else if (v1 < 0.0f || v2 < 0.0f) lf |= ST_RANGE;\n"
        "    else if (i == j && fabs(v1) > 1e-5f) lf |= ST_RANGE;\n"
        "    if (lf != 0u) set_st(st, lf);\n"
        "    D[(ulong)i * (ulong)p.stride + j] = (i == j) ? 0.0f : (0.5f * v1 + 0.5f * v2);\n"
        "}\n"
        "\n"
        "kernel void phylo_nj_rowsum(device const float *D [[buffer(0)]],\n"
        "                            device float *r [[buffer(1)]],\n"
        "                            device PhyloStat *st [[buffer(2)]],\n"
        "                            constant NjP &p [[buffer(3)]],\n"
        "                            uint tg_id [[threadgroup_position_in_grid]],\n"
        "                            uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (tg_id >= p.n) return;\n"
        "    device const float *row = D + (ulong)tg_id * (ulong)p.stride;\n"
        "    float acc = 0.0f;\n"
        "    for (uint j = tid; j < p.n; j += 256u) acc += row[j];\n"
        "    threadgroup float sh[256];\n"
        "    sh[tid] = acc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) sh[tid] += sh[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (p.is_upgma == 0u && !isfinite(sh[0])) { set_st(st, ST_RANGE); return; }\n"
        "        r[tg_id] = sh[0];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void phylo_nj_qmin_p1(device const float *D [[buffer(0)]],\n"
        "                             device const float *r [[buffer(1)]],\n"
        "                             device const uint *cid [[buffer(2)]],\n"
        "                             device NjCandG *blk_out [[buffer(3)]],\n"
        "                             device PhyloStat *st [[buffer(4)]],\n"
        "                             constant NjP &p [[buffer(5)]],\n"
        "                             uint tg_id [[threadgroup_position_in_grid]],\n"
        "                             uint tid [[thread_position_in_threadgroup]]) {\n"
        "    NjCandG best = {INFINITY, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u};\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) == 0u) {\n"
        "        const uint n = p.n, stride = p.stride;\n"
        "        const uint half_n = n >> 1u;\n"
        "        const float fn2 = float(n - 2u);\n"
        "        for (uint pair_i = tg_id; pair_i < half_n; pair_i += p.n_blocks) {\n"
        "            uint rows[2] = {pair_i, n - 1u - pair_i};\n"
        "            for (uint ri = 0u; ri < 2u; ri++) {\n"
        "                uint row = rows[ri];\n"
        "                if (row == 0u) continue;\n"
        "                device const float *Dr = D + (ulong)row * (ulong)stride;\n"
        "                float r_row = (p.is_upgma != 0u) ? 0.0f : r[row];\n"
        "                uint cid_row = cid[row];\n"
        "                for (uint col = tid; col < row; col += 256u) {\n"
        "                    float q = (p.is_upgma != 0u) ? Dr[col] : (fma(fn2, Dr[col], -r_row) - r[col]);\n"
        "                    if (q <= best.val) {\n"
        "                        uint c_col = cid[col];\n"
        "                        uint ca = min(c_col, cid_row);\n"
        "                        uint cb = max(c_col, cid_row);\n"
        "                        NjCandG cur = {q, col, row, ca, cb, 0u};\n"
        "                        if (nj_better(cur, best)) best = cur;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if ((n & 1u) != 0u && tg_id == 0u) {\n"
        "            uint row = half_n;\n"
        "            device const float *Dr = D + (ulong)row * (ulong)stride;\n"
        "            float r_row = (p.is_upgma != 0u) ? 0.0f : r[row];\n"
        "            uint cid_row = cid[row];\n"
        "            for (uint col = tid; col < row; col += 256u) {\n"
        "                float q = (p.is_upgma != 0u) ? Dr[col] : (fma(fn2, Dr[col], -r_row) - r[col]);\n"
        "                if (q <= best.val) {\n"
        "                    uint c_col = cid[col];\n"
        "                    NjCandG cur = {q, col, row, min(c_col, cid_row), max(c_col, cid_row), 0u};\n"
        "                    if (nj_better(cur, best)) best = cur;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup NjCandG sh[256];\n"
        "    sh[tid] = best;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s && nj_better(sh[tid + s], sh[tid])) sh[tid] = sh[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) blk_out[tg_id] = sh[0];\n"
        "}\n"
        "\n"
        "kernel void phylo_nj_reduce_update(device const NjCandG *blk_in [[buffer(0)]],\n"
        "                                   device float *D [[buffer(1)]],\n"
        "                                   device float *r [[buffer(2)]],\n"
        "                                   device uint *cid [[buffer(3)]],\n"
        "                                   device uint *csize [[buffer(4)]],\n"
        "                                   device float *cheight [[buffer(5)]],\n"
        "                                   device float *tmp_new [[buffer(6)]],\n"
        "                                   device float *tmp_last [[buffer(7)]],\n"
        "                                   device NjMerge *merges [[buffer(8)]],\n"
        "                                   device PhyloStat *st [[buffer(9)]],\n"
        "                                   constant NjP &p [[buffer(10)]],\n"
        "                                   uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    NjCandG best = {INFINITY, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u};\n"
        "    for (uint i = tid; i < p.n_blocks; i += 256u) {\n"
        "        NjCandG c = blk_in[i];\n"
        "        if (nj_better(c, best)) best = c;\n"
        "    }\n"
        "    threadgroup NjCandG sh[256];\n"
        "    sh[tid] = best;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s && nj_better(sh[tid + s], sh[tid])) sh[tid] = sh[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    threadgroup uint sh_meta[6]; // lo, hi, s_lo, s_hi, new_id, last\n"
        "    threadgroup float sh_f[2];   // dij, h_new\n"
        "    if (tid == 0u) {\n"
        "        if (sh[0].i >= p.n || sh[0].j >= p.n || sh[0].i == sh[0].j || !isfinite(sh[0].val)) {\n"
        "            set_st(st, ST_RANGE);\n"
        "            sh_meta[0] = 0xFFFFFFFFu;\n"
        "        } else {\n"
        "            uint lo = min(sh[0].i, sh[0].j);\n"
        "            uint hi = max(sh[0].i, sh[0].j);\n"
        "            float dij = D[(ulong)lo * (ulong)p.stride + hi];\n"
        "            float len_lo, len_hi, h_new = dij;\n"
        "            if (p.is_upgma == 0u) {\n"
        "                float delta = (r[lo] - r[hi]) / float(p.n - 2u);\n"
        "                len_lo = 0.5f * dij + 0.5f * delta;\n"
        "                len_hi = dij - len_lo;\n"
        "                if (p.clamp_neg != 0u) { len_lo = max(len_lo, 0.0f); len_hi = max(len_hi, 0.0f); }\n"
        "            } else {\n"
        "                h_new = 0.5f * dij;\n"
        "                len_lo = max(h_new - cheight[lo], 0.0f);\n"
        "                len_hi = max(h_new - cheight[hi], 0.0f);\n"
        "            }\n"
        "            if (!isfinite(len_lo) || !isfinite(len_hi) || !isfinite(h_new)) {\n"
        "                set_st(st, ST_RANGE);\n"
        "                sh_meta[0] = 0xFFFFFFFFu;\n"
        "            } else {\n"
        "                uint new_id = p.N + p.step;\n"
        "                NjMerge m;\n"
        "                m.parent = new_id;\n"
        "                if (cid[lo] < cid[hi]) {\n"
        "                    m.left = cid[lo]; m.right = cid[hi];\n"
        "                    m.left_len = len_lo; m.right_len = len_hi;\n"
        "                } else {\n"
        "                    m.left = cid[hi]; m.right = cid[lo];\n"
        "                    m.left_len = len_hi; m.right_len = len_lo;\n"
        "                }\n"
        "                m.height = h_new;\n"
        "                merges[p.step] = m;\n"
        "                sh_meta[0] = lo; sh_meta[1] = hi;\n"
        "                sh_meta[2] = csize[lo]; sh_meta[3] = csize[hi];\n"
        "                sh_meta[4] = new_id; sh_meta[5] = p.n - 1u;\n"
        "                sh_f[0] = dij; sh_f[1] = h_new;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    const uint lo = sh_meta[0];\n"
        "    if (lo == 0xFFFFFFFFu) return;\n"
        "    const uint hi = sh_meta[1];\n"
        "    const uint s_lo = sh_meta[2], s_hi = sh_meta[3];\n"
        "    const uint new_id = sh_meta[4], last = sh_meta[5];\n"
        "    const float dij = sh_f[0], h_new = sh_f[1];\n"
        "    const uint stride = p.stride;\n"
        "    const float w_lo = float(s_lo) / float(s_lo + s_hi);\n"
        "    const float w_hi = float(s_hi) / float(s_lo + s_hi);\n"
        "    float rsum_part = 0.0f;\n"
        "    for (uint k = tid; k < p.n; k += 256u) {\n"
        "        float d_lo_k = D[(ulong)lo * (ulong)stride + k];\n"
        "        float d_hi_k = D[(ulong)hi * (ulong)stride + k];\n"
        "        float d_uk = 0.0f;\n"
        "        if (k != lo && k != hi) {\n"
        "            if (p.is_upgma == 0u) {\n"
        "                d_uk = 0.5f * d_lo_k + 0.5f * d_hi_k - 0.5f * dij;\n"
        "                float rk = r[k] - d_lo_k - d_hi_k + d_uk;\n"
        "                if (!isfinite(rk)) set_st(st, ST_RANGE);\n"
        "                r[k] = rk;\n"
        "            } else {\n"
        "                d_uk = w_lo * d_lo_k + w_hi * d_hi_k;\n"
        "            }\n"
        "            if (!isfinite(d_uk)) set_st(st, ST_RANGE);\n"
        "            rsum_part += d_uk;\n"
        "        }\n"
        "        tmp_new[k] = d_uk;\n"
        "        tmp_last[k] = (hi != last) ? D[(ulong)last * (ulong)stride + k] : 0.0f;\n"
        "    }\n"
        "    threadgroup float sh_rs[256];\n"
        "    sh_rs[tid] = rsum_part;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) sh_rs[tid] += sh_rs[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    // Scatter new row/col lo, then move row/col last -> hi cleanly\n"
        "    for (uint k = tid; k < p.n; k += 256u) {\n"
        "        float v = (k == lo) ? 0.0f : tmp_new[k];\n"
        "        D[(ulong)lo * (ulong)stride + k] = v;\n"
        "        D[(ulong)k * (ulong)stride + lo] = v;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device);\n"
        "    if (hi != last) {\n"
        "        float d_lo_last = tmp_new[last];\n"
        "        for (uint k = tid; k < last; k += 256u) {\n"
        "            float v = (k == hi) ? 0.0f : ((k == lo) ? d_lo_last : tmp_last[k]);\n"
        "            D[(ulong)hi * (ulong)stride + k] = v;\n"
        "            D[(ulong)k * (ulong)stride + hi] = v;\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        cid[lo] = new_id;\n"
        "        csize[lo] = s_lo + s_hi;\n"
        "        cheight[lo] = (p.is_upgma != 0u) ? h_new : 0.0f;\n"
        "        if (p.is_upgma == 0u && !isfinite(sh_rs[0])) set_st(st, ST_RANGE);\n"
        "        r[lo] = sh_rs[0];\n"
        "        if (hi != last) {\n"
        "            cid[hi] = cid[last];\n"
        "            csize[hi] = csize[last];\n"
        "            cheight[hi] = cheight[last];\n"
        "            r[hi] = r[last];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float tri_get(threadgroup const float *T, uint a, uint b) {\n"
        "    if (a == b) return 0.0f;\n"
        "    uint hi = max(a, b), lo = min(a, b);\n"
        "    return T[((hi * (hi - 1u)) >> 1u) + lo];\n"
        "}\n"
        "static inline void tri_set(threadgroup float *T, uint a, uint b, float v) {\n"
        "    if (a == b) return;\n"
        "    uint hi = max(a, b), lo = min(a, b);\n"
        "    T[((hi * (hi - 1u)) >> 1u) + lo] = v;\n"
        "}\n"
        "// Finishes n <= 120 active clusters down to n = 2 100% inside TG SRAM (1 dispatch!)\n"
        "// Packed lower triangle: 120*119/2 = 7140 floats (28.56 KiB) + 3.0 KiB metadata <= 32 KiB.\n"
        "kernel void phylo_nj_finish_tg(device float *D [[buffer(0)]],\n"
        "                               device float *r_dev [[buffer(1)]],\n"
        "                               device uint *cid_dev [[buffer(2)]],\n"
        "                               device uint *csize_dev [[buffer(3)]],\n"
        "                               device float *cheight_dev [[buffer(4)]],\n"
        "                               device NjMerge *merges [[buffer(5)]],\n"
        "                               device PhyloStat *st [[buffer(6)]],\n"
        "                               constant NjP &p [[buffer(7)]],\n"
        "                               uint tid [[thread_position_in_threadgroup]],\n"
        "                               uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "                               uint sg_tid [[thread_index_in_simdgroup]]) {\n"
        "    (void)r_dev;\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    threadgroup float sm_tri[7140];\n"
        "    threadgroup float sm_r[120], sm_h[120], sm_tmp[120], sm_last[120];\n"
        "    threadgroup uint sm_cid[120], sm_sz[120];\n"
        "    threadgroup NjCandG sh_sg[8];\n"
        "    threadgroup uint sh_meta[5];\n"
        "    threadgroup float sh_f[2];\n"
        "\n"
        "    uint n = p.n;\n"
        "    uint step = p.step;\n"
        "    const uint stride = p.stride;\n"
        "    uint total_tri = (n * (n - 1u)) >> 1u;\n"
        "    for (uint idx = tid; idx < total_tri; idx += 256u) {\n"
        "        uint row = uint(floor(0.5f * (1.0f + sqrt(fma(8.0f, float(idx), 1.0f)))));\n"
        "        while (((row * (row - 1u)) >> 1u) > idx) row--;\n"
        "        while ((((row + 1u) * row) >> 1u) <= idx) row++;\n"
        "        uint col = idx - ((row * (row - 1u)) >> 1u);\n"
        "        sm_tri[idx] = D[(ulong)row * (ulong)stride + col];\n"
        "    }\n"
        "    if (tid < n) {\n"
        "        sm_cid[tid] = cid_dev[tid];\n"
        "        sm_sz[tid] = csize_dev[tid];\n"
        "        sm_h[tid] = cheight_dev[tid];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    while (n >= 3u) {\n"
        "        if (p.is_upgma == 0u && tid < n) {\n"
        "            float rs = 0.0f;\n"
        "            for (uint j = 0u; j < n; j++) rs += tri_get(sm_tri, tid, j);\n"
        "            if (!isfinite(rs)) set_st(st, ST_RANGE);\n"
        "            sm_r[tid] = rs;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "        NjCandG best = {INFINITY, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0xFFFFFFFFu, 0u};\n"
        "        float fn2 = float(n - 2u);\n"
        "        uint total_p = (n * (n - 1u)) >> 1u;\n"
        "        for (uint idx = tid; idx < total_p; idx += 256u) {\n"
        "            uint row = uint(floor(0.5f * (1.0f + sqrt(fma(8.0f, float(idx), 1.0f)))));\n"
        "            while (((row * (row - 1u)) >> 1u) > idx) row--;\n"
        "            while ((((row + 1u) * row) >> 1u) <= idx) row++;\n"
        "            uint col = idx - ((row * (row - 1u)) >> 1u);\n"
        "            float d = sm_tri[idx];\n"
        "            float q;\n"
        "            if (p.is_upgma != 0u) {\n"
        "                q = d;\n"
        "            } else if (n == 3u) {\n"
        "                q = 0.0f;\n"
        "            } else if (n == 4u) {\n"
        "                uint oa = (col != 0u && row != 0u) ? 0u : ((col != 1u && row != 1u) ? 1u : 2u);\n"
        "                uint ob = 6u - col - row - oa;\n"
        "                q = 0.5f * d + 0.5f * tri_get(sm_tri, oa, ob);\n"
        "            } else {\n"
        "                q = fma(fn2, d, -sm_r[row]) - sm_r[col];\n"
        "            }\n"
        "            if (q <= best.val) {\n"
        "                uint ca = min(sm_cid[col], sm_cid[row]);\n"
        "                uint cb = max(sm_cid[col], sm_cid[row]);\n"
        "                NjCandG cur = {q, col, row, ca, cb, 0u};\n"
        "                if (nj_better(cur, best)) best = cur;\n"
        "            }\n"
        "        }\n"
        "        // Simdgroup-level exact tie-breaking reduction (1 TG barrier instead of 8!)\n"
        "        for (uint off = 16u; off > 0u; off >>= 1u) {\n"
        "            NjCandG o;\n"
        "            o.val = simd_shuffle_down(best.val, off);\n"
        "            o.i   = simd_shuffle_down(best.i, off);\n"
        "            o.j   = simd_shuffle_down(best.j, off);\n"
        "            o.ca  = simd_shuffle_down(best.ca, off);\n"
        "            o.cb  = simd_shuffle_down(best.cb, off);\n"
        "            o.pad0 = 0u;\n"
        "            if (nj_better(o, best)) best = o;\n"
        "        }\n"
        "        if (sg_tid == 0u) sh_sg[sg_id] = best;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            NjCandG gbest = sh_sg[0];\n"
        "            for (uint s = 1u; s < 8u; s++) {\n"
        "                if (nj_better(sh_sg[s], gbest)) gbest = sh_sg[s];\n"
        "            }\n"
        "            if (gbest.i >= n || gbest.j >= n || gbest.i == gbest.j || !isfinite(gbest.val)) {\n"
        "                set_st(st, ST_RANGE);\n"
        "                sh_meta[0] = 0xFFFFFFFFu;\n"
        "            } else {\n"
        "                uint lo = min(gbest.i, gbest.j);\n"
        "                uint hi = max(gbest.i, gbest.j);\n"
        "                float dij = tri_get(sm_tri, lo, hi);\n"
        "                float len_lo, len_hi, h_new = dij;\n"
        "                if (p.is_upgma == 0u) {\n"
        "                    float delta = (sm_r[lo] - sm_r[hi]) / fn2;\n"
        "                    len_lo = 0.5f * dij + 0.5f * delta;\n"
        "                    len_hi = dij - len_lo;\n"
        "                    if (p.clamp_neg != 0u) { len_lo = max(len_lo, 0.0f); len_hi = max(len_hi, 0.0f); }\n"
        "                } else {\n"
        "                    h_new = 0.5f * dij;\n"
        "                    len_lo = max(h_new - sm_h[lo], 0.0f);\n"
        "                    len_hi = max(h_new - sm_h[hi], 0.0f);\n"
        "                }\n"
        "                if (!isfinite(len_lo) || !isfinite(len_hi) || !isfinite(h_new)) {\n"
        "                    set_st(st, ST_RANGE);\n"
        "                    sh_meta[0] = 0xFFFFFFFFu;\n"
        "                } else {\n"
        "                    uint new_id = p.N + step;\n"
        "                    NjMerge m;\n"
        "                    m.parent = new_id;\n"
        "                    if (sm_cid[lo] < sm_cid[hi]) {\n"
        "                        m.left = sm_cid[lo]; m.right = sm_cid[hi];\n"
        "                        m.left_len = len_lo; m.right_len = len_hi;\n"
        "                    } else {\n"
        "                        m.left = sm_cid[hi]; m.right = sm_cid[lo];\n"
        "                        m.left_len = len_hi; m.right_len = len_lo;\n"
        "                    }\n"
        "                    m.height = h_new;\n"
        "                    merges[step] = m;\n"
        "                    sh_meta[0] = lo; sh_meta[1] = hi;\n"
        "                    sh_meta[2] = sm_sz[lo]; sh_meta[3] = sm_sz[hi];\n"
        "                    sh_meta[4] = new_id;\n"
        "                    sh_f[0] = dij; sh_f[1] = h_new;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint lo = sh_meta[0];\n"
        "        if (lo == 0xFFFFFFFFu) return;\n"
        "        uint hi = sh_meta[1], s_lo = sh_meta[2], s_hi = sh_meta[3], new_id = sh_meta[4];\n"
        "        float dij = sh_f[0], h_new = sh_f[1];\n"
        "        float w_lo = float(s_lo) / float(s_lo + s_hi);\n"
        "        float w_hi = float(s_hi) / float(s_lo + s_hi);\n"
        "        uint last = n - 1u;\n"
        "        if (tid < n) {\n"
        "            float d_uk = 0.0f;\n"
        "            if (tid != lo && tid != hi) {\n"
        "                float a = tri_get(sm_tri, lo, tid), b = tri_get(sm_tri, hi, tid);\n"
        "                d_uk = (p.is_upgma == 0u) ? (0.5f * a + 0.5f * b - 0.5f * dij)\n"
        "                    : (w_lo * a + w_hi * b);\n"
        "                if (!isfinite(d_uk)) set_st(st, ST_RANGE);\n"
        "            }\n"
        "            sm_tmp[tid] = d_uk;\n"
        "            sm_last[tid] = (hi != last) ? tri_get(sm_tri, last, tid) : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < n && tid != lo) tri_set(sm_tri, lo, tid, sm_tmp[tid]);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (hi != last && tid < last && tid != hi) {\n"
        "            float v = (tid == lo) ? sm_tmp[last] : sm_last[tid];\n"
        "            tri_set(sm_tri, hi, tid, v);\n"
        "        }\n"
        "        if (tid == 0u) {\n"
        "            sm_cid[lo] = new_id; sm_sz[lo] = s_lo + s_hi;\n"
        "            sm_h[lo] = (p.is_upgma != 0u) ? h_new : 0.0f;\n"
        "            if (hi != last) {\n"
        "                sm_cid[hi] = sm_cid[last]; sm_sz[hi] = sm_sz[last]; sm_h[hi] = sm_h[last];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        n--; step++;\n"
        "    }\n"
        "    if (tid == 0u && atomic_load_explicit(&st->status_flags, memory_order_relaxed) == 0u) {\n"
        "        float d01 = sm_tri[0];\n"
        "        float len0, len1, h_root = d01;\n"
        "        if (p.is_upgma == 0u) {\n"
        "            len0 = 0.5f * d01; len1 = d01 - len0;\n"
        "            if (p.clamp_neg != 0u) { len0 = max(len0, 0.0f); len1 = max(len1, 0.0f); }\n"
        "        } else {\n"
        "            h_root = 0.5f * d01;\n"
        "            len0 = max(h_root - sm_h[0], 0.0f);\n"
        "            len1 = max(h_root - sm_h[1], 0.0f);\n"
        "        }\n"
        "        NjMerge m;\n"
        "        m.parent = p.N + step;\n"
        "        if (sm_cid[0] < sm_cid[1]) {\n"
        "            m.left = sm_cid[0]; m.right = sm_cid[1]; m.left_len = len0; m.right_len = len1;\n"
        "        } else {\n"
        "            m.left = sm_cid[1]; m.right = sm_cid[0]; m.left_len = len1; m.right_len = len0;\n"
        "        }\n"
        "        m.height = h_root;\n"
        "        merges[step] = m;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void phylo_nj_summary(device const NjMerge *merges [[buffer(0)]],\n"
        "                             device PhyloStat *st [[buffer(1)]],\n"
        "                             device uint *sum_out [[buffer(2)]],\n"
        "                             constant NjP &p [[buffer(3)]],\n"
        "                             constant uint &has_sum [[buffer(4)]],\n"
        "                             uint tid [[thread_position_in_threadgroup]]) {\n"
        "    const uint nm = p.N - 1u;\n"
        "    uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float tot = 0.0f, pk = 0.0f;\n"
        "    PhyloSsq acc = {0.0f, 0.0f};\n"
        "    if (sf == 0u) {\n"
        "        for (uint i = tid; i < nm; i += 256u) {\n"
        "            NjMerge m = merges[i];\n"
        "            tot += m.left_len + m.right_len;\n"
        "            acc = ssq_add(ssq_add(acc, m.left_len), m.right_len);\n"
        "            pk = max(pk, max(fabs(m.left_len), fabs(m.right_len)));\n"
        "        }\n"
        "    }\n"
        "    threadgroup float sh_t[256], sh_p[256];\n"
        "    threadgroup PhyloSsq sh_s[256];\n"
        "    sh_t[tid] = tot; sh_s[tid] = acc; sh_p[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_t[tid] += sh_t[tid + s];\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "            sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        st->total = sh_t[0]; st->ssq = sh_s[0]; st->peak = sh_p[0];\n"
        "        float rms = (nm > 0u && sh_s[0].sc > 0.0f)\n"
        "            ? (sh_s[0].sc * sqrt(sh_s[0].ss / float(2u * nm))) : 0.0f;\n"
        "        if (has_sum != 0u) {\n"
        "            write_summary_words(sum_out, sf, sh_t[0], rms, sh_p[0], nm, 0u);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Op 6: Bit-Identical Wright-Fisher Diploid Simulator ----\n"
        "static inline uint4 philox4x32_10(uint c0, uint c1, uint c2, uint c3, uint k0, uint k1) {\n"
        "    const uint M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;\n"
        "    const uint W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;\n"
        "    for (uint stp = 0u; stp < 10u; stp++) {\n"
        "        uint hi0 = mulhi(M0, c0), lo0 = M0 * c0;\n"
        "        uint hi1 = mulhi(M1, c2), lo1 = M1 * c2;\n"
        "        uint n0 = hi1 ^ c1 ^ k0, n1 = lo1;\n"
        "        uint n2 = hi0 ^ c3 ^ k1, n3 = lo0;\n"
        "        c0 = n0; c1 = n1; c2 = n2; c3 = n3;\n"
        "        k0 += W0; k1 += W1;\n"
        "    }\n"
        "    return uint4(c0, c1, c2, c3);\n"
        "}\n"
        "static inline float wf_u01_m(uint u) { return (float(u >> 8) + 0.5f) * (1.0f / 16777216.0f); }\n"
        "static inline float wf_logf_m(float x) {\n"
        "    if (x <= 0.0f) return -INFINITY;\n"
        "    uint bits = as_type<uint>(x);\n"
        "    int e = int((bits >> 23) & 0xFFu) - 127;\n"
        "    if (e == -127) { x *= 16777216.0f; bits = as_type<uint>(x); e = int((bits >> 23) & 0xFFu) - 151; }\n"
        "    float m = as_type<float>((bits & 0x007FFFFFu) | 0x3F800000u);\n"
        "    if (m > 1.41421356237f) { m *= 0.5f; e += 1; }\n"
        "    float t = precise::divide(m - 1.0f, m + 1.0f), t2 = t * t;\n"
        "    float p = 0.090909091f;\n"
        "    p = fma(p, t2, 0.111111111f);\n"
        "    p = fma(p, t2, 0.142857143f);\n"
        "    p = fma(p, t2, 0.200000000f);\n"
        "    p = fma(p, t2, 0.333333333f);\n"
        "    p = fma(p, t2, 1.000000000f);\n"
        "    float ef = float(e);\n"
        "    return fma(ef, LN2_HI, fma(ef, LN2_LO, (2.0f * t) * p));\n"
        "}\n"
        "static inline float wf_log1pf_m(float x) {\n"
        "    if (fabs(x) < 1e-4f) {\n"
        "        float p = -0.25f;\n"
        "        p = fma(p, x, 0.333333343f);\n"
        "        p = fma(p, x, -0.5f);\n"
        "        p = fma(p, x, 1.0f);\n"
        "        return x * p;\n"
        "    }\n"
        "    return wf_logf_m(1.0f + x);\n"
        "}\n"
        "static inline float wf_expf_m(float x) {\n"
        "    if (x < -87.33654475f) return 0.0f;\n"
        "    if (x > 88.72283935f) return INFINITY;\n"
        "    float kf = floor(fma(x, INV_LN2, 0.5f));\n"
        "    int ki = int(kf);\n"
        "    float r = fma(-kf, LN2_LO, fma(-kf, LN2_HI, x));\n"
        "    float p = 1.98412698e-4f;\n"
        "    p = fma(p, r, 1.38888889e-3f);\n"
        "    p = fma(p, r, 8.33333333e-3f);\n"
        "    p = fma(p, r, 4.16666667e-2f);\n"
        "    p = fma(p, r, 1.66666667e-1f);\n"
        "    p = fma(p, r, 5.00000000e-1f);\n"
        "    p = fma(p, r, 1.00000000e+0f);\n"
        "    p = fma(p, r, 1.00000000e+0f);\n"
        "    int k1 = ki >> 1, k2 = ki - k1;\n"
        "    float s1 = as_type<float>(uint(k1 + 127) << 23);\n"
        "    float s2 = as_type<float>(uint(k2 + 127) << 23);\n"
        "    return (p * s1) * s2;\n"
        "}\n"
        "constant float WF_LG_TBL[16] = {\n"
        "    0.0f, 0.0f, 0.693147181f, 1.791759469f, 3.178053830f, 4.787491743f,\n"
        "    6.579251212f, 8.525161361f, 10.604602903f, 12.801827480f, 15.104412573f,\n"
        "    17.502307846f, 19.987214496f, 22.552163853f, 25.191221183f, 27.899271384f\n"
        "};\n"
        "static inline float wf_lgamma_int_m(uint k) {\n"
        "    if (k < 16u) return WF_LG_TBL[k];\n"
        "    float x = float(k), inv_x = precise::divide(1.0f, x), inv_x2 = inv_x * inv_x;\n"
        "    float corr = fma(-1.0f / 360.0f, inv_x2, 1.0f / 12.0f) * inv_x;\n"
        "    return fma(x + 0.5f, wf_logf_m(x), (-x + 0.918938533f) + corr);\n"
        "}\n"
        "static inline uint wf_binom_m(uint n, float p, uint locus, uint gen, uint deme, uint k0, uint k1) {\n"
        "    if (p <= 0.0f) return 0u;\n"
        "    if (p >= 1.0f) return n;\n"
        "    bool flipped = (p > 0.5f);\n"
        "    float pp = flipped ? (1.0f - p) : p;\n"
        "    float nf = float(n), mean = nf * pp;\n"
        "    if (mean < 10.0f) {\n"
        "        uint4 r = philox4x32_10(locus, gen, deme, 0u, k0, k1);\n"
        "        float u = wf_u01_m(r.x), q = 1.0f - pp;\n"
        "        float pk = wf_expf_m(nf * wf_log1pf_m(-pp));\n"
        "        float ratio = precise::divide(pp, q), g = ratio * float(n + 1u);\n"
        "        uint k = 0u, kmax = min(n, 120u);\n"
        "        while (k < kmax && u > pk) {\n"
        "            u -= pk; k++;\n"
        "            pk = pk * (precise::divide(g, float(k)) - ratio);\n"
        "            if (!(pk >= 1e-30f)) break;\n"
        "        }\n"
        "        return flipped ? (n - k) : k;\n"
        "    }\n"
        "    float q = 1.0f - pp, spq = precise::sqrt(mean * q);\n"
        "    float b = fma(2.53f, spq, 1.15f);\n"
        "    float a = fma(0.01f, pp, fma(0.0248f, b, -0.0873f));\n"
        "    float c = mean + 0.5f, v_r = 0.92f - precise::divide(4.2f, b), urvr = 0.86f * v_r;\n"
        "    float alpha = (2.83f + precise::divide(5.1f, b)) * spq, lpq = wf_logf_m(precise::divide(pp, q));\n"
        "    uint m = min(uint(floor((nf + 1.0f) * pp)), n);\n"
        "    float h = wf_lgamma_int_m(m) + wf_lgamma_int_m(n - m);\n"
        "    for (uint iter = 0u; iter < 128u; iter++) {\n"
        "        uint4 r = philox4x32_10(locus, gen, deme, iter, k0, k1);\n"
        "        uint rv[4] = {r.x, r.y, r.z, r.w};\n"
        "        for (uint pair = 0u; pair < 2u; pair++) {\n"
        "            float v = wf_u01_m(rv[pair * 2u]);\n"
        "            if (v <= urvr) {\n"
        "                float u = precise::divide(v, v_r) - 0.43f;\n"
        "                float kf = clamp(floor(fma(precise::divide(2.0f * a, 0.5f - fabs(u)) + b, u, c)), 0.0f, nf);\n"
        "                uint k = uint(kf);\n"
        "                return flipped ? (n - k) : k;\n"
        "            }\n"
        "            float u;\n"
        "            if (v >= v_r) u = wf_u01_m(rv[pair * 2u + 1u]) - 0.5f;\n"
        "            else {\n"
        "                u = precise::divide(v, v_r) - 0.93f;\n"
        "                u = (u < 0.0f ? -0.5f : 0.5f) - u;\n"
        "                v = wf_u01_m(rv[pair * 2u + 1u]) * v_r;\n"
        "            }\n"
        "            float us = 0.5f - fabs(u);\n"
        "            if (us < 0.013f && v > us) continue;\n"
        "            float kf = floor(fma(precise::divide(2.0f * a, us) + b, u, c));\n"
        "            if (kf < 0.0f || kf > nf) continue;\n"
        "            uint k = uint(kf);\n"
        "            float v_sc = precise::divide(v * alpha, precise::divide(a, us * us) + b);\n"
        "            float rhs = fma(float(k) - float(m), lpq, (h - wf_lgamma_int_m(k)) - wf_lgamma_int_m(n - k));\n"
        "            if (wf_logf_m(v_sc) <= rhs) return flipped ? (n - k) : k;\n"
        "        }\n"
        "    }\n"
        "    return flipped ? (n - m) : m;\n"
        "}\n"
        "\n"
        "static inline void atomic_add_f32(device atomic_uint *addr, float val) {\n"
        "    uint cur = atomic_load_explicit(addr, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        float next = as_type<float>(cur) + val;\n"
        "        uint nv = as_type<uint>(next);\n"
        "        if (atomic_compare_exchange_weak_explicit(addr, &cur, nv,\n"
        "                memory_order_relaxed, memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void phylo_wf_validate(device const float *init_freq [[buffer(0)]],\n"
        "                              device const float *mig_mat [[buffer(1)]],\n"
        "                              device PhyloStat *st [[buffer(2)]],\n"
        "                              constant WfP &p [[buffer(3)]],\n"
        "                              uint gid [[thread_position_in_grid]]) {\n"
        "    const ulong tot = (ulong)(p.b_end - p.b_start) * (ulong)p.n_demes;\n"
        "    if ((ulong)gid < tot) {\n"
        "        float v = init_freq[(ulong)p.b_start * (ulong)p.n_demes + (ulong)gid];\n"
        "        if (!isfinite(v)) set_st(st, ST_NONFINITE);\n"
        "        else if (v < 0.0f || v > 1.0f) set_st(st, ST_RANGE);\n"
        "    }\n"
        "    if (gid == 0u && p.has_mig != 0u) {\n"
        "        uint mf = 0u;\n"
        "        for (uint d = 0u; d < p.n_demes; d++) {\n"
        "            float rs = 0.0f;\n"
        "            for (uint k = 0u; k < p.n_demes; k++) {\n"
        "                float v = mig_mat[d * p.n_demes + k];\n"
        "                if (!isfinite(v)) mf |= ST_NONFINITE;\n"
        "                else if (v < 0.0f) mf |= ST_RANGE;\n"
        "                else rs += v;\n"
        "            }\n"
        "            if ((mf & ST_NONFINITE) == 0u && fabs(rs - 1.0f) > 1e-3f) mf |= ST_RANGE;\n"
        "        }\n"
        "        if (mf != 0u) set_st(st, mf);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void phylo_wf_sim(device const float *init_freq [[buffer(0)]],\n"
        "                         device const float *mig_mat [[buffer(1)]],\n"
        "                         device float *final_out [[buffer(2)]],\n"
        "                         device atomic_uint *het_acc [[buffer(3)]],\n"
        "                         device atomic_uint *sfs_out [[buffer(4)]],\n"
        "                         device float *traj_out [[buffer(5)]],\n"
        "                         device atomic_uint *cnt_fl [[buffer(6)]],\n"
        "                         device PhyloStat *st [[buffer(7)]],\n"
        "                         constant WfP &p [[buffer(8)]],\n"
        "                         uint gid [[thread_position_in_grid]],\n"
        "                         uint tid [[thread_position_in_threadgroup]],\n"
        "                         uint simd_idx [[thread_index_in_simdgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b = p.b_start + gid;\n"
        "    const bool active = (b < p.b_end);\n"
        "    const uint D = p.n_demes, G = p.n_gens, two_ne = 2u * p.n_e;\n"
        "    const float inv_2ne = precise::divide(1.0f, float(two_ne));\n"
        "    float cur[16], post[16], mig[16];\n"
        "    float h0 = 0.0f;\n"
        "    if (active) {\n"
        "        for (uint d = 0u; d < D; d++) {\n"
        "            float p0 = init_freq[(ulong)b * (ulong)D + d];\n"
        "            cur[d] = p0;\n"
        "            h0 += 2.0f * p0 * (1.0f - p0);\n"
        "            if (p.has_traj != 0u) traj_out[((ulong)b * (ulong)(G + 1u)) * (ulong)D + d] = p0;\n"
        "        }\n"
        "    }\n"
        "    if (p.has_het != 0u) {\n"
        "        float sh0 = simd_sum(h0);\n"
        "        if (simd_idx == 0u && sh0 != 0.0f) atomic_add_f32(&het_acc[0], sh0);\n"
        "    }\n"
        "    for (uint g = 0u; g < G; g++) {\n"
        "        float hg = 0.0f;\n"
        "        if (active) {\n"
        "            for (uint d = 0u; d < D; d++) {\n"
        "                float pc = cur[d], qc = 1.0f - pc, ps = pc;\n"
        "                if (p.sel_s != 0.0f && pc > 0.0f && pc < 1.0f) {\n"
        "                    float num = pc * fma(2.0f * p.sel_s, fma(p.dom_h, qc, pc), 1.0f);\n"
        "                    float den = fma(2.0f * p.sel_s * pc, fma(2.0f * p.dom_h, qc, pc), 1.0f);\n"
        "                    ps = precise::divide(num, den);\n"
        "                }\n"
        "                float pm = clamp(fma(ps, 1.0f - p.mut_u, (1.0f - ps) * p.mut_v), 0.0f, 1.0f);\n"
        "                post[d] = pm;\n"
        "            }\n"
        "            if (p.has_mig != 0u && D > 1u) {\n"
        "                for (uint d = 0u; d < D; d++) {\n"
        "                    float sm = 0.0f;\n"
        "                    for (uint k = 0u; k < D; k++) sm = fma(mig_mat[d * D + k], post[k], sm);\n"
        "                    mig[d] = clamp(sm, 0.0f, 1.0f);\n"
        "                }\n"
        "            } else {\n"
        "                for (uint d = 0u; d < D; d++) mig[d] = post[d];\n"
        "            }\n"
        "            for (uint d = 0u; d < D; d++) {\n"
        "                uint k = wf_binom_m(two_ne, mig[d], b, g, d, p.k0, p.k1);\n"
        "                float pn = float(k) * inv_2ne;\n"
        "                cur[d] = pn;\n"
        "                hg += 2.0f * pn * (1.0f - pn);\n"
        "                if (p.has_traj != 0u) {\n"
        "                    traj_out[((ulong)b * (ulong)(G + 1u) + (ulong)(g + 1u)) * (ulong)D + d] = pn;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (p.has_het != 0u) {\n"
        "            float shg = simd_sum(hg);\n"
        "            if (simd_idx == 0u && shg != 0.0f) atomic_add_f32(&het_acc[g + 1u], shg);\n"
        "        }\n"
        "    }\n"
        "    uint fc = 0u, lc = 0u;\n"
        "    if (active) {\n"
        "        for (uint d = 0u; d < D; d++) {\n"
        "            float pf = cur[d];\n"
        "            final_out[(ulong)b * (ulong)D + d] = pf;\n"
        "            if (pf >= 1.0f) fc++;\n"
        "            else if (pf <= 0.0f) lc++;\n"
        "            if (p.has_sfs != 0u && p.n_sfs_bins > 0u) {\n"
        "                uint bin = min(uint(floor(pf * float(p.n_sfs_bins))), p.n_sfs_bins - 1u);\n"
        "                atomic_fetch_add_explicit(&sfs_out[bin], 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint sfc = simd_sum(fc), slc = simd_sum(lc);\n"
        "    if (simd_idx == 0u) {\n"
        "        if (sfc > 0u) atomic_fetch_add_explicit(&cnt_fl[0], sfc, memory_order_relaxed);\n"
        "        if (slc > 0u) atomic_fetch_add_explicit(&cnt_fl[1], slc, memory_order_relaxed);\n"
        "    }\n"
        "    (void)tid;\n"
        "}\n"
        "\n"
        "kernel void phylo_wf_finalize(device const float *final_out [[buffer(0)]],\n"
        "                              device const uint *het_acc [[buffer(1)]],\n"
        "                              device float *het_out [[buffer(2)]],\n"
        "                              device const uint *cnt_fl [[buffer(3)]],\n"
        "                              device PhyloStat *st [[buffer(4)]],\n"
        "                              device uint *sum_out [[buffer(5)]],\n"
        "                              constant WfP &p [[buffer(6)]],\n"
        "                              constant uint &has_sum [[buffer(7)]],\n"
        "                              constant uint &normalize_het [[buffer(8)]],\n"
        "                              uint tid [[thread_position_in_threadgroup]]) {\n"
        "    uint sf = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    const ulong tot_pops = (ulong)(p.b_end - p.b_start) * (ulong)p.n_demes;\n"
        "    if (sf == 0u && p.has_het != 0u && normalize_het != 0u && tot_pops > 0ull) {\n"
        "        float inv = 1.0f / float(tot_pops);\n"
        "        for (uint g = tid; g <= p.n_gens; g += 256u) {\n"
        "            het_out[g] = as_type<float>(het_acc[g]) * inv;\n"
        "        }\n"
        "    }\n"
        "    PhyloSsq acc = {0.0f, 0.0f};\n"
        "    float pk = 0.0f;\n"
        "    if (sf == 0u) {\n"
        "        const ulong base = (ulong)p.b_start * (ulong)p.n_demes;\n"
        "        for (ulong i = tid; i < tot_pops; i += 256ull) {\n"
        "            float v = final_out[base + i];\n"
        "            if (isfinite(v)) { acc = ssq_add(acc, v); pk = max(pk, fabs(v)); }\n"
        "        }\n"
        "    }\n"
        "    threadgroup PhyloSsq sh_s[256];\n"
        "    threadgroup float sh_p[256];\n"
        "    sh_s[tid] = acc; sh_p[tid] = pk;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1u) {\n"
        "        if (tid < s) {\n"
        "            sh_s[tid] = ssq_merge(sh_s[tid], sh_s[tid + s]);\n"
        "            sh_p[tid] = max(sh_p[tid], sh_p[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint fc = cnt_fl[0], lc = cnt_fl[1];\n"
        "        float fp = (tot_pops > 0ull) ? (float(fc) / float(tot_pops)) : 0.0f;\n"
        "        float lp = (tot_pops > 0ull) ? (float(lc) / float(tot_pops)) : 0.0f;\n"
        "        st->total = fp; st->aux = lp;\n"
        "        st->ssq = sh_s[0]; st->peak = sh_p[0];\n"
        "        atomic_store_explicit(&st->count, fc, memory_order_relaxed);\n"
        "        float rms = (tot_pops > 0ull && sh_s[0].sc > 0.0f)\n"
        "            ? (sh_s[0].sc * sqrt(sh_s[0].ss / float(tot_pops))) : 0.0f;\n"
        "        if (has_sum != 0u) {\n"
        "            write_summary_words(sum_out, sf, fp, lp, rms, p.b_end - p.b_start, fc);\n"
        "        }\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Pipeline Cache (MTLMathModeSafe, ARC-Safe Cleanup)
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_TRANS_DECOMP,
    K_TRANS_EVAL,
    K_TRANS_RED_P1,
    K_TRANS_RED_P2,
    K_FELS_SCHED,
    K_FELS_PREP_DNA,
    K_FELS_PREP_AA,
    K_FELS_DNA,
    K_FELS_AA_MMA,
    K_FELS_AA_MMA32,
    K_FELS_AA_COMBINE,
    K_FELS_RED_P1,
    K_FELS_RED_P2,
    K_NNI_TOPO,
    K_NNI_ROOT_TRANS,
    K_NNI_PASS1,
    K_NNI_PASS1_DNA,
    K_NNI_REDUCE,
    K_NNI_NR_BUILD,
    K_NNI_NR_EVAL,
    K_NNI_NR_PICK,
    K_NNI_SUMMARY,
    K_DIST_UNPACK4,
    K_DIST_TILED,
    K_DIST_RED_P1,
    K_DIST_RED_P2,
    K_NJ_INIT,
    K_NJ_ROWSUM,
    K_NJ_QMIN_P1,
    K_NJ_REDUCE_UPDATE,
    K_NJ_FINISH_TG,
    K_NJ_SUMMARY,
    K_WF_VALIDATE,
    K_WF_SIM,
    K_WF_FINALIZE,
    K_COUNT
};

static const char *const k_phylo_names[K_COUNT] = {
    "phylo_zero_u32",
    "phylo_trans_decomp",
    "phylo_trans_eval",
    "phylo_trans_red_p1",
    "phylo_trans_red_p2",
    "phylo_fels_sched",
    "phylo_fels_prep_dna",
    "phylo_fels_prep_aa",
    "phylo_fels_dna",
    "phylo_fels_aa_mma",
    "phylo_fels_aa_mma32",
    "phylo_fels_aa_combine",
    "phylo_fels_red_p1",
    "phylo_fels_red_p2",
    "phylo_nni_topo",
    "phylo_nni_root_trans",
    "phylo_nni_pass1",
    "phylo_nni_pass1_dna",
    "phylo_nni_reduce",
    "phylo_nni_nr_build",
    "phylo_nni_nr_eval",
    "phylo_nni_nr_pick",
    "phylo_nni_summary",
    "phylo_dist_unpack4",
    "phylo_dist_tiled",
    "phylo_dist_red_p1",
    "phylo_dist_red_p2",
    "phylo_nj_init",
    "phylo_nj_rowsum",
    "phylo_nj_qmin_p1",
    "phylo_nj_reduce_update",
    "phylo_nj_finish_tg",
    "phylo_nj_summary",
    "phylo_wf_validate",
    "phylo_wf_sim",
    "phylo_wf_finalize",
};

typedef struct phylo_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct phylo_gpu_cache *next;
} phylo_gpu_cache;

static pthread_mutex_t g_phylo_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static phylo_gpu_cache *g_phylo_cache_head = NULL;

static void clear_phylo_cache(phylo_gpu_cache *c)
{
    if (c == NULL) return;
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    c->dev = nil;
}

static phylo_gpu_cache *get_phylo_gpu_cache(id<MTLDevice> dev, char *msg,
                                            size_t msz)
{
    pthread_mutex_lock(&g_phylo_cache_lock);
    for (phylo_gpu_cache *p = g_phylo_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_phylo_cache_lock);
            return p;
        }
    }
    NSString *src = [[phylo_metal_source_part1()
        stringByAppendingString:phylo_metal_source_part2()]
        stringByAppendingString:phylo_metal_source_part3()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile phylo Metal library");
        pthread_mutex_unlock(&g_phylo_cache_lock);
        return NULL;
    }
    phylo_gpu_cache *node =
        (phylo_gpu_cache *)calloc(1u, sizeof(phylo_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating phylo GPU cache");
        pthread_mutex_unlock(&g_phylo_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    int ok = 1;
    for (int i = 0; i < K_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_phylo_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            set_msg(msg, msz, "missing phylo Metal kernel function");
            ok = 0;
            break;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil) {
            set_msg(msg, msz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "failed to build phylo compute pipeline");
            ok = 0;
            break;
        }
    }
    if (!ok) {
        clear_phylo_cache(node);
        free(node);
        pthread_mutex_unlock(&g_phylo_cache_lock);
        return NULL;
    }
    node->next = g_phylo_cache_head;
    g_phylo_cache_head = node;
    pthread_mutex_unlock(&g_phylo_cache_lock);
    return node;
}

static inline int pso_fits(const phylo_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k] != nil && c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const phylo_gpu_cache *c, int k, uint32_t tg)
{
    return pso_fits(c, k, tg) && c->pso[k].threadExecutionWidth == 32u;
}

// ---------------------------------------------------------------------------
// Per-Slot MTLSharedEvent Scratch Pool (Zero Completion Handlers, 4 GiB Cap)
// ---------------------------------------------------------------------------

enum {
    SC_0 = 0,
    SC_1,
    SC_2,
    SC_3,
    SC_4,
    SC_5,
    SC_6,
    SC_7,
    SC_8,
    SC_9,
    SC_10,
    SC_11,
    SC_12,
    SC_13,
    SC_14,
    SC_15,
    SC_DUMMY,
    SC_PRIV_COUNT
};

enum {
    SH_STAT = 0,
    SH_AUX0,
    SH_AUX1,
    SH_AUX2,
    SH_AUX3,
    SH_COUNT
};

typedef struct phylo_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} phylo_need;

@interface BmPhyloScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmPhyloScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

@interface BmPhyloScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmPhyloScratch *> *_free;
}
- (BmPhyloScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmPhyloScratch *)sc;
@end

@implementation BmPhyloScratchPool
- (instancetype)init
{
    if ((self = [super init]) != nil) {
        pthread_mutex_init(&_lock, NULL);
        _free = [[NSMutableArray alloc] init];
    }
    return self;
}
- (void)dealloc
{
    pthread_mutex_destroy(&_lock);
}
- (BmPhyloScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmPhyloScratch *picked = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmPhyloScratch *cand = _free[i];
        if (cand.doneEvent.signaledValue >= cand.doneSig) {
            picked = cand;
            [_free removeObjectAtIndex:i];
            break;
        }
    }
    pthread_mutex_unlock(&_lock);
    if (picked != nil) return picked;
    id<MTLSharedEvent> ev = [dev newSharedEvent];
    if (ev == nil) return nil;
    BmPhyloScratch *sc = [[BmPhyloScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = ev;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmPhyloScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < PHYLO_POOL_KEEP) {
        [_free addObject:sc];
    } else {
        for (NSUInteger i = 0u; i < _free.count; i++) {
            if (_free[i].doneEvent.signaledValue >= _free[i].doneSig) {
                _free[i] = sc;
                break;
            }
        }
    }
    pthread_mutex_unlock(&_lock);
}
@end

static int sc_prepare(BmPhyloScratch *sc, id<MTLDevice> dev,
                      const phylo_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > PHYLO_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > PHYLO_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        size_t sz = req > 64u ? req : 64u;
        if (sc->_priv[i] == nil || sc->_priv[i].length < sz) {
            sc->_priv[i] =
                [dev newBufferWithLength:sz
                                 options:MTLResourceStorageModePrivate];
            if (sc->_priv[i] == nil) return 0;
        }
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        size_t sz = req > 64u ? req : 64u;
        if (sc->_sh[i] == nil || sc->_sh[i].length < sz) {
            sc->_sh[i] =
                [dev newBufferWithLength:sz
                                 options:MTLResourceStorageModeShared];
            if (sc->_sh[i] == nil) return 0;
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Adaptive Shape-Keyed HETERO Tracker & Context Lifecycle
// ---------------------------------------------------------------------------

enum {
    POP_TRANS = 0,
    POP_FELS = 1,
    POP_NNI = 2,
    POP_DIST = 3,
    POP_WF = 4,
    POP_COUNT = 5
};

#define PHYLO_HETERO_SLOTS 8u

typedef struct phylo_hetero_track {
    uint64_t key;
    uint32_t calls;
    uint32_t recal;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double frac;
} phylo_hetero_track;

struct bm_gpu_phylo {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    phylo_gpu_cache *cache;
    BmPhyloScratchPool *pool;
    bm_phylo_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    phylo_hetero_track tracks[POP_COUNT][PHYLO_HETERO_SLOTS];
    uint32_t next_evict[POP_COUNT];
};

static pthread_mutex_t g_phylo_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static phylo_gpu_cache *lazy_cache_build(bm_gpu_phylo *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    phylo_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_phylo_build_lock);
    if (c->cache == NULL) {
        phylo_gpu_cache *built = get_phylo_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    phylo_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_phylo_build_lock);
    return out;
}

static phylo_gpu_cache *lazy_cache_get(const bm_gpu_phylo *ctx_in)
{
    return lazy_cache_build((bm_gpu_phylo *)ctx_in, NULL, 0u);
}

static inline uint64_t phylo_shape_key(uint32_t op, uint64_t a, uint64_t b,
                                       uint64_t c, uint64_t d)
{
    uint64_t h = ((uint64_t)op + 1ull) * 0x9E3779B97F4A7C15ull;
    h ^= a * 0xBF58476D1CE4E5B9ull;
    h ^= (b + 0x94D049BB133111EBull + (h << 6) + (h >> 2));
    h ^= (c + 0x517CC1B727220A95ull + (h << 6) + (h >> 2));
    h ^= (d + 0xD6E8FEB86659FD93ull + (h << 6) + (h >> 2));
    h ^= h >> 31;
    h *= 0xFF51AFD7ED558CCDull;
    h ^= h >> 33;
    return h == 0ull ? 1ull : h;
}

static phylo_hetero_track *hetero_find_locked(bm_gpu_phylo *ctx, uint32_t op,
                                              uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < PHYLO_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % PHYLO_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    phylo_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_phylo *ctx, uint32_t op, uint64_t key,
                                 double init_frac, int *is_probe_out)
{
    *is_probe_out = 0;
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return (double)ov;
    }
    phylo_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    double f = tr->frac;
    if (tr->calls < PHYLO_HETERO_CAL_CALLS) {
        *is_probe_out = 1;
        f = init_frac;
    } else if (tr->recal != 0u) {
        *is_probe_out = 1;
        if (f <= 0.0) f = PHYLO_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = init_frac;
    } else if (tr->calls == PHYLO_HETERO_ALONE_TICK) {
        *is_probe_out = 2;
        f = 1.0;
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_phylo *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    phylo_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    tr->calls++;
    tr->recal = ((tr->calls & (PHYLO_HETERO_WINDOW - 1u)) == 0u) ? 1u : 0u;

    if (g_items > 0u && c_items == 0u) {
        if (tr->gpu_alone_ns <= 0.0 || wall_ns < tr->gpu_alone_ns * 0.9) {
            tr->gpu_alone_ns = wall_ns;
        } else {
            tr->gpu_alone_ns = 0.5 * tr->gpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)g_items / wall_ns;
            tr->gpu_rate = tr->gpu_rate <= 0.0
                               ? r
                               : (1.0 - PHYLO_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     PHYLO_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    if (c_items > 0u && g_items == 0u) {
        if (tr->cpu_alone_ns <= 0.0 || wall_ns < tr->cpu_alone_ns * 0.9) {
            tr->cpu_alone_ns = wall_ns;
        } else {
            tr->cpu_alone_ns = 0.5 * tr->cpu_alone_ns + 0.5 * wall_ns;
        }
        if (wall_ns > 0.0) {
            double r = (double)c_items / wall_ns;
            tr->cpu_rate = tr->cpu_rate <= 0.0
                               ? r
                               : (1.0 - PHYLO_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     PHYLO_HETERO_RATE_ALPHA * r;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }

    double oh = (double)PHYLO_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns > oh ? (g_ns - 0.5 * oh) : g_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * PHYLO_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * PHYLO_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - PHYLO_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           PHYLO_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * PHYLO_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * PHYLO_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - PHYLO_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           PHYLO_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < PHYLO_HETERO_MIN_FRAC) nf = 0.0;
        else if (nf > PHYLO_HETERO_MAX_FRAC) nf = 1.0;
        if (tr->gpu_alone_ns > 0.0 && wall_ns > tr->gpu_alone_ns * 1.03) {
            nf = 1.0;
        }
        if (fabs(nf - tr->frac) >= PHYLO_HETERO_HYSTERESIS || tr->frac <= 0.0 ||
            tr->frac >= 1.0) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static uint32_t choose_aligned_split(uint32_t total, double frac, uint64_t step)
{
    if (total <= 1u || step == 0ull || step >= (uint64_t)total) return 0u;
    if (frac <= 0.0 || frac >= 1.0) return 0u;
    uint64_t max_k = ((uint64_t)total - 1ull) / step;
    if (max_k == 0ull) return 0u;
    double raw = (frac * (double)total) / (double)step;
    uint64_t k = (uint64_t)(raw + 0.5);
    if (k < 1ull) k = 1ull;
    if (k > max_k) k = max_k;
    return (uint32_t)(k * step);
}

bm_status bm_gpu_phylo_create(void *device, void *queue, bm_phylo_mode mode,
                              bm_gpu_phylo **out, char *message,
                              size_t message_size)
{
    if (out == NULL) return BM_ERR_ARG;
    *out = NULL;
    if (!valid_mode(mode)) {
        set_msg(message, message_size, "invalid bm_phylo_mode");
        return BM_ERR_ARG;
    }
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)queue;
        if (dev == nil && q != nil) dev = q.device;
        if (dev == nil) {
            dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                set_msg(message, message_size, "no Metal device available");
                return BM_ERR_METAL;
            }
        }
        if (q != nil && q.device != dev) {
            set_msg(message, message_size, "queue device mismatch");
            return BM_ERR_ARG;
        }
        if (q == nil) {
            q = [dev newCommandQueue];
            if (q == nil) {
                set_msg(message, message_size,
                        "failed to create Metal command queue");
                return BM_ERR_METAL;
            }
        }
        BmPhyloScratchPool *pool = [[BmPhyloScratchPool alloc] init];
        if (pool == nil) {
            set_msg(message, message_size, "failed to create scratch pool");
            return BM_ERR_MEMORY;
        }
        bm_gpu_phylo *ctx = (bm_gpu_phylo *)calloc(1u, sizeof(bm_gpu_phylo));
        if (ctx == NULL) {
            set_msg(message, message_size, "out of memory allocating context");
            return BM_ERR_MEMORY;
        }
        ctx->dev = dev;
        ctx->queue = q;
        ctx->pool = pool;
        ctx->mode = mode;
        ctx->split_override = 0.0f;
        pthread_mutex_init(&ctx->cal_lock, NULL);
    // A GPU or HETERO context encodes on its first call, so its cache is built
    // here and a shader that will not compile is reported from create with the
    // caller's message, as before. CPU and AUTO may never encode, so they build
    // it on the first encode that needs it.
    if (mode != BM_PHYLO_CPU && mode != BM_PHYLO_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_phylo_free(ctx);
        return BM_ERR_METAL;
    }
        *out = ctx;
        return BM_OK;
    }
}

void bm_gpu_phylo_free(bm_gpu_phylo *ctx)
{
    if (ctx == NULL) return;
    @autoreleasepool {
        pthread_mutex_destroy(&ctx->cal_lock);
        ctx->pool = nil;
        ctx->queue = nil;
        ctx->dev = nil;
        free(ctx);
    }
}

bm_status bm_gpu_phylo_set_split(bm_gpu_phylo *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

static inline int any_private_bufs(const bm_phylo_buf *bufs, size_t count)
{
    for (size_t i = 0u; i < count; i++) {
        if (bufs[i].buf != NULL &&
            is_private_buf((__bridge id<MTLBuffer>)bufs[i].buf)) {
            return 1;
        }
    }
    return 0;
}

static inline void *shared_ptr(bm_phylo_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint8_t *)mb.contents + b.off;
}

static bm_status wait_cb_sc(id<MTLCommandBuffer> cb, BmPhyloScratch *sc,
                            int want_gpu_ts, double *gpu_ns_out)
{
    const uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sc.doneSig) {
        if (bm_cpu_now_ns() - t0 > PHYLO_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    if (want_gpu_ts) {
        [cb waitUntilCompleted];
        if (gpu_ns_out != NULL) {
            CFTimeInterval s = cb.GPUStartTime, e = cb.GPUEndTime;
            *gpu_ns_out = (e > s) ? (e - s) * 1e9 : 0.0;
        }
    } else if (gpu_ns_out != NULL) {
        *gpu_ns_out = 0.0;
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static void enc_zero_u32(id<MTLComputeCommandEncoder> enc,
                         const phylo_gpu_cache *c, id<MTLBuffer> buf,
                         size_t off, uint32_t count)
{
    if (count == 0u) return;
    [enc setComputePipelineState:c->pso[K_ZERO_U32]];
    [enc setBuffer:buf offset:off atIndex:0];
    [enc setBytes:&count length:sizeof(count) atIndex:1];
    uint32_t n4 = div_up(count, 4u);
    uint32_t tg = n4 < PHYLO_TG ? n4 : PHYLO_TG;
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n4, tg), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(tg, 1u, 1u)];
}

static inline void merge_ssq_host(double sc0, double ss0, double sc1,
                                  double ss1, double *sc_out, double *ss_out)
{
    if (sc1 == 0.0) { *sc_out = sc0; *ss_out = ss0; return; }
    if (sc0 == 0.0) { *sc_out = sc1; *ss_out = ss1; return; }
    if (sc1 > sc0) {
        double r = sc0 / sc1;
        *sc_out = sc1;
        *ss_out = ss1 + ss0 * (r * r);
    } else {
        double r = sc1 / sc0;
        *sc_out = sc0;
        *ss_out = ss0 + ss1 * (r * r);
    }
}

// ---------------------------------------------------------------------------
// Composable Single-Command-Buffer Metal _encode Implementations
// (ALL validation, PSO checks & scratch pre-allocation happen BEFORE encoder!)
// ---------------------------------------------------------------------------

// 1. Trans Probs _encode
static bm_status encode_trans_internal(
    bm_gpu_phylo *ctx, id<MTLCommandBuffer> cb, bm_phylo_buf q_mat,
    bm_phylo_buf pi, bm_phylo_buf branch_lens, bm_phylo_buf rate_cats,
    bm_phylo_buf p_out, bm_phylo_buf dp_out, bm_phylo_buf d2p_out,
    bm_phylo_buf summary, const bm_phylo_trans_params *params, uint32_t b_start,
    uint32_t b_end, int want_summary, BmPhyloScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_phylo_trans_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> q_b = (__bridge id<MTLBuffer>)q_mat.buf;
    id<MTLBuffer> pi_b = (__bridge id<MTLBuffer>)pi.buf;
    id<MTLBuffer> bl_b = (__bridge id<MTLBuffer>)branch_lens.buf;
    id<MTLBuffer> rc_b = (__bridge id<MTLBuffer>)rate_cats.buf;
    id<MTLBuffer> po_b = (__bridge id<MTLBuffer>)p_out.buf;
    id<MTLBuffer> dp_b = (__bridge id<MTLBuffer>)dp_out.buf;
    id<MTLBuffer> d2_b = (__bridge id<MTLBuffer>)d2p_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    if (rc_b == nil && params->n_rates > 1u) return BM_ERR_ARG;
    const size_t q_len = (size_t)params->n_states * params->n_states * 4u;
    const size_t pi_len = (size_t)params->n_states * 4u;
    const size_t bl_len = (size_t)params->n_branches * 4u;
    const size_t rc_len = (size_t)params->n_rates * 4u;
    const size_t out_len = (size_t)params->n_branches * params->n_rates *
                           params->n_states * params->n_states * 4u;
    if (!check_range(q_b, q_mat.off, q_len) ||
        !check_range(bl_b, branch_lens.off, bl_len) ||
        !check_range(po_b, p_out.off, out_len)) {
        return BM_ERR_ARG;
    }
    if (pi_b != nil && !check_range(pi_b, pi.off, pi_len)) return BM_ERR_ARG;
    if (rc_b != nil && !check_range(rc_b, rate_cats.off, rc_len)) {
        return BM_ERR_ARG;
    }
    if (dp_b != nil && !check_range(dp_b, dp_out.off, out_len)) {
        return BM_ERR_ARG;
    }
    if (d2_b != nil && !check_range(d2_b, d2p_out.off, out_len)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, PHYLO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    phylo_mtl_range outs[4] = {
        {po_b, p_out.off, out_len},
        {dp_b, dp_out.off, dp_b != nil ? out_len : 0u},
        {d2_b, d2p_out.off, d2_b != nil ? out_len : 0u},
        {sum_b, summary.off, sum_b != nil ? PHYLO_SUM_BYTES : 0u},
    };
    phylo_mtl_range ins[4] = {
        {q_b, q_mat.off, q_len},
        {pi_b, pi.off, pi_b != nil ? pi_len : 0u},
        {bl_b, branch_lens.off, bl_len},
        {rc_b, rate_cats.off, rc_b != nil ? rc_len : 0u},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 4u)) return BM_ERR_ARG;

    const phylo_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, PHYLO_TG) ||
        !pso_fits(c, K_TRANS_DECOMP, PHYLO_TG) ||
        !pso_fits(c, K_TRANS_EVAL, 64u) ||
        !pso_fits(c, K_TRANS_RED_P1, PHYLO_TG) ||
        !pso_fits(c, K_TRANS_RED_P2, PHYLO_TG)) {
        return BM_ERR_METAL;
    }

    phylo_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = sizeof(PhyloQDecompG);
    need.priv[SC_1] = 256u * 16u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;

    BmPhyloScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint32_t span = b_end > b_start ? (b_end - b_start) : 0u;
    uint32_t rblk = span > 0u ? div_up(span * params->n_rates * params->n_states *
                                           params->n_states,
                                       PHYLO_TG)
                              : 1u;
    if (rblk > 256u) rblk = 256u;
    PhyloTransP tp = {params->n_states,
                      params->n_branches,
                      params->n_rates,
                      b_start,
                      b_end,
                      pi_b != nil ? 1u : 0u,
                      rc_b != nil ? 1u : 0u,
                      dp_b != nil ? 1u : 0u,
                      d2_b != nil ? 1u : 0u,
                      rblk,
                      0u,
                      0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);

    [enc setComputePipelineState:c->pso[K_TRANS_DECOMP]];
    [enc setBuffer:q_b offset:q_mat.off atIndex:0];
    [enc setBuffer:(pi_b != nil ? pi_b : sc->_priv[SC_DUMMY])
            offset:(pi_b != nil ? pi.off : 0u)
           atIndex:1];
    [enc setBuffer:(rc_b != nil ? rc_b : sc->_priv[SC_DUMMY])
            offset:(rc_b != nil ? rate_cats.off : 0u)
           atIndex:2];
    [enc setBuffer:bl_b offset:branch_lens.off atIndex:3];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];

    if (span > 0u) {
        [enc setComputePipelineState:c->pso[K_TRANS_EVAL]];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
        [enc setBuffer:bl_b offset:branch_lens.off atIndex:1];
        [enc setBuffer:(rc_b != nil ? rc_b : sc->_priv[SC_DUMMY])
                offset:(rc_b != nil ? rate_cats.off : 0u)
               atIndex:2];
        [enc setBuffer:po_b offset:p_out.off atIndex:3];
        [enc setBuffer:(dp_b != nil ? dp_b : sc->_priv[SC_DUMMY])
                offset:(dp_b != nil ? dp_out.off : 0u)
               atIndex:4];
        [enc setBuffer:(d2_b != nil ? d2_b : sc->_priv[SC_DUMMY])
                offset:(d2_b != nil ? d2p_out.off : 0u)
               atIndex:5];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
        [enc setBytes:&tp length:sizeof(tp) atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(span * params->n_rates, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];
    }

    if (want_summary || sum_b != nil) {
        [enc setComputePipelineState:c->pso[K_TRANS_RED_P1]];
        [enc setBuffer:po_b offset:p_out.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBytes:&tp length:sizeof(tp) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(rblk, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];

        uint32_t has_sum = sum_b != nil ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_TRANS_RED_P2]];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
                offset:(has_sum ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&tp length:sizeof(tp) atIndex:3];
        [enc setBytes:&has_sum length:sizeof(has_sum) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_phylo_trans_probs_f32_encode(
    bm_gpu_phylo *ctx, void *cb, bm_phylo_buf q_mat, bm_phylo_buf pi,
    bm_phylo_buf branch_lens, bm_phylo_buf rate_cats, bm_phylo_buf p_out,
    bm_phylo_buf dp_out, bm_phylo_buf d2p_out, bm_phylo_buf summary,
    const bm_phylo_trans_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_trans_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, q_mat, pi, branch_lens,
            rate_cats, p_out, dp_out, d2p_out, summary, params, 0u,
            params->n_branches, 0, NULL);
    }
}

// 2. Felsenstein Pruning _encode
static bm_status encode_fels_internal(
    bm_gpu_phylo *ctx, id<MTLCommandBuffer> cb, bm_phylo_buf ops,
    bm_phylo_buf tip_states, bm_phylo_buf site_weights,
    bm_phylo_buf trans_probs, bm_phylo_buf pi, bm_phylo_buf rate_weights,
    bm_phylo_buf site_logl_out, bm_phylo_buf summary,
    const bm_phylo_felsenstein_params *params, uint32_t s_start, uint32_t s_end,
    int want_summary, BmPhyloScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_phylo_felsenstein_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> ops_b = (__bridge id<MTLBuffer>)ops.buf;
    id<MTLBuffer> tip_b = (__bridge id<MTLBuffer>)tip_states.buf;
    id<MTLBuffer> sw_b = (__bridge id<MTLBuffer>)site_weights.buf;
    id<MTLBuffer> tp_b = (__bridge id<MTLBuffer>)trans_probs.buf;
    id<MTLBuffer> pi_b = (__bridge id<MTLBuffer>)pi.buf;
    id<MTLBuffer> rw_b = (__bridge id<MTLBuffer>)rate_weights.buf;
    id<MTLBuffer> sl_b = (__bridge id<MTLBuffer>)site_logl_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t n_int = params->n_taxa - 1u;
    const uint32_t n_nodes = 2u * params->n_taxa - 1u;
    const size_t ops_len = (size_t)n_int * sizeof(bm_phylo_postorder_op);
    const size_t tip_len = (size_t)params->n_taxa * params->n_sites;
    const size_t sw_len = (size_t)params->n_sites * 4u;
    const size_t p_len = (size_t)params->n_branches * params->n_rates *
                         params->n_states * params->n_states * 4u;
    const size_t pi_len = (size_t)params->n_states * 4u;
    const size_t rw_len = (size_t)params->n_rates * 4u;

    if (!check_range(ops_b, ops.off, ops_len) ||
        !check_range(tip_b, tip_states.off, tip_len) ||
        !check_range(tp_b, trans_probs.off, p_len) ||
        !check_range(pi_b, pi.off, pi_len) ||
        !check_range(sl_b, site_logl_out.off, sw_len)) {
        return BM_ERR_ARG;
    }
    if (sw_b != nil && !check_range(sw_b, site_weights.off, sw_len)) {
        return BM_ERR_ARG;
    }
    if (rw_b != nil && !check_range(rw_b, rate_weights.off, rw_len)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, PHYLO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    phylo_mtl_range outs[2] = {
        {sl_b, site_logl_out.off, sw_len},
        {sum_b, summary.off, sum_b != nil ? PHYLO_SUM_BYTES : 0u},
    };
    phylo_mtl_range ins[6] = {
        {ops_b, ops.off, ops_len},
        {tip_b, tip_states.off, tip_len},
        {sw_b, site_weights.off, sw_b != nil ? sw_len : 0u},
        {tp_b, trans_probs.off, p_len},
        {pi_b, pi.off, pi_len},
        {rw_b, rate_weights.off, rw_b != nil ? rw_len : 0u},
    };
    if (check_mtl_overlaps(outs, 2u, ins, 6u)) return BM_ERR_ARG;

    const phylo_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, PHYLO_TG) ||
        !pso_fits(c, K_FELS_SCHED, PHYLO_TG) ||
        !pso_fits(c, K_FELS_RED_P1, PHYLO_TG) ||
        !pso_fits(c, K_FELS_RED_P2, PHYLO_TG)) {
        return BM_ERR_METAL;
    }
    if (params->n_states == 4u) {
        if (!pso_fits(c, K_FELS_PREP_DNA, 64u) ||
            !pso_fits(c, K_FELS_DNA, PHYLO_TG)) {
            return BM_ERR_METAL;
        }
    } else {
        if (!pso_fits(c, K_FELS_PREP_AA, 64u) ||
            !pso_fits_sg32(c, K_FELS_AA_MMA, 128u) ||
            !pso_fits(c, K_FELS_AA_COMBINE, PHYLO_TG) ||
            [ctx->dev maxThreadgroupMemoryLength] < 30720u) {
            return BM_ERR_METAL;
        }
    }

    const uint32_t span = s_end > s_start ? (s_end - s_start) : 0u;
    const size_t ec_tot = (size_t)params->n_branches * params->n_rates;
    phylo_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)n_int * sizeof(PhyloSchedOpG);
    need.priv[SC_1] = (size_t)n_nodes * 7u * sizeof(uint32_t);
    if (params->n_states == 4u) {
        need.priv[SC_2] = ec_tot * 16u * 16u; // tip_lut float4[16]
        need.priv[SC_3] = ec_tot * 4u * 16u;  // p_col float4[4]
    } else {
        need.priv[SC_2] = ec_tot * 576u * 4u; // p_pad 24x24
        need.priv[SC_3] = ec_tot * 20u * 4u;  // aa_rowsum
        size_t cat_len = (size_t)(span > 0u ? span : 1u) * params->n_rates * 4u;
        need.priv[SC_4] = cat_len; // cat_dot
        need.priv[SC_5] = cat_len; // cat_exp
    }
    need.priv[SC_6] = 256u * 16u; // red blk
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;

    BmPhyloScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint32_t rblk = span > 0u ? div_up(span, PHYLO_TG) : 1u;
    if (rblk > 256u) rblk = 256u;
    PhyloFelsP fp = {params->n_taxa,
                     params->n_branches,
                     params->n_sites,
                     params->n_rates,
                     params->n_states,
                     s_start,
                     s_end,
                     sw_b != nil ? 1u : 0u,
                     rw_b != nil ? 1u : 0u,
                     rblk,
                     0u,
                     0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);

    [enc setComputePipelineState:c->pso[K_FELS_SCHED]];
    [enc setBuffer:ops_b offset:ops.off atIndex:0];
    [enc setBuffer:tp_b offset:trans_probs.off atIndex:1];
    [enc setBuffer:pi_b offset:pi.off atIndex:2];
    [enc setBuffer:(rw_b != nil ? rw_b : sc->_priv[SC_DUMMY])
            offset:(rw_b != nil ? rate_weights.off : 0u)
           atIndex:3];
    [enc setBuffer:(sw_b != nil ? sw_b : sc->_priv[SC_DUMMY])
            offset:(sw_b != nil ? site_weights.off : 0u)
           atIndex:4];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:6];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
    [enc setBytes:&fp length:sizeof(fp) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];

    if (span > 0u) {
        if (params->n_states == 4u) {
            [enc setComputePipelineState:c->pso[K_FELS_PREP_DNA]];
            [enc setBuffer:tp_b offset:trans_probs.off atIndex:0];
            [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:2];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
            [enc setBytes:&fp length:sizeof(fp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_up((uint32_t)ec_tot, 64u),
                                                  1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_FELS_DNA]];
            [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
            [enc setBuffer:tip_b offset:tip_states.off atIndex:1];
            [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
            [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:3];
            [enc setBuffer:pi_b offset:pi.off atIndex:4];
            [enc setBuffer:(rw_b != nil ? rw_b : sc->_priv[SC_DUMMY])
                    offset:(rw_b != nil ? rate_weights.off : 0u)
                   atIndex:5];
            [enc setBuffer:sl_b offset:site_logl_out.off atIndex:6];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
            [enc setBytes:&fp length:sizeof(fp) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(span, PHYLO_TG), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];
        } else {
            [enc setComputePipelineState:c->pso[K_FELS_PREP_AA]];
            [enc setBuffer:tp_b offset:trans_probs.off atIndex:0];
            [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:2];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
            [enc setBytes:&fp length:sizeof(fp) atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(div_up((uint32_t)ec_tot, 64u),
                                                  1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            const int use_mma32 = (params->n_taxa <= 512u &&
                                   pso_fits_sg32(c, K_FELS_AA_MMA32, 128u) &&
                                   [ctx->dev maxThreadgroupMemoryLength] >= 32768u);
            [enc setComputePipelineState:c->pso[use_mma32 ? K_FELS_AA_MMA32 : K_FELS_AA_MMA]];
            [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
            [enc setBuffer:tip_b offset:tip_states.off atIndex:1];
            [enc setBuffer:tp_b offset:trans_probs.off atIndex:2];
            [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:4];
            [enc setBuffer:pi_b offset:pi.off atIndex:5];
            [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:6];
            [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:7];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:8];
            [enc setBytes:&fp length:sizeof(fp) atIndex:9];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(span, use_mma32 ? 32u : 16u),
                                                  params->n_rates, 1u)
                threadsPerThreadgroup:MTLSizeMake(128u, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_FELS_AA_COMBINE]];
            [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:1];
            [enc setBuffer:(rw_b != nil ? rw_b : sc->_priv[SC_DUMMY])
                    offset:(rw_b != nil ? rate_weights.off : 0u)
                   atIndex:2];
            [enc setBuffer:sl_b offset:site_logl_out.off atIndex:3];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
            [enc setBytes:&fp length:sizeof(fp) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(span, PHYLO_TG), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];
        }
    }

    if (want_summary || sum_b != nil) {
        [enc setComputePipelineState:c->pso[K_FELS_RED_P1]];
        [enc setBuffer:sl_b offset:site_logl_out.off atIndex:0];
        [enc setBuffer:(sw_b != nil ? sw_b : sc->_priv[SC_DUMMY])
                offset:(sw_b != nil ? site_weights.off : 0u)
               atIndex:1];
        [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:2];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:3];
        [enc setBytes:&fp length:sizeof(fp) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(rblk, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];

        uint32_t has_sum = sum_b != nil ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_FELS_RED_P2]];
        [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
                offset:(has_sum ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&fp length:sizeof(fp) atIndex:3];
        [enc setBytes:&has_sum length:sizeof(has_sum) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_phylo_felsenstein_f32_encode(
    bm_gpu_phylo *ctx, void *cb, bm_phylo_buf ops, bm_phylo_buf tip_states,
    bm_phylo_buf site_weights, bm_phylo_buf trans_probs, bm_phylo_buf pi,
    bm_phylo_buf rate_weights, bm_phylo_buf site_logl_out, bm_phylo_buf summary,
    const bm_phylo_felsenstein_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_fels_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, ops, tip_states,
            site_weights, trans_probs, pi, rate_weights, site_logl_out, summary,
            params, 0u, params->n_sites, 0, NULL);
    }
}

// 3. NNI Score & Branch-Length NR _encode
static bm_status encode_nni_internal(
    bm_gpu_phylo *ctx, id<MTLCommandBuffer> cb, bm_phylo_buf ops,
    bm_phylo_buf tip_states, bm_phylo_buf site_weights, bm_phylo_buf q_mat,
    bm_phylo_buf pi, bm_phylo_buf branch_lens, bm_phylo_buf rate_cats,
    bm_phylo_buf rate_weights, bm_phylo_buf grad_out, bm_phylo_buf hess_out,
    bm_phylo_buf nni_delta_out, bm_phylo_buf opt_branch_lens_out,
    bm_phylo_buf nni_edges_out, bm_phylo_buf summary,
    const bm_phylo_nni_params *params, uint32_t s_start, uint32_t s_end,
    int run_nr, int want_summary, BmPhyloScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_phylo_nni_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> ops_b = (__bridge id<MTLBuffer>)ops.buf;
    id<MTLBuffer> tip_b = (__bridge id<MTLBuffer>)tip_states.buf;
    id<MTLBuffer> sw_b = (__bridge id<MTLBuffer>)site_weights.buf;
    id<MTLBuffer> q_b = (__bridge id<MTLBuffer>)q_mat.buf;
    id<MTLBuffer> pi_b = (__bridge id<MTLBuffer>)pi.buf;
    id<MTLBuffer> bl_b = (__bridge id<MTLBuffer>)branch_lens.buf;
    id<MTLBuffer> rc_b = (__bridge id<MTLBuffer>)rate_cats.buf;
    id<MTLBuffer> rw_b = (__bridge id<MTLBuffer>)rate_weights.buf;
    id<MTLBuffer> gr_b = (__bridge id<MTLBuffer>)grad_out.buf;
    id<MTLBuffer> hs_b = (__bridge id<MTLBuffer>)hess_out.buf;
    id<MTLBuffer> nd_b = (__bridge id<MTLBuffer>)nni_delta_out.buf;
    id<MTLBuffer> ob_b = (__bridge id<MTLBuffer>)opt_branch_lens_out.buf;
    id<MTLBuffer> ne_b = (__bridge id<MTLBuffer>)nni_edges_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    if (rc_b == nil && params->n_rates > 1u) return BM_ERR_ARG;
    const uint32_t E = params->n_branches;
    const uint32_t n_int = params->n_taxa - 1u;
    const uint32_t n_nodes = 2u * params->n_taxa - 1u;
    const uint32_t n_inner = params->n_taxa - 3u;
    const uint32_t S = params->n_states;
    const uint32_t C = params->n_rates;

    const size_t ops_len = (size_t)n_int * sizeof(bm_phylo_postorder_op);
    const size_t tip_len = (size_t)params->n_taxa * params->n_sites;
    const size_t sw_len = (size_t)params->n_sites * 4u;
    const size_t q_len = (size_t)S * S * 4u;
    const size_t pi_len = (size_t)S * 4u;
    const size_t e_len = (size_t)E * 4u;
    const size_t c_len = (size_t)C * 4u;
    const size_t nd_len = (size_t)(2u * n_inner) * 4u;
    const size_t ne_len = (size_t)n_inner * sizeof(bm_phylo_nni_edge);

    if (!check_range(ops_b, ops.off, ops_len) ||
        !check_range(tip_b, tip_states.off, tip_len) ||
        !check_range(q_b, q_mat.off, q_len) ||
        !check_range(pi_b, pi.off, pi_len) ||
        !check_range(bl_b, branch_lens.off, e_len) ||
        !check_range(gr_b, grad_out.off, e_len) ||
        !check_range(hs_b, hess_out.off, e_len) ||
        !check_range(nd_b, nni_delta_out.off, nd_len)) {
        return BM_ERR_ARG;
    }
    if (sw_b != nil && !check_range(sw_b, site_weights.off, sw_len)) return BM_ERR_ARG;
    if (rc_b != nil && !check_range(rc_b, rate_cats.off, c_len)) return BM_ERR_ARG;
    if (rw_b != nil && !check_range(rw_b, rate_weights.off, c_len)) return BM_ERR_ARG;
    if (ob_b != nil && !check_range(ob_b, opt_branch_lens_out.off, e_len)) return BM_ERR_ARG;
    if (ne_b != nil && !check_range(ne_b, nni_edges_out.off, ne_len)) return BM_ERR_ARG;
    if (sum_b != nil && !check_range(sum_b, summary.off, PHYLO_SUM_BYTES)) return BM_ERR_ARG;

    phylo_mtl_range outs[6] = {
        {gr_b, grad_out.off, e_len},
        {hs_b, hess_out.off, e_len},
        {nd_b, nni_delta_out.off, nd_len},
        {ob_b, opt_branch_lens_out.off, ob_b != nil ? e_len : 0u},
        {ne_b, nni_edges_out.off, ne_b != nil ? ne_len : 0u},
        {sum_b, summary.off, sum_b != nil ? PHYLO_SUM_BYTES : 0u},
    };
    phylo_mtl_range ins[8] = {
        {ops_b, ops.off, ops_len},
        {tip_b, tip_states.off, tip_len},
        {sw_b, site_weights.off, sw_b != nil ? sw_len : 0u},
        {q_b, q_mat.off, q_len},
        {pi_b, pi.off, pi_len},
        {bl_b, branch_lens.off, e_len},
        {rc_b, rate_cats.off, rc_b != nil ? c_len : 0u},
        {rw_b, rate_weights.off, rw_b != nil ? c_len : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 8u)) return BM_ERR_ARG;

    const phylo_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, PHYLO_TG) ||
        !pso_fits(c, K_TRANS_DECOMP, PHYLO_TG) ||
        !pso_fits(c, K_TRANS_EVAL, 64u) ||
        !pso_fits(c, K_NNI_TOPO, PHYLO_TG) ||
        !pso_fits(c, K_NNI_ROOT_TRANS, 64u) ||
        !pso_fits(c, K_NNI_PASS1, 64u) ||
        !pso_fits(c, K_NNI_REDUCE, PHYLO_TG) ||
        !pso_fits(c, K_NNI_NR_BUILD, 64u) ||
        !pso_fits(c, K_NNI_NR_EVAL, 64u) ||
        !pso_fits(c, K_NNI_NR_PICK, PHYLO_TG) ||
        !pso_fits(c, K_NNI_SUMMARY, PHYLO_TG)) {
        return BM_ERR_METAL;
    }

    const uint32_t span = s_end > s_start ? (s_end - s_start) : 0u;
    const uint32_t Bs = 32u;
    const int do_nr = (run_nr && ob_b != nil && params->n_nr_iters > 0u && span > 0u);
    const int use_dna_fast =
        (S == 4u && C <= 4u && pso_fits_sg32(c, K_NNI_PASS1_DNA, 32u));

    const size_t dna_clv_per_w = (size_t)(n_int + 14u) * C * Bs * 16u;
    const size_t dna_exp_per_w = (size_t)(n_int + 14u) * C * Bs * 4u;
    const size_t gen_clv_per_w = (size_t)Bs * 4u * n_nodes * C * S * 4u;
    const size_t gen_exp_per_w = (size_t)Bs * 3u * n_nodes * C * 4u;
    const size_t clv_per_w =
        (use_dna_fast && !do_nr) ? dna_clv_per_w
                                 : (gen_clv_per_w > dna_clv_per_w ? gen_clv_per_w : dna_clv_per_w);
    const size_t exp_per_w =
        (use_dna_fast && !do_nr) ? dna_exp_per_w
                                 : (gen_exp_per_w > dna_exp_per_w ? gen_exp_per_w : dna_exp_per_w);
    const size_t per_worker_bytes = clv_per_w + exp_per_w;
    uint32_t max_w = (uint32_t)((256ull << 20) / (per_worker_bytes > 0u ? per_worker_bytes : 1u));
    if (max_w < 1u) max_w = 1u;
    uint32_t w_cap = (use_dna_fast && !do_nr) ? 256u : 64u;
    if (max_w > w_cap) max_w = w_cap;
    uint32_t n_workers = span > 0u ? div_up(span, Bs) : 1u;
    if (n_workers > max_w) n_workers = max_w;

    const size_t p_slot_bytes = (size_t)(E + 1u) * C * S * S * 4u;
    const size_t dp_bytes = (size_t)E * C * S * S * 4u;
    const size_t w_stride = (size_t)(2u * E + 2u * n_inner + 1u);

    phylo_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = sizeof(PhyloQDecompG);
    need.priv[SC_1] = 64u; // NniTopoG
    need.priv[SC_2] = ((size_t)n_nodes * 9u + E) * sizeof(uint32_t);
    need.priv[SC_3] = ne_len;
    need.priv[SC_4] = p_slot_bytes;
    need.priv[SC_5] = dp_bytes;
    need.priv[SC_6] = dp_bytes;
    need.priv[SC_7] = (size_t)n_workers * clv_per_w;
    need.priv[SC_8] = (size_t)n_workers * exp_per_w;
    need.priv[SC_9] = (size_t)n_workers * w_stride * 4u;
    need.priv[SC_10] = (size_t)4u * E * 4u; // nr_state
    if (do_nr) {
        size_t cand_p_bytes = (size_t)E * PHYLO_NR_CANDS * C * S * S * 4u;
        need.priv[SC_11] = (size_t)E * PHYLO_NR_CANDS * 4u;
        need.priv[SC_12] = cand_p_bytes;
        need.priv[SC_13] = cand_p_bytes;
        need.priv[SC_14] = cand_p_bytes;
        need.priv[SC_15] = (size_t)n_workers * 3u * E * PHYLO_NR_CANDS * 4u;
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;

    BmPhyloScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const float tmin = params->min_branch_len > 0.0f ? params->min_branch_len : 1e-6f;
    const float tmax = params->max_branch_len > 0.0f ? params->max_branch_len : 10.0f;
    PhyloNniP np = {params->n_taxa, E, params->n_sites, C, S,
                    s_start, s_end, sw_b != nil ? 1u : 0u,
                    rc_b != nil ? 1u : 0u, rw_b != nil ? 1u : 0u,
                    ob_b != nil ? 1u : 0u, ne_b != nil ? 1u : 0u,
                    n_workers, Bs, 0u, params->n_nr_iters, tmin, tmax, 0u, 0u};
    PhyloTransP tp = {S, E, C, 0u, E, 1u, rc_b != nil ? 1u : 0u, 1u, 1u, 1u, 0u, 0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);

    // 1. Decompose Q & validate branch_lens / rate_cats
    [enc setComputePipelineState:c->pso[K_TRANS_DECOMP]];
    [enc setBuffer:q_b offset:q_mat.off atIndex:0];
    [enc setBuffer:pi_b offset:pi.off atIndex:1];
    [enc setBuffer:(rc_b != nil ? rc_b : sc->_priv[SC_DUMMY])
            offset:(rc_b != nil ? rate_cats.off : 0u)
           atIndex:2];
    [enc setBuffer:bl_b offset:branch_lens.off atIndex:3];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];

    // 2. Build topology & NNI edges on-device
    [enc setComputePipelineState:c->pso[K_NNI_TOPO]];
    [enc setBuffer:ops_b offset:ops.off atIndex:0];
    [enc setBuffer:(sw_b != nil ? sw_b : sc->_priv[SC_DUMMY])
            offset:(sw_b != nil ? site_weights.off : 0u)
           atIndex:1];
    [enc setBuffer:(rw_b != nil ? rw_b : sc->_priv[SC_DUMMY])
            offset:(rw_b != nil ? rate_weights.off : 0u)
           atIndex:2];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:5];
    [enc setBuffer:(ne_b != nil ? ne_b : sc->_priv[SC_DUMMY])
            offset:(ne_b != nil ? nni_edges_out.off : 0u)
           atIndex:6];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
    [enc setBytes:&np length:sizeof(np) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];

    // 3. Evaluate P, dP, d2P for all branches + merged root edge
    [enc setComputePipelineState:c->pso[K_TRANS_EVAL]];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
    [enc setBuffer:bl_b offset:branch_lens.off atIndex:1];
    [enc setBuffer:(rc_b != nil ? rc_b : sc->_priv[SC_DUMMY])
            offset:(rc_b != nil ? rate_cats.off : 0u)
           atIndex:2];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:5];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
    [enc setBytes:&tp length:sizeof(tp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(E * C, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_NNI_ROOT_TRANS]];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
    [enc setBuffer:bl_b offset:branch_lens.off atIndex:2];
    [enc setBuffer:(rc_b != nil ? rc_b : sc->_priv[SC_DUMMY])
            offset:(rc_b != nil ? rate_cats.off : 0u)
           atIndex:3];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
    [enc setBytes:&np length:sizeof(np) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(C, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    // 4. Persistent Pass-1 up/down CLVs + branch derivatives + all 2*(N-3) NNI moves
    if (span > 0u) {
        [enc setComputePipelineState:c->pso[use_dna_fast ? K_NNI_PASS1_DNA : K_NNI_PASS1]];
        [enc setBuffer:ops_b offset:ops.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:3];
        [enc setBuffer:tip_b offset:tip_states.off atIndex:4];
        [enc setBuffer:(sw_b != nil ? sw_b : sc->_priv[SC_DUMMY])
                offset:(sw_b != nil ? site_weights.off : 0u)
               atIndex:5];
        [enc setBuffer:pi_b offset:pi.off atIndex:6];
        [enc setBuffer:(rw_b != nil ? rw_b : sc->_priv[SC_DUMMY])
                offset:(rw_b != nil ? rate_weights.off : 0u)
               atIndex:7];
        [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:8];
        [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:9];
        [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:10];
        [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:11];
        [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:12];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:13];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:14];
        [enc setBytes:&np length:sizeof(np) atIndex:15];
        [enc dispatchThreadgroups:MTLSizeMake(n_workers, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(Bs, 1u, 1u)];

        uint32_t red_n = E > 2u * n_inner ? E : 2u * n_inner;
        [enc setComputePipelineState:c->pso[K_NNI_REDUCE]];
        [enc setBuffer:sc->_priv[SC_9] offset:0 atIndex:0];
        [enc setBuffer:bl_b offset:branch_lens.off atIndex:1];
        [enc setBuffer:gr_b offset:grad_out.off atIndex:2];
        [enc setBuffer:hs_b offset:hess_out.off atIndex:3];
        [enc setBuffer:nd_b offset:nni_delta_out.off atIndex:4];
        [enc setBuffer:sc->_priv[SC_10] offset:0 atIndex:5];
        [enc setBuffer:(ob_b != nil ? ob_b : sc->_priv[SC_DUMMY])
                offset:(ob_b != nil ? opt_branch_lens_out.off : 0u)
               atIndex:6];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
        [enc setBytes:&np length:sizeof(np) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(red_n, PHYLO_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];
    }

    // 5. Safeguarded monotonic Newton-Raphson passes inside the SAME CB
    if (do_nr) {
        for (uint32_t it = 0u; it < params->n_nr_iters; it++) {
            np.need_derivs = (it + 1u < params->n_nr_iters) ? 1u : 0u;
            [enc setComputePipelineState:c->pso[K_NNI_NR_BUILD]];
            [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_10] offset:0 atIndex:1];
            [enc setBuffer:(rc_b != nil ? rc_b : sc->_priv[SC_DUMMY])
                    offset:(rc_b != nil ? rate_cats.off : 0u)
                   atIndex:2];
            [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:3];
            [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:4];
            [enc setBuffer:sc->_priv[SC_13] offset:0 atIndex:5];
            [enc setBuffer:sc->_priv[SC_14] offset:0 atIndex:6];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
            [enc setBytes:&np length:sizeof(np) atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(E * PHYLO_NR_CANDS * C, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_NNI_NR_EVAL]];
            [enc setBuffer:ops_b offset:ops.off atIndex:0];
            [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
            [enc setBuffer:tip_b offset:tip_states.off atIndex:3];
            [enc setBuffer:(sw_b != nil ? sw_b : sc->_priv[SC_DUMMY])
                    offset:(sw_b != nil ? site_weights.off : 0u)
                   atIndex:4];
            [enc setBuffer:pi_b offset:pi.off atIndex:5];
            [enc setBuffer:(rw_b != nil ? rw_b : sc->_priv[SC_DUMMY])
                    offset:(rw_b != nil ? rate_weights.off : 0u)
                   atIndex:6];
            [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:7];
            [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:8];
            [enc setBuffer:sc->_priv[SC_13] offset:0 atIndex:9];
            [enc setBuffer:sc->_priv[SC_14] offset:0 atIndex:10];
            [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:11];
            [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:12];
            [enc setBuffer:sc->_priv[SC_15] offset:0 atIndex:13];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:14];
            [enc setBytes:&np length:sizeof(np) atIndex:15];
            [enc dispatchThreadgroups:MTLSizeMake(n_workers, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(Bs, 1u, 1u)];

            [enc setComputePipelineState:c->pso[K_NNI_NR_PICK]];
            [enc setBuffer:sc->_priv[SC_15] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:1];
            [enc setBuffer:sc->_priv[SC_10] offset:0 atIndex:2];
            [enc setBuffer:ob_b offset:opt_branch_lens_out.off atIndex:3];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
            [enc setBytes:&np length:sizeof(np) atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(div_up(E, PHYLO_TG), 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];
        }
    }

    if (want_summary || sum_b != nil) {
        uint32_t has_sum = sum_b != nil ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_NNI_SUMMARY]];
        [enc setBuffer:nd_b offset:nni_delta_out.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
                offset:(has_sum ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc setBytes:&has_sum length:sizeof(has_sum) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_phylo_nni_score_f32_encode(
    bm_gpu_phylo *ctx, void *cb, bm_phylo_buf ops, bm_phylo_buf tip_states,
    bm_phylo_buf site_weights, bm_phylo_buf q_mat, bm_phylo_buf pi,
    bm_phylo_buf branch_lens, bm_phylo_buf rate_cats, bm_phylo_buf rate_weights,
    bm_phylo_buf grad_out, bm_phylo_buf hess_out, bm_phylo_buf nni_delta_out,
    bm_phylo_buf opt_branch_lens_out, bm_phylo_buf nni_edges_out,
    bm_phylo_buf summary, const bm_phylo_nni_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_nni_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, ops, tip_states,
            site_weights, q_mat, pi, branch_lens, rate_cats, rate_weights,
            grad_out, hess_out, nni_delta_out, opt_branch_lens_out,
            nni_edges_out, summary, params, 0u, params->n_sites, 1, 0, NULL);
    }
}

// 4. Bit-Packed Pairwise Distance Matrix _encode
static bm_status encode_dist_internal(
    bm_gpu_phylo *ctx, id<MTLCommandBuffer> cb, bm_phylo_buf packed_seq,
    bm_phylo_buf dist_out, bm_phylo_buf summary,
    const bm_phylo_dist_params *params, uint32_t r_start, uint32_t r_end,
    int want_summary, BmPhyloScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_phylo_dist_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> ps_b = (__bridge id<MTLBuffer>)packed_seq.buf;
    id<MTLBuffer> do_b = (__bridge id<MTLBuffer>)dist_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t N = params->n_taxa;
    const uint32_t L = params->n_sites;
    const uint32_t nw = (L + 31u) / 32u;
    const size_t in_len =
        params->pack_fmt == BM_PHYLO_PACK_PLANAR
            ? ((size_t)N * 3u * nw * 4u)
            : ((size_t)N * ((L + 7u) / 8u) * 4u);
    const size_t out_len = (size_t)N * N * 4u;

    if (!check_range(ps_b, packed_seq.off, in_len) ||
        !check_range(do_b, dist_out.off, out_len)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, PHYLO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    phylo_mtl_range outs[2] = {
        {do_b, dist_out.off, out_len},
        {sum_b, summary.off, sum_b != nil ? PHYLO_SUM_BYTES : 0u},
    };
    phylo_mtl_range ins[1] = {{ps_b, packed_seq.off, in_len}};
    if (check_mtl_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

    const phylo_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, PHYLO_TG) ||
        !pso_fits(c, K_DIST_UNPACK4, PHYLO_TG) ||
        !pso_fits(c, K_DIST_TILED, PHYLO_TG) ||
        !pso_fits(c, K_DIST_RED_P1, PHYLO_TG) ||
        !pso_fits(c, K_DIST_RED_P2, PHYLO_TG)) {
        return BM_ERR_METAL;
    }

    phylo_need need;
    memset(&need, 0, sizeof need);
    if (params->pack_fmt == BM_PHYLO_PACK_4BIT) {
        need.priv[SC_0] = (size_t)N * 3u * nw * 4u;
    }
    need.priv[SC_1] = 256u * 16u;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;

    BmPhyloScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const uint32_t rem_bits = L & 31u;
    const uint32_t tail_mask =
        rem_bits == 0u ? 0xFFFFFFFFu : ((1u << rem_bits) - 1u);
    const uint32_t rspan = r_end > r_start ? (r_end - r_start) : 0u;
    uint32_t rblk = rspan > 0u ? div_up(rspan * N, PHYLO_TG) : 1u;
    if (rblk > 256u) rblk = 256u;
    PhyloDistP dp = {N, L, nw, tail_mask, (uint32_t)params->model,
                     r_start, r_end,
                     params->max_dist > 0.0f ? params->max_dist : 10.0f,
                     rblk, 0u, 0u, 0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);

    id<MTLBuffer> planar_b = ps_b;
    size_t planar_off = packed_seq.off;
    if (params->pack_fmt == BM_PHYLO_PACK_4BIT) {
        [enc setComputePipelineState:c->pso[K_DIST_UNPACK4]];
        [enc setBuffer:ps_b offset:packed_seq.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:1];
        [enc setBytes:&dp length:sizeof(dp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(nw, 16u), div_up(N, 16u), 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
        planar_b = sc->_priv[SC_0];
        planar_off = 0u;
    }

    if (rspan > 0u) {
        [enc setComputePipelineState:c->pso[K_DIST_TILED]];
        [enc setBuffer:planar_b offset:planar_off atIndex:0];
        [enc setBuffer:do_b offset:dist_out.off atIndex:1];
        [enc setBytes:&dp length:sizeof(dp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(N, 64u),
                                              div_up(rspan, 64u), 1u)
            threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];
    }

    if (want_summary || sum_b != nil) {
        [enc setComputePipelineState:c->pso[K_DIST_RED_P1]];
        [enc setBuffer:do_b offset:dist_out.off atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
        [enc setBytes:&dp length:sizeof(dp) atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(rblk, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];

        uint32_t has_sum = sum_b != nil ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_DIST_RED_P2]];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
                offset:(has_sum ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&dp length:sizeof(dp) atIndex:3];
        [enc setBytes:&has_sum length:sizeof(has_sum) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_phylo_dist_matrix_f32_encode(
    bm_gpu_phylo *ctx, void *cb, bm_phylo_buf packed_seq, bm_phylo_buf dist_out,
    bm_phylo_buf summary, const bm_phylo_dist_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_dist_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, packed_seq, dist_out,
            summary, params, 0u, params->n_taxa, 0, NULL);
    }
}

// 5. Single-CB Exact Saitou-Nei Neighbor-Joining / UPGMA _encode
static bm_status encode_nj_internal(
    bm_gpu_phylo *ctx, id<MTLCommandBuffer> cb, bm_phylo_buf dist_mat,
    bm_phylo_buf merges_out, bm_phylo_buf summary,
    const bm_phylo_nj_params *params, int want_summary,
    BmPhyloScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_phylo_nj_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> dm_b = (__bridge id<MTLBuffer>)dist_mat.buf;
    id<MTLBuffer> mg_b = (__bridge id<MTLBuffer>)merges_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    const uint32_t N = params->n_taxa;
    const size_t d_len = (size_t)N * N * 4u;
    const size_t m_len = (size_t)(N - 1u) * sizeof(bm_phylo_nj_merge);
    if (!check_range(dm_b, dist_mat.off, d_len) ||
        !check_range(mg_b, merges_out.off, m_len)) {
        return BM_ERR_ARG;
    }
    if (sum_b != nil && !check_range(sum_b, summary.off, PHYLO_SUM_BYTES)) {
        return BM_ERR_ARG;
    }
    phylo_mtl_range outs[2] = {
        {mg_b, merges_out.off, m_len},
        {sum_b, summary.off, sum_b != nil ? PHYLO_SUM_BYTES : 0u},
    };
    phylo_mtl_range ins[1] = {{dm_b, dist_mat.off, d_len}};
    if (check_mtl_overlaps(outs, 2u, ins, 1u)) return BM_ERR_ARG;

    const phylo_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, PHYLO_TG) ||
        !pso_fits(c, K_NJ_INIT, PHYLO_TG) ||
        !pso_fits(c, K_NJ_ROWSUM, PHYLO_TG) ||
        !pso_fits(c, K_NJ_QMIN_P1, PHYLO_TG) ||
        !pso_fits(c, K_NJ_REDUCE_UPDATE, PHYLO_TG) ||
        !pso_fits_sg32(c, K_NJ_FINISH_TG, PHYLO_TG) ||
        !pso_fits(c, K_NJ_SUMMARY, PHYLO_TG) ||
        [ctx->dev maxThreadgroupMemoryLength] < 32768u) {
        return BM_ERR_METAL;
    }

    const uint32_t stride = (N + 3u) & ~3u;
    phylo_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)N * stride * 4u; // D_work
    need.priv[SC_1] = (size_t)stride * 4u;     // r
    need.priv[SC_2] = (size_t)N * 4u;          // cid
    need.priv[SC_3] = (size_t)N * 4u;          // csize
    need.priv[SC_4] = (size_t)N * 4u;          // cheight
    need.priv[SC_5] = (size_t)N * 4u;          // tmp_new
    need.priv[SC_6] = (size_t)N * 4u;          // tmp_last
    need.priv[SC_7] = 128u * sizeof(PhyloNjCandG); // blk_out
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;

    BmPhyloScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const uint32_t is_upgma = params->method == BM_PHYLO_TREE_UPGMA ? 1u : 0u;
    const uint32_t clamp_neg =
        (params->flags & BM_PHYLO_NJ_FLAG_CLAMP_NEG) != 0u ? 1u : 0u;
    PhyloNjP np = {N, stride, N, 0u, is_upgma, clamp_neg, 1u, 0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);

    [enc setComputePipelineState:c->pso[K_NJ_INIT]];
    [enc setBuffer:dm_b offset:dist_mat.off atIndex:0];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
    [enc setBytes:&np length:sizeof(np) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(stride, 16u), div_up(N, 16u), 1u)
        threadsPerThreadgroup:MTLSizeMake(16u, 16u, 1u)];

    uint32_t n = N, step = 0u;
    if (!is_upgma && n > 120u) {
        [enc setComputePipelineState:c->pso[K_NJ_ROWSUM]];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];
    }

    while (n > 120u) {
        if (!is_upgma && step > 0u && (step & 63u) == 0u) {
            np.n = n; np.step = step;
            [enc setComputePipelineState:c->pso[K_NJ_ROWSUM]];
            [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
            [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
            [enc setBytes:&np length:sizeof(np) atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(n, 1u, 1u)
                threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];
        }
        uint32_t nblk = div_up(n >> 1, 2u);
        if (nblk < 1u) nblk = 1u;
        if (nblk > 128u) nblk = 128u;
        np.n = n; np.step = step; np.n_blocks = nblk;

        [enc setComputePipelineState:c->pso[K_NJ_QMIN_P1]];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc setBytes:&np length:sizeof(np) atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nblk, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];

        [enc setComputePipelineState:c->pso[K_NJ_REDUCE_UPDATE]];
        [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:0];
        [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:1];
        [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:2];
        [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:3];
        [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:4];
        [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:5];
        [enc setBuffer:sc->_priv[SC_5] offset:0 atIndex:6];
        [enc setBuffer:sc->_priv[SC_6] offset:0 atIndex:7];
        [enc setBuffer:mg_b offset:merges_out.off atIndex:8];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:9];
        [enc setBytes:&np length:sizeof(np) atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];

        n--;
        step++;
    }

    // Finish remaining n <= 64 clusters inside TG SRAM in ONE dispatch!
    np.n = n; np.step = step;
    [enc setComputePipelineState:c->pso[K_NJ_FINISH_TG]];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:4];
    [enc setBuffer:mg_b offset:merges_out.off atIndex:5];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
    [enc setBytes:&np length:sizeof(np) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];

    if (want_summary || sum_b != nil) {
        uint32_t has_sum = sum_b != nil ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_NJ_SUMMARY]];
        [enc setBuffer:mg_b offset:merges_out.off atIndex:0];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:1];
        [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
                offset:(has_sum ? summary.off : 0u)
               atIndex:2];
        [enc setBytes:&np length:sizeof(np) atIndex:3];
        [enc setBytes:&has_sum length:sizeof(has_sum) atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_phylo_neighbor_join_f32_encode(
    bm_gpu_phylo *ctx, void *cb, bm_phylo_buf dist_mat, bm_phylo_buf merges_out,
    bm_phylo_buf summary, const bm_phylo_nj_params *params)
{
    @autoreleasepool {
        return encode_nj_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, dist_mat, merges_out,
            summary, params, 0, NULL);
    }
}

// 6. Batched Diploid Wright-Fisher Simulator _encode
static bm_status encode_wf_internal(
    bm_gpu_phylo *ctx, id<MTLCommandBuffer> cb, bm_phylo_buf init_freq,
    bm_phylo_buf mig_mat, bm_phylo_buf final_freq_out,
    bm_phylo_buf het_traj_out, bm_phylo_buf sfs_out, bm_phylo_buf traj_out,
    bm_phylo_buf summary, const bm_phylo_wf_params *params, uint32_t b_start,
    uint32_t b_end, int normalize_het, int want_summary,
    BmPhyloScratch **sc_keep)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    if (ctx == NULL || cb == nil) return BM_ERR_ARG;
    bm_status st = bm_phylo_wf_params_check(params);
    if (st != BM_OK) return st;

    id<MTLBuffer> if_b = (__bridge id<MTLBuffer>)init_freq.buf;
    id<MTLBuffer> mg_b = (__bridge id<MTLBuffer>)mig_mat.buf;
    id<MTLBuffer> ff_b = (__bridge id<MTLBuffer>)final_freq_out.buf;
    id<MTLBuffer> ht_b = (__bridge id<MTLBuffer>)het_traj_out.buf;
    id<MTLBuffer> sf_b = (__bridge id<MTLBuffer>)sfs_out.buf;
    id<MTLBuffer> tr_b = (__bridge id<MTLBuffer>)traj_out.buf;
    id<MTLBuffer> sum_b = (__bridge id<MTLBuffer>)summary.buf;

    if (sf_b != nil && params->n_sfs_bins == 0u) return BM_ERR_ARG;
    const size_t pop_len = (size_t)params->n_loci * params->n_demes * 4u;
    const size_t mig_len = (size_t)params->n_demes * params->n_demes * 4u;
    const size_t het_len = (size_t)(params->n_gens + 1u) * 4u;
    const size_t sfs_len = (size_t)params->n_sfs_bins * 4u;
    uint64_t traj_len64 = 0ull;
    if (tr_b != nil &&
        (mul_u64_ovf(params->n_loci, (uint64_t)(params->n_gens + 1u),
                     &traj_len64) ||
         mul_u64_ovf(traj_len64, (uint64_t)params->n_demes * 4ull,
                     &traj_len64) ||
         traj_len64 > (uint64_t)UINT32_MAX)) {
        return BM_ERR_RANGE;
    }
    const size_t traj_len = (size_t)traj_len64;

    if (!check_range(if_b, init_freq.off, pop_len) ||
        !check_range(ff_b, final_freq_out.off, pop_len)) {
        return BM_ERR_ARG;
    }
    if (mg_b != nil && !check_range(mg_b, mig_mat.off, mig_len)) return BM_ERR_ARG;
    if (ht_b != nil && !check_range(ht_b, het_traj_out.off, het_len)) return BM_ERR_ARG;
    if (sf_b != nil && !check_range(sf_b, sfs_out.off, sfs_len)) return BM_ERR_ARG;
    if (tr_b != nil && !check_range(tr_b, traj_out.off, traj_len)) return BM_ERR_ARG;
    if (sum_b != nil && !check_range(sum_b, summary.off, PHYLO_SUM_BYTES)) return BM_ERR_ARG;

    phylo_mtl_range outs[5] = {
        {ff_b, final_freq_out.off, pop_len},
        {ht_b, het_traj_out.off, ht_b != nil ? het_len : 0u},
        {sf_b, sfs_out.off, sf_b != nil ? sfs_len : 0u},
        {tr_b, traj_out.off, tr_b != nil ? traj_len : 0u},
        {sum_b, summary.off, sum_b != nil ? PHYLO_SUM_BYTES : 0u},
    };
    phylo_mtl_range ins[2] = {
        {if_b, init_freq.off, pop_len},
        {mg_b, mig_mat.off, mg_b != nil ? mig_len : 0u},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

    const phylo_gpu_cache *c = lazy_cache_get(ctx);
    if (!pso_fits(c, K_ZERO_U32, PHYLO_TG) ||
        !pso_fits(c, K_WF_VALIDATE, PHYLO_TG) ||
        !pso_fits_sg32(c, K_WF_SIM, PHYLO_TG) ||
        !pso_fits(c, K_WF_FINALIZE, PHYLO_TG)) {
        return BM_ERR_METAL;
    }

    phylo_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;
    need.sh[SH_AUX0] = 64u; // cnt_fl [fix, loss]
    if (ht_b != nil || !normalize_het) need.sh[SH_AUX1] = het_len; // het_acc
    if (sf_b != nil && !normalize_het) need.sh[SH_AUX2] = sfs_len; // partial sfs
    BmPhyloScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    const uint32_t span = b_end > b_start ? (b_end - b_start) : 0u;
    PhyloWfP wp = {params->n_loci,
                   params->n_gens,
                   params->n_demes,
                   params->n_e,
                   params->sel_s,
                   params->dom_h,
                   params->mut_u,
                   params->mut_v,
                   params->n_sfs_bins,
                   (uint32_t)(params->seed & 0xFFFFFFFFull),
                   (uint32_t)(params->seed >> 32),
                   b_start,
                   b_end,
                   mg_b != nil ? 1u : 0u,
                   ht_b != nil ? 1u : 0u,
                   sf_b != nil ? 1u : 0u,
                   tr_b != nil ? 1u : 0u,
                   1u,
                   0u,
                   0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);
    enc_zero_u32(enc, c, sc->_sh[SH_AUX0], 0u, 4u);
    if (ht_b != nil) enc_zero_u32(enc, c, sc->_sh[SH_AUX1], 0u, params->n_gens + 1u);
    id<MTLBuffer> sfs_dst = sf_b;
    size_t sfs_dst_off = sf_b != nil ? sfs_out.off : 0u;
    if (sf_b != nil && !normalize_het) {
        sfs_dst = sc->_sh[SH_AUX2];
        sfs_dst_off = 0u;
    }
    if (sfs_dst != nil && params->n_sfs_bins > 0u) {
        enc_zero_u32(enc, c, sfs_dst, sfs_dst_off, params->n_sfs_bins);
    }

    uint32_t val_n = span * params->n_demes;
    if (val_n == 0u) val_n = 1u;
    [enc setComputePipelineState:c->pso[K_WF_VALIDATE]];
    [enc setBuffer:if_b offset:init_freq.off atIndex:0];
    [enc setBuffer:(mg_b != nil ? mg_b : sc->_priv[SC_DUMMY])
            offset:(mg_b != nil ? mig_mat.off : 0u)
           atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:2];
    [enc setBytes:&wp length:sizeof(wp) atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(val_n, PHYLO_TG), 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];

    if (span > 0u) {
        [enc setComputePipelineState:c->pso[K_WF_SIM]];
        [enc setBuffer:if_b offset:init_freq.off atIndex:0];
        [enc setBuffer:(mg_b != nil ? mg_b : sc->_priv[SC_DUMMY])
                offset:(mg_b != nil ? mig_mat.off : 0u)
               atIndex:1];
        [enc setBuffer:ff_b offset:final_freq_out.off atIndex:2];
        [enc setBuffer:(ht_b != nil ? sc->_sh[SH_AUX1] : sc->_priv[SC_DUMMY])
                offset:0
               atIndex:3];
        [enc setBuffer:(sfs_dst != nil ? sfs_dst : sc->_priv[SC_DUMMY])
                offset:sfs_dst_off
               atIndex:4];
        [enc setBuffer:(tr_b != nil ? tr_b : sc->_priv[SC_DUMMY])
                offset:(tr_b != nil ? traj_out.off : 0u)
               atIndex:5];
        [enc setBuffer:sc->_sh[SH_AUX0] offset:0 atIndex:6];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
        [enc setBytes:&wp length:sizeof(wp) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(div_up(span, PHYLO_TG), 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];
    }

    if (want_summary || sum_b != nil || (ht_b != nil && normalize_het)) {
        uint32_t has_sum = sum_b != nil ? 1u : 0u;
        uint32_t norm_h = normalize_het ? 1u : 0u;
        [enc setComputePipelineState:c->pso[K_WF_FINALIZE]];
        [enc setBuffer:ff_b offset:final_freq_out.off atIndex:0];
        [enc setBuffer:(ht_b != nil ? sc->_sh[SH_AUX1] : sc->_priv[SC_DUMMY])
                offset:0
               atIndex:1];
        [enc setBuffer:(ht_b != nil ? ht_b : sc->_priv[SC_DUMMY])
                offset:(ht_b != nil ? het_traj_out.off : 0u)
               atIndex:2];
        [enc setBuffer:sc->_sh[SH_AUX0] offset:0 atIndex:3];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:4];
        [enc setBuffer:(has_sum ? sum_b : sc->_priv[SC_DUMMY])
                offset:(has_sum ? summary.off : 0u)
               atIndex:5];
        [enc setBytes:&wp length:sizeof(wp) atIndex:6];
        [enc setBytes:&has_sum length:sizeof(has_sum) atIndex:7];
        [enc setBytes:&norm_h length:sizeof(norm_h) atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
            threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];
    }

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    if (sc_keep != NULL) *sc_keep = sc;
    else [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_phylo_wf_sim_f32_encode(
    bm_gpu_phylo *ctx, void *cb, bm_phylo_buf init_freq, bm_phylo_buf mig_mat,
    bm_phylo_buf final_freq_out, bm_phylo_buf het_traj_out,
    bm_phylo_buf sfs_out, bm_phylo_buf traj_out, bm_phylo_buf summary,
    const bm_phylo_wf_params *params)
{
    @autoreleasepool {
        if (params == NULL) return BM_ERR_ARG;
        return encode_wf_internal(
            ctx, (__bridge id<MTLCommandBuffer>)cb, init_freq, mig_mat,
            final_freq_out, het_traj_out, sfs_out, traj_out, summary, params,
            0u, params->n_loci, 1, 0, NULL);
    }
}

// ---------------------------------------------------------------------------
// Synchronous GPU / CPU / AUTO / Whole-Machine HETERO Entry Points
// Strict MTLStorageModePrivate matrix:
//   - BM_PHYLO_CPU & BM_PHYLO_HETERO: reject Private on EVERY active slot (BM_ERR_ARG)
//   - BM_PHYLO_GPU & BM_PHYLO_AUTO:   accept Private cleanly (AUTO routes to GPU)
// ---------------------------------------------------------------------------

static bm_status validate_sync_mode_bufs(const bm_gpu_phylo *ctx,
                                         const bm_phylo_buf *bufs, size_t cnt,
                                         int *has_priv_out)
{
    if (ctx == NULL) return BM_ERR_ARG;
    int priv = any_private_bufs(bufs, cnt);
    if (priv && (ctx->mode == BM_PHYLO_CPU || ctx->mode == BM_PHYLO_HETERO)) {
        return BM_ERR_ARG;
    }
    if (has_priv_out != NULL) *has_priv_out = priv;
    return BM_OK;
}

// 1. Synchronous Trans Probs
bm_status bm_gpu_phylo_trans_probs_f32(
    bm_gpu_phylo *ctx, bm_phylo_buf q_mat, bm_phylo_buf pi,
    bm_phylo_buf branch_lens, bm_phylo_buf rate_cats, bm_phylo_buf p_out,
    bm_phylo_buf dp_out, bm_phylo_buf d2p_out,
    const bm_phylo_trans_params *params, bm_phylo_info *info)
{
    @autoreleasepool {
        bm_status st = bm_phylo_trans_params_check(params);
        if (st != BM_OK) return st;
        bm_phylo_buf all[7] = {q_mat, pi, branch_lens, rate_cats,
                               p_out, dp_out, d2p_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 7u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t E = params->n_branches;
        const size_t q_len = (size_t)params->n_states * params->n_states * 4u;
        const size_t pi_len = (size_t)params->n_states * 4u;
        const size_t bl_len = (size_t)E * 4u;
        const size_t rc_len = (size_t)params->n_rates * 4u;
        const size_t out_len = (size_t)E * params->n_rates * params->n_states *
                               params->n_states * 4u;
        if (rate_cats.buf == NULL && params->n_rates > 1u) return BM_ERR_ARG;
        if (!check_range((__bridge id<MTLBuffer>)q_mat.buf, q_mat.off, q_len) ||
            !check_range((__bridge id<MTLBuffer>)branch_lens.buf, branch_lens.off, bl_len) ||
            !check_range((__bridge id<MTLBuffer>)p_out.buf, p_out.off, out_len)) {
            return BM_ERR_ARG;
        }
        if (pi.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)pi.buf, pi.off, pi_len)) {
            return BM_ERR_ARG;
        }
        if (rate_cats.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)rate_cats.buf, rate_cats.off, rc_len)) {
            return BM_ERR_ARG;
        }
        if (dp_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)dp_out.buf, dp_out.off, out_len)) {
            return BM_ERR_ARG;
        }
        if (d2p_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)d2p_out.buf, d2p_out.off, out_len)) {
            return BM_ERR_ARG;
        }

        bm_phylo_mode eff = ctx->mode;
        if (eff == BM_PHYLO_AUTO) {
            if (has_priv) eff = BM_PHYLO_GPU;
            else eff = ((uint64_t)E * params->n_rates * params->n_states *
                            params->n_states >= 32768ull)
                           ? BM_PHYLO_GPU
                           : BM_PHYLO_CPU;
        }

        if (eff == BM_PHYLO_CPU) {
            return bm_cpu_phylo_trans_probs_f32(
                (const float *)shared_ptr(q_mat), (const float *)shared_ptr(pi),
                (const float *)shared_ptr(branch_lens),
                (const float *)shared_ptr(rate_cats),
                (float *)shared_ptr(p_out), (float *)shared_ptr(dp_out),
                (float *)shared_ptr(d2p_out), params, info);
        }

        const uint64_t key = phylo_shape_key(
            POP_TRANS, E, params->n_rates, params->n_states,
            (dp_out.buf != NULL ? 1ull : 0ull) | (d2p_out.buf != NULL ? 2ull : 0ull));
        uint32_t split = E;
        int is_probe = 0;
        if (eff == BM_PHYLO_HETERO) {
            double frac = hetero_choose_frac(ctx, POP_TRANS, key, 0.70, &is_probe);
            uint64_t step = cacheline_step_u64((uint64_t)params->n_rates *
                                               params->n_states *
                                               params->n_states * 4ull);
            if (frac <= 0.0) {
                split = 0u;
            } else if (frac >= 1.0) {
                split = E;
            } else {
                split = choose_aligned_split(E, frac, step);
                if (split == 0u) split = E;
            }
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_phylo_trans_probs_f32(
                (const float *)shared_ptr(q_mat), (const float *)shared_ptr(pi),
                (const float *)shared_ptr(branch_lens),
                (const float *)shared_ptr(rate_cats),
                (float *)shared_ptr(p_out), (float *)shared_ptr(dp_out),
                (float *)shared_ptr(d2p_out), params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_PHYLO_HETERO) {
                hetero_record(ctx, POP_TRANS, key, 0u, E, 0.0, (double)dt,
                              (double)dt, 0.70);
            }
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmPhyloScratch *sc = nil;
        const int want_sum = (info != NULL);
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_trans_internal(ctx, cb, q_mat, pi, branch_lens, rate_cats,
                                   p_out, dp_out, d2p_out,
                                   (bm_phylo_buf){NULL, 0u}, params, 0u, split,
                                   want_sum, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t cpu_ns = 0ull;
        if (split < E) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_phylo_cpu_trans_range(
                (const float *)shared_ptr(q_mat), (const float *)shared_ptr(pi),
                (const float *)shared_ptr(branch_lens),
                (const float *)shared_ptr(rate_cats),
                (float *)shared_ptr(p_out), (float *)shared_ptr(dp_out),
                (float *)shared_ptr(d2p_out), params, split, E, &c_sc, &c_ss,
                &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        PhyloStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status gst = flags_to_status(hs.status_flags);
        bm_status fin = merge_err(gst, cst);
        if (fin != BM_OK) return fin;

        if (eff == BM_PHYLO_HETERO) {
            hetero_record(ctx, POP_TRANS, key, split, E - split,
                          gpu_ns > 0.0 ? gpu_ns : (double)wall_ns,
                          (double)cpu_ns, (double)wall_ns, 0.70);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = E - split;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss,
                           &m_sc, &m_ss);
            uint64_t cnt = (uint64_t)E * params->n_rates * params->n_states *
                           params->n_states;
            info->output_rms =
                (cnt > 0ull && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)cnt)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}

// 2. Synchronous Felsenstein Pruning
bm_status bm_gpu_phylo_felsenstein_f32(
    bm_gpu_phylo *ctx, bm_phylo_buf ops, bm_phylo_buf tip_states,
    bm_phylo_buf site_weights, bm_phylo_buf trans_probs, bm_phylo_buf pi,
    bm_phylo_buf rate_weights, bm_phylo_buf site_logl_out,
    double *total_logl_out, const bm_phylo_felsenstein_params *params,
    bm_phylo_info *info)
{
    @autoreleasepool {
        bm_status st = bm_phylo_felsenstein_params_check(params);
        if (st != BM_OK) return st;
        bm_phylo_buf all[7] = {ops, tip_states, site_weights, trans_probs,
                               pi, rate_weights, site_logl_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 7u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t S_sites = params->n_sites;
        const size_t ops_len =
            (size_t)(params->n_taxa - 1u) * sizeof(bm_phylo_postorder_op);
        const size_t tip_len = (size_t)params->n_taxa * S_sites;
        const size_t sw_len = (size_t)S_sites * 4u;
        const size_t p_len = (size_t)params->n_branches * params->n_rates *
                             params->n_states * params->n_states * 4u;
        const size_t pi_len = (size_t)params->n_states * 4u;
        const size_t rw_len = (size_t)params->n_rates * 4u;

        if (!check_range((__bridge id<MTLBuffer>)ops.buf, ops.off, ops_len) ||
            !check_range((__bridge id<MTLBuffer>)tip_states.buf, tip_states.off, tip_len) ||
            !check_range((__bridge id<MTLBuffer>)trans_probs.buf, trans_probs.off, p_len) ||
            !check_range((__bridge id<MTLBuffer>)pi.buf, pi.off, pi_len) ||
            !check_range((__bridge id<MTLBuffer>)site_logl_out.buf, site_logl_out.off, sw_len)) {
            return BM_ERR_ARG;
        }
        if (site_weights.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)site_weights.buf, site_weights.off, sw_len)) {
            return BM_ERR_ARG;
        }
        if (rate_weights.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)rate_weights.buf, rate_weights.off, rw_len)) {
            return BM_ERR_ARG;
        }

        bm_phylo_mode eff = ctx->mode;
        if (eff == BM_PHYLO_AUTO) {
            if (has_priv) eff = BM_PHYLO_GPU;
            else eff = ((uint64_t)params->n_taxa * S_sites * params->n_rates *
                            params->n_states >= 131072ull)
                           ? BM_PHYLO_GPU
                           : BM_PHYLO_CPU;
        }

        if (eff == BM_PHYLO_CPU) {
            return bm_cpu_phylo_felsenstein_f32(
                (const bm_phylo_postorder_op *)shared_ptr(ops),
                (const uint8_t *)shared_ptr(tip_states),
                (const float *)shared_ptr(site_weights),
                (const float *)shared_ptr(trans_probs),
                (const float *)shared_ptr(pi),
                (const float *)shared_ptr(rate_weights),
                (float *)shared_ptr(site_logl_out), total_logl_out, params, info);
        }

        const uint64_t key = phylo_shape_key(
            POP_FELS, params->n_taxa, S_sites, params->n_rates, params->n_states);
        const double init_f = (params->n_states == 20u) ? 0.80 : 0.75;
        uint32_t split = S_sites;
        int is_probe = 0;
        if (eff == BM_PHYLO_HETERO) {
            double frac = hetero_choose_frac(ctx, POP_FELS, key, init_f, &is_probe);
            uint64_t step = cacheline_step_u64(4ull); // 32 sites = 128 B
            if (frac <= 0.0) {
                split = 0u;
            } else if (frac >= 1.0) {
                split = S_sites;
            } else {
                split = choose_aligned_split(S_sites, frac, step);
                if (split == 0u) split = S_sites;
            }
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_phylo_felsenstein_f32(
                (const bm_phylo_postorder_op *)shared_ptr(ops),
                (const uint8_t *)shared_ptr(tip_states),
                (const float *)shared_ptr(site_weights),
                (const float *)shared_ptr(trans_probs),
                (const float *)shared_ptr(pi),
                (const float *)shared_ptr(rate_weights),
                (float *)shared_ptr(site_logl_out), total_logl_out, params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_PHYLO_HETERO) {
                hetero_record(ctx, POP_FELS, key, 0u, S_sites, 0.0, (double)dt,
                              (double)dt, init_f);
            }
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmPhyloScratch *sc = nil;
        const int want_sum = (info != NULL || total_logl_out != NULL);
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_fels_internal(ctx, cb, ops, tip_states, site_weights,
                                  trans_probs, pi, rate_weights, site_logl_out,
                                  (bm_phylo_buf){NULL, 0u}, params, 0u, split,
                                  want_sum, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_tot = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t cpu_ns = 0ull;
        if (split < S_sites) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_phylo_cpu_felsenstein_range(
                (const bm_phylo_postorder_op *)shared_ptr(ops),
                (const uint8_t *)shared_ptr(tip_states),
                (const float *)shared_ptr(site_weights),
                (const float *)shared_ptr(trans_probs),
                (const float *)shared_ptr(pi),
                (const float *)shared_ptr(rate_weights),
                (float *)shared_ptr(site_logl_out), params, split, S_sites,
                &c_tot, &c_sc, &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        PhyloStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status gst = flags_to_status(hs.status_flags);
        bm_status fin = merge_err(gst, cst);
        if (fin != BM_OK) return fin;

        if (eff == BM_PHYLO_HETERO) {
            hetero_record(ctx, POP_FELS, key, split, S_sites - split,
                          gpu_ns > 0.0 ? gpu_ns : (double)wall_ns,
                          (double)cpu_ns, (double)wall_ns, init_f);
        }
        double tot_ll = (double)hs.total + c_tot;
        // For shared outputs with total_logl_out requested, sum in double for full accuracy
        if (total_logl_out != NULL && !has_priv) {
            const float *sl = (const float *)shared_ptr(site_logl_out);
            const float *sw = (const float *)shared_ptr(site_weights);
            double acc = 0.0;
            for (uint32_t s = 0u; s < split; s++) {
                if (isfinite(sl[s])) {
                    acc += (sw != NULL ? (double)sw[s] : 1.0) * (double)sl[s];
                }
            }
            tot_ll = acc + c_tot;
        }
        if (total_logl_out != NULL) *total_logl_out = tot_ll;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = S_sites - split;
            info->total_value = tot_ll;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss,
                           &m_sc, &m_ss);
            info->output_rms =
                (S_sites > 0u && m_sc > 0.0)
                    ? (m_sc * sqrt(m_ss / (double)S_sites))
                    : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}

// Helper for HETERO NR candidate evaluation on GPU sites [0, split)
static bm_status gpu_nni_eval_cands_slice(
    bm_gpu_phylo *ctx, bm_phylo_buf ops, bm_phylo_buf tip_states,
    bm_phylo_buf site_weights, bm_phylo_buf q_mat, bm_phylo_buf pi,
    bm_phylo_buf branch_lens, bm_phylo_buf rate_cats, bm_phylo_buf rate_weights,
    const float *cur_t, const double *cur_g, const double *cur_h,
    const bm_phylo_nni_params *params, uint32_t split, int need_derivs,
    double *gpu_ll_out, double *gpu_g_out, double *gpu_h_out,
    double *gpu_ns_out)
{
    const uint32_t E = params->n_branches;
    const uint32_t C = params->n_rates;
    const uint32_t S = params->n_states;
    const uint32_t n_nodes = 2u * params->n_taxa - 1u;
    const uint32_t n_inner = params->n_taxa - 3u;
    const uint32_t Bs = 32u;
    const size_t per_worker_bytes =
        (size_t)Bs * (4u * (size_t)n_nodes * C * S * 4u + 3u * (size_t)n_nodes * C * 4u);
    uint32_t max_w = (uint32_t)((256ull << 20) / (per_worker_bytes > 0u ? per_worker_bytes : 1u));
    if (max_w < 1u) max_w = 1u;
    if (max_w > 64u) max_w = 64u;
    uint32_t n_workers = div_up(split, Bs);
    if (n_workers > max_w) n_workers = max_w;

    const size_t ec_cnt = (size_t)E * PHYLO_NR_CANDS;
    const size_t cand_p_bytes = ec_cnt * C * S * S * 4u;
    phylo_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = sizeof(PhyloQDecompG);
    need.priv[SC_1] = 64u;
    need.priv[SC_2] = ((size_t)n_nodes * 9u + E) * sizeof(uint32_t);
    need.priv[SC_3] = (size_t)n_inner * sizeof(bm_phylo_nni_edge);
    need.priv[SC_4] = (size_t)E * C * S * S * 4u;
    need.priv[SC_7] = (size_t)n_workers * Bs * 4u * n_nodes * C * S * 4u;
    need.priv[SC_8] = (size_t)n_workers * Bs * 3u * n_nodes * C * 4u;
    need.priv[SC_11] = ec_cnt * 4u;
    need.priv[SC_12] = cand_p_bytes;
    need.priv[SC_13] = cand_p_bytes;
    need.priv[SC_14] = cand_p_bytes;
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = 64u;
    need.sh[SH_AUX0] = (size_t)4u * E * 4u;
    need.sh[SH_AUX1] = (size_t)n_workers * 3u * ec_cnt * 4u;

    BmPhyloScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_METAL;
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }
    float *nr_st = (float *)sc->_sh[SH_AUX0].contents;
    for (uint32_t b = 0u; b < E; b++) {
        nr_st[0u * E + b] = cur_t[b];
        nr_st[1u * E + b] = 0.0f;
        nr_st[2u * E + b] = (float)cur_g[b];
        nr_st[3u * E + b] = (float)cur_h[b];
    }

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }

    const phylo_gpu_cache *c = lazy_cache_get(ctx);
    id<MTLBuffer> ops_b = (__bridge id<MTLBuffer>)ops.buf;
    id<MTLBuffer> tip_b = (__bridge id<MTLBuffer>)tip_states.buf;
    id<MTLBuffer> sw_b = (__bridge id<MTLBuffer>)site_weights.buf;
    id<MTLBuffer> q_b = (__bridge id<MTLBuffer>)q_mat.buf;
    id<MTLBuffer> pi_b = (__bridge id<MTLBuffer>)pi.buf;
    id<MTLBuffer> bl_b = (__bridge id<MTLBuffer>)branch_lens.buf;
    id<MTLBuffer> rc_b = (__bridge id<MTLBuffer>)rate_cats.buf;
    id<MTLBuffer> rw_b = (__bridge id<MTLBuffer>)rate_weights.buf;

    const float tmin = params->min_branch_len > 0.0f ? params->min_branch_len : 1e-6f;
    const float tmax = params->max_branch_len > 0.0f ? params->max_branch_len : 10.0f;
    PhyloNniP np = {params->n_taxa, E, params->n_sites, C, S,
                    0u, split, sw_b != nil ? 1u : 0u, rc_b != nil ? 1u : 0u,
                    rw_b != nil ? 1u : 0u, 1u, 0u, n_workers, Bs,
                    need_derivs ? 1u : 0u, params->n_nr_iters, tmin, tmax, 0u, 0u};
    PhyloTransP tp = {S, E, C, 0u, E, 1u, rc_b != nil ? 1u : 0u, 0u, 0u, 1u, 0u, 0u};

    enc_zero_u32(enc, c, sc->_sh[SH_STAT], 0u, 8u);
    [enc setComputePipelineState:c->pso[K_TRANS_DECOMP]];
    [enc setBuffer:q_b offset:q_mat.off atIndex:0];
    [enc setBuffer:pi_b offset:pi.off atIndex:1];
    [enc setBuffer:(rc_b != nil ? rc_b : sc->_priv[SC_DUMMY])
            offset:(rc_b != nil ? rate_cats.off : 0u) atIndex:2];
    [enc setBuffer:bl_b offset:branch_lens.off atIndex:3];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:5];
    [enc setBytes:&tp length:sizeof(tp) atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_NNI_TOPO]];
    [enc setBuffer:ops_b offset:ops.off atIndex:0];
    [enc setBuffer:(sw_b != nil ? sw_b : sc->_priv[SC_DUMMY])
            offset:(sw_b != nil ? site_weights.off : 0u) atIndex:1];
    [enc setBuffer:(rw_b != nil ? rw_b : sc->_priv[SC_DUMMY])
            offset:(rw_b != nil ? rate_weights.off : 0u) atIndex:2];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[SC_3] offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[SC_DUMMY] offset:0 atIndex:6];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
    [enc setBytes:&np length:sizeof(np) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(1u, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(PHYLO_TG, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_TRANS_EVAL]];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
    [enc setBuffer:bl_b offset:branch_lens.off atIndex:1];
    [enc setBuffer:(rc_b != nil ? rc_b : sc->_priv[SC_DUMMY])
            offset:(rc_b != nil ? rate_cats.off : 0u) atIndex:2];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_DUMMY] offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[SC_DUMMY] offset:0 atIndex:5];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:6];
    [enc setBytes:&tp length:sizeof(tp) atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(E * C, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_NNI_NR_BUILD]];
    [enc setBuffer:sc->_priv[SC_0] offset:0 atIndex:0];
    [enc setBuffer:sc->_sh[SH_AUX0] offset:0 atIndex:1];
    [enc setBuffer:(rc_b != nil ? rc_b : sc->_priv[SC_DUMMY])
            offset:(rc_b != nil ? rate_cats.off : 0u) atIndex:2];
    [enc setBuffer:sc->_priv[SC_11] offset:0 atIndex:3];
    [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:4];
    [enc setBuffer:sc->_priv[SC_13] offset:0 atIndex:5];
    [enc setBuffer:sc->_priv[SC_14] offset:0 atIndex:6];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:7];
    [enc setBytes:&np length:sizeof(np) atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(E * PHYLO_NR_CANDS * C, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(64u, 1u, 1u)];

    [enc setComputePipelineState:c->pso[K_NNI_NR_EVAL]];
    [enc setBuffer:ops_b offset:ops.off atIndex:0];
    [enc setBuffer:sc->_priv[SC_1] offset:0 atIndex:1];
    [enc setBuffer:sc->_priv[SC_2] offset:0 atIndex:2];
    [enc setBuffer:tip_b offset:tip_states.off atIndex:3];
    [enc setBuffer:(sw_b != nil ? sw_b : sc->_priv[SC_DUMMY])
            offset:(sw_b != nil ? site_weights.off : 0u) atIndex:4];
    [enc setBuffer:pi_b offset:pi.off atIndex:5];
    [enc setBuffer:(rw_b != nil ? rw_b : sc->_priv[SC_DUMMY])
            offset:(rw_b != nil ? rate_weights.off : 0u) atIndex:6];
    [enc setBuffer:sc->_priv[SC_4] offset:0 atIndex:7];
    [enc setBuffer:sc->_priv[SC_12] offset:0 atIndex:8];
    [enc setBuffer:sc->_priv[SC_13] offset:0 atIndex:9];
    [enc setBuffer:sc->_priv[SC_14] offset:0 atIndex:10];
    [enc setBuffer:sc->_priv[SC_7] offset:0 atIndex:11];
    [enc setBuffer:sc->_priv[SC_8] offset:0 atIndex:12];
    [enc setBuffer:sc->_sh[SH_AUX1] offset:0 atIndex:13];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0 atIndex:14];
    [enc setBytes:&np length:sizeof(np) atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(n_workers, 1u, 1u)
        threadsPerThreadgroup:MTLSizeMake(Bs, 1u, 1u)];

    [enc endEncoding];
    uint64_t next_sig = sc.doneSig + 1ull;
    sc.doneSig = next_sig;
    [cb encodeSignalEvent:sc.doneEvent value:next_sig];
    [cb commit];

    // Run CPU tail [split, n_sites) concurrently!
    float *cands = (float *)malloc(ec_cnt * sizeof(float));
    double *cpu_ll = (double *)malloc(ec_cnt * sizeof(double));
    double *cpu_g = need_derivs ? (double *)malloc(ec_cnt * sizeof(double)) : NULL;
    double *cpu_h = need_derivs ? (double *)malloc(ec_cnt * sizeof(double)) : NULL;
    if (cands == NULL || cpu_ll == NULL ||
        (need_derivs && (cpu_g == NULL || cpu_h == NULL))) {
        free(cands); free(cpu_ll); free(cpu_g); free(cpu_h);
        wait_cb_sc(cb, sc, 0, NULL);
        [ctx->pool recycle:sc];
        return BM_ERR_MEMORY;
    }
    bm_phylo_nr_build_cands(cur_t, cur_g, cur_h, E, tmin, tmax, cands);
    bm_status cst = bm_phylo_cpu_nni_eval_cands_range(
        (const bm_phylo_postorder_op *)shared_ptr(ops),
        (const uint8_t *)shared_ptr(tip_states),
        (const float *)shared_ptr(site_weights),
        (const float *)shared_ptr(q_mat), (const float *)shared_ptr(pi),
        (const float *)shared_ptr(branch_lens), cands,
        (const float *)shared_ptr(rate_cats),
        (const float *)shared_ptr(rate_weights), params, split, params->n_sites,
        need_derivs, cpu_ll, cpu_g, cpu_h);

    double gns = 0.0;
    bm_status wst = wait_cb_sc(cb, sc, gpu_ns_out != NULL, &gns);
    if (gpu_ns_out != NULL) *gpu_ns_out += gns;
    PhyloStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    const float *wc = (const float *)sc->_sh[SH_AUX1].contents;
    if (wst == BM_OK && hs.status_flags == 0u && cst == BM_OK) {
        const size_t wstr = 3u * ec_cnt;
        for (size_t k = 0u; k < ec_cnt; k++) {
            double sl = cpu_ll[k], sg = need_derivs ? cpu_g[k] : 0.0,
                   sh = need_derivs ? cpu_h[k] : 0.0;
            for (uint32_t w = 0u; w < n_workers; w++) {
                sl += (double)wc[(size_t)w * wstr + k];
                if (need_derivs) {
                    sg += (double)wc[(size_t)w * wstr + ec_cnt + k];
                    sh += (double)wc[(size_t)w * wstr + 2u * ec_cnt + k];
                }
            }
            gpu_ll_out[k] = sl;
            if (need_derivs) { gpu_g_out[k] = sg; gpu_h_out[k] = sh; }
        }
    }
    [ctx->pool recycle:sc];
    free(cands); free(cpu_ll); free(cpu_g); free(cpu_h);
    if (wst != BM_OK) return wst;
    return merge_err(flags_to_status(hs.status_flags), cst);
}

// 3. Synchronous NNI Score & Branch-Length NR
bm_status bm_gpu_phylo_nni_score_f32(
    bm_gpu_phylo *ctx, bm_phylo_buf ops, bm_phylo_buf tip_states,
    bm_phylo_buf site_weights, bm_phylo_buf q_mat, bm_phylo_buf pi,
    bm_phylo_buf branch_lens, bm_phylo_buf rate_cats, bm_phylo_buf rate_weights,
    bm_phylo_buf grad_out, bm_phylo_buf hess_out, bm_phylo_buf nni_delta_out,
    bm_phylo_buf opt_branch_lens_out, bm_phylo_buf nni_edges_out,
    double *base_logl_out, const bm_phylo_nni_params *params,
    bm_phylo_info *info)
{
    @autoreleasepool {
        bm_status st = bm_phylo_nni_params_check(params);
        if (st != BM_OK) return st;
        bm_phylo_buf all[13] = {
            ops, tip_states, site_weights, q_mat, pi, branch_lens, rate_cats,
            rate_weights, grad_out, hess_out, nni_delta_out,
            opt_branch_lens_out, nni_edges_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 13u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t E = params->n_branches;
        const uint32_t n_inner = params->n_taxa - 3u;
        const uint32_t S_sites = params->n_sites;
        if (rate_cats.buf == NULL && params->n_rates > 1u) return BM_ERR_ARG;

        if (!check_range((__bridge id<MTLBuffer>)ops.buf, ops.off,
                         (size_t)(params->n_taxa - 1u) * sizeof(bm_phylo_postorder_op)) ||
            !check_range((__bridge id<MTLBuffer>)tip_states.buf, tip_states.off,
                         (size_t)params->n_taxa * S_sites) ||
            !check_range((__bridge id<MTLBuffer>)q_mat.buf, q_mat.off,
                         (size_t)params->n_states * params->n_states * 4u) ||
            !check_range((__bridge id<MTLBuffer>)pi.buf, pi.off,
                         (size_t)params->n_states * 4u) ||
            !check_range((__bridge id<MTLBuffer>)branch_lens.buf, branch_lens.off, (size_t)E * 4u) ||
            !check_range((__bridge id<MTLBuffer>)grad_out.buf, grad_out.off, (size_t)E * 4u) ||
            !check_range((__bridge id<MTLBuffer>)hess_out.buf, hess_out.off, (size_t)E * 4u) ||
            !check_range((__bridge id<MTLBuffer>)nni_delta_out.buf, nni_delta_out.off,
                         (size_t)(2u * n_inner) * 4u)) {
            return BM_ERR_ARG;
        }
        if (site_weights.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)site_weights.buf, site_weights.off,
                         (size_t)S_sites * 4u)) {
            return BM_ERR_ARG;
        }
        if (rate_cats.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)rate_cats.buf, rate_cats.off,
                         (size_t)params->n_rates * 4u)) {
            return BM_ERR_ARG;
        }
        if (rate_weights.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)rate_weights.buf, rate_weights.off,
                         (size_t)params->n_rates * 4u)) {
            return BM_ERR_ARG;
        }
        if (opt_branch_lens_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)opt_branch_lens_out.buf,
                         opt_branch_lens_out.off, (size_t)E * 4u)) {
            return BM_ERR_ARG;
        }
        if (nni_edges_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)nni_edges_out.buf,
                         nni_edges_out.off,
                         (size_t)n_inner * sizeof(bm_phylo_nni_edge))) {
            return BM_ERR_ARG;
        }

        bm_phylo_mode eff = ctx->mode;
        if (eff == BM_PHYLO_AUTO) {
            if (has_priv) eff = BM_PHYLO_GPU;
            else eff = ((uint64_t)params->n_taxa * S_sites * params->n_rates >= 131072ull)
                           ? BM_PHYLO_GPU
                           : BM_PHYLO_CPU;
        }

        if (eff == BM_PHYLO_CPU) {
            return bm_cpu_phylo_nni_score_f32(
                (const bm_phylo_postorder_op *)shared_ptr(ops),
                (const uint8_t *)shared_ptr(tip_states),
                (const float *)shared_ptr(site_weights),
                (const float *)shared_ptr(q_mat), (const float *)shared_ptr(pi),
                (const float *)shared_ptr(branch_lens),
                (const float *)shared_ptr(rate_cats),
                (const float *)shared_ptr(rate_weights),
                (float *)shared_ptr(grad_out), (float *)shared_ptr(hess_out),
                (float *)shared_ptr(nni_delta_out),
                (float *)shared_ptr(opt_branch_lens_out),
                (bm_phylo_nni_edge *)shared_ptr(nni_edges_out), base_logl_out,
                params, info);
        }

        const uint64_t key = phylo_shape_key(
            POP_NNI, params->n_taxa, S_sites, params->n_rates,
            (uint64_t)params->n_states | ((uint64_t)params->n_nr_iters << 8));
        uint32_t split = S_sites;
        int is_probe = 0;
        if (eff == BM_PHYLO_HETERO) {
            double frac = hetero_choose_frac(ctx, POP_NNI, key, 0.70, &is_probe);
            if (frac <= 0.0) split = 0u;
            else if (frac >= 1.0) split = S_sites;
            else {
                split = choose_aligned_split(S_sites, frac, 32ull);
                if (split == 0u) split = S_sites;
            }
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_phylo_nni_score_f32(
                (const bm_phylo_postorder_op *)shared_ptr(ops),
                (const uint8_t *)shared_ptr(tip_states),
                (const float *)shared_ptr(site_weights),
                (const float *)shared_ptr(q_mat), (const float *)shared_ptr(pi),
                (const float *)shared_ptr(branch_lens),
                (const float *)shared_ptr(rate_cats),
                (const float *)shared_ptr(rate_weights),
                (float *)shared_ptr(grad_out), (float *)shared_ptr(hess_out),
                (float *)shared_ptr(nni_delta_out),
                (float *)shared_ptr(opt_branch_lens_out),
                (bm_phylo_nni_edge *)shared_ptr(nni_edges_out), base_logl_out,
                params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_PHYLO_HETERO) {
                hetero_record(ctx, POP_NNI, key, 0u, S_sites, 0.0, (double)dt,
                              (double)dt, 0.70);
            }
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmPhyloScratch *sc = nil;
        const int gpu_only = (split == S_sites);
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_nni_internal(
            ctx, cb, ops, tip_states, site_weights, q_mat, pi, branch_lens,
            rate_cats, rate_weights, grad_out, hess_out, nni_delta_out,
            opt_branch_lens_out, nni_edges_out, (bm_phylo_buf){NULL, 0u},
            params, 0u, split, gpu_only ? 1 : 0, info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double *cpu_g = NULL, *cpu_h = NULL, *cpu_n = NULL;
        double cpu_base = 0.0;
        uint64_t cpu_ns = 0ull;
        if (!gpu_only) {
            cpu_g = (double *)malloc((size_t)E * sizeof(double));
            cpu_h = (double *)malloc((size_t)E * sizeof(double));
            cpu_n = (double *)malloc((size_t)(2u * n_inner) * sizeof(double));
            if (cpu_g == NULL || cpu_h == NULL || cpu_n == NULL) {
                free(cpu_g); free(cpu_h); free(cpu_n);
                wait_cb_sc(cb, sc, 0, NULL);
                [ctx->pool recycle:sc];
                return BM_ERR_MEMORY;
            }
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_phylo_cpu_nni_pass1_range(
                (const bm_phylo_postorder_op *)shared_ptr(ops),
                (const uint8_t *)shared_ptr(tip_states),
                (const float *)shared_ptr(site_weights),
                (const float *)shared_ptr(q_mat), (const float *)shared_ptr(pi),
                (const float *)shared_ptr(branch_lens),
                (const float *)shared_ptr(rate_cats),
                (const float *)shared_ptr(rate_weights), params, split, S_sites,
                cpu_g, cpu_h, cpu_n, &cpu_base, NULL);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        PhyloStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) { free(cpu_g); free(cpu_h); free(cpu_n); return wst; }
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) { free(cpu_g); free(cpu_h); free(cpu_n); return fin; }

        double tot_base = (double)hs.total + cpu_base;
        if (!gpu_only) {
            float *go = (float *)shared_ptr(grad_out);
            float *ho = (float *)shared_ptr(hess_out);
            float *no = (float *)shared_ptr(nni_delta_out);
            for (uint32_t b = 0u; b < E; b++) {
                cpu_g[b] += (double)go[b];
                cpu_h[b] += (double)ho[b];
                go[b] = (float)cpu_g[b];
                ho[b] = (float)cpu_h[b];
            }
            for (uint32_t m = 0u; m < 2u * n_inner; m++) {
                no[m] = (float)((double)no[m] + cpu_n[m]);
            }
            if (opt_branch_lens_out.buf != NULL) {
                float *oo = (float *)shared_ptr(opt_branch_lens_out);
                const float *bl = (const float *)shared_ptr(branch_lens);
                const float tmin =
                    params->min_branch_len > 0.0f ? params->min_branch_len : 1e-6f;
                const float tmax =
                    params->max_branch_len > 0.0f ? params->max_branch_len : 10.0f;
                for (uint32_t b = 0u; b < E; b++) oo[b] = bl[b];
                const size_t ec_cnt = (size_t)E * PHYLO_NR_CANDS;
                float *cands = (float *)malloc(ec_cnt * sizeof(float));
                if (cands == NULL) {
                    free(cpu_g); free(cpu_h); free(cpu_n);
                    return BM_ERR_MEMORY;
                }
                if (params->n_nr_iters == 0u) {
                    bm_phylo_nr_build_cands(oo, cpu_g, cpu_h, E, tmin, tmax, cands);
                    for (uint32_t b = 0u; b < E; b++) {
                        oo[b] = cands[(size_t)b * PHYLO_NR_CANDS];
                    }
                } else {
                    double *cur_ll = (double *)malloc((size_t)E * sizeof(double));
                    double *cand_ll = (double *)malloc(ec_cnt * sizeof(double));
                    double *cand_g = (double *)malloc(ec_cnt * sizeof(double));
                    double *cand_h = (double *)malloc(ec_cnt * sizeof(double));
                    if (cur_ll == NULL || cand_ll == NULL || cand_g == NULL ||
                        cand_h == NULL) {
                        free(cands); free(cur_ll); free(cand_ll); free(cand_g);
                        free(cand_h); free(cpu_g); free(cpu_h); free(cpu_n);
                        return BM_ERR_MEMORY;
                    }
                    for (uint32_t b = 0u; b < E; b++) cur_ll[b] = tot_base;
                    for (uint32_t it = 0u; it < params->n_nr_iters; it++) {
                        int nd = (it + 1u < params->n_nr_iters) ? 1 : 0;
                        bm_phylo_nr_build_cands(oo, cpu_g, cpu_h, E, tmin, tmax, cands);
                        st = gpu_nni_eval_cands_slice(
                            ctx, ops, tip_states, site_weights, q_mat, pi,
                            branch_lens, rate_cats, rate_weights, oo, cpu_g,
                            cpu_h, params, split, nd, cand_ll, cand_g, cand_h,
                            info != NULL ? &gpu_ns : NULL);
                        if (st != BM_OK) {
                            free(cands); free(cur_ll); free(cand_ll);
                            free(cand_g); free(cand_h);
                            free(cpu_g); free(cpu_h); free(cpu_n);
                            return st;
                        }
                        for (uint32_t b = 0u; b < E; b++) {
                            double best_ll = cur_ll[b];
                            int best_ci = -1;
                            for (uint32_t ci = 0u; ci < PHYLO_NR_CANDS; ci++) {
                                double l = cand_ll[(size_t)b * PHYLO_NR_CANDS + ci];
                                if (isfinite(l) && l > best_ll) {
                                    best_ll = l; best_ci = (int)ci;
                                }
                            }
                            if (best_ci >= 0) {
                                size_t sl = (size_t)b * PHYLO_NR_CANDS + (uint32_t)best_ci;
                                oo[b] = cands[sl];
                                cur_ll[b] = best_ll;
                                if (nd) { cpu_g[b] = cand_g[sl]; cpu_h[b] = cand_h[sl]; }
                            } else if (nd) {
                                cpu_g[b] = 0.0;
                            }
                        }
                    }
                    free(cur_ll); free(cand_ll); free(cand_g); free(cand_h);
                }
                free(cands);
            }
            free(cpu_g); free(cpu_h); free(cpu_n);
        }

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_PHYLO_HETERO) {
            hetero_record(ctx, POP_NNI, key, split, S_sites - split,
                          gpu_ns > 0.0 ? gpu_ns : (double)wall_ns,
                          (double)cpu_ns, (double)wall_ns, 0.70);
        }
        if (base_logl_out != NULL) *base_logl_out = tot_base;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = S_sites - split;
            info->iters_used = params->n_nr_iters;
            info->aux_count = 2u * n_inner;
            info->total_value = tot_base;
            info->gpu_ns = gpu_ns;
            if (!has_priv) {
                const float *no = (const float *)shared_ptr(nni_delta_out);
                double sc = 0.0, ss = 0.0, pk = 0.0;
                for (uint32_t m = 0u; m < 2u * n_inner; m++) {
                    double ax = fabs((double)no[m]);
                    if (!isfinite(ax)) continue;
                    if (ax > pk) pk = ax;
                    if (ax > 0.0) {
                        if (sc == 0.0) { sc = ax; ss = 1.0; }
                        else if (ax > sc) { double r = sc / ax; ss = ss * r * r + 1.0; sc = ax; }
                        else { double r = ax / sc; ss += r * r; }
                    }
                }
                info->output_rms =
                    (n_inner > 0u && sc > 0.0) ? (sc * sqrt(ss / (double)(2u * n_inner))) : 0.0;
                info->output_peak = pk;
            } else {
                info->output_rms =
                    (n_inner > 0u && hs.ssq.sc > 0.0f)
                        ? ((double)hs.ssq.sc * sqrt((double)hs.ssq.ss / (double)(2u * n_inner)))
                        : 0.0;
                info->output_peak = (double)hs.peak;
            }
        }
        return BM_OK;
    }
}

// 4. Synchronous Bit-Packed Distance Matrix
bm_status bm_gpu_phylo_dist_matrix_f32(bm_gpu_phylo *ctx,
                                       bm_phylo_buf packed_seq,
                                       bm_phylo_buf dist_out,
                                       const bm_phylo_dist_params *params,
                                       bm_phylo_info *info)
{
    @autoreleasepool {
        bm_status st = bm_phylo_dist_params_check(params);
        if (st != BM_OK) return st;
        bm_phylo_buf all[2] = {packed_seq, dist_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 2u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t N = params->n_taxa;
        const uint32_t L = params->n_sites;
        const uint32_t nw = (L + 31u) / 32u;
        const size_t in_len =
            params->pack_fmt == BM_PHYLO_PACK_PLANAR
                ? ((size_t)N * 3u * nw * 4u)
                : ((size_t)N * ((L + 7u) / 8u) * 4u);
        const size_t out_len = (size_t)N * N * 4u;
        if (!check_range((__bridge id<MTLBuffer>)packed_seq.buf, packed_seq.off, in_len) ||
            !check_range((__bridge id<MTLBuffer>)dist_out.buf, dist_out.off, out_len)) {
            return BM_ERR_ARG;
        }

        bm_phylo_mode eff = ctx->mode;
        if (eff == BM_PHYLO_AUTO) {
            if (has_priv) eff = BM_PHYLO_GPU;
            else eff = ((uint64_t)N * N * nw >= 1048576ull) ? BM_PHYLO_GPU
                                                            : BM_PHYLO_CPU;
        }

        if (eff == BM_PHYLO_CPU) {
            return bm_cpu_phylo_dist_matrix_f32(
                (const uint32_t *)shared_ptr(packed_seq),
                (float *)shared_ptr(dist_out), params, info);
        }

        const uint64_t key = phylo_shape_key(
            POP_DIST, N, L, (uint64_t)params->model, (uint64_t)params->pack_fmt);
        uint32_t split = N;
        int is_probe = 0;
        if (eff == BM_PHYLO_HETERO) {
            // Pair-count-weighted split: upper triangle rows [0, split) carry
            // fraction 1 - (1 - split/N)^2 of total pairs!
            double frac = hetero_choose_frac(ctx, POP_DIST, key, 0.80, &is_probe);
            uint64_t step = cacheline_step_u64((uint64_t)N * 4ull);
            if (frac <= 0.0) {
                split = 0u;
            } else if (frac >= 1.0) {
                split = N;
            } else {
                double row_frac = 1.0 - sqrt(1.0 - frac);
                split = choose_aligned_split(N, row_frac, step);
                if (split == 0u) split = N;
            }
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_phylo_dist_matrix_f32(
                (const uint32_t *)shared_ptr(packed_seq),
                (float *)shared_ptr(dist_out), params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_PHYLO_HETERO) {
                hetero_record(ctx, POP_DIST, key, 0u, N, 0.0, (double)dt,
                              (double)dt, 0.80);
            }
            return st;
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmPhyloScratch *sc = nil;
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_dist_internal(ctx, cb, packed_seq, dist_out,
                                  (bm_phylo_buf){NULL, 0u}, params, 0u, split,
                                  info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t cpu_ns = 0ull;
        if (split < N) {
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_phylo_cpu_dist_range(
                (const uint32_t *)shared_ptr(packed_seq),
                (float *)shared_ptr(dist_out), params, split, N, &c_sc, &c_ss,
                &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        PhyloStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        double mir_sc = 0.0, mir_ss = 0.0;
        if (split < N) {
            bm_phylo_cpu_dist_mirror((float *)shared_ptr(dist_out), N, split,
                                     params->threads,
                                     info != NULL ? &mir_sc : NULL,
                                     info != NULL ? &mir_ss : NULL);
        }
        uint64_t wall_ns = bm_cpu_now_ns() - wall0;

        if (eff == BM_PHYLO_HETERO) {
            uint64_t tot_pairs = ((uint64_t)N * (N - 1u)) >> 1;
            uint64_t rem_r = N - split;
            uint64_t c_pairs = (rem_r * (rem_r > 0u ? rem_r - 1u : 0u)) >> 1;
            uint64_t g_pairs = tot_pairs - c_pairs;
            uint32_t g_w = (uint32_t)(g_pairs > UINT32_MAX ? (g_pairs >> 10) : g_pairs);
            uint32_t c_w = (uint32_t)(c_pairs > UINT32_MAX ? (c_pairs >> 10) : c_pairs);
            hetero_record(ctx, POP_DIST, key, g_w, c_w,
                          gpu_ns > 0.0 ? gpu_ns : (double)wall_ns,
                          (double)cpu_ns, (double)wall_ns, 0.80);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = N - split;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss,
                           &m_sc, &m_ss);
            merge_ssq_host(m_sc, m_ss, mir_sc, mir_ss, &m_sc, &m_ss);
            uint64_t cnt = (uint64_t)N * N;
            info->output_rms =
                (cnt > 0ull && m_sc > 0.0) ? (m_sc * sqrt(m_ss / (double)cnt)) : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}

// 5. Synchronous Neighbor-Joining / UPGMA
bm_status bm_gpu_phylo_neighbor_join_f32(bm_gpu_phylo *ctx,
                                         bm_phylo_buf dist_mat,
                                         bm_phylo_buf merges_out,
                                         const bm_phylo_nj_params *params,
                                         bm_phylo_info *info)
{
    @autoreleasepool {
        bm_status st = bm_phylo_nj_params_check(params);
        if (st != BM_OK) return st;
        bm_phylo_buf all[2] = {dist_mat, merges_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 2u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t N = params->n_taxa;
        if (!check_range((__bridge id<MTLBuffer>)dist_mat.buf, dist_mat.off,
                         (size_t)N * N * 4u) ||
            !check_range((__bridge id<MTLBuffer>)merges_out.buf, merges_out.off,
                         (size_t)(N - 1u) * sizeof(bm_phylo_nj_merge))) {
            return BM_ERR_ARG;
        }

        bm_phylo_mode eff = ctx->mode;
        if (eff == BM_PHYLO_AUTO) {
            if (has_priv) eff = BM_PHYLO_GPU;
            else eff = (N >= 384u) ? BM_PHYLO_GPU : BM_PHYLO_CPU;
        } else if (eff == BM_PHYLO_HETERO) {
            eff = BM_PHYLO_GPU; // sequential tree construction runs single-CB on GPU
        }

        if (eff == BM_PHYLO_CPU) {
            return bm_cpu_phylo_neighbor_join_f32(
                (const float *)shared_ptr(dist_mat),
                (bm_phylo_nj_merge *)shared_ptr(merges_out), params, info);
        }

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmPhyloScratch *sc = nil;
        st = encode_nj_internal(ctx, cb, dist_mat, merges_out,
                                (bm_phylo_buf){NULL, 0u}, params,
                                info != NULL ? 1 : 0, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        PhyloStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];

        if (wst != BM_OK) return wst;
        bm_status gst = flags_to_status(hs.status_flags);
        if (gst != BM_OK) return gst;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = N;
            info->iters_used = N - 1u;
            info->total_value = (double)hs.total;
            info->gpu_ns = gpu_ns;
            uint64_t cnt = 2ull * (N - 1u);
            info->output_rms =
                (cnt > 0ull && hs.ssq.sc > 0.0f)
                    ? ((double)hs.ssq.sc * sqrt((double)hs.ssq.ss / (double)cnt))
                    : 0.0;
            info->output_peak = (double)hs.peak;
        }
        return BM_OK;
    }
}

// 6. Synchronous Wright-Fisher Population-Genetics Simulator
bm_status bm_gpu_phylo_wf_sim_f32(bm_gpu_phylo *ctx, bm_phylo_buf init_freq,
                                  bm_phylo_buf mig_mat,
                                  bm_phylo_buf final_freq_out,
                                  bm_phylo_buf het_traj_out,
                                  bm_phylo_buf sfs_out, bm_phylo_buf traj_out,
                                  double *fix_prob_out,
                                  const bm_phylo_wf_params *params,
                                  bm_phylo_info *info)
{
    @autoreleasepool {
        bm_status st = bm_phylo_wf_params_check(params);
        if (st != BM_OK) return st;
        bm_phylo_buf all[6] = {init_freq, mig_mat, final_freq_out,
                               het_traj_out, sfs_out, traj_out};
        int has_priv = 0;
        st = validate_sync_mode_bufs(ctx, all, 6u, &has_priv);
        if (st != BM_OK) return st;

        const uint32_t B = params->n_loci;
        const uint32_t D = params->n_demes;
        const uint32_t G = params->n_gens;
        if (sfs_out.buf != NULL && params->n_sfs_bins == 0u) return BM_ERR_ARG;

        const size_t pop_len = (size_t)B * D * 4u;
        const size_t mig_len = (size_t)D * D * 4u;
        const size_t het_len = (size_t)(G + 1u) * 4u;
        const size_t sfs_len = (size_t)params->n_sfs_bins * 4u;
        uint64_t traj_len64 = 0ull;
        if (traj_out.buf != NULL &&
            (mul_u64_ovf(B, (uint64_t)(G + 1u), &traj_len64) ||
             mul_u64_ovf(traj_len64, (uint64_t)D * 4ull, &traj_len64) ||
             traj_len64 > (uint64_t)UINT32_MAX)) {
            return BM_ERR_RANGE;
        }
        if (!check_range((__bridge id<MTLBuffer>)init_freq.buf, init_freq.off, pop_len) ||
            !check_range((__bridge id<MTLBuffer>)final_freq_out.buf, final_freq_out.off, pop_len)) {
            return BM_ERR_ARG;
        }
        if (mig_mat.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)mig_mat.buf, mig_mat.off, mig_len)) {
            return BM_ERR_ARG;
        }
        if (het_traj_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)het_traj_out.buf, het_traj_out.off, het_len)) {
            return BM_ERR_ARG;
        }
        if (sfs_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)sfs_out.buf, sfs_out.off, sfs_len)) {
            return BM_ERR_ARG;
        }
        if (traj_out.buf != NULL &&
            !check_range((__bridge id<MTLBuffer>)traj_out.buf, traj_out.off, (size_t)traj_len64)) {
            return BM_ERR_ARG;
        }

        bm_phylo_mode eff = ctx->mode;
        if (eff == BM_PHYLO_AUTO) {
            if (has_priv) eff = BM_PHYLO_GPU;
            else eff = ((uint64_t)B * G * D >= 262144ull) ? BM_PHYLO_GPU
                                                          : BM_PHYLO_CPU;
        }

        if (eff == BM_PHYLO_CPU) {
            return bm_cpu_phylo_wf_sim_f32(
                (const float *)shared_ptr(init_freq),
                (const float *)shared_ptr(mig_mat),
                (float *)shared_ptr(final_freq_out),
                (float *)shared_ptr(het_traj_out),
                (uint32_t *)shared_ptr(sfs_out),
                (float *)shared_ptr(traj_out), fix_prob_out, params, info);
        }

        const uint64_t key = phylo_shape_key(
            POP_WF, B, G, D,
            (uint64_t)params->n_e ^ ((traj_out.buf != NULL ? 1ull : 0ull) << 40));
        uint32_t split = B;
        int is_probe = 0;
        if (eff == BM_PHYLO_HETERO) {
            double frac = hetero_choose_frac(ctx, POP_WF, key, 0.78, &is_probe);
            uint64_t step = cacheline_step_u64((uint64_t)D * 4ull);
            if (traj_out.buf != NULL) {
                step = lcm_u64(step, cacheline_step_u64((uint64_t)(G + 1u) * D * 4ull));
            }
            if (frac <= 0.0) {
                split = 0u;
            } else if (frac >= 1.0) {
                split = B;
            } else {
                split = choose_aligned_split(B, frac, step);
                if (split == 0u) split = B;
            }
        }

        if (split == 0u) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_phylo_wf_sim_f32(
                (const float *)shared_ptr(init_freq),
                (const float *)shared_ptr(mig_mat),
                (float *)shared_ptr(final_freq_out),
                (float *)shared_ptr(het_traj_out),
                (uint32_t *)shared_ptr(sfs_out),
                (float *)shared_ptr(traj_out), fix_prob_out, params, info);
            uint64_t dt = bm_cpu_now_ns() - t0;
            if (st == BM_OK && eff == BM_PHYLO_HETERO) {
                hetero_record(ctx, POP_WF, key, 0u, B, 0.0, (double)dt,
                              (double)dt, 0.78);
            }
            return st;
        }

        const int gpu_only = (split == B);
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) return BM_ERR_METAL;
        BmPhyloScratch *sc = nil;
        const int want_sum = (info != NULL || fix_prob_out != NULL);
        uint64_t wall0 = bm_cpu_now_ns();
        st = encode_wf_internal(
            ctx, cb, init_freq, mig_mat, final_freq_out, het_traj_out, sfs_out,
            traj_out, (bm_phylo_buf){NULL, 0u}, params, 0u, split,
            gpu_only ? 1 : 0, want_sum, &sc);
        if (st != BM_OK) return st;
        [cb commit];

        bm_status cst = BM_OK;
        double *cpu_het = NULL;
        uint32_t *cpu_sfs = NULL;
        uint64_t c_fix = 0ull, c_loss = 0ull;
        double c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
        uint64_t cpu_ns = 0ull;
        if (!gpu_only) {
            if (het_traj_out.buf != NULL) {
                cpu_het = (double *)malloc((size_t)(G + 1u) * sizeof(double));
            }
            if (sfs_out.buf != NULL && params->n_sfs_bins > 0u) {
                cpu_sfs = (uint32_t *)malloc((size_t)params->n_sfs_bins * sizeof(uint32_t));
            }
            if ((het_traj_out.buf != NULL && cpu_het == NULL) ||
                (sfs_out.buf != NULL && params->n_sfs_bins > 0u && cpu_sfs == NULL)) {
                free(cpu_het); free(cpu_sfs);
                wait_cb_sc(cb, sc, 0, NULL);
                [ctx->pool recycle:sc];
                return BM_ERR_MEMORY;
            }
            uint64_t ct0 = bm_cpu_now_ns();
            cst = bm_phylo_cpu_wf_range(
                (const float *)shared_ptr(init_freq),
                (const float *)shared_ptr(mig_mat),
                (float *)shared_ptr(final_freq_out), cpu_het, cpu_sfs,
                (float *)shared_ptr(traj_out), params, split, B, &c_fix,
                &c_loss, &c_sc, &c_ss, &c_pk);
            cpu_ns = bm_cpu_now_ns() - ct0;
        }

        double gpu_ns = 0.0;
        bm_status wst = wait_cb_sc(cb, sc, info != NULL, &gpu_ns);
        PhyloStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        uint32_t cnt_fl[2] = {0u, 0u};
        memcpy(cnt_fl, sc->_sh[SH_AUX0].contents, sizeof cnt_fl);

        if (wst == BM_OK && hs.status_flags == 0u && cst == BM_OK && !gpu_only) {
            const uint64_t total_pops = (uint64_t)B * D;
            if (het_traj_out.buf != NULL) {
                const float *gh = (const float *)sc->_sh[SH_AUX1].contents;
                float *ho = (float *)shared_ptr(het_traj_out);
                double inv = 1.0 / (double)total_pops;
                for (uint32_t g = 0u; g <= G; g++) {
                    ho[g] = (float)(((double)gh[g] + cpu_het[g]) * inv);
                }
            }
            if (sfs_out.buf != NULL && params->n_sfs_bins > 0u) {
                const uint32_t *gs = (const uint32_t *)sc->_sh[SH_AUX2].contents;
                uint32_t *so = (uint32_t *)shared_ptr(sfs_out);
                for (uint32_t k = 0u; k < params->n_sfs_bins; k++) {
                    so[k] = gs[k] + cpu_sfs[k];
                }
            }
        }
        [ctx->pool recycle:sc];
        free(cpu_het); free(cpu_sfs);

        if (wst != BM_OK) return wst;
        bm_status fin = merge_err(flags_to_status(hs.status_flags), cst);
        if (fin != BM_OK) return fin;

        uint64_t wall_ns = bm_cpu_now_ns() - wall0;
        if (eff == BM_PHYLO_HETERO) {
            hetero_record(ctx, POP_WF, key, split, B - split,
                          gpu_ns > 0.0 ? gpu_ns : (double)wall_ns,
                          (double)cpu_ns, (double)wall_ns, 0.78);
        }

        const uint64_t total_pops = (uint64_t)B * D;
        const uint64_t tot_fix = (uint64_t)cnt_fl[0] + c_fix;
        const uint64_t tot_loss = (uint64_t)cnt_fl[1] + c_loss;
        const double fix_p = (double)tot_fix / (double)total_pops;
        const double loss_p = (double)tot_loss / (double)total_pops;
        if (fix_prob_out != NULL) *fix_prob_out = fix_p;
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = split;
            info->cpu_items = B - split;
            info->iters_used = G;
            info->aux_count = (uint32_t)(tot_fix > UINT32_MAX ? UINT32_MAX : tot_fix);
            info->total_value = fix_p;
            info->aux_value = loss_p;
            info->gpu_ns = gpu_ns;
            double m_sc = 0.0, m_ss = 0.0;
            merge_ssq_host((double)hs.ssq.sc, (double)hs.ssq.ss, c_sc, c_ss,
                           &m_sc, &m_ss);
            info->output_rms =
                (total_pops > 0ull && m_sc > 0.0)
                    ? (m_sc * sqrt(m_ss / (double)total_pops))
                    : 0.0;
            info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        }
        return BM_OK;
    }
}
