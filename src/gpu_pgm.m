// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <arm_neon.h>
#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stddef.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/pgm.h>
#include <baremetal/timing.h>

#define PGM_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU helpers from src/cpu_pgm.c for zero-copy concurrent HETERO
PGM_HIDDEN uint32_t bm_pgm_pcores(void);
PGM_HIDDEN bm_status bm_pgm_cpu_tree_exact_range(
    const uint32_t *parent, const float *unary, const float *pairwise,
    float *node_marg_out, float *edge_marg_out, float *log_z_out,
    uint32_t *map_states_out, float *map_energy_out,
    const bm_pgm_tree_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
PGM_HIDDEN bm_status bm_pgm_cpu_lbp_range(
    const uint32_t *row_ptr, const uint32_t *col_idx, const uint32_t *rev_idx,
    const uint32_t *edge_id, const float *unary, const float *pairwise,
    float *node_belief_out, float *edge_belief_out, uint32_t *map_states_out,
    float *bethe_fe_out, uint32_t *iters_out, const bm_pgm_lbp_params *params,
    uint32_t b0, uint32_t b1, uint32_t *max_it_out, uint32_t *conv_out,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
PGM_HIDDEN bm_status bm_pgm_cpu_trw_map_range(
    const uint32_t *row_ptr, const uint32_t *col_idx, const uint32_t *rev_idx,
    const uint32_t *edge_id, const float *unary, const float *pairwise,
    const float *rho, uint32_t *map_states_out, float *dual_bound_out,
    float *primal_score_out, float *gap_out, uint32_t *iters_out,
    const bm_pgm_trw_params *params, uint32_t b0, uint32_t b1,
    uint32_t *max_it_out, uint32_t *tight_out, double *tot_out, double *aux_out,
    double *sc_out, double *ss_out, double *pk_out);
PGM_HIDDEN bm_status bm_pgm_cpu_glasso_range(
    const float *S, const float *lambda_vec, float *theta_out, float *cov_out,
    float *gap_out, uint32_t *iters_out, const bm_pgm_glasso_params *params,
    uint32_t b0, uint32_t b1, uint32_t *max_it_out, uint32_t *diag_out,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);
PGM_HIDDEN bm_status bm_pgm_cpu_cavi_range(
    const uint32_t *doc_ptr, const uint32_t *word_ids, const float *word_counts,
    const float *alpha, const float *beta, float *gamma_out, float *phi_out,
    float *elbo_out, float *sstats_out, uint32_t *iters_out,
    const bm_pgm_cavi_params *params, uint32_t b0, uint32_t b1,
    uint32_t *max_it_out, uint32_t *conv_out, double *tot_out, double *aux_out,
    double *sc_out, double *ss_out, double *pk_out);
PGM_HIDDEN bm_status bm_pgm_cpu_chow_liu_range(
    const uint32_t *data, float *mi_out, float *entropy_out,
    uint32_t *parent_out, float *tree_mi_out, float *bic_out,
    const bm_pgm_chow_liu_params *params, uint32_t b0, uint32_t b1,
    double *tot_out, double *aux_out, double *sc_out, double *ss_out,
    double *pk_out);

#define PGM_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define PGM_POOL_KEEP 8u
#define PGM_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define PGM_SUM_BYTES ((size_t)BM_PGM_SUMMARY_WORDS * sizeof(uint32_t))
#define PGM_ST_NONFINITE 1u
#define PGM_ST_RANGE 2u
#define PGM_ST_MEMORY 4u

#define PGM_HETERO_CAL_CALLS 5u
#define PGM_HETERO_WINDOW 64u
#define PGM_HETERO_ALONE_TICK 32u
#define PGM_HETERO_MIN_FRAC 0.15
#define PGM_HETERO_MAX_FRAC 0.98
#define PGM_HETERO_HYSTERESIS 0.03
#define PGM_HETERO_RATE_ALPHA 0.50
#define PGM_HETERO_SNAP_RATIO 1.25
#define PGM_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_pgm_mode m)
{
    return m >= BM_PGM_AUTO && m <= BM_PGM_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

static inline int check_range(id<MTLDevice> dev, id<MTLBuffer> buf, size_t off,
                              size_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct pgm_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} pgm_mtl_range;

static inline int mtl_ranges_overlap(pgm_mtl_range a, pgm_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const pgm_mtl_range *outs, size_t n_outs,
                              const pgm_mtl_range *ins, size_t n_ins)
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

static inline bm_status merge_err(bm_status a, bm_status b)
{
    if (a == BM_ERR_MEMORY || b == BM_ERR_MEMORY) return BM_ERR_MEMORY;
    if (a == BM_ERR_NONFINITE || b == BM_ERR_NONFINITE) return BM_ERR_NONFINITE;
    if (a == BM_ERR_RANGE || b == BM_ERR_RANGE) return BM_ERR_RANGE;
    return a != BM_OK ? a : b;
}

static inline bm_status flags_to_status(uint32_t f)
{
    if ((f & PGM_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & PGM_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & PGM_ST_RANGE) != 0u) return BM_ERR_RANGE;
    return BM_OK;
}

static inline double merge_ssq_rms(float g_sc, float g_ss, double c_sc,
                                   double c_ss, size_t total_n)
{
    if (total_n == 0u) return 0.0;
    double a_sc = (double)g_sc, a_ss = (double)g_ss;
    if (!isfinite(a_sc) || !isfinite(a_ss) || !isfinite(c_sc) ||
        !isfinite(c_ss)) {
        return 0.0;
    }
    if (a_sc == 0.0) {
        return c_sc > 0.0 ? c_sc * sqrt(c_ss / (double)total_n) : 0.0;
    }
    if (c_sc == 0.0) return a_sc * sqrt(a_ss / (double)total_n);
    if (a_sc >= c_sc) {
        double r = c_sc / a_sc;
        return a_sc * sqrt((a_ss + c_ss * (r * r)) / (double)total_n);
    }
    double r = a_sc / c_sc;
    return c_sc * sqrt((c_ss + a_ss * (r * r)) / (double)total_n);
}

typedef struct pgm_out_stride {
    bm_pgm_buf buf;
    uint64_t item_bytes;
} pgm_out_stride;

// Choose split in [1, total - 1] nearest frac * total such that EVERY active
// output buffer has a 128-byte cacheline-disjoint boundary at item `split`.
// Optional csr_ptr + csr_elem_bytes checks an extra variable-stride output
// buffer (e.g. CAVI phi_out at doc_ptr[s] * K * 4).
static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const pgm_out_stride *outs,
                                           size_t n_outs,
                                           bm_pgm_buf csr_out,
                                           const uint32_t *csr_ptr,
                                           uint64_t csr_elem_bytes)
{
    if (total <= 1u || frac <= 0.0 || frac >= 1.0) return 0u;
    uint32_t target = (uint32_t)(frac * (double)total + 0.5);
    if (target < 1u) target = 1u;
    if (target >= total) target = total - 1u;

    for (uint32_t dist = 0u; dist < total; dist++) {
        uint32_t cands[2];
        uint32_t nc = 0u;
        if (dist == 0u) {
            cands[nc++] = target;
        } else {
            if (target + dist < total) cands[nc++] = target + dist;
            if (target > dist) cands[nc++] = target - dist;
        }
        for (uint32_t ci = 0u; ci < nc; ci++) {
            uint32_t s = cands[ci];
            int ok = 1;
            for (size_t k = 0u; k < n_outs; k++) {
                if (outs[k].buf.buf == NULL || outs[k].item_bytes == 0ull) {
                    continue;
                }
                id<MTLBuffer> mb = (__bridge id<MTLBuffer>)outs[k].buf.buf;
                uintptr_t addr = (uintptr_t)mb.contents + outs[k].buf.off +
                                 (uintptr_t)((uint64_t)s * outs[k].item_bytes);
                if ((addr & 127u) != 0u) {
                    ok = 0;
                    break;
                }
            }
            if (ok && csr_out.buf != NULL && csr_ptr != NULL &&
                csr_elem_bytes > 0ull) {
                id<MTLBuffer> mb = (__bridge id<MTLBuffer>)csr_out.buf;
                uintptr_t addr =
                    (uintptr_t)mb.contents + csr_out.off +
                    (uintptr_t)((uint64_t)csr_ptr[s] * csr_elem_bytes);
                if ((addr & 127u) != 0u) ok = 0;
            }
            if (ok) return s;
        }
    }
    return 0u;
}

static inline const float *shared_f32_ro(bm_pgm_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_pgm_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

static inline const uint32_t *shared_u32_ro(bm_pgm_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const uint32_t *)((const uint8_t *)mb.contents + b.off);
}

static inline uint32_t *shared_u32_rw(bm_pgm_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint32_t *)((uint8_t *)mb.contents + b.off);
}

// Host/device shared status structure (64 bytes)
typedef struct PgmSsq {
    float sc;
    float ss;
} PgmSsq;

typedef struct PgmStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t counts[4];
    uint32_t aux_u0;
    uint32_t aux_u1;
    float total;
    float aux;
    PgmSsq ssq;
    float peak;
    float pad0;
    float pad1;
    float pad2;
} PgmStatHost;

_Static_assert(sizeof(PgmSsq) == 8u, "PgmSsq size");
_Static_assert(sizeof(PgmStatHost) == 64u, "PgmStatHost size");

typedef struct PgmTreeP {
    uint32_t b0, b1, N, K;
    uint32_t kind, has_em, has_sum, pad0;
} PgmTreeP;

typedef struct PgmLbpP {
    uint32_t b0, b1, N, E;
    uint32_t K, kind, max_iters, has_eb;
    uint32_t has_ms, has_fe, has_it, has_sum;
    float damping, tol;
    uint32_t pad0, pad1;
} PgmLbpP;

typedef struct PgmTrwP {
    uint32_t b0, b1, N, E;
    uint32_t K, max_iters, has_rho, has_gap;
    uint32_t has_it, has_sum, pad0, pad1;
    float default_rho, tol;
    uint32_t pad2, pad3;
} PgmTrwP;

typedef struct PgmGlassoP {
    uint32_t b0, b1, P, max_iters;
    uint32_t has_lvec, has_cov, has_gap, has_it;
    uint32_t has_sum, pad0, pad1, pad2;
    float lambda, tol;
    uint32_t pad3, pad4;
} PgmGlassoP;

typedef struct PgmCaviP {
    uint32_t B, b0, b1, V;
    uint32_t nnz, K, max_iters, has_phi;
    uint32_t has_elbo, has_ss, has_it, has_sum;
    float tol, pad0, pad1, pad2;
} PgmCaviP;

typedef struct PgmClP {
    uint32_t b0, b1, M, N;
    uint32_t K, w32, n_pairs, has_ent;
    uint32_t has_par, has_tmi, has_bic, has_sum;
    float smoothing, pad0, pad1, pad2;
} PgmClP;

// ---------------------------------------------------------------------------
// Runtime-Compiled Pure Compute MSL Source (MTLMathModeSafe, Zero Apple Libs)
// ---------------------------------------------------------------------------

static NSString *pgm_metal_source_part1(void)
{
    return
        @"#include <metal_stdlib>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint PGM_NO_PARENT = 0xFFFFFFFFu;\n"
        "constant uint PGM_ST_NONFINITE = 1u;\n"
        "constant uint PGM_ST_RANGE = 2u;\n"
        "constant uint PGM_ST_MEMORY = 4u;\n"
        "constant float PGM_HALF_LOG_2PI = 0.9189385332046727f;\n"
        "\n"
        "struct PgmSsq { float sc; float ss; };\n"
        "struct PgmStat {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint counts[4];\n"
        "    uint aux_u0;\n"
        "    uint aux_u1;\n"
        "    float total;\n"
        "    float aux;\n"
        "    PgmSsq ssq;\n"
        "    float peak;\n"
        "    float pad0;\n"
        "    float pad1;\n"
        "    float pad2;\n"
        "};\n"
        "\n"
        "struct PgmTreeP {\n"
        "    uint b0, b1, N, K;\n"
        "    uint kind, has_em, has_sum, pad0;\n"
        "};\n"
        "struct PgmLbpP {\n"
        "    uint b0, b1, N, E;\n"
        "    uint K, kind, max_iters, has_eb;\n"
        "    uint has_ms, has_fe, has_it, has_sum;\n"
        "    float damping, tol;\n"
        "    uint pad0, pad1;\n"
        "};\n"
        "struct PgmTrwP {\n"
        "    uint b0, b1, N, E;\n"
        "    uint K, max_iters, has_rho, has_gap;\n"
        "    uint has_it, has_sum, pad0, pad1;\n"
        "    float default_rho, tol;\n"
        "    uint pad2, pad3;\n"
        "};\n"
        "struct PgmGlassoP {\n"
        "    uint b0, b1, P, max_iters;\n"
        "    uint has_lvec, has_cov, has_gap, has_it;\n"
        "    uint has_sum, pad0, pad1, pad2;\n"
        "    float lambda, tol;\n"
        "    uint pad3, pad4;\n"
        "};\n"
        "struct PgmCaviP {\n"
        "    uint B, b0, b1, V;\n"
        "    uint nnz, K, max_iters, has_phi;\n"
        "    uint has_elbo, has_ss, has_it, has_sum;\n"
        "    float tol, pad0, pad1, pad2;\n"
        "};\n"
        "struct PgmClP {\n"
        "    uint b0, b1, M, N;\n"
        "    uint K, w32, n_pairs, has_ent;\n"
        "    uint has_par, has_tmi, has_bic, has_sum;\n"
        "    float smoothing, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "static inline void pgm_set_flag(device PgmStat *st, uint fl) {\n"
        "    atomic_fetch_or_explicit(&st->status_flags, fl, memory_order_relaxed);\n"
        "}\n"
        "static inline void pgm_atomic_add_f32(device atomic_uint *dst, float val) {\n"
        "    uint old_u = atomic_load_explicit(dst, memory_order_relaxed);\n"
        "    for (;;) {\n"
        "        float nf = as_type<float>(old_u) + val;\n"
        "        uint new_u = as_type<uint>(nf);\n"
        "        if (atomic_compare_exchange_weak_explicit(\n"
        "                dst, &old_u, new_u, memory_order_relaxed,\n"
        "                memory_order_relaxed)) break;\n"
        "    }\n"
        "}\n"
        "static inline float sub_max_f(float v, uint W) {\n"
        "    for (uint off = W >> 1; off > 0u; off >>= 1) {\n"
        "        float o = simd_shuffle_xor(v, ushort(off));\n"
        "        v = (o > v) ? o : v;\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "static inline float sub_sum_f(float v, uint W) {\n"
        "    for (uint off = W >> 1; off > 0u; off >>= 1) {\n"
        "        v += simd_shuffle_xor(v, ushort(off));\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "static inline uint sub_min_u(uint v, uint W) {\n"
        "    for (uint off = W >> 1; off > 0u; off >>= 1) {\n"
        "        uint o = simd_shuffle_xor(v, ushort(off));\n"
        "        v = (o < v) ? o : v;\n"
        "    }\n"
        "    return v;\n"
        "}\n"
        "static inline float pgm_digamma_f32(float x) {\n"
        "    float acc = 0.0f;\n"
        "    while (x < 8.0f) {\n"
        "        acc -= 1.0f / x;\n"
        "        x += 1.0f;\n"
        "    }\n"
        "    float r = 1.0f / x;\n"
        "    float r2 = r * r;\n"
        "    float asym = log(x) - 0.5f * r -\n"
        "        r2 * ((1.0f / 12.0f) -\n"
        "              r2 * ((1.0f / 120.0f) -\n"
        "                    r2 * ((1.0f / 252.0f) -\n"
        "                          r2 * ((1.0f / 240.0f) -\n"
        "                                r2 * (1.0f / 132.0f)))));\n"
        "    return acc + asym;\n"
        "}\n"
        "static inline float pgm_lgamma_f32(float x) {\n"
        "    float prod = 1.0f;\n"
        "    float acc = 0.0f;\n"
        "    while (x < 8.0f) {\n"
        "        prod *= x;\n"
        "        if (prod > 1e20f || prod < 1e-20f) {\n"
        "            acc -= log(prod);\n"
        "            prod = 1.0f;\n"
        "        }\n"
        "        x += 1.0f;\n"
        "    }\n"
        "    acc -= log(prod);\n"
        "    float r = 1.0f / x;\n"
        "    float r2 = r * r;\n"
        "    float asym = (x - 0.5f) * log(x) - x + PGM_HALF_LOG_2PI +\n"
        "        r * ((1.0f / 12.0f) -\n"
        "             r2 * ((1.0f / 360.0f) -\n"
        "                   r2 * ((1.0f / 1260.0f) -\n"
        "                         r2 * (1.0f / 1680.0f))));\n"
        "    return acc + asym;\n"
        "}\n"
        "\n"
        "kernel void pgm_zero_u32(device uint *buf [[buffer(0)]],\n"
        "                         constant uint &n [[buffer(1)]],\n"
        "                         uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < n) buf[gid] = 0u;\n"
        "}\n"
        "\n"
        "kernel void pgm_write_summary(device PgmStat *st [[buffer(0)]],\n"
        "                              device uint *summary [[buffer(1)]],\n"
        "                              constant uint &has_sum [[buffer(2)]],\n"
        "                              uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid != 0u || has_sum == 0u) return;\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float scode = 0.0f;\n"
        "    if ((fl & PGM_ST_MEMORY) != 0u) scode = 3.0f;\n"
        "    else if ((fl & PGM_ST_NONFINITE) != 0u) scode = 1.0f;\n"
        "    else if ((fl & PGM_ST_RANGE) != 0u) scode = 2.0f;\n"
        "    summary[0] = as_type<uint>(st->total);\n"
        "    summary[1] = as_type<uint>(st->aux);\n"
        "    summary[2] = as_type<uint>(st->peak);\n"
        "    summary[3] = as_type<uint>(scode);\n"
        "    summary[4] = atomic_load_explicit(&st->counts[0], memory_order_relaxed);\n"
        "    summary[5] = atomic_load_explicit(&st->counts[1], memory_order_relaxed);\n"
        "    summary[6] = atomic_load_explicit(&st->counts[2], memory_order_relaxed);\n"
        "    summary[7] = atomic_load_explicit(&st->counts[3], memory_order_relaxed);\n"
        "    summary[8] = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "    summary[9] = as_type<uint>(st->ssq.sc);\n"
        "    summary[10] = as_type<uint>(st->ssq.ss);\n"
        "    summary[11] = fl;\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 1: Batched Exact Tree Belief Propagation (Sum + Max Product)\n"
        "// -------------------------------------------------------------------\n"
        "kernel void pgm_tree_topo(\n"
        "    device const uint *parent [[buffer(0)]],\n"
        "    device uint *order [[buffer(1)]],\n"
        "    device uint *level_off [[buffer(2)]],\n"
        "    device uint *child_ptr [[buffer(3)]],\n"
        "    device uint *child_ids [[buffer(4)]],\n"
        "    device uint *tmp_cnt [[buffer(5)]],\n"
        "    device PgmStat *st [[buffer(6)]],\n"
        "    constant PgmTreeP &p [[buffer(7)]],\n"
        "    uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (tid != 0u) return;\n"
        "    uint N = p.N;\n"
        "    uint root = PGM_NO_PARENT;\n"
        "    for (uint i = 0u; i < N; i++) tmp_cnt[i] = 0u;\n"
        "    for (uint i = 0u; i < N; i++) {\n"
        "        uint par = parent[i];\n"
        "        if (par == PGM_NO_PARENT) {\n"
        "            if (root != PGM_NO_PARENT) { pgm_set_flag(st, PGM_ST_RANGE); return; }\n"
        "            root = i;\n"
        "        } else if (par >= N || par == i) {\n"
        "            pgm_set_flag(st, PGM_ST_RANGE); return;\n"
        "        } else {\n"
        "            tmp_cnt[par]++;\n"
        "        }\n"
        "    }\n"
        "    if (root == PGM_NO_PARENT) { pgm_set_flag(st, PGM_ST_RANGE); return; }\n"
        "    child_ptr[0] = 0u;\n"
        "    for (uint i = 0u; i < N; i++) {\n"
        "        child_ptr[i + 1u] = child_ptr[i] + tmp_cnt[i];\n"
        "        tmp_cnt[i] = child_ptr[i];\n"
        "    }\n"
        "    for (uint i = 0u; i < N; i++) {\n"
        "        uint par = parent[i];\n"
        "        if (par != PGM_NO_PARENT) child_ids[tmp_cnt[par]++] = i;\n"
        "    }\n"
        "    uint head = 0u, tail = 0u, lv = 0u;\n"
        "    order[tail++] = root;\n"
        "    level_off[0] = 0u;\n"
        "    while (head < tail) {\n"
        "        uint end = tail;\n"
        "        while (head < end) {\n"
        "            uint u = order[head++];\n"
        "            for (uint k = child_ptr[u]; k < child_ptr[u + 1u]; k++) {\n"
        "                if (tail >= N) { pgm_set_flag(st, PGM_ST_RANGE); return; }\n"
        "                order[tail++] = child_ids[k];\n"
        "            }\n"
        "        }\n"
        "        level_off[++lv] = end;\n"
        "    }\n"
        "    if (tail != N) { pgm_set_flag(st, PGM_ST_RANGE); return; }\n"
        "    st->aux_u0 = root;\n"
        "    st->aux_u1 = lv;\n"
        "    atomic_store_explicit(&st->max_iters, 2u, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[0], p.b1 - p.b0, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[1], N, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[2], p.K, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void pgm_tree_batch_k32(\n"
        "    device const uint *parent [[buffer(0)]],\n"
        "    device const float *unary [[buffer(1)]],\n"
        "    device const float *pairwise [[buffer(2)]],\n"
        "    device const uint *order [[buffer(3)]],\n"
        "    device const uint *level_off [[buffer(4)]],\n"
        "    device const uint *child_ptr [[buffer(5)]],\n"
        "    device const uint *child_ids [[buffer(6)]],\n"
        "    device float *scratch_f [[buffer(7)]],\n"
        "    device uint *scratch_bp [[buffer(8)]],\n"
        "    device float *node_marg [[buffer(9)]],\n"
        "    device float *edge_marg [[buffer(10)]],\n"
        "    device float *log_z [[buffer(11)]],\n"
        "    device uint *map_states [[buffer(12)]],\n"
        "    device float *map_energy [[buffer(13)]],\n"
        "    device PgmStat *st [[buffer(14)]],\n"
        "    device float *batch_met [[buffer(15)]],\n"
        "    constant PgmTreeP &p [[buffer(16)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b0 + tg_id;\n"
        "    if (b >= p.b1) return;\n"
        "    uint N = p.N, K = p.K, KK = K * K;\n"
        "    uint root = st->aux_u0;\n"
        "    uint n_levels = st->aux_u1;\n"
        "    bool do_sum = (p.kind == 0u || p.kind == 2u);\n"
        "    bool do_max = (p.kind == 1u || p.kind == 2u);\n"
        "    device const float *u_b = unary + (ulong(b) * N) * K;\n"
        "    device const float *pw_b = pairwise + (ulong(b) * N) * KK;\n"
        "\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    threadgroup float tg_red[4];\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    ulong per_b = ulong(N) * K;\n"
        "    device float *sb = scratch_f + ulong(tg_id) * (5ul * per_b);\n"
        "    device float *h_sum = sb;\n"
        "    device float *m_up = sb + per_b;\n"
        "    device float *log_b = sb + 2ul * per_b;\n"
        "    device float *h_max = sb + 3ul * per_b;\n"
        "    device float *m_max = sb + 4ul * per_b;\n"
        "    device uint *bp_b = scratch_bp + ulong(tg_id) * per_b;\n"
        "\n"
        "    uint W = (K <= 4u) ? 4u : (K <= 8u) ? 8u : (K <= 16u) ? 16u : 32u;\n"
        "    uint grps = 128u / W;\n"
        "    uint grp = tid / W;\n"
        "    uint s = tid & (W - 1u);\n"
        "    uint base_sl = sl & ~(W - 1u);\n"
        "    uint bad = 0u;\n"
        "\n"
        "    // 1. Parallel level-by-level upward pass with fused finiteness & coalesced writes\n"
        "    for (int lv = int(n_levels) - 1; lv >= 0; lv--) {\n"
        "        uint l0 = level_off[lv], l1 = level_off[lv + 1];\n"
        "        for (uint pos = l0 + grp; pos < l1; pos += grps) {\n"
        "            uint u = order[pos];\n"
        "            uint ch0 = child_ptr[u], ch1 = child_ptr[u + 1u];\n"
        "            float hs0 = 0.0f, hm0 = 0.0f;\n"
        "            if (s < K) {\n"
        "                float th = u_b[u * K + s];\n"
        "                if (!isfinite(th)) bad = 1u;\n"
        "                hs0 = th; hm0 = th;\n"
        "                for (uint ci = ch0; ci < ch1; ci++) {\n"
        "                    uint ch = child_ids[ci];\n"
        "                    if (do_sum) hs0 += m_up[ch * K + s];\n"
        "                    if (do_max) hm0 += m_max[ch * K + s];\n"
        "                }\n"
        "                if (do_sum) h_sum[u * K + s] = hs0;\n"
        "                if (do_max) h_max[u * K + s] = hm0;\n"
        "            }\n"
        "            if (u != root) {\n"
        "                device const float *psi = pw_b + ulong(u) * KK;\n"
        "                float my_mup = 0.0f, my_mmax = 0.0f;\n"
        "                uint my_bp = 0u;\n"
        "                for (uint a = 0u; a < K; a++) {\n"
        "                    float p0 = (s < K) ? psi[a * K + s] : 0.0f;\n"
        "                    if (s < K && !isfinite(p0)) bad = 1u;\n"
        "                    if (do_sum) {\n"
        "                        float v0 = (s < K) ? (p0 + hs0) : -FLT_MAX;\n"
        "                        float mx = sub_max_f(v0, W);\n"
        "                        float e0 = (s < K && (v0 - mx) > -88.0f) ? exp(v0 - mx) : 0.0f;\n"
        "                        float es = sub_sum_f(e0, W);\n"
        "                        float mv = mx + log(es);\n"
        "                        if (!isfinite(mv)) bad = 1u;\n"
        "                        if (s == a) my_mup = mv;\n"
        "                    }\n"
        "                    if (do_max) {\n"
        "                        float v0 = (s < K) ? (p0 + hm0) : -FLT_MAX;\n"
        "                        float mx = sub_max_f(v0, W);\n"
        "                        if (!isfinite(mx)) bad = 1u;\n"
        "                        uint arg = sub_min_u((s < K && v0 == mx) ? s : 1024u, W);\n"
        "                        if (arg >= K) arg = 0u;\n"
        "                        if (s == a) { my_mmax = mx; my_bp = arg; }\n"
        "                    }\n"
        "                }\n"
        "                if (s < K) {\n"
        "                    if (do_sum) m_up[u * K + s] = my_mup;\n"
        "                    if (do_max) { m_max[u * K + s] = my_mmax; bp_b[u * K + s] = my_bp; }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (simd_any(bad != 0u) && sl == 0u) {\n"
        "        atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float b_tot = 0.0f, b_aux = 0.0f, b_pk = 0.0f;\n"
        "    float b_sc = 0.0f, b_ss = 0.0f;\n"
        "\n"
        "    // 2. Parallel level-by-level downward sum-product pass (1-pass online LSE)\n"
        "    if (do_sum) {\n"
        "        device float *nm_b = node_marg + (ulong(b) * N) * K;\n"
        "        if (grp == 0u) {\n"
        "            float hr0 = (s < K) ? h_sum[root * K + s] : -FLT_MAX;\n"
        "            float rmx = sub_max_f(hr0, W);\n"
        "            float re0 = (s < K && (hr0 - rmx) > -88.0f) ? exp(hr0 - rmx) : 0.0f;\n"
        "            float lz = rmx + log(sub_sum_f(re0, W));\n"
        "            if (!isfinite(lz)) {\n"
        "                if (s == 0u) atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "            } else {\n"
        "                if (s == 0u) { log_z[b] = lz; b_tot = lz; }\n"
        "                if (s < K) { float lb = hr0 - lz; log_b[root * K + s] = lb; nm_b[root * K + s] = exp(lb); }\n"
        "            }\n"
        "        }\n"
        "        if (p.has_em != 0u) {\n"
        "            device float *emr = edge_marg + (ulong(b) * N + root) * KK;\n"
        "            for (uint j = tid; j < KK; j += 128u) emr[j] = 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "            if (tid == 0u) pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "            return;\n"
        "        }\n"
        "        for (uint lv = 1u; lv < n_levels; lv++) {\n"
        "            uint l0 = level_off[lv], l1 = level_off[lv + 1u];\n"
        "            for (uint pos = l0 + grp; pos < l1; pos += grps) {\n"
        "                uint u = order[pos];\n"
        "                uint par = parent[u];\n"
        "                device const float *psi = pw_b + ulong(u) * KK;\n"
        "                float q0 = (s < K) ? (log_b[par * K + s] - m_up[u * K + s]) : 0.0f;\n"
        "                float mx0 = -FLT_MAX, es0 = 0.0f;\n"
        "                for (uint a = 0u; a < K; a++) {\n"
        "                    float qa = simd_shuffle(q0, ushort(base_sl + a));\n"
        "                    if (s < K) {\n"
        "                        float v = qa + psi[a * K + s];\n"
        "                        if (a == 0u) { mx0 = v; es0 = 1.0f; }\n"
        "                        else if (v > mx0) {\n"
        "                            float d = mx0 - v;\n"
        "                            es0 = (d > -88.0f ? es0 * exp(d) : 0.0f) + 1.0f;\n"
        "                            mx0 = v;\n"
        "                        } else {\n"
        "                            float d = v - mx0;\n"
        "                            if (d > -88.0f) es0 += exp(d);\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "                float hu0 = (s < K) ? h_sum[u * K + s] : 0.0f;\n"
        "                float lb0 = (s < K) ? (hu0 + mx0 + log(es0)) : -FLT_MAX;\n"
        "                float bmx = sub_max_f(lb0, W);\n"
        "                float be0 = (s < K && (lb0 - bmx) > -88.0f) ? exp(lb0 - bmx) : 0.0f;\n"
        "                float lnorm = bmx + log(sub_sum_f(be0, W));\n"
        "                if (!isfinite(lnorm)) {\n"
        "                    if (s == 0u) atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "                } else if (s < K) {\n"
        "                    float lb = lb0 - lnorm; log_b[u * K + s] = lb; nm_b[u * K + s] = exp(lb);\n"
        "                }\n"
        "                if (p.has_em != 0u) {\n"
        "                    device float *em = edge_marg + (ulong(b) * N + u) * KK;\n"
        "                    float emx = -FLT_MAX;\n"
        "                    for (uint a = 0u; a < K; a++) {\n"
        "                        float qa = simd_shuffle(q0, ushort(base_sl + a));\n"
        "                        if (s < K) { float v = qa + psi[a * K + s] + hu0; em[a * K + s] = v; if (v > emx) emx = v; }\n"
        "                    }\n"
        "                    emx = sub_max_f(emx, W);\n"
        "                    float es = 0.0f;\n"
        "                    for (uint j = s; j < KK; j += W) {\n"
        "                        float d = em[j] - emx;\n"
        "                        float ev = d > -88.0f ? exp(d) : 0.0f;\n"
        "                        em[j] = ev; es += ev;\n"
        "                    }\n"
        "                    es = sub_sum_f(es, W);\n"
        "                    if (es > 0.0f) {\n"
        "                        for (uint j = s; j < KK; j += W) em[j] = em[j] / es;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "                if (tid == 0u) pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "                return;\n"
        "            }\n"
        "        }\n"
        "        if (p.pad0 != 0u) {\n"
        "            float lpk = 0.0f;\n"
        "            for (uint j = tid; j < N * K; j += 128u) { float v = fabs(nm_b[j]); if (v > lpk) lpk = v; }\n"
        "            float spk = simd_max(lpk);\n"
        "            if (sl == 0u) tg_red[sg_id] = spk;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            b_pk = tg_red[0];\n"
        "            for (uint i = 1u; i < 4u; i++) if (tg_red[i] > b_pk) b_pk = tg_red[i];\n"
        "            float lss = 0.0f;\n"
        "            if (b_pk > 0.0f) {\n"
        "                for (uint j = tid; j < N * K; j += 128u) { float r = nm_b[j] / b_pk; lss += r * r; }\n"
        "            }\n"
        "            float sss = simd_sum(lss);\n"
        "            if (sl == 0u) tg_red[sg_id] = sss;\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            b_sc = b_pk;\n"
        "            b_ss = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3];\n"
        "        }\n"
        "    }\n"
        "\n"
        "    // 3. Parallel level-by-level downward max-product backtracking\n"
        "    if (do_max) {\n"
        "        device uint *ms = map_states + ulong(b) * N;\n"
        "        float l_me = 0.0f;\n"
        "        if (grp == 0u) {\n"
        "            float hv = (s < K) ? h_max[root * K + s] : -FLT_MAX;\n"
        "            float mx = sub_max_f(hv, W);\n"
        "            uint best = sub_min_u((s < K && hv == mx) ? s : 1024u, W);\n"
        "            if (best >= K) best = 0u;\n"
        "            if (s == 0u) {\n"
        "                if (!isfinite(mx)) atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "                ms[root] = best; l_me = u_b[root * K + best];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "            if (tid == 0u) pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "            return;\n"
        "        }\n"
        "        for (uint lv = 1u; lv < n_levels; lv++) {\n"
        "            uint l0 = level_off[lv], l1 = level_off[lv + 1u];\n"
        "            for (uint pos = l0 + tid; pos < l1; pos += 128u) {\n"
        "                uint u = order[pos];\n"
        "                uint xp = ms[parent[u]];\n"
        "                uint xu = bp_b[u * K + xp];\n"
        "                ms[u] = xu;\n"
        "                l_me += u_b[u * K + xu] + pw_b[ulong(u) * KK + xp * K + xu];\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        float sme = simd_sum(l_me);\n"
        "        if (sl == 0u) tg_red[sg_id] = sme;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float me = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3];\n"
        "            if (!isfinite(me)) { pgm_set_flag(st, PGM_ST_NONFINITE); return; }\n"
        "            map_energy[b] = me;\n"
        "            b_aux = me;\n"
        "            if (!do_sum) {\n"
        "                b_pk = fabs(me);\n"
        "                b_sc = b_pk;\n"
        "                b_ss = b_pk > 0.0f ? 1.0f : 0.0f;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    if (tid == 0u && p.pad0 != 0u) {\n"
        "        batch_met[tg_id * 5u + 0u] = b_tot;\n"
        "        batch_met[tg_id * 5u + 1u] = b_aux;\n"
        "        batch_met[tg_id * 5u + 2u] = b_sc;\n"
        "        batch_met[tg_id * 5u + 3u] = b_ss;\n"
        "        batch_met[tg_id * 5u + 4u] = b_pk;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void pgm_tree_batch_k64(\n"
        "    device const uint *parent [[buffer(0)]],\n"
        "    device const float *unary [[buffer(1)]],\n"
        "    device const float *pairwise [[buffer(2)]],\n"
        "    device const uint *order [[buffer(3)]],\n"
        "    device const uint *level_off [[buffer(4)]],\n"
        "    device const uint *child_ptr [[buffer(5)]],\n"
        "    device const uint *child_ids [[buffer(6)]],\n"
        "    device float *scratch_f [[buffer(7)]],\n"
        "    device uint *scratch_bp [[buffer(8)]],\n"
        "    device float *node_marg [[buffer(9)]],\n"
        "    device float *edge_marg [[buffer(10)]],\n"
        "    device float *log_z [[buffer(11)]],\n"
        "    device uint *map_states [[buffer(12)]],\n"
        "    device float *map_energy [[buffer(13)]],\n"
        "    device PgmStat *st [[buffer(14)]],\n"
        "    device float *batch_met [[buffer(15)]],\n"
        "    constant PgmTreeP &p [[buffer(16)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    uint fl0 = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    if (fl0 != 0u) return;\n"
        "    uint b = p.b0 + tg_id;\n"
        "    if (b >= p.b1) return;\n"
        "    uint N = p.N, K = p.K, KK = K * K;\n"
        "    uint root = st->aux_u0;\n"
        "    uint n_levels = st->aux_u1;\n"
        "    bool do_sum = (p.kind == 0u || p.kind == 2u);\n"
        "    bool do_max = (p.kind == 1u || p.kind == 2u);\n"
        "    device const float *u_b = unary + (ulong(b) * N) * K;\n"
        "    device const float *pw_b = pairwise + (ulong(b) * N) * KK;\n"
        "\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    threadgroup float tg_red[4];\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint bad = 0u;\n"
        "    for (uint idx = tid; idx < N * K; idx += 128u) {\n"
        "        if (!isfinite(u_b[idx])) bad = 1u;\n"
        "    }\n"
        "    for (uint idx = tid; idx < N * KK && bad == 0u; idx += 128u) {\n"
        "        uint node = idx / KK;\n"
        "        if (node != root && !isfinite(pw_b[idx])) bad = 1u;\n"
        "    }\n"
        "    if (simd_any(bad != 0u) && sl == 0u) {\n"
        "        atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    ulong per_b = ulong(N) * K;\n"
        "    device float *sb = scratch_f + ulong(tg_id) * (5ul * per_b);\n"
        "    device float *h_sum = sb;\n"
        "    device float *m_up = sb + per_b;\n"
        "    device float *log_b = sb + 2ul * per_b;\n"
        "    device float *h_max = sb + 3ul * per_b;\n"
        "    device float *m_max = sb + 4ul * per_b;\n"
        "    device uint *bp_b = scratch_bp + ulong(tg_id) * per_b;\n"
        "\n"
        "    uint W = (K <= 4u) ? 4u : (K <= 8u) ? 8u : (K <= 16u) ? 16u : 32u;\n"
        "    uint grps = 128u / W;\n"
        "    uint grp = tid / W;\n"
        "    uint s = tid & (W - 1u);\n"
        "    uint base_sl = sl & ~(W - 1u);\n"
        "\n"
        "    // 1. Parallel level-by-level upward pass (leaves -> root)\n"
        "    for (int lv = int(n_levels) - 1; lv >= 0; lv--) {\n"
        "        uint l0 = level_off[lv], l1 = level_off[lv + 1];\n"
        "        for (uint pos = l0 + grp; pos < l1; pos += grps) {\n"
        "            uint u = order[pos];\n"
        "            uint ch0 = child_ptr[u], ch1 = child_ptr[u + 1u];\n"
        "            float hs0 = 0.0f, hs1 = 0.0f, hm0 = 0.0f, hm1 = 0.0f;\n"
        "            if (s < K) {\n"
        "                float th = u_b[u * K + s];\n"
        "                hs0 = th; hm0 = th;\n"
        "                for (uint ci = ch0; ci < ch1; ci++) {\n"
        "                    uint ch = child_ids[ci];\n"
        "                    if (do_sum) hs0 += m_up[ch * K + s];\n"
        "                    if (do_max) hm0 += m_max[ch * K + s];\n"
        "                }\n"
        "                if (do_sum) h_sum[u * K + s] = hs0;\n"
        "                if (do_max) h_max[u * K + s] = hm0;\n"
        "            }\n"
        "            if (K > 32u && s + 32u < K) {\n"
        "                uint s2 = s + 32u;\n"
        "                float th = u_b[u * K + s2];\n"
        "                hs1 = th; hm1 = th;\n"
        "                for (uint ci = ch0; ci < ch1; ci++) {\n"
        "                    uint ch = child_ids[ci];\n"
        "                    if (do_sum) hs1 += m_up[ch * K + s2];\n"
        "                    if (do_max) hm1 += m_max[ch * K + s2];\n"
        "                }\n"
        "                if (do_sum) h_sum[u * K + s2] = hs1;\n"
        "                if (do_max) h_max[u * K + s2] = hm1;\n"
        "            }\n"
        "            if (u != root) {\n"
        "                device const float *psi = pw_b + ulong(u) * KK;\n"
        "                for (uint a = 0u; a < K; a++) {\n"
        "                    device const float *row = psi + a * K;\n"
        "                    float p0 = (s < K) ? row[s] : 0.0f;\n"
        "                    float p1 = (K > 32u && s + 32u < K) ? row[s + 32u] : 0.0f;\n"
        "                    if (do_sum) {\n"
        "                        float v0 = (s < K) ? (p0 + hs0) : -FLT_MAX;\n"
        "                        float v1 = (K > 32u && s + 32u < K) ? (p1 + hs1) : -FLT_MAX;\n"
        "                        float mx = sub_max_f((v0 > v1) ? v0 : v1, W);\n"
        "                        float e0 = (s < K && (v0 - mx) > -88.0f) ? exp(v0 - mx) : 0.0f;\n"
        "                        float e1 = (K > 32u && s + 32u < K && (v1 - mx) > -88.0f) ? exp(v1 - mx) : 0.0f;\n"
        "                        float es = sub_sum_f(e0 + e1, W);\n"
        "                        float mv = mx + log(es);\n"
        "                        if (!isfinite(mv)) bad = 1u;\n"
        "                        if (s == 0u) m_up[u * K + a] = mv;\n"
        "                    }\n"
        "                    if (do_max) {\n"
        "                        float v0 = (s < K) ? (p0 + hm0) : -FLT_MAX;\n"
        "                        float v1 = (K > 32u && s + 32u < K) ? (p1 + hm1) : -FLT_MAX;\n"
        "                        float mx = sub_max_f((v0 > v1) ? v0 : v1, W);\n"
        "                        if (!isfinite(mx)) bad = 1u;\n"
        "                        uint cand = 1024u;\n"
        "                        if (s < K && v0 == mx) cand = s;\n"
        "                        else if (K > 32u && s + 32u < K && v1 == mx) cand = s + 32u;\n"
        "                        uint arg = sub_min_u(cand, W);\n"
        "                        if (arg >= K) arg = 0u;\n"
        "                        if (s == 0u) {\n"
        "                            m_max[u * K + a] = mx;\n"
        "                            bp_b[u * K + a] = arg;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (simd_any(bad != 0u) && sl == 0u) {\n"
        "        atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float b_tot = 0.0f, b_aux = 0.0f, b_pk = 0.0f;\n"
        "    float b_sc = 0.0f, b_ss = 0.0f;\n"
        "\n"
        "    // 2. Parallel level-by-level downward sum-product pass (root -> leaves)\n"
        "    if (do_sum) {\n"
        "        device float *nm_b = node_marg + (ulong(b) * N) * K;\n"
        "        if (grp == 0u) {\n"
        "            float hr0 = (s < K) ? h_sum[root * K + s] : -FLT_MAX;\n"
        "            float hr1 = (K > 32u && s + 32u < K) ? h_sum[root * K + s + 32u] : -FLT_MAX;\n"
        "            float rmx = sub_max_f(hr0 > hr1 ? hr0 : hr1, W);\n"
        "            float re0 = (s < K && (hr0 - rmx) > -88.0f) ? exp(hr0 - rmx) : 0.0f;\n"
        "            float re1 = (K > 32u && s + 32u < K && (hr1 - rmx) > -88.0f) ? exp(hr1 - rmx) : 0.0f;\n"
        "            float lz = rmx + log(sub_sum_f(re0 + re1, W));\n"
        "            if (!isfinite(lz)) {\n"
        "                if (s == 0u) atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "            } else {\n"
        "                if (s == 0u) { log_z[b] = lz; b_tot = lz; }\n"
        "                if (s < K) { float lb = hr0 - lz; log_b[root * K + s] = lb; nm_b[root * K + s] = exp(lb); }\n"
        "                if (K > 32u && s + 32u < K) { float lb = hr1 - lz; log_b[root * K + s + 32u] = lb; nm_b[root * K + s + 32u] = exp(lb); }\n"
        "            }\n"
        "        }\n"
        "        if (p.has_em != 0u) {\n"
        "            device float *emr = edge_marg + (ulong(b) * N + root) * KK;\n"
        "            for (uint j = tid; j < KK; j += 128u) emr[j] = 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "            if (tid == 0u) pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "            return;\n"
        "        }\n"
        "        for (uint lv = 1u; lv < n_levels; lv++) {\n"
        "            uint l0 = level_off[lv], l1 = level_off[lv + 1u];\n"
        "            for (uint pos = l0 + grp; pos < l1; pos += grps) {\n"
        "                uint u = order[pos];\n"
        "                uint par = parent[u];\n"
        "                device const float *psi = pw_b + ulong(u) * KK;\n"
        "                float q0 = (s < K) ? (log_b[par * K + s] - m_up[u * K + s]) : 0.0f;\n"
        "                float q1 = (K > 32u && s + 32u < K) ? (log_b[par * K + s + 32u] - m_up[u * K + s + 32u]) : 0.0f;\n"
        "                float mx0 = -FLT_MAX, mx1 = -FLT_MAX;\n"
        "                for (uint a = 0u; a < K; a++) {\n"
        "                    float qa = (a < 32u) ? simd_shuffle(q0, ushort(base_sl + a))\n"
        "                                         : simd_shuffle(q1, ushort(base_sl + a - 32u));\n"
        "                    device const float *row = psi + a * K;\n"
        "                    if (s < K) { float v = qa + row[s]; if (v > mx0) mx0 = v; }\n"
        "                    if (K > 32u && s + 32u < K) { float v = qa + row[s + 32u]; if (v > mx1) mx1 = v; }\n"
        "                }\n"
        "                float es0 = 0.0f, es1 = 0.0f;\n"
        "                for (uint a = 0u; a < K; a++) {\n"
        "                    float qa = (a < 32u) ? simd_shuffle(q0, ushort(base_sl + a))\n"
        "                                         : simd_shuffle(q1, ushort(base_sl + a - 32u));\n"
        "                    device const float *row = psi + a * K;\n"
        "                    if (s < K) { float d = (qa + row[s]) - mx0; if (d > -88.0f) es0 += exp(d); }\n"
        "                    if (K > 32u && s + 32u < K) { float d = (qa + row[s + 32u]) - mx1; if (d > -88.0f) es1 += exp(d); }\n"
        "                }\n"
        "                float hu0 = (s < K) ? h_sum[u * K + s] : 0.0f;\n"
        "                float hu1 = (K > 32u && s + 32u < K) ? h_sum[u * K + s + 32u] : 0.0f;\n"
        "                float lb0 = (s < K) ? (hu0 + mx0 + log(es0)) : -FLT_MAX;\n"
        "                float lb1 = (K > 32u && s + 32u < K) ? (hu1 + mx1 + log(es1)) : -FLT_MAX;\n"
        "                float bmx = sub_max_f(lb0 > lb1 ? lb0 : lb1, W);\n"
        "                float be0 = (s < K && (lb0 - bmx) > -88.0f) ? exp(lb0 - bmx) : 0.0f;\n"
        "                float be1 = (K > 32u && s + 32u < K && (lb1 - bmx) > -88.0f) ? exp(lb1 - bmx) : 0.0f;\n"
        "                float lnorm = bmx + log(sub_sum_f(be0 + be1, W));\n"
        "                if (!isfinite(lnorm)) {\n"
        "                    if (s == 0u) atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "                } else {\n"
        "                    if (s < K) { float lb = lb0 - lnorm; log_b[u * K + s] = lb; nm_b[u * K + s] = exp(lb); }\n"
        "                    if (K > 32u && s + 32u < K) { float lb = lb1 - lnorm; log_b[u * K + s + 32u] = lb; nm_b[u * K + s + 32u] = exp(lb); }\n"
        "                }\n"
        "                if (p.has_em != 0u) {\n"
        "                    device float *em = edge_marg + (ulong(b) * N + u) * KK;\n"
        "                    float emx = -FLT_MAX;\n"
        "                    for (uint a = 0u; a < K; a++) {\n"
        "                        float qa = (a < 32u) ? simd_shuffle(q0, ushort(base_sl + a))\n"
        "                                             : simd_shuffle(q1, ushort(base_sl + a - 32u));\n"
        "                        device const float *row = psi + a * K;\n"
        "                        if (s < K) { float v = qa + row[s] + hu0; em[a * K + s] = v; if (v > emx) emx = v; }\n"
        "                        if (K > 32u && s + 32u < K) { float v = qa + row[s + 32u] + hu1; em[a * K + s + 32u] = v; if (v > emx) emx = v; }\n"
        "                    }\n"
        "                    emx = sub_max_f(emx, W);\n"
        "                    float es = 0.0f;\n"
        "                    for (uint j = s; j < KK; j += W) {\n"
        "                        float d = em[j] - emx;\n"
        "                        float ev = d > -88.0f ? exp(d) : 0.0f;\n"
        "                        em[j] = ev; es += ev;\n"
        "                    }\n"
        "                    es = sub_sum_f(es, W);\n"
        "                    if (es > 0.0f) {\n"
        "                        for (uint j = s; j < KK; j += W) em[j] = em[j] / es;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "                if (tid == 0u) pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "                return;\n"
        "            }\n"
        "        }\n"
        "        float lpk = 0.0f;\n"
        "        for (uint j = tid; j < N * K; j += 128u) { float v = fabs(nm_b[j]); if (v > lpk) lpk = v; }\n"
        "        float spk = simd_max(lpk);\n"
        "        if (sl == 0u) tg_red[sg_id] = spk;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        b_pk = tg_red[0];\n"
        "        for (uint i = 1u; i < 4u; i++) if (tg_red[i] > b_pk) b_pk = tg_red[i];\n"
        "        float lss = 0.0f;\n"
        "        if (b_pk > 0.0f) {\n"
        "            for (uint j = tid; j < N * K; j += 128u) { float r = nm_b[j] / b_pk; lss += r * r; }\n"
        "        }\n"
        "        float sss = simd_sum(lss);\n"
        "        if (sl == 0u) tg_red[sg_id] = sss;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        b_sc = b_pk;\n"
        "        b_ss = tg_red[0] + tg_red[1] + tg_red[2] + tg_red[3];\n"
        "    }\n"
        "\n"
        "    // 3. Downward max-product backtracking\n"
        "    if (do_max) {\n"
        "        if (tid == 0u) {\n"
        "            uint best = 0u;\n"
        "            float bv = h_max[root * K];\n"
        "            for (uint a = 1u; a < K; a++) {\n"
        "                float v = h_max[root * K + a];\n"
        "                if (v > bv) { bv = v; best = a; }\n"
        "            }\n"
        "            device uint *ms = map_states + ulong(b) * N;\n"
        "            ms[root] = best;\n"
        "            float me = u_b[root * K + best];\n"
        "            for (uint pos = 1u; pos < N; pos++) {\n"
        "                uint u = order[pos];\n"
        "                uint par = parent[u];\n"
        "                uint xu = bp_b[u * K + ms[par]];\n"
        "                ms[u] = xu;\n"
        "                me += u_b[u * K + xu] + pw_b[ulong(u) * KK + ms[par] * K + xu];\n"
        "            }\n"
        "            if (!isfinite(me)) { pgm_set_flag(st, PGM_ST_NONFINITE); return; }\n"
        "            map_energy[b] = me;\n"
        "            b_aux = me;\n"
        "            if (!do_sum) {\n"
        "                b_pk = fabs(me);\n"
        "                b_sc = b_pk;\n"
        "                b_ss = b_pk > 0.0f ? 1.0f : 0.0f;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    if (tid == 0u) {\n"
        "        batch_met[tg_id * 5u + 0u] = b_tot;\n"
        "        batch_met[tg_id * 5u + 1u] = b_aux;\n"
        "        batch_met[tg_id * 5u + 2u] = b_sc;\n"
        "        batch_met[tg_id * 5u + 3u] = b_ss;\n"
        "        batch_met[tg_id * 5u + 4u] = b_pk;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void pgm_reduce_batch_met(\n"
        "    device const float *batch_met [[buffer(0)]],\n"
        "    device PgmStat *st [[buffer(1)]],\n"
        "    constant uint &n_items [[buffer(2)]],\n"
        "    uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (tid != 0u) return;\n"
        "    float tot = 0.0f, aux = 0.0f, sc = 0.0f, ss = 0.0f, pk = 0.0f;\n"
        "    for (uint i = 0u; i < n_items; i++) {\n"
        "        tot += batch_met[i * 5u + 0u];\n"
        "        aux += batch_met[i * 5u + 1u];\n"
        "        float bsc = batch_met[i * 5u + 2u];\n"
        "        float bss = batch_met[i * 5u + 3u];\n"
        "        float bpk = batch_met[i * 5u + 4u];\n"
        "        if (bpk > pk) pk = bpk;\n"
        "        if (bsc > 0.0f) {\n"
        "            if (sc == 0.0f) { sc = bsc; ss = bss; }\n"
        "            else if (bsc >= sc) { float r = sc / bsc; ss = bss + ss * (r * r); sc = bsc; }\n"
        "            else { float r = bsc / sc; ss += bss * (r * r); }\n"
        "        }\n"
        "    }\n"
        "    st->total = tot;\n"
        "    st->aux = aux;\n"
        "    st->ssq.sc = sc;\n"
        "    st->ssq.ss = ss;\n"
        "    st->peak = pk;\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 2: Single-CB Parallel Damped Log-Domain LBP + Bethe FE\n"
        "// -------------------------------------------------------------------\n"
        "kernel void pgm_lbp_validate(\n"
        "    device const uint *row_ptr [[buffer(0)]],\n"
        "    device const uint *col_idx [[buffer(1)]],\n"
        "    device const uint *rev_idx [[buffer(2)]],\n"
        "    device const uint *edge_id [[buffer(3)]],\n"
        "    device uint *edge_u [[buffer(4)]],\n"
        "    device uint *edge_v [[buffer(5)]],\n"
        "    device uint *edge_hf [[buffer(6)]],\n"
        "    device uint *tmp_ecnt [[buffer(7)]],\n"
        "    device uint *tmp_seen [[buffer(8)]],\n"
        "    device PgmStat *st [[buffer(9)]],\n"
        "    constant PgmLbpP &p [[buffer(10)]],\n"
        "    uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (tid != 0u) return;\n"
        "    uint N = p.N, E = p.E;\n"
        "    if (row_ptr[0] != 0u || row_ptr[N] != 2u * E) {\n"
        "        pgm_set_flag(st, PGM_ST_RANGE); return;\n"
        "    }\n"
        "    for (uint i = 0u; i < N; i++) {\n"
        "        if (row_ptr[i] > row_ptr[i + 1u]) {\n"
        "            pgm_set_flag(st, PGM_ST_RANGE); return;\n"
        "        }\n"
        "        tmp_seen[i] = PGM_NO_PARENT;\n"
        "    }\n"
        "    for (uint e = 0u; e < E; e++) tmp_ecnt[e] = 0u;\n"
        "    for (uint u = 0u; u < N; u++) {\n"
        "        for (uint h = row_ptr[u]; h < row_ptr[u + 1u]; h++) {\n"
        "            uint v = col_idx[h];\n"
        "            uint rh = rev_idx[h];\n"
        "            uint e = edge_id[h];\n"
        "            if (v >= N || v == u || rh >= 2u * E || rh == h || e >= E) {\n"
        "                pgm_set_flag(st, PGM_ST_RANGE); return;\n"
        "            }\n"
        "            if (rev_idx[rh] != h || col_idx[rh] != u || edge_id[rh] != e) {\n"
        "                pgm_set_flag(st, PGM_ST_RANGE); return;\n"
        "            }\n"
        "            if (rh < row_ptr[v] || rh >= row_ptr[v + 1u]) {\n"
        "                pgm_set_flag(st, PGM_ST_RANGE); return;\n"
        "            }\n"
        "            if (tmp_seen[v] == u) {\n"
        "                pgm_set_flag(st, PGM_ST_RANGE); return;\n"
        "            }\n"
        "            tmp_seen[v] = u;\n"
        "            tmp_ecnt[e]++;\n"
        "            if (u < v) {\n"
        "                edge_u[e] = u;\n"
        "                edge_v[e] = v;\n"
        "                edge_hf[e] = h;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    for (uint e = 0u; e < E; e++) {\n"
        "        if (tmp_ecnt[e] != 2u) { pgm_set_flag(st, PGM_ST_RANGE); return; }\n"
        "    }\n"
        "    atomic_store_explicit(&st->counts[0], p.b1 - p.b0, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[2], N, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[3], E, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void pgm_lbp_batch(\n"
        "    device const uint *row_ptr [[buffer(0)]],\n"
        "    device const uint *col_idx [[buffer(1)]],\n"
        "    device const uint *rev_idx [[buffer(2)]],\n"
        "    device const uint *edge_id [[buffer(3)]],\n"
        "    device const uint *edge_u [[buffer(4)]],\n"
        "    device const uint *edge_v [[buffer(5)]],\n"
        "    device const uint *edge_hf [[buffer(6)]],\n"
        "    device const float *unary [[buffer(7)]],\n"
        "    device const float *pairwise [[buffer(8)]],\n"
        "    device float *msg_buf [[buffer(9)]],\n"
        "    device float *node_belief [[buffer(10)]],\n"
        "    device float *edge_belief [[buffer(11)]],\n"
        "    device uint *map_states [[buffer(12)]],\n"
        "    device float *bethe_fe [[buffer(13)]],\n"
        "    device uint *iters_out [[buffer(14)]],\n"
        "    device PgmStat *st [[buffer(15)]],\n"
        "    device float *batch_met [[buffer(16)]],\n"
        "    constant PgmLbpP &p [[buffer(17)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b0 + tg_id;\n"
        "    if (b >= p.b1) return;\n"
        "    uint N = p.N, E = p.E, K = p.K, KK = K * K;\n"
        "    bool is_max = (p.kind == 1u);\n"
        "    device const float *u_b = unary + (ulong(b) * N) * K;\n"
        "    device const float *pw_b = pairwise + (ulong(b) * E) * KK;\n"
        "\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    threadgroup float tg_red[9];\n"
        "    threadgroup float tg_red2[8];\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint lbad = 0u;\n"
        "    for (uint i = tid; i < N * K; i += 256u) {\n"
        "        if (!isfinite(u_b[i])) lbad = 1u;\n"
        "    }\n"
        "    for (uint i = tid; i < E * KK; i += 256u) {\n"
        "        if (!isfinite(pw_b[i])) lbad = 1u;\n"
        "    }\n"
        "    if (simd_any(lbad != 0u) && sl == 0u) {\n"
        "        atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    ulong m_stride = ulong(2u * E) * K;\n"
        "    device float *msg_a = msg_buf + ulong(tg_id) * (2ul * m_stride + ulong(N) * K);\n"
        "    device float *msg_b = msg_a + m_stride;\n"
        "    device float *sum_in = msg_b + m_stride;\n"
        "    float init_m = is_max ? 0.0f : -log(float(K));\n"
        "    for (uint i = tid; i < 2u * E * K; i += 256u) msg_a[i] = init_m;\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint W = (K <= 4u) ? 4u : (K <= 8u) ? 8u : (K <= 16u) ? 16u : 32u;\n"
        "    uint nodes_per_tg = 256u / W;\n"
        "    uint grp = tid / W;\n"
        "    uint s = tid & (W - 1u);\n"
        "    uint base_sl = sl & ~(W - 1u);\n"
        "    float damp = p.damping;\n"
        "    float omd = 1.0f - damp;\n"
        "    device float *m_cur = msg_a;\n"
        "    device float *m_nxt = msg_b;\n"
        "    uint it_done = 0u;\n"
        "    uint conv = (E == 0u) ? 1u : 0u;\n"
        "\n"
        "    for (uint it = 0u; it < p.max_iters && E > 0u; it++) {\n"
        "        float lmax_d = 0.0f;\n"
        "        for (uint u = grp; u < N; u += nodes_per_tg) {\n"
        "            uint h0 = row_ptr[u], h1 = row_ptr[u + 1u];\n"
        "            if (h0 == h1) continue;\n"
        "            float su = (s < K) ? u_b[u * K + s] : 0.0f;\n"
        "            for (uint h = h0; h < h1; h++) {\n"
        "                if (s < K) su += m_cur[rev_idx[h] * K + s];\n"
        "            }\n"
        "            for (uint h = h0; h < h1; h++) {\n"
        "                uint v = col_idx[h];\n"
        "                uint rh = rev_idx[h];\n"
        "                uint e = edge_id[h];\n"
        "                float q_s = (s < K) ? (su - m_cur[rh * K + s]) : 0.0f;\n"
        "                device const float *psi = pw_b + ulong(e) * KK;\n"
        "                float mnew = -FLT_MAX;\n"
        "                if (!is_max) {\n"
        "                    if (u < v) {\n"
        "                        float mx = -FLT_MAX;\n"
        "                        for (uint a = 0u; a < K; a++) {\n"
        "                            float qa = simd_shuffle(q_s, ushort(base_sl + a));\n"
        "                            if (s < K) {\n"
        "                                float val = qa + psi[a * K + s];\n"
        "                                if (val > mx) mx = val;\n"
        "                            }\n"
        "                        }\n"
        "                        float es = 0.0f;\n"
        "                        for (uint a = 0u; a < K; a++) {\n"
        "                            float qa = simd_shuffle(q_s, ushort(base_sl + a));\n"
        "                            if (s < K) {\n"
        "                                float d = (qa + psi[a * K + s]) - mx;\n"
        "                                if (d > -88.0f) es += exp(d);\n"
        "                            }\n"
        "                        }\n"
        "                        if (s < K) mnew = mx + log(es);\n"
        "                    } else {\n"
        "                        // u > v: psi indexed [x_v = d, x_u = a], coalesced across s = a\n"
        "                        for (uint d = 0u; d < K; d++) {\n"
        "                            float val = (s < K) ? (q_s + psi[d * K + s]) : -FLT_MAX;\n"
        "                            float mx = sub_max_f(val, W);\n"
        "                            float ev = (s < K && (val - mx) > -88.0f) ? exp(val - mx) : 0.0f;\n"
        "                            float es = sub_sum_f(ev, W);\n"
        "                            if (s == d) mnew = mx + log(es);\n"
        "                        }\n"
        "                    }\n"
        "                    float nmx = sub_max_f(s < K ? mnew : -FLT_MAX, W);\n"
        "                    float nev = (s < K && (mnew - nmx) > -88.0f) ? exp(mnew - nmx) : 0.0f;\n"
        "                    float lnorm = nmx + log(sub_sum_f(nev, W));\n"
        "                    float oldm = (s < K) ? m_cur[h * K + s] : 0.0f;\n"
        "                    float dm = (s < K) ? (omd * (mnew - lnorm) + damp * oldm) : -FLT_MAX;\n"
        "                    float nmx2 = sub_max_f(dm, W);\n"
        "                    float nev2 = (s < K && (dm - nmx2) > -88.0f) ? exp(dm - nmx2) : 0.0f;\n"
        "                    float lnorm2 = nmx2 + log(sub_sum_f(nev2, W));\n"
        "                    if (s < K) {\n"
        "                        float fin = dm - lnorm2;\n"
        "                        m_nxt[h * K + s] = fin;\n"
        "                        float df = fabs(fin - oldm);\n"
        "                        if (df > lmax_d) lmax_d = df;\n"
        "                    }\n"
        "                } else {\n"
        "                    if (u < v) {\n"
        "                        for (uint a = 0u; a < K; a++) {\n"
        "                            float qa = simd_shuffle(q_s, ushort(base_sl + a));\n"
        "                            if (s < K) {\n"
        "                                float val = qa + psi[a * K + s];\n"
        "                                if (val > mnew) mnew = val;\n"
        "                            }\n"
        "                        }\n"
        "                    } else {\n"
        "                        for (uint d = 0u; d < K; d++) {\n"
        "                            float val = (s < K) ? (q_s + psi[d * K + s]) : -FLT_MAX;\n"
        "                            float mx = sub_max_f(val, W);\n"
        "                            if (s == d) mnew = mx;\n"
        "                        }\n"
        "                    }\n"
        "                    float nmx = sub_max_f(s < K ? mnew : -FLT_MAX, W);\n"
        "                    float oldm = (s < K) ? m_cur[h * K + s] : 0.0f;\n"
        "                    float dm = (s < K) ? (omd * (mnew - nmx) + damp * oldm) : -FLT_MAX;\n"
        "                    float nmx2 = sub_max_f(dm, W);\n"
        "                    if (s < K) {\n"
        "                        float fin = dm - nmx2;\n"
        "                        m_nxt[h * K + s] = fin;\n"
        "                        float df = fabs(fin - oldm);\n"
        "                        if (df > lmax_d) lmax_d = df;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float sg_d = simd_max(lmax_d);\n"
        "        if (sl == 0u) tg_red[sg_id] = sg_d;\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float gd = tg_red[0];\n"
        "            for (uint i = 1u; i < 8u; i++) if (tg_red[i] > gd) gd = tg_red[i];\n"
        "            tg_red[8] = gd;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        device float *sw = m_cur; m_cur = m_nxt; m_nxt = sw;\n"
        "        it_done = it + 1u;\n"
        "        if (tg_red[8] < p.tol) { conv = 1u; break; }\n"
        "    }\n"
        "\n"
        "    if (tid == 0u) {\n"
        "        atomic_fetch_max_explicit(&st->max_iters, it_done, memory_order_relaxed);\n"
        "        if (conv != 0u) atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "        if (p.has_it != 0u) iters_out[b] = it_done;\n"
        "    }\n"
        "\n"
        "    // Final node sums, node beliefs, MAP states, and Bethe node terms\n"
        "    device float *nb_b = node_belief + (ulong(b) * N) * K;\n"
        "    device uint *ms_b = map_states + ulong(b) * N;\n"
        "    float u_loc = 0.0f, h_loc = 0.0f, pk_loc = 0.0f;\n"
        "    for (uint u = grp; u < N; u += nodes_per_tg) {\n"
        "        uint h0 = row_ptr[u], h1 = row_ptr[u + 1u];\n"
        "        uint deg = h1 - h0;\n"
        "        float th = (s < K) ? u_b[u * K + s] : 0.0f;\n"
        "        float su = th;\n"
        "        for (uint h = h0; h < h1; h++) {\n"
        "            if (s < K) su += m_cur[rev_idx[h] * K + s];\n"
        "        }\n"
        "        if (s < K) sum_in[u * K + s] = su;\n"
        "        float mx = sub_max_f(s < K ? su : -FLT_MAX, W);\n"
        "        float ev = (s < K && (su - mx) > -88.0f) ? exp(su - mx) : 0.0f;\n"
        "        float lnorm = mx + log(sub_sum_f(ev, W));\n"
        "        if (!isfinite(lnorm) && s == 0u) pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "        float lb = (s < K) ? (su - lnorm) : 0.0f;\n"
        "        float pr = (s < K && lb > -88.0f) ? exp(lb) : 0.0f;\n"
        "        if (s < K) {\n"
        "            nb_b[u * K + s] = pr;\n"
        "            if (pr > pk_loc) pk_loc = pr;\n"
        "            u_loc -= pr * th;\n"
        "            if (pr > 0.0f) h_loc += (float(deg) - 1.0f) * (pr * lb);\n"
        "        }\n"
        "        if (p.has_ms != 0u) {\n"
        "            uint cand = (s < K && su == mx) ? s : 1024u;\n"
        "            uint arg = sub_min_u(cand, W);\n"
        "            if (arg >= K) arg = 0u;\n"
        "            if (s == 0u) ms_b[u] = arg;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    // Pairwise edge beliefs & Bethe edge terms\n"
        "    if (p.has_eb != 0u || p.has_fe != 0u) {\n"
        "        device float *eb_b = edge_belief + (ulong(b) * E) * KK;\n"
        "        for (uint e = grp; e < E; e += nodes_per_tg) {\n"
        "            uint u = edge_u[e], v = edge_v[e];\n"
        "            uint hf = edge_hf[e], hr = rev_idx[hf];\n"
        "            float qu_s = (s < K) ? (sum_in[u * K + s] - m_cur[hr * K + s]) : 0.0f;\n"
        "            float qv_s = (s < K) ? (sum_in[v * K + s] - m_cur[hf * K + s]) : 0.0f;\n"
        "            device const float *psi = pw_b + ulong(e) * KK;\n"
        "            float emx = -FLT_MAX;\n"
        "            for (uint a = 0u; a < K; a++) {\n"
        "                float qa = simd_shuffle(qu_s, ushort(base_sl + a));\n"
        "                if (s < K) {\n"
        "                    float val = qa + qv_s + psi[a * K + s];\n"
        "                    if (val > emx) emx = val;\n"
        "                }\n"
        "            }\n"
        "            emx = sub_max_f(emx, W);\n"
        "            float es = 0.0f;\n"
        "            for (uint a = 0u; a < K; a++) {\n"
        "                float qa = simd_shuffle(qu_s, ushort(base_sl + a));\n"
        "                if (s < K) {\n"
        "                    float d = (qa + qv_s + psi[a * K + s]) - emx;\n"
        "                    if (d > -88.0f) es += exp(d);\n"
        "                }\n"
        "            }\n"
        "            float lZe = emx + log(sub_sum_f(es, W));\n"
        "            for (uint a = 0u; a < K; a++) {\n"
        "                float qa = simd_shuffle(qu_s, ushort(base_sl + a));\n"
        "                if (s < K) {\n"
        "                    float ps = psi[a * K + s];\n"
        "                    float lb = (qa + qv_s + ps) - lZe;\n"
        "                    float pr = (lb > -88.0f) ? exp(lb) : 0.0f;\n"
        "                    if (p.has_eb != 0u) eb_b[ulong(e) * KK + a * K + s] = pr;\n"
        "                    u_loc -= pr * ps;\n"
        "                    if (pr > 0.0f) h_loc -= pr * lb;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "\n"
        "    float su_sg = simd_sum(u_loc);\n"
        "    float sh_sg = simd_sum(h_loc);\n"
        "    if (sl == 0u) { tg_red[sg_id] = su_sg; tg_red2[sg_id] = sh_sg; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float f_bethe = 0.0f;\n"
        "    if (tid == 0u) {\n"
        "        float tu = 0.0f, th = 0.0f;\n"
        "        for (uint i = 0u; i < 8u; i++) { tu += tg_red[i]; th += tg_red2[i]; }\n"
        "        f_bethe = tu - th;\n"
        "        if (!isfinite(f_bethe)) pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "        else if (p.has_fe != 0u) bethe_fe[b] = f_bethe;\n"
        "    }\n"
        "    float pk_sg = simd_max(pk_loc);\n"
        "    if (sl == 0u) tg_red[sg_id] = pk_sg;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float bpk = tg_red[0];\n"
        "    for (uint i = 1u; i < 8u; i++) if (tg_red[i] > bpk) bpk = tg_red[i];\n"
        "    float lss = 0.0f;\n"
        "    if (bpk > 0.0f) {\n"
        "        for (uint i = tid; i < N * K; i += 256u) {\n"
        "            float r = nb_b[i] / bpk;\n"
        "            lss += r * r;\n"
        "        }\n"
        "    }\n"
        "    float ss_sg = simd_sum(lss);\n"
        "    if (sl == 0u) tg_red2[sg_id] = ss_sg;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float tss = 0.0f;\n"
        "        for (uint i = 0u; i < 8u; i++) tss += tg_red2[i];\n"
        "        batch_met[tg_id * 5u + 0u] = f_bethe;\n"
        "        batch_met[tg_id * 5u + 1u] = float(it_done);\n"
        "        batch_met[tg_id * 5u + 2u] = bpk;\n"
        "        batch_met[tg_id * 5u + 3u] = tss;\n"
        "        batch_met[tg_id * 5u + 4u] = bpk;\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 3: Single-CB Parallel Edge-Colored TRW-S / MPLP MAP Solver\n"
        "// -------------------------------------------------------------------\n"
        "kernel void pgm_trw_setup(\n"
        "    device const uint *row_ptr [[buffer(0)]],\n"
        "    device const uint *col_idx [[buffer(1)]],\n"
        "    device const uint *rev_idx [[buffer(2)]],\n"
        "    device const uint *edge_id [[buffer(3)]],\n"
        "    device const float *rho [[buffer(4)]],\n"
        "    device uint *edge_u [[buffer(5)]],\n"
        "    device uint *edge_v [[buffer(6)]],\n"
        "    device uint *ec_ptr [[buffer(7)]],\n"
        "    device uint *ec_edges [[buffer(8)]],\n"
        "    device uint *vc_ptr [[buffer(9)]],\n"
        "    device uint *vc_nodes [[buffer(10)]],\n"
        "    device uint *tmp [[buffer(11)]],\n"
        "    device PgmStat *st [[buffer(12)]],\n"
        "    constant PgmTrwP &p [[buffer(13)]],\n"
        "    uint tid [[thread_position_in_threadgroup]]) {\n"
        "    if (tid != 0u) return;\n"
        "    uint N = p.N, E = p.E;\n"
        "    // Strict NONFINITE > RANGE validation on rho\n"
        "    if (p.has_rho != 0u && E > 0u) {\n"
        "        uint rfl = 0u;\n"
        "        for (uint e = 0u; e < E; e++) {\n"
        "            float re = rho[e];\n"
        "            if (!isfinite(re)) rfl |= PGM_ST_NONFINITE;\n"
        "            else if (re <= 0.0f || re > 1.0f) rfl |= PGM_ST_RANGE;\n"
        "        }\n"
        "        if (rfl != 0u) { pgm_set_flag(st, rfl); return; }\n"
        "    }\n"
        "    if (row_ptr[0] != 0u || row_ptr[N] != 2u * E) {\n"
        "        pgm_set_flag(st, PGM_ST_RANGE); return;\n"
        "    }\n"
        "    uint max_deg = 0u;\n"
        "    for (uint i = 0u; i < N; i++) {\n"
        "        if (row_ptr[i] > row_ptr[i + 1u]) {\n"
        "            pgm_set_flag(st, PGM_ST_RANGE); return;\n"
        "        }\n"
        "        uint d = row_ptr[i + 1u] - row_ptr[i];\n"
        "        if (d > max_deg) max_deg = d;\n"
        "    }\n"
        "    // tmp slices: seen[N], ecnt[E], vcol[N], ecol[E], mark[2*N+4], cur[2*N+4]\n"
        "    uint cap = 2u * max_deg + 2u;\n"
        "    if (cap < N + 2u) cap = N + 2u;\n"
        "    device uint *seen = tmp;\n"
        "    device uint *ecnt = seen + N;\n"
        "    device uint *vcol = ecnt + (E > 0u ? E : 1u);\n"
        "    device uint *ecol = vcol + N;\n"
        "    device uint *mark = ecol + (E > 0u ? E : 1u);\n"
        "    device uint *cur = mark + cap;\n"
        "    for (uint i = 0u; i < N; i++) seen[i] = PGM_NO_PARENT;\n"
        "    for (uint e = 0u; e < E; e++) ecnt[e] = 0u;\n"
        "    for (uint u = 0u; u < N; u++) {\n"
        "        for (uint h = row_ptr[u]; h < row_ptr[u + 1u]; h++) {\n"
        "            uint v = col_idx[h], rh = rev_idx[h], e = edge_id[h];\n"
        "            if (v >= N || v == u || rh >= 2u * E || rh == h || e >= E) {\n"
        "                pgm_set_flag(st, PGM_ST_RANGE); return;\n"
        "            }\n"
        "            if (rev_idx[rh] != h || col_idx[rh] != u || edge_id[rh] != e) {\n"
        "                pgm_set_flag(st, PGM_ST_RANGE); return;\n"
        "            }\n"
        "            if (rh < row_ptr[v] || rh >= row_ptr[v + 1u]) {\n"
        "                pgm_set_flag(st, PGM_ST_RANGE); return;\n"
        "            }\n"
        "            if (seen[v] == u) { pgm_set_flag(st, PGM_ST_RANGE); return; }\n"
        "            seen[v] = u;\n"
        "            ecnt[e]++;\n"
        "            if (u < v) { edge_u[e] = u; edge_v[e] = v; }\n"
        "        }\n"
        "    }\n"
        "    for (uint e = 0u; e < E; e++) {\n"
        "        if (ecnt[e] != 2u) { pgm_set_flag(st, PGM_ST_RANGE); return; }\n"
        "    }\n"
        "\n"
        "    // Greedy vertex coloring (exact match to CPU)\n"
        "    uint vc_cap = max_deg + 2u;\n"
        "    for (uint i = 0u; i < N; i++) vcol[i] = PGM_NO_PARENT;\n"
        "    for (uint i = 0u; i < vc_cap; i++) mark[i] = PGM_NO_PARENT;\n"
        "    uint n_vc = 0u;\n"
        "    for (uint u = 0u; u < N; u++) {\n"
        "        for (uint h = row_ptr[u]; h < row_ptr[u + 1u]; h++) {\n"
        "            uint c = vcol[col_idx[h]];\n"
        "            if (c < vc_cap) mark[c] = u;\n"
        "        }\n"
        "        uint c = 0u;\n"
        "        while (c < vc_cap && mark[c] == u) c++;\n"
        "        vcol[u] = c;\n"
        "        if (c + 1u > n_vc) n_vc = c + 1u;\n"
        "    }\n"
        "    for (uint c = 0u; c <= n_vc; c++) vc_ptr[c] = 0u;\n"
        "    for (uint u = 0u; u < N; u++) vc_ptr[vcol[u] + 1u]++;\n"
        "    for (uint c = 0u; c < n_vc; c++) {\n"
        "        vc_ptr[c + 1u] += vc_ptr[c];\n"
        "        cur[c] = vc_ptr[c];\n"
        "    }\n"
        "    for (uint u = 0u; u < N; u++) vc_nodes[cur[vcol[u]]++] = u;\n"
        "\n"
        "    // Greedy edge coloring (exact match to CPU)\n"
        "    uint n_ec = 0u;\n"
        "    if (E > 0u) {\n"
        "        uint ec_cap = 2u * max_deg + 2u;\n"
        "        for (uint e = 0u; e < E; e++) ecol[e] = PGM_NO_PARENT;\n"
        "        for (uint i = 0u; i < ec_cap; i++) mark[i] = PGM_NO_PARENT;\n"
        "        for (uint e = 0u; e < E; e++) {\n"
        "            uint u = edge_u[e], v = edge_v[e];\n"
        "            for (uint h = row_ptr[u]; h < row_ptr[u + 1u]; h++) {\n"
        "                uint c = ecol[edge_id[h]];\n"
        "                if (c < ec_cap) mark[c] = e;\n"
        "            }\n"
        "            for (uint h = row_ptr[v]; h < row_ptr[v + 1u]; h++) {\n"
        "                uint c = ecol[edge_id[h]];\n"
        "                if (c < ec_cap) mark[c] = e;\n"
        "            }\n"
        "            uint c = 0u;\n"
        "            while (c < ec_cap && mark[c] == e) c++;\n"
        "            ecol[e] = c;\n"
        "            if (c + 1u > n_ec) n_ec = c + 1u;\n"
        "        }\n"
        "        for (uint c = 0u; c <= n_ec; c++) ec_ptr[c] = 0u;\n"
        "        for (uint e = 0u; e < E; e++) ec_ptr[ecol[e] + 1u]++;\n"
        "        for (uint c = 0u; c < n_ec; c++) {\n"
        "            ec_ptr[c + 1u] += ec_ptr[c];\n"
        "            cur[c] = ec_ptr[c];\n"
        "        }\n"
        "        for (uint e = 0u; e < E; e++) ec_edges[cur[ecol[e]]++] = e;\n"
        "    }\n"
        "    st->aux_u0 = n_ec;\n"
        "    st->aux_u1 = n_vc;\n"
        "    atomic_store_explicit(&st->counts[0], p.b1 - p.b0, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[2], N, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[3], E, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void pgm_trw_batch(\n"
        "    device const uint *row_ptr [[buffer(0)]],\n"
        "    device const uint *col_idx [[buffer(1)]],\n"
        "    device const uint *edge_id [[buffer(2)]],\n"
        "    device const uint *edge_u [[buffer(3)]],\n"
        "    device const uint *edge_v [[buffer(4)]],\n"
        "    device const uint *ec_ptr [[buffer(5)]],\n"
        "    device const uint *ec_edges [[buffer(6)]],\n"
        "    device const uint *vc_ptr [[buffer(7)]],\n"
        "    device const uint *vc_nodes [[buffer(8)]],\n"
        "    device const float *unary [[buffer(9)]],\n"
        "    device const float *pairwise [[buffer(10)]],\n"
        "    device const float *rho [[buffer(11)]],\n"
        "    device float *ws_buf [[buffer(12)]],\n"
        "    device uint *map_states [[buffer(13)]],\n"
        "    device float *dual_bound [[buffer(14)]],\n"
        "    device float *primal_score [[buffer(15)]],\n"
        "    device float *gap_out [[buffer(16)]],\n"
        "    device uint *iters_out [[buffer(17)]],\n"
        "    device PgmStat *st [[buffer(18)]],\n"
        "    device float *batch_met [[buffer(19)]],\n"
        "    constant PgmTrwP &p [[buffer(20)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b0 + tg_id;\n"
        "    if (b >= p.b1) return;\n"
        "    uint N = p.N, E = p.E, K = p.K, KK = K * K;\n"
        "    uint n_ec = st->aux_u0, n_vc = st->aux_u1;\n"
        "    device const float *u_b = unary + (ulong(b) * N) * K;\n"
        "    device const float *pw_b = pairwise + (ulong(b) * E) * KK;\n"
        "\n"
        "    threadgroup atomic_uint tg_bad;\n"
        "    threadgroup float tg_red[9];\n"
        "    threadgroup atomic_uint tg_chg;\n"
        "    if (tid == 0u) atomic_store_explicit(&tg_bad, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint lbad = 0u;\n"
        "    for (uint i = tid; i < N * K; i += 256u) if (!isfinite(u_b[i])) lbad = 1u;\n"
        "    for (uint i = tid; i < E * KK; i += 256u) if (!isfinite(pw_b[i])) lbad = 1u;\n"
        "    if (simd_any(lbad != 0u) && sl == 0u) {\n"
        "        atomic_fetch_or_explicit(&tg_bad, 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&tg_bad, memory_order_relaxed) != 0u) {\n"
        "        if (tid == 0u) pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    ulong per_b = ulong(N) * K + 2ul * ulong(E) * K;\n"
        "    device float *tb = ws_buf + ulong(tg_id) * per_b;\n"
        "    device float *du = tb + ulong(N) * K;\n"
        "    device float *dv = du + ulong(E) * K;\n"
        "    for (uint i = tid; i < N * K; i += 256u) tb[i] = u_b[i];\n"
        "    for (uint i = tid; i < 2u * E * K; i += 256u) du[i] = 0.0f;\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint W = (K <= 4u) ? 4u : (K <= 8u) ? 8u : (K <= 16u) ? 16u : 32u;\n"
        "    uint grps = 256u / W;\n"
        "    uint grp = tid / W;\n"
        "    uint s = tid & (W - 1u);\n"
        "    uint base_sl = sl & ~(W - 1u);\n"
        "\n"
        "    // Helper lambda-style dual evaluation inline\n"
        "    float ldual = 0.0f;\n"
        "    for (uint i = grp; i < N; i += grps) {\n"
        "        float v = (s < K) ? tb[i * K + s] : -FLT_MAX;\n"
        "        float mx = sub_max_f(v, W);\n"
        "        if (s == 0u) ldual += mx;\n"
        "    }\n"
        "    for (uint e = grp; e < E; e += grps) {\n"
        "        device const float *psi = pw_b + ulong(e) * KK;\n"
        "        float dv_s = (s < K) ? dv[e * K + s] : 0.0f;\n"
        "        float du_s = (s < K) ? du[e * K + s] : 0.0f;\n"
        "        float mx = -FLT_MAX;\n"
        "        for (uint a = 0u; a < K; a++) {\n"
        "            float dua = simd_shuffle(du_s, ushort(base_sl + a));\n"
        "            if (s < K) {\n"
        "                float val = psi[a * K + s] - dua - dv_s;\n"
        "                if (val > mx) mx = val;\n"
        "            }\n"
        "        }\n"
        "        mx = sub_max_f(mx, W);\n"
        "        if (s == 0u) ldual += mx;\n"
        "    }\n"
        "    float dsg = simd_sum(ldual);\n"
        "    if (sl == 0u) tg_red[sg_id] = dsg;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float td = 0.0f;\n"
        "        for (uint i = 0u; i < 8u; i++) td += tg_red[i];\n"
        "        tg_red[8] = td;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float prev_d = tg_red[8];\n"
        "    uint it_done = 0u;\n"
        "\n"
        "    for (uint it = 0u; it < p.max_iters && E > 0u; it++) {\n"
        "        for (uint pass = 0u; pass < 2u; pass++) {\n"
        "            for (uint ci = 0u; ci < n_ec; ci++) {\n"
        "                uint col = (pass == 0u) ? ci : (n_ec - 1u - ci);\n"
        "                uint p0 = ec_ptr[col], p1 = ec_ptr[col + 1u];\n"
        "                for (uint ei = p0 + grp; ei < p1; ei += grps) {\n"
        "                    uint e = ec_edges[ei];\n"
        "                    uint u = edge_u[e], v = edge_v[e];\n"
        "                    float re = (p.has_rho != 0u) ? rho[e] : p.default_rho;\n"
        "                    float alpha = (pass == 0u) ? (1.0f - 0.5f * re) : (0.5f * re);\n"
        "                    float oma = 1.0f - alpha;\n"
        "                    float qu_s = (s < K) ? (tb[u * K + s] - du[e * K + s]) : 0.0f;\n"
        "                    float qv_s = (s < K) ? (tb[v * K + s] - dv[e * K + s]) : 0.0f;\n"
        "                    device const float *psi = pw_b + ulong(e) * KK;\n"
        "                    float mu_s = -FLT_MAX;\n"
        "                    float mv_s = -FLT_MAX;\n"
        "                    for (uint a = 0u; a < K; a++) {\n"
        "                        float qua = simd_shuffle(qu_s, ushort(base_sl + a));\n"
        "                        float ps = (s < K) ? psi[a * K + s] : 0.0f;\n"
        "                        float su_val = (s < K) ? (qv_s + ps) : -FLT_MAX;\n"
        "                        float mx_u = sub_max_f(su_val, W);\n"
        "                        if (s == a) mu_s = mx_u;\n"
        "                        if (s < K) {\n"
        "                            float sv_val = qua + ps;\n"
        "                            if (sv_val > mv_s) mv_s = sv_val;\n"
        "                        }\n"
        "                    }\n"
        "                    if (s < K) {\n"
        "                        float ndu = -oma * qu_s + alpha * mu_s;\n"
        "                        float ndv = -alpha * qv_s + oma * mv_s;\n"
        "                        du[e * K + s] = ndu;\n"
        "                        dv[e * K + s] = ndv;\n"
        "                        tb[u * K + s] = qu_s + ndu;\n"
        "                        tb[v * K + s] = qv_s + ndv;\n"
        "                    }\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "            }\n"
        "        }\n"
        "        it_done = it + 1u;\n"
        "        // Evaluate exact dual upper bound D(mu)\n"
        "        float cd = 0.0f;\n"
        "        for (uint i = grp; i < N; i += grps) {\n"
        "            float v = (s < K) ? tb[i * K + s] : -FLT_MAX;\n"
        "            float mx = sub_max_f(v, W);\n"
        "            if (s == 0u) cd += mx;\n"
        "        }\n"
        "        for (uint e = grp; e < E; e += grps) {\n"
        "            device const float *psi = pw_b + ulong(e) * KK;\n"
        "            float dv_s = (s < K) ? dv[e * K + s] : 0.0f;\n"
        "            float du_s = (s < K) ? du[e * K + s] : 0.0f;\n"
        "            float mx = -FLT_MAX;\n"
        "            for (uint a = 0u; a < K; a++) {\n"
        "                float dua = simd_shuffle(du_s, ushort(base_sl + a));\n"
        "                if (s < K) {\n"
        "                    float val = psi[a * K + s] - dua - dv_s;\n"
        "                    if (val > mx) mx = val;\n"
        "                }\n"
        "            }\n"
        "            mx = sub_max_f(mx, W);\n"
        "            if (s == 0u) cd += mx;\n"
        "        }\n"
        "        float csg = simd_sum(cd);\n"
        "        if (sl == 0u) tg_red[sg_id] = csg;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float td = 0.0f;\n"
        "            for (uint i = 0u; i < 8u; i++) td += tg_red[i];\n"
        "            tg_red[8] = td;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        float cur_d = tg_red[8];\n"
        "        float drop = prev_d - cur_d;\n"
        "        prev_d = cur_d;\n"
        "        if (it >= 2u && drop >= -1e-6f && drop < p.tol) break;\n"
        "    }\n"
        "\n"
        "    // Primal decoding: node argmax + 4 vertex-colored parallel ICM sweeps\n"
        "    device uint *ms = map_states + ulong(b) * N;\n"
        "    for (uint i = grp; i < N; i += grps) {\n"
        "        float v = (s < K) ? tb[i * K + s] : -FLT_MAX;\n"
        "        float mx = sub_max_f(v, W);\n"
        "        uint arg = sub_min_u((s < K && v == mx) ? s : 1024u, W);\n"
        "        if (arg >= K) arg = 0u;\n"
        "        if (s == 0u) ms[i] = arg;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "\n"
        "    for (uint sw = 0u; sw < 4u && E > 0u; sw++) {\n"
        "        if (tid == 0u) atomic_store_explicit(&tg_chg, 0u, memory_order_relaxed);\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint vc = 0u; vc < n_vc; vc++) {\n"
        "            uint p0 = vc_ptr[vc], p1 = vc_ptr[vc + 1u];\n"
        "            uint lchg = 0u;\n"
        "            for (uint ni = p0 + grp; ni < p1; ni += grps) {\n"
        "                uint u = vc_nodes[ni];\n"
        "                uint h0 = row_ptr[u], h1 = row_ptr[u + 1u];\n"
        "                float sc = (s < K) ? u_b[u * K + s] : -FLT_MAX;\n"
        "                if (s < K) {\n"
        "                    for (uint h = h0; h < h1; h++) {\n"
        "                        uint v = col_idx[h];\n"
        "                        uint e = edge_id[h];\n"
        "                        uint xv = ms[v];\n"
        "                        device const float *psi = pw_b + ulong(e) * KK;\n"
        "                        sc += (u < v) ? psi[s * K + xv] : psi[xv * K + s];\n"
        "                    }\n"
        "                }\n"
        "                float mx = sub_max_f(sc, W);\n"
        "                uint best = sub_min_u((s < K && sc == mx) ? s : 1024u, W);\n"
        "                if (best >= K) best = 0u;\n"
        "                if (s == 0u && best != ms[u]) {\n"
        "                    ms[u] = best;\n"
        "                    lchg = 1u;\n"
        "                }\n"
        "            }\n"
        "            if (simd_any(lchg != 0u) && sl == 0u) {\n"
        "                atomic_fetch_or_explicit(&tg_chg, 1u, memory_order_relaxed);\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        if (atomic_load_explicit(&tg_chg, memory_order_relaxed) == 0u) break;\n"
        "    }\n"
        "\n"
        "    // Exact primal score P(x) on original potentials\n"
        "    float lp = 0.0f;\n"
        "    for (uint i = tid; i < N; i += 256u) lp += u_b[i * K + ms[i]];\n"
        "    for (uint e = tid; e < E; e += 256u) {\n"
        "        uint u = edge_u[e], v = edge_v[e];\n"
        "        lp += pw_b[ulong(e) * KK + ms[u] * K + ms[v]];\n"
        "    }\n"
        "    float psg = simd_sum(lp);\n"
        "    if (sl == 0u) tg_red[sg_id] = psg;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float ps = 0.0f;\n"
        "        for (uint i = 0u; i < 8u; i++) ps += tg_red[i];\n"
        "        float gap = prev_d - ps;\n"
        "        if (gap < 0.0f && gap > -1e-4f) gap = 0.0f;\n"
        "        if (!isfinite(prev_d) || !isfinite(ps)) {\n"
        "            pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "            return;\n"
        "        }\n"
        "        dual_bound[b] = prev_d;\n"
        "        primal_score[b] = ps;\n"
        "        if (p.has_gap != 0u) gap_out[b] = gap;\n"
        "        if (p.has_it != 0u) iters_out[b] = it_done;\n"
        "        atomic_fetch_max_explicit(&st->max_iters, it_done, memory_order_relaxed);\n"
        "        if (gap < 1e-4f) atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "        float pk = fabs(prev_d);\n"
        "        batch_met[tg_id * 5u + 0u] = prev_d;\n"
        "        batch_met[tg_id * 5u + 1u] = ps;\n"
        "        batch_met[tg_id * 5u + 2u] = pk;\n"
        "        batch_met[tg_id * 5u + 3u] = pk > 0.0f ? 1.0f : 0.0f;\n"
        "        batch_met[tg_id * 5u + 4u] = pk;\n"
        "    }\n"
        "}\n";
}

static NSString *pgm_metal_source_part2(void)
{
    return
        @"// -------------------------------------------------------------------\n"
        "// PILLAR 4: Batched Graphical Lasso (Witten-Friedman-Tibshirani BCD)\n"
        "// -------------------------------------------------------------------\n"
        "static inline float soft_thresh_g(float x, float lam) {\n"
        "    if (x > lam) return x - lam;\n"
        "    if (x < -lam) return x + lam;\n"
        "    return 0.0f;\n"
        "}\n"
        "\n"
        "static inline bool chol_logdet_sram_rl(threadgroup float *A, uint P,\n"
        "                                       uint st, uint sl,\n"
        "                                       thread float &ld_out) {\n"
        "    float ld = 0.0f;\n"
        "    uint i0 = sl, i1 = sl + 32u;\n"
        "    for (uint k = 0u; k < P; k++) {\n"
        "        float d = 0.0f;\n"
        "        int ok = 1;\n"
        "        if (sl == 0u) {\n"
        "            float akk = A[k * st + k];\n"
        "            if (!(akk > 0.0f) || !isfinite(akk)) ok = 0;\n"
        "            else { d = sqrt(akk); A[k * st + k] = d; ld += 2.0f * log(d); }\n"
        "        }\n"
        "        if (simd_broadcast(ok, 0) == 0) return false;\n"
        "        float dk = simd_broadcast(d, 0);\n"
        "        float l0 = 0.0f, l1 = 0.0f;\n"
        "        if (i0 > k && i0 < P) { l0 = A[i0 * st + k] / dk; A[i0 * st + k] = l0; }\n"
        "        if (i1 > k && i1 < P) { l1 = A[i1 * st + k] / dk; A[i1 * st + k] = l1; }\n"
        "        uint m0 = uint(simd_vote::vote_t(simd_ballot(l0 != 0.0f)));\n"
        "        uint m1 = uint(simd_vote::vote_t(simd_ballot(l1 != 0.0f)));\n"
        "        while (m0 != 0u) {\n"
        "            uint r = ctz(m0); m0 &= (m0 - 1u);\n"
        "            float lrk = simd_broadcast(l0, ushort(r));\n"
        "            if (i0 > k && i0 <= r && l0 != 0.0f) {\n"
        "                A[r * st + i0] = fma(-lrk, l0, A[r * st + i0]);\n"
        "            }\n"
        "        }\n"
        "        while (m1 != 0u) {\n"
        "            uint rl = ctz(m1); m1 &= (m1 - 1u);\n"
        "            uint r = rl + 32u;\n"
        "            float lrk = simd_broadcast(l1, ushort(rl));\n"
        "            if (i0 > k && i0 < P && l0 != 0.0f) {\n"
        "                A[r * st + i0] = fma(-lrk, l0, A[r * st + i0]);\n"
        "            }\n"
        "            if (i1 > k && i1 <= r && l1 != 0.0f) {\n"
        "                A[r * st + i1] = fma(-lrk, l1, A[r * st + i1]);\n"
        "            }\n"
        "        }\n"
        "        simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    ld_out = simd_broadcast(ld, 0);\n"
        "    return true;\n"
        "}\n"
        "\n"
        "static inline bool chol_logdet_dev(device const float *A, device float *L,\n"
        "                                   uint P, uint sl, thread float &ld_out) {\n"
        "    float ld = 0.0f;\n"
        "    for (uint i = 0u; i < P; i++) {\n"
        "        for (uint j = 0u; j <= i; j++) {\n"
        "            float ps = 0.0f;\n"
        "            for (uint k = sl; k < j; k += 32u) {\n"
        "                ps = fma(L[i * P + k], L[j * P + k], ps);\n"
        "            }\n"
        "            float tot = simd_sum(ps);\n"
        "            int ok = 1;\n"
        "            if (sl == 0u) {\n"
        "                float s = A[i * P + j] - tot;\n"
        "                if (i == j) {\n"
        "                    if (!(s > 0.0f) || !isfinite(s)) {\n"
        "                        ok = 0;\n"
        "                    } else {\n"
        "                        float d = sqrt(s);\n"
        "                        L[i * P + i] = d;\n"
        "                        ld += 2.0f * log(d);\n"
        "                    }\n"
        "                } else {\n"
        "                    L[i * P + j] = s / L[j * P + j];\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_device);\n"
        "            if (simd_broadcast(ok, 0) == 0) return false;\n"
        "        }\n"
        "    }\n"
        "    ld_out = simd_broadcast(ld, 0);\n"
        "    return true;\n"
        "}\n"
        "\n"
        "kernel void pgm_glasso_sram32(\n"
        "    device const float *S [[buffer(0)]],\n"
        "    device const float *lambda_vec [[buffer(1)]],\n"
        "    device float *theta_out [[buffer(2)]],\n"
        "    device float *cov_out [[buffer(3)]],\n"
        "    device float *gap_out [[buffer(4)]],\n"
        "    device uint *iters_out [[buffer(5)]],\n"
        "    device PgmStat *st [[buffer(6)]],\n"
        "    device float *batch_met [[buffer(7)]],\n"
        "    constant PgmGlassoP &p [[buffer(8)]],\n"
        "    threadgroup float *sram [[threadgroup(0)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    uint b = p.b0 + tg_id;\n"
        "    if (b >= p.b1) return;\n"
        "    uint P = p.P, PP = P * P;\n"
        "    uint rs = ((P & 31u) == 0u) ? (P + 1u) : P;\n"
        "    if (tg_id == 0u && sl == 0u) {\n"
        "        atomic_store_explicit(&st->counts[0], p.b1 - p.b0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[2], P, memory_order_relaxed);\n"
        "    }\n"
        "    device const float *Sb = S + ulong(b) * PP;\n"
        "    float lam = (p.has_lvec != 0u) ? lambda_vec[b] : p.lambda;\n"
        "    threadgroup float *sW = sram;\n"
        "    threadgroup float *sB = sram + P * rs;\n"
        "\n"
        "    // Load Sb coalesced once into sW for bank-conflict-free symmetry + screening\n"
        "    uint vfl = 0u;\n"
        "    if (!isfinite(lam)) vfl |= PGM_ST_NONFINITE;\n"
        "    else if (lam <= 0.0f) vfl |= PGM_ST_RANGE;\n"
        "    for (uint i = 0u; i < P; i++) {\n"
        "        if (sl < P) {\n"
        "            float v = Sb[i * P + sl];\n"
        "            sW[i * rs + sl] = v;\n"
        "            if (!isfinite(v)) vfl |= PGM_ST_NONFINITE;\n"
        "            else if (sl == i && v <= 0.0f) vfl |= PGM_ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint act_mask = 0u;\n"
        "    for (uint i = 0u; i < P; i++) {\n"
        "        bool off_hit = false;\n"
        "        if (sl < P && sl != i) {\n"
        "            float sij = sW[i * rs + sl], sji = sW[sl * rs + i];\n"
        "            if (isfinite(sij) && isfinite(sji)) {\n"
        "                float asij = fabs(sij), asji = fabs(sji);\n"
        "                float mx = (asij > asji) ? asij : asji;\n"
        "                float sc = (mx > 1.0f) ? mx : 1.0f;\n"
        "                if (fabs(sij - sji) > 1e-3f * sc) vfl |= PGM_ST_RANGE;\n"
        "                if (fabs(0.5f * sij + 0.5f * sji) > lam) off_hit = true;\n"
        "            }\n"
        "        }\n"
        "        if (simd_any(off_hit)) act_mask |= (1u << i);\n"
        "    }\n"
        "    uint any_nf = simd_any((vfl & PGM_ST_NONFINITE) != 0u) ? PGM_ST_NONFINITE : 0u;\n"
        "    uint any_rg = simd_any((vfl & PGM_ST_RANGE) != 0u) ? PGM_ST_RANGE : 0u;\n"
        "    if ((any_nf | any_rg) != 0u) {\n"
        "        if (sl == 0u) pgm_set_flag(st, any_nf | any_rg);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    device float *Th = theta_out + ulong(b) * PP;\n"
        "    device float *Cov = cov_out + ulong(b) * PP;\n"
        "    if (act_mask == 0u) {\n"
        "        float sii = (sl < P) ? sW[sl * rs + sl] : 1.0f;\n"
        "        float inv = (sl < P) ? (1.0f / sii) : 1.0f;\n"
        "        if (simd_any(sl < P && (!(inv > 0.0f) || !isfinite(inv)))) {\n"
        "            if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        for (uint idx = sl; idx < PP; idx += 32u) {\n"
        "            Th[idx] = 0.0f;\n"
        "            if (p.has_cov != 0u) Cov[idx] = 0.0f;\n"
        "        }\n"
        "        if (sl < P) {\n"
        "            Th[sl * P + sl] = inv;\n"
        "            if (p.has_cov != 0u) Cov[sl * P + sl] = sii;\n"
        "        }\n"
        "        if (p.pad0 != 0u) {\n"
        "            float ld_th = simd_sum((sl < P) ? log(inv) : 0.0f);\n"
        "            float bpk = simd_max((sl < P) ? inv : 0.0f);\n"
        "            float r = (sl < P && bpk > 0.0f) ? (inv / bpk) : 0.0f;\n"
        "            float lss = simd_sum(r * r);\n"
        "            if (sl == 0u) {\n"
        "                if (p.has_gap != 0u) gap_out[b] = 0.0f;\n"
        "                if (p.has_it != 0u) iters_out[b] = 0u;\n"
        "                atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "                batch_met[tg_id * 5u + 0u] = -ld_th + float(P);\n"
        "                batch_met[tg_id * 5u + 1u] = 0.0f;\n"
        "                batch_met[tg_id * 5u + 2u] = bpk;\n"
        "                batch_met[tg_id * 5u + 3u] = lss;\n"
        "                batch_met[tg_id * 5u + 4u] = bpk;\n"
        "            }\n"
        "        } else if (sl == 0u) {\n"
        "            if (p.has_it != 0u) iters_out[b] = 0u;\n"
        "            atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float vkk0 = (sl < P) ? sW[sl * rs + sl] : 1.0f;\n"
        "    for (uint i = 0u; i < P; i++) {\n"
        "        if (sl < P) {\n"
        "            sW[i * rs + sl] = (i == sl) ? vkk0 : 0.0f;\n"
        "            sB[i * rs + sl] = 0.0f;\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float cd_tol = (p.tol * 0.05f < 1e-7f) ? (p.tol * 0.05f) : 1e-7f;\n"
        "    uint it_done = 0u;\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        float max_dw = 0.0f;\n"
        "        uint am = act_mask;\n"
        "        while (am != 0u) {\n"
        "            uint j = ctz(am); am &= (am - 1u);\n"
        "            float s0 = (sl < P) ? (0.5f * Sb[sl * P + j] + 0.5f * Sb[j * P + sl]) : 0.0f;\n"
        "            float wo0 = (sl < P) ? sW[j * rs + sl] : 0.0f;\n"
        "            float b0 = (sl < P && sl != j) ? sB[j * rs + sl] : 0.0f;\n"
        "            float r0 = 0.0f;\n"
        "            uint bm = uint(simd_vote::vote_t(simd_ballot(sl < P && b0 != 0.0f)));\n"
        "            while (bm != 0u) {\n"
        "                uint k = ctz(bm); bm &= (bm - 1u);\n"
        "                float bk = simd_broadcast(b0, ushort(k));\n"
        "                if (sl < P) r0 = fma(bk, sW[k * rs + sl], r0);\n"
        "            }\n"
        "            for (uint cd = 0u; cd < 200u; cd++) {\n"
        "                float g0 = s0 - (r0 - vkk0 * b0);\n"
        "                uint cm = uint(simd_vote::vote_t(simd_ballot(\n"
        "                    sl < P && sl != j && ((act_mask >> sl) & 1u) != 0u &&\n"
        "                    (b0 != 0.0f || fabs(g0) > lam))));\n"
        "                if (cm == 0u) break;\n"
        "                float max_db = 0.0f;\n"
        "                while (cm != 0u) {\n"
        "                    uint k = ctz(cm); cm &= (cm - 1u);\n"
        "                    float rk = simd_broadcast(r0, ushort(k));\n"
        "                    float old_b = simd_broadcast(b0, ushort(k));\n"
        "                    float sk = simd_broadcast(s0, ushort(k));\n"
        "                    float vkk = simd_broadcast(vkk0, ushort(k));\n"
        "                    float st_g = soft_thresh_g(sk - (rk - vkk * old_b), lam);\n"
        "                    float new_b = (st_g == 0.0f) ? 0.0f : (st_g / vkk);\n"
        "                    float delta = new_b - old_b;\n"
        "                    if (delta != 0.0f) {\n"
        "                        if (sl == k) b0 = new_b;\n"
        "                        if (sl < P) r0 = fma(delta, sW[k * rs + sl], r0);\n"
        "                        float ad = fabs(delta);\n"
        "                        if (ad > max_db) max_db = ad;\n"
        "                    }\n"
        "                }\n"
        "                if (max_db < cd_tol) {\n"
        "                    if (max_db == 0.0f) break;\n"
        "                    uint viol = uint(simd_vote::vote_t(simd_ballot(\n"
        "                        sl < P && sl != j && ((act_mask >> sl) & 1u) != 0u &&\n"
        "                        b0 == 0.0f && fabs(s0 - r0) > lam)));\n"
        "                    if (viol == 0u) break;\n"
        "                }\n"
        "            }\n"
        "            if (sl < P) {\n"
        "                sB[j * rs + sl] = b0;\n"
        "                if (sl != j) {\n"
        "                    sW[j * rs + sl] = r0;\n"
        "                    sW[sl * rs + j] = r0;\n"
        "                    float dw = fabs(r0 - wo0);\n"
        "                    if (dw > max_dw) max_dw = dw;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        it_done = it + 1u;\n"
        "        if (simd_max(max_dw) < p.tol) break;\n"
        "    }\n"
        "\n"
        "    if (p.has_cov != 0u) {\n"
        "        for (uint i = 0u; i < P; i++) {\n"
        "            if (sl < P) Cov[i * P + sl] = sW[i * rs + sl];\n"
        "        }\n"
        "    }\n"
        "    // Recover Theta in-place into sB (row j stores col j of Theta), then symmetrize in SRAM!\n"
        "    for (uint j = 0u; j < P; j++) {\n"
        "        if (((act_mask >> j) & 1u) == 0u) {\n"
        "            float inv = 1.0f / simd_broadcast(vkk0, ushort(j));\n"
        "            if (!(inv > 0.0f) || !isfinite(inv)) {\n"
        "                if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "                return;\n"
        "            }\n"
        "            if (sl < P) sB[j * rs + sl] = (sl == j) ? inv : 0.0f;\n"
        "            continue;\n"
        "        }\n"
        "        float bi = (sl < P && sl != j) ? sB[j * rs + sl] : 0.0f;\n"
        "        float wi = (sl < P && sl != j) ? sW[j * rs + sl] : 0.0f;\n"
        "        float wb = simd_sum(wi * bi);\n"
        "        float schur = simd_broadcast(vkk0, ushort(j)) - wb;\n"
        "        float th_jj = (schur > 0.0f) ? (1.0f / schur) : 0.0f;\n"
        "        if (!(schur > 0.0f) || !isfinite(schur) || !(th_jj > 0.0f) || !isfinite(th_jj)) {\n"
        "            if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        float val = (sl == j) ? th_jj : (bi == 0.0f ? 0.0f : (-bi / schur));\n"
        "        if (simd_any(sl < P && !isfinite(val))) {\n"
        "            if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        if (sl < P) sB[j * rs + sl] = val;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = 0u; i < P; i++) {\n"
        "        if (sl < P) {\n"
        "            float a = sB[i * rs + sl], d = sB[sl * rs + i];\n"
        "            float sym = (a == 0.0f && d == 0.0f) ? 0.0f : (0.5f * a + 0.5f * d);\n"
        "            Th[i * P + sl] = sym;\n"
        "            if (sl >= i) { sB[i * rs + sl] = sym; sB[sl * rs + i] = sym; }\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float logdet_w = 0.0f;\n"
        "    if (p.pad0 != 0u) {\n"
        "        if (!chol_logdet_sram_rl(sW, P, rs, sl, logdet_w)) {\n"
        "            if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        "    float logdet_th = 0.0f;\n"
        "    if (!chol_logdet_sram_rl(sB, P, rs, sl, logdet_th)) {\n"
        "        if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    if (p.pad0 != 0u) {\n"
        "        float tr_st = 0.0f, l1_off = 0.0f, lpk = 0.0f;\n"
        "        for (uint idx = sl; idx < PP; idx += 32u) {\n"
        "            uint i = idx / P, j = idx - i * P;\n"
        "            float th = Th[idx];\n"
        "            float s_sym = 0.5f * Sb[idx] + 0.5f * Sb[j * P + i];\n"
        "            tr_st = fma(s_sym, th, tr_st);\n"
        "            float ath = fabs(th);\n"
        "            if (i != j) l1_off += ath;\n"
        "            if (ath > lpk) lpk = ath;\n"
        "        }\n"
        "        tr_st = simd_sum(tr_st);\n"
        "        l1_off = simd_sum(l1_off);\n"
        "        float bpk = simd_max(lpk);\n"
        "        float lss = 0.0f;\n"
        "        if (bpk > 0.0f) {\n"
        "            for (uint idx = sl; idx < PP; idx += 32u) {\n"
        "                float r = Th[idx] / bpk;\n"
        "                lss += r * r;\n"
        "            }\n"
        "            lss = simd_sum(lss);\n"
        "        }\n"
        "        if (sl == 0u) {\n"
        "            float primal = -logdet_th + tr_st + lam * l1_off;\n"
        "            float dual = logdet_w + float(P);\n"
        "            float gap = primal - dual;\n"
        "            if (gap < 0.0f && gap > -1e-4f) gap = 0.0f;\n"
        "            if (!isfinite(primal) || !isfinite(gap)) {\n"
        "                pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "                return;\n"
        "            }\n"
        "            if (p.has_gap != 0u) gap_out[b] = gap;\n"
        "            if (p.has_it != 0u) iters_out[b] = it_done;\n"
        "            atomic_fetch_max_explicit(&st->max_iters, it_done, memory_order_relaxed);\n"
        "            batch_met[tg_id * 5u + 0u] = primal;\n"
        "            batch_met[tg_id * 5u + 1u] = gap;\n"
        "            batch_met[tg_id * 5u + 2u] = bpk;\n"
        "            batch_met[tg_id * 5u + 3u] = lss;\n"
        "            batch_met[tg_id * 5u + 4u] = bpk;\n"
        "        }\n"
        "    } else if (sl == 0u) {\n"
        "        if (p.has_it != 0u) iters_out[b] = it_done;\n"
        "        atomic_fetch_max_explicit(&st->max_iters, it_done, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void pgm_glasso_sram64(\n"
        "    device const float *S [[buffer(0)]],\n"
        "    device const float *lambda_vec [[buffer(1)]],\n"
        "    device float *Bmat_all [[buffer(2)]],\n"
        "    device float *theta_out [[buffer(3)]],\n"
        "    device float *cov_out [[buffer(4)]],\n"
        "    device float *gap_out [[buffer(5)]],\n"
        "    device uint *iters_out [[buffer(6)]],\n"
        "    device PgmStat *st [[buffer(7)]],\n"
        "    device float *batch_met [[buffer(8)]],\n"
        "    constant PgmGlassoP &p [[buffer(9)]],\n"
        "    threadgroup float *sW [[threadgroup(0)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    uint b = p.b0 + tg_id;\n"
        "    if (b >= p.b1) return;\n"
        "    uint P = p.P, PP = P * P;\n"
        "    uint rs = ((P & 31u) == 0u) ? (P + 1u) : P;\n"
        "    if (tg_id == 0u && sl == 0u) {\n"
        "        atomic_store_explicit(&st->counts[0], p.b1 - p.b0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[2], P, memory_order_relaxed);\n"
        "    }\n"
        "    device const float *Sb = S + ulong(b) * PP;\n"
        "    float lam = (p.has_lvec != 0u) ? lambda_vec[b] : p.lambda;\n"
        "\n"
        "    // Load Sb coalesced once into sW for bank-conflict-free symmetry + screening\n"
        "    uint vfl = 0u;\n"
        "    if (!isfinite(lam)) vfl |= PGM_ST_NONFINITE;\n"
        "    else if (lam <= 0.0f) vfl |= PGM_ST_RANGE;\n"
        "    uint i0 = sl, i1 = sl + 32u;\n"
        "    for (uint i = 0u; i < P; i++) {\n"
        "        if (i0 < P) {\n"
        "            float v = Sb[i * P + i0]; sW[i * rs + i0] = v;\n"
        "            if (!isfinite(v)) vfl |= PGM_ST_NONFINITE;\n"
        "            else if (i0 == i && v <= 0.0f) vfl |= PGM_ST_RANGE;\n"
        "        }\n"
        "        if (i1 < P) {\n"
        "            float v = Sb[i * P + i1]; sW[i * rs + i1] = v;\n"
        "            if (!isfinite(v)) vfl |= PGM_ST_NONFINITE;\n"
        "            else if (i1 == i && v <= 0.0f) vfl |= PGM_ST_RANGE;\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint act_lo = 0u, act_hi = 0u;\n"
        "    for (uint i = 0u; i < P; i++) {\n"
        "        bool hit = false;\n"
        "        if (i0 < P && i0 != i) {\n"
        "            float sij = sW[i * rs + i0], sji = sW[i0 * rs + i];\n"
        "            if (isfinite(sij) && isfinite(sji)) {\n"
        "                float asij = fabs(sij), asji = fabs(sji);\n"
        "                float mx = (asij > asji) ? asij : asji;\n"
        "                float sc = (mx > 1.0f) ? mx : 1.0f;\n"
        "                if (fabs(sij - sji) > 1e-3f * sc) vfl |= PGM_ST_RANGE;\n"
        "                if (fabs(0.5f * sij + 0.5f * sji) > lam) hit = true;\n"
        "            }\n"
        "        }\n"
        "        if (i1 < P && i1 != i) {\n"
        "            float sij = sW[i * rs + i1], sji = sW[i1 * rs + i];\n"
        "            if (isfinite(sij) && isfinite(sji)) {\n"
        "                float asij = fabs(sij), asji = fabs(sji);\n"
        "                float mx = (asij > asji) ? asij : asji;\n"
        "                float sc = (mx > 1.0f) ? mx : 1.0f;\n"
        "                if (fabs(sij - sji) > 1e-3f * sc) vfl |= PGM_ST_RANGE;\n"
        "                if (fabs(0.5f * sij + 0.5f * sji) > lam) hit = true;\n"
        "            }\n"
        "        }\n"
        "        if (simd_any(hit)) {\n"
        "            if (i < 32u) act_lo |= (1u << i);\n"
        "            else act_hi |= (1u << (i - 32u));\n"
        "        }\n"
        "    }\n"
        "    uint any_nf = simd_any((vfl & PGM_ST_NONFINITE) != 0u) ? PGM_ST_NONFINITE : 0u;\n"
        "    uint any_rg = simd_any((vfl & PGM_ST_RANGE) != 0u) ? PGM_ST_RANGE : 0u;\n"
        "    if ((any_nf | any_rg) != 0u) {\n"
        "        if (sl == 0u) pgm_set_flag(st, any_nf | any_rg);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    device float *Th = theta_out + ulong(b) * PP;\n"
        "    device float *Cov = cov_out + ulong(b) * PP;\n"
        "    if ((act_lo | act_hi) == 0u) {\n"
        "        uint bad_inv = 0u;\n"
        "        for (uint i = sl; i < P; i += 32u) {\n"
        "            float inv = 1.0f / sW[i * rs + i];\n"
        "            if (!(inv > 0.0f) || !isfinite(inv)) bad_inv = 1u;\n"
        "        }\n"
        "        if (simd_any(bad_inv != 0u)) {\n"
        "            if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        for (uint idx = sl; idx < PP; idx += 32u) {\n"
        "            Th[idx] = 0.0f;\n"
        "            if (p.has_cov != 0u) Cov[idx] = 0.0f;\n"
        "        }\n"
        "        float ld_th = 0.0f, lpk = 0.0f;\n"
        "        for (uint i = sl; i < P; i += 32u) {\n"
        "            float sii = sW[i * rs + i];\n"
        "            float inv = 1.0f / sii;\n"
        "            Th[i * P + i] = inv;\n"
        "            if (p.has_cov != 0u) Cov[i * P + i] = sii;\n"
        "            ld_th += log(inv);\n"
        "            if (inv > lpk) lpk = inv;\n"
        "        }\n"
        "        if (p.pad0 != 0u) {\n"
        "            ld_th = simd_sum(ld_th);\n"
        "            float bpk = simd_max(lpk);\n"
        "            float lss = 0.0f;\n"
        "            if (bpk > 0.0f) {\n"
        "                for (uint i = sl; i < P; i += 32u) {\n"
        "                    float r = Th[i * P + i] / bpk;\n"
        "                    lss += r * r;\n"
        "                }\n"
        "                lss = simd_sum(lss);\n"
        "            }\n"
        "            if (sl == 0u) {\n"
        "                if (p.has_gap != 0u) gap_out[b] = 0.0f;\n"
        "                if (p.has_it != 0u) iters_out[b] = 0u;\n"
        "                atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "                batch_met[tg_id * 5u + 0u] = -ld_th + float(P);\n"
        "                batch_met[tg_id * 5u + 1u] = 0.0f;\n"
        "                batch_met[tg_id * 5u + 2u] = bpk;\n"
        "                batch_met[tg_id * 5u + 3u] = lss;\n"
        "                batch_met[tg_id * 5u + 4u] = bpk;\n"
        "            }\n"
        "        } else if (sl == 0u) {\n"
        "            if (p.has_it != 0u) iters_out[b] = 0u;\n"
        "            atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    device float *Bmat = Bmat_all + ulong(tg_id) * PP;\n"
        "    float vkk0 = (i0 < P) ? sW[i0 * rs + i0] : 1.0f;\n"
        "    float vkk1 = (i1 < P) ? sW[i1 * rs + i1] : 1.0f;\n"
        "    for (uint i = 0u; i < P; i++) {\n"
        "        if (i0 < P) { sW[i * rs + i0] = (i == i0) ? vkk0 : 0.0f; Bmat[i * P + i0] = 0.0f; }\n"
        "        if (i1 < P) { sW[i * rs + i1] = (i == i1) ? vkk1 : 0.0f; Bmat[i * P + i1] = 0.0f; }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float cd_tol = (p.tol * 0.05f < 1e-7f) ? (p.tol * 0.05f) : 1e-7f;\n"
        "    uint it_done = 0u;\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        float max_dw = 0.0f;\n"
        "        for (uint j = 0u; j < P; j++) {\n"
        "            uint bit = (j < 32u) ? ((act_lo >> j) & 1u) : ((act_hi >> (j - 32u)) & 1u);\n"
        "            if (bit == 0u) continue;\n"
        "            float s0 = (i0 < P) ? (0.5f * Sb[i0 * P + j] + 0.5f * Sb[j * P + i0]) : 0.0f;\n"
        "            float s1 = (i1 < P) ? (0.5f * Sb[i1 * P + j] + 0.5f * Sb[j * P + i1]) : 0.0f;\n"
        "            float wo0 = (i0 < P) ? sW[j * rs + i0] : 0.0f;\n"
        "            float wo1 = (i1 < P) ? sW[j * rs + i1] : 0.0f;\n"
        "            float b0 = (i0 < P && i0 != j) ? Bmat[j * P + i0] : 0.0f;\n"
        "            float b1 = (i1 < P && i1 != j) ? Bmat[j * P + i1] : 0.0f;\n"
        "            float r0 = 0.0f, r1 = 0.0f;\n"
        "            uint bm0 = uint(simd_vote::vote_t(simd_ballot(i0 < P && b0 != 0.0f)));\n"
        "            uint bm1 = uint(simd_vote::vote_t(simd_ballot(i1 < P && b1 != 0.0f)));\n"
        "            while (bm0 != 0u) {\n"
        "                uint k = ctz(bm0); bm0 &= (bm0 - 1u);\n"
        "                float bk = simd_broadcast(b0, ushort(k));\n"
        "                if (i0 < P) r0 = fma(bk, sW[k * rs + i0], r0);\n"
        "                if (i1 < P) r1 = fma(bk, sW[k * rs + i1], r1);\n"
        "            }\n"
        "            while (bm1 != 0u) {\n"
        "                uint kl = ctz(bm1); bm1 &= (bm1 - 1u);\n"
        "                uint k = kl + 32u;\n"
        "                float bk = simd_broadcast(b1, ushort(kl));\n"
        "                if (i0 < P) r0 = fma(bk, sW[k * rs + i0], r0);\n"
        "                if (i1 < P) r1 = fma(bk, sW[k * rs + i1], r1);\n"
        "            }\n"
        "            for (uint cd = 0u; cd < 200u; cd++) {\n"
        "                float g0 = s0 - (r0 - vkk0 * b0);\n"
        "                float g1 = s1 - (r1 - vkk1 * b1);\n"
        "                uint cm0 = uint(simd_vote::vote_t(simd_ballot(\n"
        "                    i0 < P && i0 != j && ((act_lo >> sl) & 1u) != 0u &&\n"
        "                    (b0 != 0.0f || fabs(g0) > lam))));\n"
        "                uint cm1 = uint(simd_vote::vote_t(simd_ballot(\n"
        "                    i1 < P && i1 != j && ((act_hi >> sl) & 1u) != 0u &&\n"
        "                    (b1 != 0.0f || fabs(g1) > lam))));\n"
        "                if ((cm0 | cm1) == 0u) break;\n"
        "                float max_db = 0.0f;\n"
        "                while (cm0 != 0u) {\n"
        "                    uint k = ctz(cm0); cm0 &= (cm0 - 1u);\n"
        "                    float rk = simd_broadcast(r0, ushort(k));\n"
        "                    float old_b = simd_broadcast(b0, ushort(k));\n"
        "                    float sk = simd_broadcast(s0, ushort(k));\n"
        "                    float vkk = simd_broadcast(vkk0, ushort(k));\n"
        "                    float st_g = soft_thresh_g(sk - (rk - vkk * old_b), lam);\n"
        "                    float new_b = (st_g == 0.0f) ? 0.0f : (st_g / vkk);\n"
        "                    float delta = new_b - old_b;\n"
        "                    if (delta != 0.0f) {\n"
        "                        if (sl == k) b0 = new_b;\n"
        "                        if (i0 < P) r0 = fma(delta, sW[k * rs + i0], r0);\n"
        "                        if (i1 < P) r1 = fma(delta, sW[k * rs + i1], r1);\n"
        "                        float ad = fabs(delta);\n"
        "                        if (ad > max_db) max_db = ad;\n"
        "                    }\n"
        "                }\n"
        "                while (cm1 != 0u) {\n"
        "                    uint kl = ctz(cm1); cm1 &= (cm1 - 1u);\n"
        "                    uint k = kl + 32u;\n"
        "                    float rk = simd_broadcast(r1, ushort(kl));\n"
        "                    float old_b = simd_broadcast(b1, ushort(kl));\n"
        "                    float sk = simd_broadcast(s1, ushort(kl));\n"
        "                    float vkk = simd_broadcast(vkk1, ushort(kl));\n"
        "                    float st_g = soft_thresh_g(sk - (rk - vkk * old_b), lam);\n"
        "                    float new_b = (st_g == 0.0f) ? 0.0f : (st_g / vkk);\n"
        "                    float delta = new_b - old_b;\n"
        "                    if (delta != 0.0f) {\n"
        "                        if (sl == kl) b1 = new_b;\n"
        "                        if (i0 < P) r0 = fma(delta, sW[k * rs + i0], r0);\n"
        "                        if (i1 < P) r1 = fma(delta, sW[k * rs + i1], r1);\n"
        "                        float ad = fabs(delta);\n"
        "                        if (ad > max_db) max_db = ad;\n"
        "                    }\n"
        "                }\n"
        "                if (max_db < cd_tol) {\n"
        "                    if (max_db == 0.0f) break;\n"
        "                    uint v0 = uint(simd_vote::vote_t(simd_ballot(\n"
        "                        i0 < P && i0 != j && ((act_lo >> sl) & 1u) != 0u &&\n"
        "                        b0 == 0.0f && fabs(s0 - r0) > lam)));\n"
        "                    uint v1 = uint(simd_vote::vote_t(simd_ballot(\n"
        "                        i1 < P && i1 != j && ((act_hi >> sl) & 1u) != 0u &&\n"
        "                        b1 == 0.0f && fabs(s1 - r1) > lam)));\n"
        "                    if ((v0 | v1) == 0u) break;\n"
        "                }\n"
        "            }\n"
        "            if (i0 < P) {\n"
        "                Bmat[j * P + i0] = b0;\n"
        "                if (i0 != j) {\n"
        "                    sW[j * rs + i0] = r0;\n"
        "                    sW[i0 * rs + j] = r0;\n"
        "                    float dw = fabs(r0 - wo0);\n"
        "                    if (dw > max_dw) max_dw = dw;\n"
        "                }\n"
        "            }\n"
        "            if (i1 < P) {\n"
        "                Bmat[j * P + i1] = b1;\n"
        "                if (i1 != j) {\n"
        "                    sW[j * rs + i1] = r1;\n"
        "                    sW[i1 * rs + j] = r1;\n"
        "                    float dw = fabs(r1 - wo1);\n"
        "                    if (dw > max_dw) max_dw = dw;\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        it_done = it + 1u;\n"
        "        if (simd_max(max_dw) < p.tol) break;\n"
        "    }\n"
        "\n"
        "    if (p.has_cov != 0u) {\n"
        "        for (uint i = 0u; i < P; i++) {\n"
        "            if (i0 < P) Cov[i * P + i0] = sW[i * rs + i0];\n"
        "            if (i1 < P) Cov[i * P + i1] = sW[i * rs + i1];\n"
        "        }\n"
        "    }\n"
        "    for (uint j = 0u; j < P; j++) {\n"
        "        uint bit = (j < 32u) ? ((act_lo >> j) & 1u) : ((act_hi >> (j - 32u)) & 1u);\n"
        "        if (bit == 0u) {\n"
        "            float inv = 1.0f / sW[j * rs + j];\n"
        "            if (!(inv > 0.0f) || !isfinite(inv)) {\n"
        "                if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "                return;\n"
        "            }\n"
        "            if (i0 < P) Bmat[j * P + i0] = (i0 == j) ? inv : 0.0f;\n"
        "            if (i1 < P) Bmat[j * P + i1] = (i1 == j) ? inv : 0.0f;\n"
        "            continue;\n"
        "        }\n"
        "        float wb = 0.0f;\n"
        "        float bi0 = (i0 < P && i0 != j) ? Bmat[j * P + i0] : 0.0f;\n"
        "        float bi1 = (i1 < P && i1 != j) ? Bmat[j * P + i1] : 0.0f;\n"
        "        if (i0 < P && i0 != j) wb = fma(sW[j * rs + i0], bi0, wb);\n"
        "        if (i1 < P && i1 != j) wb = fma(sW[j * rs + i1], bi1, wb);\n"
        "        wb = simd_sum(wb);\n"
        "        float schur = sW[j * rs + j] - wb;\n"
        "        float th_jj = (schur > 0.0f) ? (1.0f / schur) : 0.0f;\n"
        "        if (!(schur > 0.0f) || !isfinite(schur) || !(th_jj > 0.0f) || !isfinite(th_jj)) {\n"
        "            if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        float v0 = (i0 == j) ? th_jj : (bi0 == 0.0f ? 0.0f : (-bi0 / schur));\n"
        "        float v1 = (i1 == j) ? th_jj : (bi1 == 0.0f ? 0.0f : (-bi1 / schur));\n"
        "        if (simd_any((i0 < P && !isfinite(v0)) || (i1 < P && !isfinite(v1)))) {\n"
        "            if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        if (i0 < P) Bmat[j * P + i0] = v0;\n"
        "        if (i1 < P) Bmat[j * P + i1] = v1;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    float logdet_w = 0.0f;\n"
        "    if (p.pad0 != 0u) {\n"
        "        if (!chol_logdet_sram_rl(sW, P, rs, sl, logdet_w)) {\n"
        "            if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        "    // Load coalesced Bmat into sW, symmetrize in SRAM, write Th coalesced!\n"
        "    for (uint i = 0u; i < P; i++) {\n"
        "        if (i0 < P) sW[i * rs + i0] = Bmat[i * P + i0];\n"
        "        if (i1 < P) sW[i * rs + i1] = Bmat[i * P + i1];\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = 0u; i < P; i++) {\n"
        "        if (i0 < P) {\n"
        "            float a = sW[i * rs + i0], d = sW[i0 * rs + i];\n"
        "            float sym = (a == 0.0f && d == 0.0f) ? 0.0f : (0.5f * a + 0.5f * d);\n"
        "            Th[i * P + i0] = sym;\n"
        "            if (i0 >= i) { sW[i * rs + i0] = sym; sW[i0 * rs + i] = sym; }\n"
        "        }\n"
        "        if (i1 < P) {\n"
        "            float a = sW[i * rs + i1], d = sW[i1 * rs + i];\n"
        "            float sym = (a == 0.0f && d == 0.0f) ? 0.0f : (0.5f * a + 0.5f * d);\n"
        "            Th[i * P + i1] = sym;\n"
        "            if (i1 >= i) { sW[i * rs + i1] = sym; sW[i1 * rs + i] = sym; }\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float logdet_th = 0.0f;\n"
        "    if (!chol_logdet_sram_rl(sW, P, rs, sl, logdet_th)) {\n"
        "        if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    if (p.pad0 != 0u) {\n"
        "        float tr_st = 0.0f, l1_off = 0.0f, lpk = 0.0f;\n"
        "        for (uint idx = sl; idx < PP; idx += 32u) {\n"
        "            uint i = idx / P, j = idx - i * P;\n"
        "            float th = Th[idx];\n"
        "            float s_sym = 0.5f * Sb[idx] + 0.5f * Sb[j * P + i];\n"
        "            tr_st = fma(s_sym, th, tr_st);\n"
        "            float ath = fabs(th);\n"
        "            if (i != j) l1_off += ath;\n"
        "            if (ath > lpk) lpk = ath;\n"
        "        }\n"
        "        tr_st = simd_sum(tr_st);\n"
        "        l1_off = simd_sum(l1_off);\n"
        "        float bpk = simd_max(lpk);\n"
        "        float lss = 0.0f;\n"
        "        if (bpk > 0.0f) {\n"
        "            for (uint idx = sl; idx < PP; idx += 32u) {\n"
        "                float r = Th[idx] / bpk;\n"
        "                lss += r * r;\n"
        "            }\n"
        "            lss = simd_sum(lss);\n"
        "        }\n"
        "        if (sl == 0u) {\n"
        "            float primal = -logdet_th + tr_st + lam * l1_off;\n"
        "            float dual = logdet_w + float(P);\n"
        "            float gap = primal - dual;\n"
        "            if (gap < 0.0f && gap > -1e-4f) gap = 0.0f;\n"
        "            if (!isfinite(primal) || !isfinite(gap)) {\n"
        "                pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "                return;\n"
        "            }\n"
        "            if (p.has_gap != 0u) gap_out[b] = gap;\n"
        "            if (p.has_it != 0u) iters_out[b] = it_done;\n"
        "            atomic_fetch_max_explicit(&st->max_iters, it_done, memory_order_relaxed);\n"
        "            batch_met[tg_id * 5u + 0u] = primal;\n"
        "            batch_met[tg_id * 5u + 1u] = gap;\n"
        "            batch_met[tg_id * 5u + 2u] = bpk;\n"
        "            batch_met[tg_id * 5u + 3u] = lss;\n"
        "            batch_met[tg_id * 5u + 4u] = bpk;\n"
        "        }\n"
        "    } else if (sl == 0u) {\n"
        "        if (p.has_it != 0u) iters_out[b] = it_done;\n"
        "        atomic_fetch_max_explicit(&st->max_iters, it_done, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void pgm_glasso_l2(\n"
        "    device const float *S [[buffer(0)]],\n"
        "    device const float *lambda_vec [[buffer(1)]],\n"
        "    device float *W_all [[buffer(2)]],\n"
        "    device float *Bmat_all [[buffer(3)]],\n"
        "    device float *L_all [[buffer(4)]],\n"
        "    device float *theta_out [[buffer(5)]],\n"
        "    device float *cov_out [[buffer(6)]],\n"
        "    device float *gap_out [[buffer(7)]],\n"
        "    device uint *iters_out [[buffer(8)]],\n"
        "    device PgmStat *st [[buffer(9)]],\n"
        "    device float *batch_met [[buffer(10)]],\n"
        "    constant PgmGlassoP &p [[buffer(11)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    uint b = p.b0 + tg_id;\n"
        "    if (b >= p.b1) return;\n"
        "    uint P = p.P, PP = P * P;\n"
        "    if (tg_id == 0u && sl == 0u) {\n"
        "        atomic_store_explicit(&st->counts[0], p.b1 - p.b0, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->counts[2], P, memory_order_relaxed);\n"
        "    }\n"
        "    device const float *Sb = S + ulong(b) * PP;\n"
        "    float lam = (p.has_lvec != 0u) ? lambda_vec[b] : p.lambda;\n"
        "\n"
        "    uint vfl = 0u;\n"
        "    if (!isfinite(lam)) vfl |= PGM_ST_NONFINITE;\n"
        "    else if (lam <= 0.0f) vfl |= PGM_ST_RANGE;\n"
        "    for (uint idx = sl; idx < PP; idx += 32u) {\n"
        "        uint i = idx / P, j = idx - i * P;\n"
        "        float sij = Sb[idx];\n"
        "        if (!isfinite(sij)) vfl |= PGM_ST_NONFINITE;\n"
        "        else if (i == j) { if (sij <= 0.0f) vfl |= PGM_ST_RANGE; }\n"
        "        else if (i < j) {\n"
        "            float sji = Sb[j * P + i];\n"
        "            if (!isfinite(sji)) vfl |= PGM_ST_NONFINITE;\n"
        "            else {\n"
        "                float asij = fabs(sij), asji = fabs(sji);\n"
        "                float mx = (asij > asji) ? asij : asji;\n"
        "                float sc = (mx > 1.0f) ? mx : 1.0f;\n"
        "                if (fabs(sij - sji) > 1e-3f * sc) vfl |= PGM_ST_RANGE;\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    uint any_nf = simd_any((vfl & PGM_ST_NONFINITE) != 0u) ? PGM_ST_NONFINITE : 0u;\n"
        "    uint any_rg = simd_any((vfl & PGM_ST_RANGE) != 0u) ? PGM_ST_RANGE : 0u;\n"
        "    if ((any_nf | any_rg) != 0u) {\n"
        "        if (sl == 0u) pgm_set_flag(st, any_nf | any_rg);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    uint act[4] = {0u, 0u, 0u, 0u};\n"
        "    for (uint j = 0u; j < P; j++) {\n"
        "        float lmx = 0.0f;\n"
        "        for (uint k = sl; k < P; k += 32u) {\n"
        "            if (k == j) continue;\n"
        "            float av = fabs(0.5f * Sb[j * P + k] + 0.5f * Sb[k * P + j]);\n"
        "            if (av > lmx) lmx = av;\n"
        "        }\n"
        "        if (simd_max(lmx) > lam) act[j >> 5] |= (1u << (j & 31u));\n"
        "    }\n"
        "    device float *Th = theta_out + ulong(b) * PP;\n"
        "    device float *Cov = cov_out + ulong(b) * PP;\n"
        "    if ((act[0] | act[1] | act[2] | act[3]) == 0u) {\n"
        "        uint bad_inv = 0u;\n"
        "        for (uint i = sl; i < P; i += 32u) {\n"
        "            float inv = 1.0f / Sb[i * P + i];\n"
        "            if (!(inv > 0.0f) || !isfinite(inv)) bad_inv = 1u;\n"
        "        }\n"
        "        if (simd_any(bad_inv != 0u)) {\n"
        "            if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        for (uint idx = sl; idx < PP; idx += 32u) {\n"
        "            Th[idx] = 0.0f;\n"
        "            if (p.has_cov != 0u) Cov[idx] = 0.0f;\n"
        "        }\n"
        "        float ld_th = 0.0f, lpk = 0.0f;\n"
        "        for (uint i = sl; i < P; i += 32u) {\n"
        "            float sii = Sb[i * P + i];\n"
        "            float inv = 1.0f / sii;\n"
        "            Th[i * P + i] = inv;\n"
        "            if (p.has_cov != 0u) Cov[i * P + i] = sii;\n"
        "            ld_th += log(inv);\n"
        "            if (inv > lpk) lpk = inv;\n"
        "        }\n"
        "        ld_th = simd_sum(ld_th);\n"
        "        float bpk = simd_max(lpk);\n"
        "        float lss = 0.0f;\n"
        "        if (bpk > 0.0f) {\n"
        "            for (uint i = sl; i < P; i += 32u) { float r = Th[i * P + i] / bpk; lss += r * r; }\n"
        "            lss = simd_sum(lss);\n"
        "        }\n"
        "        if (sl == 0u) {\n"
        "            if (p.has_gap != 0u) gap_out[b] = 0.0f;\n"
        "            if (p.has_it != 0u) iters_out[b] = 0u;\n"
        "            atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "            batch_met[tg_id * 5u + 0u] = -ld_th + float(P);\n"
        "            batch_met[tg_id * 5u + 1u] = 0.0f;\n"
        "            batch_met[tg_id * 5u + 2u] = bpk;\n"
        "            batch_met[tg_id * 5u + 3u] = lss;\n"
        "            batch_met[tg_id * 5u + 4u] = bpk;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    device float *W = W_all + ulong(tg_id) * PP;\n"
        "    device float *Bmat = Bmat_all + ulong(tg_id) * PP;\n"
        "    device float *L_dev = L_all + ulong(tg_id) * PP;\n"
        "    for (uint idx = sl; idx < PP; idx += 32u) {\n"
        "        uint i = idx / P, j = idx - i * P;\n"
        "        W[idx] = (i == j) ? Sb[idx] : 0.0f;\n"
        "        Bmat[idx] = 0.0f;\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    float cd_tol = (p.tol * 0.05f < 1e-7f) ? (p.tol * 0.05f) : 1e-7f;\n"
        "    uint it_done = 0u;\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        float max_dw = 0.0f;\n"
        "        for (uint j = 0u; j < P; j++) {\n"
        "            if (((act[j >> 5] >> (j & 31u)) & 1u) == 0u) continue;\n"
        "            float rv[4] = {0, 0, 0, 0}, bv[4] = {0, 0, 0, 0}, sv[4] = {0, 0, 0, 0}, wo[4] = {0, 0, 0, 0};\n"
        "            for (uint q = 0u; q < 4u; q++) {\n"
        "                uint idx = sl + q * 32u;\n"
        "                if (idx < P) {\n"
        "                    sv[q] = 0.5f * Sb[idx * P + j] + 0.5f * Sb[j * P + idx];\n"
        "                    wo[q] = W[j * P + idx];\n"
        "                    bv[q] = (idx != j) ? Bmat[j * P + idx] : 0.0f;\n"
        "                }\n"
        "            }\n"
        "            for (uint k = 0u; k < P; k++) {\n"
        "                if (k == j) continue;\n"
        "                float bk = simd_broadcast(bv[k >> 5], ushort(k & 31u));\n"
        "                if (bk != 0.0f) {\n"
        "                    for (uint q = 0u; q < 4u; q++) {\n"
        "                        uint idx = sl + q * 32u;\n"
        "                        if (idx < P) rv[q] = fma(bk, W[k * P + idx], rv[q]);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            for (uint cd = 0u; cd < 200u; cd++) {\n"
        "                float max_db = 0.0f;\n"
        "                for (uint k = 0u; k < P; k++) {\n"
        "                    if (k == j || ((act[k >> 5] >> (k & 31u)) & 1u) == 0u) continue;\n"
        "                    uint kq = k >> 5, kl = k & 31u;\n"
        "                    float rk = simd_broadcast(rv[kq], ushort(kl));\n"
        "                    float old_b = simd_broadcast(bv[kq], ushort(kl));\n"
        "                    float sk = simd_broadcast(sv[kq], ushort(kl));\n"
        "                    float vkk = W[k * P + k];\n"
        "                    float new_b = soft_thresh_g(sk - (rk - vkk * old_b), lam) / vkk;\n"
        "                    float delta = new_b - old_b;\n"
        "                    if (delta != 0.0f) {\n"
        "                        if (sl == kl) bv[kq] = new_b;\n"
        "                        for (uint q = 0u; q < 4u; q++) {\n"
        "                            uint idx = sl + q * 32u;\n"
        "                            if (idx < P) rv[q] = fma(delta, W[k * P + idx], rv[q]);\n"
        "                        }\n"
        "                        float ad = fabs(delta);\n"
        "                        if (ad > max_db) max_db = ad;\n"
        "                    }\n"
        "                }\n"
        "                if (max_db < cd_tol) break;\n"
        "            }\n"
        "            for (uint q = 0u; q < 4u; q++) {\n"
        "                uint idx = sl + q * 32u;\n"
        "                if (idx < P) {\n"
        "                    Bmat[j * P + idx] = bv[q];\n"
        "                    if (idx != j) {\n"
        "                        W[j * P + idx] = rv[q];\n"
        "                        W[idx * P + j] = rv[q];\n"
        "                        float dw = fabs(rv[q] - wo[q]);\n"
        "                        if (dw > max_dw) max_dw = dw;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            simdgroup_barrier(mem_flags::mem_device);\n"
        "        }\n"
        "        it_done = it + 1u;\n"
        "        if (simd_max(max_dw) < p.tol) break;\n"
        "    }\n"
        "\n"
        "    if (p.has_cov != 0u) {\n"
        "        for (uint idx = sl; idx < PP; idx += 32u) Cov[idx] = W[idx];\n"
        "    }\n"
        "    float logdet_w = 0.0f;\n"
        "    if (!chol_logdet_dev(W, L_dev, P, sl, logdet_w)) {\n"
        "        if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    for (uint j = 0u; j < P; j++) {\n"
        "        if (((act[j >> 5] >> (j & 31u)) & 1u) == 0u) {\n"
        "            float inv = 1.0f / W[j * P + j];\n"
        "            if (!(inv > 0.0f) || !isfinite(inv)) {\n"
        "                if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "                return;\n"
        "            }\n"
        "            for (uint i = sl; i < P; i += 32u) {\n"
        "                Th[i * P + j] = (i == j) ? inv : 0.0f;\n"
        "            }\n"
        "            continue;\n"
        "        }\n"
        "        float wb = 0.0f;\n"
        "        for (uint k = sl; k < P; k += 32u) {\n"
        "            if (k != j) wb = fma(W[j * P + k], Bmat[j * P + k], wb);\n"
        "        }\n"
        "        wb = simd_sum(wb);\n"
        "        float schur = W[j * P + j] - wb;\n"
        "        float th_jj = (schur > 0.0f) ? (1.0f / schur) : 0.0f;\n"
        "        if (!(schur > 0.0f) || !isfinite(schur) || !(th_jj > 0.0f) || !isfinite(th_jj)) {\n"
        "            if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "        uint bad_th = 0u;\n"
        "        for (uint i = sl; i < P; i += 32u) {\n"
        "            if (i == j) Th[i * P + j] = th_jj;\n"
        "            else {\n"
        "                float bi = Bmat[j * P + i];\n"
        "                float val = (bi == 0.0f) ? 0.0f : (-bi / schur);\n"
        "                if (!isfinite(val)) bad_th = 1u;\n"
        "                Th[i * P + j] = val;\n"
        "            }\n"
        "        }\n"
        "        if (simd_any(bad_th != 0u)) {\n"
        "            if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "            return;\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    for (uint idx = sl; idx < PP; idx += 32u) {\n"
        "        uint i = idx / P, j = idx - i * P;\n"
        "        if (i < j) {\n"
        "            float a = Th[idx], d = Th[j * P + i];\n"
        "            float sym = (a == 0.0f && d == 0.0f) ? 0.0f : (0.5f * a + 0.5f * d);\n"
        "            Th[idx] = sym; Th[j * P + i] = sym;\n"
        "        }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_device);\n"
        "    float logdet_th = 0.0f;\n"
        "    if (!chol_logdet_dev(Th, L_dev, P, sl, logdet_th)) {\n"
        "        if (sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "        return;\n"
        "    }\n"
        "    float tr_st = 0.0f, l1_off = 0.0f, lpk = 0.0f;\n"
        "    for (uint idx = sl; idx < PP; idx += 32u) {\n"
        "        uint i = idx / P, j = idx - i * P;\n"
        "        float th = Th[idx];\n"
        "        tr_st = fma(0.5f * Sb[idx] + 0.5f * Sb[j * P + i], th, tr_st);\n"
        "        float ath = fabs(th);\n"
        "        if (i != j) l1_off += ath;\n"
        "        if (ath > lpk) lpk = ath;\n"
        "    }\n"
        "    tr_st = simd_sum(tr_st);\n"
        "    l1_off = simd_sum(l1_off);\n"
        "    float bpk = simd_max(lpk);\n"
        "    float lss = 0.0f;\n"
        "    if (bpk > 0.0f) {\n"
        "        for (uint idx = sl; idx < PP; idx += 32u) { float r = Th[idx] / bpk; lss += r * r; }\n"
        "        lss = simd_sum(lss);\n"
        "    }\n"
        "    if (sl == 0u) {\n"
        "        float primal = -logdet_th + tr_st + lam * l1_off;\n"
        "        float dual = logdet_w + float(P);\n"
        "        float gap = primal - dual;\n"
        "        if (gap < 0.0f && gap > -1e-4f) gap = 0.0f;\n"
        "        if (!isfinite(primal) || !isfinite(gap)) { pgm_set_flag(st, PGM_ST_NONFINITE); return; }\n"
        "        if (p.has_gap != 0u) gap_out[b] = gap;\n"
        "        if (p.has_it != 0u) iters_out[b] = it_done;\n"
        "        atomic_fetch_max_explicit(&st->max_iters, it_done, memory_order_relaxed);\n"
        "        batch_met[tg_id * 5u + 0u] = primal;\n"
        "        batch_met[tg_id * 5u + 1u] = gap;\n"
        "        batch_met[tg_id * 5u + 2u] = bpk;\n"
        "        batch_met[tg_id * 5u + 3u] = lss;\n"
        "        batch_met[tg_id * 5u + 4u] = bpk;\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 5: Batched LDA / Dirichlet-Multinomial Variational CAVI\n"
        "// -------------------------------------------------------------------\n"
        "kernel void pgm_cavi_val_csr(\n"
        "    device const uint *doc_ptr [[buffer(0)]],\n"
        "    device const uint *word_ids [[buffer(1)]],\n"
        "    device const float *word_counts [[buffer(2)]],\n"
        "    device const float *alpha [[buffer(3)]],\n"
        "    device PgmStat *st [[buffer(4)]],\n"
        "    constant PgmCaviP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid == 0u) {\n"
        "        uint fl = 0u;\n"
        "        float asum = 0.0f, slga = 0.0f;\n"
        "        for (uint k = 0u; k < p.K; k++) {\n"
        "            float ak = alpha[k];\n"
        "            if (!isfinite(ak)) fl |= PGM_ST_NONFINITE;\n"
        "            else if (ak <= 0.0f) fl |= PGM_ST_RANGE;\n"
        "            else { asum += ak; slga += pgm_lgamma_f32(ak); }\n"
        "        }\n"
        "        if (doc_ptr[0] != 0u || doc_ptr[p.B] != p.nnz) fl |= PGM_ST_RANGE;\n"
        "        for (uint d = 0u; d < p.B; d++) {\n"
        "            if (doc_ptr[d] > doc_ptr[d + 1u]) { fl |= PGM_ST_RANGE; break; }\n"
        "        }\n"
        "        if (fl != 0u) pgm_set_flag(st, fl);\n"
        "        else {\n"
        "            st->pad0 = pgm_lgamma_f32(asum) - slga;\n"
        "            atomic_store_explicit(&st->counts[0], p.b1 - p.b0, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->counts[2], p.nnz, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->counts[3], p.K, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "    uint n0 = (doc_ptr[p.b0] <= p.nnz) ? doc_ptr[p.b0] : 0u;\n"
        "    uint n1 = (doc_ptr[p.b1] <= p.nnz) ? doc_ptr[p.b1] : p.nnz;\n"
        "    if (n0 > n1) { n0 = 0u; n1 = p.nnz; }\n"
        "    uint idx = n0 + gid;\n"
        "    if (idx < n1) {\n"
        "        float wc = word_counts[idx];\n"
        "        uint fl = 0u;\n"
        "        if (!isfinite(wc)) fl |= PGM_ST_NONFINITE;\n"
        "        else if (wc < 0.0f) fl |= PGM_ST_RANGE;\n"
        "        if (word_ids[idx] >= p.V) fl |= PGM_ST_RANGE;\n"
        "        if (fl != 0u) pgm_set_flag(st, fl);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void pgm_cavi_log_beta(\n"
        "    device const float *beta [[buffer(0)]],\n"
        "    device float *log_beta_T [[buffer(1)]],\n"
        "    device PgmStat *st [[buffer(2)]],\n"
        "    constant PgmCaviP &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    uint total = p.K * p.V;\n"
        "    if (gid >= total) return;\n"
        "    uint k = gid / p.V;\n"
        "    uint v = gid - k * p.V;\n"
        "    float bk = beta[gid];\n"
        "    if (!isfinite(bk)) { pgm_set_flag(st, PGM_ST_NONFINITE); return; }\n"
        "    if (bk <= 0.0f) { pgm_set_flag(st, PGM_ST_RANGE); return; }\n"
        "    log_beta_T[ulong(v) * p.K + k] = log(bk);\n"
        "}\n"
        "\n"
        "kernel void pgm_cavi_batch_k32(\n"
        "    device const uint *doc_ptr [[buffer(0)]],\n"
        "    device const uint *word_ids [[buffer(1)]],\n"
        "    device const float *word_counts [[buffer(2)]],\n"
        "    device const float *alpha [[buffer(3)]],\n"
        "    device const float *log_beta_T [[buffer(4)]],\n"
        "    device float *gamma_out [[buffer(5)]],\n"
        "    device float *phi_out [[buffer(6)]],\n"
        "    device float *elbo_out [[buffer(7)]],\n"
        "    device atomic_uint *sstats_out [[buffer(8)]],\n"
        "    device uint *iters_out [[buffer(9)]],\n"
        "    device PgmStat *st [[buffer(10)]],\n"
        "    device float *batch_met [[buffer(11)]],\n"
        "    constant PgmCaviP &p [[buffer(12)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint local_b = tg_id * 4u + sg_id;\n"
        "    uint d = p.b0 + local_b;\n"
        "    if (d >= p.b1) return;\n"
        "    uint K = p.K, V = p.V;\n"
        "    uint p0 = doc_ptr[d], p1 = doc_ptr[d + 1u];\n"
        "    uint len = p1 - p0;\n"
        "    threadgroup uint swid[4][128];\n"
        "    threadgroup float swc[4][128];\n"
        "    bool cached = (len <= 128u);\n"
        "    float nd = 0.0f;\n"
        "    for (uint i = sl; i < len; i += 32u) {\n"
        "        float wc = word_counts[p0 + i];\n"
        "        nd += wc;\n"
        "        if (cached) { swid[sg_id][i] = word_ids[p0 + i]; swc[sg_id][i] = wc; }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    nd = simd_sum(nd);\n"
        "\n"
        "    device float *gdst = gamma_out + ulong(d) * K;\n"
        "    if (len == 0u || nd == 0.0f) {\n"
        "        float ak = (sl < K) ? alpha[sl] : 0.0f;\n"
        "        if (sl < K) gdst[sl] = ak;\n"
        "        if (p.has_phi != 0u) {\n"
        "            float invk = 1.0f / float(K);\n"
        "            for (uint n = p0; n < p1; n++) if (sl < K) phi_out[ulong(n) * K + sl] = invk;\n"
        "        }\n"
        "        float bpk = simd_max(ak);\n"
        "        float r = (sl < K && bpk > 0.0f) ? (ak / bpk) : 0.0f;\n"
        "        float lss = simd_sum(r * r);\n"
        "        if (sl == 0u) {\n"
        "            if (p.has_elbo != 0u) elbo_out[d] = 0.0f;\n"
        "            if (p.has_it != 0u) iters_out[d] = 0u;\n"
        "            atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "            if (p.pad0 != 0.0f) {\n"
        "                batch_met[local_b * 5u + 0u] = 0.0f;\n"
        "                batch_met[local_b * 5u + 1u] = 0.0f;\n"
        "                batch_met[local_b * 5u + 2u] = bpk;\n"
        "                batch_met[local_b * 5u + 3u] = lss;\n"
        "                batch_met[local_b * 5u + 4u] = bpk;\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float ak = (sl < K) ? alpha[sl] : 0.0f;\n"
        "    float gam = (sl < K) ? (ak + nd / float(K)) : 0.0f;\n"
        "    float psi_g = -FLT_MAX, g_acc = 0.0f;\n"
        "    uint it_done = 0u, conv = 0u;\n"
        "    float sum_c_lse = 0.0f;\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        psi_g = (sl < K) ? pgm_digamma_f32(gam) : -FLT_MAX;\n"
        "        g_acc = 0.0f;\n"
        "        sum_c_lse = 0.0f;\n"
        "        for (uint i = 0u; i < len; i++) {\n"
        "            uint v = cached ? swid[sg_id][i] : word_ids[p0 + i];\n"
        "            float cnt = cached ? swc[sg_id][i] : word_counts[p0 + i];\n"
        "            float u = (sl < K) ? (psi_g + log_beta_T[ulong(v) * K + sl]) : -FLT_MAX;\n"
        "            float mx = simd_max(u);\n"
        "            float df = u - mx;\n"
        "            float e = (sl < K && df > -88.0f) ? exp(df) : 0.0f;\n"
        "            float tot_e = simd_sum(e);\n"
        "            if (sl == 0u) sum_c_lse += cnt * (mx + log(tot_e));\n"
        "            g_acc = fma(cnt / tot_e, e, g_acc);\n"
        "        }\n"
        "        float ng = ak + g_acc;\n"
        "        float dg = (sl < K) ? fabs(ng - gam) : 0.0f;\n"
        "        if (sl < K) gam = ng;\n"
        "        it_done = it + 1u;\n"
        "        if (simd_max(dg) < p.tol) { conv = 1u; break; }\n"
        "    }\n"
        "\n"
        "    if (sl < K) gdst[sl] = gam;\n"
        "    float g_sum = simd_sum(sl < K ? gam : 0.0f);\n"
        "    float sum_lg_g = simd_sum(sl < K ? pgm_lgamma_f32(gam) : 0.0f);\n"
        "    float dot_gp = simd_sum(sl < K ? (g_acc * psi_g) : 0.0f);\n"
        "    float elbo = st->pad0 - pgm_lgamma_f32(g_sum) + sum_lg_g + sum_c_lse - dot_gp;\n"
        "    if (p.has_phi != 0u || p.has_ss != 0u) {\n"
        "        for (uint i = 0u; i < len; i++) {\n"
        "            uint v = cached ? swid[sg_id][i] : word_ids[p0 + i];\n"
        "            float cnt = cached ? swc[sg_id][i] : word_counts[p0 + i];\n"
        "            float u = (sl < K) ? (psi_g + log_beta_T[ulong(v) * K + sl]) : -FLT_MAX;\n"
        "            float mx = simd_max(u);\n"
        "            float df = u - mx;\n"
        "            float e = (sl < K && df > -88.0f) ? exp(df) : 0.0f;\n"
        "            float tot_e = simd_sum(e);\n"
        "            if (sl < K) {\n"
        "                float ph = e / tot_e;\n"
        "                if (p.has_phi != 0u) phi_out[ulong(p0 + i) * K + sl] = ph;\n"
        "                if (p.has_ss != 0u) pgm_atomic_add_f32(&sstats_out[ulong(sl) * V + v], cnt * ph);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float bpk = 0.0f, lss = 0.0f;\n"
        "    if (p.pad0 != 0.0f) {\n"
        "        bpk = simd_max(sl < K ? gam : 0.0f);\n"
        "        float q = (sl < K && bpk > 0.0f) ? (gam / bpk) : 0.0f;\n"
        "        lss = simd_sum(q * q);\n"
        "    }\n"
        "    if (sl == 0u) {\n"
        "        if (!isfinite(elbo)) { pgm_set_flag(st, PGM_ST_NONFINITE); return; }\n"
        "        if (p.has_elbo != 0u) elbo_out[d] = elbo;\n"
        "        if (p.has_it != 0u) iters_out[d] = it_done;\n"
        "        atomic_fetch_max_explicit(&st->max_iters, it_done, memory_order_relaxed);\n"
        "        if (conv != 0u) atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "        if (p.pad0 != 0.0f) {\n"
        "            batch_met[local_b * 5u + 0u] = elbo;\n"
        "            batch_met[local_b * 5u + 1u] = float(it_done);\n"
        "            batch_met[local_b * 5u + 2u] = bpk;\n"
        "            batch_met[local_b * 5u + 3u] = lss;\n"
        "            batch_met[local_b * 5u + 4u] = bpk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void pgm_cavi_batch_k64(\n"
        "    device const uint *doc_ptr [[buffer(0)]],\n"
        "    device const uint *word_ids [[buffer(1)]],\n"
        "    device const float *word_counts [[buffer(2)]],\n"
        "    device const float *alpha [[buffer(3)]],\n"
        "    device const float *log_beta_T [[buffer(4)]],\n"
        "    device float *gamma_out [[buffer(5)]],\n"
        "    device float *phi_out [[buffer(6)]],\n"
        "    device float *elbo_out [[buffer(7)]],\n"
        "    device atomic_uint *sstats_out [[buffer(8)]],\n"
        "    device uint *iters_out [[buffer(9)]],\n"
        "    device PgmStat *st [[buffer(10)]],\n"
        "    device float *batch_met [[buffer(11)]],\n"
        "    constant PgmCaviP &p [[buffer(12)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint local_b = tg_id * 4u + sg_id;\n"
        "    uint d = p.b0 + local_b;\n"
        "    if (d >= p.b1) return;\n"
        "    uint K = p.K, V = p.V;\n"
        "    uint p0 = doc_ptr[d], p1 = doc_ptr[d + 1u];\n"
        "    uint len = p1 - p0;\n"
        "    threadgroup uint swid[4][128];\n"
        "    threadgroup float swc[4][128];\n"
        "    bool cached = (len <= 128u);\n"
        "    float nd = 0.0f;\n"
        "    for (uint i = sl; i < len; i += 32u) {\n"
        "        float wc = word_counts[p0 + i];\n"
        "        nd += wc;\n"
        "        if (cached) { swid[sg_id][i] = word_ids[p0 + i]; swc[sg_id][i] = wc; }\n"
        "    }\n"
        "    simdgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    nd = simd_sum(nd);\n"
        "    uint k0 = sl, k1 = sl + 32u;\n"
        "    device float *gdst = gamma_out + ulong(d) * K;\n"
        "    if (len == 0u || nd == 0.0f) {\n"
        "        float a0 = alpha[k0], a1 = (k1 < K) ? alpha[k1] : 0.0f;\n"
        "        gdst[k0] = a0; if (k1 < K) gdst[k1] = a1;\n"
        "        if (p.has_phi != 0u) {\n"
        "            float invk = 1.0f / float(K);\n"
        "            for (uint n = p0; n < p1; n++) {\n"
        "                phi_out[ulong(n) * K + k0] = invk;\n"
        "                if (k1 < K) phi_out[ulong(n) * K + k1] = invk;\n"
        "            }\n"
        "        }\n"
        "        if (sl == 0u) {\n"
        "            if (p.has_elbo != 0u) elbo_out[d] = 0.0f;\n"
        "            if (p.has_it != 0u) iters_out[d] = 0u;\n"
        "            atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "        }\n"
        "        if (p.pad0 != 0.0f) {\n"
        "            float bpk = simd_max(a0 > a1 ? a0 : a1);\n"
        "            float q0 = bpk > 0.0f ? a0 / bpk : 0.0f;\n"
        "            float q1 = (k1 < K && bpk > 0.0f) ? a1 / bpk : 0.0f;\n"
        "            float lss = simd_sum(q0 * q0 + q1 * q1);\n"
        "            if (sl == 0u) {\n"
        "                batch_met[local_b * 5u + 0u] = 0.0f;\n"
        "                batch_met[local_b * 5u + 1u] = 0.0f;\n"
        "                batch_met[local_b * 5u + 2u] = bpk;\n"
        "                batch_met[local_b * 5u + 3u] = lss;\n"
        "                batch_met[local_b * 5u + 4u] = bpk;\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    float ak0 = alpha[k0], ak1 = (k1 < K) ? alpha[k1] : 0.0f;\n"
        "    float ia = nd / float(K);\n"
        "    float g0 = ak0 + ia, g1 = (k1 < K) ? (ak1 + ia) : 0.0f;\n"
        "    float ps0 = -FLT_MAX, ps1 = -FLT_MAX, ga0 = 0.0f, ga1 = 0.0f;\n"
        "    uint it_done = 0u, conv = 0u;\n"
        "    float sum_c_lse = 0.0f;\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        ps0 = pgm_digamma_f32(g0);\n"
        "        ps1 = (k1 < K) ? pgm_digamma_f32(g1) : -FLT_MAX;\n"
        "        ga0 = 0.0f; ga1 = 0.0f; sum_c_lse = 0.0f;\n"
        "        for (uint i = 0u; i < len; i++) {\n"
        "            uint v = cached ? swid[sg_id][i] : word_ids[p0 + i];\n"
        "            float cnt = cached ? swc[sg_id][i] : word_counts[p0 + i];\n"
        "            device const float *lb = log_beta_T + ulong(v) * K;\n"
        "            float u0 = ps0 + lb[k0];\n"
        "            float u1 = (k1 < K) ? (ps1 + lb[k1]) : -FLT_MAX;\n"
        "            float mx = simd_max(u0 > u1 ? u0 : u1);\n"
        "            float e0 = (u0 - mx > -88.0f) ? exp(u0 - mx) : 0.0f;\n"
        "            float e1 = (k1 < K && (u1 - mx) > -88.0f) ? exp(u1 - mx) : 0.0f;\n"
        "            float tot_e = simd_sum(e0 + e1);\n"
        "            if (sl == 0u) sum_c_lse += cnt * (mx + log(tot_e));\n"
        "            float sc = cnt / tot_e;\n"
        "            ga0 = fma(sc, e0, ga0);\n"
        "            ga1 = fma(sc, e1, ga1);\n"
        "        }\n"
        "        float ng0 = ak0 + ga0, ng1 = ak1 + ga1;\n"
        "        float dg = fabs(ng0 - g0);\n"
        "        if (k1 < K) { float d1 = fabs(ng1 - g1); if (d1 > dg) dg = d1; g1 = ng1; }\n"
        "        g0 = ng0;\n"
        "        it_done = it + 1u;\n"
        "        if (simd_max(dg) < p.tol) { conv = 1u; break; }\n"
        "    }\n"
        "    gdst[k0] = g0; if (k1 < K) gdst[k1] = g1;\n"
        "    float g_sum = simd_sum(g0 + (k1 < K ? g1 : 0.0f));\n"
        "    float sum_lg_g = simd_sum(pgm_lgamma_f32(g0) + (k1 < K ? pgm_lgamma_f32(g1) : 0.0f));\n"
        "    float dot_gp = simd_sum(ga0 * ps0 + (k1 < K ? (ga1 * ps1) : 0.0f));\n"
        "    float elbo = st->pad0 - pgm_lgamma_f32(g_sum) + sum_lg_g + sum_c_lse - dot_gp;\n"
        "    if (p.has_phi != 0u || p.has_ss != 0u) {\n"
        "        for (uint i = 0u; i < len; i++) {\n"
        "            uint v = cached ? swid[sg_id][i] : word_ids[p0 + i];\n"
        "            float cnt = cached ? swc[sg_id][i] : word_counts[p0 + i];\n"
        "            device const float *lb = log_beta_T + ulong(v) * K;\n"
        "            float u0 = ps0 + lb[k0], u1 = (k1 < K) ? (ps1 + lb[k1]) : -FLT_MAX;\n"
        "            float mx = simd_max(u0 > u1 ? u0 : u1);\n"
        "            float e0 = (u0 - mx > -88.0f) ? exp(u0 - mx) : 0.0f;\n"
        "            float e1 = (k1 < K && (u1 - mx) > -88.0f) ? exp(u1 - mx) : 0.0f;\n"
        "            float tot_e = simd_sum(e0 + e1);\n"
        "            float ph0 = e0 / tot_e;\n"
        "            if (p.has_phi != 0u) phi_out[ulong(p0 + i) * K + k0] = ph0;\n"
        "            if (p.has_ss != 0u) pgm_atomic_add_f32(&sstats_out[ulong(k0) * V + v], cnt * ph0);\n"
        "            if (k1 < K) {\n"
        "                float ph1 = e1 / tot_e;\n"
        "                if (p.has_phi != 0u) phi_out[ulong(p0 + i) * K + k1] = ph1;\n"
        "                if (p.has_ss != 0u) pgm_atomic_add_f32(&sstats_out[ulong(k1) * V + v], cnt * ph1);\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    float bpk = 0.0f, lss = 0.0f;\n"
        "    if (p.pad0 != 0.0f) {\n"
        "        float pm = (k1 < K && g1 > g0) ? g1 : g0;\n"
        "        bpk = simd_max(pm);\n"
        "        float q0 = bpk > 0.0f ? g0 / bpk : 0.0f;\n"
        "        float q1 = (k1 < K && bpk > 0.0f) ? g1 / bpk : 0.0f;\n"
        "        lss = simd_sum(q0 * q0 + q1 * q1);\n"
        "    }\n"
        "    if (sl == 0u) {\n"
        "        if (!isfinite(elbo)) { pgm_set_flag(st, PGM_ST_NONFINITE); return; }\n"
        "        if (p.has_elbo != 0u) elbo_out[d] = elbo;\n"
        "        if (p.has_it != 0u) iters_out[d] = it_done;\n"
        "        atomic_fetch_max_explicit(&st->max_iters, it_done, memory_order_relaxed);\n"
        "        if (conv != 0u) atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "        if (p.pad0 != 0.0f) {\n"
        "            batch_met[local_b * 5u + 0u] = elbo;\n"
        "            batch_met[local_b * 5u + 1u] = float(it_done);\n"
        "            batch_met[local_b * 5u + 2u] = bpk;\n"
        "            batch_met[local_b * 5u + 3u] = lss;\n"
        "            batch_met[local_b * 5u + 4u] = bpk;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void pgm_cavi_batch(\n"
        "    device const uint *doc_ptr [[buffer(0)]],\n"
        "    device const uint *word_ids [[buffer(1)]],\n"
        "    device const float *word_counts [[buffer(2)]],\n"
        "    device const float *alpha [[buffer(3)]],\n"
        "    device const float *log_beta_T [[buffer(4)]],\n"
        "    device float *gamma_out [[buffer(5)]],\n"
        "    device float *phi_out [[buffer(6)]],\n"
        "    device float *elbo_out [[buffer(7)]],\n"
        "    device atomic_uint *sstats_out [[buffer(8)]],\n"
        "    device uint *iters_out [[buffer(9)]],\n"
        "    device PgmStat *st [[buffer(10)]],\n"
        "    device float *batch_met [[buffer(11)]],\n"
        "    constant PgmCaviP &p [[buffer(12)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint local_b = tg_id * 4u + sg_id;\n"
        "    uint d = p.b0 + local_b;\n"
        "    if (d >= p.b1) return;\n"
        "    uint K = p.K, V = p.V;\n"
        "    uint p0 = doc_ptr[d], p1 = doc_ptr[d + 1u];\n"
        "    float nd = 0.0f;\n"
        "    for (uint n = p0 + sl; n < p1; n += 32u) nd += word_counts[n];\n"
        "    nd = simd_sum(nd);\n"
        "\n"
        "    device float *gdst = gamma_out + ulong(d) * K;\n"
        "    if (p0 == p1 || nd == 0.0f) {\n"
        "        float lpk = 0.0f;\n"
        "        for (uint k = sl; k < K; k += 32u) {\n"
        "            float ak = alpha[k];\n"
        "            gdst[k] = ak;\n"
        "            if (ak > lpk) lpk = ak;\n"
        "        }\n"
        "        if (p.has_phi != 0u) {\n"
        "            float invk = 1.0f / float(K);\n"
        "            for (uint n = p0; n < p1; n++) {\n"
        "                for (uint k = sl; k < K; k += 32u) phi_out[ulong(n) * K + k] = invk;\n"
        "            }\n"
        "        }\n"
        "        float bpk = simd_max(lpk);\n"
        "        float lss = 0.0f;\n"
        "        if (bpk > 0.0f) {\n"
        "            for (uint k = sl; k < K; k += 32u) { float r = gdst[k] / bpk; lss += r * r; }\n"
        "            lss = simd_sum(lss);\n"
        "        }\n"
        "        if (sl == 0u) {\n"
        "            if (p.has_elbo != 0u) elbo_out[d] = 0.0f;\n"
        "            if (p.has_it != 0u) iters_out[d] = 0u;\n"
        "            atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "            batch_met[local_b * 5u + 0u] = 0.0f;\n"
        "            batch_met[local_b * 5u + 1u] = 0.0f;\n"
        "            batch_met[local_b * 5u + 2u] = bpk;\n"
        "            batch_met[local_b * 5u + 3u] = lss;\n"
        "            batch_met[local_b * 5u + 4u] = bpk;\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    float ak_r[4], gam[4], psi_g[4], g_acc[4];\n"
        "    float init_add = nd / float(K);\n"
        "    uint R = (K + 31u) >> 5;\n"
        "    for (uint r = 0u; r < R; r++) {\n"
        "        uint k = sl + r * 32u;\n"
        "        ak_r[r] = (k < K) ? alpha[k] : 0.0f;\n"
        "        gam[r] = (k < K) ? (ak_r[r] + init_add) : 0.0f;\n"
        "    }\n"
        "\n"
        "    uint it_done = 0u, conv = 0u;\n"
        "    float sum_c_lse = 0.0f;\n"
        "    for (uint it = 0u; it < p.max_iters; it++) {\n"
        "        for (uint r = 0u; r < R; r++) {\n"
        "            uint k = sl + r * 32u;\n"
        "            psi_g[r] = (k < K) ? pgm_digamma_f32(gam[r]) : -FLT_MAX;\n"
        "            g_acc[r] = 0.0f;\n"
        "        }\n"
        "        sum_c_lse = 0.0f;\n"
        "        for (uint n = p0; n < p1; n++) {\n"
        "            uint v = word_ids[n];\n"
        "            float cnt = word_counts[n];\n"
        "            device const float *lb = log_beta_T + ulong(v) * K;\n"
        "            float u[4];\n"
        "            float lmx = -FLT_MAX;\n"
        "            for (uint r = 0u; r < R; r++) {\n"
        "                uint k = sl + r * 32u;\n"
        "                if (k < K) {\n"
        "                    float val = psi_g[r] + lb[k];\n"
        "                    u[r] = val;\n"
        "                    if (val > lmx) lmx = val;\n"
        "                } else {\n"
        "                    u[r] = -FLT_MAX;\n"
        "                }\n"
        "            }\n"
        "            float mx = simd_max(lmx);\n"
        "            float es = 0.0f;\n"
        "            for (uint r = 0u; r < R; r++) {\n"
        "                uint k = sl + r * 32u;\n"
        "                if (k < K) {\n"
        "                    float df = u[r] - mx;\n"
        "                    float e = (df > -88.0f) ? exp(df) : 0.0f;\n"
        "                    u[r] = e;\n"
        "                    es += e;\n"
        "                } else {\n"
        "                    u[r] = 0.0f;\n"
        "                }\n"
        "            }\n"
        "            float tot_e = simd_sum(es);\n"
        "            if (sl == 0u) sum_c_lse += cnt * (mx + log(tot_e));\n"
        "            float sc = cnt / tot_e;\n"
        "            for (uint r = 0u; r < R; r++) g_acc[r] = fma(sc, u[r], g_acc[r]);\n"
        "        }\n"
        "        float ldg = 0.0f;\n"
        "        for (uint r = 0u; r < R; r++) {\n"
        "            uint k = sl + r * 32u;\n"
        "            if (k < K) {\n"
        "                float ng = ak_r[r] + g_acc[r];\n"
        "                float dg = fabs(ng - gam[r]);\n"
        "                if (dg > ldg) ldg = dg;\n"
        "                gam[r] = ng;\n"
        "            }\n"
        "        }\n"
        "        it_done = it + 1u;\n"
        "        if (simd_max(ldg) < p.tol) { conv = 1u; break; }\n"
        "    }\n"
        "\n"
        "    float lg_sum = 0.0f, l_lg = 0.0f, l_dot = 0.0f, lpk = 0.0f;\n"
        "    for (uint r = 0u; r < R; r++) {\n"
        "        uint k = sl + r * 32u;\n"
        "        if (k < K) {\n"
        "            float gk = gam[r];\n"
        "            gdst[k] = gk;\n"
        "            lg_sum += gk;\n"
        "            l_lg += pgm_lgamma_f32(gk);\n"
        "            l_dot = fma(g_acc[r], psi_g[r], l_dot);\n"
        "            if (gk > lpk) lpk = gk;\n"
        "        }\n"
        "    }\n"
        "    float g_sum = simd_sum(lg_sum);\n"
        "    float sum_lg_g = simd_sum(l_lg);\n"
        "    float dot_gp = simd_sum(l_dot);\n"
        "    float bpk = simd_max(lpk);\n"
        "    float lss = 0.0f;\n"
        "    if (bpk > 0.0f) {\n"
        "        for (uint r = 0u; r < R; r++) {\n"
        "            uint k = sl + r * 32u;\n"
        "            if (k < K) { float q = gam[r] / bpk; lss += q * q; }\n"
        "        }\n"
        "        lss = simd_sum(lss);\n"
        "    }\n"
        "    float elbo = st->pad0 - pgm_lgamma_f32(g_sum) + sum_lg_g + sum_c_lse - dot_gp;\n"
        "\n"
        "    if (p.has_phi != 0u || p.has_ss != 0u) {\n"
        "        for (uint n = p0; n < p1; n++) {\n"
        "            uint v = word_ids[n];\n"
        "            float cnt = word_counts[n];\n"
        "            device const float *lb = log_beta_T + ulong(v) * K;\n"
        "            float u[4];\n"
        "            float lmx = -FLT_MAX;\n"
        "            for (uint r = 0u; r < R; r++) {\n"
        "                uint k = sl + r * 32u;\n"
        "                if (k < K) {\n"
        "                    float val = psi_g[r] + lb[k];\n"
        "                    u[r] = val;\n"
        "                    if (val > lmx) lmx = val;\n"
        "                } else u[r] = -FLT_MAX;\n"
        "            }\n"
        "            float mx = simd_max(lmx);\n"
        "            float es = 0.0f;\n"
        "            for (uint r = 0u; r < R; r++) {\n"
        "                uint k = sl + r * 32u;\n"
        "                if (k < K) {\n"
        "                    float df = u[r] - mx;\n"
        "                    float e = (df > -88.0f) ? exp(df) : 0.0f;\n"
        "                    u[r] = e; es += e;\n"
        "                } else u[r] = 0.0f;\n"
        "            }\n"
        "            float tot_e = simd_sum(es);\n"
        "            for (uint r = 0u; r < R; r++) {\n"
        "                uint k = sl + r * 32u;\n"
        "                if (k < K) {\n"
        "                    float ph = u[r] / tot_e;\n"
        "                    if (p.has_phi != 0u) phi_out[ulong(n) * K + k] = ph;\n"
        "                    if (p.has_ss != 0u) pgm_atomic_add_f32(&sstats_out[ulong(k) * V + v], cnt * ph);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (sl == 0u) {\n"
        "        if (!isfinite(elbo)) { pgm_set_flag(st, PGM_ST_NONFINITE); return; }\n"
        "        if (p.has_elbo != 0u) elbo_out[d] = elbo;\n"
        "        if (p.has_it != 0u) iters_out[d] = it_done;\n"
        "        atomic_fetch_max_explicit(&st->max_iters, it_done, memory_order_relaxed);\n"
        "        if (conv != 0u) atomic_fetch_add_explicit(&st->counts[1], 1u, memory_order_relaxed);\n"
        "        batch_met[local_b * 5u + 0u] = elbo;\n"
        "        batch_met[local_b * 5u + 1u] = float(it_done);\n"
        "        batch_met[local_b * 5u + 2u] = bpk;\n"
        "        batch_met[local_b * 5u + 3u] = lss;\n"
        "        batch_met[local_b * 5u + 4u] = bpk;\n"
        "    }\n"
        "}\n"
        "\n"
        "// -------------------------------------------------------------------\n"
        "// PILLAR 6: Batched Exact Pairwise MI Matrix & Chow-Liu Prim MST\n"
        "// -------------------------------------------------------------------\n"
        "kernel void pgm_cl_pack_bits(\n"
        "    device const uint *data [[buffer(0)]],\n"
        "    device uint *bits [[buffer(1)]],\n"
        "    device uint *cnt [[buffer(2)]],\n"
        "    device float *log_p [[buffer(3)]],\n"
        "    device float *mi_out [[buffer(4)]],\n"
        "    device float *entropy_out [[buffer(5)]],\n"
        "    device PgmStat *st [[buffer(6)]],\n"
        "    constant PgmClP &p [[buffer(7)]],\n"
        "    uint2 tg_id [[threadgroup_position_in_grid]],\n"
        "    uint2 tid2 [[thread_position_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    uint tid = tid2.x;\n"
        "    uint local_b = tg_id.x, var_i = tg_id.y;\n"
        "    uint b = p.b0 + local_b;\n"
        "    if (b >= p.b1 || var_i >= p.N) return;\n"
        "    uint M = p.M, N = p.N, K = p.K, Km1 = K - 1u, w32 = p.w32;\n"
        "    device const uint *db = data + (ulong(b) * M) * N;\n"
        "    device uint *bi = bits + ((ulong(local_b) * N + var_i) * Km1) * w32;\n"
        "\n"
        "    uint lcnt[16];\n"
        "    for (uint a = 0u; a < K; a++) lcnt[a] = 0u;\n"
        "    uint bad = 0u;\n"
        "    for (uint w = sg_id; w < w32; w += 4u) {\n"
        "        uint m = w * 32u + sl;\n"
        "        uint val = (m < M) ? db[ulong(m) * N + var_i] : 0xFFFFFFFFu;\n"
        "        if (m < M && val >= K) bad = 1u;\n"
        "        for (uint a = 0u; a < Km1; a++) {\n"
        "            uint mask = uint(simd_vote::vote_t(simd_ballot(m < M && val == a)));\n"
        "            if (sl == 0u) {\n"
        "                bi[ulong(a) * w32 + w] = mask;\n"
        "                lcnt[a] += popcount(mask);\n"
        "            }\n"
        "        }\n"
        "        uint mask_last = uint(simd_vote::vote_t(simd_ballot(m < M && val == Km1)));\n"
        "        if (sl == 0u) lcnt[Km1] += popcount(mask_last);\n"
        "    }\n"
        "    if (simd_any(bad != 0u) && sl == 0u) pgm_set_flag(st, PGM_ST_RANGE);\n"
        "\n"
        "    threadgroup uint tg_cnt[4][16];\n"
        "    if (sl == 0u) {\n"
        "        for (uint a = 0u; a < K; a++) tg_cnt[sg_id][a] = lcnt[a];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        device uint *ci = cnt + (ulong(local_b) * N + var_i) * K;\n"
        "        device float *lpi = log_p + (ulong(local_b) * N + var_i) * K;\n"
        "        bool big_s = (p.smoothing > 1.0e30f);\n"
        "        float m_eff = big_s ? (float(M) / p.smoothing + float(K * K))\n"
        "                            : (float(M) + float(K * K) * p.smoothing);\n"
        "        float hi = 0.0f;\n"
        "        for (uint a = 0u; a < K; a++) {\n"
        "            uint ca = tg_cnt[0][a] + tg_cnt[1][a] + tg_cnt[2][a] + tg_cnt[3][a];\n"
        "            ci[a] = ca;\n"
        "            float prob = big_s ? ((float(ca) / p.smoothing + float(K)) / m_eff)\n"
        "                               : ((float(ca) + float(K) * p.smoothing) / m_eff);\n"
        "            if (prob > 0.0f) {\n"
        "                float lp = log(prob);\n"
        "                lpi[a] = lp;\n"
        "                hi -= prob * lp;\n"
        "            } else {\n"
        "                lpi[a] = 0.0f;\n"
        "            }\n"
        "        }\n"
        "        if (hi < 0.0f) hi = 0.0f;\n"
        "        mi_out[(ulong(b) * N + var_i) * N + var_i] = hi;\n"
        "        if (p.has_ent != 0u) entropy_out[ulong(b) * N + var_i] = hi;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void pgm_cl_mi_pairs(\n"
        "    device const uint *bits [[buffer(0)]],\n"
        "    device const uint *cnt [[buffer(1)]],\n"
        "    device const float *log_p [[buffer(2)]],\n"
        "    device float *mi_out [[buffer(3)]],\n"
        "    device PgmStat *st [[buffer(4)]],\n"
        "    constant PgmClP &p [[buffer(5)]],\n"
        "    uint2 tg_id [[threadgroup_position_in_grid]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint pair_idx = tg_id.x * 4u + sg_id;\n"
        "    uint local_b = tg_id.y;\n"
        "    uint b = p.b0 + local_b;\n"
        "    if (pair_idx >= p.n_pairs || b >= p.b1) return;\n"
        "    uint N = p.N, K = p.K, Km1 = K - 1u, w32 = p.w32;\n"
        "    // Exact triangular index decode: pair_idx -> (i, j) with 0 <= i < j < N\n"
        "    float disc = float(2u * N - 1u) * float(2u * N - 1u) - 8.0f * float(pair_idx);\n"
        "    uint i = uint(floor(0.5f * (float(2u * N - 1u) - sqrt(disc > 0.0f ? disc : 0.0f))));\n"
        "    while (i + 1u < N && ((i + 1u) * (2u * N - 2u - i)) / 2u <= pair_idx) i++;\n"
        "    while (i > 0u && (i * (2u * N - 1u - i)) / 2u > pair_idx) i--;\n"
        "    uint row_start = (i * (2u * N - 1u - i)) / 2u;\n"
        "    uint j = i + 1u + (pair_idx - row_start);\n"
        "\n"
        "    device const uint *bi = bits + ((ulong(local_b) * N + i) * Km1) * w32;\n"
        "    device const uint *bj = bits + ((ulong(local_b) * N + j) * Km1) * w32;\n"
        "    device const uint *ci = cnt + (ulong(local_b) * N + i) * K;\n"
        "    device const uint *cj = cnt + (ulong(local_b) * N + j) * K;\n"
        "    device const float *lpi = log_p + (ulong(local_b) * N + i) * K;\n"
        "    device const float *lpj = log_p + (ulong(local_b) * N + j) * K;\n"
        "\n"
        "    bool big_s = (p.smoothing > 1.0e30f);\n"
        "    float m_eff = big_s ? (float(p.M) / p.smoothing + float(K * K))\n"
        "                        : (float(p.M) + float(K * K) * p.smoothing);\n"
        "    float alpha = p.smoothing;\n"
        "    uint col_sum[16];\n"
        "    for (uint d = 0u; d < K; d++) col_sum[d] = 0u;\n"
        "    float mi = 0.0f;\n"
        "\n"
        "    if (K <= 4u) {\n"
        "        uint acc[9] = {0, 0, 0, 0, 0, 0, 0, 0, 0};\n"
        "        for (uint w = sl; w < w32; w += 32u) {\n"
        "            uint va[3], vd[3];\n"
        "            for (uint a = 0u; a < Km1; a++) va[a] = bi[ulong(a) * w32 + w];\n"
        "            for (uint d = 0u; d < Km1; d++) vd[d] = bj[ulong(d) * w32 + w];\n"
        "            for (uint a = 0u; a < Km1; a++) {\n"
        "                for (uint d = 0u; d < Km1; d++) {\n"
        "                    acc[a * 3u + d] += popcount(va[a] & vd[d]);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        uint c_red[9];\n"
        "        for (uint q = 0u; q < Km1 * 3u; q++) c_red[q] = simd_sum(acc[q]);\n"
        "        if (sl == 0u) {\n"
        "            for (uint a = 0u; a < Km1; a++) {\n"
        "                uint rsum = 0u;\n"
        "                float lpa = lpi[a];\n"
        "                for (uint d = 0u; d < Km1; d++) {\n"
        "                    uint cv = c_red[a * 3u + d];\n"
        "                    rsum += cv; col_sum[d] += cv;\n"
        "                    float num = big_s ? (float(cv) / alpha + 1.0f) : (float(cv) + alpha);\n"
        "                    if (num > 0.0f) { float pr = num / m_eff; mi += pr * (log(pr) - lpa - lpj[d]); }\n"
        "                }\n"
        "                uint cl = ci[a] - rsum;\n"
        "                col_sum[Km1] += cl;\n"
        "                float num = big_s ? (float(cl) / alpha + 1.0f) : (float(cl) + alpha);\n"
        "                if (num > 0.0f) { float pr = num / m_eff; mi += pr * (log(pr) - lpa - lpj[Km1]); }\n"
        "            }\n"
        "            float lpa = lpi[Km1];\n"
        "            for (uint d = 0u; d < K; d++) {\n"
        "                uint cv = cj[d] - col_sum[d];\n"
        "                float num = big_s ? (float(cv) / alpha + 1.0f) : (float(cv) + alpha);\n"
        "                if (num > 0.0f) { float pr = num / m_eff; mi += pr * (log(pr) - lpa - lpj[d]); }\n"
        "            }\n"
        "        }\n"
        "    } else {\n"
        "        for (uint a = 0u; a < Km1; a++) {\n"
        "            uint rsum = 0u;\n"
        "            float lpa = lpi[a];\n"
        "            for (uint d = 0u; d < Km1; d++) {\n"
        "                uint lc = 0u;\n"
        "                for (uint w = sl; w < w32; w += 32u) {\n"
        "                    lc += popcount(bi[ulong(a) * w32 + w] & bj[ulong(d) * w32 + w]);\n"
        "                }\n"
        "                uint cv = simd_sum(lc);\n"
        "                if (sl == 0u) {\n"
        "                    rsum += cv; col_sum[d] += cv;\n"
        "                    float num = big_s ? (float(cv) / alpha + 1.0f) : (float(cv) + alpha);\n"
        "                    if (num > 0.0f) { float pr = num / m_eff; mi += pr * (log(pr) - lpa - lpj[d]); }\n"
        "                }\n"
        "            }\n"
        "            if (sl == 0u) {\n"
        "                uint cl = ci[a] - rsum;\n"
        "                col_sum[Km1] += cl;\n"
        "                float num = big_s ? (float(cl) / alpha + 1.0f) : (float(cl) + alpha);\n"
        "                if (num > 0.0f) { float pr = num / m_eff; mi += pr * (log(pr) - lpa - lpj[Km1]); }\n"
        "            }\n"
        "        }\n"
        "        if (sl == 0u) {\n"
        "            float lpa = lpi[Km1];\n"
        "            for (uint d = 0u; d < K; d++) {\n"
        "                uint cv = cj[d] - col_sum[d];\n"
        "                float num = big_s ? (float(cv) / alpha + 1.0f) : (float(cv) + alpha);\n"
        "                if (num > 0.0f) { float pr = num / m_eff; mi += pr * (log(pr) - lpa - lpj[d]); }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    if (sl == 0u) {\n"
        "        if (mi < 0.0f) mi = 0.0f;\n"
        "        device float *mi_b = mi_out + (ulong(b) * N) * N;\n"
        "        mi_b[i * N + j] = mi;\n"
        "        mi_b[j * N + i] = mi;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void pgm_cl_prim(\n"
        "    device const float *mi_out [[buffer(0)]],\n"
        "    device uint *parent_out [[buffer(1)]],\n"
        "    device float *tree_mi_out [[buffer(2)]],\n"
        "    device float *bic_out [[buffer(3)]],\n"
        "    device PgmStat *st [[buffer(4)]],\n"
        "    device float *batch_met [[buffer(5)]],\n"
        "    constant PgmClP &p [[buffer(6)]],\n"
        "    uint tg_id [[threadgroup_position_in_grid]],\n"
        "    uint tid [[thread_position_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]],\n"
        "    uint sl [[thread_index_in_simdgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint b = p.b0 + tg_id;\n"
        "    if (b >= p.b1) return;\n"
        "    uint N = p.N, K = p.K, M = p.M;\n"
        "    device const float *mi_b = mi_out + (ulong(b) * N) * N;\n"
        "\n"
        "    threadgroup float bw[1024];\n"
        "    threadgroup uint bp[1024];\n"
        "    threadgroup uint in_t[1024];\n"
        "    threadgroup float sg_best_w[4];\n"
        "    threadgroup uint sg_best_u[5];\n"
        "\n"
        "    for (uint v = tid; v < N; v += 128u) {\n"
        "        in_t[v] = (v == 0u) ? 1u : 0u;\n"
        "        bw[v] = mi_b[v];\n"
        "        bp[v] = 0u;\n"
        "    }\n"
        "    if (tid == 0u && p.has_par != 0u) parent_out[ulong(b) * N] = PGM_NO_PARENT;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float tree_mi = 0.0f;\n"
        "    for (uint step = 1u; step < N; step++) {\n"
        "        float lw = -2.0f;\n"
        "        uint lu = 0xFFFFFFFFu;\n"
        "        for (uint v = 1u + tid; v < N; v += 128u) {\n"
        "            if (in_t[v] != 0u) continue;\n"
        "            float w = bw[v];\n"
        "            if (lu == 0xFFFFFFFFu || w > lw || (w == lw && v < lu)) {\n"
        "                lw = w; lu = v;\n"
        "            }\n"
        "        }\n"
        "        float smx = simd_max(lw);\n"
        "        uint cand = (lu != 0xFFFFFFFFu && lw == smx) ? lu : 0xFFFFFFFFu;\n"
        "        uint su = simd_min(cand);\n"
        "        if (sl == 0u) { sg_best_w[sg_id] = smx; sg_best_u[sg_id] = su; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float gw = -2.0f;\n"
        "            uint gu = 0xFFFFFFFFu;\n"
        "            for (uint s = 0u; s < 4u; s++) {\n"
        "                if (sg_best_u[s] == 0xFFFFFFFFu) continue;\n"
        "                if (gu == 0xFFFFFFFFu || sg_best_w[s] > gw ||\n"
        "                    (sg_best_w[s] == gw && sg_best_u[s] < gu)) {\n"
        "                    gw = sg_best_w[s]; gu = sg_best_u[s];\n"
        "                }\n"
        "            }\n"
        "            if (gu >= N) {\n"
        "                pgm_set_flag(st, PGM_ST_NONFINITE);\n"
        "                sg_best_u[4] = PGM_NO_PARENT;\n"
        "            } else {\n"
        "                sg_best_u[4] = gu;\n"
        "                in_t[gu] = 1u;\n"
        "                if (p.has_par != 0u) parent_out[ulong(b) * N + gu] = bp[gu];\n"
        "                tree_mi += gw;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint best_u = sg_best_u[4];\n"
        "        if (best_u >= N) return;\n"
        "        device const float *row_u = mi_b + ulong(best_u) * N;\n"
        "        for (uint v = 1u + tid; v < N; v += 128u) {\n"
        "            if (in_t[v] != 0u) continue;\n"
        "            float w = row_u[v];\n"
        "            if (w > bw[v] || (w == bw[v] && best_u < bp[v])) {\n"
        "                bw[v] = w; bp[v] = best_u;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Sum diagonal H(X_i) and compute peak/ssq over mi_b\n"
        "    float lH = 0.0f, lpk = 0.0f;\n"
        "    for (uint i = tid; i < N; i += 128u) lH += mi_b[i * N + i];\n"
        "    for (uint idx = tid; idx < N * N; idx += 128u) {\n"
        "        float v = fabs(mi_b[idx]);\n"
        "        if (v > lpk) lpk = v;\n"
        "    }\n"
        "    float sH = simd_sum(lH), spk = simd_max(lpk);\n"
        "    if (sl == 0u) { sg_best_w[sg_id] = sH; sg_best_u[sg_id] = as_type<uint>(spk); }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float sum_H = sg_best_w[0] + sg_best_w[1] + sg_best_w[2] + sg_best_w[3];\n"
        "    float bpk = as_type<float>(sg_best_u[0]);\n"
        "    for (uint s = 1u; s < 4u; s++) {\n"
        "        float v = as_type<float>(sg_best_u[s]);\n"
        "        if (v > bpk) bpk = v;\n"
        "    }\n"
        "    float lss = 0.0f;\n"
        "    if (bpk > 0.0f) {\n"
        "        for (uint idx = tid; idx < N * N; idx += 128u) {\n"
        "            float r = mi_b[idx] / bpk;\n"
        "            lss += r * r;\n"
        "        }\n"
        "    }\n"
        "    float sss = simd_sum(lss);\n"
        "    if (sl == 0u) sg_best_w[sg_id] = sss;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float tss = sg_best_w[0] + sg_best_w[1] + sg_best_w[2] + sg_best_w[3];\n"
        "        float d_tree = float(K - 1u) * (1.0f + float(N - 1u) * float(K));\n"
        "        float bic = float(M) * (tree_mi - sum_H) - 0.5f * d_tree * log(float(M));\n"
        "        if (p.has_tmi != 0u) tree_mi_out[b] = tree_mi;\n"
        "        if (p.has_bic != 0u) bic_out[b] = bic;\n"
        "        if (tg_id == 0u) {\n"
        "            atomic_store_explicit(&st->max_iters, N - 1u, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->counts[0], p.b1 - p.b0, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->counts[1], N, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->counts[2], M, memory_order_relaxed);\n"
        "            atomic_store_explicit(&st->counts[3], K, memory_order_relaxed);\n"
        "        }\n"
        "        batch_met[tg_id * 5u + 0u] = tree_mi;\n"
        "        batch_met[tg_id * 5u + 1u] = bic;\n"
        "        batch_met[tg_id * 5u + 2u] = bpk;\n"
        "        batch_met[tg_id * 5u + 3u] = tss;\n"
        "        batch_met[tg_id * 5u + 4u] = bpk;\n"
        "    }\n"
        "}\n";
}

// ---------------------------------------------------------------------------
// Pipeline Compilation Cache, Scratch Pool, & Whole-Machine HETERO Calibration
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_WRITE_SUMMARY,
    K_REDUCE_BATCH_MET,
    K_TREE_TOPO,
    K_TREE_BATCH_K32,
    K_TREE_BATCH_K64,
    K_LBP_VALIDATE,
    K_LBP_BATCH,
    K_TRW_SETUP,
    K_TRW_BATCH,
    K_GLASSO_SRAM32,
    K_GLASSO_SRAM64,
    K_GLASSO_L2,
    K_CAVI_VAL_CSR,
    K_CAVI_LOG_BETA,
    K_CAVI_BATCH_K32,
    K_CAVI_BATCH_K64,
    K_CAVI_BATCH,
    K_CL_PACK_BITS,
    K_CL_MI_PAIRS,
    K_CL_PRIM,
    K_COUNT
};

static const char *const k_pgm_names[K_COUNT] = {
    "pgm_zero_u32",       "pgm_write_summary", "pgm_reduce_batch_met",
    "pgm_tree_topo",      "pgm_tree_batch_k32","pgm_tree_batch_k64",
    "pgm_lbp_validate",   "pgm_lbp_batch",     "pgm_trw_setup",
    "pgm_trw_batch",      "pgm_glasso_sram32", "pgm_glasso_sram64",
    "pgm_glasso_l2",      "pgm_cavi_val_csr",  "pgm_cavi_log_beta",
    "pgm_cavi_batch_k32", "pgm_cavi_batch_k64","pgm_cavi_batch",
    "pgm_cl_pack_bits",   "pgm_cl_mi_pairs",   "pgm_cl_prim",
};

typedef struct pgm_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct pgm_gpu_cache *next;
} pgm_gpu_cache;

static pthread_mutex_t g_pgm_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static pgm_gpu_cache *g_pgm_cache_head = NULL;

static void clear_pgm_cache(pgm_gpu_cache *c)
{
    for (int i = 0; i < K_COUNT; i++) c->pso[i] = nil;
    c->lib = nil;
    c->dev = nil;
}

static pgm_gpu_cache *get_pgm_cache(id<MTLDevice> dev, char *msg, size_t msz)
{
    pthread_mutex_lock(&g_pgm_cache_lock);
    for (pgm_gpu_cache *p = g_pgm_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_pgm_cache_lock);
            return p;
        }
    }
    NSString *src = [pgm_metal_source_part1()
        stringByAppendingString:pgm_metal_source_part2()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_0;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile pgm Metal library");
        pthread_mutex_unlock(&g_pgm_cache_lock);
        return NULL;
    }
    pgm_gpu_cache *node = (pgm_gpu_cache *)calloc(1u, sizeof(pgm_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating pgm GPU cache");
        pthread_mutex_unlock(&g_pgm_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    int ok = 1;
    for (int i = 0; i < K_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_pgm_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            set_msg(msg, msz, "missing pgm Metal kernel function");
            ok = 0;
            break;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil) {
            set_msg(msg, msz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "failed to build pgm compute pipeline");
            ok = 0;
            break;
        }
    }
    if (!ok) {
        clear_pgm_cache(node);
        free(node);
        pthread_mutex_unlock(&g_pgm_cache_lock);
        return NULL;
    }
    node->next = g_pgm_cache_head;
    g_pgm_cache_head = node;
    pthread_mutex_unlock(&g_pgm_cache_lock);
    return node;
}

static inline int pso_fits_sg32(const pgm_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k] != nil && c->pso[k].maxTotalThreadsPerThreadgroup >= tg &&
           c->pso[k].threadExecutionWidth == 32u;
}

enum {
    SC_0 = 0, SC_1, SC_2, SC_3, SC_4, SC_5, SC_6, SC_7, SC_8, SC_9, SC_DUMMY,
    SC_PRIV_COUNT
};
enum { SH_STAT = 0, SH_HOST0, SH_COUNT };

typedef struct pgm_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} pgm_need;

@interface BmPgmScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmPgmScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

@interface BmPgmScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmPgmScratch *> *_free;
}
- (BmPgmScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmPgmScratch *)sc;
@end

@implementation BmPgmScratchPool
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
- (BmPgmScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmPgmScratch *picked = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmPgmScratch *cand = _free[i];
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
    BmPgmScratch *sc = [[BmPgmScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = ev;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmPgmScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < PGM_POOL_KEEP) {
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

static int sc_prepare(BmPgmScratch *sc, id<MTLDevice> dev, const pgm_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > PGM_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > PGM_SCRATCH_MAX_TOTAL - total) return 0;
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

enum {
    HOP_TREE = 0,
    HOP_LBP = 1,
    HOP_TRW = 2,
    HOP_GLASSO = 3,
    HOP_CAVI = 4,
    HOP_CL = 5,
    HOP_COUNT = 6
};
#define PGM_HETERO_SLOTS 8u

typedef struct pgm_hetero_track {
    uint64_t key;
    uint32_t calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double split_wall_ns;
    double frac;
} pgm_hetero_track;

struct bm_gpu_pgm {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    pgm_gpu_cache *cache;
    BmPgmScratchPool *pool;
    bm_pgm_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    pgm_hetero_track tracks[HOP_COUNT][PGM_HETERO_SLOTS];
    uint32_t next_evict[HOP_COUNT];
};

static inline uint64_t pgm_shape_key(uint32_t op, uint64_t a, uint64_t b,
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

static pgm_hetero_track *hetero_find_locked(bm_gpu_pgm *ctx, uint32_t op,
                                            uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < PGM_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % PGM_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    pgm_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

// Rate-gated solo probes: only probe GPU-alone when gpu_frac >= 0.70 or
// cpu_rate < 0.35 * gpu_rate; only probe CPU-alone when gpu_frac <= 0.30;
// preserve 64-call periodic recalibration even after frac <= 0.0 CPU fallback.
static double hetero_choose_frac(bm_gpu_pgm *ctx, uint32_t op, uint64_t key,
                                 double init_frac, int *is_probe_out,
                                 int *has_override_out)
{
    *is_probe_out = 0;
    *has_override_out = 0;
    pthread_mutex_lock(&ctx->cal_lock);
    float ov = ctx->split_override;
    if (ov > 0.0f) {
        *has_override_out = 1;
        pthread_mutex_unlock(&ctx->cal_lock);
        return (double)ov;
    }
    pgm_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    uint32_t c = tr->calls++;
    double f = tr->frac;
    int cpu_strong = (tr->gpu_rate > 0.0 && tr->cpu_rate >= 0.35 * tr->gpu_rate);
    if (c == 0u) {
        *is_probe_out = 0;
        f = init_frac;
    } else if (c == 1u) {
        *is_probe_out = 1;
        f = init_frac;
    } else if (c == 2u) {
        if (tr->split_wall_ns <= 0.0 && tr->gpu_alone_ns > 0.0 &&
            tr->cpu_alone_ns <= 0.0) {
            // Unsplittable batch (e.g., B <= 32 on 4B-stride outputs): probe CPU-alone
            *is_probe_out = 2;
            f = 0.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if (c == 3u) {
        if (tr->split_wall_ns <= 0.0 && tr->gpu_alone_ns > 0.0 &&
            tr->cpu_alone_ns > 0.0) {
            *is_probe_out = 0;
            f = tr->frac;
        } else if (tr->frac >= 0.50 || (!cpu_strong && tr->frac >= 0.40)) {
            *is_probe_out = 2;
            f = 1.0;
        } else if (tr->frac > 0.0 && tr->frac <= 0.30) {
            *is_probe_out = 2;
            f = 0.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if (c == PGM_HETERO_CAL_CALLS - 1u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if ((c & (PGM_HETERO_WINDOW - 1u)) == 0u) {
        *is_probe_out = 1;
        if (tr->split_wall_ns <= 0.0) {
            f = (f <= 0.0) ? 1.0 : 0.0;
        } else if (f <= 0.0) {
            f = PGM_HETERO_MIN_FRAC;
        } else if (f >= 1.0) {
            f = 0.85;
        }
    } else if ((c & (PGM_HETERO_WINDOW - 1u)) == PGM_HETERO_ALONE_TICK) {
        if (tr->split_wall_ns > 0.0) {
            if (f >= 0.70 || (!cpu_strong && f >= 0.40)) {
                *is_probe_out = 2;
                f = 1.0;
            } else if (f > 0.0 && f <= 0.25) {
                *is_probe_out = 2;
                f = 0.0;
            }
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_pgm *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    pgm_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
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
                               : (1.0 - PGM_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     PGM_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->gpu_alone_ns <
                tr->split_wall_ns * (1.0 - PGM_HETERO_HYSTERESIS)) {
            tr->frac = 1.0;
        } else if (tr->split_wall_ns <= 0.0 && tr->cpu_alone_ns > 0.0) {
            tr->frac = (tr->gpu_alone_ns <= tr->cpu_alone_ns) ? 1.0 : 0.0;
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
                               : (1.0 - PGM_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     PGM_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->cpu_alone_ns <
                tr->split_wall_ns * (1.0 - PGM_HETERO_HYSTERESIS)) {
            tr->frac = 0.0;
        } else if (tr->split_wall_ns <= 0.0 && tr->gpu_alone_ns > 0.0) {
            tr->frac = (tr->cpu_alone_ns < tr->gpu_alone_ns) ? 0.0 : 1.0;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }

    if (tr->split_wall_ns <= 0.0 || wall_ns < tr->split_wall_ns * 0.9) {
        tr->split_wall_ns = wall_ns;
    } else {
        tr->split_wall_ns = 0.5 * tr->split_wall_ns + 0.5 * wall_ns;
    }
    double oh = (double)PGM_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        // Account for host-observed Metal submit + wake overhead on short calls
        double eff_g = g_ns + 0.7 * oh;
        if (wall_ns > c_ns * 1.05 && wall_ns > eff_g) eff_g = wall_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * PGM_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * PGM_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - PGM_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           PGM_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * PGM_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * PGM_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - PGM_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           PGM_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < PGM_HETERO_MIN_FRAC) nf = PGM_HETERO_MIN_FRAC;
        if (nf > PGM_HETERO_MAX_FRAC) nf = PGM_HETERO_MAX_FRAC;
        if (tr->gpu_alone_ns > 0.0 &&
            tr->gpu_alone_ns < wall_ns * (1.0 - PGM_HETERO_HYSTERESIS)) {
            tr->frac = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   tr->cpu_alone_ns < wall_ns * (1.0 - PGM_HETERO_HYSTERESIS)) {
            tr->frac = 0.0;
        } else if (fabs(nf - tr->frac) >= PGM_HETERO_HYSTERESIS) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static inline void bind_buf_or_dummy(id<MTLComputeCommandEncoder> enc,
                                     bm_pgm_buf b, id<MTLBuffer> dummy,
                                     NSUInteger idx)
{
    if (b.buf != NULL) {
        [enc setBuffer:(__bridge id<MTLBuffer>)b.buf offset:b.off atIndex:idx];
    } else {
        [enc setBuffer:dummy offset:0u atIndex:idx];
    }
}

// ---------------------------------------------------------------------------
// Context Create / Free / Split Override
// ---------------------------------------------------------------------------

bm_status bm_gpu_pgm_create(void *device, void *queue, bm_pgm_mode mode,
                            bm_gpu_pgm **out, char *message,
                            size_t message_size)
{
    if (out == NULL) {
        set_msg(message, message_size, "out pointer is NULL");
        return BM_ERR_ARG;
    }
    *out = NULL;
    if (device == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid device or pgm mode");
        return BM_ERR_ARG;
    }
    id<MTLDevice> dev = (__bridge id<MTLDevice>)device;
    id<MTLCommandQueue> q =
        queue != NULL ? (__bridge id<MTLCommandQueue>)queue : [dev newCommandQueue];
    if (q == nil) {
        set_msg(message, message_size, "failed to create Metal command queue");
        return BM_ERR_METAL;
    }
    if (q.device != dev) {
        set_msg(message, message_size, "queue does not belong to device");
        return BM_ERR_ARG;
    }
    pgm_gpu_cache *cache = get_pgm_cache(dev, message, message_size);
    if (cache == NULL) return BM_ERR_METAL;

    BmPgmScratchPool *pool = [[BmPgmScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "out of memory creating scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_pgm *ctx = (bm_gpu_pgm *)calloc(1u, sizeof(bm_gpu_pgm));
    if (ctx == NULL) {
        set_msg(message, message_size, "out of memory allocating pgm context");
        return BM_ERR_MEMORY;
    }
    ctx->dev = dev;
    ctx->queue = q;
    ctx->cache = cache;
    ctx->pool = pool;
    ctx->mode = mode;
    ctx->split_override = 0.0f;
    pthread_mutex_init(&ctx->cal_lock, NULL);
    *out = ctx;
    return BM_OK;
}

void bm_gpu_pgm_free(bm_gpu_pgm *ctx)
{
    if (ctx == NULL) return;
    pthread_mutex_destroy(&ctx->cal_lock);
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_pgm_set_split(bm_gpu_pgm *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

// ===========================================================================
// PILLAR 1 GPU & HETERO: Batched Exact Tree Belief Propagation
// ===========================================================================

static bm_status validate_tree_bufs(bm_gpu_pgm *ctx, bm_pgm_buf parent,
                                    bm_pgm_buf unary, bm_pgm_buf pairwise,
                                    bm_pgm_buf node_marg, bm_pgm_buf edge_marg,
                                    bm_pgm_buf log_z, bm_pgm_buf map_states,
                                    bm_pgm_buf map_energy, bm_pgm_buf summary,
                                    const bm_pgm_tree_params *params,
                                    int *any_priv_out)
{
    bm_status st = bm_pgm_tree_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const int do_sum =
        (params->kind == BM_PGM_SUM_PRODUCT || params->kind == BM_PGM_BOTH);
    const int do_max =
        (params->kind == BM_PGM_MAX_PRODUCT || params->kind == BM_PGM_BOTH);

    const uint64_t B = params->batch, N = params->n_nodes, K = params->n_states;
    const size_t sz_par = (size_t)(N * sizeof(uint32_t));
    const size_t sz_u = (size_t)(B * N * K * sizeof(float));
    const size_t sz_pw = (size_t)(B * N * K * K * sizeof(float));
    const size_t sz_b = (size_t)(B * sizeof(float));
    const size_t sz_ms = (size_t)(B * N * sizeof(uint32_t));

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)parent.buf, parent.off,
                     sz_par) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)unary.buf, unary.off,
                     sz_u) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)pairwise.buf,
                     pairwise.off, sz_pw)) {
        return BM_ERR_ARG;
    }
    if (do_sum) {
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)node_marg.buf,
                         node_marg.off, sz_u) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)log_z.buf, log_z.off,
                         sz_b)) {
            return BM_ERR_ARG;
        }
        if (edge_marg.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)edge_marg.buf,
                         edge_marg.off, sz_pw)) {
            return BM_ERR_ARG;
        }
    }
    if (do_max) {
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)map_states.buf,
                         map_states.off, sz_ms) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)map_energy.buf,
                         map_energy.off, sz_b)) {
            return BM_ERR_ARG;
        }
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     PGM_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    pgm_mtl_range ins[3] = {
        {(__bridge id<MTLBuffer>)parent.buf, parent.off, sz_par},
        {(__bridge id<MTLBuffer>)unary.buf, unary.off, sz_u},
        {(__bridge id<MTLBuffer>)pairwise.buf, pairwise.off, sz_pw},
    };
    pgm_mtl_range outs[6] = {
        {do_sum ? (__bridge id<MTLBuffer>)node_marg.buf : nil, node_marg.off,
         sz_u},
        {(do_sum && edge_marg.buf != NULL)
             ? (__bridge id<MTLBuffer>)edge_marg.buf
             : nil,
         edge_marg.off, sz_pw},
        {do_sum ? (__bridge id<MTLBuffer>)log_z.buf : nil, log_z.off, sz_b},
        {do_max ? (__bridge id<MTLBuffer>)map_states.buf : nil, map_states.off,
         sz_ms},
        {do_max ? (__bridge id<MTLBuffer>)map_energy.buf : nil, map_energy.off,
         sz_b},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, PGM_SUM_BYTES},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 3u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = 0;
        for (size_t i = 0u; i < 3u; i++) {
            if (is_private_buf(ins[i].buf)) priv = 1;
        }
        for (size_t i = 0u; i < 6u; i++) {
            if (is_private_buf(outs[i].buf)) priv = 1;
        }
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status tree_encode_core(
    bm_gpu_pgm *ctx, id<MTLCommandBuffer> cb, BmPgmScratch *sc,
    bm_pgm_buf parent, bm_pgm_buf unary, bm_pgm_buf pairwise,
    bm_pgm_buf node_marg, bm_pgm_buf edge_marg, bm_pgm_buf log_z,
    bm_pgm_buf map_states, bm_pgm_buf map_energy, bm_pgm_buf summary,
    const bm_pgm_tree_params *params, uint32_t b0, uint32_t b1,
    int need_metrics)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0;
    const uint32_t N = params->n_nodes, K = params->n_states;
    const int tk = (K <= 32u) ? K_TREE_BATCH_K32 : K_TREE_BATCH_K64;
    if (!pso_fits_sg32(ctx->cache, K_TREE_TOPO, 32u) ||
        !pso_fits_sg32(ctx->cache, tk, 128u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }
    const uint64_t f_bytes = (uint64_t)nb * 5ull * N * K * sizeof(float);
    const uint64_t bp_bytes = (uint64_t)nb * N * K * sizeof(uint32_t);
    if (f_bytes > UINT32_MAX || bp_bytes > UINT32_MAX) return BM_ERR_MEMORY;

    pgm_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)N * sizeof(uint32_t);          // order
    need.priv[SC_1] = (size_t)(N + 1u) * sizeof(uint32_t);   // level_off
    need.priv[SC_2] = (size_t)(N + 1u) * sizeof(uint32_t);   // child_ptr
    need.priv[SC_3] = (size_t)N * sizeof(uint32_t);          // child_ids
    need.priv[SC_4] = (size_t)N * sizeof(uint32_t);          // tmp_cnt
    need.priv[SC_5] = (size_t)f_bytes;                       // scratch_f
    need.priv[SC_6] = (size_t)bp_bytes;                      // scratch_bp
    need.priv[SC_7] = (size_t)nb * 5u * sizeof(float);       // batch_met
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(PgmStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t stat_words = (uint32_t)(sizeof(PgmStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&stat_words length:sizeof stat_words atIndex:1];
    [enc dispatchThreads:MTLSizeMake(stat_words, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(stat_words, 1, 1)];

    PgmTreeP tp;
    memset(&tp, 0, sizeof tp);
    tp.b0 = b0;
    tp.b1 = b1;
    tp.N = N;
    tp.K = K;
    tp.kind = (uint32_t)params->kind;
    tp.has_em = (edge_marg.buf != NULL && params->kind != BM_PGM_MAX_PRODUCT)
                    ? 1u
                    : 0u;
    tp.has_sum = summary.buf != NULL ? 1u : 0u;
    tp.pad0 = (need_metrics || summary.buf != NULL) ? 1u : 0u;

    [enc setComputePipelineState:ctx->cache->pso[K_TREE_TOPO]];
    bind_buf_or_dummy(enc, parent, dummy, 0);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:5];
    [enc setBuffer:st_buf offset:0u atIndex:6];
    [enc setBytes:&tp length:sizeof tp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ctx->cache->pso[tk]];
    bind_buf_or_dummy(enc, parent, dummy, 0);
    bind_buf_or_dummy(enc, unary, dummy, 1);
    bind_buf_or_dummy(enc, pairwise, dummy, 2);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:6];
    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:7];
    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:8];
    bind_buf_or_dummy(enc, node_marg, dummy, 9);
    bind_buf_or_dummy(enc, edge_marg, dummy, 10);
    bind_buf_or_dummy(enc, log_z, dummy, 11);
    bind_buf_or_dummy(enc, map_states, dummy, 12);
    bind_buf_or_dummy(enc, map_energy, dummy, 13);
    [enc setBuffer:st_buf offset:0u atIndex:14];
    [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:15];
    [enc setBytes:&tp length:sizeof tp atIndex:16];
    [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (tp.pad0 != 0u) {
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    if (summary.buf != NULL) {
        uint32_t hs = 1u;
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&hs length:sizeof hs atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_pgm_tree_exact_f32_encode(
    bm_gpu_pgm *ctx, void *cb, bm_pgm_buf parent, bm_pgm_buf unary,
    bm_pgm_buf pairwise, bm_pgm_buf node_marg_out, bm_pgm_buf edge_marg_out,
    bm_pgm_buf log_z_out, bm_pgm_buf map_states_out, bm_pgm_buf map_energy_out,
    bm_pgm_buf summary, const bm_pgm_tree_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    bm_status st = validate_tree_bufs(
        ctx, parent, unary, pairwise, node_marg_out, edge_marg_out, log_z_out,
        map_states_out, map_energy_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmPgmScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = tree_encode_core(ctx, mcb, sc, parent, unary, pairwise, node_marg_out,
                          edge_marg_out, log_z_out, map_states_out,
                          map_energy_out, summary, params, 0u, params->batch,
                          summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

// ------------------------------------------------------- AUTO placement ----
// Exact tree inference: the GPU runs a serial O(N) topology pass and then
// levels the dynamic program - one threadgroup per batch item, one barrier
// round per tree level - so its cost grows with the tree depth, while the CPU
// engine is level-free and batch-serial.  Both engines are linear in N, so the
// placement is decided by the depth and by the batch:
//   CPU ~= batch * N * K * cpu_node_ns(K) / min(batch, cpu_width)
//   GPU ~= gpu_fixed_ns + N * gpu_node_ns(K) + levels * gpu_level_ns(K)
// with the coefficients measured on the shared-buffer path over N=16384,
// K 2/8/32, batch 1/16/64, on chain, balanced, star and grid-BFS trees.
// The depth is only probed when the two estimates are close enough for it to
// matter, and never deeper than the level count that would flip the decision.
static double pgm_tree_cpu_node_ns(uint32_t K)
{
    if (K <= 8u) return 70.0;
    if (K <= 16u) return 100.0;
    if (K <= 32u) return 210.0;
    return 420.0;
}

static double pgm_tree_gpu_node_ns(uint32_t K)
{
    if (K <= 2u) return 700.0;
    if (K <= 4u) return 850.0;
    if (K <= 8u) return 1200.0;
    if (K <= 16u) return 3000.0;
    if (K <= 32u) return 11300.0;
    return 22000.0;
}

static double pgm_tree_gpu_level_ns(uint32_t K)
{
    return 1000.0 * (double)K + 500.0;
}

// Longest parent chain found from a strided sample of nodes, saturating at
// `cap` levels.  Returns the sampled level count (root included).  O(samples *
// min(levels, cap)) pointer chases, with the sample count reduced as the cap
// grows so that one call never chases more than ~64 Ki pointers: the cap is the
// level count that would flip the placement, so the probe is bounded by what the
// decision is worth.
static uint32_t pgm_tree_levels_probe(const uint32_t *parent, uint32_t N,
                                      uint32_t cap)
{
    if (parent == NULL || N < 2u) return 1u;
    if (cap < 2u) cap = 2u;
    uint32_t samples = 65536u / (cap + 1u);
    if (samples > 16u) samples = 16u;
    if (samples == 0u) samples = 1u;
    uint32_t best = 1u;
    for (uint32_t i = 0u; i < samples; i++) {
        uint32_t u = (uint32_t)(((uint64_t)(2u * i + 1u) * (uint64_t)N) /
                                (uint64_t)(2u * samples));
        uint32_t lv = 1u;
        while (lv < cap) {
            uint32_t p = parent[u];
            if (p >= N || p == u) break;
            u = p;
            lv++;
        }
        if (lv > best) best = lv;
        if (best >= cap) break;
    }
    return best;
}

static bm_pgm_mode pgm_tree_auto_mode(const uint32_t *parent, uint32_t B,
                                      uint32_t N, uint32_t K)
{
    const double cpu_width = 9.0;
    const double bw = (double)(B < (uint32_t)cpu_width ? B : (uint32_t)cpu_width);
    const double cpu_ns =
        (double)B * (double)N * (double)K * pgm_tree_cpu_node_ns(K) / bw;
    const double gpu_flat =
        250000.0 + (double)N * pgm_tree_gpu_node_ns(K);
    if (cpu_ns <= gpu_flat) return BM_PGM_CPU;
    const double per_level = pgm_tree_gpu_level_ns(K);
    const double levels_cut = (cpu_ns - gpu_flat) / per_level;
    // A tree cannot have more than N levels: above that the GPU wins at any
    // depth, so the depth is not worth probing.
    if (levels_cut >= (double)N) return BM_PGM_GPU;
    if (levels_cut < 2.0) return BM_PGM_GPU;
    const uint32_t cap = (uint32_t)levels_cut + 1u;
    const uint32_t levels = pgm_tree_levels_probe(parent, N, cap);
    return (double)levels > levels_cut ? BM_PGM_CPU : BM_PGM_GPU;
}

bm_status bm_gpu_pgm_tree_exact_f32(
    bm_gpu_pgm *ctx, bm_pgm_buf parent, bm_pgm_buf unary, bm_pgm_buf pairwise,
    bm_pgm_buf node_marg_out, bm_pgm_buf edge_marg_out, bm_pgm_buf log_z_out,
    bm_pgm_buf map_states_out, bm_pgm_buf map_energy_out,
    const bm_pgm_tree_params *params, bm_pgm_info *info)
{
    int any_priv = 0;
    bm_pgm_buf null_buf = {NULL, 0u};
    bm_status st = validate_tree_bufs(
        ctx, parent, unary, pairwise, node_marg_out, edge_marg_out, log_z_out,
        map_states_out, map_energy_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_PGM_CPU || ctx->mode == BM_PGM_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const int do_sum =
        (params->kind == BM_PGM_SUM_PRODUCT || params->kind == BM_PGM_BOTH);
    const int do_max =
        (params->kind == BM_PGM_MAX_PRODUCT || params->kind == BM_PGM_BOTH);
    bm_pgm_mode eff = ctx->mode;
    if (eff == BM_PGM_AUTO) {
        if (any_priv) {
            eff = BM_PGM_GPU;
        } else {
            eff = pgm_tree_auto_mode(shared_u32_ro(parent), params->batch,
                                     params->n_nodes, params->n_states);
            if (eff == BM_PGM_GPU && params->batch >= 16u) {
                eff = BM_PGM_HETERO;
            }
        }
    }

    if (eff == BM_PGM_CPU) {
        return bm_cpu_pgm_tree_exact_f32(
            shared_u32_ro(parent), shared_f32_ro(unary),
            shared_f32_ro(pairwise), do_sum ? shared_f32_rw(node_marg_out) : NULL,
            (do_sum && edge_marg_out.buf != NULL) ? shared_f32_rw(edge_marg_out)
                                                  : NULL,
            do_sum ? shared_f32_rw(log_z_out) : NULL,
            do_max ? shared_u32_rw(map_states_out) : NULL,
            do_max ? shared_f32_rw(map_energy_out) : NULL, params, info);
    }

    const uint32_t B = params->batch, N = params->n_nodes, K = params->n_states;
    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.75;
    if (eff == BM_PGM_HETERO) {
        key = pgm_shape_key(HOP_TREE, B, N, K, (uint64_t)params->kind);
        double frac =
            hetero_choose_frac(ctx, HOP_TREE, key, init_frac, &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_pgm_tree_exact_f32(
                shared_u32_ro(parent), shared_f32_ro(unary),
                shared_f32_ro(pairwise),
                do_sum ? shared_f32_rw(node_marg_out) : NULL,
                (do_sum && edge_marg_out.buf != NULL)
                    ? shared_f32_rw(edge_marg_out)
                    : NULL,
                do_sum ? shared_f32_rw(log_z_out) : NULL,
                do_max ? shared_u32_rw(map_states_out) : NULL,
                do_max ? shared_f32_rw(map_energy_out) : NULL, params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_TREE, key, 0u, B, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            pgm_out_stride outs[5] = {
                {do_sum ? node_marg_out : null_buf, (uint64_t)N * K * 4ull},
                {(do_sum && edge_marg_out.buf != NULL) ? edge_marg_out
                                                       : null_buf,
                 (uint64_t)N * K * K * 4ull},
                {do_sum ? log_z_out : null_buf, 4ull},
                {do_max ? map_states_out : null_buf, (uint64_t)N * 4ull},
                {do_max ? map_energy_out : null_buf, 4ull},
            };
            uint32_t s =
                choose_aligned_split_multi(B, frac, outs, 5u, null_buf, NULL, 0u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmPgmScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = tree_encode_core(ctx, cb, sc, parent, unary, pairwise, node_marg_out,
                          edge_marg_out, log_z_out, map_states_out,
                          map_energy_out, null_buf, params, 0u, split,
                          info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_pgm_cpu_tree_exact_range(
            shared_u32_ro(parent), shared_f32_ro(unary),
            shared_f32_ro(pairwise),
            do_sum ? shared_f32_rw(node_marg_out) : NULL,
            (do_sum && edge_marg_out.buf != NULL) ? shared_f32_rw(edge_marg_out)
                                                  : NULL,
            do_sum ? shared_f32_rw(log_z_out) : NULL,
            do_max ? shared_u32_rw(map_states_out) : NULL,
            do_max ? shared_f32_rw(map_energy_out) : NULL, params, split, B,
            info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > PGM_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    PgmStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_PGM_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_TREE, key, split, B - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = 2u;
        info->counts[0] = B;
        info->counts[1] = N;
        info->counts[2] = K;
        info->total_value = (double)hs.total + ctot;
        info->aux_value = (double)hs.aux + caux;
        info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css,
                                         do_sum ? (size_t)B * N * K : B);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 2 GPU & HETERO: Single-CB Parallel Damped Log-Domain LBP
// ===========================================================================

static bm_status validate_lbp_bufs(
    bm_gpu_pgm *ctx, bm_pgm_buf row_ptr, bm_pgm_buf col_idx, bm_pgm_buf rev_idx,
    bm_pgm_buf edge_id, bm_pgm_buf unary, bm_pgm_buf pairwise,
    bm_pgm_buf node_belief, bm_pgm_buf edge_belief, bm_pgm_buf map_states,
    bm_pgm_buf bethe_fe, bm_pgm_buf iters_out, bm_pgm_buf summary,
    const bm_pgm_lbp_params *params, int *any_priv_out)
{
    bm_status st = bm_pgm_lbp_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, N = params->n_nodes, E = params->n_edges,
                   K = params->n_states;
    const size_t sz_rp = (size_t)((N + 1u) * sizeof(uint32_t));
    const size_t sz_e2 = (size_t)(2u * E * sizeof(uint32_t));
    const size_t sz_u = (size_t)(B * N * K * sizeof(float));
    const size_t sz_pw = (size_t)(B * E * K * K * sizeof(float));
    const size_t sz_ms = (size_t)(B * N * sizeof(uint32_t));
    const size_t sz_b = (size_t)(B * sizeof(float));
    const size_t sz_bu = (size_t)(B * sizeof(uint32_t));

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)row_ptr.buf, row_ptr.off,
                     sz_rp) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)unary.buf, unary.off,
                     sz_u) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)node_belief.buf,
                     node_belief.off, sz_u)) {
        return BM_ERR_ARG;
    }
    if (E > 0u) {
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)col_idx.buf,
                         col_idx.off, sz_e2) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)rev_idx.buf,
                         rev_idx.off, sz_e2) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)edge_id.buf,
                         edge_id.off, sz_e2) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)pairwise.buf,
                         pairwise.off, sz_pw)) {
            return BM_ERR_ARG;
        }
        if (edge_belief.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)edge_belief.buf,
                         edge_belief.off, sz_pw)) {
            return BM_ERR_ARG;
        }
    }
    if (map_states.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)map_states.buf,
                     map_states.off, sz_ms)) {
        return BM_ERR_ARG;
    }
    if (bethe_fe.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)bethe_fe.buf,
                     bethe_fe.off, sz_b)) {
        return BM_ERR_ARG;
    }
    if (iters_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)iters_out.buf,
                     iters_out.off, sz_bu)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     PGM_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    pgm_mtl_range ins[6] = {
        {(__bridge id<MTLBuffer>)row_ptr.buf, row_ptr.off, sz_rp},
        {E > 0u ? (__bridge id<MTLBuffer>)col_idx.buf : nil, col_idx.off, sz_e2},
        {E > 0u ? (__bridge id<MTLBuffer>)rev_idx.buf : nil, rev_idx.off, sz_e2},
        {E > 0u ? (__bridge id<MTLBuffer>)edge_id.buf : nil, edge_id.off, sz_e2},
        {(__bridge id<MTLBuffer>)unary.buf, unary.off, sz_u},
        {E > 0u ? (__bridge id<MTLBuffer>)pairwise.buf : nil, pairwise.off,
         sz_pw},
    };
    pgm_mtl_range outs[6] = {
        {(__bridge id<MTLBuffer>)node_belief.buf, node_belief.off, sz_u},
        {(E > 0u && edge_belief.buf != NULL)
             ? (__bridge id<MTLBuffer>)edge_belief.buf
             : nil,
         edge_belief.off, sz_pw},
        {(__bridge id<MTLBuffer>)map_states.buf, map_states.off, sz_ms},
        {(__bridge id<MTLBuffer>)bethe_fe.buf, bethe_fe.off, sz_b},
        {(__bridge id<MTLBuffer>)iters_out.buf, iters_out.off, sz_bu},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, PGM_SUM_BYTES},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 6u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = 0;
        for (size_t i = 0u; i < 6u; i++) {
            if (is_private_buf(ins[i].buf)) priv = 1;
            if (is_private_buf(outs[i].buf)) priv = 1;
        }
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status lbp_encode_core(
    bm_gpu_pgm *ctx, id<MTLCommandBuffer> cb, BmPgmScratch *sc,
    bm_pgm_buf row_ptr, bm_pgm_buf col_idx, bm_pgm_buf rev_idx,
    bm_pgm_buf edge_id, bm_pgm_buf unary, bm_pgm_buf pairwise,
    bm_pgm_buf node_belief, bm_pgm_buf edge_belief, bm_pgm_buf map_states,
    bm_pgm_buf bethe_fe, bm_pgm_buf iters_out, bm_pgm_buf summary,
    const bm_pgm_lbp_params *params, uint32_t b0, uint32_t b1)
{
    if (b0 >= b1) return BM_OK;
    if (!pso_fits_sg32(ctx->cache, K_LBP_VALIDATE, 32u) ||
        !pso_fits_sg32(ctx->cache, K_LBP_BATCH, 256u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t nb = b1 - b0;
    const uint32_t N = params->n_nodes, E = params->n_edges, K = params->n_states;
    const uint64_t msg_bytes =
        (uint64_t)nb * (4ull * E + N) * K * sizeof(float);
    if (msg_bytes > UINT32_MAX) return BM_ERR_MEMORY;

    pgm_need need;
    memset(&need, 0, sizeof need);
    const size_t e_sz = (size_t)(E > 0u ? E : 1u) * sizeof(uint32_t);
    need.priv[SC_0] = e_sz;                           // edge_u
    need.priv[SC_1] = e_sz;                           // edge_v
    need.priv[SC_2] = e_sz;                           // edge_hf
    need.priv[SC_3] = e_sz;                           // tmp_ecnt
    need.priv[SC_4] = (size_t)N * sizeof(uint32_t);   // tmp_seen
    need.priv[SC_5] = (size_t)(msg_bytes > 64u ? msg_bytes : 64u);
    need.priv[SC_6] = (size_t)nb * 5u * sizeof(float);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(PgmStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t stat_words = (uint32_t)(sizeof(PgmStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&stat_words length:sizeof stat_words atIndex:1];
    [enc dispatchThreads:MTLSizeMake(stat_words, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(stat_words, 1, 1)];

    PgmLbpP lp;
    memset(&lp, 0, sizeof lp);
    lp.b0 = b0;
    lp.b1 = b1;
    lp.N = N;
    lp.E = E;
    lp.K = K;
    lp.kind = (uint32_t)params->kind;
    lp.max_iters = params->max_iters == 0u ? 50u : params->max_iters;
    lp.has_eb = (edge_belief.buf != NULL && E > 0u) ? 1u : 0u;
    lp.has_ms = map_states.buf != NULL ? 1u : 0u;
    lp.has_fe = bethe_fe.buf != NULL ? 1u : 0u;
    lp.has_it = iters_out.buf != NULL ? 1u : 0u;
    lp.has_sum = summary.buf != NULL ? 1u : 0u;
    lp.damping = params->damping;
    lp.tol = params->tol == 0.0f ? 1e-5f : params->tol;

    [enc setComputePipelineState:ctx->cache->pso[K_LBP_VALIDATE]];
    bind_buf_or_dummy(enc, row_ptr, dummy, 0);
    bind_buf_or_dummy(enc, col_idx, dummy, 1);
    bind_buf_or_dummy(enc, rev_idx, dummy, 2);
    bind_buf_or_dummy(enc, edge_id, dummy, 3);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:6];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:7];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:8];
    [enc setBuffer:st_buf offset:0u atIndex:9];
    [enc setBytes:&lp length:sizeof lp atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ctx->cache->pso[K_LBP_BATCH]];
    bind_buf_or_dummy(enc, row_ptr, dummy, 0);
    bind_buf_or_dummy(enc, col_idx, dummy, 1);
    bind_buf_or_dummy(enc, rev_idx, dummy, 2);
    bind_buf_or_dummy(enc, edge_id, dummy, 3);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:6];
    bind_buf_or_dummy(enc, unary, dummy, 7);
    bind_buf_or_dummy(enc, pairwise, dummy, 8);
    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:9];
    bind_buf_or_dummy(enc, node_belief, dummy, 10);
    bind_buf_or_dummy(enc, edge_belief, dummy, 11);
    bind_buf_or_dummy(enc, map_states, dummy, 12);
    bind_buf_or_dummy(enc, bethe_fe, dummy, 13);
    bind_buf_or_dummy(enc, iters_out, dummy, 14);
    [enc setBuffer:st_buf offset:0u atIndex:15];
    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:16];
    [enc setBytes:&lp length:sizeof lp atIndex:17];
    [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
    [enc setBuffer:st_buf offset:0u atIndex:1];
    [enc setBytes:&nb length:sizeof nb atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (summary.buf != NULL) {
        uint32_t hs = 1u;
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&hs length:sizeof hs atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_pgm_lbp_f32_encode(
    bm_gpu_pgm *ctx, void *cb, bm_pgm_buf row_ptr, bm_pgm_buf col_idx,
    bm_pgm_buf rev_idx, bm_pgm_buf edge_id, bm_pgm_buf unary,
    bm_pgm_buf pairwise, bm_pgm_buf node_belief_out, bm_pgm_buf edge_belief_out,
    bm_pgm_buf map_states_out, bm_pgm_buf bethe_fe_out, bm_pgm_buf iters_out,
    bm_pgm_buf summary, const bm_pgm_lbp_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    bm_status st = validate_lbp_bufs(
        ctx, row_ptr, col_idx, rev_idx, edge_id, unary, pairwise,
        node_belief_out, edge_belief_out, map_states_out, bethe_fe_out,
        iters_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmPgmScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = lbp_encode_core(ctx, mcb, sc, row_ptr, col_idx, rev_idx, edge_id,
                         unary, pairwise, node_belief_out, edge_belief_out,
                         map_states_out, bethe_fe_out, iters_out, summary,
                         params, 0u, params->batch);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

// Loopy BP: one threadgroup per batch item, and inside it only 256/W
// sub-groups of W lanes share the nodes, so a single hub node serializes on
// one sub-group while the rest idle - the GPU cost tracks the maximum degree,
// not the edge count.  The CPU engine is batch-parallel and degree-uniform.
// Measured on the shared-buffer path (N 256..65536, K 2/8/32, batch 1/16,
// chain / grid / torus / random tree / star / spider degree sweeps):
//   CPU ~= iters * batch * E * cpu_edge_ns(K) / min(batch, cores)
//   GPU ~= gpu_fixed_ns + iters * (E * gpu_edge_ns(K) + maxdeg * gpu_deg_ns(K))
static double pgm_lbp_cpu_edge_ns(uint32_t K)
{
    if (K <= 2u) return 85.0;
    if (K <= 4u) return 110.0;
    if (K <= 8u) return 130.0;
    if (K <= 16u) return 350.0;
    if (K <= 32u) return 678.0;
    return 1400.0;
}

static double pgm_lbp_gpu_edge_ns(uint32_t K)
{
    if (K <= 2u) return 30.0;
    if (K <= 4u) return 65.0;
    if (K <= 8u) return 90.0;
    if (K <= 16u) return 250.0;
    if (K <= 32u) return 1100.0;
    return 2200.0;
}

static double pgm_lbp_gpu_deg_ns(uint32_t K)
{
    if (K <= 2u) return 400.0;
    if (K <= 4u) return 700.0;
    if (K <= 8u) return 1800.0;
    if (K <= 16u) return 4000.0;
    if (K <= 32u) return 15000.0;
    return 30000.0;
}

static uint32_t pgm_max_degree(const uint32_t *row_ptr, uint32_t N)
{
    uint32_t md = 0u;
    for (uint32_t i = 0u; i < N; i++) {
        const uint32_t d = row_ptr[i + 1u] - row_ptr[i];
        if (d > md) md = d;
    }
    return md;
}

static bm_pgm_mode pgm_lbp_auto_mode(const uint32_t *row_ptr, uint32_t B,
                                     uint32_t N, uint32_t E, uint32_t K,
                                     uint32_t iters)
{
    if (E == 0u) return BM_PGM_CPU;
    const double cores = 5.8;
    const double bw = (double)(B < (uint32_t)cores ? B : (uint32_t)cores);
    const double it = (double)(iters == 0u ? 50u : iters);
    const double cpu_ns = it * (double)B * (double)E *
                          pgm_lbp_cpu_edge_ns(K) / bw;
    const uint32_t md = pgm_max_degree(row_ptr, N);
    const double gpu_ns = 1800000.0 +
                          it * ((double)E * pgm_lbp_gpu_edge_ns(K) +
                                (double)md * pgm_lbp_gpu_deg_ns(K));
    // A single item on a small graph is a few milliseconds on either engine, and
    // the fit's error there is wider than the gap it would be deciding: measured
    // on a 256-node grid at K=8 the CPU verdict cost 16% (CPU 3.34 ms against GPU
    // 2.76), while every hub shape at the same size wins on the CPU by 2.9x-9.5x
    // and is unaffected.  So for N <= 512 and one item, hand over only when the
    // CPU wins by 1.4x; below that the call keeps the route it had.
    if (N <= 512u && B == 1u && gpu_ns < 1.4 * cpu_ns) return BM_PGM_GPU;
    return gpu_ns < cpu_ns ? BM_PGM_GPU : BM_PGM_CPU;
}

bm_status bm_gpu_pgm_lbp_f32(bm_gpu_pgm *ctx, bm_pgm_buf row_ptr,
                             bm_pgm_buf col_idx, bm_pgm_buf rev_idx,
                             bm_pgm_buf edge_id, bm_pgm_buf unary,
                             bm_pgm_buf pairwise, bm_pgm_buf node_belief_out,
                             bm_pgm_buf edge_belief_out,
                             bm_pgm_buf map_states_out, bm_pgm_buf bethe_fe_out,
                             bm_pgm_buf iters_out,
                             const bm_pgm_lbp_params *params,
                             bm_pgm_info *info)
{
    int any_priv = 0;
    bm_pgm_buf null_buf = {NULL, 0u};
    bm_status st = validate_lbp_bufs(
        ctx, row_ptr, col_idx, rev_idx, edge_id, unary, pairwise,
        node_belief_out, edge_belief_out, map_states_out, bethe_fe_out,
        iters_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_PGM_CPU || ctx->mode == BM_PGM_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t B = params->batch, N = params->n_nodes, E = params->n_edges,
                   K = params->n_states;
    bm_pgm_mode eff = ctx->mode;
    if (eff == BM_PGM_AUTO) {
        if (any_priv) {
            eff = BM_PGM_GPU;
        } else {
            eff = pgm_lbp_auto_mode(shared_u32_ro(row_ptr), B, N, E, K,
                                    params->max_iters);
            if (eff == BM_PGM_GPU && B >= 16u) {
                eff = BM_PGM_HETERO;
            }
        }
    }

    if (eff == BM_PGM_CPU) {
        return bm_cpu_pgm_lbp_f32(
            shared_u32_ro(row_ptr), E > 0u ? shared_u32_ro(col_idx) : NULL,
            E > 0u ? shared_u32_ro(rev_idx) : NULL,
            E > 0u ? shared_u32_ro(edge_id) : NULL, shared_f32_ro(unary),
            E > 0u ? shared_f32_ro(pairwise) : NULL,
            shared_f32_rw(node_belief_out),
            E > 0u ? shared_f32_rw(edge_belief_out) : NULL,
            shared_u32_rw(map_states_out), shared_f32_rw(bethe_fe_out),
            shared_u32_rw(iters_out), params, info);
    }

    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.80;
    if (eff == BM_PGM_HETERO) {
        key = pgm_shape_key(HOP_LBP, B, N, E, K);
        double frac =
            hetero_choose_frac(ctx, HOP_LBP, key, init_frac, &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_pgm_lbp_f32(
                shared_u32_ro(row_ptr), E > 0u ? shared_u32_ro(col_idx) : NULL,
                E > 0u ? shared_u32_ro(rev_idx) : NULL,
                E > 0u ? shared_u32_ro(edge_id) : NULL, shared_f32_ro(unary),
                E > 0u ? shared_f32_ro(pairwise) : NULL,
                shared_f32_rw(node_belief_out),
                E > 0u ? shared_f32_rw(edge_belief_out) : NULL,
                shared_u32_rw(map_states_out), shared_f32_rw(bethe_fe_out),
                shared_u32_rw(iters_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_LBP, key, 0u, B, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            pgm_out_stride outs[5] = {
                {node_belief_out, (uint64_t)N * K * 4ull},
                {E > 0u ? edge_belief_out : null_buf, (uint64_t)E * K * K * 4ull},
                {map_states_out, (uint64_t)N * 4ull},
                {bethe_fe_out, 4ull},
                {iters_out, 4ull},
            };
            uint32_t s =
                choose_aligned_split_multi(B, frac, outs, 5u, null_buf, NULL, 0u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmPgmScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = lbp_encode_core(ctx, cb, sc, row_ptr, col_idx, rev_idx, edge_id, unary,
                         pairwise, node_belief_out, edge_belief_out,
                         map_states_out, bethe_fe_out, iters_out, null_buf,
                         params, 0u, split);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    uint32_t c_mit = 0u, c_conv = 0u;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_pgm_cpu_lbp_range(
            shared_u32_ro(row_ptr), E > 0u ? shared_u32_ro(col_idx) : NULL,
            E > 0u ? shared_u32_ro(rev_idx) : NULL,
            E > 0u ? shared_u32_ro(edge_id) : NULL, shared_f32_ro(unary),
            E > 0u ? shared_f32_ro(pairwise) : NULL,
            shared_f32_rw(node_belief_out),
            E > 0u ? shared_f32_rw(edge_belief_out) : NULL,
            shared_u32_rw(map_states_out), shared_f32_rw(bethe_fe_out),
            shared_u32_rw(iters_out), params, split, B, &c_mit, &c_conv, &ctot,
            &caux, &csc, &css, &cpk);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > PGM_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    PgmStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_PGM_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_LBP, key, split, B - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = hs.max_iters > c_mit ? hs.max_iters : c_mit;
        info->counts[0] = B;
        info->counts[1] = hs.counts[1] + c_conv;
        info->counts[2] = N;
        info->counts[3] = E;
        info->total_value = (double)hs.total + ctot;
        info->aux_value = (double)hs.aux + caux;
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, (size_t)B * N * K);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 3 GPU & HETERO: Single-CB Parallel Edge-Colored TRW-S / MPLP MAP
// ===========================================================================

static bm_status validate_trw_bufs(
    bm_gpu_pgm *ctx, bm_pgm_buf row_ptr, bm_pgm_buf col_idx, bm_pgm_buf rev_idx,
    bm_pgm_buf edge_id, bm_pgm_buf unary, bm_pgm_buf pairwise, bm_pgm_buf rho,
    bm_pgm_buf map_states, bm_pgm_buf dual_bound, bm_pgm_buf primal_score,
    bm_pgm_buf gap_out, bm_pgm_buf iters_out, bm_pgm_buf summary,
    const bm_pgm_trw_params *params, int *any_priv_out)
{
    bm_status st = bm_pgm_trw_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, N = params->n_nodes, E = params->n_edges,
                   K = params->n_states;
    const size_t sz_rp = (size_t)((N + 1u) * sizeof(uint32_t));
    const size_t sz_e2 = (size_t)(2u * E * sizeof(uint32_t));
    const size_t sz_u = (size_t)(B * N * K * sizeof(float));
    const size_t sz_pw = (size_t)(B * E * K * K * sizeof(float));
    const size_t sz_rho = (size_t)(E * sizeof(float));
    const size_t sz_ms = (size_t)(B * N * sizeof(uint32_t));
    const size_t sz_b = (size_t)(B * sizeof(float));
    const size_t sz_bu = (size_t)(B * sizeof(uint32_t));

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)row_ptr.buf, row_ptr.off,
                     sz_rp) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)unary.buf, unary.off,
                     sz_u) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)map_states.buf,
                     map_states.off, sz_ms) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)dual_bound.buf,
                     dual_bound.off, sz_b) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)primal_score.buf,
                     primal_score.off, sz_b)) {
        return BM_ERR_ARG;
    }
    if (E > 0u) {
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)col_idx.buf,
                         col_idx.off, sz_e2) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)rev_idx.buf,
                         rev_idx.off, sz_e2) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)edge_id.buf,
                         edge_id.off, sz_e2) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)pairwise.buf,
                         pairwise.off, sz_pw)) {
            return BM_ERR_ARG;
        }
        if (rho.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)rho.buf, rho.off,
                         sz_rho)) {
            return BM_ERR_ARG;
        }
    }
    if (gap_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)gap_out.buf, gap_out.off,
                     sz_b)) {
        return BM_ERR_ARG;
    }
    if (iters_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)iters_out.buf,
                     iters_out.off, sz_bu)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     PGM_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    pgm_mtl_range ins[7] = {
        {(__bridge id<MTLBuffer>)row_ptr.buf, row_ptr.off, sz_rp},
        {E > 0u ? (__bridge id<MTLBuffer>)col_idx.buf : nil, col_idx.off, sz_e2},
        {E > 0u ? (__bridge id<MTLBuffer>)rev_idx.buf : nil, rev_idx.off, sz_e2},
        {E > 0u ? (__bridge id<MTLBuffer>)edge_id.buf : nil, edge_id.off, sz_e2},
        {(__bridge id<MTLBuffer>)unary.buf, unary.off, sz_u},
        {E > 0u ? (__bridge id<MTLBuffer>)pairwise.buf : nil, pairwise.off,
         sz_pw},
        {(E > 0u && rho.buf != NULL) ? (__bridge id<MTLBuffer>)rho.buf : nil,
         rho.off, sz_rho},
    };
    pgm_mtl_range outs[6] = {
        {(__bridge id<MTLBuffer>)map_states.buf, map_states.off, sz_ms},
        {(__bridge id<MTLBuffer>)dual_bound.buf, dual_bound.off, sz_b},
        {(__bridge id<MTLBuffer>)primal_score.buf, primal_score.off, sz_b},
        {(__bridge id<MTLBuffer>)gap_out.buf, gap_out.off, sz_b},
        {(__bridge id<MTLBuffer>)iters_out.buf, iters_out.off, sz_bu},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, PGM_SUM_BYTES},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 7u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = 0;
        for (size_t i = 0u; i < 7u; i++) {
            if (is_private_buf(ins[i].buf)) priv = 1;
        }
        for (size_t i = 0u; i < 6u; i++) {
            if (is_private_buf(outs[i].buf)) priv = 1;
        }
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status trw_encode_core(
    bm_gpu_pgm *ctx, id<MTLCommandBuffer> cb, BmPgmScratch *sc,
    bm_pgm_buf row_ptr, bm_pgm_buf col_idx, bm_pgm_buf rev_idx,
    bm_pgm_buf edge_id, bm_pgm_buf unary, bm_pgm_buf pairwise, bm_pgm_buf rho,
    bm_pgm_buf map_states, bm_pgm_buf dual_bound, bm_pgm_buf primal_score,
    bm_pgm_buf gap_out, bm_pgm_buf iters_out, bm_pgm_buf summary,
    const bm_pgm_trw_params *params, uint32_t b0, uint32_t b1)
{
    if (b0 >= b1) return BM_OK;
    if (!pso_fits_sg32(ctx->cache, K_TRW_SETUP, 32u) ||
        !pso_fits_sg32(ctx->cache, K_TRW_BATCH, 256u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t nb = b1 - b0;
    const uint32_t N = params->n_nodes, E = params->n_edges, K = params->n_states;
    const uint64_t ws_bytes =
        (uint64_t)nb * ((uint64_t)N + 2ull * E) * K * sizeof(float);
    const uint64_t cap = 2ull * N + 4ull;
    const uint64_t tmp_u =
        (uint64_t)N * 2ull + (uint64_t)(E > 0u ? E : 1u) * 2ull + 2ull * cap;
    if (ws_bytes > UINT32_MAX || tmp_u * sizeof(uint32_t) > UINT32_MAX) {
        return BM_ERR_MEMORY;
    }

    pgm_need need;
    memset(&need, 0, sizeof need);
    const size_t e_sz = (size_t)(E > 0u ? E : 1u) * sizeof(uint32_t);
    need.priv[SC_0] = e_sz;                               // edge_u
    need.priv[SC_1] = e_sz;                               // edge_v
    need.priv[SC_2] = (size_t)(2u * N + 4u) * sizeof(uint32_t); // ec_ptr
    need.priv[SC_3] = e_sz;                               // ec_edges
    need.priv[SC_4] = (size_t)(N + 2u) * sizeof(uint32_t); // vc_ptr
    need.priv[SC_5] = (size_t)N * sizeof(uint32_t);       // vc_nodes
    need.priv[SC_6] = (size_t)(tmp_u * sizeof(uint32_t)); // tmp
    need.priv[SC_7] = (size_t)(ws_bytes > 64u ? ws_bytes : 64u); // ws_buf
    need.priv[SC_8] = (size_t)nb * 5u * sizeof(float);    // batch_met
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(PgmStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t stat_words = (uint32_t)(sizeof(PgmStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&stat_words length:sizeof stat_words atIndex:1];
    [enc dispatchThreads:MTLSizeMake(stat_words, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(stat_words, 1, 1)];

    PgmTrwP tp;
    memset(&tp, 0, sizeof tp);
    tp.b0 = b0;
    tp.b1 = b1;
    tp.N = N;
    tp.E = E;
    tp.K = K;
    tp.max_iters = params->max_iters == 0u ? 50u : params->max_iters;
    tp.has_rho = (rho.buf != NULL && E > 0u) ? 1u : 0u;
    tp.has_gap = gap_out.buf != NULL ? 1u : 0u;
    tp.has_it = iters_out.buf != NULL ? 1u : 0u;
    tp.has_sum = summary.buf != NULL ? 1u : 0u;
    tp.default_rho = params->default_rho == 0.0f ? 0.5f : params->default_rho;
    tp.tol = params->tol == 0.0f ? 1e-5f : params->tol;

    [enc setComputePipelineState:ctx->cache->pso[K_TRW_SETUP]];
    bind_buf_or_dummy(enc, row_ptr, dummy, 0);
    bind_buf_or_dummy(enc, col_idx, dummy, 1);
    bind_buf_or_dummy(enc, rev_idx, dummy, 2);
    bind_buf_or_dummy(enc, edge_id, dummy, 3);
    bind_buf_or_dummy(enc, rho, dummy, 4);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:6];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:7];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:8];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:9];
    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:10];
    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:11];
    [enc setBuffer:st_buf offset:0u atIndex:12];
    [enc setBytes:&tp length:sizeof tp atIndex:13];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    [enc setComputePipelineState:ctx->cache->pso[K_TRW_BATCH]];
    bind_buf_or_dummy(enc, row_ptr, dummy, 0);
    bind_buf_or_dummy(enc, col_idx, dummy, 1);
    bind_buf_or_dummy(enc, edge_id, dummy, 2);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:6];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:7];
    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:8];
    bind_buf_or_dummy(enc, unary, dummy, 9);
    bind_buf_or_dummy(enc, pairwise, dummy, 10);
    bind_buf_or_dummy(enc, rho, dummy, 11);
    [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:12];
    bind_buf_or_dummy(enc, map_states, dummy, 13);
    bind_buf_or_dummy(enc, dual_bound, dummy, 14);
    bind_buf_or_dummy(enc, primal_score, dummy, 15);
    bind_buf_or_dummy(enc, gap_out, dummy, 16);
    bind_buf_or_dummy(enc, iters_out, dummy, 17);
    [enc setBuffer:st_buf offset:0u atIndex:18];
    [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:19];
    [enc setBytes:&tp length:sizeof tp atIndex:20];
    [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
    [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:0];
    [enc setBuffer:st_buf offset:0u atIndex:1];
    [enc setBytes:&nb length:sizeof nb atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (summary.buf != NULL) {
        uint32_t hs = 1u;
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&hs length:sizeof hs atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_pgm_trw_map_f32_encode(
    bm_gpu_pgm *ctx, void *cb, bm_pgm_buf row_ptr, bm_pgm_buf col_idx,
    bm_pgm_buf rev_idx, bm_pgm_buf edge_id, bm_pgm_buf unary,
    bm_pgm_buf pairwise, bm_pgm_buf rho, bm_pgm_buf map_states_out,
    bm_pgm_buf dual_bound_out, bm_pgm_buf primal_score_out, bm_pgm_buf gap_out,
    bm_pgm_buf iters_out, bm_pgm_buf summary, const bm_pgm_trw_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    bm_status st = validate_trw_bufs(
        ctx, row_ptr, col_idx, rev_idx, edge_id, unary, pairwise, rho,
        map_states_out, dual_bound_out, primal_score_out, gap_out, iters_out,
        summary, params, NULL);
    if (st != BM_OK) return st;

    BmPgmScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = trw_encode_core(ctx, mcb, sc, row_ptr, col_idx, rev_idx, edge_id,
                         unary, pairwise, rho, map_states_out, dual_bound_out,
                         primal_score_out, gap_out, iters_out, summary, params,
                         0u, params->batch);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_pgm_trw_map_f32(bm_gpu_pgm *ctx, bm_pgm_buf row_ptr,
                                 bm_pgm_buf col_idx, bm_pgm_buf rev_idx,
                                 bm_pgm_buf edge_id, bm_pgm_buf unary,
                                 bm_pgm_buf pairwise, bm_pgm_buf rho,
                                 bm_pgm_buf map_states_out,
                                 bm_pgm_buf dual_bound_out,
                                 bm_pgm_buf primal_score_out,
                                 bm_pgm_buf gap_out, bm_pgm_buf iters_out,
                                 const bm_pgm_trw_params *params,
                                 bm_pgm_info *info)
{
    int any_priv = 0;
    bm_pgm_buf null_buf = {NULL, 0u};
    bm_status st = validate_trw_bufs(
        ctx, row_ptr, col_idx, rev_idx, edge_id, unary, pairwise, rho,
        map_states_out, dual_bound_out, primal_score_out, gap_out, iters_out,
        null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_PGM_CPU || ctx->mode == BM_PGM_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t B = params->batch, N = params->n_nodes, E = params->n_edges,
                   K = params->n_states;
    bm_pgm_mode eff = ctx->mode;
    if (eff == BM_PGM_AUTO) {
        eff = any_priv ? BM_PGM_GPU
                       : (B >= 16u ? BM_PGM_HETERO : BM_PGM_GPU);
    }

    if (eff == BM_PGM_CPU) {
        return bm_cpu_pgm_trw_map_f32(
            shared_u32_ro(row_ptr), E > 0u ? shared_u32_ro(col_idx) : NULL,
            E > 0u ? shared_u32_ro(rev_idx) : NULL,
            E > 0u ? shared_u32_ro(edge_id) : NULL, shared_f32_ro(unary),
            E > 0u ? shared_f32_ro(pairwise) : NULL,
            E > 0u ? shared_f32_ro(rho) : NULL, shared_u32_rw(map_states_out),
            shared_f32_rw(dual_bound_out), shared_f32_rw(primal_score_out),
            shared_f32_rw(gap_out), shared_u32_rw(iters_out), params, info);
    }

    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.80;
    if (eff == BM_PGM_HETERO) {
        key = pgm_shape_key(HOP_TRW, B, N, E, K);
        double frac =
            hetero_choose_frac(ctx, HOP_TRW, key, init_frac, &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_pgm_trw_map_f32(
                shared_u32_ro(row_ptr), E > 0u ? shared_u32_ro(col_idx) : NULL,
                E > 0u ? shared_u32_ro(rev_idx) : NULL,
                E > 0u ? shared_u32_ro(edge_id) : NULL, shared_f32_ro(unary),
                E > 0u ? shared_f32_ro(pairwise) : NULL,
                E > 0u ? shared_f32_ro(rho) : NULL,
                shared_u32_rw(map_states_out), shared_f32_rw(dual_bound_out),
                shared_f32_rw(primal_score_out), shared_f32_rw(gap_out),
                shared_u32_rw(iters_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_TRW, key, 0u, B, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            pgm_out_stride outs[5] = {
                {map_states_out, (uint64_t)N * 4ull},
                {dual_bound_out, 4ull},
                {primal_score_out, 4ull},
                {gap_out, 4ull},
                {iters_out, 4ull},
            };
            uint32_t s =
                choose_aligned_split_multi(B, frac, outs, 5u, null_buf, NULL, 0u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmPgmScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = trw_encode_core(ctx, cb, sc, row_ptr, col_idx, rev_idx, edge_id, unary,
                         pairwise, rho, map_states_out, dual_bound_out,
                         primal_score_out, gap_out, iters_out, null_buf, params,
                         0u, split);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    uint32_t c_mit = 0u, c_tight = 0u;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_pgm_cpu_trw_map_range(
            shared_u32_ro(row_ptr), E > 0u ? shared_u32_ro(col_idx) : NULL,
            E > 0u ? shared_u32_ro(rev_idx) : NULL,
            E > 0u ? shared_u32_ro(edge_id) : NULL, shared_f32_ro(unary),
            E > 0u ? shared_f32_ro(pairwise) : NULL,
            E > 0u ? shared_f32_ro(rho) : NULL, shared_u32_rw(map_states_out),
            shared_f32_rw(dual_bound_out), shared_f32_rw(primal_score_out),
            shared_f32_rw(gap_out), shared_u32_rw(iters_out), params, split, B,
            &c_mit, &c_tight, &ctot, &caux, &csc, &css, &cpk);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > PGM_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    PgmStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_PGM_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_TRW, key, split, B - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = hs.max_iters > c_mit ? hs.max_iters : c_mit;
        info->counts[0] = B;
        info->counts[1] = hs.counts[1] + c_tight;
        info->counts[2] = N;
        info->counts[3] = E;
        info->total_value = (double)hs.total + ctot;
        info->aux_value = (double)hs.aux + caux;
        info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, B);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 4 GPU & HETERO: Batched Graphical Lasso (GLASSO BCD)
// ===========================================================================

static bm_status validate_glasso_bufs(bm_gpu_pgm *ctx, bm_pgm_buf S,
                                      bm_pgm_buf lambda_vec,
                                      bm_pgm_buf theta_out, bm_pgm_buf cov_out,
                                      bm_pgm_buf gap_out, bm_pgm_buf iters_out,
                                      bm_pgm_buf summary,
                                      const bm_pgm_glasso_params *params,
                                      int *any_priv_out)
{
    bm_status st = bm_pgm_glasso_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, P = params->dim;
    const size_t sz_m = (size_t)(B * P * P * sizeof(float));
    const size_t sz_b = (size_t)(B * sizeof(float));
    const size_t sz_bu = (size_t)(B * sizeof(uint32_t));

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)S.buf, S.off, sz_m) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)theta_out.buf,
                     theta_out.off, sz_m)) {
        return BM_ERR_ARG;
    }
    if (lambda_vec.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)lambda_vec.buf,
                     lambda_vec.off, sz_b)) {
        return BM_ERR_ARG;
    }
    if (cov_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)cov_out.buf, cov_out.off,
                     sz_m)) {
        return BM_ERR_ARG;
    }
    if (gap_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)gap_out.buf, gap_out.off,
                     sz_b)) {
        return BM_ERR_ARG;
    }
    if (iters_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)iters_out.buf,
                     iters_out.off, sz_bu)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     PGM_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    pgm_mtl_range ins[2] = {
        {(__bridge id<MTLBuffer>)S.buf, S.off, sz_m},
        {(__bridge id<MTLBuffer>)lambda_vec.buf, lambda_vec.off, sz_b},
    };
    pgm_mtl_range outs[5] = {
        {(__bridge id<MTLBuffer>)theta_out.buf, theta_out.off, sz_m},
        {(__bridge id<MTLBuffer>)cov_out.buf, cov_out.off, sz_m},
        {(__bridge id<MTLBuffer>)gap_out.buf, gap_out.off, sz_b},
        {(__bridge id<MTLBuffer>)iters_out.buf, iters_out.off, sz_bu},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, PGM_SUM_BYTES},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 2u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = 0;
        for (size_t i = 0u; i < 2u; i++) {
            if (is_private_buf(ins[i].buf)) priv = 1;
        }
        for (size_t i = 0u; i < 5u; i++) {
            if (is_private_buf(outs[i].buf)) priv = 1;
        }
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status glasso_encode_core(
    bm_gpu_pgm *ctx, id<MTLCommandBuffer> cb, BmPgmScratch *sc, bm_pgm_buf S,
    bm_pgm_buf lambda_vec, bm_pgm_buf theta_out, bm_pgm_buf cov_out,
    bm_pgm_buf gap_out, bm_pgm_buf iters_out, bm_pgm_buf summary,
    const bm_pgm_glasso_params *params, uint32_t b0, uint32_t b1,
    int need_metrics)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t P = params->dim;
    const int k_id = (P <= 32u) ? K_GLASSO_SRAM32
                                : ((P <= 64u) ? K_GLASSO_SRAM64 : K_GLASSO_L2);
    if (!pso_fits_sg32(ctx->cache, k_id, 32u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }

    const uint32_t nb = b1 - b0;
    const uint64_t mat_bytes = (uint64_t)nb * P * P * sizeof(float);
    if (mat_bytes > UINT32_MAX) return BM_ERR_MEMORY;

    pgm_need need;
    memset(&need, 0, sizeof need);
    if (k_id != K_GLASSO_SRAM32) need.priv[SC_0] = (size_t)mat_bytes; // Bmat_all
    if (k_id == K_GLASSO_L2) {
        need.priv[SC_1] = (size_t)mat_bytes; // L_all
        need.priv[SC_2] = (size_t)mat_bytes; // W_all
    }
    need.priv[SC_3] = (size_t)nb * 5u * sizeof(float); // batch_met
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(PgmStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t stat_words = (uint32_t)(sizeof(PgmStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&stat_words length:sizeof stat_words atIndex:1];
    [enc dispatchThreads:MTLSizeMake(stat_words, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(stat_words, 1, 1)];

    PgmGlassoP gp;
    memset(&gp, 0, sizeof gp);
    gp.b0 = b0;
    gp.b1 = b1;
    gp.P = P;
    gp.max_iters = params->max_iters == 0u ? 100u : params->max_iters;
    gp.has_lvec = lambda_vec.buf != NULL ? 1u : 0u;
    gp.has_cov = cov_out.buf != NULL ? 1u : 0u;
    gp.has_gap = gap_out.buf != NULL ? 1u : 0u;
    gp.has_it = iters_out.buf != NULL ? 1u : 0u;
    gp.has_sum = summary.buf != NULL ? 1u : 0u;
    gp.pad0 =
        (need_metrics || gap_out.buf != NULL || summary.buf != NULL) ? 1u : 0u;
    gp.lambda = params->lambda;
    gp.tol = params->tol == 0.0f ? 1e-5f : params->tol;

    [enc setComputePipelineState:ctx->cache->pso[k_id]];
    if (k_id == K_GLASSO_SRAM32) {
        size_t rs = ((P & 31u) == 0u) ? (size_t)(P + 1u) : (size_t)P;
        size_t sram_b = (2u * (size_t)P * rs * sizeof(float) + 15u) & ~(size_t)15u;
        bind_buf_or_dummy(enc, S, dummy, 0);
        bind_buf_or_dummy(enc, lambda_vec, dummy, 1);
        bind_buf_or_dummy(enc, theta_out, dummy, 2);
        bind_buf_or_dummy(enc, cov_out, dummy, 3);
        bind_buf_or_dummy(enc, gap_out, dummy, 4);
        bind_buf_or_dummy(enc, iters_out, dummy, 5);
        [enc setBuffer:st_buf offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:7];
        [enc setBytes:&gp length:sizeof gp atIndex:8];
        [enc setThreadgroupMemoryLength:sram_b atIndex:0];
    } else if (k_id == K_GLASSO_SRAM64) {
        size_t rs = ((P & 31u) == 0u) ? (size_t)(P + 1u) : (size_t)P;
        size_t sram_b = ((size_t)P * rs * sizeof(float) + 15u) & ~(size_t)15u;
        bind_buf_or_dummy(enc, S, dummy, 0);
        bind_buf_or_dummy(enc, lambda_vec, dummy, 1);
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
        bind_buf_or_dummy(enc, theta_out, dummy, 3);
        bind_buf_or_dummy(enc, cov_out, dummy, 4);
        bind_buf_or_dummy(enc, gap_out, dummy, 5);
        bind_buf_or_dummy(enc, iters_out, dummy, 6);
        [enc setBuffer:st_buf offset:0u atIndex:7];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:8];
        [enc setBytes:&gp length:sizeof gp atIndex:9];
        [enc setThreadgroupMemoryLength:sram_b atIndex:0];
    } else {
        bind_buf_or_dummy(enc, S, dummy, 0);
        bind_buf_or_dummy(enc, lambda_vec, dummy, 1);
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:4];
        bind_buf_or_dummy(enc, theta_out, dummy, 5);
        bind_buf_or_dummy(enc, cov_out, dummy, 6);
        bind_buf_or_dummy(enc, gap_out, dummy, 7);
        bind_buf_or_dummy(enc, iters_out, dummy, 8);
        [enc setBuffer:st_buf offset:0u atIndex:9];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:10];
        [enc setBytes:&gp length:sizeof gp atIndex:11];
    }
    [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (gp.pad0 != 0u || k_id == K_GLASSO_L2) {
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    if (summary.buf != NULL) {
        uint32_t hs = 1u;
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&hs length:sizeof hs atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_pgm_glasso_f32_encode(
    bm_gpu_pgm *ctx, void *cb, bm_pgm_buf S, bm_pgm_buf lambda_vec,
    bm_pgm_buf theta_out, bm_pgm_buf cov_out, bm_pgm_buf gap_out,
    bm_pgm_buf iters_out, bm_pgm_buf summary,
    const bm_pgm_glasso_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    bm_status st = validate_glasso_bufs(ctx, S, lambda_vec, theta_out, cov_out,
                                        gap_out, iters_out, summary, params,
                                        NULL);
    if (st != BM_OK) return st;

    BmPgmScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = glasso_encode_core(ctx, mcb, sc, S, lambda_vec, theta_out, cov_out,
                            gap_out, iters_out, summary, params, 0u,
                            params->batch, summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_pgm_glasso_f32(bm_gpu_pgm *ctx, bm_pgm_buf S,
                                bm_pgm_buf lambda_vec, bm_pgm_buf theta_out,
                                bm_pgm_buf cov_out, bm_pgm_buf gap_out,
                                bm_pgm_buf iters_out,
                                const bm_pgm_glasso_params *params,
                                bm_pgm_info *info)
{
    int any_priv = 0;
    bm_pgm_buf null_buf = {NULL, 0u};
    bm_status st = validate_glasso_bufs(ctx, S, lambda_vec, theta_out, cov_out,
                                        gap_out, iters_out, null_buf, params,
                                        &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_PGM_CPU || ctx->mode == BM_PGM_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t B = params->batch, P = params->dim;
    bm_pgm_mode eff = ctx->mode;
    if (eff == BM_PGM_AUTO) {
        eff = any_priv ? BM_PGM_GPU
                       : (B >= 16u ? BM_PGM_HETERO : BM_PGM_GPU);
    }

    if (eff == BM_PGM_CPU) {
        return bm_cpu_pgm_glasso_f32(
            shared_f32_ro(S), shared_f32_ro(lambda_vec),
            shared_f32_rw(theta_out), shared_f32_rw(cov_out),
            shared_f32_rw(gap_out), shared_u32_rw(iters_out), params, info);
    }

    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.50;
    if (eff == BM_PGM_HETERO) {
        key = pgm_shape_key(HOP_GLASSO, B, P, params->max_iters, 0ull);
        double frac = hetero_choose_frac(ctx, HOP_GLASSO, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_pgm_glasso_f32(
                shared_f32_ro(S), shared_f32_ro(lambda_vec),
                shared_f32_rw(theta_out), shared_f32_rw(cov_out),
                shared_f32_rw(gap_out), shared_u32_rw(iters_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_GLASSO, key, 0u, B, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            pgm_out_stride outs[4] = {
                {theta_out, (uint64_t)P * P * 4ull},
                {cov_out, (uint64_t)P * P * 4ull},
                {gap_out, 4ull},
                {iters_out, 4ull},
            };
            uint32_t s =
                choose_aligned_split_multi(B, frac, outs, 4u, null_buf, NULL, 0u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmPgmScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = glasso_encode_core(ctx, cb, sc, S, lambda_vec, theta_out, cov_out,
                            gap_out, iters_out, null_buf, params, 0u, split,
                            info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    uint32_t c_mit = 0u, c_diag = 0u;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_pgm_cpu_glasso_range(
            shared_f32_ro(S), shared_f32_ro(lambda_vec),
            shared_f32_rw(theta_out), shared_f32_rw(cov_out),
            shared_f32_rw(gap_out), shared_u32_rw(iters_out), params, split, B,
            info != NULL ? &c_mit : NULL, info != NULL ? &c_diag : NULL,
            info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > PGM_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    PgmStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_PGM_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_GLASSO, key, split, B - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = hs.max_iters > c_mit ? hs.max_iters : c_mit;
        info->counts[0] = B;
        info->counts[1] = hs.counts[1] + c_diag;
        info->counts[2] = P;
        info->total_value = (double)hs.total + ctot;
        info->aux_value = (double)hs.aux + caux;
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, (size_t)B * P * P);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 5 GPU & HETERO: Batched LDA Variational Inference (CAVI)
// ===========================================================================

static bm_status validate_cavi_bufs(
    bm_gpu_pgm *ctx, bm_pgm_buf doc_ptr, bm_pgm_buf word_ids,
    bm_pgm_buf word_counts, bm_pgm_buf alpha, bm_pgm_buf beta,
    bm_pgm_buf gamma_out, bm_pgm_buf phi_out, bm_pgm_buf elbo_out,
    bm_pgm_buf sstats_out, bm_pgm_buf iters_out, bm_pgm_buf summary,
    const bm_pgm_cavi_params *params, int *any_priv_out)
{
    bm_status st = bm_pgm_cavi_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, V = params->vocab_size,
                   nnz = params->nnz, K = params->n_topics;
    const size_t sz_dp = (size_t)((B + 1u) * sizeof(uint32_t));
    const size_t sz_wid = (size_t)(nnz * sizeof(uint32_t));
    const size_t sz_wc = (size_t)(nnz * sizeof(float));
    const size_t sz_a = (size_t)(K * sizeof(float));
    const size_t sz_beta = (size_t)(K * V * sizeof(float));
    const size_t sz_gam = (size_t)(B * K * sizeof(float));
    const size_t sz_phi = (size_t)(nnz * K * sizeof(float));
    const size_t sz_b = (size_t)(B * sizeof(float));
    const size_t sz_bu = (size_t)(B * sizeof(uint32_t));

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)doc_ptr.buf, doc_ptr.off,
                     sz_dp) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)alpha.buf, alpha.off,
                     sz_a) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)beta.buf, beta.off,
                     sz_beta) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)gamma_out.buf,
                     gamma_out.off, sz_gam)) {
        return BM_ERR_ARG;
    }
    if (nnz > 0u) {
        if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)word_ids.buf,
                         word_ids.off, sz_wid) ||
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)word_counts.buf,
                         word_counts.off, sz_wc)) {
            return BM_ERR_ARG;
        }
        if (phi_out.buf != NULL &&
            !check_range(ctx->dev, (__bridge id<MTLBuffer>)phi_out.buf,
                         phi_out.off, sz_phi)) {
            return BM_ERR_ARG;
        }
    }
    if (elbo_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)elbo_out.buf,
                     elbo_out.off, sz_b)) {
        return BM_ERR_ARG;
    }
    if (sstats_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)sstats_out.buf,
                     sstats_out.off, sz_beta)) {
        return BM_ERR_ARG;
    }
    if (iters_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)iters_out.buf,
                     iters_out.off, sz_bu)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     PGM_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    pgm_mtl_range ins[5] = {
        {(__bridge id<MTLBuffer>)doc_ptr.buf, doc_ptr.off, sz_dp},
        {nnz > 0u ? (__bridge id<MTLBuffer>)word_ids.buf : nil, word_ids.off,
         sz_wid},
        {nnz > 0u ? (__bridge id<MTLBuffer>)word_counts.buf : nil,
         word_counts.off, sz_wc},
        {(__bridge id<MTLBuffer>)alpha.buf, alpha.off, sz_a},
        {(__bridge id<MTLBuffer>)beta.buf, beta.off, sz_beta},
    };
    pgm_mtl_range outs[6] = {
        {(__bridge id<MTLBuffer>)gamma_out.buf, gamma_out.off, sz_gam},
        {(nnz > 0u && phi_out.buf != NULL)
             ? (__bridge id<MTLBuffer>)phi_out.buf
             : nil,
         phi_out.off, sz_phi},
        {(__bridge id<MTLBuffer>)elbo_out.buf, elbo_out.off, sz_b},
        {(__bridge id<MTLBuffer>)sstats_out.buf, sstats_out.off, sz_beta},
        {(__bridge id<MTLBuffer>)iters_out.buf, iters_out.off, sz_bu},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, PGM_SUM_BYTES},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 5u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = 0;
        for (size_t i = 0u; i < 5u; i++) {
            if (is_private_buf(ins[i].buf)) priv = 1;
        }
        for (size_t i = 0u; i < 6u; i++) {
            if (is_private_buf(outs[i].buf)) priv = 1;
        }
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status cavi_encode_core(
    bm_gpu_pgm *ctx, id<MTLCommandBuffer> cb, BmPgmScratch *sc,
    bm_pgm_buf doc_ptr, bm_pgm_buf word_ids, bm_pgm_buf word_counts,
    bm_pgm_buf alpha, bm_pgm_buf beta, bm_pgm_buf gamma_out, bm_pgm_buf phi_out,
    bm_pgm_buf elbo_out, bm_pgm_buf sstats_out, bm_pgm_buf iters_out,
    bm_pgm_buf summary, const bm_pgm_cavi_params *params, uint32_t b0,
    uint32_t b1, int need_sh_sstats, int need_metrics)
{
    if (b0 >= b1) return BM_OK;
    const uint32_t nb = b1 - b0;
    const uint32_t V = params->vocab_size, K = params->n_topics;
    const int ck = (K <= 32u) ? K_CAVI_BATCH_K32
                              : ((K <= 64u) ? K_CAVI_BATCH_K64 : K_CAVI_BATCH);
    if (!pso_fits_sg32(ctx->cache, K_CAVI_VAL_CSR, 128u) ||
        !pso_fits_sg32(ctx->cache, K_CAVI_LOG_BETA, 128u) ||
        !pso_fits_sg32(ctx->cache, ck, 128u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }
    const uint64_t kv_bytes = (uint64_t)K * V * sizeof(float);
    if (kv_bytes > UINT32_MAX) return BM_ERR_MEMORY;

    pgm_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)kv_bytes;                // log_beta_T
    need.priv[SC_1] = (size_t)nb * 5u * sizeof(float); // batch_met
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(PgmStatHost);
    if (need_sh_sstats) need.sh[SH_HOST0] = (size_t)kv_bytes;
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t stat_words = (uint32_t)(sizeof(PgmStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&stat_words length:sizeof stat_words atIndex:1];
    [enc dispatchThreads:MTLSizeMake(stat_words, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(stat_words, 1, 1)];

    bm_pgm_buf ss_target = sstats_out;
    if (need_sh_sstats) {
        ss_target = (bm_pgm_buf){(__bridge void *)sc->_sh[SH_HOST0], 0u};
    }
    if (ss_target.buf != NULL) {
        uint32_t kv_u = K * V;
        [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
        bind_buf_or_dummy(enc, ss_target, dummy, 0);
        [enc setBytes:&kv_u length:sizeof kv_u atIndex:1];
        [enc dispatchThreads:MTLSizeMake(kv_u, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(kv_u < 128u ? kv_u : 128u, 1, 1)];
    }

    PgmCaviP cp;
    memset(&cp, 0, sizeof cp);
    cp.B = params->batch;
    cp.b0 = b0;
    cp.b1 = b1;
    cp.V = V;
    cp.nnz = params->nnz;
    cp.K = K;
    cp.max_iters = params->max_iters == 0u ? 20u : params->max_iters;
    cp.has_phi = (phi_out.buf != NULL && params->nnz > 0u) ? 1u : 0u;
    cp.has_elbo = elbo_out.buf != NULL ? 1u : 0u;
    cp.has_ss = ss_target.buf != NULL ? 1u : 0u;
    cp.has_it = iters_out.buf != NULL ? 1u : 0u;
    cp.has_sum = summary.buf != NULL ? 1u : 0u;
    cp.tol = params->tol == 0.0f ? 1e-5f : params->tol;
    cp.pad0 = (need_metrics || summary.buf != NULL) ? 1.0f : 0.0f;

    uint32_t val_n = params->nnz > 0u ? params->nnz : 1u;
    [enc setComputePipelineState:ctx->cache->pso[K_CAVI_VAL_CSR]];
    bind_buf_or_dummy(enc, doc_ptr, dummy, 0);
    bind_buf_or_dummy(enc, word_ids, dummy, 1);
    bind_buf_or_dummy(enc, word_counts, dummy, 2);
    bind_buf_or_dummy(enc, alpha, dummy, 3);
    [enc setBuffer:st_buf offset:0u atIndex:4];
    [enc setBytes:&cp length:sizeof cp atIndex:5];
    [enc dispatchThreads:MTLSizeMake(val_n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(val_n < 128u ? val_n : 128u, 1, 1)];

    uint32_t kv_n = K * V;
    [enc setComputePipelineState:ctx->cache->pso[K_CAVI_LOG_BETA]];
    bind_buf_or_dummy(enc, beta, dummy, 0);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
    [enc setBuffer:st_buf offset:0u atIndex:2];
    [enc setBytes:&cp length:sizeof cp atIndex:3];
    [enc dispatchThreads:MTLSizeMake(kv_n, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(kv_n < 128u ? kv_n : 128u, 1, 1)];

    [enc setComputePipelineState:ctx->cache->pso[ck]];
    bind_buf_or_dummy(enc, doc_ptr, dummy, 0);
    bind_buf_or_dummy(enc, word_ids, dummy, 1);
    bind_buf_or_dummy(enc, word_counts, dummy, 2);
    bind_buf_or_dummy(enc, alpha, dummy, 3);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:4];
    bind_buf_or_dummy(enc, gamma_out, dummy, 5);
    bind_buf_or_dummy(enc, phi_out, dummy, 6);
    bind_buf_or_dummy(enc, elbo_out, dummy, 7);
    bind_buf_or_dummy(enc, ss_target, dummy, 8);
    bind_buf_or_dummy(enc, iters_out, dummy, 9);
    [enc setBuffer:st_buf offset:0u atIndex:10];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:11];
    [enc setBytes:&cp length:sizeof cp atIndex:12];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(nb, 4u), 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (cp.pad0 != 0.0f || ck == K_CAVI_BATCH) {
        [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&nb length:sizeof nb atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    if (summary.buf != NULL) {
        uint32_t hs = 1u;
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&hs length:sizeof hs atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_pgm_cavi_f32_encode(
    bm_gpu_pgm *ctx, void *cb, bm_pgm_buf doc_ptr, bm_pgm_buf word_ids,
    bm_pgm_buf word_counts, bm_pgm_buf alpha, bm_pgm_buf beta,
    bm_pgm_buf gamma_out, bm_pgm_buf phi_out, bm_pgm_buf elbo_out,
    bm_pgm_buf sstats_out, bm_pgm_buf iters_out, bm_pgm_buf summary,
    const bm_pgm_cavi_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    bm_status st = validate_cavi_bufs(
        ctx, doc_ptr, word_ids, word_counts, alpha, beta, gamma_out, phi_out,
        elbo_out, sstats_out, iters_out, summary, params, NULL);
    if (st != BM_OK) return st;

    BmPgmScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = cavi_encode_core(ctx, mcb, sc, doc_ptr, word_ids, word_counts, alpha,
                          beta, gamma_out, phi_out, elbo_out, sstats_out,
                          iters_out, summary, params, 0u, params->batch, 0,
                          summary.buf != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_pgm_cavi_f32(bm_gpu_pgm *ctx, bm_pgm_buf doc_ptr,
                              bm_pgm_buf word_ids, bm_pgm_buf word_counts,
                              bm_pgm_buf alpha, bm_pgm_buf beta,
                              bm_pgm_buf gamma_out, bm_pgm_buf phi_out,
                              bm_pgm_buf elbo_out, bm_pgm_buf sstats_out,
                              bm_pgm_buf iters_out,
                              const bm_pgm_cavi_params *params,
                              bm_pgm_info *info)
{
    int any_priv = 0;
    bm_pgm_buf null_buf = {NULL, 0u};
    bm_status st = validate_cavi_bufs(
        ctx, doc_ptr, word_ids, word_counts, alpha, beta, gamma_out, phi_out,
        elbo_out, sstats_out, iters_out, null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_PGM_CPU || ctx->mode == BM_PGM_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t B = params->batch, V = params->vocab_size,
                   K = params->n_topics;
    bm_pgm_mode eff = ctx->mode;
    if (eff == BM_PGM_AUTO) {
        eff = any_priv ? BM_PGM_GPU
                       : (B >= 128u ? BM_PGM_HETERO : BM_PGM_GPU);
    }

    if (eff == BM_PGM_CPU) {
        return bm_cpu_pgm_cavi_f32(
            shared_u32_ro(doc_ptr),
            params->nnz > 0u ? shared_u32_ro(word_ids) : NULL,
            params->nnz > 0u ? shared_f32_ro(word_counts) : NULL,
            shared_f32_ro(alpha), shared_f32_ro(beta), shared_f32_rw(gamma_out),
            params->nnz > 0u ? shared_f32_rw(phi_out) : NULL,
            shared_f32_rw(elbo_out), shared_f32_rw(sstats_out),
            shared_u32_rw(iters_out), params, info);
    }

    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.75;
    if (eff == BM_PGM_HETERO) {
        key = pgm_shape_key(HOP_CAVI, B, params->nnz, V, K);
        double frac = hetero_choose_frac(ctx, HOP_CAVI, key, init_frac,
                                         &is_probe, &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_pgm_cavi_f32(
                shared_u32_ro(doc_ptr),
                params->nnz > 0u ? shared_u32_ro(word_ids) : NULL,
                params->nnz > 0u ? shared_f32_ro(word_counts) : NULL,
                shared_f32_ro(alpha), shared_f32_ro(beta),
                shared_f32_rw(gamma_out),
                params->nnz > 0u ? shared_f32_rw(phi_out) : NULL,
                shared_f32_rw(elbo_out), shared_f32_rw(sstats_out),
                shared_u32_rw(iters_out), params, info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_CAVI, key, 0u, B, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            const uint32_t *dp = shared_u32_ro(doc_ptr);
            // Verify doc_ptr valid before consulting it for phi_out alignment
            int dp_ok = (dp[0] == 0u && dp[B] == params->nnz);
            for (uint32_t d = 0u; dp_ok && d < B; d++) {
                if (dp[d] > dp[d + 1u]) dp_ok = 0;
            }
            if (dp_ok) {
                pgm_out_stride outs[3] = {
                    {gamma_out, (uint64_t)K * 4ull},
                    {elbo_out, 4ull},
                    {iters_out, 4ull},
                };
                bm_pgm_buf phi_check =
                    (params->nnz > 0u && phi_out.buf != NULL) ? phi_out
                                                              : null_buf;
                uint32_t s = choose_aligned_split_multi(
                    B, frac, outs, 3u, phi_check, dp, (uint64_t)K * 4ull);
                split = (s > 0u && s < B) ? s : B;
            }
        }
    }

    int split_ss = (split < B && sstats_out.buf != NULL);
    BmPgmScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = cavi_encode_core(ctx, cb, sc, doc_ptr, word_ids, word_counts, alpha,
                          beta, gamma_out, phi_out, elbo_out, sstats_out,
                          iters_out, null_buf, params, 0u, split, split_ss,
                          info != NULL);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    uint32_t c_mit = 0u, c_conv = 0u;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_pgm_cpu_cavi_range(
            shared_u32_ro(doc_ptr),
            params->nnz > 0u ? shared_u32_ro(word_ids) : NULL,
            params->nnz > 0u ? shared_f32_ro(word_counts) : NULL,
            shared_f32_ro(alpha), shared_f32_ro(beta), shared_f32_rw(gamma_out),
            params->nnz > 0u ? shared_f32_rw(phi_out) : NULL,
            shared_f32_rw(elbo_out), shared_f32_rw(sstats_out),
            shared_u32_rw(iters_out), params, split, B,
            info != NULL ? &c_mit : NULL, info != NULL ? &c_conv : NULL,
            info != NULL ? &ctot : NULL, info != NULL ? &caux : NULL,
            info != NULL ? &csc : NULL, info != NULL ? &css : NULL,
            info != NULL ? &cpk : NULL);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > PGM_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    PgmStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st == BM_OK && split_ss) {
        float *dst = shared_f32_rw(sstats_out);
        const float *src = (const float *)sc->_sh[SH_HOST0].contents;
        const size_t kv = (size_t)K * V;
        size_t i = 0u;
        for (; i + 4u <= kv; i += 4u) {
            vst1q_f32(dst + i, vaddq_f32(vld1q_f32(dst + i), vld1q_f32(src + i)));
        }
        for (; i < kv; i++) dst[i] += src[i];
    }
    [ctx->pool recycle:sc];
    if (final_st != BM_OK) return final_st;

    if (eff == BM_PGM_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_CAVI, key, split, B - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = hs.max_iters > c_mit ? hs.max_iters : c_mit;
        info->counts[0] = B;
        info->counts[1] = hs.counts[1] + c_conv;
        info->counts[2] = params->nnz;
        info->counts[3] = K;
        info->total_value = (double)hs.total + ctot;
        info->aux_value = (double)hs.aux + caux;
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, (size_t)B * K);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}

// ===========================================================================
// PILLAR 6 GPU & HETERO: Batched Pairwise MI Matrix & Chow-Liu MST
// ===========================================================================

static bm_status validate_chow_liu_bufs(
    bm_gpu_pgm *ctx, bm_pgm_buf data, bm_pgm_buf mi_out, bm_pgm_buf entropy_out,
    bm_pgm_buf parent_out, bm_pgm_buf tree_mi_out, bm_pgm_buf bic_out,
    bm_pgm_buf summary, const bm_pgm_chow_liu_params *params, int *any_priv_out)
{
    bm_status st = bm_pgm_chow_liu_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL) return BM_ERR_ARG;

    const uint64_t B = params->batch, M = params->n_samples, N = params->n_vars;
    const size_t sz_d = (size_t)(B * M * N * sizeof(uint32_t));
    const size_t sz_mi = (size_t)(B * N * N * sizeof(float));
    const size_t sz_bn = (size_t)(B * N * sizeof(float));
    const size_t sz_par = (size_t)(B * N * sizeof(uint32_t));
    const size_t sz_b = (size_t)(B * sizeof(float));

    if (!check_range(ctx->dev, (__bridge id<MTLBuffer>)data.buf, data.off,
                     sz_d) ||
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)mi_out.buf, mi_out.off,
                     sz_mi)) {
        return BM_ERR_ARG;
    }
    if (entropy_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)entropy_out.buf,
                     entropy_out.off, sz_bn)) {
        return BM_ERR_ARG;
    }
    if (parent_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)parent_out.buf,
                     parent_out.off, sz_par)) {
        return BM_ERR_ARG;
    }
    if (tree_mi_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)tree_mi_out.buf,
                     tree_mi_out.off, sz_b)) {
        return BM_ERR_ARG;
    }
    if (bic_out.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)bic_out.buf, bic_out.off,
                     sz_b)) {
        return BM_ERR_ARG;
    }
    if (summary.buf != NULL &&
        !check_range(ctx->dev, (__bridge id<MTLBuffer>)summary.buf, summary.off,
                     PGM_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    pgm_mtl_range ins[1] = {
        {(__bridge id<MTLBuffer>)data.buf, data.off, sz_d},
    };
    pgm_mtl_range outs[6] = {
        {(__bridge id<MTLBuffer>)mi_out.buf, mi_out.off, sz_mi},
        {(__bridge id<MTLBuffer>)entropy_out.buf, entropy_out.off, sz_bn},
        {(__bridge id<MTLBuffer>)parent_out.buf, parent_out.off, sz_par},
        {(__bridge id<MTLBuffer>)tree_mi_out.buf, tree_mi_out.off, sz_b},
        {(__bridge id<MTLBuffer>)bic_out.buf, bic_out.off, sz_b},
        {(__bridge id<MTLBuffer>)summary.buf, summary.off, PGM_SUM_BYTES},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 1u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        int priv = is_private_buf(ins[0].buf);
        for (size_t i = 0u; i < 6u; i++) {
            if (is_private_buf(outs[i].buf)) priv = 1;
        }
        *any_priv_out = priv;
    }
    return BM_OK;
}

static bm_status chow_liu_encode_core(
    bm_gpu_pgm *ctx, id<MTLCommandBuffer> cb, BmPgmScratch *sc, bm_pgm_buf data,
    bm_pgm_buf mi_out, bm_pgm_buf entropy_out, bm_pgm_buf parent_out,
    bm_pgm_buf tree_mi_out, bm_pgm_buf bic_out, bm_pgm_buf summary,
    const bm_pgm_chow_liu_params *params, uint32_t b0, uint32_t b1)
{
    if (b0 >= b1) return BM_OK;
    if (!pso_fits_sg32(ctx->cache, K_CL_PACK_BITS, 128u) ||
        !pso_fits_sg32(ctx->cache, K_CL_MI_PAIRS, 128u) ||
        !pso_fits_sg32(ctx->cache, K_CL_PRIM, 128u) ||
        !pso_fits_sg32(ctx->cache, K_REDUCE_BATCH_MET, 32u)) {
        return BM_ERR_METAL;
    }
    const uint32_t nb = b1 - b0;
    const uint32_t M = params->n_samples, N = params->n_vars,
                   K = params->n_states;
    const uint32_t w32 = (M + 31u) >> 5;
    const uint32_t n_pairs = (N * (N - 1u)) / 2u;
    const uint64_t bits_bytes =
        (uint64_t)nb * N * (K - 1u) * w32 * sizeof(uint32_t);
    const uint64_t cnt_bytes = (uint64_t)nb * N * K * sizeof(uint32_t);
    if (bits_bytes > UINT32_MAX || cnt_bytes > UINT32_MAX) return BM_ERR_MEMORY;

    pgm_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)bits_bytes;              // bits
    need.priv[SC_1] = (size_t)cnt_bytes;               // cnt
    need.priv[SC_2] = (size_t)cnt_bytes;               // log_p
    need.priv[SC_3] = (size_t)nb * 5u * sizeof(float); // batch_met
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(PgmStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    uint32_t stat_words = (uint32_t)(sizeof(PgmStatHost) / sizeof(uint32_t));
    [enc setComputePipelineState:ctx->cache->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&stat_words length:sizeof stat_words atIndex:1];
    [enc dispatchThreads:MTLSizeMake(stat_words, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(stat_words, 1, 1)];

    PgmClP cp;
    memset(&cp, 0, sizeof cp);
    cp.b0 = b0;
    cp.b1 = b1;
    cp.M = M;
    cp.N = N;
    cp.K = K;
    cp.w32 = w32;
    cp.n_pairs = n_pairs;
    cp.has_ent = entropy_out.buf != NULL ? 1u : 0u;
    cp.has_par = parent_out.buf != NULL ? 1u : 0u;
    cp.has_tmi = tree_mi_out.buf != NULL ? 1u : 0u;
    cp.has_bic = bic_out.buf != NULL ? 1u : 0u;
    cp.has_sum = summary.buf != NULL ? 1u : 0u;
    cp.smoothing = params->smoothing;

    [enc setComputePipelineState:ctx->cache->pso[K_CL_PACK_BITS]];
    bind_buf_or_dummy(enc, data, dummy, 0);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:3];
    bind_buf_or_dummy(enc, mi_out, dummy, 4);
    bind_buf_or_dummy(enc, entropy_out, dummy, 5);
    [enc setBuffer:st_buf offset:0u atIndex:6];
    [enc setBytes:&cp length:sizeof cp atIndex:7];
    [enc dispatchThreadgroups:MTLSizeMake(nb, N, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:ctx->cache->pso[K_CL_MI_PAIRS]];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:2];
    bind_buf_or_dummy(enc, mi_out, dummy, 3);
    [enc setBuffer:st_buf offset:0u atIndex:4];
    [enc setBytes:&cp length:sizeof cp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(div_up(n_pairs, 4u), nb, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:ctx->cache->pso[K_CL_PRIM]];
    bind_buf_or_dummy(enc, mi_out, dummy, 0);
    bind_buf_or_dummy(enc, parent_out, dummy, 1);
    bind_buf_or_dummy(enc, tree_mi_out, dummy, 2);
    bind_buf_or_dummy(enc, bic_out, dummy, 3);
    [enc setBuffer:st_buf offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:5];
    [enc setBytes:&cp length:sizeof cp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:ctx->cache->pso[K_REDUCE_BATCH_MET]];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:0];
    [enc setBuffer:st_buf offset:0u atIndex:1];
    [enc setBytes:&nb length:sizeof nb atIndex:2];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    if (summary.buf != NULL) {
        uint32_t hs = 1u;
        [enc setComputePipelineState:ctx->cache->pso[K_WRITE_SUMMARY]];
        [enc setBuffer:st_buf offset:0u atIndex:0];
        bind_buf_or_dummy(enc, summary, dummy, 1);
        [enc setBytes:&hs length:sizeof hs atIndex:2];
        [enc dispatchThreads:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];
    }

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_pgm_chow_liu_f32_encode(
    bm_gpu_pgm *ctx, void *cb, bm_pgm_buf data, bm_pgm_buf mi_out,
    bm_pgm_buf entropy_out, bm_pgm_buf parent_out, bm_pgm_buf tree_mi_out,
    bm_pgm_buf bic_out, bm_pgm_buf summary,
    const bm_pgm_chow_liu_params *params)
{
    if (ctx == NULL || cb == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> mcb = (__bridge id<MTLCommandBuffer>)cb;
    if (mcb.device != ctx->dev) return BM_ERR_ARG;

    bm_status st = validate_chow_liu_bufs(ctx, data, mi_out, entropy_out,
                                          parent_out, tree_mi_out, bic_out,
                                          summary, params, NULL);
    if (st != BM_OK) return st;

    BmPgmScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = chow_liu_encode_core(ctx, mcb, sc, data, mi_out, entropy_out,
                              parent_out, tree_mi_out, bic_out, summary, params,
                              0u, params->batch);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [mcb encodeSignalEvent:sc.doneEvent value:sig];
    [ctx->pool recycle:sc];
    return BM_OK;
}

bm_status bm_gpu_pgm_chow_liu_f32(bm_gpu_pgm *ctx, bm_pgm_buf data,
                                  bm_pgm_buf mi_out, bm_pgm_buf entropy_out,
                                  bm_pgm_buf parent_out, bm_pgm_buf tree_mi_out,
                                  bm_pgm_buf bic_out,
                                  const bm_pgm_chow_liu_params *params,
                                  bm_pgm_info *info)
{
    int any_priv = 0;
    bm_pgm_buf null_buf = {NULL, 0u};
    bm_status st = validate_chow_liu_bufs(ctx, data, mi_out, entropy_out,
                                          parent_out, tree_mi_out, bic_out,
                                          null_buf, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_PGM_CPU || ctx->mode == BM_PGM_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t B = params->batch, M = params->n_samples, N = params->n_vars,
                   K = params->n_states;
    bm_pgm_mode eff = ctx->mode;
    if (eff == BM_PGM_AUTO) {
        eff = any_priv ? BM_PGM_GPU
                       : (B >= 8u ? BM_PGM_HETERO : BM_PGM_GPU);
    }

    if (eff == BM_PGM_CPU) {
        return bm_cpu_pgm_chow_liu_f32(
            shared_u32_ro(data), shared_f32_rw(mi_out),
            shared_f32_rw(entropy_out), shared_u32_rw(parent_out),
            shared_f32_rw(tree_mi_out), shared_f32_rw(bic_out), params, info);
    }

    uint32_t split = B;
    int is_probe = 0, has_ov = 0;
    uint64_t key = 0ull;
    const double init_frac = 0.70;
    if (eff == BM_PGM_HETERO) {
        key = pgm_shape_key(HOP_CL, B, M, N, K);
        double frac = hetero_choose_frac(ctx, HOP_CL, key, init_frac, &is_probe,
                                         &has_ov);
        if (frac <= 0.0 && !has_ov) {
            uint64_t ct0 = bm_cpu_now_ns();
            st = bm_cpu_pgm_chow_liu_f32(
                shared_u32_ro(data), shared_f32_rw(mi_out),
                shared_f32_rw(entropy_out), shared_u32_rw(parent_out),
                shared_f32_rw(tree_mi_out), shared_f32_rw(bic_out), params,
                info);
            double cns = (double)(bm_cpu_now_ns() - ct0);
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_CL, key, 0u, B, 0.0, cns, cns,
                              init_frac);
            }
            return st;
        }
        if (frac < 1.0) {
            pgm_out_stride outs[5] = {
                {mi_out, (uint64_t)N * N * 4ull},
                {entropy_out, (uint64_t)N * 4ull},
                {parent_out, (uint64_t)N * 4ull},
                {tree_mi_out, 4ull},
                {bic_out, 4ull},
            };
            uint32_t s =
                choose_aligned_split_multi(B, frac, outs, 5u, null_buf, NULL, 0u);
            split = (s > 0u && s < B) ? s : B;
        }
    }

    BmPgmScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) {
        [ctx->pool recycle:sc];
        return BM_ERR_METAL;
    }

    uint64_t wt0 = bm_cpu_now_ns();
    st = chow_liu_encode_core(ctx, cb, sc, data, mi_out, entropy_out,
                              parent_out, tree_mi_out, bic_out, null_buf,
                              params, 0u, split);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    bm_status cst = BM_OK;
    double ctot = 0.0, caux = 0.0, csc = 0.0, css = 0.0, cpk = 0.0, cns = 0.0;
    if (split < B) {
        uint64_t ct0 = bm_cpu_now_ns();
        cst = bm_pgm_cpu_chow_liu_range(
            shared_u32_ro(data), shared_f32_rw(mi_out),
            shared_f32_rw(entropy_out), shared_u32_rw(parent_out),
            shared_f32_rw(tree_mi_out), shared_f32_rw(bic_out), params, split,
            B, &ctot, &caux, &csc, &css, &cpk);
        cns = (double)(bm_cpu_now_ns() - ct0);
    }

    uint64_t spin0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - spin0 > PGM_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    double wall_ns = (double)(bm_cpu_now_ns() - wt0);
    double gns = wall_ns;
    if (info != NULL || is_probe != 0) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        if (!(e > s)) {
            [cb waitUntilCompleted];
            s = cb.GPUStartTime;
            e = cb.GPUEndTime;
        }
        if (e > s) gns = (e - s) * 1e9;
    }

    bm_status gst =
        cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
    PgmStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];

    if (gst == BM_OK) gst = flags_to_status(hs.status_flags);
    bm_status final_st = merge_err(gst, cst);
    if (final_st != BM_OK) return final_st;

    if (eff == BM_PGM_HETERO && is_probe != 0 && !has_ov) {
        hetero_record(ctx, HOP_CL, key, split, B - split, gns, cns, wall_ns,
                      init_frac);
    }

    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = split;
        info->cpu_items = B - split;
        info->iterations = N - 1u;
        info->counts[0] = B;
        info->counts[1] = N;
        info->counts[2] = M;
        info->counts[3] = K;
        info->total_value = (double)hs.total + ctot;
        info->aux_value = (double)hs.aux + caux;
        info->output_rms =
            merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, csc, css, (size_t)B * N * N);
        info->output_peak = fmax((double)hs.peak, cpk);
        info->gpu_ns = gns;
    }
    return BM_OK;
}
