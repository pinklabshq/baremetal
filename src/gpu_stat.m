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

#include <baremetal/stat.h>
#include <baremetal/timing.h>

#define STAT_HIDDEN __attribute__((visibility("hidden")))

// Hidden CPU helpers from src/cpu_stat.c for zero-copy concurrent HETERO
STAT_HIDDEN uint32_t bm_stat_pcores(void);
STAT_HIDDEN bm_status bm_stat_cpu_glm_validate_range(
    const float *X, const float *y, const float *weights, const float *offset,
    uint32_t i0, uint32_t i1, uint32_t p, bm_stat_glm_family family,
    uint32_t threads_req);
STAT_HIDDEN bm_status bm_stat_cpu_glm_partial_range(
    const float *X, const float *y, const float *weights, const float *offset,
    const float *beta_f, float *mu_out, uint32_t i0, uint32_t i1, uint32_t p,
    bm_stat_glm_family family, int need_gram, uint32_t threads_req,
    double *H_out, double *g_out, double *ll_out, double *dev_out);
STAT_HIDDEN bm_status bm_stat_cpu_enet_gram_range(
    const float *X, const float *y, uint32_t i0, uint32_t i1, uint32_t p,
    int need_means, uint32_t threads_req, float *G_out, double *c_out,
    double *xm_out, double *ym_out);
STAT_HIDDEN bm_status bm_stat_cpu_enet_cd_solve(
    const float *G, const float *c_vec, const float *lambdas,
    const float *x_mean, const float *x_std, float y_mean, uint32_t p,
    uint32_t L, float alpha, uint32_t max_iters, float tol, uint32_t standardize,
    float *beta_path_out, float *intercept_out, uint32_t *iters_out,
    uint32_t *max_it_out, double *ssq_sc_out, double *ssq_ss_out,
    double *peak_out, double *sum_out);
STAT_HIDDEN bm_status bm_stat_cpu_cox_wgram_range(
    const float *Xc, const float *weff, const float *delta_s, uint32_t i0,
    uint32_t i1, uint32_t p, uint32_t threads_req, double *H_out, double *g_out);
STAT_HIDDEN bm_status bm_stat_cpu_cox_prep(
    const float *X, const float *time, const uint32_t *event, uint32_t n,
    uint32_t p, uint32_t threads_req, float *Xc_out, uint32_t *orig_idx_out,
    uint32_t *ev_s_out, uint32_t *blk_a_out, uint32_t *blk_b_out,
    float *xmean_out, uint32_t *n_blocks_out, uint32_t *total_events_out);
STAT_HIDDEN bm_status bm_stat_cpu_cox_prefix_sub(
    const float *Xc, const uint32_t *ev_s, const uint32_t *blk_a,
    const uint32_t *blk_b, uint32_t n_blocks, uint32_t n, uint32_t p,
    bm_stat_cox_ties ties, const float *beta_f, int need_gh, uint32_t threads,
    float *eta, float *ew, float *weff, float *delta_s, double *S0_blk,
    double *ll_out, double *emax_out, double *Hsub_out);
STAT_HIDDEN double bm_stat_cpu_cox_cindex_sorted(
    const uint32_t *ev_s, const float *eta, uint32_t n, const uint32_t *blk_a,
    const uint32_t *blk_b, uint32_t n_blocks);
STAT_HIDDEN bm_status bm_stat_cpu_kriging_setup(
    const float *obs_coords, const float *obs_values,
    const bm_stat_kriging_params *params, float *L_out, float *alpha_w_out,
    float *Vf_out, double *beta_gls_out, double *Lf_out, float *vario_out,
    uint32_t *vario_cnt_out);
STAT_HIDDEN bm_status bm_stat_cpu_kriging_query_range(
    const float *obs_coords, const float *query_coords, const float *L,
    const float *alpha_w, const float *Vf, const double *beta_gls,
    const double *Lf, float *pred_out, float *var_out, uint32_t n_obs,
    uint32_t q0, uint32_t q1, uint32_t dim, uint32_t trend_p,
    bm_stat_cov_model model, double sill, double range, uint32_t threads_req,
    double *sum_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out);
STAT_HIDDEN bm_status bm_stat_cpu_lmm_range(
    const float *UtX, const float *UtY, const float *eigvals, float *beta_out,
    float *h2_out, float *loglik_out, float *sigma2_out, float *se_out,
    float *lrt_out, float *pval_out, float *blup_out,
    const bm_stat_lmm_params *params, uint32_t b0, uint32_t b1,
    double *sum_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out);
STAT_HIDDEN bm_status bm_stat_cpu_bootstrap_prep(
    const float *X, const float *y, uint32_t n, uint32_t p, float l2_penalty,
    uint32_t threads_req, float *beta_hat_out, float *A_out, float *se_hc0_out);
STAT_HIDDEN bm_status bm_stat_cpu_bootstrap_range(
    const float *A, const float *beta_hat, float *beta_boot, uint32_t b0,
    uint32_t b1, uint32_t n, uint32_t p, bm_stat_boot_kind kind, uint64_t seed,
    uint64_t stream, uint32_t threads_req);
STAT_HIDDEN bm_status bm_stat_cpu_bootstrap_post(
    const float *beta_boot, const float *beta_hat, const float *se_hc0,
    uint32_t B, uint32_t p, float ci_alpha, uint32_t threads_req,
    float *cov_out, float *ci_lo_out, float *ci_hi_out, float *pval_wy_out,
    double *sum_out, double *ssq_sc_out, double *ssq_ss_out, double *peak_out);

#define STAT_GPU_SPIN_TIMEOUT_NS 60000000000ull
#define STAT_POOL_KEEP 8u
#define STAT_SCRATCH_MAX_TOTAL ((size_t)4ull << 30)
#define STAT_SUM_BYTES ((size_t)BM_STAT_SUMMARY_WORDS * sizeof(uint32_t))
#define STAT_ST_NONFINITE 1u
#define STAT_ST_RANGE 2u
#define STAT_ST_MEMORY 4u
#define STAT_BOOT_KBLK 32u

#define STAT_HETERO_CAL_CALLS 5u
#define STAT_HETERO_WINDOW 64u
#define STAT_HETERO_ALONE_TICK 32u
#define STAT_HETERO_MIN_FRAC 0.20
#define STAT_HETERO_MAX_FRAC 0.98
#define STAT_HETERO_HYSTERESIS 0.03
#define STAT_HETERO_RATE_ALPHA 0.50
#define STAT_HETERO_SNAP_RATIO 1.25
#define STAT_HETERO_OH_CAP_NS 80000ull

static void set_msg(char *msg, size_t sz, const char *text)
{
    if (msg != NULL && sz > 0u) snprintf(msg, sz, "%s", text);
}

static inline int valid_mode(bm_stat_mode m)
{
    return m >= BM_STAT_AUTO && m <= BM_STAT_HETERO;
}

static inline int is_private_buf(id<MTLBuffer> buf)
{
    if (buf == nil) return 0;
    return buf.storageMode == MTLStorageModePrivate || buf.contents == NULL;
}

// 4-byte alignment, device match, bounds, and 32-bit shader-offset wraparound guard.
static inline int check_range(id<MTLDevice> dev, id<MTLBuffer> buf, size_t off,
                              size_t need)
{
    if (buf == nil || buf.device != dev || (off & 3u) != 0u) return 0;
    if (off > buf.length || need > buf.length - off) return 0;
    if (need > (size_t)UINT32_MAX || off > (size_t)UINT32_MAX - need) return 0;
    return 1;
}

typedef struct stat_mtl_range {
    __unsafe_unretained id<MTLBuffer> buf;
    size_t off;
    size_t len;
} stat_mtl_range;

static inline int mtl_ranges_overlap(stat_mtl_range a, stat_mtl_range b)
{
    if (a.buf == nil || b.buf == nil || a.len == 0u || b.len == 0u ||
        a.buf != b.buf) {
        return 0;
    }
    if (a.off < b.off) return (b.off - a.off) < a.len;
    return (a.off - b.off) < b.len;
}

static int check_mtl_overlaps(const stat_mtl_range *outs, size_t n_outs,
                              const stat_mtl_range *ins, size_t n_ins)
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
    if ((f & STAT_ST_MEMORY) != 0u) return BM_ERR_MEMORY;
    if ((f & STAT_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if ((f & STAT_ST_RANGE) != 0u) return BM_ERR_RANGE;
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

typedef struct stat_out_stride {
    bm_stat_buf buf;
    uint64_t item_bytes;
} stat_out_stride;

// Choose split in [1, total - 1] nearest frac * total such that EVERY active
// output buffer has a 128-byte cacheline-disjoint boundary at item `split`.
// Returns 0 if no cacheline-disjoint split exists.
static uint32_t choose_aligned_split_multi(uint32_t total, double frac,
                                           const stat_out_stride *outs,
                                           size_t n_outs)
{
    if (total <= 1u || frac <= 0.0 || frac >= 1.0) return 0u;
    uint32_t target = (uint32_t)(frac * (double)total + 0.5);
    if (target < 1u) target = 1u;
    if (target >= total) target = total - 1u;

    // Fast path when no output buffers need 128B alignment (e.g. scratch-only partials)
    int any_out = 0;
    for (size_t k = 0u; k < n_outs; k++) {
        if (outs[k].buf.buf != NULL && outs[k].item_bytes > 0ull) {
            any_out = 1;
            break;
        }
    }
    if (!any_out) return target;

    // Search outward from target for O(1) expected time even for large N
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
            if (ok) return s;
        }
    }
    return 0u;
}

static inline const float *shared_f32_ro(bm_stat_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const float *)((const uint8_t *)mb.contents + b.off);
}

static inline float *shared_f32_rw(bm_stat_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (float *)((uint8_t *)mb.contents + b.off);
}

static inline const uint32_t *shared_u32_ro(bm_stat_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (const uint32_t *)((const uint8_t *)mb.contents + b.off);
}

static inline uint32_t *shared_u32_rw(bm_stat_buf b)
{
    if (b.buf == NULL) return NULL;
    id<MTLBuffer> mb = (__bridge id<MTLBuffer>)b.buf;
    return (uint32_t *)((uint8_t *)mb.contents + b.off);
}

// Host/device shared status structure (64 bytes)
typedef struct StatSsq {
    float sc;
    float ss;
} StatSsq;

typedef struct StatStatHost {
    uint32_t status_flags;
    uint32_t max_iters;
    uint32_t counts[4];
    uint32_t done_flag;
    uint32_t ls_accepted;
    float total;
    float aux;
    StatSsq ssq;
    float peak;
    float cur_obj;
    float cur_ll;
    float cur_dev;
} StatStatHost;

_Static_assert(sizeof(StatSsq) == 8u, "StatSsq size");
_Static_assert(sizeof(StatStatHost) == 64u, "StatStatHost size");

typedef struct StatGlmP {
    uint32_t n, i0, i1, p;
    uint32_t family, max_iters, n_blocks, has_w;
    uint32_t has_off, has_se, has_z, has_mu;
    uint32_t has_met, has_sum, cur_iter, ls_step;
    float l2_penalty, tol, alpha_ls;
    uint32_t ksplits;
    uint32_t x_align16, pad0, pad1, pad2;
} StatGlmP;

typedef struct StatEnetP {
    uint32_t n, i0, i1, p;
    uint32_t L, max_iters, standardize, ksplits;
    uint32_t has_icpt, has_iters, has_sum, n_vblocks;
    float alpha, tol;
    uint32_t x_align16, pad2;
} StatEnetP;

typedef struct StatCoxP {
    uint32_t n, i0, i1, p;
    uint32_t ties, max_iters, n_blocks, n_wblocks;
    uint32_t has_se, has_h0, has_met, has_sum;
    uint32_t radix_shift, cur_iter, ls_step, pad0;
    float l2_penalty, tol, alpha_ls, pad1;
} StatCoxP;

typedef struct StatKrigP {
    uint32_t n_obs, n_query, q0, q1;
    uint32_t dim, model, trend_order, trend_p;
    uint32_t n_bins, has_vario, has_vcnt, has_sum;
    uint32_t panel_k, mb_chunk, q_chunk_off, pad0;
    float sill, range, nugget, max_dist;
} StatKrigP;

typedef struct StatLmmP {
    uint32_t batch, b0, b1, n;
    uint32_t p, criterion, G, brent_iters;
    uint32_t has_s2, has_se, has_lrt, has_pval;
    uint32_t has_blup, has_sum, pad0, pad1;
    float h2_min, h2_max, pad2, pad3;
} StatLmmP;

typedef struct StatBootP {
    uint32_t B, b0, b1, n;
    uint32_t p, kind, seed_lo, seed_hi;
    uint32_t stream_lo, stream_hi, has_bhat, has_cov;
    uint32_t has_cilo, has_cihi, has_pwy, has_sum;
    float l2_penalty, ci_alpha, pad0, pad1;
} StatBootP;

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 1: Common + GLM + Elastic-Net
// ---------------------------------------------------------------------------

static NSString *stat_metal_source_part1(void)
{
    static const char src[] =
        "#include <metal_stdlib>\n"
        "#include <metal_simdgroup_matrix>\n"
        "using namespace metal;\n"
        "\n"
        "constant uint STAT_ST_NONFINITE = 1u;\n"
        "constant uint STAT_ST_RANGE = 2u;\n"
        "constant uint STAT_ST_MEMORY = 4u;\n"
        "constant float STAT_LOG_2PI = 1.8378770664093455f;\n"
        "constant float STAT_SQRT3 = 1.7320508075688773f;\n"
        "constant float STAT_SQRT5 = 2.2360679774997897f;\n"
        "constant float STAT_SQRT2 = 1.4142135623730950f;\n"
        "\n"
        "struct StatSsq { float sc; float ss; };\n"
        "struct StatStatDev {\n"
        "    atomic_uint status_flags;\n"
        "    atomic_uint max_iters;\n"
        "    atomic_uint counts[4];\n"
        "    uint done_flag;\n"
        "    uint ls_accepted;\n"
        "    float total;\n"
        "    float aux;\n"
        "    StatSsq ssq;\n"
        "    float peak;\n"
        "    float cur_obj;\n"
        "    float cur_ll;\n"
        "    float cur_dev;\n"
        "};\n"
        "\n"
        "struct StatGlmP {\n"
        "    uint n, i0, i1, p;\n"
        "    uint family, max_iters, n_blocks, has_w;\n"
        "    uint has_off, has_se, has_z, has_mu;\n"
        "    uint has_met, has_sum, cur_iter, ls_step;\n"
        "    float l2_penalty, tol, alpha_ls;\n"
        "    uint ksplits;\n"
        "    uint x_align16, pad0, pad1, pad2;\n"
        "};\n"
        "\n"
        "struct StatEnetP {\n"
        "    uint n, i0, i1, p;\n"
        "    uint L, max_iters, standardize, ksplits;\n"
        "    uint has_icpt, has_iters, has_sum, n_vblocks;\n"
        "    float alpha, tol;\n"
        "    uint x_align16, pad2;\n"
        "};\n"
        "\n"
        "struct StatCoxP {\n"
        "    uint n, i0, i1, p;\n"
        "    uint ties, max_iters, n_blocks, n_wblocks;\n"
        "    uint has_se, has_h0, has_met, has_sum;\n"
        "    uint radix_shift, cur_iter, ls_step, pad0;\n"
        "    float l2_penalty, tol, alpha_ls, pad1;\n"
        "};\n"
        "\n"
        "struct StatKrigP {\n"
        "    uint n_obs, n_query, q0, q1;\n"
        "    uint dim, model, trend_order, trend_p;\n"
        "    uint n_bins, has_vario, has_vcnt, has_sum;\n"
        "    uint panel_k, mb_chunk, q_chunk_off, pad0;\n"
        "    float sill, range, nugget, max_dist;\n"
        "};\n"
        "\n"
        "struct StatLmmP {\n"
        "    uint batch, b0, b1, n;\n"
        "    uint p, criterion, G, brent_iters;\n"
        "    uint has_s2, has_se, has_lrt, has_pval;\n"
        "    uint has_blup, has_sum, pad0, pad1;\n"
        "    float h2_min, h2_max, pad2, pad3;\n"
        "};\n"
        "\n"
        "struct StatBootP {\n"
        "    uint B, b0, b1, n;\n"
        "    uint p, kind, seed_lo, seed_hi;\n"
        "    uint stream_lo, stream_hi, has_bhat, has_cov;\n"
        "    uint has_cilo, has_cihi, has_pwy, has_sum;\n"
        "    float l2_penalty, ci_alpha, pad0, pad1;\n"
        "};\n"
        "\n"
        "static inline StatSsq ssq_add(StatSsq s, float x) {\n"
        "    float ax = fabs(x);\n"
        "    if (ax == 0.0f) return s;\n"
        "    if (!isfinite(ax)) return { ax, 1.0f };\n"
        "    if (!isfinite(s.sc)) return s;\n"
        "    if (s.sc == 0.0f) return { ax, 1.0f };\n"
        "    if (ax > s.sc) {\n"
        "        float r = s.sc / ax;\n"
        "        return { ax, fma(s.ss, r * r, 1.0f) };\n"
        "    }\n"
        "    float r = ax / s.sc;\n"
        "    return { s.sc, fma(r, r, s.ss) };\n"
        "}\n"
        "\n"
        "static inline StatSsq ssq_merge(StatSsq a, StatSsq b) {\n"
        "    if (b.sc == 0.0f) return a;\n"
        "    if (a.sc == 0.0f) return b;\n"
        "    if (!isfinite(a.sc) || !isfinite(a.ss)) return a;\n"
        "    if (!isfinite(b.sc) || !isfinite(b.ss)) return b;\n"
        "    if (a.sc >= b.sc) {\n"
        "        float r = b.sc / a.sc;\n"
        "        return { a.sc, fma(b.ss, r * r, a.ss) };\n"
        "    }\n"
        "    float r = a.sc / b.sc;\n"
        "    return { b.sc, fma(a.ss, r * r, b.ss) };\n"
        "}\n"
        "\n"
        "static inline float flags_to_fcode(uint fl) {\n"
        "    if ((fl & STAT_ST_MEMORY) != 0u) return 3.0f;\n"
        "    if ((fl & STAT_ST_NONFINITE) != 0u) return 1.0f;\n"
        "    if ((fl & STAT_ST_RANGE) != 0u) return 2.0f;\n"
        "    return 0.0f;\n"
        "}\n"
        "\n"
        "static inline void write_summary(\n"
        "    device StatStatDev *st, device uint *sum_u, uint has_sum,\n"
        "    float tot, float aux, float pk, StatSsq ssq,\n"
        "    uint c0, uint c1, uint c2, uint c3) {\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    uint mi = atomic_load_explicit(&st->max_iters, memory_order_relaxed);\n"
        "    st->total = fl == 0u ? tot : 0.0f;\n"
        "    st->aux = fl == 0u ? aux : 0.0f;\n"
        "    st->peak = fl == 0u ? pk : 0.0f;\n"
        "    st->ssq = fl == 0u ? ssq : StatSsq{0.0f, 0.0f};\n"
        "    atomic_store_explicit(&st->counts[0], c0, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[1], c1, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[2], c2, memory_order_relaxed);\n"
        "    atomic_store_explicit(&st->counts[3], c3, memory_order_relaxed);\n"
        "    if (has_sum != 0u) {\n"
        "        sum_u[0] = as_type<uint>(st->total);\n"
        "        sum_u[1] = as_type<uint>(st->aux);\n"
        "        sum_u[2] = as_type<uint>(st->peak);\n"
        "        sum_u[3] = as_type<uint>(flags_to_fcode(fl));\n"
        "        sum_u[4] = c0;\n"
        "        sum_u[5] = c1;\n"
        "        sum_u[6] = c2;\n"
        "        sum_u[7] = c3;\n"
        "        sum_u[8] = mi;\n"
        "        sum_u[9] = as_type<uint>(st->ssq.sc);\n"
        "        sum_u[10] = as_type<uint>(st->ssq.ss);\n"
        "        sum_u[11] = fl;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_zero_u32(device uint *dst [[buffer(0)]],\n"
        "                          constant uint &cnt [[buffer(1)]],\n"
        "                          uint gid [[thread_position_in_grid]]) {\n"
        "    if (gid < cnt) dst[gid] = 0u;\n"
        "}\n"
        "\n"
        "static inline float gpu_softplus(float x) {\n"
        "    if (x > 30.0f) return x;\n"
        "    if (x < -30.0f) return exp(x);\n"
        "    return x > 0.0f ? (x + log(1.0f + exp(-x))) : log(1.0f + exp(x));\n"
        "}\n"
        "\n"
        "static inline float gpu_sigmoid(float x) {\n"
        "    if (x >= 0.0f) { float e = exp(-x); return 1.0f / (1.0f + e); }\n"
        "    float e = exp(x); return e / (1.0f + e);\n"
        "}\n"
        "\n"
        "// Fast accurate lgamma(y + 1) for y >= 0 (Lanczos approximation)\n"
        "static inline float gpu_lgamma1p(float y) {\n"
        "    if (y <= 1.0f && (y == 0.0f || y == 1.0f)) return 0.0f;\n"
        "    float z = y + 1.0f;\n"
        "    if (z < 10.0f) {\n"
        "        // Exact Stirling/Lanczos g=5 for positive z\n"
        "        float x = z - 1.0f;\n"
        "        float a = 1.000000000190015f\n"
        "                + 76.18009172947146f / (x + 1.0f)\n"
        "                - 86.50532032941677f / (x + 2.0f)\n"
        "                + 24.01409824083091f / (x + 3.0f)\n"
        "                - 1.231739572450155f / (x + 4.0f)\n"
        "                + 1.208650973866179e-3f / (x + 5.0f)\n"
        "                - 5.395239384953e-6f / (x + 6.0f);\n"
        "        float t = x + 5.5f;\n"
        "        return 0.9189385332046727f + (x + 0.5f) * log(t) - t + log(a);\n"
        "    }\n"
        "    float invz = 1.0f / z;\n"
        "    float invz2 = invz * invz;\n"
        "    return (z - 0.5f) * log(z) - z + 0.9189385332046727f +\n"
        "           invz * (0.083333333333f - invz2 * 0.00277777778f);\n"
        "}\n"
        "\n"
        "static inline float gpu_erfc_pos(float x) {\n"
        "    if (x <= 0.0f) return 1.0f;\n"
        "    if (x >= 10.0f) return 0.0f;\n"
        "    float t = 1.0f / fma(0.3275911f, x, 1.0f);\n"
        "    float poly = fma(t, 1.061405429f, -1.453152027f);\n"
        "    poly = fma(t, poly, 1.421413741f);\n"
        "    poly = fma(t, poly, -0.284496736f);\n"
        "    poly = fma(t, poly, 0.254829592f);\n"
        "    float r = (poly * t) * exp(-(x * x));\n"
        "    return clamp(r, 0.0f, 1.0f);\n"
        "}\n"
        "\n"
        "// ---- Op 1: Whole-Machine IRLS GLM ----\n"
        "static inline bool glm_obs_dev(uint fam, float eta, float y, float w,\n"
        "                               thread float &mu, thread float &s,\n"
        "                               thread float &W, thread float &ll,\n"
        "                               thread float &dev) {\n"
        "    if (!isfinite(eta)) return false;\n"
        "    if (fam == 0u) {\n"
        "        mu = eta; float r = y - mu;\n"
        "        s = w * r; W = w; dev = w * r * r;\n"
        "        ll = -0.5f * w * (r * r + STAT_LOG_2PI);\n"
        "    } else if (fam == 1u) {\n"
        "        float ec = clamp(eta, -30.0f, 30.0f);\n"
        "        mu = gpu_sigmoid(eta);\n"
        "        float muc = gpu_sigmoid(ec);\n"
        "        s = w * (y - mu);\n"
        "        W = w * fmax(muc * (1.0f - muc), 1e-12f);\n"
        "        float sp = gpu_softplus(eta);\n"
        "        ll = w * (y * eta - sp);\n"
        "        float sat = (y > 0.0f && y < 1.0f) ? (y * log(y) + (1.0f - y) * log(1.0f - y)) : 0.0f;\n"
        "        dev = 2.0f * w * fmax(0.0f, sat - (y * eta - sp));\n"
        "    } else if (fam == 2u) {\n"
        "        if (eta > 60.0f) return false;\n"
        "        mu = exp(eta); s = w * (y - mu);\n"
        "        W = w * fmax(mu, 1e-12f);\n"
        "        ll = w * (y * eta - mu - gpu_lgamma1p(y));\n"
        "        float d = (y > 0.0f ? y * (log(y) - eta) : 0.0f) - (y - mu);\n"
        "        dev = 2.0f * w * fmax(0.0f, d);\n"
        "    } else {\n"
        "        if (eta > 60.0f || eta < -60.0f) return false;\n"
        "        mu = exp(eta); float r = y / mu;\n"
        "        s = w * (r - 1.0f); W = w;\n"
        "        ll = -w * (r + eta);\n"
        "        float d = (r - 1.0f) - (log(y) - eta);\n"
        "        dev = 2.0f * w * fmax(0.0f, d);\n"
        "    }\n"
        "    return isfinite(mu) && isfinite(s) && isfinite(W) && isfinite(ll) && isfinite(dev);\n"
        "}\n"
        "\n"
        "// 100%-coalesced 32-lanes-per-row GLM eta + sw + score + ll/dev kernel.\n"
        "// - p.ls_step == 0 && p.cur_iter == 0: also validates X, y, w, off (NONFINITE > RANGE)\n"
        "// - p.ls_step == 1: line-search trial evaluation (writes sw_buf, g_part, ld_part, mu_out\n"
        "//   in the same coalesced pass so accepted beta skips eta_sw on the next iteration!)\n"
        "// - p.ls_step == 2: final refresh only if previous line-search was not accepted\n"
        "// - p.ls_step == 3: HETERO direct evaluation of beta without done_flag guard\n"
        "kernel void stat_glm_eta_sw(\n"
        "    device const float *X [[buffer(0)]], device const float *y [[buffer(1)]],\n"
        "    device const float *w [[buffer(2)]], device const float *off [[buffer(3)]],\n"
        "    device const float *beta [[buffer(4)]], device float *sw_buf [[buffer(5)]],\n"
        "    device float *g_part [[buffer(6)]], device float *ld_part [[buffer(7)]],\n"
        "    device float *mu_out [[buffer(8)]], device StatStatDev *st [[buffer(9)]],\n"
        "    constant StatGlmP &p [[buffer(10)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]], uint sl [[thread_index_in_simdgroup]]) {\n"
        "    const bool do_val = (p.ls_step == 0u && p.cur_iter == 0u);\n"
        "    if (!do_val && atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (p.ls_step == 0u && st->done_flag != 0u) return;\n"
        "    if (p.ls_step == 1u && (st->done_flag != 0u || st->ls_accepted != 0u)) return;\n"
        "    if (p.ls_step == 2u && st->ls_accepted != 0u) return;\n"
        "\n"
        "    const uint P = p.p, nb = p.n_blocks;\n"
        "    const uint span = p.i1 - p.i0;\n"
        "    const uint r0 = p.i0 + uint((ulong(span) * bid) / nb);\n"
        "    const uint r1 = p.i0 + uint((ulong(span) * (bid + 1u)) / nb);\n"
        "    const uint nch = (P + 31u) >> 5; // <= 8 since P <= 256\n"
        "\n"
        "    threadgroup float s_beta[256];\n"
        "    threadgroup float s_g4[4 * 256]; // 4 KiB per-simdgroup score accumulators\n"
        "    threadgroup float s_ll[4], s_dev[4];\n"
        "    threadgroup uint s_fl[4], s_obsbad[4];\n"
        "    for (uint j = tid; j < P; j += 128u) s_beta[j] = beta[j];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float my_g[8];\n"
        "    for (uint c = 0u; c < 8u; c++) my_g[c] = 0.0f;\n"
        "    float my_ll = 0.0f, my_dev = 0.0f;\n"
        "    uint my_fl = 0u, my_obsbad = 0u;\n"
        "\n"
        "    for (uint i = r0 + sg_id; i < r1; i += 4u) {\n"
        "        device const float *xi = X + size_t(i) * P;\n"
        "        float xr[8];\n"
        "        float dot_p = 0.0f;\n"
        "        uint x_nf = 0u;\n"
        "        for (uint c = 0u; c < nch; c++) {\n"
        "            uint col = c * 32u + sl;\n"
        "            float xv = col < P ? xi[col] : 0.0f;\n"
        "            xr[c] = xv;\n"
        "            if (do_val && col < P && !isfinite(xv)) x_nf = STAT_ST_NONFINITE;\n"
        "            dot_p = fma(xv, col < P ? s_beta[col] : 0.0f, dot_p);\n"
        "        }\n"
        "        float eta = simd_sum(dot_p);\n"
        "        uint row_fl = do_val ? simd_or(x_nf) : 0u;\n"
        "        float sw = 0.0f, sc = 0.0f;\n"
        "        if (sl == 0u) {\n"
        "            float yi = y[i];\n"
        "            float wi = p.has_w != 0u ? w[i] : 1.0f;\n"
        "            float oi = p.has_off != 0u ? off[i] : 0.0f;\n"
        "            if (do_val) {\n"
        "                if (!isfinite(yi)) row_fl |= STAT_ST_NONFINITE;\n"
        "                else {\n"
        "                    if (p.family == 1u && (yi < 0.0f || yi > 1.0f)) row_fl |= STAT_ST_RANGE;\n"
        "                    else if (p.family == 2u && yi < 0.0f) row_fl |= STAT_ST_RANGE;\n"
        "                    else if (p.family == 3u && !(yi > 0.0f)) row_fl |= STAT_ST_RANGE;\n"
        "                }\n"
        "                if (p.has_w != 0u) {\n"
        "                    if (!isfinite(wi)) row_fl |= STAT_ST_NONFINITE;\n"
        "                    else if (wi < 0.0f) row_fl |= STAT_ST_RANGE;\n"
        "                }\n"
        "                if (p.has_off != 0u && !isfinite(oi)) row_fl |= STAT_ST_NONFINITE;\n"
        "            }\n"
        "            my_fl |= row_fl;\n"
        "            if (row_fl == 0u) {\n"
        "                eta += oi;\n"
        "                float mu = 0.0f, s = 0.0f, W = 0.0f, ll = 0.0f, dv = 0.0f;\n"
        "                if (!glm_obs_dev(p.family, eta, yi, wi, mu, s, W, ll, dv)) {\n"
        "                    my_obsbad = 1u;\n"
        "                } else {\n"
        "                    sw = sqrt(W); sc = s;\n"
        "                    my_ll += ll; my_dev += dv;\n"
        "                    if (p.has_mu != 0u) mu_out[i] = mu;\n"
        "                }\n"
        "            }\n"
        "            sw_buf[i] = sw;\n"
        "        }\n"
        "        sc = simd_broadcast(sc, 0u);\n"
        "        for (uint c = 0u; c < nch; c++) my_g[c] = fma(sc, xr[c], my_g[c]);\n"
        "    }\n"
        "\n"
        "    for (uint c = 0u; c < nch; c++) {\n"
        "        uint col = c * 32u + sl;\n"
        "        if (col < P) s_g4[sg_id * 256u + col] = my_g[c];\n"
        "    }\n"
        "    if (sl == 0u) {\n"
        "        s_ll[sg_id] = my_ll; s_dev[sg_id] = my_dev;\n"
        "        s_fl[sg_id] = my_fl; s_obsbad[sg_id] = my_obsbad;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device float *gb = g_part + size_t(bid) * P;\n"
        "    for (uint j = tid; j < P; j += 128u) {\n"
        "        gb[j] = s_g4[j] + s_g4[256u + j] + s_g4[512u + j] + s_g4[768u + j];\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint fl = s_fl[0] | s_fl[1] | s_fl[2] | s_fl[3];\n"
        "        uint ob = s_obsbad[0] | s_obsbad[1] | s_obsbad[2] | s_obsbad[3];\n"
        "        if (fl != 0u) atomic_fetch_or_explicit(&st->status_flags, fl, memory_order_relaxed);\n"
        "        if (ob != 0u && p.ls_step != 1u) atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed);\n"
        "        float tot_ll = s_ll[0] + s_ll[1] + s_ll[2] + s_ll[3];\n"
        "        float tot_dev = s_dev[0] + s_dev[1] + s_dev[2] + s_dev[3];\n"
        "        ld_part[bid * 2u + 0u] = (ob != 0u || fl != 0u) ? NAN : tot_ll;\n"
        "        ld_part[bid * 2u + 1u] = (ob != 0u || fl != 0u) ? NAN : tot_dev;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Split-K 32x32 zero-spill, zero-bank-conflict simdgroup_float8x8 weighted Gram H_part\n"
        "// Linear lower-triangle grid (tri, ks), C[2][2], sA/sB[32*36] (no bank conflicts!), float4 loads!\n"
        "kernel void stat_glm_syrk_32(\n"
        "    device const float *X [[buffer(0)]], device const float *sw_buf [[buffer(1)]],\n"
        "    device float *H_part [[buffer(2)]], device StatStatDev *st [[buffer(3)]],\n"
        "    constant StatGlmP &p [[buffer(4)]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (p.ls_step == 0u && st->done_flag != 0u) return;\n"
        "    uint bx = uint(floor(0.5f * (sqrt(float(8u * bid.x + 1u)) - 1.0f)));\n"
        "    while (((bx + 1u) * (bx + 2u)) / 2u <= bid.x) bx++;\n"
        "    while ((bx * (bx + 1u)) / 2u > bid.x) bx--;\n"
        "    uint by = bid.x - (bx * (bx + 1u)) / 2u;\n"
        "    uint ks = bid.y;\n"
        "    const uint P = p.p;\n"
        "    const uint u0 = bx * 32u, v0 = by * 32u;\n"
        "    const uint span = p.i1 - p.i0;\n"
        "    const uint r0 = p.i0 + uint((ulong(span) * ks) / p.ksplits);\n"
        "    const uint r1 = p.i0 + uint((ulong(span) * (ks + 1u)) / p.ksplits);\n"
        "\n"
        "    alignas(16) threadgroup float sA[32 * 36], sB[32 * 36]; // stride 36: 16B aligned, 0 bank conflicts!\n"
        "    uint qm = (sg_id >> 1) * 16u, qn = (sg_id & 1u) * 16u;\n"
        "    uint r0_l = tid >> 3, c4 = (tid & 7u) * 4u;\n"
        "    const bool p_aligned = (p.x_align16 != 0u && (P & 3u) == 0u && u0 + 32u <= P);\n"
        "    simdgroup_float8x8 C[2][2];\n"
        "    for (uint i = 0u; i < 2u; i++)\n"
        "        for (uint j = 0u; j < 2u; j++) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "\n"
        "    for (uint rb = r0; rb < r1; rb += 32u) {\n"
        "        uint cnt = min(32u, r1 - rb);\n"
        "        float sw0 = r0_l < cnt ? sw_buf[rb + r0_l] : 0.0f;\n"
        "        float sw1 = (r0_l + 16u) < cnt ? sw_buf[rb + r0_l + 16u] : 0.0f;\n"
        "        if (p_aligned && cnt == 32u) {\n"
        "            *(threadgroup float4 *)(sA + r0_l * 36u + c4) = *(device const float4 *)(X + size_t(rb + r0_l) * P + u0 + c4) * sw0;\n"
        "            *(threadgroup float4 *)(sA + (r0_l + 16u) * 36u + c4) = *(device const float4 *)(X + size_t(rb + r0_l + 16u) * P + u0 + c4) * sw1;\n"
        "            if (by != bx) {\n"
        "                *(threadgroup float4 *)(sB + r0_l * 36u + c4) = *(device const float4 *)(X + size_t(rb + r0_l) * P + v0 + c4) * sw0;\n"
        "                *(threadgroup float4 *)(sB + (r0_l + 16u) * 36u + c4) = *(device const float4 *)(X + size_t(rb + r0_l + 16u) * P + v0 + c4) * sw1;\n"
        "            }\n"
        "        } else {\n"
        "            for (uint t = 0u; t < 2u; t++) {\n"
        "                uint rr = r0_l + t * 16u;\n"
        "                float sw = t == 0u ? sw0 : sw1;\n"
        "                for (uint d = 0u; d < 4u; d++) {\n"
        "                    uint cc = c4 + d;\n"
        "                    sA[rr * 36u + cc] = (rr < cnt && u0 + cc < P) ? (sw * X[size_t(rb + rr) * P + u0 + cc]) : 0.0f;\n"
        "                    if (by != bx) sB[rr * 36u + cc] = (rr < cnt && v0 + cc < P) ? (sw * X[size_t(rb + rr) * P + v0 + cc]) : 0.0f;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        threadgroup const float *Bp = (by == bx) ? sA : sB;\n"
        "        for (uint k = 0u; k < 32u; k += 8u) {\n"
        "            simdgroup_float8x8 Am[2], Bm[2];\n"
        "            simdgroup_load(Am[0], sA + k * 36u + qm, 36u, ulong2(0, 0), true);\n"
        "            simdgroup_load(Am[1], sA + k * 36u + qm + 8u, 36u, ulong2(0, 0), true);\n"
        "            simdgroup_load(Bm[0], Bp + k * 36u + qn, 36u, ulong2(0, 0), false);\n"
        "            simdgroup_load(Bm[1], Bp + k * 36u + qn + 8u, 36u, ulong2(0, 0), false);\n"
        "            simdgroup_multiply_accumulate(C[0][0], Am[0], Bm[0], C[0][0]);\n"
        "            simdgroup_multiply_accumulate(C[0][1], Am[0], Bm[1], C[0][1]);\n"
        "            simdgroup_multiply_accumulate(C[1][0], Am[1], Bm[0], C[1][0]);\n"
        "            simdgroup_multiply_accumulate(C[1][1], Am[1], Bm[1], C[1][1]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    simdgroup_store(C[0][0], sB + qm * 32u + qn, 32u);\n"
        "    simdgroup_store(C[0][1], sB + qm * 32u + qn + 8u, 32u);\n"
        "    simdgroup_store(C[1][0], sB + (qm + 8u) * 32u + qn, 32u);\n"
        "    simdgroup_store(C[1][1], sB + (qm + 8u) * 32u + qn + 8u, 32u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device float *Hp = H_part + size_t(ks) * P * P;\n"
        "    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "        uint r = idx >> 5, c = idx & 31u;\n"
        "        if (u0 + r < P && v0 + c < P) Hp[size_t(u0 + r) * P + (v0 + c)] = sB[idx];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Reduces GLM partials, runs Cholesky + Newton step, or accepts line-search\n"
        "// p.ls_step == 0: reduce H,g,ll,dev -> solve step -> set beta_tr = beta + step\n"
        "// p.ls_step == 1: evaluate trial deviance; accept or halve alpha\n"
        "// p.ls_step == 2: final SE / Wald z / metrics writeout\n"
        "kernel void stat_glm_reduce_step(\n"
        "    device const float *H_part [[buffer(0)]], device const float *g_part [[buffer(1)]],\n"
        "    device const float *ld_part [[buffer(2)]], device float *H_full [[buffer(3)]],\n"
        "    device float *beta [[buffer(4)]], device float *beta_tr [[buffer(5)]],\n"
        "    device float *step_buf [[buffer(6)]], device float *se_out [[buffer(7)]],\n"
        "    device float *z_out [[buffer(8)]], device float *met_out [[buffer(9)]],\n"
        "    device StatStatDev *st [[buffer(10)]], constant StatGlmP &p [[buffer(11)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint P = p.p, nb = p.n_blocks, ks = p.ksplits;\n"
        "    threadgroup float s_g[256], s_x[256];\n"
        "    threadgroup float s_ll, s_dev;\n"
        "    threadgroup uint s_bad;\n"
        "    if (p.ls_step == 1u) {\n"
        "        if (st->done_flag != 0u || st->ls_accepted != 0u) return;\n"
        "        if (tid == 0u) {\n"
        "            float ll = 0.0f, dev = 0.0f, b2 = 0.0f;\n"
        "            bool ok = true;\n"
        "            for (uint b = 0u; b < nb; b++) {\n"
        "                float lb = ld_part[b * 2u], db = ld_part[b * 2u + 1u];\n"
        "                if (!isfinite(lb) || !isfinite(db)) ok = false;\n"
        "                ll += lb; dev += db;\n"
        "            }\n"
        "            for (uint j = 0u; j < P; j++) {\n"
        "                float bj = beta_tr[j];\n"
        "                if (!isfinite(bj)) ok = false;\n"
        "                b2 = fma(bj, bj, b2);\n"
        "            }\n"
        "            float new_obj = 0.5f * dev + 0.5f * p.l2_penalty * b2;\n"
        "            if (ok && isfinite(new_obj) && new_obj <= st->cur_obj + 1e-5f * (1.0f + fabs(st->cur_obj))) {\n"
        "                float max_step = 0.0f, max_b = 1.0f;\n"
        "                for (uint j = 0u; j < P; j++) {\n"
        "                    float d = fabs(beta_tr[j] - beta[j]);\n"
        "                    beta[j] = beta_tr[j];\n"
        "                    max_step = fmax(max_step, d);\n"
        "                    max_b = fmax(max_b, fabs(beta[j]));\n"
        "                }\n"
        "                st->cur_obj = new_obj; st->cur_ll = ll; st->cur_dev = dev;\n"
        "                st->ls_accepted = 1u;\n"
        "                atomic_store_explicit(&st->max_iters, p.cur_iter + 1u, memory_order_relaxed);\n"
        "                if ((p.family == 0u && p.alpha_ls == 1.0f) || max_step <= p.tol * max_b) {\n"
        "                    st->done_flag = 1u;\n"
        "                }\n"
        "            } else {\n"
        "                float next_a = 0.5f * p.alpha_ls;\n"
        "                for (uint j = 0u; j < P; j++) beta_tr[j] = fma(next_a, step_buf[j], beta[j]);\n"
        "                if (p.alpha_ls <= 0.13f) st->done_flag = 1u;\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (p.ls_step == 0u && st->done_flag != 0u) return;\n"
        "    // Reduce H_part (over ks splits) -> H_full and g_part (over nb) -> s_g across 64 threads\n"
        "    for (uint idx = tid; idx < P * P; idx += 64u) {\n"
        "        uint r = idx / P, c = idx - r * P;\n"
        "        uint lo = max(r, c), hi = min(r, c);\n"
        "        float s = 0.0f;\n"
        "        for (uint b = 0u; b < ks; b++) s += H_part[size_t(b) * P * P + size_t(lo) * P + hi];\n"
        "        if (r == c) s += p.l2_penalty;\n"
        "        H_full[idx] = s;\n"
        "    }\n"
        "    for (uint j = tid; j < P; j += 64u) {\n"
        "        float s = 0.0f;\n"
        "        for (uint b = 0u; b < nb; b++) s += g_part[size_t(b) * P + j];\n"
        "        s_g[j] = s - p.l2_penalty * beta[j];\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float ll = 0.0f, dev = 0.0f;\n"
        "        for (uint b = 0u; b < nb; b++) { ll += ld_part[b * 2u]; dev += ld_part[b * 2u + 1u]; }\n"
        "        s_ll = ll; s_dev = dev; s_bad = 0u;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        if (!isfinite(s_ll) || !isfinite(s_dev)) s_bad = STAT_ST_NONFINITE;\n"
        "        if (p.cur_iter == 0u && p.ls_step == 0u) {\n"
        "            st->cur_ll = s_ll; st->cur_dev = s_dev; st->cur_obj = 0.5f * s_dev;\n"
        "        }\n"
        "    }\n"
        "    // In-place Cholesky H_full = L L^T (row-parallel across 64 threads)\n"
        "    for (uint k = 0u; k < P; k++) {\n"
        "        if (tid == 0u) {\n"
        "            float d = H_full[k * P + k];\n"
        "            if (!isfinite(d)) s_bad |= STAT_ST_NONFINITE;\n"
        "            else if (!(d > 0.0f)) s_bad |= STAT_ST_RANGE;\n"
        "            else H_full[k * P + k] = sqrt(d);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (s_bad != 0u) break;\n"
        "        float lkk = H_full[k * P + k];\n"
        "        for (uint i = k + 1u + tid; i < P; i += 64u) H_full[i * P + k] /= lkk;\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint i = k + 1u + tid; i < P; i += 64u) {\n"
        "            float lik = H_full[i * P + k];\n"
        "            for (uint j = k + 1u; j <= i; j++) H_full[i * P + j] = fma(-lik, H_full[j * P + k], H_full[i * P + j]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (s_bad != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, s_bad, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    if (p.ls_step == 2u) {\n"
        "        // Compute exact SE = sqrt(diag((L L^T)^{-1})) in parallel across columns\n"
        "        if (p.has_se != 0u || p.has_z != 0u) {\n"
        "            for (uint col = tid; col < P; col += 64u) {\n"
        "                float zc[256];\n"
        "                float d0 = 1.0f / H_full[col * P + col];\n"
        "                zc[col] = d0;\n"
        "                float acc = d0 * d0;\n"
        "                for (uint i = col + 1u; i < P; i++) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint k = col; k < i; k++) s = fma(-H_full[i * P + k], zc[k], s);\n"
        "                    float v = s / H_full[i * P + i];\n"
        "                    zc[i] = v; acc = fma(v, v, acc);\n"
        "                }\n"
        "                float se = sqrt(fmax(acc, 0.0f));\n"
        "                if (p.has_se != 0u) se_out[col] = se;\n"
        "                if (p.has_z != 0u) z_out[col] = se > 0.0f ? (beta[col] / se) : 0.0f;\n"
        "            }\n"
        "        }\n"
        "        if (tid == 0u) {\n"
        "            st->cur_ll = s_ll; st->cur_dev = s_dev;\n"
        "            if (p.has_met != 0u) {\n"
        "                met_out[0] = s_ll;\n"
        "                met_out[1] = s_dev;\n"
        "                met_out[2] = -2.0f * s_ll + 2.0f * float(P);\n"
        "                met_out[3] = float(atomic_load_explicit(&st->max_iters, memory_order_relaxed));\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    // Solve L L^T step = s_g on tid 0\n"
        "    if (tid == 0u) {\n"
        "        for (uint i = 0u; i < P; i++) {\n"
        "            float s = s_g[i];\n"
        "            for (uint k = 0u; k < i; k++) s = fma(-H_full[i * P + k], s_x[k], s);\n"
        "            s_x[i] = s / H_full[i * P + i];\n"
        "        }\n"
        "        for (uint ii = P; ii > 0u; ii--) {\n"
        "            uint i = ii - 1u;\n"
        "            float s = s_x[i];\n"
        "            for (uint k = i + 1u; k < P; k++) s = fma(-H_full[k * P + i], s_x[k], s);\n"
        "            s_x[i] = s / H_full[i * P + i];\n"
        "            step_buf[i] = s_x[i];\n"
        "            beta_tr[i] = beta[i] + s_x[i];\n"
        "        }\n"
        "        st->ls_accepted = 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_glm_summary(\n"
        "    device const float *beta [[buffer(0)]], device StatStatDev *st [[buffer(1)]],\n"
        "    device uint *sum_u [[buffer(2)]], constant StatGlmP &p [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float spk[64];\n"
        "    threadgroup StatSsq ssq_t[64];\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float lp = 0.0f; StatSsq lq = {0.0f, 0.0f};\n"
        "    if (fl == 0u) {\n"
        "        for (uint j = tid; j < p.p; j += 64u) {\n"
        "            float v = beta[j];\n"
        "            if (!isfinite(v)) atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed);\n"
        "            else { lp = fmax(lp, fabs(v)); lq = ssq_add(lq, v); }\n"
        "        }\n"
        "    }\n"
        "    spk[tid] = lp; ssq_t[tid] = lq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 32u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) { spk[tid] = fmax(spk[tid], spk[tid + s]); ssq_t[tid] = ssq_merge(ssq_t[tid], ssq_t[tid + s]); }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        write_summary(st, sum_u, p.has_sum, st->cur_ll, st->cur_dev, spk[0], ssq_t[0],\n"
        "                      p.n, p.p, 0u, 0u);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Op 2: Strong-Rule Coordinate-Descent Elastic-Net Path ----\n"
        "kernel void stat_enet_validate(\n"
        "    device const float *lam [[buffer(0)]], device StatStatDev *st [[buffer(1)]],\n"
        "    constant StatEnetP &p [[buffer(2)]],\n"
        "    uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {\n"
        "    uint fl = 0u;\n"
        "    for (uint l = gid; l < p.L; l += gsz) {\n"
        "        float v = lam[l];\n"
        "        if (!isfinite(v)) fl |= STAT_ST_NONFINITE;\n"
        "        else if (!(v > 0.0f)) fl |= STAT_ST_RANGE;\n"
        "    }\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&st->status_flags, fl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// Split-K 32x32 zero-spill, zero-bank-conflict simdgroup_float8x8 Gram builder\n"
        "// Linear lower-triangle grid (tri, ks), C[2][2], sA/sB[32*36], float4 coalesced loads!\n"
        "kernel void stat_enet_syrk_32(\n"
        "    device const float *X [[buffer(0)]], device float *G_part [[buffer(1)]],\n"
        "    device StatStatDev *st [[buffer(2)]], constant StatEnetP &p [[buffer(3)]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint bx = uint(floor(0.5f * (sqrt(float(8u * bid.x + 1u)) - 1.0f)));\n"
        "    while (((bx + 1u) * (bx + 2u)) / 2u <= bid.x) bx++;\n"
        "    while ((bx * (bx + 1u)) / 2u > bid.x) bx--;\n"
        "    uint by = bid.x - (bx * (bx + 1u)) / 2u;\n"
        "    uint ks = bid.y;\n"
        "    const uint P = p.p;\n"
        "    const uint u0 = bx * 32u, v0 = by * 32u;\n"
        "    const uint span = p.i1 - p.i0;\n"
        "    const uint r0 = p.i0 + uint((ulong(span) * ks) / p.ksplits);\n"
        "    const uint r1 = p.i0 + uint((ulong(span) * (ks + 1u)) / p.ksplits);\n"
        "\n"
        "    alignas(16) threadgroup float sA[32 * 36], sB[32 * 36]; // stride 36: 16B aligned, 0 bank conflicts!\n"
        "    uint qm = (sg_id >> 1) * 16u, qn = (sg_id & 1u) * 16u;\n"
        "    uint r0_l = tid >> 3, c4 = (tid & 7u) * 4u;\n"
        "    const bool p_aligned = (p.x_align16 != 0u && (P & 3u) == 0u && u0 + 32u <= P);\n"
        "    simdgroup_float8x8 C[2][2];\n"
        "    for (uint i = 0u; i < 2u; i++)\n"
        "        for (uint j = 0u; j < 2u; j++) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "\n"
        "    for (uint rb = r0; rb < r1; rb += 32u) {\n"
        "        uint cnt = min(32u, r1 - rb);\n"
        "        if (p_aligned && cnt == 32u) {\n"
        "            *(threadgroup float4 *)(sA + r0_l * 36u + c4) = *(device const float4 *)(X + size_t(rb + r0_l) * P + u0 + c4);\n"
        "            *(threadgroup float4 *)(sA + (r0_l + 16u) * 36u + c4) = *(device const float4 *)(X + size_t(rb + r0_l + 16u) * P + u0 + c4);\n"
        "            if (by != bx) {\n"
        "                *(threadgroup float4 *)(sB + r0_l * 36u + c4) = *(device const float4 *)(X + size_t(rb + r0_l) * P + v0 + c4);\n"
        "                *(threadgroup float4 *)(sB + (r0_l + 16u) * 36u + c4) = *(device const float4 *)(X + size_t(rb + r0_l + 16u) * P + v0 + c4);\n"
        "            }\n"
        "        } else {\n"
        "            for (uint t = 0u; t < 2u; t++) {\n"
        "                uint rr = r0_l + t * 16u;\n"
        "                for (uint d = 0u; d < 4u; d++) {\n"
        "                    uint cc = c4 + d;\n"
        "                    sA[rr * 36u + cc] = (rr < cnt && u0 + cc < P) ? X[size_t(rb + rr) * P + u0 + cc] : 0.0f;\n"
        "                    if (by != bx) sB[rr * 36u + cc] = (rr < cnt && v0 + cc < P) ? X[size_t(rb + rr) * P + v0 + cc] : 0.0f;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        threadgroup const float *Bp = (by == bx) ? sA : sB;\n"
        "        for (uint k = 0u; k < 32u; k += 8u) {\n"
        "            simdgroup_float8x8 Am[2], Bm[2];\n"
        "            simdgroup_load(Am[0], sA + k * 36u + qm, 36u, ulong2(0, 0), true);\n"
        "            simdgroup_load(Am[1], sA + k * 36u + qm + 8u, 36u, ulong2(0, 0), true);\n"
        "            simdgroup_load(Bm[0], Bp + k * 36u + qn, 36u, ulong2(0, 0), false);\n"
        "            simdgroup_load(Bm[1], Bp + k * 36u + qn + 8u, 36u, ulong2(0, 0), false);\n"
        "            simdgroup_multiply_accumulate(C[0][0], Am[0], Bm[0], C[0][0]);\n"
        "            simdgroup_multiply_accumulate(C[0][1], Am[0], Bm[1], C[0][1]);\n"
        "            simdgroup_multiply_accumulate(C[1][0], Am[1], Bm[0], C[1][0]);\n"
        "            simdgroup_multiply_accumulate(C[1][1], Am[1], Bm[1], C[1][1]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    simdgroup_store(C[0][0], sB + qm * 32u + qn, 32u);\n"
        "    simdgroup_store(C[0][1], sB + qm * 32u + qn + 8u, 32u);\n"
        "    simdgroup_store(C[1][0], sB + (qm + 8u) * 32u + qn, 32u);\n"
        "    simdgroup_store(C[1][1], sB + (qm + 8u) * 32u + qn + 8u, 32u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device float *Gp = G_part + size_t(ks) * P * P;\n"
        "    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "        uint r = idx >> 5, c = idx & 31u;\n"
        "        if (u0 + r < P && v0 + c < P) Gp[size_t(u0 + r) * P + (v0 + c)] = sB[idx];\n"
        "    }\n"
        "}\n"
        "\n"
        "// 100%-coalesced row-major c_part = X^T y, xm_part = sum(X), ym_part = sum(y)\n"
        "// + fused finiteness validation of X[i0:i1] and y[i0:i1]!\n"
        "// Grid = (div_up(P, 32), n_vblocks), TG = 128 (4 rows x 32 cols)\n"
        "kernel void stat_enet_vec(\n"
        "    device const float *X [[buffer(0)]], device const float *y [[buffer(1)]],\n"
        "    device float *c_part [[buffer(2)]], device float *xm_part [[buffer(3)]],\n"
        "    device float *ym_part [[buffer(4)]], device StatStatDev *st [[buffer(5)]],\n"
        "    constant StatEnetP &p [[buffer(6)]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    const uint P = p.p, nb = p.n_vblocks;\n"
        "    const uint r_loc = tid >> 5, c_loc = tid & 31u;\n"
        "    const uint col = bid.x * 32u + c_loc;\n"
        "    const uint span = p.i1 - p.i0;\n"
        "    const uint r0 = p.i0 + uint((ulong(span) * bid.y) / nb);\n"
        "    const uint r1 = p.i0 + uint((ulong(span) * (bid.y + 1u)) / nb);\n"
        "\n"
        "    threadgroup float sc[4 * 32], sx[4 * 32], sy[4];\n"
        "    threadgroup uint sfl[4];\n"
        "    float ac = 0.0f, ax = 0.0f, ay = 0.0f;\n"
        "    uint fl = 0u;\n"
        "    for (uint i = r0 + r_loc; i < r1; i += 4u) {\n"
        "        float yi = y[i];\n"
        "        if (bid.x == 0u && c_loc == 0u) {\n"
        "            if (!isfinite(yi)) fl |= STAT_ST_NONFINITE;\n"
        "            ay += yi;\n"
        "        }\n"
        "        if (col < P) {\n"
        "            float xv = X[size_t(i) * P + col];\n"
        "            if (!isfinite(xv)) fl |= STAT_ST_NONFINITE;\n"
        "            ac = fma(xv, yi, ac);\n"
        "            ax += xv;\n"
        "        }\n"
        "    }\n"
        "    sc[tid] = ac; sx[tid] = ax;\n"
        "    uint sg_fl = simd_or(fl);\n"
        "    if (c_loc == 0u) { sy[r_loc] = ay; sfl[r_loc] = sg_fl; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid < 32u && col < P) {\n"
        "        c_part[size_t(bid.y) * P + col] = sc[tid] + sc[32u + tid] + sc[64u + tid] + sc[96u + tid];\n"
        "        xm_part[size_t(bid.y) * P + col] = sx[tid] + sx[32u + tid] + sx[64u + tid] + sx[96u + tid];\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint all_fl = sfl[0] | sfl[1] | sfl[2] | sfl[3];\n"
        "        if (all_fl != 0u) atomic_fetch_or_explicit(&st->status_flags, all_fl, memory_order_relaxed);\n"
        "        if (bid.x == 0u) ym_part[bid.y] = sy[0] + sy[1] + sy[2] + sy[3];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Reduces K-splits & vec-blocks into symmetric normalized G[P*P] & optional standardization\n"
        "kernel void stat_enet_finalize_gram(\n"
        "    device const float *G_part [[buffer(0)]], device float *G_full [[buffer(1)]],\n"
        "    device const float *c_part [[buffer(2)]], device const float *xm_part [[buffer(3)]],\n"
        "    device const float *ym_part [[buffer(4)]], device float *c_vec [[buffer(5)]],\n"
        "    device float *x_mean [[buffer(6)]], device float *x_std [[buffer(7)]],\n"
        "    device float *y_mean [[buffer(8)]], device StatStatDev *st [[buffer(9)]],\n"
        "    constant StatEnetP &p [[buffer(10)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint P = p.p, nb = p.n_vblocks;\n"
        "    const float fn = float(p.n);\n"
        "    if (gid < P) {\n"
        "        float gdd = 0.0f;\n"
        "        for (uint ks = 0u; ks < p.ksplits; ks++) gdd += G_part[size_t(ks) * P * P + size_t(gid) * P + gid];\n"
        "        float csum = 0.0f, xsum = 0.0f, ysum = 0.0f;\n"
        "        for (uint b = 0u; b < nb; b++) {\n"
        "            csum += c_part[size_t(b) * P + gid];\n"
        "            xsum += xm_part[size_t(b) * P + gid];\n"
        "            ysum += ym_part[b];\n"
        "        }\n"
        "        float m = xsum / fn;\n"
        "        x_mean[gid] = p.standardize != 0u ? m : 0.0f;\n"
        "        float ym = ysum / fn;\n"
        "        if (gid == 0u) { y_mean[0] = ysum; y_mean[1] = ym; }\n"
        "        if (p.standardize != 0u) {\n"
        "            float v = (gdd / fn) - m * m;\n"
        "            float sd = v > 1e-12f ? sqrt(v) : 0.0f;\n"
        "            x_std[gid] = sd;\n"
        "            c_vec[gid] = sd > 0.0f ? (((csum / fn) - m * ym) / sd) : 0.0f;\n"
        "        } else {\n"
        "            x_std[gid] = 1.0f;\n"
        "            c_vec[gid] = csum / fn;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_enet_finalize_gram2(\n"
        "    device const float *G_part [[buffer(0)]], device float *G_full [[buffer(1)]],\n"
        "    device const float *x_mean [[buffer(2)]], device const float *x_std [[buffer(3)]],\n"
        "    device StatStatDev *st [[buffer(4)]], constant StatEnetP &p [[buffer(5)]],\n"
        "    uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint P = p.p;\n"
        "    uint u = gid.x, v = gid.y;\n"
        "    if (u >= P || v > u) return;\n"
        "    float s = 0.0f;\n"
        "    for (uint ks = 0u; ks < p.ksplits; ks++) s += G_part[size_t(ks) * P * P + size_t(u) * P + v];\n"
        "    float val = s / float(p.n);\n"
        "    if (p.standardize != 0u) {\n"
        "        float su = x_std[u], sv = x_std[v];\n"
        "        val = (su > 0.0f && sv > 0.0f) ? (((val - x_mean[u] * x_mean[v]) / su) / sv) : 0.0f;\n"
        "    }\n"
        "    G_full[size_t(u) * P + v] = val;\n"
        "    G_full[size_t(v) * P + u] = val;\n"
        "}\n"
        "\n"
        "// Parallel strong-rule active-set Coordinate Descent over all L lambdas\n"
        "// Keeps beta[P] & grad[P] in TG SRAM (P <= 2048 -> 16 KiB total)!\n"
        "kernel void stat_enet_cd_solve(\n"
        "    device const float *G [[buffer(0)]], device const float *c_vec [[buffer(1)]],\n"
        "    device const float *lam [[buffer(2)]], device const float *x_mean [[buffer(3)]],\n"
        "    device const float *x_std [[buffer(4)]], device const float *y_mean [[buffer(5)]],\n"
        "    device float *beta_path [[buffer(6)]], device float *icpt_out [[buffer(7)]],\n"
        "    device uint *iters_out [[buffer(8)]], device StatStatDev *st [[buffer(9)]],\n"
        "    constant StatEnetP &p [[buffer(10)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint P = p.p, L = p.L;\n"
        "    threadgroup float s_beta[2048], s_grad[2048];\n"
        "    threadgroup ushort s_act[2048];\n"
        "    threadgroup uchar s_in[2048];\n"
        "    threadgroup uint s_nact, s_viol, s_bad;\n"
        "    threadgroup float s_delta, s_maxd;\n"
        "    for (uint j = tid; j < P; j += 256u) {\n"
        "        s_beta[j] = 0.0f; s_grad[j] = c_vec[j]; s_in[j] = 0u;\n"
        "    }\n"
        "    if (tid == 0u) { s_nact = 0u; s_bad = 0u; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint max_it_seen = 0u;\n"
        "    float kkt_tol = fmax(p.tol, 1e-5f);\n"
        "    float ym = y_mean[1];\n"
        "    for (uint l = 0u; l < L; l++) {\n"
        "        float lam_l = lam[l];\n"
        "        float l1 = lam_l * p.alpha;\n"
        "        float l2 = lam_l * (1.0f - p.alpha);\n"
        "        if (tid == 0u) {\n"
        "            float thr = (l > 0u && lam_l <= lam[l - 1u]) ? fmax(0.0f, p.alpha * (2.0f * lam_l - lam[l - 1u])) : l1;\n"
        "            for (uint j = 0u; j < P; j++) {\n"
        "                if (s_in[j] == 0u && fabs(s_grad[j]) >= thr) {\n"
        "                    s_in[j] = 1u; s_act[s_nact++] = ushort(j);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint it_l = 0u;\n"
        "        for (;;) {\n"
        "            while (it_l < p.max_iters) {\n"
        "                if (tid == 0u) s_maxd = 0.0f;\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                uint na = s_nact;\n"
        "                for (uint ai = 0u; ai < na; ai++) {\n"
        "                    uint j = uint(s_act[ai]);\n"
        "                    if (tid == 0u) {\n"
        "                        float g_jj = G[size_t(j) * P + j];\n"
        "                        float denom = g_jj + l2;\n"
        "                        float dl = 0.0f;\n"
        "                        if ((p.standardize == 0u || x_std[j] > 0.0f) && denom > 0.0f) {\n"
        "                            float ob = s_beta[j];\n"
        "                            float z = fma(g_jj, ob, s_grad[j]);\n"
        "                            float stv = z > l1 ? (z - l1) : (z < -l1 ? (z + l1) : 0.0f);\n"
        "                            float nb = stv / denom;\n"
        "                            dl = nb - ob;\n"
        "                            s_beta[j] = nb;\n"
        "                            s_maxd = fmax(s_maxd, fabs(dl));\n"
        "                        }\n"
        "                        s_delta = dl;\n"
        "                    }\n"
        "                    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    float dl = s_delta;\n"
        "                    if (dl != 0.0f) {\n"
        "                        device const float *Gj = G + size_t(j) * P;\n"
        "                        for (uint k = tid; k < P; k += 256u) s_grad[k] = fma(-dl, Gj[k], s_grad[k]);\n"
        "                        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                    }\n"
        "                }\n"
        "                it_l++;\n"
        "                if (s_maxd <= p.tol) break;\n"
        "            }\n"
        "            // Refresh exact gradient grad = c - G * beta in parallel\n"
        "            uint na = s_nact;\n"
        "            for (uint k = tid; k < P; k += 256u) {\n"
        "                float g_k = c_vec[k];\n"
        "                for (uint ai = 0u; ai < na; ai++) {\n"
        "                    uint j = uint(s_act[ai]);\n"
        "                    float bj = s_beta[j];\n"
        "                    if (bj != 0.0f) g_k = fma(-bj, G[size_t(j) * P + k], g_k);\n"
        "                }\n"
        "                s_grad[k] = g_k;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            // Exact full-feature KKT verification\n"
        "            if (tid == 0u) {\n"
        "                uint v = 0u;\n"
        "                for (uint j = 0u; j < P; j++) {\n"
        "                    if (p.standardize != 0u && x_std[j] == 0.0f) continue;\n"
        "                    float bj = s_beta[j];\n"
        "                    if (bj == 0.0f) {\n"
        "                        if (fabs(s_grad[j]) > l1 + kkt_tol) {\n"
        "                            if (s_in[j] == 0u) { s_in[j] = 1u; s_act[s_nact++] = ushort(j); }\n"
        "                            v++;\n"
        "                        }\n"
        "                    } else {\n"
        "                        float sg = bj > 0.0f ? 1.0f : -1.0f;\n"
        "                        if (fabs(s_grad[j] - l2 * bj - l1 * sg) > kkt_tol * (1.0f + fabs(bj))) v++;\n"
        "                    }\n"
        "                }\n"
        "                s_viol = v;\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "            if (s_viol == 0u || it_l >= p.max_iters) break;\n"
        "        }\n"
        "        if (it_l > max_it_seen) max_it_seen = it_l;\n"
        "        if (tid == 0u && p.has_iters != 0u) iters_out[l] = it_l;\n"
        "        device float *dst = beta_path + size_t(l) * P;\n"
        "        for (uint j = tid; j < P; j += 256u) {\n"
        "            float bj = s_beta[j];\n"
        "            if (p.standardize != 0u) bj = x_std[j] > 0.0f ? (bj / x_std[j]) : 0.0f;\n"
        "            if (!isfinite(bj)) s_bad = 1u;\n"
        "            dst[j] = bj;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u && p.has_icpt != 0u) {\n"
        "            float ic = p.standardize != 0u ? ym : 0.0f;\n"
        "            if (p.standardize != 0u) {\n"
        "                for (uint j = 0u; j < P; j++) ic = fma(-x_mean[j], dst[j], ic);\n"
        "            }\n"
        "            icpt_out[l] = ic;\n"
        "        }\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        if (s_bad != 0u) atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed);\n"
        "        atomic_store_explicit(&st->max_iters, max_it_seen, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_enet_summary(\n"
        "    device const float *bp [[buffer(0)]], device StatStatDev *st [[buffer(1)]],\n"
        "    device uint *sum_u [[buffer(2)]], constant StatEnetP &p [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float stot[256], spk[256];\n"
        "    threadgroup StatSsq ssq_t[256];\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float lt = 0.0f, lp = 0.0f; StatSsq lq = {0.0f, 0.0f};\n"
        "    if (fl == 0u) {\n"
        "        size_t tot = size_t(p.L) * p.p;\n"
        "        for (size_t i = tid; i < tot; i += 256u) {\n"
        "            float v = bp[i];\n"
        "            lt += v; lp = fmax(lp, fabs(v)); lq = ssq_add(lq, v);\n"
        "        }\n"
        "    }\n"
        "    stot[tid] = lt; spk[tid] = lp; ssq_t[tid] = lq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) {\n"
        "            stot[tid] += stot[tid + s]; spk[tid] = fmax(spk[tid], spk[tid + s]);\n"
        "            ssq_t[tid] = ssq_merge(ssq_t[tid], ssq_t[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        write_summary(st, sum_u, p.has_sum, stot[0], spk[0], spk[0], ssq_t[0],\n"
        "                      p.n, p.p, p.L, 0u);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 2: Cox Survival + Spatial Kriging
// ---------------------------------------------------------------------------

static NSString *stat_metal_source_part2(void)
{
    static const char src[] =
        "// ---- Op 3: Whole-Machine Cox Proportional-Hazards Survival ----\n"
        "static inline uint gpu_float_asc_key(float f) {\n"
        "    uint u = (f == 0.0f) ? 0u : as_type<uint>(f);\n"
        "    uint mask = (u & 0x80000000u) ? 0xFFFFFFFFu : 0x80000000u;\n"
        "    return u ^ mask;\n"
        "}\n"
        "\n"
        "kernel void stat_cox_validate(\n"
        "    device const float *X [[buffer(0)]], device const float *tm [[buffer(1)]],\n"
        "    device const uint *ev [[buffer(2)]], device float *xsum_part [[buffer(3)]],\n"
        "    device StatStatDev *st [[buffer(4)]], constant StatCoxP &p [[buffer(5)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    const uint P = p.p, nb = p.n_wblocks;\n"
        "    const uint r0 = uint((ulong(p.n) * bid) / nb);\n"
        "    const uint r1 = uint((ulong(p.n) * (bid + 1u)) / nb);\n"
        "    threadgroup float sx[128];\n"
        "    threadgroup uint sfl[128], sev[128];\n"
        "    for (uint j = tid; j < P; j += 128u) sx[j] = 0.0f;\n"
        "    uint fl = 0u, evc = 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = r0 + tid; i < r1; i += 128u) {\n"
        "        if (!isfinite(tm[i])) fl |= STAT_ST_NONFINITE;\n"
        "        uint e = ev[i];\n"
        "        if (e > 1u) fl |= STAT_ST_RANGE;\n"
        "        else evc += e;\n"
        "        device const float *xi = X + size_t(i) * P;\n"
        "        for (uint j = 0u; j < P; j++) if (!isfinite(xi[j])) { fl |= STAT_ST_NONFINITE; break; }\n"
        "    }\n"
        "    sfl[tid] = fl; sev[tid] = evc;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint j = tid; j < P; j += 128u) {\n"
        "        float s = 0.0f;\n"
        "        for (uint i = r0; i < r1; i++) s += X[size_t(i) * P + j];\n"
        "        sx[j] = s;\n"
        "    }\n"
        "    for (uint s = 64u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) { sfl[tid] |= sfl[tid + s]; sev[tid] += sev[tid + s]; }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    for (uint j = tid; j < P; j += 128u) xsum_part[size_t(bid) * P + j] = sx[j];\n"
        "    if (tid == 0u) {\n"
        "        if (sfl[0] != 0u) atomic_fetch_or_explicit(&st->status_flags, sfl[0], memory_order_relaxed);\n"
        "        if (sev[0] != 0u) atomic_fetch_add_explicit(&st->counts[1], sev[0], memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_cox_mean_fin(\n"
        "    device const float *xsum_part [[buffer(0)]], device float *xmean [[buffer(1)]],\n"
        "    device uint *idx_a [[buffer(2)]], device const uint *ev [[buffer(3)]],\n"
        "    device StatStatDev *st [[buffer(4)]], constant StatCoxP &p [[buffer(5)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (tid == 0u) {\n"
        "        uint evc = atomic_load_explicit(&st->counts[1], memory_order_relaxed);\n"
        "        if (evc == 0u) atomic_fetch_or_explicit(&st->status_flags, STAT_ST_RANGE, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    for (uint j = tid; j < p.p; j += 128u) {\n"
        "        float s = 0.0f;\n"
        "        for (uint b = 0u; b < p.n_wblocks; b++) s += xsum_part[size_t(b) * p.p + j];\n"
        "        xmean[j] = s / float(p.n);\n"
        "    }\n"
        "    // Stable initial partition: event == 0 before event == 1 (key bit = ev[i])\n"
        "    for (uint i = tid; i < p.n; i += 128u) idx_a[i] = i;\n"
        "}\n"
        "\n"
        "// 8-bit stable LSD radix sort over idx_in -> idx_out\n"
        "// radix_shift == 32 means 1-bit event partition (ev[id] & 1); 0/8/16/24 means ~asc_key(tm[id])\n"
        "kernel void stat_cox_radix_hist(\n"
        "    device const uint *idx_in [[buffer(0)]], device const float *tm [[buffer(1)]],\n"
        "    device const uint *ev [[buffer(2)]], device uint *hist [[buffer(3)]],\n"
        "    device StatStatDev *st [[buffer(4)]], constant StatCoxP &p [[buffer(5)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint nb = p.n_wblocks;\n"
        "    const uint r0 = uint((ulong(p.n) * bid) / nb);\n"
        "    const uint r1 = uint((ulong(p.n) * (bid + 1u)) / nb);\n"
        "    threadgroup atomic_uint sh[256];\n"
        "    for (uint b = tid; b < 256u; b += 128u) atomic_store_explicit(&sh[b], 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint i = r0 + tid; i < r1; i += 128u) {\n"
        "        uint id = idx_in[i];\n"
        "        uint bk = (p.radix_shift == 32u) ? (ev[id] & 1u)\n"
        "                  : ((~gpu_float_asc_key(tm[id]) >> p.radix_shift) & 0xFFu);\n"
        "        atomic_fetch_add_explicit(&sh[bk], 1u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint b = tid; b < 256u; b += 128u) {\n"
        "        hist[b * nb + bid] = atomic_load_explicit(&sh[b], memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_cox_radix_scan(\n"
        "    device uint *hist [[buffer(0)]], device StatStatDev *st [[buffer(1)]],\n"
        "    constant StatCoxP &p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint nb = p.n_wblocks;\n"
        "    threadgroup uint btot[256];\n"
        "    uint sum = 0u;\n"
        "    for (uint k = 0u; k < nb; k++) {\n"
        "        uint v = hist[tid * nb + k];\n"
        "        hist[tid * nb + k] = sum;\n"
        "        sum += v;\n"
        "    }\n"
        "    btot[tid] = sum;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint acc = 0u;\n"
        "        for (uint b = 0u; b < 256u; b++) { uint c = btot[b]; btot[b] = acc; acc += c; }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    uint base = btot[tid];\n"
        "    for (uint k = 0u; k < nb; k++) hist[tid * nb + k] += base;\n"
        "}\n"
        "\n"
        "kernel void stat_cox_radix_scatter(\n"
        "    device const uint *idx_in [[buffer(0)]], device uint *idx_out [[buffer(1)]],\n"
        "    device const float *tm [[buffer(2)]], device const uint *ev [[buffer(3)]],\n"
        "    device const uint *hist [[buffer(4)]], device StatStatDev *st [[buffer(5)]],\n"
        "    constant StatCoxP &p [[buffer(6)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (tid != 0u) return;\n"
        "    const uint nb = p.n_wblocks;\n"
        "    const uint r0 = uint((ulong(p.n) * bid) / nb);\n"
        "    const uint r1 = uint((ulong(p.n) * (bid + 1u)) / nb);\n"
        "    uint off[256];\n"
        "    for (uint b = 0u; b < 256u; b++) off[b] = hist[b * nb + bid];\n"
        "    for (uint i = r0; i < r1; i++) {\n"
        "        uint id = idx_in[i];\n"
        "        uint bk = (p.radix_shift == 32u) ? (ev[id] & 1u)\n"
        "                  : ((~gpu_float_asc_key(tm[id]) >> p.radix_shift) & 0xFFu);\n"
        "        idx_out[off[bk]++] = id;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_cox_gather_blocks(\n"
        "    device const float *X [[buffer(0)]], device const float *tm [[buffer(1)]],\n"
        "    device const uint *ev [[buffer(2)]], device const uint *ord [[buffer(3)]],\n"
        "    device const float *xmean [[buffer(4)]], device float *Xc [[buffer(5)]],\n"
        "    device uint *ev_s [[buffer(6)]], device uint *blk_a [[buffer(7)]],\n"
        "    device uint *blk_b [[buffer(8)]], device uint *blk_id [[buffer(9)]],\n"
        "    device float *beta [[buffer(10)]], device StatStatDev *st [[buffer(11)]],\n"
        "    constant StatCoxP &p [[buffer(12)]],\n"
        "    uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint P = p.p;\n"
        "    for (uint i = gid; i < p.n; i += gsz) {\n"
        "        uint id = ord[i];\n"
        "        ev_s[i] = ev[id];\n"
        "        device const float *src = X + size_t(id) * P;\n"
        "        device float *dst = Xc + size_t(i) * P;\n"
        "        for (uint j = 0u; j < P; j++) dst[j] = src[j] - xmean[j];\n"
        "    }\n"
        "    for (uint j = gid; j < P; j += gsz) beta[j] = 0.0f;\n"
        "}\n"
        "\n"
        "kernel void stat_cox_find_blocks(\n"
        "    device const float *tm [[buffer(0)]], device const uint *ord [[buffer(1)]],\n"
        "    device uint *blk_a [[buffer(2)]], device uint *blk_b [[buffer(3)]],\n"
        "    device uint *blk_id [[buffer(4)]], device StatStatDev *st [[buffer(5)]],\n"
        "    constant StatCoxP &p [[buffer(6)]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (tid != 0u) return;\n"
        "    uint m = 0u;\n"
        "    for (uint i = 0u; i < p.n; ) {\n"
        "        float ti = tm[ord[i]];\n"
        "        uint j = i + 1u;\n"
        "        while (j < p.n && tm[ord[j]] == ti) j++;\n"
        "        blk_a[m] = i; blk_b[m] = j;\n"
        "        for (uint k = i; k < j; k++) blk_id[k] = m;\n"
        "        m++; i = j;\n"
        "    }\n"
        "    atomic_store_explicit(&st->counts[2], m, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void stat_cox_eta_emax(\n"
        "    device const float *Xc [[buffer(0)]], device const float *beta [[buffer(1)]],\n"
        "    device float *eta [[buffer(2)]], device float *emax_part [[buffer(3)]],\n"
        "    device StatStatDev *st [[buffer(4)]], constant StatCoxP &p [[buffer(5)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]], uint sl [[thread_index_in_simdgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (p.ls_step == 0u && st->done_flag != 0u) return;\n"
        "    if (p.ls_step == 1u && (st->done_flag != 0u || st->ls_accepted != 0u)) return;\n"
        "    const uint P = p.p, nb = p.n_wblocks;\n"
        "    const uint r0 = uint((ulong(p.n) * bid) / nb);\n"
        "    const uint r1 = uint((ulong(p.n) * (bid + 1u)) / nb);\n"
        "    const uint nch = (P + 31u) >> 5; // <= 4 since P <= 128\n"
        "    threadgroup float sb[128], smx[4];\n"
        "    threadgroup uint sbad[4];\n"
        "    for (uint j = tid; j < P; j += 128u) sb[j] = beta[j];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float mx = -FLT_MAX;\n"
        "    uint bad = 0u;\n"
        "    for (uint i = r0 + sg_id; i < r1; i += 4u) {\n"
        "        device const float *xi = Xc + size_t(i) * P;\n"
        "        float dp = 0.0f;\n"
        "        for (uint c = 0u; c < nch; c++) {\n"
        "            uint col = c * 32u + sl;\n"
        "            if (col < P) dp = fma(xi[col], sb[col], dp);\n"
        "        }\n"
        "        float e = simd_sum(dp);\n"
        "        if (sl == 0u) {\n"
        "            if (!isfinite(e)) bad = 1u;\n"
        "            else { eta[i] = e; mx = fmax(mx, e); }\n"
        "        }\n"
        "    }\n"
        "    if (sl == 0u) { smx[sg_id] = mx; sbad[sg_id] = bad; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        uint ob = sbad[0] | sbad[1] | sbad[2] | sbad[3];\n"
        "        float mm = fmax(fmax(smx[0], smx[1]), fmax(smx[2], smx[3]));\n"
        "        emax_part[bid] = ob != 0u ? NAN : mm;\n"
        "        if (ob != 0u && p.ls_step != 1u) atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Parallel 2-stage chunk prefix for Cox s0 & s1 (no O(N P^2) sequential scan!)\n"
        "kernel void stat_cox_prefix_p1(\n"
        "    device const float *Xc [[buffer(0)]], device const float *eta [[buffer(1)]],\n"
        "    device const float *emax_part [[buffer(2)]], device float *ew [[buffer(3)]],\n"
        "    device float *ch_s0 [[buffer(4)]], device float *ch_s1 [[buffer(5)]],\n"
        "    device float *emax_glob [[buffer(6)]], device StatStatDev *st [[buffer(7)]],\n"
        "    constant StatCoxP &p [[buffer(8)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (p.ls_step == 0u && st->done_flag != 0u) return;\n"
        "    if (p.ls_step == 1u && (st->done_flag != 0u || st->ls_accepted != 0u)) return;\n"
        "    const uint P = p.p, nb = p.n_wblocks;\n"
        "    threadgroup float semax[1];\n"
        "    threadgroup uint sbad[1];\n"
        "    if (tid == 0u) {\n"
        "        float em = -FLT_MAX; uint bd = 0u;\n"
        "        for (uint b = 0u; b < nb; b++) {\n"
        "            float v = emax_part[b];\n"
        "            if (!isfinite(v)) bd = 1u; else em = fmax(em, v);\n"
        "        }\n"
        "        semax[0] = em; sbad[0] = bd;\n"
        "        if (bid == 0u) emax_glob[0] = bd != 0u ? NAN : em;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sbad[0] != 0u) return;\n"
        "    const float emax = semax[0];\n"
        "    const uint r0 = uint((ulong(p.n) * bid) / nb);\n"
        "    const uint r1 = uint((ulong(p.n) * (bid + 1u)) / nb);\n"
        "    threadgroup float ss0[128];\n"
        "    float l0 = 0.0f;\n"
        "    for (uint i = r0 + tid; i < r1; i += 128u) {\n"
        "        float d = eta[i] - emax;\n"
        "        float e = d < -80.0f ? 0.0f : exp(d);\n"
        "        ew[i] = e; l0 += e;\n"
        "    }\n"
        "    ss0[tid] = l0;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 64u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) ss0[tid] += ss0[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) ch_s0[bid] = ss0[0];\n"
        "    if (p.ls_step == 0u) {\n"
        "        for (uint j = tid; j < P; j += 128u) {\n"
        "            float s1 = 0.0f;\n"
        "            for (uint i = r0; i < r1; i++) s1 = fma(ew[i], Xc[size_t(i) * P + j], s1);\n"
        "            ch_s1[size_t(bid) * P + j] = s1;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_cox_prefix_p2(\n"
        "    device float *ch_s0 [[buffer(0)]], device float *ch_s1 [[buffer(1)]],\n"
        "    device const float *emax_glob [[buffer(2)]], device StatStatDev *st [[buffer(3)]],\n"
        "    constant StatCoxP &p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (p.ls_step == 0u && st->done_flag != 0u) return;\n"
        "    if (p.ls_step == 1u && (st->done_flag != 0u || st->ls_accepted != 0u)) return;\n"
        "    if (!isfinite(emax_glob[0])) return;\n"
        "    const uint P = p.p, nb = p.n_wblocks;\n"
        "    if (tid == 0u) {\n"
        "        float a0 = 0.0f;\n"
        "        for (uint b = 0u; b < nb; b++) { float v = ch_s0[b]; ch_s0[b] = a0; a0 += v; }\n"
        "    }\n"
        "    if (p.ls_step == 0u) {\n"
        "        for (uint j = tid; j < P; j += 128u) {\n"
        "            float a1 = 0.0f;\n"
        "            for (uint b = 0u; b < nb; b++) { float v = ch_s1[size_t(b) * P + j]; ch_s1[size_t(b) * P + j] = a1; a1 += v; }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Evaluates per-tie-block s0/d0/s1/d1, partial ll, alpha/gamma, suffix weff & H_sub!\n"
        "// Runs in parallel over block-chunks across nb threadgroups, then 1 TG suffix!\n"
        "kernel void stat_cox_block_eval(\n"
        "    device const float *Xc [[buffer(0)]], device const float *eta [[buffer(1)]],\n"
        "    device const float *ew [[buffer(2)]], device const uint *ev_s [[buffer(3)]],\n"
        "    device const uint *blk_a [[buffer(4)]], device const uint *blk_b [[buffer(5)]],\n"
        "    device const float *ch_s0 [[buffer(6)]], device const float *ch_s1 [[buffer(7)]],\n"
        "    device const float *emax_glob [[buffer(8)]], device float *S0_blk [[buffer(9)]],\n"
        "    device float *alpha_blk [[buffer(10)]], device float *gamma_blk [[buffer(11)]],\n"
        "    device float *Hsub_part [[buffer(12)]], device float *ll_part [[buffer(13)]],\n"
        "    device float *ch_asum [[buffer(14)]], device StatStatDev *st [[buffer(15)]],\n"
        "    constant StatCoxP &p [[buffer(16)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (p.ls_step == 0u && st->done_flag != 0u) return;\n"
        "    if (p.ls_step == 1u && (st->done_flag != 0u || st->ls_accepted != 0u)) return;\n"
        "    if (!isfinite(emax_glob[0])) { if (tid == 0u) ll_part[bid] = NAN; return; }\n"
        "    const uint P = p.p, nb = p.n_wblocks;\n"
        "    const uint n_blk = atomic_load_explicit(&st->counts[2], memory_order_relaxed);\n"
        "    const uint r0 = uint((ulong(p.n) * bid) / nb);\n"
        "    const uint r1 = uint((ulong(p.n) * (bid + 1u)) / nb);\n"
        "    const float emax = emax_glob[0];\n"
        "\n"
        "    // Find tie blocks whose end blk_b[m] lies in (r0, r1] (so each block is owned by exactly one bid!)\n"
        "    threadgroup float s_S1[128], s_D1[128];\n"
        "    threadgroup float s_Hs[64 * 64]; // 16 KiB SRAM accumulator for P <= 64 (20x less DRAM RMWs!)\n"
        "    device float *Hs = Hsub_part + size_t(bid) * P * P;\n"
        "    const bool use_sram_hs = (P <= 64u);\n"
        "    if (p.ls_step == 0u) {\n"
        "        if (use_sram_hs) { for (uint idx = tid; idx < P * P; idx += 128u) s_Hs[idx] = 0.0f; }\n"
        "        else { for (uint idx = tid; idx < P * P; idx += 128u) Hs[idx] = 0.0f; }\n"
        "        for (uint j = tid; j < P; j += 128u) s_S1[j] = ch_s1[size_t(bid) * P + j];\n"
        "    }\n"
        "    threadgroup float s_S0, s_D0, s_css, s_csd, s_cdd, s_ll, s_asum;\n"
        "    threadgroup uint s_bad[1], s_m_lo[1], s_m_hi[1];\n"
        "    if (tid == 0u) {\n"
        "        s_S0 = ch_s0[bid]; s_ll = 0.0f; s_asum = 0.0f; s_bad[0] = 0u;\n"
        "        // Binary search first block with blk_b[m] > r0\n"
        "        uint lo = 0u, hi = n_blk;\n"
        "        while (lo < hi) { uint mid = (lo + hi) >> 1; if (blk_b[mid] <= r0) lo = mid + 1u; else hi = mid; }\n"
        "        s_m_lo[0] = lo;\n"
        "        // Binary search first block with blk_b[m] > r1\n"
        "        lo = s_m_lo[0]; hi = n_blk;\n"
        "        while (lo < hi) { uint mid = (lo + hi) >> 1; if (blk_b[mid] <= r1) lo = mid + 1u; else hi = mid; }\n"
        "        s_m_hi[0] = lo;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    uint cur_pos = r0;\n"
        "    uint m_lo = s_m_lo[0], m_hi = s_m_hi[0];\n"
        "    for (uint m = m_lo; m < m_hi; m++) {\n"
        "        uint a = blk_a[m], b = blk_b[m];\n"
        "        if (p.ls_step == 0u) {\n"
        "            for (uint j = tid; j < P; j += 128u) {\n"
        "                float s1 = s_S1[j];\n"
        "                for (uint i = cur_pos; i < b; i++) s1 = fma(ew[i], Xc[size_t(i) * P + j], s1);\n"
        "                s_S1[j] = s1;\n"
        "            }\n"
        "        }\n"
        "        if (tid == 0u) {\n"
        "            float s0 = s_S0;\n"
        "            for (uint i = cur_pos; i < b; i++) s0 += ew[i];\n"
        "            s_S0 = s0;\n"
        "            uint dm = 0u; float d0 = 0.0f, eev = 0.0f;\n"
        "            for (uint i = a; i < b; i++) {\n"
        "                if (ev_s[i] != 0u) { dm++; d0 += ew[i]; eev += (eta[i] - emax); }\n"
        "            }\n"
        "            s_D0 = d0;\n"
        "            S0_blk[m] = s0;\n"
        "            float am = 0.0f, gm = 0.0f, css = 0.0f, csd = 0.0f, cdd = 0.0f;\n"
        "            if (dm > 0u) {\n"
        "                if (!(s0 > 0.0f) || !isfinite(s0)) s_bad[0] = 1u;\n"
        "                else {\n"
        "                    s_ll += eev;\n"
        "                    if (p.ties == 0u || dm == 1u) {\n"
        "                        s_ll -= float(dm) * log(s0);\n"
        "                        float inv = 1.0f / s0;\n"
        "                        am = float(dm) * inv;\n"
        "                        css = float(dm) * inv * inv;\n"
        "                    } else {\n"
        "                        for (uint l = 0u; l < dm; l++) {\n"
        "                            float f = float(l) / float(dm);\n"
        "                            float A0 = s0 - f * d0;\n"
        "                            if (!(A0 > 0.0f) || !isfinite(A0)) { s_bad[0] = 1u; break; }\n"
        "                            s_ll -= log(A0);\n"
        "                            float inv = 1.0f / A0;\n"
        "                            float inv2 = inv * inv;\n"
        "                            am += inv; gm += f * inv;\n"
        "                            css += inv2; csd += f * inv2; cdd += f * f * inv2;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            alpha_blk[m] = am; gamma_blk[m] = gm;\n"
        "            s_asum += am;\n"
        "            s_css = css; s_csd = csd; s_cdd = cdd;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (s_bad[0] != 0u) break;\n"
        "        if (p.ls_step == 0u && (s_css > 0.0f)) {\n"
        "            if (s_csd != 0.0f || s_cdd != 0.0f) {\n"
        "                for (uint j = tid; j < P; j += 128u) {\n"
        "                    float d1 = 0.0f;\n"
        "                    for (uint i = a; i < b; i++) if (ev_s[i] != 0u) d1 = fma(ew[i], Xc[size_t(i) * P + j], d1);\n"
        "                    s_D1[j] = d1;\n"
        "                }\n"
        "                threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "                if (use_sram_hs) {\n"
        "                    for (uint idx = tid; idx < P * P; idx += 128u) {\n"
        "                        uint u = idx / P, v = idx - u * P;\n"
        "                        if (v <= u) {\n"
        "                            float su = s_S1[u], sv = s_S1[v], du = s_D1[u], dv = s_D1[v];\n"
        "                            s_Hs[idx] += s_css * su * sv - s_csd * (su * dv + du * sv) + s_cdd * du * dv;\n"
        "                        }\n"
        "                    }\n"
        "                } else {\n"
        "                    for (uint idx = tid; idx < P * P; idx += 128u) {\n"
        "                        uint u = idx / P, v = idx - u * P;\n"
        "                        if (v <= u) {\n"
        "                            float su = s_S1[u], sv = s_S1[v], du = s_D1[u], dv = s_D1[v];\n"
        "                            Hs[idx] += s_css * su * sv - s_csd * (su * dv + du * sv) + s_cdd * du * dv;\n"
        "                        }\n"
        "                    }\n"
        "                }\n"
        "            } else {\n"
        "                if (use_sram_hs) {\n"
        "                    for (uint idx = tid; idx < P * P; idx += 128u) {\n"
        "                        uint u = idx / P, v = idx - u * P;\n"
        "                        if (v <= u) s_Hs[idx] = fma(s_css * s_S1[u], s_S1[v], s_Hs[idx]);\n"
        "                    }\n"
        "                } else {\n"
        "                    for (uint idx = tid; idx < P * P; idx += 128u) {\n"
        "                        uint u = idx / P, v = idx - u * P;\n"
        "                        if (v <= u) Hs[idx] = fma(s_css * s_S1[u], s_S1[v], Hs[idx]);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        }\n"
        "        cur_pos = b;\n"
        "    }\n"
        "    if (p.ls_step == 0u && use_sram_hs) {\n"
        "        for (uint idx = tid; idx < P * P; idx += 128u) Hs[idx] = s_Hs[idx];\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        ll_part[bid] = s_bad[0] != 0u ? NAN : s_ll;\n"
        "        ch_asum[bid] = s_asum;\n"
        "        if (s_bad[0] != 0u && p.ls_step != 1u) atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Exclusive suffix scan over ch_asum[0..nb-1] (1 TG, < 2 us)\n"
        "kernel void stat_cox_suffix_scan(\n"
        "    device float *ch_asum [[buffer(0)]], device StatStatDev *st [[buffer(1)]],\n"
        "    constant StatCoxP &p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (st->done_flag != 0u) return;\n"
        "    if (tid != 0u) return;\n"
        "    float suf = 0.0f;\n"
        "    for (uint bb = p.n_wblocks; bb > 0u; bb--) {\n"
        "        uint b = bb - 1u;\n"
        "        float v = ch_asum[b];\n"
        "        ch_asum[b] = suf;\n"
        "        suf += v;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Parallel nb-TG suffix sweep of alpha_blk -> per-obs weff & delta_s (30x faster!)\n"
        "kernel void stat_cox_suffix_weff(\n"
        "    device const float *ew [[buffer(0)]], device const uint *ev_s [[buffer(1)]],\n"
        "    device const uint *blk_a [[buffer(2)]], device const uint *blk_b [[buffer(3)]],\n"
        "    device const float *alpha_blk [[buffer(4)]], device const float *gamma_blk [[buffer(5)]],\n"
        "    device const float *ch_asuf [[buffer(6)]],\n"
        "    device float *weff [[buffer(7)]], device float *delta_s [[buffer(8)]],\n"
        "    device StatStatDev *st [[buffer(9)]], constant StatCoxP &p [[buffer(10)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (st->done_flag != 0u) return;\n"
        "    const uint nb = p.n_wblocks;\n"
        "    const uint n_blk = atomic_load_explicit(&st->counts[2], memory_order_relaxed);\n"
        "    const uint r0 = uint((ulong(p.n) * bid) / nb);\n"
        "    const uint r1 = uint((ulong(p.n) * (bid + 1u)) / nb);\n"
        "    uint lo = 0u, hi = n_blk;\n"
        "    while (lo < hi) { uint mid = (lo + hi) >> 1; if (blk_b[mid] <= r0) lo = mid + 1u; else hi = mid; }\n"
        "    uint m_lo = lo;\n"
        "    lo = m_lo; hi = n_blk;\n"
        "    while (lo < hi) { uint mid = (lo + hi) >> 1; if (blk_b[mid] <= r1) lo = mid + 1u; else hi = mid; }\n"
        "    uint m_hi = lo;\n"
        "    float cum_a = ch_asuf[bid];\n"
        "    for (uint mm = m_hi; mm > m_lo; mm--) {\n"
        "        uint m = mm - 1u;\n"
        "        cum_a += alpha_blk[m];\n"
        "        float gm = gamma_blk[m];\n"
        "        uint a = blk_a[m], b = blk_b[m];\n"
        "        for (uint i = a + tid; i < b; i += 32u) {\n"
        "            uint e = ev_s[i];\n"
        "            float w = fmax(0.0f, ew[i] * (cum_a - (e != 0u ? gm : 0.0f)));\n"
        "            weff[i] = w;\n"
        "            delta_s[i] = (e != 0u ? 1.0f : 0.0f) - w;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Zero-spill, zero-bank-conflict 32x32 simdgroup_float8x8 Cox weighted Gram & score\n"
        "// Grid = (tri, n_wblocks): diagonal tiles (by == bx) fuse g_part = Xc^T delta_s for FREE!\n"
        "kernel void stat_cox_wgram(\n"
        "    device const float *Xc [[buffer(0)]], device const float *weff [[buffer(1)]],\n"
        "    device const float *delta_s [[buffer(2)]], device float *H_part [[buffer(3)]],\n"
        "    device float *g_part [[buffer(4)]], device StatStatDev *st [[buffer(5)]],\n"
        "    constant StatCoxP &p [[buffer(6)]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (st->done_flag != 0u && p.ls_step == 0u) return;\n"
        "    uint bx = uint(floor(0.5f * (sqrt(float(8u * bid.x + 1u)) - 1.0f)));\n"
        "    while (((bx + 1u) * (bx + 2u)) / 2u <= bid.x) bx++;\n"
        "    while ((bx * (bx + 1u)) / 2u > bid.x) bx--;\n"
        "    uint by = bid.x - (bx * (bx + 1u)) / 2u;\n"
        "    uint ks = bid.y;\n"
        "    const uint P = p.p, nb = p.n_wblocks;\n"
        "    const uint u0 = bx * 32u, v0 = by * 32u;\n"
        "    const uint span = p.i1 - p.i0;\n"
        "    const uint r0 = p.i0 + uint((ulong(span) * ks) / nb);\n"
        "    const uint r1 = p.i0 + uint((ulong(span) * (ks + 1u)) / nb);\n"
        "\n"
        "    alignas(16) threadgroup float sA[32 * 36], sB[32 * 36]; // stride 36: 16B aligned, 0 bank conflicts!\n"
        "    uint qm = (sg_id >> 1) * 16u, qn = (sg_id & 1u) * 16u;\n"
        "    uint r0_l = tid >> 3, c4 = (tid & 7u) * 4u;\n"
        "    const bool p_aligned = ((P & 3u) == 0u && u0 + 32u <= P);\n"
        "    simdgroup_float8x8 C[2][2];\n"
        "    for (uint i = 0u; i < 2u; i++)\n"
        "        for (uint j = 0u; j < 2u; j++) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "    float4 my_g = float4(0.0f);\n"
        "\n"
        "    for (uint rb = r0; rb < r1; rb += 32u) {\n"
        "        uint cnt = min(32u, r1 - rb);\n"
        "        float sw0 = r0_l < cnt ? sqrt(fmax(0.0f, weff[rb + r0_l])) : 0.0f;\n"
        "        float sw1 = (r0_l + 16u) < cnt ? sqrt(fmax(0.0f, weff[rb + r0_l + 16u])) : 0.0f;\n"
        "        float4 x0, x1;\n"
        "        if (p_aligned && cnt == 32u) {\n"
        "            x0 = *(device const float4 *)(Xc + size_t(rb + r0_l) * P + u0 + c4);\n"
        "            x1 = *(device const float4 *)(Xc + size_t(rb + r0_l + 16u) * P + u0 + c4);\n"
        "            *(threadgroup float4 *)(sA + r0_l * 36u + c4) = x0 * sw0;\n"
        "            *(threadgroup float4 *)(sA + (r0_l + 16u) * 36u + c4) = x1 * sw1;\n"
        "            if (by != bx) {\n"
        "                *(threadgroup float4 *)(sB + r0_l * 36u + c4) = *(device const float4 *)(Xc + size_t(rb + r0_l) * P + v0 + c4) * sw0;\n"
        "                *(threadgroup float4 *)(sB + (r0_l + 16u) * 36u + c4) = *(device const float4 *)(Xc + size_t(rb + r0_l + 16u) * P + v0 + c4) * sw1;\n"
        "            }\n"
        "        } else {\n"
        "            x0 = float4(\n"
        "                (r0_l < cnt && u0 + c4 + 0u < P) ? Xc[size_t(rb + r0_l) * P + u0 + c4 + 0u] : 0.0f,\n"
        "                (r0_l < cnt && u0 + c4 + 1u < P) ? Xc[size_t(rb + r0_l) * P + u0 + c4 + 1u] : 0.0f,\n"
        "                (r0_l < cnt && u0 + c4 + 2u < P) ? Xc[size_t(rb + r0_l) * P + u0 + c4 + 2u] : 0.0f,\n"
        "                (r0_l < cnt && u0 + c4 + 3u < P) ? Xc[size_t(rb + r0_l) * P + u0 + c4 + 3u] : 0.0f);\n"
        "            x1 = float4(\n"
        "                (r0_l + 16u < cnt && u0 + c4 + 0u < P) ? Xc[size_t(rb + r0_l + 16u) * P + u0 + c4 + 0u] : 0.0f,\n"
        "                (r0_l + 16u < cnt && u0 + c4 + 1u < P) ? Xc[size_t(rb + r0_l + 16u) * P + u0 + c4 + 1u] : 0.0f,\n"
        "                (r0_l + 16u < cnt && u0 + c4 + 2u < P) ? Xc[size_t(rb + r0_l + 16u) * P + u0 + c4 + 2u] : 0.0f,\n"
        "                (r0_l + 16u < cnt && u0 + c4 + 3u < P) ? Xc[size_t(rb + r0_l + 16u) * P + u0 + c4 + 3u] : 0.0f);\n"
        "            *(threadgroup float4 *)(sA + r0_l * 36u + c4) = x0 * sw0;\n"
        "            *(threadgroup float4 *)(sA + (r0_l + 16u) * 36u + c4) = x1 * sw1;\n"
        "            if (by != bx) {\n"
        "                for (uint t = 0u; t < 2u; t++) {\n"
        "                    uint rr = r0_l + t * 16u;\n"
        "                    float sw = t == 0u ? sw0 : sw1;\n"
        "                    for (uint d = 0u; d < 4u; d++) {\n"
        "                        uint cc = c4 + d;\n"
        "                        sB[rr * 36u + cc] = (rr < cnt && v0 + cc < P) ? (sw * Xc[size_t(rb + rr) * P + v0 + cc]) : 0.0f;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        if (by == bx) {\n"
        "            float d0 = r0_l < cnt ? delta_s[rb + r0_l] : 0.0f;\n"
        "            float d1 = (r0_l + 16u) < cnt ? delta_s[rb + r0_l + 16u] : 0.0f;\n"
        "            my_g = fma(d0, x0, fma(d1, x1, my_g));\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        threadgroup const float *Bp = (by == bx) ? sA : sB;\n"
        "        for (uint k = 0u; k < 32u; k += 8u) {\n"
        "            simdgroup_float8x8 Am[2], Bm[2];\n"
        "            simdgroup_load(Am[0], sA + k * 36u + qm, 36u, ulong2(0, 0), true);\n"
        "            simdgroup_load(Am[1], sA + k * 36u + qm + 8u, 36u, ulong2(0, 0), true);\n"
        "            simdgroup_load(Bm[0], Bp + k * 36u + qn, 36u, ulong2(0, 0), false);\n"
        "            simdgroup_load(Bm[1], Bp + k * 36u + qn + 8u, 36u, ulong2(0, 0), false);\n"
        "            simdgroup_multiply_accumulate(C[0][0], Am[0], Bm[0], C[0][0]);\n"
        "            simdgroup_multiply_accumulate(C[0][1], Am[0], Bm[1], C[0][1]);\n"
        "            simdgroup_multiply_accumulate(C[1][0], Am[1], Bm[0], C[1][0]);\n"
        "            simdgroup_multiply_accumulate(C[1][1], Am[1], Bm[1], C[1][1]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    simdgroup_store(C[0][0], sB + qm * 32u + qn, 32u);\n"
        "    simdgroup_store(C[0][1], sB + qm * 32u + qn + 8u, 32u);\n"
        "    simdgroup_store(C[1][0], sB + (qm + 8u) * 32u + qn, 32u);\n"
        "    simdgroup_store(C[1][1], sB + (qm + 8u) * 32u + qn + 8u, 32u);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    device float *Hb = H_part + size_t(ks) * P * P;\n"
        "    for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "        uint r = idx >> 5, c = idx & 31u;\n"
        "        if (u0 + r < P && v0 + c < P) Hb[size_t(u0 + r) * P + (v0 + c)] = sB[idx];\n"
        "    }\n"
        "    if (by == bx) {\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        *(threadgroup float4 *)(sA + r0_l * 32u + c4) = my_g;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid < 32u && u0 + tid < P) {\n"
        "            float gs = 0.0f;\n"
        "            for (uint r = 0u; r < 16u; r++) gs += sA[r * 32u + tid];\n"
        "            g_part[size_t(ks) * P + u0 + tid] = gs;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_cox_nr_step(\n"
        "    device const float *H_part [[buffer(0)]], device const float *Hsub_part [[buffer(1)]],\n"
        "    device const float *g_part [[buffer(2)]], device const float *ll_part [[buffer(3)]],\n"
        "    device float *H_full [[buffer(4)]], device float *beta [[buffer(5)]],\n"
        "    device float *beta_tr [[buffer(6)]], device float *step_buf [[buffer(7)]],\n"
        "    device float *se_out [[buffer(8)]], device StatStatDev *st [[buffer(9)]],\n"
        "    constant StatCoxP &p [[buffer(10)]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint P = p.p, nb = p.n_wblocks;\n"
        "    threadgroup float s_g[128], s_x[128], s_ll;\n"
        "    threadgroup uint s_bad;\n"
        "    if (p.ls_step == 1u) {\n"
        "        if (st->done_flag != 0u || st->ls_accepted != 0u) return;\n"
        "        if (tid == 0u) {\n"
        "            float ll = 0.0f, b2 = 0.0f; bool ok = true;\n"
        "            for (uint b = 0u; b < nb; b++) { float v = ll_part[b]; if (!isfinite(v)) ok = false; ll += v; }\n"
        "            for (uint j = 0u; j < P; j++) { float bj = beta_tr[j]; if (!isfinite(bj)) ok = false; b2 = fma(bj, bj, b2); }\n"
        "            float pen_ll = ll - 0.5f * p.l2_penalty * b2;\n"
        "            if (ok && isfinite(pen_ll) && pen_ll >= st->cur_obj - 1e-5f * (1.0f + fabs(st->cur_obj))) {\n"
        "                float max_step = 0.0f, max_b = 1.0f;\n"
        "                for (uint j = 0u; j < P; j++) {\n"
        "                    float d = fabs(beta_tr[j] - beta[j]);\n"
        "                    beta[j] = beta_tr[j];\n"
        "                    max_step = fmax(max_step, d);\n"
        "                    max_b = fmax(max_b, fabs(beta[j]));\n"
        "                }\n"
        "                st->cur_obj = pen_ll; st->cur_ll = ll;\n"
        "                st->ls_accepted = 1u;\n"
        "                atomic_store_explicit(&st->max_iters, p.cur_iter + 1u, memory_order_relaxed);\n"
        "                if (max_step <= p.tol * max_b) st->done_flag = 1u;\n"
        "            } else {\n"
        "                float na = 0.5f * p.alpha_ls;\n"
        "                for (uint j = 0u; j < P; j++) beta_tr[j] = fma(na, step_buf[j], beta[j]);\n"
        "                if (p.alpha_ls <= 0.13f) st->done_flag = 1u;\n"
        "            }\n"
        "        }\n"
        "        return;\n"
        "    }\n"
        "    if (p.ls_step == 0u && st->done_flag != 0u) return;\n"
        "    for (uint idx = tid; idx < P * P; idx += 64u) {\n"
        "        uint r = idx / P, c = idx - r * P;\n"
        "        uint lo = max(r, c), hi = min(r, c);\n"
        "        float s = 0.0f;\n"
        "        for (uint b = 0u; b < nb; b++) {\n"
        "            s += H_part[size_t(b) * P * P + size_t(lo) * P + hi]\n"
        "               - Hsub_part[size_t(b) * P * P + size_t(lo) * P + hi];\n"
        "        }\n"
        "        if (r == c) s += p.l2_penalty;\n"
        "        H_full[idx] = s;\n"
        "    }\n"
        "    for (uint j = tid; j < P; j += 64u) {\n"
        "        float s = 0.0f;\n"
        "        for (uint b = 0u; b < nb; b++) s += g_part[size_t(b) * P + j];\n"
        "        s_g[j] = s - p.l2_penalty * beta[j];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float ll = 0.0f; s_bad = 0u;\n"
        "        for (uint b = 0u; b < nb; b++) { float v = ll_part[b]; if (!isfinite(v)) s_bad = STAT_ST_NONFINITE; ll += v; }\n"
        "        s_ll = ll;\n"
        "        if (p.cur_iter == 0u && p.ls_step == 0u) { st->cur_ll = ll; st->cur_obj = ll; }\n"
        "        float ms = 0.0f;\n"
        "        for (uint j = 0u; j < P; j++) ms = fmax(ms, fabs(s_g[j]));\n"
        "        st->cur_dev = ms;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint k = 0u; k < P; k++) {\n"
        "        if (tid == 0u) {\n"
        "            float d = H_full[k * P + k];\n"
        "            if (!isfinite(d)) s_bad |= STAT_ST_NONFINITE;\n"
        "            else if (!(d > 0.0f)) s_bad |= STAT_ST_RANGE;\n"
        "            else H_full[k * P + k] = sqrt(d);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        if (s_bad != 0u) break;\n"
        "        float lkk = H_full[k * P + k];\n"
        "        for (uint i = k + 1u + tid; i < P; i += 64u) H_full[i * P + k] /= lkk;\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "        for (uint i = k + 1u + tid; i < P; i += 64u) {\n"
        "            float lik = H_full[i * P + k];\n"
        "            for (uint j = k + 1u; j <= i; j++) H_full[i * P + j] = fma(-lik, H_full[j * P + k], H_full[i * P + j]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (s_bad != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, s_bad, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    if (p.ls_step == 2u) {\n"
        "        if (p.has_se != 0u) {\n"
        "            for (uint col = tid; col < P; col += 64u) {\n"
        "                float zc[128];\n"
        "                float d0 = 1.0f / H_full[col * P + col];\n"
        "                zc[col] = d0; float acc = d0 * d0;\n"
        "                for (uint i = col + 1u; i < P; i++) {\n"
        "                    float s = 0.0f;\n"
        "                    for (uint k = col; k < i; k++) s = fma(-H_full[i * P + k], zc[k], s);\n"
        "                    float v = s / H_full[i * P + i];\n"
        "                    zc[i] = v; acc = fma(v, v, acc);\n"
        "                }\n"
        "                se_out[col] = sqrt(fmax(acc, 0.0f));\n"
        "            }\n"
        "        }\n"
        "        if (tid == 0u) st->cur_ll = s_ll;\n"
        "        return;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        for (uint i = 0u; i < P; i++) {\n"
        "            float s = s_g[i];\n"
        "            for (uint k = 0u; k < i; k++) s = fma(-H_full[i * P + k], s_x[k], s);\n"
        "            s_x[i] = s / H_full[i * P + i];\n"
        "        }\n"
        "        for (uint ii = P; ii > 0u; ii--) {\n"
        "            uint i = ii - 1u;\n"
        "            float s = s_x[i];\n"
        "            for (uint k = i + 1u; k < P; k++) s = fma(-H_full[k * P + i], s_x[k], s);\n"
        "            s_x[i] = s / H_full[i * P + i];\n"
        "            step_buf[i] = s_x[i];\n"
        "            beta_tr[i] = beta[i] + s_x[i];\n"
        "        }\n"
        "        st->ls_accepted = 0u;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Finalize Breslow H0(t_i) + exact O(N log N) Harrell's C-index via parallel merge\n"
        "kernel void stat_cox_h0_finalize(\n"
        "    device const float *beta [[buffer(0)]], device const float *xmean [[buffer(1)]],\n"
        "    device const float *emax_glob [[buffer(2)]], device const float *S0_blk [[buffer(3)]],\n"
        "    device const uint *ev_s [[buffer(4)]], device const uint *ord [[buffer(5)]],\n"
        "    device const uint *blk_a [[buffer(6)]], device const uint *blk_b [[buffer(7)]],\n"
        "    device float *h0_out [[buffer(8)]], device StatStatDev *st [[buffer(9)]],\n"
        "    constant StatCoxP &p [[buffer(10)]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (tid != 0u || p.has_h0 == 0u) return;\n"
        "    float md = 0.0f;\n"
        "    for (uint j = 0u; j < p.p; j++) md = fma(xmean[j], beta[j], md);\n"
        "    float shift = exp(-(emax_glob[0] + md));\n"
        "    const uint n_blk = atomic_load_explicit(&st->counts[2], memory_order_relaxed);\n"
        "    float h0_cum = 0.0f;\n"
        "    for (uint mm = n_blk; mm > 0u; mm--) {\n"
        "        uint m = mm - 1u;\n"
        "        uint a = blk_a[m], b = blk_b[m], dm = 0u;\n"
        "        for (uint i = a; i < b; i++) dm += ev_s[i];\n"
        "        if (dm > 0u) h0_cum += (float(dm) / S0_blk[m]) * shift;\n"
        "        for (uint i = a; i < b; i++) h0_out[ord[i]] = h0_cum;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Parallel bottom-up merge-count pass for exact Harrell's C-index (64-bit counters,\n"
        "// O(N log^2 N) worst-case even under 100% tied survival times):\n"
        "// p.ls_step == 0: Pass A (all records sorted by eta, counts all j<i with ev[i]==1)\n"
        "// p.ls_step == 1: Pass B (ev==1 sorted by (blk_id, eta), ev==0 in bucket 0x7FFFFFFF)\n"
        "static inline void atomic_add_u64_pair(device atomic_uint *p2, uint v) {\n"
        "    if (v == 0u) return;\n"
        "    uint old = atomic_fetch_add_explicit(&p2[0], v, memory_order_relaxed);\n"
        "    if (old > 0xFFFFFFFFu - v) atomic_fetch_add_explicit(&p2[1], 1u, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void stat_cox_cindex_init(\n"
        "    device const float *eta [[buffer(0)]], device const uint *ev_s [[buffer(1)]],\n"
        "    device const uint *blk_id [[buffer(2)]], device float *k_out [[buffer(3)]],\n"
        "    device uint *v_out [[buffer(4)]], device uint *acc_u32 [[buffer(5)]],\n"
        "    device StatStatDev *st [[buffer(6)]], constant StatCoxP &p [[buffer(7)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid < 12u && p.ls_step == 0u) acc_u32[gid] = 0u;\n"
        "    if (gid < p.n) {\n"
        "        uint e = ev_s[gid] & 1u;\n"
        "        k_out[gid] = eta[gid];\n"
        "        if (p.ls_step == 0u) v_out[gid] = e;\n"
        "        else v_out[gid] = ((e != 0u ? blk_id[gid] : 0x7FFFFFFFu) << 1) | e;\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline bool cox_pair_lt(float ea, uint va, float eb, uint vb, uint mode) {\n"
        "    if (mode == 0u) return ea < eb;\n"
        "    uint ba = va >> 1, bb = vb >> 1;\n"
        "    if (ba != bb) return ba < bb;\n"
        "    return ea < eb;\n"
        "}\n"
        "\n"
        "static inline bool cox_pair_le(float ea, uint va, float eb, uint vb, uint mode) {\n"
        "    if (mode == 0u) return ea <= eb;\n"
        "    uint ba = va >> 1, bb = vb >> 1;\n"
        "    if (ba != bb) return ba < bb;\n"
        "    return ea <= eb;\n"
        "}\n"
        "\n"
        "kernel void stat_cox_cindex_merge(\n"
        "    device const float *k_in [[buffer(0)]], device const uint *v_in [[buffer(1)]],\n"
        "    device float *k_out [[buffer(2)]], device uint *v_out [[buffer(3)]],\n"
        "    device atomic_uint *acc_u32 [[buffer(4)]], device StatStatDev *st [[buffer(5)]],\n"
        "    constant StatCoxP &p [[buffer(6)]], uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid >= p.n) return;\n"
        "    const uint width = p.radix_shift;\n"
        "    const uint mode = p.ls_step;\n"
        "    const uint seg = gid / (2u * width);\n"
        "    const uint lo = seg * 2u * width;\n"
        "    const uint mid = min(lo + width, p.n);\n"
        "    const uint hi = min(lo + 2u * width, p.n);\n"
        "    float my_k = k_in[gid];\n"
        "    uint my_v = v_in[gid];\n"
        "    if (mid >= hi) {\n"
        "        k_out[gid] = my_k; v_out[gid] = my_v;\n"
        "        return;\n"
        "    }\n"
        "    if (gid < mid) {\n"
        "        uint l = mid, r = hi;\n"
        "        while (l < r) {\n"
        "            uint m = (l + r) >> 1;\n"
        "            if (cox_pair_lt(k_in[m], v_in[m], my_k, my_v, mode)) l = m + 1u;\n"
        "            else r = m;\n"
        "        }\n"
        "        uint dst = lo + (gid - lo) + (l - mid);\n"
        "        k_out[dst] = my_k; v_out[dst] = my_v;\n"
        "    } else {\n"
        "        uint l = lo, r = mid;\n"
        "        while (l < r) {\n"
        "            uint m = (l + r) >> 1;\n"
        "            if (cox_pair_le(k_in[m], v_in[m], my_k, my_v, mode)) l = m + 1u;\n"
        "            else r = m;\n"
        "        }\n"
        "        uint dst = lo + (gid - mid) + (l - lo);\n"
        "        k_out[dst] = my_k; v_out[dst] = my_v;\n"
        "        if ((my_v & 1u) != 0u) {\n"
        "            if (mode == 0u) {\n"
        "                uint lb = lo, rb = mid;\n"
        "                while (lb < rb) { uint m = (lb + rb) >> 1; if (k_in[m] < my_k) lb = m + 1u; else rb = m; }\n"
        "                atomic_add_u64_pair(&acc_u32[0], lb - lo);\n"
        "                atomic_add_u64_pair(&acc_u32[2], l - lb);\n"
        "                atomic_add_u64_pair(&acc_u32[4], mid - lo);\n"
        "            } else {\n"
        "                uint my_blk = my_v >> 1;\n"
        "                uint b_lo = lo, b_hi = mid;\n"
        "                while (b_lo < b_hi) { uint m = (b_lo + b_hi) >> 1; if ((v_in[m] >> 1) < my_blk) b_lo = m + 1u; else b_hi = m; }\n"
        "                uint e_lo = b_lo, e_hi = mid;\n"
        "                while (e_lo < e_hi) { uint m = (e_lo + e_hi) >> 1; if ((v_in[m] >> 1) <= my_blk) e_lo = m + 1u; else e_hi = m; }\n"
        "                if (b_lo < e_lo) {\n"
        "                    // Every entry in [b_lo, e_lo) has ev == 1 and blk == my_blk, sorted by k_in!\n"
        "                    uint lb = b_lo, rb = e_lo;\n"
        "                    while (lb < rb) { uint m = (lb + rb) >> 1; if (k_in[m] < my_k) lb = m + 1u; else rb = m; }\n"
        "                    uint ub = lb, urb = e_lo;\n"
        "                    while (ub < urb) { uint m = (ub + urb) >> 1; if (k_in[m] <= my_k) ub = m + 1u; else urb = m; }\n"
        "                    atomic_add_u64_pair(&acc_u32[6], lb - b_lo);\n"
        "                    atomic_add_u64_pair(&acc_u32[8], ub - lb);\n"
        "                    atomic_add_u64_pair(&acc_u32[10], e_lo - b_lo);\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_cox_summary(\n"
        "    device const float *beta [[buffer(0)]], device const uint *acc_u32 [[buffer(1)]],\n"
        "    device float *met_out [[buffer(2)]], device StatStatDev *st [[buffer(3)]],\n"
        "    device uint *sum_u [[buffer(4)]], constant StatCoxP &p [[buffer(5)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float spk[64];\n"
        "    threadgroup StatSsq ssq_t[64];\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float lp = 0.0f; StatSsq lq = {0.0f, 0.0f};\n"
        "    if (fl == 0u) {\n"
        "        for (uint j = tid; j < p.p; j += 64u) {\n"
        "            float v = beta[j];\n"
        "            if (!isfinite(v)) atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed);\n"
        "            else { lp = fmax(lp, fabs(v)); lq = ssq_add(lq, v); }\n"
        "        }\n"
        "    }\n"
        "    spk[tid] = lp; ssq_t[tid] = lq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 32u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) { spk[tid] = fmax(spk[tid], spk[tid + s]); ssq_t[tid] = ssq_merge(ssq_t[tid], ssq_t[tid + s]); }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        ulong a0 = ulong(acc_u32[0]) | (ulong(acc_u32[1]) << 32);\n"
        "        ulong a1 = ulong(acc_u32[2]) | (ulong(acc_u32[3]) << 32);\n"
        "        ulong a2 = ulong(acc_u32[4]) | (ulong(acc_u32[5]) << 32);\n"
        "        ulong a3 = ulong(acc_u32[6]) | (ulong(acc_u32[7]) << 32);\n"
        "        ulong a4 = ulong(acc_u32[8]) | (ulong(acc_u32[9]) << 32);\n"
        "        ulong a5 = ulong(acc_u32[10]) | (ulong(acc_u32[11]) << 32);\n"
        "        ulong c_conc = a0 >= a3 ? (a0 - a3) : 0ul;\n"
        "        ulong c_tied = a1 >= a4 ? (a1 - a4) : 0ul;\n"
        "        ulong c_comp = a2 >= a5 ? (a2 - a5) : 0ul;\n"
        "        float cidx = c_comp > 0ul ? ((float(c_conc) + 0.5f * float(c_tied)) / float(c_comp)) : 0.5f;\n"
        "        uint fl2 = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "        if (fl2 == 0u && p.has_met != 0u) {\n"
        "            met_out[0] = st->cur_ll;\n"
        "            met_out[1] = cidx;\n"
        "            met_out[2] = st->cur_dev;\n"
        "            met_out[3] = float(atomic_load_explicit(&st->max_iters, memory_order_relaxed));\n"
        "        }\n"
        "        uint evc = atomic_load_explicit(&st->counts[1], memory_order_relaxed);\n"
        "        uint nbl = atomic_load_explicit(&st->counts[2], memory_order_relaxed);\n"
        "        write_summary(st, sum_u, p.has_sum, st->cur_ll, cidx, spk[0], ssq_t[0],\n"
        "                      p.n, evc, nbl, 0u);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Op 4: Spatial Kriging GLS & Empirical Variogram ----\n"
        "static inline float gpu_dist_safe(device const float *a, device const float *b, uint dim) {\n"
        "    float d0 = a[0] - b[0], d1 = a[1] - b[1];\n"
        "    float d2 = dim > 2u ? (a[2] - b[2]) : 0.0f;\n"
        "    float m = fmax(fmax(fabs(d0), fabs(d1)), fabs(d2));\n"
        "    if (m == 0.0f) return 0.0f;\n"
        "    if (!isfinite(m)) return m;\n"
        "    float r0 = d0 / m, r1 = d1 / m, r2 = d2 / m;\n"
        "    return m * sqrt(fma(r0, r0, fma(r1, r1, r2 * r2)));\n"
        "}\n"
        "\n"
        "static inline float gpu_krig_cov(uint model, float dist, float sill, float range) {\n"
        "    if (dist <= 0.0f) return sill;\n"
        "    float u = dist / range;\n"
        "    if (model == 0u) return u >= 1.0f ? 0.0f : sill * fma(0.5f * u * u, u, fma(-1.5f, u, 1.0f));\n"
        "    if (model == 1u) return sill * exp(-u);\n"
        "    if (model == 2u) return sill * exp(-(u * u));\n"
        "    if (model == 3u) { float s = STAT_SQRT3 * u; return sill * (1.0f + s) * exp(-s); }\n"
        "    float s = STAT_SQRT5 * u;\n"
        "    return sill * (1.0f + s + (s * s) / 3.0f) * exp(-s);\n"
        "}\n"
        "\n"
        "kernel void stat_krig_validate(\n"
        "    device const float *oc [[buffer(0)]], device const float *ov [[buffer(1)]],\n"
        "    device const float *qc [[buffer(2)]], device StatStatDev *st [[buffer(3)]],\n"
        "    constant StatKrigP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {\n"
        "    uint fl = 0u;\n"
        "    uint nd = p.n_obs * p.dim;\n"
        "    for (uint i = gid; i < nd; i += gsz) if (!isfinite(oc[i])) fl |= STAT_ST_NONFINITE;\n"
        "    for (uint i = gid; i < p.n_obs; i += gsz) if (!isfinite(ov[i])) fl |= STAT_ST_NONFINITE;\n"
        "    uint md = p.n_query * p.dim;\n"
        "    for (uint i = gid; i < md; i += gsz) if (!isfinite(qc[i])) fl |= STAT_ST_NONFINITE;\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&st->status_flags, fl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "kernel void stat_krig_build_k(\n"
        "    device const float *oc [[buffer(0)]], device const float *ov [[buffer(1)]],\n"
        "    device float *K [[buffer(2)]], device atomic_float *vsum [[buffer(3)]],\n"
        "    device atomic_uint *vcnt [[buffer(4)]], device StatStatDev *st [[buffer(5)]],\n"
        "    constant StatKrigP &p [[buffer(6)]], uint2 gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint i = gid.y, j = gid.x;\n"
        "    if (i >= p.n_obs || j > i) return;\n"
        "    if (i == j) {\n"
        "        K[size_t(i) * p.n_obs + i] = p.sill + p.nugget;\n"
        "        return;\n"
        "    }\n"
        "    float d = gpu_dist_safe(oc + size_t(i) * p.dim, oc + size_t(j) * p.dim, p.dim);\n"
        "    float cv = gpu_krig_cov(p.model, d, p.sill, p.range);\n"
        "    K[size_t(i) * p.n_obs + j] = cv;\n"
        "    K[size_t(j) * p.n_obs + i] = cv;\n"
        "    if (p.n_bins > 0u && d < p.max_dist) {\n"
        "        uint b = uint((d / p.max_dist) * float(p.n_bins));\n"
        "        if (b >= p.n_bins) b = p.n_bins - 1u;\n"
        "        float dz = ov[i] - ov[j];\n"
        "        atomic_fetch_add_explicit(&vsum[b], 0.5f * dz * dz, memory_order_relaxed);\n"
        "        atomic_fetch_add_explicit(&vcnt[b], 1u, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_krig_vario_fin(\n"
        "    device const float *vsum [[buffer(0)]], device const uint *vcnt [[buffer(1)]],\n"
        "    device float *vout [[buffer(2)]], device uint *vcout [[buffer(3)]],\n"
        "    device StatStatDev *st [[buffer(4)]], constant StatKrigP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid < p.n_bins) {\n"
        "        uint c = vcnt[gid];\n"
        "        if (p.has_vario != 0u) vout[gid] = c > 0u ? (vsum[gid] / float(c)) : 0.0f;\n"
        "        if (p.has_vcnt != 0u) vcout[gid] = c;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Blocked NB=64 Cholesky K = L L^T (Stage 1: 64x64 diagonal panel in 16 KiB SRAM)\n"
        "kernel void stat_krig_potrf_64(\n"
        "    device float *L [[buffer(0)]], device StatStatDev *st [[buffer(1)]],\n"
        "    constant StatKrigP &p [[buffer(2)]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint k0 = p.panel_k, N = p.n_obs;\n"
        "    const uint bs = min(64u, N - k0);\n"
        "    threadgroup float sL[64 * 64];\n"
        "    threadgroup uint sbad;\n"
        "    for (uint idx = tid; idx < bs * bs; idx += 64u) {\n"
        "        uint r = idx / bs, c = idx - r * bs;\n"
        "        sL[r * 64u + c] = L[size_t(k0 + r) * N + (k0 + c)];\n"
        "    }\n"
        "    if (tid == 0u) sbad = 0u;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint j = 0u; j < bs; j++) {\n"
        "        if (tid == 0u) {\n"
        "            float d = sL[j * 64u + j];\n"
        "            if (!isfinite(d)) sbad = STAT_ST_NONFINITE;\n"
        "            else if (!(d > 0.0f)) sbad = STAT_ST_RANGE;\n"
        "            else sL[j * 64u + j] = sqrt(d);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sbad != 0u) break;\n"
        "        float ljj = sL[j * 64u + j];\n"
        "        if (tid > j && tid < bs) sL[tid * 64u + j] /= ljj;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid > j && tid < bs) {\n"
        "            float lij = sL[tid * 64u + j];\n"
        "            for (uint c = j + 1u; c <= tid; c++) {\n"
        "                sL[tid * 64u + c] = fma(-lij, sL[c * 64u + j], sL[tid * 64u + c]);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (sbad != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, sbad, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    for (uint idx = tid; idx < bs * bs; idx += 64u) {\n"
        "        uint r = idx / bs, c = idx - r * bs;\n"
        "        if (c <= r) L[size_t(k0 + r) * N + (k0 + c)] = sL[r * 64u + c];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Stage 2: Solve L_ik * L_kk^T = K_ik for all trailing row blocks i > k0\n"
        "kernel void stat_krig_trsm_64(\n"
        "    device float *L [[buffer(0)]], device StatStatDev *st [[buffer(1)]],\n"
        "    constant StatKrigP &p [[buffer(2)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint k0 = p.panel_k, N = p.n_obs;\n"
        "    const uint row = k0 + 64u + bid * 64u + tid;\n"
        "    threadgroup float sL[64 * 64];\n"
        "    for (uint idx = tid; idx < 64u * 64u; idx += 64u) {\n"
        "        uint r = idx >> 6, c = idx & 63u;\n"
        "        sL[idx] = (c <= r) ? L[size_t(k0 + r) * N + (k0 + c)] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (row >= N) return;\n"
        "    float x[64];\n"
        "    device float *Lr = L + size_t(row) * N + k0;\n"
        "    for (uint c = 0u; c < 64u; c++) {\n"
        "        float s = Lr[c];\n"
        "        for (uint j = 0u; j < c; j++) s = fma(-sL[c * 64u + j], x[j], s);\n"
        "        x[c] = s / sL[c * 64u + c];\n"
        "        Lr[c] = x[c];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Stage 3: Trailing SYRK/GEMM update K[bi, bj] -= L[bi, k0] * L[bj, k0]^T (simdgroup_float8x8)\n"
        "// 64x64 output block per TG (TG=128, 4 simdgroups, each computes 32x32 via 4x4 8x8 tiles)\n"
        "kernel void stat_krig_syrk_64(\n"
        "    device float *L [[buffer(0)]], device StatStatDev *st [[buffer(1)]],\n"
        "    constant StatKrigP &p [[buffer(2)]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (bid.x > bid.y) return;\n"
        "    const uint k0 = p.panel_k, N = p.n_obs;\n"
        "    const uint r0 = k0 + 64u + bid.y * 64u;\n"
        "    const uint c0 = k0 + 64u + bid.x * 64u;\n"
        "    if (r0 >= N || c0 >= N) return;\n"
        "\n"
        "    threadgroup float sA[64 * 16], sB[64 * 16]; // 4 KiB each = 8 KiB\n"
        "    uint qm = (sg_id >> 1) * 32u, qn = (sg_id & 1u) * 32u;\n"
        "    simdgroup_float8x8 C[4][4];\n"
        "    for (uint i = 0u; i < 4u; i++)\n"
        "        for (uint j = 0u; j < 4u; j++) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "\n"
        "    for (uint kk = 0u; kk < 64u; kk += 16u) {\n"
        "        for (uint idx = tid; idx < 64u * 16u; idx += 128u) {\n"
        "            uint r = idx >> 4, c = idx & 15u;\n"
        "            sA[idx] = (r0 + r < N) ? L[size_t(r0 + r) * N + (k0 + kk + c)] : 0.0f;\n"
        "            sB[idx] = (c0 + r < N) ? L[size_t(c0 + r) * N + (k0 + kk + c)] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = 0u; k < 16u; k += 8u) {\n"
        "            simdgroup_float8x8 Am[4], Bm[4];\n"
        "            for (uint i = 0u; i < 4u; i++) simdgroup_load(Am[i], sA + (qm + i * 8u) * 16u + k, 16u, ulong2(0, 0), false);\n"
        "            for (uint j = 0u; j < 4u; j++) simdgroup_load(Bm[j], sB + (qn + j * 8u) * 16u + k, 16u, ulong2(0, 0), true);\n"
        "            for (uint i = 0u; i < 4u; i++)\n"
        "                for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(C[i][j], Am[i], Bm[j], C[i][j]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    threadgroup float sC[32 * 32]; // store one quadrant at a time across 4 phases -> 4 KiB\n"
        "    for (uint sg = 0u; sg < 4u; sg++) {\n"
        "        if (sg_id == sg) {\n"
        "            for (uint i = 0u; i < 4u; i++)\n"
        "                for (uint j = 0u; j < 4u; j++) simdgroup_store(C[i][j], sC + (i * 8u) * 32u + j * 8u, 32u);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint gm = (sg >> 1) * 32u, gn = (sg & 1u) * 32u;\n"
        "        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "            uint r = idx >> 5, c = idx & 31u;\n"
        "            uint gr = r0 + gm + r, gc = c0 + gn + c;\n"
        "            if (gr < N && gc <= gr) L[size_t(gr) * N + gc] -= sC[idx];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "// GLS setup: fills FZ[N x (tp+1)] = [F | z], solves L * FZ = [F | z], Gf, beta_gls, alpha_w\n"
        "kernel void stat_krig_gls_prep(\n"
        "    device const float *oc [[buffer(0)]], device const float *ov [[buffer(1)]],\n"
        "    device float *FZ [[buffer(2)]], device StatStatDev *st [[buffer(3)]],\n"
        "    constant StatKrigP &p [[buffer(4)]], uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid >= p.n_obs) return;\n"
        "    uint nrhs = p.trend_p + 1u;\n"
        "    device float *row = FZ + size_t(gid) * nrhs;\n"
        "    row[0] = 1.0f;\n"
        "    if (p.trend_p > 1u) {\n"
        "        row[1] = oc[size_t(gid) * p.dim + 0u];\n"
        "        row[2] = oc[size_t(gid) * p.dim + 1u];\n"
        "        if (p.trend_p > 3u) row[3] = oc[size_t(gid) * p.dim + 2u];\n"
        "    }\n"
        "    row[p.trend_p] = ov[gid];\n"
        "}\n"
        "\n"
        "// Solves L * X = B in place (B is N x nrhs, nrhs <= 5, 1 TG, TG=64)\n"
        "kernel void stat_krig_trsm_small(\n"
        "    device const float *L [[buffer(0)]], device float *B [[buffer(1)]],\n"
        "    device StatStatDev *st [[buffer(2)]], constant StatKrigP &p [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint N = p.n_obs, nrhs = p.trend_p + 1u;\n"
        "    if (tid >= nrhs) return;\n"
        "    for (uint i = 0u; i < N; i++) {\n"
        "        float s = B[size_t(i) * nrhs + tid];\n"
        "        device const float *Li = L + size_t(i) * N;\n"
        "        for (uint k = 0u; k < i; k++) s = fma(-Li[k], B[size_t(k) * nrhs + tid], s);\n"
        "        B[size_t(i) * nrhs + tid] = s / Li[i];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Solves Gf = Vf^T Vf, beta_gls, r = vz - Vf*beta_gls, then L^T * alpha = r\n"
        "kernel void stat_krig_gls_finish(\n"
        "    device const float *L [[buffer(0)]], device const float *FZ [[buffer(1)]],\n"
        "    device float *Vf [[buffer(2)]], device float *alpha_w [[buffer(3)]],\n"
        "    device float *gls_buf [[buffer(4)]], device StatStatDev *st [[buffer(5)]],\n"
        "    constant StatKrigP &p [[buffer(6)]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (tid != 0u) return;\n"
        "    const uint N = p.n_obs, tp = p.trend_p, nrhs = tp + 1u;\n"
        "    float Gf[16], rhs[4], bgls[4];\n"
        "    for (uint i = 0u; i < 16u; i++) Gf[i] = 0.0f;\n"
        "    for (uint i = 0u; i < 4u; i++) rhs[i] = 0.0f;\n"
        "    for (uint i = 0u; i < N; i++) {\n"
        "        device const float *row = FZ + size_t(i) * nrhs;\n"
        "        float vz = row[tp];\n"
        "        for (uint a = 0u; a < tp; a++) {\n"
        "            float va = row[a];\n"
        "            Vf[size_t(i) * tp + a] = va;\n"
        "            rhs[a] = fma(va, vz, rhs[a]);\n"
        "            for (uint b = 0u; b <= a; b++) Gf[a * tp + b] = fma(va, row[b], Gf[a * tp + b]);\n"
        "        }\n"
        "    }\n"
        "    for (uint a = 0u; a < tp; a++) {\n"
        "        for (uint b = 0u; b <= a; b++) {\n"
        "            float s = Gf[a * tp + b];\n"
        "            for (uint k = 0u; k < b; k++) s = fma(-Gf[a * tp + k], Gf[b * tp + k], s);\n"
        "            if (a == b) {\n"
        "                if (!isfinite(s)) {\n"
        "                    atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed);\n"
        "                    return;\n"
        "                }\n"
        "                if (!(s > 0.0f)) {\n"
        "                    atomic_fetch_or_explicit(&st->status_flags, STAT_ST_RANGE, memory_order_relaxed);\n"
        "                    return;\n"
        "                }\n"
        "                Gf[a * tp + a] = sqrt(s);\n"
        "            } else Gf[a * tp + b] = s / Gf[b * tp + b];\n"
        "        }\n"
        "    }\n"
        "    float tmp[4];\n"
        "    for (uint a = 0u; a < tp; a++) {\n"
        "        float s = rhs[a];\n"
        "        for (uint k = 0u; k < a; k++) s = fma(-Gf[a * tp + k], tmp[k], s);\n"
        "        tmp[a] = s / Gf[a * tp + a];\n"
        "    }\n"
        "    for (uint aa = tp; aa > 0u; aa--) {\n"
        "        uint a = aa - 1u;\n"
        "        float s = tmp[a];\n"
        "        for (uint k = a + 1u; k < tp; k++) s = fma(-Gf[k * tp + a], bgls[k], s);\n"
        "        bgls[a] = s / Gf[a * tp + a];\n"
        "    }\n"
        "    for (uint a = 0u; a < 4u; a++) gls_buf[a] = a < tp ? bgls[a] : 0.0f;\n"
        "    for (uint i = 0u; i < 16u; i++) gls_buf[4u + i] = Gf[i];\n"
        "    for (uint i = 0u; i < N; i++) {\n"
        "        device const float *row = FZ + size_t(i) * nrhs;\n"
        "        float s = row[tp];\n"
        "        for (uint a = 0u; a < tp; a++) s = fma(-row[a], bgls[a], s);\n"
        "        alpha_w[i] = s;\n"
        "    }\n"
        "    // Back-substitute L^T * alpha_w = r\n"
        "    for (uint ii = N; ii > 0u; ii--) {\n"
        "        uint i = ii - 1u;\n"
        "        float s = alpha_w[i];\n"
        "        for (uint k = i + 1u; k < N; k++) s = fma(-L[size_t(k) * N + i], alpha_w[k], s);\n"
        "        alpha_w[i] = s / L[size_t(i) * N + i];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Query chunk cross-covariance Ksq[N * mb] and copy into A_mat[N * mb] (TG=16x16 SRAM-tiled)\n"
        "kernel void stat_krig_query_cov(\n"
        "    device const float *oc [[buffer(0)]], device const float *qc [[buffer(1)]],\n"
        "    device float *Ksq [[buffer(2)]], device float *A_mat [[buffer(3)]],\n"
        "    device StatStatDev *st [[buffer(4)]], constant StatKrigP &p [[buffer(5)]],\n"
        "    uint2 gid [[thread_position_in_grid]], uint2 lid [[thread_position_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    threadgroup float s_oc[16 * 3], s_qc[16 * 3];\n"
        "    uint j = gid.x, i = gid.y;\n"
        "    if (lid.x == 0u && i < p.n_obs) {\n"
        "        for (uint d = 0u; d < p.dim; d++) s_oc[lid.y * 3u + d] = oc[size_t(i) * p.dim + d];\n"
        "    }\n"
        "    if (lid.y == 0u && j < p.mb_chunk) {\n"
        "        for (uint d = 0u; d < p.dim; d++) s_qc[lid.x * 3u + d] = qc[size_t(p.q_chunk_off + j) * p.dim + d];\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (j >= p.mb_chunk || i >= p.n_obs) return;\n"
        "    float d0 = s_oc[lid.y * 3u + 0u] - s_qc[lid.x * 3u + 0u];\n"
        "    float d1 = s_oc[lid.y * 3u + 1u] - s_qc[lid.x * 3u + 1u];\n"
        "    float d2 = p.dim > 2u ? (s_oc[lid.y * 3u + 2u] - s_qc[lid.x * 3u + 2u]) : 0.0f;\n"
        "    float m = fmax(fmax(fabs(d0), fabs(d1)), fabs(d2));\n"
        "    float dist = 0.0f;\n"
        "    if (!isfinite(m)) {\n"
        "        dist = m;\n"
        "    } else if (m > 0.0f) {\n"
        "        float r0 = d0 / m, r1 = d1 / m, r2 = d2 / m;\n"
        "        dist = m * sqrt(r0 * r0 + r1 * r1 + r2 * r2);\n"
        "    }\n"
        "    float cv = gpu_krig_cov(p.model, dist, p.sill, p.range);\n"
        "    Ksq[size_t(i) * p.mb_chunk + j] = cv;\n"
        "    A_mat[size_t(i) * p.mb_chunk + j] = cv;\n"
        "}\n"
        "\n"
        "// Blocked NB=64 Query TRSM Stage 1: L_kk * A[k0:k0+bs, :] = A[k0:k0+bs, :]\n"
        "kernel void stat_krig_qtrsm_diag(\n"
        "    device const float *L [[buffer(0)]], device float *A_mat [[buffer(1)]],\n"
        "    device StatStatDev *st [[buffer(2)]], constant StatKrigP &p [[buffer(3)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint k0 = p.panel_k, N = p.n_obs, mb = p.mb_chunk;\n"
        "    const uint bs = min(64u, N - k0);\n"
        "    const uint col = bid * 64u + tid;\n"
        "    threadgroup float sL[64 * 64];\n"
        "    for (uint idx = tid; idx < bs * bs; idx += 64u) {\n"
        "        uint r = idx / bs, c = idx - r * bs;\n"
        "        sL[r * 64u + c] = (c <= r) ? L[size_t(k0 + r) * N + (k0 + c)] : 0.0f;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (col >= mb) return;\n"
        "    float x[64];\n"
        "    for (uint r = 0u; r < bs; r++) {\n"
        "        float s = A_mat[size_t(k0 + r) * mb + col];\n"
        "        for (uint c = 0u; c < r; c++) s = fma(-sL[r * 64u + c], x[c], s);\n"
        "        x[r] = s / sL[r * 64u + r];\n"
        "        A_mat[size_t(k0 + r) * mb + col] = x[r];\n"
        "    }\n"
        "}\n"
        "\n"
        "// Blocked NB=64 Query TRSM Stage 2: A[r0:, c0:] -= L[r0:, k0:] * A[k0:, c0:] (simdgroup_float8x8)\n"
        "kernel void stat_krig_qtrsm_gemm(\n"
        "    device const float *L [[buffer(0)]], device float *A_mat [[buffer(1)]],\n"
        "    device StatStatDev *st [[buffer(2)]], constant StatKrigP &p [[buffer(3)]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
        "    uint sg_id [[simdgroup_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint k0 = p.panel_k, N = p.n_obs, mb = p.mb_chunk;\n"
        "    const uint r0 = k0 + 64u + bid.y * 64u;\n"
        "    const uint c0 = bid.x * 64u;\n"
        "    if (r0 >= N || c0 >= mb) return;\n"
        "\n"
        "    threadgroup float sA[64 * 16], sB[16 * 64]; // 8 KiB total\n"
        "    uint qm = (sg_id >> 1) * 32u, qn = (sg_id & 1u) * 32u;\n"
        "    simdgroup_float8x8 C[4][4];\n"
        "    for (uint i = 0u; i < 4u; i++)\n"
        "        for (uint j = 0u; j < 4u; j++) C[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);\n"
        "\n"
        "    for (uint kk = 0u; kk < 64u; kk += 16u) {\n"
        "        for (uint idx = tid; idx < 64u * 16u; idx += 128u) {\n"
        "            uint r = idx >> 4, c = idx & 15u;\n"
        "            sA[idx] = (r0 + r < N) ? L[size_t(r0 + r) * N + (k0 + kk + c)] : 0.0f;\n"
        "            uint br = idx >> 6, bc = idx & 63u;\n"
        "            sB[idx] = (c0 + bc < mb) ? A_mat[size_t(k0 + kk + br) * mb + (c0 + bc)] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint k = 0u; k < 16u; k += 8u) {\n"
        "            simdgroup_float8x8 Am[4], Bm[4];\n"
        "            for (uint i = 0u; i < 4u; i++) simdgroup_load(Am[i], sA + (qm + i * 8u) * 16u + k, 16u, ulong2(0, 0), false);\n"
        "            for (uint j = 0u; j < 4u; j++) simdgroup_load(Bm[j], sB + k * 64u + (qn + j * 8u), 64u, ulong2(0, 0), false);\n"
        "            for (uint i = 0u; i < 4u; i++)\n"
        "                for (uint j = 0u; j < 4u; j++) simdgroup_multiply_accumulate(C[i][j], Am[i], Bm[j], C[i][j]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    threadgroup float sC[32 * 32];\n"
        "    for (uint sg = 0u; sg < 4u; sg++) {\n"
        "        if (sg_id == sg) {\n"
        "            for (uint i = 0u; i < 4u; i++)\n"
        "                for (uint j = 0u; j < 4u; j++) simdgroup_store(C[i][j], sC + (i * 8u) * 32u + j * 8u, 32u);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        uint gm = (sg >> 1) * 32u, gn = (sg & 1u) * 32u;\n"
        "        for (uint idx = tid; idx < 1024u; idx += 128u) {\n"
        "            uint r = idx >> 5, c = idx & 31u;\n"
        "            uint gr = r0 + gm + r, gc = c0 + gn + c;\n"
        "            if (gr < N && gc < mb) A_mat[size_t(gr) * mb + gc] -= sC[idx];\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_krig_query_fin(\n"
        "    device const float *Ksq [[buffer(0)]], device const float *A_mat [[buffer(1)]],\n"
        "    device const float *qc [[buffer(2)]], device const float *alpha_w [[buffer(3)]],\n"
        "    device const float *Vf [[buffer(4)]], device const float *gls_buf [[buffer(5)]],\n"
        "    device float *pred_out [[buffer(6)]], device float *var_out [[buffer(7)]],\n"
        "    device StatStatDev *st [[buffer(8)]], constant StatKrigP &p [[buffer(9)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid >= p.mb_chunk) return;\n"
        "    const uint qidx = p.q_chunk_off + gid, N = p.n_obs, mb = p.mb_chunk, tp = p.trend_p;\n"
        "    float f[4] = { 1.0f, 0.0f, 0.0f, 0.0f };\n"
        "    if (tp > 1u) {\n"
        "        f[1] = qc[size_t(qidx) * p.dim + 0u];\n"
        "        f[2] = qc[size_t(qidx) * p.dim + 1u];\n"
        "        if (tp > 3u) f[3] = qc[size_t(qidx) * p.dim + 2u];\n"
        "    }\n"
        "    float pred = 0.0f;\n"
        "    for (uint k = 0u; k < tp; k++) pred = fma(f[k], gls_buf[k], pred);\n"
        "    float a_sq = 0.0f;\n"
        "    float vfa[4] = { 0.0f, 0.0f, 0.0f, 0.0f };\n"
        "    for (uint i = 0u; i < N; i++) {\n"
        "        float kij = Ksq[size_t(i) * mb + gid];\n"
        "        float aij = A_mat[size_t(i) * mb + gid];\n"
        "        pred = fma(kij, alpha_w[i], pred);\n"
        "        a_sq = fma(aij, aij, a_sq);\n"
        "        device const float *vfi = Vf + size_t(i) * tp;\n"
        "        for (uint k = 0u; k < tp; k++) vfa[k] = fma(vfi[k], aij, vfa[k]);\n"
        "    }\n"
        "    float u[4], lagr = 0.0f;\n"
        "    for (uint k = 0u; k < tp; k++) {\n"
        "        float s = f[k] - vfa[k];\n"
        "        for (uint l = 0u; l < k; l++) s = fma(-gls_buf[4u + k * tp + l], u[l], s);\n"
        "        u[k] = s / gls_buf[4u + k * tp + k];\n"
        "        lagr = fma(u[k], u[k], lagr);\n"
        "    }\n"
        "    float kv = p.sill - a_sq + lagr;\n"
        "    if (!isfinite(pred) || !isfinite(kv)) {\n"
        "        atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    if (kv < 0.0f) kv = 0.0f;\n"
        "    pred_out[qidx] = pred;\n"
        "    var_out[qidx] = kv;\n"
        "}\n"
        "\n"
        "kernel void stat_krig_summary(\n"
        "    device const float *pred [[buffer(0)]], device const float *gls_buf [[buffer(1)]],\n"
        "    device StatStatDev *st [[buffer(2)]], device uint *sum_u [[buffer(3)]],\n"
        "    constant StatKrigP &p [[buffer(4)]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float stot[256], spk[256];\n"
        "    threadgroup StatSsq ssq_t[256];\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float lt = 0.0f, lp = 0.0f; StatSsq lq = {0.0f, 0.0f};\n"
        "    if (fl == 0u) {\n"
        "        for (uint i = p.q0 + tid; i < p.q1; i += 256u) {\n"
        "            float v = pred[i];\n"
        "            lt += v; lp = fmax(lp, fabs(v)); lq = ssq_add(lq, v);\n"
        "        }\n"
        "    }\n"
        "    stot[tid] = lt; spk[tid] = lp; ssq_t[tid] = lq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) {\n"
        "            stot[tid] += stot[tid + s]; spk[tid] = fmax(spk[tid], spk[tid + s]);\n"
        "            ssq_t[tid] = ssq_merge(ssq_t[tid], ssq_t[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        atomic_store_explicit(&st->max_iters, 1u, memory_order_relaxed);\n"
        "        write_summary(st, sum_u, p.has_sum, stot[0], gls_buf[0], spk[0], ssq_t[0],\n"
        "                      p.n_obs, p.q1 - p.q0, 0u, 0u);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Metal Shading Language Source — Part 3: Batched Spectral LMM + Wild Bootstrap
// ---------------------------------------------------------------------------

static NSString *stat_metal_source_part3(void)
{
    static const char src[] =
        "// ---- Op 5: Batched Spectral LMM Exact REML / ML & BLUP ----\n"
        "kernel void stat_lmm_validate(\n"
        "    device const float *UtX [[buffer(0)]], device const float *UtY [[buffer(1)]],\n"
        "    device const float *eig [[buffer(2)]], device StatStatDev *st [[buffer(3)]],\n"
        "    constant StatLmmP &p [[buffer(4)]],\n"
        "    uint gid [[thread_position_in_grid]], uint gsz [[threads_per_grid]]) {\n"
        "    uint fl = 0u;\n"
        "    size_t nx = size_t(p.n) * p.p;\n"
        "    for (size_t i = gid; i < nx; i += gsz) if (!isfinite(UtX[i])) fl |= STAT_ST_NONFINITE;\n"
        "    for (uint i = gid; i < p.n; i += gsz) {\n"
        "        float e = eig[i];\n"
        "        if (!isfinite(e)) fl |= STAT_ST_NONFINITE;\n"
        "        else if (e < 0.0f) fl |= STAT_ST_RANGE;\n"
        "    }\n"
        "    size_t ny = size_t(p.b1 - p.b0) * p.n;\n"
        "    device const float *yb = UtY + size_t(p.b0) * p.n;\n"
        "    for (size_t i = gid; i < ny; i += gsz) if (!isfinite(yb[i])) fl |= STAT_ST_NONFINITE;\n"
        "    if (fl != 0u) atomic_fetch_or_explicit(&st->status_flags, fl, memory_order_relaxed);\n"
        "}\n"
        "\n"
        "// Precomputes shared W_grid[G, N], Q_grid[G, P, N], and logdet_buf[G + 1]\n"
        "// bid = 0..G-1 -> grid point g; bid = G -> h2 = 0 (stores log|XtX| in ld_buf[G])\n"
        "kernel void stat_lmm_grid_prep(\n"
        "    device const float *UtX [[buffer(0)]], device const float *eig [[buffer(1)]],\n"
        "    device float *W_grid [[buffer(2)]], device float *Q_grid [[buffer(3)]],\n"
        "    device float *ld_buf [[buffer(4)]], device StatStatDev *st [[buffer(5)]],\n"
        "    constant StatLmmP &p [[buffer(6)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint G = p.G, N = p.n, P = p.p;\n"
        "    if (bid > G) return;\n"
        "    const bool is_h0 = (bid == G);\n"
        "    const float h2 = is_h0 ? 0.0f : (p.h2_min + (p.h2_max - p.h2_min) * (float(bid) / float(G - 1u)));\n"
        "    const float omh = 1.0f - h2;\n"
        "\n"
        "    threadgroup float sA[64 * 64]; // 16 KiB\n"
        "    threadgroup float sL0[64];\n"
        "    threadgroup atomic_uint sbad;\n"
        "    for (uint idx = tid; idx < P * P; idx += 64u) sA[idx] = 0.0f;\n"
        "    if (tid == 0u) atomic_store_explicit(&sbad, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    float l0 = 0.0f;\n"
        "    device float *Wg = is_h0 ? nullptr : (W_grid + size_t(bid) * N);\n"
        "    for (uint i = tid; i < N; i += 64u) {\n"
        "        float vi = fma(h2, eig[i], omh);\n"
        "        if (!(vi > 0.0f) || !isfinite(vi)) { atomic_fetch_or_explicit(&sbad, STAT_ST_RANGE, memory_order_relaxed); vi = 1.0f; }\n"
        "        float wi = 1.0f / vi;\n"
        "        if (!is_h0) Wg[i] = wi;\n"
        "        l0 += log(vi);\n"
        "    }\n"
        "    sL0[tid] = l0;\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    uint sb0 = atomic_load_explicit(&sbad, memory_order_relaxed);\n"
        "    if (sb0 != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, sb0, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    for (uint s = 32u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) sL0[tid] += sL0[tid + s];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    // Form A = UtX^T W UtX in parallel over (u, v) entries\n"
        "    for (uint idx = tid; idx < P * P; idx += 64u) {\n"
        "        uint u = idx / P, v = idx - u * P;\n"
        "        if (v <= u) {\n"
        "            float acc = 0.0f;\n"
        "            for (uint i = 0u; i < N; i++) {\n"
        "                float wi = is_h0 ? 1.0f : Wg[i];\n"
        "                acc = fma(wi * UtX[size_t(i) * P + u], UtX[size_t(i) * P + v], acc);\n"
        "            }\n"
        "            sA[u * P + v] = acc;\n"
        "            sA[v * P + u] = acc;\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    // Cholesky L L^T = A\n"
        "    for (uint k = 0u; k < P; k++) {\n"
        "        if (tid == 0u) {\n"
        "            float d = sA[k * P + k];\n"
        "            if (!isfinite(d)) atomic_fetch_or_explicit(&sbad, STAT_ST_NONFINITE, memory_order_relaxed);\n"
        "            else if (!(d > 0.0f)) atomic_fetch_or_explicit(&sbad, STAT_ST_RANGE, memory_order_relaxed);\n"
        "            else sA[k * P + k] = sqrt(d);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (atomic_load_explicit(&sbad, memory_order_relaxed) != 0u) break;\n"
        "        float lkk = sA[k * P + k];\n"
        "        for (uint i = k + 1u + tid; i < P; i += 64u) sA[i * P + k] /= lkk;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint i = k + 1u + tid; i < P; i += 64u) {\n"
        "            float lik = sA[i * P + k];\n"
        "            for (uint j = k + 1u; j <= i; j++) sA[i * P + j] = fma(-lik, sA[j * P + k], sA[i * P + j]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    uint sb1 = atomic_load_explicit(&sbad, memory_order_relaxed);\n"
        "    if (sb1 != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, sb1, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        float lx = 0.0f;\n"
        "        for (uint u = 0u; u < P; u++) lx += 2.0f * log(sA[u * P + u]);\n"
        "        if (is_h0) ld_buf[G] = lx;\n"
        "        else ld_buf[bid] = (p.criterion == 0u) ? (sL0[0] + lx) : sL0[0];\n"
        "    }\n"
        "    if (is_h0) return;\n"
        "    // Fill Q_grid[bid, k, i] where L * q_i = wi * x_i\n"
        "    device float *Qg = Q_grid + size_t(bid) * P * N;\n"
        "    for (uint i = tid; i < N; i += 64u) {\n"
        "        float wi = Wg[i];\n"
        "        float qv[64];\n"
        "        device const float *xi = UtX + size_t(i) * P;\n"
        "        for (uint k = 0u; k < P; k++) {\n"
        "            float s = wi * xi[k];\n"
        "            for (uint l = 0u; l < k; l++) s = fma(-sA[k * P + l], qv[l], s);\n"
        "            qv[k] = s / sA[k * P + k];\n"
        "            Qg[size_t(k) * N + i] = qv[k];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Helper evaluating exact profile REML/ML at h2 for one trait using TG=64\n"
        "template<uint PMAX, typename YPtr>\n"
        "static inline float lmm_tg_eval_h2(\n"
        "    device const float *UtX, YPtr yb, device const float *eig,\n"
        "    uint N, uint P, uint crit, float logdet_XtX, float h2, uint tid,\n"
        "    threadgroup float *sA, threadgroup float *sC, threadgroup float *sRed,\n"
        "    threadgroup uint &sbad, thread float &s2_out, bool want_beta,\n"
        "    threadgroup float *sBeta, threadgroup float *sSe) {\n"
        "    const float omh = 1.0f - h2;\n"
        "    const uint sg = tid >> 5, sl = tid & 31u;\n"
        "    float l0 = 0.0f, ywy = 0.0f;\n"
        "    uint bd = 0u;\n"
        "    float lc[PMAX];\n"
        "    for (uint u = 0u; u < P; u++) lc[u] = 0.0f;\n"
        "    if (P <= 4u) {\n"
        "        // Zero-spill pure-register Gram + score + yWy for P <= 4 (only 14 accumulators!)\n"
        "        float c0 = 0.0f, c1 = 0.0f, c2 = 0.0f, c3 = 0.0f;\n"
        "        float a00 = 0.0f, a10 = 0.0f, a11 = 0.0f;\n"
        "        float a20 = 0.0f, a21 = 0.0f, a22 = 0.0f;\n"
        "        float a30 = 0.0f, a31 = 0.0f, a32 = 0.0f, a33 = 0.0f;\n"
        "        for (uint i = tid; i < N; i += 64u) {\n"
        "            float vi = fma(h2, eig[i], omh);\n"
        "            if (!(vi > 0.0f) || !isfinite(vi)) { bd = STAT_ST_RANGE; vi = 1.0f; }\n"
        "            float wi = 1.0f / vi;\n"
        "            l0 += log(vi);\n"
        "            float yv = yb[i], wy = wi * yv;\n"
        "            ywy = fma(wy, yv, ywy);\n"
        "            device const float *xi = UtX + size_t(i) * P;\n"
        "            float x0 = xi[0];\n"
        "            float x1 = P > 1u ? xi[1] : 0.0f;\n"
        "            float x2 = P > 2u ? xi[2] : 0.0f;\n"
        "            float x3 = P > 3u ? xi[3] : 0.0f;\n"
        "            c0 = fma(wy, x0, c0); c1 = fma(wy, x1, c1);\n"
        "            c2 = fma(wy, x2, c2); c3 = fma(wy, x3, c3);\n"
        "            float w0 = wi * x0, w1 = wi * x1, w2 = wi * x2, w3 = wi * x3;\n"
        "            a00 = fma(w0, x0, a00);\n"
        "            a10 = fma(w1, x0, a10); a11 = fma(w1, x1, a11);\n"
        "            a20 = fma(w2, x0, a20); a21 = fma(w2, x1, a21); a22 = fma(w2, x2, a22);\n"
        "            a30 = fma(w3, x0, a30); a31 = fma(w3, x1, a31); a32 = fma(w3, x2, a32); a33 = fma(w3, x3, a33);\n"
        "        }\n"
        "        float sg_l0 = simd_sum(l0), sg_ywy = simd_sum(ywy);\n"
        "        uint sg_bd = simd_max(bd);\n"
        "        float sc0 = simd_sum(c0), sc1 = simd_sum(c1), sc2 = simd_sum(c2), sc3 = simd_sum(c3);\n"
        "        float sa00 = simd_sum(a00), sa10 = simd_sum(a10), sa11 = simd_sum(a11);\n"
        "        float sa20 = simd_sum(a20), sa21 = simd_sum(a21), sa22 = simd_sum(a22);\n"
        "        float sa30 = simd_sum(a30), sa31 = simd_sum(a31), sa32 = simd_sum(a32), sa33 = simd_sum(a33);\n"
        "        if (sl == 0u) {\n"
        "            sRed[sg] = sg_l0; sRed[2u + sg] = sg_ywy;\n"
        "            if (sg == 0u) sbad = sg_bd;\n"
        "            sRed[4u + sg * 4u + 0u] = sc0; sRed[4u + sg * 4u + 1u] = sc1;\n"
        "            sRed[4u + sg * 4u + 2u] = sc2; sRed[4u + sg * 4u + 3u] = sc3;\n"
        "            uint base = 64u + sg * 64u;\n"
        "            sA[base + 0u] = sa00;\n"
        "            if (P > 1u) { sA[base + P + 0u] = sa10; sA[base + P + 1u] = sa11; }\n"
        "            if (P > 2u) { sA[base + 2u * P + 0u] = sa20; sA[base + 2u * P + 1u] = sa21; sA[base + 2u * P + 2u] = sa22; }\n"
        "            if (P > 3u) { sA[base + 3u * P + 0u] = sa30; sA[base + 3u * P + 1u] = sa31; sA[base + 3u * P + 2u] = sa32; sA[base + 3u * P + 3u] = sa33; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sl == 0u && sg == 1u) sbad |= sg_bd;\n"
        "        if (tid < P * P) {\n"
        "            uint u = tid / P, v = tid - u * P;\n"
        "            if (v <= u) {\n"
        "                float tot = sA[64u + u * P + v] + sA[128u + u * P + v];\n"
        "                sA[u * P + v] = tot; sA[v * P + u] = tot;\n"
        "            }\n"
        "        }\n"
        "        if (tid < P) sC[tid] = sRed[4u + tid] + sRed[8u + tid];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sbad != 0u) return -FLT_MAX;\n"
        "    } else if (P <= 8u) {\n"
        "        // Zero-spill fixed-unrolled 8x8 register Gram + score + yWy (sA[64..191] staging, zero sA_sg!)\n"
        "        float lA[36];\n"
        "        float lcc[8];\n"
        "        #pragma unroll\n"
        "        for (uint t = 0u; t < 36u; t++) lA[t] = 0.0f;\n"
        "        #pragma unroll\n"
        "        for (uint u = 0u; u < 8u; u++) lcc[u] = 0.0f;\n"
        "        for (uint i = tid; i < N; i += 64u) {\n"
        "            float vi = fma(h2, eig[i], omh);\n"
        "            if (!(vi > 0.0f) || !isfinite(vi)) { bd = STAT_ST_RANGE; vi = 1.0f; }\n"
        "            float wi = 1.0f / vi;\n"
        "            l0 += log(vi);\n"
        "            float yv = yb[i], wy = wi * yv;\n"
        "            ywy = fma(wy, yv, ywy);\n"
        "            device const float *xi = UtX + size_t(i) * P;\n"
        "            float xr[8];\n"
        "            #pragma unroll\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                float xv = u < P ? xi[u] : 0.0f;\n"
        "                xr[u] = xv;\n"
        "                lcc[u] = fma(wy, xv, lcc[u]);\n"
        "            }\n"
        "            uint pos = 0u;\n"
        "            #pragma unroll\n"
        "            for (uint u = 0u; u < 8u; u++) {\n"
        "                float wxu = wi * xr[u];\n"
        "                #pragma unroll\n"
        "                for (uint v = 0u; v <= u; v++) {\n"
        "                    lA[pos] = fma(wxu, xr[v], lA[pos]);\n"
        "                    pos++;\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "        float sg_l0 = simd_sum(l0), sg_ywy = simd_sum(ywy);\n"
        "        uint sg_bd = simd_max(bd);\n"
        "        if (sl == 0u) {\n"
        "            sRed[sg] = sg_l0; sRed[2u + sg] = sg_ywy;\n"
        "            if (sg == 0u) sbad = sg_bd;\n"
        "        }\n"
        "        #pragma unroll\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            float sc = simd_sum(lcc[u]);\n"
        "            if (sl == 0u && u < P) sRed[4u + sg * P + u] = sc;\n"
        "        }\n"
        "        uint pos = 0u;\n"
        "        #pragma unroll\n"
        "        for (uint u = 0u; u < 8u; u++) {\n"
        "            #pragma unroll\n"
        "            for (uint v = 0u; v <= u; v++) {\n"
        "                float sa = simd_sum(lA[pos]);\n"
        "                pos++;\n"
        "                if (sl == 0u && u < P) sA[64u + sg * 64u + u * P + v] = sa;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sl == 0u && sg == 1u) sbad |= sg_bd;\n"
        "        if (tid < P * P) {\n"
        "            uint u = tid / P, v = tid - u * P;\n"
        "            if (v <= u) {\n"
        "                float tot = sA[64u + u * P + v] + sA[128u + u * P + v];\n"
        "                sA[u * P + v] = tot; sA[v * P + u] = tot;\n"
        "            }\n"
        "        }\n"
        "        if (tid < P) sC[tid] = sRed[4u + tid] + sRed[4u + P + tid];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (sbad != 0u) return -FLT_MAX;\n"
        "    } else {\n"
        "    for (uint i = tid; i < N; i += 64u) {\n"
        "        float vi = fma(h2, eig[i], omh);\n"
        "        if (!(vi > 0.0f) || !isfinite(vi)) { bd = STAT_ST_RANGE; vi = 1.0f; }\n"
        "        float wi = 1.0f / vi;\n"
        "        l0 += log(vi);\n"
        "        float yv = yb[i];\n"
        "        float wy = wi * yv;\n"
        "        ywy = fma(wy, yv, ywy);\n"
        "        device const float *xi = UtX + size_t(i) * P;\n"
        "        for (uint u = 0u; u < P; u++) lc[u] = fma(wy, xi[u], lc[u]);\n"
        "    }\n"
        "    // Reduce l0, ywy, c[P] across 64 threads (2 simdgroups)\n"
        "    float sg_l0 = simd_sum(l0), sg_ywy = simd_sum(ywy);\n"
        "    uint sg_bd = simd_max(bd);\n"
        "    if (sl == 0u) {\n"
        "        sRed[sg] = sg_l0; sRed[2u + sg] = sg_ywy;\n"
        "        if (sg == 0u) sbad = sg_bd;\n"
        "    }\n"
        "    for (uint u = 0u; u < P; u++) {\n"
        "        float sc = simd_sum(lc[u]);\n"
        "        if (sl == 0u) sRed[4u + sg * P + u] = sc;\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sl == 0u && sg == 1u) sbad |= sg_bd;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (sbad != 0u) return -FLT_MAX;\n"
        "\n"
        "    // Form A = UtX^T W UtX in parallel over lower-triangle entries (for P<=16: 136 entries)\n"
        "    for (uint idx = tid; idx < P * P; idx += 64u) {\n"
        "        uint u = idx / P, v = idx - u * P;\n"
        "        if (v <= u) {\n"
        "            float acc = 0.0f;\n"
        "            for (uint i = 0u; i < N; i++) {\n"
        "                float wi = 1.0f / fma(h2, eig[i], omh);\n"
        "                acc = fma(wi * UtX[size_t(i) * P + u], UtX[size_t(i) * P + v], acc);\n"
        "            }\n"
        "            sA[u * P + v] = acc; sA[v * P + u] = acc;\n"
        "        }\n"
        "    }\n"
        "    for (uint u = tid; u < P; u += 64u) sC[u] = sRed[4u + u] + sRed[4u + P + u];\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // Cholesky + solve on tid 0 (fast for P <= 16; row-parallel for larger P)\n"
        "    if (tid == 0u) {\n"
        "        float tot_l0 = sRed[0] + sRed[1];\n"
        "        float tot_ywy = sRed[2] + sRed[3];\n"
        "        bool ok = true;\n"
        "        float lx = 0.0f;\n"
        "        for (uint i = 0u; i < P && ok; i++) {\n"
        "            for (uint j = 0u; j <= i; j++) {\n"
        "                float s = sA[i * P + j];\n"
        "                for (uint k = 0u; k < j; k++) s = fma(-sA[i * P + k], sA[j * P + k], s);\n"
        "                if (i == j) {\n"
        "                    if (!(s > 0.0f) || !isfinite(s)) { ok = false; break; }\n"
        "                    float sq = sqrt(s);\n"
        "                    sA[i * P + i] = sq;\n"
        "                    lx += 2.0f * log(sq);\n"
        "                } else sA[i * P + j] = s / sA[j * P + j];\n"
        "            }\n"
        "        }\n"
        "        if (!ok) { sbad = STAT_ST_RANGE; sRed[0] = -FLT_MAX; }\n"
        "        else {\n"
        "            float z[PMAX], quad = 0.0f;\n"
        "            for (uint i = 0u; i < P; i++) {\n"
        "                float s = sC[i];\n"
        "                for (uint k = 0u; k < i; k++) s = fma(-sA[i * P + k], z[k], s);\n"
        "                z[i] = s / sA[i * P + i];\n"
        "                quad = fma(z[i], z[i], quad);\n"
        "            }\n"
        "            float rss = fmax(tot_ywy - quad, 1e-30f * (1.0f + tot_ywy));\n"
        "            float dof = (crit == 0u) ? float(N - P) : float(N);\n"
        "            float s2 = rss / dof;\n"
        "            float pen = (crit == 0u) ? (tot_l0 + lx - logdet_XtX) : tot_l0;\n"
        "            float ll = -0.5f * (dof * (STAT_LOG_2PI + 1.0f + log(s2)) + pen);\n"
        "            if (!isfinite(ll) || !isfinite(s2)) { sbad = STAT_ST_NONFINITE; ll = -FLT_MAX; }\n"
        "            sRed[0] = ll; sRed[1] = s2;\n"
        "            if (want_beta && sbad == 0u) {\n"
        "                for (uint ii = P; ii > 0u; ii--) {\n"
        "                    uint i = ii - 1u;\n"
        "                    float s = z[i];\n"
        "                    for (uint k = i + 1u; k < P; k++) s = fma(-sA[k * P + i], sBeta[k], s);\n"
        "                    float bi = s / sA[i * P + i];\n"
        "                    if (!isfinite(bi)) sbad = STAT_ST_NONFINITE;\n"
        "                    sBeta[i] = bi;\n"
        "                }\n"
        "                if (sSe != nullptr && sbad == 0u) {\n"
        "                    for (uint col = 0u; col < P; col++) {\n"
        "                        float vcol[PMAX];\n"
        "                        float d0 = 1.0f / sA[col * P + col];\n"
        "                        vcol[col] = d0; float acc = d0 * d0;\n"
        "                        for (uint i = col + 1u; i < P; i++) {\n"
        "                            float s = 0.0f;\n"
        "                            for (uint k = col; k < i; k++) s = fma(-sA[i * P + k], vcol[k], s);\n"
        "                            float v = s / sA[i * P + i];\n"
        "                            vcol[i] = v; acc = fma(v, v, acc);\n"
        "                        }\n"
        "                        float sv = sqrt(fmax(s2 * acc, 0.0f));\n"
        "                        if (!isfinite(sv)) sbad = STAT_ST_NONFINITE;\n"
        "                        sSe[col] = sv;\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "        }\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    s2_out = sRed[1];\n"
        "    return sRed[0];\n"
        "}\n"
        "\n"
        "template<uint PMAX, bool USE_SRAM>\n"
        "static inline void lmm_trait_core(\n"
        "    device const float *UtX, device const float *UtY, device const float *eig,\n"
        "    device const float *W_grid, device const float *Q_grid, device const float *ld_buf,\n"
        "    device float *beta_out, device float *h2_out, device float *ll_out,\n"
        "    device float *s2_out, device float *se_out, device float *lrt_out,\n"
        "    device float *pval_out, device float *blup_out, device StatStatDev *st,\n"
        "    constant StatLmmP &p, threadgroup float *sY, threadgroup float *sA,\n"
        "    threadgroup float *sC, threadgroup float *sBeta, threadgroup float *sSe,\n"
        "    threadgroup float *sRed, threadgroup uint &sbad, threadgroup uint &s_best_g,\n"
        "    threadgroup float &s_best_ll, uint bid, uint tid) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b = p.b0 + bid;\n"
        "    if (b >= p.b1) return;\n"
        "    const uint N = p.n, P = p.p, G = p.G;\n"
        "    const float dof = (p.criterion == 0u) ? float(N - P) : float(N);\n"
        "    const float ld_XtX = ld_buf[G];\n"
        "    device const float *yb_dev = UtY + size_t(b) * N;\n"
        "    if (USE_SRAM) {\n"
        "        for (uint i = tid; i < N; i += 64u) sY[i] = yb_dev[i];\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) { sbad = 0u; s_best_g = 0u; s_best_ll = -FLT_MAX; }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "\n"
        "    // 1. Evaluate all G shared grid points (zero-spill unrolled for P <= 4 and P <= 8)\n"
        "    const uint sg = tid >> 5, sl = tid & 31u;\n"
        "    for (uint g = 0u; g < G; g++) {\n"
        "        device const float *Wg = W_grid + size_t(g) * N;\n"
        "        device const float *Qg = Q_grid + size_t(g) * P * N;\n"
        "        float ywy = 0.0f;\n"
        "        if (P <= 4u) {\n"
        "            float q0 = 0.0f, q1 = 0.0f, q2 = 0.0f, q3 = 0.0f;\n"
        "            for (uint i = tid; i < N; i += 64u) {\n"
        "                float yv = USE_SRAM ? sY[i] : yb_dev[i];\n"
        "                ywy = fma(yv * yv, Wg[i], ywy);\n"
        "                q0 = fma(yv, Qg[i], q0);\n"
        "                if (P > 1u) q1 = fma(yv, Qg[size_t(N) + i], q1);\n"
        "                if (P > 2u) q2 = fma(yv, Qg[size_t(2u) * N + i], q2);\n"
        "                if (P > 3u) q3 = fma(yv, Qg[size_t(3u) * N + i], q3);\n"
        "            }\n"
        "            float sy = simd_sum(ywy);\n"
        "            float sq0 = simd_sum(q0), sq1 = simd_sum(q1), sq2 = simd_sum(q2), sq3 = simd_sum(q3);\n"
        "            if (sl == 0u) {\n"
        "                sRed[sg] = sy;\n"
        "                sRed[4u + sg * P + 0u] = sq0;\n"
        "                if (P > 1u) sRed[4u + sg * P + 1u] = sq1;\n"
        "                if (P > 2u) sRed[4u + sg * P + 2u] = sq2;\n"
        "                if (P > 3u) sRed[4u + sg * P + 3u] = sq3;\n"
        "            }\n"
        "        } else if (P <= 8u) {\n"
        "            float lq8[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};\n"
        "            for (uint i = tid; i < N; i += 64u) {\n"
        "                float yv = USE_SRAM ? sY[i] : yb_dev[i];\n"
        "                ywy = fma(yv * yv, Wg[i], ywy);\n"
        "                #pragma unroll\n"
        "                for (uint j = 0u; j < 8u; j++) {\n"
        "                    if (j < P) lq8[j] = fma(yv, Qg[size_t(j) * N + i], lq8[j]);\n"
        "                }\n"
        "            }\n"
        "            float sy = simd_sum(ywy);\n"
        "            if (sl == 0u) sRed[sg] = sy;\n"
        "            #pragma unroll\n"
        "            for (uint j = 0u; j < 8u; j++) {\n"
        "                float sq = simd_sum(lq8[j]);\n"
        "                if (sl == 0u && j < P) sRed[4u + sg * P + j] = sq;\n"
        "            }\n"
        "        } else {\n"
        "            float lq[PMAX];\n"
        "            for (uint j = 0u; j < P; j++) lq[j] = 0.0f;\n"
        "            for (uint i = tid; i < N; i += 64u) {\n"
        "                float yv = USE_SRAM ? sY[i] : yb_dev[i];\n"
        "                ywy = fma(yv * yv, Wg[i], ywy);\n"
        "                for (uint j = 0u; j < P; j++) lq[j] = fma(yv, Qg[size_t(j) * N + i], lq[j]);\n"
        "            }\n"
        "            float sy = simd_sum(ywy);\n"
        "            if (sl == 0u) sRed[sg] = sy;\n"
        "            for (uint j = 0u; j < P; j++) {\n"
        "                float sq = simd_sum(lq[j]);\n"
        "                if (sl == 0u) sRed[4u + sg * P + j] = sq;\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            float tot_ywy = sRed[0] + sRed[1];\n"
        "            float quad = 0.0f;\n"
        "            for (uint j = 0u; j < P; j++) {\n"
        "                float zj = sRed[4u + j] + sRed[4u + P + j];\n"
        "                quad = fma(zj, zj, quad);\n"
        "            }\n"
        "            float rss = fmax(tot_ywy - quad, 1e-30f * (1.0f + tot_ywy));\n"
        "            float pen = (p.criterion == 0u) ? (ld_buf[g] - ld_XtX) : ld_buf[g];\n"
        "            float ll = -0.5f * (dof * (STAT_LOG_2PI + 1.0f + log(rss / dof)) + pen);\n"
        "            if (ll > s_best_ll) { s_best_ll = ll; s_best_g = g; }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "\n"
        "    // 2. Golden-section refinement around s_best_g\n"
        "    const float inv_phi = 0.6180339887498949f;\n"
        "    uint bg = s_best_g;\n"
        "    float step_h = (p.h2_max - p.h2_min) / float(G - 1u);\n"
        "    float lo = bg > 0u ? (p.h2_min + float(bg - 1u) * step_h) : p.h2_min;\n"
        "    float hi = (bg + 1u < G) ? (p.h2_min + float(bg + 1u) * step_h) : p.h2_max;\n"
        "    float best_h2 = p.h2_min + float(bg) * step_h;\n"
        "    float best_ll = s_best_ll;\n"
        "    float dummy_s2 = 0.0f;\n"
        "    if (p.brent_iters > 0u && hi > lo) {\n"
        "        float x1 = hi - inv_phi * (hi - lo);\n"
        "        float x2 = lo + inv_phi * (hi - lo);\n"
        "        float f1 = USE_SRAM\n"
        "            ? lmm_tg_eval_h2<PMAX>(UtX, sY, eig, N, P, p.criterion, ld_XtX, x1, tid, sA, sC, sRed, sbad, dummy_s2, false, sBeta, nullptr)\n"
        "            : lmm_tg_eval_h2<PMAX>(UtX, yb_dev, eig, N, P, p.criterion, ld_XtX, x1, tid, sA, sC, sRed, sbad, dummy_s2, false, sBeta, nullptr);\n"
        "        float f2 = USE_SRAM\n"
        "            ? lmm_tg_eval_h2<PMAX>(UtX, sY, eig, N, P, p.criterion, ld_XtX, x2, tid, sA, sC, sRed, sbad, dummy_s2, false, sBeta, nullptr)\n"
        "            : lmm_tg_eval_h2<PMAX>(UtX, yb_dev, eig, N, P, p.criterion, ld_XtX, x2, tid, sA, sC, sRed, sbad, dummy_s2, false, sBeta, nullptr);\n"
        "        for (uint it = 0u; it < p.brent_iters && sbad == 0u; it++) {\n"
        "            if (f1 > f2) {\n"
        "                hi = x2; x2 = x1; f2 = f1;\n"
        "                x1 = hi - inv_phi * (hi - lo);\n"
        "                f1 = USE_SRAM\n"
        "                    ? lmm_tg_eval_h2<PMAX>(UtX, sY, eig, N, P, p.criterion, ld_XtX, x1, tid, sA, sC, sRed, sbad, dummy_s2, false, sBeta, nullptr)\n"
        "                    : lmm_tg_eval_h2<PMAX>(UtX, yb_dev, eig, N, P, p.criterion, ld_XtX, x1, tid, sA, sC, sRed, sbad, dummy_s2, false, sBeta, nullptr);\n"
        "            } else {\n"
        "                lo = x1; x1 = x2; f1 = f2;\n"
        "                x2 = lo + inv_phi * (hi - lo);\n"
        "                f2 = USE_SRAM\n"
        "                    ? lmm_tg_eval_h2<PMAX>(UtX, sY, eig, N, P, p.criterion, ld_XtX, x2, tid, sA, sC, sRed, sbad, dummy_s2, false, sBeta, nullptr)\n"
        "                    : lmm_tg_eval_h2<PMAX>(UtX, yb_dev, eig, N, P, p.criterion, ld_XtX, x2, tid, sA, sC, sRed, sbad, dummy_s2, false, sBeta, nullptr);\n"
        "            }\n"
        "        }\n"
        "        if (f1 > best_ll) { best_ll = f1; best_h2 = x1; }\n"
        "        if (f2 > best_ll) { best_ll = f2; best_h2 = x2; }\n"
        "    }\n"
        "    if (sbad != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, sbad, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "\n"
        "    // 3. Final exact GLS beta, SE, sigma2, LRT, Wald pval, BLUP\n"
        "    float final_s2 = 0.0f;\n"
        "    float final_ll = USE_SRAM\n"
        "        ? lmm_tg_eval_h2<PMAX>(UtX, sY, eig, N, P, p.criterion, ld_XtX, best_h2, tid, sA, sC, sRed, sbad, final_s2, true, sBeta, (p.has_se != 0u || p.has_pval != 0u) ? sSe : nullptr)\n"
        "        : lmm_tg_eval_h2<PMAX>(UtX, yb_dev, eig, N, P, p.criterion, ld_XtX, best_h2, tid, sA, sC, sRed, sbad, final_s2, true, sBeta, (p.has_se != 0u || p.has_pval != 0u) ? sSe : nullptr);\n"
        "    if (sbad != 0u) {\n"
        "        if (tid == 0u) atomic_fetch_or_explicit(&st->status_flags, sbad, memory_order_relaxed);\n"
        "        return;\n"
        "    }\n"
        "    float ll0 = final_ll;\n"
        "    if (p.has_lrt != 0u) {\n"
        "        ll0 = USE_SRAM\n"
        "            ? lmm_tg_eval_h2<PMAX>(UtX, sY, eig, N, P, p.criterion, ld_XtX, 0.0f, tid, sA, sC, sRed, sbad, dummy_s2, false, sBeta, nullptr)\n"
        "            : lmm_tg_eval_h2<PMAX>(UtX, yb_dev, eig, N, P, p.criterion, ld_XtX, 0.0f, tid, sA, sC, sRed, sbad, dummy_s2, false, sBeta, nullptr);\n"
        "    }\n"
        "    for (uint j = tid; j < P; j += 64u) {\n"
        "        beta_out[size_t(b) * P + j] = sBeta[j];\n"
        "        if (p.has_se != 0u) se_out[size_t(b) * P + j] = sSe[j];\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        h2_out[b] = best_h2;\n"
        "        ll_out[b] = final_ll;\n"
        "        if (p.has_s2 != 0u) s2_out[b] = final_s2;\n"
        "        if (p.has_lrt != 0u) lrt_out[b] = fmax(0.0f, 2.0f * (final_ll - ll0));\n"
        "        if (p.has_pval != 0u) {\n"
        "            float se_l = sSe[P - 1u];\n"
        "            float z = se_l > 0.0f ? (fabs(sBeta[P - 1u]) / se_l) : 0.0f;\n"
        "            pval_out[b] = gpu_erfc_pos(z / STAT_SQRT2);\n"
        "        }\n"
        "    }\n"
        "    if (p.has_blup != 0u) {\n"
        "        device float *udst = blup_out + size_t(b) * N;\n"
        "        float omh = 1.0f - best_h2;\n"
        "        for (uint i = tid; i < N; i += 64u) {\n"
        "            device const float *xi = UtX + size_t(i) * P;\n"
        "            float xb = 0.0f;\n"
        "            for (uint j = 0u; j < P; j++) xb = fma(xi[j], sBeta[j], xb);\n"
        "            float yv = USE_SRAM ? sY[i] : yb_dev[i];\n"
        "            float dk = eig[i];\n"
        "            udst[i] = ((best_h2 * dk) / fma(best_h2, dk, omh)) * (yv - xb);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_lmm_sram_16(\n"
        "    device const float *UtX [[buffer(0)]], device const float *UtY [[buffer(1)]],\n"
        "    device const float *eig [[buffer(2)]], device const float *Wg [[buffer(3)]],\n"
        "    device const float *Qg [[buffer(4)]], device const float *ld [[buffer(5)]],\n"
        "    device float *bo [[buffer(6)]], device float *h2o [[buffer(7)]],\n"
        "    device float *llo [[buffer(8)]], device float *s2o [[buffer(9)]],\n"
        "    device float *seo [[buffer(10)]], device float *lrto [[buffer(11)]],\n"
        "    device float *pvo [[buffer(12)]], device float *blpo [[buffer(13)]],\n"
        "    device StatStatDev *st [[buffer(14)]], constant StatLmmP &p [[buffer(15)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float sY[4096];\n"
        "    threadgroup float sA[16u * 16u], sC[16u], sBeta[16u], sSe[16u], sRed[4u + 32u];\n"
        "    threadgroup uint sbad, s_best_g;\n"
        "    threadgroup float s_best_ll;\n"
        "    lmm_trait_core<16u, true>(UtX, UtY, eig, Wg, Qg, ld, bo, h2o, llo, s2o, seo,\n"
        "                              lrto, pvo, blpo, st, p, sY, sA, sC, sBeta, sSe,\n"
        "                              sRed, sbad, s_best_g, s_best_ll, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void stat_lmm_general(\n"
        "    device const float *UtX [[buffer(0)]], device const float *UtY [[buffer(1)]],\n"
        "    device const float *eig [[buffer(2)]], device const float *Wg [[buffer(3)]],\n"
        "    device const float *Qg [[buffer(4)]], device const float *ld [[buffer(5)]],\n"
        "    device float *bo [[buffer(6)]], device float *h2o [[buffer(7)]],\n"
        "    device float *llo [[buffer(8)]], device float *s2o [[buffer(9)]],\n"
        "    device float *seo [[buffer(10)]], device float *lrto [[buffer(11)]],\n"
        "    device float *pvo [[buffer(12)]], device float *blpo [[buffer(13)]],\n"
        "    device StatStatDev *st [[buffer(14)]], constant StatLmmP &p [[buffer(15)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float sY[4];\n"
        "    threadgroup float sA[64u * 64u], sC[64u], sBeta[64u], sSe[64u], sRed[4u + 128u];\n"
        "    threadgroup uint sbad, s_best_g;\n"
        "    threadgroup float s_best_ll;\n"
        "    lmm_trait_core<64u, false>(UtX, UtY, eig, Wg, Qg, ld, bo, h2o, llo, s2o, seo,\n"
        "                               lrto, pvo, blpo, st, p, sY, sA, sC, sBeta, sSe,\n"
        "                               sRed, sbad, s_best_g, s_best_ll, bid, tid);\n"
        "}\n"
        "\n"
        "kernel void stat_lmm_summary(\n"
        "    device const float *llo [[buffer(0)]], device StatStatDev *st [[buffer(1)]],\n"
        "    device uint *sum_u [[buffer(2)]], constant StatLmmP &p [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float stot[256], spk[256];\n"
        "    threadgroup StatSsq ssq_t[256];\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float lt = 0.0f, lp = 0.0f; StatSsq lq = {0.0f, 0.0f};\n"
        "    if (fl == 0u) {\n"
        "        for (uint b = p.b0 + tid; b < p.b1; b += 256u) {\n"
        "            float v = llo[b];\n"
        "            lt += v; lp = fmax(lp, fabs(v)); lq = ssq_add(lq, v);\n"
        "        }\n"
        "    }\n"
        "    stot[tid] = lt; spk[tid] = lp; ssq_t[tid] = lq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) {\n"
        "            stot[tid] += stot[tid + s]; spk[tid] = fmax(spk[tid], spk[tid + s]);\n"
        "            ssq_t[tid] = ssq_merge(ssq_t[tid], ssq_t[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        atomic_store_explicit(&st->max_iters, p.brent_iters, memory_order_relaxed);\n"
        "        write_summary(st, sum_u, p.has_sum, stot[0], spk[0], spk[0], ssq_t[0],\n"
        "                      p.b1 - p.b0, p.n, p.p, 0u);\n"
        "    }\n"
        "}\n"
        "\n"
        "// ---- Op 6: Bit-Identical Parallel Wild Bootstrap (Philox4x32-10) ----\n"
        "#pragma clang fp contract(off)\n"
        "static inline uint4 stat_philox4x32_10(uint c0, uint c1, uint c2, uint c3,\n"
        "                                       uint k0, uint k1) {\n"
        "    const uint M0 = 0xD2511F53u, M1 = 0xCD9E8D57u;\n"
        "    const uint W0 = 0x9E3779B9u, W1 = 0xBB67AE85u;\n"
        "    for (uint it = 0u; it < 10u; it++) {\n"
        "        uint hi0 = mulhi(M0, c0), lo0 = M0 * c0;\n"
        "        uint hi1 = mulhi(M1, c2), lo1 = M1 * c2;\n"
        "        c0 = hi1 ^ c1 ^ k0; c1 = lo1;\n"
        "        c2 = hi0 ^ c3 ^ k1; c3 = lo0;\n"
        "        k0 += W0; k1 += W1;\n"
        "    }\n"
        "    return uint4(c0, c1, c2, c3);\n"
        "}\n"
        "\n"
        "static inline float stat_logf_exact(float x) {\n"
        "    uint ix = as_type<uint>(x);\n"
        "    int e = int(ix >> 23) - 127;\n"
        "    uint im = (ix & 0x007FFFFFu) | 0x3F800000u;\n"
        "    if (im > 0x3FB504F3u) { im -= 0x00800000u; e += 1; }\n"
        "    float m = as_type<float>(im);\n"
        "    float t = (m - 1.0f) / (m + 1.0f);\n"
        "    float t2 = t * t;\n"
        "    float p = fma(t2, 0.11111111f, 0.14285714f);\n"
        "    p = fma(t2, p, 0.2f);\n"
        "    p = fma(t2, p, 0.33333334f);\n"
        "    float t2x = 2.0f * t;\n"
        "    float lm = fma(t2x * t2, p, t2x);\n"
        "    float ef = float(e);\n"
        "    return fma(ef, 0.693145751953125f, fma(ef, 1.4286068203094172e-6f, lm));\n"
        "}\n"
        "\n"
        "static inline float2 stat_sincos_turn(float u) {\n"
        "    float qf = floor(fma(4.0f, u, 0.5f));\n"
        "    uint q = uint(int(qf));\n"
        "    float r = fma(4.0f, u, -qf) * 1.5707963267948966f;\n"
        "    float r2 = r * r;\n"
        "    float sp = fma(r2, 2.75573192e-6f, -1.98412698e-4f);\n"
        "    sp = fma(r2, sp, 8.33333333e-3f);\n"
        "    sp = fma(r2, sp, -1.66666667e-1f);\n"
        "    float sr = fma(r * r2, sp, r);\n"
        "    float cp = fma(r2, 2.48015873e-5f, -1.38888889e-3f);\n"
        "    cp = fma(r2, cp, 4.16666667e-2f);\n"
        "    cp = fma(r2, cp, -0.5f);\n"
        "    float cr = fma(r2, cp, 1.0f);\n"
        "    switch (q & 3u) {\n"
        "    case 0u: return float2(sr, cr);\n"
        "    case 1u: return float2(cr, -sr);\n"
        "    case 2u: return float2(-sr, -cr);\n"
        "    default: return float2(-cr, sr);\n"
        "    }\n"
        "}\n"
        "\n"
        "static inline float2 stat_box_muller(uint r0, uint r1) {\n"
        "    float u0 = (float(r0 >> 8) + 0.5f) * 5.9604644775390625e-8f;\n"
        "    float u1 = (float(r1 >> 8) + 0.5f) * 5.9604644775390625e-8f;\n"
        "    float rad = precise::sqrt(-2.0f * stat_logf_exact(u0));\n"
        "    float2 sc = stat_sincos_turn(u1);\n"
        "    return float2(rad * sc.y, rad * sc.x);\n"
        "}\n"
        "\n"
        "static inline float stat_mammen_val(uint r) {\n"
        "    return r < 3107867164u ? -0.6180339887498949f : 1.6180339887498949f;\n"
        "}\n"
        "\n"
        "static inline float stat_probit_dev(float p) {\n"
        "    if (p <= 1e-7f) p = 1e-7f;\n"
        "    if (p >= 1.0f - 1e-7f) p = 1.0f - 1e-7f;\n"
        "    const float a1 = -3.969683028665376e+01f, a2 = 2.209460984245205e+02f;\n"
        "    const float a3 = -2.759285104469687e+02f, a4 = 1.383577518672690e+02f;\n"
        "    const float a5 = -3.066479806614716e+01f, a6 = 2.506628277459239e+00f;\n"
        "    const float b1 = -5.447609879822406e+01f, b2 = 1.615858368580409e+02f;\n"
        "    const float b3 = -1.556989798598866e+02f, b4 = 6.680131188771972e+01f;\n"
        "    const float b5 = -1.328068155288572e+01f;\n"
        "    const float c1 = -7.784894002430293e-03f, c2 = -3.223964580411365e-01f;\n"
        "    const float c3 = -2.400758277161838e+00f, c4 = -2.549732539343734e+00f;\n"
        "    const float c5 =  4.374664141464968e+00f, c6 =  2.938163982698783e+00f;\n"
        "    const float d1 =  7.784695709041462e-03f, d2 =  3.224671290700398e-01f;\n"
        "    const float d3 =  2.445134137142996e+00f, d4 =  3.754408661907416e+00f;\n"
        "    if (p < 0.02425f) {\n"
        "        float q = precise::sqrt(-2.0f * log(p));\n"
        "        float num = fma(fma(fma(fma(fma(c1, q, c2), q, c3), q, c4), q, c5), q, c6);\n"
        "        float den = fma(fma(fma(fma(d1, q, d2), q, d3), q, d4), q, 1.0f);\n"
        "        return num / den;\n"
        "    }\n"
        "    if (p > 0.97575f) {\n"
        "        float q = precise::sqrt(-2.0f * log(1.0f - p));\n"
        "        float num = fma(fma(fma(fma(fma(c1, q, c2), q, c3), q, c4), q, c5), q, c6);\n"
        "        float den = fma(fma(fma(fma(d1, q, d2), q, d3), q, d4), q, 1.0f);\n"
        "        return -(num / den);\n"
        "    }\n"
        "    float q = p - 0.5f, r = q * q;\n"
        "    float num = fma(fma(fma(fma(fma(a1, r, a2), r, a3), r, a4), r, a5), r, a6) * q;\n"
        "    float den = fma(fma(fma(fma(fma(b1, r, b2), r, b3), r, b4), r, b5), r, 1.0f);\n"
        "    return num / den;\n"
        "}\n"
        "\n"
        "static inline float stat_norm_cdf_dev(float z) {\n"
        "    float ec = gpu_erfc_pos(fabs(z) * 0.7071067811865475f);\n"
        "    return z >= 0.0f ? (1.0f - 0.5f * ec) : (0.5f * ec);\n"
        "}\n"
        "\n"
        "// Op-for-op bit-identical base OLS + Ginv + influence matrix A[N*P] + HC0 SE\n"
        "kernel void stat_boot_prep_gram(\n"
        "    device const float *X [[buffer(0)]], device const float *y [[buffer(1)]],\n"
        "    device float *G [[buffer(2)]], device float *rhs [[buffer(3)]],\n"
        "    device StatStatDev *st [[buffer(4)]], constant StatBootP &p [[buffer(5)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    const uint N = p.n, P = p.p;\n"
        "    // Validate finiteness first across all X and y\n"
        "    if (gid < N) {\n"
        "        if (!isfinite(y[gid])) atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed);\n"
        "        device const float *xi = X + size_t(gid) * P;\n"
        "        for (uint j = 0u; j < P; j++) if (!isfinite(xi[j])) { atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed); break; }\n"
        "    }\n"
        "    if (gid < P) {\n"
        "        float sr = 0.0f;\n"
        "        for (uint k0 = 0u; k0 < N; k0 += 32u) {\n"
        "            uint k1 = min(k0 + 32u, N);\n"
        "            float s = 0.0f;\n"
        "            for (uint i = k0; i < k1; i++) s = fma(X[size_t(i) * P + gid], y[i], s);\n"
        "            sr += s;\n"
        "        }\n"
        "        rhs[gid] = sr;\n"
        "    }\n"
        "    if (gid < P * P) {\n"
        "        uint u = gid / P, v = gid - u * P;\n"
        "        if (v <= u) {\n"
        "            float sg = 0.0f;\n"
        "            for (uint k0 = 0u; k0 < N; k0 += 32u) {\n"
        "                uint k1 = min(k0 + 32u, N);\n"
        "                float s = 0.0f;\n"
        "                for (uint i = k0; i < k1; i++) s = fma(X[size_t(i) * P + u], X[size_t(i) * P + v], s);\n"
        "                sg += s;\n"
        "            }\n"
        "            if (u == v) sg += p.l2_penalty;\n"
        "            G[size_t(u) * P + v] = sg;\n"
        "            G[size_t(v) * P + u] = sg;\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_boot_prep_solve(\n"
        "    device float *G [[buffer(0)]], device const float *rhs [[buffer(1)]],\n"
        "    device float *beta_hat [[buffer(2)]], device float *Ginv [[buffer(3)]],\n"
        "    device float *bhat_out [[buffer(4)]], device StatStatDev *st [[buffer(5)]],\n"
        "    constant StatBootP &p [[buffer(6)]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (tid != 0u) return;\n"
        "    const uint P = p.p;\n"
        "    for (uint i = 0u; i < P; i++) {\n"
        "        for (uint j = 0u; j <= i; j++) {\n"
        "            float s = G[i * P + j];\n"
        "            if (!isfinite(s)) { atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed); return; }\n"
        "            for (uint k = 0u; k < j; k++) s = fma(-G[i * P + k], G[j * P + k], s);\n"
        "            if (i == j) {\n"
        "                if (!(s > 0.0f) || !isfinite(s)) { atomic_fetch_or_explicit(&st->status_flags, STAT_ST_RANGE, memory_order_relaxed); return; }\n"
        "                G[i * P + i] = precise::sqrt(s);\n"
        "            } else G[i * P + j] = s / G[j * P + j];\n"
        "        }\n"
        "    }\n"
        "    float tmp[128];\n"
        "    for (uint i = 0u; i < P; i++) {\n"
        "        float s = rhs[i];\n"
        "        for (uint k = 0u; k < i; k++) s = fma(-G[i * P + k], tmp[k], s);\n"
        "        tmp[i] = s / G[i * P + i];\n"
        "    }\n"
        "    for (uint ii = P; ii > 0u; ii--) {\n"
        "        uint i = ii - 1u;\n"
        "        float s = tmp[i];\n"
        "        for (uint k = i + 1u; k < P; k++) s = fma(-G[k * P + i], beta_hat[k], s);\n"
        "        float bv = s / G[i * P + i];\n"
        "        if (!isfinite(bv)) { atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed); return; }\n"
        "        beta_hat[i] = bv;\n"
        "        if (p.has_bhat != 0u) bhat_out[i] = bv;\n"
        "    }\n"
        "    for (uint col = 0u; col < P; col++) {\n"
        "        float z[128];\n"
        "        for (uint i = 0u; i < col; i++) z[i] = 0.0f;\n"
        "        z[col] = 1.0f / G[col * P + col];\n"
        "        for (uint i = col + 1u; i < P; i++) {\n"
        "            float s = 0.0f;\n"
        "            for (uint k = col; k < i; k++) s = fma(-G[i * P + k], z[k], s);\n"
        "            z[i] = s / G[i * P + i];\n"
        "        }\n"
        "        for (uint ii = P; ii > 0u; ii--) {\n"
        "            uint i = ii - 1u;\n"
        "            float s = z[i];\n"
        "            for (uint k = i + 1u; k < P; k++) s = fma(-G[k * P + i], Ginv[k * P + col], s);\n"
        "            Ginv[i * P + col] = s / G[i * P + i];\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_boot_prep_A(\n"
        "    device const float *X [[buffer(0)]], device const float *y [[buffer(1)]],\n"
        "    device const float *beta_hat [[buffer(2)]], device const float *Ginv [[buffer(3)]],\n"
        "    device float *A_out [[buffer(4)]], device StatStatDev *st [[buffer(5)]],\n"
        "    constant StatBootP &p [[buffer(6)]], uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid >= p.n) return;\n"
        "    const uint P = p.p;\n"
        "    device const float *xi = X + size_t(gid) * P;\n"
        "    float yh = 0.0f;\n"
        "    for (uint j = 0u; j < P; j++) yh = fma(xi[j], beta_hat[j], yh);\n"
        "    float ei = y[gid] - yh;\n"
        "    if (!isfinite(ei)) { atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed); return; }\n"
        "    device float *Ai = A_out + size_t(gid) * P;\n"
        "    for (uint j = 0u; j < P; j++) {\n"
        "        float s = 0.0f;\n"
        "        for (uint k = 0u; k < P; k++) s = fma(xi[k], Ginv[k * P + j], s);\n"
        "        float v = ei * s;\n"
        "        if (!isfinite(v)) atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed);\n"
        "        Ai[j] = v;\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_boot_prep_se(\n"
        "    device const float *A [[buffer(0)]], device float *se_hc0 [[buffer(1)]],\n"
        "    device StatStatDev *st [[buffer(2)]], constant StatBootP &p [[buffer(3)]],\n"
        "    uint gid [[thread_position_in_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    if (gid >= p.p) return;\n"
        "    float s2 = 0.0f;\n"
        "    for (uint i = 0u; i < p.n; i++) {\n"
        "        float a = A[size_t(i) * p.p + gid];\n"
        "        s2 = fma(a, a, s2);\n"
        "    }\n"
        "    se_hc0[gid] = precise::sqrt(fmax(s2, 0.0f));\n"
        "}\n"
        "\n"
        "// Ultra-fast BIT-IDENTICAL (0 ULP vs CPU!) Wild Bootstrap kernel:\n"
        "// TG = 64 threads = 64 replicates, processing a 16-column strip of P!\n"
        "// Collaboratively stages 32 x 16 tile of A into sA[32][16] (2 KiB SRAM, 100% broadcast!),\n"
        "// unpacks each wild multiplier ONCE per t across 4 float4 registers (zero stack spills!).\n"
        "kernel void stat_boot_run(\n"
        "    device const float *A [[buffer(0)]], device const float *beta_hat [[buffer(1)]],\n"
        "    device float *beta_boot [[buffer(2)]], device StatStatDev *st [[buffer(3)]],\n"
        "    constant StatBootP &p [[buffer(4)]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint b = p.b0 + bid.x * 64u + tid;\n"
        "    const uint j0 = bid.y * 16u;\n"
        "    const uint jc = min(16u, p.p > j0 ? (p.p - j0) : 0u);\n"
        "    const uint N = p.n, P = p.p;\n"
        "    const bool valid_b = (b < p.b1);\n"
        "\n"
        "    alignas(16) threadgroup float sA[32][16]; // 2 KiB SRAM, 64B-aligned rows -> 128-bit float4 broadcasts!\n"
        "    float4 a0 = float4(0.0f), a1 = float4(0.0f), a2 = float4(0.0f), a3 = float4(0.0f);\n"
        "\n"
        "    uint4 cached_r = uint4(0u);\n"
        "    for (uint k0 = 0u, blk = 0u; k0 < N; k0 += 32u, blk++) {\n"
        "        uint kc = min(32u, N - k0);\n"
        "        for (uint idx = tid; idx < 32u * 16u; idx += 64u) {\n"
        "            uint r = idx >> 4, c = idx & 15u;\n"
        "            sA[r][c] = (r < kc && c < jc) ? A[size_t(k0 + r) * P + (j0 + c)] : 0.0f;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (valid_b) {\n"
        "            float4 c0 = float4(0.0f), c1 = float4(0.0f), c2 = float4(0.0f), c3 = float4(0.0f);\n"
        "            if (p.kind == 0u) {\n"
        "                uint w_idx = blk & 3u;\n"
        "                if (w_idx == 0u) {\n"
        "                    cached_r = stat_philox4x32_10(b, blk >> 2, p.stream_lo, p.stream_hi, p.seed_lo, p.seed_hi);\n"
        "                }\n"
        "                uint w = (w_idx == 0u) ? cached_r.x : (w_idx == 1u) ? cached_r.y : (w_idx == 2u) ? cached_r.z : cached_r.w;\n"
        "                if (kc == 32u) {\n"
        "                    #pragma unroll 8\n"
        "                    for (uint t = 0u; t < 32u; t++) {\n"
        "                        float wt = as_type<float>(0xBF800000u ^ ((w & 1u) << 31));\n"
        "                        w >>= 1;\n"
        "                        threadgroup const float4 *row = (threadgroup const float4 *)(sA[t]);\n"
        "                        c0 = fma(wt, row[0], c0);\n"
        "                        c1 = fma(wt, row[1], c1);\n"
        "                        c2 = fma(wt, row[2], c2);\n"
        "                        c3 = fma(wt, row[3], c3);\n"
        "                    }\n"
        "                } else {\n"
        "                    for (uint t = 0u; t < kc; t++) {\n"
        "                        float wt = as_type<float>(0xBF800000u ^ ((w & 1u) << 31));\n"
        "                        w >>= 1;\n"
        "                        threadgroup const float4 *row = (threadgroup const float4 *)(sA[t]);\n"
        "                        c0 = fma(wt, row[0], c0);\n"
        "                        c1 = fma(wt, row[1], c1);\n"
        "                        c2 = fma(wt, row[2], c2);\n"
        "                        c3 = fma(wt, row[3], c3);\n"
        "                    }\n"
        "                }\n"
        "            } else {\n"
        "                for (uint q = 0u; q * 4u < kc; q++) {\n"
        "                    uint4 r = stat_philox4x32_10(b, blk * 8u + q, p.stream_lo, p.stream_hi, p.seed_lo, p.seed_hi);\n"
        "                    float4 w4;\n"
        "                    if (p.kind == 1u) {\n"
        "                        w4 = float4(stat_mammen_val(r.x), stat_mammen_val(r.y),\n"
        "                                    stat_mammen_val(r.z), stat_mammen_val(r.w));\n"
        "                    } else {\n"
        "                        float2 z01 = stat_box_muller(r.x, r.y);\n"
        "                        float2 z23 = stat_box_muller(r.z, r.w);\n"
        "                        w4 = float4(z01.x, z01.y, z23.x, z23.y);\n"
        "                    }\n"
        "                    uint base = q * 4u;\n"
        "                    if (base + 0u < kc) {\n"
        "                        threadgroup const float4 *row = (threadgroup const float4 *)(sA[base + 0u]);\n"
        "                        c0 = fma(w4.x, row[0], c0); c1 = fma(w4.x, row[1], c1);\n"
        "                        c2 = fma(w4.x, row[2], c2); c3 = fma(w4.x, row[3], c3);\n"
        "                    }\n"
        "                    if (base + 1u < kc) {\n"
        "                        threadgroup const float4 *row = (threadgroup const float4 *)(sA[base + 1u]);\n"
        "                        c0 = fma(w4.y, row[0], c0); c1 = fma(w4.y, row[1], c1);\n"
        "                        c2 = fma(w4.y, row[2], c2); c3 = fma(w4.y, row[3], c3);\n"
        "                    }\n"
        "                    if (base + 2u < kc) {\n"
        "                        threadgroup const float4 *row = (threadgroup const float4 *)(sA[base + 2u]);\n"
        "                        c0 = fma(w4.z, row[0], c0); c1 = fma(w4.z, row[1], c1);\n"
        "                        c2 = fma(w4.z, row[2], c2); c3 = fma(w4.z, row[3], c3);\n"
        "                    }\n"
        "                    if (base + 3u < kc) {\n"
        "                        threadgroup const float4 *row = (threadgroup const float4 *)(sA[base + 3u]);\n"
        "                        c0 = fma(w4.w, row[0], c0); c1 = fma(w4.w, row[1], c1);\n"
        "                        c2 = fma(w4.w, row[2], c2); c3 = fma(w4.w, row[3], c3);\n"
        "                    }\n"
        "                }\n"
        "            }\n"
        "            a0 += c0; a1 += c1; a2 += c2; a3 += c3;\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (valid_b) {\n"
        "        device float *dst = beta_boot + size_t(b) * P + j0;\n"
        "        float out16[16] = {\n"
        "            a0.x, a0.y, a0.z, a0.w, a1.x, a1.y, a1.z, a1.w,\n"
        "            a2.x, a2.y, a2.z, a2.w, a3.x, a3.y, a3.z, a3.w\n"
        "        };\n"
        "        bool bad = false;\n"
        "        for (uint j = 0u; j < jc; j++) {\n"
        "            float val = beta_hat[j0 + j] + out16[j];\n"
        "            if (!isfinite(val)) bad = true;\n"
        "            dst[j] = val;\n"
        "        }\n"
        "        if (bad) atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed);\n"
        "    }\n"
        "}\n"
        "\n"
        "// Multi-TG Stage 1: parallel mean partials + Westfall-Young max-T counts (64 TGs x 128 threads)\n"
        "kernel void stat_boot_post_mean_wy(\n"
        "    device const float *beta_boot [[buffer(0)]], device const float *beta_hat [[buffer(1)]],\n"
        "    device const float *se_hc0 [[buffer(2)]], device float *mean_part [[buffer(3)]],\n"
        "    device atomic_uint *wy_cnt [[buffer(4)]], device StatStatDev *st [[buffer(5)]],\n"
        "    constant StatBootP &p [[buffer(6)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]],\n"
        "    uint ntg [[threadgroups_per_grid]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint B = p.B, P = p.p;\n"
        "    const uint r0 = uint((ulong(B) * bid) / ntg);\n"
        "    const uint r1 = uint((ulong(B) * (bid + 1u)) / ntg);\n"
        "    threadgroup float s_bh[128], s_se[128], s_tobs[128];\n"
        "    threadgroup atomic_uint s_ge[128];\n"
        "    for (uint j = tid; j < P; j += 128u) {\n"
        "        float bh = beta_hat[j], se = se_hc0[j];\n"
        "        s_bh[j] = bh; s_se[j] = se;\n"
        "        s_tobs[j] = se > 0.0f ? (fabs(bh) / se) : 0.0f;\n"
        "        atomic_store_explicit(&s_ge[j], 0u, memory_order_relaxed);\n"
        "    }\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (p.has_cov != 0u) {\n"
        "        for (uint j = tid; j < P; j += 128u) {\n"
        "            float s = 0.0f;\n"
        "            for (uint b = r0; b < r1; b++) s += beta_boot[size_t(b) * P + j];\n"
        "            mean_part[size_t(bid) * P + j] = s;\n"
        "        }\n"
        "    }\n"
        "    if (p.has_pwy != 0u) {\n"
        "        for (uint b = r0 + tid; b < r1; b += 128u) {\n"
        "            device const float *row = beta_boot + size_t(b) * P;\n"
        "            float mt = 0.0f;\n"
        "            for (uint j = 0u; j < P; j++) {\n"
        "                float se = s_se[j];\n"
        "                float tj = se > 0.0f ? (fabs(row[j] - s_bh[j]) / se) : 0.0f;\n"
        "                mt = fmax(mt, tj);\n"
        "            }\n"
        "            for (uint j = 0u; j < P; j++) {\n"
        "                if (mt >= s_tobs[j]) atomic_fetch_add_explicit(&s_ge[j], 1u, memory_order_relaxed);\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        for (uint j = tid; j < P; j += 128u) {\n"
        "            uint c = atomic_load_explicit(&s_ge[j], memory_order_relaxed);\n"
        "            if (c != 0u) atomic_fetch_add_explicit(&wy_cnt[j], c, memory_order_relaxed);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Stage 2: reduce mean_part[64, P] -> mean_vec[P] and write pval_wy_out[P]\n"
        "kernel void stat_boot_post_mean_fin(\n"
        "    device const float *mean_part [[buffer(0)]], device const uint *wy_cnt [[buffer(1)]],\n"
        "    device float *mean_vec [[buffer(2)]], device float *pwy_out [[buffer(3)]],\n"
        "    device StatStatDev *st [[buffer(4)]], constant StatBootP &p [[buffer(5)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint P = p.p, nb = p.pad0;\n"
        "    for (uint j = tid; j < P; j += 128u) {\n"
        "        if (p.has_cov != 0u) {\n"
        "            float s = 0.0f;\n"
        "            for (uint b = 0u; b < nb; b++) s += mean_part[size_t(b) * P + j];\n"
        "            mean_vec[j] = s / float(p.B);\n"
        "        }\n"
        "        if (p.has_pwy != 0u) {\n"
        "            pwy_out[j] = float(1u + wy_cnt[j]) / float(p.B + 1u);\n"
        "        }\n"
        "    }\n"
        "}\n"
        "\n"
        "// Stage 3: 2D (P x P) parallel bootstrap covariance (each (u, v) entry gets 64-thread TG!)\n"
        "kernel void stat_boot_post_cov(\n"
        "    device const float *beta_boot [[buffer(0)]], device const float *mean_vec [[buffer(1)]],\n"
        "    device float *cov_out [[buffer(2)]], device StatStatDev *st [[buffer(3)]],\n"
        "    constant StatBootP &p [[buffer(4)]],\n"
        "    uint2 bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    uint u = bid.x, v = bid.y;\n"
        "    const uint P = p.p, B = p.B;\n"
        "    if (u >= P || v > u) return;\n"
        "    float mu = mean_vec[u], mv = mean_vec[v], acc = 0.0f;\n"
        "    for (uint b = tid; b < B; b += 64u) {\n"
        "        acc = fma(beta_boot[size_t(b) * P + u] - mu, beta_boot[size_t(b) * P + v] - mv, acc);\n"
        "    }\n"
        "    float sg = simd_sum(acc);\n"
        "    threadgroup float s2[2];\n"
        "    if ((tid & 31u) == 0u) s2[tid >> 5] = sg;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    if (tid == 0u) {\n"
        "        float c = (s2[0] + s2[1]) / float(B - 1u);\n"
        "        if (!isfinite(c)) atomic_fetch_or_explicit(&st->status_flags, STAT_ST_NONFINITE, memory_order_relaxed);\n"
        "        cov_out[size_t(u) * P + v] = c;\n"
        "        cov_out[size_t(v) * P + u] = c;\n"
        "    }\n"
        "}\n"
        "\n"
        "// Exact Efron BC percentile CI per feature j (1 TG per feature, radix-sorts col[B] in scratch)\n"
        "kernel void stat_boot_post_ci(\n"
        "    device const float *beta_boot [[buffer(0)]], device const float *beta_hat [[buffer(1)]],\n"
        "    device float *ci_lo [[buffer(2)]], device float *ci_hi [[buffer(3)]],\n"
        "    device float *tmp_a [[buffer(4)]], device float *tmp_b [[buffer(5)]],\n"
        "    device StatStatDev *st [[buffer(6)]], constant StatBootP &p [[buffer(7)]],\n"
        "    uint bid [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {\n"
        "    if (atomic_load_explicit(&st->status_flags, memory_order_relaxed) != 0u) return;\n"
        "    const uint j = bid, B = p.B, P = p.p;\n"
        "    if (j >= P) return;\n"
        "    device float *src = tmp_a + size_t(j) * B;\n"
        "    device float *dst = tmp_b + size_t(j) * B;\n"
        "    threadgroup uint s_cnt[256];\n"
        "    threadgroup atomic_uint s_less;\n"
        "    if (tid == 0u) atomic_store_explicit(&s_less, 0u, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    float bh = beta_hat[j];\n"
        "    uint lless = 0u;\n"
        "    for (uint b = tid; b < B; b += 256u) {\n"
        "        float v = beta_boot[size_t(b) * P + j];\n"
        "        src[b] = v;\n"
        "        if (v < bh) lless++;\n"
        "    }\n"
        "    if (lless > 0u) atomic_fetch_add_explicit(&s_less, lless, memory_order_relaxed);\n"
        "    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);\n"
        "    // 4-pass 8-bit LSD radix sort on column j inside TG (tid 0 scatter guarantees stability)\n"
        "    for (uint shift = 0u; shift < 32u; shift += 8u) {\n"
        "        s_cnt[tid] = 0u;\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        if (tid == 0u) {\n"
        "            for (uint b = 0u; b < B; b++) s_cnt[(gpu_float_asc_key(src[b]) >> shift) & 0xFFu]++;\n"
        "            uint acc = 0u;\n"
        "            for (uint k = 0u; k < 256u; k++) { uint c = s_cnt[k]; s_cnt[k] = acc; acc += c; }\n"
        "            for (uint b = 0u; b < B; b++) {\n"
        "                uint bk = (gpu_float_asc_key(src[b]) >> shift) & 0xFFu;\n"
        "                dst[s_cnt[bk]++] = src[b];\n"
        "            }\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "        device float *sw = src; src = dst; dst = sw;\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        uint less_cnt = atomic_load_explicit(&s_less, memory_order_relaxed);\n"
        "        float a1 = 0.5f * p.ci_alpha, a2 = 1.0f - 0.5f * p.ci_alpha;\n"
        "        if (less_cnt > 0u && less_cnt < B) {\n"
        "            float z0 = stat_probit_dev(float(less_cnt) / float(B));\n"
        "            a1 = stat_norm_cdf_dev(fma(2.0f, z0, stat_probit_dev(0.5f * p.ci_alpha)));\n"
        "            a2 = stat_norm_cdf_dev(fma(2.0f, z0, stat_probit_dev(1.0f - 0.5f * p.ci_alpha)));\n"
        "        }\n"
        "        uint i1 = min(B - 1u, uint(a1 * float(B - 1u) + 0.5f));\n"
        "        uint i2 = min(B - 1u, uint(a2 * float(B - 1u) + 0.5f));\n"
        "        if (p.has_cilo != 0u) ci_lo[j] = src[i1];\n"
        "        if (p.has_cihi != 0u) ci_hi[j] = src[i2];\n"
        "    }\n"
        "}\n"
        "\n"
        "kernel void stat_boot_summary(\n"
        "    device const float *bb [[buffer(0)]], device StatStatDev *st [[buffer(1)]],\n"
        "    device uint *sum_u [[buffer(2)]], constant StatBootP &p [[buffer(3)]],\n"
        "    uint tid [[thread_index_in_threadgroup]]) {\n"
        "    threadgroup float stot[256], spk[256];\n"
        "    threadgroup StatSsq ssq_t[256];\n"
        "    uint fl = atomic_load_explicit(&st->status_flags, memory_order_relaxed);\n"
        "    float lt = 0.0f, lp = 0.0f; StatSsq lq = {0.0f, 0.0f};\n"
        "    if (fl == 0u) {\n"
        "        size_t tot = size_t(p.b1 - p.b0) * p.p;\n"
        "        device const float *base = bb + size_t(p.b0) * p.p;\n"
        "        for (size_t i = tid; i < tot; i += 256u) {\n"
        "            float v = base[i];\n"
        "            lt += v; lp = fmax(lp, fabs(v)); lq = ssq_add(lq, v);\n"
        "        }\n"
        "    }\n"
        "    stot[tid] = lt; spk[tid] = lp; ssq_t[tid] = lq;\n"
        "    threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    for (uint s = 128u; s > 0u; s >>= 1) {\n"
        "        if (tid < s) {\n"
        "            stot[tid] += stot[tid + s]; spk[tid] = fmax(spk[tid], spk[tid + s]);\n"
        "            ssq_t[tid] = ssq_merge(ssq_t[tid], ssq_t[tid + s]);\n"
        "        }\n"
        "        threadgroup_barrier(mem_flags::mem_threadgroup);\n"
        "    }\n"
        "    if (tid == 0u) {\n"
        "        atomic_store_explicit(&st->max_iters, 1u, memory_order_relaxed);\n"
        "        write_summary(st, sum_u, p.has_sum, stot[0], spk[0], spk[0], ssq_t[0],\n"
        "                      p.b1 - p.b0, p.n, p.p, 0u);\n"
        "    }\n"
        "}\n";
    return [NSString stringWithUTF8String:src];
}

// ---------------------------------------------------------------------------
// Pipeline Cache, Per-Slot MTLSharedEvent Scratch Pool & Adaptive HETERO
// ---------------------------------------------------------------------------

enum {
    K_ZERO_U32 = 0,
    K_GLM_ETA_SW,
    K_GLM_SYRK_32,
    K_GLM_REDUCE_STEP,
    K_GLM_SUMMARY,
    K_ENET_VALIDATE,
    K_ENET_SYRK_32,
    K_ENET_VEC,
    K_ENET_FIN_GRAM,
    K_ENET_FIN_GRAM2,
    K_ENET_CD_SOLVE,
    K_ENET_SUMMARY,
    K_COX_VALIDATE,
    K_COX_MEAN_FIN,
    K_COX_RADIX_HIST,
    K_COX_RADIX_SCAN,
    K_COX_RADIX_SCATTER,
    K_COX_GATHER,
    K_COX_FIND_BLOCKS,
    K_COX_ETA_EMAX,
    K_COX_PREFIX_P1,
    K_COX_PREFIX_P2,
    K_COX_BLOCK_EVAL,
    K_COX_SUFFIX_SCAN,
    K_COX_SUFFIX_WEFF,
    K_COX_WGRAM,
    K_COX_NR_STEP,
    K_COX_H0_FIN,
    K_COX_CINDEX_INIT,
    K_COX_CINDEX_MERGE,
    K_COX_SUMMARY,
    K_KRIG_VALIDATE,
    K_KRIG_BUILD_K,
    K_KRIG_VARIO_FIN,
    K_KRIG_POTRF_64,
    K_KRIG_TRSM_64,
    K_KRIG_SYRK_64,
    K_KRIG_GLS_PREP,
    K_KRIG_TRSM_SMALL,
    K_KRIG_GLS_FINISH,
    K_KRIG_QUERY_COV,
    K_KRIG_QTRSM_DIAG,
    K_KRIG_QTRSM_GEMM,
    K_KRIG_QUERY_FIN,
    K_KRIG_SUMMARY,
    K_LMM_VALIDATE,
    K_LMM_GRID_PREP,
    K_LMM_SRAM_16,
    K_LMM_GENERAL,
    K_LMM_SUMMARY,
    K_BOOT_PREP_GRAM,
    K_BOOT_PREP_SOLVE,
    K_BOOT_PREP_A,
    K_BOOT_PREP_SE,
    K_BOOT_RUN,
    K_BOOT_POST_MEAN_WY,
    K_BOOT_POST_MEAN_FIN,
    K_BOOT_POST_COV,
    K_BOOT_POST_CI,
    K_BOOT_SUMMARY,
    K_COUNT
};

static const char *const k_stat_names[K_COUNT] = {
    "stat_zero_u32",          "stat_glm_eta_sw",        "stat_glm_syrk_32",
    "stat_glm_reduce_step",   "stat_glm_summary",       "stat_enet_validate",
    "stat_enet_syrk_32",      "stat_enet_vec",          "stat_enet_finalize_gram",
    "stat_enet_finalize_gram2","stat_enet_cd_solve",    "stat_enet_summary",
    "stat_cox_validate",      "stat_cox_mean_fin",      "stat_cox_radix_hist",
    "stat_cox_radix_scan",    "stat_cox_radix_scatter", "stat_cox_gather_blocks",
    "stat_cox_find_blocks",   "stat_cox_eta_emax",      "stat_cox_prefix_p1",
    "stat_cox_prefix_p2",     "stat_cox_block_eval",    "stat_cox_suffix_scan",
    "stat_cox_suffix_weff",   "stat_cox_wgram",         "stat_cox_nr_step",
    "stat_cox_h0_finalize",   "stat_cox_cindex_init",   "stat_cox_cindex_merge",
    "stat_cox_summary",       "stat_krig_validate",     "stat_krig_build_k",
    "stat_krig_vario_fin",    "stat_krig_potrf_64",     "stat_krig_trsm_64",
    "stat_krig_syrk_64",      "stat_krig_gls_prep",     "stat_krig_trsm_small",
    "stat_krig_gls_finish",   "stat_krig_query_cov",    "stat_krig_qtrsm_diag",
    "stat_krig_qtrsm_gemm",   "stat_krig_query_fin",    "stat_krig_summary",
    "stat_lmm_validate",      "stat_lmm_grid_prep",     "stat_lmm_sram_16",
    "stat_lmm_general",       "stat_lmm_summary",       "stat_boot_prep_gram",
    "stat_boot_prep_solve",   "stat_boot_prep_A",       "stat_boot_prep_se",
    "stat_boot_run",          "stat_boot_post_mean_wy", "stat_boot_post_mean_fin",
    "stat_boot_post_cov",     "stat_boot_post_ci",      "stat_boot_summary",
};

typedef struct stat_gpu_cache {
    id<MTLDevice> dev;
    id<MTLLibrary> lib;
    id<MTLComputePipelineState> pso[K_COUNT];
    struct stat_gpu_cache *next;
} stat_gpu_cache;

static pthread_mutex_t g_stat_cache_lock = PTHREAD_MUTEX_INITIALIZER;
static stat_gpu_cache *g_stat_cache_head = NULL;

static void clear_stat_cache(stat_gpu_cache *n)
{
    if (n == NULL) return;
    for (int i = 0; i < K_COUNT; i++) n->pso[i] = nil;
    n->lib = nil;
    n->dev = nil;
}

static stat_gpu_cache *get_stat_gpu_cache(id<MTLDevice> dev, char *msg,
                                          size_t msz)
{
    pthread_mutex_lock(&g_stat_cache_lock);
    for (stat_gpu_cache *p = g_stat_cache_head; p != NULL; p = p->next) {
        if (p->dev == dev) {
            pthread_mutex_unlock(&g_stat_cache_lock);
            return p;
        }
    }
    NSString *src = [[stat_metal_source_part1()
        stringByAppendingString:stat_metal_source_part2()]
        stringByAppendingString:stat_metal_source_part3()];
    MTLCompileOptions *opts = [[MTLCompileOptions alloc] init];
    opts.languageVersion = MTLLanguageVersion3_0;
    opts.mathMode = MTLMathModeSafe;
    NSError *err = nil;
    id<MTLLibrary> lib = [dev newLibraryWithSource:src options:opts error:&err];
    if (lib == nil) {
        set_msg(msg, msz,
                err != nil ? err.localizedDescription.UTF8String
                           : "failed to compile stat Metal library");
        pthread_mutex_unlock(&g_stat_cache_lock);
        return NULL;
    }
    stat_gpu_cache *node = (stat_gpu_cache *)calloc(1u, sizeof(stat_gpu_cache));
    if (node == NULL) {
        set_msg(msg, msz, "out of memory allocating stat GPU cache");
        pthread_mutex_unlock(&g_stat_cache_lock);
        return NULL;
    }
    node->dev = dev;
    node->lib = lib;
    int ok = 1;
    for (int i = 0; i < K_COUNT; i++) {
        NSString *fn_name = [NSString stringWithUTF8String:k_stat_names[i]];
        id<MTLFunction> fn = [lib newFunctionWithName:fn_name];
        if (fn == nil) {
            set_msg(msg, msz, "missing stat Metal kernel function");
            ok = 0;
            break;
        }
        node->pso[i] = [dev newComputePipelineStateWithFunction:fn error:&err];
        if (node->pso[i] == nil) {
            set_msg(msg, msz,
                    err != nil ? err.localizedDescription.UTF8String
                               : "failed to build stat compute pipeline");
            ok = 0;
            break;
        }
    }
    if (!ok) {
        clear_stat_cache(node);
        free(node);
        pthread_mutex_unlock(&g_stat_cache_lock);
        return NULL;
    }
    node->next = g_stat_cache_head;
    g_stat_cache_head = node;
    pthread_mutex_unlock(&g_stat_cache_lock);
    return node;
}

static inline int pso_fits(const stat_gpu_cache *c, int k, uint32_t tg)
{
    return c->pso[k] != nil && c->pso[k].maxTotalThreadsPerThreadgroup >= tg;
}

static inline int pso_fits_sg32(const stat_gpu_cache *c, int k, uint32_t tg)
{
    return pso_fits(c, k, tg) && c->pso[k].threadExecutionWidth == 32u;
}

enum {
    SC_0 = 0, SC_1, SC_2, SC_3, SC_4, SC_5, SC_6, SC_7,
    SC_8, SC_9, SC_10, SC_11, SC_12, SC_13, SC_14, SC_15,
    SC_16, SC_17, SC_18, SC_DUMMY,
    SC_PRIV_COUNT
};
enum { SH_STAT = 0, SH_HOST0, SH_HOST1, SH_HOST2, SH_HOST3, SH_COUNT };

typedef struct stat_need {
    size_t priv[SC_PRIV_COUNT];
    size_t sh[SH_COUNT];
} stat_need;

@interface BmStatScratch : NSObject {
  @public
    id<MTLBuffer> _priv[SC_PRIV_COUNT];
    id<MTLBuffer> _sh[SH_COUNT];
}
@property(nonatomic, strong) id<MTLSharedEvent> doneEvent;
@property(nonatomic, assign) uint64_t doneSig;
@end

@implementation BmStatScratch
- (void)dealloc
{
    for (int i = 0; i < SC_PRIV_COUNT; i++) _priv[i] = nil;
    for (int i = 0; i < SH_COUNT; i++) _sh[i] = nil;
}
@end

@interface BmStatScratchPool : NSObject {
    pthread_mutex_t _lock;
    NSMutableArray<BmStatScratch *> *_free;
}
- (BmStatScratch *)borrowForDevice:(id<MTLDevice>)dev;
- (void)recycle:(BmStatScratch *)sc;
@end

@implementation BmStatScratchPool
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
- (BmStatScratch *)borrowForDevice:(id<MTLDevice>)dev
{
    pthread_mutex_lock(&_lock);
    BmStatScratch *picked = nil;
    for (NSUInteger i = 0u; i < _free.count; i++) {
        BmStatScratch *cand = _free[i];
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
    BmStatScratch *sc = [[BmStatScratch alloc] init];
    if (sc == nil) return nil;
    sc.doneEvent = ev;
    sc.doneSig = 0ull;
    return sc;
}
- (void)recycle:(BmStatScratch *)sc
{
    if (sc == nil) return;
    pthread_mutex_lock(&_lock);
    if (_free.count < STAT_POOL_KEEP) {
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

static int sc_prepare(BmStatScratch *sc, id<MTLDevice> dev,
                      const stat_need *need)
{
    size_t total = 0u;
    for (int i = 0; i < SC_PRIV_COUNT; i++) {
        size_t req = need->priv[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > STAT_SCRATCH_MAX_TOTAL - total) return 0;
        total += sz;
    }
    for (int i = 0; i < SH_COUNT; i++) {
        size_t req = need->sh[i];
        if (req == 0u) continue;
        if (req > (size_t)UINT32_MAX) return 0;
        size_t sz = req > 64u ? req : 64u;
        if (sz > STAT_SCRATCH_MAX_TOTAL - total) return 0;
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
    HOP_GLM = 0,
    HOP_ENET = 1,
    HOP_COX = 2,
    HOP_KRIG = 3,
    HOP_LMM = 4,
    HOP_BOOT = 5,
    HOP_COUNT = 6
};
#define STAT_HETERO_SLOTS 8u

typedef struct stat_hetero_track {
    uint64_t key;
    uint32_t calls;
    double gpu_rate;
    double cpu_rate;
    double gpu_alone_ns;
    double cpu_alone_ns;
    double split_wall_ns;
    double frac;
} stat_hetero_track;

struct bm_gpu_stat {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    stat_gpu_cache *cache;
    BmStatScratchPool *pool;
    bm_stat_mode mode;
    float split_override;
    pthread_mutex_t cal_lock;
    stat_hetero_track tracks[HOP_COUNT][STAT_HETERO_SLOTS];
    uint32_t next_evict[HOP_COUNT];
};

static pthread_mutex_t g_stat_build_lock = PTHREAD_MUTEX_INITIALIZER;

// The per-device pipeline cache is built by the first encode that needs it, so
// a context created for the CPU path never compiles shaders it will not use.
// The device-keyed lookup stays the single source of truth. Once the cache
// exists the read is one acquire load; the lock is only taken to build it.
static stat_gpu_cache *lazy_cache_build(bm_gpu_stat *c, char *msg, size_t msg_sz)
{
    if (c == NULL) return NULL;
    stat_gpu_cache *have = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    if (have != NULL) return have;
    pthread_mutex_lock(&g_stat_build_lock);
    if (c->cache == NULL) {
        stat_gpu_cache *built = get_stat_gpu_cache(c->dev, msg, msg_sz);
        if (built != NULL) __atomic_store_n(&c->cache, built, __ATOMIC_RELEASE);
    }
    stat_gpu_cache *out = __atomic_load_n(&c->cache, __ATOMIC_ACQUIRE);
    pthread_mutex_unlock(&g_stat_build_lock);
    return out;
}

static stat_gpu_cache *lazy_cache_get(const bm_gpu_stat *ctx_in)
{
    return lazy_cache_build((bm_gpu_stat *)ctx_in, NULL, 0u);
}

static inline uint64_t stat_shape_key(uint32_t op, uint64_t a, uint64_t b,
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

static stat_hetero_track *hetero_find_locked(bm_gpu_stat *ctx, uint32_t op,
                                             uint64_t key, double init_frac)
{
    for (uint32_t i = 0u; i < STAT_HETERO_SLOTS; i++) {
        if (ctx->tracks[op][i].key == key) return &ctx->tracks[op][i];
    }
    uint32_t slot = ctx->next_evict[op] % STAT_HETERO_SLOTS;
    ctx->next_evict[op] = slot + 1u;
    stat_hetero_track *tr = &ctx->tracks[op][slot];
    memset(tr, 0, sizeof *tr);
    tr->key = key;
    tr->frac = init_frac;
    return tr;
}

static double hetero_choose_frac(bm_gpu_stat *ctx, uint32_t op, uint64_t key,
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
    stat_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
    uint32_t c = tr->calls++;
    double f = tr->frac;
    if (c == 0u) {
        *is_probe_out = 0;
        f = init_frac;
    } else if (c == 1u) {
        *is_probe_out = 1;
        f = init_frac;
    } else if (c == 2u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if (c == 3u) {
        if (tr->frac >= 0.40) {
            *is_probe_out = 2;
            f = 1.0;
        } else if (tr->frac > 0.0 && tr->frac <= 0.30) {
            *is_probe_out = 2;
            f = 0.0;
        } else {
            *is_probe_out = 1;
            f = tr->frac;
        }
    } else if (c == STAT_HETERO_CAL_CALLS - 1u) {
        *is_probe_out = 1;
        f = tr->frac;
    } else if ((c & (STAT_HETERO_WINDOW - 1u)) == 0u) {
        *is_probe_out = 1;
        if (f <= 0.0) f = STAT_HETERO_MIN_FRAC;
        else if (f >= 1.0) f = 0.85;
    } else if ((c & (STAT_HETERO_WINDOW - 1u)) == STAT_HETERO_ALONE_TICK) {
        if (f >= 0.40) {
            *is_probe_out = 2;
            f = 1.0;
        } else if (f > 0.0 && f <= 0.25) {
            *is_probe_out = 2;
            f = 0.0;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
    return f;
}

static void hetero_record(bm_gpu_stat *ctx, uint32_t op, uint64_t key,
                          uint32_t g_items, uint32_t c_items, double g_ns,
                          double c_ns, double wall_ns, double init_frac)
{
    pthread_mutex_lock(&ctx->cal_lock);
    if (ctx->split_override > 0.0f) {
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }
    stat_hetero_track *tr = hetero_find_locked(ctx, op, key, init_frac);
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
                               : (1.0 - STAT_HETERO_RATE_ALPHA) * tr->gpu_rate +
                                     STAT_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->gpu_alone_ns <
                tr->split_wall_ns * (1.0 - STAT_HETERO_HYSTERESIS)) {
            tr->frac = 1.0;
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
                               : (1.0 - STAT_HETERO_RATE_ALPHA) * tr->cpu_rate +
                                     STAT_HETERO_RATE_ALPHA * r;
        }
        if (tr->split_wall_ns > 0.0 &&
            tr->cpu_alone_ns <
                tr->split_wall_ns * (1.0 - STAT_HETERO_HYSTERESIS)) {
            tr->frac = 0.0;
        }
        pthread_mutex_unlock(&ctx->cal_lock);
        return;
    }

    if (tr->split_wall_ns <= 0.0 || wall_ns < tr->split_wall_ns * 0.9) {
        tr->split_wall_ns = wall_ns;
    } else {
        tr->split_wall_ns = 0.5 * tr->split_wall_ns + 0.5 * wall_ns;
    }

    double oh = (double)STAT_HETERO_OH_CAP_NS;
    if (g_ns > 0.0 && g_items > 0u) {
        double eff_g = g_ns > oh ? (g_ns - 0.5 * oh) : g_ns;
        double gr = (double)g_items / eff_g;
        if (tr->gpu_rate <= 0.0 || gr > tr->gpu_rate * STAT_HETERO_SNAP_RATIO ||
            tr->gpu_rate > gr * STAT_HETERO_SNAP_RATIO) {
            tr->gpu_rate = gr;
        } else {
            tr->gpu_rate = (1.0 - STAT_HETERO_RATE_ALPHA) * tr->gpu_rate +
                           STAT_HETERO_RATE_ALPHA * gr;
        }
    }
    if (c_ns > 0.0 && c_items > 0u) {
        double cr = (double)c_items / c_ns;
        if (tr->cpu_rate <= 0.0 || cr > tr->cpu_rate * STAT_HETERO_SNAP_RATIO ||
            tr->cpu_rate > cr * STAT_HETERO_SNAP_RATIO) {
            tr->cpu_rate = cr;
        } else {
            tr->cpu_rate = (1.0 - STAT_HETERO_RATE_ALPHA) * tr->cpu_rate +
                           STAT_HETERO_RATE_ALPHA * cr;
        }
    }
    if (tr->gpu_rate > 0.0 && tr->cpu_rate > 0.0) {
        double nf = tr->gpu_rate / (tr->gpu_rate + tr->cpu_rate);
        if (nf < STAT_HETERO_MIN_FRAC) nf = STAT_HETERO_MIN_FRAC;
        if (nf > STAT_HETERO_MAX_FRAC) nf = STAT_HETERO_MAX_FRAC;
        if (tr->gpu_alone_ns > 0.0 &&
            tr->gpu_alone_ns < wall_ns * (1.0 - STAT_HETERO_HYSTERESIS)) {
            tr->frac = 1.0;
        } else if (tr->cpu_alone_ns > 0.0 &&
                   tr->cpu_alone_ns < wall_ns * (1.0 - STAT_HETERO_HYSTERESIS)) {
            tr->frac = 0.0;
        } else if (fabs(nf - tr->frac) >= STAT_HETERO_HYSTERESIS) {
            tr->frac = nf;
        }
    }
    pthread_mutex_unlock(&ctx->cal_lock);
}

static inline double read_gpu_hw_ns(id<MTLCommandBuffer> cb, int is_probe,
                                    double fallback_ns)
{
    double s = cb.GPUStartTime, e = cb.GPUEndTime;
    if (e > s) return (e - s) * 1e9;
    if (is_probe != 0) {
        [cb waitUntilCompleted];
        s = cb.GPUStartTime;
        e = cb.GPUEndTime;
        if (e > s) return (e - s) * 1e9;
    }
    return fallback_ns;
}

static bm_status wait_cb_shared(id<MTLCommandBuffer> cb, BmStatScratch *sc,
                                double *gpu_ns_out)
{
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];
    const uint64_t t0 = bm_cpu_now_ns();
    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - t0 > STAT_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    if (gpu_ns_out != NULL) {
        double s = cb.GPUStartTime, e = cb.GPUEndTime;
        *gpu_ns_out = (e > s) ? (e - s) * 1e9 : 0.0;
    }
    return cb.status == MTLCommandBufferStatusError ? BM_ERR_GPU : BM_OK;
}

static inline void bind_buf_or_dummy(id<MTLComputeCommandEncoder> enc,
                                     bm_stat_buf b, id<MTLBuffer> dummy,
                                     NSUInteger idx)
{
    if (b.buf != NULL) {
        [enc setBuffer:(__bridge id<MTLBuffer>)b.buf offset:b.off atIndex:idx];
    } else {
        [enc setBuffer:dummy offset:0u atIndex:idx];
    }
}

bm_status bm_gpu_stat_create(void *device, void *queue, bm_stat_mode mode,
                             bm_gpu_stat **out, char *message,
                             size_t message_size)
{
    if (out == NULL || !valid_mode(mode)) {
        set_msg(message, message_size, "invalid argument to bm_gpu_stat_create");
        return BM_ERR_ARG;
    }
    *out = NULL;
    id<MTLDevice> dev =
        device != NULL ? (__bridge id<MTLDevice>)device
                       : MTLCreateSystemDefaultDevice();
    if (dev == nil) {
        set_msg(message, message_size, "no Metal device available");
        return BM_ERR_METAL;
    }
    id<MTLCommandQueue> q = queue != NULL ? (__bridge id<MTLCommandQueue>)queue
                                          : [dev newCommandQueue];
    if (q == nil) {
        set_msg(message, message_size, "failed to create Metal command queue");
        return BM_ERR_METAL;
    }
    if (q.device != dev) {
        set_msg(message, message_size, "queue device mismatch");
        return BM_ERR_ARG;
    }
    BmStatScratchPool *pool = [[BmStatScratchPool alloc] init];
    if (pool == nil) {
        set_msg(message, message_size, "failed to create stat scratch pool");
        return BM_ERR_MEMORY;
    }
    bm_gpu_stat *ctx = (bm_gpu_stat *)calloc(1u, sizeof(bm_gpu_stat));
    if (ctx == NULL) {
        set_msg(message, message_size, "out of memory allocating bm_gpu_stat");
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
    if (mode != BM_STAT_CPU && mode != BM_STAT_AUTO &&
        lazy_cache_build(ctx, message, message_size) == NULL) {
        bm_gpu_stat_free(ctx);
        return BM_ERR_METAL;
    }
    *out = ctx;
    return BM_OK;
}

void bm_gpu_stat_free(bm_gpu_stat *ctx)
{
    if (ctx == NULL) return;
    pthread_mutex_destroy(&ctx->cal_lock);
    ctx->pool = nil;
    ctx->queue = nil;
    ctx->dev = nil;
    free(ctx);
}

bm_status bm_gpu_stat_set_split(bm_gpu_stat *ctx, float gpu_frac)
{
    if (ctx == NULL) return BM_ERR_ARG;
    if (!isfinite(gpu_frac)) return BM_ERR_NONFINITE;
    if (gpu_frac < 0.0f || gpu_frac >= 1.0f) return BM_ERR_RANGE;
    pthread_mutex_lock(&ctx->cal_lock);
    ctx->split_override = gpu_frac;
    pthread_mutex_unlock(&ctx->cal_lock);
    return BM_OK;
}

// Helper for small SPD Cholesky on host during HETERO GLM / Cox combine steps
static int host_chol_factor_d(double *A, uint32_t p)
{
    for (uint32_t i = 0u; i < p; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = A[(size_t)i * p + j];
            if (!isfinite(s)) return 0;
            for (uint32_t k = 0u; k < j; k++) {
                s -= A[(size_t)i * p + k] * A[(size_t)j * p + k];
            }
            if (i == j) {
                if (!(s > 0.0) || !isfinite(s)) return 0;
                A[(size_t)i * p + i] = sqrt(s);
            } else {
                A[(size_t)i * p + j] = s / A[(size_t)j * p + j];
            }
        }
    }
    return 1;
}

static void host_chol_solve_d(const double *L, const double *b, double *x,
                              uint32_t p)
{
    for (uint32_t i = 0u; i < p; i++) {
        double s = b[i];
        for (uint32_t k = 0u; k < i; k++) s -= L[(size_t)i * p + k] * x[k];
        x[i] = s / L[(size_t)i * p + i];
    }
    for (uint32_t ii = p; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        double s = x[i];
        for (uint32_t k = i + 1u; k < p; k++) s -= L[(size_t)k * p + i] * x[k];
        x[i] = s / L[(size_t)i * p + i];
    }
}

static void host_chol_inv_diag_d(const double *L, double *inv_d, uint32_t p)
{
    double col[BM_STAT_MAX_GLM_P];
    for (uint32_t j = 0u; j < p; j++) {
        for (uint32_t i = 0u; i < j; i++) col[i] = 0.0;
        col[j] = 1.0 / L[(size_t)j * p + j];
        double acc = col[j] * col[j];
        for (uint32_t i = j + 1u; i < p; i++) {
            double s = 0.0;
            for (uint32_t k = j; k < i; k++) s -= L[(size_t)i * p + k] * col[k];
            double v = s / L[(size_t)i * p + i];
            col[i] = v;
            acc += v * v;
        }
        inv_d[j] = acc;
    }
}

// ---------------------------------------------------------------------------
// Op 1: IRLS GLM (_encode + synchronous AUTO / GPU / CPU / HETERO)
// ---------------------------------------------------------------------------

static bm_status glm_validate_bufs(
    bm_gpu_stat *ctx, bm_stat_buf X, bm_stat_buf y, bm_stat_buf weights,
    bm_stat_buf offset, bm_stat_buf beta_out, bm_stat_buf se_out,
    bm_stat_buf z_out, bm_stat_buf mu_out, bm_stat_buf metrics_out,
    bm_stat_buf summary, const bm_stat_glm_params *params, int *any_priv_out)
{
    bm_status st = bm_stat_glm_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || X.buf == NULL || y.buf == NULL || beta_out.buf == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = params->n, p = params->p;
    const size_t x_b = (size_t)n * p * sizeof(float);
    const size_t n_b = (size_t)n * sizeof(float);
    const size_t p_b = (size_t)p * sizeof(float);
    id<MTLDevice> dev = ctx->dev;

    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)X.buf;
    id<MTLBuffer> by = (__bridge id<MTLBuffer>)y.buf;
    id<MTLBuffer> bw = (__bridge id<MTLBuffer>)weights.buf;
    id<MTLBuffer> bo = (__bridge id<MTLBuffer>)offset.buf;
    id<MTLBuffer> bbt = (__bridge id<MTLBuffer>)beta_out.buf;
    id<MTLBuffer> bse = (__bridge id<MTLBuffer>)se_out.buf;
    id<MTLBuffer> bz = (__bridge id<MTLBuffer>)z_out.buf;
    id<MTLBuffer> bmu = (__bridge id<MTLBuffer>)mu_out.buf;
    id<MTLBuffer> bmt = (__bridge id<MTLBuffer>)metrics_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, bX, X.off, x_b) || !check_range(dev, by, y.off, n_b) ||
        !check_range(dev, bbt, beta_out.off, p_b)) {
        return BM_ERR_ARG;
    }
    if (bw != nil && !check_range(dev, bw, weights.off, n_b)) return BM_ERR_ARG;
    if (bo != nil && !check_range(dev, bo, offset.off, n_b)) return BM_ERR_ARG;
    if (bse != nil && !check_range(dev, bse, se_out.off, p_b)) return BM_ERR_ARG;
    if (bz != nil && !check_range(dev, bz, z_out.off, p_b)) return BM_ERR_ARG;
    if (bmu != nil && !check_range(dev, bmu, mu_out.off, n_b)) return BM_ERR_ARG;
    if (bmt != nil && !check_range(dev, bmt, metrics_out.off, 16u)) return BM_ERR_ARG;
    if (bsm != nil && !check_range(dev, bsm, summary.off, STAT_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const stat_mtl_range outs[] = {
        {bbt, beta_out.off, p_b},
        {bse, se_out.off, bse != nil ? p_b : 0u},
        {bz, z_out.off, bz != nil ? p_b : 0u},
        {bmu, mu_out.off, bmu != nil ? n_b : 0u},
        {bmt, metrics_out.off, bmt != nil ? 16u : 0u},
        {bsm, summary.off, bsm != nil ? STAT_SUM_BYTES : 0u},
    };
    const stat_mtl_range ins[] = {
        {bX, X.off, x_b},
        {by, y.off, n_b},
        {bw, weights.off, bw != nil ? n_b : 0u},
        {bo, offset.off, bo != nil ? n_b : 0u},
    };
    if (check_mtl_overlaps(outs, 6u, ins, 4u)) return BM_ERR_ARG;

    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bX) || is_private_buf(by) ||
                        is_private_buf(bw) || is_private_buf(bo) ||
                        is_private_buf(bbt) || is_private_buf(bse) ||
                        is_private_buf(bz) || is_private_buf(bmu) ||
                        is_private_buf(bmt) || is_private_buf(bsm);
    }
    return BM_OK;
}

static uint32_t glm_choose_ksplits(uint32_t span, uint32_t p)
{
    uint32_t tiles = div_up(p, 32u);
    uint32_t tri = (tiles * (tiles + 1u)) / 2u;
    uint32_t cap = p >= 96u ? 16u : 40u;
    uint32_t ks = 1u;
    if (span >= 1024u && tri < 120u) {
        ks = div_up(120u, tri);
        if (ks > cap) ks = cap;
        uint32_t max_k = span / 256u;
        if (max_k < 1u) max_k = 1u;
        if (ks > max_k) ks = max_k;
    }
    return ks < 1u ? 1u : ks;
}

static bm_status glm_encode_core(
    bm_gpu_stat *ctx, id<MTLCommandBuffer> cb, BmStatScratch *sc, bm_stat_buf X,
    bm_stat_buf y, bm_stat_buf weights, bm_stat_buf offset,
    bm_stat_buf beta_out, bm_stat_buf se_out, bm_stat_buf z_out,
    bm_stat_buf mu_out, bm_stat_buf metrics_out, bm_stat_buf summary,
    const bm_stat_glm_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t n = params->n, p = params->p;
    const uint32_t max_it = params->max_iters == 0u ? 25u : params->max_iters;
    const uint32_t nb = div_up(n, 512u) < 128u ? div_up(n, 512u) : 128u;
    const uint32_t nb_eff = nb < 1u ? 1u : nb;
    const uint32_t ks = glm_choose_ksplits(n, p);
    const uint32_t tiles = div_up(p, 32u);
    const uint32_t tri = (tiles * (tiles + 1u)) / 2u;

    // Pre-encoder PSO and scratch checks
    if (!pso_fits(lazy_cache_get(ctx), K_ZERO_U32, 64u) ||
        !pso_fits_sg32(lazy_cache_get(ctx), K_GLM_ETA_SW, 128u) ||
        !pso_fits_sg32(lazy_cache_get(ctx), K_GLM_SYRK_32, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_GLM_REDUCE_STEP, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_GLM_SUMMARY, 64u)) {
        return BM_ERR_UNSUPPORTED;
    }
    stat_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)ks * p * p * sizeof(float);     // H_part
    need.priv[SC_1] = (size_t)nb_eff * p * sizeof(float);     // g_part
    need.priv[SC_2] = (size_t)nb_eff * 2u * sizeof(float);    // ld_part
    need.priv[SC_3] = (size_t)p * p * sizeof(float);          // H_full
    need.priv[SC_4] = (size_t)p * sizeof(float);              // beta_tr
    need.priv[SC_5] = (size_t)p * sizeof(float);              // step_buf
    need.priv[SC_6] = (size_t)n * sizeof(float);              // sw_buf
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(StatStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;

    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    // 1. Zero StatStatHost and beta_out
    uint32_t st_words = (uint32_t)(sizeof(StatStatHost) / 4u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&st_words length:sizeof st_words atIndex:1];
    [enc dispatchThreads:MTLSizeMake(st_words, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(st_words, 1, 1)];
    [enc setBuffer:(__bridge id<MTLBuffer>)beta_out.buf offset:beta_out.off atIndex:0];
    [enc setBytes:&p length:sizeof p atIndex:1];
    [enc dispatchThreads:MTLSizeMake(p, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(p < 64u ? p : 64u, 1, 1)];

    StatGlmP gp;
    memset(&gp, 0, sizeof gp);
    gp.n = n;
    gp.i0 = 0u;
    gp.i1 = n;
    gp.p = p;
    gp.family = (uint32_t)params->family;
    gp.max_iters = max_it;
    gp.n_blocks = nb_eff;
    gp.ksplits = ks;
    gp.has_w = weights.buf != NULL ? 1u : 0u;
    gp.has_off = offset.buf != NULL ? 1u : 0u;
    gp.has_se = se_out.buf != NULL ? 1u : 0u;
    gp.has_z = z_out.buf != NULL ? 1u : 0u;
    gp.has_mu = mu_out.buf != NULL ? 1u : 0u;
    gp.has_met = metrics_out.buf != NULL ? 1u : 0u;
    gp.has_sum = summary.buf != NULL ? 1u : 0u;
    gp.l2_penalty = params->l2_penalty;
    gp.tol = params->tol == 0.0f ? 1e-6f : params->tol;
    gp.x_align16 = ((X.off & 15u) == 0u) ? 1u : 0u;

    // 2. Iter 0: fused input validation (NONFINITE > RANGE) + eta/sw/score at beta = 0
    gp.cur_iter = 0u;
    gp.ls_step = 0u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_GLM_ETA_SW]];
    bind_buf_or_dummy(enc, X, dummy, 0);
    bind_buf_or_dummy(enc, y, dummy, 1);
    bind_buf_or_dummy(enc, weights, dummy, 2);
    bind_buf_or_dummy(enc, offset, dummy, 3);
    bind_buf_or_dummy(enc, beta_out, dummy, 4);
    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:6];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:7];
    bind_buf_or_dummy(enc, mu_out, dummy, 8);
    [enc setBuffer:st_buf offset:0u atIndex:9];
    [enc setBytes:&gp length:sizeof gp atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // 3. IRLS iterations inside single CB (reuses sw_buf & g_part from accepted trial!)
    const uint32_t enc_iters = (params->family == BM_STAT_GLM_GAUSSIAN)
                                   ? 1u
                                   : max_it;
    for (uint32_t it = 0u; it < enc_iters; it++) {
        gp.cur_iter = it;
        gp.ls_step = 0u;
        gp.alpha_ls = 1.0f;

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_GLM_SYRK_32]];
        bind_buf_or_dummy(enc, X, dummy, 0);
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
        [enc setBuffer:st_buf offset:0u atIndex:3];
        [enc setBytes:&gp length:sizeof gp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(tri, ks, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_GLM_REDUCE_STEP]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
        bind_buf_or_dummy(enc, beta_out, dummy, 4);
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:6];
        bind_buf_or_dummy(enc, se_out, dummy, 7);
        bind_buf_or_dummy(enc, z_out, dummy, 8);
        bind_buf_or_dummy(enc, metrics_out, dummy, 9);
        [enc setBuffer:st_buf offset:0u atIndex:10];
        [enc setBytes:&gp length:sizeof gp atIndex:11];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        // Step-halving checks (4 steps: 1.0, 0.5, 0.25, 0.125; 1 step for Gaussian)
        const uint32_t ls_max = (params->family == BM_STAT_GLM_GAUSSIAN) ? 1u : 4u;
        float a_ls = 1.0f;
        for (uint32_t ls = 0u; ls < ls_max; ls++) {
            gp.ls_step = 1u;
            gp.alpha_ls = a_ls;
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_GLM_ETA_SW]];
            bind_buf_or_dummy(enc, X, dummy, 0);
            bind_buf_or_dummy(enc, y, dummy, 1);
            bind_buf_or_dummy(enc, weights, dummy, 2);
            bind_buf_or_dummy(enc, offset, dummy, 3);
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:4]; // beta_tr
            [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:5];
            [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:6];
            [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:7];
            bind_buf_or_dummy(enc, mu_out, dummy, 8);
            [enc setBuffer:st_buf offset:0u atIndex:9];
            [enc setBytes:&gp length:sizeof gp atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_GLM_REDUCE_STEP]];
            [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
            bind_buf_or_dummy(enc, beta_out, dummy, 4);
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:5];
            [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:6];
            bind_buf_or_dummy(enc, se_out, dummy, 7);
            bind_buf_or_dummy(enc, z_out, dummy, 8);
            bind_buf_or_dummy(enc, metrics_out, dummy, 9);
            [enc setBuffer:st_buf offset:0u atIndex:10];
            [enc setBytes:&gp length:sizeof gp atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            a_ls *= 0.5f;
        }
    }

    // 4. Final Fisher information SE / Wald z / mu_out / metrics at converged beta
    if (se_out.buf != NULL || z_out.buf != NULL || metrics_out.buf != NULL ||
        mu_out.buf != NULL) {
        gp.ls_step = 2u;
        // Refresh sw_buf / mu_out ONLY if last line-search did not accept (0.001 ms no-op otherwise!)
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_GLM_ETA_SW]];
        bind_buf_or_dummy(enc, X, dummy, 0);
        bind_buf_or_dummy(enc, y, dummy, 1);
        bind_buf_or_dummy(enc, weights, dummy, 2);
        bind_buf_or_dummy(enc, offset, dummy, 3);
        bind_buf_or_dummy(enc, beta_out, dummy, 4);
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:7];
        bind_buf_or_dummy(enc, mu_out, dummy, 8);
        [enc setBuffer:st_buf offset:0u atIndex:9];
        [enc setBytes:&gp length:sizeof gp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (se_out.buf != NULL || z_out.buf != NULL || metrics_out.buf != NULL) {
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_GLM_SYRK_32]];
            bind_buf_or_dummy(enc, X, dummy, 0);
            [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
            [enc setBuffer:st_buf offset:0u atIndex:3];
            [enc setBytes:&gp length:sizeof gp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tri, ks, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_GLM_REDUCE_STEP]];
            [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
            bind_buf_or_dummy(enc, beta_out, dummy, 4);
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:5];
            [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:6];
            bind_buf_or_dummy(enc, se_out, dummy, 7);
            bind_buf_or_dummy(enc, z_out, dummy, 8);
            bind_buf_or_dummy(enc, metrics_out, dummy, 9);
            [enc setBuffer:st_buf offset:0u atIndex:10];
            [enc setBytes:&gp length:sizeof gp atIndex:11];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    // 5. Summary
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_GLM_SUMMARY]];
    bind_buf_or_dummy(enc, beta_out, dummy, 0);
    [enc setBuffer:st_buf offset:0u atIndex:1];
    bind_buf_or_dummy(enc, summary, dummy, 2);
    [enc setBytes:&gp length:sizeof gp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_stat_glm_fit_f32_encode(
    bm_gpu_stat *ctx, void *cb_raw, bm_stat_buf X, bm_stat_buf y,
    bm_stat_buf weights, bm_stat_buf offset, bm_stat_buf beta_out,
    bm_stat_buf se_out, bm_stat_buf z_out, bm_stat_buf mu_out,
    bm_stat_buf metrics_out, bm_stat_buf summary,
    const bm_stat_glm_params *params)
{
    if (ctx == NULL || cb_raw == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = glm_validate_bufs(ctx, X, y, weights, offset, beta_out,
                                     se_out, z_out, mu_out, metrics_out,
                                     summary, params, NULL);
    if (st != BM_OK) return st;
    BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = glm_encode_core(ctx, cb, sc, X, y, weights, offset, beta_out, se_out,
                         z_out, mu_out, metrics_out, summary, params);
    if (st == BM_OK) {
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_stat_glm_fit_f32(bm_gpu_stat *ctx, bm_stat_buf X,
                                  bm_stat_buf y, bm_stat_buf weights,
                                  bm_stat_buf offset, bm_stat_buf beta_out,
                                  bm_stat_buf se_out, bm_stat_buf z_out,
                                  bm_stat_buf mu_out, bm_stat_buf metrics_out,
                                  const bm_stat_glm_params *params,
                                  bm_stat_info *info)
{
    int any_priv = 0;
    bm_status st = glm_validate_bufs(ctx, X, y, weights, offset, beta_out,
                                     se_out, z_out, mu_out, metrics_out,
                                     (bm_stat_buf){NULL, 0u}, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_STAT_CPU || ctx->mode == BM_STAT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t n = params->n, p = params->p;
    bm_stat_mode eff = ctx->mode;
    if (eff == BM_STAT_AUTO) {
        if (any_priv) eff = BM_STAT_GPU;
        else eff = ((uint64_t)n * p >= 262144ull) ? BM_STAT_HETERO : BM_STAT_CPU;
    }

    if (eff == BM_STAT_CPU) {
        return bm_cpu_stat_glm_fit_f32(
            shared_f32_ro(X), shared_f32_ro(y), shared_f32_ro(weights),
            shared_f32_ro(offset), shared_f32_rw(beta_out),
            shared_f32_rw(se_out), shared_f32_rw(z_out), shared_f32_rw(mu_out),
            shared_f32_rw(metrics_out), params, info);
    }

    uint64_t skey = stat_shape_key(HOP_GLM, n, p, (uint64_t)params->family, 0u);
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t g_items = n;
    if (eff == BM_STAT_HETERO) {
        frac = hetero_choose_frac(ctx, HOP_GLM, skey, 0.78, &is_probe, &has_ov);
        if (frac <= 0.0) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_stat_glm_fit_f32(
                shared_f32_ro(X), shared_f32_ro(y), shared_f32_ro(weights),
                shared_f32_ro(offset), shared_f32_rw(beta_out),
                shared_f32_rw(se_out), shared_f32_rw(z_out),
                shared_f32_rw(mu_out), shared_f32_rw(metrics_out), params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_GLM, skey, 0u, n, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), 0.78);
            }
            return st;
        }
        if (frac < 1.0) {
            const stat_out_stride outs[] = {
                {mu_out, mu_out.buf != NULL ? sizeof(float) : 0u},
            };
            g_items = choose_aligned_split_multi(n, frac, outs, 1u);
            if (g_items == 0u || g_items >= n) g_items = n;
        }
    }

    // Pure GPU single-CB execution (BM_STAT_GPU)
    if (eff == BM_STAT_GPU) {
        BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) {
            [ctx->pool recycle:sc];
            return BM_ERR_METAL;
        }
        uint64_t t0 = (eff == BM_STAT_HETERO && is_probe != 0) ? bm_cpu_now_ns() : 0ull;
        st = glm_encode_core(ctx, cb, sc, X, y, weights, offset, beta_out,
                             se_out, z_out, mu_out, metrics_out,
                             (bm_stat_buf){NULL, 0u}, params);
        if (st != BM_OK) {
            [ctx->pool recycle:sc];
            return st;
        }
        double gpu_ns = 0.0;
        st = wait_cb_shared(cb, sc, info != NULL ? &gpu_ns : NULL);
        StatStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];
        if (st != BM_OK) return st;
        bm_status dst = flags_to_status(hs.status_flags);
        if (dst != BM_OK) return dst;
        if (eff == BM_STAT_HETERO && is_probe != 0) {
            uint64_t t1 = bm_cpu_now_ns();
            hetero_record(ctx, HOP_GLM, skey, n, 0u, (double)(t1 - t0), 0.0,
                          (double)(t1 - t0), 0.72);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->iterations = hs.max_iters;
            info->counts[0] = hs.counts[0];
            info->counts[1] = hs.counts[1];
            info->total_value = (double)hs.total;
            info->aux_value = (double)hs.aux;
            info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, p);
            info->output_peak = (double)hs.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }

    // Concurrent Whole-Machine BM_STAT_HETERO: GPU [0, g_items) + CPU [g_items, n)
    // Speculative Newton (alpha=1.0) + Concurrent Iter-0 Validation (ZERO serial pre-scan & ZERO extra line-search pass!)
    const uint32_t c_items = n - g_items;
    const float *Xp = shared_f32_ro(X), *yp = shared_f32_ro(y);
    const float *wp = shared_f32_ro(weights), *op = shared_f32_ro(offset);

    const uint32_t nb = div_up(g_items, 512u) < 96u ? div_up(g_items, 512u) : 96u;
    const uint32_t nb_eff = nb < 1u ? 1u : nb;
    const uint32_t ks = glm_choose_ksplits(g_items, p);
    const uint32_t tiles = div_up(p, 32u);
    const uint32_t tri = (tiles * (tiles + 1u)) / 2u;
    if (!pso_fits_sg32(lazy_cache_get(ctx), K_GLM_ETA_SW, 128u) ||
        !pso_fits_sg32(lazy_cache_get(ctx), K_GLM_SYRK_32, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }

    BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    stat_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_6] = (size_t)n * sizeof(float);              // sw_buf
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(StatStatHost);
    need.sh[SH_HOST0] = (size_t)ks * p * p * sizeof(float);   // H_part (shared readback)
    need.sh[SH_HOST1] = (size_t)nb_eff * p * sizeof(float);   // g_part
    need.sh[SH_HOST2] = (size_t)nb_eff * 2u * sizeof(float);  // ld_part
    need.sh[SH_HOST3] = (size_t)p * sizeof(float);            // beta_dev
    if (!sc_prepare(sc, ctx->dev, &need)) {
        [ctx->pool recycle:sc];
        return BM_ERR_MEMORY;
    }

    const uint32_t max_it = params->max_iters == 0u ? 25u : params->max_iters;
    const double tol = params->tol == 0.0f ? 1e-6 : (double)params->tol;
    const double lam = (double)params->l2_penalty;
    double beta[BM_STAT_MAX_GLM_P], trial[BM_STAT_MAX_GLM_P], step[BM_STAT_MAX_GLM_P];
    double g_tot[BM_STAT_MAX_GLM_P], g_cpu[BM_STAT_MAX_GLM_P], inv_d[BM_STAT_MAX_GLM_P];
    memset(beta, 0, (size_t)p * sizeof(double));
    memset(trial, 0, (size_t)p * sizeof(double));
    float *beta_dev = (float *)sc->_sh[SH_HOST3].contents;
    memset(beta_dev, 0, (size_t)p * sizeof(float));

    double *H_tot = (double *)malloc((size_t)p * p * 2u * sizeof(double));
    if (H_tot == NULL) {
        [ctx->pool recycle:sc];
        return BM_ERR_MEMORY;
    }
    double *H_cpu = H_tot + (size_t)p * p;

    uint64_t wall_t0 = bm_cpu_now_ns();
    double gpu_acc_ns = 0.0, cpu_acc_ns = 0.0, gpu_hw_ns = 0.0;
    double ll = 0.0, dev_v = 0.0, obj = 0.0;
    uint32_t it_used = 0u;
    int was_converged = 0;
    bm_status ret = BM_OK;

    for (uint32_t it = 0u; it <= max_it; it++) {
        // On it==0: evaluate at beta=0 with concurrent GPU+CPU input validation (NONFINITE > RANGE).
        // On it>0: speculatively evaluate full Newton trial = beta + step (alpha = 1.0) in 1 pass!
        int speculative = (it > 0u);
        int do_eval_loop = 1;
        while (do_eval_loop) {
            do_eval_loop = 0;
            memset(sc->_sh[SH_STAT].contents, 0, sizeof(StatStatHost));
            StatGlmP gp;
            memset(&gp, 0, sizeof gp);
            gp.n = n; gp.i0 = 0u; gp.i1 = g_items; gp.p = p;
            gp.family = (uint32_t)params->family;
            gp.n_blocks = nb_eff;
            gp.ksplits = ks;
            gp.has_w = weights.buf != NULL ? 1u : 0u;
            gp.has_off = offset.buf != NULL ? 1u : 0u;
            gp.has_mu = mu_out.buf != NULL ? 1u : 0u;
            gp.ls_step = (it == 0u) ? 0u : (speculative ? 1u : 3u);
            gp.cur_iter = (it == 0u) ? 0u : 1u;
            gp.l2_penalty = params->l2_penalty;
            gp.x_align16 = ((X.off & 15u) == 0u) ? 1u : 0u;

            id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
            if (cb == nil) { ret = BM_ERR_METAL; break; }
            id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
            if (enc == nil) { ret = BM_ERR_METAL; break; }
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_GLM_ETA_SW]];
            bind_buf_or_dummy(enc, X, sc->_priv[SC_DUMMY], 0);
            bind_buf_or_dummy(enc, y, sc->_priv[SC_DUMMY], 1);
            bind_buf_or_dummy(enc, weights, sc->_priv[SC_DUMMY], 2);
            bind_buf_or_dummy(enc, offset, sc->_priv[SC_DUMMY], 3);
            [enc setBuffer:sc->_sh[SH_HOST3] offset:0u atIndex:4];
            [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:5];
            [enc setBuffer:sc->_sh[SH_HOST1] offset:0u atIndex:6];
            [enc setBuffer:sc->_sh[SH_HOST2] offset:0u atIndex:7];
            bind_buf_or_dummy(enc, mu_out, sc->_priv[SC_DUMMY], 8);
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:9];
            [enc setBytes:&gp length:sizeof gp atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_GLM_SYRK_32]];
            bind_buf_or_dummy(enc, X, sc->_priv[SC_DUMMY], 0);
            [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:1];
            [enc setBuffer:sc->_sh[SH_HOST0] offset:0u atIndex:2];
            [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:3];
            [enc setBytes:&gp length:sizeof gp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(tri, ks, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            [enc endEncoding];

            uint64_t tg0 = bm_cpu_now_ns();
            uint64_t sig = sc.doneSig + 1ull;
            sc.doneSig = sig;
            [cb encodeSignalEvent:sc.doneEvent value:sig];
            [cb commit];

            uint64_t tc0 = bm_cpu_now_ns();
            bm_status cst = BM_OK;
            double ll_c = 0.0, dev_c = 0.0;
            if (c_items > 0u) {
                if (it == 0u) {
                    cst = bm_stat_cpu_glm_validate_range(
                        Xp, yp, wp, op, g_items, n, p, params->family,
                        params->threads);
                }
                if (cst == BM_OK) {
                    cst = bm_stat_cpu_glm_partial_range(
                        Xp, yp, wp, op, beta_dev,
                        mu_out.buf != NULL ? shared_f32_rw(mu_out) : NULL,
                        g_items, n, p, params->family, 1, params->threads,
                        H_cpu, g_cpu, &ll_c, &dev_c);
                }
            }
            uint64_t tc1 = bm_cpu_now_ns();
            if (c_items > 0u) cpu_acc_ns += (double)(tc1 - tc0);

            while (sc.doneEvent.signaledValue < sig) {
                if (bm_cpu_now_ns() - tg0 > STAT_GPU_SPIN_TIMEOUT_NS) {
                    [cb waitUntilCompleted];
                    break;
                }
                __asm__ volatile("yield");
            }
            uint64_t tg1 = bm_cpu_now_ns();
            double iter_hw = read_gpu_hw_ns(cb, is_probe, (double)(tg1 - tg0));
            gpu_acc_ns += iter_hw;
            if (info != NULL && cb.GPUEndTime > cb.GPUStartTime) {
                gpu_hw_ns += (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
            }
            if (cb.status == MTLCommandBufferStatusError) { ret = BM_ERR_GPU; break; }
            StatStatHost hs;
            memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
            bm_status gst = flags_to_status(hs.status_flags);
            bm_status comb_st = merge_err(gst, cst);

            const float *ldp = (const float *)sc->_sh[SH_HOST2].contents;
            double ll_g = 0.0, dev_g = 0.0;
            for (uint32_t b = 0u; b < nb_eff; b++) {
                ll_g += (double)ldp[b * 2u];
                dev_g += (double)ldp[b * 2u + 1u];
            }
            double ll_new = ll_g + ll_c;
            double dev_new = dev_g + dev_c;

            if (!speculative) {
                if (comb_st != BM_OK) { ret = comb_st; break; }
                ll = ll_new; dev_v = dev_new;
                double b2 = 0.0;
                for (uint32_t j = 0u; j < p; j++) b2 += beta[j] * beta[j];
                obj = 0.5 * dev_v + 0.5 * lam * b2;
            } else {
                double tb2 = 0.0;
                for (uint32_t j = 0u; j < p; j++) tb2 += trial[j] * trial[j];
                double new_obj = 0.5 * dev_new + 0.5 * lam * tb2;
                int ok_spec = (comb_st == BM_OK && isfinite(ll_new) &&
                               isfinite(dev_new) && isfinite(new_obj) &&
                               ((params->family == BM_STAT_GLM_GAUSSIAN && it == 1u) ||
                                new_obj <= obj + 1e-6 * (1.0 + fabs(obj))));
                if (ok_spec) {
                    for (uint32_t j = 0u; j < p; j++) beta[j] = trial[j];
                    ll = ll_new; dev_v = dev_new; obj = new_obj;
                    it_used = it;
                } else {
                    // Speculative alpha=1.0 rejected (rare): step-halve on CPU, then re-eval (H, g)!
                    double alpha = 0.5;
                    int accepted = 0;
                    for (uint32_t ls = 1u; ls <= 16u; ls++) {
                        double hb2 = 0.0;
                        for (uint32_t j = 0u; j < p; j++) {
                            trial[j] = beta[j] + alpha * step[j];
                            beta_dev[j] = (float)trial[j];
                            hb2 += trial[j] * trial[j];
                        }
                        double tll = 0.0, tdev = 0.0;
                        bm_status est = bm_stat_cpu_glm_partial_range(
                            Xp, yp, wp, op, beta_dev, NULL, 0u, n, p,
                            params->family, 0, params->threads, NULL, NULL,
                            &tll, &tdev);
                        if (est == BM_OK) {
                            double tobj = 0.5 * tdev + 0.5 * lam * hb2;
                            if (isfinite(tobj) && tobj <= obj + 1e-6 * (1.0 + fabs(obj))) {
                                for (uint32_t j = 0u; j < p; j++) beta[j] = trial[j];
                                ll = tll; dev_v = tdev; obj = tobj;
                                it_used = it;
                                accepted = 1;
                                break;
                            }
                        }
                        alpha *= 0.5;
                    }
                    if (!accepted) {
                        for (uint32_t j = 0u; j < p; j++) beta_dev[j] = (float)beta[j];
                        if (mu_out.buf != NULL) {
                            double rll = 0.0, rdev = 0.0;
                            (void)bm_stat_cpu_glm_partial_range(
                                Xp, yp, wp, op, beta_dev, shared_f32_rw(mu_out),
                                0u, n, p, params->family, 0, params->threads,
                                NULL, NULL, &rll, &rdev);
                        }
                        // H_tot still holds valid Cholesky factor from previous accepted beta!
                        was_converged = 2;
                        break;
                    }
                    // Re-run concurrent GPU+CPU (H, g) at accepted damped beta
                    speculative = 0;
                    do_eval_loop = 1;
                    continue;
                }
            }
        }
        if (ret != BM_OK || was_converged == 2) break;

        // Combine GPU + CPU partials into H_tot, g_tot (4-wide NEON float32 H_part sum!)
        const float *Hp = (const float *)sc->_sh[SH_HOST0].contents;
        const float *gp_buf = (const float *)sc->_sh[SH_HOST1].contents;
        const size_t pp_stride = (size_t)p * p;
        for (uint32_t j = 0u; j < p; j++) {
            double s = c_items > 0u ? g_cpu[j] : 0.0;
            for (uint32_t b = 0u; b < nb_eff; b++) s += (double)gp_buf[(size_t)b * p + j];
            g_tot[j] = s - lam * beta[j];
        }
        float hrow[BM_STAT_MAX_GLM_P];
        for (uint32_t u = 0u; u < p; u++) {
            uint32_t v = 0u;
            for (; v + 4u <= u + 1u; v += 4u) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (uint32_t b = 0u; b < ks; b++) {
                    acc = vaddq_f32(acc, vld1q_f32(Hp + (size_t)b * pp_stride + (size_t)u * p + v));
                }
                vst1q_f32(hrow + v, acc);
            }
            for (; v <= u; v++) {
                float s = 0.0f;
                for (uint32_t b = 0u; b < ks; b++) s += Hp[(size_t)b * pp_stride + (size_t)u * p + v];
                hrow[v] = s;
            }
            for (uint32_t w = 0u; w <= u; w++) {
                double s = (double)hrow[w] + (c_items > 0u ? H_cpu[(size_t)u * p + w] : 0.0);
                if (u == w) s += lam;
                H_tot[(size_t)u * p + w] = s;
                H_tot[(size_t)w * p + u] = s;
            }
        }

        if (!host_chol_factor_d(H_tot, p)) { ret = BM_ERR_RANGE; break; }
        if (it == max_it || was_converged == 1) break;

        host_chol_solve_d(H_tot, g_tot, step, p);
        double max_step = 0.0, max_b = 1.0, max_g = 0.0;
        for (uint32_t j = 0u; j < p; j++) {
            if (!isfinite(step[j])) { ret = BM_ERR_NONFINITE; break; }
            if (fabs(step[j]) > max_step) max_step = fabs(step[j]);
            if (fabs(beta[j]) > max_b) max_b = fabs(beta[j]);
            if (fabs(g_tot[j]) > max_g) max_g = fabs(g_tot[j]);
            trial[j] = beta[j] + step[j];
            beta_dev[j] = (float)trial[j];
        }
        if (ret != BM_OK) break;

        if ((params->family == BM_STAT_GLM_GAUSSIAN && it == 0u) ||
            (max_step <= tol * max_b && max_g / (double)n <= tol * 10.0)) {
            if (params->family == BM_STAT_GLM_GAUSSIAN &&
                se_out.buf == NULL && z_out.buf == NULL &&
                mu_out.buf == NULL && metrics_out.buf == NULL) {
                for (uint32_t j = 0u; j < p; j++) beta[j] = trial[j];
                it_used = 1u;
                break;
            }
            was_converged = 1;
        }
    }

    uint64_t wall_t1 = bm_cpu_now_ns();
    [ctx->pool recycle:sc];

    if (ret == BM_OK) {
        if (se_out.buf != NULL || z_out.buf != NULL) {
            host_chol_inv_diag_d(H_tot, inv_d, p);
        }
        float *bout = shared_f32_rw(beta_out);
        float *se = shared_f32_rw(se_out);
        float *zv = shared_f32_rw(z_out);
        float *met = shared_f32_rw(metrics_out);
        double rms_sc = 0.0, rms_ss = 0.0, pk = 0.0;
        for (uint32_t j = 0u; j < p; j++) {
            float bj = (float)beta[j];
            if (!isfinite(bj)) { free(H_tot); return BM_ERR_NONFINITE; }
            bout[j] = bj;
            if (fabs((double)bj) > pk) pk = fabs((double)bj);
            double ax = fabs((double)bj);
            if (ax > 0.0) {
                if (rms_sc == 0.0) { rms_sc = ax; rms_ss = 1.0; }
                else if (ax > rms_sc) { double r = rms_sc / ax; rms_ss = 1.0 + rms_ss * r * r; rms_sc = ax; }
                else { double r = ax / rms_sc; rms_ss += r * r; }
            }
            if (se != NULL || zv != NULL) {
                double s = sqrt(inv_d[j] > 0.0 ? inv_d[j] : 0.0);
                float sf = (float)s;
                float zf = s > 0.0 ? (float)(beta[j] / s) : 0.0f;
                if ((se != NULL && !isfinite(sf)) || (zv != NULL && !isfinite(zf))) {
                    free(H_tot);
                    return BM_ERR_NONFINITE;
                }
                if (se != NULL) se[j] = sf;
                if (zv != NULL) zv[j] = zf;
            }
        }
        if (met != NULL) {
            met[0] = (float)ll;
            met[1] = (float)dev_v;
            met[2] = (float)(-2.0 * ll + 2.0 * (double)p);
            met[3] = (float)it_used;
        }
        if (is_probe != 0) {
            hetero_record(ctx, HOP_GLM, skey, g_items, c_items,
                          c_items == 0u ? (double)(wall_t1 - wall_t0) : gpu_acc_ns,
                          cpu_acc_ns, (double)(wall_t1 - wall_t0), 0.78);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = g_items;
            info->cpu_items = c_items;
            info->iterations = it_used;
            info->counts[0] = n;
            info->counts[1] = p;
            info->total_value = ll;
            info->aux_value = dev_v;
            info->output_rms = rms_sc > 0.0 ? rms_sc * sqrt(rms_ss / (double)p) : 0.0;
            info->output_peak = pk;
            info->gpu_ns = gpu_hw_ns;
        }
    }
    free(H_tot);
    return ret;
}

// ---------------------------------------------------------------------------
// Op 2: Strong-Rule Coordinate-Descent Elastic-Net Path (_encode + sync)
// ---------------------------------------------------------------------------

static bm_status enet_validate_bufs(
    bm_gpu_stat *ctx, bm_stat_buf X, bm_stat_buf y, bm_stat_buf lambdas,
    bm_stat_buf beta_path_out, bm_stat_buf intercept_out, bm_stat_buf iters_out,
    bm_stat_buf summary, const bm_stat_enet_params *params, int *any_priv_out)
{
    bm_status st = bm_stat_enet_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || X.buf == NULL || y.buf == NULL || lambdas.buf == NULL ||
        beta_path_out.buf == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = params->n, p = params->p, L = params->n_lambdas;
    const size_t x_b = (size_t)n * p * sizeof(float);
    const size_t y_b = (size_t)n * sizeof(float);
    const size_t l_b = (size_t)L * sizeof(float);
    const size_t bp_b = (size_t)L * p * sizeof(float);
    id<MTLDevice> dev = ctx->dev;

    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)X.buf;
    id<MTLBuffer> by = (__bridge id<MTLBuffer>)y.buf;
    id<MTLBuffer> bl = (__bridge id<MTLBuffer>)lambdas.buf;
    id<MTLBuffer> bbp = (__bridge id<MTLBuffer>)beta_path_out.buf;
    id<MTLBuffer> bic = (__bridge id<MTLBuffer>)intercept_out.buf;
    id<MTLBuffer> bit = (__bridge id<MTLBuffer>)iters_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, bX, X.off, x_b) || !check_range(dev, by, y.off, y_b) ||
        !check_range(dev, bl, lambdas.off, l_b) ||
        !check_range(dev, bbp, beta_path_out.off, bp_b)) {
        return BM_ERR_ARG;
    }
    if (bic != nil && !check_range(dev, bic, intercept_out.off, l_b)) return BM_ERR_ARG;
    if (bit != nil && !check_range(dev, bit, iters_out.off, (size_t)L * sizeof(uint32_t))) {
        return BM_ERR_ARG;
    }
    if (bsm != nil && !check_range(dev, bsm, summary.off, STAT_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const stat_mtl_range outs[] = {
        {bbp, beta_path_out.off, bp_b},
        {bic, intercept_out.off, bic != nil ? l_b : 0u},
        {bit, iters_out.off, bit != nil ? (size_t)L * sizeof(uint32_t) : 0u},
        {bsm, summary.off, bsm != nil ? STAT_SUM_BYTES : 0u},
    };
    const stat_mtl_range ins[] = {
        {bX, X.off, x_b},
        {by, y.off, y_b},
        {bl, lambdas.off, l_b},
    };
    if (check_mtl_overlaps(outs, 4u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bX) || is_private_buf(by) ||
                        is_private_buf(bl) || is_private_buf(bbp) ||
                        is_private_buf(bic) || is_private_buf(bit) ||
                        is_private_buf(bsm);
    }
    return BM_OK;
}

static uint32_t enet_choose_ksplits(uint32_t n, uint32_t p)
{
    uint32_t tiles = div_up(p, 32u);
    uint32_t tri = (tiles * (tiles + 1u)) / 2u;
    uint32_t ks = 1u;
    if (n >= 1024u && tri < 160u) {
        ks = div_up(160u, tri);
        if (ks > 8u) ks = 8u;
        uint32_t max_k = n / 512u;
        if (max_k < 1u) max_k = 1u;
        if (ks > max_k) ks = max_k;
    }
    return ks < 1u ? 1u : ks;
}

static bm_status enet_encode_core(
    bm_gpu_stat *ctx, id<MTLCommandBuffer> cb, BmStatScratch *sc, bm_stat_buf X,
    bm_stat_buf y, bm_stat_buf lambdas, bm_stat_buf beta_path_out,
    bm_stat_buf intercept_out, bm_stat_buf iters_out, bm_stat_buf summary,
    const bm_stat_enet_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t n = params->n, p = params->p, L = params->n_lambdas;
    const uint32_t ks = enet_choose_ksplits(n, p);
    const uint32_t nvb = div_up(n, 512u) < 64u ? div_up(n, 512u) : 64u;
    const uint32_t nvb_eff = nvb < 1u ? 1u : nvb;
    if (!pso_fits(lazy_cache_get(ctx), K_ZERO_U32, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_ENET_VALIDATE, 128u) ||
        !pso_fits_sg32(lazy_cache_get(ctx), K_ENET_SYRK_32, 128u) ||
        !pso_fits_sg32(lazy_cache_get(ctx), K_ENET_VEC, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_ENET_FIN_GRAM, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_ENET_FIN_GRAM2, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_ENET_CD_SOLVE, 256u) ||
        !pso_fits(lazy_cache_get(ctx), K_ENET_SUMMARY, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }
    stat_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)ks * p * p * sizeof(float);       // G_part
    need.priv[SC_1] = (size_t)p * p * sizeof(float);            // G_full
    need.priv[SC_2] = (size_t)p * sizeof(float);                // c_vec
    need.priv[SC_3] = (size_t)p * sizeof(float);                // x_mean
    need.priv[SC_4] = (size_t)p * sizeof(float);                // x_std
    need.priv[SC_5] = 64u;                                      // y_mean[2]
    need.priv[SC_6] = (size_t)nvb_eff * p * sizeof(float);      // c_part
    need.priv[SC_7] = (size_t)nvb_eff * p * sizeof(float);      // xm_part
    need.priv[SC_8] = (size_t)nvb_eff * sizeof(float);          // ym_part
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(StatStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];

    uint32_t st_words = (uint32_t)(sizeof(StatStatHost) / 4u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&st_words length:sizeof st_words atIndex:1];
    [enc dispatchThreads:MTLSizeMake(st_words, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(st_words, 1, 1)];

    StatEnetP ep;
    memset(&ep, 0, sizeof ep);
    ep.n = n; ep.i0 = 0u; ep.i1 = n; ep.p = p; ep.L = L;
    ep.max_iters = params->max_iters == 0u ? 200u : params->max_iters;
    ep.standardize = params->standardize;
    ep.ksplits = ks;
    ep.n_vblocks = nvb_eff;
    ep.has_icpt = intercept_out.buf != NULL ? 1u : 0u;
    ep.has_iters = iters_out.buf != NULL ? 1u : 0u;
    ep.has_sum = summary.buf != NULL ? 1u : 0u;
    ep.alpha = params->alpha;
    ep.tol = params->tol == 0.0f ? 1e-5f : params->tol;
    ep.x_align16 = ((X.off & 15u) == 0u) ? 1u : 0u;

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ENET_VALIDATE]];
    bind_buf_or_dummy(enc, lambdas, dummy, 0);
    [enc setBuffer:st_buf offset:0u atIndex:1];
    [enc setBytes:&ep length:sizeof ep atIndex:2];
    [enc dispatchThreads:MTLSizeMake(L, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(L < 128u ? L : 128u, 1, 1)];

    // Coalesced vec + X/y validation FIRST so non-finite flags set before SYRK
    uint32_t vcols = div_up(p, 32u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ENET_VEC]];
    bind_buf_or_dummy(enc, X, dummy, 0);
    bind_buf_or_dummy(enc, y, dummy, 1);
    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:4];
    [enc setBuffer:st_buf offset:0u atIndex:5];
    [enc setBytes:&ep length:sizeof ep atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(vcols, nvb_eff, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    uint32_t tiles = div_up(p, 32u);
    uint32_t tri = (tiles * (tiles + 1u)) / 2u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ENET_SYRK_32]];
    bind_buf_or_dummy(enc, X, dummy, 0);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:1];
    [enc setBuffer:st_buf offset:0u atIndex:2];
    [enc setBytes:&ep length:sizeof ep atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(tri, ks, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ENET_FIN_GRAM]];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:6];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:7];
    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:8];
    [enc setBuffer:st_buf offset:0u atIndex:9];
    [enc setBytes:&ep length:sizeof ep atIndex:10];
    [enc dispatchThreads:MTLSizeMake(p, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(p < 64u ? p : 64u, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ENET_FIN_GRAM2]];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:3];
    [enc setBuffer:st_buf offset:0u atIndex:4];
    [enc setBytes:&ep length:sizeof ep atIndex:5];
    [enc dispatchThreads:MTLSizeMake(p, p, 1)
         threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ENET_CD_SOLVE]];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:1];
    bind_buf_or_dummy(enc, lambdas, dummy, 2);
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:5];
    bind_buf_or_dummy(enc, beta_path_out, dummy, 6);
    bind_buf_or_dummy(enc, intercept_out, dummy, 7);
    bind_buf_or_dummy(enc, iters_out, dummy, 8);
    [enc setBuffer:st_buf offset:0u atIndex:9];
    [enc setBytes:&ep length:sizeof ep atIndex:10];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ENET_SUMMARY]];
    bind_buf_or_dummy(enc, beta_path_out, dummy, 0);
    [enc setBuffer:st_buf offset:0u atIndex:1];
    bind_buf_or_dummy(enc, summary, dummy, 2);
    [enc setBytes:&ep length:sizeof ep atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_stat_enet_path_f32_encode(
    bm_gpu_stat *ctx, void *cb_raw, bm_stat_buf X, bm_stat_buf y,
    bm_stat_buf lambdas, bm_stat_buf beta_path_out, bm_stat_buf intercept_out,
    bm_stat_buf iters_out, bm_stat_buf summary,
    const bm_stat_enet_params *params)
{
    if (ctx == NULL || cb_raw == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = enet_validate_bufs(ctx, X, y, lambdas, beta_path_out,
                                      intercept_out, iters_out, summary, params,
                                      NULL);
    if (st != BM_OK) return st;
    BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = enet_encode_core(ctx, cb, sc, X, y, lambdas, beta_path_out,
                          intercept_out, iters_out, summary, params);
    if (st == BM_OK) {
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_stat_enet_path_f32(bm_gpu_stat *ctx, bm_stat_buf X,
                                    bm_stat_buf y, bm_stat_buf lambdas,
                                    bm_stat_buf beta_path_out,
                                    bm_stat_buf intercept_out,
                                    bm_stat_buf iters_out,
                                    const bm_stat_enet_params *params,
                                    bm_stat_info *info)
{
    int any_priv = 0;
    bm_status st = enet_validate_bufs(ctx, X, y, lambdas, beta_path_out,
                                      intercept_out, iters_out,
                                      (bm_stat_buf){NULL, 0u}, params,
                                      &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_STAT_CPU || ctx->mode == BM_STAT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t n = params->n, p = params->p, L = params->n_lambdas;
    bm_stat_mode eff = ctx->mode;
    if (eff == BM_STAT_AUTO) {
        if (any_priv) eff = BM_STAT_GPU;
        else eff = ((uint64_t)n * p * p >= 32000000ull) ? BM_STAT_HETERO : BM_STAT_CPU;
    }

    if (eff == BM_STAT_CPU) {
        return bm_cpu_stat_enet_path_f32(
            shared_f32_ro(X), shared_f32_ro(y), shared_f32_ro(lambdas),
            shared_f32_rw(beta_path_out), shared_f32_rw(intercept_out),
            shared_u32_rw(iters_out), params, info);
    }

    uint64_t skey = stat_shape_key(HOP_ENET, n, p, L, params->standardize);
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t g_items = n;
    if (eff == BM_STAT_HETERO) {
        frac = hetero_choose_frac(ctx, HOP_ENET, skey, 0.78, &is_probe, &has_ov);
        if (frac <= 0.0) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_stat_enet_path_f32(
                shared_f32_ro(X), shared_f32_ro(y), shared_f32_ro(lambdas),
                shared_f32_rw(beta_path_out), shared_f32_rw(intercept_out),
                shared_u32_rw(iters_out), params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_ENET, skey, 0u, n, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), 0.78);
            }
            return st;
        }
        if (frac < 1.0 && n > 1u) {
            g_items = (uint32_t)(frac * (double)n + 0.5);
            if (g_items < 1u) g_items = 1u;
            if (g_items >= n) g_items = n - 1u;
        }
    }

    if (eff == BM_STAT_GPU || g_items == n) {
        BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        uint64_t t0 = (eff == BM_STAT_HETERO && is_probe != 0) ? bm_cpu_now_ns() : 0ull;
        st = enet_encode_core(ctx, cb, sc, X, y, lambdas, beta_path_out,
                              intercept_out, iters_out,
                              (bm_stat_buf){NULL, 0u}, params);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        double gpu_ns = 0.0;
        st = wait_cb_shared(cb, sc, info != NULL ? &gpu_ns : NULL);
        StatStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];
        if (st != BM_OK) return st;
        bm_status dst = flags_to_status(hs.status_flags);
        if (dst != BM_OK) return dst;
        if (eff == BM_STAT_HETERO && is_probe != 0) {
            uint64_t t1 = bm_cpu_now_ns();
            hetero_record(ctx, HOP_ENET, skey, n, 0u, (double)(t1 - t0), 0.0,
                          (double)(t1 - t0), 0.65);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->iterations = hs.max_iters;
            info->counts[0] = hs.counts[0];
            info->counts[1] = hs.counts[1];
            info->counts[2] = hs.counts[2];
            info->total_value = (double)hs.total;
            info->aux_value = (double)hs.aux;
            info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, (size_t)L * p);
            info->output_peak = (double)hs.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }

    // Whole-machine BM_STAT_HETERO: GPU 64x64 SYRK [0, g_items) || CPU SME2/NEON [g_items, n)
    // Both sides validate X & y finiteness concurrently — ZERO serial pre-scan!
    const uint32_t c_items = n - g_items;
    const float *Xp = shared_f32_ro(X), *yp = shared_f32_ro(y);
    const float *lp = shared_f32_ro(lambdas);
    uint32_t lfl = 0u;
    for (uint32_t l = 0u; l < L; l++) {
        if (!isfinite(lp[l])) lfl |= STAT_ST_NONFINITE;
        else if (!(lp[l] > 0.0f)) lfl |= STAT_ST_RANGE;
    }
    if ((lfl & STAT_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;

    const uint32_t ks = enet_choose_ksplits(g_items, p);
    const uint32_t nvb = div_up(g_items, 512u) < 64u ? div_up(g_items, 512u) : 64u;
    const uint32_t nvb_eff = nvb < 1u ? 1u : nvb;
    if (!pso_fits_sg32(lazy_cache_get(ctx), K_ENET_SYRK_32, 128u) ||
        !pso_fits_sg32(lazy_cache_get(ctx), K_ENET_VEC, 128u)) {
        return BM_ERR_UNSUPPORTED;
    }
    BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    const size_t vp_bytes = (size_t)nvb_eff * p * sizeof(float);
    stat_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(StatStatHost);
    need.sh[SH_HOST0] = (size_t)ks * p * p * sizeof(float); // G_part
    need.sh[SH_HOST1] = vp_bytes * 2u + (size_t)nvb_eff * sizeof(float) + 64u; // c_part, xm_part, ym_part
    need.sh[SH_HOST2] = (size_t)p * p * sizeof(float);      // G_cpu (pooled, zero malloc!)
    need.sh[SH_HOST3] = (size_t)p * 2u * sizeof(double) + (size_t)p * 3u * sizeof(float) + 64u;
    if (!sc_prepare(sc, ctx->dev, &need)) { [ctx->pool recycle:sc]; return BM_ERR_MEMORY; }
    memset(sc->_sh[SH_STAT].contents, 0, sizeof(StatStatHost));

    StatEnetP ep;
    memset(&ep, 0, sizeof ep);
    ep.n = n; ep.i0 = 0u; ep.i1 = g_items; ep.p = p; ep.L = L;
    ep.standardize = params->standardize;
    ep.ksplits = ks;
    ep.n_vblocks = nvb_eff;
    ep.x_align16 = ((X.off & 15u) == 0u) ? 1u : 0u;

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
    uint32_t vcols = div_up(p, 32u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ENET_VEC]];
    bind_buf_or_dummy(enc, X, sc->_priv[SC_DUMMY], 0);
    bind_buf_or_dummy(enc, y, sc->_priv[SC_DUMMY], 1);
    [enc setBuffer:sc->_sh[SH_HOST1] offset:0u atIndex:2];
    [enc setBuffer:sc->_sh[SH_HOST1] offset:vp_bytes atIndex:3];
    [enc setBuffer:sc->_sh[SH_HOST1] offset:vp_bytes * 2u atIndex:4];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5];
    [enc setBytes:&ep length:sizeof ep atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(vcols, nvb_eff, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    uint32_t tiles = div_up(p, 32u);
    uint32_t tri = (tiles * (tiles + 1u)) / 2u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ENET_SYRK_32]];
    bind_buf_or_dummy(enc, X, sc->_priv[SC_DUMMY], 0);
    [enc setBuffer:sc->_sh[SH_HOST0] offset:0u atIndex:1];
    [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:2];
    [enc setBytes:&ep length:sizeof ep atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(tri, ks, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
    [enc endEncoding];

    uint64_t wall_t0 = bm_cpu_now_ns();
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    // Concurrently compute CPU Gram [g_items, n) using baremetal SME2 / NEON
    float *G_cpu = (float *)sc->_sh[SH_HOST2].contents;
    double *c_cpu = (double *)sc->_sh[SH_HOST3].contents;
    double *xm_cpu = c_cpu + p;
    float *c_vec = (float *)(xm_cpu + p);
    double ym_cpu = 0.0;
    uint64_t tc0 = bm_cpu_now_ns();
    bm_status cst = bm_stat_cpu_enet_gram_range(
        Xp, yp, g_items, n, p, params->standardize != 0u, params->threads,
        G_cpu, c_cpu, xm_cpu, &ym_cpu);
    uint64_t tc1 = bm_cpu_now_ns();

    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - wall_t0 > STAT_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    uint64_t tg1 = bm_cpu_now_ns();
    double gpu_hw = read_gpu_hw_ns(cb, is_probe, (double)(tg1 - wall_t0));
    double gpu_hw_ns = (info != NULL && cb.GPUEndTime > cb.GPUStartTime)
                           ? (cb.GPUEndTime - cb.GPUStartTime) * 1e9
                           : 0.0;
    StatStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    if (cb.status == MTLCommandBufferStatusError) { [ctx->pool recycle:sc]; return BM_ERR_GPU; }
    bm_status vst = merge_err(merge_err(flags_to_status(hs.status_flags), cst),
                              flags_to_status(lfl));
    if (vst != BM_OK) { [ctx->pool recycle:sc]; return vst; }

    // Merge GPU + CPU Gram & vectors in a single NEON float32 pass, then run fast NEON CD
    const float *G_part = (const float *)sc->_sh[SH_HOST0].contents;
    const float *c_part = (const float *)sc->_sh[SH_HOST1].contents;
    const float *xm_part = c_part + (size_t)nvb_eff * p;
    const float *ym_part = xm_part + (size_t)nvb_eff * p;
    float *x_mean = c_vec + p, *x_std = x_mean + p;
    const double inv_n = 1.0 / (double)n;
    const float inv_nf = (float)inv_n;
    const size_t pp_stride = (size_t)p * p;
    double ym_g = 0.0;
    for (uint32_t b = 0u; b < nvb_eff; b++) ym_g += (double)ym_part[b];
    double y_mean_d = (ym_g + ym_cpu) * inv_n;

    float inv_std[BM_STAT_MAX_ENET_P];
    if (params->standardize) {
        for (uint32_t j = 0u; j < p; j++) {
            double cg = 0.0, xg = 0.0;
            for (uint32_t b = 0u; b < nvb_eff; b++) {
                cg += (double)c_part[(size_t)b * p + j];
                xg += (double)xm_part[(size_t)b * p + j];
            }
            double mj = (xg + xm_cpu[j]) * inv_n;
            x_mean[j] = (float)mj;
            double gdd = (double)G_cpu[(size_t)j * p + j];
            for (uint32_t k = 0u; k < ks; k++) {
                gdd += (double)G_part[(size_t)k * pp_stride + (size_t)j * p + j];
            }
            double var = gdd * inv_n - mj * mj;
            float sd = var > 1e-12 ? (float)sqrt(var) : 0.0f;
            x_std[j] = sd;
            inv_std[j] = sd > 0.0f ? (1.0f / sd) : 0.0f;
            double cj = (cg + c_cpu[j]) * inv_n;
            c_vec[j] = sd > 0.0f ? (float)((cj - mj * y_mean_d) / (double)sd) : 0.0f;
        }
        const float32x4_t vinvn = vdupq_n_f32(inv_nf);
        for (uint32_t u = 0u; u < p; u++) {
            float *Gu = G_cpu + (size_t)u * p;
            float isu = inv_std[u], mu = x_mean[u];
            float32x4_t vmu = vdupq_n_f32(mu);
            float32x4_t visu = vdupq_n_f32(isu);
            uint32_t v = 0u;
            for (; v + 4u <= u + 1u; v += 4u) {
                float32x4_t s = vld1q_f32(Gu + v);
                for (uint32_t k = 0u; k < ks; k++) {
                    s = vaddq_f32(s, vld1q_f32(G_part + (size_t)k * pp_stride + (size_t)u * p + v));
                }
                float32x4_t centered = vfmsq_f32(vmulq_f32(s, vinvn), vmu, vld1q_f32(x_mean + v));
                float32x4_t norm = vmulq_f32(vmulq_f32(centered, visu), vld1q_f32(inv_std + v));
                vst1q_f32(Gu + v, norm);
            }
            for (; v <= u; v++) {
                float s = Gu[v];
                for (uint32_t k = 0u; k < ks; k++) {
                    s += G_part[(size_t)k * pp_stride + (size_t)u * p + v];
                }
                Gu[v] = ((s * inv_nf - mu * x_mean[v]) * isu) * inv_std[v];
            }
        }
    } else {
        for (uint32_t j = 0u; j < p; j++) {
            double cg = 0.0;
            for (uint32_t b = 0u; b < nvb_eff; b++) cg += (double)c_part[(size_t)b * p + j];
            x_mean[j] = 0.0f;
            x_std[j] = 1.0f;
            c_vec[j] = (float)((cg + c_cpu[j]) * inv_n);
        }
        const float32x4_t vinvn = vdupq_n_f32(inv_nf);
        for (uint32_t u = 0u; u < p; u++) {
            float *Gu = G_cpu + (size_t)u * p;
            uint32_t v = 0u;
            for (; v + 4u <= u + 1u; v += 4u) {
                float32x4_t s = vld1q_f32(Gu + v);
                for (uint32_t k = 0u; k < ks; k++) {
                    s = vaddq_f32(s, vld1q_f32(G_part + (size_t)k * pp_stride + (size_t)u * p + v));
                }
                vst1q_f32(Gu + v, vmulq_f32(s, vinvn));
            }
            for (; v <= u; v++) {
                float s = Gu[v];
                for (uint32_t k = 0u; k < ks; k++) {
                    s += G_part[(size_t)k * pp_stride + (size_t)u * p + v];
                }
                Gu[v] = s * inv_nf;
            }
        }
    }
    for (uint32_t u = 0u; u < p; u++) {
        for (uint32_t v = 0u; v < u; v++) {
            G_cpu[(size_t)v * p + u] = G_cpu[(size_t)u * p + v];
        }
    }

    uint32_t max_it = 0u;
    double ssq_sc = 0.0, ssq_ss = 0.0, pk = 0.0, bsum = 0.0;
    st = bm_stat_cpu_enet_cd_solve(
        G_cpu, c_vec, lp, x_mean, x_std, (float)y_mean_d, p, L, params->alpha,
        params->max_iters == 0u ? 200u : params->max_iters,
        params->tol == 0.0f ? 1e-5f : params->tol, params->standardize,
        shared_f32_rw(beta_path_out), shared_f32_rw(intercept_out),
        shared_u32_rw(iters_out), &max_it, &ssq_sc, &ssq_ss, &pk, &bsum);
    uint64_t wall_t1 = bm_cpu_now_ns();
    [ctx->pool recycle:sc];
    if (st != BM_OK) return st;

    if (is_probe != 0) {
        hetero_record(ctx, HOP_ENET, skey, g_items, c_items,
                      gpu_hw, (double)(tc1 - tc0),
                      (double)(wall_t1 - wall_t0), 0.65);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = g_items;
        info->cpu_items = c_items;
        info->iterations = max_it;
        info->counts[0] = n;
        info->counts[1] = p;
        info->counts[2] = L;
        info->total_value = bsum;
        info->aux_value = pk;
        info->output_rms = merge_ssq_rms(0.0f, 0.0f, ssq_sc, ssq_ss, (size_t)L * p);
        info->output_peak = pk;
        info->gpu_ns = gpu_hw_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Op 3: Cox Proportional-Hazards Survival Analysis (_encode + sync)
// ---------------------------------------------------------------------------

static bm_status cox_validate_bufs(
    bm_gpu_stat *ctx, bm_stat_buf X, bm_stat_buf time, bm_stat_buf event,
    bm_stat_buf beta_out, bm_stat_buf se_out, bm_stat_buf h0_out,
    bm_stat_buf metrics_out, bm_stat_buf summary,
    const bm_stat_cox_params *params, int *any_priv_out)
{
    bm_status st = bm_stat_cox_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || X.buf == NULL || time.buf == NULL || event.buf == NULL ||
        beta_out.buf == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = params->n, p = params->p;
    const size_t x_b = (size_t)n * p * sizeof(float);
    const size_t n_b = (size_t)n * sizeof(float);
    const size_t ev_b = (size_t)n * sizeof(uint32_t);
    const size_t p_b = (size_t)p * sizeof(float);
    id<MTLDevice> dev = ctx->dev;

    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)X.buf;
    id<MTLBuffer> btm = (__bridge id<MTLBuffer>)time.buf;
    id<MTLBuffer> bev = (__bridge id<MTLBuffer>)event.buf;
    id<MTLBuffer> bbt = (__bridge id<MTLBuffer>)beta_out.buf;
    id<MTLBuffer> bse = (__bridge id<MTLBuffer>)se_out.buf;
    id<MTLBuffer> bh0 = (__bridge id<MTLBuffer>)h0_out.buf;
    id<MTLBuffer> bmt = (__bridge id<MTLBuffer>)metrics_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, bX, X.off, x_b) ||
        !check_range(dev, btm, time.off, n_b) ||
        !check_range(dev, bev, event.off, ev_b) ||
        !check_range(dev, bbt, beta_out.off, p_b)) {
        return BM_ERR_ARG;
    }
    if (bse != nil && !check_range(dev, bse, se_out.off, p_b)) return BM_ERR_ARG;
    if (bh0 != nil && !check_range(dev, bh0, h0_out.off, n_b)) return BM_ERR_ARG;
    if (bmt != nil && !check_range(dev, bmt, metrics_out.off, 16u)) return BM_ERR_ARG;
    if (bsm != nil && !check_range(dev, bsm, summary.off, STAT_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const stat_mtl_range outs[] = {
        {bbt, beta_out.off, p_b},
        {bse, se_out.off, bse != nil ? p_b : 0u},
        {bh0, h0_out.off, bh0 != nil ? n_b : 0u},
        {bmt, metrics_out.off, bmt != nil ? 16u : 0u},
        {bsm, summary.off, bsm != nil ? STAT_SUM_BYTES : 0u},
    };
    const stat_mtl_range ins[] = {
        {bX, X.off, x_b},
        {btm, time.off, n_b},
        {bev, event.off, ev_b},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bX) || is_private_buf(btm) ||
                        is_private_buf(bev) || is_private_buf(bbt) ||
                        is_private_buf(bse) || is_private_buf(bh0) ||
                        is_private_buf(bmt) || is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status cox_encode_core(
    bm_gpu_stat *ctx, id<MTLCommandBuffer> cb, BmStatScratch *sc, bm_stat_buf X,
    bm_stat_buf time, bm_stat_buf event, bm_stat_buf beta_out,
    bm_stat_buf se_out, bm_stat_buf h0_out, bm_stat_buf metrics_out,
    bm_stat_buf summary, const bm_stat_cox_params *params)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t n = params->n, p = params->p;
    const uint32_t max_it = params->max_iters == 0u ? 25u : params->max_iters;
    const uint32_t nb = div_up(n, 512u) < 96u ? div_up(n, 512u) : 96u;
    const uint32_t nb_eff = nb < 1u ? 1u : nb;

    if (!pso_fits(lazy_cache_get(ctx), K_ZERO_U32, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_VALIDATE, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_MEAN_FIN, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_RADIX_HIST, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_RADIX_SCAN, 256u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_RADIX_SCATTER, 32u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_GATHER, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_FIND_BLOCKS, 32u) ||
        !pso_fits_sg32(lazy_cache_get(ctx), K_COX_ETA_EMAX, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_PREFIX_P1, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_PREFIX_P2, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_BLOCK_EVAL, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_SUFFIX_SCAN, 32u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_SUFFIX_WEFF, 32u) ||
        !pso_fits_sg32(lazy_cache_get(ctx), K_COX_WGRAM, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_NR_STEP, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_H0_FIN, 32u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_CINDEX_INIT, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_CINDEX_MERGE, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_COX_SUMMARY, 64u)) {
        return BM_ERR_UNSUPPORTED;
    }

    stat_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)n * p * sizeof(float);             // Xc
    need.priv[SC_1] = (size_t)n * sizeof(uint32_t);              // idx_a / ord
    need.priv[SC_2] = (size_t)n * sizeof(uint32_t);              // idx_b / ev_s
    need.priv[SC_3] = (size_t)n * 3u * sizeof(uint32_t);         // blk_a, blk_b, blk_id
    need.priv[SC_4] = (size_t)n * 4u * sizeof(float);            // eta, ew, weff, delta_s
    need.priv[SC_5] = (size_t)n * 3u * sizeof(float);            // S0_blk, alpha_blk, gamma_blk
    need.priv[SC_6] = (size_t)nb_eff * p * p * sizeof(float);    // H_part
    need.priv[SC_7] = (size_t)nb_eff * p * p * sizeof(float);    // Hsub_part
    need.priv[SC_8] = (size_t)nb_eff * p * sizeof(float);        // g_part / ch_s1 / xsum_part
    need.priv[SC_9] = (size_t)p * p * sizeof(float);             // H_full
    need.priv[SC_10] = (size_t)p * 4u * sizeof(float);           // xmean, beta_tr, step_buf
    need.priv[SC_11] = (size_t)256u * nb_eff * sizeof(uint32_t); // radix hist
    need.priv[SC_12] = (size_t)nb_eff * 4u * sizeof(float);      // emax_part, ch_s0, ll_part, ch_asum
    need.priv[SC_13] = (size_t)n * 2u * sizeof(float);           // cindex keys ping-pong
    need.priv[SC_14] = (size_t)n * 2u * sizeof(uint32_t);        // cindex vals ping-pong
    need.priv[SC_15] = 128u;                                     // acc_u32[12] + emax_glob @64
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(StatStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];

    uint32_t st_words = (uint32_t)(sizeof(StatStatHost) / 4u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&st_words length:sizeof st_words atIndex:1];
    [enc dispatchThreads:MTLSizeMake(st_words, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(st_words, 1, 1)];

    StatCoxP cp;
    memset(&cp, 0, sizeof cp);
    cp.n = n; cp.i0 = 0u; cp.i1 = n; cp.p = p;
    cp.ties = (uint32_t)params->ties;
    cp.max_iters = max_it;
    cp.n_wblocks = nb_eff;
    cp.has_se = se_out.buf != NULL ? 1u : 0u;
    cp.has_h0 = h0_out.buf != NULL ? 1u : 0u;
    cp.has_met = metrics_out.buf != NULL ? 1u : 0u;
    cp.has_sum = summary.buf != NULL ? 1u : 0u;
    cp.l2_penalty = params->l2_penalty;
    cp.tol = params->tol == 0.0f ? 1e-6f : params->tol;

    const size_t n_u = (size_t)n * sizeof(uint32_t);
    const size_t n_f = (size_t)n * sizeof(float);
    const size_t p_f = (size_t)p * sizeof(float);
    const size_t nb_f = (size_t)nb_eff * sizeof(float);

    // 1. Validate + column sums
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_VALIDATE]];
    bind_buf_or_dummy(enc, X, dummy, 0);
    bind_buf_or_dummy(enc, time, dummy, 1);
    bind_buf_or_dummy(enc, event, dummy, 2);
    [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:3];
    [enc setBuffer:st_buf offset:0u atIndex:4];
    [enc setBytes:&cp length:sizeof cp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_MEAN_FIN]];
    [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_10] offset:0u atIndex:1]; // xmean
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:2];  // idx_a
    bind_buf_or_dummy(enc, event, dummy, 3);
    [enc setBuffer:st_buf offset:0u atIndex:4];
    [enc setBytes:&cp length:sizeof cp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // 2. 5-pass stable radix sort: event ASC (shift=32), then time DESC (0,8,16,24)
    // Ends in SC_2 -> wait: 5 passes swaps 5 times: A->B (32), B->A (0), A->B (8), B->A (16), A->B (24)!
    // So final sorted indices land in SC_2 (let's copy/use SC_2 as ord, SC_1 as ev_s!).
    const uint32_t shifts[5] = { 32u, 0u, 8u, 16u, 24u };
    for (uint32_t ps = 0u; ps < 5u; ps++) {
        id<MTLBuffer> src_i = (ps & 1u) == 0u ? sc->_priv[SC_1] : sc->_priv[SC_2];
        id<MTLBuffer> dst_i = (ps & 1u) == 0u ? sc->_priv[SC_2] : sc->_priv[SC_1];
        cp.radix_shift = shifts[ps];
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_RADIX_HIST]];
        [enc setBuffer:src_i offset:0u atIndex:0];
        bind_buf_or_dummy(enc, time, dummy, 1);
        bind_buf_or_dummy(enc, event, dummy, 2);
        [enc setBuffer:sc->_priv[SC_11] offset:0u atIndex:3];
        [enc setBuffer:st_buf offset:0u atIndex:4];
        [enc setBytes:&cp length:sizeof cp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_RADIX_SCAN]];
        [enc setBuffer:sc->_priv[SC_11] offset:0u atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&cp length:sizeof cp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_RADIX_SCATTER]];
        [enc setBuffer:src_i offset:0u atIndex:0];
        [enc setBuffer:dst_i offset:0u atIndex:1];
        bind_buf_or_dummy(enc, time, dummy, 2);
        bind_buf_or_dummy(enc, event, dummy, 3);
        [enc setBuffer:sc->_priv[SC_11] offset:0u atIndex:4];
        [enc setBuffer:st_buf offset:0u atIndex:5];
        [enc setBytes:&cp length:sizeof cp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }
    // ord = SC_2, ev_s = SC_1
    id<MTLBuffer> ord_buf = sc->_priv[SC_2];
    id<MTLBuffer> evs_buf = sc->_priv[SC_1];

    // 3. Gather centered Xc and detect tie blocks
    uint32_t ggrid = n < 65536u ? n : 65536u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_GATHER]];
    bind_buf_or_dummy(enc, X, dummy, 0);
    bind_buf_or_dummy(enc, time, dummy, 1);
    bind_buf_or_dummy(enc, event, dummy, 2);
    [enc setBuffer:ord_buf offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_10] offset:0u atIndex:4]; // xmean
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:5];  // Xc
    [enc setBuffer:evs_buf offset:0u atIndex:6];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:7];
    [enc setBuffer:sc->_priv[SC_3] offset:n_u atIndex:8];
    [enc setBuffer:sc->_priv[SC_3] offset:2u * n_u atIndex:9];
    bind_buf_or_dummy(enc, beta_out, dummy, 10);
    [enc setBuffer:st_buf offset:0u atIndex:11];
    [enc setBytes:&cp length:sizeof cp atIndex:12];
    [enc dispatchThreads:MTLSizeMake(ggrid, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_FIND_BLOCKS]];
    bind_buf_or_dummy(enc, time, dummy, 0);
    [enc setBuffer:ord_buf offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_3] offset:n_u atIndex:3];
    [enc setBuffer:sc->_priv[SC_3] offset:2u * n_u atIndex:4];
    [enc setBuffer:st_buf offset:0u atIndex:5];
    [enc setBytes:&cp length:sizeof cp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

    // 4. Newton-Raphson iterations inside single CB
    const uint32_t enc_iters = max_it;
    for (uint32_t it = 0u; it < enc_iters; it++) {
        cp.cur_iter = it;
        cp.ls_step = 0u;
        cp.alpha_ls = 1.0f;

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_ETA_EMAX]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        bind_buf_or_dummy(enc, beta_out, dummy, 1);
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:2];  // eta
        [enc setBuffer:sc->_priv[SC_12] offset:0u atIndex:3]; // emax_part
        [enc setBuffer:st_buf offset:0u atIndex:4];
        [enc setBytes:&cp length:sizeof cp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_PREFIX_P1]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_12] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_4] offset:n_f atIndex:3];    // ew
        [enc setBuffer:sc->_priv[SC_12] offset:nb_f atIndex:4];  // ch_s0
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:5];     // ch_s1
        [enc setBuffer:sc->_priv[SC_15] offset:64u atIndex:6];   // emax_glob
        [enc setBuffer:st_buf offset:0u atIndex:7];
        [enc setBytes:&cp length:sizeof cp atIndex:8];
        [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_PREFIX_P2]];
        [enc setBuffer:sc->_priv[SC_12] offset:nb_f atIndex:0];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_15] offset:64u atIndex:2];
        [enc setBuffer:st_buf offset:0u atIndex:3];
        [enc setBytes:&cp length:sizeof cp atIndex:4];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_BLOCK_EVAL]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_4] offset:n_f atIndex:2];
        [enc setBuffer:evs_buf offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SC_3] offset:n_u atIndex:5];
        [enc setBuffer:sc->_priv[SC_12] offset:nb_f atIndex:6];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:7];
        [enc setBuffer:sc->_priv[SC_15] offset:64u atIndex:8];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:9];
        [enc setBuffer:sc->_priv[SC_5] offset:n_f atIndex:10];
        [enc setBuffer:sc->_priv[SC_5] offset:2u * n_f atIndex:11];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:12];
        [enc setBuffer:sc->_priv[SC_12] offset:2u * nb_f atIndex:13];
        [enc setBuffer:sc->_priv[SC_12] offset:3u * nb_f atIndex:14];
        [enc setBuffer:st_buf offset:0u atIndex:15];
        [enc setBytes:&cp length:sizeof cp atIndex:16];
        [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_SUFFIX_SCAN]];
        [enc setBuffer:sc->_priv[SC_12] offset:3u * nb_f atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&cp length:sizeof cp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_SUFFIX_WEFF]];
        [enc setBuffer:sc->_priv[SC_4] offset:n_f atIndex:0];
        [enc setBuffer:evs_buf offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_3] offset:n_u atIndex:3];
        [enc setBuffer:sc->_priv[SC_5] offset:n_f atIndex:4];
        [enc setBuffer:sc->_priv[SC_5] offset:2u * n_f atIndex:5];
        [enc setBuffer:sc->_priv[SC_12] offset:3u * nb_f atIndex:6];
        [enc setBuffer:sc->_priv[SC_4] offset:2u * n_f atIndex:7];
        [enc setBuffer:sc->_priv[SC_4] offset:3u * n_f atIndex:8];
        [enc setBuffer:st_buf offset:0u atIndex:9];
        [enc setBytes:&cp length:sizeof cp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        uint32_t cox_tiles = div_up(p, 32u);
        uint32_t cox_tri = (cox_tiles * (cox_tiles + 1u)) / 2u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_WGRAM]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_4] offset:2u * n_f atIndex:1];
        [enc setBuffer:sc->_priv[SC_4] offset:3u * n_f atIndex:2];
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:4]; // reuse SC_8 for g_part!
        [enc setBuffer:st_buf offset:0u atIndex:5];
        [enc setBytes:&cp length:sizeof cp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(cox_tri, nb_eff, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_NR_STEP]];
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_12] offset:2u * nb_f atIndex:3];
        [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:4];
        bind_buf_or_dummy(enc, beta_out, dummy, 5);
        [enc setBuffer:sc->_priv[SC_10] offset:p_f atIndex:6];      // beta_tr
        [enc setBuffer:sc->_priv[SC_10] offset:2u * p_f atIndex:7]; // step_buf
        bind_buf_or_dummy(enc, se_out, dummy, 8);
        [enc setBuffer:st_buf offset:0u atIndex:9];
        [enc setBytes:&cp length:sizeof cp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        // 4 step-halving trial checks (only scalar s0, no s1/Gram!)
        float a_ls = 1.0f;
        for (uint32_t ls = 0u; ls < 4u; ls++) {
            cp.ls_step = 1u;
            cp.alpha_ls = a_ls;
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_ETA_EMAX]];
            [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_10] offset:p_f atIndex:1];
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SC_12] offset:0u atIndex:3];
            [enc setBuffer:st_buf offset:0u atIndex:4];
            [enc setBytes:&cp length:sizeof cp atIndex:5];
            [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_PREFIX_P1]];
            [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SC_12] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SC_4] offset:n_f atIndex:3];
            [enc setBuffer:sc->_priv[SC_12] offset:nb_f atIndex:4];
            [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:5];
            [enc setBuffer:sc->_priv[SC_15] offset:64u atIndex:6];
            [enc setBuffer:st_buf offset:0u atIndex:7];
            [enc setBytes:&cp length:sizeof cp atIndex:8];
            [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_PREFIX_P2]];
            [enc setBuffer:sc->_priv[SC_12] offset:nb_f atIndex:0];
            [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SC_15] offset:64u atIndex:2];
            [enc setBuffer:st_buf offset:0u atIndex:3];
            [enc setBytes:&cp length:sizeof cp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_BLOCK_EVAL]];
            [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SC_4] offset:n_f atIndex:2];
            [enc setBuffer:evs_buf offset:0u atIndex:3];
            [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:4];
            [enc setBuffer:sc->_priv[SC_3] offset:n_u atIndex:5];
            [enc setBuffer:sc->_priv[SC_12] offset:nb_f atIndex:6];
            [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:7];
            [enc setBuffer:sc->_priv[SC_15] offset:64u atIndex:8];
            [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:9];
            [enc setBuffer:sc->_priv[SC_5] offset:n_f atIndex:10];
            [enc setBuffer:sc->_priv[SC_5] offset:2u * n_f atIndex:11];
            [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:12];
            [enc setBuffer:sc->_priv[SC_12] offset:2u * nb_f atIndex:13];
            [enc setBuffer:sc->_priv[SC_12] offset:3u * nb_f atIndex:14];
            [enc setBuffer:st_buf offset:0u atIndex:15];
            [enc setBytes:&cp length:sizeof cp atIndex:16];
            [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_NR_STEP]];
            [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:1];
            [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:2];
            [enc setBuffer:sc->_priv[SC_12] offset:2u * nb_f atIndex:3];
            [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:4];
            bind_buf_or_dummy(enc, beta_out, dummy, 5);
            [enc setBuffer:sc->_priv[SC_10] offset:p_f atIndex:6];
            [enc setBuffer:sc->_priv[SC_10] offset:2u * p_f atIndex:7];
            bind_buf_or_dummy(enc, se_out, dummy, 8);
            [enc setBuffer:st_buf offset:0u atIndex:9];
            [enc setBytes:&cp length:sizeof cp atIndex:10];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            a_ls *= 0.5f;
        }
    }

    // 5. Final evaluation at converged beta (for SE, H0, exact final ll & C-index)
    cp.ls_step = 2u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_ETA_EMAX]];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
    bind_buf_or_dummy(enc, beta_out, dummy, 1);
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_12] offset:0u atIndex:3];
    [enc setBuffer:st_buf offset:0u atIndex:4];
    [enc setBytes:&cp length:sizeof cp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    // Clear done_flag before final s0/s1/weff/H pass for SE & H0.
    uint32_t saved_ls = 2u;
    cp.ls_step = 2u;
    uint32_t one_u = 1u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:offsetof(StatStatHost, done_flag) atIndex:0];
    [enc setBytes:&one_u length:sizeof one_u atIndex:1];
    [enc dispatchThreads:MTLSizeMake(1, 1, 1) threadsPerThreadgroup:MTLSizeMake(1, 1, 1)];

    cp.ls_step = 0u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_PREFIX_P1]];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_12] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_4] offset:n_f atIndex:3];
    [enc setBuffer:sc->_priv[SC_12] offset:nb_f atIndex:4];
    [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:5];
    [enc setBuffer:sc->_priv[SC_15] offset:64u atIndex:6];
    [enc setBuffer:st_buf offset:0u atIndex:7];
    [enc setBytes:&cp length:sizeof cp atIndex:8];
    [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_PREFIX_P2]];
    [enc setBuffer:sc->_priv[SC_12] offset:nb_f atIndex:0];
    [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_15] offset:64u atIndex:2];
    [enc setBuffer:st_buf offset:0u atIndex:3];
    [enc setBytes:&cp length:sizeof cp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_BLOCK_EVAL]];
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
    [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:1];
    [enc setBuffer:sc->_priv[SC_4] offset:n_f atIndex:2];
    [enc setBuffer:evs_buf offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_3] offset:n_u atIndex:5];
    [enc setBuffer:sc->_priv[SC_12] offset:nb_f atIndex:6];
    [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:7];
    [enc setBuffer:sc->_priv[SC_15] offset:64u atIndex:8];
    [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:9];
    [enc setBuffer:sc->_priv[SC_5] offset:n_f atIndex:10];
    [enc setBuffer:sc->_priv[SC_5] offset:2u * n_f atIndex:11];
    [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:12];
    [enc setBuffer:sc->_priv[SC_12] offset:2u * nb_f atIndex:13];
    [enc setBuffer:sc->_priv[SC_12] offset:3u * nb_f atIndex:14];
    [enc setBuffer:st_buf offset:0u atIndex:15];
    [enc setBytes:&cp length:sizeof cp atIndex:16];
    [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    if (se_out.buf != NULL || metrics_out.buf != NULL) {
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_SUFFIX_SCAN]];
        [enc setBuffer:sc->_priv[SC_12] offset:3u * nb_f atIndex:0];
        [enc setBuffer:st_buf offset:0u atIndex:1];
        [enc setBytes:&cp length:sizeof cp atIndex:2];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_SUFFIX_WEFF]];
        [enc setBuffer:sc->_priv[SC_4] offset:n_f atIndex:0];
        [enc setBuffer:evs_buf offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_3] offset:n_u atIndex:3];
        [enc setBuffer:sc->_priv[SC_5] offset:n_f atIndex:4];
        [enc setBuffer:sc->_priv[SC_5] offset:2u * n_f atIndex:5];
        [enc setBuffer:sc->_priv[SC_12] offset:3u * nb_f atIndex:6];
        [enc setBuffer:sc->_priv[SC_4] offset:2u * n_f atIndex:7];
        [enc setBuffer:sc->_priv[SC_4] offset:3u * n_f atIndex:8];
        [enc setBuffer:st_buf offset:0u atIndex:9];
        [enc setBytes:&cp length:sizeof cp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(nb_eff, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        uint32_t cox_tiles2 = div_up(p, 32u);
        uint32_t cox_tri2 = (cox_tiles2 * (cox_tiles2 + 1u)) / 2u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_WGRAM]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_4] offset:2u * n_f atIndex:1];
        [enc setBuffer:sc->_priv[SC_4] offset:3u * n_f atIndex:2];
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:4];
        [enc setBuffer:st_buf offset:0u atIndex:5];
        [enc setBytes:&cp length:sizeof cp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(cox_tri2, nb_eff, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        cp.ls_step = saved_ls;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_NR_STEP]];
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_12] offset:2u * nb_f atIndex:3];
        [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:4];
        bind_buf_or_dummy(enc, beta_out, dummy, 5);
        [enc setBuffer:sc->_priv[SC_10] offset:p_f atIndex:6];
        [enc setBuffer:sc->_priv[SC_10] offset:2u * p_f atIndex:7];
        bind_buf_or_dummy(enc, se_out, dummy, 8);
        [enc setBuffer:st_buf offset:0u atIndex:9];
        [enc setBytes:&cp length:sizeof cp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
    }

    if (h0_out.buf != NULL) {
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_H0_FIN]];
        bind_buf_or_dummy(enc, beta_out, dummy, 0);
        [enc setBuffer:sc->_priv[SC_10] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_15] offset:64u atIndex:2];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:3];
        [enc setBuffer:evs_buf offset:0u atIndex:4];
        [enc setBuffer:ord_buf offset:0u atIndex:5];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:6];
        [enc setBuffer:sc->_priv[SC_3] offset:n_u atIndex:7];
        bind_buf_or_dummy(enc, h0_out, dummy, 8);
        [enc setBuffer:st_buf offset:0u atIndex:9];
        [enc setBytes:&cp length:sizeof cp atIndex:10];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // 6. Parallel O(N log N) Harrell's C-index (Pass A: all pairs, Pass B: subtract same-blk event pairs)
    for (uint32_t mode = 0u; mode < 2u; mode++) {
        cp.ls_step = mode;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_CINDEX_INIT]];
        [enc setBuffer:sc->_priv[SC_4] offset:0u atIndex:0];
        [enc setBuffer:evs_buf offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_3] offset:2u * n_u atIndex:2];
        [enc setBuffer:sc->_priv[SC_13] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_14] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SC_15] offset:0u atIndex:5];
        [enc setBuffer:st_buf offset:0u atIndex:6];
        [enc setBytes:&cp length:sizeof cp atIndex:7];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(n < 128u ? n : 128u, 1, 1)];

        uint32_t pp = 0u;
        for (uint32_t w = 1u; w < n; w <<= 1, pp ^= 1u) {
            cp.radix_shift = w;
            size_t in_kf = pp == 0u ? 0u : n_f;
            size_t out_kf = pp == 0u ? n_f : 0u;
            size_t in_vu = pp == 0u ? 0u : n_u;
            size_t out_vu = pp == 0u ? n_u : 0u;
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_CINDEX_MERGE]];
            [enc setBuffer:sc->_priv[SC_13] offset:in_kf atIndex:0];
            [enc setBuffer:sc->_priv[SC_14] offset:in_vu atIndex:1];
            [enc setBuffer:sc->_priv[SC_13] offset:out_kf atIndex:2];
            [enc setBuffer:sc->_priv[SC_14] offset:out_vu atIndex:3];
            [enc setBuffer:sc->_priv[SC_15] offset:0u atIndex:4];
            [enc setBuffer:st_buf offset:0u atIndex:5];
            [enc setBytes:&cp length:sizeof cp atIndex:6];
            [enc dispatchThreads:MTLSizeMake(n, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(n < 128u ? n : 128u, 1, 1)];
        }
    }

    // 7. Summary
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_SUMMARY]];
    bind_buf_or_dummy(enc, beta_out, dummy, 0);
    [enc setBuffer:sc->_priv[SC_15] offset:0u atIndex:1];
    bind_buf_or_dummy(enc, metrics_out, dummy, 2);
    [enc setBuffer:st_buf offset:0u atIndex:3];
    bind_buf_or_dummy(enc, summary, dummy, 4);
    [enc setBytes:&cp length:sizeof cp atIndex:5];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_stat_cox_fit_f32_encode(
    bm_gpu_stat *ctx, void *cb_raw, bm_stat_buf X, bm_stat_buf time,
    bm_stat_buf event, bm_stat_buf beta_out, bm_stat_buf se_out,
    bm_stat_buf h0_out, bm_stat_buf metrics_out, bm_stat_buf summary,
    const bm_stat_cox_params *params)
{
    if (ctx == NULL || cb_raw == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = cox_validate_bufs(ctx, X, time, event, beta_out, se_out,
                                     h0_out, metrics_out, summary, params, NULL);
    if (st != BM_OK) return st;
    BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = cox_encode_core(ctx, cb, sc, X, time, event, beta_out, se_out, h0_out,
                         metrics_out, summary, params);
    if (st == BM_OK) {
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_stat_cox_fit_f32(bm_gpu_stat *ctx, bm_stat_buf X,
                                  bm_stat_buf time, bm_stat_buf event,
                                  bm_stat_buf beta_out, bm_stat_buf se_out,
                                  bm_stat_buf h0_out, bm_stat_buf metrics_out,
                                  const bm_stat_cox_params *params,
                                  bm_stat_info *info)
{
    int any_priv = 0;
    bm_status st = cox_validate_bufs(ctx, X, time, event, beta_out, se_out,
                                     h0_out, metrics_out,
                                     (bm_stat_buf){NULL, 0u}, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_STAT_CPU || ctx->mode == BM_STAT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t n = params->n, p = params->p;
    bm_stat_mode eff = ctx->mode;
    if (eff == BM_STAT_AUTO) {
        if (any_priv) eff = BM_STAT_GPU;
        else eff = ((uint64_t)n * p >= 131072ull) ? BM_STAT_HETERO : BM_STAT_CPU;
    }
    if (eff == BM_STAT_CPU) {
        return bm_cpu_stat_cox_fit_f32(
            shared_f32_ro(X), shared_f32_ro(time), shared_u32_ro(event),
            shared_f32_rw(beta_out), shared_f32_rw(se_out),
            shared_f32_rw(h0_out), shared_f32_rw(metrics_out), params, info);
    }

    // For Cox survival, check HETERO calibrator (which supports explicit split_override
    // via concurrent GPU+CPU wgram split, and falls back to 1-CB GPU when faster!).
    uint64_t skey = stat_shape_key(HOP_COX, n, p, (uint64_t)params->ties, 0u);
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t g_items = n;
    if (eff == BM_STAT_HETERO) {
        frac = hetero_choose_frac(ctx, HOP_COX, skey, 0.70, &is_probe, &has_ov);
        if (frac <= 0.0) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_stat_cox_fit_f32(
                shared_f32_ro(X), shared_f32_ro(time), shared_u32_ro(event),
                shared_f32_rw(beta_out), shared_f32_rw(se_out),
                shared_f32_rw(h0_out), shared_f32_rw(metrics_out), params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_COX, skey, 0u, n, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), 0.70);
            }
            return st;
        }
        if (frac < 1.0 && n > 1u) {
            g_items = (uint32_t)(frac * (double)n + 0.5);
            if (g_items < 1u) g_items = 1u;
            if (g_items >= n) g_items = n - 1u;
        }
    }

    if (eff == BM_STAT_GPU) {
        BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        uint64_t t0 = (eff == BM_STAT_HETERO && is_probe != 0) ? bm_cpu_now_ns() : 0ull;
        st = cox_encode_core(ctx, cb, sc, X, time, event, beta_out, se_out, h0_out,
                             metrics_out, (bm_stat_buf){NULL, 0u}, params);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        double gpu_ns = 0.0;
        st = wait_cb_shared(cb, sc, info != NULL ? &gpu_ns : NULL);
        StatStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];
        if (st != BM_OK) return st;
        bm_status dst = flags_to_status(hs.status_flags);
        if (dst != BM_OK) return dst;
        if (eff == BM_STAT_HETERO && is_probe != 0) {
            uint64_t t1 = bm_cpu_now_ns();
            hetero_record(ctx, HOP_COX, skey, n, 0u, (double)(t1 - t0), 0.0,
                          (double)(t1 - t0), 0.70);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = n;
            info->iterations = hs.max_iters;
            info->counts[0] = hs.counts[0];
            info->counts[1] = hs.counts[1];
            info->counts[2] = hs.counts[2];
            info->total_value = (double)hs.total;
            info->aux_value = (double)hs.aux;
            info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, p);
            info->output_peak = (double)hs.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }

    // Whole-machine concurrent BM_STAT_HETERO (supports c_items == 0 for fast GPU+host-Cholesky!):
    // GPU stat_cox_wgram [0, g_items) || CPU bm_stat_cpu_cox_wgram_range [g_items, n)
    const uint32_t c_items = n - g_items;
    const uint32_t cox_tiles = div_up(p, 32u);
    const uint32_t cox_tri = (cox_tiles * (cox_tiles + 1u)) / 2u;
    uint32_t nb = div_up(96u, cox_tri);
    if (nb > 48u) nb = 48u;
    uint32_t max_nb = div_up(g_items, 512u);
    if (nb > max_nb) nb = max_nb;
    const uint32_t nb_eff = nb < 1u ? 1u : nb;
    if (!pso_fits_sg32(lazy_cache_get(ctx), K_COX_WGRAM, 128u)) return BM_ERR_UNSUPPORTED;

    const size_t gp_bytes = ((size_t)nb_eff * p * sizeof(float) + 7u) & ~(size_t)7u;
    const size_t meta_bytes = ((size_t)n * 4u * sizeof(uint32_t) + 7u) & ~(size_t)7u;
    const size_t ee_bytes = ((size_t)n * 2u * sizeof(float) + 7u) & ~(size_t)7u;
    const size_t s0_bytes = (size_t)n * sizeof(double);
    const size_t hb_bytes = (size_t)p * p * 3u * sizeof(double);

    BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    stat_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(StatStatHost);
    need.sh[SH_HOST0] = (size_t)n * p * sizeof(float);             // Xc (zero-copy)
    need.sh[SH_HOST1] = (size_t)n * 2u * sizeof(float);            // weff, delta_s
    need.sh[SH_HOST2] = (size_t)nb_eff * p * p * sizeof(float);    // H_part
    need.sh[SH_HOST3] = gp_bytes + meta_bytes + ee_bytes + s0_bytes + hb_bytes;
    if (!sc_prepare(sc, ctx->dev, &need)) { [ctx->pool recycle:sc]; return BM_ERR_MEMORY; }

    float *Xc_sh = (float *)sc->_sh[SH_HOST0].contents;
    float *weff_sh = (float *)sc->_sh[SH_HOST1].contents;
    float *ds_sh = weff_sh + n;
    uint8_t *sh3 = (uint8_t *)sc->_sh[SH_HOST3].contents;
    uint32_t *meta = (uint32_t *)(sh3 + gp_bytes);
    float *ew_eta = (float *)(sh3 + gp_bytes + meta_bytes);
    double *S0_blk = (double *)(sh3 + gp_bytes + meta_bytes + ee_bytes);
    double *H_buf = (double *)(sh3 + gp_bytes + meta_bytes + ee_bytes + s0_bytes);
    uint32_t *orig_idx = meta, *ev_s = orig_idx + n, *blk_a = ev_s + n, *blk_b = blk_a + n;
    float *eta = ew_eta, *ew = eta + n;
    double *H_tot = H_buf, *H_cpu = H_tot + (size_t)p * p, *Hsub = H_cpu + (size_t)p * p;

    float xmean[BM_STAT_MAX_COX_P];
    uint32_t n_blocks = 0u, total_events = 0u;
    uint64_t wall_t0 = bm_cpu_now_ns();
    st = bm_stat_cpu_cox_prep(shared_f32_ro(X), shared_f32_ro(time),
                              shared_u32_ro(event), n, p, params->threads,
                              Xc_sh, orig_idx, ev_s, blk_a, blk_b, xmean,
                              &n_blocks, &total_events);
    if (st != BM_OK) {
        [ctx->pool recycle:sc];
        return st;
    }

    const uint32_t max_it = params->max_iters == 0u ? 25u : params->max_iters;
    const double tol = params->tol == 0.0f ? 1e-6 : (double)params->tol;
    const double lam = (double)params->l2_penalty;
    double beta[BM_STAT_MAX_COX_P], trial[BM_STAT_MAX_COX_P], step[BM_STAT_MAX_COX_P];
    double g_tot[BM_STAT_MAX_COX_P], g_cpu[BM_STAT_MAX_COX_P], inv_d[BM_STAT_MAX_COX_P];
    float beta_f[BM_STAT_MAX_COX_P], trial_f[BM_STAT_MAX_COX_P];
    memset(beta, 0, (size_t)p * sizeof(double));
    memset(beta_f, 0, (size_t)p * sizeof(float));

    double ll = 0.0, pen_ll = 0.0, emax = 0.0, max_score = 0.0;
    double gpu_acc_ns = 0.0, cpu_acc_ns = 0.0, gpu_hw_ns = 0.0;
    uint32_t it_used = 0u;
    int was_converged = 0;
    bm_status ret = bm_stat_cpu_cox_prefix_sub(
        Xc_sh, ev_s, blk_a, blk_b, n_blocks, n, p, params->ties, beta_f, 1,
        params->threads, eta, ew, weff_sh, ds_sh, S0_blk, &ll, &emax, Hsub);
    pen_ll = ll;

    for (uint32_t it = 0u; it <= max_it && ret == BM_OK; it++) {
        int is_final = (it == max_it || was_converged != 0);

        memset(sc->_sh[SH_STAT].contents, 0, sizeof(StatStatHost));
        StatCoxP cp;
        memset(&cp, 0, sizeof cp);
        cp.n = n; cp.i0 = 0u; cp.i1 = g_items; cp.p = p;
        cp.n_wblocks = nb_eff;

        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) { ret = BM_ERR_METAL; break; }
        id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
        if (enc == nil) { ret = BM_ERR_METAL; break; }
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_COX_WGRAM]];
        [enc setBuffer:sc->_sh[SH_HOST0] offset:0u atIndex:0];
        [enc setBuffer:sc->_sh[SH_HOST1] offset:0u atIndex:1];
        [enc setBuffer:sc->_sh[SH_HOST1] offset:(size_t)n * sizeof(float) atIndex:2];
        [enc setBuffer:sc->_sh[SH_HOST2] offset:0u atIndex:3];
        [enc setBuffer:sc->_sh[SH_HOST3] offset:0u atIndex:4];
        [enc setBuffer:sc->_sh[SH_STAT] offset:0u atIndex:5];
        [enc setBytes:&cp length:sizeof cp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(cox_tri, nb_eff, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
        [enc endEncoding];

        uint64_t tg0 = bm_cpu_now_ns();
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
        [cb commit];

        uint64_t tc0 = bm_cpu_now_ns();
        bm_status cst = BM_OK;
        if (c_items > 0u) {
            cst = bm_stat_cpu_cox_wgram_range(
                Xc_sh, weff_sh, ds_sh, g_items, n, p, params->threads, H_cpu, g_cpu);
        }
        uint64_t tc1 = bm_cpu_now_ns();
        if (c_items > 0u) cpu_acc_ns += (double)(tc1 - tc0);

        while (sc.doneEvent.signaledValue < sig) {
            if (bm_cpu_now_ns() - tg0 > STAT_GPU_SPIN_TIMEOUT_NS) {
                [cb waitUntilCompleted];
                break;
            }
            __asm__ volatile("yield");
        }
        uint64_t tg1 = bm_cpu_now_ns();
        double iter_hw = read_gpu_hw_ns(cb, is_probe, (double)(tg1 - tg0));
        gpu_acc_ns += iter_hw;
        if (info != NULL && cb.GPUEndTime > cb.GPUStartTime) gpu_hw_ns += (cb.GPUEndTime - cb.GPUStartTime) * 1e9;
        if (cb.status == MTLCommandBufferStatusError) { ret = BM_ERR_GPU; break; }
        if (cst != BM_OK) { ret = cst; break; }

        const float *Hp = (const float *)sc->_sh[SH_HOST2].contents;
        const float *gp_buf = (const float *)sc->_sh[SH_HOST3].contents;
        const size_t pp_stride = (size_t)p * p;
        max_score = 0.0;
        for (uint32_t j = 0u; j < p; j++) {
            double s = c_items > 0u ? g_cpu[j] : 0.0;
            for (uint32_t b = 0u; b < nb_eff; b++) s += (double)gp_buf[(size_t)b * p + j];
            g_tot[j] = s - lam * beta[j];
            if (fabs(g_tot[j]) > max_score) max_score = fabs(g_tot[j]);
        }
        float hrow[BM_STAT_MAX_COX_P];
        for (uint32_t u = 0u; u < p; u++) {
            uint32_t v = 0u;
            for (; v + 4u <= u + 1u; v += 4u) {
                float32x4_t acc = vdupq_n_f32(0.0f);
                for (uint32_t b = 0u; b < nb_eff; b++) {
                    acc = vaddq_f32(acc, vld1q_f32(Hp + (size_t)b * pp_stride + (size_t)u * p + v));
                }
                vst1q_f32(hrow + v, acc);
            }
            for (; v <= u; v++) {
                float s = 0.0f;
                for (uint32_t b = 0u; b < nb_eff; b++) s += Hp[(size_t)b * pp_stride + (size_t)u * p + v];
                hrow[v] = s;
            }
            for (uint32_t w = 0u; w <= u; w++) {
                double s = (double)hrow[w] +
                           (c_items > 0u ? H_cpu[(size_t)u * p + w] : 0.0) -
                           Hsub[(size_t)u * p + w];
                if (u == w) s += lam;
                H_tot[(size_t)u * p + w] = s;
                H_tot[(size_t)w * p + u] = s;
            }
        }
        double b2 = 0.0;
        for (uint32_t j = 0u; j < p; j++) b2 += beta[j] * beta[j];
        pen_ll = ll - 0.5 * lam * b2;

        if (!host_chol_factor_d(H_tot, p)) { ret = BM_ERR_RANGE; break; }
        if (is_final) break;

        host_chol_solve_d(H_tot, g_tot, step, p);
        double max_step = 0.0, max_b = 1.0;
        for (uint32_t j = 0u; j < p; j++) {
            if (!isfinite(step[j])) { ret = BM_ERR_NONFINITE; break; }
            if (fabs(step[j]) > max_step) max_step = fabs(step[j]);
            if (fabs(beta[j]) > max_b) max_b = fabs(beta[j]);
        }
        if (ret != BM_OK) break;

        // Speculative Newton (alpha = 1.0): compute full prefix+Hsub+weff in 1 pass!
        double tb2 = 0.0;
        for (uint32_t j = 0u; j < p; j++) {
            trial[j] = beta[j] + step[j];
            trial_f[j] = (float)trial[j];
            tb2 += trial[j] * trial[j];
        }
        double tll = 0.0, temax = 0.0;
        bm_status est = bm_stat_cpu_cox_prefix_sub(
            Xc_sh, ev_s, blk_a, blk_b, n_blocks, n, p, params->ties, trial_f,
            1, params->threads, eta, ew, weff_sh, ds_sh, S0_blk, &tll,
            &temax, Hsub);
        double alpha = 1.0;
        int accepted = 0;
        if (est == BM_OK) {
            double tpen = tll - 0.5 * lam * tb2;
            if (isfinite(tpen) && tpen >= pen_ll - 1e-6 * (1.0 + fabs(pen_ll))) {
                ll = tll; pen_ll = tpen; emax = temax;
                accepted = 1;
            }
        }
        if (!accepted) {
            alpha = 0.5;
            for (uint32_t ls = 1u; ls <= 16u; ls++) {
                tb2 = 0.0;
                for (uint32_t j = 0u; j < p; j++) {
                    trial[j] = beta[j] + alpha * step[j];
                    trial_f[j] = (float)trial[j];
                    tb2 += trial[j] * trial[j];
                }
                est = bm_stat_cpu_cox_prefix_sub(
                    Xc_sh, ev_s, blk_a, blk_b, n_blocks, n, p, params->ties,
                    trial_f, 0, params->threads, eta, ew, weff_sh, ds_sh,
                    S0_blk, &tll, &temax, Hsub);
                if (est == BM_OK) {
                    double tpen = tll - 0.5 * lam * tb2;
                    if (isfinite(tpen) && tpen >= pen_ll - 1e-6 * (1.0 + fabs(pen_ll))) {
                        ll = tll; pen_ll = tpen; emax = temax;
                        accepted = 1;
                        break;
                    }
                }
                alpha *= 0.5;
            }
            if (!accepted) {
                // Restore eta/S0_blk at previous accepted beta_f for H0/C-index
                (void)bm_stat_cpu_cox_prefix_sub(
                    Xc_sh, ev_s, blk_a, blk_b, n_blocks, n, p, params->ties,
                    beta_f, 0, params->threads, eta, ew, weff_sh, ds_sh,
                    S0_blk, &tll, &temax, Hsub);
                break;
            }
            // Populate weff_sh/ds_sh/Hsub at damped accepted beta
            ret = bm_stat_cpu_cox_prefix_sub(
                Xc_sh, ev_s, blk_a, blk_b, n_blocks, n, p, params->ties,
                trial_f, 1, params->threads, eta, ew, weff_sh, ds_sh, S0_blk,
                &ll, &emax, Hsub);
            if (ret != BM_OK) break;
        }
        for (uint32_t j = 0u; j < p; j++) {
            beta[j] = trial[j];
            beta_f[j] = (float)beta[j];
        }
        it_used = it + 1u;
        if (alpha * max_step <= tol * max_b && max_score <= tol * (double)n) {
            was_converged = 1;
        }
    }

    if (ret != BM_OK) {
        [ctx->pool recycle:sc];
        return ret;
    }

    float *bo = shared_f32_rw(beta_out);
    double pk = 0.0, ssq_sc = 0.0, ssq_ss = 0.0;
    for (uint32_t j = 0u; j < p; j++) {
        float bv = (float)beta[j];
        if (!isfinite(bv)) { [ctx->pool recycle:sc]; return BM_ERR_NONFINITE; }
        bo[j] = bv;
        double av = fabs((double)bv);
        if (av > pk) pk = av;
        if (av > 0.0) {
            if (av > ssq_sc) { double r = ssq_sc / av; ssq_ss = ssq_ss * r * r + 1.0; ssq_sc = av; }
            else { double r = av / ssq_sc; ssq_ss += r * r; }
        }
    }
    if (se_out.buf != NULL) {
        host_chol_inv_diag_d(H_tot, inv_d, p);
        float *seo = shared_f32_rw(se_out);
        for (uint32_t j = 0u; j < p; j++) seo[j] = (float)sqrt(inv_d[j] > 0.0 ? inv_d[j] : 0.0);
    }
    if (h0_out.buf != NULL) {
        double md = 0.0;
        for (uint32_t j = 0u; j < p; j++) md += (double)xmean[j] * beta[j];
        double shift = exp(-(emax + md));
        float *h0o = shared_f32_rw(h0_out);
        double h0_cum = 0.0;
        for (uint32_t mm = n_blocks; mm > 0u; mm--) {
            uint32_t m = mm - 1u;
            uint32_t a = blk_a[m], b = blk_b[m], dm = 0u;
            for (uint32_t i = a; i < b; i++) dm += ev_s[i];
            if (dm > 0u && S0_blk[m] > 0.0) h0_cum += ((double)dm / S0_blk[m]) * shift;
            for (uint32_t i = a; i < b; i++) h0o[orig_idx[i]] = (float)h0_cum;
        }
    }
    double cidx = 0.5;
    if (metrics_out.buf != NULL || info != NULL) {
        cidx = bm_stat_cpu_cox_cindex_sorted(ev_s, eta, n, blk_a, blk_b, n_blocks);
    }
    if (metrics_out.buf != NULL) {
        float *mo = shared_f32_rw(metrics_out);
        mo[0] = (float)ll;
        mo[1] = (float)cidx;
        mo[2] = (float)max_score;
        mo[3] = (float)it_used;
    }
    uint64_t wall_t1 = bm_cpu_now_ns();
    [ctx->pool recycle:sc];

    if (is_probe != 0) {
        hetero_record(ctx, HOP_COX, skey, g_items, c_items,
                      c_items == 0u ? (double)(wall_t1 - wall_t0) : gpu_acc_ns,
                      cpu_acc_ns, (double)(wall_t1 - wall_t0), 0.70);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = g_items;
        info->cpu_items = c_items;
        info->iterations = it_used;
        info->counts[0] = n;
        info->counts[1] = total_events;
        info->counts[2] = n_blocks;
        info->total_value = ll;
        info->aux_value = cidx;
        info->output_rms = merge_ssq_rms(0.0f, 0.0f, ssq_sc, ssq_ss, p);
        info->output_peak = pk;
        info->gpu_ns = gpu_hw_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Op 4: Spatial Kriging GLS & Empirical Variogram (_encode + sync)
// ---------------------------------------------------------------------------

static bm_status krig_validate_bufs(
    bm_gpu_stat *ctx, bm_stat_buf obs_coords, bm_stat_buf obs_values,
    bm_stat_buf query_coords, bm_stat_buf pred_out, bm_stat_buf var_out,
    bm_stat_buf vario_out, bm_stat_buf vario_cnt_out, bm_stat_buf summary,
    const bm_stat_kriging_params *params, int *any_priv_out)
{
    bm_status st = bm_stat_kriging_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || obs_coords.buf == NULL || obs_values.buf == NULL ||
        query_coords.buf == NULL || pred_out.buf == NULL || var_out.buf == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t n = params->n_obs, m = params->n_query, d = params->dim;
    const size_t oc_b = (size_t)n * d * sizeof(float);
    const size_t ov_b = (size_t)n * sizeof(float);
    const size_t qc_b = (size_t)m * d * sizeof(float);
    const size_t m_b = (size_t)m * sizeof(float);
    const size_t vb = (size_t)params->n_vario_bins;
    id<MTLDevice> dev = ctx->dev;

    id<MTLBuffer> boc = (__bridge id<MTLBuffer>)obs_coords.buf;
    id<MTLBuffer> bov = (__bridge id<MTLBuffer>)obs_values.buf;
    id<MTLBuffer> bqc = (__bridge id<MTLBuffer>)query_coords.buf;
    id<MTLBuffer> bpr = (__bridge id<MTLBuffer>)pred_out.buf;
    id<MTLBuffer> bvr = (__bridge id<MTLBuffer>)var_out.buf;
    id<MTLBuffer> bvo = (__bridge id<MTLBuffer>)vario_out.buf;
    id<MTLBuffer> bvc = (__bridge id<MTLBuffer>)vario_cnt_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, boc, obs_coords.off, oc_b) ||
        !check_range(dev, bov, obs_values.off, ov_b) ||
        !check_range(dev, bqc, query_coords.off, qc_b) ||
        !check_range(dev, bpr, pred_out.off, m_b) ||
        !check_range(dev, bvr, var_out.off, m_b)) {
        return BM_ERR_ARG;
    }
    if (vb > 0u) {
        if (bvo != nil && !check_range(dev, bvo, vario_out.off, vb * sizeof(float))) {
            return BM_ERR_ARG;
        }
        if (bvc != nil && !check_range(dev, bvc, vario_cnt_out.off, vb * sizeof(uint32_t))) {
            return BM_ERR_ARG;
        }
    }
    if (bsm != nil && !check_range(dev, bsm, summary.off, STAT_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const stat_mtl_range outs[] = {
        {bpr, pred_out.off, m_b},
        {bvr, var_out.off, m_b},
        {bvo, vario_out.off, (vb > 0u && bvo != nil) ? vb * sizeof(float) : 0u},
        {bvc, vario_cnt_out.off, (vb > 0u && bvc != nil) ? vb * sizeof(uint32_t) : 0u},
        {bsm, summary.off, bsm != nil ? STAT_SUM_BYTES : 0u},
    };
    const stat_mtl_range ins[] = {
        {boc, obs_coords.off, oc_b},
        {bov, obs_values.off, ov_b},
        {bqc, query_coords.off, qc_b},
    };
    if (check_mtl_overlaps(outs, 5u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(boc) || is_private_buf(bov) ||
                        is_private_buf(bqc) || is_private_buf(bpr) ||
                        is_private_buf(bvr) ||
                        (vb > 0u && (is_private_buf(bvo) || is_private_buf(bvc))) ||
                        is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status krig_encode_range(
    bm_gpu_stat *ctx, id<MTLCommandBuffer> cb, BmStatScratch *sc,
    bm_stat_buf obs_coords, bm_stat_buf obs_values, bm_stat_buf query_coords,
    bm_stat_buf pred_out, bm_stat_buf var_out, bm_stat_buf vario_out,
    bm_stat_buf vario_cnt_out, bm_stat_buf summary,
    const bm_stat_kriging_params *params, uint32_t q0, uint32_t q1,
    int prefactored, id<MTLBuffer> L_ext, id<MTLBuffer> alpha_ext,
    id<MTLBuffer> Vf_ext, id<MTLBuffer> gls_ext)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t n = params->n_obs, m_span = q1 - q0;
    const uint32_t tp = params->trend_order == 0u ? 1u : (params->dim + 1u);
    const uint32_t n_bins =
        (params->n_vario_bins > 0u &&
         (vario_out.buf != NULL || vario_cnt_out.buf != NULL))
            ? params->n_vario_bins
            : 0u;
    uint32_t mb_cap = (uint32_t)((128u * 1024u * 1024u) /
                                 ((size_t)n * 2u * sizeof(float)));
    if (mb_cap < 64u) mb_cap = 64u;
    if (mb_cap > 4096u) mb_cap = 4096u;
    if (mb_cap > m_span) mb_cap = m_span;

    if (!pso_fits(lazy_cache_get(ctx), K_ZERO_U32, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_KRIG_VALIDATE, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_KRIG_BUILD_K, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_KRIG_VARIO_FIN, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_KRIG_POTRF_64, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_KRIG_TRSM_64, 64u) ||
        !pso_fits_sg32(lazy_cache_get(ctx), K_KRIG_SYRK_64, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_KRIG_GLS_PREP, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_KRIG_TRSM_SMALL, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_KRIG_GLS_FINISH, 32u) ||
        !pso_fits(lazy_cache_get(ctx), K_KRIG_QUERY_COV, 256u) ||
        !pso_fits(lazy_cache_get(ctx), K_KRIG_QTRSM_DIAG, 64u) ||
        !pso_fits_sg32(lazy_cache_get(ctx), K_KRIG_QTRSM_GEMM, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_KRIG_QUERY_FIN, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_KRIG_SUMMARY, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    stat_need need;
    memset(&need, 0, sizeof need);
    if (!prefactored) {
        need.priv[SC_0] = (size_t)n * n * sizeof(float);         // L
        need.priv[SC_1] = (size_t)n * (tp + 1u) * sizeof(float); // FZ
        need.priv[SC_2] = (size_t)n * tp * sizeof(float);        // Vf
        need.priv[SC_3] = (size_t)n * sizeof(float);             // alpha_w
        need.priv[SC_4] = 20u * sizeof(float);                   // gls_buf
        if (n_bins > 0u) {
            need.priv[SC_5] = (size_t)n_bins * sizeof(float);    // vsum
            need.priv[SC_6] = (size_t)n_bins * sizeof(uint32_t); // vcnt
        }
    }
    need.priv[SC_7] = (size_t)n * mb_cap * sizeof(float);        // Ksq
    need.priv[SC_8] = (size_t)n * mb_cap * sizeof(float);        // A_mat
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(StatStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> L_buf = prefactored ? L_ext : sc->_priv[SC_0];
    id<MTLBuffer> alpha_buf = prefactored ? alpha_ext : sc->_priv[SC_3];
    id<MTLBuffer> Vf_buf = prefactored ? Vf_ext : sc->_priv[SC_2];
    id<MTLBuffer> gls_buf = prefactored ? gls_ext : sc->_priv[SC_4];

    uint32_t st_words = (uint32_t)(sizeof(StatStatHost) / 4u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&st_words length:sizeof st_words atIndex:1];
    [enc dispatchThreads:MTLSizeMake(st_words, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(st_words, 1, 1)];

    StatKrigP kp;
    memset(&kp, 0, sizeof kp);
    kp.n_obs = n; kp.n_query = params->n_query; kp.q0 = q0; kp.q1 = q1;
    kp.dim = params->dim; kp.model = (uint32_t)params->model;
    kp.trend_order = params->trend_order; kp.trend_p = tp;
    kp.n_bins = n_bins;
    kp.has_vario = (n_bins > 0u && vario_out.buf != NULL) ? 1u : 0u;
    kp.has_vcnt = (n_bins > 0u && vario_cnt_out.buf != NULL) ? 1u : 0u;
    kp.has_sum = summary.buf != NULL ? 1u : 0u;
    kp.sill = params->sill; kp.range = params->range; kp.nugget = params->nugget;
    kp.max_dist = params->vario_max_dist > 0.0f ? params->vario_max_dist
                                                : (2.0f * params->range);

    if (!prefactored) {
        if (n_bins > 0u) {
            [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:0];
            [enc setBytes:&n_bins length:sizeof n_bins atIndex:1];
            [enc dispatchThreads:MTLSizeMake(n_bins, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(n_bins < 64u ? n_bins : 64u, 1, 1)];
            [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:0];
            [enc setBytes:&n_bins length:sizeof n_bins atIndex:1];
            [enc dispatchThreads:MTLSizeMake(n_bins, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(n_bins < 64u ? n_bins : 64u, 1, 1)];
        }
        uint32_t vgrid = (n * params->dim > params->n_query * params->dim)
                             ? (n * params->dim)
                             : (params->n_query * params->dim);
        if (vgrid > 65536u) vgrid = 65536u;
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_VALIDATE]];
        bind_buf_or_dummy(enc, obs_coords, dummy, 0);
        bind_buf_or_dummy(enc, obs_values, dummy, 1);
        bind_buf_or_dummy(enc, query_coords, dummy, 2);
        [enc setBuffer:st_buf offset:0u atIndex:3];
        [enc setBytes:&kp length:sizeof kp atIndex:4];
        [enc dispatchThreads:MTLSizeMake(vgrid, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_BUILD_K]];
        bind_buf_or_dummy(enc, obs_coords, dummy, 0);
        bind_buf_or_dummy(enc, obs_values, dummy, 1);
        [enc setBuffer:L_buf offset:0u atIndex:2];
        [enc setBuffer:n_bins > 0u ? sc->_priv[SC_5] : dummy offset:0u atIndex:3];
        [enc setBuffer:n_bins > 0u ? sc->_priv[SC_6] : dummy offset:0u atIndex:4];
        [enc setBuffer:st_buf offset:0u atIndex:5];
        [enc setBytes:&kp length:sizeof kp atIndex:6];
        [enc dispatchThreads:MTLSizeMake(n, n, 1)
             threadsPerThreadgroup:MTLSizeMake(8, 8, 1)];

        if (n_bins > 0u) {
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_VARIO_FIN]];
            [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:1];
            bind_buf_or_dummy(enc, vario_out, dummy, 2);
            bind_buf_or_dummy(enc, vario_cnt_out, dummy, 3);
            [enc setBuffer:st_buf offset:0u atIndex:4];
            [enc setBytes:&kp length:sizeof kp atIndex:5];
            [enc dispatchThreads:MTLSizeMake(n_bins, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(n_bins < 64u ? n_bins : 64u, 1, 1)];
        }

        // Blocked NB=64 Cholesky K = L L^T
        for (uint32_t k0 = 0u; k0 < n; k0 += 64u) {
            kp.panel_k = k0;
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_POTRF_64]];
            [enc setBuffer:L_buf offset:0u atIndex:0];
            [enc setBuffer:st_buf offset:0u atIndex:1];
            [enc setBytes:&kp length:sizeof kp atIndex:2];
            [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            if (k0 + 64u < n) {
                uint32_t rem = n - (k0 + 64u);
                uint32_t nblk = div_up(rem, 64u);
                [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_TRSM_64]];
                [enc setBuffer:L_buf offset:0u atIndex:0];
                [enc setBuffer:st_buf offset:0u atIndex:1];
                [enc setBytes:&kp length:sizeof kp atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(nblk, 1, 1)
                    threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

                [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_SYRK_64]];
                [enc setBuffer:L_buf offset:0u atIndex:0];
                [enc setBuffer:st_buf offset:0u atIndex:1];
                [enc setBytes:&kp length:sizeof kp atIndex:2];
                [enc dispatchThreadgroups:MTLSizeMake(nblk, nblk, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }

        // GLS setup
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_GLS_PREP]];
        bind_buf_or_dummy(enc, obs_coords, dummy, 0);
        bind_buf_or_dummy(enc, obs_values, dummy, 1);
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:2];
        [enc setBuffer:st_buf offset:0u atIndex:3];
        [enc setBytes:&kp length:sizeof kp atIndex:4];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(n < 64u ? n : 64u, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_TRSM_SMALL]];
        [enc setBuffer:L_buf offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
        [enc setBuffer:st_buf offset:0u atIndex:2];
        [enc setBytes:&kp length:sizeof kp atIndex:3];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_GLS_FINISH]];
        [enc setBuffer:L_buf offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
        [enc setBuffer:Vf_buf offset:0u atIndex:2];
        [enc setBuffer:alpha_buf offset:0u atIndex:3];
        [enc setBuffer:gls_buf offset:0u atIndex:4];
        [enc setBuffer:st_buf offset:0u atIndex:5];
        [enc setBytes:&kp length:sizeof kp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];
    }

    // Chunked Query Evaluation (mb <= 1024, blocked NB=64 simdgroup_float8x8 TRSM)
    for (uint32_t qs = q0; qs < q1; qs += mb_cap) {
        uint32_t mb = (q1 - qs) < mb_cap ? (q1 - qs) : mb_cap;
        kp.q_chunk_off = qs;
        kp.mb_chunk = mb;

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_QUERY_COV]];
        bind_buf_or_dummy(enc, obs_coords, dummy, 0);
        bind_buf_or_dummy(enc, query_coords, dummy, 1);
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:3];
        [enc setBuffer:st_buf offset:0u atIndex:4];
        [enc setBytes:&kp length:sizeof kp atIndex:5];
        [enc dispatchThreads:MTLSizeMake(mb, n, 1)
             threadsPerThreadgroup:MTLSizeMake(16, 16, 1)];

        uint32_t mb_blks = div_up(mb, 64u);
        for (uint32_t k0 = 0u; k0 < n; k0 += 64u) {
            kp.panel_k = k0;
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_QTRSM_DIAG]];
            [enc setBuffer:L_buf offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:1];
            [enc setBuffer:st_buf offset:0u atIndex:2];
            [enc setBytes:&kp length:sizeof kp atIndex:3];
            [enc dispatchThreadgroups:MTLSizeMake(mb_blks, 1, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
            if (k0 + 64u < n) {
                uint32_t rem_blks = div_up(n - (k0 + 64u), 64u);
                [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_QTRSM_GEMM]];
                [enc setBuffer:L_buf offset:0u atIndex:0];
                [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:1];
                [enc setBuffer:st_buf offset:0u atIndex:2];
                [enc setBytes:&kp length:sizeof kp atIndex:3];
                [enc dispatchThreadgroups:MTLSizeMake(mb_blks, rem_blks, 1)
                    threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];
            }
        }

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_QUERY_FIN]];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:1];
        bind_buf_or_dummy(enc, query_coords, dummy, 2);
        [enc setBuffer:alpha_buf offset:0u atIndex:3];
        [enc setBuffer:Vf_buf offset:0u atIndex:4];
        [enc setBuffer:gls_buf offset:0u atIndex:5];
        bind_buf_or_dummy(enc, pred_out, dummy, 6);
        bind_buf_or_dummy(enc, var_out, dummy, 7);
        [enc setBuffer:st_buf offset:0u atIndex:8];
        [enc setBytes:&kp length:sizeof kp atIndex:9];
        [enc dispatchThreads:MTLSizeMake(mb, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(mb < 64u ? mb : 64u, 1, 1)];
    }

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_KRIG_SUMMARY]];
    bind_buf_or_dummy(enc, pred_out, dummy, 0);
    [enc setBuffer:gls_buf offset:0u atIndex:1];
    [enc setBuffer:st_buf offset:0u atIndex:2];
    bind_buf_or_dummy(enc, summary, dummy, 3);
    [enc setBytes:&kp length:sizeof kp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_stat_kriging_f32_encode(
    bm_gpu_stat *ctx, void *cb_raw, bm_stat_buf obs_coords,
    bm_stat_buf obs_values, bm_stat_buf query_coords, bm_stat_buf pred_out,
    bm_stat_buf var_out, bm_stat_buf vario_out, bm_stat_buf vario_cnt_out,
    bm_stat_buf summary, const bm_stat_kriging_params *params)
{
    if (ctx == NULL || cb_raw == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = krig_validate_bufs(ctx, obs_coords, obs_values, query_coords,
                                      pred_out, var_out, vario_out,
                                      vario_cnt_out, summary, params, NULL);
    if (st != BM_OK) return st;
    BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = krig_encode_range(ctx, cb, sc, obs_coords, obs_values, query_coords,
                           pred_out, var_out, vario_out, vario_cnt_out, summary,
                           params, 0u, params->n_query, 0, nil, nil, nil, nil);
    if (st == BM_OK) {
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_stat_kriging_f32(bm_gpu_stat *ctx, bm_stat_buf obs_coords,
                                  bm_stat_buf obs_values,
                                  bm_stat_buf query_coords,
                                  bm_stat_buf pred_out, bm_stat_buf var_out,
                                  bm_stat_buf vario_out,
                                  bm_stat_buf vario_cnt_out,
                                  const bm_stat_kriging_params *params,
                                  bm_stat_info *info)
{
    int any_priv = 0;
    bm_status st = krig_validate_bufs(
        ctx, obs_coords, obs_values, query_coords, pred_out, var_out, vario_out,
        vario_cnt_out, (bm_stat_buf){NULL, 0u}, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_STAT_CPU || ctx->mode == BM_STAT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t n = params->n_obs, m = params->n_query, d = params->dim;
    const uint32_t tp = params->trend_order == 0u ? 1u : (d + 1u);
    bm_stat_mode eff = ctx->mode;
    if (eff == BM_STAT_AUTO) {
        if (any_priv) eff = BM_STAT_GPU;
        else eff = ((uint64_t)n * n * m >= 50000000ull) ? BM_STAT_HETERO : BM_STAT_CPU;
    }
    if (eff == BM_STAT_CPU) {
        return bm_cpu_stat_kriging_f32(
            shared_f32_ro(obs_coords), shared_f32_ro(obs_values),
            shared_f32_ro(query_coords), shared_f32_rw(pred_out),
            shared_f32_rw(var_out), shared_f32_rw(vario_out),
            shared_u32_rw(vario_cnt_out), params, info);
    }

    uint64_t skey = stat_shape_key(HOP_KRIG, n, m, d, (uint64_t)params->model);
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t g_items = m;
    if (eff == BM_STAT_HETERO) {
        frac = hetero_choose_frac(ctx, HOP_KRIG, skey, 0.65, &is_probe, &has_ov);
        if (frac <= 0.0) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_stat_kriging_f32(
                shared_f32_ro(obs_coords), shared_f32_ro(obs_values),
                shared_f32_ro(query_coords), shared_f32_rw(pred_out),
                shared_f32_rw(var_out), shared_f32_rw(vario_out),
                shared_u32_rw(vario_cnt_out), params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_KRIG, skey, 0u, m, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), 0.65);
            }
            return st;
        }
        if (frac < 1.0) {
            const stat_out_stride outs[] = {
                {pred_out, sizeof(float)},
                {var_out, sizeof(float)},
            };
            g_items = choose_aligned_split_multi(m, frac, outs, 2u);
            if (g_items == 0u || g_items >= m) g_items = m;
        }
    }

    if (eff == BM_STAT_GPU || g_items == m) {
        BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        uint64_t t0 = (eff == BM_STAT_HETERO && is_probe != 0) ? bm_cpu_now_ns() : 0ull;
        st = krig_encode_range(ctx, cb, sc, obs_coords, obs_values,
                               query_coords, pred_out, var_out, vario_out,
                               vario_cnt_out, (bm_stat_buf){NULL, 0u}, params,
                               0u, m, 0, nil, nil, nil, nil);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        double gpu_ns = 0.0;
        st = wait_cb_shared(cb, sc, info != NULL ? &gpu_ns : NULL);
        StatStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];
        if (st != BM_OK) return st;
        bm_status dst = flags_to_status(hs.status_flags);
        if (dst != BM_OK) return dst;
        if (eff == BM_STAT_HETERO && is_probe != 0) {
            uint64_t t1 = bm_cpu_now_ns();
            hetero_record(ctx, HOP_KRIG, skey, m, 0u, (double)(t1 - t0), 0.0,
                          (double)(t1 - t0), 0.65);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = m;
            info->iterations = 1u;
            info->counts[0] = hs.counts[0];
            info->counts[1] = hs.counts[1];
            info->total_value = (double)hs.total;
            info->aux_value = (double)hs.aux;
            info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, m);
            info->output_peak = (double)hs.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }

    // Whole-machine BM_STAT_HETERO: factor K once into shared Metal buffers,
    // then run GPU queries [0, g_items) || CPU Dual-SME2 queries [g_items, m)!
    const float *oc = shared_f32_ro(obs_coords), *ov = shared_f32_ro(obs_values);
    const float *qc = shared_f32_ro(query_coords);
    for (size_t i = 0u; i < (size_t)n * d; i++) if (!isfinite(oc[i])) return BM_ERR_NONFINITE;
    for (uint32_t i = 0u; i < n; i++) if (!isfinite(ov[i])) return BM_ERR_NONFINITE;
    for (size_t i = 0u; i < (size_t)m * d; i++) if (!isfinite(qc[i])) return BM_ERR_NONFINITE;

    BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    stat_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(StatStatHost);
    need.sh[SH_HOST0] = (size_t)n * n * sizeof(float);  // L (shared zero-copy!)
    need.sh[SH_HOST1] = (size_t)n * sizeof(float);      // alpha_w
    need.sh[SH_HOST2] = (size_t)n * tp * sizeof(float); // Vf
    need.sh[SH_HOST3] = 20u * sizeof(float);            // gls_buf
    if (!sc_prepare(sc, ctx->dev, &need)) { [ctx->pool recycle:sc]; return BM_ERR_MEMORY; }

    uint64_t wall_t0 = bm_cpu_now_ns();
    float *L_sh = (float *)sc->_sh[SH_HOST0].contents;
    float *aw_sh = (float *)sc->_sh[SH_HOST1].contents;
    float *Vf_sh = (float *)sc->_sh[SH_HOST2].contents;
    float *gls_sh = (float *)sc->_sh[SH_HOST3].contents;
    double beta_gls[4] = {0}, Lf[16] = {0};

    st = bm_stat_cpu_kriging_setup(
        oc, ov, params, L_sh, aw_sh, Vf_sh, beta_gls, Lf,
        shared_f32_rw(vario_out), shared_u32_rw(vario_cnt_out));
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    for (uint32_t k = 0u; k < 4u; k++) gls_sh[k] = k < tp ? (float)beta_gls[k] : 0.0f;
    for (uint32_t k = 0u; k < 16u; k++) gls_sh[4u + k] = (float)Lf[k];

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
    st = krig_encode_range(ctx, cb, sc, obs_coords, obs_values, query_coords,
                           pred_out, var_out, vario_out, vario_cnt_out,
                           (bm_stat_buf){NULL, 0u}, params, 0u, g_items, 1,
                           sc->_sh[SH_HOST0], sc->_sh[SH_HOST1],
                           sc->_sh[SH_HOST2], sc->_sh[SH_HOST3]);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t tg0 = bm_cpu_now_ns();
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    // Concurrently run CPU Dual-SME2 queries [g_items, m)
    uint64_t tc0 = bm_cpu_now_ns();
    double c_sum = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    bm_status cst = bm_stat_cpu_kriging_query_range(
        oc, qc, L_sh, aw_sh, Vf_sh, beta_gls, Lf, shared_f32_rw(pred_out),
        shared_f32_rw(var_out), n, g_items, m, d, tp, params->model,
        (double)params->sill, (double)params->range, params->threads, &c_sum,
        &c_sc, &c_ss, &c_pk);
    uint64_t tc1 = bm_cpu_now_ns();

    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - tg0 > STAT_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    uint64_t wall_t1 = bm_cpu_now_ns();
    double gpu_hw = read_gpu_hw_ns(cb, is_probe, (double)(wall_t1 - tg0));
    double gpu_hw_ns = (info != NULL && cb.GPUEndTime > cb.GPUStartTime)
                           ? (cb.GPUEndTime - cb.GPUStartTime) * 1e9
                           : 0.0;
    StatStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];
    if (cb.status == MTLCommandBufferStatusError) return BM_ERR_GPU;
    st = merge_err(flags_to_status(hs.status_flags), cst);
    if (st != BM_OK) return st;

    const uint32_t c_items = m - g_items;
    if (is_probe != 0) {
        hetero_record(ctx, HOP_KRIG, skey, g_items, c_items,
                      gpu_hw, (double)(tc1 - tc0),
                      (double)(wall_t1 - wall_t0), 0.65);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = g_items;
        info->cpu_items = c_items;
        info->iterations = 1u;
        info->counts[0] = n;
        info->counts[1] = m;
        info->total_value = (double)hs.total + c_sum;
        info->aux_value = beta_gls[0];
        info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, m);
        info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        info->gpu_ns = gpu_hw_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Op 5: Batched Spectral Linear Mixed-Effects Model (REML / ML & BLUP)
// ---------------------------------------------------------------------------

static bm_status lmm_validate_bufs(
    bm_gpu_stat *ctx, bm_stat_buf UtX, bm_stat_buf UtY, bm_stat_buf eigvals,
    bm_stat_buf beta_out, bm_stat_buf h2_out, bm_stat_buf loglik_out,
    bm_stat_buf sigma2_out, bm_stat_buf se_out, bm_stat_buf lrt_out,
    bm_stat_buf pval_out, bm_stat_buf blup_out, bm_stat_buf summary,
    const bm_stat_lmm_params *params, int *any_priv_out)
{
    bm_status st = bm_stat_lmm_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || UtX.buf == NULL || UtY.buf == NULL ||
        eigvals.buf == NULL || beta_out.buf == NULL || h2_out.buf == NULL ||
        loglik_out.buf == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->batch, n = params->n, p = params->p;
    const size_t x_b = (size_t)n * p * sizeof(float);
    const size_t y_b = (size_t)B * n * sizeof(float);
    const size_t e_b = (size_t)n * sizeof(float);
    const size_t bp_b = (size_t)B * p * sizeof(float);
    const size_t b_b = (size_t)B * sizeof(float);
    id<MTLDevice> dev = ctx->dev;

    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)UtX.buf;
    id<MTLBuffer> bY = (__bridge id<MTLBuffer>)UtY.buf;
    id<MTLBuffer> bE = (__bridge id<MTLBuffer>)eigvals.buf;
    id<MTLBuffer> bbt = (__bridge id<MTLBuffer>)beta_out.buf;
    id<MTLBuffer> bh2 = (__bridge id<MTLBuffer>)h2_out.buf;
    id<MTLBuffer> bll = (__bridge id<MTLBuffer>)loglik_out.buf;
    id<MTLBuffer> bs2 = (__bridge id<MTLBuffer>)sigma2_out.buf;
    id<MTLBuffer> bse = (__bridge id<MTLBuffer>)se_out.buf;
    id<MTLBuffer> blr = (__bridge id<MTLBuffer>)lrt_out.buf;
    id<MTLBuffer> bpv = (__bridge id<MTLBuffer>)pval_out.buf;
    id<MTLBuffer> bbl = (__bridge id<MTLBuffer>)blup_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, bX, UtX.off, x_b) ||
        !check_range(dev, bY, UtY.off, y_b) ||
        !check_range(dev, bE, eigvals.off, e_b) ||
        !check_range(dev, bbt, beta_out.off, bp_b) ||
        !check_range(dev, bh2, h2_out.off, b_b) ||
        !check_range(dev, bll, loglik_out.off, b_b)) {
        return BM_ERR_ARG;
    }
    if (bs2 != nil && !check_range(dev, bs2, sigma2_out.off, b_b)) return BM_ERR_ARG;
    if (bse != nil && !check_range(dev, bse, se_out.off, bp_b)) return BM_ERR_ARG;
    if (blr != nil && !check_range(dev, blr, lrt_out.off, b_b)) return BM_ERR_ARG;
    if (bpv != nil && !check_range(dev, bpv, pval_out.off, b_b)) return BM_ERR_ARG;
    if (bbl != nil && !check_range(dev, bbl, blup_out.off, y_b)) return BM_ERR_ARG;
    if (bsm != nil && !check_range(dev, bsm, summary.off, STAT_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const stat_mtl_range outs[] = {
        {bbt, beta_out.off, bp_b},
        {bh2, h2_out.off, b_b},
        {bll, loglik_out.off, b_b},
        {bs2, sigma2_out.off, bs2 != nil ? b_b : 0u},
        {bse, se_out.off, bse != nil ? bp_b : 0u},
        {blr, lrt_out.off, blr != nil ? b_b : 0u},
        {bpv, pval_out.off, bpv != nil ? b_b : 0u},
        {bbl, blup_out.off, bbl != nil ? y_b : 0u},
        {bsm, summary.off, bsm != nil ? STAT_SUM_BYTES : 0u},
    };
    const stat_mtl_range ins[] = {
        {bX, UtX.off, x_b},
        {bY, UtY.off, y_b},
        {bE, eigvals.off, e_b},
    };
    if (check_mtl_overlaps(outs, 9u, ins, 3u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bX) || is_private_buf(bY) ||
                        is_private_buf(bE) || is_private_buf(bbt) ||
                        is_private_buf(bh2) || is_private_buf(bll) ||
                        is_private_buf(bs2) || is_private_buf(bse) ||
                        is_private_buf(blr) || is_private_buf(bpv) ||
                        is_private_buf(bbl) || is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status lmm_encode_range(
    bm_gpu_stat *ctx, id<MTLCommandBuffer> cb, BmStatScratch *sc,
    bm_stat_buf UtX, bm_stat_buf UtY, bm_stat_buf eigvals, bm_stat_buf beta_out,
    bm_stat_buf h2_out, bm_stat_buf loglik_out, bm_stat_buf sigma2_out,
    bm_stat_buf se_out, bm_stat_buf lrt_out, bm_stat_buf pval_out,
    bm_stat_buf blup_out, bm_stat_buf summary, const bm_stat_lmm_params *params,
    uint32_t b0, uint32_t b1)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t n = params->n, p = params->p, nb = b1 - b0;
    const uint32_t G = params->grid_size == 0u ? 32u : params->grid_size;
    const uint32_t bi = params->brent_iters == 0u ? 16u : params->brent_iters;
    const int use_sram = (n <= 4096u && p <= 16u);
    const int tk = use_sram ? K_LMM_SRAM_16 : K_LMM_GENERAL;

    if (!pso_fits(lazy_cache_get(ctx), K_ZERO_U32, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_LMM_VALIDATE, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_LMM_GRID_PREP, 64u) ||
        !pso_fits_sg32(lazy_cache_get(ctx), tk, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_LMM_SUMMARY, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    stat_need need;
    memset(&need, 0, sizeof need);
    need.priv[SC_0] = (size_t)G * n * sizeof(float);     // W_grid
    need.priv[SC_1] = (size_t)G * p * n * sizeof(float); // Q_grid
    need.priv[SC_2] = (size_t)(G + 1u) * sizeof(float);  // ld_buf
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(StatStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];

    uint32_t st_words = (uint32_t)(sizeof(StatStatHost) / 4u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&st_words length:sizeof st_words atIndex:1];
    [enc dispatchThreads:MTLSizeMake(st_words, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(st_words, 1, 1)];

    StatLmmP lp;
    memset(&lp, 0, sizeof lp);
    lp.batch = params->batch; lp.b0 = b0; lp.b1 = b1; lp.n = n; lp.p = p;
    lp.criterion = (uint32_t)params->criterion;
    lp.G = G; lp.brent_iters = bi;
    lp.has_s2 = sigma2_out.buf != NULL ? 1u : 0u;
    lp.has_se = se_out.buf != NULL ? 1u : 0u;
    lp.has_lrt = lrt_out.buf != NULL ? 1u : 0u;
    lp.has_pval = pval_out.buf != NULL ? 1u : 0u;
    lp.has_blup = blup_out.buf != NULL ? 1u : 0u;
    lp.has_sum = summary.buf != NULL ? 1u : 0u;
    lp.h2_min = params->h2_min; lp.h2_max = params->h2_max;

    uint64_t v_el = (uint64_t)nb * n;
    uint32_t vgrid = v_el > 65536ull ? 65536u : (uint32_t)v_el;
    if (vgrid < n) vgrid = n < 65536u ? n : 65536u;
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_LMM_VALIDATE]];
    bind_buf_or_dummy(enc, UtX, dummy, 0);
    bind_buf_or_dummy(enc, UtY, dummy, 1);
    bind_buf_or_dummy(enc, eigvals, dummy, 2);
    [enc setBuffer:st_buf offset:0u atIndex:3];
    [enc setBytes:&lp length:sizeof lp atIndex:4];
    [enc dispatchThreads:MTLSizeMake(vgrid, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_LMM_GRID_PREP]];
    bind_buf_or_dummy(enc, UtX, dummy, 0);
    bind_buf_or_dummy(enc, eigvals, dummy, 1);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:4];
    [enc setBuffer:st_buf offset:0u atIndex:5];
    [enc setBytes:&lp length:sizeof lp atIndex:6];
    [enc dispatchThreadgroups:MTLSizeMake(G + 1u, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[tk]];
    bind_buf_or_dummy(enc, UtX, dummy, 0);
    bind_buf_or_dummy(enc, UtY, dummy, 1);
    bind_buf_or_dummy(enc, eigvals, dummy, 2);
    [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:3];
    [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:4];
    [enc setBuffer:sc->_priv[SC_2] offset:0u atIndex:5];
    bind_buf_or_dummy(enc, beta_out, dummy, 6);
    bind_buf_or_dummy(enc, h2_out, dummy, 7);
    bind_buf_or_dummy(enc, loglik_out, dummy, 8);
    bind_buf_or_dummy(enc, sigma2_out, dummy, 9);
    bind_buf_or_dummy(enc, se_out, dummy, 10);
    bind_buf_or_dummy(enc, lrt_out, dummy, 11);
    bind_buf_or_dummy(enc, pval_out, dummy, 12);
    bind_buf_or_dummy(enc, blup_out, dummy, 13);
    [enc setBuffer:st_buf offset:0u atIndex:14];
    [enc setBytes:&lp length:sizeof lp atIndex:15];
    [enc dispatchThreadgroups:MTLSizeMake(nb, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_LMM_SUMMARY]];
    bind_buf_or_dummy(enc, loglik_out, dummy, 0);
    [enc setBuffer:st_buf offset:0u atIndex:1];
    bind_buf_or_dummy(enc, summary, dummy, 2);
    [enc setBytes:&lp length:sizeof lp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_stat_lmm_reml_f32_encode(
    bm_gpu_stat *ctx, void *cb_raw, bm_stat_buf UtX, bm_stat_buf UtY,
    bm_stat_buf eigvals, bm_stat_buf beta_out, bm_stat_buf h2_out,
    bm_stat_buf loglik_out, bm_stat_buf sigma2_out, bm_stat_buf se_out,
    bm_stat_buf lrt_out, bm_stat_buf pval_out, bm_stat_buf blup_out,
    bm_stat_buf summary, const bm_stat_lmm_params *params)
{
    if (ctx == NULL || cb_raw == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = lmm_validate_bufs(
        ctx, UtX, UtY, eigvals, beta_out, h2_out, loglik_out, sigma2_out,
        se_out, lrt_out, pval_out, blup_out, summary, params, NULL);
    if (st != BM_OK) return st;
    BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = lmm_encode_range(ctx, cb, sc, UtX, UtY, eigvals, beta_out, h2_out,
                          loglik_out, sigma2_out, se_out, lrt_out, pval_out,
                          blup_out, summary, params, 0u, params->batch);
    if (st == BM_OK) {
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_stat_lmm_reml_f32(bm_gpu_stat *ctx, bm_stat_buf UtX,
                                   bm_stat_buf UtY, bm_stat_buf eigvals,
                                   bm_stat_buf beta_out, bm_stat_buf h2_out,
                                   bm_stat_buf loglik_out,
                                   bm_stat_buf sigma2_out, bm_stat_buf se_out,
                                   bm_stat_buf lrt_out, bm_stat_buf pval_out,
                                   bm_stat_buf blup_out,
                                   const bm_stat_lmm_params *params,
                                   bm_stat_info *info)
{
    int any_priv = 0;
    bm_status st = lmm_validate_bufs(
        ctx, UtX, UtY, eigvals, beta_out, h2_out, loglik_out, sigma2_out,
        se_out, lrt_out, pval_out, blup_out, (bm_stat_buf){NULL, 0u}, params,
        &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_STAT_CPU || ctx->mode == BM_STAT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t B = params->batch, n = params->n, p = params->p;
    bm_stat_mode eff = ctx->mode;
    if (eff == BM_STAT_AUTO) {
        if (any_priv) eff = BM_STAT_GPU;
        else eff = ((uint64_t)B * n >= 65536ull) ? BM_STAT_HETERO : BM_STAT_CPU;
    }
    if (eff == BM_STAT_CPU) {
        return bm_cpu_stat_lmm_reml_f32(
            shared_f32_ro(UtX), shared_f32_ro(UtY), shared_f32_ro(eigvals),
            shared_f32_rw(beta_out), shared_f32_rw(h2_out),
            shared_f32_rw(loglik_out), shared_f32_rw(sigma2_out),
            shared_f32_rw(se_out), shared_f32_rw(lrt_out),
            shared_f32_rw(pval_out), shared_f32_rw(blup_out), params, info);
    }

    uint64_t skey = stat_shape_key(HOP_LMM, B, n, p, (uint64_t)params->criterion);
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t g_items = B;
    if (eff == BM_STAT_HETERO) {
        frac = hetero_choose_frac(ctx, HOP_LMM, skey, 0.78, &is_probe, &has_ov);
        if (frac <= 0.0) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_stat_lmm_reml_f32(
                shared_f32_ro(UtX), shared_f32_ro(UtY), shared_f32_ro(eigvals),
                shared_f32_rw(beta_out), shared_f32_rw(h2_out),
                shared_f32_rw(loglik_out), shared_f32_rw(sigma2_out),
                shared_f32_rw(se_out), shared_f32_rw(lrt_out),
                shared_f32_rw(pval_out), shared_f32_rw(blup_out), params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_LMM, skey, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), 0.78);
            }
            return st;
        }
        if (frac < 1.0) {
            const stat_out_stride outs[] = {
                {beta_out, (uint64_t)p * sizeof(float)},
                {h2_out, sizeof(float)},
                {loglik_out, sizeof(float)},
                {sigma2_out, sigma2_out.buf != NULL ? sizeof(float) : 0u},
                {se_out, se_out.buf != NULL ? (uint64_t)p * sizeof(float) : 0u},
                {lrt_out, lrt_out.buf != NULL ? sizeof(float) : 0u},
                {pval_out, pval_out.buf != NULL ? sizeof(float) : 0u},
                {blup_out, blup_out.buf != NULL ? (uint64_t)n * sizeof(float) : 0u},
            };
            g_items = choose_aligned_split_multi(B, frac, outs, 8u);
            if (g_items == 0u || g_items >= B) g_items = B;
        }
    }

    if (eff == BM_STAT_GPU || g_items == B) {
        BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        uint64_t t0 = (eff == BM_STAT_HETERO && is_probe != 0) ? bm_cpu_now_ns() : 0ull;
        st = lmm_encode_range(ctx, cb, sc, UtX, UtY, eigvals, beta_out, h2_out,
                              loglik_out, sigma2_out, se_out, lrt_out, pval_out,
                              blup_out, (bm_stat_buf){NULL, 0u}, params, 0u, B);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        double gpu_ns = 0.0;
        st = wait_cb_shared(cb, sc, info != NULL ? &gpu_ns : NULL);
        StatStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];
        if (st != BM_OK) return st;
        bm_status dst = flags_to_status(hs.status_flags);
        if (dst != BM_OK) return dst;
        if (eff == BM_STAT_HETERO && is_probe != 0) {
            uint64_t t1 = bm_cpu_now_ns();
            hetero_record(ctx, HOP_LMM, skey, B, 0u, (double)(t1 - t0), 0.0,
                          (double)(t1 - t0), 0.78);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = B;
            info->iterations = hs.max_iters;
            info->counts[0] = hs.counts[0];
            info->counts[1] = hs.counts[1];
            info->counts[2] = hs.counts[2];
            info->total_value = (double)hs.total;
            info->aux_value = (double)hs.aux;
            info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, B);
            info->output_peak = (double)hs.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }

    // Whole-machine concurrent BM_STAT_HETERO: GPU [0, g_items) || CPU [g_items, B)
    // Validate tiny UtX & eigvals here; UtY[0..g_items) & UtY[g_items..B) validate concurrently!
    const float *Xp = shared_f32_ro(UtX), *Yp = shared_f32_ro(UtY);
    const float *Ep = shared_f32_ro(eigvals);
    uint32_t vfl = 0u;
    for (size_t i = 0u; i < (size_t)n * p; i++) if (!isfinite(Xp[i])) { vfl |= STAT_ST_NONFINITE; break; }
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(Ep[i])) vfl |= STAT_ST_NONFINITE;
        else if (Ep[i] < 0.0f) vfl |= STAT_ST_RANGE;
    }
    if ((vfl & STAT_ST_NONFINITE) != 0u) return BM_ERR_NONFINITE;
    if (vfl != 0u) {
        // Check UtY for NONFINITE > RANGE before returning BM_ERR_RANGE
        for (size_t i = 0u; i < (size_t)B * n; i++) if (!isfinite(Yp[i])) return BM_ERR_NONFINITE;
        return BM_ERR_RANGE;
    }

    BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
    st = lmm_encode_range(ctx, cb, sc, UtX, UtY, eigvals, beta_out, h2_out,
                          loglik_out, sigma2_out, se_out, lrt_out, pval_out,
                          blup_out, (bm_stat_buf){NULL, 0u}, params, 0u,
                          g_items);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t wall_t0 = bm_cpu_now_ns();
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    uint64_t tc0 = bm_cpu_now_ns();
    double c_sum = 0.0, c_sc = 0.0, c_ss = 0.0, c_pk = 0.0;
    bm_status cst = bm_stat_cpu_lmm_range(
        Xp, Yp, Ep, shared_f32_rw(beta_out), shared_f32_rw(h2_out),
        shared_f32_rw(loglik_out), shared_f32_rw(sigma2_out),
        shared_f32_rw(se_out), shared_f32_rw(lrt_out), shared_f32_rw(pval_out),
        shared_f32_rw(blup_out), params, g_items, B, &c_sum, &c_sc, &c_ss,
        &c_pk);
    uint64_t tc1 = bm_cpu_now_ns();

    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - wall_t0 > STAT_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    uint64_t wall_t1 = bm_cpu_now_ns();
    double gpu_hw = read_gpu_hw_ns(cb, is_probe, (double)(wall_t1 - wall_t0));
    double gpu_hw_ns = (info != NULL && cb.GPUEndTime > cb.GPUStartTime)
                           ? (cb.GPUEndTime - cb.GPUStartTime) * 1e9
                           : 0.0;
    StatStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];
    if (cb.status == MTLCommandBufferStatusError) return BM_ERR_GPU;
    st = merge_err(flags_to_status(hs.status_flags), cst);
    if (st != BM_OK) return st;

    const uint32_t c_items = B - g_items;
    if (is_probe != 0) {
        hetero_record(ctx, HOP_LMM, skey, g_items, c_items,
                      gpu_hw, (double)(tc1 - tc0),
                      (double)(wall_t1 - wall_t0), 0.78);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = g_items;
        info->cpu_items = c_items;
        info->iterations = hs.max_iters;
        info->counts[0] = B;
        info->counts[1] = n;
        info->counts[2] = p;
        info->total_value = (double)hs.total + c_sum;
        info->aux_value = (double)hs.aux > c_pk ? (double)hs.aux : c_pk;
        info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, c_sc, c_ss, B);
        info->output_peak = (double)hs.peak > c_pk ? (double)hs.peak : c_pk;
        info->gpu_ns = gpu_hw_ns;
    }
    return BM_OK;
}

// ---------------------------------------------------------------------------
// Op 6: Bit-Identical Parallel Wild Bootstrap & Westfall-Young Max-T
// ---------------------------------------------------------------------------

static bm_status boot_validate_bufs(
    bm_gpu_stat *ctx, bm_stat_buf X, bm_stat_buf y, bm_stat_buf beta_boot_out,
    bm_stat_buf beta_hat_out, bm_stat_buf cov_out, bm_stat_buf ci_lo_out,
    bm_stat_buf ci_hi_out, bm_stat_buf pval_wy_out, bm_stat_buf summary,
    const bm_stat_bootstrap_params *params, int *any_priv_out)
{
    bm_status st = bm_stat_bootstrap_params_check(params);
    if (st != BM_OK) return st;
    if (ctx == NULL || X.buf == NULL || y.buf == NULL ||
        beta_boot_out.buf == NULL) {
        return BM_ERR_ARG;
    }
    const uint32_t B = params->n_boot, n = params->n, p = params->p;
    const size_t x_b = (size_t)n * p * sizeof(float);
    const size_t y_b = (size_t)n * sizeof(float);
    const size_t bb_b = (size_t)B * p * sizeof(float);
    const size_t p_b = (size_t)p * sizeof(float);
    const size_t pp_b = (size_t)p * p * sizeof(float);
    id<MTLDevice> dev = ctx->dev;

    id<MTLBuffer> bX = (__bridge id<MTLBuffer>)X.buf;
    id<MTLBuffer> by = (__bridge id<MTLBuffer>)y.buf;
    id<MTLBuffer> bbb = (__bridge id<MTLBuffer>)beta_boot_out.buf;
    id<MTLBuffer> bbh = (__bridge id<MTLBuffer>)beta_hat_out.buf;
    id<MTLBuffer> bcv = (__bridge id<MTLBuffer>)cov_out.buf;
    id<MTLBuffer> bcl = (__bridge id<MTLBuffer>)ci_lo_out.buf;
    id<MTLBuffer> bch = (__bridge id<MTLBuffer>)ci_hi_out.buf;
    id<MTLBuffer> bpw = (__bridge id<MTLBuffer>)pval_wy_out.buf;
    id<MTLBuffer> bsm = (__bridge id<MTLBuffer>)summary.buf;

    if (!check_range(dev, bX, X.off, x_b) || !check_range(dev, by, y.off, y_b) ||
        !check_range(dev, bbb, beta_boot_out.off, bb_b)) {
        return BM_ERR_ARG;
    }
    if (bbh != nil && !check_range(dev, bbh, beta_hat_out.off, p_b)) return BM_ERR_ARG;
    if (bcv != nil && !check_range(dev, bcv, cov_out.off, pp_b)) return BM_ERR_ARG;
    if (bcl != nil && !check_range(dev, bcl, ci_lo_out.off, p_b)) return BM_ERR_ARG;
    if (bch != nil && !check_range(dev, bch, ci_hi_out.off, p_b)) return BM_ERR_ARG;
    if (bpw != nil && !check_range(dev, bpw, pval_wy_out.off, p_b)) return BM_ERR_ARG;
    if (bsm != nil && !check_range(dev, bsm, summary.off, STAT_SUM_BYTES)) {
        return BM_ERR_ARG;
    }

    const stat_mtl_range outs[] = {
        {bbb, beta_boot_out.off, bb_b},
        {bbh, beta_hat_out.off, bbh != nil ? p_b : 0u},
        {bcv, cov_out.off, bcv != nil ? pp_b : 0u},
        {bcl, ci_lo_out.off, bcl != nil ? p_b : 0u},
        {bch, ci_hi_out.off, bch != nil ? p_b : 0u},
        {bpw, pval_wy_out.off, bpw != nil ? p_b : 0u},
        {bsm, summary.off, bsm != nil ? STAT_SUM_BYTES : 0u},
    };
    const stat_mtl_range ins[] = {
        {bX, X.off, x_b},
        {by, y.off, y_b},
    };
    if (check_mtl_overlaps(outs, 7u, ins, 2u)) return BM_ERR_ARG;
    if (any_priv_out != NULL) {
        *any_priv_out = is_private_buf(bX) || is_private_buf(by) ||
                        is_private_buf(bbb) || is_private_buf(bbh) ||
                        is_private_buf(bcv) || is_private_buf(bcl) ||
                        is_private_buf(bch) || is_private_buf(bpw) ||
                        is_private_buf(bsm);
    }
    return BM_OK;
}

static bm_status boot_encode_core(
    bm_gpu_stat *ctx, id<MTLCommandBuffer> cb, BmStatScratch *sc, bm_stat_buf X,
    bm_stat_buf y, bm_stat_buf beta_boot_out, bm_stat_buf beta_hat_out,
    bm_stat_buf cov_out, bm_stat_buf ci_lo_out, bm_stat_buf ci_hi_out,
    bm_stat_buf pval_wy_out, bm_stat_buf summary,
    const bm_stat_bootstrap_params *params, uint32_t b0, uint32_t b1,
    int prepped, id<MTLBuffer> A_ext, id<MTLBuffer> bhat_ext, int run_post)
{
    if (ctx != NULL && lazy_cache_get(ctx) == NULL) return BM_ERR_METAL;
    const uint32_t B = params->n_boot, n = params->n, p = params->p;
    const uint32_t nb = b1 - b0;
    const int need_ci = run_post && (ci_lo_out.buf != NULL || ci_hi_out.buf != NULL);
    const int need_cw = run_post && (cov_out.buf != NULL || pval_wy_out.buf != NULL);

    const uint32_t post_nb = div_up(B, 128u) < 64u ? div_up(B, 128u) : 64u;
    const uint32_t post_nb_eff = post_nb < 1u ? 1u : post_nb;

    if (!pso_fits(lazy_cache_get(ctx), K_ZERO_U32, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_BOOT_PREP_GRAM, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_BOOT_PREP_SOLVE, 32u) ||
        !pso_fits(lazy_cache_get(ctx), K_BOOT_PREP_A, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_BOOT_PREP_SE, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_BOOT_RUN, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_BOOT_POST_MEAN_WY, 128u) ||
        !pso_fits(lazy_cache_get(ctx), K_BOOT_POST_MEAN_FIN, 128u) ||
        !pso_fits_sg32(lazy_cache_get(ctx), K_BOOT_POST_COV, 64u) ||
        !pso_fits(lazy_cache_get(ctx), K_BOOT_POST_CI, 256u) ||
        !pso_fits(lazy_cache_get(ctx), K_BOOT_SUMMARY, 256u)) {
        return BM_ERR_UNSUPPORTED;
    }

    stat_need need;
    memset(&need, 0, sizeof need);
    if (!prepped) {
        need.priv[SC_0] = (size_t)p * p * sizeof(float); // G
        need.priv[SC_1] = (size_t)p * sizeof(float);     // rhs
        need.priv[SC_2] = (size_t)p * sizeof(float);     // beta_hat
        need.priv[SC_3] = (size_t)p * p * sizeof(float); // Ginv
        need.priv[SC_4] = (size_t)n * p * sizeof(float); // A
        need.priv[SC_5] = (size_t)p * sizeof(float);     // se_hc0
    }
    if (need_ci) {
        need.priv[SC_6] = (size_t)p * B * sizeof(float); // tmp_a
        need.priv[SC_7] = (size_t)p * B * sizeof(float); // tmp_b
    }
    if (need_cw) {
        need.priv[SC_8] = (size_t)post_nb_eff * p * sizeof(float); // mean_part
        need.priv[SC_9] = (size_t)p * sizeof(uint32_t);            // wy_cnt
        need.priv[SC_10] = (size_t)p * sizeof(float);              // mean_vec
    }
    need.priv[SC_DUMMY] = 64u;
    need.sh[SH_STAT] = sizeof(StatStatHost);
    if (!sc_prepare(sc, ctx->dev, &need)) return BM_ERR_MEMORY;

    id<MTLComputeCommandEncoder> enc = [cb computeCommandEncoder];
    if (enc == nil) return BM_ERR_METAL;
    id<MTLBuffer> dummy = sc->_priv[SC_DUMMY];
    id<MTLBuffer> st_buf = sc->_sh[SH_STAT];
    id<MTLBuffer> A_buf = prepped ? A_ext : sc->_priv[SC_4];
    id<MTLBuffer> bhat_buf = prepped ? bhat_ext : sc->_priv[SC_2];

    uint32_t st_words = (uint32_t)(sizeof(StatStatHost) / 4u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
    [enc setBuffer:st_buf offset:0u atIndex:0];
    [enc setBytes:&st_words length:sizeof st_words atIndex:1];
    [enc dispatchThreads:MTLSizeMake(st_words, 1, 1)
         threadsPerThreadgroup:MTLSizeMake(st_words, 1, 1)];

    StatBootP bp;
    memset(&bp, 0, sizeof bp);
    bp.B = B; bp.b0 = b0; bp.b1 = b1; bp.n = n; bp.p = p;
    bp.kind = (uint32_t)params->kind;
    bp.seed_lo = (uint32_t)params->seed;
    bp.seed_hi = (uint32_t)(params->seed >> 32);
    bp.stream_lo = (uint32_t)params->stream;
    bp.stream_hi = (uint32_t)(params->stream >> 32);
    bp.has_bhat = beta_hat_out.buf != NULL ? 1u : 0u;
    bp.has_cov = cov_out.buf != NULL ? 1u : 0u;
    bp.has_cilo = ci_lo_out.buf != NULL ? 1u : 0u;
    bp.has_cihi = ci_hi_out.buf != NULL ? 1u : 0u;
    bp.has_pwy = pval_wy_out.buf != NULL ? 1u : 0u;
    bp.has_sum = summary.buf != NULL ? 1u : 0u;
    bp.l2_penalty = params->l2_penalty;
    bp.ci_alpha = params->ci_alpha == 0.0f ? 0.05f : params->ci_alpha;
    bp.pad0 = post_nb_eff;

    if (!prepped) {
        uint32_t g_thr = n > (p * p) ? n : (p * p);
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_BOOT_PREP_GRAM]];
        bind_buf_or_dummy(enc, X, dummy, 0);
        bind_buf_or_dummy(enc, y, dummy, 1);
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:3];
        [enc setBuffer:st_buf offset:0u atIndex:4];
        [enc setBytes:&bp length:sizeof bp atIndex:5];
        [enc dispatchThreads:MTLSizeMake(g_thr, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(g_thr < 64u ? g_thr : 64u, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_BOOT_PREP_SOLVE]];
        [enc setBuffer:sc->_priv[SC_0] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_1] offset:0u atIndex:1];
        [enc setBuffer:bhat_buf offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
        bind_buf_or_dummy(enc, beta_hat_out, dummy, 4);
        [enc setBuffer:st_buf offset:0u atIndex:5];
        [enc setBytes:&bp length:sizeof bp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(32, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_BOOT_PREP_A]];
        bind_buf_or_dummy(enc, X, dummy, 0);
        bind_buf_or_dummy(enc, y, dummy, 1);
        [enc setBuffer:bhat_buf offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_3] offset:0u atIndex:3];
        [enc setBuffer:A_buf offset:0u atIndex:4];
        [enc setBuffer:st_buf offset:0u atIndex:5];
        [enc setBytes:&bp length:sizeof bp atIndex:6];
        [enc dispatchThreads:MTLSizeMake(n, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(n < 64u ? n : 64u, 1, 1)];

        if (need_cw) {
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_BOOT_PREP_SE]];
            [enc setBuffer:A_buf offset:0u atIndex:0];
            [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:1];
            [enc setBuffer:st_buf offset:0u atIndex:2];
            [enc setBytes:&bp length:sizeof bp atIndex:3];
            [enc dispatchThreads:MTLSizeMake(p, 1, 1)
                 threadsPerThreadgroup:MTLSizeMake(p < 64u ? p : 64u, 1, 1)];
        }
    }

    uint32_t gx = div_up(nb, 64u);
    uint32_t gy = div_up(p, 16u);
    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_BOOT_RUN]];
    [enc setBuffer:A_buf offset:0u atIndex:0];
    [enc setBuffer:bhat_buf offset:0u atIndex:1];
    bind_buf_or_dummy(enc, beta_boot_out, dummy, 2);
    [enc setBuffer:st_buf offset:0u atIndex:3];
    [enc setBytes:&bp length:sizeof bp atIndex:4];
    [enc dispatchThreadgroups:MTLSizeMake(gx, gy, 1)
        threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];

    if (need_cw) {
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_ZERO_U32]];
        [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:0];
        [enc setBytes:&p length:sizeof p atIndex:1];
        [enc dispatchThreads:MTLSizeMake(p, 1, 1)
             threadsPerThreadgroup:MTLSizeMake(p < 64u ? p : 64u, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_BOOT_POST_MEAN_WY]];
        bind_buf_or_dummy(enc, beta_boot_out, dummy, 0);
        [enc setBuffer:bhat_buf offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_5] offset:0u atIndex:2];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:3];
        [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:4];
        [enc setBuffer:st_buf offset:0u atIndex:5];
        [enc setBytes:&bp length:sizeof bp atIndex:6];
        [enc dispatchThreadgroups:MTLSizeMake(post_nb_eff, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_BOOT_POST_MEAN_FIN]];
        [enc setBuffer:sc->_priv[SC_8] offset:0u atIndex:0];
        [enc setBuffer:sc->_priv[SC_9] offset:0u atIndex:1];
        [enc setBuffer:sc->_priv[SC_10] offset:0u atIndex:2];
        bind_buf_or_dummy(enc, pval_wy_out, dummy, 3);
        [enc setBuffer:st_buf offset:0u atIndex:4];
        [enc setBytes:&bp length:sizeof bp atIndex:5];
        [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(128, 1, 1)];

        if (cov_out.buf != NULL) {
            [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_BOOT_POST_COV]];
            bind_buf_or_dummy(enc, beta_boot_out, dummy, 0);
            [enc setBuffer:sc->_priv[SC_10] offset:0u atIndex:1];
            bind_buf_or_dummy(enc, cov_out, dummy, 2);
            [enc setBuffer:st_buf offset:0u atIndex:3];
            [enc setBytes:&bp length:sizeof bp atIndex:4];
            [enc dispatchThreadgroups:MTLSizeMake(p, p, 1)
                threadsPerThreadgroup:MTLSizeMake(64, 1, 1)];
        }
    }

    if (need_ci) {
        [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_BOOT_POST_CI]];
        bind_buf_or_dummy(enc, beta_boot_out, dummy, 0);
        [enc setBuffer:bhat_buf offset:0u atIndex:1];
        bind_buf_or_dummy(enc, ci_lo_out, dummy, 2);
        bind_buf_or_dummy(enc, ci_hi_out, dummy, 3);
        [enc setBuffer:sc->_priv[SC_6] offset:0u atIndex:4];
        [enc setBuffer:sc->_priv[SC_7] offset:0u atIndex:5];
        [enc setBuffer:st_buf offset:0u atIndex:6];
        [enc setBytes:&bp length:sizeof bp atIndex:7];
        [enc dispatchThreadgroups:MTLSizeMake(p, 1, 1)
            threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];
    }

    [enc setComputePipelineState:lazy_cache_get(ctx)->pso[K_BOOT_SUMMARY]];
    bind_buf_or_dummy(enc, beta_boot_out, dummy, 0);
    [enc setBuffer:st_buf offset:0u atIndex:1];
    bind_buf_or_dummy(enc, summary, dummy, 2);
    [enc setBytes:&bp length:sizeof bp atIndex:3];
    [enc dispatchThreadgroups:MTLSizeMake(1, 1, 1)
        threadsPerThreadgroup:MTLSizeMake(256, 1, 1)];

    [enc endEncoding];
    return BM_OK;
}

bm_status bm_gpu_stat_bootstrap_f32_encode(
    bm_gpu_stat *ctx, void *cb_raw, bm_stat_buf X, bm_stat_buf y,
    bm_stat_buf beta_boot_out, bm_stat_buf beta_hat_out, bm_stat_buf cov_out,
    bm_stat_buf ci_lo_out, bm_stat_buf ci_hi_out, bm_stat_buf pval_wy_out,
    bm_stat_buf summary, const bm_stat_bootstrap_params *params)
{
    if (ctx == NULL || cb_raw == NULL) return BM_ERR_ARG;
    id<MTLCommandBuffer> cb = (__bridge id<MTLCommandBuffer>)cb_raw;
    if (cb.device != ctx->dev) return BM_ERR_ARG;
    bm_status st = boot_validate_bufs(
        ctx, X, y, beta_boot_out, beta_hat_out, cov_out, ci_lo_out, ci_hi_out,
        pval_wy_out, summary, params, NULL);
    if (st != BM_OK) return st;
    BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    st = boot_encode_core(ctx, cb, sc, X, y, beta_boot_out, beta_hat_out,
                          cov_out, ci_lo_out, ci_hi_out, pval_wy_out, summary,
                          params, 0u, params->n_boot, 0, nil, nil, 1);
    if (st == BM_OK) {
        uint64_t sig = sc.doneSig + 1ull;
        sc.doneSig = sig;
        [cb encodeSignalEvent:sc.doneEvent value:sig];
    }
    [ctx->pool recycle:sc];
    return st;
}

bm_status bm_gpu_stat_bootstrap_f32(bm_gpu_stat *ctx, bm_stat_buf X,
                                    bm_stat_buf y, bm_stat_buf beta_boot_out,
                                    bm_stat_buf beta_hat_out,
                                    bm_stat_buf cov_out, bm_stat_buf ci_lo_out,
                                    bm_stat_buf ci_hi_out,
                                    bm_stat_buf pval_wy_out,
                                    const bm_stat_bootstrap_params *params,
                                    bm_stat_info *info)
{
    int any_priv = 0;
    bm_status st = boot_validate_bufs(
        ctx, X, y, beta_boot_out, beta_hat_out, cov_out, ci_lo_out, ci_hi_out,
        pval_wy_out, (bm_stat_buf){NULL, 0u}, params, &any_priv);
    if (st != BM_OK) return st;
    if ((ctx->mode == BM_STAT_CPU || ctx->mode == BM_STAT_HETERO) && any_priv) {
        return BM_ERR_ARG;
    }

    const uint32_t B = params->n_boot, n = params->n, p = params->p;
    bm_stat_mode eff = ctx->mode;
    if (eff == BM_STAT_AUTO) {
        if (any_priv) eff = BM_STAT_GPU;
        else eff = ((uint64_t)B * n * p >= 8000000ull) ? BM_STAT_HETERO : BM_STAT_CPU;
    }
    if (eff == BM_STAT_CPU) {
        return bm_cpu_stat_bootstrap_f32(
            shared_f32_ro(X), shared_f32_ro(y), shared_f32_rw(beta_boot_out),
            shared_f32_rw(beta_hat_out), shared_f32_rw(cov_out),
            shared_f32_rw(ci_lo_out), shared_f32_rw(ci_hi_out),
            shared_f32_rw(pval_wy_out), params, info);
    }

    uint64_t skey = stat_shape_key(HOP_BOOT, B, n, p, (uint64_t)params->kind);
    int is_probe = 0, has_ov = 0;
    double frac = 1.0;
    uint32_t g_items = B;
    if (eff == BM_STAT_HETERO) {
        frac = hetero_choose_frac(ctx, HOP_BOOT, skey, 0.92, &is_probe, &has_ov);
        if (frac <= 0.0) {
            uint64_t t0 = bm_cpu_now_ns();
            st = bm_cpu_stat_bootstrap_f32(
                shared_f32_ro(X), shared_f32_ro(y), shared_f32_rw(beta_boot_out),
                shared_f32_rw(beta_hat_out), shared_f32_rw(cov_out),
                shared_f32_rw(ci_lo_out), shared_f32_rw(ci_hi_out),
                shared_f32_rw(pval_wy_out), params, info);
            uint64_t t1 = bm_cpu_now_ns();
            if (st == BM_OK && is_probe != 0) {
                hetero_record(ctx, HOP_BOOT, skey, 0u, B, 0.0,
                              (double)(t1 - t0), (double)(t1 - t0), 0.92);
            }
            return st;
        }
        if (frac < 1.0) {
            const stat_out_stride outs[] = {
                {beta_boot_out, (uint64_t)p * sizeof(float)},
            };
            g_items = choose_aligned_split_multi(B, frac, outs, 1u);
            if (g_items == 0u || g_items >= B) g_items = B;
        }
    }

    if (eff == BM_STAT_GPU) {
        BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
        if (sc == nil) return BM_ERR_MEMORY;
        id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
        if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
        uint64_t t0 = (eff == BM_STAT_HETERO && is_probe != 0) ? bm_cpu_now_ns() : 0ull;
        st = boot_encode_core(ctx, cb, sc, X, y, beta_boot_out, beta_hat_out,
                              cov_out, ci_lo_out, ci_hi_out, pval_wy_out,
                              (bm_stat_buf){NULL, 0u}, params, 0u, B, 0, nil,
                              nil, 1);
        if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
        double gpu_ns = 0.0;
        st = wait_cb_shared(cb, sc, info != NULL ? &gpu_ns : NULL);
        StatStatHost hs;
        memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
        [ctx->pool recycle:sc];
        if (st != BM_OK) return st;
        bm_status dst = flags_to_status(hs.status_flags);
        if (dst != BM_OK) return dst;
        if (eff == BM_STAT_HETERO && is_probe != 0) {
            uint64_t t1 = bm_cpu_now_ns();
            hetero_record(ctx, HOP_BOOT, skey, B, 0u, (double)(t1 - t0), 0.0,
                          (double)(t1 - t0), 0.78);
        }
        if (info != NULL) {
            memset(info, 0, sizeof *info);
            info->gpu_items = B;
            info->iterations = 1u;
            info->counts[0] = hs.counts[0];
            info->counts[1] = hs.counts[1];
            info->counts[2] = hs.counts[2];
            info->total_value = (double)hs.total;
            info->aux_value = (double)hs.aux;
            info->output_rms = merge_ssq_rms(hs.ssq.sc, hs.ssq.ss, 0.0, 0.0, (size_t)B * p);
            info->output_peak = (double)hs.peak;
            info->gpu_ns = gpu_ns;
        }
        return BM_OK;
    }

    // Whole-machine concurrent BIT-EXACT BM_STAT_HETERO:
    // Prep shared A & beta_hat once -> GPU [0, g_items) || CPU [g_items, B) -> post!
    BmStatScratch *sc = [ctx->pool borrowForDevice:ctx->dev];
    if (sc == nil) return BM_ERR_MEMORY;
    stat_need need;
    memset(&need, 0, sizeof need);
    need.sh[SH_STAT] = sizeof(StatStatHost);
    need.sh[SH_HOST0] = (size_t)n * p * sizeof(float); // A (shared zero-copy)
    need.sh[SH_HOST1] = (size_t)p * sizeof(float);     // beta_hat
    if (!sc_prepare(sc, ctx->dev, &need)) { [ctx->pool recycle:sc]; return BM_ERR_MEMORY; }

    uint64_t wall_t0 = bm_cpu_now_ns();
    float *A_sh = (float *)sc->_sh[SH_HOST0].contents;
    float *bhat_sh = (float *)sc->_sh[SH_HOST1].contents;
    float se_hc0[BM_STAT_MAX_BOOT_P];
    st = bm_stat_cpu_bootstrap_prep(shared_f32_ro(X), shared_f32_ro(y), n, p,
                                    params->l2_penalty, params->threads,
                                    bhat_sh, A_sh, se_hc0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }
    if (beta_hat_out.buf != NULL) {
        memcpy(shared_f32_rw(beta_hat_out), bhat_sh, (size_t)p * sizeof(float));
    }

    id<MTLCommandBuffer> cb = [ctx->queue commandBuffer];
    if (cb == nil) { [ctx->pool recycle:sc]; return BM_ERR_METAL; }
    st = boot_encode_core(ctx, cb, sc, X, y, beta_boot_out, beta_hat_out,
                          cov_out, ci_lo_out, ci_hi_out, pval_wy_out,
                          (bm_stat_buf){NULL, 0u}, params, 0u, g_items, 1,
                          sc->_sh[SH_HOST0], sc->_sh[SH_HOST1], 0);
    if (st != BM_OK) { [ctx->pool recycle:sc]; return st; }

    uint64_t tg0 = bm_cpu_now_ns();
    uint64_t sig = sc.doneSig + 1ull;
    sc.doneSig = sig;
    [cb encodeSignalEvent:sc.doneEvent value:sig];
    [cb commit];

    uint64_t tc0 = bm_cpu_now_ns();
    bm_status cst = BM_OK;
    if (g_items < B) {
        cst = bm_stat_cpu_bootstrap_range(
            A_sh, bhat_sh, shared_f32_rw(beta_boot_out), g_items, B, n, p,
            params->kind, params->seed, params->stream, params->threads);
    }
    uint64_t tc1 = bm_cpu_now_ns();

    while (sc.doneEvent.signaledValue < sig) {
        if (bm_cpu_now_ns() - tg0 > STAT_GPU_SPIN_TIMEOUT_NS) {
            [cb waitUntilCompleted];
            break;
        }
        __asm__ volatile("yield");
    }
    uint64_t tg1 = bm_cpu_now_ns();
    double gpu_hw = read_gpu_hw_ns(cb, is_probe, (double)(tg1 - tg0));
    double gpu_hw_ns = (info != NULL && cb.GPUEndTime > cb.GPUStartTime)
                           ? (cb.GPUEndTime - cb.GPUStartTime) * 1e9
                           : 0.0;
    StatStatHost hs;
    memcpy(&hs, sc->_sh[SH_STAT].contents, sizeof hs);
    [ctx->pool recycle:sc];
    if (cb.status == MTLCommandBufferStatusError) return BM_ERR_GPU;
    st = merge_err(flags_to_status(hs.status_flags), cst);
    if (st != BM_OK) return st;

    const float alpha = params->ci_alpha == 0.0f ? 0.05f : params->ci_alpha;
    double sum = 0.0, sc_d = 0.0, ss_d = 0.0, pk = 0.0;
    if (cov_out.buf != NULL || ci_lo_out.buf != NULL || ci_hi_out.buf != NULL ||
        pval_wy_out.buf != NULL || info != NULL) {
        st = bm_stat_cpu_bootstrap_post(
            shared_f32_rw(beta_boot_out), bhat_sh, se_hc0, B, p, alpha,
            params->threads, shared_f32_rw(cov_out), shared_f32_rw(ci_lo_out),
            shared_f32_rw(ci_hi_out), shared_f32_rw(pval_wy_out),
            info != NULL ? &sum : NULL, info != NULL ? &sc_d : NULL,
            info != NULL ? &ss_d : NULL, info != NULL ? &pk : NULL);
        if (st != BM_OK) return st;
    }
    uint64_t wall_t1 = bm_cpu_now_ns();
    const uint32_t c_items = B - g_items;
    if (is_probe != 0) {
        hetero_record(ctx, HOP_BOOT, skey, g_items, c_items,
                      c_items == 0u ? (double)(wall_t1 - wall_t0) : gpu_hw,
                      c_items == 0u ? 0.0 : (double)(tc1 - tc0),
                      (double)(wall_t1 - wall_t0), 0.92);
    }
    if (info != NULL) {
        memset(info, 0, sizeof *info);
        info->gpu_items = g_items;
        info->cpu_items = c_items;
        info->iterations = 1u;
        info->counts[0] = B;
        info->counts[1] = n;
        info->counts[2] = p;
        info->total_value = sum;
        info->aux_value = pk;
        info->output_rms = merge_ssq_rms(0.0f, 0.0f, sc_d, ss_d, (size_t)B * p);
        info->output_peak = pk;
        info->gpu_ns = gpu_hw_ns;
    }
    return BM_OK;
}
