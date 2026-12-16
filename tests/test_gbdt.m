// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/gbdt.h>

static int g_fails = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static uint64_t rng_next(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float rng_f32(uint64_t *s, float lo, float hi)
{
    double u = (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (double)(hi - lo));
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference GBDT Implementation
// ---------------------------------------------------------------------------

static int cmp_f32_ref(const void *a, const void *b)
{
    float x = *(const float *)a;
    float y = *(const float *)b;
    return (x > y) - (x < y);
}

static void ref_fit_bins(uint32_t N, uint32_t F, uint32_t max_bins,
                         const float *x, float *edges, uint32_t *n_bins)
{
    float *vals = (float *)malloc((size_t)N * sizeof(float));
    for (uint32_t f = 0u; f < F; f++) {
        uint32_t m = 0u;
        for (uint32_t i = 0u; i < N; i++) {
            float v = x[(size_t)i * F + f];
            if (!isnan(v)) {
                vals[m++] = v;
            }
        }
        float *ep = edges + (size_t)f * BM_GBDT_EDGE_STRIDE;
        uint32_t ne = 0u;
        if (m > 1u && max_bins > 1u) {
            qsort(vals, m, sizeof(float), cmp_f32_ref);
            if (vals[0] < vals[m - 1u]) {
                float prev = -INFINITY;
                for (uint32_t k = 1u; k < max_bins; k++) {
                    uint64_t q = ((uint64_t)k * m - 1ull) / max_bins;
                    float v = vals[q];
                    if (v < vals[m - 1u] && (ne == 0u || v > prev)) {
                        ep[ne++] = v;
                        prev = v;
                    }
                }
                if (ne == 0u) {
                    ep[ne++] = vals[0];
                }
            }
        }
        for (uint32_t k = ne; k < BM_GBDT_EDGE_STRIDE; k++) {
            ep[k] = INFINITY;
        }
        n_bins[f] = ne + 1u;
    }
    free(vals);
}

static uint8_t ref_quant_one(float v, const float *e, uint32_t nb)
{
    if (isnan(v)) {
        return (uint8_t)BM_GBDT_MISSING_BIN;
    }
    uint32_t ne = nb - 1u;
    for (uint32_t b = 0u; b < ne; b++) {
        if (v <= e[b]) {
            return (uint8_t)b;
        }
    }
    return (uint8_t)ne;
}

static void ref_quantize(uint32_t N, uint32_t F, const float *x,
                         const float *edges, const uint32_t *n_bins,
                         uint8_t *col, uint8_t *row)
{
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t f = 0u; f < F; f++) {
            uint8_t b = ref_quant_one(x[(size_t)i * F + f],
                                      edges + (size_t)f * BM_GBDT_EDGE_STRIDE,
                                      n_bins[f]);
            if (col != NULL) {
                col[(size_t)f * N + i] = b;
            }
            if (row != NULL) {
                row[(size_t)i * F + f] = b;
            }
        }
    }
}

typedef struct ref_dbin {
    double g;
    double h;
    uint32_t c;
} ref_dbin;

static void ref_hist(uint32_t N, uint32_t F, uint32_t M,
                     const uint8_t *x_bin_col, const float *grad,
                     const float *hess, const uint32_t *idx, ref_dbin *out)
{
    memset(out, 0, (size_t)F * 256u * sizeof(ref_dbin));
    for (uint32_t f = 0u; f < F; f++) {
        const uint8_t *col = x_bin_col + (size_t)f * N;
        ref_dbin *hb = out + (size_t)f * 256u;
        for (uint32_t k = 0u; k < M; k++) {
            uint32_t r = idx != NULL ? idx[k] : k;
            uint8_t b = col[r];
            hb[b].g += (double)grad[r];
            hb[b].h += (double)hess[r];
            hb[b].c++;
        }
    }
}

static double ref_soft(double g, double alpha)
{
    if (g > alpha) {
        return g - alpha;
    }
    if (g < -alpha) {
        return g + alpha;
    }
    return 0.0;
}

static double ref_score(double g, double h, double lam, double alp)
{
    double d = h + lam;
    if (d <= 0.0) {
        return 0.0;
    }
    double s = ref_soft(g, alp);
    return 0.5 * s * s / d;
}

static double ref_weight(double g, double h, double lam, double alp)
{
    double d = h + lam;
    if (d <= 0.0) {
        return 0.0;
    }
    return -ref_soft(g, alp) / d;
}

static bm_gbdt_split_result ref_find_split(uint32_t F, const ref_dbin *hist,
                                           const uint8_t *fmask, double lam,
                                           double alp, double mcw, double gam,
                                           uint32_t mcs)
{
    bm_gbdt_split_result r;
    r.feature = -1;
    r.bin = 0u;
    r.default_left = 1u;
    r.valid = 0u;
    r.gain = 0.0f;
    r.left_weight = 0.0f;
    r.right_weight = 0.0f;
    r.parent_weight = 0.0f;

    double best_gain = 0.0, best_lw = 0.0, best_rw = 0.0, pw = 0.0;
    int pw_set = 0;
    for (uint32_t f = 0u; f < F; f++) {
        if (fmask != NULL && fmask[f] == 0u) {
            continue;
        }
        const ref_dbin *hb = hist + (size_t)f * 256u;
        double gf = 0.0, hf = 0.0;
        uint32_t cf = 0u;
        for (uint32_t b = 0u; b < 255u; b++) {
            gf += hb[b].g;
            hf += hb[b].h;
            cf += hb[b].c;
        }
        double gm = hb[255].g, hm = hb[255].h;
        uint32_t cm = hb[255].c;
        if (!pw_set) {
            pw = ref_weight(gf + gm, hf + hm, lam, alp);
            pw_set = 1;
        }
        double ps = ref_score(gf + gm, hf + hm, lam, alp);
        double g0 = 0.0, h0 = 0.0;
        uint32_t c0 = 0u;
        for (uint32_t b = 0u; b < 255u; b++) {
            g0 += hb[b].g;
            h0 += hb[b].h;
            c0 += hb[b].c;
            double g1 = gf - g0, h1 = hf - h0;
            uint32_t c1 = cf - c0;
            if (b < 254u) {
                uint32_t cl = c0 + cm, cr = c1;
                double hl = h0 + hm, hr = h1;
                if (cl >= mcs && cr >= mcs && hl >= mcw && hr >= mcw) {
                    double gl = g0 + gm, gr = g1;
                    double gain = ref_score(gl, hl, lam, alp) +
                                  ref_score(gr, hr, lam, alp) - ps - gam;
                    if (gain > best_gain) {
                        best_gain = gain;
                        r.feature = (int32_t)f;
                        r.bin = b;
                        r.default_left = 1u;
                        r.valid = 1u;
                        best_lw = ref_weight(gl, hl, lam, alp);
                        best_rw = ref_weight(gr, hr, lam, alp);
                    }
                }
            }
            if (cm > 0u) {
                uint32_t cl = c0, cr = c1 + cm;
                double hl = h0, hr = h1 + hm;
                if (cl >= mcs && cr >= mcs && hl >= mcw && hr >= mcw) {
                    double gl = g0, gr = g1 + gm;
                    double gain = ref_score(gl, hl, lam, alp) +
                                  ref_score(gr, hr, lam, alp) - ps - gam;
                    if (gain > best_gain) {
                        best_gain = gain;
                        r.feature = (int32_t)f;
                        r.bin = b;
                        r.default_left = 0u;
                        r.valid = 1u;
                        best_lw = ref_weight(gl, hl, lam, alp);
                        best_rw = ref_weight(gr, hr, lam, alp);
                    }
                }
            }
        }
    }
    r.gain = (float)best_gain;
    r.left_weight = (float)best_lw;
    r.right_weight = (float)best_rw;
    r.parent_weight = (float)pw;
    return r;
}

static void ref_colsample(uint32_t F, float cs, uint64_t seed, uint32_t t,
                          const uint8_t *base, uint8_t *out)
{
    uint32_t ne = 0u;
    for (uint32_t f = 0u; f < F; f++) {
        out[f] = (base == NULL || base[f] != 0u) ? 1u : 0u;
        ne += out[f];
    }
    if (ne <= 1u || cs <= 0.0f || cs >= 1.0f) {
        return;
    }
    double kf = floor((double)cs * (double)ne);
    if (kf < 1.0) {
        kf = 1.0;
    }
    uint32_t kk = (uint32_t)kf;
    if (kk >= ne) {
        return;
    }
    uint32_t *ids = (uint32_t *)malloc((size_t)ne * 4u);
    uint32_t p = 0u;
    for (uint32_t f = 0u; f < F; f++) {
        if (out[f]) {
            ids[p++] = f;
        }
        out[f] = 0u;
    }
    uint64_t rng = seed ^ ((uint64_t)(t + 1u) * 0x9E3779B97F4A7C15ull);
    for (uint32_t i = 0u; i < kk; i++) {
        uint32_t j = i + (uint32_t)(rng_next(&rng) % (ne - i));
        uint32_t tmp = ids[i];
        ids[i] = ids[j];
        ids[j] = tmp;
        out[ids[i]] = 1u;
    }
    free(ids);
}

static void ref_train_node(const bm_gbdt_train_desc *desc,
                           const uint8_t *x_bin_col, const float *edges,
                           const float *grad, const float *hess,
                           const uint8_t *tmask, uint32_t *idx, uint32_t s0,
                           uint32_t s1, uint32_t u, uint32_t depth,
                           int32_t *sf, uint8_t *sb, uint8_t *dl, float *sthr,
                           int32_t *lc, int32_t *rc, float *lv,
                           ref_dbin *hist_scratch)
{
    const uint32_t N = desc->n_samples;
    const uint32_t F = desc->n_features;
    ref_hist(N, F, s1 - s0, x_bin_col, grad, hess, idx + s0, hist_scratch);
    bm_gbdt_split_result sp = ref_find_split(
        F, hist_scratch, tmask, desc->reg_lambda, desc->reg_alpha,
        desc->min_child_weight, desc->min_split_gain, desc->min_child_samples);
    if (!sp.valid || depth >= desc->max_depth) {
        lv[u] = (float)((double)desc->learning_rate * (double)sp.parent_weight);
        return;
    }
    sf[u] = sp.feature;
    sb[u] = (uint8_t)sp.bin;
    dl[u] = (uint8_t)sp.default_left;
    sthr[u] = (edges != NULL && sp.bin < 254u)
                  ? edges[(size_t)sp.feature * BM_GBDT_EDGE_STRIDE + sp.bin]
                  : INFINITY;
    uint32_t lu = 2u * u + 1u, ru = 2u * u + 2u;
    lc[u] = (int32_t)lu;
    rc[u] = (int32_t)ru;
    uint32_t len = s1 - s0;
    uint32_t *tmp = (uint32_t *)malloc((size_t)len * 4u);
    uint32_t nl = 0u;
    const uint8_t *col = x_bin_col + (size_t)sp.feature * N;
    for (uint32_t k = 0u; k < len; k++) {
        uint8_t b = col[idx[s0 + k]];
        int gl = (b == 255u) ? (int)sp.default_left : (b <= sp.bin);
        if (gl) {
            tmp[nl++] = idx[s0 + k];
        }
    }
    uint32_t nr = nl;
    for (uint32_t k = 0u; k < len; k++) {
        uint8_t b = col[idx[s0 + k]];
        int gl = (b == 255u) ? (int)sp.default_left : (b <= sp.bin);
        if (!gl) {
            tmp[nr++] = idx[s0 + k];
        }
    }
    memcpy(idx + s0, tmp, (size_t)len * 4u);
    free(tmp);
    if (depth + 1u >= desc->max_depth) {
        lv[lu] = (float)((double)desc->learning_rate * (double)sp.left_weight);
        lv[ru] = (float)((double)desc->learning_rate * (double)sp.right_weight);
        return;
    }
    ref_train_node(desc, x_bin_col, edges, grad, hess, tmask, idx, s0, s0 + nl,
                   lu, depth + 1u, sf, sb, dl, sthr, lc, rc, lv, hist_scratch);
    ref_train_node(desc, x_bin_col, edges, grad, hess, tmask, idx, s0 + nl, s1,
                   ru, depth + 1u, sf, sb, dl, sthr, lc, rc, lv, hist_scratch);
}

static void ref_train(const bm_gbdt_train_desc *desc, const uint8_t *x_bin_col,
                      const float *edges, const float *y, const uint8_t *fmask,
                      bm_gbdt_model *m_out, float *pred_out,
                      double *loss_per_tree)
{
    const uint32_t N = desc->n_samples;
    const uint32_t F = desc->n_features;
    const uint32_t T = desc->n_trees;
    const uint32_t npt = (1u << (desc->max_depth + 1u)) - 1u;
    const uint32_t tot = T * npt;
    double sy = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        sy += (double)y[i];
    }
    double my = sy / (double)N;
    float bs = (desc->objective == BM_GBDT_OBJ_L2)
                   ? (float)my
                   : (float)log(fmax(1e-6, fmin(1.0 - 1e-6, my)) /
                                (1.0 - fmax(1e-6, fmin(1.0 - 1e-6, my))));

    memset(m_out, 0, sizeof *m_out);
    m_out->n_trees = T;
    m_out->n_features = F;
    m_out->max_depth = desc->max_depth;
    m_out->total_nodes = tot;
    m_out->objective = desc->objective;
    m_out->base_score = bs;
    m_out->learning_rate = desc->learning_rate;
    m_out->is_level_order = 1u;
    m_out->tree_offsets = (uint32_t *)malloc(((size_t)T + 1u) * 4u);
    m_out->split_feature = (int32_t *)malloc((size_t)tot * 4u);
    m_out->split_bin = (uint8_t *)calloc(tot, 1u);
    m_out->default_left = (uint8_t *)malloc(tot);
    m_out->split_threshold = (float *)calloc(tot, 4u);
    m_out->left_child = (int32_t *)malloc((size_t)tot * 4u);
    m_out->right_child = (int32_t *)malloc((size_t)tot * 4u);
    m_out->leaf_value = (float *)calloc(tot, 4u);
    for (uint32_t t = 0u; t <= T; t++) {
        m_out->tree_offsets[t] = t * npt;
    }
    for (uint32_t i = 0u; i < tot; i++) {
        m_out->split_feature[i] = -1;
        m_out->default_left[i] = 1u;
        m_out->left_child[i] = -1;
        m_out->right_child[i] = -1;
    }

    float *pred = (float *)malloc((size_t)N * 4u);
    float *grad = (float *)malloc((size_t)N * 4u);
    float *hess = (float *)malloc((size_t)N * 4u);
    uint32_t *idx = (uint32_t *)malloc((size_t)N * 4u);
    uint8_t *tmask = (uint8_t *)malloc(F);
    ref_dbin *hbuf = (ref_dbin *)malloc((size_t)F * 256u * sizeof(ref_dbin));

    for (uint32_t i = 0u; i < N; i++) {
        pred[i] = bs;
    }
    for (uint32_t t = 0u; t < T; t++) {
        for (uint32_t i = 0u; i < N; i++) {
            idx[i] = i;
            if (desc->objective == BM_GBDT_OBJ_L2) {
                grad[i] = (float)((double)pred[i] - (double)y[i]);
                hess[i] = 1.0f;
            } else {
                double p = 1.0 / (1.0 + exp(-(double)pred[i]));
                grad[i] = (float)(p - (double)y[i]);
                hess[i] = (float)(p * (1.0 - p));
            }
        }
        ref_colsample(F, desc->colsample_bytree, desc->seed, t, fmask, tmask);
        uint32_t off = t * npt;
        ref_train_node(desc, x_bin_col, edges, grad, hess, tmask, idx, 0u, N,
                       0u, 0u, m_out->split_feature + off,
                       m_out->split_bin + off, m_out->default_left + off,
                       m_out->split_threshold + off, m_out->left_child + off,
                       m_out->right_child + off, m_out->leaf_value + off, hbuf);
        double lsum = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            uint32_t u = 0u;
            for (uint32_t d = 0u; d < desc->max_depth; d++) {
                int32_t f = m_out->split_feature[off + u];
                if (f < 0) {
                    break;
                }
                uint8_t b = x_bin_col[(size_t)f * N + i];
                int gl = (b == 255u) ? (int)m_out->default_left[off + u]
                                     : (b <= m_out->split_bin[off + u]);
                u = 2u * u + 1u + (gl ? 0u : 1u);
            }
            pred[i] += m_out->leaf_value[off + u];
            if (desc->objective == BM_GBDT_OBJ_L2) {
                double d = (double)pred[i] - (double)y[i];
                lsum += 0.5 * d * d;
            } else {
                double pr = (double)pred[i];
                double ax = fabs(pr);
                lsum += (pr > 0.0 ? pr : 0.0) + log1p(exp(-ax)) -
                        (double)y[i] * pr;
            }
        }
        m_out->train_loss = lsum / (double)N;
        if (loss_per_tree != NULL) {
            loss_per_tree[t] = m_out->train_loss;
        }
    }
    if (pred_out != NULL) {
        memcpy(pred_out, pred, (size_t)N * 4u);
    }
    free(pred);
    free(grad);
    free(hess);
    free(idx);
    free(tmask);
    free(hbuf);
}

static void ref_predict(uint32_t N, uint32_t F, uint32_t apply_sigmoid,
                        const bm_gbdt_model *m, const float *x, double *out)
{
    for (uint32_t i = 0u; i < N; i++) {
        const float *xr = x + (size_t)i * F;
        double acc = (double)m->base_score;
        for (uint32_t t = 0u; t < m->n_trees; t++) {
            uint32_t off = m->tree_offsets[t];
            uint32_t u = 0u;
            for (uint32_t d = 0u; d < m->max_depth; d++) {
                int32_t f = m->split_feature[off + u];
                if (f < 0) {
                    break;
                }
                float xv = xr[f];
                int go_r = isnan(xv) ? (m->default_left[off + u] == 0u)
                                     : (xv > m->split_threshold[off + u]);
                u = (uint32_t)(go_r ? m->right_child[off + u]
                                    : m->left_child[off + u]);
            }
            acc += (double)m->leaf_value[off + u];
        }
        if (apply_sigmoid != 0u) {
            acc = (acc >= 0.0) ? (1.0 / (1.0 + exp(-acc)))
                               : (exp(acc) / (1.0 + exp(acc)));
        }
        out[i] = acc;
    }
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    bm_gbdt_params bad_p = {BM_GBDT_MAX_THREADS + 1u, 0u};
    CHECK(bm_gbdt_params_check(&bad_p) == BM_ERR_RANGE, "bad threads");
    bm_gbdt_params bad_f = {0u, 1u};
    CHECK(bm_gbdt_params_check(&bad_f) == BM_ERR_ARG, "bad flags");
    CHECK(bm_gbdt_params_check(NULL) == BM_OK, "null params ok");

    bm_gbdt_fit_bins_desc fb = {0u, 4u, 255u, 0u};
    CHECK(bm_gbdt_fit_bins_desc_check(&fb) == BM_ERR_ARG, "fb N=0");
    fb.n_samples = 16u;
    fb.max_bins = 256u;
    CHECK(bm_gbdt_fit_bins_desc_check(&fb) == BM_ERR_RANGE, "fb bins=256");

    bm_gbdt_hist_desc hd = {16u, 4u, 17u, 0u};
    CHECK(bm_gbdt_hist_desc_check(&hd) == BM_ERR_RANGE, "hist active>N");

    bm_gbdt_split_desc sd = {1u, 4u, -1.0f, 0.0f, 1.0f, 0.0f, 1u, 0u};
    CHECK(bm_gbdt_split_desc_check(&sd) == BM_ERR_RANGE, "split neg lam");
    sd.reg_lambda = 1.0f;
    sd.min_child_samples = 0u;
    CHECK(bm_gbdt_split_desc_check(&sd) == BM_ERR_RANGE, "split mcs=0");

    bm_gbdt_part_desc pd = {16u, 4u, 16u, 4u, 0u, 1u};
    CHECK(bm_gbdt_part_desc_check(&pd) == BM_ERR_RANGE, "part feat>=F");
    pd.feature = 0u;
    pd.split_bin = 255u;
    CHECK(bm_gbdt_part_desc_check(&pd) == BM_ERR_RANGE, "part bin=255");

    bm_gbdt_train_desc td = {16u,  4u,   2u,   13u,  BM_GBDT_OBJ_L2, 0.1f, 1.0f,
                             0.0f, 1.0f, 0.0f, 1u,   1.0f,           1ull, 0u};
    CHECK(bm_gbdt_train_desc_check(&td) == BM_ERR_RANGE, "train depth=13");
    td.max_depth = 3u;
    td.learning_rate = 0.0f;
    CHECK(bm_gbdt_train_desc_check(&td) == BM_ERR_RANGE, "train lr=0");

    // Cyclic general tree must be rejected by bm_gbdt_model_check!
    uint32_t toff[2] = {0u, 2u};
    int32_t sf[2] = {0, 0};
    uint8_t sb[2] = {0u, 0u};
    uint8_t dl[2] = {1u, 1u};
    float thr[2] = {0.0f, 0.0f};
    int32_t lc[2] = {1, 0};
    int32_t rc[2] = {1, 0};
    float lv[2] = {0.0f, 0.0f};
    bm_gbdt_model cyc = {1u, 2u, 3u, 2u, BM_GBDT_OBJ_L2, 0.0f, 0.1f, 0.0,
                         0u, toff, sf, sb, dl, thr, lc, rc, lv};
    CHECK(bm_gbdt_model_check(&cyc) == BM_ERR_FORMAT, "cyclic tree rejected");
    CHECK(bm_gbdt_packed_model_bytes(&cyc) == 0u, "cyclic packed bytes 0");
}

static void test_cpu_quantize(void)
{
    uint64_t rng = 0x1150001ull;
    const uint32_t N = 1027u, F = 19u;
    float *x = (float *)malloc((size_t)N * F * 4u);
    float *edges = (float *)malloc((size_t)F * 256u * 4u);
    float *ref_e = (float *)malloc((size_t)F * 256u * 4u);
    uint32_t *nb = (uint32_t *)malloc((size_t)F * 4u);
    uint32_t *ref_nb = (uint32_t *)malloc((size_t)F * 4u);
    uint8_t *col = (uint8_t *)malloc((size_t)N * F);
    uint8_t *row = (uint8_t *)malloc((size_t)N * F);
    uint8_t *rcol = (uint8_t *)malloc((size_t)N * F);
    uint8_t *rrow = (uint8_t *)malloc((size_t)N * F);

    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t f = 0u; f < F; f++) {
            if (f == 0u) {
                x[(size_t)i * F + f] = 42.0f; // constant feature -> 1 bin
            } else if (f == 1u) {
                x[(size_t)i * F + f] = NAN; // all NaN -> bin 255
            } else if (f == 2u) {
                x[(size_t)i * F + f] = (i == 0u) ? -100.0f : 5.0f; // extreme skew
            } else if (f == 3u) {
                x[(size_t)i * F + f] = (i % 7u == 0u) ? -0.0f
                                       : (i % 7u == 1u) ? 0.0f
                                       : (i % 7u == 2u) ? INFINITY
                                       : (i % 7u == 3u) ? -INFINITY
                                                        : rng_f32(&rng, -3.0f, 3.0f);
            } else {
                x[(size_t)i * F + f] =
                    (rng_next(&rng) % 13u == 0u) ? NAN : rng_f32(&rng, -50.0f, 50.0f);
            }
        }
    }

    bm_gbdt_fit_bins_desc fd = {N, F, 63u, 0u};
    CHECK(bm_cpu_gbdt_fit_bins_f32(&fd, x, edges, nb, NULL) == BM_OK,
          "cpu fit_bins");
    ref_fit_bins(N, F, 63u, x, ref_e, ref_nb);
    CHECK(nb[0] == 1u && nb[1] == 1u && nb[2] == 2u,
          "edge counts const=%u allnan=%u skew=%u", nb[0], nb[1], nb[2]);
    for (uint32_t f = 0u; f < F; f++) {
        CHECK(nb[f] == ref_nb[f], "nb mismatch f=%u %u vs %u", f, nb[f],
              ref_nb[f]);
        for (uint32_t k = 0u; k < nb[f] - 1u; k++) {
            CHECK(edges[f * 256u + k] == ref_e[f * 256u + k],
                  "edge mismatch f=%u k=%u", f, k);
        }
    }

    // Corrupt unused edge entries past n_bins[f] - 1 to prove quantize never
    // reads beyond n_bins[f] - 1!
    for (uint32_t f = 0u; f < F; f++) {
        for (uint32_t k = nb[f] - 1u; k < 256u; k++) {
            edges[f * 256u + k] = -999999.0f;
        }
    }
    bm_gbdt_quantize_desc qd = {N, F, 0u};
    CHECK(bm_cpu_gbdt_quantize_f32(&qd, x, edges, nb, col, row, NULL) == BM_OK,
          "cpu quantize");
    ref_quantize(N, F, x, ref_e, ref_nb, rcol, rrow);
    CHECK(memcmp(col, rcol, (size_t)N * F) == 0, "cpu quantize col exact");
    CHECK(memcmp(row, rrow, (size_t)N * F) == 0, "cpu quantize row exact");

    free(x);
    free(edges);
    free(ref_e);
    free(nb);
    free(ref_nb);
    free(col);
    free(row);
    free(rcol);
    free(rrow);
}

static void test_cpu_hist_splits_partition(void)
{
    uint64_t rng = 0x1150002ull;
    const uint32_t N = 4099u, F = 17u;
    uint8_t *xb = (uint8_t *)malloc((size_t)N * F);
    float *g = (float *)malloc((size_t)N * 4u);
    float *h = (float *)malloc((size_t)N * 4u);
    uint32_t *idx = (uint32_t *)malloc((size_t)N * 4u);
    bm_gbdt_hist_bin *h_root =
        (bm_gbdt_hist_bin *)malloc(bm_gbdt_hist_bytes(1u, F));
    bm_gbdt_hist_bin *h_left =
        (bm_gbdt_hist_bin *)malloc(bm_gbdt_hist_bytes(1u, F));
    bm_gbdt_hist_bin *h_right =
        (bm_gbdt_hist_bin *)malloc(bm_gbdt_hist_bytes(1u, F));
    bm_gbdt_hist_bin *h_sub =
        (bm_gbdt_hist_bin *)malloc(bm_gbdt_hist_bytes(1u, F));
    ref_dbin *rh = (ref_dbin *)malloc((size_t)F * 256u * sizeof(ref_dbin));

    for (size_t i = 0u; i < (size_t)N * F; i++) {
        xb[i] = (rng_next(&rng) % 11u == 0u) ? 255u : (uint8_t)(rng_next(&rng) % 64u);
    }
    for (uint32_t i = 0u; i < N; i++) {
        g[i] = rng_f32(&rng, -5.0f, 5.0f);
        h[i] = rng_f32(&rng, 0.05f, 1.5f);
    }
    // Adversarial canceling sum on feature 0 bin 0!
    xb[0] = 0u;
    xb[1] = 0u;
    xb[2] = 0u;
    g[0] = 1e6f;
    g[1] = -1e6f;
    g[2] = 0.25f;

    bm_gbdt_hist_desc hd = {N, F, N, 0u};
    CHECK(bm_cpu_gbdt_hist_f32(&hd, xb, g, h, NULL, h_root, NULL) == BM_OK,
          "cpu root hist");
    ref_hist(N, F, N, xb, g, h, NULL, rh);
    for (uint32_t i = 0u; i < F * 256u; i++) {
        CHECK(h_root[i].count == rh[i].c, "hist count bin %u", i);
        CHECK(fabs((double)h_root[i].sum_g - rh[i].g) <=
                  1e-5 + 1e-6 * fabs(rh[i].g),
              "hist sum_g bin %u", i);
        CHECK(fabs((double)h_root[i].sum_h - rh[i].h) <=
                  1e-5 + 1e-6 * fabs(rh[i].h),
              "hist sum_h bin %u", i);
    }

    // Split finding with L1 + L2 + gamma + missing routing + deterministic ties!
    bm_gbdt_split_desc sd = {1u, F, 1.5f, 0.3f, 2.0f, 0.01f, 3u, 0u};
    bm_gbdt_split_result sr_cpu, sr_ref;
    CHECK(bm_cpu_gbdt_find_splits_f32(&sd, h_root, NULL, &sr_cpu, NULL) == BM_OK,
          "cpu find_splits");
    // Convert h_root to ref_dbin so both compare on identical float bins.
    for (uint32_t i = 0u; i < F * 256u; i++) {
        rh[i].g = (double)h_root[i].sum_g;
        rh[i].h = (double)h_root[i].sum_h;
        rh[i].c = h_root[i].count;
    }
    sr_ref = ref_find_split(F, rh, NULL, 1.5, 0.3, 2.0, 0.01, 3u);
    CHECK(sr_cpu.valid == sr_ref.valid && sr_cpu.feature == sr_ref.feature &&
              sr_cpu.bin == sr_ref.bin &&
              sr_cpu.default_left == sr_ref.default_left,
          "split exact match");
    CHECK(fabsf(sr_cpu.gain - sr_ref.gain) <= 1e-6f * (1.0f + fabsf(sr_ref.gain)),
          "split gain match");

    // Exact deterministic tie-breaking: duplicate feature 0 across all features
    // -> MUST select feature 0, lowest bin, default_left = 1!
    bm_gbdt_hist_bin *tie_h =
        (bm_gbdt_hist_bin *)calloc(4u * 256u, sizeof(bm_gbdt_hist_bin));
    for (uint32_t f = 0u; f < 4u; f++) {
        tie_h[f * 256u + 5u] = (bm_gbdt_hist_bin){-10.0f, 5.0f, 5u, 0u};
        tie_h[f * 256u + 10u] = (bm_gbdt_hist_bin){10.0f, 5.0f, 5u, 0u};
    }
    bm_gbdt_split_desc sd_tie = {1u, 4u, 1.0f, 0.0f, 1.0f, 0.0f, 1u, 0u};
    bm_gbdt_split_result sr_tie;
    CHECK(bm_cpu_gbdt_find_splits_f32(&sd_tie, tie_h, NULL, &sr_tie, NULL) ==
              BM_OK,
          "tie split");
    CHECK(sr_tie.valid == 1u && sr_tie.feature == 0 && sr_tie.bin == 5u &&
              sr_tie.default_left == 1u,
          "tie-break f=%d b=%u dl=%u", sr_tie.feature, sr_tie.bin,
          sr_tie.default_left);
    free(tie_h);

    // Order-preserving partition + sibling histogram subtraction!
    uint32_t n_left = 0u;
    bm_gbdt_part_desc pd = {N, F, N, (uint32_t)sr_cpu.feature, sr_cpu.bin,
                            sr_cpu.default_left};
    CHECK(bm_cpu_gbdt_partition(&pd, xb, NULL, idx, &n_left, NULL) == BM_OK,
          "cpu partition root");
    CHECK(n_left > 0u && n_left < N, "n_left=%u", n_left);
    for (uint32_t k = 1u; k < n_left; k++) {
        CHECK(idx[k] > idx[k - 1u], "left order preserved");
    }
    for (uint32_t k = n_left + 1u; k < N; k++) {
        CHECK(idx[k] > idx[k - 1u], "right order preserved");
    }
    bm_gbdt_hist_desc hd_l = {N, F, n_left, 0u};
    bm_gbdt_hist_desc hd_r = {N, F, N - n_left, 0u};
    CHECK(bm_cpu_gbdt_hist_f32(&hd_l, xb, g, h, idx, h_left, NULL) == BM_OK,
          "hist left");
    CHECK(bm_cpu_gbdt_hist_f32(&hd_r, xb, g, h, idx + n_left, h_right, NULL) ==
              BM_OK,
          "hist right");
    CHECK(bm_cpu_gbdt_hist_sub_f32(F, h_root, h_left, h_sub, NULL) == BM_OK,
          "hist sub");
    for (uint32_t i = 0u; i < F * 256u; i++) {
        CHECK(h_sub[i].count == h_right[i].count, "sub count %u", i);
        float scale = 1.0f + fabsf(h_root[i].sum_g);
        CHECK(fabsf(h_sub[i].sum_g - h_right[i].sum_g) <= 2e-5f * scale,
              "sub sum_g %u", i);
        CHECK(fabsf(h_sub[i].sum_h - h_right[i].sum_h) <=
                  2e-5f * (1.0f + fabsf(h_root[i].sum_h)),
              "sub sum_h %u", i);
    }

    // Out-of-range sample_idx must return BM_ERR_RANGE.
    uint32_t bad_idx[2] = {0u, N};
    bm_gbdt_hist_desc hd_bad = {N, F, 2u, 0u};
    CHECK(bm_cpu_gbdt_hist_f32(&hd_bad, xb, g, h, bad_idx, h_left, NULL) ==
              BM_ERR_RANGE,
          "hist bad idx rejected");
    bm_gbdt_part_desc pd_bad = {N, F, 2u, 0u, 10u, 1u};
    uint32_t out_bad[2];
    CHECK(bm_cpu_gbdt_partition(&pd_bad, xb, bad_idx, out_bad, &n_left, NULL) ==
              BM_ERR_RANGE,
          "part bad idx rejected");

    free(xb);
    free(g);
    free(h);
    free(idx);
    free(h_root);
    free(h_left);
    free(h_right);
    free(h_sub);
    free(rh);
}

static void test_cpu_train_and_predict(void)
{
    uint64_t rng = 0x1150003ull;
    const uint32_t N = 1537u, F = 12u;
    float *x = (float *)malloc((size_t)N * F * 4u);
    float *y_l2 = (float *)malloc((size_t)N * 4u);
    float *y_bin = (float *)malloc((size_t)N * 4u);
    float *edges = (float *)malloc((size_t)F * 256u * 4u);
    uint32_t *nb = (uint32_t *)malloc((size_t)F * 4u);
    uint8_t *x_col = (uint8_t *)malloc((size_t)N * F);

    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t f = 0u; f < F; f++) {
            x[(size_t)i * F + f] =
                (rng_next(&rng) % 19u == 0u) ? NAN : rng_f32(&rng, -2.0f, 2.0f);
        }
        float x0 = isnan(x[(size_t)i * F + 0u]) ? 0.5f : x[(size_t)i * F + 0u];
        float x1 = isnan(x[(size_t)i * F + 1u]) ? -0.5f : x[(size_t)i * F + 1u];
        float x2 = isnan(x[(size_t)i * F + 2u]) ? 0.0f : x[(size_t)i * F + 2u];
        float sig = 2.0f * x0 - 1.5f * x1 + 0.8f * x0 * x2;
        y_l2[i] = sig + rng_f32(&rng, -0.2f, 0.2f);
        y_bin[i] = sig > 0.0f ? 1.0f : 0.0f;
    }

    bm_gbdt_fit_bins_desc fd = {N, F, 64u, 0u};
    bm_gbdt_quantize_desc qd = {N, F, 0u};
    CHECK(bm_cpu_gbdt_fit_bins_f32(&fd, x, edges, nb, NULL) == BM_OK, "fit");
    CHECK(bm_cpu_gbdt_quantize_f32(&qd, x, edges, nb, x_col, NULL, NULL) ==
              BM_OK,
          "quant");

    // 1. L2 regression trainer parity + monotonic loss decrease.
    bm_gbdt_train_desc td = {N,    F,    6u,    4u,   BM_GBDT_OBJ_L2, 0.25f,
                             1.0f, 0.1f, 1.0f,  0.0f, 2u,             0.75f,
                             99ull, 0u};
    bm_gbdt_model m_cpu, m_ref;
    float *p_cpu = (float *)malloc((size_t)N * 4u);
    float *p_ref = (float *)malloc((size_t)N * 4u);
    double losses[6];
    CHECK(bm_cpu_gbdt_train_f32(&td, x_col, edges, y_l2, NULL, &m_cpu, p_cpu,
                                NULL) == BM_OK,
          "cpu train L2");
    ref_train(&td, x_col, edges, y_l2, NULL, &m_ref, p_ref, losses);
    CHECK(bm_gbdt_model_check(&m_cpu) == BM_OK, "model valid");
    for (uint32_t t = 1u; t < 6u; t++) {
        CHECK(losses[t] < losses[t - 1u], "L2 loss monotone t=%u %.6f >= %.6f",
              t, losses[t], losses[t - 1u]);
    }
    CHECK(m_cpu.total_nodes == m_ref.total_nodes, "total_nodes match");
    CHECK(memcmp(m_cpu.split_feature, m_ref.split_feature,
                 m_cpu.total_nodes * 4u) == 0,
          "L2 split_feature bit-exact");
    CHECK(memcmp(m_cpu.split_bin, m_ref.split_bin, m_cpu.total_nodes) == 0,
          "L2 split_bin bit-exact");
    CHECK(memcmp(m_cpu.default_left, m_ref.default_left, m_cpu.total_nodes) == 0,
          "L2 default_left bit-exact");
    for (uint32_t i = 0u; i < m_cpu.total_nodes; i++) {
        CHECK(fabsf(m_cpu.leaf_value[i] - m_ref.leaf_value[i]) <= 1e-5f,
              "L2 leaf_value %u", i);
    }
    for (uint32_t i = 0u; i < N; i++) {
        CHECK(fabsf(p_cpu[i] - p_ref[i]) <= 1e-5f, "L2 pred %u", i);
    }
    CHECK(fabs(m_cpu.train_loss - m_ref.train_loss) <= 1e-6, "L2 train_loss");

    // Verify float32 forest prediction matches training pred_out!
    bm_gbdt_predict_desc prd = {N, F, 0u, 0u};
    float *inf_p = (float *)malloc((size_t)N * 4u);
    double *ref_p = (double *)malloc((size_t)N * 8u);
    CHECK(bm_cpu_gbdt_predict_f32(&prd, &m_cpu, x, inf_p, NULL) == BM_OK,
          "cpu predict flat");
    ref_predict(N, F, 0u, &m_cpu, x, ref_p);
    for (uint32_t i = 0u; i < N; i++) {
        CHECK(fabs((double)inf_p[i] - ref_p[i]) <= 1e-5, "predict flat %u", i);
        CHECK(fabsf(inf_p[i] - p_cpu[i]) <= 1e-5f, "predict == train %u", i);
    }
    bm_gbdt_model_free(&m_cpu);
    bm_gbdt_model_free(&m_ref);

    // 2. Binary logistic cross-entropy trainer + sigmoid prediction.
    bm_gbdt_train_desc tdl = {N,    F,    6u,    4u,   BM_GBDT_OBJ_LOGISTIC,
                              0.3f, 1.0f, 0.05f, 1.0f, 0.0f,
                              2u,   0.8f, 77ull, 0u};
    CHECK(bm_cpu_gbdt_train_f32(&tdl, x_col, edges, y_bin, NULL, &m_cpu, p_cpu,
                                NULL) == BM_OK,
          "cpu train logistic");
    ref_train(&tdl, x_col, edges, y_bin, NULL, &m_ref, p_ref, losses);
    for (uint32_t t = 1u; t < 6u; t++) {
        CHECK(losses[t] < losses[t - 1u], "logistic loss monotone t=%u", t);
    }
    CHECK(memcmp(m_cpu.split_feature, m_ref.split_feature,
                 m_cpu.total_nodes * 4u) == 0,
          "logistic split_feature bit-exact");
    CHECK(memcmp(m_cpu.split_bin, m_ref.split_bin, m_cpu.total_nodes) == 0,
          "logistic split_bin bit-exact");
    CHECK(fabs(m_cpu.train_loss - m_ref.train_loss) <= 1e-6,
          "logistic train_loss");

    bm_gbdt_predict_desc prd_sig = {N, F, 1u, 0u};
    CHECK(bm_cpu_gbdt_predict_f32(&prd_sig, &m_cpu, x, inf_p, NULL) == BM_OK,
          "cpu predict sigmoid");
    ref_predict(N, F, 1u, &m_cpu, x, ref_p);
    for (uint32_t i = 0u; i < N; i++) {
        CHECK(isfinite(inf_p[i]) && inf_p[i] > 0.0f && inf_p[i] < 1.0f,
              "sigmoid range");
        CHECK(fabs((double)inf_p[i] - ref_p[i]) <= 1e-5, "sigmoid parity %u", i);
    }
    bm_gbdt_model_free(&m_cpu);
    bm_gbdt_model_free(&m_ref);

    // 3. General unbalanced non-heap tree (is_level_order = 0) parity.
    uint32_t g_toff[3] = {0u, 5u, 8u};
    int32_t g_sf[8] = {0, -1, 1, -1, -1, 2, -1, -1};
    uint8_t g_sb[8] = {1u, 0u, 2u, 0u, 0u, 3u, 0u, 0u};
    uint8_t g_dl[8] = {1u, 1u, 0u, 1u, 1u, 0u, 1u, 1u};
    float g_thr[8] = {0.2f, 0.0f, -0.3f, 0.0f, 0.0f, 0.5f, 0.0f, 0.0f};
    int32_t g_lc[8] = {2, -1, 3, -1, -1, 2, -1, -1}; // swapped child indices!
    int32_t g_rc[8] = {1, -1, 4, -1, -1, 1, -1, -1};
    float g_lv[8] = {0.0f, 0.7f, 0.0f, -0.4f, 1.1f, 0.0f, 0.3f, -0.9f};
    bm_gbdt_model g_mdl = {2u,   F,    3u,    8u,    BM_GBDT_OBJ_L2, 0.5f,
                           0.1f, 0.0,  0u,    g_toff, g_sf,           g_sb,
                           g_dl, g_thr, g_lc, g_rc,  g_lv};
    CHECK(bm_gbdt_model_check(&g_mdl) == BM_OK, "general model valid");
    CHECK(bm_cpu_gbdt_predict_f32(&prd, &g_mdl, x, inf_p, NULL) == BM_OK,
          "cpu predict general");
    ref_predict(N, F, 0u, &g_mdl, x, ref_p);
    for (uint32_t i = 0u; i < N; i++) {
        CHECK(fabs((double)inf_p[i] - ref_p[i]) <= 1e-5, "general pred %u", i);
    }

    free(x);
    free(y_l2);
    free(y_bin);
    free(edges);
    free(nb);
    free(x_col);
    free(p_cpu);
    free(p_ref);
    free(inf_p);
    free(ref_p);
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    const float *x;
    const float *edges;
    const uint32_t *nb;
    const uint8_t *x_col;
    const float *y;
    const bm_gbdt_model *mdl;
    uint32_t N;
    uint32_t F;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_thread(void *p)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)p;
    uint8_t *col = (uint8_t *)malloc((size_t)a->N * a->F);
    bm_gbdt_hist_bin *hb =
        (bm_gbdt_hist_bin *)malloc(bm_gbdt_hist_bytes(1u, a->F));
    float *pred = (float *)malloc((size_t)a->N * 4u);
    bm_gbdt_quantize_desc qd = {a->N, a->F, 0u};
    bm_gbdt_hist_desc hd = {a->N, a->F, a->N, 0u};
    bm_gbdt_predict_desc prd = {a->N, a->F, 0u, 0u};
    bm_gbdt_params par = {2u, 0u};
    for (int it = 0; it < 4; it++) {
        if (bm_cpu_gbdt_quantize_f32(&qd, a->x, a->edges, a->nb, col, NULL,
                                     &par) != BM_OK ||
            bm_cpu_gbdt_hist_f32(&hd, col, a->y, a->y, NULL, hb, &par) !=
                BM_OK ||
            bm_cpu_gbdt_predict_f32(&prd, a->mdl, a->x, pred, &par) != BM_OK) {
            a->fails++;
        }
    }
    free(col);
    free(hb);
    free(pred);
    return NULL;
}

static void test_cpu_tsan_4threads(void)
{
    uint64_t rng = 0x1150004ull;
    const uint32_t N = 512u, F = 8u;
    float *x = (float *)malloc((size_t)N * F * 4u);
    float *y = (float *)malloc((size_t)N * 4u);
    float *e = (float *)malloc((size_t)F * 256u * 4u);
    uint32_t *nb = (uint32_t *)malloc((size_t)F * 4u);
    uint8_t *xc = (uint8_t *)malloc((size_t)N * F);
    for (uint32_t i = 0u; i < N * F; i++) {
        x[i] = rng_f32(&rng, -1.0f, 1.0f);
    }
    for (uint32_t i = 0u; i < N; i++) {
        y[i] = rng_f32(&rng, 0.1f, 2.0f);
    }
    bm_gbdt_fit_bins_desc fd = {N, F, 32u, 0u};
    bm_gbdt_quantize_desc qd = {N, F, 0u};
    bm_gbdt_train_desc td = {N,    F,    3u,   3u,   BM_GBDT_OBJ_L2, 0.2f, 1.0f,
                             0.0f, 1.0f, 0.0f, 1u,   1.0f,           5ull, 0u};
    bm_gbdt_model mdl;
    CHECK(bm_cpu_gbdt_fit_bins_f32(&fd, x, e, nb, NULL) == BM_OK, "tsan fit");
    CHECK(bm_cpu_gbdt_quantize_f32(&qd, x, e, nb, xc, NULL, NULL) == BM_OK,
          "tsan quant");
    CHECK(bm_cpu_gbdt_train_f32(&td, xc, e, y, NULL, &mdl, NULL, NULL) == BM_OK,
          "tsan train");

    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t t = 0u; t < 4u; t++) {
        args[t] = (cpu_tsan_arg){t, x, e, nb, xc, y, &mdl, N, F, 0};
        pthread_create(&th[t], NULL, cpu_tsan_thread, &args[t]);
    }
    for (uint32_t t = 0u; t < 4u; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].fails == 0, "cpu tsan thread %u fails=%d", t,
              args[t].fails);
    }
    bm_gbdt_model_free(&mdl);
    free(x);
    free(y);
    free(e);
    free(nb);
    free(xc);
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU, Single-CB Canary, Private-Buffer, & TSan Suite
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0u ? bytes : 64u
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev,
                                       id<MTLCommandQueue> q, const void *src,
                                       size_t bytes)
{
    size_t len = bytes > 0u ? bytes : 64u;
    id<MTLBuffer> priv = [dev newBufferWithLength:len
                                          options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> stg = make_shared(dev, len);
        memcpy(stg.contents, src, bytes);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:stg
              sourceOffset:0u
                  toBuffer:priv
         destinationOffset:0u
                      size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return priv;
}

static void read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> priv, size_t off, void *dst,
                         size_t bytes)
{
    id<MTLBuffer> stg = make_shared(dev, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv
          sourceOffset:off
              toBuffer:stg
     destinationOffset:0u
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static void check_canary_buf(const uint8_t *p, size_t off, size_t len,
                             size_t total, const char *label)
{
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) {
            CHECK(0, "%s pre-canary clobbered at %zu (got 0x%02x)", label, i,
                  p[i]);
            return;
        }
    }
    for (size_t i = off + len; i < total; i++) {
        if (p[i] != 0xA5u) {
            CHECK(0, "%s post-canary clobbered at %zu (got 0x%02x)", label, i,
                  p[i]);
            return;
        }
    }
}

static void test_hw_parity_and_hetero(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_gbdt *eg = NULL, *eh = NULL, *ec = NULL, *ea = NULL;
    CHECK(bm_gpu_gbdt_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GBDT_GPU, &eg, msg, sizeof msg) == BM_OK,
          "create GPU: %s", msg);
    CHECK(bm_gpu_gbdt_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GBDT_HETERO, &eh, msg, sizeof msg) == BM_OK,
          "create HETERO: %s", msg);
    CHECK(bm_gpu_gbdt_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GBDT_CPU, &ec, msg, sizeof msg) == BM_OK,
          "create CPU: %s", msg);
    CHECK(bm_gpu_gbdt_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GBDT_AUTO, &ea, msg, sizeof msg) == BM_OK,
          "create AUTO: %s", msg);
    if (eg == NULL || eh == NULL || ec == NULL || ea == NULL) {
        bm_gpu_gbdt_free(eg);
        bm_gpu_gbdt_free(eh);
        bm_gpu_gbdt_free(ec);
        bm_gpu_gbdt_free(ea);
        return;
    }

    // Split setter validation.
    CHECK(bm_gpu_gbdt_set_split(eh, NAN) == BM_ERR_ARG, "split NaN");
    CHECK(bm_gpu_gbdt_set_split(eh, -0.1f) == BM_ERR_ARG, "split neg");
    CHECK(bm_gpu_gbdt_set_split(eh, 1.0f) == BM_ERR_ARG, "split 1.0");
    CHECK(bm_gpu_gbdt_set_split(eh, 0.5f) == BM_OK, "split 0.5");
    CHECK(bm_gpu_gbdt_set_split(eh, 0.0f) == BM_OK, "split 0.0 auto");

    // Odd shape N = 513, F = 37 tests odd multi-plane seams, non-multiple
    // features, extreme 0.01/0.99 splits, and full train/predict parity!
    uint64_t rng = 0x115A001ull;
    const uint32_t N = 513u, F = 37u;
    id<MTLBuffer> x_b = make_shared(dev, (size_t)N * F * 4u);
    id<MTLBuffer> e_b = make_shared(dev, (size_t)F * 256u * 4u);
    id<MTLBuffer> nb_b = make_shared(dev, (size_t)F * 4u);
    id<MTLBuffer> col_g = make_shared(dev, (size_t)N * F);
    id<MTLBuffer> row_g = make_shared(dev, (size_t)N * F);
    id<MTLBuffer> col_h = make_shared(dev, (size_t)N * F);
    id<MTLBuffer> row_h = make_shared(dev, (size_t)N * F);
    id<MTLBuffer> g_b = make_shared(dev, (size_t)N * 4u);
    id<MTLBuffer> h_b = make_shared(dev, (size_t)N * 4u);
    id<MTLBuffer> y_l2_b = make_shared(dev, (size_t)N * 4u);
    id<MTLBuffer> y_bin_b = make_shared(dev, (size_t)N * 4u);
    id<MTLBuffer> hist_g = make_shared(dev, bm_gbdt_hist_bytes(1u, F));
    id<MTLBuffer> hist_h = make_shared(dev, bm_gbdt_hist_bytes(1u, F));
    id<MTLBuffer> hist_sub = make_shared(dev, bm_gbdt_hist_bytes(1u, F));
    id<MTLBuffer> sp_g = make_shared(dev, BM_GBDT_SPLIT_RESULT_BYTES);
    id<MTLBuffer> idx_b = make_shared(dev, (size_t)N * 4u);
    id<MTLBuffer> pred_g = make_shared(dev, (size_t)N * 4u);
    id<MTLBuffer> pred_h = make_shared(dev, (size_t)N * 4u);

    float *xp = (float *)x_b.contents;
    float *gp = (float *)g_b.contents;
    float *hp = (float *)h_b.contents;
    float *yl2 = (float *)y_l2_b.contents;
    float *ybin = (float *)y_bin_b.contents;
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t f = 0u; f < F; f++) {
            xp[(size_t)i * F + f] =
                (rng_next(&rng) % 17u == 0u) ? NAN : rng_f32(&rng, -3.0f, 3.0f);
        }
        gp[i] = rng_f32(&rng, -4.0f, 4.0f);
        hp[i] = rng_f32(&rng, 0.1f, 1.5f);
        float a = isnan(xp[(size_t)i * F + 0u]) ? 0.0f : xp[(size_t)i * F + 0u];
        float b = isnan(xp[(size_t)i * F + 5u]) ? 0.0f : xp[(size_t)i * F + 5u];
        float s = 1.7f * a - 1.2f * b + 0.4f * a * b;
        yl2[i] = s + rng_f32(&rng, -0.1f, 0.1f);
        ybin[i] = s > 0.0f ? 1.0f : 0.0f;
    }

    bm_gbdt_fit_bins_desc fbd = {N, F, 64u, 0u};
    bm_gbdt_quantize_desc qd = {N, F, 0u};
    CHECK(bm_gpu_gbdt_fit_bins_f32(eg, &fbd, (__bridge void *)x_b,
                                   (__bridge void *)e_b, (__bridge void *)nb_b,
                                   NULL, NULL) == BM_OK,
          "gpu fit_bins");
    uint8_t *col_ref = (uint8_t *)malloc((size_t)N * F);
    uint8_t *row_ref = (uint8_t *)malloc((size_t)N * F);
    CHECK(bm_cpu_gbdt_quantize_f32(&qd, xp, (const float *)e_b.contents,
                                   (const uint32_t *)nb_b.contents, col_ref,
                                   row_ref, NULL) == BM_OK,
          "cpu quant ref");

    CHECK(bm_gpu_gbdt_quantize_f32(
              eg, &qd, (__bridge void *)x_b, (__bridge void *)e_b,
              (__bridge void *)nb_b, (__bridge void *)col_g,
              (__bridge void *)row_g, NULL, NULL) == BM_OK,
          "gpu quantize");
    CHECK(memcmp(col_g.contents, col_ref, (size_t)N * F) == 0,
          "gpu quant col exact");
    CHECK(memcmp(row_g.contents, row_ref, (size_t)N * F) == 0,
          "gpu quant row exact");

    // Extreme 0.01 and 0.99 HETERO splits on odd N = 513, F = 37 (col+row,
    // col-only, row-only)!
    const float extreme_fr[3] = {0.01f, 0.99f, 0.0f};
    for (int fi = 0; fi < 3; fi++) {
        CHECK(bm_gpu_gbdt_set_split(eh, extreme_fr[fi]) == BM_OK, "set split");
        memset(col_h.contents, 0xCC, (size_t)N * F);
        memset(row_h.contents, 0xCC, (size_t)N * F);
        CHECK(bm_gpu_gbdt_quantize_f32(
                  eh, &qd, (__bridge void *)x_b, (__bridge void *)e_b,
                  (__bridge void *)nb_b, (__bridge void *)col_h,
                  (__bridge void *)row_h, NULL, NULL) == BM_OK,
              "hetero quant col+row %.2f", extreme_fr[fi]);
        CHECK(memcmp(col_h.contents, col_ref, (size_t)N * F) == 0,
              "hetero quant col exact %.2f", extreme_fr[fi]);
        CHECK(memcmp(row_h.contents, row_ref, (size_t)N * F) == 0,
              "hetero quant row exact %.2f", extreme_fr[fi]);

        memset(row_h.contents, 0xCC, (size_t)N * F);
        CHECK(bm_gpu_gbdt_quantize_f32(
                  eh, &qd, (__bridge void *)x_b, (__bridge void *)e_b,
                  (__bridge void *)nb_b, NULL, (__bridge void *)row_h, NULL,
                  NULL) == BM_OK,
              "hetero quant row-only %.2f", extreme_fr[fi]);
        CHECK(memcmp(row_h.contents, row_ref, (size_t)N * F) == 0,
              "hetero quant row-only exact %.2f", extreme_fr[fi]);
    }

    // Histogram GPU + extreme 0.01/0.99 HETERO + subtraction + exact splits.
    bm_gbdt_hist_desc hd = {N, F, N, 0u};
    bm_gbdt_hist_bin *h_ref =
        (bm_gbdt_hist_bin *)malloc(bm_gbdt_hist_bytes(1u, F));
    CHECK(bm_cpu_gbdt_hist_f32(&hd, col_ref, gp, hp, NULL, h_ref, NULL) ==
              BM_OK,
          "cpu hist ref");
    CHECK(bm_gpu_gbdt_hist_f32(eg, &hd, (__bridge void *)col_g,
                               (__bridge void *)g_b, (__bridge void *)h_b, NULL,
                               (__bridge void *)hist_g, NULL, NULL) == BM_OK,
          "gpu hist");
    const bm_gbdt_hist_bin *hg = (const bm_gbdt_hist_bin *)hist_g.contents;
    for (uint32_t i = 0u; i < F * 256u; i++) {
        CHECK(hg[i].count == h_ref[i].count, "gpu hist count %u", i);
        CHECK(fabsf(hg[i].sum_g - h_ref[i].sum_g) <=
                  2e-5f * (1.0f + fabsf(h_ref[i].sum_g)),
              "gpu hist sum_g %u", i);
        CHECK(fabsf(hg[i].sum_h - h_ref[i].sum_h) <=
                  2e-5f * (1.0f + fabsf(h_ref[i].sum_h)),
              "gpu hist sum_h %u", i);
    }

    for (int fi = 0; fi < 3; fi++) {
        CHECK(bm_gpu_gbdt_set_split(eh, extreme_fr[fi]) == BM_OK, "set split");
        memset(hist_h.contents, 0xCC, bm_gbdt_hist_bytes(1u, F));
        CHECK(bm_gpu_gbdt_hist_f32(eh, &hd, (__bridge void *)col_g,
                                   (__bridge void *)g_b, (__bridge void *)h_b,
                                   NULL, (__bridge void *)hist_h, NULL,
                                   NULL) == BM_OK,
              "hetero hist %.2f", extreme_fr[fi]);
        const bm_gbdt_hist_bin *hh = (const bm_gbdt_hist_bin *)hist_h.contents;
        for (uint32_t i = 0u; i < F * 256u; i++) {
            CHECK(hh[i].count == h_ref[i].count, "hetero hist count %u", i);
            CHECK(fabsf(hh[i].sum_g - h_ref[i].sum_g) <=
                      2e-5f * (1.0f + fabsf(h_ref[i].sum_g)),
                  "hetero hist sum_g %u", i);
        }
    }

    // Split finding parity (exact bit-for-bit f64 vs CPU double!).
    bm_gbdt_split_desc sd = {1u, F, 1.5f, 0.2f, 1.0f, 0.01f, 2u, 0u};
    bm_gbdt_split_result sr_cpu;
    CHECK(bm_cpu_gbdt_find_splits_f32(&sd, hg, NULL, &sr_cpu, NULL) == BM_OK,
          "cpu split");
    CHECK(bm_gpu_gbdt_find_splits_f32(eg, &sd, (__bridge void *)hist_g, NULL,
                                      (__bridge void *)sp_g, NULL,
                                      NULL) == BM_OK,
          "gpu split");
    bm_gbdt_split_result sr_gpu =
        *(const bm_gbdt_split_result *)sp_g.contents;
    CHECK(sr_gpu.valid == sr_cpu.valid && sr_gpu.feature == sr_cpu.feature &&
              sr_gpu.bin == sr_cpu.bin &&
              sr_gpu.default_left == sr_cpu.default_left,
          "gpu split exact decision %d/%u/%u vs %d/%u/%u", sr_gpu.feature,
          sr_gpu.bin, sr_gpu.default_left, sr_cpu.feature, sr_cpu.bin,
          sr_cpu.default_left);
    CHECK(fabsf(sr_gpu.gain - sr_cpu.gain) <= 1e-6f * (1.0f + fabsf(sr_cpu.gain)),
          "gpu split gain");

    // Partition parity (disjoint & in-place) + hist_sub parity!
    uint32_t nl_cpu = 0u, nl_gpu = 0u;
    uint32_t *idx_ref = (uint32_t *)malloc((size_t)N * 4u);
    bm_gbdt_part_desc pd = {N, F, N, (uint32_t)sr_cpu.feature, sr_cpu.bin,
                            sr_cpu.default_left};
    CHECK(bm_cpu_gbdt_partition(&pd, col_ref, NULL, idx_ref, &nl_cpu, NULL) ==
              BM_OK,
          "cpu part");
    CHECK(bm_gpu_gbdt_partition(eg, &pd, (__bridge void *)col_g, NULL,
                                (__bridge void *)idx_b, &nl_gpu, NULL,
                                NULL) == BM_OK,
          "gpu part");
    CHECK(nl_gpu == nl_cpu && memcmp(idx_b.contents, idx_ref, N * 4u) == 0,
          "gpu part exact");
    // Verify GPU hist_sub against direct right-child histogram!
    id<MTLBuffer> hist_l_b = make_shared(dev, bm_gbdt_hist_bytes(1u, F));
    bm_gbdt_hist_desc hd_l = {N, F, nl_gpu, 0u};
    bm_gbdt_hist_desc hd_r = {N, F, N - nl_gpu, 0u};
    CHECK(bm_gpu_gbdt_hist_f32(eg, &hd_l, (__bridge void *)col_g,
                               (__bridge void *)g_b, (__bridge void *)h_b,
                               (__bridge void *)idx_b, (__bridge void *)hist_l_b,
                               NULL, NULL) == BM_OK,
          "gpu hist left");
    CHECK(bm_gpu_gbdt_hist_sub_f32(eg, F, (__bridge void *)hist_g,
                                   (__bridge void *)hist_l_b,
                                   (__bridge void *)hist_sub, NULL,
                                   NULL) == BM_OK,
          "gpu hist_sub");
    bm_gbdt_hist_bin *hr_ref =
        (bm_gbdt_hist_bin *)malloc(bm_gbdt_hist_bytes(1u, F));
    CHECK(bm_cpu_gbdt_hist_f32(&hd_r, col_ref, gp, hp, idx_ref + nl_cpu, hr_ref,
                               NULL) == BM_OK,
          "cpu hist right ref");
    const bm_gbdt_hist_bin *hsubp = (const bm_gbdt_hist_bin *)hist_sub.contents;
    for (uint32_t i = 0u; i < F * 256u; i++) {
        CHECK(hsubp[i].count == hr_ref[i].count, "gpu sub count %u", i);
        CHECK(fabsf(hsubp[i].sum_g - hr_ref[i].sum_g) <=
                  2e-5f * (1.0f + fabsf(hg[i].sum_g)),
              "gpu sub sum_g %u", i);
    }
    free(hr_ref);
    // In-place partition on GPU!
    uint32_t nl_ip = 0u;
    bm_gbdt_part_desc pd_ip = {N, F, nl_gpu, 0u, 20u, 1u};
    uint32_t *idx_ip_ref = (uint32_t *)malloc((size_t)nl_gpu * 4u);
    memcpy(idx_ip_ref, idx_ref, nl_gpu * 4u);
    CHECK(bm_cpu_gbdt_partition(&pd_ip, col_ref, idx_ip_ref, idx_ip_ref, &nl_ip,
                                NULL) == BM_OK,
          "cpu part in-place");
    uint32_t nl_ip_g = 0u;
    CHECK(bm_gpu_gbdt_partition(eg, &pd_ip, (__bridge void *)col_g,
                                (__bridge void *)idx_b, (__bridge void *)idx_b,
                                &nl_ip_g, NULL, NULL) == BM_OK,
          "gpu part in-place");
    CHECK(nl_ip_g == nl_ip &&
              memcmp(idx_b.contents, idx_ip_ref, nl_ip * 4u) == 0,
          "gpu part in-place exact");

    // End-to-end GPU Trainer parity (L2 AND Logistic) vs pure-double reference!
    for (int oi = 0; oi < 2; oi++) {
        bm_gbdt_train_desc td = {
            N,    F,    5u,   4u,
            oi == 0 ? BM_GBDT_OBJ_L2 : BM_GBDT_OBJ_LOGISTIC,
            0.25f, 1.0f, 0.1f, 1.0f, 0.0f, 2u, 0.75f, 115ull + (uint64_t)oi, 0u};
        id<MTLBuffer> yb = oi == 0 ? y_l2_b : y_bin_b;
        bm_gbdt_model mg, mref;
        float *pref = (float *)malloc((size_t)N * 4u);
        CHECK(bm_gpu_gbdt_train_f32(eg, &td, (__bridge void *)col_g,
                                    (__bridge void *)e_b, (__bridge void *)yb,
                                    NULL, &mg, (__bridge void *)pred_g, NULL,
                                    NULL) == BM_OK,
              "gpu train obj=%d", oi);
        ref_train(&td, col_ref, (const float *)e_b.contents,
                  (const float *)yb.contents, NULL, &mref, pref, NULL);
        CHECK(bm_gbdt_model_check(&mg) == BM_OK, "gpu model check obj=%d", oi);
        CHECK(memcmp(mg.split_feature, mref.split_feature,
                     mg.total_nodes * 4u) == 0,
              "gpu train split_feature bit-exact obj=%d", oi);
        CHECK(memcmp(mg.split_bin, mref.split_bin, mg.total_nodes) == 0,
              "gpu train split_bin bit-exact obj=%d", oi);
        CHECK(memcmp(mg.default_left, mref.default_left, mg.total_nodes) == 0,
              "gpu train default_left bit-exact obj=%d", oi);
        CHECK(fabs(mg.train_loss - mref.train_loss) <= 1e-5,
              "gpu train_loss obj=%d got=%.6f ref=%.6f", oi, mg.train_loss,
              mref.train_loss);
        const float *pg = (const float *)pred_g.contents;
        for (uint32_t i = 0u; i < N; i++) {
            CHECK(fabsf(pg[i] - pref[i]) <= 2e-4f * (1.0f + fabsf(pref[i])),
                  "gpu train pred obj=%d i=%u", oi, i);
        }

        // Forest inference parity (GPU + extreme 0.01/0.99 HETERO + sigmoid)!
        bm_gbdt_predict_desc prd = {N, F, (uint32_t)oi, 0u};
        double *rpred = (double *)malloc((size_t)N * 8u);
        ref_predict(N, F, (uint32_t)oi, &mg, xp, rpred);
        CHECK(bm_gpu_gbdt_predict_f32(eg, &prd, &mg, (__bridge void *)x_b,
                                      (__bridge void *)pred_g, NULL,
                                      NULL) == BM_OK,
              "gpu predict obj=%d", oi);
        for (uint32_t i = 0u; i < N; i++) {
            CHECK(fabs((double)pg[i] - rpred[i]) <=
                      2e-5 * (1.0 + fabs(rpred[i])),
                  "gpu predict parity obj=%d i=%u", oi, i);
        }
        for (int fi = 0; fi < 3; fi++) {
            CHECK(bm_gpu_gbdt_set_split(eh, extreme_fr[fi]) == BM_OK, "split");
            memset(pred_h.contents, 0xCC, (size_t)N * 4u);
            CHECK(bm_gpu_gbdt_predict_f32(eh, &prd, &mg, (__bridge void *)x_b,
                                          (__bridge void *)pred_h, NULL,
                                          NULL) == BM_OK,
                  "hetero predict %.2f", extreme_fr[fi]);
            const float *ph = (const float *)pred_h.contents;
            for (uint32_t i = 0u; i < N; i++) {
                CHECK(fabs((double)ph[i] - rpred[i]) <=
                          2e-5 * (1.0 + fabs(rpred[i])),
                      "hetero predict parity %.2f i=%u", extreme_fr[fi], i);
            }
        }
        free(rpred);
        free(pref);
        bm_gbdt_model_free(&mg);
        bm_gbdt_model_free(&mref);
    }

    // Wide-F (F = 141 > 128) GPU + HETERO predict path + shape-key reuse!
    {
        const uint32_t NW = 513u, FW = 141u;
        id<MTLBuffer> xw = make_shared(dev, (size_t)NW * FW * 4u);
        id<MTLBuffer> pw_g = make_shared(dev, (size_t)NW * 4u);
        id<MTLBuffer> pw_h = make_shared(dev, (size_t)NW * 4u);
        float *xwp = (float *)xw.contents;
        for (uint32_t i = 0u; i < NW * FW; i++) {
            xwp[i] = rng_f32(&rng, -2.0f, 2.0f);
        }
        // Build a synthetic 4-tree depth-4 flat model referencing features up to 140.
        uint32_t npt = 31u, tot = 4u * npt;
        uint32_t *toff = (uint32_t *)malloc(5u * 4u);
        int32_t *sf = (int32_t *)malloc(tot * 4u);
        uint8_t *sb = (uint8_t *)calloc(tot, 1u);
        uint8_t *dl = (uint8_t *)malloc(tot);
        float *thr = (float *)calloc(tot, 4u);
        int32_t *lc = (int32_t *)malloc(tot * 4u);
        int32_t *rc = (int32_t *)malloc(tot * 4u);
        float *lv = (float *)calloc(tot, 4u);
        for (uint32_t t = 0u; t <= 4u; t++) {
            toff[t] = t * npt;
        }
        for (uint32_t t = 0u; t < 4u; t++) {
            for (uint32_t u = 0u; u < npt; u++) {
                uint32_t gi = t * npt + u;
                dl[gi] = (uint8_t)(u & 1u);
                if (u < 15u) {
                    sf[gi] = (int32_t)((t * 31u + u * 9u) % FW);
                    thr[gi] = rng_f32(&rng, -1.0f, 1.0f);
                    lc[gi] = (int32_t)(2u * u + 1u);
                    rc[gi] = (int32_t)(2u * u + 2u);
                } else {
                    sf[gi] = -1;
                    lc[gi] = -1;
                    rc[gi] = -1;
                    lv[gi] = rng_f32(&rng, -0.5f, 0.5f);
                }
            }
        }
        bm_gbdt_model mw = {4u,   FW,   4u,   tot,  BM_GBDT_OBJ_L2, 0.25f,
                            0.1f, 0.0,  1u,   toff, sf,             sb,
                            dl,   thr,  lc,   rc,   lv};
        double *rw = (double *)malloc((size_t)NW * 8u);
        ref_predict(NW, FW, 0u, &mw, xwp, rw);
        bm_gbdt_predict_desc pdw = {NW, FW, 0u, 0u};
        CHECK(bm_gpu_gbdt_predict_f32(eg, &pdw, &mw, (__bridge void *)xw,
                                      (__bridge void *)pw_g, NULL,
                                      NULL) == BM_OK,
              "gpu wide predict");
        CHECK(bm_gpu_gbdt_set_split(eh, 0.0f) == BM_OK, "auto split");
        // Shape-key reuse: call twice to exercise recalibration on new shape!
        for (int c = 0; c < 3; c++) {
            CHECK(bm_gpu_gbdt_predict_f32(eh, &pdw, &mw, (__bridge void *)xw,
                                          (__bridge void *)pw_h, NULL,
                                          NULL) == BM_OK,
                  "hetero wide predict call %d", c);
        }
        const float *pgw = (const float *)pw_g.contents;
        const float *phw = (const float *)pw_h.contents;
        for (uint32_t i = 0u; i < NW; i++) {
            CHECK(fabs((double)pgw[i] - rw[i]) <= 2e-5, "gpu wide pred %u", i);
            CHECK(fabs((double)phw[i] - rw[i]) <= 2e-5, "hetero wide pred %u",
                  i);
        }
        free(rw);
        bm_gbdt_model_free(&mw);
    }

    free(col_ref);
    free(row_ref);
    free(h_ref);
    free(idx_ref);
    free(idx_ip_ref);
    bm_gpu_gbdt_free(eg);
    bm_gpu_gbdt_free(eh);
    bm_gpu_gbdt_free(ec);
    bm_gpu_gbdt_free(ea);
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_gbdt *eg = NULL;
    CHECK(bm_gpu_gbdt_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GBDT_GPU, &eg, msg, sizeof msg) == BM_OK,
          "create for encode: %s", msg);
    if (eg == NULL) {
        return;
    }

    uint64_t rng = 0x115B001ull;
    const uint32_t N = 257u, F = 9u;
    const size_t x_off = 128u, e_off = 64u, nb_off = 32u;
    const size_t col_off = 37u, row_off = 53u; // odd 1-byte offsets!
    const size_t g_off = 44u, h_off = 68u;
    const size_t hist_off = 84u, hsub_off = 92u;
    const size_t sp_off = 48u, out_idx_off = 76u, nl_off = 36u;
    const size_t pm_off = 64u, pred_off = 52u;
    const size_t pad = 256u;

    size_t nf = (size_t)N * F;
    size_t h_bytes = bm_gbdt_hist_bytes(1u, F);
    id<MTLBuffer> xb = make_shared(dev, x_off + nf * 4u + pad);
    id<MTLBuffer> eb = make_shared(dev, e_off + (size_t)F * 256u * 4u + pad);
    id<MTLBuffer> nbb = make_shared(dev, nb_off + (size_t)F * 4u + pad);
    id<MTLBuffer> colb = make_shared(dev, col_off + nf + pad);
    id<MTLBuffer> rowb = make_shared(dev, row_off + nf + pad);
    id<MTLBuffer> gb = make_shared(dev, g_off + (size_t)N * 4u + pad);
    id<MTLBuffer> hb = make_shared(dev, h_off + (size_t)N * 4u + pad);
    id<MTLBuffer> hist1 = make_shared(dev, hist_off + h_bytes + pad);
    id<MTLBuffer> hist2 = make_shared(dev, hsub_off + h_bytes + pad);
    id<MTLBuffer> spb =
        make_shared(dev, sp_off + BM_GBDT_SPLIT_RESULT_BYTES + pad);
    id<MTLBuffer> out_idx = make_shared(dev, out_idx_off + (size_t)N * 4u + pad);
    id<MTLBuffer> nlb =
        make_shared(dev, nl_off + BM_GBDT_PART_COUNT_BYTES + pad);
    id<MTLBuffer> predb = make_shared(dev, pred_off + (size_t)N * 4u + pad);

    // Fill all outputs with 0xA5 canaries!
    memset(colb.contents, 0xA5, colb.length);
    memset(rowb.contents, 0xA5, rowb.length);
    memset(hist1.contents, 0xA5, hist1.length);
    memset(hist2.contents, 0xA5, hist2.length);
    memset(spb.contents, 0xA5, spb.length);
    memset(out_idx.contents, 0xA5, out_idx.length);
    memset(nlb.contents, 0xA5, nlb.length);
    memset(predb.contents, 0xA5, predb.length);

    float *xp = (float *)((uint8_t *)xb.contents + x_off);
    float *ep = (float *)((uint8_t *)eb.contents + e_off);
    uint32_t *nbp = (uint32_t *)((uint8_t *)nbb.contents + nb_off);
    float *gp = (float *)((uint8_t *)gb.contents + g_off);
    float *hp = (float *)((uint8_t *)hb.contents + h_off);
    for (uint32_t i = 0u; i < N * F; i++) {
        xp[i] = (rng_next(&rng) % 15u == 0u) ? NAN : rng_f32(&rng, -2.0f, 2.0f);
    }
    for (uint32_t i = 0u; i < N; i++) {
        gp[i] = rng_f32(&rng, -3.0f, 3.0f);
        hp[i] = rng_f32(&rng, 0.2f, 1.0f);
    }
    bm_gbdt_fit_bins_desc fd = {N, F, 32u, 0u};
    CHECK(bm_cpu_gbdt_fit_bins_f32(&fd, xp, ep, nbp, NULL) == BM_OK, "fit");

    // Train a small model and pack it at pm_off.
    uint8_t *col_ref = (uint8_t *)malloc(nf);
    bm_gbdt_quantize_desc qd = {N, F, 0u};
    CHECK(bm_cpu_gbdt_quantize_f32(&qd, xp, ep, nbp, col_ref, NULL, NULL) ==
              BM_OK,
          "ref quant");
    bm_gbdt_train_desc td = {N,    F,    3u,   3u,   BM_GBDT_OBJ_L2, 0.2f, 1.0f,
                             0.0f, 1.0f, 0.0f, 1u,   1.0f,           11ull, 0u};
    bm_gbdt_model mdl;
    CHECK(bm_cpu_gbdt_train_f32(&td, col_ref, ep, gp, NULL, &mdl, NULL, NULL) ==
              BM_OK,
          "train for encode");
    size_t p_sz = bm_gbdt_packed_model_bytes(&mdl);
    id<MTLBuffer> pmb = make_shared(dev, pm_off + p_sz + pad);
    CHECK(bm_gbdt_pack_model(&mdl, (uint8_t *)pmb.contents + pm_off, p_sz) ==
              BM_OK,
          "pack model");

    // Chain ALL 6 public _encode APIs inside ONE SINGLE MTLCommandBuffer!
    bm_gbdt_hist_desc hd = {N, F, N, 0u};
    bm_gbdt_split_desc sd = {1u, F, 1.0f, 0.0f, 1.0f, 0.0f, 1u, 0u};
    bm_gbdt_part_desc pd = {N, F, N, 0u, 10u, 1u};
    bm_gbdt_predict_desc prd = {N, F, 0u, 0u};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_gbdt_quantize_f32_encode(
              eg, (__bridge void *)cb, &qd, (__bridge void *)xb, x_off,
              (__bridge void *)eb, e_off, (__bridge void *)nbb, nb_off,
              (__bridge void *)colb, col_off, (__bridge void *)rowb,
              row_off) == BM_OK,
          "encode quant");
    CHECK(bm_gpu_gbdt_hist_f32_encode(
              eg, (__bridge void *)cb, &hd, (__bridge void *)colb, col_off,
              (__bridge void *)gb, g_off, (__bridge void *)hb, h_off, NULL, 0u,
              (__bridge void *)hist1, hist_off) == BM_OK,
          "encode hist");
    CHECK(bm_gpu_gbdt_hist_sub_f32_encode(
              eg, (__bridge void *)cb, F, (__bridge void *)hist1, hist_off,
              (__bridge void *)hist1, hist_off, (__bridge void *)hist2,
              hsub_off) == BM_OK,
          "encode hist_sub");
    CHECK(bm_gpu_gbdt_find_splits_f32_encode(
              eg, (__bridge void *)cb, &sd, (__bridge void *)hist1, hist_off,
              NULL, 0u, (__bridge void *)spb, sp_off) == BM_OK,
          "encode find_splits");
    CHECK(bm_gpu_gbdt_partition_encode(
              eg, (__bridge void *)cb, &pd, (__bridge void *)colb, col_off,
              NULL, 0u, (__bridge void *)out_idx, out_idx_off,
              (__bridge void *)nlb, nl_off) == BM_OK,
          "encode partition");
    CHECK(bm_gpu_gbdt_predict_f32_encode(
              eg, (__bridge void *)cb, &prd, (__bridge void *)pmb, pm_off,
              (__bridge void *)xb, x_off, (__bridge void *)predb,
              pred_off) == BM_OK,
          "encode predict");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB status");

    // Verify 0xA5 canaries immediately before off and right at off + documented_bytes!
    check_canary_buf((const uint8_t *)colb.contents, col_off, nf, colb.length,
                     "quant col");
    check_canary_buf((const uint8_t *)rowb.contents, row_off, nf, rowb.length,
                     "quant row");
    check_canary_buf((const uint8_t *)hist1.contents, hist_off, h_bytes,
                     hist1.length, "hist");
    check_canary_buf((const uint8_t *)hist2.contents, hsub_off, h_bytes,
                     hist2.length, "hist_sub");
    check_canary_buf((const uint8_t *)spb.contents, sp_off,
                     BM_GBDT_SPLIT_RESULT_BYTES, spb.length, "find_splits");
    check_canary_buf((const uint8_t *)out_idx.contents, out_idx_off, N * 4u,
                     out_idx.length, "part out_idx");
    check_canary_buf((const uint8_t *)nlb.contents, nl_off,
                     BM_GBDT_PART_COUNT_BYTES, nlb.length, "part n_left");
    check_canary_buf((const uint8_t *)predb.contents, pred_off, N * 4u,
                     predb.length, "predict");

    // Verify chained values are exact!
    CHECK(memcmp((const uint8_t *)colb.contents + col_off, col_ref, nf) == 0,
          "chained quant exact");
    const bm_gbdt_hist_bin *h2 =
        (const bm_gbdt_hist_bin *)((const uint8_t *)hist2.contents + hsub_off);
    for (uint32_t i = 0u; i < F * 256u; i++) {
        CHECK(h2[i].count == 0u && h2[i].sum_g == 0.0f && h2[i].sum_h == 0.0f,
              "H - H == 0 at %u", i);
    }

    // All-private single-CB _encode verification!
    id<MTLBuffer> px = make_private_copy(dev, q, xp, nf * 4u);
    id<MTLBuffer> pe = make_private_copy(dev, q, ep, (size_t)F * 256u * 4u);
    id<MTLBuffer> pnb = make_private_copy(dev, q, nbp, (size_t)F * 4u);
    id<MTLBuffer> pcol = make_private_copy(dev, q, NULL, nf);
    id<MTLBuffer> ppm =
        make_private_copy(dev, q, (const uint8_t *)pmb.contents + pm_off, p_sz);
    id<MTLBuffer> ppred = make_private_copy(dev, q, NULL, N * 4u);
    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK(bm_gpu_gbdt_quantize_f32_encode(
              eg, (__bridge void *)cb2, &qd, (__bridge void *)px, 0u,
              (__bridge void *)pe, 0u, (__bridge void *)pnb, 0u,
              (__bridge void *)pcol, 0u, NULL, 0u) == BM_OK,
          "all-priv quant encode");
    CHECK(bm_gpu_gbdt_predict_f32_encode(
              eg, (__bridge void *)cb2, &prd, (__bridge void *)ppm, 0u,
              (__bridge void *)px, 0u, (__bridge void *)ppred, 0u) == BM_OK,
          "all-priv predict encode");
    [cb2 commit];
    [cb2 waitUntilCompleted];
    CHECK(cb2.status == MTLCommandBufferStatusCompleted, "all-priv CB ok");
    uint8_t *got_pcol = (uint8_t *)malloc(nf);
    read_private(dev, q, pcol, 0u, got_pcol, nf);
    CHECK(memcmp(got_pcol, col_ref, nf) == 0, "all-priv quant output exact");

    // Malformed packed model headers on shared buffers must fail with
    // BM_ERR_FORMAT on both sync predict and _encode (never launch an OOB or
    // divide-by-zero kernel).
    id<MTLBuffer> bad_pm = make_shared(dev, pm_off + p_sz + pad);
    uint8_t *bad_base = (uint8_t *)bad_pm.contents + pm_off;
    id<MTLCommandBuffer> cb_bad = [q commandBuffer];
    // 1) Corrupted nodes_per_tree = 0 (would divide by zero in wide kernel).
    memcpy(bad_base, (const uint8_t *)pmb.contents + pm_off, p_sz);
    uint32_t zero_u32 = 0u;
    memcpy(bad_base + 24u, &zero_u32, sizeof zero_u32);
    CHECK(bm_gpu_gbdt_predict_f32_encode(
              eg, (__bridge void *)cb_bad, &prd, (__bridge void *)bad_pm,
              pm_off, (__bridge void *)xb, x_off, (__bridge void *)predb,
              pred_off) == BM_ERR_FORMAT,
          "malformed nodes_per_tree=0 encode rejected");
    memmove(bad_pm.contents, bad_base, p_sz);
    CHECK(bm_gpu_gbdt_predict_packed_f32(
              eg, &prd, (__bridge void *)bad_pm, (__bridge void *)xb,
              (__bridge void *)predb, NULL, NULL) == BM_ERR_FORMAT,
          "malformed nodes_per_tree=0 sync rejected");
    // 2) Corrupted nodes_byte_off != 64 on level-order packed model.
    memcpy(bad_base, (const uint8_t *)pmb.contents + pm_off, p_sz);
    uint32_t bogus_off = 16u;
    memcpy(bad_base + 40u, &bogus_off, sizeof bogus_off);
    CHECK(bm_gpu_gbdt_predict_f32_encode(
              eg, (__bridge void *)cb_bad, &prd, (__bridge void *)bad_pm,
              pm_off, (__bridge void *)xb, x_off, (__bridge void *)predb,
              pred_off) == BM_ERR_FORMAT,
          "malformed nodes_byte_off encode rejected");
    // 3) Corrupted tree_offsets on a general (non-level-order) packed model.
    bm_gbdt_model gen_m;
    memset(&gen_m, 0, sizeof gen_m);
    uint32_t goff[2] = {0u, 3u};
    int32_t gfeat[3] = {0, -1, -1};
    float gthr[3] = {0.0f, 0.0f, 0.0f};
    int32_t glc[3] = {1, -1, -1};
    int32_t grc[3] = {2, -1, -1};
    uint8_t gbin[3] = {0u, 0u, 0u};
    uint8_t gdl[3] = {1u, 0u, 0u};
    float glv[3] = {0.0f, 1.0f, 2.0f};
    gen_m.n_trees = 1u;
    gen_m.n_features = F;
    gen_m.max_depth = 1u;
    gen_m.total_nodes = 3u;
    gen_m.is_level_order = 0u;
    gen_m.objective = BM_GBDT_OBJ_L2;
    gen_m.base_score = 0.0f;
    gen_m.tree_offsets = goff;
    gen_m.split_feature = gfeat;
    gen_m.split_bin = gbin;
    gen_m.split_threshold = gthr;
    gen_m.left_child = glc;
    gen_m.right_child = grc;
    gen_m.default_left = gdl;
    gen_m.leaf_value = glv;
    size_t gp_sz = bm_gbdt_packed_model_bytes(&gen_m);
    id<MTLBuffer> bad_gpm = make_shared(dev, gp_sz + pad);
    CHECK(bm_gbdt_pack_model(&gen_m, bad_gpm.contents, gp_sz) == BM_OK,
          "pack gen for malformed check");
    uint32_t bad_toff1 = 99u;
    memcpy((uint8_t *)bad_gpm.contents + 68u, &bad_toff1, sizeof bad_toff1);
    CHECK(bm_gpu_gbdt_predict_packed_f32(
              eg, &prd, (__bridge void *)bad_gpm, (__bridge void *)xb,
              (__bridge void *)predb, NULL, NULL) == BM_ERR_FORMAT,
          "malformed general toff sync rejected");
    CHECK(bm_gpu_gbdt_predict_f32_encode(
              eg, (__bridge void *)cb_bad, &prd, (__bridge void *)bad_gpm, 0u,
              (__bridge void *)xb, x_off, (__bridge void *)predb,
              pred_off) == BM_ERR_FORMAT,
          "malformed general toff encode rejected");

    free(got_pcol);
    free(col_ref);
    bm_gbdt_model_free(&mdl);
    bm_gpu_gbdt_free(eg);
}

static void test_hw_every_slot_private_matrix(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_gbdt *eng[4] = {NULL, NULL, NULL, NULL};
    const bm_gbdt_mode modes[4] = {BM_GBDT_CPU, BM_GBDT_HETERO, BM_GBDT_GPU,
                                   BM_GBDT_AUTO};
    for (int m = 0; m < 4; m++) {
        CHECK(bm_gpu_gbdt_create((__bridge void *)dev, (__bridge void *)q,
                                 modes[m], &eng[m], msg, sizeof msg) == BM_OK,
              "create mode %d: %s", m, msg);
        if (eng[m] == NULL) {
            for (int k = 0; k < m; k++) {
                bm_gpu_gbdt_free(eng[k]);
            }
            return;
        }
    }

    const uint32_t N = 128u, F = 8u;
    size_t nf = (size_t)N * F;
    size_t h_bytes = bm_gbdt_hist_bytes(1u, F);
    uint64_t rng = 0x115C001ull;

    id<MTLBuffer> s_x = make_shared(dev, nf * 4u);
    id<MTLBuffer> s_e = make_shared(dev, (size_t)F * 256u * 4u);
    id<MTLBuffer> s_nb = make_shared(dev, (size_t)F * 4u);
    id<MTLBuffer> s_col = make_shared(dev, nf);
    id<MTLBuffer> s_row = make_shared(dev, nf);
    id<MTLBuffer> s_g = make_shared(dev, N * 4u);
    id<MTLBuffer> s_h = make_shared(dev, N * 4u);
    id<MTLBuffer> s_idx = make_shared(dev, N * 4u);
    id<MTLBuffer> s_idx2 = make_shared(dev, N * 4u);
    id<MTLBuffer> s_h1 = make_shared(dev, h_bytes);
    id<MTLBuffer> s_h2 = make_shared(dev, h_bytes);
    id<MTLBuffer> s_h3 = make_shared(dev, h_bytes);
    id<MTLBuffer> s_mask = make_shared(dev, F);
    id<MTLBuffer> s_sp = make_shared(dev, BM_GBDT_SPLIT_RESULT_BYTES);
    id<MTLBuffer> s_pred = make_shared(dev, N * 4u);

    float *xp = (float *)s_x.contents;
    float *gp = (float *)s_g.contents;
    float *hp = (float *)s_h.contents;
    uint32_t *ip = (uint32_t *)s_idx.contents;
    for (uint32_t i = 0u; i < N * F; i++) {
        xp[i] = rng_f32(&rng, -2.0f, 2.0f);
    }
    for (uint32_t i = 0u; i < N; i++) {
        gp[i] = rng_f32(&rng, -2.0f, 2.0f);
        hp[i] = 1.0f;
        ip[i] = i;
    }
    memset(s_mask.contents, 1, F);
    bm_gbdt_fit_bins_desc fd = {N, F, 16u, 0u};
    bm_gbdt_quantize_desc qd = {N, F, 0u};
    bm_gbdt_hist_desc hd = {N, F, N, 0u};
    bm_gbdt_split_desc sd = {1u, F, 1.0f, 0.0f, 1.0f, 0.0f, 1u, 0u};
    bm_gbdt_part_desc pd = {N, F, N, 0u, 5u, 1u};
    bm_gbdt_train_desc td = {N,    F,    2u,   3u,   BM_GBDT_OBJ_L2, 0.2f, 1.0f,
                             0.0f, 1.0f, 0.0f, 1u,   1.0f,           3ull, 0u};
    bm_gbdt_predict_desc prd = {N, F, 0u, 0u};

    CHECK(bm_cpu_gbdt_fit_bins_f32(&fd, xp, (float *)s_e.contents,
                                   (uint32_t *)s_nb.contents, NULL) == BM_OK,
          "prep fit");
    CHECK(bm_cpu_gbdt_quantize_f32(
              &qd, xp, (const float *)s_e.contents,
              (const uint32_t *)s_nb.contents, (uint8_t *)s_col.contents,
              (uint8_t *)s_row.contents, NULL) == BM_OK,
          "prep quant");
    CHECK(bm_cpu_gbdt_hist_f32(&hd, (const uint8_t *)s_col.contents, gp, hp, ip,
                               (bm_gbdt_hist_bin *)s_h1.contents,
                               NULL) == BM_OK,
          "prep hist");
    memcpy(s_h2.contents, s_h1.contents, h_bytes);
    bm_gbdt_model ref_m;
    CHECK(bm_cpu_gbdt_train_f32(&td, (const uint8_t *)s_col.contents,
                                (const float *)s_e.contents, gp,
                                (const uint8_t *)s_mask.contents, &ref_m, NULL,
                                NULL) == BM_OK,
          "prep train");
    size_t pm_sz = bm_gbdt_packed_model_bytes(&ref_m);
    id<MTLBuffer> s_pm = make_shared(dev, pm_sz);
    CHECK(bm_gbdt_pack_model(&ref_m, s_pm.contents, pm_sz) == BM_OK, "prep pm");

    id<MTLBuffer> p_x = make_private_copy(dev, q, s_x.contents, nf * 4u);
    id<MTLBuffer> p_e =
        make_private_copy(dev, q, s_e.contents, (size_t)F * 256u * 4u);
    id<MTLBuffer> p_nb = make_private_copy(dev, q, s_nb.contents, F * 4u);
    id<MTLBuffer> p_col = make_private_copy(dev, q, s_col.contents, nf);
    id<MTLBuffer> p_row = make_private_copy(dev, q, s_row.contents, nf);
    id<MTLBuffer> p_g = make_private_copy(dev, q, s_g.contents, N * 4u);
    id<MTLBuffer> p_h = make_private_copy(dev, q, s_h.contents, N * 4u);
    id<MTLBuffer> p_idx = make_private_copy(dev, q, s_idx.contents, N * 4u);
    id<MTLBuffer> p_idx2 = make_private_copy(dev, q, NULL, N * 4u);
    id<MTLBuffer> p_h1 = make_private_copy(dev, q, s_h1.contents, h_bytes);
    id<MTLBuffer> p_h2 = make_private_copy(dev, q, s_h2.contents, h_bytes);
    id<MTLBuffer> p_h3 = make_private_copy(dev, q, NULL, h_bytes);
    id<MTLBuffer> p_mask = make_private_copy(dev, q, s_mask.contents, F);
    id<MTLBuffer> p_sp =
        make_private_copy(dev, q, NULL, BM_GBDT_SPLIT_RESULT_BYTES);
    id<MTLBuffer> p_pm = make_private_copy(dev, q, s_pm.contents, pm_sz);
    id<MTLBuffer> p_pred = make_private_copy(dev, q, NULL, N * 4u);

    for (int m = 0; m < 4; m++) {
        bm_status expect = (m < 2) ? BM_ERR_ARG : BM_OK;
        // 1. fit_bins: 3 slots
        for (int s = 0; s < 3; s++) {
            bm_status st = bm_gpu_gbdt_fit_bins_f32(
                eng[m], &fd, (__bridge void *)(s == 0 ? p_x : s_x),
                (__bridge void *)(s == 1 ? p_e : s_e),
                (__bridge void *)(s == 2 ? p_nb : s_nb), NULL, NULL);
            CHECK(st == expect, "fit_bins m=%d slot=%d got=%d exp=%d", m, s,
                  (int)st, (int)expect);
        }
        // 2. quantize: 5 slots (including both x_bin_col and x_bin_row!)
        for (int s = 0; s < 5; s++) {
            bm_status st = bm_gpu_gbdt_quantize_f32(
                eng[m], &qd, (__bridge void *)(s == 0 ? p_x : s_x),
                (__bridge void *)(s == 1 ? p_e : s_e),
                (__bridge void *)(s == 2 ? p_nb : s_nb),
                (__bridge void *)(s == 3 ? p_col : s_col),
                (__bridge void *)(s == 4 ? p_row : s_row), NULL, NULL);
            CHECK(st == expect, "quant m=%d slot=%d got=%d exp=%d", m, s,
                  (int)st, (int)expect);
        }
        // 3. hist: 5 slots (including optional sample_idx!)
        for (int s = 0; s < 5; s++) {
            bm_status st = bm_gpu_gbdt_hist_f32(
                eng[m], &hd, (__bridge void *)(s == 0 ? p_col : s_col),
                (__bridge void *)(s == 1 ? p_g : s_g),
                (__bridge void *)(s == 2 ? p_h : s_h),
                (__bridge void *)(s == 3 ? p_idx : s_idx),
                (__bridge void *)(s == 4 ? p_h3 : s_h3), NULL, NULL);
            CHECK(st == expect, "hist m=%d slot=%d got=%d exp=%d", m, s,
                  (int)st, (int)expect);
        }
        // 4. hist_sub: 3 slots
        for (int s = 0; s < 3; s++) {
            bm_status st = bm_gpu_gbdt_hist_sub_f32(
                eng[m], F, (__bridge void *)(s == 0 ? p_h1 : s_h1),
                (__bridge void *)(s == 1 ? p_h2 : s_h2),
                (__bridge void *)(s == 2 ? p_h3 : s_h3), NULL, NULL);
            CHECK(st == expect, "hist_sub m=%d slot=%d got=%d exp=%d", m, s,
                  (int)st, (int)expect);
        }
        // 5. find_splits: 3 slots (including optional feature_mask!)
        for (int s = 0; s < 3; s++) {
            bm_status st = bm_gpu_gbdt_find_splits_f32(
                eng[m], &sd, (__bridge void *)(s == 0 ? p_h1 : s_h1),
                (__bridge void *)(s == 1 ? p_mask : s_mask),
                (__bridge void *)(s == 2 ? p_sp : s_sp), NULL, NULL);
            CHECK(st == expect, "find_splits m=%d slot=%d got=%d exp=%d", m, s,
                  (int)st, (int)expect);
        }
        // 6. partition: 3 slots (including optional in_idx!)
        for (int s = 0; s < 3; s++) {
            uint32_t nl = 0u;
            bm_status st = bm_gpu_gbdt_partition(
                eng[m], &pd, (__bridge void *)(s == 0 ? p_col : s_col),
                (__bridge void *)(s == 1 ? p_idx : s_idx),
                (__bridge void *)(s == 2 ? p_idx2 : s_idx2), &nl, NULL, NULL);
            CHECK(st == expect, "partition m=%d slot=%d got=%d exp=%d", m, s,
                  (int)st, (int)expect);
        }
        // 7. train: 5 slots (including optional edges, feature_mask, pred_out!)
        for (int s = 0; s < 5; s++) {
            bm_gbdt_model tm;
            memset(&tm, 0, sizeof tm);
            bm_status st = bm_gpu_gbdt_train_f32(
                eng[m], &td, (__bridge void *)(s == 0 ? p_col : s_col),
                (__bridge void *)(s == 1 ? p_e : s_e),
                (__bridge void *)(s == 2 ? p_g : s_g),
                (__bridge void *)(s == 3 ? p_mask : s_mask), &tm,
                (__bridge void *)(s == 4 ? p_pred : s_pred), NULL, NULL);
            CHECK(st == expect, "train m=%d slot=%d got=%d exp=%d", m, s,
                  (int)st, (int)expect);
            if (st == BM_OK) {
                bm_gbdt_model_free(&tm);
            }
        }
        // 8. predict: 2 slots
        for (int s = 0; s < 2; s++) {
            bm_status st = bm_gpu_gbdt_predict_f32(
                eng[m], &prd, &ref_m, (__bridge void *)(s == 0 ? p_x : s_x),
                (__bridge void *)(s == 1 ? p_pred : s_pred), NULL, NULL);
            CHECK(st == expect, "predict m=%d slot=%d got=%d exp=%d", m, s,
                  (int)st, (int)expect);
        }
        // 9. predict_packed: 3 slots
        for (int s = 0; s < 3; s++) {
            bm_status st = bm_gpu_gbdt_predict_packed_f32(
                eng[m], &prd, (__bridge void *)(s == 0 ? p_pm : s_pm),
                (__bridge void *)(s == 1 ? p_x : s_x),
                (__bridge void *)(s == 2 ? p_pred : s_pred), NULL, NULL);
            CHECK(st == expect, "predict_packed m=%d slot=%d got=%d exp=%d", m,
                  s, (int)st, (int)expect);
        }
    }

    bm_gbdt_model_free(&ref_m);
    for (int m = 0; m < 4; m++) {
        bm_gpu_gbdt_free(eng[m]);
    }
}

typedef struct hw_tsan_arg {
    bm_gpu_gbdt *eng;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    id<MTLBuffer> x;
    id<MTLBuffer> e;
    id<MTLBuffer> nb;
    id<MTLBuffer> g;
    id<MTLBuffer> h;
    id<MTLBuffer> pm;
    const bm_gbdt_model *mdl;
    uint32_t N;
    uint32_t F;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_thread(void *p)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)p;
        id<MTLBuffer> col = make_shared(a->dev, (size_t)a->N * a->F);
        id<MTLBuffer> hist =
            make_shared(a->dev, bm_gbdt_hist_bytes(1u, a->F));
        id<MTLBuffer> sp = make_shared(a->dev, BM_GBDT_SPLIT_RESULT_BYTES);
        id<MTLBuffer> pred = make_shared(a->dev, (size_t)a->N * 4u);
        bm_gbdt_quantize_desc qd = {a->N, a->F, 0u};
        bm_gbdt_hist_desc hd = {a->N, a->F, a->N, 0u};
        bm_gbdt_split_desc sd = {1u, a->F, 1.0f, 0.0f, 1.0f, 0.0f, 1u, 0u};
        bm_gbdt_predict_desc prd = {a->N, a->F, 0u, 0u};
        bm_gbdt_params par = {2u, 0u};

        for (int it = 0; it < 3; it++) {
            if (bm_gpu_gbdt_quantize_f32(
                    a->eng, &qd, (__bridge void *)a->x, (__bridge void *)a->e,
                    (__bridge void *)a->nb, (__bridge void *)col, NULL, &par,
                    NULL) != BM_OK ||
                bm_gpu_gbdt_hist_f32(a->eng, &hd, (__bridge void *)col,
                                     (__bridge void *)a->g,
                                     (__bridge void *)a->h, NULL,
                                     (__bridge void *)hist, &par,
                                     NULL) != BM_OK ||
                bm_gpu_gbdt_find_splits_f32(a->eng, &sd, (__bridge void *)hist,
                                            NULL, (__bridge void *)sp, &par,
                                            NULL) != BM_OK ||
                bm_gpu_gbdt_predict_f32(a->eng, &prd, a->mdl,
                                        (__bridge void *)a->x,
                                        (__bridge void *)pred, &par,
                                        NULL) != BM_OK) {
                a->fails++;
            }
            // Exercise shared-event _encode scratch pool concurrently too!
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_gbdt_hist_f32_encode(
                    a->eng, (__bridge void *)cb, &hd, (__bridge void *)col, 0u,
                    (__bridge void *)a->g, 0u, (__bridge void *)a->h, 0u, NULL,
                    0u, (__bridge void *)hist, 0u) != BM_OK ||
                bm_gpu_gbdt_predict_f32_encode(
                    a->eng, (__bridge void *)cb, &prd, (__bridge void *)a->pm,
                    0u, (__bridge void *)a->x, 0u, (__bridge void *)pred,
                    0u) != BM_OK) {
                a->fails++;
            } else {
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) {
                    a->fails++;
                }
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_4callers(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    uint64_t rng = 0x115D001ull;
    const uint32_t N = 512u, F = 16u;
    id<MTLBuffer> xb = make_shared(dev, (size_t)N * F * 4u);
    id<MTLBuffer> eb = make_shared(dev, (size_t)F * 256u * 4u);
    id<MTLBuffer> nbb = make_shared(dev, (size_t)F * 4u);
    id<MTLBuffer> gb = make_shared(dev, (size_t)N * 4u);
    id<MTLBuffer> hb = make_shared(dev, (size_t)N * 4u);
    float *xp = (float *)xb.contents;
    float *gp = (float *)gb.contents;
    float *hp = (float *)hb.contents;
    for (uint32_t i = 0u; i < N * F; i++) {
        xp[i] = rng_f32(&rng, -2.0f, 2.0f);
    }
    for (uint32_t i = 0u; i < N; i++) {
        gp[i] = rng_f32(&rng, -2.0f, 2.0f);
        hp[i] = 1.0f;
    }
    bm_gbdt_fit_bins_desc fd = {N, F, 32u, 0u};
    bm_gbdt_quantize_desc qd = {N, F, 0u};
    uint8_t *xc = (uint8_t *)malloc((size_t)N * F);
    CHECK(bm_cpu_gbdt_fit_bins_f32(&fd, xp, (float *)eb.contents,
                                   (uint32_t *)nbb.contents, NULL) == BM_OK,
          "tsan hw fit");
    CHECK(bm_cpu_gbdt_quantize_f32(&qd, xp, (const float *)eb.contents,
                                   (const uint32_t *)nbb.contents, xc, NULL,
                                   NULL) == BM_OK,
          "tsan hw quant");
    bm_gbdt_train_desc td = {N,    F,    3u,   3u,   BM_GBDT_OBJ_L2, 0.2f, 1.0f,
                             0.0f, 1.0f, 0.0f, 1u,   1.0f,           9ull, 0u};
    bm_gbdt_model mdl;
    CHECK(bm_cpu_gbdt_train_f32(&td, xc, (const float *)eb.contents, gp, NULL,
                                &mdl, NULL, NULL) == BM_OK,
          "tsan hw train");
    size_t psz = bm_gbdt_packed_model_bytes(&mdl);
    id<MTLBuffer> pm = make_shared(dev, psz);
    CHECK(bm_gbdt_pack_model(&mdl, pm.contents, psz) == BM_OK, "tsan pack");

    const bm_gbdt_mode modes[2] = {BM_GBDT_GPU, BM_GBDT_HETERO};
    for (int mi = 0; mi < 2; mi++) {
        char msg[256];
        bm_gpu_gbdt *eng = NULL;
        CHECK(bm_gpu_gbdt_create((__bridge void *)dev, (__bridge void *)q,
                                 modes[mi], &eng, msg, sizeof msg) == BM_OK,
              "tsan create %d: %s", mi, msg);
        pthread_t th[4];
        hw_tsan_arg args[4];
        for (int t = 0; t < 4; t++) {
            args[t] = (hw_tsan_arg){eng, dev, q,  xb, eb, nbb, gb,
                                    hb,  pm,  &mdl, N,  F,   0};
            pthread_create(&th[t], NULL, hw_tsan_thread, &args[t]);
        }
        for (int t = 0; t < 4; t++) {
            pthread_join(th[t], NULL);
            CHECK(args[t].fails == 0, "hw tsan mode=%d t=%d fails=%d", mi, t,
                  args[t].fails);
        }
        bm_gpu_gbdt_free(eng);
    }
    bm_gbdt_model_free(&mdl);
    free(xc);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!hw) {
            test_validation();
            test_cpu_quantize();
            test_cpu_hist_splits_partition();
            test_cpu_train_and_predict();
            test_cpu_tsan_4threads();
            printf("test_gbdt (cpu): %s\n", g_fails == 0 ? "PASS" : "FAIL");
            return g_fails == 0 ? 0 : 1;
        }
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "no Metal device\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) {
            fprintf(stderr, "no Metal queue\n");
            return 1;
        }
        test_hw_parity_and_hetero(dev, q);
        test_hw_single_cb_encode_canaries(dev, q);
        test_hw_every_slot_private_matrix(dev, q);
        test_hw_tsan_4callers(dev, q);
        printf("test_gbdt (hw): %s\n", g_fails == 0 ? "PASS" : "FAIL");
        return g_fails == 0 ? 0 : 1;
    }
}
