// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/seq.h>

static int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fail = 1;                                                        \
        }                                                                      \
    } while (0)

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float rand_f32(uint64_t *s, float lo, float hi)
{
    double u = (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (double)(hi - lo));
}

static double logaddexp2_d(double a, double b)
{
    if (a == -INFINITY) {
        return b;
    }
    if (b == -INFINITY) {
        return a;
    }
    double m = a > b ? a : b;
    return m + log1p(exp(-fabs(a - b)));
}

static double logaddexp3_d(double a, double b, double c)
{
    double m = a > b ? a : b;
    if (c > m) {
        m = c;
    }
    if (m == -INFINITY) {
        return -INFINITY;
    }
    double s = 0.0;
    if (a != -INFINITY) {
        s += exp(a - m);
    }
    if (b != -INFINITY) {
        s += exp(b - m);
    }
    if (c != -INFINITY) {
        s += exp(c - m);
    }
    return m + log(s);
}

static double min_gamma3_d(double a, double b, double c, double gamma)
{
    double m = a < b ? a : b;
    if (c < m) {
        m = c;
    }
    if (!isfinite(m)) {
        return INFINITY;
    }
    double s = 0.0;
    if (isfinite(a)) {
        s += exp((m - a) / gamma);
    }
    if (isfinite(b)) {
        s += exp((m - b) / gamma);
    }
    if (isfinite(c)) {
        s += exp((m - c) / gamma);
    }
    return m - gamma * log(s);
}

static int check_vec_strict(const float *got, const double *ref, size_t n,
                            double tol_rel, double tol_abs, const char *tag)
{
    double num = 0.0, den = 0.0, max_abs = 0.0, max_ref = 0.0;
    int bad_nf = 0;
    for (size_t i = 0u; i < n; i++) {
        double g = (double)got[i];
        double r = ref[i];
        if (isinf(r)) {
            if (!(isinf(g) && ((r > 0.0) == (g > 0.0)))) {
                bad_nf++;
            }
            continue;
        }
        if (!isfinite(g) || !isfinite(r)) {
            bad_nf++;
            continue;
        }
        double d = fabs(g - r);
        if (d > max_abs) {
            max_abs = d;
        }
        if (fabs(r) > max_ref) {
            max_ref = fabs(r);
        }
        num += d * d;
        den += r * r;
    }
    double rel = den > 0.0 ? sqrt(num / den) : sqrt(num);
    int ok = (!bad_nf) && (rel <= tol_rel) &&
             (max_abs <= tol_abs + tol_rel * max_ref);
    if (!ok) {
        CHECK(0, "%s mismatch: nf=%d rel=%.3e (tol %.3e) max=%.3e (lim %.3e)",
              tag, bad_nf, rel, tol_rel, max_abs,
              tol_abs + tol_rel * max_ref);
    }
    return ok;
}

// ---------------------------------------------------------------------------
// Pure-Double References (Independent Analytical Implementations)
// ---------------------------------------------------------------------------

static void ref_ctc_f64(const bm_seq_ctc_desc *desc, const double *logits,
                        const uint32_t *in_lens, const int32_t *targets,
                        const uint32_t *target_lens, double *loss_out,
                        double *dlogits_out)
{
    const uint32_t B = desc->batch;
    const uint32_t T = desc->max_time;
    const uint32_t V = desc->vocab_size;
    const uint32_t L_max = desc->max_target_len;
    const uint32_t blank = desc->blank_id;
    const int is_lp = desc->input_is_log_probs != 0u;
    const int zero_inf = desc->zero_infinity != 0u;

    if (dlogits_out != NULL) {
        memset(dlogits_out, 0, (size_t)B * T * V * sizeof(double));
    }

    for (uint32_t b = 0u; b < B; b++) {
        uint32_t T_b = in_lens != NULL ? in_lens[b] : T;
        uint32_t L_b = target_lens != NULL ? target_lens[b] : L_max;
        const int32_t *tb =
            L_max > 0u ? (targets + (size_t)b * L_max) : NULL;
        uint32_t rep = 0u;
        for (uint32_t l = 1u; l < L_b; l++) {
            if (tb[l] == tb[l - 1u]) {
                rep++;
            }
        }
        if (T_b < L_b + rep) {
            loss_out[b] = zero_inf ? 0.0 : INFINITY;
            continue;
        }
        if (T_b == 0u) {
            loss_out[b] = 0.0;
            continue;
        }
        const uint32_t S = 2u * L_b + 1u;
        int32_t *lp_lbl = (int32_t *)malloc(S * sizeof(int32_t));
        double *y = (double *)malloc((size_t)T_b * V * sizeof(double));
        double *alpha = (double *)malloc((size_t)T_b * S * sizeof(double));
        double *beta = (double *)malloc((size_t)T_b * S * sizeof(double));

        for (uint32_t s = 0u; s < S; s++) {
            lp_lbl[s] = (s & 1u) ? tb[s >> 1] : (int32_t)blank;
        }
        const double *lb = logits + (size_t)b * T * V;
        for (uint32_t t = 0u; t < T_b; t++) {
            const double *src = lb + (size_t)t * V;
            double *dst = y + (size_t)t * V;
            if (!is_lp) {
                double mx = -INFINITY;
                for (uint32_t v = 0u; v < V; v++) {
                    if (src[v] > mx) {
                        mx = src[v];
                    }
                }
                double sm = 0.0;
                for (uint32_t v = 0u; v < V; v++) {
                    sm += exp(src[v] - mx);
                }
                double lse = mx + log(sm);
                for (uint32_t v = 0u; v < V; v++) {
                    dst[v] = src[v] - lse;
                }
            } else {
                memcpy(dst, src, V * sizeof(double));
            }
        }
        for (size_t i = 0u; i < (size_t)T_b * S; i++) {
            alpha[i] = -INFINITY;
            beta[i] = -INFINITY;
        }
        alpha[0] = y[lp_lbl[0]];
        if (S > 1u) {
            alpha[1] = y[lp_lbl[1]];
        }
        for (uint32_t t = 1u; t < T_b; t++) {
            for (uint32_t s = 0u; s < S; s++) {
                double a0 = alpha[(size_t)(t - 1u) * S + s];
                double a1 = s >= 1u ? alpha[(size_t)(t - 1u) * S + s - 1u]
                                    : -INFINITY;
                double a2 = (s >= 2u && lp_lbl[s] != (int32_t)blank &&
                             lp_lbl[s] != lp_lbl[s - 2u])
                                ? alpha[(size_t)(t - 1u) * S + s - 2u]
                                : -INFINITY;
                alpha[(size_t)t * S + s] =
                    logaddexp3_d(a0, a1, a2) + y[(size_t)t * V + lp_lbl[s]];
            }
        }
        double log_z = S == 1u
                           ? alpha[(size_t)(T_b - 1u) * S]
                           : logaddexp2_d(alpha[(size_t)(T_b - 1u) * S + S - 1u],
                                          alpha[(size_t)(T_b - 1u) * S + S - 2u]);
        if (!isfinite(log_z)) {
            loss_out[b] =
                log_z == -INFINITY ? (zero_inf ? 0.0 : INFINITY) : -log_z;
            free(lp_lbl);
            free(y);
            free(alpha);
            free(beta);
            continue;
        }
        loss_out[b] = -log_z;

        if (dlogits_out != NULL) {
            beta[(size_t)(T_b - 1u) * S + S - 1u] = 0.0;
            if (S > 1u) {
                beta[(size_t)(T_b - 1u) * S + S - 2u] = 0.0;
            }
            for (uint32_t tr = 1u; tr < T_b; tr++) {
                uint32_t t = T_b - 1u - tr;
                for (uint32_t s = 0u; s < S; s++) {
                    double v0 = beta[(size_t)(t + 1u) * S + s] +
                                y[(size_t)(t + 1u) * V + lp_lbl[s]];
                    double v1 =
                        s + 1u < S
                            ? (beta[(size_t)(t + 1u) * S + s + 1u] +
                               y[(size_t)(t + 1u) * V + lp_lbl[s + 1u]])
                            : -INFINITY;
                    double v2 =
                        (s + 2u < S && lp_lbl[s + 2u] != (int32_t)blank &&
                         lp_lbl[s + 2u] != lp_lbl[s])
                            ? (beta[(size_t)(t + 1u) * S + s + 2u] +
                               y[(size_t)(t + 1u) * V + lp_lbl[s + 2u]])
                            : -INFINITY;
                    beta[(size_t)t * S + s] = logaddexp3_d(v0, v1, v2);
                }
            }
            double *dlb = dlogits_out + (size_t)b * T * V;
            double *log_ab = (double *)malloc(V * sizeof(double));
            for (uint32_t t = 0u; t < T_b; t++) {
                for (uint32_t v = 0u; v < V; v++) {
                    log_ab[v] = -INFINITY;
                }
                for (uint32_t s = 0u; s < S; s++) {
                    int32_t v = lp_lbl[s];
                    log_ab[v] =
                        logaddexp2_d(log_ab[v], alpha[(size_t)t * S + s] +
                                                    beta[(size_t)t * S + s]);
                }
                for (uint32_t v = 0u; v < V; v++) {
                    double pab =
                        log_ab[v] == -INFINITY ? 0.0 : exp(log_ab[v] - log_z);
                    double p = is_lp ? 0.0 : exp(y[(size_t)t * V + v]);
                    dlb[(size_t)t * V + v] = p - pab;
                }
            }
            free(log_ab);
        }
        free(lp_lbl);
        free(y);
        free(alpha);
        free(beta);
    }
}

static void ref_sdtw_f64(const bm_seq_soft_dtw_desc *desc, const double *x,
                         const uint32_t *x_lens, const double *y,
                         const uint32_t *y_lens, double *dist_out,
                         double *dx_out, double *dy_out)
{
    const uint32_t B = desc->batch;
    const uint32_t N_max = desc->len_x;
    const uint32_t M_max = desc->len_y;
    const uint32_t D = desc->dim;
    const double gamma = (double)desc->gamma;
    const int hard = (gamma == 0.0);

    if (dx_out != NULL) {
        memset(dx_out, 0, (size_t)B * N_max * D * sizeof(double));
    }
    if (dy_out != NULL) {
        memset(dy_out, 0, (size_t)B * M_max * D * sizeof(double));
    }

    for (uint32_t b = 0u; b < B; b++) {
        uint32_t N = x_lens != NULL ? x_lens[b] : N_max;
        uint32_t M = y_lens != NULL ? y_lens[b] : M_max;
        const double *xb = x + (size_t)b * N_max * D;
        const double *yb = y + (size_t)b * M_max * D;

        double *C = (double *)malloc((size_t)N * M * sizeof(double));
        double *R =
            (double *)malloc((size_t)(N + 2u) * (M + 2u) * sizeof(double));
        double *E =
            (double *)calloc((size_t)(N + 2u) * (M + 2u), sizeof(double));
        uint8_t *dir = (uint8_t *)calloc((size_t)N * M, 1u);

        for (uint32_t i = 0u; i < N; i++) {
            for (uint32_t j = 0u; j < M; j++) {
                double s = 0.0;
                for (uint32_t d = 0u; d < D; d++) {
                    double df = xb[(size_t)i * D + d] - yb[(size_t)j * D + d];
                    s += df * df;
                }
                C[(size_t)i * M + j] = s;
            }
        }
        const size_t W = (size_t)M + 2u;
        for (size_t q = 0u; q < (size_t)(N + 2u) * W; q++) {
            R[q] = INFINITY;
        }
        R[0] = 0.0;
        for (uint32_t i = 1u; i <= N; i++) {
            for (uint32_t j = 1u; j <= M; j++) {
                double rd = R[(size_t)(i - 1u) * W + (j - 1u)];
                double ru = R[(size_t)(i - 1u) * W + j];
                double rl = R[(size_t)i * W + (j - 1u)];
                double c = C[(size_t)(i - 1u) * M + (j - 1u)];
                if (hard) {
                    double best = rd;
                    uint8_t dcode = 0u;
                    if (ru < best) {
                        best = ru;
                        dcode = 1u;
                    }
                    if (rl < best) {
                        best = rl;
                        dcode = 2u;
                    }
                    R[(size_t)i * W + j] = c + best;
                    dir[(size_t)(i - 1u) * M + (j - 1u)] = dcode;
                } else {
                    R[(size_t)i * W + j] = c + min_gamma3_d(ru, rl, rd, gamma);
                }
            }
        }
        dist_out[b] = R[(size_t)N * W + M];

        if (dx_out != NULL || dy_out != NULL) {
            if (hard) {
                uint32_t i = N - 1u, j = M - 1u;
                for (;;) {
                    E[(size_t)(i + 1u) * W + (j + 1u)] = 1.0;
                    if (i == 0u && j == 0u) {
                        break;
                    }
                    uint8_t dc = dir[(size_t)i * M + j];
                    if (dc == 0u && i > 0u && j > 0u) {
                        i--;
                        j--;
                    } else if (dc == 1u && i > 0u) {
                        i--;
                    } else if (j > 0u) {
                        j--;
                    } else {
                        i--;
                    }
                }
            } else {
                E[(size_t)N * W + M] = 1.0;
                for (uint32_t i = N; i >= 1u; i--) {
                    for (uint32_t j = M; j >= 1u; j--) {
                        if (i == N && j == M) {
                            continue;
                        }
                        double rcur = R[(size_t)i * W + j];
                        double acc = 0.0;
                        if (i < N) {
                            double a = (R[(size_t)(i + 1u) * W + j] -
                                        C[(size_t)i * M + (j - 1u)] - rcur) /
                                       gamma;
                            acc += E[(size_t)(i + 1u) * W + j] * exp(a);
                        }
                        if (j < M) {
                            double a = (R[(size_t)i * W + (j + 1u)] -
                                        C[(size_t)(i - 1u) * M + j] - rcur) /
                                       gamma;
                            acc += E[(size_t)i * W + (j + 1u)] * exp(a);
                        }
                        if (i < N && j < M) {
                            double a = (R[(size_t)(i + 1u) * W + (j + 1u)] -
                                        C[(size_t)i * M + j] - rcur) /
                                       gamma;
                            acc +=
                                E[(size_t)(i + 1u) * W + (j + 1u)] * exp(a);
                        }
                        E[(size_t)i * W + j] = acc;
                    }
                }
            }
            double *dxb =
                dx_out != NULL ? (dx_out + (size_t)b * N_max * D) : NULL;
            double *dyb =
                dy_out != NULL ? (dy_out + (size_t)b * M_max * D) : NULL;
            for (uint32_t i = 0u; i < N; i++) {
                for (uint32_t j = 0u; j < M; j++) {
                    double e = 2.0 * E[(size_t)(i + 1u) * W + (j + 1u)];
                    if (e == 0.0) {
                        continue;
                    }
                    for (uint32_t d = 0u; d < D; d++) {
                        double df =
                            xb[(size_t)i * D + d] - yb[(size_t)j * D + d];
                        if (dxb != NULL) {
                            dxb[(size_t)i * D + d] += e * df;
                        }
                        if (dyb != NULL) {
                            dyb[(size_t)j * D + d] -= e * df;
                        }
                    }
                }
            }
        }
        free(C);
        free(R);
        free(E);
        free(dir);
    }
}

static void ref_viterbi_f64(const bm_seq_crf_desc *desc, const double *emit,
                            const double *trans, const double *start_tr,
                            const double *end_tr, const uint32_t *seq_lens,
                            int32_t *path_out, double *best_score_out)
{
    const uint32_t B = desc->batch, T = desc->max_time, K = desc->num_states;
    double *dp = (double *)malloc((size_t)T * K * sizeof(double));
    int32_t *bp = (int32_t *)malloc((size_t)T * K * sizeof(int32_t));
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t Tb = seq_lens != NULL ? seq_lens[b] : T;
        const double *eb = emit + (size_t)b * T * K;
        int32_t *pb = path_out + (size_t)b * T;
        for (uint32_t k = 0u; k < K; k++) {
            dp[k] = eb[k] + (start_tr != NULL ? start_tr[k] : 0.0);
        }
        for (uint32_t t = 1u; t < Tb; t++) {
            for (uint32_t j = 0u; j < K; j++) {
                double best = dp[(size_t)(t - 1u) * K + 0u] + trans[j];
                int32_t bi = 0;
                for (uint32_t i = 1u; i < K; i++) {
                    double c = dp[(size_t)(t - 1u) * K + i] +
                               trans[(size_t)i * K + j];
                    if (c > best) {
                        best = c;
                        bi = (int32_t)i;
                    }
                }
                dp[(size_t)t * K + j] = best + eb[(size_t)t * K + j];
                bp[(size_t)t * K + j] = bi;
            }
        }
        double best =
            dp[(size_t)(Tb - 1u) * K + 0u] + (end_tr != NULL ? end_tr[0] : 0.0);
        int32_t bk = 0;
        for (uint32_t k = 1u; k < K; k++) {
            double c = dp[(size_t)(Tb - 1u) * K + k] +
                       (end_tr != NULL ? end_tr[k] : 0.0);
            if (c > best) {
                best = c;
                bk = (int32_t)k;
            }
        }
        best_score_out[b] = best;
        pb[Tb - 1u] = bk;
        for (uint32_t tr = 1u; tr < Tb; tr++) {
            uint32_t t = Tb - tr;
            pb[t - 1u] = bp[(size_t)t * K + (uint32_t)pb[t]];
        }
        for (uint32_t t = Tb; t < T; t++) {
            pb[t] = -1;
        }
    }
    free(dp);
    free(bp);
}

static void ref_crf_f64(const bm_seq_crf_desc *desc, const double *emit,
                        const double *trans, const double *start_tr,
                        const double *end_tr, const uint32_t *seq_lens,
                        double *log_z_out, double *node_marg_out,
                        double *trans_marg_out)
{
    const uint32_t B = desc->batch, T = desc->max_time, K = desc->num_states;
    if (node_marg_out != NULL) {
        memset(node_marg_out, 0, (size_t)B * T * K * sizeof(double));
    }
    if (trans_marg_out != NULL) {
        memset(trans_marg_out, 0, (size_t)K * K * sizeof(double));
    }
    double *alpha = (double *)malloc((size_t)T * K * sizeof(double));
    double *beta = (double *)malloc((size_t)T * K * sizeof(double));
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t Tb = seq_lens != NULL ? seq_lens[b] : T;
        const double *eb = emit + (size_t)b * T * K;
        for (uint32_t k = 0u; k < K; k++) {
            alpha[k] = eb[k] + (start_tr != NULL ? start_tr[k] : 0.0);
        }
        for (uint32_t t = 1u; t < Tb; t++) {
            for (uint32_t j = 0u; j < K; j++) {
                double m = -INFINITY;
                for (uint32_t i = 0u; i < K; i++) {
                    double v = alpha[(size_t)(t - 1u) * K + i] +
                               trans[(size_t)i * K + j];
                    if (v > m) {
                        m = v;
                    }
                }
                double s = 0.0;
                if (isfinite(m)) {
                    for (uint32_t i = 0u; i < K; i++) {
                        double v = alpha[(size_t)(t - 1u) * K + i] +
                                   trans[(size_t)i * K + j];
                        if (v != -INFINITY) {
                            s += exp(v - m);
                        }
                    }
                }
                alpha[(size_t)t * K + j] =
                    eb[(size_t)t * K + j] + (isfinite(m) ? (m + log(s)) : m);
            }
        }
        double mz = -INFINITY;
        for (uint32_t k = 0u; k < K; k++) {
            double v = alpha[(size_t)(Tb - 1u) * K + k] +
                       (end_tr != NULL ? end_tr[k] : 0.0);
            if (v > mz) {
                mz = v;
            }
        }
        double sz = 0.0;
        if (isfinite(mz)) {
            for (uint32_t k = 0u; k < K; k++) {
                double v = alpha[(size_t)(Tb - 1u) * K + k] +
                           (end_tr != NULL ? end_tr[k] : 0.0);
                if (v != -INFINITY) {
                    sz += exp(v - mz);
                }
            }
        }
        double lz = isfinite(mz) ? (mz + log(sz)) : mz;
        log_z_out[b] = lz;

        if (node_marg_out == NULL && trans_marg_out == NULL) {
            continue;
        }
        for (uint32_t k = 0u; k < K; k++) {
            beta[(size_t)(Tb - 1u) * K + k] = end_tr != NULL ? end_tr[k] : 0.0;
        }
        for (uint32_t tr = 1u; tr < Tb; tr++) {
            uint32_t t = Tb - 1u - tr;
            for (uint32_t i = 0u; i < K; i++) {
                double m = -INFINITY;
                for (uint32_t j = 0u; j < K; j++) {
                    double v = trans[(size_t)i * K + j] +
                               eb[(size_t)(t + 1u) * K + j] +
                               beta[(size_t)(t + 1u) * K + j];
                    if (v > m) {
                        m = v;
                    }
                }
                double s = 0.0;
                if (isfinite(m)) {
                    for (uint32_t j = 0u; j < K; j++) {
                        double v = trans[(size_t)i * K + j] +
                                   eb[(size_t)(t + 1u) * K + j] +
                                   beta[(size_t)(t + 1u) * K + j];
                        if (v != -INFINITY) {
                            s += exp(v - m);
                        }
                    }
                }
                beta[(size_t)t * K + i] = isfinite(m) ? (m + log(s)) : m;
            }
        }
        if (node_marg_out != NULL && isfinite(lz)) {
            double *nmb = node_marg_out + (size_t)b * T * K;
            for (uint32_t t = 0u; t < Tb; t++) {
                for (uint32_t k = 0u; k < K; k++) {
                    nmb[(size_t)t * K + k] =
                        exp(alpha[(size_t)t * K + k] + beta[(size_t)t * K + k] -
                            lz);
                }
            }
        }
        if (trans_marg_out != NULL && isfinite(lz)) {
            for (uint32_t t = 1u; t < Tb; t++) {
                for (uint32_t i = 0u; i < K; i++) {
                    for (uint32_t j = 0u; j < K; j++) {
                        double lg = alpha[(size_t)(t - 1u) * K + i] +
                                    trans[(size_t)i * K + j] +
                                    eb[(size_t)t * K + j] +
                                    beta[(size_t)t * K + j] - lz;
                        if (isfinite(lg)) {
                            trans_marg_out[(size_t)i * K + j] += exp(lg);
                        }
                    }
                }
            }
        }
    }
    free(alpha);
    free(beta);
}

// Brute-force exact enumeration of all V^T paths for small (T, V) CTC beam proof.
typedef struct bf_prefix {
    int32_t toks[8];
    uint32_t len;
    double log_p;
} bf_prefix;

static int cmp_bf_prefix(const void *pa, const void *pb)
{
    const bf_prefix *a = (const bf_prefix *)pa;
    const bf_prefix *b = (const bf_prefix *)pb;
    if (a->log_p != b->log_p) {
        return a->log_p > b->log_p ? -1 : 1;
    }
    uint32_t lim = a->len < b->len ? a->len : b->len;
    for (uint32_t i = 0u; i < lim; i++) {
        if (a->toks[i] != b->toks[i]) {
            return a->toks[i] < b->toks[i] ? -1 : 1;
        }
    }
    if (a->len != b->len) {
        return a->len < b->len ? -1 : 1;
    }
    return 0;
}

static uint32_t ref_ctc_bruteforce_f64(const float *logits_b, uint32_t T,
                                       uint32_t V, uint32_t blank, int is_lp,
                                       bf_prefix *out_sorted, uint32_t max_out)
{
    double *y = (double *)malloc((size_t)T * V * sizeof(double));
    for (uint32_t t = 0u; t < T; t++) {
        if (!is_lp) {
            double mx = -INFINITY;
            for (uint32_t v = 0u; v < V; v++) {
                double val = (double)logits_b[(size_t)t * V + v];
                if (val > mx) {
                    mx = val;
                }
            }
            double sm = 0.0;
            for (uint32_t v = 0u; v < V; v++) {
                sm += exp((double)logits_b[(size_t)t * V + v] - mx);
            }
            double lse = mx + log(sm);
            for (uint32_t v = 0u; v < V; v++) {
                y[(size_t)t * V + v] = (double)logits_b[(size_t)t * V + v] - lse;
            }
        } else {
            for (uint32_t v = 0u; v < V; v++) {
                y[(size_t)t * V + v] = (double)logits_b[(size_t)t * V + v];
            }
        }
    }
    uint32_t total_paths = 1u;
    for (uint32_t t = 0u; t < T; t++) {
        total_paths *= V;
    }
    uint32_t n_pref = 0u;
    for (uint32_t p = 0u; p < total_paths; p++) {
        uint32_t tmp = p;
        int32_t col[8];
        uint32_t clen = 0u;
        int32_t prev = -1;
        double lp = 0.0;
        for (uint32_t t = 0u; t < T; t++) {
            uint32_t sym = tmp % V;
            tmp /= V;
            lp += y[(size_t)t * V + sym];
            if ((int32_t)sym != prev) {
                if (sym != blank) {
                    col[clen++] = (int32_t)sym;
                }
                prev = (int32_t)sym;
            }
        }
        int found = -1;
        for (uint32_t k = 0u; k < n_pref; k++) {
            if (out_sorted[k].len == clen &&
                memcmp(out_sorted[k].toks, col, clen * sizeof(int32_t)) == 0) {
                found = (int)k;
                break;
            }
        }
        if (found >= 0) {
            out_sorted[found].log_p = logaddexp2_d(out_sorted[found].log_p, lp);
        } else if (n_pref < max_out) {
            memcpy(out_sorted[n_pref].toks, col, clen * sizeof(int32_t));
            out_sorted[n_pref].len = clen;
            out_sorted[n_pref].log_p = lp;
            n_pref++;
        }
    }
    qsort(out_sorted, n_pref, sizeof(bf_prefix), cmp_bf_prefix);
    free(y);
    return n_pref;
}

// ---------------------------------------------------------------------------
// Non-HW CPU Validation, Pure-Double, Central FD, & 4-Thread TSan Tests
// ---------------------------------------------------------------------------

static void test_cpu_validation(void)
{
    bm_seq_ctc_desc cd = {2u, 4u, 5u, 2u, 0u, 0u, 1u};
    CHECK(bm_seq_ctc_desc_check(NULL) == BM_ERR_ARG, "ctc null desc");
    CHECK(bm_seq_ctc_desc_check(&cd) == BM_OK, "ctc valid desc");
    bm_seq_ctc_desc bad_cd = cd;
    bad_cd.vocab_size = 1u;
    CHECK(bm_seq_ctc_desc_check(&bad_cd) == BM_ERR_ARG, "ctc V<2");
    bad_cd = cd;
    bad_cd.blank_id = 5u;
    CHECK(bm_seq_ctc_desc_check(&bad_cd) == BM_ERR_ARG, "ctc blank>=V");
    bad_cd = cd;
    bad_cd.batch = 0x10000000u;
    bad_cd.max_time = 0x1000u;
    CHECK(bm_seq_ctc_desc_check(&bad_cd) == BM_ERR_RANGE, "ctc overflow");

    float log_buf[40] = {0};
    int32_t tgt[4] = {1, 2, 1, 2};
    float loss[2] = {0};
    CHECK(bm_cpu_seq_ctc_loss_grad_f32(&cd, log_buf, NULL, tgt, NULL, loss,
                                       log_buf, 0u) == BM_ERR_ARG,
          "ctc overlap");
    CHECK(bm_cpu_seq_ctc_loss_grad_f32(&cd, log_buf, NULL, tgt, NULL, loss,
                                       NULL, 17u) == BM_ERR_RANGE,
          "ctc threads>16");
    int32_t bad_tgt[4] = {0, 2, 1, 2}; // contains blank_id == 0
    CHECK(bm_cpu_seq_ctc_loss_grad_f32(&cd, log_buf, NULL, bad_tgt, NULL, loss,
                                       NULL, 0u) == BM_ERR_RANGE,
          "ctc blank in target");
    int32_t oob_tgt[4] = {5, 2, 1, 2};
    CHECK(bm_cpu_seq_ctc_loss_grad_f32(&cd, log_buf, NULL, oob_tgt, NULL, loss,
                                       NULL, 0u) == BM_ERR_RANGE,
          "ctc oob target");

    bm_seq_soft_dtw_desc sd = {2u, 4u, 4u, 3u, 1.0f};
    CHECK(bm_seq_soft_dtw_desc_check(&sd) == BM_OK, "sdtw valid");
    bm_seq_soft_dtw_desc bad_sd = sd;
    bad_sd.gamma = -0.1f;
    CHECK(bm_seq_soft_dtw_desc_check(&bad_sd) == BM_ERR_ARG, "sdtw neg gamma");
    bad_sd.gamma = NAN;
    CHECK(bm_seq_soft_dtw_desc_check(&bad_sd) == BM_ERR_ARG, "sdtw nan gamma");
    uint32_t zero_len[2] = {0u, 4u};
    float xy[48] = {0}, d_out[2] = {0};
    CHECK(bm_cpu_seq_soft_dtw_f32(&sd, xy, zero_len, xy, NULL, d_out, NULL,
                                  NULL, 0u) == BM_ERR_RANGE,
          "sdtw zero len");

    bm_seq_crf_desc crfd = {2u, 4u, 3u};
    CHECK(bm_seq_crf_desc_check(&crfd) == BM_OK, "crf valid");
    bm_seq_crf_desc bad_crf = {0u, 4u, 3u};
    CHECK(bm_seq_crf_desc_check(&bad_crf) == BM_ERR_ARG, "crf zero batch");
    int32_t path[8] = {0};
    float sc[2] = {0};
    CHECK(bm_cpu_seq_viterbi_f32(&crfd, xy, xy, NULL, NULL, zero_len, path, sc,
                                 0u) == BM_ERR_RANGE,
          "viterbi zero len");

    bm_seq_ctc_beam_desc bd = {2u, 4u, 5u, 0u, 4u, 2u, 4u, 0u, 0u};
    CHECK(bm_seq_ctc_beam_desc_check(&bd) == BM_OK, "beam valid");
    bm_seq_ctc_beam_desc bad_bd = bd;
    bad_bd.beam_width = BM_SEQ_MAX_BEAM_WIDTH + 1u;
    CHECK(bm_seq_ctc_beam_desc_check(&bad_bd) == BM_ERR_ARG, "beam W>32");
    bad_bd = bd;
    bad_bd.top_k = 5u;
    CHECK(bm_seq_ctc_beam_desc_check(&bad_bd) == BM_ERR_ARG, "beam top_k>W");
}

static void test_cpu_ctc_exact_and_fd(void)
{
    uint64_t rng = 0xC7C0001ull;
    // Test both raw logits (is_lp=0) and pre-computed log_probs (is_lp=1),
    // including zero-len targets, repeated consecutive labels, impossible lens.
    for (uint32_t is_lp = 0u; is_lp <= 1u; is_lp++) {
        for (uint32_t zero_inf = 0u; zero_inf <= 1u; zero_inf++) {
            bm_seq_ctc_desc desc = {7u, 15u, 11u, 6u, 10u, is_lp, zero_inf};
            size_t nlog = (size_t)desc.batch * desc.max_time * desc.vocab_size;
            float *logits = (float *)malloc(nlog * sizeof(float));
            double *logits_d = (double *)malloc(nlog * sizeof(double));
            float *dlogits = (float *)malloc(nlog * sizeof(float));
            double *dlogits_ref = (double *)malloc(nlog * sizeof(double));
            float loss[7] = {0};
            double loss_ref[7] = {0};
            uint32_t in_lens[7] = {15u, 12u, 6u, 4u, 0u, 7u, 11u};
            uint32_t tgt_lens[7] = {5u, 6u, 0u, 4u, 0u, 6u, 4u};
            int32_t targets[7 * 6] = {
                1, 1, 2, 2, 2, 0, // repeats: need 5+3=8 <= 15 (valid)
                3, 4, 4, 5, 5, 6, // repeats: need 6+2=8 <= 12 (valid)
                0, 0, 0, 0, 0, 0, // empty target, T_b=6 (valid, all blanks)
                2, 2, 2, 2, 0, 0, // repeats: need 4+3=7 > 4 (impossible!)
                0, 0, 0, 0, 0, 0, // T_b=0, L_b=0 (valid, loss=0)
                1, 2, 1, 2, 1, 2, // no repeats: need 6 <= 7 (valid)
                7, 7, 8, 9, 0, 0, // repeat: need 5 <= 11 (valid)
            };
            for (size_t i = 0u; i < nlog; i++) {
                float v = is_lp ? rand_f32(&rng, -4.0f, -0.2f)
                                : rand_f32(&rng, -3.0f, 3.0f);
                logits[i] = v;
                logits_d[i] = (double)v;
            }
            bm_status st = bm_cpu_seq_ctc_loss_grad_f32(
                &desc, logits, in_lens, targets, tgt_lens, loss, dlogits, 4u);
            CHECK(st == BM_OK, "cpu ctc status=%d", st);
            ref_ctc_f64(&desc, logits_d, in_lens, targets, tgt_lens, loss_ref,
                        dlogits_ref);
            check_vec_strict(loss, loss_ref, desc.batch, 1e-5, 1e-5,
                             "cpu ctc loss");
            check_vec_strict(dlogits, dlogits_ref, nlog, 1e-5, 1e-5,
                             "cpu ctc dlogits");

            // Check loss-only matches exactly.
            float loss_only[7] = {0};
            st = bm_cpu_seq_ctc_loss_grad_f32(&desc, logits, in_lens, targets,
                                              tgt_lens, loss_only, NULL, 2u);
            CHECK(st == BM_OK, "cpu ctc loss-only status=%d", st);
            check_vec_strict(loss_only, loss_ref, desc.batch, 1e-5, 1e-5,
                             "cpu ctc loss_only");

            free(logits);
            free(logits_d);
            free(dlogits);
            free(dlogits_ref);
        }
    }

    // Central finite-difference proof in pure double AND float32 on BOTH is_lp=0 and 1!
    for (uint32_t is_lp = 0u; is_lp <= 1u; is_lp++) {
        bm_seq_ctc_desc desc = {2u, 8u, 6u, 4u, 0u, is_lp, 1u};
        size_t nlog = (size_t)desc.batch * desc.max_time * desc.vocab_size;
        float *logits = (float *)malloc(nlog * sizeof(float));
        double *logits_d = (double *)malloc(nlog * sizeof(double));
        float *dlogits = (float *)malloc(nlog * sizeof(float));
        float loss[2] = {0};
        int32_t targets[8] = {1, 1, 2, 3, 4, 4, 4, 5};
        uint32_t in_lens[2] = {8u, 7u};
        uint32_t tgt_lens[2] = {4u, 3u};
        for (size_t i = 0u; i < nlog; i++) {
            float v = rand_f32(&rng, -2.0f, 2.0f);
            logits[i] = v;
            logits_d[i] = (double)v;
        }
        bm_status st = bm_cpu_seq_ctc_loss_grad_f32(
            &desc, logits, in_lens, targets, tgt_lens, loss, dlogits, 1u);
        CHECK(st == BM_OK, "ctc fd run");
        const double h = 1e-6;
        double lp[2], lm[2];
        double *fd_ref = (double *)malloc(nlog * sizeof(double));
        for (size_t idx = 0u; idx < nlog; idx++) {
            uint32_t b = (uint32_t)(idx / ((size_t)desc.max_time * desc.vocab_size));
            double orig = logits_d[idx];
            logits_d[idx] = orig + h;
            ref_ctc_f64(&desc, logits_d, in_lens, targets, tgt_lens, lp, NULL);
            logits_d[idx] = orig - h;
            ref_ctc_f64(&desc, logits_d, in_lens, targets, tgt_lens, lm, NULL);
            logits_d[idx] = orig;
            fd_ref[idx] = (lp[b] - lm[b]) / (2.0 * h);
        }
        check_vec_strict(dlogits, fd_ref, nlog, 2e-5, 2e-5, "cpu ctc central FD");
        free(logits);
        free(logits_d);
        free(dlogits);
        free(fd_ref);
    }
}

static void test_cpu_sdtw_exact_and_fd(void)
{
    uint64_t rng = 0x5D71002ull;
    const float gammas[4] = {0.5f, 1.0f, 3.0f, 0.0f};
    const uint32_t shapes[4][4] = {
        {1u, 1u, 1u, 1u},
        {3u, 5u, 11u, 7u},
        {4u, 13u, 9u, 16u},
        {5u, 17u, 19u, 5u},
    };
    for (int gi = 0; gi < 4; gi++) {
        for (int si = 0; si < 4; si++) {
            bm_seq_soft_dtw_desc desc = {shapes[si][0], shapes[si][1],
                                         shapes[si][2], shapes[si][3],
                                         gammas[gi]};
            size_t nx = (size_t)desc.batch * desc.len_x * desc.dim;
            size_t ny = (size_t)desc.batch * desc.len_y * desc.dim;
            float *x = (float *)malloc(nx * sizeof(float));
            float *y = (float *)malloc(ny * sizeof(float));
            double *xd = (double *)malloc(nx * sizeof(double));
            double *yd = (double *)malloc(ny * sizeof(double));
            float *dist = (float *)malloc(desc.batch * sizeof(float));
            float *dx = (float *)malloc(nx * sizeof(float));
            float *dy = (float *)malloc(ny * sizeof(float));
            double *dist_ref = (double *)malloc(desc.batch * sizeof(double));
            double *dx_ref = (double *)malloc(nx * sizeof(double));
            double *dy_ref = (double *)malloc(ny * sizeof(double));
            uint32_t *xl = (uint32_t *)malloc(desc.batch * sizeof(uint32_t));
            uint32_t *yl = (uint32_t *)malloc(desc.batch * sizeof(uint32_t));

            for (uint32_t b = 0u; b < desc.batch; b++) {
                xl[b] = desc.len_x > 2u ? (desc.len_x - (b % 2u)) : desc.len_x;
                yl[b] = desc.len_y > 2u ? (desc.len_y - ((b + 1u) % 2u))
                                        : desc.len_y;
            }
            for (size_t i = 0u; i < nx; i++) {
                x[i] = rand_f32(&rng, -2.0f, 2.0f);
                xd[i] = (double)x[i];
            }
            for (size_t i = 0u; i < ny; i++) {
                y[i] = rand_f32(&rng, -2.0f, 2.0f);
                yd[i] = (double)y[i];
            }

            bm_status st = bm_cpu_seq_soft_dtw_f32(&desc, x, xl, y, yl, dist,
                                                   dx, dy, 4u);
            CHECK(st == BM_OK, "cpu sdtw st=%d", st);
            ref_sdtw_f64(&desc, xd, xl, yd, yl, dist_ref, dx_ref, dy_ref);
            double gtol =
                (desc.gamma > 0.0f && desc.gamma < 1.0f) ? 1e-4 : 2e-5;
            check_vec_strict(dist, dist_ref, desc.batch, 2e-5, 2e-5,
                             "cpu sdtw dist");
            check_vec_strict(dx, dx_ref, nx, gtol, gtol, "cpu sdtw dx");
            check_vec_strict(dy, dy_ref, ny, gtol, gtol, "cpu sdtw dy");

            // Forward-only check.
            float *dist_fwd = (float *)malloc(desc.batch * sizeof(float));
            st = bm_cpu_seq_soft_dtw_f32(&desc, x, xl, y, yl, dist_fwd, NULL,
                                         NULL, 2u);
            CHECK(st == BM_OK, "cpu sdtw fwd-only");
            check_vec_strict(dist_fwd, dist_ref, desc.batch, 2e-5, 2e-5,
                             "cpu sdtw dist fwd-only");

            free(dist_fwd);
            free(x);
            free(y);
            free(xd);
            free(yd);
            free(dist);
            free(dx);
            free(dy);
            free(dist_ref);
            free(dx_ref);
            free(dy_ref);
            free(xl);
            free(yl);
        }
    }

    // Central finite differences on Soft-DTW dX and dY!
    {
        bm_seq_soft_dtw_desc desc = {2u, 6u, 7u, 4u, 1.25f};
        size_t nx = (size_t)desc.batch * desc.len_x * desc.dim;
        size_t ny = (size_t)desc.batch * desc.len_y * desc.dim;
        float *x = (float *)malloc(nx * sizeof(float));
        float *y = (float *)malloc(ny * sizeof(float));
        double *xd = (double *)malloc(nx * sizeof(double));
        double *yd = (double *)malloc(ny * sizeof(double));
        float dist[2], *dx = (float *)malloc(nx * sizeof(float)),
                       *dy = (float *)malloc(ny * sizeof(float));
        double *fd_x = (double *)malloc(nx * sizeof(double));
        double *fd_y = (double *)malloc(ny * sizeof(double));
        for (size_t i = 0u; i < nx; i++) {
            x[i] = rand_f32(&rng, -1.5f, 1.5f);
            xd[i] = (double)x[i];
        }
        for (size_t i = 0u; i < ny; i++) {
            y[i] = rand_f32(&rng, -1.5f, 1.5f);
            yd[i] = (double)y[i];
        }
        bm_status st = bm_cpu_seq_soft_dtw_f32(&desc, x, NULL, y, NULL, dist,
                                               dx, dy, 1u);
        CHECK(st == BM_OK, "sdtw fd run");
        const double h = 1e-6;
        double dp[2], dm[2];
        for (size_t idx = 0u; idx < nx; idx++) {
            uint32_t b = (uint32_t)(idx / ((size_t)desc.len_x * desc.dim));
            double orig = xd[idx];
            xd[idx] = orig + h;
            ref_sdtw_f64(&desc, xd, NULL, yd, NULL, dp, NULL, NULL);
            xd[idx] = orig - h;
            ref_sdtw_f64(&desc, xd, NULL, yd, NULL, dm, NULL, NULL);
            xd[idx] = orig;
            fd_x[idx] = (dp[b] - dm[b]) / (2.0 * h);
        }
        for (size_t idx = 0u; idx < ny; idx++) {
            uint32_t b = (uint32_t)(idx / ((size_t)desc.len_y * desc.dim));
            double orig = yd[idx];
            yd[idx] = orig + h;
            ref_sdtw_f64(&desc, xd, NULL, yd, NULL, dp, NULL, NULL);
            yd[idx] = orig - h;
            ref_sdtw_f64(&desc, xd, NULL, yd, NULL, dm, NULL, NULL);
            yd[idx] = orig;
            fd_y[idx] = (dp[b] - dm[b]) / (2.0 * h);
        }
        check_vec_strict(dx, fd_x, nx, 2e-5, 2e-5, "cpu sdtw dX central FD");
        check_vec_strict(dy, fd_y, ny, 2e-5, 2e-5, "cpu sdtw dY central FD");
        free(x);
        free(y);
        free(xd);
        free(yd);
        free(dx);
        free(dy);
        free(fd_x);
        free(fd_y);
    }

    // Hard DTW deterministic tie-breaking test (all-equal sequences: diag path).
    {
        bm_seq_soft_dtw_desc desc = {1u, 4u, 4u, 2u, 0.0f};
        float x[8] = {1, 1, 1, 1, 1, 1, 1, 1};
        float y[8] = {0, 0, 0, 0, 0, 0, 0, 0};
        float dist[1], dx[8], dy[8];
        CHECK(bm_cpu_seq_soft_dtw_f32(&desc, x, NULL, y, NULL, dist, dx, dy,
                                      1u) == BM_OK,
              "hard dtw tie run");
        CHECK(fabsf(dist[0] - 8.0f) < 1e-5f, "hard dtw tie dist=%.4f", dist[0]);
        for (int i = 0; i < 8; i++) {
            CHECK(fabsf(dx[i] - 2.0f) < 1e-5f && fabsf(dy[i] + 2.0f) < 1e-5f,
                  "hard dtw diag tie grad[%d]=%.3f/%.3f", i, dx[i], dy[i]);
        }
    }
}

static void test_cpu_crf_and_viterbi(void)
{
    uint64_t rng = 0xC4F0003ull;
    const uint32_t ks[4] = {1u, 9u, 32u, 65u};
    for (int ki = 0; ki < 4; ki++) {
        bm_seq_crf_desc desc = {5u, 13u, ks[ki]};
        size_t ne = (size_t)desc.batch * desc.max_time * desc.num_states;
        size_t na = (size_t)desc.num_states * desc.num_states;
        float *emit = (float *)malloc(ne * sizeof(float));
        float *trans = (float *)malloc(na * sizeof(float));
        float *st_tr = (float *)malloc(desc.num_states * sizeof(float));
        float *en_tr = (float *)malloc(desc.num_states * sizeof(float));
        double *emit_d = (double *)malloc(ne * sizeof(double));
        double *trans_d = (double *)malloc(na * sizeof(double));
        double *st_d = (double *)malloc(desc.num_states * sizeof(double));
        double *en_d = (double *)malloc(desc.num_states * sizeof(double));
        uint32_t lens[5] = {13u, 1u, 7u, 13u, 9u};

        for (size_t i = 0u; i < ne; i++) {
            emit[i] = rand_f32(&rng, -2.5f, 2.5f);
            emit_d[i] = (double)emit[i];
        }
        for (size_t i = 0u; i < na; i++) {
            // For ki == 1, test extreme dynamic range (triggers exact log fallback!).
            trans[i] = (ki == 1 && (i % 3u == 0u)) ? -180.0f
                                                   : rand_f32(&rng, -1.5f, 1.5f);
            trans_d[i] = (double)trans[i];
        }
        for (uint32_t k = 0u; k < desc.num_states; k++) {
            st_tr[k] = rand_f32(&rng, -1.0f, 1.0f);
            en_tr[k] = rand_f32(&rng, -1.0f, 1.0f);
            st_d[k] = (double)st_tr[k];
            en_d[k] = (double)en_tr[k];
        }

        int32_t *path = (int32_t *)malloc((size_t)desc.batch * desc.max_time *
                                          sizeof(int32_t));
        int32_t *path_ref = (int32_t *)malloc(
            (size_t)desc.batch * desc.max_time * sizeof(int32_t));
        float best_sc[5], log_z[5];
        double best_sc_ref[5], log_z_ref[5];
        float *nm = (float *)malloc(ne * sizeof(float));
        double *nm_ref = (double *)malloc(ne * sizeof(double));
        float *tm = (float *)malloc(na * sizeof(float));
        double *tm_ref = (double *)malloc(na * sizeof(double));

        CHECK(bm_cpu_seq_viterbi_f32(&desc, emit, trans, st_tr, en_tr, lens,
                                     path, best_sc, 4u) == BM_OK,
              "cpu viterbi");
        ref_viterbi_f64(&desc, emit_d, trans_d, st_d, en_d, lens, path_ref,
                        best_sc_ref);
        check_vec_strict(best_sc, best_sc_ref, desc.batch, 1e-5, 1e-5,
                         "cpu viterbi score");
        for (size_t i = 0u; i < (size_t)desc.batch * desc.max_time; i++) {
            CHECK(path[i] == path_ref[i], "cpu viterbi path[%zu] %d != %d", i,
                  path[i], path_ref[i]);
        }

        CHECK(bm_cpu_seq_crf_f32(&desc, emit, trans, st_tr, en_tr, lens, log_z,
                                 nm, tm, 4u) == BM_OK,
              "cpu crf");
        ref_crf_f64(&desc, emit_d, trans_d, st_d, en_d, lens, log_z_ref, nm_ref,
                    tm_ref);
        check_vec_strict(log_z, log_z_ref, desc.batch, 1e-5, 1e-5,
                         "cpu crf log_z");
        check_vec_strict(nm, nm_ref, ne, 1e-5, 1e-5, "cpu crf node_marg");
        check_vec_strict(tm, tm_ref, na, 2e-5, 2e-5, "cpu crf trans_marg");

        // Verify node marginals sum to exactly 1.0 over active frames & 0 padded.
        for (uint32_t b = 0u; b < desc.batch; b++) {
            for (uint32_t t = 0u; t < desc.max_time; t++) {
                double s = 0.0;
                for (uint32_t k = 0u; k < desc.num_states; k++) {
                    s += (double)nm[((size_t)b * desc.max_time + t) *
                                        desc.num_states +
                                    k];
                }
                double want = t < lens[b] ? 1.0 : 0.0;
                CHECK(fabs(s - want) < 1e-4, "crf marginal sum=%.6f want=%.1f",
                      s, want);
            }
        }

        free(emit);
        free(trans);
        free(st_tr);
        free(en_tr);
        free(emit_d);
        free(trans_d);
        free(st_d);
        free(en_d);
        free(path);
        free(path_ref);
        free(nm);
        free(nm_ref);
        free(tm);
        free(tm_ref);
    }

    // Viterbi exact lowest-state tie-breaking test (all zeros -> path of all 0s).
    {
        bm_seq_crf_desc desc = {2u, 6u, 8u};
        float emit[2 * 6 * 8] = {0};
        float trans[8 * 8] = {0};
        int32_t path[12];
        float best_sc[2];
        CHECK(bm_cpu_seq_viterbi_f32(&desc, emit, trans, NULL, NULL, NULL, path,
                                     best_sc, 2u) == BM_OK,
              "viterbi tie");
        for (int i = 0; i < 12; i++) {
            CHECK(path[i] == 0, "viterbi tie path[%d]=%d != 0", i, path[i]);
        }
    }
}

static void test_cpu_ctc_beam_bruteforce(void)
{
    uint64_t rng = 0xBEA1004ull;
    // Exact brute-force enumeration of ALL V^T paths for (T=4, V=4) and (T=5, V=3).
    for (uint32_t is_lp = 0u; is_lp <= 1u; is_lp++) {
        bm_seq_ctc_beam_desc desc = {4u, 4u, 4u, 0u, 32u, 8u, 4u, is_lp, 0u};
        size_t nlog = (size_t)desc.batch * desc.max_time * desc.vocab_size;
        float *logits = (float *)malloc(nlog * sizeof(float));
        for (size_t i = 0u; i < nlog; i++) {
            logits[i] = is_lp ? rand_f32(&rng, -3.5f, -0.3f)
                              : rand_f32(&rng, -2.5f, 2.5f);
        }
        // Make batch item 3 all-equal logits to stress lexicographic tie-breaking!
        for (size_t i = 3u * desc.max_time * desc.vocab_size; i < nlog; i++) {
            logits[i] = -1.0f;
        }
        int32_t out_tok[4 * 8 * 4];
        uint32_t out_len[4 * 8];
        float out_sc[4 * 8];
        CHECK(bm_cpu_seq_ctc_beam_search_f32(&desc, logits, NULL, out_tok,
                                             out_len, out_sc, 4u) == BM_OK,
              "cpu beam bf");

        bf_prefix bf[256];
        for (uint32_t b = 0u; b < desc.batch; b++) {
            uint32_t np = ref_ctc_bruteforce_f64(
                logits + (size_t)b * desc.max_time * desc.vocab_size,
                desc.max_time, desc.vocab_size, desc.blank_id, (int)is_lp, bf,
                256u);
            uint32_t lim = desc.top_k < np ? desc.top_k : np;
            for (uint32_t k = 0u; k < lim; k++) {
                uint32_t got_l = out_len[b * desc.top_k + k];
                float got_s = out_sc[b * desc.top_k + k];
                CHECK(fabs((double)got_s - bf[k].log_p) < 1e-4,
                      "beam bf b=%u k=%u score=%.6f ref=%.6f", b, k, got_s,
                      bf[k].log_p);
                // On unique-score items (b < 3) AND all-equal item (b == 3), check exact tokens!
                CHECK(got_l == bf[k].len, "beam bf b=%u k=%u len=%u ref=%u", b,
                      k, got_l, bf[k].len);
                const int32_t *gt =
                    out_tok + (b * desc.top_k + k) * desc.max_out_len;
                for (uint32_t p = 0u; p < got_l; p++) {
                    CHECK(gt[p] == bf[k].toks[p],
                          "beam bf b=%u k=%u tok[%u]=%d ref=%d", b, k, p, gt[p],
                          bf[k].toks[p]);
                }
                for (uint32_t p = got_l; p < desc.max_out_len; p++) {
                    CHECK(gt[p] == -1, "beam pad != -1");
                }
            }
        }
        free(logits);
    }

    // Zero input length & truncated max_out_len edge cases.
    {
        bm_seq_ctc_beam_desc desc = {2u, 6u, 5u, 4u, 4u, 3u, 2u, 0u, 0u};
        float logits[2 * 6 * 5] = {0};
        uint32_t il[2] = {0u, 6u};
        int32_t ot[2 * 3 * 2];
        uint32_t ol[2 * 3];
        float os[2 * 3];
        CHECK(bm_cpu_seq_ctc_beam_search_f32(&desc, logits, il, ot, ol, os,
                                             2u) == BM_OK,
              "beam zero len");
        CHECK(ol[0] == 0u && fabsf(os[0]) < 1e-6f && isinf(os[1]) &&
                  os[1] < 0.0f && isinf(os[2]) && os[2] < 0.0f,
              "beam T_b=0 contract");
        CHECK(ol[3] <= 2u, "beam max_out_len clamp");
    }
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
} cpu_tsan_arg;

static void *cpu_tsan_thread(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    uint64_t rng = 0x75A40000ull + a->tid * 997ull;

    bm_seq_ctc_desc cd = {8u, 12u, 16u, 5u, 0u, 0u, 1u};
    float *cl = (float *)malloc(8u * 12u * 16u * sizeof(float));
    float *cdl = (float *)malloc(8u * 12u * 16u * sizeof(float));
    int32_t ct[40];
    float closs[8];
    for (size_t i = 0u; i < 8u * 12u * 16u; i++) {
        cl[i] = rand_f32(&rng, -2.0f, 2.0f);
    }
    for (int i = 0; i < 40; i++) {
        ct[i] = 1 + (int)(splitmix64(&rng) % 15u);
    }

    bm_seq_soft_dtw_desc sd = {6u, 10u, 12u, 8u, 1.0f};
    float *sx = (float *)malloc(6u * 10u * 8u * sizeof(float));
    float *sy = (float *)malloc(6u * 12u * 8u * sizeof(float));
    float *sdx = (float *)malloc(6u * 10u * 8u * sizeof(float));
    float *sdy = (float *)malloc(6u * 12u * 8u * sizeof(float));
    float sdist[6];
    for (size_t i = 0u; i < 6u * 10u * 8u; i++) {
        sx[i] = rand_f32(&rng, -1.0f, 1.0f);
    }
    for (size_t i = 0u; i < 6u * 12u * 8u; i++) {
        sy[i] = rand_f32(&rng, -1.0f, 1.0f);
    }

    bm_seq_crf_desc crfd = {6u, 10u, 16u};
    float *ce = (float *)malloc(6u * 10u * 16u * sizeof(float));
    float *ca = (float *)malloc(16u * 16u * sizeof(float));
    float *cnm = (float *)malloc(6u * 10u * 16u * sizeof(float));
    float ctm[256], clz[6], cvsc[6];
    int32_t cvp[60];
    for (size_t i = 0u; i < 6u * 10u * 16u; i++) {
        ce[i] = rand_f32(&rng, -2.0f, 2.0f);
    }
    for (size_t i = 0u; i < 256u; i++) {
        ca[i] = rand_f32(&rng, -1.0f, 1.0f);
    }

    bm_seq_ctc_beam_desc bd = {4u, 8u, 16u, 0u, 4u, 2u, 8u, 0u, 0u};
    int32_t bt[4 * 2 * 8];
    uint32_t bl[8];
    float bs[8];

    for (int it = 0; it < 4; it++) {
        CHECK(bm_cpu_seq_ctc_loss_grad_f32(&cd, cl, NULL, ct, NULL, closs, cdl,
                                           2u) == BM_OK,
              "tsan cpu ctc");
        CHECK(bm_cpu_seq_soft_dtw_f32(&sd, sx, NULL, sy, NULL, sdist, sdx, sdy,
                                      2u) == BM_OK,
              "tsan cpu sdtw");
        CHECK(bm_cpu_seq_viterbi_f32(&crfd, ce, ca, NULL, NULL, NULL, cvp, cvsc,
                                     2u) == BM_OK,
              "tsan cpu viterbi");
        CHECK(bm_cpu_seq_crf_f32(&crfd, ce, ca, NULL, NULL, NULL, clz, cnm, ctm,
                                 2u) == BM_OK,
              "tsan cpu crf");
        CHECK(bm_cpu_seq_ctc_beam_search_f32(&bd, cl, NULL, bt, bl, bs, 2u) ==
                  BM_OK,
              "tsan cpu beam");
    }

    free(cl);
    free(cdl);
    free(sx);
    free(sy);
    free(sdx);
    free(sdy);
    free(ce);
    free(ca);
    free(cnm);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        pthread_create(&th[i], NULL, cpu_tsan_thread, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
    }
}

// ---------------------------------------------------------------------------
// Hardware Tests (Metal GPU, Full-Slot Private Matrix, Extreme Hetero Splits,
// Single-CB _encode 0xA5 Guard Canaries, & 4-Caller GPU/HETERO TSan Stress)
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0u ? bytes : 64u
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_priv(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0u ? bytes : 64u
                            options:MTLResourceStorageModePrivate];
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src,
                      id<MTLBuffer> dst, size_t bytes)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src
             sourceOffset:0u
                 toBuffer:dst
        destinationOffset:0u
                     size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "blit copy failed");
}

static int check_canary(const uint8_t *buf, size_t off, size_t doc_bytes,
                        size_t total_len, const char *tag)
{
    for (size_t i = 0u; i < off; i++) {
        if (buf[i] != 0xA5u) {
            CHECK(0, "%s pre-canary corrupted at byte %zu (got 0x%02x)", tag, i,
                  buf[i]);
            return 0;
        }
    }
    for (size_t i = off + doc_bytes; i < total_len; i++) {
        if (buf[i] != 0xA5u) {
            CHECK(0, "%s post-canary corrupted at byte %zu (doc_end=%zu got 0x%02x)",
                  tag, i, off + doc_bytes, buf[i]);
            return 0;
        }
    }
    return 1;
}

static void test_hw_gpu_and_tiers(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_seq *gpu = NULL;
    CHECK(bm_gpu_seq_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SEQ_GPU, &gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);
    CHECK(bm_gpu_seq_set_split(gpu, -0.1f) == BM_ERR_ARG, "neg split");
    CHECK(bm_gpu_seq_set_split(gpu, 1.0f) == BM_ERR_ARG, "split==1");
    CHECK(bm_gpu_seq_set_split(gpu, NAN) == BM_ERR_ARG, "nan split");
    CHECK(bm_gpu_seq_set_split(gpu, 0.5f) == BM_OK, "valid split");
    CHECK(bm_gpu_seq_set_split(gpu, 0.0f) == BM_OK, "auto split");

    uint64_t rng = 0x6905E001ull;

    // 1. CTC: both TG tier (L<=512) and general tier (L=540 > 512), is_lp=0/1, edge cases.
    {
        for (int tier = 0; tier < 2; tier++) {
            uint32_t B = tier == 0 ? 6u : 2u;
            uint32_t T = tier == 0 ? 19u : 600u;
            uint32_t V = tier == 0 ? 37u : 17u;
            uint32_t L = tier == 0 ? 7u : 540u;
            bm_seq_ctc_desc desc = {B, T, V, L, 0u, (uint32_t)tier, 1u};
            size_t nlog = (size_t)B * T * V;
            id<MTLBuffer> b_log = mk_sh(dev, nlog * 4u);
            id<MTLBuffer> b_il = mk_sh(dev, B * 4u);
            id<MTLBuffer> b_tgt = mk_sh(dev, (size_t)B * L * 4u);
            id<MTLBuffer> b_tl = mk_sh(dev, B * 4u);
            id<MTLBuffer> b_loss = mk_sh(dev, B * 4u);
            id<MTLBuffer> b_dlog = mk_sh(dev, nlog * 4u);

            float *lp = (float *)b_log.contents;
            uint32_t *il = (uint32_t *)b_il.contents;
            int32_t *tg = (int32_t *)b_tgt.contents;
            uint32_t *tl = (uint32_t *)b_tl.contents;
            for (size_t i = 0u; i < nlog; i++) {
                lp[i] = tier ? rand_f32(&rng, -3.5f, -0.5f)
                             : rand_f32(&rng, -2.5f, 2.5f);
            }
            for (uint32_t b = 0u; b < B; b++) {
                il[b] = (tier == 0 && b == 4u) ? 0u : T;
                tl[b] = (tier == 0 && b == 4u)
                            ? 0u
                            : ((tier == 0 && b == 5u) ? L : (L > 4u ? L - 2u : L));
                for (uint32_t l = 0u; l < L; l++) {
                    // Alternate distinct labels in tier 1 so repeats don't exceed T.
                    tg[(size_t)b * L + l] =
                        tier == 1 ? (int32_t)(1u + (l % 3u))
                                  : (int32_t)(1u + (splitmix64(&rng) % (V - 1u)));
                }
            }
            if (tier == 0) {
                il[5] = 2u; // impossible length on item 5
            }

            double gpu_ns = 0.0;
            CHECK(bm_gpu_seq_ctc_loss_grad_f32(
                      gpu, &desc, (__bridge void *)b_log, (__bridge void *)b_il,
                      (__bridge void *)b_tgt, (__bridge void *)b_tl,
                      (__bridge void *)b_loss, (__bridge void *)b_dlog,
                      &gpu_ns) == BM_OK,
                  "gpu ctc tier %d", tier);
            CHECK(gpu_ns > 0.0, "gpu ctc ns=%.1f", gpu_ns);

            float *cpu_loss = (float *)malloc(B * 4u);
            float *cpu_dlog = (float *)malloc(nlog * 4u);
            CHECK(bm_cpu_seq_ctc_loss_grad_f32(&desc, lp, il, tg, tl, cpu_loss,
                                               cpu_dlog, 4u) == BM_OK,
                  "cpu ctc parity");
            double *ref_l = (double *)malloc(B * sizeof(double));
            double *ref_d = (double *)malloc(nlog * sizeof(double));
            for (uint32_t i = 0u; i < B; i++) {
                ref_l[i] = (double)cpu_loss[i];
            }
            for (size_t i = 0u; i < nlog; i++) {
                ref_d[i] = (double)cpu_dlog[i];
            }
            check_vec_strict((const float *)b_loss.contents, ref_l, B, 2e-5,
                             2e-5, "gpu ctc loss");
            check_vec_strict((const float *)b_dlog.contents, ref_d, nlog, 3e-5,
                             3e-5, "gpu ctc dlogits");
            free(cpu_loss);
            free(cpu_dlog);
            free(ref_l);
            free(ref_d);
        }
    }

    // 2. Soft-DTW: gamma>0 TG tier, gamma>0 general tier (N=M=1030 > 1024),
    //    forward-only TG tier, and gamma==0 hard DTW.
    {
        const struct {
            uint32_t B, N, M, D;
            float gamma;
            int bwd;
        } cases[4] = {
            {5u, 33u, 29u, 11u, 1.0f, 1},
            {4u, 64u, 48u, 8u, 0.75f, 0},
            {4u, 25u, 31u, 7u, 0.0f, 1},
            {1u, 1030u, 1030u, 4u, 2.0f, 1},
        };
        for (int ci = 0; ci < 4; ci++) {
            bm_seq_soft_dtw_desc desc = {cases[ci].B, cases[ci].N, cases[ci].M,
                                         cases[ci].D, cases[ci].gamma};
            size_t nx = (size_t)desc.batch * desc.len_x * desc.dim;
            size_t ny = (size_t)desc.batch * desc.len_y * desc.dim;
            id<MTLBuffer> bx = mk_sh(dev, nx * 4u);
            id<MTLBuffer> by = mk_sh(dev, ny * 4u);
            id<MTLBuffer> bd = mk_sh(dev, desc.batch * 4u);
            id<MTLBuffer> bdx = cases[ci].bwd ? mk_sh(dev, nx * 4u) : nil;
            id<MTLBuffer> bdy = cases[ci].bwd ? mk_sh(dev, ny * 4u) : nil;

            float *xp = (float *)bx.contents;
            float *yp = (float *)by.contents;
            for (size_t i = 0u; i < nx; i++) {
                xp[i] = rand_f32(&rng, -1.0f, 1.0f);
            }
            for (size_t i = 0u; i < ny; i++) {
                yp[i] = rand_f32(&rng, -1.0f, 1.0f);
            }

            CHECK(bm_gpu_seq_soft_dtw_f32(
                      gpu, &desc, (__bridge void *)bx, NULL, (__bridge void *)by,
                      NULL, (__bridge void *)bd, (__bridge void *)bdx,
                      (__bridge void *)bdy, NULL) == BM_OK,
                  "gpu sdtw case %d", ci);

            float *cd = (float *)malloc(desc.batch * 4u);
            float *cdx = cases[ci].bwd ? (float *)malloc(nx * 4u) : NULL;
            float *cdy = cases[ci].bwd ? (float *)malloc(ny * 4u) : NULL;
            CHECK(bm_cpu_seq_soft_dtw_f32(&desc, xp, NULL, yp, NULL, cd, cdx,
                                          cdy, 4u) == BM_OK,
                  "cpu sdtw parity %d", ci);

            double *rd = (double *)malloc(desc.batch * sizeof(double));
            for (uint32_t i = 0u; i < desc.batch; i++) {
                rd[i] = (double)cd[i];
            }
            check_vec_strict((const float *)bd.contents, rd, desc.batch, 3e-5,
                             3e-5, "gpu sdtw dist");
            if (cases[ci].bwd) {
                double *rx = (double *)malloc(nx * sizeof(double));
                double *ry = (double *)malloc(ny * sizeof(double));
                for (size_t i = 0u; i < nx; i++) {
                    rx[i] = (double)cdx[i];
                }
                for (size_t i = 0u; i < ny; i++) {
                    ry[i] = (double)cdy[i];
                }
                double gtol = cases[ci].N > 512u ? 1e-4 : 5e-5;
                check_vec_strict((const float *)bdx.contents, rx, nx, gtol,
                                 gtol, "gpu sdtw dx");
                check_vec_strict((const float *)bdy.contents, ry, ny, gtol,
                                 gtol, "gpu sdtw dy");
                free(rx);
                free(ry);
            }
            free(rd);
            free(cd);
            free(cdx);
            free(cdy);
        }
    }

    // 3. Viterbi & CRF across ALL K tiers: 1, 32 (tg32), 64 (tg64/tg_mat),
    //    128 (gen), 260 (>256 u32 bp), and 520 (>512 dev-backed CRF!).
    {
        const uint32_t ks[6] = {1u, 32u, 64u, 128u, 260u, 520u};
        for (int ki = 0; ki < 6; ki++) {
            uint32_t K = ks[ki];
            uint32_t B = K > 128u ? 2u : 7u;
            uint32_t T = K > 128u ? 5u : 17u;
            bm_seq_crf_desc desc = {B, T, K};
            size_t ne = (size_t)B * T * K;
            size_t na = (size_t)K * K;
            id<MTLBuffer> be = mk_sh(dev, ne * 4u);
            id<MTLBuffer> ba = mk_sh(dev, na * 4u);
            id<MTLBuffer> bst = mk_sh(dev, K * 4u);
            id<MTLBuffer> ben = mk_sh(dev, K * 4u);
            id<MTLBuffer> bsl = mk_sh(dev, B * 4u);
            id<MTLBuffer> bp = mk_sh(dev, (size_t)B * T * 4u);
            id<MTLBuffer> bsc = mk_sh(dev, B * 4u);
            id<MTLBuffer> blz = mk_sh(dev, B * 4u);
            id<MTLBuffer> bnm = mk_sh(dev, ne * 4u);
            id<MTLBuffer> btm = mk_sh(dev, na * 4u);

            float *ep = (float *)be.contents;
            float *ap = (float *)ba.contents;
            float *stp = (float *)bst.contents;
            float *enp = (float *)ben.contents;
            uint32_t *slp = (uint32_t *)bsl.contents;
            for (size_t i = 0u; i < ne; i++) {
                ep[i] = rand_f32(&rng, -2.0f, 2.0f);
            }
            for (size_t i = 0u; i < na; i++) {
                // Stress extreme dynamic range fallback on K==64!
                ap[i] = (K == 64u && (i % 5u == 0u)) ? -160.0f
                                                     : rand_f32(&rng, -1.0f, 1.0f);
            }
            for (uint32_t k = 0u; k < K; k++) {
                stp[k] = rand_f32(&rng, -0.5f, 0.5f);
                enp[k] = rand_f32(&rng, -0.5f, 0.5f);
            }
            for (uint32_t b = 0u; b < B; b++) {
                slp[b] = (b == 0u && T > 2u) ? (T - 2u) : T;
            }

            CHECK(bm_gpu_seq_viterbi_f32(
                      gpu, &desc, (__bridge void *)be, (__bridge void *)ba,
                      (__bridge void *)bst, (__bridge void *)ben,
                      (__bridge void *)bsl, (__bridge void *)bp,
                      (__bridge void *)bsc, NULL) == BM_OK,
                  "gpu viterbi K=%u", K);
            CHECK(bm_gpu_seq_crf_f32(
                      gpu, &desc, (__bridge void *)be, (__bridge void *)ba,
                      (__bridge void *)bst, (__bridge void *)ben,
                      (__bridge void *)bsl, (__bridge void *)blz,
                      (__bridge void *)bnm, (__bridge void *)btm, NULL) == BM_OK,
                  "gpu crf K=%u", K);

            int32_t *cp = (int32_t *)malloc((size_t)B * T * 4u);
            float *csc = (float *)malloc(B * 4u);
            float *clz = (float *)malloc(B * 4u);
            float *cnm = (float *)malloc(ne * 4u);
            float *ctm = (float *)malloc(na * 4u);
            CHECK(bm_cpu_seq_viterbi_f32(&desc, ep, ap, stp, enp, slp, cp, csc,
                                         4u) == BM_OK,
                  "cpu viterbi K=%u", K);
            CHECK(bm_cpu_seq_crf_f32(&desc, ep, ap, stp, enp, slp, clz, cnm,
                                     ctm, 4u) == BM_OK,
                  "cpu crf K=%u", K);

            const int32_t *gp = (const int32_t *)bp.contents;
            for (size_t i = 0u; i < (size_t)B * T; i++) {
                CHECK(gp[i] == cp[i], "gpu viterbi K=%u path[%zu] %d != %d", K,
                      i, gp[i], cp[i]);
            }
            double *ref_sc = (double *)malloc(B * sizeof(double));
            double *ref_lz = (double *)malloc(B * sizeof(double));
            double *ref_nm = (double *)malloc(ne * sizeof(double));
            double *ref_tm = (double *)malloc(na * sizeof(double));
            for (uint32_t i = 0u; i < B; i++) {
                ref_sc[i] = (double)csc[i];
                ref_lz[i] = (double)clz[i];
            }
            for (size_t i = 0u; i < ne; i++) {
                ref_nm[i] = (double)cnm[i];
            }
            for (size_t i = 0u; i < na; i++) {
                ref_tm[i] = (double)ctm[i];
            }
            check_vec_strict((const float *)bsc.contents, ref_sc, B, 2e-5, 2e-5,
                             "gpu viterbi score");
            check_vec_strict((const float *)blz.contents, ref_lz, B, 2e-5, 2e-5,
                             "gpu crf log_z");
            check_vec_strict((const float *)bnm.contents, ref_nm, ne, 3e-5, 3e-5,
                             "gpu crf node_marg");
            check_vec_strict((const float *)btm.contents, ref_tm, na, 4e-5, 4e-5,
                             "gpu crf trans_marg");

            free(cp);
            free(csc);
            free(clz);
            free(cnm);
            free(ctm);
            free(ref_sc);
            free(ref_lz);
            free(ref_nm);
            free(ref_tm);
        }

        // 3b. Divergent simdgroup log-domain fallback in seq_crf_fb_tg32 (K=16):
        // normal transitions everywhere except column j=7 and row i=3 set to -180
        // plus one extreme emission, forcing some lanes into fallback while peers
        // take the fast rescaled path. Must match pure-double ref_crf_f64!
        {
            const uint32_t B = 4u, T = 10u, K = 16u;
            bm_seq_crf_desc desc = {B, T, K};
            size_t ne = (size_t)B * T * K, na = (size_t)K * K;
            id<MTLBuffer> be = mk_sh(dev, ne * 4u);
            id<MTLBuffer> ba = mk_sh(dev, na * 4u);
            id<MTLBuffer> blz = mk_sh(dev, B * 4u);
            id<MTLBuffer> bnm = mk_sh(dev, ne * 4u);
            id<MTLBuffer> btm = mk_sh(dev, na * 4u);
            float *ep = (float *)be.contents;
            float *ap = (float *)ba.contents;
            double *ed = (double *)malloc(ne * sizeof(double));
            double *ad = (double *)malloc(na * sizeof(double));
            for (size_t i = 0u; i < ne; i++) {
                ep[i] = rand_f32(&rng, -1.5f, 1.5f);
            }
            ep[(size_t)4u * K + 5u] = -180.0f;
            for (uint32_t i = 0u; i < K; i++) {
                for (uint32_t j = 0u; j < K; j++) {
                    float v = rand_f32(&rng, -1.0f, 1.0f);
                    if (j == 7u || i == 3u) {
                        v = -180.0f;
                    }
                    ap[(size_t)i * K + j] = v;
                }
            }
            for (size_t i = 0u; i < ne; i++) {
                ed[i] = (double)ep[i];
            }
            for (size_t i = 0u; i < na; i++) {
                ad[i] = (double)ap[i];
            }
            CHECK(bm_gpu_seq_crf_f32(gpu, &desc, (__bridge void *)be,
                                     (__bridge void *)ba, NULL, NULL, NULL,
                                     (__bridge void *)blz, (__bridge void *)bnm,
                                     (__bridge void *)btm, NULL) == BM_OK,
                  "gpu crf tg32 divergent fallback");
            double *rlz = (double *)malloc(B * sizeof(double));
            double *rnm = (double *)malloc(ne * sizeof(double));
            double *rtm = (double *)malloc(na * sizeof(double));
            ref_crf_f64(&desc, ed, ad, NULL, NULL, NULL, rlz, rnm, rtm);
            check_vec_strict((const float *)blz.contents, rlz, B, 2e-5, 2e-5,
                             "gpu crf tg32 div log_z");
            check_vec_strict((const float *)bnm.contents, rnm, ne, 3e-5, 3e-5,
                             "gpu crf tg32 div node_marg");
            check_vec_strict((const float *)btm.contents, rtm, na, 4e-5, 4e-5,
                             "gpu crf tg32 div trans_marg");
            free(ed);
            free(ad);
            free(rlz);
            free(rnm);
            free(rtm);
        }

        // 3c. Viterbi tg32 (K=16) NaN-emission safety: must not OOB on ctz(0).
        {
            const uint32_t B = 2u, T = 6u, K = 16u;
            bm_seq_crf_desc desc = {B, T, K};
            size_t ne = (size_t)B * T * K, na = (size_t)K * K;
            id<MTLBuffer> be = mk_sh(dev, ne * 4u);
            id<MTLBuffer> ba = mk_sh(dev, na * 4u);
            id<MTLBuffer> bp = mk_sh(dev, (size_t)B * T * 4u);
            id<MTLBuffer> bsc = mk_sh(dev, B * 4u);
            float *ep = (float *)be.contents;
            float *ap = (float *)ba.contents;
            for (size_t i = 0u; i < ne; i++) {
                ep[i] = 0.0f;
            }
            for (size_t i = 0u; i < na; i++) {
                ap[i] = 0.0f;
            }
            for (uint32_t k = 0u; k < K; k++) {
                ep[(size_t)(T - 1u) * K + k] = NAN;
            }
            CHECK(bm_gpu_seq_viterbi_f32(gpu, &desc, (__bridge void *)be,
                                         (__bridge void *)ba, NULL, NULL, NULL,
                                         (__bridge void *)bp,
                                         (__bridge void *)bsc, NULL) == BM_OK,
                  "gpu viterbi tg32 NaN safe");
            const int32_t *gp = (const int32_t *)bp.contents;
            for (size_t i = 0u; i < (size_t)B * T; i++) {
                CHECK(gp[i] >= 0 && gp[i] < (int32_t)K,
                      "gpu viterbi tg32 NaN path[%zu]=%d in bounds", i, gp[i]);
            }
        }
    }

    // 4. CTC Beam Search: brute-force exact small (T=4,V=4), large V=2000 pruning,
    //    AND all-equal logits fallback (cut_tot > 512)!
    {
        const struct {
            uint32_t B, T, V, W, K;
            int all_eq;
        } bcases[3] = {
            {4u, 4u, 4u, 32u, 6u, 0},
            {5u, 16u, 2000u, 8u, 4u, 0},
            {2u, 6u, 700u, 4u, 4u, 1},
        };
        for (int ci = 0; ci < 3; ci++) {
            bm_seq_ctc_beam_desc desc = {bcases[ci].B, bcases[ci].T,
                                         bcases[ci].V, 0u,
                                         bcases[ci].W, bcases[ci].K,
                                         bcases[ci].T, 0u,
                                         0u};
            size_t nlog = (size_t)desc.batch * desc.max_time * desc.vocab_size;
            size_t ntok = (size_t)desc.batch * desc.top_k * desc.max_out_len;
            size_t nbk = (size_t)desc.batch * desc.top_k;
            id<MTLBuffer> bl = mk_sh(dev, nlog * 4u);
            id<MTLBuffer> bot = mk_sh(dev, ntok * 4u);
            id<MTLBuffer> bol = mk_sh(dev, nbk * 4u);
            id<MTLBuffer> bos = mk_sh(dev, nbk * 4u);
            float *lp = (float *)bl.contents;
            for (size_t i = 0u; i < nlog; i++) {
                lp[i] = bcases[ci].all_eq ? 0.5f : rand_f32(&rng, -3.0f, 3.0f);
            }
            CHECK(bm_gpu_seq_ctc_beam_search_f32(
                      gpu, &desc, (__bridge void *)bl, NULL,
                      (__bridge void *)bot, (__bridge void *)bol,
                      (__bridge void *)bos, NULL) == BM_OK,
                  "gpu beam case %d", ci);

            int32_t *ct = (int32_t *)malloc(ntok * 4u);
            uint32_t *cl = (uint32_t *)malloc(nbk * 4u);
            float *cs = (float *)malloc(nbk * 4u);
            CHECK(bm_cpu_seq_ctc_beam_search_f32(&desc, lp, NULL, ct, cl, cs,
                                                 4u) == BM_OK,
                  "cpu beam parity %d", ci);

            const int32_t *gt = (const int32_t *)bot.contents;
            const uint32_t *gl = (const uint32_t *)bol.contents;
            const float *gs = (const float *)bos.contents;
            for (size_t i = 0u; i < nbk; i++) {
                CHECK(gl[i] == cl[i], "gpu beam c=%d len[%zu] %u != %u", ci, i,
                      gl[i], cl[i]);
                CHECK(fabsf(gs[i] - cs[i]) < 1e-4f,
                      "gpu beam c=%d sc[%zu] %.5f != %.5f", ci, i, gs[i], cs[i]);
            }
            for (size_t i = 0u; i < ntok; i++) {
                CHECK(gt[i] == ct[i], "gpu beam c=%d tok[%zu] %d != %d", ci, i,
                      gt[i], ct[i]);
            }
            free(ct);
            free(cl);
            free(cs);
        }
    }

    bm_gpu_seq_free(gpu);
}

static void test_hw_private_buffer_matrix(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_seq *eng_cpu = NULL, *eng_het = NULL, *eng_gpu = NULL,
               *eng_auto = NULL;
    CHECK(bm_gpu_seq_create((__bridge void *)dev, (__bridge void *)q, BM_SEQ_CPU,
                            &eng_cpu, NULL, 0u) == BM_OK,
          "create cpu");
    CHECK(bm_gpu_seq_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SEQ_HETERO, &eng_het, NULL, 0u) == BM_OK,
          "create het");
    CHECK(bm_gpu_seq_create((__bridge void *)dev, (__bridge void *)q, BM_SEQ_GPU,
                            &eng_gpu, NULL, 0u) == BM_OK,
          "create gpu");
    CHECK(bm_gpu_seq_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SEQ_AUTO, &eng_auto, NULL, 0u) == BM_OK,
          "create auto");

    // Test B==1, T==1, N==1, M==1, K==1 edge cases under BOTH BM_SEQ_GPU and BM_SEQ_AUTO
    // with ALL buffers private AND each single buffer slot private under CPU/HETERO rejection!
    // 1) CTC (6 buffer slots: logits, in_lens, targets, target_lens, loss, dlogits)
    {
        bm_seq_ctc_desc desc = {1u, 1u, 4u, 1u, 0u, 0u, 1u};
        id<MTLBuffer> sh[6] = {mk_sh(dev, 16u), mk_sh(dev, 4u), mk_sh(dev, 4u),
                               mk_sh(dev, 4u),  mk_sh(dev, 4u), mk_sh(dev, 16u)};
        id<MTLBuffer> pr[6] = {mk_priv(dev, 16u), mk_priv(dev, 4u),
                               mk_priv(dev, 4u),  mk_priv(dev, 4u),
                               mk_priv(dev, 4u),  mk_priv(dev, 16u)};
        float ldata[4] = {0.2f, 1.5f, -0.3f, 0.1f};
        uint32_t one = 1u;
        int32_t tok = 1;
        memcpy(sh[0].contents, ldata, 16u);
        memcpy(sh[1].contents, &one, 4u);
        memcpy(sh[2].contents, &tok, 4u);
        memcpy(sh[3].contents, &one, 4u);
        for (int i = 0; i < 4; i++) {
            blit_copy(q, sh[i], pr[i], i == 0 ? 16u : 4u);
        }
        // Reject EVERY active slot private under CPU and HETERO.
        for (int slot = 0; slot < 6; slot++) {
            id<MTLBuffer> b[6];
            for (int j = 0; j < 6; j++) {
                b[j] = (j == slot) ? pr[j] : sh[j];
            }
            CHECK(bm_gpu_seq_ctc_loss_grad_f32(
                      eng_cpu, &desc, (__bridge void *)b[0],
                      (__bridge void *)b[1], (__bridge void *)b[2],
                      (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], NULL) == BM_ERR_ARG,
                  "ctc cpu reject priv slot %d", slot);
            CHECK(bm_gpu_seq_ctc_loss_grad_f32(
                      eng_het, &desc, (__bridge void *)b[0],
                      (__bridge void *)b[1], (__bridge void *)b[2],
                      (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], NULL) == BM_ERR_ARG,
                  "ctc het reject priv slot %d", slot);
        }
        // Succeed with ALL private on B==1, T==1 under GPU and AUTO!
        CHECK(bm_gpu_seq_ctc_loss_grad_f32(
                  eng_gpu, &desc, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5],
                  NULL) == BM_OK,
              "ctc gpu all-priv B=1 T=1");
        CHECK(bm_gpu_seq_ctc_loss_grad_f32(
                  eng_auto, &desc, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5],
                  NULL) == BM_OK,
              "ctc auto all-priv B=1 T=1");
        blit_copy(q, pr[4], sh[4], 4u);
        blit_copy(q, pr[5], sh[5], 16u);
        float ref_loss[1], ref_dlog[4];
        bm_cpu_seq_ctc_loss_grad_f32(&desc, ldata, &one, &tok, &one, ref_loss,
                                     ref_dlog, 1u);
        CHECK(fabsf(*(float *)sh[4].contents - ref_loss[0]) < 1e-5f,
              "ctc priv B=1 loss parity");
        for (int i = 0; i < 4; i++) {
            CHECK(fabsf(((float *)sh[5].contents)[i] - ref_dlog[i]) < 1e-5f,
                  "ctc priv B=1 grad[%d] parity", i);
        }
    }

    // 2) Soft-DTW (7 slots: x, x_lens, y, y_lens, dist, dx, dy) at B=1, N=1, M=1, D=2
    {
        bm_seq_soft_dtw_desc desc = {1u, 1u, 1u, 2u, 1.0f};
        id<MTLBuffer> sh[7] = {mk_sh(dev, 8u), mk_sh(dev, 4u), mk_sh(dev, 8u),
                               mk_sh(dev, 4u), mk_sh(dev, 4u), mk_sh(dev, 8u),
                               mk_sh(dev, 8u)};
        id<MTLBuffer> pr[7] = {mk_priv(dev, 8u), mk_priv(dev, 4u),
                               mk_priv(dev, 8u), mk_priv(dev, 4u),
                               mk_priv(dev, 4u), mk_priv(dev, 8u),
                               mk_priv(dev, 8u)};
        float xv[2] = {1.5f, -0.5f}, yv[2] = {0.5f, 0.5f};
        uint32_t one = 1u;
        memcpy(sh[0].contents, xv, 8u);
        memcpy(sh[1].contents, &one, 4u);
        memcpy(sh[2].contents, yv, 8u);
        memcpy(sh[3].contents, &one, 4u);
        for (int i = 0; i < 4; i++) {
            blit_copy(q, sh[i], pr[i], (i == 0 || i == 2) ? 8u : 4u);
        }
        for (int slot = 0; slot < 7; slot++) {
            id<MTLBuffer> b[7];
            for (int j = 0; j < 7; j++) {
                b[j] = (j == slot) ? pr[j] : sh[j];
            }
            CHECK(bm_gpu_seq_soft_dtw_f32(
                      eng_cpu, &desc, (__bridge void *)b[0],
                      (__bridge void *)b[1], (__bridge void *)b[2],
                      (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], (__bridge void *)b[6],
                      NULL) == BM_ERR_ARG,
                  "sdtw cpu reject priv slot %d", slot);
            CHECK(bm_gpu_seq_soft_dtw_f32(
                      eng_het, &desc, (__bridge void *)b[0],
                      (__bridge void *)b[1], (__bridge void *)b[2],
                      (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], (__bridge void *)b[6],
                      NULL) == BM_ERR_ARG,
                  "sdtw het reject priv slot %d", slot);
        }
        CHECK(bm_gpu_seq_soft_dtw_f32(
                  eng_gpu, &desc, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5],
                  (__bridge void *)pr[6], NULL) == BM_OK,
              "sdtw gpu all-priv N=1 M=1");
        CHECK(bm_gpu_seq_soft_dtw_f32(
                  eng_auto, &desc, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5],
                  (__bridge void *)pr[6], NULL) == BM_OK,
              "sdtw auto all-priv N=1 M=1");
        blit_copy(q, pr[4], sh[4], 4u);
        CHECK(fabsf(*(float *)sh[4].contents - 2.0f) < 1e-5f,
              "sdtw priv N=1 dist=%.4f", *(float *)sh[4].contents);
    }

    // 3) Viterbi (7 slots) & CRF (8 slots) at B=1, T=1, K=1
    {
        bm_seq_crf_desc desc = {1u, 1u, 1u};
        id<MTLBuffer> sh[8], pr[8];
        for (int i = 0; i < 8; i++) {
            sh[i] = mk_sh(dev, 4u);
            pr[i] = mk_priv(dev, 4u);
        }
        float v = 1.25f;
        uint32_t one = 1u;
        memcpy(sh[0].contents, &v, 4u);
        memcpy(sh[1].contents, &v, 4u);
        memcpy(sh[2].contents, &v, 4u);
        memcpy(sh[3].contents, &v, 4u);
        memcpy(sh[4].contents, &one, 4u);
        for (int i = 0; i < 5; i++) {
            blit_copy(q, sh[i], pr[i], 4u);
        }
        for (int slot = 0; slot < 7; slot++) {
            id<MTLBuffer> b[7];
            for (int j = 0; j < 7; j++) {
                b[j] = (j == slot) ? pr[j] : sh[j];
            }
            CHECK(bm_gpu_seq_viterbi_f32(
                      eng_cpu, &desc, (__bridge void *)b[0],
                      (__bridge void *)b[1], (__bridge void *)b[2],
                      (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], (__bridge void *)b[6],
                      NULL) == BM_ERR_ARG,
                  "vit cpu reject priv %d", slot);
            CHECK(bm_gpu_seq_viterbi_f32(
                      eng_het, &desc, (__bridge void *)b[0],
                      (__bridge void *)b[1], (__bridge void *)b[2],
                      (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], (__bridge void *)b[6],
                      NULL) == BM_ERR_ARG,
                  "vit het reject priv %d", slot);
        }
        CHECK(bm_gpu_seq_viterbi_f32(
                  eng_auto, &desc, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5],
                  (__bridge void *)pr[6], NULL) == BM_OK,
              "vit auto all-priv B=1 T=1 K=1");
        for (int slot = 0; slot < 8; slot++) {
            id<MTLBuffer> b[8];
            for (int j = 0; j < 8; j++) {
                b[j] = (j == slot) ? pr[j] : sh[j];
            }
            CHECK(bm_gpu_seq_crf_f32(
                      eng_cpu, &desc, (__bridge void *)b[0],
                      (__bridge void *)b[1], (__bridge void *)b[2],
                      (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], (__bridge void *)b[6],
                      (__bridge void *)b[7], NULL) == BM_ERR_ARG,
                  "crf cpu reject priv %d", slot);
            CHECK(bm_gpu_seq_crf_f32(
                      eng_het, &desc, (__bridge void *)b[0],
                      (__bridge void *)b[1], (__bridge void *)b[2],
                      (__bridge void *)b[3], (__bridge void *)b[4],
                      (__bridge void *)b[5], (__bridge void *)b[6],
                      (__bridge void *)b[7], NULL) == BM_ERR_ARG,
                  "crf het reject priv %d", slot);
        }
        CHECK(bm_gpu_seq_crf_f32(
                  eng_auto, &desc, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5],
                  (__bridge void *)pr[6], (__bridge void *)pr[7],
                  NULL) == BM_OK,
              "crf auto all-priv B=1 T=1 K=1");
        blit_copy(q, pr[5], sh[5], 4u);
        CHECK(fabsf(*(float *)sh[5].contents - 3.75f) < 1e-5f,
              "crf priv B=1 log_z=%.4f", *(float *)sh[5].contents);
    }

    // 4) CTC Beam Search (5 slots) at B=1, T=1, V=2
    {
        bm_seq_ctc_beam_desc desc = {1u, 1u, 2u, 0u, 1u, 1u, 1u, 0u, 0u};
        id<MTLBuffer> sh[5] = {mk_sh(dev, 8u), mk_sh(dev, 4u), mk_sh(dev, 4u),
                               mk_sh(dev, 4u), mk_sh(dev, 4u)};
        id<MTLBuffer> pr[5] = {mk_priv(dev, 8u), mk_priv(dev, 4u),
                               mk_priv(dev, 4u), mk_priv(dev, 4u),
                               mk_priv(dev, 4u)};
        float lg[2] = {-1.0f, 2.0f};
        uint32_t one = 1u;
        memcpy(sh[0].contents, lg, 8u);
        memcpy(sh[1].contents, &one, 4u);
        blit_copy(q, sh[0], pr[0], 8u);
        blit_copy(q, sh[1], pr[1], 4u);
        for (int slot = 0; slot < 5; slot++) {
            id<MTLBuffer> b[5];
            for (int j = 0; j < 5; j++) {
                b[j] = (j == slot) ? pr[j] : sh[j];
            }
            CHECK(bm_gpu_seq_ctc_beam_search_f32(
                      eng_cpu, &desc, (__bridge void *)b[0],
                      (__bridge void *)b[1], (__bridge void *)b[2],
                      (__bridge void *)b[3], (__bridge void *)b[4],
                      NULL) == BM_ERR_ARG,
                  "beam cpu reject priv %d", slot);
            CHECK(bm_gpu_seq_ctc_beam_search_f32(
                      eng_het, &desc, (__bridge void *)b[0],
                      (__bridge void *)b[1], (__bridge void *)b[2],
                      (__bridge void *)b[3], (__bridge void *)b[4],
                      NULL) == BM_ERR_ARG,
                  "beam het reject priv %d", slot);
        }
        CHECK(bm_gpu_seq_ctc_beam_search_f32(
                  eng_auto, &desc, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], NULL) == BM_OK,
              "beam auto all-priv B=1 T=1");
        blit_copy(q, pr[2], sh[2], 4u);
        CHECK(*(int32_t *)sh[2].contents == 1, "beam priv B=1 tok=%d",
              *(int32_t *)sh[2].contents);
    }

    bm_gpu_seq_free(eng_cpu);
    bm_gpu_seq_free(eng_het);
    bm_gpu_seq_free(eng_gpu);
    bm_gpu_seq_free(eng_auto);
}

static void test_hw_hetero_extreme_splits(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_seq *het = NULL;
    CHECK(bm_gpu_seq_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SEQ_HETERO, &het, NULL, 0u) == BM_OK,
          "create het");
    uint64_t rng = 0x4E7E0005ull;
    const float splits[4] = {0.01f, 0.50f, 0.99f, 0.0f};

    // Odd batch & odd strides (forcing non-trivial cacheline_step_u64 & aligned max_gpu!)
    const uint32_t B = 67u;

    // 1. CTC hetero
    {
        bm_seq_ctc_desc desc = {B, 17u, 33u, 5u, 0u, 0u, 1u};
        size_t nlog = (size_t)B * 17u * 33u;
        id<MTLBuffer> bl = mk_sh(dev, nlog * 4u);
        id<MTLBuffer> bt = mk_sh(dev, (size_t)B * 5u * 4u);
        id<MTLBuffer> bloss = mk_sh(dev, B * 4u);
        id<MTLBuffer> bdl = mk_sh(dev, nlog * 4u);
        float *lp = (float *)bl.contents;
        int32_t *tp = (int32_t *)bt.contents;
        for (size_t i = 0u; i < nlog; i++) {
            lp[i] = rand_f32(&rng, -2.0f, 2.0f);
        }
        for (size_t i = 0u; i < (size_t)B * 5u; i++) {
            tp[i] = (int32_t)(1u + (splitmix64(&rng) % 32u));
        }
        float *cl = (float *)malloc(B * 4u), *cdl = (float *)malloc(nlog * 4u);
        bm_cpu_seq_ctc_loss_grad_f32(&desc, lp, NULL, tp, NULL, cl, cdl, 4u);
        double *rl = (double *)malloc(B * sizeof(double)),
               *rd = (double *)malloc(nlog * sizeof(double));
        for (uint32_t i = 0u; i < B; i++) {
            rl[i] = cl[i];
        }
        for (size_t i = 0u; i < nlog; i++) {
            rd[i] = cdl[i];
        }
        for (int si = 0; si < 4; si++) {
            bm_gpu_seq_set_split(het, splits[si]);
            for (int r = 0; r < (si == 3 ? 5 : 1); r++) {
                memset(bloss.contents, 0xCC, B * 4u);
                memset(bdl.contents, 0xCC, nlog * 4u);
                CHECK(bm_gpu_seq_ctc_loss_grad_f32(
                          het, &desc, (__bridge void *)bl, NULL,
                          (__bridge void *)bt, NULL, (__bridge void *)bloss,
                          (__bridge void *)bdl, NULL) == BM_OK,
                      "het ctc split=%.2f", splits[si]);
                check_vec_strict((const float *)bloss.contents, rl, B, 2e-5,
                                 2e-5, "het ctc loss");
                check_vec_strict((const float *)bdl.contents, rd, nlog, 3e-5,
                                 3e-5, "het ctc dlogits");
            }
        }
        free(cl);
        free(cdl);
        free(rl);
        free(rd);
    }

    // 2. Soft-DTW hetero (odd N=13, M=19, D=7)
    {
        bm_seq_soft_dtw_desc desc = {B, 13u, 19u, 7u, 1.0f};
        size_t nx = (size_t)B * 13u * 7u, ny = (size_t)B * 19u * 7u;
        id<MTLBuffer> bx = mk_sh(dev, nx * 4u), by = mk_sh(dev, ny * 4u);
        id<MTLBuffer> bd = mk_sh(dev, B * 4u), bdx = mk_sh(dev, nx * 4u),
                      bdy = mk_sh(dev, ny * 4u);
        for (size_t i = 0u; i < nx; i++) {
            ((float *)bx.contents)[i] = rand_f32(&rng, -1.0f, 1.0f);
        }
        for (size_t i = 0u; i < ny; i++) {
            ((float *)by.contents)[i] = rand_f32(&rng, -1.0f, 1.0f);
        }
        float *cd = (float *)malloc(B * 4u), *cdx = (float *)malloc(nx * 4u),
              *cdy = (float *)malloc(ny * 4u);
        bm_cpu_seq_soft_dtw_f32(&desc, (float *)bx.contents, NULL,
                                (float *)by.contents, NULL, cd, cdx, cdy, 4u);
        double *rd = (double *)malloc(B * sizeof(double)),
               *rx = (double *)malloc(nx * sizeof(double)),
               *ry = (double *)malloc(ny * sizeof(double));
        for (uint32_t i = 0u; i < B; i++) {
            rd[i] = cd[i];
        }
        for (size_t i = 0u; i < nx; i++) {
            rx[i] = cdx[i];
        }
        for (size_t i = 0u; i < ny; i++) {
            ry[i] = cdy[i];
        }
        for (int si = 0; si < 4; si++) {
            bm_gpu_seq_set_split(het, splits[si]);
            for (int r = 0; r < (si == 3 ? 5 : 1); r++) {
                CHECK(bm_gpu_seq_soft_dtw_f32(
                          het, &desc, (__bridge void *)bx, NULL,
                          (__bridge void *)by, NULL, (__bridge void *)bd,
                          (__bridge void *)bdx, (__bridge void *)bdy,
                          NULL) == BM_OK,
                      "het sdtw split=%.2f", splits[si]);
                check_vec_strict((const float *)bd.contents, rd, B, 3e-5, 3e-5,
                                 "het sdtw dist");
                check_vec_strict((const float *)bdx.contents, rx, nx, 5e-5, 5e-5,
                                 "het sdtw dx");
                check_vec_strict((const float *)bdy.contents, ry, ny, 5e-5, 5e-5,
                                 "het sdtw dy");
            }
        }
        free(cd);
        free(cdx);
        free(cdy);
        free(rd);
        free(rx);
        free(ry);
    }

    // 3. CRF & Viterbi hetero (odd T=17, K=33)
    {
        bm_seq_crf_desc desc = {B, 17u, 33u};
        size_t ne = (size_t)B * 17u * 33u, na = 33u * 33u;
        id<MTLBuffer> be = mk_sh(dev, ne * 4u), ba = mk_sh(dev, na * 4u);
        id<MTLBuffer> bp = mk_sh(dev, (size_t)B * 17u * 4u),
                      bsc = mk_sh(dev, B * 4u);
        id<MTLBuffer> blz = mk_sh(dev, B * 4u), bnm = mk_sh(dev, ne * 4u),
                      btm = mk_sh(dev, na * 4u);
        for (size_t i = 0u; i < ne; i++) {
            ((float *)be.contents)[i] = rand_f32(&rng, -2.0f, 2.0f);
        }
        for (size_t i = 0u; i < na; i++) {
            ((float *)ba.contents)[i] = rand_f32(&rng, -1.0f, 1.0f);
        }
        int32_t *cp = (int32_t *)malloc((size_t)B * 17u * 4u);
        float *csc = (float *)malloc(B * 4u), *clz = (float *)malloc(B * 4u),
              *cnm = (float *)malloc(ne * 4u), *ctm = (float *)malloc(na * 4u);
        bm_cpu_seq_viterbi_f32(&desc, (float *)be.contents,
                               (float *)ba.contents, NULL, NULL, NULL, cp, csc,
                               4u);
        bm_cpu_seq_crf_f32(&desc, (float *)be.contents, (float *)ba.contents,
                           NULL, NULL, NULL, clz, cnm, ctm, 4u);
        double *rsc = (double *)malloc(B * sizeof(double)),
               *rlz = (double *)malloc(B * sizeof(double)),
               *rnm = (double *)malloc(ne * sizeof(double)),
               *rtm = (double *)malloc(na * sizeof(double));
        for (uint32_t i = 0u; i < B; i++) {
            rsc[i] = csc[i];
            rlz[i] = clz[i];
        }
        for (size_t i = 0u; i < ne; i++) {
            rnm[i] = cnm[i];
        }
        for (size_t i = 0u; i < na; i++) {
            rtm[i] = ctm[i];
        }
        for (int si = 0; si < 4; si++) {
            bm_gpu_seq_set_split(het, splits[si]);
            CHECK(bm_gpu_seq_viterbi_f32(
                      het, &desc, (__bridge void *)be, (__bridge void *)ba, NULL,
                      NULL, NULL, (__bridge void *)bp, (__bridge void *)bsc,
                      NULL) == BM_OK,
                  "het viterbi split=%.2f", splits[si]);
            CHECK(bm_gpu_seq_crf_f32(
                      het, &desc, (__bridge void *)be, (__bridge void *)ba, NULL,
                      NULL, NULL, (__bridge void *)blz, (__bridge void *)bnm,
                      (__bridge void *)btm, NULL) == BM_OK,
                  "het crf split=%.2f", splits[si]);
            CHECK(memcmp(bp.contents, cp, (size_t)B * 17u * 4u) == 0,
                  "het viterbi path parity");
            check_vec_strict((const float *)bsc.contents, rsc, B, 2e-5, 2e-5,
                             "het viterbi sc");
            check_vec_strict((const float *)blz.contents, rlz, B, 2e-5, 2e-5,
                             "het crf log_z");
            check_vec_strict((const float *)bnm.contents, rnm, ne, 3e-5, 3e-5,
                             "het crf node_marg");
            check_vec_strict((const float *)btm.contents, rtm, na, 4e-5, 4e-5,
                             "het crf trans_marg");
        }
        free(cp);
        free(csc);
        free(clz);
        free(cnm);
        free(ctm);
        free(rsc);
        free(rlz);
        free(rnm);
        free(rtm);
    }

    // 4. CTC Beam Search hetero (odd max_out_len=13, top_k=3)
    {
        bm_seq_ctc_beam_desc desc = {B, 13u, 37u, 0u, 4u, 3u, 13u, 0u, 0u};
        size_t nlog = (size_t)B * 13u * 37u, ntok = (size_t)B * 3u * 13u,
               nbk = (size_t)B * 3u;
        id<MTLBuffer> bl = mk_sh(dev, nlog * 4u), bot = mk_sh(dev, ntok * 4u),
                      bol = mk_sh(dev, nbk * 4u), bos = mk_sh(dev, nbk * 4u);
        for (size_t i = 0u; i < nlog; i++) {
            ((float *)bl.contents)[i] = rand_f32(&rng, -2.5f, 2.5f);
        }
        int32_t *ct = (int32_t *)malloc(ntok * 4u);
        uint32_t *cl = (uint32_t *)malloc(nbk * 4u);
        float *cs = (float *)malloc(nbk * 4u);
        bm_cpu_seq_ctc_beam_search_f32(&desc, (float *)bl.contents, NULL, ct,
                                       cl, cs, 4u);
        for (int si = 0; si < 4; si++) {
            bm_gpu_seq_set_split(het, splits[si]);
            CHECK(bm_gpu_seq_ctc_beam_search_f32(
                      het, &desc, (__bridge void *)bl, NULL,
                      (__bridge void *)bot, (__bridge void *)bol,
                      (__bridge void *)bos, NULL) == BM_OK,
                  "het beam split=%.2f", splits[si]);
            CHECK(memcmp(bot.contents, ct, ntok * 4u) == 0, "het beam tok");
            CHECK(memcmp(bol.contents, cl, nbk * 4u) == 0, "het beam len");
            for (size_t i = 0u; i < nbk; i++) {
                CHECK(fabsf(((float *)bos.contents)[i] - cs[i]) < 1e-4f,
                      "het beam score[%zu]", i);
            }
        }
        free(ct);
        free(cl);
        free(cs);
    }

    bm_gpu_seq_free(het);
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_seq *eng = NULL;
    CHECK(bm_gpu_seq_create((__bridge void *)dev, (__bridge void *)q, BM_SEQ_GPU,
                            &eng, NULL, 0u) == BM_OK,
          "create enc eng");
    uint64_t rng = 0xCA4A0006ull;
    const size_t off = 64u;
    const size_t pad = 64u;

    // Chain ALL 5 composable _encode APIs back-to-back into ONE MTLCommandBuffer
    // with 0xA5 guard canaries placed IMMEDIATELY at off + documented_bytes!
    bm_seq_ctc_desc cd = {3u, 9u, 11u, 3u, 0u, 0u, 1u};
    size_t c_log_b = (size_t)3u * 9u * 11u * 4u, c_loss_b = 3u * 4u,
           c_tgt_b = 9u * 4u;
    id<MTLBuffer> c_log = mk_sh(dev, off + c_log_b + pad);
    id<MTLBuffer> c_tgt = mk_sh(dev, off + c_tgt_b + pad);
    id<MTLBuffer> c_loss = mk_sh(dev, off + c_loss_b + pad);
    id<MTLBuffer> c_dlog = mk_sh(dev, off + c_log_b + pad);
    memset(c_loss.contents, 0xA5, c_loss.length);
    memset(c_dlog.contents, 0xA5, c_dlog.length);
    for (size_t i = 0u; i < 3u * 9u * 11u; i++) {
        ((float *)((uint8_t *)c_log.contents + off))[i] =
            rand_f32(&rng, -2.0f, 2.0f);
    }
    for (size_t i = 0u; i < 9u; i++) {
        ((int32_t *)((uint8_t *)c_tgt.contents + off))[i] = 1 + (int32_t)(i % 5u);
    }

    bm_seq_soft_dtw_desc sd = {3u, 7u, 8u, 5u, 1.0f};
    size_t s_xb = 3u * 7u * 5u * 4u, s_yb = 3u * 8u * 5u * 4u, s_db = 3u * 4u;
    id<MTLBuffer> s_x = mk_sh(dev, off + s_xb + pad);
    id<MTLBuffer> s_y = mk_sh(dev, off + s_yb + pad);
    id<MTLBuffer> s_d = mk_sh(dev, off + s_db + pad);
    id<MTLBuffer> s_dx = mk_sh(dev, off + s_xb + pad);
    id<MTLBuffer> s_dy = mk_sh(dev, off + s_yb + pad);
    memset(s_d.contents, 0xA5, s_d.length);
    memset(s_dx.contents, 0xA5, s_dx.length);
    memset(s_dy.contents, 0xA5, s_dy.length);
    for (size_t i = 0u; i < 3u * 7u * 5u; i++) {
        ((float *)((uint8_t *)s_x.contents + off))[i] =
            rand_f32(&rng, -1.0f, 1.0f);
    }
    for (size_t i = 0u; i < 3u * 8u * 5u; i++) {
        ((float *)((uint8_t *)s_y.contents + off))[i] =
            rand_f32(&rng, -1.0f, 1.0f);
    }

    bm_seq_crf_desc crfd = {3u, 8u, 12u};
    size_t f_eb = 3u * 8u * 12u * 4u, f_ab = 12u * 12u * 4u,
           f_pb = 3u * 8u * 4u, f_sb = 3u * 4u;
    id<MTLBuffer> f_e = mk_sh(dev, off + f_eb + pad);
    id<MTLBuffer> f_a = mk_sh(dev, off + f_ab + pad);
    id<MTLBuffer> f_p = mk_sh(dev, off + f_pb + pad);
    id<MTLBuffer> f_sc = mk_sh(dev, off + f_sb + pad);
    id<MTLBuffer> f_lz = mk_sh(dev, off + f_sb + pad);
    id<MTLBuffer> f_nm = mk_sh(dev, off + f_eb + pad);
    id<MTLBuffer> f_tm = mk_sh(dev, off + f_ab + pad);
    memset(f_p.contents, 0xA5, f_p.length);
    memset(f_sc.contents, 0xA5, f_sc.length);
    memset(f_lz.contents, 0xA5, f_lz.length);
    memset(f_nm.contents, 0xA5, f_nm.length);
    memset(f_tm.contents, 0xA5, f_tm.length);
    for (size_t i = 0u; i < 3u * 8u * 12u; i++) {
        ((float *)((uint8_t *)f_e.contents + off))[i] =
            rand_f32(&rng, -2.0f, 2.0f);
    }
    for (size_t i = 0u; i < 12u * 12u; i++) {
        ((float *)((uint8_t *)f_a.contents + off))[i] =
            rand_f32(&rng, -1.0f, 1.0f);
    }

    bm_seq_ctc_beam_desc bd = {3u, 9u, 11u, 0u, 4u, 2u, 9u, 0u, 0u};
    size_t b_tb = 3u * 2u * 9u * 4u, b_lb = 3u * 2u * 4u;
    id<MTLBuffer> b_tok = mk_sh(dev, off + b_tb + pad);
    id<MTLBuffer> b_len = mk_sh(dev, off + b_lb + pad);
    id<MTLBuffer> b_sc = mk_sh(dev, off + b_lb + pad);
    memset(b_tok.contents, 0xA5, b_tok.length);
    memset(b_len.contents, 0xA5, b_len.length);
    memset(b_sc.contents, 0xA5, b_sc.length);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_seq_ctc_loss_grad_f32_encode(
              eng, (__bridge void *)cb, &cd, (__bridge void *)c_log, off, NULL,
              0u, (__bridge void *)c_tgt, off, NULL, 0u,
              (__bridge void *)c_loss, off, (__bridge void *)c_dlog,
              off) == BM_OK,
          "encode ctc");
    CHECK(bm_gpu_seq_soft_dtw_f32_encode(
              eng, (__bridge void *)cb, &sd, (__bridge void *)s_x, off, NULL,
              0u, (__bridge void *)s_y, off, NULL, 0u, (__bridge void *)s_d,
              off, (__bridge void *)s_dx, off, (__bridge void *)s_dy,
              off) == BM_OK,
          "encode sdtw");
    CHECK(bm_gpu_seq_viterbi_f32_encode(
              eng, (__bridge void *)cb, &crfd, (__bridge void *)f_e, off,
              (__bridge void *)f_a, off, NULL, 0u, NULL, 0u, NULL, 0u,
              (__bridge void *)f_p, off, (__bridge void *)f_sc, off) == BM_OK,
          "encode viterbi");
    CHECK(bm_gpu_seq_crf_f32_encode(
              eng, (__bridge void *)cb, &crfd, (__bridge void *)f_e, off,
              (__bridge void *)f_a, off, NULL, 0u, NULL, 0u, NULL, 0u,
              (__bridge void *)f_lz, off, (__bridge void *)f_nm, off,
              (__bridge void *)f_tm, off) == BM_OK,
          "encode crf");
    CHECK(bm_gpu_seq_ctc_beam_search_f32_encode(
              eng, (__bridge void *)cb, &bd, (__bridge void *)c_log, off, NULL,
              0u, (__bridge void *)b_tok, off, (__bridge void *)b_len, off,
              (__bridge void *)b_sc, off) == BM_OK,
          "encode beam");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chained CB status");

    check_canary((const uint8_t *)c_loss.contents, off, c_loss_b, c_loss.length,
                 "enc ctc loss");
    check_canary((const uint8_t *)c_dlog.contents, off, c_log_b, c_dlog.length,
                 "enc ctc dlog");
    check_canary((const uint8_t *)s_d.contents, off, s_db, s_d.length,
                 "enc sdtw dist");
    check_canary((const uint8_t *)s_dx.contents, off, s_xb, s_dx.length,
                 "enc sdtw dx");
    check_canary((const uint8_t *)s_dy.contents, off, s_yb, s_dy.length,
                 "enc sdtw dy");
    check_canary((const uint8_t *)f_p.contents, off, f_pb, f_p.length,
                 "enc vit path");
    check_canary((const uint8_t *)f_sc.contents, off, f_sb, f_sc.length,
                 "enc vit sc");
    check_canary((const uint8_t *)f_lz.contents, off, f_sb, f_lz.length,
                 "enc crf lz");
    check_canary((const uint8_t *)f_nm.contents, off, f_eb, f_nm.length,
                 "enc crf nm");
    check_canary((const uint8_t *)f_tm.contents, off, f_ab, f_tm.length,
                 "enc crf tm");
    check_canary((const uint8_t *)b_tok.contents, off, b_tb, b_tok.length,
                 "enc beam tok");
    check_canary((const uint8_t *)b_len.contents, off, b_lb, b_len.length,
                 "enc beam len");
    check_canary((const uint8_t *)b_sc.contents, off, b_lb, b_sc.length,
                 "enc beam sc");

    // Verify 4-byte-aligned (non-16B-aligned) offsets + odd V=11 work cleanly
    // across CTC and CTC Beam Search _encode with 0xA5 guard canaries & parity.
    {
        const size_t off4 = 4u;
        id<MTLBuffer> u_log = mk_sh(dev, off4 + c_log_b + pad);
        id<MTLBuffer> u_tgt = mk_sh(dev, off4 + c_tgt_b + pad);
        id<MTLBuffer> u_loss = mk_sh(dev, off4 + c_loss_b + pad);
        id<MTLBuffer> u_dlog = mk_sh(dev, off4 + c_log_b + pad);
        id<MTLBuffer> u_btok = mk_sh(dev, off4 + b_tb + pad);
        id<MTLBuffer> u_blen = mk_sh(dev, off4 + b_lb + pad);
        id<MTLBuffer> u_bsc = mk_sh(dev, off4 + b_lb + pad);
        memset(u_loss.contents, 0xA5, u_loss.length);
        memset(u_dlog.contents, 0xA5, u_dlog.length);
        memset(u_btok.contents, 0xA5, u_btok.length);
        memset(u_blen.contents, 0xA5, u_blen.length);
        memset(u_bsc.contents, 0xA5, u_bsc.length);
        memcpy((uint8_t *)u_log.contents + off4,
               (const uint8_t *)c_log.contents + off, c_log_b);
        memcpy((uint8_t *)u_tgt.contents + off4,
               (const uint8_t *)c_tgt.contents + off, c_tgt_b);

        id<MTLCommandBuffer> cb4 = [q commandBuffer];
        CHECK(bm_gpu_seq_ctc_loss_grad_f32_encode(
                  eng, (__bridge void *)cb4, &cd, (__bridge void *)u_log, off4,
                  NULL, 0u, (__bridge void *)u_tgt, off4, NULL, 0u,
                  (__bridge void *)u_loss, off4, (__bridge void *)u_dlog,
                  off4) == BM_OK,
              "encode ctc off=4 odd V");
        CHECK(bm_gpu_seq_ctc_beam_search_f32_encode(
                  eng, (__bridge void *)cb4, &bd, (__bridge void *)u_log, off4,
                  NULL, 0u, (__bridge void *)u_btok, off4,
                  (__bridge void *)u_blen, off4, (__bridge void *)u_bsc,
                  off4) == BM_OK,
              "encode beam off=4 odd V");
        [cb4 commit];
        [cb4 waitUntilCompleted];
        CHECK(cb4.status == MTLCommandBufferStatusCompleted,
              "off=4 odd V CB status");
        check_canary((const uint8_t *)u_loss.contents, off4, c_loss_b,
                     u_loss.length, "enc4 ctc loss");
        check_canary((const uint8_t *)u_dlog.contents, off4, c_log_b,
                     u_dlog.length, "enc4 ctc dlog");
        check_canary((const uint8_t *)u_btok.contents, off4, b_tb,
                     u_btok.length, "enc4 beam tok");
        check_canary((const uint8_t *)u_blen.contents, off4, b_lb,
                     u_blen.length, "enc4 beam len");
        check_canary((const uint8_t *)u_bsc.contents, off4, b_lb, u_bsc.length,
                     "enc4 beam sc");
        CHECK(memcmp((const uint8_t *)u_loss.contents + off4,
                     (const uint8_t *)c_loss.contents + off, c_loss_b) == 0,
              "enc4 ctc loss exact parity");
        CHECK(memcmp((const uint8_t *)u_dlog.contents + off4,
                     (const uint8_t *)c_dlog.contents + off, c_log_b) == 0,
              "enc4 ctc dlog exact parity");
        CHECK(memcmp((const uint8_t *)u_btok.contents + off4,
                     (const uint8_t *)b_tok.contents + off, b_tb) == 0,
              "enc4 beam tok exact parity");
        CHECK(memcmp((const uint8_t *)u_blen.contents + off4,
                     (const uint8_t *)b_len.contents + off, b_lb) == 0,
              "enc4 beam len exact parity");
        CHECK(memcmp((const uint8_t *)u_bsc.contents + off4,
                     (const uint8_t *)b_sc.contents + off, b_lb) == 0,
              "enc4 beam sc exact parity");
    }

    // Verify unaligned offset rejection (must return BM_ERR_ARG before encoding).
    id<MTLCommandBuffer> cb_err = [q commandBuffer];
    CHECK(bm_gpu_seq_ctc_loss_grad_f32_encode(
              eng, (__bridge void *)cb_err, &cd, (__bridge void *)c_log, 2u,
              NULL, 0u, (__bridge void *)c_tgt, off, NULL, 0u,
              (__bridge void *)c_loss, off, NULL, 0u) == BM_ERR_ARG,
          "unaligned offset rejected");

    bm_gpu_seq_free(eng);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_seq *eng;
    uint32_t tid;
} hw_tsan_arg;

static void *hw_tsan_thread(void *arg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)arg;
    @autoreleasepool {
        uint64_t rng = 0x9975A400ull + a->tid * 131u;
        bm_seq_ctc_desc cd = {8u, 12u, 16u, 4u, 0u, 0u, 1u};
        id<MTLBuffer> cl = mk_sh(a->dev, 8u * 12u * 16u * 4u);
        id<MTLBuffer> ct = mk_sh(a->dev, 8u * 4u * 4u);
        id<MTLBuffer> clo = mk_sh(a->dev, 8u * 4u);
        id<MTLBuffer> cdl = mk_sh(a->dev, 8u * 12u * 16u * 4u);
        for (size_t i = 0u; i < 8u * 12u * 16u; i++) {
            ((float *)cl.contents)[i] = rand_f32(&rng, -2.0f, 2.0f);
        }
        for (size_t i = 0u; i < 32u; i++) {
            ((int32_t *)ct.contents)[i] = 1 + (int32_t)(i % 15u);
        }

        bm_seq_soft_dtw_desc sd = {8u, 12u, 12u, 8u, 1.0f};
        id<MTLBuffer> sx = mk_sh(a->dev, 8u * 12u * 8u * 4u);
        id<MTLBuffer> sy = mk_sh(a->dev, 8u * 12u * 8u * 4u);
        id<MTLBuffer> sdist = mk_sh(a->dev, 8u * 4u);
        id<MTLBuffer> sdx = mk_sh(a->dev, 8u * 12u * 8u * 4u);
        id<MTLBuffer> sdy = mk_sh(a->dev, 8u * 12u * 8u * 4u);
        for (size_t i = 0u; i < 8u * 12u * 8u; i++) {
            ((float *)sx.contents)[i] = rand_f32(&rng, -1.0f, 1.0f);
            ((float *)sy.contents)[i] = rand_f32(&rng, -1.0f, 1.0f);
        }

        bm_seq_crf_desc crfd = {8u, 12u, 16u};
        id<MTLBuffer> ce = mk_sh(a->dev, 8u * 12u * 16u * 4u);
        id<MTLBuffer> ca = mk_sh(a->dev, 16u * 16u * 4u);
        id<MTLBuffer> cp = mk_sh(a->dev, 8u * 12u * 4u);
        id<MTLBuffer> csc = mk_sh(a->dev, 8u * 4u);
        id<MTLBuffer> clz = mk_sh(a->dev, 8u * 4u);
        id<MTLBuffer> cnm = mk_sh(a->dev, 8u * 12u * 16u * 4u);
        id<MTLBuffer> ctm = mk_sh(a->dev, 16u * 16u * 4u);
        for (size_t i = 0u; i < 8u * 12u * 16u; i++) {
            ((float *)ce.contents)[i] = rand_f32(&rng, -2.0f, 2.0f);
        }
        for (size_t i = 0u; i < 256u; i++) {
            ((float *)ca.contents)[i] = rand_f32(&rng, -1.0f, 1.0f);
        }

        bm_seq_ctc_beam_desc bd = {8u, 12u, 16u, 0u, 4u, 2u, 12u, 0u, 0u};
        id<MTLBuffer> bt = mk_sh(a->dev, 8u * 2u * 12u * 4u);
        id<MTLBuffer> bl = mk_sh(a->dev, 8u * 2u * 4u);
        id<MTLBuffer> bs = mk_sh(a->dev, 8u * 2u * 4u);

        for (int it = 0; it < 3; it++) {
            CHECK(bm_gpu_seq_ctc_loss_grad_f32(
                      a->eng, &cd, (__bridge void *)cl, NULL,
                      (__bridge void *)ct, NULL, (__bridge void *)clo,
                      (__bridge void *)cdl, NULL) == BM_OK,
                  "hw tsan ctc");
            CHECK(bm_gpu_seq_soft_dtw_f32(
                      a->eng, &sd, (__bridge void *)sx, NULL,
                      (__bridge void *)sy, NULL, (__bridge void *)sdist,
                      (__bridge void *)sdx, (__bridge void *)sdy,
                      NULL) == BM_OK,
                  "hw tsan sdtw");
            CHECK(bm_gpu_seq_viterbi_f32(
                      a->eng, &crfd, (__bridge void *)ce, (__bridge void *)ca,
                      NULL, NULL, NULL, (__bridge void *)cp,
                      (__bridge void *)csc, NULL) == BM_OK,
                  "hw tsan vit");
            CHECK(bm_gpu_seq_crf_f32(
                      a->eng, &crfd, (__bridge void *)ce, (__bridge void *)ca,
                      NULL, NULL, NULL, (__bridge void *)clz,
                      (__bridge void *)cnm, (__bridge void *)ctm,
                      NULL) == BM_OK,
                  "hw tsan crf");
            CHECK(bm_gpu_seq_ctc_beam_search_f32(
                      a->eng, &bd, (__bridge void *)cl, NULL,
                      (__bridge void *)bt, (__bridge void *)bl,
                      (__bridge void *)bs, NULL) == BM_OK,
                  "hw tsan beam");

            // Also stress shared encode_pool concurrently!
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            CHECK(bm_gpu_seq_ctc_loss_grad_f32_encode(
                      a->eng, (__bridge void *)cb, &cd, (__bridge void *)cl, 0u,
                      NULL, 0u, (__bridge void *)ct, 0u, NULL, 0u,
                      (__bridge void *)clo, 0u, (__bridge void *)cdl,
                      0u) == BM_OK,
                  "hw tsan enc ctc");
            CHECK(bm_gpu_seq_crf_f32_encode(
                      a->eng, (__bridge void *)cb, &crfd, (__bridge void *)ce,
                      0u, (__bridge void *)ca, 0u, NULL, 0u, NULL, 0u, NULL, 0u,
                      (__bridge void *)clz, 0u, (__bridge void *)cnm, 0u,
                      (__bridge void *)ctm, 0u) == BM_OK,
                  "hw tsan enc crf");
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted,
                  "hw tsan enc cb");
        }
    }
    return NULL;
}

// AUTO sends the shapes the CPU engine wins to the CPU. Each case below is a
// measured CPU-winning shape (1.5x to 15x on the CPU engine, because the GPU
// arm spends its launch floor on too few parallel lanes); gpu_ns_out stays 0.0
// exactly when no GPU work ran, and the result has to match the explicit CPU
// engine bit for bit. The last case is the other side of the cut: a large
// batch must still leave the CPU.
static void test_hw_auto_cpu_bands(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_seq *eng_auto = NULL, *eng_cpu = NULL;
    CHECK(bm_gpu_seq_create((__bridge void *)dev, (__bridge void *)q, BM_SEQ_AUTO,
                            &eng_auto, NULL, 0u) == BM_OK,
          "auto create");
    CHECK(bm_gpu_seq_create((__bridge void *)dev, (__bridge void *)q, BM_SEQ_CPU,
                            &eng_cpu, NULL, 0u) == BM_OK,
          "cpu create");
    uint64_t seed = 0x5151c0deull;

    // viterbi B=1 T=512 K=32: 0.085 ms CPU against 0.75 ms GPU.
    {
        const uint32_t B = 1u, T = 512u, K = 32u;
        bm_seq_crf_desc d = {B, T, K};
        id<MTLBuffer> emit = mk_sh(dev, (size_t)B * T * K * 4u);
        id<MTLBuffer> trans = mk_sh(dev, (size_t)K * K * 4u);
        id<MTLBuffer> pa = mk_sh(dev, (size_t)B * T * 4u);
        id<MTLBuffer> sa = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> pc = mk_sh(dev, (size_t)B * T * 4u);
        id<MTLBuffer> sc = mk_sh(dev, (size_t)B * 4u);
        float *e = (float *)emit.contents;
        float *t = (float *)trans.contents;
        for (size_t i = 0u; i < (size_t)B * T * K; i++) {
            e[i] = rand_f32(&seed, 0.0f, 1.0f);
        }
        for (size_t i = 0u; i < (size_t)K * K; i++) {
            t[i] = rand_f32(&seed, -0.5f, 0.5f);
        }
        double gpu_ns = -1.0;
        CHECK(bm_gpu_seq_viterbi_f32(eng_auto, &d, (__bridge void *)emit,
                                    (__bridge void *)trans, NULL, NULL, NULL,
                                    (__bridge void *)pa, (__bridge void *)sa,
                                    &gpu_ns) == BM_OK,
              "auto viterbi run");
        CHECK(gpu_ns == 0.0,
              "auto viterbi B=1 T=512 K=32 used the GPU (%.0f ns); the CPU "
              "engine is 8.8x faster on this shape",
              gpu_ns);
        CHECK(bm_gpu_seq_viterbi_f32(eng_cpu, &d, (__bridge void *)emit,
                                     (__bridge void *)trans, NULL, NULL, NULL,
                                     (__bridge void *)pc, (__bridge void *)sc,
                                     NULL) == BM_OK,
              "cpu viterbi run");
        CHECK(memcmp(pa.contents, pc.contents, (size_t)B * T * 4u) == 0,
              "auto viterbi path differs from the cpu path");
        CHECK(memcmp(sa.contents, sc.contents, (size_t)B * 4u) == 0,
              "auto viterbi score differs from the cpu score");
    }

    // crf B=1 T=512 K=32 with marginals: 0.29 ms CPU against 1.27 ms GPU.
    {
        const uint32_t B = 1u, T = 512u, K = 32u;
        bm_seq_crf_desc d = {B, T, K};
        const size_t ebytes = (size_t)B * T * K * 4u;
        const size_t abytes = (size_t)K * K * 4u;
        id<MTLBuffer> emit = mk_sh(dev, ebytes);
        id<MTLBuffer> trans = mk_sh(dev, abytes);
        id<MTLBuffer> za = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> na = mk_sh(dev, ebytes);
        id<MTLBuffer> ma = mk_sh(dev, abytes);
        id<MTLBuffer> zc = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> nc = mk_sh(dev, ebytes);
        id<MTLBuffer> mc = mk_sh(dev, abytes);
        float *e = (float *)emit.contents;
        float *t = (float *)trans.contents;
        for (size_t i = 0u; i < (size_t)B * T * K; i++) {
            e[i] = rand_f32(&seed, 0.0f, 1.0f);
        }
        for (size_t i = 0u; i < (size_t)K * K; i++) {
            t[i] = rand_f32(&seed, -0.5f, 0.5f);
        }
        double gpu_ns = -1.0;
        CHECK(bm_gpu_seq_crf_f32(eng_auto, &d, (__bridge void *)emit,
                                 (__bridge void *)trans, NULL, NULL, NULL,
                                 (__bridge void *)za, (__bridge void *)na,
                                 (__bridge void *)ma, &gpu_ns) == BM_OK,
              "auto crf run");
        CHECK(gpu_ns == 0.0,
              "auto crf B=1 T=512 K=32 used the GPU (%.0f ns); the CPU engine "
              "is 4.4x faster on this shape",
              gpu_ns);
        CHECK(bm_gpu_seq_crf_f32(eng_cpu, &d, (__bridge void *)emit,
                                 (__bridge void *)trans, NULL, NULL, NULL,
                                 (__bridge void *)zc, (__bridge void *)nc,
                                 (__bridge void *)mc, NULL) == BM_OK,
              "cpu crf run");
        CHECK(memcmp(za.contents, zc.contents, (size_t)B * 4u) == 0,
              "auto crf log_z differs from the cpu log_z");
        CHECK(memcmp(na.contents, nc.contents, ebytes) == 0,
              "auto crf node marginals differ from the cpu marginals");
        CHECK(memcmp(ma.contents, mc.contents, abytes) == 0,
              "auto crf transition marginals differ from the cpu marginals");
    }

    // ctc B=1 T=512 V=32 with the gradient: 0.057 ms CPU against 0.79 ms GPU.
    {
        const uint32_t B = 1u, T = 512u, V = 32u, MT = 8u, ML = 4u;
        bm_seq_ctc_desc d = {B, T, V, MT, 0u, 0u, 1u};
        const size_t lbytes = (size_t)B * T * V * 4u;
        id<MTLBuffer> lg = mk_sh(dev, lbytes);
        id<MTLBuffer> il = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> tg = mk_sh(dev, (size_t)B * MT * 4u);
        id<MTLBuffer> tl = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> loa = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> dga = mk_sh(dev, lbytes);
        id<MTLBuffer> loc = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> dgc = mk_sh(dev, lbytes);
        float *l = (float *)lg.contents;
        for (size_t i = 0u; i < (size_t)B * T * V; i++) {
            l[i] = rand_f32(&seed, 0.0f, 1.0f);
        }
        uint32_t *ilp = (uint32_t *)il.contents;
        uint32_t *tlp = (uint32_t *)tl.contents;
        int32_t *tgp = (int32_t *)tg.contents;
        for (uint32_t b = 0u; b < B; b++) {
            ilp[b] = T;
            tlp[b] = ML;
            for (uint32_t j = 0u; j < MT; j++) {
                tgp[(size_t)b * MT + j] = (int32_t)(1u + (j % (V - 1u)));
            }
        }
        double gpu_ns = -1.0;
        CHECK(bm_gpu_seq_ctc_loss_grad_f32(
                  eng_auto, &d, (__bridge void *)lg, (__bridge void *)il,
                  (__bridge void *)tg, (__bridge void *)tl,
                  (__bridge void *)loa, (__bridge void *)dga, &gpu_ns) == BM_OK,
              "auto ctc run");
        CHECK(gpu_ns == 0.0,
              "auto ctc B=1 T=512 V=32 used the GPU (%.0f ns); the CPU engine "
              "is 13.8x faster on this shape",
              gpu_ns);
        CHECK(bm_gpu_seq_ctc_loss_grad_f32(
                  eng_cpu, &d, (__bridge void *)lg, (__bridge void *)il,
                  (__bridge void *)tg, (__bridge void *)tl,
                  (__bridge void *)loc, (__bridge void *)dgc, NULL) == BM_OK,
              "cpu ctc run");
        CHECK(memcmp(loa.contents, loc.contents, (size_t)B * 4u) == 0,
              "auto ctc loss differs from the cpu loss");
        CHECK(memcmp(dga.contents, dgc.contents, lbytes) == 0,
              "auto ctc gradient differs from the cpu gradient");
    }

    // soft-DTW B=1 256x256 D=8 gamma=1: 0.48 ms CPU against 0.75 ms GPU.
    {
        const uint32_t B = 1u, N = 256u, M = 256u, D = 8u;
        bm_seq_soft_dtw_desc d = {B, N, M, D, 1.0f};
        const size_t xbytes = (size_t)B * N * D * 4u;
        const size_t ybytes = (size_t)B * M * D * 4u;
        id<MTLBuffer> xb = mk_sh(dev, xbytes);
        id<MTLBuffer> yb = mk_sh(dev, ybytes);
        id<MTLBuffer> da = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> dxa = mk_sh(dev, xbytes);
        id<MTLBuffer> dya = mk_sh(dev, ybytes);
        id<MTLBuffer> dc = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> dxc = mk_sh(dev, xbytes);
        id<MTLBuffer> dyc = mk_sh(dev, ybytes);
        float *xp = (float *)xb.contents;
        float *yp = (float *)yb.contents;
        for (size_t i = 0u; i < (size_t)B * N * D; i++) {
            xp[i] = rand_f32(&seed, 0.0f, 1.0f);
        }
        for (size_t i = 0u; i < (size_t)B * M * D; i++) {
            yp[i] = rand_f32(&seed, 0.0f, 1.0f);
        }
        double gpu_ns = -1.0;
        CHECK(bm_gpu_seq_soft_dtw_f32(eng_auto, &d, (__bridge void *)xb, NULL,
                                      (__bridge void *)yb, NULL,
                                      (__bridge void *)da, (__bridge void *)dxa,
                                      (__bridge void *)dya, &gpu_ns) == BM_OK,
              "auto sdtw run");
        CHECK(gpu_ns == 0.0,
              "auto soft-dtw B=1 256x256 D=8 used the GPU (%.0f ns); the CPU "
              "engine is 1.6x faster on this shape",
              gpu_ns);
        CHECK(bm_gpu_seq_soft_dtw_f32(eng_cpu, &d, (__bridge void *)xb, NULL,
                                      (__bridge void *)yb, NULL,
                                      (__bridge void *)dc, (__bridge void *)dxc,
                                      (__bridge void *)dyc, NULL) == BM_OK,
              "cpu sdtw run");
        CHECK(memcmp(da.contents, dc.contents, (size_t)B * 4u) == 0,
              "auto sdtw distance differs from the cpu distance");
        CHECK(memcmp(dxa.contents, dxc.contents, xbytes) == 0,
              "auto sdtw dx differs from the cpu dx");
    }

    // soft-DTW B=64 32x32 D=8: 0.079 ms CPU against 0.16 ms GPU. The CPU band
    // is keyed on element work, not on batch, so a wide batch over small cells
    // stays on the CPU.
    {
        const uint32_t B = 64u, N = 32u, M = 32u, D = 8u;
        bm_seq_soft_dtw_desc d = {B, N, M, D, 1.0f};
        const size_t xbytes = (size_t)B * N * D * 4u;
        const size_t ybytes = (size_t)B * M * D * 4u;
        id<MTLBuffer> xb = mk_sh(dev, xbytes);
        id<MTLBuffer> yb = mk_sh(dev, ybytes);
        id<MTLBuffer> da = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> dxa = mk_sh(dev, xbytes);
        id<MTLBuffer> dya = mk_sh(dev, ybytes);
        id<MTLBuffer> dc = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> dxc = mk_sh(dev, xbytes);
        id<MTLBuffer> dyc = mk_sh(dev, ybytes);
        float *xp = (float *)xb.contents;
        float *yp = (float *)yb.contents;
        for (size_t i = 0u; i < (size_t)B * N * D; i++) {
            xp[i] = rand_f32(&seed, 0.0f, 1.0f);
        }
        for (size_t i = 0u; i < (size_t)B * M * D; i++) {
            yp[i] = rand_f32(&seed, 0.0f, 1.0f);
        }
        double gpu_ns = -1.0;
        CHECK(bm_gpu_seq_soft_dtw_f32(eng_auto, &d, (__bridge void *)xb, NULL,
                                      (__bridge void *)yb, NULL,
                                      (__bridge void *)da, (__bridge void *)dxa,
                                      (__bridge void *)dya, &gpu_ns) == BM_OK,
              "auto sdtw batch run");
        CHECK(gpu_ns == 0.0,
              "auto soft-dtw B=64 32x32 D=8 used the GPU (%.0f ns); the CPU "
              "engine is 2.0x faster on this shape",
              gpu_ns);
        CHECK(bm_gpu_seq_soft_dtw_f32(eng_cpu, &d, (__bridge void *)xb, NULL,
                                      (__bridge void *)yb, NULL,
                                      (__bridge void *)dc, (__bridge void *)dxc,
                                      (__bridge void *)dyc, NULL) == BM_OK,
              "cpu sdtw batch run");
        CHECK(memcmp(da.contents, dc.contents, (size_t)B * 4u) == 0,
              "auto sdtw batch distance differs from the cpu distance");
        CHECK(memcmp(dxa.contents, dxc.contents, xbytes) == 0,
              "auto sdtw batch dx differs from the cpu dx");
        CHECK(memcmp(dya.contents, dyc.contents, ybytes) == 0,
              "auto sdtw batch dy differs from the cpu dy");
    }

    // The other side of the cut: B=256 T=512 K=32 is a GPU/HETERO shape and
    // must not report a pure CPU run.
    {
        const uint32_t B = 256u, T = 512u, K = 32u;
        bm_seq_crf_desc d = {B, T, K};
        id<MTLBuffer> emit = mk_sh(dev, (size_t)B * T * K * 4u);
        id<MTLBuffer> trans = mk_sh(dev, (size_t)K * K * 4u);
        id<MTLBuffer> path = mk_sh(dev, (size_t)B * T * 4u);
        id<MTLBuffer> sc = mk_sh(dev, (size_t)B * 4u);
        float *e = (float *)emit.contents;
        for (size_t i = 0u; i < (size_t)B * T * K; i++) {
            e[i] = rand_f32(&seed, 0.0f, 1.0f);
        }
        double gpu_ns = 0.0;
        CHECK(bm_gpu_seq_viterbi_f32(eng_auto, &d, (__bridge void *)emit,
                                    (__bridge void *)trans, NULL, NULL, NULL,
                                    (__bridge void *)path, (__bridge void *)sc,
                                    &gpu_ns) == BM_OK,
              "auto viterbi large batch run");
        CHECK(gpu_ns > 0.0,
              "auto viterbi B=256 T=512 K=32 stayed on the CPU; the GPU is "
              "3.9x faster on this shape");
    }

    bm_gpu_seq_free(eng_auto);
    bm_gpu_seq_free(eng_cpu);
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const bm_seq_mode modes[2] = {BM_SEQ_GPU, BM_SEQ_HETERO};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_seq *eng = NULL;
        CHECK(bm_gpu_seq_create((__bridge void *)dev, (__bridge void *)q,
                                modes[mi], &eng, NULL, 0u) == BM_OK,
              "tsan create");
        pthread_t th[4];
        hw_tsan_arg args[4];
        for (uint32_t i = 0u; i < 4u; i++) {
            args[i].dev = dev;
            args[i].q = q;
            args[i].eng = eng;
            args[i].tid = i;
            pthread_create(&th[i], NULL, hw_tsan_thread, &args[i]);
        }
        for (uint32_t i = 0u; i < 4u; i++) {
            pthread_join(th[i], NULL);
        }
        bm_gpu_seq_free(eng);
    }
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        test_cpu_validation();
        test_cpu_ctc_exact_and_fd();
        test_cpu_sdtw_exact_and_fd();
        test_cpu_crf_and_viterbi();
        test_cpu_ctc_beam_bruteforce();
        test_cpu_tsan_stress();
        if (g_fail == 0) {
            printf("test_seq cpu: PASS\n");
        }
        return g_fail ? 1 : 0;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "no Metal device available\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) {
            fprintf(stderr, "failed to create Metal command queue\n");
            return 1;
        }
        test_hw_gpu_and_tiers(dev, q);
        test_hw_private_buffer_matrix(dev, q);
        test_hw_auto_cpu_bands(dev, q);
        test_hw_hetero_extreme_splits(dev, q);
        test_hw_single_cb_encode_canaries(dev, q);
        test_hw_tsan_stress(dev, q);
        if (g_fail == 0) {
            printf("test_seq hw: PASS\n");
        }
    }
    return g_fail ? 1 : 0;
}
