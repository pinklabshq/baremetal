// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/ts.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static inline uint64_t sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double u01(uint64_t *st)
{
    return (double)(sm64(st) >> 11) * 0x1.0p-53;
}

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return 1e30;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    if (den == 0.0) return sqrt(num);
    return sqrt(num / den);
}

static double max_abs_f32(const float *a, const float *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return 1e30;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

static inline bm_ts_buf tb(id<MTLBuffer> b, size_t off)
{
    return (bm_ts_buf){(__bridge void *)b, off};
}

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    if (b != nil) memset(b.contents, 0, sz);
    return b;
}

static id<MTLBuffer> mk_priv(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModePrivate];
    CHECK(b != nil);
    return b;
}

// ---------------------------------------------------------------------------
// 1. Parameter Validation, Overlaps & Strict NONFINITE > RANGE Priority
// ---------------------------------------------------------------------------

static void test_validation_and_priority(void)
{
    CHECK(bm_ts_mp_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_ts_pelt_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_ts_ls_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_ts_dmd_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_ts_ets_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_ts_acf_stl_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_ts_set_split(NULL, 0.5f) == BM_ERR_ARG);

    // Strict NONFINITE > RANGE even when integer fields are also out of range
    bm_ts_pelt_params pp = {0u, 0u, BM_TS_PELT_L2, 0u, 0u, NAN, 0.0f, 99u, 1u};
    CHECK(bm_ts_pelt_params_check(&pp) == BM_ERR_NONFINITE);
    pp.penalty = 1.0f;
    pp.var_floor = INFINITY;
    CHECK(bm_ts_pelt_params_check(&pp) == BM_ERR_NONFINITE);
    pp.var_floor = 0.0f;
    CHECK(bm_ts_pelt_params_check(&pp) == BM_ERR_RANGE);

    bm_ts_dmd_params dp = {0u, 0u, 0u, 0u, 0u, BM_TS_DMD_EXACT, 0u, NAN, 0.0f, 0u, 0u};
    CHECK(bm_ts_dmd_params_check(&dp) == BM_ERR_NONFINITE);
    dp.dt = 1.0f; dp.sv_tol = -INFINITY;
    CHECK(bm_ts_dmd_params_check(&dp) == BM_ERR_NONFINITE);
    dp.sv_tol = 0.0f;
    CHECK(bm_ts_dmd_params_check(&dp) == BM_ERR_RANGE);

    bm_ts_ets_params ep = {0u, 0u, 0u, 0u, BM_TS_ETS_ANN, 0u, 0u, 0u, NAN, 0.0f, 0.0f, 1.0f, 0u, 0u};
    CHECK(bm_ts_ets_params_check(&ep) == BM_ERR_NONFINITE);
    ep.alpha = 0.2f; ep.phi = INFINITY;
    CHECK(bm_ts_ets_params_check(&ep) == BM_ERR_NONFINITE);
    ep.phi = 1.0f;
    CHECK(bm_ts_ets_params_check(&ep) == BM_ERR_RANGE);

    // Data-level NONFINITE > RANGE on CPU PELT Poisson, Lomb-Scargle weights, ETS AAdM
    float y_bad[32];
    for (int i = 0; i < 32; i++) y_bad[i] = 2.0f;
    y_bad[0] = -1.0f; // RANGE error
    uint32_t cp[16], ncp[1];
    float cost[1];
    bm_ts_pelt_params pp_ok = {1u, 32u, BM_TS_PELT_POISSON, 2u, 16u, 5.0f, 0.0f, 1u, 0u};
    CHECK(bm_cpu_ts_pelt_f32(y_bad, cp, ncp, cost, &pp_ok, NULL) == BM_ERR_RANGE);
    y_bad[25] = NAN; // NONFINITE after RANGE -> MUST return NONFINITE!
    CHECK(bm_cpu_ts_pelt_f32(y_bad, cp, ncp, cost, &pp_ok, NULL) == BM_ERR_NONFINITE);

    float t_ls[16], v_ls[16], w_ls[16], f_ls[8], p_ls[8];
    for (int i = 0; i < 16; i++) { t_ls[i] = (float)i; v_ls[i] = sinf((float)i); w_ls[i] = 1.0f; }
    for (int i = 0; i < 8; i++) f_ls[i] = 0.5f * (float)(i + 1);
    w_ls[0] = -2.0f;
    bm_ts_ls_params lp_ok = {1u, 16u, 8u, BM_TS_LS_GENERALIZED, BM_TS_LS_ALGO_DIRECT, 0u, 1u, 0u};
    CHECK(bm_cpu_ts_lomb_scargle_f32(t_ls, v_ls, w_ls, f_ls, p_ls, NULL, NULL, NULL, &lp_ok, NULL) == BM_ERR_RANGE);
    v_ls[12] = INFINITY;
    CHECK(bm_cpu_ts_lomb_scargle_f32(t_ls, v_ls, w_ls, f_ls, p_ls, NULL, NULL, NULL, &lp_ok, NULL) == BM_ERR_NONFINITE);

    float y_ets[24], sse_e[1], fc_e[4];
    for (int i = 0; i < 24; i++) y_ets[i] = 10.0f + 0.2f * (float)i;
    y_ets[0] = -1.0f;
    bm_ts_ets_params ep_ok = {1u, 24u, 4u, 4u, BM_TS_ETS_AAdM, 0u, 0u, 0u, 0.3f, 0.1f, 0.1f, 0.95f, 1u, 0u};
    CHECK(bm_cpu_ts_ets_f32(y_ets, NULL, NULL, sse_e, NULL, fc_e, NULL, NULL, NULL, &ep_ok, NULL) == BM_ERR_RANGE);
    y_ets[20] = NAN;
    CHECK(bm_cpu_ts_ets_f32(y_ets, NULL, NULL, sse_e, NULL, fc_e, NULL, NULL, NULL, &ep_ok, NULL) == BM_ERR_NONFINITE);

    // Overlap rejection across CPU ops
    y_ets[0] = 5.0f; y_ets[20] = 12.0f;
    CHECK(bm_cpu_ts_ets_f32(y_ets, NULL, NULL, y_ets, NULL, fc_e, NULL, NULL, NULL, &ep_ok, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_ts_pelt_f32(y_ets, (uint32_t *)y_ets, ncp, cost, &pp_ok, NULL) == BM_ERR_ARG);
}

// ---------------------------------------------------------------------------
// 2. Matrix Profile Exact Pure-Double O(N^2 m) Brute-Force Proofs
// ---------------------------------------------------------------------------

static void brute_mp_ref(const float *a, const float *b, uint32_t na, uint32_t nb,
                         uint32_t m, uint32_t excl, int self_join,
                         float *prof_out, uint32_t *idx_out,
                         float *left_out, float *right_out)
{
    const uint32_t la = na - m + 1u, lb = nb - m + 1u;
    const float *bsrc = self_join ? a : b;
    double *mu_a = (double *)malloc(la * sizeof(double));
    double *sig_a = (double *)malloc(la * sizeof(double));
    uint8_t *fl_a = (uint8_t *)malloc(la);
    double *mu_b = (double *)malloc(lb * sizeof(double));
    double *sig_b = (double *)malloc(lb * sizeof(double));
    uint8_t *fl_b = (uint8_t *)malloc(lb);
    for (uint32_t i = 0u; i < la; i++) {
        double s = 0.0; for (uint32_t k = 0u; k < m; k++) s += (double)a[i + k];
        mu_a[i] = s / (double)m;
        double ss = 0.0; for (uint32_t k = 0u; k < m; k++) { double d = (double)a[i + k] - mu_a[i]; ss += d * d; }
        sig_a[i] = sqrt(ss / (double)m);
        fl_a[i] = (ss <= 0.0 || sig_a[i] <= 1e-7 * fabs(mu_a[i])) ? 1u : 0u;
    }
    for (uint32_t j = 0u; j < lb; j++) {
        double s = 0.0; for (uint32_t k = 0u; k < m; k++) s += (double)bsrc[j + k];
        mu_b[j] = s / (double)m;
        double ss = 0.0; for (uint32_t k = 0u; k < m; k++) { double d = (double)bsrc[j + k] - mu_b[j]; ss += d * d; }
        sig_b[j] = sqrt(ss / (double)m);
        fl_b[j] = (ss <= 0.0 || sig_b[j] <= 1e-7 * fabs(mu_b[j])) ? 1u : 0u;
    }
    const double max_d = 2.0 * sqrt((double)m);
    for (uint32_t i = 0u; i < la; i++) {
        double bd = DBL_MAX, bld = DBL_MAX, brd = DBL_MAX;
        uint32_t bi = UINT32_MAX;
        for (uint32_t j = 0u; j < lb; j++) {
            if (self_join && ((i >= j ? i - j : j - i) <= excl)) continue;
            double d;
            if (fl_a[i] && fl_b[j]) d = 0.0;
            else if (fl_a[i] || fl_b[j]) d = sqrt((double)m);
            else {
                double ss = 0.0;
                for (uint32_t k = 0u; k < m; k++) {
                    double za = ((double)a[i + k] - mu_a[i]) / sig_a[i];
                    double zb = ((double)bsrc[j + k] - mu_b[j]) / sig_b[j];
                    double df = za - zb; ss += df * df;
                }
                d = sqrt(ss);
            }
            if (d < bd) { bd = d; bi = j; }
            if (j < i && d < bld) bld = d;
            if (j > i && d < brd) brd = d;
        }
        prof_out[i] = (float)(bi != UINT32_MAX ? bd : max_d);
        idx_out[i] = bi;
        if (left_out != NULL) left_out[i] = (float)(bld < DBL_MAX ? bld : max_d);
        if (right_out != NULL) right_out[i] = (float)(brd < DBL_MAX ? brd : max_d);
    }
    free(mu_a); free(sig_a); free(fl_a); free(mu_b); free(sig_b); free(fl_b);
}

static void test_cpu_matrix_profile_proofs(void)
{
    uint64_t rng = 0x5169A001ull;
    // 1. Self-join exactness vs pure-double O(N^2 m) brute force + affine motif + discord
    const uint32_t N = 180u, m = 16u, L = N - m + 1u;
    float a[180], b[200];
    for (uint32_t i = 0u; i < N; i++) {
        a[i] = (float)(sin(0.17 * i) + 0.4 * cos(0.41 * i) + 0.15 * (u01(&rng) - 0.5));
    }
    // Inject exact affine-shifted & scaled motif copy at 20 -> 90 and 140 (tie-break test!)
    for (uint32_t k = 0u; k < m; k++) {
        a[90u + k] = 3.5f * a[20u + k] + 125.0f;
        a[140u + k] = 0.25f * a[20u + k] - 40.0f;
    }
    // Inject sharp discord at index 58
    a[64u] += 9.0f;

    float prof[180], left[180], right[180], r_prof[180], r_self[180], r_left[180], r_right[180];
    uint32_t idx[180], r_idx[180];
    bm_ts_mp_params p = {1u, N, 0u, m, 0u, 0u, 0u};
    CHECK(bm_cpu_ts_matrix_profile_f32(a, NULL, prof, idx, left, right, &p, NULL) == BM_OK);
    brute_mp_ref(a, NULL, N, N, m, m / 4u, 1, r_prof, r_idx, r_left, r_right);
    memcpy(r_self, r_prof, L * sizeof(float));

    CHECK(max_abs_f32(prof, r_prof, L) < 1e-4);
    CHECK(rel_l2_f32(prof, r_prof, L) < 1e-5);
    CHECK(max_abs_f32(left, r_left, L) < 1e-4);
    CHECK(max_abs_f32(right, r_right, L) < 1e-4);
    CHECK(memcmp(idx, r_idx, L * sizeof(uint32_t)) == 0);
    // Exact affine motif distance == 0 and deterministic smallest-index tie-break (90 < 140)
    CHECK(prof[20] < 1e-4f && idx[20] == 90u);
    CHECK(prof[90] < 1e-4f && idx[90] == 20u);
    CHECK(prof[140] < 1e-4f && idx[140] == 20u);
    // Discord peak localized around injected spike window [49..64]
    uint32_t argmax_d = 0u;
    for (uint32_t i = 1u; i < L; i++) if (prof[i] > prof[argmax_d]) argmax_d = i;
    CHECK(argmax_d >= 49u && argmax_d <= 64u);

    // 2. Cross-series AB-join exactness
    for (uint32_t i = 0u; i < 200u; i++) {
        b[i] = (float)(cos(0.19 * i) + 0.3 * (u01(&rng) - 0.5));
    }
    for (uint32_t k = 0u; k < m; k++) b[110u + k] = 2.0f * a[35u + k] - 10.0f;
    bm_ts_mp_params pab = {1u, N, 200u, m, 0u, 0u, 0u};
    CHECK(bm_cpu_ts_matrix_profile_f32(a, b, prof, idx, left, right, &pab, NULL) == BM_OK);
    brute_mp_ref(a, b, N, 200u, m, 0u, 0, r_prof, r_idx, r_left, r_right);
    CHECK(max_abs_f32(prof, r_prof, L) < 1e-4);
    CHECK(memcmp(idx, r_idx, L * sizeof(uint32_t)) == 0);
    CHECK(prof[35] < 1e-4f && idx[35] == 110u);

    // 3. Flat / constant series & mixed flat segments (zero NaN!)
    float flat_s[64];
    for (uint32_t i = 0u; i < 64u; i++) flat_s[i] = 7.5f;
    bm_ts_mp_params pf = {1u, 64u, 0u, 8u, 0u, 1u, 0u};
    CHECK(bm_cpu_ts_matrix_profile_f32(flat_s, NULL, prof, idx, NULL, NULL, &pf, NULL) == BM_OK);
    for (uint32_t i = 0u; i < 57u; i++) {
        CHECK(isfinite(prof[i]) && prof[i] == 0.0f);
        CHECK(idx[i] < 57u);
    }

    // 4. Extreme scale invariance (1e-18f and 1e18f)
    float a_lo[180], a_hi[180], p_lo[180], p_hi[180];
    uint32_t i_lo[180], i_hi[180];
    for (uint32_t i = 0u; i < N; i++) { a_lo[i] = a[i] * 1e-18f; a_hi[i] = a[i] * 1e18f; }
    CHECK(bm_cpu_ts_matrix_profile_f32(a_lo, NULL, p_lo, i_lo, NULL, NULL, &p, NULL) == BM_OK);
    CHECK(bm_cpu_ts_matrix_profile_f32(a_hi, NULL, p_hi, i_hi, NULL, NULL, &p, NULL) == BM_OK);
    CHECK(max_abs_f32(p_lo, r_self, L) < 1e-4);
    CHECK(max_abs_f32(p_hi, r_self, L) < 1e-4);
}

// ---------------------------------------------------------------------------
// 3. Exact PELT vs Unpruned O(N^2) Optimal Partitioning Proofs (All 3 Models)
// ---------------------------------------------------------------------------

static void exact_unpruned_op_ref(const float *y, uint32_t n, bm_ts_pelt_cost model,
                                  uint32_t min_seg, double beta, double vfloor,
                                  uint32_t *cp_out, uint32_t *ncp_out,
                                  float *cost_out)
{
    double *p1 = (double *)calloc(n + 1u, sizeof(double));
    double *p2 = (double *)calloc(n + 1u, sizeof(double));
    double *F = (double *)malloc((n + 1u) * sizeof(double));
    uint32_t *prev = (uint32_t *)calloc(n + 1u, sizeof(uint32_t));
    double shift = 0.0;
    if (model != BM_TS_PELT_POISSON) {
        for (uint32_t i = 0u; i < n; i++) shift += (double)y[i];
        shift /= (double)n;
    }
    for (uint32_t i = 0u; i < n; i++) {
        double d = (double)y[i] - shift;
        p1[i + 1u] = p1[i] + d;
        p2[i + 1u] = p2[i] + d * d;
    }
    F[0] = -beta;
    for (uint32_t t = 1u; t < min_seg; t++) F[t] = DBL_MAX;
    for (uint32_t t = min_seg; t <= n; t++) {
        double bv = DBL_MAX; uint32_t bs = 0u;
        for (uint32_t s = 0u; s + min_seg <= t; s++) {
            if (F[s] >= 0.5 * DBL_MAX) continue;
            double s1 = p1[t] - p1[s], s2 = p2[t] - p2[s], dn = (double)(t - s);
            double c;
            if (model == BM_TS_PELT_L2) { c = s2 - (s1 * s1) / dn; if (c < 0.0) c = 0.0; }
            else if (model == BM_TS_PELT_GAUSSIAN) {
                double sse = s2 - (s1 * s1) / dn; if (sse < 0.0) sse = 0.0;
                c = dn * log(sse / dn + vfloor);
            } else {
                c = (s1 <= 0.0) ? 0.0 : (2.0 * s1 * (1.0 - log(s1 / dn)));
            }
            double v = F[s] + c;
            if (v < bv || (v == bv && s < bs)) { bv = v; bs = s; }
        }
        F[t] = bv + beta;
        prev[t] = bs;
    }
    uint32_t tmp[512], cnt = 0u, cur = n;
    while (cur > 0u) {
        uint32_t pr = prev[cur];
        if (pr == 0u) break;
        tmp[cnt++] = pr;
        cur = pr;
    }
    *ncp_out = cnt;
    for (uint32_t i = 0u; i < cnt; i++) cp_out[i] = tmp[cnt - 1u - i];
    *cost_out = (float)F[n];
    free(p1); free(p2); free(F); free(prev);
}

static void test_cpu_pelt_proofs(void)
{
    uint64_t rng = 0x5169B002ull;
    const uint32_t N = 240u;
    float y_l2[240], y_g[240], y_p[240], y_c[240];
    for (uint32_t i = 0u; i < N; i++) {
        double g = (u01(&rng) + u01(&rng) + u01(&rng) - 1.5) * 0.25;
        y_l2[i] = (i < 60u ? 0.0f : (i < 140u ? 4.0f : (i < 200u ? -2.0f : 3.0f))) + (float)g;
        double s = (i < 80u ? 0.1 : (i < 160u ? 3.5 : 0.15));
        y_g[i] = (float)(s * ((u01(&rng) - 0.5) * 2.0));
        double rate = (i < 75u ? 2.0 : (i < 165u ? 18.0 : 3.0));
        y_p[i] = (float)(rate + 0.3 * (u01(&rng) - 0.5));
        y_c[i] = 42.0f;
    }

    const float *ys[3] = {y_l2, y_g, y_p};
    const bm_ts_pelt_cost models[3] = {BM_TS_PELT_L2, BM_TS_PELT_GAUSSIAN, BM_TS_PELT_POISSON};
    const float betas[3] = {15.0f, 18.0f, 25.0f};
    const uint32_t min_segs[2] = {2u, 15u};

    for (int mi = 0; mi < 3; mi++) {
        for (int li = 0; li < 2; li++) {
            uint32_t cp_p[128], cp_r[128], n_p = 0u, n_r = 0u;
            float c_p = 0.0f, c_r = 0.0f;
            memset(cp_p, 0, sizeof cp_p);
            memset(cp_r, 0, sizeof cp_r);
            bm_ts_pelt_params pp = {1u, N, models[mi], min_segs[li], 128u, betas[mi], 1e-6f, 0u, 0u};
            CHECK(bm_cpu_ts_pelt_f32(ys[mi], cp_p, &n_p, &c_p, &pp, NULL) == BM_OK);
            exact_unpruned_op_ref(ys[mi], N, models[mi], min_segs[li], betas[mi], 1e-6,
                                  cp_r, &n_r, &c_r);
            // BIT-IDENTICAL optimal cost and IDENTICAL changepoint indices vs unpruned DP!
            CHECK(n_p == n_r && n_p >= 2u);
            CHECK(memcmp(cp_p, cp_r, (size_t)n_p * sizeof(uint32_t)) == 0);
            CHECK(memcmp(&c_p, &c_r, sizeof(float)) == 0);
        }
        // Constant series -> exact 0 changepoints
        uint32_t cp_c[32], n_c = 99u; float cc = 0.0f;
        bm_ts_pelt_params pc = {1u, N, models[mi], 4u, 32u, 5.0f, 1e-6f, 1u, 0u};
        CHECK(bm_cpu_ts_pelt_f32(y_c, cp_c, &n_c, &cc, &pc, NULL) == BM_OK);
        CHECK(n_c == 0u);
    }
}

// ---------------------------------------------------------------------------
// 4. Lomb-Scargle Pure-Double WLS Identity, Shift/Scale Invariance & FFT Proofs
// ---------------------------------------------------------------------------

static double wls_sinusoid_power_d(const float *t, const float *y, const float *w,
                                   uint32_t n, double omega, int floating_mean)
{
    double W = 0.0, ybar = 0.0;
    for (uint32_t i = 0u; i < n; i++) { double wi = w ? w[i] : 1.0; W += wi; ybar += wi * y[i]; }
    ybar /= W;
    double chi0 = 0.0;
    for (uint32_t i = 0u; i < n; i++) { double wi = w ? w[i] : 1.0; double dy = y[i] - ybar; chi0 += wi * dy * dy; }
    if (!(chi0 > 0.0)) return 0.0;
    int m = floating_mean ? 3 : 2;
    double A[9] = {0}, rhs[3] = {0};
    for (uint32_t i = 0u; i < n; i++) {
        double wi = w ? w[i] : 1.0;
        double ph = omega * (double)t[i];
        double b[3] = {cos(ph), sin(ph), 1.0};
        double yi = floating_mean ? (double)y[i] : ((double)y[i] - ybar);
        for (int r = 0; r < m; r++) {
            rhs[r] += wi * b[r] * yi;
            for (int c = 0; c < m; c++) A[r * m + c] += wi * b[r] * b[c];
        }
    }
    // Solve m x m normal equations via pivoted Gaussian elimination
    double sol[3] = {0};
    for (int k = 0; k < m; k++) {
        int piv = k;
        for (int i = k + 1; i < m; i++) if (fabs(A[i * m + k]) > fabs(A[piv * m + k])) piv = i;
        if (piv != k) {
            for (int j = k; j < m; j++) { double tmp = A[k * m + j]; A[k * m + j] = A[piv * m + j]; A[piv * m + j] = tmp; }
            double tmp = rhs[k]; rhs[k] = rhs[piv]; rhs[piv] = tmp;
        }
        if (fabs(A[k * m + k]) < 1e-14) return 0.0;
        for (int i = k + 1; i < m; i++) {
            double f = A[i * m + k] / A[k * m + k];
            for (int j = k + 1; j < m; j++) A[i * m + j] -= f * A[k * m + j];
            rhs[i] -= f * rhs[k];
        }
    }
    for (int i = m - 1; i >= 0; i--) {
        double s = rhs[i];
        for (int j = i + 1; j < m; j++) s -= A[i * m + j] * sol[j];
        sol[i] = s / A[i * m + i];
    }
    double chi = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double wi = w ? w[i] : 1.0;
        double ph = omega * (double)t[i];
        double yi = floating_mean ? (double)y[i] : ((double)y[i] - ybar);
        double pred = sol[0] * cos(ph) + sol[1] * sin(ph) + (floating_mean ? sol[2] : 0.0);
        double r = yi - pred;
        chi += wi * r * r;
    }
    double p = 1.0 - chi / chi0;
    return p < 0.0 ? 0.0 : (p > 1.0 ? 1.0 : p);
}

static void test_cpu_lomb_scargle_proofs(void)
{
    uint64_t rng = 0x5169C003ull;
    const uint32_t N = 160u, F = 512u;
    float t[160], y[160], w[160], freqs[512];
    // Unevenly sampled timestamps quantized to 1/1024 so t + 2048.0f is IEEE-754 exact.
    // Average spacing ~1.0 -> average Nyquist ~3.14 rad/s; inject super-Nyquist omega = 5.5!
    for (uint32_t i = 0u; i < N; i++) {
        double raw = (double)i + 0.75 * (u01(&rng) - 0.5);
        t[i] = (float)(floor(raw * 1024.0 + 0.5) / 1024.0);
        y[i] = (float)(3.2 + 2.5 * sin(5.5 * t[i] + 0.4) + 0.9 * cos(8.2 * t[i]) + 0.1 * (u01(&rng) - 0.5));
        w[i] = (float)(0.5 + 1.5 * u01(&rng));
    }
    for (uint32_t k = 0u; k < F; k++) freqs[k] = 0.02f * (float)(k + 1u); // 0.02 .. 10.24 (hits 5.50 exact!)

    float p_gen[512], p_std[512], p_fft[512], ref_gen[512], ref_std[512];
    float pf = 0.0f, pp = 0.0f, fap = 1.0f;
    bm_ts_ls_params lp_g = {1u, N, F, BM_TS_LS_GENERALIZED, BM_TS_LS_ALGO_DIRECT, 0u, 0u, 0u};
    bm_ts_ls_params lp_s = {1u, N, F, BM_TS_LS_STANDARD, BM_TS_LS_ALGO_DIRECT, 0u, 0u, 0u};
    bm_ts_ls_params lp_f = {1u, N, F, BM_TS_LS_GENERALIZED, BM_TS_LS_ALGO_FFT, 4u, 0u, 0u};
    CHECK(bm_cpu_ts_lomb_scargle_f32(t, y, w, freqs, p_gen, &pf, &pp, &fap, &lp_g, NULL) == BM_OK);
    CHECK(bm_cpu_ts_lomb_scargle_f32(t, y, w, freqs, p_std, NULL, NULL, NULL, &lp_s, NULL) == BM_OK);
    CHECK(bm_cpu_ts_lomb_scargle_f32(t, y, w, freqs, p_fft, NULL, NULL, NULL, &lp_f, NULL) == BM_OK);

    for (uint32_t k = 0u; k < F; k++) {
        ref_gen[k] = (float)wls_sinusoid_power_d(t, y, w, N, freqs[k], 1);
        ref_std[k] = (float)wls_sinusoid_power_d(t, y, w, N, freqs[k], 0);
    }
    CHECK(rel_l2_f32(p_gen, ref_gen, F) < 1e-6);
    CHECK(rel_l2_f32(p_std, ref_std, F) < 1e-6);
    CHECK(rel_l2_f32(p_fft, ref_gen, F) < 1e-5);
    CHECK(fabsf(pf - 5.5f) <= 0.03f && pp > 0.8f && fap < 1e-6f);

    // Exact shift invariance (t + t0) and affine amplitude invariance (c*y + d)
    float t_sh[160], y_sc[160], p_inv[512];
    for (uint32_t i = 0u; i < N; i++) {
        t_sh[i] = t[i] + 2048.0f;
        y_sc[i] = -6.5f * y[i] + 123.4f;
    }
    CHECK(bm_cpu_ts_lomb_scargle_f32(t_sh, y_sc, w, freqs, p_inv, NULL, NULL, NULL, &lp_g, NULL) == BM_OK);
    CHECK(rel_l2_f32(p_inv, p_gen, F) < 1e-5);
}

// ---------------------------------------------------------------------------
// 5. Exact DMD & Hankel SSA Oscillator Eigenvalue & Multi-Step Forecast Proofs
// ---------------------------------------------------------------------------

static void test_cpu_dmd_proofs(void)
{
    // Exact sum of 3 damped/growing oscillator pairs (6 modes) in D = 12, T = 100, H = 20
    const uint32_t D = 12u, T = 100u, H = 20u, r = 6u;
    const double dt = 0.1;
    const double sig[3] = {-0.15, -0.05, 0.02};
    const double om[3] = {1.2, 2.7, 4.1};
    uint64_t rng = 0x5169D004ull;
    double C_re[12][3], C_im[12][3];
    for (uint32_t d = 0u; d < D; d++) {
        for (int k = 0; k < 3; k++) {
            C_re[d][k] = 2.0 * u01(&rng) - 1.0;
            C_im[d][k] = 2.0 * u01(&rng) - 1.0;
        }
    }
    float Y[12 * 100], true_fc[12 * 20];
    for (uint32_t d = 0u; d < D; d++) {
        for (uint32_t t = 0u; t < T + H; t++) {
            double tt = (double)t * dt;
            double v = 0.0;
            for (int k = 0; k < 3; k++) {
                double e = exp(sig[k] * tt);
                v += e * (C_re[d][k] * cos(om[k] * tt) - C_im[d][k] * sin(om[k] * tt));
            }
            if (t < T) Y[d * T + t] = (float)v;
            else true_fc[d * H + (t - T)] = (float)v;
        }
    }

    float er[6], ei[6], rr[6], ri[6], amp[6], fc[12 * 20], rc[12 * 100];
    bm_ts_dmd_params dp = {1u, D, T, r, H, BM_TS_DMD_EXACT, 0u, (float)dt, 1e-6f, 0u, 0u};
    CHECK(bm_cpu_ts_dmd_f32(Y, er, ei, rr, ri, amp, fc, rc, &dp, NULL) == BM_OK);

    // Every exact eigenvalue exp((sig_k +/- i om_k) * dt) must be recovered to < 1e-5!
    for (int k = 0; k < 3; k++) {
        for (int sg = -1; sg <= 1; sg += 2) {
            double tr = exp(sig[k] * dt) * cos(sg * om[k] * dt);
            double ti = exp(sig[k] * dt) * sin(sg * om[k] * dt);
            double best = 1e30;
            for (uint32_t j = 0u; j < r; j++) {
                double dist = hypot((double)er[j] - tr, (double)ei[j] - ti);
                if (dist < best) best = dist;
            }
            CHECK(best < 1e-5);
        }
    }
    CHECK(rel_l2_f32(fc, true_fc, (size_t)D * H) < 1e-5);
    CHECK(rel_l2_f32(rc, Y, (size_t)D * T) < 1e-5);

    // Hankel SSA on 1D signal (sum of 2 damped sinusoids -> rank 4)
    float y1d[120], fc1d_true[16], fc1d[16], rc1d[120], er4[4], ei4[4];
    for (uint32_t t = 0u; t < 136u; t++) {
        double tt = (double)t * 0.1;
        double v = 1.5 * exp(-0.04 * tt) * cos(1.3 * tt + 0.2) +
                   0.8 * exp(-0.01 * tt) * sin(3.1 * tt - 0.5);
        if (t < 120u) y1d[t] = (float)v;
        else fc1d_true[t - 120u] = (float)v;
    }
    bm_ts_dmd_params dp_ssa = {1u, 1u, 120u, 4u, 16u, BM_TS_DMD_HANKEL_SSA, 16u, 0.1f, 1e-6f, 0u, 0u};
    CHECK(bm_cpu_ts_dmd_f32(y1d, er4, ei4, NULL, NULL, NULL, fc1d, rc1d, &dp_ssa, NULL) == BM_OK);
    CHECK(rel_l2_f32(fc1d, fc1d_true, 16u) < 1e-5);
    CHECK(rel_l2_f32(rc1d, y1d, 120u) < 1e-5);
}

// ---------------------------------------------------------------------------
// 6. State-Space ETS Exact Hyndman Proofs & Forecast Variance Monotonicity
// ---------------------------------------------------------------------------

static void test_cpu_ets_proofs(void)
{
    const uint32_t T = 96u, H = 16u, m = 8u;
    const double seas[8] = {2.0, 1.0, -0.5, -2.5, -1.5, 0.0, 0.5, 1.0};
    float y_add[96], y_true[16], y_mult[96];
    for (uint32_t t = 0u; t < T + H; t++) {
        double base = 20.0 + 0.35 * (double)t;
        double v = base + seas[t % m];
        if (t < T) y_add[t] = (float)v;
        else y_true[t - T] = (float)v;
        if (t < T) y_mult[t] = (float)(base * (1.0 + 0.1 * seas[t % m]));
    }

    // 1. Noiseless linear trend + periodic seasonality -> exact zero-error forecast!
    float sse = 0.0f, aicc = 0.0f, fc[16], var[16], res[96], hp[4];
    bm_ts_ets_params ep_aaa = {1u, T, H, m, BM_TS_ETS_AAA, 0u, 0u, 0u, 0.3f, 0.1f, 0.2f, 1.0f, 1u, 0u};
    CHECK(bm_cpu_ts_ets_f32(y_add, NULL, hp, &sse, &aicc, fc, var, res, NULL, &ep_aaa, NULL) == BM_OK);
    CHECK(sse < 1e-5f);
    CHECK(max_abs_f32(fc, y_true, H) < 1e-4);

    // 2. Pure-double Hyndman recursion parity & variance monotonicity across all 6 models
    uint64_t rng = 0x5169E005ull;
    float yn[96];
    for (uint32_t t = 0u; t < T; t++) yn[t] = y_mult[t] + (float)(0.4 * (u01(&rng) - 0.5));
    const bm_ts_ets_model mods[6] = {
        BM_TS_ETS_ANN, BM_TS_ETS_AAN, BM_TS_ETS_AAdN,
        BM_TS_ETS_AAA, BM_TS_ETS_AAdA, BM_TS_ETS_AAdM
    };
    for (int mi = 0; mi < 6; mi++) {
        uint32_t sm = (mods[mi] >= BM_TS_ETS_AAA) ? m : 1u;
        float init_st[10] = {20.0f, 0.35f, 1.0f, 1.05f, 0.98f, 0.92f, 0.95f, 1.0f, 1.04f, 1.06f};
        if (mods[mi] != BM_TS_ETS_AAdM) {
            for (uint32_t k = 0u; k < m; k++) init_st[2u + k] = (float)seas[k];
        }
        bm_ts_ets_params ep = {1u, T, H, sm, mods[mi], 0u, 0u, 0u, 0.25f, 0.08f, 0.15f, 0.95f, 1u, 0u};
        CHECK(bm_cpu_ts_ets_f32(yn, init_st, hp, &sse, &aicc, fc, var, res, NULL, &ep, NULL) == BM_OK);
        CHECK(isfinite(sse) && sse > 0.0f && isfinite(aicc));
        for (uint32_t h = 0u; h + 1u < H; h++) {
            CHECK(var[h] >= 0.0f && var[h + 1u] >= var[h] - 1e-6f);
        }
        // Independent pure-double Hyndman verification
        double lv = init_st[0], bv = (mods[mi] >= BM_TS_ETS_AAN) ? init_st[1] : 0.0;
        double ph = (mods[mi] == BM_TS_ETS_AAdN || mods[mi] == BM_TS_ETS_AAdA || mods[mi] == BM_TS_ETS_AAdM)
                        ? 0.95 : ((mods[mi] >= BM_TS_ETS_AAN) ? 1.0 : 0.0);
        double sr[8]; for (uint32_t k = 0u; k < sm; k++) sr[k] = init_st[2u + k];
        double ref_sse = 0.0;
        for (uint32_t t = 0u; t < T; t++) {
            double lt = (mods[mi] >= BM_TS_ETS_AAN) ? (lv + ph * bv) : lv;
            double yh = (mods[mi] == BM_TS_ETS_AAdM) ? (lt * sr[t % sm])
                        : ((mods[mi] >= BM_TS_ETS_AAA) ? (lt + sr[t % sm]) : lt);
            double e = (double)yn[t] - yh;
            ref_sse += e * e;
            if (mods[mi] == BM_TS_ETS_AAdM) {
                lv = lt + 0.25 * (e / sr[t % sm]);
                bv = ph * bv + 0.08 * (e / sr[t % sm]);
                sr[t % sm] += 0.15 * (e / lt);
            } else {
                lv = lt + 0.25 * e;
                if (mods[mi] >= BM_TS_ETS_AAN) bv = ph * bv + 0.08 * e;
                if (mods[mi] >= BM_TS_ETS_AAA) sr[t % sm] += 0.15 * e;
            }
        }
        CHECK(fabs((double)sse - ref_sse) / (1.0 + ref_sse) < 1e-6);
    }

    // 3. Grid + Nelder-Mead optimization beats fixed parameters
    float sse_grid = 0.0f, sse_nm = 0.0f;
    bm_ts_ets_params ep_g = {1u, T, H, m, BM_TS_ETS_AAdA, 1u, 64u, 0u, 0.0f, 0.0f, 0.0f, 0.0f, 0u, 0u};
    bm_ts_ets_params ep_nm = {1u, T, H, m, BM_TS_ETS_AAdA, 1u, 64u, 24u, 0.0f, 0.0f, 0.0f, 0.0f, 0u, 0u};
    CHECK(bm_cpu_ts_ets_f32(yn, NULL, hp, &sse_grid, NULL, fc, var, NULL, NULL, &ep_g, NULL) == BM_OK);
    CHECK(bm_cpu_ts_ets_f32(yn, NULL, hp, &sse_nm, NULL, fc, var, NULL, NULL, &ep_nm, NULL) == BM_OK);
    CHECK(sse_nm <= sse_grid + 1e-4f);
}

// ---------------------------------------------------------------------------
// 7. ACF, PACF Yule-Walker / AR(p), CCF Delay & STL Polynomial Proofs
// ---------------------------------------------------------------------------

static void test_cpu_acf_stl_proofs(void)
{
    // 1. ACF + PACF Yule-Walker residual & AR(2) PACF cutoff + CCF lag recovery
    const uint32_t N = 2048u, L = 24u;
    float *ar = (float *)malloc(N * sizeof(float));
    float *ys = (float *)malloc(N * sizeof(float));
    uint64_t rng = 0x5169F006ull;
    ar[0] = 0.0f; ar[1] = 0.0f;
    for (uint32_t i = 2u; i < N; i++) {
        double eps = (u01(&rng) + u01(&rng) + u01(&rng) + u01(&rng) - 2.0);
        ar[i] = (float)(0.7 * ar[i - 1u] - 0.35 * ar[i - 2u] + eps);
    }
    for (uint32_t i = 0u; i < N; i++) {
        ys[i] = (i >= 7u) ? ar[i - 7u] : 0.0f;
    }

    float acf[25], pacf[25], ccf[49];
    bm_ts_acf_stl_params ap = {1u, N, L, 0u, 0u, 0u, 0u, 1u, 2u, 0u, 0u, 0u};
    CHECK(bm_cpu_ts_acf_stl_f32(ar, ys, acf, pacf, ccf, NULL, NULL, NULL, &ap, NULL) == BM_OK);
    CHECK(acf[0] == 1.0f && pacf[0] == 1.0f);
    for (uint32_t k = 1u; k <= L; k++) {
        CHECK(fabsf(acf[k]) <= 1.0f + 1e-6f);
        CHECK(fabsf(pacf[k]) < 1.0f);
    }
    // AR(2) theoretical PACF(2) ~ -0.35 and PACF(k > 2) ~ 0 (within 3.5 / sqrt(N))
    CHECK(fabsf(pacf[2] - (-0.35f)) < 0.08f);
    for (uint32_t k = 3u; k <= L; k++) CHECK(fabsf(pacf[k]) < 0.10f);

    // Exact Toeplitz Yule-Walker proof: solve order-8 Durbin-Levinson on acf[]
    // and check ||R * phi - r||_inf < 1e-5 and phi[8] == pacf[8]
    double phi[9] = {0}, phin[9] = {0}, ve = 1.0;
    for (int k = 1; k <= 8; k++) {
        double num = acf[k];
        for (int j = 1; j < k; j++) num -= phi[j] * acf[k - j];
        double kap = num / ve;
        CHECK(fabs(kap - (double)pacf[k]) < 1e-5);
        for (int j = 1; j < k; j++) phin[j] = phi[j] - kap * phi[k - j];
        phin[k] = kap;
        for (int j = 1; j <= k; j++) phi[j] = phin[j];
        ve *= (1.0 - kap * kap);
    }
    double yw_inf = 0.0;
    for (int i = 1; i <= 8; i++) {
        double lhs = 0.0;
        for (int j = 1; j <= 8; j++) lhs += (double)acf[abs(i - j)] * phi[j];
        double err = fabs(lhs - (double)acf[i]);
        if (err > yw_inf) yw_inf = err;
    }
    CHECK(yw_inf < 1e-5);

    // Exact CCF peak at shift +7 (y[i + 7] == ar[i])
    uint32_t best_c = 0u;
    for (uint32_t idx = 1u; idx <= 2u * L; idx++) {
        if (ccf[idx] > ccf[best_c]) best_c = idx;
    }
    CHECK(best_c == L + 7u && ccf[best_c] > 0.98f);
    free(ar); free(ys);

    // 2. STL exact Y == T + S + R + exact degree-d polynomial reproduction + robust outlier
    const uint32_t NS = 144u, per = 12u;
    float y_poly[144], y_comb[144], t_true[144], s_true[144];
    float tr[144], se[144], re[144];
    for (uint32_t i = 0u; i < NS; i++) {
        double x = (double)i / (double)NS;
        t_true[i] = (float)(2.0 - 3.0 * x + 5.0 * x * x);
        s_true[i] = (float)(1.4 * sin(2.0 * 3.14159265358979323846 * (double)i / (double)per));
        y_poly[i] = t_true[i];
        y_comb[i] = t_true[i] + s_true[i];
    }
    bm_ts_acf_stl_params sp2 = {1u, NS, 8u, 0u, per, 21u, 7u, 2u, 3u, 0u, 1u, 0u};
    CHECK(bm_cpu_ts_acf_stl_f32(y_poly, NULL, NULL, NULL, NULL, tr, se, re, &sp2, NULL) == BM_OK);
    CHECK(max_abs_f32(tr, t_true, NS) < 1e-4);
    CHECK(max_abs_f32(se, re, NS) < 1e-4);
    for (uint32_t i = 0u; i < NS; i++) {
        CHECK(fabsf(y_poly[i] - (tr[i] + se[i] + re[i])) < 1e-6f);
    }

    CHECK(bm_cpu_ts_acf_stl_f32(y_comb, NULL, NULL, NULL, NULL, tr, se, re, &sp2, NULL) == BM_OK);
    CHECK(rel_l2_f32(tr, t_true, NS) < 1e-3);
    CHECK(rel_l2_f32(se, s_true, NS) < 1e-3);
    for (uint32_t i = 0u; i < NS; i++) {
        CHECK(fabsf(y_comb[i] - (tr[i] + se[i] + re[i])) < 1e-6f);
    }

    // Robust STL (outer_iters = 4) resists a 50.0f spike outlier cleanly
    float y_out[144], tr_nr[144], tr_rb[144];
    memcpy(y_out, y_comb, sizeof y_out);
    y_out[72] += 50.0f;
    CHECK(bm_cpu_ts_acf_stl_f32(y_out, NULL, NULL, NULL, NULL, tr_nr, se, re, &sp2, NULL) == BM_OK);
    sp2.outer_iters = 4u;
    CHECK(bm_cpu_ts_acf_stl_f32(y_out, NULL, NULL, NULL, NULL, tr_rb, se, re, &sp2, NULL) == BM_OK);
    CHECK(fabsf(tr_rb[72] - t_true[72]) < 0.2f * fabsf(tr_nr[72] - t_true[72]));
}

// ---------------------------------------------------------------------------
// 8. 4-Thread CPU TSan Stress
// ---------------------------------------------------------------------------

static void *cpu_tsan_worker(void *v)
{
    uint32_t id = *(uint32_t *)v;
    uint64_t rng = 0x75A40001ull + id;
    float x[128], t[128], f[32], p[32], prof[128], tr[128], se[128], re[128];
    uint32_t idx[128], cp[32], ncp[1];
    float cost[1], er[4], ei[4], fc[16], sse[1];
    for (uint32_t i = 0u; i < 128u; i++) {
        t[i] = (float)i + 0.1f * (float)u01(&rng);
        x[i] = 5.0f + sinf(0.2f * (float)i) + 0.1f * (float)u01(&rng);
    }
    for (uint32_t k = 0u; k < 32u; k++) f[k] = 0.05f * (float)(k + 1u);

    bm_ts_mp_params mp = {1u, 128u, 0u, 12u, 0u, 1u, 0u};
    bm_ts_pelt_params pp = {1u, 128u, BM_TS_PELT_L2, 4u, 32u, 4.0f, 0.0f, 1u, 0u};
    bm_ts_ls_params lp = {1u, 128u, 32u, BM_TS_LS_GENERALIZED, BM_TS_LS_ALGO_DIRECT, 0u, 1u, 0u};
    bm_ts_dmd_params dp = {1u, 4u, 32u, 4u, 4u, BM_TS_DMD_EXACT, 0u, 0.1f, 0.0f, 1u, 0u};
    bm_ts_ets_params ep = {1u, 128u, 8u, 8u, BM_TS_ETS_AAdA, 1u, 32u, 0u, 0.0f, 0.0f, 0.0f, 0.0f, 1u, 0u};
    bm_ts_acf_stl_params ap = {1u, 128u, 12u, 0u, 8u, 15u, 5u, 1u, 2u, 1u, 1u, 0u};

    for (int it = 0; it < 3; it++) {
        CHECK(bm_cpu_ts_matrix_profile_f32(x, NULL, prof, idx, NULL, NULL, &mp, NULL) == BM_OK);
        CHECK(bm_cpu_ts_pelt_f32(x, cp, ncp, cost, &pp, NULL) == BM_OK);
        CHECK(bm_cpu_ts_lomb_scargle_f32(t, x, NULL, f, p, NULL, NULL, NULL, &lp, NULL) == BM_OK);
        CHECK(bm_cpu_ts_dmd_f32(x, er, ei, NULL, NULL, NULL, fc, NULL, &dp, NULL) == BM_OK);
        CHECK(bm_cpu_ts_ets_f32(x, NULL, NULL, sse, NULL, fc, NULL, NULL, NULL, &ep, NULL) == BM_OK);
        CHECK(bm_cpu_ts_acf_stl_f32(x, NULL, p, NULL, NULL, tr, se, re, &ap, NULL) == BM_OK);
    }
    return NULL;
}

static void test_cpu_audit_hardening(void)
{
    // 1. Multi-oscillator (3 coupled complex conjugate pairs, rank 6) DMD
    //    exact mode amplitude recovery proving 2x2 real Schur back-substitution!
    const uint32_t D = 6u, T = 80u, H = 8u, r = 6u;
    const double dt = 0.1;
    const double sig[3] = {-0.02, -0.06, -0.11};
    const double om[3] = {0.9, 2.1, 3.4};
    const double true_amp[3] = {5.0, 2.5, 1.0};
    // Strongly non-orthogonal unit complex eigenvectors phi_k in C^6 so the
    // Real Schur matrix T has large off-diagonal coupling across 2x2 blocks.
    double phi_r[3][6] = {
        {1.0, 0.8, 0.4, 0.2, 0.1, 0.0},
        {0.7, 1.0, 0.6, 0.5, 0.2, 0.1},
        {0.5, 0.6, 1.0, 0.7, 0.4, 0.3},
    };
    double phi_i[3][6] = {
        {0.0, 0.5, -0.3, 0.4, -0.2, 0.1},
        {0.4, -0.2, 0.7, -0.3, 0.5, -0.2},
        {-0.3, 0.5, 0.2, -0.6, 0.4, 0.5},
    };
    for (int k = 0; k < 3; k++) {
        double n2 = 0.0;
        for (uint32_t d = 0u; d < D; d++) n2 += phi_r[k][d] * phi_r[k][d] + phi_i[k][d] * phi_i[k][d];
        double inv = 1.0 / sqrt(n2);
        for (uint32_t d = 0u; d < D; d++) { phi_r[k][d] *= inv; phi_i[k][d] *= inv; }
    }
    float Y[6 * 80];
    for (uint32_t d = 0u; d < D; d++) {
        for (uint32_t t = 0u; t < T; t++) {
            double tt = (double)t * dt;
            double v = 0.0;
            for (int k = 0; k < 3; k++) {
                double e = exp(sig[k] * tt);
                double lr = e * cos(om[k] * tt), li = e * sin(om[k] * tt);
                // a_k * lambda_k^t * phi_k + conj = 2 * a_k * Re(lambda_k^t * phi_k)
                v += 2.0 * true_amp[k] * (lr * phi_r[k][d] - li * phi_i[k][d]);
            }
            Y[d * T + t] = (float)v;
        }
    }
    float er[6], ei[6], amp[6], fc[6 * 8];
    bm_ts_dmd_params dp = {1u, D, T, r, H, BM_TS_DMD_EXACT, 0u, (float)dt, 1e-6f, 0u, 0u};
    CHECK(bm_cpu_ts_dmd_f32(Y, er, ei, NULL, NULL, amp, fc, NULL, &dp, NULL) == BM_OK);
    for (int k = 0; k < 3; k++) {
        for (int sg = -1; sg <= 1; sg += 2) {
            double tr = exp(sig[k] * dt) * cos(sg * om[k] * dt);
            double ti = exp(sig[k] * dt) * sin(sg * om[k] * dt);
            double best = 1e30;
            uint32_t bj = 0u;
            for (uint32_t j = 0u; j < r; j++) {
                double dist = hypot((double)er[j] - tr, (double)ei[j] - ti);
                if (dist < best) { best = dist; bj = j; }
            }
            CHECK(best < 1e-5);
            CHECK(fabs((double)amp[bj] - true_amp[k]) / true_amp[k] < 1e-4);
        }
    }

    // 2. SHARED_TIMES + BM_TS_LS_ALGO_AUTO inside [512, 4096) dead-zone window
    //    uses fast NEON shared-times direct path and matches DIRECT to < 1e-6.
    const uint32_t B = 8u, N = 512u, F = 1024u;
    float *t_s = (float *)malloc((size_t)N * sizeof(float));
    float *v_s = (float *)malloc((size_t)B * N * sizeof(float));
    float *f_s = (float *)malloc((size_t)F * sizeof(float));
    float *p_auto = (float *)malloc((size_t)B * F * sizeof(float));
    float *p_dir = (float *)malloc((size_t)B * F * sizeof(float));
    uint64_t rng = 0x5169A0D1ull;
    for (uint32_t i = 0u; i < N; i++) t_s[i] = (float)((double)i * 0.25 + 0.08 * (u01(&rng) - 0.5));
    for (uint32_t k = 0u; k < F; k++) f_s[k] = 0.02f * (float)(k + 1u);
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t i = 0u; i < N; i++) {
            v_s[(size_t)b * N + i] = (float)(1.5 * sin((1.2 + 0.3 * b) * t_s[i]) + 0.2 * (u01(&rng) - 0.5));
        }
    }
    bm_ts_ls_params lp_a = {B, N, F, BM_TS_LS_GENERALIZED, BM_TS_LS_ALGO_AUTO, 4u, 0u, BM_TS_LS_FLAG_SHARED_TIMES};
    bm_ts_ls_params lp_d = lp_a; lp_d.algo = BM_TS_LS_ALGO_DIRECT;
    CHECK(bm_cpu_ts_lomb_scargle_f32(t_s, v_s, NULL, f_s, p_auto, NULL, NULL, NULL, &lp_a, NULL) == BM_OK);
    CHECK(bm_cpu_ts_lomb_scargle_f32(t_s, v_s, NULL, f_s, p_dir, NULL, NULL, NULL, &lp_d, NULL) == BM_OK);
    CHECK(rel_l2_f32(p_auto, p_dir, (size_t)B * F) < 1e-6);
    free(t_s); free(v_s); free(f_s); free(p_auto); free(p_dir);
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    uint32_t ids[4] = {0u, 1u, 2u, 3u};
    for (int i = 0; i < 4; i++) CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &ids[i]) == 0);
    for (int i = 0; i < 4; i++) CHECK(pthread_join(th[i], NULL) == 0);
}

// ---------------------------------------------------------------------------
// Hardware Suite (test_ts hw): GPU / HETERO / AUTO / Private / Canaries / TSan
// ---------------------------------------------------------------------------

static void copy_to_priv(id<MTLCommandQueue> q, id<MTLBuffer> src,
                         id<MTLBuffer> dst, size_t bytes)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:0u toBuffer:dst destinationOffset:0u size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);
}

static void test_hw_all_modes_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ts *ctxs[4] = {NULL, NULL, NULL, NULL};
    const bm_ts_mode modes[4] = {BM_TS_CPU, BM_TS_GPU, BM_TS_HETERO, BM_TS_AUTO};
    for (int m = 0; m < 4; m++) {
        char msg[4096] = "";
        bm_status st = bm_gpu_ts_create((__bridge void *)dev, (__bridge void *)q,
                                        modes[m], &ctxs[m], msg, sizeof msg);
        if (st != BM_OK) {
            fprintf(stderr, "create mode %d failed:\n%s\n", m, msg);
            return;
        }
        CHECK(st == BM_OK && ctxs[m] != NULL);
    }
    CHECK(bm_gpu_ts_set_split(ctxs[2], 0.50f) == BM_OK);
    CHECK(bm_gpu_ts_set_split(ctxs[2], NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_ts_set_split(ctxs[2], 1.0f) == BM_ERR_RANGE);
    CHECK(bm_gpu_ts_set_split(ctxs[2], -0.1f) == BM_ERR_RANGE);

    uint64_t rng = 0x47169001ull;
    bm_ts_buf nil_b = {NULL, 0u};

    // 1. Matrix Profile (batched B=64 self-join + left/right + AB-join)
    {
        const uint32_t B = 64u, N = 160u, W = 16u, L = N - W + 1u;
        id<MTLBuffer> a_b = mk_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> b_b = mk_sh(dev, (size_t)B * N * 4u);
        float *ap = (float *)a_b.contents, *bp = (float *)b_b.contents;
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t i = 0u; i < N; i++) {
                ap[b * N + i] = (float)(sin(0.15 * i + b) + 0.3 * (u01(&rng) - 0.5));
                bp[b * N + i] = (float)(cos(0.19 * i + b) + 0.3 * (u01(&rng) - 0.5));
            }
            for (uint32_t k = 0u; k < W; k++) {
                ap[b * N + 90u + k] = 2.5f * ap[b * N + 15u + k] + 10.0f;
            }
        }
        bm_ts_mp_params mp = {B, N, 0u, W, 0u, 0u, 0u};
        float *ref_p = (float *)malloc((size_t)B * L * 4u);
        float *ref_l = (float *)malloc((size_t)B * L * 4u);
        float *ref_r = (float *)malloc((size_t)B * L * 4u);
        uint32_t *ref_i = (uint32_t *)malloc((size_t)B * L * 4u);
        CHECK(bm_cpu_ts_matrix_profile_f32(ap, NULL, ref_p, ref_i, ref_l, ref_r, &mp, NULL) == BM_OK);

        id<MTLBuffer> po = mk_sh(dev, (size_t)B * L * 4u);
        id<MTLBuffer> io = mk_sh(dev, (size_t)B * L * 4u);
        id<MTLBuffer> lo = mk_sh(dev, (size_t)B * L * 4u);
        id<MTLBuffer> ro = mk_sh(dev, (size_t)B * L * 4u);
        for (int m = 0; m < 4; m++) {
            bm_ts_info info;
            CHECK(bm_gpu_ts_matrix_profile_f32(ctxs[m], tb(a_b, 0), nil_b,
                                               tb(po, 0), tb(io, 0), tb(lo, 0),
                                               tb(ro, 0), &mp, &info) == BM_OK);
            CHECK(max_abs_f32((const float *)po.contents, ref_p, (size_t)B * L) < 1e-4);
            CHECK(max_abs_f32((const float *)lo.contents, ref_l, (size_t)B * L) < 1e-4);
            CHECK(max_abs_f32((const float *)ro.contents, ref_r, (size_t)B * L) < 1e-4);
            const uint32_t *gi = (const uint32_t *)io.contents;
            const float *gp = (const float *)po.contents;
            uint32_t near_ties = 0u;
            for (uint32_t b = 0u; b < B; b++) {
                // Planted affine motif pair (15 <-> 90) must match exactly
                CHECK(gi[(size_t)b * L + 15u] == 90u);
                CHECK(gi[(size_t)b * L + 90u] == 15u);
                CHECK(gp[(size_t)b * L + 15u] < 1e-4f);
                CHECK(gp[(size_t)b * L + 90u] < 1e-4f);
                for (uint32_t i = 0u; i < L; i++) {
                    size_t idx = (size_t)b * L + i;
                    if (gi[idx] != ref_i[idx]) {
                        // Near-tie between affine-duplicated or periodic subsequences
                        CHECK(gi[idx] < L);
                        uint32_t gap = gi[idx] > i ? (gi[idx] - i) : (i - gi[idx]);
                        CHECK(gap > W / 4u);
                        CHECK(fabsf(gp[idx] - ref_p[idx]) < 5e-5f);
                        near_ties++;
                    }
                }
            }
            CHECK(near_ties < ((size_t)B * L) / 100u);
        }
        // Exact deterministic smallest-index tie-breaking on GPU (3 identical copies)
        {
            const uint32_t NT = 96u, WT = 8u, LT = NT - WT + 1u;
            id<MTLBuffer> tb_a = mk_sh(dev, (size_t)NT * 4u);
            id<MTLBuffer> tb_p = mk_sh(dev, (size_t)LT * 4u);
            id<MTLBuffer> tb_i = mk_sh(dev, (size_t)LT * 4u);
            float *ta = (float *)tb_a.contents;
            for (uint32_t i = 0u; i < NT; i++) ta[i] = (float)(sin(0.23 * i) + 0.4 * cos(0.71 * i));
            for (uint32_t k = 0u; k < WT; k++) {
                ta[30u + k] = ta[5u + k];
                ta[60u + k] = ta[5u + k];
            }
            bm_ts_mp_params mpt = {1u, NT, 0u, WT, 0u, 0u, 0u};
            CHECK(bm_gpu_ts_matrix_profile_f32(ctxs[1], tb(tb_a, 0), nil_b,
                                               tb(tb_p, 0), tb(tb_i, 0),
                                               nil_b, nil_b, &mpt, NULL) == BM_OK);
            const uint32_t *ti = (const uint32_t *)tb_i.contents;
            const float *tp = (const float *)tb_p.contents;
            CHECK(ti[5u] == 30u && tp[5u] == 0.0f);
            CHECK(ti[30u] == 5u && tp[30u] == 0.0f);
            CHECK(ti[60u] == 5u && tp[60u] == 0.0f);
        }
        // AB-join GPU parity
        bm_ts_mp_params pab = {8u, N, N, W, 0u, 0u, 0u};
        CHECK(bm_cpu_ts_matrix_profile_f32(ap, bp, ref_p, ref_i, NULL, NULL, &pab, NULL) == BM_OK);
        CHECK(bm_gpu_ts_matrix_profile_f32(ctxs[1], tb(a_b, 0), tb(b_b, 0),
                                           tb(po, 0), tb(io, 0), nil_b, nil_b,
                                           &pab, NULL) == BM_OK);
        CHECK(max_abs_f32((const float *)po.contents, ref_p, (size_t)8u * L) < 1e-4);
        CHECK(memcmp(io.contents, ref_i, (size_t)8u * L * 4u) == 0);
        free(ref_p); free(ref_l); free(ref_r); free(ref_i);
    }

    // 2. Exact PELT (all 3 models: bit-identical changepoint indices CPU == GPU == HETERO == AUTO!)
    {
        const uint32_t B = 64u, N = 200u, MC = 32u;
        const bm_ts_pelt_cost cmods[3] = {BM_TS_PELT_L2, BM_TS_PELT_GAUSSIAN, BM_TS_PELT_POISSON};
        const float pens[3] = {15.0f, 18.0f, 20.0f};
        id<MTLBuffer> y_b = mk_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> cp_b = mk_sh(dev, (size_t)B * MC * 4u);
        id<MTLBuffer> nc_b = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> co_b = mk_sh(dev, (size_t)B * 4u);
        uint32_t *rcp = (uint32_t *)malloc((size_t)B * MC * 4u);
        uint32_t *rnc = (uint32_t *)malloc((size_t)B * 4u);
        float *rco = (float *)malloc((size_t)B * 4u);
        for (int ci = 0; ci < 3; ci++) {
            float *yp = (float *)y_b.contents;
            for (uint32_t b = 0u; b < B; b++) {
                uint32_t c1 = 55u + (b % 20u), c2 = 125u + (b % 25u);
                for (uint32_t i = 0u; i < N; i++) {
                    double n0 = (u01(&rng) - 0.5) * 0.2;
                    if (ci == 0) yp[b * N + i] = (i < c1 ? 1.0f : (i < c2 ? 5.0f : -1.0f)) + (float)n0;
                    else if (ci == 1) {
                        double sd = (i < c1 ? 0.1 : (i < c2 ? 3.5 : 0.15));
                        yp[b * N + i] = (float)(sd * (2.0 * u01(&rng) - 1.0));
                    } else {
                        double rt = (i < c1 ? 2.0 : (i < c2 ? 16.0 : 3.0));
                        yp[b * N + i] = (float)(rt + 0.2 * (u01(&rng) - 0.5));
                    }
                }
            }
            bm_ts_pelt_params pp = {B, N, cmods[ci], 8u, MC, pens[ci], 1e-6f, 0u, 0u};
            CHECK(bm_cpu_ts_pelt_f32(yp, rcp, rnc, rco, &pp, NULL) == BM_OK);
            for (int m = 0; m < 4; m++) {
                CHECK(bm_gpu_ts_pelt_f32(ctxs[m], tb(y_b, 0), tb(cp_b, 0),
                                         tb(nc_b, 0), tb(co_b, 0), &pp, NULL) == BM_OK);
                CHECK(memcmp(nc_b.contents, rnc, (size_t)B * 4u) == 0);
                CHECK(memcmp(cp_b.contents, rcp, (size_t)B * MC * 4u) == 0);
                CHECK(rel_l2_f32((const float *)co_b.contents, rco, B) < 1e-5);
            }
        }
        free(rcp); free(rnc); free(rco);
    }

    // 2b. PELT AUTO routing. The GPU arm is dense B*N^2 and the CPU arm is pruned B*N, so AUTO keeps the
    // CPU only where one threadgroup per series leaves the device idle - a small batch with long series -
    // and every other row keeps the route the previous cut gave it. Each row asserts the route through
    // gpu_ns/gpu_items (no command buffer on the CPU arm) and the bytes against the engine that route names.
    {
        const uint32_t rows_b[6] = {16u, 24u, 32u, 256u, 2000u, 16u};
        const uint32_t rows_n[6] = {4096u, 3072u, 4096u, 1024u, 32u, 4096u};
        const float rows_pen[6] = {8.0f, 8.0f, 8.0f, 10000.0f, 8.0f, 1.0e5f};
        const int rows_gpu[6] = {0, 0, 1, 1, 0, 1};
        uint64_t pelt_rng = 0x5169E005ull;
        for (int r = 0; r < 6; r++) {
            const uint32_t B = rows_b[r], N = rows_n[r], MC = 64u;
            const int want_gpu = rows_gpu[r];
            id<MTLBuffer> y_b = mk_sh(dev, (size_t)B * N * 4u);
            id<MTLBuffer> cp_a = mk_sh(dev, (size_t)B * MC * 4u);
            id<MTLBuffer> cp_r = mk_sh(dev, (size_t)B * MC * 4u);
            id<MTLBuffer> nc_a = mk_sh(dev, (size_t)B * 4u);
            id<MTLBuffer> nc_r = mk_sh(dev, (size_t)B * 4u);
            id<MTLBuffer> co_a = mk_sh(dev, (size_t)B * 4u);
            id<MTLBuffer> co_r = mk_sh(dev, (size_t)B * 4u);
            float *yp = (float *)y_b.contents;
            for (uint32_t b = 0u; b < B; b++) {
                uint32_t c1 = N / 4u + (b % 7u), c2 = N / 2u + (b % 11u);
                for (uint32_t i = 0u; i < N; i++) {
                    float lvl = (i < c1) ? 1.0f : ((i < c2) ? 5.0f : -1.0f);
                    yp[(size_t)b * N + i] = lvl + (float)((u01(&pelt_rng) - 0.5) * 0.2);
                }
            }
            bm_ts_pelt_params pp = {B, N, BM_TS_PELT_L2, 1u, MC, rows_pen[r], 1e-6f, 0u, 0u};
            bm_ts_info ia, ir;
            memset(&ia, 0, sizeof ia);
            memset(&ir, 0, sizeof ir);
            CHECK(bm_gpu_ts_pelt_f32(ctxs[3], tb(y_b, 0), tb(cp_a, 0), tb(nc_a, 0),
                                     tb(co_a, 0), &pp, &ia) == BM_OK);
            if (want_gpu) {
                CHECK(ia.gpu_ns > 0.0 && ia.gpu_items == B);
                CHECK(bm_gpu_ts_pelt_f32(ctxs[1], tb(y_b, 0), tb(cp_r, 0), tb(nc_r, 0),
                                         tb(co_r, 0), &pp, &ir) == BM_OK);
            } else {
                CHECK(ia.gpu_ns == 0.0);
                CHECK(ia.gpu_items == 0u && ia.cpu_items == B);
                CHECK(bm_gpu_ts_pelt_f32(ctxs[0], tb(y_b, 0), tb(cp_r, 0), tb(nc_r, 0),
                                         tb(co_r, 0), &pp, &ir) == BM_OK);
            }
            CHECK(memcmp(nc_a.contents, nc_r.contents, (size_t)B * 4u) == 0);
            CHECK(memcmp(cp_a.contents, cp_r.contents, (size_t)B * MC * 4u) == 0);
        }
    }

    // 3. Lomb-Scargle (Direct & FFT, generalized & standard, peak & Baluev FAP)
    {
        const uint32_t B = 64u, N = 128u, F = 192u;
        id<MTLBuffer> t_b = mk_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> v_b = mk_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> w_b = mk_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> f_b = mk_sh(dev, (size_t)F * 4u);
        id<MTLBuffer> p_b = mk_sh(dev, (size_t)B * F * 4u);
        id<MTLBuffer> pf_b = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> pp_b = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> fp_b = mk_sh(dev, (size_t)B * 4u);
        float *tp = (float *)t_b.contents, *vp = (float *)v_b.contents;
        float *wp = (float *)w_b.contents, *fp = (float *)f_b.contents;
        for (uint32_t k = 0u; k < F; k++) fp[k] = 0.05f + 0.04f * (float)k;
        for (uint32_t b = 0u; b < B; b++) {
            double om = 1.5 + 0.06 * (double)b;
            for (uint32_t i = 0u; i < N; i++) {
                tp[b * N + i] = (float)((double)i + 0.5 * (u01(&rng) - 0.5));
                vp[b * N + i] = (float)(2.0 + 1.8 * sin(om * tp[b * N + i]) + 0.2 * (u01(&rng) - 0.5));
                wp[b * N + i] = (float)(0.5 + u01(&rng));
            }
        }
        float *ref_p = (float *)malloc((size_t)B * F * 4u);
        float *ref_pf = (float *)malloc((size_t)B * 4u);
        float *ref_pp = (float *)malloc((size_t)B * 4u);
        float *ref_fp = (float *)malloc((size_t)B * 4u);
        bm_ts_ls_params lp = {B, N, F, BM_TS_LS_GENERALIZED, BM_TS_LS_ALGO_DIRECT, 0u, 0u, 0u};
        CHECK(bm_cpu_ts_lomb_scargle_f32(tp, vp, wp, fp, ref_p, ref_pf, ref_pp, ref_fp, &lp, NULL) == BM_OK);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_ts_lomb_scargle_f32(ctxs[m], tb(t_b, 0), tb(v_b, 0),
                                             tb(w_b, 0), tb(f_b, 0), tb(p_b, 0),
                                             tb(pf_b, 0), tb(pp_b, 0), tb(fp_b, 0),
                                             &lp, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)p_b.contents, ref_p, (size_t)B * F) < 1e-5);
            CHECK(max_abs_f32((const float *)pf_b.contents, ref_pf, B) < 1e-4);
            CHECK(max_abs_f32((const float *)pp_b.contents, ref_pp, B) < 1e-4);
            CHECK(max_abs_f32((const float *)fp_b.contents, ref_fp, B) < 1e-4);
        }
        // GPU Press-Rybicki FFT path
        bm_ts_ls_params lpf = lp; lpf.algo = BM_TS_LS_ALGO_FFT; lpf.oversample = 4u;
        CHECK(bm_gpu_ts_lomb_scargle_f32(ctxs[1], tb(t_b, 0), tb(v_b, 0),
                                         tb(w_b, 0), tb(f_b, 0), tb(p_b, 0),
                                         nil_b, nil_b, nil_b, &lpf, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)p_b.contents, ref_p, (size_t)B * F) < 5e-5);
        free(ref_p); free(ref_pf); free(ref_pp); free(ref_fp);
    }

    // 4. Exact DMD (1T == 10T == GPU == HETERO == AUTO)
    {
        const uint32_t B = 64u, D = 16u, T = 64u, r = 4u, H = 12u;
        id<MTLBuffer> y_b = mk_sh(dev, (size_t)B * D * T * 4u);
        id<MTLBuffer> er_b = mk_sh(dev, (size_t)B * r * 4u);
        id<MTLBuffer> ei_b = mk_sh(dev, (size_t)B * r * 4u);
        id<MTLBuffer> rr_b = mk_sh(dev, (size_t)B * r * 4u);
        id<MTLBuffer> ri_b = mk_sh(dev, (size_t)B * r * 4u);
        id<MTLBuffer> am_b = mk_sh(dev, (size_t)B * r * 4u);
        id<MTLBuffer> fc_b = mk_sh(dev, (size_t)B * D * H * 4u);
        float *yp = (float *)y_b.contents;
        for (uint32_t b = 0u; b < B; b++) {
            double om1 = 0.8 + 0.03 * b, om2 = 2.1 + 0.02 * b;
            for (uint32_t d = 0u; d < D; d++) {
                double c1 = 2.0 * u01(&rng) - 1.0, c2 = 2.0 * u01(&rng) - 1.0;
                double s1 = 2.0 * u01(&rng) - 1.0, s2 = 2.0 * u01(&rng) - 1.0;
                for (uint32_t t = 0u; t < T; t++) {
                    double tt = 0.1 * t;
                    yp[(b * D + d) * T + t] = (float)(
                        exp(-0.08 * tt) * (c1 * cos(om1 * tt) + s1 * sin(om1 * tt)) +
                        exp(-0.03 * tt) * (c2 * cos(om2 * tt) + s2 * sin(om2 * tt)));
                }
            }
        }
        float *ref_er = (float *)malloc((size_t)B * r * 4u);
        float *ref_ei = (float *)malloc((size_t)B * r * 4u);
        float *ref_fc = (float *)malloc((size_t)B * D * H * 4u);
        bm_ts_dmd_params dp = {B, D, T, r, H, BM_TS_DMD_EXACT, 0u, 0.1f, 1e-6f, 0u, 0u};
        CHECK(bm_cpu_ts_dmd_f32(yp, ref_er, ref_ei, NULL, NULL, NULL, ref_fc, NULL, &dp, NULL) == BM_OK);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_ts_dmd_f32(ctxs[m], tb(y_b, 0), tb(er_b, 0), tb(ei_b, 0),
                                    tb(rr_b, 0), tb(ri_b, 0), tb(am_b, 0),
                                    tb(fc_b, 0), nil_b, &dp, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)er_b.contents, ref_er, (size_t)B * r) < 1e-4);
            CHECK(rel_l2_f32((const float *)ei_b.contents, ref_ei, (size_t)B * r) < 1e-4);
            CHECK(rel_l2_f32((const float *)fc_b.contents, ref_fc, (size_t)B * D * H) < 1e-4);
        }
        free(ref_er); free(ref_ei); free(ref_fc);
    }

    // 5. Batched State-Space ETS (fixed + grid+NM, AAdA & AAdM)
    {
        const uint32_t B = 64u, T = 96u, H = 12u, M = 8u;
        id<MTLBuffer> y_b = mk_sh(dev, (size_t)B * T * 4u);
        id<MTLBuffer> hp_b = mk_sh(dev, (size_t)B * 16u);
        id<MTLBuffer> ss_b = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> ai_b = mk_sh(dev, (size_t)B * 4u);
        id<MTLBuffer> fc_b = mk_sh(dev, (size_t)B * H * 4u);
        id<MTLBuffer> va_b = mk_sh(dev, (size_t)B * H * 4u);
        float *yp = (float *)y_b.contents;
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t t = 0u; t < T; t++) {
                yp[b * T + t] = (float)(20.0 + 0.2 * t + 2.0 * sin(2.0 * 3.14159265 * t / M + b) +
                                        0.3 * (u01(&rng) - 0.5));
            }
        }
        float *ref_ss = (float *)malloc((size_t)B * 4u);
        float *ref_fc = (float *)malloc((size_t)B * H * 4u);
        float *ref_va = (float *)malloc((size_t)B * H * 4u);
        bm_ts_ets_params ep = {B, T, H, M, BM_TS_ETS_AAdA, 1u, 64u, 8u, 0.0f, 0.0f, 0.0f, 0.0f, 0u, 0u};
        CHECK(bm_cpu_ts_ets_f32(yp, NULL, NULL, ref_ss, NULL, ref_fc, ref_va, NULL, NULL, &ep, NULL) == BM_OK);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_ts_ets_f32(ctxs[m], tb(y_b, 0), nil_b, tb(hp_b, 0),
                                    tb(ss_b, 0), tb(ai_b, 0), tb(fc_b, 0),
                                    tb(va_b, 0), nil_b, nil_b, &ep, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)ss_b.contents, ref_ss, B) < 1e-4);
            CHECK(rel_l2_f32((const float *)fc_b.contents, ref_fc, (size_t)B * H) < 5e-4);
            CHECK(rel_l2_f32((const float *)va_b.contents, ref_va, (size_t)B * H) < 5e-4);
        }
        free(ref_ss); free(ref_fc); free(ref_va);
    }

    // 6. Batched ACF + PACF + CCF + Robust STL
    {
        const uint32_t B = 64u, N = 128u, L = 16u;
        id<MTLBuffer> x_b = mk_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> y_b = mk_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> ac_b = mk_sh(dev, (size_t)B * (L + 1u) * 4u);
        id<MTLBuffer> pa_b = mk_sh(dev, (size_t)B * (L + 1u) * 4u);
        id<MTLBuffer> cc_b = mk_sh(dev, (size_t)B * (2u * L + 1u) * 4u);
        id<MTLBuffer> tr_b = mk_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> se_b = mk_sh(dev, (size_t)B * N * 4u);
        id<MTLBuffer> re_b = mk_sh(dev, (size_t)B * N * 4u);
        float *xp = (float *)x_b.contents, *yp = (float *)y_b.contents;
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t i = 0u; i < N; i++) {
                xp[b * N + i] = (float)(1.0 + 0.02 * i + 1.5 * sin(2.0 * 3.14159265 * i / 8.0) +
                                        0.2 * (u01(&rng) - 0.5));
                yp[b * N + i] = (float)(0.8 * xp[b * N + (i >= 3u ? i - 3u : 0u)] + 0.1 * (u01(&rng) - 0.5));
            }
        }
        float *r_ac = (float *)malloc((size_t)B * (L + 1u) * 4u);
        float *r_pa = (float *)malloc((size_t)B * (L + 1u) * 4u);
        float *r_cc = (float *)malloc((size_t)B * (2u * L + 1u) * 4u);
        float *r_tr = (float *)malloc((size_t)B * N * 4u);
        float *r_se = (float *)malloc((size_t)B * N * 4u);
        float *r_re = (float *)malloc((size_t)B * N * 4u);
        bm_ts_acf_stl_params ap = {B, N, L, 0u, 8u, 15u, 7u, 1u, 2u, 2u, 0u, 0u};
        CHECK(bm_cpu_ts_acf_stl_f32(xp, yp, r_ac, r_pa, r_cc, r_tr, r_se, r_re, &ap, NULL) == BM_OK);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_ts_acf_stl_f32(ctxs[m], tb(x_b, 0), tb(y_b, 0),
                                        tb(ac_b, 0), tb(pa_b, 0), tb(cc_b, 0),
                                        tb(tr_b, 0), tb(se_b, 0), tb(re_b, 0),
                                        &ap, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)ac_b.contents, r_ac, (size_t)B * (L + 1u)) < 1e-4);
            CHECK(rel_l2_f32((const float *)pa_b.contents, r_pa, (size_t)B * (L + 1u)) < 5e-4);
            CHECK(rel_l2_f32((const float *)cc_b.contents, r_cc, (size_t)B * (2u * L + 1u)) < 1e-4);
            CHECK(rel_l2_f32((const float *)tr_b.contents, r_tr, (size_t)B * N) < 1e-3);
            CHECK(rel_l2_f32((const float *)se_b.contents, r_se, (size_t)B * N) < 1e-3);
            CHECK(rel_l2_f32((const float *)re_b.contents, r_re, (size_t)B * N) < 2e-3);
        }
        free(r_ac); free(r_pa); free(r_cc); free(r_tr); free(r_se); free(r_re);
    }

    for (int m = 0; m < 4; m++) bm_gpu_ts_free(ctxs[m]);
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ts *c_cpu = NULL, *c_gpu = NULL, *c_het = NULL, *c_aut = NULL;
    CHECK(bm_gpu_ts_create((__bridge void *)dev, (__bridge void *)q, BM_TS_CPU, &c_cpu, NULL, 0) == BM_OK);
    CHECK(bm_gpu_ts_create((__bridge void *)dev, (__bridge void *)q, BM_TS_GPU, &c_gpu, NULL, 0) == BM_OK);
    CHECK(bm_gpu_ts_create((__bridge void *)dev, (__bridge void *)q, BM_TS_HETERO, &c_het, NULL, 0) == BM_OK);
    CHECK(bm_gpu_ts_create((__bridge void *)dev, (__bridge void *)q, BM_TS_AUTO, &c_aut, NULL, 0) == BM_OK);

    // 1. Private-buffer rejection on CPU & HETERO, acceptance on GPU & AUTO (even for batch=1!)
    const uint32_t N = 64u, W = 8u, L = N - W + 1u;
    id<MTLBuffer> sh_in = mk_sh(dev, N * 4u);
    float *sp = (float *)sh_in.contents;
    for (uint32_t i = 0u; i < N; i++) sp[i] = 10.0f + sinf(0.2f * i);
    id<MTLBuffer> pr_in = mk_priv(dev, N * 4u);
    copy_to_priv(q, sh_in, pr_in, N * 4u);
    id<MTLBuffer> pr_out0 = mk_priv(dev, N * 4u);
    id<MTLBuffer> pr_out1 = mk_priv(dev, N * 4u);
    id<MTLBuffer> sh_out0 = mk_sh(dev, N * 4u);
    id<MTLBuffer> sh_out1 = mk_sh(dev, N * 4u);
    bm_ts_buf nil_b = {NULL, 0u};

    bm_ts_mp_params mp = {1u, N, 0u, W, 0u, 0u, 0u};
    CHECK(bm_gpu_ts_matrix_profile_f32(c_cpu, tb(pr_in, 0), nil_b, tb(sh_out0, 0), tb(sh_out1, 0), nil_b, nil_b, &mp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_ts_matrix_profile_f32(c_het, tb(sh_in, 0), nil_b, tb(sh_out0, 0), tb(sh_out1, 0), tb(pr_out0, 0), nil_b, &mp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_ts_matrix_profile_f32(c_gpu, tb(pr_in, 0), nil_b, tb(pr_out0, 0), tb(pr_out1, 0), nil_b, nil_b, &mp, NULL) == BM_OK);
    CHECK(bm_gpu_ts_matrix_profile_f32(c_aut, tb(pr_in, 0), nil_b, tb(pr_out0, 0), tb(pr_out1, 0), nil_b, nil_b, &mp, NULL) == BM_OK);

    // 2. Undersized optional buffer under BM_TS_CPU -> MUST fail check_range BEFORE CPU branch!
    id<MTLBuffer> tiny_b = [dev newBufferWithLength:8u options:MTLResourceStorageModeShared];
    CHECK(tiny_b != nil);
    CHECK(bm_gpu_ts_matrix_profile_f32(c_cpu, tb(sh_in, 0), nil_b, tb(sh_out0, 0), tb(sh_out1, 0), tb(tiny_b, 0), nil_b, &mp, NULL) == BM_ERR_ARG);
    // Misaligned offset (off = 2) on optional buffer under BM_TS_CPU -> BM_ERR_ARG
    CHECK(bm_gpu_ts_matrix_profile_f32(c_cpu, tb(sh_in, 0), nil_b, tb(sh_out0, 0), tb(sh_out1, 0), tb(sh_out0, 2), nil_b, &mp, NULL) == BM_ERR_ARG);

    bm_ts_pelt_params pp = {1u, N, BM_TS_PELT_POISSON, 4u, 16u, 5.0f, 0.0f, 0u, 0u};
    CHECK(bm_gpu_ts_pelt_f32(c_cpu, tb(sh_in, 0), tb(tiny_b, 0), tb(sh_out0, 0), nil_b, &pp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_ts_pelt_f32(c_cpu, tb(pr_in, 0), tb(sh_out1, 0), tb(sh_out0, 0), nil_b, &pp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_ts_pelt_f32(c_aut, tb(pr_in, 0), tb(pr_out0, 0), tb(pr_out1, 0), nil_b, &pp, NULL) == BM_OK);

    // 3. Strict NONFINITE > RANGE on MTLStorageModePrivate buffers (PELT Poisson)
    sp[0] = -1.0f;
    copy_to_priv(q, sh_in, pr_in, N * 4u);
    CHECK(bm_gpu_ts_pelt_f32(c_gpu, tb(pr_in, 0), tb(pr_out0, 0), tb(pr_out1, 0), nil_b, &pp, NULL) == BM_ERR_RANGE);
    sp[40] = NAN;
    copy_to_priv(q, sh_in, pr_in, N * 4u);
    CHECK(bm_gpu_ts_pelt_f32(c_gpu, tb(pr_in, 0), tb(pr_out0, 0), tb(pr_out1, 0), nil_b, &pp, NULL) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_ts_pelt_f32(c_aut, tb(pr_in, 0), tb(pr_out0, 0), tb(pr_out1, 0), nil_b, &pp, NULL) == BM_ERR_NONFINITE);

    // Check remaining ops reject private on CPU/HETERO and accept on AUTO
    bm_ts_ets_params ep = {1u, N, 4u, 8u, BM_TS_ETS_AAA, 0u, 0u, 0u, 0.3f, 0.1f, 0.1f, 1.0f, 0u, 0u};
    for (uint32_t i = 0u; i < N; i++) sp[i] = 10.0f + sinf(0.2f * i);
    copy_to_priv(q, sh_in, pr_in, N * 4u);
    CHECK(bm_gpu_ts_ets_f32(c_cpu, tb(pr_in, 0), nil_b, nil_b, tb(sh_out0, 0), nil_b, tb(sh_out1, 0), nil_b, nil_b, nil_b, &ep, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_ts_ets_f32(c_het, tb(sh_in, 0), nil_b, nil_b, tb(sh_out0, 0), nil_b, tb(pr_out0, 0), nil_b, nil_b, nil_b, &ep, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_ts_ets_f32(c_aut, tb(pr_in, 0), nil_b, nil_b, tb(pr_out0, 0), nil_b, tb(pr_out1, 0), nil_b, nil_b, nil_b, &ep, NULL) == BM_OK);

    bm_ts_acf_stl_params ap = {1u, N, 8u, 0u, 8u, 15u, 5u, 1u, 2u, 0u, 0u, 0u};
    CHECK(bm_gpu_ts_acf_stl_f32(c_cpu, tb(pr_in, 0), nil_b, tb(sh_out0, 0), nil_b, nil_b, nil_b, nil_b, nil_b, &ap, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_ts_acf_stl_f32(c_aut, tb(pr_in, 0), nil_b, tb(pr_out0, 0), nil_b, nil_b, tb(pr_out1, 0), nil_b, nil_b, &ap, NULL) == BM_OK);
    (void)L;

    bm_gpu_ts_free(c_cpu); bm_gpu_ts_free(c_gpu);
    bm_gpu_ts_free(c_het); bm_gpu_ts_free(c_aut);
}

static void fill_canary(id<MTLBuffer> b) { memset(b.contents, 0xA5, b.length); }
static int check_canary(id<MTLBuffer> b, size_t off, size_t len)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) if (p[i] != 0xA5) return 0;
    for (size_t i = off + len; i < b.length; i++) if (p[i] != 0xA5) return 0;
    return 1;
}

static void test_hw_encode_chaining_and_canaries(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ts *ctx = NULL;
    CHECK(bm_gpu_ts_create((__bridge void *)dev, (__bridge void *)q, BM_TS_GPU, &ctx, NULL, 0) == BM_OK);

    const size_t off4 = 4u;
    const uint32_t N = 64u, W = 8u, L = N - W + 1u;
    id<MTLBuffer> x_b = mk_sh(dev, N * 4u + 16u); fill_canary(x_b);
    id<MTLBuffer> t_b = mk_sh(dev, N * 4u + 16u); fill_canary(t_b);
    id<MTLBuffer> f_b = mk_sh(dev, 32u * 4u + 16u); fill_canary(f_b);
    float *xp = (float *)((uint8_t *)x_b.contents + off4);
    float *tp = (float *)((uint8_t *)t_b.contents + off4);
    float *fp = (float *)((uint8_t *)f_b.contents + off4);
    for (uint32_t i = 0u; i < N; i++) {
        tp[i] = (float)i + 0.1f * sinf((float)i);
        xp[i] = 10.0f + 0.1f * i + 2.0f * sinf(0.5f * i);
    }
    for (uint32_t k = 0u; k < 32u; k++) fp[k] = 0.05f * (float)(k + 1u);

    id<MTLBuffer> mp_p = mk_sh(dev, L * 4u + 16u); fill_canary(mp_p);
    id<MTLBuffer> mp_i = mk_sh(dev, L * 4u + 16u); fill_canary(mp_i);
    id<MTLBuffer> pelt_cp = mk_sh(dev, 16u * 4u + 16u); fill_canary(pelt_cp);
    id<MTLBuffer> pelt_nc = mk_sh(dev, 4u + 16u); fill_canary(pelt_nc);
    id<MTLBuffer> ls_p = mk_sh(dev, 32u * 4u + 16u); fill_canary(ls_p);
    id<MTLBuffer> dmd_er = mk_sh(dev, 4u * 4u + 16u); fill_canary(dmd_er);
    id<MTLBuffer> dmd_ei = mk_sh(dev, 4u * 4u + 16u); fill_canary(dmd_ei);
    id<MTLBuffer> dmd_fc = mk_sh(dev, 4u * 4u * 4u + 16u); fill_canary(dmd_fc);
    id<MTLBuffer> ets_ss = mk_sh(dev, 4u + 16u); fill_canary(ets_ss);
    id<MTLBuffer> ets_fc = mk_sh(dev, 8u * 4u + 16u); fill_canary(ets_fc);
    id<MTLBuffer> acf_o = mk_sh(dev, 9u * 4u + 16u); fill_canary(acf_o);
    id<MTLBuffer> tr_o = mk_sh(dev, N * 4u + 16u); fill_canary(tr_o);
    id<MTLBuffer> sum_b[6];
    for (int k = 0; k < 6; k++) { sum_b[k] = mk_sh(dev, 32u + 16u); fill_canary(sum_b[k]); }

    bm_ts_buf nil_b = {NULL, 0u};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(cb != nil);

    // Pre-encoder atomicity: invalid calls must fail WITHOUT touching cb!
    bm_ts_mp_params bad_mp = {1u, 2u, 0u, 8u, 0u, 0u, 0u};
    CHECK(bm_gpu_ts_matrix_profile_f32_encode(ctx, (__bridge void *)cb, tb(x_b, off4), nil_b,
                                              tb(mp_p, off4), tb(mp_i, off4), nil_b, nil_b,
                                              nil_b, &bad_mp) == BM_ERR_RANGE);
    // 32-bit offset wraparound guard
    bm_ts_mp_params ok_mp = {1u, N, 0u, W, 0u, 0u, 0u};
    CHECK(bm_gpu_ts_matrix_profile_f32_encode(ctx, (__bridge void *)cb, tb(x_b, (size_t)UINT32_MAX - 8u), nil_b,
                                              tb(mp_p, off4), tb(mp_i, off4), nil_b, nil_b,
                                              nil_b, &ok_mp) == BM_ERR_ARG);

    // Chain ALL SIX _encode operations into ONE SINGLE MTLCommandBuffer at off4 = 4u!
    bm_ts_pelt_params ok_pp = {1u, N, BM_TS_PELT_L2, 4u, 16u, 5.0f, 0.0f, 0u, 0u};
    bm_ts_ls_params ok_lp = {1u, N, 32u, BM_TS_LS_GENERALIZED, BM_TS_LS_ALGO_DIRECT, 0u, 0u, 0u};
    bm_ts_dmd_params ok_dp = {1u, 4u, 16u, 4u, 4u, BM_TS_DMD_EXACT, 0u, 0.1f, 0.0f, 0u, 0u};
    bm_ts_ets_params ok_ep = {1u, N, 8u, 8u, BM_TS_ETS_AAA, 0u, 0u, 0u, 0.3f, 0.1f, 0.1f, 1.0f, 0u, 0u};
    bm_ts_acf_stl_params ok_ap = {1u, N, 8u, 0u, 8u, 15u, 5u, 1u, 2u, 0u, 0u, 0u};

    CHECK(bm_gpu_ts_matrix_profile_f32_encode(ctx, (__bridge void *)cb, tb(x_b, off4), nil_b,
                                              tb(mp_p, off4), tb(mp_i, off4), nil_b, nil_b,
                                              tb(sum_b[0], off4), &ok_mp) == BM_OK);
    CHECK(bm_gpu_ts_pelt_f32_encode(ctx, (__bridge void *)cb, tb(x_b, off4), tb(pelt_cp, off4),
                                    tb(pelt_nc, off4), nil_b, tb(sum_b[1], off4), &ok_pp) == BM_OK);
    CHECK(bm_gpu_ts_lomb_scargle_f32_encode(ctx, (__bridge void *)cb, tb(t_b, off4), tb(x_b, off4),
                                            nil_b, tb(f_b, off4), tb(ls_p, off4), nil_b, nil_b,
                                            nil_b, tb(sum_b[2], off4), &ok_lp) == BM_OK);
    CHECK(bm_gpu_ts_dmd_f32_encode(ctx, (__bridge void *)cb, tb(x_b, off4), tb(dmd_er, off4),
                                   tb(dmd_ei, off4), nil_b, nil_b, nil_b, tb(dmd_fc, off4),
                                   nil_b, tb(sum_b[3], off4), &ok_dp) == BM_OK);
    CHECK(bm_gpu_ts_ets_f32_encode(ctx, (__bridge void *)cb, tb(x_b, off4), nil_b, nil_b,
                                   tb(ets_ss, off4), nil_b, tb(ets_fc, off4), nil_b, nil_b,
                                   nil_b, tb(sum_b[4], off4), &ok_ep) == BM_OK);
    CHECK(bm_gpu_ts_acf_stl_f32_encode(ctx, (__bridge void *)cb, tb(x_b, off4), nil_b,
                                       tb(acf_o, off4), nil_b, nil_b, tb(tr_o, off4), nil_b,
                                       nil_b, tb(sum_b[5], off4), &ok_ap) == BM_OK);

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Zero 0xA5 canary corruption across ALL outputs and ALL 6 summaries!
    CHECK(check_canary(mp_p, off4, L * 4u));
    CHECK(check_canary(mp_i, off4, L * 4u));
    CHECK(check_canary(pelt_cp, off4, 16u * 4u));
    CHECK(check_canary(pelt_nc, off4, 4u));
    CHECK(check_canary(ls_p, off4, 32u * 4u));
    CHECK(check_canary(dmd_er, off4, 4u * 4u));
    CHECK(check_canary(dmd_ei, off4, 4u * 4u));
    CHECK(check_canary(dmd_fc, off4, 16u * 4u));
    CHECK(check_canary(ets_ss, off4, 4u));
    CHECK(check_canary(ets_fc, off4, 8u * 4u));
    CHECK(check_canary(acf_o, off4, 9u * 4u));
    CHECK(check_canary(tr_o, off4, N * 4u));
    for (int k = 0; k < 6; k++) {
        CHECK(check_canary(sum_b[k], off4, 32u));
        const float *sf = (const float *)((const uint8_t *)sum_b[k].contents + off4);
        CHECK(sf[3] == 0.0f);
    }

    // 10 concurrent in-flight CBs exercising MTLSharedEvent scratch pool
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> outs[10];
    for (int k = 0; k < 10; k++) {
        outs[k] = mk_sh(dev, 32u * 4u);
        cbs[k] = [q commandBuffer];
        CHECK(bm_gpu_ts_lomb_scargle_f32_encode(ctx, (__bridge void *)cbs[k], tb(t_b, off4),
                                                tb(x_b, off4), nil_b, tb(f_b, off4),
                                                tb(outs[k], 0), nil_b, nil_b, nil_b,
                                                nil_b, &ok_lp) == BM_OK);
        [cbs[k] commit];
    }
    for (int k = 0; k < 10; k++) {
        [cbs[k] waitUntilCompleted];
        CHECK(cbs[k].status == MTLCommandBufferStatusCompleted);
        CHECK(rel_l2_f32((const float *)outs[k].contents,
                         (const float *)((const uint8_t *)ls_p.contents + off4), 32u) < 1e-6);
    }
    bm_gpu_ts_free(ctx);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ts *ctx = NULL;
    CHECK(bm_gpu_ts_create((__bridge void *)dev, (__bridge void *)q, BM_TS_HETERO, &ctx, NULL, 0) == BM_OK);

    const uint32_t B = 256u, T = 64u, H = 8u, M = 8u;
    id<MTLBuffer> y_b = mk_sh(dev, (size_t)B * T * 4u);
    id<MTLBuffer> ss_b = mk_sh(dev, (size_t)B * 4u);
    id<MTLBuffer> fc_b = mk_sh(dev, (size_t)B * H * 4u);
    float *yp = (float *)y_b.contents;
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t t = 0u; t < T; t++) {
            yp[b * T + t] = 10.0f + 0.1f * (float)t + sinf(0.785398f * (float)t + (float)b) +
                            0.35f * cosf(1.37f * (float)t + 0.5f * (float)b);
        }
    }
    bm_ts_ets_params ep = {B, T, H, M, BM_TS_ETS_AAdA, 1u, 32u, 0u, 0.0f, 0.0f, 0.0f, 0.0f, 0u, 0u};
    float *ref_ss = (float *)malloc((size_t)B * 4u);
    float *ref_fc = (float *)malloc((size_t)B * H * 4u);
    CHECK(bm_cpu_ts_ets_f32(yp, NULL, NULL, ref_ss, NULL, ref_fc, NULL, NULL, NULL, &ep, NULL) == BM_OK);
    bm_ts_buf nil_b = {NULL, 0u};

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_ts_set_split(ctx, splits[si]) == BM_OK);
        bm_ts_info info;
        CHECK(bm_gpu_ts_ets_f32(ctx, tb(y_b, 0), nil_b, nil_b, tb(ss_b, 0),
                                nil_b, tb(fc_b, 0), nil_b, nil_b, nil_b, &ep,
                                &info) == BM_OK);
        CHECK(info.gpu_items > 0u && info.cpu_items > 0u);
        CHECK((info.gpu_items & 31u) == 0u); // strict 128B cache-line boundary on sse_out
        CHECK(rel_l2_f32((const float *)ss_b.contents, ref_ss, B) < 1e-4);
        CHECK(rel_l2_f32((const float *)fc_b.contents, ref_fc, (size_t)B * H) < 5e-4);
    }

    // Non-128B-alignable tiny batch fallback (B = 17 < 32)
    bm_ts_ets_params ep_sm = ep; ep_sm.batch = 17u;
    CHECK(bm_gpu_ts_set_split(ctx, 0.50f) == BM_OK);
    bm_ts_info info_sm;
    CHECK(bm_gpu_ts_ets_f32(ctx, tb(y_b, 0), nil_b, nil_b, tb(ss_b, 0), nil_b,
                            tb(fc_b, 0), nil_b, nil_b, nil_b, &ep_sm,
                            &info_sm) == BM_OK);
    CHECK(info_sm.gpu_items == 17u && info_sm.cpu_items == 0u);
    CHECK(rel_l2_f32((const float *)ss_b.contents, ref_ss, 17u) < 1e-4);

    // True 66-call steady info == NULL adaptive recalibration (hits tick 32 & tick 64!)
    CHECK(bm_gpu_ts_set_split(ctx, 0.0f) == BM_OK);
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_ts_ets_f32(ctx, tb(y_b, 0), nil_b, nil_b, tb(ss_b, 0),
                                nil_b, tb(fc_b, 0), nil_b, nil_b, nil_b, &ep,
                                NULL) == BM_OK);
        if (call == 0 || call == 31 || call == 32 || call == 63 || call == 64 || call == 65) {
            CHECK(rel_l2_f32((const float *)ss_b.contents, ref_ss, B) < 1e-4);
        }
    }
    free(ref_ss); free(ref_fc);
    bm_gpu_ts_free(ctx);
}

typedef struct hw_tsan_arg {
    bm_gpu_ts *ctx;
    id<MTLDevice> dev;
    uint32_t id;
} hw_tsan_arg;

static void *hw_tsan_worker(void *v)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)v;
        const uint32_t B = 64u, T = 64u, H = 8u, M = 8u;
        id<MTLBuffer> y_b = mk_sh(a->dev, (size_t)B * T * 4u);
        id<MTLBuffer> ss_b = mk_sh(a->dev, (size_t)B * 4u);
        id<MTLBuffer> fc_b = mk_sh(a->dev, (size_t)B * H * 4u);
        float *yp = (float *)y_b.contents;
        for (uint32_t i = 0u; i < B * T; i++) yp[i] = 5.0f + sinf(0.3f * (float)i + (float)a->id);
        bm_ts_ets_params ep = {B, T, H, M, BM_TS_ETS_AAA, 1u, 32u, 0u, 0.0f, 0.0f, 0.0f, 0.0f, 1u, 0u};
        float ref_ss[64], ref_fc[64 * 8];
        CHECK(bm_cpu_ts_ets_f32(yp, NULL, NULL, ref_ss, NULL, ref_fc, NULL, NULL, NULL, &ep, NULL) == BM_OK);
        bm_ts_buf nil_b = {NULL, 0u};
        for (int it = 0; it < 4; it++) {
            CHECK(bm_gpu_ts_ets_f32(a->ctx, tb(y_b, 0), nil_b, nil_b, tb(ss_b, 0),
                                    nil_b, tb(fc_b, 0), nil_b, nil_b, nil_b,
                                    &ep, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)ss_b.contents, ref_ss, B) < 1e-4);
        }
    }
    return NULL;
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ts *ctxs[4] = {NULL, NULL, NULL, NULL};
    const bm_ts_mode modes[4] = {BM_TS_CPU, BM_TS_GPU, BM_TS_HETERO, BM_TS_AUTO};
    for (int m = 0; m < 4; m++) {
        CHECK(bm_gpu_ts_create((__bridge void *)dev, (__bridge void *)q, modes[m],
                               &ctxs[m], NULL, 0) == BM_OK);
    }
    bm_ts_buf nil_b = {NULL, 0u};

    // 1. GPU/HETERO/AUTO multi-oscillator coupled 2x2 Schur DMD amp_out parity
    {
        const uint32_t B = 64u, D = 6u, T = 80u, H = 8u, r = 6u;
        const double dt = 0.1;
        const double sig[3] = {-0.02, -0.06, -0.11};
        const double om[3] = {0.9, 2.1, 3.4};
        const double true_amp[3] = {5.0, 2.5, 1.0};
        double phi_r[3][6] = {
            {1.0, 0.8, 0.4, 0.2, 0.1, 0.0},
            {0.7, 1.0, 0.6, 0.5, 0.2, 0.1},
            {0.5, 0.6, 1.0, 0.7, 0.4, 0.3},
        };
        double phi_i[3][6] = {
            {0.0, 0.5, -0.3, 0.4, -0.2, 0.1},
            {0.4, -0.2, 0.7, -0.3, 0.5, -0.2},
            {-0.3, 0.5, 0.2, -0.6, 0.4, 0.5},
        };
        for (int k = 0; k < 3; k++) {
            double n2 = 0.0;
            for (uint32_t d = 0u; d < D; d++) n2 += phi_r[k][d] * phi_r[k][d] + phi_i[k][d] * phi_i[k][d];
            double inv = 1.0 / sqrt(n2);
            for (uint32_t d = 0u; d < D; d++) { phi_r[k][d] *= inv; phi_i[k][d] *= inv; }
        }
        id<MTLBuffer> y_b = mk_sh(dev, (size_t)B * D * T * 4u);
        id<MTLBuffer> er_b = mk_sh(dev, (size_t)B * r * 4u);
        id<MTLBuffer> ei_b = mk_sh(dev, (size_t)B * r * 4u);
        id<MTLBuffer> am_b = mk_sh(dev, (size_t)B * r * 4u);
        id<MTLBuffer> fc_b = mk_sh(dev, (size_t)B * D * H * 4u);
        float *yp = (float *)y_b.contents;
        for (uint32_t b = 0u; b < B; b++) {
            double bscale = 1.0 + 0.05 * (double)(b % 7u);
            for (uint32_t d = 0u; d < D; d++) {
                for (uint32_t t = 0u; t < T; t++) {
                    double tt = (double)t * dt;
                    double v = 0.0;
                    for (int k = 0; k < 3; k++) {
                        double e = exp(sig[k] * tt);
                        double lr = e * cos(om[k] * tt), li = e * sin(om[k] * tt);
                        v += 2.0 * (bscale * true_amp[k]) * (lr * phi_r[k][d] - li * phi_i[k][d]);
                    }
                    yp[((size_t)b * D + d) * T + t] = (float)v;
                }
            }
        }
        float *ref_am = (float *)malloc((size_t)B * r * 4u);
        float *ref_er = (float *)malloc((size_t)B * r * 4u);
        float *ref_ei = (float *)malloc((size_t)B * r * 4u);
        float *ref_fc = (float *)malloc((size_t)B * D * H * 4u);
        bm_ts_dmd_params dp = {B, D, T, r, H, BM_TS_DMD_EXACT, 0u, (float)dt, 1e-6f, 0u, 0u};
        CHECK(bm_cpu_ts_dmd_f32(yp, ref_er, ref_ei, NULL, NULL, ref_am, ref_fc, NULL, &dp, NULL) == BM_OK);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_ts_dmd_f32(ctxs[m], tb(y_b, 0), tb(er_b, 0), tb(ei_b, 0),
                                    nil_b, nil_b, tb(am_b, 0), tb(fc_b, 0), nil_b,
                                    &dp, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)am_b.contents, ref_am, (size_t)B * r) < 2e-3);
            CHECK(rel_l2_f32((const float *)fc_b.contents, ref_fc, (size_t)B * D * H) < 2e-4);
        }
        free(ref_am); free(ref_er); free(ref_ei); free(ref_fc);
    }

    // 2. GPU Baluev FAP strong-peak cancellation-free parity (fap in [1e-22, 1e-9])
    //    + SHARED_TIMES 2-stage MMA alignas(16) float4 path with off4 = 4u canaries!
    {
        const uint32_t B = 64u, N = 64u, F = 512u;
        const size_t off4 = 4u;
        id<MTLBuffer> t_b = mk_sh(dev, (size_t)N * 4u + 16u); fill_canary(t_b);
        id<MTLBuffer> v_b = mk_sh(dev, (size_t)B * N * 4u + 16u); fill_canary(v_b);
        id<MTLBuffer> f_b = mk_sh(dev, (size_t)F * 4u + 16u); fill_canary(f_b);
        id<MTLBuffer> p_b = mk_sh(dev, (size_t)B * F * 4u + 16u); fill_canary(p_b);
        id<MTLBuffer> pf_b = mk_sh(dev, (size_t)B * 4u + 16u); fill_canary(pf_b);
        id<MTLBuffer> pp_b = mk_sh(dev, (size_t)B * 4u + 16u); fill_canary(pp_b);
        id<MTLBuffer> fp_b = mk_sh(dev, (size_t)B * 4u + 16u); fill_canary(fp_b);
        float *tp = (float *)((uint8_t *)t_b.contents + off4);
        float *vp = (float *)((uint8_t *)v_b.contents + off4);
        float *fp = (float *)((uint8_t *)f_b.contents + off4);
        uint64_t rng = 0x5169FA90ull;
        for (uint32_t i = 0u; i < N; i++) tp[i] = (float)((double)i + 0.35 * (u01(&rng) - 0.5));
        for (uint32_t k = 0u; k < F; k++) fp[k] = 0.02f * (float)(k + 1u);
        for (uint32_t b = 0u; b < B; b++) {
            double om = 0.02 * (double)(100u + (b % 32u) * 4u);
            for (uint32_t i = 0u; i < N; i++) {
                // Strong signal with controlled noise -> peak z ~ 0.60..0.75 -> FAP ~ 1e-17..1e-9
                vp[(size_t)b * N + i] = (float)(sin(om * tp[i]) + 1.80 * (u01(&rng) - 0.5));
            }
        }
        float *ref_p = (float *)malloc((size_t)B * F * 4u);
        float *ref_fp = (float *)malloc((size_t)B * 4u);
        bm_ts_ls_params lp = {B, N, F, BM_TS_LS_GENERALIZED, BM_TS_LS_ALGO_DIRECT, 0u, 0u, BM_TS_LS_FLAG_SHARED_TIMES};
        CHECK(bm_cpu_ts_lomb_scargle_f32(tp, vp, NULL, fp, ref_p, NULL, NULL, ref_fp, &lp, NULL) == BM_OK);
        uint32_t sub1e8_checked = 0u;
        for (int m = 0; m < 4; m++) {
            fill_canary(p_b); fill_canary(pf_b); fill_canary(pp_b); fill_canary(fp_b);
            CHECK(bm_gpu_ts_lomb_scargle_f32(ctxs[m], tb(t_b, off4), tb(v_b, off4), nil_b,
                                             tb(f_b, off4), tb(p_b, off4), tb(pf_b, off4),
                                             tb(pp_b, off4), tb(fp_b, off4), &lp, NULL) == BM_OK);
            CHECK(check_canary(p_b, off4, (size_t)B * F * 4u));
            CHECK(check_canary(fp_b, off4, (size_t)B * 4u));
            const float *gp = (const float *)((const uint8_t *)p_b.contents + off4);
            const float *gf = (const float *)((const uint8_t *)fp_b.contents + off4);
            CHECK(rel_l2_f32(gp, ref_p, (size_t)B * F) < 2e-5);
            for (uint32_t b = 0u; b < B; b++) {
                if (ref_fp[b] > 1e-30f && ref_fp[b] < 1e-8f) {
                    CHECK(gf[b] > 0.0f);
                    CHECK(fabs((double)gf[b] - (double)ref_fp[b]) / (double)ref_fp[b] < 5e-3);
                    sub1e8_checked++;
                }
            }
        }
        CHECK(sub1e8_checked >= B);
        free(ref_p); free(ref_fp);
    }

    for (int m = 0; m < 4; m++) bm_gpu_ts_free(ctxs[m]);
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const bm_ts_mode modes[2] = {BM_TS_GPU, BM_TS_HETERO};
    for (int m = 0; m < 2; m++) {
        bm_gpu_ts *ctx = NULL;
        CHECK(bm_gpu_ts_create((__bridge void *)dev, (__bridge void *)q, modes[m], &ctx, NULL, 0) == BM_OK);
        pthread_t th[4];
        hw_tsan_arg args[4];
        for (int i = 0; i < 4; i++) {
            args[i] = (hw_tsan_arg){ctx, dev, (uint32_t)i};
            CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
        }
        for (int i = 0; i < 4; i++) CHECK(pthread_join(th[i], NULL) == 0);
        bm_gpu_ts_free(ctx);
    }
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!run_hw) {
            test_validation_and_priority();
            test_cpu_matrix_profile_proofs();
            test_cpu_pelt_proofs();
            test_cpu_lomb_scargle_proofs();
            test_cpu_dmd_proofs();
            test_cpu_ets_proofs();
            test_cpu_acf_stl_proofs();
            test_cpu_audit_hardening();
            test_cpu_tsan_stress();
        } else {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "No Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            test_hw_all_modes_parity(dev, q);
            test_hw_private_matrix(dev, q);
            test_hw_encode_chaining_and_canaries(dev, q);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_audit_hardening(dev, q);
            test_hw_tsan_stress(dev, q);
        }
        if (g_failures > 0) {
            fprintf(stderr, "test_ts%s: %d failure(s)\n",
                    run_hw ? " hw" : "", g_failures);
            return 1;
        }
        printf("test_ts%s: PASS\n", run_hw ? " hw" : "");
        return 0;
    }
}
