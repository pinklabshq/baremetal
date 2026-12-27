// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/cluster.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(splitmix64(s) >> 11) * 0x1.0p-53;
}

static inline double rng_normal(uint64_t *s)
{
    double u1 = rng_u01(s);
    if (u1 < 1e-12) {
        u1 = 1e-12;
    }
    double u2 = rng_u01(s);
    return sqrt(-2.0 * log(u1)) * cos(6.283185307179586476925286766559 * u2);
}

// Clustered dataset generator with clean separation so labels are well-posed.
static void make_clustered_f32(uint32_t n, uint32_t k, uint32_t d,
                               uint64_t seed, float offset, float noise,
                               float *x, float *c_init)
{
    uint64_t s = seed | 1ull;
    double *centers = (double *)malloc((size_t)k * d * sizeof(double));
    for (uint32_t j = 0u; j < k; j++) {
        for (uint32_t q = 0u; q < d; q++) {
            double v = offset + 3.0 * rng_normal(&s);
            centers[(size_t)j * d + q] = v;
            if (c_init != NULL) {
                c_init[(size_t)j * d + q] = (float)(v + 0.35 * rng_normal(&s));
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t cls = (uint32_t)(splitmix64(&s) % k);
        for (uint32_t q = 0u; q < d; q++) {
            x[(size_t)i * d + q] =
                (float)(centers[(size_t)cls * d + q] + noise * rng_normal(&s));
        }
    }
    free(centers);
}

static void make_clustered_f64(uint32_t n, uint32_t k, uint32_t d,
                               uint64_t seed, double offset, double noise,
                               double *x, double *c_init)
{
    uint64_t s = seed | 1ull;
    double *centers = (double *)malloc((size_t)k * d * sizeof(double));
    for (uint32_t j = 0u; j < k; j++) {
        for (uint32_t q = 0u; q < d; q++) {
            double v = offset + 3.0 * rng_normal(&s);
            centers[(size_t)j * d + q] = v;
            if (c_init != NULL) {
                c_init[(size_t)j * d + q] = v + 0.35 * rng_normal(&s);
            }
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t cls = (uint32_t)(splitmix64(&s) % k);
        for (uint32_t q = 0u; q < d; q++) {
            x[(size_t)i * d + q] =
                centers[(size_t)cls * d + q] + noise * rng_normal(&s);
        }
    }
    free(centers);
}

// ---------------------------------------------------------------------------
// Pure-Double Independent Reference Implementations
// ---------------------------------------------------------------------------

static double ref_kmeans_assign_d(uint32_t n, uint32_t k, uint32_t d,
                                  const double *x, const double *c,
                                  uint32_t *labels, double *min_dist)
{
    double inertia = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double bd = INFINITY;
        uint32_t bk = 0u;
        for (uint32_t j = 0u; j < k; j++) {
            double dist = 0.0;
            for (uint32_t q = 0u; q < d; q++) {
                double df = x[(size_t)i * d + q] - c[(size_t)j * d + q];
                dist += df * df;
            }
            if (dist < bd) {
                bd = dist;
                bk = j;
            }
        }
        if (labels != NULL) {
            labels[i] = bk;
        }
        if (min_dist != NULL) {
            min_dist[i] = bd;
        }
        inertia += bd;
    }
    return inertia;
}

static double ref_kmeans_fit_d(uint32_t n, uint32_t k, uint32_t d,
                               const double *x, const double *c_init,
                               double *c_out, uint32_t *labels,
                               double *min_dist, uint32_t max_iters, double tol,
                               int fixed_iters, uint32_t *iters_out,
                               uint32_t *empty_out)
{
    memcpy(c_out, c_init, (size_t)k * d * sizeof(double));
    double *sums = (double *)malloc((size_t)k * d * sizeof(double));
    uint64_t *cnts = (uint64_t *)malloc((size_t)k * sizeof(uint64_t));
    uint8_t *used = (uint8_t *)calloc(n, 1u);
    uint32_t iters = 0u, empties = 0u;
    double last_in = 0.0, max_sh2 = 0.0;

    for (uint32_t it = 0u; it < max_iters; it++) {
        last_in = ref_kmeans_assign_d(n, k, d, x, c_out, labels, min_dist);
        memset(sums, 0, (size_t)k * d * sizeof(double));
        memset(cnts, 0, (size_t)k * sizeof(uint64_t));
        memset(used, 0, n);
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t lbl = labels[i];
            cnts[lbl]++;
            for (uint32_t q = 0u; q < d; q++) {
                sums[(size_t)lbl * d + q] += x[(size_t)i * d + q];
            }
        }
        max_sh2 = 0.0;
        for (uint32_t j = 0u; j < k; j++) {
            double sh2 = 0.0;
            if (cnts[j] > 0u) {
                for (uint32_t q = 0u; q < d; q++) {
                    double nv = sums[(size_t)j * d + q] / (double)cnts[j];
                    double df = nv - c_out[(size_t)j * d + q];
                    sh2 += df * df;
                    c_out[(size_t)j * d + q] = nv;
                }
            } else {
                empties++;
                double best_d = -1.0;
                uint32_t pick = j % n;
                for (uint32_t i = 0u; i < n; i++) {
                    if (!used[i] && min_dist[i] > best_d) {
                        best_d = min_dist[i];
                        pick = i;
                    }
                }
                used[pick] = 1u;
                for (uint32_t q = 0u; q < d; q++) {
                    double nv = x[(size_t)pick * d + q];
                    double df = nv - c_out[(size_t)j * d + q];
                    sh2 += df * df;
                    c_out[(size_t)j * d + q] = nv;
                }
            }
            if (sh2 > max_sh2) {
                max_sh2 = sh2;
            }
        }
        iters = it + 1u;
        if (!fixed_iters && max_sh2 <= tol * tol) {
            break;
        }
    }
    if (max_sh2 > 0.0) {
        last_in = ref_kmeans_assign_d(n, k, d, x, c_out, labels, min_dist);
    }
    if (iters_out != NULL) {
        *iters_out = iters;
    }
    if (empty_out != NULL) {
        *empty_out = empties;
    }
    free(sums);
    free(cnts);
    free(used);
    return last_in;
}

static double ref_gmm_em_d(uint32_t n, uint32_t k, uint32_t d, const double *x,
                           const double *wi, const double *mi, const double *vi,
                           double *wo, double *mo, double *vo,
                           uint32_t max_iters, double reg_covar, double tol,
                           int fixed_iters)
{
    const double log2pi = 1.83787706640934548356065947281123528;
    memcpy(wo, wi, (size_t)k * sizeof(double));
    memcpy(mo, mi, (size_t)k * d * sizeof(double));
    memcpy(vo, vi, (size_t)k * d * sizeof(double));
    double *lp = (double *)malloc((size_t)k * sizeof(double));
    double *nk = (double *)malloc((size_t)k * sizeof(double));
    double *s1 = (double *)malloc((size_t)k * d * sizeof(double));
    double *s2 = (double *)malloc((size_t)k * d * sizeof(double));
    double prev_ll = 0.0, ll = 0.0;

    for (uint32_t it = 0u; it < max_iters; it++) {
        ll = 0.0;
        memset(nk, 0, (size_t)k * sizeof(double));
        memset(s1, 0, (size_t)k * d * sizeof(double));
        memset(s2, 0, (size_t)k * d * sizeof(double));
        for (uint32_t i = 0u; i < n; i++) {
            double mx = -INFINITY;
            for (uint32_t c = 0u; c < k; c++) {
                double acc = 0.0;
                for (uint32_t q = 0u; q < d; q++) {
                    double v = vo[(size_t)c * d + q];
                    if (v < reg_covar) {
                        v = reg_covar;
                    }
                    double df = x[(size_t)i * d + q] - mo[(size_t)c * d + q];
                    acc += log2pi + log(v) + (df * df) / v;
                }
                double lw = log(wo[c] > 1e-300 ? wo[c] : 1e-300);
                lp[c] = lw - 0.5 * acc;
                if (lp[c] > mx) {
                    mx = lp[c];
                }
            }
            double se = 0.0;
            for (uint32_t c = 0u; c < k; c++) {
                lp[c] = exp(lp[c] - mx);
                se += lp[c];
            }
            ll += mx + log(se);
            for (uint32_t c = 0u; c < k; c++) {
                double r = lp[c] / se;
                nk[c] += r;
                for (uint32_t q = 0u; q < d; q++) {
                    double xv = x[(size_t)i * d + q];
                    double df = xv - mo[(size_t)c * d + q];
                    s1[(size_t)c * d + q] += r * xv;
                    s2[(size_t)c * d + q] += r * df * df;
                }
            }
        }
        double ws = 0.0;
        for (uint32_t c = 0u; c < k; c++) {
            double nkc = nk[c];
            double wc = nkc > 1e-12 ? (nkc / (double)n) : 1e-12;
            wo[c] = wc;
            ws += wc;
            for (uint32_t q = 0u; q < d; q++) {
                size_t idx = (size_t)c * d + q;
                if (nkc > 1e-12) {
                    double om = mo[idx];
                    double nm = s1[idx] / nkc;
                    double dm = nm - om;
                    double nv = s2[idx] / nkc - dm * dm;
                    if (nv < reg_covar) {
                        nv = reg_covar;
                    }
                    mo[idx] = nm;
                    vo[idx] = nv;
                } else {
                    vo[idx] = reg_covar;
                }
            }
        }
        for (uint32_t c = 0u; c < k; c++) {
            wo[c] /= ws;
        }
        if (it > 0u && !fixed_iters && fabs(ll - prev_ll) / (double)n <= tol) {
            break;
        }
        prev_ll = ll;
    }

    free(lp);
    free(nk);
    free(s1);
    free(s2);
    return ll;
}

static double ref_logreg_grad_d(uint32_t n, uint32_t d, const double *x,
                                const double *y, const double *w, double b,
                                double lambda, int no_int, double *gw,
                                double *gb_out)
{
    double b_eff = no_int ? 0.0 : b;
    memset(gw, 0, (size_t)d * sizeof(double));
    double ls = 0.0, gbs = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double z = b_eff;
        for (uint32_t q = 0u; q < d; q++) {
            z += x[(size_t)i * d + q] * w[q];
        }
        double yi = y[i];
        double li, ri;
        if (z >= 0.0) {
            double e = exp(-z);
            li = z * (1.0 - yi) + log1p(e);
            ri = (1.0 / (1.0 + e)) - yi;
        } else {
            double e = exp(z);
            li = -yi * z + log1p(e);
            ri = (e / (1.0 + e)) - yi;
        }
        ls += li;
        gbs += ri;
        for (uint32_t q = 0u; q < d; q++) {
            gw[q] += ri * x[(size_t)i * d + q];
        }
    }
    double wn2 = 0.0;
    for (uint32_t q = 0u; q < d; q++) {
        wn2 += w[q] * w[q];
        gw[q] = gw[q] / (double)n + lambda * w[q];
    }
    if (gb_out != NULL) {
        *gb_out = no_int ? 0.0 : (gbs / (double)n);
    }
    return ls / (double)n + 0.5 * lambda * wn2;
}

static int check_canary(const uint8_t *buf, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (buf[i] != 0xA5u) {
            return 0;
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Non-HW CPU Test Suite
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    CHECK(bm_cluster_kmeans_params_check(NULL) == BM_OK);
    CHECK(bm_cluster_kmeans_pp_params_check(NULL) == BM_OK);
    CHECK(bm_cluster_gmm_params_check(NULL) == BM_OK);
    CHECK(bm_cluster_logreg_params_check(NULL) == BM_OK);

    bm_cluster_kmeans_params kp = {.dtype = (bm_cluster_dtype)99};
    CHECK(bm_cluster_kmeans_params_check(&kp) == BM_ERR_ARG);
    kp = (bm_cluster_kmeans_params){.tol = -1.0};
    CHECK(bm_cluster_kmeans_params_check(&kp) == BM_ERR_ARG);
    kp = (bm_cluster_kmeans_params){.tol = NAN};
    CHECK(bm_cluster_kmeans_params_check(&kp) == BM_ERR_ARG);
    kp = (bm_cluster_kmeans_params){.threads = BM_CLUSTER_MAX_THREADS + 1u};
    CHECK(bm_cluster_kmeans_params_check(&kp) == BM_ERR_RANGE);
    kp = (bm_cluster_kmeans_params){.flags = 0xFFu};
    CHECK(bm_cluster_kmeans_params_check(&kp) == BM_ERR_ARG);

    bm_cluster_kmeans_pp_params pp = {.n_local_trials = 65u};
    CHECK(bm_cluster_kmeans_pp_params_check(&pp) == BM_ERR_ARG);
    pp = (bm_cluster_kmeans_pp_params){.flags = 1u};
    CHECK(bm_cluster_kmeans_pp_params_check(&pp) == BM_ERR_ARG);

    bm_cluster_gmm_params gp = {.reg_covar = 1e-8};
    CHECK(bm_cluster_gmm_params_check(&gp) == BM_ERR_ARG);
    gp = (bm_cluster_gmm_params){.reg_covar = -1.0};
    CHECK(bm_cluster_gmm_params_check(&gp) == BM_ERR_ARG);
    gp = (bm_cluster_gmm_params){.reg_covar = 1e-6};
    CHECK(bm_cluster_gmm_params_check(&gp) == BM_OK);

    bm_cluster_logreg_params lp = {.lambda = -0.1};
    CHECK(bm_cluster_logreg_params_check(&lp) == BM_ERR_ARG);
    lp = (bm_cluster_logreg_params){.lbfgs_m = 33u};
    CHECK(bm_cluster_logreg_params_check(&lp) == BM_ERR_ARG);
    lp = (bm_cluster_logreg_params){.flags = 0x10u};
    CHECK(bm_cluster_logreg_params_check(&lp) == BM_ERR_ARG);

    float dummy[16] = {1.0f};
    uint32_t lbl[16] = {0u};
    CHECK(bm_cpu_cluster_kmeans_assign(0u, 2u, 2u, dummy, dummy, lbl, NULL,
                                       NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_cluster_kmeans_assign(4u, 2u, 2u, dummy, dummy,
                                       (uint32_t *)dummy, NULL, NULL,
                                       NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_cluster_kmeans_pp(4u, 5u, 2u, dummy, dummy, NULL, NULL,
                                   NULL) == BM_ERR_ARG);
    float bad_w[2] = {0.0f, 1.0f};
    float ok_w[2] = {0.5f, 0.5f};
    float bad_v[4] = {1.0f, -1.0f, 1.0f, 1.0f};
    float ok_m[4] = {0.0f};
    float ok_v[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float wo[2], mo[4], vo[4];
    CHECK(bm_cpu_cluster_gmm_em(4u, 2u, 2u, dummy, bad_w, ok_m, ok_v, wo, mo,
                                vo, NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_cluster_gmm_em(4u, 2u, 2u, dummy, ok_w, ok_m, bad_v, wo, mo,
                                vo, NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_cluster_logreg_grad(4u, 2u, dummy, dummy, dummy, NAN, wo, NULL,
                                     NULL, NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_cluster_logreg_fit(4u, 2u, dummy, dummy, NULL, 0.0, wo, NULL,
                                    NULL, NULL) == BM_ERR_ARG);
}

static void test_cpu_kmeans_all(void)
{
    const uint32_t shapes[][3] = {{1u, 1u, 1u},    {7u, 3u, 5u},
                                  {37u, 19u, 13u}, {129u, 33u, 65u},
                                  {513u, 67u, 129u}};
    for (size_t si = 0u; si < sizeof shapes / sizeof shapes[0]; si++) {
        const uint32_t n = shapes[si][0], k = shapes[si][1], d = shapes[si][2];
        // FP32 assign + fit with 0xA5 guard canaries.
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *ci = (float *)malloc((size_t)k * d * sizeof(float));
        float *co = (float *)malloc((size_t)k * d * sizeof(float));
        double *xd = (double *)malloc((size_t)n * d * sizeof(double));
        double *cid = (double *)malloc((size_t)k * d * sizeof(double));
        double *cod = (double *)malloc((size_t)k * d * sizeof(double));
        uint8_t *l_raw = (uint8_t *)malloc(128u + (size_t)n * 4u);
        uint8_t *m_raw = (uint8_t *)malloc(128u + (size_t)n * 4u);
        memset(l_raw, 0xA5, 128u + (size_t)n * 4u);
        memset(m_raw, 0xA5, 128u + (size_t)n * 4u);
        uint32_t *lbl = (uint32_t *)(l_raw + 64u);
        float *md = (float *)(m_raw + 64u);
        uint32_t *rlbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        double *rmd = (double *)malloc((size_t)n * sizeof(double));

        make_clustered_f32(n, k, d, 1000ull + si, 0.0f, 0.4f, x, ci);
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            xd[i] = (double)x[i];
        }
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            cid[i] = (double)ci[i];
        }

        bm_cluster_kmeans_info info = {0};
        CHECK(bm_cpu_cluster_kmeans_assign(n, k, d, x, ci, lbl, md, NULL,
                                           &info) == BM_OK);
        CHECK(check_canary(l_raw, 64u));
        CHECK(check_canary(l_raw + 64u + (size_t)n * 4u, 64u));
        CHECK(check_canary(m_raw, 64u));
        CHECK(check_canary(m_raw + 64u + (size_t)n * 4u, 64u));
        double ref_in = ref_kmeans_assign_d(n, k, d, xd, cid, rlbl, rmd);
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(lbl[i] == rlbl[i]);
            double err = fabs((double)md[i] - rmd[i]);
            CHECK(err <= 1e-4 * (1.0 + rmd[i]));
        }
        CHECK(fabs(info.inertia - ref_in) <= 1e-4 * (1.0 + ref_in));

        // Multi-step Lloyd's fit (fixed 5 steps).
        bm_cluster_kmeans_params fp = {.dtype = BM_CLUSTER_F32,
                                       .max_iters = 5u,
                                       .flags = BM_CLUSTER_KM_FIXED_ITERS};
        CHECK(bm_cpu_cluster_kmeans_fit(n, k, d, x, ci, co, lbl, md, &fp,
                                        &info) == BM_OK);
        uint32_t r_it = 0u, r_emp = 0u;
        double ref_fit_in = ref_kmeans_fit_d(n, k, d, xd, cid, cod, rlbl, rmd,
                                             5u, 1e-4, 1, &r_it, &r_emp);
        CHECK(info.iters == 5u);
        CHECK(fabs(info.inertia - ref_fit_in) <= 1e-3 * (1.0 + ref_fit_in));
        // Verify exact inertia invariant against returned co & lbl.
        double direct_in = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t q = 0u; q < d; q++) {
                double df = (double)x[(size_t)i * d + q] -
                            (double)co[(size_t)lbl[i] * d + q];
                direct_in += df * df;
            }
        }
        CHECK(fabs(info.inertia - direct_in) <= 1e-4 * (1.0 + direct_in));

        // FP64 assign + fit (exact double SME2/NEON).
        make_clustered_f64(n, k, d, 2000ull + si, 0.0, 0.4, xd, cid);
        double *md64 = (double *)malloc((size_t)n * sizeof(double));
        bm_cluster_kmeans_params kp64 = {.dtype = BM_CLUSTER_F64,
                                         .max_iters = 5u,
                                         .flags = BM_CLUSTER_KM_FIXED_ITERS};
        CHECK(bm_cpu_cluster_kmeans_assign(n, k, d, xd, cid, lbl, md64, &kp64,
                                           &info) == BM_OK);
        ref_in = ref_kmeans_assign_d(n, k, d, xd, cid, rlbl, rmd);
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(lbl[i] == rlbl[i]);
            CHECK(fabs(md64[i] - rmd[i]) <= 1e-11 * (1.0 + rmd[i]));
        }
        CHECK(fabs(info.inertia - ref_in) <= 1e-11 * (1.0 + ref_in));

        double *co64 = (double *)malloc((size_t)k * d * sizeof(double));
        CHECK(bm_cpu_cluster_kmeans_fit(n, k, d, xd, cid, co64, lbl, md64,
                                        &kp64, &info) == BM_OK);
        ref_fit_in = ref_kmeans_fit_d(n, k, d, xd, cid, cod, rlbl, rmd, 5u,
                                      1e-4, 1, &r_it, &r_emp);
        CHECK(fabs(info.inertia - ref_fit_in) <= 1e-10 * (1.0 + ref_fit_in));
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            CHECK(fabs(co64[i] - cod[i]) <= 1e-10 * (1.0 + fabs(cod[i])));
        }

        free(x);
        free(ci);
        free(co);
        free(xd);
        free(cid);
        free(cod);
        free(l_raw);
        free(m_raw);
        free(rlbl);
        free(rmd);
        free(md64);
        free(co64);
    }

    // Exact lowest-index tie-breaking & exact duplicate 0.0 distance.
    {
        const uint32_t n = 64u, k = 16u, d = 32u;
        float *x = (float *)calloc((size_t)n * d, sizeof(float));
        float *c = (float *)calloc((size_t)k * d, sizeof(float));
        uint32_t *lbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        float *md = (float *)malloc((size_t)n * sizeof(float));
        // Centroids 3, 7, 11 are identical to all samples (exact 0 tie -> must
        // pick lowest index 3!). All other centroids are far away.
        for (uint32_t j = 0u; j < k; j++) {
            float v = (j == 3u || j == 7u || j == 11u) ? 2.5f : 50.0f;
            for (uint32_t q = 0u; q < d; q++) {
                c[(size_t)j * d + q] = v;
            }
        }
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            x[i] = 2.5f;
        }
        CHECK(bm_cpu_cluster_kmeans_assign(n, k, d, x, c, lbl, md, NULL,
                                           NULL) == BM_OK);
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(lbl[i] == 3u);
            CHECK(md[i] == 0.0f);
        }
        free(x);
        free(c);
        free(lbl);
        free(md);
    }

    // Large-offset catastrophic cancellation trap (1e5 + O(1) in FP32!).
    {
        const uint32_t n = 128u, k = 16u, d = 64u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *c = (float *)malloc((size_t)k * d * sizeof(float));
        double *xd = (double *)malloc((size_t)n * d * sizeof(double));
        double *cd = (double *)malloc((size_t)k * d * sizeof(double));
        uint32_t *lbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        uint32_t *rlbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        float *md = (float *)malloc((size_t)n * sizeof(float));
        double *rmd = (double *)malloc((size_t)n * sizeof(double));
        make_clustered_f32(n, k, d, 7777ull, 100000.0f, 0.3f, x, c);
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            xd[i] = (double)x[i];
        }
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            cd[i] = (double)c[i];
        }
        bm_cluster_kmeans_info info = {0};
        CHECK(bm_cpu_cluster_kmeans_assign(n, k, d, x, c, lbl, md, NULL,
                                           &info) == BM_OK);
        double ref_in = ref_kmeans_assign_d(n, k, d, xd, cd, rlbl, rmd);
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(lbl[i] == rlbl[i]);
            CHECK(fabs((double)md[i] - rmd[i]) <= 1e-4 * (1.0 + rmd[i]));
        }
        CHECK(fabs(info.inertia - ref_in) <= 1e-4 * (1.0 + ref_in));
        free(x);
        free(c);
        free(xd);
        free(cd);
        free(lbl);
        free(rlbl);
        free(md);
        free(rmd);
    }

    // Empty-cluster deterministic farthest-point recovery (2 empty clusters).
    {
        const uint32_t n = 96u, k = 6u, d = 16u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *ci = (float *)malloc((size_t)k * d * sizeof(float));
        float *co = (float *)malloc((size_t)k * d * sizeof(float));
        double *xd = (double *)malloc((size_t)n * d * sizeof(double));
        double *cid = (double *)malloc((size_t)k * d * sizeof(double));
        double *cod = (double *)malloc((size_t)k * d * sizeof(double));
        uint32_t *lbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        uint32_t *rlbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        float *md = (float *)malloc((size_t)n * sizeof(float));
        double *rmd = (double *)malloc((size_t)n * sizeof(double));
        make_clustered_f32(n, 4u, d, 8888ull, 0.0f, 0.5f, x, ci);
        // Place clusters 4 and 5 far away so both are empty on iter 0!
        for (uint32_t q = 0u; q < d; q++) {
            ci[4u * d + q] = 5000.0f;
            ci[5u * d + q] = -5000.0f;
        }
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            xd[i] = (double)x[i];
        }
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            cid[i] = (double)ci[i];
        }
        bm_cluster_kmeans_params fp = {.max_iters = 3u,
                                       .flags = BM_CLUSTER_KM_FIXED_ITERS};
        bm_cluster_kmeans_info info = {0};
        CHECK(bm_cpu_cluster_kmeans_fit(n, k, d, x, ci, co, lbl, md, &fp,
                                        &info) == BM_OK);
        uint32_t r_it = 0u, r_emp = 0u;
        double ref_in = ref_kmeans_fit_d(n, k, d, xd, cid, cod, rlbl, rmd, 3u,
                                         1e-4, 1, &r_it, &r_emp);
        CHECK(info.empty_recovered >= 2u);
        CHECK(info.empty_recovered == r_emp);
        CHECK(fabs(info.inertia - ref_in) <= 1e-4 * (1.0 + ref_in));
        free(x);
        free(ci);
        free(co);
        free(xd);
        free(cid);
        free(cod);
        free(lbl);
        free(rlbl);
        free(md);
        free(rmd);
    }

    // K-Means++ determinism, greedy trials, and strict inertia monotonicity.
    {
        const uint32_t n = 257u, d = 19u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        make_clustered_f32(n, 16u, d, 31415ull, 0.0f, 0.6f, x, NULL);
        float *c1 = (float *)malloc(16u * d * sizeof(float));
        float *c2 = (float *)malloc(16u * d * sizeof(float));
        uint32_t idx1[16], idx2[16];
        bm_cluster_kmeans_pp_params pp = {.seed = 42ull, .n_local_trials = 1u};
        bm_cluster_kmeans_info i1 = {0}, i2 = {0};
        CHECK(bm_cpu_cluster_kmeans_pp(n, 16u, d, x, c1, idx1, &pp, &i1) ==
              BM_OK);
        CHECK(bm_cpu_cluster_kmeans_pp(n, 16u, d, x, c2, idx2, &pp, &i2) ==
              BM_OK);
        CHECK(memcmp(idx1, idx2, sizeof idx1) == 0);
        CHECK(memcmp(c1, c2, 16u * d * sizeof(float)) == 0);

        // Monotonicity across increasing K = 1..12 with identical seed & 1 trial.
        double prev_in = INFINITY;
        for (uint32_t kk = 1u; kk <= 12u; kk++) {
            bm_cluster_kmeans_info ik = {0};
            CHECK(bm_cpu_cluster_kmeans_pp(n, kk, d, x, c1, idx1, &pp, &ik) ==
                  BM_OK);
            CHECK(ik.inertia <= prev_in + 1e-6);
            prev_in = ik.inertia;
        }
        // Greedy n_local_trials = 4.
        pp.n_local_trials = 4u;
        CHECK(bm_cpu_cluster_kmeans_pp(n, 12u, d, x, c1, idx1, &pp, &i1) ==
              BM_OK);
        CHECK(i1.inertia > 0.0 && isfinite(i1.inertia));
        free(x);
        free(c1);
        free(c2);
    }
}

static void test_cpu_gmm_all(void)
{
    const uint32_t shapes[][3] = {
        {13u, 3u, 5u}, {129u, 17u, 19u}, {513u, 64u, 32u}};
    for (size_t si = 0u; si < sizeof shapes / sizeof shapes[0]; si++) {
        const uint32_t n = shapes[si][0], k = shapes[si][1], d = shapes[si][2];
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *wi = (float *)malloc((size_t)k * sizeof(float));
        float *mi = (float *)malloc((size_t)k * d * sizeof(float));
        float *vi = (float *)malloc((size_t)k * d * sizeof(float));
        float *wo = (float *)malloc((size_t)k * sizeof(float));
        float *mo = (float *)malloc((size_t)k * d * sizeof(float));
        float *vo = (float *)malloc((size_t)k * d * sizeof(float));
        double *xd = (double *)malloc((size_t)n * d * sizeof(double));
        double *wid = (double *)malloc((size_t)k * sizeof(double));
        double *mid = (double *)malloc((size_t)k * d * sizeof(double));
        double *vid = (double *)malloc((size_t)k * d * sizeof(double));
        double *wod = (double *)malloc((size_t)k * sizeof(double));
        double *mod = (double *)malloc((size_t)k * d * sizeof(double));
        double *vod = (double *)malloc((size_t)k * d * sizeof(double));

        make_clustered_f32(n, k, d, 5000ull + si, 0.0f, 0.8f, x, mi);
        for (uint32_t c = 0u; c < k; c++) {
            wi[c] = 1.0f / (float)k;
            wid[c] = (double)wi[c];
        }
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            vi[i] = 1.2f;
            vid[i] = (double)vi[i];
            mid[i] = (double)mi[i];
        }
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            xd[i] = (double)x[i];
        }

        bm_cluster_gmm_params gp = {.dtype = BM_CLUSTER_F32,
                                    .max_iters = 1u,
                                    .reg_covar = 1e-5,
                                    .flags = BM_CLUSTER_GMM_FIXED_ITERS};
        bm_cluster_gmm_info gi = {0};
        CHECK(bm_cpu_cluster_gmm_em(n, k, d, x, wi, mi, vi, wo, mo, vo, &gp,
                                    &gi) == BM_OK);
        double ref_ll = ref_gmm_em_d(n, k, d, xd, wid, mid, vid, wod, mod, vod,
                                     1u, 1e-5, 1e-4, 1);
        CHECK(fabs(gi.log_likelihood - ref_ll) <=
              5e-4 * (1.0 + fabs(ref_ll)));
        double wsum = 0.0;
        for (uint32_t c = 0u; c < k; c++) {
            wsum += (double)wo[c];
            CHECK(fabs((double)wo[c] - wod[c]) <= 1e-4);
        }
        CHECK(fabs(wsum - 1.0) <= 1e-5);
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            CHECK(vo[i] >= 1e-5f - 1e-7f);
            CHECK(fabs((double)mo[i] - mod[i]) <=
                  2e-3 * (1.0 + fabs(mod[i])));
            CHECK(fabs((double)vo[i] - vod[i]) <=
                  2e-3 * (1.0 + fabs(vod[i])));
        }

        // Verify monotonic EM log-likelihood increase over 4 successive steps!
        double prev_ll = -INFINITY;
        for (int step = 0; step < 4; step++) {
            bm_cluster_gmm_info si_info = {0};
            CHECK(bm_cpu_cluster_gmm_em(n, k, d, x, wo, mo, vo, wo, mo, vo, &gp,
                                        &si_info) == BM_OK);
            CHECK(si_info.log_likelihood >=
                  prev_ll - 1e-3 * (1.0 + fabs(prev_ll)));
            prev_ll = si_info.log_likelihood;
        }

        // FP64 exact check.
        bm_cluster_gmm_params gp64 = {.dtype = BM_CLUSTER_F64,
                                      .max_iters = 2u,
                                      .reg_covar = 1e-5,
                                      .flags = BM_CLUSTER_GMM_FIXED_ITERS};
        double *wo64 = (double *)malloc((size_t)k * sizeof(double));
        double *mo64 = (double *)malloc((size_t)k * d * sizeof(double));
        double *vo64 = (double *)malloc((size_t)k * d * sizeof(double));
        CHECK(bm_cpu_cluster_gmm_em(n, k, d, xd, wid, mid, vid, wo64, mo64,
                                    vo64, &gp64, &gi) == BM_OK);
        double ref_ll2 = ref_gmm_em_d(n, k, d, xd, wid, mid, vid, wod, mod, vod,
                                      2u, 1e-5, 1e-4, 1);
        CHECK(fabs(gi.log_likelihood - ref_ll2) <=
              1e-10 * (1.0 + fabs(ref_ll2)));
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            CHECK(fabs(mo64[i] - mod[i]) <= 1e-10 * (1.0 + fabs(mod[i])));
            CHECK(fabs(vo64[i] - vod[i]) <= 1e-10 * (1.0 + fabs(vod[i])));
        }

        free(x);
        free(wi);
        free(mi);
        free(vi);
        free(wo);
        free(mo);
        free(vo);
        free(xd);
        free(wid);
        free(mid);
        free(vid);
        free(wod);
        free(mod);
        free(vod);
        free(wo64);
        free(mo64);
        free(vo64);
    }

    // Extreme component separation direct-fallback cancellation test.
    {
        const uint32_t n = 64u, k = 8u, d = 16u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *wi = (float *)malloc((size_t)k * sizeof(float));
        float *mi = (float *)malloc((size_t)k * d * sizeof(float));
        float *vi = (float *)malloc((size_t)k * d * sizeof(float));
        float *wo = (float *)malloc((size_t)k * sizeof(float));
        float *mo = (float *)malloc((size_t)k * d * sizeof(float));
        float *vo = (float *)malloc((size_t)k * d * sizeof(float));
        double *xd = (double *)malloc((size_t)n * d * sizeof(double));
        double *wid = (double *)malloc((size_t)k * sizeof(double));
        double *mid = (double *)malloc((size_t)k * d * sizeof(double));
        double *vid = (double *)malloc((size_t)k * d * sizeof(double));
        double *wod = (double *)malloc((size_t)k * sizeof(double));
        double *mod = (double *)malloc((size_t)k * d * sizeof(double));
        double *vod = (double *)malloc((size_t)k * d * sizeof(double));
        uint64_t s = 9191ull;
        for (uint32_t c = 0u; c < k; c++) {
            wi[c] = 1.0f / (float)k;
            wid[c] = (double)wi[c];
            float base_c = (c & 1u) ? 1000.0f : -1000.0f;
            for (uint32_t q = 0u; q < d; q++) {
                mi[(size_t)c * d + q] = base_c + (float)(0.5 * rng_normal(&s));
                vi[(size_t)c * d + q] = 1.0f;
                mid[(size_t)c * d + q] = (double)mi[(size_t)c * d + q];
                vid[(size_t)c * d + q] = 1.0;
            }
        }
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t c = i % k;
            for (uint32_t q = 0u; q < d; q++) {
                x[(size_t)i * d + q] =
                    mi[(size_t)c * d + q] + (float)(0.3 * rng_normal(&s));
                xd[(size_t)i * d + q] = (double)x[(size_t)i * d + q];
            }
        }
        bm_cluster_gmm_params gp = {.max_iters = 1u,
                                    .flags = BM_CLUSTER_GMM_FIXED_ITERS};
        bm_cluster_gmm_info gi = {0};
        CHECK(bm_cpu_cluster_gmm_em(n, k, d, x, wi, mi, vi, wo, mo, vo, &gp,
                                    &gi) == BM_OK);
        double rll = ref_gmm_em_d(n, k, d, xd, wid, mid, vid, wod, mod, vod, 1u,
                                  1e-6, 1e-4, 1);
        CHECK(isfinite(gi.log_likelihood));
        CHECK(fabs(gi.log_likelihood - rll) <= 1e-3 * (1.0 + fabs(rll)));
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            CHECK(fabs((double)vo[i] - vod[i]) <= 1e-3 * (1.0 + fabs(vod[i])));
        }
        free(x);
        free(wi);
        free(mi);
        free(vi);
        free(wo);
        free(mo);
        free(vo);
        free(xd);
        free(wid);
        free(mid);
        free(vid);
        free(wod);
        free(mod);
        free(vod);
    }
}

static void test_cpu_logreg_all(void)
{
    const uint32_t n = 257u, d = 37u;
    float *xf = (float *)malloc((size_t)n * d * sizeof(float));
    float *yf = (float *)malloc((size_t)n * sizeof(float));
    float *wf = (float *)malloc((size_t)d * sizeof(float));
    float *gwf = (float *)malloc((size_t)d * sizeof(float));
    double *xd = (double *)malloc((size_t)n * d * sizeof(double));
    double *yd = (double *)malloc((size_t)n * sizeof(double));
    double *wd = (double *)malloc((size_t)d * sizeof(double));
    double *gwd = (double *)malloc((size_t)d * sizeof(double));
    double *rgw = (double *)malloc((size_t)d * sizeof(double));

    uint64_t s = 424242ull;
    double *wtrue = (double *)malloc((size_t)d * sizeof(double));
    for (uint32_t q = 0u; q < d; q++) {
        wtrue[q] = 0.5 * rng_normal(&s);
        wf[q] = (float)(0.3 * rng_normal(&s));
        wd[q] = (double)wf[q];
    }
    for (uint32_t i = 0u; i < n; i++) {
        double z = 0.2;
        for (uint32_t q = 0u; q < d; q++) {
            float v = (float)(0.6 * rng_normal(&s));
            xf[(size_t)i * d + q] = v;
            xd[(size_t)i * d + q] = (double)v;
            z += (double)v * wtrue[q];
        }
        yf[i] = (z >= 0.0) ? 1.0f : 0.0f;
        yd[i] = (double)yf[i];
    }

    bm_cluster_logreg_params lp32 = {.dtype = BM_CLUSTER_F32, .lambda = 0.05};
    double gb32 = 0.0, l32 = 0.0, rgb = 0.0;
    CHECK(bm_cpu_cluster_logreg_grad(n, d, xf, yf, wf, 0.25, gwf, &gb32, &l32,
                                     &lp32, NULL) == BM_OK);
    double rl = ref_logreg_grad_d(n, d, xd, yd, wd, 0.25, 0.05, 0, rgw, &rgb);
    CHECK(fabs(l32 - rl) <= 1e-5 * (1.0 + fabs(rl)));
    CHECK(fabs(gb32 - rgb) <= 1e-5);
    for (uint32_t q = 0u; q < d; q++) {
        CHECK(fabs((double)gwf[q] - rgw[q]) <= 1e-5 * (1.0 + fabs(rgw[q])));
    }

    // Central finite-difference gradient check to 1e-5 (FP64 & FP32).
    bm_cluster_logreg_params lp64 = {.dtype = BM_CLUSTER_F64, .lambda = 0.05};
    double gb64 = 0.0, l64 = 0.0;
    CHECK(bm_cpu_cluster_logreg_grad(n, d, xd, yd, wd, 0.25, gwd, &gb64, &l64,
                                     &lp64, NULL) == BM_OK);
    const double eps = 1e-6;
    for (uint32_t q = 0u; q < d; q++) {
        double orig = wd[q];
        double lp_v = 0.0, lm_v = 0.0;
        wd[q] = orig + eps;
        CHECK(bm_cpu_cluster_logreg_grad(n, d, xd, yd, wd, 0.25, rgw, NULL,
                                         &lp_v, &lp64, NULL) == BM_OK);
        wd[q] = orig - eps;
        CHECK(bm_cpu_cluster_logreg_grad(n, d, xd, yd, wd, 0.25, rgw, NULL,
                                         &lm_v, &lp64, NULL) == BM_OK);
        wd[q] = orig;
        double fd = (lp_v - lm_v) / (2.0 * eps);
        CHECK(fabs(gwd[q] - fd) <= 1e-7);
        CHECK(fabs((double)gwf[q] - fd) <= 1e-5);
    }
    {
        double lp_v = 0.0, lm_v = 0.0;
        CHECK(bm_cpu_cluster_logreg_grad(n, d, xd, yd, wd, 0.25 + eps, rgw,
                                         NULL, &lp_v, &lp64, NULL) == BM_OK);
        CHECK(bm_cpu_cluster_logreg_grad(n, d, xd, yd, wd, 0.25 - eps, rgw,
                                         NULL, &lm_v, &lp64, NULL) == BM_OK);
        double fd_b = (lp_v - lm_v) / (2.0 * eps);
        CHECK(fabs(gb64 - fd_b) <= 1e-7);
        CHECK(fabs(gb32 - fd_b) <= 1e-5);
    }

    // Extreme-logit softplus overflow safety (z ~ +-200).
    for (uint32_t q = 0u; q < d; q++) {
        wf[q] = 100.0f;
        wd[q] = 100.0;
    }
    CHECK(bm_cpu_cluster_logreg_grad(n, d, xf, yf, wf, 50.0, gwf, &gb32, &l32,
                                     &lp32, NULL) == BM_OK);
    CHECK(isfinite(l32) && isfinite(gb32));
    for (uint32_t q = 0u; q < d; q++) {
        CHECK(isfinite(gwf[q]));
    }

    // L-BFGS fit convergence (FP32 and FP64).
    bm_cluster_logreg_params fit_p = {
        .dtype = BM_CLUSTER_F32, .lambda = 0.05, .tol = 1e-4, .max_iters = 60u};
    double b_out = 0.0;
    bm_cluster_logreg_info finfo = {0};
    CHECK(bm_cpu_cluster_logreg_fit(n, d, xf, yf, NULL, 0.0, wf, &b_out, &fit_p,
                                    &finfo) == BM_OK);
    CHECK(finfo.converged == 1);
    CHECK(finfo.grad_norm_inf <= 1e-4);
    CHECK(finfo.loss < 0.693147);

    fit_p.dtype = BM_CLUSTER_F64;
    fit_p.tol = 1e-8;
    CHECK(bm_cpu_cluster_logreg_fit(n, d, xd, yd, NULL, 0.0, wd, &b_out, &fit_p,
                                    &finfo) == BM_OK);
    CHECK(finfo.converged == 1);
    CHECK(finfo.grad_norm_inf <= 1e-8);

    free(xf);
    free(yf);
    free(wf);
    free(gwf);
    free(xd);
    free(yd);
    free(wd);
    free(gwd);
    free(rgw);
    free(wtrue);
}

// 4-thread CPU concurrency stress for TSan.
typedef struct cpu_stress_arg {
    uint32_t tid;
    int ok;
} cpu_stress_arg;

static void *cpu_stress_fn(void *vp)
{
    cpu_stress_arg *a = (cpu_stress_arg *)vp;
    const uint32_t n = 128u, k = 16u, d = 32u;
    float *x = (float *)malloc((size_t)n * d * sizeof(float));
    float *ci = (float *)malloc((size_t)k * d * sizeof(float));
    float *co = (float *)malloc((size_t)k * d * sizeof(float));
    uint32_t *lbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    float *wi = (float *)malloc((size_t)k * sizeof(float));
    float *vi = (float *)malloc((size_t)k * d * sizeof(float));
    float *wo = (float *)malloc((size_t)k * sizeof(float));
    float *mo = (float *)malloc((size_t)k * d * sizeof(float));
    float *vo = (float *)malloc((size_t)k * d * sizeof(float));
    float *y = (float *)malloc((size_t)n * sizeof(float));
    float *w = (float *)calloc(d, sizeof(float));
    float *gw = (float *)malloc((size_t)d * sizeof(float));
    make_clustered_f32(n, k, d, 100ull + a->tid, 0.0f, 0.5f, x, ci);
    for (uint32_t c = 0u; c < k; c++) {
        wi[c] = 1.0f / (float)k;
    }
    for (size_t i = 0u; i < (size_t)k * d; i++) {
        vi[i] = 1.0f;
    }
    for (uint32_t i = 0u; i < n; i++) {
        y[i] = (float)(i & 1u);
    }

    bm_cluster_kmeans_params kp = {.max_iters = 2u, .threads = 2u};
    bm_cluster_gmm_params gp = {.max_iters = 2u, .threads = 2u};
    bm_cluster_logreg_params lp = {.lambda = 0.01, .threads = 2u};
    bm_cluster_kmeans_pp_params pp = {.seed = 7ull + a->tid, .threads = 2u};

    int ok = 1;
    for (int rep = 0; rep < 3; rep++) {
        if (bm_cpu_cluster_kmeans_assign(n, k, d, x, ci, lbl, NULL, &kp,
                                         NULL) != BM_OK) {
            ok = 0;
        }
        if (bm_cpu_cluster_kmeans_fit(n, k, d, x, ci, co, lbl, NULL, &kp,
                                      NULL) != BM_OK) {
            ok = 0;
        }
        if (bm_cpu_cluster_kmeans_pp(n, k, d, x, co, NULL, &pp, NULL) !=
            BM_OK) {
            ok = 0;
        }
        if (bm_cpu_cluster_gmm_em(n, k, d, x, wi, ci, vi, wo, mo, vo, &gp,
                                  NULL) != BM_OK) {
            ok = 0;
        }
        if (bm_cpu_cluster_logreg_grad(n, d, x, y, w, 0.0, gw, NULL, NULL, &lp,
                                       NULL) != BM_OK) {
            ok = 0;
        }
    }
    a->ok = ok;
    free(x);
    free(ci);
    free(co);
    free(lbl);
    free(wi);
    free(vi);
    free(wo);
    free(mo);
    free(vo);
    free(y);
    free(w);
    free(gw);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_stress_arg args[4];
    for (uint32_t t = 0u; t < 4u; t++) {
        args[t].tid = t;
        args[t].ok = 0;
        CHECK(pthread_create(&th[t], NULL, cpu_stress_fn, &args[t]) == 0);
    }
    for (uint32_t t = 0u; t < 4u; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].ok == 1);
    }
}


// ---------------------------------------------------------------------------
// Metal Hardware Test Helpers
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, const void *src,
                                     size_t bytes)
{
    size_t sz = bytes > 0u ? bytes : 16u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModeShared];
    if (b != nil && src != NULL && bytes > 0u) {
        memcpy(b.contents, src, bytes);
    }
    return b;
}

static id<MTLBuffer> make_private_buf(id<MTLDevice> dev,
                                      id<MTLCommandQueue> queue,
                                      const void *src, size_t bytes)
{
    size_t sz = bytes > 0u ? bytes : 16u;
    id<MTLBuffer> pb = [dev newBufferWithLength:sz
                                        options:MTLResourceStorageModePrivate];
    if (pb == nil) {
        return nil;
    }
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> sb = make_shared_buf(dev, src, bytes);
        id<MTLCommandBuffer> cb = [queue commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:sb
                 sourceOffset:0u
                     toBuffer:pb
            destinationOffset:0u
                         size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return pb;
}

static void readback_private(id<MTLDevice> dev, id<MTLCommandQueue> queue,
                             id<MTLBuffer> pb, void *dst, size_t bytes)
{
    id<MTLBuffer> sb = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pb
             sourceOffset:0u
                 toBuffer:sb
        destinationOffset:0u
                     size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, sb.contents, bytes);
}

static void test_hw_lifecycle(id<MTLDevice> dev, id<MTLCommandQueue> queue)
{
    char msg[256];
    bm_gpu_cluster *ctx = NULL;
    CHECK(bm_gpu_cluster_create(NULL, NULL, BM_CLUSTER_AUTO, NULL, msg,
                                sizeof msg) == BM_ERR_ARG);
    CHECK(bm_gpu_cluster_create(NULL, NULL, (bm_cluster_mode)99, &ctx, msg,
                                sizeof msg) == BM_ERR_ARG);
    CHECK(ctx == NULL);

    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_GPU, &ctx, msg,
                                sizeof msg) == BM_OK);
    CHECK(ctx != NULL);

    CHECK(bm_gpu_cluster_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_cluster_set_split(ctx, NAN) == BM_ERR_ARG);
    CHECK(bm_gpu_cluster_set_split(ctx, INFINITY) == BM_ERR_ARG);
    CHECK(bm_gpu_cluster_set_split(ctx, 1.01f) == BM_ERR_ARG);
    CHECK(bm_gpu_cluster_set_split(ctx, 0.01f) == BM_OK);
    CHECK(bm_gpu_cluster_set_split(ctx, 0.99f) == BM_OK);
    CHECK(bm_gpu_cluster_set_split(ctx, 1.0f) == BM_OK);
    CHECK(bm_gpu_cluster_set_split(ctx, 0.0f) == BM_OK);

    // FP64 unsupported on GPU and _encode.
    id<MTLBuffer> bx = make_shared_buf(dev, NULL, 256u);
    id<MTLBuffer> bc = make_shared_buf(dev, NULL, 256u);
    id<MTLBuffer> bl = make_shared_buf(dev, NULL, 256u);
    bm_cluster_kmeans_params kp64 = {.dtype = BM_CLUSTER_F64};
    CHECK(bm_gpu_cluster_kmeans_assign(ctx, 4u, 2u, 4u, (__bridge void *)bx,
                                       (__bridge void *)bc, (__bridge void *)bl,
                                       NULL, &kp64,
                                       NULL) == BM_ERR_UNSUPPORTED);

    // Undersized buffer & unaligned offset & illegal overlap checks.
    id<MTLBuffer> tiny = make_shared_buf(dev, NULL, 8u);
    CHECK(bm_gpu_cluster_kmeans_assign(ctx, 16u, 4u, 8u, (__bridge void *)tiny,
                                       (__bridge void *)bc, (__bridge void *)bl,
                                       NULL, NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_cluster_kmeans_assign(ctx, 4u, 2u, 4u, (__bridge void *)bx,
                                       (__bridge void *)bc, (__bridge void *)bx,
                                       NULL, NULL, NULL) == BM_ERR_ARG);
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    CHECK(bm_gpu_cluster_kmeans_assign_encode(
              ctx, (__bridge void *)cb, 4u, 2u, 4u, (__bridge void *)bx, 2u,
              (__bridge void *)bc, 0u, (__bridge void *)bl, 0u, NULL, 0u,
              NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_cluster_kmeans_assign_encode(
              ctx, (__bridge void *)cb, 4u, 2u, 4u, (__bridge void *)bx, 0u,
              (__bridge void *)bc, 0u, (__bridge void *)bl, 0u, NULL, 0u,
              &kp64) == BM_ERR_UNSUPPORTED);

    bm_gpu_cluster_free(ctx);
    bm_gpu_cluster_free(NULL);
}

static void test_hw_modes_and_tiers(id<MTLDevice> dev,
                                    id<MTLCommandQueue> queue)
{
    bm_cluster_mode modes[4] = {BM_CLUSTER_GPU, BM_CLUSTER_CPU,
                                BM_CLUSTER_HETERO, BM_CLUSTER_AUTO};
    bm_gpu_cluster *ctxs[4] = {NULL, NULL, NULL, NULL};
    char msg[256];
    for (int m = 0; m < 4; m++) {
        CHECK(bm_gpu_cluster_create((__bridge void *)dev,
                                    (__bridge void *)queue, modes[m], &ctxs[m],
                                    msg, sizeof msg) == BM_OK);
    }

    // 1. K-Means assign & fit across odd/multi-tile shapes.
    const uint32_t km_shapes[][3] = {
        {13u, 3u, 5u}, {131u, 33u, 37u}, {257u, 67u, 65u}, {513u, 131u, 129u}};
    for (size_t si = 0u; si < sizeof km_shapes / sizeof km_shapes[0]; si++) {
        const uint32_t n = km_shapes[si][0], k = km_shapes[si][1],
                       d = km_shapes[si][2];
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *ci = (float *)malloc((size_t)k * d * sizeof(float));
        double *xd = (double *)malloc((size_t)n * d * sizeof(double));
        double *cid = (double *)malloc((size_t)k * d * sizeof(double));
        double *cod = (double *)malloc((size_t)k * d * sizeof(double));
        uint32_t *rlbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        double *rmd = (double *)malloc((size_t)n * sizeof(double));
        make_clustered_f32(n, k, d, 11000ull + si, 0.0f, 0.4f, x, ci);
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            xd[i] = (double)x[i];
        }
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            cid[i] = (double)ci[i];
        }
        double ref_a_in = ref_kmeans_assign_d(n, k, d, xd, cid, rlbl, rmd);
        uint32_t r_it = 0u, r_emp = 0u;
        uint32_t *flbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        double *fmd = (double *)malloc((size_t)n * sizeof(double));
        double ref_f_in = ref_kmeans_fit_d(n, k, d, xd, cid, cod, flbl, fmd, 4u,
                                           1e-4, 1, &r_it, &r_emp);

        id<MTLBuffer> bx = make_shared_buf(dev, x, (size_t)n * d * 4u);
        id<MTLBuffer> bci = make_shared_buf(dev, ci, (size_t)k * d * 4u);
        id<MTLBuffer> bco = make_shared_buf(dev, NULL, (size_t)k * d * 4u);
        id<MTLBuffer> bl = make_shared_buf(dev, NULL, (size_t)n * 4u);
        id<MTLBuffer> bm = make_shared_buf(dev, NULL, (size_t)n * 4u);

        bm_cluster_kmeans_params fp = {.max_iters = 4u,
                                       .flags = BM_CLUSTER_KM_FIXED_ITERS};
        for (int m = 0; m < 4; m++) {
            bm_cluster_kmeans_info ai = {0}, fi = {0};
            CHECK(bm_gpu_cluster_kmeans_assign(
                      ctxs[m], n, k, d, (__bridge void *)bx,
                      (__bridge void *)bci, (__bridge void *)bl,
                      (__bridge void *)bm, NULL, &ai) == BM_OK);
            const uint32_t *gl = (const uint32_t *)bl.contents;
            const float *gm = (const float *)bm.contents;
            for (uint32_t i = 0u; i < n; i++) {
                CHECK(gl[i] == rlbl[i]);
                CHECK(fabs((double)gm[i] - rmd[i]) <= 5e-4 * (1.0 + rmd[i]));
            }
            CHECK(fabs(ai.inertia - ref_a_in) <= 5e-4 * (1.0 + ref_a_in));

            CHECK(bm_gpu_cluster_kmeans_fit(
                      ctxs[m], n, k, d, (__bridge void *)bx,
                      (__bridge void *)bci, (__bridge void *)bco,
                      (__bridge void *)bl, (__bridge void *)bm, &fp,
                      &fi) == BM_OK);
            CHECK(fi.iters == 4u);
            CHECK(fabs(fi.inertia - ref_f_in) <= 2e-3 * (1.0 + ref_f_in));
        }

        free(x);
        free(ci);
        free(xd);
        free(cid);
        free(cod);
        free(rlbl);
        free(rmd);
        free(flbl);
        free(fmd);
    }

    // 2. GPU large-offset 1e5 cancellation trap, exact ties, & 2 empty clusters.
    {
        const uint32_t n = 128u, k = 16u, d = 64u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *c = (float *)malloc((size_t)k * d * sizeof(float));
        double *xd = (double *)malloc((size_t)n * d * sizeof(double));
        double *cd = (double *)malloc((size_t)k * d * sizeof(double));
        uint32_t *rlbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        double *rmd = (double *)malloc((size_t)n * sizeof(double));
        make_clustered_f32(n, k, d, 12345ull, 100000.0f, 0.3f, x, c);
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            xd[i] = (double)x[i];
        }
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            cd[i] = (double)c[i];
        }
        double ref_in = ref_kmeans_assign_d(n, k, d, xd, cd, rlbl, rmd);
        id<MTLBuffer> bx = make_shared_buf(dev, x, (size_t)n * d * 4u);
        id<MTLBuffer> bc = make_shared_buf(dev, c, (size_t)k * d * 4u);
        id<MTLBuffer> bl = make_shared_buf(dev, NULL, (size_t)n * 4u);
        id<MTLBuffer> bm = make_shared_buf(dev, NULL, (size_t)n * 4u);
        bm_cluster_kmeans_info info = {0};
        CHECK(bm_gpu_cluster_kmeans_assign(
                  ctxs[0], n, k, d, (__bridge void *)bx, (__bridge void *)bc,
                  (__bridge void *)bl, (__bridge void *)bm, NULL,
                  &info) == BM_OK);
        const uint32_t *gl = (const uint32_t *)bl.contents;
        const float *gm = (const float *)bm.contents;
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(gl[i] == rlbl[i]);
            CHECK(fabs((double)gm[i] - rmd[i]) <= 5e-4 * (1.0 + rmd[i]));
        }
        CHECK(fabs(info.inertia - ref_in) <= 5e-4 * (1.0 + ref_in));

        // Exact tie-breaking on GPU (centroids 2, 5, 9 equal all x -> pick 2).
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            x[i] = 1.75f;
        }
        for (uint32_t j = 0u; j < k; j++) {
            float v = (j == 2u || j == 5u || j == 9u) ? 1.75f : -40.0f;
            for (uint32_t q = 0u; q < d; q++) {
                c[(size_t)j * d + q] = v;
            }
        }
        memcpy(bx.contents, x, (size_t)n * d * 4u);
        memcpy(bc.contents, c, (size_t)k * d * 4u);
        CHECK(bm_gpu_cluster_kmeans_assign(
                  ctxs[0], n, k, d, (__bridge void *)bx, (__bridge void *)bc,
                  (__bridge void *)bl, (__bridge void *)bm, NULL,
                  NULL) == BM_OK);
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(gl[i] == 2u);
            CHECK(gm[i] == 0.0f);
        }

        // 2-empty-cluster deterministic recovery on GPU & HETERO.
        make_clustered_f32(n, 4u, d, 8889ull, 0.0f, 0.5f, x, c);
        for (uint32_t j = 4u; j < 6u; j++) {
            for (uint32_t q = 0u; q < d; q++) {
                c[(size_t)j * d + q] = (j == 4u) ? 5000.0f : -5000.0f;
            }
        }
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            xd[i] = (double)x[i];
        }
        for (size_t i = 0u; i < 6u * d; i++) {
            cd[i] = (double)c[i];
        }
        double *cod = (double *)malloc(6u * d * sizeof(double));
        uint32_t r_it = 0u, r_emp = 0u;
        double ref_e_in = ref_kmeans_fit_d(n, 6u, d, xd, cd, cod, rlbl, rmd, 3u,
                                           1e-4, 1, &r_it, &r_emp);
        memcpy(bx.contents, x, (size_t)n * d * 4u);
        memcpy(bc.contents, c, 6u * d * 4u);
        id<MTLBuffer> bco = make_shared_buf(dev, NULL, 6u * d * 4u);
        bm_cluster_kmeans_params ep = {.max_iters = 3u,
                                       .flags = BM_CLUSTER_KM_FIXED_ITERS};
        for (int m = 0; m < 4; m++) {
            bm_cluster_kmeans_info ei = {0};
            CHECK(bm_gpu_cluster_kmeans_fit(
                      ctxs[m], n, 6u, d, (__bridge void *)bx,
                      (__bridge void *)bc, (__bridge void *)bco,
                      (__bridge void *)bl, (__bridge void *)bm, &ep,
                      &ei) == BM_OK);
            CHECK(ei.empty_recovered == r_emp);
            CHECK(fabs(ei.inertia - ref_e_in) <= 1e-3 * (1.0 + ref_e_in));
        }

        // K-Means++ on GPU and HETERO (deterministic & greedy n_local_trials = 4,
        // exercising np < np_all scratch sizing under HETERO).
        id<MTLBuffer> bidx1 = make_shared_buf(dev, NULL, 12u * 4u);
        id<MTLBuffer> bidx2 = make_shared_buf(dev, NULL, 12u * 4u);
        id<MTLBuffer> bc1 = make_shared_buf(dev, NULL, 12u * d * 4u);
        id<MTLBuffer> bc2 = make_shared_buf(dev, NULL, 12u * d * 4u);
        bm_cluster_kmeans_pp_params pp = {.seed = 77ull, .n_local_trials = 4u};
        bm_cluster_kmeans_info pi1 = {0}, pi2 = {0};
        CHECK(bm_gpu_cluster_kmeans_pp(ctxs[0], n, 12u, d, (__bridge void *)bx,
                                       (__bridge void *)bc1,
                                       (__bridge void *)bidx1, &pp,
                                       &pi1) == BM_OK);
        CHECK(bm_gpu_cluster_kmeans_pp(ctxs[0], n, 12u, d, (__bridge void *)bx,
                                       (__bridge void *)bc2,
                                       (__bridge void *)bidx2, &pp,
                                       &pi2) == BM_OK);
        CHECK(memcmp(bidx1.contents, bidx2.contents, 12u * 4u) == 0);
        CHECK(fabs(pi1.inertia - pi2.inertia) <= 1e-5 * (1.0 + pi1.inertia));

        bm_cluster_kmeans_info pih = {0};
        CHECK(bm_gpu_cluster_kmeans_pp(ctxs[2], n, 12u, d, (__bridge void *)bx,
                                       (__bridge void *)bc2,
                                       (__bridge void *)bidx2, &pp,
                                       &pih) == BM_OK);
        CHECK(memcmp(bidx1.contents, bidx2.contents, 12u * 4u) == 0);
        CHECK(fabs(pi1.inertia - pih.inertia) <= 1e-4 * (1.0 + pi1.inertia));

        // Large-KD GPU kmeans_fit regression: n_parts = 2 < final inertia
        // reduction partitions use_rp = 3 (CSC_PRIV_5 must size to max).
        {
            const uint32_t bn = 6144u, bk = 2048u, bd = 1024u;
            id<MTLBuffer> bbx =
                make_shared_buf(dev, NULL, (size_t)bn * bd * sizeof(float));
            id<MTLBuffer> bbc =
                make_shared_buf(dev, NULL, (size_t)bk * bd * sizeof(float));
            id<MTLBuffer> bbco =
                make_shared_buf(dev, NULL, (size_t)bk * bd * sizeof(float));
            id<MTLBuffer> bbl =
                make_shared_buf(dev, NULL, (size_t)bn * sizeof(uint32_t));
            float *pxf = (float *)bbx.contents;
            float *pcf = (float *)bbc.contents;
            for (uint32_t i = 0u; i < bn; i++) {
                float base_v = (float)(i & 31u) * 0.5f;
                for (uint32_t q = 0u; q < bd; q++) {
                    pxf[(size_t)i * bd + q] =
                        base_v + (float)((i + q) & 7u) * 0.01f;
                }
            }
            for (uint32_t j = 0u; j < bk; j++) {
                float base_v = (float)(j & 31u) * 0.5f;
                for (uint32_t q = 0u; q < bd; q++) {
                    pcf[(size_t)j * bd + q] =
                        base_v + (float)((j * 3u + q) & 7u) * 0.01f;
                }
            }
            bm_cluster_kmeans_params bp = {.max_iters = 1u,
                                           .flags = BM_CLUSTER_KM_FIXED_ITERS};
            bm_cluster_kmeans_info bi = {0};
            CHECK(bm_gpu_cluster_kmeans_fit(
                      ctxs[0], bn, bk, bd, (__bridge void *)bbx,
                      (__bridge void *)bbc, (__bridge void *)bbco,
                      (__bridge void *)bbl, NULL, &bp, &bi) == BM_OK);
            CHECK(bi.iters == 1u && isfinite(bi.inertia) && bi.inertia >= 0.0);
            const uint32_t *bl_out = (const uint32_t *)bbl.contents;
            for (uint32_t i = 0u; i < bn; i++) {
                CHECK(bl_out[i] < bk);
            }
        }

        free(cod);
        free(x);
        free(c);
        free(xd);
        free(cd);
        free(rlbl);
        free(rmd);
    }

    // 3. GMM EM across all 3 GPU tiers (K<=64, 65..128, K>128) + +-1000 direct.
    const uint32_t gmm_shapes[][3] = {
        {131u, 33u, 37u}, {257u, 97u, 33u}, {257u, 131u, 17u}};
    for (size_t si = 0u; si < sizeof gmm_shapes / sizeof gmm_shapes[0]; si++) {
        const uint32_t n = gmm_shapes[si][0], k = gmm_shapes[si][1],
                       d = gmm_shapes[si][2];
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *wi = (float *)malloc((size_t)k * sizeof(float));
        float *mi = (float *)malloc((size_t)k * d * sizeof(float));
        float *vi = (float *)malloc((size_t)k * d * sizeof(float));
        double *xd = (double *)malloc((size_t)n * d * sizeof(double));
        double *wid = (double *)malloc((size_t)k * sizeof(double));
        double *mid = (double *)malloc((size_t)k * d * sizeof(double));
        double *vid = (double *)malloc((size_t)k * d * sizeof(double));
        double *wod = (double *)malloc((size_t)k * sizeof(double));
        double *mod = (double *)malloc((size_t)k * d * sizeof(double));
        double *vod = (double *)malloc((size_t)k * d * sizeof(double));
        make_clustered_f32(n, k, d, 22000ull + si, 0.0f, 0.9f, x, mi);
        for (uint32_t c = 0u; c < k; c++) {
            wi[c] = 1.0f / (float)k;
            wid[c] = (double)wi[c];
        }
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            vi[i] = 1.1f;
            vid[i] = (double)vi[i];
            mid[i] = (double)mi[i];
        }
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            xd[i] = (double)x[i];
        }
        double ref_ll = ref_gmm_em_d(n, k, d, xd, wid, mid, vid, wod, mod, vod,
                                     1u, 1e-5, 1e-4, 1);

        id<MTLBuffer> bx = make_shared_buf(dev, x, (size_t)n * d * 4u);
        id<MTLBuffer> bwi = make_shared_buf(dev, wi, (size_t)k * 4u);
        id<MTLBuffer> bmi = make_shared_buf(dev, mi, (size_t)k * d * 4u);
        id<MTLBuffer> bvi = make_shared_buf(dev, vi, (size_t)k * d * 4u);
        id<MTLBuffer> bwo = make_shared_buf(dev, NULL, (size_t)k * 4u);
        id<MTLBuffer> bmo = make_shared_buf(dev, NULL, (size_t)k * d * 4u);
        id<MTLBuffer> bvo = make_shared_buf(dev, NULL, (size_t)k * d * 4u);

        bm_cluster_gmm_params gp = {.max_iters = 1u,
                                    .reg_covar = 1e-5,
                                    .flags = BM_CLUSTER_GMM_FIXED_ITERS};
        for (int m = 0; m < 4; m++) {
            bm_cluster_gmm_info gi = {0};
            CHECK(bm_gpu_cluster_gmm_em(
                      ctxs[m], n, k, d, (__bridge void *)bx,
                      (__bridge void *)bwi, (__bridge void *)bmi,
                      (__bridge void *)bvi, (__bridge void *)bwo,
                      (__bridge void *)bmo, (__bridge void *)bvo, &gp,
                      &gi) == BM_OK);
            CHECK(fabs(gi.log_likelihood - ref_ll) <=
                  2e-3 * (1.0 + fabs(ref_ll)));
            const float *gw = (const float *)bwo.contents;
            const float *gm = (const float *)bmo.contents;
            const float *gv = (const float *)bvo.contents;
            for (uint32_t c = 0u; c < k; c++) {
                CHECK(fabs((double)gw[c] - wod[c]) <= 5e-4);
            }
            for (size_t i = 0u; i < (size_t)k * d; i++) {
                CHECK(fabs((double)gm[i] - mod[i]) <=
                      5e-3 * (1.0 + fabs(mod[i])));
                CHECK(fabs((double)gv[i] - vod[i]) <=
                      5e-3 * (1.0 + fabs(vod[i])));
            }
        }
        free(x);
        free(wi);
        free(mi);
        free(vi);
        free(xd);
        free(wid);
        free(mid);
        free(vid);
        free(wod);
        free(mod);
        free(vod);
    }

    // Extreme +-1000 GMM direct fallback on GPU & HETERO.
    {
        const uint32_t n = 64u, k = 8u, d = 16u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *wi = (float *)malloc((size_t)k * sizeof(float));
        float *mi = (float *)malloc((size_t)k * d * sizeof(float));
        float *vi = (float *)malloc((size_t)k * d * sizeof(float));
        double *xd = (double *)malloc((size_t)n * d * sizeof(double));
        double *wid = (double *)malloc((size_t)k * sizeof(double));
        double *mid = (double *)malloc((size_t)k * d * sizeof(double));
        double *vid = (double *)malloc((size_t)k * d * sizeof(double));
        double *wod = (double *)malloc((size_t)k * sizeof(double));
        double *mod = (double *)malloc((size_t)k * d * sizeof(double));
        double *vod = (double *)malloc((size_t)k * d * sizeof(double));
        uint64_t s = 9192ull;
        for (uint32_t c = 0u; c < k; c++) {
            wi[c] = 1.0f / (float)k;
            wid[c] = (double)wi[c];
            float bc = (c & 1u) ? 1000.0f : -1000.0f;
            for (uint32_t q = 0u; q < d; q++) {
                mi[(size_t)c * d + q] = bc + (float)(0.5 * rng_normal(&s));
                vi[(size_t)c * d + q] = 1.0f;
                mid[(size_t)c * d + q] = (double)mi[(size_t)c * d + q];
                vid[(size_t)c * d + q] = 1.0;
            }
        }
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t c = i % k;
            for (uint32_t q = 0u; q < d; q++) {
                x[(size_t)i * d + q] =
                    mi[(size_t)c * d + q] + (float)(0.3 * rng_normal(&s));
                xd[(size_t)i * d + q] = (double)x[(size_t)i * d + q];
            }
        }
        double rll = ref_gmm_em_d(n, k, d, xd, wid, mid, vid, wod, mod, vod, 1u,
                                  1e-6, 1e-4, 1);
        id<MTLBuffer> bx = make_shared_buf(dev, x, (size_t)n * d * 4u);
        id<MTLBuffer> bwi = make_shared_buf(dev, wi, (size_t)k * 4u);
        id<MTLBuffer> bmi = make_shared_buf(dev, mi, (size_t)k * d * 4u);
        id<MTLBuffer> bvi = make_shared_buf(dev, vi, (size_t)k * d * 4u);
        id<MTLBuffer> bwo = make_shared_buf(dev, NULL, (size_t)k * 4u);
        id<MTLBuffer> bmo = make_shared_buf(dev, NULL, (size_t)k * d * 4u);
        id<MTLBuffer> bvo = make_shared_buf(dev, NULL, (size_t)k * d * 4u);
        bm_cluster_gmm_params gp = {.max_iters = 1u,
                                    .flags = BM_CLUSTER_GMM_FIXED_ITERS};
        for (int m = 0; m < 4; m++) {
            bm_cluster_gmm_info gi = {0};
            CHECK(bm_gpu_cluster_gmm_em(
                      ctxs[m], n, k, d, (__bridge void *)bx,
                      (__bridge void *)bwi, (__bridge void *)bmi,
                      (__bridge void *)bvi, (__bridge void *)bwo,
                      (__bridge void *)bmo, (__bridge void *)bvo, &gp,
                      &gi) == BM_OK);
            CHECK(isfinite(gi.log_likelihood));
            CHECK(fabs(gi.log_likelihood - rll) <= 2e-3 * (1.0 + fabs(rll)));
            const float *gv = (const float *)bvo.contents;
            for (size_t i = 0u; i < (size_t)k * d; i++) {
                CHECK(fabs((double)gv[i] - vod[i]) <=
                      2e-3 * (1.0 + fabs(vod[i])));
            }
        }
        free(x);
        free(wi);
        free(mi);
        free(vi);
        free(xd);
        free(wid);
        free(mid);
        free(vid);
        free(wod);
        free(mod);
        free(vod);
    }

    // 4. Logistic regression across all 3 GPU tiers (D<=256, 257..512, D>512)
    //    plus odd D and full L-BFGS fit.
    const uint32_t lr_shapes[][2] = {
        {257u, 37u}, {257u, 64u}, {257u, 384u}, {257u, 520u}};
    for (size_t si = 0u; si < sizeof lr_shapes / sizeof lr_shapes[0]; si++) {
        const uint32_t n = lr_shapes[si][0], d = lr_shapes[si][1];
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *y = (float *)malloc((size_t)n * sizeof(float));
        float *w = (float *)malloc((size_t)d * sizeof(float));
        double *xd = (double *)malloc((size_t)n * d * sizeof(double));
        double *yd = (double *)malloc((size_t)n * sizeof(double));
        double *wd = (double *)malloc((size_t)d * sizeof(double));
        double *rgw = (double *)malloc((size_t)d * sizeof(double));
        uint64_t s = 33000ull + si;
        for (uint32_t q = 0u; q < d; q++) {
            w[q] = (float)(0.2 * rng_normal(&s));
            wd[q] = (double)w[q];
        }
        for (uint32_t i = 0u; i < n; i++) {
            double z = 0.1;
            for (uint32_t q = 0u; q < d; q++) {
                float v = (float)(0.3 * rng_normal(&s));
                x[(size_t)i * d + q] = v;
                xd[(size_t)i * d + q] = (double)v;
                z += (double)v * wd[q];
            }
            y[i] = (z >= 0.0) ? 1.0f : 0.0f;
            yd[i] = (double)y[i];
        }
        double rgb = 0.0;
        double rl =
            ref_logreg_grad_d(n, d, xd, yd, wd, 0.15, 0.05, 0, rgw, &rgb);

        id<MTLBuffer> bx = make_shared_buf(dev, x, (size_t)n * d * 4u);
        id<MTLBuffer> by = make_shared_buf(dev, y, (size_t)n * 4u);
        id<MTLBuffer> bw = make_shared_buf(dev, w, (size_t)d * 4u);
        id<MTLBuffer> bgw = make_shared_buf(dev, NULL, (size_t)d * 4u);
        id<MTLBuffer> bsc = make_shared_buf(dev, NULL, 8u);
        bm_cluster_logreg_params lp = {.lambda = 0.05};

        for (int m = 0; m < 4; m++) {
            bm_cluster_logreg_info li = {0};
            CHECK(bm_gpu_cluster_logreg_grad(
                      ctxs[m], n, d, (__bridge void *)bx, (__bridge void *)by,
                      (__bridge void *)bw, 0.15f, (__bridge void *)bgw,
                      (__bridge void *)bsc, &lp, &li) == BM_OK);
            const float *ggw = (const float *)bgw.contents;
            const float *gsc = (const float *)bsc.contents;
            CHECK(fabs((double)gsc[0] - rl) <= 2e-4 * (1.0 + fabs(rl)));
            CHECK(fabs((double)gsc[1] - rgb) <= 2e-4);
            CHECK(fabs(li.loss - rl) <= 2e-4 * (1.0 + fabs(rl)));
            for (uint32_t q = 0u; q < d; q++) {
                CHECK(fabs((double)ggw[q] - rgw[q]) <=
                      5e-4 * (1.0 + fabs(rgw[q])));
            }
        }

        if (si == 1u) {
            id<MTLBuffer> bwo = make_shared_buf(dev, NULL, (size_t)d * 4u);
            bm_cluster_logreg_params fp = {
                .lambda = 0.05, .tol = 1e-4, .max_iters = 60u};
            for (int m = 0; m < 4; m++) {
                float b_out = 0.0f;
                bm_cluster_logreg_info fi = {0};
                CHECK(bm_gpu_cluster_logreg_fit(
                          ctxs[m], n, d, (__bridge void *)bx,
                          (__bridge void *)by, NULL, 0.0f, (__bridge void *)bwo,
                          &b_out, &fp, &fi) == BM_OK);
                CHECK(fi.converged == 1);
                CHECK(fi.grad_norm_inf <= 1e-4);
            }
        }

        free(x);
        free(y);
        free(w);
        free(xd);
        free(yd);
        free(wd);
        free(rgw);
    }

    for (int m = 0; m < 4; m++) {
        bm_gpu_cluster_free(ctxs[m]);
    }
}

static void test_hw_hetero_splits(id<MTLDevice> dev, id<MTLCommandQueue> queue)
{
    bm_gpu_cluster *ctx = NULL;
    char msg[256];
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_HETERO, &ctx, msg,
                                sizeof msg) == BM_OK);

    const uint32_t shapes[][3] = {
        {131u, 33u, 37u}, {257u, 67u, 65u}, {513u, 131u, 129u}};
    const float splits[2] = {0.01f, 0.99f};

    for (size_t si = 0u; si < sizeof shapes / sizeof shapes[0]; si++) {
        const uint32_t n = shapes[si][0], k = shapes[si][1],
                       d = shapes[si][2];
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *ci = (float *)malloc((size_t)k * d * sizeof(float));
        float *wi = (float *)malloc((size_t)k * sizeof(float));
        float *vi = (float *)malloc((size_t)k * d * sizeof(float));
        float *y = (float *)malloc((size_t)n * sizeof(float));
        float *w = (float *)malloc((size_t)d * sizeof(float));
        double *xd = (double *)malloc((size_t)n * d * sizeof(double));
        double *cid = (double *)malloc((size_t)k * d * sizeof(double));
        double *cod = (double *)malloc((size_t)k * d * sizeof(double));
        double *wid = (double *)malloc((size_t)k * sizeof(double));
        double *vid = (double *)malloc((size_t)k * d * sizeof(double));
        double *wod = (double *)malloc((size_t)k * sizeof(double));
        double *mod = (double *)malloc((size_t)k * d * sizeof(double));
        double *vod = (double *)malloc((size_t)k * d * sizeof(double));
        double *yd = (double *)malloc((size_t)n * sizeof(double));
        double *wd = (double *)malloc((size_t)d * sizeof(double));
        double *rgw = (double *)malloc((size_t)d * sizeof(double));
        uint32_t *rlbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        double *rmd = (double *)malloc((size_t)n * sizeof(double));
        uint32_t *flbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        double *fmd = (double *)malloc((size_t)n * sizeof(double));

        make_clustered_f32(n, k, d, 44000ull + si, 0.0f, 0.6f, x, ci);
        uint64_t s = 45000ull + si;
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            xd[i] = (double)x[i];
        }
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            cid[i] = (double)ci[i];
            vi[i] = 1.15f;
            vid[i] = (double)vi[i];
        }
        for (uint32_t c = 0u; c < k; c++) {
            wi[c] = 1.0f / (float)k;
            wid[c] = (double)wi[c];
        }
        for (uint32_t q = 0u; q < d; q++) {
            w[q] = (float)(0.1 * rng_normal(&s));
            wd[q] = (double)w[q];
        }
        for (uint32_t i = 0u; i < n; i++) {
            y[i] = (float)(i & 1u);
            yd[i] = (double)y[i];
        }

        double ref_a_in = ref_kmeans_assign_d(n, k, d, xd, cid, rlbl, rmd);
        uint32_t r_it = 0u, r_emp = 0u;
        double ref_f_in = ref_kmeans_fit_d(n, k, d, xd, cid, cod, flbl, fmd, 2u,
                                           1e-4, 1, &r_it, &r_emp);
        double ref_ll = ref_gmm_em_d(n, k, d, xd, wid, cid, vid, wod, mod, vod,
                                     1u, 1e-5, 1e-4, 1);
        double rgb = 0.0;
        double rl =
            ref_logreg_grad_d(n, d, xd, yd, wd, 0.1, 0.02, 0, rgw, &rgb);

        id<MTLBuffer> bx = make_shared_buf(dev, x, (size_t)n * d * 4u);
        id<MTLBuffer> bci = make_shared_buf(dev, ci, (size_t)k * d * 4u);
        id<MTLBuffer> bco = make_shared_buf(dev, NULL, (size_t)k * d * 4u);
        id<MTLBuffer> bl = make_shared_buf(dev, NULL, (size_t)n * 4u);
        id<MTLBuffer> bm = make_shared_buf(dev, NULL, (size_t)n * 4u);
        id<MTLBuffer> bwi = make_shared_buf(dev, wi, (size_t)k * 4u);
        id<MTLBuffer> bvi = make_shared_buf(dev, vi, (size_t)k * d * 4u);
        id<MTLBuffer> bwo = make_shared_buf(dev, NULL, (size_t)k * 4u);
        id<MTLBuffer> bmo = make_shared_buf(dev, NULL, (size_t)k * d * 4u);
        id<MTLBuffer> bvo = make_shared_buf(dev, NULL, (size_t)k * d * 4u);
        id<MTLBuffer> by = make_shared_buf(dev, y, (size_t)n * 4u);
        id<MTLBuffer> bw = make_shared_buf(dev, w, (size_t)d * 4u);
        id<MTLBuffer> bgw = make_shared_buf(dev, NULL, (size_t)d * 4u);
        id<MTLBuffer> bsc = make_shared_buf(dev, NULL, 8u);

        bm_cluster_kmeans_params kp = {.max_iters = 2u,
                                       .flags = BM_CLUSTER_KM_FIXED_ITERS};
        bm_cluster_gmm_params gp = {.max_iters = 1u,
                                    .reg_covar = 1e-5,
                                    .flags = BM_CLUSTER_GMM_FIXED_ITERS};
        bm_cluster_logreg_params lp = {.lambda = 0.02};

        for (int sp = 0; sp < 2; sp++) {
            CHECK(bm_gpu_cluster_set_split(ctx, splits[sp]) == BM_OK);
            bm_cluster_kmeans_info ki = {0};
            CHECK(bm_gpu_cluster_kmeans_assign(
                      ctx, n, k, d, (__bridge void *)bx, (__bridge void *)bci,
                      (__bridge void *)bl, (__bridge void *)bm, NULL,
                      &ki) == BM_OK);
            const uint32_t *gl = (const uint32_t *)bl.contents;
            for (uint32_t i = 0u; i < n; i++) {
                CHECK(gl[i] == rlbl[i]);
            }
            CHECK(fabs(ki.inertia - ref_a_in) <= 5e-4 * (1.0 + ref_a_in));

            CHECK(bm_gpu_cluster_kmeans_fit(
                      ctx, n, k, d, (__bridge void *)bx, (__bridge void *)bci,
                      (__bridge void *)bco, (__bridge void *)bl,
                      (__bridge void *)bm, &kp, &ki) == BM_OK);
            CHECK(fabs(ki.inertia - ref_f_in) <= 2e-3 * (1.0 + ref_f_in));

            bm_cluster_gmm_info gi = {0};
            CHECK(bm_gpu_cluster_gmm_em(
                      ctx, n, k, d, (__bridge void *)bx, (__bridge void *)bwi,
                      (__bridge void *)bci, (__bridge void *)bvi,
                      (__bridge void *)bwo, (__bridge void *)bmo,
                      (__bridge void *)bvo, &gp, &gi) == BM_OK);
            CHECK(fabs(gi.log_likelihood - ref_ll) <=
                  2e-3 * (1.0 + fabs(ref_ll)));

            bm_cluster_logreg_info li = {0};
            CHECK(bm_gpu_cluster_logreg_grad(
                      ctx, n, d, (__bridge void *)bx, (__bridge void *)by,
                      (__bridge void *)bw, 0.1f, (__bridge void *)bgw,
                      (__bridge void *)bsc, &lp, &li) == BM_OK);
            CHECK(fabs(li.loss - rl) <= 5e-4 * (1.0 + fabs(rl)));
            const float *ggw = (const float *)bgw.contents;
            for (uint32_t q = 0u; q < d; q++) {
                CHECK(fabs((double)ggw[q] - rgw[q]) <=
                      5e-4 * (1.0 + fabs(rgw[q])));
            }

            if (si == 2u) {
                id<MTLBuffer> bpp_idx = make_shared_buf(dev, NULL, 12u * 4u);
                bm_cluster_kmeans_pp_params ppp = {.seed = 91ull,
                                                   .n_local_trials = 4u};
                bm_cluster_kmeans_info ppi = {0};
                CHECK(bm_gpu_cluster_kmeans_pp(
                          ctx, n, 12u, d, (__bridge void *)bx,
                          (__bridge void *)bco, (__bridge void *)bpp_idx, &ppp,
                          &ppi) == BM_OK);
                CHECK(isfinite(ppi.inertia) && ppi.inertia >= 0.0);
            }
        }

        // Reset to adaptive calibration (0.0f) and run 6 calls (0..3 cal_wait +
        // 4..5 steady-state spin wait with info == NULL).
        if (si == 1u) {
            CHECK(bm_gpu_cluster_set_split(ctx, 0.0f) == BM_OK);
            for (int call = 0; call < 6; call++) {
                CHECK(bm_gpu_cluster_kmeans_assign(
                          ctx, n, k, d, (__bridge void *)bx,
                          (__bridge void *)bci, (__bridge void *)bl,
                          (__bridge void *)bm, NULL, NULL) == BM_OK);
                CHECK(bm_gpu_cluster_kmeans_fit(
                          ctx, n, k, d, (__bridge void *)bx,
                          (__bridge void *)bci, (__bridge void *)bco,
                          (__bridge void *)bl, (__bridge void *)bm, &kp,
                          NULL) == BM_OK);
                CHECK(bm_gpu_cluster_gmm_em(
                          ctx, n, k, d, (__bridge void *)bx,
                          (__bridge void *)bwi, (__bridge void *)bci,
                          (__bridge void *)bvi, (__bridge void *)bwo,
                          (__bridge void *)bmo, (__bridge void *)bvo, &gp,
                          NULL) == BM_OK);
                CHECK(bm_gpu_cluster_logreg_grad(
                          ctx, n, d, (__bridge void *)bx, (__bridge void *)by,
                          (__bridge void *)bw, 0.1f, (__bridge void *)bgw,
                          (__bridge void *)bsc, &lp, NULL) == BM_OK);
            }
            const uint32_t *gl = (const uint32_t *)bl.contents;
            const float *ggw = (const float *)bgw.contents;
            for (uint32_t i = 0u; i < n; i++) {
                CHECK(gl[i] == flbl[i]);
            }
            for (uint32_t q = 0u; q < d; q++) {
                CHECK(fabs((double)ggw[q] - rgw[q]) <=
                      5e-4 * (1.0 + fabs(rgw[q])));
            }
        }

        free(x);
        free(ci);
        free(wi);
        free(vi);
        free(y);
        free(w);
        free(xd);
        free(cid);
        free(cod);
        free(wid);
        free(vid);
        free(wod);
        free(mod);
        free(vod);
        free(yd);
        free(wd);
        free(rgw);
        free(rlbl);
        free(rmd);
        free(flbl);
        free(fmd);
    }

    bm_gpu_cluster_free(ctx);
}

static void test_hw_encode_and_offsets(id<MTLDevice> dev,
                                       id<MTLCommandQueue> queue)
{
    bm_gpu_cluster *ctx = NULL;
    char msg[256];
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_GPU, &ctx, msg,
                                sizeof msg) == BM_OK);

    const uint32_t n = 131u, k = 19u, d = 37u;
    float *x = (float *)malloc((size_t)n * d * sizeof(float));
    float *ci = (float *)malloc((size_t)k * d * sizeof(float));
    float *wi = (float *)malloc((size_t)k * sizeof(float));
    float *vi = (float *)malloc((size_t)k * d * sizeof(float));
    float *y = (float *)malloc((size_t)n * sizeof(float));
    float *w = (float *)malloc((size_t)d * sizeof(float));
    double *xd = (double *)malloc((size_t)n * d * sizeof(double));
    double *cid = (double *)malloc((size_t)k * d * sizeof(double));
    double *cod = (double *)malloc((size_t)k * d * sizeof(double));
    double *wid = (double *)malloc((size_t)k * sizeof(double));
    double *vid = (double *)malloc((size_t)k * d * sizeof(double));
    double *wod = (double *)malloc((size_t)k * sizeof(double));
    double *mod = (double *)malloc((size_t)k * d * sizeof(double));
    double *vod = (double *)malloc((size_t)k * d * sizeof(double));
    double *yd = (double *)malloc((size_t)n * sizeof(double));
    double *wd = (double *)malloc((size_t)d * sizeof(double));
    double *rgw = (double *)malloc((size_t)d * sizeof(double));
    uint32_t *rlbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    double *rmd = (double *)malloc((size_t)n * sizeof(double));
    uint32_t *flbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    double *fmd = (double *)malloc((size_t)n * sizeof(double));

    make_clustered_f32(n, k, d, 55000ull, 0.0f, 0.5f, x, ci);
    uint64_t s = 55001ull;
    for (size_t i = 0u; i < (size_t)n * d; i++) {
        xd[i] = (double)x[i];
    }
    for (size_t i = 0u; i < (size_t)k * d; i++) {
        cid[i] = (double)ci[i];
        vi[i] = 1.2f;
        vid[i] = (double)vi[i];
    }
    for (uint32_t c = 0u; c < k; c++) {
        wi[c] = 1.0f / (float)k;
        wid[c] = (double)wi[c];
    }
    for (uint32_t q = 0u; q < d; q++) {
        w[q] = (float)(0.2 * rng_normal(&s));
        wd[q] = (double)w[q];
    }
    for (uint32_t i = 0u; i < n; i++) {
        y[i] = (float)(i & 1u);
        yd[i] = (double)y[i];
    }

    (void)ref_kmeans_assign_d(n, k, d, xd, cid, rlbl, rmd);
    uint32_t r_it = 0u, r_emp = 0u;
    (void)ref_kmeans_fit_d(n, k, d, xd, cid, cod, flbl, fmd, 2u, 1e-4, 1,
                           &r_it, &r_emp);
    double ref_ll = ref_gmm_em_d(n, k, d, xd, wid, cid, vid, wod, mod, vod, 1u,
                                 1e-5, 1e-4, 1);
    double rgb = 0.0;
    double rl = ref_logreg_grad_d(n, d, xd, yd, wd, 0.25, 0.05, 0, rgw, &rgb);

    // Non-zero 4B, 16B, 64B offsets surrounded by 0xA5 guard bytes.
    const size_t o4 = 68u, o16 = 80u, o64 = 64u, pad = 64u;
    id<MTLBuffer> bx = make_shared_buf(dev, NULL, o4 + (size_t)n * d * 4u + pad);
    id<MTLBuffer> bci =
        make_shared_buf(dev, NULL, o16 + (size_t)k * d * 4u + pad);
    id<MTLBuffer> bco =
        make_shared_buf(dev, NULL, o64 + (size_t)k * d * 4u + pad);
    id<MTLBuffer> bl1 = make_shared_buf(dev, NULL, o4 + (size_t)n * 4u + pad);
    id<MTLBuffer> bm1 = make_shared_buf(dev, NULL, o16 + (size_t)n * 4u + pad);
    id<MTLBuffer> bl2 = make_shared_buf(dev, NULL, o64 + (size_t)n * 4u + pad);
    id<MTLBuffer> bwi = make_shared_buf(dev, NULL, o4 + (size_t)k * 4u + pad);
    id<MTLBuffer> bvi =
        make_shared_buf(dev, NULL, o16 + (size_t)k * d * 4u + pad);
    id<MTLBuffer> bwo = make_shared_buf(dev, NULL, o64 + (size_t)k * 4u + pad);
    id<MTLBuffer> bmo =
        make_shared_buf(dev, NULL, o4 + (size_t)k * d * 4u + pad);
    id<MTLBuffer> bvo =
        make_shared_buf(dev, NULL, o16 + (size_t)k * d * 4u + pad);
    id<MTLBuffer> bll = make_shared_buf(dev, NULL, o4 + 4u + pad);
    id<MTLBuffer> by = make_shared_buf(dev, NULL, o16 + (size_t)n * 4u + pad);
    id<MTLBuffer> bw = make_shared_buf(dev, NULL, o64 + (size_t)d * 4u + pad);
    id<MTLBuffer> bgw = make_shared_buf(dev, NULL, o4 + (size_t)d * 4u + pad);
    id<MTLBuffer> bsc = make_shared_buf(dev, NULL, o16 + 8u + pad);

    id<MTLBuffer> all_bufs[] = {bx,  bci, bco, bl1, bm1, bl2, bwi, bvi,
                                bwo, bmo, bvo, bll, by,  bw,  bgw, bsc};
    for (size_t bi = 0u; bi < sizeof all_bufs / sizeof all_bufs[0]; bi++) {
        memset(all_bufs[bi].contents, 0xA5, all_bufs[bi].length);
    }
    memcpy((uint8_t *)bx.contents + o4, x, (size_t)n * d * 4u);
    memcpy((uint8_t *)bci.contents + o16, ci, (size_t)k * d * 4u);
    memcpy((uint8_t *)bwi.contents + o4, wi, (size_t)k * 4u);
    memcpy((uint8_t *)bvi.contents + o16, vi, (size_t)k * d * 4u);
    memcpy((uint8_t *)by.contents + o16, y, (size_t)n * 4u);
    memcpy((uint8_t *)bw.contents + o64, w, (size_t)d * 4u);

    // Encode ALL FOUR composable APIs + chained second fit in ONE CB!
    id<MTLBuffer> bco2 =
        make_shared_buf(dev, NULL, o64 + (size_t)k * d * 4u + pad);
    memset(bco2.contents, 0xA5, bco2.length);

    bm_cluster_kmeans_params kp = {.max_iters = 2u,
                                   .flags = BM_CLUSTER_KM_FIXED_ITERS};
    bm_cluster_gmm_params gp = {.max_iters = 1u,
                                .reg_covar = 1e-5,
                                .flags = BM_CLUSTER_GMM_FIXED_ITERS};
    bm_cluster_logreg_params lp = {.lambda = 0.05};

    id<MTLCommandBuffer> cb = [queue commandBuffer];
    CHECK(bm_gpu_cluster_kmeans_assign_encode(
              ctx, (__bridge void *)cb, n, k, d, (__bridge void *)bx, o4,
              (__bridge void *)bci, o16, (__bridge void *)bl1, o4,
              (__bridge void *)bm1, o16, NULL) == BM_OK);
    CHECK(bm_gpu_cluster_kmeans_fit_encode(
              ctx, (__bridge void *)cb, n, k, d, (__bridge void *)bx, o4,
              (__bridge void *)bci, o16, (__bridge void *)bco, o64,
              (__bridge void *)bl2, o64, NULL, 0u, &kp) == BM_OK);
    CHECK(bm_gpu_cluster_kmeans_fit_encode(
              ctx, (__bridge void *)cb, n, k, d, (__bridge void *)bx, o4,
              (__bridge void *)bco, o64, (__bridge void *)bco2, o64, NULL, 0u,
              NULL, 0u, &kp) == BM_OK);
    CHECK(bm_gpu_cluster_gmm_em_encode(
              ctx, (__bridge void *)cb, n, k, d, (__bridge void *)bx, o4,
              (__bridge void *)bwi, o4, (__bridge void *)bci, o16,
              (__bridge void *)bvi, o16, (__bridge void *)bwo, o64,
              (__bridge void *)bmo, o4, (__bridge void *)bvo, o16,
              (__bridge void *)bll, o4, &gp) == BM_OK);
    CHECK(bm_gpu_cluster_logreg_grad_encode(
              ctx, (__bridge void *)cb, n, d, (__bridge void *)bx, o4,
              (__bridge void *)by, o16, (__bridge void *)bw, o64, 0.25f,
              (__bridge void *)bgw, o4, (__bridge void *)bsc, o16,
              &lp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check every 0xA5 guard region before & after every output buffer!
    CHECK(check_canary((const uint8_t *)bl1.contents, o4));
    CHECK(check_canary((const uint8_t *)bl1.contents + o4 + (size_t)n * 4u,
                       pad));
    CHECK(check_canary((const uint8_t *)bm1.contents, o16));
    CHECK(check_canary((const uint8_t *)bm1.contents + o16 + (size_t)n * 4u,
                       pad));
    CHECK(check_canary((const uint8_t *)bco.contents, o64));
    CHECK(check_canary((const uint8_t *)bco.contents + o64 +
                           (size_t)k * d * 4u,
                       pad));
    CHECK(check_canary((const uint8_t *)bco2.contents, o64));
    CHECK(check_canary((const uint8_t *)bco2.contents + o64 +
                           (size_t)k * d * 4u,
                       pad));
    CHECK(check_canary((const uint8_t *)bwo.contents, o64));
    CHECK(check_canary((const uint8_t *)bwo.contents + o64 + (size_t)k * 4u,
                       pad));
    CHECK(check_canary((const uint8_t *)bmo.contents, o4));
    CHECK(check_canary((const uint8_t *)bmo.contents + o4 + (size_t)k * d * 4u,
                       pad));
    CHECK(check_canary((const uint8_t *)bvo.contents, o16));
    CHECK(check_canary((const uint8_t *)bvo.contents + o16 +
                           (size_t)k * d * 4u,
                       pad));
    CHECK(check_canary((const uint8_t *)bll.contents, o4));
    CHECK(check_canary((const uint8_t *)bll.contents + o4 + 4u, pad));
    CHECK(check_canary((const uint8_t *)bgw.contents, o4));
    CHECK(check_canary((const uint8_t *)bgw.contents + o4 + (size_t)d * 4u,
                       pad));
    CHECK(check_canary((const uint8_t *)bsc.contents, o16));
    CHECK(check_canary((const uint8_t *)bsc.contents + o16 + 8u, pad));

    // Verify all outputs match pure-double references.
    const uint32_t *gl1 =
        (const uint32_t *)((const uint8_t *)bl1.contents + o4);
    const uint32_t *gl2 =
        (const uint32_t *)((const uint8_t *)bl2.contents + o64);
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(gl1[i] == rlbl[i]);
        CHECK(gl2[i] == flbl[i]);
    }
    const float *gll = (const float *)((const uint8_t *)bll.contents + o4);
    CHECK(fabs((double)gll[0] - ref_ll) <= 2e-3 * (1.0 + fabs(ref_ll)));
    const float *gsc = (const float *)((const uint8_t *)bsc.contents + o16);
    const float *ggw = (const float *)((const uint8_t *)bgw.contents + o4);
    CHECK(fabs((double)gsc[0] - rl) <= 2e-4 * (1.0 + fabs(rl)));
    CHECK(fabs((double)gsc[1] - rgb) <= 2e-4);
    for (uint32_t q = 0u; q < d; q++) {
        CHECK(fabs((double)ggw[q] - rgw[q]) <= 5e-4 * (1.0 + fabs(rgw[q])));
    }

    free(x);
    free(ci);
    free(wi);
    free(vi);
    free(y);
    free(w);
    free(xd);
    free(cid);
    free(cod);
    free(wid);
    free(vid);
    free(wod);
    free(mod);
    free(vod);
    free(yd);
    free(wd);
    free(rgw);
    free(rlbl);
    free(rmd);
    free(flbl);
    free(fmd);
    bm_gpu_cluster_free(ctx);
}

// AUTO must keep the k-means shapes the CPU engine wins on the CPU. On the
// measured M4 Pro crossover the GPU arm is slower on every size below a few
// million points (8x on 262 144 identical points for assign, 47x on 16 384
// identical points for k-means++), and info.gpu_ns stays 0.0 exactly when no
// GPU work ran. The centroids then have to match the explicit CPU engine bit
// for bit. The last case is the other side of the cut: a large fit still has
// to reach the GPU or the HETERO split.
static void test_hw_auto_cpu_bands(id<MTLDevice> dev, id<MTLCommandQueue> queue)
{
    char msg[256];
    bm_gpu_cluster *c_auto = NULL, *c_cpu = NULL;
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_AUTO, &c_auto, msg,
                                sizeof msg) == BM_OK);
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_CPU, &c_cpu, msg,
                                sizeof msg) == BM_OK);

    // k-means++ on 16 384 identical points: CPU 0.162 ms, GPU 7.67 ms.
    {
        const uint32_t n = 16384u, k = 32u, d = 16u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            x[i] = 0.25f;
        }
        id<MTLBuffer> xb = make_shared_buf(dev, x, (size_t)n * d * sizeof(float));
        id<MTLBuffer> ca = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        id<MTLBuffer> cc = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        bm_cluster_kmeans_pp_params pp = {.dtype = BM_CLUSTER_F32,
                                          .seed = 1u,
                                          .n_local_trials = 2u,
                                          .threads = 0u,
                                          .flags = 0u};
        bm_cluster_kmeans_info ia, ic;
        memset(&ia, 0x7f, sizeof ia);
        memset(&ic, 0x7f, sizeof ic);
        CHECK(bm_gpu_cluster_kmeans_pp(c_auto, n, k, d, (__bridge void *)xb,
                                       (__bridge void *)ca, NULL, &pp,
                                       &ia) == BM_OK);
        if (ia.gpu_ns != 0.0) {
            fprintf(stderr, "auto kmeans++ n=16384 used the GPU (%.0f ns); the "
                            "CPU engine is 47x faster on this shape\n",
                    ia.gpu_ns);
        }
        CHECK(ia.gpu_ns == 0.0);
        CHECK(bm_gpu_cluster_kmeans_pp(c_cpu, n, k, d, (__bridge void *)xb,
                                       (__bridge void *)cc, NULL, &pp,
                                       &ic) == BM_OK);
        CHECK(memcmp(ca.contents, cc.contents,
                     (size_t)k * d * sizeof(float)) == 0);
        free(x);
    }

    // assign on 16 384 identical points: CPU 0.062 ms, GPU 0.353 ms. Above
    // ~64k points the split beats both single engines on uniform data, so the
    // CPU band for assign is the small-n one this shape sits in.
    {
        const uint32_t n = 16384u, k = 32u, d = 16u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *c = (float *)malloc((size_t)k * d * sizeof(float));
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            x[i] = 0.25f;
        }
        for (uint32_t i = 0u; i < k; i++) {
            for (uint32_t j = 0u; j < d; j++) {
                c[(size_t)i * d + j] = 0.25f + 0.01f * (float)i;
            }
        }
        id<MTLBuffer> xb = make_shared_buf(dev, x, (size_t)n * d * sizeof(float));
        id<MTLBuffer> cb = make_shared_buf(dev, c, (size_t)k * d * sizeof(float));
        id<MTLBuffer> la = make_shared_buf(dev, NULL, (size_t)n * sizeof(uint32_t));
        id<MTLBuffer> lc = make_shared_buf(dev, NULL, (size_t)n * sizeof(uint32_t));
        bm_cluster_kmeans_info ia, ic;
        memset(&ia, 0x7f, sizeof ia);
        memset(&ic, 0x7f, sizeof ic);
        CHECK(bm_gpu_cluster_kmeans_assign(c_auto, n, k, d, (__bridge void *)xb,
                                           (__bridge void *)cb,
                                           (__bridge void *)la, NULL, NULL,
                                           &ia) == BM_OK);
        if (ia.gpu_ns != 0.0) {
            fprintf(stderr, "auto kmeans assign n=16384 used the GPU (%.0f "
                            "ns); the CPU engine is 5.7x faster on this "
                            "shape\n",
                    ia.gpu_ns);
        }
        CHECK(ia.gpu_ns == 0.0);
        CHECK(bm_gpu_cluster_kmeans_assign(c_cpu, n, k, d, (__bridge void *)xb,
                                           (__bridge void *)cb,
                                           (__bridge void *)lc, NULL, NULL,
                                           &ic) == BM_OK);
        CHECK(memcmp(la.contents, lc.contents,
                     (size_t)n * sizeof(uint32_t)) == 0);
        free(x);
        free(c);
    }

    // k-means++ at n = 131 072, k = 128, d = 128 (work 2.1e9): the width
    // clause keeps it on the CPU, which is 1.13x faster than the split.
    {
        const uint32_t n = 131072u, k = 128u, d = 128u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            x[i] = 0.001f * (float)(i % 251u);
        }
        id<MTLBuffer> xb = make_shared_buf(dev, x, (size_t)n * d * sizeof(float));
        id<MTLBuffer> ca = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        id<MTLBuffer> cc = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        bm_cluster_kmeans_pp_params pp = {.dtype = BM_CLUSTER_F32,
                                          .seed = 7u,
                                          .n_local_trials = 2u,
                                          .threads = 0u,
                                          .flags = 0u};
        bm_cluster_kmeans_info ia, ic;
        memset(&ia, 0, sizeof ia);
        memset(&ic, 0, sizeof ic);
        CHECK(bm_gpu_cluster_kmeans_pp(c_auto, n, k, d, (__bridge void *)xb,
                                       (__bridge void *)ca, NULL, &pp,
                                       &ia) == BM_OK);
        CHECK(ia.gpu_ns == 0.0);
        CHECK(bm_gpu_cluster_kmeans_pp(c_cpu, n, k, d, (__bridge void *)xb,
                                       (__bridge void *)cc, NULL, &pp,
                                       &ic) == BM_OK);
        CHECK(memcmp(ca.contents, cc.contents,
                     (size_t)k * d * sizeof(float)) == 0);
        free(x);
    }

    // k-means++ at n = 131 072, k = 32, d = 256: same n*d as the row above but
    // twice the width, where the CPU is 1.16x behind, so AUTO must not pick it.
    {
        const uint32_t n = 131072u, k = 32u, d = 256u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            x[i] = 0.001f * (float)(i % 251u);
        }
        id<MTLBuffer> xb = make_shared_buf(dev, x, (size_t)n * d * sizeof(float));
        id<MTLBuffer> ca = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        bm_cluster_kmeans_pp_params pp = {.dtype = BM_CLUSTER_F32,
                                          .seed = 7u,
                                          .n_local_trials = 2u,
                                          .threads = 0u,
                                          .flags = 0u};
        bm_cluster_kmeans_info ia;
        memset(&ia, 0, sizeof ia);
        CHECK(bm_gpu_cluster_kmeans_pp(c_auto, n, k, d, (__bridge void *)xb,
                                       (__bridge void *)ca, NULL, &pp,
                                       &ia) == BM_OK);
        CHECK(ia.gpu_ns > 0.0);
        free(x);
    }

    bm_gpu_cluster_free(c_auto);
    bm_gpu_cluster_free(c_cpu);
}

// gmm_em and both logreg kernels pass CL_KM_OTHER, so their AUTO decision is the
// work_flops tail this change leaves alone. Each shape below asserts the engine
// the tail has always picked, and that the output is bit-identical to an
// explicitly created engine of that kind.
static void test_hw_auto_other_routing(id<MTLDevice> dev,
                                       id<MTLCommandQueue> queue)
{
    char msg[256];
    bm_gpu_cluster *c_auto = NULL, *c_gpu = NULL, *c_cpu = NULL;
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_AUTO, &c_auto, msg,
                                sizeof msg) == BM_OK);
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_GPU, &c_gpu, msg,
                                sizeof msg) == BM_OK);
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_CPU, &c_cpu, msg,
                                sizeof msg) == BM_OK);
    const bm_cluster_gmm_params gp_small = {
        .dtype = BM_CLUSTER_F32,
        .max_iters = 1u,
        .reg_covar = 1e-5,
        .flags = BM_CLUSTER_GMM_FIXED_ITERS};
    const bm_cluster_gmm_params gp_mid = {
        .dtype = BM_CLUSTER_F32,
        .max_iters = 4u,
        .reg_covar = 1e-5,
        .flags = BM_CLUSTER_GMM_FIXED_ITERS};
    const bm_cluster_logreg_params lp = {.dtype = BM_CLUSTER_F32,
                                         .lambda = 0.02,
                                         .tol = 1e-5,
                                         .max_iters = 10u,
                                         .lbfgs_m = 10u};

    // gmm_em at n = 64 (work 6.6e4): CPU before and after.
    {
        const uint32_t n = 64u, k = 8u, d = 16u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *ci = (float *)malloc((size_t)k * d * sizeof(float));
        make_clustered_f32(n, k, d, 4242ull, 0.0f, 0.4f, x, ci);
        id<MTLBuffer> xb = make_shared_buf(dev, x, (size_t)n * d * sizeof(float));
        id<MTLBuffer> wib = make_shared_buf(dev, NULL, (size_t)k * sizeof(float));
        id<MTLBuffer> mib = make_shared_buf(dev, ci, (size_t)k * d * sizeof(float));
        id<MTLBuffer> vib = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        id<MTLBuffer> woa = make_shared_buf(dev, NULL, (size_t)k * sizeof(float));
        id<MTLBuffer> moa = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        id<MTLBuffer> voa = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        id<MTLBuffer> woc = make_shared_buf(dev, NULL, (size_t)k * sizeof(float));
        id<MTLBuffer> moc = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        id<MTLBuffer> voc = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        float *wi = (float *)wib.contents, *vi = (float *)vib.contents;
        for (uint32_t c = 0u; c < k; c++) {
            wi[c] = 1.0f / (float)k;
        }
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            vi[i] = 1.0f;
        }
        bm_cluster_gmm_info ia, ic;
        memset(&ia, 0x7f, sizeof ia);
        memset(&ic, 0x7f, sizeof ic);
        CHECK(bm_gpu_cluster_gmm_em(c_auto, n, k, d, (__bridge void *)xb,
                                    (__bridge void *)wib,
                                    (__bridge void *)mib,
                                    (__bridge void *)vib,
                                    (__bridge void *)woa,
                                    (__bridge void *)moa,
                                    (__bridge void *)voa, &gp_small,
                                    &ia) == BM_OK);
        CHECK(ia.gpu_ns == 0.0);
        CHECK(bm_gpu_cluster_gmm_em(c_cpu, n, k, d, (__bridge void *)xb,
                                    (__bridge void *)wib,
                                    (__bridge void *)mib,
                                    (__bridge void *)vib,
                                    (__bridge void *)woc,
                                    (__bridge void *)moc,
                                    (__bridge void *)voc, &gp_small,
                                    &ic) == BM_OK);
        CHECK(memcmp(woa.contents, woc.contents, (size_t)k * 4u) == 0);
        CHECK(memcmp(moa.contents, moc.contents, (size_t)k * d * 4u) == 0);
        CHECK(memcmp(voa.contents, voc.contents, (size_t)k * d * 4u) == 0);
        free(x);
        free(ci);
    }

    // gmm_em at n = 4096, 4 iterations (work 1.7e7): GPU before and after.
    {
        const uint32_t n = 4096u, k = 8u, d = 16u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *ci = (float *)malloc((size_t)k * d * sizeof(float));
        make_clustered_f32(n, k, d, 4243ull, 0.0f, 0.4f, x, ci);
        id<MTLBuffer> xb = make_shared_buf(dev, x, (size_t)n * d * sizeof(float));
        id<MTLBuffer> wib = make_shared_buf(dev, NULL, (size_t)k * sizeof(float));
        id<MTLBuffer> mib = make_shared_buf(dev, ci, (size_t)k * d * sizeof(float));
        id<MTLBuffer> vib = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        id<MTLBuffer> woa = make_shared_buf(dev, NULL, (size_t)k * sizeof(float));
        id<MTLBuffer> moa = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        id<MTLBuffer> voa = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        id<MTLBuffer> wog = make_shared_buf(dev, NULL, (size_t)k * sizeof(float));
        id<MTLBuffer> mog = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        id<MTLBuffer> vog = make_shared_buf(dev, NULL, (size_t)k * d * sizeof(float));
        float *wi = (float *)wib.contents, *vi = (float *)vib.contents;
        for (uint32_t c = 0u; c < k; c++) {
            wi[c] = 1.0f / (float)k;
        }
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            vi[i] = 1.0f;
        }
        bm_cluster_gmm_info ia, ig;
        memset(&ia, 0x7f, sizeof ia);
        memset(&ig, 0x7f, sizeof ig);
        CHECK(bm_gpu_cluster_gmm_em(c_auto, n, k, d, (__bridge void *)xb,
                                    (__bridge void *)wib,
                                    (__bridge void *)mib,
                                    (__bridge void *)vib,
                                    (__bridge void *)woa,
                                    (__bridge void *)moa,
                                    (__bridge void *)voa, &gp_mid,
                                    &ia) == BM_OK);
        CHECK(ia.gpu_ns > 0.0);
        CHECK(bm_gpu_cluster_gmm_em(c_gpu, n, k, d, (__bridge void *)xb,
                                    (__bridge void *)wib,
                                    (__bridge void *)mib,
                                    (__bridge void *)vib,
                                    (__bridge void *)wog,
                                    (__bridge void *)mog,
                                    (__bridge void *)vog, &gp_mid,
                                    &ig) == BM_OK);
        CHECK(memcmp(woa.contents, wog.contents, (size_t)k * 4u) == 0);
        CHECK(memcmp(moa.contents, mog.contents, (size_t)k * d * 4u) == 0);
        CHECK(memcmp(voa.contents, vog.contents, (size_t)k * d * 4u) == 0);
        free(x);
        free(ci);
    }

    // logreg_grad at n = 64, d = 16 (work 4.1e3): CPU before and after.
    {
        const uint32_t n = 64u, d = 16u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *y = (float *)malloc((size_t)n * sizeof(float));
        float *w = (float *)malloc((size_t)d * sizeof(float));
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            x[i] = 0.001f * (float)(i % 97u);
        }
        for (uint32_t i = 0u; i < n; i++) {
            y[i] = (float)(i & 1u);
        }
        for (uint32_t q = 0u; q < d; q++) {
            w[q] = 0.05f * (float)(q + 1u);
        }
        id<MTLBuffer> xb = make_shared_buf(dev, x, (size_t)n * d * sizeof(float));
        id<MTLBuffer> yb = make_shared_buf(dev, y, (size_t)n * sizeof(float));
        id<MTLBuffer> wb = make_shared_buf(dev, w, (size_t)d * sizeof(float));
        id<MTLBuffer> ga = make_shared_buf(dev, NULL, (size_t)d * sizeof(float));
        id<MTLBuffer> gc = make_shared_buf(dev, NULL, (size_t)d * sizeof(float));
        bm_cluster_logreg_info ia, ic;
        memset(&ia, 0x7f, sizeof ia);
        memset(&ic, 0x7f, sizeof ic);
        CHECK(bm_gpu_cluster_logreg_grad(c_auto, n, d, (__bridge void *)xb,
                                         (__bridge void *)yb,
                                         (__bridge void *)wb, 0.1f,
                                         (__bridge void *)ga, NULL, &lp,
                                         &ia) == BM_OK);
        CHECK(ia.gpu_ns == 0.0);
        CHECK(bm_gpu_cluster_logreg_grad(c_cpu, n, d, (__bridge void *)xb,
                                         (__bridge void *)yb,
                                         (__bridge void *)wb, 0.1f,
                                         (__bridge void *)gc, NULL, &lp,
                                         &ic) == BM_OK);
        CHECK(memcmp(ga.contents, gc.contents, (size_t)d * 4u) == 0);
        free(x);
        free(y);
        free(w);
    }

    // logreg_grad at n = 65536, d = 16 (work 4.2e6): GPU before and after.
    {
        const uint32_t n = 65536u, d = 16u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *y = (float *)malloc((size_t)n * sizeof(float));
        float *w = (float *)malloc((size_t)d * sizeof(float));
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            x[i] = 0.001f * (float)(i % 97u);
        }
        for (uint32_t i = 0u; i < n; i++) {
            y[i] = (float)(i & 1u);
        }
        for (uint32_t q = 0u; q < d; q++) {
            w[q] = 0.05f * (float)(q + 1u);
        }
        id<MTLBuffer> xb = make_shared_buf(dev, x, (size_t)n * d * sizeof(float));
        id<MTLBuffer> yb = make_shared_buf(dev, y, (size_t)n * sizeof(float));
        id<MTLBuffer> wb = make_shared_buf(dev, w, (size_t)d * sizeof(float));
        id<MTLBuffer> ga = make_shared_buf(dev, NULL, (size_t)d * sizeof(float));
        id<MTLBuffer> gg = make_shared_buf(dev, NULL, (size_t)d * sizeof(float));
        bm_cluster_logreg_info ia, ig;
        memset(&ia, 0x7f, sizeof ia);
        memset(&ig, 0x7f, sizeof ig);
        CHECK(bm_gpu_cluster_logreg_grad(c_auto, n, d, (__bridge void *)xb,
                                         (__bridge void *)yb,
                                         (__bridge void *)wb, 0.1f,
                                         (__bridge void *)ga, NULL, &lp,
                                         &ia) == BM_OK);
        CHECK(ia.gpu_ns > 0.0);
        CHECK(bm_gpu_cluster_logreg_grad(c_gpu, n, d, (__bridge void *)xb,
                                         (__bridge void *)yb,
                                         (__bridge void *)wb, 0.1f,
                                         (__bridge void *)gg, NULL, &lp,
                                         &ig) == BM_OK);
        CHECK(memcmp(ga.contents, gg.contents, (size_t)d * 4u) == 0);
        free(x);
        free(y);
        free(w);
    }

    // logreg_fit at n = 131 072, d = 16, 10 iterations (work 8.4e7): GPU. The
    // fit driver calls logreg_grad per iteration, so the shape also has to put
    // the grad call above its own 2e6 cut (4*n*d = 8.4e6 here) for any GPU time
    // to be reported at all.
    {
        const uint32_t n = 131072u, d = 16u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *y = (float *)malloc((size_t)n * sizeof(float));
        float *w = (float *)malloc((size_t)d * sizeof(float));
        for (size_t i = 0u; i < (size_t)n * d; i++) {
            x[i] = 0.001f * (float)(i % 97u);
        }
        for (uint32_t i = 0u; i < n; i++) {
            y[i] = (float)(i & 1u);
        }
        for (uint32_t q = 0u; q < d; q++) {
            w[q] = 0.05f * (float)(q + 1u);
        }
        id<MTLBuffer> xb = make_shared_buf(dev, x, (size_t)n * d * sizeof(float));
        id<MTLBuffer> yb = make_shared_buf(dev, y, (size_t)n * sizeof(float));
        id<MTLBuffer> wib = make_shared_buf(dev, w, (size_t)d * sizeof(float));
        id<MTLBuffer> wa = make_shared_buf(dev, NULL, (size_t)d * sizeof(float));
        id<MTLBuffer> wg = make_shared_buf(dev, NULL, (size_t)d * sizeof(float));
        float ba = 0.0f, bg = 0.0f;
        bm_cluster_logreg_info ia, ig;
        memset(&ia, 0x7f, sizeof ia);
        memset(&ig, 0x7f, sizeof ig);
        CHECK(bm_gpu_cluster_logreg_fit(c_auto, n, d, (__bridge void *)xb,
                                        (__bridge void *)yb,
                                        (__bridge void *)wib, 0.1f,
                                        (__bridge void *)wa, &ba, &lp,
                                        &ia) == BM_OK);
        CHECK(ia.gpu_ns > 0.0);
        CHECK(bm_gpu_cluster_logreg_fit(c_gpu, n, d, (__bridge void *)xb,
                                        (__bridge void *)yb,
                                        (__bridge void *)wib, 0.1f,
                                        (__bridge void *)wg, &bg, &lp,
                                        &ig) == BM_OK);
        CHECK(memcmp(wa.contents, wg.contents, (size_t)d * 4u) == 0);
        CHECK(ba == bg);
        free(x);
        free(y);
        free(w);
    }

    bm_gpu_cluster_free(c_auto);
    bm_gpu_cluster_free(c_gpu);
    bm_gpu_cluster_free(c_cpu);
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> queue)
{
    bm_gpu_cluster *c_cpu = NULL, *c_het = NULL, *c_gpu = NULL, *c_auto = NULL;
    char msg[256];
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_CPU, &c_cpu, msg,
                                sizeof msg) == BM_OK);
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_HETERO, &c_het, msg,
                                sizeof msg) == BM_OK);
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_GPU, &c_gpu, msg,
                                sizeof msg) == BM_OK);
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_AUTO, &c_auto, msg,
                                sizeof msg) == BM_OK);

    const uint32_t n = 64u, k = 8u, d = 16u;
    float *x = (float *)malloc((size_t)n * d * sizeof(float));
    float *ci = (float *)malloc((size_t)k * d * sizeof(float));
    float *wi = (float *)malloc((size_t)k * sizeof(float));
    float *vi = (float *)malloc((size_t)k * d * sizeof(float));
    float *y = (float *)malloc((size_t)n * sizeof(float));
    float *w = (float *)malloc((size_t)d * sizeof(float));
    double *xd = (double *)malloc((size_t)n * d * sizeof(double));
    double *cid = (double *)malloc((size_t)k * d * sizeof(double));
    double *wid = (double *)malloc((size_t)k * sizeof(double));
    double *vid = (double *)malloc((size_t)k * d * sizeof(double));
    double *wod = (double *)malloc((size_t)k * sizeof(double));
    double *mod = (double *)malloc((size_t)k * d * sizeof(double));
    double *vod = (double *)malloc((size_t)k * d * sizeof(double));
    double *yd = (double *)malloc((size_t)n * sizeof(double));
    double *wd = (double *)malloc((size_t)d * sizeof(double));
    double *rgw = (double *)malloc((size_t)d * sizeof(double));
    uint32_t *rlbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    double *rmd = (double *)malloc((size_t)n * sizeof(double));

    make_clustered_f32(n, k, d, 66000ull, 0.0f, 0.4f, x, ci);
    for (size_t i = 0u; i < (size_t)n * d; i++) {
        xd[i] = (double)x[i];
    }
    for (size_t i = 0u; i < (size_t)k * d; i++) {
        cid[i] = (double)ci[i];
        vi[i] = 1.0f;
        vid[i] = 1.0;
    }
    for (uint32_t c = 0u; c < k; c++) {
        wi[c] = 1.0f / (float)k;
        wid[c] = (double)wi[c];
    }
    for (uint32_t q = 0u; q < d; q++) {
        w[q] = 0.05f * (float)(q + 1u);
        wd[q] = (double)w[q];
    }
    for (uint32_t i = 0u; i < n; i++) {
        y[i] = (float)(i & 1u);
        yd[i] = (double)y[i];
    }
    (void)ref_kmeans_assign_d(n, k, d, xd, cid, rlbl, rmd);
    double ref_ll = ref_gmm_em_d(n, k, d, xd, wid, cid, vid, wod, mod, vod, 1u,
                                 1e-5, 1e-4, 1);
    double rgb = 0.0;
    double rl = ref_logreg_grad_d(n, d, xd, yd, wd, 0.1, 0.02, 0, rgw, &rgb);

    // Shared & Private mirrors for every buffer slot.
    id<MTLBuffer> sx = make_shared_buf(dev, x, (size_t)n * d * 4u);
    id<MTLBuffer> sci = make_shared_buf(dev, ci, (size_t)k * d * 4u);
    id<MTLBuffer> sco = make_shared_buf(dev, NULL, (size_t)k * d * 4u);
    id<MTLBuffer> sl = make_shared_buf(dev, NULL, (size_t)n * 4u);
    id<MTLBuffer> sm = make_shared_buf(dev, NULL, (size_t)n * 4u);
    id<MTLBuffer> sidx = make_shared_buf(dev, NULL, (size_t)k * 4u);
    id<MTLBuffer> swi = make_shared_buf(dev, wi, (size_t)k * 4u);
    id<MTLBuffer> svi = make_shared_buf(dev, vi, (size_t)k * d * 4u);
    id<MTLBuffer> swo = make_shared_buf(dev, NULL, (size_t)k * 4u);
    id<MTLBuffer> smo = make_shared_buf(dev, NULL, (size_t)k * d * 4u);
    id<MTLBuffer> svo = make_shared_buf(dev, NULL, (size_t)k * d * 4u);
    id<MTLBuffer> sy = make_shared_buf(dev, y, (size_t)n * 4u);
    id<MTLBuffer> sw = make_shared_buf(dev, w, (size_t)d * 4u);
    id<MTLBuffer> sgw = make_shared_buf(dev, NULL, (size_t)d * 4u);
    id<MTLBuffer> ssc = make_shared_buf(dev, NULL, 8u);

    id<MTLBuffer> px = make_private_buf(dev, queue, x, (size_t)n * d * 4u);
    id<MTLBuffer> pci = make_private_buf(dev, queue, ci, (size_t)k * d * 4u);
    id<MTLBuffer> pco = make_private_buf(dev, queue, NULL, (size_t)k * d * 4u);
    id<MTLBuffer> pl = make_private_buf(dev, queue, NULL, (size_t)n * 4u);
    id<MTLBuffer> pm = make_private_buf(dev, queue, NULL, (size_t)n * 4u);
    id<MTLBuffer> pidx = make_private_buf(dev, queue, NULL, (size_t)k * 4u);
    id<MTLBuffer> pwi = make_private_buf(dev, queue, wi, (size_t)k * 4u);
    id<MTLBuffer> pvi = make_private_buf(dev, queue, vi, (size_t)k * d * 4u);
    id<MTLBuffer> pwo = make_private_buf(dev, queue, NULL, (size_t)k * 4u);
    id<MTLBuffer> pmo = make_private_buf(dev, queue, NULL, (size_t)k * d * 4u);
    id<MTLBuffer> pvo = make_private_buf(dev, queue, NULL, (size_t)k * d * 4u);
    id<MTLBuffer> pll = make_private_buf(dev, queue, NULL, 4u);
    id<MTLBuffer> py = make_private_buf(dev, queue, y, (size_t)n * 4u);
    id<MTLBuffer> pw = make_private_buf(dev, queue, w, (size_t)d * 4u);
    id<MTLBuffer> pgw = make_private_buf(dev, queue, NULL, (size_t)d * 4u);
    id<MTLBuffer> psc = make_private_buf(dev, queue, NULL, 8u);

    bm_cluster_kmeans_params kp = {.max_iters = 2u,
                                   .flags = BM_CLUSTER_KM_FIXED_ITERS};
    bm_cluster_gmm_params gp = {.max_iters = 1u,
                                .reg_covar = 1e-5,
                                .flags = BM_CLUSTER_GMM_FIXED_ITERS};
    bm_cluster_logreg_params lp = {.lambda = 0.02, .max_iters = 5u};

    // Strict every-slot rejection under BM_CLUSTER_CPU and BM_CLUSTER_HETERO.
    bm_gpu_cluster *rej_ctxs[2] = {c_cpu, c_het};
    for (int ci_m = 0; ci_m < 2; ci_m++) {
        bm_gpu_cluster *rc = rej_ctxs[ci_m];
        // kmeans_assign (4 slots).
        for (int slot = 0; slot < 4; slot++) {
            CHECK(bm_gpu_cluster_kmeans_assign(
                      rc, n, k, d, (__bridge void *)(slot == 0 ? px : sx),
                      (__bridge void *)(slot == 1 ? pci : sci),
                      (__bridge void *)(slot == 2 ? pl : sl),
                      (__bridge void *)(slot == 3 ? pm : sm), NULL,
                      NULL) == BM_ERR_ARG);
        }
        // kmeans_fit (5 slots).
        for (int slot = 0; slot < 5; slot++) {
            CHECK(bm_gpu_cluster_kmeans_fit(
                      rc, n, k, d, (__bridge void *)(slot == 0 ? px : sx),
                      (__bridge void *)(slot == 1 ? pci : sci),
                      (__bridge void *)(slot == 2 ? pco : sco),
                      (__bridge void *)(slot == 3 ? pl : sl),
                      (__bridge void *)(slot == 4 ? pm : sm), &kp,
                      NULL) == BM_ERR_ARG);
        }
        // kmeans_pp (3 slots).
        for (int slot = 0; slot < 3; slot++) {
            CHECK(bm_gpu_cluster_kmeans_pp(
                      rc, n, k, d, (__bridge void *)(slot == 0 ? px : sx),
                      (__bridge void *)(slot == 1 ? pco : sco),
                      (__bridge void *)(slot == 2 ? pidx : sidx), NULL,
                      NULL) == BM_ERR_ARG);
        }
        // gmm_em (7 slots).
        for (int slot = 0; slot < 7; slot++) {
            CHECK(bm_gpu_cluster_gmm_em(
                      rc, n, k, d, (__bridge void *)(slot == 0 ? px : sx),
                      (__bridge void *)(slot == 1 ? pwi : swi),
                      (__bridge void *)(slot == 2 ? pci : sci),
                      (__bridge void *)(slot == 3 ? pvi : svi),
                      (__bridge void *)(slot == 4 ? pwo : swo),
                      (__bridge void *)(slot == 5 ? pmo : smo),
                      (__bridge void *)(slot == 6 ? pvo : svo), &gp,
                      NULL) == BM_ERR_ARG);
        }
        // logreg_grad (5 slots).
        for (int slot = 0; slot < 5; slot++) {
            CHECK(bm_gpu_cluster_logreg_grad(
                      rc, n, d, (__bridge void *)(slot == 0 ? px : sx),
                      (__bridge void *)(slot == 1 ? py : sy),
                      (__bridge void *)(slot == 2 ? pw : sw), 0.1f,
                      (__bridge void *)(slot == 3 ? pgw : sgw),
                      (__bridge void *)(slot == 4 ? psc : ssc), &lp,
                      NULL) == BM_ERR_ARG);
        }
        // logreg_fit (4 slots).
        float bo = 0.0f;
        for (int slot = 0; slot < 4; slot++) {
            CHECK(bm_gpu_cluster_logreg_fit(
                      rc, n, d, (__bridge void *)(slot == 0 ? px : sx),
                      (__bridge void *)(slot == 1 ? py : sy),
                      (__bridge void *)(slot == 2 ? pw : sw), 0.0f,
                      (__bridge void *)(slot == 3 ? pgw : sgw), &bo, &lp,
                      NULL) == BM_ERR_ARG);
        }
    }

    // All-private clean support under BM_CLUSTER_GPU and BM_CLUSTER_AUTO.
    bm_gpu_cluster *ok_ctxs[2] = {c_gpu, c_auto};
    uint32_t *rb_lbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    float *rb_gw = (float *)malloc((size_t)d * sizeof(float));
    float rb_sc[2] = {0.0f, 0.0f};
    for (int ci_m = 0; ci_m < 2; ci_m++) {
        bm_gpu_cluster *oc = ok_ctxs[ci_m];
        bm_cluster_kmeans_info ki = {0};
        CHECK(bm_gpu_cluster_kmeans_assign(
                  oc, n, k, d, (__bridge void *)px, (__bridge void *)pci,
                  (__bridge void *)pl, (__bridge void *)pm, NULL,
                  &ki) == BM_OK);
        readback_private(dev, queue, pl, rb_lbl, (size_t)n * 4u);
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(rb_lbl[i] == rlbl[i]);
        }

        CHECK(bm_gpu_cluster_kmeans_fit(
                  oc, n, k, d, (__bridge void *)px, (__bridge void *)pci,
                  (__bridge void *)pco, (__bridge void *)pl,
                  (__bridge void *)pm, &kp, &ki) == BM_OK);

        CHECK(bm_gpu_cluster_kmeans_pp(oc, n, k, d, (__bridge void *)px,
                                       (__bridge void *)pco,
                                       (__bridge void *)pidx, NULL,
                                       &ki) == BM_OK);

        bm_cluster_gmm_info gi = {0};
        CHECK(bm_gpu_cluster_gmm_em(
                  oc, n, k, d, (__bridge void *)px, (__bridge void *)pwi,
                  (__bridge void *)pci, (__bridge void *)pvi,
                  (__bridge void *)pwo, (__bridge void *)pmo,
                  (__bridge void *)pvo, &gp, &gi) == BM_OK);
        CHECK(fabs(gi.log_likelihood - ref_ll) <= 2e-3 * (1.0 + fabs(ref_ll)));

        bm_cluster_logreg_info li = {0};
        CHECK(bm_gpu_cluster_logreg_grad(
                  oc, n, d, (__bridge void *)px, (__bridge void *)py,
                  (__bridge void *)pw, 0.1f, (__bridge void *)pgw,
                  (__bridge void *)psc, &lp, &li) == BM_OK);
        readback_private(dev, queue, pgw, rb_gw, (size_t)d * 4u);
        readback_private(dev, queue, psc, rb_sc, 8u);
        CHECK(fabs((double)rb_sc[0] - rl) <= 2e-4 * (1.0 + fabs(rl)));
        for (uint32_t q = 0u; q < d; q++) {
            CHECK(fabs((double)rb_gw[q] - rgw[q]) <=
                  5e-4 * (1.0 + fabs(rgw[q])));
        }

        float bo = 0.0f;
        CHECK(bm_gpu_cluster_logreg_fit(
                  oc, n, d, (__bridge void *)px, (__bridge void *)py, NULL,
                  0.0f, (__bridge void *)pgw, &bo, &lp, &li) == BM_OK);
    }

    // All-private clean support across ALL FOUR _encode APIs in ONE CB!
    id<MTLCommandBuffer> cb = [queue commandBuffer];
    CHECK(bm_gpu_cluster_kmeans_assign_encode(
              c_gpu, (__bridge void *)cb, n, k, d, (__bridge void *)px, 0u,
              (__bridge void *)pci, 0u, (__bridge void *)pl, 0u,
              (__bridge void *)pm, 0u, NULL) == BM_OK);
    CHECK(bm_gpu_cluster_kmeans_fit_encode(
              c_gpu, (__bridge void *)cb, n, k, d, (__bridge void *)px, 0u,
              (__bridge void *)pci, 0u, (__bridge void *)pco, 0u, NULL, 0u,
              NULL, 0u, &kp) == BM_OK);
    CHECK(bm_gpu_cluster_gmm_em_encode(
              c_gpu, (__bridge void *)cb, n, k, d, (__bridge void *)px, 0u,
              (__bridge void *)pwi, 0u, (__bridge void *)pci, 0u,
              (__bridge void *)pvi, 0u, (__bridge void *)pwo, 0u,
              (__bridge void *)pmo, 0u, (__bridge void *)pvo, 0u,
              (__bridge void *)pll, 0u, &gp) == BM_OK);
    CHECK(bm_gpu_cluster_logreg_grad_encode(
              c_gpu, (__bridge void *)cb, n, d, (__bridge void *)px, 0u,
              (__bridge void *)py, 0u, (__bridge void *)pw, 0u, 0.1f,
              (__bridge void *)pgw, 0u, (__bridge void *)psc, 0u,
              &lp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);
    float rb_ll = 0.0f;
    readback_private(dev, queue, pll, &rb_ll, 4u);
    CHECK(fabs((double)rb_ll - ref_ll) <= 2e-3 * (1.0 + fabs(ref_ll)));

    // FP64 + private under BM_CLUSTER_AUTO returns BM_ERR_UNSUPPORTED (with
    // properly FP64-sized buffers!), while FP64 + shared under AUTO routes to
    // Dual-SME2 CPU and returns BM_OK!
    id<MTLBuffer> px64 =
        make_private_buf(dev, queue, NULL, (size_t)n * d * sizeof(double));
    id<MTLBuffer> pci64 =
        make_private_buf(dev, queue, NULL, (size_t)k * d * sizeof(double));
    id<MTLBuffer> sx64 =
        make_shared_buf(dev, xd, (size_t)n * d * sizeof(double));
    id<MTLBuffer> sci64 =
        make_shared_buf(dev, cid, (size_t)k * d * sizeof(double));
    bm_cluster_kmeans_params kp64 = {.dtype = BM_CLUSTER_F64};
    CHECK(bm_gpu_cluster_kmeans_assign(
              c_auto, n, k, d, (__bridge void *)px64, (__bridge void *)pci64,
              (__bridge void *)pl, NULL, &kp64,
              NULL) == BM_ERR_UNSUPPORTED);
    CHECK(bm_gpu_cluster_kmeans_assign(
              c_auto, n, k, d, (__bridge void *)sx64, (__bridge void *)sci64,
              (__bridge void *)sl, NULL, &kp64, NULL) == BM_OK);
    const uint32_t *auto64_lbl = (const uint32_t *)sl.contents;
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(auto64_lbl[i] == rlbl[i]);
    }

    free(rb_lbl);
    free(rb_gw);
    free(x);
    free(ci);
    free(wi);
    free(vi);
    free(y);
    free(w);
    free(xd);
    free(cid);
    free(wid);
    free(vid);
    free(wod);
    free(mod);
    free(vod);
    free(yd);
    free(wd);
    free(rgw);
    free(rlbl);
    free(rmd);
    bm_gpu_cluster_free(c_cpu);
    bm_gpu_cluster_free(c_het);
    bm_gpu_cluster_free(c_gpu);
    bm_gpu_cluster_free(c_auto);
}

static void test_hw_apple_parity(id<MTLDevice> dev, id<MTLCommandQueue> queue)
{
    bm_gpu_cluster *ctx = NULL;
    char msg[256];
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_GPU, &ctx, msg,
                                sizeof msg) == BM_OK);

    // 1. K-Means assign parity vs Accelerate cblas_sgemm & MPSGraph.
    const uint32_t n = 256u, k = 32u, d = 64u;
    float *x = (float *)malloc((size_t)n * d * sizeof(float));
    float *c = (float *)malloc((size_t)k * d * sizeof(float));
    make_clustered_f32(n, k, d, 77000ull, 0.0f, 0.4f, x, c);

    // Accelerate cblas_sgemm distance matrix: ||x||^2 + ||c||^2 - 2 X C^T.
    float *dist_mat = (float *)malloc((size_t)n * k * sizeof(float));
    cblas_sgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)k, (int)d,
                -2.0f, x, (int)d, c, (int)d, 0.0f, dist_mat, (int)k);
    float *xn2 = (float *)malloc((size_t)n * sizeof(float));
    float *cn2 = (float *)malloc((size_t)k * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) {
        vDSP_dotpr(x + (size_t)i * d, 1, x + (size_t)i * d, 1, &xn2[i], d);
    }
    for (uint32_t j = 0u; j < k; j++) {
        vDSP_dotpr(c + (size_t)j * d, 1, c + (size_t)j * d, 1, &cn2[j], d);
    }
    uint32_t *acc_lbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) {
        float best = INFINITY;
        uint32_t bk = 0u;
        for (uint32_t j = 0u; j < k; j++) {
            float dv = xn2[i] + cn2[j] + dist_mat[(size_t)i * k + j];
            if (dv < best) {
                best = dv;
                bk = j;
            }
        }
        acc_lbl[i] = bk;
    }

    // Baremetal GPU assign.
    id<MTLBuffer> bx = make_shared_buf(dev, x, (size_t)n * d * 4u);
    id<MTLBuffer> bc = make_shared_buf(dev, c, (size_t)k * d * 4u);
    id<MTLBuffer> bl = make_shared_buf(dev, NULL, (size_t)n * 4u);
    CHECK(bm_gpu_cluster_kmeans_assign(ctx, n, k, d, (__bridge void *)bx,
                                       (__bridge void *)bc, (__bridge void *)bl,
                                       NULL, NULL, NULL) == BM_OK);
    const uint32_t *gl = (const uint32_t *)bl.contents;
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(gl[i] == acc_lbl[i]);
    }

    // MPSGraph K-Means assign parity.
    @autoreleasepool {
        MPSGraph *g = [MPSGraph new];
        MPSGraphTensor *tx =
            [g placeholderWithShape:@[ @(n), @(d) ]
                           dataType:MPSDataTypeFloat32
                               name:@"x"];
        MPSGraphTensor *tc =
            [g placeholderWithShape:@[ @(k), @(d) ]
                           dataType:MPSDataTypeFloat32
                               name:@"c"];
        MPSGraphTensor *tct = [g transposeTensor:tc
                                       dimension:0
                                   withDimension:1
                                            name:nil];
        MPSGraphTensor *tmm = [g matrixMultiplicationWithPrimaryTensor:tx
                                                       secondaryTensor:tct
                                                                  name:nil];
        MPSGraphTensor *tx2 =
            [g reductionSumWithTensor:[g squareWithTensor:tx name:nil]
                                 axis:1
                                 name:nil];
        MPSGraphTensor *tc2 = [g reshapeTensor:
            [g reductionSumWithTensor:[g squareWithTensor:tc name:nil]
                                 axis:1
                                 name:nil]
                                     withShape:@[ @1, @(k) ]
                                          name:nil];
        MPSGraphTensor *tm2 =
            [g constantWithScalar:-2.0 dataType:MPSDataTypeFloat32];
        MPSGraphTensor *td = [g additionWithPrimaryTensor:
            [g additionWithPrimaryTensor:tx2 secondaryTensor:tc2 name:nil]
                                          secondaryTensor:
            [g multiplicationWithPrimaryTensor:tmm secondaryTensor:tm2 name:nil]
                                                     name:nil];
        MPSGraphTensor *targmin =
            [g reductionArgMinimumWithTensor:td axis:1 name:nil];

        MPSGraphTensorData *dx =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:bx
                                                    shape:@[ @(n), @(d) ]
                                                 dataType:MPSDataTypeFloat32];
        MPSGraphTensorData *dc =
            [[MPSGraphTensorData alloc] initWithMTLBuffer:bc
                                                    shape:@[ @(k), @(d) ]
                                                 dataType:MPSDataTypeFloat32];
        NSDictionary<MPSGraphTensor *, MPSGraphTensorData *> *res =
            [g runWithMTLCommandQueue:queue
                                feeds:@{tx : dx, tc : dc}
                        targetTensors:@[ targmin ]
                     targetOperations:nil];
        int32_t *mlbl = (int32_t *)malloc((size_t)n * sizeof(int32_t));
        [res[targmin].mpsndarray readBytes:mlbl strideBytes:NULL];
        for (uint32_t i = 0u; i < n; i++) {
            CHECK((uint32_t)mlbl[i] == gl[i]);
        }
        free(mlbl);
    }

    // 2. FP64 K-Means assign parity vs Accelerate cblas_dgemm.
    double *xd = (double *)malloc((size_t)n * d * sizeof(double));
    double *cd = (double *)malloc((size_t)k * d * sizeof(double));
    make_clustered_f64(n, k, d, 77001ull, 0.0, 0.4, xd, cd);
    double *dmat = (double *)malloc((size_t)n * k * sizeof(double));
    cblas_dgemm(CblasRowMajor, CblasNoTrans, CblasTrans, (int)n, (int)k, (int)d,
                -2.0, xd, (int)d, cd, (int)d, 0.0, dmat, (int)k);
    uint32_t *bm64_lbl = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
    bm_cluster_kmeans_params kp64 = {.dtype = BM_CLUSTER_F64};
    CHECK(bm_cpu_cluster_kmeans_assign(n, k, d, xd, cd, bm64_lbl, NULL, &kp64,
                                       NULL) == BM_OK);
    for (uint32_t i = 0u; i < n; i++) {
        double x2 = 0.0;
        vDSP_dotprD(xd + (size_t)i * d, 1, xd + (size_t)i * d, 1, &x2, d);
        double best = INFINITY;
        uint32_t bk = 0u;
        for (uint32_t j = 0u; j < k; j++) {
            double c2 = 0.0;
            vDSP_dotprD(cd + (size_t)j * d, 1, cd + (size_t)j * d, 1, &c2, d);
            double dv = x2 + c2 + dmat[(size_t)i * k + j];
            if (dv < best) {
                best = dv;
                bk = j;
            }
        }
        CHECK(bm64_lbl[i] == bk);
    }

    // 3. Logistic regression gradient parity vs Accelerate cblas_sgemv.
    float *y = (float *)malloc((size_t)n * sizeof(float));
    float *w = (float *)malloc((size_t)d * sizeof(float));
    float *z = (float *)malloc((size_t)n * sizeof(float));
    float *r = (float *)malloc((size_t)n * sizeof(float));
    float *agw = (float *)malloc((size_t)d * sizeof(float));
    uint64_t s = 77002ull;
    for (uint32_t q = 0u; q < d; q++) {
        w[q] = (float)(0.15 * rng_normal(&s));
    }
    for (uint32_t i = 0u; i < n; i++) {
        y[i] = (float)(i & 1u);
    }
    cblas_sgemv(CblasRowMajor, CblasNoTrans, (int)n, (int)d, 1.0f, x, (int)d, w,
                1, 0.0f, z, 1);
    for (uint32_t i = 0u; i < n; i++) {
        float zi = z[i] + 0.2f;
        float p = 1.0f / (1.0f + expf(-zi));
        r[i] = p - y[i];
    }
    cblas_sgemv(CblasRowMajor, CblasTrans, (int)n, (int)d, 1.0f / (float)n, x,
                (int)d, r, 1, 0.0f, agw, 1);
    for (uint32_t q = 0u; q < d; q++) {
        agw[q] += 0.05f * w[q];
    }

    id<MTLBuffer> by = make_shared_buf(dev, y, (size_t)n * 4u);
    id<MTLBuffer> bw = make_shared_buf(dev, w, (size_t)d * 4u);
    id<MTLBuffer> bgw = make_shared_buf(dev, NULL, (size_t)d * 4u);
    bm_cluster_logreg_params lp = {.lambda = 0.05};
    CHECK(bm_gpu_cluster_logreg_grad(ctx, n, d, (__bridge void *)bx,
                                     (__bridge void *)by, (__bridge void *)bw,
                                     0.2f, (__bridge void *)bgw, NULL, &lp,
                                     NULL) == BM_OK);
    const float *ggw = (const float *)bgw.contents;
    for (uint32_t q = 0u; q < d; q++) {
        CHECK(fabsf(ggw[q] - agw[q]) <= 1e-4f * (1.0f + fabsf(agw[q])));
    }

    free(x);
    free(c);
    free(dist_mat);
    free(xn2);
    free(cn2);
    free(acc_lbl);
    free(xd);
    free(cd);
    free(dmat);
    free(bm64_lbl);
    free(y);
    free(w);
    free(z);
    free(r);
    free(agw);
    bm_gpu_cluster_free(ctx);
}

// 4-caller shared-handle GPU + HETERO + _encode concurrency stress for TSan.
typedef struct hw_stress_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> queue;
    bm_gpu_cluster *gpu_ctx;
    bm_gpu_cluster *het_ctx;
    uint32_t tid;
    int ok;
} hw_stress_arg;

static void *hw_stress_fn(void *vp)
{
    hw_stress_arg *a = (hw_stress_arg *)vp;
    @autoreleasepool {
        const uint32_t n = 131u, k = 19u, d = 37u;
        float *x = (float *)malloc((size_t)n * d * sizeof(float));
        float *ci = (float *)malloc((size_t)k * d * sizeof(float));
        float *wi = (float *)malloc((size_t)k * sizeof(float));
        float *vi = (float *)malloc((size_t)k * d * sizeof(float));
        float *y = (float *)malloc((size_t)n * sizeof(float));
        float *w = (float *)calloc(d, sizeof(float));
        make_clustered_f32(n, k, d, 88000ull + a->tid, 0.0f, 0.5f, x, ci);
        for (uint32_t c = 0u; c < k; c++) {
            wi[c] = 1.0f / (float)k;
        }
        for (size_t i = 0u; i < (size_t)k * d; i++) {
            vi[i] = 1.0f;
        }
        for (uint32_t i = 0u; i < n; i++) {
            y[i] = (float)(i & 1u);
        }

        id<MTLBuffer> bx = make_shared_buf(a->dev, x, (size_t)n * d * 4u);
        id<MTLBuffer> bci = make_shared_buf(a->dev, ci, (size_t)k * d * 4u);
        id<MTLBuffer> bco = make_shared_buf(a->dev, NULL, (size_t)k * d * 4u);
        id<MTLBuffer> bl = make_shared_buf(a->dev, NULL, (size_t)n * 4u);
        id<MTLBuffer> bwi = make_shared_buf(a->dev, wi, (size_t)k * 4u);
        id<MTLBuffer> bvi = make_shared_buf(a->dev, vi, (size_t)k * d * 4u);
        id<MTLBuffer> bwo = make_shared_buf(a->dev, NULL, (size_t)k * 4u);
        id<MTLBuffer> bmo = make_shared_buf(a->dev, NULL, (size_t)k * d * 4u);
        id<MTLBuffer> bvo = make_shared_buf(a->dev, NULL, (size_t)k * d * 4u);
        id<MTLBuffer> by = make_shared_buf(a->dev, y, (size_t)n * 4u);
        id<MTLBuffer> bw = make_shared_buf(a->dev, w, (size_t)d * 4u);
        id<MTLBuffer> bgw = make_shared_buf(a->dev, NULL, (size_t)d * 4u);

        bm_cluster_kmeans_params kp = {.max_iters = 2u,
                                       .threads = 2u,
                                       .flags = BM_CLUSTER_KM_FIXED_ITERS};
        bm_cluster_gmm_params gp = {.max_iters = 1u,
                                    .threads = 2u,
                                    .flags = BM_CLUSTER_GMM_FIXED_ITERS};
        bm_cluster_logreg_params lp = {.lambda = 0.01, .threads = 2u};

        int ok = 1;
        for (int rep = 0; rep < 3; rep++) {
            if (bm_gpu_cluster_kmeans_assign(
                    a->gpu_ctx, n, k, d, (__bridge void *)bx,
                    (__bridge void *)bci, (__bridge void *)bl, NULL, &kp,
                    NULL) != BM_OK) {
                ok = 0;
            }
            if (bm_gpu_cluster_kmeans_fit(
                    a->het_ctx, n, k, d, (__bridge void *)bx,
                    (__bridge void *)bci, (__bridge void *)bco,
                    (__bridge void *)bl, NULL, &kp, NULL) != BM_OK) {
                ok = 0;
            }
            if (bm_gpu_cluster_gmm_em(
                    a->het_ctx, n, k, d, (__bridge void *)bx,
                    (__bridge void *)bwi, (__bridge void *)bci,
                    (__bridge void *)bvi, (__bridge void *)bwo,
                    (__bridge void *)bmo, (__bridge void *)bvo, &gp,
                    NULL) != BM_OK) {
                ok = 0;
            }
            if (bm_gpu_cluster_logreg_grad(
                    a->gpu_ctx, n, d, (__bridge void *)bx, (__bridge void *)by,
                    (__bridge void *)bw, 0.0f, (__bridge void *)bgw, NULL, &lp,
                    NULL) != BM_OK) {
                ok = 0;
            }
            id<MTLCommandBuffer> cb = [a->queue commandBuffer];
            if (bm_gpu_cluster_kmeans_assign_encode(
                    a->gpu_ctx, (__bridge void *)cb, n, k, d,
                    (__bridge void *)bx, 0u, (__bridge void *)bci, 0u,
                    (__bridge void *)bl, 0u, NULL, 0u, NULL) != BM_OK) {
                ok = 0;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                ok = 0;
            }
        }
        a->ok = ok;
        free(x);
        free(ci);
        free(wi);
        free(vi);
        free(y);
        free(w);
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> queue)
{
    bm_gpu_cluster *gpu_ctx = NULL, *het_ctx = NULL;
    char msg[256];
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_GPU, &gpu_ctx, msg,
                                sizeof msg) == BM_OK);
    CHECK(bm_gpu_cluster_create((__bridge void *)dev, (__bridge void *)queue,
                                BM_CLUSTER_HETERO, &het_ctx, msg,
                                sizeof msg) == BM_OK);

    pthread_t th[4];
    hw_stress_arg args[4];
    for (uint32_t t = 0u; t < 4u; t++) {
        args[t].dev = dev;
        args[t].queue = queue;
        args[t].gpu_ctx = gpu_ctx;
        args[t].het_ctx = het_ctx;
        args[t].tid = t;
        args[t].ok = 0;
        CHECK(pthread_create(&th[t], NULL, hw_stress_fn, &args[t]) == 0);
    }
    for (uint32_t t = 0u; t < 4u; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].ok == 1);
    }

    bm_gpu_cluster_free(gpu_ctx);
    bm_gpu_cluster_free(het_ctx);
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "No Metal device available\n");
            g_failures++;
            return;
        }
        id<MTLCommandQueue> queue = [dev newCommandQueue];
        CHECK(queue != nil);
        test_hw_lifecycle(dev, queue);
        test_hw_modes_and_tiers(dev, queue);
        test_hw_hetero_splits(dev, queue);
        test_hw_encode_and_offsets(dev, queue);
        test_hw_private_matrix(dev, queue);
        test_hw_auto_cpu_bands(dev, queue);
        test_hw_auto_other_routing(dev, queue);
        test_hw_apple_parity(dev, queue);
        test_hw_tsan_stress(dev, queue);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
    } else {
        test_validation();
        test_cpu_kmeans_all();
        test_cpu_gmm_all();
        test_cpu_logreg_all();
        test_cpu_tsan_stress();
    }
    if (g_failures > 0) {
        fprintf(stderr, "test_cluster FAILED (%d failures)\n", g_failures);
        return 1;
    }
    printf("test_cluster (%s) OK\n",
           (argc > 1 && strcmp(argv[1], "hw") == 0) ? "hw" : "cpu");
    return 0;
}
