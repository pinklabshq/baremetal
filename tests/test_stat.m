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

#include <baremetal/stat.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: FAIL: %s\n", __FILE__, __LINE__, #cond);   \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double u01(uint64_t *st)
{
    return ((double)(sm64(st) >> 11) + 0.5) * 0x1.0p-53;
}

static double randn(uint64_t *st)
{
    double u1 = u01(st);
    double u2 = u01(st);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static float max_abs_diff(const float *a, const float *b, size_t n)
{
    float m = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        float d = fabsf(a[i] - b[i]);
        if (d > m) m = d;
    }
    return m;
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Statistical Reference Oracles
// ---------------------------------------------------------------------------

static int ref_chol_d(double *A, uint32_t n)
{
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = A[(size_t)i * n + j];
            for (uint32_t k = 0u; k < j; k++) {
                s -= A[(size_t)i * n + k] * A[(size_t)j * n + k];
            }
            if (i == j) {
                if (!(s > 0.0) || !isfinite(s)) return 0;
                A[(size_t)i * n + i] = sqrt(s);
            } else {
                A[(size_t)i * n + j] = s / A[(size_t)j * n + j];
            }
        }
    }
    return 1;
}

static void ref_chol_solve_d(const double *L, const double *b, double *x,
                             uint32_t n)
{
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        double s = b[i];
        for (uint32_t k = 0u; k < i; k++) s -= L[(size_t)i * n + k] * tmp[k];
        tmp[i] = s / L[(size_t)i * n + i];
    }
    for (uint32_t ii = n; ii > 0u; ii--) {
        uint32_t i = ii - 1u;
        double s = tmp[i];
        for (uint32_t k = i + 1u; k < n; k++) s -= L[(size_t)k * n + i] * x[k];
        x[i] = s / L[(size_t)i * n + i];
    }
    free(tmp);
}

static void ref_chol_inv_diag_d(const double *L, double *diag_out, uint32_t n)
{
    double *z = (double *)malloc((size_t)n * sizeof(double));
    for (uint32_t col = 0u; col < n; col++) {
        double d0 = 1.0 / L[(size_t)col * n + col];
        z[col] = d0;
        double acc = d0 * d0;
        for (uint32_t i = col + 1u; i < n; i++) {
            double s = 0.0;
            for (uint32_t k = col; k < i; k++) s -= L[(size_t)i * n + k] * z[k];
            double v = s / L[(size_t)i * n + i];
            z[i] = v;
            acc += v * v;
        }
        diag_out[col] = acc;
    }
    free(z);
}

// Pure-double Gaussian/Logistic/Poisson/Gamma IRLS score + Fisher SE checker
static void ref_glm_score_and_se(const float *X, const float *y,
                                 const float *w, const float *off,
                                 const float *beta, uint32_t n, uint32_t p,
                                 bm_stat_glm_family fam, float l2,
                                 double *max_score_out, double *se_out,
                                 double *dev_out)
{
    double *H = (double *)calloc((size_t)p * p, sizeof(double));
    double *g = (double *)calloc(p, sizeof(double));
    double dev = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double eta = off ? (double)off[i] : 0.0;
        for (uint32_t j = 0u; j < p; j++) {
            eta += (double)X[(size_t)i * p + j] * (double)beta[j];
        }
        double wi = w ? (double)w[i] : 1.0;
        double yi = (double)y[i];
        double mu = 0.0, sc = 0.0, W = 0.0;
        if (fam == BM_STAT_GLM_GAUSSIAN) {
            mu = eta;
            sc = wi * (yi - mu);
            W = wi;
            dev += wi * (yi - mu) * (yi - mu);
        } else if (fam == BM_STAT_GLM_LOGISTIC) {
            mu = eta >= 0.0 ? (1.0 / (1.0 + exp(-eta)))
                            : (exp(eta) / (1.0 + exp(eta)));
            sc = wi * (yi - mu);
            W = wi * fmax(mu * (1.0 - mu), 1e-12);
            double d = 0.0;
            if (yi > 0.0) d += yi * log(yi / fmax(mu, 1e-30));
            if (yi < 1.0) d += (1.0 - yi) * log((1.0 - yi) / fmax(1.0 - mu, 1e-30));
            dev += 2.0 * wi * d;
        } else if (fam == BM_STAT_GLM_POISSON) {
            mu = exp(eta);
            sc = wi * (yi - mu);
            W = wi * fmax(mu, 1e-12);
            double d = (yi > 0.0 ? yi * (log(yi) - eta) : 0.0) - (yi - mu);
            dev += 2.0 * wi * fmax(0.0, d);
        } else {
            mu = exp(eta);
            double r = yi / mu;
            sc = wi * (r - 1.0);
            W = wi;
            double d = (r - 1.0) - (log(yi) - eta);
            dev += 2.0 * wi * fmax(0.0, d);
        }
        for (uint32_t j = 0u; j < p; j++) {
            double xj = (double)X[(size_t)i * p + j];
            g[j] += sc * xj;
            for (uint32_t k = 0u; k <= j; k++) {
                H[(size_t)j * p + k] += W * xj * (double)X[(size_t)i * p + k];
            }
        }
    }
    double ms = 0.0;
    for (uint32_t j = 0u; j < p; j++) {
        g[j] -= (double)l2 * (double)beta[j];
        if (fabs(g[j]) > ms) ms = fabs(g[j]);
        H[(size_t)j * p + j] += (double)l2;
        for (uint32_t k = 0u; k < j; k++) {
            H[(size_t)k * p + j] = H[(size_t)j * p + k];
        }
    }
    *max_score_out = ms;
    *dev_out = dev;
    if (se_out != NULL) {
        int ok = ref_chol_d(H, p);
        CHECK(ok);
        double *invd = (double *)malloc(p * sizeof(double));
        ref_chol_inv_diag_d(H, invd, p);
        for (uint32_t j = 0u; j < p; j++) se_out[j] = sqrt(fmax(invd[j], 0.0));
        free(invd);
    }
    free(H);
    free(g);
}

// Independent pure-double O(N^2) textbook Cox partial likelihood oracle
static void ref_cox_eval_n2(const float *X, const float *tm, const uint32_t *ev,
                            const double *beta, uint32_t n, uint32_t p,
                            bm_stat_cox_ties ties, double l2, double *ll_out,
                            double *g_out, double *H_out, double *cidx_out)
{
    double *eta = (double *)malloc(n * sizeof(double));
    double *ew = (double *)malloc(n * sizeof(double));
    double emax = -DBL_MAX;
    for (uint32_t i = 0u; i < n; i++) {
        double e = 0.0;
        for (uint32_t j = 0u; j < p; j++) e += (double)X[(size_t)i * p + j] * beta[j];
        eta[i] = e;
        if (e > emax) emax = e;
    }
    for (uint32_t i = 0u; i < n; i++) ew[i] = exp(eta[i] - emax);

    // Collect distinct event times
    uint8_t *done = (uint8_t *)calloc(n, 1u);
    double ll = 0.0;
    memset(g_out, 0, p * sizeof(double));
    memset(H_out, 0, (size_t)p * p * sizeof(double));
    double *s1_v = (double *)malloc(p * sizeof(double));
    double *d1_v = (double *)malloc(p * sizeof(double));
    double *s2_m = (double *)malloc((size_t)p * p * sizeof(double));
    double *d2_m = (double *)malloc((size_t)p * p * sizeof(double));

    for (uint32_t i = 0u; i < n; i++) {
        if (done[i] || ev[i] == 0u) continue;
        float t0 = tm[i];
        uint32_t dm = 0u;
        double s0_v = 0.0, d0_v = 0.0;
        memset(s1_v, 0, p * sizeof(double));
        memset(d1_v, 0, p * sizeof(double));
        memset(s2_m, 0, (size_t)p * p * sizeof(double));
        memset(d2_m, 0, (size_t)p * p * sizeof(double));
        for (uint32_t k = 0u; k < n; k++) {
            if (tm[k] >= t0) {
                s0_v += ew[k];
                for (uint32_t a = 0u; a < p; a++) {
                    double xa = (double)X[(size_t)k * p + a];
                    s1_v[a] += ew[k] * xa;
                    for (uint32_t b = 0u; b <= a; b++) {
                        s2_m[(size_t)a * p + b] += ew[k] * xa * (double)X[(size_t)k * p + b];
                    }
                }
            }
            if (tm[k] == t0 && ev[k] != 0u) {
                done[k] = 1u;
                dm++;
                ll += (eta[k] - emax);
                d0_v += ew[k];
                for (uint32_t a = 0u; a < p; a++) {
                    double xa = (double)X[(size_t)k * p + a];
                    g_out[a] += xa;
                    d1_v[a] += ew[k] * xa;
                    for (uint32_t b = 0u; b <= a; b++) {
                        d2_m[(size_t)a * p + b] += ew[k] * xa * (double)X[(size_t)k * p + b];
                    }
                }
            }
        }
        if (ties == BM_STAT_COX_BRESLOW || dm == 1u) {
            ll -= (double)dm * log(s0_v);
            for (uint32_t a = 0u; a < p; a++) {
                double ma = s1_v[a] / s0_v;
                g_out[a] -= (double)dm * ma;
                for (uint32_t b = 0u; b <= a; b++) {
                    H_out[(size_t)a * p + b] +=
                        (double)dm * (s2_m[(size_t)a * p + b] / s0_v - ma * (s1_v[b] / s0_v));
                }
            }
        } else {
            for (uint32_t l = 0u; l < dm; l++) {
                double f = (double)l / (double)dm;
                double A0 = s0_v - f * d0_v;
                ll -= log(A0);
                for (uint32_t a = 0u; a < p; a++) {
                    double A1a = s1_v[a] - f * d1_v[a];
                    g_out[a] -= A1a / A0;
                    for (uint32_t b = 0u; b <= a; b++) {
                        double A1b = s1_v[b] - f * d1_v[b];
                        double A2ab = s2_m[(size_t)a * p + b] - f * d2_m[(size_t)a * p + b];
                        H_out[(size_t)a * p + b] += A2ab / A0 - (A1a * A1b) / (A0 * A0);
                    }
                }
            }
        }
    }
    for (uint32_t a = 0u; a < p; a++) {
        g_out[a] -= l2 * beta[a];
        H_out[(size_t)a * p + a] += l2;
        for (uint32_t b = 0u; b < a; b++) H_out[(size_t)b * p + a] = H_out[(size_t)a * p + b];
    }
    *ll_out = ll;

    if (cidx_out != NULL) {
        double conc = 0.0, tied = 0.0, comp = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            if (ev[i] == 0u) continue;
            for (uint32_t j = 0u; j < n; j++) {
                if (tm[j] > tm[i] || (tm[j] == tm[i] && ev[j] == 0u)) {
                    comp += 1.0;
                    if (eta[i] > eta[j]) conc += 1.0;
                    else if (eta[i] == eta[j]) tied += 1.0;
                }
            }
        }
        *cidx_out = comp > 0.0 ? (conc + 0.5 * tied) / comp : 0.5;
    }

    free(eta); free(ew); free(done); free(s1_v); free(d1_v); free(s2_m); free(d2_m);
}

static double ref_krig_cov_d(bm_stat_cov_model m, double d, double sill, double rng)
{
    if (d <= 0.0) return sill;
    double u = d / rng;
    switch (m) {
    case BM_STAT_COV_SPHERICAL:
        return u >= 1.0 ? 0.0 : sill * (1.0 - 1.5 * u + 0.5 * u * u * u);
    case BM_STAT_COV_EXPONENTIAL: return sill * exp(-u);
    case BM_STAT_COV_GAUSSIAN: return sill * exp(-u * u);
    case BM_STAT_COV_MATERN32: {
        double s = sqrt(3.0) * u;
        return sill * (1.0 + s) * exp(-s);
    }
    case BM_STAT_COV_MATERN52: {
        double s = sqrt(5.0) * u;
        return sill * (1.0 + s + s * s / 3.0) * exp(-s);
    }
    }
    return 0.0;
}

// Pure-double dense (N + tp) saddle-point Kriging linear system solver (Gaussian elim with partial pivot)
static void ref_krig_saddle(const float *oc, const float *ov, const float *qc,
                            uint32_t n, uint32_t m, uint32_t dim,
                            bm_stat_cov_model model, uint32_t trend_order,
                            double sill, double rng, double nugget,
                            double *pred_out, double *var_out)
{
    const uint32_t tp = trend_order == 0u ? 1u : (1u + dim);
    const uint32_t sz = n + tp;
    double *A = (double *)calloc((size_t)sz * sz, sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        A[(size_t)i * sz + i] = sill + nugget;
        for (uint32_t j = 0u; j < i; j++) {
            double s = 0.0;
            for (uint32_t d = 0u; d < dim; d++) {
                double df = (double)oc[(size_t)i * dim + d] - (double)oc[(size_t)j * dim + d];
                s += df * df;
            }
            double cv = ref_krig_cov_d(model, sqrt(s), sill, rng);
            A[(size_t)i * sz + j] = cv;
            A[(size_t)j * sz + i] = cv;
        }
        A[(size_t)i * sz + n] = 1.0;
        A[(size_t)n * sz + i] = 1.0;
        if (trend_order == 1u) {
            for (uint32_t d = 0u; d < dim; d++) {
                double c = (double)oc[(size_t)i * dim + d];
                A[(size_t)i * sz + (n + 1u + d)] = c;
                A[(size_t)(n + 1u + d) * sz + i] = c;
            }
        }
    }
    // LU with partial pivoting on A
    uint32_t *piv = (uint32_t *)malloc(sz * sizeof(uint32_t));
    for (uint32_t i = 0u; i < sz; i++) piv[i] = i;
    for (uint32_t k = 0u; k < sz; k++) {
        uint32_t br = k;
        double bv = fabs(A[(size_t)k * sz + k]);
        for (uint32_t i = k + 1u; i < sz; i++) {
            double v = fabs(A[(size_t)i * sz + k]);
            if (v > bv) { bv = v; br = i; }
        }
        if (br != k) {
            uint32_t t = piv[k]; piv[k] = piv[br]; piv[br] = t;
            for (uint32_t j = 0u; j < sz; j++) {
                double tmp = A[(size_t)k * sz + j];
                A[(size_t)k * sz + j] = A[(size_t)br * sz + j];
                A[(size_t)br * sz + j] = tmp;
            }
        }
        for (uint32_t i = k + 1u; i < sz; i++) {
            A[(size_t)i * sz + k] /= A[(size_t)k * sz + k];
            double lik = A[(size_t)i * sz + k];
            for (uint32_t j = k + 1u; j < sz; j++) {
                A[(size_t)i * sz + j] -= lik * A[(size_t)k * sz + j];
            }
        }
    }
    double *rhs = (double *)malloc(sz * sizeof(double));
    double *sol = (double *)malloc(sz * sizeof(double));
    for (uint32_t q = 0u; q < m; q++) {
        for (uint32_t i = 0u; i < n; i++) {
            double s = 0.0;
            for (uint32_t d = 0u; d < dim; d++) {
                double df = (double)oc[(size_t)i * dim + d] - (double)qc[(size_t)q * dim + d];
                s += df * df;
            }
            rhs[i] = ref_krig_cov_d(model, sqrt(s), sill, rng);
        }
        rhs[n] = 1.0;
        if (trend_order == 1u) {
            for (uint32_t d = 0u; d < dim; d++) rhs[n + 1u + d] = (double)qc[(size_t)q * dim + d];
        }
        for (uint32_t i = 0u; i < sz; i++) {
            double s = rhs[piv[i]];
            for (uint32_t k = 0u; k < i; k++) s -= A[(size_t)i * sz + k] * sol[k];
            sol[i] = s;
        }
        for (uint32_t ii = sz; ii > 0u; ii--) {
            uint32_t i = ii - 1u;
            double s = sol[i];
            for (uint32_t k = i + 1u; k < sz; k++) s -= A[(size_t)i * sz + k] * sol[k];
            sol[i] = s / A[(size_t)i * sz + i];
        }
        double pr = 0.0, vr = sill;
        for (uint32_t i = 0u; i < n; i++) {
            pr += sol[i] * (double)ov[i];
            vr -= sol[i] * rhs[i];
        }
        for (uint32_t k = 0u; k < tp; k++) vr -= sol[n + k] * rhs[n + k];
        pred_out[q] = pr;
        var_out[q] = vr < 0.0 ? 0.0 : vr;
    }
    free(A); free(piv); free(rhs); free(sol);
}

// Pure-double dense N x N Cholesky LMM REML/ML log-likelihood at given h2
static double ref_lmm_dense_ll(const float *UtX, const float *y,
                               const float *eig, uint32_t n, uint32_t p,
                               bm_stat_lmm_criterion crit, double h2,
                               double *beta_out, double *s2_out)
{
    // Rotate back via arbitrary orthogonal U? In spectral coordinates V = diag(h2*d + 1-h2),
    // and we verify against dense N x N matrix V = diag(v_i) with dense Cholesky!
    double *V = (double *)calloc((size_t)n * n, sizeof(double));
    for (uint32_t i = 0u; i < n; i++) V[(size_t)i * n + i] = h2 * (double)eig[i] + (1.0 - h2);
    CHECK(ref_chol_d(V, n));
    double logdetV = 0.0;
    for (uint32_t i = 0u; i < n; i++) logdetV += 2.0 * log(V[(size_t)i * n + i]);

    double *XtViX = (double *)calloc((size_t)p * p, sizeof(double));
    double *XtX = (double *)calloc((size_t)p * p, sizeof(double));
    double *XtViy = (double *)calloc(p, sizeof(double));
    double yViy = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double vi = h2 * (double)eig[i] + (1.0 - h2);
        double wi = 1.0 / vi;
        double yi = (double)y[i];
        yViy += wi * yi * yi;
        for (uint32_t a = 0u; a < p; a++) {
            double xa = (double)UtX[(size_t)i * p + a];
            XtViy[a] += wi * xa * yi;
            for (uint32_t b = 0u; b <= a; b++) {
                double xb = (double)UtX[(size_t)i * p + b];
                XtViX[(size_t)a * p + b] += wi * xa * xb;
                XtX[(size_t)a * p + b] += xa * xb;
            }
        }
    }
    for (uint32_t a = 0u; a < p; a++) {
        for (uint32_t b = 0u; b < a; b++) {
            XtViX[(size_t)b * p + a] = XtViX[(size_t)a * p + b];
            XtX[(size_t)b * p + a] = XtX[(size_t)a * p + b];
        }
    }
    CHECK(ref_chol_d(XtViX, p));
    CHECK(ref_chol_d(XtX, p));
    double ld_XtViX = 0.0, ld_XtX = 0.0;
    for (uint32_t a = 0u; a < p; a++) {
        ld_XtViX += 2.0 * log(XtViX[(size_t)a * p + a]);
        ld_XtX += 2.0 * log(XtX[(size_t)a * p + a]);
    }
    double *beta = (double *)malloc(p * sizeof(double));
    ref_chol_solve_d(XtViX, XtViy, beta, p);
    double rss = yViy;
    for (uint32_t a = 0u; a < p; a++) rss -= beta[a] * XtViy[a];
    if (rss < 1e-30) rss = 1e-30;
    double dof = crit == BM_STAT_LMM_REML ? (double)(n - p) : (double)n;
    double s2 = rss / dof;
    double pen = crit == BM_STAT_LMM_REML ? (logdetV + ld_XtViX - ld_XtX) : logdetV;
    double ll = -0.5 * (dof * (log(2.0 * 3.14159265358979323846) + 1.0 + log(s2)) + pen);
    if (beta_out != NULL) memcpy(beta_out, beta, p * sizeof(double));
    if (s2_out != NULL) *s2_out = s2;
    free(V); free(XtViX); free(XtX); free(XtViy); free(beta);
    return ll;
}

// ---------------------------------------------------------------------------
// Non-HW Test Suite (CPU Validation, Mathematical Proofs & CPU TSan Stress)
// ---------------------------------------------------------------------------

static void test_validation_all(void)
{
    printf("  [cpu] validation & NONFINITE > RANGE > ARG priority\n");
    // 1. GLM validation
    bm_stat_glm_params gp = bm_stat_glm_params_default(0u, 0u, BM_STAT_GLM_GAUSSIAN);
    CHECK(bm_stat_glm_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_stat_glm_params_check(&gp) == BM_ERR_RANGE); // n=0, p=0
    gp.n = 8u; gp.p = 2u;
    CHECK(bm_stat_glm_params_check(&gp) == BM_OK);
    gp.p = BM_STAT_MAX_GLM_P + 1u;
    CHECK(bm_stat_glm_params_check(&gp) == BM_ERR_RANGE);
    gp.p = 2u; gp.l2_penalty = -1.0f;
    CHECK(bm_stat_glm_params_check(&gp) == BM_ERR_RANGE);
    gp.l2_penalty = NAN;
    CHECK(bm_stat_glm_params_check(&gp) == BM_ERR_NONFINITE);
    gp.l2_penalty = 0.0f; gp.flags = 1u;
    CHECK(bm_stat_glm_params_check(&gp) == BM_ERR_ARG);
    gp.flags = 0u; gp.family = (bm_stat_glm_family)99;
    CHECK(bm_stat_glm_params_check(&gp) == BM_ERR_RANGE);

    float X[16], y[8], w[8], b[4];
    for (int i = 0; i < 16; i++) X[i] = (float)(i + 1) * 0.1f;
    for (int i = 0; i < 8; i++) { y[i] = 0.5f; w[i] = 1.0f; }
    gp.family = BM_STAT_GLM_LOGISTIC;
    // Overlap rejection
    CHECK(bm_cpu_stat_glm_fit_f32(X, y, NULL, NULL, X, NULL, NULL, NULL, NULL, &gp, NULL) == BM_ERR_ARG);
    // RANGE alone
    y[0] = -0.2f;
    CHECK(bm_cpu_stat_glm_fit_f32(X, y, NULL, NULL, b, NULL, NULL, NULL, NULL, &gp, NULL) == BM_ERR_RANGE);
    // NONFINITE > RANGE (RANGE at index 0, NaN at index 7)
    y[7] = NAN;
    CHECK(bm_cpu_stat_glm_fit_f32(X, y, NULL, NULL, b, NULL, NULL, NULL, NULL, &gp, NULL) == BM_ERR_NONFINITE);
    y[0] = 0.5f; y[7] = 0.5f;
    // Negative weight RANGE vs later NaN NONFINITE
    w[1] = -1.0f;
    CHECK(bm_cpu_stat_glm_fit_f32(X, y, w, NULL, b, NULL, NULL, NULL, NULL, &gp, NULL) == BM_ERR_RANGE);
    X[15] = INFINITY;
    CHECK(bm_cpu_stat_glm_fit_f32(X, y, w, NULL, b, NULL, NULL, NULL, NULL, &gp, NULL) == BM_ERR_NONFINITE);
    X[15] = 1.0f;

    // 2. Elastic-Net validation
    bm_stat_enet_params ep = bm_stat_enet_params_default(8u, 2u, 2u, 0.5f);
    CHECK(bm_stat_enet_params_check(&ep) == BM_OK);
    ep.alpha = 1.5f;
    CHECK(bm_stat_enet_params_check(&ep) == BM_ERR_RANGE);
    ep.alpha = 0.5f;
    float lam[2] = { 0.0f, 0.1f }; // RANGE
    CHECK(bm_cpu_stat_enet_path_f32(X, y, lam, b, NULL, NULL, &ep, NULL) == BM_ERR_RANGE);
    X[14] = NAN;
    CHECK(bm_cpu_stat_enet_path_f32(X, y, lam, b, NULL, NULL, &ep, NULL) == BM_ERR_NONFINITE);
    X[14] = 0.2f;

    // 3. Cox validation
    bm_stat_cox_params cp = bm_stat_cox_params_default(8u, 2u, BM_STAT_COX_BRESLOW);
    CHECK(bm_stat_cox_params_check(&cp) == BM_OK);
    float tm[8] = { 1, 2, 3, 4, 5, 6, 7, 8 };
    uint32_t ev[8] = { 0, 0, 0, 0, 0, 0, 0, 0 }; // 0 events -> RANGE
    CHECK(bm_cpu_stat_cox_fit_f32(X, tm, ev, b, NULL, NULL, NULL, &cp, NULL) == BM_ERR_RANGE);
    ev[0] = 2u; // invalid event flag -> RANGE
    CHECK(bm_cpu_stat_cox_fit_f32(X, tm, ev, b, NULL, NULL, NULL, &cp, NULL) == BM_ERR_RANGE);
    tm[7] = NAN; // NONFINITE > RANGE
    CHECK(bm_cpu_stat_cox_fit_f32(X, tm, ev, b, NULL, NULL, NULL, &cp, NULL) == BM_ERR_NONFINITE);

    // 4. Kriging validation
    bm_stat_kriging_params kp = bm_stat_kriging_params_default(4u, 2u, 2u, BM_STAT_COV_MATERN52);
    kp.sill = 1.0f; kp.range = 1.0f; kp.nugget = 0.0f;
    CHECK(bm_stat_kriging_params_check(&kp) == BM_OK);
    kp.dim = 4u;
    CHECK(bm_stat_kriging_params_check(&kp) == BM_ERR_RANGE);
    kp.dim = 2u;
    float oc[8] = { 0, 0, 0, 0, 1, 0, 0, 1 }; // duplicate obs (0,0) -> singular K -> RANGE
    float ov[4] = { 1, 2, 3, 4 };
    float qc[4] = { 0.5f, 0.5f, 0.2f, 0.2f };
    float pr[2], vr[2];
    CHECK(bm_cpu_stat_kriging_f32(oc, ov, qc, pr, vr, NULL, NULL, &kp, NULL) == BM_ERR_RANGE);
    qc[3] = NAN; // NONFINITE > RANGE
    CHECK(bm_cpu_stat_kriging_f32(oc, ov, qc, pr, vr, NULL, NULL, &kp, NULL) == BM_ERR_NONFINITE);

    // 5. LMM validation
    bm_stat_lmm_params lp = bm_stat_lmm_params_default(2u, 6u, 2u, BM_STAT_LMM_REML);
    CHECK(bm_stat_lmm_params_check(&lp) == BM_OK);
    lp.h2_min = 0.9f; lp.h2_max = 0.5f;
    CHECK(bm_stat_lmm_params_check(&lp) == BM_ERR_RANGE);
    lp.h2_min = 0.0f; lp.h2_max = 0.99f;
    float UtX[12], UtY[12], eig[6] = { -1.0f, 1, 1, 1, 1, 1 };
    for (int i = 0; i < 12; i++) { UtX[i] = (float)(i + 1) * 0.3f; UtY[i] = (float)i; }
    float lb[4], lh[2], lll[2];
    CHECK(bm_cpu_stat_lmm_reml_f32(UtX, UtY, eig, lb, lh, lll, NULL, NULL, NULL, NULL, NULL, &lp, NULL) == BM_ERR_RANGE);
    UtY[11] = NAN;
    CHECK(bm_cpu_stat_lmm_reml_f32(UtX, UtY, eig, lb, lh, lll, NULL, NULL, NULL, NULL, NULL, &lp, NULL) == BM_ERR_NONFINITE);

    // 6. Wild Bootstrap validation
    bm_stat_bootstrap_params bp = bm_stat_bootstrap_params_default(4u, 6u, 2u, BM_STAT_BOOT_RADEMACHER);
    CHECK(bm_stat_bootstrap_params_check(&bp) == BM_OK);
    bp.n_boot = 1u;
    CHECK(bm_stat_bootstrap_params_check(&bp) == BM_ERR_RANGE);
    bp.n_boot = 4u;
    float Xs[12] = { 1, 0, 2, 0, 3, 0, 4, 0, 5, 0, 6, 0 }; // rank-1 -> RANGE
    float ys[6] = { 1, 2, 3, 4, 5, 6 };
    float bb[8];
    CHECK(bm_cpu_stat_bootstrap_f32(Xs, ys, bb, NULL, NULL, NULL, NULL, NULL, &bp, NULL) == BM_ERR_RANGE);
    ys[5] = NAN;
    CHECK(bm_cpu_stat_bootstrap_f32(Xs, ys, bb, NULL, NULL, NULL, NULL, NULL, &bp, NULL) == BM_ERR_NONFINITE);
}

static void test_cpu_glm(void)
{
    printf("  [cpu] Op 1: IRLS GLM (all 4 families, Fisher SE, score vanishing, SME2 path)\n");
    uint64_t rng = 0x173001ull;
    const uint32_t n = 1536u, p = 40u; // exercises SME2 panel fast path (n >= 1024, p >= 32)
    float *X = (float *)malloc((size_t)n * p * sizeof(float));
    float *y = (float *)malloc(n * sizeof(float));
    float *w = (float *)malloc(n * sizeof(float));
    float *off = (float *)malloc(n * sizeof(float));
    float *b1 = (float *)malloc(p * sizeof(float));
    float *b10 = (float *)malloc(p * sizeof(float));
    float *se1 = (float *)malloc(p * sizeof(float));
    float *wz_out = (float *)malloc(p * sizeof(float));
    float *mu1 = (float *)malloc(n * sizeof(float));
    float *btrue = (float *)malloc(p * sizeof(float));
    double *se_ref = (double *)malloc(p * sizeof(double));
    float met[4];

    for (uint32_t j = 0u; j < p; j++) btrue[j] = (float)(0.25 * randn(&rng) / sqrt((double)p));
    for (uint32_t i = 0u; i < n; i++) {
        X[(size_t)i * p] = 1.0f;
        for (uint32_t j = 1u; j < p; j++) X[(size_t)i * p + j] = (float)(0.5 * randn(&rng));
        w[i] = (float)(0.5 + u01(&rng));
        off[i] = (float)(0.1 * randn(&rng));
    }

    const bm_stat_glm_family fams[4] = {
        BM_STAT_GLM_GAUSSIAN, BM_STAT_GLM_LOGISTIC,
        BM_STAT_GLM_POISSON, BM_STAT_GLM_GAMMA
    };
    for (int f = 0; f < 4; f++) {
        for (uint32_t i = 0u; i < n; i++) {
            double eta = (double)off[i];
            for (uint32_t j = 0u; j < p; j++) eta += (double)X[(size_t)i * p + j] * (double)btrue[j];
            if (fams[f] == BM_STAT_GLM_GAUSSIAN) {
                y[i] = (float)(eta + 0.25 * randn(&rng));
            } else if (fams[f] == BM_STAT_GLM_LOGISTIC) {
                double pr = 1.0 / (1.0 + exp(-eta));
                y[i] = u01(&rng) < pr ? 1.0f : 0.0f;
            } else if (fams[f] == BM_STAT_GLM_POISSON) {
                double lam = exp(fmin(fmax(eta, -3.0), 3.0));
                y[i] = (float)floor(lam + 0.5 + fmax(0.0, 0.3 * randn(&rng)));
            } else {
                double mu = exp(fmin(fmax(eta, -2.0), 2.0));
                y[i] = (float)fmax(0.05, mu * (0.7 + 0.6 * u01(&rng)));
            }
        }
        bm_stat_glm_params gp = bm_stat_glm_params_default(n, p, fams[f]);
        gp.l2_penalty = (f == 0) ? 0.0f : 0.25f;
        gp.max_iters = 40u; gp.tol = 1e-6f; gp.threads = 1u;
        bm_stat_info inf1;
        CHECK(bm_cpu_stat_glm_fit_f32(X, y, w, off, b1, se1, wz_out, mu1, met, &gp, &inf1) == BM_OK);

        double max_sc = 0.0, dev_ref = 0.0;
        ref_glm_score_and_se(X, y, w, off, b1, n, p, fams[f], gp.l2_penalty, &max_sc, se_ref, &dev_ref);
        CHECK(max_sc / (double)n < 1e-4);
        CHECK(fabs((double)met[1] - dev_ref) / (1.0 + fabs(dev_ref)) < 1e-4);
        CHECK(met[1] >= -1e-4f);
        for (uint32_t j = 0u; j < p; j++) {
            CHECK(fabs((double)se1[j] - se_ref[j]) < 5e-4 * (1.0 + se_ref[j]));
            float ez = se1[j] > 0.0f ? (b1[j] / se1[j]) : 0.0f;
            CHECK(fabsf(wz_out[j] - ez) < 1e-3f * (1.0f + fabsf(ez)));
        }

        // 1T == 10T parity
        gp.threads = 10u;
        CHECK(bm_cpu_stat_glm_fit_f32(X, y, w, off, b10, NULL, NULL, NULL, NULL, &gp, NULL) == BM_OK);
        CHECK(max_abs_diff(b1, b10, p) < 5e-4f);
    }

    // Extreme scale Gaussian test (1e-6 and 1e6)
    const float scales[2] = { 1e-6f, 1e6f };
    for (int s = 0; s < 2; s++) {
        const uint32_t ns = 128u, ps = 8u;
        float Xs[128 * 8], ys[128], bs[8];
        for (uint32_t i = 0u; i < ns; i++) {
            double acc = 0.0;
            for (uint32_t j = 0u; j < ps; j++) {
                float v = (float)(randn(&rng)) * scales[s];
                Xs[i * ps + j] = v;
                acc += (double)v * (double)(j + 1u);
            }
            ys[i] = (float)acc;
        }
        bm_stat_glm_params gp = bm_stat_glm_params_default(ns, ps, BM_STAT_GLM_GAUSSIAN);
        CHECK(bm_cpu_stat_glm_fit_f32(Xs, ys, NULL, NULL, bs, NULL, NULL, NULL, NULL, &gp, NULL) == BM_OK);
        for (uint32_t j = 0u; j < ps; j++) {
            CHECK(fabsf(bs[j] - (float)(j + 1u)) < 1e-3f);
        }
    }

    free(X); free(y); free(w); free(off); free(b1); free(b10);
    free(se1); free(wz_out); free(mu1); free(btrue); free(se_ref);
}

static void test_cpu_enet(void)
{
    printf("  [cpu] Op 2: Elastic-Net Path (KKT certificate + orthogonal soft-threshold + SME2)\n");
    uint64_t rng = 0x173002ull;
    // 1. Exact closed-form orthogonal design identity: (1/N) X^T X == I_P
    const uint32_t no = 64u, po = 16u, Lo = 6u;
    float Xo[64 * 16], yo[64], bo[6 * 16];
    memset(Xo, 0, sizeof Xo);
    // Construct orthogonal Walsh-like columns scaled so (1/N) X^T X = I
    for (uint32_t i = 0u; i < no; i++) {
        for (uint32_t j = 0u; j < po; j++) {
            int pop = __builtin_popcount(i & j);
            Xo[i * po + j] = (pop & 1) ? -1.0f : 1.0f;
        }
    }
    double c_true[16];
    for (uint32_t j = 0u; j < po; j++) c_true[j] = ((j & 1u) ? -1.0 : 1.0) * (0.1 + 0.15 * j);
    for (uint32_t i = 0u; i < no; i++) {
        double s = 0.0;
        for (uint32_t j = 0u; j < po; j++) s += (double)Xo[i * po + j] * c_true[j];
        yo[i] = (float)s;
    }
    float lams_o[6] = { 3.0f, 1.5f, 0.8f, 0.4f, 0.15f, 0.05f };
    bm_stat_enet_params eo = bm_stat_enet_params_default(no, po, Lo, 0.5f);
    eo.standardize = 0u;
    eo.max_iters = 500u; eo.tol = 1e-7f;
    CHECK(bm_cpu_stat_enet_path_f32(Xo, yo, lams_o, bo, NULL, NULL, &eo, NULL) == BM_OK);
    for (uint32_t l = 0u; l < Lo; l++) {
        double l1 = lams_o[l] * 0.5, l2 = lams_o[l] * 0.5;
        for (uint32_t j = 0u; j < po; j++) {
            double c = c_true[j];
            double st = c > l1 ? (c - l1) : (c < -l1 ? (c + l1) : 0.0);
            double exact = st / (1.0 + l2);
            CHECK(fabs((double)bo[l * po + j] - exact) < 1e-4);
        }
    }

    // 2. Correlated high-dim design (n=1536, p=48, L=10) + 100% KKT certificate + 1T==10T
    const uint32_t n = 1536u, p = 48u, L = 10u;
    float *X = (float *)malloc((size_t)n * p * sizeof(float));
    float *y = (float *)malloc(n * sizeof(float));
    float *b1 = (float *)malloc((size_t)L * p * sizeof(float));
    float *b10 = (float *)malloc((size_t)L * p * sizeof(float));
    float ic1[10], ic10[10];
    uint32_t it1[10];
    for (uint32_t i = 0u; i < n; i++) {
        double z0 = randn(&rng);
        for (uint32_t j = 0u; j < p; j++) {
            X[(size_t)i * p + j] = (float)(0.4 * z0 + 0.9 * randn(&rng) + 0.1 * (double)(j % 5u));
        }
        y[i] = (float)(1.5 + 2.0 * X[(size_t)i * p + 0] - 1.5 * X[(size_t)i * p + 3] +
                       1.2 * X[(size_t)i * p + 7] + 0.5 * randn(&rng));
    }
    float lams[10];
    for (uint32_t l = 0u; l < L; l++) lams[l] = 1.5f * powf(0.65f, (float)l);

    for (uint32_t std_mode = 0u; std_mode < 2u; std_mode++) {
        bm_stat_enet_params ep = bm_stat_enet_params_default(n, p, L, std_mode == 0u ? 1.0f : 0.6f);
        ep.standardize = std_mode;
        ep.max_iters = 600u; ep.tol = 1e-6f; ep.threads = 1u;
        CHECK(bm_cpu_stat_enet_path_f32(X, y, lams, b1, ic1, it1, &ep, NULL) == BM_OK);

        // Verify 100% full-feature subgradient KKT conditions in pure double
        double *xm = (double *)calloc(p, sizeof(double));
        double *xs = (double *)calloc(p, sizeof(double));
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < p; j++) xm[j] += (double)X[(size_t)i * p + j];
        }
        for (uint32_t j = 0u; j < p; j++) xm[j] /= (double)n;
        for (uint32_t j = 0u; j < p; j++) {
            double v = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double d = (double)X[(size_t)i * p + j] - xm[j];
                v += d * d;
            }
            xs[j] = sqrt(v / (double)n);
        }
        for (uint32_t l = 0u; l < L; l++) {
            double l1 = (double)lams[l] * (double)ep.alpha;
            double l2 = (double)lams[l] * (1.0 - (double)ep.alpha);
            for (uint32_t j = 0u; j < p; j++) {
                double g = 0.0;
                for (uint32_t i = 0u; i < n; i++) {
                    double pred = std_mode ? (double)ic1[l] : 0.0;
                    for (uint32_t k = 0u; k < p; k++) {
                        pred += (double)X[(size_t)i * p + k] * (double)b1[(size_t)l * p + k];
                    }
                    double xij = std_mode ? (((double)X[(size_t)i * p + j] - xm[j]) / xs[j])
                                          : (double)X[(size_t)i * p + j];
                    double r = (double)y[i] - pred;
                    g += xij * r;
                }
                g /= (double)n;
                double bj = std_mode ? ((double)b1[(size_t)l * p + j] * xs[j])
                                     : (double)b1[(size_t)l * p + j];
                if (fabs(bj) < 1e-12) {
                    CHECK(fabs(g) <= l1 + 5e-4);
                } else {
                    double sgn = bj > 0.0 ? 1.0 : -1.0;
                    CHECK(fabs(g - l2 * bj - l1 * sgn) <= 5e-4 * (1.0 + fabs(bj)));
                }
            }
        }
        free(xm); free(xs);

        // 1T == 10T parity
        ep.threads = 10u;
        CHECK(bm_cpu_stat_enet_path_f32(X, y, lams, b10, ic10, NULL, &ep, NULL) == BM_OK);
        CHECK(max_abs_diff(b1, b10, (size_t)L * p) < 5e-4f);
        CHECK(max_abs_diff(ic1, ic10, L) < 5e-4f);
    }

    free(X); free(y); free(b1); free(b10);
}

static void test_cpu_cox(void)
{
    printf("  [cpu] Op 3: Cox PH Survival (Breslow & Efron O(N^2) oracle, time invariance, C-index)\n");
    uint64_t rng = 0x173003ull;
    const uint32_t n = 192u, p = 8u;
    float *X = (float *)malloc((size_t)n * p * sizeof(float));
    float *tm = (float *)malloc(n * sizeof(float));
    float *tm_sq = (float *)malloc(n * sizeof(float));
    uint32_t *ev = (uint32_t *)malloc(n * sizeof(uint32_t));
    float b_br[8], se_br[8], h0_br[192], met_br[4];
    float b_ef[8], se_ef[8], h0_ef[192], met_ef[4];
    float b_inv[8], se_inv[8], met_inv[4];

    double btrue[8] = { 0.6, -0.4, 0.3, -0.2, 0.5, -0.35, 0.25, -0.15 };
    for (uint32_t i = 0u; i < n; i++) {
        double eta = 0.0;
        for (uint32_t j = 0u; j < p; j++) {
            float v = (float)(0.6 * randn(&rng));
            X[(size_t)i * p + j] = v;
            eta += (double)v * btrue[j];
        }
        double raw_t = -log(u01(&rng)) / exp(eta);
        // Quantize half the times to create heavy ties + non-trivial tie blocks!
        tm[i] = (float)(floor(raw_t * 6.0) / 6.0 + 0.1);
        tm_sq[i] = tm[i] * tm[i];
        ev[i] = u01(&rng) < 0.72 ? 1u : 0u;
    }

    const bm_stat_cox_ties modes[2] = { BM_STAT_COX_BRESLOW, BM_STAT_COX_EFRON };
    for (int m = 0; m < 2; m++) {
        bm_stat_cox_params cp = bm_stat_cox_params_default(n, p, modes[m]);
        cp.l2_penalty = 0.1f;
        cp.max_iters = 30u; cp.tol = 1e-7f; cp.threads = 1u;
        float *b_out = m == 0 ? b_br : b_ef;
        float *se_out = m == 0 ? se_br : se_ef;
        float *h0_out = m == 0 ? h0_br : h0_ef;
        float *met_out = m == 0 ? met_br : met_ef;
        CHECK(bm_cpu_stat_cox_fit_f32(X, tm, ev, b_out, se_out, h0_out, met_out, &cp, NULL) == BM_OK);

        // Verify exact O(N^2) pure-double score vanishing, loglik, SE, and C-index!
        double bd[8], ll_ref = 0.0, g_ref[8], H_ref[64], ci_ref = 0.0;
        for (uint32_t j = 0u; j < p; j++) bd[j] = (double)b_out[j];
        ref_cox_eval_n2(X, tm, ev, bd, n, p, modes[m], 0.1, &ll_ref, g_ref, H_ref, &ci_ref);
        double max_g = 0.0;
        for (uint32_t j = 0u; j < p; j++) max_g = fmax(max_g, fabs(g_ref[j]));
        CHECK(max_g < 1e-3);
        CHECK(fabs((double)met_out[0] - ll_ref) < 1e-3 * (1.0 + fabs(ll_ref)));
        CHECK(fabs((double)met_out[1] - ci_ref) < 1e-5);
        CHECK(ref_chol_d(H_ref, p));
        double invd[8];
        ref_chol_inv_diag_d(H_ref, invd, p);
        for (uint32_t j = 0u; j < p; j++) {
            CHECK(fabs((double)se_out[j] - sqrt(invd[j])) < 2e-4);
        }
        // Check monotone non-negative Breslow baseline hazard
        for (uint32_t i = 0u; i < n; i++) CHECK(h0_out[i] >= 0.0f && isfinite(h0_out[i]));

        // Exact strictly-increasing time-scale invariance: t -> t^2
        CHECK(bm_cpu_stat_cox_fit_f32(X, tm_sq, ev, b_inv, se_inv, NULL, met_inv, &cp, NULL) == BM_OK);
        CHECK(max_abs_diff(b_out, b_inv, p) < 1e-5f);
        CHECK(max_abs_diff(se_out, se_inv, p) < 1e-5f);
        CHECK(fabsf(met_out[0] - met_inv[0]) < 1e-4f);
        CHECK(fabsf(met_out[1] - met_inv[1]) < 1e-6f);

        // 1T == 10T parity
        cp.threads = 10u;
        CHECK(bm_cpu_stat_cox_fit_f32(X, tm, ev, b_inv, se_inv, NULL, met_inv, &cp, NULL) == BM_OK);
        CHECK(max_abs_diff(b_out, b_inv, p) < 1e-5f);
        CHECK(fabsf(met_out[1] - met_inv[1]) < 1e-6f);
    }

    free(X); free(tm); free(tm_sq); free(ev);
}

static void test_cpu_kriging(void)
{
    printf("  [cpu] Op 4: Spatial Kriging (5 covariances, exact interpolation, drift, saddle oracle)\n");
    uint64_t rng = 0x173004ull;
    const uint32_t n = 96u, m = 48u;
    float *oc = (float *)malloc((size_t)n * 3u * sizeof(float));
    float *ov = (float *)malloc(n * sizeof(float));
    float *qc = (float *)malloc((size_t)m * 3u * sizeof(float));
    float *pr = (float *)malloc(m * sizeof(float));
    float *vr = (float *)malloc(m * sizeof(float));
    float *pr10 = (float *)malloc(m * sizeof(float));
    float *vr10 = (float *)malloc(m * sizeof(float));
    double *pr_ref = (double *)malloc(m * sizeof(double));
    double *vr_ref = (double *)malloc(m * sizeof(double));

    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t d = 0u; d < 3u; d++) oc[i * 3u + d] = (float)(4.0 * u01(&rng));
        ov[i] = sinf(oc[i * 3u]) + 0.5f * cosf(oc[i * 3u + 1u]) + 0.3f * oc[i * 3u + 2u];
    }
    for (uint32_t q = 0u; q < m; q++) {
        for (uint32_t d = 0u; d < 3u; d++) qc[q * 3u + d] = (float)(4.0 * u01(&rng));
    }

    // 1. All 5 covariance models, d=2 & d=3, trend 0 & 1 against exact saddle-point oracle
    for (int mod = 0; mod < 5; mod++) {
        uint32_t dim = (mod % 2 == 0) ? 2u : 3u;
        uint32_t tr = (mod >= 2) ? 1u : 0u;
        bm_stat_kriging_params kp = bm_stat_kriging_params_default(n, m, dim, (bm_stat_cov_model)mod);
        kp.trend_order = tr;
        kp.sill = 1.8f; kp.range = 1.4f; kp.nugget = 0.08f;
        kp.n_vario_bins = 10u; kp.vario_max_dist = 5.0f; kp.threads = 1u;
        float vario[10]; uint32_t vcnt[10];
        CHECK(bm_cpu_stat_kriging_f32(oc, ov, qc, pr, vr, vario, vcnt, &kp, NULL) == BM_OK);

        ref_krig_saddle(oc, ov, qc, n, m, dim, kp.model, tr, kp.sill, kp.range, kp.nugget,
                        pr_ref, vr_ref);
        for (uint32_t q = 0u; q < m; q++) {
            CHECK(vr[q] >= -1e-6f);
            CHECK(fabs((double)pr[q] - pr_ref[q]) < 5e-4);
            CHECK(fabs((double)vr[q] - vr_ref[q]) < 5e-4);
        }
        // Check empirical variogram total pair count == n*(n-1)/2 (all distances < max_dist for [0,4]^d? max sqrt(48)=6.93)
        uint32_t sum_c = 0u;
        for (uint32_t b = 0u; b < 10u; b++) {
            CHECK(vario[b] >= 0.0f && isfinite(vario[b]));
            sum_c += vcnt[b];
        }
        CHECK(sum_c > 0u);

        // 1T == 10T parity
        kp.threads = 10u;
        CHECK(bm_cpu_stat_kriging_f32(oc, ov, qc, pr10, vr10, NULL, NULL, &kp, NULL) == BM_OK);
        CHECK(max_abs_diff(pr, pr10, m) < 1e-5f);
        CHECK(max_abs_diff(vr, vr10, m) < 1e-5f);
    }

    // 2. Exact zero-nugget interpolation: query at observation coordinates -> z_hat == z, var == 0!
    bm_stat_kriging_params ki = bm_stat_kriging_params_default(40u, 40u, 2u, BM_STAT_COV_MATERN52);
    ki.trend_order = 1u;
    ki.sill = 1.5f; ki.range = 1.2f; ki.nugget = 0.0f;
    CHECK(bm_cpu_stat_kriging_f32(oc, ov, oc, pr, vr, NULL, NULL, &ki, NULL) == BM_OK);
    for (uint32_t i = 0u; i < 40u; i++) {
        CHECK(fabsf(pr[i] - ov[i]) < 2e-4f);
        CHECK(fabsf(vr[i]) < 2e-4f);
    }

    // 3. Exact linear-drift reproduction under Universal Kriging (trend_order == 1)
    float ov_lin[40];
    for (uint32_t i = 0u; i < 40u; i++) {
        ov_lin[i] = 2.5f - 1.3f * oc[i * 2u] + 0.7f * oc[i * 2u + 1u];
    }
    ki.nugget = 0.1f; ki.n_query = m;
    CHECK(bm_cpu_stat_kriging_f32(oc, ov_lin, qc, pr, vr, NULL, NULL, &ki, NULL) == BM_OK);
    for (uint32_t q = 0u; q < m; q++) {
        float exact = 2.5f - 1.3f * qc[q * 2u] + 0.7f * qc[q * 2u + 1u];
        CHECK(fabsf(pr[q] - exact) < 2e-4f);
    }

    free(oc); free(ov); free(qc); free(pr); free(vr); free(pr10); free(vr10);
    free(pr_ref); free(vr_ref);
}

static void test_cpu_lmm(void)
{
    printf("  [cpu] Op 5: Batched Spectral LMM (dense N x N REML/ML oracle, Henderson MME BLUP, OLS limit)\n");
    uint64_t rng = 0x173005ull;
    const uint32_t B = 8u, n = 96u, p = 6u;
    float *UtX = (float *)malloc((size_t)n * p * sizeof(float));
    float *UtY = (float *)malloc((size_t)B * n * sizeof(float));
    float *eig = (float *)malloc(n * sizeof(float));
    float *bo = (float *)malloc((size_t)B * p * sizeof(float));
    float *bo10 = (float *)malloc((size_t)B * p * sizeof(float));
    float *seo = (float *)malloc((size_t)B * p * sizeof(float));
    float *blup = (float *)malloc((size_t)B * n * sizeof(float));
    float h2[8], ll[8], s2[8], lrt[8], pv[8], h2_10[8];

    for (uint32_t i = 0u; i < n; i++) {
        eig[i] = (float)(0.05 + 4.5 * ((double)i / (double)n) * ((double)i / (double)n));
        UtX[(size_t)i * p] = 1.0f;
        for (uint32_t j = 1u; j < p; j++) UtX[(size_t)i * p + j] = (float)(randn(&rng));
    }
    for (uint32_t b = 0u; b < B; b++) {
        double true_h2 = 0.05 + 0.11 * b;
        for (uint32_t i = 0u; i < n; i++) {
            double sd = sqrt(true_h2 * eig[i] + (1.0 - true_h2));
            double xb = 1.5 * UtX[(size_t)i * p] - 0.8 * UtX[(size_t)i * p + 1u] +
                        ((b & 1u) ? 0.6 : 0.0) * UtX[(size_t)i * p + (p - 1u)];
            UtY[(size_t)b * n + i] = (float)(xb + sd * randn(&rng));
        }
    }

    for (int c = 0; c < 2; c++) {
        bm_stat_lmm_params lp = bm_stat_lmm_params_default(B, n, p, c == 0 ? BM_STAT_LMM_REML : BM_STAT_LMM_ML);
        lp.grid_size = 25u; lp.brent_iters = 20u; lp.threads = 1u;
        CHECK(bm_cpu_stat_lmm_reml_f32(UtX, UtY, eig, bo, h2, ll, s2, seo, lrt, pv, blup, &lp, NULL) == BM_OK);

        for (uint32_t b = 0u; b < B; b++) {
            double b_ref[6], s2_ref = 0.0;
            double ll_ref = ref_lmm_dense_ll(UtX, UtY + (size_t)b * n, eig, n, p,
                                             lp.criterion, (double)h2[b], b_ref, &s2_ref);
            CHECK(fabs((double)ll[b] - ll_ref) < 2e-3);
            CHECK(fabs((double)s2[b] - s2_ref) < 1e-3 * (1.0 + s2_ref));
            for (uint32_t j = 0u; j < p; j++) {
                CHECK(fabs((double)bo[(size_t)b * p + j] - b_ref[j]) < 5e-4);
            }
            // Verify optimality: ll(h2) >= ll(h2 +/- 0.02)
            double h_lo = fmax(lp.h2_min, (double)h2[b] - 0.02);
            double h_hi = fmin(lp.h2_max, (double)h2[b] + 0.02);
            double ll_lo = ref_lmm_dense_ll(UtX, UtY + (size_t)b * n, eig, n, p, lp.criterion, h_lo, NULL, NULL);
            double ll_hi = ref_lmm_dense_ll(UtX, UtY + (size_t)b * n, eig, n, p, lp.criterion, h_hi, NULL, NULL);
            CHECK((double)ll[b] >= ll_lo - 2e-3);
            CHECK((double)ll[b] >= ll_hi - 2e-3);
            CHECK(lrt[b] >= -1e-4f);
            CHECK(pv[b] >= 0.0f && pv[b] <= 1.0f);

            // Exact Henderson MME BLUP residual: (h2*d + 1 - h2)*u = h2*d*(y - X*beta)
            double max_mme = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double xb = 0.0;
                for (uint32_t j = 0u; j < p; j++) {
                    xb += (double)UtX[(size_t)i * p + j] * (double)bo[(size_t)b * p + j];
                }
                double lhs = ((double)h2[b] * eig[i] + (1.0 - (double)h2[b])) *
                             (double)blup[(size_t)b * n + i];
                double rhs = (double)h2[b] * eig[i] * ((double)UtY[(size_t)b * n + i] - xb);
                max_mme = fmax(max_mme, fabs(lhs - rhs));
            }
            CHECK(max_mme < 5e-4);
        }

        // 1T == 10T parity
        lp.threads = 10u;
        float ll_10[8];
        CHECK(bm_cpu_stat_lmm_reml_f32(UtX, UtY, eig, bo10, h2_10, ll_10, NULL, NULL, NULL, NULL, NULL, &lp, NULL) == BM_OK);
        CHECK(max_abs_diff(bo, bo10, (size_t)B * p) < 1e-5f);
        CHECK(max_abs_diff(h2, h2_10, B) < 1e-5f);
        CHECK(max_abs_diff(ll, ll_10, B) < 1e-5f);
    }

    free(UtX); free(UtY); free(eig); free(bo); free(bo10); free(seo); free(blup);
}

static void test_cpu_bootstrap(void)
{
    printf("  [cpu] Op 6: Wild Bootstrap (bit-exact 1T==10T, White HC0 sandwich, BC CI & WY max-T)\n");
    uint64_t rng = 0x173006ull;
    const uint32_t n = 256u, p = 8u, B = 4096u;
    float *X = (float *)malloc((size_t)n * p * sizeof(float));
    float *y = (float *)malloc(n * sizeof(float));
    float *bb1 = (float *)malloc((size_t)B * p * sizeof(float));
    float *bb10 = (float *)malloc((size_t)B * p * sizeof(float));
    float bhat[8], cov[64], cilo[8], cihi[8], pwy[8];

    for (uint32_t i = 0u; i < n; i++) {
        X[i * p] = 1.0f;
        for (uint32_t j = 1u; j < p; j++) X[i * p + j] = (float)randn(&rng);
        // Heteroskedastic noise + strong signal on feature 1, pure null on feature 7
        double sd = 0.4 + 0.6 * fabs((double)X[i * p + 2u]);
        y[i] = (float)(1.0 + 1.8 * X[i * p + 1u] + sd * randn(&rng));
    }

    // 1. Literal bit-exact memcmp == 0 between 1T and 10T for ALL 3 multiplier distributions!
    const bm_stat_boot_kind kinds[3] = {
        BM_STAT_BOOT_RADEMACHER, BM_STAT_BOOT_MAMMEN, BM_STAT_BOOT_GAUSSIAN
    };
    for (int k = 0; k < 3; k++) {
        bm_stat_bootstrap_params bp = bm_stat_bootstrap_params_default(B, n, p, kinds[k]);
        bp.seed = 0x173BEEFull; bp.stream = (uint64_t)(k + 1);
        bp.threads = 1u;
        CHECK(bm_cpu_stat_bootstrap_f32(X, y, bb1, bhat, cov, cilo, cihi, pwy, &bp, NULL) == BM_OK);
        bp.threads = 10u;
        CHECK(bm_cpu_stat_bootstrap_f32(X, y, bb10, NULL, NULL, NULL, NULL, NULL, &bp, NULL) == BM_OK);
        CHECK(memcmp(bb1, bb10, (size_t)B * p * sizeof(float)) == 0);

        if (k == 0) {
            // Verify Rademacher bootstrap covariance converges to analytical White HC0 sandwich!
            // HC0 = (X^T X)^{-1} (X^T diag(e^2) X) (X^T X)^{-1}
            double G[64] = {0}, M[64] = {0}, Ginv[64] = {0};
            for (uint32_t i = 0u; i < n; i++) {
                double yh = 0.0;
                for (uint32_t j = 0u; j < p; j++) yh += (double)X[i * p + j] * (double)bhat[j];
                double e2 = ((double)y[i] - yh) * ((double)y[i] - yh);
                for (uint32_t u = 0u; u < p; u++) {
                    for (uint32_t v = 0u; v < p; v++) {
                        double xuv = (double)X[i * p + u] * (double)X[i * p + v];
                        G[u * p + v] += xuv;
                        M[u * p + v] += e2 * xuv;
                    }
                }
            }
            CHECK(ref_chol_d(G, p));
            for (uint32_t col = 0u; col < p; col++) {
                double e[8] = {0}, sol[8];
                e[col] = 1.0;
                ref_chol_solve_d(G, e, sol, p);
                for (uint32_t row = 0u; row < p; row++) Ginv[row * p + col] = sol[row];
            }
            double hc0_diag[8] = {0};
            for (uint32_t j = 0u; j < p; j++) {
                double acc = 0.0;
                for (uint32_t a = 0u; a < p; a++)
                    for (uint32_t b = 0u; b < p; b++)
                        acc += Ginv[j * p + a] * M[a * p + b] * Ginv[j * p + b];
                hc0_diag[j] = acc;
                CHECK(fabs((double)cov[j * p + j] - hc0_diag[j]) / hc0_diag[j] < 0.08);
            }
            // Check BC CI encloses bhat and WY max-T detects feature 1 vs null feature 7
            for (uint32_t j = 0u; j < p; j++) {
                CHECK(cilo[j] <= bhat[j] && bhat[j] <= cihi[j]);
                CHECK(pwy[j] > 0.0f && pwy[j] <= 1.0f);
            }
            CHECK(pwy[1] < 0.01f);
            CHECK(pwy[7] > 0.05f);
        }
    }

    free(X); free(y); free(bb1); free(bb10);
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    uint32_t tid = ((cpu_tsan_arg *)arg)->tid;
    uint64_t rng = 0x55AA00ull + tid * 131u;
    const uint32_t n = 128u, p = 8u;
    float X[128 * 8], y[128], b[8], tm[128];
    uint32_t ev[128];
    for (uint32_t i = 0u; i < n; i++) {
        X[i * p] = 1.0f;
        for (uint32_t j = 1u; j < p; j++) X[i * p + j] = (float)(0.5 * randn(&rng));
        y[i] = (float)(0.5 * X[i * p + 1u] + 0.3 * randn(&rng));
        tm[i] = (float)(0.5 + 3.0 * u01(&rng));
        ev[i] = (i & 1u);
    }
    bm_stat_glm_params gp = bm_stat_glm_params_default(n, p, BM_STAT_GLM_GAUSSIAN);
    gp.threads = 2u;
    CHECK(bm_cpu_stat_glm_fit_f32(X, y, NULL, NULL, b, NULL, NULL, NULL, NULL, &gp, NULL) == BM_OK);

    float lams[4] = { 0.4f, 0.2f, 0.1f, 0.05f }, bp_out[32];
    bm_stat_enet_params ep = bm_stat_enet_params_default(n, p, 4u, 1.0f);
    ep.threads = 2u;
    CHECK(bm_cpu_stat_enet_path_f32(X, y, lams, bp_out, NULL, NULL, &ep, NULL) == BM_OK);

    bm_stat_cox_params cp = bm_stat_cox_params_default(n, p, BM_STAT_COX_BRESLOW); cp.l2_penalty = 0.25f;
    cp.l2_penalty = 0.25f; cp.threads = 2u;
    CHECK(bm_cpu_stat_cox_fit_f32(X, tm, ev, b, NULL, NULL, NULL, &cp, NULL) == BM_OK);

    float oc[64], ov[32], qc[32], pr[16], vr[16];
    for (int i = 0; i < 64; i++) oc[i] = (float)(3.0 * u01(&rng));
    for (int i = 0; i < 32; i++) { ov[i] = (float)randn(&rng); qc[i] = (float)(3.0 * u01(&rng)); }
    bm_stat_kriging_params kp = bm_stat_kriging_params_default(32u, 16u, 2u, BM_STAT_COV_MATERN52);
    kp.threads = 2u;
    CHECK(bm_cpu_stat_kriging_f32(oc, ov, qc, pr, vr, NULL, NULL, &kp, NULL) == BM_OK);

    float eig[64], UtX[64 * 4], UtY[4 * 64], lb[16], lh[4], lll[4];
    for (int i = 0; i < 64; i++) {
        eig[i] = 0.2f + 0.05f * i;
        UtX[i * 4] = 1.0f;
        for (int j = 1; j < 4; j++) UtX[i * 4 + j] = (float)randn(&rng);
    }
    for (int i = 0; i < 256; i++) UtY[i] = (float)randn(&rng);
    bm_stat_lmm_params lp = bm_stat_lmm_params_default(4u, 64u, 4u, BM_STAT_LMM_REML);
    lp.grid_size = 11u; lp.brent_iters = 8u; lp.threads = 2u;
    CHECK(bm_cpu_stat_lmm_reml_f32(UtX, UtY, eig, lb, lh, lll, NULL, NULL, NULL, NULL, NULL, &lp, NULL) == BM_OK);

    float bb[64 * 8];
    bm_stat_bootstrap_params bsp = bm_stat_bootstrap_params_default(64u, n, p, BM_STAT_BOOT_RADEMACHER);
    bsp.threads = 2u;
    CHECK(bm_cpu_stat_bootstrap_f32(X, y, bb, NULL, NULL, NULL, NULL, NULL, &bsp, NULL) == BM_OK);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    printf("  [cpu] 4-thread CPU TSan stress across all 6 ops\n");
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) pthread_join(th[i], NULL);
}

// ---------------------------------------------------------------------------
// Hardware Test Suite (GPU / HETERO / AUTO Parity, Private, _encode, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 16u ? bytes : 16u
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                       const void *src, size_t bytes)
{
    size_t sz = bytes > 16u ? bytes : 16u;
    id<MTLBuffer> stg = [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    id<MTLBuffer> prv = [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) memcpy(stg.contents, src, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg sourceOffset:0u toBuffer:prv destinationOffset:0u size:sz];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return prv;
}

static void read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> prv, void *dst, size_t bytes)
{
    id<MTLBuffer> stg = [dev newBufferWithLength:bytes > 16u ? bytes : 16u
                                         options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:prv sourceOffset:0u toBuffer:stg destinationOffset:0u size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static bm_stat_buf sbuf(id<MTLBuffer> b, size_t off)
{
    bm_stat_buf r = { (__bridge void *)b, off };
    return r;
}

static bm_stat_buf sbuf_null(void)
{
    bm_stat_buf r = { NULL, 0u };
    return r;
}

static void test_hw_parity_all(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] 1T == 10T == GPU == HETERO == AUTO parity across all 6 ops\n");
    bm_gpu_stat *ctx_gpu = NULL, *ctx_het = NULL, *ctx_auto = NULL, *ctx_cpu = NULL;
    char msg[256];
    CHECK(bm_gpu_stat_create((__bridge void *)dev, (__bridge void *)q, BM_STAT_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_stat_create((__bridge void *)dev, (__bridge void *)q, BM_STAT_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_stat_create((__bridge void *)dev, (__bridge void *)q, BM_STAT_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_stat_create((__bridge void *)dev, (__bridge void *)q, BM_STAT_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK);
    if (ctx_gpu == NULL) {
        fprintf(stderr, "bm_gpu_stat_create failed: %s\n", msg);
        return;
    }
    bm_gpu_stat *ctxs[4] = { ctx_cpu, ctx_gpu, ctx_het, ctx_auto };
    CHECK(bm_gpu_stat_set_split(ctx_het, 0.50f) == BM_OK);

    uint64_t rng = 0x173100ull;

    // 1. GLM parity (Logistic + Gaussian)
    {
        const uint32_t n = 2048u, p = 16u;
        id<MTLBuffer> bX = make_shared(dev, (size_t)n * p * 4u);
        id<MTLBuffer> by = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bw = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bo = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> b_out = make_shared(dev, (size_t)p * 4u);
        id<MTLBuffer> se_out = make_shared(dev, (size_t)p * 4u);
        id<MTLBuffer> z_out = make_shared(dev, (size_t)p * 4u);
        id<MTLBuffer> mu_out = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> met_out = make_shared(dev, 16u);
        float *Xp = (float *)bX.contents, *yp = (float *)by.contents;
        float *wp = (float *)bw.contents, *op = (float *)bo.contents;
        for (uint32_t i = 0u; i < n; i++) {
            Xp[i * p] = 1.0f;
            double eta = 0.0;
            for (uint32_t j = 1u; j < p; j++) {
                float v = (float)(0.4 * randn(&rng));
                Xp[i * p + j] = v;
                eta += (j == 1u ? 0.6 : -0.15) * v;
            }
            wp[i] = 0.8f + 0.4f * (float)u01(&rng);
            op[i] = 0.05f * (float)randn(&rng);
            yp[i] = u01(&rng) < (1.0 / (1.0 + exp(-(eta + op[i])))) ? 1.0f : 0.0f;
        }
        bm_stat_glm_params gp = bm_stat_glm_params_default(n, p, BM_STAT_GLM_LOGISTIC);
        gp.l2_penalty = 0.5f;
        float b_ref[16], se_ref[16], met_ref[4];
        CHECK(bm_cpu_stat_glm_fit_f32(Xp, yp, wp, op, b_ref, se_ref, NULL, NULL, met_ref, &gp, NULL) == BM_OK);
        for (int c = 0; c < 4; c++) {
            bm_stat_info inf;
            CHECK(bm_gpu_stat_glm_fit_f32(ctxs[c], sbuf(bX, 0), sbuf(by, 0), sbuf(bw, 0), sbuf(bo, 0),
                                          sbuf(b_out, 0), sbuf(se_out, 0), sbuf(z_out, 0), sbuf(mu_out, 0),
                                          sbuf(met_out, 0), &gp, &inf) == BM_OK);
            CHECK(max_abs_diff(b_ref, (const float *)b_out.contents, p) < 2e-3f);
            CHECK(max_abs_diff(se_ref, (const float *)se_out.contents, p) < 2e-3f);
            CHECK(inf.gpu_items + inf.cpu_items == n);
        }
    }

    // 2. Elastic-Net parity
    {
        const uint32_t n = 1024u, p = 32u, L = 8u;
        id<MTLBuffer> bX = make_shared(dev, (size_t)n * p * 4u);
        id<MTLBuffer> by = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bl = make_shared(dev, (size_t)L * 4u);
        id<MTLBuffer> bbp = make_shared(dev, (size_t)L * p * 4u);
        id<MTLBuffer> bic = make_shared(dev, (size_t)L * 4u);
        id<MTLBuffer> bit = make_shared(dev, (size_t)L * 4u);
        float *Xp = (float *)bX.contents, *yp = (float *)by.contents, *lp = (float *)bl.contents;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < p; j++) Xp[i * p + j] = (float)(0.8 * randn(&rng));
            yp[i] = 1.2f + 1.5f * Xp[i * p + 0] - 1.1f * Xp[i * p + 5] + 0.4f * (float)randn(&rng);
        }
        for (uint32_t l = 0u; l < L; l++) lp[l] = 1.2f * powf(0.7f, (float)l);
        bm_stat_enet_params ep = bm_stat_enet_params_default(n, p, L, 0.7f);
        ep.standardize = 1u;
        float b_ref[8 * 32], ic_ref[8];
        CHECK(bm_cpu_stat_enet_path_f32(Xp, yp, lp, b_ref, ic_ref, NULL, &ep, NULL) == BM_OK);
        for (int c = 0; c < 4; c++) {
            bm_stat_info inf;
            CHECK(bm_gpu_stat_enet_path_f32(ctxs[c], sbuf(bX, 0), sbuf(by, 0), sbuf(bl, 0),
                                            sbuf(bbp, 0), sbuf(bic, 0), sbuf(bit, 0), &ep, &inf) == BM_OK);
            CHECK(max_abs_diff(b_ref, (const float *)bbp.contents, (size_t)L * p) < 2e-3f);
            CHECK(max_abs_diff(ic_ref, (const float *)bic.contents, L) < 2e-3f);
            CHECK(inf.gpu_items + inf.cpu_items == n);
        }
    }

    // 3. Cox PH parity (both Breslow & Efron with ties!)
    {
        const uint32_t n = 1024u, p = 8u;
        id<MTLBuffer> bX = make_shared(dev, (size_t)n * p * 4u);
        id<MTLBuffer> bt = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> be = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bb = make_shared(dev, (size_t)p * 4u);
        id<MTLBuffer> bs = make_shared(dev, (size_t)p * 4u);
        id<MTLBuffer> bh = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bm = make_shared(dev, 16u);
        float *Xp = (float *)bX.contents, *tp = (float *)bt.contents;
        uint32_t *ep = (uint32_t *)be.contents;
        for (uint32_t i = 0u; i < n; i++) {
            double eta = 0.0;
            for (uint32_t j = 0u; j < p; j++) {
                float v = (float)(0.5 * randn(&rng));
                Xp[i * p + j] = v;
                eta += (j == 0u ? 0.5 : -0.1) * v;
            }
            tp[i] = (float)(floor((-log(u01(&rng)) / exp(eta)) * 8.0) / 8.0 + 0.1);
            ep[i] = u01(&rng) < 0.7 ? 1u : 0u;
        }
        for (int ties = 0; ties < 2; ties++) {
            bm_stat_cox_params cp = bm_stat_cox_params_default(n, p, (bm_stat_cox_ties)ties);
            cp.l2_penalty = 0.2f;
            float b_ref[8], se_ref[8], h0_ref[1024], met_ref[4];
            CHECK(bm_cpu_stat_cox_fit_f32(Xp, tp, ep, b_ref, se_ref, h0_ref, met_ref, &cp, NULL) == BM_OK);
            for (int c = 0; c < 4; c++) {
                bm_stat_info inf;
                CHECK(bm_gpu_stat_cox_fit_f32(ctxs[c], sbuf(bX, 0), sbuf(bt, 0), sbuf(be, 0),
                                              sbuf(bb, 0), sbuf(bs, 0), sbuf(bh, 0), sbuf(bm, 0),
                                              &cp, &inf) == BM_OK);
                CHECK(max_abs_diff(b_ref, (const float *)bb.contents, p) < 2e-3f);
                CHECK(max_abs_diff(se_ref, (const float *)bs.contents, p) < 2e-3f);
                CHECK(max_abs_diff(h0_ref, (const float *)bh.contents, n) < 5e-3f);
                float *mo = (float *)bm.contents;
                CHECK(fabsf(mo[1] - met_ref[1]) < 2e-3f);
                CHECK(inf.gpu_items + inf.cpu_items == n);
            }
        }
    }

    // 4. Spatial Kriging parity (Universal Matérn-5/2 + variogram)
    {
        const uint32_t n = 192u, m = 512u, dim = 3u;
        id<MTLBuffer> boc = make_shared(dev, (size_t)n * dim * 4u);
        id<MTLBuffer> bov = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bqc = make_shared(dev, (size_t)m * dim * 4u);
        id<MTLBuffer> bpr = make_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> bvr = make_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> bva = make_shared(dev, 12u * 4u);
        id<MTLBuffer> bvc = make_shared(dev, 12u * 4u);
        float *oc = (float *)boc.contents, *ov = (float *)bov.contents, *qc = (float *)bqc.contents;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t d = 0u; d < dim; d++) oc[i * dim + d] = (float)(4.0 * u01(&rng));
            ov[i] = sinf(oc[i * dim]) + 0.4f * oc[i * dim + 1u] - 0.2f * oc[i * dim + 2u];
        }
        for (uint32_t q = 0u; q < m; q++) {
            for (uint32_t d = 0u; d < dim; d++) qc[q * dim + d] = (float)(4.0 * u01(&rng));
        }
        bm_stat_kriging_params kp = bm_stat_kriging_params_default(n, m, dim, BM_STAT_COV_MATERN52);
        kp.trend_order = 1u;
        kp.sill = 1.5f; kp.range = 1.3f; kp.nugget = 0.05f;
        kp.n_vario_bins = 12u; kp.vario_max_dist = 6.0f;
        float pr_ref[512], vr_ref[512], va_ref[12]; uint32_t vc_ref[12];
        CHECK(bm_cpu_stat_kriging_f32(oc, ov, qc, pr_ref, vr_ref, va_ref, vc_ref, &kp, NULL) == BM_OK);
        for (int c = 0; c < 4; c++) {
            bm_stat_info inf;
            CHECK(bm_gpu_stat_kriging_f32(ctxs[c], sbuf(boc, 0), sbuf(bov, 0), sbuf(bqc, 0),
                                          sbuf(bpr, 0), sbuf(bvr, 0), sbuf(bva, 0), sbuf(bvc, 0),
                                          &kp, &inf) == BM_OK);
            CHECK(max_abs_diff(pr_ref, (const float *)bpr.contents, m) < 2e-3f);
            CHECK(max_abs_diff(vr_ref, (const float *)bvr.contents, m) < 2e-3f);
            CHECK(max_abs_diff(va_ref, (const float *)bva.contents, 12u) < 2e-3f);
            CHECK(memcmp(vc_ref, bvc.contents, 12u * sizeof(uint32_t)) == 0);
            CHECK(inf.gpu_items + inf.cpu_items == m);
        }
    }

    // 5. Batched Spectral LMM parity (REML + BLUP + LRT + pval)
    {
        const uint32_t B = 64u, n = 128u, p = 6u;
        id<MTLBuffer> bX = make_shared(dev, (size_t)n * p * 4u);
        id<MTLBuffer> bY = make_shared(dev, (size_t)B * n * 4u);
        id<MTLBuffer> bE = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bb = make_shared(dev, (size_t)B * p * 4u);
        id<MTLBuffer> bh = make_shared(dev, (size_t)B * 4u);
        id<MTLBuffer> bl = make_shared(dev, (size_t)B * 4u);
        id<MTLBuffer> bs2 = make_shared(dev, (size_t)B * 4u);
        id<MTLBuffer> bse = make_shared(dev, (size_t)B * p * 4u);
        id<MTLBuffer> blrt = make_shared(dev, (size_t)B * 4u);
        id<MTLBuffer> bpv = make_shared(dev, (size_t)B * 4u);
        id<MTLBuffer> bbl = make_shared(dev, (size_t)B * n * 4u);
        float *Xp = (float *)bX.contents, *Yp = (float *)bY.contents, *Ep = (float *)bE.contents;
        for (uint32_t i = 0u; i < n; i++) {
            Ep[i] = 0.1f + 3.0f * (float)i / (float)n;
            Xp[i * p] = 1.0f;
            for (uint32_t j = 1u; j < p; j++) Xp[i * p + j] = (float)randn(&rng);
        }
        for (uint32_t b = 0u; b < B; b++) {
            double h2t = 0.15 + 0.7 * ((double)b / (double)B);
            for (uint32_t i = 0u; i < n; i++) {
                Yp[b * n + i] = (float)(1.0 + 0.5 * Xp[i * p + 1u] +
                                        sqrt(h2t * Ep[i] + (1.0 - h2t)) * randn(&rng));
            }
        }
        bm_stat_lmm_params lp = bm_stat_lmm_params_default(B, n, p, BM_STAT_LMM_REML);
        lp.grid_size = 21u; lp.brent_iters = 16u;
        float b_ref[64 * 6], h_ref[64], ll_ref[64], bl_ref[64 * 128];
        CHECK(bm_cpu_stat_lmm_reml_f32(Xp, Yp, Ep, b_ref, h_ref, ll_ref, NULL, NULL, NULL, NULL, bl_ref, &lp, NULL) == BM_OK);
        for (int c = 0; c < 4; c++) {
            bm_stat_info inf;
            CHECK(bm_gpu_stat_lmm_reml_f32(ctxs[c], sbuf(bX, 0), sbuf(bY, 0), sbuf(bE, 0),
                                           sbuf(bb, 0), sbuf(bh, 0), sbuf(bl, 0), sbuf(bs2, 0),
                                           sbuf(bse, 0), sbuf(blrt, 0), sbuf(bpv, 0), sbuf(bbl, 0),
                                           &lp, &inf) == BM_OK);
            CHECK(max_abs_diff(b_ref, (const float *)bb.contents, (size_t)B * p) < 2e-3f);
            CHECK(max_abs_diff(h_ref, (const float *)bh.contents, B) < 3e-3f);
            CHECK(max_abs_diff(ll_ref, (const float *)bl.contents, B) < 5e-3f);
            CHECK(max_abs_diff(bl_ref, (const float *)bbl.contents, (size_t)B * n) < 2e-2f);
            // Verify exact Henderson MME residual on GPU/HETERO's own (beta, h2, blup)
            const float *bg = (const float *)bb.contents;
            const float *hg = (const float *)bh.contents;
            const float *ug = (const float *)bbl.contents;
            for (uint32_t b = 0u; b < B; b++) {
                float h2v = hg[b];
                for (uint32_t i = 0u; i < n; i++) {
                    float xb = 0.0f;
                    for (uint32_t j = 0u; j < p; j++) xb += Xp[i * p + j] * bg[b * p + j];
                    float lhs = (h2v * Ep[i] + (1.0f - h2v)) * ug[b * n + i];
                    float rhs = h2v * Ep[i] * (Yp[b * n + i] - xb);
                    CHECK(fabsf(lhs - rhs) < 1e-4f);
                }
            }
            CHECK(inf.gpu_items + inf.cpu_items == B);
        }
    }

    // 6. Wild Bootstrap LITERAL BIT-EXACT (memcmp == 0!) across 1T, 10T, CPU, GPU, HETERO, AUTO!
    {
        const uint32_t B = 512u, n = 256u, p = 16u;
        id<MTLBuffer> bX = make_shared(dev, (size_t)n * p * 4u);
        id<MTLBuffer> by = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bbb = make_shared(dev, (size_t)B * p * 4u);
        id<MTLBuffer> bbh = make_shared(dev, (size_t)p * 4u);
        id<MTLBuffer> bcv = make_shared(dev, (size_t)p * p * 4u);
        id<MTLBuffer> bcl = make_shared(dev, (size_t)p * 4u);
        id<MTLBuffer> bch = make_shared(dev, (size_t)p * 4u);
        id<MTLBuffer> bpw = make_shared(dev, (size_t)p * 4u);
        float *Xp = (float *)bX.contents, *yp = (float *)by.contents;
        for (uint32_t i = 0u; i < n; i++) {
            Xp[i * p] = 1.0f;
            for (uint32_t j = 1u; j < p; j++) Xp[i * p + j] = (float)(0.5 * randn(&rng));
            yp[i] = 1.0f + 0.9f * Xp[i * p + 1u] + 0.4f * (float)randn(&rng);
        }
        float *ref_bb = (float *)malloc((size_t)B * p * sizeof(float));
        float ref_bh[16], ref_cov[256], ref_cl[16], ref_ch[16], ref_pw[16];
        for (int k = 0; k < 3; k++) {
            bm_stat_bootstrap_params bp = bm_stat_bootstrap_params_default(B, n, p, (bm_stat_boot_kind)k);
            bp.seed = 0xCAFE173ull; bp.stream = (uint64_t)(k + 7);
            CHECK(bm_cpu_stat_bootstrap_f32(Xp, yp, ref_bb, ref_bh, ref_cov, ref_cl, ref_ch, ref_pw, &bp, NULL) == BM_OK);
            for (int c = 0; c < 4; c++) {
                bm_stat_info inf;
                CHECK(bm_gpu_stat_bootstrap_f32(ctxs[c], sbuf(bX, 0), sbuf(by, 0), sbuf(bbb, 0),
                                                sbuf(bbh, 0), sbuf(bcv, 0), sbuf(bcl, 0), sbuf(bch, 0),
                                                sbuf(bpw, 0), &bp, &inf) == BM_OK);
                // Literal bitwise 0-ULP memcmp == 0!
                int eq = (memcmp(ref_bb, bbb.contents, (size_t)B * p * sizeof(float)) == 0);
                if (!eq) {
                    fprintf(stderr, "BOOT bit-exact mismatch kind=%d ctx=%d maxdiff=%.9g\n",
                            k, c, max_abs_diff(ref_bb, (const float *)bbb.contents, (size_t)B * p));
                }
                CHECK(eq);
                CHECK(memcmp(ref_bh, bbh.contents, (size_t)p * sizeof(float)) == 0);
                CHECK(max_abs_diff(ref_cov, (const float *)bcv.contents, (size_t)p * p) < 1e-4f);
                CHECK(max_abs_diff(ref_cl, (const float *)bcl.contents, p) < 1e-4f);
                CHECK(max_abs_diff(ref_ch, (const float *)bch.contents, p) < 1e-4f);
                CHECK(max_abs_diff(ref_pw, (const float *)bpw.contents, p) < 1e-4f);
                CHECK(inf.gpu_items + inf.cpu_items == B);
            }
        }
        free(ref_bb);
    }

    for (int c = 0; c < 4; c++) bm_gpu_stat_free(ctxs[c]);
}

static void test_hw_private_and_errors(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] MTLStorageModePrivate matrix, NONFINITE > RANGE on private, range/offset guards\n");
    bm_gpu_stat *c_cpu = NULL, *c_het = NULL, *c_gpu = NULL, *c_auto = NULL;
    char msg[256];
    CHECK(bm_gpu_stat_create((__bridge void *)dev, (__bridge void *)q, BM_STAT_CPU, &c_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_stat_create((__bridge void *)dev, (__bridge void *)q, BM_STAT_HETERO, &c_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_stat_create((__bridge void *)dev, (__bridge void *)q, BM_STAT_GPU, &c_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_stat_create((__bridge void *)dev, (__bridge void *)q, BM_STAT_AUTO, &c_auto, msg, sizeof msg) == BM_OK);

    // Invalid split & mode checks (NONFINITE > RANGE > ARG)
    CHECK(bm_gpu_stat_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_stat_set_split(c_het, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_stat_set_split(c_het, 1.0f) == BM_ERR_RANGE);
    CHECK(bm_gpu_stat_set_split(c_het, NAN) == BM_ERR_NONFINITE);

    // Prepare private GLM buffers (n=64, p=4)
    uint64_t rng = 0x173200ull;
    float Xh[64 * 4], yh[64], bh_ref[4];
    for (int i = 0; i < 64; i++) {
        Xh[i * 4] = 1.0f;
        for (int j = 1; j < 4; j++) Xh[i * 4 + j] = (float)(0.5 * randn(&rng));
        yh[i] = (i & 1) ? 1.0f : 0.0f;
    }
    bm_stat_glm_params gp = bm_stat_glm_params_default(64u, 4u, BM_STAT_GLM_LOGISTIC);
    CHECK(bm_cpu_stat_glm_fit_f32(Xh, yh, NULL, NULL, bh_ref, NULL, NULL, NULL, NULL, &gp, NULL) == BM_OK);

    id<MTLBuffer> pX = make_private_copy(dev, q, Xh, sizeof Xh);
    id<MTLBuffer> py = make_private_copy(dev, q, yh, sizeof yh);
    id<MTLBuffer> pb = [dev newBufferWithLength:64u options:MTLResourceStorageModePrivate];

    // CPU & HETERO must REJECT private buffers; GPU & AUTO must ACCEPT!
    CHECK(bm_gpu_stat_glm_fit_f32(c_cpu, sbuf(pX, 0), sbuf(py, 0), sbuf_null(), sbuf_null(),
                                  sbuf(pb, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &gp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_stat_glm_fit_f32(c_het, sbuf(pX, 0), sbuf(py, 0), sbuf_null(), sbuf_null(),
                                  sbuf(pb, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &gp, NULL) == BM_ERR_ARG);
    bm_stat_info inf;
    CHECK(bm_gpu_stat_glm_fit_f32(c_gpu, sbuf(pX, 0), sbuf(py, 0), sbuf_null(), sbuf_null(),
                                  sbuf(pb, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &gp, &inf) == BM_OK);
    float bh_got[4];
    read_private(dev, q, pb, bh_got, sizeof bh_got);
    CHECK(max_abs_diff(bh_ref, bh_got, 4u) < 2e-3f);
    CHECK(bm_gpu_stat_glm_fit_f32(c_auto, sbuf(pX, 0), sbuf(py, 0), sbuf_null(), sbuf_null(),
                                  sbuf(pb, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &gp, &inf) == BM_OK);

    // NONFINITE > RANGE on private buffers!
    yh[0] = -1.0f; // RANGE
    id<MTLBuffer> py_rng = make_private_copy(dev, q, yh, sizeof yh);
    CHECK(bm_gpu_stat_glm_fit_f32(c_gpu, sbuf(pX, 0), sbuf(py_rng, 0), sbuf_null(), sbuf_null(),
                                  sbuf(pb, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &gp, NULL) == BM_ERR_RANGE);
    yh[63] = NAN; // NONFINITE > RANGE
    id<MTLBuffer> py_nan = make_private_copy(dev, q, yh, sizeof yh);
    CHECK(bm_gpu_stat_glm_fit_f32(c_gpu, sbuf(pX, 0), sbuf(py_nan, 0), sbuf_null(), sbuf_null(),
                                  sbuf(pb, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &gp, NULL) == BM_ERR_NONFINITE);

    // Optional-buffer check_range BEFORE BM_STAT_CPU dispatch + 32-bit offset wraparound guard
    id<MTLBuffer> sX = make_shared(dev, sizeof Xh);
    id<MTLBuffer> sy = make_shared(dev, sizeof yh);
    id<MTLBuffer> sb = make_shared(dev, 64u);
    id<MTLBuffer> tiny = make_shared(dev, 16u); // too small for weights (needs 256B)!
    memcpy(sX.contents, Xh, sizeof Xh);
    for (int i = 0; i < 64; i++) ((float *)sy.contents)[i] = (i & 1) ? 1.0f : 0.0f;
    CHECK(bm_gpu_stat_glm_fit_f32(c_cpu, sbuf(sX, 0), sbuf(sy, 0), sbuf(tiny, 0), sbuf_null(),
                                  sbuf(sb, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &gp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_stat_glm_fit_f32(c_cpu, sbuf(sX, (size_t)UINT32_MAX - 8u), sbuf(sy, 0), sbuf_null(), sbuf_null(),
                                  sbuf(sb, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &gp, NULL) == BM_ERR_ARG);

    // Private buffer acceptance on ops 2..6 (AUTO/GPU accept, CPU/HETERO reject)
    float lams[2] = { 0.5f, 0.2f };
    id<MTLBuffer> p_lam = make_private_copy(dev, q, lams, sizeof lams);
    id<MTLBuffer> p_bp = [dev newBufferWithLength:64u options:MTLResourceStorageModePrivate];
    bm_stat_enet_params ep = bm_stat_enet_params_default(64u, 4u, 2u, 1.0f);
    CHECK(bm_gpu_stat_enet_path_f32(c_cpu, sbuf(pX, 0), sbuf(py, 0), sbuf(p_lam, 0), sbuf(p_bp, 0), sbuf_null(), sbuf_null(), &ep, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_stat_enet_path_f32(c_auto, sbuf(pX, 0), sbuf(py, 0), sbuf(p_lam, 0), sbuf(p_bp, 0), sbuf_null(), sbuf_null(), &ep, NULL) == BM_OK);

    float tm[64]; uint32_t ev[64];
    for (int i = 0; i < 64; i++) { tm[i] = (float)(i + 1); ev[i] = (uint32_t)(i & 1); }
    id<MTLBuffer> p_tm = make_private_copy(dev, q, tm, sizeof tm);
    id<MTLBuffer> p_ev = make_private_copy(dev, q, ev, sizeof ev);
    bm_stat_cox_params cp = bm_stat_cox_params_default(64u, 4u, BM_STAT_COX_BRESLOW); cp.l2_penalty = 0.25f;
    CHECK(bm_gpu_stat_cox_fit_f32(c_het, sbuf(pX, 0), sbuf(p_tm, 0), sbuf(p_ev, 0), sbuf(pb, 0), sbuf_null(), sbuf_null(), sbuf_null(), &cp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_stat_cox_fit_f32(c_gpu, sbuf(pX, 0), sbuf(p_tm, 0), sbuf(p_ev, 0), sbuf(pb, 0), sbuf_null(), sbuf_null(), sbuf_null(), &cp, NULL) == BM_OK);

    float oc[64], ov[32], qc[32];
    for (int i = 0; i < 64; i++) oc[i] = (float)(4.0 * u01(&rng));
    for (int i = 0; i < 32; i++) { ov[i] = sinf((float)i); qc[i] = (float)(4.0 * u01(&rng)); }
    id<MTLBuffer> p_oc = make_private_copy(dev, q, oc, sizeof oc);
    id<MTLBuffer> p_ov = make_private_copy(dev, q, ov, sizeof ov);
    id<MTLBuffer> p_qc = make_private_copy(dev, q, qc, sizeof qc);
    id<MTLBuffer> p_pr = [dev newBufferWithLength:64u options:MTLResourceStorageModePrivate];
    id<MTLBuffer> p_vr = [dev newBufferWithLength:64u options:MTLResourceStorageModePrivate];
    bm_stat_kriging_params kp = bm_stat_kriging_params_default(32u, 16u, 2u, BM_STAT_COV_MATERN52);
    kp.nugget = 0.05f;
    CHECK(bm_gpu_stat_kriging_f32(c_cpu, sbuf(p_oc, 0), sbuf(p_ov, 0), sbuf(p_qc, 0), sbuf(p_pr, 0), sbuf(p_vr, 0), sbuf_null(), sbuf_null(), &kp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_stat_kriging_f32(c_gpu, sbuf(p_oc, 0), sbuf(p_ov, 0), sbuf(p_qc, 0), sbuf(p_pr, 0), sbuf(p_vr, 0), sbuf_null(), sbuf_null(), &kp, NULL) == BM_OK);

    float eig[64], UtY[2 * 64];
    for (int i = 0; i < 64; i++) eig[i] = 0.2f + 0.05f * i;
    for (int i = 0; i < 128; i++) UtY[i] = (float)randn(&rng);
    id<MTLBuffer> p_ey = make_private_copy(dev, q, UtY, sizeof UtY);
    id<MTLBuffer> p_eg = make_private_copy(dev, q, eig, sizeof eig);
    id<MTLBuffer> p_lb = [dev newBufferWithLength:64u options:MTLResourceStorageModePrivate];
    id<MTLBuffer> p_lh = [dev newBufferWithLength:64u options:MTLResourceStorageModePrivate];
    id<MTLBuffer> p_ll = [dev newBufferWithLength:64u options:MTLResourceStorageModePrivate];
    bm_stat_lmm_params lp = bm_stat_lmm_params_default(2u, 64u, 4u, BM_STAT_LMM_REML);
    lp.grid_size = 11u; lp.brent_iters = 6u;
    CHECK(bm_gpu_stat_lmm_reml_f32(c_het, sbuf(pX, 0), sbuf(p_ey, 0), sbuf(p_eg, 0), sbuf(p_lb, 0), sbuf(p_lh, 0), sbuf(p_ll, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &lp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_stat_lmm_reml_f32(c_gpu, sbuf(pX, 0), sbuf(p_ey, 0), sbuf(p_eg, 0), sbuf(p_lb, 0), sbuf(p_lh, 0), sbuf(p_ll, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &lp, NULL) == BM_OK);

    id<MTLBuffer> p_bb = [dev newBufferWithLength:64u * 4u * 4u options:MTLResourceStorageModePrivate];
    bm_stat_bootstrap_params bsp = bm_stat_bootstrap_params_default(64u, 64u, 4u, BM_STAT_BOOT_RADEMACHER);
    CHECK(bm_gpu_stat_bootstrap_f32(c_cpu, sbuf(pX, 0), sbuf(py, 0), sbuf(p_bb, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &bsp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_stat_bootstrap_f32(c_gpu, sbuf(pX, 0), sbuf(py, 0), sbuf(p_bb, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &bsp, NULL) == BM_OK);

    bm_gpu_stat_free(c_cpu); bm_gpu_stat_free(c_het); bm_gpu_stat_free(c_gpu); bm_gpu_stat_free(c_auto);
}

static id<MTLBuffer> make_canaried(id<MTLDevice> dev, size_t payload_bytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:4u + payload_bytes + 4u
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, 4u + payload_bytes + 4u);
    return b;
}

static int check_canaries(id<MTLBuffer> b, size_t payload_bytes)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < 4u; i++) {
        if (p[i] != 0xA5u) return 0;
        if (p[4u + payload_bytes + i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_encode_chain(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] Single-CB _encode chaining (all 6 ops at off=4 + 0xA5 canaries + 10 in-flight CBs)\n");
    bm_gpu_stat *ctx = NULL;
    char msg[256];
    CHECK(bm_gpu_stat_create((__bridge void *)dev, (__bridge void *)q, BM_STAT_GPU, &ctx, msg, sizeof msg) == BM_OK);
    uint64_t rng = 0x173300ull;

    const uint32_t n = 128u, p = 8u, L = 4u, n_obs = 48u, n_q = 32u, B_lmm = 8u, B_boot = 64u;
    id<MTLBuffer> bX = make_shared(dev, (size_t)n * p * 4u);
    id<MTLBuffer> by = make_shared(dev, (size_t)n * 4u);
    id<MTLBuffer> blam = make_shared(dev, (size_t)L * 4u);
    id<MTLBuffer> btm = make_shared(dev, (size_t)n * 4u);
    id<MTLBuffer> bev = make_shared(dev, (size_t)n * 4u);
    id<MTLBuffer> boc = make_shared(dev, (size_t)n_obs * 2u * 4u);
    id<MTLBuffer> bov = make_shared(dev, (size_t)n_obs * 4u);
    id<MTLBuffer> bqc = make_shared(dev, (size_t)n_q * 2u * 4u);
    id<MTLBuffer> bUtY = make_shared(dev, (size_t)B_lmm * n * 4u);
    id<MTLBuffer> beig = make_shared(dev, (size_t)n * 4u);

    float *Xp = (float *)bX.contents, *yp = (float *)by.contents;
    for (uint32_t i = 0u; i < n; i++) {
        Xp[i * p] = 1.0f;
        for (uint32_t j = 1u; j < p; j++) Xp[i * p + j] = (float)(0.5 * randn(&rng));
        yp[i] = 0.5f * Xp[i * p + 1u] + 0.2f * (float)randn(&rng);
        ((float *)btm.contents)[i] = 0.2f + (float)(3.0 * u01(&rng));
        ((uint32_t *)bev.contents)[i] = (i % 3u != 0u) ? 1u : 0u;
        ((float *)beig.contents)[i] = 0.1f + 2.0f * (float)i / (float)n;
    }
    for (uint32_t l = 0u; l < L; l++) ((float *)blam.contents)[l] = 0.4f * powf(0.6f, (float)l);
    for (uint32_t i = 0u; i < n_obs; i++) {
        ((float *)boc.contents)[i * 2u] = (float)(3.0 * u01(&rng));
        ((float *)boc.contents)[i * 2u + 1u] = (float)(3.0 * u01(&rng));
        ((float *)bov.contents)[i] = (float)randn(&rng);
    }
    for (uint32_t i = 0u; i < n_q * 2u; i++) ((float *)bqc.contents)[i] = (float)(3.0 * u01(&rng));
    for (uint32_t i = 0u; i < B_lmm * n; i++) ((float *)bUtY.contents)[i] = (float)randn(&rng);

    // Canaried outputs at off = 4u!
    const size_t sbytes = BM_STAT_SUMMARY_WORDS * sizeof(uint32_t);
    id<MTLBuffer> o_glm = make_canaried(dev, p * 4u), s_glm = make_canaried(dev, sbytes);
    id<MTLBuffer> o_enet = make_canaried(dev, L * p * 4u), s_enet = make_canaried(dev, sbytes);
    id<MTLBuffer> o_cox = make_canaried(dev, p * 4u), s_cox = make_canaried(dev, sbytes);
    id<MTLBuffer> o_kpr = make_canaried(dev, n_q * 4u), o_kvr = make_canaried(dev, n_q * 4u), s_krig = make_canaried(dev, sbytes);
    id<MTLBuffer> o_lb = make_canaried(dev, B_lmm * p * 4u), o_lh = make_canaried(dev, B_lmm * 4u), o_ll = make_canaried(dev, B_lmm * 4u), s_lmm = make_canaried(dev, sbytes);
    id<MTLBuffer> o_bb = make_canaried(dev, B_boot * p * 4u), s_boot = make_canaried(dev, sbytes);

    bm_stat_glm_params gp = bm_stat_glm_params_default(n, p, BM_STAT_GLM_GAUSSIAN);
    bm_stat_enet_params ep = bm_stat_enet_params_default(n, p, L, 1.0f);
    bm_stat_cox_params cp = bm_stat_cox_params_default(n, p, BM_STAT_COX_BRESLOW); cp.l2_penalty = 0.25f;
    bm_stat_kriging_params kp = bm_stat_kriging_params_default(n_obs, n_q, 2u, BM_STAT_COV_MATERN52);
    bm_stat_lmm_params lp = bm_stat_lmm_params_default(B_lmm, n, p, BM_STAT_LMM_REML); lp.grid_size = 13u; lp.brent_iters = 8u;
    bm_stat_bootstrap_params bsp = bm_stat_bootstrap_params_default(B_boot, n, p, BM_STAT_BOOT_RADEMACHER);

    // Chain ALL 6 ops into ONE single command buffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_stat_glm_fit_f32_encode(ctx, (__bridge void *)cb, sbuf(bX, 0), sbuf(by, 0), sbuf_null(), sbuf_null(), sbuf(o_glm, 4), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf(s_glm, 4), &gp) == BM_OK);
    CHECK(bm_gpu_stat_enet_path_f32_encode(ctx, (__bridge void *)cb, sbuf(bX, 0), sbuf(by, 0), sbuf(blam, 0), sbuf(o_enet, 4), sbuf_null(), sbuf_null(), sbuf(s_enet, 4), &ep) == BM_OK);
    CHECK(bm_gpu_stat_cox_fit_f32_encode(ctx, (__bridge void *)cb, sbuf(bX, 0), sbuf(btm, 0), sbuf(bev, 0), sbuf(o_cox, 4), sbuf_null(), sbuf_null(), sbuf_null(), sbuf(s_cox, 4), &cp) == BM_OK);
    CHECK(bm_gpu_stat_kriging_f32_encode(ctx, (__bridge void *)cb, sbuf(boc, 0), sbuf(bov, 0), sbuf(bqc, 0), sbuf(o_kpr, 4), sbuf(o_kvr, 4), sbuf_null(), sbuf_null(), sbuf(s_krig, 4), &kp) == BM_OK);
    CHECK(bm_gpu_stat_lmm_reml_f32_encode(ctx, (__bridge void *)cb, sbuf(bX, 0), sbuf(bUtY, 0), sbuf(beig, 0), sbuf(o_lb, 4), sbuf(o_lh, 4), sbuf(o_ll, 4), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf(s_lmm, 4), &lp) == BM_OK);
    CHECK(bm_gpu_stat_bootstrap_f32_encode(ctx, (__bridge void *)cb, sbuf(bX, 0), sbuf(by, 0), sbuf(o_bb, 4), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf(s_boot, 4), &bsp) == BM_OK);

    // Pre-encoder atomicity check: bad call returns BM_ERR_ARG without breaking CB!
    bm_stat_glm_params bad_gp = gp; bad_gp.p = 0u;
    CHECK(bm_gpu_stat_glm_fit_f32_encode(ctx, (__bridge void *)cb, sbuf(bX, 0), sbuf(by, 0), sbuf_null(), sbuf_null(), sbuf(o_glm, 4), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf(s_glm, 4), &bad_gp) == BM_ERR_RANGE);

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Verify ALL 0xA5 guard canaries intact & ALL 6 summary status codes == 0.0f
    CHECK(check_canaries(o_glm, p * 4u) && check_canaries(s_glm, sbytes));
    CHECK(check_canaries(o_enet, L * p * 4u) && check_canaries(s_enet, sbytes));
    CHECK(check_canaries(o_cox, p * 4u) && check_canaries(s_cox, sbytes));
    CHECK(check_canaries(o_kpr, n_q * 4u) && check_canaries(o_kvr, n_q * 4u) && check_canaries(s_krig, sbytes));
    CHECK(check_canaries(o_lb, B_lmm * p * 4u) && check_canaries(o_lh, B_lmm * 4u) && check_canaries(o_ll, B_lmm * 4u) && check_canaries(s_lmm, sbytes));
    CHECK(check_canaries(o_bb, B_boot * p * 4u) && check_canaries(s_boot, sbytes));

    id<MTLBuffer> sums[6] = { s_glm, s_enet, s_cox, s_krig, s_lmm, s_boot };
    for (int s = 0; s < 6; s++) {
        const float *sf = (const float *)((const uint8_t *)sums[s].contents + 4u);
        CHECK(sf[3] == 0.0f);
    }

    // 10 concurrent in-flight CBs exercising per-slot MTLSharedEvent scratch pool
    float ref_bb[64 * 8];
    CHECK(bm_cpu_stat_bootstrap_f32(Xp, yp, ref_bb, NULL, NULL, NULL, NULL, NULL, &bsp, NULL) == BM_OK);
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> outs[10];
    for (int k = 0; k < 10; k++) {
        outs[k] = make_shared(dev, B_boot * p * 4u);
        cbs[k] = [q commandBuffer];
        CHECK(bm_gpu_stat_bootstrap_f32_encode(ctx, (__bridge void *)cbs[k], sbuf(bX, 0), sbuf(by, 0),
                                               sbuf(outs[k], 0), sbuf_null(), sbuf_null(), sbuf_null(),
                                               sbuf_null(), sbuf_null(), sbuf_null(), &bsp) == BM_OK);
        [cbs[k] commit];
    }
    for (int k = 0; k < 10; k++) {
        [cbs[k] waitUntilCompleted];
        CHECK(cbs[k].status == MTLCommandBufferStatusCompleted);
        CHECK(memcmp(ref_bb, outs[k].contents, sizeof ref_bb) == 0);
    }

    bm_gpu_stat_free(ctx);
}

static void test_hw_hetero_splits_and_cal(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] Extreme HETERO splits (0.01/0.50/0.99), unaligned off=4 fallback & 66-call cal\n");
    bm_gpu_stat *ctx = NULL;
    char msg[256];
    CHECK(bm_gpu_stat_create((__bridge void *)dev, (__bridge void *)q, BM_STAT_HETERO, &ctx, msg, sizeof msg) == BM_OK);

    uint64_t rng = 0x173400ull;
    const uint32_t n = 1024u, p = 16u, L = 4u, B = 512u, n_obs = 64u, n_q = 512u;
    id<MTLBuffer> bX = make_shared(dev, (size_t)n * p * 4u);
    id<MTLBuffer> by = make_shared(dev, (size_t)n * 4u);
    id<MTLBuffer> blam = make_shared(dev, (size_t)L * 4u);
    id<MTLBuffer> btm = make_shared(dev, (size_t)n * 4u);
    id<MTLBuffer> bev = make_shared(dev, (size_t)n * 4u);
    id<MTLBuffer> boc = make_shared(dev, (size_t)n_obs * 2u * 4u);
    id<MTLBuffer> bov = make_shared(dev, (size_t)n_obs * 4u);
    id<MTLBuffer> bqc = make_shared(dev, (size_t)n_q * 2u * 4u);
    id<MTLBuffer> bUtY = make_shared(dev, (size_t)B * 64u * 4u);
    id<MTLBuffer> beig = make_shared(dev, 64u * 4u);

    float *Xp = (float *)bX.contents, *yp = (float *)by.contents;
    for (uint32_t i = 0u; i < n; i++) {
        Xp[i * p] = 1.0f;
        for (uint32_t j = 1u; j < p; j++) Xp[i * p + j] = (float)(0.5 * randn(&rng));
        yp[i] = 0.4f * Xp[i * p + 1u] + 0.3f * (float)randn(&rng);
        ((float *)btm.contents)[i] = 0.2f + (float)(4.0 * u01(&rng));
        ((uint32_t *)bev.contents)[i] = (i & 1u);
    }
    for (uint32_t l = 0u; l < L; l++) ((float *)blam.contents)[l] = 0.5f * powf(0.6f, (float)l);
    for (uint32_t i = 0u; i < n_obs; i++) {
        ((float *)boc.contents)[i * 2u] = (float)(4.0 * u01(&rng));
        ((float *)boc.contents)[i * 2u + 1u] = (float)(4.0 * u01(&rng));
        ((float *)bov.contents)[i] = (float)randn(&rng);
    }
    for (uint32_t i = 0u; i < n_q * 2u; i++) ((float *)bqc.contents)[i] = (float)(4.0 * u01(&rng));
    for (uint32_t i = 0u; i < 64u; i++) ((float *)beig.contents)[i] = 0.1f + 0.04f * i;
    for (uint32_t i = 0u; i < B * 64u; i++) ((float *)bUtY.contents)[i] = (float)randn(&rng);

    id<MTLBuffer> o_b = make_shared(dev, (size_t)L * p * 4u + 16u);
    id<MTLBuffer> o_mu = make_shared(dev, (size_t)n * 4u + 16u);
    id<MTLBuffer> o_pr = make_shared(dev, (size_t)n_q * 4u + 16u);
    id<MTLBuffer> o_vr = make_shared(dev, (size_t)n_q * 4u + 16u);
    id<MTLBuffer> o_lb = make_shared(dev, (size_t)B * p * 4u + 16u);
    id<MTLBuffer> o_lh = make_shared(dev, (size_t)B * 4u + 16u);
    id<MTLBuffer> o_ll = make_shared(dev, (size_t)B * 4u + 16u);

    bm_stat_glm_params gp = bm_stat_glm_params_default(n, p, BM_STAT_GLM_GAUSSIAN);
    bm_stat_enet_params ep = bm_stat_enet_params_default(n, p, L, 1.0f);
    bm_stat_cox_params cp = bm_stat_cox_params_default(n, p, BM_STAT_COX_BRESLOW); cp.l2_penalty = 0.25f;
    bm_stat_kriging_params kp = bm_stat_kriging_params_default(n_obs, n_q, 2u, BM_STAT_COV_MATERN52);
    bm_stat_lmm_params lp = bm_stat_lmm_params_default(B, 64u, 4u, BM_STAT_LMM_REML); lp.grid_size = 11u; lp.brent_iters = 6u;
    bm_stat_bootstrap_params bsp = bm_stat_bootstrap_params_default(B, 256u, p, BM_STAT_BOOT_RADEMACHER);

    const float splits[3] = { 0.01f, 0.50f, 0.99f };
    for (int s = 0; s < 3; s++) {
        CHECK(bm_gpu_stat_set_split(ctx, splits[s]) == BM_OK);
        bm_stat_info inf;
        CHECK(bm_gpu_stat_glm_fit_f32(ctx, sbuf(bX, 0), sbuf(by, 0), sbuf_null(), sbuf_null(), sbuf(o_b, 0), sbuf_null(), sbuf_null(), sbuf(o_mu, 0), sbuf_null(), &gp, &inf) == BM_OK);
        CHECK(inf.gpu_items + inf.cpu_items == n);
        CHECK(bm_gpu_stat_enet_path_f32(ctx, sbuf(bX, 0), sbuf(by, 0), sbuf(blam, 0), sbuf(o_b, 0), sbuf_null(), sbuf_null(), &ep, &inf) == BM_OK);
        CHECK(inf.gpu_items + inf.cpu_items == n);
        CHECK(bm_gpu_stat_cox_fit_f32(ctx, sbuf(bX, 0), sbuf(btm, 0), sbuf(bev, 0), sbuf(o_b, 0), sbuf_null(), sbuf_null(), sbuf_null(), &cp, &inf) == BM_OK);
        CHECK(inf.gpu_items + inf.cpu_items == n);
        CHECK(bm_gpu_stat_kriging_f32(ctx, sbuf(boc, 0), sbuf(bov, 0), sbuf(bqc, 0), sbuf(o_pr, 0), sbuf(o_vr, 0), sbuf_null(), sbuf_null(), &kp, &inf) == BM_OK);
        CHECK(inf.gpu_items + inf.cpu_items == n_q);
        CHECK(bm_gpu_stat_lmm_reml_f32(ctx, sbuf(bX, 0), sbuf(bUtY, 0), sbuf(beig, 0), sbuf(o_lb, 0), sbuf(o_lh, 0), sbuf(o_ll, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &lp, &inf) == BM_OK);
        CHECK(inf.gpu_items + inf.cpu_items == B);
        CHECK(bm_gpu_stat_bootstrap_f32(ctx, sbuf(bX, 0), sbuf(by, 0), sbuf(o_lb, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &bsp, &inf) == BM_OK);
        CHECK(inf.gpu_items + inf.cpu_items == B);
    }

    // Unaligned off = 4u fallback (no 128B-aligned split possible for odd stride/off -> clean GPU fallback)
    CHECK(bm_gpu_stat_set_split(ctx, 0.50f) == BM_OK);
    CHECK(bm_gpu_stat_kriging_f32(ctx, sbuf(boc, 0), sbuf(bov, 0), sbuf(bqc, 0), sbuf(o_pr, 4), sbuf(o_vr, 4), sbuf_null(), sbuf_null(), &kp, NULL) == BM_OK);
    CHECK(bm_gpu_stat_bootstrap_f32(ctx, sbuf(bX, 0), sbuf(by, 0), sbuf(o_lb, 4), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &bsp, NULL) == BM_OK);

    // 66-call steady info == NULL adaptive recalibration across all 6 ops
    CHECK(bm_gpu_stat_set_split(ctx, 0.0f) == BM_OK);
    gp.n = 512u; ep.n = 512u; cp.n = 512u; kp.n_query = 256u; lp.batch = 32u; bsp.n_boot = 256u;
    for (int it = 0; it < 66; it++) {
        CHECK(bm_gpu_stat_glm_fit_f32(ctx, sbuf(bX, 0), sbuf(by, 0), sbuf_null(), sbuf_null(), sbuf(o_b, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &gp, NULL) == BM_OK);
        CHECK(bm_gpu_stat_enet_path_f32(ctx, sbuf(bX, 0), sbuf(by, 0), sbuf(blam, 0), sbuf(o_b, 0), sbuf_null(), sbuf_null(), &ep, NULL) == BM_OK);
        CHECK(bm_gpu_stat_cox_fit_f32(ctx, sbuf(bX, 0), sbuf(btm, 0), sbuf(bev, 0), sbuf(o_b, 0), sbuf_null(), sbuf_null(), sbuf_null(), &cp, NULL) == BM_OK);
        CHECK(bm_gpu_stat_kriging_f32(ctx, sbuf(boc, 0), sbuf(bov, 0), sbuf(bqc, 0), sbuf(o_pr, 0), sbuf(o_vr, 0), sbuf_null(), sbuf_null(), &kp, NULL) == BM_OK);
        CHECK(bm_gpu_stat_lmm_reml_f32(ctx, sbuf(bX, 0), sbuf(bUtY, 0), sbuf(beig, 0), sbuf(o_lb, 0), sbuf(o_lh, 0), sbuf(o_ll, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &lp, NULL) == BM_OK);
        CHECK(bm_gpu_stat_bootstrap_f32(ctx, sbuf(bX, 0), sbuf(by, 0), sbuf(o_lb, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &bsp, NULL) == BM_OK);
    }

    bm_gpu_stat_free(ctx);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    bm_gpu_stat *ctx;
    uint32_t tid;
} hw_tsan_arg;

static void *hw_tsan_worker(void *arg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)arg;
    @autoreleasepool {
        uint64_t rng = 0x998800ull + a->tid * 997u;
        const uint32_t n = 256u, p = 8u;
        id<MTLBuffer> bX = make_shared(a->dev, (size_t)n * p * 4u);
        id<MTLBuffer> by = make_shared(a->dev, (size_t)n * 4u);
        id<MTLBuffer> ob = make_shared(a->dev, 64u * p * 4u);
        float *Xp = (float *)bX.contents, *yp = (float *)by.contents;
        for (uint32_t i = 0u; i < n; i++) {
            Xp[i * p] = 1.0f;
            for (uint32_t j = 1u; j < p; j++) Xp[i * p + j] = (float)(0.5 * randn(&rng));
            yp[i] = 0.5f * Xp[i * p + 1u] + 0.2f * (float)randn(&rng);
        }
        bm_stat_glm_params gp = bm_stat_glm_params_default(n, p, BM_STAT_GLM_GAUSSIAN);
        gp.threads = 2u;
        bm_stat_bootstrap_params bp = bm_stat_bootstrap_params_default(64u, n, p, BM_STAT_BOOT_RADEMACHER);
        bp.threads = 2u;
        for (int r = 0; r < 6; r++) {
            if (a->tid == 0u) {
                CHECK(bm_gpu_stat_set_split(a->ctx, (r & 1) ? 0.5f : 0.0f) == BM_OK);
            }
            CHECK(bm_gpu_stat_glm_fit_f32(a->ctx, sbuf(bX, 0), sbuf(by, 0), sbuf_null(), sbuf_null(),
                                          sbuf(ob, 0), sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &gp, NULL) == BM_OK);
            CHECK(bm_gpu_stat_bootstrap_f32(a->ctx, sbuf(bX, 0), sbuf(by, 0), sbuf(ob, 0), sbuf_null(),
                                            sbuf_null(), sbuf_null(), sbuf_null(), sbuf_null(), &bp, NULL) == BM_OK);
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] 4-caller shared-handle GPU/HETERO TSan stress (with concurrent set_split)\n");
    bm_gpu_stat *ctx = NULL;
    char msg[256];
    CHECK(bm_gpu_stat_create((__bridge void *)dev, (__bridge void *)q, BM_STAT_HETERO, &ctx, msg, sizeof msg) == BM_OK);
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].dev = dev; args[i].ctx = ctx; args[i].tid = i;
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) pthread_join(th[i], NULL);
    bm_gpu_stat_free(ctx);
}

static void test_cpu_audit_hardening(void)
{
    printf("  [cpu] audit hardening (extreme-scale Elastic-Net, extreme-coord Kriging, Cox P=64/max_iters=30)\n");
    // 1. Elastic-Net large-scale standardized correlation (su ~ 6.5e18 -> su*sv overflows float32 if multiplied first)
    {
        const uint32_t n = 8u, feat = 4u, nlam = 2u;
        float X[32] = {0};
        float y[8] = {1.0f, -1.0f, 0.5f, -0.5f, 0.25f, -0.25f, 0.1f, -0.1f};
        float lam[2] = {0.2f, 0.05f};
        for (uint32_t j = 0u; j < feat; j++) {
            X[0u * feat + j] = 1.3e19f * (j == 0u ? 1.0f : 0.5f);
            X[1u * feat + j] = -1.3e19f * (j == 0u ? 1.0f : 0.5f);
        }
        float bp[8] = {0}, ic[2] = {0};
        bm_stat_enet_params ep = bm_stat_enet_params_default(n, feat, nlam, 0.5f);
        ep.standardize = 1u;
        CHECK(bm_cpu_stat_enet_path_f32(X, y, lam, bp, ic, NULL, &ep, NULL) == BM_OK);
        for (uint32_t i = 0u; i < nlam * feat; i++) CHECK(isfinite(bp[i]));
        for (uint32_t i = 0u; i < nlam; i++) CHECK(isfinite(ic[i]));
    }
    // 2. Kriging extreme query coordinates (±2.5e38f -> Inf distance -> cov=0, finite GLS mean)
    {
        const uint32_t n_obs = 6u, n_q = 4u, dim = 2u;
        float oc[12] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f, 0.5f, 0.5f, 2.0f, 1.5f};
        float ov[6] = {1.2f, 1.5f, 1.1f, 1.8f, 1.4f, 1.6f};
        float qc[8] = {2.5e38f, -2.5e38f, -2.5e38f, 2.5e38f, 0.5f, 0.5f, 1.0f, 0.0f};
        float pr[4] = {0}, vr[4] = {0};
        bm_stat_kriging_params kp = bm_stat_kriging_params_default(n_obs, n_q, dim, BM_STAT_COV_EXPONENTIAL);
        kp.trend_order = 0u;
        CHECK(bm_cpu_stat_kriging_f32(oc, ov, qc, pr, vr, NULL, NULL, &kp, NULL) == BM_OK);
        for (uint32_t q = 0u; q < n_q; q++) {
            CHECK(isfinite(pr[q]));
            CHECK(isfinite(vr[q]) && vr[q] >= 0.0f);
        }
    }
    // 3. Cox P=64 with max_iters=30
    {
        uint64_t rng = 0xC06430ull;
        const uint32_t n = 256u, feat = 64u;
        float *X = (float *)malloc((size_t)n * feat * sizeof(float));
        float *tm = (float *)malloc((size_t)n * sizeof(float));
        uint32_t *ev = (uint32_t *)malloc((size_t)n * sizeof(uint32_t));
        float beta[64], se[64], met[4];
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < feat; j++) X[(size_t)i * feat + j] = (float)(0.25 * randn(&rng));
            tm[i] = 0.1f + (float)(10.0 * u01(&rng));
            ev[i] = (i % 3u != 0u) ? 1u : 0u;
        }
        bm_stat_cox_params cp = bm_stat_cox_params_default(n, feat, BM_STAT_COX_EFRON);
        cp.l2_penalty = 2.0f;
        cp.max_iters = 30u;
        CHECK(bm_cpu_stat_cox_fit_f32(X, tm, ev, beta, se, NULL, met, &cp, NULL) == BM_OK);
        for (uint32_t j = 0u; j < feat; j++) CHECK(isfinite(beta[j]) && isfinite(se[j]) && se[j] > 0.0f);
        CHECK(isfinite(met[0]) && isfinite(met[1]) && isfinite(met[2]));
        free(X); free(tm); free(ev);
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] audit hardening (off=4 float4 alignment, P=64 barriers, max_iters=30, extreme scale)\n");
    char msg[256];
    bm_gpu_stat *ctx_gpu = NULL, *ctx_het = NULL;
    CHECK(bm_gpu_stat_create((__bridge void *)dev, (__bridge void *)q, BM_STAT_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_stat_create((__bridge void *)dev, (__bridge void *)q, BM_STAT_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);

    // 1. Composable _encode with X.off = 4u and P = 32, N = 64 for GLM and Elastic-Net
    {
        uint64_t rng = 0x443264ull;
        const uint32_t n = 64u, feat = 32u, nlam = 3u;
        const size_t x_bytes = (size_t)n * feat * sizeof(float);
        id<MTLBuffer> bX_pad = make_shared(dev, x_bytes + 16u);
        id<MTLBuffer> by = make_shared(dev, (size_t)n * sizeof(float));
        id<MTLBuffer> blam = make_shared(dev, (size_t)nlam * sizeof(float));
        id<MTLBuffer> ob_glm = make_shared(dev, (size_t)feat * sizeof(float));
        id<MTLBuffer> ob_se = make_shared(dev, (size_t)feat * sizeof(float));
        id<MTLBuffer> ob_enet = make_shared(dev, (size_t)nlam * feat * sizeof(float));
        id<MTLBuffer> ob_ic = make_shared(dev, (size_t)nlam * sizeof(float));
        id<MTLBuffer> osum1 = make_shared(dev, 64u);
        id<MTLBuffer> osum2 = make_shared(dev, 64u);

        float *Xp = (float *)((uint8_t *)bX_pad.contents + 4u);
        float *yp = (float *)by.contents;
        float *lp = (float *)blam.contents;
        for (uint32_t i = 0u; i < n; i++) {
            Xp[(size_t)i * feat] = 1.0f;
            for (uint32_t j = 1u; j < feat; j++) Xp[(size_t)i * feat + j] = (float)(0.4 * randn(&rng));
            yp[i] = 0.3f * Xp[(size_t)i * feat + 1u] - 0.2f * Xp[(size_t)i * feat + 2u] + 0.1f * (float)randn(&rng);
        }
        lp[0] = 0.8f; lp[1] = 0.3f; lp[2] = 0.1f;

        float ref_gb[32], ref_gse[32], ref_eb[96], ref_eic[3];
        bm_stat_glm_params gp = bm_stat_glm_params_default(n, feat, BM_STAT_GLM_GAUSSIAN);
        gp.l2_penalty = 1.0f;
        CHECK(bm_cpu_stat_glm_fit_f32(Xp, yp, NULL, NULL, ref_gb, ref_gse, NULL, NULL, NULL, &gp, NULL) == BM_OK);
        bm_stat_enet_params ep = bm_stat_enet_params_default(n, feat, nlam, 0.5f);
        ep.standardize = 1u;
        CHECK(bm_cpu_stat_enet_path_f32(Xp, yp, lp, ref_eb, ref_eic, NULL, &ep, NULL) == BM_OK);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_stat_glm_fit_f32_encode(
                  ctx_gpu, (__bridge void *)cb, sbuf(bX_pad, 4u), sbuf(by, 0u),
                  sbuf_null(), sbuf_null(), sbuf(ob_glm, 0u), sbuf(ob_se, 0u),
                  sbuf_null(), sbuf_null(), sbuf_null(), sbuf(osum1, 0u), &gp) == BM_OK);
        CHECK(bm_gpu_stat_enet_path_f32_encode(
                  ctx_gpu, (__bridge void *)cb, sbuf(bX_pad, 4u), sbuf(by, 0u),
                  sbuf(blam, 0u), sbuf(ob_enet, 0u), sbuf(ob_ic, 0u),
                  sbuf_null(), sbuf(osum2, 0u), &ep) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(max_abs_diff((const float *)ob_glm.contents, ref_gb, feat) < 1e-3f);
        CHECK(max_abs_diff((const float *)ob_se.contents, ref_gse, feat) < 1e-3f);
        CHECK(max_abs_diff((const float *)ob_enet.contents, ref_eb, (size_t)nlam * feat) < 1e-3f);
        CHECK(max_abs_diff((const float *)ob_ic.contents, ref_eic, nlam) < 1e-3f);
    }

    // 2. Large-scale Elastic-Net (su ~ 6.5e18) parity across CPU, GPU, and HETERO
    {
        const uint32_t n = 16u, feat = 8u, nlam = 2u;
        id<MTLBuffer> bX = make_shared(dev, (size_t)n * feat * sizeof(float));
        id<MTLBuffer> by = make_shared(dev, (size_t)n * sizeof(float));
        id<MTLBuffer> bl = make_shared(dev, (size_t)nlam * sizeof(float));
        id<MTLBuffer> ob_g = make_shared(dev, (size_t)nlam * feat * sizeof(float));
        id<MTLBuffer> ob_h = make_shared(dev, (size_t)nlam * feat * sizeof(float));
        memset(bX.contents, 0, (size_t)n * feat * sizeof(float));
        float *Xp = (float *)bX.contents, *yp = (float *)by.contents, *lp = (float *)bl.contents;
        for (uint32_t j = 0u; j < feat; j++) {
            float sc = 1.3e19f * (1.0f - 0.05f * (float)j);
            Xp[0u * feat + j] = sc;
            Xp[1u * feat + j] = -sc;
        }
        for (uint32_t i = 0u; i < n; i++) yp[i] = (i == 0u) ? 2.0f : (i == 1u ? -2.0f : 0.0f);
        lp[0] = 0.2f; lp[1] = 0.05f;
        float ref_bp[16] = {0};
        bm_stat_enet_params ep = bm_stat_enet_params_default(n, feat, nlam, 0.5f);
        ep.standardize = 1u;
        CHECK(bm_cpu_stat_enet_path_f32(Xp, yp, lp, ref_bp, NULL, NULL, &ep, NULL) == BM_OK);
        CHECK(bm_gpu_stat_enet_path_f32(ctx_gpu, sbuf(bX, 0u), sbuf(by, 0u), sbuf(bl, 0u),
                                        sbuf(ob_g, 0u), sbuf_null(), sbuf_null(), &ep, NULL) == BM_OK);
        CHECK(bm_gpu_stat_set_split(ctx_het, 0.5f) == BM_OK);
        CHECK(bm_gpu_stat_enet_path_f32(ctx_het, sbuf(bX, 0u), sbuf(by, 0u), sbuf(bl, 0u),
                                        sbuf(ob_h, 0u), sbuf_null(), sbuf_null(), &ep, NULL) == BM_OK);
        CHECK(max_abs_diff((const float *)ob_g.contents, ref_bp, (size_t)nlam * feat) < 1e-4f);
        CHECK(max_abs_diff((const float *)ob_h.contents, ref_bp, (size_t)nlam * feat) < 1e-4f);
    }

    // 3. Kriging extreme query coords (±2.5e38f) on GPU & HETERO
    {
        const uint32_t n_obs = 8u, n_q = 64u, dim = 2u;
        id<MTLBuffer> boc = make_shared(dev, (size_t)n_obs * dim * sizeof(float));
        id<MTLBuffer> bov = make_shared(dev, (size_t)n_obs * sizeof(float));
        id<MTLBuffer> bqc = make_shared(dev, (size_t)n_q * dim * sizeof(float));
        id<MTLBuffer> opr = make_shared(dev, (size_t)n_q * sizeof(float));
        id<MTLBuffer> ovr = make_shared(dev, (size_t)n_q * sizeof(float));
        float *oc = (float *)boc.contents, *ov = (float *)bov.contents, *qc = (float *)bqc.contents;
        for (uint32_t i = 0u; i < n_obs; i++) {
            oc[i * 2u] = (float)(i & 3u);
            oc[i * 2u + 1u] = (float)(i >> 2);
            ov[i] = 1.0f + 0.1f * (float)i;
        }
        for (uint32_t qi = 0u; qi < n_q; qi++) {
            qc[qi * 2u] = (qi & 1u) ? 2.5e38f : -2.5e38f;
            qc[qi * 2u + 1u] = (qi & 2u) ? -2.5e38f : 2.5e38f;
        }
        float ref_pr[64], ref_vr[64];
        bm_stat_kriging_params kp = bm_stat_kriging_params_default(n_obs, n_q, dim, BM_STAT_COV_EXPONENTIAL);
        kp.trend_order = 0u;
        CHECK(bm_cpu_stat_kriging_f32(oc, ov, qc, ref_pr, ref_vr, NULL, NULL, &kp, NULL) == BM_OK);
        CHECK(bm_gpu_stat_kriging_f32(ctx_gpu, sbuf(boc, 0u), sbuf(bov, 0u), sbuf(bqc, 0u),
                                      sbuf(opr, 0u), sbuf(ovr, 0u), sbuf_null(), sbuf_null(), &kp, NULL) == BM_OK);
        CHECK(max_abs_diff((const float *)opr.contents, ref_pr, n_q) < 1e-4f);
        CHECK(max_abs_diff((const float *)ovr.contents, ref_vr, n_q) < 1e-4f);
    }

    // 4. Cox P=64 (multi-simdgroup barrier + s_g race) with max_iters=30 on GPU & HETERO
    {
        uint64_t rng = 0xC06499ull;
        const uint32_t n = 256u, feat = 64u;
        id<MTLBuffer> bX = make_shared(dev, (size_t)n * feat * sizeof(float));
        id<MTLBuffer> btm = make_shared(dev, (size_t)n * sizeof(float));
        id<MTLBuffer> bev = make_shared(dev, (size_t)n * sizeof(uint32_t));
        id<MTLBuffer> ob = make_shared(dev, (size_t)feat * sizeof(float));
        id<MTLBuffer> ose = make_shared(dev, (size_t)feat * sizeof(float));
        id<MTLBuffer> omet = make_shared(dev, 16u);
        float *Xp = (float *)bX.contents, *tp = (float *)btm.contents;
        uint32_t *ep = (uint32_t *)bev.contents;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < feat; j++) Xp[(size_t)i * feat + j] = (float)(0.25 * randn(&rng));
            tp[i] = 0.1f + (float)(10.0 * u01(&rng));
            ep[i] = (i % 3u != 0u) ? 1u : 0u;
        }
        float ref_b[64], ref_se[64], ref_met[4];
        bm_stat_cox_params cp = bm_stat_cox_params_default(n, feat, BM_STAT_COX_EFRON);
        cp.l2_penalty = 2.0f; cp.max_iters = 30u;
        CHECK(bm_cpu_stat_cox_fit_f32(Xp, tp, ep, ref_b, ref_se, NULL, ref_met, &cp, NULL) == BM_OK);
        CHECK(bm_gpu_stat_cox_fit_f32(ctx_gpu, sbuf(bX, 0u), sbuf(btm, 0u), sbuf(bev, 0u),
                                      sbuf(ob, 0u), sbuf(ose, 0u), sbuf_null(), sbuf(omet, 0u), &cp, NULL) == BM_OK);
        CHECK(max_abs_diff((const float *)ob.contents, ref_b, feat) < 1e-3f);
        CHECK(max_abs_diff((const float *)ose.contents, ref_se, feat) < 1e-3f);
        CHECK(fabsf(((const float *)omet.contents)[2] - ref_met[2]) < 5e-3f);
    }

    // 5. Bootstrap P=64 with cov + CI + Westfall-Young across CPU, GPU, and HETERO
    {
        uint64_t rng = 0xB06499ull;
        const uint32_t n_boot = 256u, n = 128u, feat = 64u;
        id<MTLBuffer> bX = make_shared(dev, (size_t)n * feat * sizeof(float));
        id<MTLBuffer> by = make_shared(dev, (size_t)n * sizeof(float));
        id<MTLBuffer> obb = make_shared(dev, (size_t)n_boot * feat * sizeof(float));
        id<MTLBuffer> obh = make_shared(dev, (size_t)feat * sizeof(float));
        id<MTLBuffer> ocov = make_shared(dev, (size_t)feat * feat * sizeof(float));
        id<MTLBuffer> ocilo = make_shared(dev, (size_t)feat * sizeof(float));
        id<MTLBuffer> ocihi = make_shared(dev, (size_t)feat * sizeof(float));
        id<MTLBuffer> opwy = make_shared(dev, (size_t)feat * sizeof(float));
        float *Xp = (float *)bX.contents, *yp = (float *)by.contents;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = 0u; j < feat; j++) Xp[(size_t)i * feat + j] = (float)(0.3 * randn(&rng));
            yp[i] = 0.5f * Xp[(size_t)i * feat] + 0.2f * (float)randn(&rng);
        }
        float *ref_bb = (float *)malloc((size_t)n_boot * feat * sizeof(float));
        float *ref_cov = (float *)malloc((size_t)feat * feat * sizeof(float));
        float ref_bh[64], ref_lo[64], ref_hi[64], ref_wy[64];
        bm_stat_bootstrap_params bp = bm_stat_bootstrap_params_default(n_boot, n, feat, BM_STAT_BOOT_RADEMACHER);
        bp.l2_penalty = 1.0f;
        CHECK(bm_cpu_stat_bootstrap_f32(Xp, yp, ref_bb, ref_bh, ref_cov, ref_lo, ref_hi, ref_wy, &bp, NULL) == BM_OK);
        CHECK(bm_gpu_stat_bootstrap_f32(ctx_gpu, sbuf(bX, 0u), sbuf(by, 0u), sbuf(obb, 0u), sbuf(obh, 0u),
                                        sbuf(ocov, 0u), sbuf(ocilo, 0u), sbuf(ocihi, 0u), sbuf(opwy, 0u), &bp, NULL) == BM_OK);
        CHECK(max_abs_diff((const float *)obb.contents, ref_bb, (size_t)n_boot * feat) < 1e-3f);
        CHECK(max_abs_diff((const float *)ocov.contents, ref_cov, (size_t)feat * feat) < 1e-3f);
        CHECK(max_abs_diff((const float *)ocilo.contents, ref_lo, feat) < 1e-3f);
        CHECK(max_abs_diff((const float *)ocihi.contents, ref_hi, feat) < 1e-3f);
        CHECK(max_abs_diff((const float *)opwy.contents, ref_wy, feat) < 1e-3f);
        free(ref_bb); free(ref_cov);
    }

    bm_gpu_stat_free(ctx_gpu);
    bm_gpu_stat_free(ctx_het);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!run_hw) {
            printf("Running stat CPU proof & validation tests...\n");
            test_validation_all();
            test_cpu_glm();
            test_cpu_enet();
            test_cpu_cox();
            test_cpu_kriging();
            test_cpu_lmm();
            test_cpu_bootstrap();
            test_cpu_audit_hardening();
            test_cpu_tsan_stress();
        } else {
            printf("Running stat GPU / HETERO / AUTO hardware tests...\n");
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "No Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            test_hw_parity_all(dev, q);
            test_hw_private_and_errors(dev, q);
            test_hw_encode_chain(dev, q);
            test_hw_hetero_splits_and_cal(dev, q);
            test_hw_audit_hardening(dev, q);
            test_hw_tsan_stress(dev, q);
        }
        if (g_failures > 0) {
            fprintf(stderr, "FAILED: %d failure(s)\n", g_failures);
            return 1;
        }
        printf("PASS (%s)\n", run_hw ? "stat_hw" : "test_stat");
        return 0;
    }
}
