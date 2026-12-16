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

#include <baremetal/ot.h>

static int g_fails = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __FILE__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static inline uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline float rand_u01(uint64_t *s)
{
    return (float)((splitmix64(s) >> 40) * (1.0 / 16777216.0));
}

static inline float rand_sym(uint64_t *s)
{
    return rand_u01(s) * 2.0f - 1.0f;
}

static inline float rand_gauss(uint64_t *s)
{
    double u1 = ((double)(splitmix64(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    double u2 = ((double)(splitmix64(s) >> 11) + 0.5) * (1.0 / 9007199254740992.0);
    return (float)(sqrt(-2.0 * log(u1)) * cos(6.2831853071795864769 * u2));
}

static void fill_points(float *p, uint32_t n, uint32_t d, uint64_t *st,
                        float shift)
{
    for (uint32_t i = 0u; i < n * d; i++) {
        p[i] = rand_sym(st) + shift;
    }
}

static void fill_simplex(float *w, uint32_t n, uint64_t *st, double total_mass)
{
    double s = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double v = 0.2 + (double)rand_u01(st);
        w[i] = (float)v;
        s += v;
    }
    double scale = total_mass / s;
    for (uint32_t i = 0u; i < n; i++) {
        w[i] = (float)((double)w[i] * scale);
    }
}

static int compare_vec_strict(const float *got, const double *ref, uint32_t n,
                              double max_rel_l2, double max_abs_tol,
                              double *rel_out, double *abs_out)
{
    double err2 = 0.0, ref2 = 0.0, max_abs = 0.0, ref_max = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        if (!isfinite(got[i])) {
            if (rel_out) *rel_out = INFINITY;
            if (abs_out) *abs_out = INFINITY;
            return 0;
        }
        double e = fabs((double)got[i] - ref[i]);
        double r = fabs(ref[i]);
        err2 += e * e;
        ref2 += r * r;
        if (e > max_abs) max_abs = e;
        if (r > ref_max) ref_max = r;
    }
    double rel = sqrt(err2) / (sqrt(ref2) > 1e-12 ? sqrt(ref2) : 1.0);
    double scaled_abs = max_abs_tol * (1.0 + ref_max);
    if (rel_out) *rel_out = rel;
    if (abs_out) *abs_out = max_abs;
    return (rel <= max_rel_l2) && (max_abs <= scaled_abs);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Solvers (Zero Shared Code!)
// ---------------------------------------------------------------------------

static double *ref_build_cost_f64(uint32_t n, uint32_t m, uint32_t d,
                                  const float *x, const float *y,
                                  bm_ot_metric metric)
{
    double *c = (double *)malloc((size_t)n * (size_t)m * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        double xn = 0.0;
        for (uint32_t q = 0u; q < d; q++) {
            double v = (double)x[(size_t)i * d + q];
            xn += v * v;
        }
        for (uint32_t j = 0u; j < m; j++) {
            double yn = 0.0, dp = 0.0, diff2 = 0.0;
            for (uint32_t q = 0u; q < d; q++) {
                double xv = (double)x[(size_t)i * d + q];
                double yv = (double)y[(size_t)j * d + q];
                yn += yv * yv;
                dp += xv * yv;
                double df = xv - yv;
                diff2 += df * df;
            }
            double val = 0.0;
            if (metric == BM_OT_METRIC_L2_SQ) {
                val = diff2;
            } else if (metric == BM_OT_METRIC_L2) {
                val = sqrt(diff2);
            } else {
                double den = sqrt(xn) * sqrt(yn);
                double cs = (den > 0.0) ? (dp / den) : 0.0;
                if (cs > 1.0) cs = 1.0;
                if (cs < -1.0) cs = -1.0;
                val = 1.0 - cs;
            }
            c[(size_t)i * m + j] = val;
        }
    }
    return c;
}

typedef struct ref_sk_out {
    double transport_cost;
    double entropic_cost;
    double primal_entropic;
    double marginal_l1;
    double row_err;
    double col_err;
    uint32_t iters;
    int converged;
} ref_sk_out;

static ref_sk_out ref_sinkhorn_f64(uint32_t n, uint32_t m, const double *c,
                                   const float *a, const float *b,
                                   const bm_ot_sinkhorn_params *p,
                                   double *f_out, double *g_out, double *p_out)
{
    double eps = (p && p->eps > 0.0f) ? (double)p->eps : 0.1;
    double eps_init = (p && p->eps_init > (float)eps) ? (double)p->eps_init : eps;
    uint32_t max_iters = (p && p->max_iters > 0u) ? p->max_iters : 100u;
    uint32_t check_every = (p && p->check_every > 0u) ? p->check_every : 5u;
    double rho = p ? (double)p->rho : 0.0;
    double tol = (p && p->tol > 0.0) ? p->tol : 1e-4;
    uint32_t flags = p ? p->flags : 0u;
    double eps_decay = 1.0;
    if (eps_init > eps) {
        if (p && p->eps_decay > 0.0f) {
            eps_decay = (double)p->eps_decay;
        } else {
            double half = (double)(max_iters > 1u ? (max_iters / 2u) : 1u);
            eps_decay = pow(eps / eps_init, 1.0 / half);
        }
    }

    double *la = (double *)malloc((size_t)n * sizeof(double));
    double *lb = (double *)malloc((size_t)m * sizeof(double));
    double sum_a = 0.0, sum_b = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        la[i] = log((double)a[i]);
        f_out[i] = 0.0;
        sum_a += (double)a[i];
    }
    for (uint32_t j = 0u; j < m; j++) {
        lb[j] = log((double)b[j]);
        g_out[j] = 0.0;
        sum_b += (double)b[j];
    }

    int fixed = (flags & BM_OT_SINKHORN_FIXED_ITERS) != 0u;
    uint32_t iters_done = 0u;
    int converged = 0;

    for (uint32_t it = 0u; it < max_iters; it++) {
        double eps_t = eps;
        if (eps_init > eps) {
            eps_t = eps_init * pow(eps_decay, (double)it);
            if (eps_t < eps) eps_t = eps;
        }
        double tau_t = (rho > 0.0) ? (rho / (rho + eps_t)) : 1.0;
        int do_chk = (!fixed && eps_t <= eps * 1.0001 &&
                      (((it + 1u) % check_every) == 0u ||
                       (it + 1u) == max_iters));
        double err = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double mx = -INFINITY;
            for (uint32_t j = 0u; j < m; j++) {
                double z = (g_out[j] - c[(size_t)i * m + j]) / eps_t + lb[j];
                if (z > mx) mx = z;
            }
            double s = 0.0;
            for (uint32_t j = 0u; j < m; j++) {
                double z = (g_out[j] - c[(size_t)i * m + j]) / eps_t + lb[j];
                s += exp(z - mx);
            }
            double lse = mx + log(s);
            if (do_chk) {
                double rsum = (double)a[i] * exp(f_out[i] / eps_t + lse);
                double tgt = (rho > 0.0)
                                 ? ((double)a[i] * exp(-f_out[i] / rho))
                                 : (double)a[i];
                err += fabs(rsum - tgt);
            }
            f_out[i] = -tau_t * eps_t * lse;
        }
        for (uint32_t j = 0u; j < m; j++) {
            double mx = -INFINITY;
            for (uint32_t i = 0u; i < n; i++) {
                double z = (f_out[i] - c[(size_t)i * m + j]) / eps_t + la[i];
                if (z > mx) mx = z;
            }
            double s = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double z = (f_out[i] - c[(size_t)i * m + j]) / eps_t + la[i];
                s += exp(z - mx);
            }
            g_out[j] = -tau_t * eps_t * (mx + log(s));
        }
        iters_done = it + 1u;
        if (do_chk && err <= tol) {
            converged = 1;
            break;
        }
    }

    ref_sk_out out;
    memset(&out, 0, sizeof out);
    out.iters = iters_done;
    double *col_sum = (double *)calloc((size_t)m, sizeof(double));
    double tc = 0.0, kl = 0.0, row_err = 0.0, pmass = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double rs = 0.0;
        for (uint32_t j = 0u; j < m; j++) {
            double pij =
                exp((f_out[i] + g_out[j] - c[(size_t)i * m + j]) / eps + la[i] +
                    lb[j]);
            if (p_out) p_out[(size_t)i * m + j] = pij;
            rs += pij;
            col_sum[j] += pij;
            tc += pij * c[(size_t)i * m + j];
            if (pij > 0.0) {
                double ab = (double)a[i] * (double)b[j];
                kl += pij * log(pij / ab) - pij + ab;
            } else {
                kl += (double)a[i] * (double)b[j];
            }
        }
        double tgt = (rho > 0.0) ? ((double)a[i] * exp(-f_out[i] / rho))
                                 : (double)a[i];
        row_err += fabs(rs - tgt);
        pmass += rs;
    }
    double col_err = 0.0;
    for (uint32_t j = 0u; j < m; j++) {
        double tgt = (rho > 0.0) ? ((double)b[j] * exp(-g_out[j] / rho))
                                 : (double)b[j];
        col_err += fabs(col_sum[j] - tgt);
    }
    out.transport_cost = tc;
    out.primal_entropic = tc + eps * kl;
    out.marginal_l1 = row_err;
    out.row_err = row_err;
    out.col_err = col_err;
    if (rho <= 0.0) {
        double da = 0.0, db = 0.0;
        for (uint32_t i = 0u; i < n; i++) da += (double)a[i] * f_out[i];
        for (uint32_t j = 0u; j < m; j++) db += (double)b[j] * g_out[j];
        out.entropic_cost = da + db;
    } else {
        double ta = 0.0, tb = 0.0;
        for (uint32_t i = 0u; i < n; i++)
            ta += (double)a[i] * (exp(-f_out[i] / rho) - 1.0);
        for (uint32_t j = 0u; j < m; j++)
            tb += (double)b[j] * (exp(-g_out[j] / rho) - 1.0);
        out.entropic_cost =
            -rho * (ta + tb) - eps * (pmass - sum_a * sum_b);
    }
    out.converged = (!fixed && converged) ? 1 : (row_err <= tol ? 1 : 0);

    free(col_sum);
    free(la);
    free(lb);
    return out;
}

static void ref_barycentric_f64(uint32_t n, uint32_t m, uint32_t d, uint32_t k,
                                const float *x, const float *y, const float *b,
                                const float *g, const float *v,
                                bm_ot_metric metric, double eps, double *t_out)
{
    double *c = ref_build_cost_f64(n, m, d, x, y, metric);
    double *w = (double *)malloc((size_t)m * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        double mx = -INFINITY;
        for (uint32_t j = 0u; j < m; j++) {
            double z =
                ((double)g[j] - c[(size_t)i * m + j]) / eps + log((double)b[j]);
            w[j] = z;
            if (z > mx) mx = z;
        }
        double sw = 0.0;
        for (uint32_t j = 0u; j < m; j++) {
            w[j] = exp(w[j] - mx);
            sw += w[j];
        }
        for (uint32_t q = 0u; q < k; q++) {
            double acc = 0.0;
            for (uint32_t j = 0u; j < m; j++) {
                acc += w[j] * (double)v[(size_t)j * k + q];
            }
            t_out[(size_t)i * k + q] = acc / sw;
        }
    }
    free(w);
    free(c);
}

typedef struct ref_kv_f64 {
    double key;
    double w;
} ref_kv_f64;

static int cmp_ref_kv(const void *pa, const void *pb)
{
    double a = ((const ref_kv_f64 *)pa)->key;
    double b = ((const ref_kv_f64 *)pb)->key;
    return (a < b) ? -1 : ((a > b) ? 1 : 0);
}

static double ref_sw_with_theta_f64(uint32_t n, uint32_t m, uint32_t d,
                                    uint32_t n_proj, const float *x,
                                    const float *y, const float *a,
                                    const float *b, const float *theta,
                                    uint32_t p_exp, double *proj_out)
{
    ref_kv_f64 *ux = (ref_kv_f64 *)malloc((size_t)n * sizeof(ref_kv_f64));
    ref_kv_f64 *vy = (ref_kv_f64 *)malloc((size_t)m * sizeof(ref_kv_f64));
    double sum_a = 0.0, sum_b = 0.0;
    for (uint32_t i = 0u; i < n; i++) sum_a += a ? (double)a[i] : 1.0;
    for (uint32_t j = 0u; j < m; j++) sum_b += b ? (double)b[j] : 1.0;

    double wp_tot = 0.0;
    for (uint32_t l = 0u; l < n_proj; l++) {
        const float *th = theta + (size_t)l * d;
        for (uint32_t i = 0u; i < n; i++) {
            double dp = 0.0;
            for (uint32_t q = 0u; q < d; q++)
                dp += (double)x[(size_t)i * d + q] * (double)th[q];
            ux[i].key = dp;
            ux[i].w = (a ? (double)a[i] : 1.0) / sum_a;
        }
        for (uint32_t j = 0u; j < m; j++) {
            double dp = 0.0;
            for (uint32_t q = 0u; q < d; q++)
                dp += (double)y[(size_t)j * d + q] * (double)th[q];
            vy[j].key = dp;
            vy[j].w = (b ? (double)b[j] : 1.0) / sum_b;
        }
        qsort(ux, n, sizeof(ref_kv_f64), cmp_ref_kv);
        qsort(vy, m, sizeof(ref_kv_f64), cmp_ref_kv);
        uint32_t i = 0u, j = 0u;
        double ca = ux[0].w, cb = vy[0].w, t = 0.0, acc = 0.0;
        while (i < n && j < m) {
            double tn = ca < cb ? ca : cb;
            double dm = tn - t;
            if (dm > 0.0) {
                double df = fabs(ux[i].key - vy[j].key);
                acc += dm * (p_exp == 2u ? df * df : df);
                t = tn;
            }
            if (ca <= cb) {
                i++;
                if (i < n) ca = (i + 1u == n) ? 1.0 : (ca + ux[i].w);
            } else {
                j++;
                if (j < m) cb = (j + 1u == m) ? 1.0 : (cb + vy[j].w);
            }
        }
        if (proj_out) proj_out[l] = acc;
        wp_tot += acc;
    }
    free(ux);
    free(vy);
    double mean = wp_tot / (double)n_proj;
    return (p_exp == 2u) ? sqrt(mean > 0.0 ? mean : 0.0) : mean;
}

// Independent O(N^3) Exact Kuhn-Munkres / Jonker-Volgenant Hungarian solver.
static double ref_hungarian_f64(uint32_t n, const float *c, uint32_t *assign_out)
{
    const size_t n1 = (size_t)n + 1u;
    double *u = (double *)calloc(n1, sizeof(double));
    double *v = (double *)calloc(n1, sizeof(double));
    uint32_t *p = (uint32_t *)calloc(n1, sizeof(uint32_t));
    uint32_t *way = (uint32_t *)calloc(n1, sizeof(uint32_t));
    double *minv = (double *)malloc(n1 * sizeof(double));
    uint8_t *used = (uint8_t *)malloc(n1);

    for (uint32_t i = 1u; i <= n; i++) {
        p[0] = i;
        uint32_t j0 = 0u;
        for (uint32_t j = 0u; j <= n; j++) {
            minv[j] = DBL_MAX;
            used[j] = 0u;
        }
        do {
            used[j0] = 1u;
            uint32_t i0 = p[j0];
            double delta = DBL_MAX;
            uint32_t j1 = 0u;
            for (uint32_t j = 1u; j <= n; j++) {
                if (!used[j]) {
                    double cur = (double)c[(size_t)(i0 - 1u) * n + (j - 1u)] -
                                 u[i0] - v[j];
                    if (cur < minv[j]) {
                        minv[j] = cur;
                        way[j] = j0;
                    }
                    if (minv[j] < delta) {
                        delta = minv[j];
                        j1 = j;
                    }
                }
            }
            for (uint32_t j = 0u; j <= n; j++) {
                if (used[j]) {
                    u[p[j]] += delta;
                    v[j] -= delta;
                } else {
                    minv[j] -= delta;
                }
            }
            j0 = j1;
        } while (p[j0] != 0u);
        do {
            uint32_t j1 = way[j0];
            p[j0] = p[j1];
            j0 = j1;
        } while (j0 != 0u);
    }

    double cost = 0.0;
    for (uint32_t j = 1u; j <= n; j++) {
        if (p[j] > 0u) {
            uint32_t r = p[j] - 1u;
            uint32_t col = j - 1u;
            if (assign_out) assign_out[r] = col;
            cost += (double)c[(size_t)r * n + col];
        }
    }
    free(u);
    free(v);
    free(p);
    free(way);
    free(minv);
    free(used);
    return cost;
}

static int verify_bijection(const uint32_t *assign, uint32_t n)
{
    uint8_t *seen = (uint8_t *)calloc(n, 1u);
    int ok = 1;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t j = assign[i];
        if (j >= n || seen[j]) {
            ok = 0;
            break;
        }
        seen[j] = 1u;
    }
    free(seen);
    return ok;
}

static double eval_assign_cost(uint32_t n, const float *c,
                               const uint32_t *assign)
{
    double s = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        s += (double)c[(size_t)i * n + assign[i]];
    }
    return s;
}

// ---------------------------------------------------------------------------
// Non-HW Tests
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    CHECK(bm_ot_sinkhorn_params_check(NULL) == BM_OK, "NULL sinkhorn params");
    CHECK(bm_ot_bary_params_check(NULL) == BM_OK, "NULL bary params");
    CHECK(bm_ot_sw_params_check(NULL) == BM_OK, "NULL sw params");
    CHECK(bm_ot_auction_params_check(NULL) == BM_OK, "NULL auction params");

    bm_ot_sinkhorn_params sp = {0};
    sp.metric = (bm_ot_metric)99;
    CHECK(bm_ot_sinkhorn_params_check(&sp) == BM_ERR_ARG, "bad metric");
    sp.metric = BM_OT_METRIC_L2_SQ;
    sp.eps = -0.1f;
    CHECK(bm_ot_sinkhorn_params_check(&sp) == BM_ERR_ARG, "neg eps");
    sp.eps = NAN;
    CHECK(bm_ot_sinkhorn_params_check(&sp) == BM_ERR_ARG, "nan eps");
    sp.eps = 0.1f;
    sp.rho = -1.0f;
    CHECK(bm_ot_sinkhorn_params_check(&sp) == BM_ERR_ARG, "neg rho");
    sp.rho = 0.0f;
    sp.eps_decay = 1.0f;
    CHECK(bm_ot_sinkhorn_params_check(&sp) == BM_ERR_ARG, "decay==1");
    sp.eps_decay = 0.0f;
    sp.threads = BM_OT_MAX_THREADS + 1u;
    CHECK(bm_ot_sinkhorn_params_check(&sp) == BM_ERR_RANGE, "too many threads");
    sp.threads = 0u;
    sp.flags = 0x100u;
    CHECK(bm_ot_sinkhorn_params_check(&sp) == BM_ERR_ARG, "bad flags");

    bm_ot_sw_params swp = {0};
    swp.p = 3u;
    CHECK(bm_ot_sw_params_check(&swp) == BM_ERR_ARG, "bad sw p");
    swp.p = 2u;
    swp.flags = 0x80u;
    CHECK(bm_ot_sw_params_check(&swp) == BM_ERR_ARG, "bad sw flags");

    bm_ot_auction_params ap = {0};
    ap.eps_factor = 1.0f;
    CHECK(bm_ot_auction_params_check(&ap) == BM_ERR_ARG, "bad eps_factor");
    ap.eps_factor = 0.0f;
    ap.eps_init = INFINITY;
    CHECK(bm_ot_auction_params_check(&ap) == BM_ERR_ARG, "inf eps_init");

    // CPU API rejection checks
    float x[4] = {0.0f, 1.0f, 2.0f, 3.0f};
    float y[4] = {1.0f, 0.0f, 3.0f, 2.0f};
    float a[2] = {0.5f, 0.5f};
    float b[2] = {0.5f, 0.5f};
    float f[2] = {0.0f, 0.0f};
    float g[2] = {0.0f, 0.0f};
    float bad_w[2] = {-0.5f, 1.5f};
    float non_simplex[2] = {0.2f, 0.2f};
    float nan_c[4] = {1.0f, NAN, 2.0f, 3.0f};
    uint32_t assign[2] = {0u, 0u};

    CHECK(bm_cpu_ot_sinkhorn_f32(0, 2, 2, x, y, a, b, f, g, NULL, NULL) ==
              BM_ERR_ARG,
          "zero n");
    CHECK(bm_cpu_ot_sinkhorn_f32(2, 2, 2, x, y, a, b, f, f, NULL, NULL) ==
              BM_ERR_ARG,
          "f==g alias");
    CHECK(bm_cpu_ot_sinkhorn_f32(2, 2, 2, x, y, bad_w, b, f, g, NULL, NULL) ==
              BM_ERR_ARG,
          "negative weight");
    CHECK(bm_cpu_ot_sinkhorn_f32(2, 2, 2, x, y, non_simplex, b, f, g, NULL,
                                 NULL) == BM_ERR_ARG,
          "non-simplex balanced");
    bm_ot_sinkhorn_params div_p = {.flags = BM_OT_SINKHORN_COMPUTE_DIVERGENCE};
    CHECK(bm_cpu_ot_sinkhorn_dense_f32(2, 2, x, a, b, f, g, NULL, &div_p,
                                       NULL) == BM_ERR_UNSUPPORTED,
          "dense divergence unsupported");
    CHECK(bm_cpu_ot_sliced_wasserstein_f32(2, 2, 2, 4, x, y, a, NULL, NULL,
                                           NULL, NULL, NULL, NULL) ==
              BM_ERR_ARG,
          "a without b");
    CHECK(bm_cpu_ot_auction_f32(2, nan_c, assign, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "nan cost auction");
    CHECK(bm_cpu_ot_barycentric_map_f32(2, 2, 2, 2, x, y, a, b, f, g, y, y,
                                        NULL, NULL) == BM_ERR_ARG,
          "bary t==v alias");
}

static void test_cpu_sinkhorn(void)
{
    uint64_t st = 0x11600001ull;
    const uint32_t shapes[][3] = {
        {1, 1, 1},
        {13, 17, 7},
        {37, 29, 33},
        {73, 65, 64},
        {99, 103, 19},
    };
    const bm_ot_metric metrics[3] = {
        BM_OT_METRIC_L2_SQ,
        BM_OT_METRIC_L2,
        BM_OT_METRIC_COSINE,
    };

    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        const uint32_t n = shapes[si][0];
        const uint32_t m = shapes[si][1];
        const uint32_t d = shapes[si][2];
        const bm_ot_metric metric = metrics[si % 3];

        float *x = (float *)malloc((size_t)n * d * 4u);
        float *y = (float *)malloc((size_t)m * d * 4u);
        float *a = (float *)malloc((size_t)n * 4u);
        float *b = (float *)malloc((size_t)m * 4u);
        float *f = (float *)malloc((size_t)n * 4u);
        float *g = (float *)malloc((size_t)m * 4u);
        float *fd = (float *)malloc((size_t)n * 4u);
        float *gd = (float *)malloc((size_t)m * 4u);
        float *p_mat = (float *)malloc((size_t)n * m * 4u);
        float *c_f32 = (float *)malloc((size_t)n * m * 4u);
        double *f_ref = (double *)malloc((size_t)n * sizeof(double));
        double *g_ref = (double *)malloc((size_t)m * sizeof(double));
        double *p_ref = (double *)malloc((size_t)n * m * sizeof(double));

        fill_points(x, n, d, &st, 0.0f);
        fill_points(y, m, d, &st, 0.35f);
        fill_simplex(a, n, &st, 1.0);
        fill_simplex(b, m, &st, 1.0);

        double *c_ref = ref_build_cost_f64(n, m, d, x, y, metric);
        for (size_t i = 0; i < (size_t)n * m; i++) c_f32[i] = (float)c_ref[i];

        bm_ot_sinkhorn_params params = {
            .metric = metric,
            .eps = (metric == BM_OT_METRIC_COSINE) ? 0.15f : 0.5f,
            .max_iters = 80u,
            .check_every = 5u,
            .tol = 1e-6,
            .flags = BM_OT_SINKHORN_COMPUTE_COST,
        };
        bm_ot_sinkhorn_info info_fl = {0}, info_dn = {0};
        bm_status rc = bm_cpu_ot_sinkhorn_f32(n, m, d, x, y, a, b, f, g,
                                              &params, &info_fl);
        CHECK(rc == BM_OK, "flash sinkhorn shape %ux%ux%u rc=%d", n, m, d, rc);

        ref_sk_out r =
            ref_sinkhorn_f64(n, m, c_ref, a, b, &params, f_ref, g_ref, p_ref);

        double rf = 0, af = 0, rg = 0, ag = 0;
        CHECK(compare_vec_strict(f, f_ref, n, 2e-4, 2e-4, &rf, &af),
              "flash f mismatch %ux%ux%u rel=%.3e abs=%.3e", n, m, d, rf, af);
        CHECK(compare_vec_strict(g, g_ref, m, 2e-4, 2e-4, &rg, &ag),
              "flash g mismatch %ux%ux%u rel=%.3e abs=%.3e", n, m, d, rg, ag);
        CHECK(fabs(info_fl.transport_cost - r.transport_cost) <=
                  2e-4 * (1.0 + fabs(r.transport_cost)),
              "flash tc %.6f vs %.6f", info_fl.transport_cost,
              r.transport_cost);
        CHECK(fabs(info_fl.entropic_cost - r.entropic_cost) <=
                  2e-4 * (1.0 + fabs(r.entropic_cost)),
              "flash ent %.6f vs %.6f", info_fl.entropic_cost, r.entropic_cost);
        // Exact primal-dual optimality gap check when converged!
        if (r.converged && n > 1u) {
            CHECK(fabs(r.primal_entropic - info_fl.entropic_cost) <=
                      5e-4 * (1.0 + fabs(r.primal_entropic)),
                  "primal-dual gap %.6f vs %.6f", r.primal_entropic,
                  info_fl.entropic_cost);
            CHECK(info_fl.marginal_l1 <= 5e-5, "marginal_l1=%.3e",
                  info_fl.marginal_l1);
        }

        // Dense Sinkhorn parity + materialized P_out row/col conservation
        rc = bm_cpu_ot_sinkhorn_dense_f32(n, m, c_f32, a, b, fd, gd, p_mat,
                                          &params, &info_dn);
        CHECK(rc == BM_OK, "dense sinkhorn rc=%d", rc);
        CHECK(compare_vec_strict(fd, f_ref, n, 2e-4, 2e-4, &rf, &af),
              "dense f mismatch rel=%.3e abs=%.3e", rf, af);
        CHECK(compare_vec_strict(gd, g_ref, m, 2e-4, 2e-4, &rg, &ag),
              "dense g mismatch rel=%.3e abs=%.3e", rg, ag);
        CHECK(compare_vec_strict(p_mat, p_ref, n * m, 5e-4, 5e-4, &rf, &af),
              "dense P mismatch rel=%.3e abs=%.3e", rf, af);
        CHECK(fabs(info_dn.transport_cost - info_fl.transport_cost) <=
                  2e-4 * (1.0 + fabs(info_fl.transport_cost)),
              "dense vs flash tc %.6f vs %.6f", info_dn.transport_cost,
              info_fl.transport_cost);

        free(x);
        free(y);
        free(a);
        free(b);
        free(f);
        free(g);
        free(fd);
        free(gd);
        free(p_mat);
        free(c_f32);
        free(c_ref);
        free(f_ref);
        free(g_ref);
        free(p_ref);
    }

    // Unbalanced KL (rho > 0, unequal total masses) + epsilon-scaling annealing
    {
        const uint32_t n = 45u, m = 53u, d = 17u;
        float *x = (float *)malloc((size_t)n * d * 4u);
        float *y = (float *)malloc((size_t)m * d * 4u);
        float *a = (float *)malloc((size_t)n * 4u);
        float *b = (float *)malloc((size_t)m * 4u);
        float *f = (float *)malloc((size_t)n * 4u);
        float *g = (float *)malloc((size_t)m * 4u);
        double *f_ref = (double *)malloc((size_t)n * sizeof(double));
        double *g_ref = (double *)malloc((size_t)m * sizeof(double));
        fill_points(x, n, d, &st, 0.0f);
        fill_points(y, m, d, &st, 0.4f);
        fill_simplex(a, n, &st, 1.75);
        fill_simplex(b, m, &st, 0.85);
        double *c_ref = ref_build_cost_f64(n, m, d, x, y, BM_OT_METRIC_L2_SQ);

        bm_ot_sinkhorn_params up = {
            .metric = BM_OT_METRIC_L2_SQ,
            .eps = 0.25f,
            .eps_init = 2.0f,
            .eps_decay = 0.85f,
            .rho = 0.6f,
            .max_iters = 60u,
            .check_every = 5u,
            .tol = 1e-5,
            .flags = BM_OT_SINKHORN_COMPUTE_COST,
        };
        bm_ot_sinkhorn_info ui = {0};
        CHECK(bm_cpu_ot_sinkhorn_f32(n, m, d, x, y, a, b, f, g, &up, &ui) ==
                  BM_OK,
              "unbalanced annealed sinkhorn");
        ref_sk_out ur =
            ref_sinkhorn_f64(n, m, c_ref, a, b, &up, f_ref, g_ref, NULL);
        double rf = 0, af = 0, rg = 0, ag = 0;
        CHECK(compare_vec_strict(f, f_ref, n, 3e-4, 3e-4, &rf, &af),
              "unbal f rel=%.3e abs=%.3e", rf, af);
        CHECK(compare_vec_strict(g, g_ref, m, 3e-4, 3e-4, &rg, &ag),
              "unbal g rel=%.3e abs=%.3e", rg, ag);
        CHECK(fabs(ui.entropic_cost - ur.entropic_cost) <=
                  5e-4 * (1.0 + fabs(ur.entropic_cost)),
              "unbal ent %.6f vs %.6f", ui.entropic_cost, ur.entropic_cost);

        // Feydy Sinkhorn divergence: zero self-distance & symmetry!
        fill_simplex(a, n, &st, 1.0);
        fill_simplex(b, m, &st, 1.0);
        bm_ot_sinkhorn_params dp = {
            .metric = BM_OT_METRIC_L2_SQ,
            .eps = 0.4f,
            .max_iters = 80u,
            .check_every = 5u,
            .tol = 1e-6,
            .flags = BM_OT_SINKHORN_COMPUTE_DIVERGENCE,
        };
        bm_ot_sinkhorn_info daa = {0}, dab = {0}, dba = {0};
        float *f2 = (float *)malloc((size_t)n * 4u);
        float *g2 = (float *)malloc((size_t)n * 4u);
        CHECK(bm_cpu_ot_sinkhorn_f32(n, n, d, x, x, a, a, f2, g2, &dp, &daa) ==
                  BM_OK,
              "div(a,a)");
        CHECK(fabs(daa.sinkhorn_div) < 1e-4, "div(a,a)=%.6e not ~0",
              daa.sinkhorn_div);
        CHECK(bm_cpu_ot_sinkhorn_f32(n, m, d, x, y, a, b, f, g, &dp, &dab) ==
                  BM_OK,
              "div(a,b)");
        CHECK(bm_cpu_ot_sinkhorn_f32(m, n, d, y, x, b, a, g, f, &dp, &dba) ==
                  BM_OK,
              "div(b,a)");
        CHECK(dab.sinkhorn_div > 0.0, "div(a,b)=%.6f not > 0",
              dab.sinkhorn_div);
        CHECK(fabs(dab.sinkhorn_div - dba.sinkhorn_div) <=
                  5e-4 * (1.0 + fabs(dab.sinkhorn_div)),
              "div symmetry %.6f vs %.6f", dab.sinkhorn_div, dba.sinkhorn_div);

        free(f2);
        free(g2);
        free(x);
        free(y);
        free(a);
        free(b);
        free(f);
        free(g);
        free(c_ref);
        free(f_ref);
        free(g_ref);
    }
}

static void test_cpu_barycentric(void)
{
    uint64_t st = 0x11600002ull;
    // 1. Exact Dirac permutation identity: X_i = Y_{pi(i)} -> T_i == V_{pi(i)}
    {
        const uint32_t n = 37u, d = 13u, k = 11u;
        float *x = (float *)malloc((size_t)n * d * 4u);
        float *y = (float *)malloc((size_t)n * d * 4u);
        float *a = (float *)malloc((size_t)n * 4u);
        float *b = (float *)malloc((size_t)n * 4u);
        float *f = (float *)calloc(n, 4u);
        float *g = (float *)calloc(n, 4u);
        float *v = (float *)malloc((size_t)n * k * 4u);
        float *t = (float *)malloc((size_t)n * k * 4u);
        uint32_t *perm = (uint32_t *)malloc((size_t)n * 4u);
        for (uint32_t i = 0u; i < n; i++) perm[i] = i;
        for (uint32_t i = n - 1u; i > 0u; i--) {
            uint32_t j = (uint32_t)(splitmix64(&st) % (i + 1u));
            uint32_t tmp = perm[i];
            perm[i] = perm[j];
            perm[j] = tmp;
        }
        // Well-separated points on a grid-like spread so min distance >> eps
        for (uint32_t j = 0u; j < n; j++) {
            for (uint32_t q = 0u; q < d; q++) {
                y[(size_t)j * d + q] = (float)j * 2.0f + rand_sym(&st) * 0.1f;
            }
            a[j] = 1.0f / (float)n;
            b[j] = 1.0f / (float)n;
            for (uint32_t q = 0u; q < k; q++) v[(size_t)j * k + q] = rand_sym(&st);
        }
        for (uint32_t i = 0u; i < n; i++) {
            memcpy(x + (size_t)i * d, y + (size_t)perm[i] * d, (size_t)d * 4u);
        }
        bm_ot_bary_params bp = {.metric = BM_OT_METRIC_L2_SQ, .eps = 1e-2f};
        CHECK(bm_cpu_ot_barycentric_map_f32(n, n, d, k, x, y, a, b, f, g, v, t,
                                            &bp, NULL) == BM_OK,
              "dirac barycentric");
        double max_err = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t q = 0u; q < k; q++) {
                double e = fabs((double)t[(size_t)i * k + q] -
                                (double)v[(size_t)perm[i] * k + q]);
                if (e > max_err) max_err = e;
            }
        }
        CHECK(max_err < 1e-5, "dirac barycentric identity err=%.3e", max_err);
        free(x);
        free(y);
        free(a);
        free(b);
        free(f);
        free(g);
        free(v);
        free(t);
        free(perm);
    }

    // 2. General pure-double parity across all 3 metrics and SME2 + tail shapes
    const uint32_t shapes[][4] = {
        {1, 1, 1, 1},
        {19, 23, 11, 7},
        {67, 71, 64, 37},
        {97, 65, 33, 65},
    };
    const bm_ot_metric metrics[3] = {
        BM_OT_METRIC_L2_SQ,
        BM_OT_METRIC_L2,
        BM_OT_METRIC_COSINE,
    };
    for (size_t si = 0; si < sizeof(shapes) / sizeof(shapes[0]); si++) {
        uint32_t n = shapes[si][0], m = shapes[si][1], d = shapes[si][2],
                 k = shapes[si][3];
        bm_ot_metric metric = metrics[si % 3];
        float *x = (float *)malloc((size_t)n * d * 4u);
        float *y = (float *)malloc((size_t)m * d * 4u);
        float *a = (float *)malloc((size_t)n * 4u);
        float *b = (float *)malloc((size_t)m * 4u);
        float *f = (float *)malloc((size_t)n * 4u);
        float *g = (float *)malloc((size_t)m * 4u);
        float *v = (float *)malloc((size_t)m * k * 4u);
        float *t = (float *)malloc((size_t)n * k * 4u);
        double *t_ref = (double *)malloc((size_t)n * k * sizeof(double));
        fill_points(x, n, d, &st, 0.0f);
        fill_points(y, m, d, &st, 0.25f);
        fill_simplex(a, n, &st, 1.0);
        fill_simplex(b, m, &st, 1.0);
        for (uint32_t i = 0u; i < n; i++) f[i] = rand_sym(&st) * 0.2f;
        for (uint32_t j = 0u; j < m; j++) g[j] = rand_sym(&st) * 0.2f;
        fill_points(v, m, k, &st, 0.0f);
        float eps = (metric == BM_OT_METRIC_COSINE) ? 0.2f : 0.6f;
        bm_ot_bary_params bp = {.metric = metric, .eps = eps};
        CHECK(bm_cpu_ot_barycentric_map_f32(n, m, d, k, x, y, a, b, f, g, v, t,
                                            &bp, NULL) == BM_OK,
              "bary %ux%ux%ux%u", n, m, d, k);
        ref_barycentric_f64(n, m, d, k, x, y, b, g, v, metric, (double)eps,
                            t_ref);
        double rl = 0, ma = 0;
        CHECK(compare_vec_strict(t, t_ref, n * k, 2e-4, 2e-4, &rl, &ma),
              "bary %ux%ux%ux%u rel=%.3e abs=%.3e", n, m, d, k, rl, ma);
        free(x);
        free(y);
        free(a);
        free(b);
        free(f);
        free(g);
        free(v);
        free(t);
        free(t_ref);
    }
}

static void test_cpu_sliced_w(void)
{
    uint64_t st = 0x11600003ull;
    // Exact 1D and multi-D explicit-theta checks (uniform eq, uniform neq, weighted)
    const uint32_t cases[][5] = {
        {1, 1, 1, 1, 2},
        {64, 64, 1, 1, 1},
        {64, 64, 1, 1, 2},
        {73, 51, 1, 1, 2},
        {97, 97, 17, 37, 2},
        {113, 89, 64, 41, 1},
        {131, 131, 33, 65, 2},
    };
    for (size_t ci = 0; ci < sizeof(cases) / sizeof(cases[0]); ci++) {
        uint32_t n = cases[ci][0], m = cases[ci][1], d = cases[ci][2],
                 L = cases[ci][3], p = cases[ci][4];
        int weighted = (ci % 2 == 1);
        float *x = (float *)malloc((size_t)n * d * 4u);
        float *y = (float *)malloc((size_t)m * d * 4u);
        float *a = weighted ? (float *)malloc((size_t)n * 4u) : NULL;
        float *b = weighted ? (float *)malloc((size_t)m * 4u) : NULL;
        float *theta = (float *)malloc((size_t)L * d * 4u);
        float *proj = (float *)malloc((size_t)L * 4u);
        double *proj_ref = (double *)malloc((size_t)L * sizeof(double));
        fill_points(x, n, d, &st, 0.0f);
        fill_points(y, m, d, &st, 0.5f);
        if (weighted) {
            fill_simplex(a, n, &st, 1.3);
            fill_simplex(b, m, &st, 0.7);
        }
        for (uint32_t l = 0u; l < L; l++) {
            double n2 = 0.0;
            for (uint32_t q = 0u; q < d; q++) {
                float gv = (d == 1u) ? 1.0f : rand_gauss(&st);
                theta[(size_t)l * d + q] = gv;
                n2 += (double)gv * (double)gv;
            }
            double inv = 1.0 / sqrt(n2);
            for (uint32_t q = 0u; q < d; q++)
                theta[(size_t)l * d + q] = (float)(theta[(size_t)l * d + q] * inv);
        }
        bm_ot_sw_params swp = {.p = p};
        double dist = -1.0;
        bm_ot_sw_info info = {0};
        CHECK(bm_cpu_ot_sliced_wasserstein_f32(n, m, d, L, x, y, a, b, theta,
                                               proj, &dist, &swp, &info) ==
                  BM_OK,
              "sw case %zu", ci);
        double ref_d =
            ref_sw_with_theta_f64(n, m, d, L, x, y, a, b, theta, p, proj_ref);
        double rl = 0, ma = 0;
        CHECK(compare_vec_strict(proj, proj_ref, L, 3e-4, 3e-4, &rl, &ma),
              "sw proj case %zu rel=%.3e abs=%.3e", ci, rl, ma);
        CHECK(fabs(dist - ref_d) <= 3e-4 * (1.0 + fabs(ref_d)),
              "sw dist case %zu %.6f vs %.6f", ci, dist, ref_d);
        CHECK(fabs(info.distance - dist) < 1e-12, "sw info.distance");

        // Zero self-distance check
        double d_self = -1.0;
        CHECK(bm_cpu_ot_sliced_wasserstein_f32(n, n, d, L, x, x, a, a, theta,
                                               NULL, &d_self, &swp, NULL) ==
                  BM_OK,
              "sw self");
        CHECK(d_self < 1e-6, "sw self dist=%.3e", d_self);

        free(x);
        free(y);
        free(a);
        free(b);
        free(theta);
        free(proj);
        free(proj_ref);
    }

    // Analytical isotropic Gaussian SW_2 check with orthogonal Philox directions
    {
        const uint32_t n = 2048u, d = 8u, L = 128u;
        float *x = (float *)malloc((size_t)n * d * 4u);
        float *y = (float *)malloc((size_t)n * d * 4u);
        const float mu_shift = 1.5f; // ||mu1 - mu2||^2 / d = 1.5^2 = 2.25
        const float s1 = 1.0f, s2 = 2.0f; // (s1 - s2)^2 = 1.0 -> exact sqrt(3.25)
        for (uint32_t i = 0u; i < n * d; i++) {
            x[i] = rand_gauss(&st) * s1;
            y[i] = rand_gauss(&st) * s2 + mu_shift;
        }
        bm_ot_sw_params swp = {
            .p = 2u, .seed = 116ull, .flags = BM_OT_SW_ORTHOGONAL};
        double dist = 0.0;
        CHECK(bm_cpu_ot_sliced_wasserstein_f32(n, n, d, L, x, y, NULL, NULL,
                                               NULL, NULL, &dist, &swp, NULL) ==
                  BM_OK,
              "gaussian sw2");
        double exact = sqrt(mu_shift * mu_shift + (s1 - s2) * (s1 - s2));
        CHECK(fabs(dist - exact) / exact < 0.08,
              "gaussian SW2=%.5f expected=%.5f", dist, exact);
        free(x);
        free(y);
    }
}

static void test_cpu_auction(void)
{
    uint64_t st = 0x11600004ull;
    const uint32_t sizes[] = {1, 2, 7, 33, 64, 128};
    for (size_t si = 0; si < sizeof(sizes) / sizeof(sizes[0]); si++) {
        uint32_t n = sizes[si];
        float *c = (float *)malloc((size_t)n * n * 4u);
        uint32_t *assign = (uint32_t *)malloc((size_t)n * 4u);
        uint32_t *ref_a = (uint32_t *)malloc((size_t)n * 4u);

        // 1. Random U(0, 1)
        for (uint32_t i = 0u; i < n * n; i++) c[i] = rand_u01(&st);
        double opt = ref_hungarian_f64(n, c, ref_a);
        bm_ot_auction_info info = {0};
        CHECK(bm_cpu_ot_auction_f32(n, c, assign, NULL, &info) == BM_OK,
              "cpu auction U(0,1) n=%u", n);
        CHECK(verify_bijection(assign, n), "bijection n=%u", n);
        double got = eval_assign_cost(n, c, assign);
        CHECK(fabs(got - info.total_cost) <= 1e-4 * (1.0 + fabs(got)),
              "auction info.total_cost");
        CHECK(got >= opt - 1e-4 && got <= opt + 1e-3 * (1.0 + opt),
              "cpu auction U(0,1) n=%u got=%.6f opt=%.6f", n, got, opt);

        // 2. Integer cost matrix -> EXACT zero-gap optimality!
        for (uint32_t i = 0u; i < n * n; i++) {
            c[i] = (float)(splitmix64(&st) % 101ull);
        }
        double opt_i = ref_hungarian_f64(n, c, ref_a);
        bm_ot_auction_params ip = {.eps_final = 0.5f / (float)(n + 1u)};
        CHECK(bm_cpu_ot_auction_f32(n, c, assign, &ip, &info) == BM_OK,
              "cpu auction int n=%u", n);
        CHECK(verify_bijection(assign, n), "int bijection n=%u", n);
        double got_i = eval_assign_cost(n, c, assign);
        CHECK(fabs(got_i - opt_i) < 1e-3,
              "cpu auction integer exactness n=%u got=%.3f opt=%.3f", n, got_i,
              opt_i);

        // 3. Large negative shift invariance
        for (uint32_t i = 0u; i < n * n; i++) c[i] -= 1000.0f;
        CHECK(bm_cpu_ot_auction_f32(n, c, assign, &ip, &info) == BM_OK,
              "cpu auction shifted n=%u", n);
        CHECK(verify_bijection(assign, n), "shifted bijection n=%u", n);
        double got_s = eval_assign_cost(n, c, assign);
        double opt_s = opt_i - 1000.0 * (double)n;
        CHECK(fabs(got_s - opt_s) <= 5e-2,
              "cpu auction shift n=%u got=%.3f opt=%.3f", n, got_s, opt_s);

        // 4. Constant cost matrix
        for (uint32_t i = 0u; i < n * n; i++) c[i] = 7.5f;
        CHECK(bm_cpu_ot_auction_f32(n, c, assign, NULL, &info) == BM_OK,
              "cpu auction const n=%u", n);
        CHECK(verify_bijection(assign, n), "const bijection n=%u", n);
        CHECK(fabs(info.total_cost - 7.5 * (double)n) < 1e-4,
              "const cost %.6f", info.total_cost);

        free(c);
        free(assign);
        free(ref_a);
    }
}

typedef struct cpu_stress_arg {
    uint32_t tid;
    int fails;
} cpu_stress_arg;

static void *cpu_stress_worker(void *arg)
{
    cpu_stress_arg *a = (cpu_stress_arg *)arg;
    uint64_t st = 0x55550000ull + a->tid * 997ull;
    const uint32_t n = 48u, m = 48u, d = 16u, k = 8u, L = 16u;
    float *x = (float *)malloc((size_t)n * d * 4u);
    float *y = (float *)malloc((size_t)m * d * 4u);
    float *wa = (float *)malloc((size_t)n * 4u);
    float *wb = (float *)malloc((size_t)m * 4u);
    float *f = (float *)malloc((size_t)n * 4u);
    float *g = (float *)malloc((size_t)m * 4u);
    float *v = (float *)malloc((size_t)m * k * 4u);
    float *t = (float *)malloc((size_t)n * k * 4u);
    float *c = (float *)malloc((size_t)n * n * 4u);
    uint32_t *asg = (uint32_t *)malloc((size_t)n * 4u);
    fill_points(x, n, d, &st, 0.0f);
    fill_points(y, m, d, &st, 0.2f);
    fill_simplex(wa, n, &st, 1.0);
    fill_simplex(wb, m, &st, 1.0);
    fill_points(v, m, k, &st, 0.0f);
    for (uint32_t i = 0u; i < n * n; i++) c[i] = rand_u01(&st);

    bm_ot_sinkhorn_params sp = {
        .metric = BM_OT_METRIC_L2_SQ, .eps = 0.5f, .max_iters = 20u, .threads = 2u};
    bm_ot_bary_params bp = {.metric = BM_OT_METRIC_L2_SQ, .eps = 0.5f, .threads = 2u};
    bm_ot_sw_params swp = {.p = 2u, .seed = 100ull + a->tid, .threads = 2u};
    bm_ot_auction_params ap = {.threads = 2u};

    for (int rep = 0; rep < 3; rep++) {
        if (bm_cpu_ot_sinkhorn_f32(n, m, d, x, y, wa, wb, f, g, &sp, NULL) !=
            BM_OK)
            a->fails++;
        if (bm_cpu_ot_sinkhorn_dense_f32(n, m, c, wa, wb, f, g, NULL, &sp,
                                         NULL) != BM_OK)
            a->fails++;
        if (bm_cpu_ot_barycentric_map_f32(n, m, d, k, x, y, wa, wb, f, g, v, t,
                                          &bp, NULL) != BM_OK)
            a->fails++;
        double dist = 0.0;
        if (bm_cpu_ot_sliced_wasserstein_f32(n, m, d, L, x, y, NULL, NULL, NULL,
                                             NULL, &dist, &swp, NULL) != BM_OK)
            a->fails++;
        if (bm_cpu_ot_auction_f32(n, c, asg, &ap, NULL) != BM_OK ||
            !verify_bijection(asg, n))
            a->fails++;
    }
    free(x);
    free(y);
    free(wa);
    free(wb);
    free(f);
    free(g);
    free(v);
    free(t);
    free(c);
    free(asg);
    return NULL;
}

static void test_cpu_concurrency(void)
{
    pthread_t th[4];
    cpu_stress_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_stress_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu stress thread %u fails=%d", i,
              args[i].fails);
    }
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU / HETERO / AUTO / _encode / Private-Buffer Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev,
                                       id<MTLCommandQueue> q, const void *src,
                                       size_t bytes)
{
    size_t alloc = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> priv =
        [dev newBufferWithLength:alloc options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> stg =
            [dev newBufferWithBytes:src
                             length:bytes
                            options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:stg
                 sourceOffset:0
                     toBuffer:priv
            destinationOffset:0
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
    id<MTLBuffer> stg =
        [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                         options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv
             sourceOffset:off
                 toBuffer:stg
        destinationOffset:0
                     size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static int check_guard_canaries(const uint8_t *buf, size_t total_len,
                                size_t off, size_t doc_bytes)
{
    for (size_t i = 0u; i < off; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    for (size_t i = off + doc_bytes; i < total_len; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    uint64_t st = 0x11600010ull;
    bm_gpu_ot *eng_gpu = NULL, *eng_cpu = NULL, *eng_het = NULL,
              *eng_auto = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_ot_create((__bridge void *)dev, (__bridge void *)q, BM_OT_GPU,
                           &eng_gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);
    CHECK(bm_gpu_ot_create((__bridge void *)dev, (__bridge void *)q, BM_OT_CPU,
                           &eng_cpu, msg, sizeof msg) == BM_OK,
          "create cpu: %s", msg);
    CHECK(bm_gpu_ot_create((__bridge void *)dev, (__bridge void *)q,
                           BM_OT_HETERO, &eng_het, msg, sizeof msg) == BM_OK,
          "create het: %s", msg);
    CHECK(bm_gpu_ot_create((__bridge void *)dev, (__bridge void *)q, BM_OT_AUTO,
                           &eng_auto, msg, sizeof msg) == BM_OK,
          "create auto: %s", msg);
    if (!eng_gpu || !eng_cpu || !eng_het || !eng_auto) return;

    bm_gpu_ot *engines[4] = {eng_gpu, eng_cpu, eng_het, eng_auto};
    const char *enames[4] = {"GPU", "CPU", "HETERO", "AUTO"};

    // 1. Flash-Sinkhorn across all 4 modes, all 3 metrics, balanced + unbalanced + divergence
    const bm_ot_metric metrics[3] = {
        BM_OT_METRIC_L2_SQ, BM_OT_METRIC_L2, BM_OT_METRIC_COSINE};
    for (int mi = 0; mi < 3; mi++) {
        const uint32_t n = 99u, m = 107u, d = 37u;
        id<MTLBuffer> xb = make_shared(dev, (size_t)n * d * 4u);
        id<MTLBuffer> yb = make_shared(dev, (size_t)m * d * 4u);
        id<MTLBuffer> ab = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bb = make_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> fb = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> gb = make_shared(dev, (size_t)m * 4u);
        fill_points((float *)xb.contents, n, d, &st, 0.0f);
        fill_points((float *)yb.contents, m, d, &st, 0.3f);
        int unbal = (mi == 1);
        fill_simplex((float *)ab.contents, n, &st, unbal ? 1.4 : 1.0);
        fill_simplex((float *)bb.contents, m, &st, unbal ? 0.9 : 1.0);

        double *c_ref = ref_build_cost_f64(n, m, d, (float *)xb.contents,
                                           (float *)yb.contents, metrics[mi]);
        double *f_ref = (double *)malloc((size_t)n * sizeof(double));
        double *g_ref = (double *)malloc((size_t)m * sizeof(double));
        bm_ot_sinkhorn_params sp = {
            .metric = metrics[mi],
            .eps = (metrics[mi] == BM_OT_METRIC_COSINE) ? 0.15f : 0.5f,
            .eps_init = unbal ? 1.5f : 0.0f,
            .rho = unbal ? 0.5f : 0.0f,
            .max_iters = 50u,
            .check_every = 5u,
            .tol = 1e-5,
            .flags = (mi == 0) ? BM_OT_SINKHORN_COMPUTE_DIVERGENCE
                               : BM_OT_SINKHORN_COMPUTE_COST,
        };
        ref_sk_out r = ref_sinkhorn_f64(n, m, c_ref, (float *)ab.contents,
                                        (float *)bb.contents, &sp, f_ref, g_ref,
                                        NULL);
        double div_cpu = 0.0;
        for (int ei = 0; ei < 4; ei++) {
            bm_ot_sinkhorn_info info = {0};
            bm_status rc = bm_gpu_ot_sinkhorn_f32(
                engines[ei], n, m, d, (__bridge void *)xb, (__bridge void *)yb,
                (__bridge void *)ab, (__bridge void *)bb, (__bridge void *)fb,
                (__bridge void *)gb, &sp, &info);
            CHECK(rc == BM_OK, "hw flash %s metric=%d rc=%d", enames[ei], mi,
                  rc);
            double rf = 0, af = 0, rg = 0, ag = 0;
            CHECK(compare_vec_strict((float *)fb.contents, f_ref, n, 3e-4, 3e-4,
                                     &rf, &af),
                  "hw flash %s f m=%d rel=%.3e abs=%.3e", enames[ei], mi, rf,
                  af);
            CHECK(compare_vec_strict((float *)gb.contents, g_ref, m, 3e-4, 3e-4,
                                     &rg, &ag),
                  "hw flash %s g m=%d rel=%.3e abs=%.3e", enames[ei], mi, rg,
                  ag);
            CHECK(fabs(info.transport_cost - r.transport_cost) <=
                      5e-4 * (1.0 + fabs(r.transport_cost)),
                  "hw flash %s tc %.6f vs %.6f", enames[ei],
                  info.transport_cost, r.transport_cost);
            CHECK(fabs(info.entropic_cost - r.entropic_cost) <=
                      5e-4 * (1.0 + fabs(r.entropic_cost)),
                  "hw flash %s ent %.6f vs %.6f", enames[ei],
                  info.entropic_cost, r.entropic_cost);
            if (mi == 0) {
                if (ei == 1) div_cpu = info.sinkhorn_div;
                CHECK(info.sinkhorn_div > 0.0, "hw div %s <= 0", enames[ei]);
            }
        }
        if (mi == 0) {
            bm_ot_sinkhorn_info ginfo = {0};
            CHECK(bm_gpu_ot_sinkhorn_f32(
                      eng_gpu, n, m, d, (__bridge void *)xb, (__bridge void *)yb,
                      (__bridge void *)ab, (__bridge void *)bb,
                      (__bridge void *)fb, (__bridge void *)gb, &sp, &ginfo) ==
                      BM_OK,
                  "hw div recheck");
            CHECK(fabs(ginfo.sinkhorn_div - div_cpu) <=
                      5e-4 * (1.0 + fabs(div_cpu)),
                  "hw div GPU %.6f vs CPU %.6f", ginfo.sinkhorn_div, div_cpu);
        }
        free(c_ref);
        free(f_ref);
        free(g_ref);
    }

    // 2. Dense Sinkhorn across all 4 modes at n=64 (1 chunk) and n=300 (>1 chunk)
    const uint32_t d_shapes[][2] = {{64, 71}, {300, 133}};
    for (int di = 0; di < 2; di++) {
        uint32_t n = d_shapes[di][0], m = d_shapes[di][1];
        id<MTLBuffer> cb = make_shared(dev, (size_t)n * m * 4u);
        id<MTLBuffer> ab = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bb = make_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> fb = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> gb = make_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> pb = make_shared(dev, (size_t)n * m * 4u);
        double *c_ref = (double *)malloc((size_t)n * m * sizeof(double));
        for (size_t i = 0; i < (size_t)n * m; i++) {
            float v = rand_u01(&st) * 2.0f;
            ((float *)cb.contents)[i] = v;
            c_ref[i] = (double)v;
        }
        fill_simplex((float *)ab.contents, n, &st, 1.0);
        fill_simplex((float *)bb.contents, m, &st, 1.0);
        double *f_ref = (double *)malloc((size_t)n * sizeof(double));
        double *g_ref = (double *)malloc((size_t)m * sizeof(double));
        double *p_ref = (double *)malloc((size_t)n * m * sizeof(double));
        bm_ot_sinkhorn_params sp = {.eps = 0.25f, .max_iters = 40u, .tol = 1e-5};
        ref_sk_out r = ref_sinkhorn_f64(n, m, c_ref, (float *)ab.contents,
                                        (float *)bb.contents, &sp, f_ref, g_ref,
                                        p_ref);
        for (int ei = 0; ei < 4; ei++) {
            bm_ot_sinkhorn_info info = {0};
            CHECK(bm_gpu_ot_sinkhorn_dense_f32(
                      engines[ei], n, m, (__bridge void *)cb,
                      (__bridge void *)ab, (__bridge void *)bb,
                      (__bridge void *)fb, (__bridge void *)gb,
                      (__bridge void *)pb, &sp, &info) == BM_OK,
                  "hw dense %s %ux%u", enames[ei], n, m);
            double rf = 0, af = 0;
            CHECK(compare_vec_strict((float *)fb.contents, f_ref, n, 3e-4, 3e-4,
                                     &rf, &af),
                  "hw dense %s f rel=%.3e abs=%.3e", enames[ei], rf, af);
            CHECK(compare_vec_strict((float *)gb.contents, g_ref, m, 3e-4, 3e-4,
                                     &rf, &af),
                  "hw dense %s g rel=%.3e abs=%.3e", enames[ei], rf, af);
            CHECK(compare_vec_strict((float *)pb.contents, p_ref, n * m, 5e-4,
                                     5e-4, &rf, &af),
                  "hw dense %s P rel=%.3e abs=%.3e", enames[ei], rf, af);
            CHECK(fabs(info.transport_cost - r.transport_cost) <=
                      5e-4 * (1.0 + fabs(r.transport_cost)),
                  "hw dense %s tc", enames[ei]);
        }
        free(c_ref);
        free(f_ref);
        free(g_ref);
        free(p_ref);
    }

    // 3. Barycentric Map across all 4 modes
    {
        const uint32_t n = 103u, m = 97u, d = 35u, k = 69u;
        id<MTLBuffer> xb = make_shared(dev, (size_t)n * d * 4u);
        id<MTLBuffer> yb = make_shared(dev, (size_t)m * d * 4u);
        id<MTLBuffer> ab = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bb = make_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> fb = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> gb = make_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> vb = make_shared(dev, (size_t)m * k * 4u);
        id<MTLBuffer> tb = make_shared(dev, (size_t)n * k * 4u);
        fill_points((float *)xb.contents, n, d, &st, 0.0f);
        fill_points((float *)yb.contents, m, d, &st, 0.25f);
        fill_simplex((float *)ab.contents, n, &st, 1.0);
        fill_simplex((float *)bb.contents, m, &st, 1.0);
        for (uint32_t i = 0u; i < n; i++)
            ((float *)fb.contents)[i] = rand_sym(&st) * 0.2f;
        for (uint32_t j = 0u; j < m; j++)
            ((float *)gb.contents)[j] = rand_sym(&st) * 0.2f;
        fill_points((float *)vb.contents, m, k, &st, 0.0f);

        double *t_ref = (double *)malloc((size_t)n * k * sizeof(double));
        bm_ot_bary_params bp = {.metric = BM_OT_METRIC_L2_SQ, .eps = 0.6f};
        ref_barycentric_f64(n, m, d, k, (float *)xb.contents,
                            (float *)yb.contents, (float *)bb.contents,
                            (float *)gb.contents, (float *)vb.contents,
                            bp.metric, (double)bp.eps, t_ref);
        for (int ei = 0; ei < 4; ei++) {
            bm_ot_bary_info info = {0};
            CHECK(bm_gpu_ot_barycentric_map_f32(
                      engines[ei], n, m, d, k, (__bridge void *)xb,
                      (__bridge void *)yb, (__bridge void *)ab,
                      (__bridge void *)bb, (__bridge void *)fb,
                      (__bridge void *)gb, (__bridge void *)vb,
                      (__bridge void *)tb, &bp, &info) == BM_OK,
                  "hw bary %s", enames[ei]);
            double rl = 0, ma = 0;
            CHECK(compare_vec_strict((float *)tb.contents, t_ref, n * k, 3e-4,
                                     3e-4, &rl, &ma),
                  "hw bary %s rel=%.3e abs=%.3e", enames[ei], rl, ma);
        }
        free(t_ref);
    }

    // 4. Sliced Wasserstein: both n <= 1024 (single-TG radix) and n > 1024 (2D multi-tile radix),
    //    both uniform equal and weighted unequal!
    const uint32_t sw_cases[][5] = {
        {257, 257, 19, 65, 0},   // single-TG uniform
        {311, 219, 17, 48, 1},   // single-TG weighted neq
        {1500, 1500, 32, 64, 0}, // multi-tile 2D radix uniform
        {1500, 1300, 24, 33, 1}, // multi-tile 2D radix weighted neq
    };
    for (int ci = 0; ci < 4; ci++) {
        uint32_t n = sw_cases[ci][0], m = sw_cases[ci][1], d = sw_cases[ci][2],
                 L = sw_cases[ci][3], weighted = sw_cases[ci][4];
        id<MTLBuffer> xb = make_shared(dev, (size_t)n * d * 4u);
        id<MTLBuffer> yb = make_shared(dev, (size_t)m * d * 4u);
        id<MTLBuffer> ab = weighted ? make_shared(dev, (size_t)n * 4u) : nil;
        id<MTLBuffer> bb = weighted ? make_shared(dev, (size_t)m * 4u) : nil;
        id<MTLBuffer> thb = make_shared(dev, (size_t)L * d * 4u);
        id<MTLBuffer> pb = make_shared(dev, (size_t)L * 4u);
        fill_points((float *)xb.contents, n, d, &st, 0.0f);
        fill_points((float *)yb.contents, m, d, &st, 0.4f);
        if (weighted) {
            fill_simplex((float *)ab.contents, n, &st, 1.2);
            fill_simplex((float *)bb.contents, m, &st, 0.8);
        }
        for (uint32_t l = 0u; l < L; l++) {
            double n2 = 0.0;
            float *tr = (float *)thb.contents + (size_t)l * d;
            for (uint32_t q = 0u; q < d; q++) {
                tr[q] = rand_gauss(&st);
                n2 += (double)tr[q] * (double)tr[q];
            }
            double inv = 1.0 / sqrt(n2);
            for (uint32_t q = 0u; q < d; q++) tr[q] = (float)(tr[q] * inv);
        }
        double *proj_ref = (double *)malloc((size_t)L * sizeof(double));
        bm_ot_sw_params swp = {.p = (ci & 1) ? 1u : 2u};
        double ref_d = ref_sw_with_theta_f64(
            n, m, d, L, (float *)xb.contents, (float *)yb.contents,
            weighted ? (float *)ab.contents : NULL,
            weighted ? (float *)bb.contents : NULL, (float *)thb.contents,
            swp.p, proj_ref);
        for (int ei = 0; ei < 4; ei++) {
            double got_d = -1.0;
            bm_ot_sw_info info = {0};
            CHECK(bm_gpu_ot_sliced_wasserstein_f32(
                      engines[ei], n, m, d, L, (__bridge void *)xb,
                      (__bridge void *)yb, (__bridge void *)ab,
                      (__bridge void *)bb, (__bridge void *)thb,
                      (__bridge void *)pb, &got_d, &swp, &info) == BM_OK,
                  "hw sw %s case=%d", enames[ei], ci);
            double rl = 0, ma = 0;
            CHECK(compare_vec_strict((float *)pb.contents, proj_ref, L, 5e-4,
                                     5e-4, &rl, &ma),
                  "hw sw %s proj case=%d rel=%.3e abs=%.3e", enames[ei], ci, rl,
                  ma);
            CHECK(fabs(got_d - ref_d) <= 5e-4 * (1.0 + fabs(ref_d)),
                  "hw sw %s dist case=%d %.6f vs %.6f", enames[ei], ci, got_d,
                  ref_d);
        }
        free(proj_ref);
    }

    // 5. GPU / CPU / HETERO / AUTO Auction vs Exact Hungarian
    const uint32_t auc_sizes[] = {1, 2, 17, 64, 128, 256};
    for (size_t si = 0; si < sizeof(auc_sizes) / sizeof(auc_sizes[0]); si++) {
        uint32_t n = auc_sizes[si];
        id<MTLBuffer> cb = make_shared(dev, (size_t)n * n * 4u);
        id<MTLBuffer> asgb = make_shared(dev, (size_t)n * 4u);
        for (uint32_t i = 0u; i < n * n; i++)
            ((float *)cb.contents)[i] = rand_u01(&st);
        uint32_t *ref_a = (uint32_t *)malloc((size_t)n * 4u);
        double opt = ref_hungarian_f64(n, (float *)cb.contents, ref_a);

        for (int ei = 0; ei < 4; ei++) {
            bm_ot_auction_info info = {0};
            CHECK(bm_gpu_ot_auction_f32(engines[ei], n, (__bridge void *)cb,
                                        (__bridge void *)asgb, NULL, &info) ==
                      BM_OK,
                  "hw auction %s n=%u", enames[ei], n);
            const uint32_t *got_a = (const uint32_t *)asgb.contents;
            CHECK(verify_bijection(got_a, n), "hw auction %s bijection n=%u",
                  enames[ei], n);
            double got = eval_assign_cost(n, (float *)cb.contents, got_a);
            CHECK(got >= opt - 1e-4 && got <= opt + 2e-3 * (1.0 + opt),
                  "hw auction %s n=%u got=%.6f opt=%.6f", enames[ei], n, got,
                  opt);
        }

        // Integer exact optimality on GPU
        for (uint32_t i = 0u; i < n * n; i++)
            ((float *)cb.contents)[i] = (float)(splitmix64(&st) % 50ull);
        double opt_i = ref_hungarian_f64(n, (float *)cb.contents, ref_a);
        bm_ot_auction_params ip = {.eps_final = 0.5f / (float)(n + 1u)};
        bm_ot_auction_info info = {0};
        CHECK(bm_gpu_ot_auction_f32(eng_gpu, n, (__bridge void *)cb,
                                    (__bridge void *)asgb, &ip, &info) == BM_OK,
              "hw gpu auction int n=%u", n);
        CHECK(verify_bijection((const uint32_t *)asgb.contents, n),
              "hw gpu int bijection n=%u", n);
        double got_i = eval_assign_cost(n, (float *)cb.contents,
                                        (const uint32_t *)asgb.contents);
        CHECK(fabs(got_i - opt_i) < 1e-3,
              "hw gpu auction int n=%u got=%.3f opt=%.3f", n, got_i, opt_i);

        // Constant cost matrix on GPU (exercises gmx==0 fast path + device barrier)
        for (uint32_t i = 0u; i < n * n; i++) ((float *)cb.contents)[i] = 7.5f;
        CHECK(bm_gpu_ot_auction_f32(eng_gpu, n, (__bridge void *)cb,
                                    (__bridge void *)asgb, NULL, &info) == BM_OK,
              "hw gpu auction const n=%u", n);
        CHECK(verify_bijection((const uint32_t *)asgb.contents, n),
              "hw gpu const bijection n=%u", n);
        CHECK(fabs(info.total_cost - 7.5 * (double)n) < 1e-3,
              "hw gpu const cost n=%u got=%.4f", n, info.total_cost);

        // NaN rejection on GPU
        if (n >= 2u) {
            ((float *)cb.contents)[n + 1u] = NAN;
            CHECK(bm_gpu_ot_auction_f32(eng_gpu, n, (__bridge void *)cb,
                                        (__bridge void *)asgb, NULL, NULL) ==
                      BM_ERR_NONFINITE,
                  "hw gpu auction NaN n=%u", n);
        }
        free(ref_a);
    }

    bm_gpu_ot_free(eng_gpu);
    bm_gpu_ot_free(eng_cpu);
    bm_gpu_ot_free(eng_het);
    bm_gpu_ot_free(eng_auto);
}

static void test_hw_hetero_extreme(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    uint64_t st = 0x11600020ull;
    bm_gpu_ot *het = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_ot_create((__bridge void *)dev, (__bridge void *)q,
                           BM_OT_HETERO, &het, msg, sizeof msg) == BM_OK,
          "create het extreme: %s", msg);
    if (!het) return;

    CHECK(bm_gpu_ot_set_split(het, 1.5f) == BM_ERR_RANGE, "split > 1");
    CHECK(bm_gpu_ot_set_split(het, NAN) == BM_ERR_RANGE, "split NaN");

    const float splits[4] = {0.01f, 0.99f, 0.50f, 0.0f}; // 0.0f = adaptive
    const uint32_t shapes[2][5] = {
        {97, 103, 37, 35, 73},
        {131, 127, 64, 67, 99},
    };
    for (int sh = 0; sh < 2; sh++) {
        uint32_t n = shapes[sh][0], m = shapes[sh][1], d = shapes[sh][2],
                 k = shapes[sh][3], L = shapes[sh][4];
        id<MTLBuffer> xb = make_shared(dev, (size_t)n * d * 4u);
        id<MTLBuffer> yb = make_shared(dev, (size_t)m * d * 4u);
        id<MTLBuffer> ab = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bb = make_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> fb = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> gb = make_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> cb = make_shared(dev, (size_t)n * m * 4u);
        id<MTLBuffer> vb = make_shared(dev, (size_t)m * k * 4u);
        id<MTLBuffer> tb = make_shared(dev, (size_t)n * k * 4u);
        id<MTLBuffer> thb = make_shared(dev, (size_t)L * d * 4u);
        id<MTLBuffer> prb = make_shared(dev, (size_t)L * 4u);
        fill_points((float *)xb.contents, n, d, &st, 0.0f);
        fill_points((float *)yb.contents, m, d, &st, 0.3f);
        fill_simplex((float *)ab.contents, n, &st, 1.0);
        fill_simplex((float *)bb.contents, m, &st, 1.0);
        fill_points((float *)vb.contents, m, k, &st, 0.0f);
        double *c_ref = ref_build_cost_f64(n, m, d, (float *)xb.contents,
                                           (float *)yb.contents,
                                           BM_OT_METRIC_L2_SQ);
        for (size_t i = 0; i < (size_t)n * m; i++)
            ((float *)cb.contents)[i] = (float)c_ref[i];
        for (uint32_t l = 0u; l < L; l++) {
            double n2 = 0.0;
            float *tr = (float *)thb.contents + (size_t)l * d;
            for (uint32_t q_i = 0u; q_i < d; q_i++) {
                tr[q_i] = rand_gauss(&st);
                n2 += (double)tr[q_i] * (double)tr[q_i];
            }
            double inv = 1.0 / sqrt(n2);
            for (uint32_t q_i = 0u; q_i < d; q_i++)
                tr[q_i] = (float)(tr[q_i] * inv);
        }

        double *f_ref = (double *)malloc((size_t)n * sizeof(double));
        double *g_ref = (double *)malloc((size_t)m * sizeof(double));
        double *t_ref = (double *)malloc((size_t)n * k * sizeof(double));
        double *p_ref = (double *)malloc((size_t)L * sizeof(double));
        bm_ot_sinkhorn_params sp = {.eps = 0.5f, .max_iters = 25u, .tol = 1e-5};
        bm_ot_bary_params bp = {.eps = 0.5f};
        bm_ot_sw_params swp = {.p = 2u};
        ref_sinkhorn_f64(n, m, c_ref, (float *)ab.contents,
                         (float *)bb.contents, &sp, f_ref, g_ref, NULL);
        double sw_ref = ref_sw_with_theta_f64(
            n, m, d, L, (float *)xb.contents, (float *)yb.contents, NULL, NULL,
            (float *)thb.contents, 2u, p_ref);

        for (int si = 0; si < 4; si++) {
            CHECK(bm_gpu_ot_set_split(het, splits[si]) == BM_OK, "set_split");
            int reps = (splits[si] == 0.0f) ? 6 : 1; // exercise cal_wait -> spin transition!
            for (int r = 0; r < reps; r++) {
                double rl = 0, ma = 0;
                CHECK(bm_gpu_ot_sinkhorn_f32(
                          het, n, m, d, (__bridge void *)xb,
                          (__bridge void *)yb, (__bridge void *)ab,
                          (__bridge void *)bb, (__bridge void *)fb,
                          (__bridge void *)gb, &sp, NULL) == BM_OK,
                      "het flash split=%.2f", splits[si]);
                CHECK(compare_vec_strict((float *)fb.contents, f_ref, n, 4e-4,
                                         4e-4, &rl, &ma),
                      "het flash f split=%.2f rel=%.3e", splits[si], rl);
                CHECK(compare_vec_strict((float *)gb.contents, g_ref, m, 4e-4,
                                         4e-4, &rl, &ma),
                      "het flash g split=%.2f rel=%.3e", splits[si], rl);

                CHECK(bm_gpu_ot_sinkhorn_dense_f32(
                          het, n, m, (__bridge void *)cb, (__bridge void *)ab,
                          (__bridge void *)bb, (__bridge void *)fb,
                          (__bridge void *)gb, NULL, &sp, NULL) == BM_OK,
                      "het dense split=%.2f", splits[si]);
                CHECK(compare_vec_strict((float *)fb.contents, f_ref, n, 4e-4,
                                         4e-4, &rl, &ma),
                      "het dense f split=%.2f rel=%.3e", splits[si], rl);

                if (r == 0 && si == 0) {
                    ref_barycentric_f64(n, m, d, k, (float *)xb.contents,
                                        (float *)yb.contents,
                                        (float *)bb.contents,
                                        (float *)gb.contents,
                                        (float *)vb.contents, bp.metric,
                                        (double)bp.eps, t_ref);
                }
                CHECK(bm_gpu_ot_barycentric_map_f32(
                          het, n, m, d, k, (__bridge void *)xb,
                          (__bridge void *)yb, (__bridge void *)ab,
                          (__bridge void *)bb, (__bridge void *)fb,
                          (__bridge void *)gb, (__bridge void *)vb,
                          (__bridge void *)tb, &bp, NULL) == BM_OK,
                      "het bary split=%.2f", splits[si]);
                CHECK(compare_vec_strict((float *)tb.contents, t_ref, n * k,
                                         4e-4, 4e-4, &rl, &ma),
                      "het bary split=%.2f rel=%.3e", splits[si], rl);

                double d_got = 0.0;
                CHECK(bm_gpu_ot_sliced_wasserstein_f32(
                          het, n, m, d, L, (__bridge void *)xb,
                          (__bridge void *)yb, NULL, NULL, (__bridge void *)thb,
                          (__bridge void *)prb, &d_got, &swp, NULL) == BM_OK,
                      "het sw split=%.2f", splits[si]);
                CHECK(fabs(d_got - sw_ref) <= 5e-4 * (1.0 + fabs(sw_ref)),
                      "het sw split=%.2f %.6f vs %.6f", splits[si], d_got,
                      sw_ref);
                CHECK(compare_vec_strict((float *)prb.contents, p_ref, L, 5e-4,
                                         5e-4, &rl, &ma),
                      "het sw proj split=%.2f rel=%.3e", splits[si], rl);
            }
        }
        free(c_ref);
        free(f_ref);
        free(g_ref);
        free(t_ref);
        free(p_ref);
    }

    bm_gpu_ot_free(het);
}

static void test_hw_encode_canaries(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    uint64_t st = 0x11600030ull;
    bm_gpu_ot *eng = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_ot_create((__bridge void *)dev, (__bridge void *)q, BM_OT_GPU,
                           &eng, msg, sizeof msg) == BM_OK,
          "create enc: %s", msg);
    if (!eng) return;

    const uint32_t n = 45u, m = 49u, d = 19u, k = 17u, L = 23u, na = 33u;
    const size_t off = 28u;   // non-zero 4B-aligned offset!
    const size_t pad = 128u;

    id<MTLBuffer> xb = make_shared(dev, off + (size_t)n * d * 4u + pad);
    id<MTLBuffer> yb = make_shared(dev, off + (size_t)m * d * 4u + pad);
    id<MTLBuffer> ab = make_shared(dev, off + (size_t)n * 4u + pad);
    id<MTLBuffer> bb = make_shared(dev, off + (size_t)m * 4u + pad);
    id<MTLBuffer> vb = make_shared(dev, off + (size_t)m * k * 4u + pad);
    id<MTLBuffer> cb_d = make_shared(dev, off + (size_t)n * m * 4u + pad);
    id<MTLBuffer> cb_a = make_shared(dev, off + (size_t)na * na * 4u + pad);
    id<MTLBuffer> thb = make_shared(dev, off + (size_t)L * d * 4u + pad);

    // Output buffers pre-filled with 0xA5 guard bytes right before off and right at off + doc_bytes!
    id<MTLBuffer> fb1 = make_shared(dev, off + (size_t)n * 4u + pad);
    id<MTLBuffer> gb1 = make_shared(dev, off + (size_t)m * 4u + pad);
    id<MTLBuffer> sb1 =
        make_shared(dev, off + BM_OT_SINKHORN_SUMMARY_FLOATS * 4u + pad);
    id<MTLBuffer> fb2 = make_shared(dev, off + (size_t)n * 4u + pad);
    id<MTLBuffer> gb2 = make_shared(dev, off + (size_t)m * 4u + pad);
    id<MTLBuffer> pb2 = make_shared(dev, off + (size_t)n * m * 4u + pad);
    id<MTLBuffer> sb2 =
        make_shared(dev, off + BM_OT_SINKHORN_SUMMARY_FLOATS * 4u + pad);
    id<MTLBuffer> tb = make_shared(dev, off + (size_t)n * k * 4u + pad);
    id<MTLBuffer> prb = make_shared(dev, off + (size_t)L * 4u + pad);
    id<MTLBuffer> distb =
        make_shared(dev, off + BM_OT_SW_OUT_FLOATS * 4u + pad);
    id<MTLBuffer> asgb = make_shared(dev, off + (size_t)na * 4u + pad);
    id<MTLBuffer> sba =
        make_shared(dev, off + BM_OT_AUCTION_SUMMARY_FLOATS * 4u + pad);

    id<MTLBuffer> outs[] = {fb1, gb1, sb1, fb2,   gb2,  pb2,
                            sb2, tb,  prb, distb, asgb, sba};
    for (size_t i = 0; i < sizeof(outs) / sizeof(outs[0]); i++) {
        memset(outs[i].contents, 0xA5, outs[i].length);
    }

    float *xp = (float *)((uint8_t *)xb.contents + off);
    float *yp = (float *)((uint8_t *)yb.contents + off);
    float *ap = (float *)((uint8_t *)ab.contents + off);
    float *bp_w = (float *)((uint8_t *)bb.contents + off);
    float *vp = (float *)((uint8_t *)vb.contents + off);
    float *cdp = (float *)((uint8_t *)cb_d.contents + off);
    float *cap = (float *)((uint8_t *)cb_a.contents + off);
    float *thp = (float *)((uint8_t *)thb.contents + off);

    fill_points(xp, n, d, &st, 0.0f);
    fill_points(yp, m, d, &st, 0.35f);
    fill_simplex(ap, n, &st, 1.0);
    fill_simplex(bp_w, m, &st, 1.0);
    fill_points(vp, m, k, &st, 0.0f);
    double *c_ref = ref_build_cost_f64(n, m, d, xp, yp, BM_OT_METRIC_L2_SQ);
    for (size_t i = 0; i < (size_t)n * m; i++) cdp[i] = (float)c_ref[i];
    for (uint32_t i = 0u; i < na * na; i++)
        cap[i] = (float)(splitmix64(&st) % 40ull);
    for (uint32_t l = 0u; l < L; l++) {
        double n2 = 0.0;
        for (uint32_t qi = 0u; qi < d; qi++) {
            thp[(size_t)l * d + qi] = rand_gauss(&st);
            n2 += (double)thp[(size_t)l * d + qi] * (double)thp[(size_t)l * d + qi];
        }
        double inv = 1.0 / sqrt(n2);
        for (uint32_t qi = 0u; qi < d; qi++)
            thp[(size_t)l * d + qi] = (float)(thp[(size_t)l * d + qi] * inv);
    }

    // Error checks on _encode (unaligned offset, overlap, divergence flag)
    id<MTLCommandBuffer> bad_cb = [q commandBuffer];
    CHECK(bm_gpu_ot_sinkhorn_encode(
              eng, (__bridge void *)bad_cb, n, m, d, (__bridge void *)xb, 2u,
              (__bridge void *)yb, off, (__bridge void *)ab, off,
              (__bridge void *)bb, off, (__bridge void *)fb1, off,
              (__bridge void *)gb1, off, NULL, 0u, NULL) == BM_ERR_ARG,
          "unaligned offset rejected");
    bm_ot_sinkhorn_params bad_div = {.flags = BM_OT_SINKHORN_COMPUTE_DIVERGENCE};
    CHECK(bm_gpu_ot_sinkhorn_encode(
              eng, (__bridge void *)bad_cb, n, m, d, (__bridge void *)xb, off,
              (__bridge void *)yb, off, (__bridge void *)ab, off,
              (__bridge void *)bb, off, (__bridge void *)fb1, off,
              (__bridge void *)gb1, off, NULL, 0u, &bad_div) ==
              BM_ERR_UNSUPPORTED,
          "encode divergence rejected");
    CHECK(bm_gpu_ot_sinkhorn_dense_encode(
              eng, (__bridge void *)bad_cb, n, m, (__bridge void *)cb_d, off,
              (__bridge void *)ab, off, (__bridge void *)bb, off,
              (__bridge void *)fb2, off, (__bridge void *)gb2, off, NULL, 0u,
              (__bridge void *)ab, off, NULL) == BM_ERR_ARG,
          "dense encode summary/a overlap rejected");
    CHECK(bm_gpu_ot_sinkhorn_dense_encode(
              eng, (__bridge void *)bad_cb, n, m, (__bridge void *)cb_d, off,
              (__bridge void *)ab, off, (__bridge void *)bb, off,
              (__bridge void *)fb2, off, (__bridge void *)gb2, off, NULL, 0u,
              (__bridge void *)bb, off, NULL) == BM_ERR_ARG,
          "dense encode summary/b overlap rejected");

    // Chain ALL 5 _encode APIs in ONE single command buffer!
    // Notably, barycentric_map_encode consumes fb1/gb1 written by sinkhorn_encode!
    bm_ot_sinkhorn_params sp = {.eps = 0.5f, .max_iters = 40u, .tol = 1e-5};
    bm_ot_bary_params bp = {.eps = 0.5f};
    bm_ot_sw_params swp = {.p = 2u};
    bm_ot_auction_params aucp = {.eps_final = 0.5f / (float)(na + 1u)};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_ot_sinkhorn_encode(
              eng, (__bridge void *)cb, n, m, d, (__bridge void *)xb, off,
              (__bridge void *)yb, off, (__bridge void *)ab, off,
              (__bridge void *)bb, off, (__bridge void *)fb1, off,
              (__bridge void *)gb1, off, (__bridge void *)sb1, off, &sp) ==
              BM_OK,
          "chain 1: sinkhorn_encode");
    CHECK(bm_gpu_ot_barycentric_map_encode(
              eng, (__bridge void *)cb, n, m, d, k, (__bridge void *)xb, off,
              (__bridge void *)yb, off, (__bridge void *)ab, off,
              (__bridge void *)bb, off, (__bridge void *)fb1, off,
              (__bridge void *)gb1, off, (__bridge void *)vb, off,
              (__bridge void *)tb, off, &bp) == BM_OK,
          "chain 2: barycentric_map_encode");
    CHECK(bm_gpu_ot_sinkhorn_dense_encode(
              eng, (__bridge void *)cb, n, m, (__bridge void *)cb_d, off,
              (__bridge void *)ab, off, (__bridge void *)bb, off,
              (__bridge void *)fb2, off, (__bridge void *)gb2, off,
              (__bridge void *)pb2, off, (__bridge void *)sb2, off, &sp) ==
              BM_OK,
          "chain 3: sinkhorn_dense_encode");
    CHECK(bm_gpu_ot_sliced_wasserstein_encode(
              eng, (__bridge void *)cb, n, m, d, L, (__bridge void *)xb, off,
              (__bridge void *)yb, off, (__bridge void *)ab, off,
              (__bridge void *)bb, off, (__bridge void *)thb, off,
              (__bridge void *)prb, off, (__bridge void *)distb, off, &swp) ==
              BM_OK,
          "chain 4: sliced_wasserstein_encode");
    CHECK(bm_gpu_ot_auction_encode(
              eng, (__bridge void *)cb, na, (__bridge void *)cb_a, off,
              (__bridge void *)asgb, off, (__bridge void *)sba, off, &aucp) ==
              BM_OK,
          "chain 5: auction_encode");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chain CB status");

    // Verify ALL 12 output/summary 0xA5 guard canaries right at off + documented_bytes!
    CHECK(check_guard_canaries(fb1.contents, fb1.length, off, (size_t)n * 4u),
          "canary fb1");
    CHECK(check_guard_canaries(gb1.contents, gb1.length, off, (size_t)m * 4u),
          "canary gb1");
    CHECK(check_guard_canaries(sb1.contents, sb1.length, off,
                               BM_OT_SINKHORN_SUMMARY_FLOATS * 4u),
          "canary sb1");
    CHECK(check_guard_canaries(fb2.contents, fb2.length, off, (size_t)n * 4u),
          "canary fb2");
    CHECK(check_guard_canaries(gb2.contents, gb2.length, off, (size_t)m * 4u),
          "canary gb2");
    CHECK(check_guard_canaries(pb2.contents, pb2.length, off,
                               (size_t)n * m * 4u),
          "canary pb2");
    CHECK(check_guard_canaries(sb2.contents, sb2.length, off,
                               BM_OT_SINKHORN_SUMMARY_FLOATS * 4u),
          "canary sb2");
    CHECK(check_guard_canaries(tb.contents, tb.length, off, (size_t)n * k * 4u),
          "canary tb");
    CHECK(check_guard_canaries(prb.contents, prb.length, off, (size_t)L * 4u),
          "canary prb");
    CHECK(check_guard_canaries(distb.contents, distb.length, off,
                               BM_OT_SW_OUT_FLOATS * 4u),
          "canary distb");
    CHECK(check_guard_canaries(asgb.contents, asgb.length, off,
                               (size_t)na * 4u),
          "canary asgb");
    CHECK(check_guard_canaries(sba.contents, sba.length, off,
                               BM_OT_AUCTION_SUMMARY_FLOATS * 4u),
          "canary sba");

    // Verify numerical parity of ALL 5 chained results against pure-double / Hungarian!
    double *f_ref = (double *)malloc((size_t)n * sizeof(double));
    double *g_ref = (double *)malloc((size_t)m * sizeof(double));
    double *p_ref = (double *)malloc((size_t)n * m * sizeof(double));
    double *t_ref = (double *)malloc((size_t)n * k * sizeof(double));
    double *swp_ref = (double *)malloc((size_t)L * sizeof(double));
    ref_sk_out r = ref_sinkhorn_f64(n, m, c_ref, ap, bp_w, &sp, f_ref, g_ref,
                                    p_ref);
    double rl = 0, ma = 0;
    const float *got_f1 = (const float *)((const uint8_t *)fb1.contents + off);
    const float *got_g1 = (const float *)((const uint8_t *)gb1.contents + off);
    const float *got_s1 = (const float *)((const uint8_t *)sb1.contents + off);
    CHECK(compare_vec_strict(got_f1, f_ref, n, 4e-4, 4e-4, &rl, &ma),
          "enc flash f rel=%.3e", rl);
    CHECK(compare_vec_strict(got_g1, g_ref, m, 4e-4, 4e-4, &rl, &ma),
          "enc flash g rel=%.3e", rl);
    CHECK(fabs((double)got_s1[0] - r.transport_cost) <=
              5e-4 * (1.0 + fabs(r.transport_cost)),
          "enc flash summary tc %.6f vs %.6f", got_s1[0], r.transport_cost);

    ref_barycentric_f64(n, m, d, k, xp, yp, bp_w, got_g1, vp, bp.metric,
                        (double)bp.eps, t_ref);
    CHECK(compare_vec_strict(
              (const float *)((const uint8_t *)tb.contents + off), t_ref, n * k,
              4e-4, 4e-4, &rl, &ma),
          "enc chained bary rel=%.3e", rl);

    CHECK(compare_vec_strict(
              (const float *)((const uint8_t *)pb2.contents + off), p_ref,
              n * m, 5e-4, 5e-4, &rl, &ma),
          "enc dense P rel=%.3e", rl);

    double sw_ref =
        ref_sw_with_theta_f64(n, m, d, L, xp, yp, ap, bp_w, thp, 2u, swp_ref);
    const float *got_dist =
        (const float *)((const uint8_t *)distb.contents + off);
    CHECK(fabs((double)got_dist[0] - sw_ref) <= 5e-4 * (1.0 + fabs(sw_ref)),
          "enc sw dist %.6f vs %.6f", got_dist[0], sw_ref);

    double opt_a = ref_hungarian_f64(na, cap, NULL);
    const uint32_t *got_asg =
        (const uint32_t *)((const uint8_t *)asgb.contents + off);
    const float *got_sa = (const float *)((const uint8_t *)sba.contents + off);
    CHECK(verify_bijection(got_asg, na), "enc auction bijection");
    double ac = eval_assign_cost(na, cap, got_asg);
    CHECK(fabs(ac - opt_a) < 1e-2, "enc auction cost %.3f vs %.3f", ac, opt_a);
    CHECK(fabs((double)got_sa[0] - ac) < 1e-2, "enc auction summary cost");

    free(c_ref);
    free(f_ref);
    free(g_ref);
    free(p_ref);
    free(t_ref);
    free(swp_ref);
    bm_gpu_ot_free(eng);
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    uint64_t st = 0x11600040ull;
    bm_gpu_ot *eng_gpu = NULL, *eng_cpu = NULL, *eng_het = NULL,
              *eng_auto = NULL;
    char msg[256] = {0};
    bm_gpu_ot_create((__bridge void *)dev, (__bridge void *)q, BM_OT_GPU,
                     &eng_gpu, msg, sizeof msg);
    bm_gpu_ot_create((__bridge void *)dev, (__bridge void *)q, BM_OT_CPU,
                     &eng_cpu, msg, sizeof msg);
    bm_gpu_ot_create((__bridge void *)dev, (__bridge void *)q, BM_OT_HETERO,
                     &eng_het, msg, sizeof msg);
    bm_gpu_ot_create((__bridge void *)dev, (__bridge void *)q, BM_OT_AUTO,
                     &eng_auto, msg, sizeof msg);
    if (!eng_gpu || !eng_cpu || !eng_het || !eng_auto) return;

    // Test BOTH normal shape AND n == 1 (Private-Buffer Small-N Fast-Path Rule!)
    const uint32_t sizes[2] = {37u, 1u};
    for (int sz = 0; sz < 2; sz++) {
        uint32_t n = sizes[sz], m = sizes[sz], d = (sz == 0 ? 17u : 1u),
                 k = (sz == 0 ? 11u : 1u), L = (sz == 0 ? 16u : 1u);

        id<MTLBuffer> xb = make_shared(dev, (size_t)n * d * 4u);
        id<MTLBuffer> yb = make_shared(dev, (size_t)m * d * 4u);
        id<MTLBuffer> ab = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> bb = make_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> fb = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> gb = make_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> cb = make_shared(dev, (size_t)n * m * 4u);
        id<MTLBuffer> pb = make_shared(dev, (size_t)n * m * 4u);
        id<MTLBuffer> vb = make_shared(dev, (size_t)m * k * 4u);
        id<MTLBuffer> tb = make_shared(dev, (size_t)n * k * 4u);
        id<MTLBuffer> thb = make_shared(dev, (size_t)L * d * 4u);
        id<MTLBuffer> prb = make_shared(dev, (size_t)L * 4u);
        id<MTLBuffer> asgb = make_shared(dev, (size_t)n * 4u);
        id<MTLBuffer> distb = make_shared(dev, 4u);

        fill_points((float *)xb.contents, n, d, &st, 0.0f);
        fill_points((float *)yb.contents, m, d, &st, 0.3f);
        fill_simplex((float *)ab.contents, n, &st, 1.0);
        fill_simplex((float *)bb.contents, m, &st, 1.0);
        fill_points((float *)vb.contents, m, k, &st, 0.0f);
        for (uint32_t i = 0u; i < n * m; i++)
            ((float *)cb.contents)[i] = rand_u01(&st) + 0.1f;
        for (uint32_t i = 0u; i < L * d; i++)
            ((float *)thb.contents)[i] = 1.0f / sqrtf((float)d);

        id<MTLBuffer> xp = make_private_copy(dev, q, xb.contents, (size_t)n * d * 4u);
        id<MTLBuffer> yp = make_private_copy(dev, q, yb.contents, (size_t)m * d * 4u);
        id<MTLBuffer> ap = make_private_copy(dev, q, ab.contents, (size_t)n * 4u);
        id<MTLBuffer> bp = make_private_copy(dev, q, bb.contents, (size_t)m * 4u);
        id<MTLBuffer> fp = make_private_copy(dev, q, NULL, (size_t)n * 4u);
        id<MTLBuffer> gp = make_private_copy(dev, q, NULL, (size_t)m * 4u);
        id<MTLBuffer> cp = make_private_copy(dev, q, cb.contents, (size_t)n * m * 4u);
        id<MTLBuffer> pp = make_private_copy(dev, q, NULL, (size_t)n * m * 4u);
        id<MTLBuffer> vp = make_private_copy(dev, q, vb.contents, (size_t)m * k * 4u);
        id<MTLBuffer> tp = make_private_copy(dev, q, NULL, (size_t)n * k * 4u);
        id<MTLBuffer> thp = make_private_copy(dev, q, thb.contents, (size_t)L * d * 4u);
        id<MTLBuffer> prp = make_private_copy(dev, q, NULL, (size_t)L * 4u);
        id<MTLBuffer> asgp = make_private_copy(dev, q, NULL, (size_t)n * 4u);
        id<MTLBuffer> distp = make_private_copy(dev, q, NULL, 4u);

        bm_ot_sinkhorn_params sp = {.eps = 0.5f, .max_iters = 20u};
        bm_ot_bary_params bp_p = {.eps = 0.5f};
        bm_ot_sw_params swp = {.p = 2u};

        // 1. Every-slot rejection under CPU and HETERO (on sz == 0)
        if (sz == 0) {
            bm_gpu_ot *rej[2] = {eng_cpu, eng_het};
            for (int ri = 0; ri < 2; ri++) {
                // Flash-Sinkhorn: 6 slots
                for (int sl = 0; sl < 6; sl++) {
                    id<MTLBuffer> s[6] = {xb, yb, ab, bb, fb, gb};
                    id<MTLBuffer> p[6] = {xp, yp, ap, bp, fp, gp};
                    s[sl] = p[sl];
                    CHECK(bm_gpu_ot_sinkhorn_f32(
                              rej[ri], n, m, d, (__bridge void *)s[0],
                              (__bridge void *)s[1], (__bridge void *)s[2],
                              (__bridge void *)s[3], (__bridge void *)s[4],
                              (__bridge void *)s[5], &sp, NULL) == BM_ERR_ARG,
                          "priv rej flash ri=%d sl=%d", ri, sl);
                }
                // Dense Sinkhorn: 6 slots (incl. optional p_buf!)
                for (int sl = 0; sl < 6; sl++) {
                    id<MTLBuffer> s[6] = {cb, ab, bb, fb, gb, pb};
                    id<MTLBuffer> p[6] = {cp, ap, bp, fp, gp, pp};
                    s[sl] = p[sl];
                    CHECK(bm_gpu_ot_sinkhorn_dense_f32(
                              rej[ri], n, m, (__bridge void *)s[0],
                              (__bridge void *)s[1], (__bridge void *)s[2],
                              (__bridge void *)s[3], (__bridge void *)s[4],
                              (__bridge void *)s[5], &sp, NULL) == BM_ERR_ARG,
                          "priv rej dense ri=%d sl=%d", ri, sl);
                }
                // Barycentric: 8 slots
                for (int sl = 0; sl < 8; sl++) {
                    id<MTLBuffer> s[8] = {xb, yb, ab, bb, fb, gb, vb, tb};
                    id<MTLBuffer> p[8] = {xp, yp, ap, bp, fp, gp, vp, tp};
                    s[sl] = p[sl];
                    CHECK(bm_gpu_ot_barycentric_map_f32(
                              rej[ri], n, m, d, k, (__bridge void *)s[0],
                              (__bridge void *)s[1], (__bridge void *)s[2],
                              (__bridge void *)s[3], (__bridge void *)s[4],
                              (__bridge void *)s[5], (__bridge void *)s[6],
                              (__bridge void *)s[7], &bp_p, NULL) == BM_ERR_ARG,
                          "priv rej bary ri=%d sl=%d", ri, sl);
                }
                // Sliced Wasserstein: 6 slots (incl. a, b, theta, proj!)
                for (int sl = 0; sl < 6; sl++) {
                    id<MTLBuffer> s[6] = {xb, yb, ab, bb, thb, prb};
                    id<MTLBuffer> p[6] = {xp, yp, ap, bp, thp, prp};
                    s[sl] = p[sl];
                    double d_tmp = 0.0;
                    CHECK(bm_gpu_ot_sliced_wasserstein_f32(
                              rej[ri], n, m, d, L, (__bridge void *)s[0],
                              (__bridge void *)s[1], (__bridge void *)s[2],
                              (__bridge void *)s[3], (__bridge void *)s[4],
                              (__bridge void *)s[5], &d_tmp, &swp, NULL) ==
                              BM_ERR_ARG,
                          "priv rej sw ri=%d sl=%d", ri, sl);
                }
                // Auction: 2 slots
                for (int sl = 0; sl < 2; sl++) {
                    id<MTLBuffer> s[2] = {cb, asgb};
                    id<MTLBuffer> p[2] = {cp, asgp};
                    s[sl] = p[sl];
                    CHECK(bm_gpu_ot_auction_f32(rej[ri], n,
                                                (__bridge void *)s[0],
                                                (__bridge void *)s[1], NULL,
                                                NULL) == BM_ERR_ARG,
                          "priv rej auc ri=%d sl=%d", ri, sl);
                }
            }
        }

        // 2. ALL-PRIVATE execution succeeds under BM_OT_GPU AND BM_OT_AUTO (including n == 1!)
        bm_gpu_ot *ok_eng[2] = {eng_gpu, eng_auto};
        for (int oi = 0; oi < 2; oi++) {
            bm_ot_sinkhorn_info ski = {0};
            CHECK(bm_gpu_ot_sinkhorn_f32(
                      ok_eng[oi], n, m, d, (__bridge void *)xp,
                      (__bridge void *)yp, (__bridge void *)ap,
                      (__bridge void *)bp, (__bridge void *)fp,
                      (__bridge void *)gp, &sp, &ski) == BM_OK,
                  "all-priv flash n=%u oi=%d", n, oi);
            CHECK(isfinite(ski.transport_cost), "all-priv flash tc finite");

            CHECK(bm_gpu_ot_sinkhorn_dense_f32(
                      ok_eng[oi], n, m, (__bridge void *)cp,
                      (__bridge void *)ap, (__bridge void *)bp,
                      (__bridge void *)fp, (__bridge void *)gp,
                      (__bridge void *)pp, &sp, &ski) == BM_OK,
                  "all-priv dense n=%u oi=%d", n, oi);

            CHECK(bm_gpu_ot_barycentric_map_f32(
                      ok_eng[oi], n, m, d, k, (__bridge void *)xp,
                      (__bridge void *)yp, (__bridge void *)ap,
                      (__bridge void *)bp, (__bridge void *)fp,
                      (__bridge void *)gp, (__bridge void *)vp,
                      (__bridge void *)tp, &bp_p, NULL) == BM_OK,
                  "all-priv bary n=%u oi=%d", n, oi);
            float *t_chk = (float *)malloc((size_t)n * k * 4u);
            read_private(dev, q, tp, 0u, t_chk, (size_t)n * k * 4u);
            for (uint32_t i = 0u; i < n * k; i++)
                CHECK(isfinite(t_chk[i]), "all-priv bary finite");
            free(t_chk);

            double sw_d = -1.0;
            CHECK(bm_gpu_ot_sliced_wasserstein_f32(
                      ok_eng[oi], n, m, d, L, (__bridge void *)xp,
                      (__bridge void *)yp, (__bridge void *)ap,
                      (__bridge void *)bp, (__bridge void *)thp,
                      (__bridge void *)prp, &sw_d, &swp, NULL) == BM_OK,
                  "all-priv sw n=%u oi=%d", n, oi);
            CHECK(isfinite(sw_d) && sw_d >= 0.0, "all-priv sw finite");

            bm_ot_auction_info ai = {0};
            CHECK(bm_gpu_ot_auction_f32(ok_eng[oi], n, (__bridge void *)cp,
                                        (__bridge void *)asgp, NULL, &ai) ==
                      BM_OK,
                  "all-priv auction n=%u oi=%d", n, oi);
            uint32_t *a_chk = (uint32_t *)malloc((size_t)n * 4u);
            read_private(dev, q, asgp, 0u, a_chk, (size_t)n * 4u);
            CHECK(verify_bijection(a_chk, n), "all-priv auction bijection n=%u",
                  n);
            free(a_chk);
        }

        // 3. ALL-PRIVATE composable _encode APIs (including n == 1!)
        id<MTLCommandBuffer> ecb = [q commandBuffer];
        CHECK(bm_gpu_ot_sinkhorn_encode(
                  eng_gpu, (__bridge void *)ecb, n, m, d, (__bridge void *)xp,
                  0u, (__bridge void *)yp, 0u, (__bridge void *)ap, 0u,
                  (__bridge void *)bp, 0u, (__bridge void *)fp, 0u,
                  (__bridge void *)gp, 0u, NULL, 0u, &sp) == BM_OK,
              "priv enc flash n=%u", n);
        CHECK(bm_gpu_ot_barycentric_map_encode(
                  eng_gpu, (__bridge void *)ecb, n, m, d, k,
                  (__bridge void *)xp, 0u, (__bridge void *)yp, 0u,
                  (__bridge void *)ap, 0u, (__bridge void *)bp, 0u,
                  (__bridge void *)fp, 0u, (__bridge void *)gp, 0u,
                  (__bridge void *)vp, 0u, (__bridge void *)tp, 0u, &bp_p) ==
                  BM_OK,
              "priv enc bary n=%u", n);
        CHECK(bm_gpu_ot_sinkhorn_dense_encode(
                  eng_gpu, (__bridge void *)ecb, n, m, (__bridge void *)cp, 0u,
                  (__bridge void *)ap, 0u, (__bridge void *)bp, 0u,
                  (__bridge void *)fp, 0u, (__bridge void *)gp, 0u,
                  (__bridge void *)pp, 0u, NULL, 0u, &sp) == BM_OK,
              "priv enc dense n=%u", n);
        CHECK(bm_gpu_ot_sliced_wasserstein_encode(
                  eng_gpu, (__bridge void *)ecb, n, m, d, L,
                  (__bridge void *)xp, 0u, (__bridge void *)yp, 0u,
                  (__bridge void *)ap, 0u, (__bridge void *)bp, 0u,
                  (__bridge void *)thp, 0u, (__bridge void *)prp, 0u,
                  (__bridge void *)distp, 0u, &swp) == BM_OK,
              "priv enc sw n=%u", n);
        CHECK(bm_gpu_ot_auction_encode(eng_gpu, (__bridge void *)ecb, n,
                                       (__bridge void *)cp, 0u,
                                       (__bridge void *)asgp, 0u, NULL, 0u,
                                       NULL) == BM_OK,
              "priv enc auction n=%u", n);
        [ecb commit];
        [ecb waitUntilCompleted];
        CHECK(ecb.status == MTLCommandBufferStatusCompleted,
              "priv enc CB completed n=%u", n);

        // 4. Private-buffer invalid weight rejection (simplex + negative weight)
        if (sz == 0) {
            float *bad_neg = (float *)malloc((size_t)n * 4u);
            float *bad_ns = (float *)malloc((size_t)n * 4u);
            for (uint32_t i = 0u; i < n; i++) {
                bad_neg[i] = (i == 0u) ? -0.1f : (1.1f / (float)(n - 1u));
                bad_ns[i] = 0.01f; // sums to 0.37 != 1.0
            }
            id<MTLBuffer> ap_neg =
                make_private_copy(dev, q, bad_neg, (size_t)n * 4u);
            id<MTLBuffer> ap_ns =
                make_private_copy(dev, q, bad_ns, (size_t)n * 4u);
            CHECK(bm_gpu_ot_barycentric_map_f32(
                      eng_gpu, n, m, d, k, (__bridge void *)xp,
                      (__bridge void *)yp, (__bridge void *)ap_neg,
                      (__bridge void *)bp, (__bridge void *)fp,
                      (__bridge void *)gp, (__bridge void *)vp,
                      (__bridge void *)tp, &bp_p, NULL) == BM_ERR_ARG,
                  "priv bary negative weight rejected");
            CHECK(bm_gpu_ot_sinkhorn_f32(
                      eng_gpu, n, m, d, (__bridge void *)xp,
                      (__bridge void *)yp, (__bridge void *)ap_ns,
                      (__bridge void *)bp, (__bridge void *)fp,
                      (__bridge void *)gp, &sp, NULL) == BM_ERR_ARG,
                  "priv flash non-simplex rejected");
            CHECK(bm_gpu_ot_sinkhorn_dense_f32(
                      eng_gpu, n, m, (__bridge void *)cp,
                      (__bridge void *)ap_ns, (__bridge void *)bp,
                      (__bridge void *)fp, (__bridge void *)gp, NULL, &sp,
                      NULL) == BM_ERR_ARG,
                  "priv dense non-simplex rejected");
            free(bad_neg);
            free(bad_ns);
        }
        (void)distb;
    }

    bm_gpu_ot_free(eng_gpu);
    bm_gpu_ot_free(eng_cpu);
    bm_gpu_ot_free(eng_het);
    bm_gpu_ot_free(eng_auto);
}

typedef struct hw_stress_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_ot *eng_gpu;
    bm_gpu_ot *eng_het;
    uint32_t tid;
    int fails;
} hw_stress_arg;

static void *hw_stress_worker(void *arg)
{
    hw_stress_arg *a = (hw_stress_arg *)arg;
    @autoreleasepool {
        uint64_t st = 0x77770000ull + a->tid * 131ull;
        const uint32_t n = 64u, m = 64u, d = 16u, k = 8u, L = 32u;
        id<MTLBuffer> xb = make_shared(a->dev, (size_t)n * d * 4u);
        id<MTLBuffer> yb = make_shared(a->dev, (size_t)m * d * 4u);
        id<MTLBuffer> ab = make_shared(a->dev, (size_t)n * 4u);
        id<MTLBuffer> bb = make_shared(a->dev, (size_t)m * 4u);
        id<MTLBuffer> fb = make_shared(a->dev, (size_t)n * 4u);
        id<MTLBuffer> gb = make_shared(a->dev, (size_t)m * 4u);
        id<MTLBuffer> vb = make_shared(a->dev, (size_t)m * k * 4u);
        id<MTLBuffer> tb = make_shared(a->dev, (size_t)n * k * 4u);
        id<MTLBuffer> cb = make_shared(a->dev, (size_t)n * n * 4u);
        id<MTLBuffer> asgb = make_shared(a->dev, (size_t)n * 4u);
        id<MTLBuffer> distb = make_shared(a->dev, 4u);

        fill_points((float *)xb.contents, n, d, &st, 0.0f);
        fill_points((float *)yb.contents, m, d, &st, 0.25f);
        fill_simplex((float *)ab.contents, n, &st, 1.0);
        fill_simplex((float *)bb.contents, m, &st, 1.0);
        fill_points((float *)vb.contents, m, k, &st, 0.0f);
        for (uint32_t i = 0u; i < n * n; i++)
            ((float *)cb.contents)[i] = rand_u01(&st);

        bm_ot_sinkhorn_params sp = {.eps = 0.5f, .max_iters = 15u, .threads = 2u};
        bm_ot_bary_params bp = {.eps = 0.5f, .threads = 2u};
        bm_ot_sw_params swp = {.p = 2u, .seed = 200ull + a->tid, .threads = 2u};

        for (int rep = 0; rep < 3; rep++) {
            bm_gpu_ot *eng = (rep & 1) ? a->eng_het : a->eng_gpu;
            if (bm_gpu_ot_sinkhorn_f32(
                    eng, n, m, d, (__bridge void *)xb, (__bridge void *)yb,
                    (__bridge void *)ab, (__bridge void *)bb,
                    (__bridge void *)fb, (__bridge void *)gb, &sp, NULL) !=
                BM_OK)
                a->fails++;
            if (bm_gpu_ot_barycentric_map_f32(
                    eng, n, m, d, k, (__bridge void *)xb, (__bridge void *)yb,
                    (__bridge void *)ab, (__bridge void *)bb,
                    (__bridge void *)fb, (__bridge void *)gb,
                    (__bridge void *)vb, (__bridge void *)tb, &bp, NULL) !=
                BM_OK)
                a->fails++;
            double d_val = 0.0;
            if (bm_gpu_ot_sliced_wasserstein_f32(
                    eng, n, m, d, L, (__bridge void *)xb, (__bridge void *)yb,
                    NULL, NULL, NULL, NULL, &d_val, &swp, NULL) != BM_OK)
                a->fails++;
            if (bm_gpu_ot_auction_f32(a->eng_gpu, n, (__bridge void *)cb,
                                      (__bridge void *)asgb, NULL, NULL) !=
                    BM_OK ||
                !verify_bijection((const uint32_t *)asgb.contents, n))
                a->fails++;

            // Also stress concurrent composable _encode scratch pool!
            id<MTLCommandBuffer> ecb = [a->q commandBuffer];
            if (bm_gpu_ot_sliced_wasserstein_encode(
                    a->eng_gpu, (__bridge void *)ecb, n, m, d, L,
                    (__bridge void *)xb, 0u, (__bridge void *)yb, 0u, NULL, 0u,
                    NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)distb, 0u,
                    &swp) != BM_OK)
                a->fails++;
            [ecb commit];
            [ecb waitUntilCompleted];
            if (ecb.status != MTLCommandBufferStatusCompleted) a->fails++;
        }
    }
    return NULL;
}

static void test_hw_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ot *eng_gpu = NULL, *eng_het = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_ot_create((__bridge void *)dev, (__bridge void *)q, BM_OT_GPU,
                           &eng_gpu, msg, sizeof msg) == BM_OK,
          "create stress gpu: %s", msg);
    CHECK(bm_gpu_ot_create((__bridge void *)dev, (__bridge void *)q,
                           BM_OT_HETERO, &eng_het, msg, sizeof msg) == BM_OK,
          "create stress het: %s", msg);
    if (!eng_gpu || !eng_het) return;

    pthread_t th[4];
    hw_stress_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].dev = dev;
        args[i].q = q;
        args[i].eng_gpu = eng_gpu;
        args[i].eng_het = eng_het;
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, hw_stress_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "hw stress thread %u fails=%d", i,
              args[i].fails);
    }

    bm_gpu_ot_free(eng_gpu);
    bm_gpu_ot_free(eng_het);
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        test_validation();
        test_cpu_sinkhorn();
        test_cpu_barycentric();
        test_cpu_sliced_w();
        test_cpu_auction();
        test_cpu_concurrency();
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (q == nil) {
                fprintf(stderr, "failed to create Metal queue\n");
                return 1;
            }
            test_hw_parity(dev, q);
            test_hw_hetero_extreme(dev, q);
            test_hw_encode_canaries(dev, q);
            test_hw_private_matrix(dev, q);
            test_hw_concurrency(dev, q);
        }
    }

    if (g_fails != 0) {
        fprintf(stderr, "test_ot (%s): %d failure(s)\n",
                run_hw ? "hw" : "cpu", g_fails);
        return 1;
    }
    printf("test_ot (%s): PASS\n", run_hw ? "hw" : "cpu");
    return 0;
}
