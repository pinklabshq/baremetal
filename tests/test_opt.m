// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK 1
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/opt.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define CHECK_MSG(cond, fmt, ...)                                              \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: " fmt "\n", __FILE__,        \
                    __LINE__, __VA_ARGS__);                                    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t rng_next(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double rng_u01(uint64_t *s)
{
    return (double)(rng_next(s) >> 11) * 0x1.0p-53;
}

static double rng_sym(uint64_t *s)
{
    return 2.0 * rng_u01(s) - 1.0;
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Verification Helpers (KKT, Kalman/RTS, PSD, L-BFGS-B)
// ---------------------------------------------------------------------------

typedef struct qp_kkt_metrics {
    double primal_res;
    double dual_res;
    double comp_res;
} qp_kkt_metrics;

static qp_kkt_metrics eval_qp_kkt_d(uint32_t n, uint32_t m, const double *P,
                                    const double *q, const double *A,
                                    const double *l, const double *u,
                                    const double *lb, const double *ub,
                                    const double *x, const double *y)
{
    qp_kkt_metrics km = {0.0, 0.0, 0.0};
    double *aty = (double *)calloc(n, sizeof(double));
    double p_scale = 1.0, d_scale = 1.0;
    for (uint32_t i = 0u; i < m; i++) {
        double ax = 0.0;
        for (uint32_t j = 0u; j < n; j++) ax += A[(size_t)i * n + j] * x[j];
        if (fabs(ax) > p_scale) p_scale = fabs(ax);
        double viol = 0.0;
        if (isfinite(l[i]) && l[i] - ax > viol) viol = l[i] - ax;
        if (isfinite(u[i]) && ax - u[i] > viol) viol = ax - u[i];
        if (viol > km.primal_res) km.primal_res = viol;
        if (y != NULL) {
            double yi = y[i];
            for (uint32_t j = 0u; j < n; j++) aty[j] += yi * A[(size_t)i * n + j];
            double comp = 0.0;
            if (yi > 0.0 && isfinite(u[i])) comp = fabs(yi * (ax - u[i]));
            else if (yi < 0.0 && isfinite(l[i])) comp = fabs(yi * (l[i] - ax));
            if (comp > km.comp_res) km.comp_res = comp;
        }
    }
    for (uint32_t j = 0u; j < n; j++) {
        double xj = x[j];
        if (fabs(xj) > p_scale) p_scale = fabs(xj);
        double lo = lb != NULL ? lb[j] : -INFINITY;
        double hi = ub != NULL ? ub[j] : INFINITY;
        double viol = 0.0;
        if (isfinite(lo) && lo - xj > viol) viol = lo - xj;
        if (isfinite(hi) && xj - hi > viol) viol = xj - hi;
        if (viol > km.primal_res) km.primal_res = viol;
    }
    for (uint32_t i = 0u; i < n; i++) {
        double px = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            px += 0.5 * (P[(size_t)i * n + j] + P[(size_t)j * n + i]) * x[j];
        }
        double g = px + q[i] + aty[i];
        double sc = fabs(px);
        if (fabs(q[i]) > sc) sc = fabs(q[i]);
        if (fabs(aty[i]) > sc) sc = fabs(aty[i]);
        if (sc > d_scale) d_scale = sc;
        // Account for implicit box dual yb_i:
        // at lower bound x_i == lb_i: g + yb_i = 0 with yb_i <= 0 => g >= 0
        // at upper bound x_i == ub_i: g + yb_i = 0 with yb_i >= 0 => g <= 0
        double lo = lb != NULL ? lb[i] : -INFINITY;
        double hi = ub != NULL ? ub[i] : INFINITY;
        double dr = fabs(g);
        double b_tol = 1e-3 * p_scale + 1e-4;
        if (isfinite(lo) && x[i] <= lo + b_tol && g > 0.0) dr = 0.0;
        if (isfinite(hi) && x[i] >= hi - b_tol && g < 0.0) dr = 0.0;
        if (dr > km.dual_res) km.dual_res = dr;
    }
    km.primal_res /= p_scale;
    km.dual_res /= d_scale;
    km.comp_res /= (p_scale * d_scale);
    free(aty);
    return km;
}

static qp_kkt_metrics eval_qp_kkt_f(uint32_t n, uint32_t m, const float *P,
                                    const float *q, const float *A,
                                    const float *l, const float *u,
                                    const float *lb, const float *ub,
                                    const float *x, const float *y)
{
    double *Pd = (double *)malloc((size_t)n * n * sizeof(double));
    double *qd = (double *)malloc(n * sizeof(double));
    double *Ad = m > 0u ? (double *)malloc((size_t)m * n * sizeof(double)) : NULL;
    double *ld = m > 0u ? (double *)malloc(m * sizeof(double)) : NULL;
    double *ud = m > 0u ? (double *)malloc(m * sizeof(double)) : NULL;
    double *lbd = lb != NULL ? (double *)malloc(n * sizeof(double)) : NULL;
    double *ubd = ub != NULL ? (double *)malloc(n * sizeof(double)) : NULL;
    double *xd = (double *)malloc(n * sizeof(double));
    double *yd = (y != NULL && m > 0u) ? (double *)malloc(m * sizeof(double)) : NULL;
    for (size_t i = 0u; i < (size_t)n * n; i++) Pd[i] = (double)P[i];
    for (uint32_t i = 0u; i < n; i++) {
        qd[i] = (double)q[i];
        xd[i] = (double)x[i];
        if (lbd) lbd[i] = (double)lb[i];
        if (ubd) ubd[i] = (double)ub[i];
    }
    for (size_t i = 0u; i < (size_t)m * n; i++) Ad[i] = (double)A[i];
    for (uint32_t i = 0u; i < m; i++) {
        ld[i] = (double)l[i];
        ud[i] = (double)u[i];
        if (yd) yd[i] = (double)y[i];
    }
    qp_kkt_metrics km = eval_qp_kkt_d(n, m, Pd, qd, Ad, ld, ud, lbd, ubd, xd, yd);
    free(Pd); free(qd); free(Ad); free(ld); free(ud);
    free(lbd); free(ubd); free(xd); free(yd);
    return km;
}

static void make_random_qp_d(uint64_t *seed, uint32_t n, uint32_t m, int psd_only,
                             double *P, double *q, double *A, double *l,
                             double *u, double *lb, double *ub)
{
    double *B = (double *)malloc((size_t)n * n * sizeof(double));
    uint32_t rank = psd_only ? (n > 2u ? n - 2u : 1u) : n;
    for (uint32_t i = 0u; i < n * n; i++) B[i] = 0.0;
    for (uint32_t r = 0u; r < rank; r++) {
        for (uint32_t j = 0u; j < n; j++) {
            B[(size_t)r * n + j] = rng_sym(seed) / sqrt((double)n);
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            double s = 0.0;
            for (uint32_t r = 0u; r < rank; r++) {
                s += B[(size_t)r * n + i] * B[(size_t)r * n + j];
            }
            if (!psd_only && i == j) s += 0.5;
            P[(size_t)i * n + j] = s;
        }
        q[i] = rng_sym(seed);
    }
    free(B);
    // Generate feasible interior reference point x_feas to guarantee non-empty polytope!
    double *xf = (double *)malloc(n * sizeof(double));
    for (uint32_t j = 0u; j < n; j++) {
        xf[j] = 0.3 * rng_sym(seed);
        if (lb != NULL) lb[j] = xf[j] - (0.1 + 0.5 * rng_u01(seed));
        if (ub != NULL) ub[j] = xf[j] + (0.1 + 0.5 * rng_u01(seed));
    }
    for (uint32_t i = 0u; i < m; i++) {
        double ax = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            double aij = rng_sym(seed) / sqrt((double)n);
            A[(size_t)i * n + j] = aij;
            ax += aij * xf[j];
        }
        if (i % 7u == 0u && i > 0u) {
            // Equality constraint
            l[i] = ax;
            u[i] = ax;
        } else if (i % 5u == 0u) {
            // One-sided upper bound
            l[i] = -INFINITY;
            u[i] = ax + 0.05 + 0.3 * rng_u01(seed);
        } else if (i % 5u == 1u) {
            // One-sided lower bound
            l[i] = ax - (0.05 + 0.3 * rng_u01(seed));
            u[i] = INFINITY;
        } else {
            l[i] = ax - (0.05 + 0.4 * rng_u01(seed));
            u[i] = ax + (0.05 + 0.4 * rng_u01(seed));
        }
    }
    free(xf);
}

// Independent pure-double Cholesky + SPD check (returns 1 if sym & SPD with shift)
static int ref_chol_d(double *A, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < i; j++) {
            double s = A[i * n + j];
            for (size_t k = 0u; k < j; k++) s -= A[i * n + k] * A[j * n + k];
            A[i * n + j] = s / A[j * n + j];
        }
        double d = A[i * n + i];
        for (size_t k = 0u; k < i; k++) d -= A[i * n + k] * A[i * n + k];
        if (!(d > 0.0) || !isfinite(d)) return 0;
        A[i * n + i] = sqrt(d);
    }
    return 1;
}

static void ref_chol_solve_d(const double *L, size_t n, double *b)
{
    for (size_t i = 0u; i < n; i++) {
        double s = b[i];
        for (size_t j = 0u; j < i; j++) s -= L[i * n + j] * b[j];
        b[i] = s / L[i * n + i];
    }
    for (size_t ii = n; ii > 0u; ii--) {
        size_t i = ii - 1u;
        double s = b[i];
        for (size_t j = i + 1u; j < n; j++) s -= L[j * n + i] * b[j];
        b[i] = s / L[i * n + i];
    }
}

static int check_sym_psd_d(const double *P, size_t n, double sym_tol,
                           double eig_tol)
{
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = i + 1u; j < n; j++) {
            if (fabs(P[i * n + j] - P[j * n + i]) > sym_tol) return 0;
        }
    }
    double *M = (double *)malloc(n * n * sizeof(double));
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            M[i * n + j] = 0.5 * (P[i * n + j] + P[j * n + i]) +
                           (i == j ? eig_tol : 0.0);
        }
    }
    int ok = ref_chol_d(M, n);
    free(M);
    return ok;
}

// Independent pure-double textbook Joseph-form Kalman Filter & RTS Smoother reference
static void ref_kalman_d(size_t n, size_t m, size_t p, size_t T, int joseph,
                         int do_smooth, const double *F, const double *G,
                         const double *H, const double *Q, const double *R,
                         const double *x0, const double *P0, const double *Y,
                         const double *U, double *x_out, double *P_all_out,
                         double *ll_out)
{
    size_t nn = n * n, nm = n * m, mm = m * m;
    double *P = (double *)malloc(nn * sizeof(double));
    double *T1 = (double *)malloc(nn * sizeof(double));
    double *T2 = (double *)malloc(nn * sizeof(double));
    double *A = (double *)malloc(nn * sizeof(double));
    double *PHt = (double *)malloc(nm * sizeof(double));
    double *K = (double *)malloc(nm * sizeof(double));
    double *KR = (double *)malloc(nm * sizeof(double));
    double *S = (double *)malloc(mm * sizeof(double));
    double *x = (double *)malloc(n * sizeof(double));
    double *xp = (double *)malloc(n * sizeof(double));
    double *nu = (double *)malloc(m * sizeof(double));
    double *w = (double *)malloc(m * sizeof(double));
    memcpy(x, x0, n * sizeof(double));
    memcpy(P, P0, nn * sizeof(double));
    double ll = 0.0;
    const double ln2pi = log(2.0 * 3.14159265358979323846264338327950288);

    for (size_t t = 0u; t < T; t++) {
        for (size_t i = 0u; i < n; i++) {
            double s = 0.0;
            for (size_t j = 0u; j < n; j++) s += F[i * n + j] * x[j];
            for (size_t j = 0u; j < p; j++) s += G[i * p + j] * U[t * p + j];
            xp[i] = s;
        }
        for (size_t i = 0u; i < n; i++)
            for (size_t j = 0u; j < n; j++) {
                double s = 0.0;
                for (size_t k = 0u; k < n; k++) s += F[i * n + k] * P[k * n + j];
                T1[i * n + j] = s;
            }
        for (size_t i = 0u; i < n; i++)
            for (size_t j = 0u; j < n; j++) {
                double s = Q[i * n + j];
                for (size_t k = 0u; k < n; k++) s += T1[i * n + k] * F[j * n + k];
                P[i * n + j] = s;
            }
        for (size_t i = 0u; i < n; i++)
            for (size_t j = i + 1u; j < n; j++) {
                double s = 0.5 * (P[i * n + j] + P[j * n + i]);
                P[i * n + j] = P[j * n + i] = s;
            }
        for (size_t i = 0u; i < m; i++) {
            double s = 0.0;
            for (size_t j = 0u; j < n; j++) s += H[i * n + j] * xp[j];
            nu[i] = Y[t * m + i] - s;
        }
        for (size_t i = 0u; i < n; i++)
            for (size_t j = 0u; j < m; j++) {
                double s = 0.0;
                for (size_t k = 0u; k < n; k++) s += P[i * n + k] * H[j * n + k];
                PHt[i * m + j] = s;
            }
        for (size_t i = 0u; i < m; i++)
            for (size_t j = 0u; j < m; j++) {
                double s = R[i * m + j];
                for (size_t k = 0u; k < n; k++) s += H[i * n + k] * PHt[k * m + j];
                S[i * m + j] = s;
            }
        for (size_t i = 0u; i < m; i++)
            for (size_t j = i + 1u; j < m; j++) {
                double s = 0.5 * (S[i * m + j] + S[j * m + i]);
                S[i * m + j] = S[j * m + i] = s;
            }
        CHECK(ref_chol_d(S, m));
        double ld = 0.0, maha = 0.0;
        for (size_t i = 0u; i < m; i++) {
            double s = nu[i];
            for (size_t j = 0u; j < i; j++) s -= S[i * m + j] * w[j];
            w[i] = s / S[i * m + i];
            ld += log(S[i * m + i]);
            maha += w[i] * w[i];
        }
        ll += -0.5 * ((double)m * ln2pi + 2.0 * ld + maha);
        memcpy(K, PHt, nm * sizeof(double));
        for (size_t i = 0u; i < n; i++) ref_chol_solve_d(S, m, K + i * m);
        for (size_t i = 0u; i < n; i++) {
            double s = xp[i];
            for (size_t j = 0u; j < m; j++) s += K[i * m + j] * nu[j];
            x[i] = s;
        }
        for (size_t i = 0u; i < n; i++)
            for (size_t j = 0u; j < n; j++) {
                double s = 0.0;
                for (size_t k = 0u; k < m; k++) s += K[i * m + k] * H[k * n + j];
                A[i * n + j] = (i == j ? 1.0 : 0.0) - s;
            }
        for (size_t i = 0u; i < n; i++)
            for (size_t j = 0u; j < n; j++) {
                double s = 0.0;
                for (size_t k = 0u; k < n; k++) s += A[i * n + k] * P[k * n + j];
                T1[i * n + j] = s;
            }
        if (joseph) {
            for (size_t i = 0u; i < n; i++)
                for (size_t j = 0u; j < m; j++) {
                    double s = 0.0;
                    for (size_t k = 0u; k < m; k++) s += K[i * m + k] * R[k * m + j];
                    KR[i * m + j] = s;
                }
            for (size_t i = 0u; i < n; i++)
                for (size_t j = 0u; j < n; j++) {
                    double s = 0.0;
                    for (size_t k = 0u; k < n; k++) s += T1[i * n + k] * A[j * n + k];
                    for (size_t k = 0u; k < m; k++) s += KR[i * m + k] * K[j * m + k];
                    T2[i * n + j] = s;
                }
        } else {
            memcpy(T2, T1, nn * sizeof(double));
        }
        for (size_t i = 0u; i < n; i++)
            for (size_t j = 0u; j < n; j++)
                P[i * n + j] = 0.5 * (T2[i * n + j] + T2[j * n + i]);
        memcpy(x_out + t * n, x, n * sizeof(double));
        memcpy(P_all_out + t * nn, P, nn * sizeof(double));
    }
    *ll_out = ll;

    if (do_smooth && T > 1u) {
        for (size_t step = T - 1u; step > 0u; step--) {
            size_t t = step - 1u;
            const double *xf = x_out + t * n;
            const double *Pf = P_all_out + t * nn;
            for (size_t i = 0u; i < n; i++) {
                double s = 0.0;
                for (size_t j = 0u; j < n; j++) s += F[i * n + j] * xf[j];
                for (size_t j = 0u; j < p; j++) s += G[i * p + j] * U[(t + 1u) * p + j];
                xp[i] = x[i] - s;
            }
            for (size_t i = 0u; i < n; i++)
                for (size_t j = 0u; j < n; j++) {
                    double s = 0.0;
                    for (size_t k = 0u; k < n; k++) s += F[i * n + k] * Pf[k * n + j];
                    T1[i * n + j] = s;
                }
            for (size_t i = 0u; i < n; i++)
                for (size_t j = 0u; j < n; j++) {
                    double s = Q[i * n + j];
                    for (size_t k = 0u; k < n; k++) s += T1[i * n + k] * F[j * n + k];
                    T2[i * n + j] = s;
                }
            for (size_t i = 0u; i < n; i++)
                for (size_t j = 0u; j < n; j++) {
                    double sym = 0.5 * (T2[i * n + j] + T2[j * n + i]);
                    A[i * n + j] = sym;
                    P[i * n + j] -= sym;
                }
            CHECK(ref_chol_d(A, n));
            for (size_t i = 0u; i < n; i++) {
                for (size_t j = 0u; j < n; j++) T2[i * n + j] = T1[j * n + i];
                ref_chol_solve_d(A, n, T2 + i * n);
            }
            for (size_t i = 0u; i < n; i++) {
                double s = xf[i];
                for (size_t j = 0u; j < n; j++) s += T2[i * n + j] * xp[j];
                x[i] = s;
            }
            memcpy(x_out + t * n, x, n * sizeof(double));
            for (size_t i = 0u; i < n; i++)
                for (size_t j = 0u; j < n; j++) {
                    double s = 0.0;
                    for (size_t k = 0u; k < n; k++) s += T2[i * n + k] * P[k * n + j];
                    T1[i * n + j] = s;
                }
            for (size_t i = 0u; i < n; i++)
                for (size_t j = 0u; j < n; j++) {
                    double s = Pf[i * n + j];
                    for (size_t k = 0u; k < n; k++) s += T1[i * n + k] * T2[j * n + k];
                    A[i * n + j] = s;
                }
            for (size_t i = 0u; i < n; i++)
                for (size_t j = 0u; j < n; j++)
                    P[i * n + j] = 0.5 * (A[i * n + j] + A[j * n + i]);
            memcpy(P_all_out + t * nn, P, nn * sizeof(double));
        }
    }
    free(P); free(T1); free(T2); free(A); free(PHt); free(K);
    free(KR); free(S); free(x); free(xp); free(nu); free(w);
}

static double eval_nnls_kkt_d(size_t m, size_t n, size_t K, const double *A,
                              const double *B, const double *X)
{
    double worst = 0.0;
    double *r = (double *)malloc(m * sizeof(double));
    for (size_t col = 0u; col < K; col++) {
        double c_inf = 1.0, x_inf = 1.0;
        for (size_t i = 0u; i < m; i++) {
            double ax = 0.0;
            for (size_t j = 0u; j < n; j++) ax += A[i * n + j] * X[j * K + col];
            r[i] = ax - B[i * K + col];
        }
        for (size_t j = 0u; j < n; j++) {
            double xj = X[j * K + col];
            if (fabs(xj) > x_inf) x_inf = fabs(xj);
            double cj = 0.0;
            for (size_t i = 0u; i < m; i++) cj += A[i * n + j] * B[i * K + col];
            if (fabs(cj) > c_inf) c_inf = fabs(cj);
        }
        for (size_t j = 0u; j < n; j++) {
            double xj = X[j * K + col];
            double gj = 0.0;
            for (size_t i = 0u; i < m; i++) gj += A[i * n + j] * r[i];
            double pv = xj < 0.0 ? -xj : 0.0;
            double dv = gj < 0.0 ? (-gj / c_inf) : 0.0;
            double cv = fabs(xj * gj) / (c_inf * x_inf);
            if (pv > worst) worst = pv;
            if (dv > worst) worst = dv;
            if (cv > worst) worst = cv;
        }
    }
    free(r);
    return worst;
}

static double eval_lbfgsb_pg_d(const bm_opt_lbfgsb_desc *d, const double *X,
                               const double *y, const double *lb,
                               const double *ub, const double *x, double *f_out)
{
    uint32_t D = d->dim;
    double *g = (double *)calloc(D, sizeof(double));
    double f = 0.0, l2 = d->l2_reg, delta = d->delta > 0.0 ? d->delta : 1.0;
    if (d->objective == BM_OPT_OBJ_ROSENBROCK) {
        for (uint32_t j = 0u; j + 1u < D; j++) {
            double t1 = x[j + 1u] - x[j] * x[j], t2 = 1.0 - x[j];
            f += 100.0 * t1 * t1 + t2 * t2;
            g[j] += -400.0 * x[j] * t1 - 2.0 * t2;
            g[j + 1u] += 200.0 * t1;
        }
    } else if (d->objective == BM_OPT_OBJ_QUADRATIC) {
        for (uint32_t i = 0u; i < D; i++) {
            double qx = 0.0;
            for (uint32_t j = 0u; j < D; j++) qx += X[(size_t)i * D + j] * x[j];
            f += 0.5 * x[i] * qx + y[i] * x[i] + 0.5 * l2 * x[i] * x[i];
            g[i] = qx + y[i] + l2 * x[i];
        }
    } else {
        for (uint32_t i = 0u; i < d->n_samples; i++) {
            double z = 0.0;
            for (uint32_t j = 0u; j < D; j++) z += X[(size_t)i * D + j] * x[j];
            double yi = y[i], w = 0.0;
            if (d->objective == BM_OPT_OBJ_LOGISTIC) {
                double nm = -yi * z;
                f += nm > 0.0 ? (nm + log1p(exp(-nm))) : log1p(exp(nm));
                w = -yi * (nm >= 0.0 ? (1.0 / (1.0 + exp(-nm))) : (exp(nm) / (1.0 + exp(nm))));
            } else if (d->objective == BM_OPT_OBJ_HUBER) {
                double r = z - yi, ar = fabs(r);
                if (ar <= delta) { f += 0.5 * r * r; w = r; }
                else { f += delta * (ar - 0.5 * delta); w = r > 0.0 ? delta : -delta; }
            } else if (d->objective == BM_OPT_OBJ_RIDGE) {
                double r = z - yi;
                f += 0.5 * r * r; w = r;
            } else {
                double bm = delta * (1.0 - yi * z);
                f += (bm > 0.0 ? (bm + log1p(exp(-bm))) : log1p(exp(bm))) / delta;
                w = -yi * (bm >= 0.0 ? (1.0 / (1.0 + exp(-bm))) : (exp(bm) / (1.0 + exp(bm))));
            }
            for (uint32_t j = 0u; j < D; j++) g[j] += w * X[(size_t)i * D + j];
        }
        double inv = 1.0 / (double)d->n_samples;
        f *= inv;
        for (uint32_t j = 0u; j < D; j++) {
            f += 0.5 * l2 * x[j] * x[j];
            g[j] = g[j] * inv + l2 * x[j];
        }
    }
    double pg = 0.0;
    for (uint32_t j = 0u; j < D; j++) {
        double lo = lb != NULL ? lb[j] : -INFINITY;
        double hi = ub != NULL ? ub[j] : INFINITY;
        double c = x[j] - g[j];
        if (c < lo) c = lo;
        if (c > hi) c = hi;
        double v = fabs(x[j] - c);
        if (v > pg) pg = v;
    }
    if (f_out != NULL) *f_out = f;
    free(g);
    return pg;
}

// ---------------------------------------------------------------------------
// Non-HW CPU Standalone Suite: Validation, Exact KKT/Kalman/NNLS/L-BFGS-B, TSan
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    CHECK(bm_opt_qp_desc_check(NULL) == BM_ERR_ARG);
    bm_opt_qp_desc qd = {.batch = 1, .n = 4, .m = 2};
    CHECK(bm_opt_qp_desc_check(&qd) == BM_OK);
    qd.n = 0; CHECK(bm_opt_qp_desc_check(&qd) == BM_ERR_ARG);
    qd.n = BM_OPT_QP_MAX_DIM + 1u; CHECK(bm_opt_qp_desc_check(&qd) == BM_ERR_ARG);
    qd.n = 4; qd.alpha = 2.0; CHECK(bm_opt_qp_desc_check(&qd) == BM_ERR_ARG);
    qd.alpha = 1.6; qd.rho = -1.0; CHECK(bm_opt_qp_desc_check(&qd) == BM_ERR_ARG);
    qd.rho = 0.1; qd.sigma = NAN; CHECK(bm_opt_qp_desc_check(&qd) == BM_ERR_ARG);

    CHECK(bm_opt_kalman_desc_check(NULL) == BM_ERR_ARG);
    bm_opt_kalman_desc kd = {.batch = 2, .steps = 8, .state_dim = 4, .meas_dim = 2};
    CHECK(bm_opt_kalman_desc_check(&kd) == BM_OK);
    kd.state_dim = BM_OPT_KALMAN_MAX_STATE + 1u;
    CHECK(bm_opt_kalman_desc_check(&kd) == BM_ERR_ARG);
    kd.state_dim = 4; kd.meas_dim = BM_OPT_KALMAN_MAX_MEAS + 1u;
    CHECK(bm_opt_kalman_desc_check(&kd) == BM_ERR_ARG);
    kd.meas_dim = 2; kd.ctrl_dim = BM_OPT_KALMAN_MAX_CTRL + 1u;
    CHECK(bm_opt_kalman_desc_check(&kd) == BM_ERR_ARG);

    CHECK(bm_opt_nnls_desc_check(NULL) == BM_ERR_ARG);
    bm_opt_nnls_desc nd = {.m = 16, .n = 8, .k_rhs = 2};
    CHECK(bm_opt_nnls_desc_check(&nd) == BM_OK);
    nd.k_rhs = 0; CHECK(bm_opt_nnls_desc_check(&nd) == BM_ERR_ARG);
    nd.k_rhs = 2; nd.tol = -0.1; CHECK(bm_opt_nnls_desc_check(&nd) == BM_ERR_ARG);

    CHECK(bm_opt_lbfgsb_desc_check(NULL) == BM_ERR_ARG);
    bm_opt_lbfgsb_desc ld = {.objective = BM_OPT_OBJ_ROSENBROCK, .dim = 1};
    CHECK(bm_opt_lbfgsb_desc_check(&ld) == BM_ERR_ARG);
    ld.dim = 4; CHECK(bm_opt_lbfgsb_desc_check(&ld) == BM_OK);
    ld.objective = BM_OPT_OBJ_LOGISTIC; ld.n_samples = 0;
    CHECK(bm_opt_lbfgsb_desc_check(&ld) == BM_ERR_ARG);
    ld.n_samples = 16; ld.history = BM_OPT_LBFGSB_MAX_HISTORY + 1u;
    CHECK(bm_opt_lbfgsb_desc_check(&ld) == BM_ERR_ARG);

    // Thread range & bad bounds checks
    float P[4] = {2, 0, 0, 2}, q[2] = {1, -1}, A[2] = {1, 1}, l[1] = {2}, u[1] = {1}, x[2];
    bm_opt_qp_desc qbad = {.batch = 1, .n = 2, .m = 1};
    CHECK(bm_cpu_opt_qp_admm(&qbad, P, q, A, l, u, NULL, NULL, x, NULL, NULL,
                             BM_OPT_MAX_THREADS + 1u) == BM_ERR_RANGE);
    CHECK(bm_cpu_opt_qp_admm(&qbad, P, q, A, l, u, NULL, NULL, x, NULL, NULL, 0u) ==
          BM_ERR_ARG); // l > u
    CHECK(bm_cpu_opt_qp_admm(&qbad, P, q, A, u, l, NULL, NULL, q, NULL, NULL, 0u) ==
          BM_ERR_ARG); // aliasing x_out == q
    float lb2[2] = {-1, -1}, ub2[2] = {1, 1};
    CHECK(bm_cpu_opt_qp_admm(&qbad, P, q, A, u, l, lb2, ub2, x, lb2, NULL, 0u) ==
          BM_ERR_ARG); // aliasing y_out == lb
    double Pd[4] = {2, 0, 0, 2}, qd_v[2] = {1, -1}, Ad[2] = {1, 1},
           ld_v[1] = {1}, ud_v[1] = {2}, lbd[2] = {-1, -1}, ubd[2] = {1, 1}, xd[2];
    CHECK(bm_cpu_opt_qp_admm_f64(&qbad, Pd, qd_v, Ad, ld_v, ud_v, lbd, ubd, xd,
                                 ld_v, NULL, 0u) == BM_ERR_ARG); // aliasing y_out == l
    CHECK(bm_cpu_opt_qp_admm_f64(&qbad, Pd, qd_v, Ad, ld_v, ud_v, lbd, ubd, xd,
                                 lbd, NULL, 0u) == BM_ERR_ARG); // aliasing y_out == lb
}

static void test_cpu_qp(void)
{
    uint64_t seed = 0x105A01ull;
    // 1. Unconstrained SPD exact solve in FP64 & FP32
    {
        uint32_t n = 11u;
        double P[121], q[11], x[11];
        make_random_qp_d(&seed, n, 0u, 0, P, q, NULL, NULL, NULL, NULL, NULL);
        bm_opt_qp_desc d = {.batch = 1, .n = n, .m = 0};
        bm_opt_qp_info info = {0};
        CHECK(bm_cpu_opt_qp_admm_f64(&d, P, q, NULL, NULL, NULL, NULL, NULL, x,
                                     NULL, &info, 0u) == BM_OK);
        qp_kkt_metrics km = eval_qp_kkt_d(n, 0u, P, q, NULL, NULL, NULL, NULL, NULL, x, NULL);
        CHECK_MSG(km.dual_res < 1e-12, "unconstrained f64 dual_res=%.3e", km.dual_res);
    }

    // 2. Batched FP64 & FP32 with active/inactive/equality/one-sided + box + adaptive_rho
    const uint32_t shapes[][3] = {{5, 7, 11}, {13, 19, 33}, {4, 32, 64}};
    for (size_t s = 0u; s < 3u; s++) {
        uint32_t B = shapes[s][0], n = shapes[s][1], m = shapes[s][2];
        double *P = (double *)malloc((size_t)B * n * n * sizeof(double));
        double *q = (double *)malloc((size_t)B * n * sizeof(double));
        double *A = (double *)malloc((size_t)B * m * n * sizeof(double));
        double *l = (double *)malloc((size_t)B * m * sizeof(double));
        double *u = (double *)malloc((size_t)B * m * sizeof(double));
        double *lb = (double *)malloc((size_t)B * n * sizeof(double));
        double *ub = (double *)malloc((size_t)B * n * sizeof(double));
        double *xd = (double *)calloc((size_t)B * n, sizeof(double));
        double *yd = (double *)calloc((size_t)B * m, sizeof(double));
        for (uint32_t b = 0u; b < B; b++) {
            make_random_qp_d(&seed, n, m, (b == 0u && s == 0u) ? 1 : 0,
                             P + (size_t)b * n * n, q + (size_t)b * n,
                             A + (size_t)b * m * n, l + (size_t)b * m,
                             u + (size_t)b * m, lb + (size_t)b * n,
                             ub + (size_t)b * n);
        }
        bm_opt_qp_desc d64 = {.batch = B, .n = n, .m = m, .max_iters = 2000,
                              .check_interval = 25, .adaptive_rho = (s == 1u),
                              .eps_abs = 1e-8, .eps_rel = 1e-8};
        bm_opt_qp_info info64 = {0};
        CHECK(bm_cpu_opt_qp_admm_f64(&d64, P, q, A, l, u, lb, ub, xd, yd,
                                     &info64, 0u) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            qp_kkt_metrics km = eval_qp_kkt_d(
                n, m, P + (size_t)b * n * n, q + (size_t)b * n,
                A + (size_t)b * m * n, l + (size_t)b * m, u + (size_t)b * m,
                lb + (size_t)b * n, ub + (size_t)b * n, xd + (size_t)b * n,
                yd + (size_t)b * m);
            CHECK_MSG(km.primal_res < 1e-6 && km.dual_res < 1e-6 && km.comp_res < 1e-5,
                      "qp f64 s=%zu b=%u p=%.3e d=%.3e c=%.3e", s, b,
                      km.primal_res, km.dual_res, km.comp_res);
        }
        // FP32 check on same problems
        float *Pf = (float *)malloc((size_t)B * n * n * sizeof(float));
        float *qf = (float *)malloc((size_t)B * n * sizeof(float));
        float *Af = (float *)malloc((size_t)B * m * n * sizeof(float));
        float *lf = (float *)malloc((size_t)B * m * sizeof(float));
        float *uf = (float *)malloc((size_t)B * m * sizeof(float));
        float *lbf = (float *)malloc((size_t)B * n * sizeof(float));
        float *ubf = (float *)malloc((size_t)B * n * sizeof(float));
        float *xf = (float *)calloc((size_t)B * n, sizeof(float));
        float *yf = (float *)calloc((size_t)B * m, sizeof(float));
        for (size_t i = 0u; i < (size_t)B * n * n; i++) Pf[i] = (float)P[i];
        for (size_t i = 0u; i < (size_t)B * n; i++) {
            qf[i] = (float)q[i]; lbf[i] = (float)lb[i]; ubf[i] = (float)ub[i];
        }
        for (size_t i = 0u; i < (size_t)B * m * n; i++) Af[i] = (float)A[i];
        for (size_t i = 0u; i < (size_t)B * m; i++) {
            lf[i] = (float)l[i]; uf[i] = (float)u[i];
        }
        bm_opt_qp_desc d32 = {.batch = B, .n = n, .m = m, .max_iters = 1500,
                              .check_interval = 25, .adaptive_rho = (s == 1u),
                              .eps_abs = 1e-4, .eps_rel = 1e-4};
        CHECK(bm_cpu_opt_qp_admm(&d32, Pf, qf, Af, lf, uf, lbf, ubf, xf, yf,
                                 NULL, 0u) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            qp_kkt_metrics km = eval_qp_kkt_f(
                n, m, Pf + (size_t)b * n * n, qf + (size_t)b * n,
                Af + (size_t)b * m * n, lf + (size_t)b * m, uf + (size_t)b * m,
                lbf + (size_t)b * n, ubf + (size_t)b * n, xf + (size_t)b * n,
                yf + (size_t)b * m);
            CHECK_MSG(km.primal_res < 2e-3 && km.dual_res < 2e-3 && km.comp_res < 2e-3,
                      "qp f32 s=%zu b=%u p=%.3e d=%.3e c=%.3e", s, b,
                      km.primal_res, km.dual_res, km.comp_res);
        }
        free(P); free(q); free(A); free(l); free(u); free(lb); free(ub); free(xd); free(yd);
        free(Pf); free(qf); free(Af); free(lf); free(uf); free(lbf); free(ubf); free(xf); free(yf);
    }

    // 3. Large single dense QP (n = 300 > 256 -> exercises Dual-SME2 + LAPACK path)
    {
        uint32_t n = 300u, m = 128u;
        double *P = (double *)malloc((size_t)n * n * sizeof(double));
        double *q = (double *)malloc(n * sizeof(double));
        double *A = (double *)malloc((size_t)m * n * sizeof(double));
        double *l = (double *)malloc(m * sizeof(double));
        double *u = (double *)malloc(m * sizeof(double));
        double *x = (double *)calloc(n, sizeof(double));
        double *y = (double *)calloc(m, sizeof(double));
        make_random_qp_d(&seed, n, m, 0, P, q, A, l, u, NULL, NULL);
        bm_opt_qp_desc dl = {.batch = 1, .n = n, .m = m, .max_iters = 600,
                             .eps_abs = 1e-7, .eps_rel = 1e-7};
        CHECK(bm_cpu_opt_qp_admm_f64(&dl, P, q, A, l, u, NULL, NULL, x, y,
                                     NULL, 0u) == BM_OK);
        qp_kkt_metrics km = eval_qp_kkt_d(n, m, P, q, A, l, u, NULL, NULL, x, y);
        CHECK_MSG(km.primal_res < 1e-5 && km.dual_res < 1e-5,
                  "large qp f64 p=%.3e d=%.3e", km.primal_res, km.dual_res);
        free(P); free(q); free(A); free(l); free(u); free(x); free(y);
    }
}

static void make_stable_kalman_d(uint64_t *seed, size_t n, size_t m, size_t p,
                                 size_t T, double *F, double *G, double *H,
                                 double *Q, double *R, double *x0, double *P0,
                                 double *Y, double *U, double *x_true_out)
{
    // Stable F = 0.85 * I + small skew perturbation
    for (size_t i = 0u; i < n; i++) {
        for (size_t j = 0u; j < n; j++) {
            F[i * n + j] = (i == j ? 0.88 : 0.0) + 0.05 * rng_sym(seed) / sqrt((double)n);
        }
        for (size_t j = 0u; j < p; j++) G[i * p + j] = 0.1 * rng_sym(seed);
        x0[i] = 0.5 * rng_sym(seed);
    }
    for (size_t i = 0u; i < m; i++)
        for (size_t j = 0u; j < n; j++)
            H[i * n + j] = (i == j ? 1.0 : 0.0) + 0.15 * rng_sym(seed) / sqrt((double)n);
    // SPD Q, R, P0
    for (size_t i = 0u; i < n; i++)
        for (size_t j = 0u; j < n; j++) {
            double c = (i == j) ? 0.08 : 0.005 * rng_sym(seed) / (double)n;
            Q[i * n + j] = c;
            P0[i * n + j] = (i == j) ? 0.5 : 0.02 * rng_sym(seed) / (double)n;
        }
    for (size_t i = 0u; i < n; i++)
        for (size_t j = i + 1u; j < n; j++) {
            Q[j * n + i] = Q[i * n + j];
            P0[j * n + i] = P0[i * n + j];
        }
    for (size_t i = 0u; i < m; i++)
        for (size_t j = 0u; j < m; j++)
            R[i * m + j] = (i == j) ? 0.12 : 0.005 * rng_sym(seed) / (double)m;
    for (size_t i = 0u; i < m; i++)
        for (size_t j = i + 1u; j < m; j++) R[j * m + i] = R[i * m + j];

    double *xt = (double *)malloc(n * sizeof(double));
    double *xn = (double *)malloc(n * sizeof(double));
    memcpy(xt, x0, n * sizeof(double));
    for (size_t t = 0u; t < T; t++) {
        for (size_t j = 0u; j < p; j++) U[t * p + j] = 0.3 * rng_sym(seed);
        for (size_t i = 0u; i < n; i++) {
            double s = 0.2 * rng_sym(seed);
            for (size_t j = 0u; j < n; j++) s += F[i * n + j] * xt[j];
            for (size_t j = 0u; j < p; j++) s += G[i * p + j] * U[t * p + j];
            xn[i] = s;
        }
        memcpy(xt, xn, n * sizeof(double));
        if (x_true_out != NULL) memcpy(x_true_out + t * n, xt, n * sizeof(double));
        for (size_t i = 0u; i < m; i++) {
            double s = 0.25 * rng_sym(seed);
            for (size_t j = 0u; j < n; j++) s += H[i * n + j] * xt[j];
            Y[t * m + i] = s;
        }
    }
    free(xt); free(xn);
}

static void test_cpu_kalman(void)
{
    uint64_t seed = 0x105B02ull;
    const uint32_t cfgs[][5] = {
        {5, 24, 5, 3, 2},   // odd dims + control
        {4, 32, 16, 8, 0},  // standard 16x8
        {2, 16, 32, 16, 0}, // standard 32x16
    };
    for (size_t c = 0u; c < 3u; c++) {
        uint32_t B = cfgs[c][0], T = cfgs[c][1], n = cfgs[c][2],
                 m = cfgs[c][3], p = cfgs[c][4];
        size_t nn = (size_t)n * n, nm = (size_t)n * m, mm = (size_t)m * m;
        double *F = (double *)malloc((size_t)B * nn * sizeof(double));
        double *G = p ? (double *)malloc((size_t)B * n * p * sizeof(double)) : NULL;
        double *H = (double *)malloc((size_t)B * nm * sizeof(double));
        double *Q = (double *)malloc((size_t)B * nn * sizeof(double));
        double *R = (double *)malloc((size_t)B * mm * sizeof(double));
        double *x0 = (double *)malloc((size_t)B * n * sizeof(double));
        double *P0 = (double *)malloc((size_t)B * nn * sizeof(double));
        double *Y = (double *)malloc((size_t)B * T * m * sizeof(double));
        double *U = p ? (double *)malloc((size_t)B * T * p * sizeof(double)) : NULL;
        double *xtrue = (double *)malloc((size_t)B * T * n * sizeof(double));
        for (uint32_t b = 0u; b < B; b++) {
            make_stable_kalman_d(
                &seed, n, m, p, T, F + b * nn, G ? G + b * n * p : NULL,
                H + b * nm, Q + b * nn, R + b * mm, x0 + b * n, P0 + b * nn,
                Y + (size_t)b * T * m, U ? U + (size_t)b * T * p : NULL,
                xtrue + (size_t)b * T * n);
        }

        double *xf = (double *)calloc((size_t)B * T * n, sizeof(double));
        double *Pf = (double *)calloc((size_t)B * T * nn, sizeof(double));
        double *llf = (double *)calloc(B, sizeof(double));
        double *xs = (double *)calloc((size_t)B * T * n, sizeof(double));
        double *Ps = (double *)calloc((size_t)B * T * nn, sizeof(double));
        double *lls = (double *)calloc(B, sizeof(double));
        double *rx = (double *)malloc((size_t)T * n * sizeof(double));
        double *rP = (double *)malloc((size_t)T * nn * sizeof(double));

        bm_opt_kalman_desc d = {.batch = B, .steps = T, .state_dim = n,
                                .meas_dim = m, .ctrl_dim = p,
                                .shared_model = 0, .joseph_form = 1,
                                .store_all_P = 1};
        CHECK(bm_cpu_opt_kalman_filter_f64(&d, F, G, H, Q, R, x0, P0, Y, U, xf,
                                           Pf, llf, 0u) == BM_OK);
        CHECK(bm_cpu_opt_kalman_smooth_f64(&d, F, G, H, Q, R, x0, P0, Y, U, xs,
                                           Ps, lls, 0u) == BM_OK);

        double mse_filt = 0.0, mse_smooth = 0.0;
        for (uint32_t b = 0u; b < B; b++) {
            double rll = 0.0;
            ref_kalman_d(n, m, p, T, 1, 0, F + b * nn, G ? G + b * n * p : NULL,
                         H + b * nm, Q + b * nn, R + b * mm, x0 + b * n,
                         P0 + b * nn, Y + (size_t)b * T * m,
                         U ? U + (size_t)b * T * p : NULL, rx, rP, &rll);
            double ex = 0.0, eP = 0.0;
            for (size_t i = 0u; i < (size_t)T * n; i++) {
                double e = fabs(xf[(size_t)b * T * n + i] - rx[i]);
                if (e > ex) ex = e;
                double df = xf[(size_t)b * T * n + i] - xtrue[(size_t)b * T * n + i];
                double ds = xs[(size_t)b * T * n + i] - xtrue[(size_t)b * T * n + i];
                mse_filt += df * df;
                mse_smooth += ds * ds;
            }
            for (size_t i = 0u; i < (size_t)T * nn; i++) {
                double e = fabs(Pf[(size_t)b * T * nn + i] - rP[i]);
                if (e > eP) eP = e;
            }
            CHECK_MSG(ex < 1e-11 && eP < 1e-11 && fabs(llf[b] - rll) < 1e-10,
                      "kalman filt f64 c=%zu b=%u ex=%.3e eP=%.3e ell=%.3e",
                      c, b, ex, eP, fabs(llf[b] - rll));
            CHECK(check_sym_psd_d(Pf + ((size_t)b * T + T - 1u) * nn, n, 1e-12, 1e-12));

            // Verify RTS smoother parity & PSD
            ref_kalman_d(n, m, p, T, 1, 1, F + b * nn, G ? G + b * n * p : NULL,
                         H + b * nm, Q + b * nn, R + b * mm, x0 + b * n,
                         P0 + b * nn, Y + (size_t)b * T * m,
                         U ? U + (size_t)b * T * p : NULL, rx, rP, &rll);
            double exs = 0.0, ePs = 0.0;
            for (size_t i = 0u; i < (size_t)T * n; i++) {
                double e = fabs(xs[(size_t)b * T * n + i] - rx[i]);
                if (e > exs) exs = e;
            }
            for (size_t i = 0u; i < (size_t)T * nn; i++) {
                double e = fabs(Ps[(size_t)b * T * nn + i] - rP[i]);
                if (e > ePs) ePs = e;
            }
            CHECK_MSG(exs < 1e-10 && ePs < 1e-10 && fabs(lls[b] - rll) < 1e-10,
                      "kalman smooth f64 c=%zu b=%u ex=%.3e eP=%.3e",
                      c, b, exs, ePs);
            CHECK(check_sym_psd_d(Ps + (size_t)b * T * nn, n, 1e-12, 1e-12));
        }
        // RTS smoothing must reduce trajectory estimation MSE vs forward filtering!
        CHECK_MSG(mse_smooth <= mse_filt, "RTS mse %.4f > filt mse %.4f",
                  mse_smooth, mse_filt);

        // Log-likelihood monotonicity check: corrupted Y yields strictly lower loglik
        double *Y_bad = (double *)malloc((size_t)B * T * m * sizeof(double));
        for (size_t i = 0u; i < (size_t)B * T * m; i++) Y_bad[i] = Y[i] + 3.0;
        double *ll_bad = (double *)calloc(B, sizeof(double));
        CHECK(bm_cpu_opt_kalman_filter_f64(&d, F, G, H, Q, R, x0, P0, Y_bad, U,
                                           xf, NULL, ll_bad, 0u) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            CHECK(llf[b] > ll_bad[b]);
        }

        free(Y_bad); free(ll_bad);
        free(F); free(G); free(H); free(Q); free(R); free(x0); free(P0);
        free(Y); free(U); free(xtrue); free(xf); free(Pf); free(llf);
        free(xs); free(Ps); free(lls); free(rx); free(rP);
    }
}

static void test_cpu_nnls(void)
{
    uint64_t seed = 0x105C03ull;
    // 1. Exact sparse planted recovery + active/zero/degenerate cases in FP64 & FP32
    const uint32_t shapes[][3] = {
        {37, 13, 5},    // odd non-multiple
        {128, 48, 12},  // Dual-SME2 medium
        {24, 36, 4},    // rank-deficient underdetermined M < N (exercises FISTA fallback!)
    };
    for (size_t s = 0u; s < 3u; s++) {
        uint32_t m = shapes[s][0], n = shapes[s][1], K = shapes[s][2];
        double *A = (double *)malloc((size_t)m * n * sizeof(double));
        double *B = (double *)malloc((size_t)m * K * sizeof(double));
        double *X = (double *)calloc((size_t)n * K, sizeof(double));
        double *Xtrue = (double *)calloc((size_t)n * K, sizeof(double));
        for (size_t i = 0u; i < (size_t)m * n; i++) {
            A[i] = rng_sym(&seed) / sqrt((double)m);
        }
        // Col 0: sparse positive ground truth + noise; Col 1: negative-biased (mostly active 0)
        for (uint32_t j = 0u; j < n; j++) {
            for (uint32_t r = 0u; r < K; r++) {
                Xtrue[(size_t)j * K + r] =
                    ((j + r) % 3u == 0u) ? (0.5 + rng_u01(&seed)) : 0.0;
            }
        }
        for (uint32_t i = 0u; i < m; i++) {
            for (uint32_t r = 0u; r < K; r++) {
                double v = 0.05 * rng_sym(&seed);
                for (uint32_t j = 0u; j < n; j++) {
                    v += A[(size_t)i * n + j] * Xtrue[(size_t)j * K + r];
                }
                B[(size_t)i * K + r] = (r == K - 1u) ? -fabs(v) - 1.0 : v;
            }
        }

        for (int a = 0; a < 2; a++) {
            bm_opt_nnls_desc d = {.m = m, .n = n, .k_rhs = K,
                                  .max_iters = (a == 1) ? 4000u : 0u,
                                  .algo = (a == 0) ? BM_OPT_NNLS_BPP
                                                   : BM_OPT_NNLS_FISTA,
                                  .tol = 1e-9};
            bm_opt_nnls_info info = {0};
            CHECK(bm_cpu_opt_nnls_f64(&d, A, B, X, &info, 0u) == BM_OK);
            double kkt = eval_nnls_kkt_d(m, n, K, A, B, X);
            double tol = (a == 0 && m >= n) ? 1e-11 : 1e-6;
            CHECK_MSG(kkt < tol, "nnls f64 s=%zu algo=%d kkt=%.3e", s, a, kkt);
        }

        // FP32 check
        float *Af = (float *)malloc((size_t)m * n * sizeof(float));
        float *Bf = (float *)malloc((size_t)m * K * sizeof(float));
        float *Xf = (float *)calloc((size_t)n * K, sizeof(float));
        for (size_t i = 0u; i < (size_t)m * n; i++) Af[i] = (float)A[i];
        for (size_t i = 0u; i < (size_t)m * K; i++) Bf[i] = (float)B[i];
        bm_opt_nnls_desc df = {.m = m, .n = n, .k_rhs = K, .algo = BM_OPT_NNLS_AUTO, .tol = 1e-5};
        CHECK(bm_cpu_opt_nnls(&df, Af, Bf, Xf, NULL, 0u) == BM_OK);
        for (size_t i = 0u; i < (size_t)n * K; i++) X[i] = (double)Xf[i];
        double kkt32 = eval_nnls_kkt_d(m, n, K, A, B, X);
        CHECK_MSG(kkt32 < 2e-4, "nnls f32 s=%zu kkt=%.3e", s, kkt32);

        free(A); free(B); free(X); free(Xtrue); free(Af); free(Bf); free(Xf);
    }
}

static void test_cpu_lbfgsb(void)
{
    uint64_t seed = 0x105D04ull;
    // 1. Rosenbrock D = 8 (unconstrained -> x* = 1; box [0.2, 0.7] -> active box optimum!)
    {
        uint32_t D = 8u;
        double x0[8] = {-1.2, 1.0, -0.5, 0.8, -1.0, 0.5, -0.8, 0.9};
        double x[8] = {0};
        bm_opt_lbfgsb_desc d = {.objective = BM_OPT_OBJ_ROSENBROCK, .dim = D,
                                .history = 10, .max_iters = 400, .gtol = 1e-8};
        bm_opt_lbfgsb_info info = {0};
        CHECK(bm_cpu_opt_lbfgsb_f64(&d, NULL, NULL, NULL, NULL, x0, x, &info,
                                    0u) == BM_OK);
        CHECK_MSG(info.converged == 1u && info.final_obj < 1e-10,
                  "rosen unconstrained f=%.3e pg=%.3e", info.final_obj, info.proj_grad_inf);
        for (uint32_t j = 0u; j < D; j++) CHECK(fabs(x[j] - 1.0) < 1e-5);

        double lb[8], ub[8];
        for (uint32_t j = 0u; j < D; j++) { lb[j] = 0.2; ub[j] = 0.7; }
        memcpy(x, x0, sizeof x); // In-place aliasing x_init == x_out
        CHECK(bm_cpu_opt_lbfgsb_f64(&d, NULL, NULL, lb, ub, x, x, &info, 0u) ==
              BM_OK);
        double f_chk = 0.0;
        double pg = eval_lbfgsb_pg_d(&d, NULL, NULL, lb, ub, x, &f_chk);
        CHECK_MSG(pg < 1e-7, "rosen box pg=%.3e f=%.6f", pg, f_chk);
        for (uint32_t j = 0u; j < D; j++) CHECK(x[j] >= lb[j] - 1e-12 && x[j] <= ub[j] + 1e-12);
    }

    // 2. Logistic, Huber, Ridge, Softplus, Quadratic in FP64 & FP32 with box bounds
    const bm_opt_objective objs[] = {BM_OPT_OBJ_LOGISTIC, BM_OPT_OBJ_HUBER,
                                     BM_OPT_OBJ_RIDGE, BM_OPT_OBJ_SOFTPLUS,
                                     BM_OPT_OBJ_QUADRATIC};
    for (size_t oi = 0u; oi < 5u; oi++) {
        bm_opt_objective obj = objs[oi];
        uint32_t D = 19u;
        uint32_t N = (obj == BM_OPT_OBJ_QUADRATIC) ? D : 512u;
        double *X = (double *)malloc((size_t)N * D * sizeof(double));
        double *y = (double *)malloc(N * sizeof(double));
        double *lb = (double *)malloc(D * sizeof(double));
        double *ub = (double *)malloc(D * sizeof(double));
        double *x = (double *)calloc(D, sizeof(double));
        if (obj == BM_OPT_OBJ_QUADRATIC) {
            make_random_qp_d(&seed, D, 0u, 0, X, y, NULL, NULL, NULL, lb, ub);
        } else {
            double *wtrue = (double *)malloc(D * sizeof(double));
            for (uint32_t j = 0u; j < D; j++) {
                wtrue[j] = 0.5 * rng_sym(&seed);
                lb[j] = -0.25;
                ub[j] = 0.25;
            }
            for (uint32_t i = 0u; i < N; i++) {
                double z = 0.0;
                for (uint32_t j = 0u; j < D; j++) {
                    double v = rng_sym(&seed) / sqrt((double)D);
                    X[(size_t)i * D + j] = v;
                    z += v * wtrue[j];
                }
                if (obj == BM_OPT_OBJ_LOGISTIC || obj == BM_OPT_OBJ_SOFTPLUS) {
                    y[i] = (z + 0.1 * rng_sym(&seed) >= 0.0) ? 1.0 : -1.0;
                } else {
                    y[i] = z + 0.2 * rng_sym(&seed);
                }
            }
            free(wtrue);
        }
        bm_opt_lbfgsb_desc d64 = {.objective = obj, .n_samples = N, .dim = D,
                                  .history = 10, .max_iters = 200,
                                  .l2_reg = 1e-2, .delta = 1.0, .gtol = 1e-8};
        bm_opt_lbfgsb_info info = {0};
        CHECK(bm_cpu_opt_lbfgsb_f64(&d64, X, y, lb, ub, NULL, x, &info, 0u) ==
              BM_OK);
        double f64 = 0.0;
        double pg64 = eval_lbfgsb_pg_d(&d64, X, y, lb, ub, x, &f64);
        CHECK_MSG(pg64 < 1e-7, "lbfgsb f64 obj=%d pg=%.3e", (int)obj, pg64);

        // FP32 check
        float *Xf = (float *)malloc((size_t)N * D * sizeof(float));
        float *yf = (float *)malloc(N * sizeof(float));
        float *lbf = (float *)malloc(D * sizeof(float));
        float *ubf = (float *)malloc(D * sizeof(float));
        float *xf = (float *)calloc(D, sizeof(float));
        for (size_t i = 0u; i < (size_t)N * D; i++) Xf[i] = (float)X[i];
        for (uint32_t i = 0u; i < N; i++) yf[i] = (float)y[i];
        for (uint32_t j = 0u; j < D; j++) { lbf[j] = (float)lb[j]; ubf[j] = (float)ub[j]; }
        bm_opt_lbfgsb_desc d32 = d64;
        d32.gtol = 1e-5;
        CHECK(bm_cpu_opt_lbfgsb(&d32, Xf, yf, lbf, ubf, NULL, xf, NULL, 0u) ==
              BM_OK);
        for (uint32_t j = 0u; j < D; j++) x[j] = (double)xf[j];
        double f32 = 0.0;
        double pg32 = eval_lbfgsb_pg_d(&d64, X, y, lb, ub, x, &f32);
        CHECK_MSG(pg32 < 2e-4 && fabs(f32 - f64) < 1e-4,
                  "lbfgsb f32 obj=%d pg=%.3e df=%.3e", (int)obj, pg32, fabs(f32 - f64));

        free(X); free(y); free(lb); free(ub); free(x);
        free(Xf); free(yf); free(lbf); free(ubf); free(xf);
    }
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int bad;
} cpu_tsan_arg;

static void *cpu_tsan_thread(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    uint64_t seed = 0x555500ull + a->tid * 97ull;
    for (int rep = 0; rep < 3; rep++) {
        // QP
        uint32_t n = 12u, m = 20u;
        double P[144], q[12], A[240], l[20], u[20], x[12];
        make_random_qp_d(&seed, n, m, 0, P, q, A, l, u, NULL, NULL);
        bm_opt_qp_desc qd = {.batch = 1, .n = n, .m = m, .max_iters = 400, .eps_abs = 1e-6, .eps_rel = 1e-6};
        if (bm_cpu_opt_qp_admm_f64(&qd, P, q, A, l, u, NULL, NULL, x, NULL, NULL, 2u) != BM_OK) a->bad++;
        // NNLS
        double An[64 * 16], Bn[64 * 4], Xn[16 * 4];
        for (size_t i = 0u; i < 64u * 16u; i++) An[i] = rng_sym(&seed);
        for (size_t i = 0u; i < 64u * 4u; i++) Bn[i] = rng_sym(&seed);
        bm_opt_nnls_desc nd = {.m = 64, .n = 16, .k_rhs = 4, .algo = BM_OPT_NNLS_BPP};
        if (bm_cpu_opt_nnls_f64(&nd, An, Bn, Xn, NULL, 2u) != BM_OK) a->bad++;
        // L-BFGS-B
        double xl[4] = {-0.5, 0.5, -0.5, 0.5}, xo[4];
        bm_opt_lbfgsb_desc ld = {.objective = BM_OPT_OBJ_ROSENBROCK, .dim = 4, .max_iters = 100};
        if (bm_cpu_opt_lbfgsb_f64(&ld, NULL, NULL, NULL, NULL, xl, xo, NULL, 1u) != BM_OK) a->bad++;
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].bad = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_thread, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].bad == 0);
    }
}

// ---------------------------------------------------------------------------
// Hardware Suite (opt_hw): Metal GPU, HETERO, 0xA5 Canaries, Private Matrix,
// Apple Accelerate/MPSGraph Parity, & 4-Caller Shared-Handle TSan Stress
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_buf_f32(id<MTLDevice> dev, const double *src,
                                  size_t count, MTLResourceOptions opts)
{
    size_t bytes = count > 0u ? count * sizeof(float) : 16u;
    id<MTLBuffer> sh = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    CHECK(sh != nil);
    if (src != NULL && count > 0u) {
        float *p = (float *)sh.contents;
        for (size_t i = 0u; i < count; i++) p[i] = (float)src[i];
    } else {
        memset(sh.contents, 0, bytes);
    }
    if (opts == MTLResourceStorageModeShared) return sh;
    id<MTLBuffer> pr = [dev newBufferWithLength:bytes options:opts];
    CHECK(pr != nil);
    id<MTLCommandQueue> q = [dev newCommandQueue];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:sh sourceOffset:0 toBuffer:pr destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return pr;
}

static void copy_priv_to_host(id<MTLDevice> dev, id<MTLCommandQueue> q,
                              id<MTLBuffer> priv, float *dst, size_t count)
{
    size_t bytes = count * sizeof(float);
    id<MTLBuffer> sh = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv sourceOffset:0 toBuffer:sh destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, sh.contents, bytes);
}

static void test_hw_gpu_tiers(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_opt *eng = NULL;
    CHECK(bm_gpu_opt_create((__bridge void *)dev, (__bridge void *)q,
                            BM_OPT_GPU, &eng, msg, sizeof msg) == BM_OK);
    if (eng == NULL) return;

    uint64_t seed = 0x105E11ull;

    // 1. Kalman Filter GPU tiers: tg16_m8 (odd 7x3 & 16x8), tg32_m16 (21x11 & 32x16),
    //    gen (40x18 with p=3 controls) + RTS Smoother (12x6 with p=2)
    const uint32_t kcfgs[][6] = {
        {8, 24, 7, 3, 0, 0},    // tg16_m8 odd
        {8, 24, 16, 8, 0, 0},   // tg16_m8 exact
        {6, 20, 21, 11, 0, 0},  // tg32_m16 odd
        {6, 20, 32, 16, 0, 0},  // tg32_m16 exact
        {4, 12, 40, 18, 3, 0},  // gen filter with controls
        {4, 16, 12, 6, 2, 1},   // gen RTS smoother with controls
    };
    for (size_t c = 0u; c < 6u; c++) {
        uint32_t B = kcfgs[c][0], T = kcfgs[c][1], n = kcfgs[c][2],
                 m = kcfgs[c][3], p = kcfgs[c][4], sm = kcfgs[c][5];
        size_t nn = (size_t)n * n, nm = (size_t)n * m, mm = (size_t)m * m;
        double *F = (double *)malloc((size_t)B * nn * sizeof(double));
        double *G = p ? (double *)malloc((size_t)B * n * p * sizeof(double)) : NULL;
        double *H = (double *)malloc((size_t)B * nm * sizeof(double));
        double *Q = (double *)malloc((size_t)B * nn * sizeof(double));
        double *R = (double *)malloc((size_t)B * mm * sizeof(double));
        double *x0 = (double *)malloc((size_t)B * n * sizeof(double));
        double *P0 = (double *)malloc((size_t)B * nn * sizeof(double));
        double *Y = (double *)malloc((size_t)B * T * m * sizeof(double));
        double *U = p ? (double *)malloc((size_t)B * T * p * sizeof(double)) : NULL;
        for (uint32_t b = 0u; b < B; b++) {
            make_stable_kalman_d(&seed, n, m, p, T, F + b * nn,
                                 G ? G + b * n * p : NULL, H + b * nm,
                                 Q + b * nn, R + b * mm, x0 + b * n,
                                 P0 + b * nn, Y + (size_t)b * T * m,
                                 U ? U + (size_t)b * T * p : NULL, NULL);
        }
        id<MTLBuffer> bF = make_buf_f32(dev, F, (size_t)B * nn, MTLResourceStorageModeShared);
        id<MTLBuffer> bG = p ? make_buf_f32(dev, G, (size_t)B * n * p, MTLResourceStorageModeShared) : nil;
        id<MTLBuffer> bH = make_buf_f32(dev, H, (size_t)B * nm, MTLResourceStorageModeShared);
        id<MTLBuffer> bQ = make_buf_f32(dev, Q, (size_t)B * nn, MTLResourceStorageModeShared);
        id<MTLBuffer> bR = make_buf_f32(dev, R, (size_t)B * mm, MTLResourceStorageModeShared);
        id<MTLBuffer> bx0 = make_buf_f32(dev, x0, (size_t)B * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bP0 = make_buf_f32(dev, P0, (size_t)B * nn, MTLResourceStorageModeShared);
        id<MTLBuffer> bY = make_buf_f32(dev, Y, (size_t)B * T * m, MTLResourceStorageModeShared);
        id<MTLBuffer> bU = p ? make_buf_f32(dev, U, (size_t)B * T * p, MTLResourceStorageModeShared) : nil;
        id<MTLBuffer> bxo = make_buf_f32(dev, NULL, (size_t)B * T * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bPo = make_buf_f32(dev, NULL, (size_t)B * T * nn, MTLResourceStorageModeShared);
        id<MTLBuffer> bll = make_buf_f32(dev, NULL, B, MTLResourceStorageModeShared);

        bm_opt_kalman_desc kd = {.batch = B, .steps = T, .state_dim = n,
                                 .meas_dim = m, .ctrl_dim = p,
                                 .shared_model = 0, .joseph_form = 1,
                                 .store_all_P = 1};
        double gns = 0.0;
        bm_status st = sm
            ? bm_gpu_opt_kalman_smooth(eng, &kd, (__bridge void *)bF,
                  (__bridge void *)bG, (__bridge void *)bH, (__bridge void *)bQ,
                  (__bridge void *)bR, (__bridge void *)bx0, (__bridge void *)bP0,
                  (__bridge void *)bY, (__bridge void *)bU, (__bridge void *)bxo,
                  (__bridge void *)bPo, (__bridge void *)bll, &gns)
            : bm_gpu_opt_kalman_filter(eng, &kd, (__bridge void *)bF,
                  (__bridge void *)bG, (__bridge void *)bH, (__bridge void *)bQ,
                  (__bridge void *)bR, (__bridge void *)bx0, (__bridge void *)bP0,
                  (__bridge void *)bY, (__bridge void *)bU, (__bridge void *)bxo,
                  (__bridge void *)bPo, (__bridge void *)bll, &gns);
        CHECK(st == BM_OK && gns > 0.0);

        const float *xo = (const float *)bxo.contents;
        const float *Po = (const float *)bPo.contents;
        const float *llo = (const float *)bll.contents;
        double *rx = (double *)malloc((size_t)T * n * sizeof(double));
        double *rP = (double *)malloc((size_t)T * nn * sizeof(double));
        double *Pd_chk = (double *)malloc(nn * sizeof(double));
        for (uint32_t b = 0u; b < B; b++) {
            double rll = 0.0;
            ref_kalman_d(n, m, p, T, 1, (int)sm, F + b * nn,
                         G ? G + b * n * p : NULL, H + b * nm, Q + b * nn,
                         R + b * mm, x0 + b * n, P0 + b * nn,
                         Y + (size_t)b * T * m,
                         U ? U + (size_t)b * T * p : NULL, rx, rP, &rll);
            double ex = 0.0, eP = 0.0;
            for (size_t i = 0u; i < (size_t)T * n; i++) {
                double e = fabs((double)xo[(size_t)b * T * n + i] - rx[i]);
                if (e > ex) ex = e;
            }
            for (size_t i = 0u; i < (size_t)T * nn; i++) {
                double e = fabs((double)Po[(size_t)b * T * nn + i] - rP[i]);
                if (e > eP) eP = e;
            }
            double ell = fabs((double)llo[b] - rll) / fmax(1.0, fabs(rll));
            CHECK_MSG(ex < 5e-4 && eP < 5e-4 && ell < 1e-4,
                      "gpu kalman tier=%zu b=%u ex=%.3e eP=%.3e ell=%.3e",
                      c, b, ex, eP, ell);
            size_t t_chk = sm ? 0u : (T - 1u);
            for (size_t i = 0u; i < nn; i++) {
                Pd_chk[i] = (double)Po[((size_t)b * T + t_chk) * nn + i];
            }
            CHECK(check_sym_psd_d(Pd_chk, n, 1e-5, 1e-5));
        }
        free(rx); free(rP); free(Pd_chk);
        free(F); free(G); free(H); free(Q); free(R); free(x0); free(P0); free(Y); free(U);
    }

    // 2. QP ADMM GPU tiers: sg32 (16x32, 32x64, 24x140>128+adaptive_rho), sg64 (48x96, 64x128), tg128 (96x160, 140x80)
    const uint32_t qcfgs[][4] = {
        {8, 16, 32, 1},   // sg32 + adaptive_rho
        {8, 32, 64, 0},   // sg32 full TG A
        {4, 24, 140, 0},  // sg32 m > 128 device ws
        {6, 48, 96, 0},   // sg64 odd
        {6, 64, 128, 0},  // sg64 exact
        {4, 96, 160, 0},  // tg128 MMA
        {2, 140, 80, 0},  // tg128 n > 128 non-MMA fallback
    };
    for (size_t c = 0u; c < 7u; c++) {
        uint32_t B = qcfgs[c][0], n = qcfgs[c][1], m = qcfgs[c][2], ar = qcfgs[c][3];
        double *P = (double *)malloc((size_t)B * n * n * sizeof(double));
        double *qq = (double *)malloc((size_t)B * n * sizeof(double));
        double *A = (double *)malloc((size_t)B * m * n * sizeof(double));
        double *l = (double *)malloc((size_t)B * m * sizeof(double));
        double *u = (double *)malloc((size_t)B * m * sizeof(double));
        double *lb = (double *)malloc((size_t)B * n * sizeof(double));
        double *ub = (double *)malloc((size_t)B * n * sizeof(double));
        for (uint32_t b = 0u; b < B; b++) {
            make_random_qp_d(&seed, n, m, 0, P + (size_t)b * n * n,
                             qq + (size_t)b * n, A + (size_t)b * m * n,
                             l + (size_t)b * m, u + (size_t)b * m,
                             lb + (size_t)b * n, ub + (size_t)b * n);
        }
        id<MTLBuffer> bP = make_buf_f32(dev, P, (size_t)B * n * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bq = make_buf_f32(dev, qq, (size_t)B * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bA = make_buf_f32(dev, A, (size_t)B * m * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bl = make_buf_f32(dev, l, (size_t)B * m, MTLResourceStorageModeShared);
        id<MTLBuffer> bu = make_buf_f32(dev, u, (size_t)B * m, MTLResourceStorageModeShared);
        id<MTLBuffer> blb = make_buf_f32(dev, lb, (size_t)B * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bub = make_buf_f32(dev, ub, (size_t)B * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bx = make_buf_f32(dev, NULL, (size_t)B * n, MTLResourceStorageModeShared);
        id<MTLBuffer> by = make_buf_f32(dev, NULL, (size_t)B * m, MTLResourceStorageModeShared);

        bm_opt_qp_desc qd = {.batch = B, .n = n, .m = m, .max_iters = 1500,
                             .check_interval = 25, .adaptive_rho = ar,
                             .eps_abs = 1e-4, .eps_rel = 1e-4};
        double gns = 0.0;
        CHECK(bm_gpu_opt_qp_admm(eng, &qd, (__bridge void *)bP, (__bridge void *)bq,
                                 (__bridge void *)bA, (__bridge void *)bl,
                                 (__bridge void *)bu, (__bridge void *)blb,
                                 (__bridge void *)bub, (__bridge void *)bx,
                                 (__bridge void *)by, NULL, &gns) == BM_OK);
        CHECK(gns > 0.0);
        for (uint32_t b = 0u; b < B; b++) {
            qp_kkt_metrics km = eval_qp_kkt_f(
                n, m, (const float *)bP.contents + (size_t)b * n * n,
                (const float *)bq.contents + (size_t)b * n,
                (const float *)bA.contents + (size_t)b * m * n,
                (const float *)bl.contents + (size_t)b * m,
                (const float *)bu.contents + (size_t)b * m,
                (const float *)blb.contents + (size_t)b * n,
                (const float *)bub.contents + (size_t)b * n,
                (const float *)bx.contents + (size_t)b * n,
                (const float *)by.contents + (size_t)b * m);
            CHECK_MSG(km.primal_res < 3e-3 && km.dual_res < 3e-3 && km.comp_res < 3e-3,
                      "gpu qp tier=%zu b=%u p=%.3e d=%.3e c=%.3e", c, b,
                      km.primal_res, km.dual_res, km.comp_res);
        }
        free(P); free(qq); free(A); free(l); free(u); free(lb); free(ub);
    }

    // 3. NNLS GPU
    {
        uint32_t m = 128u, n = 45u, K = 9u;
        double *A = (double *)malloc((size_t)m * n * sizeof(double));
        double *B = (double *)malloc((size_t)m * K * sizeof(double));
        double *Xd = (double *)malloc((size_t)n * K * sizeof(double));
        for (size_t i = 0u; i < (size_t)m * n; i++) A[i] = rng_sym(&seed) / sqrt((double)m);
        for (size_t i = 0u; i < (size_t)m * K; i++) B[i] = rng_sym(&seed);
        id<MTLBuffer> bA = make_buf_f32(dev, A, (size_t)m * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bB = make_buf_f32(dev, B, (size_t)m * K, MTLResourceStorageModeShared);
        id<MTLBuffer> bX = make_buf_f32(dev, NULL, (size_t)n * K, MTLResourceStorageModeShared);
        bm_opt_nnls_desc nd = {.m = m, .n = n, .k_rhs = K, .max_iters = 1200, .tol = 1e-5};
        double gns = 0.0;
        CHECK(bm_gpu_opt_nnls(eng, &nd, (__bridge void *)bA, (__bridge void *)bB,
                              (__bridge void *)bX, NULL, &gns) == BM_OK);
        CHECK(gns > 0.0);
        const float *xf = (const float *)bX.contents;
        for (size_t i = 0u; i < (size_t)n * K; i++) Xd[i] = (double)xf[i];
        double kkt = eval_nnls_kkt_d(m, n, K, A, B, Xd);
        CHECK_MSG(kkt < 3e-4, "gpu nnls kkt=%.3e", kkt);
        free(A); free(B); free(Xd);
    }

    // 4. L-BFGS-B GPU: d256 (4096x128 Logistic, 4096x256 Huber), gen (1024x37 Softplus), Rosenbrock
    const struct { bm_opt_objective obj; uint32_t N; uint32_t D; } lcfgs[] = {
        {BM_OPT_OBJ_LOGISTIC, 4096u, 128u},
        {BM_OPT_OBJ_HUBER, 4096u, 256u},
        {BM_OPT_OBJ_SOFTPLUS, 1024u, 37u},
        {BM_OPT_OBJ_ROSENBROCK, 0u, 6u},
    };
    for (size_t c = 0u; c < 4u; c++) {
        uint32_t N = lcfgs[c].N, D = lcfgs[c].D;
        bm_opt_objective obj = lcfgs[c].obj;
        double *X = N ? (double *)malloc((size_t)N * D * sizeof(double)) : NULL;
        double *y = N ? (double *)malloc(N * sizeof(double)) : NULL;
        double *lb = (double *)malloc(D * sizeof(double));
        double *ub = (double *)malloc(D * sizeof(double));
        double *x0 = (double *)malloc(D * sizeof(double));
        for (uint32_t j = 0u; j < D; j++) {
            lb[j] = (obj == BM_OPT_OBJ_ROSENBROCK) ? 0.1 : -0.3;
            ub[j] = (obj == BM_OPT_OBJ_ROSENBROCK) ? 0.8 : 0.3;
            x0[j] = (obj == BM_OPT_OBJ_ROSENBROCK) ? 0.4 : 0.0;
        }
        if (N > 0u) {
            double *wt = (double *)malloc(D * sizeof(double));
            for (uint32_t j = 0u; j < D; j++) wt[j] = 0.5 * rng_sym(&seed);
            for (uint32_t i = 0u; i < N; i++) {
                double z = 0.0;
                for (uint32_t j = 0u; j < D; j++) {
                    double v = rng_sym(&seed) / sqrt((double)D);
                    X[(size_t)i * D + j] = v;
                    z += v * wt[j];
                }
                y[i] = (obj == BM_OPT_OBJ_LOGISTIC || obj == BM_OPT_OBJ_SOFTPLUS)
                           ? (z >= 0.0 ? 1.0 : -1.0)
                           : (z + 0.1 * rng_sym(&seed));
            }
            free(wt);
        }
        id<MTLBuffer> bX = N ? make_buf_f32(dev, X, (size_t)N * D, MTLResourceStorageModeShared) : nil;
        id<MTLBuffer> by = N ? make_buf_f32(dev, y, N, MTLResourceStorageModeShared) : nil;
        id<MTLBuffer> blb = make_buf_f32(dev, lb, D, MTLResourceStorageModeShared);
        id<MTLBuffer> bub = make_buf_f32(dev, ub, D, MTLResourceStorageModeShared);
        id<MTLBuffer> bx0 = make_buf_f32(dev, x0, D, MTLResourceStorageModeShared);
        id<MTLBuffer> bxo = make_buf_f32(dev, NULL, D, MTLResourceStorageModeShared);
        bm_opt_lbfgsb_desc ld = {.objective = obj, .n_samples = N, .dim = D,
                                 .history = 10, .max_iters = 120,
                                 .l2_reg = 1e-2, .delta = 1.0, .gtol = 1e-5};
        bm_opt_lbfgsb_info info = {0};
        double gns = 0.0;
        CHECK(bm_gpu_opt_lbfgsb(eng, &ld, (__bridge void *)bX, (__bridge void *)by,
                                (__bridge void *)blb, (__bridge void *)bub,
                                (__bridge void *)bx0, (__bridge void *)bxo,
                                &info, &gns) == BM_OK);
        CHECK(gns > 0.0);
        double *xd = (double *)malloc(D * sizeof(double));
        const float *xf = (const float *)bxo.contents;
        for (uint32_t j = 0u; j < D; j++) xd[j] = (double)xf[j];
        double f_chk = 0.0;
        double pg = eval_lbfgsb_pg_d(&ld, X, y, lb, ub, xd, &f_chk);
        CHECK_MSG(pg < 5e-4, "gpu lbfgsb tier=%zu pg=%.3e f=%.6f it=%u",
                  c, pg, f_chk, info.iters_used);
        free(xd); free(X); free(y); free(lb); free(ub); free(x0);
    }

    bm_gpu_opt_free(eng);
}

static void test_hw_hetero_extreme_and_steady(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_opt *eng = NULL;
    CHECK(bm_gpu_opt_create((__bridge void *)dev, (__bridge void *)q,
                            BM_OPT_HETERO, &eng, msg, sizeof msg) == BM_OK);
    if (eng == NULL) return;
    CHECK(bm_gpu_opt_set_split(eng, -0.1f) == BM_ERR_ARG);
    CHECK(bm_gpu_opt_set_split(eng, 1.0f) == BM_ERR_ARG);
    CHECK(bm_gpu_opt_set_split(eng, NAN) == BM_ERR_ARG);

    uint64_t seed = 0x105F22ull;
    // Odd-batch Kalman Filter (B=97, n=13, m=5, T=17, with loglik_out => 4B stride => step=32!)
    {
        uint32_t B = 97u, T = 17u, n = 13u, m = 5u;
        size_t nn = (size_t)n * n, nm = (size_t)n * m, mm = (size_t)m * m;
        double *F = (double *)malloc((size_t)B * nn * sizeof(double));
        double *H = (double *)malloc((size_t)B * nm * sizeof(double));
        double *Q = (double *)malloc((size_t)B * nn * sizeof(double));
        double *R = (double *)malloc((size_t)B * mm * sizeof(double));
        double *x0 = (double *)malloc((size_t)B * n * sizeof(double));
        double *P0 = (double *)malloc((size_t)B * nn * sizeof(double));
        double *Y = (double *)malloc((size_t)B * T * m * sizeof(double));
        for (uint32_t b = 0u; b < B; b++) {
            make_stable_kalman_d(&seed, n, m, 0u, T, F + b * nn, NULL, H + b * nm,
                                 Q + b * nn, R + b * mm, x0 + b * n, P0 + b * nn,
                                 Y + (size_t)b * T * m, NULL, NULL);
        }
        id<MTLBuffer> bF = make_buf_f32(dev, F, (size_t)B * nn, MTLResourceStorageModeShared);
        id<MTLBuffer> bH = make_buf_f32(dev, H, (size_t)B * nm, MTLResourceStorageModeShared);
        id<MTLBuffer> bQ = make_buf_f32(dev, Q, (size_t)B * nn, MTLResourceStorageModeShared);
        id<MTLBuffer> bR = make_buf_f32(dev, R, (size_t)B * mm, MTLResourceStorageModeShared);
        id<MTLBuffer> bx0 = make_buf_f32(dev, x0, (size_t)B * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bP0 = make_buf_f32(dev, P0, (size_t)B * nn, MTLResourceStorageModeShared);
        id<MTLBuffer> bY = make_buf_f32(dev, Y, (size_t)B * T * m, MTLResourceStorageModeShared);
        id<MTLBuffer> bxo = make_buf_f32(dev, NULL, (size_t)B * T * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bPo = make_buf_f32(dev, NULL, (size_t)B * nn, MTLResourceStorageModeShared);
        id<MTLBuffer> bll = make_buf_f32(dev, NULL, B, MTLResourceStorageModeShared);

        // Reference CPU run
        float *ref_x = (float *)calloc((size_t)B * T * n, sizeof(float));
        float *ref_P = (float *)calloc((size_t)B * nn, sizeof(float));
        float *ref_ll = (float *)calloc(B, sizeof(float));
        bm_opt_kalman_desc kd = {.batch = B, .steps = T, .state_dim = n,
                                 .meas_dim = m, .joseph_form = 1, .store_all_P = 0};
        CHECK(bm_cpu_opt_kalman_filter(
                  &kd, (const float *)bF.contents, NULL, (const float *)bH.contents,
                  (const float *)bQ.contents, (const float *)bR.contents,
                  (const float *)bx0.contents, (const float *)bP0.contents,
                  (const float *)bY.contents, NULL, ref_x, ref_P, ref_ll, 0u) == BM_OK);

        // Extreme pinned splits 0.01 and 0.99, then 8-call steady-state auto (cal_wait 0..5 -> 0 on 6..7)
        const float splits[] = {0.01f, 0.99f, 0.0f};
        for (size_t si = 0u; si < 3u; si++) {
            CHECK(bm_gpu_opt_set_split(eng, splits[si]) == BM_OK);
            int reps = (splits[si] == 0.0f) ? 8 : 1;
            for (int r = 0; r < reps; r++) {
                memset(bxo.contents, 0, (size_t)B * T * n * sizeof(float));
                memset(bPo.contents, 0, (size_t)B * nn * sizeof(float));
                memset(bll.contents, 0, B * sizeof(float));
                CHECK(bm_gpu_opt_kalman_filter(
                          eng, &kd, (__bridge void *)bF, NULL, (__bridge void *)bH,
                          (__bridge void *)bQ, (__bridge void *)bR, (__bridge void *)bx0,
                          (__bridge void *)bP0, (__bridge void *)bY, NULL,
                          (__bridge void *)bxo, (__bridge void *)bPo, (__bridge void *)bll,
                          NULL) == BM_OK);
                const float *xo = (const float *)bxo.contents;
                const float *llo = (const float *)bll.contents;
                double ex = 0.0, ell = 0.0;
                for (size_t i = 0u; i < (size_t)B * T * n; i++) {
                    double e = fabs((double)xo[i] - (double)ref_x[i]);
                    if (e > ex) ex = e;
                }
                for (uint32_t b = 0u; b < B; b++) {
                    double e = fabs((double)llo[b] - (double)ref_ll[b]) /
                               fmax(1.0, fabs((double)ref_ll[b]));
                    if (e > ell) ell = e;
                }
                CHECK_MSG(ex < 5e-4 && ell < 1e-4,
                          "hetero kalman split=%.2f rep=%d ex=%.3e ell=%.3e",
                          splits[si], r, ex, ell);
            }
        }
        // Key-switch test (change batch to 65) verifies key-aware cal_wait!
        kd.batch = 65u;
        CHECK(bm_gpu_opt_kalman_filter(
                  eng, &kd, (__bridge void *)bF, NULL, (__bridge void *)bH,
                  (__bridge void *)bQ, (__bridge void *)bR, (__bridge void *)bx0,
                  (__bridge void *)bP0, (__bridge void *)bY, NULL,
                  (__bridge void *)bxo, (__bridge void *)bPo, (__bridge void *)bll,
                  NULL) == BM_OK);
        free(ref_x); free(ref_P); free(ref_ll);
        free(F); free(H); free(Q); free(R); free(x0); free(P0); free(Y);
    }

    // Odd-batch QP ADMM HETERO (B=67, n=19, m=33) with extreme 0.01/0.99 + 8-call auto
    {
        uint32_t B = 67u, n = 19u, m = 33u;
        double *P = (double *)malloc((size_t)B * n * n * sizeof(double));
        double *qq = (double *)malloc((size_t)B * n * sizeof(double));
        double *A = (double *)malloc((size_t)B * m * n * sizeof(double));
        double *l = (double *)malloc((size_t)B * m * sizeof(double));
        double *u = (double *)malloc((size_t)B * m * sizeof(double));
        for (uint32_t b = 0u; b < B; b++) {
            make_random_qp_d(&seed, n, m, 0, P + (size_t)b * n * n,
                             qq + (size_t)b * n, A + (size_t)b * m * n,
                             l + (size_t)b * m, u + (size_t)b * m, NULL, NULL);
        }
        id<MTLBuffer> bP = make_buf_f32(dev, P, (size_t)B * n * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bq = make_buf_f32(dev, qq, (size_t)B * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bA = make_buf_f32(dev, A, (size_t)B * m * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bl = make_buf_f32(dev, l, (size_t)B * m, MTLResourceStorageModeShared);
        id<MTLBuffer> bu = make_buf_f32(dev, u, (size_t)B * m, MTLResourceStorageModeShared);
        id<MTLBuffer> bx = make_buf_f32(dev, NULL, (size_t)B * n, MTLResourceStorageModeShared);
        id<MTLBuffer> by = make_buf_f32(dev, NULL, (size_t)B * m, MTLResourceStorageModeShared);
        bm_opt_qp_desc qd = {.batch = B, .n = n, .m = m, .max_iters = 800,
                             .eps_abs = 1e-4, .eps_rel = 1e-4};

        const float splits[] = {0.01f, 0.99f, 0.0f};
        for (size_t si = 0u; si < 3u; si++) {
            CHECK(bm_gpu_opt_set_split(eng, splits[si]) == BM_OK);
            int reps = (splits[si] == 0.0f) ? 8 : 1;
            for (int r = 0; r < reps; r++) {
                CHECK(bm_gpu_opt_qp_admm(
                          eng, &qd, (__bridge void *)bP, (__bridge void *)bq,
                          (__bridge void *)bA, (__bridge void *)bl,
                          (__bridge void *)bu, NULL, NULL, (__bridge void *)bx,
                          (__bridge void *)by, NULL, NULL) == BM_OK);
            }
            for (uint32_t b = 0u; b < B; b++) {
                qp_kkt_metrics km = eval_qp_kkt_f(
                    n, m, (const float *)bP.contents + (size_t)b * n * n,
                    (const float *)bq.contents + (size_t)b * n,
                    (const float *)bA.contents + (size_t)b * m * n,
                    (const float *)bl.contents + (size_t)b * m,
                    (const float *)bu.contents + (size_t)b * m, NULL, NULL,
                    (const float *)bx.contents + (size_t)b * n,
                    (const float *)by.contents + (size_t)b * m);
                CHECK_MSG(km.primal_res < 3e-3 && km.dual_res < 3e-3,
                          "hetero qp split=%.2f b=%u p=%.3e d=%.3e",
                          splits[si], b, km.primal_res, km.dual_res);
            }
        }
        free(P); free(qq); free(A); free(l); free(u);
    }

    // Odd-RHS NNLS HETERO (K=11) + Odd-row L-BFGS-B HETERO (N=2051, D=37)
    {
        uint32_t m = 96u, n = 32u, K = 11u;
        double *A = (double *)malloc((size_t)m * n * sizeof(double));
        double *B = (double *)malloc((size_t)m * K * sizeof(double));
        double *Xd = (double *)malloc((size_t)n * K * sizeof(double));
        for (size_t i = 0u; i < (size_t)m * n; i++) A[i] = rng_sym(&seed) / sqrt((double)m);
        for (size_t i = 0u; i < (size_t)m * K; i++) B[i] = rng_sym(&seed);
        id<MTLBuffer> bA = make_buf_f32(dev, A, (size_t)m * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bB = make_buf_f32(dev, B, (size_t)m * K, MTLResourceStorageModeShared);
        id<MTLBuffer> bX = make_buf_f32(dev, NULL, (size_t)n * K, MTLResourceStorageModeShared);
        bm_opt_nnls_desc nd = {.m = m, .n = n, .k_rhs = K, .max_iters = 800, .tol = 1e-5};
        CHECK(bm_gpu_opt_set_split(eng, 0.01f) == BM_OK);
        CHECK(bm_gpu_opt_nnls(eng, &nd, (__bridge void *)bA, (__bridge void *)bB,
                              (__bridge void *)bX, NULL, NULL) == BM_OK);
        CHECK(bm_gpu_opt_set_split(eng, 0.99f) == BM_OK);
        CHECK(bm_gpu_opt_nnls(eng, &nd, (__bridge void *)bA, (__bridge void *)bB,
                              (__bridge void *)bX, NULL, NULL) == BM_OK);
        for (size_t i = 0u; i < (size_t)n * K; i++) Xd[i] = (double)((const float *)bX.contents)[i];
        CHECK(eval_nnls_kkt_d(m, n, K, A, B, Xd) < 3e-4);
        free(A); free(B); free(Xd);

        uint32_t N = 2051u, D = 37u;
        double *X = (double *)malloc((size_t)N * D * sizeof(double));
        double *y = (double *)malloc(N * sizeof(double));
        for (size_t i = 0u; i < (size_t)N * D; i++) X[i] = rng_sym(&seed) / sqrt((double)D);
        for (uint32_t i = 0u; i < N; i++) y[i] = (X[(size_t)i * D] >= 0.0) ? 1.0 : -1.0;
        id<MTLBuffer> bXl = make_buf_f32(dev, X, (size_t)N * D, MTLResourceStorageModeShared);
        id<MTLBuffer> byl = make_buf_f32(dev, y, N, MTLResourceStorageModeShared);
        id<MTLBuffer> bxo = make_buf_f32(dev, NULL, D, MTLResourceStorageModeShared);
        bm_opt_lbfgsb_desc ld = {.objective = BM_OPT_OBJ_LOGISTIC, .n_samples = N,
                                 .dim = D, .max_iters = 60, .l2_reg = 1e-2, .gtol = 1e-5};
        CHECK(bm_gpu_opt_set_split(eng, 0.0f) == BM_OK);
        CHECK(bm_gpu_opt_lbfgsb(eng, &ld, (__bridge void *)bXl, (__bridge void *)byl,
                                NULL, NULL, NULL, (__bridge void *)bxo, NULL, NULL) == BM_OK);
        double *xd = (double *)malloc(D * sizeof(double));
        for (uint32_t j = 0u; j < D; j++) xd[j] = (double)((const float *)bxo.contents)[j];
        CHECK(eval_lbfgsb_pg_d(&ld, X, y, NULL, NULL, xd, NULL) < 5e-4);
        free(xd); free(X); free(y);
    }

    bm_gpu_opt_free(eng);
}

static int check_canary(const uint8_t *p, size_t off, size_t payload, size_t total)
{
    for (size_t i = 0u; i < off; i++) if (p[i] != 0xA5u) return 0;
    for (size_t i = off + payload; i < total; i++) if (p[i] != 0xA5u) return 0;
    return 1;
}

static void test_hw_encode_chain_and_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_opt *eng = NULL;
    CHECK(bm_gpu_opt_create((__bridge void *)dev, (__bridge void *)q,
                            BM_OPT_GPU, &eng, msg, sizeof msg) == BM_OK);
    if (eng == NULL) return;

    uint64_t seed = 0x105777ull;
    const size_t guard = 64u;
    const size_t offs[5] = {4u, 16u, 64u, 20u, 12u}; // non-zero 4/16/64-byte offsets

    // 1. QP at offset 4
    uint32_t qB = 4u, qn = 12u, qm = 20u;
    double *P = (double *)malloc((size_t)qB * qn * qn * sizeof(double));
    double *qq = (double *)malloc((size_t)qB * qn * sizeof(double));
    double *A = (double *)malloc((size_t)qB * qm * qn * sizeof(double));
    double *l = (double *)malloc((size_t)qB * qm * sizeof(double));
    double *u = (double *)malloc((size_t)qB * qm * sizeof(double));
    for (uint32_t b = 0u; b < qB; b++) {
        make_random_qp_d(&seed, qn, qm, 0, P + b * qn * qn, qq + b * qn,
                         A + b * qm * qn, l + b * qm, u + b * qm, NULL, NULL);
    }
    id<MTLBuffer> bP = make_buf_f32(dev, P, qB * qn * qn, MTLResourceStorageModeShared);
    id<MTLBuffer> bq = make_buf_f32(dev, qq, qB * qn, MTLResourceStorageModeShared);
    id<MTLBuffer> bA = make_buf_f32(dev, A, qB * qm * qn, MTLResourceStorageModeShared);
    id<MTLBuffer> bl = make_buf_f32(dev, l, qB * qm, MTLResourceStorageModeShared);
    id<MTLBuffer> bu = make_buf_f32(dev, u, qB * qm, MTLResourceStorageModeShared);
    size_t qx_pay = qB * qn * sizeof(float);
    size_t qx_tot = offs[0] + qx_pay + guard;
    id<MTLBuffer> bqx = [dev newBufferWithLength:qx_tot options:MTLResourceStorageModeShared];
    memset(bqx.contents, 0xA5, qx_tot);

    // 2. Kalman Filter & Smooth at offsets 16 and 64
    uint32_t kB = 4u, kT = 12u, kn = 8u, km = 4u;
    size_t knn = kn * kn, knm = kn * km, kmm = km * km;
    double *kF = (double *)malloc(kB * knn * sizeof(double));
    double *kH = (double *)malloc(kB * knm * sizeof(double));
    double *kQ = (double *)malloc(kB * knn * sizeof(double));
    double *kR = (double *)malloc(kB * kmm * sizeof(double));
    double *kx0 = (double *)malloc(kB * kn * sizeof(double));
    double *kP0 = (double *)malloc(kB * knn * sizeof(double));
    double *kY = (double *)malloc(kB * kT * km * sizeof(double));
    for (uint32_t b = 0u; b < kB; b++) {
        make_stable_kalman_d(&seed, kn, km, 0u, kT, kF + b * knn, NULL,
                             kH + b * knm, kQ + b * knn, kR + b * kmm,
                             kx0 + b * kn, kP0 + b * knn, kY + b * kT * km,
                             NULL, NULL);
    }
    id<MTLBuffer> bkF = make_buf_f32(dev, kF, kB * knn, MTLResourceStorageModeShared);
    id<MTLBuffer> bkH = make_buf_f32(dev, kH, kB * knm, MTLResourceStorageModeShared);
    id<MTLBuffer> bkQ = make_buf_f32(dev, kQ, kB * knn, MTLResourceStorageModeShared);
    id<MTLBuffer> bkR = make_buf_f32(dev, kR, kB * kmm, MTLResourceStorageModeShared);
    id<MTLBuffer> bkx0 = make_buf_f32(dev, kx0, kB * kn, MTLResourceStorageModeShared);
    id<MTLBuffer> bkP0 = make_buf_f32(dev, kP0, kB * knn, MTLResourceStorageModeShared);
    id<MTLBuffer> bkY = make_buf_f32(dev, kY, kB * kT * km, MTLResourceStorageModeShared);
    size_t kx_pay = kB * kT * kn * sizeof(float);
    size_t kf_tot = offs[1] + kx_pay + guard;
    size_t ks_tot = offs[2] + kx_pay + guard;
    id<MTLBuffer> bkf = [dev newBufferWithLength:kf_tot options:MTLResourceStorageModeShared];
    id<MTLBuffer> bks = [dev newBufferWithLength:ks_tot options:MTLResourceStorageModeShared];
    memset(bkf.contents, 0xA5, kf_tot);
    memset(bks.contents, 0xA5, ks_tot);

    // 3. NNLS at offset 20
    uint32_t nm_r = 48u, nn_c = 16u, nK = 4u;
    double *nA = (double *)malloc(nm_r * nn_c * sizeof(double));
    double *nB = (double *)malloc(nm_r * nK * sizeof(double));
    for (size_t i = 0u; i < nm_r * nn_c; i++) nA[i] = rng_sym(&seed) / sqrt((double)nm_r);
    for (size_t i = 0u; i < nm_r * nK; i++) nB[i] = rng_sym(&seed);
    id<MTLBuffer> bnA = make_buf_f32(dev, nA, nm_r * nn_c, MTLResourceStorageModeShared);
    id<MTLBuffer> bnB = make_buf_f32(dev, nB, nm_r * nK, MTLResourceStorageModeShared);
    size_t nx_pay = nn_c * nK * sizeof(float);
    size_t nx_tot = offs[3] + nx_pay + guard;
    id<MTLBuffer> bnX = [dev newBufferWithLength:nx_tot options:MTLResourceStorageModeShared];
    memset(bnX.contents, 0xA5, nx_tot);

    // 4. L-BFGS-B at offset 12 + exact 16-byte summary_buf at offset 12 with 0xA5 canaries
    uint32_t lD = 4u;
    size_t lx_pay = lD * sizeof(float);
    size_t lx_tot = offs[4] + lx_pay + guard;
    id<MTLBuffer> blX = [dev newBufferWithLength:lx_tot options:MTLResourceStorageModeShared];
    memset(blX.contents, 0xA5, lx_tot);
    size_t lsum_off = 12u;
    size_t lsum_pay = BM_OPT_LBFGSB_SUMMARY_FLOATS * sizeof(float);
    size_t lsum_tot = lsum_off + lsum_pay + guard;
    id<MTLBuffer> blSum = [dev newBufferWithLength:lsum_tot options:MTLResourceStorageModeShared];
    memset(blSum.contents, 0xA5, lsum_tot);

    // Chain ALL 5 _encode calls into ONE SINGLE MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    bm_opt_qp_desc qd = {.batch = qB, .n = qn, .m = qm, .max_iters = 600, .eps_abs = 1e-4, .eps_rel = 1e-4};
    bm_opt_kalman_desc kd = {.batch = kB, .steps = kT, .state_dim = kn, .meas_dim = km, .joseph_form = 1};
    bm_opt_nnls_desc nd = {.m = nm_r, .n = nn_c, .k_rhs = nK, .max_iters = 600, .tol = 1e-5};
    bm_opt_lbfgsb_desc ld = {.objective = BM_OPT_OBJ_ROSENBROCK, .dim = lD, .max_iters = 100, .gtol = 1e-4};

    CHECK(bm_gpu_opt_qp_admm_encode(eng, (__bridge void *)cb, &qd,
              (__bridge void *)bP, 0, (__bridge void *)bq, 0,
              (__bridge void *)bA, 0, (__bridge void *)bl, 0,
              (__bridge void *)bu, 0, NULL, 0, NULL, 0,
              (__bridge void *)bqx, offs[0], NULL, 0) == BM_OK);
    // Reject y_out overlapping l_buf in _encode
    CHECK(bm_gpu_opt_qp_admm_encode(eng, (__bridge void *)cb, &qd,
              (__bridge void *)bP, 0, (__bridge void *)bq, 0,
              (__bridge void *)bA, 0, (__bridge void *)bl, 0,
              (__bridge void *)bu, 0, NULL, 0, NULL, 0,
              (__bridge void *)bqx, offs[0], (__bridge void *)bl, 0) == BM_ERR_ARG);
    CHECK(bm_gpu_opt_kalman_filter_encode(eng, (__bridge void *)cb, &kd,
              (__bridge void *)bkF, 0, NULL, 0, (__bridge void *)bkH, 0,
              (__bridge void *)bkQ, 0, (__bridge void *)bkR, 0,
              (__bridge void *)bkx0, 0, (__bridge void *)bkP0, 0,
              (__bridge void *)bkY, 0, NULL, 0, (__bridge void *)bkf, offs[1],
              NULL, 0, NULL, 0) == BM_OK);
    CHECK(bm_gpu_opt_kalman_smooth_encode(eng, (__bridge void *)cb, &kd,
              (__bridge void *)bkF, 0, NULL, 0, (__bridge void *)bkH, 0,
              (__bridge void *)bkQ, 0, (__bridge void *)bkR, 0,
              (__bridge void *)bkx0, 0, (__bridge void *)bkP0, 0,
              (__bridge void *)bkY, 0, NULL, 0, (__bridge void *)bks, offs[2],
              NULL, 0, NULL, 0) == BM_OK);
    CHECK(bm_gpu_opt_nnls_encode(eng, (__bridge void *)cb, &nd,
              (__bridge void *)bnA, 0, (__bridge void *)bnB, 0,
              (__bridge void *)bnX, offs[3]) == BM_OK);
    CHECK(bm_gpu_opt_lbfgsb_encode(eng, (__bridge void *)cb, &ld,
              NULL, 0, NULL, 0, NULL, 0, NULL, 0, NULL, 0,
              (__bridge void *)blX, offs[4], (__bridge void *)blSum, lsum_off) == BM_OK);

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    CHECK(check_canary((const uint8_t *)bqx.contents, offs[0], qx_pay, qx_tot));
    CHECK(check_canary((const uint8_t *)bkf.contents, offs[1], kx_pay, kf_tot));
    CHECK(check_canary((const uint8_t *)bks.contents, offs[2], kx_pay, ks_tot));
    CHECK(check_canary((const uint8_t *)bnX.contents, offs[3], nx_pay, nx_tot));
    CHECK(check_canary((const uint8_t *)blX.contents, offs[4], lx_pay, lx_tot));
    CHECK(check_canary((const uint8_t *)blSum.contents, lsum_off, lsum_pay, lsum_tot));

    // Spot-verify chained results are finite & optimal
    const float *lx_p = (const float *)((const uint8_t *)blX.contents + offs[4]);
    for (uint32_t j = 0u; j < lD; j++) CHECK(fabsf(lx_p[j] - 1.0f) < 1e-2f);
    const float *lsum_p = (const float *)((const uint8_t *)blSum.contents + lsum_off);
    CHECK(isfinite(lsum_p[0]) && lsum_p[0] < 1e-3f && isfinite(lsum_p[1]) &&
          lsum_p[2] > 0.0f && lsum_p[3] >= 0.5f);

    free(P); free(qq); free(A); free(l); free(u);
    free(kF); free(kH); free(kQ); free(kR); free(kx0); free(kP0); free(kY);
    free(nA); free(nB);
    bm_gpu_opt_free(eng);
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_opt *e_cpu = NULL, *e_het = NULL, *e_gpu = NULL, *e_auto = NULL;
    CHECK(bm_gpu_opt_create((__bridge void *)dev, (__bridge void *)q, BM_OPT_CPU, &e_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_opt_create((__bridge void *)dev, (__bridge void *)q, BM_OPT_HETERO, &e_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_opt_create((__bridge void *)dev, (__bridge void *)q, BM_OPT_GPU, &e_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_opt_create((__bridge void *)dev, (__bridge void *)q, BM_OPT_AUTO, &e_auto, msg, sizeof msg) == BM_OK);

    uint64_t seed = 0x105888ull;

    // 1. QP: test EVERY ONE of the 9 active slots (P, q, A, l, u, lb, ub, x, y)
    {
        uint32_t B = 4u, n = 8u, m = 12u;
        double P[4 * 64], qq[4 * 8], A[4 * 96], l[4 * 12], u[4 * 12], lb[4 * 8], ub[4 * 8];
        for (uint32_t b = 0u; b < B; b++) {
            make_random_qp_d(&seed, n, m, 0, P + b * 64, qq + b * 8, A + b * 96,
                             l + b * 12, u + b * 12, lb + b * 8, ub + b * 8);
        }
        id<MTLBuffer> sh[9] = {
            make_buf_f32(dev, P, B * 64, MTLResourceStorageModeShared),
            make_buf_f32(dev, qq, B * 8, MTLResourceStorageModeShared),
            make_buf_f32(dev, A, B * 96, MTLResourceStorageModeShared),
            make_buf_f32(dev, l, B * 12, MTLResourceStorageModeShared),
            make_buf_f32(dev, u, B * 12, MTLResourceStorageModeShared),
            make_buf_f32(dev, lb, B * 8, MTLResourceStorageModeShared),
            make_buf_f32(dev, ub, B * 8, MTLResourceStorageModeShared),
            make_buf_f32(dev, NULL, B * 8, MTLResourceStorageModeShared),
            make_buf_f32(dev, NULL, B * 12, MTLResourceStorageModeShared),
        };
        id<MTLBuffer> pr[9] = {
            make_buf_f32(dev, P, B * 64, MTLResourceStorageModePrivate),
            make_buf_f32(dev, qq, B * 8, MTLResourceStorageModePrivate),
            make_buf_f32(dev, A, B * 96, MTLResourceStorageModePrivate),
            make_buf_f32(dev, l, B * 12, MTLResourceStorageModePrivate),
            make_buf_f32(dev, u, B * 12, MTLResourceStorageModePrivate),
            make_buf_f32(dev, lb, B * 8, MTLResourceStorageModePrivate),
            make_buf_f32(dev, ub, B * 8, MTLResourceStorageModePrivate),
            make_buf_f32(dev, NULL, B * 8, MTLResourceStorageModePrivate),
            make_buf_f32(dev, NULL, B * 12, MTLResourceStorageModePrivate),
        };
        bm_opt_qp_desc qd = {.batch = B, .n = n, .m = m, .max_iters = 400};
        for (int s = 0; s < 9; s++) {
            id<MTLBuffer> a[9];
            for (int k = 0; k < 9; k++) a[k] = (k == s) ? pr[k] : sh[k];
            CHECK(bm_gpu_opt_qp_admm(e_cpu, &qd, (__bridge void *)a[0], (__bridge void *)a[1],
                      (__bridge void *)a[2], (__bridge void *)a[3], (__bridge void *)a[4],
                      (__bridge void *)a[5], (__bridge void *)a[6], (__bridge void *)a[7],
                      (__bridge void *)a[8], NULL, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_opt_qp_admm(e_het, &qd, (__bridge void *)a[0], (__bridge void *)a[1],
                      (__bridge void *)a[2], (__bridge void *)a[3], (__bridge void *)a[4],
                      (__bridge void *)a[5], (__bridge void *)a[6], (__bridge void *)a[7],
                      (__bridge void *)a[8], NULL, NULL) == BM_ERR_ARG);
        }
        // All-private succeeds cleanly under GPU and AUTO!
        CHECK(bm_gpu_opt_qp_admm(e_gpu, &qd, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3], (__bridge void *)pr[4],
                  (__bridge void *)pr[5], (__bridge void *)pr[6], (__bridge void *)pr[7],
                  (__bridge void *)pr[8], NULL, NULL) == BM_OK);
        CHECK(bm_gpu_opt_qp_admm(e_auto, &qd, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3], (__bridge void *)pr[4],
                  (__bridge void *)pr[5], (__bridge void *)pr[6], (__bridge void *)pr[7],
                  (__bridge void *)pr[8], NULL, NULL) == BM_OK);
        float x_back[32];
        copy_priv_to_host(dev, q, pr[7], x_back, 32);
        CHECK(isfinite(x_back[0]));
    }

    // 2. Kalman Filter & Smooth: EVERY ONE of the 12 active slots
    {
        uint32_t B = 2u, T = 6u, n = 4u, m = 2u, p = 2u;
        double F[32], G[16], H[16], Q[32], R[8], x0[8], P0[32], Y[24], U[24];
        for (uint32_t b = 0u; b < B; b++) {
            make_stable_kalman_d(&seed, n, m, p, T, F + b * 16, G + b * 8,
                                 H + b * 8, Q + b * 16, R + b * 4, x0 + b * 4,
                                 P0 + b * 16, Y + b * 12, U + b * 12, NULL);
        }
        id<MTLBuffer> sh[12] = {
            make_buf_f32(dev, F, 32, MTLResourceStorageModeShared),
            make_buf_f32(dev, G, 16, MTLResourceStorageModeShared),
            make_buf_f32(dev, H, 16, MTLResourceStorageModeShared),
            make_buf_f32(dev, Q, 32, MTLResourceStorageModeShared),
            make_buf_f32(dev, R, 8, MTLResourceStorageModeShared),
            make_buf_f32(dev, x0, 8, MTLResourceStorageModeShared),
            make_buf_f32(dev, P0, 32, MTLResourceStorageModeShared),
            make_buf_f32(dev, Y, 24, MTLResourceStorageModeShared),
            make_buf_f32(dev, U, 24, MTLResourceStorageModeShared),
            make_buf_f32(dev, NULL, 48, MTLResourceStorageModeShared),
            make_buf_f32(dev, NULL, 32, MTLResourceStorageModeShared),
            make_buf_f32(dev, NULL, 2, MTLResourceStorageModeShared),
        };
        id<MTLBuffer> pr[12] = {
            make_buf_f32(dev, F, 32, MTLResourceStorageModePrivate),
            make_buf_f32(dev, G, 16, MTLResourceStorageModePrivate),
            make_buf_f32(dev, H, 16, MTLResourceStorageModePrivate),
            make_buf_f32(dev, Q, 32, MTLResourceStorageModePrivate),
            make_buf_f32(dev, R, 8, MTLResourceStorageModePrivate),
            make_buf_f32(dev, x0, 8, MTLResourceStorageModePrivate),
            make_buf_f32(dev, P0, 32, MTLResourceStorageModePrivate),
            make_buf_f32(dev, Y, 24, MTLResourceStorageModePrivate),
            make_buf_f32(dev, U, 24, MTLResourceStorageModePrivate),
            make_buf_f32(dev, NULL, 48, MTLResourceStorageModePrivate),
            make_buf_f32(dev, NULL, 32, MTLResourceStorageModePrivate),
            make_buf_f32(dev, NULL, 2, MTLResourceStorageModePrivate),
        };
        bm_opt_kalman_desc kd = {.batch = B, .steps = T, .state_dim = n,
                                 .meas_dim = m, .ctrl_dim = p, .joseph_form = 1};
        for (int s = 0; s < 12; s++) {
            id<MTLBuffer> a[12];
            for (int k = 0; k < 12; k++) a[k] = (k == s) ? pr[k] : sh[k];
            CHECK(bm_gpu_opt_kalman_filter(e_cpu, &kd, (__bridge void *)a[0], (__bridge void *)a[1],
                      (__bridge void *)a[2], (__bridge void *)a[3], (__bridge void *)a[4],
                      (__bridge void *)a[5], (__bridge void *)a[6], (__bridge void *)a[7],
                      (__bridge void *)a[8], (__bridge void *)a[9], (__bridge void *)a[10],
                      (__bridge void *)a[11], NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_opt_kalman_filter(e_het, &kd, (__bridge void *)a[0], (__bridge void *)a[1],
                      (__bridge void *)a[2], (__bridge void *)a[3], (__bridge void *)a[4],
                      (__bridge void *)a[5], (__bridge void *)a[6], (__bridge void *)a[7],
                      (__bridge void *)a[8], (__bridge void *)a[9], (__bridge void *)a[10],
                      (__bridge void *)a[11], NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_opt_kalman_smooth(e_het, &kd, (__bridge void *)a[0], (__bridge void *)a[1],
                      (__bridge void *)a[2], (__bridge void *)a[3], (__bridge void *)a[4],
                      (__bridge void *)a[5], (__bridge void *)a[6], (__bridge void *)a[7],
                      (__bridge void *)a[8], (__bridge void *)a[9], (__bridge void *)a[10],
                      (__bridge void *)a[11], NULL) == BM_ERR_ARG);
        }
        CHECK(bm_gpu_opt_kalman_filter(e_auto, &kd, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3], (__bridge void *)pr[4],
                  (__bridge void *)pr[5], (__bridge void *)pr[6], (__bridge void *)pr[7],
                  (__bridge void *)pr[8], (__bridge void *)pr[9], (__bridge void *)pr[10],
                  (__bridge void *)pr[11], NULL) == BM_OK);
        CHECK(bm_gpu_opt_kalman_smooth(e_gpu, &kd, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3], (__bridge void *)pr[4],
                  (__bridge void *)pr[5], (__bridge void *)pr[6], (__bridge void *)pr[7],
                  (__bridge void *)pr[8], (__bridge void *)pr[9], (__bridge void *)pr[10],
                  (__bridge void *)pr[11], NULL) == BM_OK);
    }

    // 3. NNLS: 3 slots; L-BFGS-B: 6 slots
    {
        double A[32 * 8], B[32 * 2];
        for (int i = 0; i < 256; i++) A[i] = rng_sym(&seed);
        for (int i = 0; i < 64; i++) B[i] = rng_sym(&seed);
        id<MTLBuffer> sh[3] = {
            make_buf_f32(dev, A, 256, MTLResourceStorageModeShared),
            make_buf_f32(dev, B, 64, MTLResourceStorageModeShared),
            make_buf_f32(dev, NULL, 16, MTLResourceStorageModeShared),
        };
        id<MTLBuffer> pr[3] = {
            make_buf_f32(dev, A, 256, MTLResourceStorageModePrivate),
            make_buf_f32(dev, B, 64, MTLResourceStorageModePrivate),
            make_buf_f32(dev, NULL, 16, MTLResourceStorageModePrivate),
        };
        bm_opt_nnls_desc nd = {.m = 32, .n = 8, .k_rhs = 2, .max_iters = 200};
        for (int s = 0; s < 3; s++) {
            id<MTLBuffer> a[3];
            for (int k = 0; k < 3; k++) a[k] = (k == s) ? pr[k] : sh[k];
            CHECK(bm_gpu_opt_nnls(e_cpu, &nd, (__bridge void *)a[0], (__bridge void *)a[1],
                                  (__bridge void *)a[2], NULL, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_opt_nnls(e_het, &nd, (__bridge void *)a[0], (__bridge void *)a[1],
                                  (__bridge void *)a[2], NULL, NULL) == BM_ERR_ARG);
        }
        CHECK(bm_gpu_opt_nnls(e_auto, &nd, (__bridge void *)pr[0], (__bridge void *)pr[1],
                              (__bridge void *)pr[2], NULL, NULL) == BM_OK);

        double X[64 * 8], y[64], lb[8], ub[8], xi[8];
        for (int i = 0; i < 512; i++) X[i] = rng_sym(&seed);
        for (int i = 0; i < 64; i++) y[i] = (i & 1) ? 1.0 : -1.0;
        for (int i = 0; i < 8; i++) { lb[i] = -0.5; ub[i] = 0.5; xi[i] = 0.0; }
        id<MTLBuffer> lsh[6] = {
            make_buf_f32(dev, X, 512, MTLResourceStorageModeShared),
            make_buf_f32(dev, y, 64, MTLResourceStorageModeShared),
            make_buf_f32(dev, lb, 8, MTLResourceStorageModeShared),
            make_buf_f32(dev, ub, 8, MTLResourceStorageModeShared),
            make_buf_f32(dev, xi, 8, MTLResourceStorageModeShared),
            make_buf_f32(dev, NULL, 8, MTLResourceStorageModeShared),
        };
        id<MTLBuffer> lpr[6] = {
            make_buf_f32(dev, X, 512, MTLResourceStorageModePrivate),
            make_buf_f32(dev, y, 64, MTLResourceStorageModePrivate),
            make_buf_f32(dev, lb, 8, MTLResourceStorageModePrivate),
            make_buf_f32(dev, ub, 8, MTLResourceStorageModePrivate),
            make_buf_f32(dev, xi, 8, MTLResourceStorageModePrivate),
            make_buf_f32(dev, NULL, 8, MTLResourceStorageModePrivate),
        };
        bm_opt_lbfgsb_desc ld = {.objective = BM_OPT_OBJ_LOGISTIC, .n_samples = 64,
                                 .dim = 8, .max_iters = 30, .l2_reg = 0.1};
        for (int s = 0; s < 6; s++) {
            id<MTLBuffer> a[6];
            for (int k = 0; k < 6; k++) a[k] = (k == s) ? lpr[k] : lsh[k];
            CHECK(bm_gpu_opt_lbfgsb(e_cpu, &ld, (__bridge void *)a[0], (__bridge void *)a[1],
                      (__bridge void *)a[2], (__bridge void *)a[3], (__bridge void *)a[4],
                      (__bridge void *)a[5], NULL, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_opt_lbfgsb(e_het, &ld, (__bridge void *)a[0], (__bridge void *)a[1],
                      (__bridge void *)a[2], (__bridge void *)a[3], (__bridge void *)a[4],
                      (__bridge void *)a[5], NULL, NULL) == BM_ERR_ARG);
        }
        bm_opt_lbfgsb_info linfo = {0};
        CHECK(bm_gpu_opt_lbfgsb(e_auto, &ld, (__bridge void *)lpr[0], (__bridge void *)lpr[1],
                  (__bridge void *)lpr[2], (__bridge void *)lpr[3], (__bridge void *)lpr[4],
                  (__bridge void *)lpr[5], &linfo, NULL) == BM_OK);
        CHECK(isfinite(linfo.final_obj));
    }

    bm_gpu_opt_free(e_cpu);
    bm_gpu_opt_free(e_het);
    bm_gpu_opt_free(e_gpu);
    bm_gpu_opt_free(e_auto);
}

static void test_hw_apple_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    // Verify L-BFGS-B Logistic objective & gradient parity vs Apple MPSGraph!
    uint64_t seed = 0x105999ull;
    uint32_t N = 256u, D = 16u;
    double *X = (double *)malloc((size_t)N * D * sizeof(double));
    double *y = (double *)malloc(N * sizeof(double));
    for (size_t i = 0u; i < (size_t)N * D; i++) X[i] = rng_sym(&seed) / sqrt((double)D);
    for (uint32_t i = 0u; i < N; i++) y[i] = (X[(size_t)i * D] >= 0.0) ? 1.0 : -1.0;

    id<MTLBuffer> bX = make_buf_f32(dev, X, (size_t)N * D, MTLResourceStorageModeShared);
    id<MTLBuffer> by = make_buf_f32(dev, y, N, MTLResourceStorageModeShared);
    id<MTLBuffer> bxo = make_buf_f32(dev, NULL, D, MTLResourceStorageModeShared);

    char msg[256] = "";
    bm_gpu_opt *eng = NULL;
    CHECK(bm_gpu_opt_create((__bridge void *)dev, (__bridge void *)q, BM_OPT_GPU,
                            &eng, msg, sizeof msg) == BM_OK);
    bm_opt_lbfgsb_desc ld = {.objective = BM_OPT_OBJ_LOGISTIC, .n_samples = N,
                             .dim = D, .max_iters = 80, .l2_reg = 0.05, .gtol = 1e-5};
    bm_opt_lbfgsb_info info = {0};
    CHECK(bm_gpu_opt_lbfgsb(eng, &ld, (__bridge void *)bX, (__bridge void *)by,
                            NULL, NULL, NULL, (__bridge void *)bxo, &info, NULL) == BM_OK);

    // Evaluate gradient at our solution via MPSGraph autograd!
    MPSGraph *g = [[MPSGraph alloc] init];
    MPSGraphTensor *tX = [g placeholderWithShape:@[@(N), @(D)] dataType:MPSDataTypeFloat32 name:@"X"];
    MPSGraphTensor *ty = [g placeholderWithShape:@[@(N), @1] dataType:MPSDataTypeFloat32 name:@"y"];
    MPSGraphTensor *tw = [g placeholderWithShape:@[@(D), @1] dataType:MPSDataTypeFloat32 name:@"w"];
    MPSGraphTensor *tz = [g matrixMultiplicationWithPrimaryTensor:tX secondaryTensor:tw name:nil];
    MPSGraphTensor *tm = [g multiplicationWithPrimaryTensor:ty secondaryTensor:tz name:nil];
    MPSGraphTensor *tneg = [g negativeWithTensor:tm name:nil];
    MPSGraphTensor *tpos = [g reLUWithTensor:tneg name:nil];
    MPSGraphTensor *tabs = [g absoluteWithTensor:tneg name:nil];
    MPSGraphTensor *texp = [g exponentWithTensor:[g negativeWithTensor:tabs name:nil] name:nil];
    MPSGraphTensor *tone = [g constantWithScalar:1.0 dataType:MPSDataTypeFloat32];
    MPSGraphTensor *tloss_vec = [g additionWithPrimaryTensor:tpos
                                             secondaryTensor:[g logarithmWithTensor:[g additionWithPrimaryTensor:tone
                                                                                                 secondaryTensor:texp
                                                                                                            name:nil]
                                                                               name:nil]
                                                        name:nil];
    MPSGraphTensor *tmean = [g meanOfTensor:tloss_vec axes:@[@0, @1] name:nil];
    MPSGraphTensor *tw2 = [g reductionSumWithTensor:[g squareWithTensor:tw name:nil] axes:@[@0, @1] name:nil];
    MPSGraphTensor *treg = [g multiplicationWithPrimaryTensor:tw2
                                              secondaryTensor:[g constantWithScalar:0.025 dataType:MPSDataTypeFloat32]
                                                         name:nil];
    MPSGraphTensor *tf = [g additionWithPrimaryTensor:tmean secondaryTensor:treg name:nil];
    NSDictionary<MPSGraphTensor *, MPSGraphTensor *> *grads = [g gradientForPrimaryTensor:tf withTensors:@[tw] name:nil];
    MPSGraphTensor *tgw = grads[tw];

    MPSGraphTensorData *dX = [[MPSGraphTensorData alloc] initWithMTLBuffer:bX shape:@[@(N), @(D)] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dy = [[MPSGraphTensorData alloc] initWithMTLBuffer:by shape:@[@(N), @1] dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *dw = [[MPSGraphTensorData alloc] initWithMTLBuffer:bxo shape:@[@(D), @1] dataType:MPSDataTypeFloat32];
    NSDictionary *res = [g runWithMTLCommandQueue:q feeds:@{tX: dX, ty: dy, tw: dw}
                                    targetTensors:@[tf, tgw] targetOperations:nil];
    float mps_f = 0.0f;
    float mps_g[16] = {0};
    [[res[tf] mpsndarray] readBytes:&mps_f strideBytes:NULL];
    [[res[tgw] mpsndarray] readBytes:mps_g strideBytes:NULL];
    float max_g = 0.0f;
    for (uint32_t j = 0u; j < D; j++) {
        if (fabsf(mps_g[j]) > max_g) max_g = fabsf(mps_g[j]);
    }
    CHECK_MSG(fabs(info.final_obj - (double)mps_f) < 1e-4 && max_g < 1e-4f,
              "MPSGraph logistic parity df=%.3e max_g=%.3e",
              fabs(info.final_obj - (double)mps_f), max_g);

    // Cross-check Accelerate $NEWLAPACK dpotrf_ parity on unconstrained QP
    uint32_t n = 16u;
    double P[256], qq[16], x_ours[16], L_acc[256], x_acc[16];
    make_random_qp_d(&seed, n, 0u, 0, P, qq, NULL, NULL, NULL, NULL, NULL);
    bm_opt_qp_desc qd = {.batch = 1, .n = n, .m = 0};
    CHECK(bm_cpu_opt_qp_admm_f64(&qd, P, qq, NULL, NULL, NULL, NULL, NULL,
                                 x_ours, NULL, NULL, 0u) == BM_OK);
    memcpy(L_acc, P, sizeof P);
    for (uint32_t i = 0u; i < n; i++) x_acc[i] = -qq[i];
    __LAPACK_int nn = (__LAPACK_int)n, nrhs = 1, lap_info = 0;
    char uplo = 'L';
    dpotrf_(&uplo, &nn, L_acc, &nn, &lap_info);
    dpotrs_(&uplo, &nn, &nrhs, L_acc, &nn, x_acc, &nn, &lap_info);
    double max_diff = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double d = fabs(x_ours[i] - x_acc[i]);
        if (d > max_diff) max_diff = d;
    }
    CHECK_MSG(max_diff < 1e-12, "Accelerate dpotrf QP parity diff=%.3e", max_diff);

    free(X); free(y);
    bm_gpu_opt_free(eng);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_opt *eng_gpu;
    bm_gpu_opt *eng_het;
    uint32_t tid;
    int bad;
} hw_tsan_arg;

static void *hw_tsan_thread(void *varg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)varg;
    uint64_t seed = 0x777700ull + a->tid * 131ull;
    @autoreleasepool {
        // Private buffers per thread, shared eng_gpu & eng_het handles!
        uint32_t B = 64u, n = 16u, m = 8u, T = 8u;
        size_t nn = 256u, nm = 128u, mm = 64u;
        double *F = (double *)malloc(B * nn * sizeof(double));
        double *H = (double *)malloc(B * nm * sizeof(double));
        double *Q = (double *)malloc(B * nn * sizeof(double));
        double *R = (double *)malloc(B * mm * sizeof(double));
        double *x0 = (double *)malloc(B * n * sizeof(double));
        double *P0 = (double *)malloc(B * nn * sizeof(double));
        double *Y = (double *)malloc(B * T * m * sizeof(double));
        for (uint32_t b = 0u; b < B; b++) {
            make_stable_kalman_d(&seed, n, m, 0u, T, F + b * nn, NULL, H + b * nm,
                                 Q + b * nn, R + b * mm, x0 + b * n, P0 + b * nn,
                                 Y + b * T * m, NULL, NULL);
        }
        id<MTLBuffer> bF = make_buf_f32(a->dev, F, B * nn, MTLResourceStorageModeShared);
        id<MTLBuffer> bH = make_buf_f32(a->dev, H, B * nm, MTLResourceStorageModeShared);
        id<MTLBuffer> bQ = make_buf_f32(a->dev, Q, B * nn, MTLResourceStorageModeShared);
        id<MTLBuffer> bR = make_buf_f32(a->dev, R, B * mm, MTLResourceStorageModeShared);
        id<MTLBuffer> bx0 = make_buf_f32(a->dev, x0, B * n, MTLResourceStorageModeShared);
        id<MTLBuffer> bP0 = make_buf_f32(a->dev, P0, B * nn, MTLResourceStorageModeShared);
        id<MTLBuffer> bY = make_buf_f32(a->dev, Y, B * T * m, MTLResourceStorageModeShared);
        id<MTLBuffer> bxo = make_buf_f32(a->dev, NULL, B * T * n, MTLResourceStorageModeShared);
        bm_opt_kalman_desc kd = {.batch = B, .steps = T, .state_dim = n,
                                 .meas_dim = m, .joseph_form = 1};

        for (int rep = 0; rep < 3; rep++) {
            if (bm_gpu_opt_kalman_filter(a->eng_gpu, &kd, (__bridge void *)bF, NULL,
                    (__bridge void *)bH, (__bridge void *)bQ, (__bridge void *)bR,
                    (__bridge void *)bx0, (__bridge void *)bP0, (__bridge void *)bY,
                    NULL, (__bridge void *)bxo, NULL, NULL, NULL) != BM_OK) a->bad++;
            if (bm_gpu_opt_kalman_filter(a->eng_het, &kd, (__bridge void *)bF, NULL,
                    (__bridge void *)bH, (__bridge void *)bQ, (__bridge void *)bR,
                    (__bridge void *)bx0, (__bridge void *)bP0, (__bridge void *)bY,
                    NULL, (__bridge void *)bxo, NULL, NULL, NULL) != BM_OK) a->bad++;
            // Also stress concurrent composable _encode on shared eng_gpu!
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_opt_kalman_filter_encode(a->eng_gpu, (__bridge void *)cb, &kd,
                    (__bridge void *)bF, 0, NULL, 0, (__bridge void *)bH, 0,
                    (__bridge void *)bQ, 0, (__bridge void *)bR, 0,
                    (__bridge void *)bx0, 0, (__bridge void *)bP0, 0,
                    (__bridge void *)bY, 0, NULL, 0, (__bridge void *)bxo, 0,
                    NULL, 0, NULL, 0) != BM_OK) a->bad++;
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) a->bad++;
        }
        free(F); free(H); free(Q); free(R); free(x0); free(P0); free(Y);
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_opt *eng_gpu = NULL, *eng_het = NULL;
    CHECK(bm_gpu_opt_create((__bridge void *)dev, (__bridge void *)q, BM_OPT_GPU,
                            &eng_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_opt_create((__bridge void *)dev, (__bridge void *)q, BM_OPT_HETERO,
                            &eng_het, msg, sizeof msg) == BM_OK);
    if (!eng_gpu || !eng_het) return;

    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (hw_tsan_arg){dev, q, eng_gpu, eng_het, i, 0};
        CHECK(pthread_create(&th[i], NULL, hw_tsan_thread, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].bad == 0);
    }
    bm_gpu_opt_free(eng_gpu);
    bm_gpu_opt_free(eng_het);
}

static void test_cpu_edge_regressions(void)
{
    // 1. RTS smoother with store_all_P=1 and P_out=NULL (both f32 and f64)
    {
        const uint32_t B = 2u, n = 4u, m = 2u, T = 8u;
        float F[2 * 16], H[2 * 8], Q[2 * 16], R[2 * 4], x0[2 * 4], P0[2 * 16], Y[2 * 16];
        double Fd[2 * 16], Hd[2 * 8], Qd[2 * 16], Rd[2 * 4], x0d[2 * 4], P0d[2 * 16], Yd[2 * 16];
        uint64_t ks = 0x7711ull;
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = 0u; j < n; j++) {
                    F[b * 16u + i * 4u + j] = (float)((i == j ? 0.85 : 0.0) + 0.04 * rng_sym(&ks));
                    Q[b * 16u + i * 4u + j] = (i == j) ? 0.1f : 0.0f;
                    P0[b * 16u + i * 4u + j] = (i == j) ? 0.5f : 0.0f;
                }
                x0[b * 4u + i] = (float)(0.4 * rng_sym(&ks));
            }
            for (uint32_t i = 0u; i < m; i++) {
                for (uint32_t j = 0u; j < n; j++) {
                    H[b * 8u + i * 4u + j] = (float)((i == j ? 1.0 : 0.0) + 0.1 * rng_sym(&ks));
                }
                for (uint32_t j = 0u; j < m; j++) R[b * 4u + i * 2u + j] = (i == j) ? 0.15f : 0.0f;
            }
            for (uint32_t t = 0u; t < T * m; t++) Y[b * 16u + t] = (float)(0.5 * rng_sym(&ks));
        }
        for (size_t i = 0u; i < 32u; i++) { Fd[i] = F[i]; Qd[i] = Q[i]; P0d[i] = P0[i]; }
        for (size_t i = 0u; i < 16u; i++) { Hd[i] = H[i]; Yd[i] = Y[i]; }
        for (size_t i = 0u; i < 8u; i++) { Rd[i] = R[i]; x0d[i] = x0[i]; }
        bm_opt_kalman_desc kd = {.batch = B, .steps = T, .state_dim = n, .meas_dim = m,
                                 .ctrl_dim = 0u, .shared_model = 0u, .joseph_form = 1u, .store_all_P = 1u};
        float xo_a[2 * 32], xo_b[2 * 32], Po_a[2 * 8 * 16];
        double xod_a[2 * 32], xod_b[2 * 32], Pod_a[2 * 8 * 16];
        CHECK(bm_cpu_opt_kalman_smooth(&kd, F, NULL, H, Q, R, x0, P0, Y, NULL, xo_a, Po_a, NULL, 2u) == BM_OK);
        CHECK(bm_cpu_opt_kalman_smooth(&kd, F, NULL, H, Q, R, x0, P0, Y, NULL, xo_b, NULL, NULL, 2u) == BM_OK);
        CHECK(bm_cpu_opt_kalman_smooth_f64(&kd, Fd, NULL, Hd, Qd, Rd, x0d, P0d, Yd, NULL, xod_a, Pod_a, NULL, 2u) == BM_OK);
        CHECK(bm_cpu_opt_kalman_smooth_f64(&kd, Fd, NULL, Hd, Qd, Rd, x0d, P0d, Yd, NULL, xod_b, NULL, NULL, 2u) == BM_OK);
        for (size_t i = 0u; i < 64u; i++) {
            CHECK(fabsf(xo_a[i] - xo_b[i]) < 1e-6f);
            CHECK(fabs(xod_a[i] - xod_b[i]) < 1e-12);
        }
    }
    // 2. Odd-dimension NNLS BPP (n=53 -> trailing SME2 SYRK block cols <= 8)
    {
        const uint32_t m = 128u, n = 53u, K = 4u;
        double *A = (double *)malloc((size_t)m * n * sizeof(double));
        double *B = (double *)malloc((size_t)m * K * sizeof(double));
        double *X = (double *)calloc((size_t)n * K, sizeof(double));
        uint64_t s = 0x5353ull;
        for (size_t i = 0u; i < (size_t)m * n; i++) A[i] = rng_sym(&s) / sqrt((double)m);
        for (size_t j = 0u; j < K; j++) {
            for (size_t i = 0u; i < m; i++) {
                double v = 0.0;
                for (size_t c = 0u; c < n; c++) v += A[i * n + c] * (c < 49u ? (0.3 + 0.01 * (double)c) : 0.0);
                B[i * K + j] = v + 0.01 * rng_sym(&s);
            }
        }
        bm_opt_nnls_desc nd = {.m = m, .n = n, .k_rhs = K, .max_iters = 0u, .tol = 1e-10};
        bm_opt_nnls_info info = {0};
        CHECK(bm_cpu_opt_nnls_f64(&nd, A, B, X, &info, 4u) == BM_OK);
        CHECK(info.converged_rhs == K);
        double worst = eval_nnls_kkt_d(m, n, K, A, B, X);
        CHECK(worst <= 1e-8);
        free(A); free(B); free(X);
    }
}

static void test_hw_qp_reg_and_fallback(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_opt *eng = NULL;
    CHECK(bm_gpu_opt_create((__bridge void *)dev, (__bridge void *)q, BM_OPT_GPU,
                            &eng, msg, sizeof msg) == BM_OK);
    if (!eng) return;

    // Exercise qp_admm_reg32 (n=32,m=64), qp_admm_reg64 (n=64,m=128), and qp_admm_sg64 fallback (n=64,m=144)
    const uint32_t cfgs[3][3] = {
        {32u, 32u, 64u},
        {64u, 64u, 128u},
        {16u, 64u, 144u},
    };
    for (int ci = 0; ci < 3; ci++) {
        uint32_t B = cfgs[ci][0], n = cfgs[ci][1], m = cfgs[ci][2];
        size_t p_n = (size_t)B * n * n, q_n = (size_t)B * n;
        size_t a_n = (size_t)B * m * n, m_n = (size_t)B * m;
        id<MTLBuffer> bP = [dev newBufferWithLength:p_n * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bq = [dev newBufferWithLength:q_n * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bA = [dev newBufferWithLength:a_n * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bl = [dev newBufferWithLength:m_n * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bu = [dev newBufferWithLength:m_n * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> blb = [dev newBufferWithLength:q_n * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bub = [dev newBufferWithLength:q_n * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx = [dev newBufferWithLength:q_n * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> by = [dev newBufferWithLength:m_n * 4u options:MTLResourceStorageModeShared];
        double *Pd = (double *)malloc((size_t)n * n * sizeof(double));
        double *qd_v = (double *)malloc(n * sizeof(double));
        double *Ad = (double *)malloc((size_t)m * n * sizeof(double));
        double *ld = (double *)malloc(m * sizeof(double));
        double *ud = (double *)malloc(m * sizeof(double));
        double *lbd = (double *)malloc(n * sizeof(double));
        double *ubd = (double *)malloc(n * sizeof(double));
        uint64_t seed = 0x9901ull + (uint64_t)ci * 17ull;
        for (uint32_t b = 0u; b < B; b++) {
            make_random_qp_d(&seed, n, m, 0, Pd, qd_v, Ad, ld, ud, lbd, ubd);
            float *Pf = (float *)bP.contents + (size_t)b * n * n;
            float *qf = (float *)bq.contents + (size_t)b * n;
            float *Af = (float *)bA.contents + (size_t)b * m * n;
            float *lf = (float *)bl.contents + (size_t)b * m;
            float *uf = (float *)bu.contents + (size_t)b * m;
            float *lbf = (float *)blb.contents + (size_t)b * n;
            float *ubf = (float *)bub.contents + (size_t)b * n;
            for (size_t i = 0u; i < (size_t)n * n; i++) Pf[i] = (float)Pd[i];
            for (size_t i = 0u; i < (size_t)m * n; i++) Af[i] = (float)Ad[i];
            for (uint32_t i = 0u; i < n; i++) {
                qf[i] = (float)qd_v[i]; lbf[i] = (float)lbd[i]; ubf[i] = (float)ubd[i];
            }
            for (uint32_t i = 0u; i < m; i++) { lf[i] = (float)ld[i]; uf[i] = (float)ud[i]; }
        }
        free(Pd); free(qd_v); free(Ad); free(ld); free(ud); free(lbd); free(ubd);
        bm_opt_qp_desc qd = {.batch = B, .n = n, .m = m, .shared_pa = 0u,
                             .max_iters = 400u, .check_interval = 25u,
                             .adaptive_rho = (ci == 1 ? 1u : 0u),
                             .rho = 0.0, .sigma = 1e-6, .alpha = 1.6,
                             .eps_abs = 1e-4, .eps_rel = 1e-4};
        CHECK(bm_gpu_opt_qp_admm(eng, &qd, (__bridge void *)bP, (__bridge void *)bq,
                                 (__bridge void *)bA, (__bridge void *)bl,
                                 (__bridge void *)bu, (__bridge void *)blb,
                                 (__bridge void *)bub, (__bridge void *)bx,
                                 (__bridge void *)by, NULL, NULL) == BM_OK);
        double wp = 0.0, wd = 0.0, wc = 0.0;
        for (uint32_t b = 0u; b < B; b++) {
            qp_kkt_metrics km = eval_qp_kkt_f(
                n, m, (const float *)bP.contents + (size_t)b * n * n,
                (const float *)bq.contents + (size_t)b * n,
                (const float *)bA.contents + (size_t)b * m * n,
                (const float *)bl.contents + (size_t)b * m,
                (const float *)bu.contents + (size_t)b * m,
                (const float *)blb.contents + (size_t)b * n,
                (const float *)bub.contents + (size_t)b * n,
                (const float *)bx.contents + (size_t)b * n,
                (const float *)by.contents + (size_t)b * m);
            if (km.primal_res > wp) wp = km.primal_res;
            if (km.dual_res > wd) wd = km.dual_res;
            if (km.comp_res > wc) wc = km.comp_res;
        }
        CHECK(wp <= 5e-3 && wd <= 5e-3 && wc <= 5e-3);
    }
    bm_gpu_opt_free(eng);
}

static void run_hw_suite(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "no Metal device\n");
            g_failures++;
            return;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);
        test_hw_gpu_tiers(dev, q);
        test_hw_qp_reg_and_fallback(dev, q);
        test_hw_hetero_extreme_and_steady(dev, q);
        test_hw_encode_chain_and_canaries(dev, q);
        test_hw_private_matrix(dev, q);
        test_hw_apple_parity(dev, q);
        test_hw_tsan_stress(dev, q);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_suite();
    } else {
        test_validation();
        test_cpu_qp();
        test_cpu_kalman();
        test_cpu_nnls();
        test_cpu_lbfgsb();
        test_cpu_edge_regressions();
        test_cpu_tsan_stress();
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_opt: %d check(s) failed\n", g_failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
