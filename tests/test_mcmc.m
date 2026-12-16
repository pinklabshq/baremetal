// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/mcmc.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * 0x1.0p-53;
}

static inline double rng_norm(uint64_t *s)
{
    double u1 = rng_u01(s);
    if (u1 < 1e-15) u1 = 1e-15;
    double u2 = rng_u01(s);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double References (Deterministic Philox4x32-10 Parity)
// ---------------------------------------------------------------------------

static inline void ref_philox4x32_10(uint32_t c0, uint32_t c1, uint32_t c2,
                                     uint32_t c3, uint32_t k0, uint32_t k1,
                                     uint32_t out[4])
{
    for (uint32_t s = 0u; s < 10u; s++) {
        uint64_t p0 = (uint64_t)0xD2511F53u * (uint64_t)c0;
        uint64_t p1 = (uint64_t)0xCD9E8D57u * (uint64_t)c2;
        uint32_t hi0 = (uint32_t)(p0 >> 32), lo0 = (uint32_t)p0;
        uint32_t hi1 = (uint32_t)(p1 >> 32), lo1 = (uint32_t)p1;
        c0 = hi1 ^ c1 ^ k0;
        c1 = lo1;
        c2 = hi0 ^ c3 ^ k1;
        c3 = lo0;
        k0 += 0x9E3779B9u;
        k1 += 0xBB67AE85u;
    }
    out[0] = c0;
    out[1] = c1;
    out[2] = c2;
    out[3] = c3;
}

static inline double ref_u01_open(uint32_t r)
{
    return (double)fmaf((float)(r >> 9), 0x1.0p-23f, 0x1.0p-24f);
}

static inline void ref_box_muller_4(const uint32_t r[4], double z[4])
{
    double u0 = ref_u01_open(r[0]), u1 = ref_u01_open(r[1]);
    double u2 = ref_u01_open(r[2]), u3 = ref_u01_open(r[3]);
    double rad0 = sqrt(-2.0 * log(u0));
    double rad1 = sqrt(-2.0 * log(u2));
    const double tp = 6.28318530717958647692;
    z[0] = rad0 * cos(tp * u1);
    z[1] = rad0 * sin(tp * u1);
    z[2] = rad1 * cos(tp * u3);
    z[3] = rad1 * sin(tp * u3);
}

static double ref_log_add_exp(double a, double b)
{
    if (a == -INFINITY) return b;
    if (b == -INFINITY) return a;
    double m = a > b ? a : b;
    return m + log1p(exp(-fabs(a - b)));
}

static double ref_potential(const bm_mcmc_model_desc *m,
                            const bm_mcmc_cpu_model *d, const double *q,
                            double *g)
{
    const uint32_t D = m->dim;
    switch (m->kind) {
    case BM_MCMC_MODEL_MVN_DIAG: {
        double u = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double r = (d && d->mu) ? (q[j] - (double)d->mu[j]) : q[j];
            double pr = (d && d->prec) ? (double)d->prec[j] : 1.0;
            g[j] = pr * r;
            u += 0.5 * pr * r * r;
        }
        return u;
    }
    case BM_MCMC_MODEL_MVN_PREC: {
        double r[256];
        for (uint32_t j = 0u; j < D; j++)
            r[j] = (d && d->mu) ? (q[j] - (double)d->mu[j]) : q[j];
        double u = 0.0;
        for (uint32_t row = 0u; row < D; row++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < D; k++)
                s += (double)d->prec[(size_t)row * D + k] * r[k];
            g[row] = s;
            u += 0.5 * r[row] * s;
        }
        return u;
    }
    case BM_MCMC_MODEL_BAYES_LOGREG: {
        double pp = (double)m->prior_prec;
        double u = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            g[j] = pp * q[j];
            u += 0.5 * pp * q[j] * q[j];
        }
        for (uint32_t i = 0u; i < m->n_data; i++) {
            double z = 0.0;
            for (uint32_t j = 0u; j < D; j++)
                z += (double)d->x_data[(size_t)i * D + j] * q[j];
            double sp = z >= 0.0 ? (z + log1p(exp(-z))) : log1p(exp(z));
            double sig = z >= 0.0 ? (1.0 / (1.0 + exp(-z)))
                                  : (exp(z) / (1.0 + exp(z)));
            double yi = (double)d->y_data[i];
            u += sp - yi * z;
            double diff = sig - yi;
            for (uint32_t j = 0u; j < D; j++)
                g[j] += diff * (double)d->x_data[(size_t)i * D + j];
        }
        return u;
    }
    case BM_MCMC_MODEL_ROSENBROCK: {
        double a = m->param_a == 0.0f ? 1.0 : (double)m->param_a;
        double b = m->param_b == 0.0f ? 10.0 : (double)m->param_b;
        double c = (double)m->param_c;
        double u = 0.0;
        for (uint32_t k = 0u; k < D / 2u; k++) {
            double x = q[2u * k], y = q[2u * k + 1u];
            double dx = x - c, dy = y - x * x;
            u += 0.5 * a * dx * dx + 0.5 * b * dy * dy;
            g[2u * k] = a * dx - 2.0 * b * x * dy;
            g[2u * k + 1u] = b * dy;
        }
        if ((D & 1u) != 0u) {
            u += 0.5 * a * q[D - 1u] * q[D - 1u];
            g[D - 1u] = a * q[D - 1u];
        }
        return u;
    }
    case BM_MCMC_MODEL_FUNNEL: {
        double sv = m->param_a == 0.0f ? 3.0 : (double)m->param_a;
        double v = q[0];
        double ev = exp(-v);
        double sx2 = 0.0;
        for (uint32_t j = 1u; j < D; j++) {
            sx2 += q[j] * q[j];
            g[j] = ev * q[j];
        }
        double quad = sx2 == 0.0 ? 0.0 : 0.5 * ev * sx2;
        g[0] = v / (sv * sv) + 0.5 * (double)(D - 1u) - quad;
        return 0.5 * v * v / (sv * sv) + 0.5 * (double)(D - 1u) * v + quad;
    }
    case BM_MCMC_MODEL_GMM: {
        uint32_t K = m->n_components;
        double ell[64];
        double max_ell = -INFINITY;
        for (uint32_t k = 0u; k < K; k++) {
            double d2 = 0.0;
            for (uint32_t j = 0u; j < D; j++) {
                double df = q[j] - (double)d->gmm_means[(size_t)k * D + j];
                d2 += df * df;
            }
            double tau = d->gmm_inv_vars ? (double)d->gmm_inv_vars[k] : 1.0;
            double lw =
                d->gmm_log_weights ? (double)d->gmm_log_weights[k] : 0.0;
            ell[k] = lw + 0.5 * (double)D * log(tau) - 0.5 * tau * d2;
            if (ell[k] > max_ell) max_ell = ell[k];
        }
        double se = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            ell[k] = exp(ell[k] - max_ell);
            se += ell[k];
        }
        for (uint32_t j = 0u; j < D; j++) g[j] = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            double tau = d->gmm_inv_vars ? (double)d->gmm_inv_vars[k] : 1.0;
            double coeff = (ell[k] / se) * tau;
            for (uint32_t j = 0u; j < D; j++)
                g[j] += coeff * (q[j] - (double)d->gmm_means[(size_t)k * D + j]);
        }
        return -(max_ell + log(se));
    }
    }
    return NAN;
}

static void ref_hmc_double(const bm_mcmc_model_desc *m,
                           const bm_mcmc_cpu_model *d, const float *inv_mass,
                           const float *q_init, double *q_final,
                           double *accept_out, const bm_mcmc_hmc_params *p)
{
    const uint32_t C = p->n_chains, D = m->dim;
    const uint32_t k0 = (uint32_t)p->seed, k1 = (uint32_t)(p->seed >> 32);
    const uint32_t total = p->n_warmup + p->n_draws;
    const int adapt = (p->flags & BM_MCMC_FLAG_ADAPT_STEP) != 0u;
    const int no_mh = (p->flags & BM_MCMC_FLAG_NO_MH) != 0u;
    const double ta = p->target_accept == 0.0f ? 0.65 : (double)p->target_accept;
    double q[256], g[256], qp[256], gp[256], pm[256];
    for (uint32_t c = 0u; c < C; c++) {
        for (uint32_t j = 0u; j < D; j++) q[j] = (double)q_init[c * D + j];
        double uc = ref_potential(m, d, q, g);
        double dt = (double)p->step_size;
        double mu_da = log(10.0 * dt), leb = log(dt), hbar = 0.0;
        double acc_s = 0.0;
        for (uint32_t s = 0u; s < total; s++) {
            double ke0 = 0.0;
            for (uint32_t b = 0u; b < (D + 3u) / 4u; b++) {
                uint32_t pr[4];
                double z[4];
                ref_philox4x32_10(c, s, 0u, b, k0, k1, pr);
                ref_box_muller_4(pr, z);
                for (uint32_t t = 0u; t < 4u && b * 4u + t < D; t++) {
                    uint32_t j = b * 4u + t;
                    double im = inv_mass ? (double)inv_mass[j] : 1.0;
                    pm[j] = z[t] / sqrt(im);
                    ke0 += 0.5 * z[t] * z[t];
                }
            }
            double h0 = uc + ke0;
            for (uint32_t j = 0u; j < D; j++) {
                qp[j] = q[j];
                pm[j] -= 0.5 * dt * g[j];
            }
            double up = uc;
            for (uint32_t lf = 0u; lf < p->n_leapfrog; lf++) {
                for (uint32_t j = 0u; j < D; j++) {
                    double im = inv_mass ? (double)inv_mass[j] : 1.0;
                    qp[j] += dt * im * pm[j];
                }
                up = ref_potential(m, d, qp, gp);
                double kick = (lf + 1u < p->n_leapfrog) ? -dt : -0.5 * dt;
                for (uint32_t j = 0u; j < D; j++) pm[j] += kick * gp[j];
            }
            double ke1 = 0.0;
            for (uint32_t j = 0u; j < D; j++) {
                double im = inv_mass ? (double)inv_mass[j] : 1.0;
                ke1 += 0.5 * im * pm[j] * pm[j];
            }
            double dh = (up + ke1) - h0;
            int div = (!isfinite(up + ke1) || !isfinite(dh) || dh > 1000.0);
            double alpha = div ? 0.0 : (dh <= 0.0 ? 1.0 : exp(-dh));
            int accept = 0;
            if (no_mh) accept = isfinite(up + ke1);
            else if (!div) {
                uint32_t ur[4];
                ref_philox4x32_10(c, s, 1u, 0u, k0, k1, ur);
                double u_mh = ref_u01_open(ur[0]);
                accept = (dh <= 0.0 || log(u_mh) < -dh);
            }
            if (accept) {
                memcpy(q, qp, D * sizeof(double));
                memcpy(g, gp, D * sizeof(double));
                uc = up;
            }
            if (s < p->n_warmup) {
                if (adapt) {
                    double mi = (double)(s + 1u);
                    double w = 1.0 / (mi + 10.0);
                    hbar = (1.0 - w) * hbar + w * (ta - alpha);
                    double le = mu_da - (sqrt(mi) / 0.05) * hbar;
                    double eta = pow(mi, -0.75);
                    leb = eta * le + (1.0 - eta) * leb;
                    double cl = fmax(-12.0, fmin(4.0, le));
                    dt = exp(cl);
                    if (s + 1u == p->n_warmup)
                        dt = exp(fmax(-12.0, fmin(4.0, leb)));
                }
            } else {
                acc_s += alpha;
            }
        }
        for (uint32_t j = 0u; j < D; j++) q_final[c * D + j] = q[j];
        if (accept_out) accept_out[c] = acc_s / (double)p->n_draws;
    }
}

static void ref_nuts_double(const bm_mcmc_model_desc *m,
                            const bm_mcmc_cpu_model *d, const float *inv_mass,
                            const float *q_init, double *q_final,
                            double *accept_out, uint32_t *depth_out,
                            const bm_mcmc_nuts_params *p)
{
    const uint32_t C = p->n_chains, D = m->dim, max_d = p->max_depth;
    const uint32_t k0 = (uint32_t)p->seed, k1 = (uint32_t)(p->seed >> 32);
    const double max_dh = p->max_delta_h == 0.0f ? 1000.0 : (double)p->max_delta_h;
    double q[64], g[64], qm[64], pm[64], gm[64], qp[64], pp[64], gp[64];
    double qpr[64], gpr[64], subq[64], subg[64], cq[64], cp[64], cg[64];
    double ckq[10][64], ckp[10][64];
    for (uint32_t c = 0u; c < C; c++) {
        for (uint32_t j = 0u; j < D; j++) q[j] = (double)q_init[c * D + j];
        double uc = ref_potential(m, d, q, g);
        double dt = (double)p->step_size;
        double acc_s = 0.0;
        uint32_t last_dep = 0u;
        for (uint32_t s = 0u; s < p->n_draws; s++) {
            double ke0 = 0.0;
            for (uint32_t b = 0u; b < (D + 3u) / 4u; b++) {
                uint32_t pr[4];
                double z[4];
                ref_philox4x32_10(c, s, 0u, b, k0, k1, pr);
                ref_box_muller_4(pr, z);
                for (uint32_t t = 0u; t < 4u && b * 4u + t < D; t++) {
                    uint32_t j = b * 4u + t;
                    double im = inv_mass ? (double)inv_mass[j] : 1.0;
                    pm[j] = z[t] / sqrt(im);
                    ke0 += 0.5 * z[t] * z[t];
                }
            }
            double h0 = uc + ke0;
            memcpy(qm, q, D * sizeof(double));
            memcpy(gm, g, D * sizeof(double));
            memcpy(qp, q, D * sizeof(double));
            memcpy(pp, pm, D * sizeof(double));
            memcpy(gp, g, D * sizeof(double));
            memcpy(qpr, q, D * sizeof(double));
            memcpy(gpr, g, D * sizeof(double));
            double upr = uc, lsw = 0.0, asum = 0.0;
            uint32_t na = 0u, tdep = 0u;
            for (uint32_t dep = 0u; dep < max_d; dep++) {
                uint32_t dr[4];
                ref_philox4x32_10(c, s, 2u, dep, k0, k1, dr);
                int dir = (dr[0] & 1u) ? 1 : -1;
                double sdt = dir > 0 ? dt : -dt;
                memcpy(cq, dir > 0 ? qp : qm, D * sizeof(double));
                memcpy(cp, dir > 0 ? pp : pm, D * sizeof(double));
                memcpy(cg, dir > 0 ? gp : gm, D * sizeof(double));
                double slw = -INFINITY, su = uc;
                int sdiv = 0, sturn = 0;
                for (uint32_t k = 0u; k < (1u << dep); k++) {
                    for (uint32_t j = 0u; j < D; j++) {
                        double im = inv_mass ? (double)inv_mass[j] : 1.0;
                        cp[j] -= 0.5 * sdt * cg[j];
                        cq[j] += sdt * im * cp[j];
                    }
                    double un = ref_potential(m, d, cq, cg);
                    double ke = 0.0;
                    for (uint32_t j = 0u; j < D; j++) {
                        double im = inv_mass ? (double)inv_mass[j] : 1.0;
                        cp[j] -= 0.5 * sdt * cg[j];
                        ke += 0.5 * im * cp[j] * cp[j];
                    }
                    double dh = (un + ke) - h0;
                    if (!isfinite(un + ke) || !isfinite(dh) || dh > max_dh) {
                        sdiv = 1;
                        break;
                    }
                    asum += dh <= 0.0 ? 1.0 : exp(-dh);
                    na++;
                    double lw = -dh;
                    double nslw = ref_log_add_exp(slw, lw);
                    int pick = (k == 0u);
                    if (!pick) {
                        uint32_t lr[4];
                        ref_philox4x32_10(c, s, 3u, (1u << dep) + k, k0, k1, lr);
                        pick = (ref_u01_open(lr[0]) < exp(lw - nslw));
                    }
                    if (pick) {
                        memcpy(subq, cq, D * sizeof(double));
                        memcpy(subg, cg, D * sizeof(double));
                        su = un;
                    }
                    slw = nslw;
                    if ((k & 1u) == 0u) {
                        uint32_t sl = (uint32_t)__builtin_popcount(k);
                        memcpy(ckq[sl], cq, D * sizeof(double));
                        memcpy(ckp[sl], cp, D * sizeof(double));
                    } else {
                        uint32_t pop = (uint32_t)__builtin_popcount(k);
                        uint32_t tr = (uint32_t)__builtin_ctz(~k);
                        for (uint32_t ml = 1u; ml <= tr; ml++) {
                            uint32_t sl = pop - ml;
                            double d0 = 0.0, d1 = 0.0;
                            for (uint32_t j = 0u; j < D; j++) {
                                double im = inv_mass ? (double)inv_mass[j] : 1.0;
                                double dq = dir > 0 ? (cq[j] - ckq[sl][j])
                                                    : (ckq[sl][j] - cq[j]);
                                double pmi = dir > 0 ? ckp[sl][j] : cp[j];
                                double ppl = dir > 0 ? cp[j] : ckp[sl][j];
                                d0 += dq * im * pmi;
                                d1 += dq * im * ppl;
                            }
                            if (d0 < 0.0 || d1 < 0.0) {
                                sturn = 1;
                                break;
                            }
                        }
                        if (sturn) break;
                    }
                }
                tdep = dep + 1u;
                if (sdiv || sturn) break;
                if (dir > 0) {
                    memcpy(qp, cq, D * sizeof(double));
                    memcpy(pp, cp, D * sizeof(double));
                    memcpy(gp, cg, D * sizeof(double));
                } else {
                    memcpy(qm, cq, D * sizeof(double));
                    memcpy(pm, cp, D * sizeof(double));
                    memcpy(gm, cg, D * sizeof(double));
                }
                double acc_sub = slw >= lsw ? 1.0 : exp(slw - lsw);
                if (ref_u01_open(dr[1]) < acc_sub) {
                    memcpy(qpr, subq, D * sizeof(double));
                    memcpy(gpr, subg, D * sizeof(double));
                    upr = su;
                }
                lsw = ref_log_add_exp(lsw, slw);
                double fd0 = 0.0, fd1 = 0.0;
                for (uint32_t j = 0u; j < D; j++) {
                    double im = inv_mass ? (double)inv_mass[j] : 1.0;
                    double dq = qp[j] - qm[j];
                    fd0 += dq * im * pm[j];
                    fd1 += dq * im * pp[j];
                }
                if (fd0 < 0.0 || fd1 < 0.0) break;
            }
            memcpy(q, qpr, D * sizeof(double));
            memcpy(g, gpr, D * sizeof(double));
            uc = upr;
            acc_s += na > 0u ? (asum / (double)na) : 0.0;
            last_dep = tdep;
        }
        for (uint32_t j = 0u; j < D; j++) q_final[c * D + j] = q[j];
        if (accept_out) accept_out[c] = acc_s / (double)p->n_draws;
        if (depth_out) depth_out[c] = last_dep;
    }
}

static int cmp_double_asc(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void ref_svgd_double(const bm_mcmc_model_desc *m,
                            const bm_mcmc_cpu_model *d, const float *x_init,
                            double *x_final, const bm_mcmc_svgd_params *p)
{
    const uint32_t M = p->n_particles, D = m->dim;
    double *X = (double *)malloc((size_t)M * D * sizeof(double));
    double *Xn = (double *)malloc((size_t)M * D * sizeof(double));
    double *G = (double *)malloc((size_t)M * D * sizeof(double));
    double *A = (double *)calloc((size_t)M * D, sizeof(double));
    for (size_t i = 0u; i < (size_t)M * D; i++) X[i] = (double)x_init[i];
    double alpha = p->rms_alpha == 0.0f ? 0.9 : (double)p->rms_alpha;
    double eps = p->rms_eps == 0.0f ? 1e-6 : (double)p->rms_eps;
    for (uint32_t it = 0u; it < p->n_iters; it++) {
        for (uint32_t i = 0u; i < M; i++)
            ref_potential(m, d, X + (size_t)i * D, G + (size_t)i * D);
        double h = (double)p->bandwidth;
        if (h == 0.0) {
            if (M <= 1u) {
                h = 1.0;
            } else {
                uint32_t P = M < 128u ? M : 128u;
                uint32_t np = (P * (P - 1u)) / 2u;
                double *d2 = (double *)malloc(np * sizeof(double));
                uint32_t idx = 0u;
                for (uint32_t a = 0u; a < P; a++) {
                    uint32_t ia = (uint32_t)(((uint64_t)a * M) / P);
                    for (uint32_t b = a + 1u; b < P; b++) {
                        uint32_t ib = (uint32_t)(((uint64_t)b * M) / P);
                        double s = 0.0;
                        for (uint32_t j = 0u; j < D; j++) {
                            double df = X[(size_t)ia * D + j] -
                                        X[(size_t)ib * D + j];
                            s += df * df;
                        }
                        d2[idx++] = s;
                    }
                }
                qsort(d2, np, sizeof(double), cmp_double_asc);
                double med = (np & 1u) ? d2[np / 2u]
                                       : 0.5 * (d2[np / 2u - 1u] + d2[np / 2u]);
                h = med / log((double)M + 1.0);
                if (!isfinite(h) || h < 1e-6) h = 1e-6;
                free(d2);
            }
        }
        for (uint32_t i = 0u; i < M; i++) {
            double phi[256];
            for (uint32_t dd = 0u; dd < D; dd++) phi[dd] = 0.0;
            for (uint32_t j = 0u; j < M; j++) {
                double d2 = 0.0;
                for (uint32_t dd = 0u; dd < D; dd++) {
                    double df = X[(size_t)j * D + dd] - X[(size_t)i * D + dd];
                    d2 += df * df;
                }
                double kij = exp(-d2 / h);
                for (uint32_t dd = 0u; dd < D; dd++) {
                    double score_j = -G[(size_t)j * D + dd];
                    double rep =
                        (2.0 / h) * (X[(size_t)i * D + dd] - X[(size_t)j * D + dd]);
                    phi[dd] += kij * (score_j + rep);
                }
            }
            for (uint32_t dd = 0u; dd < D; dd++) {
                size_t idx = (size_t)i * D + dd;
                double ph = phi[dd] / (double)M;
                double sv = ph;
                if (p->opt == BM_MCMC_SVGD_OPT_ADAGRAD) {
                    A[idx] += ph * ph;
                    sv = ph / (sqrt(A[idx]) + eps);
                } else if (p->opt == BM_MCMC_SVGD_OPT_RMSPROP) {
                    A[idx] = it == 0u ? (ph * ph)
                                      : (alpha * A[idx] + (1.0 - alpha) * ph * ph);
                    sv = ph / (sqrt(A[idx]) + eps);
                }
                Xn[idx] = X[idx] + (double)p->step_size * sv;
            }
        }
        double *tmp = X;
        X = Xn;
        Xn = tmp;
    }
    memcpy(x_final, X, (size_t)M * D * sizeof(double));
    free(X);
    free(Xn);
    free(G);
    free(A);
}

static void ref_diag_double(const float *draws, uint32_t C, uint32_t S,
                            uint32_t D, double *rhat_out, double *ess_out,
                            double *mean_out, double *var_out)
{
    const uint32_t M = 2u * C;
    const uint32_t N = S / 2u;
    const uint32_t h1_off = S - N;
    double *means = (double *)malloc(M * sizeof(double));
    double *vars = (double *)malloc(M * sizeof(double));
    double *z = (double *)malloc((size_t)M * N * sizeof(double));
    for (uint32_t d = 0u; d < D; d++) {
        double gm = 0.0, W = 0.0;
        for (uint32_t c = 0u; c < C; c++) {
            for (uint32_t h = 0u; h < 2u; h++) {
                uint32_t m_i = 2u * c + h;
                uint32_t off = h == 0u ? 0u : h1_off;
                double sm = 0.0;
                for (uint32_t n = 0u; n < N; n++)
                    sm += (double)draws[((size_t)c * S + off + n) * D + d];
                double mn = sm / (double)N;
                means[m_i] = mn;
                double ss = 0.0;
                for (uint32_t n = 0u; n < N; n++) {
                    double df =
                        (double)draws[((size_t)c * S + off + n) * D + d] - mn;
                    z[(size_t)m_i * N + n] = df;
                    ss += df * df;
                }
                vars[m_i] = ss / (double)(N - 1u);
                gm += mn;
                W += vars[m_i];
            }
        }
        gm /= (double)M;
        W /= (double)M;
        double bss = 0.0;
        for (uint32_t m_i = 0u; m_i < M; m_i++) {
            double dm = means[m_i] - gm;
            bss += dm * dm;
        }
        double B = ((double)N / (double)(M - 1u)) * bss;
        double vp = ((double)(N - 1u) / (double)N) * W + B / (double)N;
        if (mean_out) mean_out[d] = gm;
        if (var_out) var_out[d] = vp;
        if (W > 0.0 && vp > 0.0) {
            rhat_out[d] = sqrt(vp / W);
            double sum_p = 0.0, rho1 = 0.0;
            uint32_t acc_p = 0u;
            for (uint32_t k = 0u; k < N / 2u; k++) {
                double ac[2];
                for (uint32_t t = 0u; t < 2u; t++) {
                    uint32_t lag = 2u * k + t;
                    double s = 0.0;
                    for (uint32_t m_i = 0u; m_i < M; m_i++) {
                        for (uint32_t n = 0u; n + lag < N; n++)
                            s += z[(size_t)m_i * N + n] *
                                 z[(size_t)m_i * N + n + lag];
                    }
                    ac[t] = s / ((double)M * (double)(N - 1u));
                }
                double r0 = 1.0 - (W - ac[0]) / vp;
                double r1 = 1.0 - (W - ac[1]) / vp;
                if (k == 0u) rho1 = r1;
                double pk = r0 + r1;
                if (pk <= 0.0) break;
                sum_p += pk;
                acc_p++;
            }
            double tau = acc_p > 0u ? (-1.0 + 2.0 * sum_p) : (1.0 + 2.0 * rho1);
            if (tau < 1e-6) tau = 1e-6;
            ess_out[d] = ((double)M * (double)N) / tau;
        } else {
            rhat_out[d] = (B > 0.0) ? INFINITY : 1.0;
            ess_out[d] = 0.0;
        }
    }
    free(means);
    free(vars);
    free(z);
}

static void rel_l2_and_max(const float *got, const double *ref, size_t n,
                           double *rel_out, double *max_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double g = (double)got[i], r = ref[i];
        if (!isfinite(g) || !isfinite(r)) {
            *rel_out = INFINITY;
            *max_out = INFINITY;
            return;
        }
        double df = fabs(g - r);
        e2 += df * df;
        r2 += r * r;
        if (df > ma) ma = df;
    }
    *rel_out = sqrt(e2) / (sqrt(r2) + 1e-12);
    *max_out = ma;
}

static void rel_l2_f32(const float *a, const float *b, size_t n,
                       double *rel_out, double *max_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double da = (double)a[i], db = (double)b[i];
        if (!isfinite(da) || !isfinite(db)) {
            *rel_out = INFINITY;
            *max_out = INFINITY;
            return;
        }
        double df = fabs(da - db);
        e2 += df * df;
        r2 += db * db;
        if (df > ma) ma = df;
    }
    *rel_out = sqrt(e2) / (sqrt(r2) + 1e-12);
    *max_out = ma;
}

static void make_spd_prec(uint32_t D, uint64_t *seed, float *P_out,
                          double *cov_out)
{
    // Build well-conditioned correlated SPD precision P = I + (1/D) A^T A.
    double *A = (double *)malloc((size_t)D * D * sizeof(double));
    for (size_t i = 0u; i < (size_t)D * D; i++) A[i] = 0.35 * rng_norm(seed);
    double *P = (double *)calloc((size_t)D * D, sizeof(double));
    for (uint32_t i = 0u; i < D; i++) {
        P[i * D + i] = 1.5;
        for (uint32_t j = 0u; j < D; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < D; k++) s += A[k * D + i] * A[k * D + j];
            P[i * D + j] += s / (double)D;
        }
    }
    for (size_t i = 0u; i < (size_t)D * D; i++) P_out[i] = (float)P[i];
    if (cov_out != NULL) {
        // Gauss-Jordan inverse of small SPD P for exact analytical covariance.
        double *aug = (double *)calloc((size_t)D * 2u * D, sizeof(double));
        for (uint32_t i = 0u; i < D; i++) {
            for (uint32_t j = 0u; j < D; j++) aug[i * 2u * D + j] = P[i * D + j];
            aug[i * 2u * D + D + i] = 1.0;
        }
        for (uint32_t i = 0u; i < D; i++) {
            double piv = aug[i * 2u * D + i];
            for (uint32_t j = 0u; j < 2u * D; j++) aug[i * 2u * D + j] /= piv;
            for (uint32_t r = 0u; r < D; r++) {
                if (r == i) continue;
                double f = aug[r * 2u * D + i];
                for (uint32_t j = 0u; j < 2u * D; j++)
                    aug[r * 2u * D + j] -= f * aug[i * 2u * D + j];
            }
        }
        for (uint32_t i = 0u; i < D; i++)
            for (uint32_t j = 0u; j < D; j++)
                cov_out[i * D + j] = aug[i * 2u * D + D + j];
        free(aug);
    }
    free(A);
    free(P);
}

// ---------------------------------------------------------------------------
// Non-HW CPU Validation, Physics/Math Proofs, Pure-Double Parity & TSan Stress
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    bm_mcmc_model_desc m = {BM_MCMC_MODEL_MVN_DIAG, 0u, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
    CHECK(bm_mcmc_model_desc_check(NULL) == BM_ERR_ARG, "null model desc");
    CHECK(bm_mcmc_model_desc_check(&m) == BM_ERR_ARG, "dim==0");
    m.kind = BM_MCMC_MODEL_ROSENBROCK;
    m.dim = 1u;
    CHECK(bm_mcmc_model_desc_check(&m) == BM_ERR_ARG, "rosenbrock dim<2");
    m.kind = BM_MCMC_MODEL_FUNNEL;
    CHECK(bm_mcmc_model_desc_check(&m) == BM_ERR_ARG, "funnel dim<2");
    m.kind = BM_MCMC_MODEL_BAYES_LOGREG;
    m.dim = 4u;
    m.n_data = 0u;
    m.prior_prec = 1.0f;
    CHECK(bm_mcmc_model_desc_check(&m) == BM_ERR_ARG, "logreg n_data==0");
    m.n_data = 8u;
    m.prior_prec = -1.0f;
    CHECK(bm_mcmc_model_desc_check(&m) == BM_ERR_ARG, "logreg neg prior");
    m.kind = BM_MCMC_MODEL_GMM;
    m.n_components = 0u;
    CHECK(bm_mcmc_model_desc_check(&m) == BM_ERR_ARG, "gmm K==0");

    bm_mcmc_hmc_params hp = {4u, 4u, 0u, 4u, 0.1f, 0.65f, 1ull, 0u, 0u};
    CHECK(bm_mcmc_hmc_params_check(&hp) == BM_OK, "valid hmc");
    hp.step_size = 0.0f;
    CHECK(bm_mcmc_hmc_params_check(&hp) == BM_ERR_ARG, "hmc dt==0");
    hp.step_size = 0.1f;
    hp.threads = BM_MCMC_MAX_THREADS + 1u;
    CHECK(bm_mcmc_hmc_params_check(&hp) == BM_ERR_RANGE, "hmc threads range");

    bm_mcmc_nuts_params np = {4u, 4u, 0u, 6u, 0.1f, 0.8f, 1000.0f, 1ull, 0u, 0u};
    CHECK(bm_mcmc_nuts_params_check(&np) == BM_OK, "valid nuts");
    np.max_depth = 11u;
    CHECK(bm_mcmc_nuts_params_check(&np) == BM_ERR_ARG, "nuts depth>10");

    bm_mcmc_svgd_params sp = {8u, 4u, 0.1f, 0.0f, BM_MCMC_SVGD_OPT_RMSPROP, 0.9f, 1e-6f, 0u, 0u};
    CHECK(bm_mcmc_svgd_params_check(&sp) == BM_OK, "valid svgd");
    sp.bandwidth = -1.0f;
    CHECK(bm_mcmc_svgd_params_check(&sp) == BM_ERR_ARG, "svgd neg h");

    bm_mcmc_pt_mala_params pp = {4u, 4u, 4u, 0u, 1u, 0.1f, 0.05f, 1ull, 0u, 0u};
    CHECK(bm_mcmc_pt_mala_params_check(&pp) == BM_OK, "valid pt");
    pp.min_beta = 1.0f;
    CHECK(bm_mcmc_pt_mala_params_check(&pp) == BM_ERR_ARG, "pt min_beta==1");

    bm_mcmc_diag_params dp = {2u, 4u, 4u, 0u, 0u};
    CHECK(bm_mcmc_diag_params_check(&dp) == BM_OK, "valid diag");
    dp.n_draws = 3u;
    CHECK(bm_mcmc_diag_params_check(&dp) == BM_ERR_ARG, "diag S<4");

    // Overlap & bad inv_mass/betas checks on CPU API.
    m.kind = BM_MCMC_MODEL_MVN_DIAG;
    m.dim = 4u;
    float q[16] = {0};
    float bad_im[4] = {1.0f, -1.0f, 1.0f, 1.0f};
    hp.threads = 0u;
    CHECK(bm_cpu_mcmc_hmc_f32(&m, NULL, bad_im, q, q + 8, NULL, NULL, &hp,
                              NULL) == BM_ERR_ARG,
          "hmc neg inv_mass");
    CHECK(bm_cpu_mcmc_hmc_f32(&m, NULL, NULL, q, q, NULL, NULL, &hp, NULL) ==
              BM_ERR_ARG,
          "hmc aliasing q_init==q_final");
    float bad_betas[4] = {1.0f, 0.5f, 0.6f, 0.1f};
    float ptq[64] = {0}, ptf[64] = {0};
    pp.min_beta = 0.05f;
    CHECK(bm_cpu_mcmc_pt_mala_f32(&m, NULL, bad_betas, NULL, ptq, ptf, NULL,
                                  NULL, NULL, &pp, NULL) == BM_ERR_ARG,
          "pt non-monotonic betas");

    // Extreme float-ratio overflow/underflow range guards.
    bm_mcmc_model_desc fm_bad = {BM_MCMC_MODEL_FUNNEL, 4u, 0u, 0u, 0.0f,
                                 1e-25f, 0.0f, 0.0f};
    CHECK(bm_mcmc_model_desc_check(&fm_bad) == BM_ERR_RANGE,
          "funnel tiny sigma_v range");
    bm_mcmc_pt_mala_params pp_bad = pp;
    pp_bad.step_size = 1e-25f;
    CHECK(bm_mcmc_pt_mala_params_check(&pp_bad) == BM_ERR_RANGE,
          "pt tiny step_size range");
    float bad_steps[4] = {1e-25f, 0.1f, 0.1f, 0.1f};
    CHECK(bm_cpu_mcmc_pt_mala_f32(&m, NULL, NULL, bad_steps, ptq, ptf, NULL,
                                  NULL, NULL, &pp, NULL) == BM_ERR_RANGE,
          "pt tiny per-replica step range");
}

static void test_symplectic_and_energy_scaling(void)
{
    uint64_t seed = 12001ull;
    const uint32_t D = 16u, C = 8u;
    float prec[16 * 16], mu[16], im[16], q0[8 * 16], p0[8 * 16];
    float q1[8 * 16], p1[8 * 16], p1_neg[8 * 16], q2[8 * 16], p2[8 * 16];
    float u0[8], u1[8], gtmp[8 * 16];
    make_spd_prec(D, &seed, prec, NULL);
    for (uint32_t j = 0u; j < D; j++) {
        mu[j] = (float)(0.5 * rng_norm(&seed));
        im[j] = (float)(0.5 + rng_u01(&seed));
    }
    for (uint32_t i = 0u; i < C * D; i++) {
        q0[i] = (float)rng_norm(&seed);
        p0[i] = (float)rng_norm(&seed);
    }
    bm_mcmc_model_desc m = {BM_MCMC_MODEL_MVN_PREC, D, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
    bm_mcmc_cpu_model cm = {mu, prec, NULL, NULL, NULL, NULL, NULL};

    // 1. Exact symplectic time-reversibility: L fwd + negate p + L fwd == (q0, -p0).
    CHECK(bm_cpu_mcmc_leapfrog_f32(&m, &cm, C, 20u, 0.05f, im, q0, p0, q1, p1,
                                   u1, 0u) == BM_OK,
          "leapfrog fwd");
    for (uint32_t i = 0u; i < C * D; i++) p1_neg[i] = -p1[i];
    CHECK(bm_cpu_mcmc_leapfrog_f32(&m, &cm, C, 20u, 0.05f, im, q1, p1_neg, q2,
                                   p2, NULL, 0u) == BM_OK,
          "leapfrog rev");
    double max_q_err = 0.0, max_p_err = 0.0;
    for (uint32_t i = 0u; i < C * D; i++) {
        double qe = fabs((double)q2[i] - (double)q0[i]);
        double pe = fabs((double)p2[i] + (double)p0[i]);
        if (qe > max_q_err) max_q_err = qe;
        if (pe > max_p_err) max_p_err = pe;
    }
    CHECK(max_q_err < 1e-4 && max_p_err < 1e-4,
          "symplectic reversibility max_q=%.3e max_p=%.3e", max_q_err,
          max_p_err);

    // 2. O(dt^2) Hamiltonian energy error scaling on Rosenbrock (nonlinear!).
    bm_mcmc_model_desc rm = {BM_MCMC_MODEL_ROSENBROCK, D, 0u, 0u, 0.0f, 1.0f, 4.0f, 0.5f};
    for (uint32_t i = 0u; i < C * D; i++) {
        q0[i] = (float)(0.4 * rng_norm(&seed));
        p0[i] = (float)(0.4 * rng_norm(&seed));
    }
    CHECK(bm_cpu_mcmc_potential_f32(&rm, NULL, C, q0, u0, gtmp, 0u) == BM_OK,
          "rosenbrock pot0");
    double errs[4];
    const float dts[4] = {0.08f, 0.04f, 0.02f, 0.01f};
    const uint32_t Ls[4] = {10u, 20u, 40u, 80u};
    for (int k = 0; k < 4; k++) {
        CHECK(bm_cpu_mcmc_leapfrog_f32(&rm, NULL, C, Ls[k], dts[k], im, q0, p0,
                                       q1, p1, u1, 0u) == BM_OK,
              "rosenbrock lf");
        double e_sum = 0.0;
        for (uint32_t c = 0u; c < C; c++) {
            double ke0 = 0.0, ke1 = 0.0;
            for (uint32_t j = 0u; j < D; j++) {
                ke0 += 0.5 * (double)im[j] * (double)p0[c * D + j] *
                       (double)p0[c * D + j];
                ke1 += 0.5 * (double)im[j] * (double)p1[c * D + j] *
                       (double)p1[c * D + j];
            }
            e_sum += fabs(((double)u1[c] + ke1) - ((double)u0[c] + ke0));
        }
        errs[k] = e_sum / (double)C;
    }
    const double r01 = errs[0] / errs[1];
    const double r12 = errs[1] / errs[2];
    const double r23 = errs[2] / errs[3];
    CHECK(r01 > 3.5 && r01 < 4.5 && r12 > 3.5 && r12 < 4.5 && r23 > 3.4 &&
              r23 < 4.6,
          "O(dt^2) scaling ratios: %.2f %.2f %.2f (errs %.2e %.2e %.2e %.2e)",
          r01, r12, r23, errs[0], errs[1], errs[2], errs[3]);
}

static void test_cpu_parity_and_moments(void)
{
    uint64_t seed = 12002ull;
    // 1. HMC pure-double parity across all 6 models.
    {
        const uint32_t C = 16u, D = 12u, N = 32u, K = 3u;
        float mu[12], prec[12 * 12], xd[32 * 12], yd[32], gm[3 * 12], giv[3],
            glw[3], im[12], qi[16 * 12], qf[16 * 12], ac[16];
        double ref_qf[16 * 12], ref_ac[16];
        make_spd_prec(D, &seed, prec, NULL);
        for (uint32_t j = 0u; j < D; j++) {
            mu[j] = (float)(0.4 * rng_norm(&seed));
            im[j] = (float)(0.7 + 0.6 * rng_u01(&seed));
        }
        for (uint32_t i = 0u; i < N * D; i++) xd[i] = (float)(0.4 * rng_norm(&seed));
        for (uint32_t i = 0u; i < N; i++) yd[i] = (i & 1u) ? 1.0f : 0.0f;
        for (uint32_t i = 0u; i < K * D; i++) gm[i] = (float)(1.2 * rng_norm(&seed));
        for (uint32_t k = 0u; k < K; k++) {
            giv[k] = 0.8f + 0.3f * (float)k;
            glw[k] = -0.2f * (float)k;
        }
        for (uint32_t i = 0u; i < C * D; i++) qi[i] = (float)(0.5 * rng_norm(&seed));
        bm_mcmc_cpu_model cm = {mu, prec, xd, yd, gm, giv, glw};
        bm_mcmc_hmc_params hp = {C, 6u, 4u, 6u, 0.08f, 0.65f, 42ull, 0u,
                                 BM_MCMC_FLAG_ADAPT_STEP};
        for (int mk = 0; mk <= 5; mk++) {
            bm_mcmc_model_desc m = {(bm_mcmc_model_kind)mk, D, N, K,
                                    1.0f, 1.5f, 5.0f, 0.5f};
            if (mk == BM_MCMC_MODEL_MVN_DIAG) cm.prec = im;
            else cm.prec = prec;
            bm_mcmc_hmc_info info;
            // Fixed-step HMC parity (< 5e-5) + dual-averaging warmup parity (< 5e-4).
            bm_mcmc_hmc_params hp_fix = {C, 6u, 0u, 6u, 0.08f, 0.65f, 42ull, 0u, 0u};
            CHECK(bm_cpu_mcmc_hmc_f32(&m, &cm, im, qi, qf, NULL, ac, &hp_fix,
                                      &info) == BM_OK,
                  "cpu hmc fixed model %d", mk);
            ref_hmc_double(&m, &cm, im, qi, ref_qf, ref_ac, &hp_fix);
            double rl = 0.0, ma = 0.0;
            rel_l2_and_max(qf, ref_qf, (size_t)C * D, &rl, &ma);
            CHECK(rl < 5e-5 && ma < 5e-4, "cpu hmc fixed model %d rel=%.3e max=%.3e",
                  mk, rl, ma);

            CHECK(bm_cpu_mcmc_hmc_f32(&m, &cm, im, qi, qf, NULL, ac, &hp,
                                      &info) == BM_OK,
                  "cpu hmc adapt model %d", mk);
            ref_hmc_double(&m, &cm, im, qi, ref_qf, ref_ac, &hp);
            rel_l2_and_max(qf, ref_qf, (size_t)C * D, &rl, &ma);
            CHECK(rl < 5e-4 && ma < 5e-3, "cpu hmc adapt model %d rel=%.3e max=%.3e",
                  mk, rl, ma);
        }
    }

    // 2. HMC analytical MVN posterior mean & covariance recovery.
    {
        const uint32_t C = 64u, D = 4u, n_draws = 400u;
        float mu[4] = {1.2f, -0.7f, 0.5f, -1.1f};
        float prec[16];
        double cov_true[16];
        make_spd_prec(D, &seed, prec, cov_true);
        float *qi = (float *)calloc((size_t)C * D, sizeof(float));
        float *qf = (float *)malloc((size_t)C * D * sizeof(float));
        float *dr = (float *)malloc((size_t)C * n_draws * D * sizeof(float));
        bm_mcmc_model_desc m = {BM_MCMC_MODEL_MVN_PREC, D, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
        bm_mcmc_cpu_model cm = {mu, prec, NULL, NULL, NULL, NULL, NULL};
        bm_mcmc_hmc_params hp = {C, n_draws, 100u, 10u, 0.25f, 0.70f, 777ull, 0u,
                                 BM_MCMC_FLAG_ADAPT_STEP};
        CHECK(bm_cpu_mcmc_hmc_f32(&m, &cm, NULL, qi, qf, dr, NULL, &hp, NULL) ==
                  BM_OK,
              "hmc mvn recovery");
        double emean[4] = {0}, ecov[16] = {0};
        const size_t tot = (size_t)C * n_draws;
        for (size_t s = 0u; s < tot; s++)
            for (uint32_t j = 0u; j < D; j++) emean[j] += (double)dr[s * D + j];
        for (uint32_t j = 0u; j < D; j++) emean[j] /= (double)tot;
        for (size_t s = 0u; s < tot; s++)
            for (uint32_t i = 0u; i < D; i++)
                for (uint32_t j = 0u; j < D; j++)
                    ecov[i * D + j] += ((double)dr[s * D + i] - emean[i]) *
                                       ((double)dr[s * D + j] - emean[j]);
        double max_me = 0.0, max_ce = 0.0;
        for (uint32_t i = 0u; i < D; i++) {
            double me = fabs(emean[i] - (double)mu[i]);
            if (me > max_me) max_me = me;
            for (uint32_t j = 0u; j < D; j++) {
                double ce = fabs(ecov[i * D + j] / (double)tot - cov_true[i * D + j]);
                if (ce > max_ce) max_ce = ce;
            }
        }
        CHECK(max_me < 0.05 && max_ce < 0.06,
              "HMC analytical MVN mean_err=%.4f cov_err=%.4f", max_me, max_ce);
        free(qi);
        free(qf);
        free(dr);
    }

    // 3. NUTS pure-double bit-for-bit trajectory depth/accept parity + Neal's Funnel!
    {
        const uint32_t C = 16u, D = 8u;
        float prec[64], mu[8], qi[16 * 8], qf[16 * 8], ac[16];
        uint32_t dep[16], ref_dep[16];
        double ref_qf[16 * 8], ref_ac[16];
        make_spd_prec(D, &seed, prec, NULL);
        for (uint32_t j = 0u; j < D; j++) mu[j] = (float)(0.3 * rng_norm(&seed));
        for (uint32_t i = 0u; i < C * D; i++) qi[i] = (float)(0.5 * rng_norm(&seed));
        bm_mcmc_model_desc m = {BM_MCMC_MODEL_MVN_PREC, D, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
        bm_mcmc_cpu_model cm = {mu, prec, NULL, NULL, NULL, NULL, NULL};
        bm_mcmc_nuts_params np = {C, 8u, 0u, 6u, 0.15f, 0.80f, 1000.0f, 1234ull, 0u, 0u};
        CHECK(bm_cpu_mcmc_nuts_f32(&m, &cm, NULL, qi, qf, NULL, ac, dep, &np,
                                   NULL) == BM_OK,
              "cpu nuts parity");
        ref_nuts_double(&m, &cm, NULL, qi, ref_qf, ref_ac, ref_dep, &np);
        uint32_t dep_mis = 0u;
        for (uint32_t c = 0u; c < C; c++)
            if (dep[c] != ref_dep[c]) dep_mis++;
        double rl = 0.0, ma = 0.0, arl = 0.0, ama = 0.0;
        rel_l2_and_max(qf, ref_qf, (size_t)C * D, &rl, &ma);
        rel_l2_and_max(ac, ref_ac, C, &arl, &ama);
        CHECK(dep_mis == 0u && rl < 1e-4 && arl < 1e-4,
              "NUTS vs double dep_mis=%u rl=%.3e arl=%.3e", dep_mis, rl, arl);

        // Neal's Funnel moment recovery (sigma_v = 1.0, D = 5).
        const uint32_t FC = 64u, FD = 5u, FS = 300u;
        float *fqi = (float *)calloc((size_t)FC * FD, sizeof(float));
        float *fqf = (float *)malloc((size_t)FC * FD * sizeof(float));
        float *fdr = (float *)malloc((size_t)FC * FS * FD * sizeof(float));
        bm_mcmc_model_desc fm = {BM_MCMC_MODEL_FUNNEL, FD, 0u, 0u, 0.0f, 1.0f, 0.0f, 0.0f};
        bm_mcmc_nuts_params fnp = {FC, FS, 150u, 6u, 0.12f, 0.85f, 1000.0f, 555ull, 0u,
                                   BM_MCMC_FLAG_ADAPT_STEP};
        CHECK(bm_cpu_mcmc_nuts_f32(&fm, NULL, NULL, fqi, fqf, fdr, NULL, NULL,
                                   &fnp, NULL) == BM_OK,
              "nuts funnel");
        double mv = 0.0, vv = 0.0, mx = 0.0;
        const size_t ftot = (size_t)FC * FS;
        for (size_t s = 0u; s < ftot; s++) {
            double v = (double)fdr[s * FD + 0u];
            mv += v;
            vv += v * v;
            mx += (double)fdr[s * FD + 1u];
        }
        mv /= (double)ftot;
        vv = vv / (double)ftot - mv * mv;
        mx /= (double)ftot;
        CHECK(fabs(mv) < 0.12 && fabs(vv - 1.0) < 0.25 && fabs(mx) < 0.15,
              "NUTS Funnel moments: E[v]=%.3f Var(v)=%.3f E[x1]=%.3f", mv, vv, mx);
        free(fqi);
        free(fqf);
        free(fdr);
    }

    // 4. SVGD pure-double parity, zero-drift symmetry, & Gaussian convergence.
    {
        const uint32_t M = 64u, D = 8u;
        float xi[64 * 8], xf[64 * 8];
        double ref_xf[64 * 8];
        for (uint32_t i = 0u; i < M * D; i++) xi[i] = (float)(2.0 * rng_norm(&seed));
        bm_mcmc_model_desc m = {BM_MCMC_MODEL_MVN_DIAG, D, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
        for (int opt = 0; opt <= 2; opt++) {
            bm_mcmc_svgd_params sp = {M, 10u, 0.15f, opt == 0 ? 4.0f : 0.0f,
                                      (bm_mcmc_svgd_opt)opt, 0.9f, 1e-6f, 0u, 0u};
            CHECK(bm_cpu_mcmc_svgd_f32(&m, NULL, xi, xf, NULL, &sp, NULL) == BM_OK,
                  "cpu svgd opt %d", opt);
            ref_svgd_double(&m, NULL, xi, ref_xf, &sp);
            double rl = 0.0, ma = 0.0;
            rel_l2_and_max(xf, ref_xf, (size_t)M * D, &rl, &ma);
            CHECK(rl < 1e-4 && ma < 1e-3, "cpu svgd opt %d rl=%.3e ma=%.3e",
                  opt, rl, ma);
        }
        // Zero-drift symmetry preservation on symmetric particles around N(0, I) in D=8.
        for (uint32_t i = 0u; i < M / 2u; i++) {
            for (uint32_t j = 0u; j < D; j++) {
                float v = (float)(1.5 * rng_norm(&seed));
                xi[i * D + j] = v;
                xi[(M - 1u - i) * D + j] = -v;
            }
        }
        bm_mcmc_svgd_params sp_sym = {M, 25u, 0.2f, 0.0f, BM_MCMC_SVGD_OPT_RMSPROP,
                                      0.9f, 1e-6f, 0u, 0u};
        CHECK(bm_cpu_mcmc_svgd_f32(&m, NULL, xi, xf, NULL, &sp_sym, NULL) == BM_OK,
              "svgd symmetry");
        double max_drift = 0.0;
        for (uint32_t j = 0u; j < D; j++) {
            double mn = 0.0;
            for (uint32_t i = 0u; i < M; i++) mn += (double)xf[i * D + j];
            mn /= (double)M;
            if (fabs(mn) > max_drift) max_drift = fabs(mn);
        }
        CHECK(max_drift < 1e-5, "SVGD symmetry drift=%.3e", max_drift);

        // Analytical Gaussian mean/variance convergence in 1D/2D (M=64, D=2).
        const uint32_t D2 = 2u;
        float xi2[64 * 2], xf2[64 * 2];
        float mu2[2] = {1.5f, -0.75f};
        float pr2[2] = {1.0f, 2.0f}; // true variances: 1.0 and 0.5
        for (uint32_t i = 0u; i < M * D2; i++) xi2[i] = (float)(2.0 * rng_norm(&seed));
        bm_mcmc_model_desc m2 = {BM_MCMC_MODEL_MVN_DIAG, D2, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
        bm_mcmc_cpu_model cm2 = {mu2, pr2, NULL, NULL, NULL, NULL, NULL};
        bm_mcmc_svgd_params sp_g = {M, 80u, 0.15f, 0.0f, BM_MCMC_SVGD_OPT_RMSPROP,
                                    0.9f, 1e-6f, 0u, 0u};
        CHECK(bm_cpu_mcmc_svgd_f32(&m2, &cm2, xi2, xf2, NULL, &sp_g, NULL) == BM_OK,
              "svgd gaussian convergence");
        double mn0 = 0.0, mn1 = 0.0, v0 = 0.0, v1 = 0.0;
        for (uint32_t i = 0u; i < M; i++) {
            mn0 += (double)xf2[i * 2u + 0u];
            mn1 += (double)xf2[i * 2u + 1u];
        }
        mn0 /= (double)M;
        mn1 /= (double)M;
        for (uint32_t i = 0u; i < M; i++) {
            double d0 = (double)xf2[i * 2u + 0u] - mn0;
            double d1 = (double)xf2[i * 2u + 1u] - mn1;
            v0 += d0 * d0;
            v1 += d1 * d1;
        }
        v0 /= (double)M;
        v1 /= (double)M;
        CHECK(fabs(mn0 - 1.5) < 0.1 && fabs(mn1 + 0.75) < 0.1 &&
                  fabs(v0 - 1.0) < 0.25 && fabs(v1 - 0.5) < 0.15,
              "SVGD 2D Gaussian mean=(%.3f,%.3f) var=(%.3f,%.3f)", mn0, mn1, v0, v1);
    }

    // 5. PT-MALA multi-modal mode-mixing on well-separated bimodal GMM (±3.5).
    {
        const uint32_t C = 32u, R = 8u, D = 4u, steps = 400u;
        float means[8] = {3.5f, 0.0f, 0.0f, 0.0f, -3.5f, 0.0f, 0.0f, 0.0f};
        float iv[2] = {1.0f, 1.0f};
        float lw[2] = {0.0f, 0.0f};
        float *qi = (float *)malloc((size_t)C * R * D * sizeof(float));
        float *qf = (float *)malloc((size_t)C * R * D * sizeof(float));
        float *cd = (float *)malloc((size_t)C * steps * D * sizeof(float));
        float sw[7];
        // Initialize ALL chains strictly inside the +3.5 mode!
        for (uint32_t i = 0u; i < C * R; i++) {
            qi[i * D + 0u] = 3.5f;
            for (uint32_t j = 1u; j < D; j++) qi[i * D + j] = 0.0f;
        }
        bm_mcmc_model_desc m = {BM_MCMC_MODEL_GMM, D, 0u, 2u, 0.0f, 0.0f, 0.0f, 0.0f};
        bm_mcmc_cpu_model cm = {NULL, NULL, NULL, NULL, means, iv, lw};
        bm_mcmc_pt_mala_params pp = {C, R, steps, 200u, 1u, 0.45f, 0.03f, 888ull, 0u, 0u};
        bm_mcmc_pt_mala_info info;
        CHECK(bm_cpu_mcmc_pt_mala_f32(&m, &cm, NULL, NULL, qi, qf, cd, NULL, sw,
                                      &pp, &info) == BM_OK,
              "pt-mala bimodal gmm");
        size_t pos_cnt = 0u, neg_cnt = 0u;
        double mx0 = 0.0;
        const size_t tot = (size_t)C * steps;
        for (size_t s = 0u; s < tot; s++) {
            double x0 = (double)cd[s * D + 0u];
            mx0 += x0;
            if (x0 > 0.0) pos_cnt++;
            else neg_cnt++;
        }
        mx0 /= (double)tot;
        double neg_frac = (double)neg_cnt / (double)tot;
        CHECK(pos_cnt > 0u && neg_frac > 0.25 && neg_frac < 0.75 &&
                  fabs(mx0) < 0.9 && info.mean_swap_rate > 0.1,
              "PT-MALA mode mixing pos=%zu neg_frac=%.3f mean=%.3f swap=%.3f",
              pos_cnt, neg_frac, mx0, info.mean_swap_rate);
        free(qi);
        free(qf);
        free(cd);
    }

    // 6. Diagnostics pure-double parity + white noise R_hat->1, ESS->C*S + NaN breakdown.
    {
        const uint32_t C = 8u, S = 512u, D = 13u;
        float *dr = (float *)malloc((size_t)C * S * D * sizeof(float));
        // Mix of AR(1) correlated parameters and i.i.d. white noise.
        for (uint32_t c = 0u; c < C; c++) {
            for (uint32_t d = 0u; d < D; d++) {
                double phi = (d < 6u) ? 0.0 : 0.75;
                double x = rng_norm(&seed);
                for (uint32_t s = 0u; s < S; s++) {
                    x = phi * x + sqrt(1.0 - phi * phi) * rng_norm(&seed);
                    dr[((size_t)c * S + s) * D + d] = (float)(10.0 + x);
                }
            }
        }
        float rh[13], es[13], mn[13], vr[13];
        double r_rh[13], r_es[13], r_mn[13], r_vr[13];
        bm_mcmc_diag_params dp = {C, S, D, 0u, 0u};
        bm_mcmc_diag_info dinfo;
        CHECK(bm_cpu_mcmc_diagnostics_f32(dr, rh, es, mn, vr, &dp, &dinfo) == BM_OK,
              "cpu diag");
        ref_diag_double(dr, C, S, D, r_rh, r_es, r_mn, r_vr);
        double r1 = 0.0, m1 = 0.0, r2 = 0.0, m2 = 0.0;
        rel_l2_and_max(rh, r_rh, D, &r1, &m1);
        rel_l2_and_max(es, r_es, D, &r2, &m2);
        CHECK(r1 < 1e-5 && r2 < 1e-5,
              "diag vs double rhat_rl=%.3e ess_rl=%.3e", r1, r2);
        // Check white-noise dims [0..5]: R_hat near 1, ESS near C*S = 4096.
        for (uint32_t d = 0u; d < 6u; d++) {
            CHECK(rh[d] < 1.02f && es[d] > 3200.0f && es[d] < 5000.0f,
                  "white noise d=%u rhat=%.4f ess=%.1f", d, rh[d], es[d]);
        }
        // Check AR(1) dims [6..12] have strictly lower ESS than white noise.
        for (uint32_t d = 6u; d < D; d++) {
            CHECK(es[d] < 1500.0f, "AR1 d=%u ess=%.1f", d, es[d]);
        }
        // Non-finite input must report BM_MCMC_STATUS_BREAKDOWN.
        dr[0] = NAN;
        CHECK(bm_cpu_mcmc_diagnostics_f32(dr, rh, es, mn, vr, &dp, &dinfo) == BM_OK,
              "diag nan ok");
        CHECK(dinfo.n_nonfinite == 1u &&
                  dinfo.status_flag == BM_MCMC_STATUS_BREAKDOWN,
              "diag nan breakdown nf=%u st=%u", dinfo.n_nonfinite,
              dinfo.status_flag);
        // W == 0 && B > 0 (stuck chains at distinct constants) -> rhat=Inf, BREAKDOWN!
        for (uint32_t c = 0u; c < C; c++) {
            for (uint32_t s = 0u; s < S; s++) {
                for (uint32_t d = 0u; d < D; d++) {
                    dr[((size_t)c * S + s) * D + d] = (float)(c + 1u);
                }
            }
        }
        CHECK(bm_cpu_mcmc_diagnostics_f32(dr, rh, es, mn, vr, &dp, &dinfo) == BM_OK,
              "diag stuck chains ok");
        CHECK(isinf(rh[0]) && rh[0] > 0.0f && es[0] == 0.0f &&
                  dinfo.n_nonfinite == D &&
                  dinfo.status_flag == BM_MCMC_STATUS_BREAKDOWN,
              "diag stuck chains breakdown nf=%u st=%u rh=%.3f",
              dinfo.n_nonfinite, dinfo.status_flag, rh[0]);
        free(dr);
    }
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int failed;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    uint64_t seed = 9000ull + (uint64_t)a->tid * 131ull;
    const uint32_t C = 8u, D = 16u;
    float qi[8 * 16], qf[8 * 16], dr[8 * 16 * 16], rh[16], es[16];
    for (uint32_t i = 0u; i < C * D; i++) qi[i] = (float)rng_norm(&seed);
    bm_mcmc_model_desc m = {BM_MCMC_MODEL_MVN_DIAG, D, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
    bm_mcmc_hmc_params hp = {C, 16u, 4u, 4u, 0.15f, 0.65f, 100ull + a->tid, 2u, 0u};
    bm_mcmc_nuts_params np = {C, 4u, 0u, 4u, 0.15f, 0.8f, 1000.0f, 200ull + a->tid, 2u, 0u};
    bm_mcmc_svgd_params sp = {16u, 4u, 0.1f, 0.0f, BM_MCMC_SVGD_OPT_RMSPROP, 0.9f, 1e-6f, 2u, 0u};
    bm_mcmc_pt_mala_params pp = {4u, 2u, 8u, 0u, 1u, 0.2f, 0.1f, 300ull + a->tid, 2u, 0u};
    bm_mcmc_diag_params dp = {C, 16u, D, 2u, 0u};
    float xi[16 * 16], xf[16 * 16];
    for (uint32_t i = 0u; i < 16u * 16u; i++) xi[i] = (float)rng_norm(&seed);
    if (bm_cpu_mcmc_hmc_f32(&m, NULL, NULL, qi, qf, dr, NULL, &hp, NULL) != BM_OK ||
        bm_cpu_mcmc_nuts_f32(&m, NULL, NULL, qi, qf, NULL, NULL, NULL, &np, NULL) != BM_OK ||
        bm_cpu_mcmc_svgd_f32(&m, NULL, xi, xf, NULL, &sp, NULL) != BM_OK ||
        bm_cpu_mcmc_pt_mala_f32(&m, NULL, NULL, NULL, qi, qf, NULL, NULL, NULL, &pp, NULL) != BM_OK ||
        bm_cpu_mcmc_diagnostics_f32(dr, rh, es, NULL, NULL, &dp, NULL) != BM_OK) {
        a->failed = 1;
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].failed = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].failed == 0, "cpu tsan worker %u failed", i);
    }
}
// ---------------------------------------------------------------------------
// Metal GPU, Whole-Machine HETERO, Private-Buffer, Canary & TSan HW Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 64u ? bytes : 64u
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev,
                                       id<MTLCommandQueue> q, const void *src,
                                       size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> priv =
        [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> stg =
            [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
        memcpy(stg.contents, src, bytes);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:stg
                sourceOffset:0u
                    toBuffer:priv
           destinationOffset:0u
                        size:bytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return priv;
}

static void readback_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> priv, void *dst, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> stg =
        [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:priv
            sourceOffset:0u
                toBuffer:stg
       destinationOffset:0u
                    size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static void check_canary_range(id<MTLBuffer> buf, size_t off, size_t doc_bytes,
                               const char *label)
{
    const uint8_t *p = (const uint8_t *)buf.contents;
    for (size_t i = 0u; i < off; i++) {
        CHECK(p[i] == 0xA5u, "%s pre-canary corrupted at %zu (got 0x%02x)",
              label, i, p[i]);
        if (p[i] != 0xA5u) break;
    }
    for (size_t i = off + doc_bytes; i < buf.length; i++) {
        CHECK(p[i] == 0xA5u, "%s post-canary corrupted at %zu (got 0x%02x)",
              label, i, p[i]);
        if (p[i] != 0xA5u) break;
    }
}

static void test_gpu_parity_all_tiers(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mcmc *eng_gpu = NULL, *eng_auto = NULL, *eng_het = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_mcmc_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MCMC_GPU, &eng_gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);
    CHECK(bm_gpu_mcmc_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MCMC_AUTO, &eng_auto, msg, sizeof msg) == BM_OK,
          "create auto: %s", msg);
    CHECK(bm_gpu_mcmc_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MCMC_HETERO, &eng_het, msg, sizeof msg) ==
              BM_OK,
          "create hetero: %s", msg);
    if (!eng_gpu || !eng_auto || !eng_het) return;

    uint64_t seed = 12010ull;

    // 1. HMC across MVN64_SG (D=32), MVN128_SG (D=96), Generic (D=144), and Flash-LogReg (D=64, 128).
    {
        const uint32_t dims[3] = {32u, 96u, 144u};
        for (int ti = 0; ti < 3; ti++) {
            const uint32_t C = 64u, D = dims[ti];
            id<MTLBuffer> mu_b = make_shared(dev, D * 4u);
            id<MTLBuffer> pr_b = make_shared(dev, (size_t)D * D * 4u);
            id<MTLBuffer> im_b = make_shared(dev, D * 4u);
            id<MTLBuffer> qi_b = make_shared(dev, (size_t)C * D * 4u);
            id<MTLBuffer> qf_g = make_shared(dev, (size_t)C * D * 4u);
            id<MTLBuffer> ac_g = make_shared(dev, C * 4u);
            float *qf_c = (float *)malloc((size_t)C * D * sizeof(float));
            float *ac_c = (float *)malloc(C * sizeof(float));
            make_spd_prec(D, &seed, (float *)pr_b.contents, NULL);
            for (uint32_t j = 0u; j < D; j++) {
                ((float *)mu_b.contents)[j] = (float)(0.2 * rng_norm(&seed));
                ((float *)im_b.contents)[j] = (float)(0.8 + 0.4 * rng_u01(&seed));
            }
            for (uint32_t i = 0u; i < C * D; i++)
                ((float *)qi_b.contents)[i] = (float)(0.4 * rng_norm(&seed));
            bm_mcmc_model_desc m = {BM_MCMC_MODEL_MVN_PREC, D, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
            bm_mcmc_cpu_model cm = {(const float *)mu_b.contents,
                                    (const float *)pr_b.contents, NULL, NULL,
                                    NULL, NULL, NULL};
            bm_mcmc_gpu_model gm = {(__bridge void *)mu_b, 0u,
                                    (__bridge void *)pr_b, 0u, NULL, 0u, NULL,
                                    0u, NULL, 0u, NULL, 0u, NULL, 0u};
            bm_mcmc_hmc_params hp_fix = {C, 6u, 0u, 6u, 0.08f, 0.65f,
                                         120ull + (uint64_t)ti, 0u, 0u};
            bm_mcmc_hmc_params hp = {C, 6u, 4u, 6u, 0.08f, 0.65f, 120ull + (uint64_t)ti,
                                     0u, BM_MCMC_FLAG_ADAPT_STEP};
            bm_mcmc_hmc_info ci, gi;
            CHECK(bm_cpu_mcmc_hmc_f32(&m, &cm, (const float *)im_b.contents,
                                      (const float *)qi_b.contents, qf_c, NULL,
                                      ac_c, &hp_fix, &ci) == BM_OK,
                  "hmc mvn fixed cpu D=%u", D);
            CHECK(bm_gpu_mcmc_hmc_f32(eng_gpu, &m, &gm, (__bridge void *)im_b,
                                      (__bridge void *)qi_b, (__bridge void *)qf_g,
                                      NULL, (__bridge void *)ac_g, &hp_fix, &gi) == BM_OK,
                  "hmc mvn fixed gpu D=%u", D);
            double rl = 0.0, ma = 0.0;
            rel_l2_f32((const float *)qf_g.contents, qf_c, (size_t)C * D, &rl, &ma);
            CHECK(rl < 5e-5 && ma < 5e-4,
                  "hmc mvn fixed gpu vs cpu D=%u rl=%.3e ma=%.3e", D, rl, ma);

            CHECK(bm_cpu_mcmc_hmc_f32(&m, &cm, (const float *)im_b.contents,
                                      (const float *)qi_b.contents, qf_c, NULL,
                                      ac_c, &hp, &ci) == BM_OK,
                  "hmc mvn adapt cpu D=%u", D);
            CHECK(bm_gpu_mcmc_hmc_f32(eng_gpu, &m, &gm, (__bridge void *)im_b,
                                      (__bridge void *)qi_b, (__bridge void *)qf_g,
                                      NULL, (__bridge void *)ac_g, &hp, &gi) == BM_OK,
                  "hmc mvn adapt gpu D=%u", D);
            rel_l2_f32((const float *)qf_g.contents, qf_c, (size_t)C * D, &rl, &ma);
            CHECK(rl < 3e-3 && ma < 3e-2,
                  "hmc mvn adapt gpu vs cpu D=%u rl=%.3e ma=%.3e", D, rl, ma);
            free(qf_c);
            free(ac_c);
        }

        // Flash-LogReg HMC (GPU + HETERO vs CPU).
        const uint32_t C = 96u, D = 64u, N = 256u;
        id<MTLBuffer> x_b = make_shared(dev, (size_t)N * D * 4u);
        id<MTLBuffer> y_b = make_shared(dev, N * 4u);
        id<MTLBuffer> qi_b = make_shared(dev, (size_t)C * D * 4u);
        id<MTLBuffer> qf_g = make_shared(dev, (size_t)C * D * 4u);
        id<MTLBuffer> qf_h = make_shared(dev, (size_t)C * D * 4u);
        float *qf_c = (float *)malloc((size_t)C * D * sizeof(float));
        for (uint32_t i = 0u; i < N * D; i++)
            ((float *)x_b.contents)[i] = (float)(0.25 * rng_norm(&seed));
        for (uint32_t i = 0u; i < N; i++)
            ((float *)y_b.contents)[i] = (i & 1u) ? 1.0f : 0.0f;
        for (uint32_t i = 0u; i < C * D; i++)
            ((float *)qi_b.contents)[i] = (float)(0.15 * rng_norm(&seed));
        bm_mcmc_model_desc m = {BM_MCMC_MODEL_BAYES_LOGREG, D, N, 0u, 1.0f, 0.0f, 0.0f, 0.0f};
        bm_mcmc_cpu_model cm = {NULL, NULL, (const float *)x_b.contents,
                                (const float *)y_b.contents, NULL, NULL, NULL};
        bm_mcmc_gpu_model gm = {NULL, 0u, NULL, 0u, (__bridge void *)x_b, 0u,
                                (__bridge void *)y_b, 0u, NULL, 0u, NULL, 0u,
                                NULL, 0u};
        bm_mcmc_hmc_params hp = {C, 2u, 0u, 8u, 0.02f, 0.65f, 321ull, 0u, 0u};
        CHECK(bm_cpu_mcmc_hmc_f32(&m, &cm, NULL, (const float *)qi_b.contents,
                                  qf_c, NULL, NULL, &hp, NULL) == BM_OK,
              "logreg cpu");
        CHECK(bm_gpu_mcmc_hmc_f32(eng_gpu, &m, &gm, NULL, (__bridge void *)qi_b,
                                  (__bridge void *)qf_g, NULL, NULL, &hp,
                                  NULL) == BM_OK,
              "logreg gpu");
        CHECK(bm_gpu_mcmc_hmc_f32(eng_het, &m, &gm, NULL, (__bridge void *)qi_b,
                                  (__bridge void *)qf_h, NULL, NULL, &hp,
                                  NULL) == BM_OK,
              "logreg hetero");
        double rl1 = 0.0, ma1 = 0.0, rl2 = 0.0, ma2 = 0.0;
        rel_l2_f32((const float *)qf_g.contents, qf_c, (size_t)C * D, &rl1, &ma1);
        rel_l2_f32((const float *)qf_h.contents, qf_c, (size_t)C * D, &rl2, &ma2);
        CHECK(rl1 < 2e-4 && rl2 < 2e-4,
              "logreg gpu rl=%.3e hetero rl=%.3e", rl1, rl2);
        free(qf_c);
    }

    // 2. NUTS register-resident (D=32, depth=6) & general (D=144, depth=7) parity.
    {
        const uint32_t dims[2] = {32u, 144u};
        const uint32_t deps[2] = {6u, 7u};
        for (int ti = 0; ti < 2; ti++) {
            const uint32_t C = 64u, D = dims[ti];
            id<MTLBuffer> pr_b = make_shared(dev, (size_t)D * D * 4u);
            id<MTLBuffer> qi_b = make_shared(dev, (size_t)C * D * 4u);
            id<MTLBuffer> qf_g = make_shared(dev, (size_t)C * D * 4u);
            id<MTLBuffer> dp_g = make_shared(dev, C * 4u);
            float *qf_c = (float *)malloc((size_t)C * D * sizeof(float));
            uint32_t *dp_c = (uint32_t *)malloc(C * sizeof(uint32_t));
            make_spd_prec(D, &seed, (float *)pr_b.contents, NULL);
            for (uint32_t i = 0u; i < C * D; i++)
                ((float *)qi_b.contents)[i] = (float)(0.3 * rng_norm(&seed));
            bm_mcmc_model_desc m = {BM_MCMC_MODEL_MVN_PREC, D, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
            bm_mcmc_cpu_model cm = {NULL, (const float *)pr_b.contents, NULL,
                                    NULL, NULL, NULL, NULL};
            bm_mcmc_gpu_model gm = {NULL, 0u, (__bridge void *)pr_b, 0u, NULL,
                                    0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u};
            bm_mcmc_nuts_params np = {C, 4u, 0u, deps[ti], 0.12f, 0.8f, 1000.0f,
                                      500ull + (uint64_t)ti, 0u, 0u};
            CHECK(bm_cpu_mcmc_nuts_f32(&m, &cm, NULL, (const float *)qi_b.contents,
                                       qf_c, NULL, NULL, dp_c, &np, NULL) == BM_OK,
                  "nuts cpu ti=%d", ti);
            CHECK(bm_gpu_mcmc_nuts_f32(eng_gpu, &m, &gm, NULL,
                                       (__bridge void *)qi_b,
                                       (__bridge void *)qf_g, NULL, NULL,
                                       (__bridge void *)dp_g, &np, NULL) == BM_OK,
                  "nuts gpu ti=%d", ti);
            uint32_t dep_mis = 0u;
            const uint32_t *dg = (const uint32_t *)dp_g.contents;
            for (uint32_t c = 0u; c < C; c++)
                if (dg[c] != dp_c[c]) dep_mis++;
            double rl = 0.0, ma = 0.0;
            rel_l2_f32((const float *)qf_g.contents, qf_c, (size_t)C * D, &rl, &ma);
            CHECK(dep_mis == 0u && rl < 1e-4,
                  "nuts gpu vs cpu ti=%d dep_mis=%u rl=%.3e", ti, dep_mis, rl);
            free(qf_c);
            free(dp_c);
        }
    }

    // 3. SVGD Flash64 (M=64, D=64), Flash128 (M=64, D=96), & Generic (M=16, D=144).
    {
        const uint32_t Ms[3] = {64u, 64u, 16u};
        const uint32_t Ds[3] = {64u, 96u, 144u};
        for (int ti = 0; ti < 3; ti++) {
            const uint32_t M = Ms[ti], D = Ds[ti];
            id<MTLBuffer> xi_b = make_shared(dev, (size_t)M * D * 4u);
            id<MTLBuffer> xf_g = make_shared(dev, (size_t)M * D * 4u);
            float *xf_c = (float *)malloc((size_t)M * D * sizeof(float));
            for (uint32_t i = 0u; i < M * D; i++)
                ((float *)xi_b.contents)[i] = (float)(1.5 * rng_norm(&seed));
            bm_mcmc_model_desc m = {BM_MCMC_MODEL_MVN_DIAG, D, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
            bm_mcmc_svgd_params sp = {M, 8u, 0.12f, 0.0f,
                                      BM_MCMC_SVGD_OPT_RMSPROP, 0.9f, 1e-6f, 0u,
                                      0u};
            CHECK(bm_cpu_mcmc_svgd_f32(&m, NULL, (const float *)xi_b.contents,
                                       xf_c, NULL, &sp, NULL) == BM_OK,
                  "svgd cpu ti=%d", ti);
            CHECK(bm_gpu_mcmc_svgd_f32(eng_gpu, &m, NULL, (__bridge void *)xi_b,
                                       (__bridge void *)xf_g, NULL, &sp,
                                       NULL) == BM_OK,
                  "svgd gpu ti=%d", ti);
            double rl = 0.0, ma = 0.0;
            rel_l2_f32((const float *)xf_g.contents, xf_c, (size_t)M * D, &rl, &ma);
            CHECK(rl < 1e-4 && ma < 1e-3, "svgd gpu vs cpu ti=%d rl=%.3e ma=%.3e",
                  ti, rl, ma);
            free(xf_c);
        }
    }

    // 4. PT-MALA Fused Single-TG (R=8, D=64 GMM) & General (D=144) parity vs CPU.
    {
        const uint32_t Ds[2] = {64u, 144u};
        for (int ti = 0; ti < 2; ti++) {
            const uint32_t C = 16u, R = 8u, D = Ds[ti], K = 4u;
            id<MTLBuffer> gm_b = make_shared(dev, (size_t)K * D * 4u);
            id<MTLBuffer> qi_b = make_shared(dev, (size_t)C * R * D * 4u);
            id<MTLBuffer> qf_g = make_shared(dev, (size_t)C * R * D * 4u);
            id<MTLBuffer> sw_g = make_shared(dev, (R - 1u) * 4u);
            float *qf_c = (float *)malloc((size_t)C * R * D * sizeof(float));
            float sw_c[7];
            for (uint32_t i = 0u; i < K * D; i++)
                ((float *)gm_b.contents)[i] = (float)(1.2 * rng_norm(&seed));
            for (uint32_t i = 0u; i < C * R * D; i++)
                ((float *)qi_b.contents)[i] = (float)(0.5 * rng_norm(&seed));
            bm_mcmc_model_desc m = {BM_MCMC_MODEL_GMM, D, 0u, K, 0.0f, 0.0f, 0.0f, 0.0f};
            bm_mcmc_cpu_model cm = {NULL, NULL, NULL, NULL,
                                    (const float *)gm_b.contents, NULL, NULL};
            bm_mcmc_gpu_model gm = {NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u,
                                    (__bridge void *)gm_b, 0u, NULL, 0u, NULL, 0u};
            bm_mcmc_pt_mala_params pp = {C, R, 12u, 4u, 1u, 0.25f, 0.05f, 700ull + (uint64_t)ti,
                                         0u, 0u};
            CHECK(bm_cpu_mcmc_pt_mala_f32(&m, &cm, NULL, NULL,
                                          (const float *)qi_b.contents, qf_c,
                                          NULL, NULL, sw_c, &pp, NULL) == BM_OK,
                  "pt cpu ti=%d", ti);
            CHECK(bm_gpu_mcmc_pt_mala_f32(eng_gpu, &m, &gm, NULL, NULL,
                                          (__bridge void *)qi_b,
                                          (__bridge void *)qf_g, NULL, NULL,
                                          (__bridge void *)sw_g, &pp,
                                          NULL) == BM_OK,
                  "pt gpu ti=%d", ti);
            double rl = 0.0, ma = 0.0, srl = 0.0, sma = 0.0;
            rel_l2_f32((const float *)qf_g.contents, qf_c, (size_t)C * R * D, &rl, &ma);
            rel_l2_f32((const float *)sw_g.contents, sw_c, R - 1u, &srl, &sma);
            CHECK(rl < 2e-4 && srl < 1e-4,
                  "pt gpu vs cpu ti=%d rl=%.3e swap_rl=%.3e", ti, rl, srl);
            free(qf_c);
        }
    }

    // 5. Diagnostics across ALL 3 GPU FFT tiers: 4K (S=512), 8K R2C (S=8192), Global (S=10000, multi-chunk)!
    {
        const uint32_t Ss[3] = {512u, 8192u, 10000u};
        const uint32_t Cs[3] = {8u, 4u, 16u};
        const uint32_t Ds[3] = {32u, 16u, 40u};
        for (int ti = 0; ti < 3; ti++) {
            const uint32_t C = Cs[ti], S = Ss[ti], D = Ds[ti];
            id<MTLBuffer> dr_b = make_shared(dev, (size_t)C * S * D * 4u);
            id<MTLBuffer> rh_g = make_shared(dev, D * 4u);
            id<MTLBuffer> es_g = make_shared(dev, D * 4u);
            id<MTLBuffer> mn_g = make_shared(dev, D * 4u);
            id<MTLBuffer> vr_g = make_shared(dev, D * 4u);
            float *dr = (float *)dr_b.contents;
            for (uint32_t c = 0u; c < C; c++) {
                for (uint32_t d = 0u; d < D; d++) {
                    double phi = (d & 1u) ? 0.65 : 0.0;
                    double x = rng_norm(&seed);
                    for (uint32_t s = 0u; s < S; s++) {
                        x = phi * x + sqrt(1.0 - phi * phi) * rng_norm(&seed);
                        dr[((size_t)c * S + s) * D + d] = (float)(5.0 + x);
                    }
                }
            }
            float rh_c[40], es_c[40], mn_c[40], vr_c[40];
            bm_mcmc_diag_params dp = {C, S, D, 0u, 0u};
            CHECK(bm_cpu_mcmc_diagnostics_f32(dr, rh_c, es_c, mn_c, vr_c, &dp,
                                              NULL) == BM_OK,
                  "diag cpu tier=%d", ti);
            CHECK(bm_gpu_mcmc_diagnostics_f32(eng_gpu, (__bridge void *)dr_b,
                                              (__bridge void *)rh_g,
                                              (__bridge void *)es_g,
                                              (__bridge void *)mn_g,
                                              (__bridge void *)vr_g, &dp,
                                              NULL) == BM_OK,
                  "diag gpu tier=%d", ti);
            double rl1 = 0.0, ma1 = 0.0, rl2 = 0.0, ma2 = 0.0;
            rel_l2_f32((const float *)rh_g.contents, rh_c, D, &rl1, &ma1);
            rel_l2_f32((const float *)es_g.contents, es_c, D, &rl2, &ma2);
            CHECK(rl1 < 1e-5 && rl2 < 1e-4,
                  "diag gpu vs cpu tier=%d (S=%u) rhat_rl=%.3e ess_rl=%.3e",
                  ti, S, rl1, rl2);
        }

        // Cross-device W == 0 && B > 0 stuck-chains breakdown parity on GPU.
        {
            const uint32_t C = 4u, S = 16u, D = 8u;
            id<MTLBuffer> dr_b = make_shared(dev, (size_t)C * S * D * 4u);
            id<MTLBuffer> rh_g = make_shared(dev, D * 4u);
            id<MTLBuffer> es_g = make_shared(dev, D * 4u);
            float *dr = (float *)dr_b.contents;
            for (uint32_t c = 0u; c < C; c++)
                for (uint32_t s = 0u; s < S; s++)
                    for (uint32_t d = 0u; d < D; d++)
                        dr[((size_t)c * S + s) * D + d] = (float)(c + 1u);
            bm_mcmc_diag_params dp = {C, S, D, 0u, 0u};
            bm_mcmc_diag_info gi;
            CHECK(bm_gpu_mcmc_diagnostics_f32(eng_gpu, (__bridge void *)dr_b,
                                              (__bridge void *)rh_g,
                                              (__bridge void *)es_g, NULL, NULL,
                                              &dp, &gi) == BM_OK,
                  "diag gpu stuck chains");
            const float *rhp = (const float *)rh_g.contents;
            CHECK(isinf(rhp[0]) && rhp[0] > 0.0f && gi.n_nonfinite == D &&
                      gi.status_flag == BM_MCMC_STATUS_BREAKDOWN,
                  "diag gpu stuck breakdown nf=%u st=%u", gi.n_nonfinite,
                  gi.status_flag);
        }
    }

    bm_gpu_mcmc_free(eng_gpu);
    bm_gpu_mcmc_free(eng_auto);
    bm_gpu_mcmc_free(eng_het);
}

static void test_private_buffer_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mcmc *eng_gpu = NULL, *eng_auto = NULL, *eng_cpu = NULL, *eng_het = NULL;
    char msg[256] = {0};
    bm_gpu_mcmc_create((__bridge void *)dev, (__bridge void *)q, BM_MCMC_GPU, &eng_gpu, msg, sizeof msg);
    bm_gpu_mcmc_create((__bridge void *)dev, (__bridge void *)q, BM_MCMC_AUTO, &eng_auto, msg, sizeof msg);
    bm_gpu_mcmc_create((__bridge void *)dev, (__bridge void *)q, BM_MCMC_CPU, &eng_cpu, msg, sizeof msg);
    bm_gpu_mcmc_create((__bridge void *)dev, (__bridge void *)q, BM_MCMC_HETERO, &eng_het, msg, sizeof msg);

    // Edge case C == 1, M == 1, D == 1, R == 1, S == 4 with ALL MTLStorageModePrivate buffers!
    {
        float q0[1] = {0.75f}, mu[1] = {0.1f}, pr[1] = {2.0f}, im[1] = {1.0f};
        id<MTLBuffer> mu_p = make_private_copy(dev, q, mu, 4u);
        id<MTLBuffer> pr_p = make_private_copy(dev, q, pr, 4u);
        id<MTLBuffer> im_p = make_private_copy(dev, q, im, 4u);
        id<MTLBuffer> qi_p = make_private_copy(dev, q, q0, 4u);
        id<MTLBuffer> qf_p = make_private_copy(dev, q, NULL, 4u);
        id<MTLBuffer> dr_p = make_private_copy(dev, q, NULL, 16u);
        id<MTLBuffer> ac_p = make_private_copy(dev, q, NULL, 4u);
        id<MTLBuffer> dp_p = make_private_copy(dev, q, NULL, 4u);

        bm_mcmc_model_desc m = {BM_MCMC_MODEL_MVN_DIAG, 1u, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
        bm_mcmc_gpu_model gm = {(__bridge void *)mu_p, 0u, (__bridge void *)pr_p, 0u,
                                NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u};
        bm_mcmc_hmc_params hp = {1u, 4u, 0u, 4u, 0.1f, 0.65f, 11ull, 0u, 0u};
        CHECK(bm_gpu_mcmc_hmc_f32(eng_gpu, &m, &gm, (__bridge void *)im_p,
                                  (__bridge void *)qi_p, (__bridge void *)qf_p,
                                  (__bridge void *)dr_p, (__bridge void *)ac_p,
                                  &hp, NULL) == BM_OK,
              "private C=1 D=1 HMC GPU");
        CHECK(bm_gpu_mcmc_hmc_f32(eng_auto, &m, &gm, (__bridge void *)im_p,
                                  (__bridge void *)qi_p, (__bridge void *)qf_p,
                                  (__bridge void *)dr_p, (__bridge void *)ac_p,
                                  &hp, NULL) == BM_OK,
              "private C=1 D=1 HMC AUTO");

        bm_mcmc_nuts_params np = {1u, 4u, 0u, 4u, 0.1f, 0.8f, 1000.0f, 22ull, 0u, 0u};
        CHECK(bm_gpu_mcmc_nuts_f32(eng_gpu, &m, &gm, (__bridge void *)im_p,
                                   (__bridge void *)qi_p, (__bridge void *)qf_p,
                                   (__bridge void *)dr_p, (__bridge void *)ac_p,
                                   (__bridge void *)dp_p, &np, NULL) == BM_OK,
              "private C=1 D=1 NUTS GPU");
        CHECK(bm_gpu_mcmc_nuts_f32(eng_auto, &m, &gm, (__bridge void *)im_p,
                                   (__bridge void *)qi_p, (__bridge void *)qf_p,
                                   (__bridge void *)dr_p, (__bridge void *)ac_p,
                                   (__bridge void *)dp_p, &np, NULL) == BM_OK,
              "private C=1 D=1 NUTS AUTO");

        bm_mcmc_svgd_params sp = {1u, 4u, 0.1f, 0.0f, BM_MCMC_SVGD_OPT_RMSPROP, 0.9f, 1e-6f, 0u, 0u};
        id<MTLBuffer> acc_p = make_private_copy(dev, q, NULL, 4u);
        CHECK(bm_gpu_mcmc_svgd_f32(eng_gpu, &m, &gm, (__bridge void *)qi_p,
                                   (__bridge void *)qf_p, (__bridge void *)acc_p,
                                   &sp, NULL) == BM_OK,
              "private M=1 D=1 SVGD GPU");
        CHECK(bm_gpu_mcmc_svgd_f32(eng_auto, &m, &gm, (__bridge void *)qi_p,
                                   (__bridge void *)qf_p, (__bridge void *)acc_p,
                                   &sp, NULL) == BM_OK,
              "private M=1 D=1 SVGD AUTO");

        bm_mcmc_pt_mala_params pp = {1u, 1u, 4u, 0u, 1u, 0.2f, 0.05f, 33ull, 0u, 0u};
        CHECK(bm_gpu_mcmc_pt_mala_f32(eng_gpu, &m, &gm, NULL, NULL,
                                      (__bridge void *)qi_p,
                                      (__bridge void *)qf_p,
                                      (__bridge void *)dr_p,
                                      (__bridge void *)ac_p, NULL, &pp,
                                      NULL) == BM_OK,
              "private C=1 R=1 D=1 PT GPU");
        CHECK(bm_gpu_mcmc_pt_mala_f32(eng_auto, &m, &gm, NULL, NULL,
                                      (__bridge void *)qi_p,
                                      (__bridge void *)qf_p,
                                      (__bridge void *)dr_p,
                                      (__bridge void *)ac_p, NULL, &pp,
                                      NULL) == BM_OK,
              "private C=1 R=1 D=1 PT AUTO");

        // Diagnostics on private C=1 S=4 D=1 draws!
        float dr_vals[4] = {1.0f, 2.0f, 1.5f, 2.5f};
        id<MTLBuffer> dr4_p = make_private_copy(dev, q, dr_vals, 16u);
        id<MTLBuffer> rh_p = make_private_copy(dev, q, NULL, 4u);
        id<MTLBuffer> es_p = make_private_copy(dev, q, NULL, 4u);
        id<MTLBuffer> mn_p = make_private_copy(dev, q, NULL, 4u);
        id<MTLBuffer> vr_p = make_private_copy(dev, q, NULL, 4u);
        bm_mcmc_diag_params dgp = {1u, 4u, 1u, 0u, 0u};
        CHECK(bm_gpu_mcmc_diagnostics_f32(eng_gpu, (__bridge void *)dr4_p,
                                          (__bridge void *)rh_p,
                                          (__bridge void *)es_p,
                                          (__bridge void *)mn_p,
                                          (__bridge void *)vr_p, &dgp,
                                          NULL) == BM_OK,
              "private C=1 S=4 D=1 DIAG GPU");
        CHECK(bm_gpu_mcmc_diagnostics_f32(eng_auto, (__bridge void *)dr4_p,
                                          (__bridge void *)rh_p,
                                          (__bridge void *)es_p,
                                          (__bridge void *)mn_p,
                                          (__bridge void *)vr_p, &dgp,
                                          NULL) == BM_OK,
              "private C=1 S=4 D=1 DIAG AUTO");
        float rb_rh = 0.0f;
        readback_private(dev, q, rh_p, &rb_rh, 4u);
        CHECK(isfinite(rb_rh) && rb_rh > 0.5f, "private diag readback %.3f", rb_rh);

        // Strict single-slot private rejection under CPU and HETERO across EVERY active slot!
        id<MTLBuffer> sh = make_shared(dev, 256u);
        for (int i = 0; i < 64; i++) ((float *)sh.contents)[i] = 1.0f;
        id<MTLBuffer> sh_out1 = make_shared(dev, 256u);
        id<MTLBuffer> sh_out2 = make_shared(dev, 256u);
        id<MTLBuffer> sh_out3 = make_shared(dev, 256u);
        id<MTLBuffer> sh_out4 = make_shared(dev, 256u);
        bm_gpu_mcmc *reject_engs[2] = {eng_cpu, eng_het};
        for (int ei = 0; ei < 2; ei++) {
            bm_gpu_mcmc *re = reject_engs[ei];
            // HMC: test 7 individual slots (mu, prec, inv_mass, qi, qf, draws, accept).
            for (int sl = 0; sl < 7; sl++) {
                bm_mcmc_gpu_model g2 = {
                    (__bridge void *)(sl == 0 ? mu_p : sh), 0u,
                    (__bridge void *)(sl == 1 ? pr_p : sh), 0u,
                    NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u};
                CHECK(bm_gpu_mcmc_hmc_f32(
                          re, &m, &g2,
                          (__bridge void *)(sl == 2 ? im_p : sh),
                          (__bridge void *)(sl == 3 ? qi_p : sh),
                          (__bridge void *)(sl == 4 ? qf_p : sh_out1),
                          (__bridge void *)(sl == 5 ? dr_p : sh_out2),
                          (__bridge void *)(sl == 6 ? ac_p : sh_out3), &hp,
                          NULL) == BM_ERR_ARG,
                      "hmc reject private ei=%d slot=%d", ei, sl);
            }
            // NUTS: depth slot too.
            bm_mcmc_gpu_model gsh = {(__bridge void *)sh, 0u, (__bridge void *)sh, 0u,
                                     NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u};
            CHECK(bm_gpu_mcmc_nuts_f32(re, &m, &gsh, NULL, (__bridge void *)sh,
                                       (__bridge void *)sh_out1, NULL, NULL,
                                       (__bridge void *)dp_p, &np, NULL) == BM_ERR_ARG,
                  "nuts reject private depth ei=%d", ei);
            // SVGD: xi, xf, acc slots.
            for (int sl = 0; sl < 3; sl++) {
                CHECK(bm_gpu_mcmc_svgd_f32(
                          re, &m, &gsh,
                          (__bridge void *)(sl == 0 ? qi_p : sh),
                          (__bridge void *)(sl == 1 ? qf_p : sh_out1),
                          (__bridge void *)(sl == 2 ? acc_p : sh_out2), &sp,
                          NULL) == BM_ERR_ARG,
                      "svgd reject private ei=%d slot=%d", ei, sl);
            }
            // PT-MALA: betas, steps, qi, qf, cold, acc.
            for (int sl = 0; sl < 6; sl++) {
                CHECK(bm_gpu_mcmc_pt_mala_f32(
                          re, &m, &gsh,
                          (__bridge void *)(sl == 0 ? im_p : sh),
                          (__bridge void *)(sl == 1 ? im_p : sh),
                          (__bridge void *)(sl == 2 ? qi_p : sh),
                          (__bridge void *)(sl == 3 ? qf_p : sh_out1),
                          (__bridge void *)(sl == 4 ? dr_p : sh_out2),
                          (__bridge void *)(sl == 5 ? ac_p : sh_out3), NULL,
                          &pp, NULL) == BM_ERR_ARG,
                      "pt reject private ei=%d slot=%d", ei, sl);
            }
            // Diagnostics: dr, rh, es, mn, vr.
            for (int sl = 0; sl < 5; sl++) {
                CHECK(bm_gpu_mcmc_diagnostics_f32(
                          re,
                          (__bridge void *)(sl == 0 ? dr4_p : sh),
                          (__bridge void *)(sl == 1 ? rh_p : sh_out1),
                          (__bridge void *)(sl == 2 ? es_p : sh_out2),
                          (__bridge void *)(sl == 3 ? mn_p : sh_out3),
                          (__bridge void *)(sl == 4 ? vr_p : sh_out4), &dgp,
                          NULL) == BM_ERR_ARG,
                      "diag reject private ei=%d slot=%d", ei, sl);
            }
        }
    }

    bm_gpu_mcmc_free(eng_gpu);
    bm_gpu_mcmc_free(eng_auto);
    bm_gpu_mcmc_free(eng_cpu);
    bm_gpu_mcmc_free(eng_het);
}

static void test_hetero_extreme_splits(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mcmc *eng_het = NULL;
    char msg[256] = {0};
    bm_gpu_mcmc_create((__bridge void *)dev, (__bridge void *)q, BM_MCMC_HETERO,
                       &eng_het, msg, sizeof msg);
    if (!eng_het) return;

    uint64_t seed = 12020ull;
    const float splits[3] = {0.01f, 0.99f, 0.0f}; // 0.0 => adaptive calibration

    // Odd-dimension HMC + NUTS + SVGD + PT-MALA + Diagnostics hetero split parity!
    const uint32_t C = 131u, D = 37u;
    id<MTLBuffer> pr_b = make_shared(dev, (size_t)D * D * 4u);
    id<MTLBuffer> qi_b = make_shared(dev, (size_t)C * D * 4u);
    id<MTLBuffer> qf_h = make_shared(dev, (size_t)C * D * 4u);
    id<MTLBuffer> dr_h = make_shared(dev, (size_t)C * 8u * D * 4u);
    id<MTLBuffer> ac_h = make_shared(dev, C * 4u);
    id<MTLBuffer> dp_h = make_shared(dev, C * 4u);
    float *qf_c = (float *)malloc((size_t)C * D * sizeof(float));
    make_spd_prec(D, &seed, (float *)pr_b.contents, NULL);
    for (uint32_t i = 0u; i < C * D; i++)
        ((float *)qi_b.contents)[i] = (float)(0.3 * rng_norm(&seed));

    bm_mcmc_model_desc m = {BM_MCMC_MODEL_MVN_PREC, D, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
    bm_mcmc_cpu_model cm = {NULL, (const float *)pr_b.contents, NULL, NULL, NULL, NULL, NULL};
    bm_mcmc_gpu_model gm = {NULL, 0u, (__bridge void *)pr_b, 0u, NULL, 0u, NULL,
                            0u, NULL, 0u, NULL, 0u, NULL, 0u};
    bm_mcmc_hmc_params hp = {C, 8u, 0u, 6u, 0.08f, 0.65f, 1200ull, 0u, 0u};
    CHECK(bm_cpu_mcmc_hmc_f32(&m, &cm, NULL, (const float *)qi_b.contents, qf_c,
                              NULL, NULL, &hp, NULL) == BM_OK,
          "hetero hmc cpu ref");
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_mcmc_set_split(eng_het, splits[si]) == BM_OK, "set_split");
        CHECK(bm_gpu_mcmc_hmc_f32(eng_het, &m, &gm, NULL, (__bridge void *)qi_b,
                                  (__bridge void *)qf_h, (__bridge void *)dr_h,
                                  (__bridge void *)ac_h, &hp, NULL) == BM_OK,
              "hetero hmc split=%.2f", splits[si]);
        double rl = 0.0, ma = 0.0;
        rel_l2_f32((const float *)qf_h.contents, qf_c, (size_t)C * D, &rl, &ma);
        CHECK(rl < 2e-4, "hetero hmc split=%.2f rl=%.3e", splits[si], rl);
    }

    // NUTS extreme splits on odd C=131, D=37.
    bm_mcmc_nuts_params np = {C, 4u, 0u, 5u, 0.1f, 0.8f, 1000.0f, 1201ull, 0u, 0u};
    CHECK(bm_cpu_mcmc_nuts_f32(&m, &cm, NULL, (const float *)qi_b.contents, qf_c,
                               NULL, NULL, NULL, &np, NULL) == BM_OK,
          "hetero nuts cpu ref");
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_mcmc_set_split(eng_het, splits[si]) == BM_OK, "set_split");
        CHECK(bm_gpu_mcmc_nuts_f32(eng_het, &m, &gm, NULL, (__bridge void *)qi_b,
                                   (__bridge void *)qf_h, NULL,
                                   (__bridge void *)ac_h, (__bridge void *)dp_h,
                                   &np, NULL) == BM_OK,
              "hetero nuts split=%.2f", splits[si]);
        double rl = 0.0, ma = 0.0;
        rel_l2_f32((const float *)qf_h.contents, qf_c, (size_t)C * D, &rl, &ma);
        CHECK(rl < 2e-4, "hetero nuts split=%.2f rl=%.3e", splits[si], rl);
    }

    // SVGD extreme splits on odd M=97, D=37.
    {
        const uint32_t M = 97u;
        bm_mcmc_svgd_params sp = {M, 5u, 0.1f, 0.0f, BM_MCMC_SVGD_OPT_RMSPROP,
                                  0.9f, 1e-6f, 0u, 0u};
        bm_mcmc_model_desc md = {BM_MCMC_MODEL_MVN_DIAG, D, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
        CHECK(bm_cpu_mcmc_svgd_f32(&md, NULL, (const float *)qi_b.contents, qf_c,
                                   NULL, &sp, NULL) == BM_OK,
              "hetero svgd cpu ref");
        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_mcmc_set_split(eng_het, splits[si]) == BM_OK, "set_split");
            CHECK(bm_gpu_mcmc_svgd_f32(eng_het, &md, NULL, (__bridge void *)qi_b,
                                       (__bridge void *)qf_h, NULL, &sp,
                                       NULL) == BM_OK,
                  "hetero svgd split=%.2f", splits[si]);
            double rl = 0.0, ma = 0.0;
            rel_l2_f32((const float *)qf_h.contents, qf_c, (size_t)M * D, &rl, &ma);
            CHECK(rl < 2e-4, "hetero svgd split=%.2f rl=%.3e", splits[si], rl);
        }
    }

    // Diagnostics extreme splits on odd D=101, S=128, C=8 + shape-key change!
    {
        const uint32_t DC = 8u, DS = 128u, DD = 101u;
        id<MTLBuffer> d_b = make_shared(dev, (size_t)DC * DS * DD * 4u);
        id<MTLBuffer> rh_h = make_shared(dev, DD * 4u);
        id<MTLBuffer> es_h = make_shared(dev, DD * 4u);
        float *dr = (float *)d_b.contents;
        for (size_t i = 0u; i < (size_t)DC * DS * DD; i++)
            dr[i] = (float)rng_norm(&seed);
        float rh_c[101], es_c[101];
        bm_mcmc_diag_params dgp = {DC, DS, DD, 0u, 0u};
        CHECK(bm_cpu_mcmc_diagnostics_f32(dr, rh_c, es_c, NULL, NULL, &dgp,
                                          NULL) == BM_OK,
              "hetero diag cpu ref");
        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_mcmc_set_split(eng_het, splits[si]) == BM_OK, "set_split");
            CHECK(bm_gpu_mcmc_diagnostics_f32(eng_het, (__bridge void *)d_b,
                                              (__bridge void *)rh_h,
                                              (__bridge void *)es_h, NULL, NULL,
                                              &dgp, NULL) == BM_OK,
                  "hetero diag split=%.2f", splits[si]);
            double rl1 = 0.0, ma1 = 0.0, rl2 = 0.0, ma2 = 0.0;
            rel_l2_f32((const float *)rh_h.contents, rh_c, DD, &rl1, &ma1);
            rel_l2_f32((const float *)es_h.contents, es_c, DD, &rl2, &ma2);
            CHECK(rl1 < 1e-5 && rl2 < 1e-4,
                  "hetero diag split=%.2f rh=%.3e es=%.3e", splits[si], rl1, rl2);
        }
        // Shape-key change recalibration check on adaptive mode (split == 0.0f).
        bm_mcmc_diag_params dgp2 = {DC, DS, 64u, 0u, 0u};
        CHECK(bm_gpu_mcmc_diagnostics_f32(eng_het, (__bridge void *)d_b,
                                          (__bridge void *)rh_h,
                                          (__bridge void *)es_h, NULL, NULL,
                                          &dgp2, NULL) == BM_OK,
              "hetero diag shape-key change");
    }

    free(qf_c);
    bm_gpu_mcmc_free(eng_het);
}

static void test_encode_chaining_and_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_mcmc *eng = NULL;
    char msg[256] = {0};
    bm_gpu_mcmc_create((__bridge void *)dev, (__bridge void *)q, BM_MCMC_GPU,
                       &eng, msg, sizeof msg);
    if (!eng) return;

    // Chain ALL 5 encoders (HMC -> Diagnostics, NUTS, SVGD, PT-MALA) inside ONE
    // MTLCommandBuffer with off = 4u and 0xA5 guard canaries placed IMMEDIATELY
    // before off and at off + documented_bytes on EVERY public output buffer!
    const size_t off = 4u;
    const uint32_t C = 8u, D = 16u, S = 16u, R = 4u, M = 16u;
    uint64_t seed = 12030ull;

    id<MTLBuffer> qi_b = make_shared(dev, off + (size_t)C * R * D * 4u + 64u);
    for (uint32_t i = 0u; i < C * R * D; i++)
        ((float *)((uint8_t *)qi_b.contents + off))[i] = (float)(0.4 * rng_norm(&seed));

    id<MTLBuffer> h_qf = make_shared(dev, off + (size_t)C * D * 4u + 64u);
    id<MTLBuffer> h_dr = make_shared(dev, off + (size_t)C * S * D * 4u + 64u);
    id<MTLBuffer> h_ac = make_shared(dev, off + (size_t)C * 4u + 64u);
    id<MTLBuffer> h_sm = make_shared(dev, off + BM_MCMC_HMC_SUMMARY_FLOATS * 4u + 64u);

    id<MTLBuffer> d_rh = make_shared(dev, off + (size_t)D * 4u + 64u);
    id<MTLBuffer> d_es = make_shared(dev, off + (size_t)D * 4u + 64u);
    id<MTLBuffer> d_mn = make_shared(dev, off + (size_t)D * 4u + 64u);
    id<MTLBuffer> d_vr = make_shared(dev, off + (size_t)D * 4u + 64u);
    id<MTLBuffer> d_sm = make_shared(dev, off + BM_MCMC_DIAG_SUMMARY_U32 * 4u + 64u);

    id<MTLBuffer> n_qf = make_shared(dev, off + (size_t)C * D * 4u + 64u);
    id<MTLBuffer> n_ac = make_shared(dev, off + (size_t)C * 4u + 64u);
    id<MTLBuffer> n_dp = make_shared(dev, off + (size_t)C * 4u + 64u);
    id<MTLBuffer> n_sm = make_shared(dev, off + BM_MCMC_NUTS_SUMMARY_FLOATS * 4u + 64u);

    id<MTLBuffer> s_xf = make_shared(dev, off + (size_t)M * D * 4u + 64u);
    id<MTLBuffer> s_acc = make_shared(dev, off + (size_t)M * D * 4u + 64u);
    id<MTLBuffer> s_sm = make_shared(dev, off + BM_MCMC_SVGD_SUMMARY_FLOATS * 4u + 64u);

    id<MTLBuffer> p_qf = make_shared(dev, off + (size_t)C * R * D * 4u + 64u);
    id<MTLBuffer> p_cd = make_shared(dev, off + (size_t)C * 8u * D * 4u + 64u);
    id<MTLBuffer> p_ac = make_shared(dev, off + (size_t)C * R * 4u + 64u);
    id<MTLBuffer> p_sw = make_shared(dev, off + (size_t)(R - 1u) * 4u + 64u);
    id<MTLBuffer> p_sm = make_shared(dev, off + BM_MCMC_PT_SUMMARY_FLOATS * 4u + 64u);

    id<MTLBuffer> all_outs[] = {h_qf, h_dr, h_ac, h_sm, d_rh, d_es, d_mn, d_vr,
                                d_sm, n_qf, n_ac, n_dp, n_sm, s_xf, s_acc, s_sm,
                                p_qf, p_cd, p_ac, p_sw, p_sm};
    for (size_t i = 0u; i < sizeof(all_outs) / sizeof(all_outs[0]); i++) {
        memset(all_outs[i].contents, 0xA5, all_outs[i].length);
    }
    memset((uint8_t *)s_acc.contents + off, 0, (size_t)M * D * 4u);

    bm_mcmc_model_desc md = {BM_MCMC_MODEL_MVN_DIAG, D, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
    bm_mcmc_hmc_params hp = {C, S, 4u, 6u, 0.15f, 0.65f, 111ull, 0u, 0u};
    bm_mcmc_diag_params dgp = {C, S, D, 0u, 0u};
    bm_mcmc_nuts_params np = {C, 4u, 0u, 4u, 0.15f, 0.8f, 1000.0f, 222ull, 0u, 0u};
    bm_mcmc_svgd_params sp = {M, 4u, 0.1f, 0.0f, BM_MCMC_SVGD_OPT_RMSPROP, 0.9f, 1e-6f, 0u, 0u};
    bm_mcmc_pt_mala_params pp = {C, R, 8u, 2u, 1u, 0.25f, 0.05f, 333ull, 0u, 0u};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_mcmc_hmc_f32_encode(eng, (__bridge void *)cb, &md, NULL, NULL,
                                     0u, (__bridge void *)qi_b, off,
                                     (__bridge void *)h_qf, off,
                                     (__bridge void *)h_dr, off,
                                     (__bridge void *)h_ac, off,
                                     (__bridge void *)h_sm, off, &hp) == BM_OK,
          "encode hmc");
    // Directly chain HMC draws -> Diagnostics inside the SAME command buffer!
    CHECK(bm_gpu_mcmc_diagnostics_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)h_dr, off,
              (__bridge void *)d_rh, off, (__bridge void *)d_es, off,
              (__bridge void *)d_mn, off, (__bridge void *)d_vr, off,
              (__bridge void *)d_sm, off, &dgp) == BM_OK,
          "encode chained diag");
    CHECK(bm_gpu_mcmc_nuts_f32_encode(eng, (__bridge void *)cb, &md, NULL, NULL,
                                      0u, (__bridge void *)qi_b, off,
                                      (__bridge void *)n_qf, off, NULL, 0u,
                                      (__bridge void *)n_ac, off,
                                      (__bridge void *)n_dp, off,
                                      (__bridge void *)n_sm, off, &np) == BM_OK,
          "encode nuts");
    CHECK(bm_gpu_mcmc_svgd_f32_encode(eng, (__bridge void *)cb, &md, NULL,
                                      (__bridge void *)qi_b, off,
                                      (__bridge void *)s_xf, off,
                                      (__bridge void *)s_acc, off,
                                      (__bridge void *)s_sm, off, &sp) == BM_OK,
          "encode svgd");
    CHECK(bm_gpu_mcmc_pt_mala_f32_encode(
              eng, (__bridge void *)cb, &md, NULL, NULL, 0u, NULL, 0u,
              (__bridge void *)qi_b, off, (__bridge void *)p_qf, off,
              (__bridge void *)p_cd, off, (__bridge void *)p_ac, off,
              (__bridge void *)p_sw, off, (__bridge void *)p_sm, off,
              &pp) == BM_OK,
          "encode pt_mala");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB completed");

    check_canary_range(h_qf, off, (size_t)C * D * 4u, "hmc qf");
    check_canary_range(h_dr, off, (size_t)C * S * D * 4u, "hmc dr");
    check_canary_range(h_ac, off, (size_t)C * 4u, "hmc ac");
    check_canary_range(h_sm, off, BM_MCMC_HMC_SUMMARY_FLOATS * 4u, "hmc sm");
    check_canary_range(d_rh, off, (size_t)D * 4u, "diag rh");
    check_canary_range(d_es, off, (size_t)D * 4u, "diag es");
    check_canary_range(d_mn, off, (size_t)D * 4u, "diag mn");
    check_canary_range(d_vr, off, (size_t)D * 4u, "diag vr");
    check_canary_range(d_sm, off, BM_MCMC_DIAG_SUMMARY_U32 * 4u, "diag sm");
    check_canary_range(n_qf, off, (size_t)C * D * 4u, "nuts qf");
    check_canary_range(n_ac, off, (size_t)C * 4u, "nuts ac");
    check_canary_range(n_dp, off, (size_t)C * 4u, "nuts dp");
    check_canary_range(n_sm, off, BM_MCMC_NUTS_SUMMARY_FLOATS * 4u, "nuts sm");
    check_canary_range(s_xf, off, (size_t)M * D * 4u, "svgd xf");
    check_canary_range(s_acc, off, (size_t)M * D * 4u, "svgd acc");
    check_canary_range(s_sm, off, BM_MCMC_SVGD_SUMMARY_FLOATS * 4u, "svgd sm");
    check_canary_range(p_qf, off, (size_t)C * R * D * 4u, "pt qf");
    check_canary_range(p_cd, off, (size_t)C * 8u * D * 4u, "pt cd");
    check_canary_range(p_ac, off, (size_t)C * R * 4u, "pt ac");
    check_canary_range(p_sw, off, (size_t)(R - 1u) * 4u, "pt sw");
    check_canary_range(p_sm, off, BM_MCMC_PT_SUMMARY_FLOATS * 4u, "pt sm");

    const float *rh_p = (const float *)((const uint8_t *)d_rh.contents + off);
    CHECK(isfinite(rh_p[0]) && rh_p[0] > 0.5f, "chained diag rhat[0]=%.3f",
          rh_p[0]);

    bm_gpu_mcmc_free(eng);
}

typedef struct gpu_tsan_arg {
    bm_gpu_mcmc *eng_gpu;
    bm_gpu_mcmc *eng_het;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t tid;
    int failed;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *arg)
{
    @autoreleasepool {
        gpu_tsan_arg *a = (gpu_tsan_arg *)arg;
        const uint32_t C = 64u, D = 32u, S = 16u;
        id<MTLBuffer> qi = make_shared(a->dev, (size_t)C * D * 4u);
        id<MTLBuffer> qf = make_shared(a->dev, (size_t)C * D * 4u);
        id<MTLBuffer> dr = make_shared(a->dev, (size_t)C * S * D * 4u);
        id<MTLBuffer> rh = make_shared(a->dev, (size_t)D * 4u);
        id<MTLBuffer> es = make_shared(a->dev, (size_t)D * 4u);
        uint64_t seed = 55000ull + (uint64_t)a->tid * 97ull;
        for (uint32_t i = 0u; i < C * D; i++)
            ((float *)qi.contents)[i] = (float)(0.5 * rng_norm(&seed));

        bm_mcmc_model_desc md = {BM_MCMC_MODEL_MVN_DIAG, D, 0u, 0u, 0.0f, 0.0f, 0.0f, 0.0f};
        bm_mcmc_hmc_params hp = {C, S, 2u, 4u, 0.15f, 0.65f, 10ull + a->tid, 2u, 0u};
        bm_mcmc_nuts_params np = {C, 2u, 0u, 4u, 0.15f, 0.8f, 1000.0f, 20ull + a->tid, 2u, 0u};
        bm_mcmc_diag_params dgp = {C, S, D, 2u, 0u};

        // Test shared-handle GPU sync + HETERO sync + composable _encode pool concurrently!
        if (bm_gpu_mcmc_hmc_f32(a->eng_het, &md, NULL, NULL,
                                (__bridge void *)qi, (__bridge void *)qf,
                                (__bridge void *)dr, NULL, &hp, NULL) != BM_OK ||
            bm_gpu_mcmc_nuts_f32(a->eng_het, &md, NULL, NULL,
                                 (__bridge void *)qi, (__bridge void *)qf, NULL,
                                 NULL, NULL, &np, NULL) != BM_OK ||
            bm_gpu_mcmc_diagnostics_f32(a->eng_het, (__bridge void *)dr,
                                        (__bridge void *)rh,
                                        (__bridge void *)es, NULL, NULL, &dgp,
                                        NULL) != BM_OK) {
            a->failed = 1;
            return NULL;
        }
        id<MTLCommandBuffer> cb = [a->q commandBuffer];
        if (bm_gpu_mcmc_hmc_f32_encode(a->eng_gpu, (__bridge void *)cb, &md,
                                       NULL, NULL, 0u, (__bridge void *)qi, 0u,
                                       (__bridge void *)qf, 0u,
                                       (__bridge void *)dr, 0u, NULL, 0u, NULL,
                                       0u, &hp) != BM_OK) {
            a->failed = 1;
            return NULL;
        }
        [cb commit];
        [cb waitUntilCompleted];
        if (cb.status != MTLCommandBufferStatusCompleted) {
            a->failed = 1;
        }
    }
    return NULL;
}

static void test_gpu_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mcmc *eng_gpu = NULL, *eng_het = NULL;
    char msg[256] = {0};
    bm_gpu_mcmc_create((__bridge void *)dev, (__bridge void *)q, BM_MCMC_GPU,
                       &eng_gpu, msg, sizeof msg);
    bm_gpu_mcmc_create((__bridge void *)dev, (__bridge void *)q, BM_MCMC_HETERO,
                       &eng_het, msg, sizeof msg);
    if (!eng_gpu || !eng_het) return;

    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].eng_gpu = eng_gpu;
        args[i].eng_het = eng_het;
        args[i].dev = dev;
        args[i].q = q;
        args[i].tid = i;
        args[i].failed = 0;
        pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].failed == 0, "gpu tsan worker %u failed", i);
    }

    bm_gpu_mcmc_free(eng_gpu);
    bm_gpu_mcmc_free(eng_het);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            test_gpu_parity_all_tiers(dev, q);
            test_private_buffer_matrix(dev, q);
            test_hetero_extreme_splits(dev, q);
            test_encode_chaining_and_canaries(dev, q);
            test_gpu_tsan_stress(dev, q);
            printf("test_mcmc hw: %s (failures=%d)\n",
                   g_failures == 0 ? "PASS" : "FAIL", g_failures);
            return g_failures == 0 ? 0 : 1;
        }

        test_validation();
        test_symplectic_and_energy_scaling();
        test_cpu_parity_and_moments();
        test_cpu_tsan_stress();
        printf("test_mcmc cpu: %s (failures=%d)\n",
               g_failures == 0 ? "PASS" : "FAIL", g_failures);
        return g_failures == 0 ? 0 : 1;
    }
}
