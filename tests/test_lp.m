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

#include <baremetal/baremetal.h>

static int g_fails = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

#define CHECK_OK(st, msg) CHECK((st) == BM_OK, "%s: got status %d", (msg), (int)(st))

static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ull;
}

static float rng_u01(uint64_t *s)
{
    return (float)((rng_next(s) >> 40) & 0xFFFFFFu) / 16777216.0f;
}

static float rng_sym(uint64_t *s) { return rng_u01(s) * 2.0f - 1.0f; }

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num) / (sqrt(den) + 1e-12);
}

static double max_abs_diff_f32(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

// ---------------------------------------------------------------------------
// Independent pure-double reference implementations
// ---------------------------------------------------------------------------

static void ref_equilibrate_f64(uint32_t m, uint32_t n, uint32_t nnz,
                                const uint32_t *rp, const uint32_t *ci,
                                const float *val, uint32_t ruiz_iters,
                                uint32_t pock_chambolle, double min_norm,
                                double max_scale, float *dr_out, float *dc_out,
                                float *as_out)
{
    double *dr = (double *)malloc((size_t)m * sizeof(double));
    double *dc = (double *)malloc((size_t)n * sizeof(double));
    double *rn = (double *)malloc((size_t)m * sizeof(double));
    double *cn = (double *)malloc((size_t)n * sizeof(double));
    for (uint32_t i = 0u; i < m; i++) dr[i] = 1.0;
    for (uint32_t j = 0u; j < n; j++) dc[j] = 1.0;
    const double inv_max = 1.0 / max_scale;

    for (uint32_t k = 0u; k < ruiz_iters; k++) {
        memset(cn, 0, (size_t)n * sizeof(double));
        for (uint32_t i = 0u; i < m; i++) {
            double rm = 0.0;
            for (uint32_t p = rp[i]; p < rp[i + 1u]; p++) {
                double v = fabs(dr[i] * (double)val[p] * dc[ci[p]]);
                if (v > rm) rm = v;
                if (v > cn[ci[p]]) cn[ci[p]] = v;
            }
            rn[i] = rm;
        }
        for (uint32_t i = 0u; i < m; i++) {
            if (rn[i] > min_norm) {
                double v = dr[i] / sqrt(rn[i]);
                if (v < inv_max) v = inv_max;
                if (v > max_scale) v = max_scale;
                dr[i] = v;
            }
        }
        for (uint32_t j = 0u; j < n; j++) {
            if (cn[j] > min_norm) {
                double v = dc[j] / sqrt(cn[j]);
                if (v < inv_max) v = inv_max;
                if (v > max_scale) v = max_scale;
                dc[j] = v;
            }
        }
    }
    if (pock_chambolle) {
        memset(cn, 0, (size_t)n * sizeof(double));
        for (uint32_t i = 0u; i < m; i++) {
            double rs = 0.0;
            for (uint32_t p = rp[i]; p < rp[i + 1u]; p++) {
                double v = fabs(dr[i] * (double)val[p] * dc[ci[p]]);
                rs += v;
                cn[ci[p]] += v;
            }
            rn[i] = rs;
        }
        for (uint32_t i = 0u; i < m; i++) {
            if (rn[i] > min_norm) {
                double v = dr[i] / sqrt(rn[i]);
                if (v < inv_max) v = inv_max;
                if (v > max_scale) v = max_scale;
                dr[i] = v;
            }
        }
        for (uint32_t j = 0u; j < n; j++) {
            if (cn[j] > min_norm) {
                double v = dc[j] / sqrt(cn[j]);
                if (v < inv_max) v = inv_max;
                if (v > max_scale) v = max_scale;
                dc[j] = v;
            }
        }
    }
    for (uint32_t i = 0u; i < m; i++) dr_out[i] = (float)dr[i];
    for (uint32_t j = 0u; j < n; j++) dc_out[j] = (float)dc[j];
    if (as_out != NULL && nnz > 0u) {
        for (uint32_t i = 0u; i < m; i++) {
            for (uint32_t p = rp[i]; p < rp[i + 1u]; p++) {
                as_out[p] = (float)(dr[i] * (double)val[p] * dc[ci[p]]);
            }
        }
    }
    free(dr);
    free(dc);
    free(rn);
    free(cn);
}

static void ref_project_one_f64(bm_lp_cone_type ct, uint32_t d, const float *z,
                                const float *bl, const float *bu, float *x)
{
    if (ct == BM_LP_CONE_ZERO) {
        for (uint32_t k = 0u; k < d; k++) x[k] = 0.0f;
    } else if (ct == BM_LP_CONE_FREE) {
        for (uint32_t k = 0u; k < d; k++) x[k] = z[k];
    } else if (ct == BM_LP_CONE_NONNEG) {
        for (uint32_t k = 0u; k < d; k++) x[k] = z[k] > 0.0f ? z[k] : 0.0f;
    } else if (ct == BM_LP_CONE_BOX) {
        for (uint32_t k = 0u; k < d; k++) {
            double v = (double)z[k];
            if (bl && v < (double)bl[k]) v = (double)bl[k];
            if (bu && v > (double)bu[k]) v = (double)bu[k];
            x[k] = (float)v;
        }
    } else if (ct == BM_LP_CONE_SOC) {
        double t = (double)z[0];
        if (d == 1u) {
            x[0] = t > 0.0 ? (float)t : 0.0f;
            return;
        }
        double mx = 0.0;
        for (uint32_t k = 1u; k < d; k++) {
            double a = fabs((double)z[k]);
            if (a > mx) mx = a;
        }
        double s = 0.0;
        if (mx > 0.0) {
            double sq = 0.0;
            for (uint32_t k = 1u; k < d; k++) {
                double r = (double)z[k] / mx;
                sq += r * r;
            }
            s = mx * sqrt(sq);
        }
        if (s <= t) {
            for (uint32_t k = 0u; k < d; k++) x[k] = z[k];
        } else if (s <= -t) {
            for (uint32_t k = 0u; k < d; k++) x[k] = 0.0f;
        } else {
            double al = 0.5 * (1.0 + t / s);
            double t0 = 0.5 * (t + s);
            x[0] = (float)(t0 > 0.0 ? t0 : 0.0);
            for (uint32_t k = 1u; k < d; k++) x[k] = (float)((double)z[k] * al);
        }
    } else if (ct == BM_LP_CONE_RSOC) {
        double u = (double)z[0], v = (double)z[1];
        double mx = 0.0;
        for (uint32_t k = 2u; k < d; k++) {
            double a = fabs((double)z[k]);
            if (a > mx) mx = a;
        }
        double wn = 0.0;
        if (mx > 0.0) {
            double sq = 0.0;
            for (uint32_t k = 2u; k < d; k++) {
                double r = (double)z[k] / mx;
                sq += r * r;
            }
            wn = mx * sqrt(sq);
        }
        const double inv_s2 = 0.70710678118654752440;
        double td = (u + v) * inv_s2;
        double v0 = (u - v) * inv_s2;
        double s = hypot(v0, wn);
        if (s <= td) {
            for (uint32_t k = 0u; k < d; k++) x[k] = z[k];
        } else if (s <= -td) {
            for (uint32_t k = 0u; k < d; k++) x[k] = 0.0f;
        } else {
            double al = 0.5 * (1.0 + td / s);
            double tp = 0.5 * (td + s);
            double v0p = al * v0;
            double uo = (tp + v0p) * inv_s2;
            double vo = (tp - v0p) * inv_s2;
            x[0] = (float)(uo > 0.0 ? uo : 0.0);
            x[1] = (float)(vo > 0.0 ? vo : 0.0);
            for (uint32_t k = 2u; k < d; k++) x[k] = (float)((double)z[k] * al);
        }
    }
}

static void ref_cone_project_f64(const bm_lp_cone_desc *desc,
                                 const uint32_t *types, const uint32_t *offs,
                                 const float *z, const float *bl,
                                 const float *bu, float *x)
{
    for (uint32_t c = 0u; c < desc->n_cones; c++) {
        uint32_t a = desc->uniform_dim > 0u ? c * desc->uniform_dim : offs[c];
        uint32_t d = desc->uniform_dim > 0u ? desc->uniform_dim
                                            : (offs[c + 1u] - a);
        bm_lp_cone_type ct = desc->uniform_dim > 0u
                                 ? desc->uniform_type
                                 : (bm_lp_cone_type)types[c];
        ref_project_one_f64(ct, d, z + a, bl ? bl + a : NULL,
                            bu ? bu + a : NULL, x + a);
    }
}

// Sparse matrix builders (deterministic planted problems).
typedef struct csr_mat {
    uint32_t m, n, nnz;
    uint32_t *rp;
    uint32_t *ci;
    float *val;
    uint32_t *at_rp;
    uint32_t *at_ci;
    float *at_val;
} csr_mat;

static void csr_free(csr_mat *M)
{
    free(M->rp);
    free(M->ci);
    free(M->val);
    free(M->at_rp);
    free(M->at_ci);
    free(M->at_val);
    memset(M, 0, sizeof *M);
}

static void csr_make_banded(csr_mat *M, uint32_t m, uint32_t n, uint32_t deg,
                            uint64_t *rng, int ill_cond)
{
    memset(M, 0, sizeof *M);
    M->m = m;
    M->n = n;
    M->nnz = m * deg;
    M->rp = (uint32_t *)malloc((size_t)(m + 1u) * sizeof(uint32_t));
    M->ci = (uint32_t *)malloc((size_t)M->nnz * sizeof(uint32_t));
    M->val = (float *)malloc((size_t)M->nnz * sizeof(float));
    M->at_rp = (uint32_t *)malloc((size_t)(n + 1u) * sizeof(uint32_t));
    M->at_ci = (uint32_t *)malloc((size_t)M->nnz * sizeof(uint32_t));
    M->at_val = (float *)malloc((size_t)M->nnz * sizeof(float));

    double *rscale = (double *)malloc((size_t)m * sizeof(double));
    double *cscale = (double *)malloc((size_t)n * sizeof(double));
    for (uint32_t i = 0u; i < m; i++) {
        rscale[i] = ill_cond ? pow(10.0, -3.5 + 7.0 * (double)i / (double)m) : 1.0;
    }
    for (uint32_t j = 0u; j < n; j++) {
        cscale[j] = ill_cond ? pow(10.0, -2.5 + 5.0 * (double)j / (double)n) : 1.0;
    }

    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < m; i++) {
        M->rp[i] = pos;
        for (uint32_t k = 0u; k < deg; k++) {
            uint32_t col;
            if (ill_cond && k == 0u && (i % 16u) == 0u) {
                col = i % 3u; // hub columns!
            } else {
                col = (uint32_t)(((uint64_t)i * 7ull + (uint64_t)k * 13ull +
                                  (rng_next(rng) % (n > 8u ? 8u : n))) %
                                 n);
            }
            float v = (0.3f + 0.7f * rng_u01(rng)) * ((k & 1u) ? -1.0f : 1.0f);
            M->ci[pos] = col;
            M->val[pos] = (float)((double)v * rscale[i] * cscale[col]);
            pos++;
        }
    }
    M->rp[m] = pos;
    bm_status tst = bm_lp_csr_transpose_f32(m, n, M->nnz, M->rp, M->ci, M->val,
                                            M->at_rp, M->at_ci, M->at_val);
    CHECK_OK(tst, "csr_make_banded transpose");
    free(rscale);
    free(cscale);
}

// Build SPD symmetric CSR matrix P = D + sum alpha * (e_i - e_j)(e_i - e_j)^T.
static void csr_make_spd(csr_mat *P, uint32_t n, uint64_t *rng)
{
    memset(P, 0, sizeof *P);
    P->m = n;
    P->n = n;
    // Tridiagonal + diagonal dominance: 3 nnz per interior row, 2 at ends.
    uint32_t nnz = (n == 1u) ? 1u : (3u * n - 2u);
    P->nnz = nnz;
    P->rp = (uint32_t *)malloc((size_t)(n + 1u) * sizeof(uint32_t));
    P->ci = (uint32_t *)malloc((size_t)nnz * sizeof(uint32_t));
    P->val = (float *)malloc((size_t)nnz * sizeof(float));
    float *off = (float *)malloc((size_t)n * sizeof(float));
    for (uint32_t i = 0u; i + 1u < n; i++) {
        off[i] = -0.25f * (0.2f + 0.8f * rng_u01(rng));
    }
    uint32_t pos = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        P->rp[i] = pos;
        float diag = 2.0f + 1.5f * rng_u01(rng);
        if (i > 0u) {
            P->ci[pos] = i - 1u;
            P->val[pos] = off[i - 1u];
            diag += fabsf(off[i - 1u]);
            pos++;
        }
        uint32_t dpos = pos++;
        if (i + 1u < n) {
            P->ci[pos] = i + 1u;
            P->val[pos] = off[i];
            diag += fabsf(off[i]);
            pos++;
        }
        P->ci[dpos] = i;
        P->val[dpos] = diag;
    }
    P->rp[n] = pos;
    free(off);
}

// Compute exact LP KKT residuals in pure double.
static void verify_lp_kkt_f64(uint32_t m, uint32_t n, const uint32_t *rp,
                              const uint32_t *ci, const float *val,
                              const float *c, const float *lc, const float *uc,
                              const float *lx, const float *ux, const float *x,
                              const float *y, double *rp_out, double *rd_out,
                              double *rg_out)
{
    double *aty = (double *)calloc(n, sizeof(double));
    double b_inf = 0.0, c_inf = 0.0, rp_max = 0.0, hc = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        double ax = 0.0;
        for (uint32_t p = rp[i]; p < rp[i + 1u]; p++) {
            ax += (double)val[p] * (double)x[ci[p]];
            aty[ci[p]] += (double)val[p] * (double)y[i];
        }
        double li = lc ? (double)lc[i] : -INFINITY;
        double ui = uc ? (double)uc[i] : INFINITY;
        double bref = 0.0;
        if (isfinite(li) && isfinite(ui)) {
            bref = fabs(li) > fabs(ui) ? li : ui;
        } else if (isfinite(li)) {
            bref = li;
        } else if (isfinite(ui)) {
            bref = ui;
        }
        if (fabs(bref) > b_inf) b_inf = fabs(bref);
        if (isfinite(li) && ax < li && (li - ax) > rp_max) rp_max = li - ax;
        if (isfinite(ui) && ax > ui && (ax - ui) > rp_max) rp_max = ax - ui;
        if ((double)y[i] > 0.0 && isfinite(li)) hc += li * (double)y[i];
        if ((double)y[i] < 0.0 && isfinite(ui)) hc += ui * (double)y[i];
    }
    double po = 0.0, hx = 0.0, rd_max = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        double cj = (double)c[j];
        if (fabs(cj) > c_inf) c_inf = fabs(cj);
        po += cj * (double)x[j];
        double r = cj - aty[j];
        double lxj = lx ? (double)lx[j] : -INFINITY;
        double uxj = ux ? (double)ux[j] : INFINITY;
        double lam = (isfinite(lxj) && isfinite(uxj))
                         ? r
                         : (isfinite(lxj) ? (r > 0.0 ? r : 0.0)
                                          : (isfinite(uxj) ? (r < 0.0 ? r : 0.0)
                                                           : 0.0));
        if (fabs(r - lam) > rd_max) rd_max = fabs(r - lam);
        if (lam > 0.0 && isfinite(lxj)) hx += lxj * lam;
        if (lam < 0.0 && isfinite(uxj)) hx += uxj * lam;
    }
    double dobj = hc + hx;
    *rp_out = rp_max / (1.0 + b_inf);
    *rd_out = rd_max / (1.0 + c_inf);
    *rg_out = fabs(po - dobj) / (1.0 + fabs(po) + fabs(dobj));
    free(aty);
}

// Compute exact QP KKT residuals in pure double.
static void verify_qp_kkt_f64(uint32_t m, uint32_t n, const uint32_t *prp,
                              const uint32_t *pci, const float *pv,
                              const uint32_t *arp, const uint32_t *aci,
                              const float *av, const float *q, const float *x,
                              const float *z, const float *y, double *rp_out,
                              double *rd_out, double *cs_out)
{
    double *aty = (double *)calloc(n, sizeof(double));
    double rp = 0.0, yax = 0.0, yz = 0.0;
    for (uint32_t i = 0u; i < m; i++) {
        double ax = 0.0;
        for (uint32_t p = arp[i]; p < arp[i + 1u]; p++) {
            ax += (double)av[p] * (double)x[aci[p]];
            aty[aci[p]] += (double)av[p] * (double)y[i];
        }
        double d = fabs(ax - (double)z[i]);
        if (d > rp) rp = d;
        yax += (double)y[i] * ax;
        yz += (double)y[i] * (double)z[i];
    }
    double rd = 0.0;
    for (uint32_t j = 0u; j < n; j++) {
        double px = 0.0;
        for (uint32_t p = prp[j]; p < prp[j + 1u]; p++) {
            px += (double)pv[p] * (double)x[pci[p]];
        }
        double g = fabs(px + (double)q[j] + aty[j]);
        if (g > rd) rd = g;
    }
    *rp_out = rp;
    *rd_out = rd;
    *cs_out = fabs(yax - yz) / (1.0 + fabs(yax) + fabs(yz));
    free(aty);
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static void test_descriptors_and_errors(void)
{
    // Params validation.
    CHECK(bm_lp_params_check(NULL) == BM_OK, "NULL params allowed");
    bm_lp_params p = {0};
    CHECK(bm_lp_params_check(&p) == BM_OK, "zero params allowed");
    p.threads = BM_LP_MAX_THREADS + 1u;
    CHECK(bm_lp_params_check(&p) == BM_ERR_RANGE, "threads > max rejected");
    p.threads = 0u;
    p.flags = 1u;
    CHECK(bm_lp_params_check(&p) == BM_ERR_ARG, "nonzero flags rejected");

    // Descriptor checks + NONFINITE > RANGE priority.
    CHECK(bm_lp_equilibrate_desc_check(NULL) == BM_ERR_ARG, "NULL equil desc");
    bm_lp_equilibrate_desc ed = {0u, 0u, 0u, 10u, 0u, 0u, NAN, 1e8f};
    CHECK(bm_lp_equilibrate_desc_check(&ed) == BM_ERR_NONFINITE,
          "equil NaN outranks dim==0 RANGE");
    ed.min_norm = 1e-6f;
    CHECK(bm_lp_equilibrate_desc_check(&ed) == BM_ERR_RANGE, "equil dim==0 RANGE");
    ed.m = 4u;
    ed.n = 4u;
    ed.flags = 0x80u;
    CHECK(bm_lp_equilibrate_desc_check(&ed) == BM_ERR_ARG, "equil bad flags");

    bm_lp_pdlp_desc pd = {0};
    pd.tol_primal = INFINITY;
    CHECK(bm_lp_pdlp_desc_check(&pd) == BM_ERR_NONFINITE,
          "pdlp Inf outranks dim==0 RANGE");
    pd.tol_primal = 1e-4f;
    CHECK(bm_lp_pdlp_desc_check(&pd) == BM_ERR_RANGE, "pdlp dim==0 RANGE");

    bm_lp_qp_desc qd = {0};
    qd.rho = NAN;
    CHECK(bm_lp_qp_desc_check(&qd) == BM_ERR_NONFINITE,
          "qp NaN outranks dim==0 RANGE");
    qd.rho = 0.1f;
    qd.n = 4u;
    qd.m = 0u;
    qd.a_nnz = 1u;
    qd.n_batch = 1u;
    CHECK(bm_lp_qp_desc_check(&qd) == BM_ERR_RANGE, "qp m==0 a_nnz!=0 RANGE");

    bm_lp_cone_desc cd = {6u, 3u, 2u, BM_LP_CONE_RSOC, 0u};
    CHECK(bm_lp_cone_desc_check(&cd) == BM_ERR_RANGE, "RSOC dim < 3 RANGE");
    cd.uniform_type = BM_LP_CONE_SOC;
    CHECK(bm_lp_cone_desc_check(&cd) == BM_OK, "SOC dim == 2 OK");

    bm_lp_socp_desc sd = {0};
    sd.init_step = NAN;
    CHECK(bm_lp_socp_desc_check(&sd) == BM_ERR_NONFINITE,
          "socp NaN outranks dim==0 RANGE");

    // CSR transpose: exactness, empty, overlap, NONFINITE > RANGE.
    {
        uint32_t rp[3] = {0u, 2u, 3u}, ci[3] = {1u, 2u, 0u};
        float v[3] = {2.0f, -3.0f, 5.0f};
        uint32_t trp[4], tci[3];
        float tv[3];
        CHECK_OK(bm_lp_csr_transpose_f32(2u, 3u, 3u, rp, ci, v, trp, tci, tv),
                 "transpose ok");
        CHECK(trp[0] == 0u && trp[1] == 1u && trp[2] == 2u && trp[3] == 3u,
              "transpose row_ptr");
        CHECK(tci[0] == 1u && tv[0] == 5.0f && tci[1] == 0u && tv[1] == 2.0f &&
                  tci[2] == 0u && tv[2] == -3.0f,
              "transpose entries");
        // Overlap rejected.
        CHECK(bm_lp_csr_transpose_f32(2u, 3u, 3u, rp, ci, v, trp, tci, v) ==
                  BM_ERR_ARG,
              "transpose overlap rejected");
        // NONFINITE > RANGE (bad rp[0] + NaN val).
        uint32_t bad_rp[3] = {1u, 2u, 3u};
        float bad_v[3] = {1.0f, 2.0f, NAN};
        CHECK(bm_lp_csr_transpose_f32(2u, 3u, 3u, bad_rp, ci, bad_v, trp, tci,
                                      tv) == BM_ERR_NONFINITE,
              "transpose NONFINITE > RANGE");
        bad_v[2] = 3.0f;
        CHECK(bm_lp_csr_transpose_f32(2u, 3u, 3u, bad_rp, ci, bad_v, trp, tci,
                                      tv) == BM_ERR_RANGE,
              "transpose bad rp RANGE");
    }

    // CPU runtime NONFINITE > RANGE + aliasing across all 5 ops.
    {
        uint32_t rp[3] = {1u, 2u, 3u}, ci[3] = {9u, 0u, 1u};
        float av[3] = {1.0f, 2.0f, NAN}, dr[2], dc[2], as[3];
        bm_lp_equilibrate_desc d = {2u, 2u, 3u, 4u, 0u, 0u, 1e-6f, 1e8f};
        CHECK(bm_cpu_lp_equilibrate_f32(&d, rp, ci, av, dr, dc, as, NULL,
                                        NULL) == BM_ERR_NONFINITE,
              "cpu equil NONFINITE > RANGE");
        av[2] = 3.0f;
        CHECK(bm_cpu_lp_equilibrate_f32(&d, rp, ci, av, dr, dc, as, NULL,
                                        NULL) == BM_ERR_RANGE,
              "cpu equil bad CSR RANGE");
        CHECK(bm_cpu_lp_equilibrate_f32(&d, rp, ci, av, dr, dr, as, NULL,
                                        NULL) == BM_ERR_ARG,
              "cpu equil dr==dc alias rejected");
    }
    {
        uint32_t rp[3] = {0u, 1u, 2u}, ci[2] = {0u, 1u};
        float av[2] = {1.0f, 1.0f}, c[2] = {1.0f, NAN};
        float lc[2] = {5.0f, 0.0f}, uc[2] = {1.0f, 2.0f}; // l > u RANGE
        float x[2] = {0.0f, 0.0f}, y[2] = {0.0f, 0.0f};
        bm_lp_pdlp_desc d = {2u, 2u, 2u, 1u, 10u, 5u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        CHECK(bm_cpu_lp_pdlp_f32(&d, rp, ci, av, NULL, NULL, NULL, c, lc, uc,
                                 NULL, NULL, x, y, NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "cpu pdlp NONFINITE > RANGE");
        c[1] = 1.0f;
        CHECK(bm_cpu_lp_pdlp_f32(&d, rp, ci, av, NULL, NULL, NULL, c, lc, uc,
                                 NULL, NULL, x, y, NULL, NULL) == BM_ERR_RANGE,
              "cpu pdlp l > u RANGE");
        lc[0] = INFINITY;
        CHECK(bm_cpu_lp_pdlp_f32(&d, rp, ci, av, NULL, NULL, NULL, c, lc, uc,
                                 NULL, NULL, x, y, NULL, NULL) == BM_ERR_RANGE,
              "cpu pdlp +inf lower RANGE");
        lc[0] = -INFINITY;
        uc[0] = INFINITY;
        CHECK(bm_cpu_lp_pdlp_f32(&d, rp, ci, av, NULL, NULL, NULL, c, lc, uc,
                                 NULL, NULL, x, y, NULL, NULL) == BM_OK,
              "cpu pdlp -inf/+inf unbounded OK");
        CHECK(bm_cpu_lp_pdlp_f32(&d, rp, ci, av, NULL, NULL, NULL, c, lc, uc,
                                 NULL, NULL, c, y, NULL, NULL) == BM_ERR_ARG,
              "cpu pdlp x==c alias rejected");
    }
    {
        uint32_t prp[3] = {0u, 1u, 2u}, pci[2] = {0u, 1u};
        float pv[2] = {-2.0f, 1.0f}; // negative diag -> RANGE
        float q[2] = {1.0f, NAN}, x[2] = {0.0f, 0.0f};
        bm_lp_qp_desc d = {0u, 2u, 2u, 0u, 1u, 10u, 5u, 5u, 0u, 0.1f, 1e-6f, 1.6f, 1e-4f, 1e-4f, 0.0f};
        CHECK(bm_cpu_lp_qp_admm_f32(&d, prp, pci, pv, NULL, NULL, NULL, NULL,
                                    NULL, NULL, q, NULL, NULL, x, NULL, NULL,
                                    NULL, NULL) == BM_ERR_NONFINITE,
              "cpu qp NONFINITE > RANGE");
        q[1] = 1.0f;
        CHECK(bm_cpu_lp_qp_admm_f32(&d, prp, pci, pv, NULL, NULL, NULL, NULL,
                                    NULL, NULL, q, NULL, NULL, x, NULL, NULL,
                                    NULL, NULL) == BM_ERR_RANGE,
              "cpu qp negative P diag RANGE");
    }
    {
        uint32_t ct[2] = {BM_LP_CONE_RSOC, BM_LP_CONE_BOX};
        uint32_t co[3] = {0u, 2u, 4u}; // RSOC dim 2 -> RANGE
        float z[4] = {1.0f, 2.0f, 3.0f, NAN}, bl[4] = {0}, bu[4] = {1, 1, 1, 1},
              x[4];
        bm_lp_cone_desc d = {4u, 2u, 0u, BM_LP_CONE_ZERO, 0u};
        CHECK(bm_cpu_lp_cone_project_f32(&d, ct, co, z, bl, bu, x, NULL,
                                         NULL) == BM_ERR_NONFINITE,
              "cpu cone NONFINITE > RANGE");
        z[3] = 4.0f;
        CHECK(bm_cpu_lp_cone_project_f32(&d, ct, co, z, bl, bu, x, NULL,
                                         NULL) == BM_ERR_RANGE,
              "cpu cone RSOC dim 2 RANGE");
        CHECK(bm_cpu_lp_cone_project_f32(&d, ct, co, z, bl, bu, z, NULL,
                                         NULL) == BM_ERR_ARG,
              "cpu cone x==z alias rejected");
    }
    {
        uint32_t rp[3] = {0u, 1u, 2u}, ci[2] = {0u, 1u};
        float av[2] = {1.0f, 1.0f}, c[2] = {1.0f, 1.0f}, b[2] = {1.0f, NAN};
        uint32_t ct[1] = {BM_LP_CONE_BOX}, co[2] = {0u, 2u};
        float x[2] = {0.0f, 0.0f};
        bm_lp_socp_desc d = {2u, 2u, 2u, 1u, 10u, 5u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        CHECK(bm_cpu_lp_socp_f32(&d, rp, ci, av, NULL, NULL, NULL, c, b, ct, co,
                                 x, NULL, NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "cpu socp NONFINITE > RANGE");
        b[1] = 1.0f;
        CHECK(bm_cpu_lp_socp_f32(&d, rp, ci, av, NULL, NULL, NULL, c, b, ct, co,
                                 x, NULL, NULL, NULL, NULL) == BM_ERR_RANGE,
              "cpu socp BOX cone rejected with RANGE");
    }
}

static void test_cpu_equilibrate(void)
{
    uint64_t rng = 0x123456789abcdef0ull;
    csr_mat A;
    csr_make_banded(&A, 512u, 384u, 8u, &rng, 1);

    float *dr = (float *)malloc(A.m * sizeof(float));
    float *dc = (float *)malloc(A.n * sizeof(float));
    float *as = (float *)malloc(A.nnz * sizeof(float));
    float *dr_r = (float *)malloc(A.m * sizeof(float));
    float *dc_r = (float *)malloc(A.n * sizeof(float));
    float *as_r = (float *)malloc(A.nnz * sizeof(float));

    bm_lp_equilibrate_desc d = {A.m, A.n, A.nnz, 12u, 1u, 0u, 1e-6f, 1e8f};
    bm_lp_equilibrate_info info = {0};
    CHECK_OK(bm_cpu_lp_equilibrate_f32(&d, A.rp, A.ci, A.val, dr, dc, as, NULL,
                                       &info),
             "cpu equilibrate");
    ref_equilibrate_f64(A.m, A.n, A.nnz, A.rp, A.ci, A.val, 12u, 1u, 1e-6, 1e8,
                        dr_r, dc_r, as_r);

    CHECK(rel_l2_f32(dr, dr_r, A.m) < 1e-5, "equil dr rel_l2=%.3e",
          rel_l2_f32(dr, dr_r, A.m));
    CHECK(rel_l2_f32(dc, dc_r, A.n) < 1e-5, "equil dc rel_l2=%.3e",
          rel_l2_f32(dc, dc_r, A.n));
    CHECK(rel_l2_f32(as, as_r, A.nnz) < 1e-5, "equil a_scaled rel_l2=%.3e",
          rel_l2_f32(as, as_r, A.nnz));
    CHECK(info.min_dr > 0.0 && info.min_dc > 0.0, "equil positive diags");
    CHECK(info.final_row_ratio < info.init_row_ratio * 1e-3,
          "equil ratio drop: init=%.2e final=%.2e", info.init_row_ratio,
          info.final_row_ratio);

    // Exact algebraic identity: as[p] == dr[i] * val[p] * dc[col[p]].
    double max_id = 0.0;
    for (uint32_t i = 0u; i < A.m; i++) {
        for (uint32_t p = A.rp[i]; p < A.rp[i + 1u]; p++) {
            double e =
                fabs((double)as[p] - (double)dr[i] * (double)A.val[p] *
                                         (double)dc[A.ci[p]]);
            if (e > max_id) max_id = e;
        }
    }
    CHECK(max_id < 1e-5, "equil algebraic identity max_err=%.3e", max_id);

    // Pure Ruiz (pock_chambolle == 0) shrinks both row and col L_inf ratios -> ~1.
    d.pock_chambolle = 0u;
    CHECK_OK(bm_cpu_lp_equilibrate_f32(&d, A.rp, A.ci, A.val, dr, dc, NULL,
                                       NULL, &info),
             "cpu equilibrate pure Ruiz NULL a_scaled");
    CHECK(info.final_row_ratio < 1.25 && info.final_col_ratio < 1.25,
          "pure Ruiz ratios close to 1: row=%.3f col=%.3f",
          info.final_row_ratio, info.final_col_ratio);

    // ZERO_RUIZ + nnz == 0 edge cases.
    d.ruiz_iters = 0u;
    d.flags = BM_LP_EQUIL_ZERO_RUIZ;
    CHECK_OK(bm_cpu_lp_equilibrate_f32(&d, A.rp, A.ci, A.val, dr, dc, as, NULL,
                                       &info),
             "cpu equil ZERO_RUIZ");
    CHECK(fabsf(dr[0] - 1.0f) < 1e-6f && fabsf(dc[0] - 1.0f) < 1e-6f,
          "ZERO_RUIZ leaves dr=dc=1");

    uint32_t zrp[5] = {0u, 0u, 0u, 0u, 0u};
    float zdr[4], zdc[3];
    bm_lp_equilibrate_desc zd = {4u, 3u, 0u, 5u, 1u, 0u, 1e-6f, 1e8f};
    CHECK_OK(bm_cpu_lp_equilibrate_f32(&zd, zrp, NULL, NULL, zdr, zdc, NULL,
                                       NULL, &info),
             "cpu equil nnz==0");
    CHECK(fabsf(zdr[0] - 1.0f) < 1e-6f && fabsf(zdc[0] - 1.0f) < 1e-6f,
          "nnz==0 leaves dr=dc=1");

    free(dr);
    free(dc);
    free(as);
    free(dr_r);
    free(dc_r);
    free(as_r);
    csr_free(&A);
}

static void test_cpu_pdlp(void)
{
    // 1) Analytical 2-variable LP:
    // min -3 x0 - 2 x1 s.t. x0 + x1 <= 4, 2 x0 + x1 <= 6, x >= 0.
    // Exact optimum: x* = (2, 2), obj* = -10, y* = (-1, -1).
    {
        uint32_t rp[3] = {0u, 2u, 4u}, ci[4] = {0u, 1u, 0u, 1u};
        float av[4] = {1.0f, 1.0f, 2.0f, 1.0f};
        uint32_t atrp[3], atci[4];
        float atv[4];
        CHECK_OK(bm_lp_csr_transpose_f32(2u, 2u, 4u, rp, ci, av, atrp, atci,
                                         atv),
                 "pdlp 2x2 transpose");
        float c[2] = {-3.0f, -2.0f};
        float uc[2] = {4.0f, 6.0f};
        float lx[2] = {0.0f, 0.0f};
        float x[2] = {0.0f, 0.0f}, y[2] = {0.0f, 0.0f};
        bm_lp_pdlp_desc d = {2u, 2u, 4u, 1u, 3000u, 32u, 0u, 1e-5f, 1e-5f, 1e-5f, 0.0f, 0.0f};
        bm_lp_pdlp_info info = {0};
        CHECK_OK(bm_cpu_lp_pdlp_f32(&d, rp, ci, av, atrp, atci, atv, c, NULL,
                                    uc, lx, NULL, x, y, NULL, &info),
                 "cpu pdlp analytical");
        CHECK(info.status == BM_LP_STATUS_OPTIMAL && info.converged_count == 1u,
              "analytical LP optimal (status=%d it=%u)", (int)info.status,
              info.iterations);
        CHECK(fabsf(x[0] - 2.0f) < 1e-3f && fabsf(x[1] - 2.0f) < 1e-3f,
              "analytical LP x=(%.4f,%.4f)", x[0], x[1]);
        CHECK(fabs(info.primal_obj - (-10.0)) < 1e-3 &&
                  fabs(info.dual_obj - (-10.0)) < 1e-3,
              "analytical LP strong duality p=%.4f d=%.4f", info.primal_obj,
              info.dual_obj);
        double rp64, rd64, rg64;
        verify_lp_kkt_f64(2u, 2u, rp, ci, av, c, NULL, uc, lx, NULL, x, y,
                          &rp64, &rd64, &rg64);
        CHECK(rp64 < 1e-4 && rd64 < 1e-4 && rg64 < 1e-4,
              "analytical LP KKT64 rp=%.2e rd=%.2e rg=%.2e", rp64, rd64, rg64);
    }

    // 2) Planted KKT sparse batched LP (n_batch = 8, m = 48, n = 64).
    {
        uint64_t rng = 0xfeedface01234567ull;
        const uint32_t m = 48u, n = 64u, nb = 8u;
        csr_mat A;
        csr_make_banded(&A, m, n, 4u, &rng, 0);
        // Scale A so ||A||_2 is ~O(1).
        for (uint32_t p = 0u; p < A.nnz; p++) A.val[p] *= 0.3f;
        for (uint32_t p = 0u; p < A.nnz; p++) A.at_val[p] *= 0.3f;

        float *c = (float *)malloc((size_t)nb * n * sizeof(float));
        float *lc = (float *)malloc((size_t)nb * m * sizeof(float));
        float *uc = (float *)malloc((size_t)nb * m * sizeof(float));
        float *lx = (float *)malloc((size_t)nb * n * sizeof(float));
        float *ux = (float *)malloc((size_t)nb * n * sizeof(float));
        float *x = (float *)calloc((size_t)nb * n, sizeof(float));
        float *y = (float *)calloc((size_t)nb * m, sizeof(float));
        float *x_noat = (float *)calloc((size_t)nb * n, sizeof(float));
        float *y_noat = (float *)calloc((size_t)nb * m, sizeof(float));
        float *xs = (float *)malloc(n * sizeof(float));
        float *ys = (float *)malloc(m * sizeof(float));

        for (uint32_t b = 0u; b < nb; b++) {
            for (uint32_t j = 0u; j < n; j++) {
                xs[j] = 0.5f + rng_u01(&rng);
                lx[b * n + j] = 0.0f;
                ux[b * n + j] = 3.0f;
            }
            for (uint32_t i = 0u; i < m; i++) {
                float ax = 0.0f;
                for (uint32_t p = A.rp[i]; p < A.rp[i + 1u]; p++) {
                    ax += A.val[p] * xs[A.ci[p]];
                }
                if ((i % 3u) == 0u) {
                    // Equality constraint.
                    lc[b * m + i] = ax;
                    uc[b * m + i] = ax;
                    ys[i] = rng_sym(&rng);
                } else if ((i % 3u) == 1u) {
                    // Active upper bound (y <= 0).
                    lc[b * m + i] = ax - 2.0f;
                    uc[b * m + i] = ax;
                    ys[i] = -rng_u01(&rng);
                } else {
                    // Active lower bound (y >= 0).
                    lc[b * m + i] = ax;
                    uc[b * m + i] = ax + 2.0f;
                    ys[i] = rng_u01(&rng);
                }
            }
            // Choose c = A^T y* (so x* strictly interior in [0,3] is exact KKT!).
            for (uint32_t j = 0u; j < n; j++) {
                float aty = 0.0f;
                for (uint32_t p = A.at_rp[j]; p < A.at_rp[j + 1u]; p++) {
                    aty += A.at_val[p] * ys[A.at_ci[p]];
                }
                c[b * n + j] = aty;
            }
        }

        bm_lp_pdlp_desc d = {m, n, A.nnz, nb, 4000u, 32u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        bm_lp_pdlp_info info = {0}, info_na = {0};
        CHECK_OK(bm_cpu_lp_pdlp_f32(&d, A.rp, A.ci, A.val, A.at_rp, A.at_ci,
                                    A.at_val, c, lc, uc, lx, ux, x, y, NULL,
                                    &info),
                 "cpu batched pdlp");
        CHECK(info.status == BM_LP_STATUS_OPTIMAL &&
                  info.converged_count == nb,
              "batched pdlp all converged (conv=%u/%u status=%d rp=%.2e rd=%.2e rg=%.2e)",
              info.converged_count, nb, (int)info.status, info.primal_res,
              info.dual_res, info.rel_gap);
        for (uint32_t b = 0u; b < nb; b++) {
            double rp64, rd64, rg64;
            verify_lp_kkt_f64(m, n, A.rp, A.ci, A.val, c + b * n, lc + b * m,
                              uc + b * m, lx + b * n, ux + b * n, x + b * n,
                              y + b * m, &rp64, &rd64, &rg64);
            CHECK(rp64 < 2e-4 && rd64 < 2e-4 && rg64 < 2e-4,
                  "batch %u KKT64 rp=%.2e rd=%.2e rg=%.2e", b, rp64, rd64,
                  rg64);
        }

        // Verify at == NULL path also converges and matches objective.
        CHECK_OK(bm_cpu_lp_pdlp_f32(&d, A.rp, A.ci, A.val, NULL, NULL, NULL, c,
                                    lc, uc, lx, ux, x_noat, y_noat, NULL,
                                    &info_na),
                 "cpu batched pdlp at==NULL");
        CHECK(info_na.status == BM_LP_STATUS_OPTIMAL &&
                  info_na.converged_count == nb,
              "batched pdlp at==NULL all converged");
        CHECK(fabs(info.primal_obj - info_na.primal_obj) < 1e-2,
              "at vs no-at objective parity");

        free(c);
        free(lc);
        free(uc);
        free(lx);
        free(ux);
        free(x);
        free(y);
        free(x_noat);
        free(y_noat);
        free(xs);
        free(ys);
        csr_free(&A);
    }

    // 3) Primal infeasible LP (Farkas certificate): x0+x1 >= 5 and x0+x1 <= 2.
    {
        uint32_t rp[3] = {0u, 2u, 4u}, ci[4] = {0u, 1u, 0u, 1u};
        float av[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        uint32_t atrp[3], atci[4];
        float atv[4];
        CHECK_OK(bm_lp_csr_transpose_f32(2u, 2u, 4u, rp, ci, av, atrp, atci,
                                         atv),
                 "pinf transpose");
        float c[2] = {1.0f, 1.0f};
        float lc[2] = {5.0f, -INFINITY}, uc[2] = {INFINITY, 2.0f};
        float lx[2] = {0.0f, 0.0f};
        float x[2] = {0.0f, 0.0f}, y[2] = {0.0f, 0.0f};
        bm_lp_pdlp_desc d = {2u, 2u, 4u, 1u, 1000u, 32u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        bm_lp_pdlp_info info = {0};
        CHECK_OK(bm_cpu_lp_pdlp_f32(&d, rp, ci, av, atrp, atci, atv, c, lc, uc,
                                    lx, NULL, x, y, NULL, &info),
                 "cpu pdlp primal infeas");
        CHECK(info.status == BM_LP_STATUS_PRIMAL_INFEASIBLE,
              "expected PRIMAL_INFEASIBLE, got %d", (int)info.status);
    }

    // 4) Dual infeasible (primal unbounded) LP: min -x0 - x1 s.t. x0 - x1 <= 1, x >= 0.
    {
        uint32_t rp[2] = {0u, 2u}, ci[2] = {0u, 1u};
        float av[2] = {1.0f, -1.0f};
        uint32_t atrp[3], atci[2];
        float atv[2];
        CHECK_OK(bm_lp_csr_transpose_f32(1u, 2u, 2u, rp, ci, av, atrp, atci,
                                         atv),
                 "dinf transpose");
        float c[2] = {-1.0f, -1.0f};
        float uc[1] = {1.0f}, lx[2] = {0.0f, 0.0f};
        float x[2] = {0.0f, 0.0f}, y[1] = {0.0f};
        bm_lp_pdlp_desc d = {1u, 2u, 2u, 1u, 1000u, 32u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        bm_lp_pdlp_info info = {0};
        CHECK_OK(bm_cpu_lp_pdlp_f32(&d, rp, ci, av, atrp, atci, atv, c, NULL,
                                    uc, lx, NULL, x, y, NULL, &info),
                 "cpu pdlp dual infeas");
        CHECK(info.status == BM_LP_STATUS_DUAL_INFEASIBLE,
              "expected DUAL_INFEASIBLE, got %d", (int)info.status);
    }
}

static void test_cpu_qp_admm(void)
{
    uint64_t rng = 0xabcdef1234567890ull;

    // 1) Unconstrained (m == 0) SPD QP: min 0.5 x^T P x + q^T x -> x* = -P^{-1} q.
    {
        const uint32_t n = 64u;
        csr_mat P;
        csr_make_spd(&P, n, &rng);
        float *x_true = (float *)malloc(n * sizeof(float));
        float *q = (float *)malloc(n * sizeof(float));
        float *x = (float *)calloc(n, sizeof(float));
        for (uint32_t j = 0u; j < n; j++) x_true[j] = rng_sym(&rng);
        for (uint32_t j = 0u; j < n; j++) {
            double px = 0.0;
            for (uint32_t p = P.rp[j]; p < P.rp[j + 1u]; p++) {
                px += (double)P.val[p] * (double)x_true[P.ci[p]];
            }
            q[j] = (float)(-px);
        }
        bm_lp_qp_desc d = {0u, n, P.nnz, 0u, 1u, 100u, 60u, 10u, 0u, 0.1f, 1e-6f, 1.6f, 1e-5f, 1e-5f, 1e-6f};
        bm_lp_qp_info info = {0};
        CHECK_OK(bm_cpu_lp_qp_admm_f32(&d, P.rp, P.ci, P.val, NULL, NULL, NULL,
                                       NULL, NULL, NULL, q, NULL, NULL, x, NULL,
                                       NULL, NULL, &info),
                 "cpu qp unconstrained");
        CHECK(info.status == BM_LP_STATUS_OPTIMAL,
              "unconstrained QP optimal (status=%d rd=%.2e)", (int)info.status,
              info.dual_res);
        CHECK(rel_l2_f32(x, x_true, n) < 1e-4,
              "unconstrained QP exact x rel_l2=%.2e", rel_l2_f32(x, x_true, n));
        free(x_true);
        free(q);
        free(x);
        csr_free(&P);
    }

    // 2) Batched constrained SPD QP (m = 48, n = 64, n_batch = 8) with equality + box.
    {
        const uint32_t n = 64u, m = 48u, nb = 8u;
        csr_mat P, A;
        csr_make_spd(&P, n, &rng);
        csr_make_banded(&A, m, n, 3u, &rng, 0);
        for (uint32_t p = 0u; p < A.nnz; p++) A.val[p] *= 0.4f;
        for (uint32_t p = 0u; p < A.nnz; p++) A.at_val[p] *= 0.4f;

        float *q = (float *)malloc((size_t)nb * n * sizeof(float));
        float *l = (float *)malloc((size_t)nb * m * sizeof(float));
        float *u = (float *)malloc((size_t)nb * m * sizeof(float));
        float *x = (float *)calloc((size_t)nb * n, sizeof(float));
        float *z = (float *)calloc((size_t)nb * m, sizeof(float));
        float *y = (float *)calloc((size_t)nb * m, sizeof(float));
        float *x_na = (float *)calloc((size_t)nb * n, sizeof(float));
        float *z_na = (float *)calloc((size_t)nb * m, sizeof(float));
        float *y_na = (float *)calloc((size_t)nb * m, sizeof(float));

        for (uint32_t b = 0u; b < nb; b++) {
            for (uint32_t j = 0u; j < n; j++) q[b * n + j] = rng_sym(&rng);
            for (uint32_t i = 0u; i < m; i++) {
                if ((i % 4u) == 0u) {
                    float eq = 0.2f * rng_sym(&rng);
                    l[b * m + i] = eq;
                    u[b * m + i] = eq;
                } else {
                    l[b * m + i] = -0.5f;
                    u[b * m + i] = 0.5f;
                }
            }
        }
        bm_lp_qp_desc d = {m, n, P.nnz, A.nnz, nb, 400u, 30u, 20u, 0u, 0.5f, 1e-6f, 1.6f, 1e-4f, 1e-4f, 0.0f};
        bm_lp_qp_info info = {0}, info_na = {0};
        CHECK_OK(bm_cpu_lp_qp_admm_f32(&d, P.rp, P.ci, P.val, A.rp, A.ci, A.val,
                                       A.at_rp, A.at_ci, A.at_val, q, l, u, x,
                                       z, y, NULL, &info),
                 "cpu batched qp");
        CHECK(info.status == BM_LP_STATUS_OPTIMAL &&
                  info.converged_count == nb,
              "batched QP converged (%u/%u status=%d rp=%.2e rd=%.2e)",
              info.converged_count, nb, (int)info.status, info.primal_res,
              info.dual_res);
        for (uint32_t b = 0u; b < nb; b++) {
            double rp64, rd64, cs64;
            verify_qp_kkt_f64(m, n, P.rp, P.ci, P.val, A.rp, A.ci, A.val,
                              q + b * n, x + b * n, z + b * m, y + b * m, &rp64,
                              &rd64, &cs64);
            CHECK(rp64 < 5e-4 && rd64 < 5e-4 && cs64 < 5e-4,
                  "QP batch %u KKT64 rp=%.2e rd=%.2e cs=%.2e", b, rp64, rd64,
                  cs64);
        }

        // at == NULL parity.
        CHECK_OK(bm_cpu_lp_qp_admm_f32(&d, P.rp, P.ci, P.val, A.rp, A.ci, A.val,
                                       NULL, NULL, NULL, q, l, u, x_na, z_na,
                                       y_na, NULL, &info_na),
                 "cpu batched qp at==NULL");
        CHECK(info_na.status == BM_LP_STATUS_OPTIMAL &&
                  rel_l2_f32(x, x_na, (size_t)nb * n) < 1e-4,
              "QP at==NULL parity rel_l2=%.2e",
              rel_l2_f32(x, x_na, (size_t)nb * n));

        free(q);
        free(l);
        free(u);
        free(x);
        free(z);
        free(y);
        free(x_na);
        free(z_na);
        free(y_na);
        csr_free(&P);
        csr_free(&A);
    }
}

static void test_cpu_cone_project(void)
{
    uint64_t rng = 0x55aa55aa11223344ull;
    // Mixed product cone covering all 6 types + small & large cones (d = 256, 512).
    const uint32_t dims[] = {5u, 7u, 6u, 1u, 4u, 16u, 256u, 3u, 8u, 512u, 4u};
    const uint32_t types[] = {
        BM_LP_CONE_ZERO,   BM_LP_CONE_NONNEG, BM_LP_CONE_BOX,  BM_LP_CONE_SOC,
        BM_LP_CONE_SOC,    BM_LP_CONE_SOC,    BM_LP_CONE_SOC,  BM_LP_CONE_RSOC,
        BM_LP_CONE_RSOC,   BM_LP_CONE_RSOC,   BM_LP_CONE_FREE,
    };
    const uint32_t nc = (uint32_t)(sizeof(dims) / sizeof(dims[0]));
    uint32_t offs[16];
    offs[0] = 0u;
    for (uint32_t c = 0u; c < nc; c++) offs[c + 1u] = offs[c] + dims[c];
    const uint32_t n = offs[nc];

    float *z = (float *)malloc(n * sizeof(float));
    float *z2 = (float *)malloc(n * sizeof(float));
    float *bl = (float *)malloc(n * sizeof(float));
    float *bu = (float *)malloc(n * sizeof(float));
    float *x = (float *)malloc(n * sizeof(float));
    float *x2 = (float *)malloc(n * sizeof(float));
    float *xx = (float *)malloc(n * sizeof(float));
    float *ref = (float *)malloc(n * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) {
        z[i] = 3.0f * rng_sym(&rng);
        z2[i] = 3.0f * rng_sym(&rng);
        bl[i] = -1.0f;
        bu[i] = 1.5f;
    }

    bm_lp_cone_desc d = {n, nc, 0u, BM_LP_CONE_ZERO, 0u};
    bm_lp_cone_info info = {0};
    CHECK_OK(bm_cpu_lp_cone_project_f32(&d, types, offs, z, bl, bu, x, NULL,
                                        &info),
             "cpu cone project general");
    ref_cone_project_f64(&d, types, offs, z, bl, bu, ref);
    CHECK(rel_l2_f32(x, ref, n) < 1e-6, "cone general parity rel_l2=%.2e",
          rel_l2_f32(x, ref, n));

    // Exact idempotence: Pi(Pi(z)) == Pi(z).
    CHECK_OK(bm_cpu_lp_cone_project_f32(&d, types, offs, x, bl, bu, xx, NULL,
                                        NULL),
             "cpu cone idempotence");
    CHECK(max_abs_diff_f32(x, xx, n) < 1e-5, "cone idempotence diff=%.2e",
          max_abs_diff_f32(x, xx, n));

    // Non-expansiveness: ||Pi(z) - Pi(z2)||_2 <= ||z - z2||_2.
    CHECK_OK(bm_cpu_lp_cone_project_f32(&d, types, offs, z2, bl, bu, x2, NULL,
                                        NULL),
             "cpu cone z2");
    double dz = 0.0, dx = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double a = (double)z[i] - (double)z2[i];
        double b = (double)x[i] - (double)x2[i];
        dz += a * a;
        dx += b * b;
    }
    CHECK(sqrt(dx) <= sqrt(dz) + 1e-4, "cone non-expansive dx=%.4f dz=%.4f",
          sqrt(dx), sqrt(dz));

    // Exact Moreau decomposition on all conic (non-BOX) blocks:
    // z = Pi_K(z) - Pi_{K*}(-z) and <Pi_K(z), Pi_{K*}(-z)> == 0.
    {
        uint32_t dual_types[16];
        float *neg_z = (float *)malloc(n * sizeof(float));
        float *xd = (float *)malloc(n * sizeof(float));
        for (uint32_t c = 0u; c < nc; c++) {
            uint32_t t = types[c];
            if (t == BM_LP_CONE_ZERO) dual_types[c] = BM_LP_CONE_FREE;
            else if (t == BM_LP_CONE_FREE) dual_types[c] = BM_LP_CONE_ZERO;
            else if (t == BM_LP_CONE_BOX) dual_types[c] = BM_LP_CONE_NONNEG;
            else dual_types[c] = t;
        }
        for (uint32_t i = 0u; i < n; i++) neg_z[i] = -z[i];
        CHECK_OK(bm_cpu_lp_cone_project_f32(&d, dual_types, offs, neg_z, NULL,
                                            NULL, xd, NULL, NULL),
                 "cpu cone dual Moreau");
        double max_m = 0.0, dot_m = 0.0, zn2 = 0.0;
        for (uint32_t c = 0u; c < nc; c++) {
            if (types[c] == BM_LP_CONE_BOX) continue;
            for (uint32_t i = offs[c]; i < offs[c + 1u]; i++) {
                double e = fabs((double)z[i] - ((double)x[i] - (double)xd[i]));
                if (e > max_m) max_m = e;
                dot_m += (double)x[i] * (double)xd[i];
                zn2 += (double)z[i] * (double)z[i];
            }
        }
        CHECK(max_m < 1e-5, "Moreau decomposition max_err=%.2e", max_m);
        CHECK(fabs(dot_m) / (1.0 + zn2) < 1e-6, "Moreau orthogonality=%.2e",
              fabs(dot_m) / (1.0 + zn2));
        free(neg_z);
        free(xd);
    }

    // Extreme magnitudes (1e20f and 1e-35f) on SOC + RSOC (overflow/underflow safe).
    {
        const float scales[2] = {1.0e20f, 1.0e-35f};
        for (int s = 0; s < 2; s++) {
            float sc = scales[s];
            float ez[8] = {0.2f * sc, 0.5f * sc, 1.0f * sc, -0.7f * sc,
                           0.3f * sc, 0.4f * sc, 1.2f * sc, -0.5f * sc};
            float ex[8], eref[8];
            bm_lp_cone_desc ud = {8u, 2u, 4u, BM_LP_CONE_RSOC, 0u};
            bm_lp_cone_info ei = {0};
            CHECK_OK(bm_cpu_lp_cone_project_f32(&ud, NULL, NULL, ez, NULL, NULL,
                                                ex, NULL, &ei),
                     "cpu cone extreme RSOC");
            ref_cone_project_f64(&ud, NULL, NULL, ez, NULL, NULL, eref);
            CHECK(isfinite(ei.l2_out) && ei.l2_out > 0.0,
                  "extreme scale %.1e finite positive l2=%.3e", sc, ei.l2_out);
            CHECK(rel_l2_f32(ex, eref, 8u) < 1e-5,
                  "extreme scale %.1e parity rel_l2=%.2e", sc,
                  rel_l2_f32(ex, eref, 8u));
        }
    }

    free(z);
    free(z2);
    free(bl);
    free(bu);
    free(x);
    free(x2);
    free(xx);
    free(ref);
}

static void test_cpu_socp(void)
{
    // 1) Analytical Minimum Enclosing Ball (MEB) SOCP in R^2 for points
    //    (1,0), (-1,0), (0,1), (0,-1):
    //    Variables x = (cx, cy, t), min t (c = [0, 0, 1])
    //    s.t. s_k = b_k - A_k x = (t, p_kx - cx, p_ky - cy) in Q_3.
    //    Exact optimum: cx = 0, cy = 0, t = 1.0, obj = 1.0.
    {
        const float pts[4][2] = {{1.0f, 0.0f}, {-1.0f, 0.0f}, {0.0f, 1.0f},
                                 {0.0f, -1.0f}};
        const uint32_t m = 12u, n = 3u, nnz = 12u;
        uint32_t rp[13], ci[12];
        float av[12], b[12];
        uint32_t pos = 0u;
        for (uint32_t k = 0u; k < 4u; k++) {
            uint32_t r = 3u * k;
            // s[r] = 0 - (-t) = t -> A[r, 2] = -1, b[r] = 0
            rp[r] = pos;
            ci[pos] = 2u;
            av[pos++] = -1.0f;
            b[r] = 0.0f;
            // s[r+1] = px - cx -> A[r+1, 0] = 1, b[r+1] = px
            rp[r + 1u] = pos;
            ci[pos] = 0u;
            av[pos++] = 1.0f;
            b[r + 1u] = pts[k][0];
            // s[r+2] = py - cy -> A[r+2, 1] = 1, b[r+2] = py
            rp[r + 2u] = pos;
            ci[pos] = 1u;
            av[pos++] = 1.0f;
            b[r + 2u] = pts[k][1];
        }
        rp[12] = pos;
        uint32_t atrp[4], atci[12];
        float atv[12];
        CHECK_OK(bm_lp_csr_transpose_f32(m, n, nnz, rp, ci, av, atrp, atci,
                                         atv),
                 "meb transpose");
        float c[3] = {0.0f, 0.0f, 1.0f};
        uint32_t ct[4] = {BM_LP_CONE_SOC, BM_LP_CONE_SOC, BM_LP_CONE_SOC,
                          BM_LP_CONE_SOC};
        uint32_t co[5] = {0u, 3u, 6u, 9u, 12u};
        float x[3] = {0.0f, 0.0f, 0.5f}, s[12] = {0}, y[12] = {0};
        bm_lp_socp_desc d = {m, n, nnz, 4u, 2000u, 32u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        bm_lp_socp_info info = {0};
        CHECK_OK(bm_cpu_lp_socp_f32(&d, rp, ci, av, atrp, atci, atv, c, b, ct,
                                    co, x, s, y, NULL, &info),
                 "cpu socp MEB");
        CHECK(info.status == BM_LP_STATUS_OPTIMAL && info.converged == 1u,
              "MEB optimal (status=%d it=%u rp=%.2e rd=%.2e rg=%.2e)",
              (int)info.status, info.iterations, info.primal_res, info.dual_res,
              info.rel_gap);
        CHECK(fabsf(x[0]) < 1e-3f && fabsf(x[1]) < 1e-3f &&
                  fabsf(x[2] - 1.0f) < 1e-3f,
              "MEB exact sol x=(%.4f,%.4f,%.4f)", x[0], x[1], x[2]);
        CHECK(fabs(info.primal_obj - 1.0) < 1e-3 &&
                  fabs(info.dual_obj - 1.0) < 1e-3 && info.comp_slack < 1e-3,
              "MEB strong duality p=%.4f d=%.4f cs=%.2e", info.primal_obj,
              info.dual_obj, info.comp_slack);
    }

    // 2) Planted KKT mixed-cone SOCP (ZERO + NONNEG + SOC + large SOC(160) + RSOC).
    {
        uint64_t rng = 0x9988776655443322ull;
        const uint32_t dims[5] = {8u, 12u, 16u, 160u, 12u};
        const uint32_t types[5] = {BM_LP_CONE_ZERO, BM_LP_CONE_NONNEG,
                                   BM_LP_CONE_SOC, BM_LP_CONE_SOC,
                                   BM_LP_CONE_RSOC};
        uint32_t offs[6];
        offs[0] = 0u;
        for (uint32_t k = 0u; k < 5u; k++) offs[k + 1u] = offs[k] + dims[k];
        const uint32_t m = offs[5], n = 48u;
        csr_mat A;
        csr_make_banded(&A, m, n, 4u, &rng, 0);
        for (uint32_t p = 0u; p < A.nnz; p++) A.val[p] *= 0.25f;
        for (uint32_t p = 0u; p < A.nnz; p++) A.at_val[p] *= 0.25f;

        float *xs = (float *)malloc(n * sizeof(float));
        float *zraw = (float *)malloc(m * sizeof(float));
        float *ss = (float *)malloc(m * sizeof(float));
        float *ys = (float *)malloc(m * sizeof(float));
        float *b = (float *)malloc(m * sizeof(float));
        float *c = (float *)malloc(n * sizeof(float));
        for (uint32_t j = 0u; j < n; j++) xs[j] = rng_sym(&rng);
        for (uint32_t i = 0u; i < m; i++) zraw[i] = rng_sym(&rng);
        // Moreau decomposition gives exact complementary pair (s* in K, y* in K*, <s*,y*>=0)!
        bm_lp_cone_desc cd = {m, 5u, 0u, BM_LP_CONE_ZERO, 0u};
        CHECK_OK(bm_cpu_lp_cone_project_f32(&cd, types, offs, zraw, NULL, NULL,
                                            ss, NULL, NULL),
                 "planted socp s*");
        for (uint32_t i = 0u; i < m; i++) ys[i] = ss[i] - zraw[i];
        // b = A x* + s*, c = -A^T y* -> exact KKT optimal solution!
        for (uint32_t i = 0u; i < m; i++) {
            double ax = 0.0;
            for (uint32_t p = A.rp[i]; p < A.rp[i + 1u]; p++) {
                ax += (double)A.val[p] * (double)xs[A.ci[p]];
            }
            b[i] = (float)(ax + (double)ss[i]);
        }
        for (uint32_t j = 0u; j < n; j++) {
            double aty = 0.0;
            for (uint32_t p = A.at_rp[j]; p < A.at_rp[j + 1u]; p++) {
                aty += (double)A.at_val[p] * (double)ys[A.at_ci[p]];
            }
            c[j] = (float)(-aty);
        }

        float *x = (float *)calloc(n, sizeof(float));
        float *s = (float *)calloc(m, sizeof(float));
        float *y = (float *)calloc(m, sizeof(float));
        float *x_na = (float *)calloc(n, sizeof(float));
        bm_lp_socp_desc d = {m, n, A.nnz, 5u, 4000u, 32u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        bm_lp_socp_info info = {0}, info_na = {0};
        CHECK_OK(bm_cpu_lp_socp_f32(&d, A.rp, A.ci, A.val, A.at_rp, A.at_ci,
                                    A.at_val, c, b, types, offs, x, s, y, NULL,
                                    &info),
                 "cpu planted SOCP");
        CHECK(info.status == BM_LP_STATUS_OPTIMAL && info.converged == 1u,
              "planted SOCP optimal (status=%d it=%u rp=%.2e rd=%.2e rg=%.2e)",
              (int)info.status, info.iterations, info.primal_res, info.dual_res,
              info.rel_gap);
        CHECK(info.comp_slack < 1e-3, "planted SOCP comp_slack=%.2e",
              info.comp_slack);

        // Verify at == NULL path.
        CHECK_OK(bm_cpu_lp_socp_f32(&d, A.rp, A.ci, A.val, NULL, NULL, NULL, c,
                                    b, types, offs, x_na, NULL, NULL, NULL,
                                    &info_na),
                 "cpu planted SOCP at==NULL");
        CHECK(info_na.status == BM_LP_STATUS_OPTIMAL &&
                  fabs(info.primal_obj - info_na.primal_obj) < 1e-2,
              "planted SOCP at==NULL parity");

        free(xs);
        free(zraw);
        free(ss);
        free(ys);
        free(b);
        free(c);
        free(x);
        free(s);
        free(y);
        free(x_na);
        csr_free(&A);
    }

    // 3) Primal infeasible SOCP: s = (-1, x0) in Q_2 (impossible since t = -1 < 0).
    {
        uint32_t rp[3] = {0u, 0u, 1u}, ci[1] = {0u};
        float av[1] = {-1.0f};
        uint32_t atrp[2], atci[1];
        float atv[1];
        CHECK_OK(bm_lp_csr_transpose_f32(2u, 1u, 1u, rp, ci, av, atrp, atci,
                                         atv),
                 "socp pinf transpose");
        float c[1] = {0.0f}, b[2] = {-1.0f, 0.0f};
        uint32_t ct[1] = {BM_LP_CONE_SOC}, co[2] = {0u, 2u};
        float x[1] = {0.0f};
        bm_lp_socp_desc d = {2u, 1u, 1u, 1u, 1000u, 32u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        bm_lp_socp_info info = {0};
        CHECK_OK(bm_cpu_lp_socp_f32(&d, rp, ci, av, atrp, atci, atv, c, b, ct,
                                    co, x, NULL, NULL, NULL, &info),
                 "cpu socp pinf");
        CHECK(info.status == BM_LP_STATUS_PRIMAL_INFEASIBLE,
              "socp pinf got status %d", (int)info.status);
    }

    // 4) Dual infeasible (primal unbounded) SOCP: min -x0 s.t. (x0, x1) in Q_2.
    {
        uint32_t rp[3] = {0u, 1u, 2u}, ci[2] = {0u, 1u};
        float av[2] = {-1.0f, -1.0f};
        uint32_t atrp[3], atci[2];
        float atv[2];
        CHECK_OK(bm_lp_csr_transpose_f32(2u, 2u, 2u, rp, ci, av, atrp, atci,
                                         atv),
                 "socp dinf transpose");
        float c[2] = {-1.0f, 0.0f}, b[2] = {0.0f, 0.0f};
        uint32_t ct[1] = {BM_LP_CONE_SOC}, co[2] = {0u, 2u};
        float x[2] = {0.0f, 0.0f};
        bm_lp_socp_desc d = {2u, 2u, 2u, 1u, 1000u, 32u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        bm_lp_socp_info info = {0};
        CHECK_OK(bm_cpu_lp_socp_f32(&d, rp, ci, av, atrp, atci, atv, c, b, ct,
                                    co, x, NULL, NULL, NULL, &info),
                 "cpu socp dinf");
        CHECK(info.status == BM_LP_STATUS_DUAL_INFEASIBLE,
              "socp dinf got status %d", (int)info.status);
    }
}

typedef struct cpu_stress_arg {
    int tid;
    int fails;
} cpu_stress_arg;

static void *cpu_stress_worker(void *arg)
{
    cpu_stress_arg *a = (cpu_stress_arg *)arg;
    uint64_t rng = 0x100000001ull * (uint64_t)(a->tid + 1);
    csr_mat A, P;
    csr_make_banded(&A, 64u, 64u, 4u, &rng, 0);
    csr_make_spd(&P, 32u, &rng);
    float dr[64], dc[64], as[256];
    bm_lp_equilibrate_desc ed = {64u, 64u, 256u, 5u, 1u, 0u, 1e-6f, 1e8f};
    if (bm_cpu_lp_equilibrate_f32(&ed, A.rp, A.ci, A.val, dr, dc, as, NULL,
                                  NULL) != BM_OK) {
        a->fails++;
    }
    float z[128], x[128];
    for (uint32_t i = 0u; i < 128u; i++) z[i] = rng_sym(&rng);
    bm_lp_cone_desc cd = {128u, 16u, 8u, BM_LP_CONE_SOC, 0u};
    if (bm_cpu_lp_cone_project_f32(&cd, NULL, NULL, z, NULL, NULL, x, NULL,
                                   NULL) != BM_OK) {
        a->fails++;
    }
    float q[32], xq[32] = {0};
    for (uint32_t i = 0u; i < 32u; i++) q[i] = rng_sym(&rng);
    bm_lp_qp_desc qd = {0u, 32u, P.nnz, 0u, 1u, 40u, 20u, 10u, 0u, 0.1f, 1e-6f, 1.6f, 1e-4f, 1e-4f, 0.0f};
    if (bm_cpu_lp_qp_admm_f32(&qd, P.rp, P.ci, P.val, NULL, NULL, NULL, NULL,
                              NULL, NULL, q, NULL, NULL, xq, NULL, NULL, NULL,
                              NULL) != BM_OK) {
        a->fails++;
    }
    csr_free(&A);
    csr_free(&P);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_stress_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_stress_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu stress worker %d fails=%d", i,
              args[i].fails);
    }
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU + HETERO + _encode Tests (test_lp hw)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, const void *src,
                                     size_t bytes)
{
    size_t alloc = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> b = [dev newBufferWithLength:alloc
                                       options:MTLResourceStorageModeShared];
    if (b != nil && src != NULL && bytes > 0u) memcpy(b.contents, src, bytes);
    else if (b != nil) memset(b.contents, 0, alloc);
    return b;
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                       const void *src, size_t bytes)
{
    size_t alloc = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> priv =
        [dev newBufferWithLength:alloc options:MTLResourceStorageModePrivate];
    if (priv == nil) return nil;
    id<MTLBuffer> stg = make_shared_buf(dev, src, alloc);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg sourceOffset:0u toBuffer:priv destinationOffset:0u size:alloc];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return priv;
}

static void read_private_buf(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> priv, void *dst, size_t bytes)
{
    id<MTLBuffer> stg = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv sourceOffset:0u toBuffer:stg destinationOffset:0u size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static id<MTLBuffer> make_canary_buf(id<MTLDevice> dev, const void *src,
                                     size_t payload_bytes)
{
    size_t tot = 8u + payload_bytes;
    id<MTLBuffer> b = [dev newBufferWithLength:tot
                                       options:MTLResourceStorageModeShared];
    uint8_t *p = (uint8_t *)b.contents;
    memset(p, 0xA5, tot);
    if (src != NULL && payload_bytes > 0u) {
        memcpy(p + 4u, src, payload_bytes);
    } else if (payload_bytes > 0u) {
        memset(p + 4u, 0, payload_bytes);
    }
    return b;
}

static int check_canaries(id<MTLBuffer> b, size_t payload_bytes)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < 4u; i++) {
        if (p[i] != 0xA5u || p[4u + payload_bytes + i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_gpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> q,
                               bm_gpu_lp *gpu)
{
    uint64_t rng = 0x3141592653589793ull;

    // 1) GPU Equilibrate vs CPU & pure-double + info==NULL finiteness parity.
    {
        csr_mat A;
        csr_make_banded(&A, 512u, 384u, 8u, &rng, 1);
        float *dr_c = (float *)malloc(A.m * sizeof(float));
        float *dc_c = (float *)malloc(A.n * sizeof(float));
        float *as_c = (float *)malloc(A.nnz * sizeof(float));
        bm_lp_equilibrate_desc d = {A.m, A.n, A.nnz, 10u, 1u, 0u, 1e-6f, 1e8f};
        bm_lp_equilibrate_info ci = {0}, gi = {0};
        CHECK_OK(bm_cpu_lp_equilibrate_f32(&d, A.rp, A.ci, A.val, dr_c, dc_c,
                                           as_c, NULL, &ci),
                 "hw equil cpu ref");

        id<MTLBuffer> b_rp = make_shared_buf(dev, A.rp, (A.m + 1u) * 4u);
        id<MTLBuffer> b_ci = make_shared_buf(dev, A.ci, A.nnz * 4u);
        id<MTLBuffer> b_v = make_shared_buf(dev, A.val, A.nnz * 4u);
        id<MTLBuffer> b_dr = make_shared_buf(dev, NULL, A.m * 4u);
        id<MTLBuffer> b_dc = make_shared_buf(dev, NULL, A.n * 4u);
        id<MTLBuffer> b_as = make_shared_buf(dev, NULL, A.nnz * 4u);

        CHECK_OK(bm_gpu_lp_equilibrate_f32(
                     gpu, &d, (__bridge void *)b_rp, (__bridge void *)b_ci,
                     (__bridge void *)b_v, (__bridge void *)b_dr,
                     (__bridge void *)b_dc, (__bridge void *)b_as, NULL, &gi),
                 "gpu equil");
        CHECK(rel_l2_f32((const float *)b_dr.contents, dr_c, A.m) < 1e-5,
              "gpu equil dr parity");
        CHECK(rel_l2_f32((const float *)b_dc.contents, dc_c, A.n) < 1e-5,
              "gpu equil dc parity");
        CHECK(rel_l2_f32((const float *)b_as.contents, as_c, A.nnz) < 1e-5,
              "gpu equil a_scaled parity");
        CHECK(fabs(gi.final_row_ratio - ci.final_row_ratio) /
                      (ci.final_row_ratio + 1e-6) <
                  1e-3,
              "gpu equil info ratio parity: gpu=%.4f cpu=%.4f",
              gi.final_row_ratio, ci.final_row_ratio);

        // info == NULL finiteness parity + NONFINITE > RANGE on GPU.
        ((uint32_t *)b_rp.contents)[0] = 7u;
        CHECK(bm_gpu_lp_equilibrate_f32(
                  gpu, &d, (__bridge void *)b_rp, (__bridge void *)b_ci,
                  (__bridge void *)b_v, (__bridge void *)b_dr,
                  (__bridge void *)b_dc, (__bridge void *)b_as, NULL, NULL) ==
                  BM_ERR_RANGE,
              "gpu equil info==NULL RANGE");
        ((float *)b_v.contents)[A.nnz - 1u] = NAN;
        CHECK(bm_gpu_lp_equilibrate_f32(
                  gpu, &d, (__bridge void *)b_rp, (__bridge void *)b_ci,
                  (__bridge void *)b_v, (__bridge void *)b_dr,
                  (__bridge void *)b_dc, (__bridge void *)b_as, NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "gpu equil info==NULL NONFINITE > RANGE");
        free(dr_c);
        free(dc_c);
        free(as_c);
        csr_free(&A);
    }

    // 2) GPU Cone Projection (mixed small + large d=256,512 + extreme 1e20f/1e-35f).
    {
        const uint32_t dims[] = {4u, 8u, 6u, 5u, 256u, 7u, 512u, 4u};
        const uint32_t types[] = {BM_LP_CONE_ZERO,   BM_LP_CONE_NONNEG,
                                  BM_LP_CONE_BOX,    BM_LP_CONE_SOC,
                                  BM_LP_CONE_SOC,    BM_LP_CONE_RSOC,
                                  BM_LP_CONE_RSOC,   BM_LP_CONE_FREE};
        const uint32_t nc = 8u;
        uint32_t offs[9];
        offs[0] = 0u;
        for (uint32_t c = 0u; c < nc; c++) offs[c + 1u] = offs[c] + dims[c];
        const uint32_t n = offs[nc];
        float *z = (float *)malloc(n * sizeof(float));
        float *bl = (float *)malloc(n * sizeof(float));
        float *bu = (float *)malloc(n * sizeof(float));
        float *ref = (float *)malloc(n * sizeof(float));
        for (uint32_t i = 0u; i < n; i++) {
            z[i] = 4.0f * rng_sym(&rng);
            bl[i] = -1.2f;
            bu[i] = 1.8f;
        }
        bm_lp_cone_desc d = {n, nc, 0u, BM_LP_CONE_ZERO, 0u};
        ref_cone_project_f64(&d, types, offs, z, bl, bu, ref);

        id<MTLBuffer> b_t = make_shared_buf(dev, types, nc * 4u);
        id<MTLBuffer> b_o = make_shared_buf(dev, offs, (nc + 1u) * 4u);
        id<MTLBuffer> b_z = make_shared_buf(dev, z, n * 4u);
        id<MTLBuffer> b_bl = make_shared_buf(dev, bl, n * 4u);
        id<MTLBuffer> b_bu = make_shared_buf(dev, bu, n * 4u);
        id<MTLBuffer> b_x = make_shared_buf(dev, NULL, n * 4u);
        bm_lp_cone_info gi = {0};
        CHECK_OK(bm_gpu_lp_cone_project_f32(
                     gpu, &d, (__bridge void *)b_t, (__bridge void *)b_o,
                     (__bridge void *)b_z, (__bridge void *)b_bl,
                     (__bridge void *)b_bu, (__bridge void *)b_x, NULL, &gi),
                 "gpu cone general+large");
        CHECK(rel_l2_f32((const float *)b_x.contents, ref, n) < 1e-6,
              "gpu cone parity rel_l2=%.2e",
              rel_l2_f32((const float *)b_x.contents, ref, n));

        // Extreme scale 1e20f and 1e-35f on GPU (overflow-proof scaled L2 info).
        const float scales[2] = {1.0e20f, 1.0e-35f};
        for (int s = 0; s < 2; s++) {
            float sc = scales[s];
            float ez[8] = {0.2f * sc, 0.5f * sc, 1.0f * sc, -0.7f * sc,
                           0.3f * sc, 0.4f * sc, 1.2f * sc, -0.5f * sc};
            float eref[8];
            bm_lp_cone_desc ud = {8u, 2u, 4u, BM_LP_CONE_RSOC, 0u};
            ref_cone_project_f64(&ud, NULL, NULL, ez, NULL, NULL, eref);
            id<MTLBuffer> ezb = make_shared_buf(dev, ez, 32u);
            id<MTLBuffer> exb = make_shared_buf(dev, NULL, 32u);
            bm_lp_cone_info ei = {0};
            CHECK_OK(bm_gpu_lp_cone_project_f32(
                         gpu, &ud, NULL, NULL, (__bridge void *)ezb, NULL, NULL,
                         (__bridge void *)exb, NULL, &ei),
                     "gpu cone extreme");
            CHECK(isfinite(ei.l2_out) && ei.l2_out > 0.0 &&
                      rel_l2_f32((const float *)exb.contents, eref, 8u) < 1e-5,
                  "gpu cone extreme %.1e l2=%.3e rel=%.2e", sc, ei.l2_out,
                  rel_l2_f32((const float *)exb.contents, eref, 8u));
        }

        // >4096 general large cones (dim == 129 > LP_CONE_SMALL_MAX): must
        // dynamically size large_ids with zero OOB reads and exact parity!
        {
            const uint32_t big_nc = 4200u, big_d = 129u, big_n = big_nc * big_d;
            uint32_t *bt = (uint32_t *)malloc(big_nc * sizeof(uint32_t));
            uint32_t *bo = (uint32_t *)malloc((big_nc + 1u) * sizeof(uint32_t));
            float *bz = (float *)malloc(big_n * sizeof(float));
            float *bref = (float *)malloc(big_n * sizeof(float));
            for (uint32_t c = 0u; c < big_nc; c++) {
                bt[c] = (c & 1u) ? BM_LP_CONE_RSOC : BM_LP_CONE_SOC;
                bo[c] = c * big_d;
            }
            bo[big_nc] = big_n;
            for (uint32_t i = 0u; i < big_n; i++) bz[i] = 2.5f * rng_sym(&rng);
            bm_lp_cone_desc bd = {big_n, big_nc, 0u, BM_LP_CONE_ZERO, 0u};
            ref_cone_project_f64(&bd, bt, bo, bz, NULL, NULL, bref);
            id<MTLBuffer> mb_t = make_shared_buf(dev, bt, big_nc * 4u);
            id<MTLBuffer> mb_o = make_shared_buf(dev, bo, (big_nc + 1u) * 4u);
            id<MTLBuffer> mb_z = make_shared_buf(dev, bz, big_n * 4u);
            id<MTLBuffer> mb_x = make_shared_buf(dev, NULL, big_n * 4u);
            bm_lp_cone_info bi = {0};
            CHECK_OK(bm_gpu_lp_cone_project_f32(
                         gpu, &bd, (__bridge void *)mb_t, (__bridge void *)mb_o,
                         (__bridge void *)mb_z, NULL, NULL,
                         (__bridge void *)mb_x, NULL, &bi),
                     "gpu cone >4096 general large cones");
            CHECK(rel_l2_f32((const float *)mb_x.contents, bref, big_n) < 1e-5,
                  "gpu cone >4096 large parity rel_l2=%.2e",
                  rel_l2_f32((const float *)mb_x.contents, bref, big_n));
            free(bt);
            free(bo);
            free(bz);
            free(bref);
        }
        free(z);
        free(bl);
        free(bu);
        free(ref);
    }

    // 3) GPU PDLP (single + batched + at==NULL + early exit + infeasibility).
    {
        const uint32_t m = 64u, n = 96u, nb = 8u;
        csr_mat A;
        csr_make_banded(&A, m, n, 4u, &rng, 0);
        for (uint32_t p = 0u; p < A.nnz; p++) A.val[p] *= 0.3f;
        for (uint32_t p = 0u; p < A.nnz; p++) A.at_val[p] *= 0.3f;

        float *c = (float *)malloc((size_t)nb * n * sizeof(float));
        float *lc = (float *)malloc((size_t)nb * m * sizeof(float));
        float *uc = (float *)malloc((size_t)nb * m * sizeof(float));
        float *lx = (float *)malloc((size_t)nb * n * sizeof(float));
        float *ux = (float *)malloc((size_t)nb * n * sizeof(float));
        float *xs = (float *)malloc(n * sizeof(float));
        float *ys = (float *)malloc(m * sizeof(float));
        for (uint32_t b = 0u; b < nb; b++) {
            for (uint32_t j = 0u; j < n; j++) {
                xs[j] = 0.5f + rng_u01(&rng);
                lx[b * n + j] = 0.0f;
                ux[b * n + j] = 3.0f;
            }
            for (uint32_t i = 0u; i < m; i++) {
                float ax = 0.0f;
                for (uint32_t p = A.rp[i]; p < A.rp[i + 1u]; p++) {
                    ax += A.val[p] * xs[A.ci[p]];
                }
                if ((i & 1u) == 0u) {
                    lc[b * m + i] = ax;
                    uc[b * m + i] = ax;
                    ys[i] = rng_sym(&rng);
                } else {
                    lc[b * m + i] = ax - 2.0f;
                    uc[b * m + i] = ax;
                    ys[i] = -rng_u01(&rng);
                }
            }
            for (uint32_t j = 0u; j < n; j++) {
                float aty = 0.0f;
                for (uint32_t p = A.at_rp[j]; p < A.at_rp[j + 1u]; p++) {
                    aty += A.at_val[p] * ys[A.at_ci[p]];
                }
                c[b * n + j] = aty;
            }
        }
        id<MTLBuffer> b_rp = make_shared_buf(dev, A.rp, (m + 1u) * 4u);
        id<MTLBuffer> b_ci = make_shared_buf(dev, A.ci, A.nnz * 4u);
        id<MTLBuffer> b_v = make_shared_buf(dev, A.val, A.nnz * 4u);
        id<MTLBuffer> b_atrp = make_shared_buf(dev, A.at_rp, (n + 1u) * 4u);
        id<MTLBuffer> b_atci = make_shared_buf(dev, A.at_ci, A.nnz * 4u);
        id<MTLBuffer> b_atv = make_shared_buf(dev, A.at_val, A.nnz * 4u);
        id<MTLBuffer> b_c = make_shared_buf(dev, c, (size_t)nb * n * 4u);
        id<MTLBuffer> b_lc = make_shared_buf(dev, lc, (size_t)nb * m * 4u);
        id<MTLBuffer> b_uc = make_shared_buf(dev, uc, (size_t)nb * m * 4u);
        id<MTLBuffer> b_lx = make_shared_buf(dev, lx, (size_t)nb * n * 4u);
        id<MTLBuffer> b_ux = make_shared_buf(dev, ux, (size_t)nb * n * 4u);
        id<MTLBuffer> b_x = make_shared_buf(dev, NULL, (size_t)nb * n * 4u);
        id<MTLBuffer> b_y = make_shared_buf(dev, NULL, (size_t)nb * m * 4u);

        bm_lp_pdlp_desc d = {m, n, A.nnz, nb, 3000u, 32u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        bm_lp_pdlp_info gi = {0}, gi_na = {0};
        CHECK_OK(bm_gpu_lp_pdlp_f32(
                     gpu, &d, (__bridge void *)b_rp, (__bridge void *)b_ci,
                     (__bridge void *)b_v, (__bridge void *)b_atrp,
                     (__bridge void *)b_atci, (__bridge void *)b_atv,
                     (__bridge void *)b_c, (__bridge void *)b_lc,
                     (__bridge void *)b_uc, (__bridge void *)b_lx,
                     (__bridge void *)b_ux, (__bridge void *)b_x,
                     (__bridge void *)b_y, NULL, &gi),
                 "gpu batched pdlp");
        CHECK(gi.status == BM_LP_STATUS_OPTIMAL && gi.converged_count == nb &&
                  gi.iterations < d.max_iters,
              "gpu pdlp early optimal (conv=%u/%u it=%u/%u rp=%.2e rd=%.2e rg=%.2e)",
              gi.converged_count, nb, gi.iterations, d.max_iters, gi.primal_res,
              gi.dual_res, gi.rel_gap);
        for (uint32_t b = 0u; b < nb; b++) {
            double rp64, rd64, rg64;
            verify_lp_kkt_f64(m, n, A.rp, A.ci, A.val, c + b * n, lc + b * m,
                              uc + b * m, lx + b * n, ux + b * n,
                              (const float *)b_x.contents + b * n,
                              (const float *)b_y.contents + b * m, &rp64, &rd64,
                              &rg64);
            CHECK(rp64 < 2e-4 && rd64 < 2e-4 && rg64 < 2e-4,
                  "gpu pdlp batch %u KKT64 rp=%.2e rd=%.2e rg=%.2e", b, rp64,
                  rd64, rg64);
        }

        // at == NULL on GPU.
        memset(b_x.contents, 0, (size_t)nb * n * 4u);
        memset(b_y.contents, 0, (size_t)nb * m * 4u);
        CHECK_OK(bm_gpu_lp_pdlp_f32(
                     gpu, &d, (__bridge void *)b_rp, (__bridge void *)b_ci,
                     (__bridge void *)b_v, NULL, NULL, NULL,
                     (__bridge void *)b_c, (__bridge void *)b_lc,
                     (__bridge void *)b_uc, (__bridge void *)b_lx,
                     (__bridge void *)b_ux, (__bridge void *)b_x,
                     (__bridge void *)b_y, NULL, &gi_na),
                 "gpu pdlp at==NULL");
        CHECK(gi_na.status == BM_LP_STATUS_OPTIMAL &&
                  gi_na.converged_count == nb,
              "gpu pdlp at==NULL optimal");

        // GPU Primal Infeasibility (even with at == NULL!).
        {
            uint32_t irp[3] = {0u, 2u, 4u}, ici[4] = {0u, 1u, 0u, 1u};
            float iav[4] = {1.0f, 1.0f, 1.0f, 1.0f}, ic[2] = {1.0f, 1.0f};
            float ilc[2] = {5.0f, -INFINITY}, iuc[2] = {INFINITY, 2.0f};
            float ilx[2] = {0.0f, 0.0f};
            id<MTLBuffer> bi_rp = make_shared_buf(dev, irp, 12u);
            id<MTLBuffer> bi_ci = make_shared_buf(dev, ici, 16u);
            id<MTLBuffer> bi_av = make_shared_buf(dev, iav, 16u);
            id<MTLBuffer> bi_c = make_shared_buf(dev, ic, 8u);
            id<MTLBuffer> bi_lc = make_shared_buf(dev, ilc, 8u);
            id<MTLBuffer> bi_uc = make_shared_buf(dev, iuc, 8u);
            id<MTLBuffer> bi_lx = make_shared_buf(dev, ilx, 8u);
            id<MTLBuffer> bi_x = make_shared_buf(dev, NULL, 8u);
            bm_lp_pdlp_desc idesc = {2u, 2u, 4u, 1u, 800u, 32u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
            bm_lp_pdlp_info iinfo = {0};
            CHECK_OK(bm_gpu_lp_pdlp_f32(
                         gpu, &idesc, (__bridge void *)bi_rp,
                         (__bridge void *)bi_ci, (__bridge void *)bi_av, NULL,
                         NULL, NULL, (__bridge void *)bi_c,
                         (__bridge void *)bi_lc, (__bridge void *)bi_uc,
                         (__bridge void *)bi_lx, NULL, (__bridge void *)bi_x,
                         NULL, NULL, &iinfo),
                     "gpu pdlp pinf at==NULL");
            CHECK(iinfo.status == BM_LP_STATUS_PRIMAL_INFEASIBLE,
                  "gpu pdlp pinf status=%d", (int)iinfo.status);
        }

        free(c);
        free(lc);
        free(uc);
        free(lx);
        free(ux);
        free(xs);
        free(ys);
        csr_free(&A);
    }

    // 4) GPU QP ADMM (constrained batched + at==NULL + m==0 unconstrained).
    {
        const uint32_t n = 64u, m = 48u, nb = 8u;
        csr_mat P, A;
        csr_make_spd(&P, n, &rng);
        csr_make_banded(&A, m, n, 3u, &rng, 0);
        for (uint32_t p = 0u; p < A.nnz; p++) A.val[p] *= 0.4f;
        for (uint32_t p = 0u; p < A.nnz; p++) A.at_val[p] *= 0.4f;
        float *q = (float *)malloc((size_t)nb * n * sizeof(float));
        float *l = (float *)malloc((size_t)nb * m * sizeof(float));
        float *u = (float *)malloc((size_t)nb * m * sizeof(float));
        for (uint32_t b = 0u; b < nb; b++) {
            for (uint32_t j = 0u; j < n; j++) q[b * n + j] = rng_sym(&rng);
            for (uint32_t i = 0u; i < m; i++) {
                l[b * m + i] = -0.5f;
                u[b * m + i] = 0.5f;
            }
        }
        float *xc = (float *)calloc((size_t)nb * n, sizeof(float));
        bm_lp_qp_desc d = {m, n, P.nnz, A.nnz, nb, 300u, 25u, 20u, 0u, 0.5f, 1e-6f, 1.6f, 1e-4f, 1e-4f, 0.0f};
        CHECK_OK(bm_cpu_lp_qp_admm_f32(&d, P.rp, P.ci, P.val, A.rp, A.ci, A.val,
                                       A.at_rp, A.at_ci, A.at_val, q, l, u, xc,
                                       NULL, NULL, NULL, NULL),
                 "hw qp cpu ref");

        id<MTLBuffer> b_prp = make_shared_buf(dev, P.rp, (n + 1u) * 4u);
        id<MTLBuffer> b_pci = make_shared_buf(dev, P.ci, P.nnz * 4u);
        id<MTLBuffer> b_pv = make_shared_buf(dev, P.val, P.nnz * 4u);
        id<MTLBuffer> b_arp = make_shared_buf(dev, A.rp, (m + 1u) * 4u);
        id<MTLBuffer> b_aci = make_shared_buf(dev, A.ci, A.nnz * 4u);
        id<MTLBuffer> b_av = make_shared_buf(dev, A.val, A.nnz * 4u);
        id<MTLBuffer> b_atrp = make_shared_buf(dev, A.at_rp, (n + 1u) * 4u);
        id<MTLBuffer> b_atci = make_shared_buf(dev, A.at_ci, A.nnz * 4u);
        id<MTLBuffer> b_atv = make_shared_buf(dev, A.at_val, A.nnz * 4u);
        id<MTLBuffer> b_q = make_shared_buf(dev, q, (size_t)nb * n * 4u);
        id<MTLBuffer> b_l = make_shared_buf(dev, l, (size_t)nb * m * 4u);
        id<MTLBuffer> b_u = make_shared_buf(dev, u, (size_t)nb * m * 4u);
        id<MTLBuffer> b_x = make_shared_buf(dev, NULL, (size_t)nb * n * 4u);
        id<MTLBuffer> b_z = make_shared_buf(dev, NULL, (size_t)nb * m * 4u);
        id<MTLBuffer> b_y = make_shared_buf(dev, NULL, (size_t)nb * m * 4u);

        bm_lp_qp_info gi = {0};
        CHECK_OK(bm_gpu_lp_qp_admm_f32(
                     gpu, &d, (__bridge void *)b_prp, (__bridge void *)b_pci,
                     (__bridge void *)b_pv, (__bridge void *)b_arp,
                     (__bridge void *)b_aci, (__bridge void *)b_av,
                     (__bridge void *)b_atrp, (__bridge void *)b_atci,
                     (__bridge void *)b_atv, (__bridge void *)b_q,
                     (__bridge void *)b_l, (__bridge void *)b_u,
                     (__bridge void *)b_x, (__bridge void *)b_z,
                     (__bridge void *)b_y, NULL, &gi),
                 "gpu batched qp");
        CHECK(gi.status == BM_LP_STATUS_OPTIMAL && gi.converged_count == nb &&
                  gi.iterations < d.max_iters,
              "gpu qp early optimal (conv=%u/%u it=%u/%u)", gi.converged_count,
              nb, gi.iterations, d.max_iters);
        CHECK(rel_l2_f32((const float *)b_x.contents, xc, (size_t)nb * n) <
                  1e-3,
              "gpu qp vs cpu rel_l2=%.2e",
              rel_l2_f32((const float *)b_x.contents, xc, (size_t)nb * n));

        // Unconstrained m == 0 on GPU.
        memset(b_x.contents, 0, (size_t)nb * n * 4u);
        bm_lp_qp_desc du = {0u, n, P.nnz, 0u, 1u, 100u, 50u, 10u, 0u, 0.1f, 1e-6f, 1.6f, 1e-5f, 1e-5f, 1e-6f};
        CHECK_OK(bm_gpu_lp_qp_admm_f32(
                     gpu, &du, (__bridge void *)b_prp, (__bridge void *)b_pci,
                     (__bridge void *)b_pv, NULL, NULL, NULL, NULL, NULL, NULL,
                     (__bridge void *)b_q, NULL, NULL, (__bridge void *)b_x,
                     NULL, NULL, NULL, &gi),
                 "gpu qp m==0");
        CHECK(gi.status == BM_LP_STATUS_OPTIMAL && gi.dual_res < 1e-4,
              "gpu qp m==0 optimal rd=%.2e", gi.dual_res);

        free(q);
        free(l);
        free(u);
        free(xc);
        csr_free(&P);
        csr_free(&A);
    }

    // 5) GPU SOCP (MEB analytical + large SOC d=160 + at==NULL + infeasibility).
    {
        const uint32_t types[4] = {BM_LP_CONE_ZERO, BM_LP_CONE_NONNEG,
                                   BM_LP_CONE_SOC, BM_LP_CONE_RSOC};
        uint32_t offs[5] = {0u, 6u, 14u, 174u, 184u};
        const uint32_t m = 184u, n = 40u;
        csr_mat A;
        csr_make_banded(&A, m, n, 4u, &rng, 0);
        for (uint32_t p = 0u; p < A.nnz; p++) A.val[p] *= 0.25f;
        for (uint32_t p = 0u; p < A.nnz; p++) A.at_val[p] *= 0.25f;

        float *xs = (float *)malloc(n * sizeof(float));
        float *zraw = (float *)malloc(m * sizeof(float));
        float *ss = (float *)malloc(m * sizeof(float));
        float *ys = (float *)malloc(m * sizeof(float));
        float *b = (float *)malloc(m * sizeof(float));
        float *c = (float *)malloc(n * sizeof(float));
        for (uint32_t j = 0u; j < n; j++) xs[j] = rng_sym(&rng);
        for (uint32_t i = 0u; i < m; i++) zraw[i] = rng_sym(&rng);
        bm_lp_cone_desc cd = {m, 4u, 0u, BM_LP_CONE_ZERO, 0u};
        CHECK_OK(bm_cpu_lp_cone_project_f32(&cd, types, offs, zraw, NULL, NULL,
                                            ss, NULL, NULL),
                 "hw socp s*");
        for (uint32_t i = 0u; i < m; i++) ys[i] = ss[i] - zraw[i];
        for (uint32_t i = 0u; i < m; i++) {
            double ax = 0.0;
            for (uint32_t p = A.rp[i]; p < A.rp[i + 1u]; p++) {
                ax += (double)A.val[p] * (double)xs[A.ci[p]];
            }
            b[i] = (float)(ax + (double)ss[i]);
        }
        for (uint32_t j = 0u; j < n; j++) {
            double aty = 0.0;
            for (uint32_t p = A.at_rp[j]; p < A.at_rp[j + 1u]; p++) {
                aty += (double)A.at_val[p] * (double)ys[A.at_ci[p]];
            }
            c[j] = (float)(-aty);
        }

        id<MTLBuffer> b_rp = make_shared_buf(dev, A.rp, (m + 1u) * 4u);
        id<MTLBuffer> b_ci = make_shared_buf(dev, A.ci, A.nnz * 4u);
        id<MTLBuffer> b_v = make_shared_buf(dev, A.val, A.nnz * 4u);
        id<MTLBuffer> b_atrp = make_shared_buf(dev, A.at_rp, (n + 1u) * 4u);
        id<MTLBuffer> b_atci = make_shared_buf(dev, A.at_ci, A.nnz * 4u);
        id<MTLBuffer> b_atv = make_shared_buf(dev, A.at_val, A.nnz * 4u);
        id<MTLBuffer> b_c = make_shared_buf(dev, c, n * 4u);
        id<MTLBuffer> b_b = make_shared_buf(dev, b, m * 4u);
        id<MTLBuffer> b_ct = make_shared_buf(dev, types, 16u);
        id<MTLBuffer> b_co = make_shared_buf(dev, offs, 20u);
        id<MTLBuffer> b_x = make_shared_buf(dev, NULL, n * 4u);
        id<MTLBuffer> b_s = make_shared_buf(dev, NULL, m * 4u);
        id<MTLBuffer> b_y = make_shared_buf(dev, NULL, m * 4u);

        bm_lp_socp_desc d = {m, n, A.nnz, 4u, 3000u, 32u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        bm_lp_socp_info gi = {0};
        CHECK_OK(bm_gpu_lp_socp_f32(
                     gpu, &d, (__bridge void *)b_rp, (__bridge void *)b_ci,
                     (__bridge void *)b_v, (__bridge void *)b_atrp,
                     (__bridge void *)b_atci, (__bridge void *)b_atv,
                     (__bridge void *)b_c, (__bridge void *)b_b,
                     (__bridge void *)b_ct, (__bridge void *)b_co,
                     (__bridge void *)b_x, (__bridge void *)b_s,
                     (__bridge void *)b_y, NULL, &gi),
                 "gpu socp mixed+large");
        CHECK(gi.status == BM_LP_STATUS_OPTIMAL && gi.converged == 1u &&
                  gi.iterations < d.max_iters,
              "gpu socp optimal (it=%u/%u rp=%.2e rd=%.2e rg=%.2e cs=%.2e)",
              gi.iterations, d.max_iters, gi.primal_res, gi.dual_res,
              gi.rel_gap, gi.comp_slack);

        // GPU SOCP primal infeasible (with at == NULL!).
        {
            uint32_t irp[3] = {0u, 0u, 1u}, ici[1] = {0u};
            float iav[1] = {-1.0f}, ic[1] = {0.0f}, ib[2] = {-1.0f, 0.0f};
            uint32_t ict[1] = {BM_LP_CONE_SOC}, ico[2] = {0u, 2u};
            id<MTLBuffer> bi_rp = make_shared_buf(dev, irp, 12u);
            id<MTLBuffer> bi_ci = make_shared_buf(dev, ici, 4u);
            id<MTLBuffer> bi_av = make_shared_buf(dev, iav, 4u);
            id<MTLBuffer> bi_c = make_shared_buf(dev, ic, 4u);
            id<MTLBuffer> bi_b = make_shared_buf(dev, ib, 8u);
            id<MTLBuffer> bi_ct = make_shared_buf(dev, ict, 4u);
            id<MTLBuffer> bi_co = make_shared_buf(dev, ico, 8u);
            id<MTLBuffer> bi_x = make_shared_buf(dev, NULL, 4u);
            bm_lp_socp_desc idesc = {2u, 1u, 1u, 1u, 800u, 32u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
            bm_lp_socp_info iinfo = {0};
            CHECK_OK(bm_gpu_lp_socp_f32(
                         gpu, &idesc, (__bridge void *)bi_rp,
                         (__bridge void *)bi_ci, (__bridge void *)bi_av, NULL,
                         NULL, NULL, (__bridge void *)bi_c,
                         (__bridge void *)bi_b, (__bridge void *)bi_ct,
                         (__bridge void *)bi_co, (__bridge void *)bi_x, NULL,
                         NULL, NULL, &iinfo),
                     "gpu socp pinf at==NULL");
            CHECK(iinfo.status == BM_LP_STATUS_PRIMAL_INFEASIBLE,
                  "gpu socp pinf status=%d", (int)iinfo.status);
        }

        free(xs);
        free(zraw);
        free(ss);
        free(ys);
        free(b);
        free(c);
        csr_free(&A);
    }

    // 6) CPU & GPU overflow-to-BM_ERR_NONFINITE parity (info == NULL & != NULL)
    //    across PDLP, QP, and SOCP when initial A*x overflows float32!
    {
        uint32_t rp[2] = {0u, 1u}, ci[1] = {0u};
        float av[1] = {1.0e25f}, x0[1] = {1.0e25f};
        float c1[1] = {1.0f}, b1[1] = {1.0f};
        uint32_t ct1[1] = {BM_LP_CONE_NONNEG}, co1[2] = {0u, 1u};
        id<MTLBuffer> b_rp = make_shared_buf(dev, rp, 8u);
        id<MTLBuffer> b_ci = make_shared_buf(dev, ci, 4u);
        id<MTLBuffer> b_av = make_shared_buf(dev, av, 4u);
        id<MTLBuffer> b_c = make_shared_buf(dev, c1, 4u);
        id<MTLBuffer> b_b = make_shared_buf(dev, b1, 4u);
        id<MTLBuffer> b_ct = make_shared_buf(dev, ct1, 4u);
        id<MTLBuffer> b_co = make_shared_buf(dev, co1, 8u);
        id<MTLBuffer> b_x = make_shared_buf(dev, x0, 4u);

        bm_lp_pdlp_desc pd = {1u, 1u, 1u, 1u, 10u, 5u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.1f, 1.0f};
        bm_lp_pdlp_info pi = {0};
        CHECK(bm_cpu_lp_pdlp_f32(&pd, rp, ci, av, NULL, NULL, NULL, c1, NULL,
                                 NULL, NULL, NULL, x0, NULL, NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "cpu pdlp initial Ax overflow info==NULL");
        CHECK(bm_cpu_lp_pdlp_f32(&pd, rp, ci, av, NULL, NULL, NULL, c1, NULL,
                                 NULL, NULL, NULL, x0, NULL, NULL, &pi) ==
                  BM_ERR_NONFINITE,
              "cpu pdlp initial Ax overflow info!=NULL");
        CHECK(bm_gpu_lp_pdlp_f32(gpu, &pd, (__bridge void *)b_rp,
                                 (__bridge void *)b_ci, (__bridge void *)b_av,
                                 NULL, NULL, NULL, (__bridge void *)b_c, NULL,
                                 NULL, NULL, NULL, (__bridge void *)b_x, NULL,
                                 NULL, NULL) == BM_ERR_NONFINITE,
              "gpu pdlp initial Ax overflow info==NULL");
        CHECK(bm_gpu_lp_pdlp_f32(gpu, &pd, (__bridge void *)b_rp,
                                 (__bridge void *)b_ci, (__bridge void *)b_av,
                                 NULL, NULL, NULL, (__bridge void *)b_c, NULL,
                                 NULL, NULL, NULL, (__bridge void *)b_x, NULL,
                                 NULL, &pi) == BM_ERR_NONFINITE,
              "gpu pdlp initial Ax overflow info!=NULL");

        bm_lp_qp_desc qd = {1u, 1u, 1u, 1u, 1u, 10u, 5u, 5u, 0u, 0.5f, 1e-6f, 1.6f, 1e-4f, 1e-4f, 0.0f};
        bm_lp_qp_info qi = {0};
        float pv1[1] = {1.0f};
        id<MTLBuffer> b_pv = make_shared_buf(dev, pv1, 4u);
        CHECK(bm_cpu_lp_qp_admm_f32(&qd, rp, ci, pv1, rp, ci, av, NULL, NULL,
                                    NULL, c1, NULL, NULL, x0, NULL, NULL, NULL,
                                    NULL) == BM_ERR_NONFINITE,
              "cpu qp initial Ax overflow info==NULL");
        CHECK(bm_gpu_lp_qp_admm_f32(
                  gpu, &qd, (__bridge void *)b_rp, (__bridge void *)b_ci,
                  (__bridge void *)b_pv, (__bridge void *)b_rp,
                  (__bridge void *)b_ci, (__bridge void *)b_av, NULL, NULL,
                  NULL, (__bridge void *)b_c, NULL, NULL, (__bridge void *)b_x,
                  NULL, NULL, NULL, &qi) == BM_ERR_NONFINITE,
              "gpu qp initial Ax overflow info!=NULL");

        bm_lp_socp_desc sd = {1u, 1u, 1u, 1u, 10u, 5u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.1f, 1.0f};
        bm_lp_socp_info si = {0};
        CHECK(bm_cpu_lp_socp_f32(&sd, rp, ci, av, NULL, NULL, NULL, c1, b1, ct1,
                                 co1, x0, NULL, NULL, NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "cpu socp initial Ax overflow info==NULL");
        CHECK(bm_gpu_lp_socp_f32(gpu, &sd, (__bridge void *)b_rp,
                                 (__bridge void *)b_ci, (__bridge void *)b_av,
                                 NULL, NULL, NULL, (__bridge void *)b_c,
                                 (__bridge void *)b_b, (__bridge void *)b_ct,
                                 (__bridge void *)b_co, (__bridge void *)b_x,
                                 NULL, NULL, NULL, &si) == BM_ERR_NONFINITE,
              "gpu socp initial Ax overflow info!=NULL");
    }
    (void)q;
}

// Strict MTLStorageModePrivate matrix across ALL 4 modes and ALL 5 ops at tiny 1-elem sizes.
static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                   bm_gpu_lp *h_auto, bm_gpu_lp *h_gpu,
                                   bm_gpu_lp *h_cpu, bm_gpu_lp *h_het)
{
    bm_gpu_lp *handles[4] = {h_auto, h_gpu, h_cpu, h_het};
    const int expect_ok[4] = {1, 1, 0, 0};

    // Tiny 1x1 buffers for every op (forces AUTO to stay on GPU when private!).
    uint32_t rp1[2] = {0u, 1u}, ci1[1] = {0u}, ct1[1] = {BM_LP_CONE_NONNEG};
    float one[1] = {2.0f}, zero[1] = {0.0f}, neg1[1] = {-1.0f}, pos1[1] = {1.0f};

    // 1) Equilibrate (6 active slots: rp, ci, val, dr, dc, as).
    {
        bm_lp_equilibrate_desc d = {1u, 1u, 1u, 2u, 0u, 0u, 1e-6f, 1e8f};
        for (int slot = 0; slot < 6; slot++) {
            id<MTLBuffer> bs[6];
            bs[0] = (slot == 0) ? make_private_copy(dev, q, rp1, 8u) : make_shared_buf(dev, rp1, 8u);
            bs[1] = (slot == 1) ? make_private_copy(dev, q, ci1, 4u) : make_shared_buf(dev, ci1, 4u);
            bs[2] = (slot == 2) ? make_private_copy(dev, q, one, 4u) : make_shared_buf(dev, one, 4u);
            bs[3] = (slot == 3) ? make_private_copy(dev, q, zero, 4u) : make_shared_buf(dev, zero, 4u);
            bs[4] = (slot == 4) ? make_private_copy(dev, q, zero, 4u) : make_shared_buf(dev, zero, 4u);
            bs[5] = (slot == 5) ? make_private_copy(dev, q, zero, 4u) : make_shared_buf(dev, zero, 4u);
            for (int m = 0; m < 4; m++) {
                bm_status st = bm_gpu_lp_equilibrate_f32(
                    handles[m], &d, (__bridge void *)bs[0],
                    (__bridge void *)bs[1], (__bridge void *)bs[2],
                    (__bridge void *)bs[3], (__bridge void *)bs[4],
                    (__bridge void *)bs[5], NULL, NULL);
                CHECK(expect_ok[m] ? (st == BM_OK) : (st == BM_ERR_ARG),
                      "priv equil slot=%d mode=%d st=%d", slot, m, (int)st);
            }
            if (slot == 5) {
                float out = 0.0f;
                read_private_buf(dev, q, bs[5], &out, 4u);
                CHECK(fabsf(out - 1.0f) < 1e-4f, "priv equil out=%.4f", out);
            }
        }
    }

    // 2) Cone Project (6 active slots: types, offs, z, bl, bu, x).
    {
        bm_lp_cone_desc d = {1u, 1u, 0u, BM_LP_CONE_ZERO, 0u};
        uint32_t ctb[1] = {BM_LP_CONE_BOX};
        for (int slot = 0; slot < 6; slot++) {
            id<MTLBuffer> bs[6];
            bs[0] = (slot == 0) ? make_private_copy(dev, q, ctb, 4u) : make_shared_buf(dev, ctb, 4u);
            bs[1] = (slot == 1) ? make_private_copy(dev, q, rp1, 8u) : make_shared_buf(dev, rp1, 8u);
            bs[2] = (slot == 2) ? make_private_copy(dev, q, one, 4u) : make_shared_buf(dev, one, 4u);
            bs[3] = (slot == 3) ? make_private_copy(dev, q, neg1, 4u) : make_shared_buf(dev, neg1, 4u);
            bs[4] = (slot == 4) ? make_private_copy(dev, q, pos1, 4u) : make_shared_buf(dev, pos1, 4u);
            bs[5] = (slot == 5) ? make_private_copy(dev, q, zero, 4u) : make_shared_buf(dev, zero, 4u);
            for (int m = 0; m < 4; m++) {
                bm_status st = bm_gpu_lp_cone_project_f32(
                    handles[m], &d, (__bridge void *)bs[0],
                    (__bridge void *)bs[1], (__bridge void *)bs[2],
                    (__bridge void *)bs[3], (__bridge void *)bs[4],
                    (__bridge void *)bs[5], NULL, NULL);
                CHECK(expect_ok[m] ? (st == BM_OK) : (st == BM_ERR_ARG),
                      "priv cone slot=%d mode=%d st=%d", slot, m, (int)st);
            }
            if (slot == 5) {
                float out = 0.0f;
                read_private_buf(dev, q, bs[5], &out, 4u);
                CHECK(fabsf(out - 1.0f) < 1e-5f, "priv cone out=%.4f", out);
            }
        }
    }

    // 3) PDLP (13 active slots).
    {
        bm_lp_pdlp_desc d = {1u, 1u, 1u, 1u, 20u, 10u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        for (int slot = 0; slot < 13; slot++) {
            id<MTLBuffer> bs[13];
            for (int k = 0; k < 13; k++) {
                const void *src = (k == 0 || k == 3) ? (const void *)rp1
                                : (k == 1 || k == 4) ? (const void *)ci1
                                : (k == 2 || k == 5 || k == 6 || k == 8 || k == 10)
                                    ? (const void *)pos1
                                : (k == 7 || k == 9) ? (const void *)neg1
                                                     : (const void *)zero;
                size_t len = (k == 0 || k == 3) ? 8u : 4u;
                bs[k] = (k == slot) ? make_private_copy(dev, q, src, len)
                                    : make_shared_buf(dev, src, len);
            }
            for (int m = 0; m < 4; m++) {
                bm_status st = bm_gpu_lp_pdlp_f32(
                    handles[m], &d, (__bridge void *)bs[0],
                    (__bridge void *)bs[1], (__bridge void *)bs[2],
                    (__bridge void *)bs[3], (__bridge void *)bs[4],
                    (__bridge void *)bs[5], (__bridge void *)bs[6],
                    (__bridge void *)bs[7], (__bridge void *)bs[8],
                    (__bridge void *)bs[9], (__bridge void *)bs[10],
                    (__bridge void *)bs[11], (__bridge void *)bs[12], NULL,
                    NULL);
                CHECK(expect_ok[m] ? (st == BM_OK) : (st == BM_ERR_ARG),
                      "priv pdlp slot=%d mode=%d st=%d", slot, m, (int)st);
            }
        }
    }

    // 4) QP ADMM (15 active slots).
    {
        bm_lp_qp_desc d = {1u, 1u, 1u, 1u, 1u, 20u, 10u, 10u, 0u, 0.5f, 1e-6f, 1.6f, 1e-4f, 1e-4f, 0.0f};
        for (int slot = 0; slot < 15; slot++) {
            id<MTLBuffer> bs[15];
            for (int k = 0; k < 15; k++) {
                const void *src = (k == 0 || k == 3 || k == 6) ? (const void *)rp1
                                : (k == 1 || k == 4 || k == 7) ? (const void *)ci1
                                : (k == 2) ? (const void *)one
                                : (k == 5 || k == 8 || k == 9 || k == 11)
                                    ? (const void *)pos1
                                : (k == 10) ? (const void *)neg1
                                            : (const void *)zero;
                size_t len = (k == 0 || k == 3 || k == 6) ? 8u : 4u;
                bs[k] = (k == slot) ? make_private_copy(dev, q, src, len)
                                    : make_shared_buf(dev, src, len);
            }
            for (int m = 0; m < 4; m++) {
                bm_status st = bm_gpu_lp_qp_admm_f32(
                    handles[m], &d, (__bridge void *)bs[0],
                    (__bridge void *)bs[1], (__bridge void *)bs[2],
                    (__bridge void *)bs[3], (__bridge void *)bs[4],
                    (__bridge void *)bs[5], (__bridge void *)bs[6],
                    (__bridge void *)bs[7], (__bridge void *)bs[8],
                    (__bridge void *)bs[9], (__bridge void *)bs[10],
                    (__bridge void *)bs[11], (__bridge void *)bs[12],
                    (__bridge void *)bs[13], (__bridge void *)bs[14], NULL,
                    NULL);
                CHECK(expect_ok[m] ? (st == BM_OK) : (st == BM_ERR_ARG),
                      "priv qp slot=%d mode=%d st=%d", slot, m, (int)st);
            }
        }
    }

    // 5) SOCP (13 active slots).
    {
        bm_lp_socp_desc d = {1u, 1u, 1u, 1u, 20u, 10u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        for (int slot = 0; slot < 13; slot++) {
            id<MTLBuffer> bs[13];
            for (int k = 0; k < 13; k++) {
                const void *src = (k == 0 || k == 3 || k == 9) ? (const void *)rp1
                                : (k == 1 || k == 4) ? (const void *)ci1
                                : (k == 8) ? (const void *)ct1
                                : (k == 2 || k == 5 || k == 6 || k == 7)
                                    ? (const void *)pos1
                                    : (const void *)zero;
                size_t len = (k == 0 || k == 3 || k == 9) ? 8u : 4u;
                bs[k] = (k == slot) ? make_private_copy(dev, q, src, len)
                                    : make_shared_buf(dev, src, len);
            }
            for (int m = 0; m < 4; m++) {
                bm_status st = bm_gpu_lp_socp_f32(
                    handles[m], &d, (__bridge void *)bs[0],
                    (__bridge void *)bs[1], (__bridge void *)bs[2],
                    (__bridge void *)bs[3], (__bridge void *)bs[4],
                    (__bridge void *)bs[5], (__bridge void *)bs[6],
                    (__bridge void *)bs[7], (__bridge void *)bs[8],
                    (__bridge void *)bs[9], (__bridge void *)bs[10],
                    (__bridge void *)bs[11], (__bridge void *)bs[12], NULL,
                    NULL);
                CHECK(expect_ok[m] ? (st == BM_OK) : (st == BM_ERR_ARG),
                      "priv socp slot=%d mode=%d st=%d", slot, m, (int)st);
            }
        }
    }
}

// Single-CB 5-op composable _encode chain with off4 = 4u + 0xA5 guard canaries + summaries.
static void test_hw_encode_chain(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                 bm_gpu_lp *gpu)
{
    const size_t off4 = 4u;
    uint32_t rp[3] = {0u, 2u, 4u}, ci[4] = {0u, 1u, 0u, 1u};
    float av[4] = {1.0f, 1.0f, 2.0f, 1.0f};
    uint32_t atrp[3], atci[4];
    float atv[4];
    CHECK_OK(bm_lp_csr_transpose_f32(2u, 2u, 4u, rp, ci, av, atrp, atci, atv),
             "chain transpose");

    // 1) Equilibrate buffers
    id<MTLBuffer> e_rp = make_canary_buf(dev, rp, 12u);
    id<MTLBuffer> e_ci = make_canary_buf(dev, ci, 16u);
    id<MTLBuffer> e_v = make_canary_buf(dev, av, 16u);
    id<MTLBuffer> e_dr = make_canary_buf(dev, NULL, 8u);
    id<MTLBuffer> e_dc = make_canary_buf(dev, NULL, 8u);
    id<MTLBuffer> e_as = make_canary_buf(dev, NULL, 16u);
    id<MTLBuffer> e_sum = make_canary_buf(dev, NULL, 16u);

    // 2) Cone project buffers (RSOC dim 4)
    float cz[4] = {0.5f, 1.5f, 2.0f, -1.0f}, cref[4];
    bm_lp_cone_desc cd = {4u, 1u, 4u, BM_LP_CONE_RSOC, 0u};
    ref_cone_project_f64(&cd, NULL, NULL, cz, NULL, NULL, cref);
    id<MTLBuffer> c_z = make_canary_buf(dev, cz, 16u);
    id<MTLBuffer> c_x = make_canary_buf(dev, NULL, 16u);
    id<MTLBuffer> c_sum = make_canary_buf(dev, NULL, 16u);

    // 3) PDLP buffers (analytical 2x2 LP: x*=(2,2))
    float pc[2] = {-3.0f, -2.0f}, puc[2] = {4.0f, 6.0f}, plx[2] = {0.0f, 0.0f};
    id<MTLBuffer> p_atrp = make_canary_buf(dev, atrp, 12u);
    id<MTLBuffer> p_atci = make_canary_buf(dev, atci, 16u);
    id<MTLBuffer> p_atv = make_canary_buf(dev, atv, 16u);
    id<MTLBuffer> p_c = make_canary_buf(dev, pc, 8u);
    id<MTLBuffer> p_uc = make_canary_buf(dev, puc, 8u);
    id<MTLBuffer> p_lx = make_canary_buf(dev, plx, 8u);
    id<MTLBuffer> p_x = make_canary_buf(dev, NULL, 8u);
    id<MTLBuffer> p_y = make_canary_buf(dev, NULL, 8u);
    id<MTLBuffer> p_sum = make_canary_buf(dev, NULL, 16u);

    // 4) QP ADMM buffers (2x2 SPD diag P=[2,4], q=[-2,-8], unconstrained -> x*=(1,2))
    uint32_t qprp[3] = {0u, 1u, 2u}, qpci[2] = {0u, 1u};
    float qpv[2] = {2.0f, 4.0f}, qq[2] = {-2.0f, -8.0f};
    id<MTLBuffer> q_prp = make_canary_buf(dev, qprp, 12u);
    id<MTLBuffer> q_pci = make_canary_buf(dev, qpci, 8u);
    id<MTLBuffer> q_pv = make_canary_buf(dev, qpv, 8u);
    id<MTLBuffer> q_q = make_canary_buf(dev, qq, 8u);
    id<MTLBuffer> q_x = make_canary_buf(dev, NULL, 8u);
    id<MTLBuffer> q_sum = make_canary_buf(dev, NULL, 16u);

    // 5) SOCP buffers (1D SOC min t s.t. (t, 3, 4) in Q_3 -> t* = 5)
    uint32_t srp[4] = {0u, 1u, 1u, 1u}, sci[1] = {0u};
    float sav[1] = {-1.0f}, sc[1] = {1.0f}, sb[3] = {0.0f, 3.0f, 4.0f};
    uint32_t sct[1] = {BM_LP_CONE_SOC}, sco[2] = {0u, 3u};
    id<MTLBuffer> s_rp = make_canary_buf(dev, srp, 16u);
    id<MTLBuffer> s_ci = make_canary_buf(dev, sci, 4u);
    id<MTLBuffer> s_v = make_canary_buf(dev, sav, 4u);
    id<MTLBuffer> s_c = make_canary_buf(dev, sc, 4u);
    id<MTLBuffer> s_b = make_canary_buf(dev, sb, 12u);
    id<MTLBuffer> s_ct = make_canary_buf(dev, sct, 4u);
    id<MTLBuffer> s_co = make_canary_buf(dev, sco, 8u);
    id<MTLBuffer> s_x = make_canary_buf(dev, NULL, 4u);
    id<MTLBuffer> s_s = make_canary_buf(dev, NULL, 12u);
    id<MTLBuffer> s_y = make_canary_buf(dev, NULL, 12u);
    id<MTLBuffer> s_sum = make_canary_buf(dev, NULL, 16u);

    bm_lp_equilibrate_desc ed = {2u, 2u, 4u, 6u, 0u, 0u, 1e-6f, 1e8f};
    bm_lp_pdlp_desc pd = {2u, 2u, 4u, 1u, 2000u, 32u, 0u, 1e-5f, 1e-5f, 1e-5f, 0.0f, 0.0f};
    bm_lp_qp_desc qd = {0u, 2u, 2u, 0u, 1u, 30u, 10u, 5u, 0u, 0.5f, 1e-6f, 1.6f, 1e-5f, 1e-5f, 1e-6f};
    bm_lp_socp_desc sd = {3u, 1u, 1u, 1u, 1000u, 32u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK_OK(bm_gpu_lp_equilibrate_f32_encode(
                 gpu, (__bridge void *)cb, &ed, (__bridge void *)e_rp, off4,
                 (__bridge void *)e_ci, off4, (__bridge void *)e_v, off4,
                 (__bridge void *)e_dr, off4, (__bridge void *)e_dc, off4,
                 (__bridge void *)e_as, off4, (__bridge void *)e_sum, off4,
                 NULL),
             "encode equil");
    CHECK_OK(bm_gpu_lp_cone_project_f32_encode(
                 gpu, (__bridge void *)cb, &cd, NULL, 0u, NULL, 0u,
                 (__bridge void *)c_z, off4, NULL, 0u, NULL, 0u,
                 (__bridge void *)c_x, off4, (__bridge void *)c_sum, off4,
                 NULL),
             "encode cone");
    CHECK_OK(bm_gpu_lp_pdlp_f32_encode(
                 gpu, (__bridge void *)cb, &pd, (__bridge void *)e_rp, off4,
                 (__bridge void *)e_ci, off4, (__bridge void *)e_v, off4,
                 (__bridge void *)p_atrp, off4, (__bridge void *)p_atci, off4,
                 (__bridge void *)p_atv, off4, (__bridge void *)p_c, off4, NULL,
                 0u, (__bridge void *)p_uc, off4, (__bridge void *)p_lx, off4,
                 NULL, 0u, (__bridge void *)p_x, off4, (__bridge void *)p_y,
                 off4, (__bridge void *)p_sum, off4, NULL),
             "encode pdlp");
    CHECK_OK(bm_gpu_lp_qp_admm_f32_encode(
                 gpu, (__bridge void *)cb, &qd, (__bridge void *)q_prp, off4,
                 (__bridge void *)q_pci, off4, (__bridge void *)q_pv, off4,
                 NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u,
                 (__bridge void *)q_q, off4, NULL, 0u, NULL, 0u,
                 (__bridge void *)q_x, off4, NULL, 0u, NULL, 0u,
                 (__bridge void *)q_sum, off4, NULL),
             "encode qp");
    CHECK_OK(bm_gpu_lp_socp_f32_encode(
                 gpu, (__bridge void *)cb, &sd, (__bridge void *)s_rp, off4,
                 (__bridge void *)s_ci, off4, (__bridge void *)s_v, off4, NULL,
                 0u, NULL, 0u, NULL, 0u, (__bridge void *)s_c, off4,
                 (__bridge void *)s_b, off4, (__bridge void *)s_ct, off4,
                 (__bridge void *)s_co, off4, (__bridge void *)s_x, off4,
                 (__bridge void *)s_s, off4, (__bridge void *)s_y, off4,
                 (__bridge void *)s_sum, off4, NULL),
             "encode socp");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "5-op CB completed");

    // Verify ALL guard canaries untouched!
    CHECK(check_canaries(e_dr, 8u) && check_canaries(e_dc, 8u) &&
              check_canaries(e_as, 16u) && check_canaries(e_sum, 16u),
          "equil canaries intact");
    CHECK(check_canaries(c_x, 16u) && check_canaries(c_sum, 16u),
          "cone canaries intact");
    CHECK(check_canaries(p_x, 8u) && check_canaries(p_y, 8u) &&
              check_canaries(p_sum, 16u),
          "pdlp canaries intact");
    CHECK(check_canaries(q_x, 8u) && check_canaries(q_sum, 16u),
          "qp canaries intact");
    CHECK(check_canaries(s_x, 4u) && check_canaries(s_s, 12u) &&
              check_canaries(s_y, 12u) && check_canaries(s_sum, 16u),
          "socp canaries intact");

    // Verify outputs & summary[3] == 0.0f.
    const float *es = (const float *)((const uint8_t *)e_sum.contents + off4);
    const float *cs = (const float *)((const uint8_t *)c_sum.contents + off4);
    const float *ps = (const float *)((const uint8_t *)p_sum.contents + off4);
    const float *qs = (const float *)((const uint8_t *)q_sum.contents + off4);
    const float *ss = (const float *)((const uint8_t *)s_sum.contents + off4);
    CHECK(es[3] == 0.0f && cs[3] == 0.0f && ps[3] == 0.0f && qs[3] == 0.0f &&
              ss[3] == 0.0f,
          "all 5 summaries error_code==0");
    const float *cx = (const float *)((const uint8_t *)c_x.contents + off4);
    const float *px = (const float *)((const uint8_t *)p_x.contents + off4);
    const float *qx = (const float *)((const uint8_t *)q_x.contents + off4);
    const float *sx = (const float *)((const uint8_t *)s_x.contents + off4);
    CHECK(rel_l2_f32(cx, cref, 4u) < 1e-6, "encoded cone exact");
    CHECK(fabsf(px[0] - 2.0f) < 1e-3f && fabsf(px[1] - 2.0f) < 1e-3f,
          "encoded pdlp x=(%.4f,%.4f)", px[0], px[1]);
    CHECK(fabsf(qx[0] - 1.0f) < 1e-4f && fabsf(qx[1] - 2.0f) < 1e-4f,
          "encoded qp x=(%.4f,%.4f)", qx[0], qx[1]);
    CHECK(fabsf(sx[0] - 5.0f) < 1e-3f, "encoded socp t=%.4f", sx[0]);

    // Verify summary error codes: RANGE -> 2.0f, NONFINITE > RANGE -> 1.0f.
    uint32_t *erp_p = (uint32_t *)((uint8_t *)e_rp.contents + off4);
    float *ev_p = (float *)((uint8_t *)e_v.contents + off4);
    erp_p[0] = 9u;
    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK_OK(bm_gpu_lp_equilibrate_f32_encode(
                 gpu, (__bridge void *)cb2, &ed, (__bridge void *)e_rp, off4,
                 (__bridge void *)e_ci, off4, (__bridge void *)e_v, off4,
                 (__bridge void *)e_dr, off4, (__bridge void *)e_dc, off4,
                 (__bridge void *)e_as, off4, (__bridge void *)e_sum, off4,
                 NULL),
             "encode equil range");
    [cb2 commit];
    [cb2 waitUntilCompleted];
    CHECK(es[3] == 2.0f, "summary RANGE code=%.1f", es[3]);

    ev_p[3] = NAN;
    id<MTLCommandBuffer> cb3 = [q commandBuffer];
    CHECK_OK(bm_gpu_lp_equilibrate_f32_encode(
                 gpu, (__bridge void *)cb3, &ed, (__bridge void *)e_rp, off4,
                 (__bridge void *)e_ci, off4, (__bridge void *)e_v, off4,
                 (__bridge void *)e_dr, off4, (__bridge void *)e_dc, off4,
                 (__bridge void *)e_as, off4, (__bridge void *)e_sum, off4,
                 NULL),
             "encode equil nonfinite > range");
    [cb3 commit];
    [cb3 waitUntilCompleted];
    CHECK(es[3] == 1.0f, "summary NONFINITE > RANGE code=%.1f", es[3]);

    // Reject unaligned offset and output overlap in _encode.
    id<MTLCommandBuffer> cb4 = [q commandBuffer];
    CHECK(bm_gpu_lp_cone_project_f32_encode(
              gpu, (__bridge void *)cb4, &cd, NULL, 0u, NULL, 0u,
              (__bridge void *)c_z, 2u, NULL, 0u, NULL, 0u,
              (__bridge void *)c_x, off4, NULL, 0u, NULL) == BM_ERR_ARG,
          "unaligned offset rejected");
    CHECK(bm_gpu_lp_cone_project_f32_encode(
              gpu, (__bridge void *)cb4, &cd, NULL, 0u, NULL, 0u,
              (__bridge void *)c_z, off4, NULL, 0u, NULL, 0u,
              (__bridge void *)c_z, off4, NULL, 0u, NULL) == BM_ERR_ARG,
          "encode overlap rejected");
}

static void test_hw_hetero(id<MTLDevice> dev, bm_gpu_lp *het)
{
    uint64_t rng = 0xdeadbeef87654321ull;
    // Set-split argument checks.
    CHECK(bm_gpu_lp_set_split(NULL, 0.5f) == BM_ERR_ARG, "set_split NULL");
    CHECK(bm_gpu_lp_set_split(het, -0.1f) == BM_ERR_ARG, "set_split < 0");
    CHECK(bm_gpu_lp_set_split(het, 1.0f) == BM_ERR_ARG, "set_split >= 1");
    CHECK(bm_gpu_lp_set_split(het, NAN) == BM_ERR_ARG, "set_split NaN");

    // 1) HETERO cone_project (uniform + general, pinned 0.01/0.99, 68-call adaptive recal,
    //    and split-slice NONFINITE > RANGE).
    {
        const uint32_t nc = 2048u, dim = 8u, n = nc * dim;
        float *z = (float *)malloc(n * sizeof(float));
        float *ref = (float *)malloc(n * sizeof(float));
        for (uint32_t i = 0u; i < n; i++) z[i] = 3.0f * rng_sym(&rng);
        bm_lp_cone_desc d = {n, nc, dim, BM_LP_CONE_RSOC, 0u};
        ref_cone_project_f64(&d, NULL, NULL, z, NULL, NULL, ref);
        id<MTLBuffer> b_z = make_shared_buf(dev, z, n * 4u);
        id<MTLBuffer> b_x = make_shared_buf(dev, NULL, n * 4u);

        const float splits[2] = {0.01f, 0.99f};
        for (int s = 0; s < 2; s++) {
            CHECK_OK(bm_gpu_lp_set_split(het, splits[s]), "pin hetero split");
            bm_lp_cone_info hi = {0};
            CHECK_OK(bm_gpu_lp_cone_project_f32(
                         het, &d, NULL, NULL, (__bridge void *)b_z, NULL, NULL,
                         (__bridge void *)b_x, NULL, &hi),
                     "hetero cone pinned");
            CHECK(rel_l2_f32((const float *)b_x.contents, ref, n) < 1e-6,
                  "hetero cone split=%.2f parity", splits[s]);
        }

        // Split-slice NONFINITE > RANGE: put RANGE in GPU slice (BOX l>u) and NaN in CPU slice!
        {
            bm_lp_cone_desc bd = {n, nc, dim, BM_LP_CONE_BOX, 0u};
            id<MTLBuffer> b_l = make_shared_buf(dev, NULL, n * 4u);
            id<MTLBuffer> b_u = make_shared_buf(dev, NULL, n * 4u);
            float *lp = (float *)b_l.contents, *up = (float *)b_u.contents;
            for (uint32_t i = 0u; i < n; i++) {
                lp[i] = -1.0f;
                up[i] = 1.0f;
            }
            CHECK_OK(bm_gpu_lp_set_split(het, 0.5f), "pin 0.5 split");
            lp[0] = 5.0f;
            up[0] = -5.0f; // GPU slice RANGE
            CHECK(bm_gpu_lp_cone_project_f32(
                      het, &bd, NULL, NULL, (__bridge void *)b_z,
                      (__bridge void *)b_l, (__bridge void *)b_u,
                      (__bridge void *)b_x, NULL, NULL) == BM_ERR_RANGE,
                  "hetero GPU slice RANGE");
            ((float *)b_z.contents)[n - 1u] = NAN; // CPU slice NONFINITE
            CHECK(bm_gpu_lp_cone_project_f32(
                      het, &bd, NULL, NULL, (__bridge void *)b_z,
                      (__bridge void *)b_l, (__bridge void *)b_u,
                      (__bridge void *)b_x, NULL, NULL) == BM_ERR_NONFINITE,
                  "hetero CPU NONFINITE > GPU RANGE");
            ((float *)b_z.contents)[n - 1u] = z[n - 1u];
            lp[0] = -1.0f;
            up[0] = 1.0f;
            lp[n - 1u] = 5.0f;
            up[n - 1u] = -5.0f; // CPU slice RANGE
            ((float *)b_z.contents)[0] = NAN; // GPU slice NONFINITE
            CHECK(bm_gpu_lp_cone_project_f32(
                      het, &bd, NULL, NULL, (__bridge void *)b_z,
                      (__bridge void *)b_l, (__bridge void *)b_u,
                      (__bridge void *)b_x, NULL, NULL) == BM_ERR_NONFINITE,
                  "hetero GPU NONFINITE > CPU RANGE");
            ((float *)b_z.contents)[0] = z[0];
        }

        // HETERO general-cone CPU-slice NONFINITE > RANGE when invalid cone
        // type/dim (RSOC dim 2) in CPU slice also contains NaN in z_in!
        {
            const uint32_t gnc = 64u, gn = 256u;
            uint32_t gt[64], go[65];
            float gz[256];
            for (uint32_t c = 0u; c < gnc; c++) {
                gt[c] = BM_LP_CONE_RSOC;
                go[c] = c * 4u;
            }
            go[gnc] = gn;
            // Make last two cones in CPU slice have invalid RSOC dim 2 + 6!
            go[gnc - 1u] = gn - 6u;
            go[gnc - 2u] = gn - 8u; // cone gnc-2 has dim 2 (RSOC < 3 -> RANGE)
            for (uint32_t i = 0u; i < gn; i++) gz[i] = 1.0f;
            bm_lp_cone_desc gd = {gn, gnc, 0u, BM_LP_CONE_ZERO, 0u};
            id<MTLBuffer> mb_t = make_shared_buf(dev, gt, sizeof gt);
            id<MTLBuffer> mb_o = make_shared_buf(dev, go, sizeof go);
            id<MTLBuffer> mb_z = make_shared_buf(dev, gz, sizeof gz);
            id<MTLBuffer> mb_x = make_shared_buf(dev, NULL, sizeof gz);
            CHECK_OK(bm_gpu_lp_set_split(het, 0.5f), "general pin 0.5");
            CHECK(bm_gpu_lp_cone_project_f32(
                      het, &gd, (__bridge void *)mb_t, (__bridge void *)mb_o,
                      (__bridge void *)mb_z, NULL, NULL, (__bridge void *)mb_x,
                      NULL, NULL) == BM_ERR_RANGE,
                  "hetero general CPU slice RSOC dim 2 RANGE");
            ((float *)mb_z.contents)[gn - 8u] = NAN;
            CHECK(bm_gpu_lp_cone_project_f32(
                      het, &gd, (__bridge void *)mb_t, (__bridge void *)mb_o,
                      (__bridge void *)mb_z, NULL, NULL, (__bridge void *)mb_x,
                      NULL, NULL) == BM_ERR_NONFINITE,
                  "hetero general CPU slice NaN outranks RSOC dim 2 RANGE");
        }

        // Reset to adaptive (0.0f) and run 68 back-to-back calls with info == NULL
        // (exercises initial calibration + 64-call periodic recalibration!).
        CHECK_OK(bm_gpu_lp_set_split(het, 0.0f), "reset adaptive split");
        for (int iter = 0; iter < 68; iter++) {
            CHECK_OK(bm_gpu_lp_cone_project_f32(
                         het, &d, NULL, NULL, (__bridge void *)b_z, NULL, NULL,
                         (__bridge void *)b_x, NULL, NULL),
                     "hetero cone 68-call adaptive");
        }
        CHECK(rel_l2_f32((const float *)b_x.contents, ref, n) < 1e-6,
              "hetero cone 68-call exact");

        // Tiny problem adaptive calls exercising frac <= 0.0 CPU fallback path!
        bm_lp_cone_desc tiny = {16u, 2u, 8u, BM_LP_CONE_SOC, 0u};
        float tref[16];
        ref_cone_project_f64(&tiny, NULL, NULL, z, NULL, NULL, tref);
        id<MTLBuffer> tb_z = make_shared_buf(dev, z, 64u);
        id<MTLBuffer> tb_x = make_shared_buf(dev, NULL, 64u);
        for (int iter = 0; iter < 8; iter++) {
            CHECK_OK(bm_gpu_lp_cone_project_f32(
                         het, &tiny, NULL, NULL, (__bridge void *)tb_z, NULL,
                         NULL, (__bridge void *)tb_x, NULL, NULL),
                     "hetero tiny CPU fallback");
        }
        CHECK(rel_l2_f32((const float *)tb_x.contents, tref, 16u) < 1e-6,
              "hetero tiny CPU fallback exact");
        free(z);
        free(ref);
    }

    // 2) HETERO equilibrate (row-split with pinned 0.01/0.99 + ZERO_RUIZ).
    {
        csr_mat A;
        csr_make_banded(&A, 512u, 256u, 8u, &rng, 1);
        float *dr_r = (float *)malloc(A.m * sizeof(float));
        float *dc_r = (float *)malloc(A.n * sizeof(float));
        float *as_r = (float *)malloc(A.nnz * sizeof(float));
        bm_lp_equilibrate_desc d = {A.m, A.n, A.nnz, 8u, 1u, 0u, 1e-6f, 1e8f};
        CHECK_OK(bm_cpu_lp_equilibrate_f32(&d, A.rp, A.ci, A.val, dr_r, dc_r,
                                           as_r, NULL, NULL),
                 "hetero equil cpu ref");

        id<MTLBuffer> b_rp = make_shared_buf(dev, A.rp, (A.m + 1u) * 4u);
        id<MTLBuffer> b_ci = make_shared_buf(dev, A.ci, A.nnz * 4u);
        id<MTLBuffer> b_v = make_shared_buf(dev, A.val, A.nnz * 4u);
        id<MTLBuffer> b_dr = make_shared_buf(dev, NULL, A.m * 4u);
        id<MTLBuffer> b_dc = make_shared_buf(dev, NULL, A.n * 4u);
        id<MTLBuffer> b_as = make_shared_buf(dev, NULL, A.nnz * 4u);

        const float splits[2] = {0.01f, 0.99f};
        for (int s = 0; s < 2; s++) {
            CHECK_OK(bm_gpu_lp_set_split(het, splits[s]), "equil pin split");
            bm_lp_equilibrate_info hi = {0};
            CHECK_OK(bm_gpu_lp_equilibrate_f32(
                         het, &d, (__bridge void *)b_rp, (__bridge void *)b_ci,
                         (__bridge void *)b_v, (__bridge void *)b_dr,
                         (__bridge void *)b_dc, (__bridge void *)b_as, NULL,
                         &hi),
                     "hetero equil");
            CHECK(rel_l2_f32((const float *)b_dr.contents, dr_r, A.m) < 1e-5 &&
                      rel_l2_f32((const float *)b_dc.contents, dc_r, A.n) <
                          1e-5 &&
                      rel_l2_f32((const float *)b_as.contents, as_r, A.nnz) <
                          1e-5,
                  "hetero equil split=%.2f parity", splits[s]);
        }
        CHECK_OK(bm_gpu_lp_set_split(het, 0.0f), "equil reset adaptive");
        free(dr_r);
        free(dc_r);
        free(as_r);
        csr_free(&A);
    }

    // 3) HETERO batched PDLP + batched QP ADMM (pinned 0.50 + adaptive).
    {
        const uint32_t m = 32u, n = 64u, nb = 16u;
        csr_mat P, A;
        csr_make_spd(&P, n, &rng);
        csr_make_banded(&A, m, n, 4u, &rng, 0);
        for (uint32_t p = 0u; p < A.nnz; p++) A.val[p] *= 0.3f;
        for (uint32_t p = 0u; p < A.nnz; p++) A.at_val[p] *= 0.3f;

        float *c = (float *)malloc((size_t)nb * n * sizeof(float));
        float *lc = (float *)malloc((size_t)nb * m * sizeof(float));
        float *uc = (float *)malloc((size_t)nb * m * sizeof(float));
        float *lx = (float *)malloc((size_t)nb * n * sizeof(float));
        float *ux = (float *)malloc((size_t)nb * n * sizeof(float));
        float *xs = (float *)malloc(n * sizeof(float));
        float *ys = (float *)malloc(m * sizeof(float));
        for (uint32_t b = 0u; b < nb; b++) {
            for (uint32_t j = 0u; j < n; j++) {
                xs[j] = 0.5f + rng_u01(&rng);
                lx[b * n + j] = 0.0f;
                ux[b * n + j] = 3.0f;
            }
            for (uint32_t i = 0u; i < m; i++) {
                float ax = 0.0f;
                for (uint32_t p = A.rp[i]; p < A.rp[i + 1u]; p++) {
                    ax += A.val[p] * xs[A.ci[p]];
                }
                lc[b * m + i] = ax;
                uc[b * m + i] = ax;
                ys[i] = rng_sym(&rng);
            }
            for (uint32_t j = 0u; j < n; j++) {
                float aty = 0.0f;
                for (uint32_t p = A.at_rp[j]; p < A.at_rp[j + 1u]; p++) {
                    aty += A.at_val[p] * ys[A.at_ci[p]];
                }
                c[b * n + j] = aty;
            }
        }
        id<MTLBuffer> b_prp = make_shared_buf(dev, P.rp, (n + 1u) * 4u);
        id<MTLBuffer> b_pci = make_shared_buf(dev, P.ci, P.nnz * 4u);
        id<MTLBuffer> b_pv = make_shared_buf(dev, P.val, P.nnz * 4u);
        id<MTLBuffer> b_rp = make_shared_buf(dev, A.rp, (m + 1u) * 4u);
        id<MTLBuffer> b_ci = make_shared_buf(dev, A.ci, A.nnz * 4u);
        id<MTLBuffer> b_v = make_shared_buf(dev, A.val, A.nnz * 4u);
        id<MTLBuffer> b_atrp = make_shared_buf(dev, A.at_rp, (n + 1u) * 4u);
        id<MTLBuffer> b_atci = make_shared_buf(dev, A.at_ci, A.nnz * 4u);
        id<MTLBuffer> b_atv = make_shared_buf(dev, A.at_val, A.nnz * 4u);
        id<MTLBuffer> b_c = make_shared_buf(dev, c, (size_t)nb * n * 4u);
        id<MTLBuffer> b_lc = make_shared_buf(dev, lc, (size_t)nb * m * 4u);
        id<MTLBuffer> b_uc = make_shared_buf(dev, uc, (size_t)nb * m * 4u);
        id<MTLBuffer> b_lx = make_shared_buf(dev, lx, (size_t)nb * n * 4u);
        id<MTLBuffer> b_ux = make_shared_buf(dev, ux, (size_t)nb * n * 4u);
        id<MTLBuffer> b_x = make_shared_buf(dev, NULL, (size_t)nb * n * 4u);
        id<MTLBuffer> b_y = make_shared_buf(dev, NULL, (size_t)nb * m * 4u);
        id<MTLBuffer> b_z = make_shared_buf(dev, NULL, (size_t)nb * m * 4u);

        CHECK_OK(bm_gpu_lp_set_split(het, 0.5f), "batch pin 0.5");
        bm_lp_pdlp_desc pd = {m, n, A.nnz, nb, 2500u, 32u, 0u, 1e-4f, 1e-4f, 1e-4f, 0.0f, 0.0f};
        bm_lp_pdlp_info pi = {0};
        CHECK_OK(bm_gpu_lp_pdlp_f32(
                     het, &pd, (__bridge void *)b_rp, (__bridge void *)b_ci,
                     (__bridge void *)b_v, (__bridge void *)b_atrp,
                     (__bridge void *)b_atci, (__bridge void *)b_atv,
                     (__bridge void *)b_c, (__bridge void *)b_lc,
                     (__bridge void *)b_uc, (__bridge void *)b_lx,
                     (__bridge void *)b_ux, (__bridge void *)b_x,
                     (__bridge void *)b_y, NULL, &pi),
                 "hetero batch pdlp");
        CHECK(pi.status == BM_LP_STATUS_OPTIMAL && pi.converged_count == nb,
              "hetero batch pdlp all converged (%u/%u)", pi.converged_count, nb);

        memset(b_x.contents, 0, (size_t)nb * n * 4u);
        memset(b_y.contents, 0, (size_t)nb * m * 4u);
        memset(b_z.contents, 0, (size_t)nb * m * 4u);
        bm_lp_qp_desc qd = {m, n, P.nnz, A.nnz, nb, 800u, 30u, 20u, 0u, 0.5f, 1e-6f, 1.6f, 1e-4f, 1e-4f, 0.0f};
        bm_lp_qp_info qi = {0};
        CHECK_OK(bm_gpu_lp_qp_admm_f32(
                     het, &qd, (__bridge void *)b_prp, (__bridge void *)b_pci,
                     (__bridge void *)b_pv, (__bridge void *)b_rp,
                     (__bridge void *)b_ci, (__bridge void *)b_v,
                     (__bridge void *)b_atrp, (__bridge void *)b_atci,
                     (__bridge void *)b_atv, (__bridge void *)b_c,
                     (__bridge void *)b_lc, (__bridge void *)b_uc,
                     (__bridge void *)b_x, (__bridge void *)b_z,
                     (__bridge void *)b_y, NULL, &qi),
                 "hetero batch qp");
        CHECK(qi.status == BM_LP_STATUS_OPTIMAL && qi.converged_count == nb,
              "hetero batch qp all converged (%u/%u)", qi.converged_count, nb);

        CHECK_OK(bm_gpu_lp_set_split(het, 0.0f), "batch reset adaptive");
        free(c);
        free(lc);
        free(uc);
        free(lx);
        free(ux);
        free(xs);
        free(ys);
        csr_free(&P);
        csr_free(&A);
    }
}

typedef struct hw_stress_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_lp *gpu;
    bm_gpu_lp *het;
    int tid;
    int fails;
} hw_stress_arg;

static void *hw_stress_worker(void *arg)
{
    @autoreleasepool {
        hw_stress_arg *a = (hw_stress_arg *)arg;
        uint64_t rng = 0x999999991ull * (uint64_t)(a->tid + 1);
        const uint32_t nc = 256u, dim = 8u, n = nc * dim;
        float *z = (float *)malloc(n * sizeof(float));
        float *ref = (float *)malloc(n * sizeof(float));
        for (uint32_t i = 0u; i < n; i++) z[i] = 2.0f * rng_sym(&rng);
        bm_lp_cone_desc cd = {n, nc, dim, BM_LP_CONE_SOC, 0u};
        ref_cone_project_f64(&cd, NULL, NULL, z, NULL, NULL, ref);
        id<MTLBuffer> bz = make_shared_buf(a->dev, z, n * 4u);
        id<MTLBuffer> bx = make_shared_buf(a->dev, NULL, n * 4u);
        id<MTLBuffer> bsum = make_shared_buf(a->dev, NULL, 16u);

        for (int it = 0; it < 4; it++) {
            if (bm_gpu_lp_cone_project_f32(a->gpu, &cd, NULL, NULL,
                                           (__bridge void *)bz, NULL, NULL,
                                           (__bridge void *)bx, NULL,
                                           NULL) != BM_OK ||
                rel_l2_f32((const float *)bx.contents, ref, n) > 1e-5) {
                a->fails++;
            }
            if (bm_gpu_lp_cone_project_f32(a->het, &cd, NULL, NULL,
                                           (__bridge void *)bz, NULL, NULL,
                                           (__bridge void *)bx, NULL,
                                           NULL) != BM_OK ||
                rel_l2_f32((const float *)bx.contents, ref, n) > 1e-5) {
                a->fails++;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_lp_cone_project_f32_encode(
                    a->gpu, (__bridge void *)cb, &cd, NULL, 0u, NULL, 0u,
                    (__bridge void *)bz, 0u, NULL, 0u, NULL, 0u,
                    (__bridge void *)bx, 0u, (__bridge void *)bsum, 0u,
                    NULL) != BM_OK) {
                a->fails++;
            } else {
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted ||
                    ((const float *)bsum.contents)[3] != 0.0f ||
                    rel_l2_f32((const float *)bx.contents, ref, n) > 1e-5) {
                    a->fails++;
                }
            }
        }
        free(z);
        free(ref);
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                bm_gpu_lp *gpu, bm_gpu_lp *het)
{
    pthread_t th[4];
    hw_stress_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev;
        args[i].q = q;
        args[i].gpu = gpu;
        args[i].het = het;
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, hw_stress_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "hw stress worker %d fails=%d", i,
              args[i].fails);
    }
}

static int run_hw(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "SKIP: no Metal device\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "create command queue");

        // Handle creation validation.
        bm_gpu_lp *bad = NULL;
        CHECK(bm_gpu_lp_create(NULL, NULL, BM_LP_GPU, NULL, NULL, 0u) ==
                  BM_ERR_ARG,
              "create NULL out");
        CHECK(bm_gpu_lp_create(NULL, NULL, (bm_lp_mode)99, &bad, NULL, 0u) ==
                  BM_ERR_ARG,
              "create bad mode");

        char msg[256] = {0};
        bm_gpu_lp *h_auto = NULL, *h_gpu = NULL, *h_cpu = NULL, *h_het = NULL;
        CHECK_OK(bm_gpu_lp_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_LP_AUTO, &h_auto, msg, sizeof msg),
                 "create AUTO");
        CHECK_OK(bm_gpu_lp_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_LP_GPU, &h_gpu, msg, sizeof msg),
                 "create GPU");
        CHECK_OK(bm_gpu_lp_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_LP_CPU, &h_cpu, msg, sizeof msg),
                 "create CPU");
        CHECK_OK(bm_gpu_lp_create((__bridge void *)dev, (__bridge void *)q,
                                  BM_LP_HETERO, &h_het, msg, sizeof msg),
                 "create HETERO");
        if (h_auto && h_gpu && h_cpu && h_het) {
            test_hw_gpu_parity(dev, q, h_gpu);
            test_hw_private_matrix(dev, q, h_auto, h_gpu, h_cpu, h_het);
            test_hw_encode_chain(dev, q, h_gpu);
            test_hw_hetero(dev, h_het);
            test_hw_tsan_stress(dev, q, h_gpu, h_het);
        }
        bm_gpu_lp_free(h_auto);
        bm_gpu_lp_free(h_gpu);
        bm_gpu_lp_free(h_cpu);
        bm_gpu_lp_free(h_het);
    }
    return g_fails ? 1 : 0;
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        int rc = run_hw();
        if (rc == 0) printf("lp_hw: PASS\n");
        return rc;
    }
    test_descriptors_and_errors();
    test_cpu_equilibrate();
    test_cpu_pdlp();
    test_cpu_qp_admm();
    test_cpu_cone_project();
    test_cpu_socp();
    test_cpu_tsan_stress();
    if (g_fails == 0) printf("test_lp: PASS\n");
    return g_fails ? 1 : 0;
}
