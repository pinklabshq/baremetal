// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <limits.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/eda.h>

static _Atomic int g_failures = 0;
static _Atomic int g_pass = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
            atomic_fetch_add(&g_failures, 1);                                  \
        } else {                                                               \
            atomic_fetch_add(&g_pass, 1);                                      \
        }                                                                      \
    } while (0)

#define CHECK_OK(st, fmt, ...)                                                 \
    do {                                                                       \
        bm_status _s = (st);                                                   \
        if (_s != BM_OK) {                                                     \
            fprintf(stderr, "FAIL [%s:%d]: " fmt " returned %d\n", __FILE__,   \
                    __LINE__, ##__VA_ARGS__, (int)_s);                         \
            atomic_fetch_add(&g_failures, 1);                                  \
        } else {                                                               \
            atomic_fetch_add(&g_pass, 1);                                      \
        }                                                                      \
    } while (0)

#define EDA_TEST_PI 3.14159265358979323846264338327950288

// ---------------------------------------------------------------------------
// Deterministic PRNG & Independent Pure-Double Reference Evaluators
// ---------------------------------------------------------------------------

typedef struct rng64 {
    uint64_t s;
} rng64;

static uint64_t rng_u64(rng64 *r)
{
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return x * 2685821657736338717ull;
}

static double rng_u01(rng64 *r)
{
    return (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

static uint32_t rng_range(rng64 *r, uint32_t hi)
{
    return (uint32_t)(rng_u64(r) % (uint64_t)hi);
}

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double da = (double)a[i], db = (double)b[i];
        const double d = da - db;
        e2 += d * d;
        r2 += db * db;
    }
    return sqrt(e2) / (sqrt(r2) + 1.0e-30);
}

static double rel_l2_f32_d(const float *a, const double *b, size_t n)
{
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)a[i] - b[i];
        e2 += d * d;
        r2 += b[i] * b[i];
    }
    return sqrt(e2) / (sqrt(r2) + 1.0e-30);
}

static double max_abs_f32(const float *a, const float *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

// Pure-double Pillar 1 reference
static void ref_hpwl_grad_d(const bm_eda_hpwl_desc *d, const uint32_t *net_ptr,
                            const uint32_t *pin_cell, const float *pin_ox,
                            const float *pin_oy, const float *net_w,
                            const float *cx, const float *cy, double *gx_out,
                            double *gy_out, double *hpwl_out,
                            double *smooth_out)
{
    for (uint32_t i = 0u; i < d->n_cells; i++) {
        gx_out[i] = 0.0;
        gy_out[i] = 0.0;
    }
    double th = 0.0, ts = 0.0;
    const double g = (double)d->gamma;
    for (uint32_t e = 0u; e < d->n_nets; e++) {
        const uint32_t p0 = net_ptr[e], p1 = net_ptr[e + 1u];
        const double we = net_w ? (double)net_w[e] : 1.0;
        if (p1 - p0 <= 1u || we == 0.0) continue;
        double xmn = DBL_MAX, xmx = -DBL_MAX, ymn = DBL_MAX, ymx = -DBL_MAX;
        for (uint32_t p = p0; p < p1; p++) {
            const uint32_t c = pin_cell[p];
            const double xp = (double)cx[c] + (pin_ox ? (double)pin_ox[p] : 0.0);
            const double yp = (double)cy[c] + (pin_oy ? (double)pin_oy[p] : 0.0);
            if (xp < xmn) xmn = xp;
            if (xp > xmx) xmx = xp;
            if (yp < ymn) ymn = yp;
            if (yp > ymx) ymx = yp;
        }
        const double hx = xmx - xmn, hy = ymx - ymn;
        double sxp = 0.0, sxm = 0.0, nxp = 0.0, nxm = 0.0;
        double syp = 0.0, sym = 0.0, nyp = 0.0, nym = 0.0;
        for (uint32_t p = p0; p < p1; p++) {
            const uint32_t c = pin_cell[p];
            const double xp = (double)cx[c] + (pin_ox ? (double)pin_ox[p] : 0.0);
            const double yp = (double)cy[c] + (pin_oy ? (double)pin_oy[p] : 0.0);
            const double epx = exp((xp - xmx) / g);
            const double emx = exp((xmn - xp) / g);
            const double epy = exp((yp - ymx) / g);
            const double emy = exp((ymn - yp) / g);
            sxp += epx;
            sxm += emx;
            syp += epy;
            sym += emy;
            if (d->model == BM_EDA_WL_WA) {
                nxp += (xp - xmx) * epx;
                nxm += (xp - xmn) * emx;
                nyp += (yp - ymx) * epy;
                nym += (yp - ymn) * emy;
            }
        }
        th += we * (hx + hy);
        double muxp = 0.0, muxm = 0.0, muyp = 0.0, muym = 0.0;
        if (d->model == BM_EDA_WL_WA) {
            muxp = nxp / sxp;
            muxm = nxm / sxm;
            muyp = nyp / syp;
            muym = nym / sym;
            ts += we * ((hx + muxp - muxm) + (hy + muyp - muym));
        } else {
            ts += we * ((hx + g * (log(sxp) + log(sxm))) +
                        (hy + g * (log(syp) + log(sym))));
        }
        for (uint32_t p = p0; p < p1; p++) {
            const uint32_t c = pin_cell[p];
            const double xp = (double)cx[c] + (pin_ox ? (double)pin_ox[p] : 0.0);
            const double yp = (double)cy[c] + (pin_oy ? (double)pin_oy[p] : 0.0);
            const double epx = exp((xp - xmx) / g);
            const double emx = exp((xmn - xp) / g);
            const double epy = exp((yp - ymx) / g);
            const double emy = exp((ymn - yp) / g);
            double gx, gy;
            if (d->model == BM_EDA_WL_WA) {
                gx = (epx / sxp) * (1.0 + ((xp - xmx) - muxp) / g) -
                     (emx / sxm) * (1.0 - ((xp - xmn) - muxm) / g);
                gy = (epy / syp) * (1.0 + ((yp - ymx) - muyp) / g) -
                     (emy / sym) * (1.0 - ((yp - ymn) - muym) / g);
            } else {
                gx = epx / sxp - emx / sxm;
                gy = epy / syp - emy / sym;
            }
            gx_out[c] += we * gx;
            gy_out[c] += we * gy;
        }
    }
    *hpwl_out = th;
    *smooth_out = ts;
}

// Pure-double Pillar 2 exact electrostatic energy for variational FD force proof
static void ref_hat_1d_d(double x_lo, double x_hi, double b, uint32_t m,
                         double *w)
{
    for (uint32_t u = 0u; u < m; u++) w[u] = 0.0;
    double tL = x_lo / b, tR = x_hi / b;
    if (tL < 0.0) tL = 0.0;
    if (tR > (double)m) tR = (double)m;
    if (tR <= tL) return;
    if (tL < 0.5) {
        const double hi = tR < 0.5 ? tR : 0.5;
        if (hi > tL) w[0] += (hi - tL) * b;
    }
    for (uint32_t j = 0u; j + 1u < m; j++) {
        const double f0 = (double)j + 0.5, f1 = f0 + 1.0;
        const double a = (tL > f0 ? tL : f0) - f0;
        const double bb = (tR < f1 ? tR : f1) - f0;
        if (bb > a) {
            const double d = bb - a, mid = 0.5 * (a + bb);
            w[j] += d * (1.0 - mid) * b;
            w[j + 1u] += d * mid * b;
        }
    }
    const double rw = (double)m - 0.5;
    if (tR > rw) {
        const double lo = tL > rw ? tL : rw;
        if (tR > lo) w[m - 1u] += (tR - lo) * b;
    }
}

static double ref_elec_energy_d(uint32_t nc, uint32_t mx, uint32_t my,
                                double die_w, double die_h, const double *cx,
                                const double *cy, const float *cw,
                                const float *ch, const float *fix)
{
    const double bx = die_w / (double)mx, by = die_h / (double)my;
    const double ba = bx * by;
    double rho[256], tmp[256];
    for (uint32_t k = 0u; k < mx * my; k++) rho[k] = fix ? (double)fix[k] : 0.0;
    double wx[32], wy[32];
    for (uint32_t i = 0u; i < nc; i++) {
        ref_hat_1d_d(cx[i], cx[i] + (double)cw[i], bx, mx, wx);
        ref_hat_1d_d(cy[i], cy[i] + (double)ch[i], by, my, wy);
        for (uint32_t v = 0u; v < my; v++) {
            for (uint32_t u = 0u; u < mx; u++) {
                rho[v * mx + u] += (wx[u] * wy[v]) / ba;
            }
        }
    }
    // Exact 2D DCT-II -> Parseval energy sum_{k != 0} (alpha_kx*alpha_ky) * |X[k]|^2 / lam_k
    for (uint32_t v = 0u; v < my; v++) {
        for (uint32_t kx = 0u; kx < mx; kx++) {
            double s = 0.0;
            for (uint32_t u = 0u; u < mx; u++) {
                s += rho[v * mx + u] *
                     cos(EDA_TEST_PI * (double)kx * ((double)u + 0.5) / (double)mx);
            }
            tmp[v * mx + kx] = s;
        }
    }
    double e_acc = 0.0;
    for (uint32_t kx = 0u; kx < mx; kx++) {
        const double sx = sin(EDA_TEST_PI * (double)kx / (2.0 * (double)mx));
        const double lx = (4.0 * sx * sx) / (bx * bx);
        const double ax = (kx == 0u ? 1.0 : 2.0) / (double)mx;
        for (uint32_t ky = 0u; ky < my; ky++) {
            if (kx == 0u && ky == 0u) continue;
            double s = 0.0;
            for (uint32_t v = 0u; v < my; v++) {
                s += tmp[v * mx + kx] *
                     cos(EDA_TEST_PI * (double)ky * ((double)v + 0.5) / (double)my);
            }
            const double sy = sin(EDA_TEST_PI * (double)ky / (2.0 * (double)my));
            const double lam = lx + (4.0 * sy * sy) / (by * by);
            const double ay = (ky == 0u ? 1.0 : 2.0) / (double)my;
            e_acc += (ax * ay) * (s * s) / lam;
        }
    }
    return 0.5 * ba * e_acc;
}

// Pure-double Pillar 4 Abacus reference
static bm_status ref_legalize_d(const bm_eda_legalize_desc *d,
                                const uint32_t *row_ptr,
                                const float *row_bounds, const float *x_init,
                                const float *cw, const float *cwt,
                                double *x_out, double *l1_out,
                                double *quad_out, double *max_out)
{
    double tl1 = 0.0, tq = 0.0, tmd = 0.0;
    for (uint32_t r = 0u; r < d->n_rows; r++) {
        const uint32_t c0 = row_ptr[r], c1 = row_ptr[r + 1u];
        const uint32_t m = c1 - c0;
        if (m == 0u) continue;
        const double xmin =
            row_bounds ? (double)row_bounds[2u * r] : (double)d->x_min;
        const double xmax =
            row_bounds ? (double)row_bounds[2u * r + 1u] : (double)d->x_max;
        double wtot = 0.0;
        for (uint32_t k = 0u; k < m; k++) wtot += (double)cw[c0 + k];
        if (wtot > xmax - xmin) return BM_ERR_RANGE;

        uint32_t *cf = (uint32_t *)malloc(m * sizeof(uint32_t));
        uint32_t *cl = (uint32_t *)malloc(m * sizeof(uint32_t));
        double *ce = (double *)malloc(m * sizeof(double));
        double *cq = (double *)malloc(m * sizeof(double));
        double *cww = (double *)malloc(m * sizeof(double));
        double *cx = (double *)malloc(m * sizeof(double));
        uint32_t sp = 0u;
        const double sw = (double)d->site_width;
        if (sw == 0.0) {
            double pf = 0.0;
            for (uint32_t k = 0u; k < m; k++) {
                const uint32_t idx = c0 + k;
                const double wt = cwt ? (double)cwt[idx] : 1.0;
                const double zi = (double)x_init[idx] - pf;
                cf[sp] = k; cl[sp] = k; ce[sp] = wt; cq[sp] = wt * zi;
                cx[sp] = zi; sp++;
                while (sp >= 2u && cx[sp - 2u] > cx[sp - 1u]) {
                    cl[sp - 2u] = cl[sp - 1u];
                    ce[sp - 2u] += ce[sp - 1u];
                    cq[sp - 2u] += cq[sp - 1u];
                    cx[sp - 2u] = cq[sp - 2u] / ce[sp - 2u];
                    sp--;
                }
                pf += (double)cw[idx];
            }
            const double yhi = xmax - wtot;
            double pf2 = 0.0;
            for (uint32_t c = 0u; c < sp; c++) {
                double yc = cx[c];
                if (yc < xmin) yc = xmin;
                if (yc > yhi) yc = yhi;
                for (uint32_t k = cf[c]; k <= cl[c]; k++) {
                    x_out[c0 + k] = yc + pf2;
                    pf2 += (double)cw[c0 + k];
                }
            }
        } else {
            for (uint32_t k = 0u; k < m; k++) {
                const uint32_t idx = c0 + k;
                const double wt = cwt ? (double)cwt[idx] : 1.0;
                const double wi = (double)cw[idx];
                const double his = xmin + floor((xmax - xmin - wi) / sw) * sw;
                double xs = xmin + floor(((double)x_init[idx] - xmin) / sw + 0.5) * sw;
                if (xs < xmin) xs = xmin;
                if (xs > his) xs = his;
                cf[sp] = k; cl[sp] = k; ce[sp] = wt;
                cq[sp] = wt * (double)x_init[idx]; cww[sp] = wi; cx[sp] = xs;
                sp++;
                while (sp >= 2u && cx[sp - 2u] + cww[sp - 2u] > cx[sp - 1u]) {
                    const double wp = cww[sp - 2u];
                    cl[sp - 2u] = cl[sp - 1u];
                    ce[sp - 2u] += ce[sp - 1u];
                    cq[sp - 2u] += cq[sp - 1u] - ce[sp - 1u] * wp;
                    cww[sp - 2u] += cww[sp - 1u];
                    const double opt = cq[sp - 2u] / ce[sp - 2u];
                    const double hic =
                        xmin + floor((xmax - xmin - cww[sp - 2u]) / sw) * sw;
                    double xn = xmin + floor((opt - xmin) / sw + 0.5) * sw;
                    if (xn < xmin) xn = xmin;
                    if (xn > hic) xn = hic;
                    cx[sp - 2u] = xn;
                    sp--;
                }
            }
            for (uint32_t c = 0u; c < sp; c++) {
                double off = 0.0;
                for (uint32_t k = cf[c]; k <= cl[c]; k++) {
                    x_out[c0 + k] = cx[c] + off;
                    off += (double)cw[c0 + k];
                }
            }
        }
        for (uint32_t k = 0u; k < m; k++) {
            const uint32_t idx = c0 + k;
            const double dd = fabs(x_out[idx] - (double)x_init[idx]);
            const double wt = cwt ? (double)cwt[idx] : 1.0;
            tl1 += dd;
            tq += wt * dd * dd;
            if (dd > tmd) tmd = dd;
        }
        free(cf); free(cl); free(ce); free(cq); free(cww); free(cx);
    }
    *l1_out = tl1;
    *quad_out = tq;
    *max_out = tmd;
    return BM_OK;
}

// Pure-double Pillar 5 STA reference
static void ref_sta_d(const bm_eda_sta_desc *d, const uint32_t *lp,
                      const uint32_t *lpin, const uint32_t *ip,
                      const uint32_t *is, const uint32_t *op,
                      const uint32_t *od, const uint32_t *oe,
                      const bm_eda_sta_arc *arcs,
                      const bm_eda_sta_corner *crns, const float *slew,
                      const float *pil, const float *pie, const float *por,
                      const float *poh, double *al_o, double *ae_o,
                      double *rl_o, double *re_o, double *ss_o, double *sh_o,
                      double *cm_o)
{
    for (uint32_t s = 0u; s < d->n_corners; s++) {
        const bm_eda_sta_corner *c = &crns[s];
        const size_t off = (size_t)s * d->n_pins;
        double *al = al_o + off, *ae = ae_o + off;
        double *rl = rl_o + off, *re = re_o + off;
        double *ss = ss_o + off, *sh = sh_o + off;
        for (uint32_t l = 0u; l < d->n_levels; l++) {
            for (uint32_t k = lp[l]; k < lp[l + 1u]; k++) {
                const uint32_t v = lpin[k];
                const uint32_t e0 = ip[v], e1 = ip[v + 1u];
                if (e0 == e1) {
                    al[v] = pil ? (double)pil[v] : 0.0;
                    ae[v] = pie ? (double)pie[v] : 0.0;
                } else {
                    double amx = -DBL_MAX, amn = DBL_MAX;
                    for (uint32_t e = e0; e < e1; e++) {
                        const uint32_t u = is[e];
                        const bm_eda_sta_arc *a = &arcs[e];
                        const double su = slew ? (double)slew[u] : 0.0;
                        const double dw = (double)a->r_drv * (double)a->c_wire +
                                          (double)a->rc_pi;
                        const double dg = (double)a->d0 +
                                          (double)a->k_cap * (double)a->c_load +
                                          (double)a->k_slew *
                                              ((double)c->slew_scale * su);
                        const double dmax = (double)c->delay_scale_late * dg +
                                            (double)c->rc_scale_late * dw;
                        const double dmin =
                            (double)a->early_ratio *
                            ((double)c->delay_scale_early * dg +
                             (double)c->rc_scale_early * dw);
                        if (al[u] + dmax > amx) amx = al[u] + dmax;
                        if (ae[u] + dmin < amn) amn = ae[u] + dmin;
                    }
                    al[v] = amx;
                    ae[v] = amn;
                }
            }
        }
        double ws = DBL_MAX, ts = 0.0, wh = DBL_MAX, th = 0.0;
        for (uint32_t l = d->n_levels; l > 0u; l--) {
            for (uint32_t k = lp[l - 1u]; k < lp[l]; k++) {
                const uint32_t u = lpin[k];
                const uint32_t o0 = op[u], o1 = op[u + 1u];
                if (o0 == o1) {
                    rl[u] = ((double)c->clock_period - (double)c->setup_margin) -
                            (por ? (double)por[u] : 0.0);
                    re[u] = (double)c->hold_margin + (poh ? (double)poh[u] : 0.0);
                } else {
                    const double su = slew ? (double)slew[u] : 0.0;
                    double rmn = DBL_MAX, rmx = -DBL_MAX;
                    for (uint32_t j = o0; j < o1; j++) {
                        const uint32_t v = od[j];
                        const bm_eda_sta_arc *a = &arcs[oe[j]];
                        const double dw = (double)a->r_drv * (double)a->c_wire +
                                          (double)a->rc_pi;
                        const double dg = (double)a->d0 +
                                          (double)a->k_cap * (double)a->c_load +
                                          (double)a->k_slew *
                                              ((double)c->slew_scale * su);
                        const double dmax = (double)c->delay_scale_late * dg +
                                            (double)c->rc_scale_late * dw;
                        const double dmin =
                            (double)a->early_ratio *
                            ((double)c->delay_scale_early * dg +
                             (double)c->rc_scale_early * dw);
                        if (rl[v] - dmax < rmn) rmn = rl[v] - dmax;
                        if (re[v] - dmin > rmx) rmx = re[v] - dmin;
                    }
                    rl[u] = rmn;
                    re[u] = rmx;
                }
                ss[u] = rl[u] - al[u];
                sh[u] = ae[u] - re[u];
                if (ss[u] < ws) ws = ss[u];
                if (ss[u] < 0.0) ts += ss[u];
                if (sh[u] < wh) wh = sh[u];
                if (sh[u] < 0.0) th += sh[u];
            }
        }
        cm_o[s * 4u + 0u] = ws;
        cm_o[s * 4u + 1u] = ts;
        cm_o[s * 4u + 2u] = wh;
        cm_o[s * 4u + 3u] = th;
    }
}

// Verify exact global-routing path connectivity, grid containment, and exact
// per-edge usage conservation against h_usage / v_usage / totals.
static void verify_route_solution(const bm_eda_route_desc *d,
                                  const bm_eda_route_net *nets,
                                  const uint32_t *hc, const uint32_t *vc,
                                  const uint32_t *hu, const uint32_t *vu,
                                  const bm_eda_route_path *paths,
                                  const uint32_t *totals, const char *tag)
{
    const uint32_t nh = d->gy * (d->gx - 1u);
    const uint32_t nv = (d->gy - 1u) * d->gx;
    uint32_t *chu = (uint32_t *)calloc(nh, sizeof(uint32_t));
    uint32_t *cvu = (uint32_t *)calloc(nv, sizeof(uint32_t));
    uint64_t sum_len = 0ull;
    int ok_conn = 1;
    for (uint32_t i = 0u; i < d->n_nets; i++) {
        const bm_eda_route_net n = nets[i];
        const bm_eda_route_path p = paths[i];
        uint32_t x = n.x0, y = n.y0, steps = 0u;
        if (p.kind == BM_EDA_ROUTE_TRIVIAL) {
            if (n.x0 != n.x1 || n.y0 != n.y1 || p.length != 0u) ok_conn = 0;
        } else {
            uint32_t wp_x[4], wp_y[4];
            uint32_t nwp = 0u;
            wp_x[nwp] = n.x0; wp_y[nwp] = n.y0; nwp++;
            if (p.kind == BM_EDA_ROUTE_L_HV) {
                wp_x[nwp] = n.x1; wp_y[nwp] = n.y0; nwp++;
            } else if (p.kind == BM_EDA_ROUTE_L_VH) {
                wp_x[nwp] = n.x0; wp_y[nwp] = n.y1; nwp++;
            } else if (p.kind == BM_EDA_ROUTE_Z_HVH ||
                       p.kind == BM_EDA_ROUTE_C_HVH) {
                if (p.bend_x >= d->gx) ok_conn = 0;
                wp_x[nwp] = p.bend_x; wp_y[nwp] = n.y0; nwp++;
                wp_x[nwp] = p.bend_x; wp_y[nwp] = n.y1; nwp++;
            } else if (p.kind == BM_EDA_ROUTE_Z_VHV ||
                       p.kind == BM_EDA_ROUTE_C_VHV) {
                if (p.bend_y >= d->gy) ok_conn = 0;
                wp_x[nwp] = n.x0; wp_y[nwp] = p.bend_y; nwp++;
                wp_x[nwp] = n.x1; wp_y[nwp] = p.bend_y; nwp++;
            } else {
                ok_conn = 0;
            }
            wp_x[nwp] = n.x1; wp_y[nwp] = n.y1; nwp++;
            for (uint32_t w = 1u; w < nwp && ok_conn; w++) {
                const uint32_t tx = wp_x[w], ty = wp_y[w];
                if (tx != x && ty != y) { ok_conn = 0; break; }
                while (x != tx) {
                    const uint32_t nx = tx > x ? x + 1u : x - 1u;
                    const uint32_t ex = nx < x ? nx : x;
                    chu[(size_t)y * (d->gx - 1u) + ex]++;
                    x = nx;
                    steps++;
                }
                while (y != ty) {
                    const uint32_t ny = ty > y ? y + 1u : y - 1u;
                    const uint32_t ey = ny < y ? ny : y;
                    cvu[(size_t)ey * d->gx + x]++;
                    y = ny;
                    steps++;
                }
            }
            if (x != n.x1 || y != n.y1 || steps != p.length) ok_conn = 0;
            const uint32_t manh = (n.x1 > n.x0 ? n.x1 - n.x0 : n.x0 - n.x1) +
                                  (n.y1 > n.y0 ? n.y1 - n.y0 : n.y0 - n.y1);
            if (p.length < manh) ok_conn = 0;
        }
        sum_len += p.length;
    }
    CHECK(ok_conn, "%s: route path connectivity & Manhattan lower bound", tag);
    int usage_eq = 1;
    uint64_t wl_u = 0ull, ov_u = 0ull;
    for (uint32_t e = 0u; e < nh; e++) {
        if (hu[e] != chu[e]) usage_eq = 0;
        wl_u += hu[e];
        if (hu[e] > hc[e]) ov_u += (hu[e] - hc[e]);
    }
    for (uint32_t e = 0u; e < nv; e++) {
        if (vu[e] != cvu[e]) usage_eq = 0;
        wl_u += vu[e];
        if (vu[e] > vc[e]) ov_u += (vu[e] - vc[e]);
    }
    CHECK(usage_eq, "%s: exact edge usage conservation", tag);
    const uint64_t twl = ((uint64_t)totals[1] << 32) | (uint64_t)totals[0];
    const uint64_t tov = ((uint64_t)totals[3] << 32) | (uint64_t)totals[2];
    CHECK(twl == sum_len && twl == wl_u, "%s: total WL %llu vs %llu vs %llu",
          tag, (unsigned long long)twl, (unsigned long long)sum_len,
          (unsigned long long)wl_u);
    CHECK(tov == ov_u, "%s: total overflow %llu vs %llu", tag,
          (unsigned long long)tov, (unsigned long long)ov_u);
    free(chu);
    free(cvu);
}

// Synthetic CSR netlist builder (includes optional giant clock nets)
static void build_netlist(rng64 *r, uint32_t n_cells, uint32_t n_nets,
                          uint32_t giant_deg, float die_w, float die_h,
                          uint32_t **np_out, uint32_t **pc_out,
                          float **ox_out, float **oy_out, float **nw_out,
                          float **cx_out, float **cy_out, uint32_t *n_pins_out)
{
    uint32_t *np = (uint32_t *)malloc(((size_t)n_nets + 1u) * sizeof(uint32_t));
    float *nw = (float *)malloc(n_nets * sizeof(float));
    float *cx = (float *)malloc(n_cells * sizeof(float));
    float *cy = (float *)malloc(n_cells * sizeof(float));
    for (uint32_t i = 0u; i < n_cells; i++) {
        cx[i] = (float)(rng_u01(r) * (double)die_w * 0.9 + 0.05 * (double)die_w);
        cy[i] = (float)(rng_u01(r) * (double)die_h * 0.9 + 0.05 * (double)die_h);
    }
    np[0] = 0u;
    for (uint32_t e = 0u; e < n_nets; e++) {
        uint32_t deg = 2u + rng_range(r, 6u);
        if (giant_deg > 0u && e == 0u) deg = giant_deg;
        else if (giant_deg > 0u && e == n_nets / 2u) deg = giant_deg / 2u;
        if (deg > n_cells) deg = n_cells;
        np[e + 1u] = np[e] + deg;
        nw[e] = (float)(0.25 + 2.0 * rng_u01(r));
    }
    const uint32_t n_pins = np[n_nets];
    uint32_t *pc = (uint32_t *)malloc(n_pins * sizeof(uint32_t));
    float *ox = (float *)malloc(n_pins * sizeof(float));
    float *oy = (float *)malloc(n_pins * sizeof(float));
    for (uint32_t p = 0u; p < n_pins; p++) {
        pc[p] = rng_range(r, n_cells);
        ox[p] = (float)((rng_u01(r) - 0.5) * 0.4);
        oy[p] = (float)((rng_u01(r) - 0.5) * 0.4);
    }
    *np_out = np;
    *pc_out = pc;
    *ox_out = ox;
    *oy_out = oy;
    *nw_out = nw;
    *cx_out = cx;
    *cy_out = cy;
    *n_pins_out = n_pins;
}

// Synthetic levelized STA DAG builder
static void build_sta_dag(rng64 *r, uint32_t n_pins, uint32_t n_levels,
                          uint32_t n_corners, uint32_t **lp_o,
                          uint32_t **lpin_o, uint32_t **ip_o, uint32_t **is_o,
                          uint32_t **op_o, uint32_t **od_o, uint32_t **oe_o,
                          bm_eda_sta_arc **arcs_o, bm_eda_sta_corner **crns_o,
                          float **slew_o, float **pil_o, float **pie_o,
                          float **por_o, float **poh_o, uint32_t *n_edges_o)
{
    uint32_t *lvl_of = (uint32_t *)malloc(n_pins * sizeof(uint32_t));
    uint32_t *lvl_start =
        (uint32_t *)malloc(((size_t)n_levels + 1u) * sizeof(uint32_t));
    for (uint32_t l = 0u; l <= n_levels; l++) {
        lvl_start[l] = (uint32_t)(((uint64_t)n_pins * l) / n_levels);
    }
    for (uint32_t l = 0u; l < n_levels; l++) {
        for (uint32_t v = lvl_start[l]; v < lvl_start[l + 1u]; v++) {
            lvl_of[v] = l;
        }
    }
    uint32_t *ip = (uint32_t *)malloc(((size_t)n_pins + 1u) * sizeof(uint32_t));
    ip[0] = 0u;
    for (uint32_t v = 0u; v < n_pins; v++) {
        const uint32_t lv = lvl_of[v];
        const uint32_t deg = lv == 0u ? 0u : (1u + rng_range(r, 3u));
        ip[v + 1u] = ip[v] + deg;
    }
    const uint32_t n_edges = ip[n_pins];
    uint32_t *is = (uint32_t *)malloc(n_edges * sizeof(uint32_t));
    bm_eda_sta_arc *arcs =
        (bm_eda_sta_arc *)malloc(n_edges * sizeof(bm_eda_sta_arc));
    for (uint32_t v = 0u; v < n_pins; v++) {
        const uint32_t lv = lvl_of[v];
        if (lv == 0u) continue;
        const uint32_t lo_l = lv > 2u ? lv - 2u : 0u;
        const uint32_t src_lo = lvl_start[lo_l];
        const uint32_t src_hi = lvl_start[lv];
        for (uint32_t e = ip[v]; e < ip[v + 1u]; e++) {
            is[e] = src_lo + rng_range(r, src_hi - src_lo);
            arcs[e].d0 = (float)(10.0 + 30.0 * rng_u01(r));
            arcs[e].k_slew = (float)(0.05 + 0.25 * rng_u01(r));
            arcs[e].k_cap = (float)(0.5 + 1.5 * rng_u01(r));
            arcs[e].c_load = (float)(1.0 + 8.0 * rng_u01(r));
            arcs[e].r_drv = (float)(0.5 + 2.5 * rng_u01(r));
            arcs[e].c_wire = (float)(0.5 + 4.0 * rng_u01(r));
            arcs[e].rc_pi = (float)(0.2 + 1.5 * rng_u01(r));
            arcs[e].early_ratio = (float)(0.70 + 0.25 * rng_u01(r));
        }
    }
    uint32_t *op = (uint32_t *)malloc(((size_t)n_pins + 1u) * sizeof(uint32_t));
    uint32_t *od = (uint32_t *)malloc(n_edges * sizeof(uint32_t));
    uint32_t *oe = (uint32_t *)malloc(n_edges * sizeof(uint32_t));
    CHECK_OK(bm_eda_sta_build_rev_csr(n_pins, n_edges, ip, is, op, od, oe),
             "build_rev_csr");
    uint32_t *lp = (uint32_t *)malloc(((size_t)n_pins + 1u) * sizeof(uint32_t));
    uint32_t *lpin = (uint32_t *)malloc(n_pins * sizeof(uint32_t));
    uint32_t actual_lvls = 0u;
    CHECK_OK(bm_eda_sta_toposort_levels(n_pins, n_edges, ip, is,
                                        &actual_lvls, lp, lpin),
             "toposort_levels");
    CHECK(actual_lvls >= 1u && actual_lvls <= n_levels, "topo levels %u",
          actual_lvls);
    // Shrink lp to actual_lvls + 1 (keep pointer; caller uses actual_lvls via lp)
    bm_eda_sta_corner *crns =
        (bm_eda_sta_corner *)malloc(n_corners * sizeof(bm_eda_sta_corner));
    for (uint32_t s = 0u; s < n_corners; s++) {
        const float sc = 0.85f + 0.05f * (float)s;
        crns[s].delay_scale_late = sc;
        crns[s].delay_scale_early = 0.80f * sc;
        crns[s].rc_scale_late = 0.90f + 0.04f * (float)s;
        crns[s].rc_scale_early = 0.75f * crns[s].rc_scale_late;
        crns[s].slew_scale = 0.95f + 0.02f * (float)s;
        crns[s].clock_period = 220.0f + 10.0f * (float)s;
        crns[s].setup_margin = 12.0f;
        crns[s].hold_margin = 4.0f;
    }
    float *slew = (float *)malloc(n_pins * sizeof(float));
    float *pil = (float *)malloc(n_pins * sizeof(float));
    float *pie = (float *)malloc(n_pins * sizeof(float));
    float *por = (float *)malloc(n_pins * sizeof(float));
    float *poh = (float *)malloc(n_pins * sizeof(float));
    for (uint32_t v = 0u; v < n_pins; v++) {
        slew[v] = (float)(2.0 + 10.0 * rng_u01(r));
        pil[v] = (float)(5.0 * rng_u01(r));
        pie[v] = (float)(2.0 * rng_u01(r));
        por[v] = (float)(8.0 * rng_u01(r));
        poh[v] = (float)(3.0 * rng_u01(r));
    }
    free(lvl_of);
    free(lvl_start);
    *lp_o = lp;
    *lpin_o = lpin;
    *ip_o = ip;
    *is_o = is;
    *op_o = op;
    *od_o = od;
    *oe_o = oe;
    *arcs_o = arcs;
    *crns_o = crns;
    *slew_o = slew;
    *pil_o = pil;
    *pie_o = pie;
    *por_o = por;
    *poh_o = poh;
    *n_edges_o = n_edges;
    // Store actual_lvls? Wait: return it in lp[n_pins] no, scan lp! Let's compute
    // actual_lvls cleanly by returning via a helper or adjusting n_levels.
    // Even simpler: actual_lvls is where lp[l] == n_pins for smallest l!
}

static uint32_t find_n_levels(const uint32_t *lp, uint32_t n_pins)
{
    uint32_t l = 1u;
    while (lp[l] < n_pins) l++;
    return l;
}

// ---------------------------------------------------------------------------
// CPU Test 1: Validation, Helpers & Strict NONFINITE > RANGE Priority
// ---------------------------------------------------------------------------

static void test_cpu_validation_and_priority(void)
{
    // Descriptor checks
    bm_eda_params bad_p = {BM_EDA_MAX_THREADS + 1u, 0u};
    CHECK(bm_eda_params_check(&bad_p) == BM_ERR_RANGE, "bad threads");
    bm_eda_params bad_f = {1u, 1u};
    CHECK(bm_eda_params_check(&bad_f) == BM_ERR_ARG, "bad params flags");

    bm_eda_hpwl_desc hd = {4u, 2u, 4u, BM_EDA_WL_WA, NAN, 0u};
    CHECK(bm_eda_hpwl_desc_check(&hd) == BM_ERR_NONFINITE, "hpwl gamma NaN");
    hd.gamma = -1.0f;
    CHECK(bm_eda_hpwl_desc_check(&hd) == BM_ERR_RANGE, "hpwl gamma <= 0");

    bm_eda_density_desc dd = {4u, 12u, 16u, 100.0f, 100.0f, 0.8f, 0u};
    CHECK(bm_eda_density_desc_check(&dd) == BM_ERR_RANGE, "density non-pow2");
    dd.mx = 16u;
    dd.die_w = INFINITY;
    CHECK(bm_eda_density_desc_check(&dd) == BM_ERR_NONFINITE, "density Inf");

    bm_eda_place_desc pd = {4u, 2u, 4u, 16u, 16u, 2u, BM_EDA_WL_WA,
                            100.0f, 100.0f, 1.0f, 0.8f, 1.0f, 1.05f, 1.0f,
                            0.1f, 5.0f, 0u};
    CHECK(bm_eda_place_desc_check(&pd) == BM_OK, "valid place desc");
    pd.min_step = 6.0f;
    CHECK(bm_eda_place_desc_check(&pd) == BM_ERR_RANGE, "min > max step");
    pd.gamma = NAN;
    CHECK(bm_eda_place_desc_check(&pd) == BM_ERR_NONFINITE, "place NaN > RANGE");

    bm_eda_legalize_desc ld = {2u, 4u, 10.0f, 5.0f, 0.0f, 0u};
    CHECK(bm_eda_legalize_desc_check(&ld) == BM_ERR_RANGE, "leg xmax <= xmin");
    ld.site_width = NAN;
    CHECK(bm_eda_legalize_desc_check(&ld) == BM_ERR_NONFINITE, "leg NaN > RANGE");

    bm_eda_sta_desc sd = {4u, 2u, 2u, 0u, 0u};
    CHECK(bm_eda_sta_desc_check(&sd) == BM_ERR_RANGE, "sta 0 corners");

    bm_eda_route_desc rd = {8u, 8u, 4u, 4u, 2u, 2u, 8u, 8u, 64u, 32u, 0u};
    CHECK(bm_eda_route_desc_check(&rd) == BM_OK, "valid route desc");
    rd.gx = 1u;
    CHECK(bm_eda_route_desc_check(&rd) == BM_ERR_RANGE, "route gx < 2");

    // Cycle detection in toposort helper
    {
        const uint32_t ip[4] = {0u, 1u, 2u, 3u};
        const uint32_t is[3] = {2u, 0u, 1u}; // 0->1->2->0 cycle
        uint32_t op[4], od[3], oe[3], lp[4], lpin[3], nl = 0u;
        CHECK_OK(bm_eda_sta_build_rev_csr(3u, 3u, ip, is, op, od, oe),
                 "rev csr cycle");
        CHECK(bm_eda_sta_toposort_levels(3u, 3u, ip, is, &nl, lp, lpin) ==
                  BM_ERR_RANGE,
              "toposort rejects cycle");
    }

    // Strict NONFINITE > RANGE priority across float-input ops (info NULL & non-NULL)
    for (int with_info = 0; with_info < 2; with_info++) {
        bm_eda_info inf_s;
        bm_eda_info *inf = with_info ? &inf_s : NULL;

        // Pillar 1: out-of-range pin_cell[0] + NaN cx[3]
        {
            bm_eda_hpwl_desc d = {4u, 2u, 4u, BM_EDA_WL_WA, 1.0f, 0u};
            uint32_t np[3] = {0u, 2u, 4u};
            uint32_t pc[4] = {99u, 1u, 2u, 3u}; // RANGE at idx 0
            float nw[2] = {-1.0f, 1.0f};        // RANGE
            float cx[4] = {1.0f, 2.0f, 3.0f, NAN};
            float cy[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            float gx[4], gy[4], tot[2];
            CHECK(bm_cpu_eda_hpwl_grad_f32(&d, np, pc, NULL, NULL, nw, cx, cy,
                                           gx, gy, NULL, NULL, tot, NULL, inf) ==
                      BM_ERR_NONFINITE,
                  "cpu pillar1 NONFINITE > RANGE (%d)", with_info);
            cx[3] = 4.0f;
            CHECK(bm_cpu_eda_hpwl_grad_f32(&d, np, pc, NULL, NULL, nw, cx, cy,
                                           gx, gy, NULL, NULL, tot, NULL, inf) ==
                      BM_ERR_RANGE,
                  "cpu pillar1 RANGE (%d)", with_info);
            // Pointer overlap rejection
            CHECK(bm_cpu_eda_hpwl_grad_f32(&d, np, pc, NULL, NULL, nw, cx, cy,
                                           cx, gy, NULL, NULL, tot, NULL, inf) ==
                      BM_ERR_ARG,
                  "cpu pillar1 overlap");
        }

        // Pillar 2: negative cell_w[0] + Inf cell_x[3]
        {
            bm_eda_density_desc d = {4u, 8u, 8u, 10.0f, 10.0f, 0.8f, 0u};
            float cx[4] = {1.0f, 2.0f, 3.0f, INFINITY};
            float cy[4] = {1.0f, 2.0f, 3.0f, 4.0f};
            float cw[4] = {-1.0f, 1.0f, 1.0f, 1.0f};
            float ch[4] = {1.0f, 1.0f, 1.0f, 1.0f};
            float fx[4], fy[4], tot[4];
            CHECK(bm_cpu_eda_density_efield_f32(&d, cx, cy, cw, ch, NULL, NULL,
                                                NULL, NULL, NULL, fx, fy, tot,
                                                NULL, inf) == BM_ERR_NONFINITE,
                  "cpu pillar2 NONFINITE > RANGE (%d)", with_info);
            cx[3] = 4.0f;
            CHECK(bm_cpu_eda_density_efield_f32(&d, cx, cy, cw, ch, NULL, NULL,
                                                NULL, NULL, NULL, fx, fy, tot,
                                                NULL, inf) == BM_ERR_RANGE,
                  "cpu pillar2 RANGE (%d)", with_info);
        }

        // Pillar 3: bad pin_cell + NaN ch
        {
            bm_eda_place_desc d = {4u, 2u, 4u, 8u, 8u, 2u, BM_EDA_WL_WA,
                                   10.0f, 10.0f, 1.0f, 0.8f, 1.0f, 1.05f, 0.5f,
                                   0.1f, 2.0f, 0u};
            uint32_t np[3] = {0u, 2u, 4u}, pc[4] = {99u, 1u, 2u, 3u};
            float xi[4] = {1, 2, 3, 4}, yi[4] = {1, 2, 3, 4};
            float cw[4] = {1, 1, 1, 1}, ch[4] = {1, 1, 1, NAN};
            float xo[4], yo[4], met[4];
            CHECK(bm_cpu_eda_place_step_f32(&d, np, pc, NULL, NULL, NULL, xi,
                                            yi, cw, ch, NULL, xo, yo, met, NULL,
                                            inf) == BM_ERR_NONFINITE,
                  "cpu pillar3 NONFINITE > RANGE (%d)", with_info);
            ch[3] = 1.0f;
            CHECK(bm_cpu_eda_place_step_f32(&d, np, pc, NULL, NULL, NULL, xi,
                                            yi, cw, ch, NULL, xo, yo, met, NULL,
                                            inf) == BM_ERR_RANGE,
                  "cpu pillar3 RANGE (%d)", with_info);
        }

        // Pillar 4: bad row_ptr + NaN cell_x_init
        {
            bm_eda_legalize_desc d = {2u, 4u, 0.0f, 10.0f, 0.0f, 0u};
            uint32_t rp[3] = {0u, 5u, 4u}; // RANGE
            float xi[4] = {1, 2, 3, NAN}, cw[4] = {1, 1, 1, 1};
            float xo[4], tot[3];
            CHECK(bm_cpu_eda_legalize_rows_f32(&d, rp, NULL, xi, cw, NULL, xo,
                                               tot, NULL, inf) ==
                      BM_ERR_NONFINITE,
                  "cpu pillar4 NONFINITE > RANGE (%d)", with_info);
            xi[3] = 4.0f;
            CHECK(bm_cpu_eda_legalize_rows_f32(&d, rp, NULL, xi, cw, NULL, xo,
                                               tot, NULL, inf) == BM_ERR_RANGE,
                  "cpu pillar4 RANGE (%d)", with_info);
        }

        // Pillar 5: invalid level table + NaN corner
        {
            bm_eda_sta_desc d = {2u, 1u, 1u, 1u, 0u};
            uint32_t lp[2] = {0u, 2u}, lpin[2] = {0u, 1u};
            uint32_t ip[3] = {0u, 0u, 1u}, is[1] = {0u};
            uint32_t op[3] = {0u, 1u, 1u}, od[1] = {1u}, oe[1] = {0u};
            bm_eda_sta_arc a = {10, 0.1f, 1, 1, 1, 1, 1, 0.8f};
            bm_eda_sta_corner c = {1, 0.8f, 1, 0.8f, 1, NAN, 1, 1};
            float ss[2], sh[2], cm[4];
            CHECK(bm_cpu_eda_sta_propagate_f32(
                      &d, lp, lpin, ip, is, op, od, oe, &a, &c, NULL, NULL,
                      NULL, NULL, NULL, NULL, NULL, NULL, NULL, ss, sh, cm,
                      NULL, inf) == BM_ERR_NONFINITE,
                  "cpu pillar5 NONFINITE > RANGE (%d)", with_info);
            c.clock_period = 100.0f;
            CHECK(bm_cpu_eda_sta_propagate_f32(
                      &d, lp, lpin, ip, is, op, od, oe, &a, &c, NULL, NULL,
                      NULL, NULL, NULL, NULL, NULL, NULL, NULL, ss, sh, cm,
                      NULL, inf) == BM_ERR_RANGE,
                  "cpu pillar5 invalid level table RANGE (%d)", with_info);
        }

        // Pillar 6: out-of-bounds net coordinate
        {
            bm_eda_route_desc d = {4u, 4u, 2u, 1u, 1u, 1u, 4u, 4u, 64u, 32u, 0u};
            bm_eda_route_net net = {0u, 0u, 4u, 1u}; // x1 == gx -> RANGE
            uint32_t hc[12], vc[12], hu[12], vu[12], tot[4];
            for (int k = 0; k < 12; k++) { hc[k] = 4u; vc[k] = 4u; }
            bm_eda_route_path p;
            CHECK(bm_cpu_eda_global_route_u32(&d, &net, hc, vc, hu, vu, &p, tot,
                                              NULL, inf) == BM_ERR_RANGE,
                  "cpu pillar6 RANGE (%d)", with_info);
        }
    }
}

// ---------------------------------------------------------------------------
// CPU Test 2: Pillar 1 (HPWL, WA/LSE Gradient, Finite-Diff, Limit, 1e±30)
// ---------------------------------------------------------------------------

static void test_cpu_pillar1_hpwl_grad(void)
{
    rng64 rng = {0x1640001ull};
    uint32_t *np, *pc, n_pins = 0u;
    float *ox, *oy, *nw, *cx, *cy;
    const uint32_t nc = 600u, nn = 420u;
    build_netlist(&rng, nc, nn, 384u, 200.0f, 180.0f, &np, &pc, &ox, &oy, &nw,
                  &cx, &cy, &n_pins);

    float *gx1 = (float *)malloc(nc * sizeof(float));
    float *gy1 = (float *)malloc(nc * sizeof(float));
    float *gx10 = (float *)malloc(nc * sizeof(float));
    float *gy10 = (float *)malloc(nc * sizeof(float));
    float *nh = (float *)malloc(nn * sizeof(float));
    float *ns = (float *)malloc(nn * sizeof(float));
    double *rgx = (double *)malloc(nc * sizeof(double));
    double *rgy = (double *)malloc(nc * sizeof(double));

    for (int m = 0; m < 2; m++) {
        bm_eda_hpwl_desc d = {nc, nn, n_pins,
                              m == 0 ? BM_EDA_WL_WA : BM_EDA_WL_LSE, 4.0f, 0u};
        bm_eda_params p1 = {1u, 0u}, p10 = {10u, 0u};
        bm_eda_info i1, i10;
        float t1[2], t10[2];
        CHECK_OK(bm_cpu_eda_hpwl_grad_f32(&d, np, pc, ox, oy, nw, cx, cy, gx1,
                                          gy1, nh, ns, t1, &p1, &i1),
                 "cpu pillar1 1T m=%d", m);
        CHECK_OK(bm_cpu_eda_hpwl_grad_f32(&d, np, pc, ox, oy, nw, cx, cy, gx10,
                                          gy10, NULL, NULL, t10, &p10, &i10),
                 "cpu pillar1 10T m=%d", m);
        double rh = 0.0, rs = 0.0;
        ref_hpwl_grad_d(&d, np, pc, ox, oy, nw, cx, cy, rgx, rgy, &rh, &rs);
        CHECK(fabs(i1.total_hpwl - rh) / (rh + 1e-12) < 1e-6,
              "cpu pillar1 hpwl ref m=%d", m);
        CHECK(fabs(i1.total_smooth_wl - rs) / (rs + 1e-12) < 1e-6,
              "cpu pillar1 smooth ref m=%d", m);
        CHECK(rel_l2_f32_d(gx1, rgx, nc) < 1e-6 &&
                  rel_l2_f32_d(gy1, rgy, nc) < 1e-6,
              "cpu pillar1 grad ref m=%d", m);
        CHECK(rel_l2_f32(gx1, gx10, nc) < 1e-6 &&
                  rel_l2_f32(gy1, gy10, nc) < 1e-6,
              "cpu pillar1 1T==10T m=%d", m);
        double sum_nh = 0.0, sum_ns = 0.0;
        for (uint32_t e = 0u; e < nn; e++) {
            sum_nh += (double)nh[e];
            sum_ns += (double)ns[e];
        }
        CHECK(fabs(sum_nh - rh) / rh < 1e-5 && fabs(sum_ns - rs) / rs < 1e-5,
              "cpu pillar1 per-net sums m=%d", m);
    }

    // Central finite-difference check on EVERY cell of a 24-cell, 30-net graph
    {
        rng64 r2 = {0x164fd1ull};
        uint32_t *fnp, *fpc, fpins = 0u;
        float *fox, *foy, *fnw, *fcx, *fcy;
        build_netlist(&r2, 24u, 30u, 0u, 20.0f, 20.0f, &fnp, &fpc, &fox, &foy,
                      &fnw, &fcx, &fcy, &fpins);
        float fgx[24], fgy[24], ftot[2];
        double dgx[24], dgy[24];
        for (int m = 0; m < 2; m++) {
            bm_eda_hpwl_desc fd = {24u, 30u, fpins,
                                   m == 0 ? BM_EDA_WL_WA : BM_EDA_WL_LSE, 2.0f,
                                   0u};
            CHECK_OK(bm_cpu_eda_hpwl_grad_f32(&fd, fnp, fpc, fox, foy, fnw, fcx,
                                              fcy, fgx, fgy, NULL, NULL, ftot,
                                              NULL, NULL),
                     "fd pillar1 m=%d", m);
            const double eps = 1.0e-4;
            double max_err = 0.0;
            for (uint32_t c = 0u; c < 24u; c++) {
                float px[24], py[24];
                memcpy(px, fcx, sizeof px);
                memcpy(py, fcy, sizeof py);
                double hp, sp, hm, sm;
                // Use pure-double objective for clean central finite difference
                // without float32 cancellation
                double x_orig = (double)fcx[c], y_orig = (double)fcy[c];
                // Perturb in float? Better: evaluate ref_hpwl_grad_d with
                // exact perturbed coordinates!
                px[c] = (float)(x_orig + eps);
                ref_hpwl_grad_d(&fd, fnp, fpc, fox, foy, fnw, px, fcy, dgx, dgy,
                                &hp, &sp);
                px[c] = (float)(x_orig - eps);
                ref_hpwl_grad_d(&fd, fnp, fpc, fox, foy, fnw, px, fcy, dgx, dgy,
                                &hm, &sm);
                const double dx_act =
                    (double)(float)(x_orig + eps) - (double)(float)(x_orig - eps);
                const double fdx = (sp - sm) / dx_act;
                const double ex = fabs((double)fgx[c] - fdx);
                if (ex > max_err) max_err = ex;

                py[c] = (float)(y_orig + eps);
                ref_hpwl_grad_d(&fd, fnp, fpc, fox, foy, fnw, fcx, py, dgx, dgy,
                                &hp, &sp);
                py[c] = (float)(y_orig - eps);
                ref_hpwl_grad_d(&fd, fnp, fpc, fox, foy, fnw, fcx, py, dgx, dgy,
                                &hm, &sm);
                const double dy_act =
                    (double)(float)(y_orig + eps) - (double)(float)(y_orig - eps);
                const double fdy = (sp - sm) / dy_act;
                const double ey = fabs((double)fgy[c] - fdy);
                if (ey > max_err) max_err = ey;
            }
            CHECK(max_err < 1.0e-3, "cpu pillar1 fd grad m=%d max_err=%g", m,
                  max_err);
        }
        // Asymptotic limit: gamma -> 0+ gives WA -> exact HPWL
        bm_eda_hpwl_desc lim_d = {24u, 30u, fpins, BM_EDA_WL_WA, 1.0e-4f, 0u};
        bm_eda_info lim_i;
        CHECK_OK(bm_cpu_eda_hpwl_grad_f32(&lim_d, fnp, fpc, fox, foy, fnw, fcx,
                                          fcy, fgx, fgy, NULL, NULL, ftot, NULL,
                                          &lim_i),
                 "cpu pillar1 WA limit");
        CHECK(fabs(lim_i.total_smooth_wl - lim_i.total_hpwl) /
                      (lim_i.total_hpwl + 1e-12) <
                  1e-5,
              "cpu pillar1 WA gamma->0 exact HPWL");

        // Extreme dynamic range 1e-30f and 1e30f
        const float scales[2] = {1.0e-30f, 1.0e30f};
        for (int si = 0; si < 2; si++) {
            const float sc = scales[si];
            float scx[24], scy[24], sox[256], soy[256];
            for (uint32_t i = 0u; i < 24u; i++) {
                scx[i] = fcx[i] * sc;
                scy[i] = fcy[i] * sc;
            }
            for (uint32_t p = 0u; p < fpins; p++) {
                sox[p] = fox[p] * sc;
                soy[p] = foy[p] * sc;
            }
            bm_eda_hpwl_desc sd = {24u, 30u, fpins, BM_EDA_WL_WA, 2.0f * sc, 0u};
            bm_eda_info sinf;
            CHECK_OK(bm_cpu_eda_hpwl_grad_f32(&sd, fnp, fpc, sox, soy, fnw, scx,
                                              scy, fgx, fgy, NULL, NULL, ftot,
                                              NULL, &sinf),
                     "cpu pillar1 extreme scale %g", (double)sc);
            CHECK(isfinite(ftot[0]) && isfinite(ftot[1]) && ftot[0] > 0.0f,
                  "cpu pillar1 extreme finite %g", (double)sc);
            for (uint32_t i = 0u; i < 24u; i++) {
                CHECK(isfinite(fgx[i]) && isfinite(fgy[i]),
                      "cpu pillar1 extreme grad finite");
            }
        }
        free(fnp); free(fpc); free(fox); free(foy); free(fnw); free(fcx); free(fcy);
    }

    free(np); free(pc); free(ox); free(oy); free(nw); free(cx); free(cy);
    free(gx1); free(gy1); free(gx10); free(gy10); free(nh); free(ns);
    free(rgx); free(rgy);
}

// ---------------------------------------------------------------------------
// CPU Test 3: Pillar 2 (Neumann Poisson Eigenmode, Residual, Variational FD)
// ---------------------------------------------------------------------------

static void test_cpu_pillar2_density_efield(void)
{
    // 1. Exact single-cosine Neumann eigenmode + 5-pt discrete residual + zero-mean gauge
    {
        const uint32_t mx = 32u, my = 64u, nb = mx * my;
        const float die_w = 128.0f, die_h = 192.0f;
        const double bx = (double)die_w / (double)mx;
        const double by = (double)die_h / (double)my;
        float *fix = (float *)malloc(nb * sizeof(float));
        float *rho = (float *)malloc(nb * sizeof(float));
        float *phi = (float *)malloc(nb * sizeof(float));
        float *ex = (float *)malloc(nb * sizeof(float));
        float *ey = (float *)malloc(nb * sizeof(float));
        float tot[4];
        const uint32_t modes[3][2] = {{1u, 0u}, {0u, 3u}, {5u, 7u}};
        for (int mi = 0; mi < 3; mi++) {
            const uint32_t kx = modes[mi][0], ky = modes[mi][1];
            for (uint32_t v = 0u; v < my; v++) {
                const double cy = cos(EDA_TEST_PI * (double)ky * ((double)v + 0.5) / (double)my);
                for (uint32_t u = 0u; u < mx; u++) {
                    const double cx = cos(EDA_TEST_PI * (double)kx * ((double)u + 0.5) / (double)mx);
                    fix[v * mx + u] = (float)(cx * cy);
                }
            }
            bm_eda_density_desc d = {0u, mx, my, die_w, die_h, 0.8f,
                                     BM_EDA_DENSITY_SIGNED_FIXED};
            CHECK_OK(bm_cpu_eda_density_efield_f32(&d, NULL, NULL, NULL, NULL,
                                                   fix, rho, phi, ex, ey, NULL,
                                                   NULL, tot, NULL, NULL),
                     "cpu pillar2 eigenmode %u,%u", kx, ky);
            const double sx = sin(EDA_TEST_PI * (double)kx / (2.0 * (double)mx));
            const double sy = sin(EDA_TEST_PI * (double)ky / (2.0 * (double)my));
            const double lam = (4.0 * sx * sx) / (bx * bx) +
                               (4.0 * sy * sy) / (by * by);
            double max_eig_err = 0.0, mean_phi = 0.0, max_res = 0.0, max_ex_err = 0.0;
            for (uint32_t v = 0u; v < my; v++) {
                for (uint32_t u = 0u; u < mx; u++) {
                    const uint32_t k = v * mx + u;
                    const double exp_phi = (double)fix[k] / lam;
                    const double er = fabs((double)phi[k] - exp_phi) / (1.0 / lam);
                    if (er > max_eig_err) max_eig_err = er;
                    mean_phi += (double)phi[k];
                    // 5-point discrete Neumann Laplacian
                    const double pC = (double)phi[k];
                    const double pL = u > 0u ? (double)phi[k - 1u] : pC;
                    const double pR = u + 1u < mx ? (double)phi[k + 1u] : pC;
                    const double pD = v > 0u ? (double)phi[k - mx] : pC;
                    const double pU = v + 1u < my ? (double)phi[k + mx] : pC;
                    const double neg_lap = -(pL - 2.0 * pC + pR) / (bx * bx) -
                                           (pD - 2.0 * pC + pU) / (by * by);
                    const double res = fabs(neg_lap - (double)fix[k]);
                    if (res > max_res) max_res = res;
                    if (u + 1u < mx) {
                        const double ex_ref = -(pR - pC) / bx;
                        const double eer = fabs((double)ex[k] - ex_ref) / (1.0 / (lam * bx) + 1.0);
                        if (eer > max_ex_err) max_ex_err = eer;
                    }
                }
            }
            CHECK(max_eig_err < 1.0e-5, "pillar2 eigen %u,%u err=%g", kx, ky, max_eig_err);
            CHECK(fabs(mean_phi) / (double)nb < 1.0e-5, "pillar2 zero-mean %u,%u", kx, ky);
            CHECK(max_res < 3.0e-5, "pillar2 5pt residual %u,%u res=%g", kx, ky, max_res);
            CHECK(max_ex_err < 1.0e-5, "pillar2 spectral Ex exact %u,%u err=%g", kx, ky, max_ex_err);
        }

        // Uniform density -> zero potential & zero cell force
        for (uint32_t k = 0u; k < nb; k++) fix[k] = 0.75f;
        float cx[4] = {10.0f, 40.0f, 70.0f, 100.0f};
        float cy[4] = {20.0f, 60.0f, 110.0f, 150.0f};
        float cw[4] = {32.0f, 32.0f, 32.0f, 32.0f};
        float ch[4] = {48.0f, 48.0f, 48.0f, 48.0f};
        // First purely uniform fixed_density with n_cells = 0
        bm_eda_density_desc du = {0u, mx, my, die_w, die_h, 0.8f, 0u};
        CHECK_OK(bm_cpu_eda_density_efield_f32(&du, NULL, NULL, NULL, NULL, fix,
                                               rho, phi, ex, ey, NULL, NULL,
                                               tot, NULL, NULL),
                 "pillar2 uniform rho");
        double max_p = 0.0;
        for (uint32_t k = 0u; k < nb; k++) {
            max_p = fmax(max_p, fmax(fabs((double)phi[k]),
                                     fmax(fabs((double)ex[k]), fabs((double)ey[k]))));
        }
        CHECK(max_p < 1.0e-6, "pillar2 uniform -> zero phi/E (%g)", max_p);

        // 4 full-tile cells tiling the entire die uniformly -> exact zero force!
        float tx[4] = {0.0f, 64.0f, 0.0f, 64.0f};
        float ty[4] = {0.0f, 0.0f, 96.0f, 96.0f};
        float tw[4] = {64.0f, 64.0f, 64.0f, 64.0f};
        float th[4] = {96.0f, 96.0f, 96.0f, 96.0f};
        float fx[4], fy[4];
        bm_eda_density_desc dt = {4u, mx, my, die_w, die_h, 0.8f, 0u};
        CHECK_OK(bm_cpu_eda_density_efield_f32(&dt, tx, ty, tw, th, NULL, rho,
                                               phi, ex, ey, fx, fy, tot, NULL,
                                               NULL),
                 "pillar2 tiled uniform cells");
        for (int i = 0; i < 4; i++) {
            CHECK(fabsf(fx[i]) < 1.0e-5f && fabsf(fy[i]) < 1.0e-5f,
                  "pillar2 tiled uniform force==0 i=%d (%g,%g)", i, (double)fx[i],
                  (double)fy[i]);
        }
        (void)cx; (void)cy; (void)cw; (void)ch;
        free(fix); free(rho); free(phi); free(ex); free(ey);
    }

    // 2. Exact variational central finite-difference force verification + area conservation + 1T==10T
    {
        rng64 rng = {0x164d2ull};
        const uint32_t nc = 16u, mx = 16u, my = 16u, nb = mx * my;
        const float die_w = 32.0f, die_h = 32.0f;
        float cx[16], cy[16], cw[16], ch[16], fx[16], fy[16], fx10[16], fy10[16];
        float fix[256], rho[256], tot[4], tot10[4];
        for (uint32_t k = 0u; k < nb; k++) {
            fix[k] = (k % 17u == 0u) ? 0.35f : 0.0f; // macro/dark-node blocks
        }
        double sum_cell_area = 0.0;
        for (uint32_t i = 0u; i < nc; i++) {
            // Mix tiny sub-bin cells (0.1*bx), normal cells, and multi-bin cells
            cw[i] = (i == 0u) ? 0.2f : (float)(0.8 + 3.2 * rng_u01(&rng));
            ch[i] = (i == 1u) ? 0.2f : (float)(0.8 + 3.2 * rng_u01(&rng));
            cx[i] = (float)(1.0 + (double)(die_w - cw[i] - 2.0f) * rng_u01(&rng));
            cy[i] = (float)(1.0 + (double)(die_h - ch[i] - 2.0f) * rng_u01(&rng));
            sum_cell_area += (double)cw[i] * (double)ch[i];
        }
        bm_eda_density_desc d = {nc, mx, my, die_w, die_h, 0.5f, 0u};
        bm_eda_params p1 = {1u, 0u}, p10 = {10u, 0u};
        bm_eda_info i1, i10;
        CHECK_OK(bm_cpu_eda_density_efield_f32(&d, cx, cy, cw, ch, fix, rho,
                                               NULL, NULL, NULL, fx, fy, tot,
                                               &p1, &i1),
                 "pillar2 fd base 1T");
        CHECK_OK(bm_cpu_eda_density_efield_f32(&d, cx, cy, cw, ch, fix, NULL,
                                               NULL, NULL, NULL, fx10, fy10,
                                               tot10, &p10, &i10),
                 "pillar2 fd base 10T");
        CHECK(rel_l2_f32(fx, fx10, nc) < 1e-6 && rel_l2_f32(fy, fy10, nc) < 1e-6,
              "pillar2 1T==10T");

        // Area conservation check
        double sum_rho_area = 0.0, sum_fix_area = 0.0;
        const double ba = ((double)die_w / mx) * ((double)die_h / my);
        for (uint32_t k = 0u; k < nb; k++) {
            sum_rho_area += (double)rho[k] * ba;
            sum_fix_area += (double)fix[k] * ba;
        }
        CHECK(fabs((sum_rho_area - sum_fix_area) - sum_cell_area) / sum_cell_area <
                  1e-5,
              "pillar2 exact area conservation");

        // Pure-double central finite difference F_i == -dE_elec / dr_i for EVERY cell
        const double h = 1.0e-5;
        double dcx[16], dcy[16];
        for (uint32_t i = 0u; i < nc; i++) {
            dcx[i] = (double)cx[i];
            dcy[i] = (double)cy[i];
        }
        const double e0_d = ref_elec_energy_d(nc, mx, my, die_w, die_h, dcx,
                                              dcy, cw, ch, fix);
        CHECK(fabs(i1.elec_energy - e0_d) / (fabs(e0_d) + 1.0) < 1e-5,
              "pillar2 energy vs pure-double ref (%g vs %g)", i1.elec_energy, e0_d);
        double max_rel = 0.0;
        uint32_t worst_i = 0u;
        double worst_f = 0.0, worst_fd = 0.0;
        for (uint32_t i = 0u; i < nc; i++) {
            const double ox = dcx[i], oy = dcy[i];
            dcx[i] = ox + h;
            const double epx = ref_elec_energy_d(nc, mx, my, die_w, die_h, dcx,
                                                 dcy, cw, ch, fix);
            dcx[i] = ox - h;
            const double emx = ref_elec_energy_d(nc, mx, my, die_w, die_h, dcx,
                                                 dcy, cw, ch, fix);
            dcx[i] = ox;
            const double fdx = -(epx - emx) / (2.0 * h);
            const double rx = fabs((double)fx[i] - fdx) /
                              (fabs(fdx) + fabs((double)fx[i]) + 1.0);
            if (rx > max_rel) {
                max_rel = rx; worst_i = i; worst_f = fx[i]; worst_fd = fdx;
            }

            dcy[i] = oy + h;
            const double epy = ref_elec_energy_d(nc, mx, my, die_w, die_h, dcx,
                                                 dcy, cw, ch, fix);
            dcy[i] = oy - h;
            const double emy = ref_elec_energy_d(nc, mx, my, die_w, die_h, dcx,
                                                 dcy, cw, ch, fix);
            dcy[i] = oy;
            const double fdy = -(epy - emy) / (2.0 * h);
            const double ry = fabs((double)fy[i] - fdy) /
                              (fabs(fdy) + fabs((double)fy[i]) + 1.0);
            if (ry > max_rel) {
                max_rel = ry; worst_i = i + 100u; worst_f = fy[i]; worst_fd = fdy;
            }
        }
        CHECK(max_rel < 1.0e-5,
              "pillar2 variational FD force check max_rel=%g worst=%u f=%g fd=%g",
              max_rel, worst_i, worst_f, worst_fd);
    }
}

// ---------------------------------------------------------------------------
// CPU Test 4: Pillar 3 (Nesterov ePlace Trajectory, Containment, Spreading)
// ---------------------------------------------------------------------------

static void test_cpu_pillar3_place_step(void)
{
    rng64 rng = {0x1640003ull};
    const uint32_t nc = 256u, nn = 256u, mx = 32u, my = 32u;
    const float die_w = 128.0f, die_h = 128.0f;
    uint32_t *np, *pc, n_pins = 0u;
    float *ox, *oy, *nw, *cx, *cy;
    build_netlist(&rng, nc, nn, 0u, die_w, die_h, &np, &pc, &ox, &oy, &nw, &cx,
                  &cy, &n_pins);
    float *cw = (float *)malloc(nc * sizeof(float));
    float *ch = (float *)malloc(nc * sizeof(float));
    // Cluster all cells tightly in the center of the die (high overflow!)
    for (uint32_t i = 0u; i < nc; i++) {
        cw[i] = 4.0f;
        ch[i] = 4.0f;
        cx[i] = 48.0f + (float)(32.0 * rng_u01(&rng));
        cy[i] = 48.0f + (float)(32.0 * rng_u01(&rng));
    }

    // Measure initial density overflow
    bm_eda_density_desc dd0 = {nc, mx, my, die_w, die_h, 0.5f, 0u};
    float *dum_fx = (float *)malloc(nc * sizeof(float));
    float *dum_fy = (float *)malloc(nc * sizeof(float));
    float dtot0[4];
    CHECK_OK(bm_cpu_eda_density_efield_f32(&dd0, cx, cy, cw, ch, NULL, NULL,
                                           NULL, NULL, NULL, dum_fx, dum_fy,
                                           dtot0, NULL, NULL),
             "pillar3 init overflow");
    const float init_ovf = dtot0[2];
    CHECK(init_ovf > 0.6f, "pillar3 clustered init_ovf=%g", (double)init_ovf);

    float *xo1 = (float *)malloc(nc * sizeof(float));
    float *yo1 = (float *)malloc(nc * sizeof(float));
    float *xo10 = (float *)malloc(nc * sizeof(float));
    float *yo10 = (float *)malloc(nc * sizeof(float));
    float m1[4], m10[4];

    // 10-step exact 1T == 10T trajectory parity
    bm_eda_place_desc pd10 = {nc,      nn,     n_pins, mx,      my,     10u,
                              BM_EDA_WL_WA, die_w, die_h, 4.0f, 0.5f,
                              0.15f,   1.08f,  0.5f,   0.05f,   2.0f,   0u};
    bm_eda_params p1 = {1u, 0u}, p10 = {10u, 0u};
    bm_eda_info i1, i10;
    CHECK_OK(bm_cpu_eda_place_step_f32(&pd10, np, pc, ox, oy, nw, cx, cy, cw, ch,
                                       NULL, xo1, yo1, m1, &p1, &i1),
             "cpu pillar3 10-step 1T");
    CHECK_OK(bm_cpu_eda_place_step_f32(&pd10, np, pc, ox, oy, nw, cx, cy, cw, ch,
                                       NULL, xo10, yo10, m10, &p10, &i10),
             "cpu pillar3 10-step 10T");
    CHECK(rel_l2_f32(xo1, xo10, nc) < 1e-4 && rel_l2_f32(yo1, yo10, nc) < 1e-4,
          "cpu pillar3 10-step 1T==10T rx=%g ry=%g", rel_l2_f32(xo1, xo10, nc),
          rel_l2_f32(yo1, yo10, nc));

    // 25-step full global spreading from 400%-packed center to < 5% overflow
    bm_eda_place_desc pd = {nc,      nn,     n_pins, mx,      my,     25u,
                            BM_EDA_WL_WA, die_w, die_h, 4.0f, 0.5f,
                            0.15f,   1.08f,  0.5f,   0.05f,   2.0f,   0u};
    CHECK_OK(bm_cpu_eda_place_step_f32(&pd, np, pc, ox, oy, nw, cx, cy, cw, ch,
                                       NULL, xo1, yo1, m1, &p1, &i1),
             "cpu pillar3 25-step 1T");
    CHECK_OK(bm_cpu_eda_place_step_f32(&pd, np, pc, ox, oy, nw, cx, cy, cw, ch,
                                       NULL, xo10, yo10, m10, &p10, &i10),
             "cpu pillar3 25-step 10T");
    CHECK(m1[2] < 0.05f && m10[2] < 0.05f,
          "cpu pillar3 25-step overflow < 0.05 (%g, %g)", (double)m1[2],
          (double)m10[2]);

    // Strict die containment + significant overflow reduction
    int in_bounds = 1;
    for (uint32_t i = 0u; i < nc; i++) {
        if (!(xo1[i] >= 0.0f && xo1[i] <= die_w - cw[i] && yo1[i] >= 0.0f &&
              yo1[i] <= die_h - ch[i])) {
            in_bounds = 0;
        }
    }
    CHECK(in_bounds, "cpu pillar3 strict die containment");
    CHECK(m1[2] < init_ovf * 0.6f, "cpu pillar3 overflow drop %g -> %g",
          (double)init_ovf, (double)m1[2]);
    CHECK(isfinite(m1[0]) && m1[0] > 0.0f, "cpu pillar3 finite HPWL %g",
          (double)m1[0]);

    free(np); free(pc); free(ox); free(oy); free(nw); free(cx); free(cy);
    free(cw); free(ch); free(dum_fx); free(dum_fy);
    free(xo1); free(yo1); free(xo10); free(yo10);
}

// ---------------------------------------------------------------------------
// CPU Test 5: Pillar 4 (Abacus Legalization: KKT, Exact QP, Site, Overflow)
// ---------------------------------------------------------------------------

static void test_cpu_pillar4_legalize_rows(void)
{
    rng64 rng = {0x1640004ull};
    const uint32_t nr = 32u, per_r = 64u, nc = nr * per_r;
    uint32_t *rp = (uint32_t *)malloc(((size_t)nr + 1u) * sizeof(uint32_t));
    float *rb = (float *)malloc((size_t)nr * 2u * sizeof(float));
    float *xi = (float *)malloc(nc * sizeof(float));
    float *cw = (float *)malloc(nc * sizeof(float));
    float *cwt = (float *)malloc(nc * sizeof(float));
    float *xo1 = (float *)malloc(nc * sizeof(float));
    float *xo10 = (float *)malloc(nc * sizeof(float));
    double *rx = (double *)malloc(nc * sizeof(double));

    for (uint32_t r = 0u; r <= nr; r++) rp[r] = r * per_r;
    for (uint32_t r = 0u; r < nr; r++) {
        const float x0 = 10.0f * (float)(r % 4u);
        double wsum = 0.0;
        for (uint32_t k = 0u; k < per_r; k++) {
            const uint32_t i = r * per_r + k;
            cw[i] = (float)(1u + rng_range(&rng, 4u)); // integer widths for site test too
            cwt[i] = (float)(0.5 + 3.0 * rng_u01(&rng));
            wsum += (double)cw[i];
        }
        // Row 0 is 100%-packed (exact capacity!), others have 15-40% whitespace
        const float extra = (r == 0u) ? 0.0f : (float)(wsum * (0.15 + 0.25 * rng_u01(&rng)));
        const float x1 = x0 + (float)wsum + floorf(extra);
        rb[2u * r] = x0;
        rb[2u * r + 1u] = x1;
        // Heavily overlapping initial coordinates in row order
        for (uint32_t k = 0u; k < per_r; k++) {
            const uint32_t i = r * per_r + k;
            const double t = (double)k / (double)per_r;
            // Create dense clusters near center and left/right walls
            const double center = x0 + (x1 - x0) * (0.1 + 0.8 * t);
            xi[i] = (float)(center + 18.0 * (rng_u01(&rng) - 0.5));
        }
    }

    // 1. Continuous exact Abacus (site_width == 0)
    {
        bm_eda_legalize_desc d = {nr, nc, 0.0f, 1000.0f, 0.0f, 0u};
        bm_eda_params p1 = {1u, 0u}, p10 = {10u, 0u};
        bm_eda_info i1, i10;
        float t1[3], t10[3];
        CHECK_OK(bm_cpu_eda_legalize_rows_f32(&d, rp, rb, xi, cw, cwt, xo1, t1,
                                              &p1, &i1),
                 "cpu pillar4 cont 1T");
        CHECK_OK(bm_cpu_eda_legalize_rows_f32(&d, rp, rb, xi, cw, cwt, xo10,
                                              t10, &p10, &i10),
                 "cpu pillar4 cont 10T");
        double rl1, rqd, rmd;
        CHECK_OK(ref_legalize_d(&d, rp, rb, xi, cw, cwt, rx, &rl1, &rqd, &rmd),
                 "ref pillar4 cont");
        CHECK(rel_l2_f32_d(xo1, rx, nc) < 1e-6, "cpu pillar4 cont vs ref");
        CHECK(max_abs_f32(xo1, xo10, nc) == 0.0, "cpu pillar4 cont 1T==10T exact");
        CHECK(fabs(i1.total_disp - rl1) / (rl1 + 1e-9) < 1e-6, "cpu pillar4 l1");
        CHECK(fabs((double)t1[1] - rqd) / (rqd + 1e-9) < 1e-5, "cpu pillar4 quad");

        // Zero overlap, strict bounds, and exact KKT optimality on interior clusters
        int ovl_bad = 0, bnd_bad = 0;
        double max_kkt = 0.0;
        for (uint32_t r = 0u; r < nr; r++) {
            const float r0 = rb[2u * r], r1 = rb[2u * r + 1u];
            const uint32_t c0 = rp[r], c1 = rp[r + 1u];
            for (uint32_t k = c0; k < c1; k++) {
                if (xo1[k] < r0 || xo1[k] + cw[k] > r1) bnd_bad++;
                if (k + 1u < c1 && xo1[k] + cw[k] > xo1[k + 1u]) ovl_bad++;
            }
            // Identify contiguous abutting clusters and check KKT stationarity
            uint32_t k = c0;
            while (k < c1) {
                uint32_t e = k;
                while (e + 1u < c1 &&
                       fabs((double)xo1[e] + (double)cw[e] - (double)xo1[e + 1u]) <
                           1.0e-3) {
                    e++;
                }
                if (xo1[k] > r0 + 1e-2f && xo1[e] + cw[e] < r1 - 1e-2f) {
                    double grad = 0.0, wt_sum = 0.0;
                    for (uint32_t j = k; j <= e; j++) {
                        grad += (double)cwt[j] * ((double)xo1[j] - (double)xi[j]);
                        wt_sum += (double)cwt[j];
                    }
                    const double err = fabs(grad) / (wt_sum + 1.0);
                    if (err > max_kkt) max_kkt = err;
                }
                k = e + 1u;
            }
        }
        CHECK(ovl_bad == 0 && bnd_bad == 0, "cpu pillar4 zero overlap/bound (%d,%d)",
              ovl_bad, bnd_bad);
        CHECK(max_kkt < 1.0e-4, "cpu pillar4 KKT optimality max_kkt=%g", max_kkt);
    }

    // 2. Site-grid snapped Abacus (site_width = 1.0)
    {
        bm_eda_legalize_desc d = {nr, nc, 0.0f, 1000.0f, 1.0f, 0u};
        float t1[3];
        CHECK_OK(bm_cpu_eda_legalize_rows_f32(&d, rp, rb, xi, cw, cwt, xo1, t1,
                                              NULL, NULL),
                 "cpu pillar4 site");
        double rl1, rqd, rmd;
        CHECK_OK(ref_legalize_d(&d, rp, rb, xi, cw, cwt, rx, &rl1, &rqd, &rmd),
                 "ref pillar4 site");
        CHECK(rel_l2_f32_d(xo1, rx, nc) < 1e-6, "cpu pillar4 site vs ref");
        int ovl_bad = 0;
        for (uint32_t r = 0u; r < nr; r++) {
            const float r0 = rb[2u * r], r1 = rb[2u * r + 1u];
            for (uint32_t k = rp[r]; k < rp[r + 1u]; k++) {
                if (xo1[k] < r0 || xo1[k] + cw[k] > r1) ovl_bad++;
                if (k + 1u < rp[r + 1u] && xo1[k] + cw[k] > xo1[k + 1u]) ovl_bad++;
            }
        }
        CHECK(ovl_bad == 0, "cpu pillar4 site zero overlap (%d)", ovl_bad);
    }

    // 3. Capacity overflow rejected with BM_ERR_RANGE
    {
        rb[1] = rb[0] + 5.0f; // way smaller than row 0 total width
        bm_eda_legalize_desc d = {nr, nc, 0.0f, 1000.0f, 0.0f, 0u};
        float t1[3];
        CHECK(bm_cpu_eda_legalize_rows_f32(&d, rp, rb, xi, cw, cwt, xo1, t1,
                                           NULL, NULL) == BM_ERR_RANGE,
              "cpu pillar4 capacity overflow");
    }

    free(rp); free(rb); free(xi); free(cw); free(cwt);
    free(xo1); free(xo10); free(rx);
}

// ---------------------------------------------------------------------------
// CPU Test 6: Pillar 5 (Multi-Corner STA, Timing Duality, Cycle Rejection)
// ---------------------------------------------------------------------------

static void test_cpu_pillar5_sta_propagate(void)
{
    rng64 rng = {0x1640005ull};
    const uint32_t np = 512u, req_lvls = 12u, nc = 11u; // 11 = 2*4 NEON + 3 scalar tail
    uint32_t *lp, *lpin, *ip, *is, *op, *od, *oe, ne = 0u;
    bm_eda_sta_arc *arcs;
    bm_eda_sta_corner *crns;
    float *slew, *pil, *pie, *por, *poh;
    build_sta_dag(&rng, np, req_lvls, nc, &lp, &lpin, &ip, &is, &op, &od, &oe,
                  &arcs, &crns, &slew, &pil, &pie, &por, &poh, &ne);
    const uint32_t nl = find_n_levels(lp, np);
    bm_eda_sta_desc d = {np, ne, nl, nc, 0u};

    const size_t ncp = (size_t)nc * np;
    float *al1 = (float *)malloc(ncp * sizeof(float));
    float *ae1 = (float *)malloc(ncp * sizeof(float));
    float *rl1 = (float *)malloc(ncp * sizeof(float));
    float *re1 = (float *)malloc(ncp * sizeof(float));
    float *ss1 = (float *)malloc(ncp * sizeof(float));
    float *sh1 = (float *)malloc(ncp * sizeof(float));
    float *ss10 = (float *)malloc(ncp * sizeof(float));
    float *sh10 = (float *)malloc(ncp * sizeof(float));
    float *cm1 = (float *)malloc((size_t)nc * 4u * sizeof(float));
    float *cm10 = (float *)malloc((size_t)nc * 4u * sizeof(float));

    double *ral = (double *)malloc(ncp * sizeof(double));
    double *rae = (double *)malloc(ncp * sizeof(double));
    double *rrl = (double *)malloc(ncp * sizeof(double));
    double *rre = (double *)malloc(ncp * sizeof(double));
    double *rss = (double *)malloc(ncp * sizeof(double));
    double *rsh = (double *)malloc(ncp * sizeof(double));
    double *rcm = (double *)malloc((size_t)nc * 4u * sizeof(double));

    bm_eda_params p1 = {1u, 0u}, p10 = {10u, 0u};
    bm_eda_info i1, i10;
    CHECK_OK(bm_cpu_eda_sta_propagate_f32(&d, lp, lpin, ip, is, op, od, oe,
                                          arcs, crns, slew, pil, pie, por, poh,
                                          al1, ae1, rl1, re1, ss1, sh1, cm1,
                                          &p1, &i1),
             "cpu pillar5 1T");
    CHECK_OK(bm_cpu_eda_sta_propagate_f32(&d, lp, lpin, ip, is, op, od, oe,
                                          arcs, crns, slew, pil, pie, por, poh,
                                          NULL, NULL, NULL, NULL, ss10, sh10,
                                          cm10, &p10, &i10),
             "cpu pillar5 10T");
    ref_sta_d(&d, lp, lpin, ip, is, op, od, oe, arcs, crns, slew, pil, pie, por,
              poh, ral, rae, rrl, rre, rss, rsh, rcm);
    CHECK(rel_l2_f32_d(al1, ral, ncp) < 1e-6 &&
              rel_l2_f32_d(ae1, rae, ncp) < 1e-6 &&
              rel_l2_f32_d(rl1, rrl, ncp) < 1e-6 &&
              rel_l2_f32_d(re1, rre, ncp) < 1e-6 &&
              rel_l2_f32_d(ss1, rss, ncp) < 1e-6 &&
              rel_l2_f32_d(sh1, rsh, ncp) < 1e-6,
          "cpu pillar5 pure-double parity");
    CHECK(rel_l2_f32_d(cm1, rcm, (size_t)nc * 4u) < 1e-5, "cpu pillar5 WNS/TNS ref");
    CHECK(rel_l2_f32(ss1, ss10, ncp) < 1e-6 &&
              rel_l2_f32(sh1, sh10, ncp) < 1e-6,
          "cpu pillar5 1T==10T");

    // Global single-clock timing duality: min_v s_setup(v) == (T_clk - m) - max_PO a_max(PO)
    CHECK_OK(bm_cpu_eda_sta_propagate_f32(&d, lp, lpin, ip, is, op, od, oe,
                                          arcs, crns, slew, NULL, NULL, NULL,
                                          NULL, al1, ae1, rl1, re1, ss1, sh1,
                                          cm1, &p1, NULL),
             "cpu pillar5 duality run");
    for (uint32_t s = 0u; s < nc; s++) {
        double max_po = -DBL_MAX;
        for (uint32_t v = 0u; v < np; v++) {
            if (op[v] == op[v + 1u]) {
                const double a = (double)al1[(size_t)s * np + v];
                if (a > max_po) max_po = a;
            }
        }
        const double dual = ((double)crns[s].clock_period -
                             (double)crns[s].setup_margin) -
                            max_po;
        CHECK(fabs((double)cm1[s * 4u + 0u] - dual) < 1e-3,
              "cpu pillar5 duality corner %u: wns=%g dual=%g", s,
              (double)cm1[s * 4u + 0u], dual);
    }

    // Reject broken reverse CSR & duplicate level pin
    {
        const uint32_t saved = oe[0];
        oe[0] = (oe[0] + 1u) % ne;
        CHECK(bm_cpu_eda_sta_propagate_f32(&d, lp, lpin, ip, is, op, od, oe,
                                           arcs, crns, slew, NULL, NULL, NULL,
                                           NULL, NULL, NULL, NULL, NULL, ss1,
                                           sh1, cm1, NULL, NULL) == BM_ERR_RANGE,
              "cpu pillar5 broken rev CSR");
        oe[0] = saved;

        const uint32_t sp = lpin[0];
        lpin[0] = lpin[1];
        CHECK(bm_cpu_eda_sta_propagate_f32(&d, lp, lpin, ip, is, op, od, oe,
                                           arcs, crns, slew, NULL, NULL, NULL,
                                           NULL, NULL, NULL, NULL, NULL, ss1,
                                           sh1, cm1, NULL, NULL) == BM_ERR_RANGE,
              "cpu pillar5 dup level pin");
        lpin[0] = sp;
    }

    free(lp); free(lpin); free(ip); free(is); free(op); free(od); free(oe);
    free(arcs); free(crns); free(slew); free(pil); free(pie); free(por);
    free(poh); free(al1); free(ae1); free(rl1); free(re1); free(ss1); free(sh1);
    free(ss10); free(sh10); free(cm1); free(cm10);
    free(ral); free(rae); free(rrl); free(rre); free(rss); free(rsh); free(rcm);
}

// ---------------------------------------------------------------------------
// CPU Test 7: Pillar 6 (Global Routing: Exact Manhattan, Conservation, RRR)
// ---------------------------------------------------------------------------

static void test_cpu_pillar6_global_route(void)
{
    rng64 rng = {0x1640006ull};
    const uint32_t gx = 32u, gy = 32u, nn = 400u;
    const uint32_t nh = gy * (gx - 1u), nv = (gy - 1u) * gx;
    bm_eda_route_net *nets =
        (bm_eda_route_net *)malloc(nn * sizeof(bm_eda_route_net));
    uint32_t *hc = (uint32_t *)malloc(nh * sizeof(uint32_t));
    uint32_t *vc = (uint32_t *)malloc(nv * sizeof(uint32_t));
    uint32_t *hu1 = (uint32_t *)malloc(nh * sizeof(uint32_t));
    uint32_t *vu1 = (uint32_t *)malloc(nv * sizeof(uint32_t));
    uint32_t *hu10 = (uint32_t *)malloc(nh * sizeof(uint32_t));
    uint32_t *vu10 = (uint32_t *)malloc(nv * sizeof(uint32_t));
    bm_eda_route_path *p1_out =
        (bm_eda_route_path *)malloc(nn * sizeof(bm_eda_route_path));
    bm_eda_route_path *p10_out =
        (bm_eda_route_path *)malloc(nn * sizeof(bm_eda_route_path));
    uint32_t t1[4], t10[4];

    // Include trivial, horizontal-only, vertical-only, and diagonal nets
    nets[0] = (bm_eda_route_net){5u, 5u, 5u, 5u};
    nets[1] = (bm_eda_route_net){2u, 10u, 25u, 10u};
    nets[2] = (bm_eda_route_net){12u, 3u, 12u, 28u};
    for (uint32_t i = 3u; i < nn; i++) {
        // Cluster many nets across center row/col to induce congestion!
        if (i < 240u) {
            nets[i].x0 = 4u + rng_range(&rng, 8u);
            nets[i].y0 = 13u + rng_range(&rng, 6u);
            nets[i].x1 = 20u + rng_range(&rng, 8u);
            nets[i].y1 = 13u + rng_range(&rng, 6u);
        } else {
            nets[i].x0 = rng_range(&rng, gx);
            nets[i].y0 = rng_range(&rng, gy);
            nets[i].x1 = rng_range(&rng, gx);
            nets[i].y1 = rng_range(&rng, gy);
        }
    }

    // 1. High-capacity zero-congestion: exact Manhattan lower bound
    for (uint32_t e = 0u; e < nh; e++) hc[e] = 500u;
    for (uint32_t e = 0u; e < nv; e++) vc[e] = 500u;
    bm_eda_route_desc d_hi = {gx, gy, 4u, nn, 4u, 4u, 16u, 8u, 64u, 32u, 0u};
    CHECK_OK(bm_cpu_eda_global_route_u32(&d_hi, nets, hc, vc, hu1, vu1, p1_out,
                                         t1, NULL, NULL),
             "cpu pillar6 zero-cong");
    verify_route_solution(&d_hi, nets, hc, vc, hu1, vu1, p1_out, t1,
                          "cpu pillar6 zero-cong");
    uint64_t exact_manh = 0ull;
    for (uint32_t i = 0u; i < nn; i++) {
        const uint32_t dx = nets[i].x1 > nets[i].x0 ? nets[i].x1 - nets[i].x0
                                                    : nets[i].x0 - nets[i].x1;
        const uint32_t dy = nets[i].y1 > nets[i].y0 ? nets[i].y1 - nets[i].y0
                                                    : nets[i].y0 - nets[i].y1;
        exact_manh += dx + dy;
    }
    const uint64_t wl_hi = ((uint64_t)t1[1] << 32) | (uint64_t)t1[0];
    const uint64_t ov_hi = ((uint64_t)t1[3] << 32) | (uint64_t)t1[2];
    CHECK(wl_hi == exact_manh && ov_hi == 0ull,
          "cpu pillar6 exact Manhattan WL %llu == %llu, ov=%llu",
          (unsigned long long)wl_hi, (unsigned long long)exact_manh,
          (unsigned long long)ov_hi);

    // 2. Tight bottleneck capacity: RRR reduces overflow, and 1T == 10T bit-exact
    for (uint32_t e = 0u; e < nh; e++) hc[e] = 8u;
    for (uint32_t e = 0u; e < nv; e++) vc[e] = 8u;
    bm_eda_route_desc d_1 = {gx, gy, 6u, nn, 1u, 6u, 16u, 4u, 96u, 48u, 0u};
    bm_eda_route_desc d_8 = {gx, gy, 6u, nn, 8u, 6u, 16u, 4u, 96u, 48u, 0u};
    bm_eda_params p1 = {1u, 0u}, p10 = {10u, 0u};
    bm_eda_info i1, i8;
    CHECK_OK(bm_cpu_eda_global_route_u32(&d_1, nets, hc, vc, hu1, vu1, p1_out,
                                         t1, &p1, &i1),
             "cpu pillar6 1-iter");
    const uint64_t ov1 = i1.route_overflow;
    CHECK(ov1 > 0ull, "cpu pillar6 bottleneck has overflow %llu",
          (unsigned long long)ov1);

    CHECK_OK(bm_cpu_eda_global_route_u32(&d_8, nets, hc, vc, hu1, vu1, p1_out,
                                         t1, &p1, &i8),
             "cpu pillar6 8-iter 1T");
    CHECK_OK(bm_cpu_eda_global_route_u32(&d_8, nets, hc, vc, hu10, vu10,
                                         p10_out, t10, &p10, NULL),
             "cpu pillar6 8-iter 10T");
    verify_route_solution(&d_8, nets, hc, vc, hu1, vu1, p1_out, t1,
                          "cpu pillar6 8-iter");
    CHECK(i8.route_overflow < ov1, "cpu pillar6 RRR reduced overflow %llu -> %llu",
          (unsigned long long)ov1, (unsigned long long)i8.route_overflow);
    CHECK(memcmp(hu1, hu10, nh * sizeof(uint32_t)) == 0 &&
              memcmp(vu1, vu10, nv * sizeof(uint32_t)) == 0 &&
              memcmp(p1_out, p10_out, nn * sizeof(bm_eda_route_path)) == 0 &&
              memcmp(t1, t10, 4u * sizeof(uint32_t)) == 0,
          "cpu pillar6 1T == 10T bit-exact");

    free(nets); free(hc); free(vc); free(hu1); free(vu1);
    free(hu10); free(vu10); free(p1_out); free(p10_out);
}

// ---------------------------------------------------------------------------
// CPU Test 8: 4-Thread Short-Lived Pthread TSan Stress (TLS Destructor)
// ---------------------------------------------------------------------------

static void *cpu_tsan_worker(void *arg)
{
    const uint32_t tid = (uint32_t)(uintptr_t)arg;
    rng64 rng = {0x16475a0ull + tid * 997ull};
    bm_eda_params p = {2u, 0u};

    // Exercise Pillar 1 + Pillar 2 + Pillar 4 + Pillar 6 on each short-lived pthread
    uint32_t *np, *pc, n_pins = 0u;
    float *ox, *oy, *nw, *cx, *cy;
    build_netlist(&rng, 128u, 128u, 0u, 64.0f, 64.0f, &np, &pc, &ox, &oy, &nw,
                  &cx, &cy, &n_pins);
    float gx[128], gy[128], tot2[2], cw[128], ch[128], fx[128], fy[128], tot4[4];
    for (int i = 0; i < 128; i++) { cw[i] = 1.5f; ch[i] = 1.5f; }
    bm_eda_hpwl_desc hd = {128u, 128u, n_pins, BM_EDA_WL_WA, 2.0f, 0u};
    bm_eda_density_desc dd = {128u, 16u, 16u, 64.0f, 64.0f, 0.8f, 0u};
    for (int k = 0; k < 3; k++) {
        CHECK_OK(bm_cpu_eda_hpwl_grad_f32(&hd, np, pc, ox, oy, nw, cx, cy, gx,
                                          gy, NULL, NULL, tot2, &p, NULL),
                 "tsan cpu pillar1");
        CHECK_OK(bm_cpu_eda_density_efield_f32(&dd, cx, cy, cw, ch, NULL, NULL,
                                               NULL, NULL, NULL, fx, fy, tot4,
                                               &p, NULL),
                 "tsan cpu pillar2");
    }
    uint32_t rp[5] = {0u, 32u, 64u, 96u, 128u};
    float xo[128], ltot[3];
    bm_eda_legalize_desc ld = {4u, 128u, 0.0f, 80.0f, 0.0f, 0u};
    CHECK_OK(bm_cpu_eda_legalize_rows_f32(&ld, rp, NULL, cx, cw, NULL, xo, ltot,
                                          &p, NULL),
             "tsan cpu pillar4");

    bm_eda_route_net nets[64];
    for (int i = 0; i < 64; i++) {
        nets[i] = (bm_eda_route_net){rng_range(&rng, 16u), rng_range(&rng, 16u),
                                     rng_range(&rng, 16u), rng_range(&rng, 16u)};
    }
    uint32_t hc[16 * 15], vc[15 * 16], hu[16 * 15], vu[15 * 16], rtot[4];
    for (int i = 0; i < 240; i++) { hc[i] = 4u; vc[i] = 4u; }
    bm_eda_route_path paths[64];
    bm_eda_route_desc rd = {16u, 16u, 4u, 64u, 3u, 2u, 8u, 4u, 64u, 32u, 0u};
    CHECK_OK(bm_cpu_eda_global_route_u32(&rd, nets, hc, vc, hu, vu, paths, rtot,
                                         &p, NULL),
             "tsan cpu pillar6");

    free(np); free(pc); free(ox); free(oy); free(nw); free(cx); free(cy);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker,
                             (void *)(uintptr_t)i) == 0,
              "pthread_create cpu tsan");
    }
    for (uint32_t i = 0u; i < 4u; i++) pthread_join(th[i], NULL);
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU / AUTO / CPU / HETERO Helpers
// ---------------------------------------------------------------------------

static id<MTLBuffer> hw_sh(id<MTLDevice> dev, size_t n)
{
    if (n < 16u) n = 16u;
    id<MTLBuffer> b = [dev newBufferWithLength:n
                                       options:MTLResourceStorageModeShared];
    if (b != nil) memset(b.contents, 0, n);
    return b;
}

static id<MTLBuffer> hw_sh_copy(id<MTLDevice> dev, const void *src, size_t n)
{
    const size_t sz = n < 16u ? 16u : n;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModeShared];
    if (b != nil && src != NULL && n > 0u) memcpy(b.contents, src, n);
    return b;
}

static id<MTLBuffer> hw_priv(id<MTLDevice> dev, size_t n)
{
    if (n < 16u) n = 16u;
    return [dev newBufferWithLength:n options:MTLResourceStorageModePrivate];
}

static id<MTLBuffer> hw_priv_from(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  const void *src, size_t n)
{
    const size_t sz = n < 16u ? 16u : n;
    id<MTLBuffer> sh = hw_sh_copy(dev, src, n);
    id<MTLBuffer> pr = hw_priv(dev, sz);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:sh sourceOffset:0u toBuffer:pr destinationOffset:0u size:sz];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return pr;
}

static void hw_read_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> pr, void *dst, size_t n)
{
    id<MTLBuffer> sh = hw_sh(dev, n);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pr sourceOffset:0u toBuffer:sh destinationOffset:0u size:n];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, sh.contents, n);
}

static id<MTLBuffer> hw_guard_buf(id<MTLDevice> dev, size_t payload_bytes,
                                  size_t off4)
{
    const size_t tot = off4 + payload_bytes + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:tot
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, tot);
    return b;
}

static void hw_check_guard(id<MTLBuffer> b, size_t payload_bytes, size_t off4,
                           const char *tag)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    int bad = 0;
    for (size_t i = 0u; i < off4; i++) {
        if (p[i] != 0xA5) bad++;
    }
    for (size_t i = off4 + payload_bytes; i < off4 + payload_bytes + 64u; i++) {
        if (p[i] != 0xA5) bad++;
    }
    CHECK(bad == 0, "%s: 0xA5 guard canary intact (%d corrupted)", tag, bad);
}

// ---------------------------------------------------------------------------
// HW Test 1: Creation, Validation & NONFINITE > RANGE Priority on GPU/HETERO
// ---------------------------------------------------------------------------

static void test_hw_create_and_validation(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_eda *ctx = NULL;
    CHECK(bm_gpu_eda_create(NULL, NULL, (bm_eda_mode)99, &ctx, msg, sizeof msg) ==
              BM_ERR_ARG,
          "hw bad mode");
    CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                               BM_EDA_GPU, &ctx, msg, sizeof msg),
             "hw create GPU (%s)", msg);
    if (ctx == NULL) return;
    CHECK(bm_gpu_eda_set_split(ctx, -0.1f) == BM_ERR_ARG, "split < 0");
    CHECK(bm_gpu_eda_set_split(ctx, 1.0f) == BM_ERR_ARG, "split >= 1");
    CHECK(bm_gpu_eda_set_split(ctx, NAN) == BM_ERR_ARG, "split NaN");
    CHECK_OK(bm_gpu_eda_set_split(ctx, 0.5f), "split 0.5");
    CHECK_OK(bm_gpu_eda_set_split(ctx, 0.0f), "split reset 0.0");

    bm_gpu_eda *c_het = NULL, *c_auto = NULL;
    CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                               BM_EDA_HETERO, &c_het, msg, sizeof msg),
             "hw create HETERO");
    CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                               BM_EDA_AUTO, &c_auto, msg, sizeof msg),
             "hw create AUTO");
    bm_gpu_eda *cs[3] = {ctx, c_het, c_auto};

    // Status priority NONFINITE > RANGE across GPU, HETERO, AUTO (info NULL & non-NULL)
    for (int ci = 0; ci < 3; ci++) {
        for (int wi = 0; wi < 2; wi++) {
            bm_eda_info inf_s;
            bm_eda_info *inf = wi ? &inf_s : NULL;

            // Pillar 1
            {
                bm_eda_hpwl_desc d = {4u, 2u, 4u, BM_EDA_WL_WA, 1.0f, 0u};
                uint32_t np[3] = {0u, 2u, 4u}, pc[4] = {99u, 1u, 2u, 3u};
                float cx[4] = {1, 2, 3, NAN}, cy[4] = {1, 2, 3, 4};
                id<MTLBuffer> bnp = hw_sh_copy(dev, np, sizeof np);
                id<MTLBuffer> bpc = hw_sh_copy(dev, pc, sizeof pc);
                id<MTLBuffer> bcx = hw_sh_copy(dev, cx, sizeof cx);
                id<MTLBuffer> bcy = hw_sh_copy(dev, cy, sizeof cy);
                id<MTLBuffer> bgx = hw_sh(dev, 16u), bgy = hw_sh(dev, 16u);
                id<MTLBuffer> btot = hw_sh(dev, 8u);
                CHECK(bm_gpu_eda_hpwl_grad_f32(
                          cs[ci], &d, (__bridge void *)bnp,
                          (__bridge void *)bpc, NULL, NULL, NULL,
                          (__bridge void *)bcx, (__bridge void *)bcy,
                          (__bridge void *)bgx, (__bridge void *)bgy, NULL,
                          NULL, (__bridge void *)btot, NULL, inf) ==
                          BM_ERR_NONFINITE,
                      "hw pillar1 NONFINITE>RANGE ci=%d wi=%d", ci, wi);
                ((float *)bcx.contents)[3] = 4.0f;
                CHECK(bm_gpu_eda_hpwl_grad_f32(
                          cs[ci], &d, (__bridge void *)bnp,
                          (__bridge void *)bpc, NULL, NULL, NULL,
                          (__bridge void *)bcx, (__bridge void *)bcy,
                          (__bridge void *)bgx, (__bridge void *)bgy, NULL,
                          NULL, (__bridge void *)btot, NULL, inf) ==
                          BM_ERR_RANGE,
                      "hw pillar1 RANGE ci=%d wi=%d", ci, wi);
                // Overlap check
                CHECK(bm_gpu_eda_hpwl_grad_f32(
                          cs[ci], &d, (__bridge void *)bnp,
                          (__bridge void *)bpc, NULL, NULL, NULL,
                          (__bridge void *)bcx, (__bridge void *)bcy,
                          (__bridge void *)bcx, (__bridge void *)bgy, NULL,
                          NULL, (__bridge void *)btot, NULL, inf) == BM_ERR_ARG,
                      "hw pillar1 overlap");
            }

            // Pillar 2
            {
                bm_eda_density_desc d = {4u, 8u, 8u, 10.0f, 10.0f, 0.8f, 0u};
                float cx[4] = {1, 2, 3, INFINITY}, cy[4] = {1, 2, 3, 4};
                float cw[4] = {-1, 1, 1, 1}, ch[4] = {1, 1, 1, 1};
                id<MTLBuffer> bcx = hw_sh_copy(dev, cx, sizeof cx);
                id<MTLBuffer> bcy = hw_sh_copy(dev, cy, sizeof cy);
                id<MTLBuffer> bcw = hw_sh_copy(dev, cw, sizeof cw);
                id<MTLBuffer> bch = hw_sh_copy(dev, ch, sizeof ch);
                id<MTLBuffer> bfx = hw_sh(dev, 16u), bfy = hw_sh(dev, 16u);
                id<MTLBuffer> btot = hw_sh(dev, 16u);
                CHECK(bm_gpu_eda_density_efield_f32(
                          cs[ci], &d, (__bridge void *)bcx,
                          (__bridge void *)bcy, (__bridge void *)bcw,
                          (__bridge void *)bch, NULL, NULL, NULL, NULL, NULL,
                          (__bridge void *)bfx, (__bridge void *)bfy,
                          (__bridge void *)btot, NULL, inf) == BM_ERR_NONFINITE,
                      "hw pillar2 NONFINITE>RANGE ci=%d wi=%d", ci, wi);
                ((float *)bcx.contents)[3] = 4.0f;
                CHECK(bm_gpu_eda_density_efield_f32(
                          cs[ci], &d, (__bridge void *)bcx,
                          (__bridge void *)bcy, (__bridge void *)bcw,
                          (__bridge void *)bch, NULL, NULL, NULL, NULL, NULL,
                          (__bridge void *)bfx, (__bridge void *)bfy,
                          (__bridge void *)btot, NULL, inf) == BM_ERR_RANGE,
                      "hw pillar2 RANGE ci=%d wi=%d", ci, wi);
            }

            // Pillar 4
            {
                bm_eda_legalize_desc d = {2u, 4u, 0.0f, 10.0f, 0.0f, 0u};
                uint32_t rp[3] = {0u, 5u, 4u};
                float xi[4] = {1, 2, 3, NAN}, cw[4] = {1, 1, 1, 1};
                id<MTLBuffer> brp = hw_sh_copy(dev, rp, sizeof rp);
                id<MTLBuffer> bxi = hw_sh_copy(dev, xi, sizeof xi);
                id<MTLBuffer> bcw = hw_sh_copy(dev, cw, sizeof cw);
                id<MTLBuffer> bxo = hw_sh(dev, 16u), btot = hw_sh(dev, 16u);
                CHECK(bm_gpu_eda_legalize_rows_f32(
                          cs[ci], &d, (__bridge void *)brp, NULL,
                          (__bridge void *)bxi, (__bridge void *)bcw, NULL,
                          (__bridge void *)bxo, (__bridge void *)btot, NULL,
                          inf) == BM_ERR_NONFINITE,
                      "hw pillar4 NONFINITE>RANGE ci=%d wi=%d", ci, wi);
                ((float *)bxi.contents)[3] = 4.0f;
                CHECK(bm_gpu_eda_legalize_rows_f32(
                          cs[ci], &d, (__bridge void *)brp, NULL,
                          (__bridge void *)bxi, (__bridge void *)bcw, NULL,
                          (__bridge void *)bxo, (__bridge void *)btot, NULL,
                          inf) == BM_ERR_RANGE,
                      "hw pillar4 RANGE ci=%d wi=%d", ci, wi);
            }

            // Pillar 5
            {
                bm_eda_sta_desc d = {2u, 1u, 1u, 1u, 0u};
                uint32_t lp[2] = {0u, 2u}, lpin[2] = {0u, 1u};
                uint32_t ip[3] = {0u, 0u, 1u}, is[1] = {0u};
                uint32_t op[3] = {0u, 1u, 1u}, od[1] = {1u}, oe[1] = {0u};
                bm_eda_sta_arc a = {10, 0.1f, 1, 1, 1, 1, 1, 0.8f};
                bm_eda_sta_corner c = {1, 0.8f, 1, 0.8f, 1, NAN, 1, 1};
                id<MTLBuffer> blp = hw_sh_copy(dev, lp, sizeof lp);
                id<MTLBuffer> blpin = hw_sh_copy(dev, lpin, sizeof lpin);
                id<MTLBuffer> bip = hw_sh_copy(dev, ip, sizeof ip);
                id<MTLBuffer> bis = hw_sh_copy(dev, is, sizeof is);
                id<MTLBuffer> bop = hw_sh_copy(dev, op, sizeof op);
                id<MTLBuffer> bod = hw_sh_copy(dev, od, sizeof od);
                id<MTLBuffer> boe = hw_sh_copy(dev, oe, sizeof oe);
                id<MTLBuffer> ba = hw_sh_copy(dev, &a, sizeof a);
                id<MTLBuffer> bc = hw_sh_copy(dev, &c, sizeof c);
                id<MTLBuffer> bss = hw_sh(dev, 16u), bsh = hw_sh(dev, 16u);
                id<MTLBuffer> bcm = hw_sh(dev, 16u);
                CHECK(bm_gpu_eda_sta_propagate_f32(
                          cs[ci], &d, (__bridge void *)blp,
                          (__bridge void *)blpin, (__bridge void *)bip,
                          (__bridge void *)bis, (__bridge void *)bop,
                          (__bridge void *)bod, (__bridge void *)boe,
                          (__bridge void *)ba, (__bridge void *)bc, NULL, NULL,
                          NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                          (__bridge void *)bss, (__bridge void *)bsh,
                          (__bridge void *)bcm, NULL, inf) == BM_ERR_NONFINITE,
                      "hw pillar5 NONFINITE>RANGE ci=%d wi=%d", ci, wi);
                ((bm_eda_sta_corner *)bc.contents)->clock_period = 100.0f;
                CHECK(bm_gpu_eda_sta_propagate_f32(
                          cs[ci], &d, (__bridge void *)blp,
                          (__bridge void *)blpin, (__bridge void *)bip,
                          (__bridge void *)bis, (__bridge void *)bop,
                          (__bridge void *)bod, (__bridge void *)boe,
                          (__bridge void *)ba, (__bridge void *)bc, NULL, NULL,
                          NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                          (__bridge void *)bss, (__bridge void *)bsh,
                          (__bridge void *)bcm, NULL, inf) == BM_ERR_RANGE,
                      "hw pillar5 RANGE ci=%d wi=%d", ci, wi);
            }
        }
    }

    bm_gpu_eda_free(ctx);
    bm_gpu_eda_free(c_het);
    bm_gpu_eda_free(c_auto);
}

// ---------------------------------------------------------------------------
// HW Test 2: All 6 Pillars CPU == GPU == AUTO == HETERO Parity
// ---------------------------------------------------------------------------

static void test_hw_all_pillars_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_eda *ctxs[4] = {NULL, NULL, NULL, NULL};
    const bm_eda_mode modes[4] = {BM_EDA_CPU, BM_EDA_GPU, BM_EDA_AUTO,
                                  BM_EDA_HETERO};
    for (int m = 0; m < 4; m++) {
        CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                                   modes[m], &ctxs[m], NULL, 0u),
                 "hw create mode %d", m);
    }
    CHECK_OK(bm_gpu_eda_set_split(ctxs[3], 0.55f), "set_split 0.55");

    // --- Pillar 1: HPWL & WA/LSE Gradient (with giant clock net deg=384) ---
    {
        rng64 rng = {0x164a1ull};
        const uint32_t nc = 1024u, nn = 1024u;
        uint32_t *np, *pc, n_pins = 0u;
        float *ox, *oy, *nw, *cx, *cy;
        build_netlist(&rng, nc, nn, 384u, 256.0f, 256.0f, &np, &pc, &ox, &oy,
                      &nw, &cx, &cy, &n_pins);
        id<MTLBuffer> bnp = hw_sh_copy(dev, np, ((size_t)nn + 1u) * 4u);
        id<MTLBuffer> bpc = hw_sh_copy(dev, pc, (size_t)n_pins * 4u);
        id<MTLBuffer> box = hw_sh_copy(dev, ox, (size_t)n_pins * 4u);
        id<MTLBuffer> boy = hw_sh_copy(dev, oy, (size_t)n_pins * 4u);
        id<MTLBuffer> bnw = hw_sh_copy(dev, nw, (size_t)nn * 4u);
        id<MTLBuffer> bcx = hw_sh_copy(dev, cx, (size_t)nc * 4u);
        id<MTLBuffer> bcy = hw_sh_copy(dev, cy, (size_t)nc * 4u);
        id<MTLBuffer> bgx = hw_sh(dev, (size_t)nc * 4u);
        id<MTLBuffer> bgy = hw_sh(dev, (size_t)nc * 4u);
        id<MTLBuffer> bnh = hw_sh(dev, (size_t)nn * 4u);
        id<MTLBuffer> bns = hw_sh(dev, (size_t)nn * 4u);
        id<MTLBuffer> btot = hw_sh(dev, 8u);

        double *rgx = (double *)malloc(nc * sizeof(double));
        double *rgy = (double *)malloc(nc * sizeof(double));

        for (int wl = 0; wl < 2; wl++) {
            bm_eda_hpwl_desc d = {nc, nn, n_pins,
                                  wl == 0 ? BM_EDA_WL_WA : BM_EDA_WL_LSE, 4.0f,
                                  0u};
            double rh = 0.0, rs = 0.0;
            ref_hpwl_grad_d(&d, np, pc, ox, oy, nw, cx, cy, rgx, rgy, &rh, &rs);
            for (int m = 0; m < 4; m++) {
                bm_eda_info inf;
                CHECK_OK(bm_gpu_eda_hpwl_grad_f32(
                             ctxs[m], &d, (__bridge void *)bnp,
                             (__bridge void *)bpc, (__bridge void *)box,
                             (__bridge void *)boy, (__bridge void *)bnw,
                             (__bridge void *)bcx, (__bridge void *)bcy,
                             (__bridge void *)bgx, (__bridge void *)bgy,
                             (__bridge void *)bnh, (__bridge void *)bns,
                             (__bridge void *)btot, NULL, &inf),
                         "hw pillar1 wl=%d mode=%d", wl, m);
                CHECK(rel_l2_f32_d((const float *)bgx.contents, rgx, nc) < 1e-5 &&
                          rel_l2_f32_d((const float *)bgy.contents, rgy, nc) < 1e-5,
                      "hw pillar1 grad parity wl=%d mode=%d", wl, m);
                CHECK(fabs(inf.total_hpwl - rh) / rh < 1e-5 &&
                          fabs(inf.total_smooth_wl - rs) / rs < 1e-5,
                      "hw pillar1 totals wl=%d mode=%d", wl, m);
                if (m == 3) {
                    CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u &&
                              inf.gpu_items + inf.cpu_items == nn,
                          "hw pillar1 hetero split items %llu+%llu",
                          (unsigned long long)inf.gpu_items,
                          (unsigned long long)inf.cpu_items);
                }
            }
        }
        free(np); free(pc); free(ox); free(oy); free(nw); free(cx); free(cy);
        free(rgx); free(rgy);
    }

    // --- Pillar 2: 2D Electrostatic Density, Neumann Poisson & eField ---
    {
        rng64 rng = {0x164a2ull};
        const uint32_t nc = 1024u, mx = 64u, my = 128u, nb = mx * my;
        const float die_w = 256.0f, die_h = 256.0f;
        float *cx = (float *)malloc(nc * sizeof(float));
        float *cy = (float *)malloc(nc * sizeof(float));
        float *cw = (float *)malloc(nc * sizeof(float));
        float *ch = (float *)malloc(nc * sizeof(float));
        float *fix = (float *)malloc(nb * sizeof(float));
        float *c_rho = (float *)malloc(nb * sizeof(float));
        float *c_phi = (float *)malloc(nb * sizeof(float));
        float *c_ex = (float *)malloc(nb * sizeof(float));
        float *c_ey = (float *)malloc(nb * sizeof(float));
        float *c_fx = (float *)malloc(nc * sizeof(float));
        float *c_fy = (float *)malloc(nc * sizeof(float));
        float c_tot[4];
        for (uint32_t i = 0u; i < nc; i++) {
            cw[i] = (float)(1.0 + 4.0 * rng_u01(&rng));
            ch[i] = (float)(1.0 + 4.0 * rng_u01(&rng));
            cx[i] = (float)((double)(die_w - cw[i]) * rng_u01(&rng));
            cy[i] = (float)((double)(die_h - ch[i]) * rng_u01(&rng));
        }
        for (uint32_t k = 0u; k < nb; k++) {
            fix[k] = (k % 31u == 0u) ? 0.25f : 0.0f;
        }
        bm_eda_density_desc d = {nc, mx, my, die_w, die_h, 0.7f, 0u};
        bm_eda_info cinf;
        CHECK_OK(bm_cpu_eda_density_efield_f32(&d, cx, cy, cw, ch, fix, c_rho,
                                               c_phi, c_ex, c_ey, c_fx, c_fy,
                                               c_tot, NULL, &cinf),
                 "hw pillar2 cpu ref");

        id<MTLBuffer> bcx = hw_sh_copy(dev, cx, nc * 4u);
        id<MTLBuffer> bcy = hw_sh_copy(dev, cy, nc * 4u);
        id<MTLBuffer> bcw = hw_sh_copy(dev, cw, nc * 4u);
        id<MTLBuffer> bch = hw_sh_copy(dev, ch, nc * 4u);
        id<MTLBuffer> bfix = hw_sh_copy(dev, fix, nb * 4u);
        id<MTLBuffer> brho = hw_sh(dev, nb * 4u);
        id<MTLBuffer> bphi = hw_sh(dev, nb * 4u);
        id<MTLBuffer> bex = hw_sh(dev, nb * 4u);
        id<MTLBuffer> bey = hw_sh(dev, nb * 4u);
        id<MTLBuffer> bfx = hw_sh(dev, nc * 4u);
        id<MTLBuffer> bfy = hw_sh(dev, nc * 4u);
        id<MTLBuffer> btot = hw_sh(dev, 16u);

        for (int m = 0; m < 4; m++) {
            bm_eda_info inf;
            CHECK_OK(bm_gpu_eda_density_efield_f32(
                         ctxs[m], &d, (__bridge void *)bcx,
                         (__bridge void *)bcy, (__bridge void *)bcw,
                         (__bridge void *)bch, (__bridge void *)bfix,
                         (__bridge void *)brho, (__bridge void *)bphi,
                         (__bridge void *)bex, (__bridge void *)bey,
                         (__bridge void *)bfx, (__bridge void *)bfy,
                         (__bridge void *)btot, NULL, &inf),
                     "hw pillar2 mode=%d", m);
            CHECK(rel_l2_f32((const float *)brho.contents, c_rho, nb) < 1e-5,
                  "hw pillar2 rho parity mode=%d", m);
            CHECK(rel_l2_f32((const float *)bphi.contents, c_phi, nb) < 1e-4,
                  "hw pillar2 phi parity mode=%d", m);
            CHECK(rel_l2_f32((const float *)bex.contents, c_ex, nb) < 1e-4 &&
                      rel_l2_f32((const float *)bey.contents, c_ey, nb) < 1e-4,
                  "hw pillar2 E parity mode=%d", m);
            CHECK(rel_l2_f32((const float *)bfx.contents, c_fx, nc) < 1e-4 &&
                      rel_l2_f32((const float *)bfy.contents, c_fy, nc) < 1e-4,
                  "hw pillar2 force parity mode=%d", m);
            CHECK(fabs(inf.elec_energy - cinf.elec_energy) /
                          (fabs(cinf.elec_energy) + 1e-6) <
                      1e-4,
                  "hw pillar2 energy parity mode=%d", m);
        }
        free(cx); free(cy); free(cw); free(ch); free(fix);
        free(c_rho); free(c_phi); free(c_ex); free(c_ey); free(c_fx); free(c_fy);
    }

    // --- Pillar 3: Single-CB Multi-Step Nesterov ePlace Trajectory ---
    {
        rng64 rng = {0x164a3ull};
        const uint32_t nc = 512u, nn = 512u, mx = 32u, my = 32u;
        const float die_w = 128.0f, die_h = 128.0f;
        uint32_t *np, *pc, n_pins = 0u;
        float *ox, *oy, *nw, *cx, *cy;
        build_netlist(&rng, nc, nn, 0u, die_w, die_h, &np, &pc, &ox, &oy, &nw,
                      &cx, &cy, &n_pins);
        float *cw = (float *)malloc(nc * sizeof(float));
        float *ch = (float *)malloc(nc * sizeof(float));
        for (uint32_t i = 0u; i < nc; i++) {
            cw[i] = 2.5f;
            ch[i] = 2.5f;
            cx[i] = 40.0f + (float)(48.0 * rng_u01(&rng));
            cy[i] = 40.0f + (float)(48.0 * rng_u01(&rng));
        }
        float *cxo = (float *)malloc(nc * sizeof(float));
        float *cyo = (float *)malloc(nc * sizeof(float));
        float cmet[4];
        bm_eda_place_desc d = {nc,    nn,    n_pins, mx,    my,    10u,
                               BM_EDA_WL_WA, die_w, die_h, 4.0f, 0.6f,
                               0.1f,  1.05f, 0.5f,   0.05f, 2.0f,  0u};
        CHECK_OK(bm_cpu_eda_place_step_f32(&d, np, pc, ox, oy, nw, cx, cy, cw,
                                           ch, NULL, cxo, cyo, cmet, NULL,
                                           NULL),
                 "hw pillar3 cpu ref");

        id<MTLBuffer> bnp = hw_sh_copy(dev, np, ((size_t)nn + 1u) * 4u);
        id<MTLBuffer> bpc = hw_sh_copy(dev, pc, n_pins * 4u);
        id<MTLBuffer> box = hw_sh_copy(dev, ox, n_pins * 4u);
        id<MTLBuffer> boy = hw_sh_copy(dev, oy, n_pins * 4u);
        id<MTLBuffer> bnw = hw_sh_copy(dev, nw, nn * 4u);
        id<MTLBuffer> bxi = hw_sh_copy(dev, cx, nc * 4u);
        id<MTLBuffer> byi = hw_sh_copy(dev, cy, nc * 4u);
        id<MTLBuffer> bcw = hw_sh_copy(dev, cw, nc * 4u);
        id<MTLBuffer> bch = hw_sh_copy(dev, ch, nc * 4u);
        id<MTLBuffer> bxo = hw_sh(dev, nc * 4u);
        id<MTLBuffer> byo = hw_sh(dev, nc * 4u);
        id<MTLBuffer> bmet = hw_sh(dev, 16u);

        for (int m = 0; m < 4; m++) {
            bm_eda_info inf;
            CHECK_OK(bm_gpu_eda_place_step_f32(
                         ctxs[m], &d, (__bridge void *)bnp,
                         (__bridge void *)bpc, (__bridge void *)box,
                         (__bridge void *)boy, (__bridge void *)bnw,
                         (__bridge void *)bxi, (__bridge void *)byi,
                         (__bridge void *)bcw, (__bridge void *)bch, NULL,
                         (__bridge void *)bxo, (__bridge void *)byo,
                         (__bridge void *)bmet, NULL, &inf),
                     "hw pillar3 mode=%d", m);
            CHECK(rel_l2_f32((const float *)bxo.contents, cxo, nc) < 2e-4 &&
                      rel_l2_f32((const float *)byo.contents, cyo, nc) < 2e-4,
                  "hw pillar3 trajectory parity mode=%d", m);
            const float *gm = (const float *)bmet.contents;
            CHECK(fabs((double)gm[0] - (double)cmet[0]) / ((double)cmet[0] + 1.0) <
                      2e-4,
                  "hw pillar3 metrics HPWL mode=%d", m);
        }
        free(np); free(pc); free(ox); free(oy); free(nw); free(cx); free(cy);
        free(cw); free(ch); free(cxo); free(cyo);
    }

    // --- Pillar 4: Parallel Abacus Row Legalization (Continuous + Site + Overflow) ---
    {
        rng64 rng = {0x164a4ull};
        const uint32_t nr = 64u, per_r = 128u, nc = nr * per_r; // 128B row aligned!
        uint32_t *rp = (uint32_t *)malloc(((size_t)nr + 1u) * 4u);
        float *rb = (float *)malloc((size_t)nr * 8u);
        float *xi = (float *)malloc(nc * 4u);
        float *cw = (float *)malloc(nc * 4u);
        float *cwt = (float *)malloc(nc * 4u);
        double *rx = (double *)malloc(nc * sizeof(double));
        for (uint32_t r = 0u; r <= nr; r++) rp[r] = r * per_r;
        for (uint32_t r = 0u; r < nr; r++) {
            const float x0 = 4.0f * (float)(r % 5u);
            double ws = 0.0;
            for (uint32_t k = 0u; k < per_r; k++) {
                const uint32_t i = r * per_r + k;
                cw[i] = (float)(1u + rng_range(&rng, 4u));
                cwt[i] = (float)(0.5 + 2.5 * rng_u01(&rng));
                ws += (double)cw[i];
            }
            const float x1 = x0 + (float)ws + (r == 0u ? 0.0f : 40.0f);
            rb[2u * r] = x0;
            rb[2u * r + 1u] = x1;
            for (uint32_t k = 0u; k < per_r; k++) {
                const uint32_t i = r * per_r + k;
                xi[i] = (float)(x0 + (x1 - x0) * ((double)k / per_r) +
                                25.0 * (rng_u01(&rng) - 0.5));
            }
        }
        id<MTLBuffer> brp = hw_sh_copy(dev, rp, ((size_t)nr + 1u) * 4u);
        id<MTLBuffer> brb = hw_sh_copy(dev, rb, (size_t)nr * 8u);
        id<MTLBuffer> bxi = hw_sh_copy(dev, xi, nc * 4u);
        id<MTLBuffer> bcw = hw_sh_copy(dev, cw, nc * 4u);
        id<MTLBuffer> bcwt = hw_sh_copy(dev, cwt, nc * 4u);
        id<MTLBuffer> bxo = hw_sh(dev, nc * 4u);
        id<MTLBuffer> btot = hw_sh(dev, 16u);

        const float sws[2] = {0.0f, 1.0f};
        for (int si = 0; si < 2; si++) {
            bm_eda_legalize_desc d = {nr, nc, 0.0f, 1000.0f, sws[si], 0u};
            double rl1, rqd, rmd;
            CHECK_OK(ref_legalize_d(&d, rp, rb, xi, cw, cwt, rx, &rl1, &rqd, &rmd),
                     "hw pillar4 ref si=%d", si);
            for (int m = 0; m < 4; m++) {
                bm_eda_info inf;
                CHECK_OK(bm_gpu_eda_legalize_rows_f32(
                             ctxs[m], &d, (__bridge void *)brp,
                             (__bridge void *)brb, (__bridge void *)bxi,
                             (__bridge void *)bcw, (__bridge void *)bcwt,
                             (__bridge void *)bxo, (__bridge void *)btot, NULL,
                             &inf),
                         "hw pillar4 si=%d mode=%d", si, m);
                CHECK(rel_l2_f32_d((const float *)bxo.contents, rx, nc) < 1e-5,
                      "hw pillar4 parity si=%d mode=%d", si, m);
                if (m == 3) {
                    CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u &&
                              inf.gpu_items + inf.cpu_items == nr,
                          "hw pillar4 hetero split");
                }
            }
        }
        // Capacity overflow on GPU & HETERO
        ((float *)brb.contents)[1] = ((float *)brb.contents)[0] + 2.0f;
        bm_eda_legalize_desc dov = {nr, nc, 0.0f, 1000.0f, 0.0f, 0u};
        CHECK(bm_gpu_eda_legalize_rows_f32(
                  ctxs[1], &dov, (__bridge void *)brp, (__bridge void *)brb,
                  (__bridge void *)bxi, (__bridge void *)bcw,
                  (__bridge void *)bcwt, (__bridge void *)bxo,
                  (__bridge void *)btot, NULL, NULL) == BM_ERR_RANGE,
              "hw pillar4 GPU capacity overflow");
        CHECK(bm_gpu_eda_legalize_rows_f32(
                  ctxs[3], &dov, (__bridge void *)brp, (__bridge void *)brb,
                  (__bridge void *)bxi, (__bridge void *)bcw,
                  (__bridge void *)bcwt, (__bridge void *)bxo,
                  (__bridge void *)btot, NULL, NULL) == BM_ERR_RANGE,
              "hw pillar4 HETERO capacity overflow");

        free(rp); free(rb); free(xi); free(cw); free(cwt); free(rx);
    }

    // --- Pillar 5: Multi-Corner Levelized STA ---
    {
        rng64 rng = {0x164a5ull};
        const uint32_t np = 1024u, nc = 12u; // 128B aligned per corner!
        uint32_t *lp, *lpin, *ip, *is, *op, *od, *oe, ne = 0u;
        bm_eda_sta_arc *arcs;
        bm_eda_sta_corner *crns;
        float *slew, *pil, *pie, *por, *poh;
        build_sta_dag(&rng, np, 14u, nc, &lp, &lpin, &ip, &is, &op, &od, &oe,
                      &arcs, &crns, &slew, &pil, &pie, &por, &poh, &ne);
        const uint32_t nl = find_n_levels(lp, np);
        bm_eda_sta_desc d = {np, ne, nl, nc, 0u};
        const size_t ncp = (size_t)nc * np;

        double *ral = (double *)malloc(ncp * sizeof(double));
        double *rae = (double *)malloc(ncp * sizeof(double));
        double *rrl = (double *)malloc(ncp * sizeof(double));
        double *rre = (double *)malloc(ncp * sizeof(double));
        double *rss = (double *)malloc(ncp * sizeof(double));
        double *rsh = (double *)malloc(ncp * sizeof(double));
        double *rcm = (double *)malloc((size_t)nc * 4u * sizeof(double));
        ref_sta_d(&d, lp, lpin, ip, is, op, od, oe, arcs, crns, slew, pil, pie,
                  por, poh, ral, rae, rrl, rre, rss, rsh, rcm);

        id<MTLBuffer> blp = hw_sh_copy(dev, lp, ((size_t)nl + 1u) * 4u);
        id<MTLBuffer> blpin = hw_sh_copy(dev, lpin, np * 4u);
        id<MTLBuffer> bip = hw_sh_copy(dev, ip, ((size_t)np + 1u) * 4u);
        id<MTLBuffer> bis = hw_sh_copy(dev, is, ne * 4u);
        id<MTLBuffer> bop = hw_sh_copy(dev, op, ((size_t)np + 1u) * 4u);
        id<MTLBuffer> bod = hw_sh_copy(dev, od, ne * 4u);
        id<MTLBuffer> boe = hw_sh_copy(dev, oe, ne * 4u);
        id<MTLBuffer> barcs = hw_sh_copy(dev, arcs, ne * sizeof(bm_eda_sta_arc));
        id<MTLBuffer> bcrns = hw_sh_copy(dev, crns, nc * sizeof(bm_eda_sta_corner));
        id<MTLBuffer> bslew = hw_sh_copy(dev, slew, np * 4u);
        id<MTLBuffer> bpil = hw_sh_copy(dev, pil, np * 4u);
        id<MTLBuffer> bpie = hw_sh_copy(dev, pie, np * 4u);
        id<MTLBuffer> bpor = hw_sh_copy(dev, por, np * 4u);
        id<MTLBuffer> bpoh = hw_sh_copy(dev, poh, np * 4u);
        id<MTLBuffer> bal = hw_sh(dev, ncp * 4u);
        id<MTLBuffer> bae = hw_sh(dev, ncp * 4u);
        id<MTLBuffer> brl = hw_sh(dev, ncp * 4u);
        id<MTLBuffer> bre = hw_sh(dev, ncp * 4u);
        id<MTLBuffer> bss = hw_sh(dev, ncp * 4u);
        id<MTLBuffer> bsh = hw_sh(dev, ncp * 4u);
        id<MTLBuffer> bcm = hw_sh(dev, (size_t)nc * 16u);

        for (int m = 0; m < 4; m++) {
            bm_eda_info inf;
            CHECK_OK(bm_gpu_eda_sta_propagate_f32(
                         ctxs[m], &d, (__bridge void *)blp,
                         (__bridge void *)blpin, (__bridge void *)bip,
                         (__bridge void *)bis, (__bridge void *)bop,
                         (__bridge void *)bod, (__bridge void *)boe,
                         (__bridge void *)barcs, (__bridge void *)bcrns,
                         (__bridge void *)bslew, (__bridge void *)bpil,
                         (__bridge void *)bpie, (__bridge void *)bpor,
                         (__bridge void *)bpoh, (__bridge void *)bal,
                         (__bridge void *)bae, (__bridge void *)brl,
                         (__bridge void *)bre, (__bridge void *)bss,
                         (__bridge void *)bsh, (__bridge void *)bcm, NULL,
                         &inf),
                     "hw pillar5 mode=%d", m);
            CHECK(rel_l2_f32_d((const float *)bss.contents, rss, ncp) < 1e-5 &&
                      rel_l2_f32_d((const float *)bsh.contents, rsh, ncp) < 1e-5 &&
                      rel_l2_f32_d((const float *)bcm.contents, rcm, nc * 4u) < 1e-5,
                  "hw pillar5 parity mode=%d", m);
            if (m == 3) {
                CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u &&
                          inf.gpu_items + inf.cpu_items == (uint64_t)nc * np,
                      "hw pillar5 hetero split");
            }
        }
        free(lp); free(lpin); free(ip); free(is); free(op); free(od); free(oe);
        free(arcs); free(crns); free(slew); free(pil); free(pie); free(por);
        free(poh); free(ral); free(rae); free(rrl); free(rre); free(rss);
        free(rsh); free(rcm);
    }

    // --- Pillar 6: Bit-Exact Global Routing (CPU == GPU == AUTO == HETERO) ---
    {
        rng64 rng = {0x164a6ull};
        const uint32_t gx = 48u, gy = 48u, nn = 1024u;
        const uint32_t nh = gy * (gx - 1u), nv = (gy - 1u) * gx;
        bm_eda_route_net *nets =
            (bm_eda_route_net *)malloc(nn * sizeof(bm_eda_route_net));
        uint32_t *hc = (uint32_t *)malloc(nh * 4u);
        uint32_t *vc = (uint32_t *)malloc(nv * 4u);
        uint32_t *chu = (uint32_t *)malloc(nh * 4u);
        uint32_t *cvu = (uint32_t *)malloc(nv * 4u);
        bm_eda_route_path *cp =
            (bm_eda_route_path *)malloc(nn * sizeof(bm_eda_route_path));
        uint32_t ctot[4];
        for (uint32_t i = 0u; i < nn; i++) {
            if (i < 512u) {
                nets[i] = (bm_eda_route_net){8u + rng_range(&rng, 10u),
                                             20u + rng_range(&rng, 8u),
                                             30u + rng_range(&rng, 10u),
                                             20u + rng_range(&rng, 8u)};
            } else {
                nets[i] = (bm_eda_route_net){rng_range(&rng, gx), rng_range(&rng, gy),
                                             rng_range(&rng, gx), rng_range(&rng, gy)};
            }
        }
        for (uint32_t e = 0u; e < nh; e++) hc[e] = 10u;
        for (uint32_t e = 0u; e < nv; e++) vc[e] = 10u;
        bm_eda_route_desc d = {gx, gy, 6u, nn, 6u, 5u, 16u, 4u, 96u, 48u, 0u};
        CHECK_OK(bm_cpu_eda_global_route_u32(&d, nets, hc, vc, chu, cvu, cp,
                                             ctot, NULL, NULL),
                 "hw pillar6 cpu ref");

        id<MTLBuffer> bnets = hw_sh_copy(dev, nets, nn * sizeof(bm_eda_route_net));
        id<MTLBuffer> bhc = hw_sh_copy(dev, hc, nh * 4u);
        id<MTLBuffer> bvc = hw_sh_copy(dev, vc, nv * 4u);
        id<MTLBuffer> bhu = hw_sh(dev, nh * 4u);
        id<MTLBuffer> bvu = hw_sh(dev, nv * 4u);
        id<MTLBuffer> bp = hw_sh(dev, nn * sizeof(bm_eda_route_path));
        id<MTLBuffer> btot = hw_sh(dev, 16u);

        for (int m = 0; m < 4; m++) {
            bm_eda_info inf;
            CHECK_OK(bm_gpu_eda_global_route_u32(
                         ctxs[m], &d, (__bridge void *)bnets,
                         (__bridge void *)bhc, (__bridge void *)bvc,
                         (__bridge void *)bhu, (__bridge void *)bvu,
                         (__bridge void *)bp, (__bridge void *)btot, NULL,
                         &inf),
                     "hw pillar6 mode=%d", m);
            CHECK(memcmp(bhu.contents, chu, nh * 4u) == 0 &&
                      memcmp(bvu.contents, cvu, nv * 4u) == 0 &&
                      memcmp(bp.contents, cp, nn * sizeof(bm_eda_route_path)) == 0 &&
                      memcmp(btot.contents, ctot, 16u) == 0,
                  "hw pillar6 bit-exact parity mode=%d", m);
        }
        free(nets); free(hc); free(vc); free(chu); free(cvu); free(cp);
    }

    for (int m = 0; m < 4; m++) bm_gpu_eda_free(ctxs[m]);
}

// ---------------------------------------------------------------------------
// HW Test 3: Strict MTLStorageModePrivate Matrix Across All 6 Ops & 4 Modes
// ---------------------------------------------------------------------------

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_eda *c_cpu = NULL, *c_gpu = NULL, *c_auto = NULL, *c_het = NULL;
    CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                               BM_EDA_CPU, &c_cpu, NULL, 0u),
             "priv cpu");
    CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                               BM_EDA_GPU, &c_gpu, NULL, 0u),
             "priv gpu");
    CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                               BM_EDA_AUTO, &c_auto, NULL, 0u),
             "priv auto");
    CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                               BM_EDA_HETERO, &c_het, NULL, 0u),
             "priv het");

    rng64 rng = {0x164b0bull};

    // Op 1: HPWL
    {
        uint32_t *np, *pc, n_pins = 0u;
        float *ox, *oy, *nw, *cx, *cy;
        build_netlist(&rng, 64u, 64u, 0u, 32.0f, 32.0f, &np, &pc, &ox, &oy, &nw,
                      &cx, &cy, &n_pins);
        bm_eda_hpwl_desc d = {64u, 64u, n_pins, BM_EDA_WL_WA, 2.0f, 0u};
        float rgx[64], rgy[64], rtot[2];
        bm_eda_info rinf;
        CHECK_OK(bm_cpu_eda_hpwl_grad_f32(&d, np, pc, ox, oy, nw, cx, cy, rgx,
                                          rgy, NULL, NULL, rtot, NULL, &rinf),
                 "priv pillar1 ref");
        id<MTLBuffer> pnp = hw_priv_from(dev, q, np, 65u * 4u);
        id<MTLBuffer> ppc = hw_priv_from(dev, q, pc, n_pins * 4u);
        id<MTLBuffer> pox = hw_priv_from(dev, q, ox, n_pins * 4u);
        id<MTLBuffer> poy = hw_priv_from(dev, q, oy, n_pins * 4u);
        id<MTLBuffer> pnw = hw_priv_from(dev, q, nw, 64u * 4u);
        id<MTLBuffer> pcx = hw_priv_from(dev, q, cx, 64u * 4u);
        id<MTLBuffer> pcy = hw_priv_from(dev, q, cy, 64u * 4u);
        id<MTLBuffer> pgx = hw_priv(dev, 64u * 4u);
        id<MTLBuffer> pgy = hw_priv(dev, 64u * 4u);
        id<MTLBuffer> ptot = hw_priv(dev, 8u);

        CHECK(bm_gpu_eda_hpwl_grad_f32(
                  c_cpu, &d, (__bridge void *)pnp, (__bridge void *)ppc,
                  (__bridge void *)pox, (__bridge void *)poy,
                  (__bridge void *)pnw, (__bridge void *)pcx,
                  (__bridge void *)pcy, (__bridge void *)pgx,
                  (__bridge void *)pgy, NULL, NULL, (__bridge void *)ptot, NULL,
                  NULL) == BM_ERR_ARG,
              "priv pillar1 CPU rejects");
        CHECK(bm_gpu_eda_hpwl_grad_f32(
                  c_het, &d, (__bridge void *)pnp, (__bridge void *)ppc,
                  (__bridge void *)pox, (__bridge void *)poy,
                  (__bridge void *)pnw, (__bridge void *)pcx,
                  (__bridge void *)pcy, (__bridge void *)pgx,
                  (__bridge void *)pgy, NULL, NULL, (__bridge void *)ptot, NULL,
                  NULL) == BM_ERR_ARG,
              "priv pillar1 HETERO rejects");
        bm_gpu_eda *okc[2] = {c_gpu, c_auto};
        for (int k = 0; k < 2; k++) {
            bm_eda_info inf;
            CHECK_OK(bm_gpu_eda_hpwl_grad_f32(
                         okc[k], &d, (__bridge void *)pnp, (__bridge void *)ppc,
                         (__bridge void *)pox, (__bridge void *)poy,
                         (__bridge void *)pnw, (__bridge void *)pcx,
                         (__bridge void *)pcy, (__bridge void *)pgx,
                         (__bridge void *)pgy, NULL, NULL,
                         (__bridge void *)ptot, NULL, &inf),
                     "priv pillar1 ok=%d", k);
            float ggx[64], ggy[64];
            hw_read_priv(dev, q, pgx, ggx, sizeof ggx);
            hw_read_priv(dev, q, pgy, ggy, sizeof ggy);
            CHECK(rel_l2_f32(ggx, rgx, 64u) < 1e-5 &&
                      rel_l2_f32(ggy, rgy, 64u) < 1e-5 &&
                      fabs(inf.total_hpwl - rinf.total_hpwl) / rinf.total_hpwl < 1e-5,
                  "priv pillar1 parity ok=%d", k);
        }
        free(np); free(pc); free(ox); free(oy); free(nw); free(cx); free(cy);
    }

    // Op 2: Density & eField
    {
        float cx[32], cy[32], cw[32], ch[32], rfx[32], rfy[32], rtot[4];
        for (int i = 0; i < 32; i++) {
            cw[i] = 2.0f; ch[i] = 2.0f;
            cx[i] = (float)(2.0 + 26.0 * rng_u01(&rng));
            cy[i] = (float)(2.0 + 26.0 * rng_u01(&rng));
        }
        bm_eda_density_desc d = {32u, 16u, 16u, 32.0f, 32.0f, 0.7f, 0u};
        bm_eda_info rinf;
        CHECK_OK(bm_cpu_eda_density_efield_f32(&d, cx, cy, cw, ch, NULL, NULL,
                                               NULL, NULL, NULL, rfx, rfy, rtot,
                                               NULL, &rinf),
                 "priv pillar2 ref");
        id<MTLBuffer> pcx = hw_priv_from(dev, q, cx, sizeof cx);
        id<MTLBuffer> pcy = hw_priv_from(dev, q, cy, sizeof cy);
        id<MTLBuffer> pcw = hw_priv_from(dev, q, cw, sizeof cw);
        id<MTLBuffer> pch = hw_priv_from(dev, q, ch, sizeof ch);
        id<MTLBuffer> pfx = hw_priv(dev, sizeof cx), pfy = hw_priv(dev, sizeof cy);
        id<MTLBuffer> ptot = hw_priv(dev, 16u);
        CHECK(bm_gpu_eda_density_efield_f32(
                  c_cpu, &d, (__bridge void *)pcx, (__bridge void *)pcy,
                  (__bridge void *)pcw, (__bridge void *)pch, NULL, NULL, NULL,
                  NULL, NULL, (__bridge void *)pfx, (__bridge void *)pfy,
                  (__bridge void *)ptot, NULL, NULL) == BM_ERR_ARG,
              "priv pillar2 CPU rejects");
        CHECK(bm_gpu_eda_density_efield_f32(
                  c_het, &d, (__bridge void *)pcx, (__bridge void *)pcy,
                  (__bridge void *)pcw, (__bridge void *)pch, NULL, NULL, NULL,
                  NULL, NULL, (__bridge void *)pfx, (__bridge void *)pfy,
                  (__bridge void *)ptot, NULL, NULL) == BM_ERR_ARG,
              "priv pillar2 HETERO rejects");
        bm_gpu_eda *okc[2] = {c_gpu, c_auto};
        for (int k = 0; k < 2; k++) {
            bm_eda_info inf;
            CHECK_OK(bm_gpu_eda_density_efield_f32(
                         okc[k], &d, (__bridge void *)pcx, (__bridge void *)pcy,
                         (__bridge void *)pcw, (__bridge void *)pch, NULL, NULL,
                         NULL, NULL, NULL, (__bridge void *)pfx,
                         (__bridge void *)pfy, (__bridge void *)ptot, NULL,
                         &inf),
                     "priv pillar2 ok=%d", k);
            float gfx[32], gfy[32];
            hw_read_priv(dev, q, pfx, gfx, sizeof gfx);
            hw_read_priv(dev, q, pfy, gfy, sizeof gfy);
            CHECK(rel_l2_f32(gfx, rfx, 32u) < 1e-4 &&
                      rel_l2_f32(gfy, rfy, 32u) < 1e-4,
                  "priv pillar2 parity ok=%d", k);
        }
    }

    // Op 3: Place Step
    {
        uint32_t *np, *pc, n_pins = 0u;
        float *ox, *oy, *nw, *cx, *cy;
        build_netlist(&rng, 32u, 32u, 0u, 32.0f, 32.0f, &np, &pc, &ox, &oy, &nw,
                      &cx, &cy, &n_pins);
        float cw[32], ch[32], rxo[32], ryo[32], rmet[4];
        for (int i = 0; i < 32; i++) { cw[i] = 2.0f; ch[i] = 2.0f; }
        bm_eda_place_desc d = {32u,  32u,   n_pins, 16u,  16u,  3u,
                               BM_EDA_WL_WA, 32.0f, 32.0f, 2.0f, 0.7f,
                               0.1f, 1.05f, 0.4f,   0.05f, 2.0f,  0u};
        CHECK_OK(bm_cpu_eda_place_step_f32(&d, np, pc, NULL, NULL, NULL, cx, cy,
                                           cw, ch, NULL, rxo, ryo, rmet, NULL,
                                           NULL),
                 "priv pillar3 ref");
        id<MTLBuffer> pnp = hw_priv_from(dev, q, np, 33u * 4u);
        id<MTLBuffer> ppc = hw_priv_from(dev, q, pc, n_pins * 4u);
        id<MTLBuffer> pxi = hw_priv_from(dev, q, cx, 32u * 4u);
        id<MTLBuffer> pyi = hw_priv_from(dev, q, cy, 32u * 4u);
        id<MTLBuffer> pcw = hw_priv_from(dev, q, cw, sizeof cw);
        id<MTLBuffer> pch = hw_priv_from(dev, q, ch, sizeof ch);
        id<MTLBuffer> pxo = hw_priv(dev, sizeof cw), pyo = hw_priv(dev, sizeof ch);
        id<MTLBuffer> pmet = hw_priv(dev, 16u);
        CHECK(bm_gpu_eda_place_step_f32(
                  c_cpu, &d, (__bridge void *)pnp, (__bridge void *)ppc, NULL,
                  NULL, NULL, (__bridge void *)pxi, (__bridge void *)pyi,
                  (__bridge void *)pcw, (__bridge void *)pch, NULL,
                  (__bridge void *)pxo, (__bridge void *)pyo,
                  (__bridge void *)pmet, NULL, NULL) == BM_ERR_ARG,
              "priv pillar3 CPU rejects");
        CHECK(bm_gpu_eda_place_step_f32(
                  c_het, &d, (__bridge void *)pnp, (__bridge void *)ppc, NULL,
                  NULL, NULL, (__bridge void *)pxi, (__bridge void *)pyi,
                  (__bridge void *)pcw, (__bridge void *)pch, NULL,
                  (__bridge void *)pxo, (__bridge void *)pyo,
                  (__bridge void *)pmet, NULL, NULL) == BM_ERR_ARG,
              "priv pillar3 HETERO rejects");
        bm_gpu_eda *okc[2] = {c_gpu, c_auto};
        for (int k = 0; k < 2; k++) {
            bm_eda_info inf;
            CHECK_OK(bm_gpu_eda_place_step_f32(
                         okc[k], &d, (__bridge void *)pnp, (__bridge void *)ppc,
                         NULL, NULL, NULL, (__bridge void *)pxi,
                         (__bridge void *)pyi, (__bridge void *)pcw,
                         (__bridge void *)pch, NULL, (__bridge void *)pxo,
                         (__bridge void *)pyo, (__bridge void *)pmet, NULL,
                         &inf),
                     "priv pillar3 ok=%d", k);
            float gxo[32], gyo[32];
            hw_read_priv(dev, q, pxo, gxo, sizeof gxo);
            hw_read_priv(dev, q, pyo, gyo, sizeof gyo);
            CHECK(rel_l2_f32(gxo, rxo, 32u) < 2e-4 &&
                      rel_l2_f32(gyo, ryo, 32u) < 2e-4,
                  "priv pillar3 parity ok=%d", k);
        }
        free(np); free(pc); free(ox); free(oy); free(nw); free(cx); free(cy);
    }

    // Op 4: Legalize Rows
    {
        uint32_t rp[5] = {0u, 8u, 16u, 24u, 32u};
        float xi[32], cw[32], rxo[32], rtot[3];
        for (int i = 0; i < 32; i++) {
            cw[i] = 2.0f;
            xi[i] = (float)((i % 8) * 2.0 + 4.0 * (rng_u01(&rng) - 0.5));
        }
        bm_eda_legalize_desc d = {4u, 32u, 0.0f, 30.0f, 0.0f, 0u};
        CHECK_OK(bm_cpu_eda_legalize_rows_f32(&d, rp, NULL, xi, cw, NULL, rxo,
                                              rtot, NULL, NULL),
                 "priv pillar4 ref");
        id<MTLBuffer> prp = hw_priv_from(dev, q, rp, sizeof rp);
        id<MTLBuffer> pxi = hw_priv_from(dev, q, xi, sizeof xi);
        id<MTLBuffer> pcw = hw_priv_from(dev, q, cw, sizeof cw);
        id<MTLBuffer> pxo = hw_priv(dev, sizeof xi);
        id<MTLBuffer> ptot = hw_priv(dev, 16u);
        CHECK(bm_gpu_eda_legalize_rows_f32(
                  c_cpu, &d, (__bridge void *)prp, NULL, (__bridge void *)pxi,
                  (__bridge void *)pcw, NULL, (__bridge void *)pxo,
                  (__bridge void *)ptot, NULL, NULL) == BM_ERR_ARG,
              "priv pillar4 CPU rejects");
        CHECK(bm_gpu_eda_legalize_rows_f32(
                  c_het, &d, (__bridge void *)prp, NULL, (__bridge void *)pxi,
                  (__bridge void *)pcw, NULL, (__bridge void *)pxo,
                  (__bridge void *)ptot, NULL, NULL) == BM_ERR_ARG,
              "priv pillar4 HETERO rejects");
        bm_gpu_eda *okc[2] = {c_gpu, c_auto};
        for (int k = 0; k < 2; k++) {
            bm_eda_info inf;
            CHECK_OK(bm_gpu_eda_legalize_rows_f32(
                         okc[k], &d, (__bridge void *)prp, NULL,
                         (__bridge void *)pxi, (__bridge void *)pcw, NULL,
                         (__bridge void *)pxo, (__bridge void *)ptot, NULL,
                         &inf),
                     "priv pillar4 ok=%d", k);
            float gxo[32];
            hw_read_priv(dev, q, pxo, gxo, sizeof gxo);
            CHECK(rel_l2_f32(gxo, rxo, 32u) < 1e-5, "priv pillar4 parity ok=%d", k);
        }
    }

    // Op 5: STA (including MTLStorageModePrivate level_ptr_buf!)
    {
        uint32_t *lp, *lpin, *ip, *is, *op, *od, *oe, ne = 0u;
        bm_eda_sta_arc *arcs;
        bm_eda_sta_corner *crns;
        float *slew, *pil, *pie, *por, *poh;
        build_sta_dag(&rng, 64u, 6u, 4u, &lp, &lpin, &ip, &is, &op, &od, &oe,
                      &arcs, &crns, &slew, &pil, &pie, &por, &poh, &ne);
        const uint32_t nl = find_n_levels(lp, 64u);
        bm_eda_sta_desc d = {64u, ne, nl, 4u, 0u};
        float rss[256], rsh[256], rcm[16];
        bm_eda_info rinf;
        CHECK_OK(bm_cpu_eda_sta_propagate_f32(&d, lp, lpin, ip, is, op, od, oe,
                                              arcs, crns, slew, NULL, NULL,
                                              NULL, NULL, NULL, NULL, NULL,
                                              NULL, rss, rsh, rcm, NULL, &rinf),
                 "priv pillar5 ref");
        id<MTLBuffer> plp = hw_priv_from(dev, q, lp, ((size_t)nl + 1u) * 4u);
        id<MTLBuffer> plpin = hw_priv_from(dev, q, lpin, 64u * 4u);
        id<MTLBuffer> pip = hw_priv_from(dev, q, ip, 65u * 4u);
        id<MTLBuffer> pis = hw_priv_from(dev, q, is, ne * 4u);
        id<MTLBuffer> pop = hw_priv_from(dev, q, op, 65u * 4u);
        id<MTLBuffer> pod = hw_priv_from(dev, q, od, ne * 4u);
        id<MTLBuffer> poe = hw_priv_from(dev, q, oe, ne * 4u);
        id<MTLBuffer> parcs = hw_priv_from(dev, q, arcs, ne * sizeof(bm_eda_sta_arc));
        id<MTLBuffer> pcrns = hw_priv_from(dev, q, crns, 4u * sizeof(bm_eda_sta_corner));
        id<MTLBuffer> pslew = hw_priv_from(dev, q, slew, 64u * 4u);
        id<MTLBuffer> pss = hw_priv(dev, 256u * 4u), psh = hw_priv(dev, 256u * 4u);
        id<MTLBuffer> pcm = hw_priv(dev, 16u * 4u);

        CHECK(bm_gpu_eda_sta_propagate_f32(
                  c_cpu, &d, (__bridge void *)plp, (__bridge void *)plpin,
                  (__bridge void *)pip, (__bridge void *)pis,
                  (__bridge void *)pop, (__bridge void *)pod,
                  (__bridge void *)poe, (__bridge void *)parcs,
                  (__bridge void *)pcrns, (__bridge void *)pslew, NULL, NULL,
                  NULL, NULL, NULL, NULL, NULL, NULL, (__bridge void *)pss,
                  (__bridge void *)psh, (__bridge void *)pcm, NULL, NULL) ==
                  BM_ERR_ARG,
              "priv pillar5 CPU rejects");
        CHECK(bm_gpu_eda_sta_propagate_f32(
                  c_het, &d, (__bridge void *)plp, (__bridge void *)plpin,
                  (__bridge void *)pip, (__bridge void *)pis,
                  (__bridge void *)pop, (__bridge void *)pod,
                  (__bridge void *)poe, (__bridge void *)parcs,
                  (__bridge void *)pcrns, (__bridge void *)pslew, NULL, NULL,
                  NULL, NULL, NULL, NULL, NULL, NULL, (__bridge void *)pss,
                  (__bridge void *)psh, (__bridge void *)pcm, NULL, NULL) ==
                  BM_ERR_ARG,
              "priv pillar5 HETERO rejects");
        bm_gpu_eda *okc[2] = {c_gpu, c_auto};
        for (int k = 0; k < 2; k++) {
            bm_eda_info inf;
            CHECK_OK(bm_gpu_eda_sta_propagate_f32(
                         okc[k], &d, (__bridge void *)plp,
                         (__bridge void *)plpin, (__bridge void *)pip,
                         (__bridge void *)pis, (__bridge void *)pop,
                         (__bridge void *)pod, (__bridge void *)poe,
                         (__bridge void *)parcs, (__bridge void *)pcrns,
                         (__bridge void *)pslew, NULL, NULL, NULL, NULL, NULL,
                         NULL, NULL, NULL, (__bridge void *)pss,
                         (__bridge void *)psh, (__bridge void *)pcm, NULL,
                         &inf),
                     "priv pillar5 ok=%d (private level_ptr!)", k);
            float gss[256], gsh[256];
            hw_read_priv(dev, q, pss, gss, sizeof gss);
            hw_read_priv(dev, q, psh, gsh, sizeof gsh);
            CHECK(rel_l2_f32(gss, rss, 256u) < 1e-5 &&
                      rel_l2_f32(gsh, rsh, 256u) < 1e-5 &&
                      fabs(inf.worst_setup_slack - rinf.worst_setup_slack) < 1e-3,
                  "priv pillar5 parity ok=%d", k);
        }
        free(lp); free(lpin); free(ip); free(is); free(op); free(od); free(oe);
        free(arcs); free(crns); free(slew); free(pil); free(pie); free(por);
        free(poh);
    }

    // Op 6: Global Route
    {
        bm_eda_route_net nets[32];
        for (int i = 0; i < 32; i++) {
            nets[i] = (bm_eda_route_net){rng_range(&rng, 16u), rng_range(&rng, 16u),
                                         rng_range(&rng, 16u), rng_range(&rng, 16u)};
        }
        uint32_t hc[240], vc[240], rhu[240], rvu[240], rtot[4];
        for (int i = 0; i < 240; i++) { hc[i] = 3u; vc[i] = 3u; }
        bm_eda_route_path rp[32];
        bm_eda_route_desc d = {16u, 16u, 4u, 32u, 4u, 3u, 8u, 4u, 64u, 32u, 0u};
        bm_eda_info rinf;
        CHECK_OK(bm_cpu_eda_global_route_u32(&d, nets, hc, vc, rhu, rvu, rp,
                                             rtot, NULL, &rinf),
                 "priv pillar6 ref");
        id<MTLBuffer> pnets = hw_priv_from(dev, q, nets, sizeof nets);
        id<MTLBuffer> phc = hw_priv_from(dev, q, hc, sizeof hc);
        id<MTLBuffer> pvc = hw_priv_from(dev, q, vc, sizeof vc);
        id<MTLBuffer> phu = hw_priv(dev, sizeof hc), pvu = hw_priv(dev, sizeof vc);
        id<MTLBuffer> pp = hw_priv(dev, sizeof rp), ptot = hw_priv(dev, 16u);
        CHECK(bm_gpu_eda_global_route_u32(
                  c_cpu, &d, (__bridge void *)pnets, (__bridge void *)phc,
                  (__bridge void *)pvc, (__bridge void *)phu,
                  (__bridge void *)pvu, (__bridge void *)pp,
                  (__bridge void *)ptot, NULL, NULL) == BM_ERR_ARG,
              "priv pillar6 CPU rejects");
        CHECK(bm_gpu_eda_global_route_u32(
                  c_het, &d, (__bridge void *)pnets, (__bridge void *)phc,
                  (__bridge void *)pvc, (__bridge void *)phu,
                  (__bridge void *)pvu, (__bridge void *)pp,
                  (__bridge void *)ptot, NULL, NULL) == BM_ERR_ARG,
              "priv pillar6 HETERO rejects");
        bm_gpu_eda *okc[2] = {c_gpu, c_auto};
        for (int k = 0; k < 2; k++) {
            bm_eda_info inf;
            CHECK_OK(bm_gpu_eda_global_route_u32(
                         okc[k], &d, (__bridge void *)pnets,
                         (__bridge void *)phc, (__bridge void *)pvc,
                         (__bridge void *)phu, (__bridge void *)pvu,
                         (__bridge void *)pp, (__bridge void *)ptot, NULL,
                         &inf),
                     "priv pillar6 ok=%d", k);
            uint32_t ghu[240], gvu[240];
            hw_read_priv(dev, q, phu, ghu, sizeof ghu);
            hw_read_priv(dev, q, pvu, gvu, sizeof gvu);
            CHECK(memcmp(ghu, rhu, sizeof ghu) == 0 &&
                      memcmp(gvu, rvu, sizeof gvu) == 0 &&
                      inf.route_wirelength == rinf.route_wirelength &&
                      inf.route_overflow == rinf.route_overflow,
                  "priv pillar6 bit-exact ok=%d", k);
        }
    }

    bm_gpu_eda_free(c_cpu);
    bm_gpu_eda_free(c_gpu);
    bm_gpu_eda_free(c_auto);
    bm_gpu_eda_free(c_het);
}

// ---------------------------------------------------------------------------
// HW Test 4: Extreme HETERO Splits, Non-128B Fallback & 66-Call info==NULL
// ---------------------------------------------------------------------------

static void test_hw_hetero_splits_and_recal_66(id<MTLDevice> dev,
                                               id<MTLCommandQueue> q)
{
    bm_gpu_eda *het = NULL;
    CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                               BM_EDA_HETERO, &het, NULL, 0u),
             "recal create HETERO");
    rng64 rng = {0x164c66ull};
    const float splits[3] = {0.01f, 0.50f, 0.99f};

    // 1. Pillar 1 HPWL: extreme splits + 66 steady info==NULL calls
    {
        const uint32_t nc = 256u, nn = 256u;
        uint32_t *np, *pc, n_pins = 0u;
        float *ox, *oy, *nw, *cx, *cy;
        build_netlist(&rng, nc, nn, 0u, 100.0f, 100.0f, &np, &pc, &ox, &oy, &nw,
                      &cx, &cy, &n_pins);
        bm_eda_hpwl_desc d = {nc, nn, n_pins, BM_EDA_WL_WA, 3.0f, 0u};
        float rgx[256], rgy[256], rtot[2];
        CHECK_OK(bm_cpu_eda_hpwl_grad_f32(&d, np, pc, ox, oy, nw, cx, cy, rgx,
                                          rgy, NULL, NULL, rtot, NULL, NULL),
                 "recal pillar1 ref");
        id<MTLBuffer> bnp = hw_sh_copy(dev, np, (nn + 1u) * 4u);
        id<MTLBuffer> bpc = hw_sh_copy(dev, pc, n_pins * 4u);
        id<MTLBuffer> box = hw_sh_copy(dev, ox, n_pins * 4u);
        id<MTLBuffer> boy = hw_sh_copy(dev, oy, n_pins * 4u);
        id<MTLBuffer> bnw = hw_sh_copy(dev, nw, nn * 4u);
        id<MTLBuffer> bcx = hw_sh_copy(dev, cx, nc * 4u);
        id<MTLBuffer> bcy = hw_sh_copy(dev, cy, nc * 4u);
        id<MTLBuffer> bgx = hw_sh(dev, nc * 4u), bgy = hw_sh(dev, nc * 4u);
        id<MTLBuffer> btot = hw_sh(dev, 8u);

        for (int si = 0; si < 3; si++) {
            CHECK_OK(bm_gpu_eda_set_split(het, splits[si]), "pillar1 split");
            CHECK_OK(bm_gpu_eda_hpwl_grad_f32(
                         het, &d, (__bridge void *)bnp, (__bridge void *)bpc,
                         (__bridge void *)box, (__bridge void *)boy,
                         (__bridge void *)bnw, (__bridge void *)bcx,
                         (__bridge void *)bcy, (__bridge void *)bgx,
                         (__bridge void *)bgy, NULL, NULL,
                         (__bridge void *)btot, NULL, NULL),
                     "pillar1 extreme split %g", (double)splits[si]);
            CHECK(rel_l2_f32((const float *)bgx.contents, rgx, nc) < 1e-5,
                  "pillar1 extreme split %g parity", (double)splits[si]);
        }
        CHECK_OK(bm_gpu_eda_set_split(het, 0.0f), "pillar1 auto split");
        for (int call = 0; call < 66; call++) {
            CHECK_OK(bm_gpu_eda_hpwl_grad_f32(
                         het, &d, (__bridge void *)bnp, (__bridge void *)bpc,
                         (__bridge void *)box, (__bridge void *)boy,
                         (__bridge void *)bnw, (__bridge void *)bcx,
                         (__bridge void *)bcy, (__bridge void *)bgx,
                         (__bridge void *)bgy, NULL, NULL,
                         (__bridge void *)btot, NULL, NULL),
                     "pillar1 recal call %d", call);
        }
        CHECK(rel_l2_f32((const float *)bgx.contents, rgx, nc) < 1e-5,
              "pillar1 66-call recal parity");
        free(np); free(pc); free(ox); free(oy); free(nw); free(cx); free(cy);
    }

    // 2. Pillar 4 Legalize: extreme splits + non-128B row fallback + 66 steady info==NULL calls
    {
        const uint32_t nr = 32u, per_r = 32u, nc = nr * per_r;
        uint32_t rp[33];
        float xi[1024], cw[1024], rxo[1024], rtot[3];
        for (uint32_t r = 0u; r <= nr; r++) rp[r] = r * per_r;
        for (uint32_t i = 0u; i < nc; i++) {
            cw[i] = 1.5f;
            xi[i] = (float)((i % per_r) * 1.8 + 5.0 * (rng_u01(&rng) - 0.5));
        }
        bm_eda_legalize_desc d = {nr, nc, 0.0f, 80.0f, 0.0f, 0u};
        CHECK_OK(bm_cpu_eda_legalize_rows_f32(&d, rp, NULL, xi, cw, NULL, rxo,
                                              rtot, NULL, NULL),
                 "recal pillar4 ref");
        id<MTLBuffer> brp = hw_sh_copy(dev, rp, sizeof rp);
        id<MTLBuffer> bxi = hw_sh_copy(dev, xi, sizeof xi);
        id<MTLBuffer> bcw = hw_sh_copy(dev, cw, sizeof cw);
        id<MTLBuffer> bxo = hw_sh(dev, sizeof xi), btot = hw_sh(dev, 16u);
        for (int si = 0; si < 3; si++) {
            CHECK_OK(bm_gpu_eda_set_split(het, splits[si]), "pillar4 split");
            CHECK_OK(bm_gpu_eda_legalize_rows_f32(
                         het, &d, (__bridge void *)brp, NULL,
                         (__bridge void *)bxi, (__bridge void *)bcw, NULL,
                         (__bridge void *)bxo, (__bridge void *)btot, NULL,
                         NULL),
                     "pillar4 extreme split %g", (double)splits[si]);
            CHECK(rel_l2_f32((const float *)bxo.contents, rxo, nc) < 1e-5,
                  "pillar4 extreme split %g parity", (double)splits[si]);
        }
        CHECK_OK(bm_gpu_eda_set_split(het, 0.0f), "pillar4 auto split");
        for (int call = 0; call < 66; call++) {
            CHECK_OK(bm_gpu_eda_legalize_rows_f32(
                         het, &d, (__bridge void *)brp, NULL,
                         (__bridge void *)bxi, (__bridge void *)bcw, NULL,
                         (__bridge void *)bxo, (__bridge void *)btot, NULL,
                         NULL),
                     "pillar4 recal call %d", call);
        }
        CHECK(rel_l2_f32((const float *)bxo.contents, rxo, nc) < 1e-5,
              "pillar4 66-call recal parity");

        // Non-128B-aligned fallback: 3 rows with odd cell counts (5, 7, 9)
        uint32_t orp[4] = {0u, 5u, 12u, 21u};
        bm_eda_legalize_desc od = {3u, 21u, 0.0f, 30.0f, 0.0f, 0u};
        float orxo[21];
        CHECK_OK(bm_cpu_eda_legalize_rows_f32(&od, orp, NULL, xi, cw, NULL,
                                              orxo, rtot, NULL, NULL),
                 "pillar4 odd ref");
        id<MTLBuffer> borp = hw_sh_copy(dev, orp, sizeof orp);
        CHECK_OK(bm_gpu_eda_set_split(het, 0.5f), "pillar4 odd split");
        CHECK_OK(bm_gpu_eda_legalize_rows_f32(
                     het, &od, (__bridge void *)borp, NULL,
                     (__bridge void *)bxi, (__bridge void *)bcw, NULL,
                     (__bridge void *)bxo, (__bridge void *)btot, NULL, NULL),
                 "pillar4 odd non-128B fallback");
        CHECK(rel_l2_f32((const float *)bxo.contents, orxo, 21u) < 1e-5,
              "pillar4 odd fallback parity");
    }

    // 3. Pillar 5 STA: extreme splits + odd-pin fallback + 66 steady info==NULL calls
    {
        const uint32_t np = 256u, nc = 8u;
        uint32_t *lp, *lpin, *ip, *is, *op, *od, *oe, ne = 0u;
        bm_eda_sta_arc *arcs;
        bm_eda_sta_corner *crns;
        float *slew, *pil, *pie, *por, *poh;
        build_sta_dag(&rng, np, 8u, nc, &lp, &lpin, &ip, &is, &op, &od, &oe,
                      &arcs, &crns, &slew, &pil, &pie, &por, &poh, &ne);
        const uint32_t nl = find_n_levels(lp, np);
        bm_eda_sta_desc d = {np, ne, nl, nc, 0u};
        const size_t ncp = (size_t)nc * np;
        float *rss = (float *)malloc(ncp * 4u), *rsh = (float *)malloc(ncp * 4u);
        float *rcm = (float *)malloc((size_t)nc * 16u);
        CHECK_OK(bm_cpu_eda_sta_propagate_f32(&d, lp, lpin, ip, is, op, od, oe,
                                              arcs, crns, slew, NULL, NULL,
                                              NULL, NULL, NULL, NULL, NULL,
                                              NULL, rss, rsh, rcm, NULL, NULL),
                 "recal pillar5 ref");
        id<MTLBuffer> blp = hw_sh_copy(dev, lp, ((size_t)nl + 1u) * 4u);
        id<MTLBuffer> blpin = hw_sh_copy(dev, lpin, np * 4u);
        id<MTLBuffer> bip = hw_sh_copy(dev, ip, (np + 1u) * 4u);
        id<MTLBuffer> bis = hw_sh_copy(dev, is, ne * 4u);
        id<MTLBuffer> bop = hw_sh_copy(dev, op, (np + 1u) * 4u);
        id<MTLBuffer> bod = hw_sh_copy(dev, od, ne * 4u);
        id<MTLBuffer> boe = hw_sh_copy(dev, oe, ne * 4u);
        id<MTLBuffer> barcs = hw_sh_copy(dev, arcs, ne * sizeof(bm_eda_sta_arc));
        id<MTLBuffer> bcrns = hw_sh_copy(dev, crns, nc * sizeof(bm_eda_sta_corner));
        id<MTLBuffer> bslew = hw_sh_copy(dev, slew, np * 4u);
        id<MTLBuffer> bss = hw_sh(dev, ncp * 4u), bsh = hw_sh(dev, ncp * 4u);
        id<MTLBuffer> bcm = hw_sh(dev, nc * 16u);

        for (int si = 0; si < 3; si++) {
            CHECK_OK(bm_gpu_eda_set_split(het, splits[si]), "pillar5 split");
            CHECK_OK(bm_gpu_eda_sta_propagate_f32(
                         het, &d, (__bridge void *)blp, (__bridge void *)blpin,
                         (__bridge void *)bip, (__bridge void *)bis,
                         (__bridge void *)bop, (__bridge void *)bod,
                         (__bridge void *)boe, (__bridge void *)barcs,
                         (__bridge void *)bcrns, (__bridge void *)bslew, NULL,
                         NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                         (__bridge void *)bss, (__bridge void *)bsh,
                         (__bridge void *)bcm, NULL, NULL),
                     "pillar5 extreme split %g", (double)splits[si]);
            CHECK(rel_l2_f32((const float *)bss.contents, rss, ncp) < 1e-5,
                  "pillar5 extreme split %g parity", (double)splits[si]);
        }
        CHECK_OK(bm_gpu_eda_set_split(het, 0.0f), "pillar5 auto split");
        for (int call = 0; call < 66; call++) {
            CHECK_OK(bm_gpu_eda_sta_propagate_f32(
                         het, &d, (__bridge void *)blp, (__bridge void *)blpin,
                         (__bridge void *)bip, (__bridge void *)bis,
                         (__bridge void *)bop, (__bridge void *)bod,
                         (__bridge void *)boe, (__bridge void *)barcs,
                         (__bridge void *)bcrns, (__bridge void *)bslew, NULL,
                         NULL, NULL, NULL, NULL, NULL, NULL, NULL,
                         (__bridge void *)bss, (__bridge void *)bsh,
                         (__bridge void *)bcm, NULL, NULL),
                     "pillar5 recal call %d", call);
        }
        CHECK(rel_l2_f32((const float *)bss.contents, rss, ncp) < 1e-5,
              "pillar5 66-call recal parity");
        free(lp); free(lpin); free(ip); free(is); free(op); free(od); free(oe);
        free(arcs); free(crns); free(slew); free(pil); free(pie); free(por);
        free(poh); free(rss); free(rsh); free(rcm);
    }

    bm_gpu_eda_free(het);
}

// ---------------------------------------------------------------------------
// HW Test 5: Single-CB 6-Op _encode Chaining (off4=4u, 0xA5 Canaries),
//            12 Concurrent In-Flight CBs & Pre-Encoder Error Atomicity
// ---------------------------------------------------------------------------

static void test_hw_single_cb_encode_and_inflight(id<MTLDevice> dev,
                                                  id<MTLCommandQueue> q)
{
    bm_gpu_eda *gpu = NULL;
    CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                               BM_EDA_GPU, &gpu, NULL, 0u),
             "enc create GPU");
    const size_t off4 = 4u;
    rng64 rng = {0x164e0cull};

    // Prepare all 6 ops inputs & CPU references
    uint32_t *np, *pc, n_pins = 0u;
    float *ox, *oy, *nw, *cx, *cy;
    build_netlist(&rng, 64u, 64u, 0u, 64.0f, 64.0f, &np, &pc, &ox, &oy, &nw,
                  &cx, &cy, &n_pins);
    float cw[64], ch[64];
    for (int i = 0; i < 64; i++) { cw[i] = 2.0f; ch[i] = 2.0f; }

    bm_eda_hpwl_desc d1 = {64u, 64u, n_pins, BM_EDA_WL_WA, 2.0f, 0u};
    bm_eda_density_desc d2 = {64u, 16u, 16u, 64.0f, 64.0f, 0.7f, 0u};
    bm_eda_place_desc d3 = {64u,  64u,   n_pins, 16u,  16u,  3u,
                            BM_EDA_WL_WA, 64.0f, 64.0f, 2.0f, 0.7f,
                            0.1f, 1.05f, 0.4f,   0.05f, 2.0f,  0u};
    uint32_t rp[5] = {0u, 16u, 32u, 48u, 64u};
    bm_eda_legalize_desc d4 = {4u, 64u, 0.0f, 64.0f, 0.0f, 0u};

    uint32_t *lp, *lpin, *ip, *is, *op, *od, *oe, ne = 0u;
    bm_eda_sta_arc *arcs;
    bm_eda_sta_corner *crns;
    float *slew, *pil, *pie, *por, *poh;
    build_sta_dag(&rng, 64u, 6u, 4u, &lp, &lpin, &ip, &is, &op, &od, &oe,
                  &arcs, &crns, &slew, &pil, &pie, &por, &poh, &ne);
    const uint32_t nl = find_n_levels(lp, 64u);
    bm_eda_sta_desc d5 = {64u, ne, nl, 4u, 0u};

    bm_eda_route_net rnets[32];
    for (int i = 0; i < 32; i++) {
        rnets[i] = (bm_eda_route_net){rng_range(&rng, 16u), rng_range(&rng, 16u),
                                      rng_range(&rng, 16u), rng_range(&rng, 16u)};
    }
    uint32_t hc[240], vc[240];
    for (int i = 0; i < 240; i++) { hc[i] = 4u; vc[i] = 4u; }
    bm_eda_route_desc d6 = {16u, 16u, 4u, 32u, 3u, 2u, 8u, 4u, 64u, 32u, 0u};

    // CPU references
    float r1_gx[64], r1_gy[64], r1_tot[2];
    float r2_fx[64], r2_fy[64], r2_tot[4];
    float r3_xo[64], r3_yo[64], r3_met[4];
    float r4_xo[64], r4_tot[3];
    float r5_ss[256], r5_sh[256], r5_cm[16];
    uint32_t r6_hu[240], r6_vu[240], r6_tot[4];
    bm_eda_route_path r6_p[32];
    CHECK_OK(bm_cpu_eda_hpwl_grad_f32(&d1, np, pc, ox, oy, nw, cx, cy, r1_gx,
                                      r1_gy, NULL, NULL, r1_tot, NULL, NULL),
             "enc ref 1");
    CHECK_OK(bm_cpu_eda_density_efield_f32(&d2, cx, cy, cw, ch, NULL, NULL,
                                           NULL, NULL, NULL, r2_fx, r2_fy,
                                           r2_tot, NULL, NULL),
             "enc ref 2");
    CHECK_OK(bm_cpu_eda_place_step_f32(&d3, np, pc, ox, oy, nw, cx, cy, cw, ch,
                                       NULL, r3_xo, r3_yo, r3_met, NULL, NULL),
             "enc ref 3");
    CHECK_OK(bm_cpu_eda_legalize_rows_f32(&d4, rp, NULL, cx, cw, NULL, r4_xo,
                                          r4_tot, NULL, NULL),
             "enc ref 4");
    CHECK_OK(bm_cpu_eda_sta_propagate_f32(&d5, lp, lpin, ip, is, op, od, oe,
                                          arcs, crns, slew, NULL, NULL, NULL,
                                          NULL, NULL, NULL, NULL, NULL, r5_ss,
                                          r5_sh, r5_cm, NULL, NULL),
             "enc ref 5");
    CHECK_OK(bm_cpu_eda_global_route_u32(&d6, rnets, hc, vc, r6_hu, r6_vu, r6_p,
                                         r6_tot, NULL, NULL),
             "enc ref 6");

    // Input buffers at off4 = 4u (with 0xA5 guard bytes before & after)
    id<MTLBuffer> bnp = hw_guard_buf(dev, 65u * 4u, off4);
    memcpy((uint8_t *)bnp.contents + off4, np, 65u * 4u);
    id<MTLBuffer> bpc = hw_guard_buf(dev, n_pins * 4u, off4);
    memcpy((uint8_t *)bpc.contents + off4, pc, n_pins * 4u);
    id<MTLBuffer> box = hw_guard_buf(dev, n_pins * 4u, off4);
    memcpy((uint8_t *)box.contents + off4, ox, n_pins * 4u);
    id<MTLBuffer> boy = hw_guard_buf(dev, n_pins * 4u, off4);
    memcpy((uint8_t *)boy.contents + off4, oy, n_pins * 4u);
    id<MTLBuffer> bnw = hw_guard_buf(dev, 64u * 4u, off4);
    memcpy((uint8_t *)bnw.contents + off4, nw, 64u * 4u);
    id<MTLBuffer> bcx = hw_guard_buf(dev, 64u * 4u, off4);
    memcpy((uint8_t *)bcx.contents + off4, cx, 64u * 4u);
    id<MTLBuffer> bcy = hw_guard_buf(dev, 64u * 4u, off4);
    memcpy((uint8_t *)bcy.contents + off4, cy, 64u * 4u);
    id<MTLBuffer> bcw = hw_guard_buf(dev, 64u * 4u, off4);
    memcpy((uint8_t *)bcw.contents + off4, cw, 64u * 4u);
    id<MTLBuffer> bch = hw_guard_buf(dev, 64u * 4u, off4);
    memcpy((uint8_t *)bch.contents + off4, ch, 64u * 4u);
    id<MTLBuffer> brp = hw_guard_buf(dev, sizeof rp, off4);
    memcpy((uint8_t *)brp.contents + off4, rp, sizeof rp);

    id<MTLBuffer> blp = hw_guard_buf(dev, ((size_t)nl + 1u) * 4u, off4);
    memcpy((uint8_t *)blp.contents + off4, lp, ((size_t)nl + 1u) * 4u);
    id<MTLBuffer> blpin = hw_guard_buf(dev, 64u * 4u, off4);
    memcpy((uint8_t *)blpin.contents + off4, lpin, 64u * 4u);
    id<MTLBuffer> bip = hw_guard_buf(dev, 65u * 4u, off4);
    memcpy((uint8_t *)bip.contents + off4, ip, 65u * 4u);
    id<MTLBuffer> bis = hw_guard_buf(dev, ne * 4u, off4);
    memcpy((uint8_t *)bis.contents + off4, is, ne * 4u);
    id<MTLBuffer> bop = hw_guard_buf(dev, 65u * 4u, off4);
    memcpy((uint8_t *)bop.contents + off4, op, 65u * 4u);
    id<MTLBuffer> bod = hw_guard_buf(dev, ne * 4u, off4);
    memcpy((uint8_t *)bod.contents + off4, od, ne * 4u);
    id<MTLBuffer> boe = hw_guard_buf(dev, ne * 4u, off4);
    memcpy((uint8_t *)boe.contents + off4, oe, ne * 4u);
    id<MTLBuffer> barcs = hw_guard_buf(dev, ne * sizeof(bm_eda_sta_arc), off4);
    memcpy((uint8_t *)barcs.contents + off4, arcs, ne * sizeof(bm_eda_sta_arc));
    id<MTLBuffer> bcrns = hw_guard_buf(dev, 4u * sizeof(bm_eda_sta_corner), off4);
    memcpy((uint8_t *)bcrns.contents + off4, crns, 4u * sizeof(bm_eda_sta_corner));
    id<MTLBuffer> bslew = hw_guard_buf(dev, 64u * 4u, off4);
    memcpy((uint8_t *)bslew.contents + off4, slew, 64u * 4u);

    id<MTLBuffer> brnets = hw_guard_buf(dev, sizeof rnets, off4);
    memcpy((uint8_t *)brnets.contents + off4, rnets, sizeof rnets);
    id<MTLBuffer> bhc = hw_guard_buf(dev, sizeof hc, off4);
    memcpy((uint8_t *)bhc.contents + off4, hc, sizeof hc);
    id<MTLBuffer> bvc = hw_guard_buf(dev, sizeof vc, off4);
    memcpy((uint8_t *)bvc.contents + off4, vc, sizeof vc);

    // Output & summary buffers at off4 = 4u
    id<MTLBuffer> o1_gx = hw_guard_buf(dev, 256u, off4);
    id<MTLBuffer> o1_gy = hw_guard_buf(dev, 256u, off4);
    id<MTLBuffer> o1_tot = hw_guard_buf(dev, 8u, off4);
    id<MTLBuffer> o1_sum = hw_guard_buf(dev, 16u, off4);

    id<MTLBuffer> o2_fx = hw_guard_buf(dev, 256u, off4);
    id<MTLBuffer> o2_fy = hw_guard_buf(dev, 256u, off4);
    id<MTLBuffer> o2_tot = hw_guard_buf(dev, 16u, off4);
    id<MTLBuffer> o2_sum = hw_guard_buf(dev, 16u, off4);

    id<MTLBuffer> o3_xo = hw_guard_buf(dev, 256u, off4);
    id<MTLBuffer> o3_yo = hw_guard_buf(dev, 256u, off4);
    id<MTLBuffer> o3_met = hw_guard_buf(dev, 16u, off4);
    id<MTLBuffer> o3_sum = hw_guard_buf(dev, 16u, off4);

    id<MTLBuffer> o4_xo = hw_guard_buf(dev, 256u, off4);
    id<MTLBuffer> o4_tot = hw_guard_buf(dev, 12u, off4);
    id<MTLBuffer> o4_sum = hw_guard_buf(dev, 16u, off4);

    id<MTLBuffer> o5_ss = hw_guard_buf(dev, 256u * 4u, off4);
    id<MTLBuffer> o5_sh = hw_guard_buf(dev, 256u * 4u, off4);
    id<MTLBuffer> o5_cm = hw_guard_buf(dev, 16u * 4u, off4);
    id<MTLBuffer> o5_sum = hw_guard_buf(dev, 16u, off4);

    id<MTLBuffer> o6_hu = hw_guard_buf(dev, sizeof hc, off4);
    id<MTLBuffer> o6_vu = hw_guard_buf(dev, sizeof vc, off4);
    id<MTLBuffer> o6_p = hw_guard_buf(dev, sizeof r6_p, off4);
    id<MTLBuffer> o6_tot = hw_guard_buf(dev, 16u, off4);
    id<MTLBuffer> o6_sum = hw_guard_buf(dev, 16u, off4);

    // Chain ALL 6 _encode APIs into ONE command buffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK_OK(bm_gpu_eda_hpwl_grad_f32_encode(
                 gpu, (__bridge void *)cb, &d1, (__bridge void *)bnp, off4,
                 (__bridge void *)bpc, off4, (__bridge void *)box, off4,
                 (__bridge void *)boy, off4, (__bridge void *)bnw, off4,
                 (__bridge void *)bcx, off4, (__bridge void *)bcy, off4,
                 (__bridge void *)o1_gx, off4, (__bridge void *)o1_gy, off4,
                 NULL, 0u, NULL, 0u, (__bridge void *)o1_tot, off4,
                 (__bridge void *)o1_sum, off4),
             "single-CB enc 1");
    CHECK_OK(bm_gpu_eda_density_efield_f32_encode(
                 gpu, (__bridge void *)cb, &d2, (__bridge void *)bcx, off4,
                 (__bridge void *)bcy, off4, (__bridge void *)bcw, off4,
                 (__bridge void *)bch, off4, NULL, 0u, NULL, 0u, NULL, 0u, NULL,
                 0u, NULL, 0u, (__bridge void *)o2_fx, off4,
                 (__bridge void *)o2_fy, off4, (__bridge void *)o2_tot, off4,
                 (__bridge void *)o2_sum, off4),
             "single-CB enc 2");
    CHECK_OK(bm_gpu_eda_place_step_f32_encode(
                 gpu, (__bridge void *)cb, &d3, (__bridge void *)bnp, off4,
                 (__bridge void *)bpc, off4, (__bridge void *)box, off4,
                 (__bridge void *)boy, off4, (__bridge void *)bnw, off4,
                 (__bridge void *)bcx, off4, (__bridge void *)bcy, off4,
                 (__bridge void *)bcw, off4, (__bridge void *)bch, off4, NULL,
                 0u, (__bridge void *)o3_xo, off4, (__bridge void *)o3_yo, off4,
                 (__bridge void *)o3_met, off4, (__bridge void *)o3_sum, off4),
             "single-CB enc 3");
    CHECK_OK(bm_gpu_eda_legalize_rows_f32_encode(
                 gpu, (__bridge void *)cb, &d4, (__bridge void *)brp, off4,
                 NULL, 0u, (__bridge void *)bcx, off4, (__bridge void *)bcw,
                 off4, NULL, 0u, (__bridge void *)o4_xo, off4,
                 (__bridge void *)o4_tot, off4, (__bridge void *)o4_sum, off4),
             "single-CB enc 4");
    CHECK_OK(bm_gpu_eda_sta_propagate_f32_encode(
                 gpu, (__bridge void *)cb, &d5, (__bridge void *)blp, off4,
                 (__bridge void *)blpin, off4, (__bridge void *)bip, off4,
                 (__bridge void *)bis, off4, (__bridge void *)bop, off4,
                 (__bridge void *)bod, off4, (__bridge void *)boe, off4,
                 (__bridge void *)barcs, off4, (__bridge void *)bcrns, off4,
                 (__bridge void *)bslew, off4, NULL, 0u, NULL, 0u, NULL, 0u,
                 NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u,
                 (__bridge void *)o5_ss, off4, (__bridge void *)o5_sh, off4,
                 (__bridge void *)o5_cm, off4, (__bridge void *)o5_sum, off4),
             "single-CB enc 5");
    CHECK_OK(bm_gpu_eda_global_route_u32_encode(
                 gpu, (__bridge void *)cb, &d6, (__bridge void *)brnets, off4,
                 (__bridge void *)bhc, off4, (__bridge void *)bvc, off4,
                 (__bridge void *)o6_hu, off4, (__bridge void *)o6_vu, off4,
                 (__bridge void *)o6_p, off4, (__bridge void *)o6_tot, off4,
                 (__bridge void *)o6_sum, off4),
             "single-CB enc 6");

    // Pre-encoder error atomicity: reject unaligned offset=2 without touching CB!
    CHECK(bm_gpu_eda_hpwl_grad_f32_encode(
              gpu, (__bridge void *)cb, &d1, (__bridge void *)bnp, 2u,
              (__bridge void *)bpc, off4, NULL, 0u, NULL, 0u, NULL, 0u,
              (__bridge void *)bcx, off4, (__bridge void *)bcy, off4,
              (__bridge void *)o1_gx, off4, (__bridge void *)o1_gy, off4, NULL,
              0u, NULL, 0u, (__bridge void *)o1_tot, off4, NULL, 0u) ==
              BM_ERR_ARG,
          "pre-encoder error atomicity");

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB completed");

    // Verify zero canary corruption + exact parity + summary status == 0.0f
    hw_check_guard(o1_gx, 256u, off4, "o1_gx");
    hw_check_guard(o1_gy, 256u, off4, "o1_gy");
    hw_check_guard(o1_tot, 8u, off4, "o1_tot");
    hw_check_guard(o1_sum, 16u, off4, "o1_sum");
    hw_check_guard(o2_fx, 256u, off4, "o2_fx");
    hw_check_guard(o2_fy, 256u, off4, "o2_fy");
    hw_check_guard(o2_tot, 16u, off4, "o2_tot");
    hw_check_guard(o2_sum, 16u, off4, "o2_sum");
    hw_check_guard(o3_xo, 256u, off4, "o3_xo");
    hw_check_guard(o3_yo, 256u, off4, "o3_yo");
    hw_check_guard(o3_met, 16u, off4, "o3_met");
    hw_check_guard(o3_sum, 16u, off4, "o3_sum");
    hw_check_guard(o4_xo, 256u, off4, "o4_xo");
    hw_check_guard(o4_tot, 12u, off4, "o4_tot");
    hw_check_guard(o4_sum, 16u, off4, "o4_sum");
    hw_check_guard(o5_ss, 256u * 4u, off4, "o5_ss");
    hw_check_guard(o5_sh, 256u * 4u, off4, "o5_sh");
    hw_check_guard(o5_cm, 16u * 4u, off4, "o5_cm");
    hw_check_guard(o5_sum, 16u, off4, "o5_sum");
    hw_check_guard(o6_hu, sizeof hc, off4, "o6_hu");
    hw_check_guard(o6_vu, sizeof vc, off4, "o6_vu");
    hw_check_guard(o6_p, sizeof r6_p, off4, "o6_p");
    hw_check_guard(o6_tot, 16u, off4, "o6_tot");
    hw_check_guard(o6_sum, 16u, off4, "o6_sum");

    CHECK(rel_l2_f32((const float *)((uint8_t *)o1_gx.contents + off4), r1_gx, 64u) < 1e-5,
          "single-CB pillar1 parity");
    CHECK(rel_l2_f32((const float *)((uint8_t *)o2_fx.contents + off4), r2_fx, 64u) < 1e-4,
          "single-CB pillar2 parity");
    CHECK(rel_l2_f32((const float *)((uint8_t *)o3_xo.contents + off4), r3_xo, 64u) < 2e-4,
          "single-CB pillar3 parity");
    CHECK(rel_l2_f32((const float *)((uint8_t *)o4_xo.contents + off4), r4_xo, 64u) < 1e-5,
          "single-CB pillar4 parity");
    CHECK(rel_l2_f32((const float *)((uint8_t *)o5_ss.contents + off4), r5_ss, 256u) < 1e-5,
          "single-CB pillar5 parity");
    CHECK(memcmp((uint8_t *)o6_hu.contents + off4, r6_hu, sizeof hc) == 0 &&
              memcmp((uint8_t *)o6_vu.contents + off4, r6_vu, sizeof vc) == 0,
          "single-CB pillar6 bit-exact parity");
    id<MTLBuffer> sums[6] = {o1_sum, o2_sum, o3_sum, o4_sum, o5_sum, o6_sum};
    for (int k = 0; k < 6; k++) {
        const float *sp = (const float *)((uint8_t *)sums[k].contents + off4);
        CHECK(sp[3] == 0.0f && isfinite(sp[0]) && isfinite(sp[1]) &&
                  sp[1] >= sp[0],
              "single-CB summary[%d] (%g,%g,%g,%g)", k, (double)sp[0],
              (double)sp[1], (double)sp[2], (double)sp[3]);
    }

    // 12 concurrent in-flight command buffers (verifies per-slot MTLSharedEvent pool)
    {
        NSMutableArray<id<MTLCommandBuffer>> *cbs =
            [NSMutableArray arrayWithCapacity:12u];
        NSMutableArray<id<MTLBuffer>> *gxs = [NSMutableArray arrayWithCapacity:12u];
        NSMutableArray<id<MTLBuffer>> *gys = [NSMutableArray arrayWithCapacity:12u];
        NSMutableArray<id<MTLBuffer>> *tots = [NSMutableArray arrayWithCapacity:12u];
        for (int k = 0; k < 12; k++) {
            id<MTLBuffer> gx = hw_sh(dev, 256u), gy = hw_sh(dev, 256u);
            id<MTLBuffer> tot = hw_sh(dev, 8u);
            id<MTLCommandBuffer> icb = [q commandBuffer];
            CHECK_OK(bm_gpu_eda_hpwl_grad_f32_encode(
                         gpu, (__bridge void *)icb, &d1, (__bridge void *)bnp,
                         off4, (__bridge void *)bpc, off4, (__bridge void *)box,
                         off4, (__bridge void *)boy, off4, (__bridge void *)bnw,
                         off4, (__bridge void *)bcx, off4, (__bridge void *)bcy,
                         off4, (__bridge void *)gx, 0u, (__bridge void *)gy, 0u,
                         NULL, 0u, NULL, 0u, (__bridge void *)tot, 0u, NULL,
                         0u),
                     "inflight cb %d", k);
            [icb commit];
            [cbs addObject:icb];
            [gxs addObject:gx];
            [gys addObject:gy];
            [tots addObject:tot];
        }
        for (int k = 0; k < 12; k++) {
            [cbs[k] waitUntilCompleted];
            CHECK(cbs[k].status == MTLCommandBufferStatusCompleted,
                  "inflight %d completed", k);
            CHECK(rel_l2_f32((const float *)gxs[k].contents, r1_gx, 64u) < 1e-5,
                  "inflight %d parity", k);
        }
    }

    free(np); free(pc); free(ox); free(oy); free(nw); free(cx); free(cy);
    free(lp); free(lpin); free(ip); free(is); free(op); free(od); free(oe);
    free(arcs); free(crns); free(slew); free(pil); free(pie); free(por);
    free(poh);
    bm_gpu_eda_free(gpu);
}

// ---------------------------------------------------------------------------
// HW Test 6: 4-Caller Shared-Handle GPU & HETERO TSan Stress
// ---------------------------------------------------------------------------

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    bm_gpu_eda *gpu;
    bm_gpu_eda *het;
    uint32_t tid;
} hw_tsan_arg;

static void *hw_tsan_worker(void *ptr)
{
    const hw_tsan_arg *a = (const hw_tsan_arg *)ptr;
    @autoreleasepool {
        rng64 rng = {0x1649900ull + a->tid * 131ull};
        uint32_t *np, *pc, n_pins = 0u;
        float *ox, *oy, *nw, *cx, *cy;
        build_netlist(&rng, 128u, 128u, 0u, 64.0f, 64.0f, &np, &pc, &ox, &oy,
                      &nw, &cx, &cy, &n_pins);
        bm_eda_hpwl_desc hd = {128u, 128u, n_pins, BM_EDA_WL_WA, 2.0f, 0u};
        id<MTLBuffer> bnp = hw_sh_copy(a->dev, np, 129u * 4u);
        id<MTLBuffer> bpc = hw_sh_copy(a->dev, pc, n_pins * 4u);
        id<MTLBuffer> bcx = hw_sh_copy(a->dev, cx, 128u * 4u);
        id<MTLBuffer> bcy = hw_sh_copy(a->dev, cy, 128u * 4u);
        id<MTLBuffer> bgx = hw_sh(a->dev, 128u * 4u), bgy = hw_sh(a->dev, 128u * 4u);
        id<MTLBuffer> btot = hw_sh(a->dev, 8u);

        uint32_t rp[5] = {0u, 32u, 64u, 96u, 128u};
        float cw[128];
        for (int i = 0; i < 128; i++) cw[i] = 1.5f;
        bm_eda_legalize_desc ld = {4u, 128u, 0.0f, 80.0f, 0.0f, 0u};
        id<MTLBuffer> brp = hw_sh_copy(a->dev, rp, sizeof rp);
        id<MTLBuffer> bcw = hw_sh_copy(a->dev, cw, sizeof cw);
        id<MTLBuffer> bxo = hw_sh(a->dev, 128u * 4u), ltot = hw_sh(a->dev, 16u);

        bm_gpu_eda *cs[2] = {a->gpu, a->het};
        for (int k = 0; k < 4; k++) {
            bm_gpu_eda *c = cs[k & 1];
            CHECK_OK(bm_gpu_eda_hpwl_grad_f32(
                         c, &hd, (__bridge void *)bnp, (__bridge void *)bpc,
                         NULL, NULL, NULL, (__bridge void *)bcx,
                         (__bridge void *)bcy, (__bridge void *)bgx,
                         (__bridge void *)bgy, NULL, NULL,
                         (__bridge void *)btot, NULL, NULL),
                     "hw tsan pillar1");
            CHECK_OK(bm_gpu_eda_legalize_rows_f32(
                         c, &ld, (__bridge void *)brp, NULL,
                         (__bridge void *)bcx, (__bridge void *)bcw, NULL,
                         (__bridge void *)bxo, (__bridge void *)ltot, NULL,
                         NULL),
                     "hw tsan pillar4");
        }
        free(np); free(pc); free(ox); free(oy); free(nw); free(cx); free(cy);
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_eda *gpu = NULL, *het = NULL;
    CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                               BM_EDA_GPU, &gpu, NULL, 0u),
             "hw tsan gpu");
    CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                               BM_EDA_HETERO, &het, NULL, 0u),
             "hw tsan het");
    CHECK_OK(bm_gpu_eda_set_split(het, 0.5f), "hw tsan split");
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (hw_tsan_arg){dev, gpu, het, i};
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0,
              "pthread_create hw tsan");
    }
    for (uint32_t i = 0u; i < 4u; i++) pthread_join(th[i], NULL);
    bm_gpu_eda_free(gpu);
    bm_gpu_eda_free(het);
}

static void test_cpu_audit_hardening(void)
{
    // 1. STA helper pointer overlap checks
    {
        uint32_t in_ptr[4] = {0u, 0u, 1u, 2u};
        uint32_t in_src[2] = {0u, 1u};
        uint32_t out_ptr[4], out_dst[2], out_eid[2];
        CHECK(bm_eda_sta_build_rev_csr(3u, 2u, in_ptr, in_src, in_ptr, out_dst,
                                       out_eid) == BM_ERR_ARG,
              "sta_build_rev_csr overlap out_ptr==in_ptr");
        CHECK(bm_eda_sta_build_rev_csr(3u, 2u, in_ptr, in_src, out_ptr, in_src,
                                       out_eid) == BM_ERR_ARG,
              "sta_build_rev_csr overlap out_dst==in_src");
        uint32_t nl = 0u, lp[4], lpin[3];
        CHECK(bm_eda_sta_toposort_levels(3u, 2u, in_ptr, in_src, &nl, in_ptr,
                                         lpin) == BM_ERR_ARG,
              "sta_toposort_levels overlap level_ptr==in_ptr");
        CHECK(bm_eda_sta_toposort_levels(3u, 2u, in_ptr, in_src, &nl, lp,
                                         in_src) == BM_ERR_ARG,
              "sta_toposort_levels overlap level_pins==in_src");
    }

    // 2. HPWL accumulated gradient overflow (finite w_hpwl, +Inf sum on grad_x)
    {
        uint32_t np[5] = {0u, 2u, 4u, 6u, 8u};
        uint32_t pc[8] = {0u, 1u, 0u, 1u, 0u, 1u, 0u, 1u};
        float nw[4] = {1.5e38f, 1.5e38f, 1.5e38f, 1.5e38f};
        float cx[2] = {0.0f, 1.0e-4f}, cy[2] = {0.0f, 0.0f};
        float gx[2], gy[2], tot[2];
        bm_eda_hpwl_desc hd = {2u, 4u, 8u, BM_EDA_WL_WA, 1.0e-6f, 0u};
        bm_eda_params p1 = {1u, 0u}, p4 = {4u, 0u};
        CHECK(bm_cpu_eda_hpwl_grad_f32(&hd, np, pc, NULL, NULL, nw, cx, cy, gx,
                                       gy, NULL, NULL, tot, &p1, NULL) ==
                  BM_ERR_NONFINITE,
              "cpu hpwl accum grad overflow 1T");
        CHECK(bm_cpu_eda_hpwl_grad_f32(&hd, np, pc, NULL, NULL, nw, cx, cy, gx,
                                       gy, NULL, NULL, tot, &p4, NULL) ==
                  BM_ERR_NONFINITE,
              "cpu hpwl accum grad overflow 4T");
    }

    // 3. Density extreme tiny die (die_w = die_h = 1e-19f: bx*by & bx^2 FTZ)
    {
        const float die = 1.0e-19f;
        float cx[4] = {0.1f * die, 0.3f * die, 0.5f * die, 0.7f * die};
        float cy[4] = {0.1f * die, 0.2f * die, 0.6f * die, 0.7f * die};
        float cw[4] = {0.2f * die, 0.2f * die, 0.2f * die, 0.2f * die};
        float ch[4] = {0.2f * die, 0.2f * die, 0.2f * die, 0.2f * die};
        float rho[64], phi[64], ex[64], ey[64], fx[4], fy[4], tot[4];
        bm_eda_density_desc dd = {4u, 8u, 8u, die, die, 0.1f, 0u};
        CHECK_OK(bm_cpu_eda_density_efield_f32(&dd, cx, cy, cw, ch, NULL, rho,
                                               phi, ex, ey, fx, fy, tot, NULL,
                                               NULL),
                 "cpu tiny-die density");
        double rho_sum = 0.0;
        for (int k = 0; k < 64; k++) {
            CHECK(isfinite(rho[k]) && isfinite(phi[k]) && isfinite(ex[k]) &&
                      isfinite(ey[k]),
                  "cpu tiny-die bin %d finite", k);
            rho_sum += (double)rho[k];
        }
        // Expected sum(rho) = 4 * (0.2*die)^2 / (die/8)^2 = 4 * 0.04 * 64 = 10.24
        CHECK(fabs(rho_sum - 10.24) < 1e-3, "cpu tiny-die rho conservation (%g)",
              rho_sum);
        CHECK(isfinite(tot[0]) && isfinite(tot[1]) && isfinite(tot[2]) &&
                  tot[2] > 0.0f && isfinite(tot[3]),
              "cpu tiny-die totals finite (%g,%g,%g,%g)", (double)tot[0],
              (double)tot[1], (double)tot[2], (double)tot[3]);
    }

    // 4. Nesterov place_step combined-gradient overflow returns BM_ERR_NONFINITE
    {
        uint32_t np[3] = {0u, 2u, 4u};
        uint32_t pc[4] = {0u, 1u, 1u, 2u};
        float cx[4] = {1.0f, 1.2f, 1.4f, 1.6f};
        float cy[4] = {1.0f, 1.1f, 1.2f, 1.3f};
        float cw[4] = {4.0f, 4.0f, 4.0f, 4.0f};
        float ch[4] = {4.0f, 4.0f, 4.0f, 4.0f};
        float xo[4], yo[4], met[4];
        bm_eda_place_desc pd = {4u, 2u, 4u, 8u, 8u, 2u, BM_EDA_WL_WA,
                                16.0f, 16.0f, 1.0f, 0.5f, 3.0e38f, 1.0f,
                                0.1f, 0.01f, 1.0f, 0u};
        CHECK(bm_cpu_eda_place_step_f32(&pd, np, pc, NULL, NULL, NULL, cx, cy,
                                        cw, ch, NULL, xo, yo, met, NULL,
                                        NULL) == BM_ERR_NONFINITE,
              "cpu place_step combined-grad overflow");
    }

    // 5. Abacus tiny-weight/coord PAVA merging + huge-weight overflow
    {
        uint32_t rp[2] = {0u, 8u};
        const float sc = 1.0e-20f;
        float xi[8] = {5.0f * sc, 2.0f * sc, 2.0f * sc, 1.0f * sc,
                       6.0f * sc, 4.0f * sc, 4.0f * sc, 3.0f * sc};
        float cw[8] = {1.0f * sc, 1.0f * sc, 1.0f * sc, 1.0f * sc,
                       1.0f * sc, 1.0f * sc, 1.0f * sc, 1.0f * sc};
        float wt[8] = {1.0e-20f, 2.0e-20f, 1.5e-20f, 3.0e-20f,
                       1.0e-20f, 2.5e-20f, 1.0e-20f, 2.0e-20f};
        float xo[8], tot[3];
        bm_eda_legalize_desc ld = {1u, 8u, 0.0f, 12.0f * sc, 0.0f, 0u};
        CHECK_OK(bm_cpu_eda_legalize_rows_f32(&ld, rp, NULL, xi, cw, wt, xo,
                                              tot, NULL, NULL),
                 "cpu abacus tiny-weight PAVA");
        for (int k = 1; k < 8; k++) {
            CHECK(xo[k] >= xo[k - 1] + cw[k - 1],
                  "cpu tiny-weight zero overlap k=%d", k);
        }
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_eda *gpu = NULL, *het = NULL;
    CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                               BM_EDA_GPU, &gpu, NULL, 0u),
             "hw audit gpu");
    CHECK_OK(bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                               BM_EDA_HETERO, &het, NULL, 0u),
             "hw audit het");
    CHECK_OK(bm_gpu_eda_set_split(het, 0.5f), "hw audit split");

    // 1. HETERO HPWL NONFINITE > RANGE on CPU slice (negative net_weight + NaN cell)
    {
        const uint32_t nn = 64u, nc = 128u, npins = 128u;
        uint32_t np[65], pc[128];
        float nw[64], cx[128], cy[128];
        for (uint32_t e = 0u; e <= nn; e++) np[e] = 2u * e;
        for (uint32_t e = 0u; e < nn; e++) {
            pc[2u * e] = 2u * e;
            pc[2u * e + 1u] = 2u * e + 1u;
            nw[e] = 1.0f;
        }
        for (uint32_t c = 0u; c < nc; c++) {
            cx[c] = (float)c;
            cy[c] = (float)c * 0.5f;
        }
        nw[40] = -1.0f; // RANGE in CPU slice
        cx[90] = NAN;   // NONFINITE in CPU slice (net 45)
        bm_eda_hpwl_desc hd = {nc, nn, npins, BM_EDA_WL_WA, 1.0f, 0u};
        id<MTLBuffer> bnp = hw_sh_copy(dev, np, sizeof np);
        id<MTLBuffer> bpc = hw_sh_copy(dev, pc, sizeof pc);
        id<MTLBuffer> bnw = hw_sh_copy(dev, nw, sizeof nw);
        id<MTLBuffer> bcx = hw_sh_copy(dev, cx, sizeof cx);
        id<MTLBuffer> bcy = hw_sh_copy(dev, cy, sizeof cy);
        id<MTLBuffer> bgx = hw_sh(dev, sizeof cx), bgy = hw_sh(dev, sizeof cy);
        id<MTLBuffer> btot = hw_sh(dev, 8u);
        CHECK(bm_gpu_eda_hpwl_grad_f32(
                  het, &hd, (__bridge void *)bnp, (__bridge void *)bpc, NULL,
                  NULL, (__bridge void *)bnw, (__bridge void *)bcx,
                  (__bridge void *)bcy, (__bridge void *)bgx,
                  (__bridge void *)bgy, NULL, NULL, (__bridge void *)btot,
                  NULL, NULL) == BM_ERR_NONFINITE,
              "hetero hpwl cpu-slice NONFINITE > RANGE");
    }

    // 2. GPU, HETERO, and _encode HPWL accumulated gradient overflow
    {
        const uint32_t nn = 64u, nc = 4u, npins = 128u;
        uint32_t np[65], pc[128];
        float nw[64], cx[4] = {0.0f, 1.0e-4f, 0.0f, 1.0e-4f};
        float cy[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t e = 0u; e <= nn; e++) np[e] = 2u * e;
        for (uint32_t e = 0u; e < nn; e++) {
            pc[2u * e] = 0u;
            pc[2u * e + 1u] = 1u;
            nw[e] = (e == 0u || e == 1u || e == 40u || e == 41u) ? 1.5e38f : 1.0f;
        }
        bm_eda_hpwl_desc hd = {nc, nn, npins, BM_EDA_WL_WA, 1.0e-6f, 0u};
        id<MTLBuffer> bnp = hw_sh_copy(dev, np, sizeof np);
        id<MTLBuffer> bpc = hw_sh_copy(dev, pc, sizeof pc);
        id<MTLBuffer> bnw = hw_sh_copy(dev, nw, sizeof nw);
        id<MTLBuffer> bcx = hw_sh_copy(dev, cx, sizeof cx);
        id<MTLBuffer> bcy = hw_sh_copy(dev, cy, sizeof cy);
        id<MTLBuffer> bgx = hw_sh(dev, sizeof cx), bgy = hw_sh(dev, sizeof cy);
        id<MTLBuffer> btot = hw_sh(dev, 8u), bsum = hw_sh(dev, 16u);
        CHECK(bm_gpu_eda_hpwl_grad_f32(
                  gpu, &hd, (__bridge void *)bnp, (__bridge void *)bpc, NULL,
                  NULL, (__bridge void *)bnw, (__bridge void *)bcx,
                  (__bridge void *)bcy, (__bridge void *)bgx,
                  (__bridge void *)bgy, NULL, NULL, (__bridge void *)btot,
                  NULL, NULL) == BM_ERR_NONFINITE,
              "gpu hpwl accum grad overflow");
        // Split 0.5: GPU sums 2*1.5e38 = 3e38 (finite), CPU sums 3e38 (finite),
        // HETERO merge sums 6e38 -> +Inf -> must return BM_ERR_NONFINITE!
        CHECK(bm_gpu_eda_hpwl_grad_f32(
                  het, &hd, (__bridge void *)bnp, (__bridge void *)bpc, NULL,
                  NULL, (__bridge void *)bnw, (__bridge void *)bcx,
                  (__bridge void *)bcy, (__bridge void *)bgx,
                  (__bridge void *)bgy, NULL, NULL, (__bridge void *)btot,
                  NULL, NULL) == BM_ERR_NONFINITE,
              "hetero hpwl cross-half merged grad overflow");
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK_OK(bm_gpu_eda_hpwl_grad_f32_encode(
                     gpu, (__bridge void *)cb, &hd, (__bridge void *)bnp, 0u,
                     (__bridge void *)bpc, 0u, NULL, 0u, NULL, 0u,
                     (__bridge void *)bnw, 0u, (__bridge void *)bcx, 0u,
                     (__bridge void *)bcy, 0u, (__bridge void *)bgx, 0u,
                     (__bridge void *)bgy, 0u, NULL, 0u, NULL, 0u,
                     (__bridge void *)btot, 0u, (__bridge void *)bsum, 0u),
                 "encode hpwl accum grad overflow");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(((const float *)bsum.contents)[3] == 1.0f,
              "encode hpwl accum grad overflow summary status (%g)",
              (double)((const float *)bsum.contents)[3]);
    }

    // 3. GPU Density extreme tiny die (Apple G16 FTZ regression: die = 1e-19f)
    {
        const float die = 1.0e-19f;
        float cx[4] = {0.1f * die, 0.3f * die, 0.5f * die, 0.7f * die};
        float cy[4] = {0.1f * die, 0.2f * die, 0.6f * die, 0.7f * die};
        float cw[4] = {0.2f * die, 0.2f * die, 0.2f * die, 0.2f * die};
        float ch[4] = {0.2f * die, 0.2f * die, 0.2f * die, 0.2f * die};
        float r_rho[64], r_phi[64], r_ex[64], r_ey[64], r_fx[4], r_fy[4], r_tot[4];
        bm_eda_density_desc dd = {4u, 8u, 8u, die, die, 0.1f, 0u};
        CHECK_OK(bm_cpu_eda_density_efield_f32(&dd, cx, cy, cw, ch, NULL, r_rho,
                                               r_phi, r_ex, r_ey, r_fx, r_fy,
                                               r_tot, NULL, NULL),
                 "hw tiny-die cpu ref");
        id<MTLBuffer> bcx = hw_sh_copy(dev, cx, sizeof cx);
        id<MTLBuffer> bcy = hw_sh_copy(dev, cy, sizeof cy);
        id<MTLBuffer> bcw = hw_sh_copy(dev, cw, sizeof cw);
        id<MTLBuffer> bch = hw_sh_copy(dev, ch, sizeof ch);
        id<MTLBuffer> brho = hw_sh(dev, sizeof r_rho);
        id<MTLBuffer> bphi = hw_sh(dev, sizeof r_phi);
        id<MTLBuffer> bex = hw_sh(dev, sizeof r_ex), bey = hw_sh(dev, sizeof r_ey);
        id<MTLBuffer> bfx = hw_sh(dev, sizeof r_fx), bfy = hw_sh(dev, sizeof r_fy);
        id<MTLBuffer> btot = hw_sh(dev, sizeof r_tot);
        CHECK_OK(bm_gpu_eda_density_efield_f32(
                     gpu, &dd, (__bridge void *)bcx, (__bridge void *)bcy,
                     (__bridge void *)bcw, (__bridge void *)bch, NULL,
                     (__bridge void *)brho, (__bridge void *)bphi,
                     (__bridge void *)bex, (__bridge void *)bey,
                     (__bridge void *)bfx, (__bridge void *)bfy,
                     (__bridge void *)btot, NULL, NULL),
                 "gpu tiny-die density FTZ");
        CHECK(rel_l2_f32((const float *)brho.contents, r_rho, 64u) < 1e-5,
              "gpu tiny-die rho parity");
        const float *gt = (const float *)btot.contents;
        CHECK(isfinite(gt[0]) && isfinite(gt[1]) && isfinite(gt[2]) &&
                  fabsf(gt[2] - r_tot[2]) < 1e-4f,
              "gpu tiny-die ovf_ratio parity (%g vs %g)", (double)gt[2],
              (double)r_tot[2]);
    }

    // 4. GPU Nesterov place_step combined-gradient overflow parity (no clamp(NaN)->0)
    {
        uint32_t np[3] = {0u, 2u, 4u}, pc[4] = {0u, 1u, 1u, 2u};
        float cx[4] = {1.0f, 1.2f, 1.4f, 1.6f};
        float cy[4] = {1.0f, 1.1f, 1.2f, 1.3f};
        float cw[4] = {4.0f, 4.0f, 4.0f, 4.0f};
        float ch[4] = {4.0f, 4.0f, 4.0f, 4.0f};
        bm_eda_place_desc pd = {4u, 2u, 4u, 8u, 8u, 2u, BM_EDA_WL_WA,
                                16.0f, 16.0f, 1.0f, 0.5f, 3.0e38f, 1.0f,
                                0.1f, 0.01f, 1.0f, 0u};
        id<MTLBuffer> bnp = hw_sh_copy(dev, np, sizeof np);
        id<MTLBuffer> bpc = hw_sh_copy(dev, pc, sizeof pc);
        id<MTLBuffer> bcx = hw_sh_copy(dev, cx, sizeof cx);
        id<MTLBuffer> bcy = hw_sh_copy(dev, cy, sizeof cy);
        id<MTLBuffer> bcw = hw_sh_copy(dev, cw, sizeof cw);
        id<MTLBuffer> bch = hw_sh_copy(dev, ch, sizeof ch);
        id<MTLBuffer> bxo = hw_sh(dev, sizeof cx), byo = hw_sh(dev, sizeof cy);
        id<MTLBuffer> bmet = hw_sh(dev, 16u);
        CHECK(bm_gpu_eda_place_step_f32(
                  gpu, &pd, (__bridge void *)bnp, (__bridge void *)bpc, NULL,
                  NULL, NULL, (__bridge void *)bcx, (__bridge void *)bcy,
                  (__bridge void *)bcw, (__bridge void *)bch, NULL,
                  (__bridge void *)bxo, (__bridge void *)byo,
                  (__bridge void *)bmet, NULL, NULL) == BM_ERR_NONFINITE,
              "gpu place_step combined-grad overflow");
    }

    // 5. GPU Abacus df_ratio_gt Apple G16 FTZ regression (small weights 1e-20f)
    {
        uint32_t rp[2] = {0u, 8u};
        const float sc = 1.0e-20f;
        float xi[8] = {5.0f * sc, 2.0f * sc, 2.0f * sc, 1.0f * sc,
                       6.0f * sc, 4.0f * sc, 4.0f * sc, 3.0f * sc};
        float cw[8] = {1.0f * sc, 1.0f * sc, 1.0f * sc, 1.0f * sc,
                       1.0f * sc, 1.0f * sc, 1.0f * sc, 1.0f * sc};
        float wt[8] = {1.0e-20f, 2.0e-20f, 1.5e-20f, 3.0e-20f,
                       1.0e-20f, 2.5e-20f, 1.0e-20f, 2.0e-20f};
        float r_xo[8], r_tot[3];
        bm_eda_legalize_desc ld = {1u, 8u, 0.0f, 12.0f * sc, 0.0f, 0u};
        CHECK_OK(bm_cpu_eda_legalize_rows_f32(&ld, rp, NULL, xi, cw, wt, r_xo,
                                              r_tot, NULL, NULL),
                 "hw abacus tiny-weight cpu ref");
        id<MTLBuffer> brp = hw_sh_copy(dev, rp, sizeof rp);
        id<MTLBuffer> bxi = hw_sh_copy(dev, xi, sizeof xi);
        id<MTLBuffer> bcw = hw_sh_copy(dev, cw, sizeof cw);
        id<MTLBuffer> bwt = hw_sh_copy(dev, wt, sizeof wt);
        id<MTLBuffer> bxo = hw_sh(dev, sizeof xi), btot = hw_sh(dev, 16u);
        CHECK_OK(bm_gpu_eda_legalize_rows_f32(
                     gpu, &ld, (__bridge void *)brp, NULL, (__bridge void *)bxi,
                     (__bridge void *)bcw, (__bridge void *)bwt,
                     (__bridge void *)bxo, (__bridge void *)btot, NULL, NULL),
                 "gpu abacus tiny-weight PAVA FTZ");
        CHECK(rel_l2_f32((const float *)bxo.contents, r_xo, 8u) < 1e-5,
              "gpu abacus tiny-weight PAVA exact parity");
    }

    bm_gpu_eda_free(gpu);
    bm_gpu_eda_free(het);
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil, "Metal device");
        if (dev == nil) return;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "Metal queue");
        if (q == nil) return;

        char probe_msg[512];
        probe_msg[0] = '\0';
        bm_gpu_eda *probe = NULL;
        bm_status pst = bm_gpu_eda_create((__bridge void *)dev, (__bridge void *)q,
                                          BM_EDA_GPU, &probe, probe_msg,
                                          sizeof probe_msg);
        CHECK_OK(pst, "probe create (%s)", probe_msg);
        if (probe == NULL) return;
        bm_gpu_eda_free(probe);

        test_hw_create_and_validation(dev, q);
        test_hw_all_pillars_parity(dev, q);
        test_hw_private_matrix(dev, q);
        test_hw_hetero_splits_and_recal_66(dev, q);
        test_hw_single_cb_encode_and_inflight(dev, q);
        test_hw_tsan_stress(dev, q);
        test_hw_audit_hardening(dev, q);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
    } else {
        test_cpu_validation_and_priority();
        test_cpu_pillar1_hpwl_grad();
        test_cpu_pillar2_density_efield();
        test_cpu_pillar3_place_step();
        test_cpu_pillar4_legalize_rows();
        test_cpu_pillar5_sta_propagate();
        test_cpu_pillar6_global_route();
        test_cpu_tsan_stress();
        test_cpu_audit_hardening();
    }
    const int f = atomic_load(&g_failures);
    const int p = atomic_load(&g_pass);
    printf("test_eda%s: %d passed, %d failed\n",
           (argc > 1 && strcmp(argv[1], "hw") == 0) ? " hw" : "", p, f);
    return f == 0 ? 0 : 1;
}
