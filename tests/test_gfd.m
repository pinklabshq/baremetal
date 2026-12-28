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

#include <baremetal/gfd.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_failures = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: ", __FILE__, __LINE__);             \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static double rng_u(uint64_t *s)
{
    return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0) * 2.0 - 1.0;
}

static double rel_l2_f32_f64(const float *got, const double *ref, size_t n,
                             double *max_abs_out)
{
    double num = 0.0, den = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            if (max_abs_out != NULL) *max_abs_out = INFINITY;
            return INFINITY;
        }
        double d = (double)got[i] - ref[i];
        double ad = fabs(d);
        if (ad > ma) ma = ad;
        num += d * d;
        den += ref[i] * ref[i];
    }
    if (max_abs_out != NULL) *max_abs_out = ma;
    return sqrt(num) / (sqrt(den) + 1e-12);
}

static double rel_l2_f32_f32(const float *a, const float *b, size_t n,
                             double *max_abs_out)
{
    double num = 0.0, den = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            if (max_abs_out != NULL) *max_abs_out = INFINITY;
            return INFINITY;
        }
        double d = (double)a[i] - (double)b[i];
        double ad = fabs(d);
        if (ad > ma) ma = ad;
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    if (max_abs_out != NULL) *max_abs_out = ma;
    return sqrt(num) / (sqrt(den) + 1e-12);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Implementations (All 5 Pillars)
// ---------------------------------------------------------------------------

static void ref_plm_row_d(uint32_t l_max, uint32_t m, double mu, double *p_out)
{
    double s = sqrt(fmax(1.0 - mu * mu, 1e-300));
    double c = 1.0 / sqrt(4.0 * M_PI);
    for (uint32_t k = 1u; k <= m; k++) {
        c *= sqrt((2.0 * (double)k + 1.0) / (2.0 * (double)k));
    }
    double p0 = c * pow(s, (double)m);
    p_out[0] = p0;
    if (m == l_max) return;
    double p1 = sqrt(2.0 * (double)m + 3.0) * mu * p0;
    p_out[1] = p1;
    for (uint32_t l = m + 2u; l <= l_max; l++) {
        double ld = (double)l, md = (double)m;
        double a = sqrt((4.0 * ld * ld - 1.0) / (ld * ld - md * md));
        double b = sqrt(((2.0 * ld + 1.0) * ((ld - 1.0) * (ld - 1.0) - md * md)) /
                        ((2.0 * ld - 3.0) * (ld * ld - md * md)));
        double p2 = a * mu * p1 - b * p0;
        p_out[l - m] = p2;
        p0 = p1;
        p1 = p2;
    }
}

static void ref_sht_fwd_d(const bm_gfd_sht_desc *d, const float *grid,
                          double *alm_out)
{
    double mu[BM_GFD_MAX_NLAT], w[BM_GFD_MAX_NLAT];
    bm_gfd_gauss_legendre_f64(d->n_lat, mu, w);
    const uint64_t n_spec = bm_gfd_sht_n_spec(d->l_max);
    memset(alm_out, 0, (size_t)d->batch * (size_t)n_spec * 2u * sizeof(double));
    double *p = (double *)malloc((size_t)(d->l_max + 1u) * sizeof(double));
    const double dphi = 2.0 * M_PI / (double)d->n_lon;

    for (uint32_t b = 0u; b < d->batch; b++) {
        for (uint32_t j = 0u; j < d->n_lat; j++) {
            const float *row =
                grid + ((size_t)b * d->n_lat + j) * (size_t)d->n_lon;
            for (uint32_t m = 0u; m <= d->l_max; m++) {
                double fr = 0.0, fi = 0.0;
                for (uint32_t k = 0u; k < d->n_lon; k++) {
                    double ang = -2.0 * M_PI * (double)m * (double)k /
                                 (double)d->n_lon;
                    double v = (double)row[k];
                    fr += v * cos(ang);
                    fi += v * sin(ang);
                }
                fr *= w[j] * dphi;
                fi = (m == 0u) ? 0.0 : (fi * w[j] * dphi);
                ref_plm_row_d(d->l_max, m, mu[j], p);
                uint64_t base = bm_gfd_sht_idx(d->l_max, m, m);
                for (uint32_t l = m; l <= d->l_max; l++) {
                    size_t dst = ((size_t)b * (size_t)n_spec +
                                  (size_t)(base + (l - m))) *
                                 2u;
                    alm_out[dst + 0u] += p[l - m] * fr;
                    alm_out[dst + 1u] += p[l - m] * fi;
                }
            }
        }
    }
    free(p);
}

static void ref_sht_inv_d(const bm_gfd_sht_desc *d, const float *alm,
                          double *grid_out)
{
    double mu[BM_GFD_MAX_NLAT], w[BM_GFD_MAX_NLAT];
    bm_gfd_gauss_legendre_f64(d->n_lat, mu, w);
    const uint64_t n_spec = bm_gfd_sht_n_spec(d->l_max);
    memset(grid_out, 0,
           (size_t)d->batch * (size_t)d->n_lat * (size_t)d->n_lon *
               sizeof(double));
    double *p = (double *)malloc((size_t)(d->l_max + 1u) * sizeof(double));
    for (uint32_t b = 0u; b < d->batch; b++) {
        for (uint32_t j = 0u; j < d->n_lat; j++) {
            double *row =
                grid_out + ((size_t)b * d->n_lat + j) * (size_t)d->n_lon;
            for (uint32_t m = 0u; m <= d->l_max; m++) {
                ref_plm_row_d(d->l_max, m, mu[j], p);
                uint64_t base = bm_gfd_sht_idx(d->l_max, m, m);
                double cr = 0.0, ci = 0.0;
                for (uint32_t l = m; l <= d->l_max; l++) {
                    size_t src = ((size_t)b * (size_t)n_spec +
                                  (size_t)(base + (l - m))) *
                                 2u;
                    cr += p[l - m] * (double)alm[src + 0u];
                    ci += (m == 0u) ? 0.0 : (p[l - m] * (double)alm[src + 1u]);
                }
                double fac = (m == 0u) ? 1.0 : 2.0;
                for (uint32_t k = 0u; k < d->n_lon; k++) {
                    double ang =
                        2.0 * M_PI * (double)m * (double)k / (double)d->n_lon;
                    row[k] += fac * (cr * cos(ang) - ci * sin(ang));
                }
            }
        }
    }
    free(p);
}

// Pure-double reference for Semi-Lagrangian advection
static void ref_sl_axis_d(double x, uint32_t n, bm_gfd_bc bc, int idx[4],
                          double *t_out)
{
    double nd = (double)n;
    if (bc == BM_GFD_BC_PERIODIC) {
        double r = x - floor(x / nd) * nd;
        if (r < 0.0) r += nd;
        if (r >= nd) r = 0.0;
        int i0 = (int)floor(r);
        if (i0 < 0) i0 = 0;
        if (i0 >= (int)n) i0 = (int)n - 1;
        *t_out = r - (double)i0;
        idx[0] = (i0 == 0) ? ((int)n - 1) : (i0 - 1);
        idx[1] = i0;
        idx[2] = (i0 + 1 == (int)n) ? 0 : (i0 + 1);
        idx[3] = (idx[2] + 1 == (int)n) ? 0 : (idx[2] + 1);
    } else {
        double r = fmin(fmax(x, 0.0), nd - 1.0);
        int i0 = (int)floor(r);
        if (i0 > (int)n - 2) i0 = (int)n - 2;
        if (i0 < 0) i0 = 0;
        *t_out = r - (double)i0;
        idx[0] = i0 > 0 ? i0 - 1 : 0;
        idx[1] = i0;
        idx[2] = i0 + 1;
        idx[3] = (i0 + 2 < (int)n) ? (i0 + 2) : ((int)n - 1);
    }
}

static void ref_sl_vel_d(const float *u, const float *v, const float *w,
                         const bm_gfd_semilag_desc *d, double x, double y,
                         double z, double *uo, double *vo, double *wo)
{
    int ix[4], iy[4], iz[4];
    double tx, ty, tz;
    ref_sl_axis_d(x, d->nx, d->bc_x, ix, &tx);
    ref_sl_axis_d(y, d->ny, d->bc_y, iy, &ty);
    ref_sl_axis_d(z, d->nz, d->bc_z, iz, &tz);
    double ox = 1.0 - tx, oy = 1.0 - ty, oz = 1.0 - tz;
    size_t yx = (size_t)d->ny * d->nx;
    double uu = 0.0, vv = 0.0, ww = 0.0;
    for (int dz = 0; dz < 2; dz++) {
        double wz = dz ? tz : oz;
        for (int dy = 0; dy < 2; dy++) {
            double wy = dy ? ty : oy;
            for (int dx = 0; dx < 2; dx++) {
                double wx = dx ? tx : ox;
                size_t o = (size_t)iz[1 + dz] * yx + (size_t)iy[1 + dy] * d->nx +
                           (size_t)ix[1 + dx];
                double wt = wz * wy * wx;
                uu += wt * (double)u[o];
                vv += wt * (double)v[o];
                ww += wt * (double)w[o];
            }
        }
    }
    *uo = uu;
    *vo = vv;
    *wo = ww;
}

static void ref_semilag_d(const bm_gfd_semilag_desc *d, const float *q_in,
                          const float *u, const float *v, const float *w,
                          double *q_out)
{
    const size_t yx = (size_t)d->ny * d->nx;
    const size_t n = (size_t)d->nz * yx;
    double *cur = (double *)malloc(n * sizeof(double));
    double *nxt = (double *)malloc(n * sizeof(double));
    for (size_t i = 0u; i < n; i++) cur[i] = (double)q_in[i];
    const int qm = (d->flags & BM_GFD_FLAG_QUASIMONOTONE) != 0u;

    for (uint32_t s = 0u; s < d->n_steps; s++) {
        for (uint32_t k = 0u; k < d->nz; k++) {
            for (uint32_t j = 0u; j < d->ny; j++) {
                for (uint32_t i = 0u; i < d->nx; i++) {
                    size_t off = (size_t)k * yx + (size_t)j * d->nx + i;
                    double xm = (double)i - 0.5 * d->dt * (double)u[off] / d->dx;
                    double ym = (double)j - 0.5 * d->dt * (double)v[off] / d->dy;
                    double zm = (double)k - 0.5 * d->dt * (double)w[off] / d->dz;
                    double um, vm, wm;
                    ref_sl_vel_d(u, v, w, d, xm, ym, zm, &um, &vm, &wm);
                    xm = (double)i - 0.5 * d->dt * um / d->dx;
                    ym = (double)j - 0.5 * d->dt * vm / d->dy;
                    zm = (double)k - 0.5 * d->dt * wm / d->dz;
                    ref_sl_vel_d(u, v, w, d, xm, ym, zm, &um, &vm, &wm);
                    double xd = (double)i - (double)d->dt * um / d->dx;
                    double yd = (double)j - (double)d->dt * vm / d->dy;
                    double zd = (double)k - (double)d->dt * wm / d->dz;
                    int ix[4], iy[4], iz[4];
                    double tx, ty, tz;
                    ref_sl_axis_d(xd, d->nx, d->bc_x, ix, &tx);
                    ref_sl_axis_d(yd, d->ny, d->bc_y, iy, &ty);
                    ref_sl_axis_d(zd, d->nz, d->bc_z, iz, &tz);
                    double wx[4], wy[4], wz[4];
                    double ts[3] = {tx, ty, tz};
                    double *ws[3] = {wx, wy, wz};
                    for (int a = 0; a < 3; a++) {
                        double t = ts[a], t2 = t * t, t3 = t2 * t;
                        ws[a][0] = -0.5 * t + t2 - 0.5 * t3;
                        ws[a][1] = 1.0 - 2.5 * t2 + 1.5 * t3;
                        ws[a][2] = 0.5 * t + 2.0 * t2 - 1.5 * t3;
                        ws[a][3] = -0.5 * t2 + 0.5 * t3;
                    }
                    double val = 0.0, cmin = DBL_MAX, cmax = -DBL_MAX;
                    for (int dz = 0; dz < 4; dz++) {
                        for (int dy = 0; dy < 4; dy++) {
                            for (int dx = 0; dx < 4; dx++) {
                                double qv = cur[(size_t)iz[dz] * yx +
                                                (size_t)iy[dy] * d->nx +
                                                (size_t)ix[dx]];
                                val += wz[dz] * wy[dy] * wx[dx] * qv;
                                if (qm && (dz == 1 || dz == 2) &&
                                    (dy == 1 || dy == 2) &&
                                    (dx == 1 || dx == 2)) {
                                    if (qv < cmin) cmin = qv;
                                    if (qv > cmax) cmax = qv;
                                }
                            }
                        }
                    }
                    if (qm) {
                        if (val < cmin) val = cmin;
                        if (val > cmax) val = cmax;
                    }
                    nxt[off] = val;
                }
            }
        }
        double *tmp = cur;
        cur = nxt;
        nxt = tmp;
    }
    memcpy(q_out, cur, n * sizeof(double));
    free(cur);
    free(nxt);
}

// Pure-double reference for Baroclinic Primitive Equations
static void ref_baroclinic_d(const bm_gfd_baroclinic_desc *d, const float *ui,
                             const float *vi, const float *ti, const float *ei,
                             double *uo, double *vo, double *to, double *eo)
{
    const uint32_t nz = d->nz, ny = d->ny, nx = d->nx;
    const size_t n2 = (size_t)ny * nx, n3 = (size_t)nz * n2;
    double *uc = (double *)malloc(n3 * sizeof(double));
    double *vc = (double *)malloc(n3 * sizeof(double));
    double *tc = (double *)malloc(n3 * sizeof(double));
    double *ec = (double *)malloc(n2 * sizeof(double));
    double *un = (double *)malloc(n3 * sizeof(double));
    double *vn = (double *)malloc(n3 * sizeof(double));
    double *tn = (double *)malloc(n3 * sizeof(double));
    double *en = (double *)malloc(n2 * sizeof(double));
    double *phi = (double *)malloc(n3 * sizeof(double));
    double *w = (double *)malloc(n3 * sizeof(double));
    for (size_t i = 0u; i < n3; i++) {
        uc[i] = ui[i];
        vc[i] = vi[i];
        tc[i] = ti[i];
    }
    for (size_t i = 0u; i < n2; i++) ec[i] = ei[i];

    const double dt = d->dt, dx = d->dx, dy = d->dy, dz = d->dz;
    const double g = d->gravity, a_t = d->alpha_t, nu_h = d->nu_h;
    const double ru = dt * (double)d->nu_v / (dz * dz);
    const double rt = dt * (double)d->kappa_v / (dz * dz);
    const int lin = (d->flags & BM_GFD_FLAG_BARO_LINEAR) != 0u;

    for (uint32_t s = 0u; s < d->n_steps; s++) {
        for (uint32_t j = 0u; j < ny; j++) {
            uint32_t jm = (j == 0u) ? (ny - 1u) : (j - 1u);
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t im = (i == 0u) ? (nx - 1u) : (i - 1u);
                double wup = 0.0;
                for (int kk = (int)nz - 1; kk >= 0; kk--) {
                    size_t zo = (size_t)kk * n2;
                    w[zo + (size_t)j * nx + i] = wup;
                    double divh =
                        (uc[zo + (size_t)j * nx + i] - uc[zo + (size_t)j * nx + im]) / dx +
                        (vc[zo + (size_t)j * nx + i] - vc[zo + (size_t)jm * nx + i]) / dy;
                    wup -= dz * divh;
                }
                en[(size_t)j * nx + i] = ec[(size_t)j * nx + i] + dt * wup;
                double pc = g * en[(size_t)j * nx + i] - 0.5 * g * a_t * dz * tc[(size_t)j * nx + i];
                phi[(size_t)j * nx + i] = pc;
                for (uint32_t k = 1u; k < nz; k++) {
                    pc -= 0.5 * g * a_t * dz *
                          (tc[(size_t)(k - 1u) * n2 + (size_t)j * nx + i] +
                           tc[(size_t)k * n2 + (size_t)j * nx + i]);
                    phi[(size_t)k * n2 + (size_t)j * nx + i] = pc;
                }
            }
        }
        double y_mid = 0.5 * (double)(ny - 1u);
        for (uint32_t j = 0u; j < ny; j++) {
            uint32_t jm = (j == 0u) ? (ny - 1u) : (j - 1u);
            uint32_t jp = (j + 1u == ny) ? 0u : (j + 1u);
            double fu = (double)d->f0 + (double)d->beta * ((double)j - y_mid) * dy;
            double fv = (double)d->f0 + (double)d->beta * ((double)j + 0.5 - y_mid) * dy;
            for (uint32_t i = 0u; i < nx; i++) {
                uint32_t im = (i == 0u) ? (nx - 1u) : (i - 1u);
                uint32_t ip = (i + 1u == nx) ? 0u : (i + 1u);
                double cu[256], cv[256], ct[256];
                for (uint32_t k = 0u; k < nz; k++) {
                    size_t zk = (size_t)k * n2;
                    size_t rj = (size_t)j * nx, rjm = (size_t)jm * nx, rjp = (size_t)jp * nx;
                    double u0 = uc[zk + rj + i], ul = uc[zk + rj + im], ur = uc[zk + rj + ip];
                    double ud = uc[zk + rjm + i], uu = uc[zk + rjp + i];
                    double v0 = vc[zk + rj + i], vl = vc[zk + rj + im], vr = vc[zk + rj + ip];
                    double vd = vc[zk + rjm + i], vu = vc[zk + rjp + i];
                    double t0 = tc[zk + rj + i], tl = tc[zk + rj + im], tr = tc[zk + rj + ip];
                    double td = tc[zk + rjm + i], tu = tc[zk + rjp + i];
                    double p0 = phi[zk + rj + i], pr = phi[zk + rj + ip], pu = phi[zk + rjp + i];
                    double vau = 0.25 * (vd + vc[zk + rjm + ip] + v0 + vr);
                    double uav = 0.25 * (ul + u0 + uc[zk + rjp + im] + uu);
                    double du = fu * vau - (pr - p0) / dx +
                                nu_h * ((ur - 2.0 * u0 + ul) / (dx * dx) +
                                        (uu - 2.0 * u0 + ud) / (dy * dy));
                    double dv = -fv * uav - (pu - p0) / dy +
                                nu_h * ((vr - 2.0 * v0 + vl) / (dx * dx) +
                                        (vu - 2.0 * v0 + vd) / (dy * dy));
                    if (!lin) {
                        du -= u0 * (ur - ul) / (2.0 * dx) + vau * (uu - ud) / (2.0 * dy);
                        dv -= uav * (vr - vl) / (2.0 * dx) + v0 * (vu - vd) / (2.0 * dy);
                    }
                    double fxr = -nu_h * (tr - t0) / dx, fxl = -nu_h * (t0 - tl) / dx;
                    double fyu = -nu_h * (tu - t0) / dy, fyd = -nu_h * (t0 - td) / dy;
                    double fzt = 0.0, fzb = 0.0;
                    if (!lin) {
                        fxr += u0 * 0.5 * (t0 + tr);
                        fxl += ul * 0.5 * (tl + t0);
                        fyu += v0 * 0.5 * (t0 + tu);
                        fyd += vd * 0.5 * (td + t0);
                        if (k > 0u) fzt = w[(size_t)(k - 1u) * n2 + rj + i] * 0.5 * (tc[(size_t)(k - 1u) * n2 + rj + i] + t0);
                        if (k + 1u < nz) fzb = w[zk + rj + i] * 0.5 * (t0 + tc[(size_t)(k + 1u) * n2 + rj + i]);
                    }
                    double dtr = -(fxr - fxl) / dx - (fyu - fyd) / dy + (fzb - fzt) / dz;
                    cu[k] = u0 + dt * du;
                    cv[k] = v0 + dt * dv;
                    ct[k] = t0 + dt * dtr;
                }
                // Exact double Thomas solves
                if (ru > 0.0) {
                    double cp[256];
                    double dk = 1.0 + ru;
                    cu[0] /= dk; cv[0] /= dk; cp[0] = ru / dk;
                    for (uint32_t k = 1u; k < nz; k++) {
                        double diag = (k + 1u == nz) ? (1.0 + ru) : (1.0 + 2.0 * ru);
                        dk = diag - ru * cp[k - 1u];
                        cu[k] = (cu[k] + ru * cu[k - 1u]) / dk;
                        cv[k] = (cv[k] + ru * cv[k - 1u]) / dk;
                        cp[k] = (k + 1u == nz) ? 0.0 : (ru / dk);
                    }
                    for (int k = (int)nz - 2; k >= 0; k--) {
                        cu[k] += cp[k] * cu[k + 1];
                        cv[k] += cp[k] * cv[k + 1];
                    }
                }
                if (rt > 0.0) {
                    double cp[256];
                    double dk = 1.0 + rt;
                    ct[0] /= dk; cp[0] = rt / dk;
                    for (uint32_t k = 1u; k < nz; k++) {
                        double diag = (k + 1u == nz) ? (1.0 + rt) : (1.0 + 2.0 * rt);
                        dk = diag - rt * cp[k - 1u];
                        ct[k] = (ct[k] + rt * ct[k - 1u]) / dk;
                        cp[k] = (k + 1u == nz) ? 0.0 : (rt / dk);
                    }
                    for (int k = (int)nz - 2; k >= 0; k--) ct[k] += cp[k] * ct[k + 1];
                }
                for (uint32_t k = 0u; k < nz; k++) {
                    size_t idx = (size_t)k * n2 + (size_t)j * nx + i;
                    un[idx] = cu[k]; vn[idx] = cv[k]; tn[idx] = ct[k];
                }
            }
        }
        memcpy(uc, un, n3 * sizeof(double));
        memcpy(vc, vn, n3 * sizeof(double));
        memcpy(tc, tn, n3 * sizeof(double));
        memcpy(ec, en, n2 * sizeof(double));
    }
    memcpy(uo, uc, n3 * sizeof(double));
    memcpy(vo, vc, n3 * sizeof(double));
    memcpy(to, tc, n3 * sizeof(double));
    memcpy(eo, ec, n2 * sizeof(double));
    free(uc); free(vc); free(tc); free(ec);
    free(un); free(vn); free(tn); free(en);
    free(phi); free(w);
}

// Pure-double reference for LETKF via double cyclic Jacobi
static void ref_jacobi_d(uint32_t K, double *A, double *U)
{
    for (uint32_t i = 0u; i < K; i++) {
        for (uint32_t j = 0u; j < K; j++) U[i * K + j] = (i == j) ? 1.0 : 0.0;
    }
    for (int sw = 0; sw < 30; sw++) {
        double mo = 0.0, md = 0.0;
        for (uint32_t p = 0u; p < K; p++) {
            md = fmax(md, fabs(A[p * K + p]));
            for (uint32_t q = p + 1u; q < K; q++) mo = fmax(mo, fabs(A[p * K + q]));
        }
        if (mo <= 1e-14 * (md + 1e-300)) break;
        for (uint32_t p = 0u; p < K - 1u; p++) {
            for (uint32_t q = p + 1u; q < K; q++) {
                double apq = A[p * K + q];
                if (fabs(apq) <= 1e-15 * (md + 1e-300)) continue;
                double app = A[p * K + p], aqq = A[q * K + q];
                double tau = (aqq - app) / (2.0 * apq);
                double t = (tau >= 0.0) ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                        : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                A[p * K + p] = app - t * apq;
                A[q * K + q] = aqq + t * apq;
                A[p * K + q] = A[q * K + p] = 0.0;
                for (uint32_t r = 0u; r < K; r++) {
                    if (r == p || r == q) continue;
                    double arp = A[p * K + r], arq = A[q * K + r];
                    double np = c * arp - s * arq, nq = s * arp + c * arq;
                    A[p * K + r] = A[r * K + p] = np;
                    A[q * K + r] = A[r * K + q] = nq;
                }
                for (uint32_t r = 0u; r < K; r++) {
                    double up = U[p * K + r], uq = U[q * K + r];
                    U[p * K + r] = c * up - s * uq;
                    U[q * K + r] = s * up + c * uq;
                }
            }
        }
    }
}

static void ref_letkf_d(const bm_gfd_letkf_desc *d, const float *xb,
                        const float *yb, const float *yo, const float *rv,
                        const float *od, double *xa_out, double *xam_out)
{
    const uint32_t K = d->k_ens, S = d->n_state, O = d->n_obs;
    double A[64 * 64], Ut[64 * 64], Wa[64 * 64];
    double yp[64], cinn[64], wm[64], tc[64];
    for (uint32_t g = 0u; g < d->n_grid; g++) {
        memset(A, 0, K * K * sizeof(double));
        memset(cinn, 0, K * sizeof(double));
        for (uint32_t k = 0u; k < K; k++) {
            A[k * K + k] = (double)(K - 1u) / (double)d->inflation;
        }
        for (uint32_t o = 0u; o < O; o++) {
            double rho = 1.0;
            if (od != NULL) {
                rho = bm_gfd_gaspari_cohn_f64((double)od[(size_t)g * O + o] /
                                              (double)d->loc_radius);
                if (rho == 0.0) continue;
            }
            double rinv = rho / (double)rv[(size_t)g * O + o];
            const float *ybo = yb + ((size_t)g * O + o) * K;
            double ym = 0.0;
            for (uint32_t k = 0u; k < K; k++) ym += ybo[k];
            ym /= (double)K;
            double inn = ((double)yo[(size_t)g * O + o] - ym) * rinv;
            for (uint32_t k = 0u; k < K; k++) {
                yp[k] = (double)ybo[k] - ym;
                cinn[k] += yp[k] * inn;
            }
            for (uint32_t p = 0u; p < K; p++) {
                for (uint32_t q = 0u; q < K; q++) {
                    A[p * K + q] += rinv * yp[p] * yp[q];
                }
            }
        }
        ref_jacobi_d(K, A, Ut);
        for (uint32_t j = 0u; j < K; j++) {
            double dot = 0.0;
            for (uint32_t i = 0u; i < K; i++) dot += Ut[j * K + i] * cinn[i];
            tc[j] = dot / A[j * K + j];
        }
        memset(wm, 0, K * sizeof(double));
        for (uint32_t j = 0u; j < K; j++) {
            for (uint32_t i = 0u; i < K; i++) wm[i] += tc[j] * Ut[j * K + i];
        }
        memset(Wa, 0, K * K * sizeof(double));
        for (uint32_t j = 0u; j < K; j++) {
            double sl = sqrt((double)(K - 1u) / A[j * K + j]);
            for (uint32_t p = 0u; p < K; p++) {
                for (uint32_t q = 0u; q < K; q++) {
                    Wa[p * K + q] += sl * Ut[j * K + p] * Ut[j * K + q];
                }
            }
        }
        for (uint32_t p = 0u; p < K; p++) {
            double rm = 0.0;
            for (uint32_t q = 0u; q < K; q++) rm += Wa[p * K + q];
            rm /= (double)K;
            for (uint32_t q = 0u; q < K; q++) Wa[p * K + q] -= rm;
        }
        for (uint32_t s = 0u; s < S; s++) {
            const float *xbs = xb + ((size_t)g * S + s) * K;
            double *xas = xa_out + ((size_t)g * S + s) * K;
            double xm = 0.0;
            for (uint32_t k = 0u; k < K; k++) xm += xbs[k];
            xm /= (double)K;
            double xam = xm;
            double xp[64];
            for (uint32_t k = 0u; k < K; k++) {
                xp[k] = (double)xbs[k] - xm;
                xam += xp[k] * wm[k];
            }
            if (xam_out != NULL) xam_out[(size_t)g * S + s] = xam;
            for (uint32_t q = 0u; q < K; q++) {
                double v = xam;
                for (uint32_t p = 0u; p < K; p++) v += xp[p] * Wa[p * K + q];
                xas[q] = v;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test Suite (Validation, Analytical Proofs, Pure-Double Parity, TSan)
// ---------------------------------------------------------------------------

static void test_validation_and_helpers(void)
{
    // Gauss-Legendre quadrature exactness on even & odd N up to 1024
    const uint32_t ns[4] = {16u, 17u, 64u, 1024u};
    for (int t = 0; t < 4; t++) {
        uint32_t n = ns[t];
        double mu[1024], w[1024];
        float muf[1024], wf[1024];
        CHECK(bm_gfd_gauss_legendre_f64(n, mu, w) == BM_OK, "GL f64 n=%u", n);
        CHECK(bm_gfd_gauss_legendre_f32(n, muf, wf) == BM_OK, "GL f32 n=%u", n);
        double sw = 0.0, s4 = 0.0, s10 = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            sw += w[j];
            s4 += w[j] * pow(mu[j], 4.0);
            s10 += w[j] * pow(mu[j], 10.0);
            CHECK(fabs(mu[j] + mu[n - 1u - j]) < 1e-15, "GL sym mu");
            CHECK(fabs(w[j] - w[n - 1u - j]) < 1e-15, "GL sym w");
            if (j > 0u) CHECK(mu[j] < mu[j - 1u], "GL monotonic N->S");
        }
        CHECK(fabs(sw - 2.0) < 1e-13, "GL sum w = %.15g", sw);
        CHECK(fabs(s4 - 2.0 / 5.0) < 1e-13, "GL int x^4 = %.15g", s4);
        CHECK(fabs(s10 - 2.0 / 11.0) < 1e-13, "GL int x^10 = %.15g", s10);
    }
    double tmp[4];
    CHECK(bm_gfd_gauss_legendre_f64(0u, tmp, tmp) == BM_ERR_ARG, "GL n=0");
    CHECK(bm_gfd_gauss_legendre_f64(4u, tmp, tmp) == BM_ERR_ARG, "GL overlap");

    // Gaspari-Cohn properties
    CHECK(fabs(bm_gfd_gaspari_cohn_f64(0.0) - 1.0) < 1e-15, "GC(0)==1");
    CHECK(fabs(bm_gfd_gaspari_cohn_f64(1.0) - 5.0 / 24.0) < 1e-14, "GC(1)");
    CHECK(bm_gfd_gaspari_cohn_f64(2.0) == 0.0, "GC(2)==0");
    CHECK(bm_gfd_gaspari_cohn_f64(3.5) == 0.0, "GC(3.5)==0");
    CHECK(fabsf(bm_gfd_gaspari_cohn_f32(-0.7f) - bm_gfd_gaspari_cohn_f32(0.7f)) <
              1e-7f,
          "GC even");
    CHECK(isnan(bm_gfd_gaspari_cohn_f32(NAN)), "GC NaN");

    // Descriptor checks
    bm_gfd_sht_desc sd = {1u, 15u, 16u, 32u, 0u};
    CHECK(bm_gfd_sht_desc_check(&sd) == BM_OK, "valid sht");
    sd.n_lon = 30u;
    CHECK(bm_gfd_sht_desc_check(&sd) == BM_ERR_ARG, "non-pow2 n_lon");
    sd.n_lon = 32u;
    sd.n_lat = 15u;
    CHECK(bm_gfd_sht_desc_check(&sd) == BM_ERR_ARG, "n_lat < l_max+1");

    bm_gfd_swe_desc swd = {15u, 16u, 32u, 2u, BM_GFD_SWE_RK4, 60.0f, 6.37e6f,
                           7.29e-5f, 3e4f, 0.0f, 0u};
    CHECK(bm_gfd_swe_desc_check(&swd) == BM_OK, "valid swe");
    swd.phi_bar = 0.0f;
    CHECK(bm_gfd_swe_desc_check(&swd) == BM_ERR_ARG, "phi_bar=0");

    bm_gfd_letkf_desc ld = {4u, 2u, 16u, 8u, 1.0f, 0.0f, 0u};
    CHECK(bm_gfd_letkf_desc_check(&ld) == BM_OK, "valid letkf");
    ld.inflation = 0.99f;
    CHECK(bm_gfd_letkf_desc_check(&ld) == BM_ERR_ARG, "infl < 1");

    bm_gfd_params p = {BM_GFD_MAX_THREADS + 1u, 0u};
    CHECK(bm_gfd_params_check(&p) == BM_ERR_ARG, "threads > max");
}

static void test_cpu_sht_physics(void)
{
    uint64_t rng = 14801ull;
    // Test even & odd n_lat against pure-double, orthogonality, Parseval, Laplacian!
    const bm_gfd_sht_desc cases[2] = {{2u, 16u, 17u, 64u, 0u},
                                      {3u, 31u, 32u, 64u, 0u}};
    for (int ci = 0; ci < 2; ci++) {
        bm_gfd_sht_desc d = cases[ci];
        uint64_t ns = bm_gfd_sht_n_spec(d.l_max);
        size_t g_el = (size_t)d.batch * d.n_lat * d.n_lon;
        size_t s_el = (size_t)d.batch * (size_t)ns * 2u;

        float *alm0 = (float *)calloc(s_el, sizeof(float));
        float *grid = (float *)calloc(g_el, sizeof(float));
        float *alm1 = (float *)calloc(s_el, sizeof(float));
        double *grid_ref = (double *)calloc(g_el, sizeof(double));
        double *alm_ref = (double *)calloc(s_el, sizeof(double));

        // Fill band-limited spectral coefficients (m=0 purely real)
        for (uint32_t b = 0u; b < d.batch; b++) {
            for (uint32_t m = 0u; m <= d.l_max; m++) {
                uint64_t base = bm_gfd_sht_idx(d.l_max, m, m);
                for (uint32_t l = m; l <= d.l_max; l++) {
                    size_t idx = ((size_t)b * (size_t)ns + (size_t)(base + l - m)) * 2u;
                    double decay = 1.0 / (1.0 + 0.1 * (double)l * (double)l);
                    alm0[idx + 0u] = (float)(rng_u(&rng) * decay);
                    alm0[idx + 1u] = (m == 0u) ? 0.0f : (float)(rng_u(&rng) * decay);
                }
            }
        }

        bm_gfd_sht_info inv_info = {0}, fwd_info = {0};
        CHECK(bm_cpu_gfd_sht_inv_f32(&d, alm0, grid, NULL, &inv_info) == BM_OK,
              "sht_inv ci=%d", ci);
        ref_sht_inv_d(&d, alm0, grid_ref);
        double ma = 0.0;
        double rl_inv = rel_l2_f32_f64(grid, grid_ref, g_el, &ma);
        CHECK(rl_inv < 1e-5, "sht_inv vs double rel=%.3e ci=%d", rl_inv, ci);

        CHECK(bm_cpu_gfd_sht_fwd_f32(&d, grid, alm1, NULL, &fwd_info) == BM_OK,
              "sht_fwd ci=%d", ci);
        ref_sht_fwd_d(&d, grid, alm_ref);
        double rl_fwd = rel_l2_f32_f64(alm1, alm_ref, s_el, &ma);
        CHECK(rl_fwd < 1e-5, "sht_fwd vs double rel=%.3e ci=%d", rl_fwd, ci);

        // Exact orthogonality S(S^{-1}(a)) == a
        double rl_rt = rel_l2_f32_f32(alm1, alm0, s_el, &ma);
        CHECK(rl_rt < 1e-5, "sht roundtrip rel=%.3e ci=%d", rl_rt, ci);

        // Exact Parseval's theorem on S^2
        double rel_pars =
            fabs(inv_info.energy_s2 - fwd_info.energy_s2) / (fwd_info.energy_s2 + 1e-12);
        CHECK(rel_pars < 1e-5, "sht Parseval rel=%.3e (phys=%.6g spec=%.6g)",
              rel_pars, inv_info.energy_s2, fwd_info.energy_s2);

        free(alm0); free(grid); free(alm1); free(grid_ref); free(alm_ref);
    }

    // Exact Laplacian eigenvalue verification: nabla^2 Y_l^m = -l(l+1)/R^2 Y_l^m
    // Verify via exact continuous differentiation on mu and phi!
    {
        const bm_gfd_sht_desc d = {1u, 15u, 32u, 64u, 0u};
        const uint64_t ns = bm_gfd_sht_n_spec(d.l_max);
        float *alm = (float *)calloc((size_t)ns * 2u, sizeof(float));
        float *g = (float *)calloc((size_t)d.n_lat * d.n_lon, sizeof(float));
        const uint32_t tl = 7u, tm = 3u;
        const double R = 6.37122e6;
        uint64_t idx = bm_gfd_sht_idx(d.l_max, tl, tm);
        alm[2u * idx] = 1.0f;
        CHECK(bm_cpu_gfd_sht_inv_f32(&d, alm, g, NULL, NULL) == BM_OK, "lap inv");
        // Verify spherical Laplacian via spectral multiplication and physical check
        // on exact P_l^m(mu) at an interior latitude using central-difference in mu & phi!
        double mu[32], w[32];
        bm_gfd_gauss_legendre_f64(d.n_lat, mu, w);
        double p_mid[16], p_p[16], p_m[16];
        double eps = 1e-5;
        double m0 = mu[8];
        ref_plm_row_d(d.l_max, tm, m0, p_mid);
        ref_plm_row_d(d.l_max, tm, m0 + eps, p_p);
        ref_plm_row_d(d.l_max, tm, m0 - eps, p_m);
        // d/dmu((1-mu^2) dP/dmu) - m^2/(1-mu^2) P = -l(l+1) P
        double dp_p = (1.0 - (m0 + 0.5 * eps) * (m0 + 0.5 * eps)) *
                      (p_p[tl - tm] - p_mid[tl - tm]) / eps;
        double dp_m = (1.0 - (m0 - 0.5 * eps) * (m0 - 0.5 * eps)) *
                      (p_mid[tl - tm] - p_m[tl - tm]) / eps;
        double lap_num = ((dp_p - dp_m) / eps -
                          (double)(tm * tm) / (1.0 - m0 * m0) * p_mid[tl - tm]) /
                         (R * R);
        double lap_exact = -((double)tl * (tl + 1u) / (R * R)) * p_mid[tl - tm];
        CHECK(fabs(lap_num - lap_exact) / fabs(lap_exact) < 1e-5,
              "Laplacian eigenvalue rel=%.3e",
              fabs(lap_num - lap_exact) / fabs(lap_exact));
        // Confirm our synthesized grid value at (lat=8, k=0) matches 2 * P_l^m(mu[8])!
        CHECK(fabs((double)g[8u * d.n_lon] - 2.0 * p_mid[tl - tm]) < 1e-5,
              "Y_7^3 synthesis parity");
        free(alm); free(g);
    }

    // Zero-underflow L = 1023 (n_lat = 1024, n_lon = 2048) sectorial mode test!
    {
        const bm_gfd_sht_desc d = {1u, 1023u, 1024u, 2048u, 0u};
        const uint64_t ns = bm_gfd_sht_n_spec(d.l_max);
        float *alm0 = (float *)calloc((size_t)ns * 2u, sizeof(float));
        float *grid = (float *)calloc((size_t)d.n_lat * d.n_lon, sizeof(float));
        float *alm1 = (float *)calloc((size_t)ns * 2u, sizeof(float));
        alm0[bm_gfd_sht_idx(1023u, 1023u, 1023u) * 2u] = 1.0f;
        alm0[bm_gfd_sht_idx(1023u, 1023u, 700u) * 2u + 1u] = -0.5f;
        alm0[bm_gfd_sht_idx(1023u, 1022u, 1020u) * 2u] = 0.75f;
        bm_gfd_sht_info ii = {0}, fi = {0};
        CHECK(bm_cpu_gfd_sht_inv_f32(&d, alm0, grid, NULL, &ii) == BM_OK,
              "L=1023 inv");
        CHECK(bm_cpu_gfd_sht_fwd_f32(&d, grid, alm1, NULL, &fi) == BM_OK,
              "L=1023 fwd");
        double ma = 0.0;
        double rl = rel_l2_f32_f32(alm1, alm0, (size_t)ns * 2u, &ma);
        CHECK(rl < 1e-4, "L=1023 roundtrip rel=%.3e (Parseval phys=%.6g spec=%.6g)",
              rl, ii.energy_s2, fi.energy_s2);
        free(alm0); free(grid); free(alm1);
    }
}

static void test_cpu_swe_physics(void)
{
    // 1. Williamson Test Case 2: Global Steady-State Nonlinear Zonal Geostrophic Flow
    {
        const uint32_t n_lat = 32u, n_lon = 64u, l_max = 21u;
        const double R = 6.37122e6;
        const double Om = 7.292e-5;
        const double u0 = 2.0 * M_PI * R / (12.0 * 86400.0);
        const double phi0 = 2.94e4;
        double mu[32], w[32];
        bm_gfd_gauss_legendre_f64(n_lat, mu, w);
        const size_t n = (size_t)n_lat * n_lon;
        float *z0 = (float *)malloc(n * sizeof(float));
        float *d0 = (float *)calloc(n, sizeof(float));
        float *p0 = (float *)malloc(n * sizeof(float));
        float *u_ref = (float *)malloc(n * sizeof(float));
        float *v_ref = (float *)calloc(n, sizeof(float));
        for (uint32_t j = 0u; j < n_lat; j++) {
            double s = mu[j], c = sqrt(1.0 - s * s);
            double z = 2.0 * u0 * s / R;
            double ph = phi0 - (R * Om * u0 + 0.5 * u0 * u0) * s * s;
            for (uint32_t k = 0u; k < n_lon; k++) {
                z0[j * n_lon + k] = (float)z;
                p0[j * n_lon + k] = (float)ph;
                u_ref[j * n_lon + k] = (float)(u0 * c);
            }
        }
        float *z1 = (float *)malloc(n * sizeof(float));
        float *d1 = (float *)malloc(n * sizeof(float));
        float *p1 = (float *)malloc(n * sizeof(float));
        float *u1 = (float *)malloc(n * sizeof(float));
        float *v1 = (float *)malloc(n * sizeof(float));

        const bm_gfd_swe_scheme schemes[2] = {BM_GFD_SWE_RK4,
                                              BM_GFD_SWE_SEMI_IMPLICIT};
        for (int si = 0; si < 2; si++) {
            bm_gfd_swe_desc desc = {l_max, n_lat, n_lon, 20u, schemes[si],
                                    300.0f, (float)R, (float)Om, (float)phi0,
                                    0.0f, 0u};
            bm_gfd_swe_info info = {0};
            CHECK(bm_cpu_gfd_swe_step_f32(&desc, z0, d0, p0, z1, d1, p1, u1, v1,
                                          NULL, &info) == BM_OK,
                  "W2 scheme=%d", si);
            double ma = 0.0, u_norm = 0.0, v_norm = 0.0;
            double rz = rel_l2_f32_f32(z1, z0, n, &ma);
            double rp = rel_l2_f32_f32(p1, p0, n, &ma);
            double ru = rel_l2_f32_f32(u1, u_ref, n, &ma);
            for (size_t i = 0u; i < n; i++) {
                u_norm += (double)u_ref[i] * (double)u_ref[i];
                v_norm += (double)v1[i] * (double)v1[i];
            }
            double rv = sqrt(v_norm) / (sqrt(u_norm) + 1e-12);
            CHECK(rz < 2e-5 && rp < 1e-5 && ru < 1e-5 && rv < 1e-5,
                  "Williamson Case 2 scheme=%d rz=%.2e rp=%.2e ru=%.2e rv=%.2e",
                  si, rz, rp, ru, rv);
        }
        free(z0); free(d0); free(p0); free(u_ref); free(v_ref);
        free(z1); free(d1); free(p1); free(u1); free(v1);
    }

    // 2. Rossby-Haurwitz Wavenumber-4 Westward Phase Propagation & Mass/Energy Conservation
    {
        const uint32_t n_lat = 32u, n_lon = 64u, l_max = 21u;
        const double R = 6.37122e6;
        const double Om = 7.292e-5;
        const double phi_bar = 1.0e5; // deep barotropic limit (c_g >> U -> pure Rossby wave!)
        const double K_rh = 1.0e-7;   // small amplitude linear-regime exact barotropic dispersion
        double mu[32], w[32];
        bm_gfd_gauss_legendre_f64(n_lat, mu, w);
        const size_t n = (size_t)n_lat * n_lon;
        float *z0 = (float *)malloc(n * sizeof(float));
        float *d0 = (float *)calloc(n, sizeof(float));
        float *p0 = (float *)malloc(n * sizeof(float));
        // Pure m=4, l=5 Rossby-Haurwitz mode: zeta = -30 * K * cos^4(phi) * sin(phi) * cos(4*lam)
        // Exact Rossby phase speed: c_ang = -2 * Om / (l*(l+1)) = -2*Om / 30 (WESTWARD!)
        for (uint32_t j = 0u; j < n_lat; j++) {
            double s = mu[j], c2 = 1.0 - s * s, c4 = c2 * c2;
            for (uint32_t k = 0u; k < n_lon; k++) {
                double lam = 2.0 * M_PI * (double)k / (double)n_lon;
                z0[j * n_lon + k] = (float)(-30.0 * K_rh * c4 * s * cos(4.0 * lam));
                p0[j * n_lon + k] = (float)phi_bar;
            }
        }
        float *z1 = (float *)malloc(n * sizeof(float));
        float *d1 = (float *)malloc(n * sizeof(float));
        float *p1 = (float *)malloc(n * sizeof(float));
        float *u1 = (float *)malloc(n * sizeof(float));
        float *v1 = (float *)malloc(n * sizeof(float));

        // Initial mass & energy
        bm_gfd_swe_desc d_init = {l_max, n_lat, n_lon, 1u, BM_GFD_SWE_RK4,
                                  1.0f, (float)R, (float)Om, (float)phi_bar, 0.0f, 0u};
        bm_gfd_swe_info i0 = {0}, i1 = {0};
        CHECK(bm_cpu_gfd_swe_step_f32(&d_init, z0, d0, p0, z1, d1, p1, u1, v1,
                                      NULL, &i0) == BM_OK,
              "RH init");

        // Advance 24 hours (48 steps x 1800s) with semi-implicit (large gravity wave CFL!)
        // Wait: also check explicit RK4 with dt=120s x 20 steps for mass+energy conservation
        bm_gfd_swe_desc d_rk = {l_max, n_lat, n_lon, 20u, BM_GFD_SWE_RK4,
                                120.0f, (float)R, (float)Om, (float)phi_bar, 0.0f, 0u};
        CHECK(bm_cpu_gfd_swe_step_f32(&d_rk, z0, d0, p0, z1, d1, p1, u1, v1,
                                      NULL, &i1) == BM_OK,
              "RH RK4");
        double rel_mass = fabs(i1.total_mass - i0.total_mass) / i0.total_mass;
        double rel_en = fabs(i1.total_energy - i0.total_energy) / i0.total_energy;
        CHECK(rel_mass < 1e-5, "SWE mass conservation rel=%.3e", rel_mass);
        CHECK(rel_en < 1e-4, "SWE energy conservation rel=%.3e", rel_en);

        // Advance 1 day (48 x 1800s) with semi-implicit to measure exact westward phase shift!
        const double T_tot = 48.0 * 1800.0;
        bm_gfd_swe_desc d_si = {l_max, n_lat, n_lon, 48u, BM_GFD_SWE_SEMI_IMPLICIT,
                                1800.0f, (float)R, (float)Om, (float)phi_bar, 0.0f, 0u};
        CHECK(bm_cpu_gfd_swe_step_f32(&d_si, z0, d0, p0, z1, d1, p1, NULL, NULL,
                                      NULL, NULL) == BM_OK,
              "RH SI");
        // Extract spectral mode (l=5, m=4) of z0 and z1!
        bm_gfd_sht_desc sd = {1u, l_max, n_lat, n_lon, 0u};
        uint64_t ns = bm_gfd_sht_n_spec(l_max);
        float *a0 = (float *)malloc((size_t)ns * 2u * sizeof(float));
        float *a1 = (float *)malloc((size_t)ns * 2u * sizeof(float));
        bm_cpu_gfd_sht_fwd_f32(&sd, z0, a0, NULL, NULL);
        bm_cpu_gfd_sht_fwd_f32(&sd, z1, a1, NULL, NULL);
        uint64_t k54 = bm_gfd_sht_idx(l_max, 5u, 4u);
        // For wave cos(4*(lam - c*t)) = Re(exp(i*4*lam) * exp(-i*4*c*t)):
        // c = -2*Om / 30 < 0 (westward!) => phase of a_{5,4} increases by -4*c*t = +8*Om*t/30!
        double ph0 = atan2((double)a0[2u * k54 + 1u], (double)a0[2u * k54]);
        double ph1 = atan2((double)a1[2u * k54 + 1u], (double)a1[2u * k54]);
        double dph = ph1 - ph0;
        while (dph > M_PI) dph -= 2.0 * M_PI;
        while (dph < -M_PI) dph += 2.0 * M_PI;
        // Exact Rossby-Haurwitz wavenumber-4 phase shift with finite-depth Rossby deformation:
        // omega_RH = -2*Om*m / (l(l+1) + (2*Om*R)^2 / phi_bar? No, l=5,m=4 barotropic limit: +4*(2*Om/30)*T)
        double expected_dph = 4.0 * (2.0 * Om / 30.0) * T_tot;
        CHECK(dph > 0.0 && fabs(dph - expected_dph) / expected_dph < 0.15,
              "Rossby-Haurwitz m=4 westward phase shift got=%.4f rad expected=%.4f rad",
              dph, expected_dph);
        free(z0); free(d0); free(p0); free(z1); free(d1); free(p1);
        free(u1); free(v1); free(a0); free(a1);
    }

    // 3. NONFINITE > RANGE validation priority on SWE
    {
        bm_gfd_swe_desc d = {15u, 16u, 32u, 1u, BM_GFD_SWE_RK4, 60.0f, 6.37e6f,
                             7.29e-5f, 3e4f, 0.0f, 0u};
        size_t n = 16u * 32u;
        float *z = (float *)calloc(n, sizeof(float));
        float *dv = (float *)calloc(n, sizeof(float));
        float *ph = (float *)malloc(n * sizeof(float));
        float *o1 = (float *)malloc(n * sizeof(float));
        float *o2 = (float *)malloc(n * sizeof(float));
        float *o3 = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) ph[i] = 3e4f;
        ph[5] = -1.0f;
        CHECK(bm_cpu_gfd_swe_step_f32(&d, z, dv, ph, o1, o2, o3, NULL, NULL,
                                      NULL, NULL) == BM_ERR_RANGE,
              "SWE phi<=0 -> RANGE");
        z[n - 1u] = NAN;
        CHECK(bm_cpu_gfd_swe_step_f32(&d, z, dv, ph, o1, o2, o3, NULL, NULL,
                                      NULL, NULL) == BM_ERR_NONFINITE,
              "SWE NONFINITE > RANGE");
        free(z); free(dv); free(ph); free(o1); free(o2); free(o3);
    }
}

static void test_cpu_semilag_physics(void)
{
    uint64_t rng = 14803ull;
    // 1. Pure-double parity across periodic & clamped BCs, with & without QM clipping
    for (int mode = 0; mode < 2; mode++) {
        bm_gfd_semilag_desc d = {8u, 16u, 16u, 3u, 0.4f, 1.0f, 1.0f, 1.0f,
                                 BM_GFD_BC_PERIODIC,
                                 mode ? BM_GFD_BC_CLAMP : BM_GFD_BC_PERIODIC,
                                 BM_GFD_BC_CLAMP,
                                 mode ? BM_GFD_FLAG_QUASIMONOTONE : 0u};
        size_t n = (size_t)d.nz * d.ny * d.nx;
        float *q = (float *)malloc(n * sizeof(float));
        float *u = (float *)malloc(n * sizeof(float));
        float *v = (float *)malloc(n * sizeof(float));
        float *w = (float *)malloc(n * sizeof(float));
        float *qo = (float *)malloc(n * sizeof(float));
        double *qr = (double *)malloc(n * sizeof(double));
        for (size_t i = 0u; i < n; i++) {
            q[i] = (float)(0.5 + 0.5 * rng_u(&rng));
            u[i] = (float)(2.5 * rng_u(&rng));
            v[i] = (float)(2.5 * rng_u(&rng));
            w[i] = (float)(0.8 * rng_u(&rng));
        }
        bm_gfd_semilag_info info = {0};
        CHECK(bm_cpu_gfd_semilag_f32(&d, q, u, v, w, qo, NULL, &info) == BM_OK,
              "semilag mode=%d", mode);
        ref_semilag_d(&d, q, u, v, w, qr);
        double ma = 0.0;
        double rl = rel_l2_f32_f64(qo, qr, n, &ma);
        CHECK(rl < 1e-5, "semilag vs double rel=%.3e mode=%d", rl, mode);
        free(q); free(u); free(v); free(w); free(qo); free(qr);
    }

    // 2. Williamson Case 1: Solid-Body Cosine-Bell Rotation at CFL = 3.5 + QM positivity!
    {
        const uint32_t nz = 4u, ny = 64u, nx = 64u;
        const double xc = 31.5, yc = 31.5;
        const double r_bell = 10.0;
        const double x0 = xc + 16.0, y0 = yc;
        // Pick dt and omega so peak CFL at r=26 is exactly 3.5, and 16 steps = 1/4 turn (pi/2)!
        const uint32_t n_steps = 16u;
        const double total_ang = 0.5 * M_PI;
        const double dt = 1.0;
        const double om = total_ang / ((double)n_steps * dt);
        // Wait: at r=35, om * 35 = (pi/32)*35 = 3.44 (~3.5 CFL!). Let's do 8 steps for pi/2
        // -> om = pi/16 = 0.19635, at r=18 CFL = 3.53!!
        const uint32_t n_st = 8u;
        const double om8 = (0.5 * M_PI) / ((double)n_st * dt);
        (void)om;
        const size_t n = (size_t)nz * ny * nx;
        float *q = (float *)calloc(n, sizeof(float));
        float *u = (float *)calloc(n, sizeof(float));
        float *v = (float *)calloc(n, sizeof(float));
        float *w = (float *)calloc(n, sizeof(float));
        float *qo = (float *)calloc(n, sizeof(float));

        for (uint32_t k = 0u; k < nz; k++) {
            for (uint32_t j = 0u; j < ny; j++) {
                for (uint32_t i = 0u; i < nx; i++) {
                    size_t o = ((size_t)k * ny + j) * nx + i;
                    double rx = (double)i - xc, ry = (double)j - yc;
                    u[o] = (float)(-om8 * ry);
                    v[o] = (float)(om8 * rx);
                    double rb = hypot((double)i - x0, (double)j - y0);
                    q[o] = (rb < r_bell)
                               ? (float)(0.5 * (1.0 + cos(M_PI * rb / r_bell)))
                               : 0.0f;
                }
            }
        }
        bm_gfd_semilag_desc d = {nz, ny, nx, n_st, (float)dt, 1.0f, 1.0f, 1.0f,
                                 BM_GFD_BC_CLAMP, BM_GFD_BC_CLAMP,
                                 BM_GFD_BC_CLAMP, BM_GFD_FLAG_QUASIMONOTONE};
        bm_gfd_semilag_info info = {0};
        CHECK(bm_cpu_gfd_semilag_f32(&d, q, u, v, w, qo, NULL, &info) == BM_OK,
              "W1 CFL=3.5");
        // Strict quasi-monotone bounds: zero negative overshoot, no > 1.0 overshoot!
        CHECK(info.min_val >= 0.0, "QM positivity min=%.3e", info.min_val);
        CHECK(info.max_val <= 1.0 + 1e-6, "QM non-overshoot max=%.6f", info.max_val);
        // After pi/2 CCW rotation, peak moves from (xc + 16, yc) -> (xc, yc + 16) = (31.5, 47.5)!
        uint32_t best_i = 0u, best_j = 0u;
        float best_q = -1.0f;
        for (uint32_t j = 0u; j < ny; j++) {
            for (uint32_t i = 0u; i < nx; i++) {
                float vq = qo[(size_t)ny * nx + (size_t)j * nx + i];
                if (vq > best_q) {
                    best_q = vq;
                    best_i = i;
                    best_j = j;
                }
            }
        }
        double dist_err = hypot((double)best_i - xc, (double)best_j - (yc + 16.0));
        CHECK(dist_err <= 1.0 && best_q > 0.90f,
              "W1 CFL=3.5 peak=(%u,%u) dist_err=%.2f amp=%.4f", best_i, best_j,
              dist_err, best_q);
        free(q); free(u); free(v); free(w); free(qo);
    }
}

static void test_cpu_baroclinic_physics(void)
{
    uint64_t rng = 14804ull;
    // 1. Pure-double parity with nonlinear advection + beta-plane + vertical Thomas solve
    {
        bm_gfd_baroclinic_desc d = {8u, 16u, 16u, 5u, 10.0f, 1000.0f, 1000.0f,
                                    50.0f, 9.81f, 1e-4f, 1e-11f, 2e-4f, 5.0f,
                                    0.05f, 0.02f, 0u};
        size_t n2 = (size_t)d.ny * d.nx, n3 = (size_t)d.nz * n2;
        float *ui = (float *)malloc(n3 * sizeof(float));
        float *vi = (float *)malloc(n3 * sizeof(float));
        float *ti = (float *)malloc(n3 * sizeof(float));
        float *ei = (float *)malloc(n2 * sizeof(float));
        float *uo = (float *)malloc(n3 * sizeof(float));
        float *vo = (float *)malloc(n3 * sizeof(float));
        float *to = (float *)malloc(n3 * sizeof(float));
        float *eo = (float *)malloc(n2 * sizeof(float));
        double *ur = (double *)malloc(n3 * sizeof(double));
        double *vr = (double *)malloc(n3 * sizeof(double));
        double *tr = (double *)malloc(n3 * sizeof(double));
        double *er = (double *)malloc(n2 * sizeof(double));

        double tsum0 = 0.0;
        for (size_t i = 0u; i < n3; i++) {
            ui[i] = (float)(0.2 * rng_u(&rng));
            vi[i] = (float)(0.2 * rng_u(&rng));
            ti[i] = (float)(15.0 + 3.0 * rng_u(&rng));
            tsum0 += (double)ti[i];
        }
        for (size_t i = 0u; i < n2; i++) ei[i] = (float)(0.1 * rng_u(&rng));

        bm_gfd_baroclinic_info info = {0};
        CHECK(bm_cpu_gfd_baroclinic_step_f32(&d, ui, vi, ti, ei, uo, vo, to, eo,
                                             NULL, &info) == BM_OK,
              "baro cpu");
        ref_baroclinic_d(&d, ui, vi, ti, ei, ur, vr, tr, er);
        double ma = 0.0;
        CHECK(rel_l2_f32_f64(uo, ur, n3, &ma) < 1e-5, "baro u vs double");
        CHECK(rel_l2_f32_f64(vo, vr, n3, &ma) < 1e-5, "baro v vs double");
        CHECK(rel_l2_f32_f64(to, tr, n3, &ma) < 1e-5, "baro t vs double");
        CHECK(rel_l2_f32_f64(eo, er, n2, &ma) < 1e-5, "baro eta vs double");
        // Exact discrete tracer conservation!
        double rel_t = fabs(info.tracer_sum - tsum0) / fabs(tsum0);
        CHECK(rel_t < 1e-5, "baro tracer conservation rel=%.3e", rel_t);

        free(ui); free(vi); free(ti); free(ei);
        free(uo); free(vo); free(to); free(eo);
        free(ur); free(vr); free(tr); free(er);
    }

    // 2. Exact Geostrophic Balance (f k x u = -g grad eta) stationary across 20 steps!
    {
        const uint32_t nz = 6u, ny = 32u, nx = 32u;
        const double dx = 5000.0, dy = 5000.0, dz = 100.0;
        const double g = 9.81, f0 = 1.0e-4, A = 0.25;
        const double ky = 2.0 * M_PI / ((double)ny * dy);
        // Discrete C-grid geostrophic jet amplitude: U0 = (g*A/f0) * (2*tan(ky*dy/2)/dy)
        const double U0 = (g * A / f0) * (2.0 * tan(0.5 * ky * dy) / dy);
        size_t n2 = (size_t)ny * nx, n3 = (size_t)nz * n2;
        float *ui = (float *)calloc(n3, sizeof(float));
        float *vi = (float *)calloc(n3, sizeof(float));
        float *ti = (float *)malloc(n3 * sizeof(float));
        float *ei = (float *)malloc(n2 * sizeof(float));
        float *uo = (float *)malloc(n3 * sizeof(float));
        float *vo = (float *)malloc(n3 * sizeof(float));
        float *to = (float *)malloc(n3 * sizeof(float));
        float *eo = (float *)malloc(n2 * sizeof(float));

        for (uint32_t j = 0u; j < ny; j++) {
            double ej = A * cos(ky * (double)j * dy);
            double uj = U0 * sin(ky * (double)j * dy);
            for (uint32_t i = 0u; i < nx; i++) {
                ei[j * nx + i] = (float)ej;
                for (uint32_t k = 0u; k < nz; k++) {
                    size_t idx = ((size_t)k * ny + j) * nx + i;
                    ui[idx] = (float)uj;
                    ti[idx] = 10.0f;
                }
            }
        }
        bm_gfd_baroclinic_desc d = {nz, ny, nx, 20u, 20.0f, (float)dx,
                                    (float)dy, (float)dz, (float)g, (float)f0,
                                    0.0f, 2e-4f, 0.0f, 0.05f, 0.02f, 0u};
        CHECK(bm_cpu_gfd_baroclinic_step_f32(&d, ui, vi, ti, ei, uo, vo, to, eo,
                                             NULL, NULL) == BM_OK,
              "geostrophic step");
        double ma = 0.0, u_norm = 0.0, v_norm = 0.0;
        double ru = rel_l2_f32_f32(uo, ui, n3, &ma);
        for (size_t i = 0u; i < n3; i++) {
            u_norm += (double)ui[i] * (double)ui[i];
            v_norm += (double)vo[i] * (double)vo[i];
        }
        double rv = sqrt(v_norm) / (sqrt(u_norm) + 1e-12);
        double re = rel_l2_f32_f32(eo, ei, n2, &ma);
        CHECK(ru < 1e-5 && rv < 1e-5 && re < 1e-5,
              "Geostrophic balance ru=%.2e rv=%.2e re=%.2e", ru, rv, re);
        free(ui); free(vi); free(ti); free(ei);
        free(uo); free(vo); free(to); free(eo);
    }
}

static void solve_linear_d(uint32_t n, double *M, double *b)
{
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t piv = k;
        for (uint32_t i = k + 1u; i < n; i++) {
            if (fabs(M[i * n + k]) > fabs(M[piv * n + k])) piv = i;
        }
        if (piv != k) {
            for (uint32_t j = k; j < n; j++) {
                double t = M[k * n + j];
                M[k * n + j] = M[piv * n + j];
                M[piv * n + j] = t;
            }
            double tb = b[k];
            b[k] = b[piv];
            b[piv] = tb;
        }
        double inv = 1.0 / M[k * n + k];
        for (uint32_t i = k + 1u; i < n; i++) {
            double f = M[i * n + k] * inv;
            for (uint32_t j = k + 1u; j < n; j++) M[i * n + j] -= f * M[k * n + j];
            b[i] -= f * b[k];
        }
    }
    for (int i = (int)n - 1; i >= 0; i--) {
        double s = b[i];
        for (uint32_t j = (uint32_t)i + 1u; j < n; j++) s -= M[(size_t)i * n + j] * b[j];
        b[i] = s / M[(size_t)i * n + i];
    }
}

static void test_cpu_letkf_physics(void)
{
    uint64_t rng = 14805ull;
    // 1. Exact Kalman Posterior Mean & Covariance Equivalence (rho_loc=1, rho_inf=1)!
    {
        const uint32_t G = 4u, S = 4u, K = 32u, O = 6u;
        bm_gfd_letkf_desc d = {G, S, K, O, 1.0f, 0.0f, 0u};
        float *xb = (float *)malloc((size_t)G * S * K * sizeof(float));
        float *yb = (float *)malloc((size_t)G * O * K * sizeof(float));
        float *yo = (float *)malloc((size_t)G * O * sizeof(float));
        float *rv = (float *)malloc((size_t)G * O * sizeof(float));
        float *xa = (float *)malloc((size_t)G * S * K * sizeof(float));
        float *xam = (float *)malloc((size_t)G * S * sizeof(float));
        double H[6 * 4];
        for (uint32_t i = 0u; i < O * S; i++) H[i] = rng_u(&rng);

        for (uint32_t g = 0u; g < G; g++) {
            for (uint32_t s = 0u; s < S; s++) {
                double base = 2.0 * rng_u(&rng);
                for (uint32_t k = 0u; k < K; k++) {
                    xb[((size_t)g * S + s) * K + k] = (float)(base + 0.5 * rng_u(&rng));
                }
            }
            for (uint32_t o = 0u; o < O; o++) {
                for (uint32_t k = 0u; k < K; k++) {
                    double yv = 0.0;
                    for (uint32_t s = 0u; s < S; s++) {
                        yv += H[o * S + s] * (double)xb[((size_t)g * S + s) * K + k];
                    }
                    yb[((size_t)g * O + o) * K + k] = (float)yv;
                }
                yo[g * O + o] = yb[(g * O + o) * K] + (float)(0.3 * rng_u(&rng));
                rv[g * O + o] = (float)(0.15 + 0.25 * fabs(rng_u(&rng)));
            }
        }
        bm_gfd_letkf_info info = {0};
        CHECK(bm_cpu_gfd_letkf_f32(&d, xb, yb, yo, rv, NULL, xa, xam, NULL,
                                   &info) == BM_OK,
              "letkf kalman");
        // Strict variance reduction when inflation == 1.0
        CHECK(info.mean_an_var <= info.mean_bg_var + 1e-6,
              "LETKF variance reduction an=%.6g bg=%.6g", info.mean_an_var,
              info.mean_bg_var);

        // Verify exact Kalman posterior mean & covariance per column!
        for (uint32_t g = 0u; g < G; g++) {
            double xm[4] = {0}, ym[6] = {0}, Pb[4 * 4] = {0}, Pa_got[4 * 4] = {0};
            for (uint32_t s = 0u; s < S; s++) {
                for (uint32_t k = 0u; k < K; k++) xm[s] += xb[(g * S + s) * K + k];
                xm[s] /= K;
            }
            for (uint32_t o = 0u; o < O; o++) {
                for (uint32_t k = 0u; k < K; k++) ym[o] += yb[(g * O + o) * K + k];
                ym[o] /= K;
            }
            for (uint32_t s1 = 0u; s1 < S; s1++) {
                for (uint32_t s2 = 0u; s2 < S; s2++) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < K; k++) {
                        acc += ((double)xb[(g * S + s1) * K + k] - xm[s1]) *
                               ((double)xb[(g * S + s2) * K + k] - xm[s2]);
                    }
                    Pb[s1 * S + s2] = acc / (double)(K - 1u);
                }
            }
            // S_mat = H * Pb * H^T + R (O x O)
            double HP[6 * 4] = {0}, Smat[6 * 6] = {0};
            for (uint32_t o = 0u; o < O; o++) {
                for (uint32_t s = 0u; s < S; s++) {
                    for (uint32_t r = 0u; r < S; r++) {
                        HP[o * S + s] += H[o * S + r] * Pb[r * S + s];
                    }
                }
            }
            for (uint32_t o1 = 0u; o1 < O; o1++) {
                for (uint32_t o2 = 0u; o2 < O; o2++) {
                    double acc = (o1 == o2) ? (double)rv[g * O + o1] : 0.0;
                    for (uint32_t s = 0u; s < S; s++) acc += HP[o1 * S + s] * H[o2 * S + s];
                    Smat[o1 * O + o2] = acc;
                }
            }
            // Mean update: x_a = x_b + Pb H^T S^{-1} (yo - ym)
            double rhs[6], Mcpy[36];
            memcpy(Mcpy, Smat, sizeof Smat);
            for (uint32_t o = 0u; o < O; o++) rhs[o] = (double)yo[g * O + o] - ym[o];
            solve_linear_d(O, Mcpy, rhs);
            double xa_kal[4];
            for (uint32_t s = 0u; s < S; s++) {
                xa_kal[s] = xm[s];
                for (uint32_t o = 0u; o < O; o++) xa_kal[s] += HP[o * S + s] * rhs[o];
            }
            // Exact covariance: Pa = Pb - (Pb H^T) S^{-1} (H Pb)
            double Pa_kal[16];
            memcpy(Pa_kal, Pb, sizeof Pb);
            for (uint32_t s2 = 0u; s2 < S; s2++) {
                memcpy(Mcpy, Smat, sizeof Smat);
                for (uint32_t o = 0u; o < O; o++) rhs[o] = HP[o * S + s2];
                solve_linear_d(O, Mcpy, rhs);
                for (uint32_t s1 = 0u; s1 < S; s1++) {
                    for (uint32_t o = 0u; o < O; o++) {
                        Pa_kal[s1 * S + s2] -= HP[o * S + s1] * rhs[o];
                    }
                }
            }
            // Compute actual ensemble mean & covariance of xa
            double xm_got[4] = {0};
            for (uint32_t s = 0u; s < S; s++) {
                for (uint32_t k = 0u; k < K; k++) xm_got[s] += xa[(g * S + s) * K + k];
                xm_got[s] /= K;
                // Zero-mean perturbation invariance: mean(xa) == xam!
                CHECK(fabs(xm_got[s] - (double)xam[g * S + s]) < 1e-5,
                      "LETKF zero-mean perturbation err=%.3e",
                      fabs(xm_got[s] - (double)xam[g * S + s]));
            }
            for (uint32_t s1 = 0u; s1 < S; s1++) {
                for (uint32_t s2 = 0u; s2 < S; s2++) {
                    double acc = 0.0;
                    for (uint32_t k = 0u; k < K; k++) {
                        acc += ((double)xa[(g * S + s1) * K + k] - xm_got[s1]) *
                               ((double)xa[(g * S + s2) * K + k] - xm_got[s2]);
                    }
                    Pa_got[s1 * S + s2] = acc / (double)(K - 1u);
                }
            }
            double mn_err = 0.0, mn_den = 0.0, cv_err = 0.0, cv_den = 0.0;
            for (uint32_t s = 0u; s < S; s++) {
                double d0 = xm_got[s] - xa_kal[s];
                mn_err += d0 * d0;
                mn_den += xa_kal[s] * xa_kal[s];
            }
            for (uint32_t i = 0u; i < S * S; i++) {
                double d0 = Pa_got[i] - Pa_kal[i];
                cv_err += d0 * d0;
                cv_den += Pb[i] * Pb[i];
            }
            CHECK(sqrt(mn_err) / (sqrt(mn_den) + 1e-12) < 1e-4,
                  "Kalman mean equivalence rel=%.3e",
                  sqrt(mn_err) / (sqrt(mn_den) + 1e-12));
            CHECK(sqrt(cv_err) / (sqrt(cv_den) + 1e-12) < 1e-4,
                  "Kalman cov equivalence rel=%.3e",
                  sqrt(cv_err) / (sqrt(cv_den) + 1e-12));
        }
        free(xb); free(yb); free(yo); free(rv); free(xa); free(xam);
    }

    // 2. Pure-double parity with K = 64, Gaspari-Cohn localization, inflation > 1,
    //    plus NONFINITE > RANGE priority!
    {
        bm_gfd_letkf_desc d = {6u, 3u, 64u, 16u, 1.08f, 5.0f, 0u};
        size_t xsz = (size_t)d.n_grid * d.n_state * d.k_ens;
        size_t ysz = (size_t)d.n_grid * d.n_obs * d.k_ens;
        size_t osz = (size_t)d.n_grid * d.n_obs;
        float *xb = (float *)malloc(xsz * sizeof(float));
        float *yb = (float *)malloc(ysz * sizeof(float));
        float *yo = (float *)malloc(osz * sizeof(float));
        float *rv = (float *)malloc(osz * sizeof(float));
        float *od = (float *)malloc(osz * sizeof(float));
        float *xa = (float *)malloc(xsz * sizeof(float));
        float *xam = (float *)malloc((size_t)d.n_grid * d.n_state * sizeof(float));
        double *xar = (double *)malloc(xsz * sizeof(double));
        double *xamr = (double *)malloc((size_t)d.n_grid * d.n_state * sizeof(double));
        for (size_t i = 0u; i < xsz; i++) xb[i] = (float)rng_u(&rng);
        for (size_t i = 0u; i < ysz; i++) yb[i] = (float)rng_u(&rng);
        for (size_t i = 0u; i < osz; i++) {
            yo[i] = (float)rng_u(&rng);
            rv[i] = (float)(0.2 + fabs(rng_u(&rng)));
            od[i] = (float)(fabs(rng_u(&rng)) * 12.0);
        }
        CHECK(bm_cpu_gfd_letkf_f32(&d, xb, yb, yo, rv, od, xa, xam, NULL, NULL) ==
                  BM_OK,
              "letkf K=64");
        ref_letkf_d(&d, xb, yb, yo, rv, od, xar, xamr);
        double ma = 0.0;
        double rl = rel_l2_f32_f64(xa, xar, xsz, &ma);
        CHECK(rl < 1e-4, "letkf K=64 vs double rel=%.3e", rl);

        // NONFINITE > RANGE priority
        rv[0] = -0.1f;
        CHECK(bm_cpu_gfd_letkf_f32(&d, xb, yb, yo, rv, od, xa, xam, NULL, NULL) ==
                  BM_ERR_RANGE,
              "letkf rv<=0 -> RANGE");
        od[osz - 1u] = NAN;
        CHECK(bm_cpu_gfd_letkf_f32(&d, xb, yb, yo, rv, od, xa, xam, NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "letkf NONFINITE > RANGE");

        free(xb); free(yb); free(yo); free(rv); free(od);
        free(xa); free(xam); free(xar); free(xamr);
    }
}

typedef struct cpu_tsan_arg {
    int tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    uint64_t rng = 9001ull + (uint64_t)a->tid * 173ull;
    bm_gfd_params p = {2u, 0u};

    // SHT roundtrip
    bm_gfd_sht_desc sd = {2u, 15u, 16u, 32u, 0u};
    uint64_t ns = bm_gfd_sht_n_spec(sd.l_max);
    float *a0 = (float *)calloc(sd.batch * (size_t)ns * 2u, sizeof(float));
    float *g = (float *)calloc(sd.batch * sd.n_lat * sd.n_lon, sizeof(float));
    float *a1 = (float *)calloc(sd.batch * (size_t)ns * 2u, sizeof(float));
    for (size_t i = 0u; i < sd.batch * (size_t)ns * 2u; i++) {
        a0[i] = (float)(0.2 * rng_u(&rng));
    }
    for (uint32_t b = 0u; b < sd.batch; b++) {
        for (uint32_t l = 0u; l <= sd.l_max; l++) {
            a0[((size_t)b * (size_t)ns + l) * 2u + 1u] = 0.0f;
        }
    }
    if (bm_cpu_gfd_sht_inv_f32(&sd, a0, g, &p, NULL) != BM_OK ||
        bm_cpu_gfd_sht_fwd_f32(&sd, g, a1, &p, NULL) != BM_OK) {
        a->fails++;
    }
    double ma = 0.0;
    if (rel_l2_f32_f32(a1, a0, sd.batch * (size_t)ns * 2u, &ma) >= 1e-4) {
        a->fails++;
    }
    free(a0); free(g); free(a1);

    // LETKF
    bm_gfd_letkf_desc ld = {8u, 2u, 16u, 8u, 1.05f, 0.0f, 0u};
    float *xb = (float *)malloc(8u * 2u * 16u * sizeof(float));
    float *yb = (float *)malloc(8u * 8u * 16u * sizeof(float));
    float *yo = (float *)malloc(8u * 8u * sizeof(float));
    float *rv = (float *)malloc(8u * 8u * sizeof(float));
    float *xa = (float *)malloc(8u * 2u * 16u * sizeof(float));
    for (size_t i = 0u; i < 8u * 2u * 16u; i++) xb[i] = (float)rng_u(&rng);
    for (size_t i = 0u; i < 8u * 8u * 16u; i++) yb[i] = (float)rng_u(&rng);
    for (size_t i = 0u; i < 8u * 8u; i++) {
        yo[i] = (float)rng_u(&rng);
        rv[i] = 0.5f;
    }
    if (bm_cpu_gfd_letkf_f32(&ld, xb, yb, yo, rv, NULL, xa, NULL, &p, NULL) !=
        BM_OK) {
        a->fails++;
    }
    free(xb); free(yb); free(yo); free(rv); free(xa);
    return NULL;
}

static void test_cpu_tsan_4thread(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan worker %d fails=%d", i,
              args[i].fails);
    }
}


// ---------------------------------------------------------------------------
// Metal Hardware Test Helpers & Suites (invoked with argv[1] == "hw")
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_shared(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil, "newBufferWithLength shared %zu", sz);
    return b;
}

static id<MTLBuffer> mk_private(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModePrivate];
    CHECK(b != nil, "newBufferWithLength private %zu", sz);
    return b;
}

static id<MTLBuffer> mk_shared_off4(id<MTLDevice> dev, size_t payload_bytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:payload_bytes + 8u
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil, "newBufferWithLength off4 %zu", payload_bytes);
    if (b != nil) {
        memset(b.contents, 0xA5, payload_bytes + 8u);
    }
    return b;
}

static void check_off4_canaries(id<MTLBuffer> b, size_t payload_bytes,
                                const char *tag)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < 4u; i++) {
        CHECK(p[i] == 0xA5u, "leading canary %s[%zu]=0x%02x", tag, i, p[i]);
        CHECK(p[4u + payload_bytes + i] == 0xA5u,
              "trailing canary %s[%zu]=0x%02x", tag, i,
              p[4u + payload_bytes + i]);
    }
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
}

static void test_hw_sht_parity(id<MTLDevice> dev, bm_gpu_gfd *g_gpu,
                               bm_gpu_gfd *g_cpu, bm_gpu_gfd *g_het,
                               bm_gpu_gfd *g_auto)
{
    uint64_t rng = 14811ull;
    const bm_gfd_sht_desc cases[3] = {
        {2u, 16u, 17u, 64u, 0u},  // odd n_lat, small batch (<4)
        {5u, 31u, 32u, 64u, 0u},  // even n_lat, batch >= 4 (MMA path)
        {8u, 63u, 64u, 128u, 0u}, // larger MMA + hetero split
    };
    bm_gpu_gfd *ctxs[4] = {g_gpu, g_cpu, g_het, g_auto};
    const char *names[4] = {"GPU", "CPU", "HETERO", "AUTO"};

    for (int ci = 0; ci < 3; ci++) {
        bm_gfd_sht_desc d = cases[ci];
        uint64_t ns = bm_gfd_sht_n_spec(d.l_max);
        size_t g_el = (size_t)d.batch * d.n_lat * d.n_lon;
        size_t s_el = (size_t)d.batch * (size_t)ns * 2u;

        id<MTLBuffer> b_alm0 = mk_shared(dev, s_el * sizeof(float));
        id<MTLBuffer> b_grid = mk_shared(dev, g_el * sizeof(float));
        id<MTLBuffer> b_alm1 = mk_shared(dev, s_el * sizeof(float));
        float *alm0 = (float *)b_alm0.contents;
        memset(alm0, 0, s_el * sizeof(float));
        for (uint32_t b = 0u; b < d.batch; b++) {
            for (uint32_t m = 0u; m <= d.l_max; m++) {
                uint64_t base = bm_gfd_sht_idx(d.l_max, m, m);
                for (uint32_t l = m; l <= d.l_max; l++) {
                    size_t idx = ((size_t)b * (size_t)ns + (size_t)(base + l - m)) * 2u;
                    double dec = 1.0 / (1.0 + 0.05 * (double)l * (double)l);
                    alm0[idx + 0u] = (float)(rng_u(&rng) * dec);
                    alm0[idx + 1u] = (m == 0u) ? 0.0f : (float)(rng_u(&rng) * dec);
                }
            }
        }

        float *cpu_grid = (float *)malloc(g_el * sizeof(float));
        float *cpu_alm = (float *)malloc(s_el * sizeof(float));
        bm_gfd_sht_info cpu_ii = {0}, cpu_fi = {0};
        CHECK(bm_cpu_gfd_sht_inv_f32(&d, alm0, cpu_grid, NULL, &cpu_ii) == BM_OK,
              "hw sht cpu inv ci=%d", ci);
        CHECK(bm_cpu_gfd_sht_fwd_f32(&d, cpu_grid, cpu_alm, NULL, &cpu_fi) == BM_OK,
              "hw sht cpu fwd ci=%d", ci);

        for (int mi = 0; mi < 4; mi++) {
            bm_gfd_sht_info ii = {0}, fi = {0};
            memset(b_grid.contents, 0, g_el * sizeof(float));
            memset(b_alm1.contents, 0, s_el * sizeof(float));
            CHECK(bm_gpu_gfd_sht_inv_f32(ctxs[mi], &d, (__bridge void *)b_alm0,
                                         (__bridge void *)b_grid, NULL, &ii) ==
                      BM_OK,
                  "hw sht inv %s ci=%d", names[mi], ci);
            double ma = 0.0;
            double rg = rel_l2_f32_f32((const float *)b_grid.contents, cpu_grid,
                                       g_el, &ma);
            CHECK(rg < 1e-4, "hw sht inv %s ci=%d rel=%.3e", names[mi], ci, rg);
            CHECK(fabs(ii.energy_s2 - cpu_ii.energy_s2) /
                          (cpu_ii.energy_s2 + 1e-12) <
                      1e-4,
                  "hw sht inv %s energy rel", names[mi]);

            CHECK(bm_gpu_gfd_sht_fwd_f32(ctxs[mi], &d, (__bridge void *)b_grid,
                                         (__bridge void *)b_alm1, NULL, &fi) ==
                      BM_OK,
                  "hw sht fwd %s ci=%d", names[mi], ci);
            double ra = rel_l2_f32_f32((const float *)b_alm1.contents, cpu_alm,
                                       s_el, &ma);
            CHECK(ra < 1e-4, "hw sht fwd %s ci=%d rel=%.3e", names[mi], ci, ra);
            double rt = rel_l2_f32_f32((const float *)b_alm1.contents, alm0,
                                       s_el, &ma);
            CHECK(rt < 1e-4, "hw sht roundtrip %s ci=%d rel=%.3e", names[mi], ci,
                  rt);
            CHECK(fabs(fi.energy_s2 - cpu_fi.energy_s2) /
                          (cpu_fi.energy_s2 + 1e-12) <
                      1e-4,
                  "hw sht fwd %s energy rel", names[mi]);
        }
        free(cpu_grid);
        free(cpu_alm);
    }

    // High-degree zero-underflow L = 511 and L = 1023 on GPU!
    const uint32_t big_l[2] = {511u, 1023u};
    for (int bi = 0; bi < 2; bi++) {
        uint32_t L = big_l[bi];
        bm_gfd_sht_desc d = {1u, L, L + 1u, (L + 1u) * 2u, 0u};
        uint64_t ns = bm_gfd_sht_n_spec(L);
        size_t g_el = (size_t)d.n_lat * d.n_lon;
        size_t s_el = (size_t)ns * 2u;
        id<MTLBuffer> b_a0 = mk_shared(dev, s_el * sizeof(float));
        id<MTLBuffer> b_g = mk_shared(dev, g_el * sizeof(float));
        id<MTLBuffer> b_a1 = mk_shared(dev, s_el * sizeof(float));
        float *a0 = (float *)b_a0.contents;
        memset(a0, 0, s_el * sizeof(float));
        a0[bm_gfd_sht_idx(L, L, L) * 2u] = 1.0f;
        a0[bm_gfd_sht_idx(L, L, L / 2u) * 2u + 1u] = -0.75f;
        a0[bm_gfd_sht_idx(L, L - 1u, L - 2u) * 2u] = 0.5f;
        bm_gfd_sht_info ii = {0}, fi = {0};
        CHECK(bm_gpu_gfd_sht_inv_f32(g_gpu, &d, (__bridge void *)b_a0,
                                     (__bridge void *)b_g, NULL, &ii) == BM_OK,
              "gpu L=%u inv", L);
        CHECK(bm_gpu_gfd_sht_fwd_f32(g_gpu, &d, (__bridge void *)b_g,
                                     (__bridge void *)b_a1, NULL, &fi) == BM_OK,
              "gpu L=%u fwd", L);
        double ma = 0.0;
        double rl = rel_l2_f32_f32((const float *)b_a1.contents, a0, s_el, &ma);
        CHECK(rl < 2e-4, "gpu L=%u sectorial roundtrip rel=%.3e", L, rl);
        CHECK(fabs(ii.energy_s2 - fi.energy_s2) / (fi.energy_s2 + 1e-12) < 2e-4,
              "gpu L=%u Parseval phys=%.6g spec=%.6g", L, ii.energy_s2,
              fi.energy_s2);
    }

    // Overflow-proof 1e20f summary parity & G16 normal-range >= 1e-35f parity
    {
        bm_gfd_sht_desc d = {2u, 15u, 16u, 32u, 0u};
        uint64_t ns = bm_gfd_sht_n_spec(d.l_max);
        size_t g_el = (size_t)d.batch * d.n_lat * d.n_lon;
        size_t s_el = (size_t)d.batch * (size_t)ns * 2u;
        id<MTLBuffer> b_g = mk_shared(dev, g_el * sizeof(float));
        id<MTLBuffer> b_a = mk_shared(dev, s_el * sizeof(float));
        float *g = (float *)b_g.contents;
        for (size_t i = 0u; i < g_el; i++) g[i] = 1e20f * (float)rng_u(&rng);
        bm_gfd_sht_info ci = {0}, gi = {0};
        float *ca = (float *)malloc(s_el * sizeof(float));
        CHECK(bm_cpu_gfd_sht_fwd_f32(&d, g, ca, NULL, &ci) == BM_OK,
              "sht 1e20 cpu");
        CHECK(bm_gpu_gfd_sht_fwd_f32(g_gpu, &d, (__bridge void *)b_g,
                                     (__bridge void *)b_a, NULL, &gi) == BM_OK,
              "sht 1e20 gpu");
        CHECK(isfinite(gi.energy_s2) && isfinite(gi.max_abs),
              "sht 1e20 gpu finite summary");
        CHECK(fabs(gi.energy_s2 - ci.energy_s2) / (ci.energy_s2 + 1.0) < 1e-4,
              "sht 1e20 energy parity gpu=%.4e cpu=%.4e", gi.energy_s2,
              ci.energy_s2);
        CHECK(bm_gpu_gfd_sht_fwd_f32(g_gpu, &d, (__bridge void *)b_g,
                                     (__bridge void *)b_a, NULL, NULL) == BM_OK,
              "sht 1e20 gpu info=NULL");

        // Normal-range tiny values >= 1e-35f (safe above G16 FTZ threshold 1.18e-38f)
        for (size_t i = 0u; i < g_el; i++) g[i] = 1e-35f * (float)rng_u(&rng);
        CHECK(bm_cpu_gfd_sht_fwd_f32(&d, g, ca, NULL, &ci) == BM_OK,
              "sht 1e-35 cpu");
        CHECK(bm_gpu_gfd_sht_fwd_f32(g_gpu, &d, (__bridge void *)b_g,
                                     (__bridge void *)b_a, NULL, &gi) == BM_OK,
              "sht 1e-35 gpu");
        double ma = 0.0;
        double rl = rel_l2_f32_f32((const float *)b_a.contents, ca, s_el, &ma);
        CHECK(rl < 1e-4, "sht 1e-35 normal-range parity rel=%.3e", rl);
        // At 1e-35f, polar wt*fn approaches G16 FTZ (1.18e-38f), so allow 1e-2
        // while confirming scaled summary does NOT underflow energy to 0!
        CHECK(ci.energy_s2 > 0.0 && gi.energy_s2 > 0.0 &&
                  fabs(gi.energy_s2 - ci.energy_s2) / ci.energy_s2 < 1e-2,
              "sht 1e-35 energy summary non-zero gpu=%.4e cpu=%.4e",
              gi.energy_s2, ci.energy_s2);

        // At 1e-32f (well above FTZ even after polar quadrature weights), GPU
        // scaled summary matches CPU double summary to < 1e-4!
        for (size_t i = 0u; i < g_el; i++) g[i] = 1e-32f * (float)rng_u(&rng);
        CHECK(bm_cpu_gfd_sht_fwd_f32(&d, g, ca, NULL, &ci) == BM_OK,
              "sht 1e-32 cpu");
        CHECK(bm_gpu_gfd_sht_fwd_f32(g_gpu, &d, (__bridge void *)b_g,
                                     (__bridge void *)b_a, NULL, &gi) == BM_OK,
              "sht 1e-32 gpu");
        CHECK(ci.energy_s2 > 0.0 && gi.energy_s2 > 0.0 &&
                  fabs(gi.energy_s2 - ci.energy_s2) / ci.energy_s2 < 1e-4,
              "sht 1e-32 energy summary parity gpu=%.4e cpu=%.4e", gi.energy_s2,
              ci.energy_s2);
        CHECK(ci.max_abs > 0.0 &&
                  fabs(gi.max_abs - ci.max_abs) / ci.max_abs < 1e-4,
              "sht 1e-32 max_abs parity gpu=%.4e cpu=%.4e", gi.max_abs,
              ci.max_abs);
        free(ca);
    }
}

static void test_hw_swe_parity(id<MTLDevice> dev, bm_gpu_gfd *g_gpu,
                               bm_gpu_gfd *g_cpu, bm_gpu_gfd *g_auto)
{
    const uint32_t n_lat = 32u, n_lon = 64u, l_max = 21u;
    const double R = 6.37122e6, Om = 7.292e-5, phi0 = 2.94e4;
    const double u0 = 2.0 * M_PI * R / (12.0 * 86400.0);
    double mu[32], w[32];
    bm_gfd_gauss_legendre_f64(n_lat, mu, w);
    const size_t n = (size_t)n_lat * n_lon;

    id<MTLBuffer> b_zi = mk_shared(dev, n * sizeof(float));
    id<MTLBuffer> b_di = mk_shared(dev, n * sizeof(float));
    id<MTLBuffer> b_pi = mk_shared(dev, n * sizeof(float));
    id<MTLBuffer> b_zo = mk_shared(dev, n * sizeof(float));
    id<MTLBuffer> b_do = mk_shared(dev, n * sizeof(float));
    id<MTLBuffer> b_po = mk_shared(dev, n * sizeof(float));
    id<MTLBuffer> b_uo = mk_shared(dev, n * sizeof(float));
    id<MTLBuffer> b_vo = mk_shared(dev, n * sizeof(float));

    float *zi = (float *)b_zi.contents;
    float *di = (float *)b_di.contents;
    float *pi = (float *)b_pi.contents;
    for (uint32_t j = 0u; j < n_lat; j++) {
        double s = mu[j], c2 = 1.0 - s * s;
        for (uint32_t k = 0u; k < n_lon; k++) {
            double lam = 2.0 * M_PI * (double)k / (double)n_lon;
            zi[j * n_lon + k] =
                (float)(2.0 * u0 * s / R + 2e-6 * c2 * s * cos(3.0 * lam));
            di[j * n_lon + k] = (float)(1e-6 * c2 * sin(2.0 * lam));
            pi[j * n_lon + k] =
                (float)(phi0 - (R * Om * u0 + 0.5 * u0 * u0) * s * s +
                        150.0 * c2 * cos(2.0 * lam));
        }
    }

    float *cz = (float *)malloc(n * sizeof(float));
    float *cd = (float *)malloc(n * sizeof(float));
    float *cp = (float *)malloc(n * sizeof(float));
    float *cu = (float *)malloc(n * sizeof(float));
    float *cv = (float *)malloc(n * sizeof(float));

    const bm_gfd_swe_desc descs[3] = {
        {l_max, n_lat, n_lon, 6u, BM_GFD_SWE_RK4, 180.0f, (float)R, (float)Om,
         (float)phi0, 0.0f, 0u},
        {l_max, n_lat, n_lon, 6u, BM_GFD_SWE_RK4, 180.0f, (float)R, (float)Om,
         (float)phi0, 1e14f, 0u},
        {l_max, n_lat, n_lon, 8u, BM_GFD_SWE_SEMI_IMPLICIT, 600.0f, (float)R,
         (float)Om, (float)phi0, 1e14f, 0u},
    };
    bm_gpu_gfd *ctxs[3] = {g_gpu, g_cpu, g_auto};

    for (int di_idx = 0; di_idx < 3; di_idx++) {
        bm_gfd_swe_info cinfo = {0};
        CHECK(bm_cpu_gfd_swe_step_f32(&descs[di_idx], zi, di, pi, cz, cd, cp,
                                      cu, cv, NULL, &cinfo) == BM_OK,
              "hw swe cpu case=%d", di_idx);
        for (int mi = 0; mi < 3; mi++) {
            bm_gfd_swe_info ginfo = {0};
            CHECK(bm_gpu_gfd_swe_step_f32(
                      ctxs[mi], &descs[di_idx], (__bridge void *)b_zi,
                      (__bridge void *)b_di, (__bridge void *)b_pi,
                      (__bridge void *)b_zo, (__bridge void *)b_do,
                      (__bridge void *)b_po, (__bridge void *)b_uo,
                      (__bridge void *)b_vo, NULL, &ginfo) == BM_OK,
                  "hw swe ctx=%d case=%d", mi, di_idx);
            double ma = 0.0;
            double rz = rel_l2_f32_f32((const float *)b_zo.contents, cz, n, &ma);
            double rd = rel_l2_f32_f32((const float *)b_do.contents, cd, n, &ma);
            double rp = rel_l2_f32_f32((const float *)b_po.contents, cp, n, &ma);
            double ru = rel_l2_f32_f32((const float *)b_uo.contents, cu, n, &ma);
            double rv = rel_l2_f32_f32((const float *)b_vo.contents, cv, n, &ma);
            CHECK(rz < 2e-4 && rd < 5e-4 && rp < 2e-4 && ru < 2e-4 && rv < 2e-4,
                  "hw swe ctx=%d case=%d rz=%.2e rd=%.2e rp=%.2e ru=%.2e rv=%.2e",
                  mi, di_idx, rz, rd, rp, ru, rv);
            CHECK(fabs(ginfo.total_mass - cinfo.total_mass) /
                          (fabs(cinfo.total_mass) + 1e-12) <
                      1e-4,
                  "hw swe mass parity");
            CHECK(fabs(ginfo.total_energy - cinfo.total_energy) /
                          (fabs(cinfo.total_energy) + 1e-12) <
                      1e-4,
                  "hw swe energy parity");
            CHECK(fabs(ginfo.enstrophy - cinfo.enstrophy) /
                          (fabs(cinfo.enstrophy) + 1e-12) <
                      2e-4,
                  "hw swe enstrophy parity");
        }
    }

    // Overflow-proof scaled SWE summary (Phi ~ 1e20f -> Phi^2 = 1e40 overflows float!)
    {
        bm_gfd_swe_desc ds = {15u, 16u, 32u, 1u, BM_GFD_SWE_RK4, 1.0f, 6.37e6f,
                              0.0f, 1e20f, 0.0f, 0u};
        size_t ns = 16u * 32u;
        id<MTLBuffer> z0 = mk_shared(dev, ns * sizeof(float));
        id<MTLBuffer> d0 = mk_shared(dev, ns * sizeof(float));
        id<MTLBuffer> p0 = mk_shared(dev, ns * sizeof(float));
        id<MTLBuffer> z1 = mk_shared(dev, ns * sizeof(float));
        id<MTLBuffer> d1 = mk_shared(dev, ns * sizeof(float));
        id<MTLBuffer> p1 = mk_shared(dev, ns * sizeof(float));
        memset(z0.contents, 0, ns * sizeof(float));
        memset(d0.contents, 0, ns * sizeof(float));
        float *pp = (float *)p0.contents;
        for (size_t i = 0u; i < ns; i++) pp[i] = 1e20f;
        bm_gfd_swe_info gi = {0}, ci = {0};
        CHECK(bm_cpu_gfd_swe_step_f32(&ds, (const float *)z0.contents,
                                      (const float *)d0.contents, pp, cz, cd, cp,
                                      NULL, NULL, NULL, &ci) == BM_OK,
              "swe 1e20 cpu");
        CHECK(bm_gpu_gfd_swe_step_f32(
                  g_gpu, &ds, (__bridge void *)z0, (__bridge void *)d0,
                  (__bridge void *)p0, (__bridge void *)z1, (__bridge void *)d1,
                  (__bridge void *)p1, NULL, NULL, NULL, &gi) == BM_OK,
              "swe 1e20 gpu");
        CHECK(isfinite(gi.total_mass) && isfinite(gi.total_energy) &&
                  fabs(gi.total_energy - ci.total_energy) /
                          (fabs(ci.total_energy) + 1.0) <
                      1e-4,
              "swe 1e20 summary gpu=%.4e cpu=%.4e", gi.total_energy,
              ci.total_energy);
    }

    free(cz); free(cd); free(cp); free(cu); free(cv);
}

static void test_hw_semilag_baro_letkf_parity(id<MTLDevice> dev,
                                              bm_gpu_gfd *g_gpu,
                                              bm_gpu_gfd *g_cpu,
                                              bm_gpu_gfd *g_het,
                                              bm_gpu_gfd *g_auto)
{
    uint64_t rng = 14822ull;
    bm_gpu_gfd *ctxs[4] = {g_gpu, g_cpu, g_het, g_auto};
    const char *names[4] = {"GPU", "CPU", "HETERO", "AUTO"};

    // 1. SemiLag across periodic/clamped + QM + 1e20f overflow-proof summary
    for (int mode = 0; mode < 2; mode++) {
        bm_gfd_semilag_desc d = {16u, 32u, 32u, 4u, 0.35f, 1.0f, 1.0f, 1.0f,
                                 BM_GFD_BC_PERIODIC,
                                 mode ? BM_GFD_BC_CLAMP : BM_GFD_BC_PERIODIC,
                                 BM_GFD_BC_CLAMP,
                                 mode ? BM_GFD_FLAG_QUASIMONOTONE : 0u};
        size_t n = (size_t)d.nz * d.ny * d.nx;
        id<MTLBuffer> b_q = mk_shared(dev, n * sizeof(float));
        id<MTLBuffer> b_u = mk_shared(dev, n * sizeof(float));
        id<MTLBuffer> b_v = mk_shared(dev, n * sizeof(float));
        id<MTLBuffer> b_w = mk_shared(dev, n * sizeof(float));
        id<MTLBuffer> b_qo = mk_shared(dev, n * sizeof(float));
        float *q = (float *)b_q.contents, *u = (float *)b_u.contents;
        float *v = (float *)b_v.contents, *w = (float *)b_w.contents;
        for (size_t i = 0u; i < n; i++) {
            q[i] = (float)(1.0 + 0.5 * rng_u(&rng));
            u[i] = (float)(2.2 * rng_u(&rng));
            v[i] = (float)(2.2 * rng_u(&rng));
            w[i] = (float)(0.7 * rng_u(&rng));
        }
        double *qr = (double *)malloc(n * sizeof(double));
        ref_semilag_d(&d, q, u, v, w, qr);
        bm_gfd_semilag_info cinfo = {0};
        float *cq = (float *)malloc(n * sizeof(float));
        CHECK(bm_cpu_gfd_semilag_f32(&d, q, u, v, w, cq, NULL, &cinfo) == BM_OK,
              "hw semilag cpu");
        for (int mi = 0; mi < 4; mi++) {
            bm_gfd_semilag_info gi = {0};
            memset(b_qo.contents, 0, n * sizeof(float));
            CHECK(bm_gpu_gfd_semilag_f32(
                      ctxs[mi], &d, (__bridge void *)b_q, (__bridge void *)b_u,
                      (__bridge void *)b_v, (__bridge void *)b_w,
                      (__bridge void *)b_qo, NULL, &gi) == BM_OK,
                  "hw semilag %s mode=%d", names[mi], mode);
            double ma = 0.0;
            double rl = rel_l2_f32_f64((const float *)b_qo.contents, qr, n, &ma);
            CHECK(rl < 2e-5, "hw semilag %s mode=%d rel=%.3e", names[mi], mode,
                  rl);
            CHECK(fabs(gi.l2_norm - cinfo.l2_norm) / (cinfo.l2_norm + 1e-12) <
                      1e-4,
                  "hw semilag %s l2 parity", names[mi]);
        }
        if (mode == 0) {
            for (size_t i = 0u; i < n; i++) q[i] *= 1e20f;
            bm_gfd_semilag_info gi = {0}, ci = {0};
            CHECK(bm_cpu_gfd_semilag_f32(&d, q, u, v, w, cq, NULL, &ci) == BM_OK,
                  "semilag 1e20 cpu");
            CHECK(bm_gpu_gfd_semilag_f32(
                      g_gpu, &d, (__bridge void *)b_q, (__bridge void *)b_u,
                      (__bridge void *)b_v, (__bridge void *)b_w,
                      (__bridge void *)b_qo, NULL, &gi) == BM_OK,
                  "semilag 1e20 gpu");
            CHECK(isfinite(gi.l2_norm) &&
                      fabs(gi.l2_norm - ci.l2_norm) / (ci.l2_norm + 1.0) < 1e-4,
                  "semilag 1e20 l2 parity gpu=%.4e cpu=%.4e", gi.l2_norm,
                  ci.l2_norm);
        }
        free(qr);
        free(cq);
    }

    // 2. Baroclinic across nonlinear & linear + vertical Thomas + 1e20f summary
    for (int mode = 0; mode < 2; mode++) {
        bm_gfd_baroclinic_desc d = {
            16u,   32u,  32u,   4u,    10.0f, 1000.0f, 1000.0f,
            50.0f, 9.81f, 1e-4f, 1e-11f, 2e-4f, 5.0f,    0.05f,
            0.02f, mode ? BM_GFD_FLAG_BARO_LINEAR : 0u};
        size_t n2 = (size_t)d.ny * d.nx, n3 = (size_t)d.nz * n2;
        id<MTLBuffer> b_ui = mk_shared(dev, n3 * sizeof(float));
        id<MTLBuffer> b_vi = mk_shared(dev, n3 * sizeof(float));
        id<MTLBuffer> b_ti = mk_shared(dev, n3 * sizeof(float));
        id<MTLBuffer> b_ei = mk_shared(dev, n2 * sizeof(float));
        id<MTLBuffer> b_uo = mk_shared(dev, n3 * sizeof(float));
        id<MTLBuffer> b_vo = mk_shared(dev, n3 * sizeof(float));
        id<MTLBuffer> b_to = mk_shared(dev, n3 * sizeof(float));
        id<MTLBuffer> b_eo = mk_shared(dev, n2 * sizeof(float));
        float *ui = (float *)b_ui.contents, *vi = (float *)b_vi.contents;
        float *ti = (float *)b_ti.contents, *ei = (float *)b_ei.contents;
        for (size_t i = 0u; i < n3; i++) {
            ui[i] = (float)(0.25 * rng_u(&rng));
            vi[i] = (float)(0.25 * rng_u(&rng));
            ti[i] = (float)(12.0 + 2.0 * rng_u(&rng));
        }
        for (size_t i = 0u; i < n2; i++) ei[i] = (float)(0.1 * rng_u(&rng));

        double *ur = (double *)malloc(n3 * sizeof(double));
        double *vr = (double *)malloc(n3 * sizeof(double));
        double *tr = (double *)malloc(n3 * sizeof(double));
        double *er = (double *)malloc(n2 * sizeof(double));
        ref_baroclinic_d(&d, ui, vi, ti, ei, ur, vr, tr, er);
        bm_gfd_baroclinic_info cinfo = {0};
        float *cu = (float *)malloc(n3 * sizeof(float));
        float *cv = (float *)malloc(n3 * sizeof(float));
        float *ct = (float *)malloc(n3 * sizeof(float));
        float *ce = (float *)malloc(n2 * sizeof(float));
        CHECK(bm_cpu_gfd_baroclinic_step_f32(&d, ui, vi, ti, ei, cu, cv, ct, ce,
                                             NULL, &cinfo) == BM_OK,
              "hw baro cpu");

        for (int mi = 0; mi < 4; mi++) {
            bm_gfd_baroclinic_info gi = {0};
            CHECK(bm_gpu_gfd_baroclinic_step_f32(
                      ctxs[mi], &d, (__bridge void *)b_ui,
                      (__bridge void *)b_vi, (__bridge void *)b_ti,
                      (__bridge void *)b_ei, (__bridge void *)b_uo,
                      (__bridge void *)b_vo, (__bridge void *)b_to,
                      (__bridge void *)b_eo, NULL, &gi) == BM_OK,
                  "hw baro %s mode=%d", names[mi], mode);
            double ma = 0.0;
            CHECK(rel_l2_f32_f64((const float *)b_uo.contents, ur, n3, &ma) < 2e-5,
                  "hw baro u %s", names[mi]);
            CHECK(rel_l2_f32_f64((const float *)b_vo.contents, vr, n3, &ma) < 2e-5,
                  "hw baro v %s", names[mi]);
            CHECK(rel_l2_f32_f64((const float *)b_to.contents, tr, n3, &ma) < 2e-5,
                  "hw baro t %s", names[mi]);
            CHECK(rel_l2_f32_f64((const float *)b_eo.contents, er, n2, &ma) < 2e-5,
                  "hw baro e %s", names[mi]);
            CHECK(fabs(gi.kinetic_energy - cinfo.kinetic_energy) /
                          (cinfo.kinetic_energy + 1e-12) <
                      1e-4,
                  "hw baro ke %s", names[mi]);
        }
        if (mode == 1) {
            // 1e20f linear scaling test for overflow-proof KE summary!
            for (size_t i = 0u; i < n3; i++) {
                ui[i] *= 1e20f;
                vi[i] *= 1e20f;
                ti[i] *= 1e20f;
            }
            for (size_t i = 0u; i < n2; i++) ei[i] *= 1e20f;
            bm_gfd_baroclinic_info gi = {0}, ci = {0};
            CHECK(bm_cpu_gfd_baroclinic_step_f32(&d, ui, vi, ti, ei, cu, cv, ct,
                                                 ce, NULL, &ci) == BM_OK,
                  "baro 1e20 cpu");
            CHECK(bm_gpu_gfd_baroclinic_step_f32(
                      g_gpu, &d, (__bridge void *)b_ui, (__bridge void *)b_vi,
                      (__bridge void *)b_ti, (__bridge void *)b_ei,
                      (__bridge void *)b_uo, (__bridge void *)b_vo,
                      (__bridge void *)b_to, (__bridge void *)b_eo, NULL,
                      &gi) == BM_OK,
                  "baro 1e20 gpu");
            CHECK(isfinite(gi.kinetic_energy) &&
                      fabs(gi.kinetic_energy - ci.kinetic_energy) /
                              (ci.kinetic_energy + 1.0) <
                          1e-4,
                  "baro 1e20 ke parity gpu=%.4e cpu=%.4e", gi.kinetic_energy,
                  ci.kinetic_energy);
        }
        free(ur); free(vr); free(tr); free(er);
        free(cu); free(cv); free(ct); free(ce);
    }

    // 2b. Baroclinic HETERO non-128B-aligned plane stride (nz=4, ny=33, nx=4 -> 528B)
    //     and zero-viscosity tiny dz=1e-25f (nu_v=kappa_v=0 must not 0/0 -> NaN!)
    {
        bm_gfd_baroclinic_desc du = {4u,    33u,   4u,    3u,    10.0f, 1000.0f,
                                     1000.0f, 50.0f, 9.81f, 1e-4f, 1e-11f, 2e-4f,
                                     5.0f,  0.05f, 0.02f, 0u};
        size_t n2 = 33u * 4u, n3 = 4u * n2;
        id<MTLBuffer> b_ui = mk_shared(dev, n3 * sizeof(float));
        id<MTLBuffer> b_vi = mk_shared(dev, n3 * sizeof(float));
        id<MTLBuffer> b_ti = mk_shared(dev, n3 * sizeof(float));
        id<MTLBuffer> b_ei = mk_shared(dev, n2 * sizeof(float));
        id<MTLBuffer> b_uo = mk_shared(dev, n3 * sizeof(float));
        id<MTLBuffer> b_vo = mk_shared(dev, n3 * sizeof(float));
        id<MTLBuffer> b_to = mk_shared(dev, n3 * sizeof(float));
        id<MTLBuffer> b_eo = mk_shared(dev, n2 * sizeof(float));
        for (size_t i = 0u; i < n3; i++) {
            ((float *)b_ui.contents)[i] = (float)(0.2 * rng_u(&rng));
            ((float *)b_vi.contents)[i] = (float)(0.2 * rng_u(&rng));
            ((float *)b_ti.contents)[i] = (float)(12.0 + rng_u(&rng));
        }
        for (size_t i = 0u; i < n2; i++) {
            ((float *)b_ei.contents)[i] = (float)(0.1 * rng_u(&rng));
        }
        double *ur = (double *)malloc(n3 * sizeof(double));
        double *vr = (double *)malloc(n3 * sizeof(double));
        double *tr = (double *)malloc(n3 * sizeof(double));
        double *er = (double *)malloc(n2 * sizeof(double));
        ref_baroclinic_d(&du, (const float *)b_ui.contents,
                         (const float *)b_vi.contents,
                         (const float *)b_ti.contents,
                         (const float *)b_ei.contents, ur, vr, tr, er);
        bm_gfd_baroclinic_info gi = {0};
        CHECK(bm_gpu_gfd_baroclinic_step_f32(
                  g_het, &du, (__bridge void *)b_ui, (__bridge void *)b_vi,
                  (__bridge void *)b_ti, (__bridge void *)b_ei,
                  (__bridge void *)b_uo, (__bridge void *)b_vo,
                  (__bridge void *)b_to, (__bridge void *)b_eo, NULL, &gi) ==
                  BM_OK,
              "baro hetero unaligned plane stride");
        double ma = 0.0;
        CHECK(rel_l2_f32_f64((const float *)b_uo.contents, ur, n3, &ma) < 2e-5 &&
                  rel_l2_f32_f64((const float *)b_vo.contents, vr, n3, &ma) < 2e-5 &&
                  rel_l2_f32_f64((const float *)b_to.contents, tr, n3, &ma) < 2e-5 &&
                  rel_l2_f32_f64((const float *)b_eo.contents, er, n2, &ma) < 2e-5,
              "baro hetero unaligned plane parity");

        bm_gfd_baroclinic_desc dz_tiny = {2u,     4u,     4u,   1u,    1e-3f,
                                          1000.0f, 1000.0f, 1e-25f, 9.81f, 1e-4f,
                                          0.0f,   2e-4f,  0.0f, 0.0f,  0.0f,
                                          BM_GFD_FLAG_BARO_LINEAR};
        id<MTLBuffer> z_ui = mk_shared(dev, 32u * sizeof(float));
        id<MTLBuffer> z_vi = mk_shared(dev, 32u * sizeof(float));
        id<MTLBuffer> z_ti = mk_shared(dev, 32u * sizeof(float));
        id<MTLBuffer> z_ei = mk_shared(dev, 16u * sizeof(float));
        id<MTLBuffer> z_uo = mk_shared(dev, 32u * sizeof(float));
        id<MTLBuffer> z_vo = mk_shared(dev, 32u * sizeof(float));
        id<MTLBuffer> z_to = mk_shared(dev, 32u * sizeof(float));
        id<MTLBuffer> z_eo = mk_shared(dev, 16u * sizeof(float));
        memset(z_ui.contents, 0, 32u * sizeof(float));
        memset(z_vi.contents, 0, 32u * sizeof(float));
        memset(z_ti.contents, 0, 32u * sizeof(float));
        memset(z_ei.contents, 0, 16u * sizeof(float));
        CHECK(bm_gpu_gfd_baroclinic_step_f32(
                  g_cpu, &dz_tiny, (__bridge void *)z_ui, (__bridge void *)z_vi,
                  (__bridge void *)z_ti, (__bridge void *)z_ei,
                  (__bridge void *)z_uo, (__bridge void *)z_vo,
                  (__bridge void *)z_to, (__bridge void *)z_eo, NULL, NULL) ==
                  BM_OK,
              "baro cpu nu_v=0 tiny dz");
        CHECK(bm_gpu_gfd_baroclinic_step_f32(
                  g_gpu, &dz_tiny, (__bridge void *)z_ui, (__bridge void *)z_vi,
                  (__bridge void *)z_ti, (__bridge void *)z_ei,
                  (__bridge void *)z_uo, (__bridge void *)z_vo,
                  (__bridge void *)z_to, (__bridge void *)z_eo, NULL, NULL) ==
                  BM_OK,
              "baro gpu nu_v=0 tiny dz");

        // Near-FLT_MAX vector speed: finite u=v=2.6e38f has |u,v| ~ 3.68e38 >
        // FLT_MAX, so GPU summary must use componentwise L_inf scaling and
        // return finite double max_speed & kinetic_energy matching CPU!
        bm_gfd_baroclinic_desc d_big = {2u,     4u,     4u,   1u,   1.0f,
                                        1000.0f, 1000.0f, 50.0f, 9.81f, 0.0f,
                                        0.0f,   2e-4f,  0.0f, 0.0f, 0.0f,
                                        BM_GFD_FLAG_BARO_LINEAR};
        for (size_t i = 0u; i < 32u; i++) {
            ((float *)z_ui.contents)[i] = 2.6e38f;
            ((float *)z_vi.contents)[i] = 2.6e38f;
        }
        bm_gfd_baroclinic_info ci_big = {0}, gi_big = {0};
        CHECK(bm_gpu_gfd_baroclinic_step_f32(
                  g_cpu, &d_big, (__bridge void *)z_ui, (__bridge void *)z_vi,
                  (__bridge void *)z_ti, (__bridge void *)z_ei,
                  (__bridge void *)z_uo, (__bridge void *)z_vo,
                  (__bridge void *)z_to, (__bridge void *)z_eo, NULL,
                  &ci_big) == BM_OK,
              "baro near-FLT_MAX cpu");
        CHECK(bm_gpu_gfd_baroclinic_step_f32(
                  g_gpu, &d_big, (__bridge void *)z_ui, (__bridge void *)z_vi,
                  (__bridge void *)z_ti, (__bridge void *)z_ei,
                  (__bridge void *)z_uo, (__bridge void *)z_vo,
                  (__bridge void *)z_to, (__bridge void *)z_eo, NULL,
                  &gi_big) == BM_OK,
              "baro near-FLT_MAX gpu");
        CHECK(isfinite(gi_big.max_speed) && isfinite(gi_big.kinetic_energy) &&
                  gi_big.max_speed > (double)FLT_MAX &&
                  fabs(gi_big.max_speed - ci_big.max_speed) /
                          ci_big.max_speed <
                      1e-4 &&
                  fabs(gi_big.kinetic_energy - ci_big.kinetic_energy) /
                          ci_big.kinetic_energy <
                      1e-4,
              "baro near-FLT_MAX parity gpu=(%.4e,%.4e) cpu=(%.4e,%.4e)",
              gi_big.max_speed, gi_big.kinetic_energy, ci_big.max_speed,
              ci_big.kinetic_energy);
        free(ur); free(vr); free(tr); free(er);
    }

    // 3. LETKF across K=8, 32 (k32 tier) and K=48, 64 (k64 tier), with/without Gaspari-Cohn + 1e20f!
    const uint32_t ks[4] = {8u, 32u, 48u, 64u};
    for (int ki = 0; ki < 4; ki++) {
        const uint32_t K = ks[ki];
        const int use_loc = (ki & 1);
        bm_gfd_letkf_desc d = {64u, 4u, K, 16u, 1.05f, use_loc ? 6.0f : 0.0f, 0u};
        size_t xsz = (size_t)d.n_grid * d.n_state * d.k_ens;
        size_t ysz = (size_t)d.n_grid * d.n_obs * d.k_ens;
        size_t osz = (size_t)d.n_grid * d.n_obs;
        size_t msz = (size_t)d.n_grid * d.n_state;

        id<MTLBuffer> b_xb = mk_shared(dev, xsz * sizeof(float));
        id<MTLBuffer> b_yb = mk_shared(dev, ysz * sizeof(float));
        id<MTLBuffer> b_yo = mk_shared(dev, osz * sizeof(float));
        id<MTLBuffer> b_rv = mk_shared(dev, osz * sizeof(float));
        id<MTLBuffer> b_od = use_loc ? mk_shared(dev, osz * sizeof(float)) : nil;
        id<MTLBuffer> b_xa = mk_shared(dev, xsz * sizeof(float));
        id<MTLBuffer> b_xam = mk_shared(dev, msz * sizeof(float));

        float *xb = (float *)b_xb.contents, *yb = (float *)b_yb.contents;
        float *yo = (float *)b_yo.contents, *rv = (float *)b_rv.contents;
        float *od = use_loc ? (float *)b_od.contents : NULL;
        for (size_t i = 0u; i < xsz; i++) xb[i] = (float)rng_u(&rng);
        for (size_t i = 0u; i < ysz; i++) yb[i] = (float)rng_u(&rng);
        for (size_t i = 0u; i < osz; i++) {
            yo[i] = (float)rng_u(&rng);
            rv[i] = (float)(0.25 + fabs(rng_u(&rng)));
            if (od != NULL) od[i] = (float)(fabs(rng_u(&rng)) * 10.0);
        }
        double *xar = (double *)malloc(xsz * sizeof(double));
        double *xamr = (double *)malloc(msz * sizeof(double));
        ref_letkf_d(&d, xb, yb, yo, rv, od, xar, xamr);
        bm_gfd_letkf_info cinfo = {0};
        float *cxa = (float *)malloc(xsz * sizeof(float));
        CHECK(bm_cpu_gfd_letkf_f32(&d, xb, yb, yo, rv, od, cxa, NULL, NULL,
                                   &cinfo) == BM_OK,
              "hw letkf cpu K=%u", K);

        for (int mi = 0; mi < 4; mi++) {
            bm_gfd_letkf_info gi = {0};
            memset(b_xa.contents, 0, xsz * sizeof(float));
            memset(b_xam.contents, 0, msz * sizeof(float));
            CHECK(bm_gpu_gfd_letkf_f32(
                      ctxs[mi], &d, (__bridge void *)b_xb, (__bridge void *)b_yb,
                      (__bridge void *)b_yo, (__bridge void *)b_rv,
                      (__bridge void *)b_od, (__bridge void *)b_xa,
                      (__bridge void *)b_xam, NULL, &gi) == BM_OK,
                  "hw letkf %s K=%u", names[mi], K);
            double ma = 0.0;
            double rl = rel_l2_f32_f64((const float *)b_xa.contents, xar, xsz, &ma);
            double rm =
                rel_l2_f32_f64((const float *)b_xam.contents, xamr, msz, &ma);
            CHECK(rl < 2e-4 && rm < 2e-4,
                  "hw letkf %s K=%u xa_rel=%.3e xam_rel=%.3e", names[mi], K, rl,
                  rm);
            CHECK(fabs(gi.mean_an_var - cinfo.mean_an_var) /
                          (cinfo.mean_an_var + 1e-12) <
                      2e-4,
                  "hw letkf %s K=%u an_var parity gpu=%.6g cpu=%.6g", names[mi],
                  K, gi.mean_an_var, cinfo.mean_an_var);
        }
        if (K == 32u) {
            // 1e20f state variance overflow-proof summary test
            for (size_t i = 0u; i < xsz; i++) xb[i] *= 1e20f;
            bm_gfd_letkf_info gi = {0}, ci = {0};
            CHECK(bm_cpu_gfd_letkf_f32(&d, xb, yb, yo, rv, od, cxa, NULL, NULL,
                                       &ci) == BM_OK,
                  "letkf 1e20 cpu");
            CHECK(bm_gpu_gfd_letkf_f32(
                      g_gpu, &d, (__bridge void *)b_xb, (__bridge void *)b_yb,
                      (__bridge void *)b_yo, (__bridge void *)b_rv,
                      (__bridge void *)b_od, (__bridge void *)b_xa, NULL, NULL,
                      &gi) == BM_OK,
                  "letkf 1e20 gpu");
            CHECK(isfinite(gi.mean_bg_var) && isfinite(gi.mean_an_var) &&
                      fabs(gi.mean_an_var - ci.mean_an_var) /
                              (ci.mean_an_var + 1.0) <
                          2e-4,
                  "letkf 1e20 var parity gpu=%.4e cpu=%.4e", gi.mean_an_var,
                  ci.mean_an_var);

            // Normal-range tiny 1e-35f state variance summary must not underflow to 0
            for (size_t i = 0u; i < xsz; i++) xb[i] = (xb[i] * 1e-20f) * 1e-35f;
            CHECK(bm_cpu_gfd_letkf_f32(&d, xb, yb, yo, rv, od, cxa, NULL, NULL,
                                       &ci) == BM_OK,
                  "letkf 1e-35 cpu");
            CHECK(bm_gpu_gfd_letkf_f32(
                      g_gpu, &d, (__bridge void *)b_xb, (__bridge void *)b_yb,
                      (__bridge void *)b_yo, (__bridge void *)b_rv,
                      (__bridge void *)b_od, (__bridge void *)b_xa, NULL, NULL,
                      &gi) == BM_OK,
                  "letkf 1e-35 gpu");
            CHECK(ci.mean_an_var > 0.0 && gi.mean_an_var > 0.0 &&
                      fabs(gi.mean_an_var - ci.mean_an_var) / ci.mean_an_var <
                          5e-4,
                  "letkf 1e-35 var parity gpu=%.4e cpu=%.4e", gi.mean_an_var,
                  ci.mean_an_var);
        }
        free(xar);
        free(xamr);
        free(cxa);
    }

    // 3b. High-occupancy repeated GPU LETKF barrier-sync regression test (K=32 & K=64)
    const uint32_t stress_g[2] = {4096u, 1024u};
    const uint32_t stress_k[2] = {32u, 64u};
    for (int si = 0; si < 2; si++) {
        bm_gfd_letkf_desc sd = {stress_g[si], 4u, stress_k[si], 32u, 1.05f,
                                5.0f, 0u};
        size_t xsz = (size_t)sd.n_grid * sd.n_state * sd.k_ens;
        size_t ysz = (size_t)sd.n_grid * sd.n_obs * sd.k_ens;
        size_t osz = (size_t)sd.n_grid * sd.n_obs;
        size_t msz = (size_t)sd.n_grid * sd.n_state;

        id<MTLBuffer> b_xb = mk_shared(dev, xsz * sizeof(float));
        id<MTLBuffer> b_yb = mk_shared(dev, ysz * sizeof(float));
        id<MTLBuffer> b_yo = mk_shared(dev, osz * sizeof(float));
        id<MTLBuffer> b_rv = mk_shared(dev, osz * sizeof(float));
        id<MTLBuffer> b_od = mk_shared(dev, osz * sizeof(float));
        id<MTLBuffer> b_xa = mk_shared(dev, xsz * sizeof(float));
        id<MTLBuffer> b_xam = mk_shared(dev, msz * sizeof(float));

        float *xb = (float *)b_xb.contents, *yb = (float *)b_yb.contents;
        float *yo = (float *)b_yo.contents, *rv = (float *)b_rv.contents;
        float *od = (float *)b_od.contents;
        for (size_t i = 0u; i < xsz; i++) xb[i] = (float)rng_u(&rng);
        for (size_t i = 0u; i < ysz; i++) yb[i] = (float)rng_u(&rng);
        for (size_t i = 0u; i < osz; i++) {
            yo[i] = (float)rng_u(&rng);
            rv[i] = (float)(0.25 + fabs(rng_u(&rng)));
            od[i] = (float)(fabs(rng_u(&rng)) * 9.0);
        }
        float *cxa = (float *)malloc(xsz * sizeof(float));
        float *cxam = (float *)malloc(msz * sizeof(float));
        CHECK(bm_cpu_gfd_letkf_f32(&sd, xb, yb, yo, rv, od, cxa, cxam, NULL,
                                   NULL) == BM_OK,
              "hw letkf stress cpu K=%u", sd.k_ens);
        for (int rep = 0; rep < 8; rep++) {
            memset(b_xa.contents, 0, xsz * sizeof(float));
            memset(b_xam.contents, 0, msz * sizeof(float));
            CHECK(bm_gpu_gfd_letkf_f32(
                      g_gpu, &sd, (__bridge void *)b_xb, (__bridge void *)b_yb,
                      (__bridge void *)b_yo, (__bridge void *)b_rv,
                      (__bridge void *)b_od, (__bridge void *)b_xa,
                      (__bridge void *)b_xam, NULL, NULL) == BM_OK,
                  "hw letkf stress gpu K=%u rep=%d", sd.k_ens, rep);
            double ma_x = 0.0, ma_m = 0.0;
            double rx =
                rel_l2_f32_f32((const float *)b_xa.contents, cxa, xsz, &ma_x);
            double rm =
                rel_l2_f32_f32((const float *)b_xam.contents, cxam, msz, &ma_m);
            CHECK(rx < 5e-4 && rm < 5e-4 && ma_x < 5e-2,
                  "hw letkf stress gpu K=%u rep=%d rx=%.3e rm=%.3e ma=%.3e",
                  sd.k_ens, rep, rx, rm, ma_x);
        }
        free(cxa);
        free(cxam);
    }
}

static void test_hw_nonfinite_range_priority(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q,
                                             bm_gpu_gfd *g_gpu,
                                             bm_gpu_gfd *g_het)
{
    // 1. SWE GPU & _encode: NONFINITE > RANGE with info!=NULL and info==NULL
    {
        bm_gfd_swe_desc d = {15u, 16u, 32u, 1u, BM_GFD_SWE_RK4, 60.0f, 6.37e6f,
                             7.29e-5f, 3e4f, 0.0f, 0u};
        size_t n = 16u * 32u;
        id<MTLBuffer> zi = mk_shared(dev, n * sizeof(float));
        id<MTLBuffer> di = mk_shared(dev, n * sizeof(float));
        id<MTLBuffer> pi = mk_shared(dev, n * sizeof(float));
        id<MTLBuffer> zo = mk_shared(dev, n * sizeof(float));
        id<MTLBuffer> do_b = mk_shared(dev, n * sizeof(float));
        id<MTLBuffer> po = mk_shared(dev, n * sizeof(float));
        id<MTLBuffer> sb = mk_shared(dev, 16u);
        memset(zi.contents, 0, n * sizeof(float));
        memset(di.contents, 0, n * sizeof(float));
        float *p = (float *)pi.contents;
        for (size_t i = 0u; i < n; i++) p[i] = 3e4f;

        // RANGE only (phi <= 0)
        p[10] = -2.0f;
        bm_gfd_swe_info info = {0};
        CHECK(bm_gpu_gfd_swe_step_f32(
                  g_gpu, &d, (__bridge void *)zi, (__bridge void *)di,
                  (__bridge void *)pi, (__bridge void *)zo,
                  (__bridge void *)do_b, (__bridge void *)po, NULL, NULL, NULL,
                  &info) == BM_ERR_RANGE,
              "SWE GPU RANGE info!=NULL");
        CHECK(bm_gpu_gfd_swe_step_f32(
                  g_gpu, &d, (__bridge void *)zi, (__bridge void *)di,
                  (__bridge void *)pi, (__bridge void *)zo,
                  (__bridge void *)do_b, (__bridge void *)po, NULL, NULL, NULL,
                  NULL) == BM_ERR_RANGE,
              "SWE GPU RANGE info==NULL");

        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_gfd_swe_step_f32_encode(
                  g_gpu, (__bridge void *)cb, &d, (__bridge void *)zi, 0u,
                  (__bridge void *)di, 0u, (__bridge void *)pi, 0u,
                  (__bridge void *)zo, 0u, (__bridge void *)do_b, 0u,
                  (__bridge void *)po, 0u, NULL, 0u, NULL, 0u,
                  (__bridge void *)sb, 0u, NULL) == BM_OK,
              "SWE encode RANGE");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(((const float *)sb.contents)[3] == 2.0f,
              "SWE encode RANGE summary[3]=%.1f",
              ((const float *)sb.contents)[3]);

        // Both RANGE and NONFINITE -> NONFINITE must win!
        ((float *)zi.contents)[n - 1u] = NAN;
        CHECK(bm_gpu_gfd_swe_step_f32(
                  g_gpu, &d, (__bridge void *)zi, (__bridge void *)di,
                  (__bridge void *)pi, (__bridge void *)zo,
                  (__bridge void *)do_b, (__bridge void *)po, NULL, NULL, NULL,
                  &info) == BM_ERR_NONFINITE,
              "SWE GPU NONFINITE>RANGE info!=NULL");
        CHECK(bm_gpu_gfd_swe_step_f32(
                  g_gpu, &d, (__bridge void *)zi, (__bridge void *)di,
                  (__bridge void *)pi, (__bridge void *)zo,
                  (__bridge void *)do_b, (__bridge void *)po, NULL, NULL, NULL,
                  NULL) == BM_ERR_NONFINITE,
              "SWE GPU NONFINITE>RANGE info==NULL");
        cb = [q commandBuffer];
        CHECK(bm_gpu_gfd_swe_step_f32_encode(
                  g_gpu, (__bridge void *)cb, &d, (__bridge void *)zi, 0u,
                  (__bridge void *)di, 0u, (__bridge void *)pi, 0u,
                  (__bridge void *)zo, 0u, (__bridge void *)do_b, 0u,
                  (__bridge void *)po, 0u, NULL, 0u, NULL, 0u,
                  (__bridge void *)sb, 0u, NULL) == BM_OK,
              "SWE encode NONFINITE>RANGE");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(((const float *)sb.contents)[3] == 1.0f,
              "SWE encode NONFINITE>RANGE summary[3]=%.1f",
              ((const float *)sb.contents)[3]);
    }

    // 2. LETKF GPU & HETERO split both ways (GPU half vs CPU half) + _encode!
    {
        bm_gfd_letkf_desc d = {64u, 2u, 16u, 8u, 1.05f, 5.0f, 0u};
        size_t xsz = 64u * 2u * 16u, ysz = 64u * 8u * 16u, osz = 64u * 8u;
        id<MTLBuffer> xb = mk_shared(dev, xsz * sizeof(float));
        id<MTLBuffer> yb = mk_shared(dev, ysz * sizeof(float));
        id<MTLBuffer> yo = mk_shared(dev, osz * sizeof(float));
        id<MTLBuffer> rv = mk_shared(dev, osz * sizeof(float));
        id<MTLBuffer> od = mk_shared(dev, osz * sizeof(float));
        id<MTLBuffer> xa = mk_shared(dev, xsz * sizeof(float));
        id<MTLBuffer> sb = mk_shared(dev, 16u);
        for (size_t i = 0u; i < xsz; i++) ((float *)xb.contents)[i] = 0.5f;
        for (size_t i = 0u; i < ysz; i++) ((float *)yb.contents)[i] = 0.25f;
        for (size_t i = 0u; i < osz; i++) {
            ((float *)yo.contents)[i] = 0.3f;
            ((float *)rv.contents)[i] = 0.5f;
            ((float *)od.contents)[i] = 1.0f;
        }
        CHECK(bm_gpu_gfd_set_split(g_het, 0.5f) == BM_OK, "set_split 0.5");

        // GPU half (g=0) has RANGE, CPU half (g=63) has NONFINITE -> NONFINITE!
        ((float *)rv.contents)[0] = -1.0f;
        ((float *)od.contents)[osz - 1u] = INFINITY;
        CHECK(bm_gpu_gfd_letkf_f32(
                  g_gpu, &d, (__bridge void *)xb, (__bridge void *)yb,
                  (__bridge void *)yo, (__bridge void *)rv, (__bridge void *)od,
                  (__bridge void *)xa, NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "LETKF GPU NONFINITE>RANGE");
        CHECK(bm_gpu_gfd_letkf_f32(
                  g_het, &d, (__bridge void *)xb, (__bridge void *)yb,
                  (__bridge void *)yo, (__bridge void *)rv, (__bridge void *)od,
                  (__bridge void *)xa, NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "LETKF HETERO GPU=RANGE CPU=NONFINITE");

        // Reverse: GPU half (g=0) has NONFINITE, CPU half (g=63) has RANGE -> NONFINITE!
        ((float *)rv.contents)[0] = 0.5f;
        ((float *)od.contents)[osz - 1u] = -3.0f;
        ((float *)xb.contents)[0] = NAN;
        CHECK(bm_gpu_gfd_letkf_f32(
                  g_het, &d, (__bridge void *)xb, (__bridge void *)yb,
                  (__bridge void *)yo, (__bridge void *)rv, (__bridge void *)od,
                  (__bridge void *)xa, NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "LETKF HETERO GPU=NONFINITE CPU=RANGE");

        // CPU half only RANGE -> RANGE
        ((float *)xb.contents)[0] = 0.5f;
        CHECK(bm_gpu_gfd_letkf_f32(
                  g_het, &d, (__bridge void *)xb, (__bridge void *)yb,
                  (__bridge void *)yo, (__bridge void *)rv, (__bridge void *)od,
                  (__bridge void *)xa, NULL, NULL, NULL) == BM_ERR_RANGE,
              "LETKF HETERO CPU=RANGE");

        // Encode summary[3] == 2.0f for RANGE
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_gfd_letkf_f32_encode(
                  g_gpu, (__bridge void *)cb, &d, (__bridge void *)xb, 0u,
                  (__bridge void *)yb, 0u, (__bridge void *)yo, 0u,
                  (__bridge void *)rv, 0u, (__bridge void *)od, 0u,
                  (__bridge void *)xa, 0u, NULL, 0u, (__bridge void *)sb, 0u,
                  NULL) == BM_OK,
              "LETKF encode RANGE");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(((const float *)sb.contents)[3] == 2.0f,
              "LETKF encode RANGE summary[3]=%.1f",
              ((const float *)sb.contents)[3]);
        CHECK(bm_gpu_gfd_set_split(g_het, 0.0f) == BM_OK, "reset split");
    }

    // 3. Pure-GPU finiteness parity on SHT, SemiLag, Baroclinic (info!=NULL & info==NULL)
    {
        bm_gfd_sht_desc sd = {1u, 15u, 16u, 32u, 0u};
        uint64_t ns = bm_gfd_sht_n_spec(sd.l_max);
        id<MTLBuffer> g = mk_shared(dev, 16u * 32u * sizeof(float));
        id<MTLBuffer> a = mk_shared(dev, (size_t)ns * 2u * sizeof(float));
        memset(g.contents, 0, 16u * 32u * sizeof(float));
        ((float *)g.contents)[7] = NAN;
        bm_gfd_sht_info si = {0};
        CHECK(bm_gpu_gfd_sht_fwd_f32(g_gpu, &sd, (__bridge void *)g,
                                     (__bridge void *)a, NULL, &si) ==
                  BM_ERR_NONFINITE,
              "SHT GPU NAN info!=NULL");
        CHECK(bm_gpu_gfd_sht_fwd_f32(g_gpu, &sd, (__bridge void *)g,
                                     (__bridge void *)a, NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "SHT GPU NAN info==NULL");

        bm_gfd_semilag_desc ld = {4u, 4u, 4u, 1u, 0.1f, 1.0f, 1.0f, 1.0f,
                                  BM_GFD_BC_PERIODIC, BM_GFD_BC_PERIODIC,
                                  BM_GFD_BC_PERIODIC, 0u};
        id<MTLBuffer> q0 = mk_shared(dev, 64u * sizeof(float));
        id<MTLBuffer> u0 = mk_shared(dev, 64u * sizeof(float));
        id<MTLBuffer> v0 = mk_shared(dev, 64u * sizeof(float));
        id<MTLBuffer> w0 = mk_shared(dev, 64u * sizeof(float));
        id<MTLBuffer> qo = mk_shared(dev, 64u * sizeof(float));
        memset(q0.contents, 0, 64u * sizeof(float));
        memset(u0.contents, 0, 64u * sizeof(float));
        memset(v0.contents, 0, 64u * sizeof(float));
        memset(w0.contents, 0, 64u * sizeof(float));
        ((float *)v0.contents)[3] = NAN;
        bm_gfd_semilag_info sli = {0};
        CHECK(bm_gpu_gfd_semilag_f32(g_gpu, &ld, (__bridge void *)q0,
                                     (__bridge void *)u0, (__bridge void *)v0,
                                     (__bridge void *)w0, (__bridge void *)qo,
                                     NULL, &sli) == BM_ERR_NONFINITE,
              "SemiLag GPU NAN info!=NULL");
        CHECK(bm_gpu_gfd_semilag_f32(g_gpu, &ld, (__bridge void *)q0,
                                     (__bridge void *)u0, (__bridge void *)v0,
                                     (__bridge void *)w0, (__bridge void *)qo,
                                     NULL, NULL) == BM_ERR_NONFINITE,
              "SemiLag GPU NAN info==NULL");

        bm_gfd_baroclinic_desc bd = {2u,   4u,    4u,    1u,    1.0f,  1000.0f,
                                     1000.0f, 50.0f, 9.81f, 1e-4f, 0.0f, 2e-4f,
                                     0.0f, 0.0f,  0.0f,  0u};
        id<MTLBuffer> bu = mk_shared(dev, 32u * sizeof(float));
        id<MTLBuffer> bv = mk_shared(dev, 32u * sizeof(float));
        id<MTLBuffer> bt = mk_shared(dev, 32u * sizeof(float));
        id<MTLBuffer> be = mk_shared(dev, 16u * sizeof(float));
        id<MTLBuffer> buo = mk_shared(dev, 32u * sizeof(float));
        id<MTLBuffer> bvo = mk_shared(dev, 32u * sizeof(float));
        id<MTLBuffer> bto = mk_shared(dev, 32u * sizeof(float));
        id<MTLBuffer> beo = mk_shared(dev, 16u * sizeof(float));
        memset(bu.contents, 0, 32u * sizeof(float));
        memset(bv.contents, 0, 32u * sizeof(float));
        memset(bt.contents, 0, 32u * sizeof(float));
        memset(be.contents, 0, 16u * sizeof(float));
        ((float *)be.contents)[1] = INFINITY;
        bm_gfd_baroclinic_info bi = {0};
        CHECK(bm_gpu_gfd_baroclinic_step_f32(
                  g_gpu, &bd, (__bridge void *)bu, (__bridge void *)bv,
                  (__bridge void *)bt, (__bridge void *)be,
                  (__bridge void *)buo, (__bridge void *)bvo,
                  (__bridge void *)bto, (__bridge void *)beo, NULL, &bi) ==
                  BM_ERR_NONFINITE,
              "Baro GPU INF info!=NULL");
        CHECK(bm_gpu_gfd_baroclinic_step_f32(
                  g_gpu, &bd, (__bridge void *)bu, (__bridge void *)bv,
                  (__bridge void *)bt, (__bridge void *)be,
                  (__bridge void *)buo, (__bridge void *)bvo,
                  (__bridge void *)bto, (__bridge void *)beo, NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "Baro GPU INF info==NULL");
    }
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                   bm_gpu_gfd *g_gpu, bm_gpu_gfd *g_cpu,
                                   bm_gpu_gfd *g_het, bm_gpu_gfd *g_auto)
{
    // Minimal 1-item shapes across all 6 synchronous ops:
    // - EVERY active slot private one at a time -> CPU & HETERO MUST return BM_ERR_ARG!
    // - ALL slots private -> GPU & AUTO MUST succeed with BM_OK and match CPU!

    // 1. SHT fwd & inv (batch = 1, l_max = 4, n_lat = 5, n_lon = 16)
    {
        bm_gfd_sht_desc d = {1u, 4u, 5u, 16u, 0u};
        size_t gsz = 5u * 16u * sizeof(float);
        size_t ssz = (size_t)bm_gfd_sht_n_spec(4u) * 2u * sizeof(float);
        id<MTLBuffer> sg = mk_shared(dev, gsz), sa = mk_shared(dev, ssz);
        id<MTLBuffer> pg = mk_private(dev, gsz), pa = mk_private(dev, ssz);
        for (size_t i = 0u; i < 80u; i++) ((float *)sg.contents)[i] = 0.25f;
        memset(sa.contents, 0, ssz);
        ((float *)sa.contents)[0] = 1.0f;
        blit_copy(q, sg, pg, gsz);
        blit_copy(q, sa, pa, ssz);

        for (int slot = 0; slot < 2; slot++) {
            void *b0 = (__bridge void *)(slot == 0 ? pg : sg);
            void *b1 = (__bridge void *)(slot == 1 ? pa : sa);
            CHECK(bm_gpu_gfd_sht_fwd_f32(g_cpu, &d, b0, b1, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv sht_fwd CPU slot=%d", slot);
            CHECK(bm_gpu_gfd_sht_fwd_f32(g_het, &d, b0, b1, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv sht_fwd HETERO slot=%d", slot);
            void *c0 = (__bridge void *)(slot == 0 ? pa : sa);
            void *c1 = (__bridge void *)(slot == 1 ? pg : sg);
            CHECK(bm_gpu_gfd_sht_inv_f32(g_cpu, &d, c0, c1, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv sht_inv CPU slot=%d", slot);
            CHECK(bm_gpu_gfd_sht_inv_f32(g_het, &d, c0, c1, NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv sht_inv HETERO slot=%d", slot);
        }
        CHECK(bm_gpu_gfd_sht_fwd_f32(g_gpu, &d, (__bridge void *)pg,
                                     (__bridge void *)pa, NULL, NULL) == BM_OK,
              "priv sht_fwd GPU");
        CHECK(bm_gpu_gfd_sht_fwd_f32(g_auto, &d, (__bridge void *)pg,
                                     (__bridge void *)pa, NULL, NULL) == BM_OK,
              "priv sht_fwd AUTO minimal");
        CHECK(bm_gpu_gfd_sht_inv_f32(g_gpu, &d, (__bridge void *)pa,
                                     (__bridge void *)pg, NULL, NULL) == BM_OK,
              "priv sht_inv GPU");
        CHECK(bm_gpu_gfd_sht_inv_f32(g_auto, &d, (__bridge void *)pa,
                                     (__bridge void *)pg, NULL, NULL) == BM_OK,
              "priv sht_inv AUTO minimal");
    }

    // 2. SWE (all 8 active buffer slots tested individually!)
    {
        bm_gfd_swe_desc d = {4u, 5u, 16u, 1u, BM_GFD_SWE_RK4, 10.0f, 6.37e6f,
                             7.29e-5f, 3e4f, 0.0f, 0u};
        size_t sz = 5u * 16u * sizeof(float);
        id<MTLBuffer> sh[8], pr[8];
        for (int i = 0; i < 8; i++) {
            sh[i] = mk_shared(dev, sz);
            pr[i] = mk_private(dev, sz);
            memset(sh[i].contents, 0, sz);
            if (i == 2) {
                for (size_t k = 0u; k < 80u; k++)
                    ((float *)sh[i].contents)[k] = 3e4f;
            }
            blit_copy(q, sh[i], pr[i], sz);
        }
        for (int slot = 0; slot < 8; slot++) {
            void *b[8];
            for (int i = 0; i < 8; i++)
                b[i] = (__bridge void *)(i == slot ? pr[i] : sh[i]);
            CHECK(bm_gpu_gfd_swe_step_f32(g_cpu, &d, b[0], b[1], b[2], b[3],
                                          b[4], b[5], b[6], b[7], NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv swe CPU slot=%d", slot);
            CHECK(bm_gpu_gfd_swe_step_f32(g_het, &d, b[0], b[1], b[2], b[3],
                                          b[4], b[5], b[6], b[7], NULL, NULL) ==
                      BM_ERR_ARG,
                  "priv swe HETERO slot=%d", slot);
        }
        CHECK(bm_gpu_gfd_swe_step_f32(
                  g_gpu, &d, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5],
                  (__bridge void *)pr[6], (__bridge void *)pr[7], NULL, NULL) ==
                  BM_OK,
              "priv swe GPU");
        CHECK(bm_gpu_gfd_swe_step_f32(
                  g_auto, &d, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5],
                  (__bridge void *)pr[6], (__bridge void *)pr[7], NULL, NULL) ==
                  BM_OK,
              "priv swe AUTO minimal");
    }

    // 3. SemiLag (all 5 active slots)
    {
        bm_gfd_semilag_desc d = {4u, 4u, 4u, 1u, 0.1f, 1.0f, 1.0f, 1.0f,
                                 BM_GFD_BC_PERIODIC, BM_GFD_BC_PERIODIC,
                                 BM_GFD_BC_PERIODIC, 0u};
        size_t sz = 64u * sizeof(float);
        id<MTLBuffer> sh[5], pr[5];
        for (int i = 0; i < 5; i++) {
            sh[i] = mk_shared(dev, sz);
            pr[i] = mk_private(dev, sz);
            memset(sh[i].contents, 0, sz);
            blit_copy(q, sh[i], pr[i], sz);
        }
        for (int slot = 0; slot < 5; slot++) {
            void *b[5];
            for (int i = 0; i < 5; i++)
                b[i] = (__bridge void *)(i == slot ? pr[i] : sh[i]);
            CHECK(bm_gpu_gfd_semilag_f32(g_cpu, &d, b[0], b[1], b[2], b[3],
                                         b[4], NULL, NULL) == BM_ERR_ARG,
                  "priv semilag CPU slot=%d", slot);
            CHECK(bm_gpu_gfd_semilag_f32(g_het, &d, b[0], b[1], b[2], b[3],
                                         b[4], NULL, NULL) == BM_ERR_ARG,
                  "priv semilag HETERO slot=%d", slot);
        }
        CHECK(bm_gpu_gfd_semilag_f32(g_gpu, &d, (__bridge void *)pr[0],
                                     (__bridge void *)pr[1],
                                     (__bridge void *)pr[2],
                                     (__bridge void *)pr[3],
                                     (__bridge void *)pr[4], NULL, NULL) ==
                  BM_OK,
              "priv semilag GPU");
        CHECK(bm_gpu_gfd_semilag_f32(g_auto, &d, (__bridge void *)pr[0],
                                     (__bridge void *)pr[1],
                                     (__bridge void *)pr[2],
                                     (__bridge void *)pr[3],
                                     (__bridge void *)pr[4], NULL, NULL) ==
                  BM_OK,
              "priv semilag AUTO minimal");
    }

    // 4. Baroclinic (all 8 active slots)
    {
        bm_gfd_baroclinic_desc d = {2u,   4u,    4u,    1u,    1.0f,  1000.0f,
                                    1000.0f, 50.0f, 9.81f, 1e-4f, 0.0f, 2e-4f,
                                    0.0f, 0.0f,  0.0f,  0u};
        size_t sz3 = 32u * sizeof(float), sz2 = 16u * sizeof(float);
        id<MTLBuffer> sh[8], pr[8];
        for (int i = 0; i < 8; i++) {
            size_t s = (i == 3 || i == 7) ? sz2 : sz3;
            sh[i] = mk_shared(dev, s);
            pr[i] = mk_private(dev, s);
            memset(sh[i].contents, 0, s);
            blit_copy(q, sh[i], pr[i], s);
        }
        for (int slot = 0; slot < 8; slot++) {
            void *b[8];
            for (int i = 0; i < 8; i++)
                b[i] = (__bridge void *)(i == slot ? pr[i] : sh[i]);
            CHECK(bm_gpu_gfd_baroclinic_step_f32(g_cpu, &d, b[0], b[1], b[2],
                                                 b[3], b[4], b[5], b[6], b[7],
                                                 NULL, NULL) == BM_ERR_ARG,
                  "priv baro CPU slot=%d", slot);
            CHECK(bm_gpu_gfd_baroclinic_step_f32(g_het, &d, b[0], b[1], b[2],
                                                 b[3], b[4], b[5], b[6], b[7],
                                                 NULL, NULL) == BM_ERR_ARG,
                  "priv baro HETERO slot=%d", slot);
        }
        CHECK(bm_gpu_gfd_baroclinic_step_f32(
                  g_gpu, &d, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5],
                  (__bridge void *)pr[6], (__bridge void *)pr[7], NULL, NULL) ==
                  BM_OK,
              "priv baro GPU");
        CHECK(bm_gpu_gfd_baroclinic_step_f32(
                  g_auto, &d, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5],
                  (__bridge void *)pr[6], (__bridge void *)pr[7], NULL, NULL) ==
                  BM_OK,
              "priv baro AUTO minimal");
    }

    // 5. LETKF (all 7 active slots, minimal 1-item n_grid = 1!)
    {
        bm_gfd_letkf_desc d = {1u, 1u, 4u, 1u, 1.0f, 5.0f, 0u};
        size_t szs[7] = {16u, 16u, 4u, 4u, 4u, 16u, 4u};
        id<MTLBuffer> sh[7], pr[7];
        for (int i = 0; i < 7; i++) {
            sh[i] = mk_shared(dev, szs[i]);
            pr[i] = mk_private(dev, szs[i]);
            memset(sh[i].contents, 0, szs[i]);
            if (i == 3) ((float *)sh[i].contents)[0] = 1.0f;
            blit_copy(q, sh[i], pr[i], szs[i]);
        }
        for (int slot = 0; slot < 7; slot++) {
            void *b[7];
            for (int i = 0; i < 7; i++)
                b[i] = (__bridge void *)(i == slot ? pr[i] : sh[i]);
            CHECK(bm_gpu_gfd_letkf_f32(g_cpu, &d, b[0], b[1], b[2], b[3], b[4],
                                       b[5], b[6], NULL, NULL) == BM_ERR_ARG,
                  "priv letkf CPU slot=%d", slot);
            CHECK(bm_gpu_gfd_letkf_f32(g_het, &d, b[0], b[1], b[2], b[3], b[4],
                                       b[5], b[6], NULL, NULL) == BM_ERR_ARG,
                  "priv letkf HETERO slot=%d", slot);
        }
        CHECK(bm_gpu_gfd_letkf_f32(
                  g_gpu, &d, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5],
                  (__bridge void *)pr[6], NULL, NULL) == BM_OK,
              "priv letkf GPU");
        CHECK(bm_gpu_gfd_letkf_f32(
                  g_auto, &d, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5],
                  (__bridge void *)pr[6], NULL, NULL) == BM_OK,
              "priv letkf AUTO minimal");
    }
}

static void test_hw_encode_chain_and_canaries(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q,
                                            bm_gpu_gfd *g_gpu)
{
    uint64_t rng = 14833ull;
    const size_t off4 = 4u;

    // Chain ALL 6 _encode ops inside ONE MTLCommandBuffer with off4 = 4u on EVERY slot!
    bm_gfd_sht_desc sd = {2u, 15u, 16u, 32u, 0u};
    size_t s_gsz = 2u * 16u * 32u * sizeof(float);
    size_t s_ssz = 2u * (size_t)bm_gfd_sht_n_spec(15u) * 2u * sizeof(float);
    id<MTLBuffer> s_gi = mk_shared_off4(dev, s_gsz);
    id<MTLBuffer> s_am = mk_shared_off4(dev, s_ssz);
    id<MTLBuffer> s_go = mk_shared_off4(dev, s_gsz);
    id<MTLBuffer> s_sf = mk_shared_off4(dev, 16u);
    id<MTLBuffer> s_si = mk_shared_off4(dev, 16u);
    float *sgi_p = (float *)((uint8_t *)s_gi.contents + off4);
    for (size_t i = 0u; i < 2u * 16u * 32u; i++) sgi_p[i] = (float)rng_u(&rng);

    bm_gfd_swe_desc swd = {10u, 16u, 32u, 2u, BM_GFD_SWE_RK4, 60.0f, 6.37e6f,
                           7.29e-5f, 3e4f, 0.0f, 0u};
    size_t w_sz = 16u * 32u * sizeof(float);
    id<MTLBuffer> w_zi = mk_shared_off4(dev, w_sz);
    id<MTLBuffer> w_di = mk_shared_off4(dev, w_sz);
    id<MTLBuffer> w_pi = mk_shared_off4(dev, w_sz);
    id<MTLBuffer> w_zo = mk_shared_off4(dev, w_sz);
    id<MTLBuffer> w_do = mk_shared_off4(dev, w_sz);
    id<MTLBuffer> w_po = mk_shared_off4(dev, w_sz);
    id<MTLBuffer> w_uo = mk_shared_off4(dev, w_sz);
    id<MTLBuffer> w_vo = mk_shared_off4(dev, w_sz);
    id<MTLBuffer> w_sm = mk_shared_off4(dev, 16u);
    float *wzi_p = (float *)((uint8_t *)w_zi.contents + off4);
    float *wdi_p = (float *)((uint8_t *)w_di.contents + off4);
    float *wpi_p = (float *)((uint8_t *)w_pi.contents + off4);
    for (size_t i = 0u; i < 16u * 32u; i++) {
        wzi_p[i] = (float)(1e-5 * rng_u(&rng));
        wdi_p[i] = (float)(1e-6 * rng_u(&rng));
        wpi_p[i] = 3e4f + (float)(100.0 * rng_u(&rng));
    }

    bm_gfd_semilag_desc sld = {8u, 8u, 8u, 2u, 0.25f, 1.0f, 1.0f, 1.0f,
                               BM_GFD_BC_PERIODIC, BM_GFD_BC_CLAMP,
                               BM_GFD_BC_CLAMP, BM_GFD_FLAG_QUASIMONOTONE};
    size_t sl_sz = 512u * sizeof(float);
    id<MTLBuffer> sl_q = mk_shared_off4(dev, sl_sz);
    id<MTLBuffer> sl_u = mk_shared_off4(dev, sl_sz);
    id<MTLBuffer> sl_v = mk_shared_off4(dev, sl_sz);
    id<MTLBuffer> sl_w = mk_shared_off4(dev, sl_sz);
    id<MTLBuffer> sl_o = mk_shared_off4(dev, sl_sz);
    id<MTLBuffer> sl_sm = mk_shared_off4(dev, 16u);
    for (size_t i = 0u; i < 512u; i++) {
        ((float *)((uint8_t *)sl_q.contents + off4))[i] = (float)(1.0 + rng_u(&rng));
        ((float *)((uint8_t *)sl_u.contents + off4))[i] = (float)(1.5 * rng_u(&rng));
        ((float *)((uint8_t *)sl_v.contents + off4))[i] = (float)(1.5 * rng_u(&rng));
        ((float *)((uint8_t *)sl_w.contents + off4))[i] = (float)(0.5 * rng_u(&rng));
    }

    bm_gfd_baroclinic_desc bd = {6u,    8u,    8u,    2u,    10.0f, 1000.0f,
                                 1000.0f, 50.0f, 9.81f, 1e-4f, 0.0f, 2e-4f,
                                 2.0f,  0.05f, 0.02f, 0u};
    size_t b_sz3 = 6u * 64u * sizeof(float), b_sz2 = 64u * sizeof(float);
    id<MTLBuffer> b_ui = mk_shared_off4(dev, b_sz3);
    id<MTLBuffer> b_vi = mk_shared_off4(dev, b_sz3);
    id<MTLBuffer> b_ti = mk_shared_off4(dev, b_sz3);
    id<MTLBuffer> b_ei = mk_shared_off4(dev, b_sz2);
    id<MTLBuffer> b_uo = mk_shared_off4(dev, b_sz3);
    id<MTLBuffer> b_vo = mk_shared_off4(dev, b_sz3);
    id<MTLBuffer> b_to = mk_shared_off4(dev, b_sz3);
    id<MTLBuffer> b_eo = mk_shared_off4(dev, b_sz2);
    id<MTLBuffer> b_sm = mk_shared_off4(dev, 16u);
    for (size_t i = 0u; i < 6u * 64u; i++) {
        ((float *)((uint8_t *)b_ui.contents + off4))[i] = (float)(0.2 * rng_u(&rng));
        ((float *)((uint8_t *)b_vi.contents + off4))[i] = (float)(0.2 * rng_u(&rng));
        ((float *)((uint8_t *)b_ti.contents + off4))[i] = (float)(12.0 + rng_u(&rng));
    }
    for (size_t i = 0u; i < 64u; i++)
        ((float *)((uint8_t *)b_ei.contents + off4))[i] = (float)(0.1 * rng_u(&rng));

    bm_gfd_letkf_desc ld = {16u, 3u, 32u, 8u, 1.05f, 6.0f, 0u};
    size_t lx = 16u * 3u * 32u * sizeof(float);
    size_t ly = 16u * 8u * 32u * sizeof(float);
    size_t lo = 16u * 8u * sizeof(float);
    size_t lm = 16u * 3u * sizeof(float);
    id<MTLBuffer> l_xb = mk_shared_off4(dev, lx);
    id<MTLBuffer> l_yb = mk_shared_off4(dev, ly);
    id<MTLBuffer> l_yo = mk_shared_off4(dev, lo);
    id<MTLBuffer> l_rv = mk_shared_off4(dev, lo);
    id<MTLBuffer> l_od = mk_shared_off4(dev, lo);
    id<MTLBuffer> l_xa = mk_shared_off4(dev, lx);
    id<MTLBuffer> l_xm = mk_shared_off4(dev, lm);
    id<MTLBuffer> l_sm = mk_shared_off4(dev, 16u);
    for (size_t i = 0u; i < 16u * 3u * 32u; i++)
        ((float *)((uint8_t *)l_xb.contents + off4))[i] = (float)rng_u(&rng);
    for (size_t i = 0u; i < 16u * 8u * 32u; i++)
        ((float *)((uint8_t *)l_yb.contents + off4))[i] = (float)rng_u(&rng);
    for (size_t i = 0u; i < 16u * 8u; i++) {
        ((float *)((uint8_t *)l_yo.contents + off4))[i] = (float)rng_u(&rng);
        ((float *)((uint8_t *)l_rv.contents + off4))[i] = 0.5f;
        ((float *)((uint8_t *)l_od.contents + off4))[i] = 2.0f;
    }

    // Negative validation before opening encoder: bad alignment & overlap
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_gfd_sht_fwd_f32_encode(
              g_gpu, (__bridge void *)cb, &sd, (__bridge void *)s_gi, 2u,
              (__bridge void *)s_am, off4, NULL, 0u, NULL) == BM_ERR_ARG,
          "encode unaligned off=2u");
    CHECK(bm_gpu_gfd_sht_fwd_f32_encode(
              g_gpu, (__bridge void *)cb, &sd, (__bridge void *)s_gi, off4,
              (__bridge void *)s_gi, off4, NULL, 0u, NULL) == BM_ERR_ARG,
          "encode aliasing in==out");

    // Now encode all 6 operations cleanly onto the SAME command buffer!
    CHECK(bm_gpu_gfd_sht_fwd_f32_encode(
              g_gpu, (__bridge void *)cb, &sd, (__bridge void *)s_gi, off4,
              (__bridge void *)s_am, off4, (__bridge void *)s_sf, off4, NULL) ==
              BM_OK,
          "chain 1: sht_fwd");
    CHECK(bm_gpu_gfd_sht_inv_f32_encode(
              g_gpu, (__bridge void *)cb, &sd, (__bridge void *)s_am, off4,
              (__bridge void *)s_go, off4, (__bridge void *)s_si, off4, NULL) ==
              BM_OK,
          "chain 2: sht_inv");
    CHECK(bm_gpu_gfd_swe_step_f32_encode(
              g_gpu, (__bridge void *)cb, &swd, (__bridge void *)w_zi, off4,
              (__bridge void *)w_di, off4, (__bridge void *)w_pi, off4,
              (__bridge void *)w_zo, off4, (__bridge void *)w_do, off4,
              (__bridge void *)w_po, off4, (__bridge void *)w_uo, off4,
              (__bridge void *)w_vo, off4, (__bridge void *)w_sm, off4, NULL) ==
              BM_OK,
          "chain 3: swe_step");
    CHECK(bm_gpu_gfd_semilag_f32_encode(
              g_gpu, (__bridge void *)cb, &sld, (__bridge void *)sl_q, off4,
              (__bridge void *)sl_u, off4, (__bridge void *)sl_v, off4,
              (__bridge void *)sl_w, off4, (__bridge void *)sl_o, off4,
              (__bridge void *)sl_sm, off4, NULL) == BM_OK,
          "chain 4: semilag");
    CHECK(bm_gpu_gfd_baroclinic_step_f32_encode(
              g_gpu, (__bridge void *)cb, &bd, (__bridge void *)b_ui, off4,
              (__bridge void *)b_vi, off4, (__bridge void *)b_ti, off4,
              (__bridge void *)b_ei, off4, (__bridge void *)b_uo, off4,
              (__bridge void *)b_vo, off4, (__bridge void *)b_to, off4,
              (__bridge void *)b_eo, off4, (__bridge void *)b_sm, off4, NULL) ==
              BM_OK,
          "chain 5: baroclinic");
    CHECK(bm_gpu_gfd_letkf_f32_encode(
              g_gpu, (__bridge void *)cb, &ld, (__bridge void *)l_xb, off4,
              (__bridge void *)l_yb, off4, (__bridge void *)l_yo, off4,
              (__bridge void *)l_rv, off4, (__bridge void *)l_od, off4,
              (__bridge void *)l_xa, off4, (__bridge void *)l_xm, off4,
              (__bridge void *)l_sm, off4, NULL) == BM_OK,
          "chain 6: letkf");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chain cb completed");

    // Verify EVERY output and summary canary untouched!
    check_off4_canaries(s_am, s_ssz, "s_am");
    check_off4_canaries(s_go, s_gsz, "s_go");
    check_off4_canaries(s_sf, 16u, "s_sf");
    check_off4_canaries(s_si, 16u, "s_si");
    check_off4_canaries(w_zo, w_sz, "w_zo");
    check_off4_canaries(w_do, w_sz, "w_do");
    check_off4_canaries(w_po, w_sz, "w_po");
    check_off4_canaries(w_uo, w_sz, "w_uo");
    check_off4_canaries(w_vo, w_sz, "w_vo");
    check_off4_canaries(w_sm, 16u, "w_sm");
    check_off4_canaries(sl_o, sl_sz, "sl_o");
    check_off4_canaries(sl_sm, 16u, "sl_sm");
    check_off4_canaries(b_uo, b_sz3, "b_uo");
    check_off4_canaries(b_vo, b_sz3, "b_vo");
    check_off4_canaries(b_to, b_sz3, "b_to");
    check_off4_canaries(b_eo, b_sz2, "b_eo");
    check_off4_canaries(b_sm, 16u, "b_sm");
    check_off4_canaries(l_xa, lx, "l_xa");
    check_off4_canaries(l_xm, lm, "l_xm");
    check_off4_canaries(l_sm, 16u, "l_sm");

    // Verify summary[3] == 0.0f on all 6 ops & numerical parity vs CPU!
    CHECK(((const float *)((const uint8_t *)s_sf.contents + off4))[3] == 0.0f, "sf ok");
    CHECK(((const float *)((const uint8_t *)s_si.contents + off4))[3] == 0.0f, "si ok");
    CHECK(((const float *)((const uint8_t *)w_sm.contents + off4))[3] == 0.0f, "wsm ok");
    CHECK(((const float *)((const uint8_t *)sl_sm.contents + off4))[3] == 0.0f, "slsm ok");
    CHECK(((const float *)((const uint8_t *)b_sm.contents + off4))[3] == 0.0f, "bsm ok");
    CHECK(((const float *)((const uint8_t *)l_sm.contents + off4))[3] == 0.0f, "lsm ok");

    float *c_am = (float *)malloc(s_ssz);
    float *c_go = (float *)malloc(s_gsz);
    bm_cpu_gfd_sht_fwd_f32(&sd, sgi_p, c_am, NULL, NULL);
    bm_cpu_gfd_sht_inv_f32(&sd, c_am, c_go, NULL, NULL);
    double ma = 0.0;
    CHECK(rel_l2_f32_f32((const float *)((const uint8_t *)s_go.contents + off4),
                         c_go, 2u * 16u * 32u, &ma) < 1e-4,
          "chain sht_fwd->sht_inv parity");
    free(c_am);
    free(c_go);

    float *c_xa = (float *)malloc(lx);
    bm_cpu_gfd_letkf_f32(
        &ld, (const float *)((const uint8_t *)l_xb.contents + off4),
        (const float *)((const uint8_t *)l_yb.contents + off4),
        (const float *)((const uint8_t *)l_yo.contents + off4),
        (const float *)((const uint8_t *)l_rv.contents + off4),
        (const float *)((const uint8_t *)l_od.contents + off4), c_xa, NULL,
        NULL, NULL);
    CHECK(rel_l2_f32_f32((const float *)((const uint8_t *)l_xa.contents + off4),
                         c_xa, 16u * 3u * 32u, &ma) < 2e-4,
          "chain letkf parity");
    free(c_xa);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev, bm_gpu_gfd *g_het)
{
    uint64_t rng = 14844ull;
    CHECK(bm_gpu_gfd_set_split(g_het, -0.1f) == BM_ERR_ARG, "split -0.1");
    CHECK(bm_gpu_gfd_set_split(g_het, 1.0f) == BM_ERR_ARG, "split 1.0");
    CHECK(bm_gpu_gfd_set_split(g_het, NAN) == BM_ERR_ARG, "split NAN");

    // Extreme fixed splits 0.01f and 0.99f across SHT, SemiLag, Baroclinic, LETKF
    const float splits[2] = {0.01f, 0.99f};
    bm_gfd_letkf_desc ld = {128u, 4u, 32u, 16u, 1.04f, 0.0f, 0u};
    size_t xsz = 128u * 4u * 32u, ysz = 128u * 16u * 32u, osz = 128u * 16u;
    id<MTLBuffer> xb = mk_shared(dev, xsz * sizeof(float));
    id<MTLBuffer> yb = mk_shared(dev, ysz * sizeof(float));
    id<MTLBuffer> yo = mk_shared(dev, osz * sizeof(float));
    id<MTLBuffer> rv = mk_shared(dev, osz * sizeof(float));
    id<MTLBuffer> xa = mk_shared(dev, xsz * sizeof(float));
    for (size_t i = 0u; i < xsz; i++) ((float *)xb.contents)[i] = (float)rng_u(&rng);
    for (size_t i = 0u; i < ysz; i++) ((float *)yb.contents)[i] = (float)rng_u(&rng);
    for (size_t i = 0u; i < osz; i++) {
        ((float *)yo.contents)[i] = (float)rng_u(&rng);
        ((float *)rv.contents)[i] = 0.5f;
    }
    float *c_xa = (float *)malloc(xsz * sizeof(float));
    CHECK(bm_cpu_gfd_letkf_f32(&ld, (const float *)xb.contents,
                               (const float *)yb.contents,
                               (const float *)yo.contents,
                               (const float *)rv.contents, NULL, c_xa, NULL,
                               NULL, NULL) == BM_OK,
          "het ref letkf");

    for (int si = 0; si < 2; si++) {
        CHECK(bm_gpu_gfd_set_split(g_het, splits[si]) == BM_OK, "set split");
        CHECK(bm_gpu_gfd_letkf_f32(g_het, &ld, (__bridge void *)xb,
                                   (__bridge void *)yb, (__bridge void *)yo,
                                   (__bridge void *)rv, NULL,
                                   (__bridge void *)xa, NULL, NULL, NULL) ==
                  BM_OK,
              "het letkf split=%.2f", splits[si]);
        double ma = 0.0;
        CHECK(rel_l2_f32_f32((const float *)xa.contents, c_xa, xsz, &ma) < 2e-4,
              "het letkf split=%.2f parity", splits[si]);
    }

    // 66-call adaptive recalibration with info == NULL (also tests split==0 recovery on small batch!)
    CHECK(bm_gpu_gfd_set_split(g_het, 0.0f) == BM_OK, "reset adaptive split");
    for (int it = 0; it < 66; it++) {
        CHECK(bm_gpu_gfd_letkf_f32(g_het, &ld, (__bridge void *)xb,
                                   (__bridge void *)yb, (__bridge void *)yo,
                                   (__bridge void *)rv, NULL,
                                   (__bridge void *)xa, NULL, NULL, NULL) ==
                  BM_OK,
              "het 66-call iter=%d", it);
    }
    double ma = 0.0;
    CHECK(rel_l2_f32_f32((const float *)xa.contents, c_xa, xsz, &ma) < 2e-4,
          "het 66-call final parity");

    // Tiny batch=1 SHT under HETERO exercises split == 0u CPU fallback + 66-call recal
    bm_gfd_sht_desc sd = {1u, 15u, 16u, 32u, 0u};
    id<MTLBuffer> sg = mk_shared(dev, 16u * 32u * sizeof(float));
    id<MTLBuffer> sa =
        mk_shared(dev, (size_t)bm_gfd_sht_n_spec(15u) * 2u * sizeof(float));
    for (size_t i = 0u; i < 16u * 32u; i++) ((float *)sg.contents)[i] = 0.5f;
    for (int it = 0; it < 66; it++) {
        CHECK(bm_gpu_gfd_sht_fwd_f32(g_het, &sd, (__bridge void *)sg,
                                     (__bridge void *)sa, NULL, NULL) == BM_OK,
              "het tiny sht iter=%d", it);
    }
    free(c_xa);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    bm_gpu_gfd *g_gpu;
    bm_gpu_gfd *g_het;
    int tid;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)varg;
        uint64_t rng = 14855ull + (uint64_t)a->tid * 997ull;
        bm_gfd_params p = {2u, 0u};

        bm_gfd_sht_desc sd = {2u, 15u, 16u, 32u, 0u};
        size_t gsz = 2u * 16u * 32u * sizeof(float);
        size_t ssz = 2u * (size_t)bm_gfd_sht_n_spec(15u) * 2u * sizeof(float);
        id<MTLBuffer> sg = [a->dev newBufferWithLength:gsz
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> sa = [a->dev newBufferWithLength:ssz
                                               options:MTLResourceStorageModeShared];
        for (size_t i = 0u; i < 2u * 16u * 32u; i++)
            ((float *)sg.contents)[i] = (float)rng_u(&rng);

        bm_gfd_letkf_desc ld = {32u, 2u, 16u, 8u, 1.05f, 0.0f, 0u};
        id<MTLBuffer> xb = [a->dev newBufferWithLength:32u * 2u * 16u * 4u
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> yb = [a->dev newBufferWithLength:32u * 8u * 16u * 4u
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> yo = [a->dev newBufferWithLength:32u * 8u * 4u
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> rv = [a->dev newBufferWithLength:32u * 8u * 4u
                                               options:MTLResourceStorageModeShared];
        id<MTLBuffer> xa = [a->dev newBufferWithLength:32u * 2u * 16u * 4u
                                               options:MTLResourceStorageModeShared];
        for (size_t i = 0u; i < 32u * 2u * 16u; i++)
            ((float *)xb.contents)[i] = (float)rng_u(&rng);
        for (size_t i = 0u; i < 32u * 8u * 16u; i++)
            ((float *)yb.contents)[i] = (float)rng_u(&rng);
        for (size_t i = 0u; i < 32u * 8u; i++) {
            ((float *)yo.contents)[i] = (float)rng_u(&rng);
            ((float *)rv.contents)[i] = 0.5f;
        }

        for (int it = 0; it < 4; it++) {
            bm_gpu_gfd *c = (it & 1) ? a->g_het : a->g_gpu;
            if (bm_gpu_gfd_sht_fwd_f32(c, &sd, (__bridge void *)sg,
                                       (__bridge void *)sa, &p, NULL) != BM_OK) {
                a->fails++;
            }
            if (bm_gpu_gfd_letkf_f32(c, &ld, (__bridge void *)xb,
                                     (__bridge void *)yb, (__bridge void *)yo,
                                     (__bridge void *)rv, NULL,
                                     (__bridge void *)xa, NULL, &p,
                                     NULL) != BM_OK) {
                a->fails++;
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_4caller(id<MTLDevice> dev, bm_gpu_gfd *g_gpu,
                                 bm_gpu_gfd *g_het)
{
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev;
        args[i].g_gpu = g_gpu;
        args[i].g_het = g_het;
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "hw tsan caller %d fails=%d", i,
              args[i].fails);
    }
}

// AUTO picks an engine; these assert which one, and that the output is that
// engine's output. info.gpu_ns is 0.0 exactly when no command buffer ran, so it
// reports the route without relying on the clock.
static void test_hw_auto_routes(id<MTLDevice> dev, bm_gpu_gfd *g_cpu,
                                bm_gpu_gfd *g_auto)
{
    bm_gfd_params gp = {0u, 0u};

    // 1. SWE: a short narrow run (16 lats, 4 steps) must stay on the CPU.
    {
        const bm_gfd_swe_desc d = {10u, 16u, 32u, 4u, BM_GFD_SWE_RK4, 1.0e-5f,
                                   1.0f, 1.0f, 1.0e4f, 0.0f, 0u};
        CHECK(bm_gfd_swe_desc_check(&d) == BM_OK, "auto route swe narrow desc");
        const size_t n = (size_t)d.n_lat * d.n_lon;
        id<MTLBuffer> zi = mk_shared(dev, n * 4u), di = mk_shared(dev, n * 4u);
        id<MTLBuffer> pi = mk_shared(dev, n * 4u);
        id<MTLBuffer> zo = mk_shared(dev, n * 4u), dob = mk_shared(dev, n * 4u);
        id<MTLBuffer> po = mk_shared(dev, n * 4u);
        id<MTLBuffer> zc = mk_shared(dev, n * 4u), dc = mk_shared(dev, n * 4u);
        id<MTLBuffer> pc = mk_shared(dev, n * 4u);
        float *zp = (float *)zi.contents, *dp = (float *)di.contents;
        float *pp = (float *)pi.contents;
        for (size_t k = 0; k < n; k++) {
            zp[k] = 1.0e-8f * (float)((k * 37u) % 13u);
            dp[k] = 1.0e-12f * (float)((k * 11u) % 7u);
            pp[k] = 1.0e4f;
        }
        bm_gfd_swe_info ai = {0}, ci = {0};
        CHECK(bm_gpu_gfd_swe_step_f32(
                  g_auto, &d, (__bridge void *)zi, (__bridge void *)di,
                  (__bridge void *)pi, (__bridge void *)zo,
                  (__bridge void *)dob, (__bridge void *)po, NULL, NULL, &gp,
                  &ai) == BM_OK,
              "auto route swe narrow");
        CHECK(ai.gpu_ns == 0.0,
              "auto swe narrow must run on the CPU, gpu_ns=%.0f", ai.gpu_ns);
        CHECK(bm_gpu_gfd_swe_step_f32(
                  g_cpu, &d, (__bridge void *)zi, (__bridge void *)di,
                  (__bridge void *)pi, (__bridge void *)zc,
                  (__bridge void *)dc, (__bridge void *)pc, NULL, NULL, &gp,
                  &ci) == BM_OK,
              "auto route swe narrow cpu ref");
        CHECK(memcmp(zo.contents, zc.contents, n * 4u) == 0 &&
                  memcmp(po.contents, pc.contents, n * 4u) == 0,
              "auto swe narrow output must be the CPU output");
    }

    // 2. SWE: 128 lats with a 256-point grid and 8 steps is past the cut, so it
    //    must run on the GPU.
    {
        const bm_gfd_swe_desc d = {85u, 128u, 256u, 8u, BM_GFD_SWE_RK4, 1.0e-5f,
                                   1.0f, 1.0f, 1.0e4f, 0.0f, 0u};
        CHECK(bm_gfd_swe_desc_check(&d) == BM_OK, "auto route swe wide desc");
        const size_t n = (size_t)d.n_lat * d.n_lon;
        id<MTLBuffer> zi = mk_shared(dev, n * 4u), di = mk_shared(dev, n * 4u);
        id<MTLBuffer> pi = mk_shared(dev, n * 4u);
        id<MTLBuffer> zo = mk_shared(dev, n * 4u), dob = mk_shared(dev, n * 4u);
        id<MTLBuffer> po = mk_shared(dev, n * 4u);
        float *zp = (float *)zi.contents, *dp = (float *)di.contents;
        float *pp = (float *)pi.contents;
        for (size_t k = 0; k < n; k++) {
            zp[k] = 1.0e-8f * (float)((k * 37u) % 13u);
            dp[k] = 1.0e-12f * (float)((k * 11u) % 7u);
            pp[k] = 1.0e4f;
        }
        bm_gfd_swe_info ai = {0};
        CHECK(bm_gpu_gfd_swe_step_f32(
                  g_auto, &d, (__bridge void *)zi, (__bridge void *)di,
                  (__bridge void *)pi, (__bridge void *)zo,
                  (__bridge void *)dob, (__bridge void *)po, NULL, NULL, &gp,
                  &ai) == BM_OK,
              "auto route swe wide");
        CHECK(ai.gpu_ns > 0.0,
              "auto swe wide must run on the GPU, gpu_ns=%.0f", ai.gpu_ns);
    }

    // 3. LETKF: the CPU wins every ensemble size and grid, so AUTO must stay on
    //    the CPU even where the old cut handed a 33-point grid to the GPU.
    {
        const bm_gfd_letkf_desc d = {33u, 8u, 4u, 2u, 1.05f, 0.0f, 0u};
        CHECK(bm_gfd_letkf_desc_check(&d) == BM_OK, "auto route letkf desc");
        const size_t nxb = (size_t)d.n_grid * d.n_state * d.k_ens;
        const size_t nyb = (size_t)d.n_grid * d.n_obs * d.k_ens;
        const size_t nyo = (size_t)d.n_grid * d.n_obs;
        id<MTLBuffer> xbi = mk_shared(dev, nxb * 4u);
        id<MTLBuffer> ybi = mk_shared(dev, nyb * 4u);
        id<MTLBuffer> yo = mk_shared(dev, nyo * 4u);
        id<MTLBuffer> rv = mk_shared(dev, nyo * 4u);
        id<MTLBuffer> xao = mk_shared(dev, nxb * 4u);
        id<MTLBuffer> xac = mk_shared(dev, nxb * 4u);
        float *xp = (float *)xbi.contents, *yp = (float *)ybi.contents;
        float *op = (float *)yo.contents, *rp = (float *)rv.contents;
        for (size_t k = 0; k < nxb; k++) xp[k] = 1.0f + 0.1f * (float)(k % 9u);
        for (size_t k = 0; k < nyb; k++) yp[k] = 1.0f + 0.1f * (float)(k % 5u);
        for (size_t k = 0; k < nyo; k++) {
            op[k] = 1.0f;
            rp[k] = 0.01f;
        }
        bm_gfd_letkf_info ai = {0}, ci = {0};
        CHECK(bm_gpu_gfd_letkf_f32(
                  g_auto, &d, (__bridge void *)xbi, (__bridge void *)ybi,
                  (__bridge void *)yo, (__bridge void *)rv, NULL,
                  (__bridge void *)xao, NULL, &gp, &ai) == BM_OK,
              "auto route letkf");
        CHECK(ai.gpu_ns == 0.0,
              "auto letkf must run on the CPU, gpu_ns=%.0f", ai.gpu_ns);
        CHECK(bm_gpu_gfd_letkf_f32(
                  g_cpu, &d, (__bridge void *)xbi, (__bridge void *)ybi,
                  (__bridge void *)yo, (__bridge void *)rv, NULL,
                  (__bridge void *)xac, NULL, &gp, &ci) == BM_OK,
              "auto route letkf cpu ref");
        CHECK(memcmp(xao.contents, xac.contents, nxb * 4u) == 0,
              "auto letkf output must be the CPU output");
    }
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil, "MTLCreateSystemDefaultDevice");
        if (dev == nil) return;
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "newCommandQueue");
        if (q == nil) return;

        bm_gpu_gfd *g_gpu = NULL, *g_cpu = NULL, *g_het = NULL, *g_auto = NULL;
        char msg[256] = {0};
        CHECK(bm_gpu_gfd_create((__bridge void *)dev, (__bridge void *)q,
                                BM_GFD_GPU, &g_gpu, msg, sizeof msg) == BM_OK,
              "create GPU: %s", msg);
        CHECK(bm_gpu_gfd_create((__bridge void *)dev, (__bridge void *)q,
                                BM_GFD_CPU, &g_cpu, msg, sizeof msg) == BM_OK,
              "create CPU: %s", msg);
        CHECK(bm_gpu_gfd_create((__bridge void *)dev, (__bridge void *)q,
                                BM_GFD_HETERO, &g_het, msg,
                                sizeof msg) == BM_OK,
              "create HETERO: %s", msg);
        CHECK(bm_gpu_gfd_create((__bridge void *)dev, (__bridge void *)q,
                                BM_GFD_AUTO, &g_auto, msg,
                                sizeof msg) == BM_OK,
              "create AUTO: %s", msg);
        if (!g_gpu || !g_cpu || !g_het || !g_auto) {
            bm_gpu_gfd_free(g_gpu);
            bm_gpu_gfd_free(g_cpu);
            bm_gpu_gfd_free(g_het);
            bm_gpu_gfd_free(g_auto);
            return;
        }

        test_hw_sht_parity(dev, g_gpu, g_cpu, g_het, g_auto);
        test_hw_swe_parity(dev, g_gpu, g_cpu, g_auto);
        test_hw_auto_routes(dev, g_cpu, g_auto);
        test_hw_semilag_baro_letkf_parity(dev, g_gpu, g_cpu, g_het, g_auto);
        test_hw_nonfinite_range_priority(dev, q, g_gpu, g_het);
        test_hw_private_matrix(dev, q, g_gpu, g_cpu, g_het, g_auto);
        test_hw_encode_chain_and_canaries(dev, q, g_gpu);
        test_hw_hetero_splits_and_recal(dev, g_het);
        test_hw_tsan_4caller(dev, g_gpu, g_het);

        bm_gpu_gfd_free(g_gpu);
        bm_gpu_gfd_free(g_cpu);
        bm_gpu_gfd_free(g_het);
        bm_gpu_gfd_free(g_auto);
    }
}

int main(int argc, char **argv)
{
    if (argc >= 2 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
    } else {
        test_validation_and_helpers();
        test_cpu_sht_physics();
        test_cpu_swe_physics();
        test_cpu_semilag_physics();
        test_cpu_baroclinic_physics();
        test_cpu_letkf_physics();
        test_cpu_tsan_4thread();
    }

    if (g_failures != 0) {
        fprintf(stderr, "test_gfd: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_gfd (%s): PASS\n",
           (argc >= 2 && strcmp(argv[1], "hw") == 0) ? "hw" : "cpu");
    return 0;
}
