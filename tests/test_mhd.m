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

#include <baremetal/mhd.h>

#define TPI 3.14159265358979323846

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t g_rng = 0x9E3779B97F4A7C15ull;

static double urand(void)
{
    g_rng ^= g_rng << 13;
    g_rng ^= g_rng >> 7;
    g_rng ^= g_rng << 17;
    return (double)(g_rng >> 11) * (1.0 / 9007199254740992.0);
}

static double rel_l2_f(const float *a, const double *ref, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)a[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static double rel_l2_ff(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

// ---------------------------------------------------------------------------
// Independent double-precision reference: Toro-form HLLC, Miyoshi-Kusano HLLD,
// WENO5-Z / MUSCL on polynomial stencil forms, SSPRK3 with Gardiner-Stone CT.
// ---------------------------------------------------------------------------

typedef struct dprim {
    double r, vn, vt1, vt2, p, bn, bt1, bt2;
} dprim;

// Flux order: rho, m_n, m_t1, m_t2, E, B_n (always 0), B_t1, B_t2.
typedef struct dflux {
    double f[8];
} dflux;

static double d_fast(double g, double p, double r, double bn, double b2)
{
    const double a = (g * p + b2) / r;
    const double disc = a * a - 4.0 * g * p * bn * bn / (r * r);
    return sqrt(0.5 * (a + sqrt(fmax(disc, 0.0))));
}

static double d_energy(const dprim *s, double g, int mhd)
{
    double e = s->p / (g - 1.0) +
               0.5 * s->r * (s->vn * s->vn + s->vt1 * s->vt1 + s->vt2 * s->vt2);
    if (mhd) e += 0.5 * (s->bn * s->bn + s->bt1 * s->bt1 + s->bt2 * s->bt2);
    return e;
}

static void d_cons(const dprim *s, double g, int mhd, double *u)
{
    u[0] = s->r;
    u[1] = s->r * s->vn;
    u[2] = s->r * s->vt1;
    u[3] = s->r * s->vt2;
    u[4] = d_energy(s, g, mhd);
    u[5] = s->bn;
    u[6] = s->bt1;
    u[7] = s->bt2;
}

static void d_phys(const dprim *s, double g, int mhd, dflux *f)
{
    const double e = d_energy(s, g, mhd);
    const double b2 = mhd ? s->bn * s->bn + s->bt1 * s->bt1 + s->bt2 * s->bt2 : 0.0;
    const double pt = s->p + 0.5 * b2;
    const double vb = mhd ? s->vn * s->bn + s->vt1 * s->bt1 + s->vt2 * s->bt2 : 0.0;
    const double bn = mhd ? s->bn : 0.0;
    f->f[0] = s->r * s->vn;
    f->f[1] = s->r * s->vn * s->vn + pt - bn * bn;
    f->f[2] = s->r * s->vn * s->vt1 - bn * s->bt1 * (mhd ? 1.0 : 0.0);
    f->f[3] = s->r * s->vn * s->vt2 - bn * s->bt2 * (mhd ? 1.0 : 0.0);
    f->f[4] = (e + pt) * s->vn - bn * vb;
    f->f[5] = 0.0;
    f->f[6] = mhd ? s->bt1 * s->vn - bn * s->vt1 : 0.0;
    f->f[7] = mhd ? s->bt2 * s->vn - bn * s->vt2 : 0.0;
}

static dflux d_hllc(const dprim *L, const dprim *R, double g, int ws,
                    double *smax)
{
    const double eL = d_energy(L, g, 0), eR = d_energy(R, g, 0);
    const double cL = sqrt(g * L->p / L->r), cR = sqrt(g * R->p / R->r);
    double SL, SR;
    if (ws == BM_MHD_WAVE_DAVIS) {
        SL = fmin(L->vn - cL, R->vn - cR);
        SR = fmax(L->vn + cL, R->vn + cR);
    } else {
        const double wl = sqrt(L->r), wr = sqrt(R->r);
        const double un = (wl * L->vn + wr * R->vn) / (wl + wr);
        const double u1 = (wl * L->vt1 + wr * R->vt1) / (wl + wr);
        const double u2 = (wl * L->vt2 + wr * R->vt2) / (wl + wr);
        const double h = (wl * (eL + L->p) / L->r + wr * (eR + R->p) / R->r) /
                         (wl + wr);
        const double c =
            sqrt(fmax((g - 1.0) * (h - 0.5 * (un * un + u1 * u1 + u2 * u2)), 0.0));
        SL = fmin(L->vn - cL, un - c);
        SR = fmax(R->vn + cR, un + c);
    }
    *smax = fmax(fabs(SL), fabs(SR));
    dflux fl, fr;
    d_phys(L, g, 0, &fl);
    d_phys(R, g, 0, &fr);
    if (SL >= 0.0) return fl;
    if (SR <= 0.0) return fr;
    const double Ss = (R->p - L->p + L->r * L->vn * (SL - L->vn) -
                       R->r * R->vn * (SR - R->vn)) /
                      (L->r * (SL - L->vn) - R->r * (SR - R->vn));
    const dprim *K = Ss >= 0.0 ? L : R;
    const double S = Ss >= 0.0 ? SL : SR;
    const double eK = Ss >= 0.0 ? eL : eR;
    dflux f = Ss >= 0.0 ? fl : fr;
    const double fac = K->r * (S - K->vn) / (S - Ss);
    double uk[8], us[8];
    d_cons(K, g, 0, uk);
    us[0] = fac;
    us[1] = fac * Ss;
    us[2] = fac * K->vt1;
    us[3] = fac * K->vt2;
    us[4] = fac * (eK / K->r + (Ss - K->vn) * (Ss + K->p / (K->r * (S - K->vn))));
    for (int v = 0; v < 5; v++) f.f[v] += S * (us[v] - uk[v]);
    return f;
}

typedef struct dstar {
    double r, vt1, vt2, bt1, bt2, e;
} dstar;

static dstar d_star(const dprim *s, double g, double S, double SM, double pts)
{
    dstar o;
    const double e = d_energy(s, g, 1);
    const double pt =
        s->p + 0.5 * (s->bn * s->bn + s->bt1 * s->bt1 + s->bt2 * s->bt2);
    const double bx = s->bn;
    o.r = s->r * (S - s->vn) / (S - SM);
    const double den = s->r * (S - s->vn) * (S - SM) - bx * bx;
    const double mag = fabs(s->r * (S - s->vn) * (S - SM)) + bx * bx;
    if (fabs(den) <= 1e-6 * mag) {
        o.vt1 = s->vt1;
        o.vt2 = s->vt2;
        o.bt1 = s->bt1;
        o.bt2 = s->bt2;
    } else {
        o.vt1 = s->vt1 - bx * s->bt1 * (SM - s->vn) / den;
        o.vt2 = s->vt2 - bx * s->bt2 * (SM - s->vn) / den;
        const double fb = (s->r * (S - s->vn) * (S - s->vn) - bx * bx) / den;
        o.bt1 = s->bt1 * fb;
        o.bt2 = s->bt2 * fb;
    }
    const double vb = s->vn * bx + s->vt1 * s->bt1 + s->vt2 * s->bt2;
    const double vbs = SM * bx + o.vt1 * o.bt1 + o.vt2 * o.bt2;
    o.e = ((S - s->vn) * e - pt * s->vn + pts * SM + bx * (vb - vbs)) / (S - SM);
    return o;
}

static void d_star_cons(const dstar *s, double SM, double bn, double *u)
{
    u[0] = s->r;
    u[1] = s->r * SM;
    u[2] = s->r * s->vt1;
    u[3] = s->r * s->vt2;
    u[4] = s->e;
    u[5] = bn;
    u[6] = s->bt1;
    u[7] = s->bt2;
}

static dflux d_hlld(const dprim *L, const dprim *R, double g, int ws,
                    double *smax)
{
    const double bx = L->bn;
    const double b2L = bx * bx + L->bt1 * L->bt1 + L->bt2 * L->bt2;
    const double b2R = bx * bx + R->bt1 * R->bt1 + R->bt2 * R->bt2;
    const double cfL = d_fast(g, L->p, L->r, bx, b2L);
    const double cfR = d_fast(g, R->p, R->r, bx, b2R);
    double SL, SR;
    if (ws == BM_MHD_WAVE_DAVIS) {
        SL = fmin(L->vn - cfL, R->vn - cfR);
        SR = fmax(L->vn + cfL, R->vn + cfR);
    } else {
        SL = fmin(L->vn, R->vn) - fmax(cfL, cfR);
        SR = fmax(L->vn, R->vn) + fmax(cfL, cfR);
    }
    *smax = fmax(fabs(SL), fabs(SR));
    dflux fl, fr;
    d_phys(L, g, 1, &fl);
    d_phys(R, g, 1, &fr);
    if (SL >= 0.0) return fl;
    if (SR <= 0.0) return fr;
    const double ptL = L->p + 0.5 * b2L, ptR = R->p + 0.5 * b2R;
    const double qL = (SL - L->vn) * L->r, qR = (SR - R->vn) * R->r;
    const double SM = (qR * R->vn - qL * L->vn - ptR + ptL) / (qR - qL);
    const double pts = (qR * ptL - qL * ptR + qL * qR * (R->vn - L->vn)) / (qR - qL);
    const dstar sL = d_star(L, g, SL, SM, pts);
    const dstar sR = d_star(R, g, SR, SM, pts);
    double uL[8], uR[8], usL[8], usR[8];
    d_cons(L, g, 1, uL);
    d_cons(R, g, 1, uR);
    d_star_cons(&sL, SM, bx, usL);
    d_star_cons(&sR, SM, bx, usR);
    const double SLs = SM - fabs(bx) / sqrt(sL.r);
    const double SRs = SM + fabs(bx) / sqrt(sR.r);
    dflux f;
    if (SLs >= 0.0) {
        for (int v = 0; v < 8; v++) f.f[v] = fl.f[v] + SL * (usL[v] - uL[v]);
        f.f[5] = 0.0;
        return f;
    }
    if (SRs <= 0.0) {
        for (int v = 0; v < 8; v++) f.f[v] = fr.f[v] + SR * (usR[v] - uR[v]);
        f.f[5] = 0.0;
        return f;
    }
    const double sg = bx >= 0.0 ? 1.0 : -1.0;
    const double rl = sqrt(sL.r), rr = sqrt(sR.r);
    dstar ss;
    ss.vt1 = (rl * sL.vt1 + rr * sR.vt1 + (sR.bt1 - sL.bt1) * sg) / (rl + rr);
    ss.vt2 = (rl * sL.vt2 + rr * sR.vt2 + (sR.bt2 - sL.bt2) * sg) / (rl + rr);
    ss.bt1 = (rl * sR.bt1 + rr * sL.bt1 + rl * rr * (sR.vt1 - sL.vt1) * sg) / (rl + rr);
    ss.bt2 = (rl * sR.bt2 + rr * sL.bt2 + rl * rr * (sR.vt2 - sL.vt2) * sg) / (rl + rr);
    const double vbss = SM * bx + ss.vt1 * ss.bt1 + ss.vt2 * ss.bt2;
    double uss[8];
    if (SM >= 0.0) {
        ss.r = sL.r;
        ss.e = sL.e - rl * (SM * bx + sL.vt1 * sL.bt1 + sL.vt2 * sL.bt2 - vbss) * sg;
        d_star_cons(&ss, SM, bx, uss);
        for (int v = 0; v < 8; v++) {
            f.f[v] = fl.f[v] + SL * (usL[v] - uL[v]) + SLs * (uss[v] - usL[v]);
        }
    } else {
        ss.r = sR.r;
        ss.e = sR.e + rr * (SM * bx + sR.vt1 * sR.bt1 + sR.vt2 * sR.bt2 - vbss) * sg;
        d_star_cons(&ss, SM, bx, uss);
        for (int v = 0; v < 8; v++) {
            f.f[v] = fr.f[v] + SR * (usR[v] - uR[v]) + SRs * (uss[v] - usR[v]);
        }
    }
    f.f[5] = 0.0;
    return f;
}

static double d_weno(double a, double b, double c, double d, double e)
{
    const double s = fmax(fmax(fmax(fabs(a), fabs(b)), fmax(fabs(c), fabs(d))), fabs(e));
    if (!(s >= (double)FLT_MIN)) return c;
    a /= s;
    b /= s;
    c /= s;
    d /= s;
    e /= s;
    const double q0 = (2.0 * a - 7.0 * b + 11.0 * c) / 6.0;
    const double q1 = (-b + 5.0 * c + 2.0 * d) / 6.0;
    const double q2 = (2.0 * c + 5.0 * d - e) / 6.0;
    const double b0 = 13.0 / 12.0 * (a - 2.0 * b + c) * (a - 2.0 * b + c) +
                      0.25 * (a - 4.0 * b + 3.0 * c) * (a - 4.0 * b + 3.0 * c);
    const double b1 = 13.0 / 12.0 * (b - 2.0 * c + d) * (b - 2.0 * c + d) +
                      0.25 * (b - d) * (b - d);
    const double b2 = 13.0 / 12.0 * (c - 2.0 * d + e) * (c - 2.0 * d + e) +
                      0.25 * (3.0 * c - 4.0 * d + e) * (3.0 * c - 4.0 * d + e);
    const double tau = fabs(b0 - b2);
    const double w0 = 0.1 * (1.0 + tau / (b0 + 1e-30));
    const double w1 = 0.6 * (1.0 + tau / (b1 + 1e-30));
    const double w2 = 0.3 * (1.0 + tau / (b2 + 1e-30));
    return s * (w0 * q0 + w1 * q1 + w2 * q2) / (w0 + w1 + w2);
}

static double d_muscl(double a, double b, double c, int method)
{
    const double s = fmax(fmax(fabs(a), fabs(b)), fabs(c));
    if (!(s >= (double)FLT_MIN)) return b;
    const double dm = (b - a) / s, dp = (c - b) / s;
    double sl = 0.0;
    if (dm * dp > 0.0) {
        if (method == BM_MHD_RECON_MUSCL_MINMOD) {
            sl = fabs(dm) < fabs(dp) ? dm : dp;
        } else if (method == BM_MHD_RECON_MUSCL_VANLEER) {
            sl = 2.0 * dm * dp / (dm + dp);
        } else {
            const double m = fmin(fmin(2.0 * fabs(dm), 2.0 * fabs(dp)), 0.5 * fabs(dm + dp));
            sl = dm > 0.0 ? m : -m;
        }
    }
    return b + 0.5 * sl * s;
}

static void d_recon_pair(const double *q, int method, double *l, double *r)
{
    if (method == BM_MHD_RECON_WENO5Z) {
        *l = d_weno(q[0], q[1], q[2], q[3], q[4]);
        *r = d_weno(q[5], q[4], q[3], q[2], q[1]);
    } else {
        *l = d_muscl(q[1], q[2], q[3], method);
        *r = d_muscl(q[4], q[3], q[2], method);
    }
}

static int r_map(int i, int n, int bc, int *refl)
{
    *refl = 0;
    if (i >= 0 && i < n) return i;
    if (bc == BM_MHD_BC_PERIODIC) return ((i % n) + n) % n;
    if (bc == BM_MHD_BC_OUTFLOW) return i < 0 ? 0 : n - 1;
    *refl = 1;
    int m = i < 0 ? -1 - i : 2 * n - 1 - i;
    return m < 0 ? 0 : (m >= n ? n - 1 : m);
}

typedef struct rgeo {
    int n[3], bc[3];
    double d[3];
    size_t nc, nf[3], foff[3], nface, ne[3];
} rgeo;

static void rgeo_init(rgeo *g, const bm_mhd_grid *gr)
{
    g->n[0] = (int)gr->nx;
    g->n[1] = (int)gr->ny;
    g->n[2] = (int)gr->nz;
    g->bc[0] = gr->bc_x;
    g->bc[1] = gr->bc_y;
    g->bc[2] = gr->bc_z;
    g->d[0] = gr->dx;
    g->d[1] = gr->dy;
    g->d[2] = gr->dz;
    const size_t x = gr->nx, y = gr->ny, z = gr->nz;
    g->nc = x * y * z;
    g->nf[0] = (x + 1) * y * z;
    g->nf[1] = x * (y + 1) * z;
    g->nf[2] = x * y * (z + 1);
    g->foff[0] = 0;
    g->foff[1] = g->nf[0];
    g->foff[2] = g->nf[0] + g->nf[1];
    g->nface = g->nf[0] + g->nf[1] + g->nf[2];
    g->ne[0] = x * (y + 1) * (z + 1);
    g->ne[1] = (x + 1) * y * (z + 1);
    g->ne[2] = (x + 1) * (y + 1) * z;
}

static size_t r_ext_idx(const int *e, const int *c)
{
    return ((size_t)c[2] * (size_t)e[1] + (size_t)c[1]) * (size_t)e[0] + (size_t)c[0];
}

static size_t r_flux_idx(const rgeo *g, int a, const int *c)
{
    int e[3] = {g->n[0], g->n[1], g->n[2]};
    e[a]++;
    return r_ext_idx(e, c);
}

static size_t r_face_idx(const rgeo *g, int a, const int *c)
{
    int q[3] = {c[0], c[1], c[2]};
    if (g->bc[a] == BM_MHD_BC_PERIODIC && q[a] == g->n[a]) q[a] = 0;
    return g->foff[a] + r_flux_idx(g, a, q);
}

static size_t r_edge_idx(const rgeo *g, int a, const int *c)
{
    int e[3] = {g->n[0] + 1, g->n[1] + 1, g->n[2] + 1};
    e[a]--;
    return r_ext_idx(e, c);
}

static void r_unflat(size_t i, const int *e, int *c)
{
    c[0] = (int)(i % (size_t)e[0]);
    c[1] = (int)((i / (size_t)e[0]) % (size_t)e[1]);
    c[2] = (int)(i / ((size_t)e[0] * (size_t)e[1]));
}

// Primitives of every cell (rho, u, v, w, p, Bx, By, Bz); returns 0 or -1.
static int r_prims(const rgeo *g, const double *u, const double *b, int mhd,
                   double gam, double *W, double *speed)
{
    double sp = 0.0;
    for (size_t i = 0; i < g->nc; i++) {
        int c[3];
        r_unflat(i, g->n, c);
        double bc[3] = {0.0, 0.0, 0.0};
        if (mhd) {
            for (int a = 0; a < 3; a++) {
                int up[3] = {c[0], c[1], c[2]};
                up[a]++;
                bc[a] = 0.5 * b[r_face_idx(g, a, c)] + 0.5 * b[r_face_idx(g, a, up)];
            }
        }
        const double *s = u + i * 5;
        const double r = s[0];
        const double vx = s[1] / r, vy = s[2] / r, vz = s[3] / r;
        const double b2 = bc[0] * bc[0] + bc[1] * bc[1] + bc[2] * bc[2];
        const double p =
            (gam - 1.0) * (s[4] - 0.5 * r * (vx * vx + vy * vy + vz * vz) - 0.5 * b2);
        if (!(r > 0.0) || !(p > 0.0)) return -1;
        double *w = W + i * 8;
        w[0] = r;
        w[1] = vx;
        w[2] = vy;
        w[3] = vz;
        w[4] = p;
        w[5] = bc[0];
        w[6] = bc[1];
        w[7] = bc[2];
        const double v[3] = {vx, vy, vz};
        double s_c = 0.0;
        for (int a = 0; a < 3; a++) {
            const double ca = mhd ? d_fast(gam, p, r, bc[a], b2) : sqrt(gam * p / r);
            s_c += (fabs(v[a]) + ca) / g->d[a];
        }
        sp = fmax(sp, s_c);
    }
    *speed = sp;
    return 0;
}

static void r_face_flux(const rgeo *g, int a, const double *W, const double *b,
                        const int *fc, int mhd, int recon, int ws, double gam,
                        double *out)
{
    const int t1 = (a + 1) % 3, t2 = (a + 2) % 3;
    const int slot[7] = {0, 1 + a, 1 + t1, 1 + t2, 4, 5 + t1, 5 + t2};
    const int nrec = mhd ? 7 : 5;
    size_t cell[6];
    int refl[6];
    for (int k = 0; k < 6; k++) {
        int c[3] = {fc[0], fc[1], fc[2]};
        c[a] = r_map(fc[a] - 3 + k, g->n[a], g->bc[a], &refl[k]);
        cell[k] = r_ext_idx(g->n, c);
    }
    double lw[7], rw[7];
    for (int v = 0; v < nrec; v++) {
        double s[6];
        for (int k = 0; k < 6; k++) {
            const double x = W[cell[k] * 8 + (size_t)slot[v]];
            s[k] = (refl[k] && v == 1) ? -x : x;
        }
        d_recon_pair(s, recon, &lw[v], &rw[v]);
    }
    if (!(lw[0] > 0.0 && lw[4] > 0.0)) {
        for (int v = 0; v < nrec; v++) {
            const double x = W[cell[2] * 8 + (size_t)slot[v]];
            lw[v] = (refl[2] && v == 1) ? -x : x;
        }
    }
    if (!(rw[0] > 0.0 && rw[4] > 0.0)) {
        for (int v = 0; v < nrec; v++) {
            const double x = W[cell[3] * 8 + (size_t)slot[v]];
            rw[v] = (refl[3] && v == 1) ? -x : x;
        }
    }
    dprim L = {lw[0], lw[1], lw[2], lw[3], lw[4], 0.0, 0.0, 0.0};
    dprim R = {rw[0], rw[1], rw[2], rw[3], rw[4], 0.0, 0.0, 0.0};
    double smax;
    dflux f;
    if (mhd) {
        L.bn = R.bn = b[r_face_idx(g, a, fc)];
        L.bt1 = lw[5];
        L.bt2 = lw[6];
        R.bt1 = rw[5];
        R.bt2 = rw[6];
        f = d_hlld(&L, &R, gam, ws, &smax);
    } else {
        f = d_hllc(&L, &R, gam, ws, &smax);
    }
    double m[3];
    m[a] = f.f[1];
    m[t1] = f.f[2];
    m[t2] = f.f[3];
    out[0] = f.f[0];
    out[1] = m[0];
    out[2] = m[1];
    out[3] = m[2];
    out[4] = f.f[4];
    out[5] = f.f[7];
    out[6] = -f.f[6];
}

static double r_upw(double m, double lo, double hi)
{
    return m > 0.0 ? lo : (m < 0.0 ? hi : 0.5 * (lo + hi));
}

static double r_cell_emf(const double *w, int a)
{
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    return w[1 + c] * w[5 + b] - w[1 + b] * w[5 + c];
}

static double r_edge_emf(const rgeo *g, int a, const double *W,
                         double *const *F, const int *ec)
{
    const int b = (a + 1) % 3, c = (a + 2) % 3;
    int r;
    const int ib0 = r_map(ec[b] - 1, g->n[b], g->bc[b], &r);
    const int ib1 = r_map(ec[b], g->n[b], g->bc[b], &r);
    const int ic0 = r_map(ec[c] - 1, g->n[c], g->bc[c], &r);
    const int ic1 = r_map(ec[c], g->n[c], g->bc[c], &r);
    int p[3];
    p[a] = ec[a];
    p[b] = ec[b];
    p[c] = ic0;
    const double *fb0 = F[b] + r_flux_idx(g, b, p) * 7;
    p[c] = ic1;
    const double *fb1 = F[b] + r_flux_idx(g, b, p) * 7;
    p[c] = ec[c];
    p[b] = ib0;
    const double *fc0 = F[c] + r_flux_idx(g, c, p) * 7;
    p[b] = ib1;
    const double *fc1 = F[c] + r_flux_idx(g, c, p) * 7;
    p[b] = ib0;
    p[c] = ic0;
    const double e00 = r_cell_emf(W + r_ext_idx(g->n, p) * 8, a);
    p[b] = ib1;
    const double e10 = r_cell_emf(W + r_ext_idx(g->n, p) * 8, a);
    p[b] = ib0;
    p[c] = ic1;
    const double e01 = r_cell_emf(W + r_ext_idx(g->n, p) * 8, a);
    p[b] = ib1;
    const double e11 = r_cell_emf(W + r_ext_idx(g->n, p) * 8, a);
    const double Eb0 = fb0[6], Eb1 = fb1[6], Ec0 = fc0[5], Ec1 = fc1[5];
    return 0.25 * (Eb0 + Eb1 + Ec0 + Ec1) +
           0.25 * (r_upw(fb1[0], e01 - Ec0, e11 - Ec1) -
                   r_upw(fb0[0], Ec0 - e00, Ec1 - e10)) +
           0.25 * (r_upw(fc1[0], e10 - Eb0, e11 - Eb1) -
                   r_upw(fc0[0], Eb0 - e00, Eb1 - e01));
}

// Advances one grid in double. u: ncell*5, b: nface (or NULL). Returns 0 or -1.
static int ref_steps(const bm_mhd_step_params *prm, int mhd, double *u,
                     double *b, double *t_out)
{
    rgeo g;
    rgeo_init(&g, &prm->grid);
    const double gam = prm->gamma;
    const double cfl = prm->cfl > 0.0f ? prm->cfl : BM_MHD_DEFAULT_CFL;
    double *W = calloc(g.nc * 8, sizeof(double));
    double *F[3], *E[3] = {NULL, NULL, NULL};
    for (int a = 0; a < 3; a++) F[a] = calloc(g.nf[a] * 7, sizeof(double));
    if (mhd) {
        for (int a = 0; a < 3; a++) E[a] = calloc(g.ne[a], sizeof(double));
    }
    double *u0 = calloc(g.nc * 5, sizeof(double));
    double *us = calloc(g.nc * 5, sizeof(double));
    double *un = calloc(g.nc * 5, sizeof(double));
    double *b0 = mhd ? calloc(g.nface, sizeof(double)) : NULL;
    double *bs = mhd ? calloc(g.nface, sizeof(double)) : NULL;
    double *bnw = mhd ? calloc(g.nface, sizeof(double)) : NULL;
    const double a0s[3] = {0.0, 0.75, 1.0 / 3.0}, a1s[3] = {1.0, 0.25, 2.0 / 3.0};
    int rc = 0;
    double t = 0.0;
    for (uint32_t step = 0; step < prm->n_steps && rc == 0; step++) {
        memcpy(u0, u, g.nc * 5 * sizeof(double));
        memcpy(us, u, g.nc * 5 * sizeof(double));
        if (mhd) {
            memcpy(b0, b, g.nface * sizeof(double));
            memcpy(bs, b, g.nface * sizeof(double));
        }
        double dt = prm->dt;
        for (int s = 0; s < 3 && rc == 0; s++) {
            double sp;
            if (r_prims(&g, us, bs, mhd, gam, W, &sp) != 0) {
                rc = -1;
                break;
            }
            if (s == 0 && prm->dt == 0.0f) dt = cfl / sp;
            for (int a = 0; a < 3; a++) {
                int e[3] = {g.n[0], g.n[1], g.n[2]};
                e[a]++;
                for (size_t i = 0; i < g.nf[a]; i++) {
                    int c[3];
                    r_unflat(i, e, c);
                    r_face_flux(&g, a, W, bs, c, mhd, prm->recon, prm->wave_speed,
                                gam, F[a] + i * 7);
                }
            }
            if (mhd) {
                for (int a = 0; a < 3; a++) {
                    int e[3] = {g.n[0] + 1, g.n[1] + 1, g.n[2] + 1};
                    e[a]--;
                    for (size_t i = 0; i < g.ne[a]; i++) {
                        int c[3];
                        r_unflat(i, e, c);
                        E[a][i] = r_edge_emf(&g, a, W, F, c);
                    }
                }
                for (int a = 0; a < 3; a++) {
                    const int bb = (a + 1) % 3, cc = (a + 2) % 3;
                    int e[3] = {g.n[0], g.n[1], g.n[2]};
                    e[a]++;
                    for (size_t i = 0; i < g.nf[a]; i++) {
                        int c[3];
                        r_unflat(i, e, c);
                        const size_t fi = g.foff[a] + i;
                        int q[3] = {c[0], c[1], c[2]};
                        const double ec0 = E[cc][r_edge_idx(&g, cc, q)];
                        q[bb]++;
                        const double ec1 = E[cc][r_edge_idx(&g, cc, q)];
                        q[bb]--;
                        const double eb0 = E[bb][r_edge_idx(&g, bb, q)];
                        q[cc]++;
                        const double eb1 = E[bb][r_edge_idx(&g, bb, q)];
                        const double rhs = -((ec1 - ec0) / g.d[bb] - (eb1 - eb0) / g.d[cc]);
                        const double v = bs[fi] + dt * rhs;
                        bnw[fi] = s == 0 ? v : a0s[s] * b0[fi] + a1s[s] * v;
                    }
                    if (g.bc[a] == BM_MHD_BC_PERIODIC) {
                        for (size_t i = 0; i < g.nf[a]; i++) {
                            int c[3];
                            r_unflat(i, e, c);
                            if (c[a] == g.n[a]) {
                                int z[3] = {c[0], c[1], c[2]};
                                z[a] = 0;
                                bnw[g.foff[a] + i] = bnw[g.foff[a] + r_flux_idx(&g, a, z)];
                            }
                        }
                    }
                }
            }
            for (size_t i = 0; i < g.nc; i++) {
                int c[3];
                r_unflat(i, g.n, c);
                for (int v = 0; v < 5; v++) {
                    double div = 0.0;
                    for (int a = 0; a < 3; a++) {
                        int up[3] = {c[0], c[1], c[2]};
                        up[a]++;
                        div += (F[a][r_flux_idx(&g, a, up) * 7 + (size_t)v] -
                                F[a][r_flux_idx(&g, a, c) * 7 + (size_t)v]) /
                               g.d[a];
                    }
                    const double x = us[i * 5 + (size_t)v] - dt * div;
                    un[i * 5 + (size_t)v] = s == 0 ? x : a0s[s] * u0[i * 5 + (size_t)v] + a1s[s] * x;
                }
            }
            memcpy(us, un, g.nc * 5 * sizeof(double));
            if (mhd) memcpy(bs, bnw, g.nface * sizeof(double));
        }
        if (rc == 0) {
            memcpy(u, us, g.nc * 5 * sizeof(double));
            if (mhd) memcpy(b, bs, g.nface * sizeof(double));
            t += dt;
        }
    }
    if (t_out != NULL) *t_out = t;
    free(W);
    for (int a = 0; a < 3; a++) {
        free(F[a]);
        free(E[a]);
    }
    free(u0);
    free(us);
    free(un);
    free(b0);
    free(bs);
    free(bnw);
    return rc;
}

// Toro's exact Riemann solver for the 1D Euler equations, sampled at x/t.
static void exact_euler(double rl, double ul, double pl, double rr, double ur,
                        double pr, double g, double xi, double *ro, double *uo,
                        double *po)
{
    const double cl = sqrt(g * pl / rl), cr = sqrt(g * pr / rr);
    double p = 0.5 * (pl + pr);
    for (int it = 0; it < 100; it++) {
        double fl, dl, fr, dr;
        const double sides[2][3] = {{rl, pl, cl}, {rr, pr, cr}};
        double *fv[2] = {&fl, &fr}, *dv[2] = {&dl, &dr};
        for (int k = 0; k < 2; k++) {
            const double r = sides[k][0], pk = sides[k][1], ck = sides[k][2];
            if (p > pk) {
                const double A = 2.0 / ((g + 1.0) * r), B = (g - 1.0) / (g + 1.0) * pk;
                const double q = sqrt(A / (p + B));
                *fv[k] = (p - pk) * q;
                *dv[k] = q * (1.0 - 0.5 * (p - pk) / (B + p));
            } else {
                *fv[k] = 2.0 * ck / (g - 1.0) * (pow(p / pk, (g - 1.0) / (2.0 * g)) - 1.0);
                *dv[k] = pow(p / pk, -(g + 1.0) / (2.0 * g)) / (r * ck);
            }
        }
        const double dp = (fl + fr + ur - ul) / (dl + dr);
        p = fmax(p - dp, 1e-12);
        if (fabs(dp) < 1e-14 * p) break;
    }
    double fl, fr;
    {
        const double sides[2][3] = {{rl, pl, cl}, {rr, pr, cr}};
        double *fv[2] = {&fl, &fr};
        for (int k = 0; k < 2; k++) {
            const double r = sides[k][0], pk = sides[k][1], ck = sides[k][2];
            if (p > pk) {
                const double A = 2.0 / ((g + 1.0) * r), B = (g - 1.0) / (g + 1.0) * pk;
                *fv[k] = (p - pk) * sqrt(A / (p + B));
            } else {
                *fv[k] = 2.0 * ck / (g - 1.0) * (pow(p / pk, (g - 1.0) / (2.0 * g)) - 1.0);
            }
        }
    }
    const double us = 0.5 * (ul + ur) + 0.5 * (fr - fl);
    const double gm = (g - 1.0) / (g + 1.0);
    if (xi <= us) {
        if (p > pl) {
            const double S = ul - cl * sqrt((g + 1.0) / (2.0 * g) * p / pl + (g - 1.0) / (2.0 * g));
            if (xi <= S) {
                *ro = rl; *uo = ul; *po = pl;
            } else {
                *ro = rl * (p / pl + gm) / (gm * p / pl + 1.0); *uo = us; *po = p;
            }
        } else {
            const double cs = cl * pow(p / pl, (g - 1.0) / (2.0 * g));
            if (xi <= ul - cl) {
                *ro = rl; *uo = ul; *po = pl;
            } else if (xi >= us - cs) {
                *ro = rl * pow(p / pl, 1.0 / g); *uo = us; *po = p;
            } else {
                const double f = 2.0 / (g + 1.0) + (g - 1.0) / ((g + 1.0) * cl) * (ul - xi);
                *ro = rl * pow(f, 2.0 / (g - 1.0));
                *uo = 2.0 / (g + 1.0) * (cl + (g - 1.0) / 2.0 * ul + xi);
                *po = pl * pow(f, 2.0 * g / (g - 1.0));
            }
        }
    } else {
        if (p > pr) {
            const double S = ur + cr * sqrt((g + 1.0) / (2.0 * g) * p / pr + (g - 1.0) / (2.0 * g));
            if (xi >= S) {
                *ro = rr; *uo = ur; *po = pr;
            } else {
                *ro = rr * (p / pr + gm) / (gm * p / pr + 1.0); *uo = us; *po = p;
            }
        } else {
            const double cs = cr * pow(p / pr, (g - 1.0) / (2.0 * g));
            if (xi >= ur + cr) {
                *ro = rr; *uo = ur; *po = pr;
            } else if (xi <= us + cs) {
                *ro = rr * pow(p / pr, 1.0 / g); *uo = us; *po = p;
            } else {
                const double f = 2.0 / (g + 1.0) - (g - 1.0) / ((g + 1.0) * cr) * (ur - xi);
                *ro = rr * pow(f, 2.0 / (g - 1.0));
                *uo = 2.0 / (g + 1.0) * (-cr + (g - 1.0) / 2.0 * ur + xi);
                *po = pr * pow(f, 2.0 * g / (g - 1.0));
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Runners: the same physics checks drive the CPU, GPU and HETERO paths.
// ---------------------------------------------------------------------------

enum { RUN_CPU = 0, RUN_GPU = 1, RUN_HET = 2, RUN_KINDS = 3 };

static const char *const k_run_name[RUN_KINDS] = {"cpu", "gpu", "hetero"};
static id<MTLDevice> g_dev;
static bm_gpu_mhd *g_ctx[RUN_KINDS];

static size_t grid_cells(const bm_mhd_grid *g)
{
    return (size_t)g->nx * g->ny * g->nz;
}

static size_t grid_faces(const bm_mhd_grid *g)
{
    return (size_t)bm_mhd_face_count(g->nx, g->ny, g->nz);
}

static bm_status run_step(int kind, const float *ui, const float *bi,
                          float *uo, float *bo, const bm_mhd_step_params *p,
                          int mhd, bm_mhd_info *info)
{
    if (kind == RUN_CPU) {
        return mhd ? bm_cpu_mhd_step_f32(ui, bi, uo, bo, p, info)
                   : bm_cpu_mhd_euler_step_f32(ui, uo, p, info);
    }
    @autoreleasepool {
        const size_t ub = grid_cells(&p->grid) * p->grid.n_batch * 20u;
        const size_t bb = grid_faces(&p->grid) * p->grid.n_batch * 4u;
        id<MTLBuffer> bui = [g_dev newBufferWithBytes:ui length:ub options:0];
        id<MTLBuffer> buo = [g_dev newBufferWithLength:ub options:0];
        id<MTLBuffer> bbi = mhd ? [g_dev newBufferWithBytes:bi length:bb options:0] : nil;
        id<MTLBuffer> bbo = mhd ? [g_dev newBufferWithLength:bb options:0] : nil;
        bm_status st =
            mhd ? bm_gpu_mhd_step_f32(g_ctx[kind], (__bridge void *)bui,
                                      (__bridge void *)bbi, (__bridge void *)buo,
                                      (__bridge void *)bbo, p, info)
                : bm_gpu_mhd_euler_step_f32(g_ctx[kind], (__bridge void *)bui,
                                            (__bridge void *)buo, p, info);
        memcpy(uo, buo.contents, ub);
        if (mhd) memcpy(bo, bbo.contents, bb);
        return st;
    }
}

static bm_status run_riemann(int kind, const float *ul, const float *ur,
                             float *f, const bm_mhd_riemann_params *p,
                             bm_mhd_info *info)
{
    if (kind == RUN_CPU) return bm_cpu_mhd_riemann_f32(ul, ur, f, p, info);
    @autoreleasepool {
        const size_t bytes = (size_t)p->n * bm_mhd_solver_nvars(p->solver) * 4u;
        id<MTLBuffer> a = [g_dev newBufferWithBytes:ul length:bytes options:0];
        id<MTLBuffer> b = [g_dev newBufferWithBytes:ur length:bytes options:0];
        id<MTLBuffer> o = [g_dev newBufferWithLength:bytes options:0];
        bm_status st = bm_gpu_mhd_riemann_f32(g_ctx[kind], (__bridge void *)a,
                                              (__bridge void *)b,
                                              (__bridge void *)o, p, info);
        memcpy(f, o.contents, bytes);
        return st;
    }
}

static bm_status run_recon(int kind, const float *q, float *ql, float *qr,
                           const bm_mhd_reconstruct_params *p,
                           bm_mhd_info *info)
{
    if (kind == RUN_CPU) return bm_cpu_mhd_reconstruct_f32(q, ql, qr, p, info);
    @autoreleasepool {
        const size_t qb = (size_t)p->nx * p->ny * p->nz * p->n_var * 4u;
        const size_t fb = (size_t)bm_mhd_recon_face_count(p) * p->n_var * 4u;
        id<MTLBuffer> a = [g_dev newBufferWithBytes:q length:qb options:0];
        id<MTLBuffer> l = [g_dev newBufferWithLength:fb options:0];
        id<MTLBuffer> r = [g_dev newBufferWithLength:fb options:0];
        bm_status st = bm_gpu_mhd_reconstruct_f32(
            g_ctx[kind], (__bridge void *)a, (__bridge void *)l,
            (__bridge void *)r, p, info);
        memcpy(ql, l.contents, fb);
        memcpy(qr, r.contents, fb);
        return st;
    }
}

// ---------------------------------------------------------------------------
// State builders
// ---------------------------------------------------------------------------

static void prim_to_cons_f(const double *w, double gam, int mhd, float *u)
{
    const double r = w[0];
    const double ke = 0.5 * r * (w[1] * w[1] + w[2] * w[2] + w[3] * w[3]);
    const double me = mhd ? 0.5 * (w[5] * w[5] + w[6] * w[6] + w[7] * w[7]) : 0.0;
    u[0] = (float)r;
    u[1] = (float)(r * w[1]);
    u[2] = (float)(r * w[2]);
    u[3] = (float)(r * w[3]);
    u[4] = (float)(w[4] / (gam - 1.0) + ke + me);
    if (mhd) {
        u[5] = (float)w[5];
        u[6] = (float)w[6];
        u[7] = (float)w[7];
    }
}

static void random_prim(double *w, int mhd)
{
    w[0] = 0.2 + 2.0 * urand();
    w[1] = 2.0 * urand() - 1.0;
    w[2] = 2.0 * urand() - 1.0;
    w[3] = 2.0 * urand() - 1.0;
    w[4] = 0.1 + 2.0 * urand();
    w[5] = mhd ? 2.0 * urand() - 1.0 : 0.0;
    w[6] = mhd ? 2.0 * urand() - 1.0 : 0.0;
    w[7] = mhd ? 2.0 * urand() - 1.0 : 0.0;
}

// Double primitives recovered from float conserved data, as the library sees
// them (bn is the shared interface normal field).
static void cons_f_to_dprim(const float *u, int mhd, double bn, double gam,
                            dprim *s)
{
    s->r = u[0];
    s->vn = (double)u[1] / u[0];
    s->vt1 = (double)u[2] / u[0];
    s->vt2 = (double)u[3] / u[0];
    const double ke = 0.5 * s->r * (s->vn * s->vn + s->vt1 * s->vt1 + s->vt2 * s->vt2);
    const double me = mhd ? 0.5 * ((double)u[5] * u[5] + (double)u[6] * u[6] +
                                   (double)u[7] * u[7])
                          : 0.0;
    s->p = (gam - 1.0) * ((double)u[4] - ke - me);
    s->bn = mhd ? bn : 0.0;
    s->bt1 = mhd ? u[6] : 0.0;
    s->bt2 = mhd ? u[7] : 0.0;
}

// Divergence-free face field from the vector potential A sampled on edges
// (A_z on z-edges, A_x on x-edges), periodic in every direction, plus B0.
static void fill_face_field(const bm_mhd_grid *gr, float *b, double b0x,
                            double b0y, double b0z,
                            double (*az)(double, double, double),
                            double (*ax)(double, double, double))
{
    const uint32_t nx = gr->nx, ny = gr->ny, nz = gr->nz;
    const double dx = gr->dx, dy = gr->dy, dz = gr->dz;
    const size_t Ox = (size_t)(nx + 1) * ny * nz, Oy = Ox + (size_t)nx * (ny + 1) * nz;
    // Bx = dAz/dy - dAy/dz (Ay = 0)
    for (uint32_t k = 0; k < nz; k++)
        for (uint32_t j = 0; j < ny; j++)
            for (uint32_t i = 0; i <= nx; i++) {
                const double x = i * dx, y0 = j * dy, y1 = (j + 1) * dy, zc = (k + 0.5) * dz;
                const double v = b0x + (az(x, y1, zc) - az(x, y0, zc)) / dy;
                b[((size_t)k * ny + j) * (nx + 1) + i] = (float)v;
            }
    // By = dAx/dz - dAz/dx
    for (uint32_t k = 0; k < nz; k++)
        for (uint32_t j = 0; j <= ny; j++)
            for (uint32_t i = 0; i < nx; i++) {
                const double xc = (i + 0.5) * dx, x0 = i * dx, x1 = (i + 1) * dx, y = j * dy;
                const double z0 = k * dz, z1 = (k + 1) * dz, zc = (k + 0.5) * dz;
                double v = b0y - (az(x1, y, zc) - az(x0, y, zc)) / dx;
                if (ax != NULL) v += (ax(xc, y, z1) - ax(xc, y, z0)) / dz;
                b[Ox + ((size_t)k * (ny + 1) + j) * nx + i] = (float)v;
            }
    // Bz = -dAx/dy
    for (uint32_t k = 0; k <= nz; k++)
        for (uint32_t j = 0; j < ny; j++)
            for (uint32_t i = 0; i < nx; i++) {
                const double xc = (i + 0.5) * dx, y0 = j * dy, y1 = (j + 1) * dy, z = k * dz;
                double v = b0z;
                if (ax != NULL) v -= (ax(xc, y1, z) - ax(xc, y0, z)) / dy;
                b[Oy + ((size_t)k * ny + j) * nx + i] = (float)v;
            }
}

// Adds the cell-centred magnetic energy of the face field to u[4].
static void add_magnetic_energy(const bm_mhd_grid *gr, float *u, const float *b)
{
    const uint32_t nx = gr->nx, ny = gr->ny, nz = gr->nz;
    const size_t Ox = (size_t)(nx + 1) * ny * nz, Oy = Ox + (size_t)nx * (ny + 1) * nz;
    for (uint32_t k = 0; k < nz; k++)
        for (uint32_t j = 0; j < ny; j++)
            for (uint32_t i = 0; i < nx; i++) {
                const double bx = 0.5 * b[((size_t)k * ny + j) * (nx + 1) + i] +
                                  0.5 * b[((size_t)k * ny + j) * (nx + 1) + i + 1];
                const double by = 0.5 * b[Ox + ((size_t)k * (ny + 1) + j) * nx + i] +
                                  0.5 * b[Ox + ((size_t)k * (ny + 1) + j + 1) * nx + i];
                const double bz = 0.5 * b[Oy + ((size_t)k * ny + j) * nx + i] +
                                  0.5 * b[Oy + ((size_t)(k + 1) * ny + j) * nx + i];
                u[(((size_t)k * ny + j) * nx + i) * 5 + 4] +=
                    (float)(0.5 * (bx * bx + by * by + bz * bz));
            }
}

static double az_ot(double x, double y, double z)
{
    (void)z;
    return 0.282094791773878 * (cos(4.0 * TPI * x) / (4.0 * TPI) + cos(2.0 * TPI * y) / (2.0 * TPI));
}

static double az_smooth(double x, double y, double z)
{
    return 0.08 * sin(2.0 * TPI * x) * sin(2.0 * TPI * y) + 0.03 * cos(2.0 * TPI * z) * sin(2.0 * TPI * x);
}

static double ax_smooth(double x, double y, double z)
{
    return 0.05 * sin(2.0 * TPI * y) * cos(2.0 * TPI * z) + 0.02 * sin(2.0 * TPI * x);
}

static void smooth_euler_init(const bm_mhd_grid *gr, double gam, float *u,
                              double phase)
{
    const uint32_t nx = gr->nx, ny = gr->ny, nz = gr->nz;
    for (uint32_t k = 0; k < nz; k++)
        for (uint32_t j = 0; j < ny; j++)
            for (uint32_t i = 0; i < nx; i++) {
                const double x = (i + 0.5) * gr->dx, y = (j + 0.5) * gr->dy, z = (k + 0.5) * gr->dz;
                double w[8] = {0};
                w[0] = 1.0 + 0.2 * sin(2.0 * TPI * (x + y) + phase) + 0.1 * cos(2.0 * TPI * z);
                w[1] = 0.3 * sin(2.0 * TPI * y);
                w[2] = 0.2 * cos(2.0 * TPI * (z + x));
                w[3] = 0.1 + 0.1 * sin(2.0 * TPI * x);
                w[4] = 1.0 + 0.1 * cos(2.0 * TPI * x) + 0.05 * sin(2.0 * TPI * y);
                prim_to_cons_f(w, gam, 0, u + (((size_t)k * ny + j) * nx + i) * 5);
            }
}

static void totals(const float *u, size_t ncell, double *tot, double *absm)
{
    for (int v = 0; v < 5; v++) tot[v] = 0.0;
    *absm = 0.0;
    for (size_t i = 0; i < ncell; i++) {
        for (int v = 0; v < 5; v++) tot[v] += u[i * 5 + (size_t)v];
        *absm += fabs((double)u[i * 5 + 1]) + fabs((double)u[i * 5 + 2]) +
                 fabs((double)u[i * 5 + 3]);
    }
}

static bm_mhd_step_params make_step(uint32_t nx, uint32_t ny, uint32_t nz,
                                    uint32_t nb, double lx, double ly,
                                    double lz)
{
    bm_mhd_step_params p;
    memset(&p, 0, sizeof p);
    p.grid.nx = nx;
    p.grid.ny = ny;
    p.grid.nz = nz;
    p.grid.n_batch = nb;
    p.grid.dx = (float)(lx / nx);
    p.grid.dy = (float)(ly / ny);
    p.grid.dz = (float)(lz / nz);
    p.grid.bc_x = BM_MHD_BC_PERIODIC;
    p.grid.bc_y = BM_MHD_BC_PERIODIC;
    p.grid.bc_z = BM_MHD_BC_PERIODIC;
    p.recon = BM_MHD_RECON_WENO5Z;
    p.wave_speed = BM_MHD_WAVE_EINFELDT;
    p.gamma = 5.0f / 3.0f;
    p.n_steps = 1;
    return p;
}

// ---------------------------------------------------------------------------
// Parameter validation (CPU, no hardware)
// ---------------------------------------------------------------------------

static void test_params(void)
{
    bm_mhd_riemann_params rp = {16, BM_MHD_HLLC, BM_MHD_WAVE_EINFELDT, 1.4f, 0, 0};
    CHECK(bm_mhd_riemann_params_check(&rp) == BM_OK, "riemann ok");
    CHECK(bm_mhd_riemann_params_check(NULL) == BM_ERR_ARG, "riemann null");
    rp.solver = (bm_mhd_solver)7;
    CHECK(bm_mhd_riemann_params_check(&rp) == BM_ERR_ARG, "riemann solver");
    rp.solver = BM_MHD_HLLD;
    rp.gamma = 1.0f;
    CHECK(bm_mhd_riemann_params_check(&rp) == BM_ERR_RANGE, "riemann gamma");
    rp.gamma = NAN;
    CHECK(bm_mhd_riemann_params_check(&rp) == BM_ERR_NONFINITE, "riemann gamma nan");
    rp.gamma = 1.4f;
    rp.n = 0;
    CHECK(bm_mhd_riemann_params_check(&rp) == BM_ERR_RANGE, "riemann n");
    rp.n = 4;
    rp.threads = 17;
    CHECK(bm_mhd_riemann_params_check(&rp) == BM_ERR_RANGE, "riemann threads");
    rp.threads = 0;
    rp.flags = 1;
    CHECK(bm_mhd_riemann_params_check(&rp) == BM_ERR_ARG, "riemann flags");
    CHECK(bm_mhd_solver_nvars(BM_MHD_HLLC) == 5u && bm_mhd_solver_nvars(BM_MHD_HLLD) == 8u,
          "nvars");

    bm_mhd_reconstruct_params cp = {4, 5, 6, 3, 1, BM_MHD_RECON_WENO5Z,
                                    BM_MHD_BC_REFLECT, 1u, 0, 0};
    CHECK(bm_mhd_reconstruct_params_check(&cp) == BM_OK, "recon ok");
    CHECK(bm_mhd_recon_face_count(&cp) == 4u * 6u * 6u, "recon faces");
    cp.axis = 3;
    CHECK(bm_mhd_reconstruct_params_check(&cp) == BM_ERR_ARG, "recon axis");
    cp.axis = 0;
    cp.odd_var_mask = 8u;
    CHECK(bm_mhd_reconstruct_params_check(&cp) == BM_ERR_ARG, "recon mask");
    cp.odd_var_mask = 0u;
    cp.n_var = 0;
    CHECK(bm_mhd_reconstruct_params_check(&cp) == BM_ERR_RANGE, "recon nvar");
    cp.n_var = 9;
    CHECK(bm_mhd_reconstruct_params_check(&cp) == BM_ERR_RANGE, "recon nvar 9");
    cp.n_var = 2;
    cp.nx = 0;
    CHECK(bm_mhd_reconstruct_params_check(&cp) == BM_ERR_RANGE, "recon dims");

    bm_mhd_step_params sp = make_step(8, 8, 8, 1, 1.0, 1.0, 1.0);
    CHECK(bm_mhd_step_params_check(&sp, 1) == BM_OK, "step ok");
    sp.grid.bc_y = BM_MHD_BC_REFLECT;
    CHECK(bm_mhd_step_params_check(&sp, 0) == BM_OK, "euler reflect");
    CHECK(bm_mhd_step_params_check(&sp, 1) == BM_ERR_UNSUPPORTED, "mhd reflect");
    sp.grid.bc_y = BM_MHD_BC_PERIODIC;
    sp.dt = -1.0f;
    CHECK(bm_mhd_step_params_check(&sp, 0) == BM_ERR_RANGE, "dt");
    sp.dt = 0.0f;
    sp.cfl = 1.5f;
    CHECK(bm_mhd_step_params_check(&sp, 0) == BM_ERR_RANGE, "cfl");
    sp.cfl = 0.0f;
    sp.grid.dx = NAN;
    CHECK(bm_mhd_step_params_check(&sp, 0) == BM_ERR_NONFINITE, "dx nan");
    sp.grid.dx = 0.0f;
    CHECK(bm_mhd_step_params_check(&sp, 0) == BM_ERR_RANGE, "dx zero");
    sp.grid.dx = 0.1f;
    sp.n_steps = 0;
    CHECK(bm_mhd_step_params_check(&sp, 0) == BM_ERR_RANGE, "steps");
    sp.n_steps = 1;
    sp.grid.n_batch = 0;
    CHECK(bm_mhd_step_params_check(&sp, 0) == BM_ERR_RANGE, "batch");
    sp.grid.n_batch = 1;
    sp.recon = (bm_mhd_recon)9;
    CHECK(bm_mhd_step_params_check(&sp, 0) == BM_ERR_ARG, "recon enum");
    CHECK(bm_mhd_face_count(4, 5, 6) == 5u * 5u * 6u + 4u * 6u * 6u + 4u * 5u * 7u,
          "face count");
    CHECK(bm_mhd_face_count(0, 5, 6) == 0u && bm_mhd_face_count(UINT32_MAX, UINT32_MAX, UINT32_MAX) == 0u,
          "face count zero/overflow");
    {
        float bf[12] = {0};
        double dn = 0.0;
        bm_mhd_grid gd = {1, 1, 1, 1, 0.1f, 0.1f, 0.1f, BM_MHD_BC_PERIODIC, BM_MHD_BC_PERIODIC, BM_MHD_BC_PERIODIC};
        CHECK(bm_mhd_div_b_f32(bf, &gd, &dn, NULL) == BM_OK, "div_b ok");
        gd.bc_x = (bm_mhd_bc)9;
        CHECK(bm_mhd_div_b_f32(bf, &gd, &dn, NULL) == BM_ERR_ARG, "div_b bad bc");
        gd.bc_x = BM_MHD_BC_PERIODIC;
        gd.dx = NAN;
        CHECK(bm_mhd_div_b_f32(bf, &gd, &dn, NULL) == BM_ERR_NONFINITE, "div_b nan dx");
        gd.dx = 1.0e-40f;
        CHECK(bm_mhd_div_b_f32(bf, &gd, &dn, NULL) == BM_ERR_RANGE, "div_b subnormal dx");
    }
    CHECK(bm_cpu_mhd_euler_step_f32(NULL, NULL, &sp, NULL) == BM_ERR_ARG, "null");
}

// ---------------------------------------------------------------------------
// 1. Riemann solvers (any runner)
// ---------------------------------------------------------------------------

static void riemann_batch(uint32_t n, int mhd, float *ul, float *ur)
{
    const uint32_t nv = mhd ? 8u : 5u;
    for (uint32_t i = 0; i < n; i++) {
        double wl[8], wr[8];
        random_prim(wl, mhd);
        random_prim(wr, mhd);
        wr[5] = wl[5];
        prim_to_cons_f(wl, 5.0 / 3.0, mhd, ul + (size_t)i * nv);
        prim_to_cons_f(wr, 5.0 / 3.0, mhd, ur + (size_t)i * nv);
    }
}

static void test_riemann_reference(int kind)
{
    const uint32_t n = 4099;
    for (int mhd = 0; mhd < 2; mhd++) {
        for (int ws = 0; ws < 2; ws++) {
            const uint32_t nv = mhd ? 8u : 5u;
            float *ul = malloc((size_t)n * nv * 4), *ur = malloc((size_t)n * nv * 4);
            float *f = malloc((size_t)n * nv * 4);
            double *ref = malloc((size_t)n * nv * 8);
            riemann_batch(n, mhd, ul, ur);
            bm_mhd_riemann_params p = {n, mhd ? BM_MHD_HLLD : BM_MHD_HLLC,
                                       (bm_mhd_wave_speed)ws, 5.0f / 3.0f, 0, 0};
            bm_mhd_info info;
            const bm_status st = run_riemann(kind, ul, ur, f, &p, &info);
            double smax_ref = 0.0;
            for (uint32_t i = 0; i < n; i++) {
                const float *a = ul + (size_t)i * nv, *b = ur + (size_t)i * nv;
                const double bn = mhd ? 0.5 * (double)a[5] + 0.5 * (double)b[5] : 0.0;
                dprim L, R;
                cons_f_to_dprim(a, mhd, bn, 5.0 / 3.0, &L);
                cons_f_to_dprim(b, mhd, bn, 5.0 / 3.0, &R);
                double s;
                const dflux d = mhd ? d_hlld(&L, &R, 5.0 / 3.0, ws, &s)
                                    : d_hllc(&L, &R, 5.0 / 3.0, ws, &s);
                smax_ref = fmax(smax_ref, s);
                for (uint32_t v = 0; v < nv; v++) ref[(size_t)i * nv + v] = d.f[v];
            }
            const double rel = rel_l2_f(f, ref, (size_t)n * nv);
            CHECK(st == BM_OK, "%s riemann mhd=%d ws=%d st=%d", k_run_name[kind], mhd, ws, st);
            CHECK(rel < 1e-5, "%s riemann mhd=%d ws=%d rel_l2=%.3e", k_run_name[kind], mhd, ws, rel);
            CHECK(fabs(info.max_speed - smax_ref) <= 1e-5 * smax_ref,
                  "%s riemann max speed %.7f vs %.7f", k_run_name[kind], info.max_speed, smax_ref);
            CHECK(info.gpu_items + info.cpu_items == n, "%s riemann items", k_run_name[kind]);
            if (kind == RUN_CPU) {
                printf("  riemann %s %s rel_l2 = %.3e\n", mhd ? "HLLD" : "HLLC",
                       ws ? "Davis" : "Einfeldt", rel);
            }
            free(ul);
            free(ur);
            free(f);
            free(ref);
        }
    }
}

static void test_riemann_properties(int kind)
{
    const uint32_t n = 2048;
    // Consistency F(U, U) = F_phys(U) and mirror symmetry.
    for (int mhd = 0; mhd < 2; mhd++) {
        const uint32_t nv = mhd ? 8u : 5u;
        float *ul = malloc((size_t)n * nv * 4), *ur = malloc((size_t)n * nv * 4);
        float *f = malloc((size_t)n * nv * 4), *fm = malloc((size_t)n * nv * 4);
        double *ref = malloc((size_t)n * nv * 8);
        riemann_batch(n, mhd, ul, ur);
        bm_mhd_riemann_params p = {n, mhd ? BM_MHD_HLLD : BM_MHD_HLLC,
                                   BM_MHD_WAVE_EINFELDT, 5.0f / 3.0f, 0, 0};
        CHECK(run_riemann(kind, ul, ul, f, &p, NULL) == BM_OK, "consistency status");
        for (uint32_t i = 0; i < n; i++) {
            dprim s;
            const float *a = ul + (size_t)i * nv;
            cons_f_to_dprim(a, mhd, mhd ? a[5] : 0.0, 5.0 / 3.0, &s);
            dflux d;
            d_phys(&s, 5.0 / 3.0, mhd, &d);
            for (uint32_t v = 0; v < nv; v++) ref[(size_t)i * nv + v] = d.f[v];
        }
        const double rc = rel_l2_f(f, ref, (size_t)n * nv);
        CHECK(rc < 1e-6, "%s consistency mhd=%d rel=%.3e", k_run_name[kind], mhd, rc);
        // Mirror: F(UL, UR) = -P F(P UR, P UL) with P flipping m_x (and B_x).
        float *pl = malloc((size_t)n * nv * 4), *pr = malloc((size_t)n * nv * 4);
        for (uint32_t i = 0; i < n; i++) {
            for (uint32_t v = 0; v < nv; v++) {
                const float sg = (v == 1u || v == 5u) ? -1.0f : 1.0f;
                pl[(size_t)i * nv + v] = sg * ur[(size_t)i * nv + v];
                pr[(size_t)i * nv + v] = sg * ul[(size_t)i * nv + v];
            }
        }
        CHECK(run_riemann(kind, ul, ur, f, &p, NULL) == BM_OK, "mirror a");
        CHECK(run_riemann(kind, pl, pr, fm, &p, NULL) == BM_OK, "mirror b");
        for (uint32_t i = 0; i < n * nv; i++) {
            const float sg = (i % nv == 1u || i % nv == 5u) ? 1.0f : -1.0f;
            fm[i] *= sg;
        }
        const double rm = rel_l2_ff(f, fm, (size_t)n * nv);
        CHECK(rm < 1e-6, "%s mirror mhd=%d rel=%.3e", k_run_name[kind], mhd, rm);
        free(pl);
        free(pr);
        free(ul);
        free(ur);
        free(f);
        free(fm);
        free(ref);
    }

    // Rankine-Hugoniot: an isolated shock with Einfeldt bounds gives the
    // exact upwind flux; isolated contacts are exact for both bounds.
    {
        const uint32_t m = 512;
        float *ul = malloc((size_t)m * 20), *ur = malloc((size_t)m * 20), *f = malloc((size_t)m * 20);
        double *ref = malloc((size_t)m * 40);
        const double g = 1.4;
        for (uint32_t i = 0; i < m; i++) {
            const double rho1 = 0.5 + urand(), p1 = 0.2 + urand(), c1 = sqrt(g * p1 / rho1);
            const double M = 1.2 + 4.0 * urand();
            const double sgn_s = (i & 1u) ? 1.0 : -1.0;
            const double s = sgn_s * (0.1 + urand());
            const double u1 = s - c1 * M;
            const double ratio = (g + 1.0) * M * M / ((g - 1.0) * M * M + 2.0);
            const double rho2 = rho1 * ratio;
            const double p2 = p1 * (1.0 + 2.0 * g / (g + 1.0) * (M * M - 1.0));
            const double u2 = s + (u1 - s) / ratio;
            const double vt = urand() - 0.5;
            double wl[8] = {rho2, u2, vt, -vt, p2, 0, 0, 0};
            double wr[8] = {rho1, u1, vt, -vt, p1, 0, 0, 0};
            if (i % 4u >= 2u) {
                // contact: equal u, p; density jump
                wl[0] = 0.3 + urand();
                wr[0] = 0.3 + 2.0 * urand();
                wl[1] = wr[1] = (i & 1u) ? 0.0 : 0.4 * (urand() - 0.5);
                wl[4] = wr[4] = 0.5 + urand();
            }
            prim_to_cons_f(wl, g, 0, ul + (size_t)i * 5);
            prim_to_cons_f(wr, g, 0, ur + (size_t)i * 5);
            dprim L, R;
            cons_f_to_dprim(ul + (size_t)i * 5, 0, 0.0, g, &L);
            cons_f_to_dprim(ur + (size_t)i * 5, 0, 0.0, g, &R);
            dflux fl, fr;
            d_phys(&L, g, 0, &fl);
            d_phys(&R, g, 0, &fr);
            const double speed = i % 4u >= 2u ? L.vn : s;
            for (int v = 0; v < 5; v++) ref[(size_t)i * 5 + (size_t)v] = speed >= 0.0 ? fl.f[v] : fr.f[v];
        }
        bm_mhd_riemann_params p = {m, BM_MHD_HLLC, BM_MHD_WAVE_EINFELDT, 1.4f, 0, 0};
        CHECK(run_riemann(kind, ul, ur, f, &p, NULL) == BM_OK, "RH status");
        double worst = 0.0;
        for (uint32_t i = 0; i < m; i++) {
            double num = 0.0, den = 0.0;
            for (int v = 0; v < 5; v++) {
                const double d = f[(size_t)i * 5 + (size_t)v] - ref[(size_t)i * 5 + (size_t)v];
                num += d * d;
                den += ref[(size_t)i * 5 + (size_t)v] * ref[(size_t)i * 5 + (size_t)v];
            }
            worst = fmax(worst, sqrt(num / den));
        }
        CHECK(worst < 2e-5, "%s RH shocks/contacts worst rel=%.3e", k_run_name[kind], worst);
        if (kind == RUN_CPU) printf("  Rankine-Hugoniot worst rel = %.3e\n", worst);
        free(ul);
        free(ur);
        free(f);
        free(ref);
    }

    // HLLD on MHD contacts (Bn != 0) and tangential discontinuities (Bn = 0)
    // returns the exact flux; with B = 0 it reduces to HLLC.
    {
        const uint32_t m = 256;
        float *ul = malloc((size_t)m * 32), *ur = malloc((size_t)m * 32), *f = malloc((size_t)m * 32);
        double *ref = malloc((size_t)m * 64);
        const double g = 5.0 / 3.0;
        for (uint32_t i = 0; i < m; i++) {
            double wl[8], wr[8];
            random_prim(wl, 1);
            memcpy(wr, wl, sizeof wr);
            if (i & 1u) {
                wl[1] = wr[1] = 0.0;
                wr[0] = 0.2 + 2.0 * urand();
            } else {
                wl[1] = wr[1] = 0.0;
                wl[5] = wr[5] = 0.0;
                wr[0] = 0.2 + 2.0 * urand();
                wr[2] = urand() - 0.5;
                wr[3] = urand() - 0.5;
                wr[6] = urand() - 0.5;
                wr[7] = urand() - 0.5;
                const double ptl = wl[4] + 0.5 * (wl[6] * wl[6] + wl[7] * wl[7]);
                wr[4] = ptl - 0.5 * (wr[6] * wr[6] + wr[7] * wr[7]);
                if (wr[4] < 0.05) {
                    wl[4] += 0.1 - wr[4];
                    wr[4] = 0.1;
                }
            }
            prim_to_cons_f(wl, g, 1, ul + (size_t)i * 8);
            prim_to_cons_f(wr, g, 1, ur + (size_t)i * 8);
            dprim L;
            cons_f_to_dprim(ul + (size_t)i * 8, 1, 0.5 * ((double)ul[i * 8 + 5] + ur[i * 8 + 5]), g, &L);
            dflux fl;
            d_phys(&L, g, 1, &fl);
            for (int v = 0; v < 8; v++) ref[(size_t)i * 8 + (size_t)v] = fl.f[v];
        }
        bm_mhd_riemann_params p = {m, BM_MHD_HLLD, BM_MHD_WAVE_EINFELDT, 5.0f / 3.0f, 0, 0};
        CHECK(run_riemann(kind, ul, ur, f, &p, NULL) == BM_OK, "HLLD discontinuities status");
        double worst = 0.0;
        for (uint32_t i = 0; i < m; i++) {
            double num = 0.0, den = 1e-30;
            for (int v = 0; v < 8; v++) {
                const double d = f[(size_t)i * 8 + (size_t)v] - ref[(size_t)i * 8 + (size_t)v];
                num += d * d;
                den += ref[(size_t)i * 8 + (size_t)v] * ref[(size_t)i * 8 + (size_t)v];
            }
            worst = fmax(worst, sqrt(num / den));
        }
        CHECK(worst < 2e-5, "%s HLLD contact/tangential worst rel=%.3e", k_run_name[kind], worst);
        free(ul);
        free(ur);
        free(f);
        free(ref);
    }
    {
        const uint32_t m = 1024;
        float *el = malloc((size_t)m * 20), *er = malloc((size_t)m * 20);
        float *ml = calloc((size_t)m * 8, 4), *mr = calloc((size_t)m * 8, 4);
        float *fe = malloc((size_t)m * 20), *fmh = malloc((size_t)m * 32);
        riemann_batch(m, 0, el, er);
        for (uint32_t i = 0; i < m; i++) {
            memcpy(ml + (size_t)i * 8, el + (size_t)i * 5, 20);
            memcpy(mr + (size_t)i * 8, er + (size_t)i * 5, 20);
        }
        bm_mhd_riemann_params pe = {m, BM_MHD_HLLC, BM_MHD_WAVE_DAVIS, 5.0f / 3.0f, 0, 0};
        bm_mhd_riemann_params pm = {m, BM_MHD_HLLD, BM_MHD_WAVE_DAVIS, 5.0f / 3.0f, 0, 0};
        CHECK(run_riemann(kind, el, er, fe, &pe, NULL) == BM_OK, "B0 hllc");
        CHECK(run_riemann(kind, ml, mr, fmh, &pm, NULL) == BM_OK, "B0 hlld");
        double num = 0.0, den = 0.0, extra = 0.0;
        for (uint32_t i = 0; i < m; i++) {
            for (int v = 0; v < 5; v++) {
                const double d = (double)fe[i * 5 + (uint32_t)v] - fmh[i * 8 + (uint32_t)v];
                num += d * d;
                den += (double)fe[i * 5 + (uint32_t)v] * fe[i * 5 + (uint32_t)v];
            }
            extra += fabs((double)fmh[i * 8 + 5]) + fabs((double)fmh[i * 8 + 6]) + fabs((double)fmh[i * 8 + 7]);
        }
        CHECK(sqrt(num / den) < 1e-6 && extra == 0.0, "%s HLLD(B=0) vs HLLC rel=%.3e extra=%g",
              k_run_name[kind], sqrt(num / den), extra);
        free(el);
        free(er);
        free(ml);
        free(mr);
        free(fe);
        free(fmh);
    }
}

// ---------------------------------------------------------------------------
// 2. Reconstruction (any runner)
// ---------------------------------------------------------------------------

static void recon_reference(const float *q, const bm_mhd_reconstruct_params *p,
                            double *rl, double *rr)
{
    uint32_t ex[3] = {p->nx, p->ny, p->nz};
    ex[p->axis] += 1u;
    const uint32_t n[3] = {p->nx, p->ny, p->nz};
    const uint64_t nf = bm_mhd_recon_face_count(p);
    for (uint64_t f = 0; f < nf; f++) {
        int pos[3] = {(int)(f % ex[0]), (int)((f / ex[0]) % ex[1]), (int)(f / ((uint64_t)ex[0] * ex[1]))};
        for (uint32_t v = 0; v < p->n_var; v++) {
            double s[6];
            for (int k = 0; k < 6; k++) {
                int c[3] = {pos[0], pos[1], pos[2]};
                int refl;
                c[p->axis] = r_map(pos[p->axis] - 3 + k, (int)n[p->axis], p->bc, &refl);
                const double x = q[(((size_t)c[2] * p->ny + (size_t)c[1]) * p->nx + (size_t)c[0]) * p->n_var + v];
                s[k] = (refl && ((p->odd_var_mask >> v) & 1u)) ? -x : x;
            }
            d_recon_pair(s, p->method, &rl[f * p->n_var + v], &rr[f * p->n_var + v]);
        }
    }
}

static void test_reconstruct(int kind)
{
    // Random data against the double reference, every method / axis / BC.
    double worst = 0.0;
    for (int method = 0; method < 4; method++) {
        for (uint32_t axis = 0; axis < 3; axis++) {
            for (int bc = 0; bc < 3; bc++) {
                bm_mhd_reconstruct_params p = {7, 5, 6, 3, axis, (bm_mhd_recon)method,
                                               (bm_mhd_bc)bc, 2u, 0, 0};
                const size_t nq = 7u * 5u * 6u * 3u;
                const size_t nf = (size_t)bm_mhd_recon_face_count(&p) * 3u;
                float *q = malloc(nq * 4), *l = malloc(nf * 4), *r = malloc(nf * 4);
                double *rl = malloc(nf * 8), *rr = malloc(nf * 8);
                for (size_t i = 0; i < nq; i++) q[i] = (float)(2.0 * urand() - 0.5);
                CHECK(run_recon(kind, q, l, r, &p, NULL) == BM_OK, "recon status");
                recon_reference(q, &p, rl, rr);
                worst = fmax(worst, fmax(rel_l2_f(l, rl, nf), rel_l2_f(r, rr, nf)));
                free(q);
                free(l);
                free(r);
                free(rl);
                free(rr);
            }
        }
    }
    CHECK(worst < 1e-5, "%s reconstruct reference rel_l2=%.3e", k_run_name[kind], worst);
    if (kind == RUN_CPU) printf("  reconstruct vs double rel_l2 = %.3e\n", worst);

    // Constants are exact, linear ramps exact in the interior, and a step
    // never overshoots its two levels.
    for (int method = 0; method < 4; method++) {
        const uint32_t N = 24;
        bm_mhd_reconstruct_params p = {N, 1, 1, 1, 0, (bm_mhd_recon)method,
                                       BM_MHD_BC_OUTFLOW, 0u, 0, 0};
        float q[24], l[25], r[25];
        for (uint32_t i = 0; i < N; i++) q[i] = 3.25f;
        CHECK(run_recon(kind, q, l, r, &p, NULL) == BM_OK, "const status");
        int exact = 1;
        for (uint32_t f = 0; f <= N; f++) exact &= (l[f] == 3.25f && r[f] == 3.25f);
        CHECK(exact, "%s method %d constant not exact", k_run_name[kind], method);
        for (uint32_t i = 0; i < N; i++) q[i] = (float)(0.5 + 0.25 * i);
        CHECK(run_recon(kind, q, l, r, &p, NULL) == BM_OK, "ramp status");
        double err = 0.0;
        for (uint32_t f = 3; f + 3 <= N; f++) {
            const double ex = 0.5 + 0.25 * ((double)f - 0.5);
            err = fmax(err, fmax(fabs(l[f] - ex), fabs(r[f] - ex)) / ex);
        }
        CHECK(err < 1e-6, "%s method %d ramp err %.3e", k_run_name[kind], method, err);
        for (uint32_t i = 0; i < N; i++) q[i] = i < N / 2 ? 1.0f : 0.125f;
        CHECK(run_recon(kind, q, l, r, &p, NULL) == BM_OK, "step status");
        double over = 0.0;
        for (uint32_t f = 0; f <= N; f++) {
            over = fmax(over, fmax(l[f], r[f]) - 1.0);
            over = fmax(over, 0.125 - fmin(l[f], r[f]));
        }
        CHECK(over <= 1e-6, "%s method %d overshoot %.3e", k_run_name[kind], method, over);
    }

    // Fifth-order convergence of WENO5-Z on smooth periodic cell averages.
    double err[3];
    const uint32_t Ns[3] = {16, 32, 64};
    for (int t = 0; t < 3; t++) {
        const uint32_t N = Ns[t];
        bm_mhd_reconstruct_params p = {N, 1, 1, 1, 0, BM_MHD_RECON_WENO5Z,
                                       BM_MHD_BC_PERIODIC, 0u, 0, 0};
        float *q = malloc(N * 4), *l = malloc((N + 1) * 4), *r = malloc((N + 1) * 4);
        const double h = 1.0 / N;
        for (uint32_t i = 0; i < N; i++) {
            const double x0 = i * h, x1 = (i + 1) * h;
            q[i] = (float)(2.0 + (cos(2.0 * TPI * x0) - cos(2.0 * TPI * x1)) / (2.0 * TPI * h) +
                           0.5 * (sin(4.0 * TPI * x1) - sin(4.0 * TPI * x0)) / (4.0 * TPI * h));
        }
        CHECK(run_recon(kind, q, l, r, &p, NULL) == BM_OK, "conv status");
        double e = 0.0;
        for (uint32_t f = 0; f <= N; f++) {
            const double x = f * h;
            const double ex = 2.0 + sin(2.0 * TPI * x) + 0.5 * cos(4.0 * TPI * x);
            e += fabs(l[f] - ex) + fabs(r[f] - ex);
        }
        err[t] = e / (2.0 * (N + 1));
        free(q);
        free(l);
        free(r);
    }
    const double o1 = log2(err[0] / err[1]), o2 = log2(err[1] / err[2]);
    CHECK(o1 > 4.5 && o2 > 4.0, "%s WENO5-Z order %.2f %.2f (err %.3e %.3e %.3e)",
          k_run_name[kind], o1, o2, err[0], err[1], err[2]);
    if (kind == RUN_CPU) printf("  WENO5-Z L1 order %.2f, %.2f\n", o1, o2);
}

// ---------------------------------------------------------------------------
// 3. Euler stepper (any runner)
// ---------------------------------------------------------------------------

static void test_euler_reference(int kind)
{
    const int recons[2] = {BM_MHD_RECON_WENO5Z, BM_MHD_RECON_MUSCL_MC};
    for (int t = 0; t < 2; t++) {
        bm_mhd_step_params p = make_step(12, 10, 8, 2, 1.0, 1.0, 1.0);
        p.recon = (bm_mhd_recon)recons[t];
        p.n_steps = 3;
        if (t == 1) {
            p.grid.bc_x = BM_MHD_BC_REFLECT;
            p.grid.bc_z = BM_MHD_BC_OUTFLOW;
            p.wave_speed = BM_MHD_WAVE_DAVIS;
        }
        const size_t nc = grid_cells(&p.grid);
        float *u = malloc(nc * 2 * 20), *o = malloc(nc * 2 * 20);
        smooth_euler_init(&p.grid, p.gamma, u, 0.0);
        smooth_euler_init(&p.grid, p.gamma, u + nc * 5, 1.0);
        bm_mhd_info info;
        const bm_status st = run_step(kind, u, NULL, o, NULL, &p, 0, &info);
        CHECK(st == BM_OK, "%s euler ref status %d", k_run_name[kind], st);
        double worst = 0.0;
        for (int gi = 0; gi < 2; gi++) {
            double *ud = malloc(nc * 40);
            for (size_t i = 0; i < nc * 5; i++) ud[i] = u[(size_t)gi * nc * 5 + i];
            double tref = 0.0;
            CHECK(ref_steps(&p, 0, ud, NULL, &tref) == 0, "ref euler");
            worst = fmax(worst, rel_l2_f(o + (size_t)gi * nc * 5, ud, nc * 5));
            if (gi == 0) {
                CHECK(fabs(info.t_elapsed - tref) <= 1e-5 * tref, "%s euler t %.7f vs %.7f",
                      k_run_name[kind], info.t_elapsed, tref);
            }
            free(ud);
        }
        CHECK(worst < 1e-4, "%s euler recon=%d vs double rel_l2=%.3e", k_run_name[kind], t, worst);
        CHECK(info.steps == 3u && info.gpu_items + info.cpu_items == 2u, "%s euler info",
              k_run_name[kind]);
        if (kind == RUN_CPU) printf("  euler %s vs double rel_l2 = %.3e\n", t ? "MUSCL-MC" : "WENO5-Z", worst);
        free(u);
        free(o);
    }
}

static void test_euler_conservation(int kind)
{
    bm_mhd_step_params p = make_step(16, 16, 16, 1, 1.0, 1.0, 1.0);
    p.n_steps = 10;
    const size_t nc = grid_cells(&p.grid);
    float *u = malloc(nc * 20), *o = malloc(nc * 20);
    smooth_euler_init(&p.grid, p.gamma, u, 0.3);
    CHECK(run_step(kind, u, NULL, o, NULL, &p, 0, NULL) == BM_OK, "conservation status");
    double t0[5], t1[5], a0, a1;
    totals(u, nc, t0, &a0);
    totals(o, nc, t1, &a1);
    const double dm = fabs(t1[0] - t0[0]) / t0[0];
    const double de = fabs(t1[4] - t0[4]) / t0[4];
    double dp = 0.0;
    for (int v = 1; v < 4; v++) dp = fmax(dp, fabs(t1[v] - t0[v]) / a0);
    CHECK(dm < 1e-5 && de < 1e-5 && dp < 1e-5, "%s euler conservation m=%.2e p=%.2e e=%.2e",
          k_run_name[kind], dm, dp, de);
    if (kind == RUN_CPU) printf("  euler conservation mass %.2e mom %.2e energy %.2e\n", dm, dp, de);
    free(u);
    free(o);
}

// Sod along each axis: compares with the exact solution, and the three
// orientations agree with each other.
static void test_sod(int kind)
{
    const uint32_t L = 128;
    const double tend = 0.2;
    const uint32_t steps = 200;
    float *res[3];
    for (int axis = 0; axis < 3; axis++) {
        uint32_t n[3] = {2, 2, 2};
        n[axis] = L;
        bm_mhd_step_params p = make_step(n[0], n[1], n[2], 1, n[0] / (double)L,
                                         n[1] / (double)L, n[2] / (double)L);
        p.gamma = 1.4f;
        p.dt = (float)(tend / steps);
        p.n_steps = steps;
        bm_mhd_bc *bcs[3] = {&p.grid.bc_x, &p.grid.bc_y, &p.grid.bc_z};
        *bcs[axis] = BM_MHD_BC_OUTFLOW;
        const size_t nc = grid_cells(&p.grid);
        float *u = malloc(nc * 20);
        res[axis] = malloc(nc * 20);
        for (size_t c = 0; c < nc; c++) {
            const uint32_t idx[3] = {(uint32_t)(c % n[0]), (uint32_t)((c / n[0]) % n[1]),
                                     (uint32_t)(c / ((size_t)n[0] * n[1]))};
            const double x = (idx[axis] + 0.5) / L;
            double w[8] = {x < 0.5 ? 1.0 : 0.125, 0, 0, 0, x < 0.5 ? 1.0 : 0.1, 0, 0, 0};
            prim_to_cons_f(w, 1.4, 0, u + c * 5);
        }
        bm_mhd_info info;
        CHECK(run_step(kind, u, NULL, res[axis], NULL, &p, 0, &info) == BM_OK, "sod status");
        double l1 = 0.0;
        for (uint32_t i = 0; i < L; i++) {
            uint32_t c3[3] = {0, 0, 0};
            c3[axis] = i;
            const size_t c = ((size_t)c3[2] * n[1] + c3[1]) * n[0] + c3[0];
            double r, uu, pp;
            exact_euler(1.0, 0.0, 1.0, 0.125, 0.0, 0.1, 1.4, ((i + 0.5) / L - 0.5) / tend, &r, &uu, &pp);
            l1 += fabs(res[axis][c * 5] - r) / L;
        }
        CHECK(l1 < 6e-3, "%s Sod axis %d density L1 %.3e", k_run_name[kind], axis, l1);
        CHECK(fabs(info.t_elapsed - tend) < 1e-5, "%s Sod t %.6f", k_run_name[kind], info.t_elapsed);
        if (kind == RUN_CPU) printf("  Sod axis %d density L1 = %.3e\n", axis, l1);
        free(u);
    }
    double diff = 0.0;
    for (uint32_t i = 0; i < L; i++) {
        for (uint32_t t = 0; t < 4; t++) {
            const uint32_t a = t & 1u, b = t >> 1;
            const size_t cx = ((size_t)b * 2 + a) * L + i;
            const size_t cy = ((size_t)b * L + i) * 2 + a;
            const size_t cz = ((size_t)i * 2 + b) * 2 + a;
            const float vx[5] = {res[0][cx * 5], res[0][cx * 5 + 1], res[0][cx * 5 + 2], res[0][cx * 5 + 3], res[0][cx * 5 + 4]};
            diff = fmax(diff, fabs(vx[0] - res[1][cy * 5]) + fabs(vx[1] - res[1][cy * 5 + 2]) + fabs(vx[4] - res[1][cy * 5 + 4]));
            diff = fmax(diff, fabs(vx[0] - res[2][cz * 5]) + fabs(vx[1] - res[2][cz * 5 + 3]) + fabs(vx[4] - res[2][cz * 5 + 4]));
        }
    }
    CHECK(diff < 1e-5, "%s Sod axis disagreement %.3e", k_run_name[kind], diff);
    for (int a = 0; a < 3; a++) free(res[a]);
}

static double phase_of(const float *field, size_t stride, uint32_t n, double k)
{
    double sc = 0.0, ss = 0.0;
    for (uint32_t i = 0; i < n; i++) {
        const double x = (i + 0.5) / n;
        sc += field[(size_t)i * stride] * cos(2.0 * TPI * k * x);
        ss += field[(size_t)i * stride] * sin(2.0 * TPI * k * x);
    }
    return atan2(sc, ss);
}

static void test_acoustic(int kind)
{
    const uint32_t N = 64;
    bm_mhd_step_params p = make_step(N, 2, 2, 1, 1.0, 2.0 / N, 2.0 / N);
    p.gamma = 1.4f;
    p.n_steps = 100;
    p.dt = 0.0025f;
    const size_t nc = grid_cells(&p.grid);
    float *u = malloc(nc * 20), *o = malloc(nc * 20);
    const double A = 1e-3, c = 1.0;
    for (size_t i = 0; i < nc; i++) {
        const double x = ((i % N) + 0.5) / N;
        const double s = sin(2.0 * TPI * x);
        double w[8] = {1.0 + A * s, c * A * s, 0, 0, 1.0 / 1.4 + A * s, 0, 0, 0};
        prim_to_cons_f(w, 1.4, 0, u + i * 5);
    }
    CHECK(run_step(kind, u, NULL, o, NULL, &p, 0, NULL) == BM_OK, "acoustic status");
    float *dr = malloc(N * 4);
    for (uint32_t i = 0; i < N; i++) dr[i] = o[i * 5] - 1.0f;
    const double ph = phase_of(dr, 1, N, 1.0);
    const double t = 0.25;
    double shift = -ph / (2.0 * TPI);
    while (shift < 0.0) shift += 1.0;
    const double speed = shift / t;
    CHECK(fabs(speed - c) < 5e-3, "%s acoustic speed %.5f", k_run_name[kind], speed);
    if (kind == RUN_CPU) printf("  acoustic phase speed %.5f (exact 1)\n", speed);
    free(dr);
    free(u);
    free(o);
}

static void sedov_init(float *u, size_t nc)
{
    for (size_t i = 0; i < nc; i++) {
        const uint32_t x = (uint32_t)(i % 24), y = (uint32_t)((i / 24) % 24), z = (uint32_t)(i / 576);
        const int hot = (x == 11 || x == 12) && (y == 11 || y == 12) && (z == 11 || z == 12);
        double w[8] = {1.0, 0, 0, 0, hot ? 1000.0 : 0.01, 0, 0, 0};
        prim_to_cons_f(w, 1.4, 0, u + i * 5);
    }
}

// A 1e5 pressure jump in a 2x2x2 cube. MUSCL-MC stays positive through the
// near-vacuum core; WENO5-Z is not positivity preserving, so a short run must
// stay positive and a long one must stop with BM_ERR_RANGE, never NaN.
static void test_sedov(int kind)
{
    const bm_mhd_recon recon[2] = {BM_MHD_RECON_MUSCL_MC, BM_MHD_RECON_WENO5Z};
    const uint32_t steps[2] = {40, 12};
    for (int c = 0; c < 2; c++) {
        bm_mhd_step_params p = make_step(24, 24, 24, 1, 1.0, 1.0, 1.0);
        p.grid.bc_x = p.grid.bc_y = p.grid.bc_z = BM_MHD_BC_OUTFLOW;
        p.recon = recon[c];
        p.gamma = 1.4f;
        p.cfl = 0.3f;
        p.n_steps = steps[c];
        const size_t nc = grid_cells(&p.grid);
        float *u = malloc(nc * 20), *o = malloc(nc * 20);
        sedov_init(u, nc);
        bm_mhd_info info;
        const bm_status st = run_step(kind, u, NULL, o, NULL, &p, 0, &info);
        CHECK(st == BM_OK, "%s Sedov recon %d status %d", k_run_name[kind], (int)recon[c], st);
        int positive = 1;
        double asym = 0.0;
        for (size_t i = 0; st == BM_OK && i < nc; i++) {
            const double r = o[i * 5];
            const double ke = 0.5 * ((double)o[i * 5 + 1] * o[i * 5 + 1] + (double)o[i * 5 + 2] * o[i * 5 + 2] +
                                     (double)o[i * 5 + 3] * o[i * 5 + 3]) / r;
            positive &= r > 0.0 && (o[i * 5 + 4] - ke) > 0.0;
            const uint32_t x = (uint32_t)(i % 24), y = (uint32_t)((i / 24) % 24), z = (uint32_t)(i / 576);
            const size_t m = ((size_t)z * 24 + y) * 24 + (23 - x);
            asym = fmax(asym, fabs(r - o[m * 5]) / r);
        }
        CHECK(positive, "%s Sedov recon %d positivity", k_run_name[kind], (int)recon[c]);
        CHECK(asym < 1e-3, "%s Sedov recon %d mirror asymmetry %.3e", k_run_name[kind], (int)recon[c], asym);
        if (kind == RUN_CPU && st == BM_OK) {
            printf("  Sedov recon %d t = %.4e, mirror asymmetry %.2e\n", (int)recon[c], info.t_elapsed, asym);
        }
        if (recon[c] == BM_MHD_RECON_WENO5Z) {
            p.n_steps = 120;
            CHECK(run_step(kind, u, NULL, o, NULL, &p, 0, NULL) == BM_ERR_RANGE, "%s Sedov WENO5-Z vacuum range",
                  k_run_name[kind]);
        }
        free(u);
        free(o);
    }
}

// ---------------------------------------------------------------------------
// 4. Ideal MHD stepper (any runner)
// ---------------------------------------------------------------------------

static void mhd_smooth_init(const bm_mhd_grid *gr, double gam, float *u, float *b)
{
    smooth_euler_init(gr, gam, u, 0.5);
    fill_face_field(gr, b, 0.3, 0.2, 0.1, az_smooth, ax_smooth);
    add_magnetic_energy(gr, u, b);
}

static void test_mhd_reference(int kind)
{
    for (int t = 0; t < 2; t++) {
        bm_mhd_step_params p = make_step(10, 12, 8, 2, 1.0, 1.0, 1.0);
        p.n_steps = 3;
        if (t == 1) {
            p.recon = BM_MHD_RECON_MUSCL_VANLEER;
            p.grid.bc_y = BM_MHD_BC_OUTFLOW;
            p.wave_speed = BM_MHD_WAVE_DAVIS;
        }
        const size_t nc = grid_cells(&p.grid), nf = grid_faces(&p.grid);
        float *u = malloc(nc * 2 * 20), *b = malloc(nf * 2 * 4);
        float *uo = malloc(nc * 2 * 20), *bo = malloc(nf * 2 * 4);
        for (int gi = 0; gi < 2; gi++) {
            mhd_smooth_init(&p.grid, p.gamma, u + (size_t)gi * nc * 5, b + (size_t)gi * nf);
        }
        bm_mhd_info info;
        const bm_status st = run_step(kind, u, b, uo, bo, &p, 1, &info);
        CHECK(st == BM_OK, "%s mhd ref status %d", k_run_name[kind], st);
        double wu = 0.0, wb = 0.0;
        for (int gi = 0; gi < 2; gi++) {
            double *ud = malloc(nc * 40), *bd = malloc(nf * 8);
            for (size_t i = 0; i < nc * 5; i++) ud[i] = u[(size_t)gi * nc * 5 + i];
            for (size_t i = 0; i < nf; i++) bd[i] = b[(size_t)gi * nf + i];
            CHECK(ref_steps(&p, 1, ud, bd, NULL) == 0, "ref mhd");
            wu = fmax(wu, rel_l2_f(uo + (size_t)gi * nc * 5, ud, nc * 5));
            wb = fmax(wb, rel_l2_f(bo + (size_t)gi * nf, bd, nf));
            free(ud);
            free(bd);
        }
        CHECK(wu < 1e-4 && wb < 1e-4, "%s mhd case %d vs double U %.3e B %.3e", k_run_name[kind], t, wu, wb);
        CHECK(info.div_b < 1e-6, "%s mhd div %.3e", k_run_name[kind], info.div_b);
        if (kind == RUN_CPU) printf("  mhd case %d vs double U %.3e B %.3e div %.2e\n", t, wu, wb, info.div_b);
        free(u);
        free(b);
        free(uo);
        free(bo);
    }
}

// Constrained transport keeps div B at machine precision; each SSPRK3 stage adds about
// one float ulp of the face magnitude.
static double div_tol(uint32_t n_steps)
{
    return fmax(1e-6, 1e-7 * 3.0 * n_steps);
}

static void test_orszag_tang(int kind)
{
    bm_mhd_step_params p = make_step(32, 32, 1, 1, 1.0, 1.0, 1.0 / 32.0);
    p.n_steps = 20;
    const size_t nc = grid_cells(&p.grid), nf = grid_faces(&p.grid);
    float *u = malloc(nc * 20), *b = malloc(nf * 4), *uo = malloc(nc * 20), *bo = malloc(nf * 4);
    const double g = 5.0 / 3.0;
    for (uint32_t j = 0; j < 32; j++)
        for (uint32_t i = 0; i < 32; i++) {
            const double x = (i + 0.5) / 32, y = (j + 0.5) / 32;
            double w[8] = {25.0 / (36.0 * TPI), -sin(2.0 * TPI * y), sin(2.0 * TPI * x), 0,
                           5.0 / (12.0 * TPI), 0, 0, 0};
            prim_to_cons_f(w, g, 0, u + ((size_t)j * 32 + i) * 5);
        }
    // B = B0 (-sin 2pi y, sin 4pi x, 0) = curl(A_z) with A_z from az_ot.
    fill_face_field(&p.grid, b, 0.0, 0.0, 0.0, az_ot, NULL);
    add_magnetic_energy(&p.grid, u, b);
    double div0 = 0.0;
    CHECK(bm_mhd_div_b_f32(b, &p.grid, &div0, NULL) == BM_OK, "div api");
    bm_mhd_info info;
    CHECK(run_step(kind, u, b, uo, bo, &p, 1, &info) == BM_OK, "%s OT status", k_run_name[kind]);
    double t0[5], t1[5], a0, a1;
    totals(u, nc, t0, &a0);
    totals(uo, nc, t1, &a1);
    const double dm = fabs(t1[0] - t0[0]) / t0[0], de = fabs(t1[4] - t0[4]) / t0[4];
    double dp = 0.0;
    for (int v = 1; v < 4; v++) dp = fmax(dp, fabs(t1[v] - t0[v]) / a0);
    double divc = 0.0;
    CHECK(bm_mhd_div_b_f32(bo, &p.grid, &divc, NULL) == BM_OK, "div api out");
    CHECK(info.div_b < div_tol(p.n_steps) && divc < div_tol(p.n_steps), "%s OT div %.3e (%.3e) start %.3e", k_run_name[kind],
          info.div_b, divc, div0);
    CHECK(dm < 1e-5 && de < 1e-5 && dp < 1e-5, "%s OT conservation m %.2e p %.2e e %.2e",
          k_run_name[kind], dm, dp, de);
    if (kind == RUN_CPU) {
        printf("  Orszag-Tang div %.2e, conservation m %.2e p %.2e e %.2e\n", info.div_b, dm, dp, de);
    }
    free(u);
    free(b);
    free(uo);
    free(bo);
}

static void test_magnetized_blast(int kind)
{
    bm_mhd_step_params p = make_step(20, 20, 20, 1, 1.0, 1.0, 1.0);
    p.n_steps = 12;
    p.cfl = 0.3f;
    const size_t nc = grid_cells(&p.grid), nf = grid_faces(&p.grid);
    float *u = malloc(nc * 20), *b = malloc(nf * 4), *uo = malloc(nc * 20), *bo = malloc(nf * 4);
    for (size_t i = 0; i < nc; i++) {
        const double x = ((i % 20) + 0.5) / 20 - 0.5, y = (((i / 20) % 20) + 0.5) / 20 - 0.5,
                     z = ((i / 400) + 0.5) / 20 - 0.5;
        const double r2 = x * x + y * y + z * z;
        double w[8] = {1.0, 0, 0, 0, r2 < 0.01 ? 10.0 : 0.1, 0, 0, 0};
        prim_to_cons_f(w, 5.0 / 3.0, 0, u + i * 5);
    }
    fill_face_field(&p.grid, b, 1.0 / sqrt(2.0), 1.0 / sqrt(2.0), 0.0, az_smooth, NULL);
    add_magnetic_energy(&p.grid, u, b);
    bm_mhd_info info;
    const bm_status st = run_step(kind, u, b, uo, bo, &p, 1, &info);
    CHECK(st == BM_OK, "%s blast status %d", k_run_name[kind], st);
    double t0[5], t1[5], a0, a1;
    totals(u, nc, t0, &a0);
    totals(uo, nc, t1, &a1);
    const double dm = fabs(t1[0] - t0[0]) / t0[0], de = fabs(t1[4] - t0[4]) / t0[4];
    CHECK(info.div_b < div_tol(p.n_steps), "%s blast div %.3e", k_run_name[kind], info.div_b);
    CHECK(dm < 1e-5 && de < 1e-5, "%s blast conservation m %.2e e %.2e", k_run_name[kind], dm, de);
    if (kind == RUN_CPU) printf("  magnetized blast div %.2e, conservation m %.2e e %.2e\n", info.div_b, dm, de);
    free(u);
    free(b);
    free(uo);
    free(bo);
}

// Circularly polarised Alfven wave along x: exact nonlinear solution moving at
// v_A = B_x / sqrt(rho) = 1.
static void test_alfven(int kind)
{
    const uint32_t N = 32;
    bm_mhd_step_params p = make_step(N, 2, 2, 1, 1.0, 2.0 / N, 2.0 / N);
    p.n_steps = 80;
    p.dt = 0.0025f;
    const size_t nc = grid_cells(&p.grid), nf = grid_faces(&p.grid);
    float *u = malloc(nc * 20), *b = calloc(nf, 4), *uo = malloc(nc * 20), *bo = malloc(nf * 4);
    const double A = 0.1;
    const size_t Ox = (size_t)(N + 1) * 4, Oy = Ox + (size_t)N * 3 * 2;
    for (size_t f = 0; f < Ox; f++) b[f] = 1.0f;
    // By, Bz on faces are cell averages along x of A sin / A cos.
    for (uint32_t k = 0; k < 2; k++)
        for (uint32_t j = 0; j <= 2; j++)
            for (uint32_t i = 0; i < N; i++) {
                const double x0 = (double)i / N, x1 = (double)(i + 1) / N;
                b[Ox + ((size_t)k * 3 + j) * N + i] =
                    (float)(A * (cos(2.0 * TPI * x0) - cos(2.0 * TPI * x1)) * N / (2.0 * TPI));
            }
    for (uint32_t k = 0; k <= 2; k++)
        for (uint32_t j = 0; j < 2; j++)
            for (uint32_t i = 0; i < N; i++) {
                const double x0 = (double)i / N, x1 = (double)(i + 1) / N;
                b[Oy + ((size_t)k * 2 + j) * N + i] =
                    (float)(A * (sin(2.0 * TPI * x1) - sin(2.0 * TPI * x0)) * N / (2.0 * TPI));
            }
    for (size_t c = 0; c < nc; c++) {
        const uint32_t i = (uint32_t)(c % N);
        const double x0 = (double)i / N, x1 = (double)(i + 1) / N;
        const double sa = (cos(2.0 * TPI * x0) - cos(2.0 * TPI * x1)) * N / (2.0 * TPI);
        const double ca = (sin(2.0 * TPI * x1) - sin(2.0 * TPI * x0)) * N / (2.0 * TPI);
        double w[8] = {1.0, 0.0, -A * sa, -A * ca, 0.1, 0, 0, 0};
        prim_to_cons_f(w, 5.0 / 3.0, 0, u + c * 5);
    }
    add_magnetic_energy(&p.grid, u, b);
    bm_mhd_info info;
    CHECK(run_step(kind, u, b, uo, bo, &p, 1, &info) == BM_OK, "%s alfven status", k_run_name[kind]);
    float *by = malloc(N * 4);
    for (uint32_t i = 0; i < N; i++) by[i] = bo[Ox + i];
    const double ph = phase_of(by, 1, N, 1.0);
    const double t = 0.2;
    double shift = -ph / (2.0 * TPI);
    while (shift < 0.0) shift += 1.0;
    const double speed = shift / t;
    CHECK(fabs(speed - 1.0) < 1e-2, "%s Alfven speed %.5f", k_run_name[kind], speed);
    CHECK(info.div_b < 1e-6, "%s Alfven div %.3e", k_run_name[kind], info.div_b);
    if (kind == RUN_CPU) printf("  Alfven phase speed %.5f (exact 1), div %.2e\n", speed, info.div_b);
    free(by);
    free(u);
    free(b);
    free(uo);
    free(bo);
}

static void test_brio_wu(int kind)
{
    const uint32_t N = 96;
    bm_mhd_step_params p = make_step(N, 2, 2, 1, 1.0, 2.0 / N, 2.0 / N);
    p.grid.bc_x = BM_MHD_BC_OUTFLOW;
    p.gamma = 2.0f;
    p.n_steps = 25;
    p.dt = 0.001f;
    const size_t nc = grid_cells(&p.grid), nf = grid_faces(&p.grid);
    float *u = malloc(nc * 20), *b = malloc(nf * 4), *uo = malloc(nc * 20), *bo = malloc(nf * 4);
    const size_t Ox = (size_t)(N + 1) * 4, Oy = Ox + (size_t)N * 3 * 2;
    for (size_t f = 0; f < Ox; f++) b[f] = 0.75f;
    for (size_t f = Ox; f < Oy; f++) b[f] = (f - Ox) % N < N / 2 ? 1.0f : -1.0f;
    for (size_t f = Oy; f < nf; f++) b[f] = 0.0f;
    for (size_t c = 0; c < nc; c++) {
        const int left = (c % N) < N / 2;
        double w[8] = {left ? 1.0 : 0.125, 0, 0, 0, left ? 1.0 : 0.1, 0, 0, 0};
        prim_to_cons_f(w, 2.0, 0, u + c * 5);
    }
    add_magnetic_energy(&p.grid, u, b);
    CHECK(run_step(kind, u, b, uo, bo, &p, 1, NULL) == BM_OK, "%s Brio-Wu status", k_run_name[kind]);
    double *ud = malloc(nc * 40), *bd = malloc(nf * 8);
    for (size_t i = 0; i < nc * 5; i++) ud[i] = u[i];
    for (size_t i = 0; i < nf; i++) bd[i] = b[i];
    CHECK(ref_steps(&p, 1, ud, bd, NULL) == 0, "ref Brio-Wu");
    const double ru = rel_l2_f(uo, ud, nc * 5), rb = rel_l2_f(bo, bd, nf);
    int bx_same = 1;
    for (size_t f = 0; f < Ox; f++) bx_same &= bo[f] == 0.75f;
    CHECK(ru < 1e-4 && rb < 1e-4, "%s Brio-Wu vs double U %.3e B %.3e", k_run_name[kind], ru, rb);
    CHECK(bx_same, "%s Brio-Wu Bx faces changed", k_run_name[kind]);
    if (kind == RUN_CPU) printf("  Brio-Wu vs double U %.3e B %.3e, Bx bitwise kept\n", ru, rb);
    free(ud);
    free(bd);
    free(u);
    free(b);
    free(uo);
    free(bo);
}

// ---------------------------------------------------------------------------
// Error priority: NONFINITE beats RANGE wherever they appear.
// ---------------------------------------------------------------------------

static void test_error_priority(int kind)
{
    {
        const uint32_t n = 300;
        float *ul = malloc(n * 32), *ur = malloc(n * 32), *f = malloc(n * 32);
        for (int mhd = 0; mhd < 2; mhd++) {
            const uint32_t nv = mhd ? 8u : 5u;
            riemann_batch(n, mhd, ul, ur);
            bm_mhd_riemann_params p = {n, mhd ? BM_MHD_HLLD : BM_MHD_HLLC, 0, 1.4f, 0, 0};
            ul[3 * nv] = -1.0f;
            CHECK(run_riemann(kind, ul, ur, f, &p, NULL) == BM_ERR_RANGE, "%s riemann range", k_run_name[kind]);
            ur[250 * nv + 2] = NAN;
            CHECK(run_riemann(kind, ul, ur, f, &p, NULL) == BM_ERR_NONFINITE, "%s riemann nf", k_run_name[kind]);
        }
        free(ul);
        free(ur);
        free(f);
    }
    {
        bm_mhd_reconstruct_params p = {6, 4, 3, 2, 1, BM_MHD_RECON_WENO5Z, BM_MHD_BC_PERIODIC, 0u, 0, 0};
        float q[144], l[180], r[180];
        for (int i = 0; i < 144; i++) q[i] = 1.0f + 0.01f * (float)i;
        q[100] = INFINITY;
        CHECK(run_recon(kind, q, l, r, &p, NULL) == BM_ERR_NONFINITE, "%s recon nf", k_run_name[kind]);
        q[100] = 1.0e30f;
        q[101] = -1.0e30f;
        CHECK(run_recon(kind, q, l, r, &p, NULL) == BM_OK, "%s recon huge ok", k_run_name[kind]);
    }
    for (int mhd = 0; mhd < 2; mhd++) {
        bm_mhd_step_params p = make_step(8, 6, 4, 3, 1.0, 1.0, 1.0);
        p.n_steps = 2;
        const size_t nc = grid_cells(&p.grid), nf = grid_faces(&p.grid);
        float *u = malloc(nc * 3 * 20), *b = malloc(nf * 3 * 4), *uo = malloc(nc * 3 * 20), *bo = malloc(nf * 3 * 4);
        for (int gi = 0; gi < 3; gi++) {
            if (mhd) {
                mhd_smooth_init(&p.grid, p.gamma, u + (size_t)gi * nc * 5, b + (size_t)gi * nf);
            } else {
                smooth_euler_init(&p.grid, p.gamma, u + (size_t)gi * nc * 5, gi);
            }
        }
        CHECK(run_step(kind, u, b, uo, bo, &p, mhd, NULL) == BM_OK, "%s clean", k_run_name[kind]);
        // Finite valid inputs that overflow during RK stages must report
        // BM_ERR_RANGE rather than BM_ERR_NONFINITE.
        {
            bm_mhd_step_params pov = p;
            pov.dt = 1.0e35f;
            pov.n_steps = 1;
            CHECK(run_step(kind, u, b, uo, bo, &pov, mhd, NULL) == BM_ERR_RANGE,
                  "%s step stage overflow range mhd=%d", k_run_name[kind], mhd);
        }
        // Uniform finite state whose elapsed time overflows float32 must report
        // BM_ERR_RANGE whether info is NULL or non-NULL.
        if (!mhd) {
            bm_mhd_step_params pt = make_step(4, 4, 4, 1, 1.0, 1.0, 1.0);
            pt.dt = 1.0e38f;
            pt.n_steps = 4;
            const size_t uc = grid_cells(&pt.grid);
            float *uu = malloc(uc * 20), *uo2 = malloc(uc * 20);
            double w[8] = {1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0};
            for (size_t i = 0; i < uc; i++) prim_to_cons_f(w, pt.gamma, 0, uu + i * 5);
            bm_mhd_info tin;
            CHECK(run_step(kind, uu, NULL, uo2, NULL, &pt, 0, NULL) == BM_ERR_RANGE,
                  "%s step t_elapsed overflow null info", k_run_name[kind]);
            CHECK(run_step(kind, uu, NULL, uo2, NULL, &pt, 0, &tin) == BM_ERR_RANGE,
                  "%s step t_elapsed overflow nonnull info", k_run_name[kind]);
            free(uu);
            free(uo2);
        }
        u[7 * 5] = -0.5f; // negative density in member 0
        CHECK(run_step(kind, u, b, uo, bo, &p, mhd, NULL) == BM_ERR_RANGE, "%s step range mhd=%d",
              k_run_name[kind], mhd);
        if (mhd) {
            b[2 * nf + 15] = NAN; // non-finite x face of member 2
        } else {
            u[2 * nc * 5 + 33] = NAN;
        }
        CHECK(run_step(kind, u, b, uo, bo, &p, mhd, NULL) == BM_ERR_NONFINITE,
              "%s step nonfinite after range mhd=%d", k_run_name[kind], mhd);
        free(u);
        free(b);
        free(uo);
        free(bo);
    }
}

// ---------------------------------------------------------------------------
// In-place stepping (u_out == u_in, b_out == b_in) matches the out-of-place run
// ---------------------------------------------------------------------------

static void test_cpu_in_place(void)
{
    bm_mhd_step_params p = make_step(9, 7, 6, 2, 1.0, 1.0, 1.0);
    p.n_steps = 3;
    const size_t nc = grid_cells(&p.grid), nf = grid_faces(&p.grid);
    float *u = malloc(nc * 40), *b = malloc(nf * 8), *uo = malloc(nc * 40), *bo = malloc(nf * 8);
    for (int gi = 0; gi < 2; gi++) mhd_smooth_init(&p.grid, p.gamma, u + (size_t)gi * nc * 5, b + (size_t)gi * nf);
    CHECK(bm_cpu_mhd_step_f32(u, b, uo, bo, &p, NULL) == BM_OK, "out of place");
    CHECK(bm_cpu_mhd_step_f32(u, b, u, b, &p, NULL) == BM_OK, "in place");
    CHECK(memcmp(u, uo, nc * 40) == 0 && memcmp(b, bo, nf * 8) == 0, "in-place differs");
    free(u);
    free(b);
    free(uo);
    free(bo);
}

// ---------------------------------------------------------------------------
// Concurrency: four CPU callers at once
// ---------------------------------------------------------------------------

typedef struct cpu_thr {
    int id;
    int ok;
} cpu_thr;

static void *cpu_worker(void *arg)
{
    cpu_thr *t = (cpu_thr *)arg;
    bm_mhd_step_params p = make_step(10, 8, 6, 1, 1.0, 1.0, 1.0);
    p.n_steps = 2;
    p.threads = 4;
    const size_t nc = grid_cells(&p.grid), nf = grid_faces(&p.grid);
    float *u = malloc(nc * 20), *b = malloc(nf * 4), *o1 = malloc(nc * 20), *o2 = malloc(nc * 20),
          *bo = malloc(nf * 4);
    mhd_smooth_init(&p.grid, p.gamma, u, b);
    t->ok = 1;
    for (int r = 0; r < 3; r++) {
        if (t->id & 1) {
            t->ok &= bm_cpu_mhd_step_f32(u, b, o1, bo, &p, NULL) == BM_OK;
            t->ok &= bm_cpu_mhd_step_f32(u, b, o2, bo, &p, NULL) == BM_OK;
        } else {
            t->ok &= bm_cpu_mhd_euler_step_f32(u, o1, &p, NULL) == BM_OK;
            t->ok &= bm_cpu_mhd_euler_step_f32(u, o2, &p, NULL) == BM_OK;
        }
        t->ok &= memcmp(o1, o2, nc * 20) == 0;
    }
    free(u);
    free(b);
    free(o1);
    free(o2);
    free(bo);
    return NULL;
}

static void test_cpu_concurrency(void)
{
    pthread_t th[4];
    cpu_thr t[4];
    for (int i = 0; i < 4; i++) {
        t[i].id = i;
        t[i].ok = 0;
        pthread_create(&th[i], NULL, cpu_worker, &t[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(t[i].ok, "cpu thread %d", i);
    }
}

static void run_physics(int kind)
{
    test_riemann_reference(kind);
    test_riemann_properties(kind);
    test_reconstruct(kind);
    test_euler_reference(kind);
    test_euler_conservation(kind);
    test_sod(kind);
    test_acoustic(kind);
    test_sedov(kind);
    test_mhd_reference(kind);
    test_orszag_tang(kind);
    test_magnetized_blast(kind);
    test_alfven(kind);
    test_brio_wu(kind);
    test_error_priority(kind);
}

// ---------------------------------------------------------------------------
// Hardware-only checks
// ---------------------------------------------------------------------------

static id<MTLBuffer> priv_copy(id<MTLDevice> dev, id<MTLCommandQueue> q,
                               const void *src, size_t len)
{
    id<MTLBuffer> sh = [dev newBufferWithBytes:src length:len options:0];
    id<MTLBuffer> pv = [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:sh sourceOffset:0 toBuffer:pv destinationOffset:0 size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return pv;
}

static void priv_read(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLBuffer> pv,
                      void *dst, size_t len)
{
    id<MTLBuffer> sh = [dev newBufferWithLength:len options:0];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pv sourceOffset:0 toBuffer:sh destinationOffset:0 size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, sh.contents, len);
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mhd *ctxs[4] = {NULL, NULL, NULL, NULL};
    const bm_mhd_mode modes[4] = {BM_MHD_GPU, BM_MHD_AUTO, BM_MHD_CPU, BM_MHD_HETERO};
    for (int m = 0; m < 4; m++) {
        CHECK(bm_gpu_mhd_create((__bridge void *)dev, (__bridge void *)q, modes[m], &ctxs[m], NULL, 0) == BM_OK,
              "create %d", m);
    }
    const uint32_t n = 1000;
    float *ul = malloc(n * 32), *ur = malloc(n * 32), *fc = malloc(n * 32), *fg = malloc(n * 32);
    riemann_batch(n, 1, ul, ur);
    bm_mhd_riemann_params rp = {n, BM_MHD_HLLD, BM_MHD_WAVE_EINFELDT, 5.0f / 3.0f, 0, 0};
    CHECK(bm_cpu_mhd_riemann_f32(ul, ur, fc, &rp, NULL) == BM_OK, "cpu ref");
    id<MTLBuffer> pl = priv_copy(dev, q, ul, n * 32), pr = priv_copy(dev, q, ur, n * 32);
    id<MTLBuffer> pf = [dev newBufferWithLength:n * 32 options:MTLResourceStorageModePrivate];
    for (int m = 0; m < 4; m++) {
        const bm_status st = bm_gpu_mhd_riemann_f32(ctxs[m], (__bridge void *)pl, (__bridge void *)pr,
                                                    (__bridge void *)pf, &rp, NULL);
        if (m < 2) {
            CHECK(st == BM_OK, "private riemann mode %d st %d", m, st);
            priv_read(dev, q, pf, fg, n * 32);
            CHECK(rel_l2_ff(fg, fc, n * 8) < 1e-6, "private riemann mode %d", m);
        } else {
            CHECK(st == BM_ERR_ARG, "private riemann mode %d must be ARG, got %d", m, st);
        }
    }
    // Steppers with private buffers.
    bm_mhd_step_params p = make_step(8, 8, 8, 2, 1.0, 1.0, 1.0);
    p.n_steps = 2;
    const size_t nc = grid_cells(&p.grid), nf = grid_faces(&p.grid);
    float *u = malloc(nc * 40), *b = malloc(nf * 8), *uc = malloc(nc * 40), *bc = malloc(nf * 8);
    float *ug = malloc(nc * 40), *bg = malloc(nf * 8);
    for (int gi = 0; gi < 2; gi++) mhd_smooth_init(&p.grid, p.gamma, u + (size_t)gi * nc * 5, b + (size_t)gi * nf);
    CHECK(bm_cpu_mhd_step_f32(u, b, uc, bc, &p, NULL) == BM_OK, "cpu mhd ref");
    id<MTLBuffer> pu = priv_copy(dev, q, u, nc * 40), pb = priv_copy(dev, q, b, nf * 8);
    id<MTLBuffer> puo = [dev newBufferWithLength:nc * 40 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pbo = [dev newBufferWithLength:nf * 8 options:MTLResourceStorageModePrivate];
    for (int m = 0; m < 4; m++) {
        const bm_status st = bm_gpu_mhd_step_f32(ctxs[m], (__bridge void *)pu, (__bridge void *)pb,
                                                 (__bridge void *)puo, (__bridge void *)pbo, &p, NULL);
        if (m < 2) {
            CHECK(st == BM_OK, "private mhd mode %d st %d", m, st);
            priv_read(dev, q, puo, ug, nc * 40);
            priv_read(dev, q, pbo, bg, nf * 8);
            CHECK(rel_l2_ff(ug, uc, nc * 10) < 1e-5 && rel_l2_ff(bg, bc, nf * 2) < 1e-5,
                  "private mhd mode %d", m);
        } else {
            CHECK(st == BM_ERR_ARG, "private mhd mode %d must be ARG, got %d", m, st);
        }
        const bm_status se = bm_gpu_mhd_euler_step_f32(ctxs[m], (__bridge void *)pu,
                                                       (__bridge void *)puo, &p, NULL);
        CHECK(m < 2 ? se == BM_OK : se == BM_ERR_ARG, "private euler mode %d st %d", m, se);
    }
    // Recon private.
    bm_mhd_reconstruct_params cp = {16, 8, 4, 5, 2, BM_MHD_RECON_WENO5Z, BM_MHD_BC_OUTFLOW, 0u, 0, 0};
    const size_t qn = 16u * 8u * 4u * 5u, fn = (size_t)bm_mhd_recon_face_count(&cp) * 5u;
    float *qq = malloc(qn * 4), *lc = malloc(fn * 4), *rc = malloc(fn * 4), *lg = malloc(fn * 4);
    for (size_t i = 0; i < qn; i++) qq[i] = (float)urand();
    CHECK(bm_cpu_mhd_reconstruct_f32(qq, lc, rc, &cp, NULL) == BM_OK, "cpu recon");
    id<MTLBuffer> pq = priv_copy(dev, q, qq, qn * 4);
    id<MTLBuffer> pql = [dev newBufferWithLength:fn * 4 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pqr = [dev newBufferWithLength:fn * 4 options:MTLResourceStorageModePrivate];
    for (int m = 0; m < 4; m++) {
        const bm_status st = bm_gpu_mhd_reconstruct_f32(ctxs[m], (__bridge void *)pq, (__bridge void *)pql,
                                                        (__bridge void *)pqr, &cp, NULL);
        CHECK(m < 2 ? st == BM_OK : st == BM_ERR_ARG, "private recon mode %d st %d", m, st);
        if (m < 2) {
            priv_read(dev, q, pql, lg, fn * 4);
            CHECK(rel_l2_ff(lg, lc, fn) < 1e-6, "private recon mode %d", m);
        }
    }
    // AUTO with a tiny shared problem runs on the CPU.
    {
        bm_mhd_riemann_params small = {16, BM_MHD_HLLD, BM_MHD_WAVE_EINFELDT, 5.0f / 3.0f, 0, 0};
        id<MTLBuffer> a = [dev newBufferWithBytes:ul length:16 * 32 options:0];
        id<MTLBuffer> c = [dev newBufferWithBytes:ur length:16 * 32 options:0];
        id<MTLBuffer> o = [dev newBufferWithLength:16 * 32 options:0];
        bm_mhd_info info;
        CHECK(bm_gpu_mhd_riemann_f32(ctxs[1], (__bridge void *)a, (__bridge void *)c, (__bridge void *)o,
                                     &small, &info) == BM_OK && info.cpu_items == 16u,
              "auto small runs on cpu");
    }
    for (int m = 0; m < 4; m++) bm_gpu_mhd_free(ctxs[m]);
    free(ul);
    free(ur);
    free(fc);
    free(fg);
    free(u);
    free(b);
    free(uc);
    free(bc);
    free(ug);
    free(bg);
    free(qq);
    free(lc);
    free(rc);
    free(lg);
}

// One command buffer chains all four encoders with 4-byte offsets; the bytes
// on both sides of every output must keep their 0xA5 canaries.
static void test_hw_encode_chain(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mhd *ctx = NULL;
    CHECK(bm_gpu_mhd_create((__bridge void *)dev, (__bridge void *)q, BM_MHD_GPU, &ctx, NULL, 0) == BM_OK,
          "create");
    const size_t off4 = 4u;
    const uint32_t n = 777;
    float *ul = malloc(n * 32), *ur = malloc(n * 32), *fc = malloc(n * 32);
    riemann_batch(n, 1, ul, ur);
    bm_mhd_riemann_params rp = {n, BM_MHD_HLLD, BM_MHD_WAVE_DAVIS, 5.0f / 3.0f, 0, 0};
    CHECK(bm_cpu_mhd_riemann_f32(ul, ur, fc, &rp, NULL) == BM_OK, "cpu riemann");

    bm_mhd_reconstruct_params cp = {9, 7, 5, 4, 0, BM_MHD_RECON_MUSCL_MC, BM_MHD_BC_REFLECT, 2u, 0, 0};
    const size_t qn = 9u * 7u * 5u * 4u, fn = (size_t)bm_mhd_recon_face_count(&cp) * 4u;
    float *qq = malloc(qn * 4), *lc = malloc(fn * 4), *rc = malloc(fn * 4);
    for (size_t i = 0; i < qn; i++) qq[i] = (float)(urand() - 0.3);
    CHECK(bm_cpu_mhd_reconstruct_f32(qq, lc, rc, &cp, NULL) == BM_OK, "cpu recon");

    bm_mhd_step_params ep = make_step(10, 9, 8, 2, 1.0, 1.0, 1.0);
    ep.n_steps = 2;
    ep.grid.bc_y = BM_MHD_BC_REFLECT;
    const size_t enc_c = grid_cells(&ep.grid);
    float *eu = malloc(enc_c * 40), *euc = malloc(enc_c * 40);
    smooth_euler_init(&ep.grid, ep.gamma, eu, 0.0);
    smooth_euler_init(&ep.grid, ep.gamma, eu + enc_c * 5, 0.7);
    bm_mhd_info einfo;
    CHECK(bm_cpu_mhd_euler_step_f32(eu, euc, &ep, &einfo) == BM_OK, "cpu euler");

    bm_mhd_step_params mp = make_step(8, 10, 6, 2, 1.0, 1.0, 1.0);
    mp.n_steps = 2;
    const size_t mc = grid_cells(&mp.grid), mf = grid_faces(&mp.grid);
    float *mu = malloc(mc * 40), *mb = malloc(mf * 8), *muc = malloc(mc * 40), *mbc = malloc(mf * 8);
    for (int gi = 0; gi < 2; gi++) mhd_smooth_init(&mp.grid, mp.gamma, mu + (size_t)gi * mc * 5, mb + (size_t)gi * mf);
    bm_mhd_info minfo;
    CHECK(bm_cpu_mhd_step_f32(mu, mb, muc, mbc, &mp, &minfo) == BM_OK, "cpu mhd");

    // Buffers: [canary 4][data][canary 64]
    const size_t lens[12] = {n * 32, n * 32, n * 32, qn * 4, fn * 4, fn * 4,
                             enc_c * 40, enc_c * 40, mc * 40, mf * 8, mc * 40, mf * 8};
    id<MTLBuffer> bufs[12];
    for (int i = 0; i < 12; i++) {
        bufs[i] = [dev newBufferWithLength:lens[i] + off4 + 64 options:0];
        memset(bufs[i].contents, 0xA5, lens[i] + off4 + 64);
    }
    memcpy((char *)bufs[0].contents + off4, ul, n * 32);
    memcpy((char *)bufs[1].contents + off4, ur, n * 32);
    memcpy((char *)bufs[3].contents + off4, qq, qn * 4);
    memcpy((char *)bufs[6].contents + off4, eu, enc_c * 40);
    memcpy((char *)bufs[8].contents + off4, mu, mc * 40);
    memcpy((char *)bufs[9].contents + off4, mb, mf * 8);
    id<MTLBuffer> sum = [dev newBufferWithLength:off4 + 4 * 16 + 64 options:0];
    memset(sum.contents, 0xA5, off4 + 4 * 16 + 64);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_mhd_riemann_f32_encode(ctx, (__bridge void *)cb, (__bridge void *)bufs[0], off4,
                                        (__bridge void *)bufs[1], off4, (__bridge void *)bufs[2], off4,
                                        (__bridge void *)sum, off4, &rp) == BM_OK,
          "encode riemann");
    CHECK(bm_gpu_mhd_reconstruct_f32_encode(ctx, (__bridge void *)cb, (__bridge void *)bufs[3], off4,
                                            (__bridge void *)bufs[4], off4, (__bridge void *)bufs[5], off4,
                                            (__bridge void *)sum, off4 + 16, &cp) == BM_OK,
          "encode recon");
    CHECK(bm_gpu_mhd_euler_step_f32_encode(ctx, (__bridge void *)cb, (__bridge void *)bufs[6], off4,
                                           (__bridge void *)bufs[7], off4, (__bridge void *)sum, off4 + 32,
                                           &ep) == BM_OK,
          "encode euler");
    CHECK(bm_gpu_mhd_step_f32_encode(ctx, (__bridge void *)cb, (__bridge void *)bufs[8], off4,
                                     (__bridge void *)bufs[9], off4, (__bridge void *)bufs[10], off4,
                                     (__bridge void *)bufs[11], off4, (__bridge void *)sum, off4 + 48,
                                     &mp) == BM_OK,
          "encode mhd");
    // Rejected overlaps and misalignment never touch the command buffer.
    CHECK(bm_gpu_mhd_riemann_f32_encode(ctx, (__bridge void *)cb, (__bridge void *)bufs[0], off4,
                                        (__bridge void *)bufs[1], off4, (__bridge void *)bufs[0], off4,
                                        NULL, 0, &rp) == BM_ERR_ARG,
          "overlap rejected");
    CHECK(bm_gpu_mhd_riemann_f32_encode(ctx, (__bridge void *)cb, (__bridge void *)bufs[0], 2,
                                        (__bridge void *)bufs[1], off4, (__bridge void *)bufs[2], off4,
                                        NULL, 0, &rp) == BM_ERR_ARG,
          "misaligned rejected");
    CHECK(bm_gpu_mhd_step_f32_encode(ctx, (__bridge void *)cb, (__bridge void *)bufs[8], off4,
                                     (__bridge void *)bufs[9], off4, (__bridge void *)bufs[9], off4,
                                     (__bridge void *)bufs[11], off4, NULL, 0, &mp) == BM_ERR_ARG,
          "u_out over b_in rejected");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chain completed");
    const float *s = (const float *)((const char *)sum.contents + off4);
    CHECK(s[3] == 0.0f && s[7] == 0.0f && s[11] == 0.0f && s[15] == 0.0f, "summary statuses %g %g %g %g",
          s[3], s[7], s[11], s[15]);
    CHECK(fabs(s[8] - einfo.t_elapsed) < 1e-5 * einfo.t_elapsed, "euler summary t");
    CHECK(s[14] < 1e-6 && fabs(s[12] - minfo.t_elapsed) < 1e-5 * minfo.t_elapsed, "mhd summary t/div");
    CHECK(rel_l2_ff((const float *)((const char *)bufs[2].contents + off4), fc, n * 8) < 1e-6, "riemann out");
    CHECK(rel_l2_ff((const float *)((const char *)bufs[4].contents + off4), lc, fn) < 1e-6, "recon left");
    CHECK(rel_l2_ff((const float *)((const char *)bufs[5].contents + off4), rc, fn) < 1e-6, "recon right");
    CHECK(rel_l2_ff((const float *)((const char *)bufs[7].contents + off4), euc, enc_c * 10) < 1e-5, "euler out");
    CHECK(rel_l2_ff((const float *)((const char *)bufs[10].contents + off4), muc, mc * 10) < 1e-5, "mhd u out");
    CHECK(rel_l2_ff((const float *)((const char *)bufs[11].contents + off4), mbc, mf * 2) < 1e-5, "mhd b out");
    int canaries = 1;
    for (int i = 0; i < 12; i++) {
        const unsigned char *c = (const unsigned char *)bufs[i].contents;
        for (size_t k = 0; k < off4; k++) canaries &= c[k] == 0xA5;
        for (size_t k = 0; k < 64; k++) canaries &= c[off4 + lens[i] + k] == 0xA5;
    }
    const unsigned char *sc = (const unsigned char *)sum.contents;
    for (size_t k = 0; k < off4; k++) canaries &= sc[k] == 0xA5;
    for (size_t k = 0; k < 64; k++) canaries &= sc[off4 + 64 + k] == 0xA5;
    CHECK(canaries, "0xA5 canaries overwritten");

    // In-place encode: u_out == u_in and b_out == b_in at the same offset.
    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK(bm_gpu_mhd_step_f32_encode(ctx, (__bridge void *)cb2, (__bridge void *)bufs[8], off4,
                                     (__bridge void *)bufs[9], off4, (__bridge void *)bufs[8], off4,
                                     (__bridge void *)bufs[9], off4, NULL, 0, &mp) == BM_OK,
          "in-place encode");
    [cb2 commit];
    [cb2 waitUntilCompleted];
    CHECK(rel_l2_ff((const float *)((const char *)bufs[8].contents + off4), muc, mc * 10) < 1e-5 &&
              rel_l2_ff((const float *)((const char *)bufs[9].contents + off4), mbc, mf * 2) < 1e-5,
          "in-place encode result");
    bm_gpu_mhd_free(ctx);
    free(ul);
    free(ur);
    free(fc);
    free(qq);
    free(lc);
    free(rc);
    free(eu);
    free(euc);
    free(mu);
    free(mb);
    free(muc);
    free(mbc);
}

static void test_hw_hetero_splits(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mhd *ctx = NULL;
    CHECK(bm_gpu_mhd_create((__bridge void *)dev, (__bridge void *)q, BM_MHD_HETERO, &ctx, NULL, 0) == BM_OK,
          "create hetero");
    CHECK(bm_gpu_mhd_set_split(ctx, 1.0f) == BM_ERR_ARG && bm_gpu_mhd_set_split(ctx, -0.1f) == BM_ERR_ARG &&
              bm_gpu_mhd_set_split(NULL, 0.5f) == BM_ERR_ARG,
          "set_split range");
    const uint32_t n = 20000;
    float *ul = malloc(n * 20), *ur = malloc(n * 20), *fc = malloc(n * 20);
    riemann_batch(n, 0, ul, ur);
    bm_mhd_riemann_params rp = {n, BM_MHD_HLLC, BM_MHD_WAVE_EINFELDT, 5.0f / 3.0f, 0, 0};
    CHECK(bm_cpu_mhd_riemann_f32(ul, ur, fc, &rp, NULL) == BM_OK, "cpu");
    id<MTLBuffer> a = [dev newBufferWithBytes:ul length:n * 20 options:0];
    id<MTLBuffer> b = [dev newBufferWithBytes:ur length:n * 20 options:0];
    id<MTLBuffer> o = [dev newBufferWithLength:n * 20 options:0];
    const float fr[2] = {0.01f, 0.99f};
    for (int k = 0; k < 2; k++) {
        CHECK(bm_gpu_mhd_set_split(ctx, fr[k]) == BM_OK, "set split");
        bm_mhd_info info;
        memset(o.contents, 0, n * 20);
        CHECK(bm_gpu_mhd_riemann_f32(ctx, (__bridge void *)a, (__bridge void *)b, (__bridge void *)o, &rp, &info) ==
                  BM_OK,
              "split run");
        CHECK(info.gpu_items % 32u == 0u && info.gpu_items > 0u && info.cpu_items > 0u &&
                  info.gpu_items + info.cpu_items == n,
              "split %.2f items %u/%u", fr[k], info.gpu_items, info.cpu_items);
        CHECK(rel_l2_ff(o.contents, fc, n * 5) < 1e-6, "split result");
    }
    CHECK(bm_gpu_mhd_set_split(ctx, 0.0f) == BM_OK, "adaptive");
    int ok = 1;
    for (int call = 0; call < 66; call++) {
        bm_mhd_info info;
        bm_mhd_info *ip = (call % 3 == 0) ? &info : NULL;
        ok &= bm_gpu_mhd_riemann_f32(ctx, (__bridge void *)a, (__bridge void *)b, (__bridge void *)o, &rp, ip) ==
              BM_OK;
        if (ip != NULL) ok &= info.gpu_items + info.cpu_items == n;
    }
    CHECK(ok && rel_l2_ff(o.contents, fc, n * 5) < 1e-6, "66 adaptive calls");
    // Ensemble stepping splits by member; 66 adaptive calls.
    bm_mhd_step_params p = make_step(8, 8, 8, 6, 1.0, 1.0, 1.0);
    p.n_steps = 1;
    const size_t nc = grid_cells(&p.grid), nf = grid_faces(&p.grid);
    float *u = malloc(nc * 6 * 20), *bf = malloc(nf * 6 * 4), *uc = malloc(nc * 6 * 20), *bc = malloc(nf * 6 * 4);
    for (int gi = 0; gi < 6; gi++) mhd_smooth_init(&p.grid, p.gamma, u + (size_t)gi * nc * 5, bf + (size_t)gi * nf);
    CHECK(bm_cpu_mhd_step_f32(u, bf, uc, bc, &p, NULL) == BM_OK, "cpu ensemble");
    id<MTLBuffer> bu = [dev newBufferWithBytes:u length:nc * 6 * 20 options:0];
    id<MTLBuffer> bb = [dev newBufferWithBytes:bf length:nf * 6 * 4 options:0];
    id<MTLBuffer> buo = [dev newBufferWithLength:nc * 6 * 20 options:0];
    id<MTLBuffer> bbo = [dev newBufferWithLength:nf * 6 * 4 options:0];
    ok = 1;
    uint32_t saw_split = 0;
    for (int call = 0; call < 66; call++) {
        bm_mhd_info info;
        ok &= bm_gpu_mhd_step_f32(ctx, (__bridge void *)bu, (__bridge void *)bb, (__bridge void *)buo,
                                  (__bridge void *)bbo, &p, &info) == BM_OK;
        ok &= info.gpu_items + info.cpu_items == 6u;
        if (info.gpu_items > 0u && info.cpu_items > 0u) saw_split++;
    }
    CHECK(ok, "66 ensemble calls");
    CHECK(rel_l2_ff(buo.contents, uc, nc * 30) < 1e-5 && rel_l2_ff(bbo.contents, bc, nf * 6) < 1e-5,
          "ensemble hetero result");
    printf("  hetero ensemble: %u of 66 calls split across CPU and GPU\n", saw_split);
    bm_gpu_mhd_free(ctx);
    free(ul);
    free(ur);
    free(fc);
    free(u);
    free(bf);
    free(uc);
    free(bc);
}

typedef struct gpu_thr {
    bm_gpu_mhd *ctx;
    id<MTLDevice> __unsafe_unretained dev;
    id<MTLCommandQueue> __unsafe_unretained q;
    int id;
    int ok;
} gpu_thr;

static void *gpu_worker(void *arg)
{
    gpu_thr *t = (gpu_thr *)arg;
    @autoreleasepool {
        bm_mhd_step_params p = make_step(8, 6, 6, 3, 1.0, 1.0, 1.0);
        p.n_steps = 1;
        const size_t nc = grid_cells(&p.grid), nf = grid_faces(&p.grid);
        float *u = malloc(nc * 60), *b = malloc(nf * 12), *uc = malloc(nc * 60), *bc = malloc(nf * 12);
        for (int gi = 0; gi < 3; gi++) mhd_smooth_init(&p.grid, p.gamma, u + (size_t)gi * nc * 5, b + (size_t)gi * nf);
        t->ok = bm_cpu_mhd_step_f32(u, b, uc, bc, &p, NULL) == BM_OK;
        id<MTLBuffer> bu = [t->dev newBufferWithBytes:u length:nc * 60 options:0];
        id<MTLBuffer> bb = [t->dev newBufferWithBytes:b length:nf * 12 options:0];
        id<MTLBuffer> buo = [t->dev newBufferWithLength:nc * 60 options:0];
        id<MTLBuffer> bbo = [t->dev newBufferWithLength:nf * 12 options:0];
        for (int r = 0; r < 4; r++) {
            if ((t->id + r) & 1) {
                t->ok &= bm_gpu_mhd_step_f32(t->ctx, (__bridge void *)bu, (__bridge void *)bb, (__bridge void *)buo,
                                             (__bridge void *)bbo, &p, NULL) == BM_OK;
            } else {
                id<MTLCommandBuffer> cb = [t->q commandBuffer];
                t->ok &= bm_gpu_mhd_step_f32_encode(t->ctx, (__bridge void *)cb, (__bridge void *)bu, 0,
                                                    (__bridge void *)bb, 0, (__bridge void *)buo, 0,
                                                    (__bridge void *)bbo, 0, NULL, 0, &p) == BM_OK;
                [cb commit];
                [cb waitUntilCompleted];
            }
            t->ok &= rel_l2_ff(buo.contents, uc, nc * 15) < 1e-5;
        }
        free(u);
        free(b);
        free(uc);
        free(bc);
    }
    return NULL;
}

static void test_hw_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    for (int mode = 0; mode < 2; mode++) {
        bm_gpu_mhd *ctx = NULL;
        CHECK(bm_gpu_mhd_create((__bridge void *)dev, (__bridge void *)q, mode ? BM_MHD_HETERO : BM_MHD_GPU, &ctx,
                                NULL, 0) == BM_OK,
              "create");
        pthread_t th[4];
        gpu_thr t[4];
        for (int i = 0; i < 4; i++) {
            t[i].ctx = ctx;
            t[i].dev = dev;
            t[i].q = q;
            t[i].id = i;
            t[i].ok = 0;
            pthread_create(&th[i], NULL, gpu_worker, &t[i]);
        }
        for (int i = 0; i < 4; i++) {
            pthread_join(th[i], NULL);
            CHECK(t[i].ok, "gpu thread %d mode %d", i, mode);
        }
        bm_gpu_mhd_free(ctx);
    }
}

int main(int argc, char **argv)
{
    const int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        printf("Running test_mhd (CPU)...\n");
        test_params();
        run_physics(RUN_CPU);
        test_cpu_in_place();
        test_cpu_concurrency();
    } else {
        @autoreleasepool {
            printf("Running test_mhd hw (Metal GPU + HETERO)...\n");
            g_dev = MTLCreateSystemDefaultDevice();
            if (g_dev == nil) {
                fprintf(stderr, "No Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [g_dev newCommandQueue];
            char msg[256];
            CHECK(bm_gpu_mhd_create((__bridge void *)g_dev, (__bridge void *)q, BM_MHD_GPU, &g_ctx[RUN_GPU], msg,
                                    sizeof msg) == BM_OK,
                  "create gpu: %s", msg);
            CHECK(bm_gpu_mhd_create((__bridge void *)g_dev, (__bridge void *)q, BM_MHD_HETERO, &g_ctx[RUN_HET], msg,
                                    sizeof msg) == BM_OK,
                  "create hetero: %s", msg);
            CHECK(bm_gpu_mhd_create(NULL, NULL, (bm_mhd_mode)9, &g_ctx[RUN_CPU], NULL, 0) == BM_ERR_ARG,
                  "bad mode");
            if (g_ctx[RUN_GPU] != NULL && g_ctx[RUN_HET] != NULL) {
                printf(" GPU physics\n");
                run_physics(RUN_GPU);
                printf(" HETERO physics\n");
                run_physics(RUN_HET);
                test_hw_private_matrix(g_dev, q);
                test_hw_encode_chain(g_dev, q);
                test_hw_hetero_splits(g_dev, q);
                test_hw_concurrency(g_dev, q);
            }
            bm_gpu_mhd_free(g_ctx[RUN_GPU]);
            bm_gpu_mhd_free(g_ctx[RUN_HET]);
        }
    }
    if (g_failures > 0) {
        fprintf(stderr, "test_mhd FAILED with %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_mhd %sPASSED!\n", hw ? "hw " : "");
    return 0;
}
