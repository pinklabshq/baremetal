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

#include <baremetal/optics.h>

#define TPI 3.14159265358979323846264338327950288
#define T2PI 6.28318530717958647692528676655900577

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t g_rng = 0xD1B54A32D192ED03ull;

static double urand_state(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return (double)(x >> 11) * (1.0 / 9007199254740992.0);
}

static double urand(void)
{
    return urand_state(&g_rng);
}

static double rel_l2_fd(const float *a, const double *ref, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(ref[i])) return 1e30;
        double d = (double)a[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static double rel_l2_ff(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return 1e30;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Implementations (Zero Shared Code)
// ---------------------------------------------------------------------------

static void d_fft1d(double *re, double *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i];
            re[i] = re[j];
            re[j] = tr;
            double ti = im[i];
            im[i] = im[j];
            im[j] = ti;
        }
    }
    const double sgn = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        double ang = sgn * T2PI / (double)len;
        double wlr = cos(ang), wli = sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            uint32_t half = len >> 1u;
            for (uint32_t j = 0u; j < half; j++) {
                uint32_t u = i + j, v = u + half;
                double vr = re[v] * wr - im[v] * wi;
                double vi = re[v] * wi + im[v] * wr;
                re[v] = re[u] - vr;
                im[v] = im[u] - vi;
                re[u] += vr;
                im[u] += vi;
                double nwr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nwr;
            }
        }
    }
}

static void d_fft2d(double *re, double *im, uint32_t ny, uint32_t nx, int inv,
                    double scale)
{
    for (uint32_t y = 0u; y < ny; y++) {
        d_fft1d(re + (size_t)y * nx, im + (size_t)y * nx, nx, inv);
    }
    double *cr = (double *)malloc((size_t)ny * sizeof(double));
    double *ci = (double *)malloc((size_t)ny * sizeof(double));
    for (uint32_t x = 0u; x < nx; x++) {
        for (uint32_t y = 0u; y < ny; y++) {
            cr[y] = re[(size_t)y * nx + x];
            ci[y] = im[(size_t)y * nx + x];
        }
        d_fft1d(cr, ci, ny, inv);
        for (uint32_t y = 0u; y < ny; y++) {
            re[(size_t)y * nx + x] = cr[y] * scale;
            im[(size_t)y * nx + x] = ci[y] * scale;
        }
    }
    free(cr);
    free(ci);
}

static void ref_propagate_d(const bm_optics_propagate_desc *d,
                            const float *u_in, const float *lambdas,
                            double *u_out)
{
    const uint32_t ny = d->ny, nx = d->nx;
    const size_t hw = (size_t)ny * nx;
    double *re = (double *)malloc(hw * sizeof(double));
    double *im = (double *)malloc(hw * sizeof(double));
    for (uint32_t b = 0u; b < d->batch; b++) {
        double lam = lambdas != NULL ? (double)lambdas[b] : (double)d->lambda;
        double dx = (double)d->dx, dy = (double)d->dy, z = (double)d->z;
        const float *ib = u_in + (size_t)b * hw * 2u;
        double *ob = u_out + (size_t)b * hw * 2u;
        for (size_t i = 0u; i < hw; i++) {
            re[i] = (double)ib[2u * i];
            im[i] = (double)ib[2u * i + 1u];
        }
        double cyc0 = z / lam;
        cyc0 -= rint(cyc0);
        double phi0 = T2PI * cyc0;
        double c0 = cos(phi0), s0 = sin(phi0);

        if (d->method == BM_OPTICS_PROP_FRESNEL_SINGLE) {
            double lz = lam * z;
            double dxp = fabs(lz) / ((double)nx * dx);
            double dyp = fabs(lz) / ((double)ny * dy);
            for (uint32_t y = 0u; y < ny; y++) {
                double yy = ((double)y - 0.5 * (double)ny) * dy;
                for (uint32_t x = 0u; x < nx; x++) {
                    double xx = ((double)x - 0.5 * (double)nx) * dx;
                    double cyc = (xx * xx + yy * yy) / (2.0 * lz);
                    cyc -= rint(cyc);
                    double ang = T2PI * cyc;
                    double sg = (((x + y) & 1u) != 0u) ? -1.0 : 1.0;
                    double cr = sg * cos(ang), ci = sg * sin(ang);
                    size_t idx = (size_t)y * nx + x;
                    double vr = re[idx], vi = im[idx];
                    re[idx] = vr * cr - vi * ci;
                    im[idx] = vr * ci + vi * cr;
                }
            }
            d_fft2d(re, im, ny, nx, z < 0.0 ? 1 : 0, 1.0);
            double pfr = (dx * dy / lz) * s0, pfi = -(dx * dy / lz) * c0;
            for (uint32_t y = 0u; y < ny; y++) {
                double yy = ((double)y - 0.5 * (double)ny) * dyp;
                for (uint32_t x = 0u; x < nx; x++) {
                    double xx = ((double)x - 0.5 * (double)nx) * dxp;
                    double cyc = (xx * xx + yy * yy) / (2.0 * lz);
                    cyc -= rint(cyc);
                    double ang = T2PI * cyc;
                    double sg = (((x + y) & 1u) != 0u) ? -1.0 : 1.0;
                    double cr = sg * cos(ang), ci = sg * sin(ang);
                    double tr = cr * pfr - ci * pfi;
                    double ti = cr * pfi + ci * pfr;
                    size_t idx = (size_t)y * nx + x;
                    double vr = re[idx], vi = im[idx];
                    re[idx] = vr * tr - vi * ti;
                    im[idx] = vr * ti + vi * tr;
                }
            }
        } else {
            d_fft2d(re, im, ny, nx, 0, 1.0);
            double dfx = 1.0 / ((double)nx * dx);
            double dfy = 1.0 / ((double)ny * dy);
            double inv_l2 = 1.0 / (lam * lam);
            int use_bl = (d->flags & BM_OPTICS_PROP_NO_BANDLIMIT) == 0u;
            double fxl2 =
                use_bl ? (inv_l2 / (4.0 * dfx * dfx * z * z + 1.0)) : inv_l2;
            double fyl2 =
                use_bl ? (inv_l2 / (4.0 * dfy * dfy * z * z + 1.0)) : inv_l2;
            for (uint32_t q = 0u; q < ny; q++) {
                int32_t qs =
                    (q < ny / 2u) ? (int32_t)q : ((int32_t)q - (int32_t)ny);
                double fy = (double)qs * dfy;
                for (uint32_t p = 0u; p < nx; p++) {
                    int32_t ps =
                        (p < nx / 2u) ? (int32_t)p : ((int32_t)p - (int32_t)nx);
                    double fx = (double)ps * dfx;
                    double f2 = fx * fx + fy * fy;
                    size_t idx = (size_t)q * nx + p;
                    if (d->method == BM_OPTICS_PROP_FRESNEL_TF) {
                        double cyc = -0.5 * lam * z * f2;
                        cyc -= rint(cyc);
                        double ang = phi0 + T2PI * cyc;
                        double hr = cos(ang), hi = sin(ang);
                        double vr = re[idx], vi = im[idx];
                        re[idx] = vr * hr - vi * hi;
                        im[idx] = vr * hi + vi * hr;
                    } else if (fx * fx > fxl2 || fy * fy > fyl2 ||
                               f2 > inv_l2) {
                        re[idx] = 0.0;
                        im[idx] = 0.0;
                    } else {
                        double u = lam * lam * f2;
                        double s = sqrt(u < 1.0 ? (1.0 - u) : 0.0);
                        double cyc = -lam * z * (f2 / (1.0 + s));
                        cyc -= rint(cyc);
                        double ang = phi0 + T2PI * cyc;
                        double hr = cos(ang), hi = sin(ang);
                        double vr = re[idx], vi = im[idx];
                        re[idx] = vr * hr - vi * hi;
                        im[idx] = vr * hi + vi * hr;
                    }
                }
            }
            d_fft2d(re, im, ny, nx, 1, 1.0 / (double)hw);
        }
        for (size_t i = 0u; i < hw; i++) {
            ob[2u * i] = re[i];
            ob[2u * i + 1u] = im[i];
        }
    }
    free(re);
    free(im);
}

static void ref_pr_d(const bm_optics_phase_retrieve_desc *d,
                     const float *u_init, const float *t_amp,
                     const float *o_con, double *u_out, double *res_out)
{
    const uint32_t ny = d->ny, nx = d->nx;
    const size_t hw = (size_t)ny * nx;
    const double inv_s = 1.0 / sqrt((double)hw);
    const int use_fr = (d->flags & BM_OPTICS_PR_FRESNEL) != 0u;
    const int rnn = (d->flags & BM_OPTICS_PR_REAL_NONNEG) != 0u;
    const double beta =
        d->beta > 0.0f ? (double)d->beta
                       : (d->method == BM_OPTICS_PR_HIO ? 0.7 : 0.5);
    double *re = (double *)malloc(hw * sizeof(double));
    double *im = (double *)malloc(hw * sizeof(double));
    double *pr = (double *)malloc(hw * sizeof(double));
    double *pi = (double *)malloc(hw * sizeof(double));

    for (uint32_t b = 0u; b < d->batch; b++) {
        const float *ui = u_init + (size_t)b * hw * 2u;
        const float *ta = t_amp + (size_t)b * hw;
        const float *oc = o_con ? (o_con + (size_t)b * hw) : NULL;
        for (size_t i = 0u; i < hw; i++) {
            re[i] = (double)ui[2u * i];
            im[i] = (double)ui[2u * i + 1u];
            if (d->method == BM_OPTICS_PR_GS) {
                double a = oc ? (double)oc[i] : 1.0;
                double amp = hypot(re[i], im[i]);
                if (amp > 1e-30) {
                    re[i] *= a / amp;
                    im[i] *= a / amp;
                } else {
                    re[i] = a;
                    im[i] = 0.0;
                }
            } else {
                pr[i] = re[i];
                pi[i] = im[i];
            }
        }
        for (uint32_t k = 0u; k < d->n_iters; k++) {
            d_fft2d(re, im, ny, nx, 0, inv_s);
            double rsq = 0.0;
            for (uint32_t q = 0u; q < ny; q++) {
                int32_t qs =
                    (q < ny / 2u) ? (int32_t)q : ((int32_t)q - (int32_t)ny);
                double fy = use_fr ? ((double)qs / ((double)ny * d->dy)) : 0.0;
                for (uint32_t p = 0u; p < nx; p++) {
                    int32_t ps =
                        (p < nx / 2u) ? (int32_t)p : ((int32_t)p - (int32_t)nx);
                    double fx =
                        use_fr ? ((double)ps / ((double)nx * d->dx)) : 0.0;
                    size_t idx = (size_t)q * nx + p;
                    double hr = 1.0, hi = 0.0;
                    if (use_fr) {
                        double cyc = -0.5 * d->lambda * d->z * (fx * fx + fy * fy);
                        cyc -= rint(cyc);
                        hr = cos(T2PI * cyc);
                        hi = sin(T2PI * cyc);
                        double tr = re[idx] * hr - im[idx] * hi;
                        double ti = re[idx] * hi + im[idx] * hr;
                        re[idx] = tr;
                        im[idx] = ti;
                    }
                    double amp = hypot(re[idx], im[idx]);
                    double m = (double)ta[idx];
                    double df = amp - m;
                    rsq += df * df;
                    double gr = (amp > 1e-30) ? (re[idx] * (m / amp)) : m;
                    double gi = (amp > 1e-30) ? (im[idx] * (m / amp)) : 0.0;
                    if (use_fr) {
                        re[idx] = gr * hr + gi * hi;
                        im[idx] = -gr * hi + gi * hr;
                    } else {
                        re[idx] = gr;
                        im[idx] = gi;
                    }
                }
            }
            if (res_out != NULL) res_out[(size_t)b * d->n_iters + k] = sqrt(rsq);
            d_fft2d(re, im, ny, nx, 1, inv_s);
            for (size_t i = 0u; i < hw; i++) {
                if (d->method == BM_OPTICS_PR_GS) {
                    double a = oc ? (double)oc[i] : 1.0;
                    double amp = hypot(re[i], im[i]);
                    if (amp > 1e-30) {
                        re[i] *= a / amp;
                        im[i] *= a / amp;
                    } else {
                        re[i] = a;
                        im[i] = 0.0;
                    }
                } else if (d->method == BM_OPTICS_PR_HIO) {
                    int in_s = (oc == NULL || oc[i] > 0.5f);
                    if (rnn) {
                        re[i] = (in_s && re[i] >= 0.0) ? re[i]
                                                       : (pr[i] - beta * re[i]);
                        im[i] = 0.0;
                    } else if (!in_s) {
                        re[i] = pr[i] - beta * re[i];
                        im[i] = pi[i] - beta * im[i];
                    }
                    pr[i] = re[i];
                    pi[i] = im[i];
                } else {
                    double nr = pr[i] - beta * (pr[i] - re[i]);
                    double ni = pi[i] - beta * (pi[i] - im[i]);
                    if (oc != NULL && oc[i] <= 0.5f) {
                        nr = 0.0;
                        ni = 0.0;
                    } else if (rnn) {
                        nr = nr > 0.0 ? nr : 0.0;
                        ni = 0.0;
                    }
                    pr[i] = re[i] = nr;
                    pi[i] = im[i] = ni;
                }
            }
        }
        double *ob = u_out + (size_t)b * hw * 2u;
        for (size_t i = 0u; i < hw; i++) {
            ob[2u * i] = re[i];
            ob[2u * i + 1u] = im[i];
        }
    }
    free(re);
    free(im);
    free(pr);
    free(pi);
}

static void ref_epie_d(const bm_optics_epie_desc *d, const float *diff_int,
                       const uint32_t *pos_xy, const float *obj_in,
                       const float *prb_in, double *obj_out, double *prb_out,
                       double *res_out)
{
    const size_t ohw = (size_t)d->obj_ny * d->obj_nx;
    const size_t phw = (size_t)d->probe_ny * d->probe_nx;
    const double inv_s = 1.0 / sqrt((double)phw);
    const uint32_t mb = d->mini_batch == 0u ? d->n_pos : d->mini_batch;
    const double alpha = d->alpha > 0.0f ? (double)d->alpha : 1.0;
    const int upd_p = (d->flags & BM_OPTICS_EPIE_NO_PROBE_UPDATE) == 0u;
    const double beta =
        upd_p ? (d->beta > 0.0f ? (double)d->beta : 1.0) : 0.0;
    const double ro = d->reg_obj > 0.0f ? (double)d->reg_obj : 0.15;
    const double rp = d->reg_probe > 0.0f ? (double)d->reg_probe : 0.15;
    const double eps = d->eps > 0.0f ? (double)d->eps : 1e-6;

    double diff_sum = 0.0;
    for (size_t i = 0u; i < (size_t)d->n_pos * phw; i++) diff_sum += diff_int[i];
    double dnorm = sqrt(diff_sum) + 1e-12;

    double *ore = (double *)malloc(ohw * sizeof(double));
    double *oim = (double *)malloc(ohw * sizeof(double));
    double *pre = (double *)malloc(phw * sizeof(double));
    double *pim = (double *)malloc(phw * sizeof(double));
    double *dre = (double *)malloc(phw * sizeof(double));
    double *dim = (double *)malloc(phw * sizeof(double));
    double *onr = (double *)malloc(ohw * sizeof(double));
    double *oni = (double *)malloc(ohw * sizeof(double));
    double *od = (double *)malloc(ohw * sizeof(double));
    double *pnr = (double *)malloc(phw * sizeof(double));
    double *pni = (double *)malloc(phw * sizeof(double));
    double *pd = (double *)malloc(phw * sizeof(double));

    for (size_t i = 0u; i < ohw; i++) {
        ore[i] = obj_in[2u * i];
        oim[i] = obj_in[2u * i + 1u];
    }
    for (size_t i = 0u; i < phw; i++) {
        pre[i] = prb_in[2u * i];
        pim[i] = prb_in[2u * i + 1u];
    }

    uint32_t stride = 1u;
    if ((d->flags & BM_OPTICS_EPIE_SHUFFLE) != 0u && d->n_pos > 2u) {
        stride = d->n_pos / 3u + 1u;
        if ((stride & 1u) == 0u) stride++;
        while (stride < d->n_pos) {
            uint32_t a = stride, b = d->n_pos;
            while (b) {
                uint32_t t = a % b;
                a = b;
                b = t;
            }
            if (a == 1u) break;
            stride += 2u;
        }
    }

    for (uint32_t ep = 0u; ep < d->n_epochs; ep++) {
        double ep_rsq = 0.0;
        for (uint32_t b0 = 0u; b0 < d->n_pos; b0 += mb) {
            uint32_t b_cnt = (d->n_pos - b0 < mb) ? (d->n_pos - b0) : mb;
            memset(onr, 0, ohw * sizeof(double));
            memset(oni, 0, ohw * sizeof(double));
            memset(od, 0, ohw * sizeof(double));
            memset(pnr, 0, phw * sizeof(double));
            memset(pni, 0, phw * sizeof(double));
            memset(pd, 0, phw * sizeof(double));
            for (uint32_t m = 0u; m < b_cnt; m++) {
                uint32_t idx = b0 + m;
                uint32_t k = (d->flags & BM_OPTICS_EPIE_SHUFFLE) != 0u
                                 ? (uint32_t)(((uint64_t)idx * stride +
                                               (uint64_t)ep * 7ull) %
                                              d->n_pos)
                                 : idx;
                uint32_t xk = pos_xy[2u * k], yk = pos_xy[2u * k + 1u];
                for (uint32_t ry = 0u; ry < d->probe_ny; ry++) {
                    for (uint32_t rx = 0u; rx < d->probe_nx; rx++) {
                        size_t oi = (size_t)(yk + ry) * d->obj_nx + xk + rx;
                        size_t pi = (size_t)ry * d->probe_nx + rx;
                        dre[pi] = pre[pi] * ore[oi] - pim[pi] * oim[oi];
                        dim[pi] = pre[pi] * oim[oi] + pim[pi] * ore[oi];
                    }
                }
                d_fft2d(dre, dim, d->probe_ny, d->probe_nx, 0, inv_s);
                const float *ik = diff_int + (size_t)k * phw;
                for (size_t i = 0u; i < phw; i++) {
                    double amp = hypot(dre[i], dim[i]);
                    double tgt = sqrt((double)ik[i]);
                    double df = amp - tgt;
                    ep_rsq += df * df;
                    if (amp > 1e-30) {
                        dre[i] *= tgt / amp;
                        dim[i] *= tgt / amp;
                    } else {
                        dre[i] = tgt;
                        dim[i] = 0.0;
                    }
                }
                d_fft2d(dre, dim, d->probe_ny, d->probe_nx, 1, inv_s);
                for (uint32_t ry = 0u; ry < d->probe_ny; ry++) {
                    for (uint32_t rx = 0u; rx < d->probe_nx; rx++) {
                        size_t oi = (size_t)(yk + ry) * d->obj_nx + xk + rx;
                        size_t pi = (size_t)ry * d->probe_nx + rx;
                        double psr = pre[pi] * ore[oi] - pim[pi] * oim[oi];
                        double psi = pre[pi] * oim[oi] + pim[pi] * ore[oi];
                        double dr = dre[pi] - psr, di = dim[pi] - psi;
                        onr[oi] += pre[pi] * dr + pim[pi] * di;
                        oni[oi] += pre[pi] * di - pim[pi] * dr;
                        od[oi] += pre[pi] * pre[pi] + pim[pi] * pim[pi];
                        if (upd_p) {
                            pnr[pi] += ore[oi] * dr + oim[oi] * di;
                            pni[pi] += ore[oi] * di - oim[oi] * dr;
                            pd[pi] += ore[oi] * ore[oi] + oim[oi] * oim[oi];
                        }
                    }
                }
            }
            double do_max = 0.0, dp_max = 0.0;
            for (size_t i = 0u; i < ohw; i++) {
                if (od[i] > do_max) do_max = od[i];
            }
            for (size_t i = 0u; i < ohw; i++) {
                if (od[i] > 0.0) {
                    double s = alpha / ((1.0 - ro) * od[i] + ro * do_max + eps);
                    ore[i] += onr[i] * s;
                    oim[i] += oni[i] * s;
                }
            }
            if (upd_p) {
                for (size_t i = 0u; i < phw; i++) {
                    if (pd[i] > dp_max) dp_max = pd[i];
                }
                for (size_t i = 0u; i < phw; i++) {
                    if (pd[i] > 0.0) {
                        double s =
                            beta / ((1.0 - rp) * pd[i] + rp * dp_max + eps);
                        pre[i] += pnr[i] * s;
                        pim[i] += pni[i] * s;
                    }
                }
            }
        }
        if (res_out != NULL) res_out[ep] = sqrt(ep_rsq) / dnorm;
    }
    for (size_t i = 0u; i < ohw; i++) {
        obj_out[2u * i] = ore[i];
        obj_out[2u * i + 1u] = oim[i];
    }
    for (size_t i = 0u; i < phw; i++) {
        prb_out[2u * i] = pre[i];
        prb_out[2u * i + 1u] = pim[i];
    }
    free(ore);
    free(oim);
    free(pre);
    free(pim);
    free(dre);
    free(dim);
    free(onr);
    free(oni);
    free(od);
    free(pnr);
    free(pni);
    free(pd);
}

static void ref_raytrace_one_d(const bm_optics_surface *surfs, uint32_t ns,
                               double n_init, const float *rin, double *out7,
                               uint32_t *st_out, double *max_snell_err)
{
    double x = rin[0], y = rin[1], z = rin[2];
    double dx = rin[3], dy = rin[4], dz = rin[5];
    double dl = sqrt(dx * dx + dy * dy + dz * dz);
    dx /= dl;
    dy /= dl;
    dz /= dl;
    double n_cur = n_init, opl = 0.0;
    uint32_t st = BM_OPTICS_RAY_VALID;

    for (uint32_t j = 0u; j < ns; j++) {
        const bm_optics_surface *s = &surfs[j];
        double c = s->curvature, k = s->conic, kp1 = 1.0 + k;
        double a4 = s->a4, a6 = s->a6, a8 = s->a8, a10 = s->a10;
        int has_a = (a4 != 0.0 || a6 != 0.0 || a8 != 0.0 || a10 != 0.0);
        double t = 0.0;
        if (c == 0.0 && !has_a) {
            if (fabs(dz) <= 1e-12) {
                st = BM_OPTICS_RAY_MISSED;
                break;
            }
            t = -z / dz;
        } else {
            double Aq = c * (dx * dx + dy * dy + kp1 * dz * dz);
            double Bq = dz - c * (x * dx + y * dy + kp1 * z * dz);
            double Cq = c * (x * x + y * y + kp1 * z * z) - 2.0 * z;
            double disc = Bq * Bq - Aq * Cq;
            if (disc < 0.0) {
                if (!has_a || fabs(dz) <= 1e-12) {
                    st = BM_OPTICS_RAY_MISSED;
                    break;
                }
                t = -z / dz;
            } else {
                double sd = sqrt(disc);
                double den = Bq + (Bq >= 0.0 ? sd : -sd);
                t = fabs(den) > 1e-12 ? (Cq / den) : (-z / dz);
            }
        }
        if (has_a) {
            for (int it = 0; it < 20; it++) {
                double px = x + t * dx, py = y + t * dy, pz = z + t * dz;
                double r2 = px * px + py * py;
                double g = 1.0 - kp1 * c * c * r2;
                if (g <= 1e-12) {
                    st = BM_OPTICS_RAY_MISSED;
                    break;
                }
                double sg = sqrt(g), r4 = r2 * r2;
                double zs = (c * r2) / (1.0 + sg) +
                            r4 * (a4 + r2 * (a6 + r2 * (a8 + r2 * a10)));
                double f = pz - zs;
                double dzs =
                    0.5 * c / sg +
                    r2 * (2.0 * a4 +
                          r2 * (3.0 * a6 + r2 * (4.0 * a8 + r2 * 5.0 * a10)));
                double fp = dz - 2.0 * dzs * (px * dx + py * dy);
                if (fabs(fp) <= 1e-12) {
                    st = BM_OPTICS_RAY_MISSED;
                    break;
                }
                double dt = -f / fp;
                t += dt;
                if (fabs(f) <= 1e-12 && fabs(dt) <= 1e-12) break;
            }
            if (st != BM_OPTICS_RAY_VALID) break;
        }
        double px = x + t * dx, py = y + t * dy, pz = z + t * dz;
        double r2 = px * px + py * py;
        double g = 1.0 - kp1 * c * c * r2;
        if (g <= 1e-12) {
            st = BM_OPTICS_RAY_MISSED;
            break;
        }
        x = px;
        y = py;
        z = pz;
        opl += n_cur * t;
        if (s->semi_ap > 0.0f && r2 > (double)s->semi_ap * (double)s->semi_ap) {
            st = BM_OPTICS_RAY_VIGNETTED;
            break;
        }
        if (s->type != BM_OPTICS_SURF_STOP) {
            double sg = sqrt(g);
            double dzs =
                0.5 * c / sg +
                (has_a ? r2 * (2.0 * a4 +
                               r2 * (3.0 * a6 +
                                     r2 * (4.0 * a8 + r2 * 5.0 * a10)))
                       : 0.0);
            double nxs = -2.0 * x * dzs, nys = -2.0 * y * dzs, nzs = 1.0;
            double nl = sqrt(nxs * nxs + nys * nys + nzs * nzs);
            nxs /= nl;
            nys /= nl;
            nzs /= nl;
            double c1 = -(dx * nxs + dy * nys + dz * nzs);
            if (c1 < 0.0) {
                nxs = -nxs;
                nys = -nys;
                nzs = -nzs;
                c1 = -c1;
            }
            double cx1 = dy * nzs - dz * nys;
            double cy1 = dz * nxs - dx * nzs;
            double cz1 = dx * nys - dy * nxs;
            double sin1 = sqrt(cx1 * cx1 + cy1 * cy1 + cz1 * cz1);
            if (s->type == BM_OPTICS_SURF_REFLECT) {
                dx += 2.0 * c1 * nxs;
                dy += 2.0 * c1 * nys;
                dz += 2.0 * c1 * nzs;
                n_cur = s->n_after;
            } else {
                double eta = n_cur / (double)s->n_after;
                double sin2_2 = eta * eta * (sin1 * sin1);
                if (sin2_2 > 1.0) {
                    st = BM_OPTICS_RAY_TIR;
                    break;
                }
                double c2 = sqrt(fmax(1.0 - sin2_2, 0.0));
                double cf = eta * c1 - c2;
                dx = eta * dx + cf * nxs;
                dy = eta * dy + cf * nys;
                dz = eta * dz + cf * nzs;
                double dl2 = sqrt(dx * dx + dy * dy + dz * dz);
                dx /= dl2;
                dy /= dl2;
                dz /= dl2;
                if (max_snell_err != NULL) {
                    double cx2 = dy * nzs - dz * nys;
                    double cy2 = dz * nxs - dx * nzs;
                    double cz2 = dx * nys - dy * nxs;
                    double sin2 = sqrt(cx2 * cx2 + cy2 * cy2 + cz2 * cz2);
                    double se = fabs(n_cur * sin1 - (double)s->n_after * sin2);
                    if (se > *max_snell_err) *max_snell_err = se;
                }
                n_cur = s->n_after;
            }
        } else {
            n_cur = s->n_after;
        }
        if (j + 1u < ns) z -= (double)s->thickness;
    }
    out7[0] = x;
    out7[1] = y;
    out7[2] = z;
    out7[3] = dx;
    out7[4] = dy;
    out7[5] = dz;
    out7[6] = opl;
    *st_out = st;
}

// Independent textbook factorial radial Zernike polynomial R_n^m(rho) in double
static double d_fact(int k)
{
    double r = 1.0;
    for (int i = 2; i <= k; i++) r *= (double)i;
    return r;
}

static double ref_zernike_factorial_d(uint32_t j, double x, double y)
{
    double r2 = x * x + y * y;
    if (r2 > 1.0) return 0.0;
    uint32_t n = 0u;
    int32_t ms = 0;
    if (bm_optics_noll_to_nm(j, &n, &ms) != BM_OK) return 0.0;
    int m = ms < 0 ? -ms : ms;
    double rho = sqrt(r2);
    double theta = atan2(y, x);
    double rad = 0.0;
    int kmax = ((int)n - m) / 2;
    for (int s = 0; s <= kmax; s++) {
        double num = ((s & 1) ? -1.0 : 1.0) * d_fact((int)n - s);
        double den = d_fact(s) * d_fact(((int)n + m) / 2 - s) *
                     d_fact(((int)n - m) / 2 - s);
        rad += (num / den) * pow(rho, (double)((int)n - 2 * s));
    }
    if (m == 0) return sqrt((double)(n + 1u)) * rad;
    double ang = (ms > 0) ? cos((double)m * theta) : sin((double)m * theta);
    return sqrt(2.0 * (double)(n + 1u)) * rad * ang;
}

// ---------------------------------------------------------------------------
// Non-HW CPU Verification Tests
// ---------------------------------------------------------------------------

static void test_validation_and_priority_cpu(void)
{
    // Descriptor validators
    CHECK(bm_optics_params_check(NULL) == BM_OK, "null params ok");
    bm_optics_params bad_p = {.threads = BM_OPTICS_MAX_THREADS + 1u, .flags = 0u};
    CHECK(bm_optics_params_check(&bad_p) == BM_ERR_ARG, "threads > max");
    bad_p.threads = 1u;
    bad_p.flags = 1u;
    CHECK(bm_optics_params_check(&bad_p) == BM_ERR_ARG, "bad params flags");

    bm_optics_propagate_desc pd = {.batch = 1u,
                                   .ny = 16u,
                                   .nx = 16u,
                                   .method = BM_OPTICS_PROP_ASM,
                                   .dx = 1e-5f,
                                   .dy = 1e-5f,
                                   .lambda = 5e-7f,
                                   .z = 0.01f,
                                   .flags = 0u};
    CHECK(bm_optics_propagate_desc_check(&pd) == BM_OK, "valid prop desc");
    pd.nx = 24u;
    CHECK(bm_optics_propagate_desc_check(&pd) == BM_ERR_ARG, "non-pow2 nx");
    pd.nx = 16u;
    pd.method = BM_OPTICS_PROP_FRESNEL_SINGLE;
    pd.z = 0.0f;
    CHECK(bm_optics_propagate_desc_check(&pd) == BM_ERR_ARG,
          "fresnel single z==0");
    pd.method = BM_OPTICS_PROP_ASM;
    pd.z = 0.01f;

    // NONFINITE > RANGE priority on propagate (RANGE on b=0 lambda<=0, NaN on b=1 u_in)
    bm_optics_propagate_desc pd2 = pd;
    pd2.batch = 2u;
    float u_in[2 * 16 * 16 * 2];
    float u_out[2 * 16 * 16 * 2];
    for (size_t i = 0u; i < sizeof(u_in) / sizeof(float); i++) u_in[i] = 1e-35f;
    float lams[2] = {-1.0f, 5e-7f};
    CHECK(bm_cpu_optics_propagate_f32(&pd2, u_in, lams, u_out, NULL, NULL) ==
              BM_ERR_RANGE,
          "prop range lambda <= 0");
    u_in[2 * 16 * 16 * 2 - 1] = NAN;
    CHECK(bm_cpu_optics_propagate_f32(&pd2, u_in, lams, u_out, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "prop NONFINITE > RANGE (info=NULL)");
    bm_optics_propagate_info pinfo;
    CHECK(bm_cpu_optics_propagate_f32(&pd2, u_in, lams, u_out, NULL, &pinfo) ==
              BM_ERR_NONFINITE,
          "prop NONFINITE > RANGE (info!=NULL)");

    // NONFINITE > RANGE on phase_retrieve (negative target_amp on b=0, Inf on b=1)
    bm_optics_phase_retrieve_desc prd = {.batch = 2u,
                                         .ny = 16u,
                                         .nx = 16u,
                                         .n_iters = 2u,
                                         .method = BM_OPTICS_PR_GS,
                                         .beta = 0.0f,
                                         .flags = 0u};
    float ta[2 * 16 * 16];
    for (size_t i = 0u; i < 2 * 16 * 16; i++) ta[i] = 1.0f;
    for (size_t i = 0u; i < sizeof(u_in) / sizeof(float); i++) u_in[i] = 1.0f;
    ta[0] = -0.5f;
    CHECK(bm_cpu_optics_phase_retrieve_f32(&prd, u_in, ta, NULL, u_out, NULL,
                                           NULL, NULL) == BM_ERR_RANGE,
          "pr range neg target_amp");
    u_in[2 * 16 * 16 * 2 - 2] = INFINITY;
    CHECK(bm_cpu_optics_phase_retrieve_f32(&prd, u_in, ta, NULL, u_out, NULL,
                                           NULL, NULL) == BM_ERR_NONFINITE,
          "pr NONFINITE > RANGE");

    // NONFINITE > RANGE on raytrace (bad surface n_after<=0 + NaN in last ray)
    bm_optics_raytrace_desc rtd = {.n_rays = 4u,
                                   .n_surfaces = 1u,
                                   .chief_ray_idx = 0u,
                                   .n_init = 1.0f,
                                   .lambda = 0.0f,
                                   .flags = 0u};
    bm_optics_surface bad_s = {0};
    bad_s.n_after = -1.5f;
    float rin[4 * 6], rout[4 * 8];
    uint32_t rst[4];
    for (int i = 0; i < 4; i++) {
        rin[i * 6 + 0] = 0.0f;
        rin[i * 6 + 1] = 0.0f;
        rin[i * 6 + 2] = -1.0f;
        rin[i * 6 + 3] = 0.0f;
        rin[i * 6 + 4] = 0.0f;
        rin[i * 6 + 5] = 1.0f;
    }
    CHECK(bm_cpu_optics_raytrace_f32(&rtd, &bad_s, rin, rout, rst, NULL,
                                     NULL) == BM_ERR_RANGE,
          "rt range bad surface");
    rin[3 * 6 + 5] = NAN;
    CHECK(bm_cpu_optics_raytrace_f32(&rtd, &bad_s, rin, rout, rst, NULL,
                                     NULL) == BM_ERR_NONFINITE,
          "rt NONFINITE > RANGE");

    // NONFINITE > RANGE on zernike (negative pupil_amp + NaN in coeffs_in)
    bm_optics_zernike_desc zd = {.batch = 2u,
                                 .ny = 16u,
                                 .nx = 16u,
                                 .n_modes = 6u,
                                 .mode = BM_OPTICS_ZERNIKE_SYNTH_PSF,
                                 .pupil_radius = 0.5f,
                                 .flags = 0u};
    float cin[12] = {0}, pa[256], psf[512];
    for (int i = 0; i < 256; i++) pa[i] = 1.0f;
    pa[3] = -1.0f;
    CHECK(bm_cpu_optics_zernike_psf_f32(&zd, cin, NULL, pa, NULL, NULL, psf,
                                        NULL, NULL, NULL) == BM_ERR_RANGE,
          "zern range neg pupil_amp");
    cin[11] = NAN;
    CHECK(bm_cpu_optics_zernike_psf_f32(&zd, cin, NULL, pa, NULL, NULL, psf,
                                        NULL, NULL, NULL) == BM_ERR_NONFINITE,
          "zern NONFINITE > RANGE");

    // Overlap rejection
    CHECK(bm_cpu_optics_propagate_f32(&pd, u_in, NULL, u_in, NULL, NULL) ==
              BM_ERR_ARG,
          "prop overlap rejected");

    // Float32 inverse-wavelength squared overflow range check parity
    bm_optics_propagate_desc pd_tiny = pd;
    pd_tiny.lambda = 1e-25f;
    CHECK(bm_optics_propagate_desc_check(&pd_tiny) == BM_ERR_RANGE,
          "prop tiny lambda RANGE");
    float lams_tiny[2] = {1e-25f, 532e-9f};
    for (size_t i = 0u; i < sizeof(u_in) / sizeof(float); i++) u_in[i] = 1.0f;
    CHECK(bm_cpu_optics_propagate_f32(&pd2, u_in, lams_tiny, u_out, NULL,
                                      NULL) == BM_ERR_RANGE,
          "prop per-batch tiny lambda RANGE");

    // Zernike within-slice fast-path (batch=1, 128x128, info=NULL):
    // 1) large 1e20f pupil_amp must stay finite with unit peak (no float32 overflow)
    // 2) coeffs_in overflowing wavefront to Inf must return BM_ERR_NONFINITE
    {
        const uint32_t N = 128u;
        const size_t hw = (size_t)N * N;
        float *pa128 = (float *)malloc(hw * sizeof(float));
        float *psf128 = (float *)malloc(hw * sizeof(float));
        for (size_t i = 0u; i < hw; i++) pa128[i] = 1e20f;
        float c0[6] = {0};
        bm_optics_zernike_desc z1 = {.batch = 1u,
                                     .ny = N,
                                     .nx = N,
                                     .n_modes = 6u,
                                     .mode = BM_OPTICS_ZERNIKE_SYNTH_PSF,
                                     .pupil_radius = 0.5f,
                                     .flags = 0u};
        CHECK(bm_cpu_optics_zernike_psf_f32(&z1, c0, NULL, pa128, NULL, NULL,
                                            psf128, NULL, NULL, NULL) == BM_OK,
              "zern batch=1 128x128 1e20f pupil_amp ok");
        CHECK(fabsf(psf128[(N / 2u) * N + (N / 2u)] - 1.0f) < 1e-5f,
              "zern batch=1 128x128 1e20f peak=%g",
              psf128[(N / 2u) * N + (N / 2u)]);

        for (size_t i = 0u; i < hw; i++) pa128[i] = 1.0f;
        float c_ovf[6] = {1e38f, 1e38f, 1e38f, 1e38f, 1e38f, 1e38f};
        CHECK(bm_cpu_optics_zernike_psf_f32(&z1, c_ovf, NULL, pa128, NULL, NULL,
                                            psf128, NULL, NULL,
                                            NULL) == BM_ERR_NONFINITE,
              "zern batch=1 128x128 coeffs overflow NONFINITE");
        free(pa128);
        free(psf128);
    }

    // ePIE denominator overflow (probe=1e20f) must report BM_ERR_NONFINITE
    {
        bm_optics_epie_desc ed = {.obj_ny = 16u,
                                  .obj_nx = 16u,
                                  .probe_ny = 16u,
                                  .probe_nx = 16u,
                                  .n_pos = 1u,
                                  .n_epochs = 1u,
                                  .mini_batch = 0u,
                                  .alpha = 1.0f,
                                  .beta = 1.0f,
                                  .reg_obj = 0.1f,
                                  .reg_probe = 0.1f,
                                  .eps = 1e-6f};
        float di[16 * 16], oi[16 * 16 * 2], pi[16 * 16 * 2], oo[16 * 16 * 2],
            po[16 * 16 * 2];
        uint32_t pos[2] = {0u, 0u};
        for (int i = 0; i < 16 * 16; i++) di[i] = 1.0f;
        for (int i = 0; i < 16 * 16 * 2; i++) {
            oi[i] = 1.0f;
            pi[i] = 1e20f;
        }
        CHECK(bm_cpu_optics_epie_f32(&ed, di, pos, oi, pi, oo, po, NULL, NULL,
                                     NULL) == BM_ERR_NONFINITE,
              "epie CPU 1e20f probe dn overflow NONFINITE");
    }
}

static void test_propagate_physics_cpu(void)
{
    // 1. Exact Analytical 2D Gaussian Beam Propagation (w(z), R(z), Gouy phase)
    //    + Parseval power conservation + Forward/Backward invertibility
    const uint32_t N = 128u;
    const size_t hw = (size_t)N * N;
    const double dx = (double)(float)8e-6;     // 8 um pixel pitch, L = 1.024 mm
    const double lam = (double)(float)532e-9;  // 532 nm green laser
    const double w0 = 80e-6;                   // 80 um waist (10 pixels, well inside window)
    const double zR = TPI * w0 * w0 / lam;     // ~37.799 mm
    const double z = (double)(float)zR;        // exact float32 z passed in desc

    float *u0 = (float *)malloc(hw * 2u * sizeof(float));
    float *uz = (float *)malloc(hw * 2u * sizeof(float));
    float *ub = (float *)malloc(hw * 2u * sizeof(float));
    double *ref = (double *)malloc(hw * 2u * sizeof(double));

    for (uint32_t y = 0u; y < N; y++) {
        double yy = ((double)y - 0.5 * (double)N) * dx;
        for (uint32_t x = 0u; x < N; x++) {
            double xx = ((double)x - 0.5 * (double)N) * dx;
            double amp = exp(-(xx * xx + yy * yy) / (w0 * w0));
            size_t idx = (size_t)y * N + x;
            u0[2u * idx] = (float)amp;
            u0[2u * idx + 1u] = 0.0f;
        }
    }

    const double wz_exact = w0 * sqrt(1.0 + (z / zR) * (z / zR));
    const double Rz_exact = z * (1.0 + (zR / z) * (zR / z));
    const double gouy_exact = -atan(z / zR);
    double cyc0 = z / lam;
    cyc0 -= rint(cyc0);
    const double kz_mod = T2PI * cyc0;

    bm_optics_prop_method methods[3] = {BM_OPTICS_PROP_ASM,
                                        BM_OPTICS_PROP_FRESNEL_TF,
                                        BM_OPTICS_PROP_FRESNEL_SINGLE};
    for (int mi = 0; mi < 3; mi++) {
        bm_optics_propagate_desc desc = {.batch = 1u,
                                         .ny = N,
                                         .nx = N,
                                         .method = methods[mi],
                                         .dx = (float)dx,
                                         .dy = (float)dx,
                                         .lambda = (float)lam,
                                         .z = (float)z,
                                         .flags = 0u};
        bm_optics_propagate_info info;
        bm_status st =
            bm_cpu_optics_propagate_f32(&desc, u0, NULL, uz, NULL, &info);
        CHECK(st == BM_OK, "prop method %d status %d", mi, (int)st);

        // Pure-double reference parity
        ref_propagate_d(&desc, u0, NULL, ref);
        double rl = rel_l2_fd(uz, ref, hw * 2u);
        CHECK(rl < 1e-5, "prop method %d vs double rel_l2=%.3e", mi, rl);

        // Parseval power conservation
        double p_rel = fabs(info.power_out - info.power_in) / info.power_in;
        CHECK(p_rel < 1e-5, "prop method %d Parseval rel=%.3e", mi, p_rel);

        // Analytical Gaussian beam comparison on output grid
        double dx_out = (methods[mi] == BM_OPTICS_PROP_FRESNEL_SINGLE)
                            ? (lam * fabs(z) / ((double)N * dx))
                            : dx;
        double g_num = 0.0, g_den = 0.0;
        for (uint32_t y = 0u; y < N; y++) {
            double yy = ((double)y - 0.5 * (double)N) * dx_out;
            for (uint32_t x = 0u; x < N; x++) {
                double xx = ((double)x - 0.5 * (double)N) * dx_out;
                double r2 = xx * xx + yy * yy;
                double amp = (w0 / wz_exact) * exp(-r2 / (wz_exact * wz_exact));
                double ph = kz_mod + gouy_exact + TPI * r2 / (lam * Rz_exact);
                double er = amp * cos(ph), ei = amp * sin(ph);
                size_t idx = (size_t)y * N + x;
                double dr = (double)uz[2u * idx] - er;
                double di = (double)uz[2u * idx + 1u] - ei;
                g_num += dr * dr + di * di;
                g_den += er * er + ei * ei;
            }
        }
        double g_err = sqrt(g_num / g_den);
        CHECK(g_err < 1e-4, "Gaussian analytical method %d rel_l2=%.3e", mi,
              g_err);

        // Check Gouy phase directly at beam center (N/2, N/2)
        size_t ctr = (size_t)(N / 2u) * N + (N / 2u);
        double got_ph = atan2((double)uz[2u * ctr + 1u], (double)uz[2u * ctr]);
        double want_ph = atan2(sin(kz_mod + gouy_exact), cos(kz_mod + gouy_exact));
        double dph = fabs(got_ph - want_ph);
        if (dph > TPI) dph = T2PI - dph;
        CHECK(dph < 1e-4, "Gaussian Gouy phase method %d err=%.3e", mi, dph);

        // Forward/backward invertibility P(-z) P(z) U = U for ASM & Fresnel TF
        if (methods[mi] != BM_OPTICS_PROP_FRESNEL_SINGLE) {
            desc.z = (float)(-z);
            st = bm_cpu_optics_propagate_f32(&desc, uz, NULL, ub, NULL, NULL);
            CHECK(st == BM_OK, "prop back method %d", mi);
            double inv_err = rel_l2_ff(ub, u0, hw * 2u);
            CHECK(inv_err < 1e-5, "prop invertibility method %d rel_l2=%.3e", mi,
                  inv_err);
        }
    }

    // Batched multi-wavelength RGB propagation vs double
    bm_optics_propagate_desc bd = {.batch = 3u,
                                   .ny = 32u,
                                   .nx = 64u,
                                   .method = BM_OPTICS_PROP_ASM,
                                   .dx = 6e-6f,
                                   .dy = 6e-6f,
                                   .lambda = 532e-9f,
                                   .z = 0.005f,
                                   .flags = 0u};
    const size_t bhw = 3u * 32u * 64u;
    float *bu0 = (float *)malloc(bhw * 2u * sizeof(float));
    float *buz = (float *)malloc(bhw * 2u * sizeof(float));
    double *bref = (double *)malloc(bhw * 2u * sizeof(double));
    float rgb[3] = {633e-9f, 532e-9f, 450e-9f};
    for (size_t i = 0u; i < bhw * 2u; i++) bu0[i] = (float)(urand() - 0.5);
    CHECK(bm_cpu_optics_propagate_f32(&bd, bu0, rgb, buz, NULL, NULL) == BM_OK,
          "multi-lambda ASM");
    ref_propagate_d(&bd, bu0, rgb, bref);
    CHECK(rel_l2_fd(buz, bref, bhw * 2u) < 1e-5, "multi-lambda ASM vs double");

    free(u0);
    free(uz);
    free(ub);
    free(ref);
    free(bu0);
    free(buz);
    free(bref);
}

static void test_phase_retrieve_physics_cpu(void)
{
    const uint32_t N = 64u;
    const size_t hw = (size_t)N * N;
    float *u_true = (float *)malloc(hw * 2u * sizeof(float));
    float *u_init = (float *)malloc(hw * 2u * sizeof(float));
    float *u_out = (float *)malloc(hw * 2u * sizeof(float));
    float *t_amp = (float *)malloc(hw * sizeof(float));
    float *o_amp = (float *)malloc(hw * sizeof(float));
    double *dre = (double *)malloc(hw * sizeof(double));
    double *dim = (double *)malloc(hw * sizeof(double));

    // Create smooth synthetic phase mask on circular aperture (object constraint)
    for (uint32_t y = 0u; y < N; y++) {
        double yy = ((double)y - 0.5 * N) / (0.25 * N);
        for (uint32_t x = 0u; x < N; x++) {
            double xx = ((double)x - 0.5 * N) / (0.25 * N);
            double r2 = xx * xx + yy * yy;
            size_t idx = (size_t)y * N + x;
            double a = (r2 <= 1.0) ? 1.0 : 0.0;
            double ph = 1.2 * (xx * xx - yy * yy) + 0.8 * xx * yy;
            o_amp[idx] = (float)a;
            u_true[2u * idx] = (float)(a * cos(ph));
            u_true[2u * idx + 1u] = (float)(a * sin(ph));
            dre[idx] = (double)u_true[2u * idx];
            dim[idx] = (double)u_true[2u * idx + 1u];
            double ph0 = 0.25 * (urand() - 0.5) + ph;
            u_init[2u * idx] = (float)(a * cos(ph0));
            u_init[2u * idx + 1u] = (float)(a * sin(ph0));
        }
    }
    d_fft2d(dre, dim, N, N, 0, 1.0 / (double)N);
    for (size_t i = 0u; i < hw; i++) t_amp[i] = (float)hypot(dre[i], dim[i]);

    // 1. Gerchberg-Saxton: exact monotonic error reduction + pure-double parity + phase recovery
    const uint32_t iters = 40u;
    float *res = (float *)malloc(iters * sizeof(float));
    double *u_ref = (double *)malloc(hw * 2u * sizeof(double));
    double *res_ref = (double *)malloc(iters * sizeof(double));
    bm_optics_phase_retrieve_desc dgs = {.batch = 1u,
                                         .ny = N,
                                         .nx = N,
                                         .n_iters = iters,
                                         .method = BM_OPTICS_PR_GS,
                                         .beta = 0.0f,
                                         .flags = 0u};
    bm_optics_phase_retrieve_info pinfo;
    CHECK(bm_cpu_optics_phase_retrieve_f32(&dgs, u_init, t_amp, o_amp, u_out,
                                           res, NULL, &pinfo) == BM_OK,
          "GS ok");
    ref_pr_d(&dgs, u_init, t_amp, o_amp, u_ref, res_ref);
    CHECK(rel_l2_fd(u_out, u_ref, hw * 2u) < 1e-5, "GS u_out vs double");
    CHECK(rel_l2_fd(res, res_ref, iters) < 1e-5, "GS residuals vs double");

    // Exact monotonic error reduction on EVERY iteration
    for (uint32_t k = 0u; k + 1u < iters; k++) {
        CHECK(res[k + 1u] <= res[k] + 1e-5f * res[0u],
              "GS monotonic k=%u: %g -> %g", k, res[k], res[k + 1u]);
    }
    CHECK(res[iters - 1u] < 0.05f * res[0u], "GS residual drop: %g -> %g",
          res[0u], res[iters - 1u]);

    // Verify recovery up to global piston phase: |<u_out, u_true>| / (||u_out|| ||u_true||) > 0.999
    double cr = 0.0, ci = 0.0, no = 0.0, nt = 0.0;
    for (size_t i = 0u; i < hw; i++) {
        double ar = u_out[2u * i], ai = u_out[2u * i + 1u];
        double br = u_true[2u * i], bi = u_true[2u * i + 1u];
        cr += ar * br + ai * bi;
        ci += ai * br - ar * bi;
        no += ar * ar + ai * ai;
        nt += br * br + bi * bi;
    }
    double corr = hypot(cr, ci) / sqrt(no * nt);
    CHECK(corr > 0.999, "GS synthetic phase recovery corr=%.6f", corr);

    // 2. HIO (complex & REAL_NONNEG on physically consistent diffraction amplitudes),
    //    Wirtinger-Flow, Fresnel GS vs pure-double
    float u32[32 * 32 * 2], ta32[32 * 32], oc32[32 * 32];
    float u32_pos[32 * 32 * 2], ta32_pos[32 * 32];
    double dpr[32 * 32], dpi[32 * 32], dcr[32 * 32], dci[32 * 32];
    for (uint32_t y = 0u; y < 32u; y++) {
        for (uint32_t x = 0u; x < 32u; x++) {
            size_t i = (size_t)y * 32u + x;
            int ins = (x >= 8u && x < 24u && y >= 8u && y < 24u);
            oc32[i] = ins ? 1.0f : 0.0f;
            double cr = ins ? (0.4 + 0.5 * urand()) : 0.0;
            double ci = ins ? (0.3 * (urand() - 0.5)) : 0.0;
            dcr[i] = cr;
            dci[i] = ci;
            u32[2u * i] = (float)(cr + (ins ? 0.05 * (urand() - 0.5) : 0.0));
            u32[2u * i + 1u] =
                (float)(ci + (ins ? 0.05 * (urand() - 0.5) : 0.0));
            double v = ins ? (0.5 + 0.5 * urand()) : 0.0;
            dpr[i] = v;
            dpi[i] = 0.0;
            u32_pos[2u * i] = (float)(v + (ins ? 0.1 * (urand() - 0.5) : 0.0));
            u32_pos[2u * i + 1u] = 0.0f;
        }
    }
    d_fft2d(dcr, dci, 32u, 32u, 0, 1.0 / 32.0);
    d_fft2d(dpr, dpi, 32u, 32u, 0, 1.0 / 32.0);
    for (size_t i = 0u; i < 32u * 32u; i++) {
        ta32[i] = (float)hypot(dcr[i], dci[i]);
        ta32_pos[i] = (float)hypot(dpr[i], dpi[i]);
    }
    bm_optics_phase_retrieve_desc dhio = {.batch = 1u,
                                          .ny = 32u,
                                          .nx = 32u,
                                          .n_iters = 12u,
                                          .method = BM_OPTICS_PR_HIO,
                                          .beta = 0.7f,
                                          .flags = 0u};
    bm_optics_phase_retrieve_desc dhio_rn = {.batch = 1u,
                                             .ny = 32u,
                                             .nx = 32u,
                                             .n_iters = 12u,
                                             .method = BM_OPTICS_PR_HIO,
                                             .beta = 0.7f,
                                             .flags = BM_OPTICS_PR_REAL_NONNEG};
    bm_optics_phase_retrieve_desc dwf = {.batch = 1u,
                                         .ny = 32u,
                                         .nx = 32u,
                                         .n_iters = 12u,
                                         .method = BM_OPTICS_PR_WIRTINGER,
                                         .beta = 0.6f,
                                         .flags = 0u};
    bm_optics_phase_retrieve_desc dfr = {.batch = 1u,
                                         .ny = 32u,
                                         .nx = 32u,
                                         .n_iters = 10u,
                                         .method = BM_OPTICS_PR_GS,
                                         .beta = 0.0f,
                                         .dx = 8e-6f,
                                         .dy = 8e-6f,
                                         .lambda = 532e-9f,
                                         .z = 0.005f,
                                         .flags = BM_OPTICS_PR_FRESNEL};
    CHECK(bm_cpu_optics_phase_retrieve_f32(&dhio, u32, ta32, oc32, u_out,
                                           res, NULL, NULL) == BM_OK,
          "HIO complex ok");
    ref_pr_d(&dhio, u32, ta32, oc32, u_ref, res_ref);
    {
        double e = rel_l2_fd(u_out, u_ref, 32u * 32u * 2u);
        CHECK(e < 1e-5, "HIO complex vs double rel_l2=%.3e", e);
    }

    CHECK(bm_cpu_optics_phase_retrieve_f32(&dhio_rn, u32_pos, ta32_pos, oc32,
                                           u_out, res, NULL, NULL) == BM_OK,
          "HIO real_nonneg ok");
    ref_pr_d(&dhio_rn, u32_pos, ta32_pos, oc32, u_ref, res_ref);
    {
        double e = rel_l2_fd(u_out, u_ref, 32u * 32u * 2u);
        CHECK(e < 1e-5, "HIO real_nonneg vs double rel_l2=%.3e", e);
    }

    CHECK(bm_cpu_optics_phase_retrieve_f32(&dwf, u32, ta32, oc32, u_out,
                                           res, NULL, NULL) == BM_OK,
          "WF ok");
    ref_pr_d(&dwf, u32, ta32, oc32, u_ref, res_ref);
    {
        double e = rel_l2_fd(u_out, u_ref, 32u * 32u * 2u);
        CHECK(e < 1e-5, "WF vs double rel_l2=%.3e", e);
    }

    CHECK(bm_cpu_optics_phase_retrieve_f32(&dfr, u32, ta32, oc32, u_out,
                                           res, NULL, NULL) == BM_OK,
          "Fresnel GS ok");
    ref_pr_d(&dfr, u32, ta32, oc32, u_ref, res_ref);
    {
        double e = rel_l2_fd(u_out, u_ref, 32u * 32u * 2u);
        CHECK(e < 1e-5, "Fresnel GS vs dbl rel_l2=%.3e", e);
    }

    free(u_true);
    free(u_init);
    free(u_out);
    free(t_amp);
    free(o_amp);
    free(dre);
    free(dim);
    free(res);
    free(u_ref);
    free(res_ref);
}

static void test_epie_physics_cpu(void)
{
    // Simulated overlapping ptychographic diffraction stack: 4x4 = 16 scan positions
    // of a 32x32 Gaussian probe scanning across a 64x64 complex amplitude + phase object
    const uint32_t oy = 64u, ox = 64u, py = 32u, px = 32u;
    const uint32_t grid = 4u, n_pos = grid * grid;
    const size_t ohw = (size_t)oy * ox, phw = (size_t)py * px;

    float *obj_true = (float *)malloc(ohw * 2u * sizeof(float));
    float *prb_true = (float *)malloc(phw * 2u * sizeof(float));
    float *obj_init = (float *)malloc(ohw * 2u * sizeof(float));
    float *prb_init = (float *)malloc(phw * 2u * sizeof(float));
    float *obj_out = (float *)malloc(ohw * 2u * sizeof(float));
    float *prb_out = (float *)malloc(phw * 2u * sizeof(float));
    float *diff_int = (float *)malloc((size_t)n_pos * phw * sizeof(float));
    uint32_t pos_xy[16 * 2];

    for (uint32_t y = 0u; y < oy; y++) {
        double yy = ((double)y - 32.0) / 16.0;
        for (uint32_t x = 0u; x < ox; x++) {
            double xx = ((double)x - 32.0) / 16.0;
            double amp = 0.65 + 0.3 * cos(1.7 * xx) * sin(1.5 * yy);
            double ph = 0.7 * sin(2.1 * xx + 1.3 * yy);
            size_t i = (size_t)y * ox + x;
            obj_true[2u * i] = (float)(amp * cos(ph));
            obj_true[2u * i + 1u] = (float)(amp * sin(ph));
            obj_init[2u * i] = 1.0f;
            obj_init[2u * i + 1u] = 0.0f;
        }
    }
    for (uint32_t y = 0u; y < py; y++) {
        double yy = ((double)y - 16.0) / 8.5;
        for (uint32_t x = 0u; x < px; x++) {
            double xx = ((double)x - 16.0) / 8.5;
            double r2 = xx * xx + yy * yy;
            double amp = exp(-0.5 * r2);
            double ph = 0.25 * r2;
            size_t i = (size_t)y * px + x;
            prb_true[2u * i] = (float)(amp * cos(ph));
            prb_true[2u * i + 1u] = (float)(amp * sin(ph));
            // Slightly perturbed initial probe for joint object-probe recovery
            double amp0 = exp(-0.45 * r2);
            prb_init[2u * i] = (float)amp0;
            prb_init[2u * i + 1u] = 0.0f;
        }
    }

    double *dre = (double *)malloc(phw * sizeof(double));
    double *dim = (double *)malloc(phw * sizeof(double));
    const double inv_s = 1.0 / sqrt((double)phw);
    uint32_t k = 0u;
    for (uint32_t gy = 0u; gy < grid; gy++) {
        for (uint32_t gx = 0u; gx < grid; gx++) {
            uint32_t xk = 4u + gx * 8u; // 75% overlap
            uint32_t yk = 4u + gy * 8u;
            pos_xy[2u * k] = xk;
            pos_xy[2u * k + 1u] = yk;
            for (uint32_t ry = 0u; ry < py; ry++) {
                for (uint32_t rx = 0u; rx < px; rx++) {
                    size_t oi = (size_t)(yk + ry) * ox + xk + rx;
                    size_t pi = (size_t)ry * px + rx;
                    dre[pi] = prb_true[2u * pi] * obj_true[2u * oi] -
                              prb_true[2u * pi + 1u] * obj_true[2u * oi + 1u];
                    dim[pi] = prb_true[2u * pi] * obj_true[2u * oi + 1u] +
                              prb_true[2u * pi + 1u] * obj_true[2u * oi];
                }
            }
            d_fft2d(dre, dim, py, px, 0, inv_s);
            for (size_t i = 0u; i < phw; i++) {
                diff_int[(size_t)k * phw + i] =
                    (float)(dre[i] * dre[i] + dim[i] * dim[i]);
            }
            k++;
        }
    }

    bm_optics_epie_desc ed = {.obj_ny = oy,
                              .obj_nx = ox,
                              .probe_ny = py,
                              .probe_nx = px,
                              .n_pos = n_pos,
                              .n_epochs = 25u,
                              .mini_batch = 4u,
                              .alpha = 1.0f,
                              .beta = 0.8f,
                              .reg_obj = 0.12f,
                              .reg_probe = 0.15f,
                              .eps = 1e-6f,
                              .flags = BM_OPTICS_EPIE_SHUFFLE};
    float res[25];
    bm_optics_epie_info einfo;
    CHECK(bm_cpu_optics_epie_f32(&ed, diff_int, pos_xy, obj_init, prb_init,
                                 obj_out, prb_out, res, NULL, &einfo) == BM_OK,
          "ePIE ok");

    double *oref = (double *)malloc(ohw * 2u * sizeof(double));
    double *pref = (double *)malloc(phw * 2u * sizeof(double));
    double rref[25];
    ref_epie_d(&ed, diff_int, pos_xy, obj_init, prb_init, oref, pref, rref);
    {
        double eo = rel_l2_fd(obj_out, oref, ohw * 2u);
        double ep = rel_l2_fd(prb_out, pref, phw * 2u);
        double er = rel_l2_fd(res, rref, 25u);
        CHECK(eo < 2e-5, "ePIE obj vs double rel_l2=%.3e", eo);
        CHECK(ep < 2e-5, "ePIE probe vs double rel_l2=%.3e", ep);
        CHECK(er < 2e-5, "ePIE res vs double rel_l2=%.3e", er);
    }

    // Residual decrease > 10x
    double drop = einfo.initial_residual / (einfo.final_residual + 1e-12);
    CHECK(drop > 10.0, "ePIE residual drop=%.2fx (%g -> %g)", drop,
          einfo.initial_residual, einfo.final_residual);

    // Complex object recovery on well-illuminated central ROI [16..48)^2
    double cr = 0.0, ci = 0.0, no = 0.0, nt = 0.0;
    for (uint32_t y = 16u; y < 48u; y++) {
        for (uint32_t x = 16u; x < 48u; x++) {
            size_t i = (size_t)y * ox + x;
            double ar = obj_out[2u * i], ai = obj_out[2u * i + 1u];
            double br = obj_true[2u * i], bi = obj_true[2u * i + 1u];
            cr += ar * br + ai * bi;
            ci += ai * br - ar * bi;
            no += ar * ar + ai * ai;
            nt += br * br + bi * bi;
        }
    }
    double corr = hypot(cr, ci) / sqrt(no * nt);
    CHECK(corr > 0.95, "ePIE complex object recovery corr=%.4f", corr);

    free(obj_true);
    free(prb_true);
    free(obj_init);
    free(prb_init);
    free(obj_out);
    free(prb_out);
    free(diff_int);
    free(dre);
    free(dim);
    free(oref);
    free(pref);
}

static void test_raytrace_physics_cpu(void)
{
    // 1. Parabolic mirror zero-aberration focus (RMS spot < 1e-5 & RMS OPD < 1e-5)
    {
        const float R = 100.0f;
        const float f = 0.5f * R; // 50 mm
        bm_optics_surface surfs[2] = {
            {.curvature = -1.0f / R,
             .conic = -1.0f,
             .thickness = -f,
             .n_after = 1.0f,
             .semi_ap = 25.0f,
             .type = BM_OPTICS_SURF_REFLECT},
            {.curvature = 0.0f,
             .conic = 0.0f,
             .thickness = 0.0f,
             .n_after = 1.0f,
             .semi_ap = 0.0f,
             .type = BM_OPTICS_SURF_STOP}};
        const uint32_t nr = 257u;
        float rin[257 * 6], rout[257 * 8];
        uint32_t rst[257];
        // Ray 0 = chief on-axis ray
        rin[0] = 0.0f;
        rin[1] = 0.0f;
        rin[2] = -20.0f;
        rin[3] = 0.0f;
        rin[4] = 0.0f;
        rin[5] = 1.0f;
        for (uint32_t i = 1u; i < nr; i++) {
            double ang = T2PI * (double)(i - 1u) / (double)(nr - 1u);
            double rad = 20.0 * sqrt((double)((i % 16u) + 1u) / 16.0);
            rin[i * 6 + 0] = (float)(rad * cos(ang));
            rin[i * 6 + 1] = (float)(rad * sin(ang));
            rin[i * 6 + 2] = -20.0f;
            rin[i * 6 + 3] = 0.0f;
            rin[i * 6 + 4] = 0.0f;
            rin[i * 6 + 5] = 1.0f;
        }
        bm_optics_raytrace_desc d = {.n_rays = nr,
                                     .n_surfaces = 2u,
                                     .chief_ray_idx = 0u,
                                     .n_init = 1.0f,
                                     .lambda = 0.0f,
                                     .flags = 0u};
        bm_optics_raytrace_info info;
        CHECK(bm_cpu_optics_raytrace_f32(&d, surfs, rin, rout, rst, NULL,
                                         &info) == BM_OK,
              "parabolic mirror ok");
        CHECK(info.n_valid == nr, "parabolic all valid");
        CHECK(info.rms_spot_radius < 1e-5, "parabolic RMS spot=%.3e",
              info.rms_spot_radius);
        CHECK(info.rms_opd < 1e-5, "parabolic Fermat OPD=%.3e", info.rms_opd);
    }

    // 2. Spherical mirror paraxial focus f = R/2
    {
        const float R = 200.0f;
        bm_optics_surface surfs[2] = {
            {.curvature = -1.0f / R,
             .conic = 0.0f,
             .thickness = -0.5f * R,
             .n_after = 1.0f,
             .semi_ap = 20.0f,
             .type = BM_OPTICS_SURF_REFLECT},
            {.curvature = 0.0f,
             .n_after = 1.0f,
             .type = BM_OPTICS_SURF_STOP}};
        float rin[6] = {0.01f, 0.0f, -10.0f, 0.0f, 0.0f, 1.0f};
        float rout[8];
        uint32_t rst[1];
        bm_optics_raytrace_desc d = {.n_rays = 1u,
                                     .n_surfaces = 2u,
                                     .chief_ray_idx = 0u,
                                     .n_init = 1.0f,
                                     .lambda = 0.0f};
        CHECK(bm_cpu_optics_raytrace_f32(&d, surfs, rin, rout, rst, NULL,
                                         NULL) == BM_OK,
              "spherical mirror ok");
        CHECK(fabsf(rout[0]) < 1e-6f, "spherical paraxial focus x=%.3e",
              rout[0]);
    }

    // 3. Exact Paraxial Thick-Lens Gullstrand Focal Length & ABCD Imaging
    {
        const double R1 = 50.0, R2 = -50.0, d_thick = 10.0, n_gl = 1.5;
        const double phi = (n_gl - 1.0) * (1.0 / R1 - 1.0 / R2 +
                                           (n_gl - 1.0) * d_thick /
                                               (n_gl * R1 * R2));
        const double bfl = (1.0 / phi) * (1.0 - (n_gl - 1.0) * d_thick / (n_gl * R1));
        bm_optics_surface surfs[3] = {
            {.curvature = (float)(1.0 / R1),
             .thickness = (float)d_thick,
             .n_after = (float)n_gl,
             .semi_ap = 20.0f,
             .type = BM_OPTICS_SURF_REFRACT},
            {.curvature = (float)(1.0 / R2),
             .thickness = (float)bfl,
             .n_after = 1.0f,
             .semi_ap = 20.0f,
             .type = BM_OPTICS_SURF_REFRACT},
            {.curvature = 0.0f,
             .n_after = 1.0f,
             .type = BM_OPTICS_SURF_STOP}};
        float rin[6] = {0.01f, 0.0f, -5.0f, 0.0f, 0.0f, 1.0f};
        float rout[8];
        uint32_t rst[1];
        bm_optics_raytrace_desc d = {.n_rays = 1u,
                                     .n_surfaces = 3u,
                                     .chief_ray_idx = 0u,
                                     .n_init = 1.0f,
                                     .lambda = 0.0f};
        CHECK(bm_cpu_optics_raytrace_f32(&d, surfs, rin, rout, rst, NULL,
                                         NULL) == BM_OK,
              "thick lens ok");
        CHECK(rst[0] == BM_OPTICS_RAY_VALID && fabsf(rout[0]) < 1e-5f,
              "Gullstrand BFL hit x=%.3e", rout[0]);
    }

    // 4. Multi-surface even-asphere + Snell invariant (< 1e-6) + pure-double parity + TIR + vignette
    {
        bm_optics_surface surfs[4] = {
            {.curvature = 0.02f,
             .conic = -0.5f,
             .a4 = 1.2e-6f,
             .a6 = -3.0e-10f,
             .a8 = 1.0e-14f,
             .a10 = -2.0e-18f,
             .thickness = 8.0f,
             .n_after = 1.62f,
             .semi_ap = 14.0f,
             .type = BM_OPTICS_SURF_REFRACT},
            {.curvature = -0.015f,
             .conic = 0.2f,
             .a4 = -8.0e-7f,
             .thickness = 5.0f,
             .n_after = 1.0f,
             .semi_ap = 14.0f,
             .type = BM_OPTICS_SURF_REFRACT},
            {.curvature = 0.01f,
             .conic = 0.0f,
             .thickness = 30.0f,
             .n_after = 1.52f,
             .semi_ap = 15.0f,
             .type = BM_OPTICS_SURF_REFRACT},
            {.curvature = 0.0f,
             .thickness = 0.0f,
             .n_after = 1.52f,
             .semi_ap = 0.0f,
             .type = BM_OPTICS_SURF_STOP}};
        const uint32_t nr = 128u;
        float rin[128 * 6], rout[128 * 8];
        uint32_t rst[128];
        double rref[128 * 8];
        uint32_t rst_ref[128];
        double max_snell = 0.0;
        for (uint32_t i = 0u; i < nr; i++) {
            rin[i * 6 + 0] = (i == 0u) ? 0.0f : (float)((urand() - 0.5) * 18.0);
            rin[i * 6 + 1] = (i == 0u) ? 0.0f : (float)((urand() - 0.5) * 18.0);
            rin[i * 6 + 2] = -5.0f;
            rin[i * 6 + 3] = (i == 0u) ? 0.0f : (float)((urand() - 0.5) * 0.25);
            rin[i * 6 + 4] = (i == 0u) ? 0.0f : (float)((urand() - 0.5) * 0.25);
            rin[i * 6 + 5] = 1.0f;
        }
        // Inject one deliberate steep TIR ray on surface 1 (high glass angle)
        rin[127 * 6 + 0] = 0.0f;
        rin[127 * 6 + 1] = 0.0f;
        rin[127 * 6 + 2] = -5.0f;
        rin[127 * 6 + 3] = 0.999f;
        rin[127 * 6 + 4] = 0.0f;
        rin[127 * 6 + 5] = 0.01f;

        bm_optics_raytrace_desc d = {.n_rays = nr,
                                     .n_surfaces = 4u,
                                     .chief_ray_idx = 0u,
                                     .n_init = 1.0f,
                                     .lambda = 5e-4f,
                                     .flags = 0u};
        CHECK(bm_cpu_optics_raytrace_f32(&d, surfs, rin, rout, rst, NULL,
                                         NULL) == BM_OK,
              "asphere trace ok");
        double c7[7];
        uint32_t cst = 0u;
        ref_raytrace_one_d(surfs, 4u, 1.0, rin, c7, &cst, &max_snell);
        for (uint32_t i = 0u; i < nr; i++) {
            double o7[7];
            ref_raytrace_one_d(surfs, 4u, 1.0, rin + i * 6u, o7, &rst_ref[i],
                               &max_snell);
            for (int c = 0; c < 7; c++) rref[i * 8 + c] = o7[c];
            rref[i * 8 + 7] =
                (rst_ref[i] == BM_OPTICS_RAY_VALID &&
                 cst == BM_OPTICS_RAY_VALID)
                    ? ((o7[6] - c7[6]) / 5e-4)
                    : 0.0;
            CHECK(rst[i] == rst_ref[i], "rt status mismatch i=%u: %u vs %u", i,
                  rst[i], rst_ref[i]);
        }
        CHECK(max_snell < 1e-12, "double Snell invariant=%.3e", max_snell);
        double rl = rel_l2_fd(rout, rref, nr * 8u);
        CHECK(rl < 1e-5, "asphere raytrace vs double rel_l2=%.3e", rl);

        // Also check float32 single-surface Snell invariant directly on GPU/CPU output!
        bm_optics_surface s1 = {.curvature = 0.025f,
                                .conic = -0.3f,
                                .a4 = 5e-7f,
                                .thickness = 0.0f,
                                .n_after = 1.55f,
                                .semi_ap = 20.0f,
                                .type = BM_OPTICS_SURF_REFRACT};
        bm_optics_raytrace_desc d1 = {.n_rays = 64u,
                                      .n_surfaces = 1u,
                                      .chief_ray_idx = BM_OPTICS_CHIEF_NONE,
                                      .n_init = 1.0f,
                                      .lambda = 0.0f};
        float r1_in[64 * 6], r1_out[64 * 8];
        uint32_t r1_st[64];
        for (uint32_t i = 0u; i < 64u; i++) {
            r1_in[i * 6 + 0] = (float)((urand() - 0.5) * 14.0);
            r1_in[i * 6 + 1] = (float)((urand() - 0.5) * 14.0);
            r1_in[i * 6 + 2] = -5.0f;
            r1_in[i * 6 + 3] = (float)((urand() - 0.5) * 0.4);
            r1_in[i * 6 + 4] = (float)((urand() - 0.5) * 0.4);
            r1_in[i * 6 + 5] = 1.0f;
        }
        CHECK(bm_cpu_optics_raytrace_f32(&d1, &s1, r1_in, r1_out, r1_st, NULL,
                                         NULL) == BM_OK,
              "single-surface snell ok");
        double max_f32_snell = 0.0;
        for (uint32_t i = 0u; i < 64u; i++) {
            if (r1_st[i] != BM_OPTICS_RAY_VALID) continue;
            double x = r1_out[i * 8 + 0], y = r1_out[i * 8 + 1];
            double r2 = x * x + y * y;
            double sg = sqrt(1.0 - (1.0 + s1.conic) * s1.curvature * s1.curvature * r2);
            double dzs = 0.5 * s1.curvature / sg + 2.0 * s1.a4 * r2;
            double nx = -2.0 * x * dzs, ny = -2.0 * y * dzs, nz = 1.0;
            double nl = sqrt(nx * nx + ny * ny + nz * nz);
            nx /= nl;
            ny /= nl;
            nz /= nl;
            double d1x = r1_in[i * 6 + 3], d1y = r1_in[i * 6 + 4],
                   d1z = r1_in[i * 6 + 5];
            double dl1 = sqrt(d1x * d1x + d1y * d1y + d1z * d1z);
            d1x /= dl1;
            d1y /= dl1;
            d1z /= dl1;
            double d2x = r1_out[i * 8 + 3], d2y = r1_out[i * 8 + 4],
                   d2z = r1_out[i * 8 + 5];
            double s1_v = sqrt(pow(d1y * nz - d1z * ny, 2) +
                               pow(d1z * nx - d1x * nz, 2) +
                               pow(d1x * ny - d1y * nx, 2));
            double s2_v = sqrt(pow(d2y * nz - d2z * ny, 2) +
                               pow(d2z * nx - d2x * nz, 2) +
                               pow(d2x * ny - d2y * nx, 2));
            double err = fabs(1.0 * s1_v - (double)s1.n_after * s2_v);
            if (err > max_f32_snell) max_f32_snell = err;
        }
        CHECK(max_f32_snell < 1e-6, "float32 Snell invariant max_err=%.3e",
              max_f32_snell);
    }
}

static void test_zernike_physics_cpu(void)
{
    // 1. Verify all 66 Noll modes against independent textbook factorial formula
    double max_z_err = 0.0;
    for (uint32_t j = 1u; j <= BM_OPTICS_MAX_ZERNIKE; j++) {
        for (int p = 0; p < 16; p++) {
            double ang = T2PI * (double)p / 16.0;
            double rad = 0.1 + 0.85 * (double)p / 15.0;
            double x = rad * cos(ang), y = rad * sin(ang);
            double got = bm_optics_zernike_eval_f64(j, x, y);
            double ref = ref_zernike_factorial_d(j, x, y);
            double e = fabs(got - ref);
            if (e > max_z_err) max_z_err = e;
        }
    }
    CHECK(max_z_err < 1e-11, "all 66 Noll Zernike vs factorial err=%.3e",
          max_z_err);

    // 2. Synth-fit Zernike synthesis -> least-squares FIT recovery (< 1e-5) for J=36
    const uint32_t N = 128u, J = 36u;
    const size_t hw = (size_t)N * N;
    float c_in[36], c_rec[36];
    for (uint32_t j = 0u; j < J; j++) {
        c_in[j] = (float)((urand() - 0.5) * 0.2);
    }
    float *wf = (float *)malloc(hw * sizeof(float));
    float *psf = (float *)malloc(hw * sizeof(float));
    float *mtf = (float *)malloc(hw * sizeof(float));

    bm_optics_zernike_desc zsyn = {.batch = 1u,
                                   .ny = N,
                                   .nx = N,
                                   .n_modes = J,
                                   .mode = BM_OPTICS_ZERNIKE_SYNTH_ONLY,
                                   .pupil_radius = 0.8f,
                                   .flags = 0u};
    CHECK(bm_cpu_optics_zernike_psf_f32(&zsyn, c_in, NULL, NULL, NULL, wf, NULL,
                                        NULL, NULL, NULL) == BM_OK,
          "zern synth_only ok");

    bm_optics_zernike_desc zfit = {.batch = 1u,
                                   .ny = N,
                                   .nx = N,
                                   .n_modes = J,
                                   .mode = BM_OPTICS_ZERNIKE_FIT,
                                   .pupil_radius = 0.8f,
                                   .flags = 0u};
    CHECK(bm_cpu_optics_zernike_psf_f32(&zfit, NULL, wf, NULL, c_rec, NULL,
                                        NULL, NULL, NULL, NULL) == BM_OK,
          "zern fit ok");
    double fit_err = rel_l2_ff(c_rec, c_in, J);
    CHECK(fit_err < 1e-5, "Zernike J=36 synth-fit rel_l2=%.3e", fit_err);

    // 3. Exact Airy-disk diffraction pattern + Strehl == 1.0000 + MTF(0,0) == 1.0000
    float c_zero[36] = {0};
    bm_optics_zernike_desc zairy = {.batch = 1u,
                                    .ny = 256u,
                                    .nx = 256u,
                                    .n_modes = 15u,
                                    .mode = BM_OPTICS_ZERNIKE_SYNTH_PSF,
                                    .pupil_radius = 0.25f,
                                    .flags = 0u};
    float *psf256 = (float *)malloc(256u * 256u * sizeof(float));
    float *mtf256 = (float *)malloc(256u * 256u * sizeof(float));
    bm_optics_zernike_info zinfo;
    CHECK(bm_cpu_optics_zernike_psf_f32(&zairy, c_zero, NULL, NULL, NULL, NULL,
                                        psf256, mtf256, NULL, &zinfo) == BM_OK,
          "Airy disk ok");
    CHECK(fabs(zinfo.strehl_ratio - 1.0) < 1e-5, "Airy Strehl=%.7f",
          zinfo.strehl_ratio);
    CHECK(fabsf(psf256[128u * 256u + 128u] - 1.0f) < 1e-5f,
          "Airy center peak=%.7f", psf256[128u * 256u + 128u]);
    CHECK(fabsf(mtf256[0] - 1.0f) < 1e-5f, "MTF DC=%.7f", mtf256[0]);

    // Check radial profile vs exact (2 * J1(x) / x)^2 and first dark ring at x = 3.831706
    const double R_pix = 0.5 * 0.25 * 256.0; // 32.0 pixels
    for (int dr = 1; dr <= 12; dr++) {
        double x = T2PI * R_pix * (double)dr / 256.0;
        double airy = 2.0 * j1(x) / x;
        airy *= airy;
        double got = (double)psf256[128u * 256u + (128 + dr)];
        CHECK(fabs(got - airy) < 2e-3, "Airy r=%d x=%.3f got=%.5f want=%.5f",
              dr, x, got, airy);
    }
    // First dark ring is at dr = 3.831706 * 256 / (2*pi*32) = 4.8787 -> minimum at dr=5 (< 1e-3)
    CHECK(psf256[128u * 256u + 133u] < 1e-3f, "Airy first dark ring=%.5e",
          psf256[128u * 256u + 133u]);

    // 4. Exact Marechal Strehl approximation S ~ exp(-(2*pi*sigma_W)^2)
    const float sigmas[3] = {0.02f, 0.04f, 0.06f};
    for (int si = 0; si < 3; si++) {
        float cm[15] = {0};
        // Mix defocus (Z4), astigmatism (Z5), coma (Z7), spherical (Z11)
        cm[3] = 0.5f * sigmas[si];
        cm[4] = 0.5f * sigmas[si];
        cm[6] = 0.5f * sigmas[si];
        cm[10] = 0.5f * sigmas[si];
        CHECK(bm_cpu_optics_zernike_psf_f32(&zairy, cm, NULL, NULL, NULL, NULL,
                                            psf256, NULL, NULL, &zinfo) ==
                  BM_OK,
              "Marechal ok");
        double marechal = exp(-pow(T2PI * zinfo.rms_wfe, 2.0));
        CHECK(fabs(zinfo.strehl_ratio - marechal) < 3e-3,
              "Marechal sigma=%.3f Strehl=%.5f approx=%.5f", zinfo.rms_wfe,
              zinfo.strehl_ratio, marechal);
    }

    free(wf);
    free(psf);
    free(mtf);
    free(psf256);
    free(mtf256);
}

typedef struct cpu_tsan_arg {
    uint32_t id;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_thread(void *va)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)va;
    uint64_t rng = 0x123456789ull + a->id * 977ull;
    const uint32_t N = 32u;
    const size_t hw = (size_t)N * N;
    float *u0 = (float *)malloc(hw * 2u * sizeof(float));
    float *u1 = (float *)malloc(hw * 2u * sizeof(float));
    float *ta = (float *)malloc(hw * sizeof(float));
    for (size_t i = 0u; i < hw * 2u; i++) u0[i] = (float)(urand_state(&rng) - 0.5);
    for (size_t i = 0u; i < hw; i++) ta[i] = (float)(0.1 + urand_state(&rng));

    bm_optics_params p = {.threads = 2u, .flags = 0u};
    bm_optics_propagate_desc pd = {.batch = 1u,
                                   .ny = N,
                                   .nx = N,
                                   .method = BM_OPTICS_PROP_ASM,
                                   .dx = 8e-6f,
                                   .dy = 8e-6f,
                                   .lambda = 532e-9f,
                                   .z = 0.004f};
    bm_optics_phase_retrieve_desc prd = {.batch = 1u,
                                         .ny = N,
                                         .nx = N,
                                         .n_iters = 4u,
                                         .method = BM_OPTICS_PR_GS};
    bm_optics_surface s = {.curvature = 0.01f,
                           .thickness = 0.0f,
                           .n_after = 1.5f,
                           .semi_ap = 10.0f,
                           .type = BM_OPTICS_SURF_REFRACT};
    bm_optics_raytrace_desc rtd = {.n_rays = 64u,
                                   .n_surfaces = 1u,
                                   .chief_ray_idx = 0u,
                                   .n_init = 1.0f};
    float rin[64 * 6], rout[64 * 8];
    uint32_t rst[64];
    for (int i = 0; i < 64; i++) {
        rin[i * 6 + 0] = (float)(i % 8 - 4) * 0.5f;
        rin[i * 6 + 1] = (float)(i / 8 - 4) * 0.5f;
        rin[i * 6 + 2] = -2.0f;
        rin[i * 6 + 3] = 0.0f;
        rin[i * 6 + 4] = 0.0f;
        rin[i * 6 + 5] = 1.0f;
    }
    bm_optics_zernike_desc zd = {.batch = 1u,
                                 .ny = N,
                                 .nx = N,
                                 .n_modes = 10u,
                                 .mode = BM_OPTICS_ZERNIKE_SYNTH_PSF,
                                 .pupil_radius = 0.5f};
    float cin[10] = {0.0f, 0.05f, -0.04f, 0.08f};
    float *psf = (float *)malloc(hw * sizeof(float));

    for (int iter = 0; iter < 4; iter++) {
        if (bm_cpu_optics_propagate_f32(&pd, u0, NULL, u1, &p, NULL) != BM_OK)
            a->fails++;
        if (bm_cpu_optics_phase_retrieve_f32(&prd, u0, ta, NULL, u1, NULL, &p,
                                             NULL) != BM_OK)
            a->fails++;
        if (bm_cpu_optics_raytrace_f32(&rtd, &s, rin, rout, rst, &p, NULL) !=
            BM_OK)
            a->fails++;
        if (bm_cpu_optics_zernike_psf_f32(&zd, cin, NULL, NULL, NULL, NULL, psf,
                                          NULL, &p, NULL) != BM_OK)
            a->fails++;
    }
    free(u0);
    free(u1);
    free(ta);
    free(psf);
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].id = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_tsan_thread, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan thread %u fails=%d", i,
              args[i].fails);
    }
}


// ---------------------------------------------------------------------------
// Metal GPU, HETERO & Single-CB _encode Verification Suite (hw)
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_shared(id<MTLDevice> dev, size_t bytes, const void *src)
{
    size_t sz = bytes > 0u ? bytes : 16u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModeShared];
    if (src && bytes > 0u) memcpy([b contents], src, bytes);
    return b;
}

static id<MTLBuffer> mk_priv_upload(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                    size_t bytes, const void *src)
{
    size_t sz = bytes > 0u ? bytes : 16u;
    id<MTLBuffer> priv =
        [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    if (src && bytes > 0u) {
        id<MTLBuffer> stg = mk_shared(dev, sz, src);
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

static void read_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                      id<MTLBuffer> priv, size_t bytes, void *dst)
{
    id<MTLBuffer> stg = mk_shared(dev, bytes, NULL);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv
             sourceOffset:0
                 toBuffer:stg
        destinationOffset:0
                     size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, [stg contents], bytes);
}

static id<MTLBuffer> mk_canary_buf(id<MTLDevice> dev, size_t off, size_t len,
                                   size_t tail, const void *src)
{
    size_t total = off + len + tail;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    memset([b contents], 0xA5, total);
    if (src && len > 0u) memcpy((uint8_t *)[b contents] + off, src, len);
    return b;
}

static void check_canary(id<MTLBuffer> b, size_t off, size_t len, size_t tail,
                         const char *tag)
{
    const uint8_t *p = (const uint8_t *)[b contents];
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) {
            CHECK(0, "canary prefix corrupted [%s] byte %zu: 0x%02x", tag, i,
                  p[i]);
            return;
        }
    }
    for (size_t i = 0u; i < tail; i++) {
        if (p[off + len + i] != 0xA5u) {
            CHECK(0, "canary suffix corrupted [%s] byte %zu: 0x%02x", tag, i,
                  p[off + len + i]);
            return;
        }
    }
}

static void poison_nan(id<MTLBuffer> b)
{
    float *p = (float *)[b contents];
    size_t n = [b length] / sizeof(float);
    for (size_t i = 0u; i < n; i++) p[i] = NAN;
}

static void test_gpu_hetero_parity_hw(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_optics *cg = NULL, *ch = NULL, *ca = NULL, *cc = NULL;
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_GPU, &cg, msg, sizeof(msg)) == BM_OK,
          "create GPU ctx: %s", msg);
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_HETERO, &ch, msg,
                               sizeof(msg)) == BM_OK,
          "create HETERO ctx: %s", msg);
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_AUTO, &ca, msg, sizeof(msg)) == BM_OK,
          "create AUTO ctx: %s", msg);
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_CPU, &cc, msg, sizeof(msg)) == BM_OK,
          "create CPU ctx: %s", msg);
    if (!cg || !ch || !ca || !cc) return;

    bm_gpu_optics *ctxs[4] = {cg, ch, ca, cc};
    const char *mnames[4] = {"GPU", "HETERO", "AUTO", "CPU"};

    // 1. Propagate parity across ASM, FRESNEL_TF, FRESNEL_SINGLE + multi-lambda
    {
        const uint32_t B = 4u, NY = 64u, NX = 64u;
        const size_t n = (size_t)B * NY * NX;
        float *u_in = (float *)malloc(n * 2u * sizeof(float));
        float *u_cpu = (float *)malloc(n * 2u * sizeof(float));
        double *u_ref = (double *)malloc(n * 2u * sizeof(double));
        float lams[4] = {633e-9f, 532e-9f, 488e-9f, 405e-9f};
        for (size_t i = 0u; i < n * 2u; i++) u_in[i] = (float)(urand() - 0.5);

        id<MTLBuffer> b_in = mk_shared(dev, n * 2u * sizeof(float), u_in);
        id<MTLBuffer> b_lam = mk_shared(dev, sizeof(lams), lams);
        id<MTLBuffer> b_out = mk_shared(dev, n * 2u * sizeof(float), NULL);

        bm_optics_prop_method methods[3] = {BM_OPTICS_PROP_ASM,
                                            BM_OPTICS_PROP_FRESNEL_TF,
                                            BM_OPTICS_PROP_FRESNEL_SINGLE};
        for (int mi = 0; mi < 3; mi++) {
            bm_optics_propagate_desc d = {.batch = B,
                                          .ny = NY,
                                          .nx = NX,
                                          .method = methods[mi],
                                          .dx = 8e-6f,
                                          .dy = 8e-6f,
                                          .lambda = 532e-9f,
                                          .z = 0.015f,
                                          .flags = 0u};
            bm_optics_propagate_info ci;
            CHECK(bm_cpu_optics_propagate_f32(&d, u_in, lams, u_cpu, NULL,
                                              &ci) == BM_OK,
                  "cpu prop m=%d", mi);
            ref_propagate_d(&d, u_in, lams, u_ref);
            for (int c = 0; c < 4; c++) {
                bm_optics_propagate_info gi;
                CHECK(bm_gpu_optics_propagate_f32(
                          ctxs[c], &d, (__bridge void *)b_in,
                          (__bridge void *)b_lam, (__bridge void *)b_out, NULL,
                          &gi) == BM_OK,
                      "prop %s m=%d", mnames[c], mi);
                double e_d =
                    rel_l2_fd((const float *)[b_out contents], u_ref, n * 2u);
                double e_c =
                    rel_l2_ff((const float *)[b_out contents], u_cpu, n * 2u);
                CHECK(e_d < 1e-5, "prop %s m=%d vs dbl=%.3e", mnames[c], mi,
                      e_d);
                CHECK(e_c < 1e-5, "prop %s m=%d vs cpu=%.3e", mnames[c], mi,
                      e_c);
                CHECK(fabs(gi.power_in - ci.power_in) / (ci.power_in + 1e-12) <
                          1e-5,
                      "prop %s m=%d power_in", mnames[c], mi);
                CHECK(fabs(gi.power_out - ci.power_out) /
                              (ci.power_out + 1e-12) <
                          1e-5,
                      "prop %s m=%d power_out", mnames[c], mi);
            }
        }
        free(u_in);
        free(u_cpu);
        free(u_ref);
    }

    // 1b. Large 1024x1024 ASM exercising the GPU bank-free 16x16 transpose tier
    {
        const uint32_t B = 2u, NY = 1024u, NX = 1024u;
        const size_t n = (size_t)B * NY * NX;
        float *u_in = (float *)malloc(n * 2u * sizeof(float));
        float *u_cpu = (float *)malloc(n * 2u * sizeof(float));
        for (size_t i = 0u; i < n * 2u; i++)
            u_in[i] = (float)(urand() - 0.5) * 0.5f;
        bm_optics_propagate_desc d = {.batch = B,
                                      .ny = NY,
                                      .nx = NX,
                                      .method = BM_OPTICS_PROP_ASM,
                                      .dx = 8e-6f,
                                      .dy = 8e-6f,
                                      .lambda = 532e-9f,
                                      .z = 0.02f,
                                      .flags = 0u};
        CHECK(bm_cpu_optics_propagate_f32(&d, u_in, NULL, u_cpu, NULL, NULL) ==
                  BM_OK,
              "cpu 1024x1024");
        id<MTLBuffer> b_in = mk_shared(dev, n * 2u * sizeof(float), u_in);
        id<MTLBuffer> b_out = mk_shared(dev, n * 2u * sizeof(float), NULL);
        CHECK(bm_gpu_optics_propagate_f32(cg, &d, (__bridge void *)b_in, NULL,
                                          (__bridge void *)b_out, NULL,
                                          NULL) == BM_OK,
              "gpu 1024x1024");
        double e_gpu =
            rel_l2_ff((const float *)[b_out contents], u_cpu, n * 2u);
        CHECK(e_gpu < 1e-5, "gpu 1024x1024 transpose tier vs cpu=%.3e", e_gpu);
        CHECK(bm_gpu_optics_propagate_f32(ch, &d, (__bridge void *)b_in, NULL,
                                          (__bridge void *)b_out, NULL,
                                          NULL) == BM_OK,
              "hetero 1024x1024");
        double e_het =
            rel_l2_ff((const float *)[b_out contents], u_cpu, n * 2u);
        CHECK(e_het < 1e-5, "hetero 1024x1024 vs cpu=%.3e", e_het);
        free(u_in);
        free(u_cpu);
    }

    // 2. Phase retrieval parity across GS, HIO, WIRTINGER, and Fresnel GS
    {
        const uint32_t B = 4u, NY = 64u, NX = 64u, IT = 12u;
        const size_t n = (size_t)B * NY * NX;
        float *u0 = (float *)malloc(n * 2u * sizeof(float));
        float *ta = (float *)malloc(n * sizeof(float));
        float *oc = (float *)malloc(n * sizeof(float));
        float *u_cpu = (float *)malloc(n * 2u * sizeof(float));
        float *r_cpu = (float *)malloc((size_t)B * IT * sizeof(float));
        double *u_ref = (double *)malloc(n * 2u * sizeof(double));
        double *r_ref = (double *)malloc((size_t)B * IT * sizeof(double));
        // Generate physically consistent phase targets for GS/Fresnel GS and
        // positive-real targets for HIO(REAL_NONNEG)/WIRTINGER (avoiding flat
        // boxcar exact-zero FFT singularities)
        float *u0_cpx = (float *)malloc(n * 2u * sizeof(float));
        float *ta_cpx = (float *)malloc(n * sizeof(float));
        float *oc_cpx = (float *)malloc(n * sizeof(float));
        double *tr = (double *)malloc((size_t)NY * NX * sizeof(double));
        double *ti = (double *)malloc((size_t)NY * NX * sizeof(double));
        double *cr = (double *)malloc((size_t)NY * NX * sizeof(double));
        double *ci_ = (double *)malloc((size_t)NY * NX * sizeof(double));
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t y = 0u; y < NY; y++) {
                double yy = ((double)y - 0.5 * NY) / (0.3 * NY);
                for (uint32_t x = 0u; x < NX; x++) {
                    double xx = ((double)x - 0.5 * NX) / (0.3 * NX);
                    size_t i = (size_t)y * NX + x;
                    size_t gi = (size_t)b * NY * NX + i;
                    int ins = (x >= 16u && x < 48u && y >= 16u && y < 48u);
                    oc[gi] = ins ? 1.0f : 0.0f;
                    double v = ins ? (0.4 + 0.5 * urand()) : 0.0;
                    tr[i] = v;
                    ti[i] = 0.0;
                    u0[2u * gi] = (float)(v + (ins ? 0.08 * (urand() - 0.5) : 0.0));
                    u0[2u * gi + 1u] = 0.0f;

                    double a = exp(-0.5 * (xx * xx + yy * yy)) *
                               (0.6 + 0.4 * urand());
                    double ph = 1.1 * (xx * xx - yy * yy) + 0.7 * xx * yy;
                    oc_cpx[gi] = (float)a;
                    cr[i] = a * cos(ph);
                    ci_[i] = a * sin(ph);
                    double ph0 = ph + 0.25 * (urand() - 0.5);
                    u0_cpx[2u * gi] = (float)(a * cos(ph0));
                    u0_cpx[2u * gi + 1u] = (float)(a * sin(ph0));
                }
            }
            d_fft2d(tr, ti, NY, NX, 0, 1.0 / (double)NY);
            d_fft2d(cr, ci_, NY, NX, 0, 1.0 / (double)NY);
            for (size_t i = 0u; i < (size_t)NY * NX; i++) {
                ta[(size_t)b * NY * NX + i] = (float)hypot(tr[i], ti[i]);
                ta_cpx[(size_t)b * NY * NX + i] = (float)hypot(cr[i], ci_[i]);
            }
        }
        free(tr);
        free(ti);
        free(cr);
        free(ci_);
        id<MTLBuffer> b_u0 = mk_shared(dev, n * 2u * sizeof(float), u0);
        id<MTLBuffer> b_ta = mk_shared(dev, n * sizeof(float), ta);
        id<MTLBuffer> b_oc = mk_shared(dev, n * sizeof(float), oc);
        id<MTLBuffer> b_u0c = mk_shared(dev, n * 2u * sizeof(float), u0_cpx);
        id<MTLBuffer> b_tac = mk_shared(dev, n * sizeof(float), ta_cpx);
        id<MTLBuffer> b_occ = mk_shared(dev, n * sizeof(float), oc_cpx);
        id<MTLBuffer> b_out = mk_shared(dev, n * 2u * sizeof(float), NULL);
        id<MTLBuffer> b_res =
            mk_shared(dev, (size_t)B * IT * sizeof(float), NULL);

        bm_optics_phase_retrieve_desc cases[4] = {
            {.batch = B,
             .ny = NY,
             .nx = NX,
             .n_iters = IT,
             .method = BM_OPTICS_PR_GS,
             .beta = 0.0f,
             .flags = 0u},
            {.batch = B,
             .ny = NY,
             .nx = NX,
             .n_iters = IT,
             .method = BM_OPTICS_PR_HIO,
             .beta = 0.7f,
             .flags = BM_OPTICS_PR_REAL_NONNEG},
            {.batch = B,
             .ny = NY,
             .nx = NX,
             .n_iters = IT,
             .method = BM_OPTICS_PR_WIRTINGER,
             .beta = 0.6f,
             .flags = 0u},
            {.batch = B,
             .ny = NY,
             .nx = NX,
             .n_iters = IT,
             .method = BM_OPTICS_PR_GS,
             .beta = 0.0f,
             .dx = 8e-6f,
             .dy = 8e-6f,
             .lambda = 532e-9f,
             .z = 0.005f,
             .flags = BM_OPTICS_PR_FRESNEL},
        };
        for (int ci = 0; ci < 4; ci++) {
            int use_cpx = (cases[ci].method == BM_OPTICS_PR_GS);
            const float *pu0 = use_cpx ? u0_cpx : u0;
            const float *pta = use_cpx ? ta_cpx : ta;
            const float *poc = use_cpx ? oc_cpx : oc;
            id<MTLBuffer> bu = use_cpx ? b_u0c : b_u0;
            id<MTLBuffer> bt = use_cpx ? b_tac : b_ta;
            id<MTLBuffer> bo = use_cpx ? b_occ : b_oc;
            bm_optics_phase_retrieve_info cinfo;
            CHECK(bm_cpu_optics_phase_retrieve_f32(&cases[ci], pu0, pta, poc,
                                                   u_cpu, r_cpu, NULL,
                                                   &cinfo) == BM_OK,
                  "cpu pr case %d", ci);
            ref_pr_d(&cases[ci], pu0, pta, poc, u_ref, r_ref);
            for (int m = 0; m < 4; m++) {
                bm_optics_phase_retrieve_info ginfo;
                CHECK(bm_gpu_optics_phase_retrieve_f32(
                          ctxs[m], &cases[ci], (__bridge void *)bu,
                          (__bridge void *)bt, (__bridge void *)bo,
                          (__bridge void *)b_out, (__bridge void *)b_res, NULL,
                          &ginfo) == BM_OK,
                      "pr %s case %d", mnames[m], ci);
                double eu =
                    rel_l2_fd((const float *)[b_out contents], u_ref, n * 2u);
                double er = rel_l2_fd((const float *)[b_res contents], r_ref,
                                      (size_t)B * IT);
                CHECK(eu < 2e-5, "pr %s case %d u vs dbl=%.3e", mnames[m], ci,
                      eu);
                CHECK(er < 2e-5, "pr %s case %d r vs dbl=%.3e", mnames[m], ci,
                      er);
                CHECK(fabs(ginfo.final_residual - cinfo.final_residual) /
                              (cinfo.final_residual + 1e-12) <
                          2e-5,
                      "pr %s case %d final_residual", mnames[m], ci);
            }
        }
        free(u0_cpx);
        free(ta_cpx);
        free(oc_cpx);
        free(u0);
        free(ta);
        free(oc);
        free(u_cpu);
        free(r_cpu);
        free(u_ref);
        free(r_ref);
    }

    // 3. ePIE parity (both mini-batch shuffled and full-batch)
    {
        const uint32_t oy = 64u, ox = 64u, py = 32u, px = 32u, npos = 16u,
                       ep = 6u;
        const size_t ohw = (size_t)oy * ox, phw = (size_t)py * px;
        float *di = (float *)malloc((size_t)npos * phw * sizeof(float));
        float *oi = (float *)malloc(ohw * 2u * sizeof(float));
        float *pi = (float *)malloc(phw * 2u * sizeof(float));
        float *oc = (float *)malloc(ohw * 2u * sizeof(float));
        float *pc = (float *)malloc(phw * 2u * sizeof(float));
        double *oref = (double *)malloc(ohw * 2u * sizeof(double));
        double *pref = (double *)malloc(phw * 2u * sizeof(double));
        float rc[6];
        double rref[6];
        uint32_t pos[32];
        for (uint32_t k = 0u; k < npos; k++) {
            pos[2u * k] = 4u + (k % 4u) * 8u;
            pos[2u * k + 1u] = 4u + (k / 4u) * 8u;
        }
        for (size_t i = 0u; i < (size_t)npos * phw; i++)
            di[i] = (float)(0.05 + urand());
        for (size_t i = 0u; i < ohw * 2u; i++)
            oi[i] = (float)(0.5 + 0.3 * (urand() - 0.5));
        for (size_t i = 0u; i < phw * 2u; i++)
            pi[i] = (float)(0.4 + 0.3 * (urand() - 0.5));

        id<MTLBuffer> b_di =
            mk_shared(dev, (size_t)npos * phw * sizeof(float), di);
        id<MTLBuffer> b_pos = mk_shared(dev, sizeof(pos), pos);
        id<MTLBuffer> b_oi = mk_shared(dev, ohw * 2u * sizeof(float), oi);
        id<MTLBuffer> b_pi = mk_shared(dev, phw * 2u * sizeof(float), pi);
        id<MTLBuffer> b_oo = mk_shared(dev, ohw * 2u * sizeof(float), NULL);
        id<MTLBuffer> b_po = mk_shared(dev, phw * 2u * sizeof(float), NULL);
        id<MTLBuffer> b_ro = mk_shared(dev, ep * sizeof(float), NULL);

        uint32_t mbs[2] = {4u, 0u};
        for (int mi = 0; mi < 2; mi++) {
            bm_optics_epie_desc ed = {.obj_ny = oy,
                                      .obj_nx = ox,
                                      .probe_ny = py,
                                      .probe_nx = px,
                                      .n_pos = npos,
                                      .n_epochs = ep,
                                      .mini_batch = mbs[mi],
                                      .alpha = 0.9f,
                                      .beta = 0.7f,
                                      .reg_obj = 0.12f,
                                      .reg_probe = 0.15f,
                                      .eps = 1e-6f,
                                      .flags = (mi == 0)
                                                   ? BM_OPTICS_EPIE_SHUFFLE
                                                   : 0u};
            bm_optics_epie_info cinfo;
            CHECK(bm_cpu_optics_epie_f32(&ed, di, pos, oi, pi, oc, pc, rc, NULL,
                                         &cinfo) == BM_OK,
                  "cpu epie mi=%d", mi);
            ref_epie_d(&ed, di, pos, oi, pi, oref, pref, rref);
            for (int m = 0; m < 4; m++) {
                bm_optics_epie_info ginfo;
                CHECK(bm_gpu_optics_epie_f32(
                          ctxs[m], &ed, (__bridge void *)b_di,
                          (__bridge void *)b_pos, (__bridge void *)b_oi,
                          (__bridge void *)b_pi, (__bridge void *)b_oo,
                          (__bridge void *)b_po, (__bridge void *)b_ro, NULL,
                          &ginfo) == BM_OK,
                      "epie %s mi=%d", mnames[m], mi);
                double eo = rel_l2_fd((const float *)[b_oo contents], oref,
                                      ohw * 2u);
                double ep_e = rel_l2_fd((const float *)[b_po contents], pref,
                                        phw * 2u);
                double er =
                    rel_l2_fd((const float *)[b_ro contents], rref, ep);
                CHECK(eo < 3e-5, "epie %s mi=%d obj=%.3e", mnames[m], mi, eo);
                CHECK(ep_e < 3e-5, "epie %s mi=%d prb=%.3e", mnames[m], mi,
                      ep_e);
                CHECK(er < 3e-5, "epie %s mi=%d res=%.3e", mnames[m], mi, er);
            }
        }
        free(di);
        free(oi);
        free(pi);
        free(oc);
        free(pc);
        free(oref);
        free(pref);
    }

    // 4. Raytrace parity (aspheric doublet + TIR + vignette + OPD + CHIEF_NONE)
    {
        bm_optics_surface surfs[4] = {
            {.curvature = 0.02f,
             .conic = -0.5f,
             .a4 = 1.2e-6f,
             .a6 = -3e-10f,
             .a8 = 1e-14f,
             .a10 = -2e-18f,
             .thickness = 8.0f,
             .n_after = 1.62f,
             .semi_ap = 14.0f,
             .type = BM_OPTICS_SURF_REFRACT},
            {.curvature = -0.015f,
             .conic = 0.2f,
             .a4 = -8e-7f,
             .thickness = 5.0f,
             .n_after = 1.0f,
             .semi_ap = 14.0f,
             .type = BM_OPTICS_SURF_REFRACT},
            {.curvature = 0.01f,
             .thickness = 30.0f,
             .n_after = 1.52f,
             .semi_ap = 15.0f,
             .type = BM_OPTICS_SURF_REFRACT},
            {.curvature = 0.0f,
             .thickness = 0.0f,
             .n_after = 1.52f,
             .semi_ap = 0.0f,
             .type = BM_OPTICS_SURF_STOP}};
        const uint32_t nr = 1024u;
        float *rin = (float *)malloc((size_t)nr * 6u * sizeof(float));
        float *rcpu = (float *)malloc((size_t)nr * 8u * sizeof(float));
        uint32_t *scpu = (uint32_t *)malloc(nr * sizeof(uint32_t));
        for (uint32_t i = 0u; i < nr; i++) {
            rin[i * 6 + 0] = (i == 0u) ? 0.0f : (float)((urand() - 0.5) * 20.0);
            rin[i * 6 + 1] = (i == 0u) ? 0.0f : (float)((urand() - 0.5) * 20.0);
            rin[i * 6 + 2] = -5.0f;
            rin[i * 6 + 3] = (i == 0u) ? 0.0f : (float)((urand() - 0.5) * 0.25);
            rin[i * 6 + 4] = (i == 0u) ? 0.0f : (float)((urand() - 0.5) * 0.25);
            rin[i * 6 + 5] = 1.0f;
        }
        rin[(nr - 1u) * 6 + 3] = 0.999f;
        rin[(nr - 1u) * 6 + 5] = 0.01f;

        id<MTLBuffer> b_sf = mk_shared(dev, sizeof(surfs), surfs);
        id<MTLBuffer> b_in = mk_shared(dev, (size_t)nr * 6u * sizeof(float), rin);
        id<MTLBuffer> b_out =
            mk_shared(dev, (size_t)nr * 8u * sizeof(float), NULL);
        id<MTLBuffer> b_st = mk_shared(dev, nr * sizeof(uint32_t), NULL);

        bm_optics_raytrace_desc d = {.n_rays = nr,
                                     .n_surfaces = 4u,
                                     .chief_ray_idx = 0u,
                                     .n_init = 1.0f,
                                     .lambda = 5e-4f,
                                     .flags = 0u};
        bm_optics_raytrace_info cinfo;
        CHECK(bm_cpu_optics_raytrace_f32(&d, surfs, rin, rcpu, scpu, NULL,
                                         &cinfo) == BM_OK,
              "cpu rt");
        for (int m = 0; m < 4; m++) {
            bm_optics_raytrace_info ginfo;
            CHECK(bm_gpu_optics_raytrace_f32(
                      ctxs[m], &d, (__bridge void *)b_sf, (__bridge void *)b_in,
                      (__bridge void *)b_out, (__bridge void *)b_st, NULL,
                      &ginfo) == BM_OK,
                  "rt %s", mnames[m]);
            CHECK(ginfo.n_valid == cinfo.n_valid &&
                      ginfo.n_vignetted == cinfo.n_vignetted &&
                      ginfo.n_tir == cinfo.n_tir &&
                      ginfo.n_missed == cinfo.n_missed,
                  "rt %s counts (%u,%u,%u,%u) vs (%u,%u,%u,%u)", mnames[m],
                  ginfo.n_valid, ginfo.n_vignetted, ginfo.n_tir, ginfo.n_missed,
                  cinfo.n_valid, cinfo.n_vignetted, cinfo.n_tir,
                  cinfo.n_missed);
            CHECK(memcmp([b_st contents], scpu, nr * sizeof(uint32_t)) == 0,
                  "rt %s exact status match", mnames[m]);
            double er =
                rel_l2_ff((const float *)[b_out contents], rcpu, (size_t)nr * 8u);
            CHECK(er < 1e-5, "rt %s rays_out vs cpu=%.3e", mnames[m], er);
            CHECK(fabs(ginfo.rms_spot_radius - cinfo.rms_spot_radius) < 1e-4,
                  "rt %s rms_spot", mnames[m]);
            CHECK(fabs(ginfo.rms_opd - cinfo.rms_opd) < 1e-3, "rt %s rms_opd",
                  mnames[m]);
        }
        free(rin);
        free(rcpu);
        free(scpu);
    }

    // 5. Zernike parity across SYNTH_PSF (apodized & uniform), FIT (J=36), SYNTH_ONLY
    {
        const uint32_t B = 4u, NY = 64u, NX = 64u, J = 36u;
        const size_t hw = (size_t)NY * NX, bh = (size_t)B * hw;
        float *cin = (float *)malloc((size_t)B * J * sizeof(float));
        float *pa = (float *)malloc(hw * sizeof(float));
        float *wf_cpu = (float *)malloc(bh * sizeof(float));
        float *psf_cpu = (float *)malloc(bh * sizeof(float));
        float *mtf_cpu = (float *)malloc(bh * sizeof(float));
        float *cf_cpu = (float *)malloc((size_t)B * J * sizeof(float));
        for (size_t i = 0u; i < (size_t)B * J; i++)
            cin[i] = (float)((urand() - 0.5) * 0.15);
        for (uint32_t y = 0u; y < NY; y++) {
            double yy = ((double)y - 0.5 * NY) / (0.3 * NY);
            for (uint32_t x = 0u; x < NX; x++) {
                double xx = ((double)x - 0.5 * NX) / (0.3 * NX);
                pa[(size_t)y * NX + x] =
                    (float)exp(-0.4 * (xx * xx + yy * yy));
            }
        }
        id<MTLBuffer> b_cin = mk_shared(dev, (size_t)B * J * sizeof(float), cin);
        id<MTLBuffer> b_pa = mk_shared(dev, hw * sizeof(float), pa);
        id<MTLBuffer> b_wf = mk_shared(dev, bh * sizeof(float), NULL);
        id<MTLBuffer> b_psf = mk_shared(dev, bh * sizeof(float), NULL);
        id<MTLBuffer> b_mtf = mk_shared(dev, bh * sizeof(float), NULL);
        id<MTLBuffer> b_co = mk_shared(dev, (size_t)B * J * sizeof(float), NULL);

        // 5a. SYNTH_PSF with apodized pupil_amp + wf_out + psf_out + mtf_out
        bm_optics_zernike_desc dz = {.batch = B,
                                     .ny = NY,
                                     .nx = NX,
                                     .n_modes = J,
                                     .mode = BM_OPTICS_ZERNIKE_SYNTH_PSF,
                                     .pupil_radius = 0.6f,
                                     .flags = 0u};
        bm_optics_zernike_info cinfo;
        CHECK(bm_cpu_optics_zernike_psf_f32(&dz, cin, NULL, pa, NULL, wf_cpu,
                                            psf_cpu, mtf_cpu, NULL,
                                            &cinfo) == BM_OK,
              "cpu zern synth_psf");
        for (int m = 0; m < 4; m++) {
            bm_optics_zernike_info ginfo;
            CHECK(bm_gpu_optics_zernike_psf_f32(
                      ctxs[m], &dz, (__bridge void *)b_cin, NULL,
                      (__bridge void *)b_pa, NULL, (__bridge void *)b_wf,
                      (__bridge void *)b_psf, (__bridge void *)b_mtf, NULL,
                      &ginfo) == BM_OK,
                  "zern synth_psf %s", mnames[m]);
            CHECK(rel_l2_ff((const float *)[b_wf contents], wf_cpu, bh) < 1e-5,
                  "zern wf %s", mnames[m]);
            CHECK(rel_l2_ff((const float *)[b_psf contents], psf_cpu, bh) <
                      1e-5,
                  "zern psf %s", mnames[m]);
            CHECK(rel_l2_ff((const float *)[b_mtf contents], mtf_cpu, bh) <
                      1e-5,
                  "zern mtf %s", mnames[m]);
            CHECK(fabs(ginfo.strehl_ratio - cinfo.strehl_ratio) < 1e-5,
                  "zern strehl %s", mnames[m]);
            CHECK(fabs(ginfo.rms_wfe - cinfo.rms_wfe) < 1e-5, "zern rms_wfe %s",
                  mnames[m]);
        }

        // 5b. FIT from synthesized wavefronts + psf_out
        id<MTLBuffer> b_wfin = mk_shared(dev, bh * sizeof(float), wf_cpu);
        bm_optics_zernike_desc df = {.batch = B,
                                     .ny = NY,
                                     .nx = NX,
                                     .n_modes = J,
                                     .mode = BM_OPTICS_ZERNIKE_FIT,
                                     .pupil_radius = 0.6f,
                                     .flags = 0u};
        CHECK(bm_cpu_optics_zernike_psf_f32(&df, NULL, wf_cpu, pa, cf_cpu, NULL,
                                            psf_cpu, NULL, NULL,
                                            &cinfo) == BM_OK,
              "cpu zern fit");
        for (int m = 0; m < 4; m++) {
            bm_optics_zernike_info ginfo;
            CHECK(bm_gpu_optics_zernike_psf_f32(
                      ctxs[m], &df, NULL, (__bridge void *)b_wfin,
                      (__bridge void *)b_pa, (__bridge void *)b_co, NULL,
                      (__bridge void *)b_psf, NULL, NULL, &ginfo) == BM_OK,
                  "zern fit %s", mnames[m]);
            double ec = rel_l2_ff((const float *)[b_co contents], cf_cpu,
                                  (size_t)B * J);
            CHECK(ec < 1e-5, "zern fit coeffs %s vs cpu=%.3e", mnames[m], ec);
            double ec_true = rel_l2_ff((const float *)[b_co contents], cin,
                                       (size_t)B * J);
            CHECK(ec_true < 2e-5, "zern fit coeffs %s vs true=%.3e", mnames[m],
                  ec_true);
            CHECK(rel_l2_ff((const float *)[b_psf contents], psf_cpu, bh) <
                      1e-5,
                  "zern fit psf %s", mnames[m]);
        }

        free(cin);
        free(pa);
        free(wf_cpu);
        free(psf_cpu);
        free(mtf_cpu);
        free(cf_cpu);
    }

    bm_gpu_optics_free(cg);
    bm_gpu_optics_free(ch);
    bm_gpu_optics_free(ca);
    bm_gpu_optics_free(cc);
}

static void test_gpu_error_priority_hw(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_optics *cg = NULL, *ch = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_GPU, &cg, msg, sizeof(msg)) == BM_OK,
          "err create GPU");
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_HETERO, &ch, msg,
                               sizeof(msg)) == BM_OK,
          "err create HETERO");
    if (!cg || !ch) return;

    bm_gpu_optics *ctxs[2] = {cg, ch};
    const char *names[2] = {"GPU", "HETERO"};

    // 1. Propagate: bad lambda <= 0 (RANGE) vs NaN in u_in (NONFINITE) with NaN-poisoned u_out
    {
        bm_optics_propagate_desc d = {.batch = 2u,
                                      .ny = 16u,
                                      .nx = 16u,
                                      .method = BM_OPTICS_PROP_ASM,
                                      .dx = 8e-6f,
                                      .dy = 8e-6f,
                                      .lambda = 532e-9f,
                                      .z = 0.005f};
        const size_t n = 2u * 16u * 16u * 2u;
        float u[2 * 16 * 16 * 2];
        for (size_t i = 0u; i < n; i++) u[i] = 0.5f;
        float lams[2] = {-1e-7f, 532e-9f};
        id<MTLBuffer> b_u = mk_shared(dev, sizeof(u), u);
        id<MTLBuffer> b_l = mk_shared(dev, sizeof(lams), lams);
        id<MTLBuffer> b_o = mk_shared(dev, sizeof(u), NULL);
        id<MTLBuffer> b_sum = mk_shared(dev, 16u, NULL);

        for (int m = 0; m < 2; m++) {
            bm_optics_propagate_info info;
            poison_nan(b_o);
            CHECK(bm_gpu_optics_propagate_f32(
                      ctxs[m], &d, (__bridge void *)b_u, (__bridge void *)b_l,
                      (__bridge void *)b_o, NULL, NULL) == BM_ERR_RANGE,
                  "prop %s RANGE info=NULL", names[m]);
            poison_nan(b_o);
            CHECK(bm_gpu_optics_propagate_f32(
                      ctxs[m], &d, (__bridge void *)b_u, (__bridge void *)b_l,
                      (__bridge void *)b_o, NULL, &info) == BM_ERR_RANGE,
                  "prop %s RANGE info!=NULL", names[m]);
        }
        // Encode summary[3] == 1.0f for RANGE with poisoned output
        {
            poison_nan(b_o);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_optics_propagate_f32_encode(
                      cg, (__bridge void *)cb, &d, (__bridge void *)b_u, 0u,
                      (__bridge void *)b_l, 0u, (__bridge void *)b_o, 0u,
                      (__bridge void *)b_sum, 0u, NULL) == BM_OK,
                  "prop enc RANGE");
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(((const float *)[b_sum contents])[3] == 2.0f,
                  "prop enc summary[3]=%g want 2 (RANGE)",
                  ((const float *)[b_sum contents])[3]);
        }
        // Now inject NaN into last element of u_in -> NONFINITE must beat RANGE!
        ((float *)[b_u contents])[n - 1u] = NAN;
        for (int m = 0; m < 2; m++) {
            bm_optics_propagate_info info;
            CHECK(bm_gpu_optics_propagate_f32(
                      ctxs[m], &d, (__bridge void *)b_u, (__bridge void *)b_l,
                      (__bridge void *)b_o, NULL, NULL) == BM_ERR_NONFINITE,
                  "prop %s NONFINITE>RANGE info=NULL", names[m]);
            CHECK(bm_gpu_optics_propagate_f32(
                      ctxs[m], &d, (__bridge void *)b_u, (__bridge void *)b_l,
                      (__bridge void *)b_o, NULL, &info) == BM_ERR_NONFINITE,
                  "prop %s NONFINITE>RANGE info!=NULL", names[m]);
        }
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_optics_propagate_f32_encode(
                      cg, (__bridge void *)cb, &d, (__bridge void *)b_u, 0u,
                      (__bridge void *)b_l, 0u, (__bridge void *)b_o, 0u,
                      (__bridge void *)b_sum, 0u, NULL) == BM_OK,
                  "prop enc NONFINITE");
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(((const float *)[b_sum contents])[3] == 1.0f,
                  "prop enc summary[3]=%g want 1 (NONFINITE)",
                  ((const float *)[b_sum contents])[3]);
        }
    }

    // 2. Phase retrieve: negative target_amp (RANGE) vs INF in u_init (NONFINITE)
    {
        bm_optics_phase_retrieve_desc d = {.batch = 2u,
                                           .ny = 16u,
                                           .nx = 16u,
                                           .n_iters = 2u,
                                           .method = BM_OPTICS_PR_GS};
        const size_t hw = 2u * 16u * 16u;
        float u[2 * 16 * 16 * 2], ta[2 * 16 * 16];
        for (size_t i = 0u; i < hw * 2u; i++) u[i] = 0.25f;
        for (size_t i = 0u; i < hw; i++) ta[i] = 1.0f;
        ta[5] = -0.1f;
        id<MTLBuffer> b_u = mk_shared(dev, sizeof(u), u);
        id<MTLBuffer> b_ta = mk_shared(dev, sizeof(ta), ta);
        id<MTLBuffer> b_o = mk_shared(dev, sizeof(u), NULL);
        id<MTLBuffer> b_sum = mk_shared(dev, 16u, NULL);
        for (int m = 0; m < 2; m++) {
            bm_optics_phase_retrieve_info info;
            poison_nan(b_o);
            CHECK(bm_gpu_optics_phase_retrieve_f32(
                      ctxs[m], &d, (__bridge void *)b_u, (__bridge void *)b_ta,
                      NULL, (__bridge void *)b_o, NULL, NULL,
                      NULL) == BM_ERR_RANGE,
                  "pr %s RANGE info=NULL", names[m]);
            poison_nan(b_o);
            CHECK(bm_gpu_optics_phase_retrieve_f32(
                      ctxs[m], &d, (__bridge void *)b_u, (__bridge void *)b_ta,
                      NULL, (__bridge void *)b_o, NULL, NULL,
                      &info) == BM_ERR_RANGE,
                  "pr %s RANGE info!=NULL", names[m]);
        }
        ((float *)[b_u contents])[hw * 2u - 1u] = INFINITY;
        for (int m = 0; m < 2; m++) {
            bm_optics_phase_retrieve_info info;
            CHECK(bm_gpu_optics_phase_retrieve_f32(
                      ctxs[m], &d, (__bridge void *)b_u, (__bridge void *)b_ta,
                      NULL, (__bridge void *)b_o, NULL, NULL,
                      NULL) == BM_ERR_NONFINITE,
                  "pr %s NONFINITE>RANGE info=NULL", names[m]);
            CHECK(bm_gpu_optics_phase_retrieve_f32(
                      ctxs[m], &d, (__bridge void *)b_u, (__bridge void *)b_ta,
                      NULL, (__bridge void *)b_o, NULL, NULL,
                      &info) == BM_ERR_NONFINITE,
                  "pr %s NONFINITE>RANGE info!=NULL", names[m]);
        }
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_optics_phase_retrieve_f32_encode(
                      cg, (__bridge void *)cb, &d, (__bridge void *)b_u, 0u,
                      (__bridge void *)b_ta, 0u, NULL, 0u,
                      (__bridge void *)b_o, 0u, NULL, 0u,
                      (__bridge void *)b_sum, 0u, NULL) == BM_OK,
                  "pr enc NONFINITE");
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(((const float *)[b_sum contents])[3] == 1.0f,
                  "pr enc summary[3]=%g want 1 (NONFINITE)",
                  ((const float *)[b_sum contents])[3]);
        }
    }

    // 3. ePIE: out-of-bounds pos_xy (RANGE) vs NaN in diff_intensity (NONFINITE)
    {
        bm_optics_epie_desc d = {.obj_ny = 32u,
                                 .obj_nx = 32u,
                                 .probe_ny = 16u,
                                 .probe_nx = 16u,
                                 .n_pos = 2u,
                                 .n_epochs = 1u,
                                 .mini_batch = 0u,
                                 .alpha = 1.0f,
                                 .beta = 1.0f,
                                 .reg_obj = 0.1f,
                                 .reg_probe = 0.1f,
                                 .eps = 1e-6f};
        float di[2 * 16 * 16], oi[32 * 32 * 2], pi[16 * 16 * 2];
        for (int i = 0; i < 2 * 16 * 16; i++) di[i] = 1.0f;
        for (int i = 0; i < 32 * 32 * 2; i++) oi[i] = 1.0f;
        for (int i = 0; i < 16 * 16 * 2; i++) pi[i] = 1.0f;
        uint32_t pos[4] = {0u, 0u, 20u, 0u}; // 20 + 16 > 32 -> RANGE
        id<MTLBuffer> b_di = mk_shared(dev, sizeof(di), di);
        id<MTLBuffer> b_pos = mk_shared(dev, sizeof(pos), pos);
        id<MTLBuffer> b_oi = mk_shared(dev, sizeof(oi), oi);
        id<MTLBuffer> b_pi = mk_shared(dev, sizeof(pi), pi);
        id<MTLBuffer> b_oo = mk_shared(dev, sizeof(oi), NULL);
        id<MTLBuffer> b_po = mk_shared(dev, sizeof(pi), NULL);
        id<MTLBuffer> b_sum = mk_shared(dev, 16u, NULL);
        poison_nan(b_oo);
        poison_nan(b_po);
        CHECK(bm_gpu_optics_epie_f32(cg, &d, (__bridge void *)b_di,
                                     (__bridge void *)b_pos,
                                     (__bridge void *)b_oi,
                                     (__bridge void *)b_pi,
                                     (__bridge void *)b_oo,
                                     (__bridge void *)b_po, NULL, NULL,
                                     NULL) == BM_ERR_RANGE,
              "epie GPU RANGE bad pos_xy");
        ((float *)[b_di contents])[2 * 16 * 16 - 1] = NAN;
        CHECK(bm_gpu_optics_epie_f32(cg, &d, (__bridge void *)b_di,
                                     (__bridge void *)b_pos,
                                     (__bridge void *)b_oi,
                                     (__bridge void *)b_pi,
                                     (__bridge void *)b_oo,
                                     (__bridge void *)b_po, NULL, NULL,
                                     NULL) == BM_ERR_NONFINITE,
              "epie GPU NONFINITE>RANGE");
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_optics_epie_f32_encode(
                      cg, (__bridge void *)cb, &d, (__bridge void *)b_di, 0u,
                      (__bridge void *)b_pos, 0u, (__bridge void *)b_oi, 0u,
                      (__bridge void *)b_pi, 0u, (__bridge void *)b_oo, 0u,
                      (__bridge void *)b_po, 0u, NULL, 0u,
                      (__bridge void *)b_sum, 0u, NULL) == BM_OK,
                  "epie enc NONFINITE");
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(((const float *)[b_sum contents])[3] == 1.0f,
                  "epie enc summary[3]=%g want 1 (NONFINITE)",
                  ((const float *)[b_sum contents])[3]);
        }
    }

    // 4. Raytrace: zero-direction ray (RANGE) vs NaN ray (NONFINITE) + bad surface
    {
        bm_optics_surface s = {.curvature = 0.01f,
                               .thickness = 0.0f,
                               .n_after = 1.5f,
                               .semi_ap = 10.0f,
                               .type = BM_OPTICS_SURF_REFRACT};
        bm_optics_raytrace_desc d = {.n_rays = 4u,
                                     .n_surfaces = 1u,
                                     .chief_ray_idx = 0u,
                                     .n_init = 1.0f};
        float rin[4 * 6] = {
            0, 0, -1, 0, 0, 1, //
            0, 0, -1, 0, 0, 0, // zero direction -> RANGE
            0, 0, -1, 0, 0, 1, //
            0, 0, -1, 0, 0, 1,
        };
        id<MTLBuffer> b_sf = mk_shared(dev, sizeof(s), &s);
        id<MTLBuffer> b_in = mk_shared(dev, sizeof(rin), rin);
        id<MTLBuffer> b_out = mk_shared(dev, 4u * 8u * sizeof(float), NULL);
        id<MTLBuffer> b_st = mk_shared(dev, 4u * sizeof(uint32_t), NULL);
        id<MTLBuffer> b_sum = mk_shared(dev, 16u, NULL);
        for (int m = 0; m < 2; m++) {
            bm_optics_raytrace_info info;
            poison_nan(b_out);
            CHECK(bm_gpu_optics_raytrace_f32(
                      ctxs[m], &d, (__bridge void *)b_sf, (__bridge void *)b_in,
                      (__bridge void *)b_out, (__bridge void *)b_st, NULL,
                      NULL) == BM_ERR_RANGE,
                  "rt %s RANGE zero dir info=NULL", names[m]);
            poison_nan(b_out);
            CHECK(bm_gpu_optics_raytrace_f32(
                      ctxs[m], &d, (__bridge void *)b_sf, (__bridge void *)b_in,
                      (__bridge void *)b_out, (__bridge void *)b_st, NULL,
                      &info) == BM_ERR_RANGE,
                  "rt %s RANGE zero dir info!=NULL", names[m]);
        }
        ((float *)[b_in contents])[3 * 6 + 5] = NAN;
        for (int m = 0; m < 2; m++) {
            bm_optics_raytrace_info info;
            CHECK(bm_gpu_optics_raytrace_f32(
                      ctxs[m], &d, (__bridge void *)b_sf, (__bridge void *)b_in,
                      (__bridge void *)b_out, (__bridge void *)b_st, NULL,
                      NULL) == BM_ERR_NONFINITE,
                  "rt %s NONFINITE>RANGE info=NULL", names[m]);
            CHECK(bm_gpu_optics_raytrace_f32(
                      ctxs[m], &d, (__bridge void *)b_sf, (__bridge void *)b_in,
                      (__bridge void *)b_out, (__bridge void *)b_st, NULL,
                      &info) == BM_ERR_NONFINITE,
                  "rt %s NONFINITE>RANGE info!=NULL", names[m]);
        }
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_optics_raytrace_f32_encode(
                      cg, (__bridge void *)cb, &d, (__bridge void *)b_sf, 0u,
                      (__bridge void *)b_in, 0u, (__bridge void *)b_out, 0u,
                      (__bridge void *)b_st, 0u, (__bridge void *)b_sum, 0u,
                      NULL) == BM_OK,
                  "rt enc NONFINITE");
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(((const float *)[b_sum contents])[3] == 1.0f,
                  "rt enc summary[3]=%g want 1 (NONFINITE)",
                  ((const float *)[b_sum contents])[3]);
        }
    }

    // 5. Zernike: negative pupil_amp (RANGE) vs NaN in coeffs_in (NONFINITE)
    //    plus large 1e20f pupil_amp overflow-proof parity
    {
        bm_optics_zernike_desc d = {.batch = 2u,
                                    .ny = 16u,
                                    .nx = 16u,
                                    .n_modes = 6u,
                                    .mode = BM_OPTICS_ZERNIKE_SYNTH_PSF,
                                    .pupil_radius = 0.5f};
        float cin[12] = {0}, pa[256];
        for (int i = 0; i < 256; i++) pa[i] = 1e20f;
        id<MTLBuffer> b_cin = mk_shared(dev, sizeof(cin), cin);
        id<MTLBuffer> b_pa = mk_shared(dev, sizeof(pa), pa);
        id<MTLBuffer> b_psf = mk_shared(dev, 512u * sizeof(float), NULL);
        id<MTLBuffer> b_sum = mk_shared(dev, 16u, NULL);

        // Overflow-proof large 1e20f pupil_amp must succeed cleanly on both CPU and GPU!
        float psf_cpu[512];
        bm_optics_zernike_info ci, gi;
        CHECK(bm_cpu_optics_zernike_psf_f32(&d, cin, NULL, pa, NULL, NULL,
                                            psf_cpu, NULL, NULL, &ci) == BM_OK,
              "zern 1e20f CPU ok");
        CHECK(bm_gpu_optics_zernike_psf_f32(
                  cg, &d, (__bridge void *)b_cin, NULL, (__bridge void *)b_pa,
                  NULL, NULL, (__bridge void *)b_psf, NULL, NULL, &gi) == BM_OK,
              "zern 1e20f GPU ok");
        CHECK(rel_l2_ff((const float *)[b_psf contents], psf_cpu, 512u) < 1e-5,
              "zern 1e20f GPU==CPU");

        // Now RANGE vs NONFINITE
        ((float *)[b_pa contents])[3] = -1.0f;
        for (int m = 0; m < 2; m++) {
            poison_nan(b_psf);
            CHECK(bm_gpu_optics_zernike_psf_f32(
                      ctxs[m], &d, (__bridge void *)b_cin, NULL,
                      (__bridge void *)b_pa, NULL, NULL, (__bridge void *)b_psf,
                      NULL, NULL, NULL) == BM_ERR_RANGE,
                  "zern %s RANGE info=NULL", names[m]);
            poison_nan(b_psf);
            CHECK(bm_gpu_optics_zernike_psf_f32(
                      ctxs[m], &d, (__bridge void *)b_cin, NULL,
                      (__bridge void *)b_pa, NULL, NULL, (__bridge void *)b_psf,
                      NULL, NULL, &gi) == BM_ERR_RANGE,
                  "zern %s RANGE info!=NULL", names[m]);
        }
        ((float *)[b_cin contents])[11] = NAN;
        for (int m = 0; m < 2; m++) {
            CHECK(bm_gpu_optics_zernike_psf_f32(
                      ctxs[m], &d, (__bridge void *)b_cin, NULL,
                      (__bridge void *)b_pa, NULL, NULL, (__bridge void *)b_psf,
                      NULL, NULL, NULL) == BM_ERR_NONFINITE,
                  "zern %s NONFINITE>RANGE info=NULL", names[m]);
            CHECK(bm_gpu_optics_zernike_psf_f32(
                      ctxs[m], &d, (__bridge void *)b_cin, NULL,
                      (__bridge void *)b_pa, NULL, NULL, (__bridge void *)b_psf,
                      NULL, NULL, &gi) == BM_ERR_NONFINITE,
                  "zern %s NONFINITE>RANGE info!=NULL", names[m]);
        }
        {
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_optics_zernike_psf_f32_encode(
                      cg, (__bridge void *)cb, &d, (__bridge void *)b_cin, 0u,
                      NULL, 0u, (__bridge void *)b_pa, 0u, NULL, 0u, NULL, 0u,
                      (__bridge void *)b_psf, 0u, NULL, 0u,
                      (__bridge void *)b_sum, 0u, NULL) == BM_OK,
                  "zern enc NONFINITE");
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(((const float *)[b_sum contents])[3] == 1.0f,
                  "zern enc summary[3]=%g want 1 (NONFINITE)",
                  ((const float *)[b_sum contents])[3]);
        }
    }

    // 6. Overflow-hardening parity:
    //    6a) prop_encode summary_buf on 1e20f field with dx=dy=8e-6f stays finite
    //    6b) ePIE GPU 1e20f probe dn overflow returns BM_ERR_NONFINITE (matching CPU)
    //    6c) Zernike batch=1 128x128 1e20f pupil_amp GPU==CPU parity
    {
        bm_optics_propagate_desc pd = {.batch = 1u,
                                       .ny = 16u,
                                       .nx = 16u,
                                       .method = BM_OPTICS_PROP_ASM,
                                       .dx = 8e-6f,
                                       .dy = 8e-6f,
                                       .lambda = 532e-9f,
                                       .z = 0.005f};
        float u_big[16 * 16 * 2];
        for (int i = 0; i < 16 * 16 * 2; i++) u_big[i] = 1e20f;
        id<MTLBuffer> b_u = mk_shared(dev, sizeof(u_big), u_big);
        id<MTLBuffer> b_o = mk_shared(dev, sizeof(u_big), NULL);
        id<MTLBuffer> b_s = mk_shared(dev, 16u, NULL);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_optics_propagate_f32_encode(
                  cg, (__bridge void *)cb, &pd, (__bridge void *)b_u, 0u, nil,
                  0u, (__bridge void *)b_o, 0u, (__bridge void *)b_s, 0u,
                  NULL) == BM_OK,
              "prop 1e20f enc ok");
        [cb commit];
        [cb waitUntilCompleted];
        const float *sf = (const float *)[b_s contents];
        CHECK(sf[3] == 0.0f && isfinite(sf[0]) && sf[0] > 0.0f &&
                  isfinite(sf[1]) && sf[1] > 0.0f,
              "prop 1e20f sum_out finite (%g, %g, %g, %g)", sf[0], sf[1],
              sf[2], sf[3]);

        bm_optics_epie_desc ed = {.obj_ny = 16u,
                                  .obj_nx = 16u,
                                  .probe_ny = 16u,
                                  .probe_nx = 16u,
                                  .n_pos = 1u,
                                  .n_epochs = 1u,
                                  .mini_batch = 0u,
                                  .alpha = 1.0f,
                                  .beta = 1.0f,
                                  .reg_obj = 0.1f,
                                  .reg_probe = 0.1f,
                                  .eps = 1e-6f};
        float di[16 * 16], oi[16 * 16 * 2], pi[16 * 16 * 2];
        uint32_t pos[2] = {0u, 0u};
        for (int i = 0; i < 16 * 16; i++) di[i] = 1.0f;
        for (int i = 0; i < 16 * 16 * 2; i++) {
            oi[i] = 1.0f;
            pi[i] = 1e20f;
        }
        id<MTLBuffer> b_di = mk_shared(dev, sizeof(di), di);
        id<MTLBuffer> b_pos = mk_shared(dev, sizeof(pos), pos);
        id<MTLBuffer> b_oi = mk_shared(dev, sizeof(oi), oi);
        id<MTLBuffer> b_pi = mk_shared(dev, sizeof(pi), pi);
        id<MTLBuffer> b_oo = mk_shared(dev, sizeof(oi), NULL);
        id<MTLBuffer> b_po = mk_shared(dev, sizeof(pi), NULL);
        CHECK(bm_gpu_optics_epie_f32(
                  cg, &ed, (__bridge void *)b_di, (__bridge void *)b_pos,
                  (__bridge void *)b_oi, (__bridge void *)b_pi,
                  (__bridge void *)b_oo, (__bridge void *)b_po, NULL, NULL,
                  NULL) == BM_ERR_NONFINITE,
              "epie GPU 1e20f probe dn overflow NONFINITE");

        const uint32_t N = 128u;
        const size_t hw = (size_t)N * N;
        float *pa128 = (float *)malloc(hw * sizeof(float));
        float *psf_c = (float *)malloc(hw * sizeof(float));
        for (size_t i = 0u; i < hw; i++) pa128[i] = 1e20f;
        float c0[6] = {0};
        bm_optics_zernike_desc z1 = {.batch = 1u,
                                     .ny = N,
                                     .nx = N,
                                     .n_modes = 6u,
                                     .mode = BM_OPTICS_ZERNIKE_SYNTH_PSF,
                                     .pupil_radius = 0.5f};
        id<MTLBuffer> b_c0 = mk_shared(dev, sizeof(c0), c0);
        id<MTLBuffer> b_p128 = mk_shared(dev, hw * sizeof(float), pa128);
        id<MTLBuffer> b_psf128 = mk_shared(dev, hw * sizeof(float), NULL);
        CHECK(bm_cpu_optics_zernike_psf_f32(&z1, c0, NULL, pa128, NULL, NULL,
                                            psf_c, NULL, NULL, NULL) == BM_OK,
              "zern batch=1 128x128 1e20f CPU ok");
        CHECK(bm_gpu_optics_zernike_psf_f32(
                  cg, &z1, (__bridge void *)b_c0, NULL, (__bridge void *)b_p128,
                  NULL, NULL, (__bridge void *)b_psf128, NULL, NULL,
                  NULL) == BM_OK,
              "zern batch=1 128x128 1e20f GPU ok");
        CHECK(rel_l2_ff((const float *)[b_psf128 contents], psf_c, hw) < 1e-5,
              "zern batch=1 128x128 1e20f GPU==CPU");
        free(pa128);
        free(psf_c);
    }

    bm_gpu_optics_free(cg);
    bm_gpu_optics_free(ch);
}

static void test_private_buffer_matrix_hw(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_optics *cg = NULL, *ca = NULL, *cc = NULL, *ch = NULL;
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_GPU, &cg, NULL, 0u) == BM_OK,
          "priv create GPU");
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_AUTO, &ca, NULL, 0u) == BM_OK,
          "priv create AUTO");
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_CPU, &cc, NULL, 0u) == BM_OK,
          "priv create CPU");
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_HETERO, &ch, NULL, 0u) == BM_OK,
          "priv create HETERO");
    if (!cg || !ca || !cc || !ch) return;

    // Minimal 1-item shapes for every op:
    // 1. Propagate (1 x 16 x 16)
    {
        bm_optics_propagate_desc d = {.batch = 1u,
                                      .ny = 16u,
                                      .nx = 16u,
                                      .method = BM_OPTICS_PROP_ASM,
                                      .dx = 8e-6f,
                                      .dy = 8e-6f,
                                      .lambda = 532e-9f,
                                      .z = 0.005f};
        float u[16 * 16 * 2], ucpu[16 * 16 * 2], ugot[16 * 16 * 2];
        float lam[1] = {532e-9f};
        for (int i = 0; i < 16 * 16 * 2; i++) u[i] = (float)(urand() - 0.5);
        CHECK(bm_cpu_optics_propagate_f32(&d, u, lam, ucpu, NULL, NULL) ==
                  BM_OK,
              "priv prop cpu");
        id<MTLBuffer> su = mk_shared(dev, sizeof(u), u);
        id<MTLBuffer> sl = mk_shared(dev, sizeof(lam), lam);
        id<MTLBuffer> so = mk_shared(dev, sizeof(u), NULL);
        id<MTLBuffer> pu = mk_priv_upload(dev, q, sizeof(u), u);
        id<MTLBuffer> pl = mk_priv_upload(dev, q, sizeof(lam), lam);
        id<MTLBuffer> po = mk_priv_upload(dev, q, sizeof(u), NULL);

        // CPU & HETERO must reject private on EVERY active slot (u_in, lambdas, u_out)
        bm_gpu_optics *rej[2] = {cc, ch};
        for (int r = 0; r < 2; r++) {
            CHECK(bm_gpu_optics_propagate_f32(
                      rej[r], &d, (__bridge void *)pu, (__bridge void *)sl,
                      (__bridge void *)so, NULL, NULL) == BM_ERR_ARG,
                  "prop rej priv u_in r=%d", r);
            CHECK(bm_gpu_optics_propagate_f32(
                      rej[r], &d, (__bridge void *)su, (__bridge void *)pl,
                      (__bridge void *)so, NULL, NULL) == BM_ERR_ARG,
                  "prop rej priv lam r=%d", r);
            CHECK(bm_gpu_optics_propagate_f32(
                      rej[r], &d, (__bridge void *)su, (__bridge void *)sl,
                      (__bridge void *)po, NULL, NULL) == BM_ERR_ARG,
                  "prop rej priv u_out r=%d", r);
        }
        // GPU & AUTO must execute all-private cleanly on-device at 1-item shape
        bm_gpu_optics *okc[2] = {cg, ca};
        for (int k = 0; k < 2; k++) {
            CHECK(bm_gpu_optics_propagate_f32(
                      okc[k], &d, (__bridge void *)pu, (__bridge void *)pl,
                      (__bridge void *)po, NULL, NULL) == BM_OK,
                  "prop all-priv ok k=%d", k);
            read_priv(dev, q, po, sizeof(ugot), ugot);
            CHECK(rel_l2_ff(ugot, ucpu, 16 * 16 * 2) < 1e-5,
                  "prop all-priv parity k=%d", k);
        }
    }

    // 2. Phase retrieve (1 x 16 x 16 x 2)
    {
        bm_optics_phase_retrieve_desc d = {.batch = 1u,
                                           .ny = 16u,
                                           .nx = 16u,
                                           .n_iters = 2u,
                                           .method = BM_OPTICS_PR_GS};
        float u[16 * 16 * 2], ta[16 * 16], oc[16 * 16], ucpu[16 * 16 * 2],
            rcpu[2], ugot[16 * 16 * 2];
        for (int i = 0; i < 16 * 16 * 2; i++) u[i] = (float)(urand() - 0.5);
        for (int i = 0; i < 16 * 16; i++) {
            ta[i] = (float)(0.2 + urand());
            oc[i] = 1.0f;
        }
        CHECK(bm_cpu_optics_phase_retrieve_f32(&d, u, ta, oc, ucpu, rcpu, NULL,
                                               NULL) == BM_OK,
              "priv pr cpu");
        id<MTLBuffer> s[5] = {mk_shared(dev, sizeof(u), u),
                              mk_shared(dev, sizeof(ta), ta),
                              mk_shared(dev, sizeof(oc), oc),
                              mk_shared(dev, sizeof(u), NULL),
                              mk_shared(dev, sizeof(rcpu), NULL)};
        id<MTLBuffer> p[5] = {mk_priv_upload(dev, q, sizeof(u), u),
                              mk_priv_upload(dev, q, sizeof(ta), ta),
                              mk_priv_upload(dev, q, sizeof(oc), oc),
                              mk_priv_upload(dev, q, sizeof(u), NULL),
                              mk_priv_upload(dev, q, sizeof(rcpu), NULL)};
        bm_gpu_optics *rej[2] = {cc, ch};
        for (int r = 0; r < 2; r++) {
            for (int slot = 0; slot < 5; slot++) {
                id<MTLBuffer> b[5] = {s[0], s[1], s[2], s[3], s[4]};
                b[slot] = p[slot];
                CHECK(bm_gpu_optics_phase_retrieve_f32(
                          rej[r], &d, (__bridge void *)b[0],
                          (__bridge void *)b[1], (__bridge void *)b[2],
                          (__bridge void *)b[3], (__bridge void *)b[4], NULL,
                          NULL) == BM_ERR_ARG,
                      "pr rej priv slot=%d r=%d", slot, r);
            }
        }
        bm_gpu_optics *okc[2] = {cg, ca};
        for (int k = 0; k < 2; k++) {
            CHECK(bm_gpu_optics_phase_retrieve_f32(
                      okc[k], &d, (__bridge void *)p[0], (__bridge void *)p[1],
                      (__bridge void *)p[2], (__bridge void *)p[3],
                      (__bridge void *)p[4], NULL, NULL) == BM_OK,
                  "pr all-priv ok k=%d", k);
            read_priv(dev, q, p[3], sizeof(ugot), ugot);
            CHECK(rel_l2_ff(ugot, ucpu, 16 * 16 * 2) < 1e-5,
                  "pr all-priv parity k=%d", k);
        }
    }

    // 3. ePIE (1 pos, 16x16 probe, 16x16 obj)
    {
        bm_optics_epie_desc d = {.obj_ny = 16u,
                                 .obj_nx = 16u,
                                 .probe_ny = 16u,
                                 .probe_nx = 16u,
                                 .n_pos = 1u,
                                 .n_epochs = 1u,
                                 .mini_batch = 0u,
                                 .alpha = 1.0f,
                                 .beta = 1.0f,
                                 .reg_obj = 0.1f,
                                 .reg_probe = 0.1f,
                                 .eps = 1e-6f};
        float di[16 * 16], oi[16 * 16 * 2], pi[16 * 16 * 2], oc[16 * 16 * 2],
            pc[16 * 16 * 2], rc[1], og[16 * 16 * 2];
        uint32_t pos[2] = {0u, 0u};
        for (int i = 0; i < 16 * 16; i++) di[i] = 1.0f;
        for (int i = 0; i < 16 * 16 * 2; i++) {
            oi[i] = 0.8f;
            pi[i] = 0.6f;
        }
        CHECK(bm_cpu_optics_epie_f32(&d, di, pos, oi, pi, oc, pc, rc, NULL,
                                     NULL) == BM_OK,
              "priv epie cpu");
        id<MTLBuffer> s[7] = {mk_shared(dev, sizeof(di), di),
                              mk_shared(dev, sizeof(pos), pos),
                              mk_shared(dev, sizeof(oi), oi),
                              mk_shared(dev, sizeof(pi), pi),
                              mk_shared(dev, sizeof(oi), NULL),
                              mk_shared(dev, sizeof(pi), NULL),
                              mk_shared(dev, sizeof(rc), NULL)};
        id<MTLBuffer> p[7] = {mk_priv_upload(dev, q, sizeof(di), di),
                              mk_priv_upload(dev, q, sizeof(pos), pos),
                              mk_priv_upload(dev, q, sizeof(oi), oi),
                              mk_priv_upload(dev, q, sizeof(pi), pi),
                              mk_priv_upload(dev, q, sizeof(oi), NULL),
                              mk_priv_upload(dev, q, sizeof(pi), NULL),
                              mk_priv_upload(dev, q, sizeof(rc), NULL)};
        bm_gpu_optics *rej[2] = {cc, ch};
        for (int r = 0; r < 2; r++) {
            for (int slot = 0; slot < 7; slot++) {
                id<MTLBuffer> b[7] = {s[0], s[1], s[2], s[3], s[4], s[5], s[6]};
                b[slot] = p[slot];
                CHECK(bm_gpu_optics_epie_f32(
                          rej[r], &d, (__bridge void *)b[0],
                          (__bridge void *)b[1], (__bridge void *)b[2],
                          (__bridge void *)b[3], (__bridge void *)b[4],
                          (__bridge void *)b[5], (__bridge void *)b[6], NULL,
                          NULL) == BM_ERR_ARG,
                      "epie rej priv slot=%d r=%d", slot, r);
            }
        }
        bm_gpu_optics *okc[2] = {cg, ca};
        for (int k = 0; k < 2; k++) {
            CHECK(bm_gpu_optics_epie_f32(
                      okc[k], &d, (__bridge void *)p[0], (__bridge void *)p[1],
                      (__bridge void *)p[2], (__bridge void *)p[3],
                      (__bridge void *)p[4], (__bridge void *)p[5],
                      (__bridge void *)p[6], NULL, NULL) == BM_OK,
                  "epie all-priv ok k=%d", k);
            read_priv(dev, q, p[4], sizeof(og), og);
            CHECK(rel_l2_ff(og, oc, 16 * 16 * 2) < 1e-5,
                  "epie all-priv parity k=%d", k);
        }
    }

    // 4. Raytrace (1 ray, 1 surface)
    {
        bm_optics_surface sf = {.curvature = 0.01f,
                                .thickness = 10.0f,
                                .n_after = 1.5f,
                                .semi_ap = 10.0f,
                                .type = BM_OPTICS_SURF_REFRACT};
        bm_optics_raytrace_desc d = {.n_rays = 1u,
                                     .n_surfaces = 1u,
                                     .chief_ray_idx = 0u,
                                     .n_init = 1.0f};
        float rin[6] = {1.0f, -0.5f, -2.0f, 0.05f, 0.0f, 1.0f};
        float rcpu[8], rgot[8];
        uint32_t scpu[1];
        CHECK(bm_cpu_optics_raytrace_f32(&d, &sf, rin, rcpu, scpu, NULL,
                                         NULL) == BM_OK,
              "priv rt cpu");
        id<MTLBuffer> s[4] = {mk_shared(dev, sizeof(sf), &sf),
                              mk_shared(dev, sizeof(rin), rin),
                              mk_shared(dev, sizeof(rcpu), NULL),
                              mk_shared(dev, sizeof(scpu), NULL)};
        id<MTLBuffer> p[4] = {mk_priv_upload(dev, q, sizeof(sf), &sf),
                              mk_priv_upload(dev, q, sizeof(rin), rin),
                              mk_priv_upload(dev, q, sizeof(rcpu), NULL),
                              mk_priv_upload(dev, q, sizeof(scpu), NULL)};
        bm_gpu_optics *rej[2] = {cc, ch};
        for (int r = 0; r < 2; r++) {
            for (int slot = 0; slot < 4; slot++) {
                id<MTLBuffer> b[4] = {s[0], s[1], s[2], s[3]};
                b[slot] = p[slot];
                CHECK(bm_gpu_optics_raytrace_f32(
                          rej[r], &d, (__bridge void *)b[0],
                          (__bridge void *)b[1], (__bridge void *)b[2],
                          (__bridge void *)b[3], NULL, NULL) == BM_ERR_ARG,
                      "rt rej priv slot=%d r=%d", slot, r);
            }
        }
        bm_gpu_optics *okc[2] = {cg, ca};
        for (int k = 0; k < 2; k++) {
            CHECK(bm_gpu_optics_raytrace_f32(
                      okc[k], &d, (__bridge void *)p[0], (__bridge void *)p[1],
                      (__bridge void *)p[2], (__bridge void *)p[3], NULL,
                      NULL) == BM_OK,
                  "rt all-priv ok k=%d", k);
            read_priv(dev, q, p[2], sizeof(rgot), rgot);
            CHECK(rel_l2_ff(rgot, rcpu, 8u) < 1e-5, "rt all-priv parity k=%d",
                  k);
        }
    }

    // 5. Zernike (1 x 16 x 16 x 6: SYNTH_PSF + FIT)
    {
        bm_optics_zernike_desc d = {.batch = 1u,
                                    .ny = 16u,
                                    .nx = 16u,
                                    .n_modes = 6u,
                                    .mode = BM_OPTICS_ZERNIKE_SYNTH_PSF,
                                    .pupil_radius = 0.6f};
        float cin[6] = {0.0f, 0.05f, -0.04f, 0.1f, 0.02f, -0.03f};
        float pa[256], wf[256], psf[256], mtf[256], got[256];
        for (int i = 0; i < 256; i++) pa[i] = 1.0f;
        CHECK(bm_cpu_optics_zernike_psf_f32(&d, cin, NULL, pa, NULL, wf, psf,
                                            mtf, NULL, NULL) == BM_OK,
              "priv zern cpu");
        id<MTLBuffer> s[5] = {mk_shared(dev, sizeof(cin), cin),
                              mk_shared(dev, sizeof(pa), pa),
                              mk_shared(dev, sizeof(wf), NULL),
                              mk_shared(dev, sizeof(psf), NULL),
                              mk_shared(dev, sizeof(mtf), NULL)};
        id<MTLBuffer> p[5] = {mk_priv_upload(dev, q, sizeof(cin), cin),
                              mk_priv_upload(dev, q, sizeof(pa), pa),
                              mk_priv_upload(dev, q, sizeof(wf), NULL),
                              mk_priv_upload(dev, q, sizeof(psf), NULL),
                              mk_priv_upload(dev, q, sizeof(mtf), NULL)};
        bm_gpu_optics *rej[2] = {cc, ch};
        for (int r = 0; r < 2; r++) {
            for (int slot = 0; slot < 5; slot++) {
                id<MTLBuffer> b[5] = {s[0], s[1], s[2], s[3], s[4]};
                b[slot] = p[slot];
                CHECK(bm_gpu_optics_zernike_psf_f32(
                          rej[r], &d, (__bridge void *)b[0], NULL,
                          (__bridge void *)b[1], NULL, (__bridge void *)b[2],
                          (__bridge void *)b[3], (__bridge void *)b[4], NULL,
                          NULL) == BM_ERR_ARG,
                      "zern rej priv slot=%d r=%d", slot, r);
            }
        }
        bm_gpu_optics *okc[2] = {cg, ca};
        for (int k = 0; k < 2; k++) {
            CHECK(bm_gpu_optics_zernike_psf_f32(
                      okc[k], &d, (__bridge void *)p[0], NULL,
                      (__bridge void *)p[1], NULL, (__bridge void *)p[2],
                      (__bridge void *)p[3], (__bridge void *)p[4], NULL,
                      NULL) == BM_OK,
                  "zern all-priv ok k=%d", k);
            read_priv(dev, q, p[3], sizeof(got), got);
            CHECK(rel_l2_ff(got, psf, 256u) < 1e-5,
                  "zern all-priv parity k=%d", k);
        }

        // Also test FIT private slots (wavefront_in, coeffs_out)
        bm_optics_zernike_desc df = d;
        df.mode = BM_OPTICS_ZERNIKE_FIT;
        id<MTLBuffer> swf = mk_shared(dev, sizeof(wf), wf);
        id<MTLBuffer> sco = mk_shared(dev, sizeof(cin), NULL);
        id<MTLBuffer> pwf = mk_priv_upload(dev, q, sizeof(wf), wf);
        id<MTLBuffer> pco = mk_priv_upload(dev, q, sizeof(cin), NULL);
        for (int r = 0; r < 2; r++) {
            CHECK(bm_gpu_optics_zernike_psf_f32(
                      rej[r], &df, NULL, (__bridge void *)pwf, NULL,
                      (__bridge void *)sco, NULL, NULL, NULL, NULL,
                      NULL) == BM_ERR_ARG,
                  "zern FIT rej priv wf_in r=%d", r);
            CHECK(bm_gpu_optics_zernike_psf_f32(
                      rej[r], &df, NULL, (__bridge void *)swf, NULL,
                      (__bridge void *)pco, NULL, NULL, NULL, NULL,
                      NULL) == BM_ERR_ARG,
                  "zern FIT rej priv co r=%d", r);
        }
        CHECK(bm_gpu_optics_zernike_psf_f32(
                  cg, &df, NULL, (__bridge void *)pwf, NULL,
                  (__bridge void *)pco, NULL, NULL, NULL, NULL, NULL) == BM_OK,
              "zern FIT all-priv GPU ok");
    }

    bm_gpu_optics_free(cg);
    bm_gpu_optics_free(ca);
    bm_gpu_optics_free(cc);
    bm_gpu_optics_free(ch);
}

static void test_encode_single_cb_canaries_hw(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_optics *cg = NULL;
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_GPU, &cg, NULL, 0u) == BM_OK,
          "enc create GPU");
    if (!cg) return;

    const size_t off4 = 4u;
    const size_t tail = 64u;

    // 1. Propagate data
    const uint32_t P_N = 32u;
    const size_t p_bytes = 2u * (size_t)P_N * P_N * 2u * sizeof(float);
    float *p_in = (float *)malloc(p_bytes);
    float *p_cpu = (float *)malloc(p_bytes);
    for (size_t i = 0u; i < p_bytes / 4u; i++) p_in[i] = (float)(urand() - 0.5);
    float p_lams[2] = {633e-9f, 532e-9f};
    bm_optics_propagate_desc pd = {.batch = 2u,
                                   .ny = P_N,
                                   .nx = P_N,
                                   .method = BM_OPTICS_PROP_ASM,
                                   .dx = 8e-6f,
                                   .dy = 8e-6f,
                                   .lambda = 532e-9f,
                                   .z = 0.006f};
    CHECK(bm_cpu_optics_propagate_f32(&pd, p_in, p_lams, p_cpu, NULL, NULL) ==
              BM_OK,
          "enc cpu prop");
    id<MTLBuffer> bp_in = mk_canary_buf(dev, off4, p_bytes, tail, p_in);
    id<MTLBuffer> bp_lam = mk_canary_buf(dev, off4, sizeof(p_lams), tail, p_lams);
    id<MTLBuffer> bp_out = mk_canary_buf(dev, off4, p_bytes, tail, NULL);
    id<MTLBuffer> bp_sum = mk_canary_buf(dev, off4, 16u, tail, NULL);

    // 2. Phase retrieve data
    const size_t pr_u_bytes = (size_t)P_N * P_N * 2u * sizeof(float);
    const size_t pr_a_bytes = (size_t)P_N * P_N * sizeof(float);
    float *pr_in = (float *)malloc(pr_u_bytes);
    float *pr_ta = (float *)malloc(pr_a_bytes);
    float *pr_cpu = (float *)malloc(pr_u_bytes);
    float pr_rcpu[4];
    for (size_t i = 0u; i < pr_u_bytes / 4u; i++)
        pr_in[i] = (float)(urand() - 0.5);
    for (size_t i = 0u; i < pr_a_bytes / 4u; i++)
        pr_ta[i] = (float)(0.2 + urand());
    bm_optics_phase_retrieve_desc prd = {.batch = 1u,
                                         .ny = P_N,
                                         .nx = P_N,
                                         .n_iters = 4u,
                                         .method = BM_OPTICS_PR_GS};
    CHECK(bm_cpu_optics_phase_retrieve_f32(&prd, pr_in, pr_ta, NULL, pr_cpu,
                                           pr_rcpu, NULL, NULL) == BM_OK,
          "enc cpu pr");
    id<MTLBuffer> bpr_in = mk_canary_buf(dev, off4, pr_u_bytes, tail, pr_in);
    id<MTLBuffer> bpr_ta = mk_canary_buf(dev, off4, pr_a_bytes, tail, pr_ta);
    id<MTLBuffer> bpr_out = mk_canary_buf(dev, off4, pr_u_bytes, tail, NULL);
    id<MTLBuffer> bpr_res =
        mk_canary_buf(dev, off4, sizeof(pr_rcpu), tail, NULL);
    id<MTLBuffer> bpr_sum = mk_canary_buf(dev, off4, 16u, tail, NULL);

    // 3. ePIE data
    const uint32_t eoy = 32u, eox = 32u, epy = 16u, epx = 16u, enp = 4u;
    float edi[4 * 16 * 16], eoi[32 * 32 * 2], epi[16 * 16 * 2],
        eoc[32 * 32 * 2], epc[16 * 16 * 2], erc[2];
    uint32_t epos[8] = {0u, 0u, 8u, 0u, 0u, 8u, 8u, 8u};
    for (int i = 0; i < 4 * 16 * 16; i++) edi[i] = (float)(0.1 + urand());
    for (int i = 0; i < 32 * 32 * 2; i++) eoi[i] = 0.7f;
    for (int i = 0; i < 16 * 16 * 2; i++) epi[i] = 0.5f;
    bm_optics_epie_desc ed = {.obj_ny = eoy,
                              .obj_nx = eox,
                              .probe_ny = epy,
                              .probe_nx = epx,
                              .n_pos = enp,
                              .n_epochs = 2u,
                              .mini_batch = 2u,
                              .alpha = 1.0f,
                              .beta = 0.8f,
                              .reg_obj = 0.1f,
                              .reg_probe = 0.1f,
                              .eps = 1e-6f};
    CHECK(bm_cpu_optics_epie_f32(&ed, edi, epos, eoi, epi, eoc, epc, erc, NULL,
                                 NULL) == BM_OK,
          "enc cpu epie");
    id<MTLBuffer> be_di = mk_canary_buf(dev, off4, sizeof(edi), tail, edi);
    id<MTLBuffer> be_pos = mk_canary_buf(dev, off4, sizeof(epos), tail, epos);
    id<MTLBuffer> be_oi = mk_canary_buf(dev, off4, sizeof(eoi), tail, eoi);
    id<MTLBuffer> be_pi = mk_canary_buf(dev, off4, sizeof(epi), tail, epi);
    id<MTLBuffer> be_oo = mk_canary_buf(dev, off4, sizeof(eoc), tail, NULL);
    id<MTLBuffer> be_po = mk_canary_buf(dev, off4, sizeof(epc), tail, NULL);
    id<MTLBuffer> be_ro = mk_canary_buf(dev, off4, sizeof(erc), tail, NULL);
    id<MTLBuffer> be_sum = mk_canary_buf(dev, off4, 16u, tail, NULL);

    // 4. Raytrace data
    bm_optics_surface rs = {.curvature = 0.02f,
                            .conic = -0.3f,
                            .a4 = 1e-6f,
                            .thickness = 15.0f,
                            .n_after = 1.52f,
                            .semi_ap = 12.0f,
                            .type = BM_OPTICS_SURF_REFRACT};
    float r_in[32 * 6], r_cpu[32 * 8];
    uint32_t r_scpu[32];
    for (int i = 0; i < 32; i++) {
        r_in[i * 6 + 0] = (float)(i - 16) * 0.4f;
        r_in[i * 6 + 1] = 0.0f;
        r_in[i * 6 + 2] = -3.0f;
        r_in[i * 6 + 3] = 0.0f;
        r_in[i * 6 + 4] = 0.0f;
        r_in[i * 6 + 5] = 1.0f;
    }
    bm_optics_raytrace_desc rtd = {.n_rays = 32u,
                                   .n_surfaces = 1u,
                                   .chief_ray_idx = 16u,
                                   .n_init = 1.0f,
                                   .lambda = 5e-4f};
    CHECK(bm_cpu_optics_raytrace_f32(&rtd, &rs, r_in, r_cpu, r_scpu, NULL,
                                     NULL) == BM_OK,
          "enc cpu rt");
    id<MTLBuffer> br_sf = mk_canary_buf(dev, off4, sizeof(rs), tail, &rs);
    id<MTLBuffer> br_in = mk_canary_buf(dev, off4, sizeof(r_in), tail, r_in);
    id<MTLBuffer> br_out = mk_canary_buf(dev, off4, sizeof(r_cpu), tail, NULL);
    id<MTLBuffer> br_st = mk_canary_buf(dev, off4, sizeof(r_scpu), tail, NULL);
    id<MTLBuffer> br_sum = mk_canary_buf(dev, off4, 16u, tail, NULL);

    // 5. Zernike SYNTH_PSF + FIT chained into same CB
    float zc[10] = {0.0f, 0.04f, -0.03f, 0.08f, 0.02f,
                    -0.01f, 0.01f, 0.0f, 0.03f, -0.02f};
    float zwf[32 * 32], zpsf[32 * 32], zmtf[32 * 32], zcf[10];
    bm_optics_zernike_desc zds = {.batch = 1u,
                                  .ny = 32u,
                                  .nx = 32u,
                                  .n_modes = 10u,
                                  .mode = BM_OPTICS_ZERNIKE_SYNTH_PSF,
                                  .pupil_radius = 0.6f};
    bm_optics_zernike_desc zdf = zds;
    zdf.mode = BM_OPTICS_ZERNIKE_FIT;
    CHECK(bm_cpu_optics_zernike_psf_f32(&zds, zc, NULL, NULL, NULL, zwf, zpsf,
                                        zmtf, NULL, NULL) == BM_OK,
          "enc cpu zern synth");
    CHECK(bm_cpu_optics_zernike_psf_f32(&zdf, NULL, zwf, NULL, zcf, NULL, NULL,
                                        NULL, NULL, NULL) == BM_OK,
          "enc cpu zern fit");
    id<MTLBuffer> bz_cin = mk_canary_buf(dev, off4, sizeof(zc), tail, zc);
    id<MTLBuffer> bz_wf = mk_canary_buf(dev, off4, sizeof(zwf), tail, NULL);
    id<MTLBuffer> bz_psf = mk_canary_buf(dev, off4, sizeof(zpsf), tail, NULL);
    id<MTLBuffer> bz_mtf = mk_canary_buf(dev, off4, sizeof(zmtf), tail, NULL);
    id<MTLBuffer> bz_co = mk_canary_buf(dev, off4, sizeof(zcf), tail, NULL);
    id<MTLBuffer> bz_sum1 = mk_canary_buf(dev, off4, 16u, tail, NULL);
    id<MTLBuffer> bz_sum2 = mk_canary_buf(dev, off4, 16u, tail, NULL);

    // Encode ALL 6 calls (5 pillars + chained Zernike SYNTH -> FIT) into ONE CB!
    id<MTLCommandBuffer> cb = [q commandBuffer];

    // First verify a deliberately invalid _encode fails BEFORE touching cb!
    bm_optics_propagate_desc bad_pd = pd;
    bad_pd.nx = 17u; // non power of two
    CHECK(bm_gpu_optics_propagate_f32_encode(
              cg, (__bridge void *)cb, &bad_pd, (__bridge void *)bp_in, off4,
              (__bridge void *)bp_lam, off4, (__bridge void *)bp_out, off4,
              (__bridge void *)bp_sum, off4, NULL) == BM_ERR_ARG,
          "failed encode leaves cb untouched");

    CHECK(bm_gpu_optics_propagate_f32_encode(
              cg, (__bridge void *)cb, &pd, (__bridge void *)bp_in, off4,
              (__bridge void *)bp_lam, off4, (__bridge void *)bp_out, off4,
              (__bridge void *)bp_sum, off4, NULL) == BM_OK,
          "chain 1: propagate");
    CHECK(bm_gpu_optics_phase_retrieve_f32_encode(
              cg, (__bridge void *)cb, &prd, (__bridge void *)bpr_in, off4,
              (__bridge void *)bpr_ta, off4, NULL, 0u, (__bridge void *)bpr_out,
              off4, (__bridge void *)bpr_res, off4, (__bridge void *)bpr_sum,
              off4, NULL) == BM_OK,
          "chain 2: phase_retrieve");
    CHECK(bm_gpu_optics_epie_f32_encode(
              cg, (__bridge void *)cb, &ed, (__bridge void *)be_di, off4,
              (__bridge void *)be_pos, off4, (__bridge void *)be_oi, off4,
              (__bridge void *)be_pi, off4, (__bridge void *)be_oo, off4,
              (__bridge void *)be_po, off4, (__bridge void *)be_ro, off4,
              (__bridge void *)be_sum, off4, NULL) == BM_OK,
          "chain 3: epie");
    CHECK(bm_gpu_optics_raytrace_f32_encode(
              cg, (__bridge void *)cb, &rtd, (__bridge void *)br_sf, off4,
              (__bridge void *)br_in, off4, (__bridge void *)br_out, off4,
              (__bridge void *)br_st, off4, (__bridge void *)br_sum, off4,
              NULL) == BM_OK,
          "chain 4: raytrace");
    CHECK(bm_gpu_optics_zernike_psf_f32_encode(
              cg, (__bridge void *)cb, &zds, (__bridge void *)bz_cin, off4,
              NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)bz_wf, off4,
              (__bridge void *)bz_psf, off4, (__bridge void *)bz_mtf, off4,
              (__bridge void *)bz_sum1, off4, NULL) == BM_OK,
          "chain 5: zernike synth_psf");
    // Feed bz_wf directly into FIT inside the SAME command buffer!
    CHECK(bm_gpu_optics_zernike_psf_f32_encode(
              cg, (__bridge void *)cb, &zdf, NULL, 0u, (__bridge void *)bz_wf,
              off4, NULL, 0u, (__bridge void *)bz_co, off4, NULL, 0u, NULL, 0u,
              NULL, 0u, (__bridge void *)bz_sum2, off4, NULL) == BM_OK,
          "chain 6: zernike fit from synth wf");

    [cb commit];
    [cb waitUntilCompleted];
    CHECK([cb status] == MTLCommandBufferStatusCompleted,
          "single-CB chain completed");

    // Verify ZERO canary corruption on EVERY output & summary buffer!
    check_canary(bp_out, off4, p_bytes, tail, "prop.u_out");
    check_canary(bp_sum, off4, 16u, tail, "prop.sum");
    check_canary(bpr_out, off4, pr_u_bytes, tail, "pr.u_out");
    check_canary(bpr_res, off4, sizeof(pr_rcpu), tail, "pr.res");
    check_canary(bpr_sum, off4, 16u, tail, "pr.sum");
    check_canary(be_oo, off4, sizeof(eoc), tail, "epie.obj");
    check_canary(be_po, off4, sizeof(epc), tail, "epie.prb");
    check_canary(be_ro, off4, sizeof(erc), tail, "epie.res");
    check_canary(be_sum, off4, 16u, tail, "epie.sum");
    check_canary(br_out, off4, sizeof(r_cpu), tail, "rt.out");
    check_canary(br_st, off4, sizeof(r_scpu), tail, "rt.st");
    check_canary(br_sum, off4, 16u, tail, "rt.sum");
    check_canary(bz_wf, off4, sizeof(zwf), tail, "zern.wf");
    check_canary(bz_psf, off4, sizeof(zpsf), tail, "zern.psf");
    check_canary(bz_mtf, off4, sizeof(zmtf), tail, "zern.mtf");
    check_canary(bz_co, off4, sizeof(zcf), tail, "zern.co");
    check_canary(bz_sum1, off4, 16u, tail, "zern.sum1");
    check_canary(bz_sum2, off4, 16u, tail, "zern.sum2");

    // Verify summary[3] == 0.0f and exact numeric parity vs CPU
    CHECK(((const float *)((const uint8_t *)[bp_sum contents] + off4))[3] ==
              0.0f,
          "chain prop err=0");
    CHECK(((const float *)((const uint8_t *)[bpr_sum contents] + off4))[3] ==
              0.0f,
          "chain pr err=0");
    CHECK(((const float *)((const uint8_t *)[be_sum contents] + off4))[3] ==
              0.0f,
          "chain epie err=0");
    CHECK(((const float *)((const uint8_t *)[br_sum contents] + off4))[3] ==
              0.0f,
          "chain rt err=0");
    CHECK(((const float *)((const uint8_t *)[bz_sum1 contents] + off4))[3] ==
              0.0f,
          "chain zern1 err=0");
    CHECK(((const float *)((const uint8_t *)[bz_sum2 contents] + off4))[3] ==
              0.0f,
          "chain zern2 err=0");

    CHECK(rel_l2_ff((const float *)((const uint8_t *)[bp_out contents] + off4),
                    p_cpu, p_bytes / 4u) < 1e-5,
          "chain prop parity");
    CHECK(rel_l2_ff((const float *)((const uint8_t *)[bpr_out contents] + off4),
                    pr_cpu, pr_u_bytes / 4u) < 1e-5,
          "chain pr parity");
    CHECK(rel_l2_ff((const float *)((const uint8_t *)[be_oo contents] + off4),
                    eoc, sizeof(eoc) / 4u) < 1e-5,
          "chain epie obj parity");
    CHECK(rel_l2_ff((const float *)((const uint8_t *)[br_out contents] + off4),
                    r_cpu, sizeof(r_cpu) / 4u) < 1e-5,
          "chain rt parity");
    CHECK(rel_l2_ff((const float *)((const uint8_t *)[bz_psf contents] + off4),
                    zpsf, sizeof(zpsf) / 4u) < 1e-5,
          "chain zern psf parity");
    CHECK(rel_l2_ff((const float *)((const uint8_t *)[bz_co contents] + off4),
                    zcf, sizeof(zcf) / 4u) < 1e-5,
          "chain zern fit parity");

    free(p_in);
    free(p_cpu);
    free(pr_in);
    free(pr_ta);
    free(pr_cpu);
    bm_gpu_optics_free(cg);
}

static void test_hetero_splits_and_recal_hw(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_gpu_optics *ch = NULL;
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_HETERO, &ch, NULL, 0u) == BM_OK,
          "het create");
    if (!ch) return;

    // Validate set_split rejections
    CHECK(bm_gpu_optics_set_split(ch, -0.1f) == BM_ERR_ARG, "split < 0");
    CHECK(bm_gpu_optics_set_split(ch, 1.0f) == BM_ERR_ARG, "split == 1");
    CHECK(bm_gpu_optics_set_split(ch, NAN) == BM_ERR_ARG, "split NaN");

    const float splits[4] = {0.01f, 0.50f, 0.99f, 0.0f};

    // 1. Propagate across extreme splits + 66 back-to-back adaptive calls with info==NULL
    {
        const uint32_t B = 8u, NY = 32u, NX = 32u;
        const size_t n = (size_t)B * NY * NX * 2u;
        float *u_in = (float *)malloc(n * sizeof(float));
        float *u_cpu = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) u_in[i] = (float)(urand() - 0.5);
        bm_optics_propagate_desc d = {.batch = B,
                                      .ny = NY,
                                      .nx = NX,
                                      .method = BM_OPTICS_PROP_ASM,
                                      .dx = 8e-6f,
                                      .dy = 8e-6f,
                                      .lambda = 532e-9f,
                                      .z = 0.01f};
        CHECK(bm_cpu_optics_propagate_f32(&d, u_in, NULL, u_cpu, NULL, NULL) ==
                  BM_OK,
              "het prop cpu");
        id<MTLBuffer> b_in = mk_shared(dev, n * sizeof(float), u_in);
        id<MTLBuffer> b_out = mk_shared(dev, n * sizeof(float), NULL);

        for (int si = 0; si < 4; si++) {
            CHECK(bm_gpu_optics_set_split(ch, splits[si]) == BM_OK,
                  "set_split %g", splits[si]);
            CHECK(bm_gpu_optics_propagate_f32(ch, &d, (__bridge void *)b_in,
                                              NULL, (__bridge void *)b_out,
                                              NULL, NULL) == BM_OK,
                  "het prop split=%g", splits[si]);
            CHECK(rel_l2_ff((const float *)[b_out contents], u_cpu, n) < 1e-5,
                  "het prop parity split=%g", splits[si]);
        }

        // 66 back-to-back adaptive calls with info == NULL (triggers periodic recalibration at call 64)
        CHECK(bm_gpu_optics_set_split(ch, 0.0f) == BM_OK, "reset adaptive");
        for (int k = 0; k < 66; k++) {
            CHECK(bm_gpu_optics_propagate_f32(ch, &d, (__bridge void *)b_in,
                                              NULL, (__bridge void *)b_out,
                                              NULL, NULL) == BM_OK,
                  "het prop recal call %d", k);
            if (k == 0 || k == 63 || k == 64 || k == 65) {
                CHECK(rel_l2_ff((const float *)[b_out contents], u_cpu, n) <
                          1e-5,
                      "het prop recal parity call %d", k);
            }
        }
        free(u_in);
        free(u_cpu);
    }

    // 2. Raytrace across extreme splits + 66 back-to-back adaptive calls with info==NULL
    {
        bm_optics_surface sf = {.curvature = 0.015f,
                                .conic = -0.4f,
                                .a4 = 5e-7f,
                                .thickness = 20.0f,
                                .n_after = 1.55f,
                                .semi_ap = 15.0f,
                                .type = BM_OPTICS_SURF_REFRACT};
        const uint32_t nr = 256u;
        float rin[256 * 6], rcpu[256 * 8];
        uint32_t scpu[256];
        for (uint32_t i = 0u; i < nr; i++) {
            rin[i * 6 + 0] = (i == 0u) ? 0.0f : (float)((urand() - 0.5) * 16.0);
            rin[i * 6 + 1] = (i == 0u) ? 0.0f : (float)((urand() - 0.5) * 16.0);
            rin[i * 6 + 2] = -3.0f;
            rin[i * 6 + 3] = 0.0f;
            rin[i * 6 + 4] = 0.0f;
            rin[i * 6 + 5] = 1.0f;
        }
        bm_optics_raytrace_desc d = {.n_rays = nr,
                                     .n_surfaces = 1u,
                                     .chief_ray_idx = 0u,
                                     .n_init = 1.0f,
                                     .lambda = 5e-4f};
        CHECK(bm_cpu_optics_raytrace_f32(&d, &sf, rin, rcpu, scpu, NULL,
                                         NULL) == BM_OK,
              "het rt cpu");
        id<MTLBuffer> b_sf = mk_shared(dev, sizeof(sf), &sf);
        id<MTLBuffer> b_in = mk_shared(dev, sizeof(rin), rin);
        id<MTLBuffer> b_out = mk_shared(dev, sizeof(rcpu), NULL);
        id<MTLBuffer> b_st = mk_shared(dev, sizeof(scpu), NULL);

        for (int si = 0; si < 4; si++) {
            CHECK(bm_gpu_optics_set_split(ch, splits[si]) == BM_OK,
                  "rt split %g", splits[si]);
            CHECK(bm_gpu_optics_raytrace_f32(
                      ch, &d, (__bridge void *)b_sf, (__bridge void *)b_in,
                      (__bridge void *)b_out, (__bridge void *)b_st, NULL,
                      NULL) == BM_OK,
                  "het rt split=%g", splits[si]);
            CHECK(rel_l2_ff((const float *)[b_out contents], rcpu, nr * 8u) <
                      1e-5,
                  "het rt parity split=%g", splits[si]);
        }
        for (int k = 0; k < 66; k++) {
            CHECK(bm_gpu_optics_raytrace_f32(
                      ch, &d, (__bridge void *)b_sf, (__bridge void *)b_in,
                      (__bridge void *)b_out, (__bridge void *)b_st, NULL,
                      NULL) == BM_OK,
                  "het rt recal call %d", k);
        }
        CHECK(rel_l2_ff((const float *)[b_out contents], rcpu, nr * 8u) < 1e-5,
              "het rt recal parity");
    }

    // 3. Zernike SYNTH_PSF extreme splits
    {
        const uint32_t B = 8u, NY = 32u, NX = 32u, J = 15u;
        float cin[8 * 15], psf_cpu[8 * 32 * 32];
        for (int i = 0; i < 8 * 15; i++) cin[i] = (float)((urand() - 0.5) * 0.1);
        bm_optics_zernike_desc d = {.batch = B,
                                    .ny = NY,
                                    .nx = NX,
                                    .n_modes = J,
                                    .mode = BM_OPTICS_ZERNIKE_SYNTH_PSF,
                                    .pupil_radius = 0.5f};
        CHECK(bm_cpu_optics_zernike_psf_f32(&d, cin, NULL, NULL, NULL, NULL,
                                            psf_cpu, NULL, NULL, NULL) == BM_OK,
              "het zern cpu");
        id<MTLBuffer> b_cin = mk_shared(dev, sizeof(cin), cin);
        id<MTLBuffer> b_psf = mk_shared(dev, sizeof(psf_cpu), NULL);
        for (int si = 0; si < 4; si++) {
            CHECK(bm_gpu_optics_set_split(ch, splits[si]) == BM_OK,
                  "zern split %g", splits[si]);
            CHECK(bm_gpu_optics_zernike_psf_f32(
                      ch, &d, (__bridge void *)b_cin, NULL, NULL, NULL, NULL,
                      (__bridge void *)b_psf, NULL, NULL, NULL) == BM_OK,
                  "het zern split=%g", splits[si]);
            CHECK(rel_l2_ff((const float *)[b_psf contents], psf_cpu,
                            8u * 32u * 32u) < 1e-5,
                  "het zern parity split=%g", splits[si]);
        }
    }

    bm_gpu_optics_free(ch);
}

typedef struct gpu_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_optics *cg;
    bm_gpu_optics *ch;
    uint32_t id;
    int fails;
} gpu_tsan_arg;

static void *gpu_tsan_thread(void *va)
{
    @autoreleasepool {
        gpu_tsan_arg *a = (gpu_tsan_arg *)va;
        uint64_t rng = 0x9988776655443322ull + a->id * 1337ull;
        const uint32_t N = 32u;
        const size_t n = (size_t)N * N * 2u;
        float *u0 = (float *)malloc(n * sizeof(float));
        float *ucpu = (float *)malloc(n * sizeof(float));
        for (size_t i = 0u; i < n; i++) u0[i] = (float)(urand_state(&rng) - 0.5);

        bm_optics_propagate_desc pd = {.batch = 2u,
                                       .ny = 16u,
                                       .nx = 32u,
                                       .method = BM_OPTICS_PROP_ASM,
                                       .dx = 8e-6f,
                                       .dy = 8e-6f,
                                       .lambda = 532e-9f,
                                       .z = 0.005f};
        if (bm_cpu_optics_propagate_f32(&pd, u0, NULL, ucpu, NULL, NULL) !=
            BM_OK)
            a->fails++;

        id<MTLBuffer> b_in = mk_shared(a->dev, n * sizeof(float), u0);
        id<MTLBuffer> b_out = mk_shared(a->dev, n * sizeof(float), NULL);
        id<MTLBuffer> b_sum = mk_shared(a->dev, 16u, NULL);

        bm_optics_surface sf = {.curvature = 0.01f,
                                .thickness = 10.0f,
                                .n_after = 1.5f,
                                .semi_ap = 10.0f,
                                .type = BM_OPTICS_SURF_REFRACT};
        bm_optics_raytrace_desc rtd = {.n_rays = 64u,
                                       .n_surfaces = 1u,
                                       .chief_ray_idx = 0u,
                                       .n_init = 1.0f};
        float rin[64 * 6];
        for (int i = 0; i < 64; i++) {
            rin[i * 6 + 0] = (float)(i % 8 - 4) * 0.4f;
            rin[i * 6 + 1] = (float)(i / 8 - 4) * 0.4f;
            rin[i * 6 + 2] = -2.0f;
            rin[i * 6 + 3] = 0.0f;
            rin[i * 6 + 4] = 0.0f;
            rin[i * 6 + 5] = 1.0f;
        }
        id<MTLBuffer> br_sf = mk_shared(a->dev, sizeof(sf), &sf);
        id<MTLBuffer> br_in = mk_shared(a->dev, sizeof(rin), rin);
        id<MTLBuffer> br_out =
            mk_shared(a->dev, 64u * 8u * sizeof(float), NULL);
        id<MTLBuffer> br_st = mk_shared(a->dev, 64u * sizeof(uint32_t), NULL);

        for (int iter = 0; iter < 4; iter++) {
            if (bm_gpu_optics_propagate_f32(a->cg, &pd, (__bridge void *)b_in,
                                            NULL, (__bridge void *)b_out, NULL,
                                            NULL) != BM_OK)
                a->fails++;
            if (rel_l2_ff((const float *)[b_out contents], ucpu, n) > 1e-5)
                a->fails++;

            if (bm_gpu_optics_propagate_f32(a->ch, &pd, (__bridge void *)b_in,
                                            NULL, (__bridge void *)b_out, NULL,
                                            NULL) != BM_OK)
                a->fails++;
            if (rel_l2_ff((const float *)[b_out contents], ucpu, n) > 1e-5)
                a->fails++;

            if (bm_gpu_optics_raytrace_f32(
                    a->ch, &rtd, (__bridge void *)br_sf, (__bridge void *)br_in,
                    (__bridge void *)br_out, (__bridge void *)br_st, NULL,
                    NULL) != BM_OK)
                a->fails++;

            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_optics_propagate_f32_encode(
                    a->cg, (__bridge void *)cb, &pd, (__bridge void *)b_in, 0u,
                    NULL, 0u, (__bridge void *)b_out, 0u,
                    (__bridge void *)b_sum, 0u, NULL) != BM_OK)
                a->fails++;
            [cb commit];
            [cb waitUntilCompleted];
            if (rel_l2_ff((const float *)[b_out contents], ucpu, n) > 1e-5)
                a->fails++;
        }
        free(u0);
        free(ucpu);
    }
    return NULL;
}

static void test_gpu_tsan_stress_hw(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_optics *cg = NULL, *ch = NULL;
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_GPU, &cg, NULL, 0u) == BM_OK,
          "tsan create GPU");
    CHECK(bm_gpu_optics_create((__bridge void *)dev, (__bridge void *)q,
                               BM_OPTICS_HETERO, &ch, NULL, 0u) == BM_OK,
          "tsan create HETERO");
    if (!cg || !ch) return;

    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].dev = dev;
        args[i].q = q;
        args[i].cg = cg;
        args[i].ch = ch;
        args[i].id = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, gpu_tsan_thread, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "gpu tsan thread %u fails=%d", i,
              args[i].fails);
    }
    bm_gpu_optics_free(cg);
    bm_gpu_optics_free(ch);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (!dev) {
                fprintf(stderr, "no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            if (!q) {
                fprintf(stderr, "no Metal command queue\n");
                return 1;
            }
            test_gpu_hetero_parity_hw(dev, q);
            test_gpu_error_priority_hw(dev, q);
            test_private_buffer_matrix_hw(dev, q);
            test_encode_single_cb_canaries_hw(dev, q);
            test_hetero_splits_and_recal_hw(dev, q);
            test_gpu_tsan_stress_hw(dev, q);
            if (g_failures == 0) {
                printf("optics_hw: all checks passed\n");
            }
            return g_failures == 0 ? 0 : 1;
        }

        test_validation_and_priority_cpu();
        test_propagate_physics_cpu();
        test_phase_retrieve_physics_cpu();
        test_epie_physics_cpu();
        test_raytrace_physics_cpu();
        test_zernike_physics_cpu();
        test_cpu_tsan_stress();

        if (g_failures == 0) {
            printf("test_optics: all CPU checks passed\n");
        }
        return g_failures == 0 ? 0 : 1;
    }
}
