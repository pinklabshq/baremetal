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

#include <baremetal/vision.h>

static int g_fail = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fail++;                                                          \
            return;                                                            \
        }                                                                      \
    } while (0)

#define CHECK_CONT(cond, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fail++;                                                          \
        }                                                                      \
    } while (0)

static inline uint64_t sm64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_f01(uint64_t *s)
{
    return (double)(sm64(s) >> 11) * 0x1.0p-53;
}

static inline double rng_sym(uint64_t *s, double mag)
{
    return (2.0 * rng_f01(s) - 1.0) * mag;
}

static double rel_l2_f32_f64(const float *got, const double *ref, size_t n,
                             double *max_abs_out)
{
    double num = 0.0, den = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            if (max_abs_out) *max_abs_out = INFINITY;
            return INFINITY;
        }
        double d = (double)got[i] - ref[i];
        double ad = fabs(d);
        if (ad > ma) ma = ad;
        num += d * d;
        den += ref[i] * ref[i];
    }
    if (max_abs_out) *max_abs_out = ma;
    return sqrt(num) / (sqrt(den) + 1e-12);
}

static double rel_l2_f32_f32(const float *a, const float *b, size_t n,
                             double *max_abs_out)
{
    double num = 0.0, den = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) {
            if (max_abs_out) *max_abs_out = INFINITY;
            return INFINITY;
        }
        double d = (double)a[i] - (double)b[i];
        double ad = fabs(d);
        if (ad > ma) ma = ad;
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    if (max_abs_out) *max_abs_out = ma;
    return sqrt(num) / (sqrt(den) + 1e-12);
}

// Smooth rich synthetic texture evaluated analytically at arbitrary (x, y)
static double synth_tex(double x, double y)
{
    return 0.5 + 0.18 * sin(0.17 * x + 0.11 * y) +
           0.15 * cos(0.23 * x - 0.19 * y) +
           0.12 * sin(0.07 * x * 1.3 - 0.29 * y) * cos(0.13 * x + 0.09 * y) +
           0.05 * cos(0.41 * x + 0.37 * y);
}

static double synth_smooth_tex(double x, double y)
{
    return 128.0 + 0.08 * (x - 64.0) * (y - 48.0) +
           18.0 * sin(0.006 * x + 0.005 * y) +
           16.0 * cos(0.005 * x - 0.006 * y);
}

static double synth_stereo_tex(double x, double y)
{
    // High-frequency multi-band texture ideal for Census stereo matching
    return 0.5 + 0.16 * sin(0.31 * x + 0.19 * y) +
           0.14 * cos(0.53 * x - 0.41 * y) +
           0.11 * sin(0.89 * x + 0.71 * y) +
           0.09 * cos(1.37 * x - 0.97 * y) +
           0.06 * sin(0.13 * x * 0.7 + 1.61 * y);
}

// ---------------------------------------------------------------------------
// Pure-Double Independent Mathematical Reference Implementations
// ---------------------------------------------------------------------------

static inline uint32_t ref_clamp(int32_t v, uint32_t hi)
{
    if (v <= 0) return 0u;
    uint32_t u = (uint32_t)v;
    return u < hi ? u : hi - 1u;
}

static double ref_bilinear_d(const double *img, uint32_t w, uint32_t h,
                             double x, double y)
{
    double cx = fmin(fmax(x, 0.0), (double)(w - 1u));
    double cy = fmin(fmax(y, 0.0), (double)(h - 1u));
    double fx = floor(cx), fy = floor(cy);
    uint32_t x0 = (uint32_t)fx, y0 = (uint32_t)fy;
    uint32_t x1 = (x0 + 1u < w) ? (x0 + 1u) : x0;
    uint32_t y1 = (y0 + 1u < h) ? (y0 + 1u) : y0;
    double wx = cx - fx, wy = cy - fy;
    double top = img[(size_t)y0 * w + x0] +
                 wx * (img[(size_t)y0 * w + x1] - img[(size_t)y0 * w + x0]);
    double bot = img[(size_t)y1 * w + x0] +
                 wx * (img[(size_t)y1 * w + x1] - img[(size_t)y1 * w + x0]);
    return top + wy * (bot - top);
}

static double *ref_pyr_down_d(const double *src, uint32_t ws, uint32_t hs,
                              uint32_t *wd_o, uint32_t *hd_o)
{
    uint32_t wd = (ws + 1u) >> 1u, hd = (hs + 1u) >> 1u;
    *wd_o = wd;
    *hd_o = hd;
    double *tmp = (double *)malloc((size_t)hs * wd * sizeof(double));
    double *dst = (double *)malloc((size_t)hd * wd * sizeof(double));
    for (uint32_t y = 0u; y < hs; y++) {
        for (uint32_t xd = 0u; xd < wd; xd++) {
            int32_t xs = (int32_t)(2u * xd);
            tmp[(size_t)y * wd + xd] =
                (src[(size_t)y * ws + ref_clamp(xs - 2, ws)] +
                 4.0 * src[(size_t)y * ws + ref_clamp(xs - 1, ws)] +
                 6.0 * src[(size_t)y * ws + ref_clamp(xs, ws)] +
                 4.0 * src[(size_t)y * ws + ref_clamp(xs + 1, ws)] +
                 src[(size_t)y * ws + ref_clamp(xs + 2, ws)]) *
                0.0625;
        }
    }
    for (uint32_t yd = 0u; yd < hd; yd++) {
        int32_t ys = (int32_t)(2u * yd);
        for (uint32_t xd = 0u; xd < wd; xd++) {
            dst[(size_t)yd * wd + xd] =
                (tmp[(size_t)ref_clamp(ys - 2, hs) * wd + xd] +
                 4.0 * tmp[(size_t)ref_clamp(ys - 1, hs) * wd + xd] +
                 6.0 * tmp[(size_t)ref_clamp(ys, hs) * wd + xd] +
                 4.0 * tmp[(size_t)ref_clamp(ys + 1, hs) * wd + xd] +
                 tmp[(size_t)ref_clamp(ys + 2, hs) * wd + xd]) *
                0.0625;
        }
    }
    free(tmp);
    return dst;
}

static void ref_lk_track_d(const bm_vision_lk_desc *desc, const float *i0_f,
                           const float *i1_f, const float *pts0,
                           double *pts1_out, uint32_t *stat_out)
{
    double *p0[6] = {NULL}, *p1[6] = {NULL};
    uint32_t ws[6], hs[6];
    ws[0] = desc->width;
    hs[0] = desc->height;
    size_t hw = (size_t)ws[0] * hs[0];
    p0[0] = (double *)malloc(hw * sizeof(double));
    p1[0] = (double *)malloc(hw * sizeof(double));
    for (size_t i = 0u; i < hw; i++) {
        p0[0][i] = (double)i0_f[i];
        p1[0][i] = (double)i1_f[i];
    }
    for (uint32_t l = 1u; l < desc->pyr_levels; l++) {
        p0[l] = ref_pyr_down_d(p0[l - 1u], ws[l - 1u], hs[l - 1u], &ws[l],
                               &hs[l]);
        p1[l] = ref_pyr_down_d(p1[l - 1u], ws[l - 1u], hs[l - 1u], &ws[l],
                               &hs[l]);
    }
    const int rad = (int)desc->win_radius;
    const uint32_t win = 2u * desc->win_radius + 1u;
    const int use_c = (desc->flags & BM_VISION_LK_CENTRAL_DIFF) != 0u;
    const double eps2 = (double)desc->eps * (double)desc->eps;

    for (uint32_t i = 0u; i < desc->n_pts; i++) {
        double x0 = (double)pts0[2u * i], y0 = (double)pts0[2u * i + 1u];
        if (x0 < 0.0 || x0 > (double)(ws[0] - 1u) || y0 < 0.0 ||
            y0 > (double)(hs[0] - 1u)) {
            pts1_out[2u * i] = x0;
            pts1_out[2u * i + 1u] = y0;
            stat_out[i] = 0u;
            continue;
        }
        double vx = 0.0, vy = 0.0;
        int ok = 1;
        for (int l = (int)desc->pyr_levels - 1; l >= 0; l--) {
            double sc = 1.0 / (double)(1u << (uint32_t)l);
            double px = x0 * sc, py = y0 * sc;
            if (l < (int)desc->pyr_levels - 1) {
                vx *= 2.0;
                vy *= 2.0;
            }
            if (px < 0.0 || px > (double)(ws[l] - 1u) || py < 0.0 ||
                py > (double)(hs[l] - 1u)) {
                ok = 0;
                break;
            }
            double T[31 * 31], GX[31 * 31], GY[31 * 31];
            double gxx = 0.0, gxy = 0.0, gyy = 0.0;
            for (uint32_t r = 0u; r < win; r++) {
                double dy = (double)((int)r - rad);
                for (uint32_t c = 0u; c < win; c++) {
                    double dx = (double)((int)c - rad);
                    double sx = px + dx, sy = py + dy;
                    double v11 = ref_bilinear_d(p0[l], ws[l], hs[l], sx, sy);
                    double v10 = ref_bilinear_d(p0[l], ws[l], hs[l], sx - 1, sy);
                    double v12 = ref_bilinear_d(p0[l], ws[l], hs[l], sx + 1, sy);
                    double v01 = ref_bilinear_d(p0[l], ws[l], hs[l], sx, sy - 1);
                    double v21 = ref_bilinear_d(p0[l], ws[l], hs[l], sx, sy + 1);
                    double gx, gy;
                    if (use_c) {
                        gx = 0.5 * (v12 - v10);
                        gy = 0.5 * (v21 - v01);
                    } else {
                        double v00 =
                            ref_bilinear_d(p0[l], ws[l], hs[l], sx - 1, sy - 1);
                        double v02 =
                            ref_bilinear_d(p0[l], ws[l], hs[l], sx + 1, sy - 1);
                        double v20 =
                            ref_bilinear_d(p0[l], ws[l], hs[l], sx - 1, sy + 1);
                        double v22 =
                            ref_bilinear_d(p0[l], ws[l], hs[l], sx + 1, sy + 1);
                        gx = (3.0 * (v02 - v00) + 10.0 * (v12 - v10) +
                              3.0 * (v22 - v20)) /
                             32.0;
                        gy = (3.0 * (v20 - v00) + 10.0 * (v21 - v01) +
                              3.0 * (v22 - v02)) /
                             32.0;
                    }
                    uint32_t k = r * win + c;
                    T[k] = v11;
                    GX[k] = gx;
                    GY[k] = gy;
                    gxx += gx * gx;
                    gxy += gx * gy;
                    gyy += gy * gy;
                }
            }
            double det = gxx * gyy - gxy * gxy;
            double disc =
                sqrt(fmax(0.0, (gxx - gyy) * (gxx - gyy) + 4.0 * gxy * gxy));
            double me = 0.5 * ((gxx + gyy) - disc) / (double)(win * win);
            if (det <= 1e-12 || me < (double)desc->min_eig_thresh) {
                ok = 0;
                break;
            }
            for (uint32_t it = 0u; it < desc->max_iters; it++) {
                double bx = 0.0, by = 0.0;
                for (uint32_t r = 0u; r < win; r++) {
                    double dy = (double)((int)r - rad);
                    for (uint32_t c = 0u; c < win; c++) {
                        double dx = (double)((int)c - rad);
                        double wv = ref_bilinear_d(p1[l], ws[l], hs[l],
                                                   px + vx + dx, py + vy + dy);
                        uint32_t k = r * win + c;
                        double df = T[k] - wv;
                        bx += GX[k] * df;
                        by += GY[k] * df;
                    }
                }
                double dvx = (gyy * bx - gxy * by) / det;
                double dvy = (-gxy * bx + gxx * by) / det;
                vx += dvx;
                vy += dvy;
                if (px + vx < 0.0 || px + vx > (double)(ws[l] - 1u) ||
                    py + vy < 0.0 || py + vy > (double)(hs[l] - 1u)) {
                    ok = 0;
                    break;
                }
                if (dvx * dvx + dvy * dvy <= eps2) break;
            }
            if (!ok) break;
        }
        pts1_out[2u * i] = ok ? (x0 + vx) : x0;
        pts1_out[2u * i + 1u] = ok ? (y0 + vy) : y0;
        stat_out[i] = ok ? 1u : 0u;
    }
    for (uint32_t l = 0u; l < desc->pyr_levels; l++) {
        free(p0[l]);
        free(p1[l]);
    }
}

static int cmp_dbl(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void ref_tvl1_d(const bm_vision_flow_tvl1_desc *desc, const float *i0_f,
                       const float *i1_f, double *u_out, double *v_out)
{
    const uint32_t w0 = desc->width, h0 = desc->height;
    const size_t hw = (size_t)w0 * h0;
    const double lt = (double)desc->lambda * (double)desc->theta;
    const double th = (double)desc->theta;
    const double taut = (double)desc->tau / (double)desc->theta;
    const int do_med = (desc->flags & BM_VISION_FLOW_MEDIAN_FILTER) != 0u;

    for (uint32_t b = 0u; b < desc->batch; b++) {
        double *p0[6] = {NULL}, *p1[6] = {NULL};
        uint32_t ws[6], hs[6];
        ws[0] = w0;
        hs[0] = h0;
        p0[0] = (double *)malloc(hw * sizeof(double));
        p1[0] = (double *)malloc(hw * sizeof(double));
        for (size_t i = 0u; i < hw; i++) {
            p0[0][i] = (double)i0_f[(size_t)b * hw + i];
            p1[0][i] = (double)i1_f[(size_t)b * hw + i];
        }
        for (uint32_t s = 1u; s < desc->n_scales; s++) {
            p0[s] = ref_pyr_down_d(p0[s - 1u], ws[s - 1u], hs[s - 1u], &ws[s],
                                   &hs[s]);
            p1[s] = ref_pyr_down_d(p1[s - 1u], ws[s - 1u], hs[s - 1u], &ws[s],
                                   &hs[s]);
        }
        double *u = (double *)calloc(hw, sizeof(double));
        double *v = (double *)calloc(hw, sizeof(double));
        double *p11 = (double *)calloc(hw, sizeof(double));
        double *p12 = (double *)calloc(hw, sizeof(double));
        double *p21 = (double *)calloc(hw, sizeof(double));
        double *p22 = (double *)calloc(hw, sizeof(double));
        double *tmp = (double *)calloc(hw, sizeof(double));
        double *i1x = (double *)calloc(hw, sizeof(double));
        double *i1y = (double *)calloc(hw, sizeof(double));
        double *gx = (double *)calloc(hw, sizeof(double));
        double *gy = (double *)calloc(hw, sizeof(double));
        double *rc = (double *)calloc(hw, sizeof(double));
        double *g2 = (double *)calloc(hw, sizeof(double));

        for (int s = (int)desc->n_scales - 1; s >= 0; s--) {
            uint32_t sw = ws[s], sh = hs[s];
            size_t sn = (size_t)sw * sh;
            if (s < (int)desc->n_scales - 1) {
                uint32_t pw = ws[s + 1], ph = hs[s + 1];
                double *flds[6] = {u, v, p11, p12, p21, p22};
                double scs[6] = {2.0, 2.0, 1.0, 1.0, 1.0, 1.0};
                for (int k = 0; k < 6; k++) {
                    for (uint32_t y = 0u; y < sh; y++)
                        for (uint32_t x = 0u; x < sw; x++)
                            tmp[(size_t)y * sw + x] =
                                scs[k] * ref_bilinear_d(flds[k], pw, ph,
                                                        0.5 * (double)x,
                                                        0.5 * (double)y);
                    memcpy(flds[k], tmp, sn * sizeof(double));
                }
            }
            for (uint32_t y = 0u; y < sh; y++) {
                for (uint32_t x = 0u; x < sw; x++) {
                    uint32_t xm = x > 0u ? x - 1u : 0u;
                    uint32_t xp = x + 1u < sw ? x + 1u : sw - 1u;
                    uint32_t ym = y > 0u ? y - 1u : 0u;
                    uint32_t yp = y + 1u < sh ? y + 1u : sh - 1u;
                    i1x[(size_t)y * sw + x] =
                        0.5 * (p1[s][(size_t)y * sw + xp] -
                               p1[s][(size_t)y * sw + xm]);
                    i1y[(size_t)y * sw + x] =
                        0.5 * (p1[s][(size_t)yp * sw + x] -
                               p1[s][(size_t)ym * sw + x]);
                }
            }
            for (uint32_t wp = 0u; wp < desc->n_warps; wp++) {
                for (uint32_t y = 0u; y < sh; y++) {
                    for (uint32_t x = 0u; x < sw; x++) {
                        size_t id = (size_t)y * sw + x;
                        double wx = (double)x + u[id], wy = (double)y + v[id];
                        if (wx < 0.0 || wx > (double)(sw - 1u) || wy < 0.0 ||
                            wy > (double)(sh - 1u)) {
                            gx[id] = gy[id] = rc[id] = g2[id] = 0.0;
                        } else {
                            double wv = ref_bilinear_d(p1[s], sw, sh, wx, wy);
                            double x1 = ref_bilinear_d(i1x, sw, sh, wx, wy);
                            double y1 = ref_bilinear_d(i1y, sw, sh, wx, wy);
                            gx[id] = x1;
                            gy[id] = y1;
                            rc[id] = wv - x1 * u[id] - y1 * v[id] - p0[s][id];
                            g2[id] = x1 * x1 + y1 * y1;
                        }
                    }
                }
                for (uint32_t it = 0u; it < desc->n_iters; it++) {
                    for (uint32_t y = 0u; y < sh; y++) {
                        for (uint32_t x = 0u; x < sw; x++) {
                            size_t id = (size_t)y * sw + x;
                            double rho =
                                rc[id] + gx[id] * u[id] + gy[id] * v[id];
                            double du = 0.0, dv = 0.0;
                            if (rho < -lt * g2[id]) {
                                du = lt * gx[id];
                                dv = lt * gy[id];
                            } else if (rho > lt * g2[id]) {
                                du = -lt * gx[id];
                                dv = -lt * gy[id];
                            } else if (g2[id] > 1e-10) {
                                double sc = -rho / g2[id];
                                du = sc * gx[id];
                                dv = sc * gy[id];
                            }
                            double d1 = (x + 1u < sw ? p11[id] : 0.0) -
                                        (x > 0u ? p11[id - 1u] : 0.0) +
                                        (y + 1u < sh ? p12[id] : 0.0) -
                                        (y > 0u ? p12[id - sw] : 0.0);
                            double d2 = (x + 1u < sw ? p21[id] : 0.0) -
                                        (x > 0u ? p21[id - 1u] : 0.0) +
                                        (y + 1u < sh ? p22[id] : 0.0) -
                                        (y > 0u ? p22[id - sw] : 0.0);
                            u[id] = (u[id] + du) + th * d1;
                            v[id] = (v[id] + dv) + th * d2;
                        }
                    }
                    for (uint32_t y = 0u; y < sh; y++) {
                        for (uint32_t x = 0u; x < sw; x++) {
                            size_t id = (size_t)y * sw + x;
                            double ux = (x + 1u < sw) ? (u[id + 1u] - u[id]) : 0.0;
                            double uy = (y + 1u < sh) ? (u[id + sw] - u[id]) : 0.0;
                            double i1 = 1.0 / (1.0 + taut * hypot(ux, uy));
                            p11[id] = (p11[id] + taut * ux) * i1;
                            p12[id] = (p12[id] + taut * uy) * i1;
                            double vx = (x + 1u < sw) ? (v[id + 1u] - v[id]) : 0.0;
                            double vy = (y + 1u < sh) ? (v[id + sw] - v[id]) : 0.0;
                            double i2 = 1.0 / (1.0 + taut * hypot(vx, vy));
                            p21[id] = (p21[id] + taut * vx) * i2;
                            p22[id] = (p22[id] + taut * vy) * i2;
                        }
                    }
                }
                if (do_med) {
                    double *uv[2] = {u, v};
                    for (int k = 0; k < 2; k++) {
                        for (uint32_t y = 0u; y < sh; y++) {
                            for (uint32_t x = 0u; x < sw; x++) {
                                double nb[9];
                                int p = 0;
                                for (int dy = -1; dy <= 1; dy++)
                                    for (int dx = -1; dx <= 1; dx++)
                                        nb[p++] =
                                            uv[k][(size_t)ref_clamp((int)y + dy, sh) *
                                                      sw +
                                                  ref_clamp((int)x + dx, sw)];
                                qsort(nb, 9u, sizeof(double), cmp_dbl);
                                tmp[(size_t)y * sw + x] = nb[4];
                            }
                        }
                        memcpy(uv[k], tmp, sn * sizeof(double));
                    }
                }
            }
        }
        memcpy(u_out + (size_t)b * hw, u, hw * sizeof(double));
        memcpy(v_out + (size_t)b * hw, v, hw * sizeof(double));
        free(u); free(v); free(p11); free(p12); free(p21); free(p22);
        free(tmp); free(i1x); free(i1y); free(gx); free(gy); free(rc); free(g2);
        for (uint32_t s = 0u; s < desc->n_scales; s++) {
            free(p0[s]);
            free(p1[s]);
        }
    }
}

static void ref_sgm_d(const bm_vision_stereo_sgm_desc *desc, const float *il_f,
                      const float *ir_f, double *disp_out)
{
    const uint32_t w = desc->width, h = desc->height, d = desc->num_disparities;
    const size_t hw = (size_t)w * h;
    const int ry = (desc->census == BM_VISION_CENSUS_5X5) ? 2 : 3;
    const int rx = (desc->census == BM_VISION_CENSUS_5X5) ? 2 : 4;
    const uint32_t max_b = (desc->census == BM_VISION_CENSUS_5X5) ? 24u : 62u;
    static const int dirs[8][2] = {{0, 1},  {0, -1},  {1, 0},  {-1, 0},
                                   {1, 1},  {-1, -1}, {1, -1}, {-1, 1}};
    uint64_t *cl = (uint64_t *)malloc(hw * sizeof(uint64_t));
    uint64_t *cr = (uint64_t *)malloc(hw * sizeof(uint64_t));
    uint32_t *sv = (uint32_t *)malloc(hw * d * sizeof(uint32_t));
    uint32_t *dr = (uint32_t *)malloc(hw * sizeof(uint32_t));
    uint32_t *pl = (uint32_t *)malloc(d * sizeof(uint32_t));
    uint32_t *nl = (uint32_t *)malloc(d * sizeof(uint32_t));

    for (uint32_t b = 0u; b < desc->batch; b++) {
        const float *il = il_f + (size_t)b * hw;
        const float *ir = ir_f + (size_t)b * hw;
        for (uint32_t y = 0u; y < h; y++) {
            for (uint32_t x = 0u; x < w; x++) {
                uint64_t bl = 0ull, br = 0ull;
                uint32_t bi = 0u;
                float ctl = il[(size_t)y * w + x], ctr = ir[(size_t)y * w + x];
                for (int dy = -ry; dy <= ry; dy++) {
                    uint32_t sy = ref_clamp((int)y + dy, h);
                    for (int dx = -rx; dx <= rx; dx++) {
                        if (dy == 0 && dx == 0) continue;
                        uint32_t sx = ref_clamp((int)x + dx, w);
                        if (il[(size_t)sy * w + sx] < ctl) bl |= (1ull << bi);
                        if (ir[(size_t)sy * w + sx] < ctr) br |= (1ull << bi);
                        bi++;
                    }
                }
                cl[(size_t)y * w + x] = bl;
                cr[(size_t)y * w + x] = br;
            }
        }
        memset(sv, 0, hw * d * sizeof(uint32_t));
        for (uint32_t pi = 0u; pi < desc->num_paths; pi++) {
            int dy = dirs[pi][0], dx = dirs[pi][1];
            uint32_t nlines = (dy == 0) ? h : ((dx == 0) ? w : (w + h - 1u));
            for (uint32_t li = 0u; li < nlines; li++) {
                int sy = 0, sx = 0;
                if (dy == 0 && dx == 1)       { sy = (int)li; sx = 0; }
                else if (dy == 0 && dx == -1) { sy = (int)li; sx = (int)w - 1; }
                else if (dy == 1 && dx == 0)  { sy = 0; sx = (int)li; }
                else if (dy == -1 && dx == 0) { sy = (int)h - 1; sx = (int)li; }
                else if (dy == 1 && dx == 1)  { sy = li < w ? 0 : (int)(li - w + 1); sx = li < w ? (int)li : 0; }
                else if (dy == -1 && dx == -1){ sy = li < w ? (int)h - 1 : (int)(h - 1 - (li - w + 1)); sx = li < w ? (int)li : (int)w - 1; }
                else if (dy == 1 && dx == -1) { sy = li < w ? 0 : (int)(li - w + 1); sx = li < w ? (int)li : (int)w - 1; }
                else                          { sy = li < w ? (int)h - 1 : (int)(h - 1 - (li - w + 1)); sx = li < w ? (int)li : 0; }
                int first = 1;
                while (sy >= 0 && sy < (int)h && sx >= 0 && sx < (int)w) {
                    uint64_t lval = cl[(size_t)sy * w + (uint32_t)sx];
                    uint32_t min_p = 0xFFFFFFFFu;
                    if (!first) {
                        for (uint32_t k = 0u; k < d; k++)
                            if (pl[k] < min_p) min_p = pl[k];
                    }
                    for (uint32_t k = 0u; k < d; k++) {
                        uint32_t c = ((uint32_t)sx >= k)
                                         ? (uint32_t)__builtin_popcountll(
                                               lval ^ cr[(size_t)sy * w +
                                                         (uint32_t)sx - k])
                                         : max_b;
                        if (first) {
                            nl[k] = c;
                        } else {
                            uint32_t m = pl[k];
                            if (k > 0u && pl[k - 1u] + desc->p1 < m)
                                m = pl[k - 1u] + desc->p1;
                            if (k + 1u < d && pl[k + 1u] + desc->p1 < m)
                                m = pl[k + 1u] + desc->p1;
                            if (min_p + desc->p2 < m) m = min_p + desc->p2;
                            nl[k] = c + m - min_p;
                        }
                        sv[((size_t)sy * w + (uint32_t)sx) * d + k] += nl[k];
                    }
                    memcpy(pl, nl, d * sizeof(uint32_t));
                    first = 0;
                    sy += dy;
                    sx += dx;
                }
            }
        }
        const int lr = (desc->flags & BM_VISION_SGM_LR_CHECK) != 0u;
        const int sp = (desc->flags & BM_VISION_SGM_NO_SUBPIXEL) == 0u;
        if (lr) {
            for (uint32_t y = 0u; y < h; y++) {
                for (uint32_t xr = 0u; xr < w; xr++) {
                    uint32_t lim = (w - xr < d) ? (w - xr) : d;
                    uint32_t bc = 0xFFFFFFFFu, bd = 0u;
                    for (uint32_t k = 0u; k < lim; k++) {
                        uint32_t v = sv[((size_t)y * w + xr + k) * d + k];
                        if (v < bc) { bc = v; bd = k; }
                    }
                    dr[(size_t)y * w + xr] = bd;
                }
            }
        }
        for (uint32_t y = 0u; y < h; y++) {
            for (uint32_t x = 0u; x < w; x++) {
                const uint32_t *s = sv + ((size_t)y * w + x) * d;
                uint32_t bc = s[0], bd = 0u;
                for (uint32_t k = 1u; k < d; k++)
                    if (s[k] < bc) { bc = s[k]; bd = k; }
                int val = 1;
                if (desc->uniqueness_ratio > 0.0f && d > 2u) {
                    uint32_t sc = 0xFFFFFFFFu;
                    for (uint32_t k = 0u; k < d; k++) {
                        uint32_t ad = k >= bd ? k - bd : bd - k;
                        if (ad > 1u && s[k] < sc) sc = s[k];
                    }
                    if (sc != 0xFFFFFFFFu &&
                        (double)sc <
                            (double)bc + (double)bc * (double)desc->uniqueness_ratio) {
                        val = 0;
                    }
                }
                if (val && lr) {
                    if (x < bd) {
                        val = 0;
                    } else {
                        uint32_t d_r = dr[(size_t)y * w + (x - bd)];
                        uint32_t ad = bd >= d_r ? bd - d_r : d_r - bd;
                        if (ad > desc->lr_max_diff) val = 0;
                    }
                }
                double dv = (double)BM_VISION_DISP_INVALID;
                if (val) {
                    dv = (double)bd;
                    if (sp && bd > 0u && bd + 1u < d) {
                        double cp = (double)s[bd - 1u], cc = (double)bc,
                               cn = (double)s[bd + 1u];
                        double den = 2.0 * (cp - 2.0 * cc + cn);
                        if (den > 0.0) dv += (cp - cn) / den;
                    }
                }
                disp_out[(size_t)b * hw + (size_t)y * w + x] = dv;
            }
        }
    }
    free(cl); free(cr); free(sv); free(dr); free(pl); free(nl);
}

// Compute 3x3 singular values of F via F^T F eigendecomposition (double)
static void svd3_svals_d(const float F[9], double svals[3])
{
    double A[3][3];
    for (int i = 0; i < 3; i++) {
        for (int j = 0; j < 3; j++) {
            double s = 0.0;
            for (int k = 0; k < 3; k++)
                s += (double)F[k * 3 + i] * (double)F[k * 3 + j];
            A[i][j] = s;
        }
    }
    static const int pq[3][2] = {{0, 1}, {0, 2}, {1, 2}};
    for (int sw = 0; sw < 25; sw++) {
        for (int m = 0; m < 3; m++) {
            int p = pq[m][0], q = pq[m][1];
            double apq = A[p][q];
            if (fabs(apq) <= 1e-18) continue;
            double tau = (A[q][q] - A[p][p]) / (2.0 * apq);
            double t = tau >= 0.0 ? 1.0 / (tau + sqrt(1.0 + tau * tau))
                                  : -1.0 / (-tau + sqrt(1.0 + tau * tau));
            double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
            A[p][p] -= t * apq;
            A[q][q] += t * apq;
            A[p][q] = A[q][p] = 0.0;
            int r = 3 - p - q;
            double arp = A[r][p], arq = A[r][q];
            A[r][p] = A[p][r] = c * arp - s * arq;
            A[r][q] = A[q][r] = s * arp + c * arq;
        }
    }
    double e[3] = {fmax(A[0][0], 0.0), fmax(A[1][1], 0.0), fmax(A[2][2], 0.0)};
    if (e[0] < e[1]) { double t = e[0]; e[0] = e[1]; e[1] = t; }
    if (e[1] < e[2]) { double t = e[1]; e[1] = e[2]; e[2] = t; }
    if (e[0] < e[1]) { double t = e[0]; e[0] = e[1]; e[1] = t; }
    svals[0] = sqrt(e[0]);
    svals[1] = sqrt(e[1]);
    svals[2] = sqrt(e[2]);
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static void test_validators_and_guards(void)
{
    bm_vision_params bp = {BM_VISION_MAX_THREADS + 1u, 0u};
    CHECK(bm_vision_params_check(&bp, 0u) == BM_ERR_RANGE, "threads > max");
    bp.threads = 0u;
    bp.flags = 1u;
    CHECK(bm_vision_params_check(&bp, 0u) == BM_ERR_ARG, "bad param flag");

    bm_vision_lk_desc lkd = {64u, 64u, 16u, 3u, 5u, 10u, 1e-3f, 1e-4f, 1.0f, 0u};
    CHECK(bm_vision_lk_desc_check(&lkd) == BM_OK, "valid lk");
    lkd.n_pts = 0u;
    CHECK(bm_vision_lk_desc_check(&lkd) == BM_ERR_EMPTY, "empty lk pts");
    lkd.n_pts = 16u;
    lkd.eps = NAN;
    CHECK(bm_vision_lk_desc_check(&lkd) == BM_ERR_NONFINITE, "nan lk eps");
    lkd.eps = 1e-3f;
    lkd.flags = BM_VISION_LK_FB_CHECK;
    lkd.fb_max_err = 0.0f;
    CHECK(bm_vision_lk_desc_check(&lkd) == BM_ERR_RANGE, "fb_max_err==0");
    lkd.fb_max_err = 1.0f;
    lkd.flags = 0x80u;
    CHECK(bm_vision_lk_desc_check(&lkd) == BM_ERR_ARG, "bad lk flag");

    bm_vision_flow_tvl1_desc fd = {1u, 32u, 32u, 3u, 3u, 8u, 0.25f, 0.15f, 0.3f, 0u};
    CHECK(bm_vision_flow_tvl1_desc_check(&fd) == BM_OK, "valid tvl1");
    fd.tau = 0.3f;
    CHECK(bm_vision_flow_tvl1_desc_check(&fd) == BM_ERR_RANGE, "tau > 0.25");
    fd.tau = 0.25f;
    fd.theta = 1e-40f;
    CHECK(bm_vision_flow_tvl1_desc_check(&fd) == BM_ERR_RANGE, "extreme tau/theta");
    fd.theta = NAN;
    CHECK(bm_vision_flow_tvl1_desc_check(&fd) == BM_ERR_NONFINITE, "nan theta");

    bm_vision_stereo_sgm_desc sd = {
        1u, 32u, 32u, 32u, BM_VISION_CENSUS_5X5, 8u, 10u, 40u, 0.05f, 1u, 0u};
    CHECK(bm_vision_stereo_sgm_desc_check(&sd) == BM_OK, "valid sgm");
    sd.num_paths = 6u;
    CHECK(bm_vision_stereo_sgm_desc_check(&sd) == BM_ERR_ARG, "paths=6");
    sd.num_paths = 8u;
    sd.p2 = 5u;
    CHECK(bm_vision_stereo_sgm_desc_check(&sd) == BM_ERR_RANGE, "p2 < p1");
    sd.p2 = 40u;
    sd.uniqueness_ratio = NAN;
    CHECK(bm_vision_stereo_sgm_desc_check(&sd) == BM_ERR_NONFINITE, "nan uniq");

    bm_vision_ransac_desc rd = {16u, 32u, 2.0f, 5u, 0.0f, 1ull, 0u};
    CHECK(bm_vision_ransac_homography_desc_check(&rd) == BM_OK, "valid H");
    CHECK(bm_vision_ransac_fundamental_desc_check(&rd) == BM_OK, "valid F8");
    rd.n_corr = 7u;
    CHECK(bm_vision_ransac_fundamental_desc_check(&rd) == BM_ERR_RANGE, "F8 < 8");
    rd.flags = BM_VISION_RANSAC_F_7PT;
    CHECK(bm_vision_ransac_fundamental_desc_check(&rd) == BM_OK, "F7 == 7 ok");
    CHECK(bm_vision_ransac_homography_desc_check(&rd) == BM_ERR_ARG, "H bad flag");
    rd.flags = 0u;
    rd.inlier_thresh = 1e30f;
    CHECK(bm_vision_ransac_homography_desc_check(&rd) == BM_ERR_RANGE, "huge t2");

    // Aliasing & NaN guards on CPU
    float img[16 * 16];
    for (int i = 0; i < 256; i++) img[i] = 0.5f;
    float pts[8] = {4, 4, 8, 8, 10, 5, 6, 12};
    uint32_t st_arr[4];
    bm_vision_lk_desc lkd2 = {16u, 16u, 4u, 2u, 2u, 5u, 1e-3f, 1e-4f, 1.0f, 0u};
    CHECK(bm_cpu_vision_lk_track_f32(&lkd2, img, img, pts, NULL, pts, st_arr,
                                     NULL, NULL, NULL) == BM_ERR_ARG,
          "lk alias rejected");
    img[7] = NAN;
    float pts_out[8];
    CHECK(bm_cpu_vision_lk_track_f32(&lkd2, img, img, pts, NULL, pts_out,
                                     st_arr, NULL, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "lk nan rejected");

    // Degenerate all-identical correspondences -> BM_ERR_RANGE
    float deg_pts[16] = {1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1, 1};
    float mod[9];
    bm_vision_ransac_desc rd2 = {8u, 16u, 2.0f, 5u, 0.0f, 132ull, 0u};
    CHECK(bm_cpu_vision_ransac_homography_f32(&rd2, deg_pts, deg_pts, mod, NULL,
                                              NULL, NULL) == BM_ERR_RANGE,
          "degenerate H -> BM_ERR_RANGE");
    CHECK(bm_cpu_vision_ransac_fundamental_f32(&rd2, deg_pts, deg_pts, mod,
                                               NULL, NULL, NULL) ==
              BM_ERR_RANGE,
          "degenerate F -> BM_ERR_RANGE");
}

static void test_cpu_lk_accuracy_and_parity(void)
{
    const uint32_t w = 128u, h = 96u;
    const size_t hw = (size_t)w * h;
    float *i0 = (float *)malloc(hw * sizeof(float));
    float *i1 = (float *)malloc(hw * sizeof(float));

    // 1. Exact subpixel translation recovery (< 1e-3 px) + OOB + flat patch
    const double dx_true = 2.37, dy_true = -1.83;
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            // Flat region in bottom-right corner [96..127, 72..95]
            if (x >= 96u && y >= 72u) {
                i0[(size_t)y * w + x] = 0.25f;
                i1[(size_t)y * w + x] = 0.25f;
            } else {
                i0[(size_t)y * w + x] = (float)synth_smooth_tex((double)x, (double)y);
                i1[(size_t)y * w + x] =
                    (float)synth_smooth_tex((double)x - dx_true, (double)y - dy_true);
            }
        }
    }
    const uint32_t n_good = 24u, n_pts = 28u;
    float pts0[28 * 2], pts1[28 * 2], errs[28];
    uint32_t st_got[28], st_ref[28];
    double pts1_ref[28 * 2];
    for (uint32_t k = 0u; k < n_good; k++) {
        pts0[2u * k] = 16.0f + (float)(k % 6u) * 9.5f;
        pts0[2u * k + 1u] = 16.0f + (float)(k / 6u) * 10.0f;
    }
    // 2 flat points + 2 OOB points
    pts0[2u * 24u] = 112.0f; pts0[2u * 24u + 1u] = 84.0f;
    pts0[2u * 25u] = 114.0f; pts0[2u * 25u + 1u] = 86.0f;
    pts0[2u * 26u] = -4.0f; pts0[2u * 26u + 1u] = 20.0f;
    pts0[2u * 27u] = (float)w + 3.0f; pts0[2u * 27u + 1u] = 20.0f;

    bm_vision_lk_desc d_lk = {h, w, n_pts, 3u, 5u, 25u, 1e-5f, 1e-4f, 0.2f,
                              BM_VISION_LK_FB_CHECK};
    bm_vision_lk_info info = {0};
    CHECK(bm_cpu_vision_lk_track_f32(&d_lk, i0, i1, pts0, NULL, pts1, st_got,
                                     errs, NULL, &info) == BM_OK,
          "cpu lk subpixel");
    CHECK(info.n_tracked == n_good, "lk tracked=%u want %u", info.n_tracked,
          n_good);
    double max_pe = 0.0;
    for (uint32_t k = 0u; k < n_good; k++) {
        CHECK(st_got[k] == 1u, "good pt %u lost", k);
        double ex = (double)pts1[2u * k] - ((double)pts0[2u * k] + dx_true);
        double ey =
            (double)pts1[2u * k + 1u] - ((double)pts0[2u * k + 1u] + dy_true);
        double pe = hypot(ex, ey);
        if (pe > max_pe) max_pe = pe;
    }
    CHECK(max_pe < 1e-3, "lk subpixel max_pe=%g >= 1e-3", max_pe);
    for (uint32_t k = n_good; k < n_pts; k++) {
        CHECK(st_got[k] == 0u, "flat/oob pt %u should fail", k);
    }

    // Pure-double parity (without FB flag) + 1-level no-scratch path
    d_lk.flags = 0u;
    CHECK(bm_cpu_vision_lk_track_f32(&d_lk, i0, i1, pts0, NULL, pts1, st_got,
                                     errs, NULL, NULL) == BM_OK,
          "cpu lk parity");
    ref_lk_track_d(&d_lk, i0, i1, pts0, pts1_ref, st_ref);
    for (uint32_t k = 0u; k < n_pts; k++) {
        CHECK(st_got[k] == st_ref[k], "lk status mismatch %u", k);
    }
    double ma = 0.0;
    double rl = rel_l2_f32_f64(pts1, pts1_ref, (size_t)2u * n_pts, &ma);
    CHECK(rl < 1e-4, "cpu lk vs double rl=%g ma=%g", rl, ma);

    bm_vision_lk_desc d_lk1 = d_lk;
    d_lk1.pyr_levels = 1u;
    CHECK(bm_cpu_vision_lk_track_f32(&d_lk1, i0, i1, pts0, NULL, pts1, st_got,
                                     errs, NULL, NULL) == BM_OK,
          "cpu lk 1-level");
    ref_lk_track_d(&d_lk1, i0, i1, pts0, pts1_ref, st_ref);
    for (uint32_t k = 0u; k < n_pts; k++) {
        CHECK(st_got[k] == st_ref[k], "lk 1-level status mismatch %u", k);
    }
    rl = rel_l2_f32_f64(pts1, pts1_ref, (size_t)2u * n_pts, &ma);
    CHECK(rl < 1e-4, "cpu lk 1-level vs double rl=%g ma=%g", rl, ma);

    // 2. Exact synthetic affine warp recovery (< 1e-3 px) with BM_VISION_LK_AFFINE
    const double ang = 0.09; // ~5.2 deg
    const double sc = 1.04, sh = 0.025;
    const double a00 = sc * cos(ang), a01 = -sc * sin(ang) + sh;
    const double a10 = sc * sin(ang), a11 = sc * cos(ang);
    const double cx = 64.0, cy = 48.0, tx = 1.65, ty = -1.25;
    double *i1_d = (double *)malloc(hw * sizeof(double));
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            double v = 255.0 * synth_tex((double)x, (double)y);
            i1[(size_t)y * w + x] = (float)v;
            i1_d[(size_t)y * w + x] = (double)(float)v;
        }
    }
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            double dx0 = (double)x - cx, dy0 = (double)y - cy;
            double wx = cx + a00 * dx0 + a01 * dy0 + tx;
            double wy = cy + a10 * dx0 + a11 * dy0 + ty;
            i0[(size_t)y * w + x] = (float)ref_bilinear_d(i1_d, w, h, wx, wy);
        }
    }
    free(i1_d);
    bm_vision_lk_desc d_aff = {
        h, w, 12u, 3u, 5u, 40u, 1e-6f, 1e-4f, 0.0f, BM_VISION_LK_AFFINE};
    for (uint32_t k = 0u; k < 12u; k++) {
        pts0[2u * k] = 28.0f + (float)(k % 4u) * 20.0f;
        pts0[2u * k + 1u] = 24.0f + (float)(k / 4u) * 20.0f;
    }
    CHECK(bm_cpu_vision_lk_track_f32(&d_aff, i0, i1, pts0, NULL, pts1, st_got,
                                     NULL, NULL, NULL) == BM_OK,
          "cpu lk affine");
    double max_aff = 0.0;
    for (uint32_t k = 0u; k < 12u; k++) {
        CHECK(st_got[k] == 1u, "affine pt %u lost", k);
        double dx0 = (double)pts0[2u * k] - cx;
        double dy0 = (double)pts0[2u * k + 1u] - cy;
        double xt = cx + a00 * dx0 + a01 * dy0 + tx;
        double yt = cy + a10 * dx0 + a11 * dy0 + ty;
        double pe = hypot((double)pts1[2u * k] - xt, (double)pts1[2u * k + 1u] - yt);
        if (pe > max_aff) max_aff = pe;
    }
    CHECK(max_aff < 1e-3, "lk affine max_err=%g >= 1e-3", max_aff);

    free(i0);
    free(i1);
}

static void test_cpu_tvl1_accuracy_and_parity(void)
{
    const uint32_t w = 64u, h = 48u;
    const size_t hw = (size_t)w * h;
    float *i0 = (float *)malloc(hw * sizeof(float));
    float *i1 = (float *)malloc(hw * sizeof(float));
    float *u = (float *)malloc(hw * sizeof(float));
    float *v = (float *)malloc(hw * sizeof(float));
    double *u_ref = (double *)malloc(hw * sizeof(double));
    double *v_ref = (double *)malloc(hw * sizeof(double));

    for (uint32_t y = 0u; y < h; y++)
        for (uint32_t x = 0u; x < w; x++)
            i0[(size_t)y * w + x] = (float)(255.0 * synth_tex((double)x, (double)y));

    // 1. Exact zero-flow fixed point: I0 == I1 => (u, v) == (0, 0) bit-exact!
    bm_vision_flow_tvl1_desc fd = {
        1u, h, w, 3u, 4u, 12u, 0.25f, 0.15f, 0.3f, BM_VISION_FLOW_MEDIAN_FILTER};
    bm_vision_flow_info info = {0};
    CHECK(bm_cpu_vision_flow_tvl1_f32(&fd, i0, i0, u, v, NULL, &info) == BM_OK,
          "cpu tvl1 zero flow");
    for (size_t i = 0u; i < hw; i++) {
        CHECK(u[i] == 0.0f && v[i] == 0.0f, "zero-flow broken at %zu", i);
    }
    CHECK(info.max_mag == 0.0, "zero-flow max_mag=%g", info.max_mag);

    // 2. Synthetic rigid translation flow recovery (EPE < 0.05 px on interior)
    const double ut = 1.35, vt = -0.85;
    for (uint32_t y = 0u; y < h; y++)
        for (uint32_t x = 0u; x < w; x++)
            i1[(size_t)y * w + x] =
                (float)(255.0 * synth_tex((double)x - ut, (double)y - vt));

    fd.n_warps = 6u;
    fd.n_iters = 20u;
    CHECK(bm_cpu_vision_flow_tvl1_f32(&fd, i0, i1, u, v, NULL, &info) == BM_OK,
          "cpu tvl1 rigid");
    double epe_sum = 0.0;
    uint32_t epe_n = 0u;
    for (uint32_t y = 8u; y + 8u < h; y++) {
        for (uint32_t x = 8u; x + 8u < w; x++) {
            size_t idx = (size_t)y * w + x;
            epe_sum += hypot((double)u[idx] - ut, (double)v[idx] - vt);
            epe_n++;
        }
    }
    double epe = epe_sum / (double)epe_n;
    CHECK(epe < 0.05, "tvl1 rigid interior EPE=%g >= 0.05", epe);

    // 3. Synthetic sheared + rotational flow recovery (EPE < 0.05 px)
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            double rx = (double)x - 32.0, ry = (double)y - 24.0;
            double ux = 0.015 * rx - 0.02 * ry + 0.5;
            double vy = 0.02 * rx + 0.01 * ry - 0.4;
            i1[(size_t)y * w + x] =
                (float)(255.0 * synth_tex((double)x - ux, (double)y - vy));
        }
    }
    CHECK(bm_cpu_vision_flow_tvl1_f32(&fd, i0, i1, u, v, NULL, NULL) == BM_OK,
          "cpu tvl1 rot/shear");
    epe_sum = 0.0;
    epe_n = 0u;
    for (uint32_t y = 10u; y + 10u < h; y++) {
        for (uint32_t x = 10u; x + 10u < w; x++) {
            double rx = (double)x - 32.0, ry = (double)y - 24.0;
            double ux = 0.015 * rx - 0.02 * ry + 0.5;
            double vy = 0.02 * rx + 0.01 * ry - 0.4;
            size_t idx = (size_t)y * w + x;
            epe_sum += hypot((double)u[idx] - ux, (double)v[idx] - vy);
            epe_n++;
        }
    }
    CHECK(epe_sum / (double)epe_n < 0.05, "tvl1 rot/shear EPE=%g >= 0.05",
          epe_sum / (double)epe_n);

    // 4. Pure-double parity (rel_l2 < 1e-4)
    fd.n_warps = 3u;
    fd.n_iters = 6u;
    fd.flags = 0u;
    CHECK(bm_cpu_vision_flow_tvl1_f32(&fd, i0, i1, u, v, NULL, NULL) == BM_OK,
          "cpu tvl1 parity");
    ref_tvl1_d(&fd, i0, i1, u_ref, v_ref);
    double mau = 0.0, mav = 0.0;
    double rlu = rel_l2_f32_f64(u, u_ref, hw, &mau);
    double rlv = rel_l2_f32_f64(v, v_ref, hw, &mav);
    CHECK(rlu < 1e-4 && rlv < 1e-4, "tvl1 vs double rlu=%g rlv=%g", rlu, rlv);

    free(i0); free(i1); free(u); free(v); free(u_ref); free(v_ref);
}

static void test_cpu_sgm_accuracy_and_parity(void)
{
    const uint32_t w = 96u, h = 64u, d = 32u;
    const size_t hw = (size_t)w * h;
    float *il = (float *)malloc(hw * sizeof(float));
    float *ir = (float *)malloc(hw * sizeof(float));
    float *disp = (float *)malloc(hw * sizeof(float));
    double *d_ref = (double *)malloc(hw * sizeof(double));

    // 1. Slanted-plane stereo pair: d_true(x, y) = 4.5 + 0.08*x + 0.04*y
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            il[(size_t)y * w + x] =
                (float)synth_stereo_tex((double)x, (double)y);
            // I_R(x - d(x, y), y) = I_L(x, y) => 0.92 * x = xr + 4.5 + 0.04*y
            double x_src = ((double)x + 4.5 + 0.04 * (double)y) / 0.92;
            ir[(size_t)y * w + x] = (float)synth_stereo_tex(x_src, (double)y);
        }
    }
    bm_vision_stereo_sgm_desc sd = {1u,
                                    h,
                                    w,
                                    d,
                                    BM_VISION_CENSUS_7X9,
                                    8u,
                                    24u,
                                    120u,
                                    0.0f,
                                    1u,
                                    BM_VISION_SGM_LR_CHECK};
    bm_vision_sgm_info info = {0};
    CHECK(bm_cpu_vision_stereo_sgm_f32(&sd, il, ir, disp, NULL, &info) == BM_OK,
          "cpu sgm slanted");

    double mae_sum = 0.0;
    uint32_t tot_in = 0u, subpix_ok = 0u;
    for (uint32_t y = 8u; y + 8u < h; y++) {
        for (uint32_t x = 22u; x + 8u < w; x++) {
            double dt = 4.5 + 0.08 * (double)x + 0.04 * (double)y;
            double got = (double)disp[(size_t)y * w + x];
            CHECK(got >= 0.0, "interior pixel (%u,%u) invalid", x, y);
            double ae = fabs(got - dt);
            mae_sum += ae;
            if (ae < 0.5) subpix_ok++;
            tot_in++;
        }
    }
    double mae = mae_sum / (double)tot_in;
    double acc = (double)subpix_ok / (double)tot_in;
    CHECK(mae < 0.1 && acc > 0.99, "sgm slanted mae=%g acc=%g", mae, acc);

    // Pure-double / exact integer parity (5x5 4-path + 7x9 8-path + LR + uniq)
    sd.uniqueness_ratio = 0.05f;
    CHECK(bm_cpu_vision_stereo_sgm_f32(&sd, il, ir, disp, NULL, NULL) == BM_OK,
          "cpu sgm 7x9 8p");
    ref_sgm_d(&sd, il, ir, d_ref);
    double ma = 0.0;
    double rl = rel_l2_f32_f64(disp, d_ref, hw, &ma);
    CHECK(rl < 1e-4 && ma < 1e-4, "sgm 7x9 8p parity rl=%g ma=%g", rl, ma);

    // Odd D = 19, 5x5 census, 4-path, large P2 = 300 (> 255)
    sd.num_disparities = 19u;
    sd.census = BM_VISION_CENSUS_5X5;
    sd.num_paths = 4u;
    sd.p1 = 20u;
    sd.p2 = 300u;
    CHECK(bm_cpu_vision_stereo_sgm_f32(&sd, il, ir, disp, NULL, NULL) == BM_OK,
          "cpu sgm odd D");
    ref_sgm_d(&sd, il, ir, d_ref);
    rl = rel_l2_f32_f64(disp, d_ref, hw, &ma);
    CHECK(rl < 1e-4 && ma < 1e-4, "sgm odd D parity rl=%g ma=%g", rl, ma);

    // 2. Stepped-depth stereo scene (d_bg = 6.0, foreground box d_fg = 18.0)
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            int fg_l = (x >= 36u && x < 72u && y >= 16u && y < 48u);
            il[(size_t)y * w + x] = (float)(fg_l
                ? synth_stereo_tex((double)x * 1.13 + 17.3, (double)y * 1.09 + 31.7)
                : synth_stereo_tex((double)x, (double)y));
            // Right image pixel xr sees foreground if (xr + 18) is in fg box
            int fg_r = (x + 18u >= 36u && x + 18u < 72u && y >= 16u && y < 48u);
            double x_src = (double)x + (fg_r ? 18.0 : 6.0);
            ir[(size_t)y * w + x] = (float)(fg_r
                ? synth_stereo_tex(x_src * 1.13 + 17.3, (double)y * 1.09 + 31.7)
                : synth_stereo_tex(x_src, (double)y));
        }
    }
    bm_vision_stereo_sgm_desc sd_step = {1u,
                                         h,
                                         w,
                                         32u,
                                         BM_VISION_CENSUS_7X9,
                                         8u,
                                         20u,
                                         120u,
                                         0.0f,
                                         1u,
                                         BM_VISION_SGM_LR_CHECK};
    CHECK(bm_cpu_vision_stereo_sgm_f32(&sd_step, il, ir, disp, NULL, NULL) ==
              BM_OK,
          "cpu sgm stepped");
    double step_mae = 0.0;
    uint32_t step_n = 0u;
    for (uint32_t y = 20u; y < 44u; y++) {
        for (uint32_t x = 42u; x < 66u; x++) {
            step_mae += fabs((double)disp[(size_t)y * w + x] - 18.0);
            step_n++;
        }
    }
    CHECK(step_mae / (double)step_n < 0.1, "sgm stepped fg mae=%g",
          step_mae / (double)step_n);

    free(il); free(ir); free(disp); free(d_ref);
}

static void make_homography_scene(uint64_t *rng, uint32_t n_corr,
                                  double outlier_frac, double noise_std,
                                  float *pts0, float *pts1, uint8_t *gt_inl,
                                  double H_true[9])
{
    const double Ht[9] = {1.12, -0.18, 42.5, 0.14, 0.94, -27.3, 0.00025,
                          -0.00018, 1.0};
    memcpy(H_true, Ht, sizeof Ht);
    uint32_t n_inl = (uint32_t)((double)n_corr * (1.0 - outlier_frac));
    for (uint32_t i = 0u; i < n_corr; i++) {
        double x = 50.0 + 540.0 * rng_f01(rng);
        double y = 40.0 + 400.0 * rng_f01(rng);
        pts0[2u * i] = (float)x;
        pts0[2u * i + 1u] = (float)y;
        if (i < n_inl) {
            double w = Ht[6] * x + Ht[7] * y + Ht[8];
            double xp = (Ht[0] * x + Ht[1] * y + Ht[2]) / w +
                        noise_std * rng_sym(rng, 1.0);
            double yp = (Ht[3] * x + Ht[4] * y + Ht[5]) / w +
                        noise_std * rng_sym(rng, 1.0);
            pts1[2u * i] = (float)xp;
            pts1[2u * i + 1u] = (float)yp;
            if (gt_inl) gt_inl[i] = 1u;
        } else {
            pts1[2u * i] = (float)(20.0 + 600.0 * rng_f01(rng));
            pts1[2u * i + 1u] = (float)(20.0 + 440.0 * rng_f01(rng));
            if (gt_inl) gt_inl[i] = 0u;
        }
    }
}

static void make_epipolar_scene(uint64_t *rng, uint32_t n_corr,
                                double outlier_frac, double noise_std,
                                float *pts0, float *pts1, uint8_t *gt_inl)
{
    // Two calibrated pinhole cameras looking at a 3D cloud Z in [4, 10]
    const double fx = 520.0, fy = 520.0, cx = 320.0, cy = 240.0;
    const double a = 0.14, b = -0.09, c = 0.06;
    const double R[9] = {cos(a) * cos(b),
                         cos(a) * sin(b) * sin(c) - sin(a) * cos(c),
                         cos(a) * sin(b) * cos(c) + sin(a) * sin(c),
                         sin(a) * cos(b),
                         sin(a) * sin(b) * sin(c) + cos(a) * cos(c),
                         sin(a) * sin(b) * cos(c) - cos(a) * sin(c),
                         -sin(b),
                         cos(b) * sin(c),
                         cos(b) * cos(c)};
    const double t[3] = {0.85, -0.22, 0.35};
    // True F = K^{-T} [t]_x R K^{-1} so generated gross outliers stay truly off-epipolar
    const double tx[9] = {0, -t[2], t[1], t[2], 0, -t[0], -t[1], t[0], 0};
    double E[9] = {0};
    for (int r = 0; r < 3; r++)
        for (int cc = 0; cc < 3; cc++)
            for (int k = 0; k < 3; k++) E[r * 3 + cc] += tx[r * 3 + k] * R[k * 3 + cc];
    const double Ki[9] = {1.0 / fx, 0, -cx / fx, 0, 1.0 / fy, -cy / fy, 0, 0, 1};
    double tmpF[9] = {0}, Ft[9] = {0};
    for (int r = 0; r < 3; r++)
        for (int cc = 0; cc < 3; cc++)
            for (int k = 0; k < 3; k++) tmpF[r * 3 + cc] += E[r * 3 + k] * Ki[k * 3 + cc];
    for (int r = 0; r < 3; r++)
        for (int cc = 0; cc < 3; cc++)
            for (int k = 0; k < 3; k++) Ft[r * 3 + cc] += Ki[k * 3 + r] * tmpF[k * 3 + cc];

    uint32_t n_inl = (uint32_t)((double)n_corr * (1.0 - outlier_frac));
    for (uint32_t i = 0u; i < n_corr; i++) {
        double X = rng_sym(rng, 2.2);
        double Y = rng_sym(rng, 1.6);
        double Z = 4.5 + 4.5 * rng_f01(rng);
        double u0 = fx * (X / Z) + cx;
        double v0 = fy * (Y / Z) + cy;
        pts0[2u * i] = (float)u0;
        pts0[2u * i + 1u] = (float)v0;
        if (i < n_inl) {
            double X1 = R[0] * X + R[1] * Y + R[2] * Z + t[0];
            double Y1 = R[3] * X + R[4] * Y + R[5] * Z + t[1];
            double Z1 = R[6] * X + R[7] * Y + R[8] * Z + t[2];
            double u1 = fx * (X1 / Z1) + cx + noise_std * rng_sym(rng, 1.0);
            double v1 = fy * (Y1 / Z1) + cy + noise_std * rng_sym(rng, 1.0);
            pts1[2u * i] = (float)u1;
            pts1[2u * i + 1u] = (float)v1;
            if (gt_inl) gt_inl[i] = 1u;
        } else {
            double u1 = 0.0, v1 = 0.0;
            for (int tries = 0; tries < 16; tries++) {
                u1 = 30.0 + 580.0 * rng_f01(rng);
                v1 = 30.0 + 420.0 * rng_f01(rng);
                double fx0 = Ft[0] * u0 + Ft[1] * v0 + Ft[2];
                double fx1 = Ft[3] * u0 + Ft[4] * v0 + Ft[5];
                double fx2 = Ft[6] * u0 + Ft[7] * v0 + Ft[8];
                double ftx0 = Ft[0] * u1 + Ft[3] * v1 + Ft[6];
                double ftx1 = Ft[1] * u1 + Ft[4] * v1 + Ft[7];
                double num = u1 * fx0 + v1 * fx1 + fx2;
                double den = fx0 * fx0 + fx1 * fx1 + ftx0 * ftx0 + ftx1 * ftx1;
                if (den > 1e-24 && (num * num) / den > 100.0) break;
            }
            pts1[2u * i] = (float)u1;
            pts1[2u * i + 1u] = (float)v1;
            if (gt_inl) gt_inl[i] = 0u;
        }
    }
}

static void test_cpu_ransac_geometry_and_outliers(void)
{
    uint64_t rng = 0x132004ull;
    const uint32_t n = 1000u;
    float *p0 = (float *)malloc((size_t)2u * n * sizeof(float));
    float *p1 = (float *)malloc((size_t)2u * n * sizeof(float));
    uint8_t *gt = (uint8_t *)malloc(n);
    uint32_t *mask = (uint32_t *)malloc(n * sizeof(uint32_t));
    double H_true[9];

    // 1. Homography: 50% gross outliers + LM refinement -> >99.5% recovery & exact x' ~ H x
    make_homography_scene(&rng, n, 0.50, 0.0, p0, p1, gt, H_true);
    bm_vision_ransac_desc rd_h = {n, 1024u, 2.0f, 15u, 1e-3f, 0xABCDEF1234ull, 0u};
    float H[9];
    bm_vision_ransac_info hi = {0};
    CHECK(bm_cpu_vision_ransac_homography_f32(&rd_h, p0, p1, H, mask, NULL,
                                              &hi) == BM_OK,
          "cpu ransac H");
    uint32_t tp = 0u, gt_cnt = 0u;
    double max_reproj = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        if (gt[i]) {
            gt_cnt++;
            if (mask[i]) tp++;
            double x = p0[2u * i], y = p0[2u * i + 1u];
            double w = H[6] * x + H[7] * y + H[8];
            double xh = (H[0] * x + H[1] * y + H[2]) / w;
            double yh = (H[3] * x + H[4] * y + H[5]) / w;
            double re = hypot(xh - p1[2u * i], yh - p1[2u * i + 1u]);
            if (re > max_reproj) max_reproj = re;
        }
    }
    CHECK((double)tp / (double)gt_cnt > 0.995, "H inlier recall=%u/%u", tp,
          gt_cnt);
    CHECK(max_reproj < 1e-3, "H exact x'~Hx max_reproj=%g", max_reproj);

    // 2. Fundamental Matrix (8-pt normalized + 7-pt cubic): 50% outliers,
    //    exact epipolar constraint x'^T F x == 0 & det(F) == 0 (sigma_3 == 0)!
    make_epipolar_scene(&rng, n, 0.50, 0.0, p0, p1, gt);
    for (int mode = 0; mode < 2; mode++) {
        bm_vision_ransac_desc rd_f = {
            n,
            mode == 0 ? 4096u : 2048u,
            2.0f,
            15u,
            1e-3f,
            0x777123456ull,
            mode == 0 ? 0u : BM_VISION_RANSAC_F_7PT};
        float F[9];
        bm_vision_ransac_info fi = {0};
        CHECK(bm_cpu_vision_ransac_fundamental_f32(&rd_f, p0, p1, F, mask, NULL,
                                                   &fi) == BM_OK,
              "cpu ransac F mode=%d", mode);
        double sv[3];
        svd3_svals_d(F, sv);
        double det_f = (double)F[0] * ((double)F[4] * F[8] - (double)F[5] * F[7]) -
                       (double)F[1] * ((double)F[3] * F[8] - (double)F[5] * F[6]) +
                       (double)F[2] * ((double)F[3] * F[7] - (double)F[4] * F[6]);
        CHECK(sv[2] / sv[0] < 1e-5 && fabs(det_f) < 1e-6,
              "F rank-2 violated mode=%d s3/s1=%g det=%g", mode, sv[2] / sv[0],
              det_f);

        tp = 0u;
        gt_cnt = 0u;
        double max_samp = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            if (gt[i]) {
                gt_cnt++;
                if (mask[i]) tp++;
                double x = p0[2u * i], y = p0[2u * i + 1u];
                double xp = p1[2u * i], yp = p1[2u * i + 1u];
                double fx0 = F[0] * x + F[1] * y + F[2];
                double fx1 = F[3] * x + F[4] * y + F[5];
                double fx2 = F[6] * x + F[7] * y + F[8];
                double ftx0 = F[0] * xp + F[3] * yp + F[6];
                double ftx1 = F[1] * xp + F[4] * yp + F[7];
                double num = xp * fx0 + yp * fx1 + fx2;
                double sd = fabs(num) /
                            sqrt(fx0 * fx0 + fx1 * fx1 + ftx0 * ftx0 + ftx1 * ftx1);
                if (sd > max_samp) max_samp = sd;
            }
        }
        CHECK((double)tp / (double)gt_cnt > 0.995,
              "F mode=%d inlier recall=%u/%u", mode, tp, gt_cnt);
        CHECK(max_samp < 5e-3, "F mode=%d epipolar err=%g", mode, max_samp);
    }

    free(p0); free(p1); free(gt); free(mask);
}

// 4-thread CPU TSan stress across all 5 APIs
typedef struct cpu_tsan_arg {
    int tid;
    int err;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    uint64_t rng = 0x55550000ull + (uint64_t)a->tid * 997ull;
    const uint32_t w = 32u, h = 24u;
    float i0[32 * 24], i1[32 * 24], u[32 * 24], v[32 * 24], disp[32 * 24];
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            i0[y * w + x] = (float)synth_stereo_tex(x, y);
            i1[y * w + x] = (float)synth_stereo_tex(x + 2.0, y);
        }
    }
    float pts0[16] = {10, 10, 14, 12, 18, 10, 12, 16,
                      16, 16, 20, 12, 22, 14, 15, 11};
    float pts1[16];
    uint32_t st[8];
    bm_vision_lk_desc lkd = {h, w, 8u, 2u, 3u, 8u, 1e-3f, 1e-4f, 0.0f, 0u};
    bm_vision_flow_tvl1_desc fd = {1u, h, w, 2u, 2u, 4u, 0.25f, 0.15f, 0.3f, 0u};
    bm_vision_stereo_sgm_desc sd = {
        1u, h, w, 16u, BM_VISION_CENSUS_5X5, 4u, 8u, 32u, 0.0f, 1u, 0u};
    float rp0[128], rp1[128], mod[9];
    double Ht[9];
    make_homography_scene(&rng, 64u, 0.25, 0.1, rp0, rp1, NULL, Ht);
    bm_vision_ransac_desc rd_h = {64u, 64u, 2.5f, 5u, 1e-3f, 100ull + a->tid, 0u};
    float fp0[128], fp1[128];
    make_epipolar_scene(&rng, 64u, 0.25, 0.1, fp0, fp1, NULL);
    bm_vision_ransac_desc rd_f = {64u, 128u, 2.5f, 5u, 1e-3f, 200ull + a->tid, 0u};
    bm_vision_params vp = {2u, 0u};

    for (int it = 0; it < 2; it++) {
        if (bm_cpu_vision_lk_track_f32(&lkd, i0, i1, pts0, NULL, pts1, st, NULL,
                                       &vp, NULL) != BM_OK ||
            bm_cpu_vision_flow_tvl1_f32(&fd, i0, i1, u, v, &vp, NULL) != BM_OK ||
            bm_cpu_vision_stereo_sgm_f32(&sd, i0, i1, disp, &vp, NULL) != BM_OK ||
            bm_cpu_vision_ransac_homography_f32(&rd_h, rp0, rp1, mod, NULL, &vp,
                                                NULL) != BM_OK ||
            bm_cpu_vision_ransac_fundamental_f32(&rd_f, fp0, fp1, mod, NULL, &vp,
                                                 NULL) != BM_OK) {
            a->err = 1;
            return NULL;
        }
    }
    return NULL;
}

static void test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].err = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].err == 0, "cpu tsan worker %d failed", i);
    }
}

// ---------------------------------------------------------------------------
// Metal Hardware Tests (`test_vision hw`)
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t bytes, const void *init)
{
    id<MTLBuffer> b =
        [dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                         options:MTLResourceStorageModeShared];
    if (b != nil && init != NULL && bytes > 0u) memcpy(b.contents, init, bytes);
    return b;
}

static id<MTLBuffer> mk_priv_from(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  const void *src, size_t bytes)
{
    id<MTLBuffer> pb =
        [dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                         options:MTLResourceStorageModePrivate];
    if (pb == nil || src == NULL || bytes == 0u) return pb;
    id<MTLBuffer> sb = mk_sh(dev, bytes, src);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:sb
             sourceOffset:0u
                 toBuffer:pb
        destinationOffset:0u
                     size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return pb;
}

static void read_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                      id<MTLBuffer> pb, void *dst, size_t bytes)
{
    id<MTLBuffer> sb = mk_sh(dev, bytes, NULL);
    id<MTLCommandBuffer> cb = [q commandBuffer];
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

static void test_hw_gpu_parity_all_pillars(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    bm_gpu_vision *ctx = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_vision_create((__bridge void *)dev, (__bridge void *)q,
                               BM_VISION_GPU, &ctx, msg, sizeof msg) == BM_OK,
          "create GPU ctx: %s", msg);

    // 1. LK parity: fast simdgroup (r=5, FB), central-diff, general (r=9), and 6-DOF affine
    {
        const uint32_t w = 96u, h = 80u, n = 40u;
        const size_t hw = (size_t)w * h;
        float *i0 = (float *)malloc(hw * sizeof(float));
        float *i1 = (float *)malloc(hw * sizeof(float));
        for (uint32_t y = 0u; y < h; y++)
            for (uint32_t x = 0u; x < w; x++) {
                i0[y * w + x] = (float)synth_tex(x, y);
                i1[y * w + x] = (float)synth_tex(x - 1.73, y + 1.29);
            }
        float pts0[40 * 2], cpu_p1[40 * 2], cpu_err[40];
        uint32_t cpu_st[40];
        for (uint32_t k = 0u; k < n; k++) {
            pts0[2u * k] = 12.0f + (float)(k % 8u) * 9.0f;
            pts0[2u * k + 1u] = 12.0f + (float)(k / 8u) * 11.0f;
        }
        pts0[0] = -3.0f; // OOB point

        id<MTLBuffer> bi0 = mk_sh(dev, hw * sizeof(float), i0);
        id<MTLBuffer> bi1 = mk_sh(dev, hw * sizeof(float), i1);
        id<MTLBuffer> bp0 = mk_sh(dev, n * 2u * sizeof(float), pts0);
        id<MTLBuffer> bp1 = mk_sh(dev, n * 2u * sizeof(float), NULL);
        id<MTLBuffer> bst = mk_sh(dev, n * sizeof(uint32_t), NULL);
        id<MTLBuffer> ber = mk_sh(dev, n * sizeof(float), NULL);

        const uint32_t rads[4] = {5u, 4u, 9u, 5u};
        const uint32_t flgs[4] = {BM_VISION_LK_FB_CHECK,
                                  BM_VISION_LK_CENTRAL_DIFF, 0u,
                                  BM_VISION_LK_AFFINE};
        for (int c = 0; c < 4; c++) {
            bm_vision_lk_desc d = {
                h, w, n, 3u, rads[c], 15u, 1e-4f, 1e-4f, 0.5f, flgs[c]};
            bm_vision_lk_info ci = {0}, gi = {0};
            CHECK(bm_cpu_vision_lk_track_f32(&d, i0, i1, pts0, NULL, cpu_p1,
                                             cpu_st, cpu_err, NULL, &ci) == BM_OK,
                  "cpu lk c=%d", c);
            CHECK(bm_gpu_vision_lk_track_f32(
                      ctx, &d, (__bridge void *)bi0, (__bridge void *)bi1,
                      (__bridge void *)bp0, NULL, (__bridge void *)bp1,
                      (__bridge void *)bst, (__bridge void *)ber, NULL, &gi) ==
                      BM_OK,
                  "gpu lk c=%d", c);
            CHECK(gi.n_tracked == ci.n_tracked, "lk n_tracked c=%d %u vs %u", c,
                  gi.n_tracked, ci.n_tracked);
            const uint32_t *gst = (const uint32_t *)bst.contents;
            for (uint32_t k = 0u; k < n; k++) {
                CHECK(gst[k] == cpu_st[k], "lk st mismatch c=%d k=%u", c, k);
            }
            double ma = 0.0;
            double rl = rel_l2_f32_f32((const float *)bp1.contents, cpu_p1,
                                       2u * n, &ma);
            CHECK(rl < 1e-4, "gpu lk parity c=%d rl=%g ma=%g", c, rl, ma);
        }
        free(i0); free(i1);
    }

    // 2. TV-L1 parity: fused4 (iters=8) AND fused4+remainder (iters=6) + median
    {
        const uint32_t w = 64u, h = 48u;
        const size_t hw = (size_t)w * h;
        float *i0 = (float *)malloc(hw * sizeof(float));
        float *i1 = (float *)malloc(hw * sizeof(float));
        float *cu = (float *)malloc(hw * sizeof(float));
        float *cv = (float *)malloc(hw * sizeof(float));
        for (uint32_t y = 0u; y < h; y++)
            for (uint32_t x = 0u; x < w; x++) {
                i0[y * w + x] = (float)synth_tex(x, y);
                i1[y * w + x] = (float)synth_tex(x - 1.2, y + 0.8);
            }
        id<MTLBuffer> bi0 = mk_sh(dev, hw * sizeof(float), i0);
        id<MTLBuffer> bi1 = mk_sh(dev, hw * sizeof(float), i1);
        id<MTLBuffer> bfu = mk_sh(dev, hw * sizeof(float), NULL);
        id<MTLBuffer> bfv = mk_sh(dev, hw * sizeof(float), NULL);

        const uint32_t iters_list[2] = {8u, 6u};
        const uint32_t flags_list[2] = {0u, BM_VISION_FLOW_MEDIAN_FILTER};
        for (int c = 0; c < 2; c++) {
            bm_vision_flow_tvl1_desc d = {
                1u,    h,     w,     3u,   4u, iters_list[c],
                0.25f, 0.15f, 0.3f, flags_list[c]};
            bm_vision_flow_info ci = {0}, gi = {0};
            CHECK(bm_cpu_vision_flow_tvl1_f32(&d, i0, i1, cu, cv, NULL, &ci) ==
                      BM_OK,
                  "cpu tvl1 c=%d", c);
            CHECK(bm_gpu_vision_flow_tvl1_f32(
                      ctx, &d, (__bridge void *)bi0, (__bridge void *)bi1,
                      (__bridge void *)bfu, (__bridge void *)bfv, NULL, &gi) ==
                      BM_OK,
                  "gpu tvl1 c=%d", c);
            double mau = 0.0, mav = 0.0;
            double rlu =
                rel_l2_f32_f32((const float *)bfu.contents, cu, hw, &mau);
            double rlv =
                rel_l2_f32_f32((const float *)bfv.contents, cv, hw, &mav);
            CHECK(rlu < 1e-4 && rlv < 1e-4, "gpu tvl1 c=%d rlu=%g rlv=%g", c,
                  rlu, rlv);
            CHECK(fabs(gi.mean_mag - ci.mean_mag) < 1e-4, "tvl1 mean_mag");
        }
        // Exact zero-flow fixed point on GPU
        bm_vision_flow_tvl1_desc dz = {
            1u, h, w, 3u, 3u, 8u, 0.25f, 0.15f, 0.3f, 0u};
        CHECK(bm_gpu_vision_flow_tvl1_f32(
                  ctx, &dz, (__bridge void *)bi0, (__bridge void *)bi0,
                  (__bridge void *)bfu, (__bridge void *)bfv, NULL, NULL) ==
                  BM_OK,
              "gpu tvl1 zero");
        const float *gu = (const float *)bfu.contents;
        const float *gv = (const float *)bfv.contents;
        for (size_t i = 0u; i < hw; i++) {
            CHECK(gu[i] == 0.0f && gv[i] == 0.0f, "gpu zero flow broke %zu", i);
        }
        free(i0); free(i1); free(cu); free(cv);
    }

    // 3. SGM parity: 5x5 & 7x9, 4-path & 8-path, fast_u8 & u16 fallback, D=32/64/19, LR+uniq
    {
        const uint32_t w = 80u, h = 56u;
        const size_t hw = (size_t)w * h;
        float *il = (float *)malloc(hw * sizeof(float));
        float *ir = (float *)malloc(hw * sizeof(float));
        float *cd = (float *)malloc(hw * sizeof(float));
        for (uint32_t y = 0u; y < h; y++)
            for (uint32_t x = 0u; x < w; x++) {
                il[y * w + x] = (float)synth_stereo_tex(x, y);
                ir[y * w + x] =
                    (float)synth_stereo_tex(((double)x + 6.0) / 0.94, y);
            }
        id<MTLBuffer> bil = mk_sh(dev, hw * sizeof(float), il);
        id<MTLBuffer> bir = mk_sh(dev, hw * sizeof(float), ir);
        id<MTLBuffer> bdo = mk_sh(dev, hw * sizeof(float), NULL);

        bm_vision_stereo_sgm_desc cfgs[3] = {
            {1u, h, w, 32u, BM_VISION_CENSUS_5X5, 8u, 10u, 50u, 0.05f, 1u,
             BM_VISION_SGM_LR_CHECK},
            {1u, h, w, 64u, BM_VISION_CENSUS_7X9, 8u, 12u, 60u, 0.0f, 1u, 0u},
            {1u, h, w, 19u, BM_VISION_CENSUS_5X5, 4u, 25u, 300u, 0.05f, 0u,
             BM_VISION_SGM_LR_CHECK | BM_VISION_SGM_NO_SUBPIXEL}};
        for (int c = 0; c < 3; c++) {
            bm_vision_sgm_info ci = {0}, gi = {0};
            CHECK(bm_cpu_vision_stereo_sgm_f32(&cfgs[c], il, ir, cd, NULL,
                                               &ci) == BM_OK,
                  "cpu sgm c=%d", c);
            CHECK(bm_gpu_vision_stereo_sgm_f32(
                      ctx, &cfgs[c], (__bridge void *)bil, (__bridge void *)bir,
                      (__bridge void *)bdo, NULL, &gi) == BM_OK,
                  "gpu sgm c=%d", c);
            CHECK(gi.n_valid == ci.n_valid, "sgm n_valid c=%d %u vs %u", c,
                  gi.n_valid, ci.n_valid);
            double ma = 0.0;
            double rl =
                rel_l2_f32_f32((const float *)bdo.contents, cd, hw, &ma);
            CHECK(rl < 1e-4 && ma < 1e-4, "gpu sgm parity c=%d rl=%g ma=%g", c,
                  rl, ma);
        }
        free(il); free(ir); free(cd);
    }

    // 4. RANSAC + Single-CB LM parity: Homography, 8-pt F, 7-pt F
    {
        uint64_t rng = 0x132BEEFull;
        const uint32_t n = 512u;
        float *p0 = (float *)malloc(2u * n * sizeof(float));
        float *p1 = (float *)malloc(2u * n * sizeof(float));
        uint32_t *cm = (uint32_t *)malloc(n * sizeof(uint32_t));
        double Ht[9];
        make_homography_scene(&rng, n, 0.45, 0.25, p0, p1, NULL, Ht);
        id<MTLBuffer> bp0 = mk_sh(dev, 2u * n * sizeof(float), p0);
        id<MTLBuffer> bp1 = mk_sh(dev, 2u * n * sizeof(float), p1);
        id<MTLBuffer> bmod = mk_sh(dev, 9u * sizeof(float), NULL);
        id<MTLBuffer> bmk = mk_sh(dev, n * sizeof(uint32_t), NULL);

        bm_vision_ransac_desc rdh = {n, 512u, 2.0f, 12u, 1e-3f, 0x12345ull, 0u};
        float cH[9];
        bm_vision_ransac_info ci = {0}, gi = {0};
        CHECK(bm_cpu_vision_ransac_homography_f32(&rdh, p0, p1, cH, cm, NULL,
                                                  &ci) == BM_OK,
              "cpu H");
        CHECK(bm_gpu_vision_ransac_homography_f32(
                  ctx, &rdh, (__bridge void *)bp0, (__bridge void *)bp1,
                  (__bridge void *)bmod, (__bridge void *)bmk, NULL, &gi) ==
                  BM_OK,
              "gpu H");
        double ma = 0.0;
        double rl = rel_l2_f32_f32((const float *)bmod.contents, cH, 9u, &ma);
        CHECK(rl < 1e-3 && gi.n_inliers >= ci.n_inliers - 2u,
              "gpu H parity rl=%g ginl=%u cinl=%u", rl, gi.n_inliers,
              ci.n_inliers);

        // Fundamental 8-pt & 7-pt
        make_epipolar_scene(&rng, n, 0.45, 0.15, p0, p1, NULL);
        memcpy(bp0.contents, p0, 2u * n * sizeof(float));
        memcpy(bp1.contents, p1, 2u * n * sizeof(float));
        for (int m = 0; m < 2; m++) {
            bm_vision_ransac_desc rdf = {
                n,
                m == 0 ? 1024u : 512u,
                2.0f,
                12u,
                1e-3f,
                0x99999ull,
                m == 0 ? 0u : BM_VISION_RANSAC_F_7PT};
            float cF[9];
            CHECK(bm_cpu_vision_ransac_fundamental_f32(&rdf, p0, p1, cF, cm,
                                                       NULL, &ci) == BM_OK,
                  "cpu F m=%d", m);
            CHECK(bm_gpu_vision_ransac_fundamental_f32(
                      ctx, &rdf, (__bridge void *)bp0, (__bridge void *)bp1,
                      (__bridge void *)bmod, (__bridge void *)bmk, NULL, &gi) ==
                      BM_OK,
                  "gpu F m=%d", m);
            const float *gF = (const float *)bmod.contents;
            double sv[3];
            svd3_svals_d(gF, sv);
            CHECK(sv[2] / sv[0] < 1e-5, "gpu F m=%d rank-2 s3/s1=%g", m,
                  sv[2] / sv[0]);
            CHECK(gi.n_inliers >= ci.n_inliers - 3u,
                  "gpu F m=%d ginl=%u cinl=%u", m, gi.n_inliers, ci.n_inliers);
        }
        free(p0); free(p1); free(cm);
    }

    bm_gpu_vision_free(ctx);
}

static void test_hw_private_buffer_matrix(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_vision *ctx_cpu = NULL, *ctx_het = NULL, *ctx_gpu = NULL,
                  *ctx_auto = NULL;
    CHECK(bm_gpu_vision_create((__bridge void *)dev, (__bridge void *)q,
                               BM_VISION_CPU, &ctx_cpu, NULL, 0u) == BM_OK,
          "ctx cpu");
    CHECK(bm_gpu_vision_create((__bridge void *)dev, (__bridge void *)q,
                               BM_VISION_HETERO, &ctx_het, NULL, 0u) == BM_OK,
          "ctx het");
    CHECK(bm_gpu_vision_create((__bridge void *)dev, (__bridge void *)q,
                               BM_VISION_GPU, &ctx_gpu, NULL, 0u) == BM_OK,
          "ctx gpu");
    CHECK(bm_gpu_vision_create((__bridge void *)dev, (__bridge void *)q,
                               BM_VISION_AUTO, &ctx_auto, NULL, 0u) == BM_OK,
          "ctx auto");

    // Minimal edge shapes: n_pts = 1, 8x8 images, n_corr = 4 (H) & 8 (F), n_hyp = 1
    const uint32_t w = 8u, h = 8u;
    float img0[64], img1[64];
    for (uint32_t y = 0u; y < h; y++)
        for (uint32_t x = 0u; x < w; x++) {
            img0[y * w + x] = (float)synth_stereo_tex(x, y);
            img1[y * w + x] = (float)synth_stereo_tex(x - 0.5, y + 0.25);
        }
    float pt0[2] = {4.0f, 4.0f}, pti[2] = {4.0f, 4.0f};
    bm_vision_lk_desc lkd = {h, w, 1u, 2u, 2u, 5u, 1e-3f, 1e-5f, 0.0f, 0u};

    // Full-slot single-slot private rejection under CPU & HETERO for LK (7 active slots)
    for (int priv_slot = 0; priv_slot < 7; priv_slot++) {
        id<MTLBuffer> s[7];
        size_t sz[7] = {256, 256, 8, 8, 8, 4, 4};
        const void *in[7] = {img0, img1, pt0, pti, NULL, NULL, NULL};
        for (int k = 0; k < 7; k++) {
            s[k] = (k == priv_slot) ? mk_priv_from(dev, q, in[k], sz[k])
                                    : mk_sh(dev, sz[k], in[k]);
        }
        CHECK(bm_gpu_vision_lk_track_f32(
                  ctx_cpu, &lkd, (__bridge void *)s[0], (__bridge void *)s[1],
                  (__bridge void *)s[2], (__bridge void *)s[3],
                  (__bridge void *)s[4], (__bridge void *)s[5],
                  (__bridge void *)s[6], NULL, NULL) == BM_ERR_ARG,
              "cpu lk priv slot %d rejected", priv_slot);
        CHECK(bm_gpu_vision_lk_track_f32(
                  ctx_het, &lkd, (__bridge void *)s[0], (__bridge void *)s[1],
                  (__bridge void *)s[2], (__bridge void *)s[3],
                  (__bridge void *)s[4], (__bridge void *)s[5],
                  (__bridge void *)s[6], NULL, NULL) == BM_ERR_ARG,
              "het lk priv slot %d rejected", priv_slot);
    }

    // All-private minimal 1-point LK succeeds on GPU & AUTO (no CPU shortcut!)
    {
        id<MTLBuffer> p0 = mk_priv_from(dev, q, img0, sizeof img0);
        id<MTLBuffer> p1 = mk_priv_from(dev, q, img1, sizeof img1);
        id<MTLBuffer> pp0 = mk_priv_from(dev, q, pt0, sizeof pt0);
        id<MTLBuffer> pp1 = mk_priv_from(dev, q, NULL, 8u);
        id<MTLBuffer> pst = mk_priv_from(dev, q, NULL, 4u);
        id<MTLBuffer> per = mk_priv_from(dev, q, NULL, 4u);
        CHECK(bm_gpu_vision_lk_track_f32(
                  ctx_gpu, &lkd, (__bridge void *)p0, (__bridge void *)p1,
                  (__bridge void *)pp0, NULL, (__bridge void *)pp1,
                  (__bridge void *)pst, (__bridge void *)per, NULL, NULL) ==
                  BM_OK,
              "gpu all-priv minimal lk");
        CHECK(bm_gpu_vision_lk_track_f32(
                  ctx_auto, &lkd, (__bridge void *)p0, (__bridge void *)p1,
                  (__bridge void *)pp0, NULL, (__bridge void *)pp1,
                  (__bridge void *)pst, (__bridge void *)per, NULL, NULL) ==
                  BM_OK,
              "auto all-priv minimal lk");
        float got_p1[2], cpu_p1[2];
        uint32_t got_st = 0u, cpu_st = 0u;
        read_priv(dev, q, pp1, got_p1, 8u);
        read_priv(dev, q, pst, &got_st, 4u);
        bm_cpu_vision_lk_track_f32(&lkd, img0, img1, pt0, NULL, cpu_p1, &cpu_st,
                                   NULL, NULL, NULL);
        CHECK(got_st == cpu_st && fabs(got_p1[0] - cpu_p1[0]) < 1e-3,
              "priv lk minimal match");
    }

    // TV-L1: single-slot rejection (4 slots) + all-private minimal GPU & AUTO
    bm_vision_flow_tvl1_desc fd = {1u, h, w, 2u, 2u, 4u, 0.25f, 0.15f, 0.3f, 0u};
    for (int ps = 0; ps < 4; ps++) {
        id<MTLBuffer> s[4];
        const void *in[4] = {img0, img1, NULL, NULL};
        for (int k = 0; k < 4; k++)
            s[k] = (k == ps) ? mk_priv_from(dev, q, in[k], 256u)
                             : mk_sh(dev, 256u, in[k]);
        CHECK(bm_gpu_vision_flow_tvl1_f32(
                  ctx_cpu, &fd, (__bridge void *)s[0], (__bridge void *)s[1],
                  (__bridge void *)s[2], (__bridge void *)s[3], NULL, NULL) ==
                  BM_ERR_ARG,
              "cpu tvl1 priv %d", ps);
        CHECK(bm_gpu_vision_flow_tvl1_f32(
                  ctx_het, &fd, (__bridge void *)s[0], (__bridge void *)s[1],
                  (__bridge void *)s[2], (__bridge void *)s[3], NULL, NULL) ==
                  BM_ERR_ARG,
              "het tvl1 priv %d", ps);
    }
    {
        id<MTLBuffer> p0 = mk_priv_from(dev, q, img0, 256u);
        id<MTLBuffer> p1 = mk_priv_from(dev, q, img1, 256u);
        id<MTLBuffer> pu = mk_priv_from(dev, q, NULL, 256u);
        id<MTLBuffer> pv = mk_priv_from(dev, q, NULL, 256u);
        CHECK(bm_gpu_vision_flow_tvl1_f32(
                  ctx_auto, &fd, (__bridge void *)p0, (__bridge void *)p1,
                  (__bridge void *)pu, (__bridge void *)pv, NULL, NULL) == BM_OK,
              "auto all-priv minimal tvl1");
    }

    // SGM: single-slot rejection (3 slots) + all-private minimal GPU & AUTO
    bm_vision_stereo_sgm_desc sd = {
        1u, h, w, 4u, BM_VISION_CENSUS_5X5, 4u, 8u, 32u, 0.0f, 1u, 0u};
    for (int ps = 0; ps < 3; ps++) {
        id<MTLBuffer> s[3];
        const void *in[3] = {img0, img1, NULL};
        for (int k = 0; k < 3; k++)
            s[k] = (k == ps) ? mk_priv_from(dev, q, in[k], 256u)
                             : mk_sh(dev, 256u, in[k]);
        CHECK(bm_gpu_vision_stereo_sgm_f32(
                  ctx_cpu, &sd, (__bridge void *)s[0], (__bridge void *)s[1],
                  (__bridge void *)s[2], NULL, NULL) == BM_ERR_ARG,
              "cpu sgm priv %d", ps);
        CHECK(bm_gpu_vision_stereo_sgm_f32(
                  ctx_het, &sd, (__bridge void *)s[0], (__bridge void *)s[1],
                  (__bridge void *)s[2], NULL, NULL) == BM_ERR_ARG,
              "het sgm priv %d", ps);
    }
    {
        id<MTLBuffer> pl = mk_priv_from(dev, q, img0, 256u);
        id<MTLBuffer> pr = mk_priv_from(dev, q, img1, 256u);
        id<MTLBuffer> pd = mk_priv_from(dev, q, NULL, 256u);
        CHECK(bm_gpu_vision_stereo_sgm_f32(ctx_auto, &sd, (__bridge void *)pl,
                                           (__bridge void *)pr,
                                           (__bridge void *)pd, NULL, NULL) ==
                  BM_OK,
              "auto all-priv minimal sgm");
    }

    // RANSAC H & F: single-slot rejection (4 slots) + all-private minimal GPU & AUTO
    uint64_t rng = 0x999111ull;
    float hp0[16], hp1[16], fp0[16], fp1[16];
    double Ht[9];
    make_homography_scene(&rng, 4u, 0.0, 0.0, hp0, hp1, NULL, Ht);
    make_epipolar_scene(&rng, 8u, 0.0, 0.0, fp0, fp1, NULL);
    bm_vision_ransac_desc rdh = {4u, 1u, 2.0f, 3u, 1e-3f, 1ull, 0u};
    bm_vision_ransac_desc rdf = {8u, 1u, 2.0f, 3u, 1e-3f, 2ull, 0u};
    for (int ps = 0; ps < 4; ps++) {
        id<MTLBuffer> sh[4], sf[4];
        size_t szh[4] = {32, 32, 36, 16}, szf[4] = {64, 64, 36, 32};
        const void *inh[4] = {hp0, hp1, NULL, NULL};
        const void *inf[4] = {fp0, fp1, NULL, NULL};
        for (int k = 0; k < 4; k++) {
            sh[k] = (k == ps) ? mk_priv_from(dev, q, inh[k], szh[k])
                              : mk_sh(dev, szh[k], inh[k]);
            sf[k] = (k == ps) ? mk_priv_from(dev, q, inf[k], szf[k])
                              : mk_sh(dev, szf[k], inf[k]);
        }
        CHECK(bm_gpu_vision_ransac_homography_f32(
                  ctx_cpu, &rdh, (__bridge void *)sh[0], (__bridge void *)sh[1],
                  (__bridge void *)sh[2], (__bridge void *)sh[3], NULL, NULL) ==
                  BM_ERR_ARG,
              "cpu H priv %d", ps);
        CHECK(bm_gpu_vision_ransac_homography_f32(
                  ctx_het, &rdh, (__bridge void *)sh[0], (__bridge void *)sh[1],
                  (__bridge void *)sh[2], (__bridge void *)sh[3], NULL, NULL) ==
                  BM_ERR_ARG,
              "het H priv %d", ps);
        CHECK(bm_gpu_vision_ransac_fundamental_f32(
                  ctx_cpu, &rdf, (__bridge void *)sf[0], (__bridge void *)sf[1],
                  (__bridge void *)sf[2], (__bridge void *)sf[3], NULL, NULL) ==
                  BM_ERR_ARG,
              "cpu F priv %d", ps);
        CHECK(bm_gpu_vision_ransac_fundamental_f32(
                  ctx_het, &rdf, (__bridge void *)sf[0], (__bridge void *)sf[1],
                  (__bridge void *)sf[2], (__bridge void *)sf[3], NULL, NULL) ==
                  BM_ERR_ARG,
              "het F priv %d", ps);
    }
    {
        id<MTLBuffer> p0 = mk_priv_from(dev, q, hp0, 32u);
        id<MTLBuffer> p1 = mk_priv_from(dev, q, hp1, 32u);
        id<MTLBuffer> pm = mk_priv_from(dev, q, NULL, 36u);
        id<MTLBuffer> pk = mk_priv_from(dev, q, NULL, 16u);
        CHECK(bm_gpu_vision_ransac_homography_f32(
                  ctx_auto, &rdh, (__bridge void *)p0, (__bridge void *)p1,
                  (__bridge void *)pm, (__bridge void *)pk, NULL, NULL) ==
                  BM_OK,
              "auto all-priv minimal H");
        id<MTLBuffer> q0 = mk_priv_from(dev, q, fp0, 64u);
        id<MTLBuffer> q1 = mk_priv_from(dev, q, fp1, 64u);
        id<MTLBuffer> qm = mk_priv_from(dev, q, NULL, 36u);
        id<MTLBuffer> qk = mk_priv_from(dev, q, NULL, 32u);
        CHECK(bm_gpu_vision_ransac_fundamental_f32(
                  ctx_auto, &rdf, (__bridge void *)q0, (__bridge void *)q1,
                  (__bridge void *)qm, (__bridge void *)qk, NULL, NULL) ==
                  BM_OK,
              "auto all-priv minimal F");
    }

    bm_gpu_vision_free(ctx_cpu);
    bm_gpu_vision_free(ctx_het);
    bm_gpu_vision_free(ctx_gpu);
    bm_gpu_vision_free(ctx_auto);
}

static void test_hw_hetero_extreme_splits_and_recal66(id<MTLDevice> dev,
                                                      id<MTLCommandQueue> q)
{
    bm_gpu_vision *ctx = NULL;
    CHECK(bm_gpu_vision_create((__bridge void *)dev, (__bridge void *)q,
                               BM_VISION_HETERO, &ctx, NULL, 0u) == BM_OK,
          "create het ctx");
    CHECK(bm_gpu_vision_set_split(ctx, -0.1f) == BM_ERR_ARG, "neg split");
    CHECK(bm_gpu_vision_set_split(ctx, 1.0f) == BM_ERR_ARG, "split==1");
    CHECK(bm_gpu_vision_set_split(ctx, NAN) == BM_ERR_ARG, "nan split");

    const float splits[2] = {0.01f, 0.99f};

    // 1. LK extreme splits (n_pts = 160 so step=32 splits cleanly for both 0.01 & 0.99)
    {
        const uint32_t w = 64u, h = 64u, n = 160u;
        const size_t hw = (size_t)w * h;
        float *i0 = (float *)malloc(hw * sizeof(float));
        float *i1 = (float *)malloc(hw * sizeof(float));
        for (uint32_t y = 0u; y < h; y++)
            for (uint32_t x = 0u; x < w; x++) {
                i0[y * w + x] = (float)synth_tex(x, y);
                i1[y * w + x] = (float)synth_tex(x - 1.1, y + 0.7);
            }
        float *p0 = (float *)malloc(2u * n * sizeof(float));
        float *cp1 = (float *)malloc(2u * n * sizeof(float));
        uint32_t *cst = (uint32_t *)malloc(n * sizeof(uint32_t));
        for (uint32_t k = 0u; k < n; k++) {
            p0[2u * k] = 10.0f + (float)(k % 16u) * 2.5f;
            p0[2u * k + 1u] = 10.0f + (float)(k / 16u) * 4.0f;
        }
        bm_vision_lk_desc d = {h, w, n, 3u, 4u, 10u, 1e-4f, 1e-4f, 0.0f, 0u};
        bm_vision_lk_info ci = {0};
        CHECK(bm_cpu_vision_lk_track_f32(&d, i0, i1, p0, NULL, cp1, cst, NULL,
                                         NULL, &ci) == BM_OK,
              "cpu lk het ref");
        id<MTLBuffer> bi0 = mk_sh(dev, hw * sizeof(float), i0);
        id<MTLBuffer> bi1 = mk_sh(dev, hw * sizeof(float), i1);
        id<MTLBuffer> bp0 = mk_sh(dev, 2u * n * sizeof(float), p0);
        id<MTLBuffer> bp1 = mk_sh(dev, 2u * n * sizeof(float), NULL);
        id<MTLBuffer> bst = mk_sh(dev, n * sizeof(uint32_t), NULL);
        for (int s = 0; s < 2; s++) {
            CHECK(bm_gpu_vision_set_split(ctx, splits[s]) == BM_OK, "set split");
            bm_vision_lk_info hi = {0};
            CHECK(bm_gpu_vision_lk_track_f32(
                      ctx, &d, (__bridge void *)bi0, (__bridge void *)bi1,
                      (__bridge void *)bp0, NULL, (__bridge void *)bp1,
                      (__bridge void *)bst, NULL, NULL, &hi) == BM_OK,
                  "het lk s=%d", s);
            CHECK(hi.n_tracked == ci.n_tracked, "het lk tracked");
            double ma = 0.0;
            double rl = rel_l2_f32_f32((const float *)bp1.contents, cp1,
                                       2u * n, &ma);
            CHECK(rl < 1e-4, "het lk split=%g rl=%g", splits[s], rl);
        }
        // 66-call adaptive recalibration with info == NULL (exercises call 64 recal!)
        CHECK(bm_gpu_vision_set_split(ctx, 0.0f) == BM_OK, "restore adaptive");
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_vision_lk_track_f32(
                      ctx, &d, (__bridge void *)bi0, (__bridge void *)bi1,
                      (__bridge void *)bp0, NULL, (__bridge void *)bp1,
                      (__bridge void *)bst, NULL, NULL, NULL) == BM_OK,
                  "het lk recal call %d", call);
        }
        double ma = 0.0;
        CHECK(rel_l2_f32_f32((const float *)bp1.contents, cp1, 2u * n, &ma) <
                  1e-4,
              "het lk post-66-recal parity");
        free(i0); free(i1); free(p0); free(cp1); free(cst);
    }

    // 2. Multi-frame TV-L1 & SGM extreme splits (B = 4)
    {
        const uint32_t B = 4u, w = 32u, h = 24u;
        const size_t bhw = (size_t)B * w * h;
        float *i0 = (float *)malloc(bhw * sizeof(float));
        float *i1 = (float *)malloc(bhw * sizeof(float));
        float *cu = (float *)malloc(bhw * sizeof(float));
        float *cv = (float *)malloc(bhw * sizeof(float));
        float *cd = (float *)malloc(bhw * sizeof(float));
        for (uint32_t b = 0u; b < B; b++)
            for (uint32_t y = 0u; y < h; y++)
                for (uint32_t x = 0u; x < w; x++) {
                    size_t idx = ((size_t)b * h + y) * w + x;
                    i0[idx] = (float)synth_stereo_tex(x + b * 3.0, y);
                    i1[idx] = (float)synth_stereo_tex(x + b * 3.0 + 3.0, y);
                }
        bm_vision_flow_tvl1_desc fd = {
            B, h, w, 2u, 2u, 4u, 0.25f, 0.15f, 0.3f, 0u};
        bm_vision_stereo_sgm_desc sd = {
            B, h, w, 16u, BM_VISION_CENSUS_5X5, 8u, 10u, 40u, 0.0f, 1u, 0u};
        CHECK(bm_cpu_vision_flow_tvl1_f32(&fd, i0, i1, cu, cv, NULL, NULL) ==
                  BM_OK,
              "cpu tvl1 batch ref");
        CHECK(bm_cpu_vision_stereo_sgm_f32(&sd, i0, i1, cd, NULL, NULL) == BM_OK,
              "cpu sgm batch ref");
        id<MTLBuffer> bi0 = mk_sh(dev, bhw * sizeof(float), i0);
        id<MTLBuffer> bi1 = mk_sh(dev, bhw * sizeof(float), i1);
        id<MTLBuffer> bfu = mk_sh(dev, bhw * sizeof(float), NULL);
        id<MTLBuffer> bfv = mk_sh(dev, bhw * sizeof(float), NULL);
        id<MTLBuffer> bdo = mk_sh(dev, bhw * sizeof(float), NULL);
        for (int s = 0; s < 2; s++) {
            CHECK(bm_gpu_vision_set_split(ctx, splits[s]) == BM_OK, "split");
            CHECK(bm_gpu_vision_flow_tvl1_f32(
                      ctx, &fd, (__bridge void *)bi0, (__bridge void *)bi1,
                      (__bridge void *)bfu, (__bridge void *)bfv, NULL, NULL) ==
                      BM_OK,
                  "het tvl1 s=%d", s);
            CHECK(bm_gpu_vision_stereo_sgm_f32(
                      ctx, &sd, (__bridge void *)bi0, (__bridge void *)bi1,
                      (__bridge void *)bdo, NULL, NULL) == BM_OK,
                  "het sgm s=%d", s);
            double ma = 0.0;
            CHECK(rel_l2_f32_f32((const float *)bfu.contents, cu, bhw, &ma) <
                      1e-4,
                  "het tvl1 u s=%d", s);
            CHECK(rel_l2_f32_f32((const float *)bdo.contents, cd, bhw, &ma) <
                      1e-4,
                  "het sgm s=%d", s);
        }
        free(i0); free(i1); free(cu); free(cv); free(cd);
    }

    // 3. RANSAC H & F extreme splits (n_hyp = 256)
    {
        uint64_t rng = 0x132777ull;
        const uint32_t n = 256u;
        float *p0 = (float *)malloc(2u * n * sizeof(float));
        float *p1 = (float *)malloc(2u * n * sizeof(float));
        double Ht[9];
        make_homography_scene(&rng, n, 0.4, 0.1, p0, p1, NULL, Ht);
        bm_vision_ransac_desc rdh = {n, 256u, 2.0f, 8u, 1e-3f, 0x42ull, 0u};
        float cH[9];
        bm_vision_ransac_info ci = {0};
        CHECK(bm_cpu_vision_ransac_homography_f32(&rdh, p0, p1, cH, NULL, NULL,
                                                  &ci) == BM_OK,
              "cpu H het ref");
        id<MTLBuffer> bp0 = mk_sh(dev, 2u * n * sizeof(float), p0);
        id<MTLBuffer> bp1 = mk_sh(dev, 2u * n * sizeof(float), p1);
        id<MTLBuffer> bmod = mk_sh(dev, 9u * sizeof(float), NULL);
        for (int s = 0; s < 2; s++) {
            CHECK(bm_gpu_vision_set_split(ctx, splits[s]) == BM_OK, "split");
            bm_vision_ransac_info hi = {0};
            CHECK(bm_gpu_vision_ransac_homography_f32(
                      ctx, &rdh, (__bridge void *)bp0, (__bridge void *)bp1,
                      (__bridge void *)bmod, NULL, NULL, &hi) == BM_OK,
                  "het H s=%d", s);
            double ma = 0.0;
            CHECK(rel_l2_f32_f32((const float *)bmod.contents, cH, 9u, &ma) <
                      1e-3,
                  "het H parity s=%d", s);
        }

        make_epipolar_scene(&rng, n, 0.4, 0.1, p0, p1, NULL);
        memcpy(bp0.contents, p0, 2u * n * sizeof(float));
        memcpy(bp1.contents, p1, 2u * n * sizeof(float));
        bm_vision_ransac_desc rdf = {n, 512u, 2.0f, 8u, 1e-3f, 0x43ull, 0u};
        float cF[9];
        CHECK(bm_cpu_vision_ransac_fundamental_f32(&rdf, p0, p1, cF, NULL, NULL,
                                                   &ci) == BM_OK,
              "cpu F het ref");
        for (int s = 0; s < 2; s++) {
            CHECK(bm_gpu_vision_set_split(ctx, splits[s]) == BM_OK, "split");
            bm_vision_ransac_info hi = {0};
            CHECK(bm_gpu_vision_ransac_fundamental_f32(
                      ctx, &rdf, (__bridge void *)bp0, (__bridge void *)bp1,
                      (__bridge void *)bmod, NULL, NULL, &hi) == BM_OK,
                  "het F s=%d", s);
            CHECK(hi.n_inliers >= ci.n_inliers - 2u, "het F inl s=%d", s);
        }
        free(p0); free(p1);
    }

    bm_gpu_vision_free(ctx);
}

static id<MTLBuffer> mk_canary_buf(id<MTLDevice> dev, size_t off, size_t len)
{
    size_t tot = off + len + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:tot
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, tot);
    return b;
}

static int check_canary_buf(id<MTLBuffer> b, size_t off, size_t len)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5) return 0;
    }
    for (size_t i = off + len; i < off + len + 64u; i++) {
        if (p[i] != 0xA5) return 0;
    }
    return 1;
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_vision *ctx = NULL;
    CHECK(bm_gpu_vision_create((__bridge void *)dev, (__bridge void *)q,
                               BM_VISION_GPU, &ctx, NULL, 0u) == BM_OK,
          "create encode ctx");

    const size_t off4 = 4u;
    const uint32_t w = 32u, h = 24u, n_pts = 16u, n_corr = 64u;
    const size_t hw = (size_t)w * h;
    float i0[32 * 24], i1[32 * 24], pts0[32];
    for (uint32_t y = 0u; y < h; y++)
        for (uint32_t x = 0u; x < w; x++) {
            i0[y * w + x] = (float)synth_stereo_tex(x, y);
            i1[y * w + x] = (float)synth_stereo_tex(x + 2.0, y);
        }
    for (uint32_t k = 0u; k < n_pts; k++) {
        pts0[2u * k] = 8.0f + (float)(k % 4u) * 4.5f;
        pts0[2u * k + 1u] = 6.0f + (float)(k / 4u) * 3.5f;
    }
    uint64_t rng = 0x132E4C0ull;
    float hp0[128], hp1[128], fp0[128], fp1[128];
    double Ht[9];
    make_homography_scene(&rng, n_corr, 0.25, 0.1, hp0, hp1, NULL, Ht);
    make_epipolar_scene(&rng, n_corr, 0.25, 0.1, fp0, fp1, NULL);

    // Input buffers placed at off4 = 4u too!
    id<MTLBuffer> bi0 = mk_canary_buf(dev, off4, hw * 4u);
    id<MTLBuffer> bi1 = mk_canary_buf(dev, off4, hw * 4u);
    id<MTLBuffer> bp0 = mk_canary_buf(dev, off4, n_pts * 8u);
    id<MTLBuffer> bhp0 = mk_canary_buf(dev, off4, n_corr * 8u);
    id<MTLBuffer> bhp1 = mk_canary_buf(dev, off4, n_corr * 8u);
    id<MTLBuffer> bfp0 = mk_canary_buf(dev, off4, n_corr * 8u);
    id<MTLBuffer> bfp1 = mk_canary_buf(dev, off4, n_corr * 8u);
    memcpy((uint8_t *)bi0.contents + off4, i0, hw * 4u);
    memcpy((uint8_t *)bi1.contents + off4, i1, hw * 4u);
    memcpy((uint8_t *)bp0.contents + off4, pts0, n_pts * 8u);
    memcpy((uint8_t *)bhp0.contents + off4, hp0, n_corr * 8u);
    memcpy((uint8_t *)bhp1.contents + off4, hp1, n_corr * 8u);
    memcpy((uint8_t *)bfp0.contents + off4, fp0, n_corr * 8u);
    memcpy((uint8_t *)bfp1.contents + off4, fp1, n_corr * 8u);

    // Output & summary buffers with 0xA5 canaries at off4 = 4u
    id<MTLBuffer> b_lk_p1 = mk_canary_buf(dev, off4, n_pts * 8u);
    id<MTLBuffer> b_lk_st = mk_canary_buf(dev, off4, n_pts * 4u);
    id<MTLBuffer> b_lk_er = mk_canary_buf(dev, off4, n_pts * 4u);
    id<MTLBuffer> b_lk_sm = mk_canary_buf(dev, off4, 16u);

    id<MTLBuffer> b_fl_u = mk_canary_buf(dev, off4, hw * 4u);
    id<MTLBuffer> b_fl_v = mk_canary_buf(dev, off4, hw * 4u);
    id<MTLBuffer> b_fl_sm = mk_canary_buf(dev, off4, 16u);

    id<MTLBuffer> b_sgm_d = mk_canary_buf(dev, off4, hw * 4u);
    id<MTLBuffer> b_sgm_sm = mk_canary_buf(dev, off4, 16u);

    id<MTLBuffer> b_h_m = mk_canary_buf(dev, off4, 36u);
    id<MTLBuffer> b_h_mk = mk_canary_buf(dev, off4, n_corr * 4u);
    id<MTLBuffer> b_h_sm = mk_canary_buf(dev, off4, 16u);

    id<MTLBuffer> b_f_m = mk_canary_buf(dev, off4, 36u);
    id<MTLBuffer> b_f_mk = mk_canary_buf(dev, off4, n_corr * 4u);
    id<MTLBuffer> b_f_sm = mk_canary_buf(dev, off4, 16u);

    bm_vision_lk_desc lkd = {h, w, n_pts, 2u, 3u, 8u, 1e-4f, 1e-4f, 0.0f, 0u};
    bm_vision_flow_tvl1_desc fd = {1u, h, w, 2u, 2u, 5u, 0.25f, 0.15f, 0.3f, 0u};
    bm_vision_stereo_sgm_desc sd = {
        1u, h, w, 16u, BM_VISION_CENSUS_5X5, 8u, 10u, 40u, 0.0f, 1u, 0u};
    bm_vision_ransac_desc rdh = {n_corr, 64u, 2.0f, 6u, 1e-3f, 11ull, 0u};
    bm_vision_ransac_desc rdf = {n_corr, 128u, 2.0f, 6u, 1e-3f, 22ull, 0u};

    // Chain ALL 5 operations into ONE single MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_vision_lk_track_f32_encode(
              ctx, (__bridge void *)cb, &lkd, (__bridge void *)bi0, off4,
              (__bridge void *)bi1, off4, (__bridge void *)bp0, off4, NULL, 0u,
              (__bridge void *)b_lk_p1, off4, (__bridge void *)b_lk_st, off4,
              (__bridge void *)b_lk_er, off4, (__bridge void *)b_lk_sm, off4,
              NULL) == BM_OK,
          "encode lk");
    CHECK(bm_gpu_vision_flow_tvl1_f32_encode(
              ctx, (__bridge void *)cb, &fd, (__bridge void *)bi0, off4,
              (__bridge void *)bi1, off4, (__bridge void *)b_fl_u, off4,
              (__bridge void *)b_fl_v, off4, (__bridge void *)b_fl_sm, off4,
              NULL) == BM_OK,
          "encode tvl1");
    CHECK(bm_gpu_vision_stereo_sgm_f32_encode(
              ctx, (__bridge void *)cb, &sd, (__bridge void *)bi0, off4,
              (__bridge void *)bi1, off4, (__bridge void *)b_sgm_d, off4,
              (__bridge void *)b_sgm_sm, off4, NULL) == BM_OK,
          "encode sgm");
    CHECK(bm_gpu_vision_ransac_homography_f32_encode(
              ctx, (__bridge void *)cb, &rdh, (__bridge void *)bhp0, off4,
              (__bridge void *)bhp1, off4, (__bridge void *)b_h_m, off4,
              (__bridge void *)b_h_mk, off4, (__bridge void *)b_h_sm, off4,
              NULL) == BM_OK,
          "encode ransac H");
    CHECK(bm_gpu_vision_ransac_fundamental_f32_encode(
              ctx, (__bridge void *)cb, &rdf, (__bridge void *)bfp0, off4,
              (__bridge void *)bfp1, off4, (__bridge void *)b_f_m, off4,
              (__bridge void *)b_f_mk, off4, (__bridge void *)b_f_sm, off4,
              NULL) == BM_OK,
          "encode ransac F");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chained CB failed");

    // Verify all 15 canary buffers untouched!
    CHECK(check_canary_buf(b_lk_p1, off4, n_pts * 8u), "canary lk_p1");
    CHECK(check_canary_buf(b_lk_st, off4, n_pts * 4u), "canary lk_st");
    CHECK(check_canary_buf(b_lk_er, off4, n_pts * 4u), "canary lk_er");
    CHECK(check_canary_buf(b_lk_sm, off4, 16u), "canary lk_sm");
    CHECK(check_canary_buf(b_fl_u, off4, hw * 4u), "canary fl_u");
    CHECK(check_canary_buf(b_fl_v, off4, hw * 4u), "canary fl_v");
    CHECK(check_canary_buf(b_fl_sm, off4, 16u), "canary fl_sm");
    CHECK(check_canary_buf(b_sgm_d, off4, hw * 4u), "canary sgm_d");
    CHECK(check_canary_buf(b_sgm_sm, off4, 16u), "canary sgm_sm");
    CHECK(check_canary_buf(b_h_m, off4, 36u), "canary h_m");
    CHECK(check_canary_buf(b_h_mk, off4, n_corr * 4u), "canary h_mk");
    CHECK(check_canary_buf(b_h_sm, off4, 16u), "canary h_sm");
    CHECK(check_canary_buf(b_f_m, off4, 36u), "canary f_m");
    CHECK(check_canary_buf(b_f_mk, off4, n_corr * 4u), "canary f_mk");
    CHECK(check_canary_buf(b_f_sm, off4, 16u), "canary f_sm");

    // Verify all 5 summary[3] == 0.0f
    float sm[4];
    id<MTLBuffer> sms[5] = {b_lk_sm, b_fl_sm, b_sgm_sm, b_h_sm, b_f_sm};
    for (int k = 0; k < 5; k++) {
        memcpy(sm, (uint8_t *)sms[k].contents + off4, 16u);
        CHECK(sm[3] == 0.0f, "encode summary %d err=%g", k, sm[3]);
    }

    // Negative summary codes: NaN input -> summary[3]==1.0f; degenerate RANSAC -> summary[3]==2.0f
    float nan_p[128];
    memcpy(nan_p, hp0, sizeof nan_p);
    nan_p[5] = NAN;
    id<MTLBuffer> bnan = mk_sh(dev, sizeof nan_p, nan_p);
    float deg_p[128];
    for (int k = 0; k < 128; k++) deg_p[k] = 5.0f;
    id<MTLBuffer> bdeg = mk_sh(dev, sizeof deg_p, deg_p);
    id<MTLBuffer> sm_nf = mk_sh(dev, 16u, NULL);
    id<MTLBuffer> sm_rg = mk_sh(dev, 16u, NULL);
    id<MTLBuffer> bm_tmp1 = mk_sh(dev, 36u, NULL);
    id<MTLBuffer> bm_tmp2 = mk_sh(dev, 36u, NULL);
    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK(bm_gpu_vision_ransac_homography_f32_encode(
              ctx, (__bridge void *)cb2, &rdh, (__bridge void *)bnan, 0u,
              (__bridge void *)bhp1, off4, (__bridge void *)bm_tmp1, 0u, NULL,
              0u, (__bridge void *)sm_nf, 0u, NULL) == BM_OK,
          "encode nan H");
    CHECK(bm_gpu_vision_ransac_homography_f32_encode(
              ctx, (__bridge void *)cb2, &rdh, (__bridge void *)bdeg, 0u,
              (__bridge void *)bdeg, 0u, (__bridge void *)bm_tmp2, 0u, NULL, 0u,
              (__bridge void *)sm_rg, 0u, NULL) == BM_OK,
          "encode deg H");
    [cb2 commit];
    [cb2 waitUntilCompleted];
    CHECK(((const float *)sm_nf.contents)[3] == 1.0f, "nan summary != 1.0f");
    CHECK(((const float *)sm_rg.contents)[3] == 2.0f, "deg summary != 2.0f");

    bm_gpu_vision_free(ctx);
}

typedef struct gpu_tsan_arg {
    bm_gpu_vision *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    int tid;
    int err;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *varg)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)varg;
    @autoreleasepool {
        uint64_t rng = 0x777000ull + (uint64_t)a->tid * 313ull;
        const uint32_t w = 32u, h = 24u, n_pts = 64u, n_corr = 64u;
        const size_t hw = (size_t)w * h;
        float i0[32 * 24], i1[32 * 24], p0[128], hp0[128], hp1[128];
        for (uint32_t y = 0u; y < h; y++)
            for (uint32_t x = 0u; x < w; x++) {
                i0[y * w + x] = (float)synth_stereo_tex(x, y);
                i1[y * w + x] = (float)synth_stereo_tex(x + 2.0, y);
            }
        for (uint32_t k = 0u; k < n_pts; k++) {
            p0[2u * k] = 6.0f + (float)(k % 8u) * 2.5f;
            p0[2u * k + 1u] = 4.0f + (float)(k / 8u) * 2.0f;
        }
        double Ht[9];
        make_homography_scene(&rng, n_corr, 0.25, 0.1, hp0, hp1, NULL, Ht);

        id<MTLBuffer> bi0 = mk_sh(a->dev, hw * 4u, i0);
        id<MTLBuffer> bi1 = mk_sh(a->dev, hw * 4u, i1);
        id<MTLBuffer> bp0 = mk_sh(a->dev, n_pts * 8u, p0);
        id<MTLBuffer> bp1 = mk_sh(a->dev, n_pts * 8u, NULL);
        id<MTLBuffer> bst = mk_sh(a->dev, n_pts * 4u, NULL);
        id<MTLBuffer> bfu = mk_sh(a->dev, hw * 4u, NULL);
        id<MTLBuffer> bfv = mk_sh(a->dev, hw * 4u, NULL);
        id<MTLBuffer> bdo = mk_sh(a->dev, hw * 4u, NULL);
        id<MTLBuffer> bhp0 = mk_sh(a->dev, n_corr * 8u, hp0);
        id<MTLBuffer> bhp1 = mk_sh(a->dev, n_corr * 8u, hp1);
        id<MTLBuffer> bhm = mk_sh(a->dev, 36u, NULL);

        bm_vision_lk_desc lkd = {h, w, n_pts, 2u, 3u, 6u, 1e-3f, 1e-4f, 0.0f, 0u};
        bm_vision_flow_tvl1_desc fd = {
            1u, h, w, 2u, 2u, 4u, 0.25f, 0.15f, 0.3f, 0u};
        bm_vision_stereo_sgm_desc sd = {
            1u, h, w, 16u, BM_VISION_CENSUS_5X5, 4u, 8u, 32u, 0.0f, 1u, 0u};
        bm_vision_ransac_desc rdh = {
            n_corr, 64u, 2.0f, 4u, 1e-3f, 10ull + a->tid, 0u};

        for (int it = 0; it < 2; it++) {
            if (bm_gpu_vision_lk_track_f32(
                    a->ctx, &lkd, (__bridge void *)bi0, (__bridge void *)bi1,
                    (__bridge void *)bp0, NULL, (__bridge void *)bp1,
                    (__bridge void *)bst, NULL, NULL, NULL) != BM_OK ||
                bm_gpu_vision_flow_tvl1_f32(
                    a->ctx, &fd, (__bridge void *)bi0, (__bridge void *)bi1,
                    (__bridge void *)bfu, (__bridge void *)bfv, NULL, NULL) !=
                    BM_OK ||
                bm_gpu_vision_stereo_sgm_f32(
                    a->ctx, &sd, (__bridge void *)bi0, (__bridge void *)bi1,
                    (__bridge void *)bdo, NULL, NULL) != BM_OK ||
                bm_gpu_vision_ransac_homography_f32(
                    a->ctx, &rdh, (__bridge void *)bhp0, (__bridge void *)bhp1,
                    (__bridge void *)bhm, NULL, NULL, NULL) != BM_OK) {
                a->err = 1;
                return NULL;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_vision_stereo_sgm_f32_encode(
                    a->ctx, (__bridge void *)cb, &sd, (__bridge void *)bi0, 0u,
                    (__bridge void *)bi1, 0u, (__bridge void *)bdo, 0u, NULL,
                    0u, NULL) != BM_OK) {
                a->err = 1;
                return NULL;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                a->err = 1;
                return NULL;
            }
        }
    }
    return NULL;
}

static void test_hw_gpu_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_vision *ctx = NULL;
    CHECK(bm_gpu_vision_create((__bridge void *)dev, (__bridge void *)q,
                               BM_VISION_HETERO, &ctx, NULL, 0u) == BM_OK,
          "create tsan het ctx");
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].ctx = ctx;
        args[i].dev = dev;
        args[i].q = q;
        args[i].tid = i;
        args[i].err = 0;
        pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].err == 0, "gpu tsan worker %d failed", i);
    }
    bm_gpu_vision_free(ctx);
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
            if (q == nil) return 1;
            test_hw_gpu_parity_all_pillars(dev, q);
            test_hw_private_buffer_matrix(dev, q);
            test_hw_hetero_extreme_splits_and_recal66(dev, q);
            test_hw_single_cb_encode_canaries(dev, q);
            test_hw_gpu_tsan_stress(dev, q);
            if (g_fail == 0) printf("test_vision hw: PASS\n");
            return g_fail == 0 ? 0 : 1;
        }
        test_validators_and_guards();
        test_cpu_lk_accuracy_and_parity();
        test_cpu_tvl1_accuracy_and_parity();
        test_cpu_sgm_accuracy_and_parity();
        test_cpu_ransac_geometry_and_outliers();
        test_cpu_tsan_stress();
        if (g_fail == 0) printf("test_vision cpu: PASS\n");
        return g_fail == 0 ? 0 : 1;
    }
}
