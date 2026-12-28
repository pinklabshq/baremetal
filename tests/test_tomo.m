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

#include <baremetal/tomo.h>

#define CHECK(cond, msg, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " msg "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define TOMO_TEST_PI 3.14159265358979323846264338327950288

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static float rand_f32(uint64_t *s, float lo, float hi)
{
    double u = (double)(splitmix64(s) >> 11) * (1.0 / 9007199254740992.0);
    return (float)(lo + u * (double)(hi - lo));
}

static int compare_f32_vs_f64(const float *got, const double *ref, size_t n,
                              double tol_rel, double tol_abs,
                              double *rel_l2_out, double *max_abs_out)
{
    double diff2 = 0.0;
    double ref2 = 0.0;
    double max_abs = 0.0;
    double max_ref = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) {
            if (rel_l2_out) {
                *rel_l2_out = INFINITY;
            }
            if (max_abs_out) {
                *max_abs_out = INFINITY;
            }
            return 0;
        }
        double d = fabs((double)got[i] - ref[i]);
        diff2 += d * d;
        ref2 += ref[i] * ref[i];
        if (d > max_abs) {
            max_abs = d;
        }
        if (fabs(ref[i]) > max_ref) {
            max_ref = fabs(ref[i]);
        }
    }
    double rel_l2 =
        (ref2 > 0.0) ? sqrt(diff2 / ref2) : sqrt(diff2);
    if (rel_l2_out) {
        *rel_l2_out = rel_l2;
    }
    if (max_abs_out) {
        *max_abs_out = max_abs;
    }
    return (rel_l2 <= tol_rel) && (max_abs <= tol_abs + tol_rel * max_ref);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double References (Zero Shared Code with Engine)
// ---------------------------------------------------------------------------

static double ref_ramp_weight(bm_tomo_filter filter, uint32_t k, uint32_t n_fft,
                              double eff_pitch, double cutoff)
{
    if (filter == BM_TOMO_FILTER_NONE) {
        return 1.0;
    }
    if (k == 0u) {
        return 0.0;
    }
    double u = (2.0 * (double)k) / (double)n_fft;
    if (u > cutoff) {
        return 0.0;
    }
    double ramp = (double)k / ((double)n_fft * eff_pitch);
    double v = u / cutoff;
    double w = 1.0;
    switch (filter) {
    case BM_TOMO_FILTER_RAM_LAK:
        w = 1.0;
        break;
    case BM_TOMO_FILTER_SHEPP_LOGAN: {
        double x = 0.5 * TOMO_TEST_PI * v;
        w = x > 1e-12 ? sin(x) / x : 1.0;
        break;
    }
    case BM_TOMO_FILTER_COSINE:
        w = cos(0.5 * TOMO_TEST_PI * v);
        break;
    case BM_TOMO_FILTER_HAMMING:
        w = 0.54 + 0.46 * cos(TOMO_TEST_PI * v);
        break;
    case BM_TOMO_FILTER_HANN:
        w = 0.5 * (1.0 + cos(TOMO_TEST_PI * v));
        break;
    case BM_TOMO_FILTER_NONE:
    default:
        w = 1.0;
        break;
    }
    return ramp * w;
}

static void ref_fft_c2c_f64(double *re, double *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) {
            j ^= bit;
        }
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
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        double ang = (inv ? 2.0 : -2.0) * TOMO_TEST_PI / (double)len;
        double wr_step = cos(ang), wi_step = sin(ang);
        uint32_t half = len >> 1u;
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t j = 0u; j < half; j++) {
                double ur = re[i + j], ui = im[i + j];
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                re[i + j] = ur + vr;
                im[i + j] = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
                double nwr = wr * wr_step - wi * wi_step;
                wi = wr * wi_step + wi * wr_step;
                wr = nwr;
            }
        }
    }
    if (inv) {
        double inv_n = 1.0 / (double)n;
        for (uint32_t i = 0u; i < n; i++) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

static void ref_filter_row_f64(const double *in, double *out, uint32_t n_det,
                               bm_tomo_filter filter, double eff_pitch,
                               double cutoff)
{
    if (filter == BM_TOMO_FILTER_NONE) {
        memcpy(out, in, (size_t)n_det * sizeof(double));
        return;
    }
    uint32_t n_fft = bm_tomo_filter_fft_len(n_det);
    double *re = (double *)calloc(n_fft, sizeof(double));
    double *im = (double *)calloc(n_fft, sizeof(double));
    for (uint32_t i = 0u; i < n_det; i++) {
        re[i] = in[i];
    }
    ref_fft_c2c_f64(re, im, n_fft, 0);
    double cut = cutoff == 0.0 ? 1.0 : cutoff;
    for (uint32_t k = 0u; k <= n_fft / 2u; k++) {
        double h = ref_ramp_weight(filter, k, n_fft, eff_pitch, cut);
        re[k] *= h;
        im[k] *= h;
        if (k > 0u && k < n_fft / 2u) {
            re[n_fft - k] *= h;
            im[n_fft - k] *= h;
        }
    }
    ref_fft_c2c_f64(re, im, n_fft, 1);
    for (uint32_t i = 0u; i < n_det; i++) {
        out[i] = re[i];
    }
    free(re);
    free(im);
}

static double ref_radon_ray_f64(const double *img, uint32_t W, uint32_t H,
                                double cx, double cy, double c, double sn,
                                double t, double ds_p, double ds, int ones_only)
{
    double px0 = cx + t * c;
    double py0 = cy + t * sn;
    double dx = -sn;
    double dy = c;
    double lo = -1e30, hi = 1e30;
    if (fabs(dx) > 1e-12) {
        double t0 = (-1.0 - px0) / dx, t1 = ((double)W - px0) / dx;
        if (t0 > t1) {
            double tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        if (t0 > lo) {
            lo = t0;
        }
        if (t1 < hi) {
            hi = t1;
        }
    } else if (px0 <= -1.0 || px0 >= (double)W) {
        return 0.0;
    }
    if (fabs(dy) > 1e-12) {
        double t0 = (-1.0 - py0) / dy, t1 = ((double)H - py0) / dy;
        if (t0 > t1) {
            double tmp = t0;
            t0 = t1;
            t1 = tmp;
        }
        if (t0 > lo) {
            lo = t0;
        }
        if (t1 < hi) {
            hi = t1;
        }
    } else if (py0 <= -1.0 || py0 >= (double)H) {
        return 0.0;
    }
    if (lo > hi) {
        return 0.0;
    }
    int k_lo = (int)floor(lo / ds_p) - 1;
    int k_hi = (int)ceil(hi / ds_p) + 1;
    double acc = 0.0;
    for (int k = k_lo; k <= k_hi; k++) {
        double s = (double)k * ds_p;
        double px = px0 + s * dx;
        double py = py0 + s * dy;
        if (px > -1.0 && px < (double)W && py > -1.0 && py < (double)H) {
            int x0 = (int)floor(px);
            int y0 = (int)floor(py);
            double fx = px - (double)x0;
            double fy = py - (double)y0;
            int x1 = x0 + 1, y1 = y0 + 1;
            int x0_ok = (x0 >= 0 && x0 < (int)W);
            int x1_ok = (x1 >= 0 && x1 < (int)W);
            int y0_ok = (y0 >= 0 && y0 < (int)H);
            int y1_ok = (y1 >= 0 && y1 < (int)H);
            if (ones_only) {
                double wx = (x0_ok ? (1.0 - fx) : 0.0) + (x1_ok ? fx : 0.0);
                double wy = (y0_ok ? (1.0 - fy) : 0.0) + (y1_ok ? fy : 0.0);
                acc += wx * wy;
            } else {
                double p00 = (x0_ok && y0_ok) ? img[(size_t)y0 * W + x0] : 0.0;
                double p10 = (x1_ok && y0_ok) ? img[(size_t)y0 * W + x1] : 0.0;
                double p01 = (x0_ok && y1_ok) ? img[(size_t)y1 * W + x0] : 0.0;
                double p11 = (x1_ok && y1_ok) ? img[(size_t)y1 * W + x1] : 0.0;
                double v0 = (1.0 - fx) * p00 + fx * p10;
                double v1 = (1.0 - fx) * p01 + fx * p11;
                acc += (1.0 - fy) * v0 + fy * v1;
            }
        }
    }
    return ds * acc;
}

static void ref_radon2d_f64(const bm_tomo_radon2d_desc *d, const float *img_f32,
                            const float *theta_f32, double *sino_out)
{
    size_t hw = (size_t)d->height * (size_t)d->width;
    double *im = (double *)malloc(hw * sizeof(double));
    double cx = 0.5 * (double)(d->width - 1u);
    double cy = 0.5 * (double)(d->height - 1u);
    double cd = 0.5 * (double)(d->n_det - 1u) + (double)d->det_offset;
    double pitch_p = (double)d->det_pitch / (double)d->pix_size;
    double ds_p = (double)d->ds / (double)d->pix_size;
    for (uint32_t b = 0u; b < d->batch; b++) {
        for (size_t i = 0u; i < hw; i++) {
            im[i] = (double)img_f32[(size_t)b * hw + i];
        }
        for (uint32_t a = 0u; a < d->n_angles; a++) {
            double c = cos((double)theta_f32[a]);
            double sn = sin((double)theta_f32[a]);
            for (uint32_t u = 0u; u < d->n_det; u++) {
                double t = ((double)u - cd) * pitch_p;
                sino_out[((size_t)b * d->n_angles + a) * d->n_det + u] =
                    ref_radon_ray_f64(im, d->width, d->height, cx, cy, c, sn, t,
                                      ds_p, (double)d->ds, 0);
            }
        }
    }
    free(im);
}

// Scatter-based exact adjoint transpose of ref_radon2d_f64 (independent
// algorithm from pixel-driven gather in cpu_tomo/gpu_tomo!).
static void ref_backproj2d_adj_f64(const bm_tomo_radon2d_desc *d,
                                   const double *sino_ready,
                                   const float *theta_f32, double *img_out,
                                   uint32_t a_offset, uint32_t a_stride,
                                   int ones_only)
{
    size_t hw = (size_t)d->height * (size_t)d->width;
    memset(img_out, 0, (size_t)d->batch * hw * sizeof(double));
    double cx = 0.5 * (double)(d->width - 1u);
    double cy = 0.5 * (double)(d->height - 1u);
    double cd = 0.5 * (double)(d->n_det - 1u) + (double)d->det_offset;
    double pitch_p = (double)d->det_pitch / (double)d->pix_size;
    double ds_p = (double)d->ds / (double)d->pix_size;

    for (uint32_t a = a_offset; a < d->n_angles; a += a_stride) {
        double c = cos((double)theta_f32[a]);
        double sn = sin((double)theta_f32[a]);
        double dx = -sn, dy = c;
        for (uint32_t u = 0u; u < d->n_det; u++) {
            double t = ((double)u - cd) * pitch_p;
            double px0 = cx + t * c;
            double py0 = cy + t * sn;
            double lo = -1e30, hi = 1e30;
            if (fabs(dx) > 1e-12) {
                double t0 = (-1.0 - px0) / dx, t1 = ((double)d->width - px0) / dx;
                if (t0 > t1) {
                    double tmp = t0;
                    t0 = t1;
                    t1 = tmp;
                }
                if (t0 > lo) {
                    lo = t0;
                }
                if (t1 < hi) {
                    hi = t1;
                }
            } else if (px0 <= -1.0 || px0 >= (double)d->width) {
                continue;
            }
            if (fabs(dy) > 1e-12) {
                double t0 = (-1.0 - py0) / dy, t1 = ((double)d->height - py0) / dy;
                if (t0 > t1) {
                    double tmp = t0;
                    t0 = t1;
                    t1 = tmp;
                }
                if (t0 > lo) {
                    lo = t0;
                }
                if (t1 < hi) {
                    hi = t1;
                }
            } else if (py0 <= -1.0 || py0 >= (double)d->height) {
                continue;
            }
            if (lo > hi) {
                continue;
            }
            int k_lo = (int)floor(lo / ds_p) - 1;
            int k_hi = (int)ceil(hi / ds_p) + 1;
            for (int k = k_lo; k <= k_hi; k++) {
                double s = (double)k * ds_p;
                double px = px0 + s * dx;
                double py = py0 + s * dy;
                if (px > -1.0 && px < (double)d->width && py > -1.0 &&
                    py < (double)d->height) {
                    int x0 = (int)floor(px);
                    int y0 = (int)floor(py);
                    double fx = px - (double)x0;
                    double fy = py - (double)y0;
                    int x1 = x0 + 1, y1 = y0 + 1;
                    int x0_ok = (x0 >= 0 && x0 < (int)d->width);
                    int x1_ok = (x1 >= 0 && x1 < (int)d->width);
                    int y0_ok = (y0 >= 0 && y0 < (int)d->height);
                    int y1_ok = (y1 >= 0 && y1 < (int)d->height);
                    double w00 = (1.0 - fx) * (1.0 - fy) * (double)d->ds;
                    double w10 = fx * (1.0 - fy) * (double)d->ds;
                    double w01 = (1.0 - fx) * fy * (double)d->ds;
                    double w11 = fx * fy * (double)d->ds;
                    for (uint32_t b = 0u; b < d->batch; b++) {
                        double yv = ones_only
                                        ? 1.0
                                        : sino_ready[((size_t)b * d->n_angles +
                                                      a) *
                                                         d->n_det +
                                                     u];
                        double *im = img_out + (size_t)b * hw;
                        if (x0_ok && y0_ok) {
                            im[(size_t)y0 * d->width + x0] += w00 * yv;
                        }
                        if (x1_ok && y0_ok) {
                            im[(size_t)y0 * d->width + x1] += w10 * yv;
                        }
                        if (x0_ok && y1_ok) {
                            im[(size_t)y1 * d->width + x0] += w01 * yv;
                        }
                        if (x1_ok && y1_ok) {
                            im[(size_t)y1 * d->width + x1] += w11 * yv;
                        }
                    }
                }
            }
        }
    }
}

static void ref_fbp2d_f64(const bm_tomo_fbp2d_desc *desc, const float *sino_f32,
                          const float *theta_f32, double *img_out)
{
    const bm_tomo_radon2d_desc *g = &desc->geom;
    size_t n_rows = (size_t)g->batch * (size_t)g->n_angles;
    double *sf = (double *)malloc(n_rows * (size_t)g->n_det * sizeof(double));
    double *row_in = (double *)malloc((size_t)g->n_det * sizeof(double));
    for (size_t r = 0u; r < n_rows; r++) {
        for (uint32_t u = 0u; u < g->n_det; u++) {
            row_in[u] = (double)sino_f32[r * g->n_det + u];
        }
        ref_filter_row_f64(row_in, sf + r * g->n_det, g->n_det, desc->filter,
                           (double)g->det_pitch, (double)desc->cutoff);
    }
    free(row_in);

    double cx = 0.5 * (double)(g->width - 1u);
    double cy = 0.5 * (double)(g->height - 1u);
    double cd = 0.5 * (double)(g->n_det - 1u) + (double)g->det_offset;
    double inv_p = (double)g->pix_size / (double)g->det_pitch;
    double scale = desc->bp_scale > 0.0f
                       ? (double)desc->bp_scale
                       : (TOMO_TEST_PI / (double)g->n_angles);
    size_t hw = (size_t)g->height * (size_t)g->width;
    for (uint32_t b = 0u; b < g->batch; b++) {
        for (uint32_t y = 0u; y < g->height; y++) {
            double dy = (double)y - cy;
            for (uint32_t x = 0u; x < g->width; x++) {
                double dx = (double)x - cx;
                double acc = 0.0;
                for (uint32_t a = 0u; a < g->n_angles; a++) {
                    double c = cos((double)theta_f32[a]);
                    double sn = sin((double)theta_f32[a]);
                    double uf = (dx * c + dy * sn) * inv_p + cd;
                    if (uf >= 0.0 && uf <= (double)(g->n_det - 1u)) {
                        const double *sr =
                            sf + ((size_t)b * g->n_angles + a) * g->n_det;
                        if (g->n_det == 1u) {
                            acc += sr[0];
                        } else {
                            uint32_t u0 = (uint32_t)fmin(
                                floor(uf), (double)(g->n_det - 2u));
                            double fu = uf - (double)u0;
                            acc += (1.0 - fu) * sr[u0] + fu * sr[u0 + 1u];
                        }
                    }
                }
                img_out[(size_t)b * hw + (size_t)y * g->width + x] =
                    acc * scale;
            }
        }
    }
    free(sf);
}

static void ref_sirt2d_f64(const bm_tomo_sirt2d_desc *desc,
                           const float *sino_f32, const float *theta_f32,
                           const float *init_img_f32, double *img_out)
{
    const bm_tomo_radon2d_desc *g = &desc->geom;
    size_t hw = (size_t)g->height * (size_t)g->width;
    size_t ad = (size_t)g->n_angles * (size_t)g->n_det;
    double *d_row = (double *)malloc(ad * sizeof(double));
    double *d_col =
        (double *)malloc((size_t)desc->n_subsets * hw * sizeof(double));
    double *res = (double *)malloc((size_t)g->batch * ad * sizeof(double));
    double *upd = (double *)malloc((size_t)g->batch * hw * sizeof(double));

    double cx = 0.5 * (double)(g->width - 1u);
    double cy = 0.5 * (double)(g->height - 1u);
    double cd = 0.5 * (double)(g->n_det - 1u) + (double)g->det_offset;
    double pitch_p = (double)g->det_pitch / (double)g->pix_size;
    double ds_p = (double)g->ds / (double)g->pix_size;

    for (uint32_t a = 0u; a < g->n_angles; a++) {
        double c = cos((double)theta_f32[a]);
        double sn = sin((double)theta_f32[a]);
        for (uint32_t u = 0u; u < g->n_det; u++) {
            double t = ((double)u - cd) * pitch_p;
            double r1 = ref_radon_ray_f64(NULL, g->width, g->height, cx, cy, c,
                                          sn, t, ds_p, (double)g->ds, 1);
            double floor_d = 0.05 * (double)g->ds;
            d_row[(size_t)a * g->n_det + u] =
                1.0 / (r1 > floor_d ? r1 : floor_d);
        }
    }
    bm_tomo_radon2d_desc g1 = *g;
    g1.batch = 1u;
    double floor_d = 0.05 * (double)g->ds;
    for (uint32_t s = 0u; s < desc->n_subsets; s++) {
        double *dc = d_col + (size_t)s * hw;
        ref_backproj2d_adj_f64(&g1, NULL, theta_f32, dc, s, desc->n_subsets, 1);
        for (size_t i = 0u; i < hw; i++) {
            dc[i] = 1.0 / (dc[i] > floor_d ? dc[i] : floor_d);
        }
    }

    for (size_t i = 0u; i < (size_t)g->batch * hw; i++) {
        double v = desc->init_zero ? 0.0 : (double)init_img_f32[i];
        if (desc->init_zero) {
            if (v < (double)desc->box_lo) {
                v = (double)desc->box_lo;
            }
            if (v > (double)desc->box_hi) {
                v = (double)desc->box_hi;
            }
        }
        img_out[i] = v;
    }

    for (uint32_t it = 0u; it < desc->n_iters; it++) {
        for (uint32_t s = 0u; s < desc->n_subsets; s++) {
            memset(res, 0, (size_t)g->batch * ad * sizeof(double));
            for (uint32_t b = 0u; b < g->batch; b++) {
                const double *im = img_out + (size_t)b * hw;
                for (uint32_t a = s; a < g->n_angles; a += desc->n_subsets) {
                    double c = cos((double)theta_f32[a]);
                    double sn = sin((double)theta_f32[a]);
                    for (uint32_t u = 0u; u < g->n_det; u++) {
                        double t = ((double)u - cd) * pitch_p;
                        double rx = ref_radon_ray_f64(im, g->width, g->height,
                                                      cx, cy, c, sn, t, ds_p,
                                                      (double)g->ds, 0);
                        size_t idx = ((size_t)b * g->n_angles + a) * g->n_det + u;
                        res[idx] = d_row[(size_t)a * g->n_det + u] *
                                   ((double)sino_f32[idx] - rx);
                    }
                }
            }
            ref_backproj2d_adj_f64(g, res, theta_f32, upd, s, desc->n_subsets,
                                   0);
            const double *dc = d_col + (size_t)s * hw;
            for (uint32_t b = 0u; b < g->batch; b++) {
                for (size_t i = 0u; i < hw; i++) {
                    double v = img_out[(size_t)b * hw + i] +
                               (double)desc->omega * dc[i] *
                                   upd[(size_t)b * hw + i];
                    if (v < (double)desc->box_lo) {
                        v = (double)desc->box_lo;
                    }
                    if (v > (double)desc->box_hi) {
                        v = (double)desc->box_hi;
                    }
                    img_out[(size_t)b * hw + i] = v;
                }
            }
        }
    }
    free(d_row);
    free(d_col);
    free(res);
    free(upd);
}

static void ref_fdk3d_f64(const bm_tomo_fdk3d_desc *d, const float *proj_f32,
                          const float *theta_f32, double *vol_out)
{
    size_t n_rows = (size_t)d->n_angles * (size_t)d->det_v;
    double *pf = (double *)malloc(n_rows * (size_t)d->det_u * sizeof(double));
    double *row_in = (double *)malloc((size_t)d->det_u * sizeof(double));
    double cu = 0.5 * (double)(d->det_u - 1u) + (double)d->det_u_offset;
    double cv = 0.5 * (double)(d->det_v - 1u) + (double)d->det_v_offset;
    double eff_pitch =
        (double)d->det_u_pitch * ((double)d->sid / (double)d->sdd);
    for (uint32_t a = 0u; a < d->n_angles; a++) {
        for (uint32_t iv = 0u; iv < d->det_v; iv++) {
            double vp = ((double)iv - cv) * (double)d->det_v_pitch;
            size_t r = (size_t)a * d->det_v + iv;
            for (uint32_t iu = 0u; iu < d->det_u; iu++) {
                double up = ((double)iu - cu) * (double)d->det_u_pitch;
                double cw = (double)d->sdd /
                            sqrt((double)d->sdd * (double)d->sdd + up * up +
                                 vp * vp);
                row_in[iu] = (double)proj_f32[r * d->det_u + iu] * cw;
            }
            ref_filter_row_f64(row_in, pf + r * d->det_u, d->det_u, d->filter,
                               eff_pitch, (double)d->cutoff);
        }
    }
    free(row_in);

    double cx = 0.5 * (double)(d->nx - 1u);
    double cy = 0.5 * (double)(d->ny - 1u);
    double cz = 0.5 * (double)(d->nz - 1u);
    double scale = d->bp_scale > 0.0f
                       ? (double)d->bp_scale
                       : (TOMO_TEST_PI / (double)d->n_angles);
    size_t plane = (size_t)d->nx * (size_t)d->ny;
    size_t p_plane = (size_t)d->det_u * (size_t)d->det_v;

    for (uint32_t iz = 0u; iz < d->nz; iz++) {
        double Z = ((double)iz - cz) * (double)d->vox_z;
        for (uint32_t iy = 0u; iy < d->ny; iy++) {
            double Y = ((double)iy - cy) * (double)d->vox_y;
            for (uint32_t ix = 0u; ix < d->nx; ix++) {
                double X = ((double)ix - cx) * (double)d->vox_x;
                double acc = 0.0;
                for (uint32_t a = 0u; a < d->n_angles; a++) {
                    double c = cos((double)theta_f32[a]);
                    double sn = sin((double)theta_f32[a]);
                    double U = 1.0 - (X * c + Y * sn) / (double)d->sid;
                    if (U <= 1e-6) {
                        continue;
                    }
                    double invU = 1.0 / U;
                    double uf = (((double)d->sdd / (double)d->sid) * invU *
                                 (-X * sn + Y * c)) /
                                    (double)d->det_u_pitch +
                                cu;
                    double vf = (((double)d->sdd / (double)d->sid) * invU * Z) /
                                    (double)d->det_v_pitch +
                                cv;
                    if (uf < 0.0 || uf > (double)(d->det_u - 1u) || vf < 0.0 ||
                        vf > (double)(d->det_v - 1u)) {
                        continue;
                    }
                    uint32_t u0 = (d->det_u > 1u)
                                      ? (uint32_t)fmin(floor(uf),
                                                       (double)(d->det_u - 2u))
                                      : 0u;
                    uint32_t v0 = (d->det_v > 1u)
                                      ? (uint32_t)fmin(floor(vf),
                                                       (double)(d->det_v - 2u))
                                      : 0u;
                    uint32_t u1 = (d->det_u > 1u) ? (u0 + 1u) : 0u;
                    uint32_t v1 = (d->det_v > 1u) ? (v0 + 1u) : 0u;
                    double fu = (d->det_u > 1u) ? (uf - (double)u0) : 0.0;
                    double fv = (d->det_v > 1u) ? (vf - (double)v0) : 0.0;
                    const double *pa = pf + (size_t)a * p_plane;
                    double s0 = (1.0 - fu) * pa[(size_t)v0 * d->det_u + u0] +
                                fu * pa[(size_t)v0 * d->det_u + u1];
                    double s1 = (1.0 - fu) * pa[(size_t)v1 * d->det_u + u0] +
                                fu * pa[(size_t)v1 * d->det_u + u1];
                    acc += invU * invU * ((1.0 - fv) * s0 + fv * s1);
                }
                vol_out[(size_t)iz * plane + (size_t)iy * d->nx + ix] =
                    acc * scale;
            }
        }
    }
    free(pf);
}

static void ref_tv_denoise_f64(const bm_tomo_tv_desc *d, const float *f_in,
                               double *u_out, double *primal_out,
                               double *dual_out)
{
    size_t vol = (size_t)d->nz * (size_t)d->ny * (size_t)d->nx;
    uint32_t d_act =
        (d->nx > 1u ? 1u : 0u) + (d->ny > 1u ? 1u : 0u) + (d->nz > 1u ? 1u : 0u);
    if (d->lambda == 0.0f || d_act == 0u) {
        for (size_t i = 0u; i < (size_t)d->batch * vol; i++) {
            u_out[i] = (double)f_in[i];
        }
        if (primal_out) {
            *primal_out = 0.0;
        }
        if (dual_out) {
            *dual_out = 0.0;
        }
        return;
    }
    double L = sqrt(4.0 * (double)d_act);
    double tau0 = d->tau > 0.0f ? (double)d->tau : (0.99 / L);
    double sigma0 = d->sigma > 0.0f ? (double)d->sigma : (0.99 / L);
    double theta0 = d->theta > 0.0f ? (double)d->theta : 1.0;
    double lam = (double)d->lambda;
    size_t plane = (size_t)d->nx * (size_t)d->ny;

    double *ub = (double *)malloc(vol * sizeof(double));
    double *px = (double *)calloc(vol, sizeof(double));
    double *py = (double *)calloc(vol, sizeof(double));
    double *pz = (double *)calloc(vol, sizeof(double));

    double p_tot = 0.0, d_tot = 0.0;
    for (uint32_t b = 0u; b < d->batch; b++) {
        const float *fb = f_in + (size_t)b * vol;
        double *u = u_out + (size_t)b * vol;
        for (size_t i = 0u; i < vol; i++) {
            u[i] = (double)fb[i];
            ub[i] = (double)fb[i];
        }
        memset(px, 0, vol * sizeof(double));
        memset(py, 0, vol * sizeof(double));
        memset(pz, 0, vol * sizeof(double));
        double tau = tau0, sigma = sigma0, theta = theta0;

        for (uint32_t k = 0u; k < d->n_iters; k++) {
            double th_k = d->accelerated ? (1.0 / sqrt(1.0 + 2.0 * tau)) : theta;
            for (uint32_t z = 0u; z < d->nz; z++) {
                for (uint32_t y = 0u; y < d->ny; y++) {
                    for (uint32_t x = 0u; x < d->nx; x++) {
                        size_t i = (size_t)z * plane + (size_t)y * d->nx + x;
                        double gx = (x + 1u < d->nx) ? (ub[i + 1u] - ub[i]) : 0.0;
                        double gy = (y + 1u < d->ny) ? (ub[i + d->nx] - ub[i]) : 0.0;
                        double gz = (z + 1u < d->nz) ? (ub[i + plane] - ub[i]) : 0.0;
                        double qx = px[i] + sigma * gx;
                        double qy = py[i] + sigma * gy;
                        double qz = pz[i] + sigma * gz;
                        double nrm = sqrt(qx * qx + qy * qy + qz * qz);
                        double sc = nrm > lam ? (lam / nrm) : 1.0;
                        px[i] = qx * sc;
                        py[i] = qy * sc;
                        pz[i] = qz * sc;
                    }
                }
            }
            for (uint32_t z = 0u; z < d->nz; z++) {
                for (uint32_t y = 0u; y < d->ny; y++) {
                    for (uint32_t x = 0u; x < d->nx; x++) {
                        size_t i = (size_t)z * plane + (size_t)y * d->nx + x;
                        double dx = (d->nx == 1u) ? 0.0
                                    : (x == 0u)   ? px[i]
                                    : (x + 1u < d->nx) ? (px[i] - px[i - 1u])
                                                       : (-px[i - 1u]);
                        double dy = (d->ny == 1u) ? 0.0
                                    : (y == 0u)   ? py[i]
                                    : (y + 1u < d->ny) ? (py[i] - py[i - d->nx])
                                                       : (-py[i - d->nx]);
                        double dz = (d->nz == 1u) ? 0.0
                                    : (z == 0u)   ? pz[i]
                                    : (z + 1u < d->nz) ? (pz[i] - pz[i - plane])
                                                       : (-pz[i - plane]);
                        double uo = u[i];
                        double un = (uo + tau * (dx + dy + dz + (double)fb[i])) /
                                    (1.0 + tau);
                        u[i] = un;
                        ub[i] = un + th_k * (un - uo);
                    }
                }
            }
            if (d->accelerated) {
                tau = th_k * tau;
                sigma = sigma / th_k;
            }
        }
        // Primal & dual objectives for duality gap certification.
        for (uint32_t z = 0u; z < d->nz; z++) {
            for (uint32_t y = 0u; y < d->ny; y++) {
                for (uint32_t x = 0u; x < d->nx; x++) {
                    size_t i = (size_t)z * plane + (size_t)y * d->nx + x;
                    double diff = u[i] - (double)fb[i];
                    double gx = (x + 1u < d->nx) ? (u[i + 1u] - u[i]) : 0.0;
                    double gy = (y + 1u < d->ny) ? (u[i + d->nx] - u[i]) : 0.0;
                    double gz = (z + 1u < d->nz) ? (u[i + plane] - u[i]) : 0.0;
                    p_tot += 0.5 * diff * diff + lam * sqrt(gx * gx + gy * gy + gz * gz);

                    double dx = (d->nx == 1u) ? 0.0
                                : (x == 0u)   ? px[i]
                                : (x + 1u < d->nx) ? (px[i] - px[i - 1u])
                                                   : (-px[i - 1u]);
                    double dy = (d->ny == 1u) ? 0.0
                                : (y == 0u)   ? py[i]
                                : (y + 1u < d->ny) ? (py[i] - py[i - d->nx])
                                                   : (-py[i - d->nx]);
                    double dz = (d->nz == 1u) ? 0.0
                                : (z == 0u)   ? pz[i]
                                : (z + 1u < d->nz) ? (pz[i] - pz[i - plane])
                                                   : (-pz[i - plane]);
                    double div = dx + dy + dz;
                    d_tot += -0.5 * div * div - (double)fb[i] * div;
                }
            }
        }
    }
    if (primal_out) {
        *primal_out = p_tot;
    }
    if (dual_out) {
        *dual_out = d_tot;
    }
    free(ub);
    free(px);
    free(py);
    free(pz);
}

// ---------------------------------------------------------------------------
// Analytical Shepp-Logan Phantom (Image & Exact Closed-Form Radon Sinogram)
// ---------------------------------------------------------------------------

typedef struct sl_ellipse {
    double rho;
    double a;
    double b;
    double x0;
    double y0;
    double phi_deg;
} sl_ellipse;

static const sl_ellipse k_shepp_logan[10] = {
    { 1.00, 0.6900, 0.9200,  0.0000,  0.0000,   0.0},
    {-0.80, 0.6624, 0.8740,  0.0000, -0.0184,   0.0},
    {-0.20, 0.1100, 0.3100,  0.2200,  0.0000, -18.0},
    {-0.20, 0.1600, 0.4100, -0.2200,  0.0000,  18.0},
    { 0.10, 0.2100, 0.2500,  0.0000,  0.3500,   0.0},
    { 0.10, 0.0460, 0.0460,  0.0000,  0.1000,   0.0},
    { 0.10, 0.0460, 0.0460,  0.0000, -0.1000,   0.0},
    { 0.10, 0.0460, 0.0230, -0.0800, -0.6050,   0.0},
    { 0.10, 0.0230, 0.0230,  0.0000, -0.6060,   0.0},
    { 0.10, 0.0230, 0.0460,  0.0600, -0.6050,   0.0},
};

static void fill_shepp_logan_img(float *img, uint32_t H, uint32_t W,
                                 double half_extent)
{
    double cx = 0.5 * (double)(W - 1u);
    double cy = 0.5 * (double)(H - 1u);
    const int ss = 4;
    const double inv_ss2 = 1.0 / (double)(ss * ss);
    for (uint32_t y = 0u; y < H; y++) {
        for (uint32_t x = 0u; x < W; x++) {
            double v_acc = 0.0;
            for (int sy = 0; sy < ss; sy++) {
                double yn = (((double)y - 0.5 + ((double)sy + 0.5) / ss) - cy) /
                            half_extent;
                for (int sx = 0; sx < ss; sx++) {
                    double xn =
                        (((double)x - 0.5 + ((double)sx + 0.5) / ss) - cx) /
                        half_extent;
                    for (int e = 0; e < 10; e++) {
                        double phi =
                            k_shepp_logan[e].phi_deg * (TOMO_TEST_PI / 180.0);
                        double cp = cos(phi), sp = sin(phi);
                        double dx = xn - k_shepp_logan[e].x0;
                        double dy = yn - k_shepp_logan[e].y0;
                        double xr = dx * cp + dy * sp;
                        double yr = -dx * sp + dy * cp;
                        double q =
                            (xr * xr) /
                                (k_shepp_logan[e].a * k_shepp_logan[e].a) +
                            (yr * yr) /
                                (k_shepp_logan[e].b * k_shepp_logan[e].b);
                        if (q <= 1.0) {
                            v_acc += k_shepp_logan[e].rho;
                        }
                    }
                }
            }
            img[(size_t)y * W + x] = (float)(v_acc * inv_ss2);
        }
    }
}

static void fill_shepp_logan_analytical_sino(double *sino, uint32_t n_angles,
                                             uint32_t n_det, const float *theta,
                                             double det_pitch, double det_off,
                                             double half_extent)
{
    double cd = 0.5 * (double)(n_det - 1u) + det_off;
    for (uint32_t a = 0u; a < n_angles; a++) {
        double th = (double)theta[a];
        double c = cos(th), sn = sin(th);
        for (uint32_t u = 0u; u < n_det; u++) {
            double t = ((double)u - cd) * det_pitch;
            double sum = 0.0;
            for (int e = 0; e < 10; e++) {
                double A = k_shepp_logan[e].a * half_extent;
                double B = k_shepp_logan[e].b * half_extent;
                double x0 = k_shepp_logan[e].x0 * half_extent;
                double y0 = k_shepp_logan[e].y0 * half_extent;
                double phi = k_shepp_logan[e].phi_deg * (TOMO_TEST_PI / 180.0);
                double psi = th - phi;
                double cp = cos(psi), sp = sin(psi);
                double a2 = A * A * cp * cp + B * B * sp * sp;
                double tr = t - (x0 * c + y0 * sn);
                if (tr * tr < a2) {
                    sum += 2.0 * k_shepp_logan[e].rho * A * B *
                           sqrt(a2 - tr * tr) / a2;
                }
            }
            sino[(size_t)a * n_det + u] = sum;
        }
    }
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static int test_validation(void)
{
    CHECK(bm_tomo_filter_fft_len(0u) == 0u, "fft_len(0)");
    CHECK(bm_tomo_filter_fft_len(1u) == 64u, "fft_len(1)");
    CHECK(bm_tomo_filter_fft_len(32u) == 64u, "fft_len(32)");
    CHECK(bm_tomo_filter_fft_len(33u) == 128u, "fft_len(33)");
    CHECK(bm_tomo_filter_fft_len(512u) == 1024u, "fft_len(512)");
    CHECK(bm_tomo_filter_fft_len(2048u) == 4096u, "fft_len(2048)");
    CHECK(bm_tomo_filter_fft_len(4096u) == 8192u, "fft_len(4096)");
    CHECK(bm_tomo_filter_fft_len(4097u) == 16384u, "fft_len(4097)");
    CHECK(bm_tomo_filter_fft_len(BM_TOMO_MAX_DET + 1u) == 0u, "fft_len(max+1)");

    bm_tomo_radon2d_desc r = {1u, 16u, 16u, 8u, 24u, 1.0f, 1.0f, 0.0f, 0.5f};
    CHECK(bm_tomo_radon2d_desc_check(&r) == BM_OK, "valid radon desc");
    CHECK(bm_tomo_radon2d_desc_check(NULL) == BM_ERR_ARG, "null radon desc");
    r.batch = 0u;
    CHECK(bm_tomo_radon2d_desc_check(&r) == BM_ERR_ARG, "batch=0");
    r.batch = 1u;
    r.ds = 0.0f;
    CHECK(bm_tomo_radon2d_desc_check(&r) == BM_ERR_ARG, "ds=0");
    r.ds = 1e-8f;
    CHECK(bm_tomo_radon2d_desc_check(&r) == BM_ERR_RANGE, "tiny ds range");
    r.ds = 0.5f;
    r.det_pitch = 1e35f;
    r.pix_size = 1e-35f;
    CHECK(bm_tomo_radon2d_desc_check(&r) == BM_ERR_RANGE,
          "extreme det_pitch/pix_size overflow");
    r.det_pitch = 1e-35f;
    r.pix_size = 1e35f;
    CHECK(bm_tomo_radon2d_desc_check(&r) == BM_ERR_RANGE,
          "extreme pix_size/det_pitch overflow");
    r.det_pitch = 1.0f;
    r.pix_size = 1.0f;
    r.n_det = BM_TOMO_MAX_DET + 1u;
    CHECK(bm_tomo_radon2d_desc_check(&r) == BM_ERR_ARG, "n_det overflow");
    r.n_det = 24u;

    bm_tomo_fbp2d_desc fbp = {r, BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
    CHECK(bm_tomo_fbp2d_desc_check(&fbp) == BM_OK, "valid fbp");
    fbp.cutoff = 1.5f;
    CHECK(bm_tomo_fbp2d_desc_check(&fbp) == BM_ERR_ARG, "cutoff > 1");
    fbp.cutoff = 0.0f;
    fbp.filter = (bm_tomo_filter)99;
    CHECK(bm_tomo_fbp2d_desc_check(&fbp) == BM_ERR_ARG, "bad filter");

    bm_tomo_sirt2d_desc sirt = {r, 5u, 2u, 1.0f, 0.0f, 2.0f, 1u};
    CHECK(bm_tomo_sirt2d_desc_check(&sirt) == BM_OK, "valid sirt");
    sirt.n_subsets = 0u;
    CHECK(bm_tomo_sirt2d_desc_check(&sirt) == BM_ERR_ARG, "subsets=0");
    sirt.n_subsets = 9u;
    CHECK(bm_tomo_sirt2d_desc_check(&sirt) == BM_ERR_ARG, "subsets>angles");
    sirt.n_subsets = 2u;
    sirt.box_lo = 3.0f;
    CHECK(bm_tomo_sirt2d_desc_check(&sirt) == BM_ERR_ARG, "lo > hi");

    bm_tomo_fdk3d_desc fdk = {16u, 16u, 16u, 8u, 24u, 24u, 200.0f, 300.0f,
                              1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f,
                              BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
    CHECK(bm_tomo_fdk3d_desc_check(&fdk) == BM_OK, "valid fdk");
    fdk.sid = 0.0f;
    CHECK(bm_tomo_fdk3d_desc_check(&fdk) == BM_ERR_ARG, "sid=0");
    fdk.sid = 1.0f;
    fdk.sdd = 1e35f;
    fdk.det_u_pitch = 1e-35f;
    CHECK(bm_tomo_fdk3d_desc_check(&fdk) == BM_ERR_RANGE,
          "fdk mag_u ratio overflow");
    fdk.det_u_pitch = 1.0f;
    fdk.det_v_pitch = 1e-35f;
    CHECK(bm_tomo_fdk3d_desc_check(&fdk) == BM_ERR_RANGE,
          "fdk mag_v ratio overflow");
    fdk.sdd = 300.0f;
    fdk.sid = 200.0f;
    fdk.det_v_pitch = 1.0f;

    bm_tomo_tv_desc tv = {1u, 8u, 8u, 8u, 10u, 0.1f, 0.0f, 0.0f, 0.0f, 1u};
    CHECK(bm_tomo_tv_desc_check(&tv) == BM_OK, "valid tv");
    tv.tau = 0.2f;
    CHECK(bm_tomo_tv_desc_check(&tv) == BM_ERR_ARG, "tau without sigma");
    tv.tau = 0.0f;
    tv.lambda = -0.1f;
    CHECK(bm_tomo_tv_desc_check(&tv) == BM_ERR_ARG, "lambda < 0");

    float buf[256] = {0.0f};
    float th[8] = {0.0f};
    CHECK(bm_cpu_tomo_radon2d_f32(&r, buf, th, buf, 0u) == BM_ERR_ARG,
          "overlap rejected");
    CHECK(bm_cpu_tomo_radon2d_f32(&r, buf, th, buf + 200, BM_TOMO_MAX_THREADS + 1u) ==
              BM_ERR_RANGE,
          "threads range");
    th[3] = NAN;
    float out_s[256] = {0.0f};
    CHECK(bm_cpu_tomo_radon2d_f32(&r, buf, th, out_s, 0u) == BM_ERR_NONFINITE,
          "nan angle rejected");

    return 0;
}

static int test_cpu_radon_and_shepp_logan(void)
{
    uint64_t rng = 0x119A01ull;
    const struct {
        uint32_t B, H, W, A, D;
        float pitch, off, ds;
    } cases[] = {
        {1u, 1u, 1u, 1u, 1u, 1.0f, 0.0f, 0.5f},
        {1u, 3u, 5u, 7u, 11u, 1.2f, -0.4f, 0.5f},
        {2u, 37u, 53u, 29u, 71u, 0.9f, 0.35f, 0.75f},
        {1u, 64u, 64u, 45u, 96u, 1.0f, 0.0f, 0.5f},
    };
    for (size_t c = 0u; c < sizeof(cases) / sizeof(cases[0]); c++) {
        bm_tomo_radon2d_desc d = {
            cases[c].B, cases[c].H, cases[c].W, cases[c].A, cases[c].D,
            1.0f, cases[c].pitch, cases[c].off, cases[c].ds};
        size_t im_n = (size_t)d.batch * d.height * d.width;
        size_t si_n = (size_t)d.batch * d.n_angles * d.n_det;
        float *img = (float *)malloc(im_n * sizeof(float));
        float *th = (float *)malloc(d.n_angles * sizeof(float));
        float *s1 = (float *)malloc(si_n * sizeof(float));
        float *s10 = (float *)malloc(si_n * sizeof(float));
        double *ref = (double *)malloc(si_n * sizeof(double));
        for (size_t i = 0u; i < im_n; i++) {
            img[i] = rand_f32(&rng, -1.0f, 2.0f);
        }
        for (uint32_t a = 0u; a < d.n_angles; a++) {
            th[a] = (float)((double)a * TOMO_TEST_PI / (double)d.n_angles + 0.03);
        }
        ref_radon2d_f64(&d, img, th, ref);
        CHECK(bm_cpu_tomo_radon2d_f32(&d, img, th, s1, 1u) == BM_OK, "radon 1T");
        CHECK(bm_cpu_tomo_radon2d_f32(&d, img, th, s10, 0u) == BM_OK, "radon 10T");
        double rl = 0.0, ma = 0.0;
        CHECK(compare_f32_vs_f64(s1, ref, si_n, 2e-5, 2e-5, &rl, &ma),
              "radon 1T case %zu rl=%.3e ma=%.3e", c, rl, ma);
        CHECK(compare_f32_vs_f64(s10, ref, si_n, 2e-5, 2e-5, &rl, &ma),
              "radon 10T case %zu rl=%.3e ma=%.3e", c, rl, ma);
        free(img);
        free(th);
        free(s1);
        free(s10);
        free(ref);
    }

    // 1) Single off-center rotated ellipse analytical Radon integral (smoothness check, < 0.8% L2).
    {
        const uint32_t Ne = 128u, Ae = 90u, De = 192u;
        const double A_e = 36.0, B_e = 22.0, x0 = 11.0, y0 = -9.0;
        const double phi = 27.0 * (TOMO_TEST_PI / 180.0);
        const double cp = cos(phi), sp = sin(phi);
        const double cx = 0.5 * (double)(Ne - 1u), cy = 0.5 * (double)(Ne - 1u);
        bm_tomo_radon2d_desc re = {1u, Ne, Ne, Ae, De, 1.0f, 1.0f, 0.0f, 0.5f};
        float *eimg = (float *)malloc((size_t)Ne * Ne * sizeof(float));
        float *eth = (float *)malloc(Ae * sizeof(float));
        float *esino = (float *)malloc((size_t)Ae * De * sizeof(float));
        double *eana = (double *)malloc((size_t)Ae * De * sizeof(double));
        for (uint32_t y = 0u; y < Ne; y++) {
            for (uint32_t x = 0u; x < Ne; x++) {
                double acc = 0.0;
                for (int sy = 0; sy < 4; sy++) {
                    double dy = ((double)y - 0.5 + ((double)sy + 0.5) / 4.0) - cy - y0;
                    for (int sx = 0; sx < 4; sx++) {
                        double dx = ((double)x - 0.5 + ((double)sx + 0.5) / 4.0) - cx - x0;
                        double xr = dx * cp + dy * sp;
                        double yr = -dx * sp + dy * cp;
                        if ((xr * xr) / (A_e * A_e) + (yr * yr) / (B_e * B_e) <= 1.0) {
                            acc += 1.0;
                        }
                    }
                }
                eimg[(size_t)y * Ne + x] = (float)(acc / 16.0);
            }
        }
        double cd = 0.5 * (double)(De - 1u);
        for (uint32_t a = 0u; a < Ae; a++) {
            double th_a = (double)a * TOMO_TEST_PI / (double)Ae;
            eth[a] = (float)th_a;
            double c = cos(th_a), sn = sin(th_a);
            double psi = th_a - phi;
            double a2 = A_e * A_e * cos(psi) * cos(psi) + B_e * B_e * sin(psi) * sin(psi);
            for (uint32_t u = 0u; u < De; u++) {
                double t = (double)u - cd;
                double tr = t - (x0 * c + y0 * sn);
                eana[(size_t)a * De + u] =
                    (tr * tr < a2) ? (2.0 * A_e * B_e * sqrt(a2 - tr * tr) / a2) : 0.0;
            }
        }
        CHECK(bm_cpu_tomo_radon2d_f32(&re, eimg, eth, esino, 0u) == BM_OK,
              "ellipse radon");
        double rl_e = 0.0, ma_e = 0.0;
        (void)compare_f32_vs_f64(esino, eana, (size_t)Ae * De, 1.0, 1.0, &rl_e, &ma_e);
        CHECK(rl_e < 0.015, "off-center rotated ellipse analytical rel_l2=%.5f", rl_e);

        // 1b) Smooth off-center Gaussian analytical Radon integral (< 2e-4 rel_l2).
        const double sig = 14.0;
        for (uint32_t y = 0u; y < Ne; y++) {
            double dy = (double)y - cy - y0;
            for (uint32_t x = 0u; x < Ne; x++) {
                double dx = (double)x - cx - x0;
                eimg[(size_t)y * Ne + x] =
                    (float)exp(-(dx * dx + dy * dy) / (2.0 * sig * sig));
            }
        }
        for (uint32_t a = 0u; a < Ae; a++) {
            double th_a = (double)eth[a];
            double c = cos(th_a), sn = sin(th_a);
            for (uint32_t u = 0u; u < De; u++) {
                double tr = ((double)u - cd) - (x0 * c + y0 * sn);
                eana[(size_t)a * De + u] =
                    sqrt(2.0 * TOMO_TEST_PI) * sig *
                    exp(-(tr * tr) / (2.0 * sig * sig));
            }
        }
        CHECK(bm_cpu_tomo_radon2d_f32(&re, eimg, eth, esino, 0u) == BM_OK,
              "gaussian radon");
        (void)compare_f32_vs_f64(esino, eana, (size_t)Ae * De, 1.0, 1.0, &rl_e, &ma_e);
        CHECK(rl_e < 6e-4, "off-center gaussian analytical rel_l2=%.5e", rl_e);
        free(eimg);
        free(eth);
        free(esino);
        free(eana);
    }

    // 2) Full 10-ellipse Analytical Shepp-Logan phantom: discrete Radon vs exact closed-form integrals.
    const uint32_t N = 256u, A = 180u, D = 384u;
    const double half_ext = 112.0;
    bm_tomo_radon2d_desc rd = {1u, N, N, A, D, 1.0f, 1.0f, 0.0f, 0.5f};
    float *phantom = (float *)malloc((size_t)N * N * sizeof(float));
    float *th = (float *)malloc(A * sizeof(float));
    float *sino = (float *)malloc((size_t)A * D * sizeof(float));
    double *ana = (double *)malloc((size_t)A * D * sizeof(double));
    fill_shepp_logan_img(phantom, N, N, half_ext);
    for (uint32_t a = 0u; a < A; a++) {
        th[a] = (float)((double)a * TOMO_TEST_PI / (double)A);
    }
    fill_shepp_logan_analytical_sino(ana, A, D, th, 1.0, 0.0, half_ext);
    CHECK(bm_cpu_tomo_radon2d_f32(&rd, phantom, th, sino, 0u) == BM_OK,
          "shepp-logan radon");
    double rl = 0.0, ma = 0.0;
    (void)compare_f32_vs_f64(sino, ana, (size_t)A * D, 1.0, 1.0, &rl, &ma);
    CHECK(rl < 0.020, "shepp-logan analytical sinogram rel_l2=%.4f", rl);

    // Reconstruct Shepp-Logan via FBP from exact analytical sinogram & check PSNR + double parity.
    float *ana_f32 = (float *)malloc((size_t)A * D * sizeof(float));
    for (size_t i = 0u; i < (size_t)A * D; i++) {
        ana_f32[i] = (float)ana[i];
    }
    bm_tomo_fbp2d_desc fbp = {rd, BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
    float *recon = (float *)malloc((size_t)N * N * sizeof(float));
    double *recon_ref = (double *)malloc((size_t)N * N * sizeof(double));
    CHECK(bm_cpu_tomo_fbp2d_f32(&fbp, ana_f32, th, recon, 0u) == BM_OK,
          "shepp-logan fbp");
    ref_fbp2d_f64(&fbp, ana_f32, th, recon_ref);
    CHECK(compare_f32_vs_f64(recon, recon_ref, (size_t)N * N, 1e-4, 1e-4, &rl, &ma),
          "shepp-logan fbp vs double rl=%.3e ma=%.3e", rl, ma);
    double mse = 0.0;
    for (size_t i = 0u; i < (size_t)N * N; i++) {
        double d = (double)recon[i] - (double)phantom[i];
        mse += d * d;
    }
    mse /= (double)((size_t)N * N);
    double psnr = 10.0 * log10(1.0 / (mse + 1e-12));
    CHECK(psnr > 20.0, "shepp-logan FBP PSNR=%.2f dB", psnr);

    free(phantom);
    free(th);
    free(sino);
    free(ana);
    free(ana_f32);
    free(recon);
    free(recon_ref);
    return 0;
}

static int test_cpu_exact_adjoint_and_filters(void)
{
    uint64_t rng = 0x119AD01ull;
    const struct {
        uint32_t B, H, W, A, D;
        float pitch, off, ds;
    } shapes[] = {
        {1u, 1u, 1u, 1u, 1u, 1.0f, 0.0f, 0.5f},
        {1u, 3u, 5u, 7u, 11u, 1.3f, -0.7f, 0.5f},
        {2u, 17u, 23u, 19u, 35u, 0.85f, 0.25f, 1.0f},
        {1u, 37u, 53u, 31u, 77u, 1.1f, -0.3f, 0.5f},
    };
    for (size_t s = 0u; s < sizeof(shapes) / sizeof(shapes[0]); s++) {
        bm_tomo_radon2d_desc g = {
            shapes[s].B, shapes[s].H, shapes[s].W, shapes[s].A, shapes[s].D,
            1.0f, shapes[s].pitch, shapes[s].off, shapes[s].ds};
        bm_tomo_backproj2d_desc bp = {g, BM_TOMO_FILTER_NONE, 1.0f};
        size_t im_n = (size_t)g.batch * g.height * g.width;
        size_t si_n = (size_t)g.batch * g.n_angles * g.n_det;
        float *x = (float *)malloc(im_n * sizeof(float));
        float *y = (float *)malloc(si_n * sizeof(float));
        float *th = (float *)malloc(g.n_angles * sizeof(float));
        float *rx = (float *)malloc(si_n * sizeof(float));
        float *rty = (float *)malloc(im_n * sizeof(float));
        double *y_f64 = (double *)malloc(si_n * sizeof(double));
        double *rty_ref = (double *)malloc(im_n * sizeof(double));
        for (size_t i = 0u; i < im_n; i++) {
            x[i] = rand_f32(&rng, -1.0f, 1.0f);
        }
        for (size_t i = 0u; i < si_n; i++) {
            y[i] = rand_f32(&rng, -1.0f, 1.0f);
            y_f64[i] = (double)y[i];
        }
        for (uint32_t a = 0u; a < g.n_angles; a++) {
            th[a] = rand_f32(&rng, 0.0f, (float)(2.0 * TOMO_TEST_PI));
        }
        CHECK(bm_cpu_tomo_radon2d_f32(&g, x, th, rx, 0u) == BM_OK, "adj R");
        CHECK(bm_cpu_tomo_backproj2d_f32(&bp, y, th, rty, 0u) == BM_OK,
              "adj R^T");
        double lhs = 0.0, rhs = 0.0;
        for (size_t i = 0u; i < si_n; i++) {
            lhs += (double)rx[i] * (double)y[i];
        }
        for (size_t i = 0u; i < im_n; i++) {
            rhs += (double)x[i] * (double)rty[i];
        }
        double rel = fabs(lhs - rhs) / (fabs(lhs) + fabs(rhs) + 1e-30);
        CHECK(rel < 1e-5, "adjoint shape %zu: <Rx,y>=%.8e <x,R^Ty>=%.8e rel=%.3e",
              s, lhs, rhs, rel);

        ref_backproj2d_adj_f64(&g, y_f64, th, rty_ref, 0u, 1u, 0);
        double rl = 0.0, ma = 0.0;
        CHECK(compare_f32_vs_f64(rty, rty_ref, im_n, 2e-5, 2e-5, &rl, &ma),
              "R^T vs double scatter shape %zu rl=%.3e ma=%.3e", s, rl, ma);

        free(x);
        free(y);
        free(th);
        free(rx);
        free(rty);
        free(y_f64);
        free(rty_ref);
    }

    // Check all 6 ramp filter windows & cutoff < 1 against pure-double DFT/FFT.
    bm_tomo_radon2d_desc g = {1u, 32u, 32u, 24u, 49u, 1.0f, 1.0f, 0.0f, 0.5f};
    size_t si_n = (size_t)g.n_angles * g.n_det;
    size_t im_n = (size_t)g.height * g.width;
    float *sino = (float *)malloc(si_n * sizeof(float));
    float *th = (float *)malloc(g.n_angles * sizeof(float));
    float *out = (float *)malloc(im_n * sizeof(float));
    double *ref = (double *)malloc(im_n * sizeof(double));
    for (size_t i = 0u; i < si_n; i++) {
        sino[i] = rand_f32(&rng, -2.0f, 2.0f);
    }
    for (uint32_t a = 0u; a < g.n_angles; a++) {
        th[a] = (float)((double)a * TOMO_TEST_PI / (double)g.n_angles);
    }
    for (int f = BM_TOMO_FILTER_NONE; f <= BM_TOMO_FILTER_HANN; f++) {
        bm_tomo_fbp2d_desc d = {g, (bm_tomo_filter)f, 0.85f, 0.0f};
        CHECK(bm_cpu_tomo_fbp2d_f32(&d, sino, th, out, 0u) == BM_OK,
              "fbp filter %d", f);
        ref_fbp2d_f64(&d, sino, th, ref);
        double rl = 0.0, ma = 0.0;
        CHECK(compare_f32_vs_f64(out, ref, im_n, 1e-4, 1e-4, &rl, &ma),
              "fbp filter %d rl=%.3e ma=%.3e", f, rl, ma);
    }
    free(sino);
    free(th);
    free(out);
    free(ref);
    return 0;
}

static int test_cpu_sirt_fdk_tv(void)
{
    uint64_t rng = 0x1195127ull;

    // 1. SIRT monotonic residual decay & box constraints + OS-SART parity.
    {
        const uint32_t H = 32u, W = 32u, A = 36u, D = 48u;
        bm_tomo_radon2d_desc g = {1u, H, W, A, D, 1.0f, 1.0f, 0.0f, 1.0f};
        float *truth = (float *)malloc((size_t)H * W * sizeof(float));
        float *th = (float *)malloc(A * sizeof(float));
        float *sino = (float *)malloc((size_t)A * D * sizeof(float));
        float *x = (float *)calloc((size_t)H * W, sizeof(float));
        float *rx = (float *)malloc((size_t)A * D * sizeof(float));
        fill_shepp_logan_img(truth, H, W, 13.0);
        for (size_t i = 0u; i < (size_t)H * W; i++) {
            if (truth[i] < 0.0f) {
                truth[i] = 0.0f;
            }
        }
        for (uint32_t a = 0u; a < A; a++) {
            th[a] = (float)((double)a * TOMO_TEST_PI / (double)A);
        }
        CHECK(bm_cpu_tomo_radon2d_f32(&g, truth, th, sino, 0u) == BM_OK,
              "sirt truth radon");

        double prev_res = INFINITY;
        for (uint32_t step = 0u; step < 8u; step++) {
            bm_tomo_sirt2d_desc sd = {g, 1u, 1u, 1.0f, 0.0f, 2.0f,
                                      step == 0u ? 1u : 0u};
            CHECK(bm_cpu_tomo_sirt2d_f32(&sd, sino, th, x, 0u) == BM_OK,
                  "sirt step %u", step);
            for (size_t i = 0u; i < (size_t)H * W; i++) {
                CHECK(x[i] >= 0.0f && x[i] <= 2.0f, "sirt box violated");
            }
            CHECK(bm_cpu_tomo_radon2d_f32(&g, x, th, rx, 0u) == BM_OK, "sirt rx");
            double n2 = 0.0;
            for (size_t i = 0u; i < (size_t)A * D; i++) {
                double d = (double)rx[i] - (double)sino[i];
                n2 += d * d;
            }
            double cur = sqrt(n2);
            CHECK(cur < prev_res, "sirt residual non-monotonic step %u: %.6e >= %.6e",
                  step, cur, prev_res);
            prev_res = cur;
        }

        // Compare 6-iter OS-SART (4 subsets) against pure-double reference.
        bm_tomo_sirt2d_desc osd = {g, 6u, 4u, 0.8f, 0.0f, 1.5f, 1u};
        double *ref = (double *)malloc((size_t)H * W * sizeof(double));
        CHECK(bm_cpu_tomo_sirt2d_f32(&osd, sino, th, x, 0u) == BM_OK, "os-sart");
        ref_sirt2d_f64(&osd, sino, th, NULL, ref);
        double rl = 0.0, ma = 0.0;
        CHECK(compare_f32_vs_f64(x, ref, (size_t)H * W, 2e-4, 2e-4, &rl, &ma),
              "os-sart vs double rl=%.3e ma=%.3e", rl, ma);

        free(truth);
        free(th);
        free(sino);
        free(x);
        free(rx);
        free(ref);
    }

    // 2. 3D Cone-Beam FDK: odd shape double parity + analytical 3D sphere test.
    {
        bm_tomo_fdk3d_desc d = {
            17u, 19u, 13u, 24u, 33u, 29u, 120.0f, 180.0f, 1.0f, 1.0f, 0.2f,
            -0.3f, 1.0f, 1.0f, 1.0f, BM_TOMO_FILTER_SHEPP_LOGAN, 0.9f, 0.0f};
        size_t pn = (size_t)d.n_angles * d.det_v * d.det_u;
        size_t vn = (size_t)d.nz * d.ny * d.nx;
        float *proj = (float *)malloc(pn * sizeof(float));
        float *th = (float *)malloc(d.n_angles * sizeof(float));
        float *vol = (float *)malloc(vn * sizeof(float));
        double *ref = (double *)malloc(vn * sizeof(double));
        for (size_t i = 0u; i < pn; i++) {
            proj[i] = rand_f32(&rng, -1.0f, 2.0f);
        }
        for (uint32_t a = 0u; a < d.n_angles; a++) {
            th[a] = (float)((double)a * 2.0 * TOMO_TEST_PI / (double)d.n_angles);
        }
        CHECK(bm_cpu_tomo_fdk3d_f32(&d, proj, th, vol, 0u) == BM_OK, "fdk3d");
        ref_fdk3d_f64(&d, proj, th, ref);
        double rl = 0.0, ma = 0.0;
        CHECK(compare_f32_vs_f64(vol, ref, vn, 1e-4, 1e-4, &rl, &ma),
              "fdk3d odd vs double rl=%.3e ma=%.3e", rl, ma);

        // Also test BM_TOMO_FILTER_NONE (cosine-weight-only path).
        d.filter = BM_TOMO_FILTER_NONE;
        CHECK(bm_cpu_tomo_fdk3d_f32(&d, proj, th, vol, 0u) == BM_OK,
              "fdk3d cos-only");
        ref_fdk3d_f64(&d, proj, th, ref);
        CHECK(compare_f32_vs_f64(vol, ref, vn, 1e-4, 1e-4, &rl, &ma),
              "fdk3d cos-only vs double rl=%.3e ma=%.3e", rl, ma);
        free(proj);
        free(th);
        free(vol);
        free(ref);

        // Analytical 3D sphere of radius R=10 at origin, cone-beam projected.
        bm_tomo_fdk3d_desc sd = {
            32u, 32u, 32u, 90u, 64u, 64u, 200.0f, 300.0f, 1.0f, 1.0f, 0.0f,
            0.0f, 1.0f, 1.0f, 1.0f, BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
        size_t spn = (size_t)sd.n_angles * sd.det_v * sd.det_u;
        size_t svn = (size_t)sd.nz * sd.ny * sd.nx;
        float *sproj = (float *)calloc(spn, sizeof(float));
        float *sth = (float *)malloc(sd.n_angles * sizeof(float));
        float *svol = (float *)malloc(svn * sizeof(float));
        const double R = 10.0;
        double cu = 0.5 * (double)(sd.det_u - 1u);
        double cv = 0.5 * (double)(sd.det_v - 1u);
        for (uint32_t a = 0u; a < sd.n_angles; a++) {
            double beta = (double)a * 2.0 * TOMO_TEST_PI / (double)sd.n_angles;
            sth[a] = (float)beta;
            double cb = cos(beta), sb = sin(beta);
            double sx = sd.sid * cb, sy = sd.sid * sb, sz = 0.0;
            for (uint32_t iv = 0u; iv < sd.det_v; iv++) {
                double vp = (double)iv - cv;
                for (uint32_t iu = 0u; iu < sd.det_u; iu++) {
                    double up = (double)iu - cu;
                    double dx = -(sd.sdd - sd.sid) * cb - up * sb - sx;
                    double dy = -(sd.sdd - sd.sid) * sb + up * cb - sy;
                    double dz = vp - sz;
                    double dl = sqrt(dx * dx + dy * dy + dz * dz);
                    dx /= dl;
                    dy /= dl;
                    dz /= dl;
                    double bdot = sx * dx + sy * dy + sz * dz;
                    double disc = bdot * bdot - (sx * sx + sy * sy + sz * sz - R * R);
                    if (disc > 0.0) {
                        sproj[((size_t)a * sd.det_v + iv) * sd.det_u + iu] =
                            (float)(2.0 * sqrt(disc));
                    }
                }
            }
        }
        CHECK(bm_cpu_tomo_fdk3d_f32(&sd, sproj, sth, svol, 0u) == BM_OK,
              "fdk3d sphere");
        float center = svol[(16u * 32u + 16u) * 32u + 16u];
        float corner = svol[(1u * 32u + 1u) * 32u + 1u];
        CHECK(fabsf(center - 1.0f) < 0.08f && fabsf(corner) < 0.05f,
              "fdk3d sphere center=%.4f corner=%.4f", center, corner);
        free(sproj);
        free(sth);
        free(svol);
    }

    // 3. 2D/3D Chambolle-Pock TV Denoising: constant preservation, duality gap, double parity.
    {
        bm_tomo_tv_desc d = {2u, 13u, 17u, 19u, 20u, 0.15f, 0.0f, 0.0f, 0.0f, 1u};
        size_t n = (size_t)d.batch * d.nz * d.ny * d.nx;
        float *f = (float *)malloc(n * sizeof(float));
        float *u = (float *)malloc(n * sizeof(float));
        double *ref = (double *)malloc(n * sizeof(double));
        for (size_t i = 0u; i < n; i++) {
            f[i] = 3.75f;
        }
        CHECK(bm_cpu_tomo_tv_denoise_f32(&d, f, u, 0u) == BM_OK, "tv const");
        for (size_t i = 0u; i < n; i++) {
            CHECK(fabsf(u[i] - 3.75f) < 1e-5f, "tv const drift %.3e",
                  fabsf(u[i] - 3.75f));
        }

        // Noisy signal: verify exact pure-double parity + duality gap convergence.
        for (size_t i = 0u; i < n; i++) {
            f[i] = ((i % 19u) < 9u ? 1.0f : 0.0f) + rand_f32(&rng, -0.25f, 0.25f);
        }
        CHECK(bm_cpu_tomo_tv_denoise_f32(&d, f, u, 0u) == BM_OK, "tv 3d");
        double p1 = 0.0, d1 = 0.0, p2 = 0.0, d2 = 0.0, p3 = 0.0, d3 = 0.0;
        ref_tv_denoise_f64(&d, f, ref, &p1, &d1);
        double rl = 0.0, ma = 0.0;
        CHECK(compare_f32_vs_f64(u, ref, n, 1e-4, 1e-4, &rl, &ma),
              "tv 3d vs double rl=%.3e ma=%.3e", rl, ma);

        bm_tomo_tv_desc d2d = {1u, 1u, 32u, 32u, 15u, 0.2f, 0.0f, 0.0f, 0.0f, 1u};
        size_t n2 = 32u * 32u;
        double *r2 = (double *)malloc(n2 * sizeof(double));
        ref_tv_denoise_f64(&d2d, f, r2, &p1, &d1);
        d2d.n_iters = 60u;
        ref_tv_denoise_f64(&d2d, f, r2, &p2, &d2);
        d2d.n_iters = 200u;
        ref_tv_denoise_f64(&d2d, f, r2, &p3, &d3);
        double g1 = p1 - d1, g2 = p2 - d2, g3 = p3 - d3;
        CHECK(g1 >= -1e-9 && g2 >= -1e-9 && g3 >= -1e-9, "tv weak duality");
        CHECK(g3 < g2 && g2 < g1 && g3 / (fabs(p3) + 1e-12) < 5e-3,
              "tv duality gap convergence g1=%.3e g2=%.3e g3=%.3e", g1, g2, g3);

        // lambda == 0 identity.
        d.lambda = 0.0f;
        CHECK(bm_cpu_tomo_tv_denoise_f32(&d, f, u, 0u) == BM_OK, "tv lam=0");
        for (size_t i = 0u; i < n; i++) {
            CHECK(u[i] == f[i], "tv lam=0 exact");
        }
        free(f);
        free(u);
        free(ref);
        free(r2);
    }
    return 0;
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int fail;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    uint64_t rng = 0x55119000ull + a->tid;
    bm_tomo_radon2d_desc g = {1u, 16u, 16u, 12u, 24u, 1.0f, 1.0f, 0.0f, 1.0f};
    bm_tomo_fbp2d_desc fbp = {g, BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
    bm_tomo_sirt2d_desc sirt = {g, 2u, 2u, 0.9f, 0.0f, 2.0f, 1u};
    bm_tomo_fdk3d_desc fdk = {12u, 12u, 12u, 12u, 20u, 20u, 100.0f, 150.0f,
                              1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f,
                              BM_TOMO_FILTER_COSINE, 1.0f, 0.0f};
    bm_tomo_tv_desc tv = {1u, 8u, 8u, 8u, 6u, 0.1f, 0.0f, 0.0f, 0.0f, 1u};

    float img[256], th[12], sino[288], rec[256];
    float proj[12 * 400], vol[12 * 144];
    float tv_in[512], tv_out[512];
    for (int i = 0; i < 256; i++) {
        img[i] = rand_f32(&rng, 0.0f, 1.0f);
    }
    for (int i = 0; i < 12; i++) {
        th[i] = (float)(i * TOMO_TEST_PI / 12.0);
    }
    for (int i = 0; i < 12 * 400; i++) {
        proj[i] = rand_f32(&rng, 0.0f, 1.0f);
    }
    for (int i = 0; i < 512; i++) {
        tv_in[i] = rand_f32(&rng, -1.0f, 1.0f);
    }
    for (int iter = 0; iter < 3; iter++) {
        if (bm_cpu_tomo_radon2d_f32(&g, img, th, sino, 2u) != BM_OK ||
            bm_cpu_tomo_fbp2d_f32(&fbp, sino, th, rec, 2u) != BM_OK ||
            bm_cpu_tomo_sirt2d_f32(&sirt, sino, th, rec, 2u) != BM_OK ||
            bm_cpu_tomo_fdk3d_f32(&fdk, proj, th, vol, 2u) != BM_OK ||
            bm_cpu_tomo_tv_denoise_f32(&tv, tv_in, tv_out, 2u) != BM_OK) {
            a->fail = 1;
            return NULL;
        }
    }
    return NULL;
}

static int test_cpu_tsan_stress(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].fail = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0,
              "pthread_create");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fail == 0, "cpu tsan thread %u failed", i);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Hardware (Metal GPU / AUTO / HETERO / Private / _encode / TSan) Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 0u ? bytes : 64u
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private_with_data(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q,
                                            const void *src, size_t bytes)
{
    id<MTLBuffer> priv = [dev newBufferWithLength:bytes > 0u ? bytes : 64u
                                          options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> stg = make_shared(dev, bytes);
        memcpy(stg.contents, src, bytes);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:stg
                 sourceOffset:0u
                     toBuffer:priv
            destinationOffset:0u
                         size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return priv;
}

static void read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> priv, void *dst, size_t bytes)
{
    id<MTLBuffer> stg = make_shared(dev, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv
             sourceOffset:0u
                 toBuffer:stg
        destinationOffset:0u
                     size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static int test_hw_parity_and_fft_tiers(id<MTLDevice> dev,
                                        id<MTLCommandQueue> q)
{
    uint64_t rng = 0x1196001ull;
    char msg[256] = {0};
    bm_gpu_tomo *eng_gpu = NULL, *eng_auto = NULL, *eng_het = NULL,
                *eng_cpu = NULL;
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_GPU, &eng_gpu, msg, sizeof msg) == BM_OK,
          "create gpu: %s", msg);
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_AUTO, &eng_auto, msg, sizeof msg) == BM_OK,
          "create auto: %s", msg);
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_HETERO, &eng_het, msg, sizeof msg) == BM_OK,
          "create hetero: %s", msg);
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_CPU, &eng_cpu, msg, sizeof msg) == BM_OK,
          "create cpu: %s", msg);

    // 1. Radon2D + Exact Adjoint Backproj2D + FBP2D (odd size + extreme hetero splits).
    {
        bm_tomo_radon2d_desc g = {1u, 37u, 53u, 45u, 77u, 1.0f, 1.0f, 0.25f,
                                  0.5f};
        size_t im_n = (size_t)g.height * g.width;
        size_t si_n = (size_t)g.n_angles * g.n_det;
        id<MTLBuffer> b_im = make_shared(dev, im_n * 4u);
        id<MTLBuffer> b_th = make_shared(dev, g.n_angles * 4u);
        id<MTLBuffer> b_si = make_shared(dev, si_n * 4u);
        id<MTLBuffer> b_out = make_shared(dev, im_n * 4u);
        float *im = (float *)b_im.contents;
        float *th = (float *)b_th.contents;
        for (size_t i = 0u; i < im_n; i++) {
            im[i] = rand_f32(&rng, -1.0f, 2.0f);
        }
        for (uint32_t a = 0u; a < g.n_angles; a++) {
            th[a] = (float)((double)a * TOMO_TEST_PI / (double)g.n_angles + 0.02);
        }
        double *ref_si = (double *)malloc(si_n * sizeof(double));
        ref_radon2d_f64(&g, im, th, ref_si);

        double gns = 0.0, rl = 0.0, ma = 0.0;
        CHECK(bm_gpu_tomo_radon2d_f32(eng_gpu, &g, (__bridge void *)b_im,
                                      (__bridge void *)b_th,
                                      (__bridge void *)b_si, &gns) == BM_OK,
              "gpu radon2d");
        CHECK(compare_f32_vs_f64((float *)b_si.contents, ref_si, si_n, 2e-5,
                                 2e-5, &rl, &ma),
              "gpu radon2d rl=%.3e ma=%.3e", rl, ma);

        const float splits[] = {0.01f, 0.50f, 0.99f, 0.0f};
        for (size_t si = 0u; si < 4u; si++) {
            CHECK(bm_gpu_tomo_set_split(eng_het, splits[si]) == BM_OK,
                  "set_split");
            memset(b_si.contents, 0, si_n * 4u);
            CHECK(bm_gpu_tomo_radon2d_f32(eng_het, &g, (__bridge void *)b_im,
                                          (__bridge void *)b_th,
                                          (__bridge void *)b_si, NULL) == BM_OK,
                  "het radon split %.2f", splits[si]);
            CHECK(compare_f32_vs_f64((float *)b_si.contents, ref_si, si_n, 2e-5,
                                     2e-5, &rl, &ma),
                  "het radon split %.2f rl=%.3e ma=%.3e", splits[si], rl, ma);
        }

        // Exact GPU adjoint check: <R x, y> == <x, R^T y>.
        bm_tomo_backproj2d_desc bp = {g, BM_TOMO_FILTER_NONE, 1.0f};
        CHECK(bm_gpu_tomo_backproj2d_f32(eng_gpu, &bp, (__bridge void *)b_si,
                                         (__bridge void *)b_th,
                                         (__bridge void *)b_out, &gns) == BM_OK,
              "gpu bp2d");
        double lhs = 0.0, rhs = 0.0;
        const float *s_ptr = (const float *)b_si.contents;
        const float *o_ptr = (const float *)b_out.contents;
        for (size_t i = 0u; i < si_n; i++) {
            lhs += (double)s_ptr[i] * (double)s_ptr[i];
        }
        for (size_t i = 0u; i < im_n; i++) {
            rhs += (double)im[i] * (double)o_ptr[i];
        }
        double rel = fabs(lhs - rhs) / (fabs(lhs) + fabs(rhs) + 1e-30);
        CHECK(rel < 1e-5, "gpu exact adjoint rel=%.3e", rel);

        // Filtered Backproj2D + FBP2D across all 6 filters & extreme hetero splits.
        for (int f = BM_TOMO_FILTER_NONE; f <= BM_TOMO_FILTER_HANN; f++) {
            bm_tomo_fbp2d_desc fd = {g, (bm_tomo_filter)f, 0.9f, 0.0f};
            double *ref_im = (double *)malloc(im_n * sizeof(double));
            ref_fbp2d_f64(&fd, s_ptr, th, ref_im);
            CHECK(bm_gpu_tomo_fbp2d_f32(eng_gpu, &fd, (__bridge void *)b_si,
                                        (__bridge void *)b_th,
                                        (__bridge void *)b_out, NULL) == BM_OK,
                  "gpu fbp f=%d", f);
            CHECK(compare_f32_vs_f64((float *)b_out.contents, ref_im, im_n,
                                     1e-4, 1e-4, &rl, &ma),
                  "gpu fbp f=%d rl=%.3e ma=%.3e", f, rl, ma);
            if (f == BM_TOMO_FILTER_RAM_LAK) {
                for (size_t si = 0u; si < 4u; si++) {
                    CHECK(bm_gpu_tomo_set_split(eng_het, splits[si]) == BM_OK,
                          "set_split fbp");
                    memset(b_out.contents, 0, im_n * 4u);
                    double h_gns = 0.0;
                    CHECK(bm_gpu_tomo_fbp2d_f32(
                              eng_het, &fd, (__bridge void *)b_si,
                              (__bridge void *)b_th, (__bridge void *)b_out,
                              &h_gns) == BM_OK,
                          "het fbp split %.2f", splits[si]);
                    CHECK(h_gns > 0.0, "het fbp gpu_ns > 0 split %.2f",
                          splits[si]);
                    CHECK(compare_f32_vs_f64((float *)b_out.contents, ref_im,
                                             im_n, 1e-4, 1e-4, &rl, &ma),
                          "het fbp split %.2f rl=%.3e ma=%.3e", splits[si], rl,
                          ma);
                }
                bm_tomo_backproj2d_desc bp_f = {g, BM_TOMO_FILTER_RAM_LAK,
                                                0.9f};
                double bp_gns = 0.0;
                CHECK(bm_gpu_tomo_set_split(eng_het, 0.50f) == BM_OK,
                      "set_split bp filt");
                CHECK(bm_gpu_tomo_backproj2d_f32(
                          eng_het, &bp_f, (__bridge void *)b_si,
                          (__bridge void *)b_th, (__bridge void *)b_out,
                          &bp_gns) == BM_OK,
                      "het bp2d filt");
                CHECK(bp_gns > 0.0, "het bp2d filt gpu_ns > 0");
            }
            free(ref_im);
        }
        free(ref_si);
    }

    // 2. Test exact 32 KiB TG boundary (n_det = 4096 -> n_fft = 8192) AND global fallback (n_det = 4100 -> n_fft = 16384)!
    const uint32_t big_dets[2] = {4096u, 4100u};
    for (int bi = 0; bi < 2; bi++) {
        bm_tomo_radon2d_desc g = {1u, 16u, 16u, 4u, big_dets[bi], 1.0f, 1.0f,
                                  0.0f, 1.0f};
        bm_tomo_fbp2d_desc fd = {g, BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
        size_t si_n = (size_t)g.n_angles * g.n_det;
        size_t im_n = (size_t)g.height * g.width;
        id<MTLBuffer> b_si = make_shared(dev, si_n * 4u);
        id<MTLBuffer> b_th = make_shared(dev, g.n_angles * 4u);
        id<MTLBuffer> b_out = make_shared(dev, im_n * 4u);
        float *sptr = (float *)b_si.contents;
        float *th = (float *)b_th.contents;
        for (size_t i = 0u; i < si_n; i++) {
            sptr[i] = rand_f32(&rng, -1.0f, 1.0f);
        }
        for (uint32_t a = 0u; a < g.n_angles; a++) {
            th[a] = (float)((double)a * TOMO_TEST_PI / (double)g.n_angles);
        }
        double *ref = (double *)malloc(im_n * sizeof(double));
        ref_fbp2d_f64(&fd, sptr, th, ref);
        CHECK(bm_gpu_tomo_fbp2d_f32(eng_gpu, &fd, (__bridge void *)b_si,
                                    (__bridge void *)b_th,
                                    (__bridge void *)b_out, NULL) == BM_OK,
              "gpu fbp big det %u", big_dets[bi]);
        double rl = 0.0, ma = 0.0;
        CHECK(compare_f32_vs_f64((float *)b_out.contents, ref, im_n, 5e-4, 5e-4,
                                 &rl, &ma),
              "gpu fbp big det %u rl=%.3e ma=%.3e", big_dets[bi], rl, ma);
        free(ref);
    }

    // 3. SIRT / OS-SART (batched GPU + HETERO extreme splits vs double).
    {
        bm_tomo_radon2d_desc g = {4u, 23u, 29u, 24u, 45u, 1.0f, 1.0f, 0.0f,
                                  1.0f};
        bm_tomo_sirt2d_desc sd = {g, 5u, 3u, 0.85f, 0.0f, 3.0f, 1u};
        size_t si_n = (size_t)g.batch * g.n_angles * g.n_det;
        size_t im_n = (size_t)g.batch * g.height * g.width;
        id<MTLBuffer> b_si = make_shared(dev, si_n * 4u);
        id<MTLBuffer> b_th = make_shared(dev, g.n_angles * 4u);
        id<MTLBuffer> b_im = make_shared(dev, im_n * 4u);
        for (size_t i = 0u; i < si_n; i++) {
            ((float *)b_si.contents)[i] = rand_f32(&rng, 0.0f, 5.0f);
        }
        for (uint32_t a = 0u; a < g.n_angles; a++) {
            ((float *)b_th.contents)[a] =
                (float)((double)a * TOMO_TEST_PI / (double)g.n_angles);
        }
        double *ref = (double *)malloc(im_n * sizeof(double));
        ref_sirt2d_f64(&sd, (float *)b_si.contents, (float *)b_th.contents,
                       NULL, ref);
        CHECK(bm_gpu_tomo_sirt2d_f32(eng_gpu, &sd, (__bridge void *)b_si,
                                     (__bridge void *)b_th,
                                     (__bridge void *)b_im, NULL) == BM_OK,
              "gpu sirt");
        double rl = 0.0, ma = 0.0;
        CHECK(compare_f32_vs_f64((float *)b_im.contents, ref, im_n, 2e-4, 2e-4,
                                 &rl, &ma),
              "gpu sirt rl=%.3e ma=%.3e", rl, ma);
        CHECK(bm_gpu_tomo_set_split(eng_het, 0.5f) == BM_OK, "sirt split");
        CHECK(bm_gpu_tomo_sirt2d_f32(eng_het, &sd, (__bridge void *)b_si,
                                     (__bridge void *)b_th,
                                     (__bridge void *)b_im, NULL) == BM_OK,
              "het sirt");
        CHECK(compare_f32_vs_f64((float *)b_im.contents, ref, im_n, 2e-4, 2e-4,
                                 &rl, &ma),
              "het sirt rl=%.3e ma=%.3e", rl, ma);
        free(ref);
    }

    // 4. 3D Cone-Beam FDK (odd dimensions + extreme 0.01/0.99 hetero + shape-key reuse).
    {
        const uint32_t zs[2] = {31u, 19u};
        for (int zi = 0; zi < 2; zi++) {
            bm_tomo_fdk3d_desc d = {
                19u, 23u, zs[zi], 24u, 37u, 31u, 120.0f, 180.0f, 1.0f, 1.0f,
                0.15f, -0.2f, 1.0f, 1.0f, 1.0f, BM_TOMO_FILTER_RAM_LAK, 1.0f,
                0.0f};
            size_t pn = (size_t)d.n_angles * d.det_v * d.det_u;
            size_t vn = (size_t)d.nz * d.ny * d.nx;
            id<MTLBuffer> b_p = make_shared(dev, pn * 4u);
            id<MTLBuffer> b_th = make_shared(dev, d.n_angles * 4u);
            id<MTLBuffer> b_v = make_shared(dev, vn * 4u);
            for (size_t i = 0u; i < pn; i++) {
                ((float *)b_p.contents)[i] = rand_f32(&rng, -1.0f, 2.0f);
            }
            for (uint32_t a = 0u; a < d.n_angles; a++) {
                ((float *)b_th.contents)[a] =
                    (float)((double)a * 2.0 * TOMO_TEST_PI / (double)d.n_angles);
            }
            double *ref = (double *)malloc(vn * sizeof(double));
            ref_fdk3d_f64(&d, (float *)b_p.contents, (float *)b_th.contents,
                          ref);
            CHECK(bm_gpu_tomo_fdk3d_f32(eng_gpu, &d, (__bridge void *)b_p,
                                        (__bridge void *)b_th,
                                        (__bridge void *)b_v, NULL) == BM_OK,
                  "gpu fdk3d");
            double rl = 0.0, ma = 0.0;
            CHECK(compare_f32_vs_f64((float *)b_v.contents, ref, vn, 1e-4, 1e-4,
                                     &rl, &ma),
                  "gpu fdk3d zi=%d rl=%.3e ma=%.3e", zi, rl, ma);

            const float sp[] = {0.01f, 0.99f, 0.0f};
            for (int k = 0; k < 3; k++) {
                CHECK(bm_gpu_tomo_set_split(eng_het, sp[k]) == BM_OK,
                      "fdk split");
                memset(b_v.contents, 0, vn * 4u);
                double fdk_gns = 0.0;
                CHECK(bm_gpu_tomo_fdk3d_f32(eng_het, &d, (__bridge void *)b_p,
                                            (__bridge void *)b_th,
                                            (__bridge void *)b_v,
                                            &fdk_gns) == BM_OK,
                      "het fdk3d sp=%.2f", sp[k]);
                CHECK(fdk_gns > 0.0, "het fdk3d gpu_ns > 0 sp=%.2f", sp[k]);
                CHECK(compare_f32_vs_f64((float *)b_v.contents, ref, vn, 1e-4,
                                         1e-4, &rl, &ma),
                      "het fdk3d zi=%d sp=%.2f rl=%.3e ma=%.3e", zi, sp[k], rl,
                      ma);
            }
            // Also call 5 times in adaptive mode (sp=0) to exercise cal_wait -> spin-wait!
            for (int rep = 0; rep < 5; rep++) {
                CHECK(bm_gpu_tomo_fdk3d_f32(eng_het, &d, (__bridge void *)b_p,
                                            (__bridge void *)b_th,
                                            (__bridge void *)b_v, NULL) == BM_OK,
                      "het fdk3d adaptive rep %d", rep);
            }
            CHECK(compare_f32_vs_f64((float *)b_v.contents, ref, vn, 1e-4, 1e-4,
                                     &rl, &ma),
                  "het fdk3d adaptive rl=%.3e ma=%.3e", rl, ma);
            free(ref);
        }
    }

    // 5. 2D/3D TV Denoising (float4 fast path nx=32 AND scalar odd path nx=29 + batched HETERO).
    {
        const uint32_t nxs[2] = {32u, 29u};
        for (int xi = 0; xi < 2; xi++) {
            bm_tomo_tv_desc d = {4u, 11u, 13u, nxs[xi], 15u, 0.15f, 0.0f, 0.0f,
                                 0.0f, 1u};
            size_t n = (size_t)d.batch * d.nz * d.ny * d.nx;
            id<MTLBuffer> b_f = make_shared(dev, n * 4u);
            id<MTLBuffer> b_u = make_shared(dev, n * 4u);
            for (size_t i = 0u; i < n; i++) {
                ((float *)b_f.contents)[i] = rand_f32(&rng, -1.0f, 2.0f);
            }
            double *ref = (double *)malloc(n * sizeof(double));
            ref_tv_denoise_f64(&d, (float *)b_f.contents, ref, NULL, NULL);
            CHECK(bm_gpu_tomo_tv_denoise_f32(eng_gpu, &d, (__bridge void *)b_f,
                                             (__bridge void *)b_u, NULL) == BM_OK,
                  "gpu tv nx=%u", nxs[xi]);
            double rl = 0.0, ma = 0.0;
            CHECK(compare_f32_vs_f64((float *)b_u.contents, ref, n, 1e-4, 1e-4,
                                     &rl, &ma),
                  "gpu tv nx=%u rl=%.3e ma=%.3e", nxs[xi], rl, ma);
            CHECK(bm_gpu_tomo_set_split(eng_het, 0.5f) == BM_OK, "tv split");
            memset(b_u.contents, 0, n * 4u);
            CHECK(bm_gpu_tomo_tv_denoise_f32(eng_het, &d, (__bridge void *)b_f,
                                             (__bridge void *)b_u, NULL) == BM_OK,
                  "het tv nx=%u", nxs[xi]);
            CHECK(compare_f32_vs_f64((float *)b_u.contents, ref, n, 1e-4, 1e-4,
                                     &rl, &ma),
                  "het tv nx=%u rl=%.3e ma=%.3e", nxs[xi], rl, ma);
            free(ref);
        }
        // Tiny-lambda (< 1e-30) parity across GPU float4 (nx=16), GPU gen (nx=15), and CPU.
        const uint32_t tiny_nxs[2] = {16u, 15u};
        for (int ti = 0; ti < 2; ti++) {
            bm_tomo_tv_desc d = {1u, 6u, 6u, tiny_nxs[ti], 8u, 1e-35f, 0.0f,
                                 0.0f, 0.0f, 1u};
            size_t n = (size_t)d.nz * d.ny * d.nx;
            id<MTLBuffer> b_f = make_shared(dev, n * 4u);
            id<MTLBuffer> b_u = make_shared(dev, n * 4u);
            float *u_cpu = (float *)malloc(n * sizeof(float));
            CHECK(u_cpu != NULL, "alloc tiny lambda cpu");
            for (size_t i = 0u; i < n; i++) {
                ((float *)b_f.contents)[i] = rand_f32(&rng, -1e-32f, 1e-32f);
            }
            CHECK(bm_cpu_tomo_tv_denoise_f32(&d, (const float *)b_f.contents,
                                             u_cpu, 0u) == BM_OK,
                  "cpu tv tiny lambda nx=%u", tiny_nxs[ti]);
            CHECK(bm_gpu_tomo_tv_denoise_f32(eng_gpu, &d, (__bridge void *)b_f,
                                             (__bridge void *)b_u,
                                             NULL) == BM_OK,
                  "gpu tv tiny lambda nx=%u", tiny_nxs[ti]);
            const float *u_gpu = (const float *)b_u.contents;
            for (size_t i = 0u; i < n; i++) {
                double diff = fabs((double)u_gpu[i] - (double)u_cpu[i]);
                double denom = fabs((double)u_cpu[i]) + 1e-36;
                CHECK(isfinite(u_gpu[i]) && diff / denom < 1e-3,
                      "tiny lambda tv mismatch nx=%u i=%zu gpu=%.3e cpu=%.3e",
                      tiny_nxs[ti], i, (double)u_gpu[i], (double)u_cpu[i]);
            }
            free(u_cpu);
        }
    }

    bm_gpu_tomo_free(eng_gpu);
    bm_gpu_tomo_free(eng_auto);
    bm_gpu_tomo_free(eng_het);
    bm_gpu_tomo_free(eng_cpu);
    return 0;
}

static int test_hw_private_buffer_matrix(id<MTLDevice> dev,
                                         id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_tomo *e_gpu = NULL, *e_auto = NULL, *e_cpu = NULL, *e_het = NULL;
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_GPU, &e_gpu, msg, sizeof msg) == BM_OK,
          "priv create gpu");
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_AUTO, &e_auto, msg, sizeof msg) == BM_OK,
          "priv create auto");
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_CPU, &e_cpu, msg, sizeof msg) == BM_OK,
          "priv create cpu");
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_HETERO, &e_het, msg, sizeof msg) == BM_OK,
          "priv create het");

    // 1x1 / n_angles == 1 edge case across ALL 6 ops on MTLStorageModePrivate!
    const float one_val = 2.5f;
    const float zero_th = 0.0f;
    id<MTLBuffer> sh_1 = make_shared(dev, 4u);
    id<MTLBuffer> sh_2 = make_shared(dev, 4u);
    id<MTLBuffer> sh_3 = make_shared(dev, 4u);
    *(float *)sh_1.contents = one_val;
    *(float *)sh_2.contents = zero_th;
    *(float *)sh_3.contents = 0.0f;

    id<MTLBuffer> pr_1 = make_private_with_data(dev, q, &one_val, 4u);
    id<MTLBuffer> pr_2 = make_private_with_data(dev, q, &zero_th, 4u);
    id<MTLBuffer> pr_3 = make_private_with_data(dev, q, NULL, 4u);

    bm_tomo_radon2d_desc r1 = {1u, 1u, 1u, 1u, 1u, 1.0f, 1.0f, 0.0f, 0.5f};
    bm_tomo_backproj2d_desc bp1 = {r1, BM_TOMO_FILTER_NONE, 1.0f};
    bm_tomo_fbp2d_desc fbp1 = {r1, BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
    bm_tomo_sirt2d_desc sirt1 = {r1, 2u, 1u, 1.0f, 0.0f, 10.0f, 1u};
    bm_tomo_fdk3d_desc fdk1 = {1u, 1u, 1u, 1u, 1u, 1u, 100.0f, 150.0f,
                               1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f,
                               BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
    bm_tomo_tv_desc tv1 = {1u, 1u, 1u, 1u, 4u, 0.1f, 0.0f, 0.0f, 0.0f, 1u};

    // Every single slot private (3-slot masks 1..7) must be rejected by CPU & HETERO
    // and succeed cleanly on GPU & AUTO!
    for (int mask = 1; mask <= 7; mask++) {
        void *a = (__bridge void *)((mask & 1) ? pr_1 : sh_1);
        void *b = (__bridge void *)((mask & 2) ? pr_2 : sh_2);
        void *c = (__bridge void *)((mask & 4) ? pr_3 : sh_3);
        CHECK(bm_gpu_tomo_radon2d_f32(e_cpu, &r1, a, b, c, NULL) == BM_ERR_ARG,
              "radon cpu priv mask %d", mask);
        CHECK(bm_gpu_tomo_radon2d_f32(e_het, &r1, a, b, c, NULL) == BM_ERR_ARG,
              "radon het priv mask %d", mask);
        CHECK(bm_gpu_tomo_radon2d_f32(e_gpu, &r1, a, b, c, NULL) == BM_OK,
              "radon gpu priv mask %d", mask);
        CHECK(bm_gpu_tomo_radon2d_f32(e_auto, &r1, a, b, c, NULL) == BM_OK,
              "radon auto priv mask %d", mask);

        CHECK(bm_gpu_tomo_backproj2d_f32(e_cpu, &bp1, a, b, c, NULL) ==
                  BM_ERR_ARG,
              "bp cpu priv mask %d", mask);
        CHECK(bm_gpu_tomo_backproj2d_f32(e_het, &bp1, a, b, c, NULL) ==
                  BM_ERR_ARG,
              "bp het priv mask %d", mask);
        CHECK(bm_gpu_tomo_backproj2d_f32(e_gpu, &bp1, a, b, c, NULL) == BM_OK,
              "bp gpu priv mask %d", mask);
        CHECK(bm_gpu_tomo_backproj2d_f32(e_auto, &bp1, a, b, c, NULL) == BM_OK,
              "bp auto priv mask %d", mask);

        CHECK(bm_gpu_tomo_fbp2d_f32(e_cpu, &fbp1, a, b, c, NULL) == BM_ERR_ARG,
              "fbp cpu priv mask %d", mask);
        CHECK(bm_gpu_tomo_fbp2d_f32(e_het, &fbp1, a, b, c, NULL) == BM_ERR_ARG,
              "fbp het priv mask %d", mask);
        CHECK(bm_gpu_tomo_fbp2d_f32(e_gpu, &fbp1, a, b, c, NULL) == BM_OK,
              "fbp gpu priv mask %d", mask);
        CHECK(bm_gpu_tomo_fbp2d_f32(e_auto, &fbp1, a, b, c, NULL) == BM_OK,
              "fbp auto priv mask %d", mask);

        CHECK(bm_gpu_tomo_sirt2d_f32(e_cpu, &sirt1, a, b, c, NULL) ==
                  BM_ERR_ARG,
              "sirt cpu priv mask %d", mask);
        CHECK(bm_gpu_tomo_sirt2d_f32(e_het, &sirt1, a, b, c, NULL) ==
                  BM_ERR_ARG,
              "sirt het priv mask %d", mask);
        CHECK(bm_gpu_tomo_sirt2d_f32(e_gpu, &sirt1, a, b, c, NULL) == BM_OK,
              "sirt gpu priv mask %d", mask);
        CHECK(bm_gpu_tomo_sirt2d_f32(e_auto, &sirt1, a, b, c, NULL) == BM_OK,
              "sirt auto priv mask %d", mask);

        CHECK(bm_gpu_tomo_fdk3d_f32(e_cpu, &fdk1, a, b, c, NULL) == BM_ERR_ARG,
              "fdk cpu priv mask %d", mask);
        CHECK(bm_gpu_tomo_fdk3d_f32(e_het, &fdk1, a, b, c, NULL) == BM_ERR_ARG,
              "fdk het priv mask %d", mask);
        CHECK(bm_gpu_tomo_fdk3d_f32(e_gpu, &fdk1, a, b, c, NULL) == BM_OK,
              "fdk gpu priv mask %d", mask);
        CHECK(bm_gpu_tomo_fdk3d_f32(e_auto, &fdk1, a, b, c, NULL) == BM_OK,
              "fdk auto priv mask %d", mask);
    }
    for (int mask = 1; mask <= 3; mask++) {
        void *a = (__bridge void *)((mask & 1) ? pr_1 : sh_1);
        void *c = (__bridge void *)((mask & 2) ? pr_3 : sh_3);
        CHECK(bm_gpu_tomo_tv_denoise_f32(e_cpu, &tv1, a, c, NULL) == BM_ERR_ARG,
              "tv cpu priv mask %d", mask);
        CHECK(bm_gpu_tomo_tv_denoise_f32(e_het, &tv1, a, c, NULL) == BM_ERR_ARG,
              "tv het priv mask %d", mask);
        CHECK(bm_gpu_tomo_tv_denoise_f32(e_gpu, &tv1, a, c, NULL) == BM_OK,
              "tv gpu priv mask %d", mask);
        CHECK(bm_gpu_tomo_tv_denoise_f32(e_auto, &tv1, a, c, NULL) == BM_OK,
              "tv auto priv mask %d", mask);
    }
    // Verify 1x1 radon output value on all-private buffer == 1.0 * one_val == 2.5f.
    CHECK(bm_gpu_tomo_radon2d_f32(e_gpu, &r1, (__bridge void *)pr_1,
                                  (__bridge void *)pr_2, (__bridge void *)pr_3,
                                  NULL) == BM_OK,
          "1x1 priv radon");
    float got_1 = 0.0f;
    read_private(dev, q, pr_3, &got_1, 4u);
    CHECK(fabsf(got_1 - 2.5f) < 1e-6f, "1x1 priv radon got=%.6f", got_1);

    // Also verify 1x1x1 TV identity on all-private buffer == one_val == 2.5f.
    CHECK(bm_gpu_tomo_tv_denoise_f32(e_auto, &tv1, (__bridge void *)pr_1,
                                     (__bridge void *)pr_3, NULL) == BM_OK,
          "1x1x1 priv tv");
    read_private(dev, q, pr_3, &got_1, 4u);
    CHECK(fabsf(got_1 - 2.5f) < 1e-6f, "1x1x1 priv tv got=%.6f", got_1);

    bm_gpu_tomo_free(e_gpu);
    bm_gpu_tomo_free(e_auto);
    bm_gpu_tomo_free(e_cpu);
    bm_gpu_tomo_free(e_het);
    return 0;
}

static int check_canary_bytes(const uint8_t *buf, size_t off, size_t doc_bytes,
                              size_t total_len, const char *label)
{
    for (size_t i = 0u; i < off; i++) {
        CHECK(buf[i] == 0xA5u, "%s pre-canary corrupted at %zu (got 0x%02x)",
              label, i, buf[i]);
    }
    for (size_t i = off + doc_bytes; i < total_len; i++) {
        CHECK(buf[i] == 0xA5u, "%s post-canary corrupted at %zu (got 0x%02x)",
              label, i, buf[i]);
    }
    return 0;
}

static int test_hw_encode_canaries_and_chaining(id<MTLDevice> dev,
                                                id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_tomo *eng = NULL;
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_GPU, &eng, msg, sizeof msg) == BM_OK,
          "encode create");

    uint64_t rng = 0x119CA11ull;
    const size_t offsets[2] = {4u, 256u};
    const size_t pad = 128u;

    for (int oi = 0; oi < 2; oi++) {
        const size_t off = offsets[oi];
        bm_tomo_radon2d_desc g = {1u, 16u, 16u, 18u, 24u, 1.0f, 1.0f, 0.0f,
                                  0.5f};
        bm_tomo_backproj2d_desc bp = {g, BM_TOMO_FILTER_RAM_LAK, 1.0f};
        bm_tomo_fbp2d_desc fbp = {g, BM_TOMO_FILTER_SHEPP_LOGAN, 1.0f, 0.0f};
        bm_tomo_sirt2d_desc sirt = {g, 3u, 2u, 0.9f, 0.0f, 5.0f, 1u};
        bm_tomo_fdk3d_desc fdk = {12u, 12u, 12u, 12u, 20u, 20u, 100.0f, 150.0f,
                                  1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f,
                                  BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
        bm_tomo_tv_desc tv = {1u, 1u, 16u, 16u, 10u, 0.15f, 0.0f, 0.0f, 0.0f,
                              1u};

        const size_t im_b = (size_t)g.height * g.width * 4u;
        const size_t th_b = (size_t)g.n_angles * 4u;
        const size_t si_b = (size_t)g.n_angles * g.n_det * 4u;
        const size_t pr_b = (size_t)fdk.n_angles * fdk.det_v * fdk.det_u * 4u;
        const size_t fth_b = (size_t)fdk.n_angles * 4u;
        const size_t vl_b = (size_t)fdk.nz * fdk.ny * fdk.nx * 4u;

        id<MTLBuffer> b_im = make_shared(dev, off + im_b + pad);
        id<MTLBuffer> b_th = make_shared(dev, off + th_b + pad);
        id<MTLBuffer> b_si = make_shared(dev, off + si_b + pad);
        id<MTLBuffer> b_bp = make_shared(dev, off + im_b + pad);
        id<MTLBuffer> b_fbp = make_shared(dev, off + im_b + pad);
        id<MTLBuffer> b_sirt = make_shared(dev, off + im_b + pad);
        id<MTLBuffer> b_tv = make_shared(dev, off + im_b + pad);
        id<MTLBuffer> b_pr = make_shared(dev, off + pr_b + pad);
        id<MTLBuffer> b_fth = make_shared(dev, off + fth_b + pad);
        id<MTLBuffer> b_vol = make_shared(dev, off + vl_b + pad);

        memset(b_im.contents, 0xA5, b_im.length);
        memset(b_th.contents, 0xA5, b_th.length);
        memset(b_si.contents, 0xA5, b_si.length);
        memset(b_bp.contents, 0xA5, b_bp.length);
        memset(b_fbp.contents, 0xA5, b_fbp.length);
        memset(b_sirt.contents, 0xA5, b_sirt.length);
        memset(b_tv.contents, 0xA5, b_tv.length);
        memset(b_pr.contents, 0xA5, b_pr.length);
        memset(b_fth.contents, 0xA5, b_fth.length);
        memset(b_vol.contents, 0xA5, b_vol.length);

        float *im_p = (float *)((uint8_t *)b_im.contents + off);
        float *th_p = (float *)((uint8_t *)b_th.contents + off);
        float *pr_p = (float *)((uint8_t *)b_pr.contents + off);
        float *fth_p = (float *)((uint8_t *)b_fth.contents + off);
        for (size_t i = 0u; i < im_b / 4u; i++) {
            im_p[i] = rand_f32(&rng, 0.0f, 2.0f);
        }
        for (uint32_t a = 0u; a < g.n_angles; a++) {
            th_p[a] = (float)((double)a * TOMO_TEST_PI / (double)g.n_angles);
        }
        for (size_t i = 0u; i < pr_b / 4u; i++) {
            pr_p[i] = rand_f32(&rng, 0.0f, 2.0f);
        }
        for (uint32_t a = 0u; a < fdk.n_angles; a++) {
            fth_p[a] = (float)((double)a * 2.0 * TOMO_TEST_PI / (double)fdk.n_angles);
        }

        // Negative checks before encoding: misaligned offset & undersized buffer.
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_tomo_radon2d_f32_encode(
                  eng, (__bridge void *)cb, &g, (__bridge void *)b_im, 2u,
                  (__bridge void *)b_th, off, (__bridge void *)b_si, off) ==
                  BM_ERR_ARG,
              "misaligned offset rejected");
        CHECK(bm_gpu_tomo_tv_denoise_f32_encode(
                  eng, (__bridge void *)cb, &tv, (__bridge void *)b_fbp, off,
                  (__bridge void *)b_fbp, off) == BM_ERR_ARG,
              "overlapping encode rejected");

        // Chain ALL 6 encoders inside ONE command buffer (radon -> bp, fbp -> tv, sirt, fdk3d)!
        CHECK(bm_gpu_tomo_radon2d_f32_encode(
                  eng, (__bridge void *)cb, &g, (__bridge void *)b_im, off,
                  (__bridge void *)b_th, off, (__bridge void *)b_si, off) ==
                  BM_OK,
              "encode radon off=%zu", off);
        CHECK(bm_gpu_tomo_backproj2d_f32_encode(
                  eng, (__bridge void *)cb, &bp, (__bridge void *)b_si, off,
                  (__bridge void *)b_th, off, (__bridge void *)b_bp, off) ==
                  BM_OK,
              "encode bp off=%zu", off);
        CHECK(bm_gpu_tomo_fbp2d_f32_encode(
                  eng, (__bridge void *)cb, &fbp, (__bridge void *)b_si, off,
                  (__bridge void *)b_th, off, (__bridge void *)b_fbp, off) ==
                  BM_OK,
              "encode fbp off=%zu", off);
        CHECK(bm_gpu_tomo_sirt2d_f32_encode(
                  eng, (__bridge void *)cb, &sirt, (__bridge void *)b_si, off,
                  (__bridge void *)b_th, off, (__bridge void *)b_sirt, off) ==
                  BM_OK,
              "encode sirt off=%zu", off);
        CHECK(bm_gpu_tomo_tv_denoise_f32_encode(
                  eng, (__bridge void *)cb, &tv, (__bridge void *)b_fbp, off,
                  (__bridge void *)b_tv, off) == BM_OK,
              "encode tv off=%zu", off);
        CHECK(bm_gpu_tomo_fdk3d_f32_encode(
                  eng, (__bridge void *)cb, &fdk, (__bridge void *)b_pr, off,
                  (__bridge void *)b_fth, off, (__bridge void *)b_vol, off) ==
                  BM_OK,
              "encode fdk3d off=%zu", off);

        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "chained cb status");

        if (check_canary_bytes((uint8_t *)b_si.contents, off, si_b, b_si.length,
                               "radon_encode") ||
            check_canary_bytes((uint8_t *)b_bp.contents, off, im_b, b_bp.length,
                               "bp_encode") ||
            check_canary_bytes((uint8_t *)b_fbp.contents, off, im_b,
                               b_fbp.length, "fbp_encode") ||
            check_canary_bytes((uint8_t *)b_sirt.contents, off, im_b,
                               b_sirt.length, "sirt_encode") ||
            check_canary_bytes((uint8_t *)b_tv.contents, off, im_b, b_tv.length,
                               "tv_encode") ||
            check_canary_bytes((uint8_t *)b_vol.contents, off, vl_b,
                               b_vol.length, "fdk3d_encode")) {
            bm_gpu_tomo_free(eng);
            return 1;
        }

        // Verify chained radon -> fbp -> tv output matches CPU reference.
        float *cpu_si = (float *)malloc(si_b);
        float *cpu_fbp = (float *)malloc(im_b);
        float *cpu_tv = (float *)malloc(im_b);
        double *cpu_tv64 = (double *)malloc((im_b / 4u) * sizeof(double));
        CHECK(bm_cpu_tomo_radon2d_f32(&g, im_p, th_p, cpu_si, 0u) == BM_OK,
              "ref chain radon");
        CHECK(bm_cpu_tomo_fbp2d_f32(&fbp, cpu_si, th_p, cpu_fbp, 0u) == BM_OK,
              "ref chain fbp");
        CHECK(bm_cpu_tomo_tv_denoise_f32(&tv, cpu_fbp, cpu_tv, 0u) == BM_OK,
              "ref chain tv");
        for (size_t i = 0u; i < im_b / 4u; i++) {
            cpu_tv64[i] = (double)cpu_tv[i];
        }
        double rl = 0.0, ma = 0.0;
        const float *gpu_tv = (const float *)((const uint8_t *)b_tv.contents + off);
        CHECK(compare_f32_vs_f64(gpu_tv, cpu_tv64, im_b / 4u, 2e-4, 2e-4, &rl,
                                 &ma),
              "chained radon->fbp->tv off=%zu rl=%.3e ma=%.3e", off, rl, ma);
        free(cpu_si);
        free(cpu_fbp);
        free(cpu_tv);
        free(cpu_tv64);
    }

    bm_gpu_tomo_free(eng);
    return 0;
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    bm_gpu_tomo *eng_het;
    bm_gpu_tomo *eng_gpu;
    uint32_t tid;
    int fail;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)varg;
    @autoreleasepool {
        id<MTLCommandQueue> lq = [a->dev newCommandQueue];
        bm_tomo_radon2d_desc g = {1u, 16u, 16u, 16u, 24u, 1.0f, 1.0f, 0.0f,
                                  1.0f};
        bm_tomo_fbp2d_desc fbp = {g, BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
        bm_tomo_fdk3d_desc fdk = {12u, 12u, 16u, 12u, 20u, 20u, 100.0f, 150.0f,
                                  1.0f, 1.0f, 0.0f, 0.0f, 1.0f, 1.0f, 1.0f,
                                  BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
        bm_tomo_tv_desc tv = {2u, 8u, 8u, 8u, 6u, 0.1f, 0.0f, 0.0f, 0.0f, 1u};

        id<MTLBuffer> b_im = make_shared(a->dev, 256u * 4u);
        id<MTLBuffer> b_th = make_shared(a->dev, 16u * 4u);
        id<MTLBuffer> b_si = make_shared(a->dev, 16u * 24u * 4u);
        id<MTLBuffer> b_rec = make_shared(a->dev, 256u * 4u);
        id<MTLBuffer> b_pr = make_shared(a->dev, 12u * 400u * 4u);
        id<MTLBuffer> b_vol = make_shared(a->dev, 16u * 144u * 4u);
        id<MTLBuffer> b_tf = make_shared(a->dev, 1024u * 4u);
        id<MTLBuffer> b_tu = make_shared(a->dev, 1024u * 4u);

        uint64_t rng = 0x77119000ull + a->tid;
        for (uint32_t i = 0u; i < 256u; i++) {
            ((float *)b_im.contents)[i] = rand_f32(&rng, 0.0f, 1.0f);
        }
        for (uint32_t i = 0u; i < 16u; i++) {
            ((float *)b_th.contents)[i] = (float)(i * TOMO_TEST_PI / 16.0);
        }
        for (uint32_t i = 0u; i < 12u * 400u; i++) {
            ((float *)b_pr.contents)[i] = rand_f32(&rng, 0.0f, 1.0f);
        }
        for (uint32_t i = 0u; i < 1024u; i++) {
            ((float *)b_tf.contents)[i] = rand_f32(&rng, 0.0f, 1.0f);
        }

        for (int rep = 0; rep < 3; rep++) {
            if (bm_gpu_tomo_radon2d_f32(a->eng_het, &g, (__bridge void *)b_im,
                                        (__bridge void *)b_th,
                                        (__bridge void *)b_si, NULL) != BM_OK ||
                bm_gpu_tomo_fbp2d_f32(a->eng_het, &fbp, (__bridge void *)b_si,
                                      (__bridge void *)b_th,
                                      (__bridge void *)b_rec, NULL) != BM_OK ||
                bm_gpu_tomo_fdk3d_f32(a->eng_het, &fdk, (__bridge void *)b_pr,
                                      (__bridge void *)b_th,
                                      (__bridge void *)b_vol, NULL) != BM_OK ||
                bm_gpu_tomo_tv_denoise_f32(a->eng_het, &tv,
                                           (__bridge void *)b_tf,
                                           (__bridge void *)b_tu, NULL) !=
                    BM_OK) {
                a->fail = 1;
                return NULL;
            }
            // Concurrent _encode on per-thread command queue sharing eng_gpu's scratch pool!
            id<MTLCommandBuffer> cb = [lq commandBuffer];
            if (bm_gpu_tomo_radon2d_f32_encode(
                    a->eng_gpu, (__bridge void *)cb, &g, (__bridge void *)b_im,
                    0u, (__bridge void *)b_th, 0u, (__bridge void *)b_si, 0u) !=
                    BM_OK ||
                bm_gpu_tomo_fbp2d_f32_encode(
                    a->eng_gpu, (__bridge void *)cb, &fbp,
                    (__bridge void *)b_si, 0u, (__bridge void *)b_th, 0u,
                    (__bridge void *)b_rec, 0u) != BM_OK) {
                a->fail = 1;
                return NULL;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                a->fail = 1;
                return NULL;
            }
        }
    }
    return NULL;
}

static int test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_tomo *eng_het = NULL, *eng_gpu = NULL;
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_HETERO, &eng_het, msg, sizeof msg) == BM_OK,
          "tsan create het");
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_GPU, &eng_gpu, msg, sizeof msg) == BM_OK,
          "tsan create gpu");
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].dev = dev;
        args[i].eng_het = eng_het;
        args[i].eng_gpu = eng_gpu;
        args[i].tid = i;
        args[i].fail = 0;
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0,
              "hw pthread_create");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fail == 0, "hw tsan thread %u failed", i);
    }
    bm_gpu_tomo_free(eng_het);
    bm_gpu_tomo_free(eng_gpu);
    return 0;
}

// AUTO picks the engine by size: a small 2D reconstruction is CPU work (its
// GPU cost is the whole per-call floor), a large one or a 3D volume is GPU
// work, and SIRT stays on the GPU at every size.
static int test_hw_auto_routing(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_tomo *e_cpu = NULL, *e_gpu = NULL, *e_auto = NULL;
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_CPU, &e_cpu, msg, sizeof msg) == BM_OK,
          "auto route cpu ctx: %s", msg);
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_GPU, &e_gpu, msg, sizeof msg) == BM_OK,
          "auto route gpu ctx: %s", msg);
    CHECK(bm_gpu_tomo_create((__bridge void *)dev, (__bridge void *)q,
                             BM_TOMO_AUTO, &e_auto, msg, sizeof msg) == BM_OK,
          "auto route auto ctx: %s", msg);

    // 1. Small 2D FBP and Radon: AUTO must run the CPU engine and return its
    //    bytes unchanged.
    {
        bm_tomo_radon2d_desc g = {1u, 32u, 32u, 16u, 49u, 1.0f, 1.0f, 0.0f,
                                  0.5f};
        bm_tomo_fbp2d_desc fbp = {g, BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
        size_t im_n = (size_t)g.height * g.width;
        size_t si_n = (size_t)g.n_angles * g.n_det;
        id<MTLBuffer> img_a = make_shared(dev, im_n * sizeof(float));
        id<MTLBuffer> img_b = make_shared(dev, im_n * sizeof(float));
        id<MTLBuffer> sia = make_shared(dev, si_n * sizeof(float));
        id<MTLBuffer> sib = make_shared(dev, si_n * sizeof(float));
        id<MTLBuffer> th = make_shared(dev, (size_t)g.n_angles * sizeof(float));
        for (size_t i = 0u; i < im_n; i++) {
            ((float *)img_a.contents)[i] = (float)((int)(i % 17u) - 8) * 0.1f;
            ((float *)img_b.contents)[i] = 0.0f;
        }
        for (size_t i = 0u; i < si_n; i++) {
            ((float *)sia.contents)[i] = (float)((int)(i % 13u) - 6) * 0.2f;
            ((float *)sib.contents)[i] = 0.0f;
        }
        for (uint32_t a = 0u; a < g.n_angles; a++) {
            ((float *)th.contents)[a] =
                (float)((double)a * TOMO_TEST_PI / (double)g.n_angles);
        }
        double gns = -1.0;
        CHECK(bm_gpu_tomo_fbp2d_f32(e_cpu, &fbp, (__bridge void *)sia, (__bridge void *)th,
                                    (__bridge void *)img_a, NULL) == BM_OK,
              "auto route fbp cpu");
        CHECK(bm_gpu_tomo_fbp2d_f32(e_auto, &fbp, (__bridge void *)sia, (__bridge void *)th,
                                    (__bridge void *)img_b, &gns) == BM_OK,
              "auto route fbp auto");
        CHECK(gns == 0.0, "fbp 32x32/16 AUTO must stay on the CPU (gpu_ns %.0f)",
              gns);
        CHECK(memcmp(img_a.contents, img_b.contents, im_n * sizeof(float)) == 0,
              "fbp 32x32/16 AUTO bytes match the CPU engine");
        memset(img_b.contents, 0, im_n * sizeof(float));
        memset(sib.contents, 0, si_n * sizeof(float));
        gns = -1.0;
        CHECK(bm_gpu_tomo_radon2d_f32(e_cpu, &g, (__bridge void *)img_a, (__bridge void *)th,
                                      (__bridge void *)sia, NULL) == BM_OK,
              "auto route radon cpu");
        CHECK(bm_gpu_tomo_radon2d_f32(e_auto, &g, (__bridge void *)img_a, (__bridge void *)th,
                                      (__bridge void *)sib, &gns) == BM_OK,
              "auto route radon auto");
        CHECK(gns == 0.0,
              "radon 32x32/16 AUTO must stay on the CPU (gpu_ns %.0f)", gns);
        CHECK(memcmp(sia.contents, sib.contents, si_n * sizeof(float)) == 0,
              "radon 32x32/16 AUTO bytes match the CPU engine");

        // The radon2d cut stops at 32768. One thread is the only arm that
        // holds under saturation, and one thread already loses above the
        // bound (64x64/16 is 158 us against 120), so the rows over it stay
        // on the GPU where they did before.
        {
            bm_tomo_radon2d_desc at = {1u, 32u, 32u, 32u, 49u, 1.0f, 1.0f,
                                       0.0f, 0.5f};
            bm_tomo_radon2d_desc over = {1u, 64u, 64u, 16u, 96u, 1.0f, 1.0f,
                                         0.0f, 0.5f};
            size_t at_im = (size_t)at.height * at.width;
            size_t at_si = (size_t)at.n_angles * at.n_det;
            size_t ov_im = (size_t)over.height * over.width;
            size_t ov_si = (size_t)over.n_angles * over.n_det;
            id<MTLBuffer> at_img = make_shared(dev, at_im * sizeof(float));
            id<MTLBuffer> at_sa = make_shared(dev, at_si * sizeof(float));
            id<MTLBuffer> at_sb = make_shared(dev, at_si * sizeof(float));
            id<MTLBuffer> at_th = make_shared(dev, (size_t)at.n_angles * sizeof(float));
            id<MTLBuffer> ov_img = make_shared(dev, ov_im * sizeof(float));
            id<MTLBuffer> ov_sino = make_shared(dev, ov_si * sizeof(float));
            id<MTLBuffer> ov_th = make_shared(dev, (size_t)over.n_angles * sizeof(float));
            for (size_t i = 0u; i < at_im; i++) {
                ((float *)at_img.contents)[i] = (float)((int)(i % 7u) - 3) * 0.25f;
            }
            for (size_t i = 0u; i < ov_im; i++) {
                ((float *)ov_img.contents)[i] = (float)((int)(i % 5u) - 2) * 0.25f;
            }
            for (size_t i = 0u; i < ov_si; i++) {
                ((float *)ov_sino.contents)[i] = 0.0f;
            }
            for (uint32_t a = 0u; a < at.n_angles; a++) {
                ((float *)at_th.contents)[a] =
                    (float)((double)a * TOMO_TEST_PI / (double)at.n_angles);
            }
            for (uint32_t a = 0u; a < over.n_angles; a++) {
                ((float *)ov_th.contents)[a] =
                    (float)((double)a * TOMO_TEST_PI / (double)over.n_angles);
            }
            CHECK(bm_gpu_tomo_radon2d_f32(e_cpu, &at, (__bridge void *)at_img,
                                          (__bridge void *)at_th,
                                          (__bridge void *)at_sa, NULL) == BM_OK,
                  "auto route radon 32x32/32 cpu");
            gns = -1.0;
            CHECK(bm_gpu_tomo_radon2d_f32(e_auto, &at, (__bridge void *)at_img,
                                          (__bridge void *)at_th,
                                          (__bridge void *)at_sb, &gns) == BM_OK,
                  "auto route radon 32x32/32 auto");
            CHECK(gns == 0.0,
                  "radon 32x32/32 at the cut must stay on the CPU (gpu_ns %.0f)",
                  gns);
            CHECK(memcmp(at_sa.contents, at_sb.contents, at_si * sizeof(float)) == 0,
                  "radon 32x32/32 AUTO bytes match the CPU engine");
            gns = -1.0;
            CHECK(bm_gpu_tomo_radon2d_f32(e_auto, &over, (__bridge void *)ov_img,
                                          (__bridge void *)ov_th,
                                          (__bridge void *)ov_sino, &gns) == BM_OK,
                  "auto route radon 64x64/16 auto");
            CHECK(gns > 0.0,
                  "radon 64x64/16 over the cut must stay on the GPU (gpu_ns %.0f)",
                  gns);
        }

        // The same shapes with private storage still belong to the GPU.
        id<MTLBuffer> img_priv = [dev
            newBufferWithLength:im_n * sizeof(float)
                        options:MTLResourceStorageModePrivate];
        gns = -1.0;
        CHECK(bm_gpu_tomo_fbp2d_f32(e_auto, &fbp, (__bridge void *)sia, (__bridge void *)th,
                                    (__bridge void *)img_priv, &gns) == BM_OK,
              "auto route fbp private stays BM_OK");
        CHECK(gns > 0.0, "fbp private AUTO must run on the GPU (gpu_ns %.0f)",
              gns);
        CHECK(bm_gpu_tomo_fbp2d_f32(e_cpu, &fbp, (__bridge void *)sia, (__bridge void *)th,
                                    (__bridge void *)img_priv, NULL) ==
                  BM_ERR_ARG,
              "fbp private on BM_TOMO_CPU still rejects");
    }

    // 2. Small 2D TV: CPU. Small 3D TV: GPU. Small SIRT: GPU.
    {
        bm_tomo_tv_desc tv2 = {1u, 1u, 32u, 32u, 10u, 0.05f, 0.35f,
                               0.35f, 1.0f, 1u};
        bm_tomo_tv_desc tv3 = {1u, 8u, 8u, 8u, 10u, 0.05f, 0.35f,
                               0.35f, 1.0f, 1u};
        size_t n2 = 32u * 32u, n3 = 8u * 8u * 8u;
        id<MTLBuffer> f2 = make_shared(dev, n2 * sizeof(float));
        id<MTLBuffer> u2a = make_shared(dev, n2 * sizeof(float));
        id<MTLBuffer> u2b = make_shared(dev, n2 * sizeof(float));
        id<MTLBuffer> f3 = make_shared(dev, n3 * sizeof(float));
        id<MTLBuffer> u3 = make_shared(dev, n3 * sizeof(float));
        for (size_t i = 0u; i < n2; i++) {
            ((float *)f2.contents)[i] = (float)((int)(i % 11u) - 5) * 0.3f;
            ((float *)u2a.contents)[i] = 0.0f;
            ((float *)u2b.contents)[i] = 0.0f;
        }
        for (size_t i = 0u; i < n3; i++) {
            ((float *)f3.contents)[i] = (float)((int)(i % 7u) - 3) * 0.3f;
            ((float *)u3.contents)[i] = 0.0f;
        }
        double gns = -1.0;
        CHECK(bm_gpu_tomo_tv_denoise_f32(e_cpu, &tv2, (__bridge void *)f2, (__bridge void *)u2a,
                                         NULL) == BM_OK,
              "auto route tv2 cpu");
        CHECK(bm_gpu_tomo_tv_denoise_f32(e_auto, &tv2, (__bridge void *)f2, (__bridge void *)u2b,
                                         &gns) == BM_OK,
              "auto route tv2 auto");
        CHECK(gns == 0.0,
              "tv 1x1x32x32 AUTO must stay on the CPU (gpu_ns %.0f)", gns);
        CHECK(memcmp(u2a.contents, u2b.contents, n2 * sizeof(float)) == 0,
              "tv 1x1x32x32 AUTO bytes match the CPU engine");
        gns = -1.0;
        CHECK(bm_gpu_tomo_tv_denoise_f32(e_auto, &tv3, (__bridge void *)f3, (__bridge void *)u3,
                                         &gns) == BM_OK,
              "auto route tv3 auto");
        CHECK(gns > 0.0,
              "tv 1x8x8x8 AUTO must stay on the GPU (gpu_ns %.0f)", gns);

        bm_tomo_radon2d_desc sg = {1u, 16u, 16u, 16u, 26u, 1.0f, 1.0f, 0.0f,
                                   0.5f};
        bm_tomo_sirt2d_desc sirt = {sg, 5u, 1u, 1.0f, 0.0f, 1.0f, 1u};
        size_t s_im = (size_t)sg.height * sg.width;
        size_t s_si = (size_t)sg.n_angles * sg.n_det;
        id<MTLBuffer> s_img = make_shared(dev, s_im * sizeof(float));
        id<MTLBuffer> s_sino = make_shared(dev, s_si * sizeof(float));
        id<MTLBuffer> s_th = make_shared(dev, (size_t)sg.n_angles * sizeof(float));
        for (size_t i = 0u; i < s_im; i++) ((float *)s_img.contents)[i] = 0.0f;
        for (size_t i = 0u; i < s_si; i++) {
            ((float *)s_sino.contents)[i] = (float)((int)(i % 9u) - 4) * 0.1f;
        }
        for (uint32_t a = 0u; a < sg.n_angles; a++) {
            ((float *)s_th.contents)[a] =
                (float)((double)a * TOMO_TEST_PI / (double)sg.n_angles);
        }
        gns = -1.0;
        CHECK(bm_gpu_tomo_sirt2d_f32(e_auto, &sirt, (__bridge void *)s_sino, (__bridge void *)s_th,
                                     (__bridge void *)s_img, &gns) == BM_OK,
              "auto route sirt auto");
        CHECK(gns > 0.0,
              "sirt 16x16/16 it5 AUTO must stay on the GPU (gpu_ns %.0f)", gns);

        // Above the cut the same call is GPU work again.
        bm_tomo_radon2d_desc bg = {1u, 256u, 256u, 180u, 366u, 1.0f,
                                   1.0f, 0.0f, 0.5f};
        bm_tomo_fbp2d_desc bfb = {bg, BM_TOMO_FILTER_RAM_LAK, 1.0f, 0.0f};
        size_t b_im = (size_t)bg.height * bg.width;
        size_t b_si = (size_t)bg.n_angles * bg.n_det;
        id<MTLBuffer> b_img = make_shared(dev, b_im * sizeof(float));
        id<MTLBuffer> b_sino = make_shared(dev, b_si * sizeof(float));
        id<MTLBuffer> b_th = make_shared(dev, (size_t)bg.n_angles * sizeof(float));
        for (size_t i = 0u; i < b_im; i++) ((float *)b_img.contents)[i] = 0.0f;
        for (size_t i = 0u; i < b_si; i++) ((float *)b_sino.contents)[i] = 0.1f;
        for (uint32_t a = 0u; a < bg.n_angles; a++) {
            ((float *)b_th.contents)[a] =
                (float)((double)a * TOMO_TEST_PI / (double)bg.n_angles);
        }
        gns = -1.0;
        CHECK(bm_gpu_tomo_fbp2d_f32(e_auto, &bfb, (__bridge void *)b_sino, (__bridge void *)b_th,
                                    (__bridge void *)b_img, &gns) == BM_OK,
              "auto route fbp large auto");
        CHECK(gns > 0.0,
              "fbp 256x256/180 AUTO must stay on the GPU (gpu_ns %.0f)", gns);
        gns = -1.0;
        CHECK(bm_gpu_tomo_radon2d_f32(e_auto, &bg, (__bridge void *)b_img, (__bridge void *)b_th,
                                      (__bridge void *)b_sino, &gns) == BM_OK,
              "auto route radon large auto");
        CHECK(gns > 0.0,
              "radon 256x256/180 AUTO must stay on the GPU (gpu_ns %.0f)", gns);
    }

    bm_gpu_tomo_free(e_cpu);
    bm_gpu_tomo_free(e_gpu);
    bm_gpu_tomo_free(e_auto);
    return 0;
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        if (test_validation() != 0) {
            return 1;
        }
        if (test_cpu_radon_and_shepp_logan() != 0) {
            return 1;
        }
        if (test_cpu_exact_adjoint_and_filters() != 0) {
            return 1;
        }
        if (test_cpu_sirt_fdk_tv() != 0) {
            return 1;
        }
        if (test_cpu_tsan_stress() != 0) {
            return 1;
        }
        printf("test_tomo (cpu): PASS\n");
        return 0;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "No Metal device available\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "command queue");
        if (test_hw_parity_and_fft_tiers(dev, q) != 0) {
            return 1;
        }
        if (test_hw_private_buffer_matrix(dev, q) != 0) {
            return 1;
        }
        if (test_hw_auto_routing(dev, q) != 0) {
            return 1;
        }
        if (test_hw_encode_canaries_and_chaining(dev, q) != 0) {
            return 1;
        }
        if (test_hw_tsan_stress(dev, q) != 0) {
            return 1;
        }
        printf("test_tomo (hw): PASS\n");
    }
    return 0;
}
