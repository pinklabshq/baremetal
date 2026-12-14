// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/img.h>
#include <baremetal/sme.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static size_t eb_of(bm_img_dtype dt)
{
    return dt == BM_IMG_U8 ? 1u : (dt == BM_IMG_F16 ? 2u : 4u);
}

static uint32_t stride_of(const bm_img_desc *d)
{
    return d->stride_elems == 0u ? d->width * d->channels : d->stride_elems;
}

static size_t bytes_of(const bm_img_desc *d)
{
    return (size_t)d->height * stride_of(d) * eb_of(d->dtype);
}

static float f16_to_f32(uint16_t b)
{
    __fp16 h;
    memcpy(&h, &b, sizeof h);
    return (float)h;
}

static uint16_t f32_to_f16(float v)
{
    __fp16 h = (__fp16)v;
    uint16_t b = 0u;
    memcpy(&b, &h, sizeof b);
    return b;
}

static double get_px_d(const void *buf, const bm_img_desc *d, uint32_t x,
                       uint32_t y, uint32_t c)
{
    size_t idx = (size_t)y * stride_of(d) + (size_t)x * d->channels + c;
    if (d->dtype == BM_IMG_U8) {
        return (double)((const uint8_t *)buf)[idx];
    }
    if (d->dtype == BM_IMG_F16) {
        return (double)f16_to_f32(((const uint16_t *)buf)[idx]);
    }
    return (double)((const float *)buf)[idx];
}

static void fill_image(void *buf, const bm_img_desc *d, uint64_t seed)
{
    memset(buf, 0xA5, bytes_of(d));
    uint32_t st = stride_of(d);
    for (uint32_t y = 0u; y < d->height; y++) {
        for (uint32_t x = 0u; x < d->width; x++) {
            for (uint32_t c = 0u; c < d->channels; c++) {
                uint64_t r = splitmix64(&seed);
                size_t idx = (size_t)y * st + (size_t)x * d->channels + c;
                if (d->dtype == BM_IMG_U8) {
                    ((uint8_t *)buf)[idx] = (uint8_t)(r & 255u);
                } else if (d->dtype == BM_IMG_F16) {
                    float v = ((float)((int32_t)(r & 1023u) - 512)) * 0.005f;
                    ((uint16_t *)buf)[idx] = f32_to_f16(v);
                } else {
                    float v = ((float)((int32_t)(r & 4095u) - 2048)) * 0.001f;
                    ((float *)buf)[idx] = v;
                }
            }
        }
    }
}

static int check_row_tail_canaries(const void *buf, const bm_img_desc *d)
{
    uint32_t st = stride_of(d);
    uint32_t active = d->width * d->channels;
    if (st <= active) {
        return 1;
    }
    size_t eb = eb_of(d->dtype);
    const uint8_t *p = (const uint8_t *)buf;
    for (uint32_t y = 0u; y < d->height; y++) {
        size_t lo = ((size_t)y * st + active) * eb;
        size_t hi = ((size_t)y * st + st) * eb;
        for (size_t i = lo; i < hi; i++) {
            if (p[i] != 0xA5u) {
                return 0;
            }
        }
    }
    return 1;
}

static int check_guard_band(const uint8_t *buf, size_t n)
{
    for (size_t i = 0u; i < n; i++) {
        if (buf[i] != 0xA5u) {
            return 0;
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// 100%-Element Pure-Double Reference Implementations
// ---------------------------------------------------------------------------

static void ref_gauss_weights(uint32_t r, float sigma, double *w)
{
    double sum = 0.0;
    double inv2s2 = 1.0 / (2.0 * (double)sigma * (double)sigma);
    for (int d = -(int)r; d <= (int)r; d++) {
        w[d + (int)r] = exp(-(double)(d * d) * inv2s2);
        sum += w[d + (int)r];
    }
    for (uint32_t i = 0u; i <= 2u * r; i++) {
        w[i] /= sum;
    }
}

static void ref_sep_conv2d(const bm_img_desc *sd, const void *src, uint32_t r,
                           const double *kx, const double *ky,
                           bm_img_border border, double *out, double *abs_bound)
{
    uint32_t w = sd->width, h = sd->height, ch = sd->channels;
    uint32_t klen = 2u * r + 1u;
    double *tmp = malloc((size_t)h * w * ch * sizeof(double));
    double *tabs = malloc((size_t)h * w * ch * sizeof(double));
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            for (uint32_t c = 0u; c < ch; c++) {
                double acc = 0.0, ab = 0.0;
                for (uint32_t j = 0u; j < klen; j++) {
                    int sx = (int)x - (int)r + (int)j;
                    double v = 0.0;
                    if (sx >= 0 && sx < (int)w) {
                        v = get_px_d(src, sd, (uint32_t)sx, y, c);
                    } else if (border == BM_IMG_BORDER_CLAMP) {
                        int cx = sx < 0 ? 0 : (int)w - 1;
                        v = get_px_d(src, sd, (uint32_t)cx, y, c);
                    }
                    acc += v * kx[j];
                    ab += fabs(v) * fabs(kx[j]);
                }
                size_t ti = ((size_t)y * w + x) * ch + c;
                tmp[ti] = acc;
                tabs[ti] = ab;
            }
        }
    }
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            for (uint32_t c = 0u; c < ch; c++) {
                double acc = 0.0, ab = 0.0;
                for (uint32_t j = 0u; j < klen; j++) {
                    int sy = (int)y - (int)r + (int)j;
                    double v = 0.0, va = 0.0;
                    if (sy >= 0 && sy < (int)h) {
                        size_t ti = ((size_t)sy * w + x) * ch + c;
                        v = tmp[ti];
                        va = tabs[ti];
                    } else if (border == BM_IMG_BORDER_CLAMP) {
                        int cy = sy < 0 ? 0 : (int)h - 1;
                        size_t ti = ((size_t)cy * w + x) * ch + c;
                        v = tmp[ti];
                        va = tabs[ti];
                    }
                    acc += v * ky[j];
                    ab += va * fabs(ky[j]);
                }
                size_t oi = ((size_t)y * w + x) * ch + c;
                out[oi] = acc;
                if (abs_bound != NULL) {
                    abs_bound[oi] = ab;
                }
            }
        }
    }
    free(tmp);
    free(tabs);
}

static void ref_bilateral(const bm_img_desc *sd, const void *src, uint32_t r,
                          float ss, float sr, bm_img_border border, double *out)
{
    uint32_t w = sd->width, h = sd->height, ch = sd->channels;
    double nss = -1.0 / (2.0 * (double)ss * (double)ss);
    double nsr = -1.0 / (2.0 * (double)sr * (double)sr);
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            double cp[4] = {0, 0, 0, 0};
            for (uint32_t c = 0u; c < ch; c++) {
                cp[c] = get_px_d(src, sd, x, y, c);
            }
            uint32_t fch = (ch == 4u) ? 3u : 1u;
            double sum[3] = {0, 0, 0};
            double ws = 0.0;
            for (int dy = -(int)r; dy <= (int)r; dy++) {
                int sy = (int)y + dy;
                int yz = (sy < 0 || sy >= (int)h) && border == BM_IMG_BORDER_ZERO;
                int csy = sy < 0 ? 0 : (sy >= (int)h ? (int)h - 1 : sy);
                for (int dx = -(int)r; dx <= (int)r; dx++) {
                    int sx = (int)x + dx;
                    int xz = yz || ((sx < 0 || sx >= (int)w) &&
                                    border == BM_IMG_BORDER_ZERO);
                    int csx = sx < 0 ? 0 : (sx >= (int)w ? (int)w - 1 : sx);
                    double q[3] = {0, 0, 0};
                    if (!xz) {
                        for (uint32_t c = 0u; c < fch; c++) {
                            q[c] = get_px_d(src, sd, (uint32_t)csx,
                                            (uint32_t)csy, c);
                        }
                    }
                    double dr2 = 0.0;
                    for (uint32_t c = 0u; c < fch; c++) {
                        double d = q[c] - cp[c];
                        dr2 += d * d;
                    }
                    double wt =
                        exp((double)(dx * dx + dy * dy) * nss + dr2 * nsr);
                    for (uint32_t c = 0u; c < fch; c++) {
                        sum[c] += q[c] * wt;
                    }
                    ws += wt;
                }
            }
            size_t oi = ((size_t)y * w + x) * ch;
            for (uint32_t c = 0u; c < fch; c++) {
                out[oi + c] = ws > 0.0 ? (sum[c] / ws) : 0.0;
            }
            if (ch == 4u) {
                out[oi + 3u] = cp[3];
            }
        }
    }
}

static double ref_res_w(double u, bm_img_interp interp)
{
    double au = fabs(u);
    if (interp == BM_IMG_INTERP_BICUBIC) {
        if (au < 1.0) {
            return (1.5 * au - 2.5) * au * au + 1.0;
        }
        if (au < 2.0) {
            return ((-0.5 * au + 2.5) * au - 4.0) * au + 2.0;
        }
        return 0.0;
    }
    if (au < 1e-12) {
        return 1.0;
    }
    if (au >= 3.0) {
        return 0.0;
    }
    double px = M_PI * au;
    double px3 = px / 3.0;
    return (sin(px) * sin(px3)) / (px * px3);
}

static void ref_resize(const bm_img_desc *sd, const void *src,
                       const bm_img_desc *dd, bm_img_interp interp, double *out)
{
    uint32_t sw = sd->width, sh = sd->height, dw = dd->width, dh = dd->height,
             ch = sd->channels;
    double *tmp = malloc((size_t)sh * dw * ch * sizeof(double));
    double rx = (double)sw / (double)dw;
    double fx = (interp == BM_IMG_INTERP_BILINEAR || rx <= 1.0) ? 1.0 : rx;
    double ax = (interp == BM_IMG_INTERP_BILINEAR)  ? 1.0
                : (interp == BM_IMG_INTERP_BICUBIC) ? 2.0
                                                    : 3.0;
    for (uint32_t y = 0u; y < sh; y++) {
        for (uint32_t dx = 0u; dx < dw; dx++) {
            double s = ((double)dx + 0.5) * rx - 0.5;
            if (interp == BM_IMG_INTERP_BILINEAR) {
                int t0 = (int)floor(s);
                double fr = s - (double)t0;
                int i0 = t0 < 0 ? 0 : (t0 >= (int)sw ? (int)sw - 1 : t0);
                int i1 =
                    t0 + 1 < 0 ? 0 : (t0 + 1 >= (int)sw ? (int)sw - 1 : t0 + 1);
                for (uint32_t c = 0u; c < ch; c++) {
                    tmp[((size_t)y * dw + dx) * ch + c] =
                        get_px_d(src, sd, (uint32_t)i0, y, c) * (1.0 - fr) +
                        get_px_d(src, sd, (uint32_t)i1, y, c) * fr;
                }
            } else {
                int t0 = (int)ceil(s - ax * fx), t1 = (int)floor(s + ax * fx);
                if (t1 < t0) {
                    t0 = t1 = (int)floor(s + 0.5);
                }
                double acc[4] = {0, 0, 0, 0}, ws = 0.0;
                for (int t = t0; t <= t1; t++) {
                    double w = ref_res_w((s - (double)t) / fx, interp);
                    ws += w;
                    int ix = t < 0 ? 0 : (t >= (int)sw ? (int)sw - 1 : t);
                    for (uint32_t c = 0u; c < ch; c++) {
                        acc[c] += get_px_d(src, sd, (uint32_t)ix, y, c) * w;
                    }
                }
                for (uint32_t c = 0u; c < ch; c++) {
                    tmp[((size_t)y * dw + dx) * ch + c] =
                        fabs(ws) > 1e-12 ? acc[c] / ws : 0.0;
                }
            }
        }
    }
    double ry = (double)sh / (double)dh;
    double fy = (interp == BM_IMG_INTERP_BILINEAR || ry <= 1.0) ? 1.0 : ry;
    for (uint32_t dy = 0u; dy < dh; dy++) {
        double s = ((double)dy + 0.5) * ry - 0.5;
        for (uint32_t dx = 0u; dx < dw; dx++) {
            if (interp == BM_IMG_INTERP_BILINEAR) {
                int t0 = (int)floor(s);
                double fr = s - (double)t0;
                int i0 = t0 < 0 ? 0 : (t0 >= (int)sh ? (int)sh - 1 : t0);
                int i1 =
                    t0 + 1 < 0 ? 0 : (t0 + 1 >= (int)sh ? (int)sh - 1 : t0 + 1);
                for (uint32_t c = 0u; c < ch; c++) {
                    out[((size_t)dy * dw + dx) * ch + c] =
                        tmp[((size_t)i0 * dw + dx) * ch + c] * (1.0 - fr) +
                        tmp[((size_t)i1 * dw + dx) * ch + c] * fr;
                }
            } else {
                int t0 = (int)ceil(s - ax * fy), t1 = (int)floor(s + ax * fy);
                if (t1 < t0) {
                    t0 = t1 = (int)floor(s + 0.5);
                }
                double acc[4] = {0, 0, 0, 0}, ws = 0.0;
                for (int t = t0; t <= t1; t++) {
                    double w = ref_res_w((s - (double)t) / fy, interp);
                    ws += w;
                    int iy = t < 0 ? 0 : (t >= (int)sh ? (int)sh - 1 : t);
                    for (uint32_t c = 0u; c < ch; c++) {
                        acc[c] += tmp[((size_t)iy * dw + dx) * ch + c] * w;
                    }
                }
                for (uint32_t c = 0u; c < ch; c++) {
                    out[((size_t)dy * dw + dx) * ch + c] =
                        fabs(ws) > 1e-12 ? acc[c] / ws : 0.0;
                }
            }
        }
    }
    free(tmp);
}

static void ref_sobel(const bm_img_desc *sd, const void *src,
                      bm_img_border border, double *out)
{
    uint32_t w = sd->width, h = sd->height, ch = sd->channels;
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            for (uint32_t c = 0u; c < ch; c++) {
                double p[3][3];
                for (int dy = -1; dy <= 1; dy++) {
                    int sy = (int)y + dy;
                    int yz = (sy < 0 || sy >= (int)h) &&
                             border == BM_IMG_BORDER_ZERO;
                    int csy = sy < 0 ? 0 : (sy >= (int)h ? (int)h - 1 : sy);
                    for (int dx = -1; dx <= 1; dx++) {
                        int sx = (int)x + dx;
                        int xz = yz || ((sx < 0 || sx >= (int)w) &&
                                        border == BM_IMG_BORDER_ZERO);
                        int csx =
                            sx < 0 ? 0 : (sx >= (int)w ? (int)w - 1 : sx);
                        p[dy + 1][dx + 1] =
                            xz ? 0.0
                               : get_px_d(src, sd, (uint32_t)csx, (uint32_t)csy,
                                          c);
                    }
                }
                double gx = (p[0][2] - p[0][0]) + 2.0 * (p[1][2] - p[1][0]) +
                            (p[2][2] - p[2][0]);
                double gy = (p[2][0] - p[0][0]) + 2.0 * (p[2][1] - p[0][1]) +
                            (p[2][2] - p[0][2]);
                out[((size_t)y * w + x) * ch + c] = sqrt(gx * gx + gy * gy);
            }
        }
    }
}

static void ref_histogram(const bm_img_desc *sd, const uint8_t *src,
                          uint32_t *hist)
{
    uint32_t st = stride_of(sd);
    memset(hist, 0, (size_t)sd->channels * 256u * sizeof(uint32_t));
    for (uint32_t y = 0u; y < sd->height; y++) {
        const uint8_t *row = src + (size_t)y * st;
        for (uint32_t x = 0u; x < sd->width; x++) {
            for (uint32_t c = 0u; c < sd->channels; c++) {
                hist[c * 256u + row[x * sd->channels + c]]++;
            }
        }
    }
}

static void ref_equalize(const bm_img_desc *sd, const uint8_t *src,
                         uint8_t *dst_packed)
{
    uint32_t hist[4u * 256u];
    ref_histogram(sd, src, hist);
    uint8_t lut[4][256];
    uint64_t total = (uint64_t)sd->width * sd->height;
    uint32_t eq_ch = (sd->channels == 4u) ? 3u : 1u;
    for (uint32_t c = 0u; c < eq_ch; c++) {
        uint64_t cdf[256], acc = 0u, cmin = 0u;
        int found = 0;
        for (uint32_t v = 0u; v < 256u; v++) {
            acc += hist[c * 256u + v];
            cdf[v] = acc;
            if (!found && acc > 0u) {
                cmin = acc;
                found = 1;
            }
        }
        for (uint32_t v = 0u; v < 256u; v++) {
            if (!found || total <= cmin) {
                lut[c][v] = (uint8_t)v;
            } else if (cdf[v] <= cmin) {
                lut[c][v] = 0u;
            } else {
                long q = lround(((double)(cdf[v] - cmin) * 255.0) /
                                (double)(total - cmin));
                lut[c][v] = (uint8_t)(q < 0 ? 0 : (q > 255 ? 255 : q));
            }
        }
    }
    uint32_t st = stride_of(sd);
    for (uint32_t y = 0u; y < sd->height; y++) {
        const uint8_t *sr = src + (size_t)y * st;
        uint8_t *dr = dst_packed + (size_t)y * sd->width * sd->channels;
        for (uint32_t x = 0u; x < sd->width; x++) {
            if (sd->channels == 4u) {
                dr[4 * x + 0] = lut[0][sr[4 * x + 0]];
                dr[4 * x + 1] = lut[1][sr[4 * x + 1]];
                dr[4 * x + 2] = lut[2][sr[4 * x + 2]];
                dr[4 * x + 3] = sr[4 * x + 3];
            } else {
                dr[x] = lut[0][sr[x]];
            }
        }
    }
}

// 100%-element accuracy checker against pure-double reference.
static int verify_img(const bm_img_desc *dd, const void *got, const double *ref,
                      const double *abs_bound, double acc_mult, int max_u8_lsb)
{
    uint32_t w = dd->width, h = dd->height, ch = dd->channels;
    if (!check_row_tail_canaries(got, dd)) {
        fprintf(stderr, "row-tail 0xA5 canary corrupted!\n");
        return 0;
    }
    const double u_f32 = ldexp(1.0, -24);
    const double u_f16 = ldexp(1.0, -11);
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x < w; x++) {
            for (uint32_t c = 0u; c < ch; c++) {
                size_t ri = ((size_t)y * w + x) * ch + c;
                double rv = ref[ri];
                double gv = get_px_d(got, dd, x, y, c);
                if (dd->dtype == BM_IMG_U8) {
                    double qr = floor(rv + 0.5);
                    if (qr < 0.0) qr = 0.0;
                    if (qr > 255.0) qr = 255.0;
                    int diff = abs((int)gv - (int)qr);
                    if (diff > max_u8_lsb) {
                        fprintf(stderr,
                                "U8 mismatch at (%u,%u,c=%u): got=%.0f ref=%.4f (q=%.0f) diff=%d > %d\n",
                                x, y, c, gv, rv, qr, diff, max_u8_lsb);
                        return 0;
                    }
                } else {
                    double ab = abs_bound != NULL ? abs_bound[ri] : fabs(rv);
                    double tol = acc_mult * u_f32 * (ab + 1.0);
                    if (dd->dtype == BM_IMG_F16) {
                        tol += 2.0 * u_f16 * fabs(rv) + 1e-4;
                    }
                    double err = fabs(gv - rv);
                    if (!isfinite(gv) || err > tol) {
                        fprintf(stderr,
                                "FP mismatch dt=%d at (%u,%u,c=%u): got=%.7g ref=%.7g err=%.3e tol=%.3e\n",
                                (int)dd->dtype, x, y, c, gv, rv, err, tol);
                        return 0;
                    }
                }
            }
        }
    }
    return 1;
}

// ---------------------------------------------------------------------------
// Non-HW Tests
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    CHECK(bm_img_desc_check(NULL) == BM_ERR_ARG);
    bm_img_desc bad = {BM_IMG_U8, 16, 16, 4, 0};
    CHECK(bm_img_desc_check(&bad) == BM_OK);
    bad.dtype = (bm_img_dtype)99;
    CHECK(bm_img_desc_check(&bad) == BM_ERR_ARG);
    bad.dtype = BM_IMG_F32;
    bad.channels = 3u;
    CHECK(bm_img_desc_check(&bad) == BM_ERR_ARG);
    bad.channels = 0u;
    CHECK(bm_img_desc_check(&bad) == BM_ERR_ARG);
    bad.channels = 4u;
    bad.width = 0u;
    CHECK(bm_img_desc_check(&bad) == BM_ERR_ARG);
    bad.width = 16u;
    bad.height = 0u;
    CHECK(bm_img_desc_check(&bad) == BM_ERR_ARG);
    bad.height = 16u;
    bad.stride_elems = 63u;
    CHECK(bm_img_desc_check(&bad) == BM_ERR_ARG);
    bad.stride_elems = 64u;
    CHECK(bm_img_desc_check(&bad) == BM_OK);
    bad.width = 0x40000001u;
    bad.stride_elems = 0u;
    CHECK(bm_img_desc_check(&bad) == BM_ERR_RANGE);

    bm_img_desc d = {BM_IMG_U8, 16, 16, 4, 0};
    bm_img_desc d2 = {BM_IMG_U8, 16, 17, 4, 0};
    bm_img_desc df16 = {BM_IMG_F16, 16, 16, 4, 0};
    bm_img_desc df32 = {BM_IMG_F32, 16, 16, 4, 0};
    uint8_t sbuf[16 * 16 * 4], dbuf[16 * 16 * 4];
    uint32_t hbuf[4 * 256];
    float k3[3] = {0.25f, 0.5f, 0.25f};
    float knan[3] = {0.25f, NAN, 0.25f};

    // Nulls, aliasing, invalid radii/sigmas/borders/interps/threads
    CHECK(bm_cpu_img_gaussian(NULL, sbuf, &d, dbuf, 1, 1.0f, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_gaussian(&d, NULL, &d, dbuf, 1, 1.0f, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_gaussian(&d, sbuf, &d, sbuf, 1, 1.0f, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_gaussian(&d, sbuf, &d, sbuf + 4, 1, 1.0f, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_gaussian(&d, sbuf, &d2, dbuf, 1, 1.0f, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_gaussian(&d, sbuf, &d, dbuf, 0, 1.0f, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_gaussian(&d, sbuf, &d, dbuf, BM_IMG_MAX_RADIUS + 1u, 1.0f, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_gaussian(&d, sbuf, &d, dbuf, 1, 0.0f, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_gaussian(&d, sbuf, &d, dbuf, 1, -1.0f, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_gaussian(&d, sbuf, &d, dbuf, 1, NAN, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_gaussian(&d, sbuf, &d, dbuf, 1, INFINITY, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_gaussian(&d, sbuf, &d, dbuf, 1, 1.0f, (bm_img_border)9, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_gaussian(&d, sbuf, &d, dbuf, 1, 1.0f, BM_IMG_BORDER_CLAMP, BM_SME_MAX_THREADS + 1u) == BM_ERR_RANGE);

    CHECK(bm_cpu_img_sep_conv2d(&d, sbuf, &d, dbuf, 1, NULL, k3, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_sep_conv2d(&d, sbuf, &d, dbuf, 1, knan, k3, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);

    CHECK(bm_cpu_img_bilateral(&df16, sbuf, &df16, dbuf, 1, 1.0f, 10.0f, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_bilateral(&d, sbuf, &d, dbuf, 0, 1.0f, 10.0f, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_bilateral(&d, sbuf, &d, dbuf, BM_IMG_MAX_BILATERAL_RADIUS + 1u, 1.0f, 10.0f, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_bilateral(&d, sbuf, &d, dbuf, 1, 1.0f, 0.0f, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);

    CHECK(bm_cpu_img_resize(&d, sbuf, &d, dbuf, (bm_img_interp)7, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_resize(&d, sbuf, &df32, dbuf, BM_IMG_INTERP_BILINEAR, 0) == BM_ERR_ARG);

    CHECK(bm_cpu_img_sobel(&df16, sbuf, &df16, dbuf, BM_IMG_BORDER_CLAMP, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_histogram(&df32, sbuf, hbuf, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_histogram(&d, sbuf, NULL, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_histogram(&d, sbuf, (uint32_t *)sbuf, 0) == BM_ERR_ARG);
    CHECK(bm_cpu_img_equalize(&df32, sbuf, &df32, dbuf, 0) == BM_ERR_ARG);
}

static void test_cpu_exactness(void)
{
    const uint32_t shapes[][2] = {
        {1, 1}, {3, 5}, {17, 19}, {65, 63}, {131, 97}
    };
    const bm_img_dtype dts[3] = {BM_IMG_U8, BM_IMG_F16, BM_IMG_F32};
    const uint32_t chs[2] = {1u, 4u};
    const bm_img_border bds[2] = {BM_IMG_BORDER_CLAMP, BM_IMG_BORDER_ZERO};

    // 1. Gaussian & Asymmetric SepConv2D across odd/prime shapes & padded strides
    for (size_t si = 0; si < sizeof shapes / sizeof shapes[0]; si++) {
        uint32_t w = shapes[si][0], h = shapes[si][1];
        for (int di = 0; di < 3; di++) {
            for (int ci = 0; ci < 2; ci++) {
                uint32_t ch = chs[ci];
                uint32_t pad_s = (si & 1u) ? (w * ch + 3u) : 0u;
                uint32_t pad_d = (si & 1u) ? (w * ch + 5u) : 0u;
                bm_img_desc sd = {dts[di], w, h, ch, pad_s};
                bm_img_desc dd = {dts[di], w, h, ch, pad_d};
                void *src = malloc(bytes_of(&sd));
                void *dst = malloc(bytes_of(&dd));
                double *ref = malloc((size_t)w * h * ch * sizeof(double));
                double *ab = malloc((size_t)w * h * ch * sizeof(double));
                fill_image(src, &sd, 1000ull + si * 37 + di * 7 + ci);

                uint32_t rad = (si == 4) ? 13u : ((si == 3) ? 5u : 2u);
                float sigma = (float)rad * 0.6f;
                bm_img_border bd = bds[(si + di + ci) & 1];
                memset(dst, 0xA5, bytes_of(&dd));
                CHECK(bm_cpu_img_gaussian(&sd, src, &dd, dst, rad, sigma, bd,
                                          (si & 1u) ? 4u : 0u) == BM_OK);
                double wk[64];
                ref_gauss_weights(rad, sigma, wk);
                ref_sep_conv2d(&sd, src, rad, wk, wk, bd, ref, ab);
                CHECK(verify_img(&dd, dst, ref, ab, 64.0 * (2 * rad + 1), 1));

                // Asymmetric sep_conv2d (derivative/edge-like weights)
                if (si <= 3) {
                    float kx[15], ky[15];
                    double dkx[15], dky[15];
                    uint32_t ar = (si == 3) ? 7u : 2u;
                    for (uint32_t j = 0u; j <= 2u * ar; j++) {
                        kx[j] = ((float)j - (float)ar) * 0.125f + 0.05f;
                        ky[j] = ((float)(2u * ar - j) - (float)ar) * 0.1f + 0.1f;
                        dkx[j] = kx[j];
                        dky[j] = ky[j];
                    }
                    memset(dst, 0xA5, bytes_of(&dd));
                    CHECK(bm_cpu_img_sep_conv2d(&sd, src, &dd, dst, ar, kx, ky,
                                                bd, 0u) == BM_OK);
                    ref_sep_conv2d(&sd, src, ar, dkx, dky, bd, ref, ab);
                    CHECK(verify_img(&dd, dst, ref, ab, 64.0 * (2 * ar + 1), 1));
                }
                free(src);
                free(dst);
                free(ref);
                free(ab);
            }
        }
    }

    // 1b. F16 Large-Cancellation Trap (proves strict float32 accumulation!)
    {
        bm_img_desc d = {BM_IMG_F16, 17, 17, 4, 0};
        uint16_t *src = malloc(bytes_of(&d));
        uint16_t *dst = malloc(bytes_of(&d));
        for (size_t i = 0; i < 17u * 17u * 4u; i++) {
            src[i] = f32_to_f16((i % 2u == 0u) ? 2048.0f : 0.25f);
        }
        // Horizontal kernel [+1, +1, -1] at r=1: 2048 + 0.25 - 2048 = 0.25 exact in f32!
        float kx[3] = {1.0f, 1.0f, -1.0f};
        float ky[3] = {0.0f, 1.0f, 0.0f};
        CHECK(bm_cpu_img_sep_conv2d(&d, src, &d, dst, 1u, kx, ky,
                                    BM_IMG_BORDER_CLAMP, 0u) == BM_OK);
        // Check interior pixel (x=2, y=8): (2048 + 0.25 - 2048) if alternating across x!
        // Make row depend on x so x-1=2048, x=0.25, x+1=2048!
        for (uint32_t y = 0; y < 17; y++) {
            for (uint32_t x = 0; x < 17; x++) {
                float val = (x & 1u) ? 0.25f : 2048.0f;
                for (uint32_t c = 0; c < 4; c++) {
                    src[(y * 17u + x) * 4u + c] = f32_to_f16(val);
                }
            }
        }
        CHECK(bm_cpu_img_sep_conv2d(&d, src, &d, dst, 1u, kx, ky,
                                    BM_IMG_BORDER_CLAMP, 0u) == BM_OK);
        for (uint32_t y = 1; y < 16; y++) {
            for (uint32_t x = 1; x < 16; x += 2) {
                float got = f16_to_f32(dst[(y * 17u + x) * 4u]);
                CHECK(fabsf(got - 0.25f) < 1e-3f);
            }
        }
        free(src);
        free(dst);
    }

    // 2. Bilateral Filter (U8 & F32, C=1 & C=4 with alpha preservation, CLAMP & ZERO)
    for (size_t si = 0; si < 4; si++) {
        uint32_t w = shapes[si][0], h = shapes[si][1];
        bm_img_dtype bdt[2] = {BM_IMG_U8, BM_IMG_F32};
        for (int di = 0; di < 2; di++) {
            for (int ci = 0; ci < 2; ci++) {
                uint32_t ch = chs[ci];
                bm_img_desc sd = {bdt[di], w, h, ch, w * ch + 3u};
                bm_img_desc dd = {bdt[di], w, h, ch, w * ch + 5u};
                void *src = malloc(bytes_of(&sd));
                void *dst = malloc(bytes_of(&dd));
                double *ref = malloc((size_t)w * h * ch * sizeof(double));
                fill_image(src, &sd, 2000ull + si * 19 + di * 5 + ci);
                uint32_t r = (si == 3) ? 4u : 2u;
                float ss = 2.5f;
                float sr = (bdt[di] == BM_IMG_U8) ? 25.0f : 0.75f;
                bm_img_border bd = bds[(si + ci) & 1];
                memset(dst, 0xA5, bytes_of(&dd));
                CHECK(bm_cpu_img_bilateral(&sd, src, &dd, dst, r, ss, sr, bd,
                                           0u) == BM_OK);
                ref_bilateral(&sd, src, r, ss, sr, bd, ref);
                CHECK(verify_img(&dd, dst, ref, NULL, 256.0, 1));
                // Explicit alpha bit-exactness check
                if (ch == 4u) {
                    for (uint32_t y = 0; y < h; y++) {
                        for (uint32_t x = 0; x < w; x++) {
                            CHECK(get_px_d(dst, &dd, x, y, 3u) ==
                                  get_px_d(src, &sd, x, y, 3u));
                        }
                    }
                }
                free(src);
                free(dst);
                free(ref);
            }
        }
    }

    // 3. Resize (Bilinear, Bicubic, Lanczos-3 across up/down/extreme/odd)
    const uint32_t rpairs[][4] = {
        {1, 1, 7, 5}, {17, 19, 53, 47}, {65, 63, 19, 23}, {131, 97, 5, 7}
    };
    const bm_img_interp interps[3] = {
        BM_IMG_INTERP_BILINEAR, BM_IMG_INTERP_BICUBIC, BM_IMG_INTERP_LANCZOS3
    };
    for (size_t ri = 0; ri < 4; ri++) {
        for (int ii = 0; ii < 3; ii++) {
            for (int di = 0; di < 3; di++) {
                uint32_t ch = chs[(ri + ii + di) & 1];
                bm_img_desc sd = {dts[di], rpairs[ri][0], rpairs[ri][1], ch,
                                  rpairs[ri][0] * ch + 2u};
                bm_img_desc dd = {dts[di], rpairs[ri][2], rpairs[ri][3], ch,
                                  rpairs[ri][2] * ch + 3u};
                void *src = malloc(bytes_of(&sd));
                void *dst = malloc(bytes_of(&dd));
                double *ref =
                    malloc((size_t)dd.width * dd.height * ch * sizeof(double));
                fill_image(src, &sd, 3000ull + ri * 41 + ii * 11 + di);
                memset(dst, 0xA5, bytes_of(&dd));
                CHECK(bm_cpu_img_resize(&sd, src, &dd, dst, interps[ii], 0u) ==
                      BM_OK);
                ref_resize(&sd, src, &dd, interps[ii], ref);
                CHECK(verify_img(&dd, dst, ref, NULL, 1024.0, 1));
                free(src);
                free(dst);
                free(ref);
            }
        }
    }

    // 4. Sobel (U8 & F32, C=1 & C=4, CLAMP & ZERO)
    for (size_t si = 0; si < 4; si++) {
        uint32_t w = shapes[si][0], h = shapes[si][1];
        bm_img_dtype sdt[2] = {BM_IMG_U8, BM_IMG_F32};
        for (int di = 0; di < 2; di++) {
            for (int ci = 0; ci < 2; ci++) {
                uint32_t ch = chs[ci];
                bm_img_desc sd = {sdt[di], w, h, ch, w * ch + 3u};
                bm_img_desc dd = {sdt[di], w, h, ch, w * ch + 7u};
                void *src = malloc(bytes_of(&sd));
                void *dst = malloc(bytes_of(&dd));
                double *ref = malloc((size_t)w * h * ch * sizeof(double));
                fill_image(src, &sd, 4000ull + si * 23 + di * 3 + ci);
                bm_img_border bd = bds[(si + di) & 1];
                memset(dst, 0xA5, bytes_of(&dd));
                CHECK(bm_cpu_img_sobel(&sd, src, &dd, dst, bd, 0u) == BM_OK);
                ref_sobel(&sd, src, bd, ref);
                CHECK(verify_img(&dd, dst, ref, NULL, 128.0, 1));
                free(src);
                free(dst);
                free(ref);
            }
        }
    }

    // 5. Histogram & Equalize (PRNG, all-zero, constant-255, checkerboard, padded)
    for (int mode = 0; mode < 4; mode++) {
        for (int ci = 0; ci < 2; ci++) {
            uint32_t w = 131u, h = 97u, ch = chs[ci];
            bm_img_desc sd = {BM_IMG_U8, w, h, ch, w * ch + (mode & 1 ? 5u : 0u)};
            bm_img_desc dd = {BM_IMG_U8, w, h, ch, w * ch + 3u};
            uint8_t *src = malloc(bytes_of(&sd));
            uint8_t *dst = malloc(bytes_of(&dd));
            uint8_t *ref_eq = malloc((size_t)w * h * ch);
            memset(src, 0xA5, bytes_of(&sd));
            uint32_t st = stride_of(&sd);
            if (mode == 0) {
                fill_image(src, &sd, 5000ull + ci);
            } else {
                for (uint32_t y = 0; y < h; y++) {
                    for (uint32_t x = 0; x < w; x++) {
                        for (uint32_t c = 0; c < ch; c++) {
                            uint8_t v = (mode == 1) ? 0u
                                        : (mode == 2)
                                            ? 255u
                                            : (uint8_t)(((x ^ y) & 1u) ? 200u
                                                                       : 40u);
                            src[(size_t)y * st + x * ch + c] = v;
                        }
                    }
                }
            }
            uint32_t hgot[4 * 256], href[4 * 256];
            CHECK(bm_cpu_img_histogram(&sd, src, hgot, 0u) == BM_OK);
            ref_histogram(&sd, src, href);
            CHECK(memcmp(hgot, href, (size_t)ch * 256u * sizeof(uint32_t)) == 0);
            for (uint32_t c = 0; c < ch; c++) {
                uint64_t sum = 0u;
                for (uint32_t b = 0; b < 256u; b++) sum += hgot[c * 256u + b];
                CHECK(sum == (uint64_t)w * h);
            }

            memset(dst, 0xA5, bytes_of(&dd));
            CHECK(bm_cpu_img_equalize(&sd, src, &dd, dst, 0u) == BM_OK);
            CHECK(check_row_tail_canaries(dst, &dd));
            ref_equalize(&sd, src, ref_eq);
            uint32_t dst_st = stride_of(&dd);
            for (uint32_t y = 0; y < h; y++) {
                CHECK(memcmp(dst + (size_t)y * dst_st,
                             ref_eq + (size_t)y * w * ch, w * ch) == 0);
            }
            free(src);
            free(dst);
            free(ref_eq);
        }
    }

    // 6. Accelerate vImage Parity (Gaussian F32, Lanczos-3 Resize F32, Histogram, Equalize RGB)
    {
        uint32_t w = 96u, h = 64u;
        bm_img_desc df = {BM_IMG_F32, w, h, 4u, 0u};
        float *sf = malloc(bytes_of(&df));
        float *of = malloc(bytes_of(&df));
        float *vt = malloc(bytes_of(&df));
        float *vd = malloc(bytes_of(&df));
        fill_image(sf, &df, 6001ull);
        CHECK(bm_cpu_img_gaussian(&df, sf, &df, of, 5u, 1.7f,
                                  BM_IMG_BORDER_CLAMP, 0u) == BM_OK);
        double wk[11];
        float wf[11];
        ref_gauss_weights(5u, 1.7f, wk);
        for (int i = 0; i < 11; i++) wf[i] = (float)wk[i];
        float bg[4] = {0, 0, 0, 0};
        vImage_Buffer vs = {sf, h, w, w * 16}, vtb = {vt, h, w, w * 16},
                      vdb = {vd, h, w, w * 16};
        vImageConvolve_ARGBFFFF(&vs, &vtb, NULL, 0, 0, wf, 1, 11, bg,
                                kvImageEdgeExtend);
        vImageConvolve_ARGBFFFF(&vtb, &vdb, NULL, 0, 0, wf, 11, 1, bg,
                                kvImageEdgeExtend);
        double max_d = 0.0;
        for (size_t i = 0; i < (size_t)w * h * 4u; i++) {
            double d = fabs((double)of[i] - (double)vd[i]);
            if (d > max_d) max_d = d;
        }
        CHECK(max_d < 1e-5);

        // vImage Lanczos-3 resize parity
        bm_img_desc df_dst = {BM_IMG_F32, 48u, 32u, 4u, 0u};
        float *rs_o = malloc(bytes_of(&df_dst));
        float *rs_v = malloc(bytes_of(&df_dst));
        CHECK(bm_cpu_img_resize(&df, sf, &df_dst, rs_o, BM_IMG_INTERP_LANCZOS3,
                                0u) == BM_OK);
        vImage_Buffer rvd = {rs_v, 32u, 48u, 48u * 16u};
        vImageScale_ARGBFFFF(&vs, &rvd, NULL, kvImageNoFlags);
        double max_r = 0.0;
        for (size_t i = 0; i < 48u * 32u * 4u; i++) {
            double d = fabs((double)rs_o[i] - (double)rs_v[i]);
            if (d > max_r) max_r = d;
        }
        CHECK(max_r < 2e-2);
        free(rs_o);
        free(rs_v);
        free(sf);
        free(of);
        free(vt);
        free(vd);

        // vImage Histogram & Equalize parity
        bm_img_desc du = {BM_IMG_U8, w, h, 4u, 0u};
        uint8_t *su = malloc(bytes_of(&du));
        uint8_t *eu = malloc(bytes_of(&du));
        uint8_t *ev = malloc(bytes_of(&du));
        fill_image(su, &du, 6002ull);
        uint32_t hg[4 * 256];
        CHECK(bm_cpu_img_histogram(&du, su, hg, 0u) == BM_OK);
        vImage_Buffer vus = {su, h, w, w * 4u}, vud = {ev, h, w, w * 4u};
        vImagePixelCount hb[4][256];
        vImagePixelCount *hbp[4] = {hb[0], hb[1], hb[2], hb[3]};
        CHECK(vImageHistogramCalculation_ARGB8888(&vus, hbp, 0) ==
              kvImageNoError);
        for (uint32_t c = 0; c < 4u; c++) {
            for (uint32_t b = 0; b < 256u; b++) {
                CHECK(hg[c * 256u + b] == (uint32_t)hb[c][b]);
            }
        }
        CHECK(bm_cpu_img_equalize(&du, su, &du, eu, 0u) == BM_OK);
        CHECK(vImageEqualization_ARGB8888(&vus, &vud, 0) == kvImageNoError);
        int max_eq_diff = 0;
        for (size_t i = 0; i < (size_t)w * h; i++) {
            for (int c = 0; c < 3; c++) {
                int d = abs((int)eu[4 * i + c] - (int)ev[4 * i + c]);
                if (d > max_eq_diff) max_eq_diff = d;
            }
            CHECK(eu[4 * i + 3] == su[4 * i + 3]);
        }
        CHECK(max_eq_diff <= 1);
        free(su);
        free(eu);
        free(ev);
    }
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int ok;
} cpu_tsan_arg;

static void *cpu_tsan_thread(void *p)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)p;
    a->ok = 1;
    bm_img_desc du = {BM_IMG_U8, 65, 49, 4, 0};
    bm_img_desc df = {BM_IMG_F32, 65, 49, 4, 0};
    bm_img_desc dr = {BM_IMG_F32, 33, 25, 4, 0};
    uint8_t *su = malloc(bytes_of(&du));
    uint8_t *du_out = malloc(bytes_of(&du));
    float *sf = malloc(bytes_of(&df));
    float *df_out = malloc(bytes_of(&df));
    float *dr_out = malloc(bytes_of(&dr));
    fill_image(su, &du, 7000ull + a->tid);
    fill_image(sf, &df, 8000ull + a->tid);
    uint32_t hist[4 * 256];
    for (int it = 0; it < 4; it++) {
        uint32_t th = (it & 1) ? 0u : 2u;
        if (bm_cpu_img_gaussian(&df, sf, &df, df_out, 3u, 1.5f,
                                BM_IMG_BORDER_CLAMP, th) != BM_OK ||
            bm_cpu_img_bilateral(&du, su, &du, du_out, 2u, 2.0f, 20.0f,
                                 BM_IMG_BORDER_CLAMP, th) != BM_OK ||
            bm_cpu_img_resize(&df, sf, &dr, dr_out, BM_IMG_INTERP_LANCZOS3,
                              th) != BM_OK ||
            bm_cpu_img_sobel(&du, su, &du, du_out, BM_IMG_BORDER_ZERO, th) !=
                BM_OK ||
            bm_cpu_img_histogram(&du, su, hist, th) != BM_OK ||
            bm_cpu_img_equalize(&du, su, &du, du_out, th) != BM_OK) {
            a->ok = 0;
        }
    }
    free(su);
    free(du_out);
    free(sf);
    free(df_out);
    free(dr_out);
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t ths[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0; i < 4u; i++) {
        args[i].tid = i;
        args[i].ok = 0;
        CHECK(pthread_create(&ths[i], NULL, cpu_tsan_thread, &args[i]) == 0);
    }
    for (uint32_t i = 0; i < 4u; i++) {
        pthread_join(ths[i], NULL);
        CHECK(args[i].ok == 1);
    }
}

// ---------------------------------------------------------------------------
// HW Tests (Metal GPU, Whole-Machine HETERO, Single-CB Chaining, MPS Parity,
//           and 4-Caller Shared-Handle TSan Concurrency Stress)
// ---------------------------------------------------------------------------

static void test_gpu_validation(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_img *e = NULL;
    // Create contracts: (NULL, NULL), (dev, NULL), (NULL, q), (dev, q)
    CHECK(bm_gpu_img_create(NULL, NULL, BM_IMG_AUTO, NULL, msg, sizeof msg) == BM_ERR_ARG);
    CHECK(bm_gpu_img_create(NULL, NULL, (bm_img_mode)99, &e, msg, sizeof msg) == BM_ERR_ARG);
    CHECK(bm_gpu_img_create(NULL, NULL, BM_IMG_GPU, &e, msg, sizeof msg) == BM_OK && e != NULL);
    bm_gpu_img_free(e);
    e = NULL;
    CHECK(bm_gpu_img_create((__bridge void *)dev, NULL, BM_IMG_AUTO, &e, msg, sizeof msg) == BM_OK && e != NULL);
    bm_gpu_img_free(e);
    e = NULL;
    CHECK(bm_gpu_img_create(NULL, (__bridge void *)q, BM_IMG_HETERO, &e, msg, sizeof msg) == BM_OK && e != NULL);
    CHECK(bm_gpu_img_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_img_set_split(e, -0.1f) == BM_ERR_ARG);
    CHECK(bm_gpu_img_set_split(e, 1.1f) == BM_ERR_ARG);
    CHECK(bm_gpu_img_set_split(e, NAN) == BM_ERR_ARG);
    CHECK(bm_gpu_img_set_split(e, INFINITY) == BM_ERR_ARG);
    CHECK(bm_gpu_img_set_split(e, 0.5f) == BM_OK);
    CHECK(bm_gpu_img_set_split(e, 0.0f) == BM_OK);
    bm_gpu_img_free(e);
    bm_gpu_img_free(NULL);

    // Private buffer handling across every active buffer slot on CPU & HETERO
    bm_img_desc du = {BM_IMG_U8, 32, 32, 4, 0};
    bm_img_desc du_sm = {BM_IMG_U8, 16, 16, 4, 0};
    id<MTLBuffer> sh_s = [dev newBufferWithLength:bytes_of(&du) options:MTLResourceStorageModeShared];
    id<MTLBuffer> sh_d = [dev newBufferWithLength:bytes_of(&du) options:MTLResourceStorageModeShared];
    id<MTLBuffer> sh_h = [dev newBufferWithLength:4 * 256 * 4 options:MTLResourceStorageModeShared];
    id<MTLBuffer> pr_s = [dev newBufferWithLength:bytes_of(&du) options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pr_d = [dev newBufferWithLength:bytes_of(&du) options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pr_h = [dev newBufferWithLength:4 * 256 * 4 options:MTLResourceStorageModePrivate];
    id<MTLBuffer> tiny = [dev newBufferWithLength:16 options:MTLResourceStorageModeShared];
    float k3[3] = {0.25f, 0.5f, 0.25f};

    bm_img_mode reject_modes[2] = {BM_IMG_CPU, BM_IMG_HETERO};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_img *eng = NULL;
        CHECK(bm_gpu_img_create((__bridge void *)dev, (__bridge void *)q,
                                reject_modes[mi], &eng, msg, sizeof msg) == BM_OK);
        id<MTLBuffer> sp[3] = {pr_s, sh_s, pr_s};
        id<MTLBuffer> dp[3] = {sh_d, pr_d, pr_d};
        id<MTLBuffer> hp[3] = {sh_h, pr_h, pr_h};
        for (int k = 0; k < 3; k++) {
            CHECK(bm_gpu_img_gaussian(eng, &du, (__bridge void *)sp[k], &du, (__bridge void *)dp[k], 2, 1.0f, BM_IMG_BORDER_CLAMP, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_img_sep_conv2d(eng, &du, (__bridge void *)sp[k], &du, (__bridge void *)dp[k], 1, k3, k3, BM_IMG_BORDER_CLAMP, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_img_bilateral(eng, &du, (__bridge void *)sp[k], &du, (__bridge void *)dp[k], 2, 2.0f, 20.0f, BM_IMG_BORDER_CLAMP, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_img_resize(eng, &du, (__bridge void *)sp[k], &du_sm, (__bridge void *)dp[k], BM_IMG_INTERP_BILINEAR, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_img_sobel(eng, &du, (__bridge void *)sp[k], &du, (__bridge void *)dp[k], BM_IMG_BORDER_CLAMP, NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_img_histogram(eng, &du, (__bridge void *)sp[k], (__bridge void *)hp[k], NULL) == BM_ERR_ARG);
            CHECK(bm_gpu_img_equalize(eng, &du, (__bridge void *)sp[k], &du, (__bridge void *)dp[k], NULL) == BM_ERR_ARG);
        }
        bm_gpu_img_free(eng);
    }

    // GPU and AUTO accept Private buffers; undersized, aliasing, unaligned rejected
    bm_img_mode acc_modes[2] = {BM_IMG_GPU, BM_IMG_AUTO};
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_img *eng = NULL;
        CHECK(bm_gpu_img_create((__bridge void *)dev, (__bridge void *)q,
                                acc_modes[mi], &eng, msg, sizeof msg) == BM_OK);
        double gns = 0.0;
        CHECK(bm_gpu_img_gaussian(eng, &du, (__bridge void *)pr_s, &du, (__bridge void *)pr_d, 2, 1.0f, BM_IMG_BORDER_CLAMP, &gns) == BM_OK);
        CHECK(bm_gpu_img_bilateral(eng, &du, (__bridge void *)pr_s, &du, (__bridge void *)pr_d, 2, 2.0f, 20.0f, BM_IMG_BORDER_CLAMP, NULL) == BM_OK);
        CHECK(bm_gpu_img_resize(eng, &du, (__bridge void *)pr_s, &du_sm, (__bridge void *)pr_d, BM_IMG_INTERP_LANCZOS3, NULL) == BM_OK);
        CHECK(bm_gpu_img_sobel(eng, &du, (__bridge void *)pr_s, &du, (__bridge void *)pr_d, BM_IMG_BORDER_ZERO, NULL) == BM_OK);
        CHECK(bm_gpu_img_histogram(eng, &du, (__bridge void *)pr_s, (__bridge void *)pr_h, NULL) == BM_OK);
        CHECK(bm_gpu_img_equalize(eng, &du, (__bridge void *)pr_s, &du, (__bridge void *)pr_d, NULL) == BM_OK);

        // Undersized & aliasing
        CHECK(bm_gpu_img_gaussian(eng, &du, (__bridge void *)tiny, &du, (__bridge void *)sh_d, 2, 1.0f, BM_IMG_BORDER_CLAMP, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_img_gaussian(eng, &du, (__bridge void *)sh_s, &du, (__bridge void *)sh_s, 2, 1.0f, BM_IMG_BORDER_CLAMP, NULL) == BM_ERR_ARG);

        // Unaligned & overlapping offsets in _encode
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_img_gaussian_encode(eng, (__bridge void *)cb, &du, (__bridge void *)sh_s, 2u, &du, (__bridge void *)sh_d, 0u, 2, 1.0f, BM_IMG_BORDER_CLAMP) == BM_ERR_ARG);
        CHECK(bm_gpu_img_gaussian_encode(eng, (__bridge void *)cb, &du, (__bridge void *)sh_s, 0u, &du, (__bridge void *)sh_s, 0u, 2, 1.0f, BM_IMG_BORDER_CLAMP) == BM_ERR_ARG);
        CHECK(bm_gpu_img_histogram_encode(eng, (__bridge void *)cb, &du, (__bridge void *)sh_s, 0u, (__bridge void *)tiny, 0u) == BM_ERR_ARG);
        bm_gpu_img_free(eng);
    }
}

static void test_gpu_exactness(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_img *engs[4] = {NULL, NULL, NULL, NULL};
    bm_img_mode modes[4] = {BM_IMG_GPU, BM_IMG_CPU, BM_IMG_HETERO, BM_IMG_AUTO};
    char msg[256] = "";
    for (int i = 0; i < 4; i++) {
        CHECK(bm_gpu_img_create((__bridge void *)dev, (__bridge void *)q,
                                modes[i], &engs[i], msg, sizeof msg) == BM_OK);
    }

    const uint32_t shapes[][2] = {
        {1, 1}, {3, 5}, {17, 19}, {65, 63}, {257, 193}
    };
    const bm_img_dtype dts[3] = {BM_IMG_U8, BM_IMG_F16, BM_IMG_F32};
    const uint32_t chs[2] = {1u, 4u};

    // 1. Gaussian (ring r<=12 & 2-pass r=15) across all 4 modes, aligned & unaligned strides
    for (size_t si = 0; si < 5; si++) {
        uint32_t w = shapes[si][0], h = shapes[si][1];
        for (int di = 0; di < 3; di++) {
            uint32_t ch = chs[(si + di) & 1];
            uint32_t st_s = (si == 2) ? (w * ch + 3u) : ((si == 3) ? (w * ch + 4u) : 0u);
            uint32_t st_d = (si == 2) ? (w * ch + 5u) : ((si == 3) ? (w * ch + 8u) : 0u);
            bm_img_desc sd = {dts[di], w, h, ch, st_s};
            bm_img_desc dd = {dts[di], w, h, ch, st_d};
            id<MTLBuffer> sb = [dev newBufferWithLength:bytes_of(&sd) options:MTLResourceStorageModeShared];
            id<MTLBuffer> db = [dev newBufferWithLength:bytes_of(&dd) options:MTLResourceStorageModeShared];
            fill_image(sb.contents, &sd, 9000ull + si * 31 + di);

            uint32_t r = (si == 4) ? 15u : ((si == 3) ? 11u : ((si == 2) ? 5u : 2u));
            float sigma = (float)r * 0.5f;
            bm_img_border bd = ((si + di) & 1) ? BM_IMG_BORDER_ZERO : BM_IMG_BORDER_CLAMP;
            double *ref = malloc((size_t)w * h * ch * sizeof(double));
            double *ab = malloc((size_t)w * h * ch * sizeof(double));
            double wk[64];
            ref_gauss_weights(r, sigma, wk);
            ref_sep_conv2d(&sd, sb.contents, r, wk, wk, bd, ref, ab);

            for (int mi = 0; mi < 4; mi++) {
                if (mi == 2) {
                    CHECK(bm_gpu_img_set_split(engs[mi], (si & 1) ? 0.35f : 0.65f) == BM_OK);
                }
                memset(db.contents, 0xA5, bytes_of(&dd));
                double gns = -1.0;
                CHECK(bm_gpu_img_gaussian(engs[mi], &sd, (__bridge void *)sb,
                                          &dd, (__bridge void *)db, r, sigma,
                                          bd, &gns) == BM_OK);
                if (mi == 1) {
                    CHECK(gns == 0.0);
                }
                CHECK(verify_img(&dd, db.contents, ref, ab, 64.0 * (2 * r + 1), 1));
            }
            free(ref);
            free(ab);
        }
    }

    // 1b. GPU F16 Large-Cancellation Trap (ring & 2-pass)
    {
        bm_img_desc d = {BM_IMG_F16, 33, 33, 4, 0};
        id<MTLBuffer> sb = [dev newBufferWithLength:bytes_of(&d) options:MTLResourceStorageModeShared];
        id<MTLBuffer> db = [dev newBufferWithLength:bytes_of(&d) options:MTLResourceStorageModeShared];
        uint16_t *sp = (uint16_t *)sb.contents;
        for (uint32_t y = 0; y < 33; y++) {
            for (uint32_t x = 0; x < 33; x++) {
                float val = (x & 1u) ? 0.25f : 2048.0f;
                for (uint32_t c = 0; c < 4; c++) {
                    sp[(y * 33u + x) * 4u + c] = f32_to_f16(val);
                }
            }
        }
        float kx[3] = {1.0f, 1.0f, -1.0f}, ky[3] = {0.0f, 1.0f, 0.0f};
        CHECK(bm_gpu_img_sep_conv2d(engs[0], &d, (__bridge void *)sb, &d,
                                    (__bridge void *)db, 1u, kx, ky,
                                    BM_IMG_BORDER_CLAMP, NULL) == BM_OK);
        uint16_t *dp = (uint16_t *)db.contents;
        for (uint32_t y = 1; y < 32; y++) {
            for (uint32_t x = 1; x < 32; x += 2) {
                CHECK(fabsf(f16_to_f32(dp[(y * 33u + x) * 4u]) - 0.25f) < 1e-3f);
            }
        }
    }

    // 2. Bilateral across GPU, CPU, HETERO, AUTO (U8 & F32, C=1 & C=4, r=4 & r=15)
    {
        uint32_t bshapes[3][3] = {{17, 19, 4}, {65, 63, 7}, {33, 29, 15}};
        bm_img_dtype bdts[2] = {BM_IMG_U8, BM_IMG_F32};
        for (int bi = 0; bi < 3; bi++) {
            uint32_t w = bshapes[bi][0], h = bshapes[bi][1], r = bshapes[bi][2];
            for (int di = 0; di < 2; di++) {
                for (int ci = 0; ci < 2; ci++) {
                    uint32_t ch = chs[ci];
                    bm_img_desc sd = {bdts[di], w, h, ch, (bi == 0) ? (w * ch + 3u) : 0u};
                    bm_img_desc dd = {bdts[di], w, h, ch, (bi == 0) ? (w * ch + 5u) : 0u};
                    id<MTLBuffer> sb = [dev newBufferWithLength:bytes_of(&sd) options:MTLResourceStorageModeShared];
                    id<MTLBuffer> db = [dev newBufferWithLength:bytes_of(&dd) options:MTLResourceStorageModeShared];
                    fill_image(sb.contents, &sd, 10000ull + bi * 17 + di * 5 + ci);
                    float ss = (float)r * 0.7f;
                    float sr = (bdts[di] == BM_IMG_U8) ? 25.0f : 0.75f;
                    bm_img_border bd = ((bi + ci) & 1) ? BM_IMG_BORDER_ZERO : BM_IMG_BORDER_CLAMP;
                    double *ref = malloc((size_t)w * h * ch * sizeof(double));
                    ref_bilateral(&sd, sb.contents, r, ss, sr, bd, ref);
                    for (int mi = 0; mi < 4; mi++) {
                        if (mi == 2) bm_gpu_img_set_split(engs[mi], 0.5f);
                        memset(db.contents, 0xA5, bytes_of(&dd));
                        CHECK(bm_gpu_img_bilateral(engs[mi], &sd, (__bridge void *)sb,
                                                   &dd, (__bridge void *)db, r, ss, sr,
                                                   bd, NULL) == BM_OK);
                        CHECK(verify_img(&dd, db.contents, ref, NULL, 256.0, 1));
                    }
                    free(ref);
                }
            }
        }
    }

    // 3. Resize across GPU, HETERO, AUTO (upsample 1p_tg, downsample 2p_c4, extreme 2p_gen)
    {
        uint32_t rps[4][4] = {
            {17, 19, 53, 47}, {65, 63, 33, 31}, {131, 97, 7, 5}, {1, 1, 9, 7}
        };
        bm_img_interp ints[3] = {BM_IMG_INTERP_BILINEAR, BM_IMG_INTERP_BICUBIC, BM_IMG_INTERP_LANCZOS3};
        for (int ri = 0; ri < 4; ri++) {
            for (int ii = 0; ii < 3; ii++) {
                bm_img_dtype dt = dts[(ri + ii) % 3];
                uint32_t ch = chs[(ri == 2 && ii == 1) ? 0 : 1];
                bm_img_desc sd = {dt, rps[ri][0], rps[ri][1], ch, (ri == 1) ? (rps[ri][0] * ch + 4u) : 0u};
                bm_img_desc dd = {dt, rps[ri][2], rps[ri][3], ch, (ri == 1) ? (rps[ri][2] * ch + 4u) : 0u};
                id<MTLBuffer> sb = [dev newBufferWithLength:bytes_of(&sd) options:MTLResourceStorageModeShared];
                id<MTLBuffer> db = [dev newBufferWithLength:bytes_of(&dd) options:MTLResourceStorageModeShared];
                fill_image(sb.contents, &sd, 11000ull + ri * 29 + ii);
                double *ref = malloc((size_t)dd.width * dd.height * ch * sizeof(double));
                ref_resize(&sd, sb.contents, &dd, ints[ii], ref);
                for (int mi = 0; mi < 4; mi++) {
                    if (mi == 2) bm_gpu_img_set_split(engs[mi], 0.6f);
                    memset(db.contents, 0xA5, bytes_of(&dd));
                    CHECK(bm_gpu_img_resize(engs[mi], &sd, (__bridge void *)sb,
                                            &dd, (__bridge void *)db, ints[ii],
                                            NULL) == BM_OK);
                    CHECK(verify_img(&dd, db.contents, ref, NULL, 1024.0, 1));
                }
                free(ref);
            }
        }
    }

    // 4. Sobel, Histogram (including all-255 contention!), & Equalize (0-LSB exact!)
    {
        uint32_t whs[3][2] = {{17, 19}, {257, 193}, {513, 389}};
        for (int si = 0; si < 3; si++) {
            uint32_t w = whs[si][0], h = whs[si][1];
            for (int ci = 0; ci < 2; ci++) {
                uint32_t ch = chs[ci];
                uint32_t st = (si == 0) ? (w * ch + 3u) : 0u;
                bm_img_desc sd = {BM_IMG_U8, w, h, ch, st};
                bm_img_desc dd = {BM_IMG_U8, w, h, ch, st ? (w * ch + 5u) : 0u};
                id<MTLBuffer> sb = [dev newBufferWithLength:bytes_of(&sd) options:MTLResourceStorageModeShared];
                id<MTLBuffer> db = [dev newBufferWithLength:bytes_of(&dd) options:MTLResourceStorageModeShared];
                id<MTLBuffer> hb = [dev newBufferWithLength:ch * 256u * 4u options:MTLResourceStorageModeShared];
                if (si == 1 && ci == 1) {
                    // Worst-case all-255 atomic contention!
                    memset(sb.contents, 255, bytes_of(&sd));
                } else {
                    fill_image(sb.contents, &sd, 12000ull + si * 13 + ci);
                }

                // Sobel
                bm_img_border bd = (si & 1) ? BM_IMG_BORDER_ZERO : BM_IMG_BORDER_CLAMP;
                double *sref = malloc((size_t)w * h * ch * sizeof(double));
                ref_sobel(&sd, sb.contents, bd, sref);
                for (int mi = 0; mi < 4; mi++) {
                    if (mi == 2) bm_gpu_img_set_split(engs[mi], 0.55f);
                    memset(db.contents, 0xA5, bytes_of(&dd));
                    CHECK(bm_gpu_img_sobel(engs[mi], &sd, (__bridge void *)sb,
                                           &dd, (__bridge void *)db, bd,
                                           NULL) == BM_OK);
                    CHECK(verify_img(&dd, db.contents, sref, NULL, 128.0, 1));
                }
                free(sref);

                // Histogram (exact 0-error!)
                uint32_t href[4 * 256];
                ref_histogram(&sd, sb.contents, href);
                for (int mi = 0; mi < 4; mi++) {
                    if (mi == 2) bm_gpu_img_set_split(engs[mi], 0.7f);
                    memset(hb.contents, 0xA5, ch * 256u * 4u);
                    CHECK(bm_gpu_img_histogram(engs[mi], &sd, (__bridge void *)sb,
                                               (__bridge void *)hb, NULL) == BM_OK);
                    CHECK(memcmp(hb.contents, href, ch * 256u * 4u) == 0);
                }

                // Equalize (exact 0-LSB!)
                uint8_t *eref = malloc((size_t)w * h * ch);
                ref_equalize(&sd, sb.contents, eref);
                for (int mi = 0; mi < 4; mi++) {
                    if (mi == 2) bm_gpu_img_set_split(engs[mi], 0.6f);
                    memset(db.contents, 0xA5, bytes_of(&dd));
                    CHECK(bm_gpu_img_equalize(engs[mi], &sd, (__bridge void *)sb,
                                              &dd, (__bridge void *)db,
                                              NULL) == BM_OK);
                    CHECK(check_row_tail_canaries(db.contents, &dd));
                    uint32_t dst_st = stride_of(&dd);
                    for (uint32_t y = 0; y < h; y++) {
                        CHECK(memcmp((uint8_t *)db.contents + (size_t)y * dst_st,
                                     eref + (size_t)y * w * ch, w * ch) == 0);
                    }
                }
                free(eref);
            }
        }
    }

    for (int i = 0; i < 4; i++) {
        bm_gpu_img_free(engs[i]);
    }
}

static void test_gpu_chaining(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_img *eng = NULL;
    CHECK(bm_gpu_img_create((__bridge void *)dev, (__bridge void *)q,
                            BM_IMG_GPU, &eng, msg, sizeof msg) == BM_OK);

    // Chain 1: gaussian_encode -> sobel_encode inside ONE command buffer at
    // non-zero byte offsets surrounded by 0xA5 guard bands!
    bm_img_desc d = {BM_IMG_F32, 65, 49, 4, 65 * 4 + 4};
    size_t img_sz = bytes_of(&d);
    size_t g0 = 256u, g1 = 132u, g2 = 260u, tail = 256u;
    id<MTLBuffer> b_src = [dev newBufferWithLength:g0 + img_sz + tail options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_mid = [dev newBufferWithLength:g1 + img_sz + tail options:MTLResourceStorageModeShared];
    id<MTLBuffer> b_dst = [dev newBufferWithLength:g2 + img_sz + tail options:MTLResourceStorageModeShared];
    memset(b_src.contents, 0xA5, b_src.length);
    memset(b_mid.contents, 0xA5, b_mid.length);
    memset(b_dst.contents, 0xA5, b_dst.length);
    fill_image((uint8_t *)b_src.contents + g0, &d, 13001ull);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_img_gaussian_encode(eng, (__bridge void *)cb, &d, (__bridge void *)b_src, g0,
                                     &d, (__bridge void *)b_mid, g1, 3u, 1.5f,
                                     BM_IMG_BORDER_CLAMP) == BM_OK);
    CHECK(bm_gpu_img_sobel_encode(eng, (__bridge void *)cb, &d, (__bridge void *)b_mid, g1,
                                  &d, (__bridge void *)b_dst, g2,
                                  BM_IMG_BORDER_CLAMP) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Verify guard bands untouched and output matches CPU sequential chain!
    CHECK(check_guard_band(b_mid.contents, g1));
    CHECK(check_guard_band((uint8_t *)b_mid.contents + g1 + img_sz, tail));
    CHECK(check_guard_band(b_dst.contents, g2));
    CHECK(check_guard_band((uint8_t *)b_dst.contents + g2 + img_sz, tail));
    CHECK(check_row_tail_canaries((uint8_t *)b_mid.contents + g1, &d));
    CHECK(check_row_tail_canaries((uint8_t *)b_dst.contents + g2, &d));

    void *cpu_mid = malloc(img_sz);
    void *cpu_dst = malloc(img_sz);
    memset(cpu_mid, 0xA5, img_sz);
    memset(cpu_dst, 0xA5, img_sz);
    CHECK(bm_cpu_img_gaussian(&d, (uint8_t *)b_src.contents + g0, &d, cpu_mid,
                              3u, 1.5f, BM_IMG_BORDER_CLAMP, 0u) == BM_OK);
    CHECK(bm_cpu_img_sobel(&d, cpu_mid, &d, cpu_dst, BM_IMG_BORDER_CLAMP, 0u) == BM_OK);
    double max_e = 0.0;
    const float *got_f = (const float *)((uint8_t *)b_dst.contents + g2);
    const float *exp_f = (const float *)cpu_dst;
    uint32_t st = stride_of(&d);
    for (uint32_t y = 0; y < d.height; y++) {
        for (uint32_t i = 0; i < d.width * 4u; i++) {
            double e = fabs((double)got_f[(size_t)y * st + i] -
                            (double)exp_f[(size_t)y * st + i]);
            if (e > max_e) max_e = e;
        }
    }
    CHECK(max_e < 1e-4);
    free(cpu_mid);
    free(cpu_dst);

    // Chain 2: resize_encode -> bilateral_encode -> equalize_encode -> histogram_encode
    bm_img_desc du_s = {BM_IMG_U8, 49, 37, 4, 0};
    bm_img_desc du_d = {BM_IMG_U8, 64, 48, 4, 0};
    size_t sz_s = bytes_of(&du_s), sz_d = bytes_of(&du_d);
    size_t hsz = 4u * 256u * sizeof(uint32_t);
    id<MTLBuffer> bs2 = [dev newBufferWithLength:128u + sz_s + 128u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bm1 = [dev newBufferWithLength:132u + sz_d + 128u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bm2 = [dev newBufferWithLength:136u + sz_d + 128u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bm3 = [dev newBufferWithLength:140u + sz_d + 128u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bh2 = [dev newBufferWithLength:144u + hsz + 128u options:MTLResourceStorageModeShared];
    memset(bs2.contents, 0xA5, bs2.length);
    memset(bm1.contents, 0xA5, bm1.length);
    memset(bm2.contents, 0xA5, bm2.length);
    memset(bm3.contents, 0xA5, bm3.length);
    memset(bh2.contents, 0xA5, bh2.length);
    fill_image((uint8_t *)bs2.contents + 128u, &du_s, 13002ull);

    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK(bm_gpu_img_resize_encode(eng, (__bridge void *)cb2, &du_s, (__bridge void *)bs2, 128u,
                                   &du_d, (__bridge void *)bm1, 132u, BM_IMG_INTERP_LANCZOS3) == BM_OK);
    CHECK(bm_gpu_img_bilateral_encode(eng, (__bridge void *)cb2, &du_d, (__bridge void *)bm1, 132u,
                                      &du_d, (__bridge void *)bm2, 136u, 3u, 3.0f, 25.0f, BM_IMG_BORDER_CLAMP) == BM_OK);
    CHECK(bm_gpu_img_equalize_encode(eng, (__bridge void *)cb2, &du_d, (__bridge void *)bm2, 136u,
                                     &du_d, (__bridge void *)bm3, 140u) == BM_OK);
    CHECK(bm_gpu_img_histogram_encode(eng, (__bridge void *)cb2, &du_d, (__bridge void *)bm3, 140u,
                                      (__bridge void *)bh2, 144u) == BM_OK);
    [cb2 commit];
    [cb2 waitUntilCompleted];
    CHECK(cb2.status == MTLCommandBufferStatusCompleted);

    CHECK(check_guard_band(bm1.contents, 132u));
    CHECK(check_guard_band((uint8_t *)bm1.contents + 132u + sz_d, 128u));
    CHECK(check_guard_band(bm2.contents, 136u));
    CHECK(check_guard_band((uint8_t *)bm2.contents + 136u + sz_d, 128u));
    CHECK(check_guard_band(bm3.contents, 140u));
    CHECK(check_guard_band((uint8_t *)bm3.contents + 140u + sz_d, 128u));
    CHECK(check_guard_band(bh2.contents, 144u));
    CHECK(check_guard_band((uint8_t *)bh2.contents + 144u + hsz, 128u));

    uint32_t href2[4 * 256];
    ref_histogram(&du_d, (uint8_t *)bm3.contents + 140u, href2);
    CHECK(memcmp((uint8_t *)bh2.contents + 144u, href2, hsz) == 0);

    bm_gpu_img_free(eng);
}

static void test_apple_mps_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_img *eng = NULL;
    CHECK(bm_gpu_img_create((__bridge void *)dev, (__bridge void *)q,
                            BM_IMG_GPU, &eng, msg, sizeof msg) == BM_OK);

    // 1. MPSImageHistogram exact 0-error parity on RGBA8
    uint32_t w = 128u, h = 96u;
    bm_img_desc du = {BM_IMG_U8, w, h, 4u, 0u};
    id<MTLBuffer> sb = [dev newBufferWithLength:bytes_of(&du) options:MTLResourceStorageModeShared];
    id<MTLBuffer> hb = [dev newBufferWithLength:4 * 256 * 4 options:MTLResourceStorageModeShared];
    fill_image(sb.contents, &du, 14001ull);
    CHECK(bm_gpu_img_histogram(eng, &du, (__bridge void *)sb, (__bridge void *)hb, NULL) == BM_OK);

    MTLTextureDescriptor *tdu = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA8Unorm width:w height:h mipmapped:NO];
    tdu.usage = MTLTextureUsageShaderRead;
    tdu.storageMode = MTLStorageModeShared;
    id<MTLTexture> tex_u = [sb newTextureWithDescriptor:tdu offset:0 bytesPerRow:w * 4u];
    MPSImageHistogramInfo hinfo = {256, YES, {0, 0, 0, 0}, {1, 1, 1, 1}};
    MPSImageHistogram *mpsh = [[MPSImageHistogram alloc] initWithDevice:dev histogramInfo:&hinfo];
    id<MTLBuffer> mps_hb = [dev newBufferWithLength:[mpsh histogramSizeForSourceFormat:MTLPixelFormatRGBA8Unorm]
                                            options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    [mpsh encodeToCommandBuffer:cb sourceTexture:tex_u histogram:mps_hb histogramOffset:0];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(memcmp(hb.contents, mps_hb.contents, 4 * 256 * 4) == 0);

    // 2. MPSImageGaussianBlur (3-sigma) & MPSImageSobel (RGB) & MPSImageLanczosScale parity on F32
    bm_img_desc df = {BM_IMG_F32, w, h, 4u, 0u};
    id<MTLBuffer> sf = [dev newBufferWithLength:bytes_of(&df) options:MTLResourceStorageModeShared];
    id<MTLBuffer> of = [dev newBufferWithLength:bytes_of(&df) options:MTLResourceStorageModeShared];
    id<MTLBuffer> mf = [dev newBufferWithLength:bytes_of(&df) options:MTLResourceStorageModeShared];
    fill_image(sf.contents, &df, 14002ull);

    MTLTextureDescriptor *tdf = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:w height:h mipmapped:NO];
    tdf.usage = MTLTextureUsageShaderRead | MTLTextureUsageShaderWrite;
    tdf.storageMode = MTLStorageModeShared;
    id<MTLTexture> t_sf = [sf newTextureWithDescriptor:tdf offset:0 bytesPerRow:w * 16u];
    id<MTLTexture> t_mf = [mf newTextureWithDescriptor:tdf offset:0 bytesPerRow:w * 16u];

    CHECK(bm_gpu_img_gaussian(eng, &df, (__bridge void *)sf, &df, (__bridge void *)of,
                              5u, 5.0f / 3.0f, BM_IMG_BORDER_CLAMP, NULL) == BM_OK);
    // Exact separable MPSImageConvolution (11x1 + 1x11) parity (< 1e-5)
    {
        double wk[11];
        float wf[11];
        ref_gauss_weights(5u, 5.0f / 3.0f, wk);
        for (int i = 0; i < 11; i++) wf[i] = (float)wk[i];
        id<MTLBuffer> tmpf = [dev newBufferWithLength:bytes_of(&df) options:MTLResourceStorageModeShared];
        id<MTLTexture> t_tmpf = [tmpf newTextureWithDescriptor:tdf offset:0 bytesPerRow:w * 16u];
        MPSImageConvolution *mpsh1 = [[MPSImageConvolution alloc] initWithDevice:dev kernelWidth:11 kernelHeight:1 weights:wf];
        MPSImageConvolution *mpsv1 = [[MPSImageConvolution alloc] initWithDevice:dev kernelWidth:1 kernelHeight:11 weights:wf];
        mpsh1.edgeMode = MPSImageEdgeModeClamp;
        mpsv1.edgeMode = MPSImageEdgeModeClamp;
        cb = [q commandBuffer];
        [mpsh1 encodeToCommandBuffer:cb sourceTexture:t_sf destinationTexture:t_tmpf];
        [mpsv1 encodeToCommandBuffer:cb sourceTexture:t_tmpf destinationTexture:t_mf];
        [cb commit];
        [cb waitUntilCompleted];
        double max_exact = 0.0;
        const float *a = of.contents, *b = mf.contents;
        for (size_t i = 0; i < (size_t)w * h * 4u; i++) {
            double e = fabs((double)a[i] - (double)b[i]);
            if (e > max_exact) max_exact = e;
        }
        CHECK(max_exact < 1e-5);
    }
    // MPSImageGaussianBlur (~10-bit approximate Gaussian per Apple header)
    MPSImageGaussianBlur *mpsg = [[MPSImageGaussianBlur alloc] initWithDevice:dev sigma:(5.0f / 3.0f)];
    mpsg.edgeMode = MPSImageEdgeModeClamp;
    cb = [q commandBuffer];
    [mpsg encodeToCommandBuffer:cb sourceTexture:t_sf destinationTexture:t_mf];
    [cb commit];
    [cb waitUntilCompleted];
    double max_gd = 0.0;
    const float *a = of.contents, *b = mf.contents;
    for (size_t i = 0; i < (size_t)w * h * 4u; i++) {
        double e = fabs((double)a[i] - (double)b[i]);
        if (e > max_gd) max_gd = e;
    }
    CHECK(max_gd < 3e-2);

    // Sobel RGB parity
    CHECK(bm_gpu_img_sobel(eng, &df, (__bridge void *)sf, &df, (__bridge void *)of,
                           BM_IMG_BORDER_CLAMP, NULL) == BM_OK);
    MPSImageSobel *mpss = [[MPSImageSobel alloc] initWithDevice:dev];
    mpss.edgeMode = MPSImageEdgeModeClamp;
    cb = [q commandBuffer];
    [mpss encodeToCommandBuffer:cb sourceTexture:t_sf destinationTexture:t_mf];
    [cb commit];
    [cb waitUntilCompleted];
    double max_sd = 0.0;
    for (size_t i = 0; i < (size_t)w * h; i++) {
        for (int c = 0; c < 3; c++) {
            double e = fabs((double)a[4 * i + c] - (double)b[4 * i + c]);
            if (e > max_sd) max_sd = e;
        }
    }
    CHECK(max_sd < 1e-4);

    // Lanczos-3 resize parity
    bm_img_desc df2 = {BM_IMG_F32, 64u, 48u, 4u, 0u};
    id<MTLBuffer> or2 = [dev newBufferWithLength:bytes_of(&df2) options:MTLResourceStorageModeShared];
    id<MTLBuffer> mr2 = [dev newBufferWithLength:bytes_of(&df2) options:MTLResourceStorageModeShared];
    CHECK(bm_gpu_img_resize(eng, &df, (__bridge void *)sf, &df2, (__bridge void *)or2,
                            BM_IMG_INTERP_LANCZOS3, NULL) == BM_OK);
    MTLTextureDescriptor *tdf2 = [MTLTextureDescriptor texture2DDescriptorWithPixelFormat:MTLPixelFormatRGBA32Float width:64 height:48 mipmapped:NO];
    tdf2.usage = MTLTextureUsageShaderWrite;
    tdf2.storageMode = MTLStorageModeShared;
    id<MTLTexture> t_mr2 = [mr2 newTextureWithDescriptor:tdf2 offset:0 bytesPerRow:64u * 16u];
    MPSImageLanczosScale *mpsl = [[MPSImageLanczosScale alloc] initWithDevice:dev];
    mpsl.edgeMode = MPSImageEdgeModeClamp;
    cb = [q commandBuffer];
    [mpsl encodeToCommandBuffer:cb sourceTexture:t_sf destinationTexture:t_mr2];
    [cb commit];
    [cb waitUntilCompleted];
    double max_rd = 0.0;
    const float *ar = or2.contents, *br = mr2.contents;
    for (size_t i = 0; i < 64u * 48u * 4u; i++) {
        double e = fabs((double)ar[i] - (double)br[i]);
        if (e > max_rd) max_rd = e;
    }
    CHECK(max_rd < 2e-2);

    bm_gpu_img_free(eng);
}

typedef struct gpu_tsan_arg {
    bm_gpu_img *eng;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t tid;
    int ok;
} gpu_tsan_arg;

static void *gpu_tsan_thread(void *p)
{
    @autoreleasepool {
        gpu_tsan_arg *a = (gpu_tsan_arg *)p;
        a->ok = 1;
        bm_img_desc du = {BM_IMG_U8, 64, 48, 4, 0};
        bm_img_desc df = {BM_IMG_F32, 64, 48, 4, 0};
        bm_img_desc dr = {BM_IMG_F32, 32, 24, 4, 0};
        id<MTLBuffer> su = [a->dev newBufferWithLength:bytes_of(&du) options:MTLResourceStorageModeShared];
        id<MTLBuffer> du_b = [a->dev newBufferWithLength:bytes_of(&du) options:MTLResourceStorageModeShared];
        id<MTLBuffer> sf = [a->dev newBufferWithLength:bytes_of(&df) options:MTLResourceStorageModeShared];
        id<MTLBuffer> df_b = [a->dev newBufferWithLength:bytes_of(&df) options:MTLResourceStorageModeShared];
        id<MTLBuffer> dr_b = [a->dev newBufferWithLength:bytes_of(&dr) options:MTLResourceStorageModeShared];
        id<MTLBuffer> hb = [a->dev newBufferWithLength:4 * 256 * 4 options:MTLResourceStorageModeShared];
        fill_image(su.contents, &du, 15000ull + a->tid);
        fill_image(sf.contents, &df, 16000ull + a->tid);

        for (int it = 0; it < 4; it++) {
            if (bm_gpu_img_gaussian(a->eng, &df, (__bridge void *)sf, &df, (__bridge void *)df_b, 5u, 1.8f, BM_IMG_BORDER_CLAMP, NULL) != BM_OK ||
                bm_gpu_img_bilateral(a->eng, &du, (__bridge void *)su, &du, (__bridge void *)du_b, 3u, 2.0f, 25.0f, BM_IMG_BORDER_CLAMP, NULL) != BM_OK ||
                bm_gpu_img_resize(a->eng, &df, (__bridge void *)sf, &dr, (__bridge void *)dr_b, BM_IMG_INTERP_LANCZOS3, NULL) != BM_OK ||
                bm_gpu_img_histogram(a->eng, &du, (__bridge void *)su, (__bridge void *)hb, NULL) != BM_OK ||
                bm_gpu_img_equalize(a->eng, &du, (__bridge void *)su, &du, (__bridge void *)du_b, NULL) != BM_OK) {
                a->ok = 0;
            }
            // Also exercise composable _encode concurrently (tests MTLSharedEvent scratch pool!)
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_img_gaussian_encode(a->eng, (__bridge void *)cb, &df, (__bridge void *)sf, 0u,
                                           &df, (__bridge void *)df_b, 0u, 13u, 4.0f, BM_IMG_BORDER_CLAMP) != BM_OK ||
                bm_gpu_img_resize_encode(a->eng, (__bridge void *)cb, &df, (__bridge void *)df_b, 0u,
                                         &dr, (__bridge void *)dr_b, 0u, BM_IMG_INTERP_BICUBIC) != BM_OK ||
                bm_gpu_img_equalize_encode(a->eng, (__bridge void *)cb, &du, (__bridge void *)su, 0u,
                                           &du, (__bridge void *)du_b, 0u) != BM_OK) {
                a->ok = 0;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                a->ok = 0;
            }
        }
        return NULL;
    }
}

static void test_gpu_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_img_mode modes[3] = {BM_IMG_GPU, BM_IMG_CPU, BM_IMG_HETERO};
    char msg[256] = "";
    for (int mi = 0; mi < 3; mi++) {
        bm_gpu_img *eng = NULL;
        CHECK(bm_gpu_img_create((__bridge void *)dev, (__bridge void *)q,
                                modes[mi], &eng, msg, sizeof msg) == BM_OK);
        pthread_t ths[4];
        gpu_tsan_arg args[4];
        for (uint32_t i = 0; i < 4u; i++) {
            args[i] = (gpu_tsan_arg){eng, dev, q, i, 0};
            CHECK(pthread_create(&ths[i], NULL, gpu_tsan_thread, &args[i]) == 0);
        }
        for (uint32_t i = 0; i < 4u; i++) {
            pthread_join(ths[i], NULL);
            CHECK(args[i].ok == 1);
        }
        bm_gpu_img_free(eng);
    }
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (q != nil) {
                test_gpu_validation(dev, q);
                test_gpu_exactness(dev, q);
                test_gpu_chaining(dev, q);
                test_apple_mps_parity(dev, q);
                test_gpu_tsan(dev, q);
            }
        } else {
            test_validation();
            test_cpu_exactness();
            test_cpu_tsan();
        }
        if (g_failures != 0) {
            fprintf(stderr, "test_img: %d check(s) failed\n", g_failures);
            return EXIT_FAILURE;
        }
        return EXIT_SUCCESS;
    }
}
