// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/sar.h>
#include <baremetal/status.h>

#define TEST_PI 3.14159265358979323846264338327950288
#define TEST_TWO_PI 6.28318530717958647692528676655900576
#define TEST_TAY_F1 0.387482295404
#define TEST_TAY_F2 (-0.009564288749)
#define TEST_TAY_F3 0.004696303137
#define TEST_TAY_F4 (-0.001333991071)
#define TEST_TAY_IPK 0.567356367070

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

static inline double rng_sym(uint64_t *s)
{
    return 2.0 * rng_u01(s) - 1.0;
}

static inline double rng_gauss(uint64_t *s)
{
    double u1 = rng_u01(s);
    if (u1 < 1.0e-12) u1 = 1.0e-12;
    double u2 = rng_u01(s);
    return sqrt(-2.0 * log(u1)) * cos(TEST_TWO_PI * u2);
}

static double rel_l2_f32_f64(const float *got, const double *ref, size_t n,
                             double *max_abs_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double g = (double)got[i];
        if (!isfinite(g) || !isfinite(ref[i])) {
            if (max_abs_out) *max_abs_out = INFINITY;
            return INFINITY;
        }
        double d = fabs(g - ref[i]);
        e2 += d * d;
        r2 += ref[i] * ref[i];
        if (d > ma) ma = d;
    }
    if (max_abs_out) *max_abs_out = ma;
    return sqrt(e2) / (sqrt(r2) + 1.0e-12);
}

static double rel_l2_f32_f32(const float *a, const float *b, size_t n,
                             double *max_abs_out)
{
    double e2 = 0.0, r2 = 0.0, ma = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double da = (double)a[i], db = (double)b[i];
        if (!isfinite(da) || !isfinite(db)) {
            if (max_abs_out) *max_abs_out = INFINITY;
            return INFINITY;
        }
        double d = fabs(da - db);
        e2 += d * d;
        r2 += db * db;
        if (d > ma) ma = d;
    }
    if (max_abs_out) *max_abs_out = ma;
    return sqrt(e2) / (sqrt(r2) + 1.0e-12);
}

// ---------------------------------------------------------------------------
// Pure-Double Naive Reference Implementations (Independent of Library)
// ---------------------------------------------------------------------------

static double ref_win_f64(bm_sar_window w, uint32_t i, uint32_t len)
{
    if (w == BM_SAR_WIN_RECT || len <= 1u) return 1.0;
    double ph = TEST_TWO_PI * ((double)i + 0.5) / (double)len;
    if (w == BM_SAR_WIN_HANN) return 0.5 - 0.5 * cos(ph);
    if (w == BM_SAR_WIN_HAMMING) return 0.54 - 0.46 * cos(ph);
    return (1.0 + 2.0 * (-TEST_TAY_F1 * cos(ph) + TEST_TAY_F2 * cos(2.0 * ph) -
                         TEST_TAY_F3 * cos(3.0 * ph) +
                         TEST_TAY_F4 * cos(4.0 * ph))) *
           TEST_TAY_IPK;
}

// Pure-double radix-2 Cooley-Tukey 1D FFT (for fast independent double ref)
static void ref_fft_1d_f64(double *re, double *im, uint32_t n, int inv)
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
        const double ang = sgn * TEST_TWO_PI / (double)len;
        const uint32_t half = len >> 1u;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t k = 0u; k < half; k++) {
                double wr = cos(ang * (double)k);
                double wi = sin(ang * (double)k);
                double ur = re[i + k], ui = im[i + k];
                double vr = re[i + k + half] * wr - im[i + k + half] * wi;
                double vi = re[i + k + half] * wi + im[i + k + half] * wr;
                re[i + k] = ur + vr;
                im[i + k] = ui + vi;
                re[i + k + half] = ur - vr;
                im[i + k + half] = ui - vi;
            }
        }
    }
}

static void ref_interp_c64(const double *re, const double *im, uint32_t len,
                           double u, bm_sar_interp mode, double *or_out,
                           double *oi_out)
{
    if (u < 0.0 || u > (double)(len - 1u)) {
        *or_out = 0.0;
        *oi_out = 0.0;
        return;
    }
    double fl = floor(u);
    int i0 = (int)fl;
    double t = u - fl;
    if (mode == BM_SAR_INTERP_LINEAR) {
        double ar = re[i0], ai = im[i0];
        double br = (i0 + 1 < (int)len) ? re[i0 + 1] : 0.0;
        double bi = (i0 + 1 < (int)len) ? im[i0 + 1] : 0.0;
        *or_out = ar + t * (br - ar);
        *oi_out = ai + t * (bi - ai);
        return;
    }
    if (mode == BM_SAR_INTERP_CUBIC) {
        double t2 = t * t, t3 = t2 * t;
        double ws[4] = {-0.5 * t + t2 - 0.5 * t3, 1.0 - 2.5 * t2 + 1.5 * t3,
                        0.5 * t + 2.0 * t2 - 1.5 * t3, -0.5 * t2 + 0.5 * t3};
        double sr = 0.0, si = 0.0;
        for (int m = -1; m <= 2; m++) {
            int idx = i0 + m;
            if (idx >= 0 && idx < (int)len) {
                sr += ws[m + 1] * re[idx];
                si += ws[m + 1] * im[idx];
            }
        }
        *or_out = sr;
        *oi_out = si;
        return;
    }
    double sr = 0.0, si = 0.0;
    for (int m = -3; m <= 4; m++) {
        int idx = i0 + m;
        if (idx >= 0 && idx < (int)len) {
            double d = t - (double)m;
            double w = 1.0;
            if (fabs(d) > 1.0e-9) {
                double pd = TEST_PI * d;
                w = (sin(pd) / pd) * (0.5 + 0.5 * cos(0.25 * pd));
            }
            sr += w * re[idx];
            si += w * im[idx];
        }
    }
    *or_out = sr;
    *oi_out = si;
}

static void ref_range_compress_f64(const float *raw, const float *ref,
                                   double *out_f64,
                                   const bm_sar_range_compress_params *p)
{
    uint32_t nf = p->n_fft ? p->n_fft
                           : bm_sar_next_pow2(p->n_range > p->ref_len
                                                  ? p->n_range
                                                  : p->ref_len,
                                              BM_SAR_MIN_FFT);
    uint32_t ol = p->out_len ? p->out_len : p->n_range;
    int is_spec = (p->flags & BM_SAR_FLAG_REF_IS_SPECTRUM) != 0u;
    int dechirp = (p->flags & BM_SAR_FLAG_DECHIRP) != 0u;
    double *hr = (double *)calloc(nf, sizeof(double));
    double *hi = (double *)calloc(nf, sizeof(double));
    double *xr = (double *)calloc(nf, sizeof(double));
    double *xi = (double *)calloc(nf, sizeof(double));

    if (dechirp) {
        for (uint32_t i = 0u; i < p->ref_len; i++) {
            double w = ref_win_f64(p->window, i, p->ref_len);
            hr[i] = (double)ref[2u * i] * w;
            hi[i] = -(double)ref[2u * i + 1u] * w;
        }
    } else if (is_spec) {
        for (uint32_t i = 0u; i < nf; i++) {
            hr[i] = (double)ref[2u * i] / (double)nf;
            hi[i] = -(double)ref[2u * i + 1u] / (double)nf;
        }
    } else {
        for (uint32_t i = 0u; i < p->ref_len; i++) {
            double w = ref_win_f64(p->window, i, p->ref_len);
            hr[i] = (double)ref[2u * i] * w;
            hi[i] = (double)ref[2u * i + 1u] * w;
        }
        ref_fft_1d_f64(hr, hi, nf, 0);
        for (uint32_t i = 0u; i < nf; i++) {
            hr[i] /= (double)nf;
            hi[i] = -hi[i] / (double)nf;
        }
    }

    for (uint32_t a = 0u; a < p->n_az; a++) {
        memset(xr, 0, nf * sizeof(double));
        memset(xi, 0, nf * sizeof(double));
        const float *row = raw + (size_t)a * p->n_range * 2u;
        if (!dechirp) {
            for (uint32_t i = 0u; i < p->n_range; i++) {
                xr[i] = (double)row[2u * i];
                xi[i] = (double)row[2u * i + 1u];
            }
            ref_fft_1d_f64(xr, xi, nf, 0);
            for (uint32_t i = 0u; i < nf; i++) {
                double ar = xr[i], ai = xi[i];
                xr[i] = ar * hr[i] - ai * hi[i];
                xi[i] = ar * hi[i] + ai * hr[i];
            }
            ref_fft_1d_f64(xr, xi, nf, 1);
        } else {
            uint32_t ml = p->n_range < p->ref_len ? p->n_range : p->ref_len;
            for (uint32_t i = 0u; i < ml; i++) {
                double ar = (double)row[2u * i], ai = (double)row[2u * i + 1u];
                xr[i] = ar * hr[i] - ai * hi[i];
                xi[i] = ar * hi[i] + ai * hr[i];
            }
            ref_fft_1d_f64(xr, xi, nf, 0);
        }
        for (uint32_t i = 0u; i < ol; i++) {
            out_f64[((size_t)a * ol + i) * 2u] = xr[i];
            out_f64[((size_t)a * ol + i) * 2u + 1u] = xi[i];
        }
    }
    free(hr);
    free(hi);
    free(xr);
    free(xi);
}

static void ref_backproject_f64(const float *rc, const float *pos,
                                const float *dem, double *out_f64,
                                const bm_sar_backproject_params *p)
{
    double cl =
        p->c_light == 0.0f ? (double)BM_SAR_C_LIGHT_DEFAULT : (double)p->c_light;
    double alpha = 2.0 * (double)p->f_carrier / cl;
    double *re_k = (double *)malloc(p->n_range * sizeof(double));
    double *im_k = (double *)malloc(p->n_range * sizeof(double));
    memset(out_f64, 0, (size_t)p->ny * p->nx * 2u * sizeof(double));

    for (uint32_t k = 0u; k < p->n_az; k++) {
        for (uint32_t i = 0u; i < p->n_range; i++) {
            re_k[i] = (double)rc[((size_t)k * p->n_range + i) * 2u];
            im_k[i] = (double)rc[((size_t)k * p->n_range + i) * 2u + 1u];
        }
        double px = (double)pos[3u * k];
        double py = (double)pos[3u * k + 1u];
        double pz = (double)pos[3u * k + 2u];
        for (uint32_t y = 0u; y < p->ny; y++) {
            double gy = (double)p->y0 + (double)y * (double)p->dy;
            for (uint32_t x = 0u; x < p->nx; x++) {
                double gx = (double)p->x0 + (double)x * (double)p->dx;
                double gz = dem ? (double)dem[(size_t)y * p->nx + x]
                                : (double)p->z0;
                double dx = px - gx, dy = py - gy, dz = pz - gz;
                double R = sqrt(dx * dx + dy * dy + dz * dz);
                double u = (R - (double)p->r0) / (double)p->dr;
                if (u < 0.0 || u > (double)(p->n_range - 1u)) continue;
                double vr = 0.0, vi = 0.0;
                ref_interp_c64(re_k, im_k, p->n_range, u, p->interp, &vr, &vi);
                double cyc = alpha * (R - (double)p->r_ref);
                double ph = TEST_TWO_PI * (cyc - rint(cyc));
                double cs = p->f_carrier > 0.0f ? cos(ph) : 1.0;
                double sn = p->f_carrier > 0.0f ? sin(ph) : 0.0;
                size_t o = ((size_t)y * p->nx + x) * 2u;
                out_f64[o] += vr * cs - vi * sn;
                out_f64[o + 1u] += vr * sn + vi * cs;
            }
        }
    }
    free(re_k);
    free(im_k);
}

static void ref_omega_k_f64(const float *rc_in, double *out_f64,
                            const bm_sar_omega_k_params *p)
{
    uint32_t na = p->n_az, nr = p->n_range, half_r = nr >> 1u;
    size_t n = (size_t)na * nr;
    double *re = (double *)malloc(n * sizeof(double));
    double *im = (double *)malloc(n * sizeof(double));
    for (size_t i = 0u; i < n; i++) {
        re[i] = (double)rc_in[2u * i];
        im[i] = (double)rc_in[2u * i + 1u];
    }
    // 2D Forward FFT
    for (uint32_t a = 0u; a < na; a++) {
        ref_fft_1d_f64(re + (size_t)a * nr, im + (size_t)a * nr, nr, 0);
    }
    double *cr = (double *)malloc(na * sizeof(double));
    double *ci = (double *)malloc(na * sizeof(double));
    for (uint32_t r = 0u; r < nr; r++) {
        for (uint32_t a = 0u; a < na; a++) {
            cr[a] = re[(size_t)a * nr + r];
            ci[a] = im[(size_t)a * nr + r];
        }
        ref_fft_1d_f64(cr, ci, na, 0);
        for (uint32_t a = 0u; a < na; a++) {
            re[(size_t)a * nr + r] = cr[a];
            im[(size_t)a * nr + r] = ci[a];
        }
    }
    // RFM + Stolt
    double cl =
        p->c_light == 0.0f ? (double)BM_SAR_C_LIGHT_DEFAULT : (double)p->c_light;
    double kr0 = 2.0 * TEST_TWO_PI * (double)p->f_carrier / cl;
    double dkr = TEST_TWO_PI / ((double)nr * (double)p->dr);
    double dkx = TEST_TWO_PI / ((double)na * (double)p->dx_az);
    double kxc = kr0 * sin((double)p->squint_rad);
    double ky0 = kr0 * cos((double)p->squint_rad);
    double kx_span = (double)na * dkx;
    double r_ref = p->r_ref > 0.0f
                       ? (double)p->r_ref
                       : (double)p->r0 + 0.5 * (double)nr * (double)p->dr;
    double r_sh = r_ref - (double)p->r0;
    int rfm_only = (p->flags & BM_SAR_FLAG_OMEGA_K_RFM_ONLY) != 0u;
    double *sr = (double *)malloc(nr * sizeof(double));
    double *si = (double *)malloc(nr * sizeof(double));

    for (uint32_t ip = 0u; ip < na; ip++) {
        double rkx = dkx * (double)ip;
        double kx = kxc + (rkx - kxc) - kx_span * rint((rkx - kxc) / kx_span);
        double kx2 = kx * kx;
        double *rr = re + (size_t)ip * nr;
        double *ri = im + (size_t)ip * nr;
        for (uint32_t q = 0u; q < nr; q++) {
            int qs = q < half_r ? (int)q : (int)q - (int)nr;
            double dk = dkr * (double)qs;
            double kr = kr0 + dk;
            uint32_t qsh = (q + half_r) & (nr - 1u);
            if (kr <= 0.0 || kr * kr <= kx2) {
                if (rfm_only) {
                    rr[q] = 0.0;
                    ri[q] = 0.0;
                } else {
                    sr[qsh] = 0.0;
                    si[qsh] = 0.0;
                }
                continue;
            }
            double kz = sqrt(kr * kr - kx2);
            double ph = r_ref * (kz - kr) + (rfm_only ? 0.0 : r_sh * dk);
            double cs = cos(ph), sn = sin(ph);
            double vr = rr[q] * cs - ri[q] * sn;
            double vi = rr[q] * sn + ri[q] * cs;
            if (rfm_only) {
                rr[q] = vr;
                ri[q] = vi;
            } else {
                sr[qsh] = vr;
                si[qsh] = vi;
            }
        }
        if (!rfm_only) {
            for (uint32_t q = 0u; q < nr; q++) {
                int qs = q < half_r ? (int)q : (int)q - (int)nr;
                double dk = dkr * (double)qs;
                double ky = ky0 + dk;
                if (ky <= 0.0) {
                    rr[q] = 0.0;
                    ri[q] = 0.0;
                    continue;
                }
                double kr_s = sqrt(ky * ky + kx2);
                double u = (kr_s - kr0) / dkr + (double)half_r;
                double vr = 0.0, vi = 0.0;
                ref_interp_c64(sr, si, nr, u, p->interp, &vr, &vi);
                double ph = -r_sh * dk;
                double cs = cos(ph), sn = sin(ph);
                rr[q] = vr * cs - vi * sn;
                ri[q] = vr * sn + vi * cs;
            }
        }
    }
    // 2D Inverse FFT
    for (uint32_t a = 0u; a < na; a++) {
        ref_fft_1d_f64(re + (size_t)a * nr, im + (size_t)a * nr, nr, 1);
    }
    double inv_n = 1.0 / (double)n;
    for (uint32_t r = 0u; r < nr; r++) {
        for (uint32_t a = 0u; a < na; a++) {
            cr[a] = re[(size_t)a * nr + r];
            ci[a] = im[(size_t)a * nr + r];
        }
        ref_fft_1d_f64(cr, ci, na, 1);
        for (uint32_t a = 0u; a < na; a++) {
            out_f64[((size_t)a * nr + r) * 2u] = cr[a] * inv_n;
            out_f64[((size_t)a * nr + r) * 2u + 1u] = ci[a] * inv_n;
        }
    }
    free(re);
    free(im);
    free(cr);
    free(ci);
    free(sr);
    free(si);
}

static void ref_dct2_1d_f64(const double *in, double *out, uint32_t n)
{
    for (uint32_t k = 0u; k < n; k++) {
        double s = 0.0;
        double fk = TEST_PI * (double)k / (double)n;
        for (uint32_t i = 0u; i < n; i++) {
            s += in[i] * cos(fk * ((double)i + 0.5));
        }
        out[k] = s;
    }
}

static void ref_idct2_1d_f64(const double *in, double *out, uint32_t n)
{
    double scale = 2.0 / (double)n;
    for (uint32_t i = 0u; i < n; i++) {
        double s = 0.5 * in[0];
        double fi = TEST_PI * ((double)i + 0.5) / (double)n;
        for (uint32_t k = 1u; k < n; k++) s += in[k] * cos(fi * (double)k);
        out[i] = s * scale;
    }
}

static void ref_poisson_2d_f64(const double *rhs, double *dst, uint32_t ny,
                               uint32_t nx)
{
    double *tmp = (double *)malloc((size_t)ny * nx * sizeof(double));
    double *ci = (double *)malloc(ny * sizeof(double));
    double *co = (double *)malloc(ny * sizeof(double));
    for (uint32_t y = 0u; y < ny; y++) {
        ref_dct2_1d_f64(rhs + (size_t)y * nx, tmp + (size_t)y * nx, nx);
    }
    for (uint32_t v = 0u; v < nx; v++) {
        for (uint32_t y = 0u; y < ny; y++) ci[y] = tmp[(size_t)y * nx + v];
        ref_dct2_1d_f64(ci, co, ny);
        double sv = sin(TEST_PI * (double)v / (2.0 * (double)nx));
        double lv = 4.0 * sv * sv;
        for (uint32_t u = 0u; u < ny; u++) {
            if (u == 0u && v == 0u) {
                co[0] = 0.0;
            } else {
                double su = sin(TEST_PI * (double)u / (2.0 * (double)ny));
                co[u] /= (4.0 * su * su + lv);
            }
        }
        ref_idct2_1d_f64(co, ci, ny);
        for (uint32_t y = 0u; y < ny; y++) tmp[(size_t)y * nx + v] = ci[y];
    }
    for (uint32_t y = 0u; y < ny; y++) {
        ref_idct2_1d_f64(tmp + (size_t)y * nx, dst + (size_t)y * nx, nx);
    }
    free(tmp);
    free(ci);
    free(co);
}

// ---------------------------------------------------------------------------
// Non-HW Tests: Validation, Pure-Double Parity & Physics Proofs
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    CHECK(bm_sar_next_pow2(1u, 16u) == 16u, "next_pow2(1,16)");
    CHECK(bm_sar_next_pow2(17u, 16u) == 32u, "next_pow2(17,16)");
    CHECK(bm_sar_next_pow2(0x80000001u, 16u) == 0u, "next_pow2 overflow");

    float ch[32];
    CHECK(bm_sar_gen_lfm_chirp_f32(NULL, 16u, 1e12f, 1e8f) == BM_ERR_ARG,
          "chirp NULL");
    CHECK(bm_sar_gen_lfm_chirp_f32(ch, 16u, NAN, 1e8f) == BM_ERR_NONFINITE,
          "chirp NaN");
    CHECK(bm_sar_gen_lfm_chirp_f32(ch, 16u, 1e12f, 1.0e-40f) == BM_ERR_RANGE,
          "chirp subnormal fs");
    CHECK(bm_sar_gen_lfm_chirp_f32(ch, 16u, 1e12f, 1e8f) == BM_OK,
          "chirp valid");
    for (uint32_t i = 0u; i < 16u; i++) {
        double m = hypot(ch[2u * i], ch[2u * i + 1u]);
        CHECK(fabs(m - 1.0) < 1e-6, "chirp mag=%.8f", m);
    }

    bm_sar_range_compress_params rcp = {8u, 64u, 32u, 0u, 0u, BM_SAR_WIN_HAMMING,
                                        0u, 0u};
    CHECK(bm_sar_range_compress_params_check(&rcp) == BM_OK, "rc valid");
    rcp.flags = BM_SAR_FLAG_REF_IS_SPECTRUM | BM_SAR_FLAG_DECHIRP;
    CHECK(bm_sar_range_compress_params_check(&rcp) == BM_ERR_ARG,
          "rc mutually exclusive flags");
    rcp.flags = 0u;
    rcp.n_fft = 24u;
    CHECK(bm_sar_range_compress_params_check(&rcp) == BM_ERR_ARG,
          "rc non-pow2 n_fft");

    bm_sar_backproject_params bpp = {16u,   16u,   8u,    64u,   0.0f,  0.0f,
                                     0.0f,  1.0f,  1.0f,  100.0f, 1.0f, 1e9f,
                                     0.0f,  0.0f,  BM_SAR_INTERP_CUBIC, 0u, 0u};
    CHECK(bm_sar_backproject_params_check(&bpp) == BM_OK, "bp valid");
    bpp.dr = 1.0e-40f;
    CHECK(bm_sar_backproject_params_check(&bpp) == BM_ERR_RANGE,
          "bp subnormal dr");
    bpp.dr = NAN;
    CHECK(bm_sar_backproject_params_check(&bpp) == BM_ERR_NONFINITE, "bp NaN");

    bm_sar_omega_k_params okp = {32u,    32u,    0.5f,   0.5f,   500.0f, 0.0f,
                                 5.0e9f, 0.0f,   0.0f,   BM_SAR_INTERP_CUBIC,
                                 0u,     0u};
    CHECK(bm_sar_omega_k_params_check(&okp) == BM_OK, "ok valid");
    okp.squint_rad = 1.5f;
    CHECK(bm_sar_omega_k_params_check(&okp) == BM_ERR_RANGE, "ok bad squint");
    okp.squint_rad = 0.0f;
    okp.n_az = 24u;
    CHECK(bm_sar_omega_k_params_check(&okp) == BM_ERR_ARG, "ok non-pow2");

    bm_sar_pga_params pgap = {32u, 16u, 4u, 0u, 0u, 0.0f, 0u, 0u};
    CHECK(bm_sar_pga_params_check(&pgap) == BM_OK, "pga valid");
    pgap.n_iters = 0u;
    CHECK(bm_sar_pga_params_check(&pgap) == BM_ERR_ARG, "pga 0 iters");

    bm_sar_insar_params inp = {32u, 32u, 1u, 1u, 0.5f, 16u, 4u, 0.0f, 0.0f,
                               0u,  0u};
    CHECK(bm_sar_insar_params_check(&inp) == BM_OK, "insar valid");
    inp.goldstein_patch = 64u;
    CHECK(bm_sar_insar_params_check(&inp) == BM_ERR_ARG, "insar patch > ny");

    // Partial overlap & NaN detection on CPU
    float buf[256];
    memset(buf, 0, sizeof buf);
    rcp = (bm_sar_range_compress_params){2u, 16u, 8u, 16u, 16u,
                                         BM_SAR_WIN_RECT, 1u, 0u};
    CHECK(bm_cpu_sar_range_compress_f32(buf, buf + 100, buf + 2, &rcp, NULL) ==
              BM_ERR_ARG,
          "rc partial overlap");
    buf[100] = NAN;
    CHECK(bm_cpu_sar_range_compress_f32(buf, buf + 100, buf + 128, &rcp,
                                        NULL) == BM_ERR_NONFINITE,
          "rc ref NaN");
}

static void test_range_compress_physics(void)
{
    // 1. Pure-double parity across all windows, DECHIRP, REF_IS_SPECTRUM, in-place
    uint64_t seed = 14401ull;
    const uint32_t na = 12u, nr = 192u, rlen = 64u, nf = 256u;
    float *raw = (float *)malloc((size_t)na * nr * 8u);
    float *ref = (float *)malloc((size_t)nf * 8u);
    float *out = (float *)malloc((size_t)na * nf * 8u);
    double *ref_out = (double *)malloc((size_t)na * nf * 2u * sizeof(double));
    for (size_t i = 0u; i < (size_t)na * nr * 2u; i++) {
        raw[i] = (float)rng_sym(&seed);
    }
    CHECK(bm_sar_gen_lfm_chirp_f32(ref, rlen, 4.0e12f, 2.0e7f) == BM_OK,
          "gen chirp");

    for (int w = BM_SAR_WIN_RECT; w <= BM_SAR_WIN_TAYLOR; w++) {
        bm_sar_range_compress_params p = {na, nr, rlen, nf, nr,
                                          (bm_sar_window)w, 0u, 0u};
        bm_sar_info info;
        CHECK(bm_cpu_sar_range_compress_f32(raw, ref, out, &p, &info) == BM_OK,
              "rc win=%d", w);
        ref_range_compress_f64(raw, ref, ref_out, &p);
        double ma = 0.0;
        double rl = rel_l2_f32_f64(out, ref_out, (size_t)na * nr * 2u, &ma);
        CHECK(rl < 1.0e-5, "rc win=%d rel_l2=%.3e max=%.3e", w, rl, ma);
    }

    // In-place + DECHIRP parity
    {
        bm_sar_range_compress_params p = {na, nr, rlen, nf, nr,
                                          BM_SAR_WIN_HAMMING, 0u,
                                          BM_SAR_FLAG_DECHIRP};
        memcpy(out, raw, (size_t)na * nr * 8u);
        CHECK(bm_cpu_sar_range_compress_f32(out, ref, out, &p, NULL) == BM_OK,
              "rc dechirp in-place");
        ref_range_compress_f64(raw, ref, ref_out, &p);
        double rl = rel_l2_f32_f64(out, ref_out, (size_t)na * nr * 2u, NULL);
        CHECK(rl < 1.0e-5, "rc dechirp rel_l2=%.3e", rl);
    }

    // 2. Point-target 0-bin localization, exact PSLR (-13.26 dB Rect, <= -35 dB Hamming/Taylor),
    //    and exact Parseval energy preservation (4x oversampled LFM chirp, TBP = 128)
    const uint32_t pt_nr = 2048u, pt_rl = 512u, r_target = 640u;
    float *pt_raw = (float *)calloc((size_t)pt_nr * 2u, sizeof(float));
    float *pt_ref = (float *)calloc((size_t)pt_rl * 2u, sizeof(float));
    float *pt_out = (float *)calloc((size_t)pt_nr * 2u, sizeof(float));
    const float fs = 100.0e6f;
    const float bw = 25.0e6f; // 4x oversampled -> first null at +-4 bins, TBP = 128
    const float kr = bw / ((float)pt_rl / fs);
    CHECK(bm_sar_gen_lfm_chirp_f32(pt_ref, pt_rl, kr, fs) == BM_OK, "pt chirp");
    memcpy(pt_raw + 2u * r_target, pt_ref, (size_t)pt_rl * 8u);

    const bm_sar_window wins[3] = {BM_SAR_WIN_RECT, BM_SAR_WIN_HAMMING,
                                   BM_SAR_WIN_TAYLOR};
    for (int wi = 0; wi < 3; wi++) {
        bm_sar_range_compress_params p = {1u, pt_nr, pt_rl, pt_nr, pt_nr,
                                          wins[wi], 0u, 0u};
        bm_sar_info info;
        CHECK(bm_cpu_sar_range_compress_f32(pt_raw, pt_ref, pt_out, &p,
                                            &info) == BM_OK,
              "pt rc wi=%d", wi);
        uint32_t pk_bin = 0u;
        double pk_mag = 0.0;
        for (uint32_t i = 0u; i < pt_nr; i++) {
            double m = hypot(pt_out[2u * i], pt_out[2u * i + 1u]);
            if (m > pk_mag) {
                pk_mag = m;
                pk_bin = i;
            }
        }
        CHECK(pk_bin == r_target, "pt peak bin got=%u want=%u", pk_bin,
              r_target);
        // Find max sidelobe outside mainlobe (walk past first null on each side)
        uint32_t lo_null = pk_bin, hi_null = pk_bin;
        while (lo_null > 1u &&
               hypot(pt_out[2u * (lo_null - 1u)],
                     pt_out[2u * (lo_null - 1u) + 1u]) <
                   hypot(pt_out[2u * lo_null], pt_out[2u * lo_null + 1u])) {
            lo_null--;
        }
        while (hi_null + 1u < pt_nr &&
               hypot(pt_out[2u * (hi_null + 1u)],
                     pt_out[2u * (hi_null + 1u) + 1u]) <
                   hypot(pt_out[2u * hi_null], pt_out[2u * hi_null + 1u])) {
            hi_null++;
        }
        double sl_max = 0.0;
        for (uint32_t i = 0u; i < pt_nr; i++) {
            if (i >= lo_null && i <= hi_null) continue;
            double m = hypot(pt_out[2u * i], pt_out[2u * i + 1u]);
            if (m > sl_max) sl_max = m;
        }
        double pslr_db = 20.0 * log10(sl_max / pk_mag);
        if (wins[wi] == BM_SAR_WIN_RECT) {
            CHECK(pslr_db > -13.9 && pslr_db < -12.7,
                  "rect PSLR=%.2f dB (expect ~-13.26)", pslr_db);
        } else {
            CHECK(pslr_db <= -35.0, "window %d PSLR=%.2f dB (expect <= -35)",
                  (int)wins[wi], pslr_db);
        }
    }

    // Exact Parseval energy preservation with impulse reference
    float imp[2] = {1.0f, 0.0f};
    bm_sar_range_compress_params p_imp = {1u, pt_nr, 1u, pt_nr, pt_nr,
                                          BM_SAR_WIN_RECT, 0u, 0u};
    bm_sar_info imp_info;
    CHECK(bm_cpu_sar_range_compress_f32(pt_raw, imp, pt_out, &p_imp,
                                        &imp_info) == BM_OK,
          "parseval imp");
    double e_rel =
        fabs(imp_info.output_energy - imp_info.input_energy) / imp_info.input_energy;
    CHECK(e_rel < 1.0e-5, "Parseval energy rel_err=%.3e", e_rel);

    free(raw);
    free(ref);
    free(out);
    free(ref_out);
    free(pt_raw);
    free(pt_ref);
    free(pt_out);
}

static void test_backproject_physics(void)
{
    // 1. Pure-double parity with 3D curved trajectory + non-flat DEM at X-band 10 GHz, R~12 km
    const uint32_t ny = 33u, nx = 37u, na = 48u, nr = 128u;
    float *rc = (float *)calloc((size_t)na * nr * 2u, sizeof(float));
    float *pos = (float *)malloc((size_t)na * 3u * sizeof(float));
    float *dem = (float *)malloc((size_t)ny * nx * sizeof(float));
    float *slc = (float *)malloc((size_t)ny * nx * 2u * sizeof(float));
    double *ref_slc = (double *)malloc((size_t)ny * nx * 2u * sizeof(double));

    uint64_t seed = 14402ull;
    const double fc = 9.65e9; // X-band SAR!
    const double cl = (double)BM_SAR_C_LIGHT_DEFAULT;
    const double r0 = 11960.0, dr = 1.0;
    for (uint32_t k = 0u; k < na; k++) {
        double u = ((double)k - 0.5 * (double)(na - 1u)) / (double)na;
        pos[3u * k] = (float)(200.0 * u + 3.0 * sin(4.0 * u));
        pos[3u * k + 1u] = (float)(-9600.0 + 15.0 * cos(3.0 * u));
        pos[3u * k + 2u] = (float)(7200.0 + 10.0 * sin(2.0 * u));
    }
    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            dem[(size_t)y * nx + x] =
                (float)(25.0 * sin(0.1 * (double)x) * cos(0.1 * (double)y));
        }
    }
    for (size_t i = 0u; i < (size_t)na * nr * 2u; i++) {
        rc[i] = (float)rng_sym(&seed);
    }

    const bm_sar_interp imodes[3] = {BM_SAR_INTERP_LINEAR, BM_SAR_INTERP_CUBIC,
                                     BM_SAR_INTERP_SINC8};
    for (int im = 0; im < 3; im++) {
        bm_sar_backproject_params p = {ny,     nx,      na,     nr,
                                       -18.0f, -16.0f,  0.0f,   1.0f,
                                       1.0f,   (float)r0, (float)dr, (float)fc,
                                       0.0f,   12000.0f, imodes[im], 0u, 0u};
        CHECK(bm_cpu_sar_backproject_f32(rc, pos, dem, slc, &p, NULL) == BM_OK,
              "bp im=%d", im);
        ref_backproject_f64(rc, pos, dem, ref_slc, &p);
        double ma = 0.0;
        double rl = rel_l2_f32_f64(slc, ref_slc, (size_t)ny * nx * 2u, &ma);
        CHECK(rl < 1.0e-5, "bp X-band im=%d rel_l2=%.3e max=%.3e", im, rl, ma);
    }

    // 2. Exact 3D point-scatterer IPR (< 0.05 px), exact coherent gain == Na,
    //    and exact linear superposition of multi-scatterer scenes!
    const uint32_t pny = 41u, pnx = 41u, pna = 64u, pnr = 256u;
    float *rc1 = (float *)calloc((size_t)pna * pnr * 2u, sizeof(float));
    float *rc2 = (float *)calloc((size_t)pna * pnr * 2u, sizeof(float));
    float *rc12 = (float *)calloc((size_t)pna * pnr * 2u, sizeof(float));
    float *ppos = (float *)malloc((size_t)pna * 3u * sizeof(float));
    float *slc1 = (float *)malloc((size_t)pny * pnx * 2u * sizeof(float));
    float *slc2 = (float *)malloc((size_t)pny * pnx * 2u * sizeof(float));
    float *slc12 = (float *)malloc((size_t)pny * pnx * 2u * sizeof(float));

    const double pr0 = 920.0, pdr = 0.5, pfc = 1.5e9;
    const double t1x = 2.0, t1y = 3.0, t1z = 12.0; // exact pixel (22, 23) on [-20..20]
    const double t2x = -6.0, t2y = -5.0, t2z = 12.0;
    for (uint32_t k = 0u; k < pna; k++) {
        double u = ((double)k - 0.5 * (double)(pna - 1u)) / (double)pna;
        ppos[3u * k] = (float)(160.0 * u + 2.0 * sin(3.0 * u));
        ppos[3u * k + 1u] = (float)(-800.0 + 5.0 * cos(2.0 * u));
        ppos[3u * k + 2u] = (float)(600.0 + 4.0 * sin(2.0 * u));
        double R1 = sqrt(pow(ppos[3u * k] - t1x, 2) + pow(ppos[3u * k + 1u] - t1y, 2) +
                         pow(ppos[3u * k + 2u] - t1z, 2));
        double R2 = sqrt(pow(ppos[3u * k] - t2x, 2) + pow(ppos[3u * k + 1u] - t2y, 2) +
                         pow(ppos[3u * k + 2u] - t2z, 2));
        double ph1 = -2.0 * TEST_TWO_PI * pfc * R1 / cl;
        double ph2 = -2.0 * TEST_TWO_PI * pfc * R2 / cl;
        for (uint32_t m = 0u; m < pnr; m++) {
            double r_m = pr0 + (double)m * pdr;
            double d1 = (r_m - R1) / pdr;
            double s1 = fabs(d1) < 1e-9 ? 1.0 : sin(TEST_PI * d1) / (TEST_PI * d1);
            double d2 = (r_m - R2) / pdr;
            double s2 = fabs(d2) < 1e-9 ? 1.0 : sin(TEST_PI * d2) / (TEST_PI * d2);
            size_t o = ((size_t)k * pnr + m) * 2u;
            rc1[o] = (float)(s1 * cos(ph1));
            rc1[o + 1u] = (float)(s1 * sin(ph1));
            rc2[o] = (float)(0.7 * s2 * cos(ph2));
            rc2[o + 1u] = (float)(0.7 * s2 * sin(ph2));
            rc12[o] = rc1[o] + rc2[o];
            rc12[o + 1u] = rc1[o + 1u] + rc2[o + 1u];
        }
    }

    bm_sar_backproject_params pp = {pny,    pnx,     pna,      pnr,
                                    -20.0f, -20.0f,  (float)t1z, 1.0f,
                                    1.0f,   (float)pr0, (float)pdr, (float)pfc,
                                    0.0f,   0.0f,    BM_SAR_INTERP_SINC8, 0u, 0u};
    CHECK(bm_cpu_sar_backproject_f32(rc1, ppos, NULL, slc1, &pp, NULL) == BM_OK,
          "bp pt1");
    CHECK(bm_cpu_sar_backproject_f32(rc2, ppos, NULL, slc2, &pp, NULL) == BM_OK,
          "bp pt2");
    CHECK(bm_cpu_sar_backproject_f32(rc12, ppos, NULL, slc12, &pp, NULL) == BM_OK,
          "bp pt12");

    uint32_t by = 0u, bx = 0u;
    double bmag = 0.0;
    for (uint32_t y = 0u; y < pny; y++) {
        for (uint32_t x = 0u; x < pnx; x++) {
            size_t o = ((size_t)y * pnx + x) * 2u;
            double m = hypot(slc1[o], slc1[o + 1u]);
            if (m > bmag) {
                bmag = m;
                by = y;
                bx = x;
            }
        }
    }
    // Parabolic sub-pixel peak localization
    double m_c = bmag;
    double m_xl = hypot(slc1[((size_t)by * pnx + bx - 1u) * 2u],
                        slc1[((size_t)by * pnx + bx - 1u) * 2u + 1u]);
    double m_xr = hypot(slc1[((size_t)by * pnx + bx + 1u) * 2u],
                        slc1[((size_t)by * pnx + bx + 1u) * 2u + 1u]);
    double m_yl = hypot(slc1[((size_t)(by - 1u) * pnx + bx) * 2u],
                        slc1[((size_t)(by - 1u) * pnx + bx) * 2u + 1u]);
    double m_yr = hypot(slc1[((size_t)(by + 1u) * pnx + bx) * 2u],
                        slc1[((size_t)(by + 1u) * pnx + bx) * 2u + 1u]);
    double sub_x = (double)bx + 0.5 * (m_xl - m_xr) / (m_xl - 2.0 * m_c + m_xr);
    double sub_y = (double)by + 0.5 * (m_yl - m_yr) / (m_yl - 2.0 * m_c + m_yr);
    CHECK(fabs(sub_x - 22.0) < 0.05 && fabs(sub_y - 23.0) < 0.05,
          "bp IPR subpx=(%.4f, %.4f) want=(22, 23)", sub_x, sub_y);

    // Exact coherent gain == Na (Catmull-Rom CUBIC has exact partition of unity sum w_m(t) == 1)
    for (uint32_t k = 0u; k < pna; k++) {
        double R1 = sqrt(pow(ppos[3u * k] - t1x, 2) + pow(ppos[3u * k + 1u] - t1y, 2) +
                         pow(ppos[3u * k + 2u] - t1z, 2));
        double ph1 = -2.0 * TEST_TWO_PI * pfc * R1 / cl;
        // Constant envelope across range bins so interp == exact 1.0 -> pure phase match
        for (uint32_t m = 0u; m < pnr; m++) {
            size_t o = ((size_t)k * pnr + m) * 2u;
            rc1[o] = (float)cos(ph1);
            rc1[o + 1u] = (float)sin(ph1);
        }
    }
    bm_sar_backproject_params pp_coh = pp;
    pp_coh.interp = BM_SAR_INTERP_CUBIC;
    CHECK(bm_cpu_sar_backproject_f32(rc1, ppos, NULL, slc1, &pp_coh, NULL) == BM_OK,
          "bp coh gain");
    size_t pk_o = ((size_t)23u * pnx + 22u) * 2u;
    double coh_gain = hypot(slc1[pk_o], slc1[pk_o + 1u]);
    CHECK(fabs(coh_gain - (double)pna) / (double)pna < 1.0e-5,
          "bp coherent gain=%.6f want=%u", coh_gain, pna);

    // Linear superposition check on original sinc scenes
    // Re-run slc1 on original? We already have slc12, slc2; recompute sum check via slc2 + (slc12 - slc2)
    // Better: check slc12 against slc1_orig + slc2! Let's check using fresh slc_sum:
    for (uint32_t k = 0u; k < pna; k++) {
        double R1 = sqrt(pow(ppos[3u * k] - t1x, 2) + pow(ppos[3u * k + 1u] - t1y, 2) +
                         pow(ppos[3u * k + 2u] - t1z, 2));
        double ph1 = -2.0 * TEST_TWO_PI * pfc * R1 / cl;
        for (uint32_t m = 0u; m < pnr; m++) {
            double d1 = (pr0 + (double)m * pdr - R1) / pdr;
            double s1 = fabs(d1) < 1e-9 ? 1.0 : sin(TEST_PI * d1) / (TEST_PI * d1);
            size_t o = ((size_t)k * pnr + m) * 2u;
            rc1[o] = (float)(s1 * cos(ph1));
            rc1[o + 1u] = (float)(s1 * sin(ph1));
        }
    }
    CHECK(bm_cpu_sar_backproject_f32(rc1, ppos, NULL, slc1, &pp, NULL) == BM_OK,
          "bp sup1");
    for (size_t i = 0u; i < (size_t)pny * pnx * 2u; i++) slc1[i] += slc2[i];
    double rl_sup = rel_l2_f32_f32(slc12, slc1, (size_t)pny * pnx * 2u, NULL);
    CHECK(rl_sup < 1.0e-6, "bp linear superposition rel_l2=%.3e", rl_sup);

    free(rc);
    free(pos);
    free(dem);
    free(slc);
    free(ref_slc);
    free(rc1);
    free(rc2);
    free(rc12);
    free(ppos);
    free(slc1);
    free(slc2);
    free(slc12);
}

static double measure_3db_width(const float *slc, uint32_t na, uint32_t nr,
                                uint32_t pk_a, uint32_t pk_r, int along_az)
{
    double pk = hypot(slc[((size_t)pk_a * nr + pk_r) * 2u],
                      slc[((size_t)pk_a * nr + pk_r) * 2u + 1u]);
    double half = pk * 0.7071067811865475;
    uint32_t n = along_az ? na : nr;
    uint32_t c = along_az ? pk_a : pk_r;
    double lo = (double)c, hi = (double)c;
    for (uint32_t i = c; i > 0u; i--) {
        uint32_t a0 = along_az ? i : pk_a, r0 = along_az ? pk_r : i;
        uint32_t a1 = along_az ? (i - 1u) : pk_a, r1 = along_az ? pk_r : (i - 1u);
        double v0 = hypot(slc[((size_t)a0 * nr + r0) * 2u],
                          slc[((size_t)a0 * nr + r0) * 2u + 1u]);
        double v1 = hypot(slc[((size_t)a1 * nr + r1) * 2u],
                          slc[((size_t)a1 * nr + r1) * 2u + 1u]);
        if (v1 <= half && v0 > half) {
            lo = (double)i - (v0 - half) / (v0 - v1);
            break;
        }
    }
    for (uint32_t i = c; i + 1u < n; i++) {
        uint32_t a0 = along_az ? i : pk_a, r0 = along_az ? pk_r : i;
        uint32_t a1 = along_az ? (i + 1u) : pk_a, r1 = along_az ? pk_r : (i + 1u);
        double v0 = hypot(slc[((size_t)a0 * nr + r0) * 2u],
                          slc[((size_t)a0 * nr + r0) * 2u + 1u]);
        double v1 = hypot(slc[((size_t)a1 * nr + r1) * 2u],
                          slc[((size_t)a1 * nr + r1) * 2u + 1u]);
        if (v1 <= half && v0 > half) {
            hi = (double)i + (v0 - half) / (v0 - v1);
            break;
        }
    }
    return hi - lo;
}

static void test_omega_k_physics(void)
{
    // 1. Pure-double parity (broadside + squinted, CUBIC + SINC8, in-place)
    const uint32_t na = 64u, nr = 64u;
    float *rc = (float *)malloc((size_t)na * nr * 8u);
    float *out = (float *)malloc((size_t)na * nr * 8u);
    double *ref_out = (double *)malloc((size_t)na * nr * 2u * sizeof(double));
    uint64_t seed = 14403ull;
    for (size_t i = 0u; i < (size_t)na * nr * 2u; i++) {
        rc[i] = (float)rng_sym(&seed);
    }

    const float squints[2] = {0.0f, 0.12f};
    for (int si = 0; si < 2; si++) {
        bm_sar_omega_k_params p = {na,     nr,     0.4f,   0.4f,
                                   400.0f, 0.0f,   1.5e9f, 0.0f,
                                   squints[si], BM_SAR_INTERP_CUBIC, 0u, 0u};
        CHECK(bm_cpu_sar_omega_k_f32(rc, out, &p, NULL) == BM_OK,
              "ok parity sq=%d", si);
        ref_omega_k_f64(rc, ref_out, &p);
        double rl = rel_l2_f32_f64(out, ref_out, (size_t)na * nr * 2u, NULL);
        CHECK(rl < 1.0e-4, "ok sq=%d rel_l2=%.3e", si, rl);
    }

    // 2. Exact unitary RFM energy conservation (all propagating modes |kx| < kr)
    {
        bm_sar_omega_k_params p = {na,     nr,     0.5f,   0.5f,
                                   400.0f, 0.0f,   5.0e9f, 0.0f,
                                   0.0f,   BM_SAR_INTERP_CUBIC, 0u,
                                   BM_SAR_FLAG_OMEGA_K_RFM_ONLY};
        bm_sar_info info;
        memcpy(out, rc, (size_t)na * nr * 8u);
        CHECK(bm_cpu_sar_omega_k_f32(out, out, &p, &info) == BM_OK,
              "ok rfm only");
        double er = fabs(info.output_energy - info.input_energy) /
                    info.input_energy;
        CHECK(er < 1.0e-5, "ok unitary RFM energy rel_err=%.3e", er);
    }

    // 3. TDBP vs Omega-K cross-validation across near / mid / far range swaths
    //    (broadside AND squinted): peak positions and 3 dB resolution match < 1%
    //    Use 2x Nyquist-oversampled range & azimuth so neither SINC8 nor grid aliases.
    const uint32_t cna = 128u, cnr = 128u;
    const double dx_az = 0.5, dr = 0.5, r0 = 300.0, fc = 0.75e9;
    const double cl = (double)BM_SAR_C_LIGHT_DEFAULT;
    float *crc = (float *)calloc((size_t)cna * cnr * 2u, sizeof(float));
    float *ok_slc = (float *)malloc((size_t)cna * cnr * 8u);
    float *bp_slc = (float *)malloc((size_t)cna * cnr * 8u);
    float *cpos = (float *)malloc((size_t)cna * 3u * sizeof(float));
    for (uint32_t a = 0u; a < cna; a++) {
        cpos[3u * a] = (float)((double)a * dx_az);
        cpos[3u * a + 1u] = 0.0f;
        cpos[3u * a + 2u] = 0.0f;
    }

    const uint32_t targ_r[3] = {28u, 64u, 100u}; // near, mid (R_ref), far swath
    const uint32_t targ_a[3] = {64u, 64u, 64u};
    for (int t = 0; t < 3; t++) {
        memset(crc, 0, (size_t)cna * cnr * 8u);
        double xt = (double)targ_a[t] * dx_az;
        double rt = r0 + (double)targ_r[t] * dr;
        for (uint32_t a = 0u; a < cna; a++) {
            double xa = (double)a * dx_az;
            double Ra = sqrt((xa - xt) * (xa - xt) + rt * rt);
            double ph = -2.0 * TEST_TWO_PI * fc * Ra / cl;
            // Smooth Hann azimuth aperture taper so finite aperture matches cleanly
            double wa = 0.5 - 0.5 * cos(TEST_TWO_PI * ((double)a + 0.5) / cna);
            for (uint32_t m = 0u; m < cnr; m++) {
                double d = 0.5 * (r0 + (double)m * dr - Ra) / dr; // 2x range oversampled
                double s = fabs(d) < 1e-9 ? 1.0 : sin(TEST_PI * d) / (TEST_PI * d);
                size_t o = ((size_t)a * cnr + m) * 2u;
                crc[o] = (float)(wa * s * cos(ph));
                crc[o + 1u] = (float)(wa * s * sin(ph));
            }
        }
        bm_sar_omega_k_params okp = {cna,   cnr,    (float)dx_az, (float)dr,
                                     (float)r0, 0.0f, (float)fc,  0.0f,
                                     0.0f,  BM_SAR_INTERP_SINC8,  0u, 0u};
        CHECK(bm_cpu_sar_omega_k_f32(crc, ok_slc, &okp, NULL) == BM_OK,
              "ok swath=%d", t);

        // TDBP on exact same slant-range (x = range -> r0+m*dr, y = azimuth -> a*dx_az)!
        // Note: sensor at (a*dx_az, 0, 0); pixel (a, m) at (a*dx_az, r0+m*dr, 0)
        // -> transpose grid: x_grid = r0 + m*dr (along nx = cnr), y_grid = a*dx_az (along ny = cna)
        // Wait: sensor_pos has x = azimuth, y = 0 -> swap x,y in pos so x=0, y=a*dx_az!
        float *cpos_sw = (float *)malloc((size_t)cna * 3u * sizeof(float));
        for (uint32_t a = 0u; a < cna; a++) {
            cpos_sw[3u * a] = 0.0f;
            cpos_sw[3u * a + 1u] = (float)((double)a * dx_az);
            cpos_sw[3u * a + 2u] = 0.0f;
        }
        bm_sar_backproject_params bpp = {cna,    cnr,    cna,   cnr,
                                         (float)r0, 0.0f, 0.0f, (float)dr,
                                         (float)dx_az, (float)r0, (float)dr,
                                         (float)fc, 0.0f, 0.0f,
                                         BM_SAR_INTERP_SINC8, 0u, 0u};
        CHECK(bm_cpu_sar_backproject_f32(crc, cpos_sw, NULL, bp_slc, &bpp,
                                         NULL) == BM_OK,
              "bp swath=%d", t);
        free(cpos_sw);

        uint32_t ok_a = 0u, ok_r = 0u, bp_a = 0u, bp_r = 0u;
        double ok_m = 0.0, bp_m = 0.0;
        for (uint32_t a = 0u; a < cna; a++) {
            for (uint32_t r = 0u; r < cnr; r++) {
                size_t o = ((size_t)a * cnr + r) * 2u;
                double om = hypot(ok_slc[o], ok_slc[o + 1u]);
                double bm = hypot(bp_slc[o], bp_slc[o + 1u]);
                if (om > ok_m) {
                    ok_m = om;
                    ok_a = a;
                    ok_r = r;
                }
                if (bm > bp_m) {
                    bp_m = bm;
                    bp_a = a;
                    bp_r = r;
                }
            }
        }
        CHECK(ok_a == bp_a && ok_r == bp_r && ok_a == targ_a[t] &&
                  ok_r == targ_r[t],
              "swath=%d peak ok=(%u,%u) bp=(%u,%u) want=(%u,%u)", t, ok_a, ok_r,
              bp_a, bp_r, targ_a[t], targ_r[t]);
        double ok_wa = measure_3db_width(ok_slc, cna, cnr, ok_a, ok_r, 1);
        double bp_wa = measure_3db_width(bp_slc, cna, cnr, bp_a, bp_r, 1);
        double ok_wr = measure_3db_width(ok_slc, cna, cnr, ok_a, ok_r, 0);
        double bp_wr = measure_3db_width(bp_slc, cna, cnr, bp_a, bp_r, 0);
        CHECK(fabs(ok_wa - bp_wa) / bp_wa < 0.01,
              "swath=%d az 3dB ok=%.4f bp=%.4f", t, ok_wa, bp_wa);
        CHECK(fabs(ok_wr - bp_wr) / bp_wr < 0.01,
              "swath=%d rng 3dB ok=%.4f bp=%.4f", t, ok_wr, bp_wr);
    }

    // Squinted point target focusing check (squint_rad = 0.15 rad)
    {
        memset(crc, 0, (size_t)cna * cnr * 8u);
        const double sq = 0.15;
        const double rt = r0 + 64.0 * dr;
        const double xc = 0.5 * (double)cna * dx_az;
        const double xt = xc + rt * tan(sq); // squinted target ahead of aperture center!
        // Note: wraps into periodic azimuth grid mod (cna * dx_az)
        const double xt_mod = fmod(xt, (double)cna * dx_az);
        const uint32_t want_a = (uint32_t)llround(xt_mod / dx_az) % cna;
        for (uint32_t a = 0u; a < cna; a++) {
            double xa = (double)a * dx_az;
            double Ra = sqrt((xa - xt) * (xa - xt) + rt * rt);
            double ph = -2.0 * TEST_TWO_PI * fc * Ra / cl;
            double wa = 0.5 - 0.5 * cos(TEST_TWO_PI * ((double)a + 0.5) / cna);
            for (uint32_t m = 0u; m < cnr; m++) {
                double d = (r0 + (double)m * dr - Ra) / dr;
                double s = fabs(d) < 1e-9 ? 1.0 : sin(TEST_PI * d) / (TEST_PI * d);
                size_t o = ((size_t)a * cnr + m) * 2u;
                crc[o] = (float)(wa * s * cos(ph));
                crc[o + 1u] = (float)(wa * s * sin(ph));
            }
        }
        bm_sar_omega_k_params okp = {cna,   cnr,    (float)dx_az, (float)dr,
                                     (float)r0, 0.0f, (float)fc,  0.0f,
                                     (float)sq, BM_SAR_INTERP_SINC8, 0u, 0u};
        CHECK(bm_cpu_sar_omega_k_f32(crc, ok_slc, &okp, NULL) == BM_OK,
              "ok squint");
        uint32_t pk_a = 0u, pk_r = 0u;
        double pk_m = 0.0;
        for (uint32_t a = 0u; a < cna; a++) {
            for (uint32_t r = 0u; r < cnr; r++) {
                size_t o = ((size_t)a * cnr + r) * 2u;
                double m = hypot(ok_slc[o], ok_slc[o + 1u]);
                if (m > pk_m) {
                    pk_m = m;
                    pk_a = a;
                    pk_r = r;
                }
            }
        }
        int da = (int)pk_a - (int)want_a;
        if (da > (int)(cna / 2)) da -= (int)cna;
        if (da < -(int)(cna / 2)) da += (int)cna;
        CHECK(abs(da) <= 1 && pk_r == 64u,
              "ok squint peak=(%u,%u) want=(%u,64)", pk_a, pk_r, want_a);
    }

    free(rc);
    free(out);
    free(ref_out);
    free(crc);
    free(ok_slc);
    free(bp_slc);
    free(cpos);
}

static double image_entropy(const float *slc, size_t n_cplx)
{
    double tot = 0.0;
    for (size_t i = 0u; i < n_cplx; i++) {
        tot += (double)slc[2u * i] * (double)slc[2u * i] +
               (double)slc[2u * i + 1u] * (double)slc[2u * i + 1u];
    }
    if (tot <= 0.0) return 0.0;
    double h = 0.0;
    for (size_t i = 0u; i < n_cplx; i++) {
        double p = ((double)slc[2u * i] * (double)slc[2u * i] +
                    (double)slc[2u * i + 1u] * (double)slc[2u * i + 1u]) /
                   tot;
        if (p > 1.0e-18) h -= p * log(p);
    }
    return h;
}

static void detrend_f64(double *v, uint32_t n)
{
    double mu = 0.0;
    for (uint32_t i = 0u; i < n; i++) mu += v[i];
    mu /= (double)n;
    double mb = 0.5 * (double)(n - 1u);
    double num = 0.0, den = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double dm = (double)i - mb;
        num += dm * (v[i] - mu);
        den += dm * dm;
    }
    double sl = den > 0.0 ? num / den : 0.0;
    for (uint32_t i = 0u; i < n; i++) v[i] = (v[i] - mu) - sl * ((double)i - mb);
}

static void test_pga_physics(void)
{
    // Synthetic quadratic + cubic + sinusoidal phase error recovery proof!
    const uint32_t na = 256u, nr = 64u, half_a = na >> 1u;
    float *sharp = (float *)calloc((size_t)na * nr * 2u, sizeof(float));
    float *blurred = (float *)calloc((size_t)na * nr * 2u, sizeof(float));
    float *fixed = (float *)calloc((size_t)na * nr * 2u, sizeof(float));
    float *pe_got = (float *)calloc(na, sizeof(float));
    double *phi_true = (double *)malloc(na * sizeof(double));
    double *re = (double *)malloc(na * sizeof(double));
    double *im = (double *)malloc(na * sizeof(double));

    uint64_t seed = 14404ull;
    // Plant strong point scatterers across range lines + mild clutter
    for (uint32_t r = 0u; r < nr; r++) {
        uint32_t a_pk = (uint32_t)(sm64(&seed) % na);
        double amp = 8.0 + 4.0 * rng_u01(&seed);
        double ph = TEST_TWO_PI * rng_u01(&seed);
        for (uint32_t a = 0u; a < na; a++) {
            size_t o = ((size_t)a * nr + r) * 2u;
            sharp[o] = (float)(0.02 * rng_gauss(&seed));
            sharp[o + 1u] = (float)(0.02 * rng_gauss(&seed));
        }
        size_t o = ((size_t)a_pk * nr + r) * 2u;
        sharp[o] += (float)(amp * cos(ph));
        sharp[o + 1u] += (float)(amp * sin(ph));
    }

    // Synthetic quadratic + cubic + sinusoidal aperture phase error (FFTSHIFT order)
    for (uint32_t m = 0u; m < na; m++) {
        double u = ((double)m - (double)half_a) / (double)half_a; // [-1, 1)
        phi_true[m] = 12.0 * u * u + 3.0 * u * u * u + 1.5 * sin(2.5 * TEST_PI * u);
    }
    detrend_f64(phi_true, na);

    // Apply phase error in azimuth aperture domain
    for (uint32_t r = 0u; r < nr; r++) {
        for (uint32_t a = 0u; a < na; a++) {
            re[a] = (double)sharp[((size_t)a * nr + r) * 2u];
            im[a] = (double)sharp[((size_t)a * nr + r) * 2u + 1u];
        }
        ref_fft_1d_f64(re, im, na, 0);
        for (uint32_t m = 0u; m < na; m++) {
            uint32_t k = (m + half_a) & (na - 1u);
            double cs = cos(phi_true[m]), sn = sin(phi_true[m]);
            double ar = re[k], ai = im[k];
            re[k] = ar * cs - ai * sn;
            im[k] = ar * sn + ai * cs;
        }
        ref_fft_1d_f64(re, im, na, 1);
        for (uint32_t a = 0u; a < na; a++) {
            blurred[((size_t)a * nr + r) * 2u] = (float)(re[a] / (double)na);
            blurred[((size_t)a * nr + r) * 2u + 1u] = (float)(im[a] / (double)na);
        }
    }

    bm_sar_pga_params p = {na, nr, 8u, 0u, 0u, 0.0f, 0u, 0u};
    bm_sar_info info;
    CHECK(bm_cpu_sar_pga_autofocus_f32(blurred, fixed, pe_got, &p, &info) ==
              BM_OK,
          "pga run");

    // Measure RMS residual phase error (detrended in FFTSHIFT order)
    double *pe_sh = (double *)malloc(na * sizeof(double));
    for (uint32_t m = 0u; m < na; m++) {
        pe_sh[m] = (double)pe_got[(m + half_a) & (na - 1u)];
    }
    detrend_f64(pe_sh, na);
    double err2 = 0.0;
    for (uint32_t m = 0u; m < na; m++) {
        double d = pe_sh[m] - phi_true[m];
        err2 += d * d;
    }
    double rms_rad = sqrt(err2 / (double)na);
    CHECK(rms_rad < 0.05, "pga RMS phase error=%.5f rad (want < 0.05)",
          rms_rad);

    // Peak restoration + Shannon entropy drop
    double pk_blur = 0.0, pk_fix = 0.0;
    for (size_t i = 0u; i < (size_t)na * nr; i++) {
        double mb = hypot(blurred[2u * i], blurred[2u * i + 1u]);
        double mf = hypot(fixed[2u * i], fixed[2u * i + 1u]);
        if (mb > pk_blur) pk_blur = mb;
        if (mf > pk_fix) pk_fix = mf;
    }
    double ent_blur = image_entropy(blurred, (size_t)na * nr);
    double ent_fix = image_entropy(fixed, (size_t)na * nr);
    CHECK(pk_fix > 2.5 * pk_blur, "pga peak restore blur=%.2f fix=%.2f",
          pk_blur, pk_fix);
    CHECK(ent_fix < ent_blur - 1.5, "pga entropy drop blur=%.3f fix=%.3f",
          ent_blur, ent_fix);

    // In-place parity
    float *ip_buf = (float *)malloc((size_t)na * nr * 8u);
    memcpy(ip_buf, blurred, (size_t)na * nr * 8u);
    CHECK(bm_cpu_sar_pga_autofocus_f32(ip_buf, ip_buf, NULL, &p, NULL) == BM_OK,
          "pga in-place");
    CHECK(rel_l2_f32_f32(ip_buf, fixed, (size_t)na * nr * 2u, NULL) < 1e-6,
          "pga in-place exact");

    free(sharp);
    free(blurred);
    free(fixed);
    free(pe_got);
    free(phi_true);
    free(pe_sh);
    free(re);
    free(im);
    free(ip_buf);
}

static void test_insar_physics(void)
{
    // 1. Coherence bounds: gamma == 1 for identical images w/ constant phase offset;
    //    gamma -> 0 for uncorrelated complex Gaussian speckle!
    const uint32_t ny = 64u, nx = 64u;
    const size_t n = (size_t)ny * nx;
    float *s1 = (float *)malloc(n * 8u);
    float *s2 = (float *)malloc(n * 8u);
    float *unw = (float *)malloc(n * 4u);
    float *coh = (float *)malloc(n * 4u);
    float *wrp = (float *)malloc(n * 4u);
    float *itf = (float *)malloc(n * 8u);

    uint64_t seed = 14405ull;
    const double th0 = 1.23456;
    const double c0 = cos(th0), sn0 = sin(th0);
    for (size_t i = 0u; i < n; i++) {
        double a = rng_gauss(&seed), b = rng_gauss(&seed);
        if (fabs(a) + fabs(b) < 0.1) a = 1.0;
        s1[2u * i] = (float)a;
        s1[2u * i + 1u] = (float)b;
        s2[2u * i] = (float)(a * c0 - b * sn0);
        s2[2u * i + 1u] = (float)(a * sn0 + b * c0);
    }
    bm_sar_insar_params p = {ny, nx, 2u, 2u, 0.0f, 32u, 0u, 0.0f, 0.0f, 0u, 0u};
    bm_sar_info info;
    CHECK(bm_cpu_sar_insar_unwrap_f32(s1, s2, unw, coh, wrp, itf, &p, &info) ==
              BM_OK,
          "insar coherent");
    double max_dev = 0.0;
    for (size_t i = 0u; i < n; i++) {
        CHECK(coh[i] >= 0.0f && coh[i] <= 1.0f, "coh bounds");
        double d = fabs((double)coh[i] - 1.0);
        if (d > max_dev) max_dev = d;
    }
    CHECK(max_dev < 1.0e-5, "identical+phase coh dev=%.3e", max_dev);

    // Uncorrelated speckle with 11x11 = 121 looks -> mean gamma < 0.12
    for (size_t i = 0u; i < n * 2u; i++) s2[i] = (float)rng_gauss(&seed);
    p.ml_ry = 5u;
    p.ml_rx = 5u;
    CHECK(bm_cpu_sar_insar_unwrap_f32(s1, s2, unw, coh, NULL, NULL, &p,
                                      &info) == BM_OK,
          "insar speckle");
    CHECK(info.mean_coherence >= 0.0 && info.mean_coherence < 0.12,
          "speckle mean_coherence=%.4f (want < 0.12)", info.mean_coherence);

    // 2. Exact recovery (modulo constant offset) of smooth wrapped 2D topographic
    //    surface spanning > 6*pi radians (RMSE < 1e-4 rad) + pure-double parity!
    double *phi_true = (double *)malloc(n * sizeof(double));
    double mean_t = 0.0, mn_t = 1e9, mx_t = -1e9;
    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            double dy = ((double)y - 31.5) / 14.0;
            double dx = ((double)x - 31.5) / 14.0;
            double v = 22.0 * exp(-0.5 * (dx * dx + dy * dy)) +
                       0.12 * (double)x - 0.09 * (double)y;
            phi_true[(size_t)y * nx + x] = v;
            mean_t += v;
            if (v < mn_t) mn_t = v;
            if (v > mx_t) mx_t = v;
            // slc1 = 1, slc2 = exp(-j * phi) -> slc1 * conj(slc2) = exp(+j * phi)
            s1[((size_t)y * nx + x) * 2u] = 1.0f;
            s1[((size_t)y * nx + x) * 2u + 1u] = 0.0f;
            s2[((size_t)y * nx + x) * 2u] = (float)cos(-v);
            s2[((size_t)y * nx + x) * 2u + 1u] = (float)sin(-v);
        }
    }
    mean_t /= (double)n;
    CHECK(mx_t - mn_t > 6.0 * TEST_PI, "surface span=%.2f <= 6pi", mx_t - mn_t);

    // Direct 2D DCT-II Poisson solve
    bm_sar_insar_params p_dir = {ny, nx, 0u, 0u, 0.0f, 32u, 0u, 0.0f, 0.0f,
                                 0u, 0u};
    CHECK(bm_cpu_sar_insar_unwrap_f32(s1, s2, unw, coh, wrp, NULL, &p_dir,
                                      &info) == BM_OK,
          "insar direct topo");
    double e2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)unw[i] - (phi_true[i] - mean_t);
        e2 += d * d;
    }
    double rmse_dir = sqrt(e2 / (double)n);
    CHECK(rmse_dir < 1.0e-4, "insar direct >6pi RMSE=%.3e rad", rmse_dir);

    // Cross-check against independent pure-double DCT-II Poisson reference
    double *rhs_ref = (double *)malloc(n * sizeof(double));
    double *unw_ref = (double *)malloc(n * sizeof(double));
    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            size_t idx = (size_t)y * nx + x;
            double pc = (double)wrp[idx];
            double dr = (x + 1u < nx) ? atan2(sin((double)wrp[idx + 1u] - pc),
                                              cos((double)wrp[idx + 1u] - pc))
                                      : 0.0;
            double dl = (x > 0u) ? atan2(sin(pc - (double)wrp[idx - 1u]),
                                         cos(pc - (double)wrp[idx - 1u]))
                                 : 0.0;
            double dd = (y + 1u < ny) ? atan2(sin((double)wrp[idx + nx] - pc),
                                              cos((double)wrp[idx + nx] - pc))
                                      : 0.0;
            double du = (y > 0u) ? atan2(sin(pc - (double)wrp[idx - nx]),
                                         cos(pc - (double)wrp[idx - nx]))
                                 : 0.0;
            rhs_ref[idx] = -((dr - dl) + (dd - du));
        }
    }
    ref_poisson_2d_f64(rhs_ref, unw_ref, ny, nx);
    double rl_dct = rel_l2_f32_f64(unw, unw_ref, n, NULL);
    CHECK(rl_dct < 1.0e-5, "insar DCT-II double parity rel_l2=%.3e", rl_dct);

    // WLS-PCG on same >6pi surface (converges in 1 iter on uniform gamma=1!)
    bm_sar_insar_params p_wls = {ny, nx, 0u, 0u, 0.0f, 32u, 12u, 1.0e-5f,
                                 1.0e-3f, 0u, 0u};
    CHECK(bm_cpu_sar_insar_unwrap_f32(s1, s2, unw, NULL, NULL, NULL, &p_wls,
                                      &info) == BM_OK,
          "insar wls topo");
    e2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)unw[i] - (phi_true[i] - mean_t);
        e2 += d * d;
    }
    double rmse_wls = sqrt(e2 / (double)n);
    CHECK(rmse_wls < 1.0e-4 && info.converged == 1u,
          "insar WLS >6pi RMSE=%.3e conv=%u it=%u", rmse_wls, info.converged,
          info.iters_used);

    // Goldstein filter + WLS-PCG on noisy interferogram
    for (size_t i = 0u; i < n; i++) {
        s1[2u * i] += (float)(0.15 * rng_gauss(&seed));
        s1[2u * i + 1u] += (float)(0.15 * rng_gauss(&seed));
    }
    bm_sar_insar_params p_gold = {ny, nx, 1u, 1u, 0.5f, 32u, 8u, 1.0e-5f,
                                  1.0e-3f, 0u, 0u};
    CHECK(bm_cpu_sar_insar_unwrap_f32(s1, s2, unw, coh, wrp, itf, &p_gold,
                                      &info) == BM_OK,
          "insar goldstein+wls");

    // Multilook high-magnitude scaling (|slc1| = 1e20f, |slc2| = 1.0f) +
    // constant-phase FIXED_ITERS (b_norm == 0 -> iters_used == 0) +
    // Goldstein overflow propagation (1e19f * 1e19f = 1e38f -> NONFINITE)
    for (size_t i = 0u; i < n; i++) {
        s1[2u * i] = 1.0e20f;
        s1[2u * i + 1u] = 0.0f;
        s2[2u * i] = 1.0f;
        s2[2u * i + 1u] = 0.0f;
    }
    bm_sar_insar_params p_scale = {ny, nx, 1u, 1u, 0.0f, 32u, 4u, 1.0e-5f,
                                   1.0e-3f, BM_SAR_FLAG_INSAR_FIXED_ITERS, 0u};
    CHECK(bm_cpu_sar_insar_unwrap_f32(s1, s2, unw, coh, NULL, NULL, &p_scale,
                                      &info) == BM_OK,
          "insar cpu 1e20f multilook + b_norm=0 fixed_iters");
    CHECK(info.iters_used == 0u && info.converged == 1u &&
              fabsf(coh[0] - 1.0f) < 1.0e-6f,
          "insar cpu b_norm=0 iters=%u conv=%u coh=%.6f", info.iters_used,
          info.converged, coh[0]);

    for (size_t i = 0u; i < n; i++) {
        s1[2u * i] = 1.0e19f;
        s1[2u * i + 1u] = 0.0f;
        s2[2u * i] = 1.0e19f;
        s2[2u * i + 1u] = 0.0f;
    }
    bm_sar_insar_params p_govf = {ny, nx, 0u, 0u, 0.5f, 32u, 0u, 0.0f, 0.0f,
                                  0u, 0u};
    CHECK(bm_cpu_sar_insar_unwrap_f32(s1, s2, unw, NULL, NULL, NULL, &p_govf,
                                      NULL) == BM_ERR_NONFINITE,
          "insar cpu goldstein overflow info=NULL");
    CHECK(bm_cpu_sar_insar_unwrap_f32(s1, s2, unw, NULL, NULL, itf, &p_govf,
                                      &info) == BM_ERR_NONFINITE,
          "insar cpu goldstein overflow info!=NULL");

    free(s1);
    free(s2);
    free(unw);
    free(coh);
    free(wrp);
    free(itf);
    free(phi_true);
    free(rhs_ref);
    free(unw_ref);
}

typedef struct cpu_thr_arg {
    int tid;
    int fails;
} cpu_thr_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_thr_arg *A = (cpu_thr_arg *)arg;
    uint64_t seed = 144100ull + (uint64_t)A->tid * 97ull;
    // Exercise all 5 CPU APIs concurrently from 4 independent threads
    const uint32_t na = 32u, nr = 32u;
    float *a = (float *)malloc((size_t)na * nr * 8u);
    float *b = (float *)malloc((size_t)na * nr * 8u);
    float *o = (float *)malloc((size_t)na * nr * 8u);
    float *u = (float *)malloc((size_t)na * nr * 4u);
    float *pos = (float *)malloc((size_t)na * 12u);
    for (size_t i = 0u; i < (size_t)na * nr * 2u; i++) {
        a[i] = (float)rng_sym(&seed);
        b[i] = (float)rng_sym(&seed);
    }
    for (uint32_t k = 0u; k < na; k++) {
        pos[3u * k] = (float)k;
        pos[3u * k + 1u] = -500.0f;
        pos[3u * k + 2u] = 400.0f;
    }

    bm_sar_range_compress_params rcp = {na, nr, 16u, 32u, nr,
                                        BM_SAR_WIN_TAYLOR, 2u, 0u};
    if (bm_cpu_sar_range_compress_f32(a, b, o, &rcp, NULL) != BM_OK) A->fails++;
    bm_sar_backproject_params bpp = {16u, 16u, na, nr, -8.0f, -8.0f, 0.0f, 1.0f,
                                     1.0f, 600.0f, 2.0f, 1e9f, 0.0f, 0.0f,
                                     BM_SAR_INTERP_CUBIC, 2u, 0u};
    if (bm_cpu_sar_backproject_f32(a, pos, NULL, o, &bpp, NULL) != BM_OK) {
        A->fails++;
    }
    bm_sar_omega_k_params okp = {na, nr, 0.5f, 0.5f, 400.0f, 0.0f, 2e9f, 0.0f,
                                 0.0f, BM_SAR_INTERP_CUBIC, 2u, 0u};
    if (bm_cpu_sar_omega_k_f32(a, o, &okp, NULL) != BM_OK) A->fails++;
    bm_sar_pga_params pgap = {na, nr, 3u, 0u, 0u, 0.0f, 2u, 0u};
    if (bm_cpu_sar_pga_autofocus_f32(a, o, NULL, &pgap, NULL) != BM_OK) {
        A->fails++;
    }
    bm_sar_insar_params inp = {na, nr, 1u, 1u, 0.5f, 16u, 4u, 0.0f, 0.0f, 2u,
                               0u};
    if (bm_cpu_sar_insar_unwrap_f32(a, b, u, NULL, NULL, NULL, &inp, NULL) !=
        BM_OK) {
        A->fails++;
    }

    free(a);
    free(b);
    free(o);
    free(u);
    free(pos);
    return NULL;
}

static void test_cpu_tsan_4threads(void)
{
    pthread_t th[4];
    cpu_thr_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan thread %d fails=%d", i,
              args[i].fails);
    }
}

// ---------------------------------------------------------------------------
// Hardware Tests (Metal GPU, Private Buffers, Single-CB Canaries, HETERO, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_priv_from(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  const void *data, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> p = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModePrivate];
    if (data != NULL && bytes > 0u) {
        id<MTLBuffer> s = [dev newBufferWithBytes:data
                                           length:bytes
                                          options:MTLResourceStorageModeShared];
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:s
              sourceOffset:0u
                  toBuffer:p
         destinationOffset:0u
                      size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return p;
}

static void read_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                      id<MTLBuffer> priv, void *dst, size_t bytes)
{
    id<MTLBuffer> s = [dev newBufferWithLength:bytes
                                       options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv
          sourceOffset:0u
              toBuffer:s
     destinationOffset:0u
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, s.contents, bytes);
}

static int check_canary(const uint8_t *buf, size_t off, size_t doc_bytes,
                        size_t total_len)
{
    for (size_t i = 0u; i < off; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    for (size_t i = off + doc_bytes; i < total_len; i++) {
        if (buf[i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_gpu_lifecycle(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_sar *ctx = NULL;
    CHECK(bm_gpu_sar_create(NULL, NULL, BM_SAR_AUTO, NULL, msg, sizeof msg) ==
              BM_ERR_ARG,
          "create NULL out");
    CHECK(bm_gpu_sar_create(NULL, NULL, (bm_sar_mode)99, &ctx, msg,
                            sizeof msg) == BM_ERR_ARG,
          "create bad mode");
    CHECK(bm_gpu_sar_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SAR_GPU, &ctx, msg, sizeof msg) == BM_OK,
          "create valid: %s", msg);
    CHECK(bm_gpu_sar_set_split(ctx, -0.1f) == BM_ERR_ARG, "split neg");
    CHECK(bm_gpu_sar_set_split(ctx, 1.0f) == BM_ERR_ARG, "split 1.0");
    CHECK(bm_gpu_sar_set_split(ctx, NAN) == BM_ERR_ARG, "split NaN");
    CHECK(bm_gpu_sar_set_split(ctx, 0.5f) == BM_OK, "split 0.5");
    CHECK(bm_gpu_sar_set_split(ctx, 0.0f) == BM_OK, "split 0.0");
    bm_gpu_sar_free(ctx);
    bm_gpu_sar_free(NULL);
}

static void test_gpu_parity_all_pillars(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_sar *g_ctx = NULL, *h_ctx = NULL, *a_ctx = NULL, *c_ctx = NULL;
    CHECK(bm_gpu_sar_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SAR_GPU, &g_ctx, msg, sizeof msg) == BM_OK,
          "gpu ctx: %s", msg);
    CHECK(bm_gpu_sar_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SAR_HETERO, &h_ctx, msg, sizeof msg) == BM_OK,
          "hetero ctx");
    CHECK(bm_gpu_sar_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SAR_AUTO, &a_ctx, msg, sizeof msg) == BM_OK,
          "auto ctx");
    CHECK(bm_gpu_sar_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SAR_CPU, &c_ctx, msg, sizeof msg) == BM_OK,
          "cpu ctx");
    if (!g_ctx || !h_ctx || !a_ctx || !c_ctx) return;

    uint64_t seed = 14410ull;

    // 1. Range compress across sg (256), tg (1024, 2048), and big global (8192)
    //    + DECHIRP + REF_IS_SPECTRUM + 1e20f overflow-proof summary + NaN parity
    const uint32_t rc_nffts[4] = {256u, 1024u, 2048u, 8192u};
    for (int ti = 0; ti < 4; ti++) {
        uint32_t nf = rc_nffts[ti];
        uint32_t na = (nf == 8192u) ? 6u : 24u;
        uint32_t nr = nf - 32u;
        uint32_t rl = 64u;
        id<MTLBuffer> b_raw = mk_sh(dev, (size_t)na * nr * 8u);
        id<MTLBuffer> b_ref = mk_sh(dev, (size_t)rl * 8u);
        id<MTLBuffer> b_out = mk_sh(dev, (size_t)na * nr * 8u);
        float *cpu_out = (float *)malloc((size_t)na * nr * 8u);
        float *raw = (float *)b_raw.contents;
        float *ref = (float *)b_ref.contents;
        for (size_t i = 0u; i < (size_t)na * nr * 2u; i++) {
            raw[i] = (float)rng_sym(&seed);
        }
        bm_sar_gen_lfm_chirp_f32(ref, rl, 5e12f, 5e7f);

        bm_sar_range_compress_params p = {na, nr, rl, nf, nr,
                                          (ti & 1) ? BM_SAR_WIN_TAYLOR
                                                   : BM_SAR_WIN_HAMMING,
                                          0u, (ti == 1) ? BM_SAR_FLAG_DECHIRP : 0u};
        bm_sar_info ci, gi, hi;
        CHECK(bm_cpu_sar_range_compress_f32(raw, ref, cpu_out, &p, &ci) == BM_OK,
              "rc cpu ti=%d", ti);
        CHECK(bm_gpu_sar_range_compress_f32(g_ctx, (__bridge void *)b_raw,
                                            (__bridge void *)b_ref,
                                            (__bridge void *)b_out, &p,
                                            &gi) == BM_OK,
              "rc gpu ti=%d", ti);
        double rl_g =
            rel_l2_f32_f32((float *)b_out.contents, cpu_out,
                           (size_t)na * nr * 2u, NULL);
        CHECK(rl_g < 1.0e-5, "rc gpu ti=%d nf=%u rel_l2=%.3e", ti, nf, rl_g);
        CHECK(fabs(gi.output_energy - ci.output_energy) /
                      (ci.output_energy + 1e-12) <
                  1.0e-4,
              "rc gpu energy ti=%d", ti);

        memset(b_out.contents, 0, (size_t)na * nr * 8u);
        CHECK(bm_gpu_sar_range_compress_f32(h_ctx, (__bridge void *)b_raw,
                                            (__bridge void *)b_ref,
                                            (__bridge void *)b_out, &p,
                                            &hi) == BM_OK,
              "rc hetero ti=%d", ti);
        double rl_h =
            rel_l2_f32_f32((float *)b_out.contents, cpu_out,
                           (size_t)na * nr * 2u, NULL);
        CHECK(rl_h < 1.0e-5, "rc hetero ti=%d rel_l2=%.3e", ti, rl_h);

        // Overflow-proof 1e20f scaled summary test on ti == 0
        if (ti == 0) {
            for (size_t i = 0u; i < (size_t)na * nr * 2u; i++) raw[i] *= 1.0e20f;
            bm_sar_info gi20, ci20;
            CHECK(bm_cpu_sar_range_compress_f32(raw, ref, cpu_out, &p, &ci20) ==
                      BM_OK,
                  "rc 1e20 cpu");
            CHECK(bm_gpu_sar_range_compress_f32(g_ctx, (__bridge void *)b_raw,
                                                (__bridge void *)b_ref,
                                                (__bridge void *)b_out, &p,
                                                &gi20) == BM_OK,
                  "rc 1e20 gpu");
            CHECK(isfinite(gi20.output_energy) &&
                      fabs(gi20.output_energy - ci20.output_energy) /
                              ci20.output_energy <
                          1.0e-4,
                  "rc 1e20 scaled energy");
            // NaN in last pulse (CPU tail in hetero) with info == NULL AND info != NULL
            raw[(size_t)(na - 1u) * nr * 2u] = NAN;
            CHECK(bm_gpu_sar_range_compress_f32(g_ctx, (__bridge void *)b_raw,
                                                (__bridge void *)b_ref,
                                                (__bridge void *)b_out, &p,
                                                NULL) == BM_ERR_NONFINITE,
                  "rc gpu NaN info=NULL");
            CHECK(bm_gpu_sar_range_compress_f32(h_ctx, (__bridge void *)b_raw,
                                                (__bridge void *)b_ref,
                                                (__bridge void *)b_out, &p,
                                                NULL) == BM_ERR_NONFINITE,
                  "rc hetero tail NaN info=NULL");
        }
        free(cpu_out);
    }

    // 2. Backproject GPU + HETERO + X-band 10 GHz 3D curved trajectory + DEM + NaN parity
    {
        const uint32_t ny = 49u, nx = 53u, na = 48u, nr = 128u;
        id<MTLBuffer> b_rc = mk_sh(dev, (size_t)na * nr * 8u);
        id<MTLBuffer> b_pos = mk_sh(dev, (size_t)na * 12u);
        id<MTLBuffer> b_dem = mk_sh(dev, (size_t)ny * nx * 4u);
        id<MTLBuffer> b_out = mk_sh(dev, (size_t)ny * nx * 8u);
        float *cpu_out = (float *)malloc((size_t)ny * nx * 8u);
        float *rc = (float *)b_rc.contents;
        float *pos = (float *)b_pos.contents;
        float *dem = (float *)b_dem.contents;
        for (size_t i = 0u; i < (size_t)na * nr * 2u; i++) {
            rc[i] = (float)rng_sym(&seed);
        }
        for (uint32_t k = 0u; k < na; k++) {
            double u = ((double)k - 23.5) / (double)na;
            pos[3u * k] = (float)(180.0 * u + 4.0 * sin(3.0 * u));
            pos[3u * k + 1u] = (float)(-9600.0 + 12.0 * cos(2.0 * u));
            pos[3u * k + 2u] = (float)(7200.0 + 8.0 * sin(2.0 * u));
        }
        for (size_t i = 0u; i < (size_t)ny * nx; i++) {
            dem[i] = (float)(15.0 * rng_sym(&seed));
        }

        bm_sar_backproject_params p = {ny,     nx,      na,     nr,
                                       -26.0f, -24.0f,  0.0f,   1.0f,
                                       1.0f,   11960.0f, 1.0f,  9.65e9f,
                                       0.0f,   12000.0f, BM_SAR_INTERP_CUBIC,
                                       0u,     0u};
        bm_sar_info ci, gi, hi;
        CHECK(bm_cpu_sar_backproject_f32(rc, pos, dem, cpu_out, &p, &ci) == BM_OK,
              "bp cpu");
        CHECK(bm_gpu_sar_backproject_f32(g_ctx, (__bridge void *)b_rc,
                                         (__bridge void *)b_pos,
                                         (__bridge void *)b_dem,
                                         (__bridge void *)b_out, &p,
                                         &gi) == BM_OK,
              "bp gpu");
        double rl_g = rel_l2_f32_f32((float *)b_out.contents, cpu_out,
                                     (size_t)ny * nx * 2u, NULL);
        CHECK(rl_g < 1.0e-5, "bp gpu X-band rel_l2=%.3e", rl_g);

        memset(b_out.contents, 0, (size_t)ny * nx * 8u);
        CHECK(bm_gpu_sar_backproject_f32(h_ctx, (__bridge void *)b_rc,
                                         (__bridge void *)b_pos,
                                         (__bridge void *)b_dem,
                                         (__bridge void *)b_out, &p,
                                         &hi) == BM_OK,
              "bp hetero");
        double rl_h = rel_l2_f32_f32((float *)b_out.contents, cpu_out,
                                     (size_t)ny * nx * 2u, NULL);
        CHECK(rl_h < 1.0e-5, "bp hetero X-band rel_l2=%.3e", rl_h);

        // NaN in DEM tail row & NaN in sensor_pos
        dem[(size_t)(ny - 1u) * nx] = NAN;
        CHECK(bm_gpu_sar_backproject_f32(h_ctx, (__bridge void *)b_rc,
                                         (__bridge void *)b_pos,
                                         (__bridge void *)b_dem,
                                         (__bridge void *)b_out, &p,
                                         NULL) == BM_ERR_NONFINITE,
              "bp hetero dem NaN");
        dem[(size_t)(ny - 1u) * nx] = 0.0f;
        pos[3u * (na - 1u)] = INFINITY;
        CHECK(bm_gpu_sar_backproject_f32(g_ctx, (__bridge void *)b_rc,
                                         (__bridge void *)b_pos,
                                         (__bridge void *)b_dem,
                                         (__bridge void *)b_out, &p,
                                         NULL) == BM_ERR_NONFINITE,
              "bp gpu pos Inf");
        free(cpu_out);
    }

    // 3. Omega-K GPU parity (broadside + squinted + RFM_ONLY + in-place)
    {
        const uint32_t na = 128u, nr = 128u;
        id<MTLBuffer> b_in = mk_sh(dev, (size_t)na * nr * 8u);
        id<MTLBuffer> b_out = mk_sh(dev, (size_t)na * nr * 8u);
        float *cpu_out = (float *)malloc((size_t)na * nr * 8u);
        float *in_p = (float *)b_in.contents;
        for (size_t i = 0u; i < (size_t)na * nr * 2u; i++) {
            in_p[i] = (float)rng_sym(&seed);
        }
        bm_sar_omega_k_params p = {na,     nr,     0.5f,   0.5f,
                                   400.0f, 0.0f,   2.0e9f, 0.0f,
                                   0.10f,  BM_SAR_INTERP_SINC8, 0u, 0u};
        bm_sar_info ci, gi;
        CHECK(bm_cpu_sar_omega_k_f32(in_p, cpu_out, &p, &ci) == BM_OK,
              "ok cpu");
        CHECK(bm_gpu_sar_omega_k_f32(g_ctx, (__bridge void *)b_in,
                                     (__bridge void *)b_out, &p, &gi) == BM_OK,
              "ok gpu");
        double rl = rel_l2_f32_f32((float *)b_out.contents, cpu_out,
                                   (size_t)na * nr * 2u, NULL);
        CHECK(rl < 1.0e-4, "ok gpu rel_l2=%.3e", rl);

        // Unitary RFM-only energy conservation on GPU
        p.flags = BM_SAR_FLAG_OMEGA_K_RFM_ONLY;
        p.squint_rad = 0.0f;
        p.f_carrier = 5.0e9f;
        CHECK(bm_gpu_sar_omega_k_f32(g_ctx, (__bridge void *)b_in,
                                     (__bridge void *)b_in, &p, &gi) == BM_OK,
              "ok gpu rfm in-place");
        CHECK(fabs(gi.output_energy - gi.input_energy) / gi.input_energy < 1e-5,
              "ok gpu unitary RFM energy");
        free(cpu_out);
    }

    // 4. PGA Autofocus GPU parity + synthetic quad+cubic+sin phase recovery!
    {
        const uint32_t na = 256u, nr = 64u, half_a = na >> 1u;
        id<MTLBuffer> b_in = mk_sh(dev, (size_t)na * nr * 8u);
        id<MTLBuffer> b_out = mk_sh(dev, (size_t)na * nr * 8u);
        id<MTLBuffer> b_pe = mk_sh(dev, (size_t)na * 4u);
        float *cpu_out = (float *)malloc((size_t)na * nr * 8u);
        float *cpu_pe = (float *)malloc((size_t)na * 4u);
        float *in_p = (float *)b_in.contents;

        double *phi_true = (double *)malloc(na * sizeof(double));
        double *re = (double *)malloc(na * sizeof(double));
        double *im = (double *)malloc(na * sizeof(double));
        for (uint32_t m = 0u; m < na; m++) {
            double u = ((double)m - (double)half_a) / (double)half_a;
            phi_true[m] =
                3.0 * u * u + 1.8 * u * u * u + 1.0 * sin(2.0 * TEST_PI * u);
        }
        detrend_f64(phi_true, na);
        for (uint32_t r = 0u; r < nr; r++) {
            uint32_t ap = (uint32_t)(sm64(&seed) % na);
            double amp = 9.0 + 3.0 * rng_u01(&seed);
            for (uint32_t a = 0u; a < na; a++) {
                re[a] = 0.02 * rng_gauss(&seed);
                im[a] = 0.02 * rng_gauss(&seed);
            }
            re[ap] += amp;
            ref_fft_1d_f64(re, im, na, 0);
            for (uint32_t m = 0u; m < na; m++) {
                uint32_t k = (m + half_a) & (na - 1u);
                double cs = cos(phi_true[m]), sn = sin(phi_true[m]);
                double ar = re[k], ai = im[k];
                re[k] = ar * cs - ai * sn;
                im[k] = ar * sn + ai * cs;
            }
            ref_fft_1d_f64(re, im, na, 1);
            for (uint32_t a = 0u; a < na; a++) {
                in_p[((size_t)a * nr + r) * 2u] = (float)(re[a] / (double)na);
                in_p[((size_t)a * nr + r) * 2u + 1u] = (float)(im[a] / (double)na);
            }
        }

        bm_sar_pga_params p = {na, nr, 6u, 0u, 0u, 0.0f, 0u, 0u};
        bm_sar_info ci, gi;
        CHECK(bm_cpu_sar_pga_autofocus_f32(in_p, cpu_out, cpu_pe, &p, &ci) ==
                  BM_OK,
              "pga cpu");
        CHECK(bm_gpu_sar_pga_autofocus_f32(g_ctx, (__bridge void *)b_in,
                                           (__bridge void *)b_out,
                                           (__bridge void *)b_pe, &p,
                                           &gi) == BM_OK,
              "pga gpu");
        double rl = rel_l2_f32_f32((float *)b_out.contents, cpu_out,
                                   (size_t)na * nr * 2u, NULL);
        CHECK(rl < 1.0e-4, "pga gpu vs cpu rel_l2=%.3e", rl);
        double *pe_sh = (double *)malloc(na * sizeof(double));
        float *gpe = (float *)b_pe.contents;
        for (uint32_t m = 0u; m < na; m++) {
            pe_sh[m] = (double)gpe[(m + half_a) & (na - 1u)];
        }
        detrend_f64(pe_sh, na);
        double e2 = 0.0;
        for (uint32_t m = 0u; m < na; m++) {
            double d = pe_sh[m] - phi_true[m];
            e2 += d * d;
        }
        CHECK(sqrt(e2 / (double)na) < 0.05, "pga gpu RMS=%.5f rad",
              sqrt(e2 / (double)na));
        free(cpu_out);
        free(cpu_pe);
        free(phi_true);
        free(pe_sh);
        free(re);
        free(im);
    }

    // 5. InSAR GPU & HETERO parity: direct DCT (>6pi topo), Goldstein P=16/32/64,
    //    and WLS-PCG (early exit + FIXED_ITERS + zero-RHS)!
    {
        const uint32_t ny = 128u, nx = 128u;
        const size_t n = (size_t)ny * nx;
        id<MTLBuffer> b_s1 = mk_sh(dev, n * 8u);
        id<MTLBuffer> b_s2 = mk_sh(dev, n * 8u);
        id<MTLBuffer> b_unw = mk_sh(dev, n * 4u);
        id<MTLBuffer> b_coh = mk_sh(dev, n * 4u);
        id<MTLBuffer> b_wrp = mk_sh(dev, n * 4u);
        id<MTLBuffer> b_itf = mk_sh(dev, n * 8u);
        float *cpu_u = (float *)malloc(n * 4u);
        float *cpu_c = (float *)malloc(n * 4u);
        float *s1 = (float *)b_s1.contents;
        float *s2 = (float *)b_s2.contents;
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                double dy = ((double)y - 63.5) / 26.0;
                double dx = ((double)x - 63.5) / 26.0;
                double ph = 24.0 * exp(-0.5 * (dx * dx + dy * dy)) +
                            0.06 * (double)x - 0.05 * (double)y;
                size_t i = (size_t)y * nx + x;
                s1[2u * i] = (float)(1.0 + 0.08 * rng_gauss(&seed));
                s1[2u * i + 1u] = (float)(0.08 * rng_gauss(&seed));
                s2[2u * i] = (float)(cos(-ph) + 0.08 * rng_gauss(&seed));
                s2[2u * i + 1u] = (float)(sin(-ph) + 0.08 * rng_gauss(&seed));
            }
        }

        const uint32_t patches[3] = {16u, 32u, 64u};
        for (int pi = 0; pi < 3; pi++) {
            bm_sar_insar_params p = {ny,   nx,   1u,    1u,
                                     pi == 0 ? 0.0f : 0.5f,
                                     patches[pi],
                                     pi == 0 ? 0u : 8u,
                                     1e-5f, 1e-3f, 0u,
                                     pi == 2 ? BM_SAR_FLAG_INSAR_FIXED_ITERS
                                             : 0u};
            bm_sar_info ci, gi, hi;
            CHECK(bm_cpu_sar_insar_unwrap_f32(s1, s2, cpu_u, cpu_c, NULL, NULL,
                                              &p, &ci) == BM_OK,
                  "insar cpu pi=%d", pi);
            CHECK(bm_gpu_sar_insar_unwrap_f32(g_ctx, (__bridge void *)b_s1,
                                              (__bridge void *)b_s2,
                                              (__bridge void *)b_unw,
                                              (__bridge void *)b_coh,
                                              (__bridge void *)b_wrp,
                                              (__bridge void *)b_itf, &p,
                                              &gi) == BM_OK,
                  "insar gpu pi=%d", pi);
            double rlu =
                rel_l2_f32_f32((float *)b_unw.contents, cpu_u, n, NULL);
            double rlc =
                rel_l2_f32_f32((float *)b_coh.contents, cpu_c, n, NULL);
            CHECK(rlu < 1.0e-4 && rlc < 1.0e-5,
                  "insar gpu pi=%d (P=%u) unw=%.3e coh=%.3e", pi, patches[pi],
                  rlu, rlc);

            memset(b_unw.contents, 0, n * 4u);
            CHECK(bm_gpu_sar_insar_unwrap_f32(h_ctx, (__bridge void *)b_s1,
                                              (__bridge void *)b_s2,
                                              (__bridge void *)b_unw,
                                              (__bridge void *)b_coh,
                                              (__bridge void *)b_wrp,
                                              (__bridge void *)b_itf, &p,
                                              &hi) == BM_OK,
                  "insar hetero pi=%d", pi);
            double rlh =
                rel_l2_f32_f32((float *)b_unw.contents, cpu_u, n, NULL);
            CHECK(rlh < 1.0e-4, "insar hetero pi=%d rel_l2=%.3e", pi, rlh);
        }
        // Normal-range tiny 1e-35f FTZ-safe check
        for (size_t i = 0u; i < n * 2u; i++) {
            s1[i] = 1.0e-35f;
            s2[i] = 1.0e-35f;
        }
        bm_sar_insar_params p_tiny = {ny, nx, 0u, 0u, 0.0f, 32u, 4u, 0.0f, 0.0f,
                                      0u, 0u};
        CHECK(bm_gpu_sar_insar_unwrap_f32(g_ctx, (__bridge void *)b_s1,
                                          (__bridge void *)b_s2,
                                          (__bridge void *)b_unw, NULL, NULL,
                                          NULL, &p_tiny, NULL) == BM_OK,
              "insar tiny 1e-35f");

        // Multilook |slc1| = 1e20f, |slc2| = 1.0f + b_norm == 0 FIXED_ITERS parity
        for (size_t i = 0u; i < n; i++) {
            s1[2u * i] = 1.0e20f;
            s1[2u * i + 1u] = 0.0f;
            s2[2u * i] = 1.0f;
            s2[2u * i + 1u] = 0.0f;
        }
        bm_sar_insar_params p_scale = {ny, nx, 1u, 1u, 0.0f, 32u, 4u, 1.0e-5f,
                                       1.0e-3f, BM_SAR_FLAG_INSAR_FIXED_ITERS,
                                       0u};
        bm_sar_info ci_s, gi_s, hi_s;
        CHECK(bm_cpu_sar_insar_unwrap_f32(s1, s2, cpu_u, cpu_c, NULL, NULL,
                                          &p_scale, &ci_s) == BM_OK,
              "insar cpu 1e20f ml");
        CHECK(bm_gpu_sar_insar_unwrap_f32(g_ctx, (__bridge void *)b_s1,
                                          (__bridge void *)b_s2,
                                          (__bridge void *)b_unw,
                                          (__bridge void *)b_coh, NULL, NULL,
                                          &p_scale, &gi_s) == BM_OK,
              "insar gpu 1e20f ml");
        CHECK(bm_gpu_sar_insar_unwrap_f32(h_ctx, (__bridge void *)b_s1,
                                          (__bridge void *)b_s2,
                                          (__bridge void *)b_unw,
                                          (__bridge void *)b_coh, NULL, NULL,
                                          &p_scale, &hi_s) == BM_OK,
              "insar hetero 1e20f ml");
        double rlc_s =
            rel_l2_f32_f32((float *)b_coh.contents, cpu_c, n, NULL);
        CHECK(rlc_s < 1.0e-6 && ci_s.iters_used == 0u &&
                  gi_s.iters_used == 0u && hi_s.iters_used == 0u &&
                  gi_s.converged == 1u && hi_s.converged == 1u,
              "insar 1e20f ml+fixed_iters parity rlc=%.3e it=%u/%u/%u", rlc_s,
              ci_s.iters_used, gi_s.iters_used, hi_s.iters_used);

        // Goldstein overflow propagation (1e19f * 1e19f = 1e38f -> NONFINITE)
        for (size_t i = 0u; i < n; i++) {
            s1[2u * i] = 1.0e19f;
            s1[2u * i + 1u] = 0.0f;
            s2[2u * i] = 1.0e19f;
            s2[2u * i + 1u] = 0.0f;
        }
        bm_sar_insar_params p_govf = {ny, nx, 0u, 0u, 0.5f, 32u, 0u, 0.0f, 0.0f,
                                      0u, 0u};
        CHECK(bm_gpu_sar_insar_unwrap_f32(g_ctx, (__bridge void *)b_s1,
                                          (__bridge void *)b_s2,
                                          (__bridge void *)b_unw, NULL, NULL,
                                          NULL, &p_govf, NULL) ==
                  BM_ERR_NONFINITE,
              "insar gpu goldstein overflow info=NULL");
        CHECK(bm_gpu_sar_insar_unwrap_f32(g_ctx, (__bridge void *)b_s1,
                                          (__bridge void *)b_s2,
                                          (__bridge void *)b_unw, NULL, NULL,
                                          (__bridge void *)b_itf, &p_govf,
                                          &gi_s) == BM_ERR_NONFINITE,
              "insar gpu goldstein overflow info!=NULL");

        free(cpu_u);
        free(cpu_c);
    }

    bm_gpu_sar_free(g_ctx);
    bm_gpu_sar_free(h_ctx);
    bm_gpu_sar_free(a_ctx);
    bm_gpu_sar_free(c_ctx);
}

static void test_private_buffer_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_sar *ctxs[4] = {NULL};
    bm_sar_mode modes[4] = {BM_SAR_GPU, BM_SAR_AUTO, BM_SAR_CPU, BM_SAR_HETERO};
    for (int i = 0; i < 4; i++) {
        CHECK(bm_gpu_sar_create((__bridge void *)dev, (__bridge void *)q,
                                modes[i], &ctxs[i], NULL, 0u) == BM_OK,
              "priv create %d", i);
    }

    // Minimal edge shapes: 1x16 RC, 1x1x1x1 BP, 16x16 Omega-K, 16x1 PGA, 16x16 InSAR
    float ones[512];
    for (int i = 0; i < 512; i++) ones[i] = (i & 1) ? 0.25f : 1.0f;
    float pos1[3] = {0.0f, -100.0f, 100.0f};
    float dem1[1] = {0.0f};

    id<MTLBuffer> p_c16 = mk_priv_from(dev, q, ones, 16u * 16u * 8u);
    id<MTLBuffer> p_c16_b = mk_priv_from(dev, q, ones, 16u * 16u * 8u);
    id<MTLBuffer> p_out = mk_priv_from(dev, q, NULL, 16u * 16u * 8u);
    id<MTLBuffer> p_r16 = mk_priv_from(dev, q, NULL, 16u * 16u * 4u);
    id<MTLBuffer> p_pos = mk_priv_from(dev, q, pos1, 12u);
    id<MTLBuffer> p_dem = mk_priv_from(dev, q, dem1, 4u);
    id<MTLBuffer> s_c16 = mk_sh(dev, 16u * 16u * 8u);
    memcpy(s_c16.contents, ones, 16u * 16u * 8u);
    id<MTLBuffer> s_out = mk_sh(dev, 16u * 16u * 8u);
    id<MTLBuffer> s_r16 = mk_sh(dev, 16u * 16u * 4u);
    id<MTLBuffer> s_pos = mk_sh(dev, 12u);
    memcpy(s_pos.contents, pos1, 12u);

    bm_sar_range_compress_params rcp = {1u, 16u, 8u, 16u, 16u,
                                        BM_SAR_WIN_RECT, 0u, 0u};
    bm_sar_backproject_params bpp = {1u,   1u,    1u,    1u,    0.0f,  0.0f,
                                     0.0f, 1.0f,  1.0f,  140.0f, 1.0f, 1e9f,
                                     0.0f, 0.0f,  BM_SAR_INTERP_LINEAR, 0u, 0u};
    bm_sar_omega_k_params okp = {16u,  16u,  0.5f, 0.5f, 400.0f, 0.0f,
                                 2e9f, 0.0f, 0.0f, BM_SAR_INTERP_CUBIC, 0u, 0u};
    bm_sar_pga_params pgap = {16u, 1u, 2u, 0u, 0u, 0.0f, 0u, 0u};
    bm_sar_insar_params inp = {16u, 16u, 0u, 0u, 0.0f, 16u, 2u, 0.0f, 0.0f,
                               0u,  0u};

    for (int i = 0; i < 4; i++) {
        bm_status want = (i < 2) ? BM_OK : BM_ERR_ARG;
        CHECK(bm_gpu_sar_range_compress_f32(ctxs[i], (__bridge void *)p_c16,
                                            (__bridge void *)s_c16,
                                            (__bridge void *)s_out, &rcp,
                                            NULL) == want,
              "priv rc mode=%d", i);
        CHECK(bm_gpu_sar_backproject_f32(ctxs[i], (__bridge void *)s_c16,
                                         (__bridge void *)s_pos,
                                         (__bridge void *)p_dem,
                                         (__bridge void *)s_out, &bpp,
                                         NULL) == want,
              "priv bp dem mode=%d", i);
        CHECK(bm_gpu_sar_backproject_f32(ctxs[i], (__bridge void *)p_c16,
                                         (__bridge void *)p_pos, NULL,
                                         (__bridge void *)p_out, &bpp,
                                         NULL) == want,
              "priv bp all mode=%d", i);
        CHECK(bm_gpu_sar_omega_k_f32(ctxs[i], (__bridge void *)p_c16,
                                     (__bridge void *)p_out, &okp,
                                     NULL) == want,
              "priv ok mode=%d", i);
        CHECK(bm_gpu_sar_pga_autofocus_f32(ctxs[i], (__bridge void *)s_c16,
                                           (__bridge void *)s_out,
                                           (__bridge void *)p_r16, &pgap,
                                           NULL) == want,
              "priv pga pe mode=%d", i);
        CHECK(bm_gpu_sar_insar_unwrap_f32(ctxs[i], (__bridge void *)p_c16,
                                          (__bridge void *)p_c16_b,
                                          (__bridge void *)p_r16, NULL, NULL,
                                          NULL, &inp, NULL) == want,
              "priv insar mode=%d", i);
        CHECK(bm_gpu_sar_insar_unwrap_f32(ctxs[i], (__bridge void *)s_c16,
                                          (__bridge void *)s_c16,
                                          (__bridge void *)s_r16,
                                          (__bridge void *)p_r16, NULL, NULL,
                                          &inp, NULL) == want,
              "priv insar coh mode=%d", i);
    }

    // Verify private-buffer output readback matches CPU for 16x16 Omega-K
    float got_ok[512], cpu_ok[512];
    CHECK(bm_gpu_sar_omega_k_f32(ctxs[0], (__bridge void *)p_c16,
                                 (__bridge void *)p_out, &okp, NULL) == BM_OK,
          "priv ok readback");
    read_priv(dev, q, p_out, got_ok, sizeof got_ok);
    CHECK(bm_cpu_sar_omega_k_f32(ones, cpu_ok, &okp, NULL) == BM_OK,
          "priv ok cpu");
    CHECK(rel_l2_f32_f32(got_ok, cpu_ok, 512u, NULL) < 1.0e-4,
          "priv ok parity");

    for (int i = 0; i < 4; i++) bm_gpu_sar_free(ctxs[i]);
}

static void test_single_cb_encode_canaries_off4(id<MTLDevice> dev,
                                                id<MTLCommandQueue> q)
{
    bm_gpu_sar *ctx = NULL;
    CHECK(bm_gpu_sar_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SAR_GPU, &ctx, NULL, 0u) == BM_OK,
          "enc create");
    if (!ctx) return;

    const size_t off4 = 4u;
    const size_t pad = 64u;
    const uint32_t na = 32u, nr = 32u;
    const size_t c_bytes = (size_t)na * nr * 8u;
    const size_t r_bytes = (size_t)na * nr * 4u;
    const size_t pe_bytes = (size_t)na * 4u;
    const size_t sum_bytes = BM_SAR_SUMMARY_FLOATS * sizeof(float);

    id<MTLBuffer> b_raw = mk_sh(dev, off4 + c_bytes + pad);
    id<MTLBuffer> b_ref = mk_sh(dev, off4 + 16u * 8u + pad);
    id<MTLBuffer> b_rc_out = mk_sh(dev, off4 + c_bytes + pad);
    id<MTLBuffer> b_pos = mk_sh(dev, off4 + na * 12u + pad);
    id<MTLBuffer> b_bp_out = mk_sh(dev, off4 + c_bytes + pad);
    id<MTLBuffer> b_ok_out = mk_sh(dev, off4 + c_bytes + pad);
    id<MTLBuffer> b_pga_out = mk_sh(dev, off4 + c_bytes + pad);
    id<MTLBuffer> b_pe_out = mk_sh(dev, off4 + pe_bytes + pad);
    id<MTLBuffer> b_unw_out = mk_sh(dev, off4 + r_bytes + pad);
    id<MTLBuffer> b_coh_out = mk_sh(dev, off4 + r_bytes + pad);
    id<MTLBuffer> b_wrp_out = mk_sh(dev, off4 + r_bytes + pad);
    id<MTLBuffer> b_itf_out = mk_sh(dev, off4 + c_bytes + pad);
    id<MTLBuffer> b_sums[5];
    for (int i = 0; i < 5; i++) {
        b_sums[i] = mk_sh(dev, off4 + sum_bytes + pad);
        memset(b_sums[i].contents, 0xA5, b_sums[i].length);
    }

    memset(b_rc_out.contents, 0xA5, b_rc_out.length);
    memset(b_bp_out.contents, 0xA5, b_bp_out.length);
    memset(b_ok_out.contents, 0xA5, b_ok_out.length);
    memset(b_pga_out.contents, 0xA5, b_pga_out.length);
    memset(b_pe_out.contents, 0xA5, b_pe_out.length);
    memset(b_unw_out.contents, 0xA5, b_unw_out.length);
    memset(b_coh_out.contents, 0xA5, b_coh_out.length);
    memset(b_wrp_out.contents, 0xA5, b_wrp_out.length);
    memset(b_itf_out.contents, 0xA5, b_itf_out.length);

    uint64_t seed = 14420ull;
    float *raw_p = (float *)((uint8_t *)b_raw.contents + off4);
    float *ref_p = (float *)((uint8_t *)b_ref.contents + off4);
    float *pos_p = (float *)((uint8_t *)b_pos.contents + off4);
    for (size_t i = 0u; i < (size_t)na * nr * 2u; i++) {
        raw_p[i] = (float)rng_sym(&seed);
    }
    bm_sar_gen_lfm_chirp_f32(ref_p, 16u, 2e12f, 4e7f);
    for (uint32_t k = 0u; k < na; k++) {
        pos_p[3u * k] = (float)((double)k * 0.5);
        pos_p[3u * k + 1u] = -400.0f;
        pos_p[3u * k + 2u] = 300.0f;
    }

    bm_sar_range_compress_params rcp = {na, nr, 16u, nr, nr,
                                        BM_SAR_WIN_HAMMING, 0u, 0u};
    bm_sar_backproject_params bpp = {na,    nr,     na,    nr,    0.0f,  0.0f,
                                     0.0f,  0.5f,   0.5f,  495.0f, 1.0f, 1.5e9f,
                                     0.0f,  500.0f, BM_SAR_INTERP_CUBIC, 0u, 0u};
    bm_sar_omega_k_params okp = {na,   nr,   0.5f, 0.5f, 400.0f, 0.0f,
                                 2e9f, 0.0f, 0.0f, BM_SAR_INTERP_CUBIC, 0u, 0u};
    bm_sar_pga_params pgap = {na, nr, 3u, 0u, 0u, 0.0f, 0u, 0u};
    bm_sar_insar_params inp = {na, nr, 1u, 1u, 0.5f, 16u, 4u, 0.0f, 0.0f,
                               0u, 0u};

    // Chain ALL 5 encoders into ONE MTLCommandBuffer at off4 = 4u!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_sar_range_compress_f32_encode(
              ctx, (__bridge void *)cb, (__bridge void *)b_raw, off4,
              (__bridge void *)b_ref, off4, (__bridge void *)b_rc_out, off4,
              (__bridge void *)b_sums[0], off4, &rcp) == BM_OK,
          "enc rc");
    CHECK(bm_gpu_sar_backproject_f32_encode(
              ctx, (__bridge void *)cb, (__bridge void *)b_rc_out, off4,
              (__bridge void *)b_pos, off4, NULL, 0u, (__bridge void *)b_bp_out,
              off4, (__bridge void *)b_sums[1], off4, &bpp) == BM_OK,
          "enc bp");
    CHECK(bm_gpu_sar_omega_k_f32_encode(
              ctx, (__bridge void *)cb, (__bridge void *)b_rc_out, off4,
              (__bridge void *)b_ok_out, off4, (__bridge void *)b_sums[2], off4,
              &okp) == BM_OK,
          "enc ok");
    CHECK(bm_gpu_sar_pga_autofocus_f32_encode(
              ctx, (__bridge void *)cb, (__bridge void *)b_ok_out, off4,
              (__bridge void *)b_pga_out, off4, (__bridge void *)b_pe_out, off4,
              (__bridge void *)b_sums[3], off4, &pgap) == BM_OK,
          "enc pga");
    CHECK(bm_gpu_sar_insar_unwrap_f32_encode(
              ctx, (__bridge void *)cb, (__bridge void *)b_ok_out, off4,
              (__bridge void *)b_pga_out, off4, (__bridge void *)b_unw_out,
              off4, (__bridge void *)b_coh_out, off4,
              (__bridge void *)b_wrp_out, off4, (__bridge void *)b_itf_out,
              off4, (__bridge void *)b_sums[4], off4, &inp) == BM_OK,
          "enc insar");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB completed");

    CHECK(check_canary((uint8_t *)b_rc_out.contents, off4, c_bytes,
                       b_rc_out.length),
          "canary rc");
    CHECK(check_canary((uint8_t *)b_bp_out.contents, off4, c_bytes,
                       b_bp_out.length),
          "canary bp");
    CHECK(check_canary((uint8_t *)b_ok_out.contents, off4, c_bytes,
                       b_ok_out.length),
          "canary ok");
    CHECK(check_canary((uint8_t *)b_pga_out.contents, off4, c_bytes,
                       b_pga_out.length),
          "canary pga");
    CHECK(check_canary((uint8_t *)b_pe_out.contents, off4, pe_bytes,
                       b_pe_out.length),
          "canary pe");
    CHECK(check_canary((uint8_t *)b_unw_out.contents, off4, r_bytes,
                       b_unw_out.length),
          "canary unw");
    CHECK(check_canary((uint8_t *)b_coh_out.contents, off4, r_bytes,
                       b_coh_out.length),
          "canary coh");
    CHECK(check_canary((uint8_t *)b_wrp_out.contents, off4, r_bytes,
                       b_wrp_out.length),
          "canary wrp");
    CHECK(check_canary((uint8_t *)b_itf_out.contents, off4, c_bytes,
                       b_itf_out.length),
          "canary itf");
    for (int i = 0; i < 5; i++) {
        CHECK(check_canary((uint8_t *)b_sums[i].contents, off4, sum_bytes,
                           b_sums[i].length),
              "canary sum %d", i);
        const float *sf = (const float *)((uint8_t *)b_sums[i].contents + off4);
        CHECK(sf[3] == 0.0f && isfinite(sf[0]) && isfinite(sf[1]),
              "sum[%d] ok=%.1f rms=%.3e", i, sf[3], sf[0]);
    }

    // Verify summary_out[3] == 1.0f on NaN input + overlap rejection on _encode
    raw_p[0] = NAN;
    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK(bm_gpu_sar_range_compress_f32_encode(
              ctx, (__bridge void *)cb2, (__bridge void *)b_raw, off4,
              (__bridge void *)b_ref, off4, (__bridge void *)b_rc_out, off4,
              (__bridge void *)b_sums[0], off4, &rcp) == BM_OK,
          "enc rc NaN");
    CHECK(bm_gpu_sar_range_compress_f32_encode(
              ctx, (__bridge void *)cb2, (__bridge void *)b_raw, off4,
              (__bridge void *)b_ref, off4, (__bridge void *)b_raw, off4 + 8u,
              NULL, 0u, &rcp) == BM_ERR_ARG,
          "enc rc partial overlap rejected");
    [cb2 commit];
    [cb2 waitUntilCompleted];
    const float *sf0 = (const float *)((uint8_t *)b_sums[0].contents + off4);
    CHECK(sf0[3] == 1.0f, "enc NaN summary_out[3]=%.1f want 1.0", sf0[3]);

    bm_gpu_sar_free(ctx);
}

static void test_hetero_extreme_and_recal(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_sar *h_ctx = NULL;
    CHECK(bm_gpu_sar_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SAR_HETERO, &h_ctx, NULL, 0u) == BM_OK,
          "hetero recal create");
    if (!h_ctx) return;

    uint64_t seed = 14430ull;
    // Odd out_len = 67 (67*8 = 536 B -> step = 16 pulses for 128B alignment!)
    const uint32_t na = 64u, nr = 67u;
    id<MTLBuffer> b_raw = mk_sh(dev, (size_t)na * nr * 8u);
    id<MTLBuffer> b_ref = mk_sh(dev, 32u * 8u);
    id<MTLBuffer> b_out = mk_sh(dev, (size_t)na * nr * 8u);
    float *cpu_rc = (float *)malloc((size_t)na * nr * 8u);
    for (size_t i = 0u; i < (size_t)na * nr * 2u; i++) {
        ((float *)b_raw.contents)[i] = (float)rng_sym(&seed);
    }
    bm_sar_gen_lfm_chirp_f32((float *)b_ref.contents, 32u, 2e12f, 4e7f);
    bm_sar_range_compress_params rcp = {na, nr, 32u, 128u, nr,
                                        BM_SAR_WIN_HAMMING, 0u, 0u};
    CHECK(bm_cpu_sar_range_compress_f32((float *)b_raw.contents,
                                        (float *)b_ref.contents, cpu_rc, &rcp,
                                        NULL) == BM_OK,
          "hetero rc cpu ref");

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_sar_set_split(h_ctx, splits[si]) == BM_OK, "set split");
        CHECK(bm_gpu_sar_range_compress_f32(h_ctx, (__bridge void *)b_raw,
                                            (__bridge void *)b_ref,
                                            (__bridge void *)b_out, &rcp,
                                            NULL) == BM_OK,
              "hetero rc split=%.2f", splits[si]);
        CHECK(rel_l2_f32_f32((float *)b_out.contents, cpu_rc,
                             (size_t)na * nr * 2u, NULL) < 1.0e-5,
              "hetero rc split=%.2f parity", splits[si]);
    }
    // 66 back-to-back adaptive calls with info == NULL (triggers 64-call recal!)
    CHECK(bm_gpu_sar_set_split(h_ctx, 0.0f) == BM_OK, "restore adaptive");
    for (int it = 0; it < 66; it++) {
        CHECK(bm_gpu_sar_range_compress_f32(h_ctx, (__bridge void *)b_raw,
                                            (__bridge void *)b_ref,
                                            (__bridge void *)b_out, &rcp,
                                            NULL) == BM_OK,
              "rc recal %d", it);
    }
    CHECK(rel_l2_f32_f32((float *)b_out.contents, cpu_rc, (size_t)na * nr * 2u,
                         NULL) < 1.0e-5,
          "rc post-66-recal parity");

    // Backproject extreme splits + 66-call recal on odd nx = 33 (33*8 = 264 -> step = 16 rows)
    const uint32_t by = 48u, bx = 33u, bna = 16u, bnr = 64u;
    id<MTLBuffer> b_brc = mk_sh(dev, (size_t)bna * bnr * 8u);
    id<MTLBuffer> b_bpos = mk_sh(dev, (size_t)bna * 12u);
    id<MTLBuffer> b_bout = mk_sh(dev, (size_t)by * bx * 8u);
    float *cpu_bp = (float *)malloc((size_t)by * bx * 8u);
    for (size_t i = 0u; i < (size_t)bna * bnr * 2u; i++) {
        ((float *)b_brc.contents)[i] = (float)rng_sym(&seed);
    }
    for (uint32_t k = 0u; k < bna; k++) {
        float *pp = (float *)b_bpos.contents + 3u * k;
        pp[0] = (float)k;
        pp[1] = -300.0f;
        pp[2] = 200.0f;
    }
    bm_sar_backproject_params bpp = {by,     bx,    bna,   bnr,    -16.0f,
                                     -24.0f, 0.0f,  1.0f,  1.0f,   340.0f,
                                     1.0f,   1e9f,  0.0f,  360.0f,
                                     BM_SAR_INTERP_CUBIC, 0u, 0u};
    CHECK(bm_cpu_sar_backproject_f32((float *)b_brc.contents,
                                     (float *)b_bpos.contents, NULL, cpu_bp,
                                     &bpp, NULL) == BM_OK,
          "bp recal ref");
    for (int si = 0; si < 3; si++) {
        bm_gpu_sar_set_split(h_ctx, splits[si]);
        CHECK(bm_gpu_sar_backproject_f32(h_ctx, (__bridge void *)b_brc,
                                         (__bridge void *)b_bpos, NULL,
                                         (__bridge void *)b_bout, &bpp,
                                         NULL) == BM_OK,
              "bp split %.2f", splits[si]);
        CHECK(rel_l2_f32_f32((float *)b_bout.contents, cpu_bp,
                             (size_t)by * bx * 2u, NULL) < 1.0e-5,
              "bp split %.2f parity", splits[si]);
    }
    bm_gpu_sar_set_split(h_ctx, 0.0f);
    for (int it = 0; it < 66; it++) {
        CHECK(bm_gpu_sar_backproject_f32(h_ctx, (__bridge void *)b_brc,
                                         (__bridge void *)b_bpos, NULL,
                                         (__bridge void *)b_bout, &bpp,
                                         NULL) == BM_OK,
              "bp recal %d", it);
    }

    // InSAR extreme splits + 66-call recal
    const uint32_t iy = 32u, ix = 32u;
    id<MTLBuffer> b_is1 = mk_sh(dev, (size_t)iy * ix * 8u);
    id<MTLBuffer> b_is2 = mk_sh(dev, (size_t)iy * ix * 8u);
    id<MTLBuffer> b_iunw = mk_sh(dev, (size_t)iy * ix * 4u);
    float *cpu_in = (float *)malloc((size_t)iy * ix * 4u);
    for (size_t i = 0u; i < (size_t)iy * ix * 2u; i++) {
        ((float *)b_is1.contents)[i] = (float)rng_sym(&seed);
        ((float *)b_is2.contents)[i] = (float)rng_sym(&seed);
    }
    bm_sar_insar_params inp = {iy, ix, 1u, 1u, 0.0f, 16u, 0u, 0.0f, 0.0f,
                               0u, 0u};
    CHECK(bm_cpu_sar_insar_unwrap_f32((float *)b_is1.contents,
                                      (float *)b_is2.contents, cpu_in, NULL,
                                      NULL, NULL, &inp, NULL) == BM_OK,
          "insar recal ref");
    for (int si = 0; si < 3; si++) {
        bm_gpu_sar_set_split(h_ctx, splits[si]);
        CHECK(bm_gpu_sar_insar_unwrap_f32(h_ctx, (__bridge void *)b_is1,
                                          (__bridge void *)b_is2,
                                          (__bridge void *)b_iunw, NULL, NULL,
                                          NULL, &inp, NULL) == BM_OK,
              "insar split %.2f", splits[si]);
        CHECK(rel_l2_f32_f32((float *)b_iunw.contents, cpu_in,
                             (size_t)iy * ix, NULL) < 1.0e-4,
              "insar split %.2f parity", splits[si]);
    }
    bm_gpu_sar_set_split(h_ctx, 0.0f);
    for (int it = 0; it < 66; it++) {
        CHECK(bm_gpu_sar_insar_unwrap_f32(h_ctx, (__bridge void *)b_is1,
                                          (__bridge void *)b_is2,
                                          (__bridge void *)b_iunw, NULL, NULL,
                                          NULL, &inp, NULL) == BM_OK,
              "insar recal %d", it);
    }

    free(cpu_rc);
    free(cpu_bp);
    free(cpu_in);
    bm_gpu_sar_free(h_ctx);
}

typedef struct gpu_thr_arg {
    bm_gpu_sar *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    int tid;
    int fails;
} gpu_thr_arg;

static void *gpu_tsan_worker(void *arg)
{
    gpu_thr_arg *A = (gpu_thr_arg *)arg;
    @autoreleasepool {
        uint64_t seed = 144500ull + (uint64_t)A->tid * 313ull;
        const uint32_t na = 32u, nr = 32u;
        id<MTLBuffer> a = mk_sh(A->dev, (size_t)na * nr * 8u);
        id<MTLBuffer> b = mk_sh(A->dev, (size_t)na * nr * 8u);
        id<MTLBuffer> o = mk_sh(A->dev, (size_t)na * nr * 8u);
        id<MTLBuffer> u = mk_sh(A->dev, (size_t)na * nr * 4u);
        id<MTLBuffer> pos = mk_sh(A->dev, (size_t)na * 12u);
        for (size_t i = 0u; i < (size_t)na * nr * 2u; i++) {
            ((float *)a.contents)[i] = (float)rng_sym(&seed);
            ((float *)b.contents)[i] = (float)rng_sym(&seed);
        }
        for (uint32_t k = 0u; k < na; k++) {
            float *pp = (float *)pos.contents + 3u * k;
            pp[0] = (float)k;
            pp[1] = -400.0f;
            pp[2] = 300.0f;
        }
        bm_sar_range_compress_params rcp = {na, nr, 16u, nr, nr,
                                            BM_SAR_WIN_HAMMING, 0u, 0u};
        bm_sar_backproject_params bpp = {16u, 16u, na, nr, -8.0f, -8.0f, 0.0f,
                                         1.0f, 1.0f, 480.0f, 1.0f, 1e9f, 0.0f,
                                         500.0f, BM_SAR_INTERP_CUBIC, 0u, 0u};
        bm_sar_omega_k_params okp = {na, nr, 0.5f, 0.5f, 400.0f, 0.0f, 2e9f,
                                     0.0f, 0.0f, BM_SAR_INTERP_CUBIC, 0u, 0u};
        bm_sar_pga_params pgap = {na, nr, 3u, 0u, 0u, 0.0f, 0u, 0u};
        bm_sar_insar_params inp = {na, nr, 1u, 1u, 0.5f, 16u, 3u, 0.0f, 0.0f,
                                   0u, 0u};

        for (int it = 0; it < 3; it++) {
            if (bm_gpu_sar_range_compress_f32(A->ctx, (__bridge void *)a,
                                              (__bridge void *)b,
                                              (__bridge void *)o, &rcp,
                                              NULL) != BM_OK) {
                A->fails++;
            }
            if (bm_gpu_sar_backproject_f32(A->ctx, (__bridge void *)a,
                                           (__bridge void *)pos, NULL,
                                           (__bridge void *)o, &bpp,
                                           NULL) != BM_OK) {
                A->fails++;
            }
            if (bm_gpu_sar_omega_k_f32(A->ctx, (__bridge void *)a,
                                       (__bridge void *)o, &okp,
                                       NULL) != BM_OK) {
                A->fails++;
            }
            if (bm_gpu_sar_pga_autofocus_f32(A->ctx, (__bridge void *)a,
                                             (__bridge void *)o, NULL, &pgap,
                                             NULL) != BM_OK) {
                A->fails++;
            }
            if (bm_gpu_sar_insar_unwrap_f32(A->ctx, (__bridge void *)a,
                                            (__bridge void *)b,
                                            (__bridge void *)u, NULL, NULL,
                                            NULL, &inp, NULL) != BM_OK) {
                A->fails++;
            }
            // Also exercise concurrent _encode pool borrowing!
            id<MTLCommandBuffer> cb = [A->q commandBuffer];
            if (bm_gpu_sar_omega_k_f32_encode(A->ctx, (__bridge void *)cb,
                                              (__bridge void *)a, 0u,
                                              (__bridge void *)o, 0u, NULL, 0u,
                                              &okp) != BM_OK) {
                A->fails++;
            }
            [cb commit];
            [cb waitUntilCompleted];
        }
    }
    return NULL;
}

static void test_gpu_tsan_4callers(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_sar *ctx = NULL;
    CHECK(bm_gpu_sar_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SAR_HETERO, &ctx, NULL, 0u) == BM_OK,
          "gpu tsan create");
    if (!ctx) return;

    pthread_t th[4];
    gpu_thr_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (gpu_thr_arg){ctx, dev, q, i, 0};
        pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "gpu tsan caller %d fails=%d", i,
              args[i].fails);
    }
    bm_gpu_sar_free(ctx);
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        test_validation();
        test_range_compress_physics();
        test_backproject_physics();
        test_omega_k_physics();
        test_pga_physics();
        test_insar_physics();
        test_cpu_tsan_4threads();
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "No Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            test_gpu_lifecycle(dev, q);
            test_gpu_parity_all_pillars(dev, q);
            test_private_buffer_matrix(dev, q);
            test_single_cb_encode_canaries_off4(dev, q);
            test_hetero_extreme_and_recal(dev, q);
            test_gpu_tsan_4callers(dev, q);
        }
    }
    if (g_fails > 0) {
        fprintf(stderr, "test_sar%s: %d failures\n", run_hw ? " hw" : "",
                g_fails);
        return 1;
    }
    printf("test_sar%s: PASS\n", run_hw ? " hw" : "");
    return 0;
}
