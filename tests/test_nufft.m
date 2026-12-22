// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/nufft.h>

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

#define REQUIRE(cond, ...)                                                     \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
            return;                                                            \
        }                                                                      \
    } while (0)

static inline uint64_t rng_next(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double rng_u01(uint64_t *s)
{
    return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
}

static inline float rng_f(uint64_t *s, double lo, double hi)
{
    return (float)(lo + (hi - lo) * rng_u01(s));
}

static void *xmalloc(size_t n)
{
    void *p = malloc(n > 0u ? n : 1u);
    if (p == NULL) {
        fprintf(stderr, "test_nufft: out of memory (%zu)\n", n);
        exit(2);
    }
    return p;
}

static void *xcalloc(size_t cnt, size_t sz)
{
    void *p = calloc(cnt > 0u ? cnt : 1u, sz > 0u ? sz : 1u);
    if (p == NULL) {
        fprintf(stderr, "test_nufft: out of memory (%zu x %zu)\n", cnt, sz);
        exit(2);
    }
    return p;
}

static double rel_l2_c32_vs_f64(const float *got, const double *ref, size_t n)
{
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double dr = (double)got[2u * i] - ref[2u * i];
        double di = (double)got[2u * i + 1u] - ref[2u * i + 1u];
        if (!isfinite(dr) || !isfinite(di)) return INFINITY;
        err2 += dr * dr + di * di;
        ref2 += ref[2u * i] * ref[2u * i] + ref[2u * i + 1u] * ref[2u * i + 1u];
    }
    if (ref2 == 0.0) return sqrt(err2);
    return sqrt(err2 / ref2);
}

static double rel_l2_c32(const float *a, const float *b, size_t n)
{
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double dr = (double)a[2u * i] - (double)b[2u * i];
        double di = (double)a[2u * i + 1u] - (double)b[2u * i + 1u];
        if (!isfinite(dr) || !isfinite(di)) return INFINITY;
        err2 += dr * dr + di * di;
        ref2 += (double)b[2u * i] * (double)b[2u * i] +
                (double)b[2u * i + 1u] * (double)b[2u * i + 1u];
    }
    if (ref2 == 0.0) return sqrt(err2);
    return sqrt(err2 / ref2);
}

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double err2 = 0.0;
    double ref2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        if (!isfinite(d)) return INFINITY;
        err2 += d * d;
        ref2 += (double)b[i] * (double)b[i];
    }
    if (ref2 == 0.0) return sqrt(err2);
    return sqrt(err2 / ref2);
}

static int32_t mode_k(uint32_t idx, uint32_t n, uint32_t fft_order)
{
    if (fft_order) {
        uint32_t pos = (n + 1u) / 2u;
        return idx < pos ? (int32_t)idx : (int32_t)idx - (int32_t)n;
    }
    return (int32_t)idx - (int32_t)(n / 2u);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Direct O(MN) / O(MK) / Dense Cholesky References
// ---------------------------------------------------------------------------

static void ref_type1_1d(const float *x, const float *c, uint32_t m,
                         uint32_t nx, int isign, uint32_t fft_order,
                         double *out)
{
    const double sgn = (double)isign;
    for (uint32_t ix = 0u; ix < nx; ix++) {
        double kx = (double)mode_k(ix, nx, fft_order);
        double sr = 0.0, si = 0.0;
        for (uint32_t j = 0u; j < m; j++) {
            double ang = sgn * kx * (double)x[j];
            double cs = cos(ang), sn = sin(ang);
            double cr = (double)c[2u * j], ci = (double)c[2u * j + 1u];
            sr += cr * cs - ci * sn;
            si += cr * sn + ci * cs;
        }
        out[2u * ix] = sr;
        out[2u * ix + 1u] = si;
    }
}

static void ref_type2_1d(const float *x, const float *f, uint32_t m,
                         uint32_t nx, int isign, uint32_t fft_order,
                         double *out)
{
    const double sgn = (double)isign;
    for (uint32_t j = 0u; j < m; j++) {
        double xj = (double)x[j];
        double sr = 0.0, si = 0.0;
        for (uint32_t ix = 0u; ix < nx; ix++) {
            double kx = (double)mode_k(ix, nx, fft_order);
            double ang = sgn * kx * xj;
            double cs = cos(ang), sn = sin(ang);
            double fr = (double)f[2u * ix], fi = (double)f[2u * ix + 1u];
            sr += fr * cs - fi * sn;
            si += fr * sn + fi * cs;
        }
        out[2u * j] = sr;
        out[2u * j + 1u] = si;
    }
}

static void ref_type1_2d(const float *x, const float *y, const float *c,
                         uint32_t m, uint32_t nx, uint32_t ny, int isign,
                         uint32_t fft_order, double *out)
{
    const double sgn = (double)isign;
    for (uint32_t iy = 0u; iy < ny; iy++) {
        double ky = (double)mode_k(iy, ny, fft_order);
        for (uint32_t ix = 0u; ix < nx; ix++) {
            double kx = (double)mode_k(ix, nx, fft_order);
            double sr = 0.0, si = 0.0;
            for (uint32_t j = 0u; j < m; j++) {
                double ang = sgn * (kx * (double)x[j] + ky * (double)y[j]);
                double cs = cos(ang), sn = sin(ang);
                double cr = (double)c[2u * j], ci = (double)c[2u * j + 1u];
                sr += cr * cs - ci * sn;
                si += cr * sn + ci * cs;
            }
            size_t idx = (size_t)iy * nx + ix;
            out[2u * idx] = sr;
            out[2u * idx + 1u] = si;
        }
    }
}

static void ref_type2_2d(const float *x, const float *y, const float *f,
                         uint32_t m, uint32_t nx, uint32_t ny, int isign,
                         uint32_t fft_order, double *out)
{
    const double sgn = (double)isign;
    for (uint32_t j = 0u; j < m; j++) {
        double xj = (double)x[j], yj = (double)y[j];
        double sr = 0.0, si = 0.0;
        for (uint32_t iy = 0u; iy < ny; iy++) {
            double ky = (double)mode_k(iy, ny, fft_order);
            for (uint32_t ix = 0u; ix < nx; ix++) {
                double kx = (double)mode_k(ix, nx, fft_order);
                double ang = sgn * (kx * xj + ky * yj);
                double cs = cos(ang), sn = sin(ang);
                size_t idx = (size_t)iy * nx + ix;
                double fr = (double)f[2u * idx], fi = (double)f[2u * idx + 1u];
                sr += fr * cs - fi * sn;
                si += fr * sn + fi * cs;
            }
        }
        out[2u * j] = sr;
        out[2u * j + 1u] = si;
    }
}

static void ref_type1_3d(const float *x, const float *y, const float *z,
                         const float *c, uint32_t m, uint32_t nx, uint32_t ny,
                         uint32_t nz, int isign, uint32_t fft_order,
                         double *out)
{
    const double sgn = (double)isign;
    for (uint32_t iz = 0u; iz < nz; iz++) {
        double kz = (double)mode_k(iz, nz, fft_order);
        for (uint32_t iy = 0u; iy < ny; iy++) {
            double ky = (double)mode_k(iy, ny, fft_order);
            for (uint32_t ix = 0u; ix < nx; ix++) {
                double kx = (double)mode_k(ix, nx, fft_order);
                double sr = 0.0, si = 0.0;
                for (uint32_t j = 0u; j < m; j++) {
                    double ang = sgn * (kx * (double)x[j] + ky * (double)y[j] +
                                        kz * (double)z[j]);
                    double cs = cos(ang), sn = sin(ang);
                    double cr = (double)c[2u * j], ci = (double)c[2u * j + 1u];
                    sr += cr * cs - ci * sn;
                    si += cr * sn + ci * cs;
                }
                size_t idx = ((size_t)iz * ny + iy) * nx + ix;
                out[2u * idx] = sr;
                out[2u * idx + 1u] = si;
            }
        }
    }
}

static void ref_type2_3d(const float *x, const float *y, const float *z,
                         const float *f, uint32_t m, uint32_t nx, uint32_t ny,
                         uint32_t nz, int isign, uint32_t fft_order,
                         double *out)
{
    const double sgn = (double)isign;
    for (uint32_t j = 0u; j < m; j++) {
        double xj = (double)x[j], yj = (double)y[j], zj = (double)z[j];
        double sr = 0.0, si = 0.0;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            double kz = (double)mode_k(iz, nz, fft_order);
            for (uint32_t iy = 0u; iy < ny; iy++) {
                double ky = (double)mode_k(iy, ny, fft_order);
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    double kx = (double)mode_k(ix, nx, fft_order);
                    double ang = sgn * (kx * xj + ky * yj + kz * zj);
                    double cs = cos(ang), sn = sin(ang);
                    size_t idx = ((size_t)iz * ny + iy) * nx + ix;
                    double fr = (double)f[2u * idx], fi = (double)f[2u * idx + 1u];
                    sr += fr * cs - fi * sn;
                    si += fr * sn + fi * cs;
                }
            }
        }
        out[2u * j] = sr;
        out[2u * j + 1u] = si;
    }
}

static void ref_type3_1d(const float *x, const float *c, uint32_t m,
                         const float *s, uint32_t k, int isign, double *out)
{
    const double sgn = (double)isign;
    for (uint32_t i = 0u; i < k; i++) {
        double si_coord = (double)s[i];
        double sr = 0.0, si = 0.0;
        for (uint32_t j = 0u; j < m; j++) {
            double ang = sgn * si_coord * (double)x[j];
            double cs = cos(ang), sn = sin(ang);
            double cr = (double)c[2u * j], ci = (double)c[2u * j + 1u];
            sr += cr * cs - ci * sn;
            si += cr * sn + ci * cs;
        }
        out[2u * i] = sr;
        out[2u * i + 1u] = si;
    }
}

static void ref_type3_2d(const float *x, const float *y, const float *c,
                         uint32_t m, const float *sx, const float *sy,
                         uint32_t k, int isign, double *out)
{
    const double sgn = (double)isign;
    for (uint32_t i = 0u; i < k; i++) {
        double sxi = (double)sx[i], syi = (double)sy[i];
        double sr = 0.0, si = 0.0;
        for (uint32_t j = 0u; j < m; j++) {
            double ang = sgn * (sxi * (double)x[j] + syi * (double)y[j]);
            double cs = cos(ang), sn = sin(ang);
            double cr = (double)c[2u * j], ci = (double)c[2u * j + 1u];
            sr += cr * cs - ci * sn;
            si += cr * sn + ci * cs;
        }
        out[2u * i] = sr;
        out[2u * i + 1u] = si;
    }
}

static void ref_czt_point(const float *x_in, uint32_t n_in, double a_re,
                          double a_im, double w_re, double w_im, uint32_t k,
                          double *or_, double *oi_)
{
    // Compute z_k^-1 = A^-1 * W^k in log-polar double to stay exact and safe.
    double mag_a = hypot(a_re, a_im);
    double mag_w = hypot(w_re, w_im);
    double la = fabs(mag_a - 1.0) <= 6e-8 ? 0.0 : log(mag_a);
    double ta = atan2(a_im, a_re);
    double lw = fabs(mag_w - 1.0) <= 6e-8 ? 0.0 : log(mag_w);
    double tw = atan2(w_im, w_re);
    double lr = -la + (double)k * lw;
    double tr = -ta + (double)k * tw;
    double sr = 0.0, si = 0.0;
    for (uint32_t n = 0u; n < n_in; n++) {
        double amp = exp((double)n * lr);
        double ang = (double)n * tr;
        double pr = amp * cos(ang), pi = amp * sin(ang);
        double xr = (double)x_in[2u * n], xi = (double)x_in[2u * n + 1u];
        sr += xr * pr - xi * pi;
        si += xr * pi + xi * pr;
    }
    *or_ = sr;
    *oi_ = si;
}

static void ref_czt(const float *x_in, uint32_t n_in, uint32_t n_out,
                    double a_re, double a_im, double w_re, double w_im,
                    double *out)
{
    for (uint32_t k = 0u; k < n_out; k++) {
        ref_czt_point(x_in, n_in, a_re, a_im, w_re, w_im, k, &out[2u * k],
                      &out[2u * k + 1u]);
    }
}

// Pure-double Hermitian positive-definite Cholesky solver for (G + lambda I) x = b.
// Matrix G is n x n stored row-major as interleaved complex double (2*n*n doubles).
static int ref_cholesky_solve_c64(const double *g_mat, const double *b,
                                  uint32_t n, double *x_out)
{
    double *L = (double *)xcalloc((size_t)n * n * 2u, sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double sr = g_mat[2u * ((size_t)i * n + j)];
            double si = g_mat[2u * ((size_t)i * n + j) + 1u];
            for (uint32_t k = 0u; k < j; k++) {
                double lir = L[2u * ((size_t)i * n + k)];
                double lii = L[2u * ((size_t)i * n + k) + 1u];
                double ljr = L[2u * ((size_t)j * n + k)];
                double lji = L[2u * ((size_t)j * n + k) + 1u];
                // L[i,k] * conj(L[j,k])
                sr -= (lir * ljr + lii * lji);
                si -= (lii * ljr - lir * lji);
            }
            if (i == j) {
                if (!(sr > 0.0)) {
                    free(L);
                    return -1;
                }
                L[2u * ((size_t)i * n + j)] = sqrt(sr);
                L[2u * ((size_t)i * n + j) + 1u] = 0.0;
            } else {
                double d = L[2u * ((size_t)j * n + j)];
                L[2u * ((size_t)i * n + j)] = sr / d;
                L[2u * ((size_t)i * n + j) + 1u] = si / d;
            }
        }
    }
    double *y = (double *)xcalloc((size_t)n * 2u, sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        double sr = b[2u * i], si = b[2u * i + 1u];
        for (uint32_t k = 0u; k < i; k++) {
            double lr = L[2u * ((size_t)i * n + k)];
            double li = L[2u * ((size_t)i * n + k) + 1u];
            double yr = y[2u * k], yi = y[2u * k + 1u];
            sr -= (lr * yr - li * yi);
            si -= (lr * yi + li * yr);
        }
        double d = L[2u * ((size_t)i * n + i)];
        y[2u * i] = sr / d;
        y[2u * i + 1u] = si / d;
    }
    for (int64_t i = (int64_t)n - 1; i >= 0; i--) {
        double sr = y[2u * (size_t)i], si = y[2u * (size_t)i + 1u];
        for (uint32_t k = (uint32_t)i + 1u; k < n; k++) {
            // conj(L[k, i]) * x[k]
            double lr = L[2u * ((size_t)k * n + (size_t)i)];
            double li = -L[2u * ((size_t)k * n + (size_t)i) + 1u];
            double xr = x_out[2u * k], xi = x_out[2u * k + 1u];
            sr -= (lr * xr - li * xi);
            si -= (lr * xi + li * xr);
        }
        double d = L[2u * ((size_t)i * n + (size_t)i)];
        x_out[2u * (size_t)i] = sr / d;
        x_out[2u * (size_t)i + 1u] = si / d;
    }
    free(y);
    free(L);
    return 0;
}

// Analytical smooth multi-ellipse phantom (Shepp-Logan inspired) on nx x ny.
static void build_phantom_2d(uint32_t nx, uint32_t ny, float *img)
{
    static const double ell[][6] = {
        {0.0, 0.0, 0.69, 0.92, 0.0, 1.0},
        {0.0, -0.0184, 0.6624, 0.874, 0.0, -0.8},
        {0.22, 0.0, 0.11, 0.31, -0.314159, -0.2},
        {-0.22, 0.0, 0.16, 0.41, 0.314159, -0.2},
        {0.0, 0.35, 0.21, 0.25, 0.0, 0.15},
        {0.0, 0.1, 0.06, 0.06, 0.0, 0.25},
        {-0.08, -0.605, 0.05, 0.03, 0.0, 0.2},
        {0.06, -0.605, 0.03, 0.05, 0.0, 0.2},
    };
    const size_t n_ell = sizeof(ell) / sizeof(ell[0]);
    for (uint32_t iy = 0u; iy < ny; iy++) {
        double py = 2.0 * ((double)iy + 0.5) / (double)ny - 1.0;
        for (uint32_t ix = 0u; ix < nx; ix++) {
            double px = 2.0 * ((double)ix + 0.5) / (double)nx - 1.0;
            double v = 0.0;
            for (size_t e = 0u; e < n_ell; e++) {
                double dx = px - ell[e][0], dy = py - ell[e][1];
                double cs = cos(ell[e][4]), sn = sin(ell[e][4]);
                double u = (dx * cs + dy * sn) / ell[e][2];
                double w = (-dx * sn + dy * cs) / ell[e][3];
                double r2 = u * u + w * w;
                if (r2 < 1.0) {
                    // Smooth C1 boundary avoids Gibbs ringing in bandlimited k-space.
                    double t = 1.0 - r2;
                    v += ell[e][5] * t * t;
                }
            }
            size_t idx = (size_t)iy * nx + ix;
            img[2u * idx] = (float)v;
            img[2u * idx + 1u] = (float)(0.15 * v * sin(2.0 * px + 1.5 * py));
        }
    }
}

// Golden-angle radial spokes covering the full [-pi, pi]^2 k-space square.
static void build_radial_traj(uint32_t n_spokes, uint32_t n_readout, float *x,
                              float *y)
{
    const double ga = 2.39996322972865332; // pi * (3 - sqrt(5))
    const double pi = 3.14159265358979323846;
    for (uint32_t s = 0u; s < n_spokes; s++) {
        double th = (double)s * ga;
        double cs = cos(th), sn = sin(th);
        double max_c = fabs(cs) > fabs(sn) ? fabs(cs) : fabs(sn);
        double r_max = pi / (max_c > 1e-12 ? max_c : 1.0);
        for (uint32_t r = 0u; r < n_readout; r++) {
            double kr = r_max * (2.0 * ((double)r + 0.5) / (double)n_readout - 1.0);
            size_t idx = (size_t)s * n_readout + r;
            x[idx] = (float)(kr * cs);
            y[idx] = (float)(kr * sn);
        }
    }
}

// Multi-interleaf Archimedean spiral covering the full [-pi, pi]^2 square
// with uniform area density (ratio of circumscribed disk to square = pi/2).
static void build_spiral_traj(uint32_t n_arms, uint32_t n_pts, float *x,
                              float *y)
{
    const double pi = 3.14159265358979323846;
    const double r_sq = pi * 1.415;
    for (uint32_t a = 0u; a < n_arms; a++) {
        double phi0 = 2.0 * pi * (double)a / (double)n_arms;
        uint32_t out_j = 0u;
        // Total disk steps ~ (pi/2) * n_pts so square receives ~n_pts uniformly
        const uint32_t max_steps = (uint32_t)((double)n_pts * 1.62) + 8u;
        for (uint32_t step = 0u; step < max_steps && out_j < n_pts; step++) {
            double t = sqrt(((double)step + 0.5) / ((double)n_pts * 1.575));
            if (t > 1.0) t = 1.0;
            double th = phi0 + 6.0 * pi * t;
            double rx = r_sq * t * cos(th);
            double ry = r_sq * t * sin(th);
            if (fabs(rx) <= pi && fabs(ry) <= pi) {
                size_t idx = (size_t)a * n_pts + out_j;
                x[idx] = (float)rx;
                y[idx] = (float)ry;
                out_j++;
            }
        }
        // Fill any 1-2 remaining slots near corners cleanly
        while (out_j < n_pts) {
            double th = phi0 + 0.1 * (double)out_j;
            size_t idx = (size_t)a * n_pts + out_j;
            x[idx] = (float)(pi * 0.99 * cos(th));
            y[idx] = (float)(pi * 0.99 * sin(th));
            out_j++;
        }
    }
}

// ---------------------------------------------------------------------------
// 1. Validation, Helper Checks, & NONFINITE > RANGE Priority
// ---------------------------------------------------------------------------

static void test_validation_and_helpers(void)
{
    // Pure helper checks
    CHECK(bm_nufft_es_beta(0u) > 18.0 && bm_nufft_es_beta(0u) < 19.0,
          "default beta");
    CHECK(bm_nufft_es_beta(4u) > 9.0 && bm_nufft_es_beta(12u) > 27.0,
          "beta range");
    CHECK(bm_nufft_es_beta(3u) == 0.0 && bm_nufft_es_beta(7u) == 0.0 &&
              bm_nufft_es_beta(14u) == 0.0,
          "invalid beta == 0");

    CHECK(bm_nufft_fine_len(1u, 0u) == 16u, "fine_len(1)=16");
    CHECK(bm_nufft_fine_len(64u, 8u) == 128u, "fine_len(64,8)=128");
    CHECK(bm_nufft_fine_len(100u, 8u) == 256u, "fine_len(100,8)=256");
    CHECK(bm_nufft_fine_len(0u, 8u) == 0u, "fine_len(0)=0");
    CHECK(bm_nufft_fine_len(64u, 5u) == 0u, "fine_len bad w");

    CHECK(bm_nufft_czt_fft_len(127u, 127u) == 256u, "czt_fft_len(127,127)");
    CHECK(bm_nufft_czt_fft_len(4099u, 4099u) == 16384u, "czt_fft_len(4099)");
    CHECK(bm_nufft_czt_fft_len(0u, 10u) == 0u, "czt_fft_len(0)");

    // Params validation
    CHECK(bm_nufft_params_check(NULL, BM_NUFFT_FLAG_FFT_ORDER, 0) == BM_OK,
          "params NULL");
    bm_nufft_params p = {0};
    CHECK(bm_nufft_params_check(&p, BM_NUFFT_FLAG_FFT_ORDER, 0) == BM_OK,
          "params zero");
    p.kernel_width = 5u;
    CHECK(bm_nufft_params_check(&p, 0u, 0) == BM_ERR_RANGE, "bad kernel_width");
    p.kernel_width = 8u;
    p.flags = 1u << 10;
    CHECK(bm_nufft_params_check(&p, BM_NUFFT_FLAG_FFT_ORDER, 0) == BM_ERR_ARG,
          "bad flags");
    p.flags = 0u;
    p.reserved = 1u;
    CHECK(bm_nufft_params_check(&p, 0u, 0) == BM_ERR_ARG, "bad reserved");
    p.reserved = 0u;
    p.type3_nf_x = 64u;
    CHECK(bm_nufft_params_check(&p, 0u, 0) == BM_ERR_ARG,
          "type3 hint disallowed");
    CHECK(bm_nufft_params_check(&p, 0u, 1) == BM_OK, "type3 hint pow2");
    p.type3_nf_x = 16u;
    CHECK(bm_nufft_params_check(&p, 0u, 1) == BM_ERR_RANGE,
          "type3 hint < 32 rejected");
    p.type3_nf_x = 0u;
    p.type3_nf_y = 16u;
    CHECK(bm_nufft_params_check(&p, 0u, 1) == BM_ERR_RANGE,
          "type3 y hint < 32 rejected");
    p.type3_nf_y = 0u;
    p.type3_nf_x = 100u;
    CHECK(bm_nufft_params_check(&p, 0u, 1) == BM_ERR_RANGE,
          "type3 hint non-pow2");

    // Recon params validation: NONFINITE strictly prioritized over RANGE!
    CHECK(bm_nufft_recon_params_check(NULL) == BM_OK, "recon params NULL");
    bm_nufft_recon_params rp = {0};
    rp.lambda = NAN;
    rp.cg_tol = -1.0f;
    CHECK(bm_nufft_recon_params_check(&rp) == BM_ERR_NONFINITE,
          "recon NONFINITE > RANGE (lambda NaN, tol < 0)");
    rp.lambda = -1.0f;
    rp.cg_tol = INFINITY;
    CHECK(bm_nufft_recon_params_check(&rp) == BM_ERR_NONFINITE,
          "recon NONFINITE > RANGE (lambda < 0, tol Inf)");
    rp.lambda = -1.0f;
    rp.cg_tol = 1e-6f;
    CHECK(bm_nufft_recon_params_check(&rp) == BM_ERR_RANGE,
          "recon lambda < 0 -> RANGE");
    rp.lambda = 0.0f;
    rp.cg_tol = -1e-6f;
    CHECK(bm_nufft_recon_params_check(&rp) == BM_ERR_RANGE,
          "recon cg_tol < 0 -> RANGE");
    rp.cg_tol = 1e-6f;
    rp.pm_iters = BM_NUFFT_MAX_PM_ITERS + 1u;
    rp.lambda = NAN;
    CHECK(bm_nufft_recon_params_check(&rp) == BM_ERR_NONFINITE,
          "recon NONFINITE > bad pm_iters");

    // Runtime arg/overlap/NONFINITE/RANGE priority checks
    float x[8] = {0.1f, -0.2f, 0.3f, -0.4f, 0.5f, -0.6f, 0.7f, -0.8f};
    float y[8] = {0.2f, 0.1f, -0.3f, 0.4f, -0.5f, 0.6f, -0.7f, 0.8f};
    float c[16] = {1, 0, 2, 1, -1, 0.5f, 0.25f, -0.75f,
                   1, 1, 0, 2, -0.5f, 0, 0.3f, 0.4f};
    float out[64] = {0};

    CHECK(bm_cpu_nufft_type1_1d_c32(NULL, c, 8u, 8u, 1u, BM_NUFFT_SIGN_POS, out,
                                    NULL, NULL) == BM_ERR_ARG,
          "null x");
    CHECK(bm_cpu_nufft_type1_1d_c32(x, c, 0u, 8u, 1u, BM_NUFFT_SIGN_POS, out,
                                    NULL, NULL) == BM_ERR_ARG,
          "m==0");
    CHECK(bm_cpu_nufft_type1_1d_c32(x, c, 8u, 8u, 1u, (bm_nufft_sign)0, out,
                                    NULL, NULL) == BM_ERR_ARG,
          "bad sign");
    CHECK(bm_cpu_nufft_type1_1d_c32(x, c, 8u, 8u, 1u, BM_NUFFT_SIGN_POS, c,
                                    NULL, NULL) == BM_ERR_ARG,
          "overlap c==out");

    // NONFINITE in coords or strengths
    float x_bad[8];
    memcpy(x_bad, x, sizeof x);
    x_bad[5] = NAN;
    CHECK(bm_cpu_nufft_type1_1d_c32(x_bad, c, 8u, 8u, 1u, BM_NUFFT_SIGN_POS,
                                    out, NULL, NULL) == BM_ERR_NONFINITE,
          "type1 NaN x");
    x_bad[5] = -INFINITY;
    CHECK(bm_cpu_nufft_type2_1d_c32(x_bad, c, 8u, 8u, 1u, BM_NUFFT_SIGN_NEG,
                                    out, NULL, NULL) == BM_ERR_NONFINITE,
          "type2 -Inf x");

    float c_bad[16];
    memcpy(c_bad, c, sizeof c);
    c_bad[9] = INFINITY;
    CHECK(bm_cpu_nufft_type1_1d_c32(x, c_bad, 8u, 8u, 1u, BM_NUFFT_SIGN_POS,
                                    out, NULL, NULL) == BM_ERR_NONFINITE,
          "type1 Inf c");
    CHECK(bm_cpu_nufft_type3_1d_c32(x, c_bad, 8u, y, 8u, 1u, BM_NUFFT_SIGN_POS,
                                    out, NULL, NULL) == BM_ERR_NONFINITE,
          "type3 Inf c");

    // CZT NONFINITE > RANGE priority
    CHECK(bm_cpu_nufft_czt_c32(c, 8u, 8u, 1u, 0.0f, 0.0f, NAN, 0.0f, out, NULL,
                               NULL) == BM_ERR_NONFINITE,
          "czt a==0 + w==NaN -> NONFINITE");
    CHECK(bm_cpu_nufft_czt_c32(c, 8u, 8u, 1u, 0.0f, 0.0f, 1.0f, 0.0f, out, NULL,
                               NULL) == BM_ERR_RANGE,
          "czt a==0 -> RANGE");
    CHECK(bm_cpu_nufft_czt_c32(c, 8u, 8u, 1u, 1.0f, 0.0f, 0.0f, 0.0f, out, NULL,
                               NULL) == BM_ERR_RANGE,
          "czt w==0 -> RANGE");
    // Spiral overflow on large N vs NaN in input -> NONFINITE wins!
    float *c_big = (float *)xcalloc(2048u * 2u, sizeof(float));
    float *o_big = (float *)xcalloc(2048u * 2u, sizeof(float));
    c_big[0] = 1.0f;
    CHECK(bm_cpu_nufft_czt_c32(c_big, 512u, 512u, 1u, 1.0f, 0.0f, 2.0f, 0.0f,
                               o_big, NULL, NULL) == BM_ERR_RANGE,
          "czt spiral overflow -> RANGE");
    c_big[100] = NAN;
    CHECK(bm_cpu_nufft_czt_c32(c_big, 512u, 512u, 1u, 1.0f, 0.0f, 2.0f, 0.0f,
                               o_big, NULL, NULL) == BM_ERR_NONFINITE,
          "czt NaN input + spiral overflow -> NONFINITE");
    free(c_big);
    free(o_big);

    // Recon NONFINITE > RANGE on data weights
    float w_bad[8] = {-1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f, 1.0f};
    float w_out[8] = {0};
    bm_nufft_recon_params rpok = {1u, 8u, 0u, 0u, 4u, 0.01f, 0.0f, 0u};
    CHECK(bm_cpu_nufft_recon_2d_c32(x, y, c, w_bad, 8u, 4u, 4u, 1u,
                                    BM_NUFFT_SIGN_NEG, out, w_out, &rpok,
                                    NULL) == BM_ERR_RANGE,
          "recon negative w_in -> RANGE");
    w_bad[4] = NAN;
    CHECK(bm_cpu_nufft_recon_2d_c32(x, y, c, w_bad, 8u, 4u, 4u, 1u,
                                    BM_NUFFT_SIGN_NEG, out, w_out, &rpok,
                                    NULL) == BM_ERR_NONFINITE,
          "recon neg + NaN w_in -> NONFINITE");
    // Overlap x_out and w_out
    float w_good[8] = {1, 1, 1, 1, 1, 1, 1, 1};
    CHECK(bm_cpu_nufft_recon_2d_c32(x, y, c, w_good, 8u, 4u, 4u, 1u,
                                    BM_NUFFT_SIGN_NEG, out, out, &rpok,
                                    NULL) == BM_ERR_ARG,
          "recon x_out==w_out overlap");
}

// ---------------------------------------------------------------------------
// 2. CPU Type-1 & Type-2 (1D/2D/3D): Direct O(MN), Adjoint, DFT, Scales, 1T==10T
// ---------------------------------------------------------------------------

static void test_cpu_type1_and_type2(void)
{
    uint64_t rng = 0x16300101ull;
    const double pi = 3.14159265358979323846;

    // 2A. 1D Type-1 & Type-2 across widths {4, 6, 8, 10, 12}, signs, FFT_ORDER,
    //     non-pow2 nx=37, clustered + wrapped coordinates |x| ~ 1e4.
    {
        const uint32_t m = 257u, nx = 37u, batch = 3u;
        float *x = (float *)xmalloc((size_t)batch * m * sizeof(float));
        float *c = (float *)xmalloc((size_t)batch * m * 2u * sizeof(float));
        float *f_in = (float *)xmalloc((size_t)batch * nx * 2u * sizeof(float));
        float *f_out = (float *)xmalloc((size_t)batch * nx * 2u * sizeof(float));
        float *c_out = (float *)xmalloc((size_t)batch * m * 2u * sizeof(float));
        double *ref1 = (double *)xmalloc((size_t)nx * 2u * sizeof(double));
        double *ref2 = (double *)xmalloc((size_t)m * 2u * sizeof(double));

        for (uint32_t b = 0u; b < batch; b++) {
            for (uint32_t j = 0u; j < m; j++) {
                double xv;
                if (j < 40u) {
                    // Tightly clustered near 0
                    xv = 0.01 * rng_f(&rng, -1.0, 1.0);
                } else if (j < 80u) {
                    // Large wrapped coordinates |x| >> 2*pi
                    xv = rng_f(&rng, -10000.0, 10000.0);
                } else {
                    xv = rng_f(&rng, -pi, pi);
                }
                x[(size_t)b * m + j] = (float)xv;
                c[2u * ((size_t)b * m + j)] = rng_f(&rng, -1.0, 1.0);
                c[2u * ((size_t)b * m + j) + 1u] = rng_f(&rng, -1.0, 1.0);
            }
            for (uint32_t ix = 0u; ix < nx; ix++) {
                f_in[2u * ((size_t)b * nx + ix)] = rng_f(&rng, -1.0, 1.0);
                f_in[2u * ((size_t)b * nx + ix) + 1u] = rng_f(&rng, -1.0, 1.0);
            }
        }

        const uint32_t widths[5] = {4u, 6u, 8u, 10u, 12u};
        const double tols[5] = {1e-3, 1.5e-5, 1.5e-6, 1.5e-6, 1.5e-6};
        for (int wi = 0; wi < 5; wi++) {
            uint32_t flags = (wi & 1) ? BM_NUFFT_FLAG_FFT_ORDER : 0u;
            flags |= BM_NUFFT_FLAG_PER_BATCH_COORDS;
            bm_nufft_sign sgn = (wi & 1) ? BM_NUFFT_SIGN_NEG : BM_NUFFT_SIGN_POS;
            bm_nufft_params prm = {4u, widths[wi], flags, 0u, 0u, 0u};
            CHECK(bm_cpu_nufft_type1_1d_c32(x, c, m, nx, batch, sgn, f_out,
                                            &prm, NULL) == BM_OK,
                  "1d t1 w=%u", widths[wi]);
            CHECK(bm_cpu_nufft_type2_1d_c32(x, f_in, m, nx, batch, sgn, c_out,
                                            &prm, NULL) == BM_OK,
                  "1d t2 w=%u", widths[wi]);
            for (uint32_t b = 0u; b < batch; b++) {
                ref_type1_1d(x + (size_t)b * m, c + 2u * (size_t)b * m, m, nx,
                             (int)sgn, (flags & BM_NUFFT_FLAG_FFT_ORDER) != 0u,
                             ref1);
                double e1 = rel_l2_c32_vs_f64(f_out + 2u * (size_t)b * nx, ref1,
                                              nx);
                CHECK(e1 < tols[wi], "1d t1 w=%u b=%u err=%.3e", widths[wi], b,
                      e1);
                ref_type2_1d(x + (size_t)b * m, f_in + 2u * (size_t)b * nx, m,
                             nx, (int)sgn,
                             (flags & BM_NUFFT_FLAG_FFT_ORDER) != 0u, ref2);
                double e2 = rel_l2_c32_vs_f64(c_out + 2u * (size_t)b * m, ref2,
                                              m);
                CHECK(e2 < tols[wi], "1d t2 w=%u b=%u err=%.3e", widths[wi], b,
                      e2);
            }
        }

        // Exact Adjointness Identity in 1D: <T1(+)(c), F> == <c, T2(-)(F)>
        {
            bm_nufft_params prm = {2u, 8u, 0u, 0u, 0u, 0u};
            CHECK(bm_cpu_nufft_type1_1d_c32(x, c, m, nx, 1u, BM_NUFFT_SIGN_POS,
                                            f_out, &prm, NULL) == BM_OK,
                  "1d adj t1");
            CHECK(bm_cpu_nufft_type2_1d_c32(x, f_in, m, nx, 1u,
                                            BM_NUFFT_SIGN_NEG, c_out, &prm,
                                            NULL) == BM_OK,
                  "1d adj t2");
            double lhs_r = 0.0, lhs_i = 0.0, rhs_r = 0.0, rhs_i = 0.0;
            for (uint32_t ix = 0u; ix < nx; ix++) {
                double ar = f_out[2u * ix], ai = f_out[2u * ix + 1u];
                double br = f_in[2u * ix], bi = f_in[2u * ix + 1u];
                lhs_r += ar * br + ai * bi;
                lhs_i += ai * br - ar * bi;
            }
            for (uint32_t j = 0u; j < m; j++) {
                double ar = c[2u * j], ai = c[2u * j + 1u];
                double br = c_out[2u * j], bi = c_out[2u * j + 1u];
                rhs_r += ar * br + ai * bi;
                rhs_i += ai * br - ar * bi;
            }
            double mag = hypot(lhs_r, lhs_i) + 1e-30;
            double diff = hypot(lhs_r - rhs_r, lhs_i - rhs_i) / mag;
            CHECK(diff < 1e-5, "1d adjointness diff=%.3e", diff);
        }

        // Exact Uniform-Grid DFT Collapse: x_j = 2*pi*j/N -> standard DFT
        {
            const uint32_t nu = 31u;
            float xu[31], fu[62], cu[62];
            double ref_dft[62];
            for (uint32_t j = 0u; j < nu; j++) {
                xu[j] = (float)(2.0 * pi * (double)j / (double)nu);
                fu[2u * j] = rng_f(&rng, -1.0, 1.0);
                fu[2u * j + 1u] = rng_f(&rng, -1.0, 1.0);
            }
            bm_nufft_params prm = {1u, 8u, BM_NUFFT_FLAG_FFT_ORDER, 0u, 0u, 0u};
            CHECK(bm_cpu_nufft_type2_1d_c32(xu, fu, nu, nu, 1u,
                                            BM_NUFFT_SIGN_NEG, cu, &prm,
                                            NULL) == BM_OK,
                  "1d dft collapse");
            for (uint32_t j = 0u; j < nu; j++) {
                double sr = 0.0, si = 0.0;
                for (uint32_t k = 0u; k < nu; k++) {
                    double ang = -2.0 * pi * (double)k * (double)j / (double)nu;
                    double cs = cos(ang), sn = sin(ang);
                    sr += (double)fu[2u * k] * cs - (double)fu[2u * k + 1u] * sn;
                    si += (double)fu[2u * k] * sn + (double)fu[2u * k + 1u] * cs;
                }
                ref_dft[2u * j] = sr;
                ref_dft[2u * j + 1u] = si;
            }
            double edft = rel_l2_c32_vs_f64(cu, ref_dft, nu);
            CHECK(edft < 1e-6, "1d uniform DFT collapse err=%.3e", edft);
        }

        // Extreme scaling invariance 1e-18f and 1e18f (Type-1 & Type-2)
        {
            const float scales[2] = {1e-18f, 1e18f};
            float *c_sc = (float *)xmalloc((size_t)m * 2u * sizeof(float));
            float *f_sc = (float *)xmalloc((size_t)nx * 2u * sizeof(float));
            float *f_base = (float *)xmalloc((size_t)nx * 2u * sizeof(float));
            float *c_base = (float *)xmalloc((size_t)m * 2u * sizeof(float));
            float *f_got = (float *)xmalloc((size_t)nx * 2u * sizeof(float));
            float *c_got = (float *)xmalloc((size_t)m * 2u * sizeof(float));
            bm_nufft_params prm = {2u, 8u, 0u, 0u, 0u, 0u};
            CHECK(bm_cpu_nufft_type1_1d_c32(x, c, m, nx, 1u, BM_NUFFT_SIGN_POS,
                                            f_base, &prm, NULL) == BM_OK,
                  "scale base t1");
            CHECK(bm_cpu_nufft_type2_1d_c32(x, f_in, m, nx, 1u,
                                            BM_NUFFT_SIGN_NEG, c_base, &prm,
                                            NULL) == BM_OK,
                  "scale base t2");
            for (int si = 0; si < 2; si++) {
                float sc = scales[si];
                for (uint32_t j = 0u; j < m * 2u; j++) c_sc[j] = c[j] * sc;
                for (uint32_t ix = 0u; ix < nx * 2u; ix++)
                    f_sc[ix] = f_in[ix] * sc;
                CHECK(bm_cpu_nufft_type1_1d_c32(x, c_sc, m, nx, 1u,
                                                BM_NUFFT_SIGN_POS, f_got, &prm,
                                                NULL) == BM_OK,
                      "scale %.0e t1", sc);
                CHECK(bm_cpu_nufft_type2_1d_c32(x, f_sc, m, nx, 1u,
                                                BM_NUFFT_SIGN_NEG, c_got, &prm,
                                                NULL) == BM_OK,
                      "scale %.0e t2", sc);
                for (uint32_t ix = 0u; ix < nx * 2u; ix++) f_got[ix] /= sc;
                for (uint32_t j = 0u; j < m * 2u; j++) c_got[j] /= sc;
                CHECK(rel_l2_c32(f_got, f_base, nx) < 1e-6,
                      "scale %.0e t1 parity", sc);
                CHECK(rel_l2_c32(c_got, c_base, m) < 1e-6,
                      "scale %.0e t2 parity", sc);
            }
            free(c_sc);
            free(f_sc);
            free(f_base);
            free(c_base);
            free(f_got);
            free(c_got);
        }

        free(x);
        free(c);
        free(f_in);
        free(f_out);
        free(c_out);
        free(ref1);
        free(ref2);
    }

    // 2B. 2D Type-1 & Type-2: non-pow2 (21 x 19), direct O(MN), adjointness
    {
        const uint32_t nx = 21u, ny = 19u, m = 313u, batch = 2u;
        const size_t ngrid = (size_t)nx * ny;
        float *x = (float *)xmalloc((size_t)m * sizeof(float));
        float *y = (float *)xmalloc((size_t)m * sizeof(float));
        float *c = (float *)xmalloc((size_t)batch * m * 2u * sizeof(float));
        float *f_in = (float *)xmalloc((size_t)batch * ngrid * 2u * sizeof(float));
        float *f_out = (float *)xmalloc((size_t)batch * ngrid * 2u * sizeof(float));
        float *c_out = (float *)xmalloc((size_t)batch * m * 2u * sizeof(float));
        double *ref1 = (double *)xmalloc(ngrid * 2u * sizeof(double));
        double *ref2 = (double *)xmalloc((size_t)m * 2u * sizeof(double));

        for (uint32_t j = 0u; j < m; j++) {
            x[j] = (j < 30u) ? rng_f(&rng, -5000.0, 5000.0)
                             : rng_f(&rng, -pi, pi);
            y[j] = (j < 30u) ? rng_f(&rng, -0.02, 0.02) : rng_f(&rng, -pi, pi);
        }
        for (size_t i = 0u; i < (size_t)batch * m * 2u; i++)
            c[i] = rng_f(&rng, -1.0, 1.0);
        for (size_t i = 0u; i < (size_t)batch * ngrid * 2u; i++)
            f_in[i] = rng_f(&rng, -1.0, 1.0);

        for (int pass = 0; pass < 2; pass++) {
            uint32_t flags = pass ? BM_NUFFT_FLAG_FFT_ORDER : 0u;
            bm_nufft_sign sgn = pass ? BM_NUFFT_SIGN_NEG : BM_NUFFT_SIGN_POS;
            bm_nufft_params prm = {4u, 8u, flags, 0u, 0u, 0u};
            CHECK(bm_cpu_nufft_type1_2d_c32(x, y, c, m, nx, ny, batch, sgn,
                                            f_out, &prm, NULL) == BM_OK,
                  "2d t1 pass=%d", pass);
            CHECK(bm_cpu_nufft_type2_2d_c32(x, y, f_in, m, nx, ny, batch, sgn,
                                            c_out, &prm, NULL) == BM_OK,
                  "2d t2 pass=%d", pass);
            for (uint32_t b = 0u; b < batch; b++) {
                ref_type1_2d(x, y, c + 2u * (size_t)b * m, m, nx, ny, (int)sgn,
                             pass != 0, ref1);
                double e1 = rel_l2_c32_vs_f64(f_out + 2u * (size_t)b * ngrid,
                                              ref1, ngrid);
                CHECK(e1 < 1.5e-6, "2d t1 pass=%d b=%u err=%.3e", pass, b, e1);
                ref_type2_2d(x, y, f_in + 2u * (size_t)b * ngrid, m, nx, ny,
                             (int)sgn, pass != 0, ref2);
                double e2 = rel_l2_c32_vs_f64(c_out + 2u * (size_t)b * m, ref2,
                                              m);
                CHECK(e2 < 1.5e-6, "2d t2 pass=%d b=%u err=%.3e", pass, b, e2);
            }
        }

        // Exact 2D Adjointness: <T1(+)(c), F> == <c, T2(-)(F)>
        bm_nufft_params prm = {4u, 8u, 0u, 0u, 0u, 0u};
        CHECK(bm_cpu_nufft_type1_2d_c32(x, y, c, m, nx, ny, 1u,
                                        BM_NUFFT_SIGN_POS, f_out, &prm,
                                        NULL) == BM_OK,
              "2d adj t1");
        CHECK(bm_cpu_nufft_type2_2d_c32(x, y, f_in, m, nx, ny, 1u,
                                        BM_NUFFT_SIGN_NEG, c_out, &prm,
                                        NULL) == BM_OK,
              "2d adj t2");
        double lhs_r = 0.0, lhs_i = 0.0, rhs_r = 0.0, rhs_i = 0.0;
        for (size_t i = 0u; i < ngrid; i++) {
            lhs_r += (double)f_out[2u * i] * f_in[2u * i] +
                     (double)f_out[2u * i + 1u] * f_in[2u * i + 1u];
            lhs_i += (double)f_out[2u * i + 1u] * f_in[2u * i] -
                     (double)f_out[2u * i] * f_in[2u * i + 1u];
        }
        for (uint32_t j = 0u; j < m; j++) {
            rhs_r += (double)c[2u * j] * c_out[2u * j] +
                     (double)c[2u * j + 1u] * c_out[2u * j + 1u];
            rhs_i += (double)c[2u * j + 1u] * c_out[2u * j] -
                     (double)c[2u * j] * c_out[2u * j + 1u];
        }
        double diff = hypot(lhs_r - rhs_r, lhs_i - rhs_i) /
                      (hypot(lhs_r, lhs_i) + 1e-30);
        CHECK(diff < 1e-5, "2d adjointness diff=%.3e", diff);

        free(x);
        free(y);
        free(c);
        free(f_in);
        free(f_out);
        free(c_out);
        free(ref1);
        free(ref2);
    }

    // 2C. 3D Type-1 & Type-2: non-pow2 (7 x 9 x 11), direct O(MN), adjointness
    {
        const uint32_t nx = 7u, ny = 9u, nz = 11u, m = 197u;
        const size_t ngrid = (size_t)nx * ny * nz;
        float *x = (float *)xmalloc((size_t)m * sizeof(float));
        float *y = (float *)xmalloc((size_t)m * sizeof(float));
        float *z = (float *)xmalloc((size_t)m * sizeof(float));
        float *c = (float *)xmalloc((size_t)m * 2u * sizeof(float));
        float *f_in = (float *)xmalloc(ngrid * 2u * sizeof(float));
        float *f_out = (float *)xmalloc(ngrid * 2u * sizeof(float));
        float *c_out = (float *)xmalloc((size_t)m * 2u * sizeof(float));
        double *ref1 = (double *)xmalloc(ngrid * 2u * sizeof(double));
        double *ref2 = (double *)xmalloc((size_t)m * 2u * sizeof(double));

        for (uint32_t j = 0u; j < m; j++) {
            x[j] = rng_f(&rng, -pi, pi);
            y[j] = rng_f(&rng, -pi, pi);
            z[j] = rng_f(&rng, -pi, pi);
            c[2u * j] = rng_f(&rng, -1.0, 1.0);
            c[2u * j + 1u] = rng_f(&rng, -1.0, 1.0);
        }
        for (size_t i = 0u; i < ngrid * 2u; i++) f_in[i] = rng_f(&rng, -1.0, 1.0);

        bm_nufft_params prm = {4u, 8u, 0u, 0u, 0u, 0u};
        CHECK(bm_cpu_nufft_type1_3d_c32(x, y, z, c, m, nx, ny, nz, 1u,
                                        BM_NUFFT_SIGN_POS, f_out, &prm,
                                        NULL) == BM_OK,
              "3d t1");
        CHECK(bm_cpu_nufft_type2_3d_c32(x, y, z, f_in, m, nx, ny, nz, 1u,
                                        BM_NUFFT_SIGN_NEG, c_out, &prm,
                                        NULL) == BM_OK,
              "3d t2");
        ref_type1_3d(x, y, z, c, m, nx, ny, nz, 1, 0u, ref1);
        ref_type2_3d(x, y, z, f_in, m, nx, ny, nz, -1, 0u, ref2);
        double e1 = rel_l2_c32_vs_f64(f_out, ref1, ngrid);
        double e2 = rel_l2_c32_vs_f64(c_out, ref2, m);
        CHECK(e1 < 2e-6, "3d t1 err=%.3e", e1);
        CHECK(e2 < 2e-6, "3d t2 err=%.3e", e2);

        double lhs_r = 0.0, lhs_i = 0.0, rhs_r = 0.0, rhs_i = 0.0;
        for (size_t i = 0u; i < ngrid; i++) {
            lhs_r += (double)f_out[2u * i] * f_in[2u * i] +
                     (double)f_out[2u * i + 1u] * f_in[2u * i + 1u];
            lhs_i += (double)f_out[2u * i + 1u] * f_in[2u * i] -
                     (double)f_out[2u * i] * f_in[2u * i + 1u];
        }
        for (uint32_t j = 0u; j < m; j++) {
            rhs_r += (double)c[2u * j] * c_out[2u * j] +
                     (double)c[2u * j + 1u] * c_out[2u * j + 1u];
            rhs_i += (double)c[2u * j + 1u] * c_out[2u * j] -
                     (double)c[2u * j] * c_out[2u * j + 1u];
        }
        double diff = hypot(lhs_r - rhs_r, lhs_i - rhs_i) /
                      (hypot(lhs_r, lhs_i) + 1e-30);
        CHECK(diff < 1e-5, "3d adjointness diff=%.3e", diff);

        free(x);
        free(y);
        free(z);
        free(c);
        free(f_in);
        free(f_out);
        free(c_out);
        free(ref1);
        free(ref2);
    }

    // 2D. 1T == 10T cross-thread parity on multi-threaded workloads
    {
        const uint32_t nx = 128u, ny = 96u, m = 32768u, batch = 2u;
        const size_t ngrid = (size_t)nx * ny;
        float *x = (float *)xmalloc((size_t)m * sizeof(float));
        float *y = (float *)xmalloc((size_t)m * sizeof(float));
        float *c = (float *)xmalloc((size_t)batch * m * 2u * sizeof(float));
        float *f1 = (float *)xmalloc((size_t)batch * ngrid * 2u * sizeof(float));
        float *f10 = (float *)xmalloc((size_t)batch * ngrid * 2u * sizeof(float));
        float *c1 = (float *)xmalloc((size_t)batch * m * 2u * sizeof(float));
        float *c10 = (float *)xmalloc((size_t)batch * m * 2u * sizeof(float));
        for (uint32_t j = 0u; j < m; j++) {
            x[j] = rng_f(&rng, -pi, pi);
            y[j] = rng_f(&rng, -pi, pi);
        }
        for (size_t i = 0u; i < (size_t)batch * m * 2u; i++)
            c[i] = rng_f(&rng, -1.0, 1.0);
        bm_nufft_params p1 = {1u, 8u, 0u, 0u, 0u, 0u};
        bm_nufft_params p10 = {10u, 8u, 0u, 0u, 0u, 0u};
        CHECK(bm_cpu_nufft_type1_2d_c32(x, y, c, m, nx, ny, batch,
                                        BM_NUFFT_SIGN_POS, f1, &p1,
                                        NULL) == BM_OK,
              "2d 1T");
        CHECK(bm_cpu_nufft_type1_2d_c32(x, y, c, m, nx, ny, batch,
                                        BM_NUFFT_SIGN_POS, f10, &p10,
                                        NULL) == BM_OK,
              "2d 10T");
        CHECK(rel_l2_c32(f1, f10, (size_t)batch * ngrid) < 1e-6,
              "2d t1 1T==10T");
        CHECK(bm_cpu_nufft_type2_2d_c32(x, y, f1, m, nx, ny, batch,
                                        BM_NUFFT_SIGN_NEG, c1, &p1,
                                        NULL) == BM_OK,
              "2d t2 1T");
        CHECK(bm_cpu_nufft_type2_2d_c32(x, y, f1, m, nx, ny, batch,
                                        BM_NUFFT_SIGN_NEG, c10, &p10,
                                        NULL) == BM_OK,
              "2d t2 10T");
        CHECK(rel_l2_c32(c1, c10, (size_t)batch * m) < 1e-6, "2d t2 1T==10T");
        free(x);
        free(y);
        free(c);
        free(f1);
        free(f10);
        free(c1);
        free(c10);
    }
}

// ---------------------------------------------------------------------------
// 3. CPU Type-3 (1D/2D): Direct O(MK) Non-Centered, Asymmetric, Stretched
// ---------------------------------------------------------------------------

static void test_cpu_type3(void)
{
    uint64_t rng = 0x16300202ull;

    // 3A. 1D Type-3: non-centered, negative, stretched, per-batch coords, w=6 & w=8
    {
        const uint32_t m = 211u, k = 179u, batch = 3u;
        float *x = (float *)xmalloc((size_t)batch * m * sizeof(float));
        float *s = (float *)xmalloc((size_t)batch * k * sizeof(float));
        float *c = (float *)xmalloc((size_t)batch * m * 2u * sizeof(float));
        float *out = (float *)xmalloc((size_t)batch * k * 2u * sizeof(float));
        double *ref = (double *)xmalloc((size_t)k * 2u * sizeof(double));

        for (uint32_t b = 0u; b < batch; b++) {
            for (uint32_t j = 0u; j < m; j++) {
                // Non-centered asymmetric shifted domain per batch
                x[(size_t)b * m + j] =
                    (b == 2u) ? -4.5f // degenerate zero-span batch!
                              : rng_f(&rng, -11.0 + 3.0 * b, -2.0 + 5.0 * b);
                c[2u * ((size_t)b * m + j)] = rng_f(&rng, -1.0, 1.0);
                c[2u * ((size_t)b * m + j) + 1u] = rng_f(&rng, -1.0, 1.0);
            }
            for (uint32_t i = 0u; i < k; i++) {
                s[(size_t)b * k + i] =
                    rng_f(&rng, 7.0 - 15.0 * b, 23.0 - 10.0 * b);
            }
        }

        const uint32_t ws[2] = {6u, 8u};
        const double tols[2] = {1.5e-5, 2e-6};
        for (int wi = 0; wi < 2; wi++) {
            bm_nufft_sign sgn = wi ? BM_NUFFT_SIGN_NEG : BM_NUFFT_SIGN_POS;
            bm_nufft_params prm = {4u, ws[wi], BM_NUFFT_FLAG_PER_BATCH_COORDS,
                                   0u, 0u, 0u};
            CHECK(bm_cpu_nufft_type3_1d_c32(x, c, m, s, k, batch, sgn, out,
                                            &prm, NULL) == BM_OK,
                  "t3 1d w=%u", ws[wi]);
            for (uint32_t b = 0u; b < batch; b++) {
                ref_type3_1d(x + (size_t)b * m, c + 2u * (size_t)b * m, m,
                             s + (size_t)b * k, k, (int)sgn, ref);
                double err = rel_l2_c32_vs_f64(out + 2u * (size_t)b * k, ref, k);
                CHECK(err < tols[wi], "t3 1d w=%u b=%u err=%.3e", ws[wi], b,
                      err);
            }
        }

        free(x);
        free(s);
        free(c);
        free(out);
        free(ref);
    }

    // 3B. 2D Type-3: anisotropic shifted domains + 1T==10T + extreme scale
    {
        const uint32_t m = 256u, k = 192u, batch = 2u;
        float *x = (float *)xmalloc((size_t)m * sizeof(float));
        float *y = (float *)xmalloc((size_t)m * sizeof(float));
        float *sx = (float *)xmalloc((size_t)k * sizeof(float));
        float *sy = (float *)xmalloc((size_t)k * sizeof(float));
        float *c = (float *)xmalloc((size_t)batch * m * 2u * sizeof(float));
        float *o1 = (float *)xmalloc((size_t)batch * k * 2u * sizeof(float));
        float *o10 = (float *)xmalloc((size_t)batch * k * 2u * sizeof(float));
        double *ref = (double *)xmalloc((size_t)k * 2u * sizeof(double));

        for (uint32_t j = 0u; j < m; j++) {
            x[j] = rng_f(&rng, -3.5, 6.5);
            y[j] = rng_f(&rng, -12.0, -5.0);
        }
        for (uint32_t i = 0u; i < k; i++) {
            sx[i] = rng_f(&rng, -4.0, 7.0);
            sy[i] = rng_f(&rng, 2.0, 9.0);
        }
        for (size_t i = 0u; i < (size_t)batch * m * 2u; i++)
            c[i] = rng_f(&rng, -1.0, 1.0);

        bm_nufft_params p1 = {1u, 8u, 0u, 0u, 0u, 0u};
        bm_nufft_params p10 = {10u, 8u, 0u, 0u, 0u, 0u};
        CHECK(bm_cpu_nufft_type3_2d_c32(x, y, c, m, sx, sy, k, batch,
                                        BM_NUFFT_SIGN_POS, o1, &p1,
                                        NULL) == BM_OK,
              "t3 2d 1T");
        CHECK(bm_cpu_nufft_type3_2d_c32(x, y, c, m, sx, sy, k, batch,
                                        BM_NUFFT_SIGN_POS, o10, &p10,
                                        NULL) == BM_OK,
              "t3 2d 10T");
        CHECK(rel_l2_c32(o1, o10, (size_t)batch * k) < 1e-6, "t3 2d 1T==10T");
        for (uint32_t b = 0u; b < batch; b++) {
            ref_type3_2d(x, y, c + 2u * (size_t)b * m, m, sx, sy, k, 1, ref);
            double err = rel_l2_c32_vs_f64(o1 + 2u * (size_t)b * k, ref, k);
            CHECK(err < 2e-6, "t3 2d b=%u err=%.3e", b, err);
        }

        // Extreme scaling 1e-18f and 1e18f
        float *c_sc = (float *)xmalloc((size_t)m * 2u * sizeof(float));
        float *o_sc = (float *)xmalloc((size_t)k * 2u * sizeof(float));
        const float scales[2] = {1e-18f, 1e18f};
        for (int si = 0; si < 2; si++) {
            float sc = scales[si];
            for (uint32_t i = 0u; i < m * 2u; i++) c_sc[i] = c[i] * sc;
            CHECK(bm_cpu_nufft_type3_2d_c32(x, y, c_sc, m, sx, sy, k, 1u,
                                            BM_NUFFT_SIGN_POS, o_sc, &p10,
                                            NULL) == BM_OK,
                  "t3 2d scale %.0e", sc);
            for (uint32_t i = 0u; i < k * 2u; i++) o_sc[i] /= sc;
            CHECK(rel_l2_c32(o_sc, o1, k) < 1e-6, "t3 2d scale %.0e parity",
                  sc);
        }
        free(c_sc);
        free(o_sc);
        free(x);
        free(y);
        free(sx);
        free(sy);
        free(c);
        free(o1);
        free(o10);
        free(ref);
    }
}

// ---------------------------------------------------------------------------
// 4. CPU Chirp-Z / Bluestein Zoom FFT: Prime Lengths, Zoom, Spirals, DFT
// ---------------------------------------------------------------------------

static void test_cpu_czt(void)
{
    uint64_t rng = 0x16300303ull;
    const double pi = 3.14159265358979323846;

    // 4A. Prime lengths 127 & 997: exact prime-length DFT collapse + zoom + spiral
    const uint32_t primes[2] = {127u, 997u};
    for (int pi_idx = 0; pi_idx < 2; pi_idx++) {
        uint32_t n = primes[pi_idx];
        float *x = (float *)xmalloc((size_t)n * 2u * sizeof(float));
        float *y = (float *)xmalloc((size_t)n * 2u * sizeof(float));
        double *ref = (double *)xmalloc((size_t)n * 2u * sizeof(double));
        for (uint32_t i = 0u; i < n * 2u; i++) x[i] = rng_f(&rng, -1.0, 1.0);

        // Exact prime-length DFT collapse: A = 1, W = exp(-2*pi*i / N), M = N
        float wr = (float)cos(-2.0 * pi / (double)n);
        float wi = (float)sin(-2.0 * pi / (double)n);
        bm_nufft_params prm = {4u, 8u, 0u, 0u, 0u, 0u};
        CHECK(bm_cpu_nufft_czt_c32(x, n, n, 1u, 1.0f, 0.0f, wr, wi, y, &prm,
                                   NULL) == BM_OK,
              "czt prime DFT n=%u", n);
        ref_czt(x, n, n, 1.0, 0.0, (double)wr, (double)wi, ref);
        double err = rel_l2_c32_vs_f64(y, ref, n);
        CHECK(err < 1e-6, "czt prime DFT n=%u err=%.3e", n, err);

        // Zoom sub-band: A = exp(i * 0.7), W = exp(-i * 0.3 / M), M = 191
        uint32_t m_out = 191u;
        float *yz = (float *)xmalloc((size_t)m_out * 2u * sizeof(float));
        double *refz = (double *)xmalloc((size_t)m_out * 2u * sizeof(double));
        float ar = (float)cos(0.7), ai = (float)sin(0.7);
        float wzr = (float)cos(-0.3 / (double)m_out);
        float wzi = (float)sin(-0.3 / (double)m_out);
        CHECK(bm_cpu_nufft_czt_c32(x, n, m_out, 1u, ar, ai, wzr, wzi, yz, &prm,
                                   NULL) == BM_OK,
              "czt zoom n=%u", n);
        ref_czt(x, n, m_out, (double)ar, (double)ai, (double)wzr, (double)wzi,
                refz);
        double errz = rel_l2_c32_vs_f64(yz, refz, m_out);
        CHECK(errz < 2e-6, "czt zoom n=%u err=%.3e", n, errz);

        // Complex spiral contour (|A| != 1, |W| != 1)
        if (n == 127u) {
            float sar = (float)(0.992 * cos(0.4));
            float sai = (float)(0.992 * sin(0.4));
            float swr = (float)(1.0015 * cos(-0.05));
            float swi = (float)(1.0015 * sin(-0.05));
            CHECK(bm_cpu_nufft_czt_c32(x, n, 149u, 1u, sar, sai, swr, swi, yz,
                                       &prm, NULL) == BM_OK,
                  "czt spiral n=127");
            ref_czt(x, n, 149u, (double)sar, (double)sai, (double)swr,
                    (double)swi, refz);
            double errs = rel_l2_c32_vs_f64(yz, refz, 149u);
            CHECK(errs < 1e-5, "czt spiral n=127 err=%.3e", errs);
        }

        free(yz);
        free(refz);
        free(x);
        free(y);
        free(ref);
    }

    // 4B. Large prime length N = 4099 (L = 16384 > 4096), batched, spot-check
    //     direct O(N) evaluations + 1T==10T + extreme scaling 1e-18f / 1e18f.
    {
        const uint32_t n = 4099u, batch = 4u;
        float *x = (float *)xmalloc((size_t)batch * n * 2u * sizeof(float));
        float *y1 = (float *)xmalloc((size_t)batch * n * 2u * sizeof(float));
        float *y10 = (float *)xmalloc((size_t)batch * n * 2u * sizeof(float));
        for (size_t i = 0u; i < (size_t)batch * n * 2u; i++)
            x[i] = rng_f(&rng, -1.0, 1.0);
        float wr = (float)cos(-2.0 * pi / (double)n);
        float wi = (float)sin(-2.0 * pi / (double)n);
        bm_nufft_params p1 = {1u, 8u, 0u, 0u, 0u, 0u};
        bm_nufft_params p10 = {10u, 8u, 0u, 0u, 0u, 0u};
        CHECK(bm_cpu_nufft_czt_c32(x, n, n, batch, 1.0f, 0.0f, wr, wi, y1, &p1,
                                   NULL) == BM_OK,
              "czt 4099 1T");
        CHECK(bm_cpu_nufft_czt_c32(x, n, n, batch, 1.0f, 0.0f, wr, wi, y10,
                                   &p10, NULL) == BM_OK,
              "czt 4099 10T");
        CHECK(rel_l2_c32(y1, y10, (size_t)batch * n) < 1e-6,
              "czt 4099 1T==10T");
        // Spot-check 24 frequencies per batch against pure-double direct formula
        double err2 = 0.0, ref2 = 0.0;
        for (uint32_t b = 0u; b < batch; b++) {
            for (uint32_t si = 0u; si < 24u; si++) {
                uint32_t k = (si * 173u + b * 37u) % n;
                double rr = 0.0, ri = 0.0;
                ref_czt_point(x + 2u * (size_t)b * n, n, 1.0, 0.0, (double)wr,
                              (double)wi, k, &rr, &ri);
                size_t idx = (size_t)b * n + k;
                double dr = (double)y10[2u * idx] - rr;
                double di = (double)y10[2u * idx + 1u] - ri;
                err2 += dr * dr + di * di;
                ref2 += rr * rr + ri * ri;
            }
        }
        double e4099 = sqrt(err2 / ref2);
        CHECK(e4099 < 1.5e-6, "czt 4099 spot err=%.3e", e4099);

        // Extreme scale 1e-18f / 1e18f
        float *xsc = (float *)xmalloc((size_t)n * 2u * sizeof(float));
        float *ysc = (float *)xmalloc((size_t)n * 2u * sizeof(float));
        const float scales[2] = {1e-18f, 1e18f};
        for (int si = 0; si < 2; si++) {
            float sc = scales[si];
            for (uint32_t i = 0u; i < n * 2u; i++) xsc[i] = x[i] * sc;
            CHECK(bm_cpu_nufft_czt_c32(xsc, n, n, 1u, 1.0f, 0.0f, wr, wi, ysc,
                                       &p10, NULL) == BM_OK,
                  "czt scale %.0e", sc);
            for (uint32_t i = 0u; i < n * 2u; i++) ysc[i] /= sc;
            CHECK(rel_l2_c32(ysc, y1, n) < 1e-6, "czt scale %.0e parity", sc);
        }
        free(xsc);
        free(ysc);
        free(x);
        free(y1);
        free(y10);
    }
}

// ---------------------------------------------------------------------------
// 5. CPU Pipe-Menon & Toeplitz CG-NUFFT 2D Inverse Reconstruction
// ---------------------------------------------------------------------------

static void test_cpu_recon_2d(void)
{
    uint64_t rng = 0x16300404ull;
    const double pi = 3.14159265358979323846;

    // 5A. Exact Dense O(N^2 M) Normal Equations & Dense Cholesky Parity on 16x16
    for (int fft_ord = 0; fft_ord < 2; fft_ord++) {
        const uint32_t nx = 16u, ny = 16u, n = nx * ny, m = 640u;
        const float lambda = 2e-2f;
        float *x = (float *)xmalloc((size_t)m * sizeof(float));
        float *y = (float *)xmalloc((size_t)m * sizeof(float));
        float *w = (float *)xmalloc((size_t)m * sizeof(float));
        float *y_meas = (float *)xmalloc((size_t)m * 2u * sizeof(float));
        float *x_got = (float *)xmalloc((size_t)n * 2u * sizeof(float));
        float *w_out = (float *)xmalloc((size_t)m * sizeof(float));

        for (uint32_t j = 0u; j < m; j++) {
            x[j] = rng_f(&rng, -pi, pi);
            y[j] = rng_f(&rng, -pi, pi);
            w[j] = rng_f(&rng, 0.25, 2.0);
            y_meas[2u * j] = rng_f(&rng, -1.0, 1.0);
            y_meas[2u * j + 1u] = rng_f(&rng, -1.0, 1.0);
        }

        bm_nufft_recon_params rp = {4u,
                                    8u,
                                    fft_ord ? BM_NUFFT_FLAG_FFT_ORDER : 0u,
                                    0u,
                                    200u,
                                    lambda,
                                    1e-7f,
                                    0u};
        bm_nufft_info info;
        CHECK(bm_cpu_nufft_recon_2d_c32(x, y, y_meas, w, m, nx, ny, 1u,
                                        BM_NUFFT_SIGN_NEG, x_got, w_out, &rp,
                                        &info) == BM_OK,
              "recon dense 16x16 fft_ord=%d", fft_ord);
        CHECK(rel_l2_f32(w_out, w, m) == 0.0, "recon w_out copies w_in");

        // Assemble exact dense normal matrix G = A^H W A + lambda I and b = A^H W y
        // where A[j, p] = exp(-i (kx_p x_j + ky_p y_j)).
        double *G = (double *)xcalloc((size_t)n * n * 2u, sizeof(double));
        double *b = (double *)xcalloc((size_t)n * 2u, sizeof(double));
        double *x_ref = (double *)xcalloc((size_t)n * 2u, sizeof(double));
        int32_t *kxs = (int32_t *)xmalloc((size_t)n * sizeof(int32_t));
        int32_t *kys = (int32_t *)xmalloc((size_t)n * sizeof(int32_t));
        for (uint32_t iy = 0u; iy < ny; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                size_t p = (size_t)iy * nx + ix;
                kxs[p] = mode_k(ix, nx, (uint32_t)fft_ord);
                kys[p] = mode_k(iy, ny, (uint32_t)fft_ord);
            }
        }
        // Build A[j, p] row by row
        double *row_r = (double *)xmalloc((size_t)n * sizeof(double));
        double *row_i = (double *)xmalloc((size_t)n * sizeof(double));
        for (uint32_t j = 0u; j < m; j++) {
            double xj = (double)x[j], yj = (double)y[j], wj = (double)w[j];
            double yr = (double)y_meas[2u * j], yi = (double)y_meas[2u * j + 1u];
            for (uint32_t p = 0u; p < n; p++) {
                double ang = -((double)kxs[p] * xj + (double)kys[p] * yj);
                row_r[p] = cos(ang);
                row_i[p] = sin(ang);
                // conj(A[j, p]) * w_j * y_j
                b[2u * p] += wj * (row_r[p] * yr + row_i[p] * yi);
                b[2u * p + 1u] += wj * (row_r[p] * yi - row_i[p] * yr);
            }
            for (uint32_t p = 0u; p < n; p++) {
                double pr = wj * row_r[p], pi_ = wj * row_i[p];
                for (uint32_t q = 0u; q <= p; q++) {
                    // conj(A[j, p]) * A[j, q]
                    size_t idx = (size_t)p * n + q;
                    G[2u * idx] += pr * row_r[q] + pi_ * row_i[q];
                    G[2u * idx + 1u] += pr * row_i[q] - pi_ * row_r[q];
                }
            }
        }
        for (uint32_t p = 0u; p < n; p++) {
            G[2u * ((size_t)p * n + p)] += (double)lambda;
            for (uint32_t q = 0u; q < p; q++) {
                G[2u * ((size_t)q * n + p)] = G[2u * ((size_t)p * n + q)];
                G[2u * ((size_t)q * n + p) + 1u] =
                    -G[2u * ((size_t)p * n + q) + 1u];
            }
        }
        REQUIRE(ref_cholesky_solve_c64(G, b, n, x_ref) == 0,
                "cholesky solve 16x16");

        double err_chol = rel_l2_c32_vs_f64(x_got, x_ref, n);
        CHECK(err_chol < 1e-5, "recon 16x16 vs dense Cholesky fft_ord=%d err=%.3e",
              fft_ord, err_chol);

        // Also check direct dense Gram operator residual ||G x_got - b|| / ||b||
        double res2 = 0.0, b2 = 0.0;
        for (uint32_t p = 0u; p < n; p++) {
            double sr = 0.0, si = 0.0;
            for (uint32_t q = 0u; q < n; q++) {
                double gr = G[2u * ((size_t)p * n + q)];
                double gi = G[2u * ((size_t)p * n + q) + 1u];
                double xr = (double)x_got[2u * q];
                double xi = (double)x_got[2u * q + 1u];
                sr += gr * xr - gi * xi;
                si += gr * xi + gi * xr;
            }
            double dr = sr - b[2u * p], di = si - b[2u * p + 1u];
            res2 += dr * dr + di * di;
            b2 += b[2u * p] * b[2u * p] + b[2u * p + 1u] * b[2u * p + 1u];
        }
        double dense_res = sqrt(res2 / b2);
        CHECK(dense_res < 1e-5, "recon 16x16 dense Gram residual=%.3e",
              dense_res);

        free(row_r);
        free(row_i);
        free(kxs);
        free(kys);
        free(G);
        free(b);
        free(x_ref);
        free(x);
        free(y);
        free(w);
        free(y_meas);
        free(x_got);
        free(w_out);
    }

    // 5B. Golden-Angle Radial Spokes & Archimedean Spiral Phantom Recovery
    //     + Pipe-Menon density weights check + monotonic CG residual decay
    //     + extreme scale invariance + 1T==10T parity.
    for (int traj = 0; traj < 2; traj++) {
        const uint32_t nx = 64u, ny = 64u, n = nx * ny;
        const uint32_t m = (traj == 0) ? (128u * 128u) : (48u * 320u);
        float *x = (float *)xmalloc((size_t)m * sizeof(float));
        float *y = (float *)xmalloc((size_t)m * sizeof(float));
        float *phantom = (float *)xmalloc((size_t)n * 2u * sizeof(float));
        float *y_meas = (float *)xmalloc((size_t)m * 2u * sizeof(float));
        float *x_rec = (float *)xmalloc((size_t)n * 2u * sizeof(float));
        float *w_pm = (float *)xmalloc((size_t)m * sizeof(float));

        build_phantom_2d(nx, ny, phantom);
        if (traj == 0) build_radial_traj(128u, 128u, x, y);
        else build_spiral_traj(48u, 320u, x, y);

        bm_nufft_params fwdp = {4u, 8u, 0u, 0u, 0u, 0u};
        CHECK(bm_cpu_nufft_type2_2d_c32(x, y, phantom, m, nx, ny, 1u,
                                        BM_NUFFT_SIGN_NEG, y_meas, &fwdp,
                                        NULL) == BM_OK,
              "phantom fwd traj=%d", traj);

        // Monotonic CG residual & phantom-error decay across fixed iterations
        const uint32_t it_list[4] = {1u, 4u, 12u, 32u};
        double prev_res = INFINITY;
        double prev_err = INFINITY;
        for (int ii = 0; ii < 4; ii++) {
            bm_nufft_recon_params rp = {4u,
                                        8u,
                                        BM_NUFFT_FLAG_RECON_FIXED_ITERS,
                                        10u,
                                        it_list[ii],
                                        0.0f,
                                        0.0f,
                                        0u};
            bm_nufft_info info;
            CHECK(bm_cpu_nufft_recon_2d_c32(x, y, y_meas, NULL, m, nx, ny, 1u,
                                            BM_NUFFT_SIGN_NEG, x_rec, w_pm, &rp,
                                            &info) == BM_OK,
                  "phantom recon traj=%d it=%u", traj, it_list[ii]);
            CHECK(info.iters_used == it_list[ii], "iters_used=%u exp=%u",
                  info.iters_used, it_list[ii]);
            double err_it = rel_l2_c32(x_rec, phantom, n);
            CHECK(info.rel_residual <= prev_res * 1.01,
                  "monotonic decay traj=%d it=%u res=%.3e prev=%.3e", traj,
                  it_list[ii], info.rel_residual, prev_res);
            CHECK(err_it <= prev_err * 1.01,
                  "monotonic err traj=%d it=%u err=%.3e prev=%.3e", traj,
                  it_list[ii], err_it, prev_err);
            prev_res = info.rel_residual;
            prev_err = err_it;
        }
        double err_ph = rel_l2_c32(x_rec, phantom, n);
        CHECK(err_ph < 1e-3, "phantom recovery traj=%d rel_l2=%.3e", traj,
              err_ph);

        // Check Pipe-Menon density weights: all strictly positive; on radial
        // trajectory, outer k-space points have larger density weights than center!
        double sum_center = 0.0, sum_outer = 0.0;
        uint32_t cnt_c = 0u, cnt_o = 0u;
        for (uint32_t j = 0u; j < m; j++) {
            CHECK(isfinite(w_pm[j]) && w_pm[j] > 0.0f, "pm w[%u]=%.3e", j,
                  w_pm[j]);
            double r = hypot((double)x[j], (double)y[j]);
            if (r < 0.4) {
                sum_center += w_pm[j];
                cnt_c++;
            } else if (r > 2.2) {
                sum_outer += w_pm[j];
                cnt_o++;
            }
        }
        if (traj == 0 && cnt_c > 0u && cnt_o > 0u) {
            CHECK((sum_outer / cnt_o) > 2.0 * (sum_center / cnt_c),
                  "radial PM weights outer %.3e > 2x center %.3e",
                  sum_outer / cnt_o, sum_center / cnt_c);
        }

        // 1T == 10T parity & extreme scaling 1e-18f / 1e18f on radial trajectory
        if (traj == 0) {
            float *x1 = (float *)xmalloc((size_t)n * 2u * sizeof(float));
            float *x10 = (float *)xmalloc((size_t)n * 2u * sizeof(float));
            bm_nufft_recon_params rp1 = {1u, 8u, BM_NUFFT_FLAG_RECON_FIXED_ITERS,
                                         8u, 12u, 1e-4f, 0.0f, 0u};
            bm_nufft_recon_params rp10 = rp1;
            rp10.threads = 10u;
            CHECK(bm_cpu_nufft_recon_2d_c32(x, y, y_meas, w_pm, m, nx, ny, 1u,
                                            BM_NUFFT_SIGN_NEG, x1, NULL, &rp1,
                                            NULL) == BM_OK,
                  "recon 1T");
            CHECK(bm_cpu_nufft_recon_2d_c32(x, y, y_meas, w_pm, m, nx, ny, 1u,
                                            BM_NUFFT_SIGN_NEG, x10, NULL, &rp10,
                                            NULL) == BM_OK,
                  "recon 10T");
            CHECK(rel_l2_c32(x1, x10, n) < 1e-5, "recon 1T==10T");

            float *y_sc = (float *)xmalloc((size_t)m * 2u * sizeof(float));
            const float scales[2] = {1e-18f, 1e18f};
            for (int si = 0; si < 2; si++) {
                float sc = scales[si];
                for (uint32_t i = 0u; i < m * 2u; i++) y_sc[i] = y_meas[i] * sc;
                CHECK(bm_cpu_nufft_recon_2d_c32(x, y, y_sc, w_pm, m, nx, ny, 1u,
                                                BM_NUFFT_SIGN_NEG, x10, NULL,
                                                &rp10, NULL) == BM_OK,
                      "recon scale %.0e", sc);
                for (uint32_t i = 0u; i < n * 2u; i++) x10[i] /= sc;
                CHECK(rel_l2_c32(x10, x1, n) < 1e-5, "recon scale %.0e parity",
                      sc);
            }
            free(y_sc);
            free(x1);
            free(x10);
        }

        free(x);
        free(y);
        free(phantom);
        free(y_meas);
        free(x_rec);
        free(w_pm);
    }
}

// ---------------------------------------------------------------------------
// 6. 4-Thread CPU TSan & TLS Destructor Stress
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    uint64_t rng = 0x1639000ull + (uint64_t)a->tid * 7919ull;
    const double pi = 3.14159265358979323846;
    bm_nufft_params prm = {2u, 6u, 0u, 0u, 0u, 0u};
    bm_nufft_recon_params rprm = {2u, 6u, 0u, 4u, 8u, 1e-2f, 1e-5f, 0u};

    const uint32_t m = 256u;
    float x[256], y[256], z[256], s[128], sy[128];
    float c[512], f1d[128], f2d[2048], f3d[1024], out_c[512], out_t3[256];
    float x_rec[512];
    for (int it = 0; it < 4; it++) {
        for (uint32_t j = 0u; j < m; j++) {
            x[j] = rng_f(&rng, -pi, pi);
            y[j] = rng_f(&rng, -pi, pi);
            z[j] = rng_f(&rng, -pi, pi);
            c[2u * j] = rng_f(&rng, -1.0, 1.0);
            c[2u * j + 1u] = rng_f(&rng, -1.0, 1.0);
        }
        for (uint32_t k = 0u; k < 128u; k++) {
            s[k] = rng_f(&rng, -4.0, 4.0);
            sy[k] = rng_f(&rng, -4.0, 4.0);
        }
        if (bm_cpu_nufft_type1_1d_c32(x, c, m, 64u, 1u, BM_NUFFT_SIGN_POS, f1d,
                                      &prm, NULL) != BM_OK) a->fails++;
        if (bm_cpu_nufft_type2_1d_c32(x, f1d, m, 64u, 1u, BM_NUFFT_SIGN_NEG,
                                      out_c, &prm, NULL) != BM_OK) a->fails++;
        if (bm_cpu_nufft_type1_2d_c32(x, y, c, m, 32u, 32u, 1u,
                                      BM_NUFFT_SIGN_POS, f2d, &prm,
                                      NULL) != BM_OK) a->fails++;
        if (bm_cpu_nufft_type2_2d_c32(x, y, f2d, m, 32u, 32u, 1u,
                                      BM_NUFFT_SIGN_NEG, out_c, &prm,
                                      NULL) != BM_OK) a->fails++;
        if (bm_cpu_nufft_type1_3d_c32(x, y, z, c, m, 8u, 8u, 8u, 1u,
                                      BM_NUFFT_SIGN_POS, f3d, &prm,
                                      NULL) != BM_OK) a->fails++;
        if (bm_cpu_nufft_type2_3d_c32(x, y, z, f3d, m, 8u, 8u, 8u, 1u,
                                      BM_NUFFT_SIGN_NEG, out_c, &prm,
                                      NULL) != BM_OK) a->fails++;
        if (bm_cpu_nufft_type3_1d_c32(x, c, m, s, 128u, 1u, BM_NUFFT_SIGN_POS,
                                      out_t3, &prm, NULL) != BM_OK) a->fails++;
        if (bm_cpu_nufft_type3_2d_c32(x, y, c, m, s, sy, 128u, 1u,
                                      BM_NUFFT_SIGN_POS, out_t3, &prm,
                                      NULL) != BM_OK) a->fails++;
        if (bm_cpu_nufft_czt_c32(c, 127u, 127u, 1u, 1.0f, 0.0f,
                                 (float)cos(-2.0 * pi / 127.0),
                                 (float)sin(-2.0 * pi / 127.0), out_c, &prm,
                                 NULL) != BM_OK) a->fails++;
        if (bm_cpu_nufft_recon_2d_c32(x, y, c, NULL, m, 16u, 16u, 1u,
                                      BM_NUFFT_SIGN_NEG, x_rec, NULL, &rprm,
                                      NULL) != BM_OK) a->fails++;
    }
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan thread %u fails=%d", i,
              args[i].fails);
    }
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU, AUTO, HETERO, Private Matrix, Single-CB _encode, & TSan
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 0u ? bytes : 64u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_shared_copy(id<MTLDevice> dev, const void *src,
                                    size_t bytes)
{
    id<MTLBuffer> b = mk_shared(dev, bytes);
    if (src != NULL && bytes > 0u) memcpy(b.contents, src, bytes);
    return b;
}

static id<MTLBuffer> mk_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                const void *src, size_t bytes)
{
    size_t len = bytes > 0u ? bytes : 64u;
    id<MTLBuffer> priv = [dev newBufferWithLength:len
                                          options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> stg = [dev newBufferWithBytes:src
                                             length:bytes
                                            options:MTLResourceStorageModeShared];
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
    id<MTLBuffer> stg = [dev newBufferWithLength:bytes
                                         options:MTLResourceStorageModeShared];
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

static bm_nufft_buf mb(id<MTLBuffer> b, size_t off)
{
    bm_nufft_buf r = {(__bridge void *)b, off};
    return r;
}

static bm_nufft_buf mb_null(void)
{
    bm_nufft_buf r = {NULL, 0u};
    return r;
}

static void test_hw_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_nufft *engs[4] = {NULL, NULL, NULL, NULL};
    const bm_nufft_mode modes[4] = {BM_NUFFT_CPU, BM_NUFFT_GPU, BM_NUFFT_AUTO,
                                    BM_NUFFT_HETERO};
    const char *enames[4] = {"CPU", "GPU", "AUTO", "HETERO"};
    char msg[256] = "";
    for (int i = 0; i < 4; i++) {
        REQUIRE(bm_gpu_nufft_create((__bridge void *)dev, (__bridge void *)q,
                                    modes[i], &engs[i], msg,
                                    sizeof msg) == BM_OK,
                "create %s: %s", enames[i], msg);
    }

    // Validate set_split error handling
    CHECK(bm_gpu_nufft_set_split(engs[3], NAN) == BM_ERR_NONFINITE,
          "set_split NaN");
    CHECK(bm_gpu_nufft_set_split(engs[3], INFINITY) == BM_ERR_NONFINITE,
          "set_split Inf");
    CHECK(bm_gpu_nufft_set_split(engs[3], -0.1f) == BM_ERR_RANGE,
          "set_split <0");
    CHECK(bm_gpu_nufft_set_split(engs[3], 1.0f) == BM_ERR_RANGE,
          "set_split ==1");
    CHECK(bm_gpu_nufft_set_split(engs[3], 0.5f) == BM_OK, "set_split 0.5");
    CHECK(bm_gpu_nufft_set_split(engs[3], 0.0f) == BM_OK, "set_split 0.0");

    uint64_t rng = 0x163A0001ull;
    const double pi = 3.14159265358979323846;

    // 1. Type-1 & Type-2 1D: small (nf<=4096) AND large Bailey (nx=4096 -> nf=8192 > 4096)
    const uint32_t shapes1d[][3] = {{257u, 2048u, 4u}, {4096u, 8192u, 2u}};
    for (size_t si = 0u; si < 2u; si++) {
        uint32_t nx = shapes1d[si][0], m = shapes1d[si][1], b = shapes1d[si][2];
        id<MTLBuffer> bx = mk_shared(dev, (size_t)b * m * 4u);
        id<MTLBuffer> bc = mk_shared(dev, (size_t)b * m * 8u);
        id<MTLBuffer> bf = mk_shared(dev, (size_t)b * nx * 8u);
        id<MTLBuffer> bo_f = mk_shared(dev, (size_t)b * nx * 8u);
        id<MTLBuffer> bo_c = mk_shared(dev, (size_t)b * m * 8u);
        float *px = (float *)bx.contents;
        float *pc = (float *)bc.contents;
        float *pf = (float *)bf.contents;
        for (size_t i = 0u; i < (size_t)b * m; i++) {
            px[i] = rng_f(&rng, -pi, pi);
            pc[2u * i] = rng_f(&rng, -1.0, 1.0);
            pc[2u * i + 1u] = rng_f(&rng, -1.0, 1.0);
        }
        for (size_t i = 0u; i < (size_t)b * nx * 2u; i++)
            pf[i] = rng_f(&rng, -1.0, 1.0);

        float *cpu_f = (float *)xmalloc((size_t)b * nx * 8u);
        float *cpu_c = (float *)xmalloc((size_t)b * m * 8u);
        bm_nufft_params prm = {0u, 8u,
                               si == 0u ? BM_NUFFT_FLAG_PER_BATCH_COORDS
                                        : BM_NUFFT_FLAG_FFT_ORDER,
                               0u, 0u, 0u};
        CHECK(bm_cpu_nufft_type1_1d_c32(px, pc, m, nx, b, BM_NUFFT_SIGN_POS,
                                        cpu_f, &prm, NULL) == BM_OK,
              "hw 1d cpu t1 si=%zu", si);
        CHECK(bm_cpu_nufft_type2_1d_c32(px, pf, m, nx, b, BM_NUFFT_SIGN_NEG,
                                        cpu_c, &prm, NULL) == BM_OK,
              "hw 1d cpu t2 si=%zu", si);
        for (int ei = 0; ei < 4; ei++) {
            bm_nufft_info info;
            memset(bo_f.contents, 0, (size_t)b * nx * 8u);
            CHECK(bm_gpu_nufft_type1_1d_c32(engs[ei], mb(bx, 0u), mb(bc, 0u), m,
                                            nx, b, BM_NUFFT_SIGN_POS,
                                            mb(bo_f, 0u), &prm, &info) == BM_OK,
                  "hw 1d t1 %s si=%zu", enames[ei], si);
            double e1 = rel_l2_c32((const float *)bo_f.contents, cpu_f,
                                   (size_t)b * nx);
            CHECK(e1 < 1e-5, "hw 1d t1 %s si=%zu err=%.3e", enames[ei], si, e1);

            memset(bo_c.contents, 0, (size_t)b * m * 8u);
            CHECK(bm_gpu_nufft_type2_1d_c32(engs[ei], mb(bx, 0u), mb(bf, 0u), m,
                                            nx, b, BM_NUFFT_SIGN_NEG,
                                            mb(bo_c, 0u), &prm, &info) == BM_OK,
                  "hw 1d t2 %s si=%zu", enames[ei], si);
            double e2 = rel_l2_c32((const float *)bo_c.contents, cpu_c,
                                   (size_t)b * m);
            CHECK(e2 < 1e-5, "hw 1d t2 %s si=%zu err=%.3e", enames[ei], si, e2);
        }
        free(cpu_f);
        free(cpu_c);
    }

    // 2. Type-1 & Type-2 2D (including B==1 large M Type-2 and B=4 batched)
    const uint32_t shapes2d[][4] = {{64u, 48u, 16384u, 4u},
                                    {128u, 128u, 32768u, 1u}};
    for (size_t si = 0u; si < 2u; si++) {
        uint32_t nx = shapes2d[si][0], ny = shapes2d[si][1];
        uint32_t m = shapes2d[si][2], b = shapes2d[si][3];
        size_t ng = (size_t)nx * ny;
        id<MTLBuffer> bx = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> by = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> bc = mk_shared(dev, (size_t)b * m * 8u);
        id<MTLBuffer> bf = mk_shared(dev, (size_t)b * ng * 8u);
        id<MTLBuffer> bo_f = mk_shared(dev, (size_t)b * ng * 8u);
        id<MTLBuffer> bo_c = mk_shared(dev, (size_t)b * m * 8u);
        float *px = (float *)bx.contents, *py = (float *)by.contents;
        float *pc = (float *)bc.contents, *pf = (float *)bf.contents;
        for (uint32_t j = 0u; j < m; j++) {
            px[j] = (j < 200u) ? rng_f(&rng, -0.05, 0.05) : rng_f(&rng, -pi, pi);
            py[j] = (j < 200u) ? rng_f(&rng, -0.05, 0.05) : rng_f(&rng, -pi, pi);
        }
        for (size_t i = 0u; i < (size_t)b * m * 2u; i++)
            pc[i] = rng_f(&rng, -1.0, 1.0);
        for (size_t i = 0u; i < (size_t)b * ng * 2u; i++)
            pf[i] = rng_f(&rng, -1.0, 1.0);

        float *cpu_f = (float *)xmalloc((size_t)b * ng * 8u);
        float *cpu_c = (float *)xmalloc((size_t)b * m * 8u);
        bm_nufft_params prm = {0u, 8u, si ? BM_NUFFT_FLAG_FFT_ORDER : 0u, 0u,
                               0u, 0u};
        CHECK(bm_cpu_nufft_type1_2d_c32(px, py, pc, m, nx, ny, b,
                                        BM_NUFFT_SIGN_POS, cpu_f, &prm,
                                        NULL) == BM_OK,
              "hw 2d cpu t1 si=%zu", si);
        CHECK(bm_cpu_nufft_type2_2d_c32(px, py, pf, m, nx, ny, b,
                                        BM_NUFFT_SIGN_NEG, cpu_c, &prm,
                                        NULL) == BM_OK,
              "hw 2d cpu t2 si=%zu", si);
        for (int ei = 0; ei < 4; ei++) {
            memset(bo_f.contents, 0, (size_t)b * ng * 8u);
            CHECK(bm_gpu_nufft_type1_2d_c32(engs[ei], mb(bx, 0u), mb(by, 0u),
                                            mb(bc, 0u), m, nx, ny, b,
                                            BM_NUFFT_SIGN_POS, mb(bo_f, 0u),
                                            &prm, NULL) == BM_OK,
                  "hw 2d t1 %s si=%zu", enames[ei], si);
            double e1 =
                rel_l2_c32((const float *)bo_f.contents, cpu_f, (size_t)b * ng);
            CHECK(e1 < 1e-5, "hw 2d t1 %s si=%zu err=%.3e", enames[ei], si, e1);

            memset(bo_c.contents, 0, (size_t)b * m * 8u);
            CHECK(bm_gpu_nufft_type2_2d_c32(engs[ei], mb(bx, 0u), mb(by, 0u),
                                            mb(bf, 0u), m, nx, ny, b,
                                            BM_NUFFT_SIGN_NEG, mb(bo_c, 0u),
                                            &prm, NULL) == BM_OK,
                  "hw 2d t2 %s si=%zu", enames[ei], si);
            double e2 =
                rel_l2_c32((const float *)bo_c.contents, cpu_c, (size_t)b * m);
            CHECK(e2 < 1e-5, "hw 2d t2 %s si=%zu err=%.3e", enames[ei], si, e2);
        }
        free(cpu_f);
        free(cpu_c);
    }

    // 3. Type-1 & Type-2 3D: small (16^3, direct tiled) AND large (64^3 -> 128^3
    //    fine grid = 16 MiB > 8 MiB, exercising bin-sorted 3D spread & gather!)
    const uint32_t shapes3d[][3] = {{16u, 8192u, 2u}, {64u, 32768u, 1u}};
    for (size_t si = 0u; si < 2u; si++) {
        uint32_t n = shapes3d[si][0], m = shapes3d[si][1], b = shapes3d[si][2];
        size_t ng = (size_t)n * n * n;
        id<MTLBuffer> bx = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> by = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> bz = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> bc = mk_shared(dev, (size_t)b * m * 8u);
        id<MTLBuffer> bf = mk_shared(dev, (size_t)b * ng * 8u);
        id<MTLBuffer> bo_f = mk_shared(dev, (size_t)b * ng * 8u);
        id<MTLBuffer> bo_c = mk_shared(dev, (size_t)b * m * 8u);
        float *px = (float *)bx.contents, *py = (float *)by.contents,
              *pz = (float *)bz.contents;
        float *pc = (float *)bc.contents, *pf = (float *)bf.contents;
        for (uint32_t j = 0u; j < m; j++) {
            px[j] = rng_f(&rng, -pi, pi);
            py[j] = rng_f(&rng, -pi, pi);
            pz[j] = rng_f(&rng, -pi, pi);
        }
        for (size_t i = 0u; i < (size_t)b * m * 2u; i++)
            pc[i] = rng_f(&rng, -1.0, 1.0);
        for (size_t i = 0u; i < (size_t)b * ng * 2u; i++)
            pf[i] = rng_f(&rng, -1.0, 1.0);

        float *cpu_f = (float *)xmalloc((size_t)b * ng * 8u);
        float *cpu_c = (float *)xmalloc((size_t)b * m * 8u);
        bm_nufft_params prm = {0u, 8u, 0u, 0u, 0u, 0u};
        CHECK(bm_cpu_nufft_type1_3d_c32(px, py, pz, pc, m, n, n, n, b,
                                        BM_NUFFT_SIGN_POS, cpu_f, &prm,
                                        NULL) == BM_OK,
              "hw 3d cpu t1 si=%zu", si);
        CHECK(bm_cpu_nufft_type2_3d_c32(px, py, pz, pf, m, n, n, n, b,
                                        BM_NUFFT_SIGN_NEG, cpu_c, &prm,
                                        NULL) == BM_OK,
              "hw 3d cpu t2 si=%zu", si);
        for (int ei = 0; ei < 4; ei++) {
            memset(bo_f.contents, 0, (size_t)b * ng * 8u);
            CHECK(bm_gpu_nufft_type1_3d_c32(engs[ei], mb(bx, 0u), mb(by, 0u),
                                            mb(bz, 0u), mb(bc, 0u), m, n, n, n,
                                            b, BM_NUFFT_SIGN_POS, mb(bo_f, 0u),
                                            &prm, NULL) == BM_OK,
                  "hw 3d t1 %s si=%zu", enames[ei], si);
            double e1 =
                rel_l2_c32((const float *)bo_f.contents, cpu_f, (size_t)b * ng);
            CHECK(e1 < 1e-5, "hw 3d t1 %s si=%zu err=%.3e", enames[ei], si, e1);

            memset(bo_c.contents, 0, (size_t)b * m * 8u);
            CHECK(bm_gpu_nufft_type2_3d_c32(engs[ei], mb(bx, 0u), mb(by, 0u),
                                            mb(bz, 0u), mb(bf, 0u), m, n, n, n,
                                            b, BM_NUFFT_SIGN_NEG, mb(bo_c, 0u),
                                            &prm, NULL) == BM_OK,
                  "hw 3d t2 %s si=%zu", enames[ei], si);
            double e2 =
                rel_l2_c32((const float *)bo_c.contents, cpu_c, (size_t)b * m);
            CHECK(e2 < 1e-5, "hw 3d t2 %s si=%zu err=%.3e", enames[ei], si, e2);
        }
        free(cpu_f);
        free(cpu_c);
    }
    // 3B. 3D Type-1 N=128 (nf=256, n_bins=262144 > 65536 -> 3-level Blelloch scan)
    {
        const uint32_t n = 128u, m = 4096u;
        const size_t ng = (size_t)n * n * n;
        id<MTLBuffer> bx = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> by = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> bz = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> bc = mk_shared(dev, (size_t)m * 8u);
        id<MTLBuffer> bo_f = mk_shared(dev, ng * 8u);
        for (uint32_t j = 0u; j < m; j++) {
            ((float *)bx.contents)[j] = rng_f(&rng, -pi, pi);
            ((float *)by.contents)[j] = rng_f(&rng, -pi, pi);
            ((float *)bz.contents)[j] = rng_f(&rng, -pi, pi);
            ((float *)bc.contents)[2u * j] = rng_f(&rng, -1.0, 1.0);
            ((float *)bc.contents)[2u * j + 1u] = rng_f(&rng, -1.0, 1.0);
        }
        float *cpu_f = (float *)xmalloc(ng * 8u);
        bm_nufft_params prm = {0u, 8u, 0u, 0u, 0u, 0u};
        CHECK(bm_cpu_nufft_type1_3d_c32((const float *)bx.contents,
                                        (const float *)by.contents,
                                        (const float *)bz.contents,
                                        (const float *)bc.contents, m, n, n, n,
                                        1u, BM_NUFFT_SIGN_POS, cpu_f, &prm,
                                        NULL) == BM_OK,
              "hw 3d128 cpu");
        memset(bo_f.contents, 0, ng * 8u);
        CHECK(bm_gpu_nufft_type1_3d_c32(engs[1], mb(bx, 0u), mb(by, 0u),
                                        mb(bz, 0u), mb(bc, 0u), m, n, n, n, 1u,
                                        BM_NUFFT_SIGN_POS, mb(bo_f, 0u), &prm,
                                        NULL) == BM_OK,
              "hw 3d128 gpu");
        double e128 = rel_l2_c32((const float *)bo_f.contents, cpu_f, ng);
        CHECK(e128 < 1e-5, "hw 3d128 gpu parity err=%.3e", e128);
        free(cpu_f);
    }

    // 4. Type-3 1D & 2D (non-centered asymmetric domains, both nf <= 4096 & nf = 8192)
    {
        const uint32_t m = 2048u, k = 1536u, b = 3u;
        id<MTLBuffer> bx = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> by = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> bsx = mk_shared(dev, (size_t)k * 4u);
        id<MTLBuffer> bsy = mk_shared(dev, (size_t)k * 4u);
        id<MTLBuffer> bc = mk_shared(dev, (size_t)b * m * 8u);
        id<MTLBuffer> bo = mk_shared(dev, (size_t)b * k * 8u);
        float *px = (float *)bx.contents, *py = (float *)by.contents;
        float *psx = (float *)bsx.contents, *psy = (float *)bsy.contents;
        float *pc = (float *)bc.contents;
        for (uint32_t j = 0u; j < m; j++) {
            px[j] = rng_f(&rng, -6.0, 10.0);
            py[j] = rng_f(&rng, -9.0, 1.0);
        }
        for (uint32_t i = 0u; i < k; i++) {
            psx[i] = rng_f(&rng, -4.0, 12.0);
            psy[i] = rng_f(&rng, 2.0, 10.0);
        }
        for (size_t i = 0u; i < (size_t)b * m * 2u; i++)
            pc[i] = rng_f(&rng, -1.0, 1.0);

        float *cpu_1d = (float *)xmalloc((size_t)b * k * 8u);
        float *cpu_2d = (float *)xmalloc((size_t)b * k * 8u);
        bm_nufft_params prm1 = {0u, 8u, 0u, 8192u, 0u, 0u}; // Bailey 1D path!
        bm_nufft_params prm2 = {0u, 8u, 0u, 0u, 0u, 0u};
        CHECK(bm_cpu_nufft_type3_1d_c32(px, pc, m, psx, k, b, BM_NUFFT_SIGN_POS,
                                        cpu_1d, &prm1, NULL) == BM_OK,
              "hw t3 1d cpu");
        CHECK(bm_cpu_nufft_type3_2d_c32(px, py, pc, m, psx, psy, k, b,
                                        BM_NUFFT_SIGN_NEG, cpu_2d, &prm2,
                                        NULL) == BM_OK,
              "hw t3 2d cpu");
        for (int ei = 0; ei < 4; ei++) {
            memset(bo.contents, 0, (size_t)b * k * 8u);
            CHECK(bm_gpu_nufft_type3_1d_c32(engs[ei], mb(bx, 0u), mb(bc, 0u), m,
                                            mb(bsx, 0u), k, b,
                                            BM_NUFFT_SIGN_POS, mb(bo, 0u),
                                            &prm1, NULL) == BM_OK,
                  "hw t3 1d %s", enames[ei]);
            double e1 =
                rel_l2_c32((const float *)bo.contents, cpu_1d, (size_t)b * k);
            CHECK(e1 < 1e-5, "hw t3 1d %s err=%.3e", enames[ei], e1);

            memset(bo.contents, 0, (size_t)b * k * 8u);
            CHECK(bm_gpu_nufft_type3_2d_c32(engs[ei], mb(bx, 0u), mb(by, 0u),
                                            mb(bc, 0u), m, mb(bsx, 0u),
                                            mb(bsy, 0u), k, b,
                                            BM_NUFFT_SIGN_NEG, mb(bo, 0u),
                                            &prm2, NULL) == BM_OK,
                  "hw t3 2d %s", enames[ei]);
            double e2 =
                rel_l2_c32((const float *)bo.contents, cpu_2d, (size_t)b * k);
            CHECK(e2 < 1e-5, "hw t3 2d %s err=%.3e", enames[ei], e2);
        }
        free(cpu_1d);
        free(cpu_2d);
    }

    // 5. CZT: 1-pass TG-SRAM (L=2048) AND Bailey fused middle-pass (L=16384)
    const uint32_t czt_shapes[][3] = {
        {997u, 701u, 8u}, {4099u, 4099u, 4u}, {65537u, 65537u, 1u}};
    for (size_t si = 0u; si < 3u; si++) {
        uint32_t ni = czt_shapes[si][0], no = czt_shapes[si][1],
                 b = czt_shapes[si][2];
        id<MTLBuffer> bx = mk_shared(dev, (size_t)b * ni * 8u);
        id<MTLBuffer> bo = mk_shared(dev, (size_t)b * no * 8u);
        float *px = (float *)bx.contents;
        for (size_t i = 0u; i < (size_t)b * ni * 2u; i++)
            px[i] = rng_f(&rng, -1.0, 1.0);
        float ar = (si == 0u) ? (float)cos(0.4) : 1.0f;
        float ai = (si == 0u) ? (float)sin(0.4) : 0.0f;
        float wr = (float)cos(-2.0 * pi / (double)ni);
        float wi = (float)sin(-2.0 * pi / (double)ni);
        float *cpu_y = (float *)xmalloc((size_t)b * no * 8u);
        CHECK(bm_cpu_nufft_czt_c32(px, ni, no, b, ar, ai, wr, wi, cpu_y, NULL,
                                    NULL) == BM_OK,
              "hw czt cpu si=%zu", si);
        for (int ei = 0; ei < 4; ei++) {
            memset(bo.contents, 0, (size_t)b * no * 8u);
            CHECK(bm_gpu_nufft_czt_c32(engs[ei], mb(bx, 0u), ni, no, b, ar, ai,
                                       wr, wi, mb(bo, 0u), NULL, NULL) == BM_OK,
                  "hw czt %s si=%zu", enames[ei], si);
            double e =
                rel_l2_c32((const float *)bo.contents, cpu_y, (size_t)b * no);
            CHECK(e < 1e-5, "hw czt %s si=%zu err=%.3e", enames[ei], si, e);
        }
        free(cpu_y);
    }

    // 6. Recon 2D: batched Pipe-Menon + Toeplitz CG-NUFFT + radial phantom +
    //    extreme scales 1e-18f / 1e18f on GPU & HETERO!
    {
        const uint32_t nx = 64u, ny = 64u, n = nx * ny, m = 128u * 128u, b = 2u;
        id<MTLBuffer> bx = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> by = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> by_meas = mk_shared(dev, (size_t)b * m * 8u);
        id<MTLBuffer> bo_x = mk_shared(dev, (size_t)b * n * 8u);
        id<MTLBuffer> bo_w = mk_shared(dev, (size_t)m * 4u);
        build_radial_traj(128u, 128u, (float *)bx.contents, (float *)by.contents);
        float *ph = (float *)xmalloc((size_t)b * n * 8u);
        build_phantom_2d(nx, ny, ph);
        for (size_t i = 0u; i < (size_t)n * 2u; i++)
            ph[(size_t)n * 2u + i] = ph[i] * 0.75f;
        bm_nufft_params fwdp = {0u, 8u, 0u, 0u, 0u, 0u};
        CHECK(bm_cpu_nufft_type2_2d_c32((const float *)bx.contents,
                                        (const float *)by.contents, ph, m, nx,
                                        ny, b, BM_NUFFT_SIGN_NEG,
                                        (float *)by_meas.contents, &fwdp,
                                        NULL) == BM_OK,
              "hw recon fwd");

        float *cpu_x = (float *)xmalloc((size_t)b * n * 8u);
        float *cpu_w = (float *)xmalloc((size_t)m * 4u);
        bm_nufft_recon_params rp = {0u,
                                    8u,
                                    BM_NUFFT_FLAG_RECON_FIXED_ITERS,
                                    10u,
                                    32u,
                                    0.0f,
                                    0.0f,
                                    0u};
        CHECK(bm_cpu_nufft_recon_2d_c32(
                  (const float *)bx.contents, (const float *)by.contents,
                  (const float *)by_meas.contents, NULL, m, nx, ny, b,
                  BM_NUFFT_SIGN_NEG, cpu_x, cpu_w, &rp, NULL) == BM_OK,
              "hw recon cpu");
        for (int ei = 0; ei < 4; ei++) {
            bm_nufft_info info;
            memset(bo_x.contents, 0, (size_t)b * n * 8u);
            memset(bo_w.contents, 0, (size_t)m * 4u);
            CHECK(bm_gpu_nufft_recon_2d_c32(
                      engs[ei], mb(bx, 0u), mb(by, 0u), mb(by_meas, 0u),
                      mb_null(), m, nx, ny, b, BM_NUFFT_SIGN_NEG, mb(bo_x, 0u),
                      mb(bo_w, 0u), &rp, &info) == BM_OK,
                  "hw recon %s", enames[ei]);
            double ex =
                rel_l2_c32((const float *)bo_x.contents, cpu_x, (size_t)b * n);
            double ew = rel_l2_f32((const float *)bo_w.contents, cpu_w, m);
            double eph =
                rel_l2_c32((const float *)bo_x.contents, ph, (size_t)b * n);
            CHECK(ex < 5e-5, "hw recon %s vs cpu err=%.3e", enames[ei], ex);
            CHECK(ew < 5e-5, "hw recon %s PM w err=%.3e", enames[ei], ew);
            CHECK(eph < 1e-3, "hw recon %s phantom err=%.3e", enames[ei], eph);
            CHECK(info.iters_used == 32u, "hw recon %s iters=%u", enames[ei],
                  info.iters_used);
        }

        // Extreme scaling 1e-18f and 1e18f on GPU and HETERO recon_2d
        id<MTLBuffer> by_sc = mk_shared(dev, (size_t)b * m * 8u);
        const float scales[2] = {1e-18f, 1e18f};
        for (int si = 0; si < 2; si++) {
            float sc = scales[si];
            const float *src = (const float *)by_meas.contents;
            float *dst = (float *)by_sc.contents;
            for (size_t i = 0u; i < (size_t)b * m * 2u; i++) dst[i] = src[i] * sc;
            for (int ei = 1; ei <= 3; ei += 2) {
                memset(bo_x.contents, 0, (size_t)b * n * 8u);
                CHECK(bm_gpu_nufft_recon_2d_c32(
                          engs[ei], mb(bx, 0u), mb(by, 0u), mb(by_sc, 0u),
                          mb_null(), m, nx, ny, b, BM_NUFFT_SIGN_NEG,
                          mb(bo_x, 0u), mb_null(), &rp, NULL) == BM_OK,
                      "hw recon scale %.0e %s", sc, enames[ei]);
                float *got = (float *)bo_x.contents;
                for (size_t i = 0u; i < (size_t)b * n * 2u; i++) got[i] /= sc;
                double ex = rel_l2_c32(got, cpu_x, (size_t)b * n);
                CHECK(ex < 5e-5, "hw recon scale %.0e %s err=%.3e", sc,
                      enames[ei], ex);
            }
        }
        free(ph);
        free(cpu_x);
        free(cpu_w);
    }

    for (int i = 0; i < 4; i++) bm_gpu_nufft_free(engs[i]);
}

// ---------------------------------------------------------------------------
// Strict MTLStorageModePrivate Matrix Across ALL 10 Ops x ALL Active Slots x 4 Modes
// ---------------------------------------------------------------------------

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_nufft *engs[4] = {NULL, NULL, NULL, NULL};
    const bm_nufft_mode modes[4] = {BM_NUFFT_CPU, BM_NUFFT_GPU, BM_NUFFT_AUTO,
                                    BM_NUFFT_HETERO};
    char msg[256] = "";
    for (int i = 0; i < 4; i++) {
        REQUIRE(bm_gpu_nufft_create((__bridge void *)dev, (__bridge void *)q,
                                    modes[i], &engs[i], msg,
                                    sizeof msg) == BM_OK,
                "priv create %d: %s", i, msg);
    }

    uint64_t rng = 0x163B0002ull;
    const double pi = 3.14159265358979323846;
    const uint32_t m = 64u, k = 48u, n1 = 32u, n2 = 16u, n3 = 8u;
    const size_t ng2 = (size_t)n2 * n2, ng3 = (size_t)n3 * n3 * n3;

    float hx[64], hy[64], hz[64], hsx[48], hsy[48], hw[64];
    float hc[128], hf1[64], hf2[512], hf3[1024];
    for (uint32_t i = 0u; i < m; i++) {
        hx[i] = rng_f(&rng, -pi, pi);
        hy[i] = rng_f(&rng, -pi, pi);
        hz[i] = rng_f(&rng, -pi, pi);
        hw[i] = rng_f(&rng, 0.5, 1.5);
        hc[2u * i] = rng_f(&rng, -1.0, 1.0);
        hc[2u * i + 1u] = rng_f(&rng, -1.0, 1.0);
    }
    for (uint32_t i = 0u; i < k; i++) {
        hsx[i] = rng_f(&rng, -3.0, 3.0);
        hsy[i] = rng_f(&rng, -3.0, 3.0);
    }
    for (size_t i = 0u; i < n1 * 2u; i++) hf1[i] = rng_f(&rng, -1.0, 1.0);
    for (size_t i = 0u; i < ng2 * 2u; i++) hf2[i] = rng_f(&rng, -1.0, 1.0);
    for (size_t i = 0u; i < ng3 * 2u; i++) hf3[i] = rng_f(&rng, -1.0, 1.0);

    id<MTLBuffer> sx = mk_shared_copy(dev, hx, sizeof hx);
    id<MTLBuffer> sy = mk_shared_copy(dev, hy, sizeof hy);
    id<MTLBuffer> sz = mk_shared_copy(dev, hz, sizeof hz);
    id<MTLBuffer> ssx = mk_shared_copy(dev, hsx, sizeof hsx);
    id<MTLBuffer> ssy = mk_shared_copy(dev, hsy, sizeof hsy);
    id<MTLBuffer> sw = mk_shared_copy(dev, hw, sizeof hw);
    id<MTLBuffer> sc = mk_shared_copy(dev, hc, sizeof hc);
    id<MTLBuffer> sf1 = mk_shared_copy(dev, hf1, sizeof hf1);
    id<MTLBuffer> sf2 = mk_shared_copy(dev, hf2, sizeof hf2);
    id<MTLBuffer> sf3 = mk_shared_copy(dev, hf3, sizeof hf3);
    id<MTLBuffer> so = mk_shared(dev, 4096u);
    id<MTLBuffer> sow = mk_shared(dev, sizeof hw);

    id<MTLBuffer> px = mk_private(dev, q, hx, sizeof hx);
    id<MTLBuffer> py = mk_private(dev, q, hy, sizeof hy);
    id<MTLBuffer> pz = mk_private(dev, q, hz, sizeof hz);
    id<MTLBuffer> psx = mk_private(dev, q, hsx, sizeof hsx);
    id<MTLBuffer> psy = mk_private(dev, q, hsy, sizeof hsy);
    id<MTLBuffer> pw = mk_private(dev, q, hw, sizeof hw);
    id<MTLBuffer> pc = mk_private(dev, q, hc, sizeof hc);
    id<MTLBuffer> pf1 = mk_private(dev, q, hf1, sizeof hf1);
    id<MTLBuffer> pf2 = mk_private(dev, q, hf2, sizeof hf2);
    id<MTLBuffer> pf3 = mk_private(dev, q, hf3, sizeof hf3);
    id<MTLBuffer> po = mk_private(dev, q, NULL, 4096u);
    id<MTLBuffer> pow = mk_private(dev, q, NULL, sizeof hw);

    float ref[1024], got[1024];
    bm_nufft_recon_params rprm = {0u, 8u, 0u, 4u, 8u, 1e-2f, 0.0f, 0u};
    const float wr = (float)cos(-2.0 * pi / (double)m);
    const float wi = (float)sin(-2.0 * pi / (double)m);

    // Helper: modes 0 (CPU) & 3 (HETERO) MUST return BM_ERR_ARG on ANY private slot!
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_nufft *e = engs[mi == 0 ? 0 : 3];
        // Type1 1D (3 slots)
        CHECK(bm_gpu_nufft_type1_1d_c32(e, mb(px, 0), mb(sc, 0), m, n1, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t1_1d x");
        CHECK(bm_gpu_nufft_type1_1d_c32(e, mb(sx, 0), mb(pc, 0), m, n1, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t1_1d c");
        CHECK(bm_gpu_nufft_type1_1d_c32(e, mb(sx, 0), mb(sc, 0), m, n1, 1, BM_NUFFT_SIGN_POS, mb(po, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t1_1d o");
        // Type1 2D (4 slots)
        CHECK(bm_gpu_nufft_type1_2d_c32(e, mb(px, 0), mb(sy, 0), mb(sc, 0), m, n2, n2, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t1_2d x");
        CHECK(bm_gpu_nufft_type1_2d_c32(e, mb(sx, 0), mb(py, 0), mb(sc, 0), m, n2, n2, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t1_2d y");
        CHECK(bm_gpu_nufft_type1_2d_c32(e, mb(sx, 0), mb(sy, 0), mb(pc, 0), m, n2, n2, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t1_2d c");
        CHECK(bm_gpu_nufft_type1_2d_c32(e, mb(sx, 0), mb(sy, 0), mb(sc, 0), m, n2, n2, 1, BM_NUFFT_SIGN_POS, mb(po, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t1_2d o");
        // Type1 3D (5 slots)
        CHECK(bm_gpu_nufft_type1_3d_c32(e, mb(px, 0), mb(sy, 0), mb(sz, 0), mb(sc, 0), m, n3, n3, n3, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t1_3d x");
        CHECK(bm_gpu_nufft_type1_3d_c32(e, mb(sx, 0), mb(py, 0), mb(sz, 0), mb(sc, 0), m, n3, n3, n3, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t1_3d y");
        CHECK(bm_gpu_nufft_type1_3d_c32(e, mb(sx, 0), mb(sy, 0), mb(pz, 0), mb(sc, 0), m, n3, n3, n3, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t1_3d z");
        CHECK(bm_gpu_nufft_type1_3d_c32(e, mb(sx, 0), mb(sy, 0), mb(sz, 0), mb(pc, 0), m, n3, n3, n3, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t1_3d c");
        CHECK(bm_gpu_nufft_type1_3d_c32(e, mb(sx, 0), mb(sy, 0), mb(sz, 0), mb(sc, 0), m, n3, n3, n3, 1, BM_NUFFT_SIGN_POS, mb(po, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t1_3d o");
        // Type2 1D/2D/3D
        CHECK(bm_gpu_nufft_type2_1d_c32(e, mb(px, 0), mb(sf1, 0), m, n1, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t2_1d x");
        CHECK(bm_gpu_nufft_type2_1d_c32(e, mb(sx, 0), mb(pf1, 0), m, n1, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t2_1d f");
        CHECK(bm_gpu_nufft_type2_1d_c32(e, mb(sx, 0), mb(sf1, 0), m, n1, 1, BM_NUFFT_SIGN_NEG, mb(po, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t2_1d o");
        CHECK(bm_gpu_nufft_type2_2d_c32(e, mb(px, 0), mb(sy, 0), mb(sf2, 0), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t2_2d x");
        CHECK(bm_gpu_nufft_type2_2d_c32(e, mb(sx, 0), mb(py, 0), mb(sf2, 0), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t2_2d y");
        CHECK(bm_gpu_nufft_type2_2d_c32(e, mb(sx, 0), mb(sy, 0), mb(pf2, 0), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t2_2d f");
        CHECK(bm_gpu_nufft_type2_2d_c32(e, mb(sx, 0), mb(sy, 0), mb(sf2, 0), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(po, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t2_2d o");
        CHECK(bm_gpu_nufft_type2_3d_c32(e, mb(px, 0), mb(sy, 0), mb(sz, 0), mb(sf3, 0), m, n3, n3, n3, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t2_3d x");
        CHECK(bm_gpu_nufft_type2_3d_c32(e, mb(sx, 0), mb(py, 0), mb(sz, 0), mb(sf3, 0), m, n3, n3, n3, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t2_3d y");
        CHECK(bm_gpu_nufft_type2_3d_c32(e, mb(sx, 0), mb(sy, 0), mb(pz, 0), mb(sf3, 0), m, n3, n3, n3, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t2_3d z");
        CHECK(bm_gpu_nufft_type2_3d_c32(e, mb(sx, 0), mb(sy, 0), mb(sz, 0), mb(pf3, 0), m, n3, n3, n3, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t2_3d f");
        CHECK(bm_gpu_nufft_type2_3d_c32(e, mb(sx, 0), mb(sy, 0), mb(sz, 0), mb(sf3, 0), m, n3, n3, n3, 1, BM_NUFFT_SIGN_NEG, mb(po, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t2_3d o");
        // Type3 1D/2D
        CHECK(bm_gpu_nufft_type3_1d_c32(e, mb(px, 0), mb(sc, 0), m, mb(ssx, 0), k, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t3_1d x");
        CHECK(bm_gpu_nufft_type3_1d_c32(e, mb(sx, 0), mb(pc, 0), m, mb(ssx, 0), k, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t3_1d c");
        CHECK(bm_gpu_nufft_type3_1d_c32(e, mb(sx, 0), mb(sc, 0), m, mb(psx, 0), k, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t3_1d s");
        CHECK(bm_gpu_nufft_type3_1d_c32(e, mb(sx, 0), mb(sc, 0), m, mb(ssx, 0), k, 1, BM_NUFFT_SIGN_POS, mb(po, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t3_1d o");
        CHECK(bm_gpu_nufft_type3_2d_c32(e, mb(px, 0), mb(sy, 0), mb(sc, 0), m, mb(ssx, 0), mb(ssy, 0), k, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t3_2d x");
        CHECK(bm_gpu_nufft_type3_2d_c32(e, mb(sx, 0), mb(py, 0), mb(sc, 0), m, mb(ssx, 0), mb(ssy, 0), k, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t3_2d y");
        CHECK(bm_gpu_nufft_type3_2d_c32(e, mb(sx, 0), mb(sy, 0), mb(pc, 0), m, mb(ssx, 0), mb(ssy, 0), k, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t3_2d c");
        CHECK(bm_gpu_nufft_type3_2d_c32(e, mb(sx, 0), mb(sy, 0), mb(sc, 0), m, mb(psx, 0), mb(ssy, 0), k, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t3_2d sx");
        CHECK(bm_gpu_nufft_type3_2d_c32(e, mb(sx, 0), mb(sy, 0), mb(sc, 0), m, mb(ssx, 0), mb(psy, 0), k, 1, BM_NUFFT_SIGN_POS, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t3_2d sy");
        CHECK(bm_gpu_nufft_type3_2d_c32(e, mb(sx, 0), mb(sy, 0), mb(sc, 0), m, mb(ssx, 0), mb(ssy, 0), k, 1, BM_NUFFT_SIGN_POS, mb(po, 0), NULL, NULL) == BM_ERR_ARG, "priv rej t3_2d o");
        // CZT (2 slots)
        CHECK(bm_gpu_nufft_czt_c32(e, mb(pc, 0), m, m, 1, 1.0f, 0.0f, wr, wi, mb(so, 0), NULL, NULL) == BM_ERR_ARG, "priv rej czt in");
        CHECK(bm_gpu_nufft_czt_c32(e, mb(sc, 0), m, m, 1, 1.0f, 0.0f, wr, wi, mb(po, 0), NULL, NULL) == BM_ERR_ARG, "priv rej czt out");
        // Recon 2D (6 active slots: x, y, y_meas, w_in, x_out, w_out)
        CHECK(bm_gpu_nufft_recon_2d_c32(e, mb(px, 0), mb(sy, 0), mb(sc, 0), mb(sw, 0), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), mb(sow, 0), &rprm, NULL) == BM_ERR_ARG, "priv rej rec x");
        CHECK(bm_gpu_nufft_recon_2d_c32(e, mb(sx, 0), mb(py, 0), mb(sc, 0), mb(sw, 0), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), mb(sow, 0), &rprm, NULL) == BM_ERR_ARG, "priv rej rec y");
        CHECK(bm_gpu_nufft_recon_2d_c32(e, mb(sx, 0), mb(sy, 0), mb(pc, 0), mb(sw, 0), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), mb(sow, 0), &rprm, NULL) == BM_ERR_ARG, "priv rej rec ym");
        CHECK(bm_gpu_nufft_recon_2d_c32(e, mb(sx, 0), mb(sy, 0), mb(sc, 0), mb(pw, 0), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), mb(sow, 0), &rprm, NULL) == BM_ERR_ARG, "priv rej rec wi");
        CHECK(bm_gpu_nufft_recon_2d_c32(e, mb(sx, 0), mb(sy, 0), mb(sc, 0), mb(sw, 0), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(po, 0), mb(sow, 0), &rprm, NULL) == BM_ERR_ARG, "priv rej rec xo");
        CHECK(bm_gpu_nufft_recon_2d_c32(e, mb(sx, 0), mb(sy, 0), mb(sc, 0), mb(sw, 0), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(so, 0), mb(pow, 0), &rprm, NULL) == BM_ERR_ARG, "priv rej rec wo");
    }

    // Modes 1 (GPU) & 2 (AUTO) MUST accept ALL-private buffers and match CPU!
    for (int mi = 0; mi < 2; mi++) {
        bm_gpu_nufft *e = engs[mi == 0 ? 1 : 2];
        const char *nm = (mi == 0) ? "GPU" : "AUTO";

        CHECK(bm_cpu_nufft_type1_1d_c32(hx, hc, m, n1, 1, BM_NUFFT_SIGN_POS, ref, NULL, NULL) == BM_OK, "priv ref t1_1d");
        CHECK(bm_gpu_nufft_type1_1d_c32(e, mb(px, 0), mb(pc, 0), m, n1, 1, BM_NUFFT_SIGN_POS, mb(po, 0), NULL, NULL) == BM_OK, "priv %s t1_1d", nm);
        read_private(dev, q, po, got, n1 * 8u);
        CHECK(rel_l2_c32(got, ref, n1) < 1e-5, "priv %s t1_1d parity", nm);

        CHECK(bm_cpu_nufft_type1_2d_c32(hx, hy, hc, m, n2, n2, 1, BM_NUFFT_SIGN_POS, ref, NULL, NULL) == BM_OK, "priv ref t1_2d");
        CHECK(bm_gpu_nufft_type1_2d_c32(e, mb(px, 0), mb(py, 0), mb(pc, 0), m, n2, n2, 1, BM_NUFFT_SIGN_POS, mb(po, 0), NULL, NULL) == BM_OK, "priv %s t1_2d", nm);
        read_private(dev, q, po, got, ng2 * 8u);
        CHECK(rel_l2_c32(got, ref, ng2) < 1e-5, "priv %s t1_2d parity", nm);

        CHECK(bm_cpu_nufft_type1_3d_c32(hx, hy, hz, hc, m, n3, n3, n3, 1, BM_NUFFT_SIGN_POS, ref, NULL, NULL) == BM_OK, "priv ref t1_3d");
        CHECK(bm_gpu_nufft_type1_3d_c32(e, mb(px, 0), mb(py, 0), mb(pz, 0), mb(pc, 0), m, n3, n3, n3, 1, BM_NUFFT_SIGN_POS, mb(po, 0), NULL, NULL) == BM_OK, "priv %s t1_3d", nm);
        read_private(dev, q, po, got, ng3 * 8u);
        CHECK(rel_l2_c32(got, ref, ng3) < 1e-5, "priv %s t1_3d parity", nm);

        CHECK(bm_cpu_nufft_type2_1d_c32(hx, hf1, m, n1, 1, BM_NUFFT_SIGN_NEG, ref, NULL, NULL) == BM_OK, "priv ref t2_1d");
        CHECK(bm_gpu_nufft_type2_1d_c32(e, mb(px, 0), mb(pf1, 0), m, n1, 1, BM_NUFFT_SIGN_NEG, mb(po, 0), NULL, NULL) == BM_OK, "priv %s t2_1d", nm);
        read_private(dev, q, po, got, m * 8u);
        CHECK(rel_l2_c32(got, ref, m) < 1e-5, "priv %s t2_1d parity", nm);

        CHECK(bm_cpu_nufft_type2_2d_c32(hx, hy, hf2, m, n2, n2, 1, BM_NUFFT_SIGN_NEG, ref, NULL, NULL) == BM_OK, "priv ref t2_2d");
        CHECK(bm_gpu_nufft_type2_2d_c32(e, mb(px, 0), mb(py, 0), mb(pf2, 0), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(po, 0), NULL, NULL) == BM_OK, "priv %s t2_2d", nm);
        read_private(dev, q, po, got, m * 8u);
        CHECK(rel_l2_c32(got, ref, m) < 1e-5, "priv %s t2_2d parity", nm);

        CHECK(bm_cpu_nufft_type2_3d_c32(hx, hy, hz, hf3, m, n3, n3, n3, 1, BM_NUFFT_SIGN_NEG, ref, NULL, NULL) == BM_OK, "priv ref t2_3d");
        CHECK(bm_gpu_nufft_type2_3d_c32(e, mb(px, 0), mb(py, 0), mb(pz, 0), mb(pf3, 0), m, n3, n3, n3, 1, BM_NUFFT_SIGN_NEG, mb(po, 0), NULL, NULL) == BM_OK, "priv %s t2_3d", nm);
        read_private(dev, q, po, got, m * 8u);
        CHECK(rel_l2_c32(got, ref, m) < 1e-5, "priv %s t2_3d parity", nm);

        CHECK(bm_cpu_nufft_type3_1d_c32(hx, hc, m, hsx, k, 1, BM_NUFFT_SIGN_POS, ref, NULL, NULL) == BM_OK, "priv ref t3_1d");
        CHECK(bm_gpu_nufft_type3_1d_c32(e, mb(px, 0), mb(pc, 0), m, mb(psx, 0), k, 1, BM_NUFFT_SIGN_POS, mb(po, 0), NULL, NULL) == BM_OK, "priv %s t3_1d", nm);
        read_private(dev, q, po, got, k * 8u);
        CHECK(rel_l2_c32(got, ref, k) < 1e-5, "priv %s t3_1d parity", nm);

        CHECK(bm_cpu_nufft_type3_2d_c32(hx, hy, hc, m, hsx, hsy, k, 1, BM_NUFFT_SIGN_POS, ref, NULL, NULL) == BM_OK, "priv ref t3_2d");
        CHECK(bm_gpu_nufft_type3_2d_c32(e, mb(px, 0), mb(py, 0), mb(pc, 0), m, mb(psx, 0), mb(psy, 0), k, 1, BM_NUFFT_SIGN_POS, mb(po, 0), NULL, NULL) == BM_OK, "priv %s t3_2d", nm);
        read_private(dev, q, po, got, k * 8u);
        CHECK(rel_l2_c32(got, ref, k) < 1e-5, "priv %s t3_2d parity", nm);

        CHECK(bm_cpu_nufft_czt_c32(hc, m, m, 1, 1.0f, 0.0f, wr, wi, ref, NULL, NULL) == BM_OK, "priv ref czt");
        CHECK(bm_gpu_nufft_czt_c32(e, mb(pc, 0), m, m, 1, 1.0f, 0.0f, wr, wi, mb(po, 0), NULL, NULL) == BM_OK, "priv %s czt", nm);
        read_private(dev, q, po, got, m * 8u);
        CHECK(rel_l2_c32(got, ref, m) < 1e-5, "priv %s czt parity", nm);

        float ref_w[64], got_w[64];
        CHECK(bm_cpu_nufft_recon_2d_c32(hx, hy, hc, NULL, m, n2, n2, 1, BM_NUFFT_SIGN_NEG, ref, ref_w, &rprm, NULL) == BM_OK, "priv ref rec");
        CHECK(bm_gpu_nufft_recon_2d_c32(e, mb(px, 0), mb(py, 0), mb(pc, 0), mb_null(), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(po, 0), mb(pow, 0), &rprm, NULL) == BM_OK, "priv %s rec", nm);
        read_private(dev, q, po, got, ng2 * 8u);
        read_private(dev, q, pow, got_w, m * 4u);
        CHECK(rel_l2_c32(got, ref, ng2) < 5e-5, "priv %s rec x parity", nm);
        CHECK(rel_l2_f32(got_w, ref_w, m) < 5e-5, "priv %s rec w parity", nm);
    }

    for (int i = 0; i < 4; i++) bm_gpu_nufft_free(engs[i]);
}

// ---------------------------------------------------------------------------
// Single-CB Chaining of ALL 10 _encode APIs at off4=4u with 0xA5 Canaries,
// 12 In-Flight CBs, Pre-Encoder Atomicity, & On-Device summary[2] Priority
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_canary_buf(id<MTLDevice> dev, size_t payload_bytes,
                                   const void *init_data)
{
    const size_t total = 4u + payload_bytes + 64u;
    id<MTLBuffer> b = mk_shared(dev, total);
    memset(b.contents, 0xA5, total);
    if (init_data != NULL && payload_bytes > 0u) {
        memcpy((uint8_t *)b.contents + 4u, init_data, payload_bytes);
    }
    return b;
}

static void check_canary(id<MTLBuffer> b, size_t payload_bytes, const char *tag)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    int bad = 0;
    for (size_t i = 0u; i < 4u; i++) {
        if (p[i] != 0xA5u) bad++;
    }
    for (size_t i = 4u + payload_bytes; i < 4u + payload_bytes + 64u; i++) {
        if (p[i] != 0xA5u) bad++;
    }
    CHECK(bad == 0, "canary %s corrupted %d bytes", tag, bad);
}

static void test_hw_encode_single_cb(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_nufft *g = NULL;
    char msg[256] = "";
    REQUIRE(bm_gpu_nufft_create((__bridge void *)dev, (__bridge void *)q,
                                BM_NUFFT_GPU, &g, msg, sizeof msg) == BM_OK,
            "enc create: %s", msg);

    uint64_t rng = 0x163C0003ull;
    const double pi = 3.14159265358979323846;
    const uint32_t m = 96u, k = 64u, n1 = 32u, n2 = 16u, n3 = 8u;
    const size_t ng2 = (size_t)n2 * n2, ng3 = (size_t)n3 * n3 * n3;

    float hx[96], hy[96], hz[96], hsx[64], hsy[64];
    float hc[192], hf1[64], hf2[512], hf3[1024];
    for (uint32_t i = 0u; i < m; i++) {
        hx[i] = rng_f(&rng, -pi, pi);
        hy[i] = rng_f(&rng, -pi, pi);
        hz[i] = rng_f(&rng, -pi, pi);
        hc[2u * i] = rng_f(&rng, -1.0, 1.0);
        hc[2u * i + 1u] = rng_f(&rng, -1.0, 1.0);
    }
    for (uint32_t i = 0u; i < k; i++) {
        hsx[i] = rng_f(&rng, -3.5, 4.5);
        hsy[i] = rng_f(&rng, -2.5, 3.5);
    }
    for (size_t i = 0u; i < n1 * 2u; i++) hf1[i] = rng_f(&rng, -1.0, 1.0);
    for (size_t i = 0u; i < ng2 * 2u; i++) hf2[i] = rng_f(&rng, -1.0, 1.0);
    for (size_t i = 0u; i < ng3 * 2u; i++) hf3[i] = rng_f(&rng, -1.0, 1.0);

    // Every input, output, and summary buffer placed at off4 = 4u with 0xA5 canaries!
    id<MTLBuffer> bx = mk_canary_buf(dev, sizeof hx, hx);
    id<MTLBuffer> by = mk_canary_buf(dev, sizeof hy, hy);
    id<MTLBuffer> bz = mk_canary_buf(dev, sizeof hz, hz);
    id<MTLBuffer> bsx = mk_canary_buf(dev, sizeof hsx, hsx);
    id<MTLBuffer> bsy = mk_canary_buf(dev, sizeof hsy, hsy);
    id<MTLBuffer> bc = mk_canary_buf(dev, sizeof hc, hc);
    id<MTLBuffer> bf1 = mk_canary_buf(dev, sizeof hf1, hf1);
    id<MTLBuffer> bf2 = mk_canary_buf(dev, sizeof hf2, hf2);
    id<MTLBuffer> bf3 = mk_canary_buf(dev, sizeof hf3, hf3);

    const size_t out_bytes[11] = {n1 * 8u,  ng2 * 8u, ng3 * 8u, m * 8u,
                                  m * 8u,   m * 8u,   k * 8u,   k * 8u,
                                  m * 8u,   ng2 * 8u, m * 4u};
    id<MTLBuffer> bo[11];
    id<MTLBuffer> sm[10];
    for (int i = 0; i < 11; i++) bo[i] = mk_canary_buf(dev, out_bytes[i], NULL);
    for (int i = 0; i < 10; i++)
        sm[i] = mk_canary_buf(dev, BM_NUFFT_SUMMARY_WORDS * 4u, NULL);

    const float wr = (float)cos(-2.0 * pi / (double)m);
    const float wi = (float)sin(-2.0 * pi / (double)m);
    bm_nufft_recon_params rprm = {0u, 8u, BM_NUFFT_FLAG_RECON_FIXED_ITERS,
                                  6u, 10u, 1e-2f, 0.0f, 0u};

    // Chain ALL 10 _encode APIs into ONE SINGLE MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    void *cbv = (__bridge void *)cb;
    const size_t off4 = 4u;

    // Pre-encoder error atomicity check: invalid call on live CB must fail
    // cleanly BEFORE opening any encoder, leaving CB intact for all 10 ops!
    CHECK(bm_gpu_nufft_type1_1d_c32_encode(g, cbv, mb(bx, 2u), mb(bc, off4), m,
                                           n1, 1, BM_NUFFT_SIGN_POS,
                                           mb(bo[0], off4), NULL,
                                           mb(sm[0], off4)) == BM_ERR_ARG,
          "enc misaligned off=2");
    CHECK(bm_gpu_nufft_type1_1d_c32_encode(
              g, cbv, mb(bx, SIZE_MAX - 8u), mb(bc, off4), m, n1, 1,
              BM_NUFFT_SIGN_POS, mb(bo[0], off4), NULL,
              mb(sm[0], off4)) == BM_ERR_ARG,
          "enc 32-bit/size_t wraparound");
    CHECK(bm_gpu_nufft_type1_3d_c32_encode(
              g, cbv, mb(bx, off4), mb(by, off4), mb(bz, off4), mb(bc, off4), m,
              BM_NUFFT_MAX_3D + 1u, 8u, 8u, 1u, BM_NUFFT_SIGN_POS,
              mb(bo[2], off4), NULL, mb(sm[2], off4)) == BM_ERR_RANGE,
          "enc oversized dim atomic fail");

    // Foreign command buffer rejection
    id<MTLCommandQueue> q2 = [dev newCommandQueue];
    id<MTLCommandBuffer> cb_foreign = [q2 commandBuffer];
    CHECK(bm_gpu_nufft_type1_1d_c32_encode(
              g, (__bridge void *)cb_foreign, mb(bx, off4), mb(bc, off4), m, n1,
              1, BM_NUFFT_SIGN_POS, mb(bo[0], off4), NULL,
              mb(sm[0], off4)) == BM_ERR_ARG,
          "enc foreign cb rejected");

    // Encode all 10 ops into cb!
    CHECK(bm_gpu_nufft_type1_1d_c32_encode(g, cbv, mb(bx, off4), mb(bc, off4),
                                           m, n1, 1, BM_NUFFT_SIGN_POS,
                                           mb(bo[0], off4), NULL,
                                           mb(sm[0], off4)) == BM_OK,
          "enc 0 t1_1d");
    CHECK(bm_gpu_nufft_type1_2d_c32_encode(
              g, cbv, mb(bx, off4), mb(by, off4), mb(bc, off4), m, n2, n2, 1,
              BM_NUFFT_SIGN_POS, mb(bo[1], off4), NULL,
              mb(sm[1], off4)) == BM_OK,
          "enc 1 t1_2d");
    CHECK(bm_gpu_nufft_type1_3d_c32_encode(
              g, cbv, mb(bx, off4), mb(by, off4), mb(bz, off4), mb(bc, off4), m,
              n3, n3, n3, 1, BM_NUFFT_SIGN_POS, mb(bo[2], off4), NULL,
              mb(sm[2], off4)) == BM_OK,
          "enc 2 t1_3d");
    CHECK(bm_gpu_nufft_type2_1d_c32_encode(g, cbv, mb(bx, off4), mb(bf1, off4),
                                           m, n1, 1, BM_NUFFT_SIGN_NEG,
                                           mb(bo[3], off4), NULL,
                                           mb(sm[3], off4)) == BM_OK,
          "enc 3 t2_1d");
    CHECK(bm_gpu_nufft_type2_2d_c32_encode(
              g, cbv, mb(bx, off4), mb(by, off4), mb(bf2, off4), m, n2, n2, 1,
              BM_NUFFT_SIGN_NEG, mb(bo[4], off4), NULL,
              mb(sm[4], off4)) == BM_OK,
          "enc 4 t2_2d");
    CHECK(bm_gpu_nufft_type2_3d_c32_encode(
              g, cbv, mb(bx, off4), mb(by, off4), mb(bz, off4), mb(bf3, off4),
              m, n3, n3, n3, 1, BM_NUFFT_SIGN_NEG, mb(bo[5], off4), NULL,
              mb(sm[5], off4)) == BM_OK,
          "enc 5 t2_3d");
    CHECK(bm_gpu_nufft_type3_1d_c32_encode(
              g, cbv, mb(bx, off4), mb(bc, off4), m, mb(bsx, off4), k, 1,
              BM_NUFFT_SIGN_POS, mb(bo[6], off4), NULL,
              mb(sm[6], off4)) == BM_OK,
          "enc 6 t3_1d");
    CHECK(bm_gpu_nufft_type3_2d_c32_encode(
              g, cbv, mb(bx, off4), mb(by, off4), mb(bc, off4), m,
              mb(bsx, off4), mb(bsy, off4), k, 1, BM_NUFFT_SIGN_POS,
              mb(bo[7], off4), NULL, mb(sm[7], off4)) == BM_OK,
          "enc 7 t3_2d");
    CHECK(bm_gpu_nufft_czt_c32_encode(g, cbv, mb(bc, off4), m, m, 1, 1.0f, 0.0f,
                                      wr, wi, mb(bo[8], off4), NULL,
                                      mb(sm[8], off4)) == BM_OK,
          "enc 8 czt");
    CHECK(bm_gpu_nufft_recon_2d_c32_encode(
              g, cbv, mb(bx, off4), mb(by, off4), mb(bc, off4), mb_null(), m,
              n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(bo[9], off4), mb(bo[10], off4),
              &rprm, mb(sm[9], off4)) == BM_OK,
          "enc 9 recon_2d");

    [cb commit];
    [cb waitUntilCompleted];
    REQUIRE(cb.status == MTLCommandBufferStatusCompleted,
            "single-CB 10-op completed");

    // Verify all guard canaries untouched!
    check_canary(bx, sizeof hx, "bx");
    check_canary(by, sizeof hy, "by");
    check_canary(bz, sizeof hz, "bz");
    check_canary(bsx, sizeof hsx, "bsx");
    check_canary(bsy, sizeof hsy, "bsy");
    check_canary(bc, sizeof hc, "bc");
    check_canary(bf1, sizeof hf1, "bf1");
    check_canary(bf2, sizeof hf2, "bf2");
    check_canary(bf3, sizeof hf3, "bf3");
    for (int i = 0; i < 11; i++) {
        char tag[32];
        snprintf(tag, sizeof tag, "bo[%d]", i);
        check_canary(bo[i], out_bytes[i], tag);
    }
    for (int i = 0; i < 10; i++) {
        char tag[32];
        snprintf(tag, sizeof tag, "sm[%d]", i);
        check_canary(sm[i], BM_NUFFT_SUMMARY_WORDS * 4u, tag);
        const uint32_t *sw = (const uint32_t *)((const uint8_t *)sm[i].contents + off4);
        CHECK(sw[2] == 0u, "enc sm[%d] status=%u", i, sw[2]);
        CHECK(sw[0] == 1u, "enc sm[%d] batch=%u", i, sw[0]);
    }

    // Verify all 10 numerical outputs match CPU!
    float ref[1024], ref_w[96];
    CHECK(bm_cpu_nufft_type1_1d_c32(hx, hc, m, n1, 1, BM_NUFFT_SIGN_POS, ref, NULL, NULL) == BM_OK, "ref0");
    CHECK(rel_l2_c32((const float *)((const uint8_t *)bo[0].contents + off4), ref, n1) < 1e-5, "enc0 parity");
    CHECK(bm_cpu_nufft_type1_2d_c32(hx, hy, hc, m, n2, n2, 1, BM_NUFFT_SIGN_POS, ref, NULL, NULL) == BM_OK, "ref1");
    CHECK(rel_l2_c32((const float *)((const uint8_t *)bo[1].contents + off4), ref, ng2) < 1e-5, "enc1 parity");
    CHECK(bm_cpu_nufft_type1_3d_c32(hx, hy, hz, hc, m, n3, n3, n3, 1, BM_NUFFT_SIGN_POS, ref, NULL, NULL) == BM_OK, "ref2");
    CHECK(rel_l2_c32((const float *)((const uint8_t *)bo[2].contents + off4), ref, ng3) < 1e-5, "enc2 parity");
    CHECK(bm_cpu_nufft_type2_1d_c32(hx, hf1, m, n1, 1, BM_NUFFT_SIGN_NEG, ref, NULL, NULL) == BM_OK, "ref3");
    CHECK(rel_l2_c32((const float *)((const uint8_t *)bo[3].contents + off4), ref, m) < 1e-5, "enc3 parity");
    CHECK(bm_cpu_nufft_type2_2d_c32(hx, hy, hf2, m, n2, n2, 1, BM_NUFFT_SIGN_NEG, ref, NULL, NULL) == BM_OK, "ref4");
    CHECK(rel_l2_c32((const float *)((const uint8_t *)bo[4].contents + off4), ref, m) < 1e-5, "enc4 parity");
    CHECK(bm_cpu_nufft_type2_3d_c32(hx, hy, hz, hf3, m, n3, n3, n3, 1, BM_NUFFT_SIGN_NEG, ref, NULL, NULL) == BM_OK, "ref5");
    CHECK(rel_l2_c32((const float *)((const uint8_t *)bo[5].contents + off4), ref, m) < 1e-5, "enc5 parity");
    CHECK(bm_cpu_nufft_type3_1d_c32(hx, hc, m, hsx, k, 1, BM_NUFFT_SIGN_POS, ref, NULL, NULL) == BM_OK, "ref6");
    CHECK(rel_l2_c32((const float *)((const uint8_t *)bo[6].contents + off4), ref, k) < 1e-5, "enc6 parity");
    CHECK(bm_cpu_nufft_type3_2d_c32(hx, hy, hc, m, hsx, hsy, k, 1, BM_NUFFT_SIGN_POS, ref, NULL, NULL) == BM_OK, "ref7");
    CHECK(rel_l2_c32((const float *)((const uint8_t *)bo[7].contents + off4), ref, k) < 1e-5, "enc7 parity");
    CHECK(bm_cpu_nufft_czt_c32(hc, m, m, 1, 1.0f, 0.0f, wr, wi, ref, NULL, NULL) == BM_OK, "ref8");
    CHECK(rel_l2_c32((const float *)((const uint8_t *)bo[8].contents + off4), ref, m) < 1e-5, "enc8 parity");
    CHECK(bm_cpu_nufft_recon_2d_c32(hx, hy, hc, NULL, m, n2, n2, 1, BM_NUFFT_SIGN_NEG, ref, ref_w, &rprm, NULL) == BM_OK, "ref9");
    CHECK(rel_l2_c32((const float *)((const uint8_t *)bo[9].contents + off4), ref, ng2) < 5e-5, "enc9 x parity");
    CHECK(rel_l2_f32((const float *)((const uint8_t *)bo[10].contents + off4), ref_w, m) < 5e-5, "enc9 w parity");

    // 12 concurrent in-flight MTLCommandBuffers on the same handle (pool stress!)
    {
        id<MTLCommandBuffer> cbs[12];
        id<MTLBuffer> outs[12];
        for (int i = 0; i < 12; i++) {
            outs[i] = mk_shared(dev, ng2 * 8u);
            memset(outs[i].contents, 0, ng2 * 8u);
            cbs[i] = [q commandBuffer];
            CHECK(bm_gpu_nufft_type1_2d_c32_encode(
                      g, (__bridge void *)cbs[i], mb(bx, off4), mb(by, off4),
                      mb(bc, off4), m, n2, n2, 1, BM_NUFFT_SIGN_POS,
                      mb(outs[i], 0u), NULL, mb_null()) == BM_OK,
                  "inflight %d", i);
            [cbs[i] commit];
        }
        CHECK(bm_cpu_nufft_type1_2d_c32(hx, hy, hc, m, n2, n2, 1,
                                        BM_NUFFT_SIGN_POS, ref, NULL,
                                        NULL) == BM_OK,
              "inflight ref");
        for (int i = 0; i < 12; i++) {
            [cbs[i] waitUntilCompleted];
            CHECK(cbs[i].status == MTLCommandBufferStatusCompleted,
                  "inflight %d done", i);
            CHECK(rel_l2_c32((const float *)outs[i].contents, ref, ng2) < 1e-5,
                  "inflight %d parity", i);
        }
    }

    // On-device summary[2] status codes & NONFINITE > RANGE priority!
    {
        id<MTLBuffer> bx_nan = mk_shared_copy(dev, hx, sizeof hx);
        ((float *)bx_nan.contents)[7] = NAN;
        id<MTLBuffer> bw_neg = mk_shared(dev, sizeof hx);
        id<MTLBuffer> bw_both = mk_shared(dev, sizeof hx);
        for (uint32_t i = 0u; i < m; i++) {
            ((float *)bw_neg.contents)[i] = 1.0f;
            ((float *)bw_both.contents)[i] = 1.0f;
        }
        ((float *)bw_neg.contents)[3] = -0.5f;   // RANGE (2)
        ((float *)bw_both.contents)[3] = -0.5f;  // RANGE
        ((float *)bw_both.contents)[19] = NAN;   // NONFINITE (1) -> MUST WIN!

        id<MTLBuffer> eo = mk_shared(dev, ng2 * 8u);
        id<MTLBuffer> esm[4];
        for (int i = 0; i < 4; i++) {
            esm[i] = mk_shared(dev, BM_NUFFT_SUMMARY_WORDS * 4u);
            memset(esm[i].contents, 0xCC, BM_NUFFT_SUMMARY_WORDS * 4u);
        }
        id<MTLCommandBuffer> ecb = [q commandBuffer];
        void *ecbv = (__bridge void *)ecb;
        CHECK(bm_gpu_nufft_type1_2d_c32_encode(
                  g, ecbv, mb(bx_nan, 0u), mb(by, off4), mb(bc, off4), m, n2,
                  n2, 1, BM_NUFFT_SIGN_POS, mb(eo, 0u), NULL,
                  mb(esm[0], 0u)) == BM_OK,
              "enc err t1 nan");
        CHECK(bm_gpu_nufft_type3_1d_c32_encode(
                  g, ecbv, mb(bx_nan, 0u), mb(bc, off4), m, mb(bsx, off4), k, 1,
                  BM_NUFFT_SIGN_POS, mb(eo, 0u), NULL,
                  mb(esm[1], 0u)) == BM_OK,
              "enc err t3 nan");
        CHECK(bm_gpu_nufft_recon_2d_c32_encode(
                  g, ecbv, mb(bx, off4), mb(by, off4), mb(bc, off4),
                  mb(bw_neg, 0u), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(eo, 0u),
                  mb_null(), &rprm, mb(esm[2], 0u)) == BM_OK,
              "enc err rec neg");
        CHECK(bm_gpu_nufft_recon_2d_c32_encode(
                  g, ecbv, mb(bx, off4), mb(by, off4), mb(bc, off4),
                  mb(bw_both, 0u), m, n2, n2, 1, BM_NUFFT_SIGN_NEG, mb(eo, 0u),
                  mb_null(), &rprm, mb(esm[3], 0u)) == BM_OK,
              "enc err rec neg+nan");
        [ecb commit];
        [ecb waitUntilCompleted];
        REQUIRE(ecb.status == MTLCommandBufferStatusCompleted, "enc err cb ok");
        const uint32_t exp_st[4] = {1u, 1u, 2u, 1u};
        for (int i = 0; i < 4; i++) {
            uint32_t st = ((const uint32_t *)esm[i].contents)[2];
            CHECK(st == exp_st[i], "enc err sm[%d] got=%u exp=%u", i, st,
                  exp_st[i]);
        }
    }

    bm_gpu_nufft_free(g);
}

// ---------------------------------------------------------------------------
// Extreme HETERO Splits (0.01 / 0.50 / 0.99, B==1 Type-2 M-Split & Multi-Batch)
// + True 66-Call Steady info == NULL Recalibration
// ---------------------------------------------------------------------------

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_gpu_nufft *het = NULL;
    char msg[256] = "";
    REQUIRE(bm_gpu_nufft_create((__bridge void *)dev, (__bridge void *)q,
                                BM_NUFFT_HETERO, &het, msg,
                                sizeof msg) == BM_OK,
            "het create: %s", msg);

    uint64_t rng = 0x163D0004ull;
    const double pi = 3.14159265358979323846;

    // A. Multi-batch Type-1 2D + B==1 Type-2 2D M-split across 0.01 / 0.50 / 0.99
    {
        const uint32_t nx = 64u, ny = 64u, ng = nx * ny, m = 16384u, b = 16u;
        id<MTLBuffer> bx = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> by = mk_shared(dev, (size_t)m * 4u);
        id<MTLBuffer> bc = mk_shared(dev, (size_t)b * m * 8u);
        id<MTLBuffer> bf = mk_shared(dev, (size_t)b * ng * 8u);
        id<MTLBuffer> bo_f = mk_shared(dev, (size_t)b * ng * 8u);
        id<MTLBuffer> bo_c = mk_shared(dev, (size_t)m * 8u);
        for (uint32_t j = 0u; j < m; j++) {
            ((float *)bx.contents)[j] = rng_f(&rng, -pi, pi);
            ((float *)by.contents)[j] = rng_f(&rng, -pi, pi);
        }
        for (size_t i = 0u; i < (size_t)b * m * 2u; i++)
            ((float *)bc.contents)[i] = rng_f(&rng, -1.0, 1.0);
        for (size_t i = 0u; i < (size_t)b * ng * 2u; i++)
            ((float *)bf.contents)[i] = rng_f(&rng, -1.0, 1.0);

        float *ref_f = (float *)xmalloc((size_t)b * ng * 8u);
        float *ref_c = (float *)xmalloc((size_t)m * 8u);
        CHECK(bm_cpu_nufft_type1_2d_c32((const float *)bx.contents,
                                        (const float *)by.contents,
                                        (const float *)bc.contents, m, nx, ny,
                                        b, BM_NUFFT_SIGN_POS, ref_f, NULL,
                                        NULL) == BM_OK,
              "het ref t1");
        CHECK(bm_cpu_nufft_type2_2d_c32((const float *)bx.contents,
                                        (const float *)by.contents,
                                        (const float *)bf.contents, m, nx, ny,
                                        1u, BM_NUFFT_SIGN_NEG, ref_c, NULL,
                                        NULL) == BM_OK,
              "het ref t2 b==1");

        const float splits[3] = {0.01f, 0.50f, 0.99f};
        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_nufft_set_split(het, splits[si]) == BM_OK,
                  "set_split %.2f", splits[si]);
            bm_nufft_info info1, info2;
            memset(bo_f.contents, 0, (size_t)b * ng * 8u);
            CHECK(bm_gpu_nufft_type1_2d_c32(het, mb(bx, 0u), mb(by, 0u),
                                            mb(bc, 0u), m, nx, ny, b,
                                            BM_NUFFT_SIGN_POS, mb(bo_f, 0u),
                                            NULL, &info1) == BM_OK,
                  "het t1 split=%.2f", splits[si]);
            CHECK(rel_l2_c32((const float *)bo_f.contents, ref_f,
                             (size_t)b * ng) < 1e-5,
                  "het t1 split=%.2f parity", splits[si]);
            CHECK(info1.gpu_items + info1.cpu_items == b,
                  "het t1 split=%.2f items sum=%u", splits[si],
                  info1.gpu_items + info1.cpu_items);

            // B == 1 Type-2 M-split on strict 128B boundaries!
            memset(bo_c.contents, 0, (size_t)m * 8u);
            CHECK(bm_gpu_nufft_type2_2d_c32(het, mb(bx, 0u), mb(by, 0u),
                                            mb(bf, 0u), m, nx, ny, 1u,
                                            BM_NUFFT_SIGN_NEG, mb(bo_c, 0u),
                                            NULL, &info2) == BM_OK,
                  "het t2 b==1 split=%.2f", splits[si]);
            CHECK(rel_l2_c32((const float *)bo_c.contents, ref_c, m) < 1e-5,
                  "het t2 b==1 split=%.2f parity", splits[si]);
            CHECK(info2.gpu_items + info2.cpu_items == m,
                  "het t2 b==1 split=%.2f M sum=%u", splits[si],
                  info2.gpu_items + info2.cpu_items);
            CHECK((info2.gpu_items % 16u) == 0u,
                  "het t2 b==1 split=%.2f 128B aligned gpu_m=%u", splits[si],
                  info2.gpu_items);
        }

        // True 66-call steady info == NULL recalibration test!
        CHECK(bm_gpu_nufft_set_split(het, 0.0f) == BM_OK, "reset adaptive");
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_nufft_type1_2d_c32(het, mb(bx, 0u), mb(by, 0u),
                                            mb(bc, 0u), m, nx, ny, b,
                                            BM_NUFFT_SIGN_POS, mb(bo_f, 0u),
                                            NULL, NULL) == BM_OK,
                  "het 66-call #%d", call);
            if (call == 0 || call == 31 || call == 64 || call == 65) {
                CHECK(rel_l2_c32((const float *)bo_f.contents, ref_f,
                                 (size_t)b * ng) < 1e-5,
                      "het 66-call #%d parity", call);
            }
        }

        // Also test CZT non-aligned prime slice (N=997, B=16 -> clean fallback)
        // and aligned slice (N=1024, B=16 -> true split) at 0.50f!
        CHECK(bm_gpu_nufft_set_split(het, 0.50f) == BM_OK, "split 0.50 czt");
        const uint32_t czt_ns[2] = {997u, 1024u};
        for (int ci = 0; ci < 2; ci++) {
            uint32_t n = czt_ns[ci];
            id<MTLBuffer> cx = mk_shared(dev, (size_t)b * n * 8u);
            id<MTLBuffer> co = mk_shared(dev, (size_t)b * n * 8u);
            for (size_t i = 0u; i < (size_t)b * n * 2u; i++)
                ((float *)cx.contents)[i] = rng_f(&rng, -1.0, 1.0);
            float wr = (float)cos(-2.0 * pi / (double)n);
            float wi = (float)sin(-2.0 * pi / (double)n);
            float *ref_y = (float *)xmalloc((size_t)b * n * 8u);
            CHECK(bm_cpu_nufft_czt_c32((const float *)cx.contents, n, n, b,
                                       1.0f, 0.0f, wr, wi, ref_y, NULL,
                                       NULL) == BM_OK,
                  "het czt ref n=%u", n);
            bm_nufft_info cinfo;
            CHECK(bm_gpu_nufft_czt_c32(het, mb(cx, 0u), n, n, b, 1.0f, 0.0f, wr,
                                       wi, mb(co, 0u), NULL, &cinfo) == BM_OK,
                  "het czt n=%u", n);
            CHECK(rel_l2_c32((const float *)co.contents, ref_y,
                             (size_t)b * n) < 1e-5,
                  "het czt n=%u parity", n);
            if (n == 1024u) {
                CHECK(cinfo.gpu_items > 0u && cinfo.cpu_items > 0u,
                      "het czt aligned split gpu=%u cpu=%u", cinfo.gpu_items,
                      cinfo.cpu_items);
            }
            free(ref_y);
        }

        // Also test recon_2d batched HETERO at 0.50f
        {
            const uint32_t rnx = 32u, rny = 32u, rm = 2048u, rb = 8u;
            id<MTLBuffer> rx = mk_shared(dev, (size_t)rm * 4u);
            id<MTLBuffer> ry = mk_shared(dev, (size_t)rm * 4u);
            id<MTLBuffer> rym = mk_shared(dev, (size_t)rb * rm * 8u);
            id<MTLBuffer> rxo = mk_shared(dev, (size_t)rb * rnx * rny * 8u);
            for (uint32_t j = 0u; j < rm; j++) {
                ((float *)rx.contents)[j] = rng_f(&rng, -pi, pi);
                ((float *)ry.contents)[j] = rng_f(&rng, -pi, pi);
            }
            for (size_t i = 0u; i < (size_t)rb * rm * 2u; i++)
                ((float *)rym.contents)[i] = rng_f(&rng, -1.0, 1.0);
            float *ref_rx = (float *)xmalloc((size_t)rb * rnx * rny * 8u);
            bm_nufft_recon_params rp = {0u, 8u, BM_NUFFT_FLAG_RECON_FIXED_ITERS,
                                        6u, 8u, 1e-2f, 0.0f, 0u};
            CHECK(bm_cpu_nufft_recon_2d_c32((const float *)rx.contents,
                                            (const float *)ry.contents,
                                            (const float *)rym.contents, NULL,
                                            rm, rnx, rny, rb, BM_NUFFT_SIGN_NEG,
                                            ref_rx, NULL, &rp, NULL) == BM_OK,
                  "het rec ref");
            bm_nufft_info rinfo;
            CHECK(bm_gpu_nufft_recon_2d_c32(
                      het, mb(rx, 0u), mb(ry, 0u), mb(rym, 0u), mb_null(), rm,
                      rnx, rny, rb, BM_NUFFT_SIGN_NEG, mb(rxo, 0u), mb_null(),
                      &rp, &rinfo) == BM_OK,
                  "het rec");
            CHECK(rel_l2_c32((const float *)rxo.contents, ref_rx,
                             (size_t)rb * rnx * rny) < 5e-5,
                  "het rec parity");
            CHECK(rinfo.gpu_items > 0u && rinfo.cpu_items > 0u,
                  "het rec split gpu=%u cpu=%u", rinfo.gpu_items,
                  rinfo.cpu_items);
            free(ref_rx);
        }

        free(ref_f);
        free(ref_c);
    }

    bm_gpu_nufft_free(het);
}

// ---------------------------------------------------------------------------
// 4-Caller Shared-Handle GPU & HETERO TSan Stress
// ---------------------------------------------------------------------------

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    bm_gpu_nufft *eng_gpu;
    bm_gpu_nufft *eng_het;
    uint32_t tid;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *arg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)arg;
    @autoreleasepool {
        uint64_t rng = 0x163E0000ull + (uint64_t)a->tid * 3571ull;
        const double pi = 3.14159265358979323846;
        const uint32_t m = 512u, nx = 32u, ny = 32u, b = 4u;
        id<MTLBuffer> bx = mk_shared(a->dev, (size_t)m * 4u);
        id<MTLBuffer> by = mk_shared(a->dev, (size_t)m * 4u);
        id<MTLBuffer> bc = mk_shared(a->dev, (size_t)b * m * 8u);
        id<MTLBuffer> bf = mk_shared(a->dev, (size_t)b * nx * ny * 8u);
        id<MTLBuffer> bo = mk_shared(a->dev, (size_t)b * nx * ny * 8u);
        id<MTLBuffer> bc_out = mk_shared(a->dev, (size_t)b * m * 8u);
        for (uint32_t j = 0u; j < m; j++) {
            ((float *)bx.contents)[j] = rng_f(&rng, -pi, pi);
            ((float *)by.contents)[j] = rng_f(&rng, -pi, pi);
        }
        for (size_t i = 0u; i < (size_t)b * m * 2u; i++)
            ((float *)bc.contents)[i] = rng_f(&rng, -1.0, 1.0);
        for (size_t i = 0u; i < (size_t)b * nx * ny * 2u; i++)
            ((float *)bf.contents)[i] = rng_f(&rng, -1.0, 1.0);

        float wr = (float)cos(-2.0 * pi / 257.0);
        float wi = (float)sin(-2.0 * pi / 257.0);
        bm_nufft_recon_params rp = {0u, 6u, BM_NUFFT_FLAG_RECON_FIXED_ITERS,
                                    4u, 6u, 1e-2f, 0.0f, 0u};

        for (int it = 0; it < 4; it++) {
            bm_gpu_nufft *e = ((it + (int)a->tid) & 1) ? a->eng_het : a->eng_gpu;
            bm_nufft_info info;
            bm_nufft_info *ip = (it & 1) ? &info : NULL;
            if (bm_gpu_nufft_type1_2d_c32(e, mb(bx, 0u), mb(by, 0u), mb(bc, 0u),
                                          m, nx, ny, b, BM_NUFFT_SIGN_POS,
                                          mb(bo, 0u), NULL, ip) != BM_OK)
                a->fails++;
            if (bm_gpu_nufft_type2_2d_c32(e, mb(bx, 0u), mb(by, 0u), mb(bf, 0u),
                                          m, nx, ny, b, BM_NUFFT_SIGN_NEG,
                                          mb(bc_out, 0u), NULL, ip) != BM_OK)
                a->fails++;
            if (bm_gpu_nufft_czt_c32(e, mb(bc, 0u), 257u, 257u, b, 1.0f, 0.0f,
                                     wr, wi, mb(bc_out, 0u), NULL, ip) != BM_OK)
                a->fails++;
            if (bm_gpu_nufft_recon_2d_c32(e, mb(bx, 0u), mb(by, 0u), mb(bc, 0u),
                                          mb_null(), m, 16u, 16u, 2u,
                                          BM_NUFFT_SIGN_NEG, mb(bo, 0u),
                                          mb_null(), &rp, ip) != BM_OK)
                a->fails++;
        }
    }
    return NULL;
}

static void test_hw_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_nufft *eng_gpu = NULL, *eng_het = NULL;
    char msg[256] = "";
    REQUIRE(bm_gpu_nufft_create((__bridge void *)dev, (__bridge void *)q,
                                BM_NUFFT_GPU, &eng_gpu, msg,
                                sizeof msg) == BM_OK,
            "tsan gpu create: %s", msg);
    REQUIRE(bm_gpu_nufft_create((__bridge void *)dev, (__bridge void *)q,
                                BM_NUFFT_HETERO, &eng_het, msg,
                                sizeof msg) == BM_OK,
            "tsan het create: %s", msg);

    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].dev = dev;
        args[i].eng_gpu = eng_gpu;
        args[i].eng_het = eng_het;
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "hw tsan thread %u fails=%d", i,
              args[i].fails);
    }

    bm_gpu_nufft_free(eng_gpu);
    bm_gpu_nufft_free(eng_het);
}

static void test_cpu_audit_hardening(void)
{
    // 1. 2D Type-3 rejects type3_nf_x > BM_NUFFT_MAX_TYPE3_2D (e.g. 8192)
    float x[8] = {-1.0f, -0.5f, 0.0f, 0.5f, 1.0f, -0.25f, 0.25f, 0.75f};
    float y[8] = {0.5f, -0.5f, 0.25f, -0.25f, 0.0f, 0.75f, -0.75f, 0.1f};
    float c[16] = {1, 0, -1, 0.5f, 0.25f, -0.5f, 2, 1,
                   0.5f, -0.25f, 1, 1, -0.5f, 0.75f, 0.1f, -0.2f};
    float out[64] = {0};
    bm_nufft_params p = {0};
    p.type3_nf_x = 8192u;
    CHECK(bm_cpu_nufft_type3_2d_c32(x, y, c, 8u, x, y, 8u, 1u,
                                    BM_NUFFT_SIGN_POS, out, &p, NULL) ==
              BM_ERR_RANGE,
          "cpu type3 2d rejects nf_x > 4096");

    // 2. Extreme finite coordinates (1e9, 1e15, 1e25, 3.4e38f) stay finite on CPU
    float x_ext[4] = {1.0e9f, -1.0e15f, 1.0e25f, 3.4e38f};
    float f_ext[32] = {0};
    CHECK(bm_cpu_nufft_type1_1d_c32(x_ext, c, 4u, 16u, 1u, BM_NUFFT_SIGN_POS,
                                    f_ext, NULL, NULL) == BM_OK,
          "cpu type1 extreme finite coords");
    for (size_t i = 0u; i < 32u; i++) {
        CHECK(isfinite(f_ext[i]), "cpu type1 extreme finite output[%zu]", i);
    }

    // 3. Per-batch shifted Type-3 succeeds on CPU (union box would exceed cap!)
    float xb[8] = {-10000.0f, -9999.0f, -9998.0f, -9997.0f,
                   9997.0f,   9998.0f,  9999.0f,  10000.0f};
    float sb[8] = {-2000.0f, -1999.0f, -1998.0f, -1997.0f,
                   1997.0f,  1998.0f,  1999.0f,  2000.0f};
    bm_nufft_params pp = {0};
    pp.flags = BM_NUFFT_FLAG_PER_BATCH_COORDS;
    CHECK(bm_cpu_nufft_type3_1d_c32(xb, c, 4u, sb, 4u, 2u, BM_NUFFT_SIGN_POS,
                                    out, &pp, NULL) == BM_OK,
          "cpu type3 per-batch widely shifted boxes");

    // 4. Shifted extreme constant Type-3 domain (2.5e38f) succeeds cleanly
    float xhi[4] = {2.5e38f, 2.5e38f, 2.5e38f, 2.5e38f};
    float shi[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    CHECK(bm_cpu_nufft_type3_1d_c32(xhi, c, 4u, shi, 4u, 1u, BM_NUFFT_SIGN_POS,
                                    out, NULL, NULL) == BM_OK,
          "cpu type3 constant 2.5e38f domain");
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_nufft *eng_gpu = NULL, *eng_het = NULL;
    char msg[256] = "";
    REQUIRE(bm_gpu_nufft_create((__bridge void *)dev, (__bridge void *)q,
                                BM_NUFFT_GPU, &eng_gpu, msg,
                                sizeof msg) == BM_OK,
            "hardening gpu create: %s", msg);
    REQUIRE(bm_gpu_nufft_create((__bridge void *)dev, (__bridge void *)q,
                                BM_NUFFT_HETERO, &eng_het, msg,
                                sizeof msg) == BM_OK,
            "hardening het create: %s", msg);

    // 1. Extreme finite coordinates (1e9, -1e9, 1e25, 3.4e38f) match CPU on GPU,
    //    and 1e15 stays finite with BM_OK across CPU & GPU!
    {
        float x_ext[4] = {1.0e9f, -1.0e9f, 1.0e25f, 3.4e38f};
        float c_ext[8] = {1.0f, 0.25f, -0.5f, 1.5f, 0.75f, -0.25f, -1.0f, 0.5f};
        float f_cpu[32] = {0}, c_cpu[8] = {0};
        REQUIRE(bm_cpu_nufft_type1_1d_c32(x_ext, c_ext, 4u, 16u, 1u,
                                          BM_NUFFT_SIGN_POS, f_cpu, NULL,
                                          NULL) == BM_OK,
                "hw extreme cpu t1");
        REQUIRE(bm_cpu_nufft_type2_1d_c32(x_ext, f_cpu, 4u, 16u, 1u,
                                          BM_NUFFT_SIGN_NEG, c_cpu, NULL,
                                          NULL) == BM_OK,
                "hw extreme cpu t2");
        id<MTLBuffer> bx = mk_shared_copy(dev, x_ext, sizeof x_ext);
        id<MTLBuffer> bc = mk_shared_copy(dev, c_ext, sizeof c_ext);
        id<MTLBuffer> bf = mk_shared(dev, sizeof f_cpu);
        id<MTLBuffer> bc2 = mk_shared(dev, sizeof c_cpu);
        CHECK(bm_gpu_nufft_type1_1d_c32(eng_gpu, mb(bx, 0u), mb(bc, 0u), 4u,
                                        16u, 1u, BM_NUFFT_SIGN_POS, mb(bf, 0u),
                                        NULL, NULL) == BM_OK,
              "gpu type1 extreme finite coords");
        CHECK(rel_l2_c32((const float *)bf.contents, f_cpu, 16u) < 2e-5,
              "gpu type1 extreme finite parity rel=%.3e",
              rel_l2_c32((const float *)bf.contents, f_cpu, 16u));
        CHECK(bm_gpu_nufft_type2_1d_c32(eng_gpu, mb(bx, 0u), mb(bf, 0u), 4u,
                                        16u, 1u, BM_NUFFT_SIGN_NEG, mb(bc2, 0u),
                                        NULL, NULL) == BM_OK,
              "gpu type2 extreme finite coords");
        CHECK(rel_l2_c32((const float *)bc2.contents, c_cpu, 4u) < 2e-5,
              "gpu type2 extreme finite parity rel=%.3e",
              rel_l2_c32((const float *)bc2.contents, c_cpu, 4u));

        // 1e15: beyond IEEE-754 double 1/(2pi) phase precision, verify BM_OK & finite
        float x_15[4] = {-1.0e15f, 1.0e15f, -3.5e15f, 3.5e15f};
        id<MTLBuffer> bx15 = mk_shared_copy(dev, x_15, sizeof x_15);
        CHECK(bm_gpu_nufft_type1_1d_c32(eng_gpu, mb(bx15, 0u), mb(bc, 0u), 4u,
                                        16u, 1u, BM_NUFFT_SIGN_POS, mb(bf, 0u),
                                        NULL, NULL) == BM_OK,
              "gpu type1 1e15 finite");
        const float *f15 = (const float *)bf.contents;
        for (size_t i = 0u; i < 32u; i++) {
            CHECK(isfinite(f15[i]), "gpu type1 1e15 out[%zu] finite", i);
        }
    }

    // 2. Type-3 constant 2.5e38f domain (no midpoint overflow!) matches CPU on GPU
    {
        float xhi[4] = {2.5e38f, 2.5e38f, 2.5e38f, 2.5e38f};
        float shi[4] = {1.0f, 1.0f, 1.0f, 1.0f};
        float c0[8] = {1.0f, 0.5f, -0.25f, 0.75f, 0.5f, -1.0f, 0.25f, 0.25f};
        float f_cpu[8] = {0};
        REQUIRE(bm_cpu_nufft_type3_1d_c32(xhi, c0, 4u, shi, 4u, 1u,
                                          BM_NUFFT_SIGN_POS, f_cpu, NULL,
                                          NULL) == BM_OK,
                "hw t3 2.5e38 cpu");
        id<MTLBuffer> bx = mk_shared_copy(dev, xhi, sizeof xhi);
        id<MTLBuffer> bs = mk_shared_copy(dev, shi, sizeof shi);
        id<MTLBuffer> bc = mk_shared_copy(dev, c0, sizeof c0);
        id<MTLBuffer> bf = mk_shared(dev, sizeof f_cpu);
        CHECK(bm_gpu_nufft_type3_1d_c32(eng_gpu, mb(bx, 0u), mb(bc, 0u), 4u,
                                        mb(bs, 0u), 4u, 1u, BM_NUFFT_SIGN_POS,
                                        mb(bf, 0u), NULL, NULL) == BM_OK,
              "gpu type3 constant 2.5e38f no midpoint overflow");
        CHECK(rel_l2_c32((const float *)bf.contents, f_cpu, 4u) < 2e-5,
              "gpu type3 2.5e38f parity rel=%.3e",
              rel_l2_c32((const float *)bf.contents, f_cpu, 4u));
    }

    // 3. Per-batch shifted Type-3 (Shared, Private, HETERO, and _encode) + 2D hint cap!
    {
        float xb[8] = {-10000.0f, -9999.0f, -9998.0f, -9997.0f,
                       9997.0f,   9998.0f,  9999.0f,  10000.0f};
        float sb[8] = {-2000.0f, -1999.0f, -1998.0f, -1997.0f,
                       1997.0f,  1998.0f,  1999.0f,  2000.0f};
        float cb[16] = {1, 0.2f, -0.5f, 0.3f, 0.7f, -0.1f, 0.4f, 0.9f,
                        -0.8f, 0.1f, 0.6f, -0.4f, 0.2f, 0.5f, -0.3f, 0.7f};
        float f_cpu[16] = {0}, f_priv[16] = {0};
        bm_nufft_params pp = {0};
        pp.flags = BM_NUFFT_FLAG_PER_BATCH_COORDS;
        REQUIRE(bm_cpu_nufft_type3_1d_c32(xb, cb, 4u, sb, 4u, 2u,
                                          BM_NUFFT_SIGN_POS, f_cpu, &pp,
                                          NULL) == BM_OK,
                "hw pbc t3 cpu");
        id<MTLBuffer> bx = mk_shared_copy(dev, xb, sizeof xb);
        id<MTLBuffer> bs = mk_shared_copy(dev, sb, sizeof sb);
        id<MTLBuffer> bc = mk_shared_copy(dev, cb, sizeof cb);
        id<MTLBuffer> bf = mk_shared(dev, sizeof f_cpu);
        CHECK(bm_gpu_nufft_type3_1d_c32(eng_gpu, mb(bx, 0u), mb(bc, 0u), 4u,
                                        mb(bs, 0u), 4u, 2u, BM_NUFFT_SIGN_POS,
                                        mb(bf, 0u), &pp, NULL) == BM_OK,
              "gpu type3 pbc shifted boxes shared");
        CHECK(rel_l2_c32((const float *)bf.contents, f_cpu, 8u) < 5e-5,
              "gpu type3 pbc shifted parity rel=%.3e",
              rel_l2_c32((const float *)bf.contents, f_cpu, 8u));
        CHECK(bm_gpu_nufft_type3_1d_c32(eng_het, mb(bx, 0u), mb(bc, 0u), 4u,
                                        mb(bs, 0u), 4u, 2u, BM_NUFFT_SIGN_POS,
                                        mb(bf, 0u), &pp, NULL) == BM_OK,
              "hetero type3 pbc shifted boxes");
        CHECK(rel_l2_c32((const float *)bf.contents, f_cpu, 8u) < 5e-5,
              "hetero type3 pbc shifted parity rel=%.3e",
              rel_l2_c32((const float *)bf.contents, f_cpu, 8u));

        // Private-buffer per-batch shifted Type-3
        id<MTLBuffer> px = mk_private(dev, q, xb, sizeof xb);
        id<MTLBuffer> ps = mk_private(dev, q, sb, sizeof sb);
        id<MTLBuffer> pc = mk_private(dev, q, cb, sizeof cb);
        id<MTLBuffer> pf = mk_private(dev, q, NULL, sizeof f_cpu);
        CHECK(bm_gpu_nufft_type3_1d_c32(eng_gpu, mb(px, 0u), mb(pc, 0u), 4u,
                                        mb(ps, 0u), 4u, 2u, BM_NUFFT_SIGN_POS,
                                        mb(pf, 0u), &pp, NULL) == BM_OK,
              "gpu type3 pbc shifted boxes private");
        read_private(dev, q, pf, f_priv, sizeof f_priv);
        CHECK(rel_l2_c32(f_priv, f_cpu, 8u) < 5e-5,
              "gpu type3 pbc private parity rel=%.3e",
              rel_l2_c32(f_priv, f_cpu, 8u));

        // 2D Type-3 rejects type3_nf_x > 4096 in sync and _encode
        bm_nufft_params bad2d = {0};
        bad2d.type3_nf_x = 8192u;
        CHECK(bm_gpu_nufft_type3_2d_c32(eng_gpu, mb(bx, 0u), mb(bx, 0u),
                                        mb(bc, 0u), 4u, mb(bs, 0u), mb(bs, 0u),
                                        4u, 1u, BM_NUFFT_SIGN_POS, mb(bf, 0u),
                                        &bad2d, NULL) == BM_ERR_RANGE,
              "gpu sync type3 2d rejects nf_x > 4096");
        id<MTLCommandBuffer> cmd = [q commandBuffer];
        CHECK(bm_gpu_nufft_type3_2d_c32_encode(
                  eng_gpu, (__bridge void *)cmd, mb(bx, 0u), mb(bx, 0u),
                  mb(bc, 0u), 4u, mb(bs, 0u), mb(bs, 0u), 4u, 1u,
                  BM_NUFFT_SIGN_POS, mb(bf, 0u), &bad2d, mb_null()) ==
                  BM_ERR_RANGE,
              "gpu encode type3 2d rejects nf_x > 4096");
    }

    // 4. Private-buffer NONFINITE > RANGE on Type-3 and CZT
    {
        float x_huge[4] = {-1e5f, 1e5f, -5e4f, 5e4f};
        float s_huge[4] = {-1e5f, 1e5f, -5e4f, 5e4f};
        float c_nan[8] = {1.0f, 0.0f, NAN, 0.0f, 0.5f, 0.5f, -1.0f, 0.0f};
        id<MTLBuffer> px = mk_private(dev, q, x_huge, sizeof x_huge);
        id<MTLBuffer> ps = mk_private(dev, q, s_huge, sizeof s_huge);
        id<MTLBuffer> sx = mk_shared_copy(dev, x_huge, sizeof x_huge);
        id<MTLBuffer> ss = mk_shared_copy(dev, s_huge, sizeof s_huge);
        id<MTLBuffer> pc = mk_private(dev, q, c_nan, sizeof c_nan);
        id<MTLBuffer> pf = mk_private(dev, q, NULL, sizeof c_nan);
        CHECK(bm_gpu_nufft_type3_1d_c32(eng_gpu, mb(sx, 0u), mb(pc, 0u), 4u,
                                        mb(ss, 0u), 4u, 1u, BM_NUFFT_SIGN_POS,
                                        mb(pf, 0u), NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "type3 shared-coords + private NaN c_in -> NONFINITE > RANGE");
        CHECK(bm_gpu_nufft_type3_1d_c32(eng_gpu, mb(px, 0u), mb(pc, 0u), 4u,
                                        mb(ps, 0u), 4u, 1u, BM_NUFFT_SIGN_POS,
                                        mb(pf, 0u), NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "type3 private-coords + private NaN c_in -> NONFINITE > RANGE");

        // CZT private NaN x_in + spiral overflow -> NONFINITE > RANGE!
        float x_czt[128] = {0};
        x_czt[17] = NAN;
        id<MTLBuffer> pcz_in = mk_private(dev, q, x_czt, sizeof x_czt);
        id<MTLBuffer> pcz_out = mk_private(dev, q, NULL, sizeof x_czt);
        CHECK(bm_gpu_nufft_czt_c32(eng_gpu, mb(pcz_in, 0u), 64u, 64u, 1u, 1.0f,
                                   0.0f, 1.5f, 0.0f, mb(pcz_out, 0u), NULL,
                                   NULL) == BM_ERR_NONFINITE,
              "czt private NaN x_in + spiral overflow -> NONFINITE > RANGE");
    }

    // 5. 2D Reconstruction with nx=1025 (> 1024 -> nf2x=8192 > 4096 Bailey 2D FFT!)
    {
        const uint32_t nx = 1025u, ny = 16u, m = 256u;
        float *xh = (float *)xcalloc(m, sizeof(float));
        float *yh = (float *)xcalloc(m, sizeof(float));
        float *ym = (float *)xcalloc((size_t)m * 2u, sizeof(float));
        float *x_cpu = (float *)xcalloc((size_t)nx * ny * 2u, sizeof(float));
        uint64_t rng = 0x5163B8192ull;
        const double pi = 3.14159265358979323846;
        for (uint32_t j = 0u; j < m; j++) {
            xh[j] = (float)(pi * (2.0 * rng_u01(&rng) - 1.0));
            yh[j] = (float)(pi * (2.0 * rng_u01(&rng) - 1.0));
            ym[2u * j] = (float)(2.0 * rng_u01(&rng) - 1.0);
            ym[2u * j + 1u] = (float)(2.0 * rng_u01(&rng) - 1.0);
        }
        bm_nufft_recon_params rp = {0};
        rp.pm_iters = 1u;
        rp.cg_iters = 2u;
        rp.lambda = 1.0f;
        rp.flags = BM_NUFFT_FLAG_RECON_FIXED_ITERS;
        bm_nufft_info ic = {0}, ig = {0};
        REQUIRE(bm_cpu_nufft_recon_2d_c32(xh, yh, ym, NULL, m, nx, ny, 1u,
                                          BM_NUFFT_SIGN_NEG, x_cpu, NULL, &rp,
                                          &ic) == BM_OK,
                "cpu recon 2d nx=1025 (nf2x=8192)");
        id<MTLBuffer> bx = mk_shared_copy(dev, xh, (size_t)m * 4u);
        id<MTLBuffer> by = mk_shared_copy(dev, yh, (size_t)m * 4u);
        id<MTLBuffer> bym = mk_shared_copy(dev, ym, (size_t)m * 8u);
        id<MTLBuffer> bxo = mk_shared(dev, (size_t)nx * ny * 8u);
        CHECK(bm_gpu_nufft_recon_2d_c32(eng_gpu, mb(bx, 0u), mb(by, 0u),
                                        mb(bym, 0u), mb_null(), m, nx, ny, 1u,
                                        BM_NUFFT_SIGN_NEG, mb(bxo, 0u),
                                        mb_null(), &rp, &ig) == BM_OK,
              "gpu recon 2d nx=1025 (nf2x=8192 Bailey 2D FFT)");
        CHECK(rel_l2_c32((const float *)bxo.contents, x_cpu,
                         (size_t)nx * ny) < 5e-5,
              "gpu recon 2d nx=1025 parity rel=%.3e",
              rel_l2_c32((const float *)bxo.contents, x_cpu, (size_t)nx * ny));
        free(xh);
        free(yh);
        free(ym);
        free(x_cpu);
    }

    bm_gpu_nufft_free(eng_gpu);
    bm_gpu_nufft_free(eng_het);
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        test_validation_and_helpers();
        test_cpu_type1_and_type2();
        test_cpu_type3();
        test_cpu_czt();
        test_cpu_recon_2d();
        test_cpu_tsan();
        test_cpu_audit_hardening();
        if (g_fails != 0) {
            fprintf(stderr, "test_nufft: %d failure(s)\n", g_fails);
            return 1;
        }
        printf("test_nufft: PASS\n");
        return 0;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "test_nufft hw: no Metal device\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) {
            fprintf(stderr, "test_nufft hw: no command queue\n");
            return 1;
        }
        test_hw_parity(dev, q);
        test_hw_private_matrix(dev, q);
        test_hw_encode_single_cb(dev, q);
        test_hw_hetero_splits_and_recal(dev, q);
        test_hw_tsan(dev, q);
        test_hw_audit_hardening(dev, q);
    }
    if (g_fails != 0) {
        fprintf(stderr, "test_nufft hw: %d failure(s)\n", g_fails);
        return 1;
    }
    printf("test_nufft hw: PASS\n");
    return 0;
}
