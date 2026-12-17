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

#include <baremetal/spectral.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

// ---------------------------------------------------------------------------
// Pure-Double Independent Mathematical Reference Implementations
// ---------------------------------------------------------------------------

// Independent iterative radix-2 Cooley-Tukey FFT in pure double precision.
static void ref_fft1d_d(double *re, double *im, uint32_t n, int inv)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    double sign = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        double ang = sign * 2.0 * M_PI / (double)len;
        uint32_t half = len >> 1u;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t j = 0u; j < half; j++) {
                double th = ang * (double)j;
                double wr = cos(th), wi = sin(th);
                double vr = re[i + j + half] * wr - im[i + j + half] * wi;
                double vi = re[i + j + half] * wi + im[i + j + half] * wr;
                double ur = re[i + j], ui = im[i + j];
                re[i + j] = ur + vr;
                im[i + j] = ui + vi;
                re[i + j + half] = ur - vr;
                im[i + j + half] = ui - vi;
            }
        }
    }
    if (inv) {
        double s = 1.0 / (double)n;
        for (uint32_t i = 0u; i < n; i++) {
            re[i] *= s;
            im[i] *= s;
        }
    }
}

static void ref_fft2d_d(double *re, double *im, uint32_t ny, uint32_t nx,
                        int inv)
{
    for (uint32_t y = 0u; y < ny; y++) {
        ref_fft1d_d(re + (size_t)y * nx, im + (size_t)y * nx, nx, inv);
    }
    double *cr = (double *)malloc(ny * sizeof(double));
    double *ci = (double *)malloc(ny * sizeof(double));
    for (uint32_t x = 0u; x < nx; x++) {
        for (uint32_t y = 0u; y < ny; y++) {
            cr[y] = re[(size_t)y * nx + x];
            ci[y] = im[(size_t)y * nx + x];
        }
        ref_fft1d_d(cr, ci, ny, inv);
        for (uint32_t y = 0u; y < ny; y++) {
            re[(size_t)y * nx + x] = cr[y];
            im[(size_t)y * nx + x] = ci[y];
        }
    }
    free(cr);
    free(ci);
}

// Direct O(N^2) pure-double Chebyshev-Gauss-Lobatto DCT-I forward & inverse.
static void ref_cheb_fwd_d(const double *f, double *a, uint32_t m)
{
    double inv_m = 1.0 / (double)m;
    for (uint32_t k = 0u; k <= m; k++) {
        double sum = 0.5 * f[0] + 0.5 * ((k & 1u) ? -f[m] : f[m]);
        for (uint32_t j = 1u; j < m; j++) {
            sum += f[j] * cos(M_PI * (double)j * (double)k * inv_m);
        }
        double ck = (k == 0u || k == m) ? 1.0 : 2.0;
        a[k] = ck * inv_m * sum;
    }
}

static void ref_cheb_inv_d(const double *a, double *f, uint32_t m)
{
    double inv_m = 1.0 / (double)m;
    for (uint32_t j = 0u; j <= m; j++) {
        double sum = 0.0;
        for (uint32_t k = 0u; k <= m; k++) {
            sum += a[k] * cos(M_PI * (double)j * (double)k * inv_m);
        }
        f[j] = sum;
    }
}

static void ref_cheb_deriv_coeffs_d(const double *a, double *da, uint32_t m,
                                    double scale)
{
    // Exact three-term Chebyshev derivative recurrence in double precision:
    //   c_k * da[k] = da[k+2] + 2*(k+1)*a[k+1], c_0 = 2, c_k = 1 for k >= 1.
    //   (a[m] is already unhalved here: f = sum_{k=0}^m a_k T_k, wait:
    //    check our convention!)
    // In ref_cheb_fwd_d above, a[k] has c_k folded into it so
    // f(x) = sum_{k=0}^m a[k] T_k(x) directly. For this expansion:
    //   d/dx (sum_{k=0}^m a_k T_k) = sum_{k=0}^{m-1} b_k T_k
    // where b_m = 0, b_{m-1} = 2*m*a_m,
    // b_k = b_{k+2} + 2*(k+1)*a_{k+1} for k = m-2..1,
    // b_0 = 0.5 * (b_2 + 2*a_1).
    da[m] = 0.0;
    if (m >= 1u) da[m - 1u] = 2.0 * (double)m * a[m];
    for (int k = (int)m - 2; k >= 1; k--) {
        da[k] = da[k + 2] + 2.0 * (double)(k + 1) * a[k + 1];
    }
    if (m >= 2u) {
        da[0] = 0.5 * (da[2] + 2.0 * a[1]);
    } else if (m == 1u) {
        da[0] = a[1];
    }
    for (uint32_t k = 0u; k <= m; k++) da[k] *= scale;
}

static void ref_cheb_diff_1d_d(const double *in, double *out, uint32_t m,
                               uint32_t order, double len, int inverse)
{
    double *a = (double *)malloc((m + 1u) * sizeof(double));
    double *b = (double *)malloc((m + 1u) * sizeof(double));
    double *c = (double *)malloc((m + 1u) * sizeof(double));
    if (order == 0u) {
        if (inverse) {
            ref_cheb_inv_d(in, out, m);
        } else {
            ref_cheb_fwd_d(in, out, m);
        }
    } else {
        double sc = 2.0 / len;
        ref_cheb_fwd_d(in, a, m);
        ref_cheb_deriv_coeffs_d(a, b, m, sc);
        if (order == 1u) {
            ref_cheb_inv_d(b, out, m);
        } else {
            ref_cheb_deriv_coeffs_d(b, c, m, sc);
            ref_cheb_inv_d(c, out, m);
        }
    }
    free(a);
    free(b);
    free(c);
}

static void ref_cheb_diff_d(const bm_spectral_cheb_diff_desc *d,
                            const float *in, double *out)
{
    uint32_t nx = d->nx, ny = d->ny, B = d->batch;
    size_t plane = (size_t)ny * nx;
    int inv = (d->flags & BM_SPECTRAL_CHEB_INVERSE) != 0u;
    for (uint32_t b = 0u; b < B; b++) {
        const float *src = in + (size_t)b * plane;
        double *dst = out + (size_t)b * plane;
        if (d->axis == BM_SPECTRAL_CHEB_AXIS_X) {
            double *row_in = (double *)malloc(nx * sizeof(double));
            double *row_out = (double *)malloc(nx * sizeof(double));
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++)
                    row_in[x] = (double)src[(size_t)y * nx + x];
                ref_cheb_diff_1d_d(row_in, row_out, nx - 1u, d->order,
                                   (double)d->lx, inv);
                for (uint32_t x = 0u; x < nx; x++)
                    dst[(size_t)y * nx + x] = row_out[x];
            }
            free(row_in);
            free(row_out);
        } else if (d->axis == BM_SPECTRAL_CHEB_AXIS_Y) {
            double *col_in = (double *)malloc(ny * sizeof(double));
            double *col_out = (double *)malloc(ny * sizeof(double));
            for (uint32_t x = 0u; x < nx; x++) {
                for (uint32_t y = 0u; y < ny; y++)
                    col_in[y] = (double)src[(size_t)y * nx + x];
                ref_cheb_diff_1d_d(col_in, col_out, ny - 1u, d->order,
                                   (double)d->ly, inv);
                for (uint32_t y = 0u; y < ny; y++)
                    dst[(size_t)y * nx + x] = col_out[y];
            }
            free(col_in);
            free(col_out);
        } else {
            double *row_in = (double *)malloc(nx * sizeof(double));
            double *row_out = (double *)malloc(nx * sizeof(double));
            double *col_in = (double *)malloc(ny * sizeof(double));
            double *col_out = (double *)malloc(ny * sizeof(double));
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++)
                    row_in[x] = (double)src[(size_t)y * nx + x];
                ref_cheb_diff_1d_d(row_in, row_out, nx - 1u, 2u,
                                   (double)d->lx, 0);
                for (uint32_t x = 0u; x < nx; x++)
                    dst[(size_t)y * nx + x] = row_out[x];
            }
            for (uint32_t x = 0u; x < nx; x++) {
                for (uint32_t y = 0u; y < ny; y++)
                    col_in[y] = (double)src[(size_t)y * nx + x];
                ref_cheb_diff_1d_d(col_in, col_out, ny - 1u, 2u,
                                   (double)d->ly, 0);
                for (uint32_t y = 0u; y < ny; y++)
                    dst[(size_t)y * nx + x] += col_out[y];
            }
            free(row_in);
            free(row_out);
            free(col_in);
            free(col_out);
        }
    }
}

// Independent dense Gaussian-elimination pure-double Chebyshev-Tau reference
// solver for (-d^2/dx^2 + lam) u = f, u(+-1) = 0 on [-1, 1] in T_k basis!
static void ref_cheb_tau_dense_d(const double *b, double *a, uint32_t m,
                                 double lam)
{
    uint32_t n = m + 1u;
    double *A = (double *)calloc((size_t)n * n, sizeof(double));
    double *rhs = (double *)calloc(n, sizeof(double));
    // Build exact D2 matrix in Chebyshev coefficient space by differentiating
    // each basis polynomial T_j twice.
    double *ej = (double *)calloc(n, sizeof(double));
    double *d1 = (double *)calloc(n, sizeof(double));
    double *d2 = (double *)calloc(n, sizeof(double));
    for (uint32_t j = 0u; j < n; j++) {
        ej[j] = 1.0;
        ref_cheb_deriv_coeffs_d(ej, d1, m, 1.0);
        ref_cheb_deriv_coeffs_d(d1, d2, m, 1.0);
        ej[j] = 0.0;
        for (uint32_t k = 0u; k <= m - 2u; k++) {
            A[(size_t)k * n + j] = -d2[k] + (k == j ? lam : 0.0);
        }
        // Row m-1: u(+1) = sum a_j = 0
        A[(size_t)(m - 1u) * n + j] = 1.0;
        // Row m:   u(-1) = sum (-1)^j a_j = 0
        A[(size_t)m * n + j] = (j & 1u) ? -1.0 : 1.0;
    }
    for (uint32_t k = 0u; k <= m - 2u; k++) rhs[k] = b[k];
    rhs[m - 1u] = 0.0;
    rhs[m] = 0.0;

    // Partial-pivoting Gaussian elimination
    for (uint32_t p = 0u; p < n; p++) {
        uint32_t piv = p;
        double mx = fabs(A[(size_t)p * n + p]);
        for (uint32_t r = p + 1u; r < n; r++) {
            double v = fabs(A[(size_t)r * n + p]);
            if (v > mx) { mx = v; piv = r; }
        }
        if (piv != p) {
            for (uint32_t c = p; c < n; c++) {
                double t = A[(size_t)p * n + c];
                A[(size_t)p * n + c] = A[(size_t)piv * n + c];
                A[(size_t)piv * n + c] = t;
            }
            double t = rhs[p]; rhs[p] = rhs[piv]; rhs[piv] = t;
        }
        double diag = A[(size_t)p * n + p];
        for (uint32_t r = p + 1u; r < n; r++) {
            double f = A[(size_t)r * n + p] / diag;
            for (uint32_t c = p + 1u; c < n; c++) {
                A[(size_t)r * n + c] -= f * A[(size_t)p * n + c];
            }
            rhs[r] -= f * rhs[p];
        }
    }
    for (int r = (int)n - 1; r >= 0; r--) {
        double s = rhs[r];
        for (uint32_t c = (uint32_t)r + 1u; c < n; c++) {
            s -= A[(size_t)r * n + c] * a[c];
        }
        a[r] = s / A[(size_t)r * n + (uint32_t)r];
    }
    free(A);
    free(rhs);
    free(ej);
    free(d1);
    free(d2);
}

static void ref_poisson2d_d(const bm_spectral_poisson2d_desc *d,
                            const float *rhs, double *u_out)
{
    uint32_t ny = d->ny, nx = d->nx, B = d->batch;
    size_t plane = (size_t)ny * nx;
    int dealias = (d->flags & BM_SPECTRAL_POISSON_DEALIAS) != 0u;
    double alpha = (double)d->alpha;
    double dkx = 2.0 * M_PI / (double)d->lx;
    double dky = 2.0 * M_PI / (double)d->ly;

    if (d->domain == BM_SPECTRAL_DOMAIN_PERIODIC_2D) {
        double *re = (double *)malloc(plane * sizeof(double));
        double *im = (double *)malloc(plane * sizeof(double));
        uint32_t cut_x = nx / 3u, cut_y = ny / 3u;
        for (uint32_t b = 0u; b < B; b++) {
            const float *src = rhs + (size_t)b * plane;
            double *dst = u_out + (size_t)b * plane;
            for (size_t i = 0u; i < plane; i++) {
                re[i] = (double)src[i];
                im[i] = 0.0;
            }
            ref_fft2d_d(re, im, ny, nx, 0);
            for (uint32_t y = 0u; y < ny; y++) {
                int32_t ky_i = (y <= ny / 2u) ? (int32_t)y : (int32_t)y - (int32_t)ny;
                double ky = (double)ky_i * dky;
                for (uint32_t x = 0u; x < nx; x++) {
                    int32_t kx_i = (x <= nx / 2u) ? (int32_t)x : (int32_t)x - (int32_t)nx;
                    double kx = (double)kx_i * dkx;
                    size_t idx = (size_t)y * nx + x;
                    if (dealias &&
                        ((uint32_t)abs(kx_i) > cut_x ||
                         (uint32_t)abs(ky_i) > cut_y)) {
                        re[idx] = 0.0;
                        im[idx] = 0.0;
                        continue;
                    }
                    double denom = alpha + kx * kx + ky * ky;
                    if (denom == 0.0) {
                        re[idx] = 0.0;
                        im[idx] = 0.0;
                    } else {
                        re[idx] /= denom;
                        im[idx] /= denom;
                    }
                }
            }
            ref_fft2d_d(re, im, ny, nx, 1);
            for (size_t i = 0u; i < plane; i++) dst[i] = re[i];
        }
        free(re);
        free(im);
    } else {
        // Mixed Chebyshev-Fourier: periodic in Y (ny), Dirichlet Chebyshev in X (nx = M + 1)
        uint32_t m = nx - 1u;
        double hx = 0.5 * (double)d->lx;
        double hx2 = hx * hx;
        uint32_t cut_y = ny / 3u;
        double *re = (double *)malloc(plane * sizeof(double));
        double *im = (double *)malloc(plane * sizeof(double));
        double *col_r = (double *)malloc(ny * sizeof(double));
        double *col_i = (double *)malloc(ny * sizeof(double));
        double *fr = (double *)malloc(nx * sizeof(double));
        double *fi = (double *)malloc(nx * sizeof(double));
        double *ar = (double *)malloc(nx * sizeof(double));
        double *ai = (double *)malloc(nx * sizeof(double));
        double *ur = (double *)malloc(nx * sizeof(double));
        double *ui = (double *)malloc(nx * sizeof(double));
        for (uint32_t b = 0u; b < B; b++) {
            const float *src = rhs + (size_t)b * plane;
            double *dst = u_out + (size_t)b * plane;
            // Forward FFT along Y for each x
            for (uint32_t x = 0u; x < nx; x++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    col_r[y] = (double)src[(size_t)y * nx + x];
                    col_i[y] = 0.0;
                }
                ref_fft1d_d(col_r, col_i, ny, 0);
                for (uint32_t y = 0u; y < ny; y++) {
                    re[(size_t)y * nx + x] = col_r[y];
                    im[(size_t)y * nx + x] = col_i[y];
                }
            }
            // Solve Chebyshev-Tau ODE per Fourier y-mode
            for (uint32_t y = 0u; y < ny; y++) {
                int32_t ky_i = (y <= ny / 2u) ? (int32_t)y : (int32_t)y - (int32_t)ny;
                if (dealias && (uint32_t)abs(ky_i) > cut_y) {
                    for (uint32_t x = 0u; x < nx; x++) {
                        re[(size_t)y * nx + x] = 0.0;
                        im[(size_t)y * nx + x] = 0.0;
                    }
                    continue;
                }
                double ky = (double)ky_i * dky;
                double lam = hx2 * (alpha + ky * ky);
                for (uint32_t x = 0u; x < nx; x++) {
                    fr[x] = re[(size_t)y * nx + x] * hx2;
                    fi[x] = im[(size_t)y * nx + x] * hx2;
                }
                ref_cheb_fwd_d(fr, ar, m);
                ref_cheb_fwd_d(fi, ai, m);
                ref_cheb_tau_dense_d(ar, ur, m, lam);
                ref_cheb_tau_dense_d(ai, ui, m, lam);
                ref_cheb_inv_d(ur, fr, m);
                ref_cheb_inv_d(ui, fi, m);
                for (uint32_t x = 0u; x < nx; x++) {
                    re[(size_t)y * nx + x] = fr[x];
                    im[(size_t)y * nx + x] = fi[x];
                }
            }
            // Inverse FFT along Y
            for (uint32_t x = 0u; x < nx; x++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    col_r[y] = re[(size_t)y * nx + x];
                    col_i[y] = im[(size_t)y * nx + x];
                }
                ref_fft1d_d(col_r, col_i, ny, 1);
                for (uint32_t y = 0u; y < ny; y++) {
                    dst[(size_t)y * nx + x] = col_r[y];
                }
            }
        }
        free(re); free(im); free(col_r); free(col_i);
        free(fr); free(fi); free(ar); free(ai); free(ur); free(ui);
    }
}

// Pure-double reference for 2D Navier-Stokes IFRK4 + exact 2/3 dealiasing.
static void ref_ns2d_rhs_d(const double *wr, const double *wi, double *nr,
                           double *ni, uint32_t ny, uint32_t nx, double dkx,
                           double dky)
{
    size_t plane = (size_t)ny * nx;
    uint32_t cut_x = nx / 3u, cut_y = ny / 3u;
    double *uxr = (double *)calloc(plane, sizeof(double));
    double *uxi = (double *)calloc(plane, sizeof(double));
    double *uyr = (double *)calloc(plane, sizeof(double));
    double *uyi = (double *)calloc(plane, sizeof(double));
    double *wxr = (double *)calloc(plane, sizeof(double));
    double *wxi = (double *)calloc(plane, sizeof(double));
    double *wyr = (double *)calloc(plane, sizeof(double));
    double *wyi = (double *)calloc(plane, sizeof(double));

    for (uint32_t y = 0u; y < ny; y++) {
        int32_t ky_i = (y <= ny / 2u) ? (int32_t)y : (int32_t)y - (int32_t)ny;
        double ky = (double)ky_i * dky;
        for (uint32_t x = 0u; x < nx; x++) {
            int32_t kx_i = (x <= nx / 2u) ? (int32_t)x : (int32_t)x - (int32_t)nx;
            double kx = (double)kx_i * dkx;
            size_t idx = (size_t)y * nx + x;
            if ((uint32_t)abs(kx_i) > cut_x || (uint32_t)abs(ky_i) > cut_y)
                continue;
            double k2 = kx * kx + ky * ky;
            if (k2 == 0.0) continue;
            double pr = wr[idx] / k2, pi = wi[idx] / k2;
            // ux_hat = i*ky*psi_hat, uy_hat = -i*kx*psi_hat
            uxr[idx] = -ky * pi;
            uxi[idx] = ky * pr;
            uyr[idx] = kx * pi;
            uyi[idx] = -kx * pr;
            // wx_hat = i*kx*w_hat, wy_hat = i*ky*w_hat
            wxr[idx] = -kx * wi[idx];
            wxi[idx] = kx * wr[idx];
            wyr[idx] = -ky * wi[idx];
            wyi[idx] = ky * wr[idx];
        }
    }
    ref_fft2d_d(uxr, uxi, ny, nx, 1);
    ref_fft2d_d(uyr, uyi, ny, nx, 1);
    ref_fft2d_d(wxr, wxi, ny, nx, 1);
    ref_fft2d_d(wyr, wyi, ny, nx, 1);
    for (size_t i = 0u; i < plane; i++) {
        nr[i] = -(uxr[i] * wxr[i] + uyr[i] * wyr[i]);
        ni[i] = 0.0;
    }
    ref_fft2d_d(nr, ni, ny, nx, 0);
    for (uint32_t y = 0u; y < ny; y++) {
        int32_t ky_i = (y <= ny / 2u) ? (int32_t)y : (int32_t)y - (int32_t)ny;
        for (uint32_t x = 0u; x < nx; x++) {
            int32_t kx_i = (x <= nx / 2u) ? (int32_t)x : (int32_t)x - (int32_t)nx;
            size_t idx = (size_t)y * nx + x;
            if ((uint32_t)abs(kx_i) > cut_x || (uint32_t)abs(ky_i) > cut_y) {
                nr[idx] = 0.0;
                ni[idx] = 0.0;
            }
        }
    }
    free(uxr); free(uxi); free(uyr); free(uyi);
    free(wxr); free(wxi); free(wyr); free(wyi);
}

static void ref_ns2d_d(const bm_spectral_ns2d_desc *d, const float *w_in,
                       double *w_out, double *ux_out, double *uy_out)
{
    uint32_t ny = d->ny, nx = d->nx, B = d->batch;
    size_t plane = (size_t)ny * nx;
    double dkx = 2.0 * M_PI / (double)d->lx;
    double dky = 2.0 * M_PI / (double)d->ly;
    double dt = (double)d->dt, nu = (double)d->nu;

    double *wr = (double *)malloc(plane * sizeof(double));
    double *wi = (double *)malloc(plane * sizeof(double));
    double *k1r = (double *)malloc(plane * sizeof(double));
    double *k1i = (double *)malloc(plane * sizeof(double));
    double *k2r = (double *)malloc(plane * sizeof(double));
    double *k2i = (double *)malloc(plane * sizeof(double));
    double *k3r = (double *)malloc(plane * sizeof(double));
    double *k3i = (double *)malloc(plane * sizeof(double));
    double *k4r = (double *)malloc(plane * sizeof(double));
    double *k4i = (double *)malloc(plane * sizeof(double));
    double *tr = (double *)malloc(plane * sizeof(double));
    double *ti = (double *)malloc(plane * sizeof(double));
    double *eh = (double *)malloc(plane * sizeof(double));
    double *ef = (double *)malloc(plane * sizeof(double));

    for (uint32_t y = 0u; y < ny; y++) {
        int32_t ky_i = (y <= ny / 2u) ? (int32_t)y : (int32_t)y - (int32_t)ny;
        double ky = (double)ky_i * dky;
        for (uint32_t x = 0u; x < nx; x++) {
            int32_t kx_i = (x <= nx / 2u) ? (int32_t)x : (int32_t)x - (int32_t)nx;
            double kx = (double)kx_i * dkx;
            double k2 = kx * kx + ky * ky;
            size_t idx = (size_t)y * nx + x;
            eh[idx] = exp(-0.5 * nu * k2 * dt);
            ef[idx] = exp(-nu * k2 * dt);
        }
    }

    for (uint32_t b = 0u; b < B; b++) {
        const float *src = w_in + (size_t)b * plane;
        for (size_t i = 0u; i < plane; i++) { wr[i] = (double)src[i]; wi[i] = 0.0; }
        ref_fft2d_d(wr, wi, ny, nx, 0);
        for (uint32_t s = 0u; s < d->n_steps; s++) {
            ref_ns2d_rhs_d(wr, wi, k1r, k1i, ny, nx, dkx, dky);
            for (size_t i = 0u; i < plane; i++) {
                tr[i] = eh[i] * (wr[i] + 0.5 * dt * k1r[i]);
                ti[i] = eh[i] * (wi[i] + 0.5 * dt * k1i[i]);
            }
            ref_ns2d_rhs_d(tr, ti, k2r, k2i, ny, nx, dkx, dky);
            for (size_t i = 0u; i < plane; i++) {
                tr[i] = eh[i] * wr[i] + 0.5 * dt * k2r[i];
                ti[i] = eh[i] * wi[i] + 0.5 * dt * k2i[i];
            }
            ref_ns2d_rhs_d(tr, ti, k3r, k3i, ny, nx, dkx, dky);
            for (size_t i = 0u; i < plane; i++) {
                tr[i] = ef[i] * wr[i] + eh[i] * dt * k3r[i];
                ti[i] = ef[i] * wi[i] + eh[i] * dt * k3i[i];
            }
            ref_ns2d_rhs_d(tr, ti, k4r, k4i, ny, nx, dkx, dky);
            for (size_t i = 0u; i < plane; i++) {
                wr[i] = ef[i] * (wr[i] + (dt / 6.0) * k1r[i]) +
                        eh[i] * (dt / 3.0) * (k2r[i] + k3r[i]) +
                        (dt / 6.0) * k4r[i];
                wi[i] = ef[i] * (wi[i] + (dt / 6.0) * k1i[i]) +
                        eh[i] * (dt / 3.0) * (k2i[i] + k3i[i]) +
                        (dt / 6.0) * k4i[i];
            }
        }
        if (ux_out && uy_out) {
            for (uint32_t y = 0u; y < ny; y++) {
                int32_t ky_i = (y <= ny / 2u) ? (int32_t)y : (int32_t)y - (int32_t)ny;
                double ky = (double)ky_i * dky;
                for (uint32_t x = 0u; x < nx; x++) {
                    int32_t kx_i = (x <= nx / 2u) ? (int32_t)x : (int32_t)x - (int32_t)nx;
                    double kx = (double)kx_i * dkx;
                    size_t idx = (size_t)y * nx + x;
                    double k2 = kx * kx + ky * ky;
                    if (k2 == 0.0) {
                        tr[idx] = ti[idx] = k1r[idx] = k1i[idx] = 0.0;
                    } else {
                        double pr = wr[idx] / k2, pi = wi[idx] / k2;
                        tr[idx] = -ky * pi;
                        ti[idx] = ky * pr;
                        k1r[idx] = kx * pi;
                        k1i[idx] = -kx * pr;
                    }
                }
            }
            ref_fft2d_d(tr, ti, ny, nx, 1);
            ref_fft2d_d(k1r, k1i, ny, nx, 1);
            for (size_t i = 0u; i < plane; i++) {
                ux_out[(size_t)b * plane + i] = tr[i];
                uy_out[(size_t)b * plane + i] = k1r[i];
            }
        }
        ref_fft2d_d(wr, wi, ny, nx, 1);
        for (size_t i = 0u; i < plane; i++) w_out[(size_t)b * plane + i] = wr[i];
    }
    free(wr); free(wi); free(k1r); free(k1i); free(k2r); free(k2i);
    free(k3r); free(k3i); free(k4r); free(k4i); free(tr); free(ti);
    free(eh); free(ef);
}

// Pure-double reference for 2D Strang Split-Step Fourier NLS / Gross-Pitaevskii.
static void ref_nls2d_d(const bm_spectral_nls2d_desc *d, const float *psi_in,
                        const float *pot, double *psi_out)
{
    uint32_t ny = d->ny, nx = d->nx, B = d->batch;
    size_t plane = (size_t)ny * nx;
    double dkx = 2.0 * M_PI / (double)d->lx;
    double dky = 2.0 * M_PI / (double)d->ly;
    double dt = (double)d->dt, g = (double)d->g;
    double *re = (double *)malloc(plane * sizeof(double));
    double *im = (double *)malloc(plane * sizeof(double));
    double *kr = (double *)malloc(plane * sizeof(double));
    double *ki = (double *)malloc(plane * sizeof(double));

    for (uint32_t y = 0u; y < ny; y++) {
        int32_t ky_i = (y <= ny / 2u) ? (int32_t)y : (int32_t)y - (int32_t)ny;
        double ky = (double)ky_i * dky;
        for (uint32_t x = 0u; x < nx; x++) {
            int32_t kx_i = (x <= nx / 2u) ? (int32_t)x : (int32_t)x - (int32_t)nx;
            double kx = (double)kx_i * dkx;
            double ph = -0.5 * (kx * kx + ky * ky) * dt;
            size_t idx = (size_t)y * nx + x;
            kr[idx] = cos(ph);
            ki[idx] = sin(ph);
        }
    }
    for (uint32_t b = 0u; b < B; b++) {
        const float *src = psi_in + (size_t)b * plane * 2u;
        for (size_t i = 0u; i < plane; i++) {
            re[i] = (double)src[2u * i];
            im[i] = (double)src[2u * i + 1u];
        }
        for (uint32_t s = 0u; s < d->n_steps; s++) {
            // Half nonlinear step
            for (size_t i = 0u; i < plane; i++) {
                double v = pot ? (double)pot[i] : 0.0;
                double ph = -0.5 * dt * (v + g * (re[i] * re[i] + im[i] * im[i]));
                double c = cos(ph), sn = sin(ph);
                double nr = re[i] * c - im[i] * sn;
                double ni = re[i] * sn + im[i] * c;
                re[i] = nr;
                im[i] = ni;
            }
            // Full kinetic step in Fourier space
            ref_fft2d_d(re, im, ny, nx, 0);
            for (size_t i = 0u; i < plane; i++) {
                double nr = re[i] * kr[i] - im[i] * ki[i];
                double ni = re[i] * ki[i] + im[i] * kr[i];
                re[i] = nr;
                im[i] = ni;
            }
            ref_fft2d_d(re, im, ny, nx, 1);
            // Half nonlinear step
            for (size_t i = 0u; i < plane; i++) {
                double v = pot ? (double)pot[i] : 0.0;
                double ph = -0.5 * dt * (v + g * (re[i] * re[i] + im[i] * im[i]));
                double c = cos(ph), sn = sin(ph);
                double nr = re[i] * c - im[i] * sn;
                double ni = re[i] * sn + im[i] * c;
                re[i] = nr;
                im[i] = ni;
            }
        }
        double *dst = psi_out + (size_t)b * plane * 2u;
        for (size_t i = 0u; i < plane; i++) {
            dst[2u * i] = re[i];
            dst[2u * i + 1u] = im[i];
        }
    }
    free(re); free(im); free(kr); free(ki);
}

// Pure-double reference for 1D Kuramoto-Sivashinsky ETDRK4 (Kassam-Trefethen).
static void ref_ks1d_d(const bm_spectral_ks1d_desc *d, const float *u_in,
                       double *u_out)
{
    uint32_t n = d->n, B = d->batch;
    double dt = (double)d->dt, dk = 2.0 * M_PI / (double)d->lx;
    int dealias = (d->flags & BM_SPECTRAL_KS_NO_DEALIAS) == 0u;
    uint32_t cut = n / 3u;
    const uint32_t M_C = 32u;

    double *E = (double *)malloc(n * sizeof(double));
    double *E2 = (double *)malloc(n * sizeof(double));
    double *Q = (double *)malloc(n * sizeof(double));
    double *f1 = (double *)malloc(n * sizeof(double));
    double *f2 = (double *)malloc(n * sizeof(double));
    double *f3 = (double *)malloc(n * sizeof(double));
    double *ks = (double *)malloc(n * sizeof(double));

    for (uint32_t j = 0u; j < n; j++) {
        int32_t ki = (j <= n / 2u) ? (int32_t)j : (int32_t)j - (int32_t)n;
        double k = (double)ki * dk;
        ks[j] = k;
        double L = k * k - k * k * k * k;
        double z0 = L * dt;
        E[j] = exp(z0);
        E2[j] = exp(0.5 * z0);
        double sq = 0.0, s1 = 0.0, s2 = 0.0, s3 = 0.0;
        for (uint32_t r = 0u; r < M_C; r++) {
            double th = M_PI * ((double)r + 0.5) / (double)M_C;
            double zr = z0 + cos(th), zi = sin(th);
            double ezr = exp(zr), ehr = exp(0.5 * zr);
            double er = ezr * cos(zi), ei = ezr * sin(zi);
            double hr = ehr * cos(0.5 * zi), hi = ehr * sin(0.5 * zi);
            double z2r = zr * zr - zi * zi, z2i = 2.0 * zr * zi;
            double z3r = z2r * zr - z2i * zi, z3i = z2r * zi + z2i * zr;
            double den1 = zr * zr + zi * zi;
            double den3 = z3r * z3r + z3i * z3i;
            // Q: (exp(z/2) - 1) / z
            sq += ((hr - 1.0) * zr + hi * zi) / den1;
            // f1: (-4 - z + exp(z)*(4 - 3z + z^2)) / z^3
            double p1r = 4.0 - 3.0 * zr + z2r, p1i = -3.0 * zi + z2i;
            double n1r = -4.0 - zr + (er * p1r - ei * p1i);
            double n1i = -zi + (er * p1i + ei * p1r);
            s1 += (n1r * z3r + n1i * z3i) / den3;
            // f2: (2 + z + exp(z)*(-2 + z)) / z^3
            double p2r = -2.0 + zr, p2i = zi;
            double n2r = 2.0 + zr + (er * p2r - ei * p2i);
            double n2i = zi + (er * p2i + ei * p2r);
            s2 += (n2r * z3r + n2i * z3i) / den3;
            // f3: (-4 - 3z - z^2 + exp(z)*(4 - z)) / z^3
            double p3r = 4.0 - zr, p3i = -zi;
            double n3r = -4.0 - 3.0 * zr - z2r + (er * p3r - ei * p3i);
            double n3i = -3.0 * zi - z2i + (er * p3i + ei * p3r);
            s3 += (n3r * z3r + n3i * z3i) / den3;
        }
        double inv_m = dt / (double)M_C;
        Q[j] = sq * inv_m;
        f1[j] = s1 * inv_m;
        f2[j] = s2 * inv_m;
        f3[j] = s3 * inv_m;
    }

    double *vr = (double *)malloc(n * sizeof(double));
    double *vi = (double *)malloc(n * sizeof(double));
    double *ar = (double *)malloc(n * sizeof(double));
    double *ai = (double *)malloc(n * sizeof(double));
    double *br = (double *)malloc(n * sizeof(double));
    double *bi = (double *)malloc(n * sizeof(double));
    double *cr = (double *)malloc(n * sizeof(double));
    double *ci = (double *)malloc(n * sizeof(double));
    double *n0r = (double *)malloc(n * sizeof(double));
    double *n0i = (double *)malloc(n * sizeof(double));
    double *nar = (double *)malloc(n * sizeof(double));
    double *nai = (double *)malloc(n * sizeof(double));
    double *nbr = (double *)malloc(n * sizeof(double));
    double *nbi = (double *)malloc(n * sizeof(double));
    double *ncr = (double *)malloc(n * sizeof(double));
    double *nci = (double *)malloc(n * sizeof(double));

    for (uint32_t b = 0u; b < B; b++) {
        const float *src = u_in + (size_t)b * n;
        for (uint32_t j = 0u; j < n; j++) { vr[j] = (double)src[j]; vi[j] = 0.0; }
        ref_fft1d_d(vr, vi, n, 0);
        for (uint32_t s = 0u; s < d->n_steps; s++) {
            // Helper macro for N(v) = -0.5 * i * k * FFT(IFFT(v)^2)
            #define KS_NL(IN_R, IN_I, OUT_R, OUT_I)                            \
                do {                                                           \
                    for (uint32_t j_ = 0u; j_ < n; j_++) {                     \
                        int32_t ki_ = (j_ <= n / 2u) ? (int32_t)j_             \
                                                     : (int32_t)j_ - (int32_t)n;\
                        if (dealias && (uint32_t)abs(ki_) > cut) {             \
                            (OUT_R)[j_] = 0.0;                                 \
                            (OUT_I)[j_] = 0.0;                                 \
                        } else {                                               \
                            (OUT_R)[j_] = (IN_R)[j_];                          \
                            (OUT_I)[j_] = (IN_I)[j_];                          \
                        }                                                      \
                    }                                                          \
                    ref_fft1d_d((OUT_R), (OUT_I), n, 1);                       \
                    for (uint32_t j_ = 0u; j_ < n; j_++) {                     \
                        (OUT_R)[j_] = (OUT_R)[j_] * (OUT_R)[j_];               \
                        (OUT_I)[j_] = 0.0;                                     \
                    }                                                          \
                    ref_fft1d_d((OUT_R), (OUT_I), n, 0);                       \
                    for (uint32_t j_ = 0u; j_ < n; j_++) {                     \
                        int32_t ki_ = (j_ <= n / 2u) ? (int32_t)j_             \
                                                     : (int32_t)j_ - (int32_t)n;\
                        if ((dealias && (uint32_t)abs(ki_) > cut) ||           \
                            j_ == n / 2u) {                                    \
                            (OUT_R)[j_] = 0.0;                                 \
                            (OUT_I)[j_] = 0.0;                                 \
                        } else {                                               \
                            double rr_ = (OUT_R)[j_], ii_ = (OUT_I)[j_];       \
                            double c_ = -0.5 * ks[j_];                         \
                            (OUT_R)[j_] = -c_ * ii_;                           \
                            (OUT_I)[j_] = c_ * rr_;                            \
                        }                                                      \
                    }                                                          \
                } while (0)
            KS_NL(vr, vi, n0r, n0i);
            for (uint32_t j = 0u; j < n; j++) {
                ar[j] = E2[j] * vr[j] + Q[j] * n0r[j];
                ai[j] = E2[j] * vi[j] + Q[j] * n0i[j];
            }
            KS_NL(ar, ai, nar, nai);
            for (uint32_t j = 0u; j < n; j++) {
                br[j] = E2[j] * vr[j] + Q[j] * nar[j];
                bi[j] = E2[j] * vi[j] + Q[j] * nai[j];
            }
            KS_NL(br, bi, nbr, nbi);
            for (uint32_t j = 0u; j < n; j++) {
                cr[j] = E2[j] * ar[j] + Q[j] * (2.0 * nbr[j] - n0r[j]);
                ci[j] = E2[j] * ai[j] + Q[j] * (2.0 * nbi[j] - n0i[j]);
            }
            KS_NL(cr, ci, ncr, nci);
            for (uint32_t j = 0u; j < n; j++) {
                vr[j] = E[j] * vr[j] + f1[j] * n0r[j] +
                        2.0 * f2[j] * (nar[j] + nbr[j]) + f3[j] * ncr[j];
                vi[j] = E[j] * vi[j] + f1[j] * n0i[j] +
                        2.0 * f2[j] * (nai[j] + nbi[j]) + f3[j] * nci[j];
            }
            #undef KS_NL
        }
        ref_fft1d_d(vr, vi, n, 1);
        for (uint32_t j = 0u; j < n; j++) u_out[(size_t)b * n + j] = vr[j];
    }

    free(E); free(E2); free(Q); free(f1); free(f2); free(f3); free(ks);
    free(vr); free(vi); free(ar); free(ai); free(br); free(bi);
    free(cr); free(ci); free(n0r); free(n0i); free(nar); free(nai);
    free(nbr); free(nbi); free(ncr); free(nci);
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static void test_validators_and_guards(void)
{
    // Params check
    CHECK(bm_spectral_params_check(NULL, 0u) == BM_OK, "null params");
    bm_spectral_params p = {0u, 0u};
    CHECK(bm_spectral_params_check(&p, 0u) == BM_OK, "default params");
    p.threads = BM_SPECTRAL_MAX_THREADS + 1u;
    CHECK(bm_spectral_params_check(&p, 0u) == BM_ERR_ARG, "too many threads");
    p.threads = 4u;
    p.flags = 1u;
    CHECK(bm_spectral_params_check(&p, 0u) == BM_ERR_ARG, "bad param flag");

    // cheb_nodes
    float xf[9];
    double xd[9];
    CHECK(bm_spectral_cheb_nodes_f32(9u, -1.0f, 1.0f, xf) == BM_OK, "nodes f32");
    CHECK(bm_spectral_cheb_nodes_f64(9u, -2.0, 4.0, xd) == BM_OK, "nodes f64");
    CHECK(fabsf(xf[0] - 1.0f) < 1e-6f && fabsf(xf[8] + 1.0f) < 1e-6f &&
              fabsf(xf[4]) < 1e-6f,
          "cheb nodes f32 values");
    CHECK(fabs(xd[0] - 4.0) < 1e-12 && fabs(xd[8] + 2.0) < 1e-12 &&
              fabs(xd[4] - 1.0) < 1e-12,
          "cheb nodes f64 values");
    CHECK(bm_spectral_cheb_nodes_f32(1u, -1.0f, 1.0f, xf) == BM_ERR_ARG,
          "nodes n<2");
    CHECK(bm_spectral_cheb_nodes_f32(9u, 1.0f, 1.0f, xf) == BM_ERR_ARG,
          "nodes a>=b");
    CHECK(bm_spectral_cheb_nodes_f32(9u, -1.0f, 1.0f, NULL) == BM_ERR_ARG,
          "nodes null");

    // cheb_diff desc
    CHECK(bm_spectral_cheb_diff_desc_check(NULL) == BM_ERR_ARG, "cheb null");
    bm_spectral_cheb_diff_desc cd = {
        1u, 1u, 17u, 1u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
    CHECK(bm_spectral_cheb_diff_desc_check(&cd) == BM_OK, "cheb valid");
    cd.nx = 16u;
    CHECK(bm_spectral_cheb_diff_desc_check(&cd) == BM_ERR_ARG, "cheb nx=16");
    cd.nx = 17u;
    cd.order = 3u;
    CHECK(bm_spectral_cheb_diff_desc_check(&cd) == BM_ERR_ARG, "cheb order=3");
    cd.order = 1u;
    cd.flags = BM_SPECTRAL_CHEB_INVERSE;
    CHECK(bm_spectral_cheb_diff_desc_check(&cd) == BM_ERR_ARG, "cheb inv o=1");
    cd.flags = 0u;
    cd.axis = BM_SPECTRAL_CHEB_AXIS_LAPLACIAN;
    cd.ny = 17u;
    cd.ly = 2.0f;
    CHECK(bm_spectral_cheb_diff_desc_check(&cd) == BM_ERR_ARG, "cheb lap o=1");
    cd.order = 2u;
    CHECK(bm_spectral_cheb_diff_desc_check(&cd) == BM_OK, "cheb lap valid");
    cd.lx = 1e-30f;
    CHECK(bm_spectral_cheb_diff_desc_check(&cd) == BM_ERR_RANGE, "cheb range");

    // poisson2d desc
    CHECK(bm_spectral_poisson2d_desc_check(NULL) == BM_ERR_ARG, "pois null");
    bm_spectral_poisson2d_desc pd = {1u, 16u, 16u, BM_SPECTRAL_DOMAIN_PERIODIC_2D,
                                     0.0f, (float)(2.0 * M_PI),
                                     (float)(2.0 * M_PI), 0u};
    CHECK(bm_spectral_poisson2d_desc_check(&pd) == BM_OK, "pois valid");
    pd.alpha = -0.1f;
    CHECK(bm_spectral_poisson2d_desc_check(&pd) == BM_ERR_ARG, "pois alpha<0");
    pd.alpha = 0.0f;
    pd.domain = BM_SPECTRAL_DOMAIN_CHEB_FOURIER_2D;
    CHECK(bm_spectral_poisson2d_desc_check(&pd) == BM_ERR_ARG, "cf nx=16");
    pd.nx = 17u;
    CHECK(bm_spectral_poisson2d_desc_check(&pd) == BM_OK, "cf valid");
    pd.lx = 1e-30f;
    CHECK(bm_spectral_poisson2d_desc_check(&pd) == BM_ERR_RANGE, "cf range");

    // ns2d desc
    CHECK(bm_spectral_ns2d_desc_check(NULL) == BM_ERR_ARG, "ns null");
    bm_spectral_ns2d_desc nsd = {1u, 16u, 16u, 2u, 0.01f, 0.01f,
                                 (float)(2.0 * M_PI), (float)(2.0 * M_PI), 0u};
    CHECK(bm_spectral_ns2d_desc_check(&nsd) == BM_OK, "ns valid");
    nsd.nu = -1e-4f;
    CHECK(bm_spectral_ns2d_desc_check(&nsd) == BM_ERR_ARG, "ns nu<0");
    nsd.nu = 0.0f;
    nsd.n_steps = 0u;
    CHECK(bm_spectral_ns2d_desc_check(&nsd) == BM_ERR_ARG, "ns steps=0");
    nsd.n_steps = 1u;
    nsd.dt = 1e37f;
    CHECK(bm_spectral_ns2d_desc_check(&nsd) == BM_ERR_RANGE, "ns range");

    // nls2d desc
    CHECK(bm_spectral_nls2d_desc_check(NULL) == BM_ERR_ARG, "nls null");
    bm_spectral_nls2d_desc nlsd = {1u, 16u, 16u, 2u, 0.01f, 1.0f,
                                   (float)(2.0 * M_PI), (float)(2.0 * M_PI), 0u};
    CHECK(bm_spectral_nls2d_desc_check(&nlsd) == BM_OK, "nls valid");
    nlsd.g = NAN;
    CHECK(bm_spectral_nls2d_desc_check(&nlsd) == BM_ERR_ARG, "nls g nan");
    nlsd.g = 1.0f;
    nlsd.lx = 1e-30f;
    CHECK(bm_spectral_nls2d_desc_check(&nlsd) == BM_ERR_RANGE, "nls range");

    // ks1d desc
    CHECK(bm_spectral_ks1d_desc_check(NULL) == BM_ERR_ARG, "ks null");
    bm_spectral_ks1d_desc ksd = {1u, 16u, 2u, 0.1f, (float)(32.0 * M_PI), 0u};
    CHECK(bm_spectral_ks1d_desc_check(&ksd) == BM_OK, "ks valid");
    ksd.n = 15u;
    CHECK(bm_spectral_ks1d_desc_check(&ksd) == BM_ERR_ARG, "ks non-pow2");
    ksd.n = 16u;
    ksd.flags = 2u;
    CHECK(bm_spectral_ks1d_desc_check(&ksd) == BM_ERR_ARG, "ks bad flag");
    ksd.flags = 0u;
    ksd.lx = 1e-30f;
    CHECK(bm_spectral_ks1d_desc_check(&ksd) == BM_ERR_RANGE, "ks range");

    // Overlap & non-finite guards on all 5 CPU ops
    float buf[1024], buf2[1024], buf3[1024];
    for (int i = 0; i < 1024; i++) { buf[i] = 0.25f; buf2[i] = 0.0f; buf3[i] = 0.0f; }

    bm_spectral_cheb_diff_desc cd_ok = {
        1u, 1u, 17u, 1u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
    CHECK(bm_cpu_spectral_cheb_diff_f32(&cd_ok, buf, buf, NULL, NULL) ==
              BM_ERR_ARG,
          "cheb overlap");
    CHECK(bm_cpu_spectral_cheb_diff_f32(&cd_ok, buf, buf + 4, NULL, NULL) ==
              BM_ERR_ARG,
          "cheb partial overlap");
    buf[7] = NAN;
    CHECK(bm_cpu_spectral_cheb_diff_f32(&cd_ok, buf, buf2, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "cheb nan");
    buf[7] = 0.25f;

    bm_spectral_poisson2d_desc pd_ok = {
        1u, 16u, 16u, BM_SPECTRAL_DOMAIN_PERIODIC_2D, 1.0f, 6.2831853f,
        6.2831853f, 0u};
    CHECK(bm_cpu_spectral_poisson2d_f32(&pd_ok, buf, buf, NULL, NULL) ==
              BM_ERR_ARG,
          "pois overlap");
    buf[11] = INFINITY;
    CHECK(bm_cpu_spectral_poisson2d_f32(&pd_ok, buf, buf2, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "pois inf");
    buf[11] = 0.25f;

    bm_spectral_ns2d_desc nsd_ok = {
        1u, 16u, 16u, 1u, 0.01f, 0.01f, 6.2831853f, 6.2831853f, 0u};
    CHECK(bm_cpu_spectral_ns2d_f32(&nsd_ok, buf, buf, NULL, NULL, NULL, NULL) ==
              BM_ERR_ARG,
          "ns overlap w");
    CHECK(bm_cpu_spectral_ns2d_f32(&nsd_ok, buf, buf2, buf3, NULL, NULL, NULL) ==
              BM_ERR_ARG,
          "ns half vel");
    CHECK(bm_cpu_spectral_ns2d_f32(&nsd_ok, buf, buf2, buf3, buf3, NULL, NULL) ==
              BM_ERR_ARG,
          "ns ux==uy");
    CHECK(bm_cpu_spectral_ns2d_f32(&nsd_ok, buf, buf2, buf2, buf3, NULL, NULL) ==
              BM_ERR_ARG,
          "ns ux==wout");
    buf[3] = -INFINITY;
    CHECK(bm_cpu_spectral_ns2d_f32(&nsd_ok, buf, buf2, NULL, NULL, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "ns -inf");
    buf[3] = 0.25f;

    bm_spectral_nls2d_desc nlsd_ok = {
        1u, 16u, 16u, 1u, 0.01f, 1.0f, 6.2831853f, 6.2831853f, 0u};
    CHECK(bm_cpu_spectral_nls2d_f32(&nlsd_ok, buf, NULL, buf, NULL, NULL) ==
              BM_ERR_ARG,
          "nls overlap");
    CHECK(bm_cpu_spectral_nls2d_f32(&nlsd_ok, buf, buf2, buf2, NULL, NULL) ==
              BM_ERR_ARG,
          "nls pot==out");
    buf[9] = NAN; // im component NaN paired with finite re!
    CHECK(bm_cpu_spectral_nls2d_f32(&nlsd_ok, buf, NULL, buf2, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "nls im nan");
    buf[9] = 0.25f;
    buf3[5] = NAN;
    CHECK(bm_cpu_spectral_nls2d_f32(&nlsd_ok, buf, buf3, buf2, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "nls pot nan");
    buf3[5] = 0.0f;

    bm_spectral_ks1d_desc ksd_ok = {1u, 16u, 1u, 0.1f, 32.0f, 0u};
    CHECK(bm_cpu_spectral_ks1d_f32(&ksd_ok, buf, buf, NULL, NULL) == BM_ERR_ARG,
          "ks overlap");
    buf[2] = NAN;
    CHECK(bm_cpu_spectral_ks1d_f32(&ksd_ok, buf, buf2, NULL, NULL) ==
              BM_ERR_NONFINITE,
          "ks nan");
    buf[2] = 0.25f;
}

static void test_cpu_cheb_diff_exactness_and_parity(void)
{
    // 1. Exact polynomial differentiation up to degree M = 16
    {
        const uint32_t m = 16u, n = m + 1u;
        double x[17];
        CHECK(bm_spectral_cheb_nodes_f64(n, -1.0, 1.0, x) == BM_OK, "nodes");
        // P(x) = sum_{k=0}^{16} c_k T_k(x), check 1st & 2nd derivs via exact T_k'
        double c[17];
        uint64_t rng = 0xC4EB16ull;
        for (uint32_t k = 0u; k <= m; k++) c[k] = rng_sym(&rng, 0.5) / (1.0 + 0.1 * k);
        float fin[17], fout1[17], fout2[17], fcoeff[17], frec[17];
        double ref1[17], ref2[17];
        for (uint32_t j = 0u; j < n; j++) {
            double val = 0.0;
            for (uint32_t k = 0u; k <= m; k++)
                val += c[k] * cos((double)k * M_PI * (double)j / (double)m);
            fin[j] = (float)val;
        }
        bm_spectral_cheb_diff_desc d0 = {
            1u, 1u, n, 0u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
        bm_spectral_cheb_diff_desc d0i = {1u,   1u,   n,
                                          0u,   BM_SPECTRAL_CHEB_AXIS_X,
                                          2.0f, 0.0f, BM_SPECTRAL_CHEB_INVERSE};
        bm_spectral_cheb_diff_desc d1 = {
            1u, 1u, n, 1u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
        bm_spectral_cheb_diff_desc d2 = {
            1u, 1u, n, 2u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
        CHECK(bm_cpu_spectral_cheb_diff_f32(&d0, fin, fcoeff, NULL, NULL) ==
                  BM_OK,
              "cheb fwd");
        CHECK(bm_cpu_spectral_cheb_diff_f32(&d0i, fcoeff, frec, NULL, NULL) ==
                  BM_OK,
              "cheb inv");
        double ma = 0.0;
        CHECK(rel_l2_f32_f32(frec, fin, n, &ma) < 1e-6, "cheb invert ma=%g", ma);
        CHECK(rel_l2_f32_f64(fcoeff, c, n, &ma) < 1e-5, "cheb coeffs ma=%g", ma);

        CHECK(bm_cpu_spectral_cheb_diff_f32(&d1, fin, fout1, NULL, NULL) == BM_OK,
              "cheb d1");
        CHECK(bm_cpu_spectral_cheb_diff_f32(&d2, fin, fout2, NULL, NULL) == BM_OK,
              "cheb d2");
        ref_cheb_diff_d(&d1, fin, ref1);
        ref_cheb_diff_d(&d2, fin, ref2);
        double rl1 = rel_l2_f32_f64(fout1, ref1, n, &ma);
        double rl2 = rel_l2_f32_f64(fout2, ref2, n, &ma);
        CHECK(rl1 < 1e-5 && rl2 < 2e-5, "poly exact rl1=%g rl2=%g", rl1, rl2);
    }

    // 2. Exponential convergence on smooth analytic f(x) = exp(sin(pi*x))
    //    and Runge function 1 / (1 + 25*x^2) on [-1, 1]
    {
        const uint32_t ms[5] = {8u, 16u, 32u, 64u, 128u};
        double err_exp[5], err_runge[5];
        for (int t = 0; t < 5; t++) {
            uint32_t m = ms[t], n = m + 1u;
            double *x = (double *)malloc(n * sizeof(double));
            float *fe = (float *)malloc(n * sizeof(float));
            float *fr = (float *)malloc(n * sizeof(float));
            float *de = (float *)malloc(n * sizeof(float));
            float *dr = (float *)malloc(n * sizeof(float));
            double *te = (double *)malloc(n * sizeof(double));
            double *tr = (double *)malloc(n * sizeof(double));
            CHECK(bm_spectral_cheb_nodes_f64(n, -1.0, 1.0, x) == BM_OK, "nd");
            for (uint32_t j = 0u; j < n; j++) {
                double xj = x[j];
                fe[j] = (float)exp(sin(M_PI * xj));
                te[j] = M_PI * cos(M_PI * xj) * exp(sin(M_PI * xj));
                double denom = 1.0 + 25.0 * xj * xj;
                fr[j] = (float)(1.0 / denom);
                tr[j] = -50.0 * xj / (denom * denom);
            }
            bm_spectral_cheb_diff_desc d1 = {
                1u, 1u, n, 1u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
            CHECK(bm_cpu_spectral_cheb_diff_f32(&d1, fe, de, NULL, NULL) == BM_OK,
                  "exp d1");
            CHECK(bm_cpu_spectral_cheb_diff_f32(&d1, fr, dr, NULL, NULL) == BM_OK,
                  "runge d1");
            err_exp[t] = rel_l2_f32_f64(de, te, n, NULL);
            err_runge[t] = rel_l2_f32_f64(dr, tr, n, NULL);
            free(x); free(fe); free(fr); free(de); free(dr); free(te); free(tr);
        }
        CHECK(err_exp[1] < err_exp[0] * 0.02 && err_exp[2] < 2e-5 &&
                  err_exp[3] < 5e-5,
              "exp convergence: %g %g %g %g", err_exp[0], err_exp[1],
              err_exp[2], err_exp[3]);
        CHECK(err_runge[1] < err_runge[0] * 0.25 &&
                  err_runge[2] < err_runge[1] * 0.1 &&
                  err_runge[3] < err_runge[2] * 0.01 && err_runge[4] < 5e-5,
              "runge convergence: %g %g %g %g %g", err_runge[0], err_runge[1],
              err_runge[2], err_runge[3], err_runge[4]);
    }

    // 3. 2D Laplacian exactness + batched multi-axis pure-double parity
    {
        const uint32_t B = 5u, ny = 33u, nx = 33u;
        size_t tot = (size_t)B * ny * nx;
        float *in = (float *)malloc(tot * sizeof(float));
        float *out = (float *)malloc(tot * sizeof(float));
        double *ref = (double *)malloc(tot * sizeof(double));
        double *xs = (double *)malloc(nx * sizeof(double));
        double *ys = (double *)malloc(ny * sizeof(double));
        const double lx = 3.0, ly = 4.0;
        CHECK(bm_spectral_cheb_nodes_f64(nx, -0.5 * lx, 0.5 * lx, xs) == BM_OK,
              "xs");
        CHECK(bm_spectral_cheb_nodes_f64(ny, -0.5 * ly, 0.5 * ly, ys) == BM_OK,
              "ys");
        for (uint32_t b = 0u; b < B; b++) {
            double kx = M_PI * (double)(b + 1u) / lx;
            double ky = M_PI * (double)(b % 3u + 1u) / ly;
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    size_t idx = ((size_t)b * ny + y) * nx + x;
                    double u = sin(kx * xs[x]) * cos(ky * ys[y]);
                    in[idx] = (float)u;
                    ref[idx] = -(kx * kx + ky * ky) * u;
                }
            }
        }
        bm_spectral_cheb_diff_desc dlap = {
            B, ny, nx, 2u, BM_SPECTRAL_CHEB_AXIS_LAPLACIAN, (float)lx,
            (float)ly, 0u};
        bm_spectral_cheb_diff_info info = {0};
        CHECK(bm_cpu_spectral_cheb_diff_f32(&dlap, in, out, NULL, &info) ==
                  BM_OK,
              "cpu cheb lap");
        double ma = 0.0;
        double rl = rel_l2_f32_f64(out, ref, tot, &ma);
        CHECK(rl < 2e-4 && info.out_l2 > 0.0 && info.max_abs > 0.0,
              "cheb 2d lap rl=%g ma=%g", rl, ma);

        // Also check AXIS_Y order 1 & AXIS_X order 2 vs pure-double ref
        bm_spectral_cheb_diff_desc dy1 = {
            B, ny, nx, 1u, BM_SPECTRAL_CHEB_AXIS_Y, (float)lx, (float)ly, 0u};
        CHECK(bm_cpu_spectral_cheb_diff_f32(&dy1, in, out, NULL, NULL) == BM_OK,
              "cpu cheb y1");
        ref_cheb_diff_d(&dy1, in, ref);
        CHECK(rel_l2_f32_f64(out, ref, tot, &ma) < 1e-4, "cheb y1 ma=%g", ma);

        // Multi-thread determinism (threads=1 vs threads=4)
        float *out1 = (float *)malloc(tot * sizeof(float));
        bm_spectral_params p1 = {1u, 0u}, p4 = {4u, 0u};
        CHECK(bm_cpu_spectral_cheb_diff_f32(&dlap, in, out1, &p1, NULL) == BM_OK,
              "cheb 1t");
        CHECK(bm_cpu_spectral_cheb_diff_f32(&dlap, in, out, &p4, NULL) == BM_OK,
              "cheb 4t");
        CHECK(rel_l2_f32_f32(out1, out, tot, &ma) < 1e-6, "cheb 1t vs 4t");

        free(in); free(out); free(out1); free(ref); free(xs); free(ys);
    }
}

static void test_cpu_poisson2d_exactness_and_parity(void)
{
    // 1. Periodic 2D exact eigenfunction + zero-mean gauge compatibility
    {
        const uint32_t B = 3u, ny = 32u, nx = 64u;
        const size_t plane = (size_t)ny * nx, tot = (size_t)B * plane;
        const double lx = 2.0 * M_PI, ly = 4.0 * M_PI;
        float *rhs = (float *)malloc(tot * sizeof(float));
        float *u = (float *)malloc(tot * sizeof(float));
        double *u_true = (double *)malloc(tot * sizeof(double));
        double *u_ref = (double *)malloc(tot * sizeof(double));

        for (uint32_t b = 0u; b < B; b++) {
            double c0 = 2.5 * (double)(b + 1u); // constant offset in RHS!
            double kx = 2.0 * M_PI * (double)(b + 1u) / lx;
            double ky = 2.0 * M_PI * (double)(b + 2u) / ly;
            double k2 = kx * kx + ky * ky;
            for (uint32_t y = 0u; y < ny; y++) {
                double yy = ly * (double)y / (double)ny;
                for (uint32_t x = 0u; x < nx; x++) {
                    double xx = lx * (double)x / (double)nx;
                    size_t idx = ((size_t)b * ny + y) * nx + x;
                    double ut = sin(kx * xx) * cos(ky * yy) +
                                0.35 * cos(kx * xx - ky * yy);
                    u_true[idx] = ut;
                    rhs[idx] = (float)(k2 * ut + c0);
                }
            }
        }
        bm_spectral_poisson2d_desc dp = {
            B, ny, nx, BM_SPECTRAL_DOMAIN_PERIODIC_2D, 0.0f, (float)lx,
            (float)ly, 0u};
        bm_spectral_poisson2d_info info = {0};
        CHECK(bm_cpu_spectral_poisson2d_f32(&dp, rhs, u, NULL, &info) == BM_OK,
              "cpu pois per");
        double ma = 0.0;
        double rl = rel_l2_f32_f64(u, u_true, tot, &ma);
        CHECK(rl < 1e-5, "pois per zero-mean rl=%g ma=%g", rl, ma);
        // Mean of c0 across b=0,1,2 is (2.5 + 5.0 + 7.5)/3 = 5.0
        CHECK(fabs(info.rhs_mean - 5.0) < 1e-4, "pois rhs_mean=%g",
              info.rhs_mean);

        // Helmholtz alpha = 2.5 + dealiasing vs pure-double ref
        dp.alpha = 2.5f;
        dp.flags = BM_SPECTRAL_POISSON_DEALIAS;
        CHECK(bm_cpu_spectral_poisson2d_f32(&dp, rhs, u, NULL, NULL) == BM_OK,
              "cpu helm per");
        ref_poisson2d_d(&dp, rhs, u_ref);
        CHECK(rel_l2_f32_f64(u, u_ref, tot, &ma) < 1e-5, "helm per ref ma=%g",
              ma);

        free(rhs); free(u); free(u_true); free(u_ref);
    }

    // 2. Chebyshev-Fourier 2D exact Dirichlet eigenfunctions & dense Tau parity
    {
        const uint32_t B = 3u, ny = 32u, nx = 33u;
        const size_t plane = (size_t)ny * nx, tot = (size_t)B * plane;
        const double lx = 3.0, ly = 5.0;
        double xs[33];
        CHECK(bm_spectral_cheb_nodes_f64(nx, -0.5 * lx, 0.5 * lx, xs) == BM_OK,
              "cf xs");
        float *rhs = (float *)malloc(tot * sizeof(float));
        float *u = (float *)malloc(tot * sizeof(float));
        double *u_true = (double *)malloc(tot * sizeof(double));
        double *u_ref = (double *)malloc(tot * sizeof(double));

        for (int pass = 0; pass < 2; pass++) {
            double alpha = (pass == 0) ? 0.0 : 3.7;
            for (uint32_t b = 0u; b < B; b++) {
                double mx = M_PI * (double)(b + 1u) / lx;
                double ky = 2.0 * M_PI * (double)(b + 1u) / ly;
                double eig = alpha + mx * mx + ky * ky;
                for (uint32_t y = 0u; y < ny; y++) {
                    double yy = ly * (double)y / (double)ny;
                    for (uint32_t x = 0u; x < nx; x++) {
                        size_t idx = ((size_t)b * ny + y) * nx + x;
                        double ut = sin(mx * (xs[x] + 0.5 * lx)) *
                                    (cos(ky * yy) + 0.4 * sin(ky * yy));
                        u_true[idx] = ut;
                        rhs[idx] = (float)(eig * ut);
                    }
                }
            }
            bm_spectral_poisson2d_desc dcf = {
                B, ny, nx, BM_SPECTRAL_DOMAIN_CHEB_FOURIER_2D, (float)alpha,
                (float)lx, (float)ly, 0u};
            CHECK(bm_cpu_spectral_poisson2d_f32(&dcf, rhs, u, NULL, NULL) ==
                      BM_OK,
                  "cpu pois cf pass=%d", pass);
            double ma = 0.0;
            double rl = rel_l2_f32_f64(u, u_true, tot, &ma);
            CHECK(rl < 2e-5, "cf analytic pass=%d rl=%g ma=%g", pass, rl, ma);
            // Verify Dirichlet boundary u(+-lx/2, y) == 0
            for (uint32_t b = 0u; b < B; b++) {
                for (uint32_t y = 0u; y < ny; y++) {
                    float u0 = u[((size_t)b * ny + y) * nx + 0u];
                    float um = u[((size_t)b * ny + y) * nx + (nx - 1u)];
                    CHECK(fabsf(u0) < 1e-5f && fabsf(um) < 1e-5f,
                          "cf bc violated u0=%g um=%g", u0, um);
                }
            }
            // Cross-check against completely independent dense Gaussian-elim Tau!
            ref_poisson2d_d(&dcf, rhs, u_ref);
            CHECK(rel_l2_f32_f64(u, u_ref, tot, &ma) < 2e-5,
                  "cf dense tau pass=%d ma=%g", pass, ma);
        }
        free(rhs); free(u); free(u_true); free(u_ref);
    }
}

static void test_cpu_ns2d_physics_and_parity(void)
{
    // 1. Exact analytical Taylor-Green Vortex exponential decay
    {
        const uint32_t ny = 32u, nx = 32u, n_steps = 20u;
        const size_t plane = (size_t)ny * nx;
        const double L = 2.0 * M_PI, dt = 0.02, nu = 0.05, k = 2.0;
        const double T = (double)n_steps * dt;
        const double decay = exp(-2.0 * nu * k * k * T);
        float *w0 = (float *)malloc(plane * sizeof(float));
        float *w1 = (float *)malloc(plane * sizeof(float));
        float *ux = (float *)malloc(plane * sizeof(float));
        float *uy = (float *)malloc(plane * sizeof(float));
        double *wt = (double *)malloc(plane * sizeof(double));
        double *uxt = (double *)malloc(plane * sizeof(double));
        double *uyt = (double *)malloc(plane * sizeof(double));
        for (uint32_t y = 0u; y < ny; y++) {
            double yy = L * (double)y / (double)ny;
            for (uint32_t x = 0u; x < nx; x++) {
                double xx = L * (double)x / (double)nx;
                size_t idx = (size_t)y * nx + x;
                double w_init = 2.0 * k * cos(k * xx) * cos(k * yy);
                w0[idx] = (float)w_init;
                wt[idx] = w_init * decay;
                uxt[idx] = -cos(k * xx) * sin(k * yy) * decay;
                uyt[idx] = sin(k * xx) * cos(k * yy) * decay;
            }
        }
        bm_spectral_ns2d_desc d = {
            1u, ny, nx, n_steps, (float)dt, (float)nu, (float)L, (float)L, 0u};
        bm_spectral_ns2d_info info = {0};
        CHECK(bm_cpu_spectral_ns2d_f32(&d, w0, w1, ux, uy, NULL, &info) == BM_OK,
              "cpu ns2d tg");
        double ma = 0.0;
        CHECK(rel_l2_f32_f64(w1, wt, plane, &ma) < 1e-5, "tg omega ma=%g", ma);
        CHECK(rel_l2_f32_f64(ux, uxt, plane, &ma) < 1e-5, "tg ux ma=%g", ma);
        CHECK(rel_l2_f32_f64(uy, uyt, plane, &ma) < 1e-5, "tg uy ma=%g", ma);
        CHECK(info.kinetic_energy > 0.0 && info.enstrophy > 0.0 &&
                  info.max_abs_omega > 0.0,
              "tg info");
        free(w0); free(w1); free(ux); free(uy); free(wt); free(uxt); free(uyt);
    }

    // 2. Multi-mode turbulence: exact div(u)==0, monotonic E & Z dissipation,
    //    and pure-double IFRK4 parity
    {
        const uint32_t B = 2u, ny = 32u, nx = 64u;
        const size_t plane = (size_t)ny * nx, tot = (size_t)B * plane;
        const double lx = 2.0 * M_PI, ly = 2.0 * M_PI;
        float *w_cur = (float *)malloc(tot * sizeof(float));
        float *w_nxt = (float *)malloc(tot * sizeof(float));
        float *ux = (float *)malloc(tot * sizeof(float));
        float *uy = (float *)malloc(tot * sizeof(float));
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t y = 0u; y < ny; y++) {
                double yy = ly * (double)y / (double)ny;
                for (uint32_t x = 0u; x < nx; x++) {
                    double xx = lx * (double)x / (double)nx;
                    size_t idx = ((size_t)b * ny + y) * nx + x;
                    w_cur[idx] =
                        (float)(1.2 * sin(2.0 * xx + yy + 0.5 * b) +
                                0.8 * cos(xx - 3.0 * yy) +
                                0.5 * sin(3.0 * xx + 2.0 * yy));
                }
            }
        }
        // Pure-double parity on 5 steps
        bm_spectral_ns2d_desc dp = {
            B, ny, nx, 5u, 0.01f, 0.02f, (float)lx, (float)ly, 0u};
        CHECK(bm_cpu_spectral_ns2d_f32(&dp, w_cur, w_nxt, ux, uy, NULL, NULL) ==
                  BM_OK,
              "cpu ns2d par");
        double *w_ref = (double *)malloc(tot * sizeof(double));
        double *ux_ref = (double *)malloc(tot * sizeof(double));
        double *uy_ref = (double *)malloc(tot * sizeof(double));
        ref_ns2d_d(&dp, w_cur, w_ref, ux_ref, uy_ref);
        double ma = 0.0;
        CHECK(rel_l2_f32_f64(w_nxt, w_ref, tot, &ma) < 1e-4, "ns2d w ref ma=%g",
              ma);
        CHECK(rel_l2_f32_f64(ux, ux_ref, tot, &ma) < 1e-4, "ns2d ux ref ma=%g",
              ma);
        CHECK(rel_l2_f32_f64(uy, uy_ref, tot, &ma) < 1e-4, "ns2d uy ref ma=%g",
              ma);

        // Spectral divergence check ||dux/dx + duy/dy||_inf < 1e-5 on plane 0
        double *dr = (double *)malloc(plane * sizeof(double));
        double *di = (double *)malloc(plane * sizeof(double));
        double *er = (double *)malloc(plane * sizeof(double));
        double *ei = (double *)malloc(plane * sizeof(double));
        for (size_t i = 0u; i < plane; i++) {
            dr[i] = (double)ux[i]; di[i] = 0.0;
            er[i] = (double)uy[i]; ei[i] = 0.0;
        }
        ref_fft2d_d(dr, di, ny, nx, 0);
        ref_fft2d_d(er, ei, ny, nx, 0);
        for (uint32_t y = 0u; y < ny; y++) {
            int32_t ky_i = (y <= ny / 2u) ? (int32_t)y : (int32_t)y - (int32_t)ny;
            double ky = (double)ky_i;
            for (uint32_t x = 0u; x < nx; x++) {
                int32_t kx_i = (x <= nx / 2u) ? (int32_t)x : (int32_t)x - (int32_t)nx;
                double kx = (double)kx_i;
                size_t idx = (size_t)y * nx + x;
                double divr = -kx * di[idx] - ky * ei[idx];
                double divi = kx * dr[idx] + ky * er[idx];
                dr[idx] = divr;
                di[idx] = divi;
            }
        }
        ref_fft2d_d(dr, di, ny, nx, 1);
        double max_div = 0.0;
        for (size_t i = 0u; i < plane; i++) {
            if (fabs(dr[i]) > max_div) max_div = fabs(dr[i]);
        }
        CHECK(max_div < 1e-5, "ns2d div(u) max=%g", max_div);
        free(dr); free(di); free(er); free(ei);
        free(w_ref); free(ux_ref); free(uy_ref);

        // Monotonic energy & enstrophy dissipation across 4 windows (nu > 0)
        bm_spectral_ns2d_desc dw = {
            1u, ny, nx, 5u, 0.01f, 0.05f, (float)lx, (float)ly, 0u};
        double prev_e = DBL_MAX, prev_z = DBL_MAX;
        for (int w = 0; w < 4; w++) {
            bm_spectral_ns2d_info wi = {0};
            CHECK(bm_cpu_spectral_ns2d_f32(&dw, w_cur, w_nxt, NULL, NULL, NULL,
                                           &wi) == BM_OK,
                  "ns2d diss %d", w);
            CHECK(wi.kinetic_energy < prev_e && wi.enstrophy < prev_z,
                  "ns2d non-monotonic diss w=%d E=%g/%g Z=%g/%g", w,
                  wi.kinetic_energy, prev_e, wi.enstrophy, prev_z);
            prev_e = wi.kinetic_energy;
            prev_z = wi.enstrophy;
            memcpy(w_cur, w_nxt, plane * sizeof(float));
        }
        free(w_cur); free(w_nxt); free(ux); free(uy);
    }
}

static void test_cpu_nls2d_physics_and_parity(void)
{
    // 1. Exact 2D nonlinear plane-wave dispersion (exact for any dt!)
    {
        const uint32_t ny = 32u, nx = 32u, n_steps = 20u;
        const size_t plane = (size_t)ny * nx;
        const double L = 2.0 * M_PI, dt = 0.03, g = 1.75, A = 0.85;
        const double kx = 2.0, ky = -1.0;
        const double omega = 0.5 * (kx * kx + ky * ky) + g * A * A;
        const double T = (double)n_steps * dt;
        float *p0 = (float *)malloc(2u * plane * sizeof(float));
        float *p1 = (float *)malloc(2u * plane * sizeof(float));
        double *pt = (double *)malloc(2u * plane * sizeof(double));
        for (uint32_t y = 0u; y < ny; y++) {
            double yy = L * (double)y / (double)ny;
            for (uint32_t x = 0u; x < nx; x++) {
                double xx = L * (double)x / (double)nx;
                size_t idx = (size_t)y * nx + x;
                double ph0 = kx * xx + ky * yy;
                double ph1 = ph0 - omega * T;
                p0[2u * idx] = (float)(A * cos(ph0));
                p0[2u * idx + 1u] = (float)(A * sin(ph0));
                pt[2u * idx] = A * cos(ph1);
                pt[2u * idx + 1u] = A * sin(ph1);
            }
        }
        bm_spectral_nls2d_desc d = {
            1u, ny, nx, n_steps, (float)dt, (float)g, (float)L, (float)L, 0u};
        bm_spectral_nls2d_info info = {0};
        CHECK(bm_cpu_spectral_nls2d_f32(&d, p0, NULL, p1, NULL, &info) == BM_OK,
              "cpu nls2d pw");
        double ma = 0.0;
        CHECK(rel_l2_f32_f64(p1, pt, 2u * plane, &ma) < 1e-5,
              "nls2d plane wave ma=%g", ma);
        double m0 = A * A * L * L;
        CHECK(fabs(info.mass_l2 - m0) / m0 < 1e-5, "nls2d pw mass=%g vs %g",
              info.mass_l2, m0);
        free(p0); free(p1); free(pt);
    }

    // 2. Exact L2 mass conservation with potential + bright soliton + double parity
    {
        const uint32_t ny = 16u, nx = 128u, n_steps = 40u;
        const size_t plane = (size_t)ny * nx;
        const double lx = 24.0, ly = 4.0, dt = 0.02, g = -1.0, A = 1.2, v = 0.8;
        const double T = (double)n_steps * dt;
        float *p0 = (float *)malloc(2u * plane * sizeof(float));
        float *p1 = (float *)malloc(2u * plane * sizeof(float));
        double *pt = (double *)malloc(2u * plane * sizeof(double));
        double m0_sum = 0.0;
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                double xx = -0.5 * lx + lx * (double)x / (double)nx;
                size_t idx = (size_t)y * nx + x;
                double env0 = A / cosh(A * xx);
                double ph0 = v * xx;
                p0[2u * idx] = (float)(env0 * cos(ph0));
                p0[2u * idx + 1u] = (float)(env0 * sin(ph0));
                m0_sum += (double)p0[2u * idx] * p0[2u * idx] +
                          (double)p0[2u * idx + 1u] * p0[2u * idx + 1u];
                double env1 = A / cosh(A * (xx - v * T));
                double ph1 = v * xx + 0.5 * (A * A - v * v) * T;
                pt[2u * idx] = env1 * cos(ph1);
                pt[2u * idx + 1u] = env1 * sin(ph1);
            }
        }
        double m0 = m0_sum * (lx * ly / (double)plane);
        bm_spectral_nls2d_desc d = {
            1u, ny, nx, n_steps, (float)dt, (float)g, (float)lx, (float)ly, 0u};
        bm_spectral_nls2d_info info = {0};
        CHECK(bm_cpu_spectral_nls2d_f32(&d, p0, NULL, p1, NULL, &info) == BM_OK,
              "cpu nls2d soliton");
        double ma = 0.0;
        double rl = rel_l2_f32_f64(p1, pt, 2u * plane, &ma);
        CHECK(rl < 2e-3, "nls2d soliton rl=%g ma=%g", rl, ma);
        CHECK(fabs(info.mass_l2 - m0) / m0 < 1e-5, "nls2d soliton mass drift");
        free(p0); free(p1); free(pt);
    }

    // 3. Batched with harmonic trap potential V(x,y): mass conservation + double ref
    {
        const uint32_t B = 2u, ny = 32u, nx = 64u, n_steps = 12u;
        const size_t plane = (size_t)ny * nx, tot = (size_t)B * plane;
        const double lx = 8.0, ly = 8.0;
        float *p0 = (float *)malloc(2u * tot * sizeof(float));
        float *p1 = (float *)malloc(2u * tot * sizeof(float));
        float *pot = (float *)malloc(plane * sizeof(float));
        double *pref = (double *)malloc(2u * tot * sizeof(double));
        double m0_sum = 0.0;
        for (uint32_t y = 0u; y < ny; y++) {
            double yy = -0.5 * ly + ly * (double)y / (double)ny;
            for (uint32_t x = 0u; x < nx; x++) {
                double xx = -0.5 * lx + lx * (double)x / (double)nx;
                pot[(size_t)y * nx + x] = (float)(0.25 * (xx * xx + yy * yy));
            }
        }
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t y = 0u; y < ny; y++) {
                double yy = -0.5 * ly + ly * (double)y / (double)ny;
                for (uint32_t x = 0u; x < nx; x++) {
                    double xx = -0.5 * lx + lx * (double)x / (double)nx;
                    size_t idx = ((size_t)b * ny + y) * nx + x;
                    double env = exp(-0.4 * ((xx - 0.3 * b) * (xx - 0.3 * b) +
                                             yy * yy));
                    p0[2u * idx] = (float)(env * cos(0.5 * xx));
                    p0[2u * idx + 1u] = (float)(env * sin(0.5 * xx));
                    m0_sum += (double)p0[2u * idx] * p0[2u * idx] +
                              (double)p0[2u * idx + 1u] * p0[2u * idx + 1u];
                }
            }
        }
        double m0 = m0_sum * (lx * ly / (double)plane) / (double)B;
        bm_spectral_nls2d_desc d = {
            B, ny, nx, n_steps, 0.015f, 2.0f, (float)lx, (float)ly, 0u};
        bm_spectral_nls2d_info info = {0};
        CHECK(bm_cpu_spectral_nls2d_f32(&d, p0, pot, p1, NULL, &info) == BM_OK,
              "cpu nls2d pot");
        ref_nls2d_d(&d, p0, pot, pref);
        double ma = 0.0;
        CHECK(rel_l2_f32_f64(p1, pref, 2u * tot, &ma) < 1e-4,
              "nls2d pot ref ma=%g", ma);
        CHECK(fabs(info.mass_l2 - m0) / m0 < 1e-5,
              "nls2d pot mass=%g vs %g", info.mass_l2, m0);
        free(p0); free(p1); free(pot); free(pref);
    }
}

static void test_cpu_ks1d_physics_and_parity(void)
{
    // 1. Exact linear dispersion growth-rate spectrum sigma(k) = k^2 - k^4
    {
        const uint32_t n = 64u, n_steps = 20u;
        const double lx = 8.0 * M_PI, dt = 0.05, T = (double)n_steps * dt;
        const double eps = 1e-4;
        const int modes[3] = {2, 4, 6}; // k = 0.5 (grow), 1.0 (neutral), 1.5 (decay)
        float u0[64], u1[64];
        bm_spectral_ks1d_desc d = {1u, n, n_steps, (float)dt, (float)lx, 0u};
        for (int mi = 0; mi < 3; mi++) {
            double k = 2.0 * M_PI * (double)modes[mi] / lx;
            double sig = k * k - k * k * k * k;
            double expected = eps * exp(sig * T);
            for (uint32_t j = 0u; j < n; j++) {
                double x = lx * (double)j / (double)n;
                u0[j] = (float)(eps * cos(k * x));
            }
            CHECK(bm_cpu_spectral_ks1d_f32(&d, u0, u1, NULL, NULL) == BM_OK,
                  "ks1d mode %d", mi);
            // Project onto cos(k*x)
            double amp = 0.0;
            for (uint32_t j = 0u; j < n; j++) {
                double x = lx * (double)j / (double)n;
                amp += (double)u1[j] * cos(k * x);
            }
            amp *= 2.0 / (double)n;
            CHECK(fabs(amp - expected) / (fabs(expected) + 1e-12) < 5e-4,
                  "ks1d linear mode k=%g got=%g exp=%g", k, amp, expected);
        }
    }

    // 2. Exact spatial mean mass conservation & pure-double ETDRK4 parity
    {
        const uint32_t B = 5u, n = 128u, n_steps = 25u;
        const double lx = 32.0 * M_PI, dt = 0.2;
        size_t tot = (size_t)B * n;
        float *u0 = (float *)malloc(tot * sizeof(float));
        float *u1 = (float *)malloc(tot * sizeof(float));
        double *uref = (double *)malloc(tot * sizeof(double));
        double mean0_all = 0.0;
        for (uint32_t b = 0u; b < B; b++) {
            double offset = 0.3 * (double)(b + 1u);
            for (uint32_t j = 0u; j < n; j++) {
                double x = lx * (double)j / (double)n;
                double v = offset + cos(x / 16.0 + 0.4 * b) *
                                        (1.0 + sin(x / 16.0));
                u0[(size_t)b * n + j] = (float)v;
                mean0_all += (double)u0[(size_t)b * n + j];
            }
        }
        mean0_all *= (lx / (double)tot);

        for (int pass = 0; pass < 2; pass++) {
            bm_spectral_ks1d_desc d = {
                B, n, n_steps, (float)dt, (float)lx,
                pass == 0 ? 0u : BM_SPECTRAL_KS_NO_DEALIAS};
            bm_spectral_ks1d_info info = {0};
            CHECK(bm_cpu_spectral_ks1d_f32(&d, u0, u1, NULL, &info) == BM_OK,
                  "cpu ks1d pass=%d", pass);
            ref_ks1d_d(&d, u0, uref);
            double ma = 0.0;
            double rl = rel_l2_f32_f64(u1, uref, tot, &ma);
            CHECK(rl < 1e-4, "ks1d ref pass=%d rl=%g ma=%g", pass, rl, ma);
            CHECK(fabs(info.mean_mass - mean0_all) / (fabs(mean0_all) + 1e-9) <
                      1e-5,
                  "ks1d mass drift pass=%d %g vs %g", pass, info.mean_mass,
                  mean0_all);
        }
        free(u0); free(u1); free(uref);
    }
}

typedef struct cpu_tsan_arg {
    int tid;
    int err;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    const uint32_t n = 32u, n_ch = 33u;
    float in[32 * 33], out[32 * 33], ux[32 * 32], uy[32 * 32];
    float psi_in[32 * 32 * 2], psi_out[32 * 32 * 2];
    for (uint32_t i = 0u; i < 32u * 33u; i++)
        in[i] = sinf(0.13f * (float)i + (float)a->tid);
    for (uint32_t i = 0u; i < 32u * 32u * 2u; i++)
        psi_in[i] = 0.5f * cosf(0.11f * (float)i + (float)a->tid);

    bm_spectral_cheb_diff_desc cd = {
        2u, 16u, n_ch, 1u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
    bm_spectral_poisson2d_desc pd1 = {
        1u, n, n, BM_SPECTRAL_DOMAIN_PERIODIC_2D, 1.0f, 6.2831853f, 6.2831853f,
        0u};
    bm_spectral_poisson2d_desc pd2 = {
        1u, n, n_ch, BM_SPECTRAL_DOMAIN_CHEB_FOURIER_2D, 1.0f, 2.0f, 6.2831853f,
        0u};
    bm_spectral_ns2d_desc nsd = {
        1u, n, n, 2u, 0.01f, 0.05f, 6.2831853f, 6.2831853f, 0u};
    bm_spectral_nls2d_desc nlsd = {
        1u, n, n, 2u, 0.01f, 1.0f, 6.2831853f, 6.2831853f, 0u};
    bm_spectral_ks1d_desc ksd = {4u, 64u, 4u, 0.1f, 64.0f, 0u};
    bm_spectral_params par = {2u, 0u};

    for (int it = 0; it < 3; it++) {
        if (bm_cpu_spectral_cheb_diff_f32(&cd, in, out, &par, NULL) != BM_OK ||
            bm_cpu_spectral_poisson2d_f32(&pd1, in, out, &par, NULL) != BM_OK ||
            bm_cpu_spectral_poisson2d_f32(&pd2, in, out, &par, NULL) != BM_OK ||
            bm_cpu_spectral_ns2d_f32(&nsd, in, out, ux, uy, &par, NULL) !=
                BM_OK ||
            bm_cpu_spectral_nls2d_f32(&nlsd, psi_in, NULL, psi_out, &par,
                                      NULL) != BM_OK ||
            bm_cpu_spectral_ks1d_f32(&ksd, in, out, &par, NULL) != BM_OK) {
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
// HW Metal GPU & Whole-Machine (HETERO / AUTO / _encode) Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t len, const void *src)
{
    id<MTLBuffer> b = [dev newBufferWithLength:len
                                       options:MTLResourceStorageModeShared];
    if (src != NULL) {
        memcpy(b.contents, src, len);
    } else {
        memset(b.contents, 0, len);
    }
    return b;
}

static id<MTLBuffer> mk_priv_from(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  const void *src, size_t len)
{
    id<MTLBuffer> p = [dev newBufferWithLength:len
                                       options:MTLResourceStorageModePrivate];
    if (src != NULL) {
        id<MTLBuffer> s = mk_sh(dev, len, src);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:s
              sourceOffset:0u
                  toBuffer:p
         destinationOffset:0u
                      size:len];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return p;
}

static void read_priv(id<MTLDevice> dev, id<MTLCommandQueue> q, id<MTLBuffer> p,
                      void *dst, size_t len)
{
    id<MTLBuffer> s = [dev newBufferWithLength:len
                                       options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:p
          sourceOffset:0u
              toBuffer:s
     destinationOffset:0u
                  size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, s.contents, len);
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

static void test_hw_gpu_parity_all_pillars(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_spectral *ctx = NULL;
    CHECK(bm_gpu_spectral_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_SPECTRAL_GPU, &ctx, msg, sizeof msg) ==
              BM_OK,
          "create gpu ctx: %s", msg);

    // 1. Pillar 1: cheb_diff across M = 4..4096 (both SRAM & 4096 kernels),
    //    orders 0,1,2, INVERSE, AXIS_X, AXIS_Y, AXIS_LAPLACIAN
    {
        const uint32_t ms[] = {4u, 8u, 16u, 32u, 64u, 256u, 1024u, 2048u, 4096u};
        for (size_t mi = 0u; mi < sizeof(ms) / sizeof(ms[0]); mi++) {
            uint32_t m = ms[mi], nx = m + 1u, B = 3u;
            size_t tot = (size_t)B * nx;
            float *in = (float *)malloc(tot * sizeof(float));
            float *cpu_out = (float *)malloc(tot * sizeof(float));
            double *xs = (double *)malloc(nx * sizeof(double));
            CHECK(bm_spectral_cheb_nodes_f64(nx, -1.0, 1.0, xs) == BM_OK, "nd");
            for (uint32_t b = 0u; b < B; b++) {
                double f = 1.0 + 0.5 * (double)b;
                uint32_t km = (m >= 8u) ? (m / 4u + b) : (m / 2u);
                for (uint32_t j = 0u; j < nx; j++) {
                    double th = M_PI * (double)j / (double)m;
                    in[(size_t)b * nx + j] =
                        (float)(exp(-0.5 * xs[j] * xs[j]) * cos(f * xs[j]) +
                                0.25 * cos((double)km * th));
                }
            }
            id<MTLBuffer> bi = mk_sh(dev, tot * sizeof(float), in);
            id<MTLBuffer> bo = mk_sh(dev, tot * sizeof(float), NULL);
            for (uint32_t ord = 0u; ord <= 2u; ord++) {
                bm_spectral_cheb_diff_desc d = {
                    B, 1u, nx, ord, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
                bm_spectral_cheb_diff_info ci = {0}, gi = {0};
                CHECK(bm_cpu_spectral_cheb_diff_f32(&d, in, cpu_out, NULL,
                                                    &ci) == BM_OK,
                      "cpu cheb M=%u o=%u", m, ord);
                CHECK(bm_gpu_spectral_cheb_diff_f32(
                          ctx, &d, (__bridge void *)bi, (__bridge void *)bo,
                          NULL, &gi) == BM_OK,
                      "gpu cheb M=%u o=%u", m, ord);
                double ma = 0.0;
                double rl = rel_l2_f32_f32((const float *)bo.contents, cpu_out,
                                           tot, &ma);
                double tol = (m >= 2048u && ord == 2u) ? 5e-4 : 2e-4;
                CHECK(rl < tol, "gpu cheb M=%u o=%u rl=%g ma=%g", m, ord, rl,
                      ma);
                CHECK(fabs(gi.out_l2 - ci.out_l2) / (ci.out_l2 + 1e-9) < tol,
                      "gpu cheb info l2 M=%u o=%u", m, ord);
            }
            // Inverse DCT-I check for M = 64 and M = 4096
            if (m == 64u || m == 4096u) {
                bm_spectral_cheb_diff_desc d0 = {
                    B, 1u, nx, 0u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
                bm_spectral_cheb_diff_desc d0i = {
                    B, 1u, nx, 0u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f,
                    BM_SPECTRAL_CHEB_INVERSE};
                id<MTLBuffer> brec = mk_sh(dev, tot * sizeof(float), NULL);
                CHECK(bm_gpu_spectral_cheb_diff_f32(
                          ctx, &d0, (__bridge void *)bi, (__bridge void *)bo,
                          NULL, NULL) == BM_OK,
                      "gpu cheb fwd M=%u", m);
                CHECK(bm_gpu_spectral_cheb_diff_f32(
                          ctx, &d0i, (__bridge void *)bo, (__bridge void *)brec,
                          NULL, NULL) == BM_OK,
                      "gpu cheb inv M=%u", m);
                double ma = 0.0;
                CHECK(rel_l2_f32_f32((const float *)brec.contents, in, tot,
                                     &ma) < 1e-5,
                      "gpu cheb invert M=%u ma=%g", m, ma);
            }
            free(in); free(cpu_out); free(xs);
        }

        // 2D AXIS_Y & AXIS_LAPLACIAN (including ny = 65 and ny = 4097)
        const uint32_t ny_cases[2] = {65u, 4097u};
        const uint32_t nx_cases[2] = {33u, 5u};
        for (int c = 0; c < 2; c++) {
            uint32_t ny = ny_cases[c], nx = nx_cases[c];
            size_t tot = (size_t)ny * nx;
            float *in = (float *)malloc(tot * sizeof(float));
            float *co = (float *)malloc(tot * sizeof(float));
            double *xs = (double *)malloc(nx * sizeof(double));
            double *ys = (double *)malloc(ny * sizeof(double));
            CHECK(bm_spectral_cheb_nodes_f64(nx, -1.0, 1.0, xs) == BM_OK, "x");
            CHECK(bm_spectral_cheb_nodes_f64(ny, -1.0, 1.0, ys) == BM_OK, "y");
            for (uint32_t y = 0u; y < ny; y++) {
                double thy = M_PI * (double)y / (double)(ny - 1u);
                for (uint32_t x = 0u; x < nx; x++) {
                    double thx = M_PI * (double)x / (double)(nx - 1u);
                    in[(size_t)y * nx + x] =
                        (float)(sin(1.2 * xs[x]) * cos(1.1 * ys[y]) +
                                0.25 * cos((double)((ny - 1u) / 4u) * thy) +
                                0.25 * cos((double)((nx - 1u) / 2u) * thx));
                }
            }
            id<MTLBuffer> bi = mk_sh(dev, tot * sizeof(float), in);
            id<MTLBuffer> bo = mk_sh(dev, tot * sizeof(float), NULL);
            bm_spectral_cheb_diff_desc dy = {
                1u, ny, nx, 1u, BM_SPECTRAL_CHEB_AXIS_Y, 2.0f, 2.0f, 0u};
            bm_spectral_cheb_diff_desc dl = {
                1u, ny, nx, 2u, BM_SPECTRAL_CHEB_AXIS_LAPLACIAN, 2.0f, 2.0f, 0u};
            CHECK(bm_cpu_spectral_cheb_diff_f32(&dy, in, co, NULL, NULL) == BM_OK,
                  "cpu dy c=%d", c);
            CHECK(bm_gpu_spectral_cheb_diff_f32(ctx, &dy, (__bridge void *)bi,
                                                (__bridge void *)bo, NULL,
                                                NULL) == BM_OK,
                  "gpu dy c=%d", c);
            double ma = 0.0;
            CHECK(rel_l2_f32_f32((const float *)bo.contents, co, tot, &ma) <
                      2e-4,
                  "gpu dy c=%d ma=%g", c, ma);
            CHECK(bm_cpu_spectral_cheb_diff_f32(&dl, in, co, NULL, NULL) == BM_OK,
                  "cpu dl c=%d", c);
            CHECK(bm_gpu_spectral_cheb_diff_f32(ctx, &dl, (__bridge void *)bi,
                                                (__bridge void *)bo, NULL,
                                                NULL) == BM_OK,
                  "gpu dl c=%d", c);
            double tol_l = (ny == 4097u) ? 5e-3 : 5e-4;
            CHECK(rel_l2_f32_f32((const float *)bo.contents, co, tot, &ma) <
                      tol_l,
                  "gpu dl c=%d ma=%g", c, ma);
            free(in); free(co); free(xs); free(ys);
        }
    }

    // 2. Pillar 2: poisson2d periodic & Chebyshev-Fourier across sizes
    {
        const uint32_t per_shapes[4][2] = {
            {16u, 16u}, {32u, 64u}, {256u, 256u}, {512u, 512u}};
        for (int s = 0; s < 4; s++) {
            uint32_t ny = per_shapes[s][0], nx = per_shapes[s][1], B = (s < 2) ? 2u : 1u;
            size_t tot = (size_t)B * ny * nx;
            float *rhs = (float *)malloc(tot * sizeof(float));
            float *co = (float *)malloc(tot * sizeof(float));
            for (uint32_t b = 0u; b < B; b++)
                for (uint32_t y = 0u; y < ny; y++)
                    for (uint32_t x = 0u; x < nx; x++) {
                        double xx = 2.0 * M_PI * (double)x / (double)nx;
                        double yy = 2.0 * M_PI * (double)y / (double)ny;
                        rhs[((size_t)b * ny + y) * nx + x] =
                            (float)(1.3 + sin(2.0 * xx + yy + b) +
                                    0.4 * cos(3.0 * xx - 2.0 * yy));
                    }
            bm_spectral_poisson2d_desc d = {
                B, ny, nx, BM_SPECTRAL_DOMAIN_PERIODIC_2D,
                (s & 1) ? 1.5f : 0.0f, (float)(2.0 * M_PI),
                (float)(2.0 * M_PI), (s == 1) ? BM_SPECTRAL_POISSON_DEALIAS : 0u};
            bm_spectral_poisson2d_info ci = {0}, gi = {0};
            CHECK(bm_cpu_spectral_poisson2d_f32(&d, rhs, co, NULL, &ci) == BM_OK,
                  "cpu per s=%d", s);
            id<MTLBuffer> br = mk_sh(dev, tot * sizeof(float), rhs);
            id<MTLBuffer> bu = mk_sh(dev, tot * sizeof(float), NULL);
            CHECK(bm_gpu_spectral_poisson2d_f32(ctx, &d, (__bridge void *)br,
                                                (__bridge void *)bu, NULL,
                                                &gi) == BM_OK,
                  "gpu per s=%d", s);
            double ma = 0.0;
            CHECK(rel_l2_f32_f32((const float *)bu.contents, co, tot, &ma) <
                      1e-4,
                  "gpu per s=%d ma=%g", s, ma);
            CHECK(fabs(gi.rhs_mean - ci.rhs_mean) < 1e-4,
                  "gpu per rhs_mean s=%d", s);
            free(rhs); free(co);
        }

        // Chebyshev-Fourier mixed-BC across M_x = 4, 32, 256, 2048
        const uint32_t cf_shapes[4][2] = {
            {16u, 5u}, {32u, 33u}, {256u, 257u}, {64u, 2049u}};
        for (int s = 0; s < 4; s++) {
            uint32_t ny = cf_shapes[s][0], nx = cf_shapes[s][1];
            size_t tot = (size_t)ny * nx;
            float *rhs = (float *)malloc(tot * sizeof(float));
            float *co = (float *)malloc(tot * sizeof(float));
            double *xs = (double *)malloc(nx * sizeof(double));
            CHECK(bm_spectral_cheb_nodes_f64(nx, -1.0, 1.0, xs) == BM_OK, "x");
            for (uint32_t y = 0u; y < ny; y++) {
                double yy = 2.0 * M_PI * (double)y / (double)ny;
                for (uint32_t x = 0u; x < nx; x++) {
                    rhs[(size_t)y * nx + x] =
                        (float)((1.0 - xs[x] * xs[x]) *
                                (1.0 + 0.5 * cos(yy) + 0.3 * sin(2.0 * yy)));
                }
            }
            bm_spectral_poisson2d_desc d = {
                1u, ny, nx, BM_SPECTRAL_DOMAIN_CHEB_FOURIER_2D,
                (s & 1) ? 2.0f : 0.0f, 2.0f, (float)(2.0 * M_PI), 0u};
            CHECK(bm_cpu_spectral_poisson2d_f32(&d, rhs, co, NULL, NULL) == BM_OK,
                  "cpu cf s=%d", s);
            id<MTLBuffer> br = mk_sh(dev, tot * sizeof(float), rhs);
            id<MTLBuffer> bu = mk_sh(dev, tot * sizeof(float), NULL);
            CHECK(bm_gpu_spectral_poisson2d_f32(ctx, &d, (__bridge void *)br,
                                                (__bridge void *)bu, NULL,
                                                NULL) == BM_OK,
                  "gpu cf s=%d", s);
            double ma = 0.0;
            double rl = rel_l2_f32_f32((const float *)bu.contents, co, tot, &ma);
            CHECK(rl < 2e-4, "gpu cf s=%d rl=%g ma=%g", s, rl, ma);
            free(rhs); free(co); free(xs);
        }
    }

    // 3. Pillar 3: ns2d GPU vs CPU across 16x16, 64x32, 256x256 (with & without ux/uy)
    {
        const uint32_t ns_shapes[3][2] = {{16u, 16u}, {32u, 64u}, {256u, 256u}};
        for (int s = 0; s < 3; s++) {
            uint32_t ny = ns_shapes[s][0], nx = ns_shapes[s][1];
            size_t tot = (size_t)ny * nx;
            float *w0 = (float *)malloc(tot * sizeof(float));
            float *cw = (float *)malloc(tot * sizeof(float));
            float *cux = (float *)malloc(tot * sizeof(float));
            float *cuy = (float *)malloc(tot * sizeof(float));
            for (uint32_t y = 0u; y < ny; y++)
                for (uint32_t x = 0u; x < nx; x++) {
                    double xx = 2.0 * M_PI * (double)x / (double)nx;
                    double yy = 2.0 * M_PI * (double)y / (double)ny;
                    w0[(size_t)y * nx + x] =
                        (float)(1.4 * sin(2.0 * xx + yy) +
                                0.7 * cos(xx - 2.0 * yy));
                }
            bm_spectral_ns2d_desc d = {
                1u, ny, nx, (s == 2) ? 3u : 5u, 0.01f, 0.02f,
                (float)(2.0 * M_PI), (float)(2.0 * M_PI), 0u};
            bm_spectral_ns2d_info ci = {0}, gi = {0};
            CHECK(bm_cpu_spectral_ns2d_f32(&d, w0, cw, cux, cuy, NULL, &ci) ==
                      BM_OK,
                  "cpu ns s=%d", s);
            id<MTLBuffer> bw0 = mk_sh(dev, tot * sizeof(float), w0);
            id<MTLBuffer> bw1 = mk_sh(dev, tot * sizeof(float), NULL);
            id<MTLBuffer> bux = mk_sh(dev, tot * sizeof(float), NULL);
            id<MTLBuffer> buy = mk_sh(dev, tot * sizeof(float), NULL);
            CHECK(bm_gpu_spectral_ns2d_f32(
                      ctx, &d, (__bridge void *)bw0, (__bridge void *)bw1,
                      (__bridge void *)bux, (__bridge void *)buy, NULL, &gi) ==
                      BM_OK,
                  "gpu ns s=%d", s);
            double ma = 0.0;
            CHECK(rel_l2_f32_f32((const float *)bw1.contents, cw, tot, &ma) <
                      2e-4,
                  "gpu ns w s=%d ma=%g", s, ma);
            CHECK(rel_l2_f32_f32((const float *)bux.contents, cux, tot, &ma) <
                      2e-4,
                  "gpu ns ux s=%d ma=%g", s, ma);
            CHECK(rel_l2_f32_f32((const float *)buy.contents, cuy, tot, &ma) <
                      2e-4,
                  "gpu ns uy s=%d ma=%g", s, ma);
            CHECK(fabs(gi.kinetic_energy - ci.kinetic_energy) /
                          (ci.kinetic_energy + 1e-9) <
                      1e-4 &&
                      fabs(gi.enstrophy - ci.enstrophy) /
                          (ci.enstrophy + 1e-9) <
                          1e-4,
                  "gpu ns info s=%d", s);
            free(w0); free(cw); free(cux); free(cuy);
        }
    }

    // 4. Pillar 4A: nls2d GPU vs CPU (with & without potential) + L2 mass conservation
    {
        const uint32_t ny = 64u, nx = 64u, n_steps = 15u;
        size_t plane = (size_t)ny * nx;
        float *p0 = (float *)malloc(2u * plane * sizeof(float));
        float *pot = (float *)malloc(plane * sizeof(float));
        float *cp = (float *)malloc(2u * plane * sizeof(float));
        double m0_sum = 0.0;
        for (uint32_t y = 0u; y < ny; y++) {
            double yy = -4.0 + 8.0 * (double)y / (double)ny;
            for (uint32_t x = 0u; x < nx; x++) {
                double xx = -4.0 + 8.0 * (double)x / (double)nx;
                size_t idx = (size_t)y * nx + x;
                pot[idx] = (float)(0.2 * (xx * xx + yy * yy));
                double env = exp(-0.35 * (xx * xx + yy * yy));
                p0[2u * idx] = (float)(env * cos(0.7 * xx - 0.3 * yy));
                p0[2u * idx + 1u] = (float)(env * sin(0.7 * xx - 0.3 * yy));
                m0_sum += (double)p0[2u * idx] * p0[2u * idx] +
                          (double)p0[2u * idx + 1u] * p0[2u * idx + 1u];
            }
        }
        double m0 = m0_sum * (64.0 / (double)plane);
        id<MTLBuffer> bp0 = mk_sh(dev, 2u * plane * sizeof(float), p0);
        id<MTLBuffer> bpot = mk_sh(dev, plane * sizeof(float), pot);
        id<MTLBuffer> bp1 = mk_sh(dev, 2u * plane * sizeof(float), NULL);
        for (int with_v = 0; with_v < 2; with_v++) {
            bm_spectral_nls2d_desc d = {
                1u, ny, nx, n_steps, 0.015f, -1.5f, 8.0f, 8.0f, 0u};
            bm_spectral_nls2d_info gi = {0};
            CHECK(bm_cpu_spectral_nls2d_f32(&d, p0, with_v ? pot : NULL, cp,
                                            NULL, NULL) == BM_OK,
                  "cpu nls v=%d", with_v);
            CHECK(bm_gpu_spectral_nls2d_f32(
                      ctx, &d, (__bridge void *)bp0,
                      with_v ? (__bridge void *)bpot : NULL,
                      (__bridge void *)bp1, NULL, &gi) == BM_OK,
                  "gpu nls v=%d", with_v);
            double ma = 0.0;
            CHECK(rel_l2_f32_f32((const float *)bp1.contents, cp, 2u * plane,
                                 &ma) < 2e-4,
                  "gpu nls v=%d ma=%g", with_v, ma);
            CHECK(fabs(gi.mass_l2 - m0) / m0 < 1e-5,
                  "gpu nls mass v=%d %g vs %g", with_v, gi.mass_l2, m0);
        }
        free(p0); free(pot); free(cp);
    }

    // 5. Pillar 4B: ks1d persistent GPU vs CPU across n = 16..4096
    {
        const uint32_t ns[] = {16u, 64u, 256u, 1024u, 2048u, 4096u};
        for (size_t ni = 0u; ni < sizeof(ns) / sizeof(ns[0]); ni++) {
            uint32_t n = ns[ni], B = 3u;
            size_t tot = (size_t)B * n;
            float *u0 = (float *)malloc(tot * sizeof(float));
            float *cu = (float *)malloc(tot * sizeof(float));
            double lx = 32.0 * M_PI;
            for (uint32_t b = 0u; b < B; b++)
                for (uint32_t j = 0u; j < n; j++) {
                    double x = lx * (double)j / (double)n;
                    u0[(size_t)b * n + j] =
                        (float)(0.25 * (b + 1) +
                                cos(x / 16.0 + 0.3 * b) * (1.0 + sin(x / 16.0)));
                }
            bm_spectral_ks1d_desc d = {B, n, 15u, 0.2f, (float)lx, 0u};
            bm_spectral_ks1d_info ci = {0}, gi = {0};
            CHECK(bm_cpu_spectral_ks1d_f32(&d, u0, cu, NULL, &ci) == BM_OK,
                  "cpu ks n=%u", n);
            id<MTLBuffer> bu0 = mk_sh(dev, tot * sizeof(float), u0);
            id<MTLBuffer> bu1 = mk_sh(dev, tot * sizeof(float), NULL);
            CHECK(bm_gpu_spectral_ks1d_f32(ctx, &d, (__bridge void *)bu0,
                                           (__bridge void *)bu1, NULL, &gi) ==
                      BM_OK,
                  "gpu ks n=%u", n);
            double ma = 0.0;
            CHECK(rel_l2_f32_f32((const float *)bu1.contents, cu, tot, &ma) <
                      2e-4,
                  "gpu ks n=%u ma=%g", n, ma);
            CHECK(fabs(gi.mean_mass - ci.mean_mass) /
                          (fabs(ci.mean_mass) + 1e-9) <
                      1e-5,
                  "gpu ks mass n=%u", n);
            free(u0); free(cu);
        }
    }

    // 6. Synchronous GPU BM_ERR_NONFINITE detection across all 5 ops
    {
        float z[512];
        for (int i = 0; i < 512; i++) z[i] = 0.2f;
        z[7] = NAN;
        id<MTLBuffer> bnan = mk_sh(dev, sizeof z, z);
        id<MTLBuffer> bout = mk_sh(dev, sizeof z, NULL);
        bm_spectral_cheb_diff_desc cd = {
            1u, 1u, 17u, 1u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
        bm_spectral_poisson2d_desc pd = {
            1u, 16u, 16u, BM_SPECTRAL_DOMAIN_PERIODIC_2D, 1.0f, 6.2831853f,
            6.2831853f, 0u};
        bm_spectral_ns2d_desc nsd = {
            1u, 16u, 16u, 1u, 0.01f, 0.01f, 6.2831853f, 6.2831853f, 0u};
        bm_spectral_nls2d_desc nlsd = {
            1u, 16u, 16u, 1u, 0.01f, 1.0f, 6.2831853f, 6.2831853f, 0u};
        bm_spectral_ks1d_desc ksd = {1u, 16u, 1u, 0.1f, 32.0f, 0u};
        CHECK(bm_gpu_spectral_cheb_diff_f32(ctx, &cd, (__bridge void *)bnan,
                                            (__bridge void *)bout, NULL,
                                            NULL) == BM_ERR_NONFINITE,
              "gpu cheb nan");
        CHECK(bm_gpu_spectral_poisson2d_f32(ctx, &pd, (__bridge void *)bnan,
                                            (__bridge void *)bout, NULL,
                                            NULL) == BM_ERR_NONFINITE,
              "gpu pois nan");
        CHECK(bm_gpu_spectral_ns2d_f32(ctx, &nsd, (__bridge void *)bnan,
                                       (__bridge void *)bout, NULL, NULL, NULL,
                                       NULL) == BM_ERR_NONFINITE,
              "gpu ns nan");
        CHECK(bm_gpu_spectral_nls2d_f32(ctx, &nlsd, (__bridge void *)bnan, NULL,
                                        (__bridge void *)bout, NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "gpu nls nan");
        CHECK(bm_gpu_spectral_ks1d_f32(ctx, &ksd, (__bridge void *)bnan,
                                       (__bridge void *)bout, NULL, NULL) ==
                  BM_ERR_NONFINITE,
              "gpu ks nan");
    }

    bm_gpu_spectral_free(ctx);
}

static void test_hw_private_buffer_matrix(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_spectral *ctx_cpu = NULL, *ctx_het = NULL, *ctx_gpu = NULL,
                    *ctx_auto = NULL;
    CHECK(bm_gpu_spectral_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_SPECTRAL_CPU, &ctx_cpu, NULL, 0u) == BM_OK,
          "cpu ctx");
    CHECK(bm_gpu_spectral_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_SPECTRAL_HETERO, &ctx_het, NULL, 0u) ==
              BM_OK,
          "het ctx");
    CHECK(bm_gpu_spectral_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_SPECTRAL_GPU, &ctx_gpu, NULL, 0u) == BM_OK,
          "gpu ctx");
    CHECK(bm_gpu_spectral_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_SPECTRAL_AUTO, &ctx_auto, NULL, 0u) ==
              BM_OK,
          "auto ctx");

    float dat[512], pot[256], ref_out[512], got_out[512];
    for (int i = 0; i < 512; i++) dat[i] = 0.25f * sinf(0.17f * (float)i);
    for (int i = 0; i < 256; i++) pot[i] = 0.1f * cosf(0.09f * (float)i);

    // 1. cheb_diff minimal 1-item shape (B=1, ny=1, nx=5)
    bm_spectral_cheb_diff_desc cd = {
        1u, 1u, 5u, 1u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
    CHECK(bm_cpu_spectral_cheb_diff_f32(&cd, dat, ref_out, NULL, NULL) == BM_OK,
          "cpu cheb min");
    for (int ps = 0; ps < 2; ps++) {
        id<MTLBuffer> b0 = (ps == 0) ? mk_priv_from(dev, q, dat, 20u)
                                     : mk_sh(dev, 20u, dat);
        id<MTLBuffer> b1 = (ps == 1) ? mk_priv_from(dev, q, NULL, 20u)
                                     : mk_sh(dev, 20u, NULL);
        CHECK(bm_gpu_spectral_cheb_diff_f32(ctx_cpu, &cd, (__bridge void *)b0,
                                            (__bridge void *)b1, NULL, NULL) ==
                  BM_ERR_ARG,
              "cpu cheb priv %d", ps);
        CHECK(bm_gpu_spectral_cheb_diff_f32(ctx_het, &cd, (__bridge void *)b0,
                                            (__bridge void *)b1, NULL, NULL) ==
                  BM_ERR_ARG,
              "het cheb priv %d", ps);
    }
    {
        id<MTLBuffer> p0 = mk_priv_from(dev, q, dat, 20u);
        id<MTLBuffer> p1 = mk_priv_from(dev, q, NULL, 20u);
        CHECK(bm_gpu_spectral_cheb_diff_f32(ctx_auto, &cd, (__bridge void *)p0,
                                            (__bridge void *)p1, NULL, NULL) ==
                  BM_OK,
              "auto all-priv minimal cheb");
        read_priv(dev, q, p1, got_out, 20u);
        CHECK(rel_l2_f32_f32(got_out, ref_out, 5u, NULL) < 1e-4,
              "auto priv cheb parity");
    }

    // 2. poisson2d minimal 1-item (periodic 16x16 & CF 16x5)
    bm_spectral_poisson2d_desc pd_per = {
        1u, 16u, 16u, BM_SPECTRAL_DOMAIN_PERIODIC_2D, 1.0f, 6.2831853f,
        6.2831853f, 0u};
    bm_spectral_poisson2d_desc pd_cf = {
        1u, 16u, 5u, BM_SPECTRAL_DOMAIN_CHEB_FOURIER_2D, 1.0f, 2.0f, 6.2831853f,
        0u};
    for (int ps = 0; ps < 2; ps++) {
        id<MTLBuffer> b0 = (ps == 0) ? mk_priv_from(dev, q, dat, 1024u)
                                     : mk_sh(dev, 1024u, dat);
        id<MTLBuffer> b1 = (ps == 1) ? mk_priv_from(dev, q, NULL, 1024u)
                                     : mk_sh(dev, 1024u, NULL);
        CHECK(bm_gpu_spectral_poisson2d_f32(ctx_cpu, &pd_per, (__bridge void *)b0,
                                            (__bridge void *)b1, NULL, NULL) ==
                  BM_ERR_ARG,
              "cpu pois priv %d", ps);
        CHECK(bm_gpu_spectral_poisson2d_f32(ctx_het, &pd_per, (__bridge void *)b0,
                                            (__bridge void *)b1, NULL, NULL) ==
                  BM_ERR_ARG,
              "het pois priv %d", ps);
        CHECK(bm_gpu_spectral_poisson2d_f32(ctx_het, &pd_cf, (__bridge void *)b0,
                                            (__bridge void *)b1, NULL, NULL) ==
                  BM_ERR_ARG,
              "het cf priv %d", ps);
    }
    {
        id<MTLBuffer> p0 = mk_priv_from(dev, q, dat, 1024u);
        id<MTLBuffer> p1 = mk_priv_from(dev, q, NULL, 1024u);
        CHECK(bm_gpu_spectral_poisson2d_f32(ctx_auto, &pd_per,
                                            (__bridge void *)p0,
                                            (__bridge void *)p1, NULL, NULL) ==
                  BM_OK,
              "auto all-priv minimal pois per");
        CHECK(bm_gpu_spectral_poisson2d_f32(ctx_auto, &pd_cf,
                                            (__bridge void *)p0,
                                            (__bridge void *)p1, NULL, NULL) ==
                  BM_OK,
              "auto all-priv minimal pois cf");
    }

    // 3. ns2d minimal 1-item (16x16, 1 step) — test ALL 4 slots (w_in, w_out, ux, uy)
    bm_spectral_ns2d_desc nsd = {
        1u, 16u, 16u, 1u, 0.01f, 0.01f, 6.2831853f, 6.2831853f, 0u};
    for (int ps = 0; ps < 4; ps++) {
        id<MTLBuffer> b[4];
        for (int k = 0; k < 4; k++) {
            const void *src = (k == 0) ? dat : NULL;
            b[k] = (k == ps) ? mk_priv_from(dev, q, src, 1024u)
                             : mk_sh(dev, 1024u, src);
        }
        CHECK(bm_gpu_spectral_ns2d_f32(
                  ctx_cpu, &nsd, (__bridge void *)b[0], (__bridge void *)b[1],
                  (__bridge void *)b[2], (__bridge void *)b[3], NULL, NULL) ==
                  BM_ERR_ARG,
              "cpu ns priv %d", ps);
        CHECK(bm_gpu_spectral_ns2d_f32(
                  ctx_het, &nsd, (__bridge void *)b[0], (__bridge void *)b[1],
                  (__bridge void *)b[2], (__bridge void *)b[3], NULL, NULL) ==
                  BM_ERR_ARG,
              "het ns priv %d", ps);
    }
    {
        id<MTLBuffer> p0 = mk_priv_from(dev, q, dat, 1024u);
        id<MTLBuffer> p1 = mk_priv_from(dev, q, NULL, 1024u);
        id<MTLBuffer> p2 = mk_priv_from(dev, q, NULL, 1024u);
        id<MTLBuffer> p3 = mk_priv_from(dev, q, NULL, 1024u);
        CHECK(bm_gpu_spectral_ns2d_f32(ctx_auto, &nsd, (__bridge void *)p0,
                                       (__bridge void *)p1, (__bridge void *)p2,
                                       (__bridge void *)p3, NULL, NULL) == BM_OK,
              "auto all-priv minimal ns");
    }

    // 4. nls2d minimal 1-item (16x16, 1 step) — test ALL 3 slots (psi_in, pot, psi_out)
    bm_spectral_nls2d_desc nlsd = {
        1u, 16u, 16u, 1u, 0.01f, 1.0f, 6.2831853f, 6.2831853f, 0u};
    for (int ps = 0; ps < 3; ps++) {
        size_t szs[3] = {2048u, 1024u, 2048u};
        const void *srcs[3] = {dat, pot, NULL};
        id<MTLBuffer> b[3];
        for (int k = 0; k < 3; k++) {
            b[k] = (k == ps) ? mk_priv_from(dev, q, srcs[k], szs[k])
                             : mk_sh(dev, szs[k], srcs[k]);
        }
        CHECK(bm_gpu_spectral_nls2d_f32(
                  ctx_cpu, &nlsd, (__bridge void *)b[0], (__bridge void *)b[1],
                  (__bridge void *)b[2], NULL, NULL) == BM_ERR_ARG,
              "cpu nls priv %d", ps);
        CHECK(bm_gpu_spectral_nls2d_f32(
                  ctx_het, &nlsd, (__bridge void *)b[0], (__bridge void *)b[1],
                  (__bridge void *)b[2], NULL, NULL) == BM_ERR_ARG,
              "het nls priv %d", ps);
    }
    {
        id<MTLBuffer> p0 = mk_priv_from(dev, q, dat, 2048u);
        id<MTLBuffer> p1 = mk_priv_from(dev, q, pot, 1024u);
        id<MTLBuffer> p2 = mk_priv_from(dev, q, NULL, 2048u);
        CHECK(bm_gpu_spectral_nls2d_f32(ctx_auto, &nlsd, (__bridge void *)p0,
                                        (__bridge void *)p1,
                                        (__bridge void *)p2, NULL, NULL) ==
                  BM_OK,
              "auto all-priv minimal nls");
    }

    // 5. ks1d minimal 1-item (B=1, n=16, 1 step)
    bm_spectral_ks1d_desc ksd = {1u, 16u, 1u, 0.1f, 32.0f, 0u};
    for (int ps = 0; ps < 2; ps++) {
        id<MTLBuffer> b0 = (ps == 0) ? mk_priv_from(dev, q, dat, 64u)
                                     : mk_sh(dev, 64u, dat);
        id<MTLBuffer> b1 = (ps == 1) ? mk_priv_from(dev, q, NULL, 64u)
                                     : mk_sh(dev, 64u, NULL);
        CHECK(bm_gpu_spectral_ks1d_f32(ctx_cpu, &ksd, (__bridge void *)b0,
                                       (__bridge void *)b1, NULL, NULL) ==
                  BM_ERR_ARG,
              "cpu ks priv %d", ps);
        CHECK(bm_gpu_spectral_ks1d_f32(ctx_het, &ksd, (__bridge void *)b0,
                                       (__bridge void *)b1, NULL, NULL) ==
                  BM_ERR_ARG,
              "het ks priv %d", ps);
    }
    {
        id<MTLBuffer> p0 = mk_priv_from(dev, q, dat, 64u);
        id<MTLBuffer> p1 = mk_priv_from(dev, q, NULL, 64u);
        CHECK(bm_gpu_spectral_ks1d_f32(ctx_auto, &ksd, (__bridge void *)p0,
                                       (__bridge void *)p1, NULL, NULL) ==
                  BM_OK,
              "auto all-priv minimal ks");
        CHECK(bm_gpu_spectral_ks1d_f32(ctx_gpu, &ksd, (__bridge void *)p0,
                                       (__bridge void *)p1, NULL, NULL) ==
                  BM_OK,
              "gpu all-priv minimal ks");
    }

    bm_gpu_spectral_free(ctx_cpu);
    bm_gpu_spectral_free(ctx_het);
    bm_gpu_spectral_free(ctx_gpu);
    bm_gpu_spectral_free(ctx_auto);
}

static void test_hw_hetero_extreme_splits_and_recal66(id<MTLDevice> dev,
                                                      id<MTLCommandQueue> q)
{
    bm_gpu_spectral *ctx = NULL;
    CHECK(bm_gpu_spectral_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_SPECTRAL_HETERO, &ctx, NULL, 0u) == BM_OK,
          "create het ctx");
    CHECK(bm_gpu_spectral_set_split(ctx, -0.05f) == BM_ERR_ARG, "neg split");
    CHECK(bm_gpu_spectral_set_split(ctx, 1.0f) == BM_ERR_ARG, "split==1");
    CHECK(bm_gpu_spectral_set_split(ctx, NAN) == BM_ERR_ARG, "nan split");
    CHECK(bm_gpu_spectral_set_split(ctx, INFINITY) == BM_ERR_ARG, "inf split");

    const float splits[3] = {0.01f, 0.50f, 0.99f};

    // 1. cheb_diff extreme splits (B = 128, nx = 65 -> 128B cache-line-disjoint
    //    step = 32 so both 0.01 and 0.99 genuinely exercise concurrent GPU+CPU!)
    {
        const uint32_t B = 128u, nx = 65u;
        size_t tot = (size_t)B * nx;
        float *in = (float *)malloc(tot * sizeof(float));
        float *co = (float *)malloc(tot * sizeof(float));
        for (size_t i = 0u; i < tot; i++)
            in[i] = sinf(0.07f * (float)i) + 0.3f * cosf(0.19f * (float)i);
        bm_spectral_cheb_diff_desc d = {
            B, 1u, nx, 1u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
        bm_spectral_cheb_diff_info ci = {0};
        CHECK(bm_cpu_spectral_cheb_diff_f32(&d, in, co, NULL, &ci) == BM_OK,
              "cpu cheb het ref");
        id<MTLBuffer> bi = mk_sh(dev, tot * sizeof(float), in);
        id<MTLBuffer> bo = mk_sh(dev, tot * sizeof(float), NULL);
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_spectral_set_split(ctx, splits[s]) == BM_OK, "split");
            bm_spectral_cheb_diff_info hi = {0};
            CHECK(bm_gpu_spectral_cheb_diff_f32(ctx, &d, (__bridge void *)bi,
                                                (__bridge void *)bo, NULL,
                                                &hi) == BM_OK,
                  "het cheb s=%d", s);
            double ma = 0.0;
            CHECK(rel_l2_f32_f32((const float *)bo.contents, co, tot, &ma) <
                      2e-4,
                  "het cheb s=%d ma=%g", s, ma);
            CHECK(fabs(hi.out_l2 - ci.out_l2) / (ci.out_l2 + 1e-9) < 2e-4,
                  "het cheb l2 s=%d", s);
        }
        // >= 66 back-to-back adaptive calls with info == NULL (triggers 64-call
        // periodic recalibration on both a medium GPU+CPU shape AND a tiny
        // CPU-fallback shape!)
        CHECK(bm_gpu_spectral_set_split(ctx, 0.0f) == BM_OK, "adaptive");
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_spectral_cheb_diff_f32(ctx, &d, (__bridge void *)bi,
                                                (__bridge void *)bo, NULL,
                                                NULL) == BM_OK,
                  "het cheb recal %d", call);
        }
        CHECK(rel_l2_f32_f32((const float *)bo.contents, co, tot, NULL) < 2e-4,
              "het cheb post-66 parity");

        // Tiny shape (B=64, nx=5 -> CPU fallback frac <= 0.0, verifies
        // hetero_record_cpu_fallback increments tr->calls & triggers MIN_FRAC
        // recalibration probe at call 64 with info == NULL!)
        bm_spectral_cheb_diff_desc d_tiny = {
            64u, 1u, 5u, 1u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
        float co_tiny[64 * 5];
        CHECK(bm_cpu_spectral_cheb_diff_f32(&d_tiny, in, co_tiny, NULL, NULL) ==
                  BM_OK,
              "cpu tiny ref");
        for (int call = 0; call < 68; call++) {
            CHECK(bm_gpu_spectral_cheb_diff_f32(
                      ctx, &d_tiny, (__bridge void *)bi, (__bridge void *)bo,
                      NULL, NULL) == BM_OK,
                  "het cheb tiny recal %d", call);
        }
        CHECK(rel_l2_f32_f32((const float *)bo.contents, co_tiny, 64u * 5u,
                             NULL) < 2e-4,
              "het cheb tiny post-68 parity");
        free(in); free(co);
    }

    // 2. poisson2d, ns2d, nls2d, ks1d extreme splits (0.01 & 0.99)
    {
        const uint32_t B = 8u, ny = 32u, nx = 32u;
        size_t tot = (size_t)B * ny * nx;
        float *in = (float *)malloc(tot * sizeof(float));
        float *co = (float *)malloc(tot * sizeof(float));
        float *cux = (float *)malloc(tot * sizeof(float));
        float *cuy = (float *)malloc(tot * sizeof(float));
        float *p0 = (float *)malloc(2u * tot * sizeof(float));
        float *cp = (float *)malloc(2u * tot * sizeof(float));
        for (size_t i = 0u; i < tot; i++) {
            in[i] = 0.6f * sinf(0.11f * (float)i) + 0.3f * cosf(0.23f * (float)i);
            p0[2u * i] = 0.5f * cosf(0.09f * (float)i);
            p0[2u * i + 1u] = 0.5f * sinf(0.13f * (float)i);
        }
        id<MTLBuffer> bi = mk_sh(dev, tot * sizeof(float), in);
        id<MTLBuffer> bo = mk_sh(dev, tot * sizeof(float), NULL);
        id<MTLBuffer> bux = mk_sh(dev, tot * sizeof(float), NULL);
        id<MTLBuffer> buy = mk_sh(dev, tot * sizeof(float), NULL);
        id<MTLBuffer> bp0 = mk_sh(dev, 2u * tot * sizeof(float), p0);
        id<MTLBuffer> bp1 = mk_sh(dev, 2u * tot * sizeof(float), NULL);

        bm_spectral_poisson2d_desc pd = {
            B, ny, nx, BM_SPECTRAL_DOMAIN_PERIODIC_2D, 1.0f, 6.2831853f,
            6.2831853f, 0u};
        CHECK(bm_cpu_spectral_poisson2d_f32(&pd, in, co, NULL, NULL) == BM_OK,
              "cpu pois het ref");
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_spectral_set_split(ctx, splits[s]) == BM_OK, "sp");
            CHECK(bm_gpu_spectral_poisson2d_f32(ctx, &pd, (__bridge void *)bi,
                                                (__bridge void *)bo, NULL,
                                                NULL) == BM_OK,
                  "het pois s=%d", s);
            CHECK(rel_l2_f32_f32((const float *)bo.contents, co, tot, NULL) <
                      2e-4,
                  "het pois par s=%d", s);
        }

        bm_spectral_ns2d_desc nsd = {
            B, ny, nx, 2u, 0.01f, 0.02f, 6.2831853f, 6.2831853f, 0u};
        CHECK(bm_cpu_spectral_ns2d_f32(&nsd, in, co, cux, cuy, NULL, NULL) ==
                  BM_OK,
              "cpu ns het ref");
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_spectral_set_split(ctx, splits[s]) == BM_OK, "sp");
            CHECK(bm_gpu_spectral_ns2d_f32(
                      ctx, &nsd, (__bridge void *)bi, (__bridge void *)bo,
                      (__bridge void *)bux, (__bridge void *)buy, NULL, NULL) ==
                      BM_OK,
                  "het ns s=%d", s);
            CHECK(rel_l2_f32_f32((const float *)bo.contents, co, tot, NULL) <
                      2e-4 &&
                      rel_l2_f32_f32((const float *)bux.contents, cux, tot,
                                     NULL) < 2e-4,
                  "het ns par s=%d", s);
        }

        bm_spectral_nls2d_desc nlsd = {
            B, ny, nx, 3u, 0.01f, 1.0f, 6.2831853f, 6.2831853f, 0u};
        CHECK(bm_cpu_spectral_nls2d_f32(&nlsd, p0, NULL, cp, NULL, NULL) ==
                  BM_OK,
              "cpu nls het ref");
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_spectral_set_split(ctx, splits[s]) == BM_OK, "sp");
            CHECK(bm_gpu_spectral_nls2d_f32(ctx, &nlsd, (__bridge void *)bp0,
                                            NULL, (__bridge void *)bp1, NULL,
                                            NULL) == BM_OK,
                  "het nls s=%d", s);
            CHECK(rel_l2_f32_f32((const float *)bp1.contents, cp, 2u * tot,
                                 NULL) < 2e-4,
                  "het nls par s=%d", s);
        }

        bm_spectral_ks1d_desc ksd = {64u, 64u, 5u, 0.1f, 64.0f, 0u};
        CHECK(bm_cpu_spectral_ks1d_f32(&ksd, in, co, NULL, NULL) == BM_OK,
              "cpu ks het ref");
        for (int s = 0; s < 3; s++) {
            CHECK(bm_gpu_spectral_set_split(ctx, splits[s]) == BM_OK, "sp");
            CHECK(bm_gpu_spectral_ks1d_f32(ctx, &ksd, (__bridge void *)bi,
                                           (__bridge void *)bo, NULL, NULL) ==
                      BM_OK,
                  "het ks s=%d", s);
            CHECK(rel_l2_f32_f32((const float *)bo.contents, co, 64u * 64u,
                                 NULL) < 2e-4,
                  "het ks par s=%d", s);
        }
        // 66-call adaptive recalibration on ks1d with info == NULL
        CHECK(bm_gpu_spectral_set_split(ctx, 0.0f) == BM_OK, "ks adapt");
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_spectral_ks1d_f32(ctx, &ksd, (__bridge void *)bi,
                                           (__bridge void *)bo, NULL, NULL) ==
                      BM_OK,
                  "het ks recal %d", call);
        }
        CHECK(rel_l2_f32_f32((const float *)bo.contents, co, 64u * 64u, NULL) <
                  2e-4,
              "het ks post-66 parity");

        free(in); free(co); free(cux); free(cuy); free(p0); free(cp);
    }

    bm_gpu_spectral_free(ctx);
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_spectral *ctx = NULL;
    CHECK(bm_gpu_spectral_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_SPECTRAL_GPU, &ctx, NULL, 0u) == BM_OK,
          "create encode ctx");

    const size_t off4 = 4u;
    const uint32_t ny = 16u, nx = 16u, nx_c = 17u, n_ks = 32u;
    const size_t plane = (size_t)ny * nx;
    const size_t plane_c = (size_t)ny * nx_c;
    float in_c[16 * 17], in_p[16 * 16], pot[16 * 16], psi_in[16 * 16 * 2],
        ks_in[32];
    float ref_c[16 * 17], ref_p[16 * 16], ref_w[16 * 16], ref_ux[16 * 16],
        ref_uy[16 * 16], ref_psi[16 * 16 * 2], ref_ks[32];

    for (size_t i = 0u; i < plane_c; i++)
        in_c[i] = sinf(0.11f * (float)i) + 0.2f * cosf(0.27f * (float)i);
    for (size_t i = 0u; i < plane; i++) {
        in_p[i] = 0.8f * sinf(0.19f * (float)i);
        pot[i] = 0.1f * cosf(0.13f * (float)i);
        psi_in[2u * i] = 0.5f * cosf(0.07f * (float)i);
        psi_in[2u * i + 1u] = 0.5f * sinf(0.09f * (float)i);
    }
    for (uint32_t i = 0u; i < n_ks; i++)
        ks_in[i] = cosf(2.0f * (float)M_PI * (float)i / (float)n_ks);

    bm_spectral_cheb_diff_desc cd = {
        1u, ny, nx_c, 1u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
    bm_spectral_poisson2d_desc pd = {
        1u, ny, nx, BM_SPECTRAL_DOMAIN_PERIODIC_2D, 1.0f, 6.2831853f,
        6.2831853f, 0u};
    bm_spectral_ns2d_desc nsd = {
        1u, ny, nx, 2u, 0.01f, 0.02f, 6.2831853f, 6.2831853f, 0u};
    bm_spectral_nls2d_desc nlsd = {
        1u, ny, nx, 3u, 0.01f, 1.0f, 6.2831853f, 6.2831853f, 0u};
    bm_spectral_ks1d_desc ksd = {1u, n_ks, 4u, 0.1f, 64.0f, 0u};

    CHECK(bm_cpu_spectral_cheb_diff_f32(&cd, in_c, ref_c, NULL, NULL) == BM_OK,
          "cpu ref c");
    CHECK(bm_cpu_spectral_poisson2d_f32(&pd, in_p, ref_p, NULL, NULL) == BM_OK,
          "cpu ref p");
    CHECK(bm_cpu_spectral_ns2d_f32(&nsd, in_p, ref_w, ref_ux, ref_uy, NULL,
                                   NULL) == BM_OK,
          "cpu ref ns");
    CHECK(bm_cpu_spectral_nls2d_f32(&nlsd, psi_in, pot, ref_psi, NULL, NULL) ==
              BM_OK,
          "cpu ref nls");
    CHECK(bm_cpu_spectral_ks1d_f32(&ksd, ks_in, ref_ks, NULL, NULL) == BM_OK,
          "cpu ref ks");

    // ALL input & output & summary buffers placed at off4 = 4u with 0xA5 canaries!
    id<MTLBuffer> bi_c = mk_canary_buf(dev, off4, plane_c * 4u);
    id<MTLBuffer> bi_p = mk_canary_buf(dev, off4, plane * 4u);
    id<MTLBuffer> bi_pot = mk_canary_buf(dev, off4, plane * 4u);
    id<MTLBuffer> bi_psi = mk_canary_buf(dev, off4, plane * 8u);
    id<MTLBuffer> bi_ks = mk_canary_buf(dev, off4, n_ks * 4u);
    memcpy((uint8_t *)bi_c.contents + off4, in_c, plane_c * 4u);
    memcpy((uint8_t *)bi_p.contents + off4, in_p, plane * 4u);
    memcpy((uint8_t *)bi_pot.contents + off4, pot, plane * 4u);
    memcpy((uint8_t *)bi_psi.contents + off4, psi_in, plane * 8u);
    memcpy((uint8_t *)bi_ks.contents + off4, ks_in, n_ks * 4u);

    id<MTLBuffer> bo_c = mk_canary_buf(dev, off4, plane_c * 4u);
    id<MTLBuffer> bs_c = mk_canary_buf(dev, off4, 16u);
    id<MTLBuffer> bo_p = mk_canary_buf(dev, off4, plane * 4u);
    id<MTLBuffer> bs_p = mk_canary_buf(dev, off4, 16u);
    id<MTLBuffer> bo_w = mk_canary_buf(dev, off4, plane * 4u);
    id<MTLBuffer> bo_ux = mk_canary_buf(dev, off4, plane * 4u);
    id<MTLBuffer> bo_uy = mk_canary_buf(dev, off4, plane * 4u);
    id<MTLBuffer> bs_ns = mk_canary_buf(dev, off4, 16u);
    id<MTLBuffer> bo_psi = mk_canary_buf(dev, off4, plane * 8u);
    id<MTLBuffer> bs_nls = mk_canary_buf(dev, off4, 16u);
    id<MTLBuffer> bo_ks = mk_canary_buf(dev, off4, n_ks * 4u);
    id<MTLBuffer> bs_ks = mk_canary_buf(dev, off4, 16u);

    // Chain ALL 5 operations into ONE single MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    // Verify bad alignment & overlap are cleanly rejected before opening encoder
    CHECK(bm_gpu_spectral_cheb_diff_f32_encode(
              ctx, (__bridge void *)cb, &cd, (__bridge void *)bi_c, 2u,
              (__bridge void *)bo_c, off4, NULL, 0u, NULL) == BM_ERR_ARG,
          "bad align 2u");
    CHECK(bm_gpu_spectral_cheb_diff_f32_encode(
              ctx, (__bridge void *)cb, &cd, (__bridge void *)bi_c, off4,
              (__bridge void *)bi_c, off4 + 8u, NULL, 0u, NULL) == BM_ERR_ARG,
          "same-buf overlap");

    CHECK(bm_gpu_spectral_cheb_diff_f32_encode(
              ctx, (__bridge void *)cb, &cd, (__bridge void *)bi_c, off4,
              (__bridge void *)bo_c, off4, (__bridge void *)bs_c, off4, NULL) ==
              BM_OK,
          "encode cheb");
    CHECK(bm_gpu_spectral_poisson2d_f32_encode(
              ctx, (__bridge void *)cb, &pd, (__bridge void *)bi_p, off4,
              (__bridge void *)bo_p, off4, (__bridge void *)bs_p, off4, NULL) ==
              BM_OK,
          "encode pois");
    CHECK(bm_gpu_spectral_ns2d_f32_encode(
              ctx, (__bridge void *)cb, &nsd, (__bridge void *)bi_p, off4,
              (__bridge void *)bo_w, off4, (__bridge void *)bo_ux, off4,
              (__bridge void *)bo_uy, off4, (__bridge void *)bs_ns, off4,
              NULL) == BM_OK,
          "encode ns");
    CHECK(bm_gpu_spectral_nls2d_f32_encode(
              ctx, (__bridge void *)cb, &nlsd, (__bridge void *)bi_psi, off4,
              (__bridge void *)bi_pot, off4, (__bridge void *)bo_psi, off4,
              (__bridge void *)bs_nls, off4, NULL) == BM_OK,
          "encode nls");
    CHECK(bm_gpu_spectral_ks1d_f32_encode(
              ctx, (__bridge void *)cb, &ksd, (__bridge void *)bi_ks, off4,
              (__bridge void *)bo_ks, off4, (__bridge void *)bs_ks, off4,
              NULL) == BM_OK,
          "encode ks");

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "chained CB failed");

    // Verify ALL 12 output/summary canary buffers untouched!
    CHECK(check_canary_buf(bo_c, off4, plane_c * 4u), "canary cheb");
    CHECK(check_canary_buf(bs_c, off4, 16u), "canary cheb sm");
    CHECK(check_canary_buf(bo_p, off4, plane * 4u), "canary pois");
    CHECK(check_canary_buf(bs_p, off4, 16u), "canary pois sm");
    CHECK(check_canary_buf(bo_w, off4, plane * 4u), "canary ns w");
    CHECK(check_canary_buf(bo_ux, off4, plane * 4u), "canary ns ux");
    CHECK(check_canary_buf(bo_uy, off4, plane * 4u), "canary ns uy");
    CHECK(check_canary_buf(bs_ns, off4, 16u), "canary ns sm");
    CHECK(check_canary_buf(bo_psi, off4, plane * 8u), "canary nls psi");
    CHECK(check_canary_buf(bs_nls, off4, 16u), "canary nls sm");
    CHECK(check_canary_buf(bo_ks, off4, n_ks * 4u), "canary ks");
    CHECK(check_canary_buf(bs_ks, off4, 16u), "canary ks sm");

    // Verify all 5 summary[3] == 0.0f and exact parity at off4 = 4u!
    id<MTLBuffer> sms[5] = {bs_c, bs_p, bs_ns, bs_nls, bs_ks};
    for (int k = 0; k < 5; k++) {
        float sm[4];
        memcpy(sm, (uint8_t *)sms[k].contents + off4, 16u);
        CHECK(sm[3] == 0.0f, "encode summary %d err=%g", k, sm[3]);
    }
    CHECK(rel_l2_f32_f32((const float *)((uint8_t *)bo_c.contents + off4),
                         ref_c, plane_c, NULL) < 2e-4,
          "encode cheb parity");
    CHECK(rel_l2_f32_f32((const float *)((uint8_t *)bo_p.contents + off4),
                         ref_p, plane, NULL) < 2e-4,
          "encode pois parity");
    CHECK(rel_l2_f32_f32((const float *)((uint8_t *)bo_w.contents + off4),
                         ref_w, plane, NULL) < 2e-4 &&
              rel_l2_f32_f32((const float *)((uint8_t *)bo_ux.contents + off4),
                             ref_ux, plane, NULL) < 2e-4 &&
              rel_l2_f32_f32((const float *)((uint8_t *)bo_uy.contents + off4),
                             ref_uy, plane, NULL) < 2e-4,
          "encode ns parity");
    CHECK(rel_l2_f32_f32((const float *)((uint8_t *)bo_psi.contents + off4),
                         ref_psi, 2u * plane, NULL) < 2e-4,
          "encode nls parity");
    CHECK(rel_l2_f32_f32((const float *)((uint8_t *)bo_ks.contents + off4),
                         ref_ks, n_ks, NULL) < 2e-4,
          "encode ks parity");

    // Negative summary code test: NaN in im component of psi_in -> summary[3] == 1.0f!
    psi_in[11] = NAN;
    id<MTLBuffer> bi_psi_nan = mk_sh(dev, plane * 8u, psi_in);
    id<MTLBuffer> sm_nf = mk_sh(dev, 16u, NULL);
    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK(bm_gpu_spectral_nls2d_f32_encode(
              ctx, (__bridge void *)cb2, &nlsd, (__bridge void *)bi_psi_nan, 0u,
              NULL, 0u, (__bridge void *)bo_psi, off4, (__bridge void *)sm_nf,
              0u, NULL) == BM_OK,
          "encode nls nan");
    [cb2 commit];
    [cb2 waitUntilCompleted];
    CHECK(((const float *)sm_nf.contents)[3] == 1.0f,
          "nls nan summary[3]=%g != 1.0f", ((const float *)sm_nf.contents)[3]);

    bm_gpu_spectral_free(ctx);
}

typedef struct gpu_tsan_arg {
    bm_gpu_spectral *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    int tid;
    int err;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *varg)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)varg;
    @autoreleasepool {
        const uint32_t ny = 16u, nx = 16u, nx_c = 17u;
        const size_t plane = (size_t)ny * nx, plane_c = (size_t)ny * nx_c;
        float in_c[16 * 17 * 2], in_p[16 * 16 * 2], psi_in[16 * 16 * 4];
        for (size_t i = 0u; i < plane_c * 2u; i++)
            in_c[i] = sinf(0.11f * (float)i + (float)a->tid);
        for (size_t i = 0u; i < plane * 2u; i++)
            in_p[i] = cosf(0.13f * (float)i + (float)a->tid);
        for (size_t i = 0u; i < plane * 4u; i++)
            psi_in[i] = 0.4f * sinf(0.09f * (float)i + (float)a->tid);

        id<MTLBuffer> bic = mk_sh(a->dev, sizeof in_c, in_c);
        id<MTLBuffer> boc = mk_sh(a->dev, sizeof in_c, NULL);
        id<MTLBuffer> bip = mk_sh(a->dev, sizeof in_p, in_p);
        id<MTLBuffer> bop = mk_sh(a->dev, sizeof in_p, NULL);
        id<MTLBuffer> bipsi = mk_sh(a->dev, sizeof psi_in, psi_in);
        id<MTLBuffer> bopsi = mk_sh(a->dev, sizeof psi_in, NULL);

        bm_spectral_cheb_diff_desc cd = {
            2u, ny, nx_c, 1u, BM_SPECTRAL_CHEB_AXIS_X, 2.0f, 0.0f, 0u};
        bm_spectral_poisson2d_desc pd = {
            2u, ny, nx, BM_SPECTRAL_DOMAIN_PERIODIC_2D, 1.0f, 6.2831853f,
            6.2831853f, 0u};
        bm_spectral_ns2d_desc nsd = {
            2u, ny, nx, 2u, 0.01f, 0.02f, 6.2831853f, 6.2831853f, 0u};
        bm_spectral_nls2d_desc nlsd = {
            2u, ny, nx, 2u, 0.01f, 1.0f, 6.2831853f, 6.2831853f, 0u};
        bm_spectral_ks1d_desc ksd = {8u, 32u, 4u, 0.1f, 64.0f, 0u};

        for (int it = 0; it < 2; it++) {
            if (bm_gpu_spectral_cheb_diff_f32(a->ctx, &cd, (__bridge void *)bic,
                                              (__bridge void *)boc, NULL,
                                              NULL) != BM_OK ||
                bm_gpu_spectral_poisson2d_f32(a->ctx, &pd, (__bridge void *)bip,
                                              (__bridge void *)bop, NULL,
                                              NULL) != BM_OK ||
                bm_gpu_spectral_ns2d_f32(a->ctx, &nsd, (__bridge void *)bip,
                                         (__bridge void *)bop, NULL, NULL, NULL,
                                         NULL) != BM_OK ||
                bm_gpu_spectral_nls2d_f32(a->ctx, &nlsd, (__bridge void *)bipsi,
                                          NULL, (__bridge void *)bopsi, NULL,
                                          NULL) != BM_OK ||
                bm_gpu_spectral_ks1d_f32(a->ctx, &ksd, (__bridge void *)bip,
                                         (__bridge void *)bop, NULL, NULL) !=
                    BM_OK) {
                a->err = 1;
                return NULL;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_spectral_ks1d_f32_encode(
                    a->ctx, (__bridge void *)cb, &ksd, (__bridge void *)bip, 0u,
                    (__bridge void *)bop, 0u, NULL, 0u, NULL) != BM_OK) {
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
    bm_gpu_spectral *ctx = NULL;
    CHECK(bm_gpu_spectral_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_SPECTRAL_HETERO, &ctx, NULL, 0u) == BM_OK,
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
    bm_gpu_spectral_free(ctx);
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
            if (g_fail == 0) printf("test_spectral hw: PASS\n");
            return g_fail == 0 ? 0 : 1;
        }
        test_validators_and_guards();
        test_cpu_cheb_diff_exactness_and_parity();
        test_cpu_poisson2d_exactness_and_parity();
        test_cpu_ns2d_physics_and_parity();
        test_cpu_nls2d_physics_and_parity();
        test_cpu_ks1d_physics_and_parity();
        test_cpu_tsan_stress();
        if (g_fail == 0) printf("test_spectral cpu: PASS\n");
        return g_fail == 0 ? 0 : 1;
    }
}
