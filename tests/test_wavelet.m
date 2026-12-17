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

#include <baremetal/wavelet.h>

static int g_fails = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, (msg));    \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

#define CHECK_EQ_ST(got, want, msg)                                            \
    do {                                                                       \
        bm_status _g = (got);                                                  \
        bm_status _w = (want);                                                 \
        if (_g != _w) {                                                        \
            fprintf(stderr, "FAIL %s:%d: %s (got %d %s, want %d %s)\n",        \
                    __FILE__, __LINE__, (msg), (int)_g, bm_status_str(_g),     \
                    (int)_w, bm_status_str(_w));                               \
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

static inline double rng_sym(uint64_t *s, double mag)
{
    return (2.0 * ((double)(sm64(s) >> 11) * 0x1.0p-53) - 1.0) * mag;
}

static double rel_l2_f32_f64(const float *got, const double *ref, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) return INFINITY;
        double d = (double)got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    return sqrt(num) / (sqrt(den) + 1e-12);
}

static double rel_l2_f32_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num) / (sqrt(den) + 1e-12);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Implementation (1D, 2D, 3D, Denoise, CS-MRI)
// ---------------------------------------------------------------------------

static const double R_PI = 3.14159265358979323846264338327950288;
static const double R_INV_SQ2 = 0.70710678118654752440084436210484904;
static const double R_CDF97_A = -1.586134342059924;
static const double R_CDF97_B = -0.052980118572961;
static const double R_CDF97_G = 0.882911075530934;
static const double R_CDF97_D = 0.443506852043971;
static const double R_CDF97_KL = 1.1496043988602418;
static const double R_CDF97_KH = 0.8698644516247808;
static const double R_DB4_C0 = 1.7320508075688772935;
static const double R_DB4_C1 = 0.4330127018922193234;
static const double R_DB4_C2 = -0.0669872981077806766;
static const double R_DB4_KL = 0.5176380902050415247;
static const double R_DB4_KH = 1.9318516525781365735;

static void ref_dwt1d_step(double *x, uint32_t n, bm_wavelet_family fam,
                           bm_wavelet_boundary bnd)
{
    if (n < 2u) return;
    const uint32_t nL = (n + 1u) / 2u, nH = n / 2u;
    double *tmp = (double *)malloc((size_t)n * sizeof(double));
    double *s = tmp, *d = tmp + nL;
    for (uint32_t k = 0u; k < nH; k++) {
        s[k] = x[2u * k];
        d[k] = x[2u * k + 1u];
    }
    if (nL > nH) s[nH] = x[2u * nH];

    if (fam == BM_WAVELET_HAAR) {
        for (uint32_t k = 0u; k < nH; k++) {
            double a = s[k], b = d[k];
            s[k] = (a + b) * R_INV_SQ2;
            d[k] = (b - a) * R_INV_SQ2;
        }
    } else if (fam == BM_WAVELET_CDF53 || fam == BM_WAVELET_CDF97) {
        const double a = (fam == BM_WAVELET_CDF53) ? -0.5 : R_CDF97_A;
        const double b = (fam == BM_WAVELET_CDF53) ? 0.25 : R_CDF97_B;
        for (uint32_t k = 0u; k < nH; k++) {
            double sr = (k + 1u < nL) ? s[k + 1u]
                                      : (bnd == BM_WAVELET_SYMMETRIC ? s[nL - 1u]
                                                                     : s[0u]);
            d[k] += a * (s[k] + sr);
        }
        for (uint32_t k = 0u; k < nL; k++) {
            double dl = (k > 0u) ? d[k - 1u]
                                 : (bnd == BM_WAVELET_SYMMETRIC ? d[0u]
                                                                : d[nH - 1u]);
            double dr = (k < nH) ? d[k]
                                 : (bnd == BM_WAVELET_SYMMETRIC ? d[nH - 1u]
                                                                : d[0u]);
            s[k] += b * (dl + dr);
        }
        if (fam == BM_WAVELET_CDF97) {
            for (uint32_t k = 0u; k < nH; k++) {
                double sr = (k + 1u < nL)
                                ? s[k + 1u]
                                : (bnd == BM_WAVELET_SYMMETRIC ? s[nL - 1u]
                                                               : s[0u]);
                d[k] += R_CDF97_G * (s[k] + sr);
            }
            for (uint32_t k = 0u; k < nL; k++) {
                double dl = (k > 0u) ? d[k - 1u]
                                     : (bnd == BM_WAVELET_SYMMETRIC ? d[0u]
                                                                    : d[nH - 1u]);
                double dr = (k < nH) ? d[k]
                                     : (bnd == BM_WAVELET_SYMMETRIC ? d[nH - 1u]
                                                                    : d[0u]);
                s[k] = (s[k] + R_CDF97_D * (dl + dr)) * R_CDF97_KL;
            }
            for (uint32_t k = 0u; k < nH; k++) d[k] *= R_CDF97_KH;
        }
    } else {
        for (uint32_t k = 0u; k < nH; k++) s[k] += R_DB4_C0 * d[k];
        for (uint32_t k = 0u; k < nH; k++) {
            double sp = (k > 0u) ? s[k - 1u]
                                 : (bnd == BM_WAVELET_SYMMETRIC ? s[0u]
                                                                : s[nH - 1u]);
            d[k] -= R_DB4_C1 * s[k] + R_DB4_C2 * sp;
        }
        for (uint32_t k = 0u; k < nH; k++) {
            double dn = (k + 1u < nH) ? d[k + 1u]
                                      : (bnd == BM_WAVELET_SYMMETRIC ? d[nH - 1u]
                                                                     : d[0u]);
            s[k] = (s[k] - dn) * R_DB4_KL;
        }
        for (uint32_t k = 0u; k < nH; k++) d[k] *= R_DB4_KH;
    }
    memcpy(x, tmp, (size_t)n * sizeof(double));
    free(tmp);
}

static void ref_idwt1d_step(double *x, uint32_t n, bm_wavelet_family fam,
                            bm_wavelet_boundary bnd)
{
    if (n < 2u) return;
    const uint32_t nL = (n + 1u) / 2u, nH = n / 2u;
    double *s = (double *)malloc((size_t)n * sizeof(double));
    memcpy(s, x, (size_t)n * sizeof(double));
    double *d = s + nL;

    if (fam == BM_WAVELET_HAAR) {
        for (uint32_t k = 0u; k < nH; k++) {
            double sv = s[k], dv = d[k];
            x[2u * k] = (sv - dv) * R_INV_SQ2;
            x[2u * k + 1u] = (sv + dv) * R_INV_SQ2;
        }
        if (nL > nH) x[2u * nH] = s[nH];
        free(s);
        return;
    }
    if (fam == BM_WAVELET_CDF53 || fam == BM_WAVELET_CDF97) {
        if (fam == BM_WAVELET_CDF97) {
            for (uint32_t k = 0u; k < nL; k++) s[k] *= R_CDF97_KH;
            for (uint32_t k = 0u; k < nH; k++) d[k] *= R_CDF97_KL;
            for (uint32_t k = 0u; k < nL; k++) {
                double dl = (k > 0u) ? d[k - 1u]
                                     : (bnd == BM_WAVELET_SYMMETRIC ? d[0u]
                                                                    : d[nH - 1u]);
                double dr = (k < nH) ? d[k]
                                     : (bnd == BM_WAVELET_SYMMETRIC ? d[nH - 1u]
                                                                    : d[0u]);
                s[k] -= R_CDF97_D * (dl + dr);
            }
            for (uint32_t k = 0u; k < nH; k++) {
                double sr = (k + 1u < nL)
                                ? s[k + 1u]
                                : (bnd == BM_WAVELET_SYMMETRIC ? s[nL - 1u]
                                                               : s[0u]);
                d[k] -= R_CDF97_G * (s[k] + sr);
            }
        }
        const double a = (fam == BM_WAVELET_CDF53) ? -0.5 : R_CDF97_A;
        const double b = (fam == BM_WAVELET_CDF53) ? 0.25 : R_CDF97_B;
        for (uint32_t k = 0u; k < nL; k++) {
            double dl = (k > 0u) ? d[k - 1u]
                                 : (bnd == BM_WAVELET_SYMMETRIC ? d[0u]
                                                                : d[nH - 1u]);
            double dr = (k < nH) ? d[k]
                                 : (bnd == BM_WAVELET_SYMMETRIC ? d[nH - 1u]
                                                                : d[0u]);
            s[k] -= b * (dl + dr);
        }
        for (uint32_t k = 0u; k < nH; k++) {
            double sr = (k + 1u < nL) ? s[k + 1u]
                                      : (bnd == BM_WAVELET_SYMMETRIC ? s[nL - 1u]
                                                                     : s[0u]);
            d[k] -= a * (s[k] + sr);
        }
    } else {
        for (uint32_t k = 0u; k < nH; k++) {
            s[k] *= R_DB4_KH;
            d[k] *= R_DB4_KL;
        }
        for (uint32_t k = 0u; k < nH; k++) {
            double dn = (k + 1u < nH) ? d[k + 1u]
                                      : (bnd == BM_WAVELET_SYMMETRIC ? d[nH - 1u]
                                                                     : d[0u]);
            s[k] += dn;
        }
        for (uint32_t k = 0u; k < nH; k++) {
            double sp = (k > 0u) ? s[k - 1u]
                                 : (bnd == BM_WAVELET_SYMMETRIC ? s[0u]
                                                                : s[nH - 1u]);
            d[k] += R_DB4_C1 * s[k] + R_DB4_C2 * sp;
        }
        for (uint32_t k = 0u; k < nH; k++) s[k] -= R_DB4_C0 * d[k];
    }
    for (uint32_t k = 0u; k < nH; k++) {
        x[2u * k] = s[k];
        x[2u * k + 1u] = d[k];
    }
    if (nL > nH) x[2u * nH] = s[nH];
    free(s);
}

static void ref_dwt1d(const float *in, double *out, uint32_t B, uint32_t N,
                      uint32_t levels, bm_wavelet_family fam,
                      bm_wavelet_boundary bnd)
{
    for (uint32_t b = 0u; b < B; b++) {
        double *o = out + (size_t)b * N;
        for (uint32_t i = 0u; i < N; i++) o[i] = (double)in[(size_t)b * N + i];
        uint32_t cur = N;
        for (uint32_t l = 0u; l < levels; l++) {
            ref_dwt1d_step(o, cur, fam, bnd);
            cur = (cur + 1u) / 2u;
        }
    }
}

static void ref_dwt2d_plane(double *p, uint32_t H, uint32_t W, uint32_t levels,
                            bm_wavelet_family fam, bm_wavelet_boundary bnd)
{
    double *col = (double *)malloc((size_t)H * sizeof(double));
    uint32_t ch = H, cw = W;
    for (uint32_t l = 0u; l < levels; l++) {
        for (uint32_t r = 0u; r < ch; r++)
            ref_dwt1d_step(p + (size_t)r * W, cw, fam, bnd);
        for (uint32_t c = 0u; c < cw; c++) {
            for (uint32_t r = 0u; r < ch; r++) col[r] = p[(size_t)r * W + c];
            ref_dwt1d_step(col, ch, fam, bnd);
            for (uint32_t r = 0u; r < ch; r++) p[(size_t)r * W + c] = col[r];
        }
        ch = (ch + 1u) / 2u;
        cw = (cw + 1u) / 2u;
    }
    free(col);
}

static void ref_idwt2d_plane(double *p, uint32_t H, uint32_t W, uint32_t levels,
                             bm_wavelet_family fam, bm_wavelet_boundary bnd)
{
    uint32_t hs[BM_WAVELET_MAX_LEVELS], ws[BM_WAVELET_MAX_LEVELS];
    uint32_t ch = H, cw = W;
    for (uint32_t l = 0u; l < levels; l++) {
        hs[l] = ch; ws[l] = cw;
        ch = (ch + 1u) / 2u; cw = (cw + 1u) / 2u;
    }
    double *col = (double *)malloc((size_t)H * sizeof(double));
    for (uint32_t step = 0u; step < levels; step++) {
        uint32_t l = levels - 1u - step;
        uint32_t lh = hs[l], lw = ws[l];
        for (uint32_t c = 0u; c < lw; c++) {
            for (uint32_t r = 0u; r < lh; r++) col[r] = p[(size_t)r * W + c];
            ref_idwt1d_step(col, lh, fam, bnd);
            for (uint32_t r = 0u; r < lh; r++) p[(size_t)r * W + c] = col[r];
        }
        for (uint32_t r = 0u; r < lh; r++)
            ref_idwt1d_step(p + (size_t)r * W, lw, fam, bnd);
    }
    free(col);
}

static void ref_dwt3d_exact(const float *in, double *out, uint32_t B,
                            uint32_t D, uint32_t H, uint32_t W, uint32_t levels,
                            bm_wavelet_family fam, bm_wavelet_boundary bnd)
{
    const size_t HW = (size_t)H * W, DHW = (size_t)D * HW;
    double *col = (double *)malloc((size_t)(H > D ? H : D) * sizeof(double));
    for (uint32_t b = 0u; b < B; b++) {
        double *v = out + (size_t)b * DHW;
        for (size_t i = 0u; i < DHW; i++) v[i] = (double)in[(size_t)b * DHW + i];
        uint32_t cd = D, ch = H, cw = W;
        for (uint32_t l = 0u; l < levels; l++) {
            for (uint32_t z = 0u; z < cd; z++) {
                double *pl = v + (size_t)z * HW;
                for (uint32_t r = 0u; r < ch; r++)
                    ref_dwt1d_step(pl + (size_t)r * W, cw, fam, bnd);
                for (uint32_t c = 0u; c < cw; c++) {
                    for (uint32_t r = 0u; r < ch; r++)
                        col[r] = pl[(size_t)r * W + c];
                    ref_dwt1d_step(col, ch, fam, bnd);
                    for (uint32_t r = 0u; r < ch; r++)
                        pl[(size_t)r * W + c] = col[r];
                }
            }
            for (uint32_t r = 0u; r < ch; r++) {
                for (uint32_t c = 0u; c < cw; c++) {
                    for (uint32_t z = 0u; z < cd; z++)
                        col[z] = v[(size_t)z * HW + (size_t)r * W + c];
                    ref_dwt1d_step(col, cd, fam, bnd);
                    for (uint32_t z = 0u; z < cd; z++)
                        v[(size_t)z * HW + (size_t)r * W + c] = col[z];
                }
            }
            cd = (cd + 1u) / 2u;
            ch = (ch + 1u) / 2u;
            cw = (cw + 1u) / 2u;
        }
    }
    free(col);
}

static int cmp_double(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static void ref_denoise_2d(const bm_wavelet_denoise_2d_desc *desc,
                           const float *in, double *out, double *sigma_out)
{
    const uint32_t H = desc->height, W = desc->width;
    const size_t HW = (size_t)H * W;
    double sig_sum = 0.0;
    for (uint32_t b = 0u; b < desc->batch; b++) {
        double *p = out + (size_t)b * HW;
        for (size_t i = 0u; i < HW; i++) p[i] = (double)in[(size_t)b * HW + i];
        ref_dwt2d_plane(p, H, W, desc->levels, desc->family, desc->boundary);
        double sigma = 0.0;
        if (desc->rule != BM_WAVELET_SHRINK_FIXED) {
            if (desc->sigma_override > 0.0f) {
                sigma = (double)desc->sigma_override;
            } else {
                const uint32_t r0 = (H + 1u) / 2u, c0 = (W + 1u) / 2u;
                const uint32_t hhh = H / 2u, hhw = W / 2u;
                const size_t hn = (size_t)hhh * hhw;
                double *ab = (double *)malloc(hn * sizeof(double));
                size_t k = 0u;
                for (uint32_t r = 0u; r < hhh; r++)
                    for (uint32_t c = 0u; c < hhw; c++)
                        ab[k++] = fabs(p[(size_t)(r0 + r) * W + c0 + c]);
                qsort(ab, hn, sizeof(double), cmp_double);
                double med = 0.5 * (ab[(hn - 1u) / 2u] + ab[hn / 2u]);
                free(ab);
                sigma = med / 0.6745;
            }
        }
        sig_sum += sigma;
        uint32_t ch = H, cw = W;
        for (uint32_t l = 0u; l < desc->levels; l++) {
            uint32_t nh = (ch + 1u) / 2u, nw = (cw + 1u) / 2u;
            uint32_t rects[3][4] = {
                {0u, nh, nw, cw}, {nh, ch, 0u, nw}, {nh, ch, nw, cw}};
            for (int band = 0; band < 3; band++) {
                uint32_t r0 = rects[band][0], r1 = rects[band][1];
                uint32_t c0 = rects[band][2], c1 = rects[band][3];
                size_t n_sb = (size_t)(r1 - r0) * (size_t)(c1 - c0);
                double thr = 0.0;
                if (desc->rule == BM_WAVELET_SHRINK_FIXED) {
                    thr = (double)desc->threshold;
                } else if (sigma > 0.0 && n_sb > 0u) {
                    if (desc->rule == BM_WAVELET_SHRINK_VISUSHRINK) {
                        thr = sigma * sqrt(2.0 * log((double)HW));
                    } else if (desc->rule == BM_WAVELET_SHRINK_BAYESSHRINK) {
                        double ssq = 0.0;
                        for (uint32_t r = r0; r < r1; r++)
                            for (uint32_t c = c0; c < c1; c++)
                                ssq += p[(size_t)r * W + c] * p[(size_t)r * W + c];
                        double vx = ssq / (double)n_sb - sigma * sigma;
                        thr = (vx <= 0.0 || sqrt(vx) <= 1e-12 * sigma)
                                  ? INFINITY
                                  : (sigma * sigma / sqrt(vx));
                    } else {
                        double ssq = 0.0;
                        for (uint32_t r = r0; r < r1; r++)
                            for (uint32_t c = c0; c < c1; c++)
                                ssq += p[(size_t)r * W + c] * p[(size_t)r * W + c];
                        double t_u = sqrt(2.0 * log((double)n_sb));
                        double s2 = (ssq / (sigma * sigma)) / (double)n_sb - 1.0;
                        double lg2 = log2((double)n_sb);
                        double crit = lg2 * sqrt(lg2) / sqrt((double)n_sb);
                        if (s2 <= crit || n_sb < 2u) {
                            thr = sigma * t_u;
                        } else {
                            uint32_t cnt[256] = {0};
                            double sum2[256] = {0};
                            for (uint32_t r = r0; r < r1; r++) {
                                for (uint32_t c = c0; c < c1; c++) {
                                    double u = fabs(p[(size_t)r * W + c]) / sigma;
                                    if (u < t_u) {
                                        int bi = (int)floor((u / t_u) * 256.0);
                                        if (bi < 0) bi = 0;
                                        if (bi > 255) bi = 255;
                                        cnt[bi]++;
                                        sum2[bi] += u * u;
                                    }
                                }
                            }
                            double best = (double)n_sb;
                            uint32_t bk = 0u;
                            uint64_t cc = 0ull;
                            double cs2 = 0.0;
                            for (uint32_t k = 1u; k <= 256u; k++) {
                                cc += cnt[k - 1u];
                                cs2 += sum2[k - 1u];
                                double tk = ((double)k / 256.0) * t_u;
                                double risk = (double)n_sb - 2.0 * (double)cc +
                                              cs2 +
                                              (double)(n_sb - cc) * tk * tk;
                                if (risk < best) { best = risk; bk = k; }
                            }
                            thr = sigma * ((double)bk / 256.0) * t_u;
                        }
                    }
                }
                for (uint32_t r = r0; r < r1; r++) {
                    for (uint32_t c = c0; c < c1; c++) {
                        double w = p[(size_t)r * W + c];
                        double aw = fabs(w);
                        if (thr <= 0.0) continue;
                        if (!isfinite(thr) || aw <= thr) {
                            p[(size_t)r * W + c] = 0.0;
                        } else if (desc->thresh_mode == BM_WAVELET_THRESH_SOFT) {
                            p[(size_t)r * W + c] = copysign(aw - thr, w);
                        } else if (desc->thresh_mode == BM_WAVELET_THRESH_GARROTE) {
                            p[(size_t)r * W + c] = w - (thr * thr) / w;
                        }
                    }
                }
            }
            ch = nh; cw = nw;
        }
        ref_idwt2d_plane(p, H, W, desc->levels, desc->family, desc->boundary);
    }
    if (sigma_out != NULL) *sigma_out = sig_sum / (double)desc->batch;
}

static void ref_fft1d_d(double *re, double *im, uint32_t n, int dir, double sc)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1u;
        for (; j & bit; bit >>= 1u) j ^= bit;
        j ^= bit;
        if (i < j) {
            double t = re[i]; re[i] = re[j]; re[j] = t;
            t = im[i]; im[i] = im[j]; im[j] = t;
        }
    }
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        uint32_t half = len >> 1u;
        double ang = (double)dir * 2.0 * R_PI / (double)len;
        double wlr = cos(ang), wli = sin(ang);
        for (uint32_t i = 0u; i < n; i += len) {
            double wr = 1.0, wi = 0.0;
            for (uint32_t k = 0u; k < half; k++) {
                double vr = re[i + k + half], vi = im[i + k + half];
                double tr = vr * wr - vi * wi, ti = vr * wi + vi * wr;
                double ur = re[i + k], ui = im[i + k];
                re[i + k] = ur + tr; im[i + k] = ui + ti;
                re[i + k + half] = ur - tr; im[i + k + half] = ui - ti;
                double nr = wr * wlr - wi * wli;
                wi = wr * wli + wi * wlr;
                wr = nr;
            }
        }
    }
    if (sc != 1.0) {
        for (uint32_t i = 0u; i < n; i++) { re[i] *= sc; im[i] *= sc; }
    }
}

static void ref_fft2d_d(double *re, double *im, uint32_t H, uint32_t W, int dir)
{
    double sc = 1.0 / sqrt((double)H * (double)W);
    for (uint32_t r = 0u; r < H; r++)
        ref_fft1d_d(re + (size_t)r * W, im + (size_t)r * W, W, dir, 1.0);
    double *cr = (double *)malloc((size_t)H * sizeof(double));
    double *ci = (double *)malloc((size_t)H * sizeof(double));
    for (uint32_t c = 0u; c < W; c++) {
        for (uint32_t r = 0u; r < H; r++) {
            cr[r] = re[(size_t)r * W + c]; ci[r] = im[(size_t)r * W + c];
        }
        ref_fft1d_d(cr, ci, H, dir, sc);
        for (uint32_t r = 0u; r < H; r++) {
            re[(size_t)r * W + c] = cr[r]; im[(size_t)r * W + c] = ci[r];
        }
    }
    free(cr); free(ci);
}

static void ref_tv_prox_d(double *u, uint32_t H, uint32_t W, double tau,
                          uint32_t iters)
{
    size_t HW = (size_t)H * W;
    double *px = (double *)calloc(HW, sizeof(double));
    double *py = (double *)calloc(HW, sizeof(double));
    double *dw = (double *)calloc(HW, sizeof(double));
    for (uint32_t it = 0u; it < iters; it++) {
        for (uint32_t r = 0u; r < H; r++) {
            for (uint32_t c = 0u; c < W; c++) {
                double dx = (c == 0u) ? px[r * W]
                                      : (c + 1u == W ? -px[r * W + W - 2u]
                                                     : px[r * W + c] - px[r * W + c - 1u]);
                double dy = (r == 0u) ? py[c]
                                      : (r + 1u == H ? -py[(H - 2u) * W + c]
                                                     : py[r * W + c] - py[(r - 1u) * W + c]);
                dw[r * W + c] = (dx + dy) - u[r * W + c] / tau;
            }
        }
        for (uint32_t r = 0u; r < H; r++) {
            for (uint32_t c = 0u; c < W; c++) {
                double w0 = dw[r * W + c];
                double gx = (c + 1u < W) ? dw[r * W + c + 1u] - w0 : 0.0;
                double gy = (r + 1u < H) ? dw[(r + 1u) * W + c] - w0 : 0.0;
                double nx = px[r * W + c] + 0.125 * gx;
                double ny = py[r * W + c] + 0.125 * gy;
                double mag = sqrt(nx * nx + ny * ny);
                double sc = mag > 1.0 ? (1.0 / mag) : 1.0;
                px[r * W + c] = nx * sc; py[r * W + c] = ny * sc;
            }
        }
    }
    for (uint32_t r = 0u; r < H; r++) {
        for (uint32_t c = 0u; c < W; c++) {
            double dx = (c == 0u) ? px[r * W]
                                  : (c + 1u == W ? -px[r * W + W - 2u]
                                                 : px[r * W + c] - px[r * W + c - 1u]);
            double dy = (r == 0u) ? py[c]
                                  : (r + 1u == H ? -py[(H - 2u) * W + c]
                                                 : py[r * W + c] - py[(r - 1u) * W + c]);
            u[r * W + c] -= tau * (dx + dy);
        }
    }
    free(px); free(py); free(dw);
}

static void ref_cs_mri_d(const bm_wavelet_cs_mri_desc *desc,
                         const float *kspace, const float *mask,
                         const float *x_init, double *x_out)
{
    const uint32_t H = desc->height, W = desc->width;
    const size_t HW = (size_t)H * W;
    const double step = desc->step_size > 0.0f ? (double)desc->step_size : 1.0;
    const double thr_w = step * (double)desc->lambda_w;
    const uint32_t tv_it =
        desc->lambda_tv > 0.0f ? (desc->tv_iters > 0u ? desc->tv_iters : 4u) : 0u;
    const double tau_tv = step * (double)desc->lambda_tv;
    const int rp = (desc->flags & BM_WAVELET_CS_MRI_REAL_PROJ) != 0u;
    const int tll = (desc->flags & BM_WAVELET_CS_MRI_THRESH_LL) != 0u;
    uint32_t ll_h = H, ll_w = W;
    if (!tll) {
        for (uint32_t l = 0u; l < desc->levels; l++) {
            ll_h = (ll_h + 1u) / 2u; ll_w = (ll_w + 1u) / 2u;
        }
    } else { ll_h = 0u; ll_w = 0u; }

    double *yr = (double *)malloc(HW * sizeof(double));
    double *yi = (double *)malloc(HW * sizeof(double));
    double *xr = (double *)malloc(HW * sizeof(double));
    double *xi = (double *)malloc(HW * sizeof(double));
    double *zr = (double *)malloc(HW * sizeof(double));
    double *zi = (double *)malloc(HW * sizeof(double));
    double *ur = (double *)malloc(HW * sizeof(double));
    double *ui = (double *)malloc(HW * sizeof(double));
    double *kr = (double *)malloc(HW * sizeof(double));
    double *ki = (double *)malloc(HW * sizeof(double));

    for (uint32_t b = 0u; b < desc->batch; b++) {
        const float *yb = kspace + (size_t)b * HW * 2u;
        for (size_t i = 0u; i < HW; i++) { yr[i] = yb[2u * i]; yi[i] = yb[2u * i + 1u]; }
        if (x_init != NULL) {
            const float *ib = x_init + (size_t)b * HW * 2u;
            for (size_t i = 0u; i < HW; i++) {
                xr[i] = ib[2u * i]; xi[i] = rp ? 0.0 : ib[2u * i + 1u];
            }
        } else {
            for (size_t i = 0u; i < HW; i++) { xr[i] = mask[i] * yr[i]; xi[i] = mask[i] * yi[i]; }
            ref_fft2d_d(xr, xi, H, W, +1);
            if (rp) memset(xi, 0, HW * sizeof(double));
        }
        memcpy(zr, xr, HW * sizeof(double));
        memcpy(zi, xi, HW * sizeof(double));
        double tk = 1.0;
        for (uint32_t it = 0u; it < desc->max_iters; it++) {
            memcpy(kr, zr, HW * sizeof(double));
            memcpy(ki, zi, HW * sizeof(double));
            ref_fft2d_d(kr, ki, H, W, -1);
            for (size_t i = 0u; i < HW; i++) {
                double m = mask[i];
                kr[i] = m * (m * kr[i] - yr[i]);
                ki[i] = m * (m * ki[i] - yi[i]);
            }
            ref_fft2d_d(kr, ki, H, W, +1);
            for (size_t i = 0u; i < HW; i++) {
                ur[i] = zr[i] - step * kr[i];
                ui[i] = rp ? 0.0 : (zi[i] - step * ki[i]);
            }
            if (thr_w > 0.0) {
                ref_dwt2d_plane(ur, H, W, desc->levels, desc->family, desc->boundary);
                for (uint32_t r = 0u; r < H; r++)
                    for (uint32_t c = 0u; c < W; c++) {
                        if (r < ll_h && c < ll_w) continue;
                        double v = ur[r * W + c], av = fabs(v);
                        ur[r * W + c] = av <= thr_w ? 0.0 : copysign(av - thr_w, v);
                    }
                ref_idwt2d_plane(ur, H, W, desc->levels, desc->family, desc->boundary);
                if (!rp) {
                    ref_dwt2d_plane(ui, H, W, desc->levels, desc->family, desc->boundary);
                    for (uint32_t r = 0u; r < H; r++)
                        for (uint32_t c = 0u; c < W; c++) {
                            if (r < ll_h && c < ll_w) continue;
                            double v = ui[r * W + c], av = fabs(v);
                            ui[r * W + c] = av <= thr_w ? 0.0 : copysign(av - thr_w, v);
                        }
                    ref_idwt2d_plane(ui, H, W, desc->levels, desc->family, desc->boundary);
                }
            }
            if (tv_it > 0u) {
                ref_tv_prox_d(ur, H, W, tau_tv, tv_it);
                if (!rp) ref_tv_prox_d(ui, H, W, tau_tv, tv_it);
            }
            double tn = 0.5 * (1.0 + sqrt(1.0 + 4.0 * tk * tk));
            double beta = (tk - 1.0) / tn;
            tk = tn;
            for (size_t i = 0u; i < HW; i++) {
                zr[i] = ur[i] + beta * (ur[i] - xr[i]);
                xr[i] = ur[i];
                if (!rp) {
                    zi[i] = ui[i] + beta * (ui[i] - xi[i]);
                    xi[i] = ui[i];
                }
            }
        }
        double *ob = x_out + (size_t)b * HW * 2u;
        for (size_t i = 0u; i < HW; i++) {
            ob[2u * i] = xr[i];
            ob[2u * i + 1u] = rp ? 0.0 : xi[i];
        }
    }
    free(yr); free(yi); free(xr); free(xi); free(zr); free(zi);
    free(ur); free(ui); free(kr); free(ki);
}

// ---------------------------------------------------------------------------
// Synthetic Shepp-Logan-like MRI Phantom & Variable-Density Undersampling Mask
// ---------------------------------------------------------------------------

static void build_mri_phantom(float *img_re, uint32_t H, uint32_t W)
{
    memset(img_re, 0, (size_t)H * W * sizeof(float));
    // Standard piecewise-constant elliptical phantom (sparse in wavelets & TV)
    static const double ell[6][6] = {
        { 0.00,  0.00, 0.69, 0.92,  0.0,  1.00},
        { 0.00, -0.02, 0.62, 0.84,  0.0, -0.60},
        { 0.22,  0.00, 0.11, 0.31, -0.3, -0.25},
        {-0.22,  0.00, 0.16, 0.41,  0.3, -0.25},
        { 0.00,  0.35, 0.21, 0.25,  0.0,  0.30},
        { 0.00, -0.20, 0.12, 0.12,  0.0,  0.40},
    };
    for (uint32_t r = 0u; r < H; r++) {
        double y = (2.0 * ((double)r + 0.5) / (double)H) - 1.0;
        for (uint32_t c = 0u; c < W; c++) {
            double x = (2.0 * ((double)c + 0.5) / (double)W) - 1.0;
            double v = 0.0;
            for (int e = 0; e < 6; e++) {
                double dx = x - ell[e][0], dy = y - ell[e][1];
                double ca = cos(ell[e][4]), sa = sin(ell[e][4]);
                double u = (dx * ca + dy * sa) / ell[e][2];
                double w = (-dx * sa + dy * ca) / ell[e][3];
                if (u * u + w * w <= 1.0) v += ell[e][5];
            }
            if (v < 0.0) v = 0.0;
            img_re[(size_t)r * W + c] = (float)v;
        }
    }
}

// 4x variable-density 2D k-space mask (DC center fully sampled + VD random).
static void build_vd_mask_4x(float *mask, uint32_t H, uint32_t W, uint64_t seed)
{
    memset(mask, 0, (size_t)H * W * sizeof(float));
    uint64_t rng = seed;
    const uint32_t target = (H * W) / 4u;
    uint32_t kept = 0u;
    // Keep low-frequency DC block around FFT corners (unshifted DFT layout)
    const uint32_t rh = H / 8u > 2u ? H / 8u : 2u;
    const uint32_t rw = W / 8u > 2u ? W / 8u : 2u;
    for (uint32_t r = 0u; r < H; r++) {
        uint32_t dr = r <= H / 2u ? r : (H - r);
        for (uint32_t c = 0u; c < W; c++) {
            uint32_t dc = c <= W / 2u ? c : (W - c);
            if (dr < rh && dc < rw) {
                mask[(size_t)r * W + c] = 1.0f;
                kept++;
            }
        }
    }
    // Variable-density sampling biased toward center frequencies
    for (uint32_t pass = 0u; pass < 8u && kept < target; pass++) {
        for (uint32_t r = 0u; r < H && kept < target; r++) {
            double ry = (double)(r <= H / 2u ? r : (H - r)) / (double)(H / 2u);
            for (uint32_t c = 0u; c < W && kept < target; c++) {
                if (mask[(size_t)r * W + c] > 0.5f) continue;
                double rx = (double)(c <= W / 2u ? c : (W - c)) / (double)(W / 2u);
                double rad = sqrt(rx * rx + ry * ry);
                double p = 0.08 + 0.35 * exp(-2.5 * rad);
                double u = (double)(sm64(&rng) >> 11) * 0x1.0p-53;
                if (u < p) {
                    mask[(size_t)r * W + c] = 1.0f;
                    kept++;
                }
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests (Validators, Parity, PR, Parseval, Moments, CS-MRI, TSan)
// ---------------------------------------------------------------------------

static void test_validators_and_overlaps(void)
{
    CHECK(bm_wavelet_max_levels(0u) == 0u, "max_levels(0)==0");
    CHECK(bm_wavelet_max_levels(1u) == 0u, "max_levels(1)==0");
    CHECK(bm_wavelet_max_levels(2u) == 1u, "max_levels(2)==1");
    CHECK(bm_wavelet_max_levels(3u) == 2u, "max_levels(3)==2");
    CHECK(bm_wavelet_max_levels(4u) == 2u, "max_levels(4)==2");
    CHECK(bm_wavelet_max_levels(1024u) == 10u, "max_levels(1024)==10");

    bm_wavelet_params bad_p = {BM_WAVELET_MAX_THREADS + 1u, 0u};
    CHECK_EQ_ST(bm_wavelet_params_check(&bad_p, 0u), BM_ERR_ARG, "threads>max");
    bm_wavelet_params bad_f = {0u, 1u};
    CHECK_EQ_ST(bm_wavelet_params_check(&bad_f, 0u), BM_ERR_ARG, "bad flags");

    bm_wavelet_1d_desc d1 = {1u, 16u, 1u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC, 0u};
    CHECK_EQ_ST(bm_wavelet_1d_desc_check(&d1), BM_OK, "1d ok");
    d1.n = 1u;
    CHECK_EQ_ST(bm_wavelet_1d_desc_check(&d1), BM_ERR_ARG, "1d n<2");
    d1.n = 16u; d1.levels = 5u;
    CHECK_EQ_ST(bm_wavelet_1d_desc_check(&d1), BM_ERR_RANGE, "1d levels>max");
    d1.levels = 1u; d1.family = (bm_wavelet_family)99;
    CHECK_EQ_ST(bm_wavelet_1d_desc_check(&d1), BM_ERR_ARG, "1d bad family");

    bm_wavelet_2d_desc d2 = {1u, 8u, 16u, 3u, BM_WAVELET_CDF53, BM_WAVELET_PERIODIC, 0u};
    CHECK_EQ_ST(bm_wavelet_2d_desc_check(&d2), BM_OK, "2d ok");
    d2.levels = 4u;
    CHECK_EQ_ST(bm_wavelet_2d_desc_check(&d2), BM_ERR_RANGE, "2d levels>min");

    bm_wavelet_3d_desc d3 = {1u, 4u, 8u, 16u, 2u, BM_WAVELET_HAAR, BM_WAVELET_SYMMETRIC, 0u};
    CHECK_EQ_ST(bm_wavelet_3d_desc_check(&d3), BM_OK, "3d ok");
    d3.levels = 3u;
    CHECK_EQ_ST(bm_wavelet_3d_desc_check(&d3), BM_ERR_RANGE, "3d levels>min");

    bm_wavelet_denoise_2d_desc dd = {
        1u, 16u, 16u, 2u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC,
        BM_WAVELET_THRESH_GARROTE, BM_WAVELET_SHRINK_FIXED, 1e25f, 0.0f, 0u};
    CHECK_EQ_ST(bm_wavelet_denoise_2d_desc_check(&dd), BM_ERR_RANGE,
                "denoise extreme thresh^2 overflow");
    dd.threshold = NAN;
    CHECK_EQ_ST(bm_wavelet_denoise_2d_desc_check(&dd), BM_ERR_NONFINITE,
                "denoise nan thresh");
    dd.threshold = -1.0f;
    CHECK_EQ_ST(bm_wavelet_denoise_2d_desc_check(&dd), BM_ERR_RANGE,
                "denoise neg thresh");
    dd.threshold = 0.0f; dd.rule = BM_WAVELET_SHRINK_SURESHRINK;
    dd.sigma_override = 1e-40f;
    CHECK_EQ_ST(bm_wavelet_denoise_2d_desc_check(&dd), BM_ERR_RANGE,
                "denoise subnormal 1/sigma overflow");

    bm_wavelet_cs_mri_desc dm = {
        1u, 16u, 16u, 2u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC,
        10u, 4u, 0.01f, 0.01f, 1.0f, 0u};
    CHECK_EQ_ST(bm_wavelet_cs_mri_desc_check(&dm), BM_OK, "csmri ok");
    dm.width = 12u;
    CHECK_EQ_ST(bm_wavelet_cs_mri_desc_check(&dm), BM_ERR_ARG, "csmri non-pow2");
    dm.width = 4u;
    CHECK_EQ_ST(bm_wavelet_cs_mri_desc_check(&dm), BM_ERR_RANGE, "csmri < 8");
    dm.width = 16u; dm.lambda_tv = 1e-40f;
    CHECK_EQ_ST(bm_wavelet_cs_mri_desc_check(&dm), BM_ERR_RANGE,
                "csmri extreme 1/tau_tv overflow");
    dm.lambda_tv = 0.0f; dm.lambda_w = 1e30f; dm.step_size = 1e20f;
    CHECK_EQ_ST(bm_wavelet_cs_mri_desc_check(&dm), BM_ERR_RANGE,
                "csmri extreme step*lambda_w overflow");
    dm.step_size = NAN;
    CHECK_EQ_ST(bm_wavelet_cs_mri_desc_check(&dm), BM_ERR_NONFINITE,
                "csmri nan step");

    // Partial overlap rejection + NaN / mask range checks on CPU
    float buf[64];
    for (int i = 0; i < 64; i++) buf[i] = (float)i * 0.1f;
    bm_wavelet_1d_desc d1o = {1u, 16u, 2u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC, 0u};
    CHECK_EQ_ST(bm_cpu_wavelet_dwt_1d_f32(&d1o, buf, buf + 4, NULL, NULL),
                BM_ERR_ARG, "1d partial overlap rejected");
    CHECK_EQ_ST(bm_cpu_wavelet_dwt_1d_f32(&d1o, buf, buf, NULL, NULL), BM_OK,
                "1d exact in-place accepted");
    buf[3] = NAN;
    CHECK_EQ_ST(bm_cpu_wavelet_dwt_1d_f32(&d1o, buf, buf + 16, NULL, NULL),
                BM_ERR_NONFINITE, "1d NaN input rejected");

    // CS-MRI invalid mask (-0.1f -> RANGE, NaN -> NONFINITE) + partial overlap
    float ksp[128] = {0}, msk[64] = {0}, xout[128] = {0};
    bm_wavelet_cs_mri_desc dmc = {
        1u, 8u, 8u, 1u, BM_WAVELET_HAAR, BM_WAVELET_PERIODIC,
        2u, 0u, 0.01f, 0.0f, 1.0f, 0u};
    msk[5] = -0.1f;
    CHECK_EQ_ST(bm_cpu_wavelet_cs_mri_f32(&dmc, ksp, msk, NULL, xout, NULL, NULL),
                BM_ERR_RANGE, "csmri neg mask rejected");
    msk[5] = 1.5f;
    CHECK_EQ_ST(bm_cpu_wavelet_cs_mri_f32(&dmc, ksp, msk, NULL, xout, NULL, NULL),
                BM_ERR_RANGE, "csmri >1 mask rejected");
    msk[5] = NAN;
    CHECK_EQ_ST(bm_cpu_wavelet_cs_mri_f32(&dmc, ksp, msk, NULL, xout, NULL, NULL),
                BM_ERR_NONFINITE, "csmri NaN mask rejected");
    msk[5] = 1.0f;
    CHECK_EQ_ST(bm_cpu_wavelet_cs_mri_f32(&dmc, ksp, msk, NULL, ksp, NULL, NULL),
                BM_ERR_ARG, "csmri x_out==kspace rejected");
}

static void test_cpu_1d_2d_3d_parity_and_invariants(void)
{
    uint64_t rng = 0x127127ULL;
    // 1D: all 4 families x both boundaries x even/odd/non-pow2/tiny/large
    const uint32_t ns[] = {2u, 3u, 5u, 7u, 13u, 31u, 64u, 129u, 513u};
    for (int f = 0; f <= BM_WAVELET_DB4; f++) {
        for (int b = 0; b <= BM_WAVELET_PERIODIC; b++) {
            for (size_t si = 0u; si < sizeof(ns) / sizeof(ns[0]); si++) {
                uint32_t n = ns[si];
                uint32_t maxl = bm_wavelet_max_levels(n);
                uint32_t lv = maxl > 3u ? 3u : maxl;
                uint32_t B = 3u;
                bm_wavelet_1d_desc d = {B, n, lv, (bm_wavelet_family)f,
                                        (bm_wavelet_boundary)b, 0u};
                size_t tot = (size_t)B * n;
                float *in = (float *)malloc(tot * sizeof(float));
                float *out = (float *)malloc(tot * sizeof(float));
                float *rec = (float *)malloc(tot * sizeof(float));
                float *ip = (float *)malloc(tot * sizeof(float));
                double *ref = (double *)malloc(tot * sizeof(double));
                for (size_t i = 0u; i < tot; i++)
                    in[i] = (float)rng_sym(&rng, 2.0);
                memcpy(ip, in, tot * sizeof(float));

                CHECK_EQ_ST(bm_cpu_wavelet_dwt_1d_f32(&d, in, out, NULL, NULL),
                            BM_OK, "cpu dwt1d");
                CHECK_EQ_ST(bm_cpu_wavelet_dwt_1d_f32(&d, ip, ip, NULL, NULL),
                            BM_OK, "cpu dwt1d inplace");
                CHECK_EQ_ST(bm_cpu_wavelet_idwt_1d_f32(&d, out, rec, NULL, NULL),
                            BM_OK, "cpu idwt1d");
                CHECK_EQ_ST(bm_cpu_wavelet_idwt_1d_f32(&d, ip, ip, NULL, NULL),
                            BM_OK, "cpu idwt1d inplace");

                ref_dwt1d(in, ref, B, n, lv, d.family, d.boundary);
                CHECK(rel_l2_f32_f64(out, ref, tot) < 1e-5,
                      "cpu 1d dwt vs double");
                CHECK(rel_l2_f32_f32(rec, in, tot) < 1e-5,
                      "cpu 1d exact PR");
                CHECK(rel_l2_f32_f32(ip, in, tot) < 1e-5,
                      "cpu 1d inplace PR");

                // Parseval energy conservation on orthogonal Haar & DB4 (PERIODIC)
                if (f == BM_WAVELET_HAAR ||
                    (f == BM_WAVELET_DB4 && b == BM_WAVELET_PERIODIC)) {
                    double e_in = 0.0, e_out = 0.0;
                    for (size_t i = 0u; i < tot; i++) {
                        e_in += (double)in[i] * (double)in[i];
                        e_out += (double)out[i] * (double)out[i];
                    }
                    CHECK(fabs(e_out - e_in) / (e_in + 1e-12) < 1e-5,
                          "cpu 1d Parseval energy");
                }
                free(in); free(out); free(rec); free(ip); free(ref);
            }
        }
    }

    // Vanishing-moment annihilation proof!
    {
        const uint32_t N = 64u;
        float poly[64], out[64];
        // Degree 0 (constant): Haar, CDF53, CDF97, DB4 -> ALL detail coeffs == 0
        for (uint32_t i = 0u; i < N; i++) poly[i] = 3.25f;
        for (int f = 0; f <= BM_WAVELET_DB4; f++) {
            bm_wavelet_1d_desc d = {1u, N, 2u, (bm_wavelet_family)f,
                                    BM_WAVELET_SYMMETRIC, 0u};
            CHECK_EQ_ST(bm_cpu_wavelet_dwt_1d_f32(&d, poly, out, NULL, NULL),
                        BM_OK, "vm deg0");
            double max_d = 0.0;
            for (uint32_t i = N / 4u; i < N; i++)
                if (fabs((double)out[i]) > max_d) max_d = fabs((double)out[i]);
            CHECK(max_d < 1e-4, "deg0 constant annihilated");
        }
        // Degree 1 (linear): CDF53, CDF97, DB4 -> interior detail == 0
        for (uint32_t i = 0u; i < N; i++) poly[i] = 1.5f + 0.25f * (float)i;
        for (int f = BM_WAVELET_CDF53; f <= BM_WAVELET_DB4; f++) {
            bm_wavelet_1d_desc d = {1u, N, 1u, (bm_wavelet_family)f,
                                    BM_WAVELET_SYMMETRIC, 0u};
            CHECK_EQ_ST(bm_cpu_wavelet_dwt_1d_f32(&d, poly, out, NULL, NULL),
                        BM_OK, "vm deg1");
            double max_d = 0.0;
            for (uint32_t k = 2u; k < N / 2u - 2u; k++)
                if (fabs((double)out[N / 2u + k]) > max_d)
                    max_d = fabs((double)out[N / 2u + k]);
            CHECK(max_d < 1e-4, "deg1 linear interior annihilated");
        }
        // Degree 2 & 3 (quadratic & cubic): CDF97 (4 vanishing moments!)
        for (uint32_t i = 0u; i < N; i++) {
            double x = ((double)i - 32.0) * 0.05;
            poly[i] = (float)(1.0 - 0.5 * x + 0.75 * x * x - 0.25 * x * x * x);
        }
        bm_wavelet_1d_desc d97 = {1u, N, 1u, BM_WAVELET_CDF97,
                                  BM_WAVELET_SYMMETRIC, 0u};
        CHECK_EQ_ST(bm_cpu_wavelet_dwt_1d_f32(&d97, poly, out, NULL, NULL),
                    BM_OK, "vm deg3 cdf97");
        double max_d = 0.0;
        for (uint32_t k = 4u; k < N / 2u - 4u; k++)
            if (fabs((double)out[N / 2u + k]) > max_d)
                max_d = fabs((double)out[N / 2u + k]);
        CHECK(max_d < 1e-4, "deg3 cubic interior annihilated by CDF97");
    }

    // 2D: all 4 families x both boundaries x odd/even shapes
    const uint32_t h2[] = {2u, 3u, 7u, 16u, 33u, 64u};
    const uint32_t w2[] = {2u, 5u, 13u, 16u, 65u, 96u};
    for (int f = 0; f <= BM_WAVELET_DB4; f++) {
        for (int b = 0; b <= BM_WAVELET_PERIODIC; b++) {
            for (size_t si = 0u; si < sizeof(h2) / sizeof(h2[0]); si++) {
                uint32_t H = h2[si], W = w2[si];
                uint32_t maxl = bm_wavelet_max_levels(H < W ? H : W);
                uint32_t lv = maxl > 3u ? 3u : maxl;
                bm_wavelet_2d_desc d = {2u, H, W, lv, (bm_wavelet_family)f,
                                        (bm_wavelet_boundary)b, 0u};
                size_t tot = (size_t)2u * H * W;
                float *in = (float *)malloc(tot * sizeof(float));
                float *out = (float *)malloc(tot * sizeof(float));
                float *rec = (float *)malloc(tot * sizeof(float));
                double *ref = (double *)malloc(tot * sizeof(double));
                for (size_t i = 0u; i < tot; i++)
                    in[i] = (float)rng_sym(&rng, 2.0);
                CHECK_EQ_ST(bm_cpu_wavelet_dwt_2d_f32(&d, in, out, NULL, NULL),
                            BM_OK, "cpu dwt2d");
                CHECK_EQ_ST(bm_cpu_wavelet_idwt_2d_f32(&d, out, rec, NULL, NULL),
                            BM_OK, "cpu idwt2d");
                for (uint32_t bi = 0u; bi < 2u; bi++) {
                    double *rp = ref + (size_t)bi * H * W;
                    for (size_t i = 0u; i < (size_t)H * W; i++)
                        rp[i] = (double)in[(size_t)bi * H * W + i];
                    ref_dwt2d_plane(rp, H, W, lv, d.family, d.boundary);
                }
                CHECK(rel_l2_f32_f64(out, ref, tot) < 1e-5,
                      "cpu 2d dwt vs double");
                CHECK(rel_l2_f32_f32(rec, in, tot) < 1e-5, "cpu 2d exact PR");
                free(in); free(out); free(rec); free(ref);
            }
        }
    }

    // 3D: all 4 families x odd/even shapes + exact PR
    const uint32_t s3[][3] = {{2u, 2u, 2u}, {3u, 5u, 7u}, {16u, 18u, 20u}};
    for (int f = 0; f <= BM_WAVELET_DB4; f++) {
        for (size_t si = 0u; si < 3u; si++) {
            uint32_t D = s3[si][0], H = s3[si][1], W = s3[si][2];
            uint32_t lv = D >= 16u ? 2u : 1u;
            bm_wavelet_3d_desc d = {1u, D, H, W, lv, (bm_wavelet_family)f,
                                    BM_WAVELET_SYMMETRIC, 0u};
            size_t tot = (size_t)D * H * W;
            float *in = (float *)malloc(tot * sizeof(float));
            float *out = (float *)malloc(tot * sizeof(float));
            float *rec = (float *)malloc(tot * sizeof(float));
            double *ref = (double *)malloc(tot * sizeof(double));
            for (size_t i = 0u; i < tot; i++) in[i] = (float)rng_sym(&rng, 2.0);
            CHECK_EQ_ST(bm_cpu_wavelet_dwt_3d_f32(&d, in, out, NULL, NULL),
                        BM_OK, "cpu dwt3d");
            CHECK_EQ_ST(bm_cpu_wavelet_idwt_3d_f32(&d, out, rec, NULL, NULL),
                        BM_OK, "cpu idwt3d");
            ref_dwt3d_exact(in, ref, 1u, D, H, W, lv, d.family, d.boundary);
            CHECK(rel_l2_f32_f64(out, ref, tot) < 1e-5, "cpu 3d dwt vs double");
            CHECK(rel_l2_f32_f32(rec, in, tot) < 1e-5, "cpu 3d exact PR");
            free(in); free(out); free(rec); free(ref);
        }
    }
}

static void test_cpu_denoise_and_cs_mri(void)
{
    uint64_t rng = 0x55AA127ULL;
    // Denoise parity across all 4 rules x 3 thresh modes + PSNR gain proof
    const uint32_t H = 128u, W = 128u;
    const size_t HW = (size_t)H * W;
    float *clean = (float *)malloc(HW * sizeof(float));
    float *noisy = (float *)malloc(HW * sizeof(float));
    float *out = (float *)malloc(HW * sizeof(float));
    double *ref = (double *)malloc(HW * sizeof(double));
    build_mri_phantom(clean, H, W);
    for (size_t i = 0u; i < HW; i++) {
        // Approximate Gaussian noise via sum of 6 uniforms (std ~ 0.08)
        double g = 0.0;
        for (int k = 0; k < 6; k++) g += rng_sym(&rng, 1.0);
        noisy[i] = clean[i] + (float)(g * (0.08 / sqrt(2.0)));
    }
    for (int rule = 0; rule <= BM_WAVELET_SHRINK_SURESHRINK; rule++) {
        for (int tm = 0; tm <= BM_WAVELET_THRESH_GARROTE; tm++) {
            bm_wavelet_denoise_2d_desc dd = {
                1u, H, W, 3u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC,
                (bm_wavelet_thresh_mode)tm, (bm_wavelet_shrink_rule)rule,
                0.15f, 0.0f, 0u};
            bm_wavelet_denoise_info info;
            CHECK_EQ_ST(bm_cpu_wavelet_denoise_2d_f32(&dd, noisy, out, NULL, &info),
                        BM_OK, "cpu denoise");
            double r_sig = 0.0;
            ref_denoise_2d(&dd, noisy, ref, &r_sig);
            CHECK(rel_l2_f32_f64(out, ref, HW) < 1e-4,
                  "cpu denoise vs pure double");
            if (rule != BM_WAVELET_SHRINK_FIXED) {
                CHECK(fabs(info.sigma_est - r_sig) < 1e-4, "cpu MAD sigma parity");
            }
            if (rule == BM_WAVELET_SHRINK_BAYESSHRINK &&
                tm == BM_WAVELET_THRESH_SOFT) {
                double mse_in = 0.0, mse_out = 0.0;
                for (size_t i = 0u; i < HW; i++) {
                    double di = (double)noisy[i] - (double)clean[i];
                    double do_ = (double)out[i] - (double)clean[i];
                    mse_in += di * di;
                    mse_out += do_ * do_;
                }
                double psnr_in = 10.0 * log10(1.0 / (mse_in / (double)HW));
                double psnr_out = 10.0 * log10(1.0 / (mse_out / (double)HW));
                CHECK(psnr_out > psnr_in + 3.0, "denoise PSNR improvement");
            }
        }
    }
    // Pure-noise BayesShrink subbands (sigma_override > subband std -> FLT_MAX)
    // must zero all detail subbands cleanly and exclude FLT_MAX from mean_threshold.
    {
        bm_wavelet_denoise_2d_desc dp = {
            1u, H, W, 3u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC,
            BM_WAVELET_THRESH_SOFT, BM_WAVELET_SHRINK_BAYESSHRINK,
            0.0f, 10.0f, 0u};
        bm_wavelet_denoise_info pi;
        CHECK_EQ_ST(bm_cpu_wavelet_denoise_2d_f32(&dp, noisy, out, NULL, &pi),
                    BM_OK, "cpu pure-noise BayesShrink");
        CHECK(isfinite(pi.mean_threshold) && pi.mean_threshold == 0.0,
              "cpu pure-noise BayesShrink mean_threshold excludes FLT_MAX");
        CHECK(pi.zero_frac == 1.0,
              "cpu pure-noise BayesShrink zeros all detail coeffs");
    }
    free(clean); free(noisy); free(out); free(ref);

    // CS-MRI: Pure-double FISTA parity (with & without TV), KKT optimality,
    // and 4x Shepp-Logan phantom PSNR > 30 dB recovery proof!
    {
        const uint32_t CH = 64u, CW = 64u;
        const size_t CHW = (size_t)CH * CW;
        float *ph = (float *)malloc(CHW * sizeof(float));
        float *mask = (float *)malloc(CHW * sizeof(float));
        float *ksp = (float *)malloc(CHW * 2u * sizeof(float));
        float *xout = (float *)malloc(CHW * 2u * sizeof(float));
        double *ref_x = (double *)malloc(CHW * 2u * sizeof(double));
        double *kr = (double *)malloc(CHW * sizeof(double));
        double *ki = (double *)calloc(CHW, sizeof(double));
        build_mri_phantom(ph, CH, CW);
        build_vd_mask_4x(mask, CH, CW, 0x127C5ULL);
        for (size_t i = 0u; i < CHW; i++) kr[i] = (double)ph[i];
        ref_fft2d_d(kr, ki, CH, CW, -1);
        for (size_t i = 0u; i < CHW; i++) {
            ksp[2u * i] = (float)(mask[i] * kr[i]);
            ksp[2u * i + 1u] = (float)(mask[i] * ki[i]);
        }

        // Test 1: CDF97 + TV parity & 4x recovery PSNR > 30 dB
        bm_wavelet_cs_mri_desc dm = {
            1u, CH, CW, 3u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC,
            80u, 4u, 0.002f, 0.0015f, 1.0f, BM_WAVELET_CS_MRI_REAL_PROJ};
        bm_wavelet_cs_mri_info ci;
        CHECK_EQ_ST(bm_cpu_wavelet_cs_mri_f32(&dm, ksp, mask, NULL, xout, NULL, &ci),
                    BM_OK, "cpu cs_mri phantom");
        ref_cs_mri_d(&dm, ksp, mask, NULL, ref_x);
        CHECK(rel_l2_f32_f64(xout, ref_x, CHW * 2u) < 1e-4,
              "cpu cs_mri vs pure double");
        CHECK(ci.obj_final < ci.obj_init, "cs_mri objective decreased");
        double mse = 0.0, sig2 = 0.0;
        for (size_t i = 0u; i < CHW; i++) {
            double d = (double)xout[2u * i] - (double)ph[i];
            mse += d * d;
            sig2 += (double)ph[i] * (double)ph[i];
        }
        double psnr = 10.0 * log10(1.0 / (mse / (double)CHW + 1e-15));
        double nmse = mse / (sig2 + 1e-15);
        CHECK(psnr > 30.0 && nmse < 0.01, "4x CS-MRI phantom PSNR > 30 dB");

        // Test 2: Exact KKT subgradient optimality on orthogonal DB4 + PERIODIC
        // min_x 0.5 ||M F x - y||_2^2 + lambda_w ||W_detail x||_1
        bm_wavelet_cs_mri_desc dk = {
            1u, 16u, 16u, 2u, BM_WAVELET_DB4, BM_WAVELET_PERIODIC,
            400u, 0u, 0.02f, 0.0f, 1.0f, 0u};
        const size_t KHW = 256u;
        float k_mask[256], k_y[512], k_x[512];
        double k_r[256], k_i[256];
        for (size_t i = 0u; i < KHW; i++) {
            k_r[i] = rng_sym(&rng, 0.5);
            k_i[i] = rng_sym(&rng, 0.5);
            k_mask[i] = ((i % 2u) == 0u) ? 1.0f : 0.0f;
        }
        ref_fft2d_d(k_r, k_i, 16u, 16u, -1);
        for (size_t i = 0u; i < KHW; i++) {
            k_y[2u * i] = (float)(k_mask[i] * k_r[i]);
            k_y[2u * i + 1u] = (float)(k_mask[i] * k_i[i]);
        }
        bm_wavelet_cs_mri_info ki_info;
        CHECK_EQ_ST(bm_cpu_wavelet_cs_mri_f32(&dk, k_y, k_mask, NULL, k_x, NULL,
                                              &ki_info),
                    BM_OK, "cpu cs_mri kkt");
        // Evaluate exact KKT residual in wavelet domain: g = W F^* M(M F x - y)
        double gx_r[256], gx_i[256], cx_r[256], cx_i[256];
        for (size_t i = 0u; i < KHW; i++) {
            gx_r[i] = k_x[2u * i]; gx_i[i] = k_x[2u * i + 1u];
            cx_r[i] = k_x[2u * i]; cx_i[i] = k_x[2u * i + 1u];
        }
        ref_fft2d_d(gx_r, gx_i, 16u, 16u, -1);
        for (size_t i = 0u; i < KHW; i++) {
            gx_r[i] = k_mask[i] * (k_mask[i] * gx_r[i] - (double)k_y[2u * i]);
            gx_i[i] = k_mask[i] * (k_mask[i] * gx_i[i] - (double)k_y[2u * i + 1u]);
        }
        ref_fft2d_d(gx_r, gx_i, 16u, 16u, +1);
        ref_dwt2d_plane(gx_r, 16u, 16u, 2u, BM_WAVELET_DB4, BM_WAVELET_PERIODIC);
        ref_dwt2d_plane(gx_i, 16u, 16u, 2u, BM_WAVELET_DB4, BM_WAVELET_PERIODIC);
        ref_dwt2d_plane(cx_r, 16u, 16u, 2u, BM_WAVELET_DB4, BM_WAVELET_PERIODIC);
        ref_dwt2d_plane(cx_i, 16u, 16u, 2u, BM_WAVELET_DB4, BM_WAVELET_PERIODIC);
        double max_kkt = 0.0;
        for (uint32_t r = 0u; r < 16u; r++) {
            for (uint32_t c = 0u; c < 16u; c++) {
                size_t idx = (size_t)r * 16u + c;
                double lam = (r < 4u && c < 4u) ? 0.0 : 0.02;
                double vals[2][2] = {{cx_r[idx], gx_r[idx]}, {cx_i[idx], gx_i[idx]}};
                for (int q = 0; q < 2; q++) {
                    double cv = vals[q][0], gv = vals[q][1];
                    double res = (fabs(cv) > 1e-6)
                                     ? fabs(gv + lam * (cv > 0.0 ? 1.0 : -1.0))
                                     : fmax(0.0, fabs(gv) - lam);
                    if (res > max_kkt) max_kkt = res;
                }
            }
        }
        CHECK(max_kkt < 1e-3, "CS-MRI exact KKT subgradient optimality");

        free(ph); free(mask); free(ksp); free(xout); free(ref_x);
        free(kr); free(ki);
    }
}

typedef struct cpu_tsan_arg {
    int tid;
    int bad;
} cpu_tsan_arg;

static void *cpu_tsan_fn(void *vp)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)vp;
    uint64_t rng = 0x777ULL + (uint64_t)a->tid * 99991ULL;
    const uint32_t H = 32u, W = 32u;
    float in[1024], out[1024], rec[1024];
    for (int i = 0; i < 1024; i++) in[i] = (float)rng_sym(&rng, 2.0);
    bm_wavelet_2d_desc d2 = {1u, H, W, 3u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC, 0u};
    bm_wavelet_denoise_2d_desc dd = {
        1u, H, W, 2u, BM_WAVELET_CDF53, BM_WAVELET_SYMMETRIC,
        BM_WAVELET_THRESH_SOFT, BM_WAVELET_SHRINK_BAYESSHRINK, 0.0f, 0.0f, 0u};
    bm_wavelet_params p = {2u, 0u};
    for (int it = 0; it < 12; it++) {
        if (bm_cpu_wavelet_dwt_2d_f32(&d2, in, out, &p, NULL) != BM_OK ||
            bm_cpu_wavelet_idwt_2d_f32(&d2, out, rec, &p, NULL) != BM_OK ||
            rel_l2_f32_f32(rec, in, 1024u) > 1e-5 ||
            bm_cpu_wavelet_denoise_2d_f32(&dd, in, out, &p, NULL) != BM_OK) {
            a->bad = 1;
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
        args[i].tid = i; args[i].bad = 0;
        pthread_create(&th[i], NULL, cpu_tsan_fn, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].bad == 0, "4-thread CPU TSan stress");
    }
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU, Private-Buffer, Hetero, Canary _encode, & TSan Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                       const void *src, size_t bytes)
{
    size_t len = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> stg =
        [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    if (src != NULL) memcpy(stg.contents, src, bytes);
    else memset(stg.contents, 0, len);
    id<MTLBuffer> prv =
        [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg sourceOffset:0u toBuffer:prv destinationOffset:0u size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return prv;
}

static void read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                         id<MTLBuffer> prv, void *dst, size_t bytes)
{
    id<MTLBuffer> stg =
        [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                         options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:prv sourceOffset:0u toBuffer:stg destinationOffset:0u size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static int check_canary_0xA5(const uint8_t *base, size_t off, size_t doc_bytes,
                             size_t guard_bytes)
{
    for (size_t i = 0u; i < off; i++) {
        if (base[i] != 0xA5u) return 0;
    }
    for (size_t i = 0u; i < guard_bytes; i++) {
        if (base[off + doc_bytes + i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_gpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[2048];
    msg[0] = '\0';
    bm_gpu_wavelet *g = NULL;
    bm_status cst = bm_gpu_wavelet_create((__bridge void *)dev, (__bridge void *)q,
                                          BM_WAVELET_GPU, &g, msg, sizeof msg);
    if (cst != BM_OK) {
        fprintf(stderr, "create GPU ctx msg: %s\n", msg);
    }
    CHECK_EQ_ST(cst, BM_OK, "create GPU ctx");
    if (g == NULL) return;
    uint64_t rng = 0xBEEF127ULL;

    // 1D: small TG (N=31, N=512), large tiled (N=5000 CDF97+SYM), large polyphase (N=5000 DB4+SYM)
    const struct {
        uint32_t B, N, lv;
        bm_wavelet_family fam;
        bm_wavelet_boundary bnd;
    } c1[] = {
        {4u, 31u, 3u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC},
        {4u, 512u, 4u, BM_WAVELET_DB4, BM_WAVELET_PERIODIC},
        {3u, 5000u, 3u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC},
        {2u, 5000u, 2u, BM_WAVELET_DB4, BM_WAVELET_SYMMETRIC},
        {2u, 4101u, 2u, BM_WAVELET_CDF53, BM_WAVELET_PERIODIC},
        {2u, 65u, 3u, BM_WAVELET_HAAR, BM_WAVELET_SYMMETRIC},
    };
    for (size_t ci = 0u; ci < sizeof(c1) / sizeof(c1[0]); ci++) {
        bm_wavelet_1d_desc d = {c1[ci].B, c1[ci].N, c1[ci].lv, c1[ci].fam,
                                c1[ci].bnd, 0u};
        size_t tot = (size_t)d.batch * d.n;
        id<MTLBuffer> bi = make_shared(dev, tot * 4u);
        id<MTLBuffer> bo = make_shared(dev, tot * 4u);
        id<MTLBuffer> br = make_shared(dev, tot * 4u);
        float *in_p = (float *)bi.contents;
        for (size_t i = 0u; i < tot; i++) in_p[i] = (float)rng_sym(&rng, 2.0);
        double *ref = (double *)malloc(tot * sizeof(double));
        ref_dwt1d(in_p, ref, d.batch, d.n, d.levels, d.family, d.boundary);

        bm_wavelet_info info;
        CHECK_EQ_ST(bm_gpu_wavelet_dwt_1d_f32(g, &d, (__bridge void *)bi,
                                              (__bridge void *)bo, NULL, &info),
                    BM_OK, "gpu dwt1d");
        CHECK(info.gpu_ns > 0.0, "gpu dwt1d gpu_ns > 0");
        CHECK(rel_l2_f32_f64((const float *)bo.contents, ref, tot) < 1e-5,
              "gpu dwt1d vs double");
        CHECK_EQ_ST(bm_gpu_wavelet_idwt_1d_f32(g, &d, (__bridge void *)bo,
                                               (__bridge void *)br, NULL, NULL),
                    BM_OK, "gpu idwt1d");
        CHECK(rel_l2_f32_f32((const float *)br.contents, in_p, tot) < 1e-5,
              "gpu idwt1d exact PR");
        // In-place GPU test
        memcpy(br.contents, in_p, tot * 4u);
        CHECK_EQ_ST(bm_gpu_wavelet_dwt_1d_f32(g, &d, (__bridge void *)br,
                                              (__bridge void *)br, NULL, NULL),
                    BM_OK, "gpu dwt1d inplace");
        CHECK(rel_l2_f32_f64((const float *)br.contents, ref, tot) < 1e-5,
              "gpu dwt1d inplace parity");
        CHECK_EQ_ST(bm_gpu_wavelet_idwt_1d_f32(g, &d, (__bridge void *)br,
                                               (__bridge void *)br, NULL, NULL),
                    BM_OK, "gpu idwt1d inplace");
        CHECK(rel_l2_f32_f32((const float *)br.contents, in_p, tot) < 1e-5,
              "gpu idwt1d inplace PR");
        free(ref);
    }

    // 2D: fused tile (even & odd WSS, even PER) + polyphase (DB4+SYM, odd PER, small)
    const struct {
        uint32_t B, H, W, lv;
        bm_wavelet_family fam;
        bm_wavelet_boundary bnd;
    } c2[] = {
        {2u, 128u, 128u, 4u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC},
        {2u, 73u, 95u, 3u, BM_WAVELET_CDF53, BM_WAVELET_SYMMETRIC},
        {2u, 64u, 96u, 3u, BM_WAVELET_DB4, BM_WAVELET_PERIODIC},
        {2u, 33u, 45u, 2u, BM_WAVELET_DB4, BM_WAVELET_SYMMETRIC},
        {2u, 25u, 31u, 2u, BM_WAVELET_CDF97, BM_WAVELET_PERIODIC},
        {2u, 67u, 71u, 3u, BM_WAVELET_HAAR, BM_WAVELET_SYMMETRIC},
    };
    for (size_t ci = 0u; ci < sizeof(c2) / sizeof(c2[0]); ci++) {
        bm_wavelet_2d_desc d = {c2[ci].B, c2[ci].H, c2[ci].W, c2[ci].lv,
                                c2[ci].fam, c2[ci].bnd, 0u};
        size_t tot = (size_t)d.batch * d.height * d.width;
        id<MTLBuffer> bi = make_shared(dev, tot * 4u);
        id<MTLBuffer> bo = make_shared(dev, tot * 4u);
        id<MTLBuffer> br = make_shared(dev, tot * 4u);
        float *in_p = (float *)bi.contents;
        for (size_t i = 0u; i < tot; i++) in_p[i] = (float)rng_sym(&rng, 2.0);
        double *ref = (double *)malloc(tot * sizeof(double));
        for (uint32_t b = 0u; b < d.batch; b++) {
            double *rp = ref + (size_t)b * d.height * d.width;
            for (size_t i = 0u; i < (size_t)d.height * d.width; i++)
                rp[i] = (double)in_p[(size_t)b * d.height * d.width + i];
            ref_dwt2d_plane(rp, d.height, d.width, d.levels, d.family, d.boundary);
        }
        CHECK_EQ_ST(bm_gpu_wavelet_dwt_2d_f32(g, &d, (__bridge void *)bi,
                                              (__bridge void *)bo, NULL, NULL),
                    BM_OK, "gpu dwt2d");
        CHECK(rel_l2_f32_f64((const float *)bo.contents, ref, tot) < 1e-5,
              "gpu dwt2d vs double");
        CHECK_EQ_ST(bm_gpu_wavelet_idwt_2d_f32(g, &d, (__bridge void *)bo,
                                               (__bridge void *)br, NULL, NULL),
                    BM_OK, "gpu idwt2d");
        CHECK(rel_l2_f32_f32((const float *)br.contents, in_p, tot) < 1e-5,
              "gpu idwt2d PR");
        free(ref);
    }

    // 3D: tiled & polyphase odd/even
    const struct {
        uint32_t B, D, H, W, lv;
        bm_wavelet_family fam;
        bm_wavelet_boundary bnd;
    } c3[] = {
        {1u, 32u, 32u, 32u, 3u, BM_WAVELET_CDF53, BM_WAVELET_SYMMETRIC},
        {2u, 17u, 19u, 21u, 2u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC},
        {1u, 16u, 16u, 16u, 2u, BM_WAVELET_DB4, BM_WAVELET_PERIODIC},
        {1u, 9u, 11u, 13u, 2u, BM_WAVELET_DB4, BM_WAVELET_SYMMETRIC},
    };
    for (size_t ci = 0u; ci < sizeof(c3) / sizeof(c3[0]); ci++) {
        bm_wavelet_3d_desc d = {c3[ci].B, c3[ci].D, c3[ci].H, c3[ci].W,
                                c3[ci].lv, c3[ci].fam, c3[ci].bnd, 0u};
        size_t tot = (size_t)d.batch * d.depth * d.height * d.width;
        id<MTLBuffer> bi = make_shared(dev, tot * 4u);
        id<MTLBuffer> bo = make_shared(dev, tot * 4u);
        id<MTLBuffer> br = make_shared(dev, tot * 4u);
        float *in_p = (float *)bi.contents;
        for (size_t i = 0u; i < tot; i++) in_p[i] = (float)rng_sym(&rng, 2.0);
        double *ref = (double *)malloc(tot * sizeof(double));
        ref_dwt3d_exact(in_p, ref, d.batch, d.depth, d.height, d.width,
                        d.levels, d.family, d.boundary);
        CHECK_EQ_ST(bm_gpu_wavelet_dwt_3d_f32(g, &d, (__bridge void *)bi,
                                              (__bridge void *)bo, NULL, NULL),
                    BM_OK, "gpu dwt3d");
        CHECK(rel_l2_f32_f64((const float *)bo.contents, ref, tot) < 1e-5,
              "gpu dwt3d vs double");
        CHECK_EQ_ST(bm_gpu_wavelet_idwt_3d_f32(g, &d, (__bridge void *)bo,
                                               (__bridge void *)br, NULL, NULL),
                    BM_OK, "gpu idwt3d");
        CHECK(rel_l2_f32_f32((const float *)br.contents, in_p, tot) < 1e-5,
              "gpu idwt3d PR");
        free(ref);
    }

    // Denoise 2D: all 4 shrink rules x 3 thresh modes (fused tile + polyphase)
    {
        const uint32_t H = 64u, W = 64u;
        const size_t HW = (size_t)H * W;
        id<MTLBuffer> bi = make_shared(dev, HW * 4u);
        id<MTLBuffer> bo = make_shared(dev, HW * 4u);
        float *inp = (float *)bi.contents;
        build_mri_phantom(inp, H, W);
        for (size_t i = 0u; i < HW; i++)
            inp[i] += (float)rng_sym(&rng, 0.12);
        double *ref = (double *)malloc(HW * sizeof(double));
        for (int rule = 0; rule <= BM_WAVELET_SHRINK_SURESHRINK; rule++) {
            for (int tm = 0; tm <= BM_WAVELET_THRESH_GARROTE; tm++) {
                bm_wavelet_denoise_2d_desc dd = {
                    1u, H, W, 3u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC,
                    (bm_wavelet_thresh_mode)tm, (bm_wavelet_shrink_rule)rule,
                    0.12f, 0.0f, 0u};
                bm_wavelet_denoise_info di;
                CHECK_EQ_ST(bm_gpu_wavelet_denoise_2d_f32(
                                g, &dd, (__bridge void *)bi, (__bridge void *)bo,
                                NULL, &di),
                            BM_OK, "gpu denoise");
                double r_sig = 0.0;
                ref_denoise_2d(&dd, inp, ref, &r_sig);
                CHECK(rel_l2_f32_f64((const float *)bo.contents, ref, HW) < 1e-4,
                      "gpu denoise vs double");
                if (rule != BM_WAVELET_SHRINK_FIXED) {
                    CHECK(fabs(di.sigma_est - r_sig) < 1e-4,
                          "gpu denoise MAD sigma");
                }
            }
        }
        // Pure-noise BayesShrink CPU vs GPU mean_threshold & zero_frac parity
        {
            bm_wavelet_denoise_2d_desc dp = {
                1u, H, W, 3u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC,
                BM_WAVELET_THRESH_SOFT, BM_WAVELET_SHRINK_BAYESSHRINK,
                0.0f, 10.0f, 0u};
            bm_wavelet_denoise_info ci_dn, gi_dn;
            float *cpu_dn = (float *)malloc(HW * sizeof(float));
            CHECK_EQ_ST(bm_cpu_wavelet_denoise_2d_f32(&dp, inp, cpu_dn, NULL,
                                                      &ci_dn),
                        BM_OK, "cpu pure-noise BayesShrink ref");
            CHECK_EQ_ST(bm_gpu_wavelet_denoise_2d_f32(
                            g, &dp, (__bridge void *)bi, (__bridge void *)bo,
                            NULL, &gi_dn),
                        BM_OK, "gpu pure-noise BayesShrink");
            CHECK(fabs(ci_dn.mean_threshold - gi_dn.mean_threshold) < 1e-6 &&
                      ci_dn.mean_threshold == 0.0,
                  "cpu/gpu pure-noise BayesShrink mean_threshold parity");
            CHECK(fabs(ci_dn.zero_frac - gi_dn.zero_frac) < 1e-6 &&
                      gi_dn.zero_frac == 1.0,
                  "cpu/gpu pure-noise BayesShrink zero_frac parity");
            CHECK(rel_l2_f32_f32((const float *)bo.contents, cpu_dn, HW) < 1e-5,
                  "cpu/gpu pure-noise BayesShrink output parity");
            free(cpu_dn);
        }
        free(ref);
    }

    // CS-MRI: GPU parity vs pure-double (CDF97 + TV & DB4 + x_init & real-proj)
    {
        const uint32_t H = 64u, W = 64u;
        const size_t HW = (size_t)H * W;
        id<MTLBuffer> bk = make_shared(dev, HW * 8u);
        id<MTLBuffer> bm = make_shared(dev, HW * 4u);
        id<MTLBuffer> bx = make_shared(dev, HW * 8u);
        float *ph = (float *)malloc(HW * sizeof(float));
        build_mri_phantom(ph, H, W);
        build_vd_mask_4x((float *)bm.contents, H, W, 0x127C5ULL);
        double *kr = (double *)malloc(HW * sizeof(double));
        double *ki = (double *)calloc(HW, sizeof(double));
        for (size_t i = 0u; i < HW; i++) kr[i] = (double)ph[i];
        ref_fft2d_d(kr, ki, H, W, -1);
        float *kp = (float *)bk.contents;
        const float *mp = (const float *)bm.contents;
        for (size_t i = 0u; i < HW; i++) {
            kp[2u * i] = (float)(mp[i] * kr[i]);
            kp[2u * i + 1u] = (float)(mp[i] * ki[i]);
        }
        double *ref_x = (double *)malloc(HW * 2u * sizeof(double));
        bm_wavelet_cs_mri_desc dm = {
            1u, H, W, 3u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC,
            40u, 4u, 0.002f, 0.0015f, 1.0f, BM_WAVELET_CS_MRI_REAL_PROJ};
        bm_wavelet_cs_mri_info ci;
        CHECK_EQ_ST(bm_gpu_wavelet_cs_mri_f32(
                        g, &dm, (__bridge void *)bk, (__bridge void *)bm, NULL,
                        (__bridge void *)bx, NULL, &ci),
                    BM_OK, "gpu cs_mri");
        ref_cs_mri_d(&dm, kp, mp, NULL, ref_x);
        CHECK(rel_l2_f32_f64((const float *)bx.contents, ref_x, HW * 2u) < 1e-4,
              "gpu cs_mri vs double");
        CHECK(ci.obj_final < ci.obj_init && ci.gpu_ns > 0.0,
              "gpu cs_mri obj decreased + gpu_ns > 0");
        free(ph); free(kr); free(ki); free(ref_x);
    }
    bm_gpu_wavelet_free(g);
}

static void test_hw_private_buffer_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_wavelet *ctx[4] = {NULL};
    for (int m = 0; m < 4; m++) {
        CHECK_EQ_ST(bm_gpu_wavelet_create((__bridge void *)dev,
                                          (__bridge void *)q,
                                          (bm_wavelet_mode)m, &ctx[m], msg,
                                          sizeof msg),
                    BM_OK, "create mode ctx");
    }

    // Minimal 1-item edge shapes (B=1, N=2 / 2x2 / 2x2x2 / 8x8) — NEVER CPU shortcut!
    // 1D: B=1, N=2
    {
        float in_h[2] = {1.5f, -0.5f}, ref_o[2] = {0};
        bm_wavelet_1d_desc d = {1u, 2u, 1u, BM_WAVELET_CDF97,
                                BM_WAVELET_SYMMETRIC, 0u};
        CHECK_EQ_ST(bm_cpu_wavelet_dwt_1d_f32(&d, in_h, ref_o, NULL, NULL),
                    BM_OK, "ref 1d min");
        id<MTLBuffer> si = make_shared(dev, 8u);
        id<MTLBuffer> so = make_shared(dev, 8u);
        memcpy(si.contents, in_h, 8u);
        id<MTLBuffer> pi = make_private_copy(dev, q, in_h, 8u);
        id<MTLBuffer> po = make_private_copy(dev, q, NULL, 8u);
        for (int m = 0; m < 4; m++) {
            int expect_ok = (m == BM_WAVELET_GPU || m == BM_WAVELET_AUTO);
            bm_status want = expect_ok ? BM_OK : BM_ERR_ARG;
            CHECK_EQ_ST(bm_gpu_wavelet_dwt_1d_f32(
                            ctx[m], &d, (__bridge void *)pi, (__bridge void *)so,
                            NULL, NULL),
                        want, "1d min priv in");
            CHECK_EQ_ST(bm_gpu_wavelet_dwt_1d_f32(
                            ctx[m], &d, (__bridge void *)si, (__bridge void *)po,
                            NULL, NULL),
                        want, "1d min priv out");
            CHECK_EQ_ST(bm_gpu_wavelet_dwt_1d_f32(
                            ctx[m], &d, (__bridge void *)pi, (__bridge void *)po,
                            NULL, NULL),
                        want, "1d min priv both");
            if (expect_ok) {
                float got[2];
                read_private(dev, q, po, got, 8u);
                CHECK(rel_l2_f32_f32(got, ref_o, 2u) < 1e-5,
                      "1d min priv output parity");
            }
        }
    }
    // 2D & Denoise 2D: B=1, 2x2
    {
        float in_h[4] = {1.0f, 2.0f, -1.0f, 0.5f}, ref2[4] = {0}, refd[4] = {0};
        bm_wavelet_2d_desc d2 = {1u, 2u, 2u, 1u, BM_WAVELET_HAAR,
                                 BM_WAVELET_SYMMETRIC, 0u};
        bm_wavelet_denoise_2d_desc dd = {
            1u, 2u, 2u, 1u, BM_WAVELET_HAAR, BM_WAVELET_SYMMETRIC,
            BM_WAVELET_THRESH_SOFT, BM_WAVELET_SHRINK_FIXED, 0.2f, 0.0f, 0u};
        CHECK_EQ_ST(bm_cpu_wavelet_dwt_2d_f32(&d2, in_h, ref2, NULL, NULL), BM_OK, "ref2");
        CHECK_EQ_ST(bm_cpu_wavelet_denoise_2d_f32(&dd, in_h, refd, NULL, NULL), BM_OK, "refd");
        id<MTLBuffer> si = make_shared(dev, 16u);
        id<MTLBuffer> so = make_shared(dev, 16u);
        memcpy(si.contents, in_h, 16u);
        id<MTLBuffer> pi = make_private_copy(dev, q, in_h, 16u);
        id<MTLBuffer> po = make_private_copy(dev, q, NULL, 16u);
        for (int m = 0; m < 4; m++) {
            int ok = (m == BM_WAVELET_GPU || m == BM_WAVELET_AUTO);
            bm_status want = ok ? BM_OK : BM_ERR_ARG;
            CHECK_EQ_ST(bm_gpu_wavelet_dwt_2d_f32(
                            ctx[m], &d2, (__bridge void *)pi, (__bridge void *)po,
                            NULL, NULL),
                        want, "2d min priv");
            CHECK_EQ_ST(bm_gpu_wavelet_denoise_2d_f32(
                            ctx[m], &dd, (__bridge void *)pi, (__bridge void *)so,
                            NULL, NULL),
                        want, "denoise min priv in");
            CHECK_EQ_ST(bm_gpu_wavelet_denoise_2d_f32(
                            ctx[m], &dd, (__bridge void *)si, (__bridge void *)po,
                            NULL, NULL),
                        want, "denoise min priv out");
            if (ok) {
                float got[4];
                read_private(dev, q, po, got, 16u);
                CHECK(rel_l2_f32_f32(got, refd, 4u) < 1e-5, "denoise min priv parity");
            }
        }
    }
    // 3D: B=1, 2x2x2
    {
        float in_h[8] = {1, -2, 3, -4, 0.5f, 1.5f, -0.5f, 2.5f}, ref3[8] = {0};
        bm_wavelet_3d_desc d3 = {1u, 2u, 2u, 2u, 1u, BM_WAVELET_CDF53,
                                 BM_WAVELET_SYMMETRIC, 0u};
        CHECK_EQ_ST(bm_cpu_wavelet_dwt_3d_f32(&d3, in_h, ref3, NULL, NULL), BM_OK, "ref3");
        id<MTLBuffer> pi = make_private_copy(dev, q, in_h, 32u);
        id<MTLBuffer> po = make_private_copy(dev, q, NULL, 32u);
        for (int m = 0; m < 4; m++) {
            int ok = (m == BM_WAVELET_GPU || m == BM_WAVELET_AUTO);
            CHECK_EQ_ST(bm_gpu_wavelet_dwt_3d_f32(
                            ctx[m], &d3, (__bridge void *)pi, (__bridge void *)po,
                            NULL, NULL),
                        ok ? BM_OK : BM_ERR_ARG, "3d min priv");
            if (ok) {
                float got[8];
                read_private(dev, q, po, got, 32u);
                CHECK(rel_l2_f32_f32(got, ref3, 8u) < 1e-5, "3d min priv parity");
            }
        }
    }
    // CS-MRI full-slot private matrix (B=1, 8x8: kspace, mask, x_init, x_out!)
    {
        float k_h[128], m_h[64], xi_h[128], ref_x[128];
        for (int i = 0; i < 64; i++) {
            m_h[i] = (i % 2 == 0) ? 1.0f : 0.0f;
            k_h[2 * i] = 0.05f * (float)(i - 32);
            k_h[2 * i + 1] = -0.03f * (float)(i % 7);
            xi_h[2 * i] = 0.1f;
            xi_h[2 * i + 1] = 0.0f;
        }
        bm_wavelet_cs_mri_desc dm = {
            1u, 8u, 8u, 1u, BM_WAVELET_HAAR, BM_WAVELET_PERIODIC,
            4u, 0u, 0.01f, 0.0f, 1.0f, 0u};
        CHECK_EQ_ST(bm_cpu_wavelet_cs_mri_f32(&dm, k_h, m_h, xi_h, ref_x, NULL, NULL),
                    BM_OK, "ref csmri min");
        id<MTLBuffer> sk = make_shared(dev, 512u), sm = make_shared(dev, 256u);
        id<MTLBuffer> sxi = make_shared(dev, 512u), sxo = make_shared(dev, 512u);
        memcpy(sk.contents, k_h, 512u); memcpy(sm.contents, m_h, 256u);
        memcpy(sxi.contents, xi_h, 512u);
        id<MTLBuffer> pk = make_private_copy(dev, q, k_h, 512u);
        id<MTLBuffer> pm = make_private_copy(dev, q, m_h, 256u);
        id<MTLBuffer> pxi = make_private_copy(dev, q, xi_h, 512u);
        id<MTLBuffer> pxo = make_private_copy(dev, q, NULL, 512u);
        for (int m = 0; m < 4; m++) {
            int ok = (m == BM_WAVELET_GPU || m == BM_WAVELET_AUTO);
            bm_status want = ok ? BM_OK : BM_ERR_ARG;
            // Test EVERY individual slot private under CPU/HETERO -> BM_ERR_ARG!
            CHECK_EQ_ST(bm_gpu_wavelet_cs_mri_f32(
                            ctx[m], &dm, (__bridge void *)pk, (__bridge void *)sm,
                            (__bridge void *)sxi, (__bridge void *)sxo, NULL, NULL),
                        want, "csmri priv kspace");
            CHECK_EQ_ST(bm_gpu_wavelet_cs_mri_f32(
                            ctx[m], &dm, (__bridge void *)sk, (__bridge void *)pm,
                            (__bridge void *)sxi, (__bridge void *)sxo, NULL, NULL),
                        want, "csmri priv mask");
            CHECK_EQ_ST(bm_gpu_wavelet_cs_mri_f32(
                            ctx[m], &dm, (__bridge void *)sk, (__bridge void *)sm,
                            (__bridge void *)pxi, (__bridge void *)sxo, NULL, NULL),
                        want, "csmri priv x_init");
            CHECK_EQ_ST(bm_gpu_wavelet_cs_mri_f32(
                            ctx[m], &dm, (__bridge void *)sk, (__bridge void *)sm,
                            (__bridge void *)sxi, (__bridge void *)pxo, NULL, NULL),
                        want, "csmri priv x_out");
            CHECK_EQ_ST(bm_gpu_wavelet_cs_mri_f32(
                            ctx[m], &dm, (__bridge void *)pk, (__bridge void *)pm,
                            (__bridge void *)pxi, (__bridge void *)pxo, NULL, NULL),
                        want, "csmri priv all");
            if (ok) {
                float got[128];
                read_private(dev, q, pxo, got, 512u);
                CHECK(rel_l2_f32_f32(got, ref_x, 128u) < 1e-4,
                      "csmri min priv all parity");
            }
        }
    }
    for (int m = 0; m < 4; m++) bm_gpu_wavelet_free(ctx[m]);
}

static void test_hw_hetero_extreme_splits(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_wavelet *h = NULL;
    CHECK_EQ_ST(bm_gpu_wavelet_create((__bridge void *)dev, (__bridge void *)q,
                                      BM_WAVELET_HETERO, &h, msg, sizeof msg),
                BM_OK, "create HETERO ctx");
    CHECK_EQ_ST(bm_gpu_wavelet_set_split(h, -0.1f), BM_ERR_ARG, "neg split");
    CHECK_EQ_ST(bm_gpu_wavelet_set_split(h, 1.0f), BM_ERR_ARG, "split==1");
    CHECK_EQ_ST(bm_gpu_wavelet_set_split(h, NAN), BM_ERR_ARG, "nan split");

    uint64_t rng = 0x998877ULL;
    const float splits[3] = {0.01f, 0.99f, 0.0f};
    for (int si = 0; si < 3; si++) {
        CHECK_EQ_ST(bm_gpu_wavelet_set_split(h, splits[si]), BM_OK, "set_split");

        // 1D odd item_bytes (N=37 -> 148 B -> cacheline_step = 32!)
        {
            bm_wavelet_1d_desc d = {128u, 37u, 3u, BM_WAVELET_CDF97,
                                    BM_WAVELET_SYMMETRIC, 0u};
            size_t tot = (size_t)d.batch * d.n;
            id<MTLBuffer> bi = make_shared(dev, tot * 4u);
            id<MTLBuffer> bo = make_shared(dev, tot * 4u);
            float *inp = (float *)bi.contents;
            for (size_t i = 0u; i < tot; i++) inp[i] = (float)rng_sym(&rng, 2.0);
            float *cpu_o = (float *)malloc(tot * 4u);
            CHECK_EQ_ST(bm_cpu_wavelet_dwt_1d_f32(&d, inp, cpu_o, NULL, NULL), BM_OK, "cpu1d");
            CHECK_EQ_ST(bm_gpu_wavelet_dwt_1d_f32(h, &d, (__bridge void *)bi,
                                                  (__bridge void *)bo, NULL, NULL),
                        BM_OK, "het1d");
            CHECK(rel_l2_f32_f32((const float *)bo.contents, cpu_o, tot) < 1e-5,
                  "het1d odd-step parity");
            free(cpu_o);
        }
        // 2D batched hetero
        {
            bm_wavelet_2d_desc d = {8u, 64u, 64u, 3u, BM_WAVELET_CDF97,
                                    BM_WAVELET_SYMMETRIC, 0u};
            size_t tot = (size_t)d.batch * d.height * d.width;
            id<MTLBuffer> bi = make_shared(dev, tot * 4u);
            id<MTLBuffer> bo = make_shared(dev, tot * 4u);
            float *inp = (float *)bi.contents;
            for (size_t i = 0u; i < tot; i++) inp[i] = (float)rng_sym(&rng, 2.0);
            float *cpu_o = (float *)malloc(tot * 4u);
            CHECK_EQ_ST(bm_cpu_wavelet_dwt_2d_f32(&d, inp, cpu_o, NULL, NULL), BM_OK, "cpu2d");
            CHECK_EQ_ST(bm_gpu_wavelet_dwt_2d_f32(h, &d, (__bridge void *)bi,
                                                  (__bridge void *)bo, NULL, NULL),
                        BM_OK, "het2d");
            CHECK(rel_l2_f32_f32((const float *)bo.contents, cpu_o, tot) < 1e-5,
                  "het2d parity");
            free(cpu_o);
        }
        // 3D single-volume Z-slab & Y-slab HETERO (both 128B-aligned & odd plane!)
        {
            const uint32_t d3s[2][3] = {{32u, 32u, 32u}, {17u, 19u, 21u}};
            for (int di = 0; di < 2; di++) {
                uint32_t D = d3s[di][0], H = d3s[di][1], W = d3s[di][2];
                bm_wavelet_3d_desc d = {1u, D, H, W, 3u, BM_WAVELET_CDF53,
                                        BM_WAVELET_SYMMETRIC, 0u};
                size_t tot = (size_t)D * H * W;
                id<MTLBuffer> bi = make_shared(dev, tot * 4u);
                id<MTLBuffer> bo = make_shared(dev, tot * 4u);
                float *inp = (float *)bi.contents;
                for (size_t i = 0u; i < tot; i++) inp[i] = (float)rng_sym(&rng, 2.0);
                float *cpu_o = (float *)malloc(tot * 4u);
                CHECK_EQ_ST(bm_cpu_wavelet_dwt_3d_f32(&d, inp, cpu_o, NULL, NULL), BM_OK, "cpu3d");
                bm_wavelet_info wi;
                CHECK_EQ_ST(bm_gpu_wavelet_dwt_3d_f32(h, &d, (__bridge void *)bi,
                                                      (__bridge void *)bo, NULL, &wi),
                            BM_OK, "het3d single-vol");
                CHECK(rel_l2_f32_f32((const float *)bo.contents, cpu_o, tot) < 1e-5,
                      "het3d Z/Y-slab parity");
                free(cpu_o);
            }
        }
    }
    // Shape-key recalibration: adaptive split across two distinct shapes (multiple calls).
    {
        CHECK_EQ_ST(bm_gpu_wavelet_set_split(h, 0.0f), BM_OK, "reset auto split");
        const uint32_t ns[2] = {128u, 256u};
        for (int si = 0; si < 2; si++) {
            bm_wavelet_1d_desc d = {64u, ns[si], 3u, BM_WAVELET_CDF97,
                                    BM_WAVELET_SYMMETRIC, 0u};
            size_t tot = (size_t)d.batch * d.n;
            id<MTLBuffer> bi = make_shared(dev, tot * 4u);
            id<MTLBuffer> bo = make_shared(dev, tot * 4u);
            float *inp = (float *)bi.contents;
            for (size_t i = 0u; i < tot; i++) inp[i] = (float)rng_sym(&rng, 2.0);
            float *cpu_o = (float *)malloc(tot * 4u);
            CHECK_EQ_ST(bm_cpu_wavelet_dwt_1d_f32(&d, inp, cpu_o, NULL, NULL), BM_OK, "cpu recal");
            for (int call = 0; call < 4; call++) {
                CHECK_EQ_ST(bm_gpu_wavelet_dwt_1d_f32(h, &d, (__bridge void *)bi,
                                                      (__bridge void *)bo, NULL, NULL),
                            BM_OK, "het recal call");
                CHECK(rel_l2_f32_f32((const float *)bo.contents, cpu_o, tot) < 1e-5,
                      "het recal parity");
            }
            free(cpu_o);
        }
    }
    bm_gpu_wavelet_free(h);
}

static void test_hw_single_cb_encode_canaries_and_errors(id<MTLDevice> dev,
                                                        id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_wavelet *g = NULL;
    CHECK_EQ_ST(bm_gpu_wavelet_create((__bridge void *)dev, (__bridge void *)q,
                                      BM_WAVELET_GPU, &g, msg, sizeof msg),
                BM_OK, "create encode ctx");

    const size_t off4 = 4u;
    const size_t guard = 64u;
    uint64_t rng = 0xCAFE127ULL;

    // Chain ALL 8 public _encode APIs inside ONE single MTLCommandBuffer,
    // each with off4 = 4u AND 0xA5 guard canaries immediately after off4 + doc_bytes!
    const size_t n1 = 32u * 4u;
    const size_t n2 = 16u * 16u * 4u;
    const size_t n3 = 8u * 8u * 8u * 4u;
    const size_t nc = 16u * 16u * 8u;
    const size_t nm = 16u * 16u * 4u;
    const size_t nsum = 16u;

    id<MTLBuffer> b1_in = make_shared(dev, off4 + n1 + guard);
    id<MTLBuffer> b1_d = make_shared(dev, off4 + n1 + guard);
    id<MTLBuffer> b1_r = make_shared(dev, off4 + n1 + guard);
    id<MTLBuffer> s1_d = make_shared(dev, off4 + nsum + guard);
    id<MTLBuffer> s1_r = make_shared(dev, off4 + nsum + guard);

    id<MTLBuffer> b2_in = make_shared(dev, off4 + n2 + guard);
    id<MTLBuffer> b2_d = make_shared(dev, off4 + n2 + guard);
    id<MTLBuffer> b2_r = make_shared(dev, off4 + n2 + guard);
    id<MTLBuffer> b2_dn = make_shared(dev, off4 + n2 + guard);
    id<MTLBuffer> s2_d = make_shared(dev, off4 + nsum + guard);
    id<MTLBuffer> s2_r = make_shared(dev, off4 + nsum + guard);
    id<MTLBuffer> s2_dn = make_shared(dev, off4 + nsum + guard);

    id<MTLBuffer> b3_in = make_shared(dev, off4 + n3 + guard);
    id<MTLBuffer> b3_d = make_shared(dev, off4 + n3 + guard);
    id<MTLBuffer> b3_r = make_shared(dev, off4 + n3 + guard);
    id<MTLBuffer> s3_d = make_shared(dev, off4 + nsum + guard);
    id<MTLBuffer> s3_r = make_shared(dev, off4 + nsum + guard);

    id<MTLBuffer> bc_k = make_shared(dev, off4 + nc + guard);
    id<MTLBuffer> bc_m = make_shared(dev, off4 + nm + guard);
    id<MTLBuffer> bc_o = make_shared(dev, off4 + nc + guard);
    id<MTLBuffer> sc_o = make_shared(dev, off4 + nsum + guard);

    id<MTLBuffer> all_out[] = {b1_d, b1_r, s1_d, s1_r, b2_d, b2_r, b2_dn,
                               s2_d, s2_r, s2_dn, b3_d, b3_r, s3_d, s3_r,
                               bc_o, sc_o};
    for (size_t i = 0u; i < sizeof(all_out) / sizeof(all_out[0]); i++) {
        memset(all_out[i].contents, 0xA5, all_out[i].length);
    }

    float *p1 = (float *)((uint8_t *)b1_in.contents + off4);
    for (uint32_t i = 0u; i < 32u; i++) p1[i] = (float)rng_sym(&rng, 2.0);
    float *p2 = (float *)((uint8_t *)b2_in.contents + off4);
    for (uint32_t i = 0u; i < 256u; i++) p2[i] = (float)rng_sym(&rng, 2.0);
    float *p3 = (float *)((uint8_t *)b3_in.contents + off4);
    for (uint32_t i = 0u; i < 512u; i++) p3[i] = (float)rng_sym(&rng, 2.0);
    float *pk = (float *)((uint8_t *)bc_k.contents + off4);
    float *pm = (float *)((uint8_t *)bc_m.contents + off4);
    for (uint32_t i = 0u; i < 256u; i++) {
        pm[i] = (i % 2u == 0u) ? 1.0f : 0.0f;
        pk[2u * i] = (float)rng_sym(&rng, 0.5);
        pk[2u * i + 1u] = (float)rng_sym(&rng, 0.5);
    }

    bm_wavelet_1d_desc d1 = {1u, 32u, 3u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC, 0u};
    bm_wavelet_2d_desc d2 = {1u, 16u, 16u, 2u, BM_WAVELET_CDF53, BM_WAVELET_SYMMETRIC, 0u};
    bm_wavelet_3d_desc d3 = {1u, 8u, 8u, 8u, 2u, BM_WAVELET_HAAR, BM_WAVELET_SYMMETRIC, 0u};
    bm_wavelet_denoise_2d_desc ddn = {
        1u, 16u, 16u, 2u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC,
        BM_WAVELET_THRESH_SOFT, BM_WAVELET_SHRINK_BAYESSHRINK, 0.0f, 0.0f, 0u};
    bm_wavelet_cs_mri_desc dcs = {
        1u, 16u, 16u, 2u, BM_WAVELET_CDF97, BM_WAVELET_SYMMETRIC,
        8u, 2u, 0.01f, 0.005f, 1.0f, 0u};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK_EQ_ST(bm_gpu_wavelet_dwt_1d_f32_encode(
                    g, (__bridge void *)cb, &d1, (__bridge void *)b1_in, off4,
                    (__bridge void *)b1_d, off4, (__bridge void *)s1_d, off4, NULL),
                BM_OK, "enc dwt1d");
    CHECK_EQ_ST(bm_gpu_wavelet_idwt_1d_f32_encode(
                    g, (__bridge void *)cb, &d1, (__bridge void *)b1_d, off4,
                    (__bridge void *)b1_r, off4, (__bridge void *)s1_r, off4, NULL),
                BM_OK, "enc idwt1d");
    CHECK_EQ_ST(bm_gpu_wavelet_dwt_2d_f32_encode(
                    g, (__bridge void *)cb, &d2, (__bridge void *)b2_in, off4,
                    (__bridge void *)b2_d, off4, (__bridge void *)s2_d, off4, NULL),
                BM_OK, "enc dwt2d");
    CHECK_EQ_ST(bm_gpu_wavelet_idwt_2d_f32_encode(
                    g, (__bridge void *)cb, &d2, (__bridge void *)b2_d, off4,
                    (__bridge void *)b2_r, off4, (__bridge void *)s2_r, off4, NULL),
                BM_OK, "enc idwt2d");
    CHECK_EQ_ST(bm_gpu_wavelet_dwt_3d_f32_encode(
                    g, (__bridge void *)cb, &d3, (__bridge void *)b3_in, off4,
                    (__bridge void *)b3_d, off4, (__bridge void *)s3_d, off4, NULL),
                BM_OK, "enc dwt3d");
    CHECK_EQ_ST(bm_gpu_wavelet_idwt_3d_f32_encode(
                    g, (__bridge void *)cb, &d3, (__bridge void *)b3_d, off4,
                    (__bridge void *)b3_r, off4, (__bridge void *)s3_r, off4, NULL),
                BM_OK, "enc idwt3d");
    CHECK_EQ_ST(bm_gpu_wavelet_denoise_2d_f32_encode(
                    g, (__bridge void *)cb, &ddn, (__bridge void *)b2_in, off4,
                    (__bridge void *)b2_dn, off4, (__bridge void *)s2_dn, off4, NULL),
                BM_OK, "enc denoise2d");
    CHECK_EQ_ST(bm_gpu_wavelet_cs_mri_f32_encode(
                    g, (__bridge void *)cb, &dcs, (__bridge void *)bc_k, off4,
                    (__bridge void *)bc_m, off4, NULL, 0u, (__bridge void *)bc_o,
                    off4, (__bridge void *)sc_o, off4, NULL),
                BM_OK, "enc cs_mri");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB 8-encode completed");

    // Verify ALL 16 canary buffers intact at off4 = 4u!
    const size_t doc_lens[] = {n1, n1, nsum, nsum, n2, n2, n2,
                               nsum, nsum, nsum, n3, n3, nsum, nsum,
                               nc, nsum};
    for (size_t i = 0u; i < sizeof(all_out) / sizeof(all_out[0]); i++) {
        CHECK(check_canary_0xA5((const uint8_t *)all_out[i].contents, off4,
                                doc_lens[i], guard),
              "0xA5 canary intact at off4=4u");
    }
    // Verify chained exact PR & status code == 0.0f
    CHECK(rel_l2_f32_f32((const float *)((uint8_t *)b1_r.contents + off4), p1, 32u) < 1e-5,
          "enc 1D chain PR");
    CHECK(rel_l2_f32_f32((const float *)((uint8_t *)b2_r.contents + off4), p2, 256u) < 1e-5,
          "enc 2D chain PR");
    CHECK(rel_l2_f32_f32((const float *)((uint8_t *)b3_r.contents + off4), p3, 512u) < 1e-5,
          "enc 3D chain PR");
    CHECK(((const float *)((uint8_t *)s1_d.contents + off4))[3] == 0.0f, "s1_d code 0");
    CHECK(((const float *)((uint8_t *)s2_dn.contents + off4))[3] == 0.0f, "s2_dn code 0");
    CHECK(((const float *)((uint8_t *)sc_o.contents + off4))[3] == 0.0f, "sc_o code 0");

    // Verify distinct summary_out[3] error codes: 1.0f (non-finite) vs 2.0f (range)!
    {
        id<MTLBuffer> s_nf = make_shared(dev, off4 + nsum + guard);
        id<MTLBuffer> s_rg = make_shared(dev, off4 + nsum + guard);
        memset(s_nf.contents, 0xA5, s_nf.length);
        memset(s_rg.contents, 0xA5, s_rg.length);
        // 1) Non-finite mask -> summary_out[3] == 1.0f
        pm[3] = NAN;
        id<MTLCommandBuffer> cb1 = [q commandBuffer];
        CHECK_EQ_ST(bm_gpu_wavelet_cs_mri_f32_encode(
                        g, (__bridge void *)cb1, &dcs, (__bridge void *)bc_k,
                        off4, (__bridge void *)bc_m, off4, NULL, 0u,
                        (__bridge void *)bc_o, off4, (__bridge void *)s_nf, off4,
                        NULL),
                    BM_OK, "enc nf mask");
        [cb1 commit]; [cb1 waitUntilCompleted];
        CHECK(((const float *)((uint8_t *)s_nf.contents + off4))[3] == 1.0f,
              "summary_out[3] == 1.0f for non-finite");
        CHECK(check_canary_0xA5((const uint8_t *)s_nf.contents, off4, nsum, guard),
              "s_nf canary");

        // 2) Out-of-range mask (>1.0f) -> summary_out[3] == 2.0f
        pm[3] = 2.5f;
        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        CHECK_EQ_ST(bm_gpu_wavelet_cs_mri_f32_encode(
                        g, (__bridge void *)cb2, &dcs, (__bridge void *)bc_k,
                        off4, (__bridge void *)bc_m, off4, NULL, 0u,
                        (__bridge void *)bc_o, off4, (__bridge void *)s_rg, off4,
                        NULL),
                    BM_OK, "enc range mask");
        [cb2 commit]; [cb2 waitUntilCompleted];
        CHECK(((const float *)((uint8_t *)s_rg.contents + off4))[3] == 2.0f,
              "summary_out[3] == 2.0f for range");
        CHECK(check_canary_0xA5((const uint8_t *)s_rg.contents, off4, nsum, guard),
              "s_rg canary");
    }
    bm_gpu_wavelet_free(g);
}

typedef struct gpu_tsan_arg {
    bm_gpu_wavelet *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    int tid;
    int bad;
} gpu_tsan_arg;

static void *gpu_tsan_fn(void *vp)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)vp;
    @autoreleasepool {
        bm_wavelet_2d_desc d2 = {4u, 32u, 32u, 2u, BM_WAVELET_CDF97,
                                 BM_WAVELET_SYMMETRIC, 0u};
        size_t tot = 4u * 32u * 32u;
        id<MTLBuffer> bi = make_shared(a->dev, tot * 4u);
        id<MTLBuffer> bo = make_shared(a->dev, tot * 4u);
        id<MTLBuffer> br = make_shared(a->dev, tot * 4u);
        uint64_t rng = 0x555ULL + (uint64_t)a->tid * 1337ULL;
        float *p = (float *)bi.contents;
        for (size_t i = 0u; i < tot; i++) p[i] = (float)rng_sym(&rng, 2.0);
        for (int it = 0; it < 6; it++) {
            if (bm_gpu_wavelet_dwt_2d_f32(a->ctx, &d2, (__bridge void *)bi,
                                          (__bridge void *)bo, NULL, NULL) != BM_OK ||
                bm_gpu_wavelet_idwt_2d_f32(a->ctx, &d2, (__bridge void *)bo,
                                           (__bridge void *)br, NULL, NULL) != BM_OK ||
                rel_l2_f32_f32((const float *)br.contents, p, tot) > 1e-5) {
                a->bad = 1;
                return NULL;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_wavelet_dwt_2d_f32_encode(
                    a->ctx, (__bridge void *)cb, &d2, (__bridge void *)bi, 0u,
                    (__bridge void *)bo, 0u, NULL, 0u, NULL) != BM_OK) {
                a->bad = 1;
                return NULL;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                a->bad = 1;
                return NULL;
            }
        }
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256];
    bm_gpu_wavelet *shared_ctx = NULL;
    CHECK_EQ_ST(bm_gpu_wavelet_create((__bridge void *)dev, (__bridge void *)q,
                                      BM_WAVELET_HETERO, &shared_ctx, msg,
                                      sizeof msg),
                BM_OK, "create shared HETERO TSan ctx");
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].ctx = shared_ctx;
        args[i].dev = dev;
        args[i].q = q;
        args[i].tid = i;
        args[i].bad = 0;
        pthread_create(&th[i], NULL, gpu_tsan_fn, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].bad == 0, "4-caller shared-handle GPU/HETERO/_encode TSan");
    }
    bm_gpu_wavelet_free(shared_ctx);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "SKIP: no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            test_hw_gpu_parity(dev, q);
            test_hw_private_buffer_matrix(dev, q);
            test_hw_hetero_extreme_splits(dev, q);
            test_hw_single_cb_encode_canaries_and_errors(dev, q);
            test_hw_tsan_stress(dev, q);
            printf("test_wavelet hw: %s (fails=%d)\n",
                   g_fails == 0 ? "PASS" : "FAIL", g_fails);
            return g_fails == 0 ? 0 : 1;
        }
        test_validators_and_overlaps();
        test_cpu_1d_2d_3d_parity_and_invariants();
        test_cpu_denoise_and_cs_mri();
        test_cpu_tsan_stress();
        printf("test_wavelet cpu: %s (fails=%d)\n",
               g_fails == 0 ? "PASS" : "FAIL", g_fails);
        return g_fails == 0 ? 0 : 1;
    }
}
