// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/comm.h>

static int g_fails = 0;

#define CHECK(cond, ...)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: ", __FILE__, __LINE__);               \
            fprintf(stderr, __VA_ARGS__);                                      \
            fprintf(stderr, "\n");                                             \
            g_fails++;                                                         \
            return 1;                                                          \
        }                                                                      \
    } while (0)

#define RUN(fn)                                                                \
    do {                                                                       \
        if (fn() != 0) return 1;                                               \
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

static inline float rng_sym(uint64_t *s, float amp)
{
    return (float)((2.0 * rng_u01(s) - 1.0) * (double)amp);
}

static inline double rng_gauss(uint64_t *s)
{
    double u1 = rng_u01(s);
    if (u1 < 1e-12) u1 = 1e-12;
    const double u2 = rng_u01(s);
    return sqrt(-2.0 * log(u1)) * cos(6.28318530717958647692 * u2);
}

static double rel_l2_f32_f64(const float *got, const double *ref, size_t n)
{
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(got[i]) || !isfinite(ref[i])) return INFINITY;
        const double d = (double)got[i] - ref[i];
        e2 += d * d;
        r2 += ref[i] * ref[i];
    }
    return sqrt(e2) / (sqrt(r2) + 1e-12);
}

static double rel_l2_f32_f32(const float *a, const float *b, size_t n)
{
    double e2 = 0.0, r2 = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        const double d = (double)a[i] - (double)b[i];
        e2 += d * d;
        r2 += (double)b[i] * (double)b[i];
    }
    return sqrt(e2) / (sqrt(r2) + 1e-12);
}

static inline uint8_t get_bit(const uint8_t *buf, uint32_t i)
{
    return (uint8_t)((buf[i >> 3u] >> (i & 7u)) & 1u);
}

static inline void set_bit(uint8_t *buf, uint32_t i, uint8_t v)
{
    if (v != 0u) buf[i >> 3u] |= (uint8_t)(1u << (i & 7u));
    else buf[i >> 3u] &= (uint8_t)~(1u << (i & 7u));
}

// ---------------------------------------------------------------------------
// Pure-Double Reference Implementations (All 5 Pillars)
// ---------------------------------------------------------------------------

static void ref_dft_f64(const double *xr, const double *xi, double *yr,
                        double *yi, uint32_t n)
{
    const double inv_s = 1.0 / sqrt((double)n);
    const double step = -6.28318530717958647692 / (double)n;
    for (uint32_t k = 0u; k < n; k++) {
        double sr = 0.0, si = 0.0;
        for (uint32_t m = 0u; m < n; m++) {
            const double ang = step * (double)((k * m) % n);
            const double c = cos(ang), s = sin(ang);
            sr += xr[m] * c - xi[m] * s;
            si += xr[m] * s + xi[m] * c;
        }
        yr[k] = sr * inv_s;
        yi[k] = si * inv_s;
    }
}

static void ref_ofdm_rx_f64(const float *rx_time, const float *pilot_ref,
                            double *eq_out, double *h_out,
                            const bm_comm_ofdm_params *p)
{
    const uint32_t total = p->n_symbols * p->n_antennas;
    const uint32_t n = p->n_fft;
    const uint32_t cp = p->cp_len;
    const int raw = (p->flags & BM_COMM_FLAG_OFDM_RAW_FFT) != 0u;
    const int per_sym = (p->flags & BM_COMM_FLAG_PER_SYMBOL_PILOT) != 0u;
    const uint32_t np =
        raw ? 0u
            : bm_comm_ofdm_pilot_count(n, p->pilot_spacing, p->pilot_offset);

    double *xr = (double *)malloc(n * sizeof(double));
    double *xi = (double *)malloc(n * sizeof(double));
    double *yr = (double *)malloc(n * sizeof(double));
    double *yi = (double *)malloc(n * sizeof(double));
    double *hpr = (double *)malloc((np > 0u ? np : 1u) * sizeof(double));
    double *hpi = (double *)malloc((np > 0u ? np : 1u) * sizeof(double));

    for (uint32_t s = 0u; s < total; s++) {
        const float *in = rx_time + (size_t)s * (n + cp) * 2u + (size_t)cp * 2u;
        for (uint32_t i = 0u; i < n; i++) {
            xr[i] = (double)in[2u * i];
            xi[i] = (double)in[2u * i + 1u];
        }
        ref_dft_f64(xr, xi, yr, yi, n);
        double *eq = eq_out + (size_t)s * n * 2u;
        if (raw) {
            for (uint32_t k = 0u; k < n; k++) {
                eq[2u * k] = yr[k];
                eq[2u * k + 1u] = yi[k];
            }
            continue;
        }
        const float *pr = pilot_ref + (per_sym ? (size_t)s * np * 2u : 0u);
        for (uint32_t pi = 0u; pi < np; pi++) {
            const uint32_t k = p->pilot_offset + pi * p->pilot_spacing;
            const double px = (double)pr[2u * pi], py = (double)pr[2u * pi + 1u];
            const double pw = px * px + py * py;
            hpr[pi] = (yr[k] * px + yi[k] * py) / pw;
            hpi[pi] = (yi[k] * px - yr[k] * py) / pw;
        }
        const uint32_t kw =
            np < BM_COMM_OFDM_WIENER_TAPS ? np : BM_COMM_OFDM_WIENER_TAPS;
        const double bw = p->corr_bw > 0.0f ? (double)p->corr_bw
                                            : 1.5 * (double)p->pilot_spacing;
        const double inv2b = 0.5 / (bw * bw);
        const double reg = p->noise_var > 1e-7f ? (double)p->noise_var : 1e-7;
        const uint32_t k_last = p->pilot_offset + (np - 1u) * p->pilot_spacing;

        for (uint32_t k = 0u; k < n; k++) {
            double hr = 0.0, hi = 0.0;
            if (p->interp == BM_COMM_INTERP_LINEAR) {
                if (k <= p->pilot_offset || np == 1u) {
                    hr = hpr[0];
                    hi = hpi[0];
                } else if (k >= k_last) {
                    hr = hpr[np - 1u];
                    hi = hpi[np - 1u];
                } else {
                    const uint32_t pi = (k - p->pilot_offset) / p->pilot_spacing;
                    const double t =
                        (double)(k - (p->pilot_offset + pi * p->pilot_spacing)) /
                        (double)p->pilot_spacing;
                    hr = hpr[pi] + t * (hpr[pi + 1u] - hpr[pi]);
                    hi = hpi[pi] + t * (hpi[pi + 1u] - hpi[pi]);
                }
            } else {
                uint32_t p_near = 0u;
                if (k > p->pilot_offset) {
                    p_near = (k - p->pilot_offset) / p->pilot_spacing;
                    if (p_near >= np) p_near = np - 1u;
                }
                int p0 = (int)p_near - (int)(kw / 2u - 1u);
                if (p0 < 0) p0 = 0;
                if ((uint32_t)p0 + kw > np) p0 = (int)(np - kw);
                double L[8][8], r[8];
                for (uint32_t i = 0u; i < kw; i++) {
                    const double ki =
                        (double)(p->pilot_offset + ((uint32_t)p0 + i) * p->pilot_spacing);
                    const double dk = (double)k - ki;
                    r[i] = exp(-dk * dk * inv2b);
                    for (uint32_t j = 0u; j <= i; j++) {
                        const double kj =
                            (double)(p->pilot_offset + ((uint32_t)p0 + j) * p->pilot_spacing);
                        double v = exp(-(ki - kj) * (ki - kj) * inv2b);
                        if (i == j) v += reg;
                        for (uint32_t t = 0u; t < j; t++) v -= L[i][t] * L[j][t];
                        L[i][j] = (i == j) ? sqrt(v) : (v / L[j][j]);
                    }
                }
                for (uint32_t i = 0u; i < kw; i++) {
                    double ss = r[i];
                    for (uint32_t t = 0u; t < i; t++) ss -= L[i][t] * r[t];
                    r[i] = ss / L[i][i];
                }
                for (int i = (int)kw - 1; i >= 0; i--) {
                    double ss = r[i];
                    for (uint32_t t = (uint32_t)i + 1u; t < kw; t++) ss -= L[t][i] * r[t];
                    r[i] = ss / L[i][i];
                }
                for (uint32_t i = 0u; i < kw; i++) {
                    hr += r[i] * hpr[(uint32_t)p0 + i];
                    hi += r[i] * hpi[(uint32_t)p0 + i];
                }
            }
            if (h_out != NULL) {
                h_out[(size_t)s * n * 2u + 2u * k] = hr;
                h_out[(size_t)s * n * 2u + 2u * k + 1u] = hi;
            }
            const double den = hr * hr + hi * hi + (double)p->noise_var;
            eq[2u * k] = (hr * yr[k] + hi * yi[k]) / den;
            eq[2u * k + 1u] = (hr * yi[k] - hi * yr[k]) / den;
        }
    }
    free(xr);
    free(xi);
    free(yr);
    free(yi);
    free(hpr);
    free(hpi);
}

// Brute-force 2^M-point 2D constellation exact Log-MAP / Max-Log-MAP in double!
static void ref_qam_2d_bruteforce_f64(const float *rx_syms, const float *n0_vec,
                                      double *llr_out,
                                      const bm_comm_qam_params *p)
{
    const uint32_t M = p->bits_per_sym;
    const uint32_t mh = M >> 1u;
    const uint32_t K = 1u << mh;
    const uint32_t C = 1u << M;
    const double sc = sqrt(3.0 / (2.0 * (double)(K * K - 1u)));

    double sr[1024], si[1024];
    for (uint32_t c = 0u; c < C; c++) {
        uint32_t gi = 0u, gq = 0u;
        for (uint32_t j = 0u; j < mh; j++) {
            gi = (gi << 1u) | ((c >> (M - 1u - 2u * j)) & 1u);
            gq = (gq << 1u) | ((c >> (M - 1u - (2u * j + 1u))) & 1u);
        }
        uint32_t bi = gi ^ (gi >> 1u);
        bi ^= bi >> 2u;
        bi ^= bi >> 4u;
        uint32_t bq = gq ^ (gq >> 1u);
        bq ^= bq >> 2u;
        bq ^= bq >> 4u;
        sr[c] = (double)((int)(K - 1u) - 2 * (int)bi) * sc;
        si[c] = (double)((int)(K - 1u) - 2 * (int)bq) * sc;
    }

    for (uint32_t s = 0u; s < p->n_syms; s++) {
        const double yr = (double)rx_syms[2u * s];
        const double yi = (double)rx_syms[2u * s + 1u];
        const double n0 = n0_vec != NULL ? (double)n0_vec[s] : (double)p->noise_var;
        double d[1024];
        for (uint32_t c = 0u; c < C; c++) {
            const double dr = yr - sr[c], di = yi - si[c];
            d[c] = -(dr * dr + di * di) / n0;
        }
        for (uint32_t b = 0u; b < M; b++) {
            const uint32_t shift = M - 1u - b;
            double m0 = -INFINITY, m1 = -INFINITY;
            for (uint32_t c = 0u; c < C; c++) {
                if (((c >> shift) & 1u) == 0u) {
                    if (d[c] > m0) m0 = d[c];
                } else {
                    if (d[c] > m1) m1 = d[c];
                }
            }
            if (p->mode == BM_COMM_QAM_MAX_LOG_MAP) {
                llr_out[(size_t)s * M + b] = m0 - m1;
            } else {
                double s0 = 0.0, s1 = 0.0;
                for (uint32_t c = 0u; c < C; c++) {
                    if (((c >> shift) & 1u) == 0u) s0 += exp(d[c] - m0);
                    else s1 += exp(d[c] - m1);
                }
                llr_out[(size_t)s * M + b] = (m0 + log(s0)) - (m1 + log(s1));
            }
        }
    }
}

static void ref_mimo_f64(const float *H, const float *y, const float *nv_vec,
                         double *x_out, double *sinr_out,
                         const bm_comm_mimo_params *p)
{
    const uint32_t nr = p->n_rx, nt = p->n_tx;
    const uint32_t nsym = p->n_sym == 0u ? 1u : p->n_sym;
    const int unb = (p->flags & BM_COMM_FLAG_MIMO_UNBIASED) != 0u;

    for (uint32_t sc = 0u; sc < p->n_sc; sc++) {
        const double nv =
            nv_vec != NULL ? (double)nv_vec[sc] : (double)p->noise_var;
        const float *Hs = H + (size_t)sc * nr * nt * 2u;
        const float *ys = y + (size_t)sc * nsym * nr * 2u;
        double *xs = x_out + (size_t)sc * nsym * nt * 2u;
        double *ss = sinr_out != NULL ? (sinr_out + (size_t)sc * nt) : NULL;

        if (p->method == BM_COMM_MIMO_MMSE) {
            double Lr[16 * 16], Li[16 * 16];
            for (uint32_t i = 0u; i < nt; i++) {
                for (uint32_t j = 0u; j <= i; j++) {
                    double sr = (i == j) ? nv : 0.0, si = 0.0;
                    for (uint32_t r = 0u; r < nr; r++) {
                        const double air = Hs[2u * (r * nt + i)],
                                     aii = Hs[2u * (r * nt + i) + 1u];
                        const double ajr = Hs[2u * (r * nt + j)],
                                     aji = Hs[2u * (r * nt + j) + 1u];
                        sr += air * ajr + aii * aji;
                        si += air * aji - aii * ajr;
                    }
                    for (uint32_t k = 0u; k < j; k++) {
                        const double lr = Lr[i * nt + k], li = Li[i * nt + k];
                        const double kr = Lr[j * nt + k], ki = Li[j * nt + k];
                        sr -= lr * kr + li * ki;
                        si -= li * kr - lr * ki;
                    }
                    if (i == j) {
                        Lr[i * nt + i] = sqrt(sr);
                        Li[i * nt + i] = 0.0;
                    } else {
                        Lr[i * nt + j] = sr / Lr[j * nt + j];
                        Li[i * nt + j] = si / Lr[j * nt + j];
                    }
                }
            }
            double mu[16];
            for (uint32_t c = 0u; c < nt; c++) {
                double vr[16], vi[16], wcc = 0.0;
                for (uint32_t i = c; i < nt; i++) {
                    double sr = (i == c) ? 1.0 : 0.0, si = 0.0;
                    for (uint32_t k = c; k < i; k++) {
                        sr -= Lr[i * nt + k] * vr[k] - Li[i * nt + k] * vi[k];
                        si -= Lr[i * nt + k] * vi[k] + Li[i * nt + k] * vr[k];
                    }
                    vr[i] = sr / Lr[i * nt + i];
                    vi[i] = si / Lr[i * nt + i];
                    wcc += vr[i] * vr[i] + vi[i] * vi[i];
                }
                if (nv > 0.0) {
                    const double s2w = nv * wcc;
                    mu[c] = (1.0 - s2w > 0.0) ? (1.0 - s2w) : 0.0;
                    if (ss != NULL) ss[c] = mu[c] / (s2w > 1e-30 ? s2w : 1e-30);
                } else {
                    mu[c] = 1.0;
                    if (ss != NULL) ss[c] = 1.0 / (wcc > 1e-30 ? wcc : 1e-30);
                }
            }
            for (uint32_t m = 0u; m < nsym; m++) {
                const float *ym = ys + (size_t)m * nr * 2u;
                double zr[16], zi[16];
                for (uint32_t i = 0u; i < nt; i++) {
                    double sr = 0.0, si = 0.0;
                    for (uint32_t r = 0u; r < nr; r++) {
                        const double hr = Hs[2u * (r * nt + i)],
                                     hi = Hs[2u * (r * nt + i) + 1u];
                        const double yr = ym[2u * r], yi = ym[2u * r + 1u];
                        sr += hr * yr + hi * yi;
                        si += hr * yi - hi * yr;
                    }
                    for (uint32_t k = 0u; k < i; k++) {
                        sr -= Lr[i * nt + k] * zr[k] - Li[i * nt + k] * zi[k];
                        si -= Lr[i * nt + k] * zi[k] + Li[i * nt + k] * zr[k];
                    }
                    zr[i] = sr / Lr[i * nt + i];
                    zi[i] = si / Lr[i * nt + i];
                }
                double *xm = xs + (size_t)m * nt * 2u;
                for (int i = (int)nt - 1; i >= 0; i--) {
                    double sr = zr[i], si = zi[i];
                    for (uint32_t k = (uint32_t)i + 1u; k < nt; k++) {
                        const double lr = Lr[k * nt + (uint32_t)i],
                                     li = Li[k * nt + (uint32_t)i];
                        sr -= lr * zr[k] + li * zi[k];
                        si -= lr * zi[k] - li * zr[k];
                    }
                    zr[i] = sr / Lr[(uint32_t)i * nt + (uint32_t)i];
                    zi[i] = si / Lr[(uint32_t)i * nt + (uint32_t)i];
                    xm[2u * (uint32_t)i] = unb ? (zr[i] / mu[i]) : zr[i];
                    xm[2u * (uint32_t)i + 1u] = unb ? (zi[i] / mu[i]) : zi[i];
                }
            }
        } else {
            const uint32_t m_aug = nv > 0.0 ? (nr + nt) : nr;
            const double sig = nv > 0.0 ? sqrt(nv) : 0.0;
            double Ar[32 * 16], Ai[32 * 16];
            for (uint32_t r = 0u; r < nr; r++) {
                for (uint32_t c = 0u; c < nt; c++) {
                    Ar[r * nt + c] = Hs[2u * (r * nt + c)];
                    Ai[r * nt + c] = Hs[2u * (r * nt + c) + 1u];
                }
            }
            if (nv > 0.0) {
                for (uint32_t r = 0u; r < nt; r++) {
                    for (uint32_t c = 0u; c < nt; c++) {
                        Ar[(nr + r) * nt + c] = (r == c) ? sig : 0.0;
                        Ai[(nr + r) * nt + c] = 0.0;
                    }
                }
            }
            double vr[16][32], vi[16][32], ba[16], phr[16], phi[16];
            for (uint32_t k = 0u; k < nt; k++) {
                double n2 = 0.0;
                for (uint32_t r = k; r < m_aug; r++) {
                    n2 += Ar[r * nt + k] * Ar[r * nt + k] +
                          Ai[r * nt + k] * Ai[r * nt + k];
                }
                const double al = sqrt(n2);
                const double a0 = hypot(Ar[k * nt + k], Ai[k * nt + k]);
                const double pr = a0 > 0.0 ? Ar[k * nt + k] / a0 : 1.0;
                const double pi = a0 > 0.0 ? Ai[k * nt + k] / a0 : 0.0;
                phr[k] = -pr;
                phi[k] = pi;
                double vn2 = 0.0;
                for (uint32_t r = k; r < m_aug; r++) {
                    double cr = Ar[r * nt + k], ci = Ai[r * nt + k];
                    if (r == k) {
                        cr += al * pr;
                        ci += al * pi;
                    }
                    vr[k][r] = cr;
                    vi[k][r] = ci;
                    vn2 += cr * cr + ci * ci;
                }
                ba[k] = 2.0 / vn2;
                Ar[k * nt + k] = al;
                Ai[k * nt + k] = 0.0;
                for (uint32_t r = k + 1u; r < m_aug; r++) {
                    Ar[r * nt + k] = 0.0;
                    Ai[r * nt + k] = 0.0;
                }
                for (uint32_t j = k + 1u; j < nt; j++) {
                    double dr = 0.0, di = 0.0;
                    for (uint32_t r = k; r < m_aug; r++) {
                        dr += vr[k][r] * Ar[r * nt + j] +
                              vi[k][r] * Ai[r * nt + j];
                        di += vr[k][r] * Ai[r * nt + j] -
                              vi[k][r] * Ar[r * nt + j];
                    }
                    dr *= ba[k];
                    di *= ba[k];
                    for (uint32_t r = k; r < m_aug; r++) {
                        Ar[r * nt + j] -= vr[k][r] * dr - vi[k][r] * di;
                        Ai[r * nt + j] -= vr[k][r] * di + vi[k][r] * dr;
                    }
                    const double rr =
                        phr[k] * Ar[k * nt + j] - phi[k] * Ai[k * nt + j];
                    const double ri =
                        phr[k] * Ai[k * nt + j] + phi[k] * Ar[k * nt + j];
                    Ar[k * nt + j] = rr;
                    Ai[k * nt + j] = ri;
                }
            }
            if (ss != NULL) {
                for (uint32_t k = 0u; k < nt; k++) {
                    const double r2 = Ar[k * nt + k] * Ar[k * nt + k];
                    ss[k] = nv > 0.0 ? ((r2 > nv ? r2 - nv : 0.0) / nv) : r2;
                }
            }
            const uint32_t qm = p->sic_qam_bits >> 1u;
            const uint32_t qk = 1u << qm;
            const double qsc =
                p->sic_qam_bits > 0u
                    ? sqrt(3.0 / (2.0 * (double)(qk * qk - 1u)))
                    : 0.0;
            for (uint32_t m = 0u; m < nsym; m++) {
                const float *ym = ys + (size_t)m * nr * 2u;
                double br[32], bi[32];
                for (uint32_t r = 0u; r < nr; r++) {
                    br[r] = ym[2u * r];
                    bi[r] = ym[2u * r + 1u];
                }
                for (uint32_t r = nr; r < m_aug; r++) {
                    br[r] = 0.0;
                    bi[r] = 0.0;
                }
                for (uint32_t k = 0u; k < nt; k++) {
                    double dr = 0.0, di = 0.0;
                    for (uint32_t r = k; r < m_aug; r++) {
                        dr += vr[k][r] * br[r] + vi[k][r] * bi[r];
                        di += vr[k][r] * bi[r] - vi[k][r] * br[r];
                    }
                    dr *= ba[k];
                    di *= ba[k];
                    for (uint32_t r = k; r < m_aug; r++) {
                        br[r] -= vr[k][r] * dr - vi[k][r] * di;
                        bi[r] -= vr[k][r] * di + vi[k][r] * dr;
                    }
                    const double rr = phr[k] * br[k] - phi[k] * bi[k];
                    const double ri = phr[k] * bi[k] + phi[k] * br[k];
                    br[k] = rr;
                    bi[k] = ri;
                }
                double xcr[16], xci[16];
                double *xm = xs + (size_t)m * nt * 2u;
                for (int k = (int)nt - 1; k >= 0; k--) {
                    double sr = br[k], si = bi[k];
                    for (uint32_t j = (uint32_t)k + 1u; j < nt; j++) {
                        sr -= Ar[(uint32_t)k * nt + j] * xcr[j] -
                              Ai[(uint32_t)k * nt + j] * xci[j];
                        si -= Ar[(uint32_t)k * nt + j] * xci[j] +
                              Ai[(uint32_t)k * nt + j] * xcr[j];
                    }
                    const double xhr = sr / Ar[(uint32_t)k * nt + (uint32_t)k];
                    const double xhi = si / Ar[(uint32_t)k * nt + (uint32_t)k];
                    xm[2u * (uint32_t)k] = xhr;
                    xm[2u * (uint32_t)k + 1u] = xhi;
                    if (p->sic_qam_bits > 0u) {
                        double fi = floor(0.5 * (double)(qk - 1u) - xhr / (2.0 * qsc) + 0.5);
                        if (fi < 0.0) fi = 0.0;
                        if (fi > (double)(qk - 1u)) fi = (double)(qk - 1u);
                        xcr[k] = ((double)(qk - 1u) - 2.0 * fi) * qsc;
                        double fq = floor(0.5 * (double)(qk - 1u) - xhi / (2.0 * qsc) + 0.5);
                        if (fq < 0.0) fq = 0.0;
                        if (fq > (double)(qk - 1u)) fq = (double)(qk - 1u);
                        xci[k] = ((double)(qk - 1u) - 2.0 * fq) * qsc;
                    } else {
                        xcr[k] = xhr;
                        xci[k] = xhi;
                    }
                }
            }
        }
    }
}

static void ref_ldpc_f64(const bm_comm_ldpc_graph *g, const float *llr_in,
                         double *llr_out, uint8_t *bits_out,
                         uint32_t *iters_out, uint8_t *conv_out,
                         const bm_comm_ldpc_params *p)
{
    const uint32_t mb = g->n_bg_rows, nb = g->n_bg_cols, z = g->lifting_z;
    const uint32_t n_code = nb * z;
    const size_t n_bytes = ((size_t)n_code + 7u) >> 3u;
    const double alpha = p->alpha > 0.0f ? (double)p->alpha : 0.75;
    const double beta = (double)p->beta;
    const double clip = p->llr_clip > 0.0f ? (double)p->llr_clip : 64.0;
    const int oms = (p->method == BM_COMM_LDPC_OMS);
    const int early = (p->flags & BM_COMM_FLAG_LDPC_EARLY_EXIT) != 0u;

    double *post = (double *)malloc(n_code * sizeof(double));
    double *c2v = (double *)malloc((size_t)g->n_edges * z * sizeof(double));
    double *qtmp = (double *)malloc((size_t)g->max_row_deg * sizeof(double));

    for (uint32_t b = 0u; b < p->batch; b++) {
        const float *lin = llr_in + (size_t)b * n_code;
        for (uint32_t i = 0u; i < n_code; i++) post[i] = (double)lin[i];
        uint32_t it_done = 0u;
        uint8_t conv = 0u;

        int syn0 = 1;
        for (uint32_t r = 0u; r < mb && syn0; r++) {
            for (uint32_t i = 0u; i < z && syn0; i++) {
                uint32_t acc = 0u;
                for (uint32_t e = g->row_ptr[r]; e < g->row_ptr[r + 1u]; e++) {
                    uint32_t v = (i + g->row_shift[e]) % z;
                    acc ^= (post[g->row_col[e] * z + v] < 0.0) ? 1u : 0u;
                }
                if (acc != 0u) syn0 = 0;
            }
        }
        if (early && syn0) {
            conv = 1u;
            it_done = 0u;
        } else {
            memset(c2v, 0, (size_t)g->n_edges * z * sizeof(double));
            for (uint32_t it = 1u; it <= p->max_iters; it++) {
                for (uint32_t r = 0u; r < mb; r++) {
                    const uint32_t es = g->row_ptr[r], ee = g->row_ptr[r + 1u];
                    const uint32_t deg = ee - es;
                    for (uint32_t i = 0u; i < z; i++) {
                        double m1 = INFINITY, m2 = INFINITY;
                        uint32_t a1 = 0u, ts = 0u;
                        for (uint32_t d = 0u; d < deg; d++) {
                            const uint32_t e = es + d;
                            const uint32_t v = (i + g->row_shift[e]) % z;
                            double q =
                                post[g->row_col[e] * z + v] - c2v[(size_t)e * z + i];
                            if (q > clip) q = clip;
                            if (q < -clip) q = -clip;
                            qtmp[d] = q;
                            ts ^= (q < 0.0) ? 1u : 0u;
                            const double mg = fabs(q);
                            if (mg < m1) {
                                m2 = m1;
                                m1 = mg;
                                a1 = d;
                            } else if (mg < m2) {
                                m2 = mg;
                            }
                        }
                        const double sm1 =
                            oms ? (m1 > beta ? m1 - beta : 0.0) : alpha * m1;
                        const double sm2 =
                            oms ? (m2 > beta ? m2 - beta : 0.0) : alpha * m2;
                        for (uint32_t d = 0u; d < deg; d++) {
                            const uint32_t e = es + d;
                            const uint32_t sg = ts ^ ((qtmp[d] < 0.0) ? 1u : 0u);
                            const double mg = (d == a1) ? sm2 : sm1;
                            c2v[(size_t)e * z + i] = sg ? -mg : mg;
                        }
                    }
                }
                for (uint32_t c = 0u; c < nb; c++) {
                    for (uint32_t v = 0u; v < z; v++) {
                        double acc = (double)lin[c * z + v];
                        for (uint32_t k = g->col_ptr[c]; k < g->col_ptr[c + 1u];
                             k++) {
                            const uint32_t e = g->col_edge[k];
                            const uint32_t zi =
                                (v + z - g->row_shift[e]) % z;
                            acc += c2v[(size_t)e * z + zi];
                        }
                        post[c * z + v] = acc;
                    }
                }
                it_done = it;
                if (early || it == p->max_iters) {
                    int ok = 1;
                    for (uint32_t r = 0u; r < mb && ok; r++) {
                        for (uint32_t i = 0u; i < z && ok; i++) {
                            uint32_t acc = 0u;
                            for (uint32_t e = g->row_ptr[r];
                                 e < g->row_ptr[r + 1u]; e++) {
                                uint32_t v = (i + g->row_shift[e]) % z;
                                acc ^= (post[g->row_col[e] * z + v] < 0.0) ? 1u : 0u;
                            }
                            if (acc != 0u) ok = 0;
                        }
                    }
                    if (ok) {
                        conv = 1u;
                        if (early) break;
                    }
                }
            }
        }
        for (uint32_t i = 0u; i < n_code; i++) {
            llr_out[(size_t)b * n_code + i] = post[i];
        }
        uint8_t *bo = bits_out + (size_t)b * n_bytes;
        memset(bo, 0, n_bytes);
        for (uint32_t i = 0u; i < n_code; i++) {
            if (post[i] < 0.0) set_bit(bo, i, 1u);
        }
        iters_out[b] = it_done;
        conv_out[b] = conv;
    }
    free(post);
    free(c2v);
    free(qtmp);
}

// Pure-double leaf-by-leaf Polar SCL reference (NO Rate-0/Rep shortcuts!) to
// mathematically prove exact equivalence of our Rate-0/Rep fast nodes!
typedef struct ref_polar_ws {
    double a[8][2048];
    uint8_t b[8][2048];
    uint8_t u[8][1024];
    double at[8][2048];
    uint8_t bt[8][2048];
    uint8_t ut[8][1024];
    double pm[8];
    uint32_t al, max_l, n;
    int exact_f;
    const uint8_t *fz;
} ref_polar_ws;

static double ref_pf(double x, double y, int exact_f)
{
    const double m = fabs(x) < fabs(y) ? fabs(x) : fabs(y);
    const double s = ((x < 0.0) ^ (y < 0.0)) ? -1.0 : 1.0;
    if (!exact_f) return s * m;
    return s * m + log1p(exp(-fabs(x + y))) - log1p(exp(-fabs(x - y)));
}

static double ref_pen(double l, uint8_t bit, int exact_f)
{
    const double x = bit ? -l : l;
    if (!exact_f) return x < 0.0 ? -x : 0.0;
    return (x < 0.0 ? -x : 0.0) + log1p(exp(-fabs(x)));
}

static void ref_polar_rec(ref_polar_ws *w, uint32_t stg, uint32_t base)
{
    const uint32_t sz = 1u << stg;
    if (stg == 0u) {
        if (w->fz[base] != 0u) {
            for (uint32_t l = 0u; l < w->al; l++) {
                w->pm[l] += ref_pen(w->a[l][1u], 0u, w->exact_f);
                w->u[l][base] = 0u;
                w->b[l][1u] = 0u;
            }
        } else if (w->al < w->max_l) {
            for (uint32_t l = 0u; l < w->al; l++) {
                const uint32_t dl = l + w->al;
                memcpy(w->a[dl], w->a[l], 2u * w->n * sizeof(double));
                memcpy(w->b[dl], w->b[l], 2u * w->n);
                memcpy(w->u[dl], w->u[l], w->n);
                const double lv = w->a[l][1u];
                w->pm[dl] = w->pm[l] + ref_pen(lv, 1u, w->exact_f);
                w->pm[l] = w->pm[l] + ref_pen(lv, 0u, w->exact_f);
                w->u[l][base] = 0u;
                w->u[dl][base] = 1u;
                w->b[l][1u] = 0u;
                w->b[dl][1u] = 1u;
            }
            w->al *= 2u;
        } else {
            double cpm[16];
            uint32_t ord[16];
            for (uint32_t l = 0u; l < w->max_l; l++) {
                cpm[2u * l] = w->pm[l] + ref_pen(w->a[l][1u], 0u, w->exact_f);
                cpm[2u * l + 1u] =
                    w->pm[l] + ref_pen(w->a[l][1u], 1u, w->exact_f);
                ord[2u * l] = 2u * l;
                ord[2u * l + 1u] = 2u * l + 1u;
            }
            for (uint32_t i = 0u; i < w->max_l; i++) {
                uint32_t best = i;
                for (uint32_t j = i + 1u; j < 2u * w->max_l; j++) {
                    if (cpm[ord[j]] < cpm[ord[best]] ||
                        (cpm[ord[j]] == cpm[ord[best]] && ord[j] < ord[best])) {
                        best = j;
                    }
                }
                const uint32_t t = ord[i];
                ord[i] = ord[best];
                ord[best] = t;
            }
            for (uint32_t nl = 0u; nl < w->max_l; nl++) {
                const uint32_t par = ord[nl] >> 1u;
                const uint8_t bit = (uint8_t)(ord[nl] & 1u);
                memcpy(w->at[nl], w->a[par], 2u * w->n * sizeof(double));
                memcpy(w->bt[nl], w->b[par], 2u * w->n);
                memcpy(w->ut[nl], w->u[par], w->n);
                w->ut[nl][base] = bit;
                w->bt[nl][1u] = bit;
                w->pm[nl] = cpm[ord[nl]];
            }
            for (uint32_t nl = 0u; nl < w->max_l; nl++) {
                memcpy(w->a[nl], w->at[nl], 2u * w->n * sizeof(double));
                memcpy(w->b[nl], w->bt[nl], 2u * w->n);
                memcpy(w->u[nl], w->ut[nl], w->n);
            }
        }
        return;
    }
    const uint32_t half = sz >> 1u;
    for (uint32_t l = 0u; l < w->al; l++) {
        for (uint32_t j = 0u; j < half; j++) {
            w->a[l][half + j] =
                ref_pf(w->a[l][sz + j], w->a[l][sz + half + j], w->exact_f);
        }
    }
    ref_polar_rec(w, stg - 1u, base);
    for (uint32_t l = 0u; l < w->al; l++) {
        memcpy(w->b[l] + sz, w->b[l] + half, half);
        for (uint32_t j = 0u; j < half; j++) {
            const double x = w->a[l][sz + j], y = w->a[l][sz + half + j];
            w->a[l][half + j] = (w->b[l][sz + j] ? -x : x) + y;
        }
    }
    ref_polar_rec(w, stg - 1u, base + half);
    for (uint32_t l = 0u; l < w->al; l++) {
        for (uint32_t j = 0u; j < half; j++) {
            w->b[l][sz + j] ^= w->b[l][half + j];
            w->b[l][sz + half + j] = w->b[l][half + j];
        }
    }
}

static void ref_polar_f64(const float *llr_in, const uint8_t *fz,
                          uint8_t *u_out, double *pm_out, uint8_t *crc_out,
                          const bm_comm_polar_params *p)
{
    uint32_t n_log = 0u;
    while ((1u << n_log) < p->n_bits) n_log++;
    uint32_t ipos[1024], kt = 0u;
    for (uint32_t i = 0u; i < p->n_bits; i++) {
        if (fz[i] == 0u) ipos[kt++] = i;
    }
    ref_polar_ws *w = (ref_polar_ws *)calloc(1u, sizeof(ref_polar_ws));
    w->max_l = p->list_size;
    w->n = p->n_bits;
    w->exact_f = (p->f_mode == BM_COMM_POLAR_EXACT_F);
    w->fz = fz;
    const size_t nb = (size_t)p->n_bits >> 3u;
    uint8_t mb[1024];

    for (uint32_t b = 0u; b < p->batch; b++) {
        for (uint32_t i = 0u; i < p->n_bits; i++) {
            w->a[0][p->n_bits + i] = (double)llr_in[(size_t)b * p->n_bits + i];
        }
        w->al = 1u;
        w->pm[0] = 0.0;
        memset(w->u[0], 0, p->n_bits);
        ref_polar_rec(w, n_log, 0u);
        uint32_t ord[8];
        for (uint32_t l = 0u; l < w->al; l++) ord[l] = l;
        for (uint32_t i = 0u; i < w->al; i++) {
            uint32_t best = i;
            for (uint32_t j = i + 1u; j < w->al; j++) {
                if (w->pm[ord[j]] < w->pm[ord[best]] ||
                    (w->pm[ord[j]] == w->pm[ord[best]] && ord[j] < ord[best])) {
                    best = j;
                }
            }
            uint32_t t = ord[i];
            ord[i] = ord[best];
            ord[best] = t;
        }
        uint32_t win = ord[0];
        uint8_t cok = (p->crc_kind == BM_COMM_CRC_NONE) ? 1u : 0u;
        if (p->crc_kind != BM_COMM_CRC_NONE) {
            for (uint32_t i = 0u; i < w->al; i++) {
                for (uint32_t k = 0u; k < kt; k++) mb[k] = w->u[ord[i]][ipos[k]];
                if (bm_comm_crc_check(mb, kt, p->crc_kind)) {
                    win = ord[i];
                    cok = 1u;
                    break;
                }
            }
        }
        uint8_t *uo = u_out + (size_t)b * nb;
        memset(uo, 0, nb);
        for (uint32_t i = 0u; i < p->n_bits; i++) {
            if (w->u[win][i] != 0u) set_bit(uo, i, 1u);
        }
        pm_out[b] = w->pm[win];
        crc_out[b] = cok;
    }
    free(w);
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static int test_validation(void)
{
    CHECK(bm_comm_ofdm_params_check(NULL) == BM_ERR_ARG, "ofdm null");
    bm_comm_ofdm_params op = {1u, 1u, 128u, 0u, 4u, 0u, BM_COMM_INTERP_LINEAR,
                              0.01f, 0.0f, 0u, 0u};
    CHECK(bm_comm_ofdm_params_check(&op) == BM_ERR_ARG, "ofdm n_fft<256");
    op.n_fft = 256u;
    op.cp_len = 256u;
    CHECK(bm_comm_ofdm_params_check(&op) == BM_ERR_ARG, "ofdm cp>=n_fft");
    op.cp_len = 16u;
    op.noise_var = -1.0f;
    CHECK(bm_comm_ofdm_params_check(&op) == BM_ERR_ARG, "ofdm neg noise");
    op.noise_var = NAN;
    CHECK(bm_comm_ofdm_params_check(&op) == BM_ERR_ARG, "ofdm nan noise");
    op.noise_var = 0.01f;
    op.flags = (1u << 10);
    CHECK(bm_comm_ofdm_params_check(&op) == BM_ERR_ARG, "ofdm bad flag");
    op.flags = 0u;
    op.interp = BM_COMM_INTERP_WIENER;
    op.corr_bw = 1e-30f;
    CHECK(bm_comm_ofdm_params_check(&op) == BM_ERR_RANGE, "ofdm tiny corr_bw");

    bm_comm_qam_params qp = {16u, 3u, BM_COMM_QAM_LOG_MAP, 0.1f, 0u, 0u};
    CHECK(bm_comm_qam_params_check(&qp) == BM_ERR_ARG, "qam bps=3");
    qp.bits_per_sym = 6u;
    qp.noise_var = 1e-40f;
    CHECK(bm_comm_qam_params_check(&qp) == BM_ERR_RANGE, "qam subnormal n0");
    qp.noise_var = 0.0f;
    float dummy_f[64] = {0};
    CHECK(bm_cpu_comm_qam_demap_f32(dummy_f, NULL, dummy_f + 32, &qp, NULL) ==
              BM_ERR_RANGE,
          "qam zero scalar n0");
    qp.noise_var = 0.1f;
    CHECK(bm_cpu_comm_qam_demap_f32(dummy_f, NULL, dummy_f, &qp, NULL) ==
              BM_ERR_ARG,
          "qam overlap");

    bm_comm_mimo_params mp = {4u, 2u, 4u, 1u, BM_COMM_MIMO_MMSE, 0u, 0.1f, 0u, 0u};
    CHECK(bm_comm_mimo_params_check(&mp) == BM_ERR_ARG, "mimo nr<nt");
    mp.n_rx = 4u;
    mp.sic_qam_bits = 4u;
    CHECK(bm_comm_mimo_params_check(&mp) == BM_ERR_ARG, "mimo mmse+sic");
    mp.method = BM_COMM_MIMO_QR_SIC;
    mp.flags = BM_COMM_FLAG_MIMO_UNBIASED;
    CHECK(bm_comm_mimo_params_check(&mp) == BM_ERR_ARG, "mimo qrsic+unbiased");

    bm_comm_ldpc_graph g;
    memset(&g, 0, sizeof g);
    CHECK(bm_comm_ldpc_make_nr_bg(3u, 8u, 16u, &g) == BM_ERR_ARG, "ldpc mb<4");
    uint32_t bad_rp[3] = {0u, 2u, 4u};
    uint32_t dup_col[4] = {0u, 0u, 1u, 2u};
    uint32_t bad_sh[4] = {0u, 0u, 0u, 0u};
    CHECK(bm_comm_ldpc_graph_build(2u, 4u, 8u, bad_rp, dup_col, bad_sh, &g) ==
              BM_ERR_RANGE,
          "ldpc dup col");
    CHECK(bm_comm_ldpc_make_nr_bg(6u, 12u, 16u, &g) == BM_OK, "ldpc valid");
    bm_comm_ldpc_params lp = {1u, 0u, BM_COMM_LDPC_NMS, 0.75f, 0.0f, 0.0f, 0u, 0u};
    CHECK(bm_comm_ldpc_params_check(&g, &lp) == BM_ERR_ARG, "ldpc iters=0");
    lp.max_iters = 5u;
    CHECK(bm_cpu_comm_ldpc_decode_f32(&g, dummy_f, NULL, NULL, NULL, NULL, &lp,
                                      NULL) == BM_ERR_ARG,
          "ldpc no outputs");
    bm_comm_ldpc_graph_free(&g);

    bm_comm_polar_params pp = {1u, 32u, 4u, BM_COMM_POLAR_MINSUM,
                               BM_COMM_CRC_NONE, 0u, 0u};
    CHECK(bm_comm_polar_params_check(&pp) == BM_ERR_ARG, "polar N=32");
    pp.n_bits = 64u;
    pp.list_size = 3u;
    CHECK(bm_comm_polar_params_check(&pp) == BM_ERR_ARG, "polar L=3");
    pp.list_size = 4u;
    pp.crc_kind = BM_COMM_CRC_24C;
    uint8_t fz[64], uout[8];
    CHECK(bm_comm_polar_make_frozen_mask(64u, 20u, fz) == BM_OK, "polar fz");
    CHECK(bm_cpu_comm_polar_decode_f32(dummy_f, fz, uout, NULL, NULL, &pp,
                                       NULL) == BM_ERR_ARG,
          "polar k<=24 crc24");
    return 0;
}

static int test_cpu_ofdm(void)
{
    uint64_t seed = 0x13301ull;
    const uint32_t ffts[5] = {256u, 512u, 1024u, 2048u, 4096u};
    for (int fi = 0; fi < 5; fi++) {
        const uint32_t n = ffts[fi];
        const uint32_t cp = n / 8u;
        const uint32_t B = 2u, A = 2u, tot = B * A;
        const uint32_t sp = 8u, off = 2u;
        const uint32_t np = bm_comm_ofdm_pilot_count(n, sp, off);

        float *freq = (float *)malloc((size_t)tot * n * 8u);
        float *tx = (float *)malloc((size_t)tot * (n + cp) * 8u);
        float *rx = (float *)malloc((size_t)tot * (n + cp) * 8u);
        float *pref = (float *)malloc((size_t)tot * np * 8u);
        float *eq = (float *)malloc((size_t)tot * n * 8u);
        float *hest = (float *)malloc((size_t)tot * n * 8u);
        double *eq_ref = (double *)malloc((size_t)tot * n * 16u);
        double *h_ref = (double *)malloc((size_t)tot * n * 16u);

        for (size_t i = 0u; i < (size_t)tot * n * 2u; i++) {
            freq[i] = rng_sym(&seed, 1.0f);
        }
        // Build noiseless TX->RX loopback with smooth complex channel H[k].
        float *h_true = (float *)malloc((size_t)n * 8u);
        for (uint32_t k = 0u; k < n; k++) {
            const double th = 0.25 * (double)k / (double)n;
            h_true[2u * k] = (float)(1.1 * cos(th) + 0.15);
            h_true[2u * k + 1u] = (float)(0.8 * sin(th) - 0.1);
        }
        // Populate known pilot symbols on pilot subcarriers.
        for (uint32_t s = 0u; s < tot; s++) {
            for (uint32_t pi = 0u; pi < np; pi++) {
                const uint32_t k = off + pi * sp;
                pref[(size_t)s * np * 2u + 2u * pi] =
                    freq[(size_t)s * n * 2u + 2u * k];
                pref[(size_t)s * np * 2u + 2u * pi + 1u] =
                    freq[(size_t)s * n * 2u + 2u * k + 1u];
                // Guarantee non-zero pilot energy.
                if (fabsf(pref[(size_t)s * np * 2u + 2u * pi]) < 0.2f) {
                    pref[(size_t)s * np * 2u + 2u * pi] = 0.75f;
                    freq[(size_t)s * n * 2u + 2u * k] = 0.75f;
                }
            }
        }
        // Constant H = 1 + 0.5j noiseless TX->RX exact EVM < 1e-5 test.
        float *freq_ch = (float *)malloc((size_t)tot * n * 8u);
        for (uint32_t s = 0u; s < tot; s++) {
            for (uint32_t k = 0u; k < n; k++) {
                const float xr = freq[(size_t)s * n * 2u + 2u * k];
                const float xi = freq[(size_t)s * n * 2u + 2u * k + 1u];
                freq_ch[(size_t)s * n * 2u + 2u * k] = 1.0f * xr - 0.5f * xi;
                freq_ch[(size_t)s * n * 2u + 2u * k + 1u] = 1.0f * xi + 0.5f * xr;
            }
        }
        bm_comm_ofdm_params p = {B, A, n, cp, sp, off, BM_COMM_INTERP_LINEAR,
                                 0.0f, 0.0f, 0u, BM_COMM_FLAG_PER_SYMBOL_PILOT};
        CHECK(bm_cpu_comm_ofdm_tx_f32(freq_ch, tx, &p) == BM_OK, "ofdm tx");
        CHECK(bm_cpu_comm_ofdm_rx_f32(tx, pref, eq, hest, &p, NULL) == BM_OK,
              "ofdm rx flat");
        double evm = rel_l2_f32_f32(eq, freq, (size_t)tot * n * 2u);
        CHECK(evm < 1e-5, "ofdm noiseless EVM=%.3e N=%u", evm, n);

        // Exact Parseval power preservation on RAW_FFT!
        bm_comm_ofdm_params prw = {B, A, n, cp, 0u, 0u, BM_COMM_INTERP_LINEAR,
                                   0.0f, 0.0f, 0u, BM_COMM_FLAG_OFDM_RAW_FFT};
        CHECK(bm_cpu_comm_ofdm_rx_f32(tx, NULL, eq, NULL, &prw, NULL) == BM_OK,
              "ofdm raw fft");
        for (uint32_t s = 0u; s < tot; s++) {
            double pt = 0.0, pf = 0.0;
            const float *ts = tx + (size_t)s * (n + cp) * 2u + (size_t)cp * 2u;
            const float *fs = eq + (size_t)s * n * 2u;
            for (uint32_t i = 0u; i < 2u * n; i++) {
                pt += (double)ts[i] * (double)ts[i];
                pf += (double)fs[i] * (double)fs[i];
            }
            CHECK(fabs(pt - pf) / (pt + 1e-12) < 1e-5,
                  "ofdm parseval N=%u pt=%.6f pf=%.6f", n, pt, pf);
        }

        // Pure-double parity on Linear & Wiener for N <= 512 (O(N^2) ref DFT).
        if (n <= 512u) {
            for (size_t i = 0u; i < (size_t)tot * (n + cp) * 2u; i++) {
                rx[i] = tx[i] + rng_sym(&seed, 0.05f);
            }
            for (int im = 0; im < 2; im++) {
                bm_comm_ofdm_params pw = {
                    B, A, n, cp, sp, off,
                    im == 0 ? BM_COMM_INTERP_LINEAR : BM_COMM_INTERP_WIENER,
                    0.02f, 0.0f, 0u, BM_COMM_FLAG_PER_SYMBOL_PILOT};
                CHECK(bm_cpu_comm_ofdm_rx_f32(rx, pref, eq, hest, &pw, NULL) ==
                          BM_OK,
                      "ofdm rx im=%d", im);
                ref_ofdm_rx_f64(rx, pref, eq_ref, h_ref, &pw);
                CHECK(rel_l2_f32_f64(eq, eq_ref, (size_t)tot * n * 2u) < 1e-4,
                      "ofdm eq parity N=%u im=%d", n, im);
                CHECK(rel_l2_f32_f64(hest, h_ref, (size_t)tot * n * 2u) < 1e-4,
                      "ofdm h parity N=%u im=%d", n, im);
            }
        }

        // NaN and zero-pilot guard.
        tx[cp * 2u] = NAN;
        CHECK(bm_cpu_comm_ofdm_rx_f32(tx, pref, eq, NULL, &p, NULL) ==
                  BM_ERR_NONFINITE,
              "ofdm nan");
        tx[cp * 2u] = 0.1f;
        pref[0] = 0.0f;
        pref[1] = 0.0f;
        CHECK(bm_cpu_comm_ofdm_rx_f32(tx, pref, eq, NULL, &p, NULL) ==
                  BM_ERR_RANGE,
              "ofdm zero pilot");

        free(h_true);
        free(freq_ch);
        free(freq);
        free(tx);
        free(rx);
        free(pref);
        free(eq);
        free(hest);
        free(eq_ref);
        free(h_ref);
    }
    return 0;
}

static int test_cpu_qam(void)
{
    uint64_t seed = 0x13302ull;
    const uint32_t orders[5] = {2u, 4u, 6u, 8u, 10u};
    for (int oi = 0; oi < 5; oi++) {
        const uint32_t bps = orders[oi];
        const uint32_t ns = (bps == 10u) ? 64u : 257u;
        uint8_t *bits = (uint8_t *)malloc((size_t)ns * bps);
        float *syms = (float *)malloc((size_t)ns * 8u);
        float *rx = (float *)malloc((size_t)ns * 8u);
        float *n0v = (float *)malloc((size_t)ns * 4u);
        float *llr = (float *)malloc((size_t)ns * bps * 4u);
        double *ref = (double *)malloc((size_t)ns * bps * sizeof(double));

        for (size_t i = 0u; i < (size_t)ns * bps; i++) {
            bits[i] = (uint8_t)(sm64(&seed) & 1u);
        }
        CHECK(bm_cpu_comm_qam_map_f32(bits, syms, ns, bps) == BM_OK, "qam map");

        // Noiseless high-SNR loopback: 0 bit errors!
        bm_comm_qam_params p_hi = {ns, bps, BM_COMM_QAM_LOG_MAP, 1e-4f, 0u, 0u};
        CHECK(bm_cpu_comm_qam_demap_f32(syms, NULL, llr, &p_hi, NULL) == BM_OK,
              "qam hi snr");
        uint32_t b_err = 0u;
        for (size_t i = 0u; i < (size_t)ns * bps; i++) {
            const uint8_t hd = (llr[i] < 0.0f) ? 1u : 0u;
            if (hd != bits[i]) b_err++;
        }
        CHECK(b_err == 0u, "qam bps=%u noiseless bit errs=%u", bps, b_err);

        // Brute-force 2^M 2D constellation exact Log-MAP & Max-Log-MAP parity!
        for (uint32_t s = 0u; s < ns; s++) {
            const float n0 = (s & 7u) == 0u ? 1e-3f : (0.04f + 0.12f * (float)rng_u01(&seed));
            n0v[s] = n0;
            const double sd = sqrt(0.5 * (double)n0);
            rx[2u * s] = syms[2u * s] + (float)(sd * rng_gauss(&seed));
            rx[2u * s + 1u] = syms[2u * s + 1u] + (float)(sd * rng_gauss(&seed));
        }
        for (int md = 0; md < 2; md++) {
            bm_comm_qam_params qp = {
                ns, bps, md == 0 ? BM_COMM_QAM_LOG_MAP : BM_COMM_QAM_MAX_LOG_MAP,
                0.08f, 0u, 0u};
            CHECK(bm_cpu_comm_qam_demap_f32(rx, n0v, llr, &qp, NULL) == BM_OK,
                  "qam demap bps=%u md=%d", bps, md);
            ref_qam_2d_bruteforce_f64(rx, n0v, ref, &qp);
            double rl = rel_l2_f32_f64(llr, ref, (size_t)ns * bps);
            CHECK(rl < 1e-4, "qam 2D brute-force parity bps=%u md=%d rel=%.3e",
                  bps, md, rl);
        }

        // Non-finite and zero-N0 vector guards.
        n0v[ns / 2u] = 0.0f;
        bm_comm_qam_params qp0 = {ns, bps, BM_COMM_QAM_LOG_MAP, 0.1f, 0u, 0u};
        CHECK(bm_cpu_comm_qam_demap_f32(rx, n0v, llr, &qp0, NULL) ==
                  BM_ERR_RANGE,
              "qam zero n0_vec");
        n0v[ns / 2u] = 0.1f;
        rx[0] = NAN;
        CHECK(bm_cpu_comm_qam_demap_f32(rx, n0v, llr, &qp0, NULL) ==
                  BM_ERR_NONFINITE,
              "qam nan rx");

        free(bits);
        free(syms);
        free(rx);
        free(n0v);
        free(llr);
        free(ref);
    }
    return 0;
}

static int test_cpu_mimo(void)
{
    uint64_t seed = 0x13303ull;
    const uint32_t dims[6][2] = {{2u, 2u},  {4u, 4u},  {6u, 4u},
                                 {8u, 8u},  {12u, 8u}, {16u, 16u}};
    for (int di = 0; di < 6; di++) {
        const uint32_t nr = dims[di][0], nt = dims[di][1];
        const uint32_t nsc = 21u, nsym = 2u;
        float *H = (float *)malloc((size_t)nsc * nr * nt * 8u);
        float *x_true = (float *)malloc((size_t)nsc * nsym * nt * 8u);
        float *y = (float *)malloc((size_t)nsc * nsym * nr * 8u);
        float *nv = (float *)malloc((size_t)nsc * 4u);
        float *x_got = (float *)malloc((size_t)nsc * nsym * nt * 8u);
        float *s_got = (float *)malloc((size_t)nsc * nt * 4u);
        double *x_ref = (double *)malloc((size_t)nsc * nsym * nt * 16u);
        double *s_ref = (double *)malloc((size_t)nsc * nt * sizeof(double));

        for (uint32_t sc = 0u; sc < nsc; sc++) {
            nv[sc] = 0.05f + 0.1f * (float)rng_u01(&seed);
            for (uint32_t r = 0u; r < nr; r++) {
                for (uint32_t c = 0u; c < nt; c++) {
                    float re = rng_sym(&seed, 0.5f);
                    float im = rng_sym(&seed, 0.5f);
                    if (r == c) re += 2.0f;
                    H[((size_t)sc * nr * nt + r * nt + c) * 2u] = re;
                    H[((size_t)sc * nr * nt + r * nt + c) * 2u + 1u] = im;
                }
            }
            for (uint32_t m = 0u; m < nsym; m++) {
                for (uint32_t c = 0u; c < nt; c++) {
                    // Use exact QPSK symbols so hard-sliced QR-SIC recovers noiselessly too!
                    x_true[((size_t)sc * nsym * nt + m * nt + c) * 2u] =
                        ((sm64(&seed) & 1u) ? 0.70710678f : -0.70710678f);
                    x_true[((size_t)sc * nsym * nt + m * nt + c) * 2u + 1u] =
                        ((sm64(&seed) & 1u) ? 0.70710678f : -0.70710678f);
                }
                for (uint32_t r = 0u; r < nr; r++) {
                    double sr = 0.0, si = 0.0;
                    for (uint32_t c = 0u; c < nt; c++) {
                        const double hr = H[((size_t)sc * nr * nt + r * nt + c) * 2u];
                        const double hi = H[((size_t)sc * nr * nt + r * nt + c) * 2u + 1u];
                        const double xr = x_true[((size_t)sc * nsym * nt + m * nt + c) * 2u];
                        const double xi = x_true[((size_t)sc * nsym * nt + m * nt + c) * 2u + 1u];
                        sr += hr * xr - hi * xi;
                        si += hr * xi + hi * xr;
                    }
                    y[((size_t)sc * nsym * nr + m * nr + r) * 2u] = (float)sr;
                    y[((size_t)sc * nsym * nr + m * nr + r) * 2u + 1u] = (float)si;
                }
            }
        }

        // 1. Noiseless H x -> x recovery (MMSE & QR-SIC with sigma = 0) < 1e-5!
        bm_comm_mimo_params pzf = {nsc, nr, nt, nsym, BM_COMM_MIMO_MMSE, 0u,
                                   0.0f, 0u, 0u};
        CHECK(bm_cpu_comm_mimo_detect_f32(H, y, NULL, x_got, s_got, &pzf,
                                          NULL) == BM_OK,
              "mimo zf");
        CHECK(rel_l2_f32_f32(x_got, x_true, (size_t)nsc * nsym * nt * 2u) < 1e-5,
              "mimo zf recovery %ux%u", nr, nt);

        bm_comm_mimo_params pqz = {nsc, nr, nt, nsym, BM_COMM_MIMO_QR_SIC, 2u,
                                   0.0f, 0u, 0u};
        CHECK(bm_cpu_comm_mimo_detect_f32(H, y, NULL, x_got, s_got, &pqz,
                                          NULL) == BM_OK,
              "mimo qrsic zf");
        CHECK(rel_l2_f32_f32(x_got, x_true, (size_t)nsc * nsym * nt * 2u) < 1e-5,
              "mimo qrsic recovery %ux%u", nr, nt);

        // 2. MMSE normal-equations G*x == H^H*y + unbiased SINR parity vs double!
        bm_comm_mimo_params pm1 = {nsc, nr, nt, 1u, BM_COMM_MIMO_MMSE, 0u,
                                   0.1f, 0u, 0u};
        CHECK(bm_cpu_comm_mimo_detect_f32(H, y, nv, x_got, s_got, &pm1, NULL) ==
                  BM_OK,
              "mimo mmse biased");
        ref_mimo_f64(H, y, nv, x_ref, s_ref, &pm1);
        CHECK(rel_l2_f32_f64(x_got, x_ref, (size_t)nsc * nt * 2u) < 1e-4,
              "mimo mmse x parity %ux%u", nr, nt);
        CHECK(rel_l2_f32_f64(s_got, s_ref, (size_t)nsc * nt) < 1e-4,
              "mimo mmse sinr parity %ux%u", nr, nt);

        // Verify exact normal equations G * x = H^H * y directly on sc = 0!
        {
            double err2 = 0.0, rhs2 = 0.0;
            for (uint32_t i = 0u; i < nt; i++) {
                double lh_r = 0.0, lh_i = 0.0, rh_r = 0.0, rh_i = 0.0;
                for (uint32_t r = 0u; r < nr; r++) {
                    const double hr = H[2u * (r * nt + i)], hi = H[2u * (r * nt + i) + 1u];
                    rh_r += hr * y[2u * r] + hi * y[2u * r + 1u];
                    rh_i += hr * y[2u * r + 1u] - hi * y[2u * r];
                }
                for (uint32_t j = 0u; j < nt; j++) {
                    double gr = (i == j) ? nv[0] : 0.0, gi = 0.0;
                    for (uint32_t r = 0u; r < nr; r++) {
                        const double air = H[2u * (r * nt + i)], aii = H[2u * (r * nt + i) + 1u];
                        const double ajr = H[2u * (r * nt + j)], aji = H[2u * (r * nt + j) + 1u];
                        gr += air * ajr + aii * aji;
                        gi += air * aji - aii * ajr;
                    }
                    const double xr = x_got[2u * j], xi = x_got[2u * j + 1u];
                    lh_r += gr * xr - gi * xi;
                    lh_i += gr * xi + gi * xr;
                }
                err2 += (lh_r - rh_r) * (lh_r - rh_r) + (lh_i - rh_i) * (lh_i - rh_i);
                rhs2 += rh_r * rh_r + rh_i * rh_i;
            }
            CHECK(sqrt(err2) / (sqrt(rhs2) + 1e-12) < 1e-5,
                  "mimo normal eq residual %ux%u", nr, nt);
        }

        // Unbiased MMSE + QR-SIC noisy parity vs double.
        bm_comm_mimo_params pmu = {nsc, nr, nt, 1u, BM_COMM_MIMO_MMSE, 0u,
                                   0.1f, 0u, BM_COMM_FLAG_MIMO_UNBIASED};
        CHECK(bm_cpu_comm_mimo_detect_f32(H, y, nv, x_got, s_got, &pmu, NULL) ==
                  BM_OK,
              "mimo mmse unb");
        ref_mimo_f64(H, y, nv, x_ref, s_ref, &pmu);
        CHECK(rel_l2_f32_f64(x_got, x_ref, (size_t)nsc * nt * 2u) < 1e-4,
              "mimo unb parity");

        bm_comm_mimo_params pqr = {nsc, nr, nt, nsym, BM_COMM_MIMO_QR_SIC, 4u,
                                   0.15f, 0u, 0u};
        CHECK(bm_cpu_comm_mimo_detect_f32(H, y, nv, x_got, s_got, &pqr, NULL) ==
                  BM_OK,
              "mimo qrsic");
        ref_mimo_f64(H, y, nv, x_ref, s_ref, &pqr);
        CHECK(rel_l2_f32_f64(x_got, x_ref, (size_t)nsc * nsym * nt * 2u) < 1e-4,
              "mimo qrsic x parity %ux%u", nr, nt);
        CHECK(rel_l2_f32_f64(s_got, s_ref, (size_t)nsc * nt) < 1e-4,
              "mimo qrsic sinr parity %ux%u", nr, nt);

        // Singular zero-H with zero noise -> BM_ERR_RANGE; +Inf pivot trap -> NONFINITE!
        memset(H, 0, (size_t)nr * nt * 8u);
        CHECK(bm_cpu_comm_mimo_detect_f32(H, y, NULL, x_got, s_got, &pzf,
                                          NULL) == BM_ERR_RANGE,
              "mimo singular range");
        H[0] = 1e25f;
        CHECK(bm_cpu_comm_mimo_detect_f32(H, y, nv, x_got, s_got, &pm1, NULL) ==
                  BM_ERR_NONFINITE,
              "mimo +Inf pivot nonfinite");

        free(H);
        free(x_true);
        free(y);
        free(nv);
        free(x_got);
        free(s_got);
        free(x_ref);
        free(s_ref);
    }
    return 0;
}

static int test_cpu_ldpc(void)
{
    uint64_t seed = 0x13304ull;
    const uint32_t zs[3] = {16u, 64u, 128u};
    for (int zi = 0; zi < 3; zi++) {
        const uint32_t z = zs[zi];
        bm_comm_ldpc_graph g;
        CHECK(bm_comm_ldpc_make_nr_bg(12u, 24u, z, &g) == BM_OK, "ldpc bg");
        const uint32_t n_code = 24u * z;
        const uint32_t k_info = 12u * z;
        const size_t n_bytes = (n_code + 7u) >> 3u;
        const size_t k_bytes = (k_info + 7u) >> 3u;
        const uint32_t B = 6u;

        uint8_t *info_b = (uint8_t *)malloc(k_bytes);
        uint8_t *cw_true = (uint8_t *)malloc((size_t)B * n_bytes);
        float *llr_in = (float *)malloc((size_t)B * n_code * 4u);
        float *llr_out = (float *)malloc((size_t)B * n_code * 4u);
        uint8_t *bits_out = (uint8_t *)malloc((size_t)B * n_bytes);
        uint32_t *it_out = (uint32_t *)malloc((size_t)B * 4u);
        uint8_t *cv_out = (uint8_t *)malloc((size_t)B);

        double *ref_llr = (double *)malloc((size_t)B * n_code * sizeof(double));
        uint8_t *ref_bits = (uint8_t *)malloc((size_t)B * n_bytes);
        uint32_t *ref_it = (uint32_t *)malloc((size_t)B * 4u);
        uint8_t *ref_cv = (uint8_t *)malloc((size_t)B);

        for (uint32_t b = 0u; b < B; b++) {
            for (size_t i = 0u; i < k_bytes; i++) {
                info_b[i] = (uint8_t)(sm64(&seed) & 0xFFu);
            }
            uint8_t *cw = cw_true + (size_t)b * n_bytes;
            CHECK(bm_comm_ldpc_encode_bits(&g, info_b, cw) == BM_OK,
                  "ldpc encode");
            uint32_t sw = 999u;
            CHECK(bm_comm_ldpc_syndrome_weight(&g, cw, &sw) == BM_OK &&
                      sw == 0u,
                  "ldpc encoded syndrome == 0 (got %u)", sw);
            // BPSK + AWGN above threshold for b < 5 (with flips!), heavily corrupted for b == 5.
            const double sigma = (b + 1u == B) ? 1.8 : 0.50;
            const double inv_s2 = 2.0 / (sigma * sigma);
            for (uint32_t i = 0u; i < n_code; i++) {
                const double tx = get_bit(cw, i) ? -1.0 : 1.0;
                const double rx = tx + sigma * rng_gauss(&seed);
                llr_in[(size_t)b * n_code + i] = (float)(rx * inv_s2);
            }
        }

        // Verify NMS and OMS against pure-double reference.
        for (int md = 0; md < 2; md++) {
            bm_comm_ldpc_params lp = {B,
                                      20u,
                                      md == 0 ? BM_COMM_LDPC_NMS : BM_COMM_LDPC_OMS,
                                      0.75f,
                                      0.25f,
                                      64.0f,
                                      0u,
                                      BM_COMM_FLAG_LDPC_EARLY_EXIT};
            CHECK(bm_cpu_comm_ldpc_decode_f32(&g, llr_in, llr_out, bits_out,
                                              it_out, cv_out, &lp, NULL) ==
                      BM_OK,
                  "ldpc cpu md=%d", md);
            ref_ldpc_f64(&g, llr_in, ref_llr, ref_bits, ref_it, ref_cv, &lp);
            double rl = rel_l2_f32_f64(llr_out, ref_llr, (size_t)B * n_code);
            CHECK(rl < 1e-4, "ldpc LLR parity Z=%u md=%d rel=%.3e", z, md, rl);
            CHECK(memcmp(bits_out, ref_bits, (size_t)B * n_bytes) == 0,
                  "ldpc 0 hard-bit mismatches Z=%u md=%d", z, md);
            for (uint32_t b = 0u; b < B; b++) {
                CHECK(it_out[b] == ref_it[b] && cv_out[b] == ref_cv[b],
                      "ldpc it/conv parity b=%u", b);
            }
            // Valid AWGN codewords (b = 0..B-2) converge to zero syndrome & 0 bit errs!
            uint32_t max_valid_it = 0u;
            for (uint32_t b = 0u; b + 1u < B; b++) {
                CHECK(cv_out[b] == 1u, "ldpc valid awgn converged b=%u Z=%u", b, z);
                if (it_out[b] > max_valid_it) max_valid_it = it_out[b];
                CHECK(memcmp(bits_out + (size_t)b * n_bytes,
                             cw_true + (size_t)b * n_bytes, n_bytes) == 0,
                      "ldpc valid awgn 0 bit errs b=%u Z=%u", b, z);
            }
            CHECK(max_valid_it > 0u, "ldpc valid awgn needed BP correction Z=%u", z);
            // Corrupted codeword (b = B-1) detected as non-converged!
            CHECK(cv_out[B - 1u] == 0u, "ldpc corrupted detected Z=%u", z);
        }

        // Non-finite LLR guard.
        llr_in[3] = NAN;
        bm_comm_ldpc_params lpn = {B, 5u, BM_COMM_LDPC_NMS, 0.75f, 0.0f, 64.0f,
                                   0u, BM_COMM_FLAG_LDPC_EARLY_EXIT};
        CHECK(bm_cpu_comm_ldpc_decode_f32(&g, llr_in, llr_out, bits_out, NULL,
                                          NULL, &lpn, NULL) == BM_ERR_NONFINITE,
              "ldpc nan");

        free(info_b);
        free(cw_true);
        free(llr_in);
        free(llr_out);
        free(bits_out);
        free(it_out);
        free(cv_out);
        free(ref_llr);
        free(ref_bits);
        free(ref_it);
        free(ref_cv);
        bm_comm_ldpc_graph_free(&g);
    }
    return 0;
}

static int test_cpu_polar(void)
{
    uint64_t seed = 0x13305ull;
    const uint32_t ns[5] = {64u, 128u, 256u, 512u, 1024u};
    const uint32_t ls[4] = {1u, 2u, 4u, 8u};
    for (int ni = 0; ni < 5; ni++) {
        const uint32_t N = ns[ni];
        const uint32_t K_tot = N / 2u;
        const size_t n_bytes = N >> 3u;
        uint8_t fz[1024];
        CHECK(bm_comm_polar_make_frozen_mask(N, K_tot, fz) == BM_OK, "fz");
        uint32_t ipos[1024], kt = 0u;
        for (uint32_t i = 0u; i < N; i++) {
            if (fz[i] == 0u) ipos[kt++] = i;
        }
        CHECK(kt == K_tot, "kt == K_tot");

        const uint32_t B = 4u;
        uint8_t *u_true = (uint8_t *)calloc((size_t)B * n_bytes, 1u);
        uint8_t *x_code = (uint8_t *)calloc((size_t)B * n_bytes, 1u);
        float *llr_clean = (float *)malloc((size_t)B * N * 4u);
        float *llr_noisy = (float *)malloc((size_t)B * N * 4u);
        uint8_t *u_got = (uint8_t *)malloc((size_t)B * n_bytes);
        float *pm_got = (float *)malloc((size_t)B * 4u);
        uint8_t *crc_got = (uint8_t *)malloc((size_t)B);
        uint8_t *u_ref = (uint8_t *)malloc((size_t)B * n_bytes);
        double *pm_ref = (double *)malloc((size_t)B * sizeof(double));
        uint8_t *crc_ref = (uint8_t *)malloc((size_t)B);

        const bm_comm_crc_kind ck =
            (N >= 128u) ? BM_COMM_CRC_24C : BM_COMM_CRC_11;
        const uint32_t cl = (ck == BM_COMM_CRC_24C) ? 24u : 11u;
        uint8_t msg[1024];

        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t k = 0u; k < K_tot - cl; k++) {
                msg[k] = (uint8_t)(sm64(&seed) & 1u);
            }
            CHECK(bm_comm_crc_append(msg, K_tot - cl, ck) == BM_OK, "crc app");
            CHECK(bm_comm_crc_check(msg, K_tot, ck) == 1, "crc chk");
            uint8_t *ut = u_true + (size_t)b * n_bytes;
            for (uint32_t k = 0u; k < K_tot; k++) {
                if (msg[k] != 0u) set_bit(ut, ipos[k], 1u);
            }
            uint8_t *xc = x_code + (size_t)b * n_bytes;
            CHECK(bm_comm_polar_encode_bits(ut, xc, N) == BM_OK, "polar enc");
            for (uint32_t i = 0u; i < N; i++) {
                const double tx = get_bit(xc, i) ? -1.0 : 1.0;
                llr_clean[(size_t)b * N + i] = (float)(tx * 10.0);
                llr_noisy[(size_t)b * N + i] =
                    (float)((tx + 0.65 * rng_gauss(&seed)) * 4.5);
            }
        }

        for (int li = 0; li < 4; li++) {
            const uint32_t L = ls[li];
            bm_comm_polar_params pp = {B, N, L, BM_COMM_POLAR_MINSUM, ck, 0u,
                                       0u};
            // Exact noiseless u * G_N loopback across all N & L.
            CHECK(bm_cpu_comm_polar_decode_f32(llr_clean, fz, u_got, pm_got,
                                               crc_got, &pp, NULL) == BM_OK,
                  "polar clean");
            CHECK(memcmp(u_got, u_true, (size_t)B * n_bytes) == 0,
                  "polar noiseless N=%u L=%u", N, L);
            for (uint32_t b = 0u; b < B; b++) {
                CHECK(crc_got[b] == 1u, "polar clean crc");
            }

            // Noisy leaf-by-leaf pure-double reference parity (proves Rate-0 &
            // Rep identities produce 0 bit mismatches!).
            if (N <= 256u || L == 8u) {
                CHECK(bm_cpu_comm_polar_decode_f32(llr_noisy, fz, u_got, pm_got,
                                                   crc_got, &pp, NULL) == BM_OK,
                      "polar noisy");
                ref_polar_f64(llr_noisy, fz, u_ref, pm_ref, crc_ref, &pp);
                CHECK(memcmp(u_got, u_ref, (size_t)B * n_bytes) == 0,
                      "polar noisy 0 bit mismatches N=%u L=%u", N, L);
                CHECK(rel_l2_f32_f64(pm_got, pm_ref, B) < 1e-4,
                      "polar noisy PM parity N=%u L=%u", N, L);
                CHECK(memcmp(crc_got, crc_ref, B) == 0, "polar crc parity");
            }
        }

        // Exact-f mode parity at N = 64, L = 4.
        if (N == 64u) {
            bm_comm_polar_params pex = {B, N, 4u, BM_COMM_POLAR_EXACT_F, ck, 0u,
                                        0u};
            CHECK(bm_cpu_comm_polar_decode_f32(llr_noisy, fz, u_got, pm_got,
                                               crc_got, &pex, NULL) == BM_OK,
                  "polar exact_f");
            ref_polar_f64(llr_noisy, fz, u_ref, pm_ref, crc_ref, &pex);
            CHECK(memcmp(u_got, u_ref, (size_t)B * n_bytes) == 0,
                  "polar exact_f 0 bit mismatches");
            CHECK(rel_l2_f32_f64(pm_got, pm_ref, B) < 1e-4, "polar exact_f pm");
        }

        // Demonstrate CRC-aided SCL (L = 8) rescuing an AWGN codeword where SC
        // (L = 1) fails!
        if (N == 256u) {
            int rescued = 0;
            uint64_t rseed = 0x993133ull;
            for (int trial = 0; trial < 200 && !rescued; trial++) {
                float llr1[256];
                uint8_t u1[32], u8[32], c1 = 0u, c8 = 0u;
                for (uint32_t i = 0u; i < 256u; i++) {
                    const double tx = get_bit(x_code, i) ? -1.0 : 1.0;
                    llr1[i] = (float)((tx + 0.90 * rng_gauss(&rseed)) * 2.5);
                }
                bm_comm_polar_params p1 = {1u, 256u, 1u, BM_COMM_POLAR_MINSUM,
                                           ck, 1u, 0u};
                bm_comm_polar_params p8 = {1u, 256u, 8u, BM_COMM_POLAR_MINSUM,
                                           ck, 1u, 0u};
                CHECK(bm_cpu_comm_polar_decode_f32(llr1, fz, u1, NULL, &c1, &p1,
                                                   NULL) == BM_OK,
                      "sc1");
                CHECK(bm_cpu_comm_polar_decode_f32(llr1, fz, u8, NULL, &c8, &p8,
                                                   NULL) == BM_OK,
                      "scl8");
                if (memcmp(u1, u_true, 32u) != 0 && c8 == 1u &&
                    memcmp(u8, u_true, 32u) == 0) {
                    rescued = 1;
                }
            }
            CHECK(rescued == 1, "polar CRC-aided SCL L=8 rescued SC failure");
        }

        // Non-finite LLR guard.
        llr_clean[7] = NAN;
        bm_comm_polar_params pnf = {B, N, 2u, BM_COMM_POLAR_MINSUM, ck, 0u, 0u};
        CHECK(bm_cpu_comm_polar_decode_f32(llr_clean, fz, u_got, pm_got,
                                           crc_got, &pnf, NULL) ==
                  BM_ERR_NONFINITE,
              "polar nan");

        free(u_true);
        free(x_code);
        free(llr_clean);
        free(llr_noisy);
        free(u_got);
        free(pm_got);
        free(crc_got);
        free(u_ref);
        free(pm_ref);
        free(crc_ref);
    }
    return 0;
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int fail;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    uint64_t s = 0x55133ull + a->tid * 97u;
    // Exercise all 5 CPU APIs concurrently from 4 threads.
    float rx[2 * (256 + 16) * 2], pref[32 * 2], eq[2 * 256 * 2];
    for (size_t i = 0u; i < 2 * (256 + 16) * 2; i++) rx[i] = rng_sym(&s, 1.0f);
    for (size_t i = 0u; i < 64u; i++) pref[i] = 0.7f;
    bm_comm_ofdm_params op = {2u, 1u, 256u, 16u, 8u, 0u, BM_COMM_INTERP_WIENER,
                              0.05f, 0.0f, 2u, 0u};
    if (bm_cpu_comm_ofdm_rx_f32(rx, pref, eq, NULL, &op, NULL) != BM_OK) {
        a->fail = 1;
        return NULL;
    }

    float qllr[64 * 6];
    bm_comm_qam_params qp = {64u, 6u, BM_COMM_QAM_LOG_MAP, 0.1f, 2u, 0u};
    if (bm_cpu_comm_qam_demap_f32(eq, NULL, qllr, &qp, NULL) != BM_OK) {
        a->fail = 1;
        return NULL;
    }

    float H[8 * 4 * 4 * 2], y[8 * 4 * 2], xo[8 * 4 * 2], so[8 * 4];
    for (size_t i = 0u; i < 8 * 4 * 4 * 2; i++) H[i] = rng_sym(&s, 0.3f);
    for (uint32_t sc = 0u; sc < 8u; sc++) {
        for (uint32_t d = 0u; d < 4u; d++) H[(sc * 16u + d * 4u + d) * 2u] += 2.0f;
    }
    for (size_t i = 0u; i < 8 * 4 * 2; i++) y[i] = rng_sym(&s, 1.0f);
    bm_comm_mimo_params mp = {8u, 4u, 4u, 1u, BM_COMM_MIMO_MMSE, 0u, 0.1f, 2u, 0u};
    if (bm_cpu_comm_mimo_detect_f32(H, y, NULL, xo, so, &mp, NULL) != BM_OK) {
        a->fail = 1;
        return NULL;
    }

    bm_comm_ldpc_graph g;
    if (bm_comm_ldpc_make_nr_bg(6u, 12u, 16u, &g) != BM_OK) {
        a->fail = 1;
        return NULL;
    }
    float lin[2 * 192];
    uint8_t bo[2 * 24];
    for (size_t i = 0u; i < 384u; i++) lin[i] = 4.0f;
    bm_comm_ldpc_params lp = {2u, 5u, BM_COMM_LDPC_NMS, 0.75f, 0.0f, 64.0f, 2u,
                              BM_COMM_FLAG_LDPC_EARLY_EXIT};
    if (bm_cpu_comm_ldpc_decode_f32(&g, lin, NULL, bo, NULL, NULL, &lp, NULL) !=
        BM_OK) {
        bm_comm_ldpc_graph_free(&g);
        a->fail = 1;
        return NULL;
    }
    bm_comm_ldpc_graph_free(&g);

    uint8_t fz[64], uo[2 * 8];
    bm_comm_polar_make_frozen_mask(64u, 32u, fz);
    bm_comm_polar_params pp = {2u, 64u, 4u, BM_COMM_POLAR_MINSUM,
                               BM_COMM_CRC_NONE, 2u, 0u};
    if (bm_cpu_comm_polar_decode_f32(lin, fz, uo, NULL, NULL, &pp, NULL) !=
        BM_OK) {
        a->fail = 1;
        return NULL;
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
              "pthread_create cpu");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fail == 0, "cpu tsan thread %u failed", i);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Metal GPU & Whole-Machine HETERO Hardware Tests (comm_hw)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 16u ? bytes : 16u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_priv(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 16u ? bytes : 16u)
                            options:MTLResourceStorageModePrivate];
}

static int blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src, size_t soff,
                     id<MTLBuffer> dst, size_t doff, size_t len)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:soff toBuffer:dst destinationOffset:doff size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return cb.status == MTLCommandBufferStatusCompleted ? 0 : 1;
}

static int test_hw_gpu_parity(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil, "no Metal device");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        bm_gpu_comm *ctx = NULL;
        char msg[256] = {0};
        CHECK(bm_gpu_comm_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_COMM_GPU, &ctx, msg, sizeof msg) == BM_OK,
              "create gpu ctx: %s", msg);

        uint64_t seed = 0x20133ull;

        // 1. OFDM RX across all n_fft in {256, 512, 1024, 2048, 4096}, Linear & Wiener & Raw.
        const uint32_t ffts[5] = {256u, 512u, 1024u, 2048u, 4096u};
        for (int fi = 0; fi < 5; fi++) {
            const uint32_t n = ffts[fi], cp = n / 8u, B = 3u, A = 2u, tot = B * A;
            const uint32_t sp = 8u, off = 1u;
            const uint32_t np = bm_comm_ofdm_pilot_count(n, sp, off);
            id<MTLBuffer> brx = make_shared(dev, (size_t)tot * (n + cp) * 8u);
            id<MTLBuffer> bpr = make_shared(dev, (size_t)tot * np * 8u);
            id<MTLBuffer> beq = make_shared(dev, (size_t)tot * n * 8u);
            id<MTLBuffer> bhe = make_shared(dev, (size_t)tot * n * 8u);
            float *ce = (float *)malloc((size_t)tot * n * 8u);
            float *ch = (float *)malloc((size_t)tot * n * 8u);
            for (size_t i = 0u; i < (size_t)tot * (n + cp) * 2u; i++) {
                ((float *)brx.contents)[i] = rng_sym(&seed, 1.0f);
            }
            for (size_t i = 0u; i < (size_t)tot * np * 2u; i++) {
                float v = rng_sym(&seed, 1.0f);
                if (fabsf(v) < 0.25f) v = 0.6f;
                ((float *)bpr.contents)[i] = v;
            }
            for (int im = 0; im < 2; im++) {
                bm_comm_ofdm_params p = {
                    B, A, n, cp, sp, off,
                    im == 0 ? BM_COMM_INTERP_LINEAR : BM_COMM_INTERP_WIENER,
                    0.04f, 0.0f, 0u, BM_COMM_FLAG_PER_SYMBOL_PILOT};
                CHECK(bm_cpu_comm_ofdm_rx_f32((const float *)brx.contents,
                                              (const float *)bpr.contents, ce,
                                              ch, &p, NULL) == BM_OK,
                      "cpu ofdm");
                bm_comm_info info;
                CHECK(bm_gpu_comm_ofdm_rx_f32(ctx, (__bridge void *)brx,
                                              (__bridge void *)bpr,
                                              (__bridge void *)beq,
                                              (__bridge void *)bhe, &p,
                                              &info) == BM_OK,
                      "gpu ofdm N=%u im=%d", n, im);
                CHECK(info.gpu_items == tot, "gpu ofdm items");
                CHECK(rel_l2_f32_f32((const float *)beq.contents, ce,
                                     (size_t)tot * n * 2u) < 1e-4,
                      "gpu ofdm eq parity N=%u im=%d", n, im);
                CHECK(rel_l2_f32_f32((const float *)bhe.contents, ch,
                                     (size_t)tot * n * 2u) < 1e-4,
                      "gpu ofdm h parity N=%u im=%d", n, im);
            }
            // Raw FFT mode
            bm_comm_ofdm_params prw = {B, A, n, cp, 0u, 0u, BM_COMM_INTERP_LINEAR,
                                       0.0f, 0.0f, 0u, BM_COMM_FLAG_OFDM_RAW_FFT};
            CHECK(bm_cpu_comm_ofdm_rx_f32((const float *)brx.contents, NULL, ce,
                                          NULL, &prw, NULL) == BM_OK,
                  "cpu raw");
            CHECK(bm_gpu_comm_ofdm_rx_f32(ctx, (__bridge void *)brx, NULL,
                                          (__bridge void *)beq, NULL, &prw,
                                          NULL) == BM_OK,
                  "gpu raw");
            CHECK(rel_l2_f32_f32((const float *)beq.contents, ce,
                                 (size_t)tot * n * 2u) < 1e-5,
                  "gpu ofdm raw parity N=%u", n);
            free(ce);
            free(ch);
        }

        // 2. QAM Log-MAP & Max-Log-MAP across all 5 orders {2, 4, 6, 8, 10}.
        const uint32_t orders[5] = {2u, 4u, 6u, 8u, 10u};
        for (int oi = 0; oi < 5; oi++) {
            const uint32_t bps = orders[oi], ns = 517u;
            id<MTLBuffer> brx = make_shared(dev, (size_t)ns * 8u);
            id<MTLBuffer> bn0 = make_shared(dev, (size_t)ns * 4u);
            id<MTLBuffer> blo = make_shared(dev, (size_t)ns * bps * 4u);
            float *cllr = (float *)malloc((size_t)ns * bps * 4u);
            for (uint32_t s = 0u; s < ns; s++) {
                ((float *)brx.contents)[2u * s] = rng_sym(&seed, 1.3f);
                ((float *)brx.contents)[2u * s + 1u] = rng_sym(&seed, 1.3f);
                ((float *)bn0.contents)[s] =
                    (s % 13u == 0u) ? 5e-4f : (0.03f + 0.1f * (float)rng_u01(&seed));
            }
            for (int md = 0; md < 2; md++) {
                bm_comm_qam_params qp = {
                    ns, bps, md == 0 ? BM_COMM_QAM_LOG_MAP : BM_COMM_QAM_MAX_LOG_MAP,
                    0.08f, 0u, 0u};
                CHECK(bm_cpu_comm_qam_demap_f32((const float *)brx.contents,
                                                (const float *)bn0.contents,
                                                cllr, &qp, NULL) == BM_OK,
                      "cpu qam");
                CHECK(bm_gpu_comm_qam_demap_f32(ctx, (__bridge void *)brx,
                                                (__bridge void *)bn0,
                                                (__bridge void *)blo, &qp,
                                                NULL) == BM_OK,
                      "gpu qam bps=%u md=%d", bps, md);
                CHECK(rel_l2_f32_f32((const float *)blo.contents, cllr,
                                     (size_t)ns * bps) < 1e-4,
                      "gpu qam parity bps=%u md=%d", bps, md);
            }
            free(cllr);
        }

        // 3. MIMO MMSE (small, sg8, sg16, unbiased, n_sym=2) & QR-SIC (soft + sliced).
        const uint32_t dims[6][2] = {{2u, 2u},  {4u, 4u},  {6u, 4u},
                                     {8u, 8u},  {12u, 10u}, {16u, 16u}};
        for (int di = 0; di < 6; di++) {
            const uint32_t nr = dims[di][0], nt = dims[di][1];
            const uint32_t nsc = 35u, nsym = 2u;
            id<MTLBuffer> bH = make_shared(dev, (size_t)nsc * nr * nt * 8u);
            id<MTLBuffer> by = make_shared(dev, (size_t)nsc * nsym * nr * 8u);
            id<MTLBuffer> bnv = make_shared(dev, (size_t)nsc * 4u);
            id<MTLBuffer> bx = make_shared(dev, (size_t)nsc * nsym * nt * 8u);
            id<MTLBuffer> bs = make_shared(dev, (size_t)nsc * nt * 4u);
            float *cx = (float *)malloc((size_t)nsc * nsym * nt * 8u);
            float *cs = (float *)malloc((size_t)nsc * nt * 4u);
            for (uint32_t sc = 0u; sc < nsc; sc++) {
                ((float *)bnv.contents)[sc] = 0.05f + 0.1f * (float)rng_u01(&seed);
                for (uint32_t r = 0u; r < nr; r++) {
                    for (uint32_t c = 0u; c < nt; c++) {
                        float re = rng_sym(&seed, 0.4f) + (r == c ? 2.2f : 0.0f);
                        float im = rng_sym(&seed, 0.4f);
                        ((float *)bH.contents)[((size_t)sc * nr * nt + r * nt + c) * 2u] = re;
                        ((float *)bH.contents)[((size_t)sc * nr * nt + r * nt + c) * 2u + 1u] = im;
                    }
                }
                for (size_t i = 0u; i < (size_t)nsym * nr * 2u; i++) {
                    ((float *)by.contents)[(size_t)sc * nsym * nr * 2u + i] =
                        rng_sym(&seed, 1.0f);
                }
            }
            for (int mode = 0; mode < 3; mode++) {
                bm_comm_mimo_params mp = {
                    nsc,
                    nr,
                    nt,
                    nsym,
                    mode == 2 ? BM_COMM_MIMO_QR_SIC : BM_COMM_MIMO_MMSE,
                    mode == 2 ? 4u : 0u,
                    0.1f,
                    0u,
                    mode == 1 ? BM_COMM_FLAG_MIMO_UNBIASED : 0u};
                CHECK(bm_cpu_comm_mimo_detect_f32(
                          (const float *)bH.contents, (const float *)by.contents,
                          (const float *)bnv.contents, cx, cs, &mp, NULL) ==
                          BM_OK,
                      "cpu mimo");
                CHECK(bm_gpu_comm_mimo_detect_f32(
                          ctx, (__bridge void *)bH, (__bridge void *)by,
                          (__bridge void *)bnv, (__bridge void *)bx,
                          (__bridge void *)bs, &mp, NULL) == BM_OK,
                      "gpu mimo %ux%u mode=%d", nr, nt, mode);
                CHECK(rel_l2_f32_f32((const float *)bx.contents, cx,
                                     (size_t)nsc * nsym * nt * 2u) < 1e-4,
                      "gpu mimo x parity %ux%u mode=%d", nr, nt, mode);
                CHECK(rel_l2_f32_f32((const float *)bs.contents, cs,
                                     (size_t)nsc * nt) < 1e-4,
                      "gpu mimo sinr parity %ux%u mode=%d", nr, nt, mode);
            }
            free(cx);
            free(cs);
        }

        // 4. QC-LDPC across TG-all (Z=64, 128), TG-post+priv-cnu (Z=256), and ldpc_gen (N>7168).
        const uint32_t lcfg[4][3] = {
            {12u, 24u, 64u}, {12u, 24u, 128u}, {12u, 24u, 256u}, {12u, 32u, 256u}};
        for (int ci = 0; ci < 4; ci++) {
            bm_comm_ldpc_graph g;
            CHECK(bm_comm_ldpc_make_nr_bg(lcfg[ci][0], lcfg[ci][1], lcfg[ci][2],
                                          &g) == BM_OK,
                  "ldpc bg hw");
            bm_gpu_comm_ldpc_graph *gg = NULL;
            CHECK(bm_gpu_comm_ldpc_graph_create(ctx, &g, &gg) == BM_OK,
                  "ldpc gpu upload");
            const uint32_t B = 6u, nc = lcfg[ci][1] * lcfg[ci][2];
            const size_t nb = (nc + 7u) >> 3u;
            const size_t kb = ((lcfg[ci][1] - lcfg[ci][0]) * lcfg[ci][2] + 7u) >> 3u;
            id<MTLBuffer> bli = make_shared(dev, (size_t)B * nc * 4u);
            id<MTLBuffer> blo = make_shared(dev, (size_t)B * nc * 4u);
            id<MTLBuffer> bbo = make_shared(dev, (size_t)B * nb);
            id<MTLBuffer> bit = make_shared(dev, (size_t)B * 4u);
            id<MTLBuffer> bcv = make_shared(dev, (size_t)B);

            uint8_t *ib = (uint8_t *)malloc(kb);
            uint8_t *cw = (uint8_t *)malloc(nb);
            for (uint32_t b = 0u; b < B; b++) {
                for (size_t i = 0u; i < kb; i++) ib[i] = (uint8_t)(sm64(&seed) & 0xFFu);
                CHECK(bm_comm_ldpc_encode_bits(&g, ib, cw) == BM_OK, "enc hw");
                const double sig = (b + 1u == B) ? 1.8 : 0.60;
                const double inv2 = 2.0 / (sig * sig);
                for (uint32_t i = 0u; i < nc; i++) {
                    const double tx = get_bit(cw, i) ? -1.0 : 1.0;
                    ((float *)bli.contents)[(size_t)b * nc + i] =
                        (float)((tx + sig * rng_gauss(&seed)) * inv2);
                }
            }
            free(ib);
            free(cw);

            float *clo = (float *)malloc((size_t)B * nc * 4u);
            uint8_t *cbo = (uint8_t *)malloc((size_t)B * nb);
            uint32_t *cit = (uint32_t *)malloc((size_t)B * 4u);
            uint8_t *ccv = (uint8_t *)malloc((size_t)B);
            bm_comm_ldpc_params lp = {B,
                                      15u,
                                      (ci & 1) ? BM_COMM_LDPC_OMS : BM_COMM_LDPC_NMS,
                                      0.75f,
                                      0.20f,
                                      64.0f,
                                      0u,
                                      BM_COMM_FLAG_LDPC_EARLY_EXIT};
            bm_comm_info cinfo, ginfo;
            CHECK(bm_cpu_comm_ldpc_decode_f32(&g, (const float *)bli.contents,
                                              clo, cbo, cit, ccv, &lp,
                                              &cinfo) == BM_OK,
                  "cpu ldpc hw");
            CHECK(bm_gpu_comm_ldpc_decode_f32(
                      ctx, gg, (__bridge void *)bli, (__bridge void *)blo,
                      (__bridge void *)bbo, (__bridge void *)bit,
                      (__bridge void *)bcv, &lp, &ginfo) == BM_OK,
                  "gpu ldpc ci=%d", ci);
            CHECK(rel_l2_f32_f32((const float *)blo.contents, clo,
                                 (size_t)B * nc) < 1e-4,
                  "gpu ldpc LLR parity ci=%d", ci);
            CHECK(memcmp(bbo.contents, cbo, (size_t)B * nb) == 0,
                  "gpu ldpc 0 bit mismatches ci=%d", ci);
            CHECK(memcmp(bit.contents, cit, (size_t)B * 4u) == 0 &&
                      memcmp(bcv.contents, ccv, (size_t)B) == 0,
                  "gpu ldpc it/conv parity ci=%d", ci);
            CHECK(ginfo.total_iters == cinfo.total_iters &&
                      ginfo.converged_count == cinfo.converged_count,
                  "gpu ldpc exact uint32 info parity");
            free(clo);
            free(cbo);
            free(cit);
            free(ccv);
            bm_gpu_comm_ldpc_graph_free(gg);
            bm_comm_ldpc_graph_free(&g);
        }

        // 5. Polar SC/SCL across all N {64..1024} & L {1..8} (including N=1024, L=8 top_in_priv!).
        const uint32_t pcfg[5][3] = {
            {64u, 4u, BM_COMM_CRC_11},   {128u, 2u, BM_COMM_CRC_24C},
            {256u, 4u, BM_COMM_CRC_24C}, {512u, 8u, BM_COMM_CRC_24C},
            {1024u, 8u, BM_COMM_CRC_24C}};
        for (int pi = 0; pi < 5; pi++) {
            const uint32_t N = pcfg[pi][0], L = pcfg[pi][1];
            const bm_comm_crc_kind ck = (bm_comm_crc_kind)pcfg[pi][2];
            const uint32_t B = 8u;
            const size_t nb = N >> 3u;
            id<MTLBuffer> bli = make_shared(dev, (size_t)B * N * 4u);
            id<MTLBuffer> bfz = make_shared(dev, N);
            id<MTLBuffer> buo = make_shared(dev, (size_t)B * nb);
            id<MTLBuffer> bpm = make_shared(dev, (size_t)B * 4u);
            id<MTLBuffer> bcr = make_shared(dev, B);
            CHECK(bm_comm_polar_make_frozen_mask(N, N / 2u,
                                                 (uint8_t *)bfz.contents) ==
                      BM_OK,
                  "fz hw");
            for (size_t i = 0u; i < (size_t)B * N; i++) {
                ((float *)bli.contents)[i] = rng_sym(&seed, 6.0f);
            }
            uint8_t *cu = (uint8_t *)malloc((size_t)B * nb);
            float *cp = (float *)malloc((size_t)B * 4u);
            uint8_t *cc = (uint8_t *)malloc(B);
            bm_comm_polar_params pp = {
                B, N, L,
                pi == 0 ? BM_COMM_POLAR_EXACT_F : BM_COMM_POLAR_MINSUM, ck, 0u,
                0u};
            bm_comm_info cinfo, ginfo;
            CHECK(bm_cpu_comm_polar_decode_f32(
                      (const float *)bli.contents, (const uint8_t *)bfz.contents,
                      cu, cp, cc, &pp, &cinfo) == BM_OK,
                  "cpu polar hw");
            CHECK(bm_gpu_comm_polar_decode_f32(
                      ctx, (__bridge void *)bli, (__bridge void *)bfz,
                      (__bridge void *)buo, (__bridge void *)bpm,
                      (__bridge void *)bcr, &pp, &ginfo) == BM_OK,
                  "gpu polar N=%u L=%u", N, L);
            CHECK(memcmp(buo.contents, cu, (size_t)B * nb) == 0,
                  "gpu polar 0 bit mismatches N=%u L=%u", N, L);
            CHECK(rel_l2_f32_f32((const float *)bpm.contents, cp, B) < 1e-4,
                  "gpu polar pm parity N=%u L=%u", N, L);
            CHECK(memcmp(bcr.contents, cc, B) == 0 &&
                      ginfo.crc_pass_count == cinfo.crc_pass_count,
                  "gpu polar crc parity N=%u L=%u", N, L);
            free(cu);
            free(cp);
            free(cc);
        }

        bm_gpu_comm_free(ctx);
    }
    return 0;
}

static int test_hw_error_codes(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        bm_gpu_comm *ctx = NULL;
        CHECK(bm_gpu_comm_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_COMM_GPU, &ctx, NULL, 0u) == BM_OK,
              "err create");

        // 1. OFDM: NaN -> NONFINITE (1.0f), zero pilot -> RANGE (2.0f).
        id<MTLBuffer> rx = make_shared(dev, 256u * 8u);
        id<MTLBuffer> pr = make_shared(dev, 32u * 8u);
        id<MTLBuffer> eq = make_shared(dev, 256u * 8u);
        id<MTLBuffer> sm = make_shared(dev, 16u);
        memset(rx.contents, 0, rx.length);
        for (uint32_t i = 0u; i < 64u; i++) ((float *)pr.contents)[i] = 1.0f;
        ((float *)rx.contents)[0] = NAN;
        bm_comm_ofdm_params op = {1u, 1u, 256u, 0u, 8u, 0u, BM_COMM_INTERP_LINEAR,
                                  0.01f, 0.0f, 0u, 0u};
        CHECK(bm_gpu_comm_ofdm_rx_f32(ctx, (__bridge void *)rx,
                                      (__bridge void *)pr, (__bridge void *)eq,
                                      NULL, &op, NULL) == BM_ERR_NONFINITE,
              "gpu ofdm nan");
        ((float *)rx.contents)[0] = 0.0f;
        ((float *)pr.contents)[0] = 0.0f;
        ((float *)pr.contents)[1] = 0.0f;
        CHECK(bm_gpu_comm_ofdm_rx_f32(ctx, (__bridge void *)rx,
                                      (__bridge void *)pr, (__bridge void *)eq,
                                      NULL, &op, NULL) == BM_ERR_RANGE,
              "gpu ofdm zero pilot");
        // Verify summary[3] == 2.0f via _encode too!
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_comm_ofdm_rx_f32_encode(
                  ctx, (__bridge void *)cb, (__bridge void *)rx, 0u,
                  (__bridge void *)pr, 0u, (__bridge void *)eq, 0u, NULL, 0u,
                  (__bridge void *)sm, 0u, &op) == BM_OK,
              "enc ofdm err");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(((const float *)sm.contents)[3] == 2.0f, "ofdm sum[3]==2.0f");

        // 2. QAM: zero n0_vec -> RANGE, NaN rx -> NONFINITE.
        id<MTLBuffer> qr = make_shared(dev, 8u * 8u);
        id<MTLBuffer> qn = make_shared(dev, 8u * 4u);
        id<MTLBuffer> ql = make_shared(dev, 8u * 4u * 4u);
        memset(qr.contents, 0, qr.length);
        for (uint32_t i = 0u; i < 8u; i++) ((float *)qn.contents)[i] = 0.1f;
        ((float *)qn.contents)[3] = 0.0f;
        bm_comm_qam_params qp = {8u, 4u, BM_COMM_QAM_LOG_MAP, 0.1f, 0u, 0u};
        CHECK(bm_gpu_comm_qam_demap_f32(ctx, (__bridge void *)qr,
                                        (__bridge void *)qn, (__bridge void *)ql,
                                        &qp, NULL) == BM_ERR_RANGE,
              "gpu qam zero n0");
        ((float *)qn.contents)[3] = 0.1f;
        ((float *)qr.contents)[0] = NAN;
        CHECK(bm_gpu_comm_qam_demap_f32(ctx, (__bridge void *)qr,
                                        (__bridge void *)qn, (__bridge void *)ql,
                                        &qp, NULL) == BM_ERR_NONFINITE,
              "gpu qam nan");

        // 3. MIMO: singular zero H -> RANGE, NaN H -> NONFINITE (both sg8 & small).
        id<MTLBuffer> mH = make_shared(dev, 2u * 8u * 8u * 8u);
        id<MTLBuffer> my = make_shared(dev, 2u * 8u * 8u);
        id<MTLBuffer> mx = make_shared(dev, 2u * 8u * 8u);
        memset(mH.contents, 0, mH.length);
        memset(my.contents, 0, my.length);
        bm_comm_mimo_params mp = {2u, 8u, 8u, 1u, BM_COMM_MIMO_MMSE, 0u, 0.0f,
                                  0u, 0u};
        CHECK(bm_gpu_comm_mimo_detect_f32(ctx, (__bridge void *)mH,
                                          (__bridge void *)my, NULL,
                                          (__bridge void *)mx, NULL, &mp,
                                          NULL) == BM_ERR_RANGE,
              "gpu mimo sg8 singular");
        ((float *)mH.contents)[0] = NAN;
        CHECK(bm_gpu_comm_mimo_detect_f32(ctx, (__bridge void *)mH,
                                          (__bridge void *)my, NULL,
                                          (__bridge void *)mx, NULL, &mp,
                                          NULL) == BM_ERR_NONFINITE,
              "gpu mimo sg8 nan");

        // 4. LDPC: NaN -> NONFINITE.
        bm_comm_ldpc_graph g;
        CHECK(bm_comm_ldpc_make_nr_bg(4u, 8u, 16u, &g) == BM_OK, "bg");
        bm_gpu_comm_ldpc_graph *gg = NULL;
        CHECK(bm_gpu_comm_ldpc_graph_create(ctx, &g, &gg) == BM_OK, "gg");
        id<MTLBuffer> lli = make_shared(dev, 128u * 4u);
        id<MTLBuffer> llo = make_shared(dev, 128u * 4u);
        memset(lli.contents, 0, lli.length);
        ((float *)lli.contents)[5] = INFINITY;
        bm_comm_ldpc_params lp = {1u, 5u, BM_COMM_LDPC_NMS, 0.75f, 0.0f, 64.0f,
                                  0u, 0u};
        CHECK(bm_gpu_comm_ldpc_decode_f32(ctx, gg, (__bridge void *)lli,
                                          (__bridge void *)llo, NULL, NULL,
                                          NULL, &lp, NULL) == BM_ERR_NONFINITE,
              "gpu ldpc inf");
        bm_gpu_comm_ldpc_graph_free(gg);
        bm_comm_ldpc_graph_free(&g);

        // 5. Polar: NaN -> NONFINITE, bad CRC k<=crc_len -> ARG on shared & RANGE on priv.
        id<MTLBuffer> pli = make_shared(dev, 64u * 4u);
        id<MTLBuffer> pfz = make_shared(dev, 64u);
        id<MTLBuffer> puo = make_shared(dev, 8u);
        memset(pli.contents, 0, pli.length);
        memset(pfz.contents, 1, 64u);
        bm_comm_polar_params pp = {1u, 64u, 2u, BM_COMM_POLAR_MINSUM,
                                   BM_COMM_CRC_11, 0u, 0u};
        CHECK(bm_gpu_comm_polar_decode_f32(ctx, (__bridge void *)pli,
                                           (__bridge void *)pfz,
                                           (__bridge void *)puo, NULL, NULL,
                                           &pp, NULL) == BM_ERR_ARG,
              "gpu polar shared k<=11 -> ARG");
        bm_comm_polar_make_frozen_mask(64u, 32u, (uint8_t *)pfz.contents);
        ((float *)pli.contents)[0] = NAN;
        CHECK(bm_gpu_comm_polar_decode_f32(ctx, (__bridge void *)pli,
                                           (__bridge void *)pfz,
                                           (__bridge void *)puo, NULL, NULL,
                                           &pp, NULL) == BM_ERR_NONFINITE,
              "gpu polar nan");

        bm_gpu_comm_free(ctx);
    }
    return 0;
}

static int test_hw_private_matrix(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        bm_gpu_comm *c_cpu = NULL, *c_het = NULL, *c_gpu = NULL, *c_auto = NULL;
        CHECK(bm_gpu_comm_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_COMM_CPU, &c_cpu, NULL, 0u) == BM_OK &&
                  bm_gpu_comm_create((__bridge void *)dev, (__bridge void *)q,
                                     BM_COMM_HETERO, &c_het, NULL, 0u) ==
                      BM_OK &&
                  bm_gpu_comm_create((__bridge void *)dev, (__bridge void *)q,
                                     BM_COMM_GPU, &c_gpu, NULL, 0u) == BM_OK &&
                  bm_gpu_comm_create((__bridge void *)dev, (__bridge void *)q,
                                     BM_COMM_AUTO, &c_auto, NULL, 0u) == BM_OK,
              "priv ctx creates");

        // Minimal 1-item shapes across all 5 pillars!
        // 1. OFDM (1 x 1 x 256)
        {
            bm_comm_ofdm_params p = {1u, 1u, 256u, 0u, 8u, 0u,
                                     BM_COMM_INTERP_LINEAR, 0.05f, 0.0f, 0u, 0u};
            id<MTLBuffer> s_rx = make_shared(dev, 256u * 8u);
            id<MTLBuffer> s_pr = make_shared(dev, 32u * 8u);
            id<MTLBuffer> s_eq = make_shared(dev, 256u * 8u);
            id<MTLBuffer> s_he = make_shared(dev, 256u * 8u);
            for (uint32_t i = 0u; i < 512u; i++) ((float *)s_rx.contents)[i] = 0.25f;
            for (uint32_t i = 0u; i < 64u; i++) ((float *)s_pr.contents)[i] = 1.0f;
            id<MTLBuffer> p_rx = make_priv(dev, 256u * 8u);
            id<MTLBuffer> p_pr = make_priv(dev, 32u * 8u);
            id<MTLBuffer> p_eq = make_priv(dev, 256u * 8u);
            id<MTLBuffer> p_he = make_priv(dev, 256u * 8u);
            CHECK(blit_copy(q, s_rx, 0u, p_rx, 0u, 256u * 8u) == 0 &&
                      blit_copy(q, s_pr, 0u, p_pr, 0u, 32u * 8u) == 0,
                  "blit ofdm");
            // Reject private on EVERY active slot under CPU & HETERO.
            for (int sl = 0; sl < 4; sl++) {
                void *a0 = (__bridge void *)(sl == 0 ? p_rx : s_rx);
                void *a1 = (__bridge void *)(sl == 1 ? p_pr : s_pr);
                void *a2 = (__bridge void *)(sl == 2 ? p_eq : s_eq);
                void *a3 = (__bridge void *)(sl == 3 ? p_he : s_he);
                CHECK(bm_gpu_comm_ofdm_rx_f32(c_cpu, a0, a1, a2, a3, &p, NULL) ==
                          BM_ERR_ARG,
                      "ofdm cpu priv slot %d", sl);
                CHECK(bm_gpu_comm_ofdm_rx_f32(c_het, a0, a1, a2, a3, &p, NULL) ==
                          BM_ERR_ARG,
                      "ofdm het priv slot %d", sl);
            }
            // Succeed with ALL-private buffers on GPU and AUTO (even 1-item!).
            CHECK(bm_gpu_comm_ofdm_rx_f32(c_gpu, (__bridge void *)p_rx,
                                          (__bridge void *)p_pr,
                                          (__bridge void *)p_eq,
                                          (__bridge void *)p_he, &p, NULL) ==
                      BM_OK,
                  "ofdm gpu all-priv");
            CHECK(bm_gpu_comm_ofdm_rx_f32(c_auto, (__bridge void *)p_rx,
                                          (__bridge void *)p_pr,
                                          (__bridge void *)p_eq,
                                          (__bridge void *)p_he, &p, NULL) ==
                      BM_OK,
                  "ofdm auto all-priv 1-item");
        }

        // 2. QAM (1 symbol, 64-QAM)
        {
            bm_comm_qam_params p = {1u, 6u, BM_COMM_QAM_LOG_MAP, 0.1f, 0u, 0u};
            id<MTLBuffer> s0 = make_shared(dev, 8u), s1 = make_shared(dev, 4u),
                          s2 = make_shared(dev, 24u);
            ((float *)s0.contents)[0] = 0.5f;
            ((float *)s0.contents)[1] = -0.3f;
            ((float *)s1.contents)[0] = 0.1f;
            id<MTLBuffer> p0 = make_priv(dev, 8u), p1 = make_priv(dev, 4u),
                          p2 = make_priv(dev, 24u);
            CHECK(blit_copy(q, s0, 0u, p0, 0u, 8u) == 0 &&
                      blit_copy(q, s1, 0u, p1, 0u, 4u) == 0,
                  "blit qam");
            for (int sl = 0; sl < 3; sl++) {
                void *a0 = (__bridge void *)(sl == 0 ? p0 : s0);
                void *a1 = (__bridge void *)(sl == 1 ? p1 : s1);
                void *a2 = (__bridge void *)(sl == 2 ? p2 : s2);
                CHECK(bm_gpu_comm_qam_demap_f32(c_cpu, a0, a1, a2, &p, NULL) ==
                          BM_ERR_ARG,
                      "qam cpu priv slot %d", sl);
                CHECK(bm_gpu_comm_qam_demap_f32(c_het, a0, a1, a2, &p, NULL) ==
                          BM_ERR_ARG,
                      "qam het priv slot %d", sl);
            }
            CHECK(bm_gpu_comm_qam_demap_f32(c_auto, (__bridge void *)p0,
                                            (__bridge void *)p1,
                                            (__bridge void *)p2, &p, NULL) ==
                      BM_OK,
                  "qam auto all-priv 1-item");
        }

        // 3. MIMO (1 subcarrier, 4x4)
        {
            bm_comm_mimo_params p = {1u, 4u, 4u, 1u, BM_COMM_MIMO_MMSE, 0u,
                                     0.1f, 0u, 0u};
            id<MTLBuffer> sH = make_shared(dev, 16u * 8u),
                          sy = make_shared(dev, 4u * 8u),
                          sn = make_shared(dev, 4u),
                          sx = make_shared(dev, 4u * 8u),
                          ss = make_shared(dev, 4u * 4u);
            memset(sH.contents, 0, 128u);
            for (uint32_t d = 0u; d < 4u; d++) ((float *)sH.contents)[(d * 4u + d) * 2u] = 2.0f;
            for (uint32_t i = 0u; i < 8u; i++) ((float *)sy.contents)[i] = 0.5f;
            ((float *)sn.contents)[0] = 0.1f;
            id<MTLBuffer> pH = make_priv(dev, 16u * 8u),
                          py = make_priv(dev, 4u * 8u),
                          pn = make_priv(dev, 4u),
                          px = make_priv(dev, 4u * 8u),
                          ps = make_priv(dev, 4u * 4u);
            CHECK(blit_copy(q, sH, 0u, pH, 0u, 128u) == 0 &&
                      blit_copy(q, sy, 0u, py, 0u, 32u) == 0 &&
                      blit_copy(q, sn, 0u, pn, 0u, 4u) == 0,
                  "blit mimo");
            for (int sl = 0; sl < 5; sl++) {
                void *a0 = (__bridge void *)(sl == 0 ? pH : sH);
                void *a1 = (__bridge void *)(sl == 1 ? py : sy);
                void *a2 = (__bridge void *)(sl == 2 ? pn : sn);
                void *a3 = (__bridge void *)(sl == 3 ? px : sx);
                void *a4 = (__bridge void *)(sl == 4 ? ps : ss);
                CHECK(bm_gpu_comm_mimo_detect_f32(c_cpu, a0, a1, a2, a3, a4, &p,
                                                  NULL) == BM_ERR_ARG,
                      "mimo cpu priv slot %d", sl);
                CHECK(bm_gpu_comm_mimo_detect_f32(c_het, a0, a1, a2, a3, a4, &p,
                                                  NULL) == BM_ERR_ARG,
                      "mimo het priv slot %d", sl);
            }
            CHECK(bm_gpu_comm_mimo_detect_f32(
                      c_auto, (__bridge void *)pH, (__bridge void *)py,
                      (__bridge void *)pn, (__bridge void *)px,
                      (__bridge void *)ps, &p, NULL) == BM_OK,
                  "mimo auto all-priv 1-item");
        }

        // 4. LDPC (1 codeword, 4x8 Z=16)
        {
            bm_comm_ldpc_graph g;
            CHECK(bm_comm_ldpc_make_nr_bg(4u, 8u, 16u, &g) == BM_OK, "bg");
            bm_gpu_comm_ldpc_graph *gg = NULL;
            CHECK(bm_gpu_comm_ldpc_graph_create(c_auto, &g, &gg) == BM_OK, "gg");
            bm_comm_ldpc_params p = {1u, 5u, BM_COMM_LDPC_NMS, 0.75f, 0.0f,
                                     64.0f, 0u, BM_COMM_FLAG_LDPC_EARLY_EXIT};
            id<MTLBuffer> s0 = make_shared(dev, 128u * 4u),
                          s1 = make_shared(dev, 128u * 4u),
                          s2 = make_shared(dev, 16u),
                          s3 = make_shared(dev, 4u), s4 = make_shared(dev, 1u);
            for (uint32_t i = 0u; i < 128u; i++) ((float *)s0.contents)[i] = 5.0f;
            id<MTLBuffer> p0 = make_priv(dev, 128u * 4u),
                          p1 = make_priv(dev, 128u * 4u),
                          p2 = make_priv(dev, 16u),
                          p3 = make_priv(dev, 4u), p4 = make_priv(dev, 1u);
            CHECK(blit_copy(q, s0, 0u, p0, 0u, 128u * 4u) == 0, "blit ldpc");
            for (int sl = 0; sl < 5; sl++) {
                void *a0 = (__bridge void *)(sl == 0 ? p0 : s0);
                void *a1 = (__bridge void *)(sl == 1 ? p1 : s1);
                void *a2 = (__bridge void *)(sl == 2 ? p2 : s2);
                void *a3 = (__bridge void *)(sl == 3 ? p3 : s3);
                void *a4 = (__bridge void *)(sl == 4 ? p4 : s4);
                CHECK(bm_gpu_comm_ldpc_decode_f32(c_cpu, gg, a0, a1, a2, a3, a4,
                                                  &p, NULL) == BM_ERR_ARG,
                      "ldpc cpu priv slot %d", sl);
                CHECK(bm_gpu_comm_ldpc_decode_f32(c_het, gg, a0, a1, a2, a3, a4,
                                                  &p, NULL) == BM_ERR_ARG,
                      "ldpc het priv slot %d", sl);
            }
            CHECK(bm_gpu_comm_ldpc_decode_f32(
                      c_auto, gg, (__bridge void *)p0, (__bridge void *)p1,
                      (__bridge void *)p2, (__bridge void *)p3,
                      (__bridge void *)p4, &p, NULL) == BM_OK,
                  "ldpc auto all-priv 1-item");
            bm_gpu_comm_ldpc_graph_free(gg);
            bm_comm_ldpc_graph_free(&g);
        }

        // 5. Polar (1 codeword, N=64, L=4)
        {
            bm_comm_polar_params p = {1u, 64u, 4u, BM_COMM_POLAR_MINSUM,
                                      BM_COMM_CRC_11, 0u, 0u};
            id<MTLBuffer> s0 = make_shared(dev, 64u * 4u),
                          s1 = make_shared(dev, 64u),
                          s2 = make_shared(dev, 8u), s3 = make_shared(dev, 4u),
                          s4 = make_shared(dev, 1u);
            for (uint32_t i = 0u; i < 64u; i++) ((float *)s0.contents)[i] = 5.0f;
            bm_comm_polar_make_frozen_mask(64u, 32u, (uint8_t *)s1.contents);
            id<MTLBuffer> p0 = make_priv(dev, 64u * 4u),
                          p1 = make_priv(dev, 64u),
                          p2 = make_priv(dev, 8u), p3 = make_priv(dev, 4u),
                          p4 = make_priv(dev, 1u);
            CHECK(blit_copy(q, s0, 0u, p0, 0u, 64u * 4u) == 0 &&
                      blit_copy(q, s1, 0u, p1, 0u, 64u) == 0,
                  "blit polar");
            for (int sl = 0; sl < 5; sl++) {
                void *a0 = (__bridge void *)(sl == 0 ? p0 : s0);
                void *a1 = (__bridge void *)(sl == 1 ? p1 : s1);
                void *a2 = (__bridge void *)(sl == 2 ? p2 : s2);
                void *a3 = (__bridge void *)(sl == 3 ? p3 : s3);
                void *a4 = (__bridge void *)(sl == 4 ? p4 : s4);
                CHECK(bm_gpu_comm_polar_decode_f32(c_cpu, a0, a1, a2, a3, a4,
                                                   &p, NULL) == BM_ERR_ARG,
                      "polar cpu priv slot %d", sl);
                CHECK(bm_gpu_comm_polar_decode_f32(c_het, a0, a1, a2, a3, a4,
                                                   &p, NULL) == BM_ERR_ARG,
                      "polar het priv slot %d", sl);
            }
            CHECK(bm_gpu_comm_polar_decode_f32(
                      c_auto, (__bridge void *)p0, (__bridge void *)p1,
                      (__bridge void *)p2, (__bridge void *)p3,
                      (__bridge void *)p4, &p, NULL) == BM_OK,
                  "polar auto all-priv 1-item");
        }

        bm_gpu_comm_free(c_cpu);
        bm_gpu_comm_free(c_het);
        bm_gpu_comm_free(c_gpu);
        bm_gpu_comm_free(c_auto);
    }
    return 0;
}

static int test_hw_hetero_and_recal(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        bm_gpu_comm *ctx = NULL;
        CHECK(bm_gpu_comm_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_COMM_HETERO, &ctx, NULL, 0u) == BM_OK,
              "het create");
        uint64_t seed = 0x30133ull;

        // 1. Extreme 0.01 / 0.99 splits + 66-call periodic recalibration (info == NULL) on QAM!
        {
            const uint32_t ns = 2051u, bps = 6u;
            id<MTLBuffer> rx = make_shared(dev, (size_t)ns * 8u);
            id<MTLBuffer> lo = make_shared(dev, (size_t)ns * bps * 4u);
            float *ref = (float *)malloc((size_t)ns * bps * 4u);
            for (size_t i = 0u; i < (size_t)ns * 2u; i++) {
                ((float *)rx.contents)[i] = rng_sym(&seed, 1.2f);
            }
            bm_comm_qam_params qp = {ns, bps, BM_COMM_QAM_LOG_MAP, 0.08f, 0u, 0u};
            CHECK(bm_cpu_comm_qam_demap_f32((const float *)rx.contents, NULL,
                                            ref, &qp, NULL) == BM_OK,
                  "het qam cpu");
            for (int si = 0; si < 2; si++) {
                CHECK(bm_gpu_comm_set_split(ctx, si == 0 ? 0.01f : 0.99f) ==
                          BM_OK,
                      "set split");
                bm_comm_info hi;
                CHECK(bm_gpu_comm_qam_demap_f32(ctx, (__bridge void *)rx, NULL,
                                                (__bridge void *)lo, &qp,
                                                &hi) == BM_OK,
                      "het qam extreme");
                CHECK(hi.gpu_items + hi.cpu_items == ns && hi.gpu_items > 0u &&
                          hi.cpu_items > 0u,
                      "het qam both active");
                CHECK(rel_l2_f32_f32((const float *)lo.contents, ref,
                                     (size_t)ns * bps) < 1e-4,
                      "het qam extreme parity");
            }
            // Adaptive 66-call recalibration test with info == NULL!
            CHECK(bm_gpu_comm_set_split(ctx, 0.0f) == BM_OK, "reset split");
            for (int call = 0; call < 66; call++) {
                CHECK(bm_gpu_comm_qam_demap_f32(ctx, (__bridge void *)rx, NULL,
                                                (__bridge void *)lo, &qp,
                                                NULL) == BM_OK,
                      "het qam recal call %d", call);
            }
            CHECK(rel_l2_f32_f32((const float *)lo.contents, ref,
                                 (size_t)ns * bps) < 1e-4,
                  "het qam after 66 calls parity");
            // Switch modulation order on same handle to test shape-key reset!
            qp.bits_per_sym = 8u;
            id<MTLBuffer> lo8 = make_shared(dev, (size_t)ns * 8u * 4u);
            CHECK(bm_gpu_comm_qam_demap_f32(ctx, (__bridge void *)rx, NULL,
                                            (__bridge void *)lo8, &qp,
                                            NULL) == BM_OK,
                  "het qam key switch");
            free(ref);
        }

        // 2. Extreme 0.01 / 0.99 splits across OFDM, MIMO, LDPC, and Polar.
        {
            const uint32_t B = 18u, n = 512u, cp = 32u, sp = 8u, off = 0u;
            const uint32_t np = bm_comm_ofdm_pilot_count(n, sp, off);
            id<MTLBuffer> rx = make_shared(dev, (size_t)B * (n + cp) * 8u);
            id<MTLBuffer> pr = make_shared(dev, (size_t)np * 8u);
            id<MTLBuffer> eq = make_shared(dev, (size_t)B * n * 8u);
            float *ce = (float *)malloc((size_t)B * n * 8u);
            for (size_t i = 0u; i < (size_t)B * (n + cp) * 2u; i++) {
                ((float *)rx.contents)[i] = rng_sym(&seed, 1.0f);
            }
            for (size_t i = 0u; i < (size_t)np * 2u; i++) {
                ((float *)pr.contents)[i] = 0.7f;
            }
            bm_comm_ofdm_params op = {B, 1u, n, cp, sp, off, BM_COMM_INTERP_LINEAR,
                                      0.05f, 0.0f, 0u, 0u};
            CHECK(bm_cpu_comm_ofdm_rx_f32((const float *)rx.contents,
                                          (const float *)pr.contents, ce, NULL,
                                          &op, NULL) == BM_OK,
                  "het ofdm ref");
            for (int si = 0; si < 2; si++) {
                CHECK(bm_gpu_comm_set_split(ctx, si == 0 ? 0.01f : 0.99f) ==
                          BM_OK,
                      "ofdm sp");
                CHECK(bm_gpu_comm_ofdm_rx_f32(ctx, (__bridge void *)rx,
                                              (__bridge void *)pr,
                                              (__bridge void *)eq, NULL, &op,
                                              NULL) == BM_OK,
                      "het ofdm");
                CHECK(rel_l2_f32_f32((const float *)eq.contents, ce,
                                     (size_t)B * n * 2u) < 1e-4,
                      "het ofdm parity");
            }
            free(ce);
        }

        {
            const uint32_t nsc = 129u, nr = 8u, nt = 8u;
            id<MTLBuffer> H = make_shared(dev, (size_t)nsc * nr * nt * 8u);
            id<MTLBuffer> y = make_shared(dev, (size_t)nsc * nr * 8u);
            id<MTLBuffer> x = make_shared(dev, (size_t)nsc * nt * 8u);
            id<MTLBuffer> s = make_shared(dev, (size_t)nsc * nt * 4u);
            float *cx = (float *)malloc((size_t)nsc * nt * 8u);
            float *cs = (float *)malloc((size_t)nsc * nt * 4u);
            for (uint32_t sc = 0u; sc < nsc; sc++) {
                for (uint32_t r = 0u; r < nr; r++) {
                    for (uint32_t c = 0u; c < nt; c++) {
                        ((float *)H.contents)[((size_t)sc * nr * nt + r * nt + c) * 2u] =
                            rng_sym(&seed, 0.3f) + (r == c ? 2.5f : 0.0f);
                        ((float *)H.contents)[((size_t)sc * nr * nt + r * nt + c) * 2u + 1u] =
                            rng_sym(&seed, 0.3f);
                    }
                }
                for (uint32_t i = 0u; i < nr * 2u; i++) {
                    ((float *)y.contents)[(size_t)sc * nr * 2u + i] =
                        rng_sym(&seed, 1.0f);
                }
            }
            bm_comm_mimo_params mp = {nsc, nr, nt, 1u, BM_COMM_MIMO_MMSE, 0u,
                                      0.08f, 0u, 0u};
            CHECK(bm_cpu_comm_mimo_detect_f32((const float *)H.contents,
                                              (const float *)y.contents, NULL,
                                              cx, cs, &mp, NULL) == BM_OK,
                  "het mimo ref");
            for (int si = 0; si < 2; si++) {
                CHECK(bm_gpu_comm_set_split(ctx, si == 0 ? 0.01f : 0.99f) ==
                          BM_OK,
                      "mimo sp");
                CHECK(bm_gpu_comm_mimo_detect_f32(
                          ctx, (__bridge void *)H, (__bridge void *)y, NULL,
                          (__bridge void *)x, (__bridge void *)s, &mp, NULL) ==
                          BM_OK,
                      "het mimo");
                CHECK(rel_l2_f32_f32((const float *)x.contents, cx,
                                     (size_t)nsc * nt * 2u) < 1e-4 &&
                          rel_l2_f32_f32((const float *)s.contents, cs,
                                         (size_t)nsc * nt) < 1e-4,
                      "het mimo parity");
            }
            free(cx);
            free(cs);
        }

        // LDPC & Polar HETERO (0.01 and 0.99 with converged_out/crc_pass_out)
        {
            bm_comm_ldpc_graph g;
            CHECK(bm_comm_ldpc_make_nr_bg(8u, 16u, 64u, &g) == BM_OK, "bg");
            bm_gpu_comm_ldpc_graph *gg = NULL;
            CHECK(bm_gpu_comm_ldpc_graph_create(ctx, &g, &gg) == BM_OK, "gg");
            const uint32_t B = 256u, nc = 16u * 64u;
            const size_t nb = nc >> 3u;
            id<MTLBuffer> li = make_shared(dev, (size_t)B * nc * 4u);
            id<MTLBuffer> lo = make_shared(dev, (size_t)B * nc * 4u);
            id<MTLBuffer> bo = make_shared(dev, (size_t)B * nb);
            id<MTLBuffer> cv = make_shared(dev, B);
            for (size_t i = 0u; i < (size_t)B * nc; i++) {
                ((float *)li.contents)[i] = 3.5f + rng_sym(&seed, 0.5f);
            }
            float *clo = (float *)malloc((size_t)B * nc * 4u);
            uint8_t *cbo = (uint8_t *)malloc((size_t)B * nb);
            bm_comm_ldpc_params lp = {B, 8u, BM_COMM_LDPC_NMS, 0.75f, 0.0f,
                                      64.0f, 0u, BM_COMM_FLAG_LDPC_EARLY_EXIT};
            CHECK(bm_cpu_comm_ldpc_decode_f32(&g, (const float *)li.contents,
                                              clo, cbo, NULL, NULL, &lp,
                                              NULL) == BM_OK,
                  "het ldpc ref");
            for (int si = 0; si < 2; si++) {
                CHECK(bm_gpu_comm_set_split(ctx, si == 0 ? 0.01f : 0.99f) ==
                          BM_OK,
                      "ldpc sp");
                CHECK(bm_gpu_comm_ldpc_decode_f32(
                          ctx, gg, (__bridge void *)li, (__bridge void *)lo,
                          (__bridge void *)bo, NULL, (__bridge void *)cv, &lp,
                          NULL) == BM_OK,
                      "het ldpc");
                CHECK(memcmp(bo.contents, cbo, (size_t)B * nb) == 0 &&
                          rel_l2_f32_f32((const float *)lo.contents, clo,
                                         (size_t)B * nc) < 1e-4,
                      "het ldpc parity");
            }
            free(clo);
            free(cbo);
            bm_gpu_comm_ldpc_graph_free(gg);
            bm_comm_ldpc_graph_free(&g);
        }

        {
            const uint32_t B = 256u, N = 256u, L = 4u;
            const size_t nb = N >> 3u;
            id<MTLBuffer> li = make_shared(dev, (size_t)B * N * 4u);
            id<MTLBuffer> fz = make_shared(dev, N);
            id<MTLBuffer> uo = make_shared(dev, (size_t)B * nb);
            id<MTLBuffer> pm = make_shared(dev, (size_t)B * 4u);
            id<MTLBuffer> cr = make_shared(dev, B);
            bm_comm_polar_make_frozen_mask(N, 128u, (uint8_t *)fz.contents);
            for (size_t i = 0u; i < (size_t)B * N; i++) {
                ((float *)li.contents)[i] = rng_sym(&seed, 5.0f);
            }
            uint8_t *cu = (uint8_t *)malloc((size_t)B * nb);
            float *cp = (float *)malloc((size_t)B * 4u);
            bm_comm_polar_params pp = {B, N, L, BM_COMM_POLAR_MINSUM,
                                       BM_COMM_CRC_24C, 0u, 0u};
            CHECK(bm_cpu_comm_polar_decode_f32(
                      (const float *)li.contents, (const uint8_t *)fz.contents,
                      cu, cp, NULL, &pp, NULL) == BM_OK,
                  "het polar ref");
            for (int si = 0; si < 2; si++) {
                CHECK(bm_gpu_comm_set_split(ctx, si == 0 ? 0.01f : 0.99f) ==
                          BM_OK,
                      "polar sp");
                CHECK(bm_gpu_comm_polar_decode_f32(
                          ctx, (__bridge void *)li, (__bridge void *)fz,
                          (__bridge void *)uo, (__bridge void *)pm,
                          (__bridge void *)cr, &pp, NULL) == BM_OK,
                      "het polar");
                CHECK(memcmp(uo.contents, cu, (size_t)B * nb) == 0 &&
                          rel_l2_f32_f32((const float *)pm.contents, cp, B) <
                              1e-4,
                      "het polar parity");
            }
            free(cu);
            free(cp);
        }

        bm_gpu_comm_free(ctx);
    }
    return 0;
}

static int verify_canaries(id<MTLBuffer> buf, size_t off, size_t doc_bytes,
                           const char *label)
{
    const uint8_t *p = (const uint8_t *)buf.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) {
            fprintf(stderr, "canary prefix corrupt on %s at %zu (0x%02x)\n",
                    label, i, p[i]);
            return 1;
        }
    }
    for (size_t i = off + doc_bytes; i < buf.length; i++) {
        if (p[i] != 0xA5u) {
            fprintf(stderr, "canary suffix corrupt on %s at %zu (0x%02x)\n",
                    label, i, p[i]);
            return 1;
        }
    }
    return 0;
}

static int test_hw_single_cb_canaries(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        bm_gpu_comm *ctx = NULL;
        CHECK(bm_gpu_comm_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_COMM_GPU, &ctx, NULL, 0u) == BM_OK,
              "cb create");
        const size_t off4 = 4u, off1 = 1u, tail = 64u;
        uint64_t seed = 0x40133ull;

        // 1. OFDM (2 x 1 x 256, cp=16) at off4 = 4u.
        bm_comm_ofdm_params op = {2u, 1u, 256u, 16u, 8u, 0u,
                                  BM_COMM_INTERP_WIENER, 0.05f, 0.0f, 0u, 0u};
        const size_t o_eq_b = 2u * 256u * 8u;
        id<MTLBuffer> o_rx = make_shared(dev, off4 + 2u * 272u * 8u + tail);
        id<MTLBuffer> o_pr = make_shared(dev, off4 + 32u * 8u + tail);
        id<MTLBuffer> o_eq = make_shared(dev, off4 + o_eq_b + tail);
        id<MTLBuffer> o_he = make_shared(dev, off4 + o_eq_b + tail);
        id<MTLBuffer> o_sm = make_shared(dev, off4 + 16u + tail);
        memset(o_eq.contents, 0xA5, o_eq.length);
        memset(o_he.contents, 0xA5, o_he.length);
        memset(o_sm.contents, 0xA5, o_sm.length);
        for (size_t i = 0u; i < 2u * 272u * 2u; i++) {
            ((float *)((uint8_t *)o_rx.contents + off4))[i] = rng_sym(&seed, 1.0f);
        }
        for (size_t i = 0u; i < 64u; i++) {
            ((float *)((uint8_t *)o_pr.contents + off4))[i] = 0.7f;
        }

        // 2. QAM (chained directly on o_eq at off4 = 4u -> 512 symbols, 16-QAM).
        bm_comm_qam_params qp = {512u, 4u, BM_COMM_QAM_LOG_MAP, 0.1f, 0u, 0u};
        const size_t q_lo_b = 512u * 4u * 4u;
        id<MTLBuffer> q_lo = make_shared(dev, off4 + q_lo_b + tail);
        id<MTLBuffer> q_sm = make_shared(dev, off4 + 16u + tail);
        memset(q_lo.contents, 0xA5, q_lo.length);
        memset(q_sm.contents, 0xA5, q_sm.length);

        // 3. MIMO (16 x 8 x 8 MMSE at off4 = 4u).
        bm_comm_mimo_params mp = {16u, 8u, 8u, 1u, BM_COMM_MIMO_MMSE, 0u,
                                  0.08f, 0u, 0u};
        const size_t m_xb = 16u * 8u * 8u, m_sb = 16u * 8u * 4u;
        id<MTLBuffer> m_H = make_shared(dev, off4 + 16u * 64u * 8u + tail);
        id<MTLBuffer> m_y = make_shared(dev, off4 + 16u * 8u * 8u + tail);
        id<MTLBuffer> m_x = make_shared(dev, off4 + m_xb + tail);
        id<MTLBuffer> m_s = make_shared(dev, off4 + m_sb + tail);
        id<MTLBuffer> m_sm = make_shared(dev, off4 + 16u + tail);
        memset(m_x.contents, 0xA5, m_x.length);
        memset(m_s.contents, 0xA5, m_s.length);
        memset(m_sm.contents, 0xA5, m_sm.length);
        float *mHp = (float *)((uint8_t *)m_H.contents + off4);
        float *myp = (float *)((uint8_t *)m_y.contents + off4);
        for (uint32_t sc = 0u; sc < 16u; sc++) {
            for (uint32_t r = 0u; r < 8u; r++) {
                for (uint32_t c = 0u; c < 8u; c++) {
                    mHp[(sc * 64u + r * 8u + c) * 2u] =
                        rng_sym(&seed, 0.3f) + (r == c ? 2.5f : 0.0f);
                    mHp[(sc * 64u + r * 8u + c) * 2u + 1u] = rng_sym(&seed, 0.3f);
                }
            }
            for (uint32_t i = 0u; i < 16u; i++) myp[sc * 16u + i] = rng_sym(&seed, 1.0f);
        }

        // 4. LDPC (2 codewords, 6x12 Z=16) at off4 / off1.
        bm_comm_ldpc_graph g;
        CHECK(bm_comm_ldpc_make_nr_bg(6u, 12u, 16u, &g) == BM_OK, "cb bg");
        bm_gpu_comm_ldpc_graph *gg = NULL;
        CHECK(bm_gpu_comm_ldpc_graph_create(ctx, &g, &gg) == BM_OK, "cb gg");
        bm_comm_ldpc_params lp = {2u, 10u, BM_COMM_LDPC_NMS, 0.75f, 0.0f, 64.0f,
                                  0u, BM_COMM_FLAG_LDPC_EARLY_EXIT};
        const size_t l_lb = 2u * 192u * 4u, l_bb = 2u * 24u, l_ib = 8u,
                     l_cb = 2u;
        id<MTLBuffer> l_li = make_shared(dev, off4 + l_lb + tail);
        id<MTLBuffer> l_lo = make_shared(dev, off4 + l_lb + tail);
        id<MTLBuffer> l_bo = make_shared(dev, off1 + l_bb + tail);
        id<MTLBuffer> l_it = make_shared(dev, off4 + l_ib + tail);
        id<MTLBuffer> l_cv = make_shared(dev, off1 + l_cb + tail);
        id<MTLBuffer> l_sm = make_shared(dev, off4 + 16u + tail);
        memset(l_lo.contents, 0xA5, l_lo.length);
        memset(l_bo.contents, 0xA5, l_bo.length);
        memset(l_it.contents, 0xA5, l_it.length);
        memset(l_cv.contents, 0xA5, l_cv.length);
        memset(l_sm.contents, 0xA5, l_sm.length);
        for (size_t i = 0u; i < 384u; i++) {
            ((float *)((uint8_t *)l_li.contents + off4))[i] = 4.0f;
        }

        // 5. Polar (4 codewords, N=128, L=4, CRC-24C) at off4 / off1.
        bm_comm_polar_params pp = {4u, 128u, 4u, BM_COMM_POLAR_MINSUM,
                                   BM_COMM_CRC_24C, 0u, 0u};
        const size_t p_ub = 4u * 16u, p_pb = 16u, p_cb = 4u;
        id<MTLBuffer> p_li = make_shared(dev, off4 + 4u * 128u * 4u + tail);
        id<MTLBuffer> p_fz = make_shared(dev, off1 + 128u + tail);
        id<MTLBuffer> p_uo = make_shared(dev, off1 + p_ub + tail);
        id<MTLBuffer> p_pm = make_shared(dev, off4 + p_pb + tail);
        id<MTLBuffer> p_cr = make_shared(dev, off1 + p_cb + tail);
        id<MTLBuffer> p_sm = make_shared(dev, off4 + 16u + tail);
        memset(p_uo.contents, 0xA5, p_uo.length);
        memset(p_pm.contents, 0xA5, p_pm.length);
        memset(p_cr.contents, 0xA5, p_cr.length);
        memset(p_sm.contents, 0xA5, p_sm.length);
        bm_comm_polar_make_frozen_mask(128u, 64u,
                                       (uint8_t *)p_fz.contents + off1);
        for (size_t i = 0u; i < 512u; i++) {
            ((float *)((uint8_t *)p_li.contents + off4))[i] = rng_sym(&seed, 5.0f);
        }

        // Chain ALL 5 _encode calls into ONE SINGLE MTLCommandBuffer!
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_comm_ofdm_rx_f32_encode(
                  ctx, (__bridge void *)cb, (__bridge void *)o_rx, off4,
                  (__bridge void *)o_pr, off4, (__bridge void *)o_eq, off4,
                  (__bridge void *)o_he, off4, (__bridge void *)o_sm, off4,
                  &op) == BM_OK,
              "enc ofdm");
        CHECK(bm_gpu_comm_qam_demap_f32_encode(
                  ctx, (__bridge void *)cb, (__bridge void *)o_eq, off4, NULL,
                  0u, (__bridge void *)q_lo, off4, (__bridge void *)q_sm, off4,
                  &qp) == BM_OK,
              "enc qam");
        CHECK(bm_gpu_comm_mimo_detect_f32_encode(
                  ctx, (__bridge void *)cb, (__bridge void *)m_H, off4,
                  (__bridge void *)m_y, off4, NULL, 0u, (__bridge void *)m_x,
                  off4, (__bridge void *)m_s, off4, (__bridge void *)m_sm, off4,
                  &mp) == BM_OK,
              "enc mimo");
        CHECK(bm_gpu_comm_ldpc_decode_f32_encode(
                  ctx, (__bridge void *)cb, gg, (__bridge void *)l_li, off4,
                  (__bridge void *)l_lo, off4, (__bridge void *)l_bo, off1,
                  (__bridge void *)l_it, off4, (__bridge void *)l_cv, off1,
                  (__bridge void *)l_sm, off4, &lp) == BM_OK,
              "enc ldpc");
        CHECK(bm_gpu_comm_polar_decode_f32_encode(
                  ctx, (__bridge void *)cb, (__bridge void *)p_li, off4,
                  (__bridge void *)p_fz, off1, (__bridge void *)p_uo, off1,
                  (__bridge void *)p_pm, off4, (__bridge void *)p_cr, off1,
                  (__bridge void *)p_sm, off4, &pp) == BM_OK,
              "enc polar");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "single cb ok");

        // Verify ZERO corrupted 0xA5 canary bytes across ALL 17 output buffers!
        CHECK(verify_canaries(o_eq, off4, o_eq_b, "o_eq") == 0 &&
                  verify_canaries(o_he, off4, o_eq_b, "o_he") == 0 &&
                  verify_canaries(o_sm, off4, 16u, "o_sm") == 0 &&
                  verify_canaries(q_lo, off4, q_lo_b, "q_lo") == 0 &&
                  verify_canaries(q_sm, off4, 16u, "q_sm") == 0 &&
                  verify_canaries(m_x, off4, m_xb, "m_x") == 0 &&
                  verify_canaries(m_s, off4, m_sb, "m_s") == 0 &&
                  verify_canaries(m_sm, off4, 16u, "m_sm") == 0 &&
                  verify_canaries(l_lo, off4, l_lb, "l_lo") == 0 &&
                  verify_canaries(l_bo, off1, l_bb, "l_bo") == 0 &&
                  verify_canaries(l_it, off4, l_ib, "l_it") == 0 &&
                  verify_canaries(l_cv, off1, l_cb, "l_cv") == 0 &&
                  verify_canaries(l_sm, off4, 16u, "l_sm") == 0 &&
                  verify_canaries(p_uo, off1, p_ub, "p_uo") == 0 &&
                  verify_canaries(p_pm, off4, p_pb, "p_pm") == 0 &&
                  verify_canaries(p_cr, off1, p_cb, "p_cr") == 0 &&
                  verify_canaries(p_sm, off4, 16u, "p_sm") == 0,
              "canaries intact");

        // Verify numerical parity on off4 MIMO output.
        float cx[16 * 8 * 2], cs[16 * 8];
        CHECK(bm_cpu_comm_mimo_detect_f32(mHp, myp, NULL, cx, cs, &mp, NULL) ==
                  BM_OK,
              "cb mimo cpu");
        CHECK(rel_l2_f32_f32((const float *)((const uint8_t *)m_x.contents + off4),
                             cx, 16u * 8u * 2u) < 1e-4,
              "cb off4 mimo parity");

        bm_gpu_comm_ldpc_graph_free(gg);
        bm_comm_ldpc_graph_free(&g);
        bm_gpu_comm_free(ctx);
    }
    return 0;
}

typedef struct hw_tsan_arg {
    bm_gpu_comm *ctx;
    void *dev;
    void *queue;
    uint32_t tid;
    int fail;
} hw_tsan_arg;

static void *hw_tsan_worker(void *arg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)arg;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)a->dev;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)a->queue;
        uint64_t s = 0x77133ull + a->tid * 131u;
        const uint32_t ns = 256u, bps = 6u;
        id<MTLBuffer> rx = make_shared(dev, (size_t)ns * 8u);
        id<MTLBuffer> lo = make_shared(dev, (size_t)ns * bps * 4u);
        for (size_t i = 0u; i < (size_t)ns * 2u; i++) {
            ((float *)rx.contents)[i] = rng_sym(&s, 1.0f);
        }
        bm_comm_qam_params qp = {ns, bps, BM_COMM_QAM_LOG_MAP, 0.1f, 2u, 0u};

        const uint32_t N = 128u, B = 8u;
        id<MTLBuffer> pli = make_shared(dev, (size_t)B * N * 4u);
        id<MTLBuffer> pfz = make_shared(dev, N);
        id<MTLBuffer> puo = make_shared(dev, (size_t)B * (N >> 3u));
        bm_comm_polar_make_frozen_mask(N, 64u, (uint8_t *)pfz.contents);
        for (size_t i = 0u; i < (size_t)B * N; i++) {
            ((float *)pli.contents)[i] = rng_sym(&s, 4.0f);
        }
        bm_comm_polar_params pp = {B, N, 4u, BM_COMM_POLAR_MINSUM,
                                   BM_COMM_CRC_24C, 2u, 0u};

        for (int it = 0; it < 4; it++) {
            if ((a->tid & 1u) == 0u) {
                if (bm_gpu_comm_qam_demap_f32(a->ctx, (__bridge void *)rx, NULL,
                                              (__bridge void *)lo, &qp,
                                              NULL) != BM_OK ||
                    bm_gpu_comm_polar_decode_f32(
                        a->ctx, (__bridge void *)pli, (__bridge void *)pfz,
                        (__bridge void *)puo, NULL, NULL, &pp, NULL) != BM_OK) {
                    a->fail = 1;
                    return NULL;
                }
            } else {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                if (bm_gpu_comm_qam_demap_f32_encode(
                        a->ctx, (__bridge void *)cb, (__bridge void *)rx, 0u,
                        NULL, 0u, (__bridge void *)lo, 0u, NULL, 0u, &qp) !=
                        BM_OK ||
                    bm_gpu_comm_polar_decode_f32_encode(
                        a->ctx, (__bridge void *)cb, (__bridge void *)pli, 0u,
                        (__bridge void *)pfz, 0u, (__bridge void *)puo, 0u,
                        NULL, 0u, NULL, 0u, NULL, 0u, &pp) != BM_OK) {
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
    }
    return NULL;
}

static int test_hw_tsan_stress(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        bm_gpu_comm *ctx = NULL;
        CHECK(bm_gpu_comm_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_COMM_HETERO, &ctx, NULL, 0u) == BM_OK,
              "tsan hw create");
        pthread_t th[4];
        hw_tsan_arg args[4];
        for (uint32_t i = 0u; i < 4u; i++) {
            args[i].ctx = ctx;
            args[i].dev = (__bridge void *)dev;
            args[i].queue = (__bridge void *)q;
            args[i].tid = i;
            args[i].fail = 0;
            CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0,
                  "pthread_create hw");
        }
        for (uint32_t i = 0u; i < 4u; i++) {
            pthread_join(th[i], NULL);
            CHECK(args[i].fail == 0, "hw tsan thread %u failed", i);
        }
        bm_gpu_comm_free(ctx);
    }
    return 0;
}

int main(int argc, char **argv)
{
    const int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        RUN(test_validation);
        RUN(test_cpu_ofdm);
        RUN(test_cpu_qam);
        RUN(test_cpu_mimo);
        RUN(test_cpu_ldpc);
        RUN(test_cpu_polar);
        RUN(test_cpu_tsan_stress);
        printf("test_comm (CPU): ALL PASSED\n");
    } else {
        RUN(test_hw_gpu_parity);
        RUN(test_hw_error_codes);
        RUN(test_hw_private_matrix);
        RUN(test_hw_hetero_and_recal);
        RUN(test_hw_single_cb_canaries);
        RUN(test_hw_tsan_stress);
        printf("test_comm (hw): ALL PASSED\n");
    }
    return g_fails == 0 ? 0 : 1;
}
