// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <baremetal/rf.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TEST_PI 3.14159265358979323846264338327950288
#define TEST_TWO_PI 6.28318530717958647692528676655900576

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
        if (fn() != 0) {                                                       \
            fprintf(stderr, "  -> test %s failed\n", #fn);                     \
            return 1;                                                          \
        }                                                                      \
    } while (0)

static uint64_t rng_next(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static double rng_u01(uint64_t *s)
{
    return (double)(rng_next(s) >> 11) * 0x1.0p-53;
}

static float rng_sym(uint64_t *s, float scale)
{
    return (float)((2.0 * rng_u01(s) - 1.0) * (double)scale);
}

static void rng_gauss2(uint64_t *s, double *g0, double *g1)
{
    double u1 = rng_u01(s);
    if (u1 < 1e-12) u1 = 1e-12;
    double u2 = rng_u01(s);
    double r = sqrt(-2.0 * log(u1));
    *g0 = r * cos(TEST_TWO_PI * u2);
    *g1 = r * sin(TEST_TWO_PI * u2);
}

static double rel_l2_f32_f64(const float *a, const double *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    if (den < 1e-30) return sqrt(num);
    return sqrt(num / den);
}

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    if (den < 1e-30) return sqrt(num);
    return sqrt(num / den);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Implementations (All 6 Operations)
// ---------------------------------------------------------------------------

static void ref_window_f64(double *w, uint32_t len, bm_rf_window kind)
{
    if (kind == BM_RF_WIN_RECT || len <= 1u) {
        for (uint32_t i = 0u; i < len; i++) w[i] = 1.0;
        return;
    }
    const double inv_l = 1.0 / (double)len;
    if (kind == BM_RF_WIN_HANN) {
        for (uint32_t i = 0u; i < len; i++)
            w[i] = 0.5 - 0.5 * cos(TEST_TWO_PI * (double)i * inv_l);
    } else if (kind == BM_RF_WIN_HAMMING) {
        for (uint32_t i = 0u; i < len; i++)
            w[i] = 0.54 - 0.46 * cos(TEST_TWO_PI * (double)i * inv_l);
    } else if (kind == BM_RF_WIN_BLACKMAN) {
        for (uint32_t i = 0u; i < len; i++) {
            double ph = TEST_TWO_PI * (double)i * inv_l;
            w[i] = 0.42 - 0.5 * cos(ph) + 0.08 * cos(2.0 * ph);
        }
    } else {
        const double B = pow(10.0, 35.0 / 20.0);
        const double A = acosh(B) / TEST_PI;
        const double s2 = 16.0 / (A * A + 12.25);
        double F[3];
        for (int m = 1; m <= 3; m++) {
            double num = 1.0, den = 1.0, m2 = (double)(m * m);
            for (int n = 1; n <= 3; n++) {
                double zn = (double)n - 0.5;
                num *= (1.0 - m2 / (s2 * (A * A + zn * zn)));
                if (n != m) den *= (1.0 - m2 / (double)(n * n));
            }
            F[m - 1] = ((m & 1) ? 0.5 : -0.5) * (num / den);
        }
        const double ipk = 1.0 / (1.0 + 2.0 * (F[0] + F[1] + F[2]));
        for (uint32_t i = 0u; i < len; i++) {
            double ph = TEST_TWO_PI * ((double)i + 0.5) * inv_l;
            w[i] = (1.0 + 2.0 * (-F[0] * cos(ph) + F[1] * cos(2.0 * ph) -
                                 F[2] * cos(3.0 * ph))) *
                   ipk;
        }
    }
}

// Pure-double radix-2 Cooley-Tukey FFT (completely independent of Stockham).
static void ref_fft_f64(double *re, double *im, uint32_t n, int inv)
{
    uint32_t j = 0u;
    for (uint32_t i = 1u; i < n; i++) {
        uint32_t bit = n >> 1u;
        while (j & bit) {
            j ^= bit;
            bit >>= 1u;
        }
        j ^= bit;
        if (i < j) {
            double tr = re[i]; re[i] = re[j]; re[j] = tr;
            double ti = im[i]; im[i] = im[j]; im[j] = ti;
        }
    }
    const double sign = inv ? 1.0 : -1.0;
    for (uint32_t len = 2u; len <= n; len <<= 1u) {
        const uint32_t half = len >> 1u;
        const double ang = sign * TEST_TWO_PI / (double)len;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t k = 0u; k < half; k++) {
                const double wr = cos(ang * (double)k);
                const double wi = sin(ang * (double)k);
                const double ur = re[i + k], ui = im[i + k];
                const double vr = re[i + k + half], vi = im[i + k + half];
                const double tr = vr * wr - vi * wi;
                const double ti = vr * wi + vi * wr;
                re[i + k] = ur + tr;
                im[i + k] = ui + ti;
                re[i + k + half] = ur - tr;
                im[i + k + half] = ui - ti;
            }
        }
    }
    if (inv) {
        const double inv_n = 1.0 / (double)n;
        for (uint32_t i = 0u; i < n; i++) {
            re[i] *= inv_n;
            im[i] *= inv_n;
        }
    }
}

static void ref_pulse_compress_f64(const float *x, const float *ref,
                                   double *out,
                                   const bm_rf_pulse_compress_params *P)
{
    const uint32_t need = P->n_samples > P->ref_len ? P->n_samples : P->ref_len;
    const uint32_t nf = P->n_fft == 0u ? bm_rf_next_pow2(need, BM_RF_MIN_FFT)
                                       : P->n_fft;
    const uint32_t ol = P->out_len == 0u ? P->n_samples : P->out_len;
    double *hr = (double *)calloc(nf, sizeof(double));
    double *hi = (double *)calloc(nf, sizeof(double));
    double *xr = (double *)calloc(nf, sizeof(double));
    double *xi = (double *)calloc(nf, sizeof(double));
    double *win = (double *)calloc(P->n_samples, sizeof(double));
    ref_window_f64(win, P->n_samples, P->window);
    for (uint32_t i = 0u; i < P->ref_len; i++) {
        hr[i] = ref[2u * i];
        hi[i] = ref[2u * i + 1u];
    }
    if ((P->flags & BM_RF_FLAG_REF_IS_SPECTRUM) == 0u) {
        ref_fft_f64(hr, hi, nf, 0);
    }
    for (uint32_t b = 0u; b < P->batch; b++) {
        memset(xr, 0, nf * sizeof(double));
        memset(xi, 0, nf * sizeof(double));
        for (uint32_t i = 0u; i < P->n_samples; i++) {
            xr[i] = (double)x[((size_t)b * P->n_samples + i) * 2u] * win[i];
            xi[i] = (double)x[((size_t)b * P->n_samples + i) * 2u + 1u] * win[i];
        }
        ref_fft_f64(xr, xi, nf, 0);
        for (uint32_t k = 0u; k < nf; k++) {
            double r = xr[k] * hr[k] + xi[k] * hi[k];
            double im = xi[k] * hr[k] - xr[k] * hi[k];
            xr[k] = r;
            xi[k] = im;
        }
        ref_fft_f64(xr, xi, nf, 1);
        for (uint32_t i = 0u; i < ol; i++) {
            out[((size_t)b * ol + i) * 2u] = xr[i];
            out[((size_t)b * ol + i) * 2u + 1u] = xi[i];
        }
    }
    free(hr); free(hi); free(xr); free(xi); free(win);
}

static void ref_range_doppler_f64(const float *cpi, const float *ref,
                                  double *out,
                                  const bm_rf_range_doppler_params *P)
{
    const int skip_pc = (P->flags & BM_RF_FLAG_SKIP_PULSE_COMPRESS) != 0u;
    const uint32_t nr = P->n_range == 0u ? P->n_samples : P->n_range;
    const uint32_t nd = P->n_doppler == 0u
                            ? bm_rf_next_pow2(P->n_pulses, BM_RF_MIN_FFT)
                            : P->n_doppler;
    const uint32_t half_d = (P->flags & BM_RF_FLAG_DOPPLER_SHIFT) ? (nd >> 1u) : 0u;
    const double lf = P->log_floor > 0.0f ? (double)P->log_floor : 1e-12;
    uint32_t nfr = 16u;
    if (!skip_pc) {
        uint32_t need = P->n_samples > P->ref_len ? P->n_samples : P->ref_len;
        nfr = P->n_fft_range == 0u ? bm_rf_next_pow2(need, BM_RF_MIN_FFT)
                                   : P->n_fft_range;
    }
    double *wf = (double *)calloc(P->n_samples, sizeof(double));
    double *ws = (double *)calloc(P->n_pulses, sizeof(double));
    ref_window_f64(wf, P->n_samples, P->fast_window);
    ref_window_f64(ws, P->n_pulses, P->slow_window);
    double *hr = (double *)calloc(nfr, sizeof(double));
    double *hi = (double *)calloc(nfr, sizeof(double));
    if (!skip_pc) {
        for (uint32_t i = 0u; i < P->ref_len; i++) {
            hr[i] = ref[2u * i];
            hi[i] = ref[2u * i + 1u];
        }
        if ((P->flags & BM_RF_FLAG_REF_IS_SPECTRUM) == 0u)
            ref_fft_f64(hr, hi, nfr, 0);
    }
    const size_t map_el = (size_t)nd * nr;
    double *coh_r = (double *)calloc(map_el, sizeof(double));
    double *coh_i = (double *)calloc(map_el, sizeof(double));
    double *noncoh = (double *)calloc(map_el, sizeof(double));
    double *pc_r = (double *)calloc((size_t)P->n_pulses * nr, sizeof(double));
    double *pc_i = (double *)calloc((size_t)P->n_pulses * nr, sizeof(double));
    const uint32_t mx = nfr > nd ? nfr : nd;
    double *tr = (double *)calloc(mx, sizeof(double));
    double *ti = (double *)calloc(mx, sizeof(double));

    for (uint32_t rx = 0u; rx < P->n_rx; rx++) {
        for (uint32_t p = 0u; p < P->n_pulses; p++) {
            const float *xp =
                cpi + ((size_t)rx * P->n_pulses + p) * P->n_samples * 2u;
            if (skip_pc) {
                for (uint32_t s = 0u; s < nr; s++) {
                    pc_r[(size_t)p * nr + s] = xp[2u * s] * wf[s];
                    pc_i[(size_t)p * nr + s] = xp[2u * s + 1u] * wf[s];
                }
            } else {
                memset(tr, 0, nfr * sizeof(double));
                memset(ti, 0, nfr * sizeof(double));
                for (uint32_t s = 0u; s < P->n_samples; s++) {
                    tr[s] = xp[2u * s] * wf[s];
                    ti[s] = xp[2u * s + 1u] * wf[s];
                }
                ref_fft_f64(tr, ti, nfr, 0);
                for (uint32_t k = 0u; k < nfr; k++) {
                    double r = tr[k] * hr[k] + ti[k] * hi[k];
                    double im = ti[k] * hr[k] - tr[k] * hi[k];
                    tr[k] = r;
                    ti[k] = im;
                }
                ref_fft_f64(tr, ti, nfr, 1);
                for (uint32_t s = 0u; s < nr; s++) {
                    pc_r[(size_t)p * nr + s] = tr[s];
                    pc_i[(size_t)p * nr + s] = ti[s];
                }
            }
        }
        for (uint32_t r = 0u; r < nr; r++) {
            memset(tr, 0, nd * sizeof(double));
            memset(ti, 0, nd * sizeof(double));
            for (uint32_t p = 0u; p < P->n_pulses; p++) {
                tr[p] = pc_r[(size_t)p * nr + r] * ws[p];
                ti[p] = pc_i[(size_t)p * nr + r] * ws[p];
            }
            ref_fft_f64(tr, ti, nd, 0);
            for (uint32_t d = 0u; d < nd; d++) {
                uint32_t dout = (d + half_d) & (nd - 1u);
                size_t o = (size_t)dout * nr + r;
                double pw = tr[d] * tr[d] + ti[d] * ti[d];
                if (P->combine == BM_RF_RD_PER_RX) {
                    out[(size_t)rx * map_el + o] =
                        P->output == BM_RF_OUT_LOG_DB
                            ? 10.0 * log10(pw > lf ? pw : lf)
                            : pw;
                } else if (P->combine == BM_RF_RD_NONCOHERENT) {
                    noncoh[o] += pw;
                } else {
                    coh_r[o] += tr[d];
                    coh_i[o] += ti[d];
                }
            }
        }
    }
    if (P->combine != BM_RF_RD_PER_RX) {
        for (size_t i = 0u; i < map_el; i++) {
            double pw = P->combine == BM_RF_RD_NONCOHERENT
                            ? noncoh[i]
                            : (coh_r[i] * coh_r[i] + coh_i[i] * coh_i[i]);
            out[i] = P->output == BM_RF_OUT_LOG_DB
                         ? 10.0 * log10(pw > lf ? pw : lf)
                         : pw;
        }
    }
    free(wf); free(ws); free(hr); free(hi); free(coh_r); free(coh_i);
    free(noncoh); free(pc_r); free(pc_i); free(tr); free(ti);
}

static int cmp_f64(const void *a, const void *b)
{
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static int ref_mirror(int i, int n)
{
    if (n <= 1) return 0;
    while (i < 0 || i >= n) {
        if (i < 0) i = -i;
        if (i >= n) i = 2 * n - 2 - i;
    }
    return i;
}

static void ref_cfar2d_f64(const float *power, uint8_t *mask, double *thr,
                           bm_rf_cfar_det *dets, uint32_t *det_cnt,
                           const bm_rf_cfar2d_params *P)
{
    const uint32_t D = P->n_doppler, R = P->n_range;
    const uint32_t gd = P->guard_doppler, gr = P->guard_range;
    const uint32_t td = P->train_doppler, tr = P->train_range;
    const uint32_t hd = gd + td, hr = gr + tr;
    const int nms = (P->flags & BM_RF_FLAG_CFAR_NMS_3X3) != 0u;
    const size_t map_el = (size_t)D * R;
    uint32_t total = 0u;
    double ring[BM_RF_CFAR_OS_MAX_TRAIN];

    for (uint32_t m = 0u; m < P->n_maps; m++) {
        const float *pm = power + (size_t)m * map_el;
        for (uint32_t d = 0u; d < D; d++) {
            for (uint32_t r = 0u; r < R; r++) {
                double noise = 0.0;
                if (P->method == BM_RF_CFAR_CA) {
                    double s = 0.0;
                    uint32_t c = 0u;
                    for (int dy = -(int)hd; dy <= (int)hd; dy++) {
                        int wd = ((int)d + dy) % (int)D;
                        if (wd < 0) wd += (int)D;
                        for (int dx = -(int)hr; dx <= (int)hr; dx++) {
                            if (abs(dy) <= (int)gd && abs(dx) <= (int)gr) continue;
                            int rr = (int)r + dx;
                            double v = 0.0;
                            if (rr < 0 || rr >= (int)R) {
                                v = P->range_bc == BM_RF_RANGE_BC_ZERO
                                        ? 0.0
                                        : (double)pm[(size_t)wd * R +
                                                     ref_mirror(rr, (int)R)];
                            } else {
                                v = (double)pm[(size_t)wd * R + rr];
                            }
                            s += v;
                            c++;
                        }
                    }
                    noise = s / (double)c;
                } else if (P->method == BM_RF_CFAR_GO ||
                           P->method == BM_RF_CFAR_SO) {
                    int is_go = P->method == BM_RF_CFAR_GO;
                    double best = is_go ? -1.0 : INFINITY;
                    if (tr > 0u) {
                        double sl = 0.0, sr = 0.0;
                        uint32_t cl = 0u;
                        for (int dy = -(int)hd; dy <= (int)hd; dy++) {
                            int wd = ((int)d + dy) % (int)D;
                            if (wd < 0) wd += (int)D;
                            for (int dx = -(int)hr; dx < -(int)gr; dx++) {
                                int rr = (int)r + dx;
                                double v = (rr < 0 || rr >= (int)R)
                                               ? (P->range_bc == BM_RF_RANGE_BC_ZERO
                                                      ? 0.0
                                                      : (double)pm[(size_t)wd * R +
                                                                   ref_mirror(rr, (int)R)])
                                               : (double)pm[(size_t)wd * R + rr];
                                sl += v;
                                cl++;
                            }
                            for (int dx = (int)gr + 1; dx <= (int)hr; dx++) {
                                int rr = (int)r + dx;
                                double v = (rr < 0 || rr >= (int)R)
                                               ? (P->range_bc == BM_RF_RANGE_BC_ZERO
                                                      ? 0.0
                                                      : (double)pm[(size_t)wd * R +
                                                                   ref_mirror(rr, (int)R)])
                                               : (double)pm[(size_t)wd * R + rr];
                                sr += v;
                            }
                        }
                        sl /= (double)cl; sr /= (double)cl;
                        if (is_go) { if (sl > best) best = sl; if (sr > best) best = sr; }
                        else { if (sl < best) best = sl; if (sr < best) best = sr; }
                    }
                    if (td > 0u) {
                        double st_v = 0.0, sb = 0.0;
                        uint32_t ct = 0u;
                        for (int dy = -(int)hd; dy < -(int)gd; dy++) {
                            int wd = ((int)d + dy) % (int)D;
                            if (wd < 0) wd += (int)D;
                            for (int dx = -(int)hr; dx <= (int)hr; dx++) {
                                int rr = (int)r + dx;
                                double v = (rr < 0 || rr >= (int)R)
                                               ? (P->range_bc == BM_RF_RANGE_BC_ZERO
                                                      ? 0.0
                                                      : (double)pm[(size_t)wd * R +
                                                                   ref_mirror(rr, (int)R)])
                                               : (double)pm[(size_t)wd * R + rr];
                                st_v += v;
                                ct++;
                            }
                        }
                        for (int dy = (int)gd + 1; dy <= (int)hd; dy++) {
                            int wd = ((int)d + dy) % (int)D;
                            if (wd < 0) wd += (int)D;
                            for (int dx = -(int)hr; dx <= (int)hr; dx++) {
                                int rr = (int)r + dx;
                                double v = (rr < 0 || rr >= (int)R)
                                               ? (P->range_bc == BM_RF_RANGE_BC_ZERO
                                                      ? 0.0
                                                      : (double)pm[(size_t)wd * R +
                                                                   ref_mirror(rr, (int)R)])
                                               : (double)pm[(size_t)wd * R + rr];
                                sb += v;
                            }
                        }
                        st_v /= (double)ct; sb /= (double)ct;
                        if (is_go) { if (st_v > best) best = st_v; if (sb > best) best = sb; }
                        else { if (st_v < best) best = st_v; if (sb < best) best = sb; }
                    }
                    noise = best > 0.0 ? best : 0.0;
                } else {
                    uint32_t c = 0u;
                    for (int dy = -(int)hd; dy <= (int)hd; dy++) {
                        int wd = ((int)d + dy) % (int)D;
                        if (wd < 0) wd += (int)D;
                        for (int dx = -(int)hr; dx <= (int)hr; dx++) {
                            if (abs(dy) <= (int)gd && abs(dx) <= (int)gr) continue;
                            int rr = (int)r + dx;
                            double v = (rr < 0 || rr >= (int)R)
                                           ? (P->range_bc == BM_RF_RANGE_BC_ZERO
                                                  ? 0.0
                                                  : (double)pm[(size_t)wd * R +
                                                               ref_mirror(rr, (int)R)])
                                           : (double)pm[(size_t)wd * R + rr];
                            ring[c++] = v;
                        }
                    }
                    qsort(ring, c, sizeof(double), cmp_f64);
                    noise = ring[P->os_rank];
                }
                double t = (double)P->alpha * noise;
                size_t ci = (size_t)m * map_el + (size_t)d * R + r;
                if (thr != NULL) thr[ci] = t;
                double pc = (double)pm[(size_t)d * R + r];
                uint8_t hit = pc > t ? 1u : 0u;
                if (hit && nms) {
                    for (int dd = -1; dd <= 1 && hit; dd++) {
                        int nd = ((int)d + dd) % (int)D;
                        if (nd < 0) nd += (int)D;
                        for (int dr = -1; dr <= 1; dr++) {
                            if (dd == 0 && dr == 0) continue;
                            int rr = (int)r + dr;
                            if (rr < 0 || rr >= (int)R) continue;
                            double pn = (double)pm[(size_t)nd * R + rr];
                            if (dd < 0 || (dd == 0 && dr < 0)) {
                                if (!(pc > pn)) { hit = 0u; break; }
                            } else {
                                if (!(pc >= pn)) { hit = 0u; break; }
                            }
                        }
                    }
                }
                if (mask != NULL) mask[ci] = hit;
                if (hit) {
                    if (dets != NULL && total < P->max_dets) {
                        dets[total].map_idx = m;
                        dets[total].doppler_idx = d;
                        dets[total].range_idx = r;
                        dets[total].power = (float)pc;
                        dets[total].snr =
                            (float)(pc / (noise > 1e-30 ? noise : 1e-30));
                    }
                    total++;
                }
            }
        }
    }
    if (det_cnt != NULL) *det_cnt = total;
}

static void ref_das_f64(const float *rx_data, const float *rx_pos,
                        const float *pts, const float *apod, double *out,
                        const bm_rf_das_params *P)
{
    const int two_way = (P->flags & BM_RF_FLAG_DAS_TWO_WAY) != 0u;
    const int per_pt = (P->flags & BM_RF_FLAG_PER_POINT_APOD) != 0u;
    const int cplx = P->signal_kind == BM_RF_SIGNAL_COMPLEX;
    const int demod = cplx && P->f_carrier != 0.0f;
    for (uint32_t p = 0u; p < P->n_pts; p++) {
        double px = pts[3u * p], py = pts[3u * p + 1u], pz = pts[3u * p + 2u];
        double d_tx = 0.0;
        if (two_way) {
            double dx = px - P->tx_pos[0], dy = py - P->tx_pos[1],
                   dz = pz - P->tx_pos[2];
            d_tx = sqrt(dx * dx + dy * dy + dz * dz);
        }
        double ar = 0.0, ai = 0.0;
        for (uint32_t r = 0u; r < P->n_rx; r++) {
            double dx = px - rx_pos[3u * r], dy = py - rx_pos[3u * r + 1u],
                   dz = pz - rx_pos[3u * r + 2u];
            double dist = d_tx + sqrt(dx * dx + dy * dy + dz * dz);
            double tau = dist / (double)P->c_sound;
            double s = (tau - (double)P->t0) * (double)P->fs;
            double w = apod == NULL ? 1.0
                                    : (per_pt ? (double)apod[(size_t)p * P->n_rx + r]
                                              : (double)apod[r]);
            if (s < 0.0 || s > (double)(P->n_samples - 1u)) continue;
            int i0 = (int)floor(s);
            if (i0 < 0) i0 = 0;
            if (i0 >= (int)P->n_samples) i0 = (int)P->n_samples - 1;
            double f = s - (double)i0;
            int hi = (int)P->n_samples - 1;
            double vr = 0.0, vi = 0.0;
            if (P->interp == BM_RF_INTERP_LINEAR) {
                int i1 = i0 + 1 <= hi ? i0 + 1 : hi;
                if (!cplx) {
                    const float *row = rx_data + (size_t)r * P->n_samples;
                    vr = (1.0 - f) * row[i0] + f * row[i1];
                } else {
                    const float *row = rx_data + (size_t)r * P->n_samples * 2u;
                    vr = (1.0 - f) * row[2 * i0] + f * row[2 * i1];
                    vi = (1.0 - f) * row[2 * i0 + 1] + f * row[2 * i1 + 1];
                }
            } else {
                int im1 = i0 - 1 < 0 ? 0 : i0 - 1;
                int ip1 = i0 + 1 > hi ? hi : i0 + 1;
                int ip2 = i0 + 2 > hi ? hi : i0 + 2;
                double w0 = ((-0.5 * f + 1.0) * f - 0.5) * f;
                double w1 = ((1.5 * f - 2.5) * f) * f + 1.0;
                double w2 = ((-1.5 * f + 2.0) * f + 0.5) * f;
                double w3 = ((0.5 * f - 0.5) * f) * f;
                if (!cplx) {
                    const float *row = rx_data + (size_t)r * P->n_samples;
                    vr = w0 * row[im1] + w1 * row[i0] + w2 * row[ip1] +
                         w3 * row[ip2];
                } else {
                    const float *row = rx_data + (size_t)r * P->n_samples * 2u;
                    vr = w0 * row[2 * im1] + w1 * row[2 * i0] +
                         w2 * row[2 * ip1] + w3 * row[2 * ip2];
                    vi = w0 * row[2 * im1 + 1] + w1 * row[2 * i0 + 1] +
                         w2 * row[2 * ip1 + 1] + w3 * row[2 * ip2 + 1];
                }
            }
            if (demod) {
                double ph = TEST_TWO_PI * (double)P->f_carrier * tau;
                double cs = cos(ph), sn = sin(ph);
                double nr = vr * cs - vi * sn, ni = vr * sn + vi * cs;
                vr = nr; vi = ni;
            }
            ar += w * vr;
            ai += w * vi;
        }
        if (!cplx) {
            out[p] = ar;
        } else {
            out[2u * p] = ar;
            out[2u * p + 1u] = ai;
        }
    }
}

static void ref_bf_freq_f64(const float *W, const float *X, double *Y,
                            const bm_rf_beamform_freq_params *P)
{
    const int conj_w = (P->flags & BM_RF_FLAG_NO_CONJ_W) == 0u;
    for (uint32_t f = 0u; f < P->n_freq; f++) {
        const float *Wf = W + (size_t)f * P->n_beams * P->n_rx * 2u;
        const float *Xf = X + (size_t)f * P->n_rx * P->n_snap * 2u;
        double *Yf = Y + (size_t)f * P->n_beams * P->n_snap * 2u;
        for (uint32_t b = 0u; b < P->n_beams; b++) {
            for (uint32_t s = 0u; s < P->n_snap; s++) {
                double ar = 0.0, ai = 0.0;
                for (uint32_t r = 0u; r < P->n_rx; r++) {
                    double wr = Wf[((size_t)b * P->n_rx + r) * 2u];
                    double wi = Wf[((size_t)b * P->n_rx + r) * 2u + 1u];
                    if (conj_w) wi = -wi;
                    double xr = Xf[((size_t)r * P->n_snap + s) * 2u];
                    double xi = Xf[((size_t)r * P->n_snap + s) * 2u + 1u];
                    ar += wr * xr - wi * xi;
                    ai += wr * xi + wi * xr;
                }
                Yf[((size_t)b * P->n_snap + s) * 2u] = ar;
                Yf[((size_t)b * P->n_snap + s) * 2u + 1u] = ai;
            }
        }
    }
}

static void ref_doa_f64(const float *X, const float *steering, double *spec,
                        double *weights, double *eigvals,
                        const bm_rf_doa_params *P)
{
    const uint32_t M = P->n_rx, K = P->n_snap, G = P->n_grid;
    const int fbss = (P->flags & BM_RF_FLAG_DOA_FBSS) != 0u;
    const int per_bin = (P->flags & BM_RF_FLAG_PER_BIN_STEERING) != 0u;
    const int out_db = (P->flags & BM_RF_FLAG_OUT_LOG_DB) != 0u;
    const double fe = P->floor_eps > 0.0f ? (double)P->floor_eps : 1e-12;

    double Rr[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];
    double Ri[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];
    double Lr[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];
    double Li[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];

    for (uint32_t b = 0u; b < P->n_bins; b++) {
        const float *Xb = X + (size_t)b * M * K * 2u;
        const float *Sb =
            per_bin ? (steering + (size_t)b * G * M * 2u) : steering;
        for (uint32_t i = 0u; i < M; i++) {
            for (uint32_t j = 0u; j <= i; j++) {
                double sr = 0.0, si = 0.0;
                for (uint32_t k = 0u; k < K; k++) {
                    double ar = Xb[((size_t)i * K + k) * 2u];
                    double ai = Xb[((size_t)i * K + k) * 2u + 1u];
                    double br = Xb[((size_t)j * K + k) * 2u];
                    double bi = Xb[((size_t)j * K + k) * 2u + 1u];
                    sr += ar * br + ai * bi;
                    si += ai * br - ar * bi;
                }
                sr /= (double)K;
                si = (i == j) ? 0.0 : (si / (double)K);
                Rr[i * M + j] = sr; Ri[i * M + j] = si;
                Rr[j * M + i] = sr; Ri[j * M + i] = -si;
            }
        }
        if (fbss) {
            double tr[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];
            double ti[BM_RF_DOA_MAX_RX * BM_RF_DOA_MAX_RX];
            for (uint32_t i = 0u; i < M; i++) {
                for (uint32_t j = 0u; j < M; j++) {
                    tr[i * M + j] =
                        0.5 * (Rr[i * M + j] + Rr[(M - 1u - i) * M + (M - 1u - j)]);
                    ti[i * M + j] =
                        i == j ? 0.0
                               : 0.5 * (Ri[i * M + j] -
                                        Ri[(M - 1u - i) * M + (M - 1u - j)]);
                }
            }
            memcpy(Rr, tr, M * M * sizeof(double));
            memcpy(Ri, ti, M * M * sizeof(double));
        }
        for (uint32_t i = 0u; i < M; i++) Rr[i * M + i] += (double)P->diag_load;

        if (P->method == BM_RF_DOA_MVDR) {
            memset(Lr, 0, M * M * sizeof(double));
            memset(Li, 0, M * M * sizeof(double));
            for (uint32_t k = 0u; k < M; k++) {
                double s = 0.0;
                for (uint32_t p = 0u; p < k; p++)
                    s += Lr[k * M + p] * Lr[k * M + p] +
                         Li[k * M + p] * Li[k * M + p];
                Lr[k * M + k] = sqrt(Rr[k * M + k] - s);
                for (uint32_t i = k + 1u; i < M; i++) {
                    double sr = Rr[i * M + k], si = Ri[i * M + k];
                    for (uint32_t p = 0u; p < k; p++) {
                        sr -= Lr[i * M + p] * Lr[k * M + p] +
                              Li[i * M + p] * Li[k * M + p];
                        si -= Li[i * M + p] * Lr[k * M + p] -
                              Lr[i * M + p] * Li[k * M + p];
                    }
                    Lr[i * M + k] = sr / Lr[k * M + k];
                    Li[i * M + k] = si / Lr[k * M + k];
                }
            }
            for (uint32_t g = 0u; g < G; g++) {
                double yr[BM_RF_DOA_MAX_RX], yi[BM_RF_DOA_MAX_RX];
                double zr[BM_RF_DOA_MAX_RX], zi[BM_RF_DOA_MAX_RX];
                double n2 = 0.0;
                for (uint32_t i = 0u; i < M; i++) {
                    double sr = Sb[((size_t)g * M + i) * 2u];
                    double si = Sb[((size_t)g * M + i) * 2u + 1u];
                    for (uint32_t j = 0u; j < i; j++) {
                        sr -= Lr[i * M + j] * yr[j] - Li[i * M + j] * yi[j];
                        si -= Lr[i * M + j] * yi[j] + Li[i * M + j] * yr[j];
                    }
                    yr[i] = sr / Lr[i * M + i];
                    yi[i] = si / Lr[i * M + i];
                    n2 += yr[i] * yr[i] + yi[i] * yi[i];
                }
                double pv = 1.0 / (n2 > fe ? n2 : fe);
                spec[(size_t)b * G + g] =
                    out_db ? 10.0 * log10(pv > fe ? pv : fe) : pv;
                if (weights != NULL) {
                    for (int i = (int)M - 1; i >= 0; i--) {
                        double sr = yr[i], si = yi[i];
                        for (uint32_t j = (uint32_t)i + 1u; j < M; j++) {
                            sr -= Lr[j * M + (uint32_t)i] * zr[j] +
                                  Li[j * M + (uint32_t)i] * zi[j];
                            si -= Lr[j * M + (uint32_t)i] * zi[j] -
                                  Li[j * M + (uint32_t)i] * zr[j];
                        }
                        zr[i] = sr / Lr[(uint32_t)i * M + (uint32_t)i];
                        zi[i] = si / Lr[(uint32_t)i * M + (uint32_t)i];
                    }
                    for (uint32_t i = 0u; i < M; i++) {
                        weights[(((size_t)b * G + g) * M + i) * 2u] = zr[i] * pv;
                        weights[(((size_t)b * G + g) * M + i) * 2u + 1u] = zi[i] * pv;
                    }
                }
            }
        } else {
            // Double-precision Hermitian Jacobi eigendecomposition
            memset(Lr, 0, M * M * sizeof(double));
            memset(Li, 0, M * M * sizeof(double));
            for (uint32_t i = 0u; i < M; i++) Lr[i * M + i] = 1.0;
            for (uint32_t sw = 0u; sw < 25u; sw++) {
                int rot = 0;
                for (uint32_t p = 0u; p + 1u < M; p++) {
                    for (uint32_t q = p + 1u; q < M; q++) {
                        double apr = Rr[p * M + q], api = Ri[p * M + q];
                        double r = hypot(apr, api);
                        if (r <= 1e-14) continue;
                        rot = 1;
                        double tau = (Rr[q * M + q] - Rr[p * M + p]) / (2.0 * r);
                        double t = tau >= 0.0
                                       ? (1.0 / (tau + sqrt(1.0 + tau * tau)))
                                       : (-1.0 / (-tau + sqrt(1.0 + tau * tau)));
                        double c = 1.0 / sqrt(1.0 + t * t), s = t * c;
                        double scr = s * (apr / r), sci = s * (api / r);
                        for (uint32_t k = 0u; k < M; k++) {
                            double akpr = Rr[k * M + p], akpi = Ri[k * M + p];
                            double akqr = Rr[k * M + q], akqi = Ri[k * M + q];
                            Rr[k * M + p] = c * akpr - (scr * akqr + sci * akqi);
                            Ri[k * M + p] = c * akpi - (scr * akqi - sci * akqr);
                            Rr[k * M + q] = (scr * akpr - sci * akpi) + c * akqr;
                            Ri[k * M + q] = (scr * akpi + sci * akpr) + c * akqi;
                            double ukpr = Lr[k * M + p], ukpi = Li[k * M + p];
                            double ukqr = Lr[k * M + q], ukqi = Li[k * M + q];
                            Lr[k * M + p] = c * ukpr - (scr * ukqr + sci * ukqi);
                            Li[k * M + p] = c * ukpi - (scr * ukqi - sci * ukqr);
                            Lr[k * M + q] = (scr * ukpr - sci * ukpi) + c * ukqr;
                            Li[k * M + q] = (scr * ukpi + sci * ukpr) + c * ukqi;
                        }
                        for (uint32_t k = 0u; k < M; k++) {
                            double apkr = Rr[p * M + k], apki = Ri[p * M + k];
                            double aqkr = Rr[q * M + k], aqki = Ri[q * M + k];
                            Rr[p * M + k] = c * apkr - (scr * aqkr - sci * aqki);
                            Ri[p * M + k] = c * apki - (scr * aqki + sci * aqkr);
                            Rr[q * M + k] = (scr * apkr + sci * apki) + c * aqkr;
                            Ri[q * M + k] = (scr * apki - sci * apkr) + c * aqki;
                        }
                        Rr[p * M + q] = Ri[p * M + q] = 0.0;
                        Rr[q * M + p] = Ri[q * M + p] = 0.0;
                    }
                }
                if (!rot) break;
            }
            uint32_t perm[BM_RF_DOA_MAX_RX];
            double ev[BM_RF_DOA_MAX_RX];
            for (uint32_t i = 0u; i < M; i++) {
                ev[i] = Rr[i * M + i];
                perm[i] = i;
            }
            for (uint32_t i = 1u; i < M; i++) {
                double key = ev[i]; uint32_t kp = perm[i];
                uint32_t j = i;
                while (j > 0u && ev[j - 1u] > key) {
                    ev[j] = ev[j - 1u]; perm[j] = perm[j - 1u]; j--;
                }
                ev[j] = key; perm[j] = kp;
            }
            if (eigvals != NULL) {
                memcpy(eigvals + (size_t)b * M, ev, M * sizeof(double));
            }
            const uint32_t n_noise = M - P->n_sources;
            for (uint32_t g = 0u; g < G; g++) {
                double denom = 0.0;
                for (uint32_t c = 0u; c < n_noise; c++) {
                    uint32_t col = perm[c];
                    double pr = 0.0, pi = 0.0;
                    for (uint32_t row = 0u; row < M; row++) {
                        double ur = Lr[row * M + col], ui = Li[row * M + col];
                        double ar = Sb[((size_t)g * M + row) * 2u];
                        double ai = Sb[((size_t)g * M + row) * 2u + 1u];
                        pr += ur * ar + ui * ai;
                        pi += ur * ai - ui * ar;
                    }
                    denom += pr * pr + pi * pi;
                }
                double pv = 1.0 / (denom > fe ? denom : fe);
                spec[(size_t)b * G + g] =
                    out_db ? 10.0 * log10(pv > fe ? pv : fe) : pv;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static int test_validation(void)
{
    CHECK(bm_rf_next_pow2(1u, 16u) == 16u, "next_pow2 min");
    CHECK(bm_rf_next_pow2(17u, 16u) == 32u, "next_pow2 17");
    CHECK(bm_rf_next_pow2(4096u, 16u) == 4096u, "next_pow2 4096");
    CHECK(bm_rf_cfar2d_train_count(1u, 2u, 2u, 3u) == 11u * 7u - 5u * 3u,
          "cfar train count");

    // Pulse compress validation
    CHECK(bm_rf_pulse_compress_params_check(NULL) == BM_ERR_ARG, "pc null");
    bm_rf_pulse_compress_params pcp = {4u, 64u, 16u, 0u, 0u, BM_RF_WIN_HANN, 0u, 0u};
    CHECK(bm_rf_pulse_compress_params_check(&pcp) == BM_OK, "pc valid");
    pcp.n_fft = 63u;
    CHECK(bm_rf_pulse_compress_params_check(&pcp) == BM_ERR_ARG, "pc non-pow2");
    pcp.n_fft = 32768u;
    CHECK(bm_rf_pulse_compress_params_check(&pcp) == BM_ERR_ARG, "pc > max");
    pcp.n_fft = 64u;
    pcp.flags = 1u << 15;
    CHECK(bm_rf_pulse_compress_params_check(&pcp) == BM_ERR_ARG, "pc bad flag");
    pcp.flags = BM_RF_FLAG_REF_IS_SPECTRUM;
    CHECK(bm_rf_pulse_compress_params_check(&pcp) == BM_ERR_ARG, "pc spec len");
    pcp.ref_len = 64u;
    CHECK(bm_rf_pulse_compress_params_check(&pcp) == BM_OK, "pc spec ok");

    // Range-Doppler validation
    bm_rf_range_doppler_params rdp = {2u, 16u, 64u, 16u, 0u, 0u, 0u,
                                      BM_RF_WIN_RECT, BM_RF_WIN_TAYLOR,
                                      BM_RF_RD_NONCOHERENT, BM_RF_OUT_LOG_DB,
                                      0.0f, 0u, 0u};
    CHECK(bm_rf_range_doppler_params_check(&rdp) == BM_OK, "rd valid");
    rdp.log_floor = -1.0f;
    CHECK(bm_rf_range_doppler_params_check(&rdp) == BM_ERR_ARG, "rd neg floor");
    rdp.log_floor = 1e-39f;
    CHECK(bm_rf_range_doppler_params_check(&rdp) == BM_ERR_RANGE, "rd subnorm floor");
    rdp.log_floor = 0.0f;
    rdp.n_doppler = 8192u;
    CHECK(bm_rf_range_doppler_params_check(&rdp) == BM_ERR_ARG, "rd dop > 4096");

    // CFAR validation
    bm_rf_cfar2d_params cfp = {1u, 32u, 32u, 1u, 2u, 2u, 3u, BM_RF_CFAR_OS,
                               BM_RF_RANGE_BC_MIRROR, 10u, 5.0f, 64u, 0u, 0u};
    CHECK(bm_rf_cfar2d_params_check(&cfp) == BM_OK, "cfar valid");
    cfp.os_rank = 100u;
    CHECK(bm_rf_cfar2d_params_check(&cfp) == BM_ERR_ARG, "cfar os_rank oob");
    cfp.os_rank = 10u;
    cfp.alpha = 1e20f;
    CHECK(bm_rf_cfar2d_params_check(&cfp) == BM_ERR_RANGE, "cfar alpha range");
    cfp.alpha = NAN;
    CHECK(bm_rf_cfar2d_params_check(&cfp) == BM_ERR_ARG, "cfar alpha nan");
    cfp.alpha = 5.0f;
    cfp.train_doppler = 10u;
    cfp.train_range = 10u;
    CHECK(bm_rf_cfar2d_params_check(&cfp) == BM_ERR_RANGE, "cfar os > 256");

    // DAS extreme ratio guards
    bm_rf_das_params dasp = {8u, 128u, 16u, BM_RF_SIGNAL_REAL, BM_RF_INTERP_CUBIC,
                             40e6f, 1540.0f, 0.0f, 0.0f, {0, 0, 0}, 0u, 0u};
    CHECK(bm_rf_das_params_check(&dasp) == BM_OK, "das valid");
    dasp.c_sound = 1e-39f;
    CHECK(bm_rf_das_params_check(&dasp) == BM_ERR_RANGE, "das subnorm c");
    dasp.c_sound = 1540.0f;
    dasp.t0 = 1e30f;
    CHECK(bm_rf_das_params_check(&dasp) == BM_ERR_RANGE, "das huge t0*fs");

    // DOA validation
    bm_rf_doa_params doap = {2u, 16u, 64u, 90u, 2u, BM_RF_DOA_MUSIC,
                             1e-3f, 0.0f, 12u, 0u, 0u};
    CHECK(bm_rf_doa_params_check(&doap) == BM_OK, "doa valid");
    doap.n_sources = 16u;
    CHECK(bm_rf_doa_params_check(&doap) == BM_ERR_ARG, "doa n_sources >= M");
    doap.n_sources = 2u;
    doap.n_rx = 65u;
    CHECK(bm_rf_doa_params_check(&doap) == BM_ERR_RANGE, "doa n_rx > 64");
    doap.n_rx = 16u;
    doap.diag_load = -0.1f;
    CHECK(bm_rf_doa_params_check(&doap) == BM_ERR_ARG, "doa neg diag_load");

    // Partial overlap rejection on pulse_compress
    float buf[256];
    memset(buf, 0, sizeof buf);
    bm_rf_pulse_compress_params op = {2u, 16u, 8u, 16u, 16u, BM_RF_WIN_RECT, 0u, 0u};
    CHECK(bm_cpu_rf_pulse_compress_f32(buf, buf + 128, buf + 4, &op, NULL) ==
              BM_ERR_ARG,
          "pc partial overlap");
    return 0;
}

static int test_cpu_pulse_compress(void)
{
    uint64_t seed = 0x12901ull;
    const uint32_t sizes[] = {16u, 64u, 512u, 2048u, 8192u};
    const bm_rf_window wins[] = {BM_RF_WIN_RECT, BM_RF_WIN_HANN,
                                 BM_RF_WIN_HAMMING, BM_RF_WIN_BLACKMAN,
                                 BM_RF_WIN_TAYLOR};
    for (size_t s = 0u; s < 5u; s++) {
        uint32_t N = sizes[s];
        uint32_t B = (N >= 8192u) ? 2u : 5u;
        uint32_t rl = N > 64u ? 48u : (N / 2u);
        uint32_t ol = (s == 2u) ? (N - 13u) : N;
        float *x = (float *)malloc((size_t)B * N * 8u);
        float *ref = (float *)malloc((size_t)rl * 8u);
        float *out = (float *)malloc((size_t)B * ol * 8u);
        double *gold = (double *)malloc((size_t)B * ol * 2u * sizeof(double));
        for (size_t i = 0u; i < (size_t)B * N * 2u; i++) x[i] = rng_sym(&seed, 1.0f);
        for (size_t i = 0u; i < (size_t)rl * 2u; i++) ref[i] = rng_sym(&seed, 1.0f);
        bm_rf_pulse_compress_params p = {B, N, rl, N, ol, wins[s], 0u, 0u};
        bm_rf_info info = {0};
        CHECK(bm_cpu_rf_pulse_compress_f32(x, ref, out, &p, &info) == BM_OK,
              "cpu pc ok N=%u", N);
        CHECK(info.cpu_items == B, "pc info items");
        ref_pulse_compress_f64(x, ref, gold, &p);
        double rl2 = rel_l2_f32_f64(out, gold, (size_t)B * ol * 2u);
        CHECK(rl2 < 1e-5, "cpu pc N=%u win=%d rel_l2=%g", N, (int)wins[s], rl2);
        // Exact in-place test when ol == N
        if (ol == N) {
            float *xin = (float *)malloc((size_t)B * N * 8u);
            memcpy(xin, x, (size_t)B * N * 8u);
            CHECK(bm_cpu_rf_pulse_compress_f32(xin, ref, xin, &p, NULL) == BM_OK,
                  "cpu pc in-place");
            CHECK(rel_l2_f32(xin, out, (size_t)B * N * 2u) < 1e-6,
                  "cpu pc in-place parity");
            free(xin);
        }
        free(x); free(ref); free(out); free(gold);
    }

    // Synthetic LFM chirp point-target localization & coherent SNR gain (B*T = 128)
    const uint32_t N = 1024u, M = 128u, target_bin = 317u, trials = 128u;
    float *chirp = (float *)malloc(M * 8u);
    for (uint32_t n = 0u; n < M; n++) {
        double t = (double)n / (double)M - 0.5;
        double ph = TEST_PI * (double)M * t * t; // B*T = M = 128
        chirp[2u * n] = (float)cos(ph);
        chirp[2u * n + 1u] = (float)sin(ph);
    }
    float *sig = (float *)calloc((size_t)trials * N * 2u, sizeof(float));
    float *pc = (float *)malloc((size_t)trials * N * 8u);
    const double sigma = 0.5; // noise std per real/imag -> total var = 2*sigma^2 = 0.5
    const double amp = 1.0;   // input SNR = |amp|^2 / (2*sigma^2) = 2.0 (3.01 dB)
    for (uint32_t b = 0u; b < trials; b++) {
        for (uint32_t n = 0u; n < N; n++) {
            double g0, g1;
            rng_gauss2(&seed, &g0, &g1);
            sig[((size_t)b * N + n) * 2u] = (float)(sigma * g0);
            sig[((size_t)b * N + n) * 2u + 1u] = (float)(sigma * g1);
        }
        for (uint32_t m = 0u; m < M; m++) {
            uint32_t idx = target_bin + m;
            sig[((size_t)b * N + idx) * 2u] += (float)(amp * chirp[2u * m]);
            sig[((size_t)b * N + idx) * 2u + 1u] += (float)(amp * chirp[2u * m + 1u]);
        }
    }
    bm_rf_pulse_compress_params lp = {trials, N, M, N, N, BM_RF_WIN_RECT, 0u, 0u};
    CHECK(bm_cpu_rf_pulse_compress_f32(sig, chirp, pc, &lp, NULL) == BM_OK,
          "lfm pc ok");
    double peak_p = 0.0, noise_p = 0.0;
    size_t noise_cnt = 0u;
    for (uint32_t b = 0u; b < trials; b++) {
        uint32_t best_k = 0u;
        double best_v = -1.0;
        for (uint32_t k = 0u; k < N; k++) {
            double r = pc[((size_t)b * N + k) * 2u];
            double im = pc[((size_t)b * N + k) * 2u + 1u];
            double pw = r * r + im * im;
            if (pw > best_v) { best_v = pw; best_k = k; }
            if (k < target_bin - M || k > target_bin + M) {
                noise_p += pw;
                noise_cnt++;
            }
        }
        CHECK(best_k == target_bin, "lfm peak %u != %u", best_k, target_bin);
        peak_p += best_v;
    }
    peak_p /= (double)trials;
    noise_p /= (double)noise_cnt;
    double snr_in = (amp * amp) / (2.0 * sigma * sigma);
    double snr_out = peak_p / noise_p;
    double gain_db = 10.0 * log10(snr_out / snr_in);
    double expected_db = 10.0 * log10((double)M); // 21.072 dB
    CHECK(fabs(gain_db - expected_db) < 0.6,
          "lfm processing gain %.2f dB vs %.2f dB", gain_db, expected_db);
    free(chirp); free(sig); free(pc);
    return 0;
}

static int test_cpu_range_doppler(void)
{
    uint64_t seed = 0x12902ull;
    const uint32_t n_rx = 4u, np = 64u, ns = 256u, rl = 64u;
    float *cpi = (float *)malloc((size_t)n_rx * np * ns * 8u);
    float *ref = (float *)malloc(rl * 8u);
    for (size_t i = 0u; i < (size_t)n_rx * np * ns * 2u; i++)
        cpi[i] = rng_sym(&seed, 0.5f);
    for (size_t i = 0u; i < rl * 2u; i++) ref[i] = rng_sym(&seed, 1.0f);

    const bm_rf_rd_combine combs[3] = {BM_RF_RD_NONCOHERENT, BM_RF_RD_COHERENT,
                                       BM_RF_RD_PER_RX};
    for (int ci = 0; ci < 3; ci++) {
        bm_rf_range_doppler_params p = {n_rx, np, ns, rl, 256u, 200u, 64u,
                                        BM_RF_WIN_HANN, BM_RF_WIN_TAYLOR,
                                        combs[ci],
                                        ci == 1 ? BM_RF_OUT_LOG_DB : BM_RF_OUT_POWER,
                                        1e-10f, 0u,
                                        ci == 0 ? BM_RF_FLAG_DOPPLER_SHIFT : 0u};
        size_t maps = combs[ci] == BM_RF_RD_PER_RX ? n_rx : 1u;
        size_t out_n = maps * 64u * 200u;
        float *out = (float *)malloc(out_n * sizeof(float));
        double *gold = (double *)malloc(out_n * sizeof(double));
        CHECK(bm_cpu_rf_range_doppler_f32(cpi, ref, out, &p, NULL) == BM_OK,
              "rd comb=%d ok", ci);
        ref_range_doppler_f64(cpi, ref, gold, &p);
        double rl2 = rel_l2_f32_f64(out, gold, out_n);
        CHECK(rl2 < 1e-5, "rd comb=%d rel_l2=%g", ci, rl2);
        free(out); free(gold);
    }

    // Synthetic moving target Range-Doppler localization & coherent SNR gain:
    // N_rx = 4, N_pulses = 64, B*T = 64 -> 10*log10(4 * 64 * 64) = 42.144 dB!
    const uint32_t tgt_r = 73u, tgt_d = 19u;
    for (uint32_t n = 0u; n < rl; n++) {
        double t = (double)n / (double)rl - 0.5;
        double ph = TEST_PI * (double)rl * t * t;
        ref[2u * n] = (float)cos(ph);
        ref[2u * n + 1u] = (float)sin(ph);
    }
    const double sigma = 1.0, amp = 0.5;
    for (uint32_t rx = 0u; rx < n_rx; rx++) {
        for (uint32_t p = 0u; p < np; p++) {
            double dop_ph = TEST_TWO_PI * (double)(tgt_d * p) / (double)np;
            double dc = cos(dop_ph), ds = sin(dop_ph);
            float *row = cpi + ((size_t)rx * np + p) * ns * 2u;
            for (uint32_t s = 0u; s < ns; s++) {
                double g0, g1;
                rng_gauss2(&seed, &g0, &g1);
                row[2u * s] = (float)(sigma * g0);
                row[2u * s + 1u] = (float)(sigma * g1);
            }
            for (uint32_t m = 0u; m < rl; m++) {
                double cr = ref[2u * m], ci = ref[2u * m + 1u];
                row[2u * (tgt_r + m)] += (float)(amp * (cr * dc - ci * ds));
                row[2u * (tgt_r + m) + 1u] += (float)(amp * (cr * ds + ci * dc));
            }
        }
    }
    bm_rf_range_doppler_params tp = {n_rx, np, ns, rl, 256u, 256u, 64u,
                                     BM_RF_WIN_RECT, BM_RF_WIN_RECT,
                                     BM_RF_RD_COHERENT, BM_RF_OUT_POWER,
                                     0.0f, 0u, 0u};
    float *rd = (float *)malloc(64u * 256u * sizeof(float));
    CHECK(bm_cpu_rf_range_doppler_f32(cpi, ref, rd, &tp, NULL) == BM_OK,
          "rd target ok");
    uint32_t best_d = 0u, best_r = 0u;
    double best_p = -1.0, noise_sum = 0.0;
    size_t noise_c = 0u;
    for (uint32_t d = 0u; d < 64u; d++) {
        for (uint32_t r = 0u; r < 256u; r++) {
            double v = rd[d * 256u + r];
            if (v > best_p) { best_p = v; best_d = d; best_r = r; }
            if (d != tgt_d && (r < tgt_r - rl || r > tgt_r + rl)) {
                noise_sum += v;
                noise_c++;
            }
        }
    }
    CHECK(best_d == tgt_d && best_r == tgt_r,
          "rd target peak (%u,%u) != (%u,%u)", best_d, best_r, tgt_d, tgt_r);
    double snr_in = (amp * amp) / (2.0 * sigma * sigma);
    double snr_out = best_p / (noise_sum / (double)noise_c);
    double gain_db = 10.0 * log10(snr_out / snr_in);
    double exp_db = 10.0 * log10((double)n_rx * (double)np * (double)rl);
    CHECK(fabs(gain_db - exp_db) < 0.8,
          "rd coherent gain %.2f dB vs %.2f dB", gain_db, exp_db);

    free(cpi); free(ref); free(rd);

    // Regression: non-multiple-of-threads RX count (15 RX across 10 workers)
    // with poisoned heap freelist must match single-threaded reference exactly.
    {
        const uint32_t rx15 = 15u, np15 = 64u, ns15 = 409u, rl15 = 47u;
        float *cpi15 = (float *)malloc((size_t)rx15 * np15 * ns15 * 2u * sizeof(float));
        float *ref15 = (float *)malloc((size_t)rl15 * 2u * sizeof(float));
        float *rd_1t = (float *)malloc((size_t)np15 * ns15 * sizeof(float));
        float *rd_mt = (float *)malloc((size_t)np15 * ns15 * sizeof(float));
        for (size_t i = 0u; i < (size_t)rx15 * np15 * ns15 * 2u; i++) {
            cpi15[i] = rng_sym(&seed, 1.0f);
        }
        for (size_t i = 0u; i < (size_t)rl15 * 2u; i++) {
            ref15[i] = rng_sym(&seed, 1.0f);
        }
        const bm_rf_rd_combine combs[2] = {BM_RF_RD_COHERENT, BM_RF_RD_NONCOHERENT};
        for (int ci = 0; ci < 2; ci++) {
            size_t poison_b = (size_t)10u * (size_t)np15 * (size_t)ns15 *
                              (combs[ci] == BM_RF_RD_COHERENT ? 2u : 1u) * sizeof(float);
            void *poison = malloc(poison_b);
            if (poison != NULL) {
                memset(poison, 0x3F, poison_b);
                free(poison);
            }
            bm_rf_range_doppler_params p1 = {rx15, np15, ns15, rl15, 0u, ns15, np15,
                                             BM_RF_WIN_HANN, BM_RF_WIN_TAYLOR,
                                             combs[ci], BM_RF_OUT_POWER, 0.0f,
                                             1u, BM_RF_FLAG_DOPPLER_SHIFT};
            bm_rf_range_doppler_params pm = p1;
            pm.threads = 0u;
            CHECK(bm_cpu_rf_range_doppler_f32(cpi15, ref15, rd_1t, &p1, NULL) == BM_OK,
                  "rd15 1t ok");
            CHECK(bm_cpu_rf_range_doppler_f32(cpi15, ref15, rd_mt, &pm, NULL) == BM_OK,
                  "rd15 mt ok");
            double rel = rel_l2_f32(rd_mt, rd_1t, (size_t)np15 * ns15);
            CHECK(rel < 1e-6, "rd15 comb=%d mt vs 1t rel=%.3e", ci, rel);
        }
        free(cpi15); free(ref15); free(rd_1t); free(rd_mt);
    }
    return 0;
}

static int test_cpu_cfar2d(void)
{
    uint64_t seed = 0x12903ull;
    const uint32_t M = 3u, D = 32u, R = 48u;
    const size_t cells = (size_t)M * D * R;
    float *pw = (float *)malloc(cells * sizeof(float));
    for (size_t i = 0u; i < cells; i++) {
        double u = rng_u01(&seed);
        if (u < 1e-9) u = 1e-9;
        pw[i] = (float)(-log(u));
    }
    // Inject 3 clear synthetic targets
    pw[0 * D * R + 10 * R + 20] = 55.0f;
    pw[1 * D * R + 0 * R + 5] = 70.0f;   // tests Doppler periodic wrap!
    pw[2 * D * R + 31 * R + 47] = 65.0f; // tests corner boundary!

    const bm_rf_cfar_method methods[4] = {BM_RF_CFAR_CA, BM_RF_CFAR_OS,
                                          BM_RF_CFAR_GO, BM_RF_CFAR_SO};
    for (int mi = 0; mi < 4; mi++) {
        for (int rank_case = 0; rank_case < (mi == 1 ? 3 : 1); rank_case++) {
            uint32_t gd = 1u, gr = 2u, td = 2u, tr = 3u;
            uint32_t nt = bm_rf_cfar2d_train_count(gd, gr, td, tr); // 62
            uint32_t os_r = rank_case == 0 ? 50u : (rank_case == 1 ? 8u : 31u);
            bm_rf_cfar2d_params p = {
                M, D, R, gd, gr, td, tr, methods[mi],
                (mi & 1) ? BM_RF_RANGE_BC_ZERO : BM_RF_RANGE_BC_MIRROR,
                os_r, 6.0f, 128u, 0u,
                (mi == 0 || mi == 1) ? BM_RF_FLAG_CFAR_NMS_3X3 : 0u};
            uint8_t *mask = (uint8_t *)malloc(cells);
            uint8_t *gmask = (uint8_t *)malloc(cells);
            float *thr = (float *)malloc(cells * sizeof(float));
            double *gthr = (double *)malloc(cells * sizeof(double));
            bm_rf_cfar_det dets[128], gdets[128];
            uint32_t cnt = 0u, gcnt = 0u;
            CHECK(bm_cpu_rf_cfar2d_f32(pw, mask, thr, dets, &cnt, &p, NULL) ==
                      BM_OK,
                  "cpu cfar m=%d", mi);
            ref_cfar2d_f64(pw, gmask, gthr, gdets, &gcnt, &p);
            double rl2 = rel_l2_f32_f64(thr, gthr, cells);
            CHECK(rl2 < 1e-5, "cfar m=%d rc=%d thr rel_l2=%g", mi, rank_case, rl2);
            uint32_t mm = 0u;
            for (size_t i = 0u; i < cells; i++) {
                if (mask[i] != gmask[i] && fabs((double)pw[i] - gthr[i]) > 1e-4)
                    mm++;
            }
            CHECK(mm == 0u, "cfar m=%d rc=%d mask mismatches=%u", mi, rank_case, mm);
            CHECK(cnt == gcnt, "cfar m=%d det count %u != %u", mi, cnt, gcnt);
            for (uint32_t k = 0u; k < cnt && k < 128u; k++) {
                CHECK(dets[k].map_idx == gdets[k].map_idx &&
                          dets[k].doppler_idx == gdets[k].doppler_idx &&
                          dets[k].range_idx == gdets[k].range_idx,
                      "cfar det[%u] order mismatch", k);
            }
            free(mask); free(gmask); free(thr); free(gthr);
            (void)nt;
        }
    }
    free(pw);

    // Analytical CA-CFAR False-Alarm Rate proof on i.i.d. Exp(1) Rayleigh-power noise:
    // N_train = 48 (gd=1, gr=1, td=1, tr=2 -> 5*7 - 3*3 = 26? Use gd=1, gr=1, td=2, tr=2 -> 7*7 - 3*3 = 40!)
    // Exact theoretical P_fa = 1e-3 -> alpha = 40 * (1000^(1/40) - 1) = 7.547683...
    const uint32_t fM = 4u, fD = 256u, fR = 256u;
    const size_t fcells = (size_t)fM * fD * fR; // 262,144 cells
    float *noise = (float *)malloc(fcells * sizeof(float));
    for (size_t i = 0u; i < fcells; i++) {
        double u = rng_u01(&seed);
        if (u < 1e-12) u = 1e-12;
        noise[i] = (float)(-log(u));
    }
    const uint32_t nt = bm_rf_cfar2d_train_count(1u, 1u, 2u, 2u); // 40
    const double target_pfa = 1.0e-3;
    const float alpha = (float)((double)nt * (pow(target_pfa, -1.0 / (double)nt) - 1.0));
    bm_rf_cfar2d_params fp = {fM, fD, fR, 1u, 1u, 2u, 2u, BM_RF_CFAR_CA,
                              BM_RF_RANGE_BC_MIRROR, 0u, alpha, 0u, 0u, 0u};
    uint32_t fa_cnt = 0u;
    CHECK(bm_cpu_rf_cfar2d_f32(noise, NULL, NULL, NULL, &fa_cnt, &fp, NULL) ==
              BM_OK,
          "cfar pfa ok");
    double emp_pfa = (double)fa_cnt / (double)fcells;
    CHECK(fabs(emp_pfa - target_pfa) / target_pfa < 0.25,
          "cfar analytical Pfa=%.6g vs target=%.6g (cnt=%u)", emp_pfa,
          target_pfa, fa_cnt);
    free(noise);
    return 0;
}

static int test_cpu_beamform(void)
{
    uint64_t seed = 0x12904ull;
    // 1. 3D DAS parity across REAL/COMPLEX x LINEAR/CUBIC x TWO_WAY/APOD/DEMOD
    const uint32_t n_rx = 32u, n_s = 512u, n_pts = 128u;
    float *rx_pos = (float *)malloc(n_rx * 3u * sizeof(float));
    float *pts = (float *)malloc(n_pts * 3u * sizeof(float));
    float *apod = (float *)malloc(n_rx * sizeof(float));
    for (uint32_t r = 0u; r < n_rx; r++) {
        rx_pos[3u * r] = ((float)r - 15.5f) * 0.0005f;
        rx_pos[3u * r + 1u] = 0.0f;
        rx_pos[3u * r + 2u] = 0.0f;
        apod[r] = 0.54f - 0.46f * cosf((float)(TEST_TWO_PI * r / (n_rx - 1u)));
    }
    for (uint32_t p = 0u; p < n_pts; p++) {
        pts[3u * p] = rng_sym(&seed, 0.015f);
        pts[3u * p + 1u] = rng_sym(&seed, 0.005f);
        pts[3u * p + 2u] = 0.02f + (float)rng_u01(&seed) * 0.04f;
    }
    for (int kind = 0; kind < 2; kind++) {
        for (int interp = 0; interp < 2; interp++) {
            size_t el = kind == 1 ? 2u : 1u;
            float *data = (float *)malloc((size_t)n_rx * n_s * el * sizeof(float));
            float *out = (float *)malloc((size_t)n_pts * el * sizeof(float));
            double *gold = (double *)malloc((size_t)n_pts * el * sizeof(double));
            for (size_t i = 0u; i < (size_t)n_rx * n_s * el; i++)
                data[i] = rng_sym(&seed, 1.0f);
            bm_rf_das_params dp = {
                n_rx, n_s, n_pts, (bm_rf_signal_kind)kind,
                (bm_rf_das_interp)interp, 20e6f, 1540.0f, 1e-5f,
                kind == 1 ? 3.5e6f : 0.0f, {0.0f, 0.0f, 0.0f}, 0u,
                (kind == 1 ? BM_RF_FLAG_DAS_TWO_WAY : 0u)};
            CHECK(bm_cpu_rf_beamform_das_f32(data, rx_pos, pts, apod, out, &dp,
                                             NULL) == BM_OK,
                  "cpu das ok");
            ref_das_f64(data, rx_pos, pts, apod, gold, &dp);
            double rl2 = rel_l2_f32_f64(out, gold, n_pts * el);
            CHECK(rl2 < 1e-4, "cpu das k=%d i=%d rel_l2=%g", kind, interp, rl2);
            free(data); free(out); free(gold);
        }
    }

    // Synthetic 3D point scatterer focus + exact 10*log10(n_rx) dB array gain
    const float sx = 0.004f, sy = 0.0f, sz = 0.012f;
    const float fs = 40e6f, c_s = 1540.0f, f0 = 4.0e6f;
    float *echo = (float *)calloc((size_t)n_rx * n_s, sizeof(float));
    for (uint32_t r = 0u; r < n_rx; r++) {
        double dx = sx - rx_pos[3u * r], dy = sy - rx_pos[3u * r + 1u],
               dz = sz - rx_pos[3u * r + 2u];
        double tau = sqrt(dx * dx + dy * dy + dz * dz) / c_s;
        for (uint32_t s = 0u; s < n_s; s++) {
            double dt = (double)s / fs - tau;
            double env = exp(-0.5 * (dt * 3e6) * (dt * 3e6));
            echo[(size_t)r * n_s + s] = (float)(env * cos(TEST_TWO_PI * f0 * dt));
        }
    }
    const uint32_t gx = 41u;
    float *grid = (float *)malloc(gx * 3u * sizeof(float));
    for (uint32_t i = 0u; i < gx; i++) {
        grid[3u * i] = -0.010f + 0.0005f * (float)i; // bin 28 is exact x=0.004!
        grid[3u * i + 1u] = sy;
        grid[3u * i + 2u] = sz;
    }
    float *bf = (float *)malloc(gx * sizeof(float));
    bm_rf_das_params fp = {n_rx, n_s, gx, BM_RF_SIGNAL_REAL, BM_RF_INTERP_CUBIC,
                           fs, c_s, 0.0f, 0.0f, {0, 0, 0}, 0u, 0u};
    CHECK(bm_cpu_rf_beamform_das_f32(echo, rx_pos, grid, NULL, bf, &fp, NULL) ==
              BM_OK,
          "das scatterer ok");
    uint32_t best_i = 0u;
    float best_v = -1.0f;
    for (uint32_t i = 0u; i < gx; i++) {
        if (fabsf(bf[i]) > best_v) { best_v = fabsf(bf[i]); best_i = i; }
    }
    CHECK(best_i == 28u, "das focus peak %u != 28", best_i);
    CHECK(fabsf(best_v - (float)n_rx) < 0.1f, "das coherent sum %.3f vs %u",
          best_v, n_rx);
    free(echo); free(grid); free(bf); free(rx_pos); free(pts); free(apod);

    // 2. Frequency-domain beamforming (small NEON + large Dual-SME2) & 10*log10(M) array gain
    const uint32_t f_cases[2][4] = {{3u, 7u, 11u, 5u}, {2u, 32u, 32u, 40u}};
    for (int ci = 0; ci < 2; ci++) {
        bm_rf_beamform_freq_params bp = {f_cases[ci][0], f_cases[ci][1],
                                         f_cases[ci][2], f_cases[ci][3], 0u,
                                         ci == 0 ? BM_RF_FLAG_NO_CONJ_W : 0u};
        size_t wn = (size_t)bp.n_freq * bp.n_beams * bp.n_rx * 2u;
        size_t xn = (size_t)bp.n_freq * bp.n_rx * bp.n_snap * 2u;
        size_t yn = (size_t)bp.n_freq * bp.n_beams * bp.n_snap * 2u;
        float *W = (float *)malloc(wn * sizeof(float));
        float *X = (float *)malloc(xn * sizeof(float));
        float *Y = (float *)malloc(yn * sizeof(float));
        double *G = (double *)malloc(yn * sizeof(double));
        for (size_t i = 0u; i < wn; i++) W[i] = rng_sym(&seed, 1.0f);
        for (size_t i = 0u; i < xn; i++) X[i] = rng_sym(&seed, 1.0f);
        CHECK(bm_cpu_rf_beamform_freq_f32(W, X, Y, &bp, NULL) == BM_OK,
              "cpu bf_freq ok");
        ref_bf_freq_f64(W, X, G, &bp);
        double rl2 = rel_l2_f32_f64(Y, G, yn);
        CHECK(rl2 < 1e-5, "cpu bf_freq c=%d rel_l2=%g", ci, rl2);
        free(W); free(X); free(Y); free(G);
    }
    return 0;
}

static void build_ula_steering(float *st, uint32_t M, uint32_t G, double deg_lo,
                               double deg_hi)
{
    for (uint32_t g = 0u; g < G; g++) {
        double deg = deg_lo + (deg_hi - deg_lo) * (double)g / (double)(G - 1u);
        double s = sin(deg * TEST_PI / 180.0);
        for (uint32_t m = 0u; m < M; m++) {
            double ph = -TEST_PI * (double)m * s; // d = lambda / 2
            st[((size_t)g * M + m) * 2u] = (float)cos(ph);
            st[((size_t)g * M + m) * 2u + 1u] = (float)sin(ph);
        }
    }
}

static int test_cpu_doa(void)
{
    uint64_t seed = 0x12905ull;
    // 1. Pure-double parity across MVDR (+ weights + FBSS) and MUSIC (M = 16, 36)
    const uint32_t M_list[2] = {16u, 36u};
    for (int mi = 0; mi < 2; mi++) {
        const uint32_t B = 2u, M = M_list[mi], K = 128u, G = 91u;
        float *X = (float *)malloc((size_t)B * M * K * 8u);
        float *st = (float *)malloc((size_t)G * M * 8u);
        build_ula_steering(st, M, G, -60.0, 60.0);
        for (size_t i = 0u; i < (size_t)B * M * K * 2u; i++)
            X[i] = rng_sym(&seed, 1.0f);

        // MVDR with weights + FBSS
        bm_rf_doa_params mp = {B, M, K, G, 0u, BM_RF_DOA_MVDR, 1e-2f, 0.0f, 0u,
                               0u, BM_RF_FLAG_DOA_FBSS};
        float *sp = (float *)malloc((size_t)B * G * sizeof(float));
        float *w = (float *)malloc((size_t)B * G * M * 8u);
        double *gsp = (double *)malloc((size_t)B * G * sizeof(double));
        double *gw = (double *)malloc((size_t)B * G * M * 2u * sizeof(double));
        CHECK(bm_cpu_rf_mvdr_music_f32(X, st, sp, w, NULL, &mp, NULL) == BM_OK,
              "cpu mvdr M=%u ok", M);
        ref_doa_f64(X, st, gsp, gw, NULL, &mp);
        CHECK(rel_l2_f32_f64(sp, gsp, B * G) < 1e-4, "cpu mvdr spec M=%u", M);
        CHECK(rel_l2_f32_f64(w, gw, B * G * M * 2u) < 1e-4, "cpu mvdr w M=%u", M);

        // MUSIC with ascending eigenvalues
        bm_rf_doa_params up = {B, M, K, G, 2u, BM_RF_DOA_MUSIC, 1e-3f, 0.0f, 16u,
                               0u, 0u};
        float *ev = (float *)malloc((size_t)B * M * sizeof(float));
        double *gev = (double *)malloc((size_t)B * M * sizeof(double));
        CHECK(bm_cpu_rf_mvdr_music_f32(X, st, sp, NULL, ev, &up, NULL) == BM_OK,
              "cpu music M=%u ok", M);
        ref_doa_f64(X, st, gsp, NULL, gev, &up);
        CHECK(rel_l2_f32_f64(ev, gev, B * M) < 1e-4, "cpu music eig M=%u", M);
        CHECK(rel_l2_f32_f64(sp, gsp, B * G) < 1e-4, "cpu music spec M=%u", M);
        free(X); free(st); free(sp); free(w); free(gsp); free(gw); free(ev); free(gev);
    }

    // 2. Super-resolution separation of TWO closely spaced sources INSIDE the Rayleigh beamwidth!
    // M = 16 ULA -> Rayleigh beamwidth = arcsin(2/16) = 7.18 deg.
    // Place two sources at -2.0 deg and +2.0 deg (4.0 deg separation < 7.18 deg!).
    const uint32_t M = 16u, K = 512u, G = 241u; // -30..+30 deg in 0.25 deg steps!
    float *st = (float *)malloc((size_t)G * M * 8u);
    build_ula_steering(st, M, G, -30.0, 30.0);
    // Grid indices: -2.0 deg -> idx 112, 0.0 deg -> idx 120, +2.0 deg -> idx 128!
    float *X = (float *)calloc((size_t)M * K * 2u, sizeof(float));
    const double snr_amp = 4.0;
    const double noise_std = 0.2;
    const double s1 = sin(-2.0 * TEST_PI / 180.0);
    const double s2 = sin(+2.0 * TEST_PI / 180.0);
    for (uint32_t k = 0u; k < K; k++) {
        double a1r, a1i, a2r, a2i;
        rng_gauss2(&seed, &a1r, &a1i);
        rng_gauss2(&seed, &a2r, &a2i);
        a1r *= snr_amp; a1i *= snr_amp;
        a2r *= snr_amp; a2i *= snr_amp;
        for (uint32_t m = 0u; m < M; m++) {
            double p1 = -TEST_PI * (double)m * s1;
            double p2 = -TEST_PI * (double)m * s2;
            double n0, n1;
            rng_gauss2(&seed, &n0, &n1);
            double vr = (cos(p1) * a1r - sin(p1) * a1i) +
                        (cos(p2) * a2r - sin(p2) * a2i) + noise_std * n0;
            double vi = (cos(p1) * a1i + sin(p1) * a1r) +
                        (cos(p2) * a2i + sin(p2) * a2r) + noise_std * n1;
            X[((size_t)m * K + k) * 2u] = (float)vr;
            X[((size_t)m * K + k) * 2u + 1u] = (float)vi;
        }
    }
    // Check conventional beamformer cannot resolve (dip at 0 deg <= 0):
    float *y_conv = (float *)malloc((size_t)G * K * 8u);
    bm_rf_beamform_freq_params cbp = {1u, G, M, K, 0u, 0u};
    CHECK(bm_cpu_rf_beamform_freq_f32(st, X, y_conv, &cbp, NULL) == BM_OK,
          "conv bf ok");
    double conv_m2 = 0.0, conv_0 = 0.0, conv_p2 = 0.0;
    for (uint32_t k = 0u; k < K; k++) {
        float r0 = y_conv[(112u * K + k) * 2u], i0 = y_conv[(112u * K + k) * 2u + 1u];
        float r1 = y_conv[(120u * K + k) * 2u], i1 = y_conv[(120u * K + k) * 2u + 1u];
        float r2 = y_conv[(128u * K + k) * 2u], i2 = y_conv[(128u * K + k) * 2u + 1u];
        conv_m2 += r0 * r0 + i0 * i0;
        conv_0 += r1 * r1 + i1 * i1;
        conv_p2 += r2 * r2 + i2 * i2;
    }
    CHECK(conv_0 > 0.9 * fmin(conv_m2, conv_p2), "conv should merge sources");
    free(y_conv);

    // MUSIC MUST cleanly separate -2.0 deg (idx 112) and +2.0 deg (idx 128) with deep valley at 0 deg (idx 120)!
    float *spec_m = (float *)malloc(G * sizeof(float));
    bm_rf_doa_params mus_p = {1u, M, K, G, 2u, BM_RF_DOA_MUSIC, 0.0f, 1e-12f,
                              16u, 0u, 0u};
    CHECK(bm_cpu_rf_mvdr_music_f32(X, st, spec_m, NULL, NULL, &mus_p, NULL) ==
              BM_OK,
          "music super-res ok");
    uint32_t pk1 = 100u, pk2 = 121u;
    for (uint32_t g = 100u; g < 120u; g++) if (spec_m[g] > spec_m[pk1]) pk1 = g;
    for (uint32_t g = 121u; g <= 140u; g++) if (spec_m[g] > spec_m[pk2]) pk2 = g;
    double deg1 = -30.0 + 0.25 * pk1, deg2 = -30.0 + 0.25 * pk2;
    CHECK(fabs(deg1 - (-2.0)) <= 0.5 && fabs(deg2 - 2.0) <= 0.5,
          "MUSIC super-res peaks %.2f, %.2f deg (expected -2, +2)", deg1, deg2);
    CHECK(spec_m[pk1] > 50.0f * spec_m[120] && spec_m[pk2] > 50.0f * spec_m[120],
          "MUSIC deep valley between Rayleigh sources");

    // 3. MVDR distortionless constraint w^H a(theta_0) == 1 + 0i AND > 40 dB jammer nulling!
    // Desired at 0 deg (idx 120), strong +30 dB jammer at +25 deg (idx 220)!
    memset(X, 0, (size_t)M * K * 8u);
    const double s_jam = sin(25.0 * TEST_PI / 180.0);
    for (uint32_t k = 0u; k < K; k++) {
        double sr, si, jr, ji;
        rng_gauss2(&seed, &sr, &si);
        rng_gauss2(&seed, &jr, &ji);
        jr *= 35.0; ji *= 35.0; // +30.9 dB jammer!
        for (uint32_t m = 0u; m < M; m++) {
            double pj = -TEST_PI * (double)m * s_jam;
            double n0, n1;
            rng_gauss2(&seed, &n0, &n1);
            X[((size_t)m * K + k) * 2u] =
                (float)(sr + (cos(pj) * jr - sin(pj) * ji) + 0.05 * n0);
            X[((size_t)m * K + k) * 2u + 1u] =
                (float)(si + (cos(pj) * ji + sin(pj) * jr) + 0.05 * n1);
        }
    }
    float *w_mvdr = (float *)malloc((size_t)G * M * 8u);
    bm_rf_doa_params mv_p = {1u, M, K, G, 0u, BM_RF_DOA_MVDR, 1e-4f, 1e-12f, 0u,
                             0u, 0u};
    CHECK(bm_cpu_rf_mvdr_music_f32(X, st, spec_m, w_mvdr, NULL, &mv_p, NULL) ==
              BM_OK,
          "mvdr jammer ok");
    // Check distortionless constraint at theta_0 = 0 deg (g = 120): w^H a(0) == 1 + 0i
    double cr = 0.0, ci = 0.0, jr = 0.0, ji = 0.0;
    const float *w0 = w_mvdr + 120u * M * 2u;
    const float *a0 = st + 120u * M * 2u;
    const float *aj = st + 220u * M * 2u; // +25 deg jammer steering vector
    for (uint32_t m = 0u; m < M; m++) {
        // conj(w0[m]) * a[m]
        cr += (double)w0[2u * m] * a0[2u * m] + (double)w0[2u * m + 1u] * a0[2u * m + 1u];
        ci += (double)w0[2u * m] * a0[2u * m + 1u] - (double)w0[2u * m + 1u] * a0[2u * m];
        jr += (double)w0[2u * m] * aj[2u * m] + (double)w0[2u * m + 1u] * aj[2u * m + 1u];
        ji += (double)w0[2u * m] * aj[2u * m + 1u] - (double)w0[2u * m + 1u] * aj[2u * m];
    }
    CHECK(hypot(cr - 1.0, ci) < 1e-5, "MVDR distortionless err=%g",
          hypot(cr - 1.0, ci));
    double null_db = -10.0 * log10(jr * jr + ji * ji + 1e-30);
    CHECK(null_db > 40.0, "MVDR jammer null depth %.2f dB (< 40 dB)", null_db);

    // 4. Rank-deficient covariance with diag_load == 0 returns BM_ERR_RANGE!
    memset(X, 0, (size_t)M * K * 8u);
    for (uint32_t k = 0u; k < K; k++) X[k * 2u] = 1.0f; // rank-1
    bm_rf_doa_params sing_p = {1u, M, K, 4u, 0u, BM_RF_DOA_MVDR, 0.0f, 1e-12f,
                               0u, 0u, 0u};
    CHECK(bm_cpu_rf_mvdr_music_f32(X, st, spec_m, NULL, NULL, &sing_p, NULL) ==
              BM_ERR_RANGE,
          "mvdr singular must return BM_ERR_RANGE");

    free(X); free(st); free(spec_m); free(w_mvdr);
    return 0;
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int fail;
} cpu_tsan_arg;

static void *cpu_tsan_thread(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    uint64_t s = 0x55001ull + a->tid * 997ull;
    float x[4 * 64 * 2], ref[16 * 2], out[4 * 64 * 2];
    for (size_t i = 0u; i < sizeof x / sizeof x[0]; i++) x[i] = rng_sym(&s, 1.0f);
    for (size_t i = 0u; i < sizeof ref / sizeof ref[0]; i++) ref[i] = rng_sym(&s, 1.0f);
    bm_rf_pulse_compress_params pcp = {4u, 64u, 16u, 64u, 64u, BM_RF_WIN_HANN, 2u, 0u};
    for (int it = 0; it < 4; it++) {
        if (bm_cpu_rf_pulse_compress_f32(x, ref, out, &pcp, NULL) != BM_OK) {
            a->fail = 1;
            return NULL;
        }
    }
    float pm[2 * 16 * 16];
    uint8_t mask[2 * 16 * 16];
    for (size_t i = 0u; i < 2 * 16 * 16; i++) pm[i] = 0.5f + (float)rng_u01(&s);
    bm_rf_cfar2d_params cfp = {2u, 16u, 16u, 1u, 1u, 2u, 2u, BM_RF_CFAR_CA,
                               BM_RF_RANGE_BC_MIRROR, 0u, 3.0f, 0u, 2u, 0u};
    if (bm_cpu_rf_cfar2d_f32(pm, mask, NULL, NULL, NULL, &cfp, NULL) != BM_OK) {
        a->fail = 1;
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
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_thread, &args[i]) == 0,
              "pthread_create cpu");
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fail == 0, "cpu tsan thread %u failed", i);
    }
    return 0;
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU / HETERO / Private / Canary / TSan Tests (hw label)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> make_private_from(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                       const void *src, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> priv = [dev newBufferWithLength:sz
                                          options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> stg = [dev newBufferWithLength:sz
                                             options:MTLResourceStorageModeShared];
        memcpy(stg.contents, src, bytes);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
        [blit copyFromBuffer:stg sourceOffset:0u toBuffer:priv
           destinationOffset:0u size:bytes];
        [blit endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return priv;
}

static void readback_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> priv, void *dst, size_t bytes)
{
    id<MTLBuffer> stg = [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                                         options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:priv sourceOffset:0u toBuffer:stg destinationOffset:0u
                    size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static int test_hw_gpu_parity(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil, "no Metal device");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        bm_gpu_rf *ctx = NULL;
        char msg[256] = "";
        CHECK(bm_gpu_rf_create((__bridge void *)dev, (__bridge void *)q,
                               BM_RF_GPU, &ctx, msg, sizeof msg) == BM_OK,
              "gpu create: %s", msg);
        uint64_t seed = 0x22901ull;

        // 1a. Pulse compression: TG sizes (16, 512, 4096) + Global fallback (8192, 16384)
        const uint32_t pc_ns[] = {16u, 512u, 4096u, 8192u, 16384u};
        const bm_rf_window pc_ws[] = {BM_RF_WIN_RECT, BM_RF_WIN_HANN,
                                      BM_RF_WIN_TAYLOR, BM_RF_WIN_HAMMING,
                                      BM_RF_WIN_BLACKMAN};
        for (size_t s = 0u; s < 5u; s++) {
            uint32_t N = pc_ns[s], B = N >= 8192u ? 2u : 4u;
            uint32_t rl = N > 64u ? 64u : 8u;
            id<MTLBuffer> bx = make_shared(dev, (size_t)B * N * 8u);
            id<MTLBuffer> br = make_shared(dev, (size_t)rl * 8u);
            id<MTLBuffer> bo = make_shared(dev, (size_t)B * N * 8u);
            float *xp = (float *)bx.contents, *rp = (float *)br.contents;
            for (size_t i = 0u; i < (size_t)B * N * 2u; i++) xp[i] = rng_sym(&seed, 1.0f);
            for (size_t i = 0u; i < (size_t)rl * 2u; i++) rp[i] = rng_sym(&seed, 1.0f);
            bm_rf_pulse_compress_params p = {B, N, rl, N, N, pc_ws[s], 0u, 0u};
            bm_rf_info info = {0};
            CHECK(bm_gpu_rf_pulse_compress_f32(ctx, (__bridge void *)bx,
                                               (__bridge void *)br,
                                               (__bridge void *)bo, &p,
                                               &info) == BM_OK,
                  "gpu pc N=%u ok", N);
            double *gold = (double *)malloc((size_t)B * N * 2u * sizeof(double));
            ref_pulse_compress_f64(xp, rp, gold, &p);
            double rl2 = rel_l2_f32_f64((const float *)bo.contents, gold,
                                        (size_t)B * N * 2u);
            CHECK(rl2 < 1e-5, "gpu pc N=%u rel_l2=%g", N, rl2);
            free(gold);
        }

        // 1b. Range-Doppler: SG path (n_dop=64, 512) + TG path (n_dop=1024), all 3 combine modes + LOG_DB
        const uint32_t rd_dops[] = {64u, 512u, 1024u};
        const bm_rf_rd_combine rd_cs[] = {BM_RF_RD_NONCOHERENT,
                                          BM_RF_RD_COHERENT, BM_RF_RD_PER_RX};
        for (int ci = 0; ci < 3; ci++) {
            uint32_t n_rx = 4u, np = rd_dops[ci] == 1024u ? 600u : rd_dops[ci];
            uint32_t ns = 256u, rl = 32u, nd = rd_dops[ci];
            size_t maps = rd_cs[ci] == BM_RF_RD_PER_RX ? n_rx : 1u;
            id<MTLBuffer> bc = make_shared(dev, (size_t)n_rx * np * ns * 8u);
            id<MTLBuffer> br = make_shared(dev, rl * 8u);
            id<MTLBuffer> bo = make_shared(dev, maps * nd * ns * 4u);
            float *cp = (float *)bc.contents, *rp = (float *)br.contents;
            for (size_t i = 0u; i < (size_t)n_rx * np * ns * 2u; i++)
                cp[i] = rng_sym(&seed, 0.5f);
            for (size_t i = 0u; i < rl * 2u; i++) rp[i] = rng_sym(&seed, 1.0f);
            bm_rf_range_doppler_params p = {
                n_rx, np, ns, rl, 256u, 256u, nd, BM_RF_WIN_HAMMING,
                BM_RF_WIN_TAYLOR, rd_cs[ci],
                ci == 1 ? BM_RF_OUT_LOG_DB : BM_RF_OUT_POWER, 1e-10f, 0u,
                ci == 0 ? BM_RF_FLAG_DOPPLER_SHIFT : 0u};
            CHECK(bm_gpu_rf_range_doppler_f32(ctx, (__bridge void *)bc,
                                              (__bridge void *)br,
                                              (__bridge void *)bo, &p,
                                              NULL) == BM_OK,
                  "gpu rd ci=%d ok", ci);
            double *gold = (double *)malloc(maps * nd * ns * sizeof(double));
            ref_range_doppler_f64(cp, rp, gold, &p);
            double rl2 =
                rel_l2_f32_f64((const float *)bo.contents, gold, maps * nd * ns);
            CHECK(rl2 < 1e-5, "gpu rd ci=%d rel_l2=%g", ci, rl2);
            free(gold);
        }

        // 2. 2D CFAR: CA, OS (all 3 ranks), GO, SO, tiled + large-window fallback + multi-block row scan
        {
            const uint32_t M = 3u, D = 128u, R = 64u; // 3*128 = 384 rows -> exercises 2-level Blelloch scan!
            const size_t cells = (size_t)M * D * R;
            id<MTLBuffer> bp = make_shared(dev, cells * 4u);
            id<MTLBuffer> bm = make_shared(dev, cells);
            id<MTLBuffer> bt = make_shared(dev, cells * 4u);
            id<MTLBuffer> bd = make_shared(dev, 512u * sizeof(bm_rf_cfar_det));
            id<MTLBuffer> bc = make_shared(dev, 4u);
            float *pw = (float *)bp.contents;
            for (size_t i = 0u; i < cells; i++) {
                double u = rng_u01(&seed);
                pw[i] = (float)(-log(u < 1e-9 ? 1e-9 : u));
            }
            pw[0 * D * R + 17 * R + 33] = 80.0f;
            pw[2 * D * R + 127 * R + 0] = 90.0f;

            for (int mth = 0; mth < 4; mth++) {
                bm_rf_cfar2d_params p = {
                    M, D, R, 1u, 2u, 2u, 3u, (bm_rf_cfar_method)mth,
                    (mth & 1) ? BM_RF_RANGE_BC_ZERO : BM_RF_RANGE_BC_MIRROR,
                    31u, 6.5f, 512u, 0u, BM_RF_FLAG_CFAR_NMS_3X3};
                CHECK(bm_gpu_rf_cfar2d_f32(ctx, (__bridge void *)bp,
                                           (__bridge void *)bm,
                                           (__bridge void *)bt,
                                           (__bridge void *)bd,
                                           (__bridge void *)bc, &p,
                                           NULL) == BM_OK,
                      "gpu cfar mth=%d", mth);
                uint8_t *gmask = (uint8_t *)malloc(cells);
                double *gthr = (double *)malloc(cells * sizeof(double));
                bm_rf_cfar_det *gdets =
                    (bm_rf_cfar_det *)malloc(512u * sizeof(bm_rf_cfar_det));
                uint32_t gcnt = 0u;
                ref_cfar2d_f64(pw, gmask, gthr, gdets, &gcnt, &p);
                double rl2 =
                    rel_l2_f32_f64((const float *)bt.contents, gthr, cells);
                CHECK(rl2 < 1e-5, "gpu cfar mth=%d thr rel_l2=%g", mth, rl2);
                const uint8_t *got_m = (const uint8_t *)bm.contents;
                uint32_t mm = 0u;
                for (size_t i = 0u; i < cells; i++)
                    if (got_m[i] != gmask[i] && fabs((double)pw[i] - gthr[i]) > 1e-4)
                        mm++;
                CHECK(mm == 0u, "gpu cfar mth=%d mask mm=%u", mth, mm);
                uint32_t got_cnt = *((const uint32_t *)bc.contents);
                CHECK(got_cnt == gcnt, "gpu cfar mth=%d cnt %u != %u", mth,
                      got_cnt, gcnt);
                const bm_rf_cfar_det *got_d = (const bm_rf_cfar_det *)bd.contents;
                for (uint32_t k = 0u; k < got_cnt && k < 512u; k++) {
                    CHECK(got_d[k].map_idx == gdets[k].map_idx &&
                              got_d[k].doppler_idx == gdets[k].doppler_idx &&
                              got_d[k].range_idx == gdets[k].range_idx,
                          "gpu cfar det[%u] order mismatch", k);
                }
                free(gmask); free(gthr); free(gdets);
            }
            // Large-window global fallback (hd = 18 > 16) with detection compaction
            bm_rf_cfar2d_params lp = {1u, 64u, 64u, 2u, 2u, 16u, 16u,
                                      BM_RF_CFAR_CA, BM_RF_RANGE_BC_MIRROR, 0u,
                                      5.0f, 512u, 0u, 0u};
            CHECK(bm_gpu_rf_cfar2d_f32(ctx, (__bridge void *)bp,
                                       (__bridge void *)bm, (__bridge void *)bt,
                                       (__bridge void *)bd, (__bridge void *)bc,
                                       &lp, NULL) == BM_OK,
                  "gpu cfar large-win ok");
            double *gthr = (double *)malloc(64u * 64u * sizeof(double));
            bm_rf_cfar_det *gdets =
                (bm_rf_cfar_det *)malloc(512u * sizeof(bm_rf_cfar_det));
            uint32_t gcnt = 0u;
            ref_cfar2d_f64(pw, NULL, gthr, gdets, &gcnt, &lp);
            CHECK(rel_l2_f32_f64((const float *)bt.contents, gthr, 64u * 64u) <
                      1e-5,
                  "gpu cfar large-win parity");
            uint32_t got_lcnt = *((const uint32_t *)bc.contents);
            CHECK(got_lcnt == gcnt, "gpu cfar large-win cnt %u != %u", got_lcnt,
                  gcnt);
            const bm_rf_cfar_det *got_ld = (const bm_rf_cfar_det *)bd.contents;
            for (uint32_t k = 0u; k < got_lcnt && k < 512u; k++) {
                CHECK(got_ld[k].map_idx == gdets[k].map_idx &&
                          got_ld[k].doppler_idx == gdets[k].doppler_idx &&
                          got_ld[k].range_idx == gdets[k].range_idx,
                      "gpu cfar large-win det[%u] mismatch", k);
            }
            free(gthr); free(gdets);
        }

        // 3a & 3b. DAS + Frequency-Domain Beamforming (MMA + gen)
        {
            const uint32_t nr = 32u, ns = 256u, np = 130u;
            id<MTLBuffer> bd = make_shared(dev, nr * ns * 8u);
            id<MTLBuffer> bp = make_shared(dev, nr * 3u * 4u);
            id<MTLBuffer> bpts = make_shared(dev, np * 3u * 4u);
            id<MTLBuffer> bap = make_shared(dev, np * nr * 4u);
            id<MTLBuffer> bo = make_shared(dev, np * 8u);
            for (size_t i = 0u; i < nr * ns * 2u; i++)
                ((float *)bd.contents)[i] = rng_sym(&seed, 1.0f);
            for (uint32_t r = 0u; r < nr; r++) {
                ((float *)bp.contents)[3u * r] = ((float)r - 15.5f) * 0.0005f;
                ((float *)bp.contents)[3u * r + 1u] = 0.0f;
                ((float *)bp.contents)[3u * r + 2u] = 0.0f;
            }
            for (uint32_t p = 0u; p < np; p++) {
                ((float *)bpts.contents)[3u * p] = rng_sym(&seed, 0.004f);
                ((float *)bpts.contents)[3u * p + 1u] = rng_sym(&seed, 0.002f);
                ((float *)bpts.contents)[3u * p + 2u] =
                    0.004f + 0.004f * (float)rng_u01(&seed);
                for (uint32_t r = 0u; r < nr; r++)
                    ((float *)bap.contents)[p * nr + r] =
                        0.5f + 0.5f * (float)rng_u01(&seed);
            }
            bm_rf_das_params dp = {nr, ns, np, BM_RF_SIGNAL_COMPLEX,
                                   BM_RF_INTERP_CUBIC, 20e6f, 1540.0f, 0.0f,
                                   2.5e6f, {0.0f, 0.0f, 0.0f}, 0u,
                                   BM_RF_FLAG_DAS_TWO_WAY |
                                       BM_RF_FLAG_PER_POINT_APOD};
            CHECK(bm_gpu_rf_beamform_das_f32(
                      ctx, (__bridge void *)bd, (__bridge void *)bp,
                      (__bridge void *)bpts, (__bridge void *)bap,
                      (__bridge void *)bo, &dp, NULL) == BM_OK,
                  "gpu das cplx ok");
            double *gold = (double *)malloc(np * 2u * sizeof(double));
            ref_das_f64((const float *)bd.contents, (const float *)bp.contents,
                        (const float *)bpts.contents,
                        (const float *)bap.contents, gold, &dp);
            CHECK(rel_l2_f32_f64((const float *)bo.contents, gold, np * 2u) <
                      1e-4,
                  "gpu das cplx parity");
            free(gold);

            // Freq BF: MMA path (37x45x53 ragged) and gen path (n_snap = 1)
            const uint32_t bf_sh[2][4] = {{2u, 37u, 45u, 53u}, {2u, 11u, 13u, 1u}};
            for (int bi = 0; bi < 2; bi++) {
                bm_rf_beamform_freq_params fp = {bf_sh[bi][0], bf_sh[bi][1],
                                                 bf_sh[bi][2], bf_sh[bi][3], 0u,
                                                 0u};
                size_t wn = (size_t)fp.n_freq * fp.n_beams * fp.n_rx * 8u;
                size_t xn = (size_t)fp.n_freq * fp.n_rx * fp.n_snap * 8u;
                size_t yn = (size_t)fp.n_freq * fp.n_beams * fp.n_snap * 8u;
                id<MTLBuffer> bw = make_shared(dev, wn);
                id<MTLBuffer> bx = make_shared(dev, xn);
                id<MTLBuffer> by = make_shared(dev, yn);
                for (size_t i = 0u; i < wn / 4u; i++)
                    ((float *)bw.contents)[i] = rng_sym(&seed, 1.0f);
                for (size_t i = 0u; i < xn / 4u; i++)
                    ((float *)bx.contents)[i] = rng_sym(&seed, 1.0f);
                CHECK(bm_gpu_rf_beamform_freq_f32(ctx, (__bridge void *)bw,
                                                  (__bridge void *)bx,
                                                  (__bridge void *)by, &fp,
                                                  NULL) == BM_OK,
                      "gpu bf_freq bi=%d", bi);
                double *g = (double *)malloc((yn / 4u) * sizeof(double));
                ref_bf_freq_f64((const float *)bw.contents,
                                (const float *)bx.contents, g, &fp);
                CHECK(rel_l2_f32_f64((const float *)by.contents, g, yn / 4u) <
                          1e-5,
                      "gpu bf_freq bi=%d parity", bi);
                free(g);
            }
        }

        // 4. MVDR (spec_mma + mvdr_weights) & MUSIC (sg32 M=8,16,32 + jac64 M=48,64)
        const uint32_t doa_ms[] = {8u, 16u, 32u, 48u, 64u};
        for (size_t mi = 0u; mi < 5u; mi++) {
            const uint32_t B = 3u, M = doa_ms[mi], K = 128u, G = 90u;
            id<MTLBuffer> bx = make_shared(dev, (size_t)B * M * K * 8u);
            id<MTLBuffer> bst = make_shared(dev, (size_t)G * M * 8u);
            id<MTLBuffer> bsp = make_shared(dev, (size_t)B * G * 4u);
            id<MTLBuffer> bw = make_shared(dev, (size_t)B * G * M * 8u);
            id<MTLBuffer> bev = make_shared(dev, (size_t)B * M * 4u);
            build_ula_steering((float *)bst.contents, M, G, -60.0, 60.0);
            for (size_t i = 0u; i < (size_t)B * M * K * 2u; i++)
                ((float *)bx.contents)[i] = rng_sym(&seed, 1.0f);

            // MVDR spec-only (MMA path)
            bm_rf_doa_params mp = {B, M, K, G, 0u, BM_RF_DOA_MVDR, 2e-2f, 0.0f,
                                   0u, 0u, (mi & 1u) ? BM_RF_FLAG_DOA_FBSS : 0u};
            CHECK(bm_gpu_rf_mvdr_music_f32(ctx, (__bridge void *)bx,
                                           (__bridge void *)bst,
                                           (__bridge void *)bsp, NULL, NULL,
                                           &mp, NULL) == BM_OK,
                  "gpu mvdr spec M=%u", M);
            double *gsp = (double *)malloc((size_t)B * G * sizeof(double));
            double *gw = (double *)malloc((size_t)B * G * M * 2u * sizeof(double));
            double *gev = (double *)malloc((size_t)B * M * sizeof(double));
            ref_doa_f64((const float *)bx.contents, (const float *)bst.contents,
                        gsp, gw, NULL, &mp);
            double rl2 = rel_l2_f32_f64((const float *)bsp.contents, gsp, B * G);
            CHECK(rl2 < 1e-4, "gpu mvdr spec M=%u rel_l2=%g", M, rl2);

            // MVDR with weights
            CHECK(bm_gpu_rf_mvdr_music_f32(ctx, (__bridge void *)bx,
                                           (__bridge void *)bst,
                                           (__bridge void *)bsp,
                                           (__bridge void *)bw, NULL, &mp,
                                           NULL) == BM_OK,
                  "gpu mvdr w M=%u", M);
            CHECK(rel_l2_f32_f64((const float *)bw.contents, gw,
                                 B * G * M * 2u) < 1e-4,
                  "gpu mvdr w M=%u parity", M);

            // MUSIC with eigenvalues
            bm_rf_doa_params up = {B, M, K, G, 2u, BM_RF_DOA_MUSIC, 2e-3f, 0.0f,
                                   16u, 0u, 0u};
            bm_rf_info minfo = {0};
            CHECK(bm_gpu_rf_mvdr_music_f32(ctx, (__bridge void *)bx,
                                           (__bridge void *)bst,
                                           (__bridge void *)bsp, NULL,
                                           (__bridge void *)bev, &up,
                                           &minfo) == BM_OK,
                  "gpu music M=%u", M);
            ref_doa_f64((const float *)bx.contents, (const float *)bst.contents,
                        gsp, NULL, gev, &up);
            double ev_e = rel_l2_f32_f64((const float *)bev.contents, gev, B * M);
            double sp_e = rel_l2_f32_f64((const float *)bsp.contents, gsp, B * G);
            CHECK(ev_e < 1e-4 && sp_e < 1e-4,
                  "gpu music M=%u ev=%g sp=%g sw=%u", M, ev_e, sp_e,
                  minfo.jacobi_sweeps);
            free(gsp); free(gw); free(gev);
        }

        bm_gpu_rf_free(ctx);
    }
    return 0;
}

static int test_hw_error_codes(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        bm_gpu_rf *ctx = NULL;
        CHECK(bm_gpu_rf_create((__bridge void *)dev, (__bridge void *)q,
                               BM_RF_GPU, &ctx, NULL, 0u) == BM_OK,
              "err create");

        // 1. Distinct summary_out[3]: CFAR NaN -> 1.0f vs negative power -> 2.0f
        id<MTLBuffer> bp = make_shared(dev, 16u * 16u * 4u);
        id<MTLBuffer> bm = make_shared(dev, 16u * 16u);
        id<MTLBuffer> bsum = make_shared(dev, 16u);
        for (uint32_t i = 0u; i < 256u; i++) ((float *)bp.contents)[i] = 1.0f;
        ((float *)bp.contents)[42] = NAN;
        bm_rf_cfar2d_params cp = {1u, 16u, 16u, 1u, 1u, 2u, 2u, BM_RF_CFAR_CA,
                                  BM_RF_RANGE_BC_MIRROR, 0u, 3.0f, 0u, 0u, 0u};
        CHECK(bm_gpu_rf_cfar2d_f32(ctx, (__bridge void *)bp, (__bridge void *)bm,
                                   NULL, NULL, NULL, &cp, NULL) ==
                  BM_ERR_NONFINITE,
              "cfar NaN -> NONFINITE");
        id<MTLCommandBuffer> cb1 = [q commandBuffer];
        CHECK(bm_gpu_rf_cfar2d_f32_encode(ctx, (__bridge void *)cb1,
                                          (__bridge void *)bp, 0u,
                                          (__bridge void *)bm, 0u, NULL, 0u,
                                          NULL, 0u, NULL, 0u,
                                          (__bridge void *)bsum, 0u, &cp) ==
                  BM_OK,
              "cfar encode NaN");
        [cb1 commit];
        [cb1 waitUntilCompleted];
        CHECK(((const float *)bsum.contents)[3] == 1.0f,
              "summary[3] NaN != 1.0f (%g)", ((const float *)bsum.contents)[3]);

        ((float *)bp.contents)[42] = -0.5f;
        CHECK(bm_gpu_rf_cfar2d_f32(ctx, (__bridge void *)bp, (__bridge void *)bm,
                                   NULL, NULL, NULL, &cp, NULL) == BM_ERR_RANGE,
              "cfar neg -> RANGE");
        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        CHECK(bm_gpu_rf_cfar2d_f32_encode(ctx, (__bridge void *)cb2,
                                          (__bridge void *)bp, 0u,
                                          (__bridge void *)bm, 0u, NULL, 0u,
                                          NULL, 0u, NULL, 0u,
                                          (__bridge void *)bsum, 0u, &cp) ==
                  BM_OK,
              "cfar encode neg");
        [cb2 commit];
        [cb2 waitUntilCompleted];
        CHECK(((const float *)bsum.contents)[3] == 2.0f,
              "summary[3] neg != 2.0f (%g)", ((const float *)bsum.contents)[3]);

        // 2. MVDR singular (rank-1, diag_load = 0) -> BM_ERR_RANGE & summary[3] == 2.0f
        id<MTLBuffer> bx = make_shared(dev, 8u * 16u * 8u);
        id<MTLBuffer> bst = make_shared(dev, 4u * 8u * 8u);
        id<MTLBuffer> bsp = make_shared(dev, 4u * 4u);
        memset(bx.contents, 0, 8u * 16u * 8u);
        for (uint32_t k = 0u; k < 16u; k++) ((float *)bx.contents)[2u * k] = 1.0f;
        build_ula_steering((float *)bst.contents, 8u, 4u, -30.0, 30.0);
        bm_rf_doa_params dp = {1u, 8u, 16u, 4u, 0u, BM_RF_DOA_MVDR, 0.0f, 1e-12f,
                               0u, 0u, 0u};
        CHECK(bm_gpu_rf_mvdr_music_f32(ctx, (__bridge void *)bx,
                                       (__bridge void *)bst,
                                       (__bridge void *)bsp, NULL, NULL, &dp,
                                       NULL) == BM_ERR_RANGE,
              "gpu mvdr singular -> RANGE");
        id<MTLCommandBuffer> cb3 = [q commandBuffer];
        CHECK(bm_gpu_rf_mvdr_music_f32_encode(ctx, (__bridge void *)cb3,
                                              (__bridge void *)bx, 0u,
                                              (__bridge void *)bst, 0u,
                                              (__bridge void *)bsp, 0u, NULL, 0u,
                                              NULL, 0u, (__bridge void *)bsum,
                                              0u, &dp) == BM_OK,
              "mvdr encode singular");
        [cb3 commit];
        [cb3 waitUntilCompleted];
        CHECK(((const float *)bsum.contents)[3] == 2.0f,
              "mvdr singular summary[3] != 2.0f");

        bm_gpu_rf_free(ctx);
    }
    return 0;
}

static int test_hw_private_matrix(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        bm_gpu_rf *c_cpu = NULL, *c_het = NULL, *c_gpu = NULL, *c_auto = NULL;
        CHECK(bm_gpu_rf_create((__bridge void *)dev, (__bridge void *)q,
                               BM_RF_CPU, &c_cpu, NULL, 0u) == BM_OK, "c_cpu");
        CHECK(bm_gpu_rf_create((__bridge void *)dev, (__bridge void *)q,
                               BM_RF_HETERO, &c_het, NULL, 0u) == BM_OK, "c_het");
        CHECK(bm_gpu_rf_create((__bridge void *)dev, (__bridge void *)q,
                               BM_RF_GPU, &c_gpu, NULL, 0u) == BM_OK, "c_gpu");
        CHECK(bm_gpu_rf_create((__bridge void *)dev, (__bridge void *)q,
                               BM_RF_AUTO, &c_auto, NULL, 0u) == BM_OK, "c_auto");

        // Minimal 1-item edge shapes on ALL 6 operations!
        // 1a. Pulse compress (batch = 1)
        {
            float x[16 * 2], ref[8 * 2], out[16 * 2];
            for (int i = 0; i < 32; i++) x[i] = 0.25f * (float)(i + 1);
            for (int i = 0; i < 16; i++) ref[i] = 0.5f;
            bm_rf_pulse_compress_params p = {1u, 16u, 8u, 16u, 16u, BM_RF_WIN_RECT, 0u, 0u};
            id<MTLBuffer> sx = make_shared(dev, sizeof x);
            id<MTLBuffer> sr = make_shared(dev, sizeof ref);
            id<MTLBuffer> so = make_shared(dev, sizeof out);
            memcpy(sx.contents, x, sizeof x);
            memcpy(sr.contents, ref, sizeof ref);
            id<MTLBuffer> px = make_private_from(dev, q, x, sizeof x);
            id<MTLBuffer> pr = make_private_from(dev, q, ref, sizeof ref);
            id<MTLBuffer> po = make_private_from(dev, q, NULL, sizeof out);
            // Every active slot rejected under CPU and HETERO
            for (int sl = 0; sl < 3; sl++) {
                void *ax = (__bridge void *)(sl == 0 ? px : sx);
                void *ar = (__bridge void *)(sl == 1 ? pr : sr);
                void *ao = (__bridge void *)(sl == 2 ? po : so);
                CHECK(bm_gpu_rf_pulse_compress_f32(c_cpu, ax, ar, ao, &p, NULL) == BM_ERR_ARG,
                      "pc priv cpu sl=%d", sl);
                CHECK(bm_gpu_rf_pulse_compress_f32(c_het, ax, ar, ao, &p, NULL) == BM_ERR_ARG,
                      "pc priv het sl=%d", sl);
            }
            // All-private succeeds at batch=1 on GPU and AUTO!
            CHECK(bm_gpu_rf_pulse_compress_f32(c_gpu, (__bridge void *)px, (__bridge void *)pr,
                                               (__bridge void *)po, &p, NULL) == BM_OK,
                  "pc all-priv gpu B=1");
            CHECK(bm_gpu_rf_pulse_compress_f32(c_auto, (__bridge void *)px, (__bridge void *)pr,
                                               (__bridge void *)po, &p, NULL) == BM_OK,
                  "pc all-priv auto B=1");
            readback_private(dev, q, po, out, sizeof out);
            double gold[32];
            ref_pulse_compress_f64(x, ref, gold, &p);
            CHECK(rel_l2_f32_f64(out, gold, 32u) < 1e-5, "pc priv B=1 parity");
        }

        // 1b. Range-Doppler (n_rx = 1, n_pulses = 1, n_samples = 16)
        {
            float cpi[16 * 2], ref[8 * 2], out[16 * 16];
            for (int i = 0; i < 32; i++) cpi[i] = 0.2f * (float)(i + 1);
            for (int i = 0; i < 16; i++) ref[i] = 0.3f;
            bm_rf_range_doppler_params p = {1u, 1u, 16u, 8u, 16u, 16u, 16u,
                                            BM_RF_WIN_RECT, BM_RF_WIN_RECT,
                                            BM_RF_RD_NONCOHERENT, BM_RF_OUT_POWER,
                                            0.0f, 0u, 0u};
            id<MTLBuffer> sc = make_shared(dev, sizeof cpi), sr = make_shared(dev, sizeof ref),
                          so = make_shared(dev, sizeof out);
            memcpy(sc.contents, cpi, sizeof cpi); memcpy(sr.contents, ref, sizeof ref);
            id<MTLBuffer> pc = make_private_from(dev, q, cpi, sizeof cpi),
                          pr = make_private_from(dev, q, ref, sizeof ref),
                          po = make_private_from(dev, q, NULL, sizeof out);
            for (int sl = 0; sl < 3; sl++) {
                void *ac = (__bridge void *)(sl == 0 ? pc : sc);
                void *ar = (__bridge void *)(sl == 1 ? pr : sr);
                void *ao = (__bridge void *)(sl == 2 ? po : so);
                CHECK(bm_gpu_rf_range_doppler_f32(c_cpu, ac, ar, ao, &p, NULL) == BM_ERR_ARG,
                      "rd priv cpu sl=%d", sl);
                CHECK(bm_gpu_rf_range_doppler_f32(c_het, ac, ar, ao, &p, NULL) == BM_ERR_ARG,
                      "rd priv het sl=%d", sl);
            }
            CHECK(bm_gpu_rf_range_doppler_f32(c_auto, (__bridge void *)pc, (__bridge void *)pr,
                                              (__bridge void *)po, &p, NULL) == BM_OK,
                  "rd all-priv auto n_rx=1");
            readback_private(dev, q, po, out, sizeof out);
            double gold[256];
            ref_range_doppler_f64(cpi, ref, gold, &p);
            CHECK(rel_l2_f32_f64(out, gold, 256u) < 1e-5, "rd priv n_rx=1 parity");
        }

        // 2. 2D CFAR (n_maps = 1, 8x8)
        {
            float pw[64];
            for (int i = 0; i < 64; i++) pw[i] = 1.0f + 0.01f * (float)i;
            pw[27] = 30.0f;
            bm_rf_cfar2d_params p = {1u, 8u, 8u, 1u, 1u, 1u, 1u, BM_RF_CFAR_CA,
                                     BM_RF_RANGE_BC_MIRROR, 0u, 5.0f, 16u, 0u, 0u};
            id<MTLBuffer> sp = make_shared(dev, sizeof pw), sm = make_shared(dev, 64u),
                          st = make_shared(dev, sizeof pw),
                          sd = make_shared(dev, 16u * sizeof(bm_rf_cfar_det)),
                          sc = make_shared(dev, 4u);
            memcpy(sp.contents, pw, sizeof pw);
            id<MTLBuffer> pp = make_private_from(dev, q, pw, sizeof pw),
                          pm = make_private_from(dev, q, NULL, 64u),
                          pt = make_private_from(dev, q, NULL, sizeof pw),
                          pd = make_private_from(dev, q, NULL, 16u * sizeof(bm_rf_cfar_det)),
                          pc = make_private_from(dev, q, NULL, 4u);
            for (int sl = 0; sl < 5; sl++) {
                void *ap = (__bridge void *)(sl == 0 ? pp : sp);
                void *am = (__bridge void *)(sl == 1 ? pm : sm);
                void *at = (__bridge void *)(sl == 2 ? pt : st);
                void *ad = (__bridge void *)(sl == 3 ? pd : sd);
                void *ac = (__bridge void *)(sl == 4 ? pc : sc);
                CHECK(bm_gpu_rf_cfar2d_f32(c_cpu, ap, am, at, ad, ac, &p, NULL) == BM_ERR_ARG,
                      "cfar priv cpu sl=%d", sl);
                CHECK(bm_gpu_rf_cfar2d_f32(c_het, ap, am, at, ad, ac, &p, NULL) == BM_ERR_ARG,
                      "cfar priv het sl=%d", sl);
            }
            CHECK(bm_gpu_rf_cfar2d_f32(c_auto, (__bridge void *)pp, (__bridge void *)pm,
                                       (__bridge void *)pt, (__bridge void *)pd,
                                       (__bridge void *)pc, &p, NULL) == BM_OK,
                  "cfar all-priv auto M=1");
            uint32_t cnt = 0u;
            readback_private(dev, q, pc, &cnt, 4u);
            CHECK(cnt == 1u, "cfar priv M=1 det_cnt=%u", cnt);
        }

        // 3a. DAS (n_rx = 1, n_pts = 1)
        {
            float rd[16] = {0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12, 13, 14, 15};
            float rp[3] = {0, 0, 0}, pt[3] = {0, 0, 0.001f}, ap[1] = {1.0f}, out[1];
            bm_rf_das_params p = {1u, 16u, 1u, BM_RF_SIGNAL_REAL, BM_RF_INTERP_LINEAR,
                                  10e6f, 1500.0f, 0.0f, 0.0f, {0, 0, 0}, 0u, 0u};
            id<MTLBuffer> sd = make_shared(dev, sizeof rd), sp = make_shared(dev, sizeof rp),
                          sf = make_shared(dev, sizeof pt), sa = make_shared(dev, sizeof ap),
                          so = make_shared(dev, sizeof out);
            memcpy(sd.contents, rd, sizeof rd); memcpy(sp.contents, rp, sizeof rp);
            memcpy(sf.contents, pt, sizeof pt); memcpy(sa.contents, ap, sizeof ap);
            id<MTLBuffer> pd = make_private_from(dev, q, rd, sizeof rd),
                          pp = make_private_from(dev, q, rp, sizeof rp),
                          pf = make_private_from(dev, q, pt, sizeof pt),
                          pa = make_private_from(dev, q, ap, sizeof ap),
                          po = make_private_from(dev, q, NULL, sizeof out);
            for (int sl = 0; sl < 5; sl++) {
                void *ad = (__bridge void *)(sl == 0 ? pd : sd);
                void *ax = (__bridge void *)(sl == 1 ? pp : sp);
                void *af = (__bridge void *)(sl == 2 ? pf : sf);
                void *aa = (__bridge void *)(sl == 3 ? pa : sa);
                void *ao = (__bridge void *)(sl == 4 ? po : so);
                CHECK(bm_gpu_rf_beamform_das_f32(c_cpu, ad, ax, af, aa, ao, &p, NULL) == BM_ERR_ARG,
                      "das priv cpu sl=%d", sl);
                CHECK(bm_gpu_rf_beamform_das_f32(c_het, ad, ax, af, aa, ao, &p, NULL) == BM_ERR_ARG,
                      "das priv het sl=%d", sl);
            }
            CHECK(bm_gpu_rf_beamform_das_f32(c_auto, (__bridge void *)pd, (__bridge void *)pp,
                                             (__bridge void *)pf, (__bridge void *)pa,
                                             (__bridge void *)po, &p, NULL) == BM_OK,
                  "das all-priv auto n_pts=1");
            readback_private(dev, q, po, out, sizeof out);
            double gold[1];
            ref_das_f64(rd, rp, pt, ap, gold, &p);
            CHECK(fabs((double)out[0] - gold[0]) < 1e-5, "das priv n_pts=1 parity");
        }

        // 3b. Freq BF (1x1x1x1)
        {
            float W[2] = {2.0f, -1.0f}, X[2] = {3.0f, 4.0f}, Y[2];
            bm_rf_beamform_freq_params p = {1u, 1u, 1u, 1u, 0u, 0u};
            id<MTLBuffer> sw = make_shared(dev, 8u), sx = make_shared(dev, 8u), sy = make_shared(dev, 8u);
            memcpy(sw.contents, W, 8u); memcpy(sx.contents, X, 8u);
            id<MTLBuffer> pw = make_private_from(dev, q, W, 8u), px = make_private_from(dev, q, X, 8u),
                          py = make_private_from(dev, q, NULL, 8u);
            for (int sl = 0; sl < 3; sl++) {
                void *aw = (__bridge void *)(sl == 0 ? pw : sw);
                void *ax = (__bridge void *)(sl == 1 ? px : sx);
                void *ay = (__bridge void *)(sl == 2 ? py : sy);
                CHECK(bm_gpu_rf_beamform_freq_f32(c_cpu, aw, ax, ay, &p, NULL) == BM_ERR_ARG,
                      "bf priv cpu sl=%d", sl);
                CHECK(bm_gpu_rf_beamform_freq_f32(c_het, aw, ax, ay, &p, NULL) == BM_ERR_ARG,
                      "bf priv het sl=%d", sl);
            }
            CHECK(bm_gpu_rf_beamform_freq_f32(c_auto, (__bridge void *)pw, (__bridge void *)px,
                                              (__bridge void *)py, &p, NULL) == BM_OK,
                  "bf all-priv auto 1x1x1x1");
            readback_private(dev, q, py, Y, 8u);
            // conj(2 - i) * (3 + 4i) = (2 + i)(3 + 4i) = 2 + 11i
            CHECK(fabsf(Y[0] - 2.0f) < 1e-5f && fabsf(Y[1] - 11.0f) < 1e-5f,
                  "bf priv 1x1x1x1 parity");
        }

        // 4. DOA MVDR (n_bins = 1, n_rx = 1, n_snap = 1, n_grid = 1) & MUSIC (n_bins = 1, n_rx = 2)
        {
            float X[4] = {1.0f, 0.5f, -0.5f, 1.0f}, st[4] = {1.0f, 0.0f, 0.0f, 1.0f};
            bm_rf_doa_params mp = {1u, 2u, 1u, 1u, 0u, BM_RF_DOA_MVDR, 1.0f, 1e-12f, 0u, 0u, 0u};
            id<MTLBuffer> sx = make_shared(dev, 16u), ss = make_shared(dev, 16u),
                          sp = make_shared(dev, 4u), sw = make_shared(dev, 16u);
            memcpy(sx.contents, X, 16u); memcpy(ss.contents, st, 16u);
            id<MTLBuffer> px = make_private_from(dev, q, X, 16u),
                          ps = make_private_from(dev, q, st, 16u),
                          pp = make_private_from(dev, q, NULL, 4u),
                          pw = make_private_from(dev, q, NULL, 16u);
            for (int sl = 0; sl < 4; sl++) {
                void *ax = (__bridge void *)(sl == 0 ? px : sx);
                void *as = (__bridge void *)(sl == 1 ? ps : ss);
                void *ap = (__bridge void *)(sl == 2 ? pp : sp);
                void *aw = (__bridge void *)(sl == 3 ? pw : sw);
                CHECK(bm_gpu_rf_mvdr_music_f32(c_cpu, ax, as, ap, aw, NULL, &mp, NULL) == BM_ERR_ARG,
                      "doa priv cpu sl=%d", sl);
                CHECK(bm_gpu_rf_mvdr_music_f32(c_het, ax, as, ap, aw, NULL, &mp, NULL) == BM_ERR_ARG,
                      "doa priv het sl=%d", sl);
            }
            CHECK(bm_gpu_rf_mvdr_music_f32(c_auto, (__bridge void *)px, (__bridge void *)ps,
                                           (__bridge void *)pp, (__bridge void *)pw,
                                           NULL, &mp, NULL) == BM_OK,
                  "mvdr all-priv auto B=1");
            // MUSIC all-private with eigenvalues slot too
            bm_rf_doa_params up = {1u, 2u, 1u, 1u, 1u, BM_RF_DOA_MUSIC, 1.0f, 1e-12f, 8u, 0u, 0u};
            id<MTLBuffer> sev = make_shared(dev, 8u), pev = make_private_from(dev, q, NULL, 8u);
            CHECK(bm_gpu_rf_mvdr_music_f32(c_cpu, (__bridge void *)sx, (__bridge void *)ss,
                                           (__bridge void *)sp, NULL, (__bridge void *)pev,
                                           &up, NULL) == BM_ERR_ARG,
                  "music eig priv cpu");
            CHECK(bm_gpu_rf_mvdr_music_f32(c_het, (__bridge void *)sx, (__bridge void *)ss,
                                           (__bridge void *)sp, NULL, (__bridge void *)pev,
                                           &up, NULL) == BM_ERR_ARG,
                  "music eig priv het");
            CHECK(bm_gpu_rf_mvdr_music_f32(c_auto, (__bridge void *)px, (__bridge void *)ps,
                                           (__bridge void *)pp, NULL, (__bridge void *)pev,
                                           &up, NULL) == BM_OK,
                  "music all-priv auto B=1");
            (void)sev;
        }

        bm_gpu_rf_free(c_cpu);
        bm_gpu_rf_free(c_het);
        bm_gpu_rf_free(c_gpu);
        bm_gpu_rf_free(c_auto);
    }
    return 0;
}

static int test_hw_hetero_and_recal(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        id<MTLCommandQueue> q = [dev newCommandQueue];
        bm_gpu_rf *ctx = NULL;
        CHECK(bm_gpu_rf_create((__bridge void *)dev, (__bridge void *)q,
                               BM_RF_HETERO, &ctx, NULL, 0u) == BM_OK,
              "het create");
        uint64_t seed = 0x32901ull;
        const float splits[4] = {0.01f, 0.50f, 0.99f, 0.0f};

        // 1. Pulse compress across extreme 0.01 / 0.50 / 0.99 / adaptive splits + 66 back-to-back info==NULL calls!
        {
            const uint32_t B = 65u, N = 128u, rl = 32u;
            id<MTLBuffer> bx = make_shared(dev, B * N * 8u);
            id<MTLBuffer> br = make_shared(dev, rl * 8u);
            id<MTLBuffer> bo = make_shared(dev, B * N * 8u);
            for (size_t i = 0u; i < B * N * 2u; i++) ((float *)bx.contents)[i] = rng_sym(&seed, 1.0f);
            for (size_t i = 0u; i < rl * 2u; i++) ((float *)br.contents)[i] = rng_sym(&seed, 1.0f);
            bm_rf_pulse_compress_params p = {B, N, rl, N, N, BM_RF_WIN_HANN, 0u, 0u};
            double *gold = (double *)malloc(B * N * 2u * sizeof(double));
            ref_pulse_compress_f64((const float *)bx.contents, (const float *)br.contents, gold, &p);
            for (int si = 0; si < 4; si++) {
                CHECK(bm_gpu_rf_set_split(ctx, splits[si]) == BM_OK, "set_split");
                bm_rf_info info = {0};
                CHECK(bm_gpu_rf_pulse_compress_f32(ctx, (__bridge void *)bx, (__bridge void *)br,
                                                   (__bridge void *)bo, &p, &info) == BM_OK,
                      "het pc s=%g", splits[si]);
                CHECK(rel_l2_f32_f64((const float *)bo.contents, gold, B * N * 2u) < 1e-5,
                      "het pc s=%g parity", splits[si]);
            }
            // 66 back-to-back adaptive calls with info == NULL (exercises 64-call periodic recalibration!)
            CHECK(bm_gpu_rf_set_split(ctx, 0.0f) == BM_OK, "reset split");
            for (int it = 0; it < 66; it++) {
                CHECK(bm_gpu_rf_pulse_compress_f32(ctx, (__bridge void *)bx, (__bridge void *)br,
                                                   (__bridge void *)bo, &p, NULL) == BM_OK,
                      "het pc recal iter=%d", it);
            }
            CHECK(rel_l2_f32_f64((const float *)bo.contents, gold, B * N * 2u) < 1e-5,
                  "het pc recal #66 parity");
            free(gold);
        }

        // 2. Range-Doppler HETERO (NONCOHERENT + COHERENT + PER_RX) & float32 merge overflow check!
        {
            const uint32_t nr = 6u, np = 32u, ns = 64u, rl = 16u;
            id<MTLBuffer> bc = make_shared(dev, nr * np * ns * 8u);
            id<MTLBuffer> br = make_shared(dev, rl * 8u);
            id<MTLBuffer> bo = make_shared(dev, nr * 32u * ns * 4u);
            for (size_t i = 0u; i < nr * np * ns * 2u; i++) ((float *)bc.contents)[i] = rng_sym(&seed, 0.5f);
            for (size_t i = 0u; i < rl * 2u; i++) ((float *)br.contents)[i] = rng_sym(&seed, 1.0f);
            CHECK(bm_gpu_rf_set_split(ctx, 0.5f) == BM_OK, "split 0.5");
            for (int ci = 0; ci < 3; ci++) {
                bm_rf_range_doppler_params p = {nr, np, ns, rl, 64u, 64u, 32u,
                                                BM_RF_WIN_RECT, BM_RF_WIN_HANN,
                                                (bm_rf_rd_combine)ci, BM_RF_OUT_LOG_DB,
                                                1e-10f, 0u, 0u};
                size_t maps = ci == 2 ? nr : 1u;
                CHECK(bm_gpu_rf_range_doppler_f32(ctx, (__bridge void *)bc, (__bridge void *)br,
                                                  (__bridge void *)bo, &p, NULL) == BM_OK,
                      "het rd ci=%d", ci);
                double *gold = (double *)malloc(maps * 32u * ns * sizeof(double));
                ref_range_doppler_f64((const float *)bc.contents, (const float *)br.contents, gold, &p);
                CHECK(rel_l2_f32_f64((const float *)bo.contents, gold, maps * 32u * ns) < 1e-5,
                      "het rd ci=%d parity", ci);
                free(gold);
            }
            // Float32 merge overflow -> BM_ERR_NONFINITE!
            for (size_t i = 0u; i < nr * np * ns * 2u; i++) ((float *)bc.contents)[i] = 1e19f;
            for (size_t i = 0u; i < rl * 2u; i++) ((float *)br.contents)[i] = 1.0f;
            bm_rf_range_doppler_params ovp = {nr, np, ns, rl, 64u, 64u, 32u,
                                              BM_RF_WIN_RECT, BM_RF_WIN_RECT,
                                              BM_RF_RD_NONCOHERENT, BM_RF_OUT_POWER,
                                              0.0f, 0u, 0u};
            CHECK(bm_gpu_rf_range_doppler_f32(ctx, (__bridge void *)bc, (__bridge void *)br,
                                              (__bridge void *)bo, &ovp, NULL) ==
                      BM_ERR_NONFINITE,
                  "het rd overflow -> NONFINITE");
        }

        // 3. 2D CFAR, DAS, Freq BF, MVDR/MUSIC HETERO at 0.01 and 0.99 splits!
        {
            const uint32_t M = 6u, D = 32u, R = 32u;
            id<MTLBuffer> bp = make_shared(dev, M * D * R * 4u);
            id<MTLBuffer> bm = make_shared(dev, M * D * R);
            id<MTLBuffer> bd = make_shared(dev, 64u * sizeof(bm_rf_cfar_det));
            id<MTLBuffer> bc = make_shared(dev, 4u);
            for (size_t i = 0u; i < M * D * R; i++) ((float *)bp.contents)[i] = 1.0f;
            ((float *)bp.contents)[0 * D * R + 5 * R + 7] = 50.0f;
            ((float *)bp.contents)[5 * D * R + 12 * R + 9] = 60.0f;
            bm_rf_cfar2d_params cp = {M, D, R, 1u, 1u, 2u, 2u, BM_RF_CFAR_CA,
                                      BM_RF_RANGE_BC_MIRROR, 0u, 5.0f, 64u, 0u,
                                      BM_RF_FLAG_CFAR_NMS_3X3};
            CHECK(bm_gpu_rf_set_split(ctx, 0.5f) == BM_OK, "cfar split");
            CHECK(bm_gpu_rf_cfar2d_f32(ctx, (__bridge void *)bp, (__bridge void *)bm,
                                       NULL, (__bridge void *)bd, (__bridge void *)bc,
                                       &cp, NULL) == BM_OK,
                  "het cfar ok");
            CHECK(*((const uint32_t *)bc.contents) == 2u, "het cfar 2 dets");

            // DAS HETERO at 0.01 and 0.99
            const uint32_t nr = 16u, ns = 128u, np = 131u;
            id<MTLBuffer> dr = make_shared(dev, nr * ns * 4u);
            id<MTLBuffer> dp = make_shared(dev, nr * 3u * 4u);
            id<MTLBuffer> df = make_shared(dev, np * 3u * 4u);
            id<MTLBuffer> dout = make_shared(dev, np * 4u);
            for (size_t i = 0u; i < nr * ns; i++) ((float *)dr.contents)[i] = rng_sym(&seed, 1.0f);
            for (uint32_t r = 0u; r < nr; r++) {
                ((float *)dp.contents)[3u * r] = r * 0.001f;
                ((float *)dp.contents)[3u * r + 1u] = 0.0f;
                ((float *)dp.contents)[3u * r + 2u] = 0.0f;
            }
            for (uint32_t p = 0u; p < np; p++) {
                ((float *)df.contents)[3u * p] = rng_sym(&seed, 0.01f);
                ((float *)df.contents)[3u * p + 1u] = 0.0f;
                ((float *)df.contents)[3u * p + 2u] = 0.02f;
            }
            bm_rf_das_params dasp = {nr, ns, np, BM_RF_SIGNAL_REAL, BM_RF_INTERP_CUBIC,
                                     20e6f, 1540.0f, 0.0f, 0.0f, {0, 0, 0}, 0u, 0u};
            double *dgold = (double *)malloc(np * sizeof(double));
            ref_das_f64((const float *)dr.contents, (const float *)dp.contents,
                        (const float *)df.contents, NULL, dgold, &dasp);
            for (int si = 0; si < 2; si++) {
                CHECK(bm_gpu_rf_set_split(ctx, si == 0 ? 0.01f : 0.99f) == BM_OK, "das sp");
                CHECK(bm_gpu_rf_beamform_das_f32(ctx, (__bridge void *)dr, (__bridge void *)dp,
                                                 (__bridge void *)df, NULL, (__bridge void *)dout,
                                                 &dasp, NULL) == BM_OK,
                      "het das ok");
                CHECK(rel_l2_f32_f64((const float *)dout.contents, dgold, np) < 1e-5,
                      "het das parity");
            }
            free(dgold);

            // DOA HETERO at 0.50
            const uint32_t db = 10u, dm = 16u, dk = 64u, dg = 36u;
            id<MTLBuffer> dx = make_shared(dev, db * dm * dk * 8u);
            id<MTLBuffer> dst = make_shared(dev, dg * dm * 8u);
            id<MTLBuffer> dsp = make_shared(dev, db * dg * 4u);
            build_ula_steering((float *)dst.contents, dm, dg, -45.0, 45.0);
            for (size_t i = 0u; i < db * dm * dk * 2u; i++)
                ((float *)dx.contents)[i] = rng_sym(&seed, 1.0f);
            bm_rf_doa_params doap = {db, dm, dk, dg, 2u, BM_RF_DOA_MUSIC, 1e-2f,
                                     1e-12f, 16u, 0u, 0u};
            CHECK(bm_gpu_rf_set_split(ctx, 0.5f) == BM_OK, "doa sp");
            CHECK(bm_gpu_rf_mvdr_music_f32(ctx, (__bridge void *)dx, (__bridge void *)dst,
                                           (__bridge void *)dsp, NULL, NULL,
                                           &doap, NULL) == BM_OK,
                  "het music ok");
            double *mg = (double *)malloc(db * dg * sizeof(double));
            ref_doa_f64((const float *)dx.contents, (const float *)dst.contents, mg,
                        NULL, NULL, &doap);
            CHECK(rel_l2_f32_f64((const float *)dsp.contents, mg, db * dg) < 1e-4,
                  "het music parity");
            free(mg);
        }

        bm_gpu_rf_free(ctx);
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
        bm_gpu_rf *ctx = NULL;
        CHECK(bm_gpu_rf_create((__bridge void *)dev, (__bridge void *)q,
                               BM_RF_GPU, &ctx, NULL, 0u) == BM_OK,
              "cb create");
        const size_t off4 = 4u;
        const size_t tail = 64u;
        uint64_t seed = 0x42901ull;

        // Allocate all 6 ops' inputs + outputs at off4 = 4u with 0xA5 guard canaries!
        // 1a. Pulse compress (2 x 32)
        bm_rf_pulse_compress_params pcp = {2u, 32u, 8u, 32u, 32u, BM_RF_WIN_HANN, 0u, 0u};
        const size_t pc_ob = 2u * 32u * 8u;
        id<MTLBuffer> pc_x = make_shared(dev, off4 + pc_ob + tail);
        id<MTLBuffer> pc_r = make_shared(dev, off4 + 8u * 8u + tail);
        id<MTLBuffer> pc_o = make_shared(dev, off4 + pc_ob + tail);
        id<MTLBuffer> pc_s = make_shared(dev, off4 + 16u + tail);
        memset(pc_o.contents, 0xA5, pc_o.length);
        memset(pc_s.contents, 0xA5, pc_s.length);
        float *pc_xp = (float *)((uint8_t *)pc_x.contents + off4);
        float *pc_rp = (float *)((uint8_t *)pc_r.contents + off4);
        for (size_t i = 0u; i < 2u * 32u * 2u; i++) pc_xp[i] = rng_sym(&seed, 1.0f);
        for (size_t i = 0u; i < 8u * 2u; i++) pc_rp[i] = rng_sym(&seed, 1.0f);

        // 1b. Range-Doppler (2 x 16 x 32)
        bm_rf_range_doppler_params rdp = {2u, 16u, 32u, 8u, 32u, 32u, 16u,
                                          BM_RF_WIN_RECT, BM_RF_WIN_HANN,
                                          BM_RF_RD_NONCOHERENT, BM_RF_OUT_POWER,
                                          0.0f, 0u, 0u};
        const size_t rd_ob = 16u * 32u * 4u;
        id<MTLBuffer> rd_c = make_shared(dev, off4 + 2u * 16u * 32u * 8u + tail);
        id<MTLBuffer> rd_o = make_shared(dev, off4 + rd_ob + tail);
        id<MTLBuffer> rd_s = make_shared(dev, off4 + 16u + tail);
        memset(rd_o.contents, 0xA5, rd_o.length);
        memset(rd_s.contents, 0xA5, rd_s.length);
        float *rd_cp = (float *)((uint8_t *)rd_c.contents + off4);
        for (size_t i = 0u; i < 2u * 16u * 32u * 2u; i++) rd_cp[i] = rng_sym(&seed, 1.0f);

        // 2. CFAR2D (1 x 16 x 32) chained directly on rd_o!
        bm_rf_cfar2d_params cfp = {1u, 16u, 32u, 1u, 1u, 2u, 2u, BM_RF_CFAR_CA,
                                   BM_RF_RANGE_BC_MIRROR, 0u, 4.0f, 32u, 0u,
                                   BM_RF_FLAG_CFAR_NMS_3X3};
        const size_t cf_mb = 16u * 32u;
        const size_t cf_tb = 16u * 32u * 4u;
        const size_t cf_db = 32u * sizeof(bm_rf_cfar_det);
        id<MTLBuffer> cf_m = make_shared(dev, off4 + cf_mb + tail);
        id<MTLBuffer> cf_t = make_shared(dev, off4 + cf_tb + tail);
        id<MTLBuffer> cf_d = make_shared(dev, off4 + cf_db + tail);
        id<MTLBuffer> cf_c = make_shared(dev, off4 + 4u + tail);
        id<MTLBuffer> cf_s = make_shared(dev, off4 + 16u + tail);
        memset(cf_m.contents, 0xA5, cf_m.length);
        memset(cf_t.contents, 0xA5, cf_t.length);
        memset(cf_d.contents, 0xA5, cf_d.length);
        memset(cf_c.contents, 0xA5, cf_c.length);
        memset(cf_s.contents, 0xA5, cf_s.length);

        // 3a. DAS (8 x 64 -> 17 pts)
        bm_rf_das_params dasp = {8u, 64u, 17u, BM_RF_SIGNAL_REAL, BM_RF_INTERP_CUBIC,
                                 20e6f, 1540.0f, 0.0f, 0.0f, {0, 0, 0}, 0u, 0u};
        const size_t das_ob = 17u * 4u;
        id<MTLBuffer> das_d = make_shared(dev, off4 + 8u * 64u * 4u + tail);
        id<MTLBuffer> das_p = make_shared(dev, off4 + 8u * 3u * 4u + tail);
        id<MTLBuffer> das_f = make_shared(dev, off4 + 17u * 3u * 4u + tail);
        id<MTLBuffer> das_o = make_shared(dev, off4 + das_ob + tail);
        id<MTLBuffer> das_s = make_shared(dev, off4 + 16u + tail);
        memset(das_o.contents, 0xA5, das_o.length);
        memset(das_s.contents, 0xA5, das_s.length);
        float *das_dp = (float *)((uint8_t *)das_d.contents + off4);
        float *das_pp = (float *)((uint8_t *)das_p.contents + off4);
        float *das_fp = (float *)((uint8_t *)das_f.contents + off4);
        for (size_t i = 0u; i < 8u * 64u; i++) das_dp[i] = rng_sym(&seed, 1.0f);
        for (uint32_t r = 0u; r < 8u; r++) {
            das_pp[3u * r] = r * 0.001f; das_pp[3u * r + 1u] = 0.0f; das_pp[3u * r + 2u] = 0.0f;
        }
        for (uint32_t p = 0u; p < 17u; p++) {
            das_fp[3u * p] = 0.003f; das_fp[3u * p + 1u] = 0.0f; das_fp[3u * p + 2u] = 0.002f;
        }

        // 3b. Freq BF (2 x 16 x 8 x 16)
        bm_rf_beamform_freq_params bfp = {2u, 16u, 8u, 16u, 0u, 0u};
        const size_t bf_ob = 2u * 16u * 16u * 8u;
        id<MTLBuffer> bf_w = make_shared(dev, off4 + 2u * 16u * 8u * 8u + tail);
        id<MTLBuffer> bf_x = make_shared(dev, off4 + 2u * 8u * 16u * 8u + tail);
        id<MTLBuffer> bf_y = make_shared(dev, off4 + bf_ob + tail);
        id<MTLBuffer> bf_s = make_shared(dev, off4 + 16u + tail);
        memset(bf_y.contents, 0xA5, bf_y.length);
        memset(bf_s.contents, 0xA5, bf_s.length);
        float *bf_wp = (float *)((uint8_t *)bf_w.contents + off4);
        float *bf_xp = (float *)((uint8_t *)bf_x.contents + off4);
        for (size_t i = 0u; i < 2u * 16u * 8u * 2u; i++) bf_wp[i] = rng_sym(&seed, 1.0f);
        for (size_t i = 0u; i < 2u * 8u * 16u * 2u; i++) bf_xp[i] = rng_sym(&seed, 1.0f);

        // 4. MUSIC DoA (2 x 8 x 32 x 19)
        bm_rf_doa_params doap = {2u, 8u, 32u, 19u, 2u, BM_RF_DOA_MUSIC, 1e-2f,
                                 1e-12f, 12u, 0u, 0u};
        const size_t doa_sb = 2u * 19u * 4u;
        const size_t doa_eb = 2u * 8u * 4u;
        id<MTLBuffer> doa_x = make_shared(dev, off4 + 2u * 8u * 32u * 8u + tail);
        id<MTLBuffer> doa_st = make_shared(dev, off4 + 19u * 8u * 8u + tail);
        id<MTLBuffer> doa_sp = make_shared(dev, off4 + doa_sb + tail);
        id<MTLBuffer> doa_ev = make_shared(dev, off4 + doa_eb + tail);
        id<MTLBuffer> doa_s = make_shared(dev, off4 + 16u + tail);
        memset(doa_sp.contents, 0xA5, doa_sp.length);
        memset(doa_ev.contents, 0xA5, doa_ev.length);
        memset(doa_s.contents, 0xA5, doa_s.length);
        float *doa_xp = (float *)((uint8_t *)doa_x.contents + off4);
        float *doa_stp = (float *)((uint8_t *)doa_st.contents + off4);
        for (size_t i = 0u; i < 2u * 8u * 32u * 2u; i++) doa_xp[i] = rng_sym(&seed, 1.0f);
        build_ula_steering(doa_stp, 8u, 19u, -45.0, 45.0);

        // Chain ALL 6 _encode calls into ONE SINGLE MTLCommandBuffer!
        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_rf_pulse_compress_f32_encode(
                  ctx, (__bridge void *)cb, (__bridge void *)pc_x, off4,
                  (__bridge void *)pc_r, off4, (__bridge void *)pc_o, off4,
                  (__bridge void *)pc_s, off4, &pcp) == BM_OK,
              "enc pc");
        CHECK(bm_gpu_rf_range_doppler_f32_encode(
                  ctx, (__bridge void *)cb, (__bridge void *)rd_c, off4,
                  (__bridge void *)pc_r, off4, (__bridge void *)rd_o, off4,
                  (__bridge void *)rd_s, off4, &rdp) == BM_OK,
              "enc rd");
        CHECK(bm_gpu_rf_cfar2d_f32_encode(
                  ctx, (__bridge void *)cb, (__bridge void *)rd_o, off4,
                  (__bridge void *)cf_m, off4, (__bridge void *)cf_t, off4,
                  (__bridge void *)cf_d, off4, (__bridge void *)cf_c, off4,
                  (__bridge void *)cf_s, off4, &cfp) == BM_OK,
              "enc cfar");
        CHECK(bm_gpu_rf_beamform_das_f32_encode(
                  ctx, (__bridge void *)cb, (__bridge void *)das_d, off4,
                  (__bridge void *)das_p, off4, (__bridge void *)das_f, off4,
                  NULL, 0u, (__bridge void *)das_o, off4,
                  (__bridge void *)das_s, off4, &dasp) == BM_OK,
              "enc das");
        CHECK(bm_gpu_rf_beamform_freq_f32_encode(
                  ctx, (__bridge void *)cb, (__bridge void *)bf_w, off4,
                  (__bridge void *)bf_x, off4, (__bridge void *)bf_y, off4,
                  (__bridge void *)bf_s, off4, &bfp) == BM_OK,
              "enc bf_freq");
        CHECK(bm_gpu_rf_mvdr_music_f32_encode(
                  ctx, (__bridge void *)cb, (__bridge void *)doa_x, off4,
                  (__bridge void *)doa_st, off4, (__bridge void *)doa_sp, off4,
                  NULL, 0u, (__bridge void *)doa_ev, off4,
                  (__bridge void *)doa_s, off4, &doap) == BM_OK,
              "enc doa");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "single cb done");

        // Verify ZERO corrupted canary bytes across all 14 output buffers!
        CHECK(verify_canaries(pc_o, off4, pc_ob, "pc_o") == 0, "pc_o canary");
        CHECK(verify_canaries(pc_s, off4, 16u, "pc_s") == 0, "pc_s canary");
        CHECK(verify_canaries(rd_o, off4, rd_ob, "rd_o") == 0, "rd_o canary");
        CHECK(verify_canaries(rd_s, off4, 16u, "rd_s") == 0, "rd_s canary");
        CHECK(verify_canaries(cf_m, off4, cf_mb, "cf_m") == 0, "cf_m canary");
        CHECK(verify_canaries(cf_t, off4, cf_tb, "cf_t") == 0, "cf_t canary");
        CHECK(verify_canaries(cf_d, off4, cf_db, "cf_d") == 0, "cf_d canary");
        CHECK(verify_canaries(cf_c, off4, 4u, "cf_c") == 0, "cf_c canary");
        CHECK(verify_canaries(cf_s, off4, 16u, "cf_s") == 0, "cf_s canary");
        CHECK(verify_canaries(das_o, off4, das_ob, "das_o") == 0, "das_o canary");
        CHECK(verify_canaries(das_s, off4, 16u, "das_s") == 0, "das_s canary");
        CHECK(verify_canaries(bf_y, off4, bf_ob, "bf_y") == 0, "bf_y canary");
        CHECK(verify_canaries(bf_s, off4, 16u, "bf_s") == 0, "bf_s canary");
        CHECK(verify_canaries(doa_sp, off4, doa_sb, "doa_sp") == 0, "doa_sp canary");
        CHECK(verify_canaries(doa_ev, off4, doa_eb, "doa_ev") == 0, "doa_ev canary");
        CHECK(verify_canaries(doa_s, off4, 16u, "doa_s") == 0, "doa_s canary");

        // Verify numerical parity on off4 = 4u outputs!
        double gold_bf[2 * 16 * 16 * 2];
        ref_bf_freq_f64(bf_wp, bf_xp, gold_bf, &bfp);
        CHECK(rel_l2_f32_f64((const float *)((const uint8_t *)bf_y.contents + off4),
                             gold_bf, 2u * 16u * 16u * 2u) < 1e-5,
              "off4 bf_y parity");
        double gold_sp[2 * 19], gold_ev[2 * 8];
        ref_doa_f64(doa_xp, doa_stp, gold_sp, NULL, gold_ev, &doap);
        CHECK(rel_l2_f32_f64((const float *)((const uint8_t *)doa_sp.contents + off4),
                             gold_sp, 2u * 19u) < 1e-4,
              "off4 doa_sp parity");

        bm_gpu_rf_free(ctx);
    }
    return 0;
}

typedef struct hw_tsan_arg {
    bm_gpu_rf *ctx;
    void *dev;
    void *queue;
    uint32_t tid;
    int fail;
} hw_tsan_arg;

static void *hw_tsan_thread(void *arg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)arg;
    @autoreleasepool {
        id<MTLDevice> dev = (__bridge id<MTLDevice>)a->dev;
        id<MTLCommandQueue> q = (__bridge id<MTLCommandQueue>)a->queue;
        uint64_t s = 0x77001ull + a->tid * 131u;
        const uint32_t B = 16u, N = 64u, rl = 16u;
        id<MTLBuffer> bx = make_shared(dev, B * N * 8u);
        id<MTLBuffer> br = make_shared(dev, rl * 8u);
        id<MTLBuffer> bo = make_shared(dev, B * N * 8u);
        for (size_t i = 0u; i < B * N * 2u; i++) ((float *)bx.contents)[i] = rng_sym(&s, 1.0f);
        for (size_t i = 0u; i < rl * 2u; i++) ((float *)br.contents)[i] = rng_sym(&s, 1.0f);
        bm_rf_pulse_compress_params p = {B, N, rl, N, N, BM_RF_WIN_RECT, 2u, 0u};
        for (int it = 0; it < 4; it++) {
            if ((a->tid & 1u) == 0u) {
                if (bm_gpu_rf_pulse_compress_f32(a->ctx, (__bridge void *)bx,
                                                 (__bridge void *)br,
                                                 (__bridge void *)bo, &p,
                                                 NULL) != BM_OK) {
                    a->fail = 1;
                    return NULL;
                }
            } else {
                id<MTLCommandBuffer> cb = [q commandBuffer];
                if (bm_gpu_rf_pulse_compress_f32_encode(
                        a->ctx, (__bridge void *)cb, (__bridge void *)bx, 0u,
                        (__bridge void *)br, 0u, (__bridge void *)bo, 0u, NULL,
                        0u, &p) != BM_OK) {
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
        bm_gpu_rf *ctx = NULL;
        CHECK(bm_gpu_rf_create((__bridge void *)dev, (__bridge void *)q,
                               BM_RF_HETERO, &ctx, NULL, 0u) == BM_OK,
              "tsan hw create");
        pthread_t th[4];
        hw_tsan_arg args[4];
        for (uint32_t i = 0u; i < 4u; i++) {
            args[i].ctx = ctx;
            args[i].dev = (__bridge void *)dev;
            args[i].queue = (__bridge void *)q;
            args[i].tid = i;
            args[i].fail = 0;
            CHECK(pthread_create(&th[i], NULL, hw_tsan_thread, &args[i]) == 0,
                  "pthread_create hw");
        }
        for (uint32_t i = 0u; i < 4u; i++) {
            pthread_join(th[i], NULL);
            CHECK(args[i].fail == 0, "hw tsan thread %u failed", i);
        }
        bm_gpu_rf_free(ctx);
    }
    return 0;
}

int main(int argc, char **argv)
{
    const int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        RUN(test_validation);
        RUN(test_cpu_pulse_compress);
        RUN(test_cpu_range_doppler);
        RUN(test_cpu_cfar2d);
        RUN(test_cpu_beamform);
        RUN(test_cpu_doa);
        RUN(test_cpu_tsan_stress);
        printf("test_rf (CPU): ALL PASSED\n");
    } else {
        RUN(test_hw_gpu_parity);
        RUN(test_hw_error_codes);
        RUN(test_hw_private_matrix);
        RUN(test_hw_hetero_and_recal);
        RUN(test_hw_single_cb_canaries);
        RUN(test_hw_tsan_stress);
        printf("test_rf (hw): ALL PASSED\n");
    }
    return g_fails == 0 ? 0 : 1;
}
