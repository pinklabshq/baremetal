// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <complex.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/status.h>
#include <baremetal/ultrasound.h>

static _Atomic int g_failures = 0;
static _Atomic int g_checks = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        atomic_fetch_add_explicit(&g_checks, 1, memory_order_relaxed);         \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            atomic_fetch_add_explicit(&g_failures, 1, memory_order_relaxed);   \
        }                                                                      \
    } while (0)

#define CHECK_LT(val, lim)                                                     \
    do {                                                                       \
        double cv_ = (double)(val), cl_ = (double)(lim);                       \
        atomic_fetch_add_explicit(&g_checks, 1, memory_order_relaxed);         \
        if (!(cv_ < cl_)) {                                                    \
            fprintf(stderr, "FAIL %s:%d: %s = %.3e (limit %.1e)\n", __FILE__,  \
                    __LINE__, #val, cv_, cl_);                                 \
            atomic_fetch_add_explicit(&g_failures, 1, memory_order_relaxed);   \
        }                                                                      \
    } while (0)

static uint32_t g_rng = 0x2030C0DEu;

static uint32_t rng_u32(void)
{
    uint32_t x = g_rng;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    g_rng = x;
    return x;
}

static float rng_f(float lo, float hi)
{
    return lo + (hi - lo) * ((float)(rng_u32() & 0xFFFFFFu) / 16777216.0f);
}

static double rel_l2(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return sqrt(num) / (sqrt(den) + 1.0e-30);
}

static double rel_l2_d(const float *a, const double *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i])) return INFINITY;
        double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return sqrt(num) / (sqrt(den) + 1.0e-30);
}

static int same_bits(const float *a, const float *b, size_t n)
{
    return memcmp(a, b, n * sizeof(float)) == 0;
}

static double rel_diff(double a, double b)
{
    double m = fabs(a) > fabs(b) ? fabs(a) : fabs(b);
    if (m == 0.0) return 0.0;
    return fabs(a - b) / m;
}

static float *falloc(size_t n)
{
    float *p = (float *)calloc(n > 0u ? n : 1u, sizeof(float));
    if (p == NULL) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    return p;
}

static double *dalloc(size_t n)
{
    double *p = (double *)calloc(n > 0u ? n : 1u, sizeof(double));
    if (p == NULL) {
        fprintf(stderr, "out of memory\n");
        exit(2);
    }
    return p;
}

// ---------------------------------------------------------------------------
// Scenes shared by the CPU and GPU checks
// ---------------------------------------------------------------------------

typedef struct das_scene {
    bm_ultrasound_das_params p;
    float *iq;
    float *ex;
    uint32_t sx_ix, sx_iz;
} das_scene;

// Gaussian-envelope point echoes from a 0-degree plane wave, demodulated at
// f0: iq_e(t) = sum_s A_s exp(-((t - tau_es) / sigma)^2 / 2) exp(-i 2 pi f0 tau_es)
static void das_scene_make(das_scene *s, uint32_t frames, uint32_t ne,
                           uint32_t ns, uint32_t nz, uint32_t nx,
                           uint32_t n_scat, int noise)
{
    s->p = bm_ultrasound_das_params_default(frames, ne, ns, nz, nx);
    bm_ultrasound_das_params *p = &s->p;
    p->dx = 1.0f / 8192.0f;
    p->dz = 1.0f / 16384.0f;
    p->x0 = -(float)(nx / 2u) * p->dx;
    p->z0 = 4.0e-3f;
    p->fs = 20.0e6f;
    p->f_demod = 5.0e6f;
    s->iq = falloc((size_t)frames * ne * ns * 2u);
    s->ex = falloc(ne);
    const double pitch = 2.0e-4;
    for (uint32_t e = 0u; e < ne; e++) {
        s->ex[e] = (float)(((double)e - 0.5 * (double)(ne - 1u)) * pitch);
    }
    s->sx_ix = nx / 2u + 3u;
    s->sx_iz = nz / 2u;
    const double sig = 40.0 / (double)p->fs;
    for (uint32_t f = 0u; f < frames; f++) {
        for (uint32_t k = 0u; k < n_scat; k++) {
            uint32_t ix = k == 0u ? s->sx_ix : rng_u32() % nx;
            uint32_t iz = k == 0u ? s->sx_iz : rng_u32() % nz;
            double xs = (double)p->x0 + (double)ix * (double)p->dx;
            double zs = (double)p->z0 + (double)iz * (double)p->dz;
            double amp = k == 0u ? 1.0 : 0.2 + 0.5 * (double)rng_f(0.0f, 1.0f);
            for (uint32_t e = 0u; e < ne; e++) {
                double r = sqrt((xs - s->ex[e]) * (xs - s->ex[e]) + zs * zs);
                double tau = (zs + r) / (double)p->c;
                double ph = -2.0 * M_PI * (double)p->f_demod * tau;
                float *ch = s->iq + ((size_t)f * ne + e) * ns * 2u;
                for (uint32_t t = 0u; t < ns; t++) {
                    double tt = (double)t / (double)p->fs - tau;
                    double a = amp * exp(-0.5 * (tt / sig) * (tt / sig));
                    if (a < 1.0e-12) continue;
                    ch[2u * t] += (float)(a * cos(ph));
                    ch[2u * t + 1u] += (float)(a * sin(ph));
                }
            }
        }
        if (noise) {
            for (uint32_t e = 0u; e < ne; e++) {
                float *ch = s->iq + ((size_t)f * ne + e) * ns * 2u;
                for (uint32_t t = 8u; t + 8u < ns; t++) {
                    ch[2u * t] += rng_f(-0.01f, 0.01f);
                    ch[2u * t + 1u] += rng_f(-0.01f, 0.01f);
                }
            }
        }
    }
}

static void das_scene_free(das_scene *s)
{
    free(s->iq);
    free(s->ex);
}

typedef struct cpwc_scene {
    bm_ultrasound_cpwc_params p;
    float *iq;
    float *ang;
    float *ex;
    uint32_t sx_ix, sx_iz;
} cpwc_scene;

static void cpwc_scene_make(cpwc_scene *s, uint32_t frames, uint32_t na,
                            uint32_t ne, uint32_t ns, uint32_t nz, uint32_t nx,
                            int noise)
{
    s->p = bm_ultrasound_cpwc_params_default(frames, na, ne, ns, nz, nx);
    bm_ultrasound_cpwc_params *p = &s->p;
    p->dx = 1.0f / 8192.0f;
    p->dz = 1.0f / 16384.0f;
    p->x0 = -(float)(nx / 2u) * p->dx;
    p->z0 = 4.0e-3f;
    s->iq = falloc((size_t)frames * na * ne * ns * 2u);
    s->ang = falloc(na);
    s->ex = falloc(ne);
    for (uint32_t a = 0u; a < na; a++) {
        s->ang[a] = na == 1u ? 0.0f
                             : (float)((-8.0 + 16.0 * (double)a / (double)(na - 1u)) *
                                       M_PI / 180.0);
    }
    for (uint32_t e = 0u; e < ne; e++) {
        s->ex[e] = (float)(((double)e - 0.5 * (double)(ne - 1u)) * 2.0e-4);
    }
    s->sx_ix = nx / 2u - 2u;
    s->sx_iz = nz / 2u + 1u;
    const double sig = 40.0 / (double)p->fs;
    double xs = (double)p->x0 + (double)s->sx_ix * (double)p->dx;
    double zs = (double)p->z0 + (double)s->sx_iz * (double)p->dz;
    for (uint32_t f = 0u; f < frames; f++) {
        for (uint32_t a = 0u; a < na; a++) {
            double th = (double)s->ang[a];
            for (uint32_t e = 0u; e < ne; e++) {
                double r = sqrt((xs - s->ex[e]) * (xs - s->ex[e]) + zs * zs);
                double tau = (zs * cos(th) + xs * sin(th) + r) / (double)p->c;
                double ph = -2.0 * M_PI * (double)p->f_demod * tau;
                float *ch = s->iq + (((size_t)f * na + a) * ne + e) * ns * 2u;
                for (uint32_t t = 0u; t < ns; t++) {
                    double tt = (double)t / (double)p->fs - tau;
                    double am = exp(-0.5 * (tt / sig) * (tt / sig));
                    if (am < 1.0e-12) continue;
                    ch[2u * t] = (float)(am * cos(ph));
                    ch[2u * t + 1u] = (float)(am * sin(ph));
                }
                if (noise) {
                    for (uint32_t t = 8u; t + 8u < ns; t++) {
                        ch[2u * t] += rng_f(-0.05f, 0.05f);
                        ch[2u * t + 1u] += rng_f(-0.05f, 0.05f);
                    }
                }
            }
        }
    }
}

static void cpwc_scene_free(cpwc_scene *s)
{
    free(s->iq);
    free(s->ang);
    free(s->ex);
}

// Diffraction hyperbolas of point scatterers under a 0-degree plane wave.
static float *stolt_scene(const bm_ultrasound_stolt_params *p, uint32_t n_scat,
                          uint32_t ix0, uint32_t iz0)
{
    const uint32_t nt = p->nt, nx = p->nx;
    float *rf = falloc((size_t)p->n_frames * nt * nx);
    const double dz = (double)p->c / (2.0 * (double)p->fs);
    const double sig = 2.0 / (double)p->fs;
    const double f0 = 0.25 * (double)p->fs;
    for (uint32_t f = 0u; f < p->n_frames; f++) {
        for (uint32_t k = 0u; k < n_scat; k++) {
            uint32_t ix = k == 0u ? ix0 : nx / 4u + rng_u32() % (nx / 2u);
            uint32_t iz = k == 0u ? iz0 : nt / 4u + rng_u32() % (nt / 2u);
            double xs = (double)ix * (double)p->dx, zs = (double)iz * dz;
            for (uint32_t x = 0u; x < nx; x++) {
                double xx = (double)x * (double)p->dx;
                double tau = (zs + sqrt((xx - xs) * (xx - xs) + zs * zs)) /
                             (double)p->c;
                for (uint32_t t = 0u; t < nt; t++) {
                    double tt = (double)t / (double)p->fs - tau;
                    double env = exp(-0.5 * (tt / sig) * (tt / sig));
                    if (env < 1.0e-12) continue;
                    rf[((size_t)f * nt + t) * nx + x] +=
                        (float)(env * cos(2.0 * M_PI * f0 * tt));
                }
            }
        }
    }
    return rf;
}

typedef struct wv_scene {
    bm_ultrasound_westervelt_params p;
    float *p0;
    uint32_t *src;
    float *sig;
    uint32_t *sens;
} wv_scene;

static void wv_scene_make(wv_scene *s, uint32_t fields, uint32_t nz, uint32_t nx,
                          uint32_t steps, uint32_t n_src, uint32_t n_sens,
                          float beta, float delta, uint32_t sponge)
{
    s->p = bm_ultrasound_westervelt_params_default(fields, nz, nx, steps);
    bm_ultrasound_westervelt_params *p = &s->p;
    p->beta = beta;
    p->delta = delta;
    p->sponge_width = sponge;
    p->sponge_strength = sponge > 0u ? 0.3f : 0.0f;
    p->n_src = n_src;
    p->n_sensors = n_sens;
    s->p0 = falloc((size_t)fields * nz * nx);
    s->src = (uint32_t *)calloc(n_src > 0u ? n_src : 1u, sizeof(uint32_t));
    s->sens = (uint32_t *)calloc(n_sens > 0u ? n_sens : 1u, sizeof(uint32_t));
    s->sig = falloc((size_t)(n_src > 0u ? n_src : 1u) * steps);
    if (s->src == NULL || s->sens == NULL) exit(2);
    for (uint32_t f = 0u; f < fields; f++) {
        double cz = 0.3 * nz + 0.1 * f, cx = 0.6 * nx;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                double r2 = ((double)iz - cz) * ((double)iz - cz) +
                            ((double)ix - cx) * ((double)ix - cx);
                s->p0[((size_t)f * nz + iz) * nx + ix] =
                    (float)(2.0e5 * exp(-r2 / 18.0));
            }
        }
    }
    double f0 = 1.0 / (24.0 * (double)p->dt);
    for (uint32_t k = 0u; k < n_src; k++) {
        s->src[k] = (nz / 2u + k) * nx + nx / 3u + 2u * k;
        for (uint32_t n = 0u; n < steps; n++) {
            double t = (double)n * (double)p->dt;
            double ramp = n < 48u ? (double)n / 48.0 : 1.0;
            s->sig[(size_t)k * steps + n] =
                (float)(1.0e18 * ramp * sin(2.0 * M_PI * f0 * t));
        }
    }
    for (uint32_t k = 0u; k < n_sens; k++) {
        s->sens[k] = (nz / 2u + 3u * k) * nx + (2u * nx) / 3u - k;
    }
}

static void wv_scene_free(wv_scene *s)
{
    free(s->p0);
    free(s->src);
    free(s->sig);
    free(s->sens);
}

static float *doppler_scene(uint32_t npix, uint32_t np, double clutter)
{
    float *iq = falloc((size_t)npix * np * 2u);
    for (uint32_t q = 0u; q < npix; q++) {
        double w = (double)rng_f(-2.9f, 2.9f);
        double a = (double)rng_f(0.1f, 1.0f);
        double ph0 = (double)rng_f(-3.0f, 3.0f);
        double cr = clutter * (double)rng_f(-1.0f, 1.0f);
        double ci = clutter * (double)rng_f(-1.0f, 1.0f);
        for (uint32_t n = 0u; n < np; n++) {
            double ang = ph0 + w * (double)n;
            iq[2u * ((size_t)q * np + n)] =
                (float)(cr + a * cos(ang)) + rng_f(-0.02f, 0.02f);
            iq[2u * ((size_t)q * np + n) + 1u] =
                (float)(ci + a * sin(ang)) + rng_f(-0.02f, 0.02f);
        }
    }
    return iq;
}

typedef struct pat_scene {
    bm_ultrasound_pat_params p;
    float *sig;
    float *xy;
    float *wt;
} pat_scene;

// Sensors on a circle of radius R; Gaussian-windowed N-wave from a small
// absorber at (xs, ys): p(R_d, t) = u exp(-u^2 / (2 a^2)) / (2 R_d), u = R_d - c t.
static void pat_scene_make(pat_scene *s, uint32_t frames, uint32_t ns,
                           uint32_t nt, uint32_t n, double xs, double ys,
                           double amp, int with_weights)
{
    s->p = bm_ultrasound_pat_params_default(frames, ns, nt, n, n);
    bm_ultrasound_pat_params *p = &s->p;
    p->dx = 1.0f / 8192.0f;
    p->dy = p->dx;
    p->x0 = -(float)(n / 2u) * p->dx;
    p->y0 = p->x0;
    s->sig = falloc((size_t)frames * ns * nt);
    s->xy = falloc((size_t)ns * 2u);
    s->wt = with_weights ? falloc(ns) : NULL;
    const double rad = 0.6 * (double)n * (double)p->dx + 1.0e-3;
    for (uint32_t d = 0u; d < ns; d++) {
        double th = 2.0 * M_PI * (double)d / (double)ns;
        s->xy[2u * d] = (float)(rad * cos(th));
        s->xy[2u * d + 1u] = (float)(rad * sin(th));
        if (s->wt != NULL) s->wt[d] = 1.0f + 0.25f * (float)(d % 3u);
    }
    const double a = 1.5 * (double)p->dx;
    for (uint32_t f = 0u; f < frames; f++) {
        double fx = xs + (double)f * (double)p->dx;
        for (uint32_t d = 0u; d < ns; d++) {
            double rx = (double)s->xy[2u * d] - fx;
            double ry = (double)s->xy[2u * d + 1u] - ys;
            double rd = sqrt(rx * rx + ry * ry);
            for (uint32_t k = 0u; k < nt; k++) {
                double t = (double)p->t0 + (double)k / (double)p->fs;
                double u = rd - (double)p->c * t;
                double g = exp(-0.5 * (u / a) * (u / a));
                if (g > 1.0e-12) {
                    s->sig[((size_t)f * ns + d) * nt + k] =
                        (float)(amp * g * u / (2.0 * rd));
                }
            }
        }
    }
}

static void pat_scene_free(pat_scene *s)
{
    free(s->sig);
    free(s->xy);
    free(s->wt);
}

// ---------------------------------------------------------------------------
// Double-precision references
// ---------------------------------------------------------------------------

static int ref_sample(const float *ch, uint32_t ns, uint32_t interp, double s,
                      double *vr, double *vi)
{
    if (interp == BM_ULTRASOUND_INTERP_CUBIC) {
        if (!(s >= 1.0) || !(s < (double)(ns - 2u))) return 0;
        double fl = floor(s), f = s - fl;
        uint32_t i0 = (uint32_t)fl;
        double wm = ((-0.5 * f + 1.0) * f - 0.5) * f;
        double w0 = (1.5 * f - 2.5) * f * f + 1.0;
        double w1 = ((-1.5 * f + 2.0) * f + 0.5) * f;
        double w2 = (0.5 * f - 0.5) * f * f;
        const float *q = ch + 2u * (i0 - 1u);
        *vr = wm * q[0] + w0 * q[2] + w1 * q[4] + w2 * q[6];
        *vi = wm * q[1] + w0 * q[3] + w1 * q[5] + w2 * q[7];
        return 1;
    }
    if (!(s >= 0.0) || !(s < (double)(ns - 1u))) return 0;
    double fl = floor(s), f = s - fl;
    uint32_t i0 = (uint32_t)fl;
    *vr = ch[2u * i0] + f * ((double)ch[2u * i0 + 2u] - ch[2u * i0]);
    *vi = ch[2u * i0 + 1u] + f * ((double)ch[2u * i0 + 3u] - ch[2u * i0 + 1u]);
    return 1;
}

static double ref_apod(uint32_t apod, double u, double alpha)
{
    if (apod == BM_ULTRASOUND_APOD_HANN) return 0.5 + 0.5 * cos(M_PI * u);
    if (apod == BM_ULTRASOUND_APOD_TUKEY) {
        double au = fabs(u), flat = 1.0 - alpha;
        if (au <= flat || alpha == 0.0) return 1.0;
        return 0.5 + 0.5 * cos(M_PI * (au - flat) / alpha);
    }
    return 1.0;
}

static void ref_das(const das_scene *s, double *img, double *cf)
{
    const bm_ultrasound_das_params *p = &s->p;
    for (uint32_t f = 0u; f < p->n_frames; f++) {
        for (uint32_t iz = 0u; iz < p->nz; iz++) {
            double zf = (double)p->z0 + (double)iz * (double)p->dz;
            for (uint32_t ix = 0u; ix < p->nx; ix++) {
                double xf = (double)p->x0 + (double)ix * (double)p->dx;
                double ha = p->f_number > 0.0f ? zf / (2.0 * p->f_number) : 0.0;
                double yr = 0, yi = 0, ws = 0, cr = 0, ci = 0, pw = 0;
                uint32_t m = 0u;
                for (uint32_t e = 0u; e < p->n_elem; e++) {
                    double ddx = xf - (double)s->ex[e], u = 0.0;
                    if (p->f_number > 0.0f) {
                        if (fabs(ddx) > ha) continue;
                        u = ddx / ha;
                    }
                    double tau = (zf + sqrt(ddx * ddx + zf * zf)) / (double)p->c;
                    double sm = (tau - (double)p->t0) * (double)p->fs, vr, vi;
                    const float *ch =
                        s->iq + ((size_t)f * p->n_elem + e) * p->n_samp * 2u;
                    if (!ref_sample(ch, p->n_samp, p->interp, sm, &vr, &vi)) {
                        continue;
                    }
                    double ph = 2.0 * M_PI * (double)p->f_demod * tau;
                    double qr = vr * cos(ph) - vi * sin(ph);
                    double qi = vr * sin(ph) + vi * cos(ph);
                    double w = ref_apod(p->apod, u, p->tukey_alpha);
                    yr += w * qr;
                    yi += w * qi;
                    ws += w;
                    cr += qr;
                    ci += qi;
                    pw += qr * qr + qi * qi;
                    m++;
                }
                size_t o = ((size_t)f * p->nz + iz) * p->nx + ix;
                img[2u * o] = ws > 0.0 ? yr / ws : 0.0;
                img[2u * o + 1u] = ws > 0.0 ? yi / ws : 0.0;
                if (cf != NULL) {
                    cf[o] = (m > 0u && pw > 0.0) ? (cr * cr + ci * ci) / (m * pw)
                                                 : 0.0;
                }
            }
        }
    }
}

static void ref_cpwc_das(const cpwc_scene *s, double *img)
{
    const bm_ultrasound_cpwc_params *p = &s->p;
    const size_t chs = (size_t)p->n_samp * 2u;
    for (uint32_t f = 0u; f < p->n_frames; f++) {
        for (uint32_t iz = 0u; iz < p->nz; iz++) {
            double zf = (double)p->z0 + (double)iz * (double)p->dz;
            for (uint32_t ix = 0u; ix < p->nx; ix++) {
                double xf = (double)p->x0 + (double)ix * (double)p->dx;
                double ha = p->f_number > 0.0f ? zf / (2.0 * p->f_number) : 0.0;
                double tr = 0.0, ti = 0.0;
                for (uint32_t a = 0u; a < p->n_angles; a++) {
                    double th = (double)s->ang[a];
                    double yr = 0, yi = 0, ws = 0;
                    for (uint32_t e = 0u; e < p->n_elem; e++) {
                        double ddx = xf - (double)s->ex[e], u = 0.0;
                        if (p->f_number > 0.0f) {
                            if (fabs(ddx) > ha) continue;
                            u = ddx / ha;
                        }
                        double tau = (zf * cos(th) + xf * sin(th) +
                                      sqrt(ddx * ddx + zf * zf)) /
                                     (double)p->c;
                        double sm = (tau - (double)p->t0) * (double)p->fs, vr, vi;
                        const float *ch =
                            s->iq + (((size_t)f * p->n_angles + a) * p->n_elem + e) *
                                        chs;
                        if (!ref_sample(ch, p->n_samp, p->interp, sm, &vr, &vi)) {
                            continue;
                        }
                        double ph = 2.0 * M_PI * (double)p->f_demod * tau;
                        double w = ref_apod(p->apod, u, p->tukey_alpha);
                        yr += w * (vr * cos(ph) - vi * sin(ph));
                        yi += w * (vr * sin(ph) + vi * cos(ph));
                        ws += w;
                    }
                    if (ws > 0.0) {
                        tr += yr / ws;
                        ti += yi / ws;
                    }
                }
                size_t o = ((size_t)f * p->nz + iz) * p->nx + ix;
                img[2u * o] = tr;
                img[2u * o + 1u] = ti;
            }
        }
    }
}

static void ref_fft(double complex *d, uint32_t n, double sign)
{
    for (uint32_t i = 1u, j = 0u; i < n; i++) {
        uint32_t bit = n >> 1;
        for (; j & bit; bit >>= 1) j ^= bit;
        j ^= bit;
        if (i < j) {
            double complex t = d[i];
            d[i] = d[j];
            d[j] = t;
        }
    }
    for (uint32_t len = 2u; len <= n; len <<= 1) {
        double ang = sign * 2.0 * M_PI / (double)len;
        for (uint32_t i = 0u; i < n; i += len) {
            for (uint32_t k = 0u; k < len / 2u; k++) {
                double complex w = cexp(I * ang * (double)k);
                double complex u = d[i + k], v = d[i + k + len / 2u] * w;
                d[i + k] = u + v;
                d[i + k + len / 2u] = u - v;
            }
        }
    }
}

static void ref_stolt(const bm_ultrasound_stolt_params *p, const float *rf,
                      double *img)
{
    const uint32_t nt = p->nt, nx = p->nx;
    double complex *a = (double complex *)calloc((size_t)nt * nx, sizeof *a);
    double complex *col = (double complex *)calloc(nt, sizeof *col);
    double complex *q = (double complex *)calloc(nt, sizeof *q);
    double complex *row = (double complex *)calloc(nx, sizeof *row);
    if (a == NULL || col == NULL || q == NULL || row == NULL) exit(2);
    double rho = (double)nt * p->c / (2.0 * nx * (double)p->dx * p->fs);
    double rho2 = rho * rho;
    for (uint32_t f = 0u; f < p->n_frames; f++) {
        const float *rff = rf + (size_t)f * nt * nx;
        for (uint32_t t = 0u; t < nt; t++) {
            for (uint32_t x = 0u; x < nx; x++) row[x] = rff[(size_t)t * nx + x];
            ref_fft(row, nx, -1.0);
            for (uint32_t x = 0u; x < nx; x++) a[(size_t)t * nx + x] = row[x];
        }
        for (uint32_t kx = 0u; kx < nx; kx++) {
            for (uint32_t t = 0u; t < nt; t++) col[t] = a[(size_t)t * nx + kx];
            ref_fft(col, nt, -1.0);
            double jx = kx < nx / 2u ? (double)kx : (double)kx - nx;
            double qq = rho2 * jx * jx;
            for (uint32_t m = 0u; m < nt; m++) {
                double mm = m < nt / 2u ? (double)m : (double)m - nt;
                double complex v = 0.0;
                if (mm != 0.0 && mm * mm >= qq) {
                    double b = mm + qq / mm;
                    if (fabs(b) <= (double)(nt / 2u) - 1.0) {
                        double fl = floor(b), fr = b - fl;
                        int32_t i0 = (int32_t)fl;
                        if (p->interp == BM_ULTRASOUND_INTERP_CUBIC) {
                            double wm = ((-0.5 * fr + 1.0) * fr - 0.5) * fr;
                            double w0 = (1.5 * fr - 2.5) * fr * fr + 1.0;
                            double w1 = ((-1.5 * fr + 2.0) * fr + 0.5) * fr;
                            double w2 = (0.5 * fr - 0.5) * fr * fr;
                            v = wm * col[(uint32_t)(i0 - 1) & (nt - 1u)] +
                                w0 * col[(uint32_t)i0 & (nt - 1u)] +
                                w1 * col[(uint32_t)(i0 + 1) & (nt - 1u)] +
                                w2 * col[(uint32_t)(i0 + 2) & (nt - 1u)];
                        } else {
                            double complex c0 = col[(uint32_t)i0 & (nt - 1u)];
                            double complex c1 = col[(uint32_t)(i0 + 1) & (nt - 1u)];
                            v = c0 + fr * (c1 - c0);
                        }
                        if ((p->flags & BM_ULTRASOUND_STOLT_FLAG_NO_JACOBIAN) == 0u) {
                            v *= 1.0 - qq / (mm * mm);
                        }
                    }
                }
                q[m] = v;
            }
            ref_fft(q, nt, 1.0);
            for (uint32_t t = 0u; t < nt; t++) a[(size_t)t * nx + kx] = q[t];
        }
        for (uint32_t t = 0u; t < nt; t++) {
            for (uint32_t x = 0u; x < nx; x++) row[x] = a[(size_t)t * nx + x];
            ref_fft(row, nx, 1.0);
            for (uint32_t x = 0u; x < nx; x++) {
                size_t o = ((size_t)f * nt + t) * nx + x;
                img[2u * o] = creal(row[x]) / ((double)nt * nx);
                img[2u * o + 1u] = cimag(row[x]) / ((double)nt * nx);
            }
        }
    }
    free(a);
    free(col);
    free(q);
    free(row);
}

static double ref_wv_at(const double *f, uint32_t nx, uint32_t nz, int iz, int ix)
{
    double sg = 1.0;
    if (ix == -1 || ix == (int)nx || iz == -1 || iz == (int)nz) return 0.0;
    if (ix == -2) { ix = 0; sg = -sg; }
    if (ix == (int)nx + 1) { ix = (int)nx - 1; sg = -sg; }
    if (iz == -2) { iz = 0; sg = -sg; }
    if (iz == (int)nz + 1) { iz = (int)nz - 1; sg = -sg; }
    return sg * f[(size_t)iz * nx + (uint32_t)ix];
}

static double ref_wv_lap(const double *f, uint32_t nx, uint32_t nz, int iz, int ix,
                         double h)
{
    double c = f[(size_t)iz * nx + (uint32_t)ix];
    double sx = 16.0 * (ref_wv_at(f, nx, nz, iz, ix - 1) + ref_wv_at(f, nx, nz, iz, ix + 1)) -
                (ref_wv_at(f, nx, nz, iz, ix - 2) + ref_wv_at(f, nx, nz, iz, ix + 2)) - 30.0 * c;
    double sz = 16.0 * (ref_wv_at(f, nx, nz, iz - 1, ix) + ref_wv_at(f, nx, nz, iz + 1, ix)) -
                (ref_wv_at(f, nx, nz, iz - 2, ix) + ref_wv_at(f, nx, nz, iz + 2, ix)) - 30.0 * c;
    return (sx + sz) / (12.0 * h * h);
}

static void ref_westervelt(const wv_scene *s, double *out)
{
    const bm_ultrasound_westervelt_params *p = &s->p;
    const uint32_t nz = p->nz, nx = p->nx;
    const size_t plane = (size_t)nz * nx;
    double *pm = dalloc(plane), *pc = dalloc(plane), *pn = dalloc(plane);
    double c2 = (double)p->c * p->c, k2 = 2.0 * p->beta / (p->rho * c2);
    double dt = p->dt;
    for (uint32_t f = 0u; f < p->n_fields; f++) {
        for (size_t i = 0u; i < plane; i++) pc[i] = pm[i] = s->p0[f * plane + i];
        for (uint32_t n = 0u; n < p->n_steps; n++) {
            for (uint32_t iz = 0u; iz < nz; iz++) {
                for (uint32_t ix = 0u; ix < nx; ix++) {
                    size_t o = (size_t)iz * nx + ix;
                    double lap = ref_wv_lap(pc, nx, nz, (int)iz, (int)ix, p->h);
                    double lapm = ref_wv_lap(pm, nx, nz, (int)iz, (int)ix, p->h);
                    double v = (pc[o] - pm[o]) / dt;
                    double acc = c2 * lap + p->delta * (lap - lapm) / dt + k2 * v * v;
                    double pt = acc / (1.0 - k2 * pc[o]);
                    uint32_t dxd = ix < nx - 1u - ix ? ix : nx - 1u - ix;
                    uint32_t dzd = iz < nz - 1u - iz ? iz : nz - 1u - iz;
                    double g = 1.0;
                    if (dxd < p->sponge_width) {
                        double t = (double)(p->sponge_width - dxd) / p->sponge_width;
                        g *= 1.0 - p->sponge_strength * t * t;
                    }
                    if (dzd < p->sponge_width) {
                        double t = (double)(p->sponge_width - dzd) / p->sponge_width;
                        g *= 1.0 - p->sponge_strength * t * t;
                    }
                    pn[o] = g * (2.0 * pc[o] - g * pm[o] + dt * dt * pt);
                }
            }
            for (uint32_t k = 0u; k < p->n_src; k++) {
                pn[s->src[k]] += dt * dt * s->sig[(size_t)k * p->n_steps + n];
            }
            double *t = pm;
            pm = pc;
            pc = pn;
            pn = t;
        }
        for (size_t i = 0u; i < plane; i++) out[f * plane + i] = pc[i];
    }
    free(pm);
    free(pc);
    free(pn);
}

static void ref_doppler(const float *iq, uint32_t npix, uint32_t np, uint32_t wall,
                        const bm_ultrasound_doppler_params *p, double *vel,
                        double *r0o)
{
    double q[3][256];
    for (uint32_t k = 0u; k < wall; k++) {
        double mid = 0.5 * (np - 1u);
        for (uint32_t n = 0u; n < np; n++) {
            double t = ((double)n - mid) / mid;
            q[k][n] = k == 0u ? 1.0 : (k == 1u ? t : t * t);
        }
        for (uint32_t pass = 0u; pass < 2u; pass++) {
            for (uint32_t j = 0u; j < k; j++) {
                double d = 0.0;
                for (uint32_t n = 0u; n < np; n++) d += q[j][n] * q[k][n];
                for (uint32_t n = 0u; n < np; n++) q[k][n] -= d * q[j][n];
            }
        }
        double nr = 0.0;
        for (uint32_t n = 0u; n < np; n++) nr += q[k][n] * q[k][n];
        for (uint32_t n = 0u; n < np; n++) q[k][n] /= sqrt(nr);
    }
    double complex r[256];
    for (uint32_t px = 0u; px < npix; px++) {
        for (uint32_t n = 0u; n < np; n++) {
            r[n] = iq[2u * ((size_t)px * np + n)] +
                   I * iq[2u * ((size_t)px * np + n) + 1u];
        }
        for (uint32_t k = 0u; k < wall; k++) {
            double complex c = 0.0;
            for (uint32_t n = 0u; n < np; n++) c += q[k][n] * r[n];
            for (uint32_t n = 0u; n < np; n++) r[n] -= c * q[k][n];
        }
        double complex r1 = 0.0;
        double a = 0.0, b = 0.0;
        for (uint32_t n = 1u; n < np; n++) {
            r1 += r[n] * conj(r[n - 1u]);
            b += creal(r[n] * conj(r[n]));
            a += creal(r[n - 1u] * conj(r[n - 1u]));
        }
        vel[px] = (double)p->c * p->prf / (4.0 * M_PI * p->f0) * carg(r1);
        if (r0o != NULL) r0o[px] = 0.5 * (a + b);
    }
}

static void ref_pat(const pat_scene *s, double *img)
{
    const bm_ultrasound_pat_params *p = &s->p;
    double om = 0.0;
    for (uint32_t d = 0u; d < p->n_sensors; d++) om += s->wt ? s->wt[d] : 1.0;
    double *b = dalloc(p->n_t);
    for (uint32_t f = 0u; f < p->n_frames; f++) {
        for (size_t i = 0u; i < (size_t)p->ny * p->nx; i++) img[f * p->ny * p->nx + i] = 0.0;
        for (uint32_t d = 0u; d < p->n_sensors; d++) {
            const float *y = s->sig + ((size_t)f * p->n_sensors + d) * p->n_t;
            uint32_t nt = p->n_t;
            for (uint32_t k = 0u; k < nt; k++) {
                double dy = k == 0u ? ((double)y[1] - y[0]) * p->fs
                            : (k + 1u == nt ? ((double)y[nt - 1u] - y[nt - 2u]) * p->fs
                                            : ((double)y[k + 1u] - y[k - 1u]) * 0.5 * p->fs);
                double tk = (double)p->t0 + (double)k / p->fs;
                b[k] = p->mode == BM_ULTRASOUND_PAT_UBP ? 2.0 * y[k] - 2.0 * tk * dy
                                                        : (double)y[k];
            }
            double w = s->wt ? s->wt[d] : 1.0;
            for (uint32_t iy = 0u; iy < p->ny; iy++) {
                double yf = (double)p->y0 + (double)iy * p->dy;
                for (uint32_t ix = 0u; ix < p->nx; ix++) {
                    double xf = (double)p->x0 + (double)ix * p->dx;
                    double r = hypot(xf - s->xy[2u * d], yf - s->xy[2u * d + 1u]);
                    double sm = (r / p->c - p->t0) * p->fs;
                    if (!(sm >= 0.0) || !(sm < (double)(nt - 1u))) continue;
                    double fl = floor(sm);
                    uint32_t i0 = (uint32_t)fl;
                    double v = b[i0] + (sm - fl) * (b[i0 + 1u] - b[i0]);
                    img[((size_t)f * p->ny + iy) * p->nx + ix] += w * v / om;
                }
            }
        }
    }
    free(b);
}

// ---------------------------------------------------------------------------
// CPU: validation order
// ---------------------------------------------------------------------------

static void test_cpu_validation(void)
{
    printf("  validation: ARG > NONFINITE > RANGE, overlaps, subnormals\n");
    float buf[256] = {0.0f};
    bm_ultrasound_das_params dp = bm_ultrasound_das_params_default(1u, 4u, 16u, 4u, 4u);
    CHECK(bm_ultrasound_das_params_check(&dp) == BM_OK);
    CHECK(bm_cpu_ultrasound_das_f32(NULL, buf, buf + 128, NULL, NULL, &dp, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_ultrasound_das_f32(buf, buf + 128, buf + 130, NULL, NULL, NULL, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_ultrasound_das_f32(buf, buf + 128, buf + 8, NULL, NULL, &dp, NULL) == BM_ERR_ARG);
    bm_ultrasound_das_params bad = dp;
    bad.apod = 9u;
    bad.c = NAN;
    CHECK(bm_ultrasound_das_params_check(&bad) == BM_ERR_ARG);
    bad = dp;
    bad.c = NAN;
    bad.dz = -1.0f;
    CHECK(bm_ultrasound_das_params_check(&bad) == BM_ERR_NONFINITE);
    bad = dp;
    bad.c = 1.0e-40f;
    CHECK(bm_ultrasound_das_params_check(&bad) == BM_ERR_RANGE);
    bad = dp;
    bad.tukey_alpha = 1.5f;
    CHECK(bm_ultrasound_das_params_check(&bad) == BM_ERR_RANGE);
    bad = dp;
    bad.flags = 0x80u;
    CHECK(bm_ultrasound_das_params_check(&bad) == BM_ERR_ARG);

    bm_ultrasound_cpwc_params cp = bm_ultrasound_cpwc_params_default(1u, 2u, 8u, 16u, 2u, 2u);
    CHECK(bm_ultrasound_cpwc_params_check(&cp) == BM_OK);
    cp.beamformer = BM_ULTRASOUND_BF_MVDR;
    cp.mvdr_sub = 9u;
    CHECK(bm_ultrasound_cpwc_params_check(&cp) == BM_ERR_ARG);
    cp.mvdr_sub = 4u;
    cp.mvdr_loading = INFINITY;
    CHECK(bm_ultrasound_cpwc_params_check(&cp) == BM_ERR_NONFINITE);
    cp.mvdr_loading = -1.0f;
    CHECK(bm_ultrasound_cpwc_params_check(&cp) == BM_ERR_RANGE);
    cp.mvdr_loading = 0.0f;
    float ang[2] = {0.0f, NAN};
    float *iq = falloc(1u * 2u * 8u * 16u * 2u);
    float ex[8] = {0.0f};
    float img[8] = {0.0f};
    CHECK(bm_cpu_ultrasound_cpwc_f32(iq, ang, ex, img, NULL, &cp, NULL) == BM_ERR_NONFINITE);
    ang[1] = 2.0f;
    CHECK(bm_cpu_ultrasound_cpwc_f32(iq, ang, ex, img, NULL, &cp, NULL) == BM_ERR_RANGE);
    free(iq);

    bm_ultrasound_stolt_params sp = bm_ultrasound_stolt_params_default(1u, 16u, 16u);
    CHECK(bm_ultrasound_stolt_params_check(&sp) == BM_OK);
    sp.nt = 24u;
    CHECK(bm_ultrasound_stolt_params_check(&sp) == BM_ERR_ARG);
    sp.nt = 16u;
    sp.dx = 0.0f;
    CHECK(bm_ultrasound_stolt_params_check(&sp) == BM_ERR_RANGE);

    bm_ultrasound_westervelt_params wp = bm_ultrasound_westervelt_params_default(1u, 16u, 16u, 4u);
    CHECK(bm_ultrasound_westervelt_params_check(&wp) == BM_OK);
    wp.dt = 1.0e-6f;
    CHECK(bm_ultrasound_westervelt_params_check(&wp) == BM_ERR_RANGE);
    wp.dt = 2.0e-8f;
    wp.sponge_width = 9u;
    CHECK(bm_ultrasound_westervelt_params_check(&wp) == BM_ERR_ARG);
    wp.sponge_width = 0u;
    wp.n_sensors = 1u;
    float *wf = falloc(16u * 16u * 3u);
    uint32_t sidx = 9999u;
    CHECK(bm_cpu_ultrasound_westervelt_f32(wf, NULL, NULL, NULL, &sidx, wf + 256,
                                           NULL, wf + 512, NULL, &wp, NULL) == BM_ERR_RANGE);
    free(wf);

    bm_ultrasound_doppler_params op = bm_ultrasound_doppler_params_default(4u, 3u);
    op.wall = BM_ULTRASOUND_WALL_QUADRATIC;
    CHECK(bm_ultrasound_doppler_params_check(&op) == BM_ERR_ARG);
    op.wall = BM_ULTRASOUND_WALL_MEAN;
    op.f0 = 1.0e-39f;
    CHECK(bm_ultrasound_doppler_params_check(&op) == BM_ERR_RANGE);

    bm_ultrasound_pat_params pp = bm_ultrasound_pat_params_default(1u, 4u, 8u, 2u, 2u);
    float xy[8] = {0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 1.0f, NAN, 0.0f};
    float sig[32] = {0.0f}, pim[4] = {0.0f}, wt[4] = {1.0f, -1.0f, 1.0f, -1.0f};
    CHECK(bm_cpu_ultrasound_pat_f32(sig, xy, NULL, pim, &pp, NULL) == BM_ERR_NONFINITE);
    xy[6] = 1.0f;
    CHECK(bm_cpu_ultrasound_pat_f32(sig, xy, wt, pim, &pp, NULL) == BM_ERR_RANGE);
    CHECK(bm_cpu_ultrasound_pat_f32(sig, xy, NULL, sig + 2, &pp, NULL) == BM_ERR_ARG);
}

// ---------------------------------------------------------------------------
// CPU: analytic checks per pillar
// ---------------------------------------------------------------------------

static void test_cpu_das(void)
{
    printf("  das: point focus, CF = 1, unity gain, CF bounds, shift, double ref\n");
    das_scene s;
    das_scene_make(&s, 1u, 64u, 512u, 48u, 40u, 1u, 0);
    s.p.f_number = 0.0f;
    s.p.apod = BM_ULTRASOUND_APOD_RECT;
    s.p.interp = BM_ULTRASOUND_INTERP_CUBIC;
    const size_t npix = (size_t)s.p.nz * s.p.nx;
    float *img = falloc(2u * npix), *cf = falloc(npix), *bmo = falloc(npix);
    bm_ultrasound_info info;
    CHECK(bm_cpu_ultrasound_das_f32(s.iq, s.ex, img, cf, bmo, &s.p, &info) == BM_OK);
    size_t best = 0u;
    double bv = -1.0;
    for (size_t i = 0u; i < npix; i++) {
        double m = hypot(img[2u * i], img[2u * i + 1u]);
        if (m > bv) {
            bv = m;
            best = i;
        }
    }
    size_t want = (size_t)s.sx_iz * s.p.nx + s.sx_ix;
    CHECK(best == want);
    CHECK_LT(fabs(1.0 - (double)cf[want]), 1.0e-5);
    CHECK_LT(fabs(info.output_peak - bv), 1.0e-6);
    CHECK(bmo[want] <= 0.0f && bmo[want] > -1.0f);

    das_scene u;
    das_scene_make(&u, 2u, 32u, 256u, 16u, 24u, 0u, 0);
    for (size_t i = 0u; i < (size_t)2u * 32u * 256u; i++) {
        u.iq[2u * i] = 1.0f;
        u.iq[2u * i + 1u] = 0.0f;
    }
    u.p.f_demod = 0.0f;
    u.p.f_number = 1.0f;
    u.p.apod = BM_ULTRASOUND_APOD_TUKEY;
    float *uimg = falloc(2u * 2u * 16u * 24u), *ucf = falloc(2u * 16u * 24u);
    CHECK(bm_cpu_ultrasound_das_f32(u.iq, u.ex, uimg, ucf, NULL, &u.p, NULL) == BM_OK);
    double worst = 0.0;
    for (size_t i = 0u; i < (size_t)2u * 16u * 24u; i++) {
        if (ucf[i] == 0.0f) continue;
        double d = fabs((double)uimg[2u * i] - 1.0) + fabs((double)uimg[2u * i + 1u]);
        if (d > worst) worst = d;
    }
    CHECK_LT(worst, 1.0e-6);
    das_scene_free(&u);
    free(uimg);
    free(ucf);

    das_scene r;
    das_scene_make(&r, 2u, 48u, 640u, 40u, 32u, 6u, 1);
    r.p.f_number = 1.2f;
    r.p.apod = BM_ULTRASOUND_APOD_HANN;
    const size_t rp = (size_t)2u * 40u * 32u;
    float *ri = falloc(2u * rp), *rc = falloc(rp);
    float *ri1 = falloc(2u * rp), *rc1 = falloc(rp);
    CHECK(bm_cpu_ultrasound_das_f32(r.iq, r.ex, ri, rc, NULL, &r.p, NULL) == BM_OK);
    float cmin = 1.0f, cmax = 0.0f;
    for (size_t i = 0u; i < rp; i++) {
        if (rc[i] < cmin) cmin = rc[i];
        if (rc[i] > cmax) cmax = rc[i];
    }
    CHECK(cmin >= 0.0f && cmax <= 1.0f);
    r.p.threads = 1u;
    CHECK(bm_cpu_ultrasound_das_f32(r.iq, r.ex, ri1, rc1, NULL, &r.p, NULL) == BM_OK);
    CHECK(same_bits(ri, ri1, 2u * rp) && same_bits(rc, rc1, rp));
    r.p.threads = 0u;
    double *ref = dalloc(2u * rp);
    ref_das(&r, ref, NULL);
    CHECK_LT(rel_l2_d(ri, ref, 2u * rp), 1.0e-5);
    r.p.interp = BM_ULTRASOUND_INTERP_LINEAR;
    r.p.f_number = 0.0f;
    r.p.apod = BM_ULTRASOUND_APOD_RECT;
    double *rcf = dalloc(rp);
    CHECK(bm_cpu_ultrasound_das_f32(r.iq, r.ex, ri, rc, NULL, &r.p, NULL) == BM_OK);
    ref_das(&r, ref, rcf);
    CHECK_LT(rel_l2_d(ri, ref, 2u * rp), 1.0e-5);
    CHECK_LT(rel_l2_d(rc, rcf, rp), 1.0e-5);

    const float shift = 8.0f * r.p.dx;
    for (uint32_t e = 0u; e < r.p.n_elem; e++) r.ex[e] += shift;
    r.p.x0 += shift;
    CHECK(bm_cpu_ultrasound_das_f32(r.iq, r.ex, ri1, rc1, NULL, &r.p, NULL) == BM_OK);
    CHECK_LT(rel_l2(ri1, ri, 2u * rp), 1.0e-5);
    das_scene_free(&r);
    free(ri);
    free(rc);
    free(ri1);
    free(rc1);
    free(ref);
    free(rcf);
    das_scene_free(&s);
    free(img);
    free(cf);
    free(bmo);
}

static void zc_channels(float *iq, uint32_t ne, uint32_t ns, uint32_t k)
{
    for (uint32_t e = 0u; e < ne; e++) {
        uint32_t n = e % k;
        double ph = -M_PI * (double)n * (double)(n + 1u) / (double)k;
        for (uint32_t t = 0u; t < ns; t++) {
            iq[2u * ((size_t)e * ns + t)] = (float)cos(ph);
            iq[2u * ((size_t)e * ns + t) + 1u] = (float)sin(ph);
        }
    }
}

static void test_cpu_cpwc(void)
{
    printf("  cpwc: steered alignment gain N_a, MVDR distortionless, white noise, variance\n");
    cpwc_scene s;
    cpwc_scene_make(&s, 1u, 5u, 64u, 640u, 40u, 32u, 0);
    s.p.f_number = 0.0f;
    s.p.apod = BM_ULTRASOUND_APOD_RECT;
    s.p.interp = BM_ULTRASOUND_INTERP_CUBIC;
    const size_t npix = (size_t)s.p.nz * s.p.nx;
    float *img = falloc(2u * npix), *dg = falloc(4u * npix);
    CHECK(bm_cpu_ultrasound_cpwc_f32(s.iq, s.ang, s.ex, img, dg, &s.p, NULL) == BM_OK);
    size_t want = (size_t)s.sx_iz * s.p.nx + s.sx_ix;
    size_t best = 0u;
    double bv = -1.0;
    for (size_t i = 0u; i < npix; i++) {
        double m = hypot(img[2u * i], img[2u * i + 1u]);
        if (m > bv) {
            bv = m;
            best = i;
        }
    }
    CHECK(best == want);
    CHECK_LT(fabs(hypot(img[2u * want], img[2u * want + 1u]) - 5.0) / 5.0, 1.0e-5);

    cpwc_scene r;
    cpwc_scene_make(&r, 2u, 3u, 40u, 512u, 24u, 20u, 1);
    r.p.f_number = 1.0f;
    const size_t rp = (size_t)2u * 24u * 20u;
    float *ri = falloc(2u * rp), *ri1 = falloc(2u * rp);
    double *ref = dalloc(2u * rp);
    CHECK(bm_cpu_ultrasound_cpwc_f32(r.iq, r.ang, r.ex, ri, NULL, &r.p, NULL) == BM_OK);
    ref_cpwc_das(&r, ref);
    CHECK_LT(rel_l2_d(ri, ref, 2u * rp), 1.0e-5);
    r.p.threads = 1u;
    CHECK(bm_cpu_ultrasound_cpwc_f32(r.iq, r.ang, r.ex, ri1, NULL, &r.p, NULL) == BM_OK);
    CHECK(same_bits(ri, ri1, 2u * rp));

    r.p.threads = 0u;
    r.p.beamformer = BM_ULTRASOUND_BF_MVDR;
    r.p.mvdr_sub = 12u;
    float *rd = falloc(4u * rp);
    bm_ultrasound_info info;
    CHECK(bm_cpu_ultrasound_cpwc_f32(r.iq, r.ang, r.ex, ri, rd, &r.p, &info) == BM_OK);
    double dist = 0.0, vr_viol = 0.0;
    for (size_t i = 0u; i < rp; i++) {
        double d = hypot((double)rd[4u * i] - 1.0, (double)rd[4u * i + 1u]);
        if (d > dist) dist = d;
        double v = (double)rd[4u * i + 2u] - (double)rd[4u * i + 3u] * (1.0 + 1.0e-5);
        if (v > vr_viol) vr_viol = v;
    }
    CHECK_LT(dist, 1.0e-6);
    CHECK(vr_viol <= 0.0);
    CHECK_LT(info.aux_value, 1.0e-6);
    r.p.threads = 1u;
    float *rd1 = falloc(4u * rp);
    CHECK(bm_cpu_ultrasound_cpwc_f32(r.iq, r.ang, r.ex, ri1, rd1, &r.p, NULL) == BM_OK);
    CHECK(same_bits(ri, ri1, 2u * rp) && same_bits(rd, rd1, 4u * rp));

    const uint32_t L = 8u, K = 13u, ne = K + L - 1u, ns = 64u;
    bm_ultrasound_cpwc_params wp = bm_ultrasound_cpwc_params_default(1u, 1u, ne, ns, 4u, 4u);
    wp.beamformer = BM_ULTRASOUND_BF_MVDR;
    wp.mvdr_sub = L;
    wp.f_demod = 0.0f;
    wp.z0 = 1.0e-3f;
    float *wiq = falloc((size_t)ne * ns * 2u), wang[1] = {0.0f};
    float *wex = falloc(ne);
    for (uint32_t e = 0u; e < ne; e++) wex[e] = (float)e * 1.0e-4f;
    zc_channels(wiq, ne, ns, K);
    wp.c = 1.0e7f;
    float wimg[32] = {0.0f}, wdg[64] = {0.0f};
    CHECK(bm_cpu_ultrasound_cpwc_f32(wiq, wang, wex, wimg, wdg, &wp, NULL) == BM_OK);
    for (uint32_t i = 0u; i < 16u; i++) {
        CHECK_LT(fabs((double)wdg[4u * i + 2u] - 1.0 / L), 1.0e-6);
        CHECK_LT(fabs((double)wdg[4u * i + 3u] - 1.0 / L), 1.0e-6);
        CHECK_LT(hypot((double)wdg[4u * i] - 1.0, (double)wdg[4u * i + 1u]), 1.0e-6);
    }
    free(wiq);
    free(wex);
    cpwc_scene_free(&s);
    cpwc_scene_free(&r);
    free(img);
    free(dg);
    free(ri);
    free(ri1);
    free(rd);
    free(rd1);
    free(ref);
}

static void test_cpu_stolt(void)
{
    printf("  stolt: hyperbola collapse, flat reflector, shift, Parseval bound, double ref\n");
    bm_ultrasound_stolt_params p = bm_ultrasound_stolt_params_default(1u, 256u, 128u);
    p.dx = 3.0e-4f;
    float *rf = stolt_scene(&p, 1u, 60u, 100u);
    const size_t n = (size_t)256u * 128u;
    float *img = falloc(2u * n);
    CHECK(bm_cpu_ultrasound_stolt_f32(rf, img, &p, NULL) == BM_OK);
    size_t best = 0u;
    double bv = -1.0;
    for (size_t i = 0u; i < n; i++) {
        double m = hypot(img[2u * i], img[2u * i + 1u]);
        if (m > bv) {
            bv = m;
            best = i;
        }
    }
    CHECK(best == (size_t)100u * 128u + 60u);
    double ein = 0.0, eout = 0.0;
    for (size_t i = 0u; i < n; i++) {
        ein += (double)rf[i] * rf[i];
        eout += (double)img[2u * i] * img[2u * i] + (double)img[2u * i + 1u] * img[2u * i + 1u];
    }
    CHECK(eout <= ein);

    float *flat = falloc(n);
    for (uint32_t x = 0u; x < 128u; x++) {
        for (uint32_t t = 0u; t < 256u; t++) {
            double tt = (double)t - 160.0;
            flat[(size_t)t * 128u + x] = (float)exp(-0.5 * tt * tt / 4.0);
        }
    }
    CHECK(bm_cpu_ultrasound_stolt_f32(flat, img, &p, NULL) == BM_OK);
    int rows_ok = 1;
    for (uint32_t x = 0u; x < 128u; x++) {
        uint32_t bz = 0u;
        double bm = -1.0;
        for (uint32_t z = 0u; z < 256u; z++) {
            size_t o = (size_t)z * 128u + x;
            double m = hypot(img[2u * o], img[2u * o + 1u]);
            if (m > bm) {
                bm = m;
                bz = z;
            }
        }
        if (bz != 160u) rows_ok = 0;
    }
    CHECK(rows_ok);

    bm_ultrasound_stolt_params q = bm_ultrasound_stolt_params_default(2u, 64u, 32u);
    q.dx = 2.0e-4f;
    float *rq = stolt_scene(&q, 3u, 15u, 30u);
    for (size_t i = 0u; i < (size_t)2u * 64u * 32u; i++) rq[i] += rng_f(-0.05f, 0.05f);
    const size_t nq = (size_t)2u * 64u * 32u;
    float *iq = falloc(2u * nq), *iq1 = falloc(2u * nq);
    double *ref = dalloc(2u * nq);
    for (int interp = 0; interp < 2; interp++) {
        q.interp = (uint32_t)interp;
        CHECK(bm_cpu_ultrasound_stolt_f32(rq, iq, &q, NULL) == BM_OK);
        ref_stolt(&q, rq, ref);
        CHECK_LT(rel_l2_d(iq, ref, 2u * nq), 1.0e-5);
        q.threads = 1u;
        CHECK(bm_cpu_ultrasound_stolt_f32(rq, iq1, &q, NULL) == BM_OK);
        CHECK(same_bits(iq, iq1, 2u * nq));
        q.threads = 0u;
    }
    float *rs = falloc(nq);
    const uint32_t sh = 5u;
    for (uint32_t f = 0u; f < 2u; f++) {
        for (uint32_t t = 0u; t < 64u; t++) {
            for (uint32_t x = 0u; x < 32u; x++) {
                uint32_t xs = x + sh;
                if (xs >= 32u) xs -= 32u;
                rs[((size_t)f * 64u + t) * 32u + xs] =
                    rq[((size_t)f * 64u + t) * 32u + x];
            }
        }
    }
    CHECK(bm_cpu_ultrasound_stolt_f32(rs, iq1, &q, NULL) == BM_OK);
    float *back = falloc(2u * nq);
    for (uint32_t f = 0u; f < 2u; f++) {
        for (uint32_t t = 0u; t < 64u; t++) {
            for (uint32_t x = 0u; x < 32u; x++) {
                uint32_t xs = x + sh;
                if (xs >= 32u) xs -= 32u;
                size_t a = ((size_t)f * 64u + t) * 32u + x;
                size_t b = ((size_t)f * 64u + t) * 32u + xs;
                back[2u * a] = iq1[2u * b];
                back[2u * a + 1u] = iq1[2u * b + 1u];
            }
        }
    }
    CHECK_LT(rel_l2(back, iq, 2u * nq), 1.0e-5);
    for (int trial = 0; trial < 4; trial++) {
        for (size_t i = 0u; i < nq; i++) rs[i] = rng_f(-1.0f, 1.0f);
        CHECK(bm_cpu_ultrasound_stolt_f32(rs, iq1, &q, NULL) == BM_OK);
        double a = 0.0, b = 0.0;
        for (size_t i = 0u; i < nq; i++) {
            a += (double)rs[i] * rs[i];
            b += (double)iq1[2u * i] * iq1[2u * i] + (double)iq1[2u * i + 1u] * iq1[2u * i + 1u];
        }
        CHECK(b <= a);
    }
    free(rf);
    free(img);
    free(flat);
    free(rq);
    free(iq);
    free(iq1);
    free(ref);
    free(rs);
    free(back);
}

static void test_cpu_westervelt(void)
{
    printf("  westervelt: energy, standing mode, harmonic scaling, reciprocity, decay\n");
    wv_scene s;
    wv_scene_make(&s, 2u, 48u, 40u, 300u, 0u, 0u, 0.0f, 0.0f, 0u);
    const size_t plane = (size_t)48u * 40u;
    float *po = falloc(2u * plane), *pp = falloc(2u * plane), dg[8] = {0.0f};
    CHECK(bm_cpu_ultrasound_westervelt_f32(s.p0, NULL, NULL, NULL, NULL, po, pp,
                                           NULL, dg, &s.p, NULL) == BM_OK);
    CHECK_LT(fabs((double)dg[0] - dg[1]) / fabs((double)dg[1]), 1.0e-4);
    CHECK_LT(fabs((double)dg[4] - dg[5]) / fabs((double)dg[5]), 1.0e-4);

    const uint32_t nz = 30u, nx = 26u, mz = 3u, mx = 2u, steps = 200u;
    bm_ultrasound_westervelt_params mp = bm_ultrasound_westervelt_params_default(1u, nz, nx, steps);
    mp.beta = 0.0f;
    float *mode = falloc((size_t)nz * nx), *mprev = falloc((size_t)nz * nx);
    double tz = M_PI * mz / (nz + 1.0), tx = M_PI * mx / (nx + 1.0);
    double lz = (-2.0 * cos(2.0 * tz) + 32.0 * cos(tz) - 30.0) / 12.0;
    double lx = (-2.0 * cos(2.0 * tx) + 32.0 * cos(tx) - 30.0) / 12.0;
    double cfl2 = pow((double)mp.c * mp.dt / mp.h, 2.0);
    double wd = acos(1.0 + 0.5 * cfl2 * (lz + lx));
    for (uint32_t iz = 0u; iz < nz; iz++) {
        for (uint32_t ix = 0u; ix < nx; ix++) {
            double v = sin(tz * (iz + 1.0)) * sin(tx * (ix + 1.0));
            mode[(size_t)iz * nx + ix] = (float)v;
            mprev[(size_t)iz * nx + ix] = (float)(v * cos(wd));
        }
    }
    float *mo = falloc((size_t)nz * nx);
    CHECK(bm_cpu_ultrasound_westervelt_f32(mode, mprev, NULL, NULL, NULL, mo, NULL,
                                           NULL, NULL, &mp, NULL) == BM_OK);
    double num = 0.0, den = 0.0, cw = cos(wd * steps);
    for (size_t i = 0u; i < (size_t)nz * nx; i++) {
        double d = mo[i] - cw * mode[i];
        num += d * d;
        den += (double)mode[i] * mode[i];
    }
    CHECK_LT(sqrt(num / den), 1.0e-4);
    double kk = sqrt(pow(M_PI * mz / ((nz + 1.0) * mp.h), 2.0) +
                     pow(M_PI * mx / ((nx + 1.0) * mp.h), 2.0));
    double wc = (double)mp.c * kk * mp.dt;
    CHECK_LT(fabs(wd - wc) / wc, 2.0e-3);

    wv_scene h;
    wv_scene_make(&h, 1u, 64u, 64u, 400u, 1u, 1u, 0.0f, 0.0f, 10u);
    memset(h.p0, 0, (size_t)64u * 64u * sizeof(float));
    const size_t hp = (size_t)64u * 64u;
    float *t_lin = falloc(400u), *t_a = falloc(400u), *t_b = falloc(400u), *t_c = falloc(400u);
    float *ho = falloc(hp);
    CHECK(bm_cpu_ultrasound_westervelt_f32(h.p0, NULL, h.src, h.sig, h.sens, ho, NULL,
                                           t_lin, NULL, &h.p, NULL) == BM_OK);
    h.p.beta = 3.0e3f;
    CHECK(bm_cpu_ultrasound_westervelt_f32(h.p0, NULL, h.src, h.sig, h.sens, ho, NULL,
                                           t_a, NULL, &h.p, NULL) == BM_OK);
    h.p.beta = 6.0e3f;
    CHECK(bm_cpu_ultrasound_westervelt_f32(h.p0, NULL, h.src, h.sig, h.sens, ho, NULL,
                                           t_b, NULL, &h.p, NULL) == BM_OK);
    h.p.beta = 3.0e3f;
    for (uint32_t n = 0u; n < 400u; n++) h.sig[n] *= 2.0f;
    float *t_l2 = falloc(400u);
    h.p.beta = 0.0f;
    CHECK(bm_cpu_ultrasound_westervelt_f32(h.p0, NULL, h.src, h.sig, h.sens, ho, NULL,
                                           t_l2, NULL, &h.p, NULL) == BM_OK);
    h.p.beta = 3.0e3f;
    CHECK(bm_cpu_ultrasound_westervelt_f32(h.p0, NULL, h.src, h.sig, h.sens, ho, NULL,
                                           t_c, NULL, &h.p, NULL) == BM_OK);
    double f0 = 1.0 / 24.0, a2[3] = {0.0, 0.0, 0.0};
    const float *nl[3] = {t_a, t_b, t_c};
    const float *ln[3] = {t_lin, t_lin, t_l2};
    for (int k = 0; k < 3; k++) {
        double complex acc = 0.0;
        for (uint32_t n = 200u; n < 392u; n++) {
            acc += ((double)nl[k][n] - ln[k][n]) * cexp(-I * 2.0 * M_PI * 2.0 * f0 * n);
        }
        a2[k] = cabs(acc);
    }
    CHECK(a2[0] > 0.0);
    CHECK_LT(fabs(a2[1] / a2[0] - 2.0) / 2.0, 1.0e-2);
    CHECK_LT(fabs(a2[2] / a2[0] - 4.0) / 4.0, 1.0e-2);

    wv_scene rc;
    wv_scene_make(&rc, 1u, 40u, 36u, 160u, 1u, 1u, 0.0f, 0.0f, 0u);
    memset(rc.p0, 0, (size_t)40u * 36u * sizeof(float));
    uint32_t A = 12u * 36u + 9u, B = 27u * 36u + 25u;
    float *ta = falloc(160u), *tb = falloc(160u), *ro = falloc((size_t)40u * 36u);
    rc.src[0] = A;
    rc.sens[0] = B;
    CHECK(bm_cpu_ultrasound_westervelt_f32(rc.p0, NULL, rc.src, rc.sig, rc.sens, ro, NULL,
                                           ta, NULL, &rc.p, NULL) == BM_OK);
    rc.src[0] = B;
    rc.sens[0] = A;
    CHECK(bm_cpu_ultrasound_westervelt_f32(rc.p0, NULL, rc.src, rc.sig, rc.sens, ro, NULL,
                                           tb, NULL, &rc.p, NULL) == BM_OK);
    CHECK_LT(rel_l2(ta, tb, 160u), 1.0e-5);
    rc.src[0] = 20u * 36u + 17u;
    rc.sens[0] = 0u;
    float *sym = falloc((size_t)40u * 36u);
    for (uint32_t iz = 0u; iz < 40u; iz++) {
        for (uint32_t ix = 0u; ix < 36u; ix++) {
            double dzz = iz - 17.0, dxx = ix - 17.5;
            rc.p0[(size_t)iz * 36u + ix] = (float)(1.0e4 * exp(-(dzz * dzz + dxx * dxx) / 10.0));
        }
    }
    rc.p.n_src = 0u;
    CHECK(bm_cpu_ultrasound_westervelt_f32(rc.p0, NULL, NULL, NULL, rc.sens, ro, NULL,
                                           ta, NULL, &rc.p, NULL) == BM_OK);
    for (uint32_t iz = 0u; iz < 40u; iz++) {
        for (uint32_t ix = 0u; ix < 36u; ix++) {
            sym[(size_t)iz * 36u + ix] = ro[(size_t)iz * 36u + (35u - ix)];
        }
    }
    CHECK_LT(rel_l2(sym, ro, (size_t)40u * 36u), 1.0e-6);

    wv_scene dc;
    wv_scene_make(&dc, 1u, 32u, 32u, 25u, 0u, 0u, 0.0f, 2.0e-6f, 0u);
    const size_t dpn = (size_t)32u * 32u;
    float *cur = falloc(dpn), *prv = falloc(dpn), *nc = falloc(dpn), *np = falloc(dpn);
    memcpy(cur, dc.p0, dpn * sizeof(float));
    memcpy(prv, dc.p0, dpn * sizeof(float));
    double last = INFINITY;
    int decreasing = 1;
    for (int seg = 0; seg < 6; seg++) {
        float d4[4] = {0.0f};
        CHECK(bm_cpu_ultrasound_westervelt_f32(cur, prv, NULL, NULL, NULL, nc, np, NULL,
                                               d4, &dc.p, NULL) == BM_OK);
        if (seg > 0 && !((double)d4[1] <= last)) decreasing = 0;
        if (!((double)d4[0] < (double)d4[1])) decreasing = 0;
        last = d4[0];
        memcpy(cur, nc, dpn * sizeof(float));
        memcpy(prv, np, dpn * sizeof(float));
    }
    CHECK(decreasing);

    wv_scene q;
    wv_scene_make(&q, 2u, 24u, 20u, 60u, 2u, 2u, 3.5f, 1.0e-6f, 4u);
    const size_t qn = (size_t)2u * 24u * 20u;
    float *qo = falloc(qn), *qo1 = falloc(qn), *tr = falloc(2u * 2u * 60u), *tr1 = falloc(2u * 2u * 60u);
    double *ref = dalloc(qn);
    CHECK(bm_cpu_ultrasound_westervelt_f32(q.p0, NULL, q.src, q.sig, q.sens, qo, NULL, tr,
                                           NULL, &q.p, NULL) == BM_OK);
    ref_westervelt(&q, ref);
    CHECK_LT(rel_l2_d(qo, ref, qn), 1.0e-5);
    q.p.threads = 1u;
    CHECK(bm_cpu_ultrasound_westervelt_f32(q.p0, NULL, q.src, q.sig, q.sens, qo1, NULL, tr1,
                                           NULL, &q.p, NULL) == BM_OK);
    CHECK(same_bits(qo, qo1, qn) && same_bits(tr, tr1, 2u * 2u * 60u));

    wv_scene_free(&s);
    wv_scene_free(&h);
    wv_scene_free(&rc);
    wv_scene_free(&dc);
    wv_scene_free(&q);
    free(po);
    free(pp);
    free(mode);
    free(mprev);
    free(mo);
    free(t_lin);
    free(t_a);
    free(t_b);
    free(t_c);
    free(t_l2);
    free(ho);
    free(ta);
    free(tb);
    free(ro);
    free(sym);
    free(cur);
    free(prv);
    free(nc);
    free(np);
    free(qo);
    free(qo1);
    free(tr);
    free(tr1);
    free(ref);
}

static void test_cpu_doppler(void)
{
    printf("  doppler: pure tone, clutter rejection, sign flip, |R1| <= R0, double ref\n");
    const uint32_t np = 16u;
    bm_ultrasound_doppler_params p = bm_ultrasound_doppler_params_default(5u, np);
    p.wall = BM_ULTRASOUND_WALL_NONE;
    float iq[5u * 16u * 2u];
    const double wts[5] = {0.3, -1.1, 2.5, -2.9, 0.0001};
    for (uint32_t q = 0u; q < 5u; q++) {
        for (uint32_t n = 0u; n < np; n++) {
            iq[2u * (q * np + n)] = (float)(0.7 * cos(wts[q] * n + 0.4));
            iq[2u * (q * np + n) + 1u] = (float)(0.7 * sin(wts[q] * n + 0.4));
        }
    }
    float vel[5], var[5], pw[5], rr[20];
    CHECK(bm_cpu_ultrasound_doppler_f32(iq, vel, var, pw, rr, &p, NULL) == BM_OK);
    double vs = (double)p.c * p.prf / (4.0 * M_PI * p.f0);
    double vscale2 = 2.0 * (double)p.prf * p.prf * pow(p.c / (4.0 * M_PI * p.f0), 2.0);
    for (uint32_t q = 0u; q < 5u; q++) {
        CHECK_LT(fabs((double)vel[q] - vs * wts[q]) / (vs * 3.0), 1.0e-6);
        CHECK_LT((double)var[q] / vscale2, 1.0e-6);
        CHECK(hypot(rr[4u * q + 1u], rr[4u * q + 2u]) <= (double)rr[4u * q] * (1.0 + 1.0e-6));
    }
    float cj[5u * 16u * 2u], vel2[5];
    for (uint32_t i = 0u; i < 5u * np; i++) {
        cj[2u * i] = iq[2u * i];
        cj[2u * i + 1u] = -iq[2u * i + 1u];
    }
    CHECK(bm_cpu_ultrasound_doppler_f32(cj, vel2, NULL, NULL, NULL, &p, NULL) == BM_OK);
    for (uint32_t q = 0u; q < 5u; q++) CHECK(vel2[q] == -vel[q]);

    bm_ultrasound_doppler_params c = bm_ultrasound_doppler_params_default(3u, 32u);
    float dc[3u * 32u * 2u];
    for (uint32_t q = 0u; q < 3u; q++) {
        for (uint32_t n = 0u; n < 32u; n++) {
            dc[2u * (q * 32u + n)] = 1000.0f * (float)(q + 1u);
            dc[2u * (q * 32u + n) + 1u] = -700.0f;
        }
    }
    float cr[12], cv[3];
    for (uint32_t wall = 1u; wall <= 3u; wall++) {
        c.wall = wall;
        CHECK(bm_cpu_ultrasound_doppler_f32(dc, cv, NULL, NULL, cr, &c, NULL) == BM_OK);
        for (uint32_t q = 0u; q < 3u; q++) {
            double e0 = 32.0 * (pow(1000.0 * (q + 1.0), 2.0) + 700.0 * 700.0);
            CHECK((double)cr[4u * q] <= e0 * 1.0e-10);
        }
    }

    const uint32_t npix = 777u, ens = 24u;
    float *rq = doppler_scene(npix, ens, 3.0);
    float *v1 = falloc(npix), *v2 = falloc(npix), *r1 = falloc(4u * npix), *r2 = falloc(4u * npix);
    double *rv = dalloc(npix), *r0 = dalloc(npix);
    for (uint32_t wall = 0u; wall <= 3u; wall++) {
        bm_ultrasound_doppler_params d = bm_ultrasound_doppler_params_default(npix, ens);
        d.wall = wall;
        CHECK(bm_cpu_ultrasound_doppler_f32(rq, v1, NULL, NULL, r1, &d, NULL) == BM_OK);
        ref_doppler(rq, npix, ens, wall, &d, rv, r0);
        CHECK_LT(rel_l2_d(v1, rv, npix), 1.0e-5);
        int cs = 1;
        for (uint32_t i = 0u; i < npix; i++) {
            if (hypot(r1[4u * i + 1u], r1[4u * i + 2u]) > (double)r1[4u * i] * (1.0 + 1.0e-6)) cs = 0;
            if (r1[4u * i + 3u] < 0.0f || r1[4u * i + 3u] > 1.0f) cs = 0;
        }
        CHECK(cs);
        d.threads = 1u;
        CHECK(bm_cpu_ultrasound_doppler_f32(rq, v2, NULL, NULL, r2, &d, NULL) == BM_OK);
        CHECK(same_bits(v1, v2, npix) && same_bits(r1, r2, 4u * npix));
    }
    free(rq);
    free(v1);
    free(v2);
    free(r1);
    free(r2);
    free(rv);
    free(r0);
}

static void test_cpu_pat(void)
{
    printf("  pat: point focus, adjoint identity, radial symmetry, linearity, double ref\n");
    pat_scene s;
    const uint32_t n = 48u;
    pat_scene_make(&s, 1u, 128u, 1024u, n, 6.0 / 8192.0, -4.0 / 8192.0, 1.0, 0);
    float *img = falloc((size_t)n * n);
    CHECK(bm_cpu_ultrasound_pat_f32(s.sig, s.xy, NULL, img, &s.p, NULL) == BM_OK);
    size_t best = 0u;
    for (size_t i = 0u; i < (size_t)n * n; i++) {
        if (img[i] > img[best]) best = i;
    }
    CHECK(best == (size_t)(n / 2u - 4u) * n + (n / 2u + 6u));

    pat_scene c;
    pat_scene_make(&c, 1u, 64u, 1024u, n, 0.0, 0.0, 1.0, 0);
    CHECK(bm_cpu_ultrasound_pat_f32(c.sig, c.xy, NULL, img, &c.p, NULL) == BM_OK);
    float *tr = falloc((size_t)n * n);
    for (uint32_t y = 0u; y < n; y++) {
        for (uint32_t x = 0u; x < n; x++) tr[(size_t)x * n + y] = img[(size_t)y * n + x];
    }
    CHECK_LT(rel_l2(tr, img, (size_t)n * n), 1.0e-5);

    pat_scene a;
    pat_scene_make(&a, 2u, 40u, 512u, 32u, 2.0 / 8192.0, 1.0 / 8192.0, 1.0, 1);
    a.p.mode = BM_ULTRASOUND_PAT_FORWARD;
    const size_t ni = (size_t)2u * 32u * 32u, nsig = (size_t)2u * 40u * 512u;
    float *x = falloc(ni), *fx = falloc(nsig), *y = falloc(nsig), *bty = falloc(ni);
    for (size_t i = 0u; i < ni; i++) x[i] = rng_f(-1.0f, 1.0f);
    for (size_t i = 0u; i < nsig; i++) y[i] = rng_f(-1.0f, 1.0f);
    CHECK(bm_cpu_ultrasound_pat_f32(x, a.xy, a.wt, fx, &a.p, NULL) == BM_OK);
    a.p.mode = BM_ULTRASOUND_PAT_DAS;
    CHECK(bm_cpu_ultrasound_pat_f32(y, a.xy, a.wt, bty, &a.p, NULL) == BM_OK);
    double lhs = 0.0, rhs = 0.0;
    for (size_t i = 0u; i < nsig; i++) lhs += (double)fx[i] * y[i];
    for (size_t i = 0u; i < ni; i++) rhs += (double)x[i] * bty[i];
    CHECK_LT(rel_diff(lhs, rhs), 1.0e-5);

    pat_scene b;
    pat_scene_make(&b, 2u, 40u, 512u, 32u, -3.0 / 8192.0, 2.0 / 8192.0, 0.5, 1);
    float *ia = falloc(ni), *ib = falloc(ni), *iab = falloc(ni), *mix = falloc(nsig);
    a.p.mode = BM_ULTRASOUND_PAT_UBP;
    b.p.mode = BM_ULTRASOUND_PAT_UBP;
    CHECK(bm_cpu_ultrasound_pat_f32(a.sig, a.xy, a.wt, ia, &a.p, NULL) == BM_OK);
    CHECK(bm_cpu_ultrasound_pat_f32(b.sig, b.xy, b.wt, ib, &b.p, NULL) == BM_OK);
    for (size_t i = 0u; i < nsig; i++) mix[i] = 2.0f * a.sig[i] - 0.5f * b.sig[i];
    CHECK(bm_cpu_ultrasound_pat_f32(mix, a.xy, a.wt, iab, &a.p, NULL) == BM_OK);
    for (size_t i = 0u; i < ni; i++) ia[i] = 2.0f * ia[i] - 0.5f * ib[i];
    CHECK_LT(rel_l2(iab, ia, ni), 1.0e-5);

    double *ref = dalloc(ni);
    float *i1 = falloc(ni);
    CHECK(bm_cpu_ultrasound_pat_f32(a.sig, a.xy, a.wt, ia, &a.p, NULL) == BM_OK);
    ref_pat(&a, ref);
    CHECK_LT(rel_l2_d(ia, ref, ni), 1.0e-5);
    a.p.threads = 1u;
    CHECK(bm_cpu_ultrasound_pat_f32(a.sig, a.xy, a.wt, i1, &a.p, NULL) == BM_OK);
    CHECK(same_bits(ia, i1, ni));
    pat_scene_free(&s);
    pat_scene_free(&c);
    pat_scene_free(&a);
    pat_scene_free(&b);
    free(img);
    free(tr);
    free(x);
    free(fx);
    free(y);
    free(bty);
    free(ia);
    free(ib);
    free(iab);
    free(mix);
    free(ref);
    free(i1);
}

static void test_cpu_audit_hardening(void)
{
    printf("  audit hardening: edge NaN/Inf, B-mode/power overflow, Stolt NaN, WV beta=0, PAT subnormal/overflow\n");
    // 1. DAS: elem_x = +Inf with f_number > 0 must return BM_ERR_NONFINITE;
    //    Hann edge w == 0 NaN sample must return BM_ERR_NONFINITE;
    //    B-mode log10(mag / ref) overflow must return BM_ERR_NONFINITE.
    {
        bm_ultrasound_das_params p = bm_ultrasound_das_params_default(1u, 1u, 128u, 1u, 1u);
        p.f_number = 1.0f;
        p.apod = BM_ULTRASOUND_APOD_HANN;
        p.z0 = 2.0e-3f;
        p.x0 = 0.0f;
        float iq[256] = {0.0f}, ex[1] = {INFINITY}, img[2] = {0.0f}, bm[1] = {0.0f};
        CHECK(bm_cpu_ultrasound_das_f32(iq, ex, img, NULL, NULL, &p, NULL) == BM_ERR_NONFINITE);
        // u = -1.0 -> Hann weight w == 0, sample is NaN
        ex[0] = 1.0e-3f; // ddx = -1e-3, half_ap = 1e-3 -> u = -1 -> w = 0
        for (uint32_t i = 0u; i < 256u; i++) iq[i] = NAN;
        CHECK(bm_cpu_ultrasound_das_f32(iq, ex, img, NULL, NULL, &p, NULL) == BM_ERR_NONFINITE);
        // B-mode overflow: finite iq, tiny ref_level so mag / ref == +Inf
        ex[0] = 0.0f;
        for (uint32_t i = 0u; i < 128u; i++) {
            iq[2u * i] = 1.0e20f;
            iq[2u * i + 1u] = 0.0f;
        }
        p.ref_level = 1.0e-25f;
        CHECK(bm_cpu_ultrasound_das_f32(iq, ex, img, NULL, bm, &p, NULL) == BM_ERR_NONFINITE);
    }
    // 2. CPWC: elem_x = +Inf with f_number > 0, Hann edge NaN, and MVDR trace overflow with diag == NULL
    {
        bm_ultrasound_cpwc_params p = bm_ultrasound_cpwc_params_default(1u, 1u, 1u, 128u, 1u, 1u);
        p.f_number = 1.0f;
        p.apod = BM_ULTRASOUND_APOD_HANN;
        p.z0 = 2.0e-3f;
        p.x0 = 0.0f;
        float iq[256] = {0.0f}, ang[1] = {0.0f}, ex[1] = {INFINITY}, img[2] = {0.0f};
        CHECK(bm_cpu_ultrasound_cpwc_f32(iq, ang, ex, img, NULL, &p, NULL) == BM_ERR_NONFINITE);
        ex[0] = 1.0e-3f;
        for (uint32_t i = 0u; i < 256u; i++) iq[i] = NAN;
        CHECK(bm_cpu_ultrasound_cpwc_f32(iq, ang, ex, img, NULL, &p, NULL) == BM_ERR_NONFINITE);

        bm_ultrasound_cpwc_params mp = bm_ultrasound_cpwc_params_default(1u, 1u, 4u, 64u, 1u, 1u);
        mp.beamformer = BM_ULTRASOUND_BF_MVDR;
        mp.mvdr_sub = 2u;
        mp.z0 = 2.0e-3f;
        mp.x0 = 0.0f;
        mp.f_demod = 0.0f;
        float miq[4u * 64u * 2u], mex[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = 0u; i < 4u * 64u; i++) {
            miq[2u * i] = 1.0e22f;
            miq[2u * i + 1u] = 0.0f;
        }
        CHECK(bm_cpu_ultrasound_cpwc_f32(miq, ang, mex, img, NULL, &mp, NULL) == BM_ERR_NONFINITE);
    }
    // 3. Stolt: NaN in rf_in even when large rho2 zeroes remapped bins
    {
        bm_ultrasound_stolt_params sp = bm_ultrasound_stolt_params_default(1u, 16u, 16u);
        sp.dx = 1.0e-7f;
        float rf[256] = {0.0f}, img[512] = {0.0f};
        rf[17] = NAN;
        CHECK(bm_cpu_ultrasound_stolt_f32(rf, img, &sp, NULL) == BM_ERR_NONFINITE);
    }
    // 4. Westervelt: beta == 0 with large finite field so v*v overflows must NOT return BM_ERR_RANGE
    {
        bm_ultrasound_westervelt_params wp = bm_ultrasound_westervelt_params_default(1u, 16u, 16u, 1u);
        wp.beta = 0.0f;
        float p0[256] = {0.0f}, pprev[256] = {0.0f}, po[256] = {0.0f}, ppo[256] = {0.0f};
        p0[8u * 16u + 8u] = 1.0e14f;
        pprev[8u * 16u + 8u] = 0.0f;
        // v = 1e14 / 2e-8 = 5e21 -> v*v = 2.5e43 (+Inf), but linear wave (beta==0) stays finite!
        CHECK(bm_cpu_ultrasound_westervelt_f32(p0, pprev, NULL, NULL, NULL, po, ppo, NULL, NULL, &wp, NULL) == BM_OK);
        // diag_out ratio overflow (e1 / e0 == +Inf) with finite e0, e1
        float p1[256] = {0.0f}, p1p[256] = {0.0f}, dg[4] = {0.0f};
        uint32_t si[1] = {8u * 16u + 8u};
        float ss[1] = {1.0e24f};
        p1[8u * 16u + 8u] = 1.0e-18f;
        p1p[8u * 16u + 8u] = 1.0e-18f;
        wp.n_src = 1u;
        CHECK(bm_cpu_ultrasound_westervelt_f32(p1, p1p, si, ss, NULL, po, NULL, NULL, dg, &wp, NULL) == BM_ERR_NONFINITE);
    }
    // 5. Doppler: pow_out overflow when r0 * k2 overflows to +Inf
    {
        bm_ultrasound_doppler_params dp = bm_ultrasound_doppler_params_default(1u, 4u);
        dp.wall = BM_ULTRASOUND_WALL_NONE;
        dp.ref_power = 1.0e-25f;
        float iq[8] = {1.0e10f, 0.0f, 1.0e10f, 0.0f, 1.0e10f, 0.0f, 1.0e10f, 0.0f};
        float vel[1] = {0.0f}, pw[1] = {0.0f};
        CHECK(bm_cpu_ultrasound_doppler_f32(iq, vel, NULL, pw, NULL, &dp, NULL) == BM_ERR_NONFINITE);
    }
    // 6. PAT: subnormal weight sum (< FLT_MIN) returns BM_ERR_RANGE;
    //    overflowing dxs^2 + dys^2 in BP and FWD returns BM_ERR_NONFINITE
    {
        bm_ultrasound_pat_params pp = bm_ultrasound_pat_params_default(1u, 2u, 8u, 2u, 2u);
        float sig[16] = {0.0f}, xy[4] = {0.0f, 0.0f, 1.0f, 0.0f}, img[4] = {0.0f};
        float subwt[2] = {1.0e-40f, 1.0e-40f};
        CHECK(bm_cpu_ultrasound_pat_f32(sig, xy, subwt, img, &pp, NULL) == BM_ERR_RANGE);
        xy[0] = 1.0e20f;
        CHECK(bm_cpu_ultrasound_pat_f32(sig, xy, NULL, img, &pp, NULL) == BM_ERR_NONFINITE);
        pp.mode = BM_ULTRASOUND_PAT_FORWARD;
        CHECK(bm_cpu_ultrasound_pat_f32(img, xy, NULL, sig, &pp, NULL) == BM_ERR_NONFINITE);
    }
}

// ---------------------------------------------------------------------------
// GPU, HETERO and encoders
// ---------------------------------------------------------------------------

static id<MTLDevice> g_dev;
static id<MTLCommandQueue> g_q;

static id<MTLBuffer> sbuf(const void *data, size_t bytes, size_t off)
{
    id<MTLBuffer> b = [g_dev newBufferWithLength:(bytes + off + 64u)
                                          options:MTLResourceStorageModeShared];
    if (b == nil) exit(2);
    memset(b.contents, 0xA5, b.length);
    if (data != NULL) memcpy((uint8_t *)b.contents + off, data, bytes);
    return b;
}

static id<MTLBuffer> pbuf_from(id<MTLBuffer> shared)
{
    id<MTLBuffer> b = [g_dev newBufferWithLength:shared.length
                                          options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [g_q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:shared sourceOffset:0 toBuffer:b destinationOffset:0
                  size:shared.length];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return b;
}

static void pbuf_to(id<MTLBuffer> priv, id<MTLBuffer> shared)
{
    id<MTLCommandBuffer> cb = [g_q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv sourceOffset:0 toBuffer:shared destinationOffset:0
                  size:shared.length];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static bm_ultrasound_buf ub(id<MTLBuffer> b, size_t off)
{
    bm_ultrasound_buf r = {(__bridge void *)b, off};
    return r;
}

static bm_ultrasound_buf unone(void)
{
    bm_ultrasound_buf r = {NULL, 0u};
    return r;
}

static const float *fptr(id<MTLBuffer> b, size_t off)
{
    return (const float *)((const uint8_t *)b.contents + off);
}

static int canaries_ok(id<MTLBuffer> b, size_t off, size_t len)
{
    const uint8_t *raw = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (raw[i] != 0xA5u) return 0;
    }
    for (size_t i = off + len; i < b.length; i++) {
        if (raw[i] != 0xA5u) return 0;
    }
    return 1;
}

static bm_gpu_ultrasound *mk_ctx(bm_ultrasound_mode mode)
{
    bm_gpu_ultrasound *c = NULL;
    char msg[256] = {0};
    bm_status st = bm_gpu_ultrasound_create((__bridge void *)g_dev,
                                            (__bridge void *)g_q, mode, &c, msg,
                                            sizeof msg);
    if (st != BM_OK) {
        fprintf(stderr, "create failed: %s (%s)\n", bm_status_str(st), msg);
        exit(1);
    }
    return c;
}

static void check_info_parity(const bm_ultrasound_info *a,
                              const bm_ultrasound_info *b, double tol)
{
    CHECK_LT(rel_diff(a->output_peak, b->output_peak), 1.0e-6);
    CHECK_LT(rel_diff(a->output_rms, b->output_rms), tol);
    CHECK_LT(rel_diff(a->total_value, b->total_value), tol);
    CHECK_LT(rel_diff(a->aux_value, b->aux_value), tol);
    CHECK(a->aux_count == b->aux_count);
}

// Every mode against the CPU entry point on one scene per pillar.
static void test_hw_parity(void)
{
    printf("  [hw] CPU 1T == 10T == GPU == HETERO == AUTO on all six pillars\n");
    bm_gpu_ultrasound *gpu = mk_ctx(BM_ULTRASOUND_GPU);
    bm_gpu_ultrasound *het = mk_ctx(BM_ULTRASOUND_HETERO);
    bm_gpu_ultrasound *aut = mk_ctx(BM_ULTRASOUND_AUTO);
    bm_gpu_ultrasound *ctxs[3] = {gpu, het, aut};

    {
        das_scene s;
        das_scene_make(&s, 2u, 48u, 640u, 64u, 48u, 5u, 1);
        s.p.f_number = 1.4f;
        s.p.interp = BM_ULTRASOUND_INTERP_CUBIC;
        s.p.flags = BM_ULTRASOUND_DAS_FLAG_CF_WEIGHT;
        const size_t np = (size_t)2u * 64u * 48u;
        float *ri = falloc(2u * np), *rc = falloc(np), *rb = falloc(np);
        bm_ultrasound_info ci;
        CHECK(bm_cpu_ultrasound_das_f32(s.iq, s.ex, ri, rc, rb, &s.p, &ci) == BM_OK);
        id<MTLBuffer> biq = sbuf(s.iq, (size_t)2u * 48u * 640u * 8u, 0u);
        id<MTLBuffer> bex = sbuf(s.ex, 48u * 4u, 0u);
        int bitwise = 1;
        for (int m = 0; m < 3; m++) {
            if (m == 1) CHECK(bm_gpu_ultrasound_set_split(het, 0.5f) == BM_OK);
            id<MTLBuffer> bi = sbuf(NULL, np * 8u, 0u), bc = sbuf(NULL, np * 4u, 0u),
                          bb = sbuf(NULL, np * 4u, 0u);
            bm_ultrasound_info gi;
            CHECK(bm_gpu_ultrasound_das_f32(ctxs[m], ub(biq, 0), ub(bex, 0), ub(bi, 0),
                                            ub(bc, 0), ub(bb, 0), &s.p, &gi) == BM_OK);
            CHECK_LT(rel_l2(fptr(bi, 0), ri, 2u * np), 1.0e-5);
            CHECK_LT(rel_l2(fptr(bc, 0), rc, np), 1.0e-5);
            CHECK_LT(rel_l2(fptr(bb, 0), rb, np), 1.0e-5);
            if (!same_bits(fptr(bi, 0), ri, 2u * np)) bitwise = 0;
            check_info_parity(&gi, &ci, 1.0e-5);
            if (m == 1) CHECK(gi.gpu_items > 0u && gi.cpu_items > 0u);
        }
        printf("      das bitwise CPU == GPU: %s\n", bitwise ? "yes" : "no");
        CHECK(bm_gpu_ultrasound_set_split(het, 0.0f) == BM_OK);
        das_scene_free(&s);
        free(ri);
        free(rc);
        free(rb);
    }
    {
        for (int mode = 0; mode < 2; mode++) {
            cpwc_scene s;
            cpwc_scene_make(&s, 2u, 3u, 40u, 512u, 32u, 24u, 1);
            s.p.f_number = 1.0f;
            s.p.beamformer = (uint32_t)mode;
            s.p.mvdr_sub = 10u;
            const size_t np = (size_t)2u * 32u * 24u;
            float *ri = falloc(2u * np), *rd = falloc(4u * np);
            bm_ultrasound_info ci;
            CHECK(bm_cpu_ultrasound_cpwc_f32(s.iq, s.ang, s.ex, ri, rd, &s.p, &ci) == BM_OK);
            id<MTLBuffer> biq = sbuf(s.iq, (size_t)2u * 3u * 40u * 512u * 8u, 0u);
            id<MTLBuffer> ban = sbuf(s.ang, 3u * 4u, 0u);
            id<MTLBuffer> bex = sbuf(s.ex, 40u * 4u, 0u);
            for (int m = 0; m < 3; m++) {
                if (m == 1) CHECK(bm_gpu_ultrasound_set_split(het, 0.5f) == BM_OK);
                id<MTLBuffer> bi = sbuf(NULL, np * 8u, 0u), bd = sbuf(NULL, np * 16u, 0u);
                bm_ultrasound_info gi;
                CHECK(bm_gpu_ultrasound_cpwc_f32(ctxs[m], ub(biq, 0), ub(ban, 0), ub(bex, 0),
                                                 ub(bi, 0), ub(bd, 0), &s.p, &gi) == BM_OK);
                CHECK_LT(rel_l2(fptr(bi, 0), ri, 2u * np), 1.0e-5);
                CHECK_LT(rel_l2(fptr(bd, 0), rd, 4u * np), 1.0e-5);
                check_info_parity(&gi, &ci, 1.0e-5);
            }
            CHECK(bm_gpu_ultrasound_set_split(het, 0.0f) == BM_OK);
            cpwc_scene_free(&s);
            free(ri);
            free(rd);
        }
    }
    {
        bm_ultrasound_stolt_params p = bm_ultrasound_stolt_params_default(4u, 128u, 64u);
        p.dx = 2.0e-4f;
        p.interp = BM_ULTRASOUND_INTERP_CUBIC;
        float *rf = stolt_scene(&p, 4u, 30u, 60u);
        const size_t n = (size_t)4u * 128u * 64u;
        float *ri = falloc(2u * n);
        bm_ultrasound_info ci;
        CHECK(bm_cpu_ultrasound_stolt_f32(rf, ri, &p, &ci) == BM_OK);
        id<MTLBuffer> brf = sbuf(rf, n * 4u, 0u);
        for (int m = 0; m < 3; m++) {
            if (m == 1) CHECK(bm_gpu_ultrasound_set_split(het, 0.5f) == BM_OK);
            id<MTLBuffer> bi = sbuf(NULL, n * 8u, 0u);
            bm_ultrasound_info gi;
            CHECK(bm_gpu_ultrasound_stolt_f32(ctxs[m], ub(brf, 0), ub(bi, 0), &p, &gi) == BM_OK);
            CHECK_LT(rel_l2(fptr(bi, 0), ri, 2u * n), 1.0e-5);
            check_info_parity(&gi, &ci, 1.0e-5);
        }
        CHECK(bm_gpu_ultrasound_set_split(het, 0.0f) == BM_OK);
        free(rf);
        free(ri);
    }
    {
        wv_scene s;
        wv_scene_make(&s, 3u, 48u, 40u, 80u, 2u, 3u, 3.5f, 1.0e-6f, 5u);
        const size_t n = (size_t)3u * 48u * 40u;
        const size_t nt = (size_t)3u * 3u * 80u;
        float *po = falloc(n), *pp = falloc(n), *tr = falloc(nt), dg[12] = {0.0f};
        bm_ultrasound_info ci;
        CHECK(bm_cpu_ultrasound_westervelt_f32(s.p0, NULL, s.src, s.sig, s.sens, po, pp,
                                               tr, dg, &s.p, &ci) == BM_OK);
        id<MTLBuffer> bp0 = sbuf(s.p0, n * 4u, 0u);
        id<MTLBuffer> bsi = sbuf(s.src, 2u * 4u, 0u);
        id<MTLBuffer> bss = sbuf(s.sig, 2u * 80u * 4u, 0u);
        id<MTLBuffer> bse = sbuf(s.sens, 3u * 4u, 0u);
        int bitwise = 1;
        for (int m = 0; m < 3; m++) {
            if (m == 1) CHECK(bm_gpu_ultrasound_set_split(het, 0.5f) == BM_OK);
            id<MTLBuffer> bo = sbuf(NULL, n * 4u, 0u), bq = sbuf(NULL, n * 4u, 0u);
            id<MTLBuffer> bt = sbuf(NULL, nt * 4u, 0u), bd = sbuf(NULL, 48u, 0u);
            bm_ultrasound_info gi;
            CHECK(bm_gpu_ultrasound_westervelt_f32(ctxs[m], ub(bp0, 0), unone(), ub(bsi, 0),
                                                   ub(bss, 0), ub(bse, 0), ub(bo, 0),
                                                   ub(bq, 0), ub(bt, 0), ub(bd, 0), &s.p,
                                                   &gi) == BM_OK);
            CHECK_LT(rel_l2(fptr(bo, 0), po, n), 1.0e-5);
            CHECK_LT(rel_l2(fptr(bq, 0), pp, n), 1.0e-5);
            CHECK_LT(rel_l2(fptr(bt, 0), tr, nt), 1.0e-5);
            CHECK_LT(rel_l2(fptr(bd, 0), dg, 12u), 1.0e-5);
            if (!same_bits(fptr(bo, 0), po, n)) bitwise = 0;
            check_info_parity(&gi, &ci, 1.0e-5);
            CHECK(gi.steps == 80u);
        }
        printf("      westervelt bitwise CPU == GPU: %s\n", bitwise ? "yes" : "no");
        CHECK(bm_gpu_ultrasound_set_split(het, 0.0f) == BM_OK);
        wv_scene_free(&s);
        free(po);
        free(pp);
        free(tr);
    }
    {
        const uint32_t npix = 20000u, ens = 16u;
        float *iq = doppler_scene(npix, ens, 2.0);
        bm_ultrasound_doppler_params p = bm_ultrasound_doppler_params_default(npix, ens);
        p.wall = BM_ULTRASOUND_WALL_LINEAR;
        float *v = falloc(npix), *va = falloc(npix), *pw = falloc(npix), *rr = falloc(4u * npix);
        bm_ultrasound_info ci;
        CHECK(bm_cpu_ultrasound_doppler_f32(iq, v, va, pw, rr, &p, &ci) == BM_OK);
        id<MTLBuffer> biq = sbuf(iq, (size_t)npix * ens * 8u, 0u);
        for (int m = 0; m < 3; m++) {
            if (m == 1) CHECK(bm_gpu_ultrasound_set_split(het, 0.5f) == BM_OK);
            id<MTLBuffer> bv = sbuf(NULL, npix * 4u, 0u), bva = sbuf(NULL, npix * 4u, 0u);
            id<MTLBuffer> bpw = sbuf(NULL, npix * 4u, 0u), brr = sbuf(NULL, npix * 16u, 0u);
            bm_ultrasound_info gi;
            CHECK(bm_gpu_ultrasound_doppler_f32(ctxs[m], ub(biq, 0), ub(bv, 0), ub(bva, 0),
                                                ub(bpw, 0), ub(brr, 0), &p, &gi) == BM_OK);
            CHECK_LT(rel_l2(fptr(bv, 0), v, npix), 1.0e-5);
            CHECK_LT(rel_l2(fptr(bva, 0), va, npix), 1.0e-5);
            CHECK_LT(rel_l2(fptr(bpw, 0), pw, npix), 1.0e-5);
            CHECK_LT(rel_l2(fptr(brr, 0), rr, 4u * npix), 1.0e-5);
            check_info_parity(&gi, &ci, 1.0e-5);
        }
        CHECK(bm_gpu_ultrasound_set_split(het, 0.0f) == BM_OK);
        free(iq);
        free(v);
        free(va);
        free(pw);
        free(rr);
    }
    {
        for (uint32_t mode = 0u; mode < 3u; mode++) {
            pat_scene s;
            pat_scene_make(&s, 2u, 64u, 768u, 40u, 3.0 / 8192.0, -2.0 / 8192.0, 1.0, 1);
            s.p.mode = mode;
            const int fwd = mode == BM_ULTRASOUND_PAT_FORWARD;
            const size_t ni = (size_t)2u * 40u * 40u, ns = (size_t)2u * 64u * 768u;
            float *in = fwd ? falloc(ni) : s.sig;
            if (fwd) {
                for (size_t i = 0u; i < ni; i++) in[i] = rng_f(-1.0f, 1.0f);
            }
            size_t n_out = fwd ? ns : ni;
            float *ro = falloc(n_out);
            bm_ultrasound_info ci;
            CHECK(bm_cpu_ultrasound_pat_f32(in, s.xy, s.wt, ro, &s.p, &ci) == BM_OK);
            id<MTLBuffer> bin = sbuf(in, (fwd ? ni : ns) * 4u, 0u);
            id<MTLBuffer> bxy = sbuf(s.xy, 64u * 8u, 0u);
            id<MTLBuffer> bwt = sbuf(s.wt, 64u * 4u, 0u);
            for (int m = 0; m < 3; m++) {
                if (m == 1) CHECK(bm_gpu_ultrasound_set_split(het, 0.5f) == BM_OK);
                id<MTLBuffer> bo = sbuf(NULL, n_out * 4u, 0u);
                bm_ultrasound_info gi;
                CHECK(bm_gpu_ultrasound_pat_f32(ctxs[m], ub(bin, 0), ub(bxy, 0), ub(bwt, 0),
                                                ub(bo, 0), &s.p, &gi) == BM_OK);
                CHECK_LT(rel_l2(fptr(bo, 0), ro, n_out), 1.0e-5);
                check_info_parity(&gi, &ci, 1.0e-5);
            }
            CHECK(bm_gpu_ultrasound_set_split(het, 0.0f) == BM_OK);
            if (fwd) free(in);
            free(ro);
            pat_scene_free(&s);
        }
    }
    bm_gpu_ultrasound_free(gpu);
    bm_gpu_ultrasound_free(het);
    bm_gpu_ultrasound_free(aut);
}

static void test_hw_private_and_status(void)
{
    printf("  [hw] private buffers, mode rules, data-dependent status on the GPU\n");
    bm_gpu_ultrasound *gpu = mk_ctx(BM_ULTRASOUND_GPU);
    bm_gpu_ultrasound *cpu = mk_ctx(BM_ULTRASOUND_CPU);
    bm_gpu_ultrasound *het = mk_ctx(BM_ULTRASOUND_HETERO);
    bm_gpu_ultrasound *aut = mk_ctx(BM_ULTRASOUND_AUTO);
    const uint32_t npix = 4096u, ens = 12u;
    float *iq = doppler_scene(npix, ens, 1.0);
    bm_ultrasound_doppler_params p = bm_ultrasound_doppler_params_default(npix, ens);
    float *v = falloc(npix);
    CHECK(bm_cpu_ultrasound_doppler_f32(iq, v, NULL, NULL, NULL, &p, NULL) == BM_OK);
    id<MTLBuffer> siq = sbuf(iq, (size_t)npix * ens * 8u, 0u);
    id<MTLBuffer> piq = pbuf_from(siq);
    id<MTLBuffer> sv = sbuf(NULL, npix * 4u, 0u);
    id<MTLBuffer> pv = pbuf_from(sv);
    CHECK(bm_gpu_ultrasound_doppler_f32(gpu, ub(piq, 0), ub(pv, 0), unone(), unone(),
                                        unone(), &p, NULL) == BM_OK);
    pbuf_to(pv, sv);
    CHECK_LT(rel_l2(fptr(sv, 0), v, npix), 1.0e-5);
    CHECK(bm_gpu_ultrasound_doppler_f32(cpu, ub(piq, 0), ub(sv, 0), unone(), unone(),
                                        unone(), &p, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_ultrasound_doppler_f32(het, ub(siq, 0), ub(pv, 0), unone(), unone(),
                                        unone(), &p, NULL) == BM_ERR_ARG);
    memset(sv.contents, 0, sv.length);
    CHECK(bm_gpu_ultrasound_doppler_f32(aut, ub(piq, 0), ub(pv, 0), unone(), unone(),
                                        unone(), &p, NULL) == BM_OK);
    pbuf_to(pv, sv);
    CHECK_LT(rel_l2(fptr(sv, 0), v, npix), 1.0e-5);
    CHECK(bm_gpu_ultrasound_doppler_f32(gpu, ub(siq, 2), ub(sv, 0), unone(), unone(),
                                        unone(), &p, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_ultrasound_doppler_f32(gpu, ub(siq, 0), ub(siq, 0), unone(), unone(),
                                        unone(), &p, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_ultrasound_set_split(het, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_ultrasound_set_split(het, 1.0f) == BM_ERR_RANGE);

    // A single NaN sample on the GPU reaches the status bits.
    ((float *)siq.contents)[2u * (ens * 77u + 3u)] = NAN;
    CHECK(bm_gpu_ultrasound_doppler_f32(gpu, ub(siq, 0), ub(sv, 0), unone(), unone(),
                                        unone(), &p, NULL) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_ultrasound_doppler_f32(het, ub(siq, 0), ub(sv, 0), unone(), unone(),
                                        unone(), &p, NULL) == BM_ERR_NONFINITE);

    das_scene d;
    das_scene_make(&d, 1u, 64u, 256u, 70u, 66u, 1u, 0);
    d.ex[13] = NAN;
    id<MTLBuffer> diq = sbuf(d.iq, (size_t)64u * 256u * 8u, 0u);
    id<MTLBuffer> dex = sbuf(d.ex, 64u * 4u, 0u);
    id<MTLBuffer> dim = sbuf(NULL, (size_t)70u * 66u * 8u, 0u);
    CHECK(bm_gpu_ultrasound_das_f32(gpu, ub(diq, 0), ub(dex, 0), ub(dim, 0), unone(),
                                    unone(), &d.p, NULL) == BM_ERR_NONFINITE);

    cpwc_scene c;
    cpwc_scene_make(&c, 1u, 2u, 16u, 128u, 8u, 8u, 0);
    c.ang[1] = 1.6f;
    id<MTLBuffer> ciq = sbuf(c.iq, (size_t)2u * 16u * 128u * 8u, 0u);
    id<MTLBuffer> can = sbuf(c.ang, 8u, 0u);
    id<MTLBuffer> cex = sbuf(c.ex, 64u, 0u);
    id<MTLBuffer> cim = sbuf(NULL, 64u * 8u, 0u);
    CHECK(bm_gpu_ultrasound_cpwc_f32(gpu, ub(ciq, 0), ub(can, 0), ub(cex, 0), ub(cim, 0),
                                     unone(), &c.p, NULL) == BM_ERR_RANGE);
    CHECK(bm_gpu_ultrasound_cpwc_f32(het, ub(ciq, 0), ub(can, 0), ub(cex, 0), ub(cim, 0),
                                     unone(), &c.p, NULL) == BM_ERR_RANGE);
    ((float *)can.contents)[1] = NAN;
    CHECK(bm_gpu_ultrasound_cpwc_f32(gpu, ub(ciq, 0), ub(can, 0), ub(cex, 0), ub(cim, 0),
                                     unone(), &c.p, NULL) == BM_ERR_NONFINITE);

    wv_scene w;
    wv_scene_make(&w, 1u, 16u, 16u, 8u, 1u, 1u, 0.0f, 0.0f, 0u);
    w.src[0] = 9999u;
    id<MTLBuffer> wp = sbuf(w.p0, 256u * 4u, 0u), wo = sbuf(NULL, 256u * 4u, 0u);
    id<MTLBuffer> wsi = sbuf(w.src, 4u, 0u), wss = sbuf(w.sig, 8u * 4u, 0u);
    id<MTLBuffer> wse = sbuf(w.sens, 4u, 0u);
    CHECK(bm_gpu_ultrasound_westervelt_f32(gpu, ub(wp, 0), unone(), ub(wsi, 0), ub(wss, 0),
                                           ub(wse, 0), ub(wo, 0), unone(), unone(), unone(),
                                           &w.p, NULL) == BM_ERR_RANGE);
    ((float *)w.p0)[5] = 3.0e8f;
    w.p.beta = 3.5f;
    memcpy(wp.contents, w.p0, 256u * 4u);
    ((uint32_t *)wsi.contents)[0] = 3u;
    CHECK(bm_gpu_ultrasound_westervelt_f32(gpu, ub(wp, 0), unone(), ub(wsi, 0), ub(wss, 0),
                                           ub(wse, 0), ub(wo, 0), unone(), unone(), unone(),
                                           &w.p, NULL) == BM_ERR_RANGE);

    pat_scene q;
    pat_scene_make(&q, 1u, 8u, 64u, 8u, 0.0, 0.0, 1.0, 1);
    for (uint32_t i = 0u; i < 8u; i++) q.wt[i] = (i & 1u) ? -1.0f : 1.0f;
    id<MTLBuffer> qs = sbuf(q.sig, 8u * 64u * 4u, 0u), qx = sbuf(q.xy, 64u, 0u);
    id<MTLBuffer> qw = sbuf(q.wt, 32u, 0u), qo = sbuf(NULL, 64u * 4u, 0u);
    CHECK(bm_gpu_ultrasound_pat_f32(gpu, ub(qs, 0), ub(qx, 0), ub(qw, 0), ub(qo, 0), &q.p,
                                    NULL) == BM_ERR_RANGE);
    CHECK(bm_gpu_ultrasound_pat_f32(het, ub(qs, 0), ub(qx, 0), ub(qw, 0), ub(qo, 0), &q.p,
                                    NULL) == BM_ERR_RANGE);

    das_scene_free(&d);
    cpwc_scene_free(&c);
    wv_scene_free(&w);
    pat_scene_free(&q);
    free(iq);
    free(v);
    bm_gpu_ultrasound_free(gpu);
    bm_gpu_ultrasound_free(cpu);
    bm_gpu_ultrasound_free(het);
    bm_gpu_ultrasound_free(aut);
}

static float sum_word_f(id<MTLBuffer> b, size_t off, uint32_t w)
{
    float v = 0.0f;
    memcpy(&v, (const uint8_t *)b.contents + off + 4u * w, 4u);
    return v;
}

static uint32_t sum_word_u(id<MTLBuffer> b, size_t off, uint32_t w)
{
    uint32_t v = 0u;
    memcpy(&v, (const uint8_t *)b.contents + off + 4u * w, 4u);
    return v;
}

// All six encoders in one command buffer, every buffer at byte offset 4 and
// fenced by 0xA5 bytes that must survive.
static void test_hw_encode_chain(void)
{
    printf("  [hw] six encoders in one command buffer at offset 4 with 0xA5 guards\n");
    bm_gpu_ultrasound *ctx = mk_ctx(BM_ULTRASOUND_GPU);
    const size_t o4 = 4u;
    const size_t sb = BM_ULTRASOUND_SUMMARY_WORDS * 4u;

    das_scene d;
    das_scene_make(&d, 1u, 32u, 384u, 24u, 20u, 2u, 0);
    const size_t dn = (size_t)24u * 20u;
    float *dref = falloc(2u * dn);
    CHECK(bm_cpu_ultrasound_das_f32(d.iq, d.ex, dref, NULL, NULL, &d.p, NULL) == BM_OK);
    id<MTLBuffer> d_iq = sbuf(d.iq, (size_t)32u * 384u * 8u, o4);
    id<MTLBuffer> d_ex = sbuf(d.ex, 32u * 4u, o4);
    id<MTLBuffer> d_im = sbuf(NULL, dn * 8u, o4), d_s = sbuf(NULL, sb, o4);

    cpwc_scene c;
    cpwc_scene_make(&c, 1u, 3u, 24u, 384u, 16u, 12u, 0);
    c.p.beamformer = BM_ULTRASOUND_BF_MVDR;
    c.p.mvdr_sub = 6u;
    const size_t cn = (size_t)16u * 12u;
    float *cref = falloc(2u * cn);
    CHECK(bm_cpu_ultrasound_cpwc_f32(c.iq, c.ang, c.ex, cref, NULL, &c.p, NULL) == BM_OK);
    id<MTLBuffer> c_iq = sbuf(c.iq, (size_t)3u * 24u * 384u * 8u, o4);
    id<MTLBuffer> c_an = sbuf(c.ang, 12u, o4), c_ex = sbuf(c.ex, 24u * 4u, o4);
    id<MTLBuffer> c_im = sbuf(NULL, cn * 8u, o4), c_s = sbuf(NULL, sb, o4);

    bm_ultrasound_stolt_params sp = bm_ultrasound_stolt_params_default(1u, 64u, 32u);
    float *rf = stolt_scene(&sp, 2u, 14u, 30u);
    const size_t sn = (size_t)64u * 32u;
    float *sref = falloc(2u * sn);
    CHECK(bm_cpu_ultrasound_stolt_f32(rf, sref, &sp, NULL) == BM_OK);
    id<MTLBuffer> s_rf = sbuf(rf, sn * 4u, o4), s_im = sbuf(NULL, sn * 8u, o4);
    id<MTLBuffer> s_s = sbuf(NULL, sb, o4);

    wv_scene w;
    wv_scene_make(&w, 1u, 24u, 20u, 30u, 1u, 2u, 3.5f, 0.0f, 3u);
    const size_t wn = (size_t)24u * 20u;
    float *wref = falloc(wn), *wtr = falloc(60u);
    CHECK(bm_cpu_ultrasound_westervelt_f32(w.p0, NULL, w.src, w.sig, w.sens, wref, NULL,
                                           wtr, NULL, &w.p, NULL) == BM_OK);
    id<MTLBuffer> w_p = sbuf(w.p0, wn * 4u, o4), w_si = sbuf(w.src, 4u, o4);
    id<MTLBuffer> w_ss = sbuf(w.sig, 30u * 4u, o4), w_se = sbuf(w.sens, 8u, o4);
    id<MTLBuffer> w_o = sbuf(NULL, wn * 4u, o4), w_t = sbuf(NULL, 60u * 4u, o4);
    id<MTLBuffer> w_s = sbuf(NULL, sb, o4);

    const uint32_t npix = 1000u, ens = 10u;
    float *iq = doppler_scene(npix, ens, 1.0);
    bm_ultrasound_doppler_params op = bm_ultrasound_doppler_params_default(npix, ens);
    float *vref = falloc(npix);
    CHECK(bm_cpu_ultrasound_doppler_f32(iq, vref, NULL, NULL, NULL, &op, NULL) == BM_OK);
    id<MTLBuffer> o_iq = sbuf(iq, (size_t)npix * ens * 8u, o4);
    id<MTLBuffer> o_v = sbuf(NULL, npix * 4u, o4), o_s = sbuf(NULL, sb, o4);

    pat_scene q;
    pat_scene_make(&q, 1u, 32u, 512u, 24u, 0.0, 0.0, 1.0, 0);
    const size_t qn = (size_t)24u * 24u;
    float *qref = falloc(qn);
    CHECK(bm_cpu_ultrasound_pat_f32(q.sig, q.xy, NULL, qref, &q.p, NULL) == BM_OK);
    id<MTLBuffer> q_sg = sbuf(q.sig, (size_t)32u * 512u * 4u, o4);
    id<MTLBuffer> q_xy = sbuf(q.xy, 32u * 8u, o4), q_o = sbuf(NULL, qn * 4u, o4);
    id<MTLBuffer> q_s = sbuf(NULL, sb, o4);

    for (int rep = 0; rep < 8; rep++) {
        id<MTLCommandBuffer> cb = [g_q commandBuffer];
        void *cbp = (__bridge void *)cb;
        CHECK(bm_gpu_ultrasound_das_f32_encode(ctx, cbp, ub(d_iq, o4), ub(d_ex, o4),
                                               ub(d_im, o4), unone(), unone(),
                                               ub(d_s, o4), &d.p) == BM_OK);
        CHECK(bm_gpu_ultrasound_cpwc_f32_encode(ctx, cbp, ub(c_iq, o4), ub(c_an, o4),
                                                ub(c_ex, o4), ub(c_im, o4), unone(),
                                                ub(c_s, o4), &c.p) == BM_OK);
        CHECK(bm_gpu_ultrasound_stolt_f32_encode(ctx, cbp, ub(s_rf, o4), ub(s_im, o4),
                                                 ub(s_s, o4), &sp) == BM_OK);
        CHECK(bm_gpu_ultrasound_westervelt_f32_encode(
                  ctx, cbp, ub(w_p, o4), unone(), ub(w_si, o4), ub(w_ss, o4),
                  ub(w_se, o4), ub(w_o, o4), unone(), ub(w_t, o4), unone(), ub(w_s, o4),
                  &w.p) == BM_OK);
        CHECK(bm_gpu_ultrasound_doppler_f32_encode(ctx, cbp, ub(o_iq, o4), ub(o_v, o4),
                                                   unone(), unone(), unone(), ub(o_s, o4),
                                                   &op) == BM_OK);
        CHECK(bm_gpu_ultrasound_pat_f32_encode(ctx, cbp, ub(q_sg, o4), ub(q_xy, o4),
                                               unone(), ub(q_o, o4), ub(q_s, o4),
                                               &q.p) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }
    CHECK_LT(rel_l2(fptr(d_im, o4), dref, 2u * dn), 1.0e-5);
    CHECK_LT(rel_l2(fptr(c_im, o4), cref, 2u * cn), 1.0e-5);
    CHECK_LT(rel_l2(fptr(s_im, o4), sref, 2u * sn), 1.0e-5);
    CHECK_LT(rel_l2(fptr(w_o, o4), wref, wn), 1.0e-5);
    CHECK_LT(rel_l2(fptr(w_t, o4), wtr, 60u), 1.0e-5);
    CHECK_LT(rel_l2(fptr(o_v, o4), vref, npix), 1.0e-5);
    CHECK_LT(rel_l2(fptr(q_o, o4), qref, qn), 1.0e-5);
    id<MTLBuffer> outs[7] = {d_im, c_im, s_im, w_o, w_t, o_v, q_o};
    size_t lens[7] = {dn * 8u, cn * 8u, sn * 8u, wn * 4u, 240u, npix * 4u, qn * 4u};
    for (int i = 0; i < 7; i++) CHECK(canaries_ok(outs[i], o4, lens[i]));
    id<MTLBuffer> sums[6] = {d_s, c_s, s_s, w_s, o_s, q_s};
    const uint32_t items[6] = {24u, 16u, 1u, 1u, npix, 24u};
    for (int i = 0; i < 6; i++) {
        CHECK(canaries_ok(sums[i], o4, sb));
        CHECK(sum_word_f(sums[i], o4, 3u) == 0.0f);
        CHECK(sum_word_u(sums[i], o4, 4u) == items[i]);
        CHECK(sum_word_u(sums[i], o4, 11u) == 0u);
        CHECK(sum_word_f(sums[i], o4, 2u) > 0.0f);
        CHECK(sum_word_f(sums[i], o4, 10u) > 0.0f);
    }
    CHECK(sum_word_u(w_s, o4, 6u) == 30u);

    // Data errors reach the summary of an encoder that never waits.
    ((float *)((uint8_t *)o_iq.contents + o4))[5] = INFINITY;
    ((uint32_t *)((uint8_t *)w_si.contents + o4))[0] = 100000u;
    id<MTLCommandBuffer> cb = [g_q commandBuffer];
    CHECK(bm_gpu_ultrasound_doppler_f32_encode(ctx, (__bridge void *)cb, ub(o_iq, o4),
                                               ub(o_v, o4), unone(), unone(), unone(),
                                               ub(o_s, o4), &op) == BM_OK);
    CHECK(bm_gpu_ultrasound_westervelt_f32_encode(
              ctx, (__bridge void *)cb, ub(w_p, o4), unone(), ub(w_si, o4), ub(w_ss, o4),
              ub(w_se, o4), ub(w_o, o4), unone(), ub(w_t, o4), unone(), ub(w_s, o4),
              &w.p) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(sum_word_f(o_s, o4, 3u) == 1.0f);
    CHECK(sum_word_f(w_s, o4, 3u) == 2.0f);
    CHECK(bm_gpu_ultrasound_das_f32_encode(ctx, NULL, ub(d_iq, o4), ub(d_ex, o4),
                                           ub(d_im, o4), unone(), unone(), unone(),
                                           &d.p) == BM_ERR_ARG);
    CHECK(bm_gpu_ultrasound_das_f32_encode(ctx, (__bridge void *)[g_q commandBuffer],
                                           ub(d_iq, 2u), ub(d_ex, o4), ub(d_im, o4),
                                           unone(), unone(), unone(), &d.p) == BM_ERR_ARG);

    das_scene_free(&d);
    cpwc_scene_free(&c);
    wv_scene_free(&w);
    pat_scene_free(&q);
    free(dref);
    free(cref);
    free(rf);
    free(sref);
    free(wref);
    free(wtr);
    free(iq);
    free(vref);
    free(qref);
    bm_gpu_ultrasound_free(ctx);
}

// 66 calls through the calibration (warm-up, probes, the 64-call window),
// a fixed split, and a misaligned output that must stay on the GPU.
static void test_hw_hetero_calibration(void)
{
    printf("  [hw] 66-call HETERO calibration, fixed split, unaligned fallback\n");
    bm_gpu_ultrasound *het = mk_ctx(BM_ULTRASOUND_HETERO);
    das_scene s;
    das_scene_make(&s, 1u, 64u, 512u, 96u, 64u, 4u, 1);
    const size_t np = (size_t)96u * 64u;
    float *ref = falloc(2u * np);
    CHECK(bm_cpu_ultrasound_das_f32(s.iq, s.ex, ref, NULL, NULL, &s.p, NULL) == BM_OK);
    id<MTLBuffer> biq = sbuf(s.iq, (size_t)64u * 512u * 8u, 0u);
    id<MTLBuffer> bex = sbuf(s.ex, 64u * 4u, 0u);
    id<MTLBuffer> bi = sbuf(NULL, np * 8u, 0u);
    int ok = 1;
    for (int call = 0; call < 66; call++) {
        memset(bi.contents, 0, np * 8u);
        bm_status st = bm_gpu_ultrasound_das_f32(het, ub(biq, 0), ub(bex, 0), ub(bi, 0),
                                                 unone(), unone(), &s.p, NULL);
        if (st != BM_OK || !(rel_l2(fptr(bi, 0), ref, 2u * np) < 1.0e-5)) ok = 0;
    }
    CHECK(ok);
    CHECK(bm_gpu_ultrasound_set_split(het, 0.37f) == BM_OK);
    bm_ultrasound_info info;
    CHECK(bm_gpu_ultrasound_das_f32(het, ub(biq, 0), ub(bex, 0), ub(bi, 0), unone(),
                                    unone(), &s.p, &info) == BM_OK);
    CHECK(info.gpu_items > 0u && info.cpu_items > 0u);
    CHECK(info.gpu_items + info.cpu_items == 96u);
    CHECK_LT(rel_l2(fptr(bi, 0), ref, 2u * np), 1.0e-5);
    id<MTLBuffer> bu = sbuf(NULL, np * 8u, 4u);
    CHECK(bm_gpu_ultrasound_das_f32(het, ub(biq, 0), ub(bex, 0), ub(bu, 4u), unone(),
                                    unone(), &s.p, &info) == BM_OK);
    CHECK(info.cpu_items == 0u);
    CHECK_LT(rel_l2(fptr(bu, 4u), ref, 2u * np), 1.0e-5);
    CHECK(canaries_ok(bu, 4u, np * 8u));
    CHECK(bm_gpu_ultrasound_set_split(het, 0.0f) == BM_OK);
    das_scene_free(&s);
    free(ref);
    bm_gpu_ultrasound_free(het);
}

typedef struct conc_arg {
    bm_gpu_ultrasound *ctx;
    const float *ref;
    const bm_ultrasound_doppler_params *p;
    id<MTLBuffer> iq;
    int ok;
} conc_arg;

static void *conc_worker(void *v)
{
    conc_arg *a = (conc_arg *)v;
    @autoreleasepool {
        id<MTLBuffer> out = sbuf(NULL, a->p->n_pix * 4u, 0u);
        a->ok = 1;
        for (int i = 0; i < 12; i++) {
            bm_status st = bm_gpu_ultrasound_doppler_f32(a->ctx, ub(a->iq, 0), ub(out, 0),
                                                         unone(), unone(), unone(), a->p,
                                                         NULL);
            if (st != BM_OK || !(rel_l2(fptr(out, 0), a->ref, a->p->n_pix) < 1.0e-5)) {
                a->ok = 0;
            }
        }
    }
    return NULL;
}

static void test_hw_concurrency(void)
{
    printf("  [hw] four threads sharing one HETERO context\n");
    bm_gpu_ultrasound *het = mk_ctx(BM_ULTRASOUND_HETERO);
    const uint32_t npix = 65536u, ens = 16u;
    float *iq = doppler_scene(npix, ens, 1.0);
    bm_ultrasound_doppler_params p = bm_ultrasound_doppler_params_default(npix, ens);
    float *ref = falloc(npix);
    CHECK(bm_cpu_ultrasound_doppler_f32(iq, ref, NULL, NULL, NULL, &p, NULL) == BM_OK);
    id<MTLBuffer> biq = sbuf(iq, (size_t)npix * ens * 8u, 0u);
    pthread_t th[4];
    conc_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].ctx = het;
        args[i].ref = ref;
        args[i].p = &p;
        args[i].iq = biq;
        args[i].ok = 0;
        CHECK(pthread_create(&th[i], NULL, conc_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok);
    }
    free(iq);
    free(ref);
    bm_gpu_ultrasound_free(het);
}

static void test_hw_audit_hardening(void)
{
    printf("  [hw] audit hardening: GPU & HETERO parity on edge NaN/Inf, overflows, beta=0, PAT subnormal\n");
    bm_gpu_ultrasound *gpu = mk_ctx(BM_ULTRASOUND_GPU);
    bm_gpu_ultrasound *het = mk_ctx(BM_ULTRASOUND_HETERO);
    // 1. DAS
    {
        bm_ultrasound_das_params p = bm_ultrasound_das_params_default(1u, 1u, 128u, 1u, 1u);
        p.f_number = 1.0f;
        p.apod = BM_ULTRASOUND_APOD_HANN;
        p.z0 = 2.0e-3f;
        p.x0 = 0.0f;
        float iq[256] = {0.0f}, ex[1] = {INFINITY};
        id<MTLBuffer> biq = sbuf(iq, sizeof iq, 0u), bex = sbuf(ex, sizeof ex, 0u);
        id<MTLBuffer> bim = sbuf(NULL, 8u, 0u), bbm = sbuf(NULL, 4u, 0u);
        CHECK(bm_gpu_ultrasound_das_f32(gpu, ub(biq, 0), ub(bex, 0), ub(bim, 0), unone(), unone(), &p, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_ultrasound_das_f32(het, ub(biq, 0), ub(bex, 0), ub(bim, 0), unone(), unone(), &p, NULL) == BM_ERR_NONFINITE);
        ((float *)bex.contents)[0] = 1.0e-3f;
        for (uint32_t i = 0u; i < 256u; i++) ((float *)biq.contents)[i] = NAN;
        CHECK(bm_gpu_ultrasound_das_f32(gpu, ub(biq, 0), ub(bex, 0), ub(bim, 0), unone(), unone(), &p, NULL) == BM_ERR_NONFINITE);
        ((float *)bex.contents)[0] = 0.0f;
        for (uint32_t i = 0u; i < 128u; i++) {
            ((float *)biq.contents)[2u * i] = 1.0e20f;
            ((float *)biq.contents)[2u * i + 1u] = 0.0f;
        }
        p.ref_level = 1.0e-25f;
        CHECK(bm_gpu_ultrasound_das_f32(gpu, ub(biq, 0), ub(bex, 0), ub(bim, 0), unone(), ub(bbm, 0), &p, NULL) == BM_ERR_NONFINITE);
    }
    // 2. CPWC + MVDR
    {
        bm_ultrasound_cpwc_params p = bm_ultrasound_cpwc_params_default(1u, 1u, 1u, 128u, 1u, 1u);
        p.f_number = 1.0f;
        p.apod = BM_ULTRASOUND_APOD_HANN;
        p.z0 = 2.0e-3f;
        p.x0 = 0.0f;
        float iq[256] = {0.0f}, ang[1] = {0.0f}, ex[1] = {INFINITY};
        id<MTLBuffer> biq = sbuf(iq, sizeof iq, 0u), ban = sbuf(ang, sizeof ang, 0u);
        id<MTLBuffer> bex = sbuf(ex, sizeof ex, 0u), bim = sbuf(NULL, 8u, 0u);
        CHECK(bm_gpu_ultrasound_cpwc_f32(gpu, ub(biq, 0), ub(ban, 0), ub(bex, 0), ub(bim, 0), unone(), &p, NULL) == BM_ERR_NONFINITE);
        ((float *)bex.contents)[0] = 1.0e-3f;
        for (uint32_t i = 0u; i < 256u; i++) ((float *)biq.contents)[i] = NAN;
        CHECK(bm_gpu_ultrasound_cpwc_f32(gpu, ub(biq, 0), ub(ban, 0), ub(bex, 0), ub(bim, 0), unone(), &p, NULL) == BM_ERR_NONFINITE);

        bm_ultrasound_cpwc_params mp = bm_ultrasound_cpwc_params_default(1u, 1u, 4u, 64u, 1u, 1u);
        mp.beamformer = BM_ULTRASOUND_BF_MVDR;
        mp.mvdr_sub = 2u;
        mp.z0 = 2.0e-3f;
        mp.x0 = 0.0f;
        mp.f_demod = 0.0f;
        float miq[4u * 64u * 2u], mex[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        for (uint32_t i = 0u; i < 4u * 64u; i++) {
            miq[2u * i] = 1.0e22f;
            miq[2u * i + 1u] = 0.0f;
        }
        id<MTLBuffer> bmiq = sbuf(miq, sizeof miq, 0u), bmex = sbuf(mex, sizeof mex, 0u);
        CHECK(bm_gpu_ultrasound_cpwc_f32(gpu, ub(bmiq, 0), ub(ban, 0), ub(bmex, 0), ub(bim, 0), unone(), &mp, NULL) == BM_ERR_NONFINITE);
    }
    // 3. Stolt NaN input wiped by dispersion remap
    {
        bm_ultrasound_stolt_params sp = bm_ultrasound_stolt_params_default(1u, 16u, 16u);
        sp.dx = 1.0e-7f;
        float rf[256] = {0.0f};
        rf[17] = NAN;
        id<MTLBuffer> brf = sbuf(rf, sizeof rf, 0u), bim = sbuf(NULL, 512u * 4u, 0u);
        CHECK(bm_gpu_ultrasound_stolt_f32(gpu, ub(brf, 0), ub(bim, 0), &sp, NULL) == BM_ERR_NONFINITE);
    }
    // 4. Westervelt beta == 0 v*v overflow stays BM_OK; diag ratio overflow returns BM_ERR_NONFINITE
    {
        bm_ultrasound_westervelt_params wp = bm_ultrasound_westervelt_params_default(1u, 16u, 16u, 1u);
        wp.beta = 0.0f;
        float p0[256] = {0.0f}, pprev[256] = {0.0f};
        p0[8u * 16u + 8u] = 1.0e14f;
        id<MTLBuffer> bp0 = sbuf(p0, sizeof p0, 0u), bpp = sbuf(pprev, sizeof pprev, 0u);
        id<MTLBuffer> bpo = sbuf(NULL, sizeof p0, 0u), bppo = sbuf(NULL, sizeof p0, 0u);
        CHECK(bm_gpu_ultrasound_westervelt_f32(gpu, ub(bp0, 0), ub(bpp, 0), unone(), unone(), unone(),
                                               ub(bpo, 0), ub(bppo, 0), unone(), unone(), &wp, NULL) == BM_OK);
        float p1[256] = {0.0f}, p1p[256] = {0.0f}, ss[1] = {1.0e24f};
        uint32_t si[1] = {8u * 16u + 8u};
        p1[8u * 16u + 8u] = 1.0e-18f;
        p1p[8u * 16u + 8u] = 1.0e-18f;
        wp.n_src = 1u;
        id<MTLBuffer> bp1 = sbuf(p1, sizeof p1, 0u), bp1p = sbuf(p1p, sizeof p1p, 0u);
        id<MTLBuffer> bsi = sbuf(si, sizeof si, 0u), bss = sbuf(ss, sizeof ss, 0u);
        id<MTLBuffer> bdg = sbuf(NULL, 16u, 0u);
        CHECK(bm_gpu_ultrasound_westervelt_f32(gpu, ub(bp1, 0), ub(bp1p, 0), ub(bsi, 0), ub(bss, 0), unone(),
                                               ub(bpo, 0), unone(), unone(), ub(bdg, 0), &wp, NULL) == BM_ERR_NONFINITE);
    }
    // 5. Doppler power overflow
    {
        bm_ultrasound_doppler_params dp = bm_ultrasound_doppler_params_default(1u, 4u);
        dp.wall = BM_ULTRASOUND_WALL_NONE;
        dp.ref_power = 1.0e-25f;
        float iq[8] = {1.0e10f, 0.0f, 1.0e10f, 0.0f, 1.0e10f, 0.0f, 1.0e10f, 0.0f};
        id<MTLBuffer> biq = sbuf(iq, sizeof iq, 0u), bv = sbuf(NULL, 4u, 0u), bpw = sbuf(NULL, 4u, 0u);
        CHECK(bm_gpu_ultrasound_doppler_f32(gpu, ub(biq, 0), ub(bv, 0), unone(), ub(bpw, 0), unone(), &dp, NULL) == BM_ERR_NONFINITE);
    }
    // 6. PAT subnormal weight sum + delay overflow in BP and FWD
    {
        bm_ultrasound_pat_params pp = bm_ultrasound_pat_params_default(1u, 2u, 8u, 2u, 2u);
        float sig[16] = {0.0f}, xy[4] = {0.0f, 0.0f, 1.0f, 0.0f}, subwt[2] = {1.0e-40f, 1.0e-40f};
        id<MTLBuffer> bsig = sbuf(sig, sizeof sig, 0u), bxy = sbuf(xy, sizeof xy, 0u);
        id<MTLBuffer> bwt = sbuf(subwt, sizeof subwt, 0u), bim = sbuf(NULL, 16u, 0u);
        CHECK(bm_gpu_ultrasound_pat_f32(gpu, ub(bsig, 0), ub(bxy, 0), ub(bwt, 0), ub(bim, 0), &pp, NULL) == BM_ERR_RANGE);
        CHECK(bm_gpu_ultrasound_pat_f32(het, ub(bsig, 0), ub(bxy, 0), ub(bwt, 0), ub(bim, 0), &pp, NULL) == BM_ERR_RANGE);
        ((float *)bxy.contents)[0] = 1.0e20f;
        CHECK(bm_gpu_ultrasound_pat_f32(gpu, ub(bsig, 0), ub(bxy, 0), unone(), ub(bim, 0), &pp, NULL) == BM_ERR_NONFINITE);
        pp.mode = BM_ULTRASOUND_PAT_FORWARD;
        CHECK(bm_gpu_ultrasound_pat_f32(gpu, ub(bim, 0), ub(bxy, 0), unone(), ub(bsig, 0), &pp, NULL) == BM_ERR_NONFINITE);
    }
    // 7. Encode > 8 ops in one unretained command buffer (tests pool_release in-flight retention)
    {
        bm_ultrasound_doppler_params dp = bm_ultrasound_doppler_params_default(16u, 8u);
        float *iq = doppler_scene(16u, 8u, 1.0);
        float ref[16] = {0.0f};
        CHECK(bm_cpu_ultrasound_doppler_f32(iq, ref, NULL, NULL, NULL, &dp, NULL) == BM_OK);
        id<MTLBuffer> biq = sbuf(iq, 16u * 8u * 8u, 0u);
        id<MTLBuffer> outs[10];
        id<MTLCommandBuffer> cb = [g_q commandBufferWithUnretainedReferences];
        for (int i = 0; i < 10; i++) {
            outs[i] = sbuf(NULL, 16u * 4u, 0u);
            CHECK(bm_gpu_ultrasound_doppler_f32_encode(gpu, (__bridge void *)cb, ub(biq, 0),
                                                       ub(outs[i], 0), unone(), unone(), unone(),
                                                       unone(), &dp) == BM_OK);
        }
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
        for (int i = 0; i < 10; i++) CHECK_LT(rel_l2(fptr(outs[i], 0), ref, 16u), 1.0e-5);
        free(iq);
    }
    bm_gpu_ultrasound_free(gpu);
    bm_gpu_ultrasound_free(het);
}

static void run_hw_tests(void)
{
    g_dev = MTLCreateSystemDefaultDevice();
    if (g_dev == nil) {
        printf("  no Metal device\n");
        CHECK(0);
        return;
    }
    g_q = [g_dev newCommandQueue];
    CHECK(g_q != nil);
    test_hw_parity();
    test_hw_private_and_status();
    test_hw_encode_chain();
    test_hw_hetero_calibration();
    test_hw_concurrency();
    test_hw_audit_hardening();
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int run_hw = argc >= 2 && strcmp(argv[1], "hw") == 0;
        if (!run_hw) {
            printf("test_ultrasound (cpu)\n");
            test_cpu_validation();
            test_cpu_das();
            test_cpu_cpwc();
            test_cpu_stolt();
            test_cpu_westervelt();
            test_cpu_doppler();
            test_cpu_pat();
            test_cpu_audit_hardening();
        } else {
            printf("test_ultrasound (hw)\n");
            run_hw_tests();
        }
        int f = atomic_load(&g_failures);
        int c = atomic_load(&g_checks);
        printf("test_ultrasound(%s): %d checks, %d failures: %s\n",
               run_hw ? "hw" : "cpu", c, f, f == 0 ? "PASS" : "FAIL");
        return f == 0 ? 0 : 1;
    }
}
