// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/sme.h>
#include <baremetal/ssm.h>

static _Atomic int g_fails = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            atomic_fetch_add(&g_fails, 1);                                     \
        }                                                                      \
    } while (0)

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline uint16_t f32_to_f16(float v)
{
    __fp16 h = (__fp16)v;
    uint16_t b = 0u;
    memcpy(&b, &h, sizeof b);
    return b;
}

static inline float f16_to_f32(uint16_t b)
{
    __fp16 h;
    memcpy(&h, &b, sizeof h);
    return (float)h;
}

static inline double load_elem_f64(const void *p, size_t i, bm_ssm_dtype dt)
{
    return dt == BM_SSM_F16 ? (double)f16_to_f32(((const uint16_t *)p)[i])
                            : (double)((const float *)p)[i];
}

static inline void store_elem_f32(void *p, size_t i, float v, bm_ssm_dtype dt)
{
    if (dt == BM_SSM_F16) {
        ((uint16_t *)p)[i] = f32_to_f16(v);
    } else {
        ((float *)p)[i] = v;
    }
}

static void fill_rand(void *dst, size_t n, bm_ssm_dtype dt, uint64_t *rng,
                      float scale)
{
    for (size_t i = 0u; i < n; i++) {
        int v = (int)(splitmix64(rng) >> 54) - 512;
        store_elem_f32(dst, i, ((float)v / 512.0f) * scale, dt);
    }
}

static void fill_rand_f32(float *dst, size_t n, uint64_t *rng, float lo,
                          float hi)
{
    for (size_t i = 0u; i < n; i++) {
        double u = (double)(splitmix64(rng) >> 11) * (1.0 / 9007199254740992.0);
        dst[i] = (float)(lo + u * (hi - lo));
    }
}

// ---------------------------------------------------------------------------
// Independent 100%-Element Pure-Double Sequential Recurrence Reference
// ---------------------------------------------------------------------------

static double ref_dt_proc(double dtv, double bias, uint32_t flags, float dmin,
                          float dmax)
{
    double v = dtv + bias;
    if ((flags & BM_SSM_DT_SOFTPLUS) != 0u) {
        v = (v > 20.0) ? v : log1p(exp(v));
    }
    if (dmax > dmin) {
        if (v < (double)dmin) v = (double)dmin;
        if (v > (double)dmax) v = (double)dmax;
    }
    return v;
}

static double ref_silu(double z)
{
    double e = exp(-fabs(z));
    return z >= 0.0 ? (z / (1.0 + e)) : ((z * e) / (1.0 + e));
}

static void ref_ssd_double(const bm_ssm_ssd_desc *desc, const void *x,
                           const float *dt, const float *a, const void *b,
                           const void *c, const float *d, const float *dt_bias,
                           const void *z, const float *state_in, double *y_ref,
                           double *y_abs, double *st_ref, double *st_abs)
{
    const uint32_t B = desc->batch, L = desc->seq_len, H = desc->nheads;
    const uint32_t P = desc->headdim, N = desc->dstate, G = desc->ngroups;
    const uint32_t Hg = H / G;
    const bm_ssm_dtype dtype = desc->dtype;

    double *H_cur = calloc((size_t)P * N, sizeof(double));
    double *H_ab = calloc((size_t)P * N, sizeof(double));

    for (uint32_t bi = 0u; bi < B; bi++) {
        for (uint32_t hi = 0u; hi < H; hi++) {
            const uint32_t gi = hi / Hg;
            const double ah = (double)a[hi];
            const double dh = d != NULL ? (double)d[hi] : 0.0;
            const double bhb = dt_bias != NULL ? (double)dt_bias[hi] : 0.0;
            const size_t bh = (size_t)bi * H + hi;
            for (size_t u = 0u; u < (size_t)P * N; u++) {
                double sv =
                    state_in != NULL ? (double)state_in[bh * P * N + u] : 0.0;
                H_cur[u] = sv;
                H_ab[u] = fabs(sv);
            }
            for (uint32_t t = 0u; t < L; t++) {
                const double delta = ref_dt_proc(
                    (double)dt[((size_t)bi * L + t) * H + hi], bhb, desc->flags,
                    desc->dt_min, desc->dt_max);
                const double dec = exp(delta * ah);
                const size_t bc_off = (((size_t)bi * L + t) * G + gi) * N;
                const size_t xy_off = (((size_t)bi * L + t) * H + hi) * P;
                for (uint32_t p = 0u; p < P; p++) {
                    const double xp = load_elem_f64(x, xy_off + p, dtype);
                    const double dxp = delta * xp;
                    double acc = 0.0, ab = 0.0;
                    for (uint32_t n = 0u; n < N; n++) {
                        const double bv = load_elem_f64(b, bc_off + n, dtype);
                        const double cv = load_elem_f64(c, bc_off + n, dtype);
                        const size_t idx = (size_t)p * N + n;
                        const double hn = dec * H_cur[idx] + dxp * bv;
                        const double ha = dec * H_ab[idx] + fabs(dxp * bv);
                        H_cur[idx] = hn;
                        H_ab[idx] = ha;
                        acc += cv * hn;
                        ab += fabs(cv) * ha;
                    }
                    if (d != NULL) {
                        acc += dh * xp;
                        ab += fabs(dh * xp);
                    }
                    if (z != NULL) {
                        const double gval =
                            ref_silu(load_elem_f64(z, xy_off + p, dtype));
                        acc *= gval;
                        ab *= fabs(gval);
                    }
                    y_ref[xy_off + p] = acc;
                    y_abs[xy_off + p] = ab;
                }
            }
            if (st_ref != NULL) {
                memcpy(st_ref + bh * P * N, H_cur,
                       (size_t)P * N * sizeof(double));
                memcpy(st_abs + bh * P * N, H_ab,
                       (size_t)P * N * sizeof(double));
            }
        }
    }
    free(H_cur);
    free(H_ab);
}

static int check_ssd_parity(const char *tag, const bm_ssm_ssd_desc *desc,
                            const void *y_got, const float *st_got,
                            const double *y_ref, const double *y_abs,
                            const double *st_ref, const double *st_abs)
{
    const double u_acc = ldexp(1.0, -24);
    const double u_out =
        desc->dtype == BM_SSM_F16 ? ldexp(1.0, -11) : ldexp(1.0, -24);
    const double k_y = (double)(desc->dstate + desc->seq_len + 16u);
    const double k_s = (double)(desc->seq_len + 16u);

    const size_t y_n = (size_t)desc->batch * desc->seq_len * desc->nheads *
                       desc->headdim;
    size_t bad_y = 0u;
    double max_ey = 0.0, max_ry = 0.0;
    for (size_t i = 0u; i < y_n; i++) {
        double g = load_elem_f64(y_got, i, desc->dtype);
        double tol = 8.0 * k_y * u_acc * y_abs[i] +
                     2.0 * u_out * fabs(y_ref[i]) + 1e-6;
        double err = fabs(g - y_ref[i]);
        if (!isfinite(g) || err > tol) {
            bad_y++;
        }
        if (isfinite(err) && err > max_ey) max_ey = err;
        double r = tol > 0.0 ? err / tol : 0.0;
        if (isfinite(r) && r > max_ry) max_ry = r;
    }

    size_t bad_s = 0u;
    double max_es = 0.0, max_rs = 0.0;
    if (st_got != NULL && st_ref != NULL) {
        const size_t s_n =
            (size_t)desc->batch * desc->nheads * desc->headdim * desc->dstate;
        for (size_t i = 0u; i < s_n; i++) {
            double g = (double)st_got[i];
            double tol = 8.0 * k_s * u_acc * st_abs[i] +
                         2.0 * u_acc * fabs(st_ref[i]) + 1e-6;
            double err = fabs(g - st_ref[i]);
            if (!isfinite(g) || err > tol) {
                bad_s++;
            }
            if (isfinite(err) && err > max_es) max_es = err;
            double r = tol > 0.0 ? err / tol : 0.0;
            if (isfinite(r) && r > max_rs) max_rs = r;
        }
    }

    if (bad_y != 0u || bad_s != 0u) {
        fprintf(stderr,
                "FAIL [%s]: bad_y=%zu/%zu (max=%.2e rat=%.2f) bad_s=%zu "
                "(max=%.2e rat=%.2f)\n",
                tag, bad_y, y_n, max_ey, max_ry, bad_s, max_es, max_rs);
        atomic_fetch_add(&g_fails, 1);
        return 0;
    }
    return 1;
}

static void ref_conv1d_double(const bm_ssm_conv1d_desc *desc, const void *x,
                              const void *w, const void *bias,
                              const void *st_in, double *y_ref, double *y_abs,
                              double *so_ref)
{
    const uint32_t B = desc->batch, L = desc->seq_len, C = desc->channels;
    const uint32_t W = desc->d_conv, Wm1 = W - 1u;
    const bm_ssm_dtype dt = desc->dtype;
    const int do_silu = (desc->flags & BM_SSM_CONV_SILU) != 0u;

    for (uint32_t bi = 0u; bi < B; bi++) {
        for (uint32_t ch = 0u; ch < C; ch++) {
            const double bv = bias != NULL ? load_elem_f64(bias, ch, dt) : 0.0;
            const size_t sb = ((size_t)bi * C + ch) * Wm1;
            const size_t xb = (size_t)bi * L * C + ch;
            for (uint32_t t = 0u; t < L; t++) {
                double acc = bv, ab = fabs(bv);
                for (uint32_t k = 0u; k < W; k++) {
                    int s = (int)t - (int)Wm1 + (int)k;
                    double uv = 0.0;
                    if (s >= 0) {
                        uv = load_elem_f64(x, xb + (size_t)s * C, dt);
                    } else if (st_in != NULL) {
                        uv = load_elem_f64(st_in, sb + (size_t)(s + (int)Wm1),
                                           dt);
                    }
                    double wv = load_elem_f64(w, (size_t)ch * W + k, dt);
                    acc += wv * uv;
                    ab += fabs(wv * uv);
                }
                if (do_silu) {
                    acc = ref_silu(acc);
                    ab = fabs(acc) + ab * 1.1;
                }
                y_ref[xb + (size_t)t * C] = acc;
                y_abs[xb + (size_t)t * C] = ab;
            }
            if (so_ref != NULL) {
                for (uint32_t r = 0u; r < Wm1; r++) {
                    int s = (int)L - (int)Wm1 + (int)r;
                    double sv = 0.0;
                    if (s >= 0) {
                        sv = load_elem_f64(x, xb + (size_t)s * C, dt);
                    } else if (st_in != NULL) {
                        sv = load_elem_f64(st_in, sb + (size_t)(s + (int)Wm1),
                                           dt);
                    }
                    so_ref[sb + r] = sv;
                }
            }
        }
    }
}

static int check_conv1d_parity(const char *tag, const bm_ssm_conv1d_desc *desc,
                               const void *y_got, const void *so_got,
                               const double *y_ref, const double *y_abs,
                               const double *so_ref)
{
    const double u_acc = ldexp(1.0, -24);
    const double u_out =
        desc->dtype == BM_SSM_F16 ? ldexp(1.0, -11) : ldexp(1.0, -24);
    const size_t y_n = (size_t)desc->batch * desc->seq_len * desc->channels;
    size_t bad_y = 0u, bad_s = 0u;
    double max_e = 0.0;
    for (size_t i = 0u; i < y_n; i++) {
        double g = load_elem_f64(y_got, i, desc->dtype);
        double tol = 16.0 * (double)(desc->d_conv + 4u) * u_acc * y_abs[i] +
                     2.0 * u_out * fabs(y_ref[i]) + 1e-6;
        double err = fabs(g - y_ref[i]);
        if (!isfinite(g) || err > tol) bad_y++;
        if (isfinite(err) && err > max_e) max_e = err;
    }
    if (so_got != NULL && so_ref != NULL) {
        const size_t s_n =
            (size_t)desc->batch * desc->channels * (desc->d_conv - 1u);
        for (size_t i = 0u; i < s_n; i++) {
            double g = load_elem_f64(so_got, i, desc->dtype);
            if (!isfinite(g) || fabs(g - so_ref[i]) > 1e-6) bad_s++;
        }
    }
    if (bad_y != 0u || bad_s != 0u) {
        fprintf(stderr, "FAIL [%s]: conv1d bad_y=%zu/%zu bad_s=%zu max=%.2e\n",
                tag, bad_y, y_n, bad_s, max_e);
        atomic_fetch_add(&g_fails, 1);
        return 0;
    }
    return 1;
}

// ---------------------------------------------------------------------------
// 1. CPU Validation, Aliasing, Parity, State-Chaining, Adversarial, & Stress
// ---------------------------------------------------------------------------

static void test_cpu_validation(void)
{
    CHECK(bm_ssm_ssd_desc_check(NULL) == BM_ERR_ARG, "ssd desc NULL");
    CHECK(bm_ssm_conv1d_desc_check(NULL) == BM_ERR_ARG, "conv1d desc NULL");

    bm_ssm_ssd_desc d = {
        .dtype = BM_SSM_F32, .batch = 1, .seq_len = 4, .nheads = 4,
        .headdim = 16, .dstate = 16, .ngroups = 2, .chunk_size = 0,
        .flags = 0, .dt_min = 0.0f, .dt_max = 0.0f
    };
    CHECK(bm_ssm_ssd_desc_check(&d) == BM_OK, "valid ssd desc");

    bm_ssm_ssd_desc bad = d; bad.dtype = (bm_ssm_dtype)9;
    CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "bad dtype");
    bad = d; bad.batch = 0; CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "B=0");
    bad = d; bad.seq_len = 0; CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "L=0");
    bad = d; bad.nheads = 0; CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "H=0");
    bad = d; bad.headdim = 0; CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "P=0");
    bad = d; bad.headdim = 257; CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "P>256");
    bad = d; bad.dstate = 0; CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "N=0");
    bad = d; bad.dstate = 257; CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "N>256");
    bad = d; bad.ngroups = 0; CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "G=0");
    bad = d; bad.ngroups = 3; CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "H%G!=0");
    bad = d; bad.chunk_size = 257; CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "Q>256");
    bad = d; bad.flags = BM_SSM_CONV_SILU; CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "bad ssd flags");
    bad = d; bad.dt_min = 1.0f; bad.dt_max = 0.5f; CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "dt_max<dt_min");
    bad = d; bad.dt_min = NAN; CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_ARG, "dt_min NaN");
    bad = d; bad.batch = 0xFFFFFFFFu; bad.seq_len = 0xFFFFFFFFu; bad.nheads = 16u;
    CHECK(bm_ssm_ssd_desc_check(&bad) == BM_ERR_RANGE, "size_t overflow");

    bm_ssm_conv1d_desc cd = {
        .dtype = BM_SSM_F16, .batch = 1, .seq_len = 4, .channels = 8,
        .d_conv = 4, .flags = BM_SSM_CONV_SILU
    };
    CHECK(bm_ssm_conv1d_desc_check(&cd) == BM_OK, "valid conv1d desc");
    bm_ssm_conv1d_desc cbad = cd; cbad.d_conv = 1; CHECK(bm_ssm_conv1d_desc_check(&cbad) == BM_ERR_ARG, "W<2");
    cbad = cd; cbad.d_conv = 9; CHECK(bm_ssm_conv1d_desc_check(&cbad) == BM_ERR_ARG, "W>8");
    cbad = cd; cbad.flags = BM_SSM_DT_SOFTPLUS; CHECK(bm_ssm_conv1d_desc_check(&cbad) == BM_ERR_ARG, "bad conv flags");
    cbad = cd; cbad.channels = 0; CHECK(bm_ssm_conv1d_desc_check(&cbad) == BM_ERR_ARG, "C=0");
    cbad = cd; cbad.batch = 0xFFFFFFFFu; cbad.seq_len = 0xFFFFFFFFu; cbad.channels = 16u;
    CHECK(bm_ssm_conv1d_desc_check(&cbad) == BM_ERR_RANGE, "conv overflow");

    float buf[2048] = {0};
    CHECK(bm_cpu_ssm_ssd(&d, buf, buf, buf, buf, buf, NULL, NULL, NULL, NULL,
                         buf, NULL, 0u) == BM_ERR_ARG, "y aliases x");
    CHECK(bm_cpu_ssm_ssd(&d, buf, buf + 300, buf + 400, buf + 410, buf + 600,
                         NULL, NULL, NULL, buf + 800, buf + 1000, buf + 801,
                         0u) == BM_ERR_ARG, "partial state overlap");
    CHECK(bm_cpu_ssm_ssd(&d, buf, buf + 300, buf + 400, buf + 410, buf + 600,
                         NULL, NULL, NULL, buf + 800, buf + 1000, buf + 800,
                         BM_SME_MAX_THREADS + 1u) == BM_ERR_RANGE, "threads > max");
    CHECK(bm_cpu_ssm_step(&d, buf, buf + 300, buf + 400, buf + 410, buf + 600,
                          NULL, NULL, NULL, NULL, buf + 1000, NULL, 0u) ==
              BM_ERR_ARG, "step rejects L!=1");
    CHECK(bm_cpu_ssm_conv1d_step(&cd, buf, buf + 100, NULL, NULL, buf + 200,
                                 NULL, 0u) == BM_ERR_ARG, "conv1d_step rejects L!=1");
}

static void run_cpu_ssd_case(const char *tag, bm_ssm_dtype dt, uint32_t B,
                             uint32_t L, uint32_t H, uint32_t P, uint32_t N,
                             uint32_t G, uint32_t Q, uint32_t flags,
                             int use_d, int use_bias, int use_clamp, int use_z,
                             int use_si, int inplace_state, uint64_t seed)
{
    bm_ssm_ssd_desc desc = {
        .dtype = dt, .batch = B, .seq_len = L, .nheads = H, .headdim = P,
        .dstate = N, .ngroups = G, .chunk_size = Q, .flags = flags,
        .dt_min = use_clamp ? 0.005f : 0.0f,
        .dt_max = use_clamp ? 0.15f : 0.0f,
    };
    const size_t eb = dt == BM_SSM_F16 ? 2u : 4u;
    const size_t xy_n = (size_t)B * L * H * P;
    const size_t dt_n = (size_t)B * L * H;
    const size_t bc_n = (size_t)B * L * G * N;
    const size_t st_n = (size_t)B * H * P * N;

    void *x = malloc(xy_n * eb), *z = use_z ? malloc(xy_n * eb) : NULL;
    void *y = calloc(xy_n, eb);
    float *dtp = malloc(dt_n * 4u), *a = malloc(H * 4u);
    void *b = malloc(bc_n * eb), *c = malloc(bc_n * eb);
    float *d = use_d ? malloc(H * 4u) : NULL;
    float *bias = use_bias ? malloc(H * 4u) : NULL;
    float *si = use_si ? malloc(st_n * 4u) : NULL;
    float *so = inplace_state ? si : malloc(st_n * 4u);
    float *si_copy = use_si ? malloc(st_n * 4u) : NULL;
    double *y_ref = malloc(xy_n * 8u), *y_abs = malloc(xy_n * 8u);
    double *s_ref = malloc(st_n * 8u), *s_abs = malloc(st_n * 8u);

    uint64_t rng = seed;
    fill_rand(x, xy_n, dt, &rng, 0.8f);
    if (z) fill_rand(z, xy_n, dt, &rng, 1.5f);
    fill_rand_f32(dtp, dt_n, &rng, (flags & BM_SSM_DT_SOFTPLUS) ? -3.0f : 0.01f,
                  (flags & BM_SSM_DT_SOFTPLUS) ? 1.5f : 0.1f);
    fill_rand_f32(a, H, &rng, -2.0f, -0.2f);
    fill_rand(b, bc_n, dt, &rng, 0.5f);
    fill_rand(c, bc_n, dt, &rng, 0.5f);
    if (d) fill_rand_f32(d, H, &rng, -1.0f, 1.0f);
    if (bias) fill_rand_f32(bias, H, &rng, -1.0f, 0.5f);
    if (si) {
        fill_rand_f32(si, st_n, &rng, -0.5f, 0.5f);
        memcpy(si_copy, si, st_n * 4u);
    }

    ref_ssd_double(&desc, x, dtp, a, b, c, d, bias, z, si_copy, y_ref, y_abs,
                   s_ref, s_abs);
    bm_status st = bm_cpu_ssm_ssd(&desc, x, dtp, a, b, c, d, bias, z, si, y, so,
                                  0u);
    CHECK(st == BM_OK, tag);
    if (st == BM_OK) {
        check_ssd_parity(tag, &desc, y, so, y_ref, y_abs, s_ref, s_abs);
    }

    free(x); free(z); free(y); free(dtp); free(a); free(b); free(c);
    free(d); free(bias); free(si);
    if (!inplace_state) free(so);
    free(si_copy); free(y_ref); free(y_abs); free(s_ref); free(s_abs);
}

static void test_cpu_ssd_suite(void)
{
    // Odd/prime/boundary sequence lengths, grouped B/C, odd P/N, FP32 & FP16
    const uint32_t lens[] = {1, 2, 7, 31, 63, 64, 65, 127, 128, 129, 257, 513};
    for (size_t i = 0u; i < sizeof lens / sizeof lens[0]; i++) {
        char tag[96];
        uint32_t L = lens[i];
        snprintf(tag, sizeof tag, "cpu_f32_L%u", L);
        run_cpu_ssd_case(tag, BM_SSM_F32, 1, L, 8, 32, 32, 2, 0,
                         BM_SSM_DT_SOFTPLUS, 1, 1, 1, 1, 1, (i & 1u) != 0u,
                         1000u + L);
        snprintf(tag, sizeof tag, "cpu_f16_L%u", L);
        run_cpu_ssd_case(tag, BM_SSM_F16, 2, L, 8, 64, 64, 4, 0,
                         (i & 1u) ? BM_SSM_DT_SOFTPLUS : 0u, 1, (i & 1u) != 0u,
                         0, 1, (i & 1u) != 0u, 0, 2000u + L);
    }
    // Odd P/N, G=1 (Case B strip path!), G=H, explicit Q=64, 128, 37, no optional args
    run_cpu_ssd_case("cpu_odd_p17_n19", BM_SSM_F32, 2, 135, 6, 17, 19, 3, 64,
                     BM_SSM_DT_SOFTPLUS, 1, 1, 1, 1, 1, 1, 3001);
    run_cpu_ssd_case("cpu_odd_f16_q37", BM_SSM_F16, 1, 150, 4, 17, 16, 4, 37,
                     0, 0, 0, 0, 0, 0, 0, 3002);
    run_cpu_ssd_case("cpu_g1_caseB_p64_n128", BM_SSM_F32, 1, 257, 16, 64, 128,
                     1, 128, 0, 1, 0, 0, 1, 1, 0, 3003);
    run_cpu_ssd_case("cpu_p128_n128_f16", BM_SSM_F16, 1, 193, 8, 128, 128, 8,
                     64, BM_SSM_DT_SOFTPLUS, 1, 1, 1, 1, 1, 1, 3004);
}

static void test_cpu_state_chaining(void)
{
    // GOLD STANDARD: ssd[0..L1) -> ssd[L1..L1+L2) -> step x L3 == single ssd[0..L1+L2+L3)
    const uint32_t B = 2, H = 8, P = 64, N = 64, G = 2;
    const uint32_t L1 = 73, L2 = 131, L3 = 9, Ltot = L1 + L2 + L3;
    for (int dti = 0; dti < 2; dti++) {
        bm_ssm_dtype dtype = dti == 0 ? BM_SSM_F32 : BM_SSM_F16;
        const size_t eb = dtype == BM_SSM_F16 ? 2u : 4u;
        bm_ssm_ssd_desc full = {
            .dtype = dtype, .batch = B, .seq_len = Ltot, .nheads = H,
            .headdim = P, .dstate = N, .ngroups = G, .chunk_size = 64,
            .flags = BM_SSM_DT_SOFTPLUS, .dt_min = 0.005f, .dt_max = 0.2f
        };
        const size_t xy_n = (size_t)B * Ltot * H * P;
        const size_t dt_n = (size_t)B * Ltot * H;
        const size_t bc_n = (size_t)B * Ltot * G * N;
        const size_t st_n = (size_t)B * H * P * N;
        void *x = malloc(xy_n * eb), *z = malloc(xy_n * eb);
        void *b = malloc(bc_n * eb), *c = malloc(bc_n * eb);
        float *dtp = malloc(dt_n * 4u), *a = malloc(H * 4u);
        float *d = malloc(H * 4u), *bias = malloc(H * 4u);
        float *s0 = malloc(st_n * 4u);
        uint64_t rng = 4000u + (uint64_t)dti;
        fill_rand(x, xy_n, dtype, &rng, 0.7f);
        fill_rand(z, xy_n, dtype, &rng, 1.2f);
        fill_rand(b, bc_n, dtype, &rng, 0.4f);
        fill_rand(c, bc_n, dtype, &rng, 0.4f);
        fill_rand_f32(dtp, dt_n, &rng, -2.0f, 1.0f);
        fill_rand_f32(a, H, &rng, -1.5f, -0.3f);
        fill_rand_f32(d, H, &rng, -0.8f, 0.8f);
        fill_rand_f32(bias, H, &rng, -0.5f, 0.5f);
        fill_rand_f32(s0, st_n, &rng, -0.3f, 0.3f);

        double *y_ref = malloc(xy_n * 8u), *y_abs = malloc(xy_n * 8u);
        double *s_ref = malloc(st_n * 8u), *s_abs = malloc(st_n * 8u);
        ref_ssd_double(&full, x, dtp, a, b, c, d, bias, z, s0, y_ref, y_abs,
                       s_ref, s_abs);

        void *y_chain = calloc(xy_n, eb);
        float *s_cur = malloc(st_n * 4u);
        memcpy(s_cur, s0, st_n * 4u);

        // Slice helper over [t0, t0 + len)
        uint32_t segs[3] = {L1, L2, L3};
        uint32_t cur_t = 0u;
        for (int si = 0; si < 3; si++) {
            uint32_t seg_l = segs[si];
            if (si < 2) {
                bm_ssm_ssd_desc sd = full;
                sd.seq_len = seg_l;
                void *xs = malloc((size_t)B * seg_l * H * P * eb);
                void *zs = malloc((size_t)B * seg_l * H * P * eb);
                void *ys = calloc((size_t)B * seg_l * H * P, eb);
                void *bs = malloc((size_t)B * seg_l * G * N * eb);
                void *cs = malloc((size_t)B * seg_l * G * N * eb);
                float *dts = malloc((size_t)B * seg_l * H * 4u);
                for (uint32_t bi = 0u; bi < B; bi++) {
                    memcpy((uint8_t *)xs + (size_t)bi * seg_l * H * P * eb,
                           (const uint8_t *)x + ((size_t)bi * Ltot + cur_t) * H * P * eb,
                           (size_t)seg_l * H * P * eb);
                    memcpy((uint8_t *)zs + (size_t)bi * seg_l * H * P * eb,
                           (const uint8_t *)z + ((size_t)bi * Ltot + cur_t) * H * P * eb,
                           (size_t)seg_l * H * P * eb);
                    memcpy((uint8_t *)bs + (size_t)bi * seg_l * G * N * eb,
                           (const uint8_t *)b + ((size_t)bi * Ltot + cur_t) * G * N * eb,
                           (size_t)seg_l * G * N * eb);
                    memcpy((uint8_t *)cs + (size_t)bi * seg_l * G * N * eb,
                           (const uint8_t *)c + ((size_t)bi * Ltot + cur_t) * G * N * eb,
                           (size_t)seg_l * G * N * eb);
                    memcpy(dts + (size_t)bi * seg_l * H,
                           dtp + ((size_t)bi * Ltot + cur_t) * H,
                           (size_t)seg_l * H * 4u);
                }
                CHECK(bm_cpu_ssm_ssd(&sd, xs, dts, a, bs, cs, d, bias, zs,
                                     s_cur, ys, s_cur, 0u) == BM_OK,
                      "cpu chain ssd");
                for (uint32_t bi = 0u; bi < B; bi++) {
                    memcpy((uint8_t *)y_chain + ((size_t)bi * Ltot + cur_t) * H * P * eb,
                           (const uint8_t *)ys + (size_t)bi * seg_l * H * P * eb,
                           (size_t)seg_l * H * P * eb);
                }
                free(xs); free(zs); free(ys); free(bs); free(cs); free(dts);
                cur_t += seg_l;
            } else {
                bm_ssm_ssd_desc sd = full;
                sd.seq_len = 1u;
                void *xs = malloc((size_t)B * H * P * eb);
                void *zs = malloc((size_t)B * H * P * eb);
                void *ys = malloc((size_t)B * H * P * eb);
                void *bs = malloc((size_t)B * G * N * eb);
                void *cs = malloc((size_t)B * G * N * eb);
                float *dts = malloc((size_t)B * H * 4u);
                for (uint32_t k = 0u; k < seg_l; k++) {
                    for (uint32_t bi = 0u; bi < B; bi++) {
                        memcpy((uint8_t *)xs + (size_t)bi * H * P * eb,
                               (const uint8_t *)x + ((size_t)bi * Ltot + cur_t) * H * P * eb,
                               (size_t)H * P * eb);
                        memcpy((uint8_t *)zs + (size_t)bi * H * P * eb,
                               (const uint8_t *)z + ((size_t)bi * Ltot + cur_t) * H * P * eb,
                               (size_t)H * P * eb);
                        memcpy((uint8_t *)bs + (size_t)bi * G * N * eb,
                               (const uint8_t *)b + ((size_t)bi * Ltot + cur_t) * G * N * eb,
                               (size_t)G * N * eb);
                        memcpy((uint8_t *)cs + (size_t)bi * G * N * eb,
                               (const uint8_t *)c + ((size_t)bi * Ltot + cur_t) * G * N * eb,
                               (size_t)G * N * eb);
                        memcpy(dts + (size_t)bi * H,
                               dtp + ((size_t)bi * Ltot + cur_t) * H,
                               (size_t)H * 4u);
                    }
                    CHECK(bm_cpu_ssm_step(&sd, xs, dts, a, bs, cs, d, bias, zs,
                                          s_cur, ys, s_cur, 0u) == BM_OK,
                          "cpu chain step");
                    for (uint32_t bi = 0u; bi < B; bi++) {
                        memcpy((uint8_t *)y_chain + ((size_t)bi * Ltot + cur_t) * H * P * eb,
                               (const uint8_t *)ys + (size_t)bi * H * P * eb,
                               (size_t)H * P * eb);
                    }
                    cur_t++;
                }
                free(xs); free(zs); free(ys); free(bs); free(cs); free(dts);
            }
        }
        check_ssd_parity(dti == 0 ? "cpu_chain_f32" : "cpu_chain_f16", &full,
                         y_chain, s_cur, y_ref, y_abs, s_ref, s_abs);
        free(x); free(z); free(b); free(c); free(dtp); free(a); free(d);
        free(bias); free(s0); free(y_ref); free(y_abs); free(s_ref);
        free(s_abs); free(y_chain); free(s_cur);
    }
}

static void test_cpu_adversarial(void)
{
    // 1. FP16 large-cancellation trap (proves strict float32 accumulation!)
    {
        bm_ssm_ssd_desc desc = {
            .dtype = BM_SSM_F16, .batch = 1, .seq_len = 64, .nheads = 4,
            .headdim = 32, .dstate = 64, .ngroups = 1, .chunk_size = 64,
            .flags = 0, .dt_min = 0.0f, .dt_max = 0.0f
        };
        uint16_t *x = calloc(64 * 4 * 32, 2), *y = calloc(64 * 4 * 32, 2);
        uint16_t *b = calloc(64 * 64, 2), *c = calloc(64 * 64, 2);
        float *dtp = calloc(64 * 4, 4), *a = calloc(4, 4), *so = calloc(4 * 32 * 64, 4);
        for (size_t i = 0; i < 64 * 4 * 32; i++) x[i] = f32_to_f16(1.0f);
        for (size_t i = 0; i < 64 * 4; i++) dtp[i] = 1.0f;
        for (uint32_t h = 0; h < 4; h++) a[h] = -0.01f;
        // C[t, 0..30] = +64, B[t, 0..30] = +32 -> +2048 * 31 = +63488
        // C[t, 31..61] = -64, B[t, 31..61] = +32 -> -63488 (cancels to 0!)
        // C[t, 62] = 0.5, B[t, 62] = 0.5 -> +0.25 residual!
        // Float16 accumulation saturates at 63488 + 0.25 == 63488 (loses 0.25)!
        for (uint32_t t = 0; t < 64; t++) {
            for (uint32_t n = 0; n < 31; n++) {
                c[t * 64 + n] = f32_to_f16(64.0f);
                b[t * 64 + n] = f32_to_f16(32.0f);
            }
            for (uint32_t n = 31; n < 62; n++) {
                c[t * 64 + n] = f32_to_f16(-64.0f);
                b[t * 64 + n] = f32_to_f16(32.0f);
            }
            c[t * 64 + 62] = f32_to_f16(0.5f);
            b[t * 64 + 62] = f32_to_f16(0.5f);
        }
        double *yr = malloc(64 * 4 * 32 * 8), *ya = malloc(64 * 4 * 32 * 8);
        double *sr = malloc(4 * 32 * 64 * 8), *sa = malloc(4 * 32 * 64 * 8);
        ref_ssd_double(&desc, x, dtp, a, b, c, NULL, NULL, NULL, NULL, yr, ya, sr, sa);
        CHECK(bm_cpu_ssm_ssd(&desc, x, dtp, a, b, c, NULL, NULL, NULL, NULL, y, so, 0u) == BM_OK,
              "cpu cancel trap");
        // Verify residual survived (y[t=0] must be ~0.25, NOT 0.0!)
        float y0 = f16_to_f32(y[0]);
        CHECK(fabsf(y0 - 0.25f) < 0.01f, "cpu cancel trap residual preserved");
        check_ssd_parity("cpu_cancel_f16", &desc, y, so, yr, ya, sr, sa);
        free(x); free(y); free(b); free(c); free(dtp); free(a); free(so);
        free(yr); free(ya); free(sr); free(sa);
    }

    // 2. Large negative decay (dA = -20.0, dA = -100.0, mixed -100 + -0.01) & zero decay (dA = 0)
    const float test_da[4] = {-20.0f, -100.0f, 0.0f, -999.0f}; // -999 = mixed sentinel
    const char *names[4] = {"cpu_da_neg20", "cpu_da_neg100", "cpu_da_zero", "cpu_da_mixed"};
    for (int ci = 0; ci < 4; ci++) {
        bm_ssm_ssd_desc desc = {
            .dtype = BM_SSM_F32, .batch = 1, .seq_len = 135, .nheads = 4,
            .headdim = 32, .dstate = 32, .ngroups = 2, .chunk_size = 64,
            .flags = 0, .dt_min = 0.0f, .dt_max = 0.0f
        };
        const size_t xy_n = 135 * 4 * 32, bc_n = 135 * 2 * 32, st_n = 4 * 32 * 32;
        float *x = malloc(xy_n * 4), *y = calloc(xy_n, 4);
        float *b = malloc(bc_n * 4), *c = malloc(bc_n * 4);
        float *dtp = malloc(135 * 4 * 4), *a = malloc(4 * 4);
        float *si = malloc(st_n * 4), *so = malloc(st_n * 4);
        uint64_t rng = 5000u + (uint64_t)ci;
        fill_rand(x, xy_n, BM_SSM_F32, &rng, 1.0f);
        fill_rand(b, bc_n, BM_SSM_F32, &rng, 0.5f);
        fill_rand(c, bc_n, BM_SSM_F32, &rng, 0.5f);
        fill_rand_f32(si, st_n, &rng, -1.0f, 1.0f);
        for (uint32_t h = 0; h < 4; h++) a[h] = -1.0f;
        for (uint32_t t = 0; t < 135; t++) {
            for (uint32_t h = 0; h < 4; h++) {
                if (test_da[ci] == -999.0f) {
                    dtp[t * 4 + h] = (t % 64 == 0) ? 100.0f : 0.01f;
                } else if (test_da[ci] == 0.0f) {
                    a[h] = 0.0f;
                    dtp[t * 4 + h] = 0.1f;
                } else {
                    dtp[t * 4 + h] = -test_da[ci];
                }
            }
        }
        double *yr = malloc(xy_n * 8), *ya = malloc(xy_n * 8);
        double *sr = malloc(st_n * 8), *sa = malloc(st_n * 8);
        ref_ssd_double(&desc, x, dtp, a, b, c, NULL, NULL, NULL, si, yr, ya, sr, sa);
        CHECK(bm_cpu_ssm_ssd(&desc, x, dtp, a, b, c, NULL, NULL, NULL, si, y, so, 0u) == BM_OK,
              names[ci]);
        check_ssd_parity(names[ci], &desc, y, so, yr, ya, sr, sa);
        free(x); free(y); free(b); free(c); free(dtp); free(a); free(si); free(so);
        free(yr); free(ya); free(sr); free(sa);
    }
}

static void test_cpu_conv1d_suite(void)
{
    const uint32_t ws[] = {2, 3, 4, 5, 8};
    const uint32_t ls[] = {1, 2, 3, 4, 7, 65, 513};
    for (int dti = 0; dti < 2; dti++) {
        bm_ssm_dtype dt = dti == 0 ? BM_SSM_F32 : BM_SSM_F16;
        const size_t eb = dt == BM_SSM_F16 ? 2u : 4u;
        for (size_t wi = 0; wi < sizeof ws / sizeof ws[0]; wi++) {
            for (size_t li = 0; li < sizeof ls / sizeof ls[0]; li++) {
                uint32_t B = 2, L = ls[li], C = 67, W = ws[wi];
                bm_ssm_conv1d_desc d = {
                    .dtype = dt, .batch = B, .seq_len = L, .channels = C,
                    .d_conv = W, .flags = (li & 1u) ? BM_SSM_CONV_SILU : 0u
                };
                void *x = malloc((size_t)B * L * C * eb);
                void *w = malloc((size_t)C * W * eb);
                void *bi = (wi & 1u) ? malloc((size_t)C * eb) : NULL;
                void *si = malloc((size_t)B * C * (W - 1u) * eb);
                void *si_cp = malloc((size_t)B * C * (W - 1u) * eb);
                void *y = calloc((size_t)B * L * C, eb);
                int inplace = (li & 1u) != 0u;
                void *so = inplace ? si : malloc((size_t)B * C * (W - 1u) * eb);
                uint64_t rng = 6000u + (uint64_t)dti * 1000u + wi * 100u + li;
                fill_rand(x, (size_t)B * L * C, dt, &rng, 1.0f);
                fill_rand(w, (size_t)C * W, dt, &rng, 0.5f);
                if (bi) fill_rand(bi, C, dt, &rng, 0.3f);
                fill_rand(si, (size_t)B * C * (W - 1u), dt, &rng, 0.8f);
                memcpy(si_cp, si, (size_t)B * C * (W - 1u) * eb);

                double *yr = malloc((size_t)B * L * C * 8u);
                double *ya = malloc((size_t)B * L * C * 8u);
                double *sr = malloc((size_t)B * C * (W - 1u) * 8u);
                ref_conv1d_double(&d, x, w, bi, si_cp, yr, ya, sr);
                CHECK(bm_cpu_ssm_conv1d(&d, x, w, bi, si, y, so, 0u) == BM_OK,
                      "cpu conv1d");
                char tag[64];
                snprintf(tag, sizeof tag, "cpu_conv_dt%d_W%u_L%u", dti, W, L);
                check_conv1d_parity(tag, &d, y, so, yr, ya, sr);
                free(x); free(w); free(bi); free(si); free(si_cp); free(y);
                if (!inplace) free(so);
                free(yr); free(ya); free(sr);
            }
        }
    }

    // Streaming equivalence: conv1d(L1) -> conv1d_step x L2 == conv1d(L1 + L2)
    {
        const uint32_t B = 2, C = 130, W = 4, L1 = 19, L2 = 7, Lt = L1 + L2;
        bm_ssm_conv1d_desc d = {.dtype = BM_SSM_F16, .batch = B, .seq_len = Lt,
                                .channels = C, .d_conv = W,
                                .flags = BM_SSM_CONV_SILU};
        uint16_t *x = malloc((size_t)B * Lt * C * 2u);
        uint16_t *w = malloc((size_t)C * W * 2u);
        uint16_t *bi = malloc((size_t)C * 2u);
        uint16_t *y_full = calloc((size_t)B * Lt * C, 2u);
        uint16_t *y_str = calloc((size_t)B * Lt * C, 2u);
        uint16_t *st_full = calloc((size_t)B * C * (W - 1u), 2u);
        uint16_t *st_cur = calloc((size_t)B * C * (W - 1u), 2u);
        uint64_t rng = 7001;
        fill_rand(x, (size_t)B * Lt * C, BM_SSM_F16, &rng, 1.0f);
        fill_rand(w, (size_t)C * W, BM_SSM_F16, &rng, 0.5f);
        fill_rand(bi, C, BM_SSM_F16, &rng, 0.2f);
        CHECK(bm_cpu_ssm_conv1d(&d, x, w, bi, NULL, y_full, st_full, 0u) == BM_OK,
              "conv full");

        bm_ssm_conv1d_desc d1 = d; d1.seq_len = L1;
        uint16_t *x1 = malloc((size_t)B * L1 * C * 2u);
        uint16_t *y1 = malloc((size_t)B * L1 * C * 2u);
        for (uint32_t b = 0; b < B; b++)
            memcpy(x1 + (size_t)b * L1 * C, x + (size_t)b * Lt * C, (size_t)L1 * C * 2u);
        CHECK(bm_cpu_ssm_conv1d(&d1, x1, w, bi, NULL, y1, st_cur, 0u) == BM_OK,
              "conv pref");
        for (uint32_t b = 0; b < B; b++)
            memcpy(y_str + (size_t)b * Lt * C, y1 + (size_t)b * L1 * C, (size_t)L1 * C * 2u);

        bm_ssm_conv1d_desc ds = d; ds.seq_len = 1;
        uint16_t *xs = malloc((size_t)B * C * 2u), *ys = malloc((size_t)B * C * 2u);
        for (uint32_t k = 0; k < L2; k++) {
            for (uint32_t b = 0; b < B; b++)
                memcpy(xs + (size_t)b * C, x + ((size_t)b * Lt + L1 + k) * C, C * 2u);
            CHECK(bm_cpu_ssm_conv1d_step(&ds, xs, w, bi, st_cur, ys, st_cur, 0u) == BM_OK,
                  "conv step");
            for (uint32_t b = 0; b < B; b++)
                memcpy(y_str + ((size_t)b * Lt + L1 + k) * C, ys + (size_t)b * C, C * 2u);
        }
        CHECK(memcmp(y_full, y_str, (size_t)B * Lt * C * 2u) == 0, "conv stream y bit-exact");
        CHECK(memcmp(st_full, st_cur, (size_t)B * C * (W - 1u) * 2u) == 0, "conv stream state bit-exact");
        free(x); free(w); free(bi); free(y_full); free(y_str); free(st_full);
        free(st_cur); free(x1); free(y1); free(xs); free(ys);
    }
}

static void *cpu_stress_fn(void *arg)
{
    uint64_t tid = (uint64_t)(uintptr_t)arg;
    for (int it = 0; it < 4; it++) {
        run_cpu_ssd_case("cpu_tsan_ssd", (tid & 1u) ? BM_SSM_F16 : BM_SSM_F32,
                         1, 70, 4, 32, 32, 2, 64, BM_SSM_DT_SOFTPLUS, 1, 1, 0,
                         1, 1, 1, 8000u + tid * 100u + (uint64_t)it);
    }
    return NULL;
}

static void test_cpu_concurrency(void)
{
    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        pthread_create(&th[i], NULL, cpu_stress_fn, (void *)(uintptr_t)i);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
    }
}

// ---------------------------------------------------------------------------
// 2. Metal GPU, Private-Buffer, Offset-Canary, MPSGraph Parity & TSan Tests
// ---------------------------------------------------------------------------

static void test_gpu_validation_and_private(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_gpu_ssm *e1 = NULL, *e2 = NULL, *e3 = NULL;
    CHECK(bm_gpu_ssm_create(NULL, NULL, BM_SSM_GPU, &e1, NULL, 0) == BM_OK,
          "create(NULL, NULL)");
    CHECK(bm_gpu_ssm_create((__bridge void *)dev, NULL, BM_SSM_AUTO, &e2, NULL,
                            0) == BM_OK,
          "create(dev, NULL)");
    CHECK(bm_gpu_ssm_create(NULL, (__bridge void *)q, BM_SSM_HETERO, &e3, NULL,
                            0) == BM_OK,
          "create(NULL, q)");
    CHECK(bm_gpu_ssm_create(NULL, NULL, (bm_ssm_mode)9, &e1, NULL, 0) ==
              BM_ERR_ARG,
          "invalid mode");
    CHECK(bm_gpu_ssm_set_split(e3, NAN) == BM_ERR_ARG, "split NaN");
    CHECK(bm_gpu_ssm_set_split(e3, 1.5f) == BM_ERR_ARG, "split > 1");
    CHECK(bm_gpu_ssm_set_split(e3, 0.5f) == BM_OK, "split 0.5");
    CHECK(bm_gpu_ssm_set_split(e3, 0.0f) == BM_OK, "split auto");
    bm_gpu_ssm_free(e1);
    bm_gpu_ssm_free(e2);
    bm_gpu_ssm_free(e3);

    // Private buffer rejection across EVERY active buffer slot on CPU & HETERO
    bm_gpu_ssm *egpu = NULL, *ecpu = NULL, *ehet = NULL, *eauto = NULL;
    CHECK(bm_gpu_ssm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SSM_GPU, &egpu, NULL, 0) == BM_OK, "egpu");
    CHECK(bm_gpu_ssm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SSM_CPU, &ecpu, NULL, 0) == BM_OK, "ecpu");
    CHECK(bm_gpu_ssm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SSM_HETERO, &ehet, NULL, 0) == BM_OK, "ehet");
    CHECK(bm_gpu_ssm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SSM_AUTO, &eauto, NULL, 0) == BM_OK, "eauto");

    bm_ssm_ssd_desc d = {.dtype = BM_SSM_F32, .batch = 1, .seq_len = 8,
                         .nheads = 4, .headdim = 16, .dstate = 16,
                         .ngroups = 2, .chunk_size = 64, .flags = 0,
                         .dt_min = 0.0f, .dt_max = 0.0f};
    size_t szs[11] = {8*4*16*4, 8*4*4, 4*4, 8*2*16*4, 8*2*16*4, 4*4, 4*4,
                      8*4*16*4, 4*16*16*4, 8*4*16*4, 4*16*16*4};
    id<MTLBuffer> sh[11], pv[11];
    for (int i = 0; i < 11; i++) {
        sh[i] = [dev newBufferWithLength:szs[i] options:MTLResourceStorageModeShared];
        memset(sh[i].contents, 0, szs[i]);
        pv[i] = [dev newBufferWithLength:szs[i] options:MTLResourceStorageModePrivate];
    }
    // All-private accepted on GPU and AUTO
    CHECK(bm_gpu_ssm_ssd(egpu, &d, (__bridge void *)pv[0], (__bridge void *)pv[1],
                         (__bridge void *)pv[2], (__bridge void *)pv[3],
                         (__bridge void *)pv[4], (__bridge void *)pv[5],
                         (__bridge void *)pv[6], (__bridge void *)pv[7],
                         (__bridge void *)pv[8], (__bridge void *)pv[9],
                         (__bridge void *)pv[10], NULL) == BM_OK,
          "GPU accepts all private SSD bufs");
    CHECK(bm_gpu_ssm_ssd(eauto, &d, (__bridge void *)pv[0], (__bridge void *)pv[1],
                         (__bridge void *)pv[2], (__bridge void *)pv[3],
                         (__bridge void *)pv[4], (__bridge void *)pv[5],
                         (__bridge void *)pv[6], (__bridge void *)pv[7],
                         (__bridge void *)pv[8], (__bridge void *)pv[9],
                         (__bridge void *)pv[10], NULL) == BM_OK,
          "AUTO falls back to GPU on private SSD bufs");
    // Each of the 11 slots private one at a time -> rejected on CPU and HETERO
    for (int slot = 0; slot < 11; slot++) {
        void *ptrs[11];
        for (int i = 0; i < 11; i++)
            ptrs[i] = (__bridge void *)(i == slot ? pv[i] : sh[i]);
        CHECK(bm_gpu_ssm_ssd(ecpu, &d, ptrs[0], ptrs[1], ptrs[2], ptrs[3],
                             ptrs[4], ptrs[5], ptrs[6], ptrs[7], ptrs[8],
                             ptrs[9], ptrs[10], NULL) == BM_ERR_ARG,
              "CPU rejects private SSD slot");
        CHECK(bm_gpu_ssm_ssd(ehet, &d, ptrs[0], ptrs[1], ptrs[2], ptrs[3],
                             ptrs[4], ptrs[5], ptrs[6], ptrs[7], ptrs[8],
                             ptrs[9], ptrs[10], NULL) == BM_ERR_ARG,
              "HETERO rejects private SSD slot");
    }

    // Same private slot check for Conv1d (6 slots)
    bm_ssm_conv1d_desc cd = {.dtype = BM_SSM_F16, .batch = 1, .seq_len = 8,
                             .channels = 16, .d_conv = 4, .flags = BM_SSM_CONV_SILU};
    size_t csz[6] = {8*16*2, 16*4*2, 16*2, 16*3*2, 8*16*2, 16*3*2};
    id<MTLBuffer> csh[6], cpv[6];
    for (int i = 0; i < 6; i++) {
        csh[i] = [dev newBufferWithLength:csz[i] options:MTLResourceStorageModeShared];
        memset(csh[i].contents, 0, csz[i]);
        cpv[i] = [dev newBufferWithLength:csz[i] options:MTLResourceStorageModePrivate];
    }
    CHECK(bm_gpu_ssm_conv1d(egpu, &cd, (__bridge void *)cpv[0],
                            (__bridge void *)cpv[1], (__bridge void *)cpv[2],
                            (__bridge void *)cpv[3], (__bridge void *)cpv[4],
                            (__bridge void *)cpv[5], NULL) == BM_OK,
          "GPU accepts private conv1d");
    for (int slot = 0; slot < 6; slot++) {
        void *ptrs[6];
        for (int i = 0; i < 6; i++)
            ptrs[i] = (__bridge void *)(i == slot ? cpv[i] : csh[i]);
        CHECK(bm_gpu_ssm_conv1d(ecpu, &cd, ptrs[0], ptrs[1], ptrs[2], ptrs[3],
                                ptrs[4], ptrs[5], NULL) == BM_ERR_ARG,
              "CPU rejects private conv1d slot");
        CHECK(bm_gpu_ssm_conv1d(ehet, &cd, ptrs[0], ptrs[1], ptrs[2], ptrs[3],
                                ptrs[4], ptrs[5], NULL) == BM_ERR_ARG,
              "HETERO rejects private conv1d slot");
    }

    // Unaligned offset & undersized buffer rejection on encode
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBuffer> tiny = [dev newBufferWithLength:4 options:MTLResourceStorageModeShared];
    CHECK(bm_gpu_ssm_ssd_encode(
              egpu, (__bridge void *)cb, &d, (__bridge void *)sh[0], 2u,
              (__bridge void *)sh[1], 0u, (__bridge void *)sh[2], 0u,
              (__bridge void *)sh[3], 0u, (__bridge void *)sh[4], 0u, NULL, 0u,
              NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)sh[9], 0u, NULL,
              0u) == BM_ERR_ARG,
          "unaligned 2B offset rejected");
    CHECK(bm_gpu_ssm_ssd_encode(
              egpu, (__bridge void *)cb, &d, (__bridge void *)tiny, 0u,
              (__bridge void *)sh[1], 0u, (__bridge void *)sh[2], 0u,
              (__bridge void *)sh[3], 0u, (__bridge void *)sh[4], 0u, NULL, 0u,
              NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)sh[9], 0u, NULL,
              0u) == BM_ERR_ARG,
          "undersized buffer rejected");

    bm_gpu_ssm_free(egpu);
    bm_gpu_ssm_free(ecpu);
    bm_gpu_ssm_free(ehet);
    bm_gpu_ssm_free(eauto);
}

static void run_gpu_ssd_case(const char *tag, bm_gpu_ssm *eng, id<MTLDevice> dev,
                             bm_ssm_dtype dt, uint32_t B, uint32_t L, uint32_t H,
                             uint32_t P, uint32_t N, uint32_t G, uint32_t Q,
                             uint32_t flags, int use_d, int use_bias,
                             int use_clamp, int use_z, int use_si,
                             int inplace_state, float force_da, uint64_t seed)
{
    bm_ssm_ssd_desc desc = {
        .dtype = dt, .batch = B, .seq_len = L, .nheads = H, .headdim = P,
        .dstate = N, .ngroups = G, .chunk_size = Q, .flags = flags,
        .dt_min = use_clamp ? 0.005f : 0.0f,
        .dt_max = use_clamp ? 0.15f : 0.0f
    };
    const size_t eb = dt == BM_SSM_F16 ? 2u : 4u;
    const size_t xy_n = (size_t)B * L * H * P;
    const size_t dt_n = (size_t)B * L * H;
    const size_t bc_n = (size_t)B * L * G * N;
    const size_t st_n = (size_t)B * H * P * N;

    id<MTLBuffer> xb = [dev newBufferWithLength:xy_n * eb options:MTLResourceStorageModeShared];
    id<MTLBuffer> dtb = [dev newBufferWithLength:dt_n * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> ab = [dev newBufferWithLength:H * 4u options:MTLResourceStorageModeShared];
    id<MTLBuffer> bb = [dev newBufferWithLength:bc_n * eb options:MTLResourceStorageModeShared];
    id<MTLBuffer> cb = [dev newBufferWithLength:bc_n * eb options:MTLResourceStorageModeShared];
    id<MTLBuffer> db = use_d ? [dev newBufferWithLength:H * 4u options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> dtbb = use_bias ? [dev newBufferWithLength:H * 4u options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> zb = use_z ? [dev newBufferWithLength:xy_n * eb options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> sib = use_si ? [dev newBufferWithLength:st_n * 4u options:MTLResourceStorageModeShared] : nil;
    id<MTLBuffer> yb = [dev newBufferWithLength:xy_n * eb options:MTLResourceStorageModeShared];
    id<MTLBuffer> sob = inplace_state ? sib : [dev newBufferWithLength:st_n * 4u options:MTLResourceStorageModeShared];
    float *si_cp = use_si ? malloc(st_n * 4u) : NULL;

    uint64_t rng = seed;
    fill_rand(xb.contents, xy_n, dt, &rng, 0.8f);
    if (zb != nil) fill_rand(zb.contents, xy_n, dt, &rng, 1.5f);
    fill_rand(bb.contents, bc_n, dt, &rng, 0.5f);
    fill_rand(cb.contents, bc_n, dt, &rng, 0.5f);
    if (db != nil) fill_rand_f32(db.contents, H, &rng, -1.0f, 1.0f);
    if (dtbb != nil) fill_rand_f32(dtbb.contents, H, &rng, -1.0f, 0.5f);
    if (sib != nil) {
        fill_rand_f32(sib.contents, st_n, &rng, -0.5f, 0.5f);
        memcpy(si_cp, sib.contents, st_n * 4u);
    }
    if (force_da == 1.0f) {
        fill_rand_f32(dtb.contents, dt_n, &rng,
                      (flags & BM_SSM_DT_SOFTPLUS) ? -3.0f : 0.01f,
                      (flags & BM_SSM_DT_SOFTPLUS) ? 1.5f : 0.1f);
        fill_rand_f32(ab.contents, H, &rng, -2.0f, -0.2f);
    } else if (force_da == -999.0f) {
        for (uint32_t h = 0; h < H; h++) ((float *)ab.contents)[h] = -1.0f;
        for (uint32_t bi = 0; bi < B; bi++)
            for (uint32_t t = 0; t < L; t++)
                for (uint32_t h = 0; h < H; h++)
                    ((float *)dtb.contents)[((size_t)bi * L + t) * H + h] =
                        (t % 64 == 0) ? 100.0f : 0.01f;
    } else if (force_da == 0.0f) {
        for (uint32_t h = 0; h < H; h++) ((float *)ab.contents)[h] = 0.0f;
        for (size_t i = 0; i < dt_n; i++) ((float *)dtb.contents)[i] = 0.05f;
    } else {
        for (uint32_t h = 0; h < H; h++) ((float *)ab.contents)[h] = -1.0f;
        for (size_t i = 0; i < dt_n; i++) ((float *)dtb.contents)[i] = -force_da;
    }
    memset(yb.contents, 0, xy_n * eb);

    double *yr = malloc(xy_n * 8u), *ya = malloc(xy_n * 8u);
    double *sr = malloc(st_n * 8u), *sa = malloc(st_n * 8u);
    ref_ssd_double(&desc, xb.contents, dtb.contents, ab.contents, bb.contents,
                   cb.contents, db != nil ? db.contents : NULL,
                   dtbb != nil ? dtbb.contents : NULL,
                   zb != nil ? zb.contents : NULL, si_cp, yr, ya, sr, sa);

    double gns = 0.0;
    bm_status st = bm_gpu_ssm_ssd(
        eng, &desc, (__bridge void *)xb, (__bridge void *)dtb,
        (__bridge void *)ab, (__bridge void *)bb, (__bridge void *)cb,
        (__bridge void *)db, (__bridge void *)dtbb, (__bridge void *)zb,
        (__bridge void *)sib, (__bridge void *)yb, (__bridge void *)sob, &gns);
    CHECK(st == BM_OK, tag);
    if (st == BM_OK) {
        check_ssd_parity(tag, &desc, yb.contents,
                         sob != nil ? (const float *)sob.contents : NULL, yr,
                         ya, sr, sa);
    }
    free(si_cp); free(yr); free(ya); free(sr); free(sa);
}

static void test_gpu_ssd_and_hetero(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ssm *egpu = NULL, *ehet = NULL, *eauto = NULL;
    CHECK(bm_gpu_ssm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SSM_GPU, &egpu, NULL, 0) == BM_OK, "egpu");
    CHECK(bm_gpu_ssm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SSM_HETERO, &ehet, NULL, 0) == BM_OK, "ehet");
    CHECK(bm_gpu_ssm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SSM_AUTO, &eauto, NULL, 0) == BM_OK, "eauto");

    const uint32_t lens[] = {1, 2, 7, 31, 63, 64, 65, 127, 128, 129, 257, 513};
    for (size_t i = 0; i < sizeof lens / sizeof lens[0]; i++) {
        uint32_t L = lens[i];
        char tag[64];
        snprintf(tag, sizeof tag, "gpu_f16_L%u", L);
        run_gpu_ssd_case(tag, egpu, dev, BM_SSM_F16, 1, L, 8, 64, 128, 2, 0,
                         BM_SSM_DT_SOFTPLUS, 1, 1, 1, 1, 1, (i & 1u) != 0u,
                         1.0f, 9000u + L);
        snprintf(tag, sizeof tag, "gpu_f32_L%u", L);
        run_gpu_ssd_case(tag, egpu, dev, BM_SSM_F32, 2, L, 8, 64, 64, 4, 64,
                         0, 1, 0, 0, 1, (i & 1u) != 0u, 0, 1.0f, 10000u + L);
    }
    // Odd P/N/Q general GPU kernels + adversarial decays
    run_gpu_ssd_case("gpu_odd_p17_n19_q37", egpu, dev, BM_SSM_F32, 2, 135, 6,
                     17, 19, 3, 37, BM_SSM_DT_SOFTPLUS, 1, 1, 1, 1, 1, 1, 1.0f,
                     11001);
    run_gpu_ssd_case("gpu_p128_n128_f16", egpu, dev, BM_SSM_F16, 1, 257, 8,
                     128, 128, 8, 128, 0, 1, 0, 0, 1, 1, 0, 1.0f, 11002);
    run_gpu_ssd_case("gpu_da_neg20", egpu, dev, BM_SSM_F16, 1, 130, 4, 64, 64,
                     2, 64, 0, 1, 0, 0, 0, 1, 0, -20.0f, 11003);
    run_gpu_ssd_case("gpu_da_neg100", egpu, dev, BM_SSM_F32, 1, 130, 4, 64, 128,
                     2, 128, 0, 0, 0, 0, 0, 1, 0, -100.0f, 11004);
    run_gpu_ssd_case("gpu_da_mixed", egpu, dev, BM_SSM_F32, 1, 130, 4, 64, 64,
                     1, 64, 0, 0, 0, 0, 0, 1, 0, -999.0f, 11005);
    run_gpu_ssd_case("gpu_da_zero", egpu, dev, BM_SSM_F16, 1, 130, 4, 64, 64,
                     4, 64, 0, 0, 0, 0, 0, 0, 0, 0.0f, 11006);

    // GPU FP16 large-cancellation trap (strict float32 accumulation!)
    {
        bm_ssm_ssd_desc desc = {.dtype = BM_SSM_F16, .batch = 1, .seq_len = 64,
                                .nheads = 4, .headdim = 64, .dstate = 64,
                                .ngroups = 1, .chunk_size = 64, .flags = 0,
                                .dt_min = 0.0f, .dt_max = 0.0f};
        id<MTLBuffer> xb = [dev newBufferWithLength:64*4*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> dtb = [dev newBufferWithLength:64*4*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ab = [dev newBufferWithLength:4*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:64*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> cb = [dev newBufferWithLength:64*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> yb = [dev newBufferWithLength:64*4*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> sob = [dev newBufferWithLength:4*64*64*4 options:MTLResourceStorageModeShared];
        memset(bb.contents, 0, 64*64*2); memset(cb.contents, 0, 64*64*2);
        for (size_t i = 0; i < 64*4*64; i++) ((uint16_t *)xb.contents)[i] = f32_to_f16(1.0f);
        for (size_t i = 0; i < 64*4; i++) ((float *)dtb.contents)[i] = 1.0f;
        for (uint32_t h = 0; h < 4; h++) ((float *)ab.contents)[h] = -0.01f;
        for (uint32_t t = 0; t < 64; t++) {
            for (uint32_t n = 0; n < 31; n++) {
                ((uint16_t *)cb.contents)[t*64+n] = f32_to_f16(64.0f);
                ((uint16_t *)bb.contents)[t*64+n] = f32_to_f16(32.0f);
            }
            for (uint32_t n = 31; n < 62; n++) {
                ((uint16_t *)cb.contents)[t*64+n] = f32_to_f16(-64.0f);
                ((uint16_t *)bb.contents)[t*64+n] = f32_to_f16(32.0f);
            }
            ((uint16_t *)cb.contents)[t*64+62] = f32_to_f16(0.5f);
            ((uint16_t *)bb.contents)[t*64+62] = f32_to_f16(0.5f);
        }
        double *yr = malloc(64*4*64*8), *ya = malloc(64*4*64*8);
        double *sr = malloc(4*64*64*8), *sa = malloc(4*64*64*8);
        ref_ssd_double(&desc, xb.contents, dtb.contents, ab.contents, bb.contents,
                       cb.contents, NULL, NULL, NULL, NULL, yr, ya, sr, sa);
        CHECK(bm_gpu_ssm_ssd(egpu, &desc, (__bridge void *)xb, (__bridge void *)dtb,
                             (__bridge void *)ab, (__bridge void *)bb,
                             (__bridge void *)cb, NULL, NULL, NULL, NULL,
                             (__bridge void *)yb, (__bridge void *)sob, NULL) == BM_OK,
              "gpu cancel trap");
        CHECK(fabsf(f16_to_f32(((uint16_t *)yb.contents)[0]) - 0.25f) < 0.01f,
              "gpu cancel trap residual preserved");
        check_ssd_parity("gpu_cancel_f16", &desc, yb.contents, sob.contents, yr, ya, sr, sa);
        free(yr); free(ya); free(sr); free(sa);
    }

    // Whole-machine HETERO: aligned zero-copy + odd staged (in-place!) + explicit splits + AUTO
    const float splits[4] = {0.25f, 0.50f, 0.75f, 0.0f};
    for (int si = 0; si < 4; si++) {
        CHECK(bm_gpu_ssm_set_split(ehet, splits[si]) == BM_OK, "set_split");
        run_gpu_ssd_case("hetero_aligned_f16", ehet, dev, BM_SSM_F16, 2, 257,
                         16, 64, 128, 4, 128, BM_SSM_DT_SOFTPLUS, 1, 1, 1, 1, 1,
                         1, 1.0f, 12000u + (uint64_t)si);
        run_gpu_ssd_case("hetero_odd_staged_inplace", ehet, dev, BM_SSM_F32, 1,
                         135, 8, 17, 19, 2, 64, 0, 1, 0, 0, 1, 1, 1, 1.0f,
                         12100u + (uint64_t)si);
    }
    run_gpu_ssd_case("auto_mode_f16", eauto, dev, BM_SSM_F16, 1, 256, 16, 64,
                     128, 4, 0, 0, 1, 0, 0, 1, 1, 0, 1.0f, 12200);

    bm_gpu_ssm_free(egpu);
    bm_gpu_ssm_free(ehet);
    bm_gpu_ssm_free(eauto);
}

static void test_gpu_chaining_and_canaries(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    bm_gpu_ssm *eng = NULL;
    CHECK(bm_gpu_ssm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SSM_GPU, &eng, NULL, 0) == BM_OK, "eng");

    // 1. Composable single-CB chain: conv1d_encode -> ssd_encode -> step_encode
    //    at non-zero 4-byte, 16-byte, and 64-byte offsets with 0xA5 guard canaries!
    const size_t offs[3] = {4u, 16u, 64u};
    for (int oi = 0; oi < 3; oi++) {
        const size_t off = offs[oi];
        const size_t guard = 256u;
        const uint32_t B = 1, L = 70, H = 4, P = 32, N = 64, G = 2, C = H * P, W = 4;
        bm_ssm_conv1d_desc cd = {.dtype = BM_SSM_F16, .batch = B, .seq_len = L,
                                 .channels = C, .d_conv = W,
                                 .flags = BM_SSM_CONV_SILU};
        bm_ssm_ssd_desc sd = {.dtype = BM_SSM_F16, .batch = B, .seq_len = L,
                              .nheads = H, .headdim = P, .dstate = N,
                              .ngroups = G, .chunk_size = 64, .flags = 0,
                              .dt_min = 0.0f, .dt_max = 0.0f};
        bm_ssm_ssd_desc st_d = sd; st_d.seq_len = 1u;

        size_t xy_b = (size_t)B * L * C * 2u;
        size_t w_b = (size_t)C * W * 2u;
        size_t bi_b = (size_t)C * 2u;
        size_t cs_b = (size_t)B * C * (W - 1u) * 2u;
        size_t dt_b = (size_t)B * L * H * 4u;
        size_t a_b = (size_t)H * 4u;
        size_t bc_b = (size_t)B * L * G * N * 2u;
        size_t st_b = (size_t)B * H * P * N * 4u;
        size_t step_x_b = (size_t)B * H * P * 2u;
        size_t step_dt_b = (size_t)B * H * 4u;
        size_t step_bc_b = (size_t)B * G * N * 2u;

        id<MTLBuffer> bx = [dev newBufferWithLength:off + xy_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [dev newBufferWithLength:off + w_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bbi = [dev newBufferWithLength:off + bi_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bcy = [dev newBufferWithLength:off + xy_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bcso = [dev newBufferWithLength:off + cs_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdt = [dev newBufferWithLength:off + dt_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> ba = [dev newBufferWithLength:off + a_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:off + bc_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [dev newBufferWithLength:off + bc_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsy = [dev newBufferWithLength:off + xy_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bst = [dev newBufferWithLength:off + st_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsx = [dev newBufferWithLength:off + step_x_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsdt = [dev newBufferWithLength:off + step_dt_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsb = [dev newBufferWithLength:off + step_bc_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsc = [dev newBufferWithLength:off + step_bc_b + guard options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsty = [dev newBufferWithLength:off + step_x_b + guard options:MTLResourceStorageModeShared];

        // Fill every output buffer with 0xA5 guard bytes
        memset(bcy.contents, 0xA5, bcy.length);
        memset(bcso.contents, 0xA5, bcso.length);
        memset(bsy.contents, 0xA5, bsy.length);
        memset(bst.contents, 0xA5, bst.length);
        memset(bsty.contents, 0xA5, bsty.length);

        uint64_t rng = 13000u + (uint64_t)oi;
        fill_rand((uint8_t *)bx.contents + off, (size_t)B * L * C, BM_SSM_F16, &rng, 0.7f);
        fill_rand((uint8_t *)bw.contents + off, (size_t)C * W, BM_SSM_F16, &rng, 0.4f);
        fill_rand((uint8_t *)bbi.contents + off, C, BM_SSM_F16, &rng, 0.1f);
        fill_rand_f32((float *)((uint8_t *)bdt.contents + off), B * L * H, &rng, 0.01f, 0.05f);
        fill_rand_f32((float *)((uint8_t *)ba.contents + off), H, &rng, -1.5f, -0.5f);
        fill_rand((uint8_t *)bb.contents + off, B * L * G * N, BM_SSM_F16, &rng, 0.4f);
        fill_rand((uint8_t *)bc.contents + off, B * L * G * N, BM_SSM_F16, &rng, 0.4f);
        fill_rand((uint8_t *)bsx.contents + off, B * H * P, BM_SSM_F16, &rng, 0.7f);
        fill_rand_f32((float *)((uint8_t *)bsdt.contents + off), B * H, &rng, 0.02f, 0.06f);
        fill_rand((uint8_t *)bsb.contents + off, B * G * N, BM_SSM_F16, &rng, 0.4f);
        fill_rand((uint8_t *)bsc.contents + off, B * G * N, BM_SSM_F16, &rng, 0.4f);

        // Chain ALL THREE inside ONE MTLCommandBuffer!
        id<MTLCommandBuffer> mcb = [q commandBuffer];
        CHECK(bm_gpu_ssm_conv1d_encode(eng, (__bridge void *)mcb, &cd,
                                       (__bridge void *)bx, off,
                                       (__bridge void *)bw, off,
                                       (__bridge void *)bbi, off, NULL, 0u,
                                       (__bridge void *)bcy, off,
                                       (__bridge void *)bcso, off) == BM_OK,
              "chain conv1d_encode");
        CHECK(bm_gpu_ssm_ssd_encode(eng, (__bridge void *)mcb, &sd,
                                    (__bridge void *)bcy, off,
                                    (__bridge void *)bdt, off,
                                    (__bridge void *)ba, off,
                                    (__bridge void *)bb, off,
                                    (__bridge void *)bc, off, NULL, 0u, NULL, 0u,
                                    NULL, 0u, NULL, 0u, (__bridge void *)bsy, off,
                                    (__bridge void *)bst, off) == BM_OK,
              "chain ssd_encode");
        CHECK(bm_gpu_ssm_step_encode(eng, (__bridge void *)mcb, &st_d,
                                     (__bridge void *)bsx, off,
                                     (__bridge void *)bsdt, off,
                                     (__bridge void *)ba, off,
                                     (__bridge void *)bsb, off,
                                     (__bridge void *)bsc, off, NULL, 0u, NULL,
                                     0u, NULL, 0u, (__bridge void *)bst, off,
                                     (__bridge void *)bsty, off,
                                     (__bridge void *)bst, off) == BM_OK,
              "chain step_encode");
        [mcb commit];
        [mcb waitUntilCompleted];
        CHECK(mcb.status == MTLCommandBufferStatusCompleted, "chain cb ok");

        // Verify 0 canary bytes touched before/after every single output!
        id<MTLBuffer> outs[5] = {bcy, bcso, bsy, bst, bsty};
        size_t olens[5] = {xy_b, cs_b, xy_b, st_b, step_x_b};
        for (int k = 0; k < 5; k++) {
            const uint8_t *p = (const uint8_t *)outs[k].contents;
            size_t bad_c = 0u;
            for (size_t u = 0u; u < off; u++) if (p[u] != 0xA5) bad_c++;
            for (size_t u = off + olens[k]; u < outs[k].length; u++) if (p[u] != 0xA5) bad_c++;
            CHECK(bad_c == 0u, "0xA5 canary untouched");
        }

        // Cross-check against CPU reference chain
        uint16_t *cy_cpu = calloc(B * L * C, 2u), *cso_cpu = calloc(B * C * 3u, 2u);
        uint16_t *sy_cpu = calloc(B * L * C, 2u), *sty_cpu = calloc(B * H * P, 2u);
        float *st_cpu = calloc(B * H * P * N, 4u);
        CHECK(bm_cpu_ssm_conv1d(&cd, (uint8_t *)bx.contents + off,
                                (uint8_t *)bw.contents + off,
                                (uint8_t *)bbi.contents + off, NULL, cy_cpu,
                                cso_cpu, 0u) == BM_OK, "ref cpu conv");
        CHECK(bm_cpu_ssm_ssd(&sd, cy_cpu, (const float *)((uint8_t *)bdt.contents + off),
                             (const float *)((uint8_t *)ba.contents + off),
                             (uint8_t *)bb.contents + off,
                             (uint8_t *)bc.contents + off, NULL, NULL, NULL,
                             NULL, sy_cpu, st_cpu, 0u) == BM_OK, "ref cpu ssd");
        CHECK(bm_cpu_ssm_step(&st_d, (uint8_t *)bsx.contents + off,
                              (const float *)((uint8_t *)bsdt.contents + off),
                              (const float *)((uint8_t *)ba.contents + off),
                              (uint8_t *)bsb.contents + off,
                              (uint8_t *)bsc.contents + off, NULL, NULL, NULL,
                              st_cpu, sty_cpu, st_cpu, 0u) == BM_OK, "ref cpu step");
        double max_d = 0.0;
        for (size_t u = 0; u < (size_t)B * H * P; u++) {
            double e = fabs((double)f16_to_f32(((uint16_t *)((uint8_t *)bsty.contents + off))[u]) -
                            (double)f16_to_f32(sty_cpu[u]));
            if (e > max_d) max_d = e;
        }
        CHECK(max_d < 5e-3, "single-CB chain matches CPU chain");
        free(cy_cpu); free(cso_cpu); free(sy_cpu); free(sty_cpu); free(st_cpu);
    }

    // 2. GPU Conv1d in-place multi-tile (L=130 > 64), all d_conv in {2,3,4,5,8},
    //    and streaming equivalence: conv1d(L1) -> conv1d_step x L2 == conv1d(L1 + L2)
    {
        const uint32_t ws[] = {2, 3, 4, 5, 8};
        for (size_t wi = 0; wi < sizeof ws / sizeof ws[0]; wi++) {
            const uint32_t B = 2, C = 128, W = ws[wi], L = 130;
            bm_ssm_conv1d_desc cd = {.dtype = (wi & 1u) ? BM_SSM_F32 : BM_SSM_F16,
                                     .batch = B, .seq_len = L, .channels = C,
                                     .d_conv = W, .flags = BM_SSM_CONV_SILU};
            const size_t eb = cd.dtype == BM_SSM_F16 ? 2u : 4u;
            id<MTLBuffer> bx = [dev newBufferWithLength:B*L*C*eb options:MTLResourceStorageModeShared];
            id<MTLBuffer> bw = [dev newBufferWithLength:C*W*eb options:MTLResourceStorageModeShared];
            id<MTLBuffer> bbi = [dev newBufferWithLength:C*eb options:MTLResourceStorageModeShared];
            id<MTLBuffer> bst = [dev newBufferWithLength:B*C*(W-1u)*eb options:MTLResourceStorageModeShared];
            id<MTLBuffer> by = [dev newBufferWithLength:B*L*C*eb options:MTLResourceStorageModeShared];
            void *si_cp = malloc(B*C*(W-1u)*eb);
            uint64_t rng = 14001u + wi;
            fill_rand(bx.contents, B*L*C, cd.dtype, &rng, 1.0f);
            fill_rand(bw.contents, C*W, cd.dtype, &rng, 0.5f);
            fill_rand(bbi.contents, C, cd.dtype, &rng, 0.2f);
            fill_rand(bst.contents, B*C*(W-1u), cd.dtype, &rng, 0.8f);
            memcpy(si_cp, bst.contents, B*C*(W-1u)*eb);
            double *yr = malloc(B*L*C*8), *ya = malloc(B*L*C*8), *sr = malloc(B*C*(W-1u)*8);
            ref_conv1d_double(&cd, bx.contents, bw.contents, bbi.contents, si_cp, yr, ya, sr);
            CHECK(bm_gpu_ssm_conv1d(eng, &cd, (__bridge void *)bx, (__bridge void *)bw,
                                    (__bridge void *)bbi, (__bridge void *)bst,
                                    (__bridge void *)by, (__bridge void *)bst, NULL) == BM_OK,
                  "gpu conv1d inplace L=130");
            char tag[64];
            snprintf(tag, sizeof tag, "gpu_conv1d_inplace_W%u", W);
            check_conv1d_parity(tag, &cd, by.contents, bst.contents, yr, ya, sr);
            free(si_cp); free(yr); free(ya); free(sr);
        }

        // Streaming equivalence on GPU: conv1d(L1) -> conv1d_step x L2 == conv1d(L1+L2)
        const uint32_t B = 2, C = 130, W = 4, L1 = 23, L2 = 7, Lt = L1 + L2;
        bm_ssm_conv1d_desc cd = {.dtype = BM_SSM_F16, .batch = B, .seq_len = Lt,
                                 .channels = C, .d_conv = W,
                                 .flags = BM_SSM_CONV_SILU};
        id<MTLBuffer> bx = [dev newBufferWithLength:B*Lt*C*2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [dev newBufferWithLength:C*W*2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bbi = [dev newBufferWithLength:C*2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> byf = [dev newBufferWithLength:B*Lt*C*2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsf = [dev newBufferWithLength:B*C*(W-1u)*2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsc = [dev newBufferWithLength:B*C*(W-1u)*2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bx1 = [dev newBufferWithLength:B*L1*C*2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> by1 = [dev newBufferWithLength:B*L1*C*2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bxs = [dev newBufferWithLength:B*C*2u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bys = [dev newBufferWithLength:B*C*2u options:MTLResourceStorageModeShared];
        uint16_t *ystr = calloc(B*Lt*C, 2u);
        uint64_t rng = 14100u;
        fill_rand(bx.contents, B*Lt*C, BM_SSM_F16, &rng, 1.0f);
        fill_rand(bw.contents, C*W, BM_SSM_F16, &rng, 0.5f);
        fill_rand(bbi.contents, C, BM_SSM_F16, &rng, 0.2f);
        CHECK(bm_gpu_ssm_conv1d(eng, &cd, (__bridge void *)bx, (__bridge void *)bw,
                                (__bridge void *)bbi, NULL, (__bridge void *)byf,
                                (__bridge void *)bsf, NULL) == BM_OK, "gpu conv full");
        for (uint32_t bi = 0; bi < B; bi++)
            memcpy((uint16_t *)bx1.contents + bi*L1*C, (const uint16_t *)bx.contents + bi*Lt*C, L1*C*2u);
        bm_ssm_conv1d_desc d1 = cd; d1.seq_len = L1;
        CHECK(bm_gpu_ssm_conv1d(eng, &d1, (__bridge void *)bx1, (__bridge void *)bw,
                                (__bridge void *)bbi, NULL, (__bridge void *)by1,
                                (__bridge void *)bsc, NULL) == BM_OK, "gpu conv pref");
        for (uint32_t bi = 0; bi < B; bi++)
            memcpy(ystr + bi*Lt*C, (const uint16_t *)by1.contents + bi*L1*C, L1*C*2u);
        bm_ssm_conv1d_desc ds = cd; ds.seq_len = 1u;
        for (uint32_t k = 0; k < L2; k++) {
            for (uint32_t bi = 0; bi < B; bi++)
                memcpy((uint16_t *)bxs.contents + bi*C,
                       (const uint16_t *)bx.contents + (bi*Lt + L1 + k)*C, C*2u);
            CHECK(bm_gpu_ssm_conv1d_step(eng, &ds, (__bridge void *)bxs, (__bridge void *)bw,
                                         (__bridge void *)bbi, (__bridge void *)bsc,
                                         (__bridge void *)bys, (__bridge void *)bsc,
                                         NULL) == BM_OK, "gpu conv step");
            for (uint32_t bi = 0; bi < B; bi++)
                memcpy(ystr + (bi*Lt + L1 + k)*C, (const uint16_t *)bys.contents + bi*C, C*2u);
        }
        CHECK(memcmp(byf.contents, ystr, B*Lt*C*2u) == 0, "gpu conv stream y bit-exact");
        CHECK(memcmp(bsf.contents, bsc.contents, B*C*(W-1u)*2u) == 0, "gpu conv stream state bit-exact");
        free(ystr);
    }

    // 3. GPU Exact State-Chaining (GOLD STANDARD):
    //    ssd[0..L1) -> ssd[L1..L1+L2) -> step x L3 == single ssd[0..L1+L2+L3)
    for (int dti = 0; dti < 2; dti++) {
        bm_ssm_dtype dtype = dti == 0 ? BM_SSM_F32 : BM_SSM_F16;
        const size_t eb = dtype == BM_SSM_F16 ? 2u : 4u;
        const uint32_t B = 2, H = 8, P = 64, N = 128, G = 4;
        const uint32_t L1 = 73, L2 = 131, L3 = 7, Ltot = L1 + L2 + L3;
        bm_ssm_ssd_desc full = {.dtype = dtype, .batch = B, .seq_len = Ltot,
                                .nheads = H, .headdim = P, .dstate = N,
                                .ngroups = G, .chunk_size = 0,
                                .flags = BM_SSM_DT_SOFTPLUS,
                                .dt_min = 0.005f, .dt_max = 0.2f};
        const size_t xy_n = (size_t)B * Ltot * H * P;
        const size_t dt_n = (size_t)B * Ltot * H;
        const size_t bc_n = (size_t)B * Ltot * G * N;
        const size_t st_n = (size_t)B * H * P * N;

        id<MTLBuffer> bx = [dev newBufferWithLength:xy_n * eb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bz = [dev newBufferWithLength:xy_n * eb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdt = [dev newBufferWithLength:dt_n * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> ba = [dev newBufferWithLength:H * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:bc_n * eb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [dev newBufferWithLength:bc_n * eb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bd = [dev newBufferWithLength:H * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bbi = [dev newBufferWithLength:H * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bs0 = [dev newBufferWithLength:st_n * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> byf = [dev newBufferWithLength:xy_n * eb options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsf = [dev newBufferWithLength:st_n * 4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsc = [dev newBufferWithLength:st_n * 4u options:MTLResourceStorageModeShared];

        uint64_t rng = 14500u + (uint64_t)dti;
        fill_rand(bx.contents, xy_n, dtype, &rng, 0.7f);
        fill_rand(bz.contents, xy_n, dtype, &rng, 1.2f);
        fill_rand(bb.contents, bc_n, dtype, &rng, 0.4f);
        fill_rand(bc.contents, bc_n, dtype, &rng, 0.4f);
        fill_rand_f32(bdt.contents, dt_n, &rng, -2.0f, 1.0f);
        fill_rand_f32(ba.contents, H, &rng, -1.5f, -0.3f);
        fill_rand_f32(bd.contents, H, &rng, -0.8f, 0.8f);
        fill_rand_f32(bbi.contents, H, &rng, -0.5f, 0.5f);
        fill_rand_f32(bs0.contents, st_n, &rng, -0.3f, 0.3f);
        memcpy(bsc.contents, bs0.contents, st_n * 4u);

        double *yr = malloc(xy_n * 8u), *ya = malloc(xy_n * 8u);
        double *sr = malloc(st_n * 8u), *sa = malloc(st_n * 8u);
        ref_ssd_double(&full, bx.contents, bdt.contents, ba.contents,
                       bb.contents, bc.contents, bd.contents, bbi.contents,
                       bz.contents, bs0.contents, yr, ya, sr, sa);

        // Single full GPU SSD
        CHECK(bm_gpu_ssm_ssd(eng, &full, (__bridge void *)bx, (__bridge void *)bdt,
                             (__bridge void *)ba, (__bridge void *)bb,
                             (__bridge void *)bc, (__bridge void *)bd,
                             (__bridge void *)bbi, (__bridge void *)bz,
                             (__bridge void *)bs0, (__bridge void *)byf,
                             (__bridge void *)bsf, NULL) == BM_OK, "gpu chain full");
        check_ssd_parity(dti == 0 ? "gpu_full_f32" : "gpu_full_f16", &full,
                         byf.contents, bsf.contents, yr, ya, sr, sa);

        // Chained: L1 -> L2 -> L3 single steps
        void *y_chain = calloc(xy_n, eb);
        uint32_t segs[3] = {L1, L2, L3};
        uint32_t cur_t = 0u;
        for (int si = 0; si < 3; si++) {
            uint32_t sl = segs[si];
            if (si < 2) {
                bm_ssm_ssd_desc sd = full; sd.seq_len = sl;
                id<MTLBuffer> xs = [dev newBufferWithLength:(size_t)B*sl*H*P*eb options:MTLResourceStorageModeShared];
                id<MTLBuffer> zs = [dev newBufferWithLength:(size_t)B*sl*H*P*eb options:MTLResourceStorageModeShared];
                id<MTLBuffer> ys = [dev newBufferWithLength:(size_t)B*sl*H*P*eb options:MTLResourceStorageModeShared];
                id<MTLBuffer> bs = [dev newBufferWithLength:(size_t)B*sl*G*N*eb options:MTLResourceStorageModeShared];
                id<MTLBuffer> cs = [dev newBufferWithLength:(size_t)B*sl*G*N*eb options:MTLResourceStorageModeShared];
                id<MTLBuffer> dts = [dev newBufferWithLength:(size_t)B*sl*H*4u options:MTLResourceStorageModeShared];
                for (uint32_t bi = 0; bi < B; bi++) {
                    memcpy((uint8_t *)xs.contents + (size_t)bi*sl*H*P*eb,
                           (const uint8_t *)bx.contents + ((size_t)bi*Ltot + cur_t)*H*P*eb, (size_t)sl*H*P*eb);
                    memcpy((uint8_t *)zs.contents + (size_t)bi*sl*H*P*eb,
                           (const uint8_t *)bz.contents + ((size_t)bi*Ltot + cur_t)*H*P*eb, (size_t)sl*H*P*eb);
                    memcpy((uint8_t *)bs.contents + (size_t)bi*sl*G*N*eb,
                           (const uint8_t *)bb.contents + ((size_t)bi*Ltot + cur_t)*G*N*eb, (size_t)sl*G*N*eb);
                    memcpy((uint8_t *)cs.contents + (size_t)bi*sl*G*N*eb,
                           (const uint8_t *)bc.contents + ((size_t)bi*Ltot + cur_t)*G*N*eb, (size_t)sl*G*N*eb);
                    memcpy((float *)dts.contents + (size_t)bi*sl*H,
                           (const float *)bdt.contents + ((size_t)bi*Ltot + cur_t)*H, (size_t)sl*H*4u);
                }
                CHECK(bm_gpu_ssm_ssd(eng, &sd, (__bridge void *)xs, (__bridge void *)dts,
                                     (__bridge void *)ba, (__bridge void *)bs,
                                     (__bridge void *)cs, (__bridge void *)bd,
                                     (__bridge void *)bbi, (__bridge void *)zs,
                                     (__bridge void *)bsc, (__bridge void *)ys,
                                     (__bridge void *)bsc, NULL) == BM_OK, "gpu chain seg");
                for (uint32_t bi = 0; bi < B; bi++) {
                    memcpy((uint8_t *)y_chain + ((size_t)bi*Ltot + cur_t)*H*P*eb,
                           (const uint8_t *)ys.contents + (size_t)bi*sl*H*P*eb, (size_t)sl*H*P*eb);
                }
                cur_t += sl;
            } else {
                bm_ssm_ssd_desc sd = full; sd.seq_len = 1u;
                id<MTLBuffer> xs = [dev newBufferWithLength:(size_t)B*H*P*eb options:MTLResourceStorageModeShared];
                id<MTLBuffer> zs = [dev newBufferWithLength:(size_t)B*H*P*eb options:MTLResourceStorageModeShared];
                id<MTLBuffer> ys = [dev newBufferWithLength:(size_t)B*H*P*eb options:MTLResourceStorageModeShared];
                id<MTLBuffer> bs = [dev newBufferWithLength:(size_t)B*G*N*eb options:MTLResourceStorageModeShared];
                id<MTLBuffer> cs = [dev newBufferWithLength:(size_t)B*G*N*eb options:MTLResourceStorageModeShared];
                id<MTLBuffer> dts = [dev newBufferWithLength:(size_t)B*H*4u options:MTLResourceStorageModeShared];
                for (uint32_t k = 0; k < sl; k++) {
                    for (uint32_t bi = 0; bi < B; bi++) {
                        memcpy((uint8_t *)xs.contents + (size_t)bi*H*P*eb,
                               (const uint8_t *)bx.contents + ((size_t)bi*Ltot + cur_t)*H*P*eb, (size_t)H*P*eb);
                        memcpy((uint8_t *)zs.contents + (size_t)bi*H*P*eb,
                               (const uint8_t *)bz.contents + ((size_t)bi*Ltot + cur_t)*H*P*eb, (size_t)H*P*eb);
                        memcpy((uint8_t *)bs.contents + (size_t)bi*G*N*eb,
                               (const uint8_t *)bb.contents + ((size_t)bi*Ltot + cur_t)*G*N*eb, (size_t)G*N*eb);
                        memcpy((uint8_t *)cs.contents + (size_t)bi*G*N*eb,
                               (const uint8_t *)bc.contents + ((size_t)bi*Ltot + cur_t)*G*N*eb, (size_t)G*N*eb);
                        memcpy((float *)dts.contents + (size_t)bi*H,
                               (const float *)bdt.contents + ((size_t)bi*Ltot + cur_t)*H, (size_t)H*4u);
                    }
                    CHECK(bm_gpu_ssm_step(eng, &sd, (__bridge void *)xs, (__bridge void *)dts,
                                          (__bridge void *)ba, (__bridge void *)bs,
                                          (__bridge void *)cs, (__bridge void *)bd,
                                          (__bridge void *)bbi, (__bridge void *)zs,
                                          (__bridge void *)bsc, (__bridge void *)ys,
                                          (__bridge void *)bsc, NULL) == BM_OK, "gpu chain step");
                    for (uint32_t bi = 0; bi < B; bi++) {
                        memcpy((uint8_t *)y_chain + ((size_t)bi*Ltot + cur_t)*H*P*eb,
                               (const uint8_t *)ys.contents + (size_t)bi*H*P*eb, (size_t)H*P*eb);
                    }
                    cur_t++;
                }
            }
        }
        check_ssd_parity(dti == 0 ? "gpu_chain_f32" : "gpu_chain_f16", &full,
                         y_chain, bsc.contents, yr, ya, sr, sa);
        free(y_chain); free(yr); free(ya); free(sr); free(sa);
    }

    bm_gpu_ssm_free(eng);
}

static void test_mpsgraph_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ssm *eng = NULL;
    CHECK(bm_gpu_ssm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SSM_GPU, &eng, NULL, 0) == BM_OK, "eng");

    // 1. MPSGraph Step parity (1x8x64x128 G=2 FP16 with d + z)
    {
        uint32_t B = 1, H = 8, P = 64, N = 128, G = 2;
        bm_ssm_ssd_desc d = {.dtype = BM_SSM_F16, .batch = B, .seq_len = 1,
                             .nheads = H, .headdim = P, .dstate = N,
                             .ngroups = G, .chunk_size = 0, .flags = 0,
                             .dt_min = 0.0f, .dt_max = 0.0f};
        id<MTLBuffer> bx = [dev newBufferWithLength:B*H*P*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdt = [dev newBufferWithLength:B*H*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ba = [dev newBufferWithLength:H*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:B*G*N*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [dev newBufferWithLength:B*G*N*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bd = [dev newBufferWithLength:H*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bz = [dev newBufferWithLength:B*H*P*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bsi = [dev newBufferWithLength:B*H*P*N*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by_o = [dev newBufferWithLength:B*H*P*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bso_o = [dev newBufferWithLength:B*H*P*N*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by_m = [dev newBufferWithLength:B*H*P*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bso_m = [dev newBufferWithLength:B*H*P*N*4 options:MTLResourceStorageModeShared];
        uint64_t rng = 15001;
        fill_rand(bx.contents, B*H*P, BM_SSM_F16, &rng, 0.8f);
        fill_rand(bz.contents, B*H*P, BM_SSM_F16, &rng, 1.2f);
        fill_rand(bb.contents, B*G*N, BM_SSM_F16, &rng, 0.5f);
        fill_rand(bc.contents, B*G*N, BM_SSM_F16, &rng, 0.5f);
        fill_rand_f32(bdt.contents, B*H, &rng, 0.01f, 0.1f);
        fill_rand_f32(ba.contents, H, &rng, -2.0f, -0.2f);
        fill_rand_f32(bd.contents, H, &rng, -1.0f, 1.0f);
        fill_rand_f32(bsi.contents, B*H*P*N, &rng, -0.5f, 0.5f);

        CHECK(bm_gpu_ssm_step(eng, &d, (__bridge void *)bx, (__bridge void *)bdt,
                              (__bridge void *)ba, (__bridge void *)bb,
                              (__bridge void *)bc, (__bridge void *)bd, NULL,
                              (__bridge void *)bz, (__bridge void *)bsi,
                              (__bridge void *)by_o, (__bridge void *)bso_o,
                              NULL) == BM_OK, "ours step");

        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *tx = [g placeholderWithShape:@[@(B), @(H), @(P)] dataType:MPSDataTypeFloat16 name:@"x"];
        MPSGraphTensor *tdt = [g placeholderWithShape:@[@(B), @(H)] dataType:MPSDataTypeFloat32 name:@"dt"];
        MPSGraphTensor *ta = [g placeholderWithShape:@[@(H)] dataType:MPSDataTypeFloat32 name:@"a"];
        MPSGraphTensor *tb = [g placeholderWithShape:@[@(B), @(G), @(N)] dataType:MPSDataTypeFloat16 name:@"b"];
        MPSGraphTensor *tc = [g placeholderWithShape:@[@(B), @(G), @(N)] dataType:MPSDataTypeFloat16 name:@"c"];
        MPSGraphTensor *td = [g placeholderWithShape:@[@(H)] dataType:MPSDataTypeFloat32 name:@"d"];
        MPSGraphTensor *tz = [g placeholderWithShape:@[@(B), @(H), @(P)] dataType:MPSDataTypeFloat16 name:@"z"];
        MPSGraphTensor *ts = [g placeholderWithShape:@[@(B), @(H), @(P), @(N)] dataType:MPSDataTypeFloat32 name:@"s"];
        MPSGraphTensor *xf = [g castTensor:tx toType:MPSDataTypeFloat32 name:@"xf"];
        MPSGraphTensor *bf = [g castTensor:tb toType:MPSDataTypeFloat32 name:@"bf"];
        MPSGraphTensor *cf = [g castTensor:tc toType:MPSDataTypeFloat32 name:@"cf"];
        MPSGraphTensor *zf = [g castTensor:tz toType:MPSDataTypeFloat32 name:@"zf"];
        MPSGraphTensor *dec = [g exponentWithTensor:[g reshapeTensor:[g multiplicationWithPrimaryTensor:tdt secondaryTensor:[g reshapeTensor:ta withShape:@[@1, @(H)] name:@"ar"] name:@"da"] withShape:@[@(B), @(G), @(H/G), @1, @1] name:@"dr"] name:@"dec"];
        MPSGraphTensor *dx = [g reshapeTensor:[g multiplicationWithPrimaryTensor:[g reshapeTensor:tdt withShape:@[@(B), @(H), @1] name:@"dt3"] secondaryTensor:xf name:@"dx"] withShape:@[@(B), @(G), @(H/G), @(P), @1] name:@"dx5"];
        MPSGraphTensor *s5 = [g reshapeTensor:ts withShape:@[@(B), @(G), @(H/G), @(P), @(N)] name:@"s5"];
        MPSGraphTensor *sn5 = [g additionWithPrimaryTensor:[g multiplicationWithPrimaryTensor:dec secondaryTensor:s5 name:@"ds"] secondaryTensor:[g multiplicationWithPrimaryTensor:dx secondaryTensor:[g reshapeTensor:bf withShape:@[@(B), @(G), @1, @1, @(N)] name:@"b5"] name:@"dxb"] name:@"sn5"];
        MPSGraphTensor *sn = [g reshapeTensor:sn5 withShape:@[@(B), @(H), @(P), @(N)] name:@"sn"];
        MPSGraphTensor *y5 = [g matrixMultiplicationWithPrimaryTensor:sn5 secondaryTensor:[g reshapeTensor:cf withShape:@[@(B), @(G), @1, @(N), @1] name:@"c5"] name:@"y5"];
        MPSGraphTensor *yd = [g additionWithPrimaryTensor:[g reshapeTensor:y5 withShape:@[@(B), @(H), @(P)] name:@"y3"] secondaryTensor:[g multiplicationWithPrimaryTensor:[g reshapeTensor:td withShape:@[@1, @(H), @1] name:@"d3"] secondaryTensor:xf name:@"dx2"] name:@"yd"];
        MPSGraphTensor *yout = [g castTensor:[g multiplicationWithPrimaryTensor:yd secondaryTensor:[g multiplicationWithPrimaryTensor:zf secondaryTensor:[g sigmoidWithTensor:zf name:@"sig"] name:@"silu"] name:@"yg"] toType:MPSDataTypeFloat16 name:@"yout"];
        NSDictionary *feeds = @{
            tx: [[MPSGraphTensorData alloc] initWithMTLBuffer:bx shape:tx.shape dataType:tx.dataType],
            tdt: [[MPSGraphTensorData alloc] initWithMTLBuffer:bdt shape:tdt.shape dataType:tdt.dataType],
            ta: [[MPSGraphTensorData alloc] initWithMTLBuffer:ba shape:ta.shape dataType:ta.dataType],
            tb: [[MPSGraphTensorData alloc] initWithMTLBuffer:bb shape:tb.shape dataType:tb.dataType],
            tc: [[MPSGraphTensorData alloc] initWithMTLBuffer:bc shape:tc.shape dataType:tc.dataType],
            td: [[MPSGraphTensorData alloc] initWithMTLBuffer:bd shape:td.shape dataType:td.dataType],
            tz: [[MPSGraphTensorData alloc] initWithMTLBuffer:bz shape:tz.shape dataType:tz.dataType],
            ts: [[MPSGraphTensorData alloc] initWithMTLBuffer:bsi shape:ts.shape dataType:ts.dataType],
        };
        NSDictionary *res = @{
            yout: [[MPSGraphTensorData alloc] initWithMTLBuffer:by_m shape:yout.shape dataType:yout.dataType],
            sn: [[MPSGraphTensorData alloc] initWithMTLBuffer:bso_m shape:sn.shape dataType:sn.dataType],
        };
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
        [g encodeToCommandBuffer:mcb feeds:feeds targetOperations:nil resultsDictionary:res executionDescriptor:nil];
        [mcb commit]; [mcb waitUntilCompleted];
        double md = 0.0;
        for (size_t i = 0; i < B*H*P; i++) {
            double e = fabs((double)f16_to_f32(((uint16_t *)by_o.contents)[i]) -
                            (double)f16_to_f32(((uint16_t *)by_m.contents)[i]));
            if (e > md) md = e;
        }
        CHECK(md < 2e-3, "MPSGraph step parity");
    }

    // 2. MPSGraph Conv1d + SiLU parity
    {
        uint32_t B = 1, L = 128, C = 64, W = 4;
        bm_ssm_conv1d_desc cd = {.dtype = BM_SSM_F16, .batch = B, .seq_len = L,
                                 .channels = C, .d_conv = W,
                                 .flags = BM_SSM_CONV_SILU};
        id<MTLBuffer> bx = [dev newBufferWithLength:B*L*C*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw = [dev newBufferWithLength:C*W*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bw_hwio = [dev newBufferWithLength:C*W*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bbi = [dev newBufferWithLength:C*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by_o = [dev newBufferWithLength:B*L*C*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by_m = [dev newBufferWithLength:B*L*C*2 options:MTLResourceStorageModeShared];
        uint64_t rng = 15002;
        fill_rand(bx.contents, B*L*C, BM_SSM_F16, &rng, 0.8f);
        fill_rand(bw.contents, C*W, BM_SSM_F16, &rng, 0.5f);
        fill_rand(bbi.contents, C, BM_SSM_F16, &rng, 0.2f);
        for (uint32_t ch = 0; ch < C; ch++)
            for (uint32_t k = 0; k < W; k++)
                ((uint16_t *)bw_hwio.contents)[k * C + ch] = ((uint16_t *)bw.contents)[ch * W + k];
        CHECK(bm_gpu_ssm_conv1d(eng, &cd, (__bridge void *)bx, (__bridge void *)bw,
                                (__bridge void *)bbi, NULL, (__bridge void *)by_o,
                                NULL, NULL) == BM_OK, "ours conv1d");
        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *tx = [g placeholderWithShape:@[@(B), @1, @(L), @(C)] dataType:MPSDataTypeFloat16 name:@"x"];
        MPSGraphTensor *tw = [g placeholderWithShape:@[@1, @(W), @1, @(C)] dataType:MPSDataTypeFloat16 name:@"w"];
        MPSGraphTensor *tb = [g placeholderWithShape:@[@1, @1, @1, @(C)] dataType:MPSDataTypeFloat16 name:@"b"];
        MPSGraphConvolution2DOpDescriptor *cdesc = [MPSGraphConvolution2DOpDescriptor descriptorWithStrideInX:1 strideInY:1 dilationRateInX:1 dilationRateInY:1 groups:C paddingLeft:(W-1) paddingRight:0 paddingTop:0 paddingBottom:0 paddingStyle:MPSGraphPaddingStyleExplicit dataLayout:MPSGraphTensorNamedDataLayoutNHWC weightsLayout:MPSGraphTensorNamedDataLayoutHWIO];
        MPSGraphTensor *cv = [g additionWithPrimaryTensor:[g convolution2DWithSourceTensor:[g castTensor:tx toType:MPSDataTypeFloat32 name:@"xf"] weightsTensor:[g castTensor:tw toType:MPSDataTypeFloat32 name:@"wf"] descriptor:cdesc name:@"cv"] secondaryTensor:[g castTensor:tb toType:MPSDataTypeFloat32 name:@"bf"] name:@"cvb"];
        MPSGraphTensor *yout = [g castTensor:[g multiplicationWithPrimaryTensor:cv secondaryTensor:[g sigmoidWithTensor:cv name:@"sig"] name:@"silu"] toType:MPSDataTypeFloat16 name:@"yout"];
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
        [g encodeToCommandBuffer:mcb
                           feeds:@{tx: [[MPSGraphTensorData alloc] initWithMTLBuffer:bx shape:tx.shape dataType:tx.dataType],
                                   tw: [[MPSGraphTensorData alloc] initWithMTLBuffer:bw_hwio shape:tw.shape dataType:tw.dataType],
                                   tb: [[MPSGraphTensorData alloc] initWithMTLBuffer:bbi shape:tb.shape dataType:tb.dataType]}
                targetOperations:nil
               resultsDictionary:@{yout: [[MPSGraphTensorData alloc] initWithMTLBuffer:by_m shape:yout.shape dataType:yout.dataType]}
             executionDescriptor:nil];
        [mcb commit]; [mcb waitUntilCompleted];
        double md = 0.0;
        for (size_t i = 0; i < B*L*C; i++) {
            double e = fabs((double)f16_to_f32(((uint16_t *)by_o.contents)[i]) -
                            (double)f16_to_f32(((uint16_t *)by_m.contents)[i]));
            if (e > md) md = e;
        }
        CHECK(md < 2e-3, "MPSGraph conv1d parity");
    }

    // 3. MPSGraph Chunked SSD parity (1x128x8x64 N=64 G=2 Q=64 FP16 with d+z+state_out)
    {
        const uint32_t B = 1, L = 128, H = 8, P = 64, N = 64, G = 2, Q = 64, NC = L / Q;
        const uint32_t Hg = H / G;
        bm_ssm_ssd_desc sd = {.dtype = BM_SSM_F16, .batch = B, .seq_len = L,
                              .nheads = H, .headdim = P, .dstate = N,
                              .ngroups = G, .chunk_size = Q, .flags = 0,
                              .dt_min = 0.0f, .dt_max = 0.0f};
        id<MTLBuffer> bx = [dev newBufferWithLength:B*L*H*P*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bdt = [dev newBufferWithLength:B*L*H*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ba = [dev newBufferWithLength:H*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [dev newBufferWithLength:B*L*G*N*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bc = [dev newBufferWithLength:B*L*G*N*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bd = [dev newBufferWithLength:H*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bz = [dev newBufferWithLength:B*L*H*P*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by_o = [dev newBufferWithLength:B*L*H*P*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bso_o = [dev newBufferWithLength:B*H*P*N*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> by_m = [dev newBufferWithLength:B*L*H*P*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bso_m = [dev newBufferWithLength:B*H*P*N*4 options:MTLResourceStorageModeShared];
        uint64_t rng = 15003u;
        fill_rand(bx.contents, B*L*H*P, BM_SSM_F16, &rng, 0.7f);
        fill_rand(bz.contents, B*L*H*P, BM_SSM_F16, &rng, 1.2f);
        fill_rand(bb.contents, B*L*G*N, BM_SSM_F16, &rng, 0.4f);
        fill_rand(bc.contents, B*L*G*N, BM_SSM_F16, &rng, 0.4f);
        fill_rand_f32(bdt.contents, B*L*H, &rng, 0.01f, 0.08f);
        fill_rand_f32(ba.contents, H, &rng, -1.5f, -0.3f);
        fill_rand_f32(bd.contents, H, &rng, -0.8f, 0.8f);

        CHECK(bm_gpu_ssm_ssd(eng, &sd, (__bridge void *)bx, (__bridge void *)bdt,
                             (__bridge void *)ba, (__bridge void *)bb,
                             (__bridge void *)bc, (__bridge void *)bd, NULL,
                             (__bridge void *)bz, NULL, (__bridge void *)by_o,
                             (__bridge void *)bso_o, NULL) == BM_OK, "ours ssd");

        // Precompute strict lower-tri mask [1,1,1,Q,Q] and strict [1,1,NC,NC]
        float *tril_q = calloc(Q * Q, 4u);
        for (uint32_t i = 0; i < Q; i++)
            for (uint32_t j = 0; j <= i; j++) tril_q[i * Q + j] = 1.0f;
        float *stril_c = calloc(NC * NC, 4u);
        for (uint32_t i = 0; i < NC; i++)
            for (uint32_t j = 0; j < i; j++) stril_c[i * NC + j] = 1.0f;
        id<MTLBuffer> b_tril = [dev newBufferWithBytes:tril_q length:Q*Q*4u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_stril = [dev newBufferWithBytes:stril_c length:NC*NC*4u options:MTLResourceStorageModeShared];
        free(tril_q); free(stril_c);

        MPSGraph *g = [[MPSGraph alloc] init];
        MPSGraphTensor *tx = [g placeholderWithShape:@[@(B), @(L), @(H), @(P)] dataType:MPSDataTypeFloat16 name:@"x"];
        MPSGraphTensor *tdt = [g placeholderWithShape:@[@(B), @(L), @(H)] dataType:MPSDataTypeFloat32 name:@"dt"];
        MPSGraphTensor *ta = [g placeholderWithShape:@[@(H)] dataType:MPSDataTypeFloat32 name:@"a"];
        MPSGraphTensor *tb = [g placeholderWithShape:@[@(B), @(L), @(G), @(N)] dataType:MPSDataTypeFloat16 name:@"b"];
        MPSGraphTensor *tc = [g placeholderWithShape:@[@(B), @(L), @(G), @(N)] dataType:MPSDataTypeFloat16 name:@"c"];
        MPSGraphTensor *td = [g placeholderWithShape:@[@(H)] dataType:MPSDataTypeFloat32 name:@"d"];
        MPSGraphTensor *tz = [g placeholderWithShape:@[@(B), @(L), @(H), @(P)] dataType:MPSDataTypeFloat16 name:@"z"];
        MPSGraphTensor *tmask = [g placeholderWithShape:@[@1, @1, @1, @(Q), @(Q)] dataType:MPSDataTypeFloat32 name:@"mq"];
        MPSGraphTensor *tcmask = [g placeholderWithShape:@[@1, @1, @(NC), @(NC)] dataType:MPSDataTypeFloat32 name:@"mc"];

        MPSGraphTensor *xf = [g castTensor:tx toType:MPSDataTypeFloat32 name:@"xf"];
        MPSGraphTensor *bf = [g castTensor:tb toType:MPSDataTypeFloat32 name:@"bf"];
        MPSGraphTensor *cf = [g castTensor:tc toType:MPSDataTypeFloat32 name:@"cf"];
        MPSGraphTensor *zf = [g castTensor:tz toType:MPSDataTypeFloat32 name:@"zf"];
        // da: [B, H, NC, Q]
        MPSGraphTensor *da = [g transposeTensor:[g reshapeTensor:[g multiplicationWithPrimaryTensor:tdt secondaryTensor:[g reshapeTensor:ta withShape:@[@1, @1, @(H)] name:@"a3"] name:@"da0"] withShape:@[@(B), @(NC), @(Q), @(H)] name:@"da4"] permutation:@[@0, @3, @1, @2] name:@"da"];
        MPSGraphTensor *cs = [g cumulativeSumWithTensor:da axis:3 exclusive:NO reverse:NO name:@"cs"];
        // X_s = dt * X -> [B, H, NC, Q, P]
        MPSGraphTensor *xs = [g transposeTensor:[g reshapeTensor:[g multiplicationWithPrimaryTensor:[g reshapeTensor:tdt withShape:@[@(B), @(L), @(H), @1] name:@"dt4"] secondaryTensor:xf name:@"xs0"] withShape:@[@(B), @(NC), @(Q), @(H), @(P)] name:@"xs5"] permutation:@[@0, @3, @1, @2, @4] name:@"xs"];
        // B_c, C_c: [B, G, NC, Q, N] -> tile across Hg -> [B, H, NC, Q, N]
        MPSGraphTensor *bc5 = [g transposeTensor:[g reshapeTensor:bf withShape:@[@(B), @(NC), @(Q), @(G), @(N)] name:@"b5"] permutation:@[@0, @3, @1, @2, @4] name:@"bc5"];
        MPSGraphTensor *cc5 = [g transposeTensor:[g reshapeTensor:cf withShape:@[@(B), @(NC), @(Q), @(G), @(N)] name:@"c5"] permutation:@[@0, @3, @1, @2, @4] name:@"cc5"];
        MPSGraphTensor *bcH = [g reshapeTensor:[g tileTensor:[g reshapeTensor:bc5 withShape:@[@(B), @(G), @1, @(NC), @(Q), @(N)] name:@"b6"] withMultiplier:@[@1, @1, @(Hg), @1, @1, @1] name:@"bt"] withShape:@[@(B), @(H), @(NC), @(Q), @(N)] name:@"bcH"];
        MPSGraphTensor *ccH = [g reshapeTensor:[g tileTensor:[g reshapeTensor:cc5 withShape:@[@(B), @(G), @1, @(NC), @(Q), @(N)] name:@"c6"] withMultiplier:@[@1, @1, @(Hg), @1, @1, @1] name:@"ct"] withShape:@[@(B), @(H), @(NC), @(Q), @(N)] name:@"ccH"];
        // Stage 1: decay_s = exp(cs_last - cs) * xs -> B^T @ decay_xs -> [B, H, NC, N, P] -> transpose to [B, H, NC, P, N]
        MPSGraphTensor *cs_last = [g sliceTensor:cs dimension:3 start:(Q - 1) length:1 name:@"csl"];
        MPSGraphTensor *dec_s = [g exponentWithTensor:[g subtractionWithPrimaryTensor:cs_last secondaryTensor:cs name:@"ds0"] name:@"decs"];
        MPSGraphTensor *xs_dec = [g multiplicationWithPrimaryTensor:xs secondaryTensor:[g reshapeTensor:dec_s withShape:@[@(B), @(H), @(NC), @(Q), @1] name:@"ds5"] name:@"xsd"];
        MPSGraphTensor *dH = [g matrixMultiplicationWithPrimaryTensor:[g transposeTensor:xs_dec dimension:3 withDimension:4 name:@"xsdt"] secondaryTensor:bcH name:@"dH"];
        // Stage 2: inter-chunk scan via [B, H, NC, NC] lower-tri decay matrix
        MPSGraphTensor *csl_v = [g reshapeTensor:cs_last withShape:@[@(B), @(H), @(NC)] name:@"cslv"];
        MPSGraphTensor *csc = [g cumulativeSumWithTensor:csl_v axis:2 exclusive:NO reverse:NO name:@"csc"];
        MPSGraphTensor *cdiff = [g subtractionWithPrimaryTensor:[g reshapeTensor:csc withShape:@[@(B), @(H), @(NC), @1] name:@"csci"] secondaryTensor:[g reshapeTensor:csc withShape:@[@(B), @(H), @1, @(NC)] name:@"cscj"] name:@"cdiff"];
        MPSGraphTensor *dH_flat = [g reshapeTensor:dH withShape:@[@(B), @(H), @(NC), @(P * N)] name:@"dHf"];
        MPSGraphTensor *eye_c = [g additionWithPrimaryTensor:tcmask secondaryTensor:[g subtractionWithPrimaryTensor:[g constantWithScalar:1.0 shape:@[@1, @1, @(NC), @(NC)] dataType:MPSDataTypeFloat32] secondaryTensor:[g additionWithPrimaryTensor:tcmask secondaryTensor:[g transposeTensor:tcmask dimension:2 withDimension:3 name:@"tcmt"] name:@"tm2"] name:@"ey"] name:@"trilc"];
        MPSGraphTensor *cL_inc = [g multiplicationWithPrimaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:cdiff secondaryTensor:eye_c name:@"cdmi"] name:@"cexi"] secondaryTensor:eye_c name:@"cLi"];
        MPSGraphTensor *Hend_flat = [g matrixMultiplicationWithPrimaryTensor:cL_inc secondaryTensor:dH_flat name:@"Hendf"];
        MPSGraphTensor *Hend = [g reshapeTensor:Hend_flat withShape:@[@(B), @(H), @(NC), @(P), @(N)] name:@"Hend"];
        MPSGraphTensor *sout = [g reshapeTensor:[g sliceTensor:Hend dimension:2 start:(NC - 1) length:1 name:@"so0"] withShape:@[@(B), @(H), @(P), @(N)] name:@"sout"];
        MPSGraphTensor *zprev = [g constantWithScalar:0.0 shape:@[@(B), @(H), @1, @(P), @(N)] dataType:MPSDataTypeFloat32];
        MPSGraphTensor *Hprev = [g concatTensors:@[zprev, [g sliceTensor:Hend dimension:2 start:0 length:(NC - 1) name:@"hp0"]] dimension:2 name:@"Hprev"];
        // Stage 3: Y_diag = ((C @ B^T) * exp(cs_i - cs_j) * tril) @ X_s; Y_off = (C * exp(cs)) @ H_prev^T
        MPSGraphTensor *cb5 = [g matrixMultiplicationWithPrimaryTensor:ccH secondaryTensor:[g transposeTensor:bcH dimension:3 withDimension:4 name:@"bt5"] name:@"cb5"];
        MPSGraphTensor *qdiff = [g subtractionWithPrimaryTensor:[g reshapeTensor:cs withShape:@[@(B), @(H), @(NC), @(Q), @1] name:@"qi"] secondaryTensor:[g reshapeTensor:cs withShape:@[@(B), @(H), @(NC), @1, @(Q)] name:@"qj"] name:@"qdiff"];
        MPSGraphTensor *qL = [g multiplicationWithPrimaryTensor:[g exponentWithTensor:[g multiplicationWithPrimaryTensor:qdiff secondaryTensor:tmask name:@"qm"] name:@"qe"] secondaryTensor:tmask name:@"qL"];
        MPSGraphTensor *ydiag = [g matrixMultiplicationWithPrimaryTensor:[g multiplicationWithPrimaryTensor:cb5 secondaryTensor:qL name:@"M5"] secondaryTensor:xs name:@"yd"];
        MPSGraphTensor *cexp = [g multiplicationWithPrimaryTensor:ccH secondaryTensor:[g reshapeTensor:[g exponentWithTensor:cs name:@"ecs"] withShape:@[@(B), @(H), @(NC), @(Q), @1] name:@"ecs5"] name:@"cexp"];
        MPSGraphTensor *yoff = [g matrixMultiplicationWithPrimaryTensor:cexp secondaryTensor:[g transposeTensor:Hprev dimension:3 withDimension:4 name:@"hpt"] name:@"yo"];
        MPSGraphTensor *y5 = [g additionWithPrimaryTensor:ydiag secondaryTensor:yoff name:@"y5"];
        MPSGraphTensor *y4 = [g reshapeTensor:[g transposeTensor:y5 permutation:@[@0, @2, @3, @1, @4] name:@"yt"] withShape:@[@(B), @(L), @(H), @(P)] name:@"y4"];
        MPSGraphTensor *yskip = [g additionWithPrimaryTensor:y4 secondaryTensor:[g multiplicationWithPrimaryTensor:[g reshapeTensor:td withShape:@[@1, @1, @(H), @1] name:@"d4"] secondaryTensor:xf name:@"dx4"] name:@"ysk"];
        MPSGraphTensor *yout = [g castTensor:[g multiplicationWithPrimaryTensor:yskip secondaryTensor:[g multiplicationWithPrimaryTensor:zf secondaryTensor:[g sigmoidWithTensor:zf name:@"sigz"] name:@"siluz"] name:@"yg4"] toType:MPSDataTypeFloat16 name:@"yout"];

        NSDictionary *feeds = @{
            tx: [[MPSGraphTensorData alloc] initWithMTLBuffer:bx shape:tx.shape dataType:tx.dataType],
            tdt: [[MPSGraphTensorData alloc] initWithMTLBuffer:bdt shape:tdt.shape dataType:tdt.dataType],
            ta: [[MPSGraphTensorData alloc] initWithMTLBuffer:ba shape:ta.shape dataType:ta.dataType],
            tb: [[MPSGraphTensorData alloc] initWithMTLBuffer:bb shape:tb.shape dataType:tb.dataType],
            tc: [[MPSGraphTensorData alloc] initWithMTLBuffer:bc shape:tc.shape dataType:tc.dataType],
            td: [[MPSGraphTensorData alloc] initWithMTLBuffer:bd shape:td.shape dataType:td.dataType],
            tz: [[MPSGraphTensorData alloc] initWithMTLBuffer:bz shape:tz.shape dataType:tz.dataType],
            tmask: [[MPSGraphTensorData alloc] initWithMTLBuffer:b_tril shape:tmask.shape dataType:tmask.dataType],
            tcmask: [[MPSGraphTensorData alloc] initWithMTLBuffer:b_stril shape:tcmask.shape dataType:tcmask.dataType],
        };
        NSDictionary *res = @{
            yout: [[MPSGraphTensorData alloc] initWithMTLBuffer:by_m shape:yout.shape dataType:yout.dataType],
            sout: [[MPSGraphTensorData alloc] initWithMTLBuffer:bso_m shape:sout.shape dataType:sout.dataType],
        };
        MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
        [g encodeToCommandBuffer:mcb feeds:feeds targetOperations:nil resultsDictionary:res executionDescriptor:nil];
        [mcb commit]; [mcb waitUntilCompleted];
        double md_y = 0.0, md_s = 0.0;
        for (size_t i = 0; i < (size_t)B*L*H*P; i++) {
            double e = fabs((double)f16_to_f32(((uint16_t *)by_o.contents)[i]) -
                            (double)f16_to_f32(((uint16_t *)by_m.contents)[i]));
            if (e > md_y) md_y = e;
        }
        for (size_t i = 0; i < (size_t)B*H*P*N; i++) {
            double e = fabs((double)((const float *)bso_o.contents)[i] -
                            (double)((const float *)bso_m.contents)[i]);
            if (e > md_s) md_s = e;
        }
        CHECK(md_y < 5e-3, "MPSGraph SSD y parity");
        CHECK(md_s < 5e-4, "MPSGraph SSD state parity");
    }

    bm_gpu_ssm_free(eng);
}

typedef struct gpu_tsan_ctx {
    bm_gpu_ssm *eng_gpu;
    bm_gpu_ssm *eng_het;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    int tid;
} gpu_tsan_ctx;

static void *gpu_tsan_worker(void *arg)
{
    gpu_tsan_ctx *c = arg;
    @autoreleasepool {
        // 1. Concurrent sync GPU & HETERO calls sharing eng_gpu / eng_het
        run_gpu_ssd_case("tsan_gpu_sync", c->eng_gpu, c->dev, BM_SSM_F16, 1, 70,
                         4, 64, 64, 2, 64, 0, 1, 0, 0, 1, 1, 1, 1.0f,
                         16000u + (uint64_t)c->tid);
        run_gpu_ssd_case("tsan_het_sync", c->eng_het, c->dev, BM_SSM_F16, 1, 70,
                         8, 64, 64, 2, 64, 0, 1, 0, 0, 0, 1, 0, 1.0f,
                         16100u + (uint64_t)c->tid);
        // 2. Concurrent composable ssd_encode (stresses per-slot MTLSharedEvent pool!)
        bm_ssm_ssd_desc d = {.dtype = BM_SSM_F16, .batch = 1, .seq_len = 64,
                             .nheads = 4, .headdim = 64, .dstate = 64,
                             .ngroups = 2, .chunk_size = 64, .flags = 0,
                             .dt_min = 0.0f, .dt_max = 0.0f};
        id<MTLBuffer> xb = [c->dev newBufferWithLength:64*4*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> dtb = [c->dev newBufferWithLength:64*4*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> ab = [c->dev newBufferWithLength:4*4 options:MTLResourceStorageModeShared];
        id<MTLBuffer> bb = [c->dev newBufferWithLength:64*2*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> cb = [c->dev newBufferWithLength:64*2*64*2 options:MTLResourceStorageModeShared];
        id<MTLBuffer> yb = [c->dev newBufferWithLength:64*4*64*2 options:MTLResourceStorageModeShared];
        memset(xb.contents, 0, xb.length); memset(dtb.contents, 0, dtb.length);
        memset(ab.contents, 0, ab.length); memset(bb.contents, 0, bb.length);
        memset(cb.contents, 0, cb.length); memset(yb.contents, 0, yb.length);
        for (int it = 0; it < 4; it++) {
            id<MTLCommandBuffer> mcb = [c->q commandBuffer];
            CHECK(bm_gpu_ssm_ssd_encode(c->eng_gpu, (__bridge void *)mcb, &d,
                                        (__bridge void *)xb, 0u,
                                        (__bridge void *)dtb, 0u,
                                        (__bridge void *)ab, 0u,
                                        (__bridge void *)bb, 0u,
                                        (__bridge void *)cb, 0u, NULL, 0u, NULL,
                                        0u, NULL, 0u, NULL, 0u,
                                        (__bridge void *)yb, 0u, NULL, 0u) ==
                      BM_OK,
                  "tsan ssd_encode");
            [mcb commit];
            [mcb waitUntilCompleted];
            CHECK(mcb.status == MTLCommandBufferStatusCompleted, "tsan cb ok");
        }
    }
    return NULL;
}

static void test_gpu_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_ssm *eg = NULL, *eh = NULL;
    CHECK(bm_gpu_ssm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SSM_GPU, &eg, NULL, 0) == BM_OK, "eg");
    CHECK(bm_gpu_ssm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_SSM_HETERO, &eh, NULL, 0) == BM_OK, "eh");
    pthread_t th[4];
    gpu_tsan_ctx ctx[4];
    for (int i = 0; i < 4; i++) {
        ctx[i] = (gpu_tsan_ctx){.eng_gpu = eg, .eng_het = eh, .dev = dev, .q = q, .tid = i};
        pthread_create(&th[i], NULL, gpu_tsan_worker, &ctx[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
    }
    bm_gpu_ssm_free(eg);
    bm_gpu_ssm_free(eh);
}

int main(int argc, char **argv)
{
    int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!run_hw) {
        test_cpu_validation();
        test_cpu_ssd_suite();
        test_cpu_state_chaining();
        test_cpu_adversarial();
        test_cpu_conv1d_suite();
        test_cpu_concurrency();
        int nf = atomic_load(&g_fails);
        printf("test_ssm (CPU): %s (%d failures)\n",
               nf == 0 ? "PASS" : "FAIL", nf);
        return nf == 0 ? 0 : 1;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "no Metal device\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        test_gpu_validation_and_private(dev, q);
        test_gpu_ssd_and_hetero(dev, q);
        test_gpu_chaining_and_canaries(dev, q);
        test_mpsgraph_parity(dev, q);
        test_gpu_tsan_stress(dev, q);
    }
    int nf = atomic_load(&g_fails);
    printf("test_ssm (HW): %s (%d failures)\n",
           nf == 0 ? "PASS" : "FAIL", nf);
    return nf == 0 ? 0 : 1;
}
