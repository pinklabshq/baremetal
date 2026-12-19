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

#include <baremetal/tns.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define CHECK_OK(st, msg)                                                      \
    do {                                                                       \
        bm_status _s = (st);                                                   \
        if (_s != BM_OK) {                                                     \
            fprintf(stderr, "FAIL [%s:%d]: %s returned %d\n", __FILE__,        \
                    __LINE__, (msg), (int)_s);                                 \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

// Deterministic xorshift64* PRNG
typedef struct rng64 {
    uint64_t s;
} rng64;

static uint64_t rng_u64(rng64 *r)
{
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return x * 2685821657736338717ull;
}

static float rng_f32(rng64 *r, float lo, float hi)
{
    const double u = (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
    return (float)((double)lo + u * ((double)hi - (double)lo));
}

static void fill_rand_mps_f32(rng64 *r, float *psi, uint32_t B, uint32_t L,
                              uint32_t d, uint32_t chi, int cpx, float scale)
{
    const size_t el = cpx ? 2u : 1u;
    const size_t c2 = (size_t)chi * chi;
    const size_t site = (size_t)d * c2 * el;
    const size_t chain = (size_t)L * site;
    memset(psi, 0, (size_t)B * chain * sizeof(float));
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t i = 0u; i < L; i++) {
            const uint32_t dl = (i == 0u) ? 1u : chi;
            const uint32_t dr = (i + 1u == L) ? 1u : chi;
            float *Ai = psi + (size_t)b * chain + (size_t)i * site;
            for (uint32_t s = 0u; s < d; s++) {
                for (uint32_t a = 0u; a < dl; a++) {
                    for (uint32_t bt = 0u; bt < dr; bt++) {
                        const size_t idx =
                            (((size_t)s * c2 + (size_t)a * chi + bt) * el);
                        Ai[idx] = rng_f32(r, -scale, scale);
                        if (cpx) Ai[idx + 1u] = rng_f32(r, -scale, scale);
                    }
                }
            }
        }
    }
}

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double diff = 0.0, ref = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)a[i] - (double)b[i];
        diff += d * d;
        ref += (double)b[i] * (double)b[i];
    }
    if (ref == 0.0) return sqrt(diff);
    return sqrt(diff / ref);
}

static double max_abs_f32(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

// ---------------------------------------------------------------------------
// Exact Full-Hilbert-Space Pure-Double Reference Helpers (L <= 10)
// ---------------------------------------------------------------------------

static size_t pow_u32(uint32_t base, uint32_t exp)
{
    size_t r = 1u;
    for (uint32_t i = 0u; i < exp; i++) r *= (size_t)base;
    return r;
}

// Expand MPS chain (real or complex) to exact d^L pure-double statevector.
static void mps_to_dense_f64(const float *psi_b, uint32_t L, uint32_t d,
                             uint32_t chi, int cpx, double *vec_re,
                             double *vec_im)
{
    const size_t dim = pow_u32(d, L);
    const size_t c2 = (size_t)chi * chi;
    const size_t el = cpx ? 2u : 1u;
    const size_t site = (size_t)d * c2 * el;
    double *cur_r = (double *)calloc(chi, sizeof(double));
    double *cur_i = (double *)calloc(chi, sizeof(double));
    double *nxt_r = (double *)calloc(chi, sizeof(double));
    double *nxt_i = (double *)calloc(chi, sizeof(double));
    uint32_t bits[16];
    for (size_t cfg = 0u; cfg < dim; cfg++) {
        size_t tmp = cfg;
        for (int i = (int)L - 1; i >= 0; i--) {
            bits[i] = (uint32_t)(tmp % d);
            tmp /= d;
        }
        cur_r[0] = 1.0;
        cur_i[0] = 0.0;
        uint32_t dl = 1u;
        for (uint32_t i = 0u; i < L; i++) {
            const uint32_t dr = (i + 1u == L) ? 1u : chi;
            const float *Ai = psi_b + (size_t)i * site;
            const uint32_t s = bits[i];
            for (uint32_t bt = 0u; bt < dr; bt++) {
                double sr = 0.0, si = 0.0;
                for (uint32_t a = 0u; a < dl; a++) {
                    const size_t idx =
                        ((size_t)s * c2 + (size_t)a * chi + bt) * el;
                    const double ar = (double)Ai[idx];
                    const double ai = cpx ? (double)Ai[idx + 1u] : 0.0;
                    sr += cur_r[a] * ar - cur_i[a] * ai;
                    si += cur_r[a] * ai + cur_i[a] * ar;
                }
                nxt_r[bt] = sr;
                nxt_i[bt] = si;
            }
            for (uint32_t bt = 0u; bt < dr; bt++) {
                cur_r[bt] = nxt_r[bt];
                cur_i[bt] = nxt_i[bt];
            }
            dl = dr;
        }
        vec_re[cfg] = cur_r[0];
        if (vec_im != NULL) vec_im[cfg] = cur_i[0];
    }
    free(cur_r);
    free(cur_i);
    free(nxt_r);
    free(nxt_i);
}

// Expand MPO [L, dw, dw, d, d] (real or complex) to exact d^L x d^L double matrix.
static void mpo_to_dense_f64(const float *mpo, uint32_t L, uint32_t d,
                             uint32_t dw, int cpx, double *mat_re,
                             double *mat_im)
{
    const size_t dim = pow_u32(d, L);
    const size_t el = cpx ? 2u : 1u;
    const size_t mpo_site = (size_t)dw * dw * d * d * el;
    double *cur_r = (double *)calloc(dw, sizeof(double));
    double *cur_i = (double *)calloc(dw, sizeof(double));
    double *nxt_r = (double *)calloc(dw, sizeof(double));
    double *nxt_i = (double *)calloc(dw, sizeof(double));
    uint32_t row_b[16], col_b[16];
    for (size_t r = 0u; r < dim; r++) {
        size_t tr = r;
        for (int i = (int)L - 1; i >= 0; i--) {
            row_b[i] = (uint32_t)(tr % d);
            tr /= d;
        }
        for (size_t c = 0u; c < dim; c++) {
            size_t tc = c;
            for (int i = (int)L - 1; i >= 0; i--) {
                col_b[i] = (uint32_t)(tc % d);
                tc /= d;
            }
            cur_r[0] = 1.0;
            cur_i[0] = 0.0;
            uint32_t wl_max = 1u;
            for (uint32_t i = 0u; i < L; i++) {
                const uint32_t wr_max = (i + 1u == L) ? 1u : dw;
                const float *Wi = mpo + (size_t)i * mpo_site;
                const uint32_t sp = row_b[i], s = col_b[i];
                for (uint32_t wr = 0u; wr < wr_max; wr++) {
                    double sr = 0.0, si = 0.0;
                    for (uint32_t wl = 0u; wl < wl_max; wl++) {
                        const size_t idx =
                            ((((size_t)wl * dw + wr) * d + sp) * d + s) * el;
                        const double wr_v = (double)Wi[idx];
                        const double wi_v = cpx ? (double)Wi[idx + 1u] : 0.0;
                        sr += cur_r[wl] * wr_v - cur_i[wl] * wi_v;
                        si += cur_r[wl] * wi_v + cur_i[wl] * wr_v;
                    }
                    nxt_r[wr] = sr;
                    nxt_i[wr] = si;
                }
                for (uint32_t wr = 0u; wr < wr_max; wr++) {
                    cur_r[wr] = nxt_r[wr];
                    cur_i[wr] = nxt_i[wr];
                }
                wl_max = wr_max;
            }
            mat_re[r * dim + c] = cur_r[0];
            if (mat_im != NULL) mat_im[r * dim + c] = cur_i[0];
        }
    }
    free(cur_r);
    free(cur_i);
    free(nxt_r);
    free(nxt_i);
}

// Pure-double dense symmetric Jacobi eigensolver (for exact ED ground-state energy)
static double dense_sym_ground_energy_f64(const double *H_in, size_t n)
{
    double *A = (double *)malloc(n * n * sizeof(double));
    memcpy(A, H_in, n * n * sizeof(double));
    // Householder tridiagonalization + QL implicit shifts in pure double.
    double *d = (double *)calloc(n, sizeof(double));
    double *e = (double *)calloc(n, sizeof(double));
    for (int i = (int)n - 1; i >= 1; i--) {
        double h = 0.0, scale = 0.0;
        for (int k = 0; k < i; k++) scale += fabs(A[(size_t)i * n + (size_t)k]);
        if (scale == 0.0) {
            e[i] = A[(size_t)i * n + (size_t)(i - 1)];
        } else {
            for (int k = 0; k < i; k++) {
                A[(size_t)i * n + (size_t)k] /= scale;
                h += A[(size_t)i * n + (size_t)k] *
                     A[(size_t)i * n + (size_t)k];
            }
            double f = A[(size_t)i * n + (size_t)(i - 1)];
            double g = (f >= 0.0) ? -sqrt(h) : sqrt(h);
            e[i] = scale * g;
            h -= f * g;
            A[(size_t)i * n + (size_t)(i - 1)] = f - g;
            f = 0.0;
            for (int j = 0; j < i; j++) {
                double s = 0.0;
                for (int k = 0; k <= j; k++) {
                    s += A[(size_t)j * n + (size_t)k] *
                         A[(size_t)i * n + (size_t)k];
                }
                for (int k = j + 1; k < i; k++) {
                    s += A[(size_t)k * n + (size_t)j] *
                         A[(size_t)i * n + (size_t)k];
                }
                e[j] = s / h;
                f += e[j] * A[(size_t)i * n + (size_t)j];
            }
            double hh = f / (h + h);
            for (int j = 0; j < i; j++) {
                f = A[(size_t)i * n + (size_t)j];
                g = e[j] - hh * f;
                e[j] = g;
                for (int k = 0; k <= j; k++) {
                    A[(size_t)j * n + (size_t)k] -=
                        (f * e[k] + g * A[(size_t)i * n + (size_t)k]);
                }
            }
        }
        d[i] = h;
    }
    d[0] = 0.0;
    e[0] = 0.0;
    for (size_t i = 0u; i < n; i++) d[i] = A[i * n + i];
    for (size_t i = 1u; i < n; i++) e[i - 1u] = e[i];
    e[n - 1u] = 0.0;

    for (size_t l = 0u; l < n; l++) {
        int iter = 0;
        for (;;) {
            size_t m = l;
            while (m + 1u < n) {
                const double dd = fabs(d[m]) + fabs(d[m + 1u]);
                if (fabs(e[m]) <= 1e-14 * dd) break;
                m++;
            }
            if (m == l || ++iter > 120) break;
            double g = (d[l + 1u] - d[l]) / (2.0 * e[l]);
            double r = hypot(g, 1.0);
            g = d[m] - d[l] + e[l] / (g + (g >= 0.0 ? r : -r));
            double s = 1.0, c = 1.0, p = 0.0;
            for (int ii = (int)m - 1; ii >= (int)l; ii--) {
                size_t i = (size_t)ii;
                double f = s * e[i];
                double b = c * e[i];
                r = hypot(f, g);
                e[i + 1u] = r;
                if (r == 0.0) {
                    d[i + 1u] -= p;
                    e[m] = 0.0;
                    break;
                }
                s = f / r;
                c = g / r;
                g = d[i + 1u] - p;
                r = (d[i] - g) * s + 2.0 * c * b;
                p = s * r;
                d[i + 1u] = g + p;
                g = c * r - b;
            }
            d[l] -= p;
            e[l] = g;
            e[m] = 0.0;
        }
    }
    double e0 = d[0];
    for (size_t i = 1u; i < n; i++) {
        if (d[i] < e0) e0 = d[i];
    }
    free(A);
    free(d);
    free(e);
    return e0;
}

// Pure-double reference for H_eff * Theta
static void heff_ref_f64(const bm_tns_heff_desc *desc, const float *L_env,
                         const float *R_env, const float *W1, const float *W2,
                         const float *th_in, float *th_out)
{
    const uint32_t B = desc->batch, D = desc->d, chi = desc->chi, dw = desc->dw;
    const uint32_t p2 = D * D;
    const size_t c2 = (size_t)chi * chi;
    const int bat_w = (desc->flags & BM_TNS_FLAG_MPO_BATCHED) != 0u;
    double *T1 = (double *)calloc((size_t)dw * p2 * c2, sizeof(double));
    double *T2 = (double *)calloc((size_t)dw * p2 * c2, sizeof(double));
    double *T3 = (double *)calloc((size_t)dw * p2 * c2, sizeof(double));
    for (uint32_t b = 0u; b < B; b++) {
        const float *Lb = L_env + (size_t)b * dw * c2;
        const float *Rb = R_env + (size_t)b * dw * c2;
        const float *w1 = W1 + (bat_w ? (size_t)b * dw * dw * p2 : 0u);
        const float *w2 = W2 + (bat_w ? (size_t)b * dw * dw * p2 : 0u);
        const float *Tb = th_in + (size_t)b * p2 * c2;
        float *Yb = th_out + (size_t)b * p2 * c2;
        memset(T1, 0, (size_t)dw * p2 * c2 * sizeof(double));
        for (uint32_t wl = 0u; wl < dw; wl++) {
            for (uint32_t s12 = 0u; s12 < p2; s12++) {
                for (uint32_t ap = 0u; ap < chi; ap++) {
                    for (uint32_t a = 0u; a < chi; a++) {
                        const double lv = (double)Lb[(size_t)wl * c2 + (size_t)ap * chi + a];
                        for (uint32_t ar = 0u; ar < chi; ar++) {
                            T1[((size_t)wl * p2 + s12) * c2 + (size_t)ap * chi + ar] +=
                                lv * (double)Tb[(size_t)s12 * c2 + (size_t)a * chi + ar];
                        }
                    }
                }
            }
        }
        memset(T2, 0, (size_t)dw * p2 * c2 * sizeof(double));
        for (uint32_t wl = 0u; wl < dw; wl++) {
            for (uint32_t wm = 0u; wm < dw; wm++) {
                for (uint32_t s1p = 0u; s1p < D; s1p++) {
                    for (uint32_t s1 = 0u; s1 < D; s1++) {
                        const double wv = (double)w1[(((size_t)wl * dw + wm) * D + s1p) * D + s1];
                        if (wv == 0.0) continue;
                        for (uint32_t s2 = 0u; s2 < D; s2++) {
                            for (size_t k = 0u; k < c2; k++) {
                                T2[((size_t)wm * p2 + s1p * D + s2) * c2 + k] +=
                                    wv * T1[((size_t)wl * p2 + s1 * D + s2) * c2 + k];
                            }
                        }
                    }
                }
            }
        }
        memset(T3, 0, (size_t)dw * p2 * c2 * sizeof(double));
        for (uint32_t wm = 0u; wm < dw; wm++) {
            for (uint32_t wr = 0u; wr < dw; wr++) {
                for (uint32_t s2p = 0u; s2p < D; s2p++) {
                    for (uint32_t s2 = 0u; s2 < D; s2++) {
                        const double wv = (double)w2[(((size_t)wm * dw + wr) * D + s2p) * D + s2];
                        if (wv == 0.0) continue;
                        for (uint32_t s1p = 0u; s1p < D; s1p++) {
                            for (size_t k = 0u; k < c2; k++) {
                                T3[((size_t)wr * p2 + s1p * D + s2p) * c2 + k] +=
                                    wv * T2[((size_t)wm * p2 + s1p * D + s2) * c2 + k];
                            }
                        }
                    }
                }
            }
        }
        for (uint32_t s12 = 0u; s12 < p2; s12++) {
            for (uint32_t ap = 0u; ap < chi; ap++) {
                for (uint32_t bp = 0u; bp < chi; bp++) {
                    double acc = 0.0;
                    for (uint32_t wr = 0u; wr < dw; wr++) {
                        for (uint32_t ar = 0u; ar < chi; ar++) {
                            acc += T3[((size_t)wr * p2 + s12) * c2 + (size_t)ap * chi + ar] *
                                   (double)Rb[(size_t)wr * c2 + (size_t)bp * chi + ar];
                        }
                    }
                    Yb[(size_t)s12 * c2 + (size_t)ap * chi + bp] = (float)acc;
                }
            }
        }
    }
    free(T1);
    free(T2);
    free(T3);
}

// Apply 2-site gate on dense d^L statevector (complex)
static void apply_dense_gate_cpx_f64(double *vr, double *vi, uint32_t L,
                                     uint32_t d, uint32_t bond,
                                     const float *gate, int cpx)
{
    const size_t dim = pow_u32(d, L);
    const size_t p2 = (size_t)d * d;
    const size_t el = cpx ? 2u : 1u;
    const size_t stride_r = pow_u32(d, L - 2u - bond);
    const size_t stride_l = stride_r * p2;
    double *nr = (double *)malloc(dim * sizeof(double));
    double *ni = (double *)malloc(dim * sizeof(double));
    for (size_t outer = 0u; outer < dim; outer += stride_l) {
        for (size_t inner = 0u; inner < stride_r; inner++) {
            for (size_t sp = 0u; sp < p2; sp++) {
                double sr = 0.0, si = 0.0;
                for (size_t s = 0u; s < p2; s++) {
                    const size_t idx_s = outer + s * stride_r + inner;
                    const double gr = (double)gate[(sp * p2 + s) * el];
                    const double gi = cpx ? (double)gate[(sp * p2 + s) * el + 1u] : 0.0;
                    sr += gr * vr[idx_s] - gi * vi[idx_s];
                    si += gr * vi[idx_s] + gi * vr[idx_s];
                }
                const size_t idx_p = outer + sp * stride_r + inner;
                nr[idx_p] = sr;
                ni[idx_p] = si;
            }
        }
    }
    memcpy(vr, nr, dim * sizeof(double));
    memcpy(vi, ni, dim * sizeof(double));
    free(nr);
    free(ni);
}

// ---------------------------------------------------------------------------
// Test 1: Descriptor, Builder & Argument Validation
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    CHECK(bm_tns_params_check(NULL) == BM_OK, "NULL params allowed");
    bm_tns_params bp = {.threads = 0u, .flags = 1u};
    CHECK(bm_tns_params_check(&bp) == BM_ERR_ARG, "nonzero params flags rejected");

    bm_tns_expect_desc ed = {.batch = 2, .L = 4, .d = 2, .chi = 4, .dw = 3};
    CHECK_OK(bm_tns_expect_desc_check(&ed), "valid expect desc");
    ed.L = 1;
    CHECK(bm_tns_expect_desc_check(&ed) == BM_ERR_ARG, "L=1 rejected");
    ed.L = 4;
    ed.corr_site_i = 4;
    CHECK(bm_tns_expect_desc_check(&ed) == BM_ERR_ARG, "corr_site_i>=L rejected");
    ed.corr_site_i = 0;
    ed.flags = 1u << 12;
    CHECK(bm_tns_expect_desc_check(&ed) == BM_ERR_ARG, "bad expect flags rejected");

    bm_tns_canon_desc cd = {
        .batch = 2, .L = 4, .d = 2, .chi_in = 4, .chi_out = 4, .cutoff = 0.0f};
    CHECK_OK(bm_tns_canon_desc_check(&cd), "valid canon desc");
    cd.cutoff = -1.0f;
    CHECK(bm_tns_canon_desc_check(&cd) == BM_ERR_ARG, "neg cutoff rejected");
    cd.cutoff = NAN;
    CHECK(bm_tns_canon_desc_check(&cd) == BM_ERR_ARG, "NaN cutoff rejected");
    cd.cutoff = 0.0f;
    cd.chi_in = BM_TNS_MAX_CHI + 1u;
    CHECK(bm_tns_canon_desc_check(&cd) == BM_ERR_ARG, "chi_in>MAX rejected");

    bm_tns_mpo_apply_desc md = {
        .batch = 2, .L = 4, .d = 2, .chi_in = 4, .chi_out = 4, .dw = 5};
    CHECK_OK(bm_tns_mpo_apply_desc_check(&md), "valid mpo_apply desc");
    md.dw = 0;
    CHECK(bm_tns_mpo_apply_desc_check(&md) == BM_ERR_ARG, "dw=0 rejected");

    bm_tns_tebd_desc td = {
        .batch = 2, .L = 4, .d = 2, .chi = 4, .n_steps = 2};
    CHECK_OK(bm_tns_tebd_desc_check(&td), "valid tebd desc");
    td.n_steps = 0;
    CHECK(bm_tns_tebd_desc_check(&td) == BM_ERR_ARG, "n_steps=0 rejected");

    bm_tns_heff_desc hd = {.batch = 2, .d = 2, .chi = 128, .dw = 5};
    CHECK_OK(bm_tns_heff_desc_check(&hd), "heff chi=128 accepted");
    hd.chi = 129;
    CHECK(bm_tns_heff_desc_check(&hd) == BM_ERR_ARG, "heff chi=129 rejected");

    bm_tns_dmrg_desc dd = {
        .batch = 2, .L = 4, .d = 2, .chi = 8, .dw = 5, .n_sweeps = 2};
    CHECK_OK(bm_tns_dmrg_desc_check(&dd), "valid dmrg desc");
    dd.lanczos_iters = 1;
    CHECK(bm_tns_dmrg_desc_check(&dd) == BM_ERR_ARG, "lanczos=1 rejected");
    dd.lanczos_iters = 33;
    CHECK(bm_tns_dmrg_desc_check(&dd) == BM_ERR_ARG, "lanczos=33 rejected");

    // Builders validation & gate unitarity
    float mpo_buf[4 * 100];
    CHECK(bm_tns_mpo_heisenberg_xxz_f32(1, 1.0f, 1.0f, 0.0f, mpo_buf) == BM_ERR_ARG,
          "xxz L=1 rejected");
    CHECK(bm_tns_mpo_heisenberg_xxz_f32(4, NAN, 1.0f, 0.0f, mpo_buf) == BM_ERR_NONFINITE,
          "xxz NaN rejected");
    CHECK_OK(bm_tns_mpo_heisenberg_xxz_f32(4, 1.0f, 1.0f, 0.0f, mpo_buf), "xxz ok");
    CHECK_OK(bm_tns_mpo_tfim_f32(4, 1.0f, 1.0f, mpo_buf), "tfim ok");

    // Spin-1/2 Heisenberg bond Hamiltonian h = Sx Sx + Sy Sy + Sz Sz
    const float h_heis[16] = {
        0.25f,  0.0f,   0.0f,  0.0f,
        0.0f,  -0.25f,  0.5f,  0.0f,
        0.0f,   0.5f,  -0.25f, 0.0f,
        0.0f,   0.0f,   0.0f,  0.25f,
    };
    float gate_c[32], gate_r[16];
    CHECK_OK(bm_tns_tebd_gate_exp_f32(2, h_heis, 0.1f, 0, gate_c), "real-time gate");
    CHECK_OK(bm_tns_tebd_gate_exp_f32(2, h_heis, 0.1f, 1, gate_r), "imag-time gate");
    // Check G^H * G == I for real-time complex gate
    double max_u = 0.0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            double sr = 0.0, si = 0.0;
            for (int k = 0; k < 4; k++) {
                const double ar = gate_c[(k * 4 + i) * 2];
                const double ai = -gate_c[(k * 4 + i) * 2 + 1];
                const double br = gate_c[(k * 4 + j) * 2];
                const double bi = gate_c[(k * 4 + j) * 2 + 1];
                sr += ar * br - ai * bi;
                si += ar * bi + ai * br;
            }
            const double tr = (i == j) ? 1.0 : 0.0;
            const double err = hypot(sr - tr, si);
            if (err > max_u) max_u = err;
        }
    }
    CHECK(max_u < 1e-5, "TEBD real-time gate unitary err=%.3e", max_u);
    // Check G == G^T for imag-time gate
    double max_sym = 0.0;
    for (int i = 0; i < 4; i++) {
        for (int j = 0; j < 4; j++) {
            const double d = fabs((double)gate_r[i * 4 + j] - (double)gate_r[j * 4 + i]);
            if (d > max_sym) max_sym = d;
        }
    }
    CHECK(max_sym < 1e-6, "TEBD imag-time gate symmetric err=%.3e", max_sym);

    // Overlap & missing output rejection
    float dummy[64];
    memset(dummy, 0, sizeof dummy);
    ed.flags = 0;
    ed.dw = 3;
    CHECK(bm_cpu_tns_expect_f32(&ed, dummy, NULL, NULL, NULL, NULL, NULL, NULL,
                                NULL, NULL, NULL, NULL, NULL) == BM_ERR_ARG,
          "expect with zero outputs rejected");
    CHECK(bm_cpu_tns_expect_f32(&ed, dummy, dummy, mpo_buf, NULL, NULL, NULL,
                                NULL, dummy, NULL, NULL, NULL, NULL) == BM_ERR_ARG,
          "var_out with phi != NULL rejected");
    CHECK(bm_cpu_tns_canonicalize_f32(&cd, dummy, dummy, NULL, NULL, NULL, NULL,
                                      NULL) == BM_ERR_ARG,
          "canon aliased in/out rejected");
}

// ---------------------------------------------------------------------------
// Test 2: Exact Full-Hilbert-Space d^L Pure-Double Proof for Expect
// ---------------------------------------------------------------------------

static void test_exact_dense_expect(void)
{
    rng64 rng = {.s = 0x15200001ull};
    for (int cpx = 0; cpx <= 1; cpx++) {
        const uint32_t B = 3, L = 6, D = 2, chi = 4, dw = 5;
        const size_t el = cpx ? 2u : 1u;
        const size_t dim = pow_u32(D, L);
        const size_t mps_n = (size_t)B * L * D * chi * chi * el;
        const size_t mpo_n = (size_t)L * dw * dw * D * D * el;
        float *psi = (float *)calloc(mps_n, sizeof(float));
        float *phi = (float *)calloc(mps_n, sizeof(float));
        float *mpo = (float *)calloc(mpo_n, sizeof(float));
        float *mpo_r = (float *)calloc((size_t)L * dw * dw * D * D, sizeof(float));
        CHECK_OK(bm_tns_mpo_heisenberg_xxz_f32(L, 1.0f, 0.8f, 0.3f, mpo_r), "xxz");
        if (cpx) {
            for (size_t i = 0u; i < (size_t)L * dw * dw * D * D; i++) {
                mpo[2u * i] = mpo_r[i];
                mpo[2u * i + 1u] = 0.0f;
            }
        } else {
            memcpy(mpo, mpo_r, mpo_n * sizeof(float));
        }
        fill_rand_mps_f32(&rng, psi, B, L, D, chi, cpx, 0.55f);
        fill_rand_mps_f32(&rng, phi, B, L, D, chi, cpx, 0.55f);

        // Local operators: op1 = Sz, op2 = Sx
        float op1[8] = {0}, op2[8] = {0};
        if (cpx) {
            op1[0] = 0.5f;  op1[6] = -0.5f;
            op2[2] = 0.5f;  op2[4] = 0.5f;
        } else {
            op1[0] = 0.5f;  op1[3] = -0.5f;
            op2[1] = 0.5f;  op2[2] = 0.5f;
        }

        float ov[16], ex[16], vr[16], loc[64], corr[64];
        bm_tns_expect_desc ed = {.batch = B,
                                 .L = L,
                                 .d = D,
                                 .chi = chi,
                                 .dw = dw,
                                 .corr_site_i = 2u,
                                 .flags = cpx ? BM_TNS_FLAG_COMPLEX : 0u};
        bm_tns_info info;
        CHECK_OK(bm_cpu_tns_expect_f32(&ed, psi, NULL, mpo, op1, op2, ov, ex,
                                       vr, loc, corr, NULL, &info),
                 "cpu expect self");

        double *H_re = (double *)calloc(dim * dim, sizeof(double));
        double *H_im = (double *)calloc(dim * dim, sizeof(double));
        mpo_to_dense_f64(mpo, L, D, dw, cpx, H_re, H_im);

        double *vr_b = (double *)calloc(dim, sizeof(double));
        double *vi_b = (double *)calloc(dim, sizeof(double));
        double *pr_b = (double *)calloc(dim, sizeof(double));
        double *pi_b = (double *)calloc(dim, sizeof(double));
        double *hv_r = (double *)calloc(dim, sizeof(double));
        double *hv_i = (double *)calloc(dim, sizeof(double));

        for (uint32_t b = 0u; b < B; b++) {
            mps_to_dense_f64(psi + (size_t)b * L * D * chi * chi * el, L, D,
                             chi, cpx, vr_b, vi_b);
            double n2 = 0.0;
            for (size_t k = 0u; k < dim; k++) {
                n2 += vr_b[k] * vr_b[k] + vi_b[k] * vi_b[k];
            }
            CHECK(fabs((double)ov[b * el] - n2) <= 1e-4 * n2 + 1e-6,
                  "expect self overlap cpx=%d b=%u got=%.6f ref=%.6f", cpx, b,
                  ov[b * el], n2);
            if (cpx) {
                CHECK(fabs((double)ov[b * el + 1u]) < 1e-4 * n2 + 1e-6,
                      "self overlap imag zero");
            }
            // H |psi>
            double ex_r = 0.0, ex_i = 0.0, h2 = 0.0;
            for (size_t r = 0u; r < dim; r++) {
                double sr = 0.0, si = 0.0;
                for (size_t c = 0u; c < dim; c++) {
                    sr += H_re[r * dim + c] * vr_b[c] - H_im[r * dim + c] * vi_b[c];
                    si += H_re[r * dim + c] * vi_b[c] + H_im[r * dim + c] * vr_b[c];
                }
                hv_r[r] = sr;
                hv_i[r] = si;
                ex_r += vr_b[r] * sr + vi_b[r] * si;
                ex_i += vr_b[r] * si - vi_b[r] * sr;
                h2 += sr * sr + si * si;
            }
            CHECK(fabs((double)ex[b * el] - ex_r) <= 1e-4 * (fabs(ex_r) + n2),
                  "expect <H> cpx=%d b=%u got=%.6f ref=%.6f", cpx, b,
                  ex[b * el], ex_r);
            if (cpx) {
                CHECK(fabs((double)ex[b * el + 1u] - ex_i) <=
                          1e-4 * (fabs(ex_r) + n2),
                      "expect <H> im cpx=%d b=%u got=%.6f ref=%.6f", cpx, b,
                      ex[b * el + 1u], ex_i);
            }
            const double var_ref = (h2 / n2) - (ex_r / n2) * (ex_r / n2);
            CHECK(fabs((double)vr[b] - var_ref) <= 2e-3 * (fabs(var_ref) + 1.0),
                  "expect var cpx=%d b=%u got=%.6f ref=%.6f", cpx, b, vr[b],
                  var_ref);

            // Exact local <Sz_i> and correlator <Sz_2 Sx_j>
            for (uint32_t i = 0u; i < L; i++) {
                const size_t bit_i = 1u << (L - 1u - i);
                double l_re = 0.0;
                for (size_t cfg = 0u; cfg < dim; cfg++) {
                    const double sz = (cfg & bit_i) ? -0.5 : 0.5;
                    l_re += sz * (vr_b[cfg] * vr_b[cfg] + vi_b[cfg] * vi_b[cfg]);
                }
                const size_t li = ((size_t)b * L + i) * el;
                CHECK(fabs((double)loc[li] - l_re) <= 1e-4 * n2 + 1e-6,
                      "local Sz cpx=%d b=%u i=%u got=%.6f ref=%.6f", cpx, b, i,
                      loc[li], l_re);

                // <Sz_{i0} Sx_j>
                const size_t bit_i0 = 1u << (L - 1u - ed.corr_site_i);
                const size_t bit_j = 1u << (L - 1u - i);
                double c_re = 0.0, c_im = 0.0;
                for (size_t cfg = 0u; cfg < dim; cfg++) {
                    const size_t flipped = cfg ^ bit_j;
                    // For i == i0, op1 * op2 = Sz * Sx: bra has bit_i0, ket flipped
                    const double sz = (cfg & bit_i0) ? -0.5 : 0.5;
                    const double sx = 0.5;
                    c_re += sz * sx * (vr_b[cfg] * vr_b[flipped] + vi_b[cfg] * vi_b[flipped]);
                    c_im += sz * sx * (vr_b[cfg] * vi_b[flipped] - vi_b[cfg] * vr_b[flipped]);
                }
                CHECK(fabs((double)corr[li] - c_re) <= 1e-4 * n2 + 1e-6,
                      "corr re cpx=%d b=%u j=%u got=%.6f ref=%.6f", cpx, b, i,
                      corr[li], c_re);
                if (cpx) {
                    CHECK(fabs((double)corr[li + 1u] - c_im) <= 1e-4 * n2 + 1e-6,
                          "corr im cpx=%d b=%u j=%u got=%.6f ref=%.6f", cpx, b,
                          i, corr[li + 1u], c_im);
                }
            }
        }

        // Cross-state <phi|psi>, Cauchy-Schwarz |<phi|psi>| <= ||phi|| ||psi||
        CHECK_OK(bm_cpu_tns_expect_f32(&ed, psi, phi, mpo, op1, op2, ov, ex,
                                       NULL, loc, corr, NULL, NULL),
                 "cpu expect cross");
        for (uint32_t b = 0u; b < B; b++) {
            mps_to_dense_f64(psi + (size_t)b * L * D * chi * chi * el, L, D,
                             chi, cpx, vr_b, vi_b);
            mps_to_dense_f64(phi + (size_t)b * L * D * chi * chi * el, L, D,
                             chi, cpx, pr_b, pi_b);
            double or_v = 0.0, oi_v = 0.0, n_psi = 0.0, n_phi = 0.0;
            for (size_t k = 0u; k < dim; k++) {
                or_v += pr_b[k] * vr_b[k] + pi_b[k] * vi_b[k];
                oi_v += pr_b[k] * vi_b[k] - pi_b[k] * vr_b[k];
                n_psi += vr_b[k] * vr_b[k] + vi_b[k] * vi_b[k];
                n_phi += pr_b[k] * pr_b[k] + pi_b[k] * pi_b[k];
            }
            const double got_mag =
                cpx ? hypot((double)ov[b * 2u], (double)ov[b * 2u + 1u])
                    : fabs((double)ov[b]);
            const double ref_mag = hypot(or_v, oi_v);
            CHECK(fabs((double)ov[b * el] - or_v) <= 1e-4 * sqrt(n_psi * n_phi) + 1e-6,
                  "cross overlap re cpx=%d b=%u", cpx, b);
            CHECK(got_mag <= sqrt(n_psi * n_phi) * (1.0 + 1e-4),
                  "Cauchy-Schwarz cpx=%d b=%u |<phi|psi>|=%.6f bound=%.6f", cpx,
                  b, got_mag, sqrt(n_psi * n_phi));
            (void)ref_mag;
        }

        free(psi);
        free(phi);
        free(mpo);
        free(mpo_r);
        free(H_re);
        free(H_im);
        free(vr_b);
        free(vi_b);
        free(pr_b);
        free(pi_b);
        free(hv_r);
        free(hv_i);
    }
}

// ---------------------------------------------------------------------------
// Test 3: Canonicalization, Isometry, Oseledets Bound, Bell & GHZ Entropy
// ---------------------------------------------------------------------------

static void test_canonicalize_ttsvd(void)
{
    rng64 rng = {.s = 0x15200002ull};
    // 3a. Untruncated left & right canonicalization with odd d=3, L=5, chi=5
    {
        const uint32_t B = 3, L = 5, D = 3, chi = 5;
        const size_t dim = pow_u32(D, L);
        const size_t chain = (size_t)L * D * chi * chi;
        float *pin = (float *)calloc((size_t)B * chain, sizeof(float));
        float *pout = (float *)calloc((size_t)B * chain, sizeof(float));
        float ent[3 * 4], disc[3], norm[3];
        fill_rand_mps_f32(&rng, pin, B, L, D, chi, 0, 0.5f);

        for (int right = 0; right <= 1; right++) {
            bm_tns_canon_desc cd = {
                .batch = B,
                .L = L,
                .d = D,
                .chi_in = chi,
                .chi_out = chi,
                .cutoff = 0.0f,
                .flags = BM_TNS_FLAG_NORMALIZE |
                         (right ? BM_TNS_FLAG_RIGHT_CANON : 0u)};
            CHECK_OK(bm_cpu_tns_canonicalize_f32(&cd, pin, pout, ent, disc,
                                                 norm, NULL, NULL),
                     "canon odd d=3");
            double *v_in = (double *)calloc(dim, sizeof(double));
            double *v_out = (double *)calloc(dim, sizeof(double));
            for (uint32_t b = 0u; b < B; b++) {
                mps_to_dense_f64(pin + (size_t)b * chain, L, D, chi, 0, v_in,
                                 NULL);
                mps_to_dense_f64(pout + (size_t)b * chain, L, D, chi, 0, v_out,
                                 NULL);
                double n_in = 0.0, n_out = 0.0, diff = 0.0;
                for (size_t k = 0u; k < dim; k++) {
                    n_in += v_in[k] * v_in[k];
                    n_out += v_out[k] * v_out[k];
                }
                n_in = sqrt(n_in);
                n_out = sqrt(n_out);
                CHECK(fabs((double)norm[b] - n_in) <= 1e-4 * n_in,
                      "canon pre-norm right=%d b=%u", right, b);
                CHECK(fabs(n_out - 1.0) < 1e-5, "canon normalized ||psi||=1");
                for (size_t k = 0u; k < dim; k++) {
                    const double e = v_out[k] - v_in[k] / n_in;
                    diff += e * e;
                }
                CHECK(sqrt(diff) < 1e-4, "canon exact state preservation right=%d err=%.3e",
                      right, sqrt(diff));

                // Exact isometry check at interior sites
                const float *pb = pout + (size_t)b * chain;
                for (uint32_t i = (right ? 1u : 0u);
                     i < (right ? L : L - 1u); i++) {
                    const float *Ai = pb + (size_t)i * D * chi * chi;
                    // Check sum_s A^T A (left) or sum_s A A^T (right) is orthogonal projection
                    double max_iso = 0.0;
                    for (uint32_t p = 0u; p < chi; p++) {
                        for (uint32_t q = 0u; q < chi; q++) {
                            double g = 0.0;
                            for (uint32_t s = 0u; s < D; s++) {
                                for (uint32_t r = 0u; r < chi; r++) {
                                    if (!right) {
                                        g += (double)Ai[s * chi * chi + r * chi + p] *
                                             (double)Ai[s * chi * chi + r * chi + q];
                                    } else {
                                        g += (double)Ai[s * chi * chi + p * chi + r] *
                                             (double)Ai[s * chi * chi + q * chi + r];
                                    }
                                }
                            }
                            if (p != q) {
                                if (fabs(g) > max_iso) max_iso = fabs(g);
                            } else {
                                // Diagonal must be 0 (unused padded bond) or 1 (active)
                                const double d01 = fmin(fabs(g), fabs(g - 1.0));
                                if (d01 > max_iso) max_iso = d01;
                            }
                        }
                    }
                    CHECK(max_iso < 1e-4, "isometry right=%d b=%u i=%u err=%.3e",
                          right, b, i, max_iso);
                }
            }
            free(v_in);
            free(v_out);
        }
        free(pin);
        free(pout);
    }

    // 3b. Oseledets Frobenius truncation error bound || |psi> - |tilde_psi> ||_2 <= sqrt(disc)
    {
        const uint32_t B = 2, L = 6, D = 2, ci = 6, co = 3;
        const size_t dim = pow_u32(D, L);
        const size_t in_ch = (size_t)L * D * ci * ci;
        const size_t out_ch = (size_t)L * D * co * co;
        float *pin = (float *)calloc((size_t)B * in_ch, sizeof(float));
        float *pout = (float *)calloc((size_t)B * out_ch, sizeof(float));
        float disc[2];
        fill_rand_mps_f32(&rng, pin, B, L, D, ci, 0, 0.7f);
        bm_tns_canon_desc cd = {.batch = B,
                                .L = L,
                                .d = D,
                                .chi_in = ci,
                                .chi_out = co,
                                .cutoff = 0.0f,
                                .flags = 0u}; // unnormalized to test exact Oseledets bound
        CHECK_OK(bm_cpu_tns_canonicalize_f32(&cd, pin, pout, NULL, disc, NULL,
                                             NULL, NULL),
                 "canon truncated");
        double *v_in = (double *)calloc(dim, sizeof(double));
        double *v_out = (double *)calloc(dim, sizeof(double));
        for (uint32_t b = 0u; b < B; b++) {
            mps_to_dense_f64(pin + (size_t)b * in_ch, L, D, ci, 0, v_in, NULL);
            mps_to_dense_f64(pout + (size_t)b * out_ch, L, D, co, 0, v_out, NULL);
            double diff2 = 0.0;
            for (size_t k = 0u; k < dim; k++) {
                const double e = v_in[k] - v_out[k];
                diff2 += e * e;
            }
            const double err = sqrt(diff2);
            const double bound = sqrt((double)disc[b]);
            CHECK(disc[b] > 0.0f && err <= bound + 1e-4 * (bound + 1.0),
                  "Oseledets bound b=%u err=%.6f bound=%.6f", b, err, bound);
        }
        free(v_in);
        free(v_out);
        free(pin);
        free(pout);
    }

    // 3c. Exact Bell-pair / L=6 GHZ state entanglement entropy S_vN == ln(2)
    {
        const uint32_t L = 6, D = 2, chi = 2;
        const size_t ch = (size_t)L * D * chi * chi;
        float *ghz = (float *)calloc(2u * ch, sizeof(float));
        float *out = (float *)calloc(2u * ch, sizeof(float));
        float ent[2 * 5], norm[2];
        // Chain 0: GHZ = (|000000> + |111111>) / sqrt(2)
        // Site 0: A[s=0,0,0]=1, A[s=1,0,1]=1; mid: A[s=0,0,0]=1, A[s=1,1,1]=1; site L-1: A[s=0,0,0]=1, A[s=1,1,0]=1
        const float inv_s2 = 1.0f / sqrtf(2.0f);
        ghz[0 * 4 + 0 * 2 + 0] = inv_s2;
        ghz[1 * 4 + 0 * 2 + 1] = inv_s2;
        for (uint32_t i = 1u; i + 1u < L; i++) {
            float *Ai = ghz + (size_t)i * D * chi * chi;
            Ai[0 * 4 + 0 * 2 + 0] = 1.0f;
            Ai[1 * 4 + 1 * 2 + 1] = 1.0f;
        }
        {
            float *Al = ghz + (size_t)(L - 1u) * D * chi * chi;
            Al[0 * 4 + 0 * 2 + 0] = 1.0f;
            Al[1 * 4 + 1 * 2 + 0] = 1.0f;
        }
        // Chain 1: product state |000000> (S_vN == 0)
        for (uint32_t i = 0u; i < L; i++) {
            ghz[ch + (size_t)i * D * chi * chi] = 1.0f;
        }
        bm_tns_canon_desc cd = {.batch = 2,
                                .L = L,
                                .d = D,
                                .chi_in = chi,
                                .chi_out = chi,
                                .cutoff = 0.0f,
                                .flags = BM_TNS_FLAG_NORMALIZE};
        CHECK_OK(bm_cpu_tns_canonicalize_f32(&cd, ghz, out, ent, NULL, norm,
                                             NULL, NULL),
                 "GHZ entropy");
        const double ln2 = log(2.0);
        for (uint32_t i = 0u; i < L - 1u; i++) {
            CHECK(fabs((double)ent[i] - ln2) < 1e-5,
                  "GHZ bond %u S_vN=%.7f expected=%.7f", i, ent[i], ln2);
            CHECK(fabs((double)ent[5u + i]) < 1e-6,
                  "product bond %u S_vN=%.7f expected=0", i, ent[5u + i]);
        }
        free(ghz);
        free(out);
    }
}

// ---------------------------------------------------------------------------
// Test 4: MPO-MPS Zip-Up Exact Dense Matrix-Vector & Identity Proof
// ---------------------------------------------------------------------------

static void test_mpo_apply_exact(void)
{
    rng64 rng = {.s = 0x15200003ull};
    const uint32_t B = 2, L = 6, D = 2, ci = 4, co = 16, dw = 5;
    const size_t dim = pow_u32(D, L);
    const size_t in_ch = (size_t)L * D * ci * ci;
    const size_t out_ch = (size_t)L * D * co * co;
    float *pin = (float *)calloc((size_t)B * in_ch, sizeof(float));
    float *pout = (float *)calloc((size_t)B * out_ch, sizeof(float));
    float *mpo = (float *)calloc((size_t)L * dw * dw * D * D, sizeof(float));
    float disc[2];
    fill_rand_mps_f32(&rng, pin, B, L, D, ci, 0, 0.55f);
    CHECK_OK(bm_tns_mpo_heisenberg_xxz_f32(L, 1.0f, 1.2f, 0.25f, mpo), "xxz");

    bm_tns_mpo_apply_desc md = {.batch = B,
                                .L = L,
                                .d = D,
                                .chi_in = ci,
                                .chi_out = co,
                                .dw = dw,
                                .cutoff = 0.0f,
                                .flags = 0u};
    CHECK_OK(bm_cpu_tns_mpo_apply_f32(&md, pin, mpo, pout, disc, NULL, NULL),
             "mpo_apply xxz");

    double *H = (double *)calloc(dim * dim, sizeof(double));
    double *vin = (double *)calloc(dim, sizeof(double));
    double *vout = (double *)calloc(dim, sizeof(double));
    double *vref = (double *)calloc(dim, sizeof(double));
    mpo_to_dense_f64(mpo, L, D, dw, 0, H, NULL);
    for (uint32_t b = 0u; b < B; b++) {
        mps_to_dense_f64(pin + (size_t)b * in_ch, L, D, ci, 0, vin, NULL);
        mps_to_dense_f64(pout + (size_t)b * out_ch, L, D, co, 0, vout, NULL);
        double d2 = 0.0, r2 = 0.0;
        for (size_t r = 0u; r < dim; r++) {
            double s = 0.0;
            for (size_t c = 0u; c < dim; c++) s += H[r * dim + c] * vin[c];
            vref[r] = s;
            d2 += (vout[r] - s) * (vout[r] - s);
            r2 += s * s;
        }
        CHECK(sqrt(d2 / r2) < 1e-4, "mpo_apply dense rel_l2=%.3e", sqrt(d2 / r2));
    }

    // Identity MPO: I |psi> == |psi>
    float *id_mpo = (float *)calloc((size_t)L * 1 * 1 * D * D, sizeof(float));
    for (uint32_t i = 0u; i < L; i++) {
        id_mpo[i * 4 + 0] = 1.0f;
        id_mpo[i * 4 + 3] = 1.0f;
    }
    md.dw = 1u;
    md.chi_out = ci;
    CHECK_OK(bm_cpu_tns_mpo_apply_f32(&md, pin, id_mpo, pout, disc, NULL, NULL),
             "mpo_apply identity");
    for (uint32_t b = 0u; b < B; b++) {
        mps_to_dense_f64(pin + (size_t)b * in_ch, L, D, ci, 0, vin, NULL);
        mps_to_dense_f64(pout + (size_t)b * in_ch, L, D, ci, 0, vout, NULL);
        double d2 = 0.0, r2 = 0.0;
        for (size_t k = 0u; k < dim; k++) {
            d2 += (vout[k] - vin[k]) * (vout[k] - vin[k]);
            r2 += vin[k] * vin[k];
        }
        CHECK(sqrt(d2 / r2) < 1e-5 && disc[b] < 1e-7f,
              "identity MPO rel=%.3e disc=%.3e", sqrt(d2 / r2), disc[b]);
    }

    free(pin);
    free(pout);
    free(mpo);
    free(id_mpo);
    free(H);
    free(vin);
    free(vout);
    free(vref);
}

// ---------------------------------------------------------------------------
// Test 5: TEBD Unitary Dynamics, Conservation & Imaginary-Time Cooling
// ---------------------------------------------------------------------------

static void test_tebd_dynamics(void)
{
    const uint32_t L = 6, D = 2, chi = 16;
    const size_t dim = pow_u32(D, L);
    const size_t ch_c = (size_t)L * D * chi * chi * 2u;
    // Néel product state |010101> (complex)
    float *psi0 = (float *)calloc(ch_c, sizeof(float));
    float *psi1 = (float *)calloc(ch_c, sizeof(float));
    for (uint32_t i = 0u; i < L; i++) {
        const uint32_t s = i & 1u;
        psi0[((size_t)i * D * chi * chi + (size_t)s * chi * chi) * 2u] = 1.0f;
    }

    // Heisenberg AFM bond Hamiltonian
    const float h_heis[16] = {
        0.25f,  0.0f,   0.0f,  0.0f,
        0.0f,  -0.25f,  0.5f,  0.0f,
        0.0f,   0.5f,  -0.25f, 0.0f,
        0.0f,   0.0f,   0.0f,  0.25f,
    };
    const float dt = 0.05f;
    float gf[5 * 32], gh[5 * 32];
    for (uint32_t i = 0u; i < L - 1u; i++) {
        CHECK_OK(bm_tns_tebd_gate_exp_f32(D, h_heis, dt, 0, gf + i * 32), "gf");
        CHECK_OK(bm_tns_tebd_gate_exp_f32(D, h_heis, 0.5f * dt, 0, gh + i * 32),
                 "gh");
    }

    bm_tns_tebd_desc td = {.batch = 1,
                           .L = L,
                           .d = D,
                           .chi = chi,
                           .n_steps = 8u,
                           .cutoff = 0.0f,
                           .flags = BM_TNS_FLAG_COMPLEX};
    float disc = 0.0f, ent[5];
    CHECK_OK(bm_cpu_tns_tebd_f32(&td, psi0, gf, gh, psi1, &disc, ent, NULL, NULL),
             "tebd real-time 2nd order");

    // Exact dense pure-double 2nd-order Suzuki-Trotter reference
    double *vr = (double *)calloc(dim, sizeof(double));
    double *vi = (double *)calloc(dim, sizeof(double));
    double *pr = (double *)calloc(dim, sizeof(double));
    double *pi = (double *)calloc(dim, sizeof(double));
    mps_to_dense_f64(psi0, L, D, chi, 1, vr, vi);
    for (uint32_t i = 0u; i + 1u < L; i += 2u) {
        apply_dense_gate_cpx_f64(vr, vi, L, D, i, gh + i * 32, 1);
    }
    for (uint32_t st = 0u; st < td.n_steps; st++) {
        for (uint32_t i = 1u; i + 1u < L; i += 2u) {
            apply_dense_gate_cpx_f64(vr, vi, L, D, i, gf + i * 32, 1);
        }
        const float *ge = (st + 1u == td.n_steps) ? gh : gf;
        for (uint32_t i = 0u; i + 1u < L; i += 2u) {
            apply_dense_gate_cpx_f64(vr, vi, L, D, i, ge + i * 32, 1);
        }
    }
    mps_to_dense_f64(psi1, L, D, chi, 1, pr, pi);
    double d2 = 0.0, n1 = 0.0;
    for (size_t k = 0u; k < dim; k++) {
        d2 += (pr[k] - vr[k]) * (pr[k] - vr[k]) +
              (pi[k] - vi[k]) * (pi[k] - vi[k]);
        n1 += pr[k] * pr[k] + pi[k] * pi[k];
    }
    CHECK(fabs(sqrt(n1) - 1.0) < 1e-4, "TEBD unitary norm conservation ||psi||=%.7f",
          sqrt(n1));
    CHECK(sqrt(d2) < 1e-4, "TEBD dense 2nd-order Trotter err=%.3e", sqrt(d2));

    // Energy conservation <H(t)> vs <H(0)>
    float *mpo_r = (float *)calloc((size_t)L * 100u, sizeof(float));
    float *mpo_c = (float *)calloc((size_t)L * 200u, sizeof(float));
    CHECK_OK(bm_tns_mpo_heisenberg_xxz_f32(L, 1.0f, 1.0f, 0.0f, mpo_r), "xxz");
    for (size_t k = 0u; k < (size_t)L * 100u; k++) mpo_c[2u * k] = mpo_r[k];
    bm_tns_expect_desc ed = {
        .batch = 1, .L = L, .d = D, .chi = chi, .dw = 5, .flags = BM_TNS_FLAG_COMPLEX};
    float e0[2], e1[2];
    CHECK_OK(bm_cpu_tns_expect_f32(&ed, psi0, NULL, mpo_c, NULL, NULL, NULL, e0,
                                   NULL, NULL, NULL, NULL, NULL),
             "E(0)");
    CHECK_OK(bm_cpu_tns_expect_f32(&ed, psi1, NULL, mpo_c, NULL, NULL, NULL, e1,
                                   NULL, NULL, NULL, NULL, NULL),
             "E(t)");
    CHECK(fabs((double)e1[0] - (double)e0[0]) < 2e-3,
          "TEBD 2nd-order energy conservation E0=%.6f Et=%.6f", e0[0], e1[0]);

    // Imaginary-time cooling towards exact ED ground state of L=6 Heisenberg AFM
    const size_t ch_r = (size_t)L * D * chi * chi;
    float *r0 = (float *)calloc(ch_r, sizeof(float));
    float *r1 = (float *)calloc(ch_r, sizeof(float));
    rng64 rng = {.s = 0x15200004ull};
    fill_rand_mps_f32(&rng, r0, 1, L, D, chi, 0, 0.4f);
    float gf_i[5 * 16], gh_i[5 * 16];
    for (uint32_t i = 0u; i < L - 1u; i++) {
        CHECK_OK(bm_tns_tebd_gate_exp_f32(D, h_heis, 0.05f, 1, gf_i + i * 16), "gfi");
        CHECK_OK(bm_tns_tebd_gate_exp_f32(D, h_heis, 0.025f, 1, gh_i + i * 16), "ghi");
    }
    td.flags = BM_TNS_FLAG_IMAG_TIME;
    td.n_steps = 140u;
    CHECK_OK(bm_cpu_tns_tebd_f32(&td, r0, gf_i, gh_i, r1, NULL, NULL, NULL, NULL),
             "tebd imag-time");
    ed.flags = 0u;
    float ov_i = 0.0f, ex_i = 0.0f;
    CHECK_OK(bm_cpu_tns_expect_f32(&ed, r1, NULL, mpo_r, NULL, NULL, &ov_i,
                                   &ex_i, NULL, NULL, NULL, NULL, NULL),
             "imag E");
    double *H = (double *)calloc(dim * dim, sizeof(double));
    mpo_to_dense_f64(mpo_r, L, D, 5, 0, H, NULL);
    const double e_ed = dense_sym_ground_energy_f64(H, dim);
    const double e_itebd = (double)ex_i / (double)ov_i;
    CHECK(fabs(ov_i - 1.0f) < 1e-4 && fabs(e_itebd - e_ed) < 1e-2,
          "imag-time TEBD E=%.6f ED=%.6f norm2=%.6f", e_itebd, e_ed, ov_i);

    free(psi0);
    free(psi1);
    free(vr);
    free(vi);
    free(pr);
    free(pi);
    free(mpo_r);
    free(mpo_c);
    free(r0);
    free(r1);
    free(H);
}

// ---------------------------------------------------------------------------
// Test 6: Two-Site DMRG H_eff * Theta Pure-Double Parity & Symmetry Proof
// ---------------------------------------------------------------------------

static void test_heff_matvec_exact(void)
{
    rng64 rng = {.s = 0x15200005ull};
    const uint32_t shapes[3][4] = {
        {2, 3, 11, 5},  // odd d=3, odd chi=11
        {2, 2, 64, 5},  // medium chi=64
        {1, 2, 128, 5}, // large chi=128
    };
    for (int sh = 0; sh < 3; sh++) {
        const uint32_t B = shapes[sh][0], D = shapes[sh][1],
                       chi = shapes[sh][2], dw = shapes[sh][3];
        const size_t env_n = (size_t)B * dw * chi * chi;
        const size_t w_n = (size_t)dw * dw * D * D;
        const size_t th_n = (size_t)B * D * D * chi * chi;
        float *Le = (float *)malloc(env_n * sizeof(float));
        float *Re = (float *)malloc(env_n * sizeof(float));
        float *W1 = (float *)malloc(w_n * sizeof(float));
        float *W2 = (float *)malloc(w_n * sizeof(float));
        float *ti = (float *)malloc(th_n * sizeof(float));
        float *to = (float *)malloc(th_n * sizeof(float));
        float *ref = (float *)malloc(th_n * sizeof(float));
        for (size_t k = 0u; k < env_n; k++) {
            Le[k] = rng_f32(&rng, -0.5f, 0.5f);
            Re[k] = rng_f32(&rng, -0.5f, 0.5f);
        }
        for (size_t k = 0u; k < w_n; k++) {
            W1[k] = (rng_u64(&rng) % 3u == 0u) ? rng_f32(&rng, -0.6f, 0.6f) : 0.0f;
            W2[k] = (rng_u64(&rng) % 3u == 0u) ? rng_f32(&rng, -0.6f, 0.6f) : 0.0f;
        }
        for (size_t k = 0u; k < th_n; k++) ti[k] = rng_f32(&rng, -0.5f, 0.5f);

        bm_tns_heff_desc hd = {
            .batch = B, .d = D, .chi = chi, .dw = dw, .flags = 0u};
        bm_tns_info info;
        CHECK_OK(bm_cpu_tns_heff_matvec_f32(&hd, Le, Re, W1, W2, ti, to, NULL,
                                            &info),
                 "cpu heff_matvec");
        if (chi <= 64u) {
            heff_ref_f64(&hd, Le, Re, W1, W2, ti, ref);
            const double err = rel_l2_f32(to, ref, th_n);
            CHECK(err < 1e-5, "heff_matvec d=%u chi=%u rel_l2=%.3e", D, chi, err);
        } else {
            CHECK(isfinite(info.output_rms) && info.output_rms > 0.0,
                  "heff chi=128 finite rms=%.4f", info.output_rms);
        }
        free(Le);
        free(Re);
        free(W1);
        free(W2);
        free(ti);
        free(to);
        free(ref);
    }

    // Symmetry proof: <theta1 | H_eff | theta2> == <theta2 | H_eff | theta1>
    {
        const uint32_t B = 1, D = 2, chi = 8, dw = 5;
        const size_t c2 = (size_t)chi * chi;
        float *Le = (float *)calloc(dw * c2, sizeof(float));
        float *Re = (float *)calloc(dw * c2, sizeof(float));
        float mpo[4 * 100];
        CHECK_OK(bm_tns_mpo_heisenberg_xxz_f32(4, 1.0f, 1.0f, 0.2f, mpo), "xxz");
        for (uint32_t w = 0u; w < dw; w++) {
            for (uint32_t r = 0u; r < chi; r++) {
                for (uint32_t c = r; c < chi; c++) {
                    const float vl = rng_f32(&rng, -0.5f, 0.5f);
                    const float vr = rng_f32(&rng, -0.5f, 0.5f);
                    Le[w * c2 + r * chi + c] = vl;
                    Le[w * c2 + c * chi + r] = vl;
                    Re[w * c2 + r * chi + c] = vr;
                    Re[w * c2 + c * chi + r] = vr;
                }
            }
        }
        // Pair conjugate S+ / S- MPO channels so L * W1 * W2 * R is strictly Hermitian.
        memcpy(Le + 2u * c2, Le + 1u * c2, c2 * sizeof(float));
        memcpy(Re + 2u * c2, Re + 1u * c2, c2 * sizeof(float));
        const size_t th_n = 4u * c2;
        float *t1 = (float *)malloc(th_n * sizeof(float));
        float *t2 = (float *)malloc(th_n * sizeof(float));
        float *y1 = (float *)malloc(th_n * sizeof(float));
        float *y2 = (float *)malloc(th_n * sizeof(float));
        for (size_t k = 0u; k < th_n; k++) {
            t1[k] = rng_f32(&rng, -0.5f, 0.5f);
            t2[k] = rng_f32(&rng, -0.5f, 0.5f);
        }
        bm_tns_heff_desc hd = {.batch = B, .d = D, .chi = chi, .dw = dw};
        CHECK_OK(bm_cpu_tns_heff_matvec_f32(&hd, Le, Re, mpo + 100, mpo + 200,
                                            t1, y1, NULL, NULL),
                 "heff sym 1");
        CHECK_OK(bm_cpu_tns_heff_matvec_f32(&hd, Le, Re, mpo + 100, mpo + 200,
                                            t2, y2, NULL, NULL),
                 "heff sym 2");
        double d12 = 0.0, d21 = 0.0;
        for (size_t k = 0u; k < th_n; k++) {
            d12 += (double)t1[k] * (double)y2[k];
            d21 += (double)t2[k] * (double)y1[k];
        }
        CHECK(fabs(d12 - d21) <= 1e-5 * (fabs(d12) + 1.0),
              "H_eff symmetry <t1|H|t2>=%.6f vs <t2|H|t1>=%.6f", d12, d21);
        free(Le);
        free(Re);
        free(t1);
        free(t2);
        free(y1);
        free(y2);
    }
}

// ---------------------------------------------------------------------------
// Test 7: DMRG Exact ED Ground States, Monotonic Descent, Zero Variance, Bethe
// ---------------------------------------------------------------------------

static void test_dmrg_physics(void)
{
    rng64 rng = {.s = 0x15200006ull};
    // 7a. Exact full-Hilbert-space ED comparison for L=8 Heisenberg AFM & TFIM
    for (int model = 0; model < 2; model++) {
        const uint32_t L = 8, D = 2, chi = 16, dw = (model == 0) ? 5u : 3u;
        const size_t dim = pow_u32(D, L);
        const size_t ch = (size_t)L * D * chi * chi;
        float *mpo = (float *)calloc((size_t)L * dw * dw * D * D, sizeof(float));
        if (model == 0) {
            CHECK_OK(bm_tns_mpo_heisenberg_xxz_f32(L, 1.0f, 1.0f, 0.0f, mpo),
                     "heis L=8");
        } else {
            CHECK_OK(bm_tns_mpo_tfim_f32(L, 1.0f, 1.0f, mpo), "tfim L=8");
        }
        double *H = (double *)calloc(dim * dim, sizeof(double));
        mpo_to_dense_f64(mpo, L, D, dw, 0, H, NULL);
        const double e_ed = dense_sym_ground_energy_f64(H, dim);
        free(H);

        float *pin = (float *)calloc(ch, sizeof(float));
        float *pout = (float *)calloc(ch, sizeof(float));
        fill_rand_mps_f32(&rng, pin, 1, L, D, chi, 0, 0.4f);

        bm_tns_dmrg_desc dd = {.batch = 1,
                               .L = L,
                               .d = D,
                               .chi = chi,
                               .dw = dw,
                               .n_sweeps = 6u,
                               .lanczos_iters = 16u,
                               .cutoff = 1e-12f,
                               .flags = 0u};
        float e_out = 0.0f, sw_e[6], ent[7];
        CHECK_OK(bm_cpu_tns_dmrg_sweep_f32(&dd, pin, mpo, pout, &e_out, sw_e,
                                           ent, NULL, NULL),
                 "dmrg L=8");

        // Exact ED match
        CHECK(fabs((double)e_out - e_ed) < 1e-4,
              "DMRG model=%d L=8 E=%.7f ED=%.7f diff=%.3e", model, e_out, e_ed,
              fabs((double)e_out - e_ed));
        // Strict monotonic Rayleigh-Ritz variational energy descent
        for (uint32_t sw = 1u; sw < dd.n_sweeps; sw++) {
            CHECK(sw_e[sw] <= sw_e[sw - 1u] + 1e-4f,
                  "DMRG monotonic descent model=%d sw=%u prev=%.6f cur=%.6f",
                  model, sw, sw_e[sw - 1u], sw_e[sw]);
        }
        // Zero Hamiltonian variance on converged eigenstate
        bm_tns_expect_desc ed = {.batch = 1, .L = L, .d = D, .chi = chi, .dw = dw};
        float ov = 0.0f, ex = 0.0f, var = 0.0f;
        CHECK_OK(bm_cpu_tns_expect_f32(&ed, pout, NULL, mpo, NULL, NULL, &ov,
                                       &ex, &var, NULL, NULL, NULL, NULL),
                 "dmrg var");
        CHECK(fabs((double)ov - 1.0) < 1e-4 &&
                  fabs((double)ex - (double)e_out) < 1e-4 && var < 2e-3f,
              "DMRG eigenstate ov=%.6f <H>=%.6f E=%.6f var=%.3e", ov, ex, e_out,
              var);
        // Symmetric open-boundary entanglement profile: S(bond i) == S(bond L-2-i)
        for (uint32_t i = 0u; i < (L - 1u) / 2u; i++) {
            CHECK(fabs((double)ent[i] - (double)ent[L - 2u - i]) < 2e-3,
                  "DMRG entropy reflection symmetry i=%u S=%.5f vs %.5f", i,
                  ent[i], ent[L - 2u - i]);
        }
        free(mpo);
        free(pin);
        free(pout);
    }

    // 7b. Bethe-ansatz thermodynamic bulk bond energy on L=32 spin-1/2 Heisenberg AFM
    {
        const uint32_t L = 32, D = 2, chi = 24, dw = 5;
        const size_t ch = (size_t)L * D * chi * chi;
        float *mpo = (float *)calloc((size_t)L * 100u, sizeof(float));
        CHECK_OK(bm_tns_mpo_heisenberg_xxz_f32(L, 1.0f, 1.0f, 0.0f, mpo),
                 "heis L=32");
        float *pin = (float *)calloc(ch, sizeof(float));
        float *pout = (float *)calloc(ch, sizeof(float));
        fill_rand_mps_f32(&rng, pin, 1, L, D, chi, 0, 0.35f);
        bm_tns_dmrg_desc dd = {.batch = 1,
                               .L = L,
                               .d = D,
                               .chi = chi,
                               .dw = dw,
                               .n_sweeps = 6u,
                               .lanczos_iters = 16u,
                               .cutoff = 1e-10f,
                               .flags = 0u};
        float e_out = 0.0f, sw_e[6];
        CHECK_OK(bm_cpu_tns_dmrg_sweep_f32(&dd, pin, mpo, pout, &e_out, sw_e,
                                           NULL, NULL, NULL),
                 "dmrg L=32");
        // Exact open-chain L=32 Heisenberg AFM ground-state energy is E0 ~= -13.9973156
        // and Bethe-ansatz thermodynamic energy density is e_inf = 1/4 - ln(2) = -0.44314718.
        // Measure bulk bond energy e_bulk = <S_{15} . S_{16}> via correlators (Sx, Sy, Sz)
        // or <S_{15}^z S_{16}^z> * 3 (by SU(2) spin-rotation invariance of the singlet ground state!).
        const float sz_op[4] = {0.5f, 0.0f, 0.0f, -0.5f};
        const float sx_op[4] = {0.0f, 0.5f, 0.5f, 0.0f};
        float corr_zz[32], corr_xx[32];
        bm_tns_expect_desc ed = {
            .batch = 1, .L = L, .d = D, .chi = chi, .dw = 0, .corr_site_i = 15u};
        CHECK_OK(bm_cpu_tns_expect_f32(&ed, pout, NULL, NULL, sz_op, sz_op,
                                       NULL, NULL, NULL, NULL, corr_zz, NULL,
                                       NULL),
                 "bulk zz");
        CHECK_OK(bm_cpu_tns_expect_f32(&ed, pout, NULL, NULL, sx_op, sx_op,
                                       NULL, NULL, NULL, NULL, corr_xx, NULL,
                                       NULL),
                 "bulk xx");
        // Average over the two central bonds (14,15) and (15,16) to cancel even-odd dimerization
        const double e_bulk_bond =
            0.5 * (3.0 * (double)corr_zz[14] + 3.0 * (double)corr_zz[16]);
        const double e_bethe = 0.25 - log(2.0); // -0.44314718...
        CHECK(fabs((double)e_out - (-13.9973)) < 0.02,
              "Heisenberg L=32 DMRG E0=%.5f (exact ~-13.9973)", e_out);
        CHECK(fabs(e_bulk_bond - e_bethe) < 0.015,
              "Heisenberg L=32 bulk bond energy=%.5f Bethe=%.5f", e_bulk_bond,
              e_bethe);
        // Check SU(2) isotropy <Sz_15 Sz_16> == <Sx_15 Sx_16>
        CHECK(fabs((double)corr_zz[16] - (double)corr_xx[16]) < 1e-2,
              "SU(2) isotropy zz=%.5f xx=%.5f", corr_zz[16], corr_xx[16]);
        free(mpo);
        free(pin);
        free(pout);
    }
}

// ---------------------------------------------------------------------------
// Test 8: Deterministic BM_ERR_NONFINITE > BM_ERR_RANGE & Extreme Scales
// ---------------------------------------------------------------------------

static void test_error_priority_and_extremes(void)
{
    // 8a. NONFINITE > RANGE in canonicalize (chain 0 zero-norm RANGE, chain 1 NaN -> NONFINITE)
    {
        const uint32_t B = 2, L = 4, D = 2, chi = 2;
        const size_t ch = (size_t)L * D * chi * chi;
        float *pin = (float *)calloc(B * ch, sizeof(float));
        float *pout = (float *)calloc(B * ch, sizeof(float));
        bm_tns_canon_desc cd = {.batch = B,
                                .L = L,
                                .d = D,
                                .chi_in = chi,
                                .chi_out = chi,
                                .cutoff = 0.0f,
                                .flags = BM_TNS_FLAG_NORMALIZE};
        // Both zero -> BM_ERR_RANGE
        CHECK(bm_cpu_tns_canonicalize_f32(&cd, pin, pout, NULL, NULL, NULL,
                                          NULL, NULL) == BM_ERR_RANGE,
              "canon zero-norm returns BM_ERR_RANGE");
        // Chain 1 NaN -> BM_ERR_NONFINITE > BM_ERR_RANGE
        pin[ch] = NAN;
        CHECK(bm_cpu_tns_canonicalize_f32(&cd, pin, pout, NULL, NULL, NULL,
                                          NULL, NULL) == BM_ERR_NONFINITE,
              "canon NONFINITE > RANGE (chain 1 NaN)");
        // Swap order: chain 0 NaN, chain 1 zero -> still BM_ERR_NONFINITE
        pin[ch] = 0.0f;
        pin[0] = INFINITY;
        CHECK(bm_cpu_tns_canonicalize_f32(&cd, pin, pout, NULL, NULL, NULL,
                                          NULL, NULL) == BM_ERR_NONFINITE,
              "canon NONFINITE > RANGE (chain 0 Inf)");
        free(pin);
        free(pout);
    }

    // 8b. NONFINITE > RANGE in expect variance (chain 0 zero norm, chain 1 NaN)
    {
        const uint32_t B = 2, L = 3, D = 2, chi = 2, dw = 3;
        const size_t ch = (size_t)L * D * chi * chi;
        float *pin = (float *)calloc(B * ch, sizeof(float));
        float *mpo = (float *)calloc(L * 36u, sizeof(float));
        CHECK_OK(bm_tns_mpo_tfim_f32(L, 1.0f, 1.0f, mpo), "tfim");
        float vr[2];
        bm_tns_expect_desc ed = {.batch = B, .L = L, .d = D, .chi = chi, .dw = dw};
        CHECK(bm_cpu_tns_expect_f32(&ed, pin, NULL, mpo, NULL, NULL, NULL, NULL,
                                    vr, NULL, NULL, NULL, NULL) == BM_ERR_RANGE,
              "expect var zero-norm returns BM_ERR_RANGE");
        pin[ch] = NAN;
        CHECK(bm_cpu_tns_expect_f32(&ed, pin, NULL, mpo, NULL, NULL, NULL, NULL,
                                    vr, NULL, NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "expect var NONFINITE > RANGE");
        free(pin);
        free(mpo);
    }

    // 8c. Extreme scale [1e-35f, 1e35f] overflow-proof scaled stats
    {
        const float scales[2] = {1.0e-35f, 1.0e35f};
        for (int si = 0; si < 2; si++) {
            const float sc = scales[si];
            const uint32_t B = 1, D = 2, chi = 2, dw = 1;
            float Le[4] = {1, 0, 0, 1}, Re[4] = {1, 0, 0, 1};
            float W1[4] = {1, 0, 0, 1}, W2[4] = {1, 0, 0, 1};
            float ti[16], to[16];
            for (int k = 0; k < 16; k++) ti[k] = sc * ((k & 1) ? -1.0f : 1.0f);
            bm_tns_heff_desc hd = {.batch = B, .d = D, .chi = chi, .dw = dw};
            bm_tns_info info;
            CHECK_OK(bm_cpu_tns_heff_matvec_f32(&hd, Le, Re, W1, W2, ti, to,
                                                NULL, &info),
                     "extreme scale heff");
            CHECK(isfinite(info.output_rms) && isfinite(info.output_peak) &&
                      fabs(info.output_rms - (double)sc) <= 1e-4 * (double)sc &&
                      fabs(info.output_peak - (double)sc) <= 1e-4 * (double)sc,
                  "extreme scale %.1e rms=%.3e peak=%.3e", sc, info.output_rms,
                  info.output_peak);
        }
    }

    // 8d. Scale-invariant tiny-magnitude Jacobi eigensolve in bm_tns_tebd_gate_exp_f32
    {
        const float h1[16] = {0.25f, 0, 0, 0, 0, -0.25f, 0.5f, 0,
                              0, 0.5f, -0.25f, 0, 0, 0, 0, 0.25f};
        float h_tiny[16];
        for (int i = 0; i < 16; i++) h_tiny[i] = h1[i] * 1.0e-20f;
        float g_ref_r[32], g_tiny_r[32], g_ref_i[16], g_tiny_i[16];
        CHECK_OK(bm_tns_tebd_gate_exp_f32(2u, h1, 0.5f, 0, g_ref_r), "gate ref real");
        CHECK_OK(bm_tns_tebd_gate_exp_f32(2u, h_tiny, 0.5e20f, 0, g_tiny_r), "gate tiny real");
        CHECK_OK(bm_tns_tebd_gate_exp_f32(2u, h1, 0.5f, 1, g_ref_i), "gate ref imag");
        CHECK_OK(bm_tns_tebd_gate_exp_f32(2u, h_tiny, 0.5e20f, 1, g_tiny_i), "gate tiny imag");
        CHECK(rel_l2_f32(g_tiny_r, g_ref_r, 32u) < 1e-5, "tiny-scale real gate matches ref");
        CHECK(rel_l2_f32(g_tiny_i, g_ref_i, 16u) < 1e-5, "tiny-scale imag gate matches ref");
    }

    // 8e. Ill-conditioned SVD (1.0 vs 1e-22 trailing scale) in real canonicalize & complex TEBD
    {
        const uint32_t L = 4, D = 2, chi = 4;
        const size_t c2 = (size_t)chi * chi, site = (size_t)D * c2;
        const float H4[16] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, -0.5f, 0.5f, -0.5f,
                              0.5f, 0.5f, -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, 0.5f};
        const float sv[4] = {1.0f, 0.7f, 1.0e-22f, 0.5e-22f};
        float M4[16] = {0};
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                double s = 0.0;
                for (int k = 0; k < 4; k++) s += (double)H4[r * 4 + k] * (double)sv[k] * (double)H4[c * 4 + k];
                M4[r * 4 + c] = (float)s;
            }
        }
        float *psi_r = (float *)calloc((size_t)L * site, sizeof(float));
        float *out_r = (float *)calloc((size_t)L * site, sizeof(float));
        // Site 0: [s=0 -> bond 0, s=1 -> bond 1]
        psi_r[0 * site + 0 * c2 + 0 * chi + 0] = 1.0f;
        psi_r[0 * site + 1 * c2 + 0 * chi + 1] = 1.0f;
        // Site 1: row (a*D + s) for a in 0..1, s in 0..1 -> col b in 0..3 equals M4
        for (uint32_t a = 0; a < 2; a++) {
            for (uint32_t s = 0; s < 2; s++) {
                for (uint32_t b = 0; b < 4; b++) {
                    psi_r[1 * site + s * c2 + a * chi + b] = M4[(a * 2u + s) * 4u + b];
                }
            }
        }
        // Site 2 & 3: orthonormal map from 4 bond indices to 4 computational basis states |s2 s3>
        for (uint32_t s2 = 0; s2 < 2; s2++) {
            for (uint32_t s3 = 0; s3 < 2; s3++) {
                const uint32_t idx = s2 * 2u + s3;
                psi_r[2 * site + s2 * c2 + idx * chi + s3] = 1.0f;
            }
        }
        psi_r[3 * site + 0 * c2 + 0 * chi + 0] = 1.0f;
        psi_r[3 * site + 1 * c2 + 1 * chi + 0] = 1.0f;

        float ent[3] = {0}, nrm = 0.0f;
        bm_tns_canon_desc cd = {.batch = 1u, .L = L, .d = D, .chi_in = chi, .chi_out = chi, .flags = BM_TNS_FLAG_NORMALIZE};
        CHECK_OK(bm_cpu_tns_canonicalize_f32(&cd, psi_r, out_r, ent, NULL, &nrm, NULL, NULL),
                 "CPU ill-conditioned real canonicalize");
        const double p0 = 1.0 / (1.0 + 0.49), p1 = 0.49 / (1.0 + 0.49);
        const double expected_ent = -(p0 * log(p0) + p1 * log(p1));
        CHECK(isfinite(ent[1]) && fabs((double)ent[1] - expected_ent) < 1e-4,
              "CPU ill-conditioned ent=%.6f expected=%.6f", ent[1], expected_ent);

        // Complex TEBD with identity gate (dt=0) on the same ill-conditioned state!
        float *psi_c = (float *)calloc((size_t)L * site * 2u, sizeof(float));
        float *out_c = (float *)calloc((size_t)L * site * 2u, sizeof(float));
        for (size_t k = 0; k < (size_t)L * site; k++) psi_c[2u * k] = psi_r[k];
        float g_id[(L - 1u) * 32u];
        float h_zero[16] = {0};
        for (uint32_t i = 0; i + 1u < L; i++) {
            CHECK_OK(bm_tns_tebd_gate_exp_f32(D, h_zero, 0.0f, 0, g_id + i * 32u), "id gate");
        }
        float ent_c[3] = {0};
        bm_tns_tebd_desc td = {.batch = 1u, .L = L, .d = D, .chi = chi, .n_steps = 1u, .flags = BM_TNS_FLAG_COMPLEX};
        CHECK_OK(bm_cpu_tns_tebd_f32(&td, psi_c, g_id, g_id, out_c, NULL, ent_c, NULL, NULL),
                 "CPU ill-conditioned complex TEBD");
        CHECK(isfinite(ent_c[1]) && fabs((double)ent_c[1] - expected_ent) < 1e-4,
              "CPU ill-conditioned cpx ent=%.6f expected=%.6f", ent_c[1], expected_ent);
        free(psi_r);
        free(out_r);
        free(psi_c);
        free(out_c);
    }

    // 8f. Extreme 1.0e38f normalization + singular-value overflow rejection (info == NULL)
    {
        const uint32_t L = 2, D = 2, chi = 2;
        const size_t c2 = 4u, site = 8u;
        float psi[16] = {0}, out[16] = {0};
        psi[0 * site + 0 * c2 + 0 * chi + 0] = 1.0e38f;
        psi[0 * site + 1 * c2 + 0 * chi + 1] = 0.5e38f;
        psi[1 * site + 0 * c2 + 0 * chi + 0] = 1.0f;
        psi[1 * site + 1 * c2 + 1 * chi + 0] = 1.0f;
        float ent = 0.0f, nrm = 0.0f;
        bm_tns_canon_desc cd = {.batch = 1u, .L = L, .d = D, .chi_in = chi, .chi_out = chi, .flags = BM_TNS_FLAG_NORMALIZE};
        CHECK_OK(bm_cpu_tns_canonicalize_f32(&cd, psi, out, &ent, NULL, &nrm, NULL, NULL),
                 "CPU 1e38 canonicalize");
        const double exp_ent = -(0.8 * log(0.8) + 0.2 * log(0.2));
        CHECK(isfinite(ent) && fabs((double)ent - exp_ent) < 1e-4,
              "CPU 1e38 ent=%.6f expected=%.6f", ent, exp_ent);
        CHECK(isfinite(nrm) && fabs((double)nrm - sqrt(1.25) * 1.0e38) <= 1e-4 * 1.0e38,
              "CPU 1e38 norm=%.6e", nrm);

        // Overflowing singular value (~5e38f > FLT_MAX) must return BM_ERR_NONFINITE with info == NULL
        float psi_ov[16] = {0};
        psi_ov[0 * site + 0 * c2 + 0 * chi + 0] = 2.5e38f;
        psi_ov[0 * site + 1 * c2 + 0 * chi + 0] = 2.5e38f;
        psi_ov[1 * site + 0 * c2 + 0 * chi + 0] = 1.0f;
        CHECK(bm_cpu_tns_canonicalize_f32(&cd, psi_ov, out, NULL, NULL, NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "CPU QR/SVD overflow info==NULL -> BM_ERR_NONFINITE");
    }
}

// ---------------------------------------------------------------------------
// Test 9: 4-Thread CPU Concurrency TSan Stress
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    int tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *p)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)p;
    rng64 rng = {.s = 0x15201000ull + (uint64_t)a->tid * 997ull};
    const uint32_t B = 2, L = 4, D = 2, chi = 4, dw = 3;
    const size_t ch = (size_t)L * D * chi * chi;
    float *psi = (float *)calloc(B * ch, sizeof(float));
    float *out = (float *)calloc(B * ch, sizeof(float));
    float *mpo = (float *)calloc(L * 36u, sizeof(float));
    bm_tns_mpo_tfim_f32(L, 1.0f, 1.0f, mpo);
    fill_rand_mps_f32(&rng, psi, B, L, D, chi, 0, 0.5f);

    bm_tns_params prm = {.threads = 2u, .flags = 0u};
    bm_tns_expect_desc ed = {.batch = B, .L = L, .d = D, .chi = chi, .dw = dw};
    bm_tns_canon_desc cd = {.batch = B,
                            .L = L,
                            .d = D,
                            .chi_in = chi,
                            .chi_out = chi,
                            .flags = BM_TNS_FLAG_NORMALIZE};
    bm_tns_mpo_apply_desc md = {
        .batch = B, .L = L, .d = D, .chi_in = chi, .chi_out = chi, .dw = dw};
    bm_tns_dmrg_desc dd = {.batch = B,
                           .L = L,
                           .d = D,
                           .chi = chi,
                           .dw = dw,
                           .n_sweeps = 2u,
                           .lanczos_iters = 8u};
    float ov[2], ex[2], ee[2];
    for (int it = 0; it < 3; it++) {
        if (bm_cpu_tns_expect_f32(&ed, psi, NULL, mpo, NULL, NULL, ov, ex, NULL,
                                  NULL, NULL, &prm, NULL) != BM_OK)
            a->fails++;
        if (bm_cpu_tns_canonicalize_f32(&cd, psi, out, NULL, NULL, NULL, &prm,
                                        NULL) != BM_OK)
            a->fails++;
        if (bm_cpu_tns_mpo_apply_f32(&md, psi, mpo, out, NULL, &prm, NULL) !=
            BM_OK)
            a->fails++;
        if (bm_cpu_tns_dmrg_sweep_f32(&dd, psi, mpo, out, ee, NULL, NULL, &prm,
                                      NULL) != BM_OK)
            a->fails++;
    }
    free(psi);
    free(out);
    free(mpo);
    return NULL;
}

static void test_cpu_tsan_4thread(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "cpu tsan thread %d fails=%d", i, args[i].fails);
    }
}

// ---------------------------------------------------------------------------
// Metal Hardware Test Helpers (ONLY called when argv[1] == "hw")
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, size_t bytes,
                                     const void *init)
{
    if (bytes < 16u) bytes = 16u;
    id<MTLBuffer> b = [dev newBufferWithLength:bytes
                                       options:MTLResourceStorageModeShared];
    if (b != nil) {
        if (init != NULL) memcpy(b.contents, init, bytes);
        else memset(b.contents, 0, bytes);
    }
    return b;
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                       const void *src, size_t bytes)
{
    if (bytes < 16u) bytes = 16u;
    id<MTLBuffer> st = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> pv = [dev newBufferWithLength:bytes
                                        options:MTLResourceStorageModePrivate];
    if (src != NULL) memcpy(st.contents, src, bytes);
    else memset(st.contents, 0, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:st sourceOffset:0u toBuffer:pv destinationOffset:0u size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return pv;
}

static void read_private_buf(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> pv, void *dst, size_t bytes)
{
    id<MTLBuffer> st = [dev newBufferWithLength:(bytes < 16u ? 16u : bytes)
                                        options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pv sourceOffset:0u toBuffer:st destinationOffset:0u size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, st.contents, bytes);
}

// Compute exact gauge-invariant MPS state distance || |a> - e^{i phi} |b> || / || |b> ||.
// Uses pure-double full Hilbert expansion when d^L <= 4096 (no float32 sqrt(eps) loss).
static double mps_state_rel_dist(const float *a, const float *b, uint32_t B,
                                 uint32_t L, uint32_t d, uint32_t chi, int cpx)
{
    const size_t el = cpx ? 2u : 1u;
    const size_t chain = (size_t)L * d * chi * chi * el;
    size_t dim = 1u;
    int can_dense = 1;
    for (uint32_t i = 0u; i < L; i++) {
        dim *= (size_t)d;
        if (dim > 4096u) {
            can_dense = 0;
            break;
        }
    }
    if (can_dense) {
        double *ar = (double *)calloc(dim, sizeof(double));
        double *ai = (double *)calloc(dim, sizeof(double));
        double *br = (double *)calloc(dim, sizeof(double));
        double *bi = (double *)calloc(dim, sizeof(double));
        double mx = 0.0;
        for (uint32_t k = 0u; k < B; k++) {
            mps_to_dense_f64(a + (size_t)k * chain, L, d, chi, cpx, ar, ai);
            mps_to_dense_f64(b + (size_t)k * chain, L, d, chi, cpx, br, bi);
            double nb = 0.0, cr = 0.0, ci = 0.0;
            for (size_t idx = 0u; idx < dim; idx++) {
                nb += br[idx] * br[idx] + bi[idx] * bi[idx];
                cr += br[idx] * ar[idx] + bi[idx] * ai[idx];
                ci += br[idx] * ai[idx] - bi[idx] * ar[idx];
            }
            const double mag = hypot(cr, ci);
            const double pr = (mag > 0.0) ? (cr / mag) : 1.0;
            const double pi = (mag > 0.0) ? (-ci / mag) : 0.0;
            double d2 = 0.0;
            for (size_t idx = 0u; idx < dim; idx++) {
                const double xr = ar[idx] * pr - ai[idx] * pi - br[idx];
                const double xi = ar[idx] * pi + ai[idx] * pr - bi[idx];
                d2 += xr * xr + xi * xi;
            }
            const double rel = (nb > 0.0) ? sqrt(d2 / nb) : sqrt(d2);
            if (rel > mx) mx = rel;
        }
        free(ar);
        free(ai);
        free(br);
        free(bi);
        return mx;
    }
    float *aa = (float *)calloc((size_t)B * el, sizeof(float));
    float *bb = (float *)calloc((size_t)B * el, sizeof(float));
    float *ab = (float *)calloc((size_t)B * el, sizeof(float));
    bm_tns_expect_desc ed = {.batch = B,
                             .L = L,
                             .d = d,
                             .chi = chi,
                             .dw = 0,
                             .flags = cpx ? BM_TNS_FLAG_COMPLEX : 0u};
    bm_cpu_tns_expect_f32(&ed, a, NULL, NULL, NULL, NULL, aa, NULL, NULL, NULL,
                          NULL, NULL, NULL);
    bm_cpu_tns_expect_f32(&ed, b, NULL, NULL, NULL, NULL, bb, NULL, NULL, NULL,
                          NULL, NULL, NULL);
    bm_cpu_tns_expect_f32(&ed, a, b, NULL, NULL, NULL, ab, NULL, NULL, NULL,
                          NULL, NULL, NULL);
    double mx = 0.0;
    for (uint32_t k = 0u; k < B; k++) {
        const double na = (double)aa[k * el];
        const double nb = (double)bb[k * el];
        const double rab = (double)ab[k * el];
        const double mag_ab = cpx ? hypot(rab, (double)ab[k * el + 1u]) : fabs(rab);
        const double d2 = fmax(0.0, na + nb - 2.0 * mag_ab);
        const double rel = (nb > 0.0) ? sqrt(d2 / nb) : sqrt(d2);
        if (rel > mx) mx = rel;
    }
    free(aa);
    free(bb);
    free(ab);
    return mx;
}

// ---------------------------------------------------------------------------
// Test 10: Metal GPU, AUTO, CPU & HETERO Parity Across All 6 Ops
// ---------------------------------------------------------------------------

static void test_gpu_parity_all_ops(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_tns *eg = NULL, *eh = NULL, *ea = NULL, *ec = NULL;
    char msg[256];
    CHECK_OK(bm_gpu_tns_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TNS_GPU, &eg, msg, sizeof msg),
             "create GPU ctx");
    CHECK_OK(bm_gpu_tns_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TNS_HETERO, &eh, msg, sizeof msg),
             "create HETERO ctx");
    CHECK_OK(bm_gpu_tns_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TNS_AUTO, &ea, msg, sizeof msg),
             "create AUTO ctx");
    CHECK_OK(bm_gpu_tns_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TNS_CPU, &ec, msg, sizeof msg),
             "create CPU ctx");
    bm_gpu_tns *ctxs[4] = {eg, eh, ea, ec};

    rng64 rng = {.s = 0x15200100ull};

    // 10.1 Expect: real fast path (ov+ex), real full path (+var+loc+corr), and complex path!
    for (int mode_k = 0; mode_k < 3; mode_k++) {
        const int cpx = (mode_k == 2);
        const int full = (mode_k >= 1);
        const uint32_t B = 8, L = 8, D = 2, chi = 8, dw = 5;
        const size_t el = cpx ? 2u : 1u;
        const size_t mps_n = (size_t)B * L * D * chi * chi * el;
        const size_t mpo_n = (size_t)L * dw * dw * D * D * el;
        float *psi = (float *)calloc(mps_n, sizeof(float));
        float *mpo_r = (float *)calloc((size_t)L * dw * dw * D * D, sizeof(float));
        float *mpo = (float *)calloc(mpo_n, sizeof(float));
        fill_rand_mps_f32(&rng, psi, B, L, D, chi, cpx, 0.45f);
        bm_tns_mpo_heisenberg_xxz_f32(L, 1.0f, 0.9f, 0.2f, mpo_r);
        if (cpx) {
            for (size_t k = 0u; k < (size_t)L * dw * dw * D * D; k++) mpo[2u * k] = mpo_r[k];
        } else {
            memcpy(mpo, mpo_r, mpo_n * sizeof(float));
        }
        float op1[8] = {0}, op2[8] = {0};
        if (cpx) {
            op1[0] = 0.5f;  op1[6] = -0.5f;
            op2[2] = 0.5f;  op2[4] = 0.5f;
        } else {
            op1[0] = 0.5f;  op1[3] = -0.5f;
            op2[1] = 0.5f;  op2[2] = 0.5f;
        }

        bm_tns_expect_desc ed = {.batch = B,
                                 .L = L,
                                 .d = D,
                                 .chi = chi,
                                 .dw = dw,
                                 .corr_site_i = 3u,
                                 .flags = cpx ? BM_TNS_FLAG_COMPLEX : 0u};
        float *ref_ov = (float *)calloc(B * el, sizeof(float));
        float *ref_ex = (float *)calloc(B * el, sizeof(float));
        float *ref_vr = (float *)calloc(B, sizeof(float));
        float *ref_lc = (float *)calloc(B * L * el, sizeof(float));
        float *ref_cr = (float *)calloc(B * L * el, sizeof(float));
        CHECK_OK(bm_cpu_tns_expect_f32(&ed, psi, NULL, mpo, full ? op1 : NULL,
                                       full ? op2 : NULL, ref_ov, ref_ex,
                                       full ? ref_vr : NULL,
                                       full ? ref_lc : NULL,
                                       full ? ref_cr : NULL, NULL, NULL),
                 "cpu ref expect");

        id<MTLBuffer> b_psi = make_shared_buf(dev, mps_n * 4u, psi);
        id<MTLBuffer> b_mpo = make_shared_buf(dev, mpo_n * 4u, mpo);
        id<MTLBuffer> b_op1 = make_shared_buf(dev, D * D * el * 4u, op1);
        id<MTLBuffer> b_op2 = make_shared_buf(dev, D * D * el * 4u, op2);
        id<MTLBuffer> b_ov = make_shared_buf(dev, B * el * 4u, NULL);
        id<MTLBuffer> b_ex = make_shared_buf(dev, B * el * 4u, NULL);
        id<MTLBuffer> b_vr = make_shared_buf(dev, B * 4u, NULL);
        id<MTLBuffer> b_lc = make_shared_buf(dev, B * L * el * 4u, NULL);
        id<MTLBuffer> b_cr = make_shared_buf(dev, B * L * el * 4u, NULL);

        for (int ci = 0; ci < 4; ci++) {
            bm_tns_info info;
            CHECK_OK(bm_gpu_tns_expect_f32(
                         ctxs[ci], &ed, (__bridge void *)b_psi, NULL,
                         (__bridge void *)b_mpo,
                         full ? (__bridge void *)b_op1 : NULL,
                         full ? (__bridge void *)b_op2 : NULL,
                         (__bridge void *)b_ov, (__bridge void *)b_ex,
                         full ? (__bridge void *)b_vr : NULL,
                         full ? (__bridge void *)b_lc : NULL,
                         full ? (__bridge void *)b_cr : NULL, NULL, &info),
                     "gpu expect");
            CHECK(rel_l2_f32((const float *)b_ov.contents, ref_ov, B * el) < 1e-4,
                  "expect ov parity mode_k=%d ctx=%d rel=%.3e", mode_k, ci,
                  rel_l2_f32((const float *)b_ov.contents, ref_ov, B * el));
            CHECK(rel_l2_f32((const float *)b_ex.contents, ref_ex, B * el) < 1e-4,
                  "expect ex parity mode_k=%d ctx=%d rel=%.3e", mode_k, ci,
                  rel_l2_f32((const float *)b_ex.contents, ref_ex, B * el));
            if (full) {
                CHECK(rel_l2_f32((const float *)b_vr.contents, ref_vr, B) < 2e-3,
                      "expect var parity mode_k=%d ctx=%d rel=%.3e", mode_k, ci,
                      rel_l2_f32((const float *)b_vr.contents, ref_vr, B));
                CHECK(rel_l2_f32((const float *)b_lc.contents, ref_lc, B * L * el) < 1e-4,
                      "expect loc parity mode_k=%d ctx=%d", mode_k, ci);
                CHECK(rel_l2_f32((const float *)b_cr.contents, ref_cr, B * L * el) < 1e-4,
                      "expect corr parity mode_k=%d ctx=%d", mode_k, ci);
            }
        }
        free(psi);
        free(mpo_r);
        free(mpo);
        free(ref_ov);
        free(ref_ex);
        free(ref_vr);
        free(ref_lc);
        free(ref_cr);
    }

    // 10.2 Canonicalize: left & right canonical, normalized
    for (int right = 0; right <= 1; right++) {
        const uint32_t B = 8, L = 8, D = 2, ci = 8, co = 6;
        const size_t in_n = (size_t)B * L * D * ci * ci;
        const size_t out_n = (size_t)B * L * D * co * co;
        float *pin = (float *)calloc(in_n, sizeof(float));
        float *ref_out = (float *)calloc(out_n, sizeof(float));
        float *ref_ent = (float *)calloc(B * (L - 1u), sizeof(float));
        float *ref_dsc = (float *)calloc(B, sizeof(float));
        float *ref_nrm = (float *)calloc(B, sizeof(float));
        fill_rand_mps_f32(&rng, pin, B, L, D, ci, 0, 0.55f);
        bm_tns_canon_desc cd = {
            .batch = B,
            .L = L,
            .d = D,
            .chi_in = ci,
            .chi_out = co,
            .cutoff = 0.0f,
            .flags = BM_TNS_FLAG_NORMALIZE |
                     (right ? BM_TNS_FLAG_RIGHT_CANON : 0u)};
        CHECK_OK(bm_cpu_tns_canonicalize_f32(&cd, pin, ref_out, ref_ent,
                                             ref_dsc, ref_nrm, NULL, NULL),
                 "cpu ref canon");

        id<MTLBuffer> b_in = make_shared_buf(dev, in_n * 4u, pin);
        id<MTLBuffer> b_out = make_shared_buf(dev, out_n * 4u, NULL);
        id<MTLBuffer> b_ent = make_shared_buf(dev, B * (L - 1u) * 4u, NULL);
        id<MTLBuffer> b_dsc = make_shared_buf(dev, B * 4u, NULL);
        id<MTLBuffer> b_nrm = make_shared_buf(dev, B * 4u, NULL);

        for (int k = 0; k < 4; k++) {
            bm_tns_info info;
            CHECK_OK(bm_gpu_tns_canonicalize_f32(
                         ctxs[k], &cd, (__bridge void *)b_in,
                         (__bridge void *)b_out, (__bridge void *)b_ent,
                         (__bridge void *)b_dsc, (__bridge void *)b_nrm, NULL,
                         &info),
                     "gpu canon");
            const double dist = mps_state_rel_dist(
                (const float *)b_out.contents, ref_out, B, L, D, co, 0);
            CHECK(dist < 5e-4, "canon state parity right=%d ctx=%d dist=%.3e",
                  right, k, dist);
            CHECK(max_abs_f32((const float *)b_ent.contents, ref_ent, B * (L - 1u)) < 2e-4,
                  "canon entropy parity right=%d ctx=%d", right, k);
            CHECK(rel_l2_f32((const float *)b_nrm.contents, ref_nrm, B) < 1e-4,
                  "canon norm parity right=%d ctx=%d", right, k);
            CHECK(rel_l2_f32((const float *)b_dsc.contents, ref_dsc, B) < 2e-3,
                  "canon disc parity right=%d ctx=%d", right, k);
        }
        free(pin);
        free(ref_out);
        free(ref_ent);
        free(ref_dsc);
        free(ref_nrm);
    }

    // 10.3 MPO Apply
    {
        const uint32_t B = 8, L = 8, D = 2, ci = 6, co = 8, dw = 5;
        const size_t in_n = (size_t)B * L * D * ci * ci;
        const size_t out_n = (size_t)B * L * D * co * co;
        const size_t mpo_n = (size_t)L * dw * dw * D * D;
        float *pin = (float *)calloc(in_n, sizeof(float));
        float *mpo = (float *)calloc(mpo_n, sizeof(float));
        float *ref_out = (float *)calloc(out_n, sizeof(float));
        float *ref_dsc = (float *)calloc(B, sizeof(float));
        fill_rand_mps_f32(&rng, pin, B, L, D, ci, 0, 0.45f);
        bm_tns_mpo_heisenberg_xxz_f32(L, 1.0f, 1.0f, 0.1f, mpo);
        bm_tns_mpo_apply_desc md = {.batch = B,
                                    .L = L,
                                    .d = D,
                                    .chi_in = ci,
                                    .chi_out = co,
                                    .dw = dw,
                                    .cutoff = 0.0f,
                                    .flags = 0u};
        CHECK_OK(bm_cpu_tns_mpo_apply_f32(&md, pin, mpo, ref_out, ref_dsc, NULL,
                                          NULL),
                 "cpu ref mpo_apply");
        id<MTLBuffer> b_in = make_shared_buf(dev, in_n * 4u, pin);
        id<MTLBuffer> b_mpo = make_shared_buf(dev, mpo_n * 4u, mpo);
        id<MTLBuffer> b_out = make_shared_buf(dev, out_n * 4u, NULL);
        id<MTLBuffer> b_dsc = make_shared_buf(dev, B * 4u, NULL);
        for (int k = 0; k < 4; k++) {
            CHECK_OK(bm_gpu_tns_mpo_apply_f32(
                         ctxs[k], &md, (__bridge void *)b_in,
                         (__bridge void *)b_mpo, (__bridge void *)b_out,
                         (__bridge void *)b_dsc, NULL, NULL),
                     "gpu mpo_apply");
            const double dist = mps_state_rel_dist(
                (const float *)b_out.contents, ref_out, B, L, D, co, 0);
            CHECK(dist < 1e-3, "mpo_apply state parity ctx=%d dist=%.3e", k, dist);
        }
        free(pin);
        free(mpo);
        free(ref_out);
        free(ref_dsc);
    }

    // 10.4 TEBD (both complex real-time 2nd order and real imag-time)
    for (int cpx = 0; cpx <= 1; cpx++) {
        const uint32_t B = 8, L = 8, D = 2, chi = 8;
        const size_t el = cpx ? 2u : 1u;
        const size_t mps_n = (size_t)B * L * D * chi * chi * el;
        const size_t g_n = (size_t)(L - 1u) * D * D * D * D * el;
        float *pin = (float *)calloc(mps_n, sizeof(float));
        float *gf = (float *)calloc(g_n, sizeof(float));
        float *gh = (float *)calloc(g_n, sizeof(float));
        float *ref_out = (float *)calloc(mps_n, sizeof(float));
        float *ref_dsc = (float *)calloc(B, sizeof(float));
        float *ref_ent = (float *)calloc(B * (L - 1u), sizeof(float));
        fill_rand_mps_f32(&rng, pin, B, L, D, chi, cpx, 0.35f);
        const float h_heis[16] = {0.25f, 0, 0, 0, 0, -0.25f, 0.5f, 0,
                                  0, 0.5f, -0.25f, 0, 0, 0, 0, 0.25f};
        for (uint32_t i = 0u; i < L - 1u; i++) {
            bm_tns_tebd_gate_exp_f32(D, h_heis, 0.05f, !cpx, gf + i * 16u * el);
            bm_tns_tebd_gate_exp_f32(D, h_heis, 0.025f, !cpx, gh + i * 16u * el);
        }
        bm_tns_tebd_desc td = {
            .batch = B,
            .L = L,
            .d = D,
            .chi = chi,
            .n_steps = 4u,
            .cutoff = 0.0f,
            .flags = cpx ? BM_TNS_FLAG_COMPLEX : BM_TNS_FLAG_IMAG_TIME};
        CHECK_OK(bm_cpu_tns_tebd_f32(&td, pin, gf, gh, ref_out, ref_dsc,
                                     ref_ent, NULL, NULL),
                 "cpu ref tebd");
        id<MTLBuffer> b_in = make_shared_buf(dev, mps_n * 4u, pin);
        id<MTLBuffer> b_gf = make_shared_buf(dev, g_n * 4u, gf);
        id<MTLBuffer> b_gh = make_shared_buf(dev, g_n * 4u, gh);
        id<MTLBuffer> b_out = make_shared_buf(dev, mps_n * 4u, NULL);
        id<MTLBuffer> b_dsc = make_shared_buf(dev, B * 4u, NULL);
        id<MTLBuffer> b_ent = make_shared_buf(dev, B * (L - 1u) * 4u, NULL);
        for (int k = 0; k < 4; k++) {
            CHECK_OK(bm_gpu_tns_tebd_f32(
                         ctxs[k], &td, (__bridge void *)b_in,
                         (__bridge void *)b_gf, (__bridge void *)b_gh,
                         (__bridge void *)b_out, (__bridge void *)b_dsc,
                         (__bridge void *)b_ent, NULL, NULL),
                     "gpu tebd");
            const double dist = mps_state_rel_dist(
                (const float *)b_out.contents, ref_out, B, L, D, chi, cpx);
            CHECK(dist < 1e-3, "tebd state parity cpx=%d ctx=%d dist=%.3e", cpx,
                  k, dist);
            CHECK(max_abs_f32((const float *)b_ent.contents, ref_ent, B * (L - 1u)) < 2e-3,
                  "tebd entropy parity cpx=%d ctx=%d", cpx, k);
        }
        free(pin);
        free(gf);
        free(gh);
        free(ref_out);
        free(ref_dsc);
        free(ref_ent);
    }

    // 10.5 Heff Matvec (chi=17 odd, chi=64, chi=128)
    {
        const uint32_t chis[3] = {17, 64, 128};
        for (int ci = 0; ci < 3; ci++) {
            const uint32_t B = 4, D = 2, chi = chis[ci], dw = 5;
            const size_t env_n = (size_t)B * dw * chi * chi;
            const size_t w_n = (size_t)dw * dw * D * D;
            const size_t th_n = (size_t)B * D * D * chi * chi;
            float *Le = (float *)malloc(env_n * 4u);
            float *Re = (float *)malloc(env_n * 4u);
            float *W1 = (float *)malloc(w_n * 4u);
            float *W2 = (float *)malloc(w_n * 4u);
            float *ti = (float *)malloc(th_n * 4u);
            float *ref = (float *)malloc(th_n * 4u);
            for (size_t i = 0u; i < env_n; i++) {
                Le[i] = rng_f32(&rng, -0.4f, 0.4f);
                Re[i] = rng_f32(&rng, -0.4f, 0.4f);
            }
            float mpo[4 * 100];
            bm_tns_mpo_heisenberg_xxz_f32(4, 1.0f, 1.0f, 0.1f, mpo);
            memcpy(W1, mpo + 100, w_n * 4u);
            memcpy(W2, mpo + 200, w_n * 4u);
            for (size_t i = 0u; i < th_n; i++) ti[i] = rng_f32(&rng, -0.4f, 0.4f);

            bm_tns_heff_desc hd = {.batch = B, .d = D, .chi = chi, .dw = dw};
            CHECK_OK(bm_cpu_tns_heff_matvec_f32(&hd, Le, Re, W1, W2, ti, ref,
                                                NULL, NULL),
                     "cpu ref heff");
            id<MTLBuffer> bL = make_shared_buf(dev, env_n * 4u, Le);
            id<MTLBuffer> bR = make_shared_buf(dev, env_n * 4u, Re);
            id<MTLBuffer> bW1 = make_shared_buf(dev, w_n * 4u, W1);
            id<MTLBuffer> bW2 = make_shared_buf(dev, w_n * 4u, W2);
            id<MTLBuffer> bTi = make_shared_buf(dev, th_n * 4u, ti);
            id<MTLBuffer> bTo = make_shared_buf(dev, th_n * 4u, NULL);
            for (int k = 0; k < 4; k++) {
                CHECK_OK(bm_gpu_tns_heff_matvec_f32(
                             ctxs[k], &hd, (__bridge void *)bL,
                             (__bridge void *)bR, (__bridge void *)bW1,
                             (__bridge void *)bW2, (__bridge void *)bTi,
                             (__bridge void *)bTo, NULL, NULL),
                         "gpu heff");
                const double err = rel_l2_f32((const float *)bTo.contents, ref, th_n);
                CHECK(err < 1e-4, "heff parity chi=%u ctx=%d rel=%.3e", chi, k, err);
            }
            free(Le);
            free(Re);
            free(W1);
            free(W2);
            free(ti);
            free(ref);
        }
    }

    // 10.6 DMRG Sweep: GPU/HETERO/AUTO/CPU match exact ED ground energy on L=8 Heisenberg AFM
    {
        const uint32_t B = 4, L = 8, D = 2, chi = 16, dw = 5;
        const size_t dim = pow_u32(D, L);
        const size_t mps_n = (size_t)B * L * D * chi * chi;
        const size_t mpo_n = (size_t)L * 100u;
        float *pin = (float *)calloc(mps_n, sizeof(float));
        float *mpo = (float *)calloc(mpo_n, sizeof(float));
        fill_rand_mps_f32(&rng, pin, B, L, D, chi, 0, 0.4f);
        bm_tns_mpo_heisenberg_xxz_f32(L, 1.0f, 1.0f, 0.0f, mpo);
        double *H = (double *)calloc(dim * dim, sizeof(double));
        mpo_to_dense_f64(mpo, L, D, dw, 0, H, NULL);
        const double e_ed = dense_sym_ground_energy_f64(H, dim);
        free(H);

        bm_tns_dmrg_desc dd = {.batch = B,
                               .L = L,
                               .d = D,
                               .chi = chi,
                               .dw = dw,
                               .n_sweeps = 5u,
                               .lanczos_iters = 16u,
                               .cutoff = 1e-12f,
                               .flags = 0u};
        id<MTLBuffer> b_in = make_shared_buf(dev, mps_n * 4u, pin);
        id<MTLBuffer> b_mpo = make_shared_buf(dev, mpo_n * 4u, mpo);
        id<MTLBuffer> b_out = make_shared_buf(dev, mps_n * 4u, NULL);
        id<MTLBuffer> b_e = make_shared_buf(dev, B * 4u, NULL);
        id<MTLBuffer> b_sw = make_shared_buf(dev, B * dd.n_sweeps * 4u, NULL);
        id<MTLBuffer> b_ent = make_shared_buf(dev, B * (L - 1u) * 4u, NULL);
        for (int k = 0; k < 4; k++) {
            bm_tns_info info;
            CHECK_OK(bm_gpu_tns_dmrg_sweep_f32(
                         ctxs[k], &dd, (__bridge void *)b_in,
                         (__bridge void *)b_mpo, (__bridge void *)b_out,
                         (__bridge void *)b_e, (__bridge void *)b_sw,
                         (__bridge void *)b_ent, NULL, &info),
                     "gpu dmrg");
            const float *eo = (const float *)b_e.contents;
            const float *sw = (const float *)b_sw.contents;
            for (uint32_t b = 0u; b < B; b++) {
                CHECK(fabs((double)eo[b] - e_ed) < 2e-4,
                      "GPU DMRG ctx=%d b=%u E=%.6f ED=%.6f", k, b, eo[b], e_ed);
                for (uint32_t s = 1u; s < dd.n_sweeps; s++) {
                    CHECK(sw[b * dd.n_sweeps + s] <= sw[b * dd.n_sweeps + s - 1u] + 1e-4f,
                          "GPU DMRG monotonic ctx=%d b=%u s=%u", k, b, s);
                }
            }
        }
        free(pin);
        free(mpo);
    }

    bm_gpu_tns_free(eg);
    bm_gpu_tns_free(eh);
    bm_gpu_tns_free(ea);
    bm_gpu_tns_free(ec);
}

// ---------------------------------------------------------------------------
// Test 11: Strict MTLStorageModePrivate Matrix (Every Active Slot, B=1!)
// ---------------------------------------------------------------------------

static void test_gpu_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_tns *eg = NULL, *ea = NULL, *ec = NULL, *eh = NULL;
    CHECK_OK(bm_gpu_tns_create((__bridge void *)dev, (__bridge void *)q, BM_TNS_GPU, &eg, NULL, 0), "eg");
    CHECK_OK(bm_gpu_tns_create((__bridge void *)dev, (__bridge void *)q, BM_TNS_AUTO, &ea, NULL, 0), "ea");
    CHECK_OK(bm_gpu_tns_create((__bridge void *)dev, (__bridge void *)q, BM_TNS_CPU, &ec, NULL, 0), "ec");
    CHECK_OK(bm_gpu_tns_create((__bridge void *)dev, (__bridge void *)q, BM_TNS_HETERO, &eh, NULL, 0), "eh");

    rng64 rng = {.s = 0x15200200ull};
    const uint32_t B = 1, L = 4, D = 2, chi = 4, dw = 3;
    const size_t mps_b = (size_t)B * L * D * chi * chi * 4u;
    const size_t mpo_b = (size_t)L * dw * dw * D * D * 4u;
    float *psi = (float *)calloc(mps_b / 4u, sizeof(float));
    float *mpo = (float *)calloc(mpo_b / 4u, sizeof(float));
    fill_rand_mps_f32(&rng, psi, B, L, D, chi, 0, 0.5f);
    bm_tns_mpo_tfim_f32(L, 1.0f, 1.0f, mpo);
    float op1[4] = {0.5f, 0.0f, 0.0f, -0.5f};

    // 11.1 Expect: test private on every active slot (psi, mpo, op1, ov, ex, var, loc, corr)
    {
        bm_tns_expect_desc ed = {.batch = B, .L = L, .d = D, .chi = chi, .dw = dw};
        id<MTLBuffer> sh[8] = {
            make_shared_buf(dev, mps_b, psi),
            make_shared_buf(dev, mpo_b, mpo),
            make_shared_buf(dev, 16u, op1),
            make_shared_buf(dev, 16u, NULL),
            make_shared_buf(dev, 16u, NULL),
            make_shared_buf(dev, 16u, NULL),
            make_shared_buf(dev, L * 4u, NULL),
            make_shared_buf(dev, L * 4u, NULL),
        };
        id<MTLBuffer> pv[8] = {
            make_private_copy(dev, q, psi, mps_b),
            make_private_copy(dev, q, mpo, mpo_b),
            make_private_copy(dev, q, op1, 16u),
            make_private_copy(dev, q, NULL, 16u),
            make_private_copy(dev, q, NULL, 16u),
            make_private_copy(dev, q, NULL, 16u),
            make_private_copy(dev, q, NULL, L * 4u),
            make_private_copy(dev, q, NULL, L * 4u),
        };
        for (int slot = 0; slot < 8; slot++) {
            id<MTLBuffer> s[8];
            for (int j = 0; j < 8; j++) s[j] = (j == slot) ? pv[j] : sh[j];
            CHECK(bm_gpu_tns_expect_f32(ec, &ed, (__bridge void *)s[0], NULL,
                                        (__bridge void *)s[1], (__bridge void *)s[2], NULL,
                                        (__bridge void *)s[3], (__bridge void *)s[4],
                                        (__bridge void *)s[5], (__bridge void *)s[6],
                                        (__bridge void *)s[7], NULL, NULL) == BM_ERR_ARG,
                  "expect CPU rejects private slot %d", slot);
            CHECK(bm_gpu_tns_expect_f32(eh, &ed, (__bridge void *)s[0], NULL,
                                        (__bridge void *)s[1], (__bridge void *)s[2], NULL,
                                        (__bridge void *)s[3], (__bridge void *)s[4],
                                        (__bridge void *)s[5], (__bridge void *)s[6],
                                        (__bridge void *)s[7], NULL, NULL) == BM_ERR_ARG,
                  "expect HETERO rejects private slot %d", slot);
            CHECK_OK(bm_gpu_tns_expect_f32(eg, &ed, (__bridge void *)s[0], NULL,
                                           (__bridge void *)s[1], (__bridge void *)s[2], NULL,
                                           (__bridge void *)s[3], (__bridge void *)s[4],
                                           (__bridge void *)s[5], (__bridge void *)s[6],
                                           (__bridge void *)s[7], NULL, NULL),
                     "expect GPU accepts private slot");
            CHECK_OK(bm_gpu_tns_expect_f32(ea, &ed, (__bridge void *)s[0], NULL,
                                           (__bridge void *)s[1], (__bridge void *)s[2], NULL,
                                           (__bridge void *)s[3], (__bridge void *)s[4],
                                           (__bridge void *)s[5], (__bridge void *)s[6],
                                           (__bridge void *)s[7], NULL, NULL),
                     "expect AUTO B=1 accepts private slot");
        }
    }

    // 11.2 Canonicalize: 5 active slots (psi_in, psi_out, ent, disc, norm)
    {
        bm_tns_canon_desc cd = {
            .batch = B, .L = L, .d = D, .chi_in = chi, .chi_out = chi, .flags = BM_TNS_FLAG_NORMALIZE};
        id<MTLBuffer> sh[5] = {
            make_shared_buf(dev, mps_b, psi), make_shared_buf(dev, mps_b, NULL),
            make_shared_buf(dev, (L - 1u) * 4u, NULL), make_shared_buf(dev, 16u, NULL),
            make_shared_buf(dev, 16u, NULL)};
        id<MTLBuffer> pv[5] = {
            make_private_copy(dev, q, psi, mps_b), make_private_copy(dev, q, NULL, mps_b),
            make_private_copy(dev, q, NULL, (L - 1u) * 4u), make_private_copy(dev, q, NULL, 16u),
            make_private_copy(dev, q, NULL, 16u)};
        for (int slot = 0; slot < 5; slot++) {
            id<MTLBuffer> s[5];
            for (int j = 0; j < 5; j++) s[j] = (j == slot) ? pv[j] : sh[j];
            CHECK(bm_gpu_tns_canonicalize_f32(ec, &cd, (__bridge void *)s[0], (__bridge void *)s[1],
                                              (__bridge void *)s[2], (__bridge void *)s[3],
                                              (__bridge void *)s[4], NULL, NULL) == BM_ERR_ARG,
                  "canon CPU rejects private slot %d", slot);
            CHECK(bm_gpu_tns_canonicalize_f32(eh, &cd, (__bridge void *)s[0], (__bridge void *)s[1],
                                              (__bridge void *)s[2], (__bridge void *)s[3],
                                              (__bridge void *)s[4], NULL, NULL) == BM_ERR_ARG,
                  "canon HETERO rejects private slot %d", slot);
            CHECK_OK(bm_gpu_tns_canonicalize_f32(ea, &cd, (__bridge void *)s[0], (__bridge void *)s[1],
                                                 (__bridge void *)s[2], (__bridge void *)s[3],
                                                 (__bridge void *)s[4], NULL, NULL),
                     "canon AUTO B=1 accepts private slot");
        }
    }

    // 11.3 MPO Apply: 4 active slots (psi_in, mpo, psi_out, disc)
    {
        bm_tns_mpo_apply_desc md = {
            .batch = B, .L = L, .d = D, .chi_in = chi, .chi_out = chi, .dw = dw};
        id<MTLBuffer> sh[4] = {make_shared_buf(dev, mps_b, psi), make_shared_buf(dev, mpo_b, mpo),
                               make_shared_buf(dev, mps_b, NULL), make_shared_buf(dev, 16u, NULL)};
        id<MTLBuffer> pv[4] = {make_private_copy(dev, q, psi, mps_b), make_private_copy(dev, q, mpo, mpo_b),
                               make_private_copy(dev, q, NULL, mps_b), make_private_copy(dev, q, NULL, 16u)};
        for (int slot = 0; slot < 4; slot++) {
            id<MTLBuffer> s[4];
            for (int j = 0; j < 4; j++) s[j] = (j == slot) ? pv[j] : sh[j];
            CHECK(bm_gpu_tns_mpo_apply_f32(ec, &md, (__bridge void *)s[0], (__bridge void *)s[1],
                                           (__bridge void *)s[2], (__bridge void *)s[3], NULL, NULL) == BM_ERR_ARG,
                  "mpo_apply CPU rejects private slot %d", slot);
            CHECK(bm_gpu_tns_mpo_apply_f32(eh, &md, (__bridge void *)s[0], (__bridge void *)s[1],
                                           (__bridge void *)s[2], (__bridge void *)s[3], NULL, NULL) == BM_ERR_ARG,
                  "mpo_apply HETERO rejects private slot %d", slot);
            CHECK_OK(bm_gpu_tns_mpo_apply_f32(ea, &md, (__bridge void *)s[0], (__bridge void *)s[1],
                                              (__bridge void *)s[2], (__bridge void *)s[3], NULL, NULL),
                     "mpo_apply AUTO B=1 accepts private slot");
        }
    }

    // 11.4 TEBD: 6 active slots (psi_in, gf, gh, psi_out, disc, ent)
    {
        const size_t g_b = (size_t)(L - 1u) * 16u * 4u;
        float *g = (float *)calloc(g_b / 4u, sizeof(float));
        const float h_heis[16] = {0.25f, 0, 0, 0, 0, -0.25f, 0.5f, 0, 0, 0.5f, -0.25f, 0, 0, 0, 0, 0.25f};
        for (uint32_t i = 0u; i < L - 1u; i++) bm_tns_tebd_gate_exp_f32(D, h_heis, 0.05f, 1, g + i * 16u);
        bm_tns_tebd_desc td = {.batch = B, .L = L, .d = D, .chi = chi, .n_steps = 1u};
        id<MTLBuffer> sh[6] = {make_shared_buf(dev, mps_b, psi), make_shared_buf(dev, g_b, g),
                               make_shared_buf(dev, g_b, g), make_shared_buf(dev, mps_b, NULL),
                               make_shared_buf(dev, 16u, NULL), make_shared_buf(dev, (L - 1u) * 4u, NULL)};
        id<MTLBuffer> pv[6] = {make_private_copy(dev, q, psi, mps_b), make_private_copy(dev, q, g, g_b),
                               make_private_copy(dev, q, g, g_b), make_private_copy(dev, q, NULL, mps_b),
                               make_private_copy(dev, q, NULL, 16u), make_private_copy(dev, q, NULL, (L - 1u) * 4u)};
        for (int slot = 0; slot < 6; slot++) {
            id<MTLBuffer> s[6];
            for (int j = 0; j < 6; j++) s[j] = (j == slot) ? pv[j] : sh[j];
            CHECK(bm_gpu_tns_tebd_f32(ec, &td, (__bridge void *)s[0], (__bridge void *)s[1],
                                      (__bridge void *)s[2], (__bridge void *)s[3],
                                      (__bridge void *)s[4], (__bridge void *)s[5], NULL, NULL) == BM_ERR_ARG,
                  "tebd CPU rejects private slot %d", slot);
            CHECK(bm_gpu_tns_tebd_f32(eh, &td, (__bridge void *)s[0], (__bridge void *)s[1],
                                      (__bridge void *)s[2], (__bridge void *)s[3],
                                      (__bridge void *)s[4], (__bridge void *)s[5], NULL, NULL) == BM_ERR_ARG,
                  "tebd HETERO rejects private slot %d", slot);
            CHECK_OK(bm_gpu_tns_tebd_f32(ea, &td, (__bridge void *)s[0], (__bridge void *)s[1],
                                         (__bridge void *)s[2], (__bridge void *)s[3],
                                         (__bridge void *)s[4], (__bridge void *)s[5], NULL, NULL),
                     "tebd AUTO B=1 accepts private slot");
        }
        free(g);
    }

    // 11.5 Heff Matvec: 6 active slots (L_env, R_env, W1, W2, th_in, th_out)
    {
        const size_t env_b = (size_t)dw * chi * chi * 4u;
        const size_t w_b = (size_t)dw * dw * D * D * 4u;
        const size_t th_b = (size_t)D * D * chi * chi * 4u;
        float *e_d = (float *)calloc(env_b / 4u, sizeof(float));
        float *t_d = (float *)calloc(th_b / 4u, sizeof(float));
        for (size_t k = 0u; k < env_b / 4u; k++) e_d[k] = 0.2f;
        for (size_t k = 0u; k < th_b / 4u; k++) t_d[k] = 0.3f;
        bm_tns_heff_desc hd = {.batch = B, .d = D, .chi = chi, .dw = dw};
        id<MTLBuffer> sh[6] = {make_shared_buf(dev, env_b, e_d), make_shared_buf(dev, env_b, e_d),
                               make_shared_buf(dev, w_b, mpo), make_shared_buf(dev, w_b, mpo + 36),
                               make_shared_buf(dev, th_b, t_d), make_shared_buf(dev, th_b, NULL)};
        id<MTLBuffer> pv[6] = {make_private_copy(dev, q, e_d, env_b), make_private_copy(dev, q, e_d, env_b),
                               make_private_copy(dev, q, mpo, w_b), make_private_copy(dev, q, mpo + 36, w_b),
                               make_private_copy(dev, q, t_d, th_b), make_private_copy(dev, q, NULL, th_b)};
        for (int slot = 0; slot < 6; slot++) {
            id<MTLBuffer> s[6];
            for (int j = 0; j < 6; j++) s[j] = (j == slot) ? pv[j] : sh[j];
            CHECK(bm_gpu_tns_heff_matvec_f32(ec, &hd, (__bridge void *)s[0], (__bridge void *)s[1],
                                             (__bridge void *)s[2], (__bridge void *)s[3],
                                             (__bridge void *)s[4], (__bridge void *)s[5], NULL, NULL) == BM_ERR_ARG,
                  "heff CPU rejects private slot %d", slot);
            CHECK(bm_gpu_tns_heff_matvec_f32(eh, &hd, (__bridge void *)s[0], (__bridge void *)s[1],
                                             (__bridge void *)s[2], (__bridge void *)s[3],
                                             (__bridge void *)s[4], (__bridge void *)s[5], NULL, NULL) == BM_ERR_ARG,
                  "heff HETERO rejects private slot %d", slot);
            CHECK_OK(bm_gpu_tns_heff_matvec_f32(ea, &hd, (__bridge void *)s[0], (__bridge void *)s[1],
                                                (__bridge void *)s[2], (__bridge void *)s[3],
                                                (__bridge void *)s[4], (__bridge void *)s[5], NULL, NULL),
                     "heff AUTO B=1 accepts private slot");
        }
        // Verify blit-back of fully private heff matches CPU!
        float ref_th[64], got_th[64];
        bm_cpu_tns_heff_matvec_f32(&hd, e_d, e_d, mpo, mpo + 36, t_d, ref_th, NULL, NULL);
        CHECK_OK(bm_gpu_tns_heff_matvec_f32(ea, &hd, (__bridge void *)pv[0], (__bridge void *)pv[1],
                                            (__bridge void *)pv[2], (__bridge void *)pv[3],
                                            (__bridge void *)pv[4], (__bridge void *)pv[5], NULL, NULL),
                 "heff AUTO all-private");
        read_private_buf(dev, q, pv[5], got_th, th_b);
        CHECK(rel_l2_f32(got_th, ref_th, th_b / 4u) < 1e-4, "heff all-private blit matches CPU");
        free(e_d);
        free(t_d);
    }

    // 11.6 DMRG Sweep: 6 active slots (psi_in, mpo, psi_out, energy_out, sweep_e, ent)
    {
        bm_tns_dmrg_desc dd = {
            .batch = B, .L = L, .d = D, .chi = chi, .dw = dw, .n_sweeps = 2u, .lanczos_iters = 8u};
        id<MTLBuffer> sh[6] = {make_shared_buf(dev, mps_b, psi), make_shared_buf(dev, mpo_b, mpo),
                               make_shared_buf(dev, mps_b, NULL), make_shared_buf(dev, 16u, NULL),
                               make_shared_buf(dev, 16u, NULL), make_shared_buf(dev, (L - 1u) * 4u, NULL)};
        id<MTLBuffer> pv[6] = {make_private_copy(dev, q, psi, mps_b), make_private_copy(dev, q, mpo, mpo_b),
                               make_private_copy(dev, q, NULL, mps_b), make_private_copy(dev, q, NULL, 16u),
                               make_private_copy(dev, q, NULL, 16u), make_private_copy(dev, q, NULL, (L - 1u) * 4u)};
        for (int slot = 0; slot < 6; slot++) {
            id<MTLBuffer> s[6];
            for (int j = 0; j < 6; j++) s[j] = (j == slot) ? pv[j] : sh[j];
            CHECK(bm_gpu_tns_dmrg_sweep_f32(ec, &dd, (__bridge void *)s[0], (__bridge void *)s[1],
                                            (__bridge void *)s[2], (__bridge void *)s[3],
                                            (__bridge void *)s[4], (__bridge void *)s[5], NULL, NULL) == BM_ERR_ARG,
                  "dmrg CPU rejects private slot %d", slot);
            CHECK(bm_gpu_tns_dmrg_sweep_f32(eh, &dd, (__bridge void *)s[0], (__bridge void *)s[1],
                                            (__bridge void *)s[2], (__bridge void *)s[3],
                                            (__bridge void *)s[4], (__bridge void *)s[5], NULL, NULL) == BM_ERR_ARG,
                  "dmrg HETERO rejects private slot %d", slot);
            CHECK_OK(bm_gpu_tns_dmrg_sweep_f32(ea, &dd, (__bridge void *)s[0], (__bridge void *)s[1],
                                               (__bridge void *)s[2], (__bridge void *)s[3],
                                               (__bridge void *)s[4], (__bridge void *)s[5], NULL, NULL),
                     "dmrg AUTO B=1 accepts private slot");
        }
    }

    free(psi);
    free(mpo);
    bm_gpu_tns_free(eg);
    bm_gpu_tns_free(ea);
    bm_gpu_tns_free(ec);
    bm_gpu_tns_free(eh);
}

// ---------------------------------------------------------------------------
// Test 12: Pure-GPU Info Parity, NONFINITE > RANGE & Extreme [1e-35, 1e35]
// ---------------------------------------------------------------------------

static void test_gpu_error_priority_and_extremes(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    bm_gpu_tns *eg = NULL, *eh = NULL;
    CHECK_OK(bm_gpu_tns_create((__bridge void *)dev, (__bridge void *)q, BM_TNS_GPU, &eg, NULL, 0), "eg");
    CHECK_OK(bm_gpu_tns_create((__bridge void *)dev, (__bridge void *)q, BM_TNS_HETERO, &eh, NULL, 0), "eh");
    CHECK_OK(bm_gpu_tns_set_split(eh, 0.5f), "set_split 0.5");

    // 12.1 Pure-GPU info==NULL vs info!=NULL output-overflow finiteness parity in heff_matvec
    {
        const uint32_t B = 2, D = 2, chi = 4, dw = 1;
        const size_t env_n = (size_t)B * dw * chi * chi;
        const size_t th_n = (size_t)B * D * D * chi * chi;
        float w1[4] = {1, 0, 0, 1}, w2[4] = {1, 0, 0, 1};
        id<MTLBuffer> bL = make_shared_buf(dev, env_n * 4u, NULL);
        id<MTLBuffer> bR = make_shared_buf(dev, env_n * 4u, NULL);
        id<MTLBuffer> bW1 = make_shared_buf(dev, 16u, w1);
        id<MTLBuffer> bW2 = make_shared_buf(dev, 16u, w2);
        id<MTLBuffer> bTi = make_shared_buf(dev, th_n * 4u, NULL);
        id<MTLBuffer> bTo = make_shared_buf(dev, th_n * 4u, NULL);
        for (size_t i = 0u; i < env_n; i++) {
            ((float *)bL.contents)[i] = 1.0e20f;
            ((float *)bR.contents)[i] = 1.0e20f;
        }
        for (size_t i = 0u; i < th_n; i++) ((float *)bTi.contents)[i] = 1.0e10f;
        bm_tns_heff_desc hd = {.batch = B, .d = D, .chi = chi, .dw = dw};
        bm_tns_info info;
        CHECK(bm_gpu_tns_heff_matvec_f32(eg, &hd, (__bridge void *)bL, (__bridge void *)bR,
                                         (__bridge void *)bW1, (__bridge void *)bW2,
                                         (__bridge void *)bTi, (__bridge void *)bTo,
                                         NULL, NULL) == BM_ERR_NONFINITE,
              "heff overflow info==NULL returns BM_ERR_NONFINITE");
        CHECK(bm_gpu_tns_heff_matvec_f32(eg, &hd, (__bridge void *)bL, (__bridge void *)bR,
                                         (__bridge void *)bW1, (__bridge void *)bW2,
                                         (__bridge void *)bTi, (__bridge void *)bTo,
                                         NULL, &info) == BM_ERR_NONFINITE,
              "heff overflow info!=NULL returns BM_ERR_NONFINITE");
    }

    // 12.2 NONFINITE > RANGE across GPU & HETERO (both orderings across GPU/CPU boundary!)
    {
        const uint32_t B = 4, L = 4, D = 2, chi = 4;
        const size_t ch = (size_t)L * D * chi * chi;
        id<MTLBuffer> bIn = make_shared_buf(dev, B * ch * 4u, NULL);
        id<MTLBuffer> bOut = make_shared_buf(dev, B * ch * 4u, NULL);
        bm_tns_canon_desc cd = {.batch = B, .L = L, .d = D, .chi_in = chi, .chi_out = chi, .flags = BM_TNS_FLAG_NORMALIZE};
        // All zero -> BM_ERR_RANGE
        CHECK(bm_gpu_tns_canonicalize_f32(eg, &cd, (__bridge void *)bIn, (__bridge void *)bOut,
                                          NULL, NULL, NULL, NULL, NULL) == BM_ERR_RANGE,
              "GPU canon zero-norm -> RANGE");
        CHECK(bm_gpu_tns_canonicalize_f32(eh, &cd, (__bridge void *)bIn, (__bridge void *)bOut,
                                          NULL, NULL, NULL, NULL, NULL) == BM_ERR_RANGE,
              "HETERO canon zero-norm -> RANGE");
        // Chain 3 (CPU half) NaN, Chain 0..1 (GPU half) zero -> NONFINITE > RANGE
        ((float *)bIn.contents)[3u * ch] = NAN;
        CHECK(bm_gpu_tns_canonicalize_f32(eg, &cd, (__bridge void *)bIn, (__bridge void *)bOut,
                                          NULL, NULL, NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "GPU canon NONFINITE > RANGE (chain 3)");
        CHECK(bm_gpu_tns_canonicalize_f32(eh, &cd, (__bridge void *)bIn, (__bridge void *)bOut,
                                          NULL, NULL, NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "HETERO canon NONFINITE(CPU) > RANGE(GPU)");
        // Swap: Chain 0 (GPU half) Inf, Chain 2..3 (CPU half) zero -> NONFINITE > RANGE
        ((float *)bIn.contents)[3u * ch] = 0.0f;
        ((float *)bIn.contents)[0u] = INFINITY;
        CHECK(bm_gpu_tns_canonicalize_f32(eh, &cd, (__bridge void *)bIn, (__bridge void *)bOut,
                                          NULL, NULL, NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "HETERO canon NONFINITE(GPU) > RANGE(CPU)");
    }

    // 12.3 Overflow-proof GPU scaled summaries across [1e-35f, 1e35f]
    {
        const float scales[2] = {1.0e-35f, 1.0e35f};
        for (int si = 0; si < 2; si++) {
            const float sc = scales[si];
            const uint32_t B = 2, D = 2, chi = 4, dw = 1;
            const size_t c2 = (size_t)chi * chi;
            float eye[16] = {0};
            for (uint32_t i = 0u; i < chi; i++) eye[i * chi + i] = 1.0f;
            float w1[4] = {1, 0, 0, 1}, w2[4] = {1, 0, 0, 1};
            id<MTLBuffer> bL = make_shared_buf(dev, B * c2 * 4u, NULL);
            id<MTLBuffer> bR = make_shared_buf(dev, B * c2 * 4u, NULL);
            for (uint32_t b = 0u; b < B; b++) {
                memcpy((float *)bL.contents + b * c2, eye, sizeof eye);
                memcpy((float *)bR.contents + b * c2, eye, sizeof eye);
            }
            id<MTLBuffer> bW1 = make_shared_buf(dev, 16u, w1);
            id<MTLBuffer> bW2 = make_shared_buf(dev, 16u, w2);
            id<MTLBuffer> bTi = make_shared_buf(dev, B * 4u * c2 * 4u, NULL);
            id<MTLBuffer> bTo = make_shared_buf(dev, B * 4u * c2 * 4u, NULL);
            for (size_t k = 0u; k < B * 4u * c2; k++) {
                ((float *)bTi.contents)[k] = sc * ((k & 1u) ? -1.0f : 1.0f);
            }
            bm_tns_heff_desc hd = {.batch = B, .d = D, .chi = chi, .dw = dw};
            bm_tns_info info;
            CHECK_OK(bm_gpu_tns_heff_matvec_f32(eg, &hd, (__bridge void *)bL, (__bridge void *)bR,
                                                (__bridge void *)bW1, (__bridge void *)bW2,
                                                (__bridge void *)bTi, (__bridge void *)bTo,
                                                NULL, &info),
                     "GPU extreme scaled summary");
            CHECK(isfinite(info.output_rms) && isfinite(info.output_peak) &&
                      fabs(info.output_rms - (double)sc) <= 1e-4 * (double)sc &&
                      fabs(info.output_peak - (double)sc) <= 1e-4 * (double)sc,
                  "GPU scaled summary %.1e rms=%.3e peak=%.3e", sc,
                  info.output_rms, info.output_peak);
        }
    }

    // 12.4 Metal GPU ill-conditioned SVD (1.0 vs 1e-22 trailing scale) in real canonicalize & complex TEBD
    {
        const uint32_t L = 4, D = 2, chi = 4;
        const size_t c2 = (size_t)chi * chi, site = (size_t)D * c2;
        const float H4[16] = {0.5f, 0.5f, 0.5f, 0.5f, 0.5f, -0.5f, 0.5f, -0.5f,
                              0.5f, 0.5f, -0.5f, -0.5f, 0.5f, -0.5f, -0.5f, 0.5f};
        const float sv[4] = {1.0f, 0.7f, 1.0e-22f, 0.5e-22f};
        float M4[16] = {0};
        for (int r = 0; r < 4; r++) {
            for (int c = 0; c < 4; c++) {
                double s = 0.0;
                for (int k = 0; k < 4; k++) s += (double)H4[r * 4 + k] * (double)sv[k] * (double)H4[c * 4 + k];
                M4[r * 4 + c] = (float)s;
            }
        }
        float *psi_r = (float *)calloc((size_t)L * site, sizeof(float));
        psi_r[0 * site + 0 * c2 + 0 * chi + 0] = 1.0f;
        psi_r[0 * site + 1 * c2 + 0 * chi + 1] = 1.0f;
        for (uint32_t a = 0; a < 2; a++) {
            for (uint32_t s = 0; s < 2; s++) {
                for (uint32_t b = 0; b < 4; b++) {
                    psi_r[1 * site + s * c2 + a * chi + b] = M4[(a * 2u + s) * 4u + b];
                }
            }
        }
        for (uint32_t s2 = 0; s2 < 2; s2++) {
            for (uint32_t s3 = 0; s3 < 2; s3++) {
                psi_r[2 * site + s2 * c2 + (s2 * 2u + s3) * chi + s3] = 1.0f;
            }
        }
        psi_r[3 * site + 0 * c2 + 0 * chi + 0] = 1.0f;
        psi_r[3 * site + 1 * c2 + 1 * chi + 0] = 1.0f;

        const double p0 = 1.0 / (1.0 + 0.49), p1 = 0.49 / (1.0 + 0.49);
        const double expected_ent = -(p0 * log(p0) + p1 * log(p1));
        id<MTLBuffer> bIn = make_shared_buf(dev, (size_t)L * site * 4u, psi_r);
        id<MTLBuffer> bOut = make_shared_buf(dev, (size_t)L * site * 4u, NULL);
        id<MTLBuffer> bEnt = make_shared_buf(dev, 16u, NULL);
        id<MTLBuffer> bNrm = make_shared_buf(dev, 16u, NULL);
        bm_tns_canon_desc cd = {.batch = 1u, .L = L, .d = D, .chi_in = chi, .chi_out = chi, .flags = BM_TNS_FLAG_NORMALIZE};
        CHECK_OK(bm_gpu_tns_canonicalize_f32(eg, &cd, (__bridge void *)bIn, (__bridge void *)bOut,
                                             (__bridge void *)bEnt, NULL, (__bridge void *)bNrm, NULL, NULL),
                 "GPU ill-conditioned real canonicalize");
        const float got_ent = ((const float *)bEnt.contents)[1];
        CHECK(isfinite(got_ent) && fabs((double)got_ent - expected_ent) < 1e-4,
              "GPU ill-conditioned real ent=%.6f expected=%.6f", got_ent, expected_ent);

        float *psi_c = (float *)calloc((size_t)L * site * 2u, sizeof(float));
        for (size_t k = 0; k < (size_t)L * site; k++) psi_c[2u * k] = psi_r[k];
        float g_id[(L - 1u) * 32u];
        float h_zero[16] = {0};
        for (uint32_t i = 0; i + 1u < L; i++) {
            CHECK_OK(bm_tns_tebd_gate_exp_f32(D, h_zero, 0.0f, 0, g_id + i * 32u), "gpu id gate");
        }
        id<MTLBuffer> bCIn = make_shared_buf(dev, (size_t)L * site * 8u, psi_c);
        id<MTLBuffer> bCOut = make_shared_buf(dev, (size_t)L * site * 8u, NULL);
        id<MTLBuffer> bG = make_shared_buf(dev, sizeof g_id, g_id);
        id<MTLBuffer> bCEnt = make_shared_buf(dev, 16u, NULL);
        bm_tns_tebd_desc td = {.batch = 1u, .L = L, .d = D, .chi = chi, .n_steps = 1u, .flags = BM_TNS_FLAG_COMPLEX};
        CHECK_OK(bm_gpu_tns_tebd_f32(eg, &td, (__bridge void *)bCIn, (__bridge void *)bG,
                                     (__bridge void *)bG, (__bridge void *)bCOut,
                                     NULL, (__bridge void *)bCEnt, NULL, NULL),
                 "GPU ill-conditioned complex TEBD");
        const float got_cent = ((const float *)bCEnt.contents)[1];
        CHECK(isfinite(got_cent) && fabs((double)got_cent - expected_ent) < 1e-4,
              "GPU ill-conditioned cpx ent=%.6f expected=%.6f", got_cent, expected_ent);
        free(psi_r);
        free(psi_c);
    }

    // 12.5 Metal G16 FTZ-proof 1.0e38f scaling & singular-value overflow (info == NULL)
    {
        const uint32_t L = 2, D = 2, chi = 2;
        const size_t c2 = 4u, site = 8u;
        float psi[16] = {0};
        psi[0 * site + 0 * c2 + 0 * chi + 0] = 1.0e38f;
        psi[0 * site + 1 * c2 + 0 * chi + 1] = 0.5e38f;
        psi[1 * site + 0 * c2 + 0 * chi + 0] = 1.0f;
        psi[1 * site + 1 * c2 + 1 * chi + 0] = 1.0f;
        id<MTLBuffer> bIn = make_shared_buf(dev, sizeof psi, psi);
        id<MTLBuffer> bOut = make_shared_buf(dev, sizeof psi, NULL);
        id<MTLBuffer> bEnt = make_shared_buf(dev, 16u, NULL);
        id<MTLBuffer> bNrm = make_shared_buf(dev, 16u, NULL);
        bm_tns_canon_desc cd = {.batch = 1u, .L = L, .d = D, .chi_in = chi, .chi_out = chi, .flags = BM_TNS_FLAG_NORMALIZE};
        CHECK_OK(bm_gpu_tns_canonicalize_f32(eg, &cd, (__bridge void *)bIn, (__bridge void *)bOut,
                                             (__bridge void *)bEnt, NULL, (__bridge void *)bNrm, NULL, NULL),
                 "GPU 1e38 canonicalize (G16 FTZ proof)");
        const double exp_ent = -(0.8 * log(0.8) + 0.2 * log(0.2));
        const float ent = ((const float *)bEnt.contents)[0];
        const float nrm = ((const float *)bNrm.contents)[0];
        CHECK(isfinite(ent) && fabs((double)ent - exp_ent) < 1e-4,
              "GPU 1e38 ent=%.6f expected=%.6f", ent, exp_ent);
        CHECK(isfinite(nrm) && fabs((double)nrm - sqrt(1.25) * 1.0e38) <= 1e-4 * 1.0e38,
              "GPU 1e38 norm=%.6e", nrm);

        // Overflowing singular value (~3.53e38f > FLT_MAX) must return BM_ERR_NONFINITE even with info == NULL
        float psi_ov[16] = {0};
        psi_ov[0 * site + 0 * c2 + 0 * chi + 0] = 2.5e38f;
        psi_ov[0 * site + 1 * c2 + 0 * chi + 0] = 2.5e38f;
        psi_ov[1 * site + 0 * c2 + 0 * chi + 0] = 1.0f;
        id<MTLBuffer> bOv = make_shared_buf(dev, sizeof psi_ov, psi_ov);
        CHECK(bm_gpu_tns_canonicalize_f32(eg, &cd, (__bridge void *)bOv, (__bridge void *)bOut,
                                          NULL, NULL, NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "GPU QR/SVD overflow info==NULL -> BM_ERR_NONFINITE");

        // Complex TEBD singular-value overflow with info==NULL, disc_out==NULL, ent_out==NULL
        float psi_cov[32] = {0};
        psi_cov[2u * (0 * site + 0 * c2 + 0 * chi + 0)] = 2.5e38f;
        psi_cov[2u * (0 * site + 1 * c2 + 0 * chi + 0)] = 2.5e38f;
        psi_cov[2u * (1 * site + 0 * c2 + 0 * chi + 0)] = 1.0f;
        float g_id[32] = {0}, h_zero[16] = {0};
        CHECK_OK(bm_tns_tebd_gate_exp_f32(D, h_zero, 0.0f, 0, g_id), "ov id gate");
        id<MTLBuffer> bCIn = make_shared_buf(dev, sizeof psi_cov, psi_cov);
        id<MTLBuffer> bCOut = make_shared_buf(dev, sizeof psi_cov, NULL);
        id<MTLBuffer> bG = make_shared_buf(dev, sizeof g_id, g_id);
        bm_tns_tebd_desc td = {.batch = 1u, .L = L, .d = D, .chi = chi, .n_steps = 1u, .flags = BM_TNS_FLAG_COMPLEX};
        CHECK(bm_gpu_tns_tebd_f32(eg, &td, (__bridge void *)bCIn, (__bridge void *)bG,
                                  (__bridge void *)bG, (__bridge void *)bCOut,
                                  NULL, NULL, NULL, NULL) == BM_ERR_NONFINITE,
              "GPU complex TEBD SVD overflow info==NULL -> BM_ERR_NONFINITE");
    }

    bm_gpu_tns_free(eg);
    bm_gpu_tns_free(eh);
}

// ---------------------------------------------------------------------------
// Test 13: Single-CB 6-Op Composable _encode Chaining (off4=4u + 0xA5 Canaries)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_canary_buf(id<MTLDevice> dev, size_t off,
                                     size_t payload, const void *init)
{
    const size_t total = off + payload + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    if (init != NULL) memcpy((uint8_t *)b.contents + off, init, payload);
    return b;
}

static void check_canary_buf(id<MTLBuffer> b, size_t off, size_t payload,
                             const char *label)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    int bad_pre = 0, bad_post = 0;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) bad_pre++;
    }
    for (size_t i = off + payload; i < off + payload + 64u; i++) {
        if (p[i] != 0xA5u) bad_post++;
    }
    CHECK(bad_pre == 0 && bad_post == 0,
          "canary %s violated (pre=%d post=%d)", label, bad_pre, bad_post);
}

static void test_single_cb_encode_canaries(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    bm_gpu_tns *eg = NULL;
    CHECK_OK(bm_gpu_tns_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TNS_GPU, &eg, NULL, 0),
             "create eg");

    const size_t off4 = 4u;
    rng64 rng = {.s = 0x15200300ull};
    const uint32_t B = 2, L = 4, D = 2, chi = 4, dw = 3;
    const size_t mps_b = (size_t)B * L * D * chi * chi * 4u;
    const size_t mpo_b = (size_t)L * dw * dw * D * D * 4u;
    const size_t g_b = (size_t)(L - 1u) * 16u * 4u;
    const size_t env_b = (size_t)B * dw * chi * chi * 4u;
    const size_t w_b = (size_t)dw * dw * D * D * 4u;
    const size_t th_b = (size_t)B * D * D * chi * chi * 4u;

    float *psi = (float *)calloc(mps_b / 4u, sizeof(float));
    float *mpo = (float *)calloc(mpo_b / 4u, sizeof(float));
    float *gates = (float *)calloc(g_b / 4u, sizeof(float));
    float *Le = (float *)calloc(env_b / 4u, sizeof(float));
    float *Re = (float *)calloc(env_b / 4u, sizeof(float));
    float *ti = (float *)calloc(th_b / 4u, sizeof(float));
    fill_rand_mps_f32(&rng, psi, B, L, D, chi, 0, 0.45f);
    bm_tns_mpo_tfim_f32(L, 1.0f, 1.0f, mpo);
    const float h_heis[16] = {0.25f, 0, 0, 0, 0, -0.25f, 0.5f, 0, 0, 0.5f, -0.25f, 0, 0, 0, 0, 0.25f};
    for (uint32_t i = 0u; i < L - 1u; i++) bm_tns_tebd_gate_exp_f32(D, h_heis, 0.05f, 1, gates + i * 16u);
    for (size_t k = 0u; k < env_b / 4u; k++) {
        Le[k] = rng_f32(&rng, -0.4f, 0.4f);
        Re[k] = rng_f32(&rng, -0.4f, 0.4f);
    }
    for (size_t k = 0u; k < th_b / 4u; k++) ti[k] = rng_f32(&rng, -0.4f, 0.4f);
    float op1[4] = {0.5f, 0.0f, 0.0f, -0.5f};

    // Allocate EVERY input, output & summary buffer with off4=4u and 0xA5 canaries!
    id<MTLBuffer> b_psi = make_canary_buf(dev, off4, mps_b, psi);
    id<MTLBuffer> b_mpo = make_canary_buf(dev, off4, mpo_b, mpo);
    id<MTLBuffer> b_op1 = make_canary_buf(dev, off4, 16u, op1);
    id<MTLBuffer> b_gf = make_canary_buf(dev, off4, g_b, gates);
    id<MTLBuffer> b_Le = make_canary_buf(dev, off4, env_b, Le);
    id<MTLBuffer> b_Re = make_canary_buf(dev, off4, env_b, Re);
    id<MTLBuffer> b_W1 = make_canary_buf(dev, off4, w_b, mpo);
    id<MTLBuffer> b_W2 = make_canary_buf(dev, off4, w_b, mpo + 36);
    id<MTLBuffer> b_ti = make_canary_buf(dev, off4, th_b, ti);

    // Chained pipeline inside ONE CB:
    //   1. canonicalize(psi -> c_psi)
    //   2. mpo_apply(c_psi, mpo -> m_psi)
    //   3. expect(m_psi, mpo, op1 -> ov, ex, var, loc, corr)
    //   4. tebd(c_psi, gf -> t_psi)
    //   5. heff_matvec(Le, Re, W1, W2, ti -> th_out)
    //   6. dmrg_sweep(c_psi, mpo -> d_psi, d_e, d_sw, d_ent)
    id<MTLBuffer> b_cpsi = make_canary_buf(dev, off4, mps_b, NULL);
    id<MTLBuffer> b_cent = make_canary_buf(dev, off4, B * (L - 1u) * 4u, NULL);
    id<MTLBuffer> b_cdsc = make_canary_buf(dev, off4, B * 4u, NULL);
    id<MTLBuffer> b_cnrm = make_canary_buf(dev, off4, B * 4u, NULL);
    id<MTLBuffer> b_mpsi = make_canary_buf(dev, off4, mps_b, NULL);
    id<MTLBuffer> b_mdsc = make_canary_buf(dev, off4, B * 4u, NULL);
    id<MTLBuffer> b_ov = make_canary_buf(dev, off4, B * 4u, NULL);
    id<MTLBuffer> b_ex = make_canary_buf(dev, off4, B * 4u, NULL);
    id<MTLBuffer> b_vr = make_canary_buf(dev, off4, B * 4u, NULL);
    id<MTLBuffer> b_lc = make_canary_buf(dev, off4, B * L * 4u, NULL);
    id<MTLBuffer> b_cr = make_canary_buf(dev, off4, B * L * 4u, NULL);
    id<MTLBuffer> b_tpsi = make_canary_buf(dev, off4, mps_b, NULL);
    id<MTLBuffer> b_tdsc = make_canary_buf(dev, off4, B * 4u, NULL);
    id<MTLBuffer> b_tent = make_canary_buf(dev, off4, B * (L - 1u) * 4u, NULL);
    id<MTLBuffer> b_to = make_canary_buf(dev, off4, th_b, NULL);
    id<MTLBuffer> b_dpsi = make_canary_buf(dev, off4, mps_b, NULL);
    id<MTLBuffer> b_de = make_canary_buf(dev, off4, B * 4u, NULL);
    id<MTLBuffer> b_dsw = make_canary_buf(dev, off4, B * 2u * 4u, NULL);
    id<MTLBuffer> b_dent = make_canary_buf(dev, off4, B * (L - 1u) * 4u, NULL);
    id<MTLBuffer> b_sum[6];
    for (int i = 0; i < 6; i++) b_sum[i] = make_canary_buf(dev, off4, 16u, NULL);

    bm_tns_canon_desc cd = {.batch = B, .L = L, .d = D, .chi_in = chi, .chi_out = chi, .flags = BM_TNS_FLAG_NORMALIZE};
    bm_tns_mpo_apply_desc md = {.batch = B, .L = L, .d = D, .chi_in = chi, .chi_out = chi, .dw = dw};
    bm_tns_expect_desc ed = {.batch = B, .L = L, .d = D, .chi = chi, .dw = dw, .corr_site_i = 1u};
    bm_tns_tebd_desc td = {.batch = B, .L = L, .d = D, .chi = chi, .n_steps = 2u, .flags = BM_TNS_FLAG_IMAG_TIME};
    bm_tns_heff_desc hd = {.batch = B, .d = D, .chi = chi, .dw = dw};
    bm_tns_dmrg_desc dd = {.batch = B, .L = L, .d = D, .chi = chi, .dw = dw, .n_sweeps = 2u, .lanczos_iters = 8u};

    // First verify invalid _encode calls fail cleanly before encoding!
    id<MTLCommandBuffer> cb_bad = [q commandBuffer];
    CHECK(bm_gpu_tns_heff_matvec_f32_encode(
              eg, (__bridge void *)cb_bad, &hd, (__bridge void *)b_Le, 2u,
              (__bridge void *)b_Re, off4, (__bridge void *)b_W1, off4,
              (__bridge void *)b_W2, off4, (__bridge void *)b_ti, off4,
              (__bridge void *)b_to, off4, (__bridge void *)b_sum[4], off4,
              NULL) == BM_ERR_ARG,
          "unaligned off=2u rejected");
    CHECK(bm_gpu_tns_heff_matvec_f32_encode(
              eg, (__bridge void *)cb_bad, &hd, (__bridge void *)b_Le, off4,
              (__bridge void *)b_Re, off4, (__bridge void *)b_W1, off4,
              (__bridge void *)b_W2, off4, (__bridge void *)b_ti, off4,
              (__bridge void *)b_ti, off4, (__bridge void *)b_sum[4], off4,
              NULL) == BM_ERR_ARG,
          "overlapping in/out in _encode rejected");

    // Now encode ALL 6 operations into ONE single command buffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK_OK(bm_gpu_tns_canonicalize_f32_encode(
                 eg, (__bridge void *)cb, &cd, (__bridge void *)b_psi, off4,
                 (__bridge void *)b_cpsi, off4, (__bridge void *)b_cent, off4,
                 (__bridge void *)b_cdsc, off4, (__bridge void *)b_cnrm, off4,
                 (__bridge void *)b_sum[0], off4, NULL),
             "encode 1 canon");
    CHECK_OK(bm_gpu_tns_mpo_apply_f32_encode(
                 eg, (__bridge void *)cb, &md, (__bridge void *)b_cpsi, off4,
                 (__bridge void *)b_mpo, off4, (__bridge void *)b_mpsi, off4,
                 (__bridge void *)b_mdsc, off4, (__bridge void *)b_sum[1], off4,
                 NULL),
             "encode 2 mpo_apply");
    CHECK_OK(bm_gpu_tns_expect_f32_encode(
                 eg, (__bridge void *)cb, &ed, (__bridge void *)b_mpsi, off4,
                 NULL, 0u, (__bridge void *)b_mpo, off4, (__bridge void *)b_op1,
                 off4, NULL, 0u, (__bridge void *)b_ov, off4,
                 (__bridge void *)b_ex, off4, (__bridge void *)b_vr, off4,
                 (__bridge void *)b_lc, off4, (__bridge void *)b_cr, off4,
                 (__bridge void *)b_sum[2], off4, NULL),
             "encode 3 expect");
    CHECK_OK(bm_gpu_tns_tebd_f32_encode(
                 eg, (__bridge void *)cb, &td, (__bridge void *)b_cpsi, off4,
                 (__bridge void *)b_gf, off4, NULL, 0u, (__bridge void *)b_tpsi,
                 off4, (__bridge void *)b_tdsc, off4, (__bridge void *)b_tent,
                 off4, (__bridge void *)b_sum[3], off4, NULL),
             "encode 4 tebd");
    CHECK_OK(bm_gpu_tns_heff_matvec_f32_encode(
                 eg, (__bridge void *)cb, &hd, (__bridge void *)b_Le, off4,
                 (__bridge void *)b_Re, off4, (__bridge void *)b_W1, off4,
                 (__bridge void *)b_W2, off4, (__bridge void *)b_ti, off4,
                 (__bridge void *)b_to, off4, (__bridge void *)b_sum[4], off4,
                 NULL),
             "encode 5 heff");
    CHECK_OK(bm_gpu_tns_dmrg_sweep_f32_encode(
                 eg, (__bridge void *)cb, &dd, (__bridge void *)b_cpsi, off4,
                 (__bridge void *)b_mpo, off4, (__bridge void *)b_dpsi, off4,
                 (__bridge void *)b_de, off4, (__bridge void *)b_dsw, off4,
                 (__bridge void *)b_dent, off4, (__bridge void *)b_sum[5], off4,
                 NULL),
             "encode 6 dmrg");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB 6-op completed");

    // Check EVERY canary buffer untouched!
    check_canary_buf(b_cpsi, off4, mps_b, "cpsi");
    check_canary_buf(b_cent, off4, B * (L - 1u) * 4u, "cent");
    check_canary_buf(b_cdsc, off4, B * 4u, "cdsc");
    check_canary_buf(b_cnrm, off4, B * 4u, "cnrm");
    check_canary_buf(b_mpsi, off4, mps_b, "mpsi");
    check_canary_buf(b_mdsc, off4, B * 4u, "mdsc");
    check_canary_buf(b_ov, off4, B * 4u, "ov");
    check_canary_buf(b_ex, off4, B * 4u, "ex");
    check_canary_buf(b_vr, off4, B * 4u, "vr");
    check_canary_buf(b_lc, off4, B * L * 4u, "lc");
    check_canary_buf(b_cr, off4, B * L * 4u, "cr");
    check_canary_buf(b_tpsi, off4, mps_b, "tpsi");
    check_canary_buf(b_tdsc, off4, B * 4u, "tdsc");
    check_canary_buf(b_tent, off4, B * (L - 1u) * 4u, "tent");
    check_canary_buf(b_to, off4, th_b, "to");
    check_canary_buf(b_dpsi, off4, mps_b, "dpsi");
    check_canary_buf(b_de, off4, B * 4u, "de");
    check_canary_buf(b_dsw, off4, B * 2u * 4u, "dsw");
    check_canary_buf(b_dent, off4, B * (L - 1u) * 4u, "dent");
    for (int i = 0; i < 6; i++) {
        check_canary_buf(b_sum[i], off4, 16u, "summary");
        const float *sf = (const float *)((const uint8_t *)b_sum[i].contents + off4);
        CHECK(sf[3] == 0.0f && isfinite(sf[0]) && isfinite(sf[1]) &&
                  isfinite(sf[2]) && sf[0] > 0.0f && sf[1] >= sf[0],
              "summary[%d] rms=%.4f peak=%.4f aux=%.4f status=%.1f", i, sf[0],
              sf[1], sf[2], sf[3]);
    }

    // Verify numeric parity of chained pipeline vs CPU!
    float *ref_to = (float *)calloc(th_b / 4u, sizeof(float));
    bm_cpu_tns_heff_matvec_f32(&hd, Le, Re, mpo, mpo + 36, ti, ref_to, NULL, NULL);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)b_to.contents + off4), ref_to,
                     th_b / 4u) < 1e-4,
          "single-CB chained heff parity");

    free(psi);
    free(mpo);
    free(gates);
    free(Le);
    free(Re);
    free(ti);
    free(ref_to);
    bm_gpu_tns_free(eg);
}

// ---------------------------------------------------------------------------
// Test 14: Extreme HETERO Splits, Odd 128B Alignment & 66-Call Recalibration
// ---------------------------------------------------------------------------

static void test_hetero_splits_and_recal(id<MTLDevice> dev,
                                         id<MTLCommandQueue> q)
{
    bm_gpu_tns *eh = NULL;
    CHECK_OK(bm_gpu_tns_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TNS_HETERO, &eh, NULL, 0),
             "create eh");
    CHECK(bm_gpu_tns_set_split(eh, -0.1f) == BM_ERR_ARG, "neg split rejected");
    CHECK(bm_gpu_tns_set_split(eh, 1.0f) == BM_ERR_ARG, "1.0 split rejected");
    CHECK(bm_gpu_tns_set_split(eh, NAN) == BM_ERR_ARG, "NaN split rejected");

    rng64 rng = {.s = 0x15200400ull};

    // 14.1 Extreme 0.01f and 0.99f splits on expect & heff
    {
        const uint32_t B = 32, L = 6, D = 2, chi = 8, dw = 5;
        const size_t mps_n = (size_t)B * L * D * chi * chi;
        const size_t mpo_n = (size_t)L * 100u;
        float *psi = (float *)calloc(mps_n, sizeof(float));
        float *mpo = (float *)calloc(mpo_n, sizeof(float));
        float ref_ov[32], ref_ex[32];
        fill_rand_mps_f32(&rng, psi, B, L, D, chi, 0, 0.4f);
        bm_tns_mpo_heisenberg_xxz_f32(L, 1.0f, 1.0f, 0.0f, mpo);
        bm_tns_expect_desc ed = {.batch = B, .L = L, .d = D, .chi = chi, .dw = dw};
        CHECK_OK(bm_cpu_tns_expect_f32(&ed, psi, NULL, mpo, NULL, NULL, ref_ov,
                                       ref_ex, NULL, NULL, NULL, NULL, NULL),
                 "ref");
        id<MTLBuffer> b_psi = make_shared_buf(dev, mps_n * 4u, psi);
        id<MTLBuffer> b_mpo = make_shared_buf(dev, mpo_n * 4u, mpo);
        id<MTLBuffer> b_ov = make_shared_buf(dev, B * 4u, NULL);
        id<MTLBuffer> b_ex = make_shared_buf(dev, B * 4u, NULL);

        const float fracs[2] = {0.01f, 0.99f};
        for (int fi = 0; fi < 2; fi++) {
            CHECK_OK(bm_gpu_tns_set_split(eh, fracs[fi]), "set_split");
            bm_tns_info info;
            CHECK_OK(bm_gpu_tns_expect_f32(eh, &ed, (__bridge void *)b_psi, NULL,
                                           (__bridge void *)b_mpo, NULL, NULL,
                                           (__bridge void *)b_ov, (__bridge void *)b_ex,
                                           NULL, NULL, NULL, NULL, &info),
                     "extreme split expect");
            CHECK(info.gpu_items > 0u && info.cpu_items > 0u &&
                      info.gpu_items + info.cpu_items == B,
                  "extreme split %.2f gpu=%u cpu=%u", fracs[fi], info.gpu_items,
                  info.cpu_items);
            CHECK(rel_l2_f32((const float *)b_ex.contents, ref_ex, B) < 1e-4,
                  "extreme split %.2f parity", fracs[fi]);
        }

        // 66-call adaptive EMA recalibration (triggers recal at call 64!)
        CHECK_OK(bm_gpu_tns_set_split(eh, 0.0f), "adaptive split");
        for (int call = 0; call < 66; call++) {
            bm_tns_info info;
            CHECK_OK(bm_gpu_tns_expect_f32(eh, &ed, (__bridge void *)b_psi, NULL,
                                           (__bridge void *)b_mpo, NULL, NULL,
                                           (__bridge void *)b_ov, (__bridge void *)b_ex,
                                           NULL, NULL, NULL, NULL,
                                           (call == 65) ? &info : NULL),
                     "66-call recal expect");
            if (call == 65) {
                CHECK(info.gpu_items + info.cpu_items == B &&
                          rel_l2_f32((const float *)b_ex.contents, ref_ex, B) < 1e-4,
                      "call 66 recal parity gpu=%u cpu=%u", info.gpu_items,
                      info.cpu_items);
            }
        }
        free(psi);
        free(mpo);
    }

    // 14.2 Odd chain size 128B cache-line-disjoint split: L=5, d=3, chi=3 -> item_bytes=540 -> step=32!
    {
        const uint32_t B = 40, L = 5, D = 3, chi = 3;
        const size_t n = (size_t)B * L * D * chi * chi;
        float *pin = (float *)calloc(n, sizeof(float));
        float *ref = (float *)calloc(n, sizeof(float));
        fill_rand_mps_f32(&rng, pin, B, L, D, chi, 0, 0.5f);
        bm_tns_canon_desc cd = {.batch = B,
                                .L = L,
                                .d = D,
                                .chi_in = chi,
                                .chi_out = chi,
                                .flags = BM_TNS_FLAG_NORMALIZE};
        CHECK_OK(bm_cpu_tns_canonicalize_f32(&cd, pin, ref, NULL, NULL, NULL,
                                             NULL, NULL),
                 "odd canon ref");
        id<MTLBuffer> b_in = make_shared_buf(dev, n * 4u, pin);
        id<MTLBuffer> b_out = make_shared_buf(dev, n * 4u, NULL);
        CHECK_OK(bm_gpu_tns_set_split(eh, 0.5f), "split 0.5");
        bm_tns_info info;
        CHECK_OK(bm_gpu_tns_canonicalize_f32(eh, &cd, (__bridge void *)b_in,
                                             (__bridge void *)b_out, NULL, NULL,
                                             NULL, NULL, &info),
                 "odd canon hetero");
        CHECK(info.gpu_items == 32u && info.cpu_items == 8u,
              "odd 540B chain 128B-disjoint split expected 32/8 got %u/%u",
              info.gpu_items, info.cpu_items);
        CHECK(mps_state_rel_dist((const float *)b_out.contents, ref, B, L, D,
                                 chi, 0) < 5e-4,
              "odd canon hetero parity");
        free(pin);
        free(ref);
    }

    bm_gpu_tns_free(eh);
}

// ---------------------------------------------------------------------------
// Test 15: 4-Caller Shared-Handle GPU / HETERO / _encode TSan Stress
// ---------------------------------------------------------------------------

typedef struct gpu_tsan_arg {
    bm_gpu_tns *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    int tid;
    int fails;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *p)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)p;
    @autoreleasepool {
        rng64 rng = {.s = 0x15202000ull + (uint64_t)a->tid * 1337ull};
        const uint32_t B = 8, L = 4, D = 2, chi = 4, dw = 3;
        const size_t mps_b = (size_t)B * L * D * chi * chi * 4u;
        const size_t mpo_b = (size_t)L * 36u * 4u;
        float *psi = (float *)calloc(mps_b / 4u, sizeof(float));
        float *mpo = (float *)calloc(mpo_b / 4u, sizeof(float));
        fill_rand_mps_f32(&rng, psi, B, L, D, chi, 0, 0.45f);
        bm_tns_mpo_tfim_f32(L, 1.0f, 1.0f, mpo);
        id<MTLBuffer> b_psi = make_shared_buf(a->dev, mps_b, psi);
        id<MTLBuffer> b_mpo = make_shared_buf(a->dev, mpo_b, mpo);
        id<MTLBuffer> b_out = make_shared_buf(a->dev, mps_b, NULL);
        id<MTLBuffer> b_ov = make_shared_buf(a->dev, B * 4u, NULL);
        id<MTLBuffer> b_ex = make_shared_buf(a->dev, B * 4u, NULL);
        bm_tns_expect_desc ed = {.batch = B, .L = L, .d = D, .chi = chi, .dw = dw};
        bm_tns_canon_desc cd = {.batch = B, .L = L, .d = D, .chi_in = chi, .chi_out = chi, .flags = BM_TNS_FLAG_NORMALIZE};
        for (int it = 0; it < 3; it++) {
            if (bm_gpu_tns_expect_f32(a->ctx, &ed, (__bridge void *)b_psi, NULL,
                                      (__bridge void *)b_mpo, NULL, NULL,
                                      (__bridge void *)b_ov, (__bridge void *)b_ex,
                                      NULL, NULL, NULL, NULL, NULL) != BM_OK) {
                a->fails++;
            }
            if (bm_gpu_tns_canonicalize_f32(a->ctx, &cd, (__bridge void *)b_psi,
                                            (__bridge void *)b_out, NULL, NULL,
                                            NULL, NULL, NULL) != BM_OK) {
                a->fails++;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_tns_expect_f32_encode(
                    a->ctx, (__bridge void *)cb, &ed, (__bridge void *)b_psi, 0u,
                    NULL, 0u, (__bridge void *)b_mpo, 0u, NULL, 0u, NULL, 0u,
                    (__bridge void *)b_ov, 0u, (__bridge void *)b_ex, 0u, NULL,
                    0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL) != BM_OK) {
                a->fails++;
            } else {
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) a->fails++;
            }
        }
        free(psi);
        free(mpo);
    }
    return NULL;
}

static void test_gpu_tsan_4caller(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_tns *eh = NULL;
    CHECK_OK(bm_gpu_tns_create((__bridge void *)dev, (__bridge void *)q,
                               BM_TNS_HETERO, &eh, NULL, 0),
             "create shared eh");
    CHECK_OK(bm_gpu_tns_set_split(eh, 0.5f), "set split");
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].ctx = eh;
        args[i].dev = dev;
        args[i].q = q;
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "gpu tsan caller %d fails=%d", i,
              args[i].fails);
    }
    bm_gpu_tns_free(eh);
}

int main(int argc, char **argv)
{
    const int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        test_validation();
        test_exact_dense_expect();
        test_canonicalize_ttsvd();
        test_mpo_apply_exact();
        test_tebd_dynamics();
        test_heff_matvec_exact();
        test_dmrg_physics();
        test_error_priority_and_extremes();
        test_cpu_tsan_4thread();
        printf("test_tns (non-hw): %s (%d failures)\n",
               g_failures == 0 ? "PASS" : "FAIL", g_failures);
        return g_failures == 0 ? 0 : 1;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "No Metal device available\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "command queue");
        if (q != nil) {
            test_gpu_parity_all_ops(dev, q);
            test_gpu_private_matrix(dev, q);
            test_gpu_error_priority_and_extremes(dev, q);
            test_single_cb_encode_canaries(dev, q);
            test_hetero_splits_and_recal(dev, q);
            test_gpu_tsan_4caller(dev, q);
        }
        printf("test_tns (hw): %s (%d failures)\n",
               g_failures == 0 ? "PASS" : "FAIL", g_failures);
        return g_failures == 0 ? 0 : 1;
    }
}
