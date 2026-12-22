// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdatomic.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/neuro.h>

static _Atomic int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            atomic_fetch_add(&g_failures, 1);                                  \
        }                                                                      \
    } while (0)

static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ull;
}

static double rng_u01(uint64_t *s)
{
    return (double)(rng_next(s) >> 11) * (1.0 / 9007199254740992.0);
}

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        const double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static double max_abs_f32(const float *a, const float *b, size_t n)
{
    double m = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

static double rel_l2_f64_f32(const float *a, const double *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        const double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Implementations
// ---------------------------------------------------------------------------

static double ref_exprel_inv_f64(double u)
{
    if (fabs(u) < 1e-3) {
        const double u2 = u * u;
        return 1.0 + u * (0.5 + u * ((1.0 / 12.0) - u2 * (1.0 / 720.0)));
    }
    if (u < -80.0) return 0.0;
    if (u > 80.0) return u;
    return u / (-expm1(-u));
}

static void ref_snn_hh_f64(
    const bm_neuro_snn_desc *d, const uint32_t *rp, const uint32_t *ci,
    const float *wt, const uint32_t *inh, const float *iext, const float *vin,
    const float *minp, const float *hinp, const float *ninp, const float *gein,
    const float *giin, const uint32_t *rin, double *vo, uint32_t *scnt)
{
    const uint32_t N = d->n_neurons;
    double *m = (double *)malloc(N * sizeof(double));
    double *h = (double *)malloc(N * sizeof(double));
    double *n = (double *)malloc(N * sizeof(double));
    double *ge = (double *)malloc(N * sizeof(double));
    double *gi = (double *)malloc(N * sizeof(double));
    uint32_t *rf = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint8_t *sp = (uint8_t *)malloc(N);
    for (uint32_t i = 0u; i < N; i++) {
        vo[i] = vin[i];
        m[i] = minp[i];
        h[i] = hinp[i];
        n[i] = ninp[i];
        ge[i] = gein[i];
        gi[i] = giin[i];
        rf[i] = rin[i];
        scnt[i] = 0u;
    }
    const double dt = d->dt, cm = d->c_m;
    const double dec_e = exp(-dt / d->tau_exc), dec_i = exp(-dt / d->tau_inh);
    for (uint32_t t = 0u; t < d->n_steps; t++) {
        for (uint32_t i = 0u; i < N; i++) {
            const double vv = vo[i];
            const double gna_e = d->g_na * m[i] * m[i] * m[i] * h[i];
            const double gk_e = d->g_k * n[i] * n[i] * n[i] * n[i];
            const double gtot = d->g_l + gna_e + gk_e + ge[i] + gi[i];
            const double idrv = iext[i] + d->g_l * d->e_l + gna_e * d->e_na +
                                gk_e * d->e_k + ge[i] * d->e_exc +
                                gi[i] * d->e_inh;
            const double x = gtot * dt / cm;
            double vnew;
            if (x < 1e-4) {
                vnew = vv + (idrv - gtot * vv) * (dt / cm) *
                                (1.0 - 0.5 * x + (1.0 / 6.0) * x * x);
            } else {
                const double vinf = idrv / gtot;
                vnew = vinf + (vv - vinf) * exp(-x);
            }
            const double am = ref_exprel_inv_f64((vv + 40.0) * 0.1);
            const double bm = 4.0 * exp(-(vv + 65.0) / 18.0);
            const double ah = 0.07 * exp(-(vv + 65.0) / 20.0);
            const double bh = 1.0 / (1.0 + exp(-(vv + 35.0) * 0.1));
            const double an = 0.1 * ref_exprel_inv_f64((vv + 55.0) * 0.1);
            const double bn = 0.125 * exp(-(vv + 65.0) / 80.0);
            m[i] = am / (am + bm) + (m[i] - am / (am + bm)) * exp(-(am + bm) * dt);
            h[i] = ah / (ah + bh) + (h[i] - ah / (ah + bh)) * exp(-(ah + bh) * dt);
            n[i] = an / (an + bn) + (n[i] - an / (an + bn)) * exp(-(an + bn) * dt);
            vo[i] = vnew;
            ge[i] *= dec_e;
            gi[i] *= dec_i;
            sp[i] = 0u;
            if (rf[i] > 0u) {
                rf[i]--;
            } else if (vv < d->v_thresh && vnew >= d->v_thresh) {
                scnt[i]++;
                rf[i] = d->refrac_steps;
                sp[i] = 1u;
            }
        }
        for (uint32_t pre = 0u; pre < N; pre++) {
            if (!sp[pre]) continue;
            for (uint32_t e = rp[pre]; e < rp[pre + 1u]; e++) {
                if (inh[e]) gi[ci[e]] += wt[e];
                else ge[ci[e]] += wt[e];
            }
        }
    }
    free(m); free(h); free(n); free(ge); free(gi); free(rf); free(sp);
}

static void ref_dense_solve_f64(double *A, double *b, double *x, uint32_t n)
{
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t p = k;
        double mx = fabs(A[(size_t)k * n + k]);
        for (uint32_t i = k + 1u; i < n; i++) {
            const double v = fabs(A[(size_t)i * n + k]);
            if (v > mx) { mx = v; p = i; }
        }
        if (p != k) {
            for (uint32_t j = k; j < n; j++) {
                double t = A[(size_t)k * n + j];
                A[(size_t)k * n + j] = A[(size_t)p * n + j];
                A[(size_t)p * n + j] = t;
            }
            double tb = b[k]; b[k] = b[p]; b[p] = tb;
        }
        for (uint32_t i = k + 1u; i < n; i++) {
            const double f = A[(size_t)i * n + k] / A[(size_t)k * n + k];
            for (uint32_t j = k + 1u; j < n; j++) {
                A[(size_t)i * n + j] -= f * A[(size_t)k * n + j];
            }
            b[i] -= f * b[k];
        }
    }
    for (uint32_t ii = n; ii > 0u; ii--) {
        const uint32_t i = ii - 1u;
        double s = b[i];
        for (uint32_t j = i + 1u; j < n; j++) s -= A[(size_t)i * n + j] * x[j];
        x[i] = s / A[(size_t)i * n + i];
    }
}

// ---------------------------------------------------------------------------
// Test 1: Descriptor & Data Validation (Strict NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

static void test_validation_and_priority(void)
{
    CHECK(bm_neuro_params_check(NULL) == BM_OK);
    bm_neuro_params bp = {0u, 1u};
    CHECK(bm_neuro_params_check(&bp) == BM_ERR_ARG);
    bp = (bm_neuro_params){BM_NEURO_MAX_THREADS + 1u, 0u};
    CHECK(bm_neuro_params_check(&bp) == BM_ERR_RANGE);

    // SNN descriptor: NONFINITE > RANGE > ARG.
    bm_neuro_snn_desc sd = bm_neuro_snn_desc_default(0u, 0u, 0u, BM_NEURO_SNN_HH);
    sd.dt = NAN;
    CHECK(bm_neuro_snn_desc_check(&sd) == BM_ERR_NONFINITE);
    sd.dt = -0.1f;
    CHECK(bm_neuro_snn_desc_check(&sd) == BM_ERR_RANGE);
    sd.flags = 1u;
    CHECK(bm_neuro_snn_desc_check(&sd) == BM_ERR_ARG);

    // Hines descriptor.
    bm_neuro_hines_desc hd = {0u, 0u, 0u, BM_NEURO_HINES_CN, INFINITY, 0u};
    CHECK(bm_neuro_hines_desc_check(&hd) == BM_ERR_NONFINITE);
    hd.dt = 0.0f;
    CHECK(bm_neuro_hines_desc_check(&hd) == BM_ERR_RANGE);
    hd.flags = 2u;
    CHECK(bm_neuro_hines_desc_check(&hd) == BM_ERR_ARG);

    // STDP descriptor.
    bm_neuro_stdp_desc td = {0u, 0u, 0u, -1.0f, NAN, 20.0f, -1.0f, 0.01f,
                            2.0f, 1.0f, 0.0f, 0.0f, 0.0f, 0u};
    CHECK(bm_neuro_stdp_desc_check(&td) == BM_ERR_NONFINITE);
    td.tau_plus = 20.0f;
    CHECK(bm_neuro_stdp_desc_check(&td) == BM_ERR_RANGE);
    td.flags = 4u;
    CHECK(bm_neuro_stdp_desc_check(&td) == BM_ERR_ARG);

    // Spike match descriptor.
    bm_neuro_spike_match_desc md = {0u, 0u, 0u, 0u, 0u, 0u, NAN, 0u};
    CHECK(bm_neuro_spike_match_desc_check(&md) == BM_ERR_NONFINITE);
    md.threshold = 4.0f;
    CHECK(bm_neuro_spike_match_desc_check(&md) == BM_ERR_RANGE);
    md.flags = 8u;
    CHECK(bm_neuro_spike_match_desc_check(&md) == BM_ERR_ARG);

    // Source loc descriptor.
    bm_neuro_source_loc_desc ld = {0u, 0u, 0u, BM_NEURO_SOURCE_SLORETA, -INFINITY, 0u};
    CHECK(bm_neuro_source_loc_desc_check(&ld) == BM_ERR_NONFINITE);
    ld.lambda = -0.1f;
    CHECK(bm_neuro_source_loc_desc_check(&ld) == BM_ERR_RANGE);
    ld.flags = 1u;
    CHECK(bm_neuro_source_loc_desc_check(&ld) == BM_ERR_ARG);

    // Connectome descriptor.
    bm_neuro_connectome_desc cd =
        bm_neuro_connectome_desc_default(0u, 0u, 0u, BM_NEURO_CONN_KURAMOTO);
    cd.coupling_k = NAN;
    CHECK(bm_neuro_connectome_desc_check(&cd) == BM_ERR_NONFINITE);
    cd.coupling_k = 1.0f;
    CHECK(bm_neuro_connectome_desc_check(&cd) == BM_ERR_RANGE);
    cd.flags = BM_NEURO_CONN_BOLD; // Invalid in Kuramoto mode!
    CHECK(bm_neuro_connectome_desc_check(&cd) == BM_ERR_ARG);

    // Data-level NONFINITE > RANGE + pointer overlap on Hines.
    bm_neuro_hines_desc hd2 = {1u, 4u, 2u, BM_NEURO_HINES_BE, 0.1f, 0u};
    int32_t par[4] = {-1, 0, 1, 2};
    float gax[4] = {0.0f, 1.0f, 1.0f, 1.0f};
    float cm[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float gl[4] = {0.1f, 0.1f, 0.1f, 0.1f};
    float el[4] = {-65.0f, -65.0f, -65.0f, -65.0f};
    float v0[4] = {-65.0f, -65.0f, -65.0f, -65.0f};
    float vo[4];
    // Overlap: v_out == v_init -> BM_ERR_ARG.
    CHECK(bm_cpu_neuro_hines_f32(&hd2, par, gax, cm, gl, el, NULL, NULL, NULL,
                                 v0, v0, NULL, NULL, NULL) == BM_ERR_ARG);
    // Range error alone (invalid parent) -> BM_ERR_RANGE.
    par[0] = 0;
    CHECK(bm_cpu_neuro_hines_f32(&hd2, par, gax, cm, gl, el, NULL, NULL, NULL,
                                 v0, vo, NULL, NULL, NULL) == BM_ERR_RANGE);
    // Range error + NaN in e_l -> strict BM_ERR_NONFINITE!
    el[3] = NAN;
    CHECK(bm_cpu_neuro_hines_f32(&hd2, par, gax, cm, gl, el, NULL, NULL, NULL,
                                 v0, vo, NULL, NULL, NULL) == BM_ERR_NONFINITE);
}

// ---------------------------------------------------------------------------
// Test 2: Pillar 1 — Hodgkin-Huxley & AdEx Biophysical Proofs
// ---------------------------------------------------------------------------

static void test_snn_cpu(void)
{
    // (a) Singularity checks at exact V = -40 mV and V = -55 mV.
    float m40, h40, n40, m55, h55, n55;
    bm_neuro_hh_steady_state(-40.0f, &m40, &h40, &n40);
    bm_neuro_hh_steady_state(-55.0f, &m55, &h55, &n55);
    CHECK(isfinite(m40) && m40 > 0.0f && m40 < 1.0f);
    CHECK(isfinite(n55) && n55 > 0.0f && n55 < 1.0f);

    // (b) Exact resting equilibrium invariance at V_rest = -65 mV, I_ext = 0.
    const uint32_t N0 = 16u;
    bm_neuro_snn_desc d_rest = bm_neuro_snn_desc_default(N0, 0u, 200u, BM_NEURO_SNN_HH);
    uint32_t rp0[17];
    memset(rp0, 0, sizeof rp0);
    float m0, h0, n0;
    bm_neuro_hh_steady_state(-65.0f, &m0, &h0, &n0);
    float ie0[16], vi0[16], mi0[16], hi0[16], ni0[16], ge0[16], gi0[16];
    uint32_t rf0[16], rfo[16], sc0[16];
    float vo0[16], mo0[16], ho0[16], no0[16], geo0[16], gio0[16];
    for (uint32_t i = 0u; i < N0; i++) {
        ie0[i] = 0.0f; vi0[i] = -65.0f; mi0[i] = m0; hi0[i] = h0; ni0[i] = n0;
        ge0[i] = 0.0f; gi0[i] = 0.0f; rf0[i] = 0u;
    }
    bm_neuro_info info;
    CHECK(bm_cpu_neuro_snn_step_f32(
              &d_rest, rp0, NULL, NULL, NULL, ie0, vi0, mi0, hi0, ni0, NULL,
              ge0, gi0, rf0, vo0, mo0, ho0, no0, NULL, geo0, gio0, rfo, sc0,
              NULL, NULL, &info) == BM_OK);
    CHECK(info.total_spikes == 0ull);
    for (uint32_t i = 0u; i < N0; i++) {
        CHECK(fabsf(vo0[i] - (-65.0f)) < 1e-3f);
        CHECK(sc0[i] == 0u);
    }

    // (c) Coupled HH SNN action potential + CSR synaptic conservation + pure-double parity + 1T==10T.
    const uint32_t N = 96u, deg = 8u, E = N * deg, T = 120u;
    uint64_t seed = 17101ull;
    uint32_t *rp = (uint32_t *)malloc((N + 1u) * 4u);
    uint32_t *ci = (uint32_t *)malloc(E * 4u);
    float *wt = (float *)malloc(E * 4u);
    uint32_t *inh = (uint32_t *)malloc(E * 4u);
    for (uint32_t i = 0u; i < N; i++) {
        rp[i] = i * deg;
        for (uint32_t k = 0u; k < deg; k++) {
            const uint32_t e = i * deg + k;
            ci[e] = (i + 1u + k * 7u) % N;
            wt[e] = (float)(0.02 + 0.03 * rng_u01(&seed));
            inh[e] = (k == deg - 1u) ? 1u : 0u;
        }
    }
    rp[N] = E;
    float *ie = (float *)malloc(N * 4u);
    float *vi = (float *)malloc(N * 4u), *mi = (float *)malloc(N * 4u);
    float *hi = (float *)malloc(N * 4u), *ni = (float *)malloc(N * 4u);
    float *gei = (float *)calloc(N, 4u), *gii = (float *)calloc(N, 4u);
    uint32_t *rfi = (uint32_t *)calloc(N, 4u);
    for (uint32_t i = 0u; i < N; i++) {
        vi[i] = (i == 0u) ? -40.0f : (i == 1u ? -55.0f : -65.0f);
        bm_neuro_hh_steady_state(vi[i], &mi[i], &hi[i], &ni[i]);
        ie[i] = (i % 3u == 0u) ? 15.0f : 8.0f;
    }
    bm_neuro_snn_desc d_hh = bm_neuro_snn_desc_default(N, E, T, BM_NEURO_SNN_HH);
    float *vo1 = (float *)malloc(N * 4u), *mo1 = (float *)malloc(N * 4u);
    float *ho1 = (float *)malloc(N * 4u), *no1 = (float *)malloc(N * 4u);
    float *geo1 = (float *)malloc(N * 4u), *gio1 = (float *)malloc(N * 4u);
    uint32_t *rfo1 = (uint32_t *)malloc(N * 4u), *sc1 = (uint32_t *)malloc(N * 4u);
    const uint32_t words = (N + 31u) >> 5u;
    uint32_t *sb1 = (uint32_t *)malloc((size_t)T * words * 4u);

    bm_neuro_params p1 = {1u, 0u}, p10 = {10u, 0u};
    CHECK(bm_cpu_neuro_snn_step_f32(&d_hh, rp, ci, wt, inh, ie, vi, mi, hi, ni,
                                    NULL, gei, gii, rfi, vo1, mo1, ho1, no1,
                                    NULL, geo1, gio1, rfo1, sc1, sb1, &p1,
                                    &info) == BM_OK);
    CHECK(info.total_spikes > 0ull);

    double *ref_v = (double *)malloc(N * sizeof(double));
    uint32_t *ref_sc = (uint32_t *)malloc(N * 4u);
    ref_snn_hh_f64(&d_hh, rp, ci, wt, inh, ie, vi, mi, hi, ni, gei, gii, rfi,
                   ref_v, ref_sc);
    CHECK(rel_l2_f64_f32(vo1, ref_v, N) < 1e-4);
    for (uint32_t i = 0u; i < N; i++) CHECK(sc1[i] == ref_sc[i]);

    // 1T == 10T parity
    float *vo10 = (float *)malloc(N * 4u), *mo10 = (float *)malloc(N * 4u);
    float *ho10 = (float *)malloc(N * 4u), *no10 = (float *)malloc(N * 4u);
    float *geo10 = (float *)malloc(N * 4u), *gio10 = (float *)malloc(N * 4u);
    uint32_t *rfo10 = (uint32_t *)malloc(N * 4u), *sc10 = (uint32_t *)malloc(N * 4u);
    uint32_t *sb10 = (uint32_t *)malloc((size_t)T * words * 4u);
    CHECK(bm_cpu_neuro_snn_step_f32(&d_hh, rp, ci, wt, inh, ie, vi, mi, hi, ni,
                                    NULL, gei, gii, rfi, vo10, mo10, ho10, no10,
                                    NULL, geo10, gio10, rfo10, sc10, sb10, &p10,
                                    NULL) == BM_OK);
    CHECK(max_abs_f32(vo1, vo10, N) < 1e-5);
    CHECK(memcmp(sc1, sc10, N * 4u) == 0);
    CHECK(memcmp(sb1, sb10, (size_t)T * words * 4u) == 0);

    // Exact CSR single-step synaptic conductance conservation:
    bm_neuro_snn_desc d_1s = bm_neuro_snn_desc_default(N, E, 1u, BM_NEURO_SNN_HH);
    d_1s.v_thresh = -10.0f;
    for (uint32_t i = 0u; i < N; i++) {
        vi[i] = -12.0f;
        mi[i] = 0.9f; hi[i] = 0.6f; ni[i] = 0.3f;
        ie[i] = (i & 1u) ? 500.0f : 0.0f;
    }
    CHECK(bm_cpu_neuro_snn_step_f32(&d_1s, rp, ci, wt, inh, ie, vi, mi, hi, ni,
                                    NULL, gei, gii, rfi, vo1, mo1, ho1, no1,
                                    NULL, geo1, gio1, rfo1, sc1, NULL, &p1,
                                    NULL) == BM_OK);
    double sum_ge = 0.0, sum_gi = 0.0, exp_ge = 0.0, exp_gi = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        sum_ge += geo1[i];
        sum_gi += gio1[i];
        if (sc1[i] > 0u) {
            for (uint32_t e = rp[i]; e < rp[i + 1u]; e++) {
                if (inh[e]) exp_gi += wt[e];
                else exp_ge += wt[e];
            }
        }
    }
    CHECK(exp_ge > 0.0 && exp_gi > 0.0);
    CHECK(fabs(sum_ge - exp_ge) < 1e-4);
    CHECK(fabs(sum_gi - exp_gi) < 1e-4);

    // (d) AdEx spiking + adaptation reset proof.
    bm_neuro_snn_desc d_ax = bm_neuro_snn_desc_default(N, E, 200u, BM_NEURO_SNN_ADEX);
    d_ax.dt = 0.1f;
    float *wi = (float *)calloc(N, 4u), *wo = (float *)malloc(N * 4u);
    for (uint32_t i = 0u; i < N; i++) {
        vi[i] = -60.0f;
        ie[i] = 900.0f;
    }
    CHECK(bm_cpu_neuro_snn_step_f32(&d_ax, rp, ci, wt, inh, ie, vi, NULL, NULL,
                                    NULL, wi, gei, gii, rfi, vo1, NULL, NULL,
                                    NULL, wo, geo1, gio1, rfo1, sc1, NULL, &p10,
                                    &info) == BM_OK);
    CHECK(info.total_spikes > 0ull);
    for (uint32_t i = 0u; i < N; i++) CHECK(sc1[i] > 0u && wo[i] > 0.0f);

    free(rp); free(ci); free(wt); free(inh); free(ie); free(vi); free(mi);
    free(hi); free(ni); free(gei); free(gii); free(rfi); free(vo1); free(mo1);
    free(ho1); free(no1); free(geo1); free(gio1); free(rfo1); free(sc1);
    free(sb1); free(ref_v); free(ref_sc); free(vo10); free(mo10); free(ho10);
    free(no10); free(geo10); free(gio10); free(rfo10); free(sc10); free(sb10);
    free(wi); free(wo);
}

// ---------------------------------------------------------------------------
// Test 3: Pillar 2 — Hines Exact Residual, Branched Tree, & Rall Cable Proof
// ---------------------------------------------------------------------------

static void test_hines_cpu(void)
{
    // (a) Branched dendritic tree (Y-junctions & trifurcations) exact linear residual & dense f64 parity.
    const uint32_t B = 8u, C = 48u, T = 10u;
    int32_t par[48];
    par[0] = -1;
    for (uint32_t i = 1u; i < C; i++) {
        par[i] = (i < 4u) ? 0 : (int32_t)((i - 1u) / 2u); // binary + root trifurcation!
    }
    uint64_t seed = 17102ull;
    float *gax = (float *)malloc((size_t)B * C * 4u);
    float *cm = (float *)malloc((size_t)B * C * 4u);
    float *gl = (float *)malloc((size_t)B * C * 4u);
    float *el = (float *)malloc((size_t)B * C * 4u);
    float *gs = (float *)malloc((size_t)B * C * 4u);
    float *es = (float *)malloc((size_t)B * C * 4u);
    float *inj = (float *)malloc((size_t)B * C * 4u);
    float *v0 = (float *)malloc((size_t)B * C * 4u);
    float *vo1 = (float *)malloc((size_t)B * C * 4u);
    float *vo10 = (float *)malloc((size_t)B * C * 4u);
    for (size_t k = 0u; k < (size_t)B * C; k++) {
        gax[k] = (float)(1.0 + 4.0 * rng_u01(&seed));
        cm[k] = (float)(0.8 + 0.6 * rng_u01(&seed));
        gl[k] = (float)(0.05 + 0.1 * rng_u01(&seed));
        el[k] = -65.0f;
        gs[k] = (float)(0.02 * rng_u01(&seed));
        es[k] = 0.0f;
        inj[k] = (float)(-2.0 + 10.0 * rng_u01(&seed));
        v0[k] = (float)(-70.0 + 20.0 * rng_u01(&seed));
    }
    for (int sc = 0; sc < 2; sc++) {
        bm_neuro_hines_desc hd = {B, C, T,
                                  sc == 0 ? BM_NEURO_HINES_BE : BM_NEURO_HINES_CN,
                                  0.05f, 0u};
        bm_neuro_params p1 = {1u, 0u}, p10 = {10u, 0u};
        CHECK(bm_cpu_neuro_hines_f32(&hd, par, gax, cm, gl, el, gs, es, inj, v0,
                                     vo1, NULL, &p1, NULL) == BM_OK);
        CHECK(bm_cpu_neuro_hines_f32(&hd, par, gax, cm, gl, el, gs, es, inj, v0,
                                     vo10, NULL, &p10, NULL) == BM_OK);
        CHECK(max_abs_f32(vo1, vo10, (size_t)B * C) < 1e-6);

        // Verify tree 0 against exact pure-double dense matrix solve & residual!
        const double theta = sc == 0 ? 1.0 : 0.5;
        double *A = (double *)calloc((size_t)C * C, sizeof(double));
        double *M = (double *)calloc((size_t)C * C, sizeof(double));
        double *f = (double *)calloc(C, sizeof(double));
        double *vt = (double *)malloc(C * sizeof(double));
        for (uint32_t i = 0u; i < C; i++) {
            M[(size_t)i * C + i] += gl[i] + gs[i];
            f[i] = (double)gl[i] * el[i] + (double)gs[i] * es[i] + inj[i];
            vt[i] = v0[i];
            if (i > 0u) {
                const uint32_t p = (uint32_t)par[i];
                M[(size_t)i * C + i] += gax[i];
                M[(size_t)p * C + p] += gax[i];
                M[(size_t)i * C + p] -= gax[i];
                M[(size_t)p * C + i] -= gax[i];
            }
        }
        for (uint32_t t = 0u; t < T; t++) {
            double *rhs = (double *)malloc(C * sizeof(double));
            double *vn = (double *)malloc(C * sizeof(double));
            for (uint32_t i = 0u; i < C; i++) {
                double mv = 0.0;
                for (uint32_t j = 0u; j < C; j++) {
                    A[(size_t)i * C + j] =
                        (i == j ? (double)cm[i] / hd.dt : 0.0) +
                        theta * M[(size_t)i * C + j];
                    mv += M[(size_t)i * C + j] * vt[j];
                }
                rhs[i] = ((double)cm[i] / hd.dt) * vt[i] - (1.0 - theta) * mv + f[i];
            }
            ref_dense_solve_f64(A, rhs, vn, C);
            memcpy(vt, vn, C * sizeof(double));
            free(rhs); free(vn);
        }
        CHECK(rel_l2_f64_f32(vo1, vt, C) < 1e-5);
        // Check 1-step residual ||A V^1 - b||_inf / (||b||_inf + 1) < 1e-5 directly!
        bm_neuro_hines_desc hd1 = hd;
        hd1.n_steps = 1u;
        float v1[48];
        bm_neuro_hines_desc hd_one = {1u, C, 1u, hd.scheme, hd.dt, 0u};
        CHECK(bm_cpu_neuro_hines_f32(&hd_one, par, gax, cm, gl, el, gs, es, inj,
                                     v0, v1, NULL, &p1, NULL) == BM_OK);
        double max_res = 0.0, max_b = 0.0;
        for (uint32_t i = 0u; i < C; i++) {
            double lhs = 0.0, mv = 0.0;
            for (uint32_t j = 0u; j < C; j++) {
                const double aij =
                    (i == j ? (double)cm[i] / hd1.dt : 0.0) +
                    theta * M[(size_t)i * C + j];
                lhs += aij * (double)v1[j];
                mv += M[(size_t)i * C + j] * (double)v0[j];
            }
            const double bi =
                ((double)cm[i] / hd1.dt) * (double)v0[i] - (1.0 - theta) * mv + f[i];
            max_res = fmax(max_res, fabs(lhs - bi));
            max_b = fmax(max_b, fabs(bi));
        }
        CHECK(max_res / (max_b + 1.0) < 1e-5);
        free(A); free(M); free(f); free(vt);
    }

    // (b) Exact Rall uniform finite cable steady-state attenuation & Kirchhoff conservation.
    const uint32_t CR = 64u;
    int32_t par_r[64];
    float gax_r[64], cm_r[64], gl_r[64], el_r[64], inj_r[64], v0_r[64], vo_r[64];
    for (uint32_t i = 0u; i < CR; i++) {
        par_r[i] = (int32_t)i - 1;
        gax_r[i] = 25.0f;
        cm_r[i] = 1.0f;
        gl_r[i] = 0.1f;
        el_r[i] = 0.0f;
        inj_r[i] = (i == 0u) ? 10.0f : 0.0f;
        v0_r[i] = 0.0f;
    }
    bm_neuro_hines_desc hdr = {1u, CR, 2000u, BM_NEURO_HINES_BE, 0.5f, 0u};
    CHECK(bm_cpu_neuro_hines_f32(&hdr, par_r, gax_r, cm_r, gl_r, el_r, NULL,
                                 NULL, inj_r, v0_r, vo_r, NULL, NULL,
                                 NULL) == BM_OK);
    // Exact discrete Rall attenuation: cosh(gamma) = 1 + g_L / (2 g_ax).
    const double gamma = acosh(1.0 + 0.1 / (2.0 * 25.0));
    double max_rall_err = 0.0, kirchhoff = 0.0;
    for (uint32_t i = 0u; i < CR; i++) {
        const double pred =
            (double)vo_r[0] * cosh(((double)(CR - 1u - i) + 0.5) * gamma) /
            cosh(((double)(CR - 1u) + 0.5) * gamma);
        max_rall_err = fmax(max_rall_err, fabs((double)vo_r[i] - pred) / fabs((double)vo_r[0]));
        kirchhoff += (double)inj_r[i] - (double)gl_r[i] * (double)vo_r[i];
    }
    CHECK(max_rall_err < 1e-4);
    CHECK(fabs(kirchhoff) / 10.0 < 1e-4);

    // (c) Extreme scale test (1e-18 and 1e18): zero FTZ / zero overflow!
    for (uint32_t i = 0u; i < CR; i++) {
        gax_r[i] = 1e-18f; cm_r[i] = 1e-18f; gl_r[i] = 1e-19f;
        inj_r[i] = (i == 0u) ? 1e-18f : 0.0f; v0_r[i] = 0.0f;
    }
    hdr.n_steps = 8u;
    CHECK(bm_cpu_neuro_hines_f32(&hdr, par_r, gax_r, cm_r, gl_r, el_r, NULL,
                                 NULL, inj_r, v0_r, vo_r, NULL, NULL,
                                 NULL) == BM_OK);
    CHECK(vo_r[0] > 0.0f && isfinite(vo_r[0]));

    free(gax); free(cm); free(gl); free(el); free(gs); free(es);
    free(inj); free(v0); free(vo1); free(vo10);
}

// ---------------------------------------------------------------------------
// Test 4: Pillar 3 — Exact Exponential STDP Window & TM Depression Proof
// ---------------------------------------------------------------------------

static void test_stdp_cpu(void)
{
    // (a) Isolated pre/post spike pair exact analytical window:
    //     LTP: +A+ * exp(-dt_pair / tau+), LTD: -A- * exp(+dt_pair / tau-).
    const uint32_t N = 2u, E = 1u, T = 20u;
    const uint32_t rp[3] = {0u, 1u, 1u}, ci[1] = {1u};
    const float w0[1] = {0.5f}, xp0[2] = {0.0f, 0.0f}, yp0[2] = {0.0f, 0.0f};
    bm_neuro_stdp_desc sd = {N, E, T, 1.0f, 20.0f, 25.0f, 0.08f, 0.06f,
                             0.0f, 1.0f, 0.2f, 200.0f, 0.0f, 0u};
    const int deltas[6] = {1, 4, 10, -1, -4, -10};
    for (int k = 0; k < 6; k++) {
        uint32_t pre[20], post[20];
        memset(pre, 0, sizeof pre);
        memset(post, 0, sizeof post);
        const int dt_p = deltas[k];
        if (dt_p > 0) {
            pre[2] = 1u << 0;
            post[2 + dt_p] = 1u << 1;
        } else {
            post[2] = 1u << 1;
            pre[2 - dt_p] = 1u << 0;
        }
        float wo[1], xpo[2], ypo[2];
        CHECK(bm_cpu_neuro_stdp_f32(&sd, rp, ci, w0, NULL, NULL, pre, post,
                                    xp0, yp0, wo, NULL, NULL, xpo, ypo, NULL,
                                    NULL) == BM_OK);
        const double expected_dw =
            dt_p > 0 ? ((double)sd.a_plus * exp(-(double)dt_p / (double)sd.tau_plus))
                     : (-(double)sd.a_minus * exp((double)dt_p / (double)sd.tau_minus));
        CHECK(fabs(((double)wo[0] - 0.5) - expected_dw) < 1e-6);
    }

    // (b) Exact Tsodyks-Markram steady-state depression at periodic rate f = 50 Hz (ISI = 20 ms).
    const uint32_t T_tm = 2000u; // 2000 ms at dt = 1 ms (100 spikes, T > 32 path!)
    uint32_t *pre_tm = (uint32_t *)calloc(T_tm, 4u);
    uint32_t *post_tm = (uint32_t *)calloc(T_tm, 4u);
    for (uint32_t t = 0u; t < T_tm; t += 20u) pre_tm[t] = 1u;
    bm_neuro_stdp_desc sd_tm = {2u, 1u, T_tm, 1.0f, 20.0f, 20.0f, 0.01f, 0.01f,
                                0.1f, 0.9f, 0.2f, 200.0f, 0.0f, BM_NEURO_STDP_TM};
    const float u_in[1] = {0.2f}, x_in[1] = {1.0f};
    float wo_tm[1], uo_tm[1], xo_tm[1], xpo_tm[2], ypo_tm[2];
    CHECK(bm_cpu_neuro_stdp_f32(&sd_tm, rp, ci, w0, u_in, x_in, pre_tm, post_tm,
                                xp0, yp0, wo_tm, uo_tm, xo_tm, xpo_tm, ypo_tm,
                                NULL, NULL) == BM_OK);
    // Exact discrete pre-spike steady state x_inf- after 19 ms recovery since t=1980 spike:
    const double e_isi = exp(-20.0 / 200.0);
    const double x_pre_ss = (1.0 - e_isi) / (1.0 - (1.0 - 0.2) * e_isi);
    // At t = 1999 (19 steps after spike at t=1980): x = 1 - (1 - (1-U)*x_pre_ss)*exp(-19/200).
    const double x_after = 1.0 - (1.0 - 0.8 * x_pre_ss) * exp(-19.0 / 200.0);
    CHECK(fabs((double)xo_tm[0] - x_after) < 1e-4);
    // Also check continuous steady-state relation 1 / (1 + U * f * tau_rec) ~ x_pre_ss (within discretization).
    const double x_cont = 1.0 / (1.0 + 0.2 * 0.05 * 200.0);
    CHECK(fabs(x_pre_ss - x_cont) < 0.02);
    CHECK(wo_tm[0] >= sd_tm.w_min && wo_tm[0] <= sd_tm.w_max);
    free(pre_tm); free(post_tm);
}

// ---------------------------------------------------------------------------
// Test 5: Pillar 4 — Multi-Channel Spike Template Matching & 100% Recovery
// ---------------------------------------------------------------------------

static void test_spike_match_cpu(void)
{
    const uint32_t C = 16u, T = 512u, K = 8u, W = 17u;
    const uint32_t t_out = T - W + 1u;
    uint64_t seed = 17104ull;
    float *rec = (float *)malloc((size_t)C * T * 4u);
    float *tpl = (float *)malloc((size_t)K * C * W * 4u);
    for (size_t i = 0u; i < (size_t)C * T; i++) rec[i] = (float)(rng_u01(&seed) - 0.5);
    for (size_t i = 0u; i < (size_t)K * C * W; i++) tpl[i] = (float)(rng_u01(&seed) - 0.5);

    bm_neuro_spike_match_desc md = {C, T, K, W, 8u, 64u, 2.0f, BM_NEURO_MATCH_NORMALIZE};
    float *sc1 = (float *)malloc((size_t)t_out * K * 4u);
    float *sc10 = (float *)malloc((size_t)t_out * K * 4u);
    uint32_t cnt1 = 0u, cnt10 = 0u;
    uint32_t st1[64], sk1[64], st10[64], sk10[64];
    float sa1[64], sa10[64];
    bm_neuro_params p1 = {1u, 0u}, p10 = {10u, 0u};

    CHECK(bm_cpu_neuro_spike_match_f32(&md, rec, tpl, sc1, &cnt1, st1, sk1, sa1,
                                       &p1, NULL) == BM_OK);
    CHECK(bm_cpu_neuro_spike_match_f32(&md, rec, tpl, sc10, &cnt10, st10, sk10,
                                       sa10, &p10, NULL) == BM_OK);
    CHECK(max_abs_f32(sc1, sc10, (size_t)t_out * K) < 1e-5);
    CHECK(cnt1 == cnt10);

    // Independent pure-double cross-correlation check!
    double *ref_sc = (double *)malloc((size_t)t_out * K * sizeof(double));
    for (uint32_t k = 0u; k < K; k++) {
        double nrm2 = 0.0;
        for (uint32_t c = 0u; c < C; c++)
            for (uint32_t tau = 0u; tau < W; tau++) {
                const double v = tpl[((size_t)k * C + c) * W + tau];
                nrm2 += v * v;
            }
        const double inv = 1.0 / sqrt(nrm2);
        for (uint32_t t = 0u; t < t_out; t++) {
            double acc = 0.0;
            for (uint32_t c = 0u; c < C; c++)
                for (uint32_t tau = 0u; tau < W; tau++)
                    acc += (double)rec[(size_t)c * T + (t + tau)] *
                           (double)tpl[((size_t)k * C + c) * W + tau];
            ref_sc[(size_t)t * K + k] = acc * inv;
        }
    }
    CHECK(rel_l2_f64_f32(sc1, ref_sc, (size_t)t_out * K) < 1e-5);

    // 100% precision & recall noiseless synthetic spike recovery!
    memset(rec, 0, (size_t)C * T * 4u);
    const uint32_t inj_t[6] = {20u, 90u, 170u, 250u, 340u, 430u};
    const uint32_t inj_k[6] = {0u, 3u, 7u, 2u, 5u, 1u};
    const float inj_a[6] = {1.0f, 1.5f, 0.8f, 2.2f, 1.1f, 3.0f};
    for (int s = 0; s < 6; s++) {
        for (uint32_t c = 0u; c < C; c++)
            for (uint32_t tau = 0u; tau < W; tau++)
                rec[(size_t)c * T + (inj_t[s] + tau)] +=
                    inj_a[s] * tpl[((size_t)inj_k[s] * C + c) * W + tau];
    }
    md.nms_radius = W;
    md.threshold = 2.0f;
    CHECK(bm_cpu_neuro_spike_match_f32(&md, rec, tpl, sc1, &cnt1, st1, sk1, sa1,
                                       &p10, NULL) == BM_OK);
    CHECK(cnt1 == 6u);
    for (uint32_t s = 0u; s < 6u && s < cnt1; s++) {
        CHECK(st1[s] == inj_t[s]);
        CHECK(sk1[s] == inj_k[s]);
        CHECK(fabsf(sa1[s] - inj_a[s]) < 1e-4f);
    }

    free(rec); free(tpl); free(sc1); free(sc10); free(ref_sc);
}

// ---------------------------------------------------------------------------
// Test 6: Pillar 5 — EEG/MEG Inverse Source Localization & sLORETA Zero-Bias
// ---------------------------------------------------------------------------

static void test_source_loc_cpu(void)
{
    const uint32_t M = 32u, D = 96u, B = D;
    uint64_t seed = 17105ull;
    float *L = (float *)malloc((size_t)M * D * 4u);
    float *Cmat = (float *)calloc((size_t)M * M, 4u);
    float *Y = (float *)malloc((size_t)M * B * 4u);

    // Build distinct cortical dipole lead-fields with varying depths (scales 0.3..3.0).
    for (uint32_t d = 0u; d < D; d++) {
        const double depth = 0.3 + 2.7 * rng_u01(&seed);
        for (uint32_t m = 0u; m < M; m++) {
            const double val = depth * (rng_u01(&seed) - 0.5);
            L[(size_t)m * D + d] = (float)val;
            Y[(size_t)m * B + d] = (float)val; // noiseless single-dipole measurement y_d = L[:, d]!
        }
    }
    // Build SPD covariance C = A A^T + 0.5 I.
    float *tmp = (float *)malloc((size_t)M * M * 4u);
    for (size_t i = 0u; i < (size_t)M * M; i++) tmp[i] = (float)(0.2 * (rng_u01(&seed) - 0.5));
    for (uint32_t i = 0u; i < M; i++) {
        for (uint32_t j = 0u; j < M; j++) {
            double s = (i == j) ? 0.5 : 0.0;
            for (uint32_t k = 0u; k < M; k++) s += (double)tmp[i * M + k] * tmp[j * M + k];
            Cmat[i * M + j] = (float)s;
        }
    }

    float *J = (float *)malloc((size_t)D * B * 4u);
    float *J10 = (float *)malloc((size_t)D * B * 4u);
    float *nrm = (float *)malloc(D * 4u);
    bm_neuro_params p1 = {1u, 0u}, p10 = {10u, 0u};

    // (a) EXACT sLORETA Zero Dipole-Localization Bias Theorem across ALL D dipoles!
    bm_neuro_source_loc_desc d_sl = {M, D, B, BM_NEURO_SOURCE_SLORETA, 0.05f, 0u};
    CHECK(bm_cpu_neuro_source_loc_f32(&d_sl, L, Cmat, Y, J, nrm, &p1, NULL) == BM_OK);
    CHECK(bm_cpu_neuro_source_loc_f32(&d_sl, L, Cmat, Y, J10, NULL, &p10, NULL) == BM_OK);
    CHECK(rel_l2_f32(J, J10, (size_t)D * B) < 1e-5);
    uint32_t loc_errs = 0u;
    for (uint32_t d_star = 0u; d_star < D; d_star++) {
        uint32_t best_d = 0u;
        float best_v = -1.0f;
        for (uint32_t d = 0u; d < D; d++) {
            const float v = fabsf(J[(size_t)d * B + d_star]);
            if (v > best_v) { best_v = v; best_d = d; }
        }
        if (best_d != d_star) loc_errs++;
    }
    CHECK(loc_errs == 0u);

    // (b) Exact LCMV unity-gain constraint: w_{d*}^T l_{d*} == 1.0 for EVERY dipole!
    bm_neuro_source_loc_desc d_lc = {M, D, B, BM_NEURO_SOURCE_LCMV, 0.05f, 0u};
    CHECK(bm_cpu_neuro_source_loc_f32(&d_lc, L, Cmat, Y, J, nrm, &p10, NULL) == BM_OK);
    for (uint32_t d = 0u; d < D; d++) {
        CHECK(fabsf(J[(size_t)d * B + d] - 1.0f) < 1e-5f);
    }

    // (c) Verify MNE and dSPM succeed and match 1T == 10T!
    for (int mth = 0; mth < 2; mth++) {
        bm_neuro_source_loc_desc dm = {
            M, D, B, mth == 0 ? BM_NEURO_SOURCE_MNE : BM_NEURO_SOURCE_DSPM,
            0.05f, 0u};
        CHECK(bm_cpu_neuro_source_loc_f32(&dm, L, Cmat, Y, J, nrm, &p1, NULL) == BM_OK);
        CHECK(bm_cpu_neuro_source_loc_f32(&dm, L, Cmat, Y, J10, NULL, &p10, NULL) == BM_OK);
        CHECK(rel_l2_f32(J, J10, (size_t)D * B) < 1e-5);
    }

    // (d) Non-SPD covariance rejected with BM_ERR_RANGE.
    Cmat[0] = -10.0f;
    CHECK(bm_cpu_neuro_source_loc_f32(&d_sl, L, Cmat, Y, J, NULL, NULL, NULL) ==
          BM_ERR_RANGE);

    free(L); free(Cmat); free(Y); free(tmp); free(J); free(J10); free(nrm);
}

// ---------------------------------------------------------------------------
// Test 7: Pillar 6 — Kuramoto Conservation & Synchronization + Wilson-Cowan BOLD
// ---------------------------------------------------------------------------

static void test_connectome_cpu(void)
{
    const uint32_t B = 6u, N = 32u, T = 100u;
    uint64_t seed = 17106ull;
    float *W = (float *)calloc((size_t)N * N, 4u);
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = i + 1u; j < N; j++) {
            const float w = (float)(0.5 + 0.5 * rng_u01(&seed));
            W[i * N + j] = w;
            W[j * N + i] = w; // symmetric!
        }
    }
    float *th0 = (float *)malloc((size_t)B * N * 4u);
    float *om = (float *)malloc((size_t)B * N * 4u);
    for (size_t k = 0u; k < (size_t)B * N; k++) {
        th0[k] = (float)(-3.0 + 6.0 * rng_u01(&seed));
        om[k] = (float)(1.0 + 0.4 * (rng_u01(&seed) - 0.5));
    }
    bm_neuro_connectome_desc kd =
        bm_neuro_connectome_desc_default(B, N, T, BM_NEURO_CONN_KURAMOTO);
    kd.dt = 0.02f;
    kd.coupling_k = 3.0f;
    float *tho1 = (float *)malloc((size_t)B * N * 4u);
    float *tho10 = (float *)malloc((size_t)B * N * 4u);
    float *ord1 = (float *)malloc((size_t)B * T * 4u);
    float *ord10 = (float *)malloc((size_t)B * T * 4u);
    bm_neuro_params p1 = {1u, 0u}, p10 = {10u, 0u};
    CHECK(bm_cpu_neuro_connectome_f32(&kd, W, th0, om, NULL, NULL, tho1, NULL,
                                      ord1, NULL, NULL, &p1, NULL) == BM_OK);
    CHECK(bm_cpu_neuro_connectome_f32(&kd, W, th0, om, NULL, NULL, tho10, NULL,
                                      ord10, NULL, NULL, &p10, NULL) == BM_OK);
    CHECK(max_abs_f32(tho1, tho10, (size_t)B * N) < 1e-6);

    // (a) Exact mean-phase conservation for symmetric W = W^T!
    const double t_end = (double)T * (double)kd.dt;
    for (uint32_t b = 0u; b < B; b++) {
        double m0 = 0.0, mw = 0.0, m1 = 0.0;
        for (uint32_t i = 0u; i < N; i++) {
            m0 += th0[b * N + i];
            mw += om[b * N + i];
            m1 += tho1[b * N + i];
        }
        m0 /= N; mw /= N; m1 /= N;
        CHECK(fabs(m1 - (m0 + mw * t_end)) < 1e-5);
        for (uint32_t t = 0u; t < T; t++) {
            CHECK(ord1[b * T + t] >= 0.0f && ord1[b * T + t] <= 1.0f);
        }
    }

    // (b) Supercritical all-to-all identical oscillators synchronize: R(T) -> 1!
    for (uint32_t i = 0u; i < N; i++)
        for (uint32_t j = 0u; j < N; j++) W[i * N + j] = (i == j) ? 0.0f : 1.0f;
    for (uint32_t i = 0u; i < N; i++) {
        th0[i] = (float)(0.8 * sin((double)i));
        om[i] = 2.0f;
    }
    bm_neuro_connectome_desc kd_sync =
        bm_neuro_connectome_desc_default(1u, N, 200u, BM_NEURO_CONN_KURAMOTO);
    kd_sync.dt = 0.05f;
    kd_sync.coupling_k = 4.0f;
    float *ord_s = (float *)malloc(200u * 4u);
    CHECK(bm_cpu_neuro_connectome_f32(&kd_sync, W, th0, om, NULL, NULL, tho1,
                                      NULL, ord_s, NULL, NULL, &p1, NULL) == BM_OK);
    CHECK(ord_s[199] > 0.999f);
    free(ord_s);

    // (c) Wilson-Cowan + Balloon-Windkessel BOLD parity (1T == 10T) & evoked response.
    bm_neuro_connectome_desc wd =
        bm_neuro_connectome_desc_default(B, N, 50u, BM_NEURO_CONN_WILSON_COWAN);
    wd.flags = BM_NEURO_CONN_BOLD;
    float *e0 = (float *)malloc((size_t)B * N * 4u);
    float *i0 = (float *)malloc((size_t)B * N * 4u);
    float *ext_e = (float *)malloc((size_t)B * N * 4u);
    for (size_t k = 0u; k < (size_t)B * N; k++) {
        e0[k] = 0.15f; i0[k] = 0.10f; ext_e[k] = 1.5f;
    }
    float *eo1 = (float *)malloc((size_t)B * N * 4u), *io1 = (float *)malloc((size_t)B * N * 4u);
    float *eo10 = (float *)malloc((size_t)B * N * 4u), *io10 = (float *)malloc((size_t)B * N * 4u);
    float *bld1 = (float *)malloc((size_t)B * N * 4u), *bld10 = (float *)malloc((size_t)B * N * 4u);
    CHECK(bm_cpu_neuro_connectome_f32(&wd, W, e0, i0, ext_e, NULL, eo1, io1,
                                      ord1, bld1, NULL, &p1, NULL) == BM_OK);
    CHECK(bm_cpu_neuro_connectome_f32(&wd, W, e0, i0, ext_e, NULL, eo10, io10,
                                      ord10, bld10, NULL, &p10, NULL) == BM_OK);
    CHECK(max_abs_f32(eo1, eo10, (size_t)B * N) < 1e-6);
    CHECK(max_abs_f32(bld1, bld10, (size_t)B * N) < 1e-6);
    CHECK(fabsf(bld1[0]) > 1e-6f);

    free(W); free(th0); free(om); free(tho1); free(tho10); free(ord1);
    free(ord10); free(e0); free(i0); free(ext_e); free(eo1); free(io1);
    free(eo10); free(io10); free(bld1); free(bld10);
}

// ---------------------------------------------------------------------------
// Test 8: 4-Thread Concurrent CPU TSan Stress (TLS Destructor Safety)
// ---------------------------------------------------------------------------

static void *cpu_tsan_worker(void *arg)
{
    const uint32_t tid = *(const uint32_t *)arg;
    // Hines on 8 trees x 32 compartments (exercises TLS scratch per thread).
    int32_t par[32];
    par[0] = -1;
    for (uint32_t i = 1u; i < 32u; i++) par[i] = (int32_t)((i - 1u) / 2u);
    float buf[8 * 32], vo[8 * 32];
    for (int i = 0; i < 8 * 32; i++) buf[i] = 1.0f + 0.01f * (float)((i + tid) & 7);
    bm_neuro_hines_desc hd = {8u, 32u, 16u, BM_NEURO_HINES_CN, 0.05f, 0u};
    bm_neuro_params p2 = {2u, 0u};
    CHECK(bm_cpu_neuro_hines_f32(&hd, par, buf, buf, buf, buf, NULL, NULL, NULL,
                                 buf, vo, NULL, &p2, NULL) == BM_OK);
    // Kuramoto on 4 realizations x 16 regions.
    float W[16 * 16], s0[4 * 16], s1[4 * 16], so[4 * 16], op[4 * 8];
    for (int i = 0; i < 16 * 16; i++) W[i] = 0.5f;
    for (int i = 0; i < 64; i++) { s0[i] = 0.1f * (float)i; s1[i] = 1.0f; }
    bm_neuro_connectome_desc kd =
        bm_neuro_connectome_desc_default(4u, 16u, 8u, BM_NEURO_CONN_KURAMOTO);
    CHECK(bm_cpu_neuro_connectome_f32(&kd, W, s0, s1, NULL, NULL, so, NULL, op,
                                      NULL, NULL, &p2, NULL) == BM_OK);
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    uint32_t ids[4] = {0u, 1u, 2u, 3u};
    for (int i = 0; i < 4; i++) CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &ids[i]) == 0);
    for (int i = 0; i < 4; i++) CHECK(pthread_join(th[i], NULL) == 0);
}

// ---------------------------------------------------------------------------
// Hardware Helpers (Shared, Private, and 0xA5 Canary Metal Buffers)
// ---------------------------------------------------------------------------

static id<MTLBuffer> hw_buf_shared(id<MTLDevice> dev, const void *src, size_t len)
{
    id<MTLBuffer> b = [dev newBufferWithLength:(len > 0u ? len : 64u)
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    if (b != nil && src != NULL && len > 0u) memcpy(b.contents, src, len);
    return b;
}

static id<MTLBuffer> hw_buf_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                    const void *src, size_t len)
{
    const size_t alen = len > 0u ? len : 64u;
    id<MTLBuffer> priv = [dev newBufferWithLength:alen
                                          options:MTLResourceStorageModePrivate];
    CHECK(priv != nil);
    if (priv != nil && src != NULL && len > 0u) {
        id<MTLBuffer> stg = hw_buf_shared(dev, src, len);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:stg sourceOffset:0u toBuffer:priv destinationOffset:0u size:len];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }
    return priv;
}

static void hw_read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                            id<MTLBuffer> priv, void *dst, size_t len)
{
    id<MTLBuffer> stg = hw_buf_shared(dev, NULL, len);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv sourceOffset:0u toBuffer:stg destinationOffset:0u size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);
    memcpy(dst, stg.contents, len);
}

static id<MTLBuffer> hw_buf_canary(id<MTLDevice> dev, const void *src,
                                   size_t len, size_t off)
{
    const size_t tot = off + len + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:tot
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    if (b != nil) {
        memset(b.contents, 0xA5, tot);
        if (src != NULL && len > 0u) memcpy((uint8_t *)b.contents + off, src, len);
    }
    return b;
}

static void hw_check_canaries(id<MTLBuffer> b, size_t len, size_t off)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) CHECK(p[i] == 0xA5u);
    for (size_t i = off + len; i < off + len + 64u; i++) CHECK(p[i] == 0xA5u);
}

// ---------------------------------------------------------------------------
// HW Test 1: All Modes Parity (CPU == GPU == AUTO == HETERO) Across 6 Pillars
// ---------------------------------------------------------------------------

static void test_hw_all_modes_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_neuro *ctxs[4] = {NULL, NULL, NULL, NULL};
    const bm_neuro_mode modes[4] = {BM_NEURO_CPU, BM_NEURO_GPU, BM_NEURO_AUTO,
                                    BM_NEURO_HETERO};
    char msg[1024] = {0};
    for (int m = 0; m < 4; m++) {
        bm_status cs = bm_gpu_neuro_create((__bridge void *)dev,
                                           (__bridge void *)q, modes[m],
                                           &ctxs[m], msg, sizeof msg);
        if (cs != BM_OK) {
            fprintf(stderr, "bm_gpu_neuro_create(mode=%d) failed: %s\n", m,
                    msg);
        }
        CHECK(cs == BM_OK);
        if (ctxs[m] == NULL) {
            for (int k = 0; k < m; k++) bm_gpu_neuro_free(ctxs[k]);
            return;
        }
    }

    // 1. SNN (HH & AdEx)
    for (int mod = 0; mod < 2; mod++) {
        const uint32_t N = 128u, deg = 8u, E = N * deg, T = 40u;
        const uint32_t words = (N + 31u) >> 5u;
        uint32_t rp[129], ci[1024], inh[1024], rfi[128];
        float wt[1024], ie[128], vi[128], mi[128], hi[128], ni[128], wi[128], gei[128], gii[128];
        uint64_t seed = 9101ull + (uint64_t)mod;
        for (uint32_t i = 0u; i < N; i++) {
            rp[i] = i * deg;
            for (uint32_t k = 0u; k < deg; k++) {
                const uint32_t e = i * deg + k;
                ci[e] = (i + 3u + k * 5u) % N;
                wt[e] = (float)(0.02 + 0.02 * rng_u01(&seed));
                inh[e] = (k == 0u) ? 1u : 0u;
            }
            vi[i] = -65.0f;
            bm_neuro_hh_steady_state(-65.0f, &mi[i], &hi[i], &ni[i]);
            wi[i] = 0.0f; gei[i] = 0.0f; gii[i] = 0.0f; rfi[i] = 0u;
            ie[i] = mod == 0 ? 15.0f : 2000.0f;
        }
        rp[N] = E;
        bm_neuro_snn_desc sd = bm_neuro_snn_desc_default(
            N, E, T, mod == 0 ? BM_NEURO_SNN_HH : BM_NEURO_SNN_ADEX);
        if (mod == 1) sd.dt = 0.1f;
        float c_vo[128], c_mo[128], c_ho[128], c_no[128], c_wo[128], c_ge[128], c_gi[128];
        uint32_t c_rf[128], c_sc[128], c_sb[40 * 4];
        CHECK(bm_cpu_neuro_snn_step_f32(
                  &sd, rp, ci, wt, inh, ie, vi, mod == 0 ? mi : NULL,
                  mod == 0 ? hi : NULL, mod == 0 ? ni : NULL,
                  mod == 1 ? wi : NULL, gei, gii, rfi, c_vo,
                  mod == 0 ? c_mo : NULL, mod == 0 ? c_ho : NULL,
                  mod == 0 ? c_no : NULL, mod == 1 ? c_wo : NULL, c_ge, c_gi,
                  c_rf, c_sc, c_sb, NULL, NULL) == BM_OK);

        id<MTLBuffer> b_rp = hw_buf_shared(dev, rp, sizeof rp);
        id<MTLBuffer> b_ci = hw_buf_shared(dev, ci, sizeof ci);
        id<MTLBuffer> b_wt = hw_buf_shared(dev, wt, sizeof wt);
        id<MTLBuffer> b_in = hw_buf_shared(dev, inh, sizeof inh);
        id<MTLBuffer> b_ie = hw_buf_shared(dev, ie, sizeof ie);
        id<MTLBuffer> b_vi = hw_buf_shared(dev, vi, sizeof vi);
        id<MTLBuffer> b_mi = hw_buf_shared(dev, mi, sizeof mi);
        id<MTLBuffer> b_hi = hw_buf_shared(dev, hi, sizeof hi);
        id<MTLBuffer> b_ni = hw_buf_shared(dev, ni, sizeof ni);
        id<MTLBuffer> b_wi = hw_buf_shared(dev, wi, sizeof wi);
        id<MTLBuffer> b_ge = hw_buf_shared(dev, gei, sizeof gei);
        id<MTLBuffer> b_gi = hw_buf_shared(dev, gii, sizeof gii);
        id<MTLBuffer> b_rf = hw_buf_shared(dev, rfi, sizeof rfi);
        id<MTLBuffer> o_v = hw_buf_shared(dev, NULL, sizeof c_vo);
        id<MTLBuffer> o_m = hw_buf_shared(dev, NULL, sizeof c_mo);
        id<MTLBuffer> o_h = hw_buf_shared(dev, NULL, sizeof c_ho);
        id<MTLBuffer> o_n = hw_buf_shared(dev, NULL, sizeof c_no);
        id<MTLBuffer> o_w = hw_buf_shared(dev, NULL, sizeof c_wo);
        id<MTLBuffer> o_ge = hw_buf_shared(dev, NULL, sizeof c_ge);
        id<MTLBuffer> o_gi = hw_buf_shared(dev, NULL, sizeof c_gi);
        id<MTLBuffer> o_rf = hw_buf_shared(dev, NULL, sizeof c_rf);
        id<MTLBuffer> o_sc = hw_buf_shared(dev, NULL, sizeof c_sc);
        id<MTLBuffer> o_sb = hw_buf_shared(dev, NULL, (size_t)T * words * 4u);

        for (int m = 0; m < 4; m++) {
            bm_neuro_info info;
            CHECK(bm_gpu_neuro_snn_step_f32(
                      ctxs[m], &sd, (__bridge void *)b_rp, (__bridge void *)b_ci,
                      (__bridge void *)b_wt, (__bridge void *)b_in,
                      (__bridge void *)b_ie, (__bridge void *)b_vi,
                      mod == 0 ? (__bridge void *)b_mi : NULL,
                      mod == 0 ? (__bridge void *)b_hi : NULL,
                      mod == 0 ? (__bridge void *)b_ni : NULL,
                      mod == 1 ? (__bridge void *)b_wi : NULL,
                      (__bridge void *)b_ge, (__bridge void *)b_gi,
                      (__bridge void *)b_rf, (__bridge void *)o_v,
                      mod == 0 ? (__bridge void *)o_m : NULL,
                      mod == 0 ? (__bridge void *)o_h : NULL,
                      mod == 0 ? (__bridge void *)o_n : NULL,
                      mod == 1 ? (__bridge void *)o_w : NULL,
                      (__bridge void *)o_ge, (__bridge void *)o_gi,
                      (__bridge void *)o_rf, (__bridge void *)o_sc,
                      (__bridge void *)o_sb, NULL, &info) == BM_OK);
            CHECK(rel_l2_f32((const float *)o_v.contents, c_vo, N) < 1e-4);
            CHECK(memcmp(o_sc.contents, c_sc, sizeof c_sc) == 0);
            CHECK(memcmp(o_sb.contents, c_sb, (size_t)T * words * 4u) == 0);
        }
    }

    // 2. Hines (BE & CN, plus C=270 > 256 device-scratch path!)
    const uint32_t h_cs[3] = {64u, 160u, 270u};
    for (int ci = 0; ci < 3; ci++) {
        const uint32_t B = 64u, C = h_cs[ci], T = 16u;
        int32_t *par = (int32_t *)malloc(C * 4u);
        par[0] = -1;
        for (uint32_t i = 1u; i < C; i++) par[i] = (int32_t)((i - 1u) / 2u);
        float *gax = (float *)malloc((size_t)B * C * 4u);
        float *cm = (float *)malloc((size_t)B * C * 4u);
        float *gl = (float *)malloc((size_t)B * C * 4u);
        float *el = (float *)malloc((size_t)B * C * 4u);
        float *inj = (float *)malloc((size_t)B * C * 4u);
        float *v0 = (float *)malloc((size_t)B * C * 4u);
        float *c_vo = (float *)malloc((size_t)B * C * 4u);
        uint64_t seed = 9201ull + (uint64_t)ci;
        for (size_t k = 0u; k < (size_t)B * C; k++) {
            gax[k] = (float)(1.0 + 3.0 * rng_u01(&seed));
            cm[k] = 1.0f; gl[k] = 0.1f; el[k] = -65.0f;
            inj[k] = (float)(2.0 * rng_u01(&seed));
            v0[k] = (float)(-70.0 + 15.0 * rng_u01(&seed));
        }
        bm_neuro_hines_desc hd = {B, C, T,
                                  ci == 0 ? BM_NEURO_HINES_BE : BM_NEURO_HINES_CN,
                                  0.05f, 0u};
        CHECK(bm_cpu_neuro_hines_f32(&hd, par, gax, cm, gl, el, NULL, NULL, inj,
                                     v0, c_vo, NULL, NULL, NULL) == BM_OK);
        id<MTLBuffer> b_p = hw_buf_shared(dev, par, C * 4u);
        id<MTLBuffer> b_ga = hw_buf_shared(dev, gax, (size_t)B * C * 4u);
        id<MTLBuffer> b_cm = hw_buf_shared(dev, cm, (size_t)B * C * 4u);
        id<MTLBuffer> b_gl = hw_buf_shared(dev, gl, (size_t)B * C * 4u);
        id<MTLBuffer> b_el = hw_buf_shared(dev, el, (size_t)B * C * 4u);
        id<MTLBuffer> b_ij = hw_buf_shared(dev, inj, (size_t)B * C * 4u);
        id<MTLBuffer> b_v0 = hw_buf_shared(dev, v0, (size_t)B * C * 4u);
        id<MTLBuffer> o_v = hw_buf_shared(dev, NULL, (size_t)B * C * 4u);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_neuro_hines_f32(
                      ctxs[m], &hd, (__bridge void *)b_p, (__bridge void *)b_ga,
                      (__bridge void *)b_cm, (__bridge void *)b_gl,
                      (__bridge void *)b_el, NULL, NULL, (__bridge void *)b_ij,
                      (__bridge void *)b_v0, (__bridge void *)o_v, NULL, NULL,
                      NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)o_v.contents, c_vo, (size_t)B * C) < 1e-5);
        }
        free(par); free(gax); free(cm); free(gl); free(el); free(inj); free(v0); free(c_vo);
    }

    // 3. STDP (fast32 T=16 with TM, and T=40 > 32 without TM)
    for (int ti = 0; ti < 2; ti++) {
        const uint32_t N = 128u, deg = 16u, E = N * deg;
        const uint32_t T = ti == 0 ? 16u : 40u;
        const uint32_t words = (N + 31u) >> 5u;
        const int do_tm = (ti == 0);
        uint32_t *rp = (uint32_t *)malloc((N + 1u) * 4u);
        uint32_t *ci = (uint32_t *)malloc(E * 4u);
        float *wi = (float *)malloc(E * 4u), *ui = (float *)malloc(E * 4u), *xi = (float *)malloc(E * 4u);
        uint32_t *pre = (uint32_t *)malloc((size_t)T * words * 4u);
        uint32_t *pst = (uint32_t *)malloc((size_t)T * words * 4u);
        float *xpi = (float *)calloc(N, 4u), *ypi = (float *)calloc(N, 4u);
        uint64_t seed = 9301ull + (uint64_t)ti;
        for (uint32_t i = 0u; i < N; i++) {
            rp[i] = i * deg;
            for (uint32_t k = 0u; k < deg; k++) {
                const uint32_t e = i * deg + k;
                ci[e] = (i + 1u + k * 7u) % N;
                wi[e] = (float)(0.2 + 0.6 * rng_u01(&seed));
                ui[e] = 0.25f; xi[e] = 0.9f;
            }
        }
        rp[N] = E;
        for (size_t k = 0u; k < (size_t)T * words; k++) {
            pre[k] = (uint32_t)(rng_next(&seed) & rng_next(&seed));
            pst[k] = (uint32_t)(rng_next(&seed) & rng_next(&seed));
        }
        bm_neuro_stdp_desc td = {N, E, T, 1.0f, 20.0f, 25.0f, 0.02f, 0.025f,
                                 0.0f, 1.0f, 0.2f, 200.0f, 50.0f,
                                 do_tm ? BM_NEURO_STDP_TM : 0u};
        float *c_wo = (float *)malloc(E * 4u), *c_uo = (float *)malloc(E * 4u), *c_xo = (float *)malloc(E * 4u);
        float *c_xp = (float *)malloc(N * 4u), *c_yp = (float *)malloc(N * 4u);
        CHECK(bm_cpu_neuro_stdp_f32(&td, rp, ci, wi, do_tm ? ui : NULL,
                                    do_tm ? xi : NULL, pre, pst, xpi, ypi, c_wo,
                                    do_tm ? c_uo : NULL, do_tm ? c_xo : NULL,
                                    c_xp, c_yp, NULL, NULL) == BM_OK);

        id<MTLBuffer> b_rp = hw_buf_shared(dev, rp, (N + 1u) * 4u);
        id<MTLBuffer> b_ci = hw_buf_shared(dev, ci, E * 4u);
        id<MTLBuffer> b_wi = hw_buf_shared(dev, wi, E * 4u);
        id<MTLBuffer> b_ui = hw_buf_shared(dev, ui, E * 4u);
        id<MTLBuffer> b_xi = hw_buf_shared(dev, xi, E * 4u);
        id<MTLBuffer> b_pr = hw_buf_shared(dev, pre, (size_t)T * words * 4u);
        id<MTLBuffer> b_po = hw_buf_shared(dev, pst, (size_t)T * words * 4u);
        id<MTLBuffer> b_xp = hw_buf_shared(dev, xpi, N * 4u);
        id<MTLBuffer> b_yp = hw_buf_shared(dev, ypi, N * 4u);
        id<MTLBuffer> o_wo = hw_buf_shared(dev, NULL, E * 4u);
        id<MTLBuffer> o_uo = hw_buf_shared(dev, NULL, E * 4u);
        id<MTLBuffer> o_xo = hw_buf_shared(dev, NULL, E * 4u);
        id<MTLBuffer> o_xp = hw_buf_shared(dev, NULL, N * 4u);
        id<MTLBuffer> o_yp = hw_buf_shared(dev, NULL, N * 4u);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_neuro_stdp_f32(
                      ctxs[m], &td, (__bridge void *)b_rp, (__bridge void *)b_ci,
                      (__bridge void *)b_wi, do_tm ? (__bridge void *)b_ui : NULL,
                      do_tm ? (__bridge void *)b_xi : NULL, (__bridge void *)b_pr,
                      (__bridge void *)b_po, (__bridge void *)b_xp,
                      (__bridge void *)b_yp, (__bridge void *)o_wo,
                      do_tm ? (__bridge void *)o_uo : NULL,
                      do_tm ? (__bridge void *)o_xo : NULL, (__bridge void *)o_xp,
                      (__bridge void *)o_yp, NULL, NULL) == BM_OK);
            CHECK(max_abs_f32((const float *)o_wo.contents, c_wo, E) < 1e-5);
            CHECK(max_abs_f32((const float *)o_xp.contents, c_xp, N) < 1e-5);
            if (do_tm) CHECK(max_abs_f32((const float *)o_xo.contents, c_xo, E) < 1e-5);
        }
        free(rp); free(ci); free(wi); free(ui); free(xi); free(pre); free(pst);
        free(xpi); free(ypi); free(c_wo); free(c_uo); free(c_xo); free(c_xp); free(c_yp);
    }

    // 4. Spike Match (ragged K=67, C=19, W=13, T=1024 + synthetic spike recovery!)
    {
        const uint32_t C = 19u, T = 1024u, K = 67u, W = 13u, t_out = T - W + 1u;
        float *rec = (float *)calloc((size_t)C * T, 4u);
        float *tpl = (float *)malloc((size_t)K * C * W * 4u);
        uint64_t seed = 9401ull;
        for (size_t i = 0u; i < (size_t)K * C * W; i++) tpl[i] = (float)(rng_u01(&seed) - 0.5);
        for (size_t i = 0u; i < (size_t)C * T; i++) rec[i] = (float)(0.05 * (rng_u01(&seed) - 0.5));
        const uint32_t inj_t[4] = {50u, 260u, 520u, 810u};
        const uint32_t inj_k[4] = {3u, 65u, 17u, 66u};
        for (int s = 0; s < 4; s++) {
            for (uint32_t c = 0u; c < C; c++)
                for (uint32_t tau = 0u; tau < W; tau++)
                    rec[(size_t)c * T + inj_t[s] + tau] +=
                        2.0f * tpl[((size_t)inj_k[s] * C + c) * W + tau];
        }
        bm_neuro_spike_match_desc md = {C, T, K, W, 16u, 32u, 4.0f, BM_NEURO_MATCH_NORMALIZE};
        float *c_sc = (float *)malloc((size_t)t_out * K * 4u);
        uint32_t c_cnt = 0u, c_st[32], c_sk[32];
        float c_sa[32];
        CHECK(bm_cpu_neuro_spike_match_f32(&md, rec, tpl, c_sc, &c_cnt, c_st,
                                           c_sk, c_sa, NULL, NULL) == BM_OK);
        CHECK(c_cnt == 4u);

        id<MTLBuffer> b_rec = hw_buf_shared(dev, rec, (size_t)C * T * 4u);
        id<MTLBuffer> b_tpl = hw_buf_shared(dev, tpl, (size_t)K * C * W * 4u);
        id<MTLBuffer> o_sc = hw_buf_shared(dev, NULL, (size_t)t_out * K * 4u);
        id<MTLBuffer> o_cnt = hw_buf_shared(dev, NULL, 4u);
        id<MTLBuffer> o_st = hw_buf_shared(dev, NULL, 32u * 4u);
        id<MTLBuffer> o_sk = hw_buf_shared(dev, NULL, 32u * 4u);
        id<MTLBuffer> o_sa = hw_buf_shared(dev, NULL, 32u * 4u);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_neuro_spike_match_f32(
                      ctxs[m], &md, (__bridge void *)b_rec, (__bridge void *)b_tpl,
                      (__bridge void *)o_sc, (__bridge void *)o_cnt,
                      (__bridge void *)o_st, (__bridge void *)o_sk,
                      (__bridge void *)o_sa, NULL, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)o_sc.contents, c_sc, (size_t)t_out * K) < 1e-5);
            CHECK(*(const uint32_t *)o_cnt.contents == c_cnt);
            CHECK(memcmp(o_st.contents, c_st, c_cnt * 4u) == 0);
            CHECK(memcmp(o_sk.contents, c_sk, c_cnt * 4u) == 0);
            CHECK(max_abs_f32((const float *)o_sa.contents, c_sa, c_cnt) < 1e-4);
        }
        free(rec); free(tpl); free(c_sc);
    }

    // 5. Source Loc (ALL 4 methods: MNE, dSPM, sLORETA, LCMV)
    {
        const uint32_t M = 32u, D = 128u, B = 64u;
        float *L = (float *)malloc((size_t)M * D * 4u);
        float *Cm = (float *)calloc((size_t)M * M, 4u);
        float *Y = (float *)malloc((size_t)M * B * 4u);
        float *c_J = (float *)malloc((size_t)D * B * 4u);
        float *c_n = (float *)malloc(D * 4u);
        uint64_t seed = 9501ull;
        for (size_t i = 0u; i < (size_t)M * D; i++) L[i] = (float)(rng_u01(&seed) - 0.5);
        for (size_t i = 0u; i < (size_t)M * B; i++) Y[i] = (float)(rng_u01(&seed) - 0.5);
        for (uint32_t i = 0u; i < M; i++) {
            Cm[i * M + i] = 1.0f;
            if (i + 1u < M) Cm[i * M + i + 1u] = Cm[(i + 1u) * M + i] = 0.1f;
        }
        id<MTLBuffer> b_L = hw_buf_shared(dev, L, (size_t)M * D * 4u);
        id<MTLBuffer> b_C = hw_buf_shared(dev, Cm, (size_t)M * M * 4u);
        id<MTLBuffer> b_Y = hw_buf_shared(dev, Y, (size_t)M * B * 4u);
        id<MTLBuffer> o_J = hw_buf_shared(dev, NULL, (size_t)D * B * 4u);
        id<MTLBuffer> o_n = hw_buf_shared(dev, NULL, D * 4u);
        for (int mth = 0; mth < 4; mth++) {
            bm_neuro_source_loc_desc ld = {M, D, B, (bm_neuro_source_method)mth, 0.05f, 0u};
            CHECK(bm_cpu_neuro_source_loc_f32(&ld, L, Cm, Y, c_J, c_n, NULL, NULL) == BM_OK);
            for (int m = 0; m < 4; m++) {
                CHECK(bm_gpu_neuro_source_loc_f32(
                          ctxs[m], &ld, (__bridge void *)b_L, (__bridge void *)b_C,
                          (__bridge void *)b_Y, (__bridge void *)o_J,
                          (__bridge void *)o_n, NULL, NULL) == BM_OK);
                CHECK(rel_l2_f32((const float *)o_J.contents, c_J, (size_t)D * B) < 1e-4);
                CHECK(rel_l2_f32((const float *)o_n.contents, c_n, D) < 1e-4);
            }
        }
        free(L); free(Cm); free(Y); free(c_J); free(c_n);
    }

    // 6. Connectome (Kuramoto N=64 fast, Kuramoto N=260 large, Wilson-Cowan + BOLD)
    for (int ci = 0; ci < 3; ci++) {
        const uint32_t B = 32u, N = ci == 1 ? 260u : 64u, T = 24u;
        const int is_wc = (ci == 2);
        float *W = (float *)malloc((size_t)N * N * 4u);
        float *s0 = (float *)malloc((size_t)B * N * 4u);
        float *s1 = (float *)malloc((size_t)B * N * 4u);
        float *ee = (float *)malloc((size_t)B * N * 4u);
        float *c_s0 = (float *)malloc((size_t)B * N * 4u);
        float *c_s1 = (float *)malloc((size_t)B * N * 4u);
        float *c_op = (float *)malloc((size_t)B * T * 4u);
        float *c_bd = (float *)malloc((size_t)B * N * 4u);
        uint64_t seed = 9601ull + (uint64_t)ci;
        for (size_t i = 0u; i < (size_t)N * N; i++) W[i] = (float)(0.2 + 0.6 * rng_u01(&seed));
        for (size_t i = 0u; i < (size_t)B * N; i++) {
            s0[i] = is_wc ? 0.15f : (float)(-2.0 + 4.0 * rng_u01(&seed));
            s1[i] = is_wc ? 0.10f : (float)(1.0 + 0.3 * rng_u01(&seed));
            ee[i] = 1.2f;
        }
        bm_neuro_connectome_desc cd = bm_neuro_connectome_desc_default(
            B, N, T, is_wc ? BM_NEURO_CONN_WILSON_COWAN : BM_NEURO_CONN_KURAMOTO);
        if (is_wc) cd.flags = BM_NEURO_CONN_BOLD;
        CHECK(bm_cpu_neuro_connectome_f32(&cd, W, s0, s1, is_wc ? ee : NULL,
                                          NULL, c_s0, is_wc ? c_s1 : NULL, c_op,
                                          is_wc ? c_bd : NULL, NULL, NULL,
                                          NULL) == BM_OK);
        id<MTLBuffer> b_W = hw_buf_shared(dev, W, (size_t)N * N * 4u);
        id<MTLBuffer> b_s0 = hw_buf_shared(dev, s0, (size_t)B * N * 4u);
        id<MTLBuffer> b_s1 = hw_buf_shared(dev, s1, (size_t)B * N * 4u);
        id<MTLBuffer> b_ee = hw_buf_shared(dev, ee, (size_t)B * N * 4u);
        id<MTLBuffer> o_s0 = hw_buf_shared(dev, NULL, (size_t)B * N * 4u);
        id<MTLBuffer> o_s1 = hw_buf_shared(dev, NULL, (size_t)B * N * 4u);
        id<MTLBuffer> o_op = hw_buf_shared(dev, NULL, (size_t)B * T * 4u);
        id<MTLBuffer> o_bd = hw_buf_shared(dev, NULL, (size_t)B * N * 4u);
        for (int m = 0; m < 4; m++) {
            CHECK(bm_gpu_neuro_connectome_f32(
                      ctxs[m], &cd, (__bridge void *)b_W, (__bridge void *)b_s0,
                      (__bridge void *)b_s1, is_wc ? (__bridge void *)b_ee : NULL,
                      NULL, (__bridge void *)o_s0,
                      is_wc ? (__bridge void *)o_s1 : NULL,
                      (__bridge void *)o_op,
                      is_wc ? (__bridge void *)o_bd : NULL, NULL, NULL,
                      NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)o_s0.contents, c_s0, (size_t)B * N) < 1e-4);
            CHECK(max_abs_f32((const float *)o_op.contents, c_op, (size_t)B * T) < 1e-4);
            if (is_wc) {
                CHECK(rel_l2_f32((const float *)o_bd.contents, c_bd, (size_t)B * N) < 1e-4);
            }
        }
        free(W); free(s0); free(s1); free(ee);
        free(c_s0); free(c_s1); free(c_op); free(c_bd);
    }

    for (int m = 0; m < 4; m++) bm_gpu_neuro_free(ctxs[m]);
}

// ---------------------------------------------------------------------------
// HW Test 2: Strict MTLStorageModePrivate Matrix & CPU Optional check_range
// ---------------------------------------------------------------------------

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_neuro *c_cpu = NULL, *c_het = NULL, *c_gpu = NULL, *c_auto = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_neuro_create((__bridge void *)dev, (__bridge void *)q, BM_NEURO_CPU, &c_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_neuro_create((__bridge void *)dev, (__bridge void *)q, BM_NEURO_HETERO, &c_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_neuro_create((__bridge void *)dev, (__bridge void *)q, BM_NEURO_GPU, &c_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_neuro_create((__bridge void *)dev, (__bridge void *)q, BM_NEURO_AUTO, &c_auto, msg, sizeof msg) == BM_OK);

    // 1. Hines private matrix + private NONFINITE > RANGE + CPU undersized optional v_traj_out!
    {
        const uint32_t B = 8u, C = 16u, T = 4u;
        int32_t par[16]; par[0] = -1;
        for (uint32_t i = 1u; i < C; i++) par[i] = (int32_t)i - 1;
        float arr[128], c_vo[128];
        for (int i = 0; i < 128; i++) arr[i] = 1.0f;
        bm_neuro_hines_desc hd = {B, C, T, BM_NEURO_HINES_CN, 0.05f, 0u};
        CHECK(bm_cpu_neuro_hines_f32(&hd, par, arr, arr, arr, arr, NULL, NULL,
                                     NULL, arr, c_vo, NULL, NULL, NULL) == BM_OK);
        id<MTLBuffer> p_par = hw_buf_private(dev, q, par, sizeof par);
        id<MTLBuffer> p_arr = hw_buf_private(dev, q, arr, sizeof arr);
        id<MTLBuffer> p_vo = hw_buf_private(dev, q, NULL, sizeof c_vo);
        CHECK(bm_gpu_neuro_hines_f32(c_cpu, &hd, (__bridge void *)p_par, (__bridge void *)p_arr,
                                     (__bridge void *)p_arr, (__bridge void *)p_arr,
                                     (__bridge void *)p_arr, NULL, NULL, NULL,
                                     (__bridge void *)p_arr, (__bridge void *)p_vo, NULL,
                                     NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_neuro_hines_f32(c_het, &hd, (__bridge void *)p_par, (__bridge void *)p_arr,
                                     (__bridge void *)p_arr, (__bridge void *)p_arr,
                                     (__bridge void *)p_arr, NULL, NULL, NULL,
                                     (__bridge void *)p_arr, (__bridge void *)p_vo, NULL,
                                     NULL, NULL) == BM_ERR_ARG);
        bm_neuro_info info;
        CHECK(bm_gpu_neuro_hines_f32(c_gpu, &hd, (__bridge void *)p_par, (__bridge void *)p_arr,
                                     (__bridge void *)p_arr, (__bridge void *)p_arr,
                                     (__bridge void *)p_arr, NULL, NULL, NULL,
                                     (__bridge void *)p_arr, (__bridge void *)p_vo, NULL,
                                     NULL, &info) == BM_OK);
        CHECK(info.output_rms > 0.0);
        float out[128];
        hw_read_private(dev, q, p_vo, out, sizeof out);
        CHECK(rel_l2_f32(out, c_vo, 128u) < 1e-5);
        CHECK(bm_gpu_neuro_hines_f32(c_auto, &hd, (__bridge void *)p_par, (__bridge void *)p_arr,
                                     (__bridge void *)p_arr, (__bridge void *)p_arr,
                                     (__bridge void *)p_arr, NULL, NULL, NULL,
                                     (__bridge void *)p_arr, (__bridge void *)p_vo, NULL,
                                     NULL, NULL) == BM_OK);
        // Private NONFINITE > RANGE: par[0] = 0 (RANGE) + arr[127] = NAN (NONFINITE) -> NONFINITE!
        par[0] = 0; arr[127] = NAN;
        id<MTLBuffer> p_par_bad = hw_buf_private(dev, q, par, sizeof par);
        id<MTLBuffer> p_arr_nf = hw_buf_private(dev, q, arr, sizeof arr);
        CHECK(bm_gpu_neuro_hines_f32(c_gpu, &hd, (__bridge void *)p_par_bad, (__bridge void *)p_arr_nf,
                                     (__bridge void *)p_arr, (__bridge void *)p_arr,
                                     (__bridge void *)p_arr, NULL, NULL, NULL,
                                     (__bridge void *)p_arr, (__bridge void *)p_vo, NULL,
                                     NULL, NULL) == BM_ERR_NONFINITE);
        // CPU mode undersized optional v_traj_out rejected BEFORE CPU dispatch!
        par[0] = -1; arr[127] = 1.0f;
        id<MTLBuffer> s_par = hw_buf_shared(dev, par, sizeof par);
        id<MTLBuffer> s_arr = hw_buf_shared(dev, arr, sizeof arr);
        id<MTLBuffer> s_vo = hw_buf_shared(dev, NULL, sizeof c_vo);
        id<MTLBuffer> tiny = hw_buf_shared(dev, NULL, 16u);
        CHECK(bm_gpu_neuro_hines_f32(c_cpu, &hd, (__bridge void *)s_par, (__bridge void *)s_arr,
                                     (__bridge void *)s_arr, (__bridge void *)s_arr,
                                     (__bridge void *)s_arr, NULL, NULL, NULL,
                                     (__bridge void *)s_arr, (__bridge void *)s_vo,
                                     (__bridge void *)tiny, NULL, NULL) == BM_ERR_ARG);
    }

    // 2. SNN private matrix (CPU/HETERO reject, GPU/AUTO accept)
    {
        const uint32_t N = 32u, T = 4u;
        uint32_t rp[33]; memset(rp, 0, sizeof rp);
        uint32_t rfi[32]; memset(rfi, 0, sizeof rfi);
        float ie[32], vi[32], mi[32], hi[32], ni[32], z[32];
        for (uint32_t i = 0u; i < N; i++) {
            ie[i] = 10.0f; vi[i] = -65.0f; z[i] = 0.0f;
            bm_neuro_hh_steady_state(-65.0f, &mi[i], &hi[i], &ni[i]);
        }
        bm_neuro_snn_desc sd = bm_neuro_snn_desc_default(N, 0u, T, BM_NEURO_SNN_HH);
        id<MTLBuffer> p_rp = hw_buf_private(dev, q, rp, sizeof rp);
        id<MTLBuffer> p_ie = hw_buf_private(dev, q, ie, sizeof ie);
        id<MTLBuffer> p_vi = hw_buf_private(dev, q, vi, sizeof vi);
        id<MTLBuffer> p_mi = hw_buf_private(dev, q, mi, sizeof mi);
        id<MTLBuffer> p_hi = hw_buf_private(dev, q, hi, sizeof hi);
        id<MTLBuffer> p_ni = hw_buf_private(dev, q, ni, sizeof ni);
        id<MTLBuffer> p_z = hw_buf_private(dev, q, z, sizeof z);
        id<MTLBuffer> p_rf = hw_buf_private(dev, q, rfi, sizeof rfi);
        id<MTLBuffer> o1 = hw_buf_private(dev, q, NULL, N * 4u);
        id<MTLBuffer> o2 = hw_buf_private(dev, q, NULL, N * 4u);
        id<MTLBuffer> o3 = hw_buf_private(dev, q, NULL, N * 4u);
        id<MTLBuffer> o4 = hw_buf_private(dev, q, NULL, N * 4u);
        id<MTLBuffer> o5 = hw_buf_private(dev, q, NULL, N * 4u);
        id<MTLBuffer> o6 = hw_buf_private(dev, q, NULL, N * 4u);
        id<MTLBuffer> o7 = hw_buf_private(dev, q, NULL, N * 4u);
        id<MTLBuffer> o8 = hw_buf_private(dev, q, NULL, N * 4u);
        CHECK(bm_gpu_neuro_snn_step_f32(c_cpu, &sd, (__bridge void *)p_rp, NULL, NULL, NULL,
                                        (__bridge void *)p_ie, (__bridge void *)p_vi,
                                        (__bridge void *)p_mi, (__bridge void *)p_hi,
                                        (__bridge void *)p_ni, NULL, (__bridge void *)p_z,
                                        (__bridge void *)p_z, (__bridge void *)p_rf,
                                        (__bridge void *)o1, (__bridge void *)o2,
                                        (__bridge void *)o3, (__bridge void *)o4, NULL,
                                        (__bridge void *)o5, (__bridge void *)o6,
                                        (__bridge void *)o7, (__bridge void *)o8, NULL,
                                        NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_neuro_snn_step_f32(c_het, &sd, (__bridge void *)p_rp, NULL, NULL, NULL,
                                        (__bridge void *)p_ie, (__bridge void *)p_vi,
                                        (__bridge void *)p_mi, (__bridge void *)p_hi,
                                        (__bridge void *)p_ni, NULL, (__bridge void *)p_z,
                                        (__bridge void *)p_z, (__bridge void *)p_rf,
                                        (__bridge void *)o1, (__bridge void *)o2,
                                        (__bridge void *)o3, (__bridge void *)o4, NULL,
                                        (__bridge void *)o5, (__bridge void *)o6,
                                        (__bridge void *)o7, (__bridge void *)o8, NULL,
                                        NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_neuro_snn_step_f32(c_gpu, &sd, (__bridge void *)p_rp, NULL, NULL, NULL,
                                        (__bridge void *)p_ie, (__bridge void *)p_vi,
                                        (__bridge void *)p_mi, (__bridge void *)p_hi,
                                        (__bridge void *)p_ni, NULL, (__bridge void *)p_z,
                                        (__bridge void *)p_z, (__bridge void *)p_rf,
                                        (__bridge void *)o1, (__bridge void *)o2,
                                        (__bridge void *)o3, (__bridge void *)o4, NULL,
                                        (__bridge void *)o5, (__bridge void *)o6,
                                        (__bridge void *)o7, (__bridge void *)o8, NULL,
                                        NULL, NULL) == BM_OK);
        CHECK(bm_gpu_neuro_snn_step_f32(c_auto, &sd, (__bridge void *)p_rp, NULL, NULL, NULL,
                                        (__bridge void *)p_ie, (__bridge void *)p_vi,
                                        (__bridge void *)p_mi, (__bridge void *)p_hi,
                                        (__bridge void *)p_ni, NULL, (__bridge void *)p_z,
                                        (__bridge void *)p_z, (__bridge void *)p_rf,
                                        (__bridge void *)o1, (__bridge void *)o2,
                                        (__bridge void *)o3, (__bridge void *)o4, NULL,
                                        (__bridge void *)o5, (__bridge void *)o6,
                                        (__bridge void *)o7, (__bridge void *)o8, NULL,
                                        NULL, NULL) == BM_OK);
    }

    // 3. STDP, Spike Match, Source Loc, Connectome private matrices!
    {
        // STDP
        const uint32_t rp[3] = {0u, 1u, 1u}, ci[1] = {1u}, sp[2] = {1u, 2u};
        const float w[1] = {0.5f}, z2[2] = {0.0f, 0.0f};
        bm_neuro_stdp_desc td = {2u, 1u, 2u, 1.0f, 20.0f, 20.0f, 0.01f, 0.01f, 0.0f, 1.0f, 0.2f, 200.0f, 0.0f, 0u};
        id<MTLBuffer> p_rp = hw_buf_private(dev, q, rp, sizeof rp);
        id<MTLBuffer> p_ci = hw_buf_private(dev, q, ci, sizeof ci);
        id<MTLBuffer> p_w = hw_buf_private(dev, q, w, sizeof w);
        id<MTLBuffer> p_sp = hw_buf_private(dev, q, sp, sizeof sp);
        id<MTLBuffer> p_z = hw_buf_private(dev, q, z2, sizeof z2);
        id<MTLBuffer> o1 = hw_buf_private(dev, q, NULL, 16u);
        id<MTLBuffer> o2 = hw_buf_private(dev, q, NULL, 16u);
        id<MTLBuffer> o3 = hw_buf_private(dev, q, NULL, 16u);
        CHECK(bm_gpu_neuro_stdp_f32(c_cpu, &td, (__bridge void *)p_rp, (__bridge void *)p_ci, (__bridge void *)p_w, NULL, NULL, (__bridge void *)p_sp, (__bridge void *)p_sp, (__bridge void *)p_z, (__bridge void *)p_z, (__bridge void *)o1, NULL, NULL, (__bridge void *)o2, (__bridge void *)o3, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_neuro_stdp_f32(c_het, &td, (__bridge void *)p_rp, (__bridge void *)p_ci, (__bridge void *)p_w, NULL, NULL, (__bridge void *)p_sp, (__bridge void *)p_sp, (__bridge void *)p_z, (__bridge void *)p_z, (__bridge void *)o1, NULL, NULL, (__bridge void *)o2, (__bridge void *)o3, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_neuro_stdp_f32(c_gpu, &td, (__bridge void *)p_rp, (__bridge void *)p_ci, (__bridge void *)p_w, NULL, NULL, (__bridge void *)p_sp, (__bridge void *)p_sp, (__bridge void *)p_z, (__bridge void *)p_z, (__bridge void *)o1, NULL, NULL, (__bridge void *)o2, (__bridge void *)o3, NULL, NULL) == BM_OK);
        CHECK(bm_gpu_neuro_stdp_f32(c_auto, &td, (__bridge void *)p_rp, (__bridge void *)p_ci, (__bridge void *)p_w, NULL, NULL, (__bridge void *)p_sp, (__bridge void *)p_sp, (__bridge void *)p_z, (__bridge void *)p_z, (__bridge void *)o1, NULL, NULL, (__bridge void *)o2, (__bridge void *)o3, NULL, NULL) == BM_OK);

        // Spike Match
        float rec[64], tpl[32];
        for (int i = 0; i < 64; i++) rec[i] = 1.0f;
        for (int i = 0; i < 32; i++) tpl[i] = 1.0f;
        bm_neuro_spike_match_desc md = {4u, 16u, 2u, 4u, 2u, 4u, 0.5f, BM_NEURO_MATCH_NORMALIZE};
        id<MTLBuffer> p_rec = hw_buf_private(dev, q, rec, sizeof rec);
        id<MTLBuffer> p_tpl = hw_buf_private(dev, q, tpl, sizeof tpl);
        id<MTLBuffer> o_sc = hw_buf_private(dev, q, NULL, 13u * 2u * 4u);
        id<MTLBuffer> o_cnt = hw_buf_private(dev, q, NULL, 4u);
        id<MTLBuffer> o_st = hw_buf_private(dev, q, NULL, 16u);
        id<MTLBuffer> o_sk = hw_buf_private(dev, q, NULL, 16u);
        id<MTLBuffer> o_sa = hw_buf_private(dev, q, NULL, 16u);
        CHECK(bm_gpu_neuro_spike_match_f32(c_cpu, &md, (__bridge void *)p_rec, (__bridge void *)p_tpl, (__bridge void *)o_sc, (__bridge void *)o_cnt, (__bridge void *)o_st, (__bridge void *)o_sk, (__bridge void *)o_sa, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_neuro_spike_match_f32(c_het, &md, (__bridge void *)p_rec, (__bridge void *)p_tpl, (__bridge void *)o_sc, (__bridge void *)o_cnt, (__bridge void *)o_st, (__bridge void *)o_sk, (__bridge void *)o_sa, NULL, NULL) == BM_ERR_ARG);
        bm_neuro_info sm_info;
        CHECK(bm_gpu_neuro_spike_match_f32(c_gpu, &md, (__bridge void *)p_rec, (__bridge void *)p_tpl, (__bridge void *)o_sc, (__bridge void *)o_cnt, (__bridge void *)o_st, (__bridge void *)o_sk, (__bridge void *)o_sa, NULL, &sm_info) == BM_OK);
        CHECK(bm_gpu_neuro_spike_match_f32(c_auto, &md, (__bridge void *)p_rec, (__bridge void *)p_tpl, (__bridge void *)o_sc, (__bridge void *)o_cnt, (__bridge void *)o_st, (__bridge void *)o_sk, (__bridge void *)o_sa, NULL, NULL) == BM_OK);

        // Source Loc
        float L[16], Cmat[16], Y[16];
        memset(Cmat, 0, sizeof Cmat);
        for (int i = 0; i < 4; i++) Cmat[i * 4 + i] = 1.0f;
        for (int i = 0; i < 16; i++) { L[i] = 0.25f * (float)(i + 1); Y[i] = 1.0f; }
        bm_neuro_source_loc_desc ld = {4u, 4u, 4u, BM_NEURO_SOURCE_SLORETA, 0.1f, 0u};
        id<MTLBuffer> p_L = hw_buf_private(dev, q, L, sizeof L);
        id<MTLBuffer> p_C = hw_buf_private(dev, q, Cmat, sizeof Cmat);
        id<MTLBuffer> p_Y = hw_buf_private(dev, q, Y, sizeof Y);
        id<MTLBuffer> o_J = hw_buf_private(dev, q, NULL, 64u);
        CHECK(bm_gpu_neuro_source_loc_f32(c_cpu, &ld, (__bridge void *)p_L, (__bridge void *)p_C, (__bridge void *)p_Y, (__bridge void *)o_J, NULL, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_neuro_source_loc_f32(c_het, &ld, (__bridge void *)p_L, (__bridge void *)p_C, (__bridge void *)p_Y, (__bridge void *)o_J, NULL, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_neuro_source_loc_f32(c_gpu, &ld, (__bridge void *)p_L, (__bridge void *)p_C, (__bridge void *)p_Y, (__bridge void *)o_J, NULL, NULL, NULL) == BM_OK);
        CHECK(bm_gpu_neuro_source_loc_f32(c_auto, &ld, (__bridge void *)p_L, (__bridge void *)p_C, (__bridge void *)p_Y, (__bridge void *)o_J, NULL, NULL, NULL) == BM_OK);

        // Connectome
        bm_neuro_connectome_desc cd = bm_neuro_connectome_desc_default(4u, 4u, 4u, BM_NEURO_CONN_KURAMOTO);
        id<MTLBuffer> o_s0 = hw_buf_private(dev, q, NULL, 64u);
        id<MTLBuffer> o_op = hw_buf_private(dev, q, NULL, 64u);
        CHECK(bm_gpu_neuro_connectome_f32(c_cpu, &cd, (__bridge void *)p_C, (__bridge void *)p_L, (__bridge void *)p_Y, NULL, NULL, (__bridge void *)o_s0, NULL, (__bridge void *)o_op, NULL, NULL, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_neuro_connectome_f32(c_het, &cd, (__bridge void *)p_C, (__bridge void *)p_L, (__bridge void *)p_Y, NULL, NULL, (__bridge void *)o_s0, NULL, (__bridge void *)o_op, NULL, NULL, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_neuro_connectome_f32(c_gpu, &cd, (__bridge void *)p_C, (__bridge void *)p_L, (__bridge void *)p_Y, NULL, NULL, (__bridge void *)o_s0, NULL, (__bridge void *)o_op, NULL, NULL, NULL, NULL) == BM_OK);
        CHECK(bm_gpu_neuro_connectome_f32(c_auto, &cd, (__bridge void *)p_C, (__bridge void *)p_L, (__bridge void *)p_Y, NULL, NULL, (__bridge void *)o_s0, NULL, (__bridge void *)o_op, NULL, NULL, NULL, NULL) == BM_OK);
    }

    bm_gpu_neuro_free(c_cpu);
    bm_gpu_neuro_free(c_het);
    bm_gpu_neuro_free(c_gpu);
    bm_gpu_neuro_free(c_auto);
}

// ---------------------------------------------------------------------------
// HW Test 3: Single-CB Composable _encode Chaining at off4 = 4u + Canaries
// ---------------------------------------------------------------------------

static void test_hw_composable_encode(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_neuro *c_gpu = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_neuro_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NEURO_GPU, &c_gpu, msg, sizeof msg) == BM_OK);
    const size_t off4 = 4u;
    const uint32_t sentinel = 0xDEADBEEFu;
    id<MTLBuffer> tiny_sent = hw_buf_shared(dev, &sentinel, 4u);

    // Prepare all 6 pillar payloads at off4 = 4u between 0xA5 guard canaries!
    // Pillar 1: SNN HH (N=32, E=32, T=8)
    uint32_t rp1[33], ci1[32], inh1[32], rf1[32];
    float wt1[32], ie1[32], vi1[32], mi1[32], hi1[32], ni1[32], z32[32];
    for (uint32_t i = 0u; i < 32u; i++) {
        rp1[i] = i; ci1[i] = (i + 1u) & 31u; inh1[i] = 0u; wt1[i] = 0.05f;
        ie1[i] = 15.0f; vi1[i] = -65.0f; z32[i] = 0.0f; rf1[i] = 0u;
        bm_neuro_hh_steady_state(-65.0f, &mi1[i], &hi1[i], &ni1[i]);
    }
    rp1[32] = 32u;
    bm_neuro_snn_desc d1 = bm_neuro_snn_desc_default(32u, 32u, 8u, BM_NEURO_SNN_HH);
    id<MTLBuffer> b1_rp = hw_buf_canary(dev, rp1, sizeof rp1, off4);
    id<MTLBuffer> b1_ci = hw_buf_canary(dev, ci1, sizeof ci1, off4);
    id<MTLBuffer> b1_wt = hw_buf_canary(dev, wt1, sizeof wt1, off4);
    id<MTLBuffer> b1_in = hw_buf_canary(dev, inh1, sizeof inh1, off4);
    id<MTLBuffer> b1_ie = hw_buf_canary(dev, ie1, sizeof ie1, off4);
    id<MTLBuffer> b1_vi = hw_buf_canary(dev, vi1, sizeof vi1, off4);
    id<MTLBuffer> b1_mi = hw_buf_canary(dev, mi1, sizeof mi1, off4);
    id<MTLBuffer> b1_hi = hw_buf_canary(dev, hi1, sizeof hi1, off4);
    id<MTLBuffer> b1_ni = hw_buf_canary(dev, ni1, sizeof ni1, off4);
    id<MTLBuffer> b1_ge = hw_buf_canary(dev, z32, sizeof z32, off4);
    id<MTLBuffer> b1_gi = hw_buf_canary(dev, z32, sizeof z32, off4);
    id<MTLBuffer> b1_rf = hw_buf_canary(dev, rf1, sizeof rf1, off4);
    id<MTLBuffer> o1_v = hw_buf_canary(dev, NULL, 32u * 4u, off4);
    id<MTLBuffer> o1_m = hw_buf_canary(dev, NULL, 32u * 4u, off4);
    id<MTLBuffer> o1_h = hw_buf_canary(dev, NULL, 32u * 4u, off4);
    id<MTLBuffer> o1_n = hw_buf_canary(dev, NULL, 32u * 4u, off4);
    id<MTLBuffer> o1_ge = hw_buf_canary(dev, NULL, 32u * 4u, off4);
    id<MTLBuffer> o1_gi = hw_buf_canary(dev, NULL, 32u * 4u, off4);
    id<MTLBuffer> o1_rf = hw_buf_canary(dev, NULL, 32u * 4u, off4);
    id<MTLBuffer> o1_sc = hw_buf_canary(dev, NULL, 32u * 4u, off4);
    id<MTLBuffer> o1_sb = hw_buf_canary(dev, NULL, 8u * 4u, off4);
    id<MTLBuffer> s1_buf = hw_buf_canary(dev, NULL, 16u, off4);

    // Pillar 2: Hines (B=8, C=16, T=8)
    int32_t par2[16]; par2[0] = -1;
    for (uint32_t i = 1u; i < 16u; i++) par2[i] = (int32_t)i - 1;
    float a2[128]; for (int i = 0; i < 128; i++) a2[i] = 1.0f;
    bm_neuro_hines_desc d2 = {8u, 16u, 8u, BM_NEURO_HINES_CN, 0.05f, 0u};
    id<MTLBuffer> b2_p = hw_buf_canary(dev, par2, sizeof par2, off4);
    id<MTLBuffer> b2_a = hw_buf_canary(dev, a2, sizeof a2, off4);
    id<MTLBuffer> o2_v = hw_buf_canary(dev, NULL, sizeof a2, off4);
    id<MTLBuffer> s2_buf = hw_buf_canary(dev, NULL, 16u, off4);

    // Pillar 3: STDP (N=32, E=32, T=8, chained directly from Pillar 1's o1_sb!)
    bm_neuro_stdp_desc d3 = {32u, 32u, 8u, 1.0f, 20.0f, 20.0f, 0.02f, 0.02f, 0.0f, 1.0f, 0.2f, 200.0f, 0.0f, 0u};
    id<MTLBuffer> o3_w = hw_buf_canary(dev, NULL, 32u * 4u, off4);
    id<MTLBuffer> o3_x = hw_buf_canary(dev, NULL, 32u * 4u, off4);
    id<MTLBuffer> o3_y = hw_buf_canary(dev, NULL, 32u * 4u, off4);
    id<MTLBuffer> s3_buf = hw_buf_canary(dev, NULL, 16u, off4);

    // Pillar 4: Spike Match (C=8, T=128, K=8, W=8)
    float rec4[8 * 128], tpl4[8 * 8 * 8];
    for (int i = 0; i < 8 * 128; i++) rec4[i] = 0.2f * sinf((float)i);
    for (int i = 0; i < 8 * 8 * 8; i++) tpl4[i] = 0.5f * cosf((float)i);
    bm_neuro_spike_match_desc d4 = {8u, 128u, 8u, 8u, 4u, 16u, 0.5f, BM_NEURO_MATCH_NORMALIZE};
    id<MTLBuffer> b4_r = hw_buf_canary(dev, rec4, sizeof rec4, off4);
    id<MTLBuffer> b4_t = hw_buf_canary(dev, tpl4, sizeof tpl4, off4);
    id<MTLBuffer> o4_sc = hw_buf_canary(dev, NULL, 121u * 8u * 4u, off4);
    id<MTLBuffer> o4_cnt = hw_buf_canary(dev, NULL, 4u, off4);
    id<MTLBuffer> o4_st = hw_buf_canary(dev, NULL, 16u * 4u, off4);
    id<MTLBuffer> o4_sk = hw_buf_canary(dev, NULL, 16u * 4u, off4);
    id<MTLBuffer> o4_sa = hw_buf_canary(dev, NULL, 16u * 4u, off4);
    id<MTLBuffer> s4_buf = hw_buf_canary(dev, NULL, 16u, off4);

    // Pillar 5: Source Loc (M=8, D=16, B=8)
    float L5[8 * 16], C5[8 * 8], Y5[8 * 8];
    memset(C5, 0, sizeof C5);
    for (int i = 0; i < 8; i++) C5[i * 8 + i] = 1.0f;
    for (int i = 0; i < 128; i++) L5[i] = 0.1f * (float)((i % 7) + 1);
    for (int i = 0; i < 64; i++) Y5[i] = 0.5f;
    bm_neuro_source_loc_desc d5 = {8u, 16u, 8u, BM_NEURO_SOURCE_SLORETA, 0.05f, 0u};
    id<MTLBuffer> b5_L = hw_buf_canary(dev, L5, sizeof L5, off4);
    id<MTLBuffer> b5_C = hw_buf_canary(dev, C5, sizeof C5, off4);
    id<MTLBuffer> b5_Y = hw_buf_canary(dev, Y5, sizeof Y5, off4);
    id<MTLBuffer> o5_J = hw_buf_canary(dev, NULL, 16u * 8u * 4u, off4);
    id<MTLBuffer> o5_n = hw_buf_canary(dev, NULL, 16u * 4u, off4);
    id<MTLBuffer> s5_buf = hw_buf_canary(dev, NULL, 16u, off4);

    // Pillar 6: Connectome Kuramoto (B=8, N=16, T=8)
    float W6[16 * 16], s06[8 * 16], s16[8 * 16];
    for (int i = 0; i < 256; i++) W6[i] = 0.5f;
    for (int i = 0; i < 128; i++) { s06[i] = 0.1f * (float)i; s16[i] = 1.0f; }
    bm_neuro_connectome_desc d6 = bm_neuro_connectome_desc_default(8u, 16u, 8u, BM_NEURO_CONN_KURAMOTO);
    id<MTLBuffer> b6_W = hw_buf_canary(dev, W6, sizeof W6, off4);
    id<MTLBuffer> b6_0 = hw_buf_canary(dev, s06, sizeof s06, off4);
    id<MTLBuffer> b6_1 = hw_buf_canary(dev, s16, sizeof s16, off4);
    id<MTLBuffer> o6_0 = hw_buf_canary(dev, NULL, sizeof s06, off4);
    id<MTLBuffer> o6_op = hw_buf_canary(dev, NULL, 8u * 8u * 4u, off4);
    id<MTLBuffer> s6_buf = hw_buf_canary(dev, NULL, 16u, off4);

    // Chain ALL 6 _encode calls + pre-encoder failed atomicity probe inside ONE command buffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    // Pre-encoder failure: invalid offset (off=2, not 4-byte aligned) must leave cb untouched!
    CHECK(bm_gpu_neuro_hines_f32_encode(
              c_gpu, (__bridge void *)cb, &d2, (__bridge void *)b2_p, 2u,
              (__bridge void *)b2_a, off4, (__bridge void *)b2_a, off4,
              (__bridge void *)b2_a, off4, (__bridge void *)b2_a, off4, NULL, 0u,
              NULL, 0u, NULL, 0u, (__bridge void *)b2_a, off4,
              (__bridge void *)o2_v, off4, NULL, 0u, NULL, 0u) == BM_ERR_ARG);

    CHECK(bm_gpu_neuro_snn_step_f32_encode(
              c_gpu, (__bridge void *)cb, &d1, (__bridge void *)b1_rp, off4,
              (__bridge void *)b1_ci, off4, (__bridge void *)b1_wt, off4,
              (__bridge void *)b1_in, off4, (__bridge void *)b1_ie, off4,
              (__bridge void *)b1_vi, off4, (__bridge void *)b1_mi, off4,
              (__bridge void *)b1_hi, off4, (__bridge void *)b1_ni, off4,
              (__bridge void *)tiny_sent, 0u, (__bridge void *)b1_ge, off4,
              (__bridge void *)b1_gi, off4, (__bridge void *)b1_rf, off4,
              (__bridge void *)o1_v, off4, (__bridge void *)o1_m, off4,
              (__bridge void *)o1_h, off4, (__bridge void *)o1_n, off4,
              (__bridge void *)tiny_sent, 0u, (__bridge void *)o1_ge, off4,
              (__bridge void *)o1_gi, off4, (__bridge void *)o1_rf, off4,
              (__bridge void *)o1_sc, off4, (__bridge void *)o1_sb, off4,
              (__bridge void *)s1_buf, off4) == BM_OK);
    CHECK(bm_gpu_neuro_hines_f32_encode(
              c_gpu, (__bridge void *)cb, &d2, (__bridge void *)b2_p, off4,
              (__bridge void *)b2_a, off4, (__bridge void *)b2_a, off4,
              (__bridge void *)b2_a, off4, (__bridge void *)b2_a, off4,
              NULL, 0u, (__bridge void *)tiny_sent, 0u, NULL, 0u,
              (__bridge void *)b2_a, off4, (__bridge void *)o2_v, off4,
              NULL, 0u, (__bridge void *)s2_buf, off4) == BM_OK);
    CHECK(bm_gpu_neuro_stdp_f32_encode(
              c_gpu, (__bridge void *)cb, &d3, (__bridge void *)b1_rp, off4,
              (__bridge void *)b1_ci, off4, (__bridge void *)b1_wt, off4,
              (__bridge void *)tiny_sent, 0u, (__bridge void *)tiny_sent, 0u,
              (__bridge void *)o1_sb, off4, (__bridge void *)o1_sb, off4,
              (__bridge void *)b1_ge, off4, (__bridge void *)b1_gi, off4,
              (__bridge void *)o3_w, off4, (__bridge void *)tiny_sent, 0u,
              (__bridge void *)tiny_sent, 0u, (__bridge void *)o3_x, off4,
              (__bridge void *)o3_y, off4, (__bridge void *)s3_buf, off4) == BM_OK);
    CHECK(bm_gpu_neuro_spike_match_f32_encode(
              c_gpu, (__bridge void *)cb, &d4, (__bridge void *)b4_r, off4,
              (__bridge void *)b4_t, off4, (__bridge void *)o4_sc, off4,
              (__bridge void *)o4_cnt, off4, (__bridge void *)o4_st, off4,
              (__bridge void *)o4_sk, off4, (__bridge void *)o4_sa, off4,
              (__bridge void *)s4_buf, off4) == BM_OK);
    CHECK(bm_gpu_neuro_source_loc_f32_encode(
              c_gpu, (__bridge void *)cb, &d5, (__bridge void *)b5_L, off4,
              (__bridge void *)b5_C, off4, (__bridge void *)b5_Y, off4,
              (__bridge void *)o5_J, off4, (__bridge void *)o5_n, off4,
              (__bridge void *)s5_buf, off4) == BM_OK);
    CHECK(bm_gpu_neuro_connectome_f32_encode(
              c_gpu, (__bridge void *)cb, &d6, (__bridge void *)b6_W, off4,
              (__bridge void *)b6_0, off4, (__bridge void *)b6_1, off4,
              (__bridge void *)tiny_sent, 0u, (__bridge void *)tiny_sent, 0u,
              (__bridge void *)o6_0, off4, (__bridge void *)tiny_sent, 0u,
              (__bridge void *)o6_op, off4, (__bridge void *)tiny_sent, 0u,
              NULL, 0u, (__bridge void *)s6_buf, off4) == BM_OK);

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check every canary & summary status == 0.0f & tiny sentinel untouched!
    CHECK(*(const uint32_t *)tiny_sent.contents == sentinel);
    hw_check_canaries(o1_v, 32u * 4u, off4);
    hw_check_canaries(o1_sb, 8u * 4u, off4);
    hw_check_canaries(o2_v, sizeof a2, off4);
    hw_check_canaries(o3_w, 32u * 4u, off4);
    hw_check_canaries(o4_sc, 121u * 8u * 4u, off4);
    hw_check_canaries(o5_J, 16u * 8u * 4u, off4);
    hw_check_canaries(o6_0, sizeof s06, off4);
    hw_check_canaries(o6_op, 64u * 4u, off4);

    id<MTLBuffer> sums[6] = {s1_buf, s2_buf, s3_buf, s4_buf, s5_buf, s6_buf};
    for (int k = 0; k < 6; k++) {
        hw_check_canaries(sums[k], 16u, off4);
        const float *sf = (const float *)((const uint8_t *)sums[k].contents + off4);
        CHECK(sf[3] == 0.0f);
        CHECK(isfinite(sf[0]) && isfinite(sf[1]));
    }

    // 10 concurrent in-flight CBs exercising per-slot MTLSharedEvent scratch pool!
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> outs[10];
    for (int k = 0; k < 10; k++) {
        outs[k] = hw_buf_shared(dev, NULL, sizeof a2);
        cbs[k] = [q commandBuffer];
        CHECK(bm_gpu_neuro_hines_f32_encode(
                  c_gpu, (__bridge void *)cbs[k], &d2, (__bridge void *)b2_p, off4,
                  (__bridge void *)b2_a, off4, (__bridge void *)b2_a, off4,
                  (__bridge void *)b2_a, off4, (__bridge void *)b2_a, off4,
                  NULL, 0u, NULL, 0u, NULL, 0u, (__bridge void *)b2_a, off4,
                  (__bridge void *)outs[k], 0u, NULL, 0u, NULL, 0u) == BM_OK);
        [cbs[k] commit];
    }
    const float *ref2 = (const float *)((const uint8_t *)o2_v.contents + off4);
    for (int k = 0; k < 10; k++) {
        [cbs[k] waitUntilCompleted];
        CHECK(cbs[k].status == MTLCommandBufferStatusCompleted);
        CHECK(max_abs_f32((const float *)outs[k].contents, ref2, 128u) < 1e-6);
    }

    bm_gpu_neuro_free(c_gpu);
}

// ---------------------------------------------------------------------------
// HW Test 4: Extreme HETERO Splits & 66-Call Steady info == NULL Recalibration
// ---------------------------------------------------------------------------

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_gpu_neuro *c_het = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_neuro_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NEURO_HETERO, &c_het, msg, sizeof msg) == BM_OK);

    // Invalid split overrides rejected.
    CHECK(bm_gpu_neuro_set_split(c_het, -0.1f) == BM_ERR_ARG);
    CHECK(bm_gpu_neuro_set_split(c_het, 1.0f) == BM_ERR_ARG);
    CHECK(bm_gpu_neuro_set_split(c_het, NAN) == BM_ERR_ARG);

    const float splits[4] = {0.01f, 0.50f, 0.99f, 0.0f};

    // 1. Hines: extreme splits + 66-call steady info == NULL recalibration.
    {
        const uint32_t B = 128u, C = 32u, T = 8u;
        int32_t par[32]; par[0] = -1;
        for (uint32_t i = 1u; i < C; i++) par[i] = (int32_t)((i - 1u) / 2u);
        float *arr = (float *)malloc((size_t)B * C * 4u);
        float *c_vo = (float *)malloc((size_t)B * C * 4u);
        for (size_t i = 0u; i < (size_t)B * C; i++) arr[i] = 1.0f + 0.01f * (float)(i & 15u);
        bm_neuro_hines_desc hd = {B, C, T, BM_NEURO_HINES_CN, 0.05f, 0u};
        CHECK(bm_cpu_neuro_hines_f32(&hd, par, arr, arr, arr, arr, NULL, NULL, NULL, arr, c_vo, NULL, NULL, NULL) == BM_OK);
        id<MTLBuffer> b_p = hw_buf_shared(dev, par, sizeof par);
        id<MTLBuffer> b_a = hw_buf_shared(dev, arr, (size_t)B * C * 4u);
        id<MTLBuffer> o_v = hw_buf_shared(dev, NULL, (size_t)B * C * 4u);
        for (int s = 0; s < 4; s++) {
            CHECK(bm_gpu_neuro_set_split(c_het, splits[s]) == BM_OK);
            CHECK(bm_gpu_neuro_hines_f32(c_het, &hd, (__bridge void *)b_p, (__bridge void *)b_a, (__bridge void *)b_a, (__bridge void *)b_a, (__bridge void *)b_a, NULL, NULL, NULL, (__bridge void *)b_a, (__bridge void *)o_v, NULL, NULL, NULL) == BM_OK);
            CHECK(rel_l2_f32((const float *)o_v.contents, c_vo, (size_t)B * C) < 1e-5);
        }
        // 66 consecutive steady info == NULL calls (hits call 32 alone-probe & call 64 recal!).
        CHECK(bm_gpu_neuro_set_split(c_het, 0.0f) == BM_OK);
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_neuro_hines_f32(c_het, &hd, (__bridge void *)b_p, (__bridge void *)b_a, (__bridge void *)b_a, (__bridge void *)b_a, (__bridge void *)b_a, NULL, NULL, NULL, (__bridge void *)b_a, (__bridge void *)o_v, NULL, NULL, NULL) == BM_OK);
        }
        CHECK(rel_l2_f32((const float *)o_v.contents, c_vo, (size_t)B * C) < 1e-5);
        free(arr); free(c_vo);
    }

    // 2. STDP, Spike Match, Source Loc, Connectome: 66-call steady info == NULL recalibration + splits!
    {
        // STDP (N=64, E=1024, T=8)
        uint32_t rp[65], ci[1024], sp[16];
        float wi[1024], z[64], c_wo[1024], c_xp[64], c_yp[64];
        for (uint32_t i = 0u; i < 64u; i++) {
            rp[i] = i * 16u; z[i] = 0.0f;
            for (uint32_t k = 0u; k < 16u; k++) { ci[i * 16u + k] = (i + k) & 63u; wi[i * 16u + k] = 0.5f; }
        }
        rp[64] = 1024u;
        for (int i = 0; i < 16; i++) sp[i] = 0x11111111u;
        bm_neuro_stdp_desc td = {64u, 1024u, 8u, 1.0f, 20.0f, 20.0f, 0.01f, 0.01f, 0.0f, 1.0f, 0.2f, 200.0f, 0.0f, 0u};
        CHECK(bm_cpu_neuro_stdp_f32(&td, rp, ci, wi, NULL, NULL, sp, sp, z, z, c_wo, NULL, NULL, c_xp, c_yp, NULL, NULL) == BM_OK);
        id<MTLBuffer> b_rp = hw_buf_shared(dev, rp, sizeof rp);
        id<MTLBuffer> b_ci = hw_buf_shared(dev, ci, sizeof ci);
        id<MTLBuffer> b_wi = hw_buf_shared(dev, wi, sizeof wi);
        id<MTLBuffer> b_sp = hw_buf_shared(dev, sp, sizeof sp);
        id<MTLBuffer> b_z = hw_buf_shared(dev, z, sizeof z);
        id<MTLBuffer> o_wo = hw_buf_shared(dev, NULL, sizeof wi);
        id<MTLBuffer> o_xp = hw_buf_shared(dev, NULL, sizeof z);
        id<MTLBuffer> o_yp = hw_buf_shared(dev, NULL, sizeof z);
        CHECK(bm_gpu_neuro_set_split(c_het, 0.5f) == BM_OK);
        CHECK(bm_gpu_neuro_stdp_f32(c_het, &td, (__bridge void *)b_rp, (__bridge void *)b_ci, (__bridge void *)b_wi, NULL, NULL, (__bridge void *)b_sp, (__bridge void *)b_sp, (__bridge void *)b_z, (__bridge void *)b_z, (__bridge void *)o_wo, NULL, NULL, (__bridge void *)o_xp, (__bridge void *)o_yp, NULL, NULL) == BM_OK);
        CHECK(bm_gpu_neuro_set_split(c_het, 0.0f) == BM_OK);
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_neuro_stdp_f32(c_het, &td, (__bridge void *)b_rp, (__bridge void *)b_ci, (__bridge void *)b_wi, NULL, NULL, (__bridge void *)b_sp, (__bridge void *)b_sp, (__bridge void *)b_z, (__bridge void *)b_z, (__bridge void *)o_wo, NULL, NULL, (__bridge void *)o_xp, (__bridge void *)o_yp, NULL, NULL) == BM_OK);
        }
        CHECK(max_abs_f32((const float *)o_wo.contents, c_wo, 1024u) < 1e-5);

        // Spike Match (C=8, T=256, K=32, W=8)
        float *rec = (float *)malloc(8u * 256u * 4u);
        float *tpl = (float *)malloc(32u * 8u * 8u * 4u);
        float *c_sc = (float *)malloc(249u * 32u * 4u);
        for (int i = 0; i < 8 * 256; i++) rec[i] = sinf((float)i);
        for (int i = 0; i < 32 * 64; i++) tpl[i] = cosf((float)i);
        bm_neuro_spike_match_desc md = {8u, 256u, 32u, 8u, 4u, 0u, 10.0f, BM_NEURO_MATCH_NORMALIZE};
        CHECK(bm_cpu_neuro_spike_match_f32(&md, rec, tpl, c_sc, NULL, NULL, NULL, NULL, NULL, NULL) == BM_OK);
        id<MTLBuffer> b_rec = hw_buf_shared(dev, rec, 8u * 256u * 4u);
        id<MTLBuffer> b_tpl = hw_buf_shared(dev, tpl, 32u * 64u * 4u);
        id<MTLBuffer> o_sc = hw_buf_shared(dev, NULL, 249u * 32u * 4u);
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_neuro_spike_match_f32(c_het, &md, (__bridge void *)b_rec, (__bridge void *)b_tpl, (__bridge void *)o_sc, NULL, NULL, NULL, NULL, NULL, NULL) == BM_OK);
        }
        CHECK(rel_l2_f32((const float *)o_sc.contents, c_sc, 249u * 32u) < 1e-5);
        free(rec); free(tpl); free(c_sc);

        // Source Loc (M=16, D=128, B=32)
        float *L = (float *)malloc(16u * 128u * 4u);
        float *Cm = (float *)calloc(16u * 16u, 4u);
        float *Y = (float *)malloc(16u * 32u * 4u);
        float *c_J = (float *)malloc(128u * 32u * 4u);
        for (int i = 0; i < 16; i++) Cm[i * 16 + i] = 1.0f;
        for (int i = 0; i < 16 * 128; i++) L[i] = 0.2f * sinf((float)i);
        for (int i = 0; i < 16 * 32; i++) Y[i] = cosf((float)i);
        bm_neuro_source_loc_desc ld = {16u, 128u, 32u, BM_NEURO_SOURCE_SLORETA, 0.05f, 0u};
        CHECK(bm_cpu_neuro_source_loc_f32(&ld, L, Cm, Y, c_J, NULL, NULL, NULL) == BM_OK);
        id<MTLBuffer> b_L = hw_buf_shared(dev, L, 16u * 128u * 4u);
        id<MTLBuffer> b_C = hw_buf_shared(dev, Cm, 16u * 16u * 4u);
        id<MTLBuffer> b_Y = hw_buf_shared(dev, Y, 16u * 32u * 4u);
        id<MTLBuffer> o_J = hw_buf_shared(dev, NULL, 128u * 32u * 4u);
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_neuro_source_loc_f32(c_het, &ld, (__bridge void *)b_L, (__bridge void *)b_C, (__bridge void *)b_Y, (__bridge void *)o_J, NULL, NULL, NULL) == BM_OK);
        }
        CHECK(rel_l2_f32((const float *)o_J.contents, c_J, 128u * 32u) < 1e-4);
        free(L); free(Cm); free(Y); free(c_J);

        // Connectome (B=32, N=32, T=8)
        float W[32 * 32], s0[32 * 32], s1[32 * 32], c_s0[32 * 32], c_op[32 * 8];
        for (int i = 0; i < 1024; i++) { W[i] = 0.5f; s0[i] = 0.1f * (float)(i & 31); s1[i] = 1.0f; }
        bm_neuro_connectome_desc cd = bm_neuro_connectome_desc_default(32u, 32u, 8u, BM_NEURO_CONN_KURAMOTO);
        CHECK(bm_cpu_neuro_connectome_f32(&cd, W, s0, s1, NULL, NULL, c_s0, NULL, c_op, NULL, NULL, NULL, NULL) == BM_OK);
        id<MTLBuffer> b_W = hw_buf_shared(dev, W, sizeof W);
        id<MTLBuffer> b_0 = hw_buf_shared(dev, s0, sizeof s0);
        id<MTLBuffer> b_1 = hw_buf_shared(dev, s1, sizeof s1);
        id<MTLBuffer> o_0 = hw_buf_shared(dev, NULL, sizeof s0);
        id<MTLBuffer> o_op = hw_buf_shared(dev, NULL, sizeof c_op);
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_neuro_connectome_f32(c_het, &cd, (__bridge void *)b_W, (__bridge void *)b_0, (__bridge void *)b_1, NULL, NULL, (__bridge void *)o_0, NULL, (__bridge void *)o_op, NULL, NULL, NULL, NULL) == BM_OK);
        }
        CHECK(rel_l2_f32((const float *)o_0.contents, c_s0, 1024u) < 1e-4);
    }

    bm_gpu_neuro_free(c_het);
}

// ---------------------------------------------------------------------------
// HW Test 5: 4-Caller Shared-Handle GPU + HETERO TSan Stress
// ---------------------------------------------------------------------------

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    bm_gpu_neuro *c_gpu;
    bm_gpu_neuro *c_het;
    uint32_t tid;
} hw_tsan_arg;

static void *hw_tsan_worker(void *arg)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)arg;
        bm_gpu_neuro *pair[2] = {a->c_gpu, a->c_het};
        int32_t par[32]; par[0] = -1;
        for (uint32_t i = 1u; i < 32u; i++) par[i] = (int32_t)i - 1;
        float h_arr[32 * 32];
        for (int i = 0; i < 1024; i++) h_arr[i] = 1.0f;
        bm_neuro_hines_desc hd = {32u, 32u, 8u, BM_NEURO_HINES_CN, 0.05f, 0u};
        id<MTLBuffer> b_p = hw_buf_shared(a->dev, par, sizeof par);
        id<MTLBuffer> b_a = hw_buf_shared(a->dev, h_arr, sizeof h_arr);
        id<MTLBuffer> o_v = hw_buf_shared(a->dev, NULL, sizeof h_arr);

        float W[16 * 16], s0[16 * 16], s1[16 * 16];
        for (int i = 0; i < 256; i++) { W[i] = 0.5f; s0[i] = 0.2f; s1[i] = 1.0f; }
        bm_neuro_connectome_desc cd = bm_neuro_connectome_desc_default(16u, 16u, 8u, BM_NEURO_CONN_KURAMOTO);
        id<MTLBuffer> b_W = hw_buf_shared(a->dev, W, sizeof W);
        id<MTLBuffer> b_0 = hw_buf_shared(a->dev, s0, sizeof s0);
        id<MTLBuffer> b_1 = hw_buf_shared(a->dev, s1, sizeof s1);
        id<MTLBuffer> o_0 = hw_buf_shared(a->dev, NULL, sizeof s0);
        id<MTLBuffer> o_op = hw_buf_shared(a->dev, NULL, 16u * 8u * 4u);

        for (int ci = 0; ci < 2; ci++) {
            CHECK(bm_gpu_neuro_hines_f32(pair[ci], &hd, (__bridge void *)b_p, (__bridge void *)b_a, (__bridge void *)b_a, (__bridge void *)b_a, (__bridge void *)b_a, NULL, NULL, NULL, (__bridge void *)b_a, (__bridge void *)o_v, NULL, NULL, NULL) == BM_OK);
            CHECK(bm_gpu_neuro_connectome_f32(pair[ci], &cd, (__bridge void *)b_W, (__bridge void *)b_0, (__bridge void *)b_1, NULL, NULL, (__bridge void *)o_0, NULL, (__bridge void *)o_op, NULL, NULL, NULL, NULL) == BM_OK);
        }
    }
    return NULL;
}

static void test_hw_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_neuro *c_gpu = NULL, *c_het = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_neuro_create((__bridge void *)dev, (__bridge void *)q, BM_NEURO_GPU, &c_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_neuro_create((__bridge void *)dev, (__bridge void *)q, BM_NEURO_HETERO, &c_het, msg, sizeof msg) == BM_OK);
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (hw_tsan_arg){dev, c_gpu, c_het, (uint32_t)i};
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) CHECK(pthread_join(th[i], NULL) == 0);
    bm_gpu_neuro_free(c_gpu);
    bm_gpu_neuro_free(c_het);
}

static void test_cpu_audit_hardening(void)
{
    // 1. SNN HH extreme-scale dt = c_m = 2e38f (direct dt / c_m avoids FTZ 1/c_m underflow).
    {
        bm_neuro_snn_desc sd = bm_neuro_snn_desc_default(8u, 0u, 1u, BM_NEURO_SNN_HH);
        sd.dt = 2e38f;
        sd.c_m = 2e38f;
        sd.tau_exc = 2e38f;
        sd.tau_inh = 2e38f;
        uint32_t rp[9] = {0};
        uint32_t rfi[8] = {0}, rfo[8] = {0}, sco[8] = {0};
        float ie[8] = {0}, vi[8], mi[8], hi[8], ni[8], gei[8] = {0}, gii[8] = {0};
        float vo[8], mo[8], ho[8], no[8], geo[8], gio[8];
        for (int i = 0; i < 8; i++) {
            vi[i] = -65.0f;
            bm_neuro_hh_steady_state(-65.0f, &mi[i], &hi[i], &ni[i]);
        }
        CHECK(bm_cpu_neuro_snn_step_f32(&sd, rp, NULL, NULL, NULL, ie, vi, mi, hi, ni,
                                        NULL, gei, gii, rfi, vo, mo, ho, no, NULL,
                                        geo, gio, rfo, sco, NULL, NULL, NULL) == BM_OK);
        for (int i = 0; i < 8; i++) CHECK(isfinite(vo[i]));
    }

    // 2. Hines extreme-scale c_m = dt = 2e38f (direct c_m / (theta * dt) = 1.0f).
    {
        bm_neuro_hines_desc hd = {4u, 8u, 2u, BM_NEURO_HINES_BE, 2e38f, 0u};
        int32_t par[8] = {-1, 0, 1, 2, 3, 4, 5, 6};
        float gax[32], cm[32], gl[32], el[32], v0[32], vo[32];
        for (int i = 0; i < 32; i++) {
            gax[i] = 0.5f; cm[i] = 2e38f; gl[i] = 0.1f; el[i] = -65.0f; v0[i] = -60.0f;
        }
        CHECK(bm_cpu_neuro_hines_f32(&hd, par, gax, cm, gl, el, NULL, NULL, NULL,
                                     v0, vo, NULL, NULL, NULL) == BM_OK);
        for (int i = 0; i < 32; i++) CHECK(isfinite(vo[i]) && fabsf(vo[i] + 60.0f) < 5.0f);
    }

    // 3. Wilson-Cowan extreme sigmoid drive (sig_a * (x - th) -> +Inf saturates to 1.0f).
    {
        bm_neuro_connectome_desc cd = bm_neuro_connectome_desc_default(2u, 4u, 2u, BM_NEURO_CONN_WILSON_COWAN);
        cd.sig_a = 1e20f;
        float W[16], e0[8], i0[8], ee[8], eo[8], io[8], ord[4];
        for (int i = 0; i < 16; i++) W[i] = 0.1f;
        for (int i = 0; i < 8; i++) { e0[i] = 0.2f; i0[i] = 0.1f; ee[i] = 1e20f; }
        CHECK(bm_cpu_neuro_connectome_f32(&cd, W, e0, i0, ee, NULL, eo, io, ord,
                                          NULL, NULL, NULL, NULL) == BM_OK);
        for (int i = 0; i < 8; i++) CHECK(isfinite(eo[i]) && isfinite(io[i]));
    }

    // 4. Source localization extreme-scale C = 2.5e38f * I (dSPM overflow guard) and LCMV mx > 1e38f.
    {
        float L[4 * 8], C[16], Y[16], J[32], nrm[8];
        memset(C, 0, sizeof C);
        for (int i = 0; i < 4; i++) C[i * 4 + i] = 2.5e38f;
        for (int i = 0; i < 32; i++) L[i] = 0.25f * (float)((i % 5) + 1);
        for (int i = 0; i < 16; i++) Y[i] = 0.5f;
        bm_neuro_source_loc_desc ld = {4u, 8u, 4u, BM_NEURO_SOURCE_DSPM, 1e-37f, 0u};
        CHECK(bm_cpu_neuro_source_loc_f32(&ld, L, C, Y, J, nrm, NULL, NULL) == BM_OK);
        for (int i = 0; i < 32; i++) CHECK(isfinite(J[i]));

        memset(C, 0, sizeof C);
        for (int i = 0; i < 4; i++) C[i * 4 + i] = 1.0f;
        for (int i = 0; i < 32; i++) L[i] = 2e38f;
        bm_neuro_source_loc_desc ld_lc = {4u, 8u, 4u, BM_NEURO_SOURCE_LCMV, 1e-6f, 0u};
        CHECK(bm_cpu_neuro_source_loc_f32(&ld_lc, L, C, Y, J, nrm, NULL, NULL) == BM_ERR_NONFINITE);
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_neuro *c_gpu = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_neuro_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NEURO_GPU, &c_gpu, msg, sizeof msg) == BM_OK);
    const size_t off4 = 4u;

    // 1. off4 = 4u composable _encode hitting float4 paths: spike_match (K=64, span>=64) & source_loc (M=D=B=64).
    {
        const uint32_t C = 16u, T = 160u, K = 64u, W = 16u, t_out = T - W + 1u;
        float *rec = (float *)malloc((size_t)C * T * 4u);
        float *tpl = (float *)malloc((size_t)K * C * W * 4u);
        float *c_sc = (float *)malloc((size_t)t_out * K * 4u);
        for (size_t i = 0u; i < (size_t)C * T; i++) rec[i] = 0.2f * sinf((float)i * 0.13f);
        for (size_t i = 0u; i < (size_t)K * C * W; i++) tpl[i] = 0.3f * cosf((float)i * 0.07f);
        bm_neuro_spike_match_desc sd = {C, T, K, W, 8u, 32u, 1.0f, BM_NEURO_MATCH_NORMALIZE};
        CHECK(bm_cpu_neuro_spike_match_f32(&sd, rec, tpl, c_sc, NULL, NULL, NULL, NULL, NULL, NULL) == BM_OK);

        const uint32_t M = 64u, D = 64u, B = 64u;
        float *L = (float *)malloc((size_t)M * D * 4u);
        float *Cm = (float *)calloc((size_t)M * M, 4u);
        float *Y = (float *)malloc((size_t)M * B * 4u);
        float *c_J = (float *)malloc((size_t)D * B * 4u);
        for (uint32_t i = 0u; i < M; i++) Cm[(size_t)i * M + i] = 1.5f;
        for (size_t i = 0u; i < (size_t)M * D; i++) L[i] = 0.15f * sinf((float)i * 0.11f);
        for (size_t i = 0u; i < (size_t)M * B; i++) Y[i] = 0.5f * cosf((float)i * 0.17f);
        bm_neuro_source_loc_desc ld = {M, D, B, BM_NEURO_SOURCE_SLORETA, 0.05f, 0u};
        CHECK(bm_cpu_neuro_source_loc_f32(&ld, L, Cm, Y, c_J, NULL, NULL, NULL) == BM_OK);

        id<MTLBuffer> b_rec = hw_buf_canary(dev, rec, (size_t)C * T * 4u, off4);
        id<MTLBuffer> b_tpl = hw_buf_canary(dev, tpl, (size_t)K * C * W * 4u, off4);
        id<MTLBuffer> o_sc  = hw_buf_canary(dev, NULL, (size_t)t_out * K * 4u, off4);
        id<MTLBuffer> b_L   = hw_buf_canary(dev, L, (size_t)M * D * 4u, off4);
        id<MTLBuffer> b_C   = hw_buf_canary(dev, Cm, (size_t)M * M * 4u, off4);
        id<MTLBuffer> b_Y   = hw_buf_canary(dev, Y, (size_t)M * B * 4u, off4);
        id<MTLBuffer> o_J   = hw_buf_canary(dev, NULL, (size_t)D * B * 4u, off4);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_neuro_spike_match_f32_encode(
                  c_gpu, (__bridge void *)cb, &sd, (__bridge void *)b_rec, off4,
                  (__bridge void *)b_tpl, off4, (__bridge void *)o_sc, off4,
                  NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u) == BM_OK);
        CHECK(bm_gpu_neuro_source_loc_f32_encode(
                  c_gpu, (__bridge void *)cb, &ld, (__bridge void *)b_L, off4,
                  (__bridge void *)b_C, off4, (__bridge void *)b_Y, off4,
                  (__bridge void *)o_J, off4, NULL, 0u, NULL, 0u) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
        hw_check_canaries(o_sc, (size_t)t_out * K * 4u, off4);
        hw_check_canaries(o_J, (size_t)D * B * 4u, off4);
        CHECK(rel_l2_f32((const float *)((const uint8_t *)o_sc.contents + off4), c_sc, (size_t)t_out * K) < 1e-4);
        CHECK(rel_l2_f32((const float *)((const uint8_t *)o_J.contents + off4), c_J, (size_t)D * B) < 1e-4);
        free(rec); free(tpl); free(c_sc);
        free(L); free(Cm); free(Y); free(c_J);
    }

    // 2. Extreme-scale GPU == CPU parity: source_loc dSPM C=2.5e38, LCMV FTZ mx>1e38, WC extreme drive, Hines/SNN dt=c_m=2e38.
    {
        float L[4 * 8], C[16], Y[16], c_J[32], c_nrm[8];
        memset(C, 0, sizeof C);
        for (int i = 0; i < 4; i++) C[i * 4 + i] = 2.5e38f;
        for (int i = 0; i < 32; i++) L[i] = 0.25f * (float)((i % 5) + 1);
        for (int i = 0; i < 16; i++) Y[i] = 0.5f;
        bm_neuro_source_loc_desc ld = {4u, 8u, 4u, BM_NEURO_SOURCE_DSPM, 1e-37f, 0u};
        CHECK(bm_cpu_neuro_source_loc_f32(&ld, L, C, Y, c_J, c_nrm, NULL, NULL) == BM_OK);
        id<MTLBuffer> b_L = hw_buf_shared(dev, L, sizeof L);
        id<MTLBuffer> b_C = hw_buf_shared(dev, C, sizeof C);
        id<MTLBuffer> b_Y = hw_buf_shared(dev, Y, sizeof Y);
        id<MTLBuffer> o_J = hw_buf_shared(dev, NULL, sizeof c_J);
        id<MTLBuffer> o_n = hw_buf_shared(dev, NULL, sizeof c_nrm);
        CHECK(bm_gpu_neuro_source_loc_f32(c_gpu, &ld, (__bridge void *)b_L, (__bridge void *)b_C,
                                          (__bridge void *)b_Y, (__bridge void *)o_J,
                                          (__bridge void *)o_n, NULL, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)o_J.contents, c_J, 32u) < 1e-3);

        memset(C, 0, sizeof C);
        for (int i = 0; i < 4; i++) C[i * 4 + i] = 1.0f;
        for (int i = 0; i < 32; i++) L[i] = 2e38f;
        memcpy(b_C.contents, C, sizeof C);
        memcpy(b_L.contents, L, sizeof L);
        bm_neuro_source_loc_desc ld_lc = {4u, 8u, 4u, BM_NEURO_SOURCE_LCMV, 1e-6f, 0u};
        CHECK(bm_gpu_neuro_source_loc_f32(c_gpu, &ld_lc, (__bridge void *)b_L, (__bridge void *)b_C,
                                          (__bridge void *)b_Y, (__bridge void *)o_J,
                                          (__bridge void *)o_n, NULL, NULL) == BM_ERR_NONFINITE);

        bm_neuro_connectome_desc cd = bm_neuro_connectome_desc_default(2u, 4u, 2u, BM_NEURO_CONN_WILSON_COWAN);
        cd.sig_a = 1e20f;
        float W[16], e0[8], i0[8], ee[8], c_eo[8], c_io[8], c_ord[4];
        for (int i = 0; i < 16; i++) W[i] = 0.1f;
        for (int i = 0; i < 8; i++) { e0[i] = 0.2f; i0[i] = 0.1f; ee[i] = 1e20f; }
        CHECK(bm_cpu_neuro_connectome_f32(&cd, W, e0, i0, ee, NULL, c_eo, c_io, c_ord, NULL, NULL, NULL, NULL) == BM_OK);
        id<MTLBuffer> b_W = hw_buf_shared(dev, W, sizeof W);
        id<MTLBuffer> b_e0 = hw_buf_shared(dev, e0, sizeof e0);
        id<MTLBuffer> b_i0 = hw_buf_shared(dev, i0, sizeof i0);
        id<MTLBuffer> b_ee = hw_buf_shared(dev, ee, sizeof ee);
        id<MTLBuffer> o_eo = hw_buf_shared(dev, NULL, sizeof c_eo);
        id<MTLBuffer> o_io = hw_buf_shared(dev, NULL, sizeof c_io);
        id<MTLBuffer> o_or = hw_buf_shared(dev, NULL, sizeof c_ord);
        CHECK(bm_gpu_neuro_connectome_f32(c_gpu, &cd, (__bridge void *)b_W, (__bridge void *)b_e0,
                                          (__bridge void *)b_i0, (__bridge void *)b_ee, NULL,
                                          (__bridge void *)o_eo, (__bridge void *)o_io,
                                          (__bridge void *)o_or, NULL, NULL, NULL, NULL) == BM_OK);
        CHECK(max_abs_f32((const float *)o_eo.contents, c_eo, 8u) < 1e-4);

        bm_neuro_hines_desc hd = {4u, 8u, 2u, BM_NEURO_HINES_BE, 2e38f, 0u};
        int32_t par[8] = {-1, 0, 1, 2, 3, 4, 5, 6};
        float gax[32], cm[32], gl[32], el[32], v0[32], c_vo[32];
        for (int i = 0; i < 32; i++) {
            gax[i] = 0.5f; cm[i] = 2e38f; gl[i] = 0.1f; el[i] = -65.0f; v0[i] = -60.0f;
        }
        CHECK(bm_cpu_neuro_hines_f32(&hd, par, gax, cm, gl, el, NULL, NULL, NULL, v0, c_vo, NULL, NULL, NULL) == BM_OK);
        id<MTLBuffer> b_p = hw_buf_shared(dev, par, sizeof par);
        id<MTLBuffer> b_ga = hw_buf_shared(dev, gax, sizeof gax);
        id<MTLBuffer> b_cm = hw_buf_shared(dev, cm, sizeof cm);
        id<MTLBuffer> b_gl = hw_buf_shared(dev, gl, sizeof gl);
        id<MTLBuffer> b_el = hw_buf_shared(dev, el, sizeof el);
        id<MTLBuffer> b_v0 = hw_buf_shared(dev, v0, sizeof v0);
        id<MTLBuffer> o_vo = hw_buf_shared(dev, NULL, sizeof c_vo);
        CHECK(bm_gpu_neuro_hines_f32(c_gpu, &hd, (__bridge void *)b_p, (__bridge void *)b_ga,
                                     (__bridge void *)b_cm, (__bridge void *)b_gl,
                                     (__bridge void *)b_el, NULL, NULL, NULL,
                                     (__bridge void *)b_v0, (__bridge void *)o_vo,
                                     NULL, NULL, NULL) == BM_OK);
        CHECK(max_abs_f32((const float *)o_vo.contents, c_vo, 32u) < 1e-4);
    }

    bm_gpu_neuro_free(c_gpu);
}

static void run_hw_tests(void)
{
    id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
    CHECK(dev != nil);
    if (!dev) return;
    id<MTLCommandQueue> q = [dev newCommandQueue];
    CHECK(q != nil);
    if (!q) return;

    test_hw_all_modes_parity(dev, q);
    test_hw_private_matrix(dev, q);
    test_hw_composable_encode(dev, q);
    test_hw_hetero_splits_and_recal(dev, q);
    test_hw_audit_hardening(dev, q);
    test_hw_tsan(dev, q);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            run_hw_tests();
        } else {
            test_validation_and_priority();
            test_snn_cpu();
            test_hines_cpu();
            test_stdp_cpu();
            test_spike_match_cpu();
            test_source_loc_cpu();
            test_connectome_cpu();
            test_cpu_audit_hardening();
            test_cpu_tsan();
        }
    }
    int fails = atomic_load(&g_failures);
    if (fails != 0) {
        fprintf(stderr, "test_neuro: %d failure(s)\n", fails);
        return EXIT_FAILURE;
    }
    printf("test_neuro%s: all checks passed\n",
           (argc > 1 && strcmp(argv[1], "hw") == 0) ? " hw" : "");
    return EXIT_SUCCESS;
}
