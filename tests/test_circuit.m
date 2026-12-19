// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <complex.h>
#include <float.h>
#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/circuit.h>
#include <baremetal/status.h>

#define TEST_PI 3.14159265358979323846264338327950288
#define TEST_TWO_PI (2.0 * TEST_PI)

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

static void *xmalloc(size_t bytes)
{
    void *p = malloc(bytes > 0u ? bytes : 1u);
    if (p == NULL) {
        fprintf(stderr, "out of memory (%zu bytes)\n", bytes);
        exit(2);
    }
    return p;
}

static double rel_l2_ff(const float *a, const float *b, size_t n)
{
    double e = 0.0, r = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)a[i] - (double)b[i];
        if (!isfinite(d)) return INFINITY;
        e += d * d;
        r += (double)b[i] * (double)b[i];
    }
    return r > 0.0 ? sqrt(e / r) : sqrt(e);
}

static double rel_l2_fd(const float *a, const double *b, size_t n)
{
    double e = 0.0, r = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = (double)a[i] - b[i];
        if (!isfinite(d)) return INFINITY;
        e += d * d;
        r += b[i] * b[i];
    }
    return r > 0.0 ? sqrt(e / r) : sqrt(e);
}

// ---------------------------------------------------------------------------
// Pure-Double Reference Compact Models & MNA Solvers
// ---------------------------------------------------------------------------

static void ref_diode_exp(double v, double isat, double nvt, double vmax,
                          double *i_out, double *g_out)
{
    const double xlim = fmin(vmax / nvt, 60.0);
    const double x = v / nvt;
    if (x <= -60.0) {
        *i_out = -isat;
        *g_out = 0.0;
    } else if (x <= xlim) {
        const double ex = exp(x);
        *i_out = isat * expm1(x);
        *g_out = (isat / nvt) * ex;
    } else {
        const double ex = exp(xlim);
        *i_out = isat * (ex * (1.0 + (x - xlim)) - 1.0);
        *g_out = (isat / nvt) * ex;
    }
}

static double ref_diode_cap(double vd, double cj0, double vj, double mj)
{
    if (cj0 <= 0.0) return 0.0;
    const double u = vd / vj;
    if (u <= 0.5) return cj0 * pow(1.0 - u, -mj);
    const double f1 = pow(0.5, -(1.0 + mj));
    return cj0 * f1 * (0.5 * (1.0 - mj) + mj * u);
}

static double ref_pnjlim(double vnew, double vold, double nvt, double vcrit)
{
    if (vnew > vcrit && fabs(vnew - vold) > 2.0 * nvt) {
        if (vold > 0.0) {
            const double arg = 1.0 + (vnew - vold) / nvt;
            if (arg > 0.0) return vold + nvt * log(arg);
            return vcrit;
        }
        return nvt * log(fmax(vnew / nvt, 1.0e-30));
    }
    return vnew;
}

static void ref_eval_device(uint32_t type, const double v[4], const double p[8],
                            int use_pnjlim, double out[8])
{
    memset(out, 0, sizeof(double) * 8u);
    if (type == BM_CIRCUIT_DEV_DIODE) {
        const double isat = p[0], nvt = p[1], gmin = p[2], vmax = p[3];
        const double cj0 = p[4], vj = p[5], mj = p[6], tau_t = p[7];
        double vd = v[0];
        if (use_pnjlim) {
            const double arg = nvt / (sqrt(2.0) * isat);
            const double vcrit = nvt * log(arg > 1.0 ? arg : 1.0);
            vd = ref_pnjlim(vd, v[1], nvt, vcrit);
        }
        double id_e, gd_e;
        ref_diode_exp(vd, isat, nvt, vmax, &id_e, &gd_e);
        out[0] = id_e + gmin * vd;
        out[1] = gd_e + gmin;
        out[2] = ref_diode_cap(vd, cj0, vj, mj) + tau_t * out[1];
        out[3] = vd;
    } else if (type == BM_CIRCUIT_DEV_NMOS || type == BM_CIRCUIT_DEV_PMOS) {
        const double kp = p[0], vth0 = p[1], lam = p[2], gam = p[3];
        const double phi2 = p[4], u = p[5], cox = p[6], gmin = p[7];
        const double s = (type == BM_CIRCUIT_DEV_NMOS) ? 1.0 : -1.0;
        const double vgs = s * (v[0] - v[2]);
        const double vds = s * (v[1] - v[2]);
        const double vbs = s * (v[3] - v[2]);
        const double cb = 0.1 * phi2;
        const double ub = phi2 - vbs;
        const double rb = hypot(ub, cb);
        const double sb = 0.5 * (ub + rb);
        const double dsb = 0.5 * (1.0 + ub / rb);
        const double sb0 = 0.5 * (phi2 + hypot(phi2, cb));
        const double vth = vth0 + gam * (sqrt(sb) - sqrt(sb0));
        const double dvth = -gam * dsb / (2.0 * sqrt(sb));
        const double xf = (vgs - vth) / (2.0 * u);
        const double xr = (vgs - vds - vth) / (2.0 * u);
        const double qf = (xf > 30.0) ? xf : log1p(exp(xf));
        const double qr = (xr > 30.0) ? xr : log1p(exp(xr));
        const double sigf = 1.0 / (1.0 + exp(-xf));
        const double sigr = 1.0 / (1.0 + exp(-xr));
        const double rc = hypot(vds, 0.01);
        const double clm = 1.0 + lam * (rc - 0.01);
        const double dclm = lam * (vds / rc);
        const double ispec = 2.0 * kp * u * u;
        const double scg = kp * u;
        const double id_diff = qf * qf - qr * qr;
        out[0] = s * (ispec * id_diff * clm + gmin * vds);
        out[1] = scg * (2.0 * qf * sigf - 2.0 * qr * sigr) * clm;
        out[2] = scg * (2.0 * qr * sigr) * clm + ispec * id_diff * dclm + gmin;
        out[3] = -out[1] * dvth;
        const double u2 = 2.0 * u, a = u2 * qf, b = u2 * qr, ab = a + b;
        const double w_ch = (ab * ab) / (ab * ab + u2 * u2);
        const double ra = (ab > 1e-30) ? (a / ab) : 0.5;
        const double rb_m = (ab > 1e-30) ? (b / ab) : 0.5;
        out[4] = w_ch * (2.0 / 3.0) * cox * (1.0 - rb_m * rb_m);
        out[5] = w_ch * (2.0 / 3.0) * cox * (1.0 - ra * ra);
        out[6] = (1.0 - w_ch) * cox;
        out[7] = vth;
    } else {
        const double isat = p[0], bf = p[1], br = p[2], nvt = p[3];
        const double vaf = p[4], vmax = p[5], gmin = p[6], cje = p[7];
        const double s = (type == BM_CIRCUIT_DEV_NPN) ? 1.0 : -1.0;
        const double vbe = s * (v[1] - v[2]);
        const double vbc = s * (v[1] - v[0]);
        const double vce = vbe - vbc;
        double ifw, gfw, irev, grev;
        ref_diode_exp(vbe, isat, nvt, vmax, &ifw, &gfw);
        ref_diode_exp(vbc, isat, nvt, vmax, &irev, &grev);
        double E = 1.0, dE = 0.0;
        if (vaf > 0.0) {
            const double t = (1.0 + vce / vaf) - 0.25;
            const double r = hypot(t, 0.1);
            E = 0.25 + 0.5 * (t + r);
            dE = 0.5 * (1.0 + t / r) / vaf;
        }
        out[0] = s * ((ifw - irev) * E - irev / br - gmin * vbc);
        out[1] = s * (ifw / bf + irev / br + gmin * (vbe + vbc));
        out[2] = gfw / bf + grev / br + 2.0 * gmin;
        out[3] = (gfw - grev) * E - grev / br - gmin;
        out[4] = grev * E + (ifw - irev) * dE + grev / br + gmin;
        out[5] = grev / br + gmin;
        out[6] = -(out[0] + out[1]);
        out[7] = (cje > 0.0) ? ref_diode_cap(vbe, cje, 0.7, 1.0 / 3.0) : 0.0;
    }
}

static double ref_dc_kcl_inf(const float *G, const float *Isrc,
                             const bm_circuit_nl_topo *topo, const float *nlp,
                             uint32_t n_mna, uint32_t n_nl, const float *v)
{
    double f[BM_CIRCUIT_MAX_MNA];
    for (uint32_t i = 0u; i < n_mna; i++) {
        double s = -(double)Isrc[i];
        for (uint32_t j = 0u; j < n_mna; j++) {
            s += (double)G[i * n_mna + j] * (double)v[j];
        }
        f[i] = s;
    }
    for (uint32_t d = 0u; d < n_nl; d++) {
        const bm_circuit_nl_topo t = topo[d];
        double pd[8], vd[4] = {0}, out[8];
        for (int k = 0; k < 8; k++) pd[k] = (double)nlp[d * 8u + k];
        if (t.type == BM_CIRCUIT_DEV_DIODE) {
            vd[0] = (t.n0 >= 0 ? (double)v[t.n0] : 0.0) -
                    (t.n1 >= 0 ? (double)v[t.n1] : 0.0);
            ref_eval_device(t.type, vd, pd, 0, out);
            if (t.n0 >= 0) f[t.n0] += out[0];
            if (t.n1 >= 0) f[t.n1] -= out[0];
        } else if (t.type == BM_CIRCUIT_DEV_NMOS ||
                   t.type == BM_CIRCUIT_DEV_PMOS) {
            vd[0] = t.n0 >= 0 ? (double)v[t.n0] : 0.0;
            vd[1] = t.n1 >= 0 ? (double)v[t.n1] : 0.0;
            vd[2] = t.n2 >= 0 ? (double)v[t.n2] : 0.0;
            vd[3] = t.n3 >= 0 ? (double)v[t.n3] : 0.0;
            ref_eval_device(t.type, vd, pd, 0, out);
            if (t.n1 >= 0) f[t.n1] += out[0];
            if (t.n2 >= 0) f[t.n2] -= out[0];
        } else {
            vd[0] = t.n0 >= 0 ? (double)v[t.n0] : 0.0;
            vd[1] = t.n1 >= 0 ? (double)v[t.n1] : 0.0;
            vd[2] = t.n2 >= 0 ? (double)v[t.n2] : 0.0;
            ref_eval_device(t.type, vd, pd, 0, out);
            if (t.n0 >= 0) f[t.n0] += out[0];
            if (t.n1 >= 0) f[t.n1] += out[1];
            if (t.n2 >= 0) f[t.n2] += out[6];
        }
    }
    double mx = 0.0;
    for (uint32_t i = 0u; i < n_mna; i++) {
        const double a = fabs(f[i]);
        if (a > mx) mx = a;
    }
    return mx;
}

static void ref_lu_complex(const float *G, const float *C, double omega,
                           const float *irhs, double complex *x, uint32_t n)
{
    double complex A[BM_CIRCUIT_MAX_MNA * BM_CIRCUIT_MAX_MNA];
    double complex b[BM_CIRCUIT_MAX_MNA];
    for (uint32_t i = 0u; i < n * n; i++) {
        A[i] = (double)G[i] + I * omega * (double)C[i];
    }
    for (uint32_t i = 0u; i < n; i++) {
        b[i] = (double)irhs[2u * i] + I * (double)irhs[2u * i + 1u];
    }
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t pv = k;
        double mx = -1.0;
        for (uint32_t i = k; i < n; i++) {
            const double a = cabs(A[i * n + k]);
            if (a > mx) {
                mx = a;
                pv = i;
            }
        }
        if (pv != k) {
            for (uint32_t j = 0u; j < n; j++) {
                double complex t = A[k * n + j];
                A[k * n + j] = A[pv * n + j];
                A[pv * n + j] = t;
            }
            double complex tb = b[k];
            b[k] = b[pv];
            b[pv] = tb;
        }
        for (uint32_t i = k + 1u; i < n; i++) {
            const double complex m = A[i * n + k] / A[k * n + k];
            for (uint32_t j = k + 1u; j < n; j++) {
                A[i * n + j] -= m * A[k * n + j];
            }
            b[i] -= m * b[k];
        }
    }
    for (int i = (int)n - 1; i >= 0; i--) {
        double complex s = b[i];
        for (uint32_t j = (uint32_t)i + 1u; j < n; j++) {
            s -= A[(uint32_t)i * n + j] * x[j];
        }
        x[i] = s / A[(uint32_t)i * n + (uint32_t)i];
    }
}

// Helper: build a well-conditioned nonlinear PVT CMOS+diode circuit batch.
static void build_pvt_batch(uint32_t n_ckt, uint32_t n_mna, uint32_t n_nl,
                            uint64_t seed, float *g_lin, float *c_mat,
                            float *i_src, bm_circuit_nl_topo *topo_shared,
                            float *nl_params)
{
    uint64_t rng = seed;
    for (uint32_t d = 0u; d < n_nl; d++) {
        bm_circuit_nl_topo t;
        const uint32_t node_a = 1u + (d % (n_mna - 1u));
        const uint32_t node_b = 1u + ((d + 1u) % (n_mna - 1u));
        const uint32_t node_g = 1u + ((d + 2u) % (n_mna - 1u));
        if (d % 3u == 0u) {
            t.type = BM_CIRCUIT_DEV_DIODE;
            t.n0 = (int32_t)node_a;
            t.n1 = (int32_t)node_b;
            t.n2 = -1;
            t.n3 = -1;
        } else if (d % 3u == 1u) {
            t.type = BM_CIRCUIT_DEV_NMOS;
            t.n0 = (int32_t)node_g;
            t.n1 = (int32_t)node_a;
            t.n2 = -1;
            t.n3 = -1;
        } else {
            t.type = BM_CIRCUIT_DEV_PMOS;
            t.n0 = (int32_t)node_g;
            t.n1 = (int32_t)node_a;
            t.n2 = 0; // VDD node 0
            t.n3 = 0;
        }
        topo_shared[d] = t;
    }

    for (uint32_t c = 0u; c < n_ckt; c++) {
        float *G = g_lin + (size_t)c * n_mna * n_mna;
        float *C = (c_mat != NULL) ? (c_mat + (size_t)c * n_mna * n_mna) : NULL;
        float *I0 = i_src + (size_t)c * n_mna;
        memset(G, 0, sizeof(float) * n_mna * n_mna);
        if (C != NULL) memset(C, 0, sizeof(float) * n_mna * n_mna);
        memset(I0, 0, sizeof(float) * n_mna);

        const float vdd = 1.6f + 0.4f * (float)rng_u01(&rng);
        // Node 0: strong supply tap (VDD).
        G[0] = 1.0f;
        I0[0] = vdd;
        if (C != NULL) C[0] = 1.0e-3f;
        // Ladder + shunt conductances on nodes 1..n_mna-1.
        for (uint32_t i = 1u; i < n_mna; i++) {
            const float g_shunt = 2.0e-3f + 2.0e-3f * (float)rng_u01(&rng);
            const float g_top = 1.0e-3f + 1.0e-3f * (float)rng_u01(&rng);
            G[i * n_mna + i] += g_shunt + g_top;
            G[i * n_mna + 0] -= g_top;
            G[0 * n_mna + i] -= 0.0f; // ideal supply at node 0
            if (i + 1u < n_mna) {
                const float g_c = 1.5e-3f + 1.0e-3f * (float)rng_u01(&rng);
                G[i * n_mna + i] += g_c;
                G[(i + 1u) * n_mna + (i + 1u)] += g_c;
                G[i * n_mna + (i + 1u)] -= g_c;
                G[(i + 1u) * n_mna + i] -= g_c;
            }
            I0[i] = 5.0e-4f * ((float)rng_u01(&rng) - 0.5f);
            if (C != NULL) {
                C[i * n_mna + i] = 2.0e-3f + 1.0e-3f * (float)rng_u01(&rng);
            }
        }
        for (uint32_t d = 0u; d < n_nl; d++) {
            float *mp = nl_params + ((size_t)c * n_nl + d) * 8u;
            if (topo_shared[d].type == BM_CIRCUIT_DEV_DIODE) {
                mp[0] = 1.0e-12f * (0.8f + 0.4f * (float)rng_u01(&rng));
                mp[1] = 0.02585f * (0.95f + 0.1f * (float)rng_u01(&rng));
                mp[2] = 1.0e-9f;
                mp[3] = 0.8f;
                mp[4] = 1.0e-12f;
                mp[5] = 0.7f;
                mp[6] = 0.5f;
                mp[7] = 1.0e-11f;
            } else {
                mp[0] = 4.0e-4f * (0.85f + 0.3f * (float)rng_u01(&rng));
                mp[1] = 0.45f + 0.15f * (float)rng_u01(&rng);
                mp[2] = 0.05f;
                mp[3] = 0.35f;
                mp[4] = 0.7f;
                mp[5] = 0.035f;
                mp[6] = 5.0e-14f;
                mp[7] = 1.0e-9f;
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test 1: Parameter Validation
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    bm_circuit_device_params dp = {0};
    CHECK(bm_circuit_device_params_check(NULL) == BM_ERR_ARG, "null dp");
    CHECK(bm_circuit_device_params_check(&dp) == BM_ERR_ARG, "zero n_dev");
    dp.n_dev = 16u;
    dp.flags = 0x8000u;
    CHECK(bm_circuit_device_params_check(&dp) == BM_ERR_ARG, "bad dp flag");
    dp.flags = 0u;
    CHECK(bm_circuit_device_params_check(&dp) == BM_OK, "valid dp");

    bm_circuit_dc_params dcp = {0};
    CHECK(bm_circuit_dc_params_check(NULL) == BM_ERR_ARG, "null dcp");
    dcp.n_ckt = 4u;
    dcp.n_mna = 49u;
    CHECK(bm_circuit_dc_params_check(&dcp) == BM_ERR_ARG, "mna>48");
    dcp.n_mna = 8u;
    dcp.vtol = NAN;
    CHECK(bm_circuit_dc_params_check(&dcp) == BM_ERR_ARG, "nan vtol");
    dcp.vtol = 1e-5f;
    CHECK(bm_circuit_dc_params_check(&dcp) == BM_OK, "valid dcp");

    bm_circuit_transient_params tp = {0};
    tp.n_ckt = 2u;
    tp.n_mna = 4u;
    tp.n_steps = 4u;
    tp.dt = 0.0f;
    CHECK(bm_circuit_transient_params_check(&tp) == BM_ERR_ARG, "dt=0");
    tp.dt = 1e-3f;
    tp.probe_node = 4u;
    CHECK(bm_circuit_transient_params_check(&tp) == BM_ERR_ARG, "probe>=mna");
    tp.probe_node = 0u;
    CHECK(bm_circuit_transient_params_check(&tp) == BM_OK, "valid tp");

    bm_circuit_ac_params ap = {0};
    ap.n_ckt = 2u;
    ap.n_freq = 8u;
    ap.n_mna = 4u;
    ap.flags = BM_CIRCUIT_FLAG_PNJLIM;
    CHECK(bm_circuit_ac_params_check(&ap) == BM_ERR_ARG, "bad ac flag");
    ap.flags = BM_CIRCUIT_FLAG_UNWRAP_PHASE;
    CHECK(bm_circuit_ac_params_check(&ap) == BM_OK, "valid ap");

    bm_circuit_pdn_params pp = {0};
    pp.ny = 1u;
    pp.nx = 4u;
    pp.max_iters = 10u;
    CHECK(bm_circuit_pdn_params_check(&pp) == BM_ERR_ARG, "ny<2");
    pp.ny = 4u;
    pp.dt = -1.0f;
    CHECK(bm_circuit_pdn_params_check(&pp) == BM_ERR_ARG, "dt<0");
    pp.dt = 0.0f;
    CHECK(bm_circuit_pdn_params_check(&pp) == BM_OK, "valid pp");
}

// ---------------------------------------------------------------------------
// Non-HW Test 2: Pillar 1 Device Eval Physics, FD Jacobian, C1 & Reciprocity
// ---------------------------------------------------------------------------

static void test_cpu_device_eval(void)
{
    uint64_t rng = 0x1501111ull;
    const uint32_t N = 2048u;
    uint32_t *types = xmalloc(sizeof(uint32_t) * N);
    float *volt = xmalloc(sizeof(float) * N * 4u);
    float *mod = xmalloc(sizeof(float) * N * 8u);
    float *out = xmalloc(sizeof(float) * N * 8u);
    double *ref = xmalloc(sizeof(double) * N * 8u);

    // Include homogeneous NMOS/PMOS quads (hits NEON fast path) AND mixed types!
    for (uint32_t i = 0u; i < N; i++) {
        uint32_t ty = (i < 512u) ? BM_CIRCUIT_DEV_NMOS
                                 : ((i < 1024u) ? BM_CIRCUIT_DEV_PMOS
                                                : (i % 5u));
        types[i] = ty;
        float *v = volt + i * 4u;
        float *m = mod + i * 8u;
        if (ty == BM_CIRCUIT_DEV_DIODE) {
            v[0] = -1.5f + 2.6f * (float)rng_u01(&rng); // spans reverse..>vmax
            v[1] = 0.5f;
            v[2] = 0.0f;
            v[3] = 0.0f;
            m[0] = 1e-13f * (0.5f + (float)rng_u01(&rng));
            m[1] = 0.02585f * (1.0f + 0.5f * (float)rng_u01(&rng));
            m[2] = 1e-12f;
            m[3] = 0.75f;
            m[4] = 2e-12f;
            m[5] = 0.7f;
            m[6] = 0.33f + 0.4f * (float)rng_u01(&rng);
            m[7] = 5e-11f;
        } else if (ty == BM_CIRCUIT_DEV_NMOS || ty == BM_CIRCUIT_DEV_PMOS) {
            v[0] = -1.0f + 3.0f * (float)rng_u01(&rng);
            v[1] = -0.5f + 2.5f * (float)rng_u01(&rng);
            v[2] = -0.2f + 0.8f * (float)rng_u01(&rng);
            v[3] = -0.5f + 1.0f * (float)rng_u01(&rng);
            m[0] = 1e-4f * (1.0f + 4.0f * (float)rng_u01(&rng));
            m[1] = 0.4f + 0.3f * (float)rng_u01(&rng);
            m[2] = 0.02f + 0.08f * (float)rng_u01(&rng);
            m[3] = 0.2f + 0.3f * (float)rng_u01(&rng);
            m[4] = 0.65f + 0.2f * (float)rng_u01(&rng);
            m[5] = 0.03f + 0.02f * (float)rng_u01(&rng);
            m[6] = 1e-13f;
            m[7] = 1e-12f;
        } else {
            v[0] = -0.5f + 2.5f * (float)rng_u01(&rng);
            v[1] = -0.3f + 1.3f * (float)rng_u01(&rng);
            v[2] = -0.2f + 0.4f * (float)rng_u01(&rng);
            v[3] = 0.0f;
            m[0] = 1e-14f * (0.5f + (float)rng_u01(&rng));
            m[1] = 80.0f + 80.0f * (float)rng_u01(&rng);
            m[2] = 1.5f + 2.0f * (float)rng_u01(&rng);
            m[3] = 0.02585f;
            m[4] = (i & 1u) ? 50.0f : 0.0f;
            m[5] = 0.8f;
            m[6] = 1e-12f;
            m[7] = 5e-13f;
        }
        double vd[4], md[8];
        for (int k = 0; k < 4; k++) vd[k] = v[k];
        for (int k = 0; k < 8; k++) md[k] = m[k];
        ref_eval_device(ty, vd, md, 0, ref + i * 8u);
    }

    bm_circuit_device_params dp = {N, 0u, 0u};
    bm_circuit_info info;
    bm_status st =
        bm_cpu_circuit_device_eval_f32(types, volt, mod, out, &dp, &info);
    CHECK(st == BM_OK, "device_eval CPU status=%d", (int)st);
    const double rl2 = rel_l2_fd(out, ref, (size_t)N * 8u);
    CHECK(rl2 < 1.0e-5, "device_eval CPU vs double rel_l2=%.3e", rl2);

    // PNJLIM mode parity.
    dp.flags = BM_CIRCUIT_FLAG_PNJLIM;
    st = bm_cpu_circuit_device_eval_f32(types, volt, mod, out, &dp, NULL);
    CHECK(st == BM_OK, "device_eval PNJLIM status=%d", (int)st);
    for (uint32_t i = 0u; i < N; i++) {
        double vd[4], md[8];
        for (int k = 0; k < 4; k++) vd[k] = volt[i * 4u + k];
        for (int k = 0; k < 8; k++) md[k] = mod[i * 8u + k];
        ref_eval_device(types[i], vd, md, 1, ref + i * 8u);
    }
    CHECK(rel_l2_fd(out, ref, (size_t)N * 8u) < 1.0e-5,
          "device_eval PNJLIM rel_l2");

    // Central Finite-Difference Jacobian proofs for Diode, NMOS, PMOS, NPN, PNP!
    // Use exact dyadic float32 steps and exact (double)(vp - vm) denominator so
    // float32 rounding in V+eps / V-eps introduces zero step-width error.
    bm_circuit_device_params dp1 = {1u, 1u, 0u};
    // (a) Diode dId/dVd == gd across reverse, zero, forward, and >vmax.
    {
        const float eps_d = 1.0f / 2048.0f;
        const float vds[4] = {-0.8f, 0.0f, 0.62f, 0.95f};
        const float pm[8] = {1e-13f, 0.02585f, 1e-9f, 0.8f,
                             2e-12f, 0.7f,     0.5f,  1e-11f};
        uint32_t ty = BM_CIRCUIT_DEV_DIODE;
        for (int k = 0; k < 4; k++) {
            float v0[4] = {vds[k], 0, 0, 0}, vp[4] = {vds[k] + eps_d, 0, 0, 0},
                  vm[4] = {vds[k] - eps_d, 0, 0, 0};
            float o0[8], op[8], om[8];
            bm_cpu_circuit_device_eval_f32(&ty, v0, pm, o0, &dp1, NULL);
            bm_cpu_circuit_device_eval_f32(&ty, vp, pm, op, &dp1, NULL);
            bm_cpu_circuit_device_eval_f32(&ty, vm, pm, om, &dp1, NULL);
            const double fd = ((double)op[0] - (double)om[0]) /
                              ((double)vp[0] - (double)vm[0]);
            const double err =
                fabs(fd - (double)o0[1]) / fmax(1.0, fabs((double)o0[1]));
            CHECK(err < 1.0e-4, "diode FD k=%d fd=%.6e gd=%.6e err=%.3e", k, fd,
                  o0[1], err);
        }
    }
    // (b) NMOS & PMOS dIds/dVgs == gm, dIds/dVds == gds, dIds/dVbs == gmb.
    for (int pol = 0; pol < 2; pol++) {
        uint32_t ty = pol == 0 ? BM_CIRCUIT_DEV_NMOS : BM_CIRCUIT_DEV_PMOS;
        const float s = pol == 0 ? 1.0f : -1.0f;
        const float pm[8] = {5e-4f, 0.5f, 0.06f, 0.4f,
                             0.7f,  0.035f, 1e-13f, 1e-9f};
        const float pts[4][3] = {{0.2f, 0.8f, -0.3f}, // subthreshold
                                 {0.5f, 0.8f, -0.2f}, // right at threshold
                                 {1.2f, 0.3f, -0.4f}, // triode
                                 {1.2f, 1.5f, -0.5f}};// saturation
        const float eps_t[3] = {1.0f / 512.0f, 1.0f / 256.0f, 1.0f / 256.0f};
        for (int k = 0; k < 4; k++) {
            float v0[4] = {s * pts[k][0], s * pts[k][1], 0.0f, s * pts[k][2]};
            float o0[8];
            bm_cpu_circuit_device_eval_f32(&ty, v0, pm, o0, &dp1, NULL);
            const int term[3] = {0, 1, 3}; // G, D, B (S=0)
            for (int t = 0; t < 3; t++) {
                float vp[4], vm[4], op[8], om[8];
                memcpy(vp, v0, sizeof vp);
                memcpy(vm, v0, sizeof vm);
                vp[term[t]] += eps_t[t];
                vm[term[t]] -= eps_t[t];
                bm_cpu_circuit_device_eval_f32(&ty, vp, pm, op, &dp1, NULL);
                bm_cpu_circuit_device_eval_f32(&ty, vm, pm, om, &dp1, NULL);
                const double fd = ((double)op[0] - (double)om[0]) /
                                  ((double)vp[term[t]] - (double)vm[term[t]]);
                const double ana = (double)o0[1 + t];
                const double err = fabs(fd - ana) / fmax(1.0, fabs(ana));
                CHECK(err < 1.0e-4,
                      "MOS pol=%d pt=%d term=%d fd=%.6e ana=%.6e err=%.3e", pol,
                      k, t, fd, ana, err);
            }
        }
        // Strict C1 continuity across threshold (Vgs = Vth) & pinch-off (Vds = Vgs - Vth).
        float va[4] = {s * (0.5f - 1e-4f), s * 1.0f, 0.0f, 0.0f};
        float vb[4] = {s * (0.5f + 1e-4f), s * 1.0f, 0.0f, 0.0f};
        float oa[8], ob[8];
        bm_cpu_circuit_device_eval_f32(&ty, va, pm, oa, &dp1, NULL);
        bm_cpu_circuit_device_eval_f32(&ty, vb, pm, ob, &dp1, NULL);
        for (int j = 0; j < 7; j++) {
            CHECK(fabs((double)oa[j] - (double)ob[j]) < 1.0e-4,
                  "MOS C1 threshold jump pol=%d j=%d d=%.3e", pol, j,
                  fabs((double)oa[j] - (double)ob[j]));
        }
        float pc[4] = {s * 1.2f, s * (0.7f - 1e-4f), 0.0f, 0.0f};
        float pd[4] = {s * 1.2f, s * (0.7f + 1e-4f), 0.0f, 0.0f};
        bm_cpu_circuit_device_eval_f32(&ty, pc, pm, oa, &dp1, NULL);
        bm_cpu_circuit_device_eval_f32(&ty, pd, pm, ob, &dp1, NULL);
        for (int j = 0; j < 7; j++) {
            CHECK(fabs((double)oa[j] - (double)ob[j]) < 1.0e-4,
                  "MOS C1 pinch-off jump pol=%d j=%d d=%.3e", pol, j,
                  fabs((double)oa[j] - (double)ob[j]));
        }
        // Passive reciprocity at Vds == 0 (Vb = Vs = 0, Vd = 0):
        // Ids == 0, gm == 0, gmb == 0, Cgs == Cgd, Cgs+Cgd+Cgb == Cox!
        float vr[4] = {s * 1.1f, 0.0f, 0.0f, 0.0f};
        bm_cpu_circuit_device_eval_f32(&ty, vr, pm, oa, &dp1, NULL);
        CHECK(fabsf(oa[0]) < 1e-12f && fabsf(oa[1]) < 1e-12f &&
                  fabsf(oa[3]) < 1e-12f && oa[2] > 0.0f,
              "MOS reciprocity at Vds=0 pol=%d", pol);
        CHECK(fabs((double)oa[4] - (double)oa[5]) < 1e-18,
              "Meyer Cgs==Cgd at Vds=0");
        CHECK(fabs((double)oa[4] + (double)oa[5] + (double)oa[6] -
                   (double)pm[6]) /
                      (double)pm[6] <
                  1e-6,
              "Meyer Cgs+Cgd+Cgb==Cox");
    }
    // (c) NPN & PNP BJT FD Jacobian proofs (forward-active + saturation) + KCL Ic+Ib+Ie == 0.
    for (int pol = 0; pol < 2; pol++) {
        uint32_t ty = pol == 0 ? BM_CIRCUIT_DEV_NPN : BM_CIRCUIT_DEV_PNP;
        const float s = pol == 0 ? 1.0f : -1.0f;
        const float pm[8] = {1e-14f, 100.0f, 2.0f, 0.02585f,
                             60.0f,  0.85f,  1e-9f, 5e-13f};
        const float bpts[2][2] = {{1.5f, 0.68f}, {0.15f, 0.68f}}; // active, sat
        const float eps_vb = 1.0f / 2048.0f, eps_vc = 1.0f / 512.0f;
        for (int bp = 0; bp < 2; bp++) {
            float v0[4] = {s * bpts[bp][0], s * bpts[bp][1], 0.0f, 0.0f};
            float o0[8];
            bm_cpu_circuit_device_eval_f32(&ty, v0, pm, o0, &dp1, NULL);
            CHECK(fabs((double)o0[0] + (double)o0[1] + (double)o0[6]) <=
                      1e-6 * fmax(1e-9, fabs((double)o0[0])),
                  "BJT KCL Ic+Ib+Ie=0");
            // Perturb Vb (index 1): dIc/dVb == gm (o0[3]), dIb/dVb == gpi (o0[2])
            float vp[4], vm[4], op[8], om[8];
            memcpy(vp, v0, sizeof vp);
            memcpy(vm, v0, sizeof vm);
            vp[1] += eps_vb;
            vm[1] -= eps_vb;
            bm_cpu_circuit_device_eval_f32(&ty, vp, pm, op, &dp1, NULL);
            bm_cpu_circuit_device_eval_f32(&ty, vm, pm, om, &dp1, NULL);
            const double dvb = (double)vp[1] - (double)vm[1];
            const double fd_gm = ((double)op[0] - (double)om[0]) / dvb;
            const double fd_gpi = ((double)op[1] - (double)om[1]) / dvb;
            CHECK(fabs(fd_gm - o0[3]) / fmax(1.0, fabs((double)o0[3])) < 1e-4,
                  "BJT gm FD pol=%d bp=%d fd=%.6e ana=%.6e", pol, bp, fd_gm,
                  o0[3]);
            CHECK(fabs(fd_gpi - o0[2]) / fmax(1.0, fabs((double)o0[2])) < 1e-4,
                  "BJT gpi FD pol=%d bp=%d fd=%.6e ana=%.6e", pol, bp, fd_gpi,
                  o0[2]);
            // Perturb Vc (index 0): dIc/dVc == go (o0[4]), -dIb/dVc == gmu (o0[5])
            memcpy(vp, v0, sizeof vp);
            memcpy(vm, v0, sizeof vm);
            vp[0] += eps_vc;
            vm[0] -= eps_vc;
            bm_cpu_circuit_device_eval_f32(&ty, vp, pm, op, &dp1, NULL);
            bm_cpu_circuit_device_eval_f32(&ty, vm, pm, om, &dp1, NULL);
            const double dvc = (double)vp[0] - (double)vm[0];
            const double fd_go = ((double)op[0] - (double)om[0]) / dvc;
            const double fd_gmu = -((double)op[1] - (double)om[1]) / dvc;
            CHECK(fabs(fd_go - o0[4]) / fmax(1.0, fabs((double)o0[4])) < 1e-4,
                  "BJT go FD pol=%d bp=%d fd=%.6e ana=%.6e", pol, bp, fd_go,
                  o0[4]);
            CHECK(fabs(fd_gmu - o0[5]) / fmax(1.0, fabs((double)o0[5])) < 1e-4,
                  "BJT gmu FD pol=%d bp=%d fd=%.6e ana=%.6e", pol, bp, fd_gmu,
                  o0[5]);
        }
    }

    free(types);
    free(volt);
    free(mod);
    free(out);
    free(ref);
}

// ---------------------------------------------------------------------------
// Non-HW Test 3: Pillar 2 DC Solve Physics (Divider, Diode Bridge, CMOS, Diff)
// ---------------------------------------------------------------------------

static void test_cpu_dc_solve(void)
{
    // (a) Exact resistor divider with MNA voltage source: V1 = 5V, R1 = 1k, R2 = 3k -> Vout = 3.75V.
    {
        // Unknowns: [v1, vout, i_v1] (n_mna = 3).
        const float G[9] = {1e-3f, -1e-3f, 1.0f,
                            -1e-3f, 1e-3f + 1.0f / 3000.0f, 0.0f,
                            1.0f, 0.0f, 0.0f};
        const float I0[3] = {0.0f, 0.0f, 5.0f};
        float v[3] = {0};
        bm_circuit_dc_params p = {1u, 3u, 0u, 2u, 20u, 1e-6f, 1e-6f, 2.0f, 1u, 0u};
        bm_circuit_info info;
        bm_status st =
            bm_cpu_circuit_dc_solve_f32(G, I0, NULL, NULL, NULL, v, &p, &info);
        CHECK(st == BM_OK && info.converged_count == 1u, "divider status");
        CHECK(fabsf(v[0] - 5.0f) < 1e-5f && fabsf(v[1] - 3.75f) < 1e-5f &&
                  fabsf(v[2] + 1.25e-3f) < 1e-6f,
              "divider exact: v=(%.6f, %.6f, %.6e)", v[0], v[1], v[2]);
    }

    // (b) Full-wave diode bridge rectifier with DC source Vs = 5V, R_load = 1k:
    //     4 nodes: [v_ac+, v_ac-, v_dc+, v_dc-] plus 2 V-sources (v_ac+ = 5V, v_ac- = 0V -> 4 nodes with v_ac- = GND!).
    //     Nodes: [v_src(0), v_dc+(1), v_dc-(2), i_vs(3)], v_ac- = GND (-1).
    //     D1: 0->1, D2: GND->1, D3: 2->0, D4: 2->GND, R_load = 1k between 1 and 2.
    {
        float G[16] = {0};
        G[0 * 4 + 3] = 1.0f;
        G[3 * 4 + 0] = 1.0f; // v0 = 5V
        G[1 * 4 + 1] = 1e-3f + 1e-9f;
        G[1 * 4 + 2] = -1e-3f;
        G[2 * 4 + 1] = -1e-3f;
        G[2 * 4 + 2] = 1e-3f + 1e-9f;
        const float I0[4] = {0.0f, 0.0f, 0.0f, 5.0f};
        const bm_circuit_nl_topo topo[4] = {
            {BM_CIRCUIT_DEV_DIODE, 0, 1, -1, -1},
            {BM_CIRCUIT_DEV_DIODE, -1, 1, -1, -1},
            {BM_CIRCUIT_DEV_DIODE, 2, 0, -1, -1},
            {BM_CIRCUIT_DEV_DIODE, 2, -1, -1, -1}};
        float nlp[32];
        for (int d = 0; d < 4; d++) {
            float *m = nlp + d * 8;
            m[0] = 1e-13f;
            m[1] = 0.02585f;
            m[2] = 1e-9f;
            m[3] = 0.85f;
            m[4] = 0.0f;
            m[5] = 0.7f;
            m[6] = 0.5f;
            m[7] = 0.0f;
        }
        float v[4] = {0};
        bm_circuit_dc_params p = {
            1u, 4u, 4u, 3u, 60u, 1e-6f, 1e-6f, 2.0f, 1u,
            BM_CIRCUIT_FLAG_PNJLIM | BM_CIRCUIT_FLAG_GMIN_STEP};
        bm_circuit_info info;
        bm_status st =
            bm_cpu_circuit_dc_solve_f32(G, I0, topo, nlp, NULL, v, &p, &info);
        CHECK(st == BM_OK && info.converged_count == 1u, "bridge status=%d",
              (int)st);
        const double kcl = ref_dc_kcl_inf(G, I0, topo, nlp, 4u, 4u, v);
        CHECK(kcl < 1e-5, "bridge KCL=%.3e", kcl);
        // Closed-form check: v_dc+ - v_dc- = 5 - 2*Vd where I = (5-2Vd)/1k = Is*exp(Vd/nVt) => Vd ~ 0.625 V, Vload ~ 3.75 V!
        const double vload = (double)v[1] - (double)v[2];
        const double i_load = vload / 1000.0;
        const double vd_exact = 0.02585 * log(i_load / 1e-13 + 1.0);
        CHECK(fabs(vload - (5.0 - 2.0 * vd_exact)) < 1e-4,
              "bridge exact: vload=%.6f expected=%.6f", vload,
              5.0 - 2.0 * vd_exact);
    }

    // (c) Matched CMOS Inverter DC transfer curve (19 Vin points from 0 to 1.8V):
    //     Nodes: [vdd(0), vin(1), vout(2), i_vdd(3), i_vin(4)].
    {
        const uint32_t M = 19u;
        float G[19 * 25];
        float I0[19 * 5];
        float nlp[19 * 2 * 8];
        float vo[19 * 5];
        const bm_circuit_nl_topo topo[2] = {
            {BM_CIRCUIT_DEV_NMOS, 1, 2, -1, -1}, // G=1, D=2, S=GND, B=GND
            {BM_CIRCUIT_DEV_PMOS, 1, 2, 0, 0}};  // G=1, D=2, S=VDD, B=VDD
        for (uint32_t c = 0u; c < M; c++) {
            float *g = G + c * 25u;
            float *ii = I0 + c * 5u;
            memset(g, 0, sizeof(float) * 25u);
            memset(ii, 0, sizeof(float) * 5u);
            g[0 * 5 + 3] = 1.0f;
            g[3 * 5 + 0] = 1.0f;
            ii[3] = 1.8f; // VDD = 1.8V
            g[1 * 5 + 4] = 1.0f;
            g[4 * 5 + 1] = 1.0f;
            ii[4] = (c == 9u) ? (0.5f * 1.8f) : (0.1f * (float)c); // Vin = 0.0 .. 1.8V
            g[2 * 5 + 2] = 0.0f; // symmetric NMOS/PMOS gmin provides DC path
            for (int d = 0; d < 2; d++) {
                float *m = nlp + (c * 2u + d) * 8u;
                m[0] = 4e-4f;
                m[1] = 0.5f;
                m[2] = 0.05f;
                m[3] = 0.0f;
                m[4] = 0.7f;
                m[5] = 0.035f;
                m[6] = 0.0f;
                m[7] = 1e-9f;
            }
        }
        bm_circuit_dc_params p = {
            M, 5u, 2u, 3u, 60u, 1e-6f, 1e-6f, 2.0f, 0u,
            BM_CIRCUIT_FLAG_SHARED_TOPO | BM_CIRCUIT_FLAG_GMIN_STEP};
        bm_circuit_info info;
        bm_status st =
            bm_cpu_circuit_dc_solve_f32(G, I0, topo, nlp, NULL, vo, &p, &info);
        CHECK(st == BM_OK && info.converged_count == M, "cmos conv=%u",
              info.converged_count);
        // Vin=0 -> Vout~1.8V; Vin=0.9V (midpoint, c=9) -> Vout == 0.9V exact by symmetry!; Vin=1.8V -> Vout~0V.
        CHECK(fabsf(vo[0 * 5 + 2] - 1.8f) < 1e-3f, "cmos VOH=%.5f", vo[2]);
        CHECK(fabsf(vo[9 * 5 + 2] - 0.9f) < 1e-5f, "cmos midpoint=%.6f",
              vo[9 * 5 + 2]);
        CHECK(fabsf(vo[18 * 5 + 2]) < 1e-3f, "cmos VOL=%.5f", vo[18 * 5 + 2]);
        for (uint32_t c = 0u; c < M; c++) {
            const double kcl =
                ref_dc_kcl_inf(G + c * 25u, I0 + c * 5u, topo, nlp + c * 16u,
                               5u, 2u, vo + c * 5u);
            CHECK(kcl < 1e-5, "cmos c=%u kcl=%.3e", c, kcl);
        }
    }

    // (d) NMOS Differential Pair DC transfer curve:
    //     Nodes: [vdd(0), vout1(1), vout2(2), vtail(3), vg1(4), vg2(5), ivdd(6), ivg1(7), ivg2(8)].
    {
        const uint32_t M = 9u;
        const uint32_t N = 9u;
        float *G = xmalloc(sizeof(float) * M * N * N);
        float *I0 = xmalloc(sizeof(float) * M * N);
        float *nlp = xmalloc(sizeof(float) * M * 2u * 8u);
        float *vo = xmalloc(sizeof(float) * M * N);
        const bm_circuit_nl_topo topo[2] = {
            {BM_CIRCUIT_DEV_NMOS, 4, 1, 3, -1},
            {BM_CIRCUIT_DEV_NMOS, 5, 2, 3, -1}};
        const float rd = 2000.0f, itail = 4.0e-4f;
        for (uint32_t c = 0u; c < M; c++) {
            float *g = G + c * N * N;
            float *ii = I0 + c * N;
            memset(g, 0, sizeof(float) * N * N);
            memset(ii, 0, sizeof(float) * N);
            g[0 * N + 6] = 1.0f;
            g[6 * N + 0] = 1.0f;
            ii[6] = 1.8f;
            g[4 * N + 7] = 1.0f;
            g[7 * N + 4] = 1.0f;
            const float dv = -0.2f + 0.05f * (float)c;
            ii[7] = 1.0f + 0.5f * dv;
            g[5 * N + 8] = 1.0f;
            g[8 * N + 5] = 1.0f;
            ii[8] = 1.0f - 0.5f * dv;
            const float grd = 1.0f / rd;
            g[0 * N + 0] += 2.0f * grd;
            g[1 * N + 1] += grd;
            g[0 * N + 1] -= grd;
            g[1 * N + 0] -= grd;
            g[2 * N + 2] += grd;
            g[0 * N + 2] -= grd;
            g[2 * N + 0] -= grd;
            g[3 * N + 3] = 1e-8f;
            ii[3] = -itail; // tail current sink pulling itail from node 3 to GND
            for (int d = 0; d < 2; d++) {
                float *m = nlp + (c * 2u + d) * 8u;
                m[0] = 1e-3f;
                m[1] = 0.45f;
                m[2] = 0.02f;
                m[3] = 0.0f;
                m[4] = 0.7f;
                m[5] = 0.035f;
                m[6] = 0.0f;
                m[7] = 1e-9f;
            }
        }
        bm_circuit_dc_params p = {
            M, N, 2u, 6u, 60u, 1e-6f, 1e-6f, 2.0f, 0u,
            BM_CIRCUIT_FLAG_SHARED_TOPO | BM_CIRCUIT_FLAG_GMIN_STEP};
        bm_circuit_info info;
        bm_status st =
            bm_cpu_circuit_dc_solve_f32(G, I0, topo, nlp, NULL, vo, &p, &info);
        CHECK(st == BM_OK && info.converged_count == M, "diffpair conv=%u",
              info.converged_count);
        // At c=4 (dv=0): Vout1 == Vout2 == 1.8 - 0.5*itail*rd = 1.4V!
        CHECK(fabsf(vo[4 * N + 1] - vo[4 * N + 2]) < 1e-5f, "diffpair sym");
        CHECK(fabsf(vo[4 * N + 1] - 1.4f) < 1e-4f, "diffpair bias=%.5f",
              vo[4 * N + 1]);
        // Sum of load currents == itail across entire differential sweep!
        for (uint32_t c = 0u; c < M; c++) {
            const double i1 = (1.8 - vo[c * N + 1]) / rd;
            const double i2 = (1.8 - vo[c * N + 2]) / rd;
            CHECK(fabs((i1 + i2) - itail) < 1e-6, "diffpair tail sum c=%u", c);
        }
        free(G);
        free(I0);
        free(nlp);
        free(vo);
    }

    // (e) Max-order N_mna = 48 multi-threaded stack safety check!
    {
        const uint32_t nc = 32u, n = 48u, nnl = 16u;
        float *G = xmalloc(sizeof(float) * nc * n * n);
        float *I0 = xmalloc(sizeof(float) * nc * n);
        bm_circuit_nl_topo *tp = xmalloc(sizeof(bm_circuit_nl_topo) * nnl);
        float *nlp = xmalloc(sizeof(float) * nc * nnl * 8u);
        float *vo = xmalloc(sizeof(float) * nc * n);
        build_pvt_batch(nc, n, nnl, 0x4848ull, G, NULL, I0, tp, nlp);
        bm_circuit_dc_params p = {nc, n, nnl, n, 40u, 1e-5f, 1e-5f, 2.0f, 0u,
                                  BM_CIRCUIT_FLAG_SHARED_TOPO};
        bm_circuit_info info;
        bm_status st =
            bm_cpu_circuit_dc_solve_f32(G, I0, tp, nlp, NULL, vo, &p, &info);
        CHECK(st == BM_OK && info.converged_count == nc &&
                  info.final_rel_res < 1e-5,
              "dc_solve n=48 mt st=%d conv=%u res=%.3e", (int)st,
              info.converged_count, info.final_rel_res);
        free(G);
        free(I0);
        free(tp);
        free(nlp);
        free(vo);
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test 4: Pillar 3 Transient Physics (RC, 3x RLC, O(h^2), Conservation)
// ---------------------------------------------------------------------------

static void test_cpu_transient(void)
{
    // (a) Exact RC exponential decay: C * dv/dt + v/R = 0, v(0) = 2.0V, R=100, C=1e-4 -> tau=0.01s.
    {
        const float R = 100.0f, C = 1e-4f, dt = 5e-4f;
        const uint32_t steps = 40u;
        const float G[1] = {1.0f / R}, Cm[1] = {C}, u[1] = {0.0f}, x0[1] = {2.0f};
        float xo[1], pr[40];
        bm_circuit_transient_params p = {1u, 1u, 0u, steps,
                                         BM_CIRCUIT_INTEG_TRBDF2, dt, 0.0f,
                                         0.0f, 10u, 1e-6f, 1e-6f, 2.0f, 0u, 1u,
                                         0u};
        bm_status st = bm_cpu_circuit_transient_f32(G, Cm, u, NULL, NULL, NULL,
                                                    x0, xo, pr, &p, NULL);
        CHECK(st == BM_OK, "RC transient st=%d", (int)st);
        double max_e = 0.0;
        for (uint32_t s = 0u; s < steps; s++) {
            const double t = (double)(s + 1u) * (double)dt;
            const double ex = 2.0 * exp(-t / (R * C));
            const double e = fabs((double)pr[s] - ex);
            if (e > max_e) max_e = e;
        }
        CHECK(max_e < 1e-4, "RC decay max_err=%.3e", max_e);
    }

    // (b) Parallel RLC oscillator in ALL THREE damping regimes:
    //     C dv/dt + v/R + i_L = 0;  L di_L/dt - v = 0;  v(0)=1, i_L(0)=0.
    //     alpha = 1/(2 R C), omega0 = 1/sqrt(L C).
    {
        const double C = 1.0, L = 1.0; // omega0 = 1 rad/s
        const double Rs[3] = {2.0, 0.5, 0.25}; // underdamped (a=0.25), critical (a=1.0), overdamped (a=2.0)
        for (int reg = 0; reg < 3; reg++) {
            const double R = Rs[reg];
            const double alpha = 1.0 / (2.0 * R * C);
            const double w0 = 1.0 / sqrt(L * C);
            const float G[4] = {(float)(1.0 / R), 1.0f, -1.0f, 0.0f};
            const float Cm[4] = {(float)C, 0.0f, 0.0f, (float)L};
            const float u[2] = {0.0f, 0.0f}, x0[2] = {1.0f, 0.0f};
            const uint32_t steps = 200u;
            const float dt = 0.02f;
            float xo[2], pr[200];
            bm_circuit_transient_params p = {
                1u, 2u, 0u, steps, BM_CIRCUIT_INTEG_TRBDF2, dt, 0.0f, 0.0f, 10u,
                1e-6f, 1e-6f, 2.0f, 0u, 1u, 0u};
            bm_status st = bm_cpu_circuit_transient_f32(
                G, Cm, u, NULL, NULL, NULL, x0, xo, pr, &p, NULL);
            CHECK(st == BM_OK, "RLC reg=%d st=%d", reg, (int)st);
            double max_e = 0.0;
            for (uint32_t s = 0u; s < steps; s++) {
                const double t = (double)(s + 1u) * (double)dt;
                double ex;
                if (reg == 0) {
                    const double wd = sqrt(w0 * w0 - alpha * alpha);
                    ex = exp(-alpha * t) *
                         (cos(wd * t) - (alpha / wd) * sin(wd * t));
                } else if (reg == 1) {
                    ex = (1.0 - alpha * t) * exp(-alpha * t);
                } else {
                    const double beta = sqrt(alpha * alpha - w0 * w0);
                    const double s1 = -alpha + beta, s2 = -alpha - beta;
                    // v(0)=1, v'(0) = -1/(RC) = -2*alpha => c1 + c2 = 1, s1 c1 + s2 c2 = -2*alpha
                    const double c1 = (-2.0 * alpha - s2) / (s1 - s2);
                    const double c2 = 1.0 - c1;
                    ex = c1 * exp(s1 * t) + c2 * exp(s2 * t);
                }
                const double e = fabs((double)pr[s] - ex);
                if (e > max_e) max_e = e;
            }
            CHECK(max_e < 1e-4, "RLC reg=%d max_err=%.3e", reg, max_e);
        }
    }

    // (c) Exact O(h^2) step-halving convergence order for TR-BDF2 on underdamped RLC!
    {
        const double R = 2.0, C = 1.0, L = 1.0;
        const double alpha = 1.0 / (2.0 * R * C);
        const double wd = sqrt(1.0 / (L * C) - alpha * alpha);
        const double T = 3.2;
        const double exact_T =
            exp(-alpha * T) * (cos(wd * T) - (alpha / wd) * sin(wd * T));
        const float G[4] = {(float)(1.0 / R), 1.0f, -1.0f, 0.0f};
        const float Cm[4] = {(float)C, 0.0f, 0.0f, (float)L};
        const float u[2] = {0.0f, 0.0f}, x0[2] = {1.0f, 0.0f};
        double errs[3];
        const uint32_t ns[3] = {16u, 32u, 64u};
        for (int k = 0; k < 3; k++) {
            float xo[2];
            bm_circuit_transient_params p = {
                1u, 2u, 0u, ns[k], BM_CIRCUIT_INTEG_TRBDF2,
                (float)(T / (double)ns[k]), 0.0f, 0.0f, 10u, 1e-6f, 1e-6f, 2.0f,
                0u, 1u, 0u};
            bm_cpu_circuit_transient_f32(G, Cm, u, NULL, NULL, NULL, x0, xo,
                                         NULL, &p, NULL);
            errs[k] = fabs((double)xo[0] - exact_T);
        }
        const double r01 = errs[0] / errs[1];
        const double r12 = errs[1] / errs[2];
        CHECK(r01 > 3.7 && r12 > 3.7,
              "TR-BDF2 O(h^2) ratios=%.2f, %.2f (errs=%.3e, %.3e, %.3e)", r01,
              r12, errs[0], errs[1], errs[2]);
    }

    // (d) Exact L-stability on ultra-stiff RC (tau = 1e-6, dt = 1e-2 -> h/tau = 1e4):
    //     Trapezoidal rule rings -1, +1, -1; TR-BDF2 damps to ~0 in 1 step!
    {
        const float G[1] = {1.0f}, Cm[1] = {1e-6f}, u[1] = {0.0f}, x0[1] = {1.0f};
        float xo[1], pr[4];
        bm_circuit_transient_params p = {
            1u, 1u, 0u, 4u, BM_CIRCUIT_INTEG_TRBDF2, 1e-2f, 0.0f, 0.0f, 10u,
            1e-6f, 1e-6f, 2.0f, 0u, 1u, 0u};
        bm_cpu_circuit_transient_f32(G, Cm, u, NULL, NULL, NULL, x0, xo, pr, &p,
                                     NULL);
        CHECK(fabsf(pr[0]) < 1e-3f && fabsf(pr[3]) < 1e-6f,
              "TR-BDF2 L-stable stiff pr[0]=%.3e pr[3]=%.3e", pr[0], pr[3]);
    }

    // (e) Exact Capacitor Charge Conservation (C1=2, C2=3 connected via R=1, v1(0)=5, v2(0)=1 -> Q = 13)
    //     AND Exact Inductor Flux Conservation (L1=2, L2=3 in series closed loop, zero R -> Phi = L1*i1 + L2*i2).
    {
        const float G[4] = {1.0f, -1.0f, -1.0f, 1.0f};
        const float Cm[4] = {2.0f, 0.0f, 0.0f, 3.0f};
        const float u[2] = {0.0f, 0.0f}, x0[2] = {5.0f, 1.0f};
        float xo[2];
        bm_circuit_transient_params p = {
            1u, 2u, 0u, 100u, BM_CIRCUIT_INTEG_TRBDF2, 0.05f, 0.0f, 0.0f, 10u,
            1e-6f, 1e-6f, 2.0f, 0u, 1u, 0u};
        bm_cpu_circuit_transient_f32(G, Cm, u, NULL, NULL, NULL, x0, xo, NULL,
                                     &p, NULL);
        const double q0 = 2.0 * 5.0 + 3.0 * 1.0;
        const double q1 = 2.0 * (double)xo[0] + 3.0 * (double)xo[1];
        CHECK(fabs(q1 - q0) / q0 < 1e-5, "cap charge conservation q0=%.6f q1=%.6f",
              q0, q1);
        // Exact analytical decay at t = 5s (tau = R*C1*C2/(C1+C2) = 1.2s).
        const double ex1 = 2.6 + 2.4 * exp(-5.0 / 1.2);
        const double ex2 = 2.6 - 1.6 * exp(-5.0 / 1.2);
        CHECK(fabs((double)xo[0] - ex1) < 1e-4 &&
                  fabs((double)xo[1] - ex2) < 1e-4,
              "cap sharing t=5s got=(%.5f, %.5f) exact=(%.5f, %.5f)", xo[0],
              xo[1], ex1, ex2);
        // At t = 15s (12.5 tau), both nodes settle to Q / (C1 + C2) = 13 / 5 = 2.6V!
        p.dt = 0.15f;
        bm_cpu_circuit_transient_f32(G, Cm, u, NULL, NULL, NULL, x0, xo, NULL,
                                     &p, NULL);
        CHECK(fabs((double)xo[0] - 2.6) < 1e-4 &&
                  fabs((double)xo[1] - 2.6) < 1e-4,
              "cap sharing eq=(%.5f, %.5f)", xo[0], xo[1]);
    }
    {
        // Two inductors L1=2, L2=3 connected across resistor R=1 (common node v, i1+i2+v/R=0; L1 di1/dt = v; L2 di2/dt = v -> L1 di1/dt - L2 di2/dt = 0 -> L1*i1 - L2*i2 = const!).
        const float G[9] = {1.0f, 1.0f, 1.0f, -1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f};
        const float Cm[9] = {0.0f, 0.0f, 0.0f, 0.0f, 2.0f, 0.0f, 0.0f, 0.0f, 3.0f};
        const float u[3] = {0.0f, 0.0f, 0.0f}, x0[3] = {-5.0f, 2.0f, 3.0f};
        float xo[3];
        bm_circuit_transient_params p = {
            1u, 3u, 0u, 80u, BM_CIRCUIT_INTEG_TRBDF2, 0.05f, 0.0f, 0.0f, 10u,
            1e-6f, 1e-6f, 2.0f, 0u, 1u, 0u};
        bm_cpu_circuit_transient_f32(G, Cm, u, NULL, NULL, NULL, x0, xo, NULL,
                                     &p, NULL);
        const double phi0 = 2.0 * 2.0 - 3.0 * 3.0;
        const double phi1 = 2.0 * (double)xo[1] - 3.0 * (double)xo[2];
        CHECK(fabs(phi1 - phi0) / fabs(phi0) < 1e-5,
              "inductor flux conservation phi0=%.6f phi1=%.6f", phi0, phi1);
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test 5: Pillar 4 AC Sweep (RLC Resonance, 4th-Order Butterworth, Tellegen)
// ---------------------------------------------------------------------------

static void test_cpu_ac_sweep(void)
{
    // (a) Parallel RLC resonator: R=100, L=1mH, C=1uF -> f0 = 1/(2*pi*sqrt(LC)) = 5032.92 Hz, Q = R*sqrt(C/L) = 3.1623.
    {
        const double R = 100.0, L = 1e-3, C = 1e-6;
        const double f0 = 1.0 / (TEST_TWO_PI * sqrt(L * C));
        // Unknowns: [v, i_L]: (1/R + jwC)v + i_L = I_in; -v + jwL i_L = 0.
        const float G[4] = {(float)(1.0 / R), 1.0f, -1.0f, 0.0f};
        const float Cm[4] = {(float)C, 0.0f, 0.0f, (float)L};
        const float Ir[4] = {1.0f, 0.0f, 0.0f, 0.0f}; // I_in = 1 A -> |V(f0)| = R = 100 V!
        const uint32_t nf = 65u;
        float freqs[65];
        for (uint32_t k = 0u; k < nf; k++) {
            freqs[k] = (float)(f0 * (0.2 + 1.6 * (double)k / (double)(nf - 1u)));
        }
        freqs[32] = (float)f0; // exact resonance at bin 32
        float vo[65 * 2 * 2], bo[65 * 2];
        bm_circuit_ac_params p = {1u, nf, 2u, 0u, 1u,
                                  BM_CIRCUIT_FLAG_UNWRAP_PHASE};
        bm_status st =
            bm_cpu_circuit_ac_sweep_f32(G, Cm, Ir, freqs, vo, bo, &p, NULL);
        CHECK(st == BM_OK, "RLC AC st=%d", (int)st);
        const double vr = vo[32 * 4 + 0], vi = vo[32 * 4 + 1];
        CHECK(fabs(vr - R) / R < 1e-5 && fabs(vi) / R < 1e-5,
              "RLC resonance peak V(f0)=(%.5f, %.5e)", vr, vi);
        CHECK(fabs((double)bo[32 * 2] - 20.0 * log10(R)) < 1e-4,
              "RLC Bode peak dB=%.4f", bo[32 * 2]);
        // Exact Tellegen's complex power theorem V^H I == V^H (G + j w C) V at every frequency!
        for (uint32_t k = 0u; k < nf; k++) {
            const double w = TEST_TWO_PI * (double)freqs[k];
            double complex V[2] = {vo[k * 4 + 0] + I * vo[k * 4 + 1],
                                   vo[k * 4 + 2] + I * vo[k * 4 + 3]};
            double complex Ivec[2] = {1.0, 0.0};
            double complex lhs = conj(V[0]) * Ivec[0] + conj(V[1]) * Ivec[1];
            double complex rhs = 0.0;
            for (int r = 0; r < 2; r++) {
                double complex yv = 0.0;
                for (int j = 0; j < 2; j++) {
                    yv += ((double)G[r * 2 + j] + I * w * (double)Cm[r * 2 + j]) * V[j];
                }
                rhs += conj(V[r]) * yv;
            }
            CHECK(cabs(lhs - rhs) / fmax(1e-12, cabs(lhs)) < 1e-5,
                  "Tellegen k=%u err=%.3e", k, cabs(lhs - rhs) / cabs(lhs));
        }
    }

    // (b) Exact 4th-Order Doubly-Terminated Butterworth LC Ladder Filter:
    //     Rs=1, RL=1, C1=0.7653668647, L2=1.8477590650, C3=1.8477590650, L4=0.7653668647 (wc = 1 rad/s).
    //     Nodes: [v1(0), v2(1), v3(2), i_L2(3), i_L4(4)].
    //     Input current source I_in = 2 A in parallel with Rs = 1 (Norton equivalent of Vs=2V, Rs=1 -> H = V_out = v3).
    //     Exact transfer magnitude: |v3(jw)|^2 = 1 / (1 + w^8)!
    {
        const float c1 = 0.76536686f, l2 = 1.84775907f;
        const float c3 = 1.84775907f, l4 = 0.76536686f;
        // KCL:
        //   node 0 (v1): v1/Rs + jw C1 v1 + i_L2 = 2
        //   node 1 (v2): -i_L2 + jw C3 v2 + i_L4 = 0
        //   node 2 (v3): -i_L4 + v3/RL = 0
        //   branch 3 (L2): -v1 + v2 + jw L2 i_L2 = 0
        //   branch 4 (L4): -v2 + v3 + jw L4 i_L4 = 0
        float G[25] = {0}, Cm[25] = {0};
        G[0 * 5 + 0] = 1.0f;
        G[0 * 5 + 3] = 1.0f;
        Cm[0 * 5 + 0] = c1;
        G[1 * 5 + 3] = -1.0f;
        G[1 * 5 + 4] = 1.0f;
        Cm[1 * 5 + 1] = c3;
        G[2 * 5 + 4] = -1.0f;
        G[2 * 5 + 2] = 1.0f;
        G[3 * 5 + 0] = -1.0f;
        G[3 * 5 + 1] = 1.0f;
        Cm[3 * 5 + 3] = l2;
        G[4 * 5 + 1] = -1.0f;
        G[4 * 5 + 2] = 1.0f;
        Cm[4 * 5 + 4] = l4;
        const float Ir[10] = {2.0f, 0.0f, 0, 0, 0, 0, 0, 0, 0, 0};
        const uint32_t nf = 64u;
        float freqs[64];
        for (uint32_t k = 0u; k < nf; k++) {
            const double w = 0.05 * pow(100.0, (double)k / (double)(nf - 1u));
            freqs[k] = (float)(w / TEST_TWO_PI);
        }
        float vo[64 * 5 * 2], bo[64 * 2];
        bm_circuit_ac_params p = {1u, nf, 5u, 2u, 0u,
                                  BM_CIRCUIT_FLAG_UNWRAP_PHASE};
        bm_status st =
            bm_cpu_circuit_ac_sweep_f32(G, Cm, Ir, freqs, vo, bo, &p, NULL);
        CHECK(st == BM_OK, "Butterworth st=%d", (int)st);
        double max_err = 0.0;
        for (uint32_t k = 0u; k < nf; k++) {
            const double w = TEST_TWO_PI * (double)freqs[k];
            const double vr = vo[(k * 5u + 2u) * 2u];
            const double vi = vo[(k * 5u + 2u) * 2u + 1u];
            const double h2 = vr * vr + vi * vi;
            const double exact = 1.0 / (1.0 + pow(w, 8.0));
            const double e = fabs(h2 - exact);
            if (e > max_err) max_err = e;
            // Also verify vs double complex LU reference.
            double complex xr[5];
            ref_lu_complex(G, Cm, w, Ir, xr, 5u);
            CHECK(cabs((vr + I * vi) - xr[2]) < 1e-5, "Butterworth ref k=%u", k);
        }
        CHECK(max_err < 1e-5, "4th-order Butterworth |H|^2 max_err=%.3e",
              max_err);
    }
}

// ---------------------------------------------------------------------------
// Non-HW Test 6: Pillar 5 PDN KCL, Maximum Principle, Power Balance & Transient
// ---------------------------------------------------------------------------

static void build_pdn_grid(uint32_t ny, uint32_t nx, uint64_t seed, int load_mode,
                           float *gx, float *gy, float *gtap, float *vtap,
                           float *iload, float *cnode, float *vprev,
                           float *vprev2)
{
    uint64_t rng = seed;
    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            const size_t i = (size_t)y * nx + x;
            gx[i] = 1.5f + 1.0f * (float)rng_u01(&rng);
            gy[i] = 1.5f + 1.0f * (float)rng_u01(&rng);
            const int is_tap = ((y % 8u == 0u) && (x % 8u == 0u)) ||
                               (y == ny - 1u && x == nx - 1u);
            gtap[i] = is_tap ? (4.0f + 2.0f * (float)rng_u01(&rng)) : 0.0f;
            vtap[i] = is_tap ? (0.95f + 0.1f * (float)rng_u01(&rng)) : 1.0f;
            if (load_mode == 0) {
                iload[i] = 0.0f;
            } else if (load_mode > 0) {
                iload[i] = 0.002f + 0.004f * (float)rng_u01(&rng);
            } else {
                iload[i] = -(0.002f + 0.004f * (float)rng_u01(&rng));
            }
            if (cnode != NULL) {
                cnode[i] = 0.05f + 0.05f * (float)rng_u01(&rng);
            }
            if (vprev != NULL) vprev[i] = 0.98f;
            if (vprev2 != NULL) vprev2[i] = 0.99f;
        }
    }
}

static void test_cpu_pdn_solve(void)
{
    const uint32_t ny = 32u, nx = 32u, n = ny * nx;
    float *gx = xmalloc(sizeof(float) * n);
    float *gy = xmalloc(sizeof(float) * n);
    float *gtap = xmalloc(sizeof(float) * n);
    float *vtap = xmalloc(sizeof(float) * n);
    float *iload = xmalloc(sizeof(float) * n);
    float *cnode = xmalloc(sizeof(float) * n);
    float *vp = xmalloc(sizeof(float) * n);
    float *vp2 = xmalloc(sizeof(float) * n);
    float *vo = xmalloc(sizeof(float) * n);
    float *vo_ch = xmalloc(sizeof(float) * n);

    // (a) DC IR-drop with current sinks: exact KCL, discrete maximum principle,
    //     and exact global power balance!
    build_pdn_grid(ny, nx, 0x50150ull, +1, gx, gy, gtap, vtap, iload, cnode, vp,
                   vp2);
    bm_circuit_pdn_params pp = {ny, nx, 500u, 1e-6f, 0.0f, 0u, 0u};
    bm_circuit_info info, info_ch;
    bm_status st = bm_cpu_circuit_pdn_solve_f32(gx, gy, gtap, vtap, iload, NULL,
                                                NULL, NULL, vo, &pp, &info);
    CHECK(st == BM_OK && info.converged_count == 1u, "PDN Jacobi st=%d conv=%u",
          (int)st, info.converged_count);

    // Chebyshev preconditioner must match Jacobi to < 1e-5 in fewer iterations!
    pp.flags = BM_CIRCUIT_FLAG_PDN_CHEBYSHEV;
    st = bm_cpu_circuit_pdn_solve_f32(gx, gy, gtap, vtap, iload, NULL, NULL,
                                      NULL, vo_ch, &pp, &info_ch);
    CHECK(st == BM_OK && info_ch.converged_count == 1u, "PDN Cheb st=%d",
          (int)st);
    CHECK(rel_l2_ff(vo, vo_ch, n) < 1e-5, "PDN Jacobi vs Cheb rel=%.3e",
          rel_l2_ff(vo, vo_ch, n));
    CHECK(info_ch.iters_used < info.iters_used,
          "Cheb fewer iters (%u < %u)", info_ch.iters_used, info.iters_used);

    // Exact discrete KCL at every node + Global Power Conservation!
    double r2 = 0.0, b2 = 0.0, p_src = 0.0, p_tap = 0.0, p_grid_in = 0.0;
    double p_wire = 0.0, p_load = 0.0, max_vtap = -1e30;
    for (uint32_t y = 0u; y < ny; y++) {
        for (uint32_t x = 0u; x < nx; x++) {
            const size_t i = (size_t)y * nx + x;
            const double vi = vo[i];
            if (gtap[i] > 0.0f && (double)vtap[i] > max_vtap) {
                max_vtap = (double)vtap[i];
            }
            double av = (double)gtap[i] * vi;
            if (x > 0u) av += (double)gx[i - 1u] * (vi - (double)vo[i - 1u]);
            if (x + 1u < nx) {
                const double dv = vi - (double)vo[i + 1u];
                av += (double)gx[i] * dv;
                p_wire += (double)gx[i] * dv * dv;
            }
            if (y > 0u) av += (double)gy[i - nx] * (vi - (double)vo[i - nx]);
            if (y + 1u < ny) {
                const double dv = vi - (double)vo[i + nx];
                av += (double)gy[i] * dv;
                p_wire += (double)gy[i] * dv * dv;
            }
            const double bi = (double)gtap[i] * (double)vtap[i] - (double)iload[i];
            r2 += (av - bi) * (av - bi);
            b2 += bi * bi;
            if (gtap[i] > 0.0f) {
                const double itap = (double)gtap[i] * ((double)vtap[i] - vi);
                p_src += itap * (double)vtap[i];
                p_tap += itap * ((double)vtap[i] - vi);
                p_grid_in += itap * vi;
            }
            p_load += vi * (double)iload[i];
        }
    }
    CHECK(sqrt(r2 / b2) < 1e-5, "PDN KCL rel_res=%.3e", sqrt(r2 / b2));
    CHECK(fabs(p_grid_in - (p_wire + p_load)) / fabs(p_grid_in) < 1e-5,
          "PDN grid power balance rel=%.3e",
          fabs(p_grid_in - (p_wire + p_load)) / fabs(p_grid_in));
    CHECK(fabs(p_src - (p_tap + p_wire + p_load)) / fabs(p_src) < 1e-5,
          "PDN source power balance rel=%.3e",
          fabs(p_src - (p_tap + p_wire + p_load)) / fabs(p_src));
    for (uint32_t i = 0u; i < n; i++) {
        CHECK((double)vo[i] <= max_vtap + 1e-5,
              "PDN sink max principle i=%u v=%.6f max_vtap=%.6f", i, vo[i],
              max_vtap);
    }

    // (b) Discrete max & min principle with i_load == 0: min Vtap <= V <= max Vtap!
    build_pdn_grid(ny, nx, 0x50151ull, 0, gx, gy, gtap, vtap, iload, NULL, NULL,
                   NULL);
    pp.flags = 0u;
    st = bm_cpu_circuit_pdn_solve_f32(gx, gy, gtap, vtap, iload, NULL, NULL,
                                      NULL, vo, &pp, &info);
    CHECK(st == BM_OK && info.converged_count == 1u, "PDN zero-load st=%d",
          (int)st);
    double min_vt = 1e30, max_vt = -1e30;
    for (uint32_t i = 0u; i < n; i++) {
        if (gtap[i] > 0.0f) {
            if (vtap[i] < min_vt) min_vt = vtap[i];
            if (vtap[i] > max_vt) max_vt = vtap[i];
        }
    }
    for (uint32_t i = 0u; i < n; i++) {
        CHECK((double)vo[i] >= min_vt - 1e-5 && (double)vo[i] <= max_vt + 1e-5,
              "PDN harmonic min/max principle i=%u v=%.6f [%.6f, %.6f]", i,
              vo[i], min_vt, max_vt);
    }

    // (c) Implicit BDF2 transient step + FIXED_ITERS freeze test!
    build_pdn_grid(ny, nx, 0x50152ull, +1, gx, gy, gtap, vtap, iload, cnode, vp,
                   vp2);
    pp.dt = 1e-2f;
    pp.max_iters = 200u;
    pp.flags = BM_CIRCUIT_FLAG_FIXED_ITERS;
    st = bm_cpu_circuit_pdn_solve_f32(gx, gy, gtap, vtap, iload, cnode, vp, vp2,
                                      vo, &pp, &info);
    CHECK(st == BM_OK && info.iters_used == 200u && info.converged_count == 1u,
          "PDN BDF2 fixed_iters st=%d it=%u conv=%u", (int)st, info.iters_used,
          info.converged_count);

    free(gx);
    free(gy);
    free(gtap);
    free(vtap);
    free(iload);
    free(cnode);
    free(vp);
    free(vp2);
    free(vo);
    free(vo_ch);
}

// ---------------------------------------------------------------------------
// Non-HW Test 7: Deterministic NONFINITE > RANGE Priority & 4-Thread CPU TSan
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    const uint32_t nc = 16u, n = 16u, nnl = 4u;
    float *G = xmalloc(sizeof(float) * nc * n * n);
    float *C = xmalloc(sizeof(float) * nc * n * n);
    float *I0 = xmalloc(sizeof(float) * nc * n);
    float *vo = xmalloc(sizeof(float) * nc * n);
    bm_circuit_nl_topo tp[4];
    float *nlp = xmalloc(sizeof(float) * nc * nnl * 8u);
    build_pvt_batch(nc, n, nnl, 0x9000ull + a->tid, G, C, I0, tp, nlp);
    bm_circuit_dc_params dp = {nc, n, nnl, n, 30u, 1e-5f, 1e-5f, 2.0f, 2u,
                               BM_CIRCUIT_FLAG_SHARED_TOPO};
    for (int rep = 0; rep < 3; rep++) {
        bm_status st =
            bm_cpu_circuit_dc_solve_f32(G, I0, tp, nlp, NULL, vo, &dp, NULL);
        if (st != BM_OK) a->fails++;
    }
    free(G);
    free(C);
    free(I0);
    free(vo);
    free(nlp);
    return NULL;
}

static void test_cpu_errors_and_tsan(void)
{
    // Device eval: item 0 RANGE (bad type), item 31 NONFINITE -> NONFINITE wins!
    uint32_t types[32];
    float volt[32 * 4], mod[32 * 8], out[32 * 8];
    for (uint32_t i = 0u; i < 32u; i++) {
        types[i] = BM_CIRCUIT_DEV_DIODE;
        volt[i * 4 + 0] = 0.5f;
        volt[i * 4 + 1] = 0.5f;
        volt[i * 4 + 2] = 0.0f;
        volt[i * 4 + 3] = 0.0f;
        float *m = mod + i * 8u;
        m[0] = 1e-13f;
        m[1] = 0.02585f;
        m[2] = 1e-12f;
        m[3] = 0.8f;
        m[4] = 1e-12f;
        m[5] = 0.7f;
        m[6] = 0.5f;
        m[7] = 0.0f;
    }
    types[0] = 99u; // RANGE
    bm_circuit_device_params dp = {32u, 0u, 0u};
    CHECK(bm_cpu_circuit_device_eval_f32(types, volt, mod, out, &dp, NULL) ==
              BM_ERR_RANGE,
          "CPU dev RANGE");
    volt[31 * 4 + 0] = NAN; // NONFINITE after RANGE
    CHECK(bm_cpu_circuit_device_eval_f32(types, volt, mod, out, &dp, NULL) ==
              BM_ERR_NONFINITE,
          "CPU dev NONFINITE > RANGE");

    // Extreme subnormal-safe MOSFET u_sub = 1e-35f (no 0/0 NaN in w_ch) and
    // FLT_MAX-scale real LU (2^127 pivot where 1/pivot is subnormal).
    {
        uint32_t mty[8];
        float mv[8 * 4], mm[8 * 8], mo[8 * 8];
        for (uint32_t i = 0u; i < 8u; i++) {
            mty[i] = (i < 4u) ? BM_CIRCUIT_DEV_NMOS : BM_CIRCUIT_DEV_PMOS;
            const float s = (i < 4u) ? 1.0f : -1.0f;
            mv[i * 4 + 0] = -s * 1.0f; // deep cutoff: qf == qr == 0
            mv[i * 4 + 1] = s * 0.5f;
            mv[i * 4 + 2] = 0.0f;
            mv[i * 4 + 3] = 0.0f;
            float *p = mm + i * 8u;
            p[0] = 3e-4f; p[1] = 0.5f; p[2] = 0.05f; p[3] = 0.3f;
            p[4] = 0.7f; p[5] = 1.0e-35f; p[6] = 1.0e-13f; p[7] = 1e-12f;
        }
        bm_circuit_device_params mdp = {8u, 0u, 0u};
        CHECK(bm_cpu_circuit_device_eval_f32(mty, mv, mm, mo, &mdp, NULL) == BM_OK,
              "CPU MOSFET tiny u_sub=1e-35");
        for (uint32_t i = 0u; i < 8u; i++) {
            CHECK(isfinite(mo[i * 8u + 4]) && isfinite(mo[i * 8u + 5]) &&
                      fabsf(mo[i * 8u + 6] - 1.0e-13f) < 1e-19f,
                  "CPU MOSFET tiny u_sub Meyer caps i=%u", i);
        }
        const float P = ldexpf(1.0f, 127);
        const float H = ldexpf(1.0f, 126);
        const float Q = P + H;
        float G[16] = {0}, I0[4], vo[4];
        for (uint32_t r = 0u; r < 4u; r++) {
            G[r * 4u + r] = P;
            if (r > 0u) G[r * 4u + 0u] = H;
            I0[r] = (r == 0u) ? P : Q;
        }
        bm_circuit_dc_params dcp = {1u, 4u, 0u, 4u, 10u, 1e-5f, 1e-5f, 2.0f, 1u, 0u};
        CHECK(bm_cpu_circuit_dc_solve_f32(G, I0, NULL, NULL, NULL, vo, &dcp,
                                          NULL) == BM_OK,
              "CPU DC 2^127 pivot LU");
        for (uint32_t r = 0u; r < 4u; r++) {
            CHECK(fabsf(vo[r] - 1.0f) < 1e-5f, "CPU DC 2^127 v[%u]=%.6f", r,
                  vo[r]);
        }
    }

    // 4-thread concurrent CPU TSan stress.
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t t = 0u; t < 4u; t++) {
        args[t].tid = t;
        args[t].fails = 0;
        pthread_create(&th[t], NULL, cpu_tsan_worker, &args[t]);
    }
    for (uint32_t t = 0u; t < 4u; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].fails == 0, "CPU TSan thread %u fails=%d", t,
              args[t].fails);
    }
}

// ---------------------------------------------------------------------------
// Hardware Tests (Metal GPU, AUTO, HETERO, _encode, Private Matrix, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t bytes)
{
    id<MTLBuffer> b =
        [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                         options:MTLResourceStorageModeShared];
    CHECK(b != nil, "alloc shared %zu B", bytes);
    return b;
}

static id<MTLBuffer> mk_priv(id<MTLDevice> dev, size_t bytes)
{
    id<MTLBuffer> b =
        [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                         options:MTLResourceStorageModePrivate];
    CHECK(b != nil, "alloc private %zu B", bytes);
    return b;
}

static id<MTLBuffer> copy_to_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  const void *src, size_t bytes)
{
    id<MTLBuffer> stg = mk_sh(dev, bytes);
    if (src != NULL && bytes > 0u) memcpy(stg.contents, src, bytes);
    id<MTLBuffer> dst = mk_priv(dev, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg sourceOffset:0 toBuffer:dst destinationOffset:0
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return dst;
}

static void copy_from_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                           id<MTLBuffer> src, void *dst, size_t bytes)
{
    id<MTLBuffer> stg = mk_sh(dev, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:0 toBuffer:stg destinationOffset:0
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, stg.contents, bytes);
}

static void test_hw_parity_all_pillars(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_circuit *egpu = NULL, *ecpu = NULL, *eauto = NULL, *ehet = NULL;
    CHECK(bm_gpu_circuit_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CIRCUIT_GPU, &egpu, msg, sizeof msg) == BM_OK,
          "create GPU: %s", msg);
    CHECK(bm_gpu_circuit_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CIRCUIT_CPU, &ecpu, msg, sizeof msg) == BM_OK,
          "create CPU: %s", msg);
    CHECK(bm_gpu_circuit_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CIRCUIT_AUTO, &eauto, msg, sizeof msg) == BM_OK,
          "create AUTO: %s", msg);
    CHECK(bm_gpu_circuit_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CIRCUIT_HETERO, &ehet, msg, sizeof msg) == BM_OK,
          "create HETERO: %s", msg);
    if (!egpu || !ecpu || !eauto || !ehet) return;

    // 1. Device eval parity (GPU, CPU, AUTO, HETERO).
    {
        const uint32_t N = 4096u;
        uint64_t rng = 0x150A01ull;
        id<MTLBuffer> tb = mk_sh(dev, N * 4u), vb = mk_sh(dev, N * 16u),
                      mb = mk_sh(dev, N * 32u), ob_c = mk_sh(dev, N * 32u),
                      ob_g = mk_sh(dev, N * 32u), ob_h = mk_sh(dev, N * 32u);
        uint32_t *ty = (uint32_t *)tb.contents;
        float *vv = (float *)vb.contents, *mm = (float *)mb.contents;
        for (uint32_t i = 0u; i < N; i++) {
            ty[i] = i % 5u;
            float *v = vv + i * 4u, *m = mm + i * 8u;
            if (ty[i] == BM_CIRCUIT_DEV_DIODE) {
                v[0] = -1.0f + 2.0f * (float)rng_u01(&rng);
                v[1] = 0.5f;
                v[2] = v[3] = 0.0f;
                m[0] = 1e-13f;
                m[1] = 0.02585f;
                m[2] = 1e-12f;
                m[3] = 0.8f;
                m[4] = 1e-12f;
                m[5] = 0.7f;
                m[6] = 0.5f;
                m[7] = 1e-11f;
            } else if (ty[i] == BM_CIRCUIT_DEV_NMOS ||
                       ty[i] == BM_CIRCUIT_DEV_PMOS) {
                v[0] = -0.5f + 2.2f * (float)rng_u01(&rng);
                v[1] = -0.5f + 2.2f * (float)rng_u01(&rng);
                v[2] = 0.0f;
                v[3] = -0.3f + 0.6f * (float)rng_u01(&rng);
                m[0] = 3e-4f;
                m[1] = 0.5f;
                m[2] = 0.05f;
                m[3] = 0.35f;
                m[4] = 0.7f;
                m[5] = 0.035f;
                m[6] = 1e-13f;
                m[7] = 1e-12f;
            } else {
                v[0] = 1.2f;
                v[1] = -0.2f + 0.9f * (float)rng_u01(&rng);
                v[2] = 0.0f;
                v[3] = 0.0f;
                m[0] = 1e-14f;
                m[1] = 100.0f;
                m[2] = 2.0f;
                m[3] = 0.02585f;
                m[4] = 50.0f;
                m[5] = 0.8f;
                m[6] = 1e-12f;
                m[7] = 5e-13f;
            }
        }
        bm_circuit_device_params dp = {N, 0u, 0u};
        bm_circuit_info ic, ig, ih;
        CHECK(bm_gpu_circuit_device_eval_f32(ecpu, (__bridge void *)tb,
                                             (__bridge void *)vb,
                                             (__bridge void *)mb,
                                             (__bridge void *)ob_c, &dp, &ic) == BM_OK,
              "hw dev CPU");
        CHECK(bm_gpu_circuit_device_eval_f32(egpu, (__bridge void *)tb,
                                             (__bridge void *)vb,
                                             (__bridge void *)mb,
                                             (__bridge void *)ob_g, &dp, &ig) == BM_OK,
              "hw dev GPU");
        CHECK(bm_gpu_circuit_device_eval_f32(ehet, (__bridge void *)tb,
                                             (__bridge void *)vb,
                                             (__bridge void *)mb,
                                             (__bridge void *)ob_h, &dp, &ih) == BM_OK,
              "hw dev HETERO");
        CHECK(rel_l2_ff((const float *)ob_g.contents,
                        (const float *)ob_c.contents, N * 8u) < 1e-5,
              "hw dev GPU vs CPU");
        CHECK(rel_l2_ff((const float *)ob_h.contents,
                        (const float *)ob_c.contents, N * 8u) < 1e-5,
              "hw dev HET vs CPU");
        CHECK(ih.gpu_items > 0u && ih.cpu_items > 0u &&
                  ih.gpu_items + ih.cpu_items == N,
              "hw dev HET split (%u + %u)", ih.gpu_items, ih.cpu_items);
    }

    // 2 & 3 & 4. DC Solve, Transient (TR-BDF2 & BE), and AC Sweep across ALL
    //            MNA kernel tiers: N_mna = 4, 16, 17, 24, 32, 33, 48!
    const uint32_t mnas[7] = {4u, 16u, 17u, 24u, 32u, 33u, 48u};
    for (int ti = 0; ti < 7; ti++) {
        const uint32_t n = mnas[ti];
        const uint32_t nc = 64u;
        const uint32_t nnl = (n >= 16u) ? 8u : 3u;
        id<MTLBuffer> gb = mk_sh(dev, nc * n * n * 4u);
        id<MTLBuffer> cb = mk_sh(dev, nc * n * n * 4u);
        id<MTLBuffer> ib = mk_sh(dev, nc * n * 4u);
        id<MTLBuffer> tpb = mk_sh(dev, nnl * sizeof(bm_circuit_nl_topo));
        id<MTLBuffer> npb = mk_sh(dev, nc * nnl * 32u);
        id<MTLBuffer> vc = mk_sh(dev, nc * n * 4u);
        id<MTLBuffer> vg = mk_sh(dev, nc * n * 4u);
        id<MTLBuffer> vh = mk_sh(dev, nc * n * 4u);

        build_pvt_batch(nc, n, nnl, 0x150B00ull + (uint64_t)ti,
                        (float *)gb.contents, (float *)cb.contents,
                        (float *)ib.contents, (bm_circuit_nl_topo *)tpb.contents,
                        (float *)npb.contents);

        // DC solve parity across CPU, GPU, HETERO.
        bm_circuit_dc_params dcp = {
            nc, n, nnl, n, 40u, 1e-5f, 1e-5f, 2.0f, 0u,
            BM_CIRCUIT_FLAG_SHARED_TOPO | BM_CIRCUIT_FLAG_PNJLIM};
        bm_circuit_info ic, ig, ih;
        CHECK(bm_gpu_circuit_dc_solve_f32(ecpu, (__bridge void *)gb,
                                          (__bridge void *)ib,
                                          (__bridge void *)tpb,
                                          (__bridge void *)npb, NULL,
                                          (__bridge void *)vc, &dcp, &ic) == BM_OK,
              "dc CPU n=%u", n);
        CHECK(bm_gpu_circuit_dc_solve_f32(egpu, (__bridge void *)gb,
                                          (__bridge void *)ib,
                                          (__bridge void *)tpb,
                                          (__bridge void *)npb, NULL,
                                          (__bridge void *)vg, &dcp, &ig) == BM_OK,
              "dc GPU n=%u", n);
        CHECK(bm_gpu_circuit_dc_solve_f32(ehet, (__bridge void *)gb,
                                          (__bridge void *)ib,
                                          (__bridge void *)tpb,
                                          (__bridge void *)npb, NULL,
                                          (__bridge void *)vh, &dcp, &ih) == BM_OK,
              "dc HET n=%u", n);
        const double dg = rel_l2_ff((const float *)vg.contents,
                                    (const float *)vc.contents, nc * n);
        const double dh = rel_l2_ff((const float *)vh.contents,
                                    (const float *)vc.contents, nc * n);
        CHECK(dg < 1e-5 && dh < 1e-5,
              "dc parity n=%u gpu=%.3e het=%.3e", n, dg, dh);

        // Transient TR-BDF2 & BE parity (with u_ac and probe_out).
        const uint32_t steps = 16u;
        id<MTLBuffer> uac = mk_sh(dev, nc * n * 4u);
        id<MTLBuffer> x0b = mk_sh(dev, nc * n * 4u);
        id<MTLBuffer> prc = mk_sh(dev, nc * steps * 4u);
        id<MTLBuffer> prg = mk_sh(dev, nc * steps * 4u);
        id<MTLBuffer> prh = mk_sh(dev, nc * steps * 4u);
        for (uint32_t k = 0u; k < nc * n; k++) {
            ((float *)uac.contents)[k] = 1e-4f * sinf((float)k);
            ((float *)x0b.contents)[k] = ((const float *)vc.contents)[k];
        }
        bm_circuit_transient_params trp = {
            nc, n, nnl, steps, BM_CIRCUIT_INTEG_TRBDF2, 5e-3f, 50.0f, 0.2f, 20u,
            1e-5f, 1e-5f, 2.0f, n - 1u, 0u, BM_CIRCUIT_FLAG_SHARED_TOPO};
        CHECK(bm_gpu_circuit_transient_f32(
                  ecpu, (__bridge void *)gb, (__bridge void *)cb,
                  (__bridge void *)ib, (__bridge void *)uac,
                  (__bridge void *)tpb, (__bridge void *)npb,
                  (__bridge void *)x0b, (__bridge void *)vc,
                  (__bridge void *)prc, &trp, &ic) == BM_OK,
              "tr CPU n=%u", n);
        CHECK(bm_gpu_circuit_transient_f32(
                  egpu, (__bridge void *)gb, (__bridge void *)cb,
                  (__bridge void *)ib, (__bridge void *)uac,
                  (__bridge void *)tpb, (__bridge void *)npb,
                  (__bridge void *)x0b, (__bridge void *)vg,
                  (__bridge void *)prg, &trp, &ig) == BM_OK,
              "tr GPU n=%u", n);
        CHECK(bm_gpu_circuit_transient_f32(
                  ehet, (__bridge void *)gb, (__bridge void *)cb,
                  (__bridge void *)ib, (__bridge void *)uac,
                  (__bridge void *)tpb, (__bridge void *)npb,
                  (__bridge void *)x0b, (__bridge void *)vh,
                  (__bridge void *)prh, &trp, &ih) == BM_OK,
              "tr HET n=%u", n);
        CHECK(rel_l2_ff((const float *)vg.contents, (const float *)vc.contents,
                        nc * n) < 1e-4,
              "tr GPU x n=%u rel=%.3e", n,
              rel_l2_ff((const float *)vg.contents, (const float *)vc.contents,
                        nc * n));
        CHECK(rel_l2_ff((const float *)prg.contents,
                        (const float *)prc.contents, nc * steps) < 1e-4,
              "tr GPU probe n=%u", n);
        CHECK(rel_l2_ff((const float *)vh.contents, (const float *)vc.contents,
                        nc * n) < 1e-4,
              "tr HET x n=%u", n);

        // AC sweep parity (with bode_out & UNWRAP_PHASE).
        const uint32_t nf = 16u;
        id<MTLBuffer> irb = mk_sh(dev, nc * n * 8u);
        id<MTLBuffer> frb = mk_sh(dev, nf * 4u);
        id<MTLBuffer> avc = mk_sh(dev, nc * nf * n * 8u);
        id<MTLBuffer> avg = mk_sh(dev, nc * nf * n * 8u);
        id<MTLBuffer> avh = mk_sh(dev, nc * nf * n * 8u);
        id<MTLBuffer> boc = mk_sh(dev, nc * nf * 8u);
        id<MTLBuffer> bog = mk_sh(dev, nc * nf * 8u);
        id<MTLBuffer> boh = mk_sh(dev, nc * nf * 8u);
        for (uint32_t k = 0u; k < nc * n; k++) {
            ((float *)irb.contents)[2u * k] = ((const float *)ib.contents)[k];
            ((float *)irb.contents)[2u * k + 1u] = 0.1f * ((const float *)ib.contents)[k];
        }
        for (uint32_t k = 0u; k < nf; k++) {
            ((float *)frb.contents)[k] = 10.0f * powf(10.0f, 3.0f * (float)k / (float)nf);
        }
        bm_circuit_ac_params acp = {nc, nf, n, n - 1u, 0u,
                                    BM_CIRCUIT_FLAG_UNWRAP_PHASE};
        CHECK(bm_gpu_circuit_ac_sweep_f32(ecpu, (__bridge void *)gb,
                                          (__bridge void *)cb,
                                          (__bridge void *)irb,
                                          (__bridge void *)frb,
                                          (__bridge void *)avc,
                                          (__bridge void *)boc, &acp, &ic) == BM_OK,
              "ac CPU n=%u", n);
        CHECK(bm_gpu_circuit_ac_sweep_f32(egpu, (__bridge void *)gb,
                                          (__bridge void *)cb,
                                          (__bridge void *)irb,
                                          (__bridge void *)frb,
                                          (__bridge void *)avg,
                                          (__bridge void *)bog, &acp, &ig) == BM_OK,
              "ac GPU n=%u", n);
        CHECK(bm_gpu_circuit_ac_sweep_f32(ehet, (__bridge void *)gb,
                                          (__bridge void *)cb,
                                          (__bridge void *)irb,
                                          (__bridge void *)frb,
                                          (__bridge void *)avh,
                                          (__bridge void *)boh, &acp, &ih) == BM_OK,
              "ac HET n=%u", n);
        CHECK(rel_l2_ff((const float *)avg.contents,
                        (const float *)avc.contents, nc * nf * n * 2u) < 1e-5,
              "ac GPU V n=%u rel=%.3e", n,
              rel_l2_ff((const float *)avg.contents,
                        (const float *)avc.contents, nc * nf * n * 2u));
        CHECK(rel_l2_ff((const float *)bog.contents,
                        (const float *)boc.contents, nc * nf * 2u) < 1e-4,
              "ac GPU bode n=%u", n);
        CHECK(rel_l2_ff((const float *)avh.contents,
                        (const float *)avc.contents, nc * nf * n * 2u) < 1e-5,
              "ac HET V n=%u", n);
    }

    // 5. PDN parity: Jacobi, Chebyshev, FIXED_ITERS, DC & BDF2 transient!
    {
        const uint32_t ny = 64u, nx = 64u, n = ny * nx;
        id<MTLBuffer> gxb = mk_sh(dev, n * 4u), gyb = mk_sh(dev, n * 4u),
                      gtb = mk_sh(dev, n * 4u), vtb = mk_sh(dev, n * 4u),
                      ilb = mk_sh(dev, n * 4u), cnb = mk_sh(dev, n * 4u),
                      vpb = mk_sh(dev, n * 4u), vp2b = mk_sh(dev, n * 4u),
                      voc = mk_sh(dev, n * 4u), vog = mk_sh(dev, n * 4u);
        build_pdn_grid(ny, nx, 0x150C01ull, +1, (float *)gxb.contents,
                       (float *)gyb.contents, (float *)gtb.contents,
                       (float *)vtb.contents, (float *)ilb.contents,
                       (float *)cnb.contents, (float *)vpb.contents,
                       (float *)vp2b.contents);
        for (int mode = 0; mode < 3; mode++) {
            bm_circuit_pdn_params pp = {
                ny, nx, 400u, 1e-5f, (mode == 2) ? 1e-2f : 0.0f, 0u,
                (mode == 1) ? BM_CIRCUIT_FLAG_PDN_CHEBYSHEV : 0u};
            bm_circuit_info ic, ig;
            CHECK(bm_gpu_circuit_pdn_solve_f32(
                      ecpu, (__bridge void *)gxb, (__bridge void *)gyb,
                      (__bridge void *)gtb, (__bridge void *)vtb,
                      (__bridge void *)ilb,
                      mode == 2 ? (__bridge void *)cnb : NULL,
                      mode == 2 ? (__bridge void *)vpb : NULL,
                      mode == 2 ? (__bridge void *)vp2b : NULL,
                      (__bridge void *)voc, &pp, &ic) == BM_OK,
                  "pdn CPU m=%d", mode);
            CHECK(bm_gpu_circuit_pdn_solve_f32(
                      egpu, (__bridge void *)gxb, (__bridge void *)gyb,
                      (__bridge void *)gtb, (__bridge void *)vtb,
                      (__bridge void *)ilb,
                      mode == 2 ? (__bridge void *)cnb : NULL,
                      mode == 2 ? (__bridge void *)vpb : NULL,
                      mode == 2 ? (__bridge void *)vp2b : NULL,
                      (__bridge void *)vog, &pp, &ig) == BM_OK,
                  "pdn GPU m=%d", mode);
            const double rel = rel_l2_ff((const float *)vog.contents,
                                         (const float *)voc.contents, n);
            CHECK(rel < 1e-5 && ig.converged_count == 1u,
                  "pdn parity m=%d rel=%.3e it=%u/%u", mode, rel, ig.iters_used,
                  ic.iters_used);
        }
        // Invalid PDN immediately after valid PDN (proves indirect args zeroed!).
        ((float *)gxb.contents)[10] = -1.0f;
        bm_circuit_pdn_params pp = {ny, nx, 50u, 1e-5f, 0.0f, 0u, 0u};
        CHECK(bm_gpu_circuit_pdn_solve_f32(
                  egpu, (__bridge void *)gxb, (__bridge void *)gyb,
                  (__bridge void *)gtb, (__bridge void *)vtb,
                  (__bridge void *)ilb, NULL, NULL, NULL,
                  (__bridge void *)vog, &pp, NULL) == BM_ERR_RANGE,
              "pdn RANGE after valid");
        ((float *)ilb.contents)[n - 1u] = NAN;
        CHECK(bm_gpu_circuit_pdn_solve_f32(
                  egpu, (__bridge void *)gxb, (__bridge void *)gyb,
                  (__bridge void *)gtb, (__bridge void *)vtb,
                  (__bridge void *)ilb, NULL, NULL, NULL,
                  (__bridge void *)vog, &pp, NULL) == BM_ERR_NONFINITE,
              "pdn NONFINITE > RANGE");
    }

    bm_gpu_circuit_free(egpu);
    bm_gpu_circuit_free(ecpu);
    bm_gpu_circuit_free(eauto);
    bm_gpu_circuit_free(ehet);
}

static void test_hw_private_and_errors(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_circuit *egpu = NULL, *ecpu = NULL, *eauto = NULL, *ehet = NULL;
    bm_gpu_circuit_create((__bridge void *)dev, (__bridge void *)q,
                          BM_CIRCUIT_GPU, &egpu, NULL, 0u);
    bm_gpu_circuit_create((__bridge void *)dev, (__bridge void *)q,
                          BM_CIRCUIT_CPU, &ecpu, NULL, 0u);
    bm_gpu_circuit_create((__bridge void *)dev, (__bridge void *)q,
                          BM_CIRCUIT_AUTO, &eauto, NULL, 0u);
    bm_gpu_circuit_create((__bridge void *)dev, (__bridge void *)q,
                          BM_CIRCUIT_HETERO, &ehet, NULL, 0u);

    // 1. Strict MTLStorageModePrivate matrix on ALL 5 pillars:
    //    CPU & HETERO reject with BM_ERR_ARG; GPU & AUTO accept cleanly!
    {
        // Pillar 1: device_eval
        const uint32_t ty[1] = {BM_CIRCUIT_DEV_DIODE};
        const float vv[4] = {0.5f, 0.5f, 0.0f, 0.0f};
        const float mm[8] = {1e-13f, 0.02585f, 1e-12f, 0.8f,
                             1e-12f, 0.7f,     0.5f,   0.0f};
        id<MTLBuffer> tp = copy_to_priv(dev, q, ty, sizeof ty);
        id<MTLBuffer> vp = copy_to_priv(dev, q, vv, sizeof vv);
        id<MTLBuffer> mp = copy_to_priv(dev, q, mm, sizeof mm);
        id<MTLBuffer> op = mk_priv(dev, 32u);
        bm_circuit_device_params dp = {1u, 0u, 0u};
        bm_circuit_info ig;
        CHECK(bm_gpu_circuit_device_eval_f32(ecpu, (__bridge void *)tp,
                                             (__bridge void *)vp,
                                             (__bridge void *)mp,
                                             (__bridge void *)op, &dp, NULL) == BM_ERR_ARG,
              "priv dev CPU reject");
        CHECK(bm_gpu_circuit_device_eval_f32(ehet, (__bridge void *)tp,
                                             (__bridge void *)vp,
                                             (__bridge void *)mp,
                                             (__bridge void *)op, &dp, NULL) == BM_ERR_ARG,
              "priv dev HET reject");
        CHECK(bm_gpu_circuit_device_eval_f32(egpu, (__bridge void *)tp,
                                             (__bridge void *)vp,
                                             (__bridge void *)mp,
                                             (__bridge void *)op, &dp, &ig) == BM_OK,
              "priv dev GPU ok");
        CHECK(bm_gpu_circuit_device_eval_f32(eauto, (__bridge void *)tp,
                                             (__bridge void *)vp,
                                             (__bridge void *)mp,
                                             (__bridge void *)op, &dp, &ig) == BM_OK &&
                  ig.gpu_items == 1u,
              "priv dev AUTO routes GPU");

        // Pillar 2: dc_solve
        const float G[4] = {2.0f, -1.0f, -1.0f, 2.0f}, I0[2] = {1.0f, 2.0f};
        id<MTLBuffer> gp = copy_to_priv(dev, q, G, sizeof G);
        id<MTLBuffer> ip = copy_to_priv(dev, q, I0, sizeof I0);
        id<MTLBuffer> vop = mk_priv(dev, 8u);
        bm_circuit_dc_params dcp = {1u, 2u, 0u, 2u, 10u, 1e-5f, 1e-5f, 2.0f, 0u, 0u};
        CHECK(bm_gpu_circuit_dc_solve_f32(ecpu, (__bridge void *)gp,
                                          (__bridge void *)ip, NULL, NULL, NULL,
                                          (__bridge void *)vop, &dcp, NULL) == BM_ERR_ARG,
              "priv dc CPU reject");
        CHECK(bm_gpu_circuit_dc_solve_f32(ehet, (__bridge void *)gp,
                                          (__bridge void *)ip, NULL, NULL, NULL,
                                          (__bridge void *)vop, &dcp, NULL) == BM_ERR_ARG,
              "priv dc HET reject");
        CHECK(bm_gpu_circuit_dc_solve_f32(eauto, (__bridge void *)gp,
                                          (__bridge void *)ip, NULL, NULL, NULL,
                                          (__bridge void *)vop, &dcp, &ig) == BM_OK &&
                  ig.gpu_items == 1u,
              "priv dc AUTO routes GPU");

        // Pillar 3: transient
        const float C[4] = {1.0f, 0.0f, 0.0f, 1.0f}, x0[2] = {1.0f, 0.0f};
        id<MTLBuffer> cp = copy_to_priv(dev, q, C, sizeof C);
        id<MTLBuffer> x0p = copy_to_priv(dev, q, x0, sizeof x0);
        bm_circuit_transient_params trp = {1u, 2u, 0u, 4u, BM_CIRCUIT_INTEG_TRBDF2,
                                           0.1f, 0.0f, 0.0f, 10u, 1e-5f, 1e-5f,
                                           2.0f, 0u, 0u, 0u};
        CHECK(bm_gpu_circuit_transient_f32(ecpu, (__bridge void *)gp,
                                           (__bridge void *)cp,
                                           (__bridge void *)ip, NULL, NULL, NULL,
                                           (__bridge void *)x0p,
                                           (__bridge void *)vop, NULL, &trp, NULL) == BM_ERR_ARG,
              "priv tr CPU reject");
        CHECK(bm_gpu_circuit_transient_f32(ehet, (__bridge void *)gp,
                                           (__bridge void *)cp,
                                           (__bridge void *)ip, NULL, NULL, NULL,
                                           (__bridge void *)x0p,
                                           (__bridge void *)vop, NULL, &trp, NULL) == BM_ERR_ARG,
              "priv tr HET reject");
        CHECK(bm_gpu_circuit_transient_f32(eauto, (__bridge void *)gp,
                                           (__bridge void *)cp,
                                           (__bridge void *)ip, NULL, NULL, NULL,
                                           (__bridge void *)x0p,
                                           (__bridge void *)vop, NULL, &trp, &ig) == BM_OK,
              "priv tr AUTO ok");

        // Pillar 4: ac_sweep
        const float Ir[4] = {1.0f, 0.0f, 0.0f, 1.0f}, fr[2] = {10.0f, 100.0f};
        id<MTLBuffer> irp = copy_to_priv(dev, q, Ir, sizeof Ir);
        id<MTLBuffer> frp = copy_to_priv(dev, q, fr, sizeof fr);
        id<MTLBuffer> avp = mk_priv(dev, 2u * 2u * 8u);
        bm_circuit_ac_params acp = {1u, 2u, 2u, 0u, 0u, 0u};
        CHECK(bm_gpu_circuit_ac_sweep_f32(ecpu, (__bridge void *)gp,
                                          (__bridge void *)cp,
                                          (__bridge void *)irp,
                                          (__bridge void *)frp,
                                          (__bridge void *)avp, NULL, &acp, NULL) == BM_ERR_ARG,
              "priv ac CPU reject");
        CHECK(bm_gpu_circuit_ac_sweep_f32(ehet, (__bridge void *)gp,
                                          (__bridge void *)cp,
                                          (__bridge void *)irp,
                                          (__bridge void *)frp,
                                          (__bridge void *)avp, NULL, &acp, NULL) == BM_ERR_ARG,
              "priv ac HET reject");
        CHECK(bm_gpu_circuit_ac_sweep_f32(eauto, (__bridge void *)gp,
                                          (__bridge void *)cp,
                                          (__bridge void *)irp,
                                          (__bridge void *)frp,
                                          (__bridge void *)avp, NULL, &acp, &ig) == BM_OK,
              "priv ac AUTO ok");

        // Pillar 5: pdn_solve
        const float ones[4] = {1, 1, 1, 1}, z4[4] = {0, 0, 0, 0};
        id<MTLBuffer> gxp = copy_to_priv(dev, q, ones, sizeof ones);
        id<MTLBuffer> gyp = copy_to_priv(dev, q, ones, sizeof ones);
        id<MTLBuffer> gtp = copy_to_priv(dev, q, ones, sizeof ones);
        id<MTLBuffer> vtp = copy_to_priv(dev, q, ones, sizeof ones);
        id<MTLBuffer> ilp = copy_to_priv(dev, q, z4, sizeof z4);
        id<MTLBuffer> pop = mk_priv(dev, 16u);
        bm_circuit_pdn_params pp = {2u, 2u, 20u, 1e-5f, 0.0f, 0u, 0u};
        CHECK(bm_gpu_circuit_pdn_solve_f32(ecpu, (__bridge void *)gxp,
                                           (__bridge void *)gyp,
                                           (__bridge void *)gtp,
                                           (__bridge void *)vtp,
                                           (__bridge void *)ilp, NULL, NULL, NULL,
                                           (__bridge void *)pop, &pp, NULL) == BM_ERR_ARG,
              "priv pdn CPU reject");
        CHECK(bm_gpu_circuit_pdn_solve_f32(ehet, (__bridge void *)gxp,
                                           (__bridge void *)gyp,
                                           (__bridge void *)gtp,
                                           (__bridge void *)vtp,
                                           (__bridge void *)ilp, NULL, NULL, NULL,
                                           (__bridge void *)pop, &pp, NULL) == BM_ERR_ARG,
              "priv pdn HET reject");
        CHECK(bm_gpu_circuit_pdn_solve_f32(eauto, (__bridge void *)gxp,
                                           (__bridge void *)gyp,
                                           (__bridge void *)gtp,
                                           (__bridge void *)vtp,
                                           (__bridge void *)ilp, NULL, NULL, NULL,
                                           (__bridge void *)pop, &pp, &ig) == BM_OK,
              "priv pdn AUTO ok");
        float pout[4];
        copy_from_priv(dev, q, pop, pout, sizeof pout);
        for (int k = 0; k < 4; k++) CHECK(fabsf(pout[k] - 1.0f) < 1e-5f, "priv pdn out");
    }

    // 2. Overflow-proof full-range [1e-35f, 3e38f] complex AC summary & info parity!
    {
        const float scales[2] = {1.0e-35f, 2.0e38f};
        for (int si = 0; si < 2; si++) {
            const float G[4] = {1.0f, 0.0f, 0.0f, 1.0f};
            const float C[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            const float Ir[4] = {scales[si], scales[si], scales[si], 0.0f};
            const float fr[1] = {1.0f};
            id<MTLBuffer> gb = mk_sh(dev, 16u), cb = mk_sh(dev, 16u),
                          ib = mk_sh(dev, 16u), fb = mk_sh(dev, 4u),
                          voc = mk_sh(dev, 16u), vog = mk_sh(dev, 16u);
            memcpy(gb.contents, G, 16u);
            memcpy(cb.contents, C, 16u);
            memcpy(ib.contents, Ir, 16u);
            memcpy(fb.contents, fr, 4u);
            bm_circuit_ac_params ap = {1u, 1u, 2u, 0u, 0u, 0u};
            bm_circuit_info ic, ig;
            CHECK(bm_gpu_circuit_ac_sweep_f32(ecpu, (__bridge void *)gb,
                                              (__bridge void *)cb,
                                              (__bridge void *)ib,
                                              (__bridge void *)fb,
                                              (__bridge void *)voc, NULL, &ap,
                                              &ic) == BM_OK,
                  "full-range CPU si=%d", si);
            CHECK(bm_gpu_circuit_ac_sweep_f32(egpu, (__bridge void *)gb,
                                              (__bridge void *)cb,
                                              (__bridge void *)ib,
                                              (__bridge void *)fb,
                                              (__bridge void *)vog, NULL, &ap,
                                              &ig) == BM_OK,
                  "full-range GPU si=%d", si);
            CHECK(fabs(ig.output_peak - ic.output_peak) / ic.output_peak < 1e-5 &&
                      fabs(ig.output_rms - ic.output_rms) / ic.output_rms < 1e-5,
                  "full-range summary si=%d cpu=(%.3e,%.3e) gpu=(%.3e,%.3e)", si,
                  ic.output_rms, ic.output_peak, ig.output_rms, ig.output_peak);
        }
    }

    // 3. Cross-split HETERO NONFINITE > RANGE priority (GPU half RANGE, CPU half NONFINITE & vice versa)!
    {
        const uint32_t N = 256u;
        id<MTLBuffer> tb = mk_sh(dev, N * 4u), vb = mk_sh(dev, N * 16u),
                      mb = mk_sh(dev, N * 32u), ob = mk_sh(dev, N * 32u);
        uint32_t *ty = (uint32_t *)tb.contents;
        float *vv = (float *)vb.contents, *mm = (float *)mb.contents;
        for (uint32_t i = 0u; i < N; i++) {
            ty[i] = BM_CIRCUIT_DEV_DIODE;
            vv[i * 4] = 0.4f;
            vv[i * 4 + 1] = vv[i * 4 + 2] = vv[i * 4 + 3] = 0.0f;
            float *m = mm + i * 8u;
            m[0] = 1e-13f; m[1] = 0.02585f; m[2] = 1e-12f; m[3] = 0.8f;
            m[4] = 1e-12f; m[5] = 0.7f;     m[6] = 0.5f;   m[7] = 0.0f;
        }
        bm_gpu_circuit_set_split(ehet, 0.5f);
        ty[0] = 77u;              // GPU half: RANGE
        vv[(N - 1u) * 4u] = NAN;  // CPU half: NONFINITE
        bm_circuit_device_params dp = {N, 0u, 0u};
        CHECK(bm_gpu_circuit_device_eval_f32(ehet, (__bridge void *)tb,
                                             (__bridge void *)vb,
                                             (__bridge void *)mb,
                                             (__bridge void *)ob, &dp, NULL) == BM_ERR_NONFINITE,
              "HET cross-split GPU=RANGE CPU=NF -> NF");
        CHECK(bm_gpu_circuit_device_eval_f32(egpu, (__bridge void *)tb,
                                             (__bridge void *)vb,
                                             (__bridge void *)mb,
                                             (__bridge void *)ob, &dp, NULL) == BM_ERR_NONFINITE,
              "GPU RANGE+NF -> NF");
        ty[0] = BM_CIRCUIT_DEV_DIODE;
        vv[(N - 1u) * 4u] = 0.4f;
        vv[0] = INFINITY;         // GPU half: NONFINITE
        ty[N - 1u] = 77u;         // CPU half: RANGE
        CHECK(bm_gpu_circuit_device_eval_f32(ehet, (__bridge void *)tb,
                                             (__bridge void *)vb,
                                             (__bridge void *)mb,
                                             (__bridge void *)ob, &dp, NULL) == BM_ERR_NONFINITE,
              "HET cross-split GPU=NF CPU=RANGE -> NF");
        bm_gpu_circuit_set_split(ehet, 0.0f);
    }

    // 4. Tiny u_sub MOSFET (no 0/0 NaN), 2^127 pivot LU (no G16 FTZ zeroing),
    //    and BM_CIRCUIT_FLAG_PNJLIM transient parity across ALL 4 MNA tiers!
    {
        // (a) Tiny u_sub = 1e-35f on GPU & HETERO
        const uint32_t N = 16u;
        id<MTLBuffer> tb = mk_sh(dev, N * 4u), vb = mk_sh(dev, N * 16u),
                      mb = mk_sh(dev, N * 32u), og = mk_sh(dev, N * 32u);
        uint32_t *ty = (uint32_t *)tb.contents;
        float *vv = (float *)vb.contents, *mm = (float *)mb.contents;
        for (uint32_t i = 0u; i < N; i++) {
            ty[i] = (i & 1u) ? BM_CIRCUIT_DEV_PMOS : BM_CIRCUIT_DEV_NMOS;
            const float s = (i & 1u) ? -1.0f : 1.0f;
            vv[i * 4 + 0] = -s * 1.0f;
            vv[i * 4 + 1] = s * 0.5f;
            vv[i * 4 + 2] = 0.0f;
            vv[i * 4 + 3] = 0.0f;
            float *p = mm + i * 8u;
            p[0] = 3e-4f; p[1] = 0.5f; p[2] = 0.05f; p[3] = 0.3f;
            p[4] = 0.7f; p[5] = 1.0e-35f; p[6] = 1.0e-13f; p[7] = 1e-12f;
        }
        bm_circuit_device_params dp = {N, 0u, 0u};
        CHECK(bm_gpu_circuit_device_eval_f32(egpu, (__bridge void *)tb,
                                             (__bridge void *)vb,
                                             (__bridge void *)mb,
                                             (__bridge void *)og, &dp, NULL) == BM_OK,
              "GPU MOSFET tiny u_sub=1e-35");
        const float *go = (const float *)og.contents;
        for (uint32_t i = 0u; i < N; i++) {
            CHECK(isfinite(go[i * 8u + 4]) && isfinite(go[i * 8u + 5]) &&
                      fabsf(go[i * 8u + 6] - 1.0e-13f) < 1e-19f,
                  "GPU MOSFET tiny u_sub Meyer caps i=%u", i);
        }

        // (b) 2^127 pivot LU (1/pivot = 2^-127 subnormal!) across all 4 tiers:
        //     sg16 (n=4), sg24 (n=20), sg32 (n=28), tg48 (n=40)
        const uint32_t tiers[4] = {4u, 20u, 28u, 40u};
        const float P = ldexpf(1.0f, 127);
        const float H = ldexpf(1.0f, 126);
        const float Q = P + H;
        for (int ti = 0; ti < 4; ti++) {
            const uint32_t n = tiers[ti];
            id<MTLBuffer> gb = mk_sh(dev, n * n * 4u);
            id<MTLBuffer> ib = mk_sh(dev, n * 4u);
            id<MTLBuffer> vg = mk_sh(dev, n * 4u);
            memset(gb.contents, 0, n * n * 4u);
            float *gp = (float *)gb.contents, *ip = (float *)ib.contents;
            for (uint32_t r = 0u; r < n; r++) {
                gp[r * n + r] = P;
                if (r > 0u) gp[r * n + 0u] = H;
                ip[r] = (r == 0u) ? P : Q;
            }
            bm_circuit_dc_params dcp = {1u, n, 0u, n, 10u, 1e-5f, 1e-5f, 2.0f, 0u, 0u};
            CHECK(bm_gpu_circuit_dc_solve_f32(egpu, (__bridge void *)gb,
                                              (__bridge void *)ib, NULL, NULL,
                                              NULL, (__bridge void *)vg, &dcp,
                                              NULL) == BM_OK,
                  "GPU DC 2^127 pivot n=%u", n);
            const float *vo = (const float *)vg.contents;
            for (uint32_t r = 0u; r < n; r++) {
                CHECK(fabsf(vo[r] - 1.0f) < 1e-5f,
                      "GPU DC 2^127 n=%u v[%u]=%.6f", n, r, vo[r]);
            }

            // (c) Transient with BM_CIRCUIT_FLAG_PNJLIM (diodes + NPN BJTs) across all 4 tiers!
            const uint32_t nc = 8u, nnl = 4u, steps = 8u;
            id<MTLBuffer> tg = mk_sh(dev, nc * n * n * 4u);
            id<MTLBuffer> tc = mk_sh(dev, nc * n * n * 4u);
            id<MTLBuffer> ti_b = mk_sh(dev, nc * n * 4u);
            id<MTLBuffer> tt = mk_sh(dev, nnl * sizeof(bm_circuit_nl_topo));
            id<MTLBuffer> tp = mk_sh(dev, nc * nnl * 32u);
            id<MTLBuffer> tx0 = mk_sh(dev, nc * n * 4u);
            id<MTLBuffer> txc = mk_sh(dev, nc * n * 4u);
            id<MTLBuffer> txg = mk_sh(dev, nc * n * 4u);
            id<MTLBuffer> txh = mk_sh(dev, nc * n * 4u);
            build_pvt_batch(nc, n, nnl, 0x941100ull + (uint64_t)ti,
                            (float *)tg.contents, (float *)tc.contents,
                            (float *)ti_b.contents,
                            (bm_circuit_nl_topo *)tt.contents,
                            (float *)tp.contents);
            // Make device 0 a stiff forward-biased diode and device 1 an NPN BJT.
            bm_circuit_nl_topo *top = (bm_circuit_nl_topo *)tt.contents;
            top[0] = (bm_circuit_nl_topo){BM_CIRCUIT_DEV_DIODE, 0, 1, -1, -1};
            top[1] = (bm_circuit_nl_topo){BM_CIRCUIT_DEV_NPN, 0, 1, 2, -1};
            for (uint32_t c = 0u; c < nc; c++) {
                float *md = (float *)tp.contents + (size_t)c * nnl * 8u;
                md[0] = 1e-13f; md[1] = 0.02585f; md[2] = 1e-9f; md[3] = 0.85f;
                md[4] = 0.0f;   md[5] = 0.7f;     md[6] = 0.5f;  md[7] = 0.0f;
                float *mb_ = md + 8u;
                mb_[0] = 1e-14f; mb_[1] = 100.0f; mb_[2] = 2.0f; mb_[3] = 0.02585f;
                mb_[4] = 60.0f;  mb_[5] = 0.85f;  mb_[6] = 1e-9f; mb_[7] = 0.0f;
            }
            memset(tx0.contents, 0, nc * n * 4u);
            bm_circuit_transient_params trp = {
                nc, n, nnl, steps, BM_CIRCUIT_INTEG_TRBDF2, 1e-2f, 0.0f, 0.0f,
                30u, 1e-5f, 1e-5f, 2.0f, 1u, 0u,
                BM_CIRCUIT_FLAG_SHARED_TOPO | BM_CIRCUIT_FLAG_PNJLIM};
            bm_circuit_info ic, ig, ih;
            CHECK(bm_gpu_circuit_transient_f32(
                      ecpu, (__bridge void *)tg, (__bridge void *)tc,
                      (__bridge void *)ti_b, NULL, (__bridge void *)tt,
                      (__bridge void *)tp, (__bridge void *)tx0,
                      (__bridge void *)txc, NULL, &trp, &ic) == BM_OK,
                  "tr PNJLIM CPU n=%u", n);
            CHECK(bm_gpu_circuit_transient_f32(
                      egpu, (__bridge void *)tg, (__bridge void *)tc,
                      (__bridge void *)ti_b, NULL, (__bridge void *)tt,
                      (__bridge void *)tp, (__bridge void *)tx0,
                      (__bridge void *)txg, NULL, &trp, &ig) == BM_OK,
                  "tr PNJLIM GPU n=%u", n);
            CHECK(bm_gpu_circuit_transient_f32(
                      ehet, (__bridge void *)tg, (__bridge void *)tc,
                      (__bridge void *)ti_b, NULL, (__bridge void *)tt,
                      (__bridge void *)tp, (__bridge void *)tx0,
                      (__bridge void *)txh, NULL, &trp, &ih) == BM_OK,
                  "tr PNJLIM HET n=%u", n);
            CHECK(ig.converged_count == nc && ic.converged_count == nc &&
                      ih.converged_count == nc,
                  "tr PNJLIM conv n=%u (%u/%u/%u)", n, ic.converged_count,
                  ig.converged_count, ih.converged_count);
            CHECK(rel_l2_ff((const float *)txg.contents,
                            (const float *)txc.contents, nc * n) < 1e-4 &&
                      rel_l2_ff((const float *)txh.contents,
                                (const float *)txc.contents, nc * n) < 1e-4,
                  "tr PNJLIM parity n=%u gpu=%.3e het=%.3e", n,
                  rel_l2_ff((const float *)txg.contents,
                            (const float *)txc.contents, nc * n),
                  rel_l2_ff((const float *)txh.contents,
                            (const float *)txc.contents, nc * n));
        }
    }

    bm_gpu_circuit_free(egpu);
    bm_gpu_circuit_free(ecpu);
    bm_gpu_circuit_free(eauto);
    bm_gpu_circuit_free(ehet);
}

static void fill_canary(id<MTLBuffer> b, size_t off, size_t len)
{
    memset(b.contents, 0xA5, b.length);
    (void)off;
    (void)len;
}

static int check_canary(id<MTLBuffer> b, size_t off, size_t len)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5) return 0;
    }
    for (size_t i = off + len; i < b.length; i++) {
        if (p[i] != 0xA5) return 0;
    }
    return 1;
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q)
{
    bm_gpu_circuit *eng = NULL;
    CHECK(bm_gpu_circuit_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CIRCUIT_GPU, &eng, NULL, 0u) == BM_OK,
          "encode create");
    const size_t off4 = 4u;
    const size_t pad = 32u;

    // Prepare all 5 op inputs at off4 = 4u with 0xA5 guard bytes before & after!
    // Op 1: device_eval (N = 16)
    const uint32_t nd = 16u;
    id<MTLBuffer> d_ty = mk_sh(dev, off4 + nd * 4u + pad);
    id<MTLBuffer> d_v = mk_sh(dev, off4 + nd * 16u + pad);
    id<MTLBuffer> d_m = mk_sh(dev, off4 + nd * 32u + pad);
    id<MTLBuffer> d_o = mk_sh(dev, off4 + nd * 32u + pad);
    id<MTLBuffer> d_s = mk_sh(dev, off4 + 16u + pad);
    fill_canary(d_o, off4, nd * 32u);
    fill_canary(d_s, off4, 16u);
    uint32_t *ty_p = (uint32_t *)((uint8_t *)d_ty.contents + off4);
    float *dv_p = (float *)((uint8_t *)d_v.contents + off4);
    float *dm_p = (float *)((uint8_t *)d_m.contents + off4);
    for (uint32_t i = 0u; i < nd; i++) {
        ty_p[i] = i % 5u;
        dv_p[i * 4 + 0] = 0.6f;
        dv_p[i * 4 + 1] = 0.8f;
        dv_p[i * 4 + 2] = 0.0f;
        dv_p[i * 4 + 3] = -0.1f;
        float *m = dm_p + i * 8u;
        if (ty_p[i] == BM_CIRCUIT_DEV_DIODE) {
            m[0]=1e-13f; m[1]=0.02585f; m[2]=1e-12f; m[3]=0.8f;
            m[4]=1e-12f; m[5]=0.7f; m[6]=0.5f; m[7]=0.0f;
        } else if (ty_p[i] <= BM_CIRCUIT_DEV_PMOS) {
            m[0]=3e-4f; m[1]=0.5f; m[2]=0.05f; m[3]=0.3f;
            m[4]=0.7f; m[5]=0.035f; m[6]=1e-13f; m[7]=1e-12f;
        } else {
            m[0]=1e-14f; m[1]=100.0f; m[2]=2.0f; m[3]=0.02585f;
            m[4]=50.0f; m[5]=0.8f; m[6]=1e-12f; m[7]=0.0f;
        }
    }

    // Op 2, 3, 4: shared small batch (nc = 8, n = 8, nnl = 4)
    const uint32_t nc = 8u, n = 8u, nnl = 4u, steps = 8u, nf = 8u;
    id<MTLBuffer> g_b = mk_sh(dev, off4 + nc * n * n * 4u + pad);
    id<MTLBuffer> c_b = mk_sh(dev, off4 + nc * n * n * 4u + pad);
    id<MTLBuffer> i_b = mk_sh(dev, off4 + nc * n * 4u + pad);
    id<MTLBuffer> t_b = mk_sh(dev, off4 + nnl * sizeof(bm_circuit_nl_topo) + pad);
    id<MTLBuffer> p_b = mk_sh(dev, off4 + nc * nnl * 32u + pad);
    build_pvt_batch(nc, n, nnl, 0xE4C0DEull,
                    (float *)((uint8_t *)g_b.contents + off4),
                    (float *)((uint8_t *)c_b.contents + off4),
                    (float *)((uint8_t *)i_b.contents + off4),
                    (bm_circuit_nl_topo *)((uint8_t *)t_b.contents + off4),
                    (float *)((uint8_t *)p_b.contents + off4));

    id<MTLBuffer> dc_o = mk_sh(dev, off4 + nc * n * 4u + pad);
    id<MTLBuffer> dc_s = mk_sh(dev, off4 + 16u + pad);
    fill_canary(dc_o, off4, nc * n * 4u);
    fill_canary(dc_s, off4, 16u);

    id<MTLBuffer> tr_x0 = mk_sh(dev, off4 + nc * n * 4u + pad);
    memset((uint8_t *)tr_x0.contents + off4, 0, nc * n * 4u);
    id<MTLBuffer> tr_o = mk_sh(dev, off4 + nc * n * 4u + pad);
    id<MTLBuffer> tr_pr = mk_sh(dev, off4 + nc * steps * 4u + pad);
    id<MTLBuffer> tr_s = mk_sh(dev, off4 + 16u + pad);
    fill_canary(tr_o, off4, nc * n * 4u);
    fill_canary(tr_pr, off4, nc * steps * 4u);
    fill_canary(tr_s, off4, 16u);

    id<MTLBuffer> ac_ir = mk_sh(dev, off4 + nc * n * 8u + pad);
    id<MTLBuffer> ac_fr = mk_sh(dev, off4 + nf * 4u + pad);
    id<MTLBuffer> ac_o = mk_sh(dev, off4 + nc * nf * n * 8u + pad);
    id<MTLBuffer> ac_bo = mk_sh(dev, off4 + nc * nf * 8u + pad);
    id<MTLBuffer> ac_s = mk_sh(dev, off4 + 16u + pad);
    fill_canary(ac_o, off4, nc * nf * n * 8u);
    fill_canary(ac_bo, off4, nc * nf * 8u);
    fill_canary(ac_s, off4, 16u);
    for (uint32_t k = 0u; k < nc * n; k++) {
        float *ir = (float *)((uint8_t *)ac_ir.contents + off4);
        ir[2u * k] = ((const float *)((uint8_t *)i_b.contents + off4))[k];
        ir[2u * k + 1u] = 0.0f;
    }
    for (uint32_t k = 0u; k < nf; k++) {
        ((float *)((uint8_t *)ac_fr.contents + off4))[k] = 100.0f * (float)(k + 1u);
    }

    // Op 5: pdn_solve (16x16)
    const uint32_t ny = 16u, nx = 16u, pn = ny * nx;
    id<MTLBuffer> pgx = mk_sh(dev, off4 + pn * 4u + pad);
    id<MTLBuffer> pgy = mk_sh(dev, off4 + pn * 4u + pad);
    id<MTLBuffer> pgt = mk_sh(dev, off4 + pn * 4u + pad);
    id<MTLBuffer> pvt = mk_sh(dev, off4 + pn * 4u + pad);
    id<MTLBuffer> pil = mk_sh(dev, off4 + pn * 4u + pad);
    id<MTLBuffer> pvo = mk_sh(dev, off4 + pn * 4u + pad);
    id<MTLBuffer> psm = mk_sh(dev, off4 + 16u + pad);
    fill_canary(pvo, off4, pn * 4u);
    fill_canary(psm, off4, 16u);
    build_pdn_grid(ny, nx, 0xE4C0DFull, +1,
                   (float *)((uint8_t *)pgx.contents + off4),
                   (float *)((uint8_t *)pgy.contents + off4),
                   (float *)((uint8_t *)pgt.contents + off4),
                   (float *)((uint8_t *)pvt.contents + off4),
                   (float *)((uint8_t *)pil.contents + off4), NULL, NULL, NULL);

    // Encode ALL FIVE operations into ONE SINGLE MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    bm_circuit_device_params dp = {nd, 0u, 0u};
    bm_circuit_dc_params dcp = {nc, n, nnl, n, 40u, 1e-5f, 1e-5f, 2.0f, 0u,
                                BM_CIRCUIT_FLAG_SHARED_TOPO};
    bm_circuit_transient_params trp = {
        nc, n, nnl, steps, BM_CIRCUIT_INTEG_TRBDF2, 5e-3f, 0.0f, 0.0f, 20u,
        1e-5f, 1e-5f, 2.0f, 1u, 0u, BM_CIRCUIT_FLAG_SHARED_TOPO};
    bm_circuit_ac_params acp = {nc, nf, n, 1u, 0u, BM_CIRCUIT_FLAG_UNWRAP_PHASE};
    bm_circuit_pdn_params pp = {ny, nx, 200u, 1e-5f, 0.0f, 0u, 0u};

    CHECK(bm_gpu_circuit_device_eval_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)d_ty, off4,
              (__bridge void *)d_v, off4, (__bridge void *)d_m, off4,
              (__bridge void *)d_o, off4, (__bridge void *)d_s, off4, &dp) == BM_OK,
          "enc 1 dev");
    CHECK(bm_gpu_circuit_dc_solve_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)g_b, off4,
              (__bridge void *)i_b, off4, (__bridge void *)t_b, off4,
              (__bridge void *)p_b, off4, NULL, 0u, (__bridge void *)dc_o, off4,
              (__bridge void *)dc_s, off4, &dcp) == BM_OK,
          "enc 2 dc");
    CHECK(bm_gpu_circuit_transient_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)g_b, off4,
              (__bridge void *)c_b, off4, (__bridge void *)i_b, off4, NULL, 0u,
              (__bridge void *)t_b, off4, (__bridge void *)p_b, off4,
              (__bridge void *)tr_x0, off4, (__bridge void *)tr_o, off4,
              (__bridge void *)tr_pr, off4, (__bridge void *)tr_s, off4,
              &trp) == BM_OK,
          "enc 3 tr");
    CHECK(bm_gpu_circuit_ac_sweep_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)g_b, off4,
              (__bridge void *)c_b, off4, (__bridge void *)ac_ir, off4,
              (__bridge void *)ac_fr, off4, (__bridge void *)ac_o, off4,
              (__bridge void *)ac_bo, off4, (__bridge void *)ac_s, off4,
              &acp) == BM_OK,
          "enc 4 ac");
    CHECK(bm_gpu_circuit_pdn_solve_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)pgx, off4,
              (__bridge void *)pgy, off4, (__bridge void *)pgt, off4,
              (__bridge void *)pvt, off4, (__bridge void *)pil, off4, NULL, 0u,
              NULL, 0u, NULL, 0u, (__bridge void *)pvo, off4,
              (__bridge void *)psm, off4, &pp) == BM_OK,
          "enc 5 pdn");

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB completed");

    // Verify zero canary corruption on ALL output & summary buffers!
    CHECK(check_canary(d_o, off4, nd * 32u) && check_canary(d_s, off4, 16u),
          "dev canaries");
    CHECK(check_canary(dc_o, off4, nc * n * 4u) && check_canary(dc_s, off4, 16u),
          "dc canaries");
    CHECK(check_canary(tr_o, off4, nc * n * 4u) &&
              check_canary(tr_pr, off4, nc * steps * 4u) &&
              check_canary(tr_s, off4, 16u),
          "tr canaries");
    CHECK(check_canary(ac_o, off4, nc * nf * n * 8u) &&
              check_canary(ac_bo, off4, nc * nf * 8u) &&
              check_canary(ac_s, off4, 16u),
          "ac canaries");
    CHECK(check_canary(pvo, off4, pn * 4u) && check_canary(psm, off4, 16u),
          "pdn canaries");

    // Verify all 5 summary status codes == 0.0f and outputs match CPU!
    CHECK(((const float *)((uint8_t *)d_s.contents + off4))[3] == 0.0f, "s1 ok");
    CHECK(((const float *)((uint8_t *)dc_s.contents + off4))[3] == 0.0f, "s2 ok");
    CHECK(((const float *)((uint8_t *)tr_s.contents + off4))[3] == 0.0f, "s3 ok");
    CHECK(((const float *)((uint8_t *)ac_s.contents + off4))[3] == 0.0f, "s4 ok");
    CHECK(((const float *)((uint8_t *)psm.contents + off4))[3] == 0.0f, "s5 ok");

    float *cpu_p = xmalloc(pn * sizeof(float));
    bm_cpu_circuit_pdn_solve_f32(
        (const float *)((uint8_t *)pgx.contents + off4),
        (const float *)((uint8_t *)pgy.contents + off4),
        (const float *)((uint8_t *)pgt.contents + off4),
        (const float *)((uint8_t *)pvt.contents + off4),
        (const float *)((uint8_t *)pil.contents + off4), NULL, NULL, NULL,
        cpu_p, &pp, NULL);
    CHECK(rel_l2_ff((const float *)((uint8_t *)pvo.contents + off4), cpu_p,
                    pn) < 1e-5,
          "enc pdn vs CPU");
    free(cpu_p);
    bm_gpu_circuit_free(eng);
}

typedef struct hw_tsan_arg {
    bm_gpu_circuit *eng;
    id<MTLDevice> dev;
    uint32_t tid;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)varg;
    @autoreleasepool {
        const uint32_t nc = 32u, n = 16u, nnl = 4u;
        id<MTLBuffer> gb = mk_sh(a->dev, nc * n * n * 4u);
        id<MTLBuffer> ib = mk_sh(a->dev, nc * n * 4u);
        id<MTLBuffer> tb = mk_sh(a->dev, nnl * sizeof(bm_circuit_nl_topo));
        id<MTLBuffer> pb = mk_sh(a->dev, nc * nnl * 32u);
        id<MTLBuffer> ob = mk_sh(a->dev, nc * n * 4u);
        build_pvt_batch(nc, n, nnl, 0x77700ull + a->tid, (float *)gb.contents,
                        NULL, (float *)ib.contents,
                        (bm_circuit_nl_topo *)tb.contents, (float *)pb.contents);
        bm_circuit_dc_params dcp = {nc, n, nnl, n, 30u, 1e-5f, 1e-5f, 2.0f, 2u,
                                    BM_CIRCUIT_FLAG_SHARED_TOPO};
        for (int rep = 0; rep < 4; rep++) {
            bm_status st = bm_gpu_circuit_dc_solve_f32(
                a->eng, (__bridge void *)gb, (__bridge void *)ib,
                (__bridge void *)tb, (__bridge void *)pb, NULL,
                (__bridge void *)ob, &dcp, NULL);
            if (st != BM_OK) a->fails++;
        }
    }
    return NULL;
}

static void test_hw_hetero_splits_recal_and_tsan(id<MTLDevice> dev,
                                                 id<MTLCommandQueue> q)
{
    bm_gpu_circuit *ehet = NULL;
    CHECK(bm_gpu_circuit_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CIRCUIT_HETERO, &ehet, NULL, 0u) == BM_OK,
          "recal create");

    // Extreme splits (0.01, 0.50, 0.99) + 66-call adaptive recalibration with info == NULL!
    const uint32_t N = 2048u;
    id<MTLBuffer> tb = mk_sh(dev, N * 4u), vb = mk_sh(dev, N * 16u),
                  mb = mk_sh(dev, N * 32u), ob = mk_sh(dev, N * 32u),
                  refb = mk_sh(dev, N * 32u);
    uint32_t *ty = (uint32_t *)tb.contents;
    float *vv = (float *)vb.contents, *mm = (float *)mb.contents;
    for (uint32_t i = 0u; i < N; i++) {
        ty[i] = BM_CIRCUIT_DEV_NMOS;
        vv[i * 4 + 0] = 1.2f;
        vv[i * 4 + 1] = 1.0f;
        vv[i * 4 + 2] = 0.0f;
        vv[i * 4 + 3] = 0.0f;
        float *m = mm + i * 8u;
        m[0]=3e-4f; m[1]=0.5f; m[2]=0.05f; m[3]=0.3f;
        m[4]=0.7f; m[5]=0.035f; m[6]=1e-13f; m[7]=1e-12f;
    }
    bm_circuit_device_params dp = {N, 0u, 0u};
    bm_cpu_circuit_device_eval_f32(ty, vv, mm, (float *)refb.contents, &dp,
                                   NULL);
    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int s = 0; s < 3; s++) {
        CHECK(bm_gpu_circuit_set_split(ehet, splits[s]) == BM_OK, "set_split");
        bm_circuit_info ih;
        CHECK(bm_gpu_circuit_device_eval_f32(ehet, (__bridge void *)tb,
                                             (__bridge void *)vb,
                                             (__bridge void *)mb,
                                             (__bridge void *)ob, &dp, &ih) == BM_OK,
              "extreme split %.2f", splits[s]);
        CHECK(rel_l2_ff((const float *)ob.contents,
                        (const float *)refb.contents, N * 8u) < 1e-5,
              "extreme split parity %.2f", splits[s]);
    }
    // Restore adaptive mode and run 66 back-to-back calls with info == NULL (exercises 64-call recalibration!).
    CHECK(bm_gpu_circuit_set_split(ehet, 0.0f) == BM_OK, "restore adaptive");
    for (int k = 0; k < 66; k++) {
        CHECK(bm_gpu_circuit_device_eval_f32(ehet, (__bridge void *)tb,
                                             (__bridge void *)vb,
                                             (__bridge void *)mb,
                                             (__bridge void *)ob, &dp, NULL) == BM_OK,
              "recal call %d", k);
    }
    CHECK(rel_l2_ff((const float *)ob.contents, (const float *)refb.contents,
                    N * 8u) < 1e-5,
          "post-recal parity");

    // 4-caller shared-handle concurrent GPU/HETERO TSan stress!
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t t = 0u; t < 4u; t++) {
        args[t].eng = ehet;
        args[t].dev = dev;
        args[t].tid = t;
        args[t].fails = 0;
        pthread_create(&th[t], NULL, hw_tsan_worker, &args[t]);
    }
    for (uint32_t t = 0u; t < 4u; t++) {
        pthread_join(th[t], NULL);
        CHECK(args[t].fails == 0, "HW TSan thread %u fails=%d", t,
              args[t].fails);
    }
    bm_gpu_circuit_free(ehet);
}

int main(int argc, char **argv)
{
    const int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        test_validation();
        test_cpu_device_eval();
        test_cpu_dc_solve();
        test_cpu_transient();
        test_cpu_ac_sweep();
        test_cpu_pdn_solve();
        test_cpu_errors_and_tsan();
        if (g_fails != 0) {
            fprintf(stderr, "test_circuit: %d failures\n", g_fails);
            return 1;
        }
        printf("test_circuit: all CPU checks passed\n");
        return 0;
    }

    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "test_circuit hw: no Metal device\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        if (q == nil) {
            fprintf(stderr, "test_circuit hw: no Metal queue\n");
            return 1;
        }
        test_hw_parity_all_pillars(dev, q);
        test_hw_private_and_errors(dev, q);
        test_hw_single_cb_encode_canaries(dev, q);
        test_hw_hetero_splits_recal_and_tsan(dev, q);
    }
    if (g_fails != 0) {
        fprintf(stderr, "test_circuit hw: %d failures\n", g_fails);
        return 1;
    }
    printf("test_circuit hw: all GPU and HETERO checks passed\n");
    return 0;
}
