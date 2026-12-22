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

#include <baremetal/power.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            g_failures++;                                                      \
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
        const double d = fabs((double)a[i] - (double)b[i]);
        if (d > m) m = d;
    }
    return m;
}

// Deterministic meshed IEEE-style transmission network generator.
typedef struct test_grid {
    uint32_t n;
    uint32_t m;
    uint32_t nnz;
    bm_power_branch *br;
    float *gs, *bs;
    uint32_t *btype;
    uint32_t *row_ptr, *col_idx;
} test_grid;

static void test_grid_free(test_grid *g)
{
    free(g->br);
    free(g->gs);
    free(g->bs);
    free(g->btype);
    free(g->row_ptr);
    free(g->col_idx);
    memset(g, 0, sizeof *g);
}

static void test_grid_build(test_grid *g, uint32_t n, uint64_t seed,
                            int lossless, int with_tx)
{
    memset(g, 0, sizeof *g);
    g->n = n;
    uint64_t st = seed;
    const uint32_t max_m = 3u * n;
    g->br = (bm_power_branch *)calloc(max_m, sizeof(bm_power_branch));
    g->gs = (float *)calloc(n, sizeof(float));
    g->bs = (float *)calloc(n, sizeof(float));
    g->btype = (uint32_t *)calloc(n, sizeof(uint32_t));
    g->row_ptr = (uint32_t *)calloc(n + 1u, sizeof(uint32_t));
    uint32_t m = 0u;

    // Backbone ring for guaranteed biconnectivity.
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t j = (i + 1u) % n;
        const float x = (float)(0.04 + 0.08 * rng_u01(&st));
        const float r = lossless ? 0.0f : (float)(x * (0.10 + 0.15 * rng_u01(&st)));
        const float bsh = (float)(0.01 + 0.03 * rng_u01(&st));
        float tap = 1.0f, shift = 0.0f;
        if (with_tx && (i % 5u == 0u)) {
            tap = (float)(0.95 + 0.10 * rng_u01(&st));
            shift = (float)(-0.08 + 0.16 * rng_u01(&st));
        }
        g->br[m++] = (bm_power_branch){i, j, r, x, bsh, tap, shift, 1.5f};
    }
    // Meshed chords.
    const uint32_t n_chords = n >= 6u ? (n / 2u) : (n >= 4u ? 1u : 0u);
    for (uint32_t c = 0u; c < n_chords && m < max_m; c++) {
        const uint32_t i = (c * 3u) % n;
        const uint32_t stride = 2u + (uint32_t)(rng_next(&st) % (n > 4u ? n - 3u : 1u));
        const uint32_t j = (i + stride) % n;
        if (i == j) continue;
        const float x = (float)(0.05 + 0.12 * rng_u01(&st));
        const float r = lossless ? 0.0f : (float)(x * (0.08 + 0.15 * rng_u01(&st)));
        const float bsh = (float)(0.005 + 0.02 * rng_u01(&st));
        float tap = 1.0f, shift = 0.0f;
        if (with_tx && (c % 3u == 0u)) {
            tap = (float)(0.96 + 0.08 * rng_u01(&st));
            shift = (float)(-0.05 + 0.10 * rng_u01(&st));
        }
        g->br[m++] = (bm_power_branch){i, j, r, x, bsh, tap, shift, 1.2f};
    }
    g->m = m;
    g->btype[0] = BM_POWER_BUS_SLACK;
    for (uint32_t i = 1u; i < n; i++) {
        g->btype[i] = (i % 5u == 0u) ? BM_POWER_BUS_PV : BM_POWER_BUS_PQ;
        g->gs[i] = lossless ? 0.0f : (float)(0.002 * rng_u01(&st));
        g->bs[i] = (float)(-0.01 + 0.03 * rng_u01(&st));
    }
    uint32_t nnz = 0u;
    CHECK(bm_power_ybus_pattern(n, m, g->br, g->row_ptr, NULL, 0u, &nnz) == BM_OK);
    g->nnz = nnz;
    g->col_idx = (uint32_t *)malloc((size_t)nnz * sizeof(uint32_t));
    CHECK(bm_power_ybus_pattern(n, m, g->br, g->row_ptr, g->col_idx, nnz, &nnz) ==
          BM_OK);
}

// Independent pure-double Y_bus Kirchhoff reference.
static void ref_ybus_kirchhoff_f64(
    uint32_t n, uint32_t m, const bm_power_branch *br, const float *gs,
    const float *bs, const float *vm, const float *va, double *p_out,
    double *q_out, double *yg_dense_out, double *yb_dense_out)
{
    double *yg = (double *)calloc((size_t)n * n, sizeof(double));
    double *yb = (double *)calloc((size_t)n * n, sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        if (gs != NULL) yg[(size_t)i * n + i] += (double)gs[i];
        if (bs != NULL) yb[(size_t)i * n + i] += (double)bs[i];
    }
    for (uint32_t e = 0u; e < m; e++) {
        const double r = (double)br[e].r, x = (double)br[e].x;
        const double z2 = r * r + x * x;
        const double g = r / z2, b = -x / z2;
        const double bh = 0.5 * (double)br[e].b_sh;
        const double a = (double)br[e].tap;
        const double cp = cos((double)br[e].shift);
        const double sp = sin((double)br[e].shift);
        const uint32_t f = br[e].from_bus, t = br[e].to_bus;
        yg[(size_t)t * n + t] += g;
        yb[(size_t)t * n + t] += b + bh;
        yg[(size_t)f * n + f] += g / (a * a);
        yb[(size_t)f * n + f] += (b + bh) / (a * a);
        yg[(size_t)f * n + t] += -(g * cp - b * sp) / a;
        yb[(size_t)f * n + t] += -(g * sp + b * cp) / a;
        yg[(size_t)t * n + f] += -(g * cp + b * sp) / a;
        yb[(size_t)t * n + f] += -(b * cp - g * sp) / a;
    }
    if (yg_dense_out != NULL) memcpy(yg_dense_out, yg, (size_t)n * n * sizeof(double));
    if (yb_dense_out != NULL) memcpy(yb_dense_out, yb, (size_t)n * n * sizeof(double));
    double *vr = (double *)malloc((size_t)n * sizeof(double));
    double *vi = (double *)malloc((size_t)n * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        vr[i] = (double)vm[i] * cos((double)va[i]);
        vi[i] = (double)vm[i] * sin((double)va[i]);
    }
    for (uint32_t i = 0u; i < n; i++) {
        double ir = 0.0, ii = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            const double gv = yg[(size_t)i * n + j];
            const double bv = yb[(size_t)i * n + j];
            ir += gv * vr[j] - bv * vi[j];
            ii += gv * vi[j] + bv * vr[j];
        }
        p_out[i] = vr[i] * ir + vi[i] * ii;
        q_out[i] = vi[i] * ir - vr[i] * ii;
    }
    free(yg); free(yb); free(vr); free(vi);
}

// ---------------------------------------------------------------------------
// Test 1: Validation, NONFINITE > RANGE Priority, and Pointer Overlap Guards
// ---------------------------------------------------------------------------

static void test_validation_and_priority(void)
{
    // Params
    CHECK(bm_power_params_check(NULL) == BM_OK);
    bm_power_params bp = {0u, 1u};
    CHECK(bm_power_params_check(&bp) == BM_ERR_ARG);
    bp = (bm_power_params){BM_POWER_MAX_THREADS + 1u, 0u};
    CHECK(bm_power_params_check(&bp) == BM_ERR_RANGE);

    // ACPF descriptor: NONFINITE beats RANGE.
    bm_power_acpf_desc ad = {0u, 0u, 0u, 0u, BM_POWER_ACPF_NR, 0u,
                             NAN, -1.0f, -2.0f, 0u};
    CHECK(bm_power_acpf_desc_check(&ad) == BM_ERR_NONFINITE);
    ad.tol = 1e-5f;
    CHECK(bm_power_acpf_desc_check(&ad) == BM_ERR_RANGE);
    ad.flags = 4u;
    CHECK(bm_power_acpf_desc_check(&ad) == BM_ERR_ARG);

    // Contingency descriptor: NONFINITE beats RANGE.
    bm_power_cont_desc cd = {1u, 0u, 0u, 0u, 5u, INFINITY, 0u};
    CHECK(bm_power_cont_desc_check(&cd) == BM_ERR_NONFINITE);
    cd.island_tol = 1e-5f;
    CHECK(bm_power_cont_desc_check(&cd) == BM_ERR_RANGE);

    // DC-OPF descriptor: NONFINITE beats RANGE.
    bm_power_dcopf_desc dd = {1u, 0u, 0u, 0u, 9u, 0u, -1.0f, NAN, 3.0f, 0u};
    CHECK(bm_power_dcopf_desc_check(&dd) == BM_ERR_NONFINITE);
    dd.rho = 1.0f;
    CHECK(bm_power_dcopf_desc_check(&dd) == BM_ERR_RANGE);

    // Swing descriptor: NONFINITE beats RANGE.
    bm_power_swing_desc sd = {0u, 0u, 0u, 0u, BM_POWER_INTEG_RK4, NAN, 0u};
    CHECK(bm_power_swing_desc_check(&sd) == BM_ERR_NONFINITE);
    sd.dt = -0.01f;
    CHECK(bm_power_swing_desc_check(&sd) == BM_ERR_RANGE);

    // Short-circuit descriptor: NONFINITE beats RANGE.
    bm_power_sc_desc scd = {0u, BM_POWER_FAULT_BOTH, -INFINITY, 0u};
    CHECK(bm_power_sc_desc_check(&scd) == BM_ERR_NONFINITE);
    scd.v_sag_thresh = -0.1f;
    CHECK(bm_power_sc_desc_check(&scd) == BM_ERR_RANGE);

    // Buffer-level NONFINITE > RANGE and overlap guard on Y_bus mismatch.
    test_grid g;
    test_grid_build(&g, 6u, 11ull, 0, 1);
    bm_power_ybus_desc yd = {g.n, g.m, g.nnz, 2u, 0u};
    float vm[12], va[12], ps[12], qs[12], pc[12], qc[12], dp[12], dq[12], mm[2];
    for (int i = 0; i < 12; i++) {
        vm[i] = 1.0f; va[i] = 0.0f; ps[i] = 0.0f; qs[i] = 0.0f;
    }
    // Overlap: dp_out == v_mag -> BM_ERR_ARG.
    CHECK(bm_cpu_power_ybus_mismatch_f32(&yd, g.br, g.gs, g.bs, g.btype,
                                         g.row_ptr, g.col_idx, vm, va, ps, qs,
                                         NULL, NULL, pc, qc, vm, dq, mm, NULL,
                                         NULL) == BM_ERR_ARG);
    // Negative v_mag alone -> BM_ERR_RANGE.
    vm[0] = -0.5f;
    CHECK(bm_cpu_power_ybus_mismatch_f32(&yd, g.br, g.gs, g.bs, g.btype,
                                         g.row_ptr, g.col_idx, vm, va, ps, qs,
                                         NULL, NULL, pc, qc, dp, dq, mm, NULL,
                                         NULL) == BM_ERR_RANGE);
    // Negative v_mag + NaN in q_spec -> BM_ERR_NONFINITE (strict priority!).
    qs[11] = NAN;
    CHECK(bm_cpu_power_ybus_mismatch_f32(&yd, g.br, g.gs, g.bs, g.btype,
                                         g.row_ptr, g.col_idx, vm, va, ps, qs,
                                         NULL, NULL, pc, qc, dp, dq, mm, NULL,
                                         NULL) == BM_ERR_NONFINITE);
    test_grid_free(&g);
}

// ---------------------------------------------------------------------------
// Test 2: Pillar 1 — Exact Kirchhoff, Lossless 2-Bus, Transformer, & Scales
// ---------------------------------------------------------------------------

static void test_ybus_mismatch_cpu(void)
{
    // (a) Exact lossless 2-bus power-angle curve: P12 = (|V1||V2|/X) sin(t1-t2).
    bm_power_branch br2 = {0u, 1u, 0.0f, 0.25f, 0.0f, 1.0f, 0.0f, 5.0f};
    uint32_t rp2[3], ci2[4], nnz2 = 0u;
    CHECK(bm_power_ybus_pattern(2u, 1u, &br2, rp2, ci2, 4u, &nnz2) == BM_OK);
    CHECK(nnz2 == 4u);
    uint32_t bt2[2] = {BM_POWER_BUS_SLACK, BM_POWER_BUS_PQ};
    float vm2[2] = {1.05f, 0.98f};
    float va2[2] = {0.35f, -0.15f};
    float ps2[2] = {0.0f, 0.0f}, qs2[2] = {0.0f, 0.0f};
    float yg2[4], yb2[4], pc2[2], qc2[2], dp2[2], dq2[2], mm2[1];
    bm_power_ybus_desc yd2 = {2u, 1u, nnz2, 1u, 0u};
    CHECK(bm_cpu_power_ybus_mismatch_f32(&yd2, &br2, NULL, NULL, bt2, rp2, ci2,
                                         vm2, va2, ps2, qs2, yg2, yb2, pc2, qc2,
                                         dp2, dq2, mm2, NULL, NULL) == BM_OK);
    const double p12_exact =
        ((double)vm2[0] * (double)vm2[1] / (double)br2.x) *
        sin((double)va2[0] - (double)va2[1]);
    CHECK(fabs((double)pc2[0] - p12_exact) < 1e-6);
    CHECK(fabs((double)pc2[1] + p12_exact) < 1e-6);
    CHECK(fabs((double)pc2[0] + (double)pc2[1]) < 1e-6);

    // (b) Off-nominal phase-shifting transformer asymmetric Y_bus & S_loss identity.
    bm_power_branch br_tx = {0u, 1u, 0.03f, 0.12f, 0.04f, 1.05f, 0.25f, 5.0f};
    CHECK(bm_cpu_power_ybus_mismatch_f32(&yd2, &br_tx, NULL, NULL, bt2, rp2,
                                         ci2, vm2, va2, ps2, qs2, yg2, yb2, pc2,
                                         qc2, dp2, dq2, mm2, NULL, NULL) ==
          BM_OK);
    // Verify Y_01 != Y_10 (asymmetry due to phase shift).
    CHECK(fabsf(yg2[1] - yg2[2]) > 0.1f || fabsf(yb2[1] - yb2[2]) > 0.1f);
    // Verify S_from + S_to == S_loss exact identity in double!
    double pr_ref[2], qr_ref[2], ygd[4], ybd[4];
    ref_ybus_kirchhoff_f64(2u, 1u, &br_tx, NULL, NULL, vm2, va2, pr_ref, qr_ref,
                           ygd, ybd);
    CHECK(fabs((double)pc2[0] - pr_ref[0]) < 1e-5);
    CHECK(fabs((double)pc2[1] - pr_ref[1]) < 1e-5);
    CHECK(fabs((double)qc2[0] - qr_ref[0]) < 1e-5);
    CHECK(fabs((double)qc2[1] - qr_ref[1]) < 1e-5);
    // Analytical branch loss: y* |V_f / (a e^{j phi}) - V_t|^2 - j (b_sh/2)(|Vf|^2/a^2 + |Vt|^2)
    const double zr = br_tx.r, zx = br_tx.x, z2 = zr * zr + zx * zx;
    const double g = zr / z2, b = -zx / z2, a = br_tx.tap, phi = br_tx.shift;
    const double vfr = vm2[0] * cos(va2[0]), vfi = vm2[0] * sin(va2[0]);
    const double vtr = vm2[1] * cos(va2[1]), vti = vm2[1] * sin(va2[1]);
    // Vf / (a e^{j phi}) = (Vf * e^{-j phi}) / a
    const double cp = cos(phi), sp = sin(phi);
    const double vpr = (vfr * cp + vfi * sp) / a;
    const double vpi = (vfi * cp - vfr * sp) / a;
    const double dr = vpr - vtr, di = vpi - vti;
    const double d2 = dr * dr + di * di;
    const double p_loss_exact = g * d2;
    const double q_loss_exact =
        -b * d2 - 0.5 * br_tx.b_sh * ((vm2[0] * vm2[0]) / (a * a) + vm2[1] * vm2[1]);
    CHECK(fabs(((double)pc2[0] + (double)pc2[1]) - p_loss_exact) < 1e-5);
    CHECK(fabs(((double)qc2[0] + (double)qc2[1]) - q_loss_exact) < 1e-5);

    // (c) Lossless meshed 30-bus grid: sum_i P_i == 0 to < 1e-5!
    test_grid gl;
    test_grid_build(&gl, 30u, 16701ull, 1, 1);
    uint64_t rng = 999ull;
    float *vml = (float *)malloc(30u * sizeof(float));
    float *val = (float *)malloc(30u * sizeof(float));
    float *psl = (float *)calloc(30u, sizeof(float));
    float *qsl = (float *)calloc(30u, sizeof(float));
    float *pcl = (float *)malloc(30u * sizeof(float));
    float *qcl = (float *)malloc(30u * sizeof(float));
    float *dpl = (float *)malloc(30u * sizeof(float));
    float *dql = (float *)malloc(30u * sizeof(float));
    float mml[1];
    for (uint32_t i = 0u; i < 30u; i++) {
        vml[i] = (float)(0.95 + 0.10 * rng_u01(&rng));
        val[i] = (float)(-0.3 + 0.6 * rng_u01(&rng));
    }
    bm_power_ybus_desc ydl = {gl.n, gl.m, gl.nnz, 1u, 0u};
    CHECK(bm_cpu_power_ybus_mismatch_f32(&ydl, gl.br, gl.gs, gl.bs, gl.btype,
                                         gl.row_ptr, gl.col_idx, vml, val, psl,
                                         qsl, NULL, NULL, pcl, qcl, dpl, dql,
                                         mml, NULL, NULL) == BM_OK);
    double sum_p = 0.0;
    for (uint32_t i = 0u; i < 30u; i++) sum_p += (double)pcl[i];
    CHECK(fabs(sum_p) < 1e-4);
    free(vml); free(val); free(psl); free(qsl);
    free(pcl); free(qcl); free(dpl); free(dql);
    test_grid_free(&gl);

    // (d) Batched 64x128 1T == 10T parity & pure-double Kirchhoff check + extreme scales.
    test_grid gm;
    test_grid_build(&gm, 128u, 16702ull, 0, 1);
    const uint32_t B = 64u, N = gm.n;
    const size_t bn = (size_t)B * N;
    float *vm = (float *)malloc(bn * sizeof(float));
    float *va = (float *)malloc(bn * sizeof(float));
    float *ps = (float *)malloc(bn * sizeof(float));
    float *qs = (float *)malloc(bn * sizeof(float));
    float *pc1 = (float *)malloc(bn * sizeof(float));
    float *qc1 = (float *)malloc(bn * sizeof(float));
    float *dp1 = (float *)malloc(bn * sizeof(float));
    float *dq1 = (float *)malloc(bn * sizeof(float));
    float *mm1 = (float *)malloc(B * sizeof(float));
    float *pc10 = (float *)malloc(bn * sizeof(float));
    float *qc10 = (float *)malloc(bn * sizeof(float));
    float *dp10 = (float *)malloc(bn * sizeof(float));
    float *dq10 = (float *)malloc(bn * sizeof(float));
    float *mm10 = (float *)malloc(B * sizeof(float));
    for (size_t i = 0u; i < bn; i++) {
        vm[i] = (float)(0.92 + 0.16 * rng_u01(&rng));
        va[i] = (float)(-0.4 + 0.8 * rng_u01(&rng));
        ps[i] = (float)(-1.0 + 2.0 * rng_u01(&rng));
        qs[i] = (float)(-0.5 + 1.0 * rng_u01(&rng));
    }
    bm_power_ybus_desc ydm = {N, gm.m, gm.nnz, B, 0u};
    bm_power_params p1 = {1u, 0u}, p10 = {10u, 0u};
    bm_power_info inf1 = {0}, inf10 = {0};
    CHECK(bm_cpu_power_ybus_mismatch_f32(&ydm, gm.br, gm.gs, gm.bs, gm.btype,
                                         gm.row_ptr, gm.col_idx, vm, va, ps, qs,
                                         NULL, NULL, pc1, qc1, dp1, dq1, mm1,
                                         &p1, &inf1) == BM_OK);
    CHECK(bm_cpu_power_ybus_mismatch_f32(&ydm, gm.br, gm.gs, gm.bs, gm.btype,
                                         gm.row_ptr, gm.col_idx, vm, va, ps, qs,
                                         NULL, NULL, pc10, qc10, dp10, dq10,
                                         mm10, &p10, &inf10) == BM_OK);
    CHECK(max_abs_f32(pc1, pc10, bn) == 0.0);
    CHECK(max_abs_f32(qc1, qc10, bn) == 0.0);
    CHECK(max_abs_f32(dp1, dp10, bn) == 0.0);
    CHECK(max_abs_f32(dq1, dq10, bn) == 0.0);
    CHECK(max_abs_f32(mm1, mm10, B) == 0.0);

    // Pure-double check on scenario 0 and scenario 37.
    double *pref = (double *)malloc(N * sizeof(double));
    double *qref = (double *)malloc(N * sizeof(double));
    float *pf_r = (float *)malloc(N * sizeof(float));
    float *qf_r = (float *)malloc(N * sizeof(float));
    for (uint32_t sc = 0u; sc < 2u; sc++) {
        const uint32_t sidx = sc == 0u ? 0u : 37u;
        ref_ybus_kirchhoff_f64(N, gm.m, gm.br, gm.gs, gm.bs, vm + sidx * N,
                               va + sidx * N, pref, qref, NULL, NULL);
        for (uint32_t i = 0u; i < N; i++) {
            pf_r[i] = (float)pref[i];
            qf_r[i] = (float)qref[i];
        }
        CHECK(rel_l2_f32(pc10 + sidx * N, pf_r, N) < 1e-6);
        CHECK(rel_l2_f32(qc10 + sidx * N, qf_r, N) < 1e-6);
    }

    // Extreme scale test: 1e-12 and 1e12 impedance/voltage invariance.
    const float scales[2] = {1e-12f, 1e12f};
    for (int sc = 0; sc < 2; sc++) {
        const float k = scales[sc];
        bm_power_branch brs = {0u, 1u, 0.0f, 0.25f * k, 0.0f, 1.0f, 0.0f, 1.0f};
        float vms[2] = {1.05f * sqrtf(k), 0.98f * sqrtf(k)};
        float vas[2] = {0.35f, -0.15f};
        float pss[2] = {0.0f, 0.0f}, qss[2] = {0.0f, 0.0f};
        float pcs[2], qcs[2], dps[2], dqs[2], mms[1];
        CHECK(bm_cpu_power_ybus_mismatch_f32(&yd2, &brs, NULL, NULL, bt2, rp2,
                                             ci2, vms, vas, pss, qss, NULL,
                                             NULL, pcs, qcs, dps, dqs, mms,
                                             NULL, NULL) == BM_OK);
        CHECK(fabs((double)pcs[0] - p12_exact) / fabs(p12_exact) < 1e-5);
        CHECK(fabs((double)pcs[1] + p12_exact) / fabs(p12_exact) < 1e-5);
    }

    free(vm); free(va); free(ps); free(qs);
    free(pc1); free(qc1); free(dp1); free(dq1); free(mm1);
    free(pc10); free(qc10); free(dp10); free(dq10); free(mm10);
    free(pref); free(qref); free(pf_r); free(qf_r);
    test_grid_free(&gm);
}

// ---------------------------------------------------------------------------
// Test 3: Pillar 2 — IEEE 5/14/30/57/118/300-Bus ACPF, Quadratic NR, Q-Limits
// ---------------------------------------------------------------------------

static void test_acpf_cpu(void)
{
    const uint32_t sizes[] = {5u, 14u, 30u, 57u, 118u, 300u};
    for (size_t si = 0u; si < sizeof sizes / sizeof sizes[0]; si++) {
        const uint32_t n = sizes[si];
        test_grid g;
        test_grid_build(&g, n, 2000ull + n, 0, 1);
        uint64_t rng = 3000ull + n;

        // Plant a physically feasible AC operating point (v_true, a_true),
        // evaluate exact Kirchhoff (p_spec, q_spec), then solve from flat start!
        float *v_true = (float *)malloc(n * sizeof(float));
        float *a_true = (float *)malloc(n * sizeof(float));
        float *ps = (float *)malloc(n * sizeof(float));
        float *qs = (float *)malloc(n * sizeof(float));
        float *v0 = (float *)malloc(n * sizeof(float));
        float *a0 = (float *)malloc(n * sizeof(float));
        for (uint32_t i = 0u; i < n; i++) {
            v_true[i] = (i == 0u) ? 1.04f : (float)(0.96 + 0.08 * rng_u01(&rng));
            a_true[i] = (i == 0u) ? 0.0f : (float)(-0.12 + 0.24 * rng_u01(&rng));
            v0[i] = (g.btype[i] == BM_POWER_BUS_PQ) ? 1.0f : v_true[i];
            a0[i] = 0.0f;
        }
        double *pd = (double *)malloc(n * sizeof(double));
        double *qd = (double *)malloc(n * sizeof(double));
        ref_ybus_kirchhoff_f64(n, g.m, g.br, g.gs, g.bs, v_true, a_true, pd, qd,
                               NULL, NULL);
        for (uint32_t i = 0u; i < n; i++) {
            ps[i] = (float)pd[i];
            qs[i] = (float)qd[i];
        }

        float *vm_nr = (float *)malloc(n * sizeof(float));
        float *va_nr = (float *)malloc(n * sizeof(float));
        float *vm_xb = (float *)malloc(n * sizeof(float));
        float *va_xb = (float *)malloc(n * sizeof(float));
        float *vm_bx = (float *)malloc(n * sizeof(float));
        float *va_bx = (float *)malloc(n * sizeof(float));
        float *pc = (float *)malloc(n * sizeof(float));
        float *qc = (float *)malloc(n * sizeof(float));
        float mm[3];
        uint32_t iters[3], conv[3];

        bm_power_acpf_desc d_nr = {n, g.m, g.nnz, 1u, BM_POWER_ACPF_NR,
                                   25u, 1e-5f, 0.2f, 2.0f, 0u};
        bm_power_acpf_desc d_xb = d_nr;
        d_xb.algo = BM_POWER_ACPF_FDLF_XB;
        d_xb.max_iters = 60u;
        bm_power_acpf_desc d_bx = d_xb;
        d_bx.algo = BM_POWER_ACPF_FDLF_BX;

        CHECK(bm_cpu_power_acpf_f32(&d_nr, g.br, g.gs, g.bs, g.btype, g.row_ptr,
                                    g.col_idx, v0, a0, ps, qs, NULL, NULL,
                                    vm_nr, va_nr, pc, qc, &mm[0], &iters[0],
                                    &conv[0], NULL, NULL, NULL) == BM_OK);
        CHECK(conv[0] == 1u && mm[0] < 1e-5f);
        CHECK(max_abs_f32(vm_nr, v_true, n) < 1e-4);
        CHECK(max_abs_f32(va_nr, a_true, n) < 1e-4);

        CHECK(bm_cpu_power_acpf_f32(&d_xb, g.br, g.gs, g.bs, g.btype, g.row_ptr,
                                    g.col_idx, v0, a0, ps, qs, NULL, NULL,
                                    vm_xb, va_xb, pc, qc, &mm[1], &iters[1],
                                    &conv[1], NULL, NULL, NULL) == BM_OK);
        CHECK(conv[1] == 1u && mm[1] < 1e-5f);
        CHECK(max_abs_f32(vm_nr, vm_xb, n) < 1e-5);
        CHECK(max_abs_f32(va_nr, va_xb, n) < 1e-5);

        CHECK(bm_cpu_power_acpf_f32(&d_bx, g.br, g.gs, g.bs, g.btype, g.row_ptr,
                                    g.col_idx, v0, a0, ps, qs, NULL, NULL,
                                    vm_bx, va_bx, pc, qc, &mm[2], &iters[2],
                                    &conv[2], NULL, NULL, NULL) == BM_OK);
        CHECK(conv[2] == 1u && mm[2] < 1e-5f);
        CHECK(max_abs_f32(vm_nr, vm_bx, n) < 1e-5);
        CHECK(max_abs_f32(va_nr, va_bx, n) < 1e-5);

        // Verify quadratic convergence of Polar NR on 30-bus grid.
        if (n == 30u) {
            float prev_m = 1e9f;
            float hist[6] = {0};
            for (uint32_t k = 1u; k <= 5u; k++) {
                bm_power_acpf_desc dk = d_nr;
                dk.max_iters = k;
                dk.tol = 1e-7f;
                float mk = 0.0f;
                uint32_t ik = 0u, ck = 0u;
                CHECK(bm_cpu_power_acpf_f32(&dk, g.br, g.gs, g.bs, g.btype,
                                            g.row_ptr, g.col_idx, v0, a0, ps,
                                            qs, NULL, NULL, vm_nr, va_nr, pc,
                                            qc, &mk, &ik, &ck, NULL, NULL,
                                            NULL) == BM_OK);
                hist[k] = mk;
                CHECK(mk <= prev_m + 1e-6f);
                prev_m = mk;
            }
            // Quadratic convergence: residual collapses from iter 1 to iter 4.
            CHECK(hist[4] < 1e-5f);
            if (hist[1] > 1e-3f && hist[2] > 1e-5f) {
                CHECK(hist[3] < hist[2] * 0.1f);
            }
        }

        // Verify PV-to-PQ Q-limit switching on 14-bus grid (both NR & FDLF_XB).
        if (n == 14u) {
            float *qmin = (float *)malloc(n * sizeof(float));
            float *qmax = (float *)malloc(n * sizeof(float));
            uint32_t *bt_out = (uint32_t *)malloc(n * sizeof(uint32_t));
            int pv_bus = -1;
            for (uint32_t i = 0u; i < n; i++) {
                qmin[i] = -10.0f;
                qmax[i] = 10.0f;
                if (g.btype[i] == BM_POWER_BUS_PV && pv_bus < 0) {
                    pv_bus = (int)i;
                    // Force violation of Q_max by tightening qmax below true Q.
                    qmax[i] = qs[i] - 0.15f;
                    qmin[i] = qmax[i] - 2.0f;
                }
            }
            CHECK(pv_bus >= 0);
            bm_power_acpf_desc dq_nr = d_nr;
            dq_nr.flags = BM_POWER_ACPF_ENFORCE_QLIM;
            dq_nr.max_iters = 40u;
            CHECK(bm_cpu_power_acpf_f32(&dq_nr, g.br, g.gs, g.bs, g.btype,
                                        g.row_ptr, g.col_idx, v0, a0, ps, qs,
                                        qmin, qmax, vm_nr, va_nr, pc, qc,
                                        &mm[0], &iters[0], &conv[0], bt_out,
                                        NULL, NULL) == BM_OK);
            CHECK(conv[0] == 1u && mm[0] < 1e-5f);
            CHECK(bt_out[pv_bus] == BM_POWER_BUS_PQ);
            CHECK(qc[pv_bus] <= qmax[pv_bus] + 1e-4f &&
                  qc[pv_bus] >= qmin[pv_bus] - 1e-4f);

            bm_power_acpf_desc dq_xb = d_xb;
            dq_xb.flags = BM_POWER_ACPF_ENFORCE_QLIM;
            dq_xb.max_iters = 80u;
            uint32_t *bt_xb = (uint32_t *)malloc(n * sizeof(uint32_t));
            CHECK(bm_cpu_power_acpf_f32(&dq_xb, g.br, g.gs, g.bs, g.btype,
                                        g.row_ptr, g.col_idx, v0, a0, ps, qs,
                                        qmin, qmax, vm_xb, va_xb, pc, qc,
                                        &mm[1], &iters[1], &conv[1], bt_xb,
                                        NULL, NULL) == BM_OK);
            CHECK(conv[1] == 1u && mm[1] < 1e-5f);
            CHECK(bt_xb[pv_bus] == BM_POWER_BUS_PQ);
            CHECK(max_abs_f32(vm_nr, vm_xb, n) < 1e-4);
            CHECK(max_abs_f32(va_nr, va_xb, n) < 1e-4);
            free(qmin); free(qmax); free(bt_out); free(bt_xb);
        }

        free(v_true); free(a_true); free(ps); free(qs);
        free(v0); free(a0); free(pd); free(qd);
        free(vm_nr); free(va_nr); free(vm_xb); free(va_xb);
        free(vm_bx); free(va_bx); free(pc); free(qc);
        test_grid_free(&g);
    }

    // Batched multi-scenario 1T == 10T parity (B = 32, N = 30).
    test_grid g;
    test_grid_build(&g, 30u, 2099ull, 0, 1);
    const uint32_t B = 32u, N = g.n;
    const size_t bn = (size_t)B * N;
    float *v0 = (float *)malloc(bn * sizeof(float));
    float *a0 = (float *)calloc(bn, sizeof(float));
    float *ps = (float *)malloc(bn * sizeof(float));
    float *qs = (float *)malloc(bn * sizeof(float));
    float *vm1 = (float *)malloc(bn * sizeof(float));
    float *va1 = (float *)malloc(bn * sizeof(float));
    float *vm10 = (float *)malloc(bn * sizeof(float));
    float *va10 = (float *)malloc(bn * sizeof(float));
    float *pc = (float *)malloc(bn * sizeof(float));
    float *qc = (float *)malloc(bn * sizeof(float));
    float *mm = (float *)malloc(B * sizeof(float));
    uint32_t *it = (uint32_t *)malloc(B * sizeof(uint32_t));
    uint32_t *cv = (uint32_t *)malloc(B * sizeof(uint32_t));
    uint64_t rng = 4111ull;
    for (uint32_t s = 0u; s < B; s++) {
        for (uint32_t i = 0u; i < N; i++) {
            v0[s * N + i] = (g.btype[i] == BM_POWER_BUS_PQ) ? 1.0f : 1.02f;
            ps[s * N + i] = (float)(-0.15 + 0.30 * rng_u01(&rng));
            qs[s * N + i] = (float)(-0.05 + 0.10 * rng_u01(&rng));
        }
    }
    bm_power_acpf_desc db = {N, g.m, g.nnz, B, BM_POWER_ACPF_FDLF_XB,
                             50u, 1e-5f, 0.2f, 2.0f, 0u};
    bm_power_params p1 = {1u, 0u}, p10 = {10u, 0u};
    CHECK(bm_cpu_power_acpf_f32(&db, g.br, g.gs, g.bs, g.btype, g.row_ptr,
                                g.col_idx, v0, a0, ps, qs, NULL, NULL, vm1, va1,
                                pc, qc, mm, it, cv, NULL, &p1, NULL) == BM_OK);
    CHECK(bm_cpu_power_acpf_f32(&db, g.br, g.gs, g.bs, g.btype, g.row_ptr,
                                g.col_idx, v0, a0, ps, qs, NULL, NULL, vm10,
                                va10, pc, qc, mm, it, cv, NULL, &p10, NULL) ==
          BM_OK);
    CHECK(max_abs_f32(vm1, vm10, bn) == 0.0);
    CHECK(max_abs_f32(va1, va10, bn) == 0.0);
    free(v0); free(a0); free(ps); free(qs);
    free(vm1); free(va1); free(vm10); free(va10);
    free(pc); free(qc); free(mm); free(it); free(cv);
    test_grid_free(&g);
}

// ---------------------------------------------------------------------------
// Test 4: Pillar 3 — Exact Refactorized N-1 DC Parity & Bridge-Line Islanding
// ---------------------------------------------------------------------------

static int ref_dc_solve_f64(uint32_t n, uint32_t m, const uint32_t *bf,
                            const uint32_t *bt, const float *bb, uint32_t slack,
                            int skip_branch, const double *p_inj,
                            double *theta_out)
{
    const uint32_t nr = n - 1u;
    double *a = (double *)calloc((size_t)nr * nr, sizeof(double));
    double *rhs = (double *)calloc(nr, sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        if (i == slack) continue;
        const uint32_t ri = i > slack ? i - 1u : i;
        rhs[ri] = p_inj[i];
    }
    for (uint32_t e = 0u; e < m; e++) {
        if ((int)e == skip_branch) continue;
        const double b = (double)bb[e];
        const int rf = bf[e] == slack ? -1 : (int)(bf[e] > slack ? bf[e] - 1u : bf[e]);
        const int rt = bt[e] == slack ? -1 : (int)(bt[e] > slack ? bt[e] - 1u : bt[e]);
        if (rf >= 0) a[(size_t)rf * nr + (size_t)rf] += b;
        if (rt >= 0) a[(size_t)rt * nr + (size_t)rt] += b;
        if (rf >= 0 && rt >= 0) {
            a[(size_t)rf * nr + (size_t)rt] -= b;
            a[(size_t)rt * nr + (size_t)rf] -= b;
        }
    }
    // Pivoted Gaussian elimination.
    for (uint32_t k = 0u; k < nr; k++) {
        uint32_t pr = k;
        double mx = fabs(a[(size_t)k * nr + k]);
        for (uint32_t i = k + 1u; i < nr; i++) {
            const double v = fabs(a[(size_t)i * nr + k]);
            if (v > mx) { mx = v; pr = i; }
        }
        if (mx < 1e-11) { free(a); free(rhs); return 0; }
        if (pr != k) {
            for (uint32_t j = k; j < nr; j++) {
                const double t = a[(size_t)k * nr + j];
                a[(size_t)k * nr + j] = a[(size_t)pr * nr + j];
                a[(size_t)pr * nr + j] = t;
            }
            const double tb = rhs[k]; rhs[k] = rhs[pr]; rhs[pr] = tb;
        }
        const double piv = a[(size_t)k * nr + k];
        for (uint32_t i = k + 1u; i < nr; i++) {
            const double f = a[(size_t)i * nr + k] / piv;
            for (uint32_t j = k + 1u; j < nr; j++) {
                a[(size_t)i * nr + j] -= f * a[(size_t)k * nr + j];
            }
            rhs[i] -= f * rhs[k];
        }
    }
    for (uint32_t k = nr; k-- > 0u;) {
        double s = rhs[k];
        for (uint32_t j = k + 1u; j < nr; j++) s -= a[(size_t)k * nr + j] * rhs[j];
        rhs[k] = s / a[(size_t)k * nr + k];
    }
    for (uint32_t i = 0u; i < n; i++) {
        theta_out[i] = i == slack ? 0.0 : rhs[i > slack ? i - 1u : i];
    }
    free(a); free(rhs);
    return 1;
}

static void test_contingency_n1_cpu(void)
{
    // Construct 18-bus meshed grid + 2 radial bridge spurs (buses 18, 19) -> N=20.
    const uint32_t n = 20u;
    uint32_t bf[64], bt[64];
    float bb[64], fmax[64];
    uint32_t m = 0u;
    uint64_t rng = 5511ull;
    // Biconnected ring on buses 0..17.
    for (uint32_t i = 0u; i < 18u; i++) {
        bf[m] = i;
        bt[m] = (i + 1u) % 18u;
        bb[m] = (float)(5.0 + 10.0 * rng_u01(&rng));
        fmax[m] = 1.2f;
        m++;
    }
    // Chords inside 0..17 (including one parallel branch between 2 and 3).
    bf[m] = 2u; bt[m] = 3u; bb[m] = 8.0f; fmax[m] = 1.0f; m++;
    for (uint32_t c = 0u; c < 8u; c++) {
        bf[m] = (c * 2u) % 18u;
        bt[m] = (c * 2u + 5u) % 18u;
        bb[m] = (float)(4.0 + 8.0 * rng_u01(&rng));
        fmax[m] = 1.1f;
        m++;
    }
    // Two radial bridge lines: (4 -> 18) and (18 -> 19). Both MUST island!
    const uint32_t br_bridge1 = m;
    bf[m] = 4u; bt[m] = 18u; bb[m] = 9.0f; fmax[m] = 1.0f; m++;
    const uint32_t br_bridge2 = m;
    bf[m] = 18u; bt[m] = 19u; bb[m] = 7.5f; fmax[m] = 1.0f; m++;

    float *xbus = (float *)malloc((size_t)n * n * sizeof(float));
    CHECK(bm_power_build_dc_xbus_f32(n, m, bf, bt, bb, 0u, xbus) == BM_OK);

    // Base-case injections and exact DC base flows.
    double pinj[20] = {0}, th0[20] = {0};
    double sum_p = 0.0;
    for (uint32_t i = 1u; i < n; i++) {
        pinj[i] = -0.5 + 1.0 * rng_u01(&rng);
        sum_p += pinj[i];
    }
    pinj[0] = -sum_p;
    CHECK(ref_dc_solve_f64(n, m, bf, bt, bb, 0u, -1, pinj, th0) == 1);
    float f0[64];
    for (uint32_t l = 0u; l < m; l++) {
        f0[l] = (float)((double)bb[l] * (th0[bf[l]] - th0[bt[l]]));
    }

    uint32_t oidx[64];
    for (uint32_t k = 0u; k < m; k++) oidx[k] = k;
    float max_ld[64], sev[64];
    uint32_t worst_br[64], ovf_cnt[64], is_isl[64];
    float *lodf = (float *)malloc((size_t)m * m * sizeof(float));
    float *pflow = (float *)malloc((size_t)m * m * sizeof(float));

    bm_power_cont_desc cd = {n, m, m, 1u, 0u, 1e-5f, 0u};
    bm_power_info info = {0};
    CHECK(bm_cpu_power_contingency_n1_f32(&cd, bf, bt, bb, fmax, xbus, oidx, f0,
                                          max_ld, worst_br, ovf_cnt, sev,
                                          is_isl, lodf, pflow, NULL, &info) ==
          BM_OK);
    CHECK(info.island_count == 2u);

    // Verify EVERY single outage against exact full N-1 refactorization!
    double th_k[20];
    double worst_err = 0.0;
    for (uint32_t k = 0u; k < m; k++) {
        const int ok = ref_dc_solve_f64(n, m, bf, bt, bb, 0u, (int)k, pinj, th_k);
        if (k == br_bridge1 || k == br_bridge2) {
            CHECK(ok == 0);
            CHECK(is_isl[k] == 1u);
            CHECK(isfinite(max_ld[k]) && isfinite(sev[k]));
        } else {
            CHECK(ok == 1);
            CHECK(is_isl[k] == 0u);
            for (uint32_t l = 0u; l < m; l++) {
                const double fl_ref =
                    (l == k) ? 0.0 : ((double)bb[l] * (th_k[bf[l]] - th_k[bt[l]]));
                const double err = fabs((double)pflow[(size_t)k * m + l] - fl_ref);
                if (err > worst_err) worst_err = err;
            }
        }
    }
    CHECK(worst_err < 1e-5);

    // Extreme scale test: scale flows and f_max by 1e-12 and 1e12 -> ratios invariant!
    const float scs[2] = {1e-12f, 1e12f};
    for (int s = 0; s < 2; s++) {
        float f0s[64], fms[64], mls[64], svs[64];
        for (uint32_t l = 0u; l < m; l++) {
            f0s[l] = f0[l] * scs[s];
            fms[l] = fmax[l] * scs[s];
        }
        CHECK(bm_cpu_power_contingency_n1_f32(&cd, bf, bt, bb, fms, xbus, oidx,
                                              f0s, mls, worst_br, ovf_cnt, svs,
                                              is_isl, NULL, NULL, NULL, NULL) ==
              BM_OK);
        CHECK(max_abs_f32(mls, max_ld, m) < 1e-5);
        CHECK(rel_l2_f32(svs, sev, m) < 1e-5);
    }

    free(xbus); free(lodf); free(pflow);
}

// ---------------------------------------------------------------------------
// Test 5: Pillar 4 — DC-OPF KKT, Equal-Marginal-Cost, & 3-Bus Congested LMP
// ---------------------------------------------------------------------------

static void test_dcopf_cpu(void)
{
    // (a) Textbook 3-bus congested loop analytical LMP solution!
    // Triangle with equal X=1 (b=1), Gen 0 at bus 0 (c1=10, c2=0),
    // Gen 1 at bus 1 (c1=30, c2=0), Load 100 MW at bus 2, F_max(0-2) = 50 MW.
    // Exact optimum: p0 = 50, p1 = 50, LMP = [10, 30, 50], line (0-2) congested!
    const uint32_t bf3[3] = {0u, 1u, 0u};
    const uint32_t bt3[3] = {1u, 2u, 2u};
    const float bb3[3] = {1.0f, 1.0f, 1.0f};
    const float fm3[3] = {200.0f, 200.0f, 50.0f};
    float x3[9];
    CHECK(bm_power_build_dc_xbus_f32(3u, 3u, bf3, bt3, bb3, 2u, x3) == BM_OK);
    const uint32_t gbus3[2] = {0u, 1u};
    const float c2_3[2] = {0.0f, 0.0f};
    const float c1_3[2] = {10.0f, 30.0f};
    const float pmin3[2] = {0.0f, 0.0f};
    const float pmax3[2] = {150.0f, 150.0f};
    const float pload3[3] = {0.0f, 0.0f, 100.0f};
    float pg3[2], th3[3], fl3[3], lmp3[3], obj3[1], pr3[1], dr3[1];
    uint32_t cong3[3], conv3[1];
    bm_power_dcopf_desc dd3 = {3u, 3u, 2u, 1u, 2u, 800u, 1e-4f, 0.0f, 1.6f, 0u};
    CHECK(bm_cpu_power_dcopf_f32(&dd3, bf3, bt3, bb3, fm3, x3, gbus3, c2_3,
                                 c1_3, pmin3, pmax3, pload3, pg3, th3, fl3,
                                 lmp3, cong3, obj3, pr3, dr3, conv3, NULL,
                                 NULL) == BM_OK);
    CHECK(conv3[0] == 1u);
    CHECK(pr3[0] < 1e-4f && dr3[0] < 1e-4f);
    CHECK(fabsf(pg3[0] - 50.0f) < 1e-2f);
    CHECK(fabsf(pg3[1] - 50.0f) < 1e-2f);
    CHECK(fabsf(fl3[2] - 50.0f) < 1e-2f);
    CHECK(cong3[2] == 1u && cong3[0] == 0u && cong3[1] == 0u);
    CHECK(fabsf(lmp3[0] - 10.0f) < 5e-2f);
    CHECK(fabsf(lmp3[1] - 30.0f) < 5e-2f);
    CHECK(fabsf(lmp3[2] - 50.0f) < 5e-2f);

    // (b) Unconstrained 14-bus equal-marginal-cost LMP uniformity theorem!
    test_grid g;
    test_grid_build(&g, 14u, 6114ull, 1, 0);
    const uint32_t n = g.n, m = g.m, ng = 5u;
    uint32_t *bf = (uint32_t *)malloc(m * sizeof(uint32_t));
    uint32_t *bt = (uint32_t *)malloc(m * sizeof(uint32_t));
    float *bb = (float *)malloc(m * sizeof(float));
    float *fm = (float *)malloc(m * sizeof(float));
    for (uint32_t l = 0u; l < m; l++) {
        bf[l] = g.br[l].from_bus;
        bt[l] = g.br[l].to_bus;
        bb[l] = 1.0f / g.br[l].x;
        fm[l] = 500.0f; // unconstrained
    }
    float *xb = (float *)malloc((size_t)n * n * sizeof(float));
    CHECK(bm_power_build_dc_xbus_f32(n, m, bf, bt, bb, 0u, xb) == BM_OK);
    uint32_t gbus[5] = {0u, 2u, 5u, 8u, 11u};
    float c2[5] = {0.04f, 0.06f, 0.05f, 0.08f, 0.03f};
    float c1[5] = {12.0f, 15.0f, 18.0f, 14.0f, 20.0f};
    float pmin[5] = {10.0f, 10.0f, 10.0f, 10.0f, 10.0f};
    float pmax[5] = {100.0f, 100.0f, 100.0f, 100.0f, 100.0f};
    float pld[14];
    for (uint32_t i = 0u; i < n; i++) pld[i] = 15.0f; // total = 210 MW
    float pg[5], th[14], fl[64], lmp[14], obj[1], pres[1], dres[1];
    uint32_t cong[64], conv[1];
    bm_power_dcopf_desc dd14 = {n, m, ng, 1u, 0u, 600u, 1e-4f, 0.0f, 1.6f, 0u};
    CHECK(bm_cpu_power_dcopf_f32(&dd14, bf, bt, bb, fm, xb, gbus, c2, c1, pmin,
                                 pmax, pld, pg, th, fl, lmp, cong, obj, pres,
                                 dres, conv, NULL, NULL) == BM_OK);
    CHECK(conv[0] == 1u && pres[0] < 1e-4f && dres[0] < 1e-4f);
    // All bus LMPs must be identical!
    for (uint32_t i = 1u; i < n; i++) {
        CHECK(fabsf(lmp[i] - lmp[0]) < 1e-3f);
    }
    // Check exact nodal DC power balance: B_bus * theta == C_g * pg - p_load!
    float bal[14] = {0};
    for (uint32_t l = 0u; l < m; l++) {
        const float f = bb[l] * (th[bf[l]] - th[bt[l]]);
        bal[bf[l]] += f;
        bal[bt[l]] -= f;
    }
    float net[14];
    for (uint32_t i = 0u; i < n; i++) net[i] = -pld[i];
    for (uint32_t k = 0u; k < ng; k++) net[gbus[k]] += pg[k];
    CHECK(max_abs_f32(bal, net, n) < 1e-3);
    // Verify interior generators satisfy exact equal marginal cost c2*pg + c1 == lambda!
    for (uint32_t k = 0u; k < ng; k++) {
        if (pg[k] > pmin[k] + 0.1f && pg[k] < pmax[k] - 0.1f) {
            CHECK(fabsf(c2[k] * pg[k] + c1[k] - lmp[0]) < 5e-3f);
        }
    }

    // (c) Congested multi-scenario 1T == 10T parity (B = 16, N = 14).
    for (uint32_t l = 0u; l < m; l++) fm[l] = 35.0f;
    const uint32_t B = 16u;
    float *pmnB = (float *)malloc((size_t)B * ng * sizeof(float));
    float *pmxB = (float *)malloc((size_t)B * ng * sizeof(float));
    float *plB = (float *)malloc((size_t)B * n * sizeof(float));
    float *pg1 = (float *)malloc((size_t)B * ng * sizeof(float));
    float *pg10 = (float *)malloc((size_t)B * ng * sizeof(float));
    float *thB = (float *)malloc((size_t)B * n * sizeof(float));
    float *flB = (float *)malloc((size_t)B * m * sizeof(float));
    float *lmp1 = (float *)malloc((size_t)B * n * sizeof(float));
    float *lmp10 = (float *)malloc((size_t)B * n * sizeof(float));
    uint32_t *cgB = (uint32_t *)malloc((size_t)B * m * sizeof(uint32_t));
    float *obB = (float *)malloc(B * sizeof(float));
    float *prB = (float *)malloc(B * sizeof(float));
    float *drB = (float *)malloc(B * sizeof(float));
    uint32_t *cvB = (uint32_t *)malloc(B * sizeof(uint32_t));
    uint64_t rng = 7777ull;
    for (uint32_t s = 0u; s < B; s++) {
        for (uint32_t k = 0u; k < ng; k++) {
            pmnB[s * ng + k] = 5.0f;
            pmxB[s * ng + k] = 120.0f;
        }
        for (uint32_t i = 0u; i < n; i++) {
            plB[s * n + i] = (float)(10.0 + 8.0 * rng_u01(&rng));
        }
    }
    bm_power_dcopf_desc ddB = {n, m, ng, B, 0u, 800u, 1e-4f, 0.0f, 1.6f, 0u};
    bm_power_params p1 = {1u, 0u}, p10 = {10u, 0u};
    CHECK(bm_cpu_power_dcopf_f32(&ddB, bf, bt, bb, fm, xb, gbus, c2, c1, pmnB,
                                 pmxB, plB, pg1, thB, flB, lmp1, cgB, obB, prB,
                                 drB, cvB, &p1, NULL) == BM_OK);
    CHECK(bm_cpu_power_dcopf_f32(&ddB, bf, bt, bb, fm, xb, gbus, c2, c1, pmnB,
                                 pmxB, plB, pg10, thB, flB, lmp10, cgB, obB,
                                 prB, drB, cvB, &p10, NULL) == BM_OK);
    CHECK(max_abs_f32(pg1, pg10, (size_t)B * ng) == 0.0);
    CHECK(max_abs_f32(lmp1, lmp10, (size_t)B * n) == 0.0);
    for (uint32_t s = 0u; s < B; s++) CHECK(cvB[s] == 1u);

    free(bf); free(bt); free(bb); free(fm); free(xb);
    free(pmnB); free(pmxB); free(plB); free(pg1); free(pg10);
    free(thB); free(flB); free(lmp1); free(lmp10); free(cgB);
    free(obB); free(prB); free(drB); free(cvB);
    test_grid_free(&g);
}

// ---------------------------------------------------------------------------
// Test 6: Pillar 5 — SMIB Equal-Area Criterion & Hamiltonian Energy Conservation
// ---------------------------------------------------------------------------

static void test_transient_swing_cpu(void)
{
    // (a) Exact Analytical SMIB Equal-Area Criterion!
    // Gen 0 dynamic (M=0.05, D=0, E=1.0), Gen 1 infinite bus (delta1=0, E=1.0).
    // Pre-fault & post-fault B_01 = 2.0 -> P_max = 2.0.
    // Equilibrium P_m = 1.0 -> delta0 = asin(0.5) = pi/6.
    // Bolted 3-phase fault: B_fault = 0.0.
    // Exact critical clearing angle: cos(d_cr) = (pi - 2*d0)*sin(d0) - cos(d0).
    // Exact critical clearing time: t_cr = sqrt(2 * M * (d_cr - d0) / P_m).
    const double M = 0.05;
    const double Pmax = 2.0;
    const double Pm = 1.0;
    const double d0 = asin(Pm / Pmax);
    const double cos_dcr = (M_PI - 2.0 * d0) * sin(d0) - cos(d0);
    const double d_cr = acos(cos_dcr);
    const double t_cr = sqrt(2.0 * M * (d_cr - d0) / Pm);

    float m_in[2] = {(float)M, 1.0f};
    float d_in[2] = {0.0f, 0.0f};
    float e_mag[2] = {1.0f, 1.0f};
    uint32_t gflags[2] = {0u, BM_POWER_GEN_INFINITE};
    // 2 banks: bank 0 = intact (B01 = B10 = 2.0), bank 1 = bolted fault (B = 0).
    float yg[8] = {0};
    float yb[8] = {0.0f, 2.0f, 2.0f, 0.0f,   0.0f, 0.0f, 0.0f, 0.0f};
    // 2 scenarios: clearing at 0.97*t_cr (STABLE) and 1.03*t_cr (UNSTABLE).
    float pm[4] = {(float)Pm, 0.0f, (float)Pm, 0.0f};
    float del0[4] = {(float)d0, 0.0f, (float)d0, 0.0f};
    float omg0[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float tf[2] = {0.02f, 0.02f};
    float tc[2] = {(float)(0.02 + 0.97 * t_cr), (float)(0.02 + 1.03 * t_cr)};
    uint32_t pre[2] = {0u, 0u}, flt[2] = {1u, 1u}, pst[2] = {0u, 0u};
    float del_o[4], omg_o[4], msp[2], cct[2], eng[2];
    uint32_t stb[2];

    bm_power_swing_desc sd = {2u, 2u, 400u, 2u, BM_POWER_INTEG_RK4, 0.004f, 0u};
    CHECK(bm_cpu_power_transient_swing_f32(&sd, m_in, d_in, e_mag, gflags, yg,
                                           yb, pm, del0, omg0, tf, tc, pre, flt,
                                           pst, del_o, omg_o, NULL, msp, cct,
                                           eng, stb, NULL, NULL) == BM_OK);
    CHECK(stb[0] == 1u && cct[0] > 0.0f);
    CHECK(stb[1] == 0u && cct[1] < 0.0f);

    // (b) Exact Undamped Lossless Multi-Machine Hamiltonian Energy Conservation!
    // G = 8 synchronous machines, D = 0, G_red = 0, symmetric B_red, no fault.
    const uint32_t G = 8u;
    float m8[8], d8[8] = {0}, e8[8], yg8[64] = {0}, yb8[64] = {0};
    float pm8[8], del8_0[8], omg8_0[8];
    uint64_t rng = 8888ull;
    double pm_sum = 0.0;
    for (uint32_t i = 0u; i < G; i++) {
        m8[i] = (float)(0.04 + 0.06 * rng_u01(&rng));
        e8[i] = (float)(1.0 + 0.1 * rng_u01(&rng));
        del8_0[i] = (float)(-0.3 + 0.6 * rng_u01(&rng));
        omg8_0[i] = (float)(-0.5 + 1.0 * rng_u01(&rng));
        pm8[i] = (float)(-0.5 + 1.0 * rng_u01(&rng));
        pm_sum += pm8[i];
    }
    pm8[0] -= (float)pm_sum; // zero net accelerating power (zero COI drift)
    for (uint32_t i = 0u; i < G; i++) {
        for (uint32_t j = i + 1u; j < G; j++) {
            const float b = (float)(0.5 + 1.5 * rng_u01(&rng));
            yb8[i * G + j] = b;
            yb8[j * G + i] = b;
        }
    }
    // Initial Hamiltonian energy V0.
    double v0 = 0.0;
    for (uint32_t i = 0u; i < G; i++) {
        v0 += 0.5 * (double)m8[i] * omg8_0[i] * omg8_0[i] -
              (double)pm8[i] * del8_0[i];
        for (uint32_t j = i + 1u; j < G; j++) {
            v0 -= (double)e8[i] * e8[j] * yb8[i * G + j] *
                  cos((double)del8_0[i] - (double)del8_0[j]);
        }
    }
    float tf1[1] = {100.0f}, tc1[1] = {100.0f};
    uint32_t bk0[1] = {0u};
    float del8_o[8], omg8_o[8], msp1[1], cct1[1], eng1[1];
    uint32_t stb1[1];

    // Check BOTH RK4 and symplectic Velocity-Verlet over 500 steps!
    for (int im = 0; im < 2; im++) {
        bm_power_swing_desc sd8 = {
            G, 1u, 500u, 1u,
            im == 0 ? BM_POWER_INTEG_RK4 : BM_POWER_INTEG_VERLET, 0.002f, 0u};
        CHECK(bm_cpu_power_transient_swing_f32(&sd8, m8, d8, e8, NULL, yg8, yb8,
                                               pm8, del8_0, omg8_0, tf1, tc1,
                                               bk0, bk0, bk0, del8_o, omg8_o,
                                               NULL, msp1, cct1, eng1, stb1,
                                               NULL, NULL) == BM_OK);
        const double drift = fabs((double)eng1[0] - v0) / (fabs(v0) + 1.0);
        CHECK(drift < 1e-5);
    }
}

// ---------------------------------------------------------------------------
// Test 7: Pillar 6 — Short-Circuit Sequence Solve, Fortescue & Extreme Scales
// ---------------------------------------------------------------------------

static void test_short_circuit_cpu(void)
{
    const uint32_t n = 16u;
    const size_t nn = (size_t)n * n;
    float *y0r = (float *)calloc(nn, sizeof(float));
    float *y0i = (float *)calloc(nn, sizeof(float));
    float *y1r = (float *)calloc(nn, sizeof(float));
    float *y1i = (float *)calloc(nn, sizeof(float));
    float *y2r = (float *)calloc(nn, sizeof(float));
    float *y2i = (float *)calloc(nn, sizeof(float));
    uint64_t rng = 9191ull;

    // Build diagonally dominant symmetric sequence admittance matrices Y0, Y1, Y2.
    for (uint32_t i = 0u; i < n; i++) {
        y0r[i * n + i] = 0.5f;  y0i[i * n + i] = -4.0f;
        y1r[i * n + i] = 0.3f;  y1i[i * n + i] = -6.0f;
        y2r[i * n + i] = 0.35f; y2i[i * n + i] = -5.8f;
    }
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t j = (i + 1u) % n;
        const float g1 = (float)(0.2 + 0.3 * rng_u01(&rng));
        const float b1 = (float)(-3.0 - 2.0 * rng_u01(&rng));
        y1r[i * n + i] += g1; y1r[j * n + j] += g1;
        y1r[i * n + j] -= g1; y1r[j * n + i] -= g1;
        y1i[i * n + i] += b1; y1i[j * n + j] += b1;
        y1i[i * n + j] -= b1; y1i[j * n + i] -= b1;

        y0r[i * n + i] += 0.5f * g1; y0r[j * n + j] += 0.5f * g1;
        y0r[i * n + j] -= 0.5f * g1; y0r[j * n + i] -= 0.5f * g1;
        y0i[i * n + i] += 0.4f * b1; y0i[j * n + j] += 0.4f * b1;
        y0i[i * n + j] -= 0.4f * b1; y0i[j * n + i] -= 0.4f * b1;

        y2r[i * n + i] += g1; y2r[j * n + j] += g1;
        y2r[i * n + j] -= g1; y2r[j * n + i] -= g1;
        y2i[i * n + i] += 0.95f * b1; y2i[j * n + j] += 0.95f * b1;
        y2i[i * n + j] -= 0.95f * b1; y2i[j * n + i] -= 0.95f * b1;
    }

    float *z0r = (float *)malloc(nn * sizeof(float));
    float *z0i = (float *)malloc(nn * sizeof(float));
    float *z1r = (float *)malloc(nn * sizeof(float));
    float *z1i = (float *)malloc(nn * sizeof(float));
    float *z2r = (float *)malloc(nn * sizeof(float));
    float *z2i = (float *)malloc(nn * sizeof(float));
    CHECK(bm_power_build_zbus_f32(n, y0r, y0i, z0r, z0i) == BM_OK);
    CHECK(bm_power_build_zbus_f32(n, y1r, y1i, z1r, z1i) == BM_OK);
    CHECK(bm_power_build_zbus_f32(n, y2r, y2i, z2r, z2i) == BM_OK);

    float vpr[16], vpi[16];
    for (uint32_t i = 0u; i < n; i++) {
        const double ang = -0.15 + 0.30 * rng_u01(&rng);
        const double vm = 0.97 + 0.06 * rng_u01(&rng);
        vpr[i] = (float)(vm * cos(ang));
        vpi[i] = (float)(vm * sin(ang));
    }

    float if3r[16], if3i[16], if3m[16];
    float ifsr[16], ifsi[16], ifsm[16];
    float vmin3[16], vmaxs[16];
    uint32_t vsag3[16], vsags[16];
    float *vp3r = (float *)malloc(nn * sizeof(float));
    float *vp3i = (float *)malloc(nn * sizeof(float));

    // (a) Bolted fault (zf == NULL): exact zero voltage at faulted bus V_{k,k} == 0!
    bm_power_sc_desc scd = {n, BM_POWER_FAULT_BOTH, 0.85f, 0u};
    CHECK(bm_cpu_power_short_circuit_f32(&scd, z0r, z0i, z1r, z1i, z2r, z2i,
                                         vpr, vpi, NULL, NULL, if3r, if3i, if3m,
                                         ifsr, ifsi, ifsm, vmin3, vsag3, vmaxs,
                                         vsags, vp3r, vp3i, NULL, NULL) ==
          BM_OK);
    for (uint32_t k = 0u; k < n; k++) {
        CHECK(vp3r[k * n + k] == 0.0f && vp3i[k * n + k] == 0.0f);
    }

    // Independent pure-double Fortescue & sequence-network check!
    float ref_if3m[16], ref_ifsm[16], ref_vmin3[16], ref_vmaxs[16];
    const double s3h = sqrt(3.0) * 0.5;
    for (uint32_t k = 0u; k < n; k++) {
        const double zr1 = z1r[k * n + k], zi1 = z1i[k * n + k];
        const double d1 = zr1 * zr1 + zi1 * zi1;
        const double ifr = (vpr[k] * zr1 + vpi[k] * zi1) / d1;
        const double ifi = (vpi[k] * zr1 - vpr[k] * zi1) / d1;
        ref_if3m[k] = (float)hypot(ifr, ifi);

        const double zsr = (double)z0r[k * n + k] + zr1 + (double)z2r[k * n + k];
        const double zsi = (double)z0i[k * n + k] + zi1 + (double)z2i[k * n + k];
        const double ds = zsr * zsr + zsi * zsi;
        const double ia1r = (vpr[k] * zsr + vpi[k] * zsi) / ds;
        const double ia1i = (vpi[k] * zsr - vpr[k] * zsi) / ds;
        ref_ifsm[k] = (float)hypot(3.0 * ia1r, 3.0 * ia1i);

        double vm_min = 1e30, vm_max = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            const double vr3 = vpr[i] - (z1r[k * n + i] * ifr - z1i[k * n + i] * ifi);
            const double vi3 = vpi[i] - (z1r[k * n + i] * ifi + z1i[k * n + i] * ifr);
            if (i != k) {
                const double m3 = hypot(vr3, vi3);
                if (m3 < vm_min) vm_min = m3;
            }
            const double v0r = -(z0r[k * n + i] * ia1r - z0i[k * n + i] * ia1i);
            const double v0i = -(z0r[k * n + i] * ia1i + z0i[k * n + i] * ia1r);
            const double v1r = vpr[i] - (z1r[k * n + i] * ia1r - z1i[k * n + i] * ia1i);
            const double v1i = vpi[i] - (z1r[k * n + i] * ia1i + z1i[k * n + i] * ia1r);
            const double v2r = -(z2r[k * n + i] * ia1r - z2i[k * n + i] * ia1i);
            const double v2i = -(z2r[k * n + i] * ia1i + z2i[k * n + i] * ia1r);
            const double var = v0r + v1r + v2r, vai = v0i + v1i + v2i;
            const double vbr = v0r - 0.5 * (v1r + v2r) + s3h * (v1i - v2i);
            const double vbi = v0i - 0.5 * (v1i + v2i) - s3h * (v1r - v2r);
            const double vcr = v0r - 0.5 * (v1r + v2r) - s3h * (v1i - v2i);
            const double vci = v0i - 0.5 * (v1i + v2i) + s3h * (v1r - v2r);
            vm_max = fmax(vm_max, fmax(hypot(var, vai),
                                       fmax(hypot(vbr, vbi), hypot(vcr, vci))));
        }
        ref_vmin3[k] = (float)vm_min;
        ref_vmaxs[k] = (float)vm_max;
    }
    CHECK(rel_l2_f32(if3m, ref_if3m, n) < 1e-6);
    CHECK(rel_l2_f32(ifsm, ref_ifsm, n) < 1e-6);
    CHECK(rel_l2_f32(vmin3, ref_vmin3, n) < 1e-6);
    CHECK(rel_l2_f32(vmaxs, ref_vmaxs, n) < 1e-6);

    // (b) Extreme scales 1e-12 and 1e12: scaling V and Z by k keeps I_f invariant!
    const float scs[2] = {1e-12f, 1e12f};
    float *z0rs = (float *)malloc(nn * sizeof(float));
    float *z0is = (float *)malloc(nn * sizeof(float));
    float *z1rs = (float *)malloc(nn * sizeof(float));
    float *z1is = (float *)malloc(nn * sizeof(float));
    for (int s = 0; s < 2; s++) {
        const float k = scs[s];
        for (size_t i = 0u; i < nn; i++) {
            z0rs[i] = z0r[i] * k; z0is[i] = z0i[i] * k;
            z1rs[i] = z1r[i] * k; z1is[i] = z1i[i] * k;
        }
        float vprs[16], vpis[16], i3r[16], i3i[16], i3m[16];
        float isr[16], isi[16], ism[16], vm3s[16], vmx[16];
        for (uint32_t i = 0u; i < n; i++) {
            vprs[i] = vpr[i] * k;
            vpis[i] = vpi[i] * k;
        }
        bm_power_sc_desc sd_s = {n, BM_POWER_FAULT_BOTH, 0.85f * k, 0u};
        CHECK(bm_cpu_power_short_circuit_f32(&sd_s, z0rs, z0is, z1rs, z1is,
                                             NULL, NULL, vprs, vpis, NULL, NULL,
                                             i3r, i3i, i3m, isr, isi, ism, vm3s,
                                             vsag3, vmx, vsags, NULL, NULL,
                                             NULL, NULL) == BM_OK);
        CHECK(rel_l2_f32(i3m, ref_if3m, n) < 1e-5);
    }

    free(y0r); free(y0i); free(y1r); free(y1i); free(y2r); free(y2i);
    free(z0r); free(z0i); free(z1r); free(z1i); free(z2r); free(z2i);
    free(vp3r); free(vp3i); free(z0rs); free(z0is); free(z1rs); free(z1is);
}

// ---------------------------------------------------------------------------
// Test 8: 4-Thread Concurrent CPU TSan Stress & pthread_key_t TLS Cleanup
// ---------------------------------------------------------------------------

static void *cpu_tsan_worker(void *arg)
{
    const uint32_t tid = *(const uint32_t *)arg;
    test_grid g;
    test_grid_build(&g, 14u, 7000ull + tid, 0, 1);
    bm_power_params p = {2u, 0u};

    // 1. Y_bus mismatch
    const uint32_t B = 8u, N = g.n;
    float *vm = (float *)malloc((size_t)B * N * sizeof(float));
    float *va = (float *)calloc((size_t)B * N, sizeof(float));
    float *ps = (float *)calloc((size_t)B * N, sizeof(float));
    float *qs = (float *)calloc((size_t)B * N, sizeof(float));
    float *pc = (float *)malloc((size_t)B * N * sizeof(float));
    float *qc = (float *)malloc((size_t)B * N * sizeof(float));
    float *dp = (float *)malloc((size_t)B * N * sizeof(float));
    float *dq = (float *)malloc((size_t)B * N * sizeof(float));
    float mm[8];
    for (uint32_t i = 0u; i < B * N; i++) vm[i] = 1.0f;
    bm_power_ybus_desc yd = {N, g.m, g.nnz, B, 0u};
    CHECK(bm_cpu_power_ybus_mismatch_f32(&yd, g.br, g.gs, g.bs, g.btype,
                                         g.row_ptr, g.col_idx, vm, va, ps, qs,
                                         NULL, NULL, pc, qc, dp, dq, mm, &p,
                                         NULL) == BM_OK);

    // 2. ACPF
    float *vmo = (float *)malloc((size_t)B * N * sizeof(float));
    float *vao = (float *)malloc((size_t)B * N * sizeof(float));
    uint32_t it[8], cv[8];
    bm_power_acpf_desc ad = {N, g.m, g.nnz, B, BM_POWER_ACPF_FDLF_XB,
                             30u, 1e-4f, 0.2f, 2.0f, 0u};
    CHECK(bm_cpu_power_acpf_f32(&ad, g.br, g.gs, g.bs, g.btype, g.row_ptr,
                                g.col_idx, vm, va, ps, qs, NULL, NULL, vmo, vao,
                                pc, qc, mm, it, cv, NULL, &p, NULL) == BM_OK);

    // 3. Contingency N-1
    uint32_t *bf = (uint32_t *)malloc(g.m * sizeof(uint32_t));
    uint32_t *bt = (uint32_t *)malloc(g.m * sizeof(uint32_t));
    float *bb = (float *)malloc(g.m * sizeof(float));
    float *fm = (float *)malloc(g.m * sizeof(float));
    float *f0 = (float *)malloc(g.m * sizeof(float));
    uint32_t *oi = (uint32_t *)malloc(g.m * sizeof(uint32_t));
    for (uint32_t l = 0u; l < g.m; l++) {
        bf[l] = g.br[l].from_bus; bt[l] = g.br[l].to_bus;
        bb[l] = 1.0f / g.br[l].x; fm[l] = 2.0f; f0[l] = 0.2f; oi[l] = l;
    }
    float *xb = (float *)malloc((size_t)N * N * sizeof(float));
    CHECK(bm_power_build_dc_xbus_f32(N, g.m, bf, bt, bb, 0u, xb) == BM_OK);
    float *ml = (float *)malloc(g.m * sizeof(float));
    float *sv = (float *)malloc(g.m * sizeof(float));
    uint32_t *wb = (uint32_t *)malloc(g.m * sizeof(uint32_t));
    uint32_t *ov = (uint32_t *)malloc(g.m * sizeof(uint32_t));
    uint32_t *is = (uint32_t *)malloc(g.m * sizeof(uint32_t));
    bm_power_cont_desc cd = {N, g.m, g.m, 1u, 0u, 1e-5f, 0u};
    CHECK(bm_cpu_power_contingency_n1_f32(&cd, bf, bt, bb, fm, xb, oi, f0, ml,
                                          wb, ov, sv, is, NULL, NULL, &p,
                                          NULL) == BM_OK);

    // 4. DC-OPF
    uint32_t gb[4] = {0u, 3u, 6u, 10u};
    float c2[4] = {0.05f, 0.04f, 0.06f, 0.05f};
    float c1[4] = {10.0f, 12.0f, 15.0f, 18.0f};
    float pmn[4] = {0.0f, 0.0f, 0.0f, 0.0f}, pmx[4] = {100.0f, 100.0f, 100.0f, 100.0f};
    float pld[14];
    for (uint32_t i = 0u; i < N; i++) pld[i] = 5.0f;
    float pgo[4], tho[14], flo[64], lmpo[14], objo[1], pro[1], dro[1];
    uint32_t cgo[64], cvo[1];
    bm_power_dcopf_desc dd = {N, g.m, 4u, 1u, 0u, 300u, 1e-3f, 0.0f, 1.6f, 0u};
    CHECK(bm_cpu_power_dcopf_f32(&dd, bf, bt, bb, fm, xb, gb, c2, c1, pmn, pmx,
                                 pld, pgo, tho, flo, lmpo, cgo, objo, pro, dro,
                                 cvo, &p, NULL) == BM_OK);

    // 5. Swing
    float mi[4] = {0.05f, 0.06f, 0.07f, 0.05f};
    float di[4] = {0.01f, 0.01f, 0.01f, 0.01f};
    float em[4] = {1.0f, 1.0f, 1.0f, 1.0f};
    float yg[16] = {0}, yb[16] = {0, 1, 0, 1,  1, 0, 1, 0,  0, 1, 0, 1,  1, 0, 1, 0};
    float pm4[4] = {0.1f, -0.1f, 0.1f, -0.1f}, d04[4] = {0}, w04[4] = {0};
    float tf4[1] = {0.1f}, tc4[1] = {0.15f}, do4[4], wo4[4], sp4[1], cc4[1], en4[1];
    uint32_t bk4[1] = {0u}, st4[1];
    bm_power_swing_desc sd = {4u, 1u, 32u, 1u, BM_POWER_INTEG_RK4, 0.005f, 0u};
    CHECK(bm_cpu_power_transient_swing_f32(&sd, mi, di, em, NULL, yg, yb, pm4,
                                           d04, w04, tf4, tc4, bk4, bk4, bk4,
                                           do4, wo4, NULL, sp4, cc4, en4, st4,
                                           &p, NULL) == BM_OK);

    // 6. Short-circuit
    float z1r[16] = {0}, z1i[16] = {0}, vpr[4] = {1, 1, 1, 1}, vpi[4] = {0};
    for (int i = 0; i < 4; i++) { z1r[i * 4 + i] = 0.05f; z1i[i * 4 + i] = 0.2f; }
    float i3r[4], i3i[4], i3m[4], vm3[4];
    uint32_t sg3[4];
    bm_power_sc_desc scd = {4u, BM_POWER_FAULT_3PH, 0.85f, 0u};
    CHECK(bm_cpu_power_short_circuit_f32(&scd, NULL, NULL, z1r, z1i, NULL, NULL,
                                         vpr, vpi, NULL, NULL, i3r, i3i, i3m,
                                         NULL, NULL, NULL, vm3, sg3, NULL, NULL,
                                         NULL, NULL, &p, NULL) == BM_OK);

    free(vm); free(va); free(ps); free(qs); free(pc); free(qc);
    free(dp); free(dq); free(vmo); free(vao);
    free(bf); free(bt); free(bb); free(fm); free(f0); free(oi);
    free(xb); free(ml); free(sv); free(wb); free(ov); free(is);
    test_grid_free(&g);
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    uint32_t ids[4] = {0u, 1u, 2u, 3u};
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &ids[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
    }
}

int main(int argc, char **argv)
{
    (void)argc;
    (void)argv;
    @autoreleasepool {
        test_validation_and_priority();
        test_ybus_mismatch_cpu();
        test_acpf_cpu();
        test_contingency_n1_cpu();
        test_dcopf_cpu();
        test_transient_swing_cpu();
        test_short_circuit_cpu();
        test_cpu_tsan();
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_power: %d failure(s)\n", g_failures);
        return EXIT_FAILURE;
    }
    printf("test_power: all checks passed\n");
    return EXIT_SUCCESS;
}
