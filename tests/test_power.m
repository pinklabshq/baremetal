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

#include <baremetal/power.h>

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

// ---------------------------------------------------------------------------
// Hardware Tests (power_hw): Metal GPU, AUTO, HETERO, Private, _encode, TSan
// ---------------------------------------------------------------------------

static id<MTLBuffer> hw_buf_shared(id<MTLDevice> dev, const void *src,
                                   size_t bytes)
{
    size_t alloc = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> b = [dev newBufferWithLength:alloc
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    if (b && src && bytes > 0u) memcpy([b contents], src, bytes);
    else if (b) memset([b contents], 0, alloc);
    return b;
}

static id<MTLBuffer> hw_buf_canary(id<MTLDevice> dev, const void *src,
                                   size_t bytes, size_t off)
{
    size_t total = off + bytes + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    if (b) {
        uint8_t *p = (uint8_t *)[b contents];
        memset(p, 0xA5, total);
        if (src && bytes > 0u) memcpy(p + off, src, bytes);
        else if (bytes > 0u) memset(p + off, 0, bytes);
    }
    return b;
}

static void hw_check_canaries(id<MTLBuffer> b, size_t bytes, size_t off)
{
    const uint8_t *p = (const uint8_t *)[b contents];
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5) {
            CHECK(p[i] == 0xA5);
            return;
        }
    }
    for (size_t i = off + bytes; i < off + bytes + 64u; i++) {
        if (p[i] != 0xA5) {
            CHECK(p[i] == 0xA5);
            return;
        }
    }
}

static id<MTLBuffer> hw_buf_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                    const void *src, size_t bytes)
{
    size_t alloc = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> priv =
        [dev newBufferWithLength:alloc options:MTLResourceStorageModePrivate];
    CHECK(priv != nil);
    if (!priv) return nil;
    id<MTLBuffer> stg = hw_buf_shared(dev, src, alloc);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:stg
             sourceOffset:0u
                 toBuffer:priv
        destinationOffset:0u
                     size:alloc];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK([cb status] == MTLCommandBufferStatusCompleted);
    return priv;
}

static void hw_read_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                            id<MTLBuffer> priv, void *dst, size_t bytes)
{
    id<MTLBuffer> stg =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:priv
             sourceOffset:0u
                 toBuffer:stg
        destinationOffset:0u
                     size:bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK([cb status] == MTLCommandBufferStatusCompleted);
    memcpy(dst, [stg contents], bytes);
}

// Helper to create deterministic valid AC power flow inputs for grid g.
static void hw_fill_acpf_inputs(const test_grid *g, uint32_t B, uint64_t seed,
                                float *vm0, float *va0, float *ps, float *qs)
{
    const uint32_t N = g->n;
    uint64_t st = seed;
    for (uint32_t s = 0u; s < B; s++) {
        const float scale = 0.85f + 0.30f * (float)s / (float)(B > 1u ? B - 1u : 1u);
        for (uint32_t i = 0u; i < N; i++) {
            vm0[s * N + i] = (g->btype[i] == BM_POWER_BUS_PQ) ? 1.0f : 1.02f;
            va0[s * N + i] = 0.0f;
            if (g->btype[i] == BM_POWER_BUS_SLACK) {
                ps[s * N + i] = 0.0f;
                qs[s * N + i] = 0.0f;
            } else if (g->btype[i] == BM_POWER_BUS_PV) {
                ps[s * N + i] = (float)((0.15 + 0.15 * rng_u01(&st)) * scale);
                qs[s * N + i] = 0.0f;
            } else {
                ps[s * N + i] = (float)(-(0.04 + 0.06 * rng_u01(&st)) * scale);
                qs[s * N + i] = (float)(-(0.01 + 0.02 * rng_u01(&st)) * scale);
            }
        }
    }
}

static void test_hw_all_modes_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_power *ctxs[4] = {NULL, NULL, NULL, NULL};
    const bm_power_mode modes[4] = {BM_POWER_CPU, BM_POWER_GPU, BM_POWER_AUTO,
                                    BM_POWER_HETERO};
    char msg[256] = {0};
    for (int m = 0; m < 4; m++) {
        bm_status st = bm_gpu_power_create((__bridge void *)dev, (__bridge void *)q,
                                           modes[m], &ctxs[m], msg, sizeof msg);
        if (st != BM_OK) {
            fprintf(stderr, "bm_gpu_power_create(mode=%d) failed (%d): %s\n",
                    m, (int)st, msg);
        }
        CHECK(st == BM_OK);
        CHECK(ctxs[m] != NULL);
    }
    if (!ctxs[0] || !ctxs[1] || !ctxs[2] || !ctxs[3]) {
        for (int m = 0; m < 4; m++) bm_gpu_power_free(ctxs[m]);
        return;
    }

    // ---- Pillar 1: Y_bus + Kirchhoff mismatch (N = 64, B = 64) ----
    {
        test_grid g;
        test_grid_build(&g, 64u, 16701ull, 0, 1);
        const uint32_t N = g.n, M = g.m, NNZ = g.nnz, B = 64u;
        float *vm = (float *)malloc((size_t)B * N * sizeof(float));
        float *va = (float *)malloc((size_t)B * N * sizeof(float));
        float *ps = (float *)malloc((size_t)B * N * sizeof(float));
        float *qs = (float *)malloc((size_t)B * N * sizeof(float));
        uint64_t rng = 16702ull;
        for (size_t i = 0u; i < (size_t)B * N; i++) {
            vm[i] = (float)(0.95 + 0.10 * rng_u01(&rng));
            va[i] = (float)(-0.15 + 0.30 * rng_u01(&rng));
            ps[i] = (float)(-0.3 + 0.6 * rng_u01(&rng));
            qs[i] = (float)(-0.15 + 0.3 * rng_u01(&rng));
        }
        float *r_yg = (float *)malloc(NNZ * sizeof(float));
        float *r_yb = (float *)malloc(NNZ * sizeof(float));
        float *r_pc = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_qc = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_dp = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_dq = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_mm = (float *)malloc(B * sizeof(float));
        bm_power_ybus_desc yd = {N, M, NNZ, B, 0u};
        CHECK(bm_cpu_power_ybus_mismatch_f32(&yd, g.br, g.gs, g.bs, g.btype,
                                             g.row_ptr, g.col_idx, vm, va, ps,
                                             qs, r_yg, r_yb, r_pc, r_qc, r_dp,
                                             r_dq, r_mm, NULL, NULL) == BM_OK);

        id<MTLBuffer> b_br = hw_buf_shared(dev, g.br, M * sizeof(bm_power_branch));
        id<MTLBuffer> b_gs = hw_buf_shared(dev, g.gs, N * sizeof(float));
        id<MTLBuffer> b_bs = hw_buf_shared(dev, g.bs, N * sizeof(float));
        id<MTLBuffer> b_bt = hw_buf_shared(dev, g.btype, N * sizeof(uint32_t));
        id<MTLBuffer> b_rp = hw_buf_shared(dev, g.row_ptr, (N + 1u) * sizeof(uint32_t));
        id<MTLBuffer> b_ci = hw_buf_shared(dev, g.col_idx, NNZ * sizeof(uint32_t));
        id<MTLBuffer> b_vm = hw_buf_shared(dev, vm, (size_t)B * N * sizeof(float));
        id<MTLBuffer> b_va = hw_buf_shared(dev, va, (size_t)B * N * sizeof(float));
        id<MTLBuffer> b_ps = hw_buf_shared(dev, ps, (size_t)B * N * sizeof(float));
        id<MTLBuffer> b_qs = hw_buf_shared(dev, qs, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_yg = hw_buf_shared(dev, NULL, NNZ * sizeof(float));
        id<MTLBuffer> o_yb = hw_buf_shared(dev, NULL, NNZ * sizeof(float));
        id<MTLBuffer> o_pc = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_qc = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_dp = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_dq = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_mm = hw_buf_shared(dev, NULL, B * sizeof(float));

        for (int mi = 0; mi < 4; mi++) {
            bm_power_info info = {0};
            CHECK(bm_gpu_power_ybus_mismatch_f32(
                      ctxs[mi], &yd, (__bridge void *)b_br, (__bridge void *)b_gs,
                      (__bridge void *)b_bs, (__bridge void *)b_bt,
                      (__bridge void *)b_rp, (__bridge void *)b_ci,
                      (__bridge void *)b_vm, (__bridge void *)b_va,
                      (__bridge void *)b_ps, (__bridge void *)b_qs,
                      (__bridge void *)o_yg, (__bridge void *)o_yb,
                      (__bridge void *)o_pc, (__bridge void *)o_qc,
                      (__bridge void *)o_dp, (__bridge void *)o_dq,
                      (__bridge void *)o_mm, NULL, &info) == BM_OK);
            CHECK(rel_l2_f32((const float *)[o_yg contents], r_yg, NNZ) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_yb contents], r_yb, NNZ) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_pc contents], r_pc, (size_t)B * N) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_qc contents], r_qc, (size_t)B * N) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_dp contents], r_dp, (size_t)B * N) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_dq contents], r_dq, (size_t)B * N) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_mm contents], r_mm, B) < 1e-5);
        }

        // GPU NONFINITE > RANGE status priority check on device!
        uint32_t bad_ci = N + 5u;
        ((uint32_t *)[b_ci contents])[0] = bad_ci;
        CHECK(bm_gpu_power_ybus_mismatch_f32(
                  ctxs[1], &yd, (__bridge void *)b_br, (__bridge void *)b_gs,
                  (__bridge void *)b_bs, (__bridge void *)b_bt,
                  (__bridge void *)b_rp, (__bridge void *)b_ci,
                  (__bridge void *)b_vm, (__bridge void *)b_va,
                  (__bridge void *)b_ps, (__bridge void *)b_qs,
                  NULL, NULL, (__bridge void *)o_pc, (__bridge void *)o_qc,
                  (__bridge void *)o_dp, (__bridge void *)o_dq,
                  (__bridge void *)o_mm, NULL, NULL) == BM_ERR_RANGE);
        ((float *)[b_vm contents])[3] = NAN;
        CHECK(bm_gpu_power_ybus_mismatch_f32(
                  ctxs[1], &yd, (__bridge void *)b_br, (__bridge void *)b_gs,
                  (__bridge void *)b_bs, (__bridge void *)b_bt,
                  (__bridge void *)b_rp, (__bridge void *)b_ci,
                  (__bridge void *)b_vm, (__bridge void *)b_va,
                  (__bridge void *)b_ps, (__bridge void *)b_qs,
                  NULL, NULL, (__bridge void *)o_pc, (__bridge void *)o_qc,
                  (__bridge void *)o_dp, (__bridge void *)o_dq,
                  (__bridge void *)o_mm, NULL, NULL) == BM_ERR_NONFINITE);

        free(vm); free(va); free(ps); free(qs);
        free(r_yg); free(r_yb); free(r_pc); free(r_qc);
        free(r_dp); free(r_dq); free(r_mm);
        test_grid_free(&g);
    }

    // ---- Pillar 2: Batched AC Power Flow (FDLF_XB, FDLF_BX, NR + Q-limits) ----
    {
        test_grid g;
        test_grid_build(&g, 30u, 16703ull, 0, 1);
        const uint32_t N = g.n, M = g.m, NNZ = g.nnz, B = 64u;
        float *vm0 = (float *)malloc((size_t)B * N * sizeof(float));
        float *va0 = (float *)malloc((size_t)B * N * sizeof(float));
        float *ps = (float *)malloc((size_t)B * N * sizeof(float));
        float *qs = (float *)malloc((size_t)B * N * sizeof(float));
        hw_fill_acpf_inputs(&g, B, 16704ull, vm0, va0, ps, qs);
        float *qmin = (float *)malloc(N * sizeof(float));
        float *qmax = (float *)malloc(N * sizeof(float));
        for (uint32_t i = 0u; i < N; i++) {
            qmin[i] = -0.05f;
            qmax[i] = 0.05f; // deliberately tight to trigger PV -> PQ switching
        }

        id<MTLBuffer> b_br = hw_buf_shared(dev, g.br, M * sizeof(bm_power_branch));
        id<MTLBuffer> b_gs = hw_buf_shared(dev, g.gs, N * sizeof(float));
        id<MTLBuffer> b_bs = hw_buf_shared(dev, g.bs, N * sizeof(float));
        id<MTLBuffer> b_bt = hw_buf_shared(dev, g.btype, N * sizeof(uint32_t));
        id<MTLBuffer> b_rp = hw_buf_shared(dev, g.row_ptr, (N + 1u) * sizeof(uint32_t));
        id<MTLBuffer> b_ci = hw_buf_shared(dev, g.col_idx, NNZ * sizeof(uint32_t));
        id<MTLBuffer> b_vm0 = hw_buf_shared(dev, vm0, (size_t)B * N * sizeof(float));
        id<MTLBuffer> b_va0 = hw_buf_shared(dev, va0, (size_t)B * N * sizeof(float));
        id<MTLBuffer> b_ps = hw_buf_shared(dev, ps, (size_t)B * N * sizeof(float));
        id<MTLBuffer> b_qs = hw_buf_shared(dev, qs, (size_t)B * N * sizeof(float));
        id<MTLBuffer> b_qmn = hw_buf_shared(dev, qmin, N * sizeof(float));
        id<MTLBuffer> b_qmx = hw_buf_shared(dev, qmax, N * sizeof(float));

        id<MTLBuffer> o_vm = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_va = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_pc = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_qc = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_mm = hw_buf_shared(dev, NULL, B * sizeof(float));
        id<MTLBuffer> o_it = hw_buf_shared(dev, NULL, B * sizeof(uint32_t));
        id<MTLBuffer> o_cv = hw_buf_shared(dev, NULL, B * sizeof(uint32_t));
        id<MTLBuffer> o_bt = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(uint32_t));

        float *r_vm = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_va = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_pc = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_qc = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_mm = (float *)malloc(B * sizeof(float));
        uint32_t *r_it = (uint32_t *)malloc(B * sizeof(uint32_t));
        uint32_t *r_cv = (uint32_t *)malloc(B * sizeof(uint32_t));
        uint32_t *r_bt = (uint32_t *)malloc((size_t)B * N * sizeof(uint32_t));

        const uint32_t meths[3] = {BM_POWER_ACPF_FDLF_XB, BM_POWER_ACPF_FDLF_BX,
                                   BM_POWER_ACPF_NR};
        for (int km = 0; km < 3; km++) {
            const int use_q = (km == 0 || km == 2);
            bm_power_acpf_desc ad = {N, M, NNZ, B, meths[km],
                                     km == 2 ? 25u : 40u, 1e-4f, 0.2f, 2.0f,
                                     use_q ? BM_POWER_ACPF_ENFORCE_QLIM : 0u};
            CHECK(bm_cpu_power_acpf_f32(&ad, g.br, g.gs, g.bs, g.btype,
                                        g.row_ptr, g.col_idx, vm0, va0, ps, qs,
                                        use_q ? qmin : NULL, use_q ? qmax : NULL,
                                        r_vm, r_va, r_pc, r_qc, r_mm, r_it,
                                        r_cv, use_q ? r_bt : NULL, NULL,
                                        NULL) == BM_OK);
            for (uint32_t s = 0u; s < B; s++) CHECK(r_cv[s] == 1u);

            for (int mi = 0; mi < 4; mi++) {
                bm_power_info info = {0};
                CHECK(bm_gpu_power_acpf_f32(
                          ctxs[mi], &ad, (__bridge void *)b_br,
                          (__bridge void *)b_gs, (__bridge void *)b_bs,
                          (__bridge void *)b_bt, (__bridge void *)b_rp,
                          (__bridge void *)b_ci, (__bridge void *)b_vm0,
                          (__bridge void *)b_va0, (__bridge void *)b_ps,
                          (__bridge void *)b_qs,
                          use_q ? (__bridge void *)b_qmn : NULL,
                          use_q ? (__bridge void *)b_qmx : NULL,
                          (__bridge void *)o_vm, (__bridge void *)o_va,
                          (__bridge void *)o_pc, (__bridge void *)o_qc,
                          (__bridge void *)o_mm, (__bridge void *)o_it,
                          (__bridge void *)o_cv,
                          use_q ? (__bridge void *)o_bt : NULL, NULL,
                          &info) == BM_OK);
                CHECK(max_abs_f32((const float *)[o_vm contents], r_vm,
                                  (size_t)B * N) < 3e-4);
                CHECK(max_abs_f32((const float *)[o_va contents], r_va,
                                  (size_t)B * N) < 3e-4);
                const uint32_t *cv = (const uint32_t *)[o_cv contents];
                for (uint32_t s = 0u; s < B; s++) CHECK(cv[s] == 1u);
                if (use_q) {
                    const uint32_t *bt = (const uint32_t *)[o_bt contents];
                    uint32_t mismatches = 0u;
                    for (size_t i = 0u; i < (size_t)B * N; i++) {
                        if (bt[i] != r_bt[i]) mismatches++;
                    }
                    CHECK(mismatches == 0u);
                }
            }
        }
        free(vm0); free(va0); free(ps); free(qs); free(qmin); free(qmax);
        free(r_vm); free(r_va); free(r_pc); free(r_qc);
        free(r_mm); free(r_it); free(r_cv); free(r_bt);
        test_grid_free(&g);
    }

    // ---- Pillar 3: Woodbury N-1 Contingency Screening (B = 1 & B = 64 + bridge) ----
    {
        test_grid g;
        test_grid_build(&g, 64u, 16705ull, 1, 0);
        const uint32_t N = g.n + 1u; // add 1 radial bridge bus
        const uint32_t M = g.m + 1u;
        const uint32_t K = 64u;
        const uint32_t B = 64u;
        uint32_t *bf = (uint32_t *)malloc(M * sizeof(uint32_t));
        uint32_t *bt = (uint32_t *)malloc(M * sizeof(uint32_t));
        float *bb = (float *)malloc(M * sizeof(float));
        float *fm = (float *)malloc(M * sizeof(float));
        for (uint32_t l = 0u; l < g.m; l++) {
            bf[l] = g.br[l].from_bus;
            bt[l] = g.br[l].to_bus;
            bb[l] = 1.0f / g.br[l].x;
            fm[l] = 1.0f;
        }
        // Bridge branch at index g.m connecting bus (g.n - 1) to radial bus g.n.
        bf[g.m] = g.n - 1u;
        bt[g.m] = g.n;
        bb[g.m] = 10.0f;
        fm[g.m] = 1.0f;

        float *xb = (float *)malloc((size_t)N * N * sizeof(float));
        CHECK(bm_power_build_dc_xbus_f32(N, M, bf, bt, bb, 0u, xb) == BM_OK);
        uint32_t *oi = (uint32_t *)malloc(K * sizeof(uint32_t));
        for (uint32_t c = 0u; c < K - 1u; c++) oi[c] = c;
        oi[K - 1u] = g.m; // bridge outage!

        float *f0 = (float *)malloc((size_t)B * M * sizeof(float));
        uint64_t rng = 16706ull;
        for (size_t i = 0u; i < (size_t)B * M; i++) {
            f0[i] = (float)(-0.85 + 1.70 * rng_u01(&rng));
        }
        float *r_ml = (float *)malloc((size_t)B * K * sizeof(float));
        uint32_t *r_wb = (uint32_t *)malloc((size_t)B * K * sizeof(uint32_t));
        uint32_t *r_ov = (uint32_t *)malloc((size_t)B * K * sizeof(uint32_t));
        float *r_sv = (float *)malloc((size_t)B * K * sizeof(float));
        uint32_t *r_is = (uint32_t *)malloc(K * sizeof(uint32_t));
        float *r_ld = (float *)malloc((size_t)K * M * sizeof(float));
        float *r_pf = (float *)malloc((size_t)B * K * M * sizeof(float));

        bm_power_cont_desc cd = {N, M, K, B, 0u, 1e-5f, 0u};
        CHECK(bm_cpu_power_contingency_n1_f32(&cd, bf, bt, bb, fm, xb, oi, f0,
                                              r_ml, r_wb, r_ov, r_sv, r_is,
                                              r_ld, r_pf, NULL, NULL) == BM_OK);
        CHECK(r_is[K - 1u] == 1u);

        id<MTLBuffer> b_bf = hw_buf_shared(dev, bf, M * sizeof(uint32_t));
        id<MTLBuffer> b_bt = hw_buf_shared(dev, bt, M * sizeof(uint32_t));
        id<MTLBuffer> b_bb = hw_buf_shared(dev, bb, M * sizeof(float));
        id<MTLBuffer> b_fm = hw_buf_shared(dev, fm, M * sizeof(float));
        id<MTLBuffer> b_xb = hw_buf_shared(dev, xb, (size_t)N * N * sizeof(float));
        id<MTLBuffer> b_oi = hw_buf_shared(dev, oi, K * sizeof(uint32_t));
        id<MTLBuffer> b_f0 = hw_buf_shared(dev, f0, (size_t)B * M * sizeof(float));
        id<MTLBuffer> o_ml = hw_buf_shared(dev, NULL, (size_t)B * K * sizeof(float));
        id<MTLBuffer> o_wb = hw_buf_shared(dev, NULL, (size_t)B * K * sizeof(uint32_t));
        id<MTLBuffer> o_ov = hw_buf_shared(dev, NULL, (size_t)B * K * sizeof(uint32_t));
        id<MTLBuffer> o_sv = hw_buf_shared(dev, NULL, (size_t)B * K * sizeof(float));
        id<MTLBuffer> o_is = hw_buf_shared(dev, NULL, K * sizeof(uint32_t));
        id<MTLBuffer> o_ld = hw_buf_shared(dev, NULL, (size_t)K * M * sizeof(float));
        id<MTLBuffer> o_pf = hw_buf_shared(dev, NULL, (size_t)B * K * M * sizeof(float));

        for (int mi = 0; mi < 4; mi++) {
            bm_power_info info = {0};
            CHECK(bm_gpu_power_contingency_n1_f32(
                      ctxs[mi], &cd, (__bridge void *)b_bf, (__bridge void *)b_bt,
                      (__bridge void *)b_bb, (__bridge void *)b_fm,
                      (__bridge void *)b_xb, (__bridge void *)b_oi,
                      (__bridge void *)b_f0, (__bridge void *)o_ml,
                      (__bridge void *)o_wb, (__bridge void *)o_ov,
                      (__bridge void *)o_sv, (__bridge void *)o_is,
                      (__bridge void *)o_ld, (__bridge void *)o_pf, NULL,
                      &info) == BM_OK);
            CHECK(rel_l2_f32((const float *)[o_ml contents], r_ml, (size_t)B * K) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_sv contents], r_sv, (size_t)B * K) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_ld contents], r_ld, (size_t)K * M) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_pf contents], r_pf, (size_t)B * K * M) < 1e-5);
            CHECK(memcmp([o_is contents], r_is, K * sizeof(uint32_t)) == 0);
            CHECK(memcmp([o_ov contents], r_ov, (size_t)B * K * sizeof(uint32_t)) == 0);
        }
        free(bf); free(bt); free(bb); free(fm); free(xb); free(oi); free(f0);
        free(r_ml); free(r_wb); free(r_ov); free(r_sv); free(r_is); free(r_ld); free(r_pf);
        test_grid_free(&g);
    }

    // ---- Pillar 4: Batched DC-OPF (N = 30 MMA tiled + N = 140 general path) ----
    {
        const uint32_t n_cases[2] = {30u, 140u};
        const uint32_t b_cases[2] = {64u, 8u};
        for (int ci = 0; ci < 2; ci++) {
            test_grid g;
            test_grid_build(&g, n_cases[ci], 16707ull + (uint64_t)ci, 1, 0);
            const uint32_t N = g.n, M = g.m, G = (ci == 0 ? 8u : 16u), B = b_cases[ci];
            uint32_t *bf = (uint32_t *)malloc(M * sizeof(uint32_t));
            uint32_t *bt = (uint32_t *)malloc(M * sizeof(uint32_t));
            float *bb = (float *)malloc(M * sizeof(float));
            float *fm = (float *)malloc(M * sizeof(float));
            for (uint32_t l = 0u; l < M; l++) {
                bf[l] = g.br[l].from_bus;
                bt[l] = g.br[l].to_bus;
                bb[l] = 1.0f / g.br[l].x;
                fm[l] = 60.0f;
            }
            float *xb = (float *)malloc((size_t)N * N * sizeof(float));
            CHECK(bm_power_build_dc_xbus_f32(N, M, bf, bt, bb, 0u, xb) == BM_OK);
            uint32_t *gb = (uint32_t *)malloc(G * sizeof(uint32_t));
            float *c2 = (float *)malloc(G * sizeof(float));
            float *c1 = (float *)malloc(G * sizeof(float));
            for (uint32_t k = 0u; k < G; k++) {
                gb[k] = (k * (N / G)) % N;
                c2[k] = 0.04f + 0.01f * (float)(k % 4u);
                c1[k] = 10.0f + 2.5f * (float)k;
            }
            float *pmn = (float *)malloc((size_t)B * G * sizeof(float));
            float *pmx = (float *)malloc((size_t)B * G * sizeof(float));
            float *pld = (float *)malloc((size_t)B * N * sizeof(float));
            uint64_t rng = 16708ull + (uint64_t)ci;
            for (uint32_t s = 0u; s < B; s++) {
                for (uint32_t k = 0u; k < G; k++) {
                    pmn[s * G + k] = 2.0f;
                    pmx[s * G + k] = 200.0f;
                }
                for (uint32_t i = 0u; i < N; i++) {
                    pld[s * N + i] = (float)(4.0 + 3.0 * rng_u01(&rng));
                }
            }

            float *r_pg = (float *)malloc((size_t)B * G * sizeof(float));
            float *r_th = (float *)malloc((size_t)B * N * sizeof(float));
            float *r_fl = (float *)malloc((size_t)B * M * sizeof(float));
            float *r_lm = (float *)malloc((size_t)B * N * sizeof(float));
            uint32_t *r_cg = (uint32_t *)malloc((size_t)B * M * sizeof(uint32_t));
            float *r_ob = (float *)malloc(B * sizeof(float));
            float *r_pr = (float *)malloc(B * sizeof(float));
            float *r_dr = (float *)malloc(B * sizeof(float));
            uint32_t *r_cv = (uint32_t *)malloc(B * sizeof(uint32_t));
            bm_power_dcopf_desc dd = {N, M, G, B, 0u, 800u, 1e-4f, 0.0f, 1.6f, 0u};
            CHECK(bm_cpu_power_dcopf_f32(&dd, bf, bt, bb, fm, xb, gb, c2, c1,
                                         pmn, pmx, pld, r_pg, r_th, r_fl, r_lm,
                                         r_cg, r_ob, r_pr, r_dr, r_cv, NULL,
                                         NULL) == BM_OK);
            for (uint32_t s = 0u; s < B; s++) CHECK(r_cv[s] == 1u);

            id<MTLBuffer> b_bf = hw_buf_shared(dev, bf, M * sizeof(uint32_t));
            id<MTLBuffer> b_bt = hw_buf_shared(dev, bt, M * sizeof(uint32_t));
            id<MTLBuffer> b_bb = hw_buf_shared(dev, bb, M * sizeof(float));
            id<MTLBuffer> b_fm = hw_buf_shared(dev, fm, M * sizeof(float));
            id<MTLBuffer> b_xb = hw_buf_shared(dev, xb, (size_t)N * N * sizeof(float));
            id<MTLBuffer> b_gb = hw_buf_shared(dev, gb, G * sizeof(uint32_t));
            id<MTLBuffer> b_c2 = hw_buf_shared(dev, c2, G * sizeof(float));
            id<MTLBuffer> b_c1 = hw_buf_shared(dev, c1, G * sizeof(float));
            id<MTLBuffer> b_mn = hw_buf_shared(dev, pmn, (size_t)B * G * sizeof(float));
            id<MTLBuffer> b_mx = hw_buf_shared(dev, pmx, (size_t)B * G * sizeof(float));
            id<MTLBuffer> b_pl = hw_buf_shared(dev, pld, (size_t)B * N * sizeof(float));
            id<MTLBuffer> o_pg = hw_buf_shared(dev, NULL, (size_t)B * G * sizeof(float));
            id<MTLBuffer> o_th = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
            id<MTLBuffer> o_fl = hw_buf_shared(dev, NULL, (size_t)B * M * sizeof(float));
            id<MTLBuffer> o_lm = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
            id<MTLBuffer> o_cg = hw_buf_shared(dev, NULL, (size_t)B * M * sizeof(uint32_t));
            id<MTLBuffer> o_ob = hw_buf_shared(dev, NULL, B * sizeof(float));
            id<MTLBuffer> o_pr = hw_buf_shared(dev, NULL, B * sizeof(float));
            id<MTLBuffer> o_dr = hw_buf_shared(dev, NULL, B * sizeof(float));
            id<MTLBuffer> o_cv = hw_buf_shared(dev, NULL, B * sizeof(uint32_t));

            for (int mi = 0; mi < 4; mi++) {
                bm_power_info info = {0};
                CHECK(bm_gpu_power_dcopf_f32(
                          ctxs[mi], &dd, (__bridge void *)b_bf,
                          (__bridge void *)b_bt, (__bridge void *)b_bb,
                          (__bridge void *)b_fm, (__bridge void *)b_xb,
                          (__bridge void *)b_gb, (__bridge void *)b_c2,
                          (__bridge void *)b_c1, (__bridge void *)b_mn,
                          (__bridge void *)b_mx, (__bridge void *)b_pl,
                          (__bridge void *)o_pg, (__bridge void *)o_th,
                          (__bridge void *)o_fl, (__bridge void *)o_lm,
                          (__bridge void *)o_cg, (__bridge void *)o_ob,
                          (__bridge void *)o_pr, (__bridge void *)o_dr,
                          (__bridge void *)o_cv, NULL, &info) == BM_OK);
                CHECK(rel_l2_f32((const float *)[o_pg contents], r_pg, (size_t)B * G) < 5e-3);
                CHECK(rel_l2_f32((const float *)[o_fl contents], r_fl, (size_t)B * M) < 5e-3);
                CHECK(rel_l2_f32((const float *)[o_lm contents], r_lm, (size_t)B * N) < 5e-3);
                CHECK(rel_l2_f32((const float *)[o_ob contents], r_ob, B) < 5e-3);
                const uint32_t *cv = (const uint32_t *)[o_cv contents];
                for (uint32_t s = 0u; s < B; s++) CHECK(cv[s] == 1u);
            }
            free(bf); free(bt); free(bb); free(fm); free(xb);
            free(gb); free(c2); free(c1); free(pmn); free(pmx); free(pld);
            free(r_pg); free(r_th); free(r_fl); free(r_lm); free(r_cg);
            free(r_ob); free(r_pr); free(r_dr); free(r_cv);
            test_grid_free(&g);
        }
    }

    // ---- Pillar 5: Multi-Machine Swing Stability (G=16, G=48, G=264; RK4 & Verlet) ----
    {
        const uint32_t g_cases[3] = {16u, 48u, 264u};
        const uint32_t b_cases[3] = {64u, 64u, 4u};
        const uint32_t t_cases[3] = {64u, 64u, 8u};
        for (int ci = 0; ci < 3; ci++) {
            const uint32_t G = g_cases[ci], B = b_cases[ci], T = t_cases[ci], K = 2u;
            float *m_in = (float *)malloc(G * sizeof(float));
            float *d_in = (float *)malloc(G * sizeof(float));
            float *e_mg = (float *)malloc(G * sizeof(float));
            uint32_t *gf = (uint32_t *)calloc(G, sizeof(uint32_t));
            float *yg = (float *)calloc((size_t)K * G * G, sizeof(float));
            float *yb = (float *)calloc((size_t)K * G * G, sizeof(float));
            uint64_t rng = 16709ull + (uint64_t)ci;
            for (uint32_t i = 0u; i < G; i++) {
                m_in[i] = (float)(0.04 + 0.04 * rng_u01(&rng));
                d_in[i] = (float)(0.005 + 0.01 * rng_u01(&rng));
                e_mg[i] = (float)(1.0 + 0.08 * rng_u01(&rng));
            }
            gf[G - 1u] = BM_POWER_GEN_INFINITE;
            const float invG = 1.0f / (float)G;
            for (uint32_t bk = 0u; bk < K; bk++) {
                const float fac = (bk == 0u) ? 1.0f : 0.25f;
                for (uint32_t i = 0u; i < G; i++) {
                    yg[(size_t)bk * G * G + i * G + i] = 0.2f * fac;
                    for (uint32_t j = i + 1u; j < G; j++) {
                        const float b = (float)((0.5 + 1.5 * rng_u01(&rng)) * invG * fac);
                        yb[(size_t)bk * G * G + i * G + j] = b;
                        yb[(size_t)bk * G * G + j * G + i] = b;
                    }
                }
            }
            float *pm = (float *)malloc((size_t)B * G * sizeof(float));
            float *d0 = (float *)malloc((size_t)B * G * sizeof(float));
            float *w0 = (float *)malloc((size_t)B * G * sizeof(float));
            float *tf = (float *)malloc(B * sizeof(float));
            float *tc = (float *)malloc(B * sizeof(float));
            uint32_t *pre = (uint32_t *)calloc(B, sizeof(uint32_t));
            uint32_t *flt = (uint32_t *)malloc(B * sizeof(uint32_t));
            uint32_t *pst = (uint32_t *)calloc(B, sizeof(uint32_t));
            for (uint32_t s = 0u; s < B; s++) {
                tf[s] = 0.02f;
                tc[s] = 0.05f + 0.002f * (float)(s % 16u);
                flt[s] = 1u;
                for (uint32_t i = 0u; i < G; i++) {
                    pm[s * G + i] = (float)(-0.3 + 0.6 * rng_u01(&rng));
                    d0[s * G + i] = (float)(-0.2 + 0.4 * rng_u01(&rng));
                    w0[s * G + i] = 0.0f;
                }
                pm[s * G + (G - 1u)] = 0.0f;
                d0[s * G + (G - 1u)] = 0.0f;
            }
            const int want_traj = (ci == 0);
            float *r_do = (float *)malloc((size_t)B * G * sizeof(float));
            float *r_wo = (float *)malloc((size_t)B * G * sizeof(float));
            float *r_tr = want_traj ? (float *)malloc((size_t)B * T * G * sizeof(float)) : NULL;
            float *r_sp = (float *)malloc(B * sizeof(float));
            float *r_cc = (float *)malloc(B * sizeof(float));
            float *r_en = (float *)malloc(B * sizeof(float));
            uint32_t *r_st = (uint32_t *)malloc(B * sizeof(uint32_t));

            const uint32_t integ = (ci == 1) ? BM_POWER_INTEG_VERLET : BM_POWER_INTEG_RK4;
            bm_power_swing_desc sd = {G, B, T, K, integ, 0.004f, 0u};
            CHECK(bm_cpu_power_transient_swing_f32(&sd, m_in, d_in, e_mg, gf, yg,
                                                   yb, pm, d0, w0, tf, tc, pre,
                                                   flt, pst, r_do, r_wo, r_tr,
                                                   r_sp, r_cc, r_en, r_st, NULL,
                                                   NULL) == BM_OK);

            id<MTLBuffer> b_m = hw_buf_shared(dev, m_in, G * sizeof(float));
            id<MTLBuffer> b_d = hw_buf_shared(dev, d_in, G * sizeof(float));
            id<MTLBuffer> b_e = hw_buf_shared(dev, e_mg, G * sizeof(float));
            id<MTLBuffer> b_gf = hw_buf_shared(dev, gf, G * sizeof(uint32_t));
            id<MTLBuffer> b_yg = hw_buf_shared(dev, yg, (size_t)K * G * G * sizeof(float));
            id<MTLBuffer> b_yb = hw_buf_shared(dev, yb, (size_t)K * G * G * sizeof(float));
            id<MTLBuffer> b_pm = hw_buf_shared(dev, pm, (size_t)B * G * sizeof(float));
            id<MTLBuffer> b_d0 = hw_buf_shared(dev, d0, (size_t)B * G * sizeof(float));
            id<MTLBuffer> b_w0 = hw_buf_shared(dev, w0, (size_t)B * G * sizeof(float));
            id<MTLBuffer> b_tf = hw_buf_shared(dev, tf, B * sizeof(float));
            id<MTLBuffer> b_tc = hw_buf_shared(dev, tc, B * sizeof(float));
            id<MTLBuffer> b_pr = hw_buf_shared(dev, pre, B * sizeof(uint32_t));
            id<MTLBuffer> b_fl = hw_buf_shared(dev, flt, B * sizeof(uint32_t));
            id<MTLBuffer> b_ps = hw_buf_shared(dev, pst, B * sizeof(uint32_t));
            id<MTLBuffer> o_do = hw_buf_shared(dev, NULL, (size_t)B * G * sizeof(float));
            id<MTLBuffer> o_wo = hw_buf_shared(dev, NULL, (size_t)B * G * sizeof(float));
            id<MTLBuffer> o_tr = want_traj ? hw_buf_shared(dev, NULL, (size_t)B * T * G * sizeof(float)) : nil;
            id<MTLBuffer> o_sp = hw_buf_shared(dev, NULL, B * sizeof(float));
            id<MTLBuffer> o_cc = hw_buf_shared(dev, NULL, B * sizeof(float));
            id<MTLBuffer> o_en = hw_buf_shared(dev, NULL, B * sizeof(float));
            id<MTLBuffer> o_st = hw_buf_shared(dev, NULL, B * sizeof(uint32_t));

            for (int mi = 0; mi < 4; mi++) {
                bm_power_info info = {0};
                CHECK(bm_gpu_power_transient_swing_f32(
                          ctxs[mi], &sd, (__bridge void *)b_m, (__bridge void *)b_d,
                          (__bridge void *)b_e, (__bridge void *)b_gf,
                          (__bridge void *)b_yg, (__bridge void *)b_yb,
                          (__bridge void *)b_pm, (__bridge void *)b_d0,
                          (__bridge void *)b_w0, (__bridge void *)b_tf,
                          (__bridge void *)b_tc, (__bridge void *)b_pr,
                          (__bridge void *)b_fl, (__bridge void *)b_ps,
                          (__bridge void *)o_do, (__bridge void *)o_wo,
                          want_traj ? (__bridge void *)o_tr : NULL,
                          (__bridge void *)o_sp, (__bridge void *)o_cc,
                          (__bridge void *)o_en, (__bridge void *)o_st, NULL,
                          &info) == BM_OK);
                CHECK(rel_l2_f32((const float *)[o_do contents], r_do, (size_t)B * G) < 1e-4);
                CHECK(rel_l2_f32((const float *)[o_wo contents], r_wo, (size_t)B * G) < 1e-4);
                if (want_traj) {
                    CHECK(rel_l2_f32((const float *)[o_tr contents], r_tr,
                                     (size_t)B * T * G) < 1e-4);
                }
                CHECK(rel_l2_f32((const float *)[o_sp contents], r_sp, B) < 1e-4);
                CHECK(rel_l2_f32((const float *)[o_en contents], r_en, B) < 1e-4);
                CHECK(memcmp([o_st contents], r_st, B * sizeof(uint32_t)) == 0);
            }
            free(m_in); free(d_in); free(e_mg); free(gf); free(yg); free(yb);
            free(pm); free(d0); free(w0); free(tf); free(tc);
            free(pre); free(flt); free(pst);
            free(r_do); free(r_wo); free(r_tr); free(r_sp); free(r_cc); free(r_en); free(r_st);
        }
    }

    // ---- Pillar 6: Short-Circuit Symmetrical-Component Screening (N = 96) ----
    {
        const uint32_t N = 96u;
        const size_t NN = (size_t)N * N;
        float *z0r = (float *)calloc(NN, sizeof(float));
        float *z0i = (float *)calloc(NN, sizeof(float));
        float *z1r = (float *)calloc(NN, sizeof(float));
        float *z1i = (float *)calloc(NN, sizeof(float));
        float *z2r = (float *)calloc(NN, sizeof(float));
        float *z2i = (float *)calloc(NN, sizeof(float));
        float *vpr = (float *)malloc(N * sizeof(float));
        float *vpi = (float *)malloc(N * sizeof(float));
        uint64_t rng = 16712ull;
        for (uint32_t i = 0u; i < N; i++) {
            vpr[i] = (float)(0.98 + 0.04 * rng_u01(&rng));
            vpi[i] = (float)(-0.05 + 0.10 * rng_u01(&rng));
            for (uint32_t j = i; j < N; j++) {
                const float d = (i == j) ? 1.0f : 0.15f / (1.0f + (float)(j - i));
                const float r1 = (float)(0.02 + 0.02 * rng_u01(&rng)) * d;
                const float x1 = (float)(0.12 + 0.08 * rng_u01(&rng)) * d;
                z1r[i * N + j] = z1r[j * N + i] = r1;
                z1i[i * N + j] = z1i[j * N + i] = x1;
                z0r[i * N + j] = z0r[j * N + i] = 1.8f * r1;
                z0i[i * N + j] = z0i[j * N + i] = 2.1f * x1;
                z2r[i * N + j] = z2r[j * N + i] = 1.05f * r1;
                z2i[i * N + j] = z2i[j * N + i] = 0.98f * x1;
            }
        }
        float *r_i3r = (float *)malloc(N * sizeof(float));
        float *r_i3i = (float *)malloc(N * sizeof(float));
        float *r_i3m = (float *)malloc(N * sizeof(float));
        float *r_isr = (float *)malloc(N * sizeof(float));
        float *r_isi = (float *)malloc(N * sizeof(float));
        float *r_ism = (float *)malloc(N * sizeof(float));
        float *r_vm3 = (float *)malloc(N * sizeof(float));
        uint32_t *r_s3 = (uint32_t *)malloc(N * sizeof(uint32_t));
        float *r_vms = (float *)malloc(N * sizeof(float));
        uint32_t *r_ss = (uint32_t *)malloc(N * sizeof(uint32_t));
        float *r_p3r = (float *)malloc(NN * sizeof(float));
        float *r_p3i = (float *)malloc(NN * sizeof(float));

        bm_power_sc_desc scd = {N, BM_POWER_FAULT_BOTH, 0.85f, 0u};
        CHECK(bm_cpu_power_short_circuit_f32(
                  &scd, z0r, z0i, z1r, z1i, z2r, z2i, vpr, vpi, NULL, NULL,
                  r_i3r, r_i3i, r_i3m, r_isr, r_isi, r_ism, r_vm3, r_s3, r_vms,
                  r_ss, r_p3r, r_p3i, NULL, NULL) == BM_OK);

        id<MTLBuffer> b_z0r = hw_buf_shared(dev, z0r, NN * sizeof(float));
        id<MTLBuffer> b_z0i = hw_buf_shared(dev, z0i, NN * sizeof(float));
        id<MTLBuffer> b_z1r = hw_buf_shared(dev, z1r, NN * sizeof(float));
        id<MTLBuffer> b_z1i = hw_buf_shared(dev, z1i, NN * sizeof(float));
        id<MTLBuffer> b_z2r = hw_buf_shared(dev, z2r, NN * sizeof(float));
        id<MTLBuffer> b_z2i = hw_buf_shared(dev, z2i, NN * sizeof(float));
        id<MTLBuffer> b_vpr = hw_buf_shared(dev, vpr, N * sizeof(float));
        id<MTLBuffer> b_vpi = hw_buf_shared(dev, vpi, N * sizeof(float));
        id<MTLBuffer> o_i3r = hw_buf_shared(dev, NULL, N * sizeof(float));
        id<MTLBuffer> o_i3i = hw_buf_shared(dev, NULL, N * sizeof(float));
        id<MTLBuffer> o_i3m = hw_buf_shared(dev, NULL, N * sizeof(float));
        id<MTLBuffer> o_isr = hw_buf_shared(dev, NULL, N * sizeof(float));
        id<MTLBuffer> o_isi = hw_buf_shared(dev, NULL, N * sizeof(float));
        id<MTLBuffer> o_ism = hw_buf_shared(dev, NULL, N * sizeof(float));
        id<MTLBuffer> o_vm3 = hw_buf_shared(dev, NULL, N * sizeof(float));
        id<MTLBuffer> o_s3 = hw_buf_shared(dev, NULL, N * sizeof(uint32_t));
        id<MTLBuffer> o_vms = hw_buf_shared(dev, NULL, N * sizeof(float));
        id<MTLBuffer> o_ss = hw_buf_shared(dev, NULL, N * sizeof(uint32_t));
        id<MTLBuffer> o_p3r = hw_buf_shared(dev, NULL, NN * sizeof(float));
        id<MTLBuffer> o_p3i = hw_buf_shared(dev, NULL, NN * sizeof(float));

        for (int mi = 0; mi < 4; mi++) {
            bm_power_info info = {0};
            CHECK(bm_gpu_power_short_circuit_f32(
                      ctxs[mi], &scd, (__bridge void *)b_z0r,
                      (__bridge void *)b_z0i, (__bridge void *)b_z1r,
                      (__bridge void *)b_z1i, (__bridge void *)b_z2r,
                      (__bridge void *)b_z2i, (__bridge void *)b_vpr,
                      (__bridge void *)b_vpi, NULL, NULL,
                      (__bridge void *)o_i3r, (__bridge void *)o_i3i,
                      (__bridge void *)o_i3m, (__bridge void *)o_isr,
                      (__bridge void *)o_isi, (__bridge void *)o_ism,
                      (__bridge void *)o_vm3, (__bridge void *)o_s3,
                      (__bridge void *)o_vms, (__bridge void *)o_ss,
                      (__bridge void *)o_p3r, (__bridge void *)o_p3i, NULL,
                      &info) == BM_OK);
            CHECK(rel_l2_f32((const float *)[o_i3m contents], r_i3m, N) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_ism contents], r_ism, N) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_vm3 contents], r_vm3, N) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_vms contents], r_vms, N) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_p3r contents], r_p3r, NN) < 1e-5);
            CHECK(rel_l2_f32((const float *)[o_p3i contents], r_p3i, NN) < 1e-5);
            CHECK(memcmp([o_s3 contents], r_s3, N * sizeof(uint32_t)) == 0);
            CHECK(memcmp([o_ss contents], r_ss, N * sizeof(uint32_t)) == 0);
            // Bolted 3-phase fault: diagonal V_{k,k} == 0!
            const float *p3r = (const float *)[o_p3r contents];
            const float *p3i = (const float *)[o_p3i contents];
            for (uint32_t k = 0u; k < N; k++) {
                CHECK(p3r[k * N + k] == 0.0f && p3i[k * N + k] == 0.0f);
            }
        }
        free(z0r); free(z0i); free(z1r); free(z1i); free(z2r); free(z2i);
        free(vpr); free(vpi); free(r_i3r); free(r_i3i); free(r_i3m);
        free(r_isr); free(r_isi); free(r_ism); free(r_vm3); free(r_s3);
        free(r_vms); free(r_ss); free(r_p3r); free(r_p3i);
    }

    for (int m = 0; m < 4; m++) bm_gpu_power_free(ctxs[m]);
}

// Strict MTLStorageModePrivate matrix: CPU & HETERO -> BM_ERR_ARG; GPU & AUTO -> BM_OK!
static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_power *c_cpu = NULL, *c_gpu = NULL, *c_auto = NULL, *c_het = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_power_create((__bridge void *)dev, (__bridge void *)q, BM_POWER_CPU, &c_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_power_create((__bridge void *)dev, (__bridge void *)q, BM_POWER_GPU, &c_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_power_create((__bridge void *)dev, (__bridge void *)q, BM_POWER_AUTO, &c_auto, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_power_create((__bridge void *)dev, (__bridge void *)q, BM_POWER_HETERO, &c_het, msg, sizeof msg) == BM_OK);

    test_grid g;
    test_grid_build(&g, 14u, 16720ull, 0, 1);
    const uint32_t N = g.n, M = g.m, NNZ = g.nnz, B = 8u;
    float *vm0 = (float *)malloc((size_t)B * N * sizeof(float));
    float *va0 = (float *)malloc((size_t)B * N * sizeof(float));
    float *ps = (float *)malloc((size_t)B * N * sizeof(float));
    float *qs = (float *)malloc((size_t)B * N * sizeof(float));
    hw_fill_acpf_inputs(&g, B, 16721ull, vm0, va0, ps, qs);

    // 1. Y_bus Private matrix + Private NONFINITE > RANGE
    {
        float *r_pc = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_qc = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_dp = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_dq = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_mm = (float *)malloc(B * sizeof(float));
        bm_power_ybus_desc yd = {N, M, NNZ, B, 0u};
        CHECK(bm_cpu_power_ybus_mismatch_f32(&yd, g.br, g.gs, g.bs, g.btype,
                                             g.row_ptr, g.col_idx, vm0, va0, ps,
                                             qs, NULL, NULL, r_pc, r_qc, r_dp,
                                             r_dq, r_mm, NULL, NULL) == BM_OK);
        id<MTLBuffer> p_br = hw_buf_private(dev, q, g.br, M * sizeof(bm_power_branch));
        id<MTLBuffer> p_gs = hw_buf_private(dev, q, g.gs, N * sizeof(float));
        id<MTLBuffer> p_bs = hw_buf_private(dev, q, g.bs, N * sizeof(float));
        id<MTLBuffer> p_bt = hw_buf_private(dev, q, g.btype, N * sizeof(uint32_t));
        id<MTLBuffer> p_rp = hw_buf_private(dev, q, g.row_ptr, (N + 1u) * sizeof(uint32_t));
        id<MTLBuffer> p_ci = hw_buf_private(dev, q, g.col_idx, NNZ * sizeof(uint32_t));
        id<MTLBuffer> p_vm = hw_buf_private(dev, q, vm0, (size_t)B * N * sizeof(float));
        id<MTLBuffer> p_va = hw_buf_private(dev, q, va0, (size_t)B * N * sizeof(float));
        id<MTLBuffer> p_ps = hw_buf_private(dev, q, ps, (size_t)B * N * sizeof(float));
        id<MTLBuffer> p_qs = hw_buf_private(dev, q, qs, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_pc = hw_buf_private(dev, q, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_qc = hw_buf_private(dev, q, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_dp = hw_buf_private(dev, q, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_dq = hw_buf_private(dev, q, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_mm = hw_buf_private(dev, q, NULL, B * sizeof(float));

        CHECK(bm_gpu_power_ybus_mismatch_f32(
                  c_cpu, &yd, (__bridge void *)p_br, (__bridge void *)p_gs,
                  (__bridge void *)p_bs, (__bridge void *)p_bt, (__bridge void *)p_rp,
                  (__bridge void *)p_ci, (__bridge void *)p_vm, (__bridge void *)p_va,
                  (__bridge void *)p_ps, (__bridge void *)p_qs, NULL, NULL,
                  (__bridge void *)o_pc, (__bridge void *)o_qc, (__bridge void *)o_dp,
                  (__bridge void *)o_dq, (__bridge void *)o_mm, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_power_ybus_mismatch_f32(
                  c_het, &yd, (__bridge void *)p_br, (__bridge void *)p_gs,
                  (__bridge void *)p_bs, (__bridge void *)p_bt, (__bridge void *)p_rp,
                  (__bridge void *)p_ci, (__bridge void *)p_vm, (__bridge void *)p_va,
                  (__bridge void *)p_ps, (__bridge void *)p_qs, NULL, NULL,
                  (__bridge void *)o_pc, (__bridge void *)o_qc, (__bridge void *)o_dp,
                  (__bridge void *)o_dq, (__bridge void *)o_mm, NULL, NULL) == BM_ERR_ARG);
        for (int k = 0; k < 2; k++) {
            bm_gpu_power *c = (k == 0) ? c_gpu : c_auto;
            CHECK(bm_gpu_power_ybus_mismatch_f32(
                      c, &yd, (__bridge void *)p_br, (__bridge void *)p_gs,
                      (__bridge void *)p_bs, (__bridge void *)p_bt, (__bridge void *)p_rp,
                      (__bridge void *)p_ci, (__bridge void *)p_vm, (__bridge void *)p_va,
                      (__bridge void *)p_ps, (__bridge void *)p_qs, NULL, NULL,
                      (__bridge void *)o_pc, (__bridge void *)o_qc, (__bridge void *)o_dp,
                      (__bridge void *)o_dq, (__bridge void *)o_mm, NULL, NULL) == BM_OK);
            float *got = (float *)malloc((size_t)B * N * sizeof(float));
            hw_read_private(dev, q, o_pc, got, (size_t)B * N * sizeof(float));
            CHECK(rel_l2_f32(got, r_pc, (size_t)B * N) < 1e-5);
            free(got);
        }
        // Private NONFINITE > RANGE
        uint32_t *bad_col = (uint32_t *)malloc(NNZ * sizeof(uint32_t));
        memcpy(bad_col, g.col_idx, NNZ * sizeof(uint32_t));
        bad_col[0] = N + 9u;
        id<MTLBuffer> p_ci_bad = hw_buf_private(dev, q, bad_col, NNZ * sizeof(uint32_t));
        CHECK(bm_gpu_power_ybus_mismatch_f32(
                  c_gpu, &yd, (__bridge void *)p_br, (__bridge void *)p_gs,
                  (__bridge void *)p_bs, (__bridge void *)p_bt, (__bridge void *)p_rp,
                  (__bridge void *)p_ci_bad, (__bridge void *)p_vm, (__bridge void *)p_va,
                  (__bridge void *)p_ps, (__bridge void *)p_qs, NULL, NULL,
                  (__bridge void *)o_pc, (__bridge void *)o_qc, (__bridge void *)o_dp,
                  (__bridge void *)o_dq, (__bridge void *)o_mm, NULL, NULL) == BM_ERR_RANGE);
        float *bad_vm = (float *)malloc((size_t)B * N * sizeof(float));
        memcpy(bad_vm, vm0, (size_t)B * N * sizeof(float));
        bad_vm[2] = INFINITY;
        id<MTLBuffer> p_vm_bad = hw_buf_private(dev, q, bad_vm, (size_t)B * N * sizeof(float));
        CHECK(bm_gpu_power_ybus_mismatch_f32(
                  c_gpu, &yd, (__bridge void *)p_br, (__bridge void *)p_gs,
                  (__bridge void *)p_bs, (__bridge void *)p_bt, (__bridge void *)p_rp,
                  (__bridge void *)p_ci_bad, (__bridge void *)p_vm_bad, (__bridge void *)p_va,
                  (__bridge void *)p_ps, (__bridge void *)p_qs, NULL, NULL,
                  (__bridge void *)o_pc, (__bridge void *)o_qc, (__bridge void *)o_dp,
                  (__bridge void *)o_dq, (__bridge void *)o_mm, NULL, NULL) == BM_ERR_NONFINITE);
        free(bad_col); free(bad_vm);
        free(r_pc); free(r_qc); free(r_dp); free(r_dq); free(r_mm);
    }

    // 2. ACPF Private matrix
    {
        float *r_vm = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_va = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_pc = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_qc = (float *)malloc((size_t)B * N * sizeof(float));
        float *r_mm = (float *)malloc(B * sizeof(float));
        uint32_t *r_it = (uint32_t *)malloc(B * sizeof(uint32_t));
        uint32_t *r_cv = (uint32_t *)malloc(B * sizeof(uint32_t));
        bm_power_acpf_desc ad = {N, M, NNZ, B, BM_POWER_ACPF_FDLF_XB, 30u, 1e-4f, 0.2f, 2.0f, 0u};
        CHECK(bm_cpu_power_acpf_f32(&ad, g.br, g.gs, g.bs, g.btype, g.row_ptr, g.col_idx,
                                    vm0, va0, ps, qs, NULL, NULL, r_vm, r_va, r_pc, r_qc,
                                    r_mm, r_it, r_cv, NULL, NULL, NULL) == BM_OK);
        id<MTLBuffer> p_br = hw_buf_private(dev, q, g.br, M * sizeof(bm_power_branch));
        id<MTLBuffer> p_gs = hw_buf_private(dev, q, g.gs, N * sizeof(float));
        id<MTLBuffer> p_bs = hw_buf_private(dev, q, g.bs, N * sizeof(float));
        id<MTLBuffer> p_bt = hw_buf_private(dev, q, g.btype, N * sizeof(uint32_t));
        id<MTLBuffer> p_rp = hw_buf_private(dev, q, g.row_ptr, (N + 1u) * sizeof(uint32_t));
        id<MTLBuffer> p_ci = hw_buf_private(dev, q, g.col_idx, NNZ * sizeof(uint32_t));
        id<MTLBuffer> p_vm0 = hw_buf_private(dev, q, vm0, (size_t)B * N * sizeof(float));
        id<MTLBuffer> p_va0 = hw_buf_private(dev, q, va0, (size_t)B * N * sizeof(float));
        id<MTLBuffer> p_ps = hw_buf_private(dev, q, ps, (size_t)B * N * sizeof(float));
        id<MTLBuffer> p_qs = hw_buf_private(dev, q, qs, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_vm = hw_buf_private(dev, q, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_va = hw_buf_private(dev, q, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_pc = hw_buf_private(dev, q, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_qc = hw_buf_private(dev, q, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_mm = hw_buf_private(dev, q, NULL, B * sizeof(float));
        id<MTLBuffer> o_it = hw_buf_private(dev, q, NULL, B * sizeof(uint32_t));
        id<MTLBuffer> o_cv = hw_buf_private(dev, q, NULL, B * sizeof(uint32_t));

        CHECK(bm_gpu_power_acpf_f32(c_cpu, &ad, (__bridge void *)p_br, (__bridge void *)p_gs,
                                    (__bridge void *)p_bs, (__bridge void *)p_bt, (__bridge void *)p_rp,
                                    (__bridge void *)p_ci, (__bridge void *)p_vm0, (__bridge void *)p_va0,
                                    (__bridge void *)p_ps, (__bridge void *)p_qs, NULL, NULL,
                                    (__bridge void *)o_vm, (__bridge void *)o_va, (__bridge void *)o_pc,
                                    (__bridge void *)o_qc, (__bridge void *)o_mm, (__bridge void *)o_it,
                                    (__bridge void *)o_cv, NULL, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_power_acpf_f32(c_het, &ad, (__bridge void *)p_br, (__bridge void *)p_gs,
                                    (__bridge void *)p_bs, (__bridge void *)p_bt, (__bridge void *)p_rp,
                                    (__bridge void *)p_ci, (__bridge void *)p_vm0, (__bridge void *)p_va0,
                                    (__bridge void *)p_ps, (__bridge void *)p_qs, NULL, NULL,
                                    (__bridge void *)o_vm, (__bridge void *)o_va, (__bridge void *)o_pc,
                                    (__bridge void *)o_qc, (__bridge void *)o_mm, (__bridge void *)o_it,
                                    (__bridge void *)o_cv, NULL, NULL, NULL) == BM_ERR_ARG);
        for (int k = 0; k < 2; k++) {
            bm_gpu_power *c = (k == 0) ? c_gpu : c_auto;
            CHECK(bm_gpu_power_acpf_f32(c, &ad, (__bridge void *)p_br, (__bridge void *)p_gs,
                                        (__bridge void *)p_bs, (__bridge void *)p_bt, (__bridge void *)p_rp,
                                        (__bridge void *)p_ci, (__bridge void *)p_vm0, (__bridge void *)p_va0,
                                        (__bridge void *)p_ps, (__bridge void *)p_qs, NULL, NULL,
                                        (__bridge void *)o_vm, (__bridge void *)o_va, (__bridge void *)o_pc,
                                        (__bridge void *)o_qc, (__bridge void *)o_mm, (__bridge void *)o_it,
                                        (__bridge void *)o_cv, NULL, NULL, NULL) == BM_OK);
            float *got = (float *)malloc((size_t)B * N * sizeof(float));
            hw_read_private(dev, q, o_vm, got, (size_t)B * N * sizeof(float));
            CHECK(max_abs_f32(got, r_vm, (size_t)B * N) < 3e-4);
            free(got);
        }
        free(r_vm); free(r_va); free(r_pc); free(r_qc); free(r_mm); free(r_it); free(r_cv);
    }

    // 3. Contingency N-1 Private matrix
    uint32_t *bf = (uint32_t *)malloc(M * sizeof(uint32_t));
    uint32_t *bt = (uint32_t *)malloc(M * sizeof(uint32_t));
    float *bb = (float *)malloc(M * sizeof(float));
    float *fm = (float *)malloc(M * sizeof(float));
    uint32_t *oi = (uint32_t *)malloc(M * sizeof(uint32_t));
    float *f0 = (float *)malloc(M * sizeof(float));
    for (uint32_t l = 0u; l < M; l++) {
        bf[l] = g.br[l].from_bus; bt[l] = g.br[l].to_bus;
        bb[l] = 1.0f / g.br[l].x; fm[l] = 1.5f; oi[l] = l; f0[l] = 0.25f;
    }
    float *xb = (float *)malloc((size_t)N * N * sizeof(float));
    CHECK(bm_power_build_dc_xbus_f32(N, M, bf, bt, bb, 0u, xb) == BM_OK);
    {
        float *r_ml = (float *)malloc(M * sizeof(float));
        uint32_t *r_wb = (uint32_t *)malloc(M * sizeof(uint32_t));
        uint32_t *r_ov = (uint32_t *)malloc(M * sizeof(uint32_t));
        float *r_sv = (float *)malloc(M * sizeof(float));
        uint32_t *r_is = (uint32_t *)malloc(M * sizeof(uint32_t));
        bm_power_cont_desc cd = {N, M, M, 1u, 0u, 1e-5f, 0u};
        CHECK(bm_cpu_power_contingency_n1_f32(&cd, bf, bt, bb, fm, xb, oi, f0,
                                              r_ml, r_wb, r_ov, r_sv, r_is,
                                              NULL, NULL, NULL, NULL) == BM_OK);
        id<MTLBuffer> p_bf = hw_buf_private(dev, q, bf, M * sizeof(uint32_t));
        id<MTLBuffer> p_bt = hw_buf_private(dev, q, bt, M * sizeof(uint32_t));
        id<MTLBuffer> p_bb = hw_buf_private(dev, q, bb, M * sizeof(float));
        id<MTLBuffer> p_fm = hw_buf_private(dev, q, fm, M * sizeof(float));
        id<MTLBuffer> p_xb = hw_buf_private(dev, q, xb, (size_t)N * N * sizeof(float));
        id<MTLBuffer> p_oi = hw_buf_private(dev, q, oi, M * sizeof(uint32_t));
        id<MTLBuffer> p_f0 = hw_buf_private(dev, q, f0, M * sizeof(float));
        id<MTLBuffer> o_ml = hw_buf_private(dev, q, NULL, M * sizeof(float));
        id<MTLBuffer> o_wb = hw_buf_private(dev, q, NULL, M * sizeof(uint32_t));
        id<MTLBuffer> o_ov = hw_buf_private(dev, q, NULL, M * sizeof(uint32_t));
        id<MTLBuffer> o_sv = hw_buf_private(dev, q, NULL, M * sizeof(float));
        id<MTLBuffer> o_is = hw_buf_private(dev, q, NULL, M * sizeof(uint32_t));

        CHECK(bm_gpu_power_contingency_n1_f32(c_cpu, &cd, (__bridge void *)p_bf, (__bridge void *)p_bt,
                                              (__bridge void *)p_bb, (__bridge void *)p_fm, (__bridge void *)p_xb,
                                              (__bridge void *)p_oi, (__bridge void *)p_f0, (__bridge void *)o_ml,
                                              (__bridge void *)o_wb, (__bridge void *)o_ov, (__bridge void *)o_sv,
                                              (__bridge void *)o_is, NULL, NULL, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_power_contingency_n1_f32(c_het, &cd, (__bridge void *)p_bf, (__bridge void *)p_bt,
                                              (__bridge void *)p_bb, (__bridge void *)p_fm, (__bridge void *)p_xb,
                                              (__bridge void *)p_oi, (__bridge void *)p_f0, (__bridge void *)o_ml,
                                              (__bridge void *)o_wb, (__bridge void *)o_ov, (__bridge void *)o_sv,
                                              (__bridge void *)o_is, NULL, NULL, NULL, NULL) == BM_ERR_ARG);
        for (int k = 0; k < 2; k++) {
            bm_gpu_power *c = (k == 0) ? c_gpu : c_auto;
            CHECK(bm_gpu_power_contingency_n1_f32(c, &cd, (__bridge void *)p_bf, (__bridge void *)p_bt,
                                                  (__bridge void *)p_bb, (__bridge void *)p_fm, (__bridge void *)p_xb,
                                                  (__bridge void *)p_oi, (__bridge void *)p_f0, (__bridge void *)o_ml,
                                                  (__bridge void *)o_wb, (__bridge void *)o_ov, (__bridge void *)o_sv,
                                                  (__bridge void *)o_is, NULL, NULL, NULL, NULL) == BM_OK);
            float *got = (float *)malloc(M * sizeof(float));
            hw_read_private(dev, q, o_ml, got, M * sizeof(float));
            CHECK(rel_l2_f32(got, r_ml, M) < 1e-5);
            free(got);
        }
        free(r_ml); free(r_wb); free(r_ov); free(r_sv); free(r_is);
    }

    // 4. DC-OPF Private matrix
    {
        const uint32_t G = 4u;
        uint32_t gb[4] = {0u, 3u, 6u, 10u};
        float c2[4] = {0.05f, 0.04f, 0.06f, 0.05f}, c1[4] = {10.0f, 12.0f, 15.0f, 18.0f};
        float pmn[4] = {0, 0, 0, 0}, pmx[4] = {120, 120, 120, 120}, pld[14];
        for (uint32_t i = 0u; i < N; i++) pld[i] = 5.0f;
        float fm_d[64];
        for (uint32_t l = 0u; l < M; l++) fm_d[l] = 45.0f;
        float r_pg[4], r_th[14], r_fl[64], r_lm[14], r_ob[1], r_pr[1], r_dr[1];
        uint32_t r_cg[64], r_cv[1];
        bm_power_dcopf_desc dd = {N, M, G, 1u, 0u, 500u, 1e-4f, 0.0f, 1.6f, 0u};
        CHECK(bm_cpu_power_dcopf_f32(&dd, bf, bt, bb, fm_d, xb, gb, c2, c1, pmn, pmx, pld,
                                     r_pg, r_th, r_fl, r_lm, r_cg, r_ob, r_pr, r_dr, r_cv, NULL, NULL) == BM_OK);

        id<MTLBuffer> p_bf = hw_buf_private(dev, q, bf, M * sizeof(uint32_t));
        id<MTLBuffer> p_bt = hw_buf_private(dev, q, bt, M * sizeof(uint32_t));
        id<MTLBuffer> p_bb = hw_buf_private(dev, q, bb, M * sizeof(float));
        id<MTLBuffer> p_fm = hw_buf_private(dev, q, fm_d, M * sizeof(float));
        id<MTLBuffer> p_xb = hw_buf_private(dev, q, xb, (size_t)N * N * sizeof(float));
        id<MTLBuffer> p_gb = hw_buf_private(dev, q, gb, G * sizeof(uint32_t));
        id<MTLBuffer> p_c2 = hw_buf_private(dev, q, c2, G * sizeof(float));
        id<MTLBuffer> p_c1 = hw_buf_private(dev, q, c1, G * sizeof(float));
        id<MTLBuffer> p_mn = hw_buf_private(dev, q, pmn, G * sizeof(float));
        id<MTLBuffer> p_mx = hw_buf_private(dev, q, pmx, G * sizeof(float));
        id<MTLBuffer> p_pl = hw_buf_private(dev, q, pld, N * sizeof(float));
        id<MTLBuffer> o_pg = hw_buf_private(dev, q, NULL, G * sizeof(float));
        id<MTLBuffer> o_th = hw_buf_private(dev, q, NULL, N * sizeof(float));
        id<MTLBuffer> o_fl = hw_buf_private(dev, q, NULL, M * sizeof(float));
        id<MTLBuffer> o_lm = hw_buf_private(dev, q, NULL, N * sizeof(float));
        id<MTLBuffer> o_cg = hw_buf_private(dev, q, NULL, M * sizeof(uint32_t));
        id<MTLBuffer> o_ob = hw_buf_private(dev, q, NULL, sizeof(float));
        id<MTLBuffer> o_pr = hw_buf_private(dev, q, NULL, sizeof(float));
        id<MTLBuffer> o_dr = hw_buf_private(dev, q, NULL, sizeof(float));
        id<MTLBuffer> o_cv = hw_buf_private(dev, q, NULL, sizeof(uint32_t));

        CHECK(bm_gpu_power_dcopf_f32(c_cpu, &dd, (__bridge void *)p_bf, (__bridge void *)p_bt,
                                     (__bridge void *)p_bb, (__bridge void *)p_fm, (__bridge void *)p_xb,
                                     (__bridge void *)p_gb, (__bridge void *)p_c2, (__bridge void *)p_c1,
                                     (__bridge void *)p_mn, (__bridge void *)p_mx, (__bridge void *)p_pl,
                                     (__bridge void *)o_pg, (__bridge void *)o_th, (__bridge void *)o_fl,
                                     (__bridge void *)o_lm, (__bridge void *)o_cg, (__bridge void *)o_ob,
                                     (__bridge void *)o_pr, (__bridge void *)o_dr, (__bridge void *)o_cv,
                                     NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_power_dcopf_f32(c_het, &dd, (__bridge void *)p_bf, (__bridge void *)p_bt,
                                     (__bridge void *)p_bb, (__bridge void *)p_fm, (__bridge void *)p_xb,
                                     (__bridge void *)p_gb, (__bridge void *)p_c2, (__bridge void *)p_c1,
                                     (__bridge void *)p_mn, (__bridge void *)p_mx, (__bridge void *)p_pl,
                                     (__bridge void *)o_pg, (__bridge void *)o_th, (__bridge void *)o_fl,
                                     (__bridge void *)o_lm, (__bridge void *)o_cg, (__bridge void *)o_ob,
                                     (__bridge void *)o_pr, (__bridge void *)o_dr, (__bridge void *)o_cv,
                                     NULL, NULL) == BM_ERR_ARG);
        for (int k = 0; k < 2; k++) {
            bm_gpu_power *c = (k == 0) ? c_gpu : c_auto;
            CHECK(bm_gpu_power_dcopf_f32(c, &dd, (__bridge void *)p_bf, (__bridge void *)p_bt,
                                         (__bridge void *)p_bb, (__bridge void *)p_fm, (__bridge void *)p_xb,
                                         (__bridge void *)p_gb, (__bridge void *)p_c2, (__bridge void *)p_c1,
                                         (__bridge void *)p_mn, (__bridge void *)p_mx, (__bridge void *)p_pl,
                                         (__bridge void *)o_pg, (__bridge void *)o_th, (__bridge void *)o_fl,
                                         (__bridge void *)o_lm, (__bridge void *)o_cg, (__bridge void *)o_ob,
                                         (__bridge void *)o_pr, (__bridge void *)o_dr, (__bridge void *)o_cv,
                                         NULL, NULL) == BM_OK);
            float got[4];
            hw_read_private(dev, q, o_pg, got, sizeof got);
            CHECK(rel_l2_f32(got, r_pg, 4u) < 5e-3);
        }
    }

    // 5. Swing Private matrix
    {
        float mi[4] = {0.05f, 0.06f, 0.05f, 0.07f}, di[4] = {0.01f, 0.01f, 0.01f, 0.01f};
        float em[4] = {1, 1, 1, 1}, yg[16] = {0}, yb[16] = {0,1,0,1, 1,0,1,0, 0,1,0,1, 1,0,1,0};
        float pm[4] = {0.1f, -0.1f, 0.1f, -0.1f}, d0[4] = {0}, w0[4] = {0};
        float tf[1] = {0.1f}, tc[1] = {0.15f}, r_do[4], r_wo[4], r_sp[1], r_cc[1], r_en[1];
        uint32_t bk[1] = {0u}, r_st[1];
        bm_power_swing_desc sd = {4u, 1u, 32u, 1u, BM_POWER_INTEG_RK4, 0.005f, 0u};
        CHECK(bm_cpu_power_transient_swing_f32(&sd, mi, di, em, NULL, yg, yb, pm, d0, w0,
                                               tf, tc, bk, bk, bk, r_do, r_wo, NULL, r_sp,
                                               r_cc, r_en, r_st, NULL, NULL) == BM_OK);
        id<MTLBuffer> p_mi = hw_buf_private(dev, q, mi, sizeof mi);
        id<MTLBuffer> p_di = hw_buf_private(dev, q, di, sizeof di);
        id<MTLBuffer> p_em = hw_buf_private(dev, q, em, sizeof em);
        id<MTLBuffer> p_yg = hw_buf_private(dev, q, yg, sizeof yg);
        id<MTLBuffer> p_yb = hw_buf_private(dev, q, yb, sizeof yb);
        id<MTLBuffer> p_pm = hw_buf_private(dev, q, pm, sizeof pm);
        id<MTLBuffer> p_d0 = hw_buf_private(dev, q, d0, sizeof d0);
        id<MTLBuffer> p_w0 = hw_buf_private(dev, q, w0, sizeof w0);
        id<MTLBuffer> p_tf = hw_buf_private(dev, q, tf, sizeof tf);
        id<MTLBuffer> p_tc = hw_buf_private(dev, q, tc, sizeof tc);
        id<MTLBuffer> p_bk = hw_buf_private(dev, q, bk, sizeof bk);
        id<MTLBuffer> o_do = hw_buf_private(dev, q, NULL, sizeof r_do);
        id<MTLBuffer> o_wo = hw_buf_private(dev, q, NULL, sizeof r_wo);
        id<MTLBuffer> o_sp = hw_buf_private(dev, q, NULL, sizeof r_sp);
        id<MTLBuffer> o_cc = hw_buf_private(dev, q, NULL, sizeof r_cc);
        id<MTLBuffer> o_en = hw_buf_private(dev, q, NULL, sizeof r_en);
        id<MTLBuffer> o_st = hw_buf_private(dev, q, NULL, sizeof r_st);

        CHECK(bm_gpu_power_transient_swing_f32(c_cpu, &sd, (__bridge void *)p_mi, (__bridge void *)p_di,
                                               (__bridge void *)p_em, NULL, (__bridge void *)p_yg, (__bridge void *)p_yb,
                                               (__bridge void *)p_pm, (__bridge void *)p_d0, (__bridge void *)p_w0,
                                               (__bridge void *)p_tf, (__bridge void *)p_tc, (__bridge void *)p_bk,
                                               (__bridge void *)p_bk, (__bridge void *)p_bk, (__bridge void *)o_do,
                                               (__bridge void *)o_wo, NULL, (__bridge void *)o_sp, (__bridge void *)o_cc,
                                               (__bridge void *)o_en, (__bridge void *)o_st, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_power_transient_swing_f32(c_het, &sd, (__bridge void *)p_mi, (__bridge void *)p_di,
                                               (__bridge void *)p_em, NULL, (__bridge void *)p_yg, (__bridge void *)p_yb,
                                               (__bridge void *)p_pm, (__bridge void *)p_d0, (__bridge void *)p_w0,
                                               (__bridge void *)p_tf, (__bridge void *)p_tc, (__bridge void *)p_bk,
                                               (__bridge void *)p_bk, (__bridge void *)p_bk, (__bridge void *)o_do,
                                               (__bridge void *)o_wo, NULL, (__bridge void *)o_sp, (__bridge void *)o_cc,
                                               (__bridge void *)o_en, (__bridge void *)o_st, NULL, NULL) == BM_ERR_ARG);
        for (int k = 0; k < 2; k++) {
            bm_gpu_power *c = (k == 0) ? c_gpu : c_auto;
            CHECK(bm_gpu_power_transient_swing_f32(c, &sd, (__bridge void *)p_mi, (__bridge void *)p_di,
                                                   (__bridge void *)p_em, NULL, (__bridge void *)p_yg, (__bridge void *)p_yb,
                                                   (__bridge void *)p_pm, (__bridge void *)p_d0, (__bridge void *)p_w0,
                                                   (__bridge void *)p_tf, (__bridge void *)p_tc, (__bridge void *)p_bk,
                                                   (__bridge void *)p_bk, (__bridge void *)p_bk, (__bridge void *)o_do,
                                                   (__bridge void *)o_wo, NULL, (__bridge void *)o_sp, (__bridge void *)o_cc,
                                                   (__bridge void *)o_en, (__bridge void *)o_st, NULL, NULL) == BM_OK);
            float got[4];
            hw_read_private(dev, q, o_do, got, sizeof got);
            CHECK(rel_l2_f32(got, r_do, 4u) < 1e-4);
        }
    }

    // 6. Short-circuit Private matrix
    {
        float z1r[16] = {0}, z1i[16] = {0}, vpr[4] = {1, 1, 1, 1}, vpi[4] = {0};
        for (int i = 0; i < 4; i++) { z1r[i * 4 + i] = 0.04f; z1i[i * 4 + i] = 0.20f; }
        float r_i3r[4], r_i3i[4], r_i3m[4], r_vm3[4];
        uint32_t r_s3[4];
        bm_power_sc_desc scd = {4u, BM_POWER_FAULT_3PH, 0.85f, 0u};
        CHECK(bm_cpu_power_short_circuit_f32(&scd, NULL, NULL, z1r, z1i, NULL, NULL, vpr, vpi,
                                             NULL, NULL, r_i3r, r_i3i, r_i3m, NULL, NULL, NULL,
                                             r_vm3, r_s3, NULL, NULL, NULL, NULL, NULL, NULL) == BM_OK);
        id<MTLBuffer> p_z1r = hw_buf_private(dev, q, z1r, sizeof z1r);
        id<MTLBuffer> p_z1i = hw_buf_private(dev, q, z1i, sizeof z1i);
        id<MTLBuffer> p_vpr = hw_buf_private(dev, q, vpr, sizeof vpr);
        id<MTLBuffer> p_vpi = hw_buf_private(dev, q, vpi, sizeof vpi);
        id<MTLBuffer> o_i3r = hw_buf_private(dev, q, NULL, sizeof r_i3r);
        id<MTLBuffer> o_i3i = hw_buf_private(dev, q, NULL, sizeof r_i3i);
        id<MTLBuffer> o_i3m = hw_buf_private(dev, q, NULL, sizeof r_i3m);
        id<MTLBuffer> o_vm3 = hw_buf_private(dev, q, NULL, sizeof r_vm3);
        id<MTLBuffer> o_s3 = hw_buf_private(dev, q, NULL, sizeof r_s3);

        CHECK(bm_gpu_power_short_circuit_f32(c_cpu, &scd, NULL, NULL, (__bridge void *)p_z1r, (__bridge void *)p_z1i,
                                             NULL, NULL, (__bridge void *)p_vpr, (__bridge void *)p_vpi, NULL, NULL,
                                             (__bridge void *)o_i3r, (__bridge void *)o_i3i, (__bridge void *)o_i3m,
                                             NULL, NULL, NULL, (__bridge void *)o_vm3, (__bridge void *)o_s3,
                                             NULL, NULL, NULL, NULL, NULL, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_power_short_circuit_f32(c_het, &scd, NULL, NULL, (__bridge void *)p_z1r, (__bridge void *)p_z1i,
                                             NULL, NULL, (__bridge void *)p_vpr, (__bridge void *)p_vpi, NULL, NULL,
                                             (__bridge void *)o_i3r, (__bridge void *)o_i3i, (__bridge void *)o_i3m,
                                             NULL, NULL, NULL, (__bridge void *)o_vm3, (__bridge void *)o_s3,
                                             NULL, NULL, NULL, NULL, NULL, NULL) == BM_ERR_ARG);
        for (int k = 0; k < 2; k++) {
            bm_gpu_power *c = (k == 0) ? c_gpu : c_auto;
            CHECK(bm_gpu_power_short_circuit_f32(c, &scd, NULL, NULL, (__bridge void *)p_z1r, (__bridge void *)p_z1i,
                                                 NULL, NULL, (__bridge void *)p_vpr, (__bridge void *)p_vpi, NULL, NULL,
                                                 (__bridge void *)o_i3r, (__bridge void *)o_i3i, (__bridge void *)o_i3m,
                                                 NULL, NULL, NULL, (__bridge void *)o_vm3, (__bridge void *)o_s3,
                                                 NULL, NULL, NULL, NULL, NULL, NULL) == BM_OK);
            float got[4];
            hw_read_private(dev, q, o_i3m, got, sizeof got);
            CHECK(rel_l2_f32(got, r_i3m, 4u) < 1e-5);
        }
    }

    free(vm0); free(va0); free(ps); free(qs);
    free(bf); free(bt); free(bb); free(fm); free(oi); free(f0); free(xb);
    test_grid_free(&g);
    bm_gpu_power_free(c_cpu); bm_gpu_power_free(c_gpu);
    bm_gpu_power_free(c_auto); bm_gpu_power_free(c_het);
}

// Single-CB 6-pillar composable _encode chaining at off4=4u between 0xA5 canaries,
// 12 in-flight CBs, on-device summary status priority, and pre-encoder atomicity.
static void test_hw_composable_encode(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_power *ctx = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_power_create((__bridge void *)dev, (__bridge void *)q,
                              BM_POWER_GPU, &ctx, msg, sizeof msg) == BM_OK);

    const size_t off4 = 4u;
    test_grid g;
    test_grid_build(&g, 14u, 16730ull, 0, 1);
    const uint32_t N = g.n, M = g.m, NNZ = g.nnz, B = 4u;
    float *vm0 = (float *)malloc((size_t)B * N * sizeof(float));
    float *va0 = (float *)malloc((size_t)B * N * sizeof(float));
    float *ps = (float *)malloc((size_t)B * N * sizeof(float));
    float *qs = (float *)malloc((size_t)B * N * sizeof(float));
    hw_fill_acpf_inputs(&g, B, 16731ull, vm0, va0, ps, qs);

    // References for all 6 ops
    float *r1_pc = (float *)malloc((size_t)B * N * sizeof(float));
    float *r1_qc = (float *)malloc((size_t)B * N * sizeof(float));
    float *r1_dp = (float *)malloc((size_t)B * N * sizeof(float));
    float *r1_dq = (float *)malloc((size_t)B * N * sizeof(float));
    float *r1_mm = (float *)malloc(B * sizeof(float));
    bm_power_ybus_desc yd = {N, M, NNZ, B, 0u};
    CHECK(bm_cpu_power_ybus_mismatch_f32(&yd, g.br, g.gs, g.bs, g.btype, g.row_ptr, g.col_idx,
                                         vm0, va0, ps, qs, NULL, NULL, r1_pc, r1_qc, r1_dp,
                                         r1_dq, r1_mm, NULL, NULL) == BM_OK);

    float *r2_vm = (float *)malloc((size_t)B * N * sizeof(float));
    float *r2_va = (float *)malloc((size_t)B * N * sizeof(float));
    float *r2_pc = (float *)malloc((size_t)B * N * sizeof(float));
    float *r2_qc = (float *)malloc((size_t)B * N * sizeof(float));
    float *r2_mm = (float *)malloc(B * sizeof(float));
    uint32_t *r2_it = (uint32_t *)malloc(B * sizeof(uint32_t));
    uint32_t *r2_cv = (uint32_t *)malloc(B * sizeof(uint32_t));
    bm_power_acpf_desc ad = {N, M, NNZ, B, BM_POWER_ACPF_FDLF_XB, 30u, 1e-4f, 0.2f, 2.0f, 0u};
    CHECK(bm_cpu_power_acpf_f32(&ad, g.br, g.gs, g.bs, g.btype, g.row_ptr, g.col_idx,
                                vm0, va0, ps, qs, NULL, NULL, r2_vm, r2_va, r2_pc, r2_qc,
                                r2_mm, r2_it, r2_cv, NULL, NULL, NULL) == BM_OK);

    uint32_t *bf = (uint32_t *)malloc(M * sizeof(uint32_t));
    uint32_t *bt = (uint32_t *)malloc(M * sizeof(uint32_t));
    float *bb = (float *)malloc(M * sizeof(float));
    float *fm = (float *)malloc(M * sizeof(float));
    uint32_t *oi = (uint32_t *)malloc(M * sizeof(uint32_t));
    float *f0 = (float *)malloc(M * sizeof(float));
    for (uint32_t l = 0u; l < M; l++) {
        bf[l] = g.br[l].from_bus; bt[l] = g.br[l].to_bus;
        bb[l] = 1.0f / g.br[l].x; fm[l] = 40.0f; oi[l] = l; f0[l] = 5.0f;
    }
    float *xb = (float *)malloc((size_t)N * N * sizeof(float));
    CHECK(bm_power_build_dc_xbus_f32(N, M, bf, bt, bb, 0u, xb) == BM_OK);
    float *r3_ml = (float *)malloc(M * sizeof(float));
    uint32_t *r3_wb = (uint32_t *)malloc(M * sizeof(uint32_t));
    uint32_t *r3_ov = (uint32_t *)malloc(M * sizeof(uint32_t));
    float *r3_sv = (float *)malloc(M * sizeof(float));
    uint32_t *r3_is = (uint32_t *)malloc(M * sizeof(uint32_t));
    bm_power_cont_desc cd = {N, M, M, 1u, 0u, 1e-5f, 0u};
    CHECK(bm_cpu_power_contingency_n1_f32(&cd, bf, bt, bb, fm, xb, oi, f0, r3_ml, r3_wb,
                                          r3_ov, r3_sv, r3_is, NULL, NULL, NULL, NULL) == BM_OK);

    const uint32_t G = 4u;
    uint32_t gb[4] = {0u, 3u, 6u, 10u};
    float c2[4] = {0.05f, 0.04f, 0.06f, 0.05f}, c1[4] = {10, 12, 15, 18};
    float pmn[4] = {0, 0, 0, 0}, pmx[4] = {120, 120, 120, 120}, pld[14];
    for (uint32_t i = 0u; i < N; i++) pld[i] = 5.0f;
    float r4_pg[4], r4_th[14], r4_fl[64], r4_lm[14], r4_ob[1], r4_pr[1], r4_dr[1];
    uint32_t r4_cg[64], r4_cv[1];
    bm_power_dcopf_desc dd = {N, M, G, 1u, 0u, 500u, 1e-4f, 0.0f, 1.6f, 0u};
    CHECK(bm_cpu_power_dcopf_f32(&dd, bf, bt, bb, fm, xb, gb, c2, c1, pmn, pmx, pld,
                                 r4_pg, r4_th, r4_fl, r4_lm, r4_cg, r4_ob, r4_pr, r4_dr,
                                 r4_cv, NULL, NULL) == BM_OK);

    float mi[4] = {0.05f, 0.06f, 0.05f, 0.07f}, di[4] = {0.01f, 0.01f, 0.01f, 0.01f};
    float em[4] = {1, 1, 1, 1}, yg[16] = {0}, yb[16] = {0,1,0,1, 1,0,1,0, 0,1,0,1, 1,0,1,0};
    float pm5[4] = {0.1f, -0.1f, 0.1f, -0.1f}, d05[4] = {0}, w05[4] = {0};
    float tf5[1] = {0.1f}, tc5[1] = {0.15f}, r5_do[4], r5_wo[4], r5_sp[1], r5_cc[1], r5_en[1];
    uint32_t bk5[1] = {0u}, r5_st[1];
    bm_power_swing_desc sd = {4u, 1u, 32u, 1u, BM_POWER_INTEG_RK4, 0.005f, 0u};
    CHECK(bm_cpu_power_transient_swing_f32(&sd, mi, di, em, NULL, yg, yb, pm5, d05, w05,
                                           tf5, tc5, bk5, bk5, bk5, r5_do, r5_wo, NULL,
                                           r5_sp, r5_cc, r5_en, r5_st, NULL, NULL) == BM_OK);

    float z1r[16] = {0}, z1i[16] = {0}, vpr[4] = {1, 1, 1, 1}, vpi[4] = {0};
    for (int i = 0; i < 4; i++) { z1r[i * 4 + i] = 0.04f; z1i[i * 4 + i] = 0.20f; }
    float r6_i3r[4], r6_i3i[4], r6_i3m[4], r6_vm3[4];
    uint32_t r6_s3[4];
    bm_power_sc_desc scd = {4u, BM_POWER_FAULT_3PH, 0.85f, 0u};
    CHECK(bm_cpu_power_short_circuit_f32(&scd, NULL, NULL, z1r, z1i, NULL, NULL, vpr, vpi,
                                         NULL, NULL, r6_i3r, r6_i3i, r6_i3m, NULL, NULL, NULL,
                                         r6_vm3, r6_s3, NULL, NULL, NULL, NULL, NULL, NULL) == BM_OK);

    // Canary-guarded buffers at off4 = 4u for ALL 6 ops!
    id<MTLBuffer> b_br = hw_buf_canary(dev, g.br, M * sizeof(bm_power_branch), off4);
    id<MTLBuffer> b_gs = hw_buf_canary(dev, g.gs, N * sizeof(float), off4);
    id<MTLBuffer> b_bs = hw_buf_canary(dev, g.bs, N * sizeof(float), off4);
    id<MTLBuffer> b_bt = hw_buf_canary(dev, g.btype, N * sizeof(uint32_t), off4);
    id<MTLBuffer> b_rp = hw_buf_canary(dev, g.row_ptr, (N + 1u) * sizeof(uint32_t), off4);
    id<MTLBuffer> b_ci = hw_buf_canary(dev, g.col_idx, NNZ * sizeof(uint32_t), off4);
    id<MTLBuffer> b_vm0 = hw_buf_canary(dev, vm0, (size_t)B * N * sizeof(float), off4);
    id<MTLBuffer> b_va0 = hw_buf_canary(dev, va0, (size_t)B * N * sizeof(float), off4);
    id<MTLBuffer> b_ps = hw_buf_canary(dev, ps, (size_t)B * N * sizeof(float), off4);
    id<MTLBuffer> b_qs = hw_buf_canary(dev, qs, (size_t)B * N * sizeof(float), off4);

    id<MTLBuffer> o1_pc = hw_buf_canary(dev, NULL, (size_t)B * N * sizeof(float), off4);
    id<MTLBuffer> o1_qc = hw_buf_canary(dev, NULL, (size_t)B * N * sizeof(float), off4);
    id<MTLBuffer> o1_dp = hw_buf_canary(dev, NULL, (size_t)B * N * sizeof(float), off4);
    id<MTLBuffer> o1_dq = hw_buf_canary(dev, NULL, (size_t)B * N * sizeof(float), off4);
    id<MTLBuffer> o1_mm = hw_buf_canary(dev, NULL, B * sizeof(float), off4);
    id<MTLBuffer> s1 = hw_buf_canary(dev, NULL, 16u, off4);

    id<MTLBuffer> o2_vm = hw_buf_canary(dev, NULL, (size_t)B * N * sizeof(float), off4);
    id<MTLBuffer> o2_va = hw_buf_canary(dev, NULL, (size_t)B * N * sizeof(float), off4);
    id<MTLBuffer> o2_pc = hw_buf_canary(dev, NULL, (size_t)B * N * sizeof(float), off4);
    id<MTLBuffer> o2_qc = hw_buf_canary(dev, NULL, (size_t)B * N * sizeof(float), off4);
    id<MTLBuffer> o2_mm = hw_buf_canary(dev, NULL, B * sizeof(float), off4);
    id<MTLBuffer> o2_it = hw_buf_canary(dev, NULL, B * sizeof(uint32_t), off4);
    id<MTLBuffer> o2_cv = hw_buf_canary(dev, NULL, B * sizeof(uint32_t), off4);
    id<MTLBuffer> s2 = hw_buf_canary(dev, NULL, 16u, off4);

    id<MTLBuffer> b_bf = hw_buf_canary(dev, bf, M * sizeof(uint32_t), off4);
    id<MTLBuffer> b_bt3 = hw_buf_canary(dev, bt, M * sizeof(uint32_t), off4);
    id<MTLBuffer> b_bb = hw_buf_canary(dev, bb, M * sizeof(float), off4);
    id<MTLBuffer> b_fm = hw_buf_canary(dev, fm, M * sizeof(float), off4);
    id<MTLBuffer> b_xb = hw_buf_canary(dev, xb, (size_t)N * N * sizeof(float), off4);
    id<MTLBuffer> b_oi = hw_buf_canary(dev, oi, M * sizeof(uint32_t), off4);
    id<MTLBuffer> b_f0 = hw_buf_canary(dev, f0, M * sizeof(float), off4);
    id<MTLBuffer> o3_ml = hw_buf_canary(dev, NULL, M * sizeof(float), off4);
    id<MTLBuffer> o3_wb = hw_buf_canary(dev, NULL, M * sizeof(uint32_t), off4);
    id<MTLBuffer> o3_ov = hw_buf_canary(dev, NULL, M * sizeof(uint32_t), off4);
    id<MTLBuffer> o3_sv = hw_buf_canary(dev, NULL, M * sizeof(float), off4);
    id<MTLBuffer> o3_is = hw_buf_canary(dev, NULL, M * sizeof(uint32_t), off4);
    id<MTLBuffer> s3 = hw_buf_canary(dev, NULL, 16u, off4);

    id<MTLBuffer> b_gb = hw_buf_canary(dev, gb, G * sizeof(uint32_t), off4);
    id<MTLBuffer> b_c2 = hw_buf_canary(dev, c2, G * sizeof(float), off4);
    id<MTLBuffer> b_c1 = hw_buf_canary(dev, c1, G * sizeof(float), off4);
    id<MTLBuffer> b_mn = hw_buf_canary(dev, pmn, G * sizeof(float), off4);
    id<MTLBuffer> b_mx = hw_buf_canary(dev, pmx, G * sizeof(float), off4);
    id<MTLBuffer> b_pl = hw_buf_canary(dev, pld, N * sizeof(float), off4);
    id<MTLBuffer> o4_pg = hw_buf_canary(dev, NULL, G * sizeof(float), off4);
    id<MTLBuffer> o4_th = hw_buf_canary(dev, NULL, N * sizeof(float), off4);
    id<MTLBuffer> o4_fl = hw_buf_canary(dev, NULL, M * sizeof(float), off4);
    id<MTLBuffer> o4_lm = hw_buf_canary(dev, NULL, N * sizeof(float), off4);
    id<MTLBuffer> o4_cg = hw_buf_canary(dev, NULL, M * sizeof(uint32_t), off4);
    id<MTLBuffer> o4_ob = hw_buf_canary(dev, NULL, sizeof(float), off4);
    id<MTLBuffer> o4_pr = hw_buf_canary(dev, NULL, sizeof(float), off4);
    id<MTLBuffer> o4_dr = hw_buf_canary(dev, NULL, sizeof(float), off4);
    id<MTLBuffer> o4_cv = hw_buf_canary(dev, NULL, sizeof(uint32_t), off4);
    id<MTLBuffer> s4 = hw_buf_canary(dev, NULL, 16u, off4);

    id<MTLBuffer> b_mi = hw_buf_canary(dev, mi, sizeof mi, off4);
    id<MTLBuffer> b_di = hw_buf_canary(dev, di, sizeof di, off4);
    id<MTLBuffer> b_em = hw_buf_canary(dev, em, sizeof em, off4);
    id<MTLBuffer> b_yg = hw_buf_canary(dev, yg, sizeof yg, off4);
    id<MTLBuffer> b_yb = hw_buf_canary(dev, yb, sizeof yb, off4);
    id<MTLBuffer> b_pm5 = hw_buf_canary(dev, pm5, sizeof pm5, off4);
    id<MTLBuffer> b_d05 = hw_buf_canary(dev, d05, sizeof d05, off4);
    id<MTLBuffer> b_w05 = hw_buf_canary(dev, w05, sizeof w05, off4);
    id<MTLBuffer> b_tf5 = hw_buf_canary(dev, tf5, sizeof tf5, off4);
    id<MTLBuffer> b_tc5 = hw_buf_canary(dev, tc5, sizeof tc5, off4);
    id<MTLBuffer> b_bk5 = hw_buf_canary(dev, bk5, sizeof bk5, off4);
    id<MTLBuffer> o5_do = hw_buf_canary(dev, NULL, sizeof r5_do, off4);
    id<MTLBuffer> o5_wo = hw_buf_canary(dev, NULL, sizeof r5_wo, off4);
    id<MTLBuffer> o5_sp = hw_buf_canary(dev, NULL, sizeof r5_sp, off4);
    id<MTLBuffer> o5_cc = hw_buf_canary(dev, NULL, sizeof r5_cc, off4);
    id<MTLBuffer> o5_en = hw_buf_canary(dev, NULL, sizeof r5_en, off4);
    id<MTLBuffer> o5_st = hw_buf_canary(dev, NULL, sizeof r5_st, off4);
    id<MTLBuffer> s5 = hw_buf_canary(dev, NULL, 16u, off4);

    id<MTLBuffer> b_z1r = hw_buf_canary(dev, z1r, sizeof z1r, off4);
    id<MTLBuffer> b_z1i = hw_buf_canary(dev, z1i, sizeof z1i, off4);
    id<MTLBuffer> b_vpr = hw_buf_canary(dev, vpr, sizeof vpr, off4);
    id<MTLBuffer> b_vpi = hw_buf_canary(dev, vpi, sizeof vpi, off4);
    id<MTLBuffer> o6_i3r = hw_buf_canary(dev, NULL, sizeof r6_i3r, off4);
    id<MTLBuffer> o6_i3i = hw_buf_canary(dev, NULL, sizeof r6_i3i, off4);
    id<MTLBuffer> o6_i3m = hw_buf_canary(dev, NULL, sizeof r6_i3m, off4);
    id<MTLBuffer> o6_vm3 = hw_buf_canary(dev, NULL, sizeof r6_vm3, off4);
    id<MTLBuffer> o6_s3 = hw_buf_canary(dev, NULL, sizeof r6_s3, off4);
    id<MTLBuffer> s6 = hw_buf_canary(dev, NULL, 16u, off4);

    // Chain ALL 6 _encode calls into ONE command buffer + test pre-encoder error atomicity!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_power_ybus_mismatch_f32_encode(
              ctx, (__bridge void *)cb, &yd, (__bridge void *)b_br, off4,
              (__bridge void *)b_gs, off4, (__bridge void *)b_bs, off4,
              (__bridge void *)b_bt, off4, (__bridge void *)b_rp, off4,
              (__bridge void *)b_ci, off4, (__bridge void *)b_vm0, off4,
              (__bridge void *)b_va0, off4, (__bridge void *)b_ps, off4,
              (__bridge void *)b_qs, off4, NULL, 0u, NULL, 0u,
              (__bridge void *)o1_pc, off4, (__bridge void *)o1_qc, off4,
              (__bridge void *)o1_dp, off4, (__bridge void *)o1_dq, off4,
              (__bridge void *)o1_mm, off4, (__bridge void *)s1, off4) == BM_OK);

    // Inject failing pre-encoder call (unaligned offset 2 + aliased buffers) mid-CB:
    // must return BM_ERR_ARG and leave cb completely intact!
    CHECK(bm_gpu_power_ybus_mismatch_f32_encode(
              ctx, (__bridge void *)cb, &yd, (__bridge void *)b_br, 2u,
              (__bridge void *)b_gs, off4, (__bridge void *)b_bs, off4,
              (__bridge void *)b_bt, off4, (__bridge void *)b_rp, off4,
              (__bridge void *)b_ci, off4, (__bridge void *)b_vm0, off4,
              (__bridge void *)b_va0, off4, (__bridge void *)b_ps, off4,
              (__bridge void *)b_qs, off4, NULL, 0u, NULL, 0u,
              (__bridge void *)o1_pc, off4, (__bridge void *)o1_qc, off4,
              (__bridge void *)o1_dp, off4, (__bridge void *)o1_dq, off4,
              (__bridge void *)o1_mm, off4, (__bridge void *)s1, off4) == BM_ERR_ARG);
    CHECK(bm_gpu_power_ybus_mismatch_f32_encode(
              ctx, (__bridge void *)cb, &yd, (__bridge void *)b_br, off4,
              (__bridge void *)b_gs, off4, (__bridge void *)b_bs, off4,
              (__bridge void *)b_bt, off4, (__bridge void *)b_rp, off4,
              (__bridge void *)b_ci, off4, (__bridge void *)b_vm0, off4,
              (__bridge void *)b_va0, off4, (__bridge void *)b_ps, off4,
              (__bridge void *)b_qs, off4, NULL, 0u, NULL, 0u,
              (__bridge void *)b_vm0, off4, (__bridge void *)o1_qc, off4,
              (__bridge void *)o1_dp, off4, (__bridge void *)o1_dq, off4,
              (__bridge void *)o1_mm, off4, (__bridge void *)s1, off4) == BM_ERR_ARG);

    CHECK(bm_gpu_power_acpf_f32_encode(
              ctx, (__bridge void *)cb, &ad, (__bridge void *)b_br, off4,
              (__bridge void *)b_gs, off4, (__bridge void *)b_bs, off4,
              (__bridge void *)b_bt, off4, (__bridge void *)b_rp, off4,
              (__bridge void *)b_ci, off4, (__bridge void *)b_vm0, off4,
              (__bridge void *)b_va0, off4, (__bridge void *)b_ps, off4,
              (__bridge void *)b_qs, off4, NULL, 0u, NULL, 0u,
              (__bridge void *)o2_vm, off4, (__bridge void *)o2_va, off4,
              (__bridge void *)o2_pc, off4, (__bridge void *)o2_qc, off4,
              (__bridge void *)o2_mm, off4, (__bridge void *)o2_it, off4,
              (__bridge void *)o2_cv, off4, NULL, 0u, (__bridge void *)s2, off4) == BM_OK);
    CHECK(bm_gpu_power_contingency_n1_f32_encode(
              ctx, (__bridge void *)cb, &cd, (__bridge void *)b_bf, off4,
              (__bridge void *)b_bt3, off4, (__bridge void *)b_bb, off4,
              (__bridge void *)b_fm, off4, (__bridge void *)b_xb, off4,
              (__bridge void *)b_oi, off4, (__bridge void *)b_f0, off4,
              (__bridge void *)o3_ml, off4, (__bridge void *)o3_wb, off4,
              (__bridge void *)o3_ov, off4, (__bridge void *)o3_sv, off4,
              (__bridge void *)o3_is, off4, NULL, 0u, NULL, 0u,
              (__bridge void *)s3, off4) == BM_OK);
    CHECK(bm_gpu_power_dcopf_f32_encode(
              ctx, (__bridge void *)cb, &dd, (__bridge void *)b_bf, off4,
              (__bridge void *)b_bt3, off4, (__bridge void *)b_bb, off4,
              (__bridge void *)b_fm, off4, (__bridge void *)b_xb, off4,
              (__bridge void *)b_gb, off4, (__bridge void *)b_c2, off4,
              (__bridge void *)b_c1, off4, (__bridge void *)b_mn, off4,
              (__bridge void *)b_mx, off4, (__bridge void *)b_pl, off4,
              (__bridge void *)o4_pg, off4, (__bridge void *)o4_th, off4,
              (__bridge void *)o4_fl, off4, (__bridge void *)o4_lm, off4,
              (__bridge void *)o4_cg, off4, (__bridge void *)o4_ob, off4,
              (__bridge void *)o4_pr, off4, (__bridge void *)o4_dr, off4,
              (__bridge void *)o4_cv, off4, (__bridge void *)s4, off4) == BM_OK);
    CHECK(bm_gpu_power_transient_swing_f32_encode(
              ctx, (__bridge void *)cb, &sd, (__bridge void *)b_mi, off4,
              (__bridge void *)b_di, off4, (__bridge void *)b_em, off4,
              NULL, 0u, (__bridge void *)b_yg, off4, (__bridge void *)b_yb, off4,
              (__bridge void *)b_pm5, off4, (__bridge void *)b_d05, off4,
              (__bridge void *)b_w05, off4, (__bridge void *)b_tf5, off4,
              (__bridge void *)b_tc5, off4, (__bridge void *)b_bk5, off4,
              (__bridge void *)b_bk5, off4, (__bridge void *)b_bk5, off4,
              (__bridge void *)o5_do, off4, (__bridge void *)o5_wo, off4,
              NULL, 0u, (__bridge void *)o5_sp, off4, (__bridge void *)o5_cc, off4,
              (__bridge void *)o5_en, off4, (__bridge void *)o5_st, off4,
              (__bridge void *)s5, off4) == BM_OK);
    CHECK(bm_gpu_power_short_circuit_f32_encode(
              ctx, (__bridge void *)cb, &scd, NULL, 0u, NULL, 0u,
              (__bridge void *)b_z1r, off4, (__bridge void *)b_z1i, off4,
              NULL, 0u, NULL, 0u, (__bridge void *)b_vpr, off4,
              (__bridge void *)b_vpi, off4, NULL, 0u, NULL, 0u,
              (__bridge void *)o6_i3r, off4, (__bridge void *)o6_i3i, off4,
              (__bridge void *)o6_i3m, off4, NULL, 0u, NULL, 0u, NULL, 0u,
              (__bridge void *)o6_vm3, off4, (__bridge void *)o6_s3, off4,
              NULL, 0u, NULL, 0u, NULL, 0u, NULL, 0u,
              (__bridge void *)s6, off4) == BM_OK);

    [cb commit];
    [cb waitUntilCompleted];
    CHECK([cb status] == MTLCommandBufferStatusCompleted);

    // Verify outputs + guard canaries + summary_buf[3] == 0.0f across all 6 ops!
    CHECK(rel_l2_f32((const float *)((const uint8_t *)[o1_pc contents] + off4), r1_pc, (size_t)B * N) < 1e-5);
    CHECK(max_abs_f32((const float *)((const uint8_t *)[o2_vm contents] + off4), r2_vm, (size_t)B * N) < 3e-4);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)[o3_ml contents] + off4), r3_ml, M) < 1e-5);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)[o4_pg contents] + off4), r4_pg, G) < 5e-3);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)[o5_do contents] + off4), r5_do, 4u) < 1e-4);
    CHECK(rel_l2_f32((const float *)((const uint8_t *)[o6_i3m contents] + off4), r6_i3m, 4u) < 1e-5);

    hw_check_canaries(o1_pc, (size_t)B * N * sizeof(float), off4);
    hw_check_canaries(o1_mm, B * sizeof(float), off4);
    hw_check_canaries(s1, 16u, off4);
    hw_check_canaries(o2_vm, (size_t)B * N * sizeof(float), off4);
    hw_check_canaries(o2_cv, B * sizeof(uint32_t), off4);
    hw_check_canaries(s2, 16u, off4);
    hw_check_canaries(o3_ml, M * sizeof(float), off4);
    hw_check_canaries(o3_is, M * sizeof(uint32_t), off4);
    hw_check_canaries(s3, 16u, off4);
    hw_check_canaries(o4_pg, G * sizeof(float), off4);
    hw_check_canaries(o4_lm, N * sizeof(float), off4);
    hw_check_canaries(s4, 16u, off4);
    hw_check_canaries(o5_do, sizeof r5_do, off4);
    hw_check_canaries(o5_st, sizeof r5_st, off4);
    hw_check_canaries(s5, 16u, off4);
    hw_check_canaries(o6_i3m, sizeof r6_i3m, off4);
    hw_check_canaries(o6_s3, sizeof r6_s3, off4);
    hw_check_canaries(s6, 16u, off4);

    id<MTLBuffer> sums[6] = {s1, s2, s3, s4, s5, s6};
    for (int i = 0; i < 6; i++) {
        const float *sf = (const float *)((const uint8_t *)[sums[i] contents] + off4);
        CHECK(isfinite(sf[0]) && isfinite(sf[1]) && isfinite(sf[2]));
        CHECK(sf[3] == 0.0f);
    }

    // 12 in-flight command buffers (stresses 8-slot MTLSharedEvent scratch pool)!
    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:12u];
    NSMutableArray<id<MTLBuffer>> *outs = [NSMutableArray arrayWithCapacity:12u];
    for (int i = 0; i < 12; i++) {
        id<MTLCommandBuffer> c = [q commandBuffer];
        id<MTLBuffer> op = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> oq = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> od = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> oqd = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> om = hw_buf_shared(dev, NULL, B * sizeof(float));
        CHECK(bm_gpu_power_ybus_mismatch_f32_encode(
                  ctx, (__bridge void *)c, &yd, (__bridge void *)b_br, off4,
                  (__bridge void *)b_gs, off4, (__bridge void *)b_bs, off4,
                  (__bridge void *)b_bt, off4, (__bridge void *)b_rp, off4,
                  (__bridge void *)b_ci, off4, (__bridge void *)b_vm0, off4,
                  (__bridge void *)b_va0, off4, (__bridge void *)b_ps, off4,
                  (__bridge void *)b_qs, off4, NULL, 0u, NULL, 0u,
                  (__bridge void *)op, 0u, (__bridge void *)oq, 0u,
                  (__bridge void *)od, 0u, (__bridge void *)oqd, 0u,
                  (__bridge void *)om, 0u, NULL, 0u) == BM_OK);
        [cbs addObject:c];
        [outs addObject:op];
    }
    for (int i = 0; i < 12; i++) [cbs[(NSUInteger)i] commit];
    for (int i = 0; i < 12; i++) {
        [cbs[(NSUInteger)i] waitUntilCompleted];
        CHECK([cbs[(NSUInteger)i] status] == MTLCommandBufferStatusCompleted);
        CHECK(rel_l2_f32((const float *)[outs[(NSUInteger)i] contents], r1_pc,
                         (size_t)B * N) < 1e-5);
    }

    // On-device summary_buf[3] status priority: 1.0f (NONFINITE) > 2.0f (RANGE)
    {
        uint32_t *bad_ci = (uint32_t *)malloc(NNZ * sizeof(uint32_t));
        memcpy(bad_ci, g.col_idx, NNZ * sizeof(uint32_t));
        bad_ci[0] = N + 3u;
        id<MTLBuffer> b_bad_ci = hw_buf_shared(dev, bad_ci, NNZ * sizeof(uint32_t));
        id<MTLBuffer> b_sum = hw_buf_shared(dev, NULL, 16u);
        id<MTLCommandBuffer> c_rng = [q commandBuffer];
        CHECK(bm_gpu_power_ybus_mismatch_f32_encode(
                  ctx, (__bridge void *)c_rng, &yd, (__bridge void *)b_br, off4,
                  (__bridge void *)b_gs, off4, (__bridge void *)b_bs, off4,
                  (__bridge void *)b_bt, off4, (__bridge void *)b_rp, off4,
                  (__bridge void *)b_bad_ci, 0u, (__bridge void *)b_vm0, off4,
                  (__bridge void *)b_va0, off4, (__bridge void *)b_ps, off4,
                  (__bridge void *)b_qs, off4, NULL, 0u, NULL, 0u,
                  (__bridge void *)o1_pc, off4, (__bridge void *)o1_qc, off4,
                  (__bridge void *)o1_dp, off4, (__bridge void *)o1_dq, off4,
                  (__bridge void *)o1_mm, off4, (__bridge void *)b_sum, 0u) == BM_OK);
        [c_rng commit];
        [c_rng waitUntilCompleted];
        CHECK(((const float *)[b_sum contents])[3] == 2.0f);

        float *bad_vm = (float *)malloc((size_t)B * N * sizeof(float));
        memcpy(bad_vm, vm0, (size_t)B * N * sizeof(float));
        bad_vm[1] = NAN;
        id<MTLBuffer> b_bad_vm = hw_buf_shared(dev, bad_vm, (size_t)B * N * sizeof(float));
        id<MTLCommandBuffer> c_nf = [q commandBuffer];
        CHECK(bm_gpu_power_ybus_mismatch_f32_encode(
                  ctx, (__bridge void *)c_nf, &yd, (__bridge void *)b_br, off4,
                  (__bridge void *)b_gs, off4, (__bridge void *)b_bs, off4,
                  (__bridge void *)b_bt, off4, (__bridge void *)b_rp, off4,
                  (__bridge void *)b_bad_ci, 0u, (__bridge void *)b_bad_vm, 0u,
                  (__bridge void *)b_va0, off4, (__bridge void *)b_ps, off4,
                  (__bridge void *)b_qs, off4, NULL, 0u, NULL, 0u,
                  (__bridge void *)o1_pc, off4, (__bridge void *)o1_qc, off4,
                  (__bridge void *)o1_dp, off4, (__bridge void *)o1_dq, off4,
                  (__bridge void *)o1_mm, off4, (__bridge void *)b_sum, 0u) == BM_OK);
        [c_nf commit];
        [c_nf waitUntilCompleted];
        CHECK(((const float *)[b_sum contents])[3] == 1.0f);
        free(bad_ci); free(bad_vm);
    }

    free(vm0); free(va0); free(ps); free(qs);
    free(r1_pc); free(r1_qc); free(r1_dp); free(r1_dq); free(r1_mm);
    free(r2_vm); free(r2_va); free(r2_pc); free(r2_qc); free(r2_mm); free(r2_it); free(r2_cv);
    free(bf); free(bt); free(bb); free(fm); free(oi); free(f0); free(xb);
    free(r3_ml); free(r3_wb); free(r3_ov); free(r3_sv); free(r3_is);
    test_grid_free(&g);
    bm_gpu_power_free(ctx);
}

// Extreme 0.01/0.50/0.99 HETERO splits, unaligned fallback, and true 66-call
// steady info == NULL recalibration!
static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_power *ctx = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_power_create((__bridge void *)dev, (__bridge void *)q,
                              BM_POWER_HETERO, &ctx, msg, sizeof msg) == BM_OK);

    // Invalid set_split bounds
    CHECK(bm_gpu_power_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_power_set_split(ctx, -0.1f) == BM_ERR_ARG);
    CHECK(bm_gpu_power_set_split(ctx, 1.0f) == BM_ERR_ARG);
    CHECK(bm_gpu_power_set_split(ctx, 1.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_power_set_split(ctx, NAN) == BM_ERR_ARG);
    CHECK(bm_gpu_power_set_split(ctx, INFINITY) == BM_ERR_ARG);
    CHECK(bm_gpu_power_set_split(ctx, 0.0f) == BM_OK);

    test_grid g;
    test_grid_build(&g, 64u, 16740ull, 0, 1);
    const uint32_t N = g.n, M = g.m, NNZ = g.nnz, B = 64u;
    float *vm = (float *)malloc((size_t)B * N * sizeof(float));
    float *va = (float *)malloc((size_t)B * N * sizeof(float));
    float *ps = (float *)malloc((size_t)B * N * sizeof(float));
    float *qs = (float *)malloc((size_t)B * N * sizeof(float));
    hw_fill_acpf_inputs(&g, B, 16741ull, vm, va, ps, qs);

    float *r_pc = (float *)malloc((size_t)B * N * sizeof(float));
    float *r_qc = (float *)malloc((size_t)B * N * sizeof(float));
    float *r_dp = (float *)malloc((size_t)B * N * sizeof(float));
    float *r_dq = (float *)malloc((size_t)B * N * sizeof(float));
    float *r_mm = (float *)malloc(B * sizeof(float));
    bm_power_ybus_desc yd = {N, M, NNZ, B, 0u};
    CHECK(bm_cpu_power_ybus_mismatch_f32(&yd, g.br, g.gs, g.bs, g.btype, g.row_ptr, g.col_idx,
                                         vm, va, ps, qs, NULL, NULL, r_pc, r_qc, r_dp, r_dq,
                                         r_mm, NULL, NULL) == BM_OK);

    id<MTLBuffer> b_br = hw_buf_shared(dev, g.br, M * sizeof(bm_power_branch));
    id<MTLBuffer> b_gs = hw_buf_shared(dev, g.gs, N * sizeof(float));
    id<MTLBuffer> b_bs = hw_buf_shared(dev, g.bs, N * sizeof(float));
    id<MTLBuffer> b_bt = hw_buf_shared(dev, g.btype, N * sizeof(uint32_t));
    id<MTLBuffer> b_rp = hw_buf_shared(dev, g.row_ptr, (N + 1u) * sizeof(uint32_t));
    id<MTLBuffer> b_ci = hw_buf_shared(dev, g.col_idx, NNZ * sizeof(uint32_t));
    id<MTLBuffer> b_vm = hw_buf_shared(dev, vm, (size_t)B * N * sizeof(float));
    id<MTLBuffer> b_va = hw_buf_shared(dev, va, (size_t)B * N * sizeof(float));
    id<MTLBuffer> b_ps = hw_buf_shared(dev, ps, (size_t)B * N * sizeof(float));
    id<MTLBuffer> b_qs = hw_buf_shared(dev, qs, (size_t)B * N * sizeof(float));
    id<MTLBuffer> o_pc = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
    id<MTLBuffer> o_qc = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
    id<MTLBuffer> o_dp = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
    id<MTLBuffer> o_dq = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
    id<MTLBuffer> o_mm = hw_buf_shared(dev, NULL, B * sizeof(float));

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_power_set_split(ctx, splits[si]) == BM_OK);
        bm_power_info info = {0};
        CHECK(bm_gpu_power_ybus_mismatch_f32(
                  ctx, &yd, (__bridge void *)b_br, (__bridge void *)b_gs,
                  (__bridge void *)b_bs, (__bridge void *)b_bt,
                  (__bridge void *)b_rp, (__bridge void *)b_ci,
                  (__bridge void *)b_vm, (__bridge void *)b_va,
                  (__bridge void *)b_ps, (__bridge void *)b_qs, NULL, NULL,
                  (__bridge void *)o_pc, (__bridge void *)o_qc,
                  (__bridge void *)o_dp, (__bridge void *)o_dq,
                  (__bridge void *)o_mm, NULL, &info) == BM_OK);
        CHECK(rel_l2_f32((const float *)[o_pc contents], r_pc, (size_t)B * N) < 1e-5);
        CHECK(rel_l2_f32((const float *)[o_mm contents], r_mm, B) < 1e-5);
        CHECK(info.gpu_items > 0ull && info.cpu_items > 0ull &&
              info.gpu_items + info.cpu_items == B);
    }

    // Small unaligned batch fallback (B = 16 < 32 cannot 128B-split -> clean fallback)
    {
        bm_power_ybus_desc yd_sm = {N, M, NNZ, 16u, 0u};
        CHECK(bm_gpu_power_set_split(ctx, 0.50f) == BM_OK);
        bm_power_info info = {0};
        CHECK(bm_gpu_power_ybus_mismatch_f32(
                  ctx, &yd_sm, (__bridge void *)b_br, (__bridge void *)b_gs,
                  (__bridge void *)b_bs, (__bridge void *)b_bt,
                  (__bridge void *)b_rp, (__bridge void *)b_ci,
                  (__bridge void *)b_vm, (__bridge void *)b_va,
                  (__bridge void *)b_ps, (__bridge void *)b_qs, NULL, NULL,
                  (__bridge void *)o_pc, (__bridge void *)o_qc,
                  (__bridge void *)o_dp, (__bridge void *)o_dq,
                  (__bridge void *)o_mm, NULL, &info) == BM_OK);
        CHECK(rel_l2_f32((const float *)[o_pc contents], r_pc, (size_t)16u * N) < 1e-5);
    }

    // True 66-call steady info == NULL recalibration (never toggling info != NULL inside!)
    CHECK(bm_gpu_power_set_split(ctx, 0.0f) == BM_OK);
    for (int k = 0; k < 66; k++) {
        CHECK(bm_gpu_power_ybus_mismatch_f32(
                  ctx, &yd, (__bridge void *)b_br, (__bridge void *)b_gs,
                  (__bridge void *)b_bs, (__bridge void *)b_bt,
                  (__bridge void *)b_rp, (__bridge void *)b_ci,
                  (__bridge void *)b_vm, (__bridge void *)b_va,
                  (__bridge void *)b_ps, (__bridge void *)b_qs, NULL, NULL,
                  (__bridge void *)o_pc, (__bridge void *)o_qc,
                  (__bridge void *)o_dp, (__bridge void *)o_dq,
                  (__bridge void *)o_mm, NULL, NULL) == BM_OK);
    }
    bm_power_info post_info = {0};
    CHECK(bm_gpu_power_ybus_mismatch_f32(
              ctx, &yd, (__bridge void *)b_br, (__bridge void *)b_gs,
              (__bridge void *)b_bs, (__bridge void *)b_bt,
              (__bridge void *)b_rp, (__bridge void *)b_ci,
              (__bridge void *)b_vm, (__bridge void *)b_va,
              (__bridge void *)b_ps, (__bridge void *)b_qs, NULL, NULL,
              (__bridge void *)o_pc, (__bridge void *)o_qc,
              (__bridge void *)o_dp, (__bridge void *)o_dq,
              (__bridge void *)o_mm, NULL, &post_info) == BM_OK);
    CHECK(rel_l2_f32((const float *)[o_pc contents], r_pc, (size_t)B * N) < 1e-5);
    CHECK(post_info.gpu_items + post_info.cpu_items == B);

    free(vm); free(va); free(ps); free(qs);
    free(r_pc); free(r_qc); free(r_dp); free(r_dq); free(r_mm);
    test_grid_free(&g);
    bm_gpu_power_free(ctx);
}

// 4-caller shared-handle GPU & HETERO TSan stress across all 6 pillars!
typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    bm_gpu_power *ctx_gpu;
    bm_gpu_power *ctx_het;
    uint32_t tid;
} hw_tsan_arg;

static void *hw_tsan_worker(void *raw)
{
    hw_tsan_arg *a = (hw_tsan_arg *)raw;
    @autoreleasepool {
        id<MTLDevice> dev = a->dev;
        test_grid g;
        test_grid_build(&g, 14u, 16750ull + a->tid, 0, 1);
        const uint32_t N = g.n, M = g.m, NNZ = g.nnz, B = 32u;
        float *vm = (float *)malloc((size_t)B * N * sizeof(float));
        float *va = (float *)malloc((size_t)B * N * sizeof(float));
        float *ps = (float *)malloc((size_t)B * N * sizeof(float));
        float *qs = (float *)malloc((size_t)B * N * sizeof(float));
        hw_fill_acpf_inputs(&g, B, 16760ull + a->tid, vm, va, ps, qs);

        id<MTLBuffer> b_br = hw_buf_shared(dev, g.br, M * sizeof(bm_power_branch));
        id<MTLBuffer> b_gs = hw_buf_shared(dev, g.gs, N * sizeof(float));
        id<MTLBuffer> b_bs = hw_buf_shared(dev, g.bs, N * sizeof(float));
        id<MTLBuffer> b_bt = hw_buf_shared(dev, g.btype, N * sizeof(uint32_t));
        id<MTLBuffer> b_rp = hw_buf_shared(dev, g.row_ptr, (N + 1u) * sizeof(uint32_t));
        id<MTLBuffer> b_ci = hw_buf_shared(dev, g.col_idx, NNZ * sizeof(uint32_t));
        id<MTLBuffer> b_vm = hw_buf_shared(dev, vm, (size_t)B * N * sizeof(float));
        id<MTLBuffer> b_va = hw_buf_shared(dev, va, (size_t)B * N * sizeof(float));
        id<MTLBuffer> b_ps = hw_buf_shared(dev, ps, (size_t)B * N * sizeof(float));
        id<MTLBuffer> b_qs = hw_buf_shared(dev, qs, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_pc = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_qc = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_dp = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_dq = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_mm = hw_buf_shared(dev, NULL, B * sizeof(float));
        id<MTLBuffer> o_vm = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_va = hw_buf_shared(dev, NULL, (size_t)B * N * sizeof(float));
        id<MTLBuffer> o_it = hw_buf_shared(dev, NULL, B * sizeof(uint32_t));
        id<MTLBuffer> o_cv = hw_buf_shared(dev, NULL, B * sizeof(uint32_t));

        bm_power_ybus_desc yd = {N, M, NNZ, B, 0u};
        bm_power_acpf_desc ad = {N, M, NNZ, B, BM_POWER_ACPF_FDLF_XB, 25u, 1e-4f, 0.2f, 2.0f, 0u};

        bm_gpu_power *pair[2] = {a->ctx_gpu, a->ctx_het};
        for (int ci = 0; ci < 2; ci++) {
            CHECK(bm_gpu_power_ybus_mismatch_f32(
                      pair[ci], &yd, (__bridge void *)b_br, (__bridge void *)b_gs,
                      (__bridge void *)b_bs, (__bridge void *)b_bt,
                      (__bridge void *)b_rp, (__bridge void *)b_ci,
                      (__bridge void *)b_vm, (__bridge void *)b_va,
                      (__bridge void *)b_ps, (__bridge void *)b_qs, NULL, NULL,
                      (__bridge void *)o_pc, (__bridge void *)o_qc,
                      (__bridge void *)o_dp, (__bridge void *)o_dq,
                      (__bridge void *)o_mm, NULL, NULL) == BM_OK);
            CHECK(bm_gpu_power_acpf_f32(
                      pair[ci], &ad, (__bridge void *)b_br, (__bridge void *)b_gs,
                      (__bridge void *)b_bs, (__bridge void *)b_bt,
                      (__bridge void *)b_rp, (__bridge void *)b_ci,
                      (__bridge void *)b_vm, (__bridge void *)b_va,
                      (__bridge void *)b_ps, (__bridge void *)b_qs, NULL, NULL,
                      (__bridge void *)o_vm, (__bridge void *)o_va,
                      (__bridge void *)o_pc, (__bridge void *)o_qc,
                      (__bridge void *)o_mm, (__bridge void *)o_it,
                      (__bridge void *)o_cv, NULL, NULL, NULL) == BM_OK);
        }

        // Contingency, DC-OPF, Swing, Short-Circuit
        uint32_t *bf = (uint32_t *)malloc(M * sizeof(uint32_t));
        uint32_t *bt = (uint32_t *)malloc(M * sizeof(uint32_t));
        float *bb = (float *)malloc(M * sizeof(float));
        float *fm = (float *)malloc(M * sizeof(float));
        uint32_t *oi = (uint32_t *)malloc(M * sizeof(uint32_t));
        float *f0 = (float *)malloc(M * sizeof(float));
        for (uint32_t l = 0u; l < M; l++) {
            bf[l] = g.br[l].from_bus; bt[l] = g.br[l].to_bus;
            bb[l] = 1.0f / g.br[l].x; fm[l] = 45.0f; oi[l] = l; f0[l] = 3.0f;
        }
        float *xb = (float *)malloc((size_t)N * N * sizeof(float));
        CHECK(bm_power_build_dc_xbus_f32(N, M, bf, bt, bb, 0u, xb) == BM_OK);
        id<MTLBuffer> b_bf = hw_buf_shared(dev, bf, M * sizeof(uint32_t));
        id<MTLBuffer> b_bt3 = hw_buf_shared(dev, bt, M * sizeof(uint32_t));
        id<MTLBuffer> b_bb = hw_buf_shared(dev, bb, M * sizeof(float));
        id<MTLBuffer> b_fm = hw_buf_shared(dev, fm, M * sizeof(float));
        id<MTLBuffer> b_xb = hw_buf_shared(dev, xb, (size_t)N * N * sizeof(float));
        id<MTLBuffer> b_oi = hw_buf_shared(dev, oi, M * sizeof(uint32_t));
        id<MTLBuffer> b_f0 = hw_buf_shared(dev, f0, M * sizeof(float));
        id<MTLBuffer> o3_ml = hw_buf_shared(dev, NULL, M * sizeof(float));
        id<MTLBuffer> o3_wb = hw_buf_shared(dev, NULL, M * sizeof(uint32_t));
        id<MTLBuffer> o3_ov = hw_buf_shared(dev, NULL, M * sizeof(uint32_t));
        id<MTLBuffer> o3_sv = hw_buf_shared(dev, NULL, M * sizeof(float));
        id<MTLBuffer> o3_is = hw_buf_shared(dev, NULL, M * sizeof(uint32_t));
        bm_power_cont_desc cd = {N, M, M, 1u, 0u, 1e-5f, 0u};

        const uint32_t G = 4u;
        uint32_t gb[4] = {0u, 3u, 6u, 10u};
        float c2[4] = {0.05f, 0.04f, 0.06f, 0.05f}, c1[4] = {10, 12, 15, 18};
        float pmn[4] = {0, 0, 0, 0}, pmx[4] = {120, 120, 120, 120}, pld[14];
        for (uint32_t i = 0u; i < N; i++) pld[i] = 5.0f;
        id<MTLBuffer> b_gb = hw_buf_shared(dev, gb, sizeof gb);
        id<MTLBuffer> b_c2 = hw_buf_shared(dev, c2, sizeof c2);
        id<MTLBuffer> b_c1 = hw_buf_shared(dev, c1, sizeof c1);
        id<MTLBuffer> b_mn = hw_buf_shared(dev, pmn, sizeof pmn);
        id<MTLBuffer> b_mx = hw_buf_shared(dev, pmx, sizeof pmx);
        id<MTLBuffer> b_pl = hw_buf_shared(dev, pld, sizeof pld);
        id<MTLBuffer> o4_pg = hw_buf_shared(dev, NULL, sizeof c2);
        id<MTLBuffer> o4_th = hw_buf_shared(dev, NULL, sizeof pld);
        id<MTLBuffer> o4_fl = hw_buf_shared(dev, NULL, M * sizeof(float));
        id<MTLBuffer> o4_lm = hw_buf_shared(dev, NULL, sizeof pld);
        id<MTLBuffer> o4_cg = hw_buf_shared(dev, NULL, M * sizeof(uint32_t));
        id<MTLBuffer> o4_ob = hw_buf_shared(dev, NULL, sizeof(float));
        id<MTLBuffer> o4_pr = hw_buf_shared(dev, NULL, sizeof(float));
        id<MTLBuffer> o4_dr = hw_buf_shared(dev, NULL, sizeof(float));
        id<MTLBuffer> o4_cv = hw_buf_shared(dev, NULL, sizeof(uint32_t));
        bm_power_dcopf_desc dd = {N, M, G, 1u, 0u, 300u, 1e-3f, 0.0f, 1.6f, 0u};

        float mi[4] = {0.05f, 0.06f, 0.05f, 0.07f}, di[4] = {0.01f, 0.01f, 0.01f, 0.01f};
        float em[4] = {1, 1, 1, 1}, yg[16] = {0}, yb[16] = {0,1,0,1, 1,0,1,0, 0,1,0,1, 1,0,1,0};
        float pm5[4] = {0.1f, -0.1f, 0.1f, -0.1f}, d05[4] = {0}, w05[4] = {0};
        float tf5[1] = {0.1f}, tc5[1] = {0.15f};
        uint32_t bk5[1] = {0u};
        id<MTLBuffer> b_mi = hw_buf_shared(dev, mi, sizeof mi);
        id<MTLBuffer> b_di = hw_buf_shared(dev, di, sizeof di);
        id<MTLBuffer> b_em = hw_buf_shared(dev, em, sizeof em);
        id<MTLBuffer> b_yg = hw_buf_shared(dev, yg, sizeof yg);
        id<MTLBuffer> b_yb = hw_buf_shared(dev, yb, sizeof yb);
        id<MTLBuffer> b_pm5 = hw_buf_shared(dev, pm5, sizeof pm5);
        id<MTLBuffer> b_d05 = hw_buf_shared(dev, d05, sizeof d05);
        id<MTLBuffer> b_w05 = hw_buf_shared(dev, w05, sizeof w05);
        id<MTLBuffer> b_tf5 = hw_buf_shared(dev, tf5, sizeof tf5);
        id<MTLBuffer> b_tc5 = hw_buf_shared(dev, tc5, sizeof tc5);
        id<MTLBuffer> b_bk5 = hw_buf_shared(dev, bk5, sizeof bk5);
        id<MTLBuffer> o5_do = hw_buf_shared(dev, NULL, sizeof d05);
        id<MTLBuffer> o5_wo = hw_buf_shared(dev, NULL, sizeof w05);
        id<MTLBuffer> o5_sp = hw_buf_shared(dev, NULL, sizeof(float));
        id<MTLBuffer> o5_cc = hw_buf_shared(dev, NULL, sizeof(float));
        id<MTLBuffer> o5_en = hw_buf_shared(dev, NULL, sizeof(float));
        id<MTLBuffer> o5_st = hw_buf_shared(dev, NULL, sizeof(uint32_t));
        bm_power_swing_desc sd = {4u, 1u, 16u, 1u, BM_POWER_INTEG_RK4, 0.005f, 0u};

        const uint32_t NS = 64u;
        float *z1r = (float *)calloc((size_t)NS * NS, sizeof(float));
        float *z1i = (float *)calloc((size_t)NS * NS, sizeof(float));
        float *vpr = (float *)malloc(NS * sizeof(float));
        float *vpi = (float *)calloc(NS, sizeof(float));
        for (uint32_t i = 0u; i < NS; i++) {
            z1r[i * NS + i] = 0.04f; z1i[i * NS + i] = 0.2f; vpr[i] = 1.0f;
        }
        id<MTLBuffer> b_z1r = hw_buf_shared(dev, z1r, (size_t)NS * NS * sizeof(float));
        id<MTLBuffer> b_z1i = hw_buf_shared(dev, z1i, (size_t)NS * NS * sizeof(float));
        id<MTLBuffer> b_vpr = hw_buf_shared(dev, vpr, NS * sizeof(float));
        id<MTLBuffer> b_vpi = hw_buf_shared(dev, vpi, NS * sizeof(float));
        id<MTLBuffer> o6_i3r = hw_buf_shared(dev, NULL, NS * sizeof(float));
        id<MTLBuffer> o6_i3i = hw_buf_shared(dev, NULL, NS * sizeof(float));
        id<MTLBuffer> o6_i3m = hw_buf_shared(dev, NULL, NS * sizeof(float));
        id<MTLBuffer> o6_vm3 = hw_buf_shared(dev, NULL, NS * sizeof(float));
        id<MTLBuffer> o6_s3 = hw_buf_shared(dev, NULL, NS * sizeof(uint32_t));
        bm_power_sc_desc scd = {NS, BM_POWER_FAULT_3PH, 0.85f, 0u};

        for (int ci = 0; ci < 2; ci++) {
            CHECK(bm_gpu_power_contingency_n1_f32(
                      pair[ci], &cd, (__bridge void *)b_bf, (__bridge void *)b_bt3,
                      (__bridge void *)b_bb, (__bridge void *)b_fm, (__bridge void *)b_xb,
                      (__bridge void *)b_oi, (__bridge void *)b_f0, (__bridge void *)o3_ml,
                      (__bridge void *)o3_wb, (__bridge void *)o3_ov, (__bridge void *)o3_sv,
                      (__bridge void *)o3_is, NULL, NULL, NULL, NULL) == BM_OK);
            CHECK(bm_gpu_power_dcopf_f32(
                      pair[ci], &dd, (__bridge void *)b_bf, (__bridge void *)b_bt3,
                      (__bridge void *)b_bb, (__bridge void *)b_fm, (__bridge void *)b_xb,
                      (__bridge void *)b_gb, (__bridge void *)b_c2, (__bridge void *)b_c1,
                      (__bridge void *)b_mn, (__bridge void *)b_mx, (__bridge void *)b_pl,
                      (__bridge void *)o4_pg, (__bridge void *)o4_th, (__bridge void *)o4_fl,
                      (__bridge void *)o4_lm, (__bridge void *)o4_cg, (__bridge void *)o4_ob,
                      (__bridge void *)o4_pr, (__bridge void *)o4_dr, (__bridge void *)o4_cv,
                      NULL, NULL) == BM_OK);
            CHECK(bm_gpu_power_transient_swing_f32(
                      pair[ci], &sd, (__bridge void *)b_mi, (__bridge void *)b_di,
                      (__bridge void *)b_em, NULL, (__bridge void *)b_yg, (__bridge void *)b_yb,
                      (__bridge void *)b_pm5, (__bridge void *)b_d05, (__bridge void *)b_w05,
                      (__bridge void *)b_tf5, (__bridge void *)b_tc5, (__bridge void *)b_bk5,
                      (__bridge void *)b_bk5, (__bridge void *)b_bk5, (__bridge void *)o5_do,
                      (__bridge void *)o5_wo, NULL, (__bridge void *)o5_sp, (__bridge void *)o5_cc,
                      (__bridge void *)o5_en, (__bridge void *)o5_st, NULL, NULL) == BM_OK);
            CHECK(bm_gpu_power_short_circuit_f32(
                      pair[ci], &scd, NULL, NULL, (__bridge void *)b_z1r, (__bridge void *)b_z1i,
                      NULL, NULL, (__bridge void *)b_vpr, (__bridge void *)b_vpi, NULL, NULL,
                      (__bridge void *)o6_i3r, (__bridge void *)o6_i3i, (__bridge void *)o6_i3m,
                      NULL, NULL, NULL, (__bridge void *)o6_vm3, (__bridge void *)o6_s3,
                      NULL, NULL, NULL, NULL, NULL, NULL) == BM_OK);
        }

        free(vm); free(va); free(ps); free(qs);
        free(bf); free(bt); free(bb); free(fm); free(oi); free(f0); free(xb);
        free(z1r); free(z1i); free(vpr); free(vpi);
        test_grid_free(&g);
    }
    return NULL;
}

static void test_hw_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_power *c_gpu = NULL, *c_het = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_power_create((__bridge void *)dev, (__bridge void *)q,
                              BM_POWER_GPU, &c_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_power_create((__bridge void *)dev, (__bridge void *)q,
                              BM_POWER_HETERO, &c_het, msg, sizeof msg) == BM_OK);
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (hw_tsan_arg){dev, c_gpu, c_het, (uint32_t)i};
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) CHECK(pthread_join(th[i], NULL) == 0);
    bm_gpu_power_free(c_gpu);
    bm_gpu_power_free(c_het);
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_power *c_gpu = NULL;
    char msg[256] = {0};
    CHECK(bm_gpu_power_create((__bridge void *)dev, (__bridge void *)q,
                              BM_POWER_GPU, &c_gpu, msg, sizeof msg) == BM_OK);
    if (!c_gpu) return;

    // 1. DC-OPF TG SRAM non-overlap when n_buses > 3 * (n_branches + 1):
    // N = 16, M = 2 -> nc = 3, 3 * nc = 9 < 16.
    {
        const uint32_t N = 16u, M = 2u, G = 16u, B = 2u;
        const uint32_t bf[2] = {0u, 1u};
        const uint32_t bt[2] = {1u, 2u};
        const float bb[2] = {10.0f, 8.0f};
        const float fm[2] = {0.20f, 0.50f}; // tight limit forces congestion & non-zero t_yc
        float xb[16 * 16];
        memset(xb, 0, sizeof xb);
        for (uint32_t i = 1u; i < N; i++) xb[i * N + i] = 0.1f;
        xb[1u * N + 2u] = 0.04f;
        xb[2u * N + 1u] = 0.04f;
        uint32_t gbus[16];
        float c2[16], c1[16];
        for (uint32_t k = 0u; k < G; k++) {
            gbus[k] = k;
            c2[k] = 0.02f + 0.005f * (float)k;
            c1[k] = 10.0f + 2.0f * (float)k;
        }
        float pmin[2 * 16], pmax[2 * 16], pld[2 * 16];
        for (uint32_t s = 0u; s < B; s++) {
            for (uint32_t k = 0u; k < G; k++) {
                pmin[s * G + k] = 0.0f;
                pmax[s * G + k] = 1.0f;
                pld[s * N + k] = (k == 1u) ? (0.60f + 0.10f * (float)s) : 0.05f;
            }
        }
        bm_power_dcopf_desc dd = {N, M, G, B, 0u, 600u, 1e-3f, 0.0f, 1.6f, 0u};
        float c_pg[2 * 16], c_th[2 * 16], c_fl[2 * 2], c_lmp[2 * 16];
        uint32_t c_cg[2 * 2], c_cv[2];
        float c_ob[2], c_pr[2], c_dr[2];
        CHECK(bm_cpu_power_dcopf_f32(&dd, bf, bt, bb, fm, xb, gbus, c2, c1,
                                     pmin, pmax, pld, c_pg, c_th, c_fl, c_lmp,
                                     c_cg, c_ob, c_pr, c_dr, c_cv, NULL,
                                     NULL) == BM_OK);

        id<MTLBuffer> b_bf = hw_buf_shared(dev, bf, sizeof bf);
        id<MTLBuffer> b_bt = hw_buf_shared(dev, bt, sizeof bt);
        id<MTLBuffer> b_bb = hw_buf_shared(dev, bb, sizeof bb);
        id<MTLBuffer> b_fm = hw_buf_shared(dev, fm, sizeof fm);
        id<MTLBuffer> b_xb = hw_buf_shared(dev, xb, sizeof xb);
        id<MTLBuffer> b_gb = hw_buf_shared(dev, gbus, sizeof gbus);
        id<MTLBuffer> b_c2 = hw_buf_shared(dev, c2, sizeof c2);
        id<MTLBuffer> b_c1 = hw_buf_shared(dev, c1, sizeof c1);
        id<MTLBuffer> b_pmn = hw_buf_shared(dev, pmin, sizeof pmin);
        id<MTLBuffer> b_pmx = hw_buf_shared(dev, pmax, sizeof pmax);
        id<MTLBuffer> b_pld = hw_buf_shared(dev, pld, sizeof pld);
        id<MTLBuffer> o_pg = hw_buf_shared(dev, NULL, sizeof c_pg);
        id<MTLBuffer> o_th = hw_buf_shared(dev, NULL, sizeof c_th);
        id<MTLBuffer> o_fl = hw_buf_shared(dev, NULL, sizeof c_fl);
        id<MTLBuffer> o_lm = hw_buf_shared(dev, NULL, sizeof c_lmp);
        id<MTLBuffer> o_cg = hw_buf_shared(dev, NULL, sizeof c_cg);
        id<MTLBuffer> o_ob = hw_buf_shared(dev, NULL, sizeof c_ob);
        id<MTLBuffer> o_pr = hw_buf_shared(dev, NULL, sizeof c_pr);
        id<MTLBuffer> o_dr = hw_buf_shared(dev, NULL, sizeof c_dr);
        id<MTLBuffer> o_cv = hw_buf_shared(dev, NULL, sizeof c_cv);

        // Test both direct GPU (host-prep TG) and composable _encode (device-prep TG).
        CHECK(bm_gpu_power_dcopf_f32(
                  c_gpu, &dd, (__bridge void *)b_bf, (__bridge void *)b_bt,
                  (__bridge void *)b_bb, (__bridge void *)b_fm, (__bridge void *)b_xb,
                  (__bridge void *)b_gb, (__bridge void *)b_c2, (__bridge void *)b_c1,
                  (__bridge void *)b_pmn, (__bridge void *)b_pmx, (__bridge void *)b_pld,
                  (__bridge void *)o_pg, (__bridge void *)o_th, (__bridge void *)o_fl,
                  (__bridge void *)o_lm, (__bridge void *)o_cg, (__bridge void *)o_ob,
                  (__bridge void *)o_pr, (__bridge void *)o_dr, (__bridge void *)o_cv,
                  NULL, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)o_pg.contents, c_pg, B * G) < 1e-3);
        CHECK(rel_l2_f32((const float *)o_lm.contents, c_lmp, B * N) < 1e-3);
        CHECK(max_abs_f32((const float *)o_dr.contents, c_dr, B) < 1e-3);
        for (uint32_t i = 0u; i < B * M; i++) {
            CHECK(((const uint32_t *)o_cg.contents)[i] == c_cg[i]);
        }

        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_power_dcopf_f32_encode(
                  c_gpu, (__bridge void *)cb, &dd, (__bridge void *)b_bf, 0u,
                  (__bridge void *)b_bt, 0u, (__bridge void *)b_bb, 0u,
                  (__bridge void *)b_fm, 0u, (__bridge void *)b_xb, 0u,
                  (__bridge void *)b_gb, 0u, (__bridge void *)b_c2, 0u,
                  (__bridge void *)b_c1, 0u, (__bridge void *)b_pmn, 0u,
                  (__bridge void *)b_pmx, 0u, (__bridge void *)b_pld, 0u,
                  (__bridge void *)o_pg, 0u, (__bridge void *)o_th, 0u,
                  (__bridge void *)o_fl, 0u, (__bridge void *)o_lm, 0u,
                  (__bridge void *)o_cg, 0u, (__bridge void *)o_ob, 0u,
                  (__bridge void *)o_pr, 0u, (__bridge void *)o_dr, 0u,
                  (__bridge void *)o_cv, 0u, NULL, 0u) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
        CHECK(rel_l2_f32((const float *)o_pg.contents, c_pg, B * G) < 1e-3);
        CHECK(rel_l2_f32((const float *)o_lm.contents, c_lmp, B * N) < 1e-3);
        CHECK(max_abs_f32((const float *)o_dr.contents, c_dr, B) < 1e-3);
    }

    // 2. DC-OPF GPU validation when n_gens > n_buses (B * G > max(M, G, N^2, B * N)):
    // Use private pmin buffer so GPU validation kernel k_val_dcopf runs directly!
    {
        const uint32_t N = 4u, M = 3u, G = 16u, B = 24u; // B*G = 384 > B*N = 96
        const uint32_t bf[3] = {0u, 1u, 2u};
        const uint32_t bt[3] = {1u, 2u, 3u};
        const float bb[3] = {10.0f, 10.0f, 10.0f};
        const float fm[3] = {5.0f, 5.0f, 5.0f};
        float xb[16];
        memset(xb, 0, sizeof xb);
        for (uint32_t i = 1u; i < N; i++) xb[i * N + i] = 0.1f;
        uint32_t gbus[16];
        float c2[16], c1[16];
        for (uint32_t k = 0u; k < G; k++) {
            gbus[k] = k % N;
            c2[k] = 0.05f;
            c1[k] = 10.0f + (float)k;
        }
        float pmin[24 * 16], pmax[24 * 16], pld[24 * 4];
        for (uint32_t i = 0u; i < B * G; i++) { pmin[i] = 0.0f; pmax[i] = 1.0f; }
        for (uint32_t i = 0u; i < B * N; i++) pld[i] = 0.25f;
        bm_power_dcopf_desc dd = {N, M, G, B, 0u, 100u, 1e-3f, 0.0f, 1.6f, 0u};

        id<MTLBuffer> b_bf = hw_buf_shared(dev, bf, sizeof bf);
        id<MTLBuffer> b_bt = hw_buf_shared(dev, bt, sizeof bt);
        id<MTLBuffer> b_bb = hw_buf_shared(dev, bb, sizeof bb);
        id<MTLBuffer> b_fm = hw_buf_shared(dev, fm, sizeof fm);
        id<MTLBuffer> b_xb = hw_buf_shared(dev, xb, sizeof xb);
        id<MTLBuffer> b_gb = hw_buf_shared(dev, gbus, sizeof gbus);
        id<MTLBuffer> b_c2 = hw_buf_shared(dev, c2, sizeof c2);
        id<MTLBuffer> b_c1 = hw_buf_shared(dev, c1, sizeof c1);
        id<MTLBuffer> b_pmx = hw_buf_shared(dev, pmax, sizeof pmax);
        id<MTLBuffer> b_pld = hw_buf_shared(dev, pld, sizeof pld);
        id<MTLBuffer> o_pg = hw_buf_shared(dev, NULL, sizeof pmin);
        id<MTLBuffer> o_th = hw_buf_shared(dev, NULL, sizeof pld);
        id<MTLBuffer> o_fl = hw_buf_shared(dev, NULL, (size_t)B * M * 4u);
        id<MTLBuffer> o_lm = hw_buf_shared(dev, NULL, sizeof pld);
        id<MTLBuffer> o_cg = hw_buf_shared(dev, NULL, (size_t)B * M * 4u);
        id<MTLBuffer> o_ob = hw_buf_shared(dev, NULL, (size_t)B * 4u);
        id<MTLBuffer> o_pr = hw_buf_shared(dev, NULL, (size_t)B * 4u);
        id<MTLBuffer> o_dr = hw_buf_shared(dev, NULL, (size_t)B * 4u);
        id<MTLBuffer> o_cv = hw_buf_shared(dev, NULL, (size_t)B * 4u);

        // Poison tail element 383 with NaN -> must return BM_ERR_NONFINITE!
        pmin[B * G - 1u] = NAN;
        id<MTLBuffer> b_pmn_nan = hw_buf_private(dev, q, pmin, sizeof pmin);
        CHECK(bm_gpu_power_dcopf_f32(
                  c_gpu, &dd, (__bridge void *)b_bf, (__bridge void *)b_bt,
                  (__bridge void *)b_bb, (__bridge void *)b_fm, (__bridge void *)b_xb,
                  (__bridge void *)b_gb, (__bridge void *)b_c2, (__bridge void *)b_c1,
                  (__bridge void *)b_pmn_nan, (__bridge void *)b_pmx, (__bridge void *)b_pld,
                  (__bridge void *)o_pg, (__bridge void *)o_th, (__bridge void *)o_fl,
                  (__bridge void *)o_lm, (__bridge void *)o_cg, (__bridge void *)o_ob,
                  (__bridge void *)o_pr, (__bridge void *)o_dr, (__bridge void *)o_cv,
                  NULL, NULL) == BM_ERR_NONFINITE);

        // Poison tail element 383 with pmin > pmax -> must return BM_ERR_RANGE!
        pmin[B * G - 1u] = 5.0f;
        id<MTLBuffer> b_pmn_rng = hw_buf_private(dev, q, pmin, sizeof pmin);
        CHECK(bm_gpu_power_dcopf_f32(
                  c_gpu, &dd, (__bridge void *)b_bf, (__bridge void *)b_bt,
                  (__bridge void *)b_bb, (__bridge void *)b_fm, (__bridge void *)b_xb,
                  (__bridge void *)b_gb, (__bridge void *)b_c2, (__bridge void *)b_c1,
                  (__bridge void *)b_pmn_rng, (__bridge void *)b_pmx, (__bridge void *)b_pld,
                  (__bridge void *)o_pg, (__bridge void *)o_th, (__bridge void *)o_fl,
                  (__bridge void *)o_lm, (__bridge void *)o_cg, (__bridge void *)o_ob,
                  (__bridge void *)o_pr, (__bridge void *)o_dr, (__bridge void *)o_cv,
                  NULL, NULL) == BM_ERR_RANGE);
    }

    // 3. Contingency k_val_cont: unaligned xb_off = 4u + grid-stride validation > 65536!
    {
        const uint32_t N = 4u, M = 32u, K = 32u, B = 1u;
        uint32_t bf[32], bt[32], oidx[32];
        float bb[32], fm[32], f0[32];
        for (uint32_t e = 0u; e < M; e++) {
            bf[e] = e % N;
            bt[e] = (e + 1u) % N;
            bb[e] = 10.0f;
            fm[e] = 2.0f;
            f0[e] = 0.25f * (float)(1 + (e & 3u));
            oidx[e] = e;
        }
        float xb[16];
        memset(xb, 0, sizeof xb);
        for (uint32_t i = 1u; i < N; i++) xb[i * N + i] = 0.075f;
        bm_power_cont_desc cd = {N, M, K, B, 0u, 1e-4f, 0u};

        float c_ml[32], c_sv[32];
        uint32_t c_wb[32], c_ov[32], c_is[32];
        CHECK(bm_cpu_power_contingency_n1_f32(&cd, bf, bt, bb, fm, xb, oidx, f0,
                                              c_ml, c_wb, c_ov, c_sv, c_is,
                                              NULL, NULL, NULL, NULL) == BM_OK);

        const size_t off4 = 4u;
        id<MTLBuffer> b_bf = hw_buf_canary(dev, bf, sizeof bf, off4);
        id<MTLBuffer> b_bt = hw_buf_canary(dev, bt, sizeof bt, off4);
        id<MTLBuffer> b_bb = hw_buf_canary(dev, bb, sizeof bb, off4);
        id<MTLBuffer> b_fm = hw_buf_canary(dev, fm, sizeof fm, off4);
        id<MTLBuffer> b_xb = hw_buf_canary(dev, xb, sizeof xb, off4);
        id<MTLBuffer> b_oi = hw_buf_canary(dev, oidx, sizeof oidx, off4);
        id<MTLBuffer> b_f0 = hw_buf_canary(dev, f0, sizeof f0, off4);
        id<MTLBuffer> o_ml = hw_buf_canary(dev, NULL, sizeof c_ml, off4);
        id<MTLBuffer> o_wb = hw_buf_canary(dev, NULL, sizeof c_wb, off4);
        id<MTLBuffer> o_ov = hw_buf_canary(dev, NULL, sizeof c_ov, off4);
        id<MTLBuffer> o_sv = hw_buf_canary(dev, NULL, sizeof c_sv, off4);
        id<MTLBuffer> o_is = hw_buf_canary(dev, NULL, sizeof c_is, off4);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_power_contingency_n1_f32_encode(
                  c_gpu, (__bridge void *)cb, &cd, (__bridge void *)b_bf, off4,
                  (__bridge void *)b_bt, off4, (__bridge void *)b_bb, off4,
                  (__bridge void *)b_fm, off4, (__bridge void *)b_xb, off4,
                  (__bridge void *)b_oi, off4, (__bridge void *)b_f0, off4,
                  (__bridge void *)o_ml, off4, (__bridge void *)o_wb, off4,
                  (__bridge void *)o_ov, off4, (__bridge void *)o_sv, off4,
                  (__bridge void *)o_is, off4, NULL, 0u, NULL, 0u, NULL, 0u) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
        hw_check_canaries(o_ml, sizeof c_ml, off4);
        hw_check_canaries(o_sv, sizeof c_sv, off4);
        CHECK(max_abs_f32((const float *)((const uint8_t *)o_ml.contents + off4),
                          c_ml, K) < 1e-4);

        // Out-of-range tail outage index oidx[31] = M must return BM_ERR_RANGE!
        oidx[K - 1u] = M;
        id<MTLBuffer> b_bf0 = hw_buf_shared(dev, bf, sizeof bf);
        id<MTLBuffer> b_bt0 = hw_buf_shared(dev, bt, sizeof bt);
        id<MTLBuffer> b_bb0 = hw_buf_shared(dev, bb, sizeof bb);
        id<MTLBuffer> b_fm0 = hw_buf_shared(dev, fm, sizeof fm);
        id<MTLBuffer> b_xb0 = hw_buf_shared(dev, xb, sizeof xb);
        id<MTLBuffer> b_oi_bad = hw_buf_shared(dev, oidx, sizeof oidx);
        id<MTLBuffer> b_f00 = hw_buf_shared(dev, f0, sizeof f0);
        id<MTLBuffer> o_ml0 = hw_buf_shared(dev, NULL, sizeof c_ml);
        id<MTLBuffer> o_wb0 = hw_buf_shared(dev, NULL, sizeof c_wb);
        id<MTLBuffer> o_ov0 = hw_buf_shared(dev, NULL, sizeof c_ov);
        id<MTLBuffer> o_sv0 = hw_buf_shared(dev, NULL, sizeof c_sv);
        id<MTLBuffer> o_is0 = hw_buf_shared(dev, NULL, sizeof c_is);
        CHECK(bm_gpu_power_contingency_n1_f32(
                  c_gpu, &cd, (__bridge void *)b_bf0, (__bridge void *)b_bt0,
                  (__bridge void *)b_bb0, (__bridge void *)b_fm0, (__bridge void *)b_xb0,
                  (__bridge void *)b_oi_bad, (__bridge void *)b_f00,
                  (__bridge void *)o_ml0, (__bridge void *)o_wb0, (__bridge void *)o_ov0,
                  (__bridge void *)o_sv0, (__bridge void *)o_is0, NULL, NULL,
                  NULL, NULL) == BM_ERR_RANGE);

        // Tail f0 NaN past 65536 (B * M = 2050 * 32 = 65600 > 65536) must be caught!
        const uint32_t B2 = 2050u;
        bm_power_cont_desc cd2 = {N, M, 1u, B2, 0u, 1e-4f, 0u};
        uint32_t oi1[1] = {0u};
        float *f0_big = (float *)calloc((size_t)B2 * M, sizeof(float));
        f0_big[(size_t)B2 * M - 1u] = NAN;
        id<MTLBuffer> b_oi1 = hw_buf_shared(dev, oi1, sizeof oi1);
        id<MTLBuffer> b_f0b = hw_buf_shared(dev, f0_big, (size_t)B2 * M * 4u);
        id<MTLBuffer> o_ml2 = hw_buf_shared(dev, NULL, (size_t)B2 * 4u);
        id<MTLBuffer> o_wb2 = hw_buf_shared(dev, NULL, (size_t)B2 * 4u);
        id<MTLBuffer> o_ov2 = hw_buf_shared(dev, NULL, (size_t)B2 * 4u);
        id<MTLBuffer> o_sv2 = hw_buf_shared(dev, NULL, (size_t)B2 * 4u);
        id<MTLBuffer> o_is2 = hw_buf_shared(dev, NULL, (size_t)B2 * 4u);
        CHECK(bm_gpu_power_contingency_n1_f32(
                  c_gpu, &cd2, (__bridge void *)b_bf0, (__bridge void *)b_bt0,
                  (__bridge void *)b_bb0, (__bridge void *)b_fm0, (__bridge void *)b_xb0,
                  (__bridge void *)b_oi1, (__bridge void *)b_f0b,
                  (__bridge void *)o_ml2, (__bridge void *)o_wb2, (__bridge void *)o_ov2,
                  (__bridge void *)o_sv2, (__bridge void *)o_is2, NULL, NULL,
                  NULL, NULL) == BM_ERR_NONFINITE);
        free(f0_big);
    }

    // 4. Swing k_swing_large (G = 260 > 256): initial t = 0 COI spread peak!
    {
        const uint32_t G = 260u, B = 1u, S = 8u;
        float *mi = (float *)malloc(G * sizeof(float));
        float *di = (float *)malloc(G * sizeof(float));
        float *em = (float *)malloc(G * sizeof(float));
        uint32_t *gfl = (uint32_t *)calloc(G, sizeof(uint32_t));
        float *yg = (float *)calloc((size_t)G * G, sizeof(float));
        float *yb = (float *)calloc((size_t)G * G, sizeof(float));
        float *pm = (float *)calloc(G, sizeof(float));
        float *d0 = (float *)calloc(G, sizeof(float));
        float *w0 = (float *)calloc(G, sizeof(float));
        gfl[0] = BM_POWER_GEN_INFINITE;
        for (uint32_t i = 0u; i < G; i++) {
            mi[i] = 1.0f;
            di[i] = 8.0f;
            em[i] = 1.0f;
        }
        // Star coupling to infinite bus 0 -> strong restoring torque toward delta = 0.
        for (uint32_t i = 1u; i < G; i++) {
            yb[i * G + 0u] = 2.5f;
            yb[0u * G + i] = 2.5f;
            yb[i * G + i] = -2.5f;
            yb[0u * G + 0u] -= 2.5f;
        }
        d0[1] = 0.8f; // Initial t = 0 spread is 0.8 rad and strictly decays for t > 0!
        const float tf = 0.0f, tc = 0.0f;
        const uint32_t bk = 0u;
        bm_power_swing_desc sd = {G, B, S, 1u, BM_POWER_INTEG_RK4, 0.01f, 0u};

        float *c_del = (float *)malloc(G * sizeof(float));
        float *c_omg = (float *)malloc(G * sizeof(float));
        float c_msp = 0.0f, c_cct = 0.0f, c_eng = 0.0f;
        uint32_t c_stb = 0u;
        CHECK(bm_cpu_power_transient_swing_f32(
                  &sd, mi, di, em, gfl, yg, yb, pm, d0, w0, &tf, &tc, &bk, &bk,
                  &bk, c_del, c_omg, NULL, &c_msp, &c_cct, &c_eng, &c_stb,
                  NULL, NULL) == BM_OK);
        CHECK(c_msp >= 0.7999f);

        id<MTLBuffer> b_mi = hw_buf_shared(dev, mi, G * 4u);
        id<MTLBuffer> b_di = hw_buf_shared(dev, di, G * 4u);
        id<MTLBuffer> b_em = hw_buf_shared(dev, em, G * 4u);
        id<MTLBuffer> b_gf = hw_buf_shared(dev, gfl, G * 4u);
        id<MTLBuffer> b_yg = hw_buf_shared(dev, yg, (size_t)G * G * 4u);
        id<MTLBuffer> b_yb = hw_buf_shared(dev, yb, (size_t)G * G * 4u);
        id<MTLBuffer> b_pm = hw_buf_shared(dev, pm, G * 4u);
        id<MTLBuffer> b_d0 = hw_buf_shared(dev, d0, G * 4u);
        id<MTLBuffer> b_w0 = hw_buf_shared(dev, w0, G * 4u);
        id<MTLBuffer> b_tf = hw_buf_shared(dev, &tf, 4u);
        id<MTLBuffer> b_tc = hw_buf_shared(dev, &tc, 4u);
        id<MTLBuffer> b_bk = hw_buf_shared(dev, &bk, 4u);
        id<MTLBuffer> o_del = hw_buf_shared(dev, NULL, G * 4u);
        id<MTLBuffer> o_omg = hw_buf_shared(dev, NULL, G * 4u);
        id<MTLBuffer> o_msp = hw_buf_shared(dev, NULL, 4u);
        id<MTLBuffer> o_cct = hw_buf_shared(dev, NULL, 4u);
        id<MTLBuffer> o_eng = hw_buf_shared(dev, NULL, 4u);
        id<MTLBuffer> o_stb = hw_buf_shared(dev, NULL, 4u);
        CHECK(bm_gpu_power_transient_swing_f32(
                  c_gpu, &sd, (__bridge void *)b_mi, (__bridge void *)b_di,
                  (__bridge void *)b_em, (__bridge void *)b_gf,
                  (__bridge void *)b_yg, (__bridge void *)b_yb,
                  (__bridge void *)b_pm, (__bridge void *)b_d0,
                  (__bridge void *)b_w0, (__bridge void *)b_tf,
                  (__bridge void *)b_tc, (__bridge void *)b_bk,
                  (__bridge void *)b_bk, (__bridge void *)b_bk,
                  (__bridge void *)o_del, (__bridge void *)o_omg, NULL,
                  (__bridge void *)o_msp, (__bridge void *)o_cct,
                  (__bridge void *)o_eng, (__bridge void *)o_stb, NULL,
                  NULL) == BM_OK);
        const float g_msp = *(const float *)o_msp.contents;
        CHECK(g_msp >= 0.7999f);
        CHECK(fabsf(g_msp - c_msp) < 1e-4f);
        CHECK(*(const uint32_t *)o_stb.contents == c_stb);
        free(mi); free(di); free(em); free(gfl);
        free(yg); free(yb); free(pm); free(d0); free(w0);
        free(c_del); free(c_omg);
    }

    // 5. Inactive optional Metal buffers must never be bound or touched:
    // Short-circuit 3PH with tiny 4-byte inactive SLG buffers & ACPF NR without Q-limits.
    {
        const uint32_t N = 16u;
        float z1r[16 * 16], z1i[16 * 16], vpr[16], vpi[16];
        memset(z1r, 0, sizeof z1r);
        memset(z1i, 0, sizeof z1i);
        for (uint32_t i = 0u; i < N; i++) {
            z1r[i * N + i] = 0.02f;
            z1i[i * N + i] = 0.12f;
            vpr[i] = 1.0f;
            vpi[i] = 0.0f;
        }
        bm_power_sc_desc scd = {N, BM_POWER_FAULT_3PH, 0.8f, 0u};
        float c_i3r[16], c_i3i[16], c_i3m[16], c_vm3[16];
        uint32_t c_sg3[16];
        CHECK(bm_cpu_power_short_circuit_f32(&scd, NULL, NULL, z1r, z1i, NULL, NULL,
                                             vpr, vpi, NULL, NULL, c_i3r, c_i3i,
                                             c_i3m, NULL, NULL, NULL, c_vm3, c_sg3,
                                             NULL, NULL, NULL, NULL, NULL,
                                             NULL) == BM_OK);

        const uint32_t sentinel = 0xA5A5A5A5u;
        id<MTLBuffer> tiny_in = hw_buf_shared(dev, &sentinel, 4u);
        id<MTLBuffer> tiny_out = hw_buf_shared(dev, &sentinel, 4u);
        id<MTLBuffer> b_z1r = hw_buf_shared(dev, z1r, sizeof z1r);
        id<MTLBuffer> b_z1i = hw_buf_shared(dev, z1i, sizeof z1i);
        id<MTLBuffer> b_vpr = hw_buf_shared(dev, vpr, sizeof vpr);
        id<MTLBuffer> b_vpi = hw_buf_shared(dev, vpi, sizeof vpi);
        id<MTLBuffer> o_i3r = hw_buf_shared(dev, NULL, sizeof c_i3r);
        id<MTLBuffer> o_i3i = hw_buf_shared(dev, NULL, sizeof c_i3i);
        id<MTLBuffer> o_i3m = hw_buf_shared(dev, NULL, sizeof c_i3m);
        id<MTLBuffer> o_vm3 = hw_buf_shared(dev, NULL, sizeof c_vm3);
        id<MTLBuffer> o_sg3 = hw_buf_shared(dev, NULL, sizeof c_sg3);

        id<MTLCommandBuffer> cb = [q commandBuffer];
        CHECK(bm_gpu_power_short_circuit_f32_encode(
                  c_gpu, (__bridge void *)cb, &scd,
                  (__bridge void *)tiny_in, 0u, (__bridge void *)tiny_in, 0u,
                  (__bridge void *)b_z1r, 0u, (__bridge void *)b_z1i, 0u,
                  (__bridge void *)tiny_in, 0u, (__bridge void *)tiny_in, 0u,
                  (__bridge void *)b_vpr, 0u, (__bridge void *)b_vpi, 0u,
                  NULL, 0u, NULL, 0u,
                  (__bridge void *)o_i3r, 0u, (__bridge void *)o_i3i, 0u,
                  (__bridge void *)o_i3m, 0u,
                  (__bridge void *)tiny_out, 0u, (__bridge void *)tiny_out, 0u,
                  (__bridge void *)tiny_out, 0u,
                  (__bridge void *)o_vm3, 0u, (__bridge void *)o_sg3, 0u,
                  (__bridge void *)tiny_out, 0u, (__bridge void *)tiny_out, 0u,
                  NULL, 0u, NULL, 0u, NULL, 0u) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
        CHECK(max_abs_f32((const float *)o_i3m.contents, c_i3m, N) < 1e-4);
        CHECK(*(const uint32_t *)tiny_out.contents == sentinel);

        // ACPF NR without BM_POWER_ACPF_ENFORCE_QLIM must ignore tiny qmn/qmx.
        test_grid g;
        test_grid_build(&g, N, 16799ull, 0, 0);
        float vm0[16], va0[16], ps[16], qs[16];
        hw_fill_acpf_inputs(&g, 1u, 16798ull, vm0, va0, ps, qs);
        bm_power_acpf_desc ad = {N, g.m, g.nnz, 1u, BM_POWER_ACPF_NR,
                                 30u, 1e-4f, 0.5f, 1.5f, 0u};
        float c_vmo[16], c_vao[16], c_pco[16], c_qco[16], c_mm[1];
        uint32_t c_it[1], c_cv[1];
        CHECK(bm_cpu_power_acpf_f32(&ad, g.br, g.gs, g.bs, g.btype, g.row_ptr,
                                    g.col_idx, vm0, va0, ps, qs, NULL, NULL,
                                    c_vmo, c_vao, c_pco, c_qco, c_mm, c_it,
                                    c_cv, NULL, NULL, NULL) == BM_OK);
        id<MTLBuffer> b_br = hw_buf_shared(dev, g.br, g.m * sizeof(bm_power_branch));
        id<MTLBuffer> b_gs = hw_buf_shared(dev, g.gs, N * 4u);
        id<MTLBuffer> b_bs = hw_buf_shared(dev, g.bs, N * 4u);
        id<MTLBuffer> b_bt = hw_buf_shared(dev, g.btype, N * 4u);
        id<MTLBuffer> b_rp = hw_buf_shared(dev, g.row_ptr, (N + 1u) * 4u);
        id<MTLBuffer> b_ci = hw_buf_shared(dev, g.col_idx, g.nnz * 4u);
        id<MTLBuffer> b_vm0 = hw_buf_shared(dev, vm0, sizeof vm0);
        id<MTLBuffer> b_va0 = hw_buf_shared(dev, va0, sizeof va0);
        id<MTLBuffer> b_ps = hw_buf_shared(dev, ps, sizeof ps);
        id<MTLBuffer> b_qs = hw_buf_shared(dev, qs, sizeof qs);
        id<MTLBuffer> o_vmo = hw_buf_shared(dev, NULL, sizeof c_vmo);
        id<MTLBuffer> o_vao = hw_buf_shared(dev, NULL, sizeof c_vao);
        id<MTLBuffer> o_pco = hw_buf_shared(dev, NULL, sizeof c_pco);
        id<MTLBuffer> o_qco = hw_buf_shared(dev, NULL, sizeof c_qco);
        id<MTLBuffer> o_mm = hw_buf_shared(dev, NULL, 4u);
        id<MTLBuffer> o_it = hw_buf_shared(dev, NULL, 4u);
        id<MTLBuffer> o_cv = hw_buf_shared(dev, NULL, 4u);
        id<MTLCommandBuffer> cb2 = [q commandBuffer];
        CHECK(bm_gpu_power_acpf_f32_encode(
                  c_gpu, (__bridge void *)cb2, &ad, (__bridge void *)b_br, 0u,
                  (__bridge void *)b_gs, 0u, (__bridge void *)b_bs, 0u,
                  (__bridge void *)b_bt, 0u, (__bridge void *)b_rp, 0u,
                  (__bridge void *)b_ci, 0u, (__bridge void *)b_vm0, 0u,
                  (__bridge void *)b_va0, 0u, (__bridge void *)b_ps, 0u,
                  (__bridge void *)b_qs, 0u, (__bridge void *)tiny_in, 0u,
                  (__bridge void *)tiny_in, 0u, (__bridge void *)o_vmo, 0u,
                  (__bridge void *)o_vao, 0u, (__bridge void *)o_pco, 0u,
                  (__bridge void *)o_qco, 0u, (__bridge void *)o_mm, 0u,
                  (__bridge void *)o_it, 0u, (__bridge void *)o_cv, 0u,
                  NULL, 0u, NULL, 0u) == BM_OK);
        [cb2 commit];
        [cb2 waitUntilCompleted];
        CHECK(cb2.status == MTLCommandBufferStatusCompleted);
        CHECK(max_abs_f32((const float *)o_vmo.contents, c_vmo, N) < 1e-4);
        CHECK(*(const uint32_t *)o_cv.contents == c_cv[0]);
        test_grid_free(&g);
    }

    bm_gpu_power_free(c_gpu);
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
            test_ybus_mismatch_cpu();
            test_acpf_cpu();
            test_contingency_n1_cpu();
            test_dcopf_cpu();
            test_transient_swing_cpu();
            test_short_circuit_cpu();
            test_cpu_tsan();
        }
    }
    int fails = atomic_load(&g_failures);
    if (fails != 0) {
        fprintf(stderr, "test_power: %d failure(s)\n", fails);
        return EXIT_FAILURE;
    }
    printf("test_power%s: all checks passed\n",
           (argc > 1 && strcmp(argv[1], "hw") == 0) ? " hw" : "");
    return EXIT_SUCCESS;
}
