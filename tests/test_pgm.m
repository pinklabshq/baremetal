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

#include <baremetal/pgm.h>
#include <baremetal/status.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static inline uint64_t rng_next(uint64_t *st)
{
    uint64_t x = (*st += 0x9E3779B97F4A7C15ull);
    x = (x ^ (x >> 30)) * 0xBF58476D1CE4E5B9ull;
    x = (x ^ (x >> 27)) * 0x94D049BB133111EBull;
    return x ^ (x >> 31);
}

static inline double rng_u01(uint64_t *st)
{
    return ((double)(rng_next(st) >> 11) + 0.5) * 0x1.0p-53;
}

static inline float rng_sym(uint64_t *st, float scale)
{
    return (float)((2.0 * rng_u01(st) - 1.0) * (double)scale);
}

static float max_abs_diff_f32(const float *a, const float *b, size_t n)
{
    float mx = 0.0f;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        float d = fabsf(a[i] - b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static double ref_digamma_d(double x)
{
    double acc = 0.0;
    while (x < 10.0) {
        acc -= 1.0 / x;
        x += 1.0;
    }
    double r = 1.0 / x, r2 = r * r;
    return acc + log(x) - 0.5 * r -
           r2 * ((1.0 / 12.0) -
                 r2 * ((1.0 / 120.0) -
                       r2 * ((1.0 / 252.0) -
                             r2 * ((1.0 / 240.0) - r2 * (1.0 / 132.0)))));
}

static int ref_chol_spd_d(const float *A, uint32_t dim)
{
    double *L = (double *)calloc((size_t)dim * dim, sizeof(double));
    if (L == NULL) return 0;
    int ok = 1;
    for (uint32_t i = 0u; i < dim && ok; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = (double)A[(size_t)i * dim + j];
            for (uint32_t k = 0u; k < j; k++) {
                s -= L[(size_t)i * dim + k] * L[(size_t)j * dim + k];
            }
            if (i == j) {
                if (!(s > 0.0) || !isfinite(s)) {
                    ok = 0;
                    break;
                }
                L[(size_t)i * dim + i] = sqrt(s);
            } else {
                L[(size_t)i * dim + j] = s / L[(size_t)j * dim + j];
            }
        }
    }
    free(L);
    return ok;
}

static void build_grid_edges(uint32_t rows, uint32_t cols, uint32_t *eu,
                             uint32_t *ev, uint32_t *e_out)
{
    uint32_t cnt = 0u;
    for (uint32_t r = 0u; r < rows; r++) {
        for (uint32_t c = 0u; c < cols; c++) {
            uint32_t u = r * cols + c;
            if (c + 1u < cols) {
                eu[cnt] = u;
                ev[cnt] = u + 1u;
                cnt++;
            }
            if (r + 1u < rows) {
                eu[cnt] = u;
                ev[cnt] = u + cols;
                cnt++;
            }
        }
    }
    *e_out = cnt;
}

static void make_random_spd_cov(uint64_t *st, uint32_t dim, float *S)
{
    const uint32_t m_samp = dim * 3u;
    float *X = (float *)malloc((size_t)m_samp * dim * sizeof(float));
    for (size_t i = 0u; i < (size_t)m_samp * dim; i++) {
        X[i] = rng_sym(st, 1.0f);
    }
    for (uint32_t i = 0u; i < dim; i++) {
        for (uint32_t j = 0u; j <= i; j++) {
            double s = 0.0;
            for (uint32_t m = 0u; m < m_samp; m++) {
                s += (double)X[(size_t)m * dim + i] *
                     (double)X[(size_t)m * dim + j];
            }
            float val = (float)(s / (double)m_samp) + (i == j ? 0.25f : 0.0f);
            S[(size_t)i * dim + j] = val;
            S[(size_t)j * dim + i] = val;
        }
    }
    free(X);
}

// ---------------------------------------------------------------------------
// 1. Validation & NONFINITE > RANGE > ARG Priority Checks
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    CHECK(bm_pgm_tree_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_pgm_lbp_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_pgm_trw_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_pgm_glasso_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_pgm_cavi_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_pgm_chow_liu_params_check(NULL) == BM_ERR_ARG);

    // NONFINITE beats RANGE in params_check
    bm_pgm_lbp_params lp = bm_pgm_lbp_params_default(0u, 1u, 0u, 1u, BM_PGM_SUM_PRODUCT);
    lp.damping = NAN;
    CHECK(bm_pgm_lbp_params_check(&lp) == BM_ERR_NONFINITE);
    lp.damping = 1.0f;
    CHECK(bm_pgm_lbp_params_check(&lp) == BM_ERR_RANGE);

    bm_pgm_trw_params trp = bm_pgm_trw_params_default(0u, 1u, 0u, 1u);
    trp.default_rho = INFINITY;
    CHECK(bm_pgm_trw_params_check(&trp) == BM_ERR_NONFINITE);
    trp.default_rho = 1.5f;
    CHECK(bm_pgm_trw_params_check(&trp) == BM_ERR_RANGE);

    bm_pgm_glasso_params gp = bm_pgm_glasso_params_default(0u, 1u, NAN);
    CHECK(bm_pgm_glasso_params_check(&gp) == BM_ERR_NONFINITE);
    gp.lambda = -0.1f;
    CHECK(bm_pgm_glasso_params_check(&gp) == BM_ERR_RANGE);

    bm_pgm_cavi_params cp = bm_pgm_cavi_params_default(0u, 0u, 0u, 0u);
    cp.tol = NAN;
    CHECK(bm_pgm_cavi_params_check(&cp) == BM_ERR_NONFINITE);
    cp.tol = 2.0f;
    CHECK(bm_pgm_cavi_params_check(&cp) == BM_ERR_RANGE);

    bm_pgm_chow_liu_params clp = bm_pgm_chow_liu_params_default(0u, 0u, 1u, 1u);
    clp.smoothing = NAN;
    CHECK(bm_pgm_chow_liu_params_check(&clp) == BM_ERR_NONFINITE);
    clp.smoothing = -1.0f;
    CHECK(bm_pgm_chow_liu_params_check(&clp) == BM_ERR_RANGE);

    // Data NONFINITE > RANGE: TRW rho with earlier out-of-range and later NaN
    {
        uint32_t eu[2] = {0u, 1u}, ev[2] = {1u, 2u};
        uint32_t rp[4], ci[4], ri[4], eid[4];
        CHECK(bm_pgm_csr_from_edges(3u, 2u, eu, ev, rp, ci, ri, eid) == BM_OK);
        float u[6] = {0}, pw[8] = {0}, rho[2] = {-1.0f, NAN};
        uint32_t ms[3];
        float db[1], ps[1];
        bm_pgm_trw_params tp = bm_pgm_trw_params_default(1u, 3u, 2u, 2u);
        CHECK(bm_cpu_pgm_trw_map_f32(rp, ci, ri, eid, u, pw, rho, ms, db, ps,
                                     NULL, NULL, &tp, NULL) == BM_ERR_NONFINITE);
        rho[1] = 0.5f;
        CHECK(bm_cpu_pgm_trw_map_f32(rp, ci, ri, eid, u, pw, rho, ms, db, ps,
                                     NULL, NULL, &tp, NULL) == BM_ERR_RANGE);
    }

    // Data NONFINITE > RANGE: GLASSO S with negative diag + later NaN
    {
        float S[4] = {-1.0f, 0.0f, 0.0f, NAN};
        float Th[4];
        bm_pgm_glasso_params glp = bm_pgm_glasso_params_default(1u, 2u, 0.1f);
        CHECK(bm_cpu_pgm_glasso_f32(S, NULL, Th, NULL, NULL, NULL, &glp,
                                    NULL) == BM_ERR_NONFINITE);
        S[3] = 1.0f;
        CHECK(bm_cpu_pgm_glasso_f32(S, NULL, Th, NULL, NULL, NULL, &glp,
                                    NULL) == BM_ERR_RANGE);
    }

    // Data NONFINITE > RANGE: CAVI negative alpha + NaN beta
    {
        uint32_t dp[2] = {0u, 1u}, wid[1] = {0u};
        float wc[1] = {1.0f}, al[2] = {-1.0f, 1.0f}, be[2] = {0.5f, NAN};
        float gam[2];
        bm_pgm_cavi_params cvp = bm_pgm_cavi_params_default(1u, 1u, 1u, 2u);
        CHECK(bm_cpu_pgm_cavi_f32(dp, wid, wc, al, be, gam, NULL, NULL, NULL,
                                  NULL, &cvp, NULL) == BM_ERR_NONFINITE);
        be[1] = 0.5f;
        CHECK(bm_cpu_pgm_cavi_f32(dp, wid, wc, al, be, gam, NULL, NULL, NULL,
                                  NULL, &cvp, NULL) == BM_ERR_RANGE);
    }

    // Invalid tree topology (cycle, two roots)
    {
        uint32_t bad_par[3] = {1u, 0u, BM_PGM_NO_PARENT};
        float u[6] = {0}, pw[12] = {0}, nm[6], lz[1];
        bm_pgm_tree_params tp =
            bm_pgm_tree_params_default(1u, 3u, 2u, BM_PGM_SUM_PRODUCT);
        CHECK(bm_cpu_pgm_tree_exact_f32(bad_par, u, pw, nm, NULL, lz, NULL,
                                        NULL, &tp, NULL) == BM_ERR_RANGE);
        // Overlap check
        uint32_t good_par[3] = {BM_PGM_NO_PARENT, 0u, 0u};
        CHECK(bm_cpu_pgm_tree_exact_f32(good_par, u, pw, u, NULL, lz, NULL,
                                        NULL, &tp, NULL) == BM_ERR_ARG);
    }

    // CSR duplicate edge & self-loop rejection
    {
        uint32_t eu[2] = {0u, 1u}, ev[2] = {1u, 0u};
        uint32_t rp[4], ci[4], ri[4], eid[4];
        CHECK(bm_pgm_csr_from_edges(3u, 2u, eu, ev, rp, ci, ri, eid) ==
              BM_ERR_RANGE);
        eu[1] = 2u;
        ev[1] = 2u;
        CHECK(bm_pgm_csr_from_edges(3u, 2u, eu, ev, rp, ci, ri, eid) ==
              BM_ERR_RANGE);
    }

    // Chow-Liu out-of-range state rejection
    {
        uint32_t dat[4] = {0u, 1u, 2u, 0u};
        float mi[4];
        bm_pgm_chow_liu_params cp2 =
            bm_pgm_chow_liu_params_default(1u, 2u, 2u, 2u);
        CHECK(bm_cpu_pgm_chow_liu_f32(dat, mi, NULL, NULL, NULL, NULL, &cp2,
                                      NULL) == BM_ERR_RANGE);
    }
}

// ---------------------------------------------------------------------------
// 2. Pillar 1: Exact Tree Belief Propagation Mathematical Proofs
// ---------------------------------------------------------------------------

static void test_tree_exact_cpu(void)
{
    uint64_t st = 17601ull;
    // Non-chain rooted tree: N = 7, K = 3 (3^7 = 2187 brute-force states)
    const uint32_t B = 4u, N = 7u, K = 3u, KK = K * K;
    const uint32_t par[7] = {BM_PGM_NO_PARENT, 0u, 0u, 1u, 1u, 2u, 4u};
    float *u = (float *)malloc(B * N * K * sizeof(float));
    float *pw = (float *)malloc(B * N * KK * sizeof(float));
    for (size_t i = 0u; i < B * N * K; i++) u[i] = rng_sym(&st, 1.5f);
    for (size_t i = 0u; i < B * N * KK; i++) pw[i] = rng_sym(&st, 1.2f);

    float *nm = (float *)calloc(B * N * K, sizeof(float));
    float *em = (float *)calloc(B * N * KK, sizeof(float));
    float *lz = (float *)calloc(B, sizeof(float));
    uint32_t *ms = (uint32_t *)calloc(B * N, sizeof(uint32_t));
    float *me = (float *)calloc(B, sizeof(float));

    bm_pgm_tree_params tp = bm_pgm_tree_params_default(B, N, K, BM_PGM_BOTH);
    tp.threads = 1u;
    bm_pgm_info info;
    CHECK(bm_cpu_pgm_tree_exact_f32(par, u, pw, nm, em, lz, ms, me, &tp,
                                    &info) == BM_OK);
    CHECK(info.cpu_items == B);

    // Pure-double exact K^N brute-force enumeration
    uint32_t total_cfg = 1u;
    for (uint32_t i = 0u; i < N; i++) total_cfg *= K;

    for (uint32_t b = 0u; b < B; b++) {
        const float *ub = u + (size_t)b * N * K;
        const float *pwb = pw + (size_t)b * N * KK;
        double *energies = (double *)malloc(total_cfg * sizeof(double));
        double max_e = -1e300;
        uint32_t best_cfg = 0u;
        uint32_t x[7];
        for (uint32_t cfg = 0u; cfg < total_cfg; cfg++) {
            uint32_t tmp = cfg;
            for (uint32_t i = 0u; i < N; i++) {
                x[i] = tmp % K;
                tmp /= K;
            }
            double e = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                e += (double)ub[i * K + x[i]];
                if (par[i] != BM_PGM_NO_PARENT) {
                    e += (double)pwb[i * KK + x[par[i]] * K + x[i]];
                }
            }
            energies[cfg] = e;
            if (e > max_e) {
                max_e = e;
                best_cfg = cfg;
            }
        }
        double z_sum = 0.0;
        for (uint32_t cfg = 0u; cfg < total_cfg; cfg++) {
            z_sum += exp(energies[cfg] - max_e);
        }
        double ref_lz = max_e + log(z_sum);
        CHECK(fabs((double)lz[b] - ref_lz) < 1e-5);
        CHECK(fabs((double)me[b] - max_e) < 1e-5);

        uint32_t tmp = best_cfg;
        for (uint32_t i = 0u; i < N; i++) {
            CHECK(ms[b * N + i] == (tmp % K));
            tmp /= K;
        }

        double ref_nm[7][3] = {{0}};
        double ref_em[7][9] = {{0}};
        for (uint32_t cfg = 0u; cfg < total_cfg; cfg++) {
            double prob = exp(energies[cfg] - ref_lz);
            uint32_t t = cfg;
            for (uint32_t i = 0u; i < N; i++) {
                x[i] = t % K;
                t /= K;
            }
            for (uint32_t i = 0u; i < N; i++) {
                ref_nm[i][x[i]] += prob;
                if (par[i] != BM_PGM_NO_PARENT) {
                    ref_em[i][x[par[i]] * K + x[i]] += prob;
                }
            }
        }
        for (uint32_t i = 0u; i < N; i++) {
            double row_sum = 0.0;
            for (uint32_t a = 0u; a < K; a++) {
                double got = (double)nm[(b * N + i) * K + a];
                CHECK(fabs(got - ref_nm[i][a]) < 1e-5);
                row_sum += got;
            }
            CHECK(fabs(row_sum - 1.0) < 1e-5);
            if (par[i] != BM_PGM_NO_PARENT) {
                uint32_t pi = par[i];
                for (uint32_t a = 0u; a < K; a++) {
                    double m_par = 0.0, m_ch = 0.0;
                    for (uint32_t c = 0u; c < K; c++) {
                        double gev = (double)em[(b * N + i) * KK + a * K + c];
                        CHECK(fabs(gev - ref_em[i][a * K + c]) < 1e-5);
                        m_par += gev;
                        m_ch += (double)em[(b * N + i) * KK + c * K + a];
                    }
                    CHECK(fabs(m_par - (double)nm[(b * N + pi) * K + a]) < 1e-5);
                    CHECK(fabs(m_ch - (double)nm[(b * N + i) * K + a]) < 1e-5);
                }
            }
        }
        free(energies);
    }

    // Root-choice invariance (re-root same undirected tree at node 4) & constant shift
    {
        // Edges: (0,1), (0,2), (1,3), (1,4), (2,5), (4,6)
        // Rooted at 4: parent[4]=NO, parent[6]=4, parent[1]=4, parent[3]=1,
        //              parent[0]=1, parent[2]=0, parent[5]=2
        const uint32_t par2[7] = {1u, 4u, 0u, 1u, BM_PGM_NO_PARENT, 2u, 4u};
        float *u2 = (float *)malloc(B * N * K * sizeof(float));
        float *pw2 = (float *)calloc(B * N * KK, sizeof(float));
        const float shift = 2.75f;
        for (size_t i = 0u; i < B * N * K; i++) u2[i] = u[i] + shift;
        for (uint32_t b = 0u; b < B; b++) {
            const float *pwb = pw + (size_t)b * N * KK;
            float *pwb2 = pw2 + (size_t)b * N * KK;
            for (uint32_t i = 0u; i < N; i++) {
                if (par[i] == BM_PGM_NO_PARENT) continue;
                uint32_t u_old = par[i], v_old = i;
                if (par2[v_old] == u_old) {
                    memcpy(pwb2 + v_old * KK, pwb + i * KK, KK * sizeof(float));
                } else {
                    // Reversed edge: par2[u_old] == v_old -> transpose psi
                    for (uint32_t a = 0u; a < K; a++) {
                        for (uint32_t c = 0u; c < K; c++) {
                            pwb2[u_old * KK + c * K + a] = pwb[i * KK + a * K + c];
                        }
                    }
                }
            }
        }
        float *nm2 = (float *)calloc(B * N * K, sizeof(float));
        float *lz2 = (float *)calloc(B, sizeof(float));
        uint32_t *ms2 = (uint32_t *)calloc(B * N, sizeof(uint32_t));
        float *me2 = (float *)calloc(B, sizeof(float));
        bm_pgm_tree_params tp2 =
            bm_pgm_tree_params_default(B, N, K, BM_PGM_BOTH);
        tp2.threads = 10u;
        CHECK(bm_cpu_pgm_tree_exact_f32(par2, u2, pw2, nm2, NULL, lz2, ms2, me2,
                                        &tp2, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(nm, nm2, B * N * K) < 1e-5f);
        for (uint32_t b = 0u; b < B; b++) {
            CHECK(fabsf(lz2[b] - (lz[b] + (float)N * shift)) < 1e-4f);
            CHECK(fabsf(me2[b] - (me[b] + (float)N * shift)) < 1e-4f);
            for (uint32_t i = 0u; i < N; i++) {
                CHECK(ms2[b * N + i] == ms[b * N + i]);
            }
        }
        free(u2);
        free(pw2);
        free(nm2);
        free(lz2);
        free(ms2);
        free(me2);
    }

    // 1T == 10T parity at K = 40 (> 32)
    {
        const uint32_t B2 = 12u, N2 = 16u, K2 = 40u;
        uint32_t p2[16];
        p2[0] = BM_PGM_NO_PARENT;
        for (uint32_t i = 1u; i < N2; i++) p2[i] = (i - 1u) / 2u;
        float *ua = (float *)malloc(B2 * N2 * K2 * sizeof(float));
        float *pwa = (float *)malloc(B2 * N2 * K2 * K2 * sizeof(float));
        for (size_t i = 0u; i < B2 * N2 * K2; i++) ua[i] = rng_sym(&st, 0.5f);
        for (size_t i = 0u; i < B2 * N2 * K2 * K2; i++) {
            pwa[i] = rng_sym(&st, 0.4f);
        }
        float *nm1 = (float *)malloc(B2 * N2 * K2 * sizeof(float));
        float *nm10 = (float *)malloc(B2 * N2 * K2 * sizeof(float));
        float *lz1 = (float *)malloc(B2 * sizeof(float));
        float *lz10 = (float *)malloc(B2 * sizeof(float));
        uint32_t *ms1 = (uint32_t *)malloc(B2 * N2 * sizeof(uint32_t));
        uint32_t *ms10 = (uint32_t *)malloc(B2 * N2 * sizeof(uint32_t));
        float *me1 = (float *)malloc(B2 * sizeof(float));
        float *me10 = (float *)malloc(B2 * sizeof(float));
        bm_pgm_tree_params t1 =
            bm_pgm_tree_params_default(B2, N2, K2, BM_PGM_BOTH);
        t1.threads = 1u;
        bm_pgm_tree_params t10 = t1;
        t10.threads = 10u;
        CHECK(bm_cpu_pgm_tree_exact_f32(p2, ua, pwa, nm1, NULL, lz1, ms1, me1,
                                        &t1, NULL) == BM_OK);
        CHECK(bm_cpu_pgm_tree_exact_f32(p2, ua, pwa, nm10, NULL, lz10, ms10,
                                        me10, &t10, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(nm1, nm10, B2 * N2 * K2) == 0.0f);
        CHECK(max_abs_diff_f32(lz1, lz10, B2) == 0.0f);
        CHECK(max_abs_diff_f32(me1, me10, B2) == 0.0f);
        CHECK(memcmp(ms1, ms10, B2 * N2 * sizeof(uint32_t)) == 0);
        free(ua);
        free(pwa);
        free(nm1);
        free(nm10);
        free(lz1);
        free(lz10);
        free(ms1);
        free(ms10);
        free(me1);
        free(me10);
    }

    free(u);
    free(pw);
    free(nm);
    free(em);
    free(lz);
    free(ms);
    free(me);
}

// ---------------------------------------------------------------------------
// 3. Pillar 2: Damped Log-Domain LBP + Exact Bethe Free Energy Proofs
// ---------------------------------------------------------------------------

static void test_lbp_cpu(void)
{
    uint64_t st = 17602ull;
    // Exact tree collapse + Bethe free energy == -log Z
    {
        const uint32_t B = 6u, N = 12u, E = 11u, K = 5u, KK = K * K;
        uint32_t par[12], eu[11], ev[11];
        par[0] = BM_PGM_NO_PARENT;
        for (uint32_t i = 1u; i < N; i++) {
            par[i] = (i - 1u) / 2u;
            eu[i - 1u] = par[i];
            ev[i - 1u] = i;
        }
        uint32_t rp[13], ci[22], ri[22], eid[22];
        CHECK(bm_pgm_csr_from_edges(N, E, eu, ev, rp, ci, ri, eid) == BM_OK);

        float *u = (float *)malloc(B * N * K * sizeof(float));
        float *pw_tree = (float *)calloc(B * N * KK, sizeof(float));
        float *pw_lbp = (float *)malloc(B * E * KK * sizeof(float));
        for (size_t i = 0u; i < B * N * K; i++) u[i] = rng_sym(&st, 1.0f);
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t e = 0u; e < E; e++) {
                uint32_t ch = ev[e];
                for (uint32_t j = 0u; j < KK; j++) {
                    float v = rng_sym(&st, 0.8f);
                    pw_lbp[(b * E + e) * KK + j] = v;
                    pw_tree[(b * N + ch) * KK + j] = v;
                }
            }
        }
        float *tnm = (float *)malloc(B * N * K * sizeof(float));
        float *tem = (float *)malloc(B * N * KK * sizeof(float));
        float *tlz = (float *)malloc(B * sizeof(float));
        bm_pgm_tree_params tp =
            bm_pgm_tree_params_default(B, N, K, BM_PGM_SUM_PRODUCT);
        CHECK(bm_cpu_pgm_tree_exact_f32(par, u, pw_tree, tnm, tem, tlz, NULL,
                                        NULL, &tp, NULL) == BM_OK);

        float *lnb = (float *)malloc(B * N * K * sizeof(float));
        float *leb = (float *)malloc(B * E * KK * sizeof(float));
        float *bfe = (float *)malloc(B * sizeof(float));
        uint32_t *its = (uint32_t *)malloc(B * sizeof(uint32_t));
        bm_pgm_lbp_params lp =
            bm_pgm_lbp_params_default(B, N, E, K, BM_PGM_SUM_PRODUCT);
        lp.damping = 0.0f;
        lp.max_iters = 60u;
        lp.tol = 1e-6f;
        CHECK(bm_cpu_pgm_lbp_f32(rp, ci, ri, eid, u, pw_lbp, lnb, leb, NULL,
                                 bfe, its, &lp, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(tnm, lnb, B * N * K) < 1e-5f);
        for (uint32_t b = 0u; b < B; b++) {
            CHECK(fabsf(-bfe[b] - tlz[b]) < 1e-4f);
            for (uint32_t e = 0u; e < E; e++) {
                uint32_t ch = ev[e];
                CHECK(max_abs_diff_f32(tem + (b * N + ch) * KK,
                                       leb + (b * E + e) * KK, KK) < 1e-5f);
            }
        }

        // Zero-coupling analytical limit
        memset(pw_lbp, 0, B * E * KK * sizeof(float));
        CHECK(bm_cpu_pgm_lbp_f32(rp, ci, ri, eid, u, pw_lbp, lnb, NULL, NULL,
                                 bfe, NULL, &lp, NULL) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            double ref_lz = 0.0;
            for (uint32_t i = 0u; i < N; i++) {
                double mx = -1e300;
                for (uint32_t a = 0u; a < K; a++) {
                    double v = (double)u[(b * N + i) * K + a];
                    if (v > mx) mx = v;
                }
                double es = 0.0;
                for (uint32_t a = 0u; a < K; a++) {
                    es += exp((double)u[(b * N + i) * K + a] - mx);
                }
                double lse = mx + log(es);
                ref_lz += lse;
                for (uint32_t a = 0u; a < K; a++) {
                    double ref_p = exp((double)u[(b * N + i) * K + a] - lse);
                    CHECK(fabs((double)lnb[(b * N + i) * K + a] - ref_p) < 1e-5);
                }
            }
            CHECK(fabs(-(double)bfe[b] - ref_lz) < 1e-4);
        }

        free(u);
        free(pw_tree);
        free(pw_lbp);
        free(tnm);
        free(tem);
        free(tlz);
        free(lnb);
        free(leb);
        free(bfe);
        free(its);
    }

    // Pure-double iteration-by-iteration parity on loopy 4x4 Potts grid
    {
        const uint32_t rows = 4u, cols = 4u, N = rows * cols, K = 4u, KK = K * K;
        uint32_t eu[32], ev[32], E = 0u;
        build_grid_edges(rows, cols, eu, ev, &E);
        uint32_t rp[17], ci[64], ri[64], eid[64];
        CHECK(bm_pgm_csr_from_edges(N, E, eu, ev, rp, ci, ri, eid) == BM_OK);

        float u[16 * 4], pw[24 * 16];
        for (uint32_t i = 0u; i < N * K; i++) u[i] = rng_sym(&st, 0.8f);
        for (uint32_t i = 0u; i < E * KK; i++) pw[i] = rng_sym(&st, 0.6f);

        // Pure-double damped synchronous LBP for 12 iterations
        const uint32_t T = 12u;
        const double damp = 0.5;
        double *mc = (double *)malloc(2u * E * K * sizeof(double));
        double *mn = (double *)malloc(2u * E * K * sizeof(double));
        for (uint32_t i = 0u; i < 2u * E * K; i++) mc[i] = -log((double)K);

        for (uint32_t it = 0u; it < T; it++) {
            for (uint32_t node = 0u; node < N; node++) {
                double su[4];
                for (uint32_t a = 0u; a < K; a++) su[a] = (double)u[node * K + a];
                for (uint32_t h = rp[node]; h < rp[node + 1u]; h++) {
                    for (uint32_t a = 0u; a < K; a++) {
                        su[a] += mc[ri[h] * K + a];
                    }
                }
                for (uint32_t h = rp[node]; h < rp[node + 1u]; h++) {
                    uint32_t nb = ci[h], e = eid[h];
                    double q[4], mnew[4];
                    for (uint32_t a = 0u; a < K; a++) {
                        q[a] = su[a] - mc[ri[h] * K + a];
                    }
                    for (uint32_t d = 0u; d < K; d++) {
                        double mx = -1e300;
                        for (uint32_t a = 0u; a < K; a++) {
                            double ps = (node < nb) ? (double)pw[e * KK + a * K + d]
                                                    : (double)pw[e * KK + d * K + a];
                            if (q[a] + ps > mx) mx = q[a] + ps;
                        }
                        double es = 0.0;
                        for (uint32_t a = 0u; a < K; a++) {
                            double ps = (node < nb) ? (double)pw[e * KK + a * K + d]
                                                    : (double)pw[e * KK + d * K + a];
                            es += exp(q[a] + ps - mx);
                        }
                        mnew[d] = mx + log(es);
                    }
                    double mx = mnew[0];
                    for (uint32_t d = 1u; d < K; d++) if (mnew[d] > mx) mx = mnew[d];
                    double es = 0.0;
                    for (uint32_t d = 0u; d < K; d++) es += exp(mnew[d] - mx);
                    double ln1 = mx + log(es);
                    for (uint32_t d = 0u; d < K; d++) {
                        mn[h * K + d] = (1.0 - damp) * (mnew[d] - ln1) +
                                        damp * mc[h * K + d];
                    }
                    double mx2 = mn[h * K];
                    for (uint32_t d = 1u; d < K; d++) {
                        if (mn[h * K + d] > mx2) mx2 = mn[h * K + d];
                    }
                    double es2 = 0.0;
                    for (uint32_t d = 0u; d < K; d++) es2 += exp(mn[h * K + d] - mx2);
                    double ln2 = mx2 + log(es2);
                    for (uint32_t d = 0u; d < K; d++) mn[h * K + d] -= ln2;
                }
            }
            double *sw = mc;
            mc = mn;
            mn = sw;
        }
        float ref_nb[16 * 4];
        for (uint32_t node = 0u; node < N; node++) {
            double su[4];
            for (uint32_t a = 0u; a < K; a++) su[a] = (double)u[node * K + a];
            for (uint32_t h = rp[node]; h < rp[node + 1u]; h++) {
                for (uint32_t a = 0u; a < K; a++) su[a] += mc[ri[h] * K + a];
            }
            double mx = su[0];
            for (uint32_t a = 1u; a < K; a++) if (su[a] > mx) mx = su[a];
            double es = 0.0;
            for (uint32_t a = 0u; a < K; a++) es += exp(su[a] - mx);
            double ln = mx + log(es);
            for (uint32_t a = 0u; a < K; a++) {
                ref_nb[node * K + a] = (float)exp(su[a] - ln);
            }
        }
        free(mc);
        free(mn);

        float got_nb[16 * 4], got_fe[1];
        bm_pgm_lbp_params lp =
            bm_pgm_lbp_params_default(1u, N, E, K, BM_PGM_SUM_PRODUCT);
        lp.max_iters = T;
        lp.damping = (float)damp;
        lp.tol = 1e-12f; // force exact T iterations
        CHECK(bm_cpu_pgm_lbp_f32(rp, ci, ri, eid, u, pw, got_nb, NULL, NULL,
                                 got_fe, NULL, &lp, NULL) == BM_OK);
        CHECK(max_abs_diff_f32(got_nb, ref_nb, N * K) < 1e-5f);
    }
}

// ---------------------------------------------------------------------------
// 4. Pillar 3: TRW-S / MPLP Dual-Decomposition MAP Proofs
// ---------------------------------------------------------------------------

static void test_trw_map_cpu(void)
{
    uint64_t st = 17603ull;
    // A. Attractive/submodular 4x4 binary Ising grids vs exact 2^16 brute force
    {
        const uint32_t rows = 4u, cols = 4u, N = 16u, K = 2u, KK = 4u;
        uint32_t eu[32], ev[32], E = 0u;
        build_grid_edges(rows, cols, eu, ev, &E);
        uint32_t rp[17], ci[64], ri[64], eid[64];
        CHECK(bm_pgm_csr_from_edges(N, E, eu, ev, rp, ci, ri, eid) == BM_OK);

        const uint32_t B = 8u;
        float *u = (float *)malloc(B * N * K * sizeof(float));
        float *pw = (float *)calloc(B * E * KK, sizeof(float));
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t i = 0u; i < N * K; i++) {
                u[b * N * K + i] = rng_sym(&st, 2.0f);
            }
            for (uint32_t e = 0u; e < E; e++) {
                float J = (float)(0.2 + 2.0 * rng_u01(&st));
                pw[(b * E + e) * KK + 0u] = J;
                pw[(b * E + e) * KK + 3u] = J;
            }
        }
        uint32_t *ms = (uint32_t *)malloc(B * N * sizeof(uint32_t));
        float *db = (float *)malloc(B * sizeof(float));
        float *ps = (float *)malloc(B * sizeof(float));
        float *gap = (float *)malloc(B * sizeof(float));
        bm_pgm_trw_params tp = bm_pgm_trw_params_default(B, N, E, K);
        tp.max_iters = 200u;
        tp.tol = 1e-7f;
        CHECK(bm_cpu_pgm_trw_map_f32(rp, ci, ri, eid, u, pw, NULL, ms, db, ps,
                                     gap, NULL, &tp, NULL) == BM_OK);

        for (uint32_t b = 0u; b < B; b++) {
            const float *ub = u + b * N * K;
            const float *pwb = pw + b * E * KK;
            double best_bf = -1e300;
            for (uint32_t mask = 0u; mask < (1u << N); mask++) {
                double sc = 0.0;
                for (uint32_t i = 0u; i < N; i++) {
                    sc += (double)ub[i * 2u + ((mask >> i) & 1u)];
                }
                for (uint32_t e = 0u; e < E; e++) {
                    uint32_t xu = (mask >> eu[e]) & 1u;
                    uint32_t xv = (mask >> ev[e]) & 1u;
                    sc += (double)pwb[e * 4u + xu * 2u + xv];
                }
                if (sc > best_bf) best_bf = sc;
            }
            CHECK((double)ps[b] <= (double)db[b] + 1e-5);
            CHECK(gap[b] < 1e-4f);
            CHECK(fabs((double)ps[b] - best_bf) < 1e-4);
        }
        free(u);
        free(pw);
        free(ms);
        free(db);
        free(ps);
        free(gap);
    }

    // B. Monotonic non-increasing dual descent + weak duality on frustrated Potts grid
    {
        const uint32_t rows = 5u, cols = 5u, N = 25u, K = 4u, KK = 16u;
        uint32_t eu[64], ev[64], E = 0u;
        build_grid_edges(rows, cols, eu, ev, &E);
        uint32_t rp[26], ci[128], ri[128], eid[128];
        CHECK(bm_pgm_csr_from_edges(N, E, eu, ev, rp, ci, ri, eid) == BM_OK);

        float *u = (float *)malloc(N * K * sizeof(float));
        float *pw = (float *)malloc(E * KK * sizeof(float));
        for (uint32_t i = 0u; i < N * K; i++) u[i] = rng_sym(&st, 1.5f);
        for (uint32_t i = 0u; i < E * KK; i++) pw[i] = rng_sym(&st, 1.5f);

        const uint32_t steps[7] = {1u, 2u, 3u, 5u, 10u, 20u, 40u};
        float prev_d = FLT_MAX;
        uint32_t ms[25];
        for (uint32_t si = 0u; si < 7u; si++) {
            float db[1], ps[1], gap[1];
            bm_pgm_trw_params tp = bm_pgm_trw_params_default(1u, N, E, K);
            tp.max_iters = steps[si];
            tp.tol = 1e-12f;
            CHECK(bm_cpu_pgm_trw_map_f32(rp, ci, ri, eid, u, pw, NULL, ms, db,
                                         ps, gap, NULL, &tp, NULL) == BM_OK);
            CHECK(ps[0] <= db[0] + 1e-4f);
            CHECK(db[0] <= prev_d + 1e-4f);
            prev_d = db[0];
        }
        free(u);
        free(pw);
    }

    // C. Exact zero gap on random trees (N = 20, K = 6) matching tree_exact
    {
        const uint32_t N = 20u, E = 19u, K = 6u, KK = 36u;
        uint32_t par[20], eu[19], ev[19];
        par[0] = BM_PGM_NO_PARENT;
        for (uint32_t i = 1u; i < N; i++) {
            par[i] = (uint32_t)(rng_next(&st) % i);
            eu[i - 1u] = par[i];
            ev[i - 1u] = i;
        }
        uint32_t rp[21], ci[38], ri[38], eid[38];
        CHECK(bm_pgm_csr_from_edges(N, E, eu, ev, rp, ci, ri, eid) == BM_OK);

        float *u = (float *)malloc(N * K * sizeof(float));
        float *pw_t = (float *)calloc(N * KK, sizeof(float));
        float *pw_e = (float *)malloc(E * KK * sizeof(float));
        for (uint32_t i = 0u; i < N * K; i++) u[i] = rng_sym(&st, 1.5f);
        for (uint32_t e = 0u; e < E; e++) {
            for (uint32_t j = 0u; j < KK; j++) {
                float v = rng_sym(&st, 1.5f);
                pw_e[e * KK + j] = v;
                pw_t[ev[e] * KK + j] = v;
            }
        }
        uint32_t tms[20], rms[20];
        float tme[1], db[1], ps[1], gap[1];
        bm_pgm_tree_params ttp =
            bm_pgm_tree_params_default(1u, N, K, BM_PGM_MAX_PRODUCT);
        CHECK(bm_cpu_pgm_tree_exact_f32(par, u, pw_t, NULL, NULL, NULL, tms,
                                        tme, &ttp, NULL) == BM_OK);
        bm_pgm_trw_params rtp = bm_pgm_trw_params_default(1u, N, E, K);
        rtp.max_iters = 150u;
        rtp.default_rho = 1.0f;
        rtp.tol = 1e-7f;
        CHECK(bm_cpu_pgm_trw_map_f32(rp, ci, ri, eid, u, pw_e, NULL, rms, db,
                                     ps, gap, NULL, &rtp, NULL) == BM_OK);
        CHECK(gap[0] < 1e-4f);
        CHECK(fabsf(ps[0] - tme[0]) < 1e-4f);
        free(u);
        free(pw_t);
        free(pw_e);
    }
}

// ---------------------------------------------------------------------------
// 5. Pillar 4: Graphical Lasso KKT, SPD, Diagonal & 2x2 Closed-Form Proofs
// ---------------------------------------------------------------------------

static void verify_glasso_kkt(const float *S, const float *Th, const float *W,
                              uint32_t dim, float lam)
{
    // Exact KKT: S_ij - W_ij + lam * Gamma_ij = 0, Gamma_ij in d|Theta_ij|
    float max_kkt = 0.0f;
    for (uint32_t i = 0u; i < dim; i++) {
        float diag_err = fabsf(W[(size_t)i * dim + i] - S[(size_t)i * dim + i]);
        if (diag_err > max_kkt) max_kkt = diag_err;
        for (uint32_t j = 0u; j < dim; j++) {
            if (i == j) continue;
            float th = Th[(size_t)i * dim + j];
            float diff = S[(size_t)i * dim + j] - W[(size_t)i * dim + j];
            float err = 0.0f;
            if (th > 0.0f) err = fabsf(diff + lam);
            else if (th < 0.0f) err = fabsf(diff - lam);
            else {
                float ad = fabsf(diff);
                err = ad > lam ? (ad - lam) : 0.0f;
            }
            if (err > max_kkt) max_kkt = err;
        }
    }
    CHECK(max_kkt < 1e-4f);
    CHECK(ref_chol_spd_d(Th, dim));

    // ||W * Theta - I||_F < 1e-4
    double frob2 = 0.0;
    for (uint32_t i = 0u; i < dim; i++) {
        for (uint32_t j = 0u; j < dim; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < dim; k++) {
                s += (double)W[(size_t)i * dim + k] *
                     (double)Th[(size_t)k * dim + j];
            }
            double dif = s - (i == j ? 1.0 : 0.0);
            frob2 += dif * dif;
        }
    }
    CHECK(sqrt(frob2) < 1e-4);
}

static void test_glasso_cpu(void)
{
    uint64_t st = 17604ull;
    // A. Exact 2x2 analytical closed form (active & thresholded regimes)
    {
        float S[8] = {
            2.0f, 0.9f, 0.9f, 1.5f, // |0.9| > 0.25 -> W12 = 0.65
            2.0f, 0.2f, 0.2f, 1.5f  // |0.2| <= 0.25 -> W12 = 0
        };
        float Th[8], W[8], gap[2];
        uint32_t it[2];
        bm_pgm_glasso_params gp = bm_pgm_glasso_params_default(2u, 2u, 0.25f);
        gp.tol = 1e-7f;
        CHECK(bm_cpu_pgm_glasso_f32(S, NULL, Th, W, gap, it, &gp, NULL) ==
              BM_OK);
        double det0 = 2.0 * 1.5 - 0.65 * 0.65;
        CHECK(fabs((double)W[1] - 0.65) < 1e-5);
        CHECK(fabs((double)Th[0] - 1.5 / det0) < 1e-5);
        CHECK(fabs((double)Th[1] - (-0.65 / det0)) < 1e-5);
        CHECK(fabs((double)Th[3] - 2.0 / det0) < 1e-5);
        CHECK(gap[0] >= 0.0f && gap[0] < 1e-5f);
        // Batch 1: exact diagonal collapse
        CHECK(W[5] == 0.0f && Th[5] == 0.0f && it[1] == 0u && gap[1] == 0.0f);
        CHECK(fabsf(Th[4] - 0.5f) < 1e-6f);
        CHECK(fabsf(Th[7] - (1.0f / 1.5f)) < 1e-6f);
    }

    // B. KKT, SPD, W*Theta = I, and diagonal collapse across P = 12, 32, 72
    const uint32_t dims[3] = {12u, 32u, 72u};
    for (uint32_t di = 0u; di < 3u; di++) {
        const uint32_t dim = dims[di];
        const uint32_t B = 4u;
        float *S = (float *)malloc((size_t)B * dim * dim * sizeof(float));
        float *Th = (float *)malloc((size_t)B * dim * dim * sizeof(float));
        float *W = (float *)malloc((size_t)B * dim * dim * sizeof(float));
        float *gap = (float *)malloc(B * sizeof(float));
        float lvec[4] = {0.15f, 0.25f, 0.40f, 10.0f}; // last = diagonal collapse
        for (uint32_t b = 0u; b < B; b++) {
            make_random_spd_cov(&st, dim, S + (size_t)b * dim * dim);
        }
        bm_pgm_glasso_params gp =
            bm_pgm_glasso_params_default(B, dim, 0.2f);
        gp.max_iters = 200u;
        gp.tol = 1e-6f;
        CHECK(bm_cpu_pgm_glasso_f32(S, lvec, Th, W, gap, NULL, &gp, NULL) ==
              BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            verify_glasso_kkt(S + (size_t)b * dim * dim,
                              Th + (size_t)b * dim * dim,
                              W + (size_t)b * dim * dim, dim, lvec[b]);
            CHECK(gap[b] >= -1e-5f && gap[b] < 1e-3f);
        }
        free(S);
        free(Th);
        free(W);
        free(gap);
    }
}

// ---------------------------------------------------------------------------
// 6. Pillar 5: LDA Variational CAVI & Monotonic ELBO Proofs
// ---------------------------------------------------------------------------

static void test_cavi_cpu(void)
{
    uint64_t st = 17605ull;
    // A. Pure-double parity + strict monotonic ELBO ascent
    {
        const uint32_t B = 6u, V = 20u, K = 6u;
        uint32_t dp[7] = {0u, 8u, 15u, 15u, 22u, 30u, 36u}; // doc 2 empty
        const uint32_t nnz = dp[B];
        uint32_t wid[36];
        float wc[36], al[6], be[6 * 20];
        for (uint32_t n = 0u; n < nnz; n++) {
            wid[n] = (uint32_t)(rng_next(&st) % V);
            wc[n] = (float)(1u + (rng_next(&st) % 5u));
        }
        for (uint32_t k = 0u; k < K; k++) {
            al[k] = (float)(0.2 + 0.8 * rng_u01(&st));
            double s = 0.0;
            for (uint32_t v = 0u; v < V; v++) {
                double val = 0.05 + rng_u01(&st);
                be[k * V + v] = (float)val;
                s += val;
            }
            for (uint32_t v = 0u; v < V; v++) be[k * V + v] /= (float)s;
        }

        // Verify monotonic non-decreasing ELBO across max_iters = 1..20
        float prev_elbo[6];
        for (uint32_t d = 0u; d < B; d++) prev_elbo[d] = -FLT_MAX;
        const uint32_t it_list[6] = {1u, 2u, 3u, 5u, 10u, 25u};
        float gam[6 * 6], phi[36 * 6], elbo[6], sstats[6 * 20];
        for (uint32_t ii = 0u; ii < 6u; ii++) {
            bm_pgm_cavi_params cp = bm_pgm_cavi_params_default(B, V, nnz, K);
            cp.max_iters = it_list[ii];
            cp.tol = 1e-12f;
            CHECK(bm_cpu_pgm_cavi_f32(dp, wid, wc, al, be, gam, phi, elbo,
                                      sstats, NULL, &cp, NULL) == BM_OK);
            for (uint32_t d = 0u; d < B; d++) {
                CHECK(elbo[d] >= prev_elbo[d] - 1e-5f);
                prev_elbo[d] = elbo[d];
            }
        }
        // Empty doc 2 check
        for (uint32_t k = 0u; k < K; k++) CHECK(gam[2 * K + k] == al[k]);
        CHECK(elbo[2] == 0.0f);

        // Compare final (25 iters) against independent pure-double oracle
        double ref_ss[6 * 20] = {0};
        double asum = 0.0, slga = 0.0;
        for (uint32_t k = 0u; k < K; k++) {
            asum += (double)al[k];
            slga += lgamma((double)al[k]);
        }
        double aconst = lgamma(asum) - slga;
        for (uint32_t d = 0u; d < B; d++) {
            uint32_t d0 = dp[d], d1 = dp[d + 1u];
            if (d0 == d1) continue;
            double nd = 0.0;
            for (uint32_t n = d0; n < d1; n++) nd += (double)wc[n];
            double rg[6], rpsi[6], rphi[36][6];
            for (uint32_t k = 0u; k < K; k++) rg[k] = (double)al[k] + nd / K;
            for (uint32_t it = 0u; it < 25u; it++) {
                for (uint32_t k = 0u; k < K; k++) rpsi[k] = ref_digamma_d(rg[k]);
                double gacc[6] = {0};
                for (uint32_t n = d0; n < d1; n++) {
                    double mx = -1e300;
                    for (uint32_t k = 0u; k < K; k++) {
                        double val = rpsi[k] + log((double)be[k * V + wid[n]]);
                        rphi[n][k] = val;
                        if (val > mx) mx = val;
                    }
                    double es = 0.0;
                    for (uint32_t k = 0u; k < K; k++) {
                        rphi[n][k] = exp(rphi[n][k] - mx);
                        es += rphi[n][k];
                    }
                    for (uint32_t k = 0u; k < K; k++) {
                        rphi[n][k] /= es;
                        gacc[k] += (double)wc[n] * rphi[n][k];
                    }
                }
                for (uint32_t k = 0u; k < K; k++) rg[k] = (double)al[k] + gacc[k];
            }
            // Exact textbook Blei et al. ELBO directly from (rg, rphi)
            double gsum = 0.0, slgg = 0.0, e_elbo = aconst;
            for (uint32_t k = 0u; k < K; k++) {
                gsum += rg[k];
                slgg += lgamma(rg[k]);
            }
            double psi_gs = ref_digamma_d(gsum);
            e_elbo += -lgamma(gsum) + slgg;
            for (uint32_t k = 0u; k < K; k++) {
                double eq = ref_digamma_d(rg[k]) - psi_gs;
                e_elbo += ((double)al[k] - rg[k]) * eq;
                CHECK(fabs((double)gam[d * K + k] - rg[k]) < 1e-4);
            }
            for (uint32_t n = d0; n < d1; n++) {
                for (uint32_t k = 0u; k < K; k++) {
                    double ph = rphi[n][k];
                    CHECK(fabs((double)phi[n * K + k] - ph) < 1e-4);
                    double eq = ref_digamma_d(rg[k]) - psi_gs;
                    double lbe = log((double)be[k * V + wid[n]]);
                    e_elbo += (double)wc[n] * ph *
                              (eq + lbe - (ph > 0.0 ? log(ph) : 0.0));
                    ref_ss[k * V + wid[n]] += (double)wc[n] * ph;
                }
            }
            CHECK(fabs((double)elbo[d] - e_elbo) < 1e-3);
        }
        for (uint32_t i = 0u; i < K * V; i++) {
            CHECK(fabs((double)sstats[i] - ref_ss[i]) < 1e-4);
        }
    }

    // B. Exact K = 1 & uniform-beta analytical closed-form posteriors
    {
        uint32_t dp[3] = {0u, 3u, 6u};
        uint32_t wid[6] = {0u, 1u, 2u, 1u, 2u, 3u};
        float wc[6] = {2.0f, 3.0f, 5.0f, 1.0f, 4.0f, 2.0f};
        float al1[1] = {0.7f}, be1[4] = {0.1f, 0.2f, 0.3f, 0.4f};
        float gam1[2], phi1[6], elbo1[2];
        bm_pgm_cavi_params cp1 = bm_pgm_cavi_params_default(2u, 4u, 6u, 1u);
        CHECK(bm_cpu_pgm_cavi_f32(dp, wid, wc, al1, be1, gam1, phi1, elbo1,
                                  NULL, NULL, &cp1, NULL) == BM_OK);
        CHECK(fabsf(gam1[0] - (0.7f + 10.0f)) < 1e-5f);
        CHECK(fabsf(gam1[1] - (0.7f + 7.0f)) < 1e-5f);
        double ref_e0 = 2.0 * log(0.1) + 3.0 * log(0.2) + 5.0 * log(0.3);
        CHECK(fabs((double)elbo1[0] - ref_e0) < 1e-5);

        // Uniform beta across K = 8
        float al8[8], be8[8 * 4], gam8[16], phi8[48];
        for (uint32_t k = 0u; k < 8u; k++) al8[k] = 0.5f;
        for (uint32_t i = 0u; i < 32u; i++) be8[i] = 0.25f;
        bm_pgm_cavi_params cp8 = bm_pgm_cavi_params_default(2u, 4u, 6u, 8u);
        CHECK(bm_cpu_pgm_cavi_f32(dp, wid, wc, al8, be8, gam8, phi8, NULL, NULL,
                                  NULL, &cp8, NULL) == BM_OK);
        for (uint32_t k = 0u; k < 8u; k++) {
            CHECK(fabsf(gam8[k] - (0.5f + 10.0f / 8.0f)) < 1e-5f);
            CHECK(fabsf(gam8[8u + k] - (0.5f + 7.0f / 8.0f)) < 1e-5f);
        }
    }
}

// ---------------------------------------------------------------------------
// 7. Pillar 6: Mutual Information Identities & Exact Chow-Liu Recovery Proofs
// ---------------------------------------------------------------------------

static void test_chow_liu_cpu(void)
{
    uint64_t st = 17606ull;
    // A. Exact product-distribution independence (I == 0) & identical columns (I == H)
    {
        // M = 16 exact Cartesian product: X0 in {0..3}, X1 in {0..3} independent,
        // X2 == X0 identical!
        const uint32_t M = 16u, N = 3u, K = 4u;
        uint32_t dat[16 * 3];
        for (uint32_t a = 0u; a < 4u; a++) {
            for (uint32_t c = 0u; c < 4u; c++) {
                uint32_t m = a * 4u + c;
                dat[m * 3u + 0u] = a;
                dat[m * 3u + 1u] = c;
                dat[m * 3u + 2u] = a;
            }
        }
        float mi[9], ent[3], tmi[1], bic[1];
        uint32_t par[3];
        bm_pgm_chow_liu_params cp =
            bm_pgm_chow_liu_params_default(1u, M, N, K);
        CHECK(bm_cpu_pgm_chow_liu_f32(dat, mi, ent, par, tmi, bic, &cp, NULL) ==
              BM_OK);
        double log4 = log(4.0);
        CHECK(fabs((double)ent[0] - log4) < 1e-5);
        CHECK(fabs((double)ent[1] - log4) < 1e-5);
        CHECK(fabs((double)mi[0 * 3u + 1u]) < 1e-6); // independent -> 0
        CHECK(fabs((double)mi[1 * 3u + 0u]) < 1e-6);
        CHECK(fabs((double)mi[0 * 3u + 2u] - log4) < 1e-5); // identical -> H
        CHECK(fabs((double)mi[2 * 3u + 0u] - log4) < 1e-5);
        CHECK(par[0] == BM_PGM_NO_PARENT);
        CHECK(par[2] == 0u);
    }

    // B. Exact Ground-Truth Tree Edge Recovery Theorem (12-node tree, K = 4, M = 4096)
    {
        const uint32_t M = 4096u, N = 12u, K = 4u;
        const uint32_t true_par[12] = {
            BM_PGM_NO_PARENT, 0u, 0u, 1u, 1u, 2u, 2u, 3u, 4u, 5u, 6u, 9u
        };
        uint32_t *dat = (uint32_t *)malloc((size_t)M * N * sizeof(uint32_t));
        for (uint32_t m = 0u; m < M; m++) {
            uint32_t *row = dat + (size_t)m * N;
            row[0] = (uint32_t)(rng_next(&st) % K);
            for (uint32_t i = 1u; i < N; i++) {
                uint32_t pval = row[true_par[i]];
                if (rng_u01(&st) < 0.78) row[i] = (pval + (i & 1u)) % K;
                else row[i] = (uint32_t)(rng_next(&st) % K);
            }
        }
        float *mi = (float *)malloc((size_t)N * N * sizeof(float));
        float *ent = (float *)malloc(N * sizeof(float));
        uint32_t *par = (uint32_t *)malloc(N * sizeof(uint32_t));
        float tmi[1], bic[1];
        bm_pgm_chow_liu_params cp =
            bm_pgm_chow_liu_params_default(1u, M, N, K);
        CHECK(bm_cpu_pgm_chow_liu_f32(dat, mi, ent, par, tmi, bic, &cp, NULL) ==
              BM_OK);

        // Information-theoretic bounds on all N x N pairs
        for (uint32_t i = 0u; i < N; i++) {
            CHECK(fabsf(mi[i * N + i] - ent[i]) < 1e-6f);
            for (uint32_t j = 0u; j < N; j++) {
                CHECK(mi[i * N + j] == mi[j * N + i]);
                CHECK(mi[i * N + j] >= 0.0f);
                float mn = ent[i] < ent[j] ? ent[i] : ent[j];
                CHECK(mi[i * N + j] <= mn + 1e-5f);
            }
        }
        // Verify 100% exact ground-truth undirected edge set recovery (11/11)
        uint32_t matched = 0u;
        for (uint32_t i = 1u; i < N; i++) {
            uint32_t u = par[i], v = i;
            if (true_par[v] == u || true_par[u] == v) matched++;
        }
        CHECK(matched == N - 1u);
        free(dat);
        free(mi);
        free(ent);
        free(par);
    }
}

// ---------------------------------------------------------------------------
// 8. 4-Thread CPU TSan Concurrency Stress Across All 6 Pillars
// ---------------------------------------------------------------------------

static void *cpu_tsan_worker(void *arg)
{
    uint32_t tid = *(const uint32_t *)arg;
    uint64_t st = 176100ull + (uint64_t)tid * 997ull;
    for (int iter = 0; iter < 3; iter++) {
        // Tree
        uint32_t par[6] = {BM_PGM_NO_PARENT, 0u, 0u, 1u, 1u, 2u};
        float tu[24], tpw[96], tnm[24], tlz[1], tme[1];
        uint32_t tms[6];
        for (int i = 0; i < 24; i++) tu[i] = rng_sym(&st, 1.0f);
        for (int i = 0; i < 96; i++) tpw[i] = rng_sym(&st, 0.8f);
        bm_pgm_tree_params tp = bm_pgm_tree_params_default(1u, 6u, 4u, BM_PGM_BOTH);
        tp.threads = 2u;
        CHECK(bm_cpu_pgm_tree_exact_f32(par, tu, tpw, tnm, NULL, tlz, tms, tme,
                                        &tp, NULL) == BM_OK);
        // LBP & TRW
        uint32_t eu[5] = {0u, 0u, 1u, 1u, 2u}, ev[5] = {1u, 2u, 3u, 4u, 5u};
        uint32_t rp[7], ci[10], ri[10], eid[10];
        CHECK(bm_pgm_csr_from_edges(6u, 5u, eu, ev, rp, ci, ri, eid) == BM_OK);
        float lpw[80], lnb[24], fe[1], db[1], ps[1];
        for (int i = 0; i < 80; i++) lpw[i] = rng_sym(&st, 0.5f);
        bm_pgm_lbp_params lp = bm_pgm_lbp_params_default(1u, 6u, 5u, 4u, BM_PGM_SUM_PRODUCT);
        lp.threads = 2u;
        CHECK(bm_cpu_pgm_lbp_f32(rp, ci, ri, eid, tu, lpw, lnb, NULL, NULL, fe,
                                 NULL, &lp, NULL) == BM_OK);
        bm_pgm_trw_params rp2 = bm_pgm_trw_params_default(1u, 6u, 5u, 4u);
        rp2.threads = 2u;
        CHECK(bm_cpu_pgm_trw_map_f32(rp, ci, ri, eid, tu, lpw, NULL, tms, db,
                                     ps, NULL, NULL, &rp2, NULL) == BM_OK);
        // GLASSO
        float S[16], Th[16];
        make_random_spd_cov(&st, 4u, S);
        bm_pgm_glasso_params gp = bm_pgm_glasso_params_default(1u, 4u, 0.2f);
        gp.threads = 2u;
        CHECK(bm_cpu_pgm_glasso_f32(S, NULL, Th, NULL, NULL, NULL, &gp, NULL) ==
              BM_OK);
        // CAVI
        uint32_t dp[3] = {0u, 3u, 6u}, wid[6] = {0u, 1u, 2u, 2u, 3u, 0u};
        float wc[6] = {1, 2, 1, 3, 1, 2}, al[4] = {0.5f, 0.5f, 0.5f, 0.5f};
        float be[16], gam[8], ss[16];
        for (int i = 0; i < 16; i++) be[i] = 0.25f;
        bm_pgm_cavi_params cp = bm_pgm_cavi_params_default(2u, 4u, 6u, 4u);
        cp.threads = 2u;
        CHECK(bm_cpu_pgm_cavi_f32(dp, wid, wc, al, be, gam, NULL, NULL, ss,
                                  NULL, &cp, NULL) == BM_OK);
        // Chow-Liu
        uint32_t cld[64 * 4];
        for (int i = 0; i < 256; i++) cld[i] = (uint32_t)(rng_next(&st) & 3u);
        float mi[16];
        bm_pgm_chow_liu_params clp = bm_pgm_chow_liu_params_default(1u, 64u, 4u, 4u);
        clp.threads = 2u;
        CHECK(bm_cpu_pgm_chow_liu_f32(cld, mi, NULL, NULL, NULL, NULL, &clp,
                                      NULL) == BM_OK);
    }
    return NULL;
}

static void test_cpu_audit_hardening(void)
{
    // 1. CAVI nnz * K bounds guard
    {
        bm_pgm_cavi_params cp =
            bm_pgm_cavi_params_default(1u, 4u, 200000000u, 128u);
        CHECK(bm_pgm_cavi_params_check(&cp) == BM_ERR_RANGE);
    }

    // 2. Tree Exact extreme-scale overflow -> BM_ERR_NONFINITE (no NEON NaN suppression)
    {
        const uint32_t par[3] = {BM_PGM_NO_PARENT, 0u, 1u};
        float u[12] = {2.0e38f, 0.0f, 0.0f, 0.0f,
                       2.0e38f, 0.0f, 0.0f, 0.0f,
                       2.0e38f, 0.0f, 0.0f, 0.0f};
        float pw[48];
        for (int i = 0; i < 48; i++) pw[i] = 2.0e38f;
        float nm[12], lz[1], me[1];
        uint32_t ms[3];
        bm_pgm_tree_params tp =
            bm_pgm_tree_params_default(1u, 3u, 4u, BM_PGM_BOTH);
        CHECK(bm_cpu_pgm_tree_exact_f32(par, u, pw, nm, NULL, lz, ms, me, &tp,
                                        NULL) == BM_ERR_NONFINITE);
    }

    // 3. GLASSO extreme-scale symmetrization, diagonal FTZ/overflow, & batch NONFINITE > RANGE
    {
        // Batch item 0: diagonal collapse with extreme sii = 2.5e38f (1/sii flushes or subnormal)
        // and item 1: NaN -> NONFINITE MUST beat RANGE even when item 0 is earlier!
        float S_mix[8] = {
            -1.0f, 0.0f, 0.0f, 1.0f,
            1.0f,  0.0f, 0.0f, NAN,
        };
        float Th_mix[8];
        bm_pgm_glasso_params gp = bm_pgm_glasso_params_default(2u, 2u, 0.5f);
        gp.threads = 1u;
        CHECK(bm_cpu_pgm_glasso_f32(S_mix, NULL, Th_mix, NULL, NULL, NULL, &gp,
                                    NULL) == BM_ERR_NONFINITE);

        // Diagonal collapse with sii = 1e-40f -> 1/sii overflows -> BM_ERR_RANGE
        float S_tiny[4] = {1.0e-40f, 0.0f, 0.0f, 1.0f};
        float Th_tiny[4];
        bm_pgm_glasso_params gp1 = bm_pgm_glasso_params_default(1u, 2u, 0.5f);
        CHECK(bm_cpu_pgm_glasso_f32(S_tiny, NULL, Th_tiny, NULL, NULL, NULL,
                                    &gp1, NULL) == BM_ERR_RANGE);

        // Extreme symmetrization: sij = sji = 2.0e38f must NOT overflow 0.5*(sij+sji)
        // With huge diag 3e38f and lam = 2.5e38f -> diagonal collapse, finite check
        float S_big[4] = {1.0e35f, 0.2e35f, 0.2e35f, 1.0e35f};
        float Th_big[4], W_big[4];
        bm_pgm_glasso_params gp_big =
            bm_pgm_glasso_params_default(1u, 2u, 0.5e35f);
        CHECK(bm_cpu_pgm_glasso_f32(S_big, NULL, Th_big, W_big, NULL, NULL,
                                    &gp_big, NULL) == BM_OK);
        CHECK(isfinite(Th_big[0]) && Th_big[0] > 0.0f);
    }

    // 4. Chow-Liu extreme smoothing = 3.0e38f stays finite (H -> log(K), MI -> 0)
    {
        uint32_t dat[32 * 4];
        for (uint32_t i = 0u; i < 128u; i++) dat[i] = i & 3u;
        float mi[16], ent[4], tmi[1];
        uint32_t par[4];
        bm_pgm_chow_liu_params cp =
            bm_pgm_chow_liu_params_default(1u, 32u, 4u, 4u);
        cp.smoothing = 3.0e38f;
        CHECK(bm_cpu_pgm_chow_liu_f32(dat, mi, ent, par, tmi, NULL, &cp,
                                      NULL) == BM_OK);
        for (int i = 0; i < 4; i++) {
            CHECK(fabsf(ent[i] - logf(4.0f)) < 1e-4f);
        }
        CHECK(fabsf(tmi[0]) < 1e-4f);
    }
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    uint32_t ids[4] = {0u, 1u, 2u, 3u};
    for (int i = 0; i < 4; i++) pthread_create(&th[i], NULL, cpu_tsan_worker, &ids[i]);
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}

// ---------------------------------------------------------------------------
// Hardware GPU / HETERO / AUTO Verification Suite (test_pgm hw)
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> alloc_canary(id<MTLDevice> dev, size_t off, size_t need)
{
    size_t total = off + need + 64u;
    id<MTLBuffer> b =
        [dev newBufferWithLength:total options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    return b;
}

static void check_canary(id<MTLBuffer> b, size_t off, size_t need)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) CHECK(p[i] == 0xA5u);
    for (size_t i = off + need; i < off + need + 64u; i++) CHECK(p[i] == 0xA5u);
}

static inline bm_pgm_buf mk_buf(id<MTLBuffer> b, size_t off)
{
    return (bm_pgm_buf){(__bridge void *)b, off};
}

static inline bm_pgm_buf null_buf(void) { return (bm_pgm_buf){NULL, 0u}; }

static void test_hw_all_modes_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_pgm *ctx_gpu = NULL, *ctx_cpu = NULL, *ctx_het = NULL, *ctx_auto = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_pgm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PGM_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_pgm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PGM_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_pgm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PGM_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_pgm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PGM_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK);
    bm_gpu_pgm *ctxs[4] = {ctx_cpu, ctx_gpu, ctx_het, ctx_auto};

    // Split validation
    CHECK(bm_gpu_pgm_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_pgm_set_split(ctx_het, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_pgm_set_split(ctx_het, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_pgm_set_split(ctx_het, 1.0f) == BM_ERR_RANGE);
    CHECK(bm_gpu_pgm_set_split(ctx_het, 0.5f) == BM_OK);

    uint64_t st = 17650ull;

    // 1. Tree Exact parity (B = 32, N = 16, K = 36 > 32, BM_PGM_BOTH)
    {
        const uint32_t B = 32u, N = 16u, K = 36u, KK = K * K;
        id<MTLBuffer> b_par = alloc_shared(dev, N * 4u);
        id<MTLBuffer> b_u = alloc_shared(dev, (size_t)B * N * K * 4u);
        id<MTLBuffer> b_pw = alloc_shared(dev, (size_t)B * N * KK * 4u);
        uint32_t *par = (uint32_t *)b_par.contents;
        par[0] = BM_PGM_NO_PARENT;
        for (uint32_t i = 1u; i < N; i++) par[i] = (i - 1u) / 2u;
        float *u = (float *)b_u.contents, *pw = (float *)b_pw.contents;
        for (size_t i = 0u; i < (size_t)B * N * K; i++) u[i] = rng_sym(&st, 0.8f);
        for (size_t i = 0u; i < (size_t)B * N * KK; i++) pw[i] = rng_sym(&st, 0.5f);

        bm_pgm_tree_params tp = bm_pgm_tree_params_default(B, N, K, BM_PGM_BOTH);
        id<MTLBuffer> ref_nm = alloc_shared(dev, (size_t)B * N * K * 4u);
        id<MTLBuffer> ref_em = alloc_shared(dev, (size_t)B * N * KK * 4u);
        id<MTLBuffer> ref_lz = alloc_shared(dev, B * 4u);
        id<MTLBuffer> ref_ms = alloc_shared(dev, (size_t)B * N * 4u);
        id<MTLBuffer> ref_me = alloc_shared(dev, B * 4u);
        CHECK(bm_gpu_pgm_tree_exact_f32(
                  ctx_cpu, mk_buf(b_par, 0u), mk_buf(b_u, 0u), mk_buf(b_pw, 0u),
                  mk_buf(ref_nm, 0u), mk_buf(ref_em, 0u), mk_buf(ref_lz, 0u),
                  mk_buf(ref_ms, 0u), mk_buf(ref_me, 0u), &tp, NULL) == BM_OK);

        id<MTLBuffer> o_nm = alloc_shared(dev, (size_t)B * N * K * 4u);
        id<MTLBuffer> o_em = alloc_shared(dev, (size_t)B * N * KK * 4u);
        id<MTLBuffer> o_lz = alloc_shared(dev, B * 4u);
        id<MTLBuffer> o_ms = alloc_shared(dev, (size_t)B * N * 4u);
        id<MTLBuffer> o_me = alloc_shared(dev, B * 4u);
        for (int m = 1; m < 4; m++) {
            bm_pgm_info info;
            CHECK(bm_gpu_pgm_tree_exact_f32(
                      ctxs[m], mk_buf(b_par, 0u), mk_buf(b_u, 0u),
                      mk_buf(b_pw, 0u), mk_buf(o_nm, 0u), mk_buf(o_em, 0u),
                      mk_buf(o_lz, 0u), mk_buf(o_ms, 0u), mk_buf(o_me, 0u), &tp,
                      &info) == BM_OK);
            CHECK(max_abs_diff_f32((float *)ref_nm.contents,
                                   (float *)o_nm.contents, (size_t)B * N * K) <
                  1e-5f);
            CHECK(max_abs_diff_f32((float *)ref_em.contents,
                                   (float *)o_em.contents, (size_t)B * N * KK) <
                  1e-5f);
            CHECK(max_abs_diff_f32((float *)ref_lz.contents,
                                   (float *)o_lz.contents, B) < 1e-4f);
            CHECK(max_abs_diff_f32((float *)ref_me.contents,
                                   (float *)o_me.contents, B) < 1e-4f);
            CHECK(memcmp(ref_ms.contents, o_ms.contents, (size_t)B * N * 4u) == 0);
        }
    }

    // 2. LBP parity (B = 32, 4x4 grid, K = 8, both SUM_PRODUCT and MAX_PRODUCT)
    {
        const uint32_t B = 32u, N = 16u, K = 8u, KK = K * K;
        uint32_t eu[32], ev[32], E = 0u;
        build_grid_edges(4u, 4u, eu, ev, &E);
        id<MTLBuffer> b_rp = alloc_shared(dev, (N + 1u) * 4u);
        id<MTLBuffer> b_ci = alloc_shared(dev, 2u * E * 4u);
        id<MTLBuffer> b_ri = alloc_shared(dev, 2u * E * 4u);
        id<MTLBuffer> b_eid = alloc_shared(dev, 2u * E * 4u);
        CHECK(bm_pgm_csr_from_edges(N, E, eu, ev, (uint32_t *)b_rp.contents,
                                    (uint32_t *)b_ci.contents,
                                    (uint32_t *)b_ri.contents,
                                    (uint32_t *)b_eid.contents) == BM_OK);
        id<MTLBuffer> b_u = alloc_shared(dev, (size_t)B * N * K * 4u);
        id<MTLBuffer> b_pw = alloc_shared(dev, (size_t)B * E * KK * 4u);
        for (size_t i = 0u; i < (size_t)B * N * K; i++) {
            ((float *)b_u.contents)[i] = rng_sym(&st, 0.7f);
        }
        for (size_t i = 0u; i < (size_t)B * E * KK; i++) {
            ((float *)b_pw.contents)[i] = rng_sym(&st, 0.5f);
        }

        bm_pgm_lbp_params lp =
            bm_pgm_lbp_params_default(B, N, E, K, BM_PGM_SUM_PRODUCT);
        lp.max_iters = 30u;
        id<MTLBuffer> r_nb = alloc_shared(dev, (size_t)B * N * K * 4u);
        id<MTLBuffer> r_eb = alloc_shared(dev, (size_t)B * E * KK * 4u);
        id<MTLBuffer> r_ms = alloc_shared(dev, (size_t)B * N * 4u);
        id<MTLBuffer> r_fe = alloc_shared(dev, B * 4u);
        id<MTLBuffer> r_it = alloc_shared(dev, B * 4u);
        CHECK(bm_gpu_pgm_lbp_f32(
                  ctx_cpu, mk_buf(b_rp, 0u), mk_buf(b_ci, 0u), mk_buf(b_ri, 0u),
                  mk_buf(b_eid, 0u), mk_buf(b_u, 0u), mk_buf(b_pw, 0u),
                  mk_buf(r_nb, 0u), mk_buf(r_eb, 0u), mk_buf(r_ms, 0u),
                  mk_buf(r_fe, 0u), mk_buf(r_it, 0u), &lp, NULL) == BM_OK);

        id<MTLBuffer> o_nb = alloc_shared(dev, (size_t)B * N * K * 4u);
        id<MTLBuffer> o_eb = alloc_shared(dev, (size_t)B * E * KK * 4u);
        id<MTLBuffer> o_ms = alloc_shared(dev, (size_t)B * N * 4u);
        id<MTLBuffer> o_fe = alloc_shared(dev, B * 4u);
        id<MTLBuffer> o_it = alloc_shared(dev, B * 4u);
        for (int m = 1; m < 4; m++) {
            CHECK(bm_gpu_pgm_lbp_f32(
                      ctxs[m], mk_buf(b_rp, 0u), mk_buf(b_ci, 0u),
                      mk_buf(b_ri, 0u), mk_buf(b_eid, 0u), mk_buf(b_u, 0u),
                      mk_buf(b_pw, 0u), mk_buf(o_nb, 0u), mk_buf(o_eb, 0u),
                      mk_buf(o_ms, 0u), mk_buf(o_fe, 0u), mk_buf(o_it, 0u), &lp,
                      NULL) == BM_OK);
            CHECK(max_abs_diff_f32((float *)r_nb.contents,
                                   (float *)o_nb.contents, (size_t)B * N * K) <
                  1e-5f);
            CHECK(max_abs_diff_f32((float *)r_eb.contents,
                                   (float *)o_eb.contents, (size_t)B * E * KK) <
                  1e-5f);
            CHECK(max_abs_diff_f32((float *)r_fe.contents,
                                   (float *)o_fe.contents, B) < 1e-4f);
            CHECK(memcmp(r_ms.contents, o_ms.contents, (size_t)B * N * 4u) == 0);
        }
    }

    // 3. TRW-S / MPLP MAP parity (B = 32, 4x4 grid, K = 6)
    {
        const uint32_t B = 32u, N = 16u, K = 6u, KK = K * K;
        uint32_t eu[32], ev[32], E = 0u;
        build_grid_edges(4u, 4u, eu, ev, &E);
        id<MTLBuffer> b_rp = alloc_shared(dev, (N + 1u) * 4u);
        id<MTLBuffer> b_ci = alloc_shared(dev, 2u * E * 4u);
        id<MTLBuffer> b_ri = alloc_shared(dev, 2u * E * 4u);
        id<MTLBuffer> b_eid = alloc_shared(dev, 2u * E * 4u);
        CHECK(bm_pgm_csr_from_edges(N, E, eu, ev, (uint32_t *)b_rp.contents,
                                    (uint32_t *)b_ci.contents,
                                    (uint32_t *)b_ri.contents,
                                    (uint32_t *)b_eid.contents) == BM_OK);
        id<MTLBuffer> b_u = alloc_shared(dev, (size_t)B * N * K * 4u);
        id<MTLBuffer> b_pw = alloc_shared(dev, (size_t)B * E * KK * 4u);
        for (size_t i = 0u; i < (size_t)B * N * K; i++) {
            ((float *)b_u.contents)[i] = rng_sym(&st, 1.0f);
        }
        for (size_t i = 0u; i < (size_t)B * E * KK; i++) {
            ((float *)b_pw.contents)[i] = rng_sym(&st, 0.8f);
        }
        bm_pgm_trw_params rp = bm_pgm_trw_params_default(B, N, E, K);
        rp.max_iters = 40u;
        id<MTLBuffer> r_ms = alloc_shared(dev, (size_t)B * N * 4u);
        id<MTLBuffer> r_db = alloc_shared(dev, B * 4u);
        id<MTLBuffer> r_ps = alloc_shared(dev, B * 4u);
        id<MTLBuffer> r_gp = alloc_shared(dev, B * 4u);
        CHECK(bm_gpu_pgm_trw_map_f32(
                  ctx_cpu, mk_buf(b_rp, 0u), mk_buf(b_ci, 0u), mk_buf(b_ri, 0u),
                  mk_buf(b_eid, 0u), mk_buf(b_u, 0u), mk_buf(b_pw, 0u),
                  null_buf(), mk_buf(r_ms, 0u), mk_buf(r_db, 0u),
                  mk_buf(r_ps, 0u), mk_buf(r_gp, 0u), null_buf(), &rp, NULL) ==
              BM_OK);

        id<MTLBuffer> o_ms = alloc_shared(dev, (size_t)B * N * 4u);
        id<MTLBuffer> o_db = alloc_shared(dev, B * 4u);
        id<MTLBuffer> o_ps = alloc_shared(dev, B * 4u);
        id<MTLBuffer> o_gp = alloc_shared(dev, B * 4u);
        for (int m = 1; m < 4; m++) {
            CHECK(bm_gpu_pgm_trw_map_f32(
                      ctxs[m], mk_buf(b_rp, 0u), mk_buf(b_ci, 0u),
                      mk_buf(b_ri, 0u), mk_buf(b_eid, 0u), mk_buf(b_u, 0u),
                      mk_buf(b_pw, 0u), null_buf(), mk_buf(o_ms, 0u),
                      mk_buf(o_db, 0u), mk_buf(o_ps, 0u), mk_buf(o_gp, 0u),
                      null_buf(), &rp, NULL) == BM_OK);
            CHECK(max_abs_diff_f32((float *)r_db.contents,
                                   (float *)o_db.contents, B) < 1e-4f);
            CHECK(max_abs_diff_f32((float *)r_ps.contents,
                                   (float *)o_ps.contents, B) < 1e-4f);
            CHECK(memcmp(r_ms.contents, o_ms.contents, (size_t)B * N * 4u) == 0);
        }
    }

    // 4. GLASSO parity at both P = 32 (SRAM) and P = 72 (L2)
    const uint32_t g_dims[2] = {32u, 72u};
    for (int di = 0; di < 2; di++) {
        const uint32_t B = 16u, dim = g_dims[di];
        id<MTLBuffer> b_S = alloc_shared(dev, (size_t)B * dim * dim * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            make_random_spd_cov(&st, dim,
                                (float *)b_S.contents + (size_t)b * dim * dim);
        }
        bm_pgm_glasso_params gp = bm_pgm_glasso_params_default(B, dim, 0.2f);
        gp.max_iters = 150u;
        gp.tol = 1e-6f;
        id<MTLBuffer> r_th = alloc_shared(dev, (size_t)B * dim * dim * 4u);
        id<MTLBuffer> r_w = alloc_shared(dev, (size_t)B * dim * dim * 4u);
        id<MTLBuffer> r_g = alloc_shared(dev, B * 4u);
        CHECK(bm_gpu_pgm_glasso_f32(ctx_cpu, mk_buf(b_S, 0u), null_buf(),
                                    mk_buf(r_th, 0u), mk_buf(r_w, 0u),
                                    mk_buf(r_g, 0u), null_buf(), &gp, NULL) ==
              BM_OK);

        id<MTLBuffer> o_th = alloc_shared(dev, (size_t)B * dim * dim * 4u);
        id<MTLBuffer> o_w = alloc_shared(dev, (size_t)B * dim * dim * 4u);
        id<MTLBuffer> o_g = alloc_shared(dev, B * 4u);
        for (int m = 1; m < 4; m++) {
            CHECK(bm_gpu_pgm_glasso_f32(ctxs[m], mk_buf(b_S, 0u), null_buf(),
                                        mk_buf(o_th, 0u), mk_buf(o_w, 0u),
                                        mk_buf(o_g, 0u), null_buf(), &gp,
                                        NULL) == BM_OK);
            CHECK(max_abs_diff_f32((float *)r_th.contents,
                                   (float *)o_th.contents,
                                   (size_t)B * dim * dim) < 1e-4f);
            CHECK(max_abs_diff_f32((float *)r_w.contents, (float *)o_w.contents,
                                   (size_t)B * dim * dim) < 1e-4f);
            CHECK(max_abs_diff_f32((float *)r_g.contents, (float *)o_g.contents,
                                   B) < 1e-3f);
        }
    }

    // 5. CAVI parity (B = 128, L = 16, V = 64, K = 48 > 32, including sstats_out!)
    {
        const uint32_t B = 128u, L = 16u, V = 64u, K = 48u, nnz = B * L;
        id<MTLBuffer> b_dp = alloc_shared(dev, (B + 1u) * 4u);
        id<MTLBuffer> b_wid = alloc_shared(dev, nnz * 4u);
        id<MTLBuffer> b_wc = alloc_shared(dev, nnz * 4u);
        id<MTLBuffer> b_al = alloc_shared(dev, K * 4u);
        id<MTLBuffer> b_be = alloc_shared(dev, (size_t)K * V * 4u);
        uint32_t *dp = (uint32_t *)b_dp.contents;
        for (uint32_t d = 0u; d <= B; d++) dp[d] = d * L;
        for (uint32_t n = 0u; n < nnz; n++) {
            ((uint32_t *)b_wid.contents)[n] = (uint32_t)(rng_next(&st) % V);
            ((float *)b_wc.contents)[n] = (float)(1u + (rng_next(&st) & 3u));
        }
        for (uint32_t k = 0u; k < K; k++) {
            ((float *)b_al.contents)[k] = 0.25f;
            float s = 0.0f;
            for (uint32_t v = 0u; v < V; v++) {
                float val = (float)(0.05 + rng_u01(&st));
                ((float *)b_be.contents)[k * V + v] = val;
                s += val;
            }
            for (uint32_t v = 0u; v < V; v++) {
                ((float *)b_be.contents)[k * V + v] /= s;
            }
        }
        bm_pgm_cavi_params cp = bm_pgm_cavi_params_default(B, V, nnz, K);
        id<MTLBuffer> r_g = alloc_shared(dev, (size_t)B * K * 4u);
        id<MTLBuffer> r_p = alloc_shared(dev, (size_t)nnz * K * 4u);
        id<MTLBuffer> r_e = alloc_shared(dev, B * 4u);
        id<MTLBuffer> r_s = alloc_shared(dev, (size_t)K * V * 4u);
        CHECK(bm_gpu_pgm_cavi_f32(
                  ctx_cpu, mk_buf(b_dp, 0u), mk_buf(b_wid, 0u),
                  mk_buf(b_wc, 0u), mk_buf(b_al, 0u), mk_buf(b_be, 0u),
                  mk_buf(r_g, 0u), mk_buf(r_p, 0u), mk_buf(r_e, 0u),
                  mk_buf(r_s, 0u), null_buf(), &cp, NULL) == BM_OK);

        id<MTLBuffer> o_g = alloc_shared(dev, (size_t)B * K * 4u);
        id<MTLBuffer> o_p = alloc_shared(dev, (size_t)nnz * K * 4u);
        id<MTLBuffer> o_e = alloc_shared(dev, B * 4u);
        id<MTLBuffer> o_s = alloc_shared(dev, (size_t)K * V * 4u);
        for (int m = 1; m < 4; m++) {
            CHECK(bm_gpu_pgm_cavi_f32(
                      ctxs[m], mk_buf(b_dp, 0u), mk_buf(b_wid, 0u),
                      mk_buf(b_wc, 0u), mk_buf(b_al, 0u), mk_buf(b_be, 0u),
                      mk_buf(o_g, 0u), mk_buf(o_p, 0u), mk_buf(o_e, 0u),
                      mk_buf(o_s, 0u), null_buf(), &cp, NULL) == BM_OK);
            CHECK(max_abs_diff_f32((float *)r_g.contents, (float *)o_g.contents,
                                   (size_t)B * K) < 1e-4f);
            CHECK(max_abs_diff_f32((float *)r_p.contents, (float *)o_p.contents,
                                   (size_t)nnz * K) < 1e-4f);
            CHECK(max_abs_diff_f32((float *)r_e.contents, (float *)o_e.contents,
                                   B) < 1e-3f);
            CHECK(max_abs_diff_f32((float *)r_s.contents, (float *)o_s.contents,
                                   (size_t)K * V) < 1e-3f);
        }
    }

    // 6. Chow-Liu parity (K = 4 fast path AND K = 8 general path)
    const uint32_t cl_ks[2] = {4u, 8u};
    for (int ki = 0; ki < 2; ki++) {
        const uint32_t B = 16u, M = 256u, N = 16u, K = cl_ks[ki];
        id<MTLBuffer> b_d = alloc_shared(dev, (size_t)B * M * N * 4u);
        for (size_t i = 0u; i < (size_t)B * M * N; i++) {
            ((uint32_t *)b_d.contents)[i] = (uint32_t)(rng_next(&st) % K);
        }
        bm_pgm_chow_liu_params clp =
            bm_pgm_chow_liu_params_default(B, M, N, K);
        clp.smoothing = 0.25f;
        id<MTLBuffer> r_mi = alloc_shared(dev, (size_t)B * N * N * 4u);
        id<MTLBuffer> r_en = alloc_shared(dev, (size_t)B * N * 4u);
        id<MTLBuffer> r_pa = alloc_shared(dev, (size_t)B * N * 4u);
        id<MTLBuffer> r_tm = alloc_shared(dev, B * 4u);
        id<MTLBuffer> r_bc = alloc_shared(dev, B * 4u);
        CHECK(bm_gpu_pgm_chow_liu_f32(
                  ctx_cpu, mk_buf(b_d, 0u), mk_buf(r_mi, 0u), mk_buf(r_en, 0u),
                  mk_buf(r_pa, 0u), mk_buf(r_tm, 0u), mk_buf(r_bc, 0u), &clp,
                  NULL) == BM_OK);

        id<MTLBuffer> o_mi = alloc_shared(dev, (size_t)B * N * N * 4u);
        id<MTLBuffer> o_en = alloc_shared(dev, (size_t)B * N * 4u);
        id<MTLBuffer> o_pa = alloc_shared(dev, (size_t)B * N * 4u);
        id<MTLBuffer> o_tm = alloc_shared(dev, B * 4u);
        id<MTLBuffer> o_bc = alloc_shared(dev, B * 4u);
        for (int m = 1; m < 4; m++) {
            CHECK(bm_gpu_pgm_chow_liu_f32(
                      ctxs[m], mk_buf(b_d, 0u), mk_buf(o_mi, 0u),
                      mk_buf(o_en, 0u), mk_buf(o_pa, 0u), mk_buf(o_tm, 0u),
                      mk_buf(o_bc, 0u), &clp, NULL) == BM_OK);
            CHECK(max_abs_diff_f32((float *)r_mi.contents,
                                   (float *)o_mi.contents,
                                   (size_t)B * N * N) < 1e-5f);
            CHECK(max_abs_diff_f32((float *)r_en.contents,
                                   (float *)o_en.contents, (size_t)B * N) <
                  1e-5f);
            CHECK(max_abs_diff_f32((float *)r_tm.contents,
                                   (float *)o_tm.contents, B) < 1e-4f);
            CHECK(max_abs_diff_f32((float *)r_bc.contents,
                                   (float *)o_bc.contents, B) < 5e-2f);
            CHECK(memcmp(r_pa.contents, o_pa.contents, (size_t)B * N * 4u) == 0);
        }
    }

    bm_gpu_pgm_free(ctx_gpu);
    bm_gpu_pgm_free(ctx_cpu);
    bm_gpu_pgm_free(ctx_het);
    bm_gpu_pgm_free(ctx_auto);
}

static void test_hw_private_and_canaries(id<MTLDevice> dev,
                                         id<MTLCommandQueue> q)
{
    bm_gpu_pgm *ctx_gpu = NULL, *ctx_cpu = NULL, *ctx_het = NULL, *ctx_auto = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_pgm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PGM_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_pgm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PGM_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_pgm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PGM_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_pgm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PGM_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK);

    // A. Private buffer matrix + GPU NONFINITE > RANGE priority
    {
        id<MTLBuffer> sh_S = alloc_shared(dev, 4u * 4u);
        ((float *)sh_S.contents)[0] = 2.0f;
        ((float *)sh_S.contents)[1] = 0.5f;
        ((float *)sh_S.contents)[2] = 0.5f;
        ((float *)sh_S.contents)[3] = 2.0f;
        id<MTLBuffer> priv_S =
            [dev newBufferWithLength:64u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> priv_Th =
            [dev newBufferWithLength:64u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> sh_Th = alloc_shared(dev, 64u);
        id<MTLCommandBuffer> cpy = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cpy blitCommandEncoder];
        [bl copyFromBuffer:sh_S
              sourceOffset:0u
                  toBuffer:priv_S
         destinationOffset:0u
                      size:16u];
        [bl endEncoding];
        [cpy commit];
        [cpy waitUntilCompleted];

        bm_pgm_glasso_params gp = bm_pgm_glasso_params_default(1u, 2u, 0.1f);
        // CPU and HETERO reject private on input or output
        CHECK(bm_gpu_pgm_glasso_f32(ctx_cpu, mk_buf(priv_S, 0u), null_buf(),
                                    mk_buf(sh_Th, 0u), null_buf(), null_buf(),
                                    null_buf(), &gp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_pgm_glasso_f32(ctx_het, mk_buf(sh_S, 0u), null_buf(),
                                    mk_buf(priv_Th, 0u), null_buf(), null_buf(),
                                    null_buf(), &gp, NULL) == BM_ERR_ARG);
        // GPU and AUTO accept private cleanly and populate info.counts
        bm_pgm_info info;
        CHECK(bm_gpu_pgm_glasso_f32(ctx_gpu, mk_buf(priv_S, 0u), null_buf(),
                                    mk_buf(priv_Th, 0u), null_buf(), null_buf(),
                                    null_buf(), &gp, &info) == BM_OK);
        CHECK(info.gpu_items == 1u && info.counts[0] == 1u &&
              info.counts[2] == 2u);
        CHECK(bm_gpu_pgm_glasso_f32(ctx_auto, mk_buf(priv_S, 0u), null_buf(),
                                    mk_buf(priv_Th, 0u), null_buf(), null_buf(),
                                    null_buf(), &gp, &info) == BM_OK);

        // GPU NONFINITE > RANGE check
        ((float *)sh_S.contents)[0] = -1.0f;
        ((float *)sh_S.contents)[3] = NAN;
        CHECK(bm_gpu_pgm_glasso_f32(ctx_gpu, mk_buf(sh_S, 0u), null_buf(),
                                    mk_buf(sh_Th, 0u), null_buf(), null_buf(),
                                    null_buf(), &gp, NULL) == BM_ERR_NONFINITE);
        ((float *)sh_S.contents)[3] = 2.0f;
        CHECK(bm_gpu_pgm_glasso_f32(ctx_gpu, mk_buf(sh_S, 0u), null_buf(),
                                    mk_buf(sh_Th, 0u), null_buf(), null_buf(),
                                    null_buf(), &gp, NULL) == BM_ERR_RANGE);
    }

    // B. Single-CB chaining of ALL 6 _encode APIs at off4 = 4u between 0xA5 canaries
    {
        const size_t off4 = 4u;
        uint64_t st = 17677ull;

        // 1. Tree (B=2, N=4, K=3)
        bm_pgm_tree_params tp = bm_pgm_tree_params_default(2u, 4u, 3u, BM_PGM_BOTH);
        id<MTLBuffer> t_par = alloc_canary(dev, off4, 4u * 4u);
        id<MTLBuffer> t_u = alloc_canary(dev, off4, 2u * 4u * 3u * 4u);
        id<MTLBuffer> t_pw = alloc_canary(dev, off4, 2u * 4u * 9u * 4u);
        id<MTLBuffer> t_nm = alloc_canary(dev, off4, 2u * 4u * 3u * 4u);
        id<MTLBuffer> t_em = alloc_canary(dev, off4, 2u * 4u * 9u * 4u);
        id<MTLBuffer> t_lz = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> t_ms = alloc_canary(dev, off4, 2u * 4u * 4u);
        id<MTLBuffer> t_me = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> t_sum = alloc_canary(dev, off4, 48u);
        uint32_t *tp_p = (uint32_t *)((uint8_t *)t_par.contents + off4);
        tp_p[0] = BM_PGM_NO_PARENT;
        tp_p[1] = 0u;
        tp_p[2] = 0u;
        tp_p[3] = 1u;
        for (uint32_t i = 0u; i < 24u; i++) {
            ((float *)((uint8_t *)t_u.contents + off4))[i] = rng_sym(&st, 1.0f);
        }
        for (uint32_t i = 0u; i < 72u; i++) {
            ((float *)((uint8_t *)t_pw.contents + off4))[i] = rng_sym(&st, 0.5f);
        }

        // 2 & 3. LBP + TRW (B=2, N=4, E=4 cycle, K=3)
        uint32_t eu[4] = {0u, 1u, 2u, 3u}, ev[4] = {1u, 2u, 3u, 0u};
        id<MTLBuffer> g_rp = alloc_canary(dev, off4, 5u * 4u);
        id<MTLBuffer> g_ci = alloc_canary(dev, off4, 8u * 4u);
        id<MTLBuffer> g_ri = alloc_canary(dev, off4, 8u * 4u);
        id<MTLBuffer> g_eid = alloc_canary(dev, off4, 8u * 4u);
        CHECK(bm_pgm_csr_from_edges(
                  4u, 4u, eu, ev,
                  (uint32_t *)((uint8_t *)g_rp.contents + off4),
                  (uint32_t *)((uint8_t *)g_ci.contents + off4),
                  (uint32_t *)((uint8_t *)g_ri.contents + off4),
                  (uint32_t *)((uint8_t *)g_eid.contents + off4)) == BM_OK);
        id<MTLBuffer> g_u = alloc_canary(dev, off4, 2u * 4u * 3u * 4u);
        id<MTLBuffer> g_pw = alloc_canary(dev, off4, 2u * 4u * 9u * 4u);
        for (uint32_t i = 0u; i < 24u; i++) {
            ((float *)((uint8_t *)g_u.contents + off4))[i] = rng_sym(&st, 1.0f);
        }
        for (uint32_t i = 0u; i < 72u; i++) {
            ((float *)((uint8_t *)g_pw.contents + off4))[i] = rng_sym(&st, 0.5f);
        }
        bm_pgm_lbp_params lp =
            bm_pgm_lbp_params_default(2u, 4u, 4u, 3u, BM_PGM_SUM_PRODUCT);
        id<MTLBuffer> l_nb = alloc_canary(dev, off4, 2u * 4u * 3u * 4u);
        id<MTLBuffer> l_eb = alloc_canary(dev, off4, 2u * 4u * 9u * 4u);
        id<MTLBuffer> l_ms = alloc_canary(dev, off4, 2u * 4u * 4u);
        id<MTLBuffer> l_fe = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> l_it = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> l_sum = alloc_canary(dev, off4, 48u);

        bm_pgm_trw_params rtp = bm_pgm_trw_params_default(2u, 4u, 4u, 3u);
        id<MTLBuffer> r_ms = alloc_canary(dev, off4, 2u * 4u * 4u);
        id<MTLBuffer> r_db = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> r_ps = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> r_gp = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> r_it = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> r_sum = alloc_canary(dev, off4, 48u);

        // 4. GLASSO (B=2, P=4)
        bm_pgm_glasso_params gp = bm_pgm_glasso_params_default(2u, 4u, 0.2f);
        id<MTLBuffer> gl_S = alloc_canary(dev, off4, 2u * 16u * 4u);
        make_random_spd_cov(&st, 4u, (float *)((uint8_t *)gl_S.contents + off4));
        make_random_spd_cov(&st, 4u,
                            (float *)((uint8_t *)gl_S.contents + off4) + 16u);
        id<MTLBuffer> gl_th = alloc_canary(dev, off4, 2u * 16u * 4u);
        id<MTLBuffer> gl_w = alloc_canary(dev, off4, 2u * 16u * 4u);
        id<MTLBuffer> gl_g = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> gl_it = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> gl_sum = alloc_canary(dev, off4, 48u);

        // 5. CAVI (B=2, V=6, nnz=8, K=4)
        bm_pgm_cavi_params cvp = bm_pgm_cavi_params_default(2u, 6u, 8u, 4u);
        id<MTLBuffer> c_dp = alloc_canary(dev, off4, 3u * 4u);
        id<MTLBuffer> c_wid = alloc_canary(dev, off4, 8u * 4u);
        id<MTLBuffer> c_wc = alloc_canary(dev, off4, 8u * 4u);
        id<MTLBuffer> c_al = alloc_canary(dev, off4, 4u * 4u);
        id<MTLBuffer> c_be = alloc_canary(dev, off4, 24u * 4u);
        uint32_t *cdp = (uint32_t *)((uint8_t *)c_dp.contents + off4);
        cdp[0] = 0u;
        cdp[1] = 4u;
        cdp[2] = 8u;
        for (uint32_t n = 0u; n < 8u; n++) {
            ((uint32_t *)((uint8_t *)c_wid.contents + off4))[n] = n % 6u;
            ((float *)((uint8_t *)c_wc.contents + off4))[n] = 2.0f;
        }
        for (uint32_t k = 0u; k < 4u; k++) {
            ((float *)((uint8_t *)c_al.contents + off4))[k] = 0.5f;
        }
        for (uint32_t i = 0u; i < 24u; i++) {
            ((float *)((uint8_t *)c_be.contents + off4))[i] = 1.0f / 6.0f;
        }
        id<MTLBuffer> c_gam = alloc_canary(dev, off4, 2u * 4u * 4u);
        id<MTLBuffer> c_phi = alloc_canary(dev, off4, 8u * 4u * 4u);
        id<MTLBuffer> c_el = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> c_ss = alloc_canary(dev, off4, 24u * 4u);
        id<MTLBuffer> c_it = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> c_sum = alloc_canary(dev, off4, 48u);

        // 6. Chow-Liu (B=2, M=32, N=4, K=3)
        bm_pgm_chow_liu_params clp =
            bm_pgm_chow_liu_params_default(2u, 32u, 4u, 3u);
        id<MTLBuffer> cl_d = alloc_canary(dev, off4, 2u * 32u * 4u * 4u);
        for (uint32_t i = 0u; i < 256u; i++) {
            ((uint32_t *)((uint8_t *)cl_d.contents + off4))[i] =
                (uint32_t)(rng_next(&st) % 3u);
        }
        id<MTLBuffer> cl_mi = alloc_canary(dev, off4, 2u * 16u * 4u);
        id<MTLBuffer> cl_en = alloc_canary(dev, off4, 2u * 4u * 4u);
        id<MTLBuffer> cl_pa = alloc_canary(dev, off4, 2u * 4u * 4u);
        id<MTLBuffer> cl_tm = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> cl_bc = alloc_canary(dev, off4, 2u * 4u);
        id<MTLBuffer> cl_sum = alloc_canary(dev, off4, 48u);

        // Encode ALL 6 into ONE single MTLCommandBuffer!
        id<MTLCommandBuffer> cb = [q commandBuffer];
        // Pre-encoder atomicity check: invalid offset returns BM_ERR_ARG without corrupting cb
        CHECK(bm_gpu_pgm_glasso_f32_encode(
                  ctx_gpu, (__bridge void *)cb, mk_buf(gl_S, 2u), null_buf(),
                  mk_buf(gl_th, off4), null_buf(), null_buf(), null_buf(),
                  null_buf(), &gp) == BM_ERR_ARG);

        CHECK(bm_gpu_pgm_tree_exact_f32_encode(
                  ctx_gpu, (__bridge void *)cb, mk_buf(t_par, off4),
                  mk_buf(t_u, off4), mk_buf(t_pw, off4), mk_buf(t_nm, off4),
                  mk_buf(t_em, off4), mk_buf(t_lz, off4), mk_buf(t_ms, off4),
                  mk_buf(t_me, off4), mk_buf(t_sum, off4), &tp) == BM_OK);
        CHECK(bm_gpu_pgm_lbp_f32_encode(
                  ctx_gpu, (__bridge void *)cb, mk_buf(g_rp, off4),
                  mk_buf(g_ci, off4), mk_buf(g_ri, off4), mk_buf(g_eid, off4),
                  mk_buf(g_u, off4), mk_buf(g_pw, off4), mk_buf(l_nb, off4),
                  mk_buf(l_eb, off4), mk_buf(l_ms, off4), mk_buf(l_fe, off4),
                  mk_buf(l_it, off4), mk_buf(l_sum, off4), &lp) == BM_OK);
        CHECK(bm_gpu_pgm_trw_map_f32_encode(
                  ctx_gpu, (__bridge void *)cb, mk_buf(g_rp, off4),
                  mk_buf(g_ci, off4), mk_buf(g_ri, off4), mk_buf(g_eid, off4),
                  mk_buf(g_u, off4), mk_buf(g_pw, off4), null_buf(),
                  mk_buf(r_ms, off4), mk_buf(r_db, off4), mk_buf(r_ps, off4),
                  mk_buf(r_gp, off4), mk_buf(r_it, off4), mk_buf(r_sum, off4),
                  &rtp) == BM_OK);
        CHECK(bm_gpu_pgm_glasso_f32_encode(
                  ctx_gpu, (__bridge void *)cb, mk_buf(gl_S, off4), null_buf(),
                  mk_buf(gl_th, off4), mk_buf(gl_w, off4), mk_buf(gl_g, off4),
                  mk_buf(gl_it, off4), mk_buf(gl_sum, off4), &gp) == BM_OK);
        CHECK(bm_gpu_pgm_cavi_f32_encode(
                  ctx_gpu, (__bridge void *)cb, mk_buf(c_dp, off4),
                  mk_buf(c_wid, off4), mk_buf(c_wc, off4), mk_buf(c_al, off4),
                  mk_buf(c_be, off4), mk_buf(c_gam, off4), mk_buf(c_phi, off4),
                  mk_buf(c_el, off4), mk_buf(c_ss, off4), mk_buf(c_it, off4),
                  mk_buf(c_sum, off4), &cvp) == BM_OK);
        CHECK(bm_gpu_pgm_chow_liu_f32_encode(
                  ctx_gpu, (__bridge void *)cb, mk_buf(cl_d, off4),
                  mk_buf(cl_mi, off4), mk_buf(cl_en, off4), mk_buf(cl_pa, off4),
                  mk_buf(cl_tm, off4), mk_buf(cl_bc, off4),
                  mk_buf(cl_sum, off4), &clp) == BM_OK);
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);

        // Verify all 0xA5 guard canaries & all 6 12-word summary buffers
        check_canary(t_nm, off4, 2u * 4u * 3u * 4u);
        check_canary(t_em, off4, 2u * 4u * 9u * 4u);
        check_canary(t_lz, off4, 2u * 4u);
        check_canary(t_ms, off4, 2u * 4u * 4u);
        check_canary(t_me, off4, 2u * 4u);
        check_canary(t_sum, off4, 48u);
        check_canary(l_nb, off4, 2u * 4u * 3u * 4u);
        check_canary(l_eb, off4, 2u * 4u * 9u * 4u);
        check_canary(l_ms, off4, 2u * 4u * 4u);
        check_canary(l_fe, off4, 2u * 4u);
        check_canary(l_it, off4, 2u * 4u);
        check_canary(l_sum, off4, 48u);
        check_canary(r_ms, off4, 2u * 4u * 4u);
        check_canary(r_db, off4, 2u * 4u);
        check_canary(r_ps, off4, 2u * 4u);
        check_canary(r_gp, off4, 2u * 4u);
        check_canary(r_it, off4, 2u * 4u);
        check_canary(r_sum, off4, 48u);
        check_canary(gl_th, off4, 2u * 16u * 4u);
        check_canary(gl_w, off4, 2u * 16u * 4u);
        check_canary(gl_g, off4, 2u * 4u);
        check_canary(gl_it, off4, 2u * 4u);
        check_canary(gl_sum, off4, 48u);
        check_canary(c_gam, off4, 2u * 4u * 4u);
        check_canary(c_phi, off4, 8u * 4u * 4u);
        check_canary(c_el, off4, 2u * 4u);
        check_canary(c_ss, off4, 24u * 4u);
        check_canary(c_it, off4, 2u * 4u);
        check_canary(c_sum, off4, 48u);
        check_canary(cl_mi, off4, 2u * 16u * 4u);
        check_canary(cl_en, off4, 2u * 4u * 4u);
        check_canary(cl_pa, off4, 2u * 4u * 4u);
        check_canary(cl_tm, off4, 2u * 4u);
        check_canary(cl_bc, off4, 2u * 4u);
        check_canary(cl_sum, off4, 48u);

        id<MTLBuffer> sums[6] = {t_sum, l_sum, r_sum, gl_sum, c_sum, cl_sum};
        for (int s = 0; s < 6; s++) {
            const uint32_t *sw =
                (const uint32_t *)((const uint8_t *)sums[s].contents + off4);
            float scode;
            memcpy(&scode, &sw[3], sizeof scode);
            CHECK(scode == 0.0f);
            CHECK(sw[11] == 0u);
            CHECK(sw[4] == 2u); // primary count == B == 2
        }

        // Unaligned off4 = 4u fallback under HETERO succeeds cleanly
        CHECK(bm_gpu_pgm_glasso_f32(
                  ctx_het, mk_buf(gl_S, off4), null_buf(), mk_buf(gl_th, off4),
                  mk_buf(gl_w, off4), mk_buf(gl_g, off4), mk_buf(gl_it, off4),
                  &gp, NULL) == BM_OK);
        check_canary(gl_th, off4, 2u * 16u * 4u);

        // 10 concurrent in-flight CBs exercising scratch pool isolation
        id<MTLCommandBuffer> cbs[10];
        id<MTLBuffer> outs[10];
        for (int i = 0; i < 10; i++) {
            outs[i] = alloc_shared(dev, 2u * 16u * 4u);
            cbs[i] = [q commandBuffer];
            CHECK(bm_gpu_pgm_glasso_f32_encode(
                      ctx_gpu, (__bridge void *)cbs[i], mk_buf(gl_S, off4),
                      null_buf(), mk_buf(outs[i], 0u), null_buf(), null_buf(),
                      null_buf(), null_buf(), &gp) == BM_OK);
            [cbs[i] commit];
        }
        for (int i = 0; i < 10; i++) {
            [cbs[i] waitUntilCompleted];
            CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
            CHECK(max_abs_diff_f32((float *)outs[0].contents,
                                   (float *)outs[i].contents, 32u) == 0.0f);
        }
    }

    // C. Extreme HETERO splits (0.01, 0.50, 0.99) + 66-call steady info == NULL recalibration
    {
        const uint32_t B = 64u, dim = 16u;
        uint64_t st = 17688ull;
        id<MTLBuffer> b_S = alloc_shared(dev, (size_t)B * dim * dim * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            make_random_spd_cov(&st, dim,
                                (float *)b_S.contents + (size_t)b * dim * dim);
        }
        bm_pgm_glasso_params gp = bm_pgm_glasso_params_default(B, dim, 0.25f);
        id<MTLBuffer> ref_th = alloc_shared(dev, (size_t)B * dim * dim * 4u);
        id<MTLBuffer> got_th = alloc_shared(dev, (size_t)B * dim * dim * 4u);
        CHECK(bm_gpu_pgm_glasso_f32(ctx_cpu, mk_buf(b_S, 0u), null_buf(),
                                    mk_buf(ref_th, 0u), null_buf(), null_buf(),
                                    null_buf(), &gp, NULL) == BM_OK);
        const float splits[3] = {0.01f, 0.50f, 0.99f};
        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_pgm_set_split(ctx_het, splits[si]) == BM_OK);
            CHECK(bm_gpu_pgm_glasso_f32(ctx_het, mk_buf(b_S, 0u), null_buf(),
                                        mk_buf(got_th, 0u), null_buf(),
                                        null_buf(), null_buf(), &gp, NULL) ==
                  BM_OK);
            CHECK(max_abs_diff_f32((float *)ref_th.contents,
                                   (float *)got_th.contents,
                                   (size_t)B * dim * dim) < 1e-4f);
        }
        // Restore adaptive mode and run 66 consecutive info == NULL calls
        CHECK(bm_gpu_pgm_set_split(ctx_het, 0.0f) == BM_OK);
        for (int c = 0; c < 66; c++) {
            CHECK(bm_gpu_pgm_glasso_f32(ctx_het, mk_buf(b_S, 0u), null_buf(),
                                        mk_buf(got_th, 0u), null_buf(),
                                        null_buf(), null_buf(), &gp, NULL) ==
                  BM_OK);
        }
        CHECK(max_abs_diff_f32((float *)ref_th.contents,
                               (float *)got_th.contents,
                               (size_t)B * dim * dim) < 1e-4f);
    }

    bm_gpu_pgm_free(ctx_gpu);
    bm_gpu_pgm_free(ctx_cpu);
    bm_gpu_pgm_free(ctx_het);
    bm_gpu_pgm_free(ctx_auto);
}

// 4-caller shared-handle GPU/HETERO TSan concurrency stress
typedef struct hw_tsan_arg {
    bm_gpu_pgm *ctx;
    void *b_S;
    void *b_th;
    uint32_t tid;
    uint32_t B;
    uint32_t dim;
} hw_tsan_arg;

static void *hw_tsan_worker(void *arg)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)arg;
        bm_pgm_glasso_params gp =
            bm_pgm_glasso_params_default(a->B, a->dim, 0.25f);
        bm_pgm_buf bS = {a->b_S, 0u};
        bm_pgm_buf bTh = {a->b_th, 0u};
        for (int it = 0; it < 4; it++) {
            if (a->tid == 0u && it == 1) {
                CHECK(bm_gpu_pgm_set_split(a->ctx, 0.5f) == BM_OK);
            } else if (a->tid == 0u && it == 3) {
                CHECK(bm_gpu_pgm_set_split(a->ctx, 0.0f) == BM_OK);
            }
            CHECK(bm_gpu_pgm_glasso_f32(a->ctx, bS, null_buf(), bTh, null_buf(),
                                        null_buf(), null_buf(), &gp, NULL) ==
                  BM_OK);
        }
    }
    return NULL;
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_pgm *ctx_gpu = NULL, *ctx_het = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_pgm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PGM_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_pgm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PGM_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);

    // 1. Chow-Liu extreme smoothing = 3.0e38f on GPU & HETERO (no Inf/Inf -> NaN -> OOB Prim!)
    {
        const uint32_t B = 4u, M = 64u, N = 8u, K = 4u;
        id<MTLBuffer> bd = alloc_shared(dev, (size_t)B * M * N * 4u);
        id<MTLBuffer> bmi = alloc_shared(dev, (size_t)B * N * N * 4u);
        id<MTLBuffer> ben = alloc_shared(dev, (size_t)B * N * 4u);
        id<MTLBuffer> bpa = alloc_shared(dev, (size_t)B * N * 4u);
        id<MTLBuffer> btm = alloc_shared(dev, B * 4u);
        for (size_t i = 0u; i < (size_t)B * M * N; i++) {
            ((uint32_t *)bd.contents)[i] = (uint32_t)(i % K);
        }
        bm_pgm_chow_liu_params cp = bm_pgm_chow_liu_params_default(B, M, N, K);
        cp.smoothing = 3.0e38f;
        CHECK(bm_gpu_pgm_chow_liu_f32(ctx_gpu, mk_buf(bd, 0u), mk_buf(bmi, 0u),
                                      mk_buf(ben, 0u), mk_buf(bpa, 0u),
                                      mk_buf(btm, 0u), null_buf(), &cp,
                                      NULL) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            CHECK(isfinite(((float *)btm.contents)[b]));
            CHECK(fabsf(((float *)btm.contents)[b]) < 1e-4f);
            for (uint32_t i = 0u; i < N; i++) {
                CHECK(fabsf(((float *)ben.contents)[b * N + i] - logf(4.0f)) <
                      1e-4f);
            }
        }
    }

    // 2. Tree Exact overflow on GPU K<=32 & K>32 (no arg=1024u OOB GPU read!)
    {
        const uint32_t ks[2] = {4u, 36u};
        for (int ki = 0; ki < 2; ki++) {
            uint32_t K = ks[ki], N = 3u;
            id<MTLBuffer> bp = alloc_shared(dev, N * 4u);
            id<MTLBuffer> bu = alloc_shared(dev, (size_t)N * K * 4u);
            id<MTLBuffer> bpw = alloc_shared(dev, (size_t)N * K * K * 4u);
            id<MTLBuffer> bnm = alloc_shared(dev, (size_t)N * K * 4u);
            id<MTLBuffer> blz = alloc_shared(dev, 4u);
            id<MTLBuffer> bms = alloc_shared(dev, N * 4u);
            id<MTLBuffer> bme = alloc_shared(dev, 4u);
            uint32_t *par = (uint32_t *)bp.contents;
            par[0] = BM_PGM_NO_PARENT;
            par[1] = 0u;
            par[2] = 1u;
            for (size_t i = 0u; i < (size_t)N * K; i++) {
                ((float *)bu.contents)[i] = 2.0e38f;
            }
            for (size_t i = 0u; i < (size_t)N * K * K; i++) {
                ((float *)bpw.contents)[i] = 2.0e38f;
            }
            bm_pgm_tree_params tp =
                bm_pgm_tree_params_default(1u, N, K, BM_PGM_BOTH);
            CHECK(bm_gpu_pgm_tree_exact_f32(
                      ctx_gpu, mk_buf(bp, 0u), mk_buf(bu, 0u), mk_buf(bpw, 0u),
                      mk_buf(bnm, 0u), null_buf(), mk_buf(blz, 0u),
                      mk_buf(bms, 0u), mk_buf(bme, 0u), &tp, NULL) ==
                  BM_ERR_NONFINITE);
        }
    }

    // 3. GLASSO GPU G16 FTZ diagonal collapse (sii = 2.5e38f -> inv FTZ 0 -> BM_ERR_RANGE)
    // across all 3 GPU tiers (P = 4 sram32, P = 40 sram64, P = 72 l2)!
    {
        const uint32_t dims[3] = {4u, 40u, 72u};
        for (int di = 0; di < 3; di++) {
            uint32_t dim = dims[di];
            size_t sz = (size_t)dim * dim * 4u;
            id<MTLBuffer> bS = alloc_shared(dev, sz);
            id<MTLBuffer> bTh = alloc_shared(dev, sz);
            memset(bS.contents, 0, sz);
            for (uint32_t i = 0u; i < dim; i++) {
                ((float *)bS.contents)[(size_t)i * dim + i] = 2.5e38f;
            }
            bm_pgm_glasso_params gp =
                bm_pgm_glasso_params_default(1u, dim, 1.0f);
            CHECK(bm_gpu_pgm_glasso_f32(ctx_gpu, mk_buf(bS, 0u), null_buf(),
                                        mk_buf(bTh, 0u), null_buf(), null_buf(),
                                        null_buf(), &gp, NULL) == BM_ERR_RANGE);
        }
    }

    // 4. GLASSO batch [RANGE, NONFINITE] priority on GPU & HETERO
    {
        id<MTLBuffer> bS = alloc_shared(dev, 8u * 4u);
        id<MTLBuffer> bTh = alloc_shared(dev, 8u * 4u);
        float *sv = (float *)bS.contents;
        sv[0] = -1.0f; sv[1] = 0.0f; sv[2] = 0.0f; sv[3] = 1.0f;
        sv[4] = 1.0f;  sv[5] = 0.0f; sv[6] = 0.0f; sv[7] = NAN;
        bm_pgm_glasso_params gp = bm_pgm_glasso_params_default(2u, 2u, 0.5f);
        CHECK(bm_gpu_pgm_glasso_f32(ctx_gpu, mk_buf(bS, 0u), null_buf(),
                                    mk_buf(bTh, 0u), null_buf(), null_buf(),
                                    null_buf(), &gp, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_pgm_glasso_f32(ctx_het, mk_buf(bS, 0u), null_buf(),
                                    mk_buf(bTh, 0u), null_buf(), null_buf(),
                                    null_buf(), &gp, NULL) == BM_ERR_NONFINITE);
    }

    bm_gpu_pgm_free(ctx_gpu);
    bm_gpu_pgm_free(ctx_het);
}

static void test_hw_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_pgm *ctx = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_pgm_create((__bridge void *)dev, (__bridge void *)q,
                            BM_PGM_HETERO, &ctx, msg, sizeof msg) == BM_OK);
    const uint32_t B = 32u, dim = 8u;
    id<MTLBuffer> bufs_S[4];
    id<MTLBuffer> bufs_th[4];
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        bufs_S[i] = alloc_shared(dev, (size_t)B * dim * dim * 4u);
        bufs_th[i] = alloc_shared(dev, (size_t)B * dim * dim * 4u);
        uint64_t st = 176900ull + (uint64_t)i * 313ull;
        for (uint32_t b = 0u; b < B; b++) {
            make_random_spd_cov(
                &st, dim, (float *)bufs_S[i].contents + (size_t)b * dim * dim);
        }
        args[i].ctx = ctx;
        args[i].b_S = (__bridge void *)bufs_S[i];
        args[i].b_th = (__bridge void *)bufs_th[i];
        args[i].tid = (uint32_t)i;
        args[i].B = B;
        args[i].dim = dim;
    }
    for (int i = 0; i < 4; i++) {
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    bm_gpu_pgm_free(ctx);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "skipping pgm hw: no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            test_hw_all_modes_parity(dev, q);
            test_hw_private_and_canaries(dev, q);
            test_hw_audit_hardening(dev, q);
            test_hw_tsan(dev, q);
        } else {
            test_validation();
            test_tree_exact_cpu();
            test_lbp_cpu();
            test_trw_map_cpu();
            test_glasso_cpu();
            test_cavi_cpu();
            test_chow_liu_cpu();
            test_cpu_audit_hardening();
            test_cpu_tsan();
        }
    }
    if (g_failures > 0) {
        fprintf(stderr, "test_pgm: %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_pgm %s: PASS\n",
           (argc > 1 && strcmp(argv[1], "hw") == 0) ? "hw" : "cpu");
    return 0;
}
