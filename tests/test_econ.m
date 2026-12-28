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

#include <baremetal/baremetal.h>
#include <baremetal/econ.h>

static int g_fails = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: " fmt "\n", __func__, __LINE__,       \
                    ##__VA_ARGS__);                                            \
            g_fails++;                                                         \
        }                                                                      \
    } while (0)

static double rel_l2(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 1e-24 ? sqrt(num / den) : sqrt(num);
}

static double max_abs_diff(const float *a, const float *b, size_t n)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double d = fabs((double)a[i] - (double)b[i]);
        if (d > mx) mx = d;
    }
    return mx;
}

static uint32_t rng_next(uint32_t *st)
{
    uint32_t x = *st;
    x ^= x << 13;
    x ^= x >> 17;
    x ^= x << 5;
    *st = x;
    return x;
}

static float rng_u01(uint32_t *st)
{
    return (float)(rng_next(st) & 0x00FFFFFFu) / 16777216.0f;
}

// Rouwenhorst discretization of AR(1) log z' = rho log z + sigma eps
static void build_rouwenhorst(uint32_t nz, double rho, double sigma_z,
                              float *z_out, float *pi_out)
{
    if (nz == 1u) {
        z_out[0] = 1.0f;
        pi_out[0] = 1.0f;
        return;
    }
    double p_stay = 0.5 * (1.0 + rho);
    double P_cur[32 * 32], P_nxt[32 * 32];
    memset(P_cur, 0, sizeof P_cur);
    P_cur[0] = p_stay;
    P_cur[1] = 1.0 - p_stay;
    P_cur[32] = 1.0 - p_stay;
    P_cur[33] = p_stay;
    for (uint32_t n = 3u; n <= nz; n++) {
        memset(P_nxt, 0, sizeof P_nxt);
        for (uint32_t i = 0u; i < n - 1u; i++) {
            for (uint32_t j = 0u; j < n - 1u; j++) {
                double v = P_cur[i * 32u + j];
                P_nxt[i * 32u + j] += p_stay * v;
                P_nxt[i * 32u + j + 1u] += (1.0 - p_stay) * v;
                P_nxt[(i + 1u) * 32u + j] += (1.0 - p_stay) * v;
                P_nxt[(i + 1u) * 32u + j + 1u] += p_stay * v;
            }
        }
        for (uint32_t i = 1u; i + 1u < n; i++) {
            for (uint32_t j = 0u; j < n; j++) P_nxt[i * 32u + j] *= 0.5;
        }
        memcpy(P_cur, P_nxt, sizeof P_cur);
    }
    double psi = sqrt((double)(nz - 1u)) * sigma_z;
    for (uint32_t i = 0u; i < nz; i++) {
        double lz = -psi + 2.0 * psi * (double)i / (double)(nz - 1u);
        z_out[i] = (float)exp(lz);
        double rs = 0.0;
        for (uint32_t j = 0u; j < nz; j++) rs += P_cur[i * 32u + j];
        for (uint32_t j = 0u; j < nz; j++) {
            pi_out[i * nz + j] = (float)(P_cur[i * 32u + j] / rs);
        }
    }
}

static void build_curved_grid(uint32_t n, double lo, double hi, double curve,
                              float *out)
{
    for (uint32_t i = 0u; i < n; i++) {
        double t = (double)i / (double)(n - 1u);
        out[i] = (float)(lo + (hi - lo) * pow(t, curve));
    }
}

// ---------------------------------------------------------------------------
// Default Parameter Factories
// ---------------------------------------------------------------------------

static bm_econ_vfi_params make_vfi_p(uint32_t B, uint32_t nk, uint32_t nz)
{
    bm_econ_vfi_params par;
    memset(&par, 0, sizeof par);
    par.batch = B;
    par.n_k = nk;
    par.n_z = nz;
    par.max_iters = 200u;
    par.howard_steps = 15u;
    par.tol = 1e-6f;
    par.flags = BM_ECON_VFI_FLAG_SHARED_MARKOV;
    return par;
}

static bm_econ_egm_params make_egm_p(uint32_t B, uint32_t na, uint32_t nz)
{
    bm_econ_egm_params par;
    memset(&par, 0, sizeof par);
    par.batch = B;
    par.n_a = na;
    par.n_z = nz;
    par.max_iters = 500u;
    par.tol = 1e-6f;
    par.flags = BM_ECON_EGM_FLAG_SHARED_MARKOV;
    return par;
}

static bm_econ_aiyagari_params make_aiy_p(uint32_t B, uint32_t na, uint32_t nz)
{
    bm_econ_aiyagari_params par;
    memset(&par, 0, sizeof par);
    par.batch = B;
    par.n_a = na;
    par.n_z = nz;
    par.mode = BM_ECON_AIYAGARI_EQUILIBRIUM;
    par.max_ge_iters = 32u;
    par.max_egm_iters = 400u;
    par.max_dist_iters = 1500u;
    par.tol_ge = 1e-5f;
    par.tol_egm = 1e-6f;
    par.tol_dist = 1e-6f;
    par.flags = BM_ECON_AIYAGARI_FLAG_SHARED_MARKOV;
    return par;
}

static bm_econ_dsge_qz_params make_dsge_p(uint32_t B, uint32_t N, uint32_t n1,
                                          uint32_t ns, uint32_t H)
{
    bm_econ_dsge_qz_params par;
    memset(&par, 0, sizeof par);
    par.batch = B;
    par.n_vars = N;
    par.n_predet = n1;
    par.n_shocks = ns;
    par.irf_horizon = H;
    par.qz_cutoff = 1.0f;
    return par;
}

static bm_econ_mfg_hjb_params make_mfg_p(uint32_t B, uint32_t na, uint32_t nz)
{
    bm_econ_mfg_hjb_params par;
    memset(&par, 0, sizeof par);
    par.batch = B;
    par.n_a = na;
    par.n_z = nz;
    par.max_hjb_iters = 60u;
    par.max_kfe_iters = 200u;
    par.dt_hjb = 100.0f;
    par.dt_kfe = 50.0f;
    par.tol_hjb = 1e-6f;
    par.tol_kfe = 1e-6f;
    par.flags = BM_ECON_MFG_FLAG_SHARED_MARKOV;
    return par;
}

static bm_econ_walras_params make_wal_p(uint32_t B, uint32_t N, uint32_t H)
{
    bm_econ_walras_params par;
    memset(&par, 0, sizeof par);
    par.batch = B;
    par.n_goods = N;
    par.n_households = H;
    par.max_iters = 80u;
    par.tol = 1e-6f;
    return par;
}

// ---------------------------------------------------------------------------
// 1. Strict Validation Priority (ARG > NONFINITE > RANGE) Across All 6 Pillars
// ---------------------------------------------------------------------------

static void test_validation_all(void)
{
    CHECK(bm_econ_vfi_params_check(NULL) == BM_ERR_ARG, "vfi NULL");
    CHECK(bm_econ_egm_params_check(NULL) == BM_ERR_ARG, "egm NULL");
    CHECK(bm_econ_aiyagari_params_check(NULL) == BM_ERR_ARG, "aiy NULL");
    CHECK(bm_econ_dsge_qz_params_check(NULL) == BM_ERR_ARG, "dsge NULL");
    CHECK(bm_econ_mfg_hjb_params_check(NULL) == BM_ERR_ARG, "mfg NULL");
    CHECK(bm_econ_walras_params_check(NULL) == BM_ERR_ARG, "wal NULL");

    // VFI params
    bm_econ_vfi_params vp = make_vfi_p(2u, 8u, 2u);
    CHECK(bm_econ_vfi_params_check(&vp) == BM_OK, "vfi valid");
    vp.flags = 99u;
    CHECK(bm_econ_vfi_params_check(&vp) == BM_ERR_ARG, "vfi bad flags");
    vp = make_vfi_p(2u, 8u, 2u);
    vp.batch = 0u;
    vp.tol = NAN;
    CHECK(bm_econ_vfi_params_check(&vp) == BM_ERR_NONFINITE,
          "vfi NONFINITE > RANGE");
    vp = make_vfi_p(2u, 2u, 2u);
    CHECK(bm_econ_vfi_params_check(&vp) == BM_ERR_RANGE, "vfi nk < 4");

    // EGM params
    bm_econ_egm_params ep = make_egm_p(2u, 8u, 2u);
    CHECK(bm_econ_egm_params_check(&ep) == BM_OK, "egm valid");
    ep.flags = 8u;
    CHECK(bm_econ_egm_params_check(&ep) == BM_ERR_ARG, "egm bad flags");
    ep = make_egm_p(2u, 8u, 2u);
    ep.n_a = 1u;
    ep.tol = INFINITY;
    CHECK(bm_econ_egm_params_check(&ep) == BM_ERR_NONFINITE,
          "egm NONFINITE > RANGE");
    ep = make_egm_p(2u, 8u, 2u);
    ep.tol = -1e-5f;
    CHECK(bm_econ_egm_params_check(&ep) == BM_ERR_RANGE, "egm neg tol");

    // Aiyagari params
    bm_econ_aiyagari_params ap = make_aiy_p(2u, 8u, 2u);
    CHECK(bm_econ_aiyagari_params_check(&ap) == BM_OK, "aiy valid");
    ap.mode = (bm_econ_aiyagari_mode)9;
    CHECK(bm_econ_aiyagari_params_check(&ap) == BM_ERR_ARG, "aiy bad mode");
    ap = make_aiy_p(2u, 8u, 2u);
    ap.r_lo = 0.05f;
    ap.r_hi = 0.01f;
    CHECK(bm_econ_aiyagari_params_check(&ap) == BM_ERR_RANGE, "aiy r_lo>=r_hi");
    ap.tol_ge = NAN;
    CHECK(bm_econ_aiyagari_params_check(&ap) == BM_ERR_NONFINITE,
          "aiy NONFINITE > RANGE");

    // DSGE params
    bm_econ_dsge_qz_params dp = make_dsge_p(2u, 4u, 2u, 2u, 4u);
    CHECK(bm_econ_dsge_qz_params_check(&dp) == BM_OK, "dsge valid");
    dp.flags = 1u;
    CHECK(bm_econ_dsge_qz_params_check(&dp) == BM_ERR_ARG, "dsge bad flags");
    dp = make_dsge_p(2u, 4u, 4u, 2u, 4u);
    CHECK(bm_econ_dsge_qz_params_check(&dp) == BM_ERR_RANGE, "dsge n1>=N");
    dp.qz_cutoff = NAN;
    CHECK(bm_econ_dsge_qz_params_check(&dp) == BM_ERR_NONFINITE,
          "dsge NONFINITE > RANGE");

    // MFG params
    bm_econ_mfg_hjb_params mp = make_mfg_p(2u, 16u, 2u);
    CHECK(bm_econ_mfg_hjb_params_check(&mp) == BM_OK, "mfg valid");
    mp.flags = 16u;
    CHECK(bm_econ_mfg_hjb_params_check(&mp) == BM_ERR_ARG, "mfg bad flags");
    mp = make_mfg_p(2u, 4u, 2u);
    CHECK(bm_econ_mfg_hjb_params_check(&mp) == BM_ERR_RANGE, "mfg na < 8");
    mp.dt_kfe = NAN;
    CHECK(bm_econ_mfg_hjb_params_check(&mp) == BM_ERR_NONFINITE,
          "mfg NONFINITE > RANGE");

    // Walras params
    bm_econ_walras_params wp = make_wal_p(2u, 4u, 4u);
    CHECK(bm_econ_walras_params_check(&wp) == BM_OK, "wal valid");
    wp.flags = 2u;
    CHECK(bm_econ_walras_params_check(&wp) == BM_ERR_ARG, "wal bad flags");
    wp = make_wal_p(2u, 1u, 4u);
    CHECK(bm_econ_walras_params_check(&wp) == BM_ERR_RANGE, "wal N < 2");
    wp.tol = -INFINITY;
    CHECK(bm_econ_walras_params_check(&wp) == BM_ERR_NONFINITE,
          "wal NONFINITE > RANGE");

    // CPU data validation: overlap -> ARG, simultaneous NaN + range -> NONFINITE
    float kg[4] = {1.0f, 0.5f, 3.0f, 4.0f}; // non-monotone (RANGE)
    float zg[2] = {0.9f, 1.1f};
    float pi[4] = {0.8f, 0.2f, 0.2f, 0.8f};
    float ep_vfi[4] = {0.95f, 1.0f, 0.36f, NAN}; // NaN beats RANGE!
    float vo[8], pk[8];
    bm_econ_vfi_params vp1 = make_vfi_p(1u, 4u, 2u);
    CHECK(bm_cpu_econ_vfi_f32(kg, zg, pi, ep_vfi, vo, vo, pk, NULL, NULL, NULL,
                              &vp1, NULL) == BM_ERR_ARG,
          "vfi overlap ARG");
    CHECK(bm_cpu_econ_vfi_f32(kg, zg, pi, ep_vfi, NULL, vo, pk, NULL, NULL,
                              NULL, &vp1, NULL) == BM_ERR_NONFINITE,
          "vfi data NONFINITE > RANGE");
    ep_vfi[3] = 0.1f;
    CHECK(bm_cpu_econ_vfi_f32(kg, zg, pi, ep_vfi, NULL, vo, pk, NULL, NULL,
                              NULL, &vp1, NULL) == BM_ERR_RANGE,
          "vfi data non-monotone RANGE");

    // Walras data NONFINITE > RANGE
    bm_econ_walras_params wp1 = make_wal_p(1u, 2u, 2u);
    float wal_a[4] = {-1.0f, 1.0f, 0.5f, 0.5f}; // RANGE
    float wal_e[4] = {1.0f, 1.0f, 1.0f, NAN};   // NONFINITE
    float wal_s[2] = {1.0f, 1.0f};
    float wal_p[2], wal_z[2];
    CHECK(bm_cpu_econ_walras_f32(wal_a, wal_e, wal_s, wal_p, wal_p, wal_z, NULL,
                                 &wp1, NULL) == BM_ERR_ARG,
          "wal overlap ARG");
    CHECK(bm_cpu_econ_walras_f32(wal_a, wal_e, wal_s, NULL, wal_p, wal_z, NULL,
                                 &wp1, NULL) == BM_ERR_NONFINITE,
          "wal data NONFINITE > RANGE");
    wal_e[3] = 1.0f;
    CHECK(bm_cpu_econ_walras_f32(wal_a, wal_e, wal_s, NULL, wal_p, wal_z, NULL,
                                 &wp1, NULL) == BM_ERR_RANGE,
          "wal data neg alpha RANGE");
}

// ---------------------------------------------------------------------------
// 2. Pillar 1: VFI Brock-Mirman Closed Form, Contraction, Double Ref & 1T==10T
// ---------------------------------------------------------------------------

static void solve_vfi_double_ref(const float *k_grid, const float *z_grid,
                                 const float *pi, const float *ep, uint32_t nk,
                                 uint32_t nz, uint32_t max_it, uint32_t howard,
                                 double tol, float *v_out, float *pk_out)
{
    double beta = ep[0], gamma = ep[1], alpha = ep[2], delta = ep[3];
    double *V = (double *)calloc((size_t)nz * nk, sizeof(double));
    double *Vn = (double *)calloc((size_t)nz * nk, sizeof(double));
    double *EV = (double *)calloc((size_t)nz * nk, sizeof(double));
    double *k_pow = (double *)malloc(nk * sizeof(double));
    uint32_t *pol = (uint32_t *)calloc((size_t)nz * nk, sizeof(uint32_t));
    for (uint32_t i = 0u; i < nk; i++) k_pow[i] = pow((double)k_grid[i], alpha);

    for (uint32_t iz = 0u; iz < nz; iz++) {
        for (uint32_t i = 0u; i < nk; i++) {
            double c0 = (double)z_grid[iz] * k_pow[i] - delta * (double)k_grid[i];
            if (c0 < 1e-6) c0 = 1e-6;
            double u0 = fabs(gamma - 1.0) < 1e-6
                            ? log(c0)
                            : (pow(c0, 1.0 - gamma) - 1.0) / (1.0 - gamma);
            V[iz * nk + i] = u0 / (1.0 - beta);
        }
    }

    for (uint32_t it = 0u; it < max_it; it++) {
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t j = 0u; j < nk; j++) {
                double acc = 0.0;
                for (uint32_t zp = 0u; zp < nz; zp++) {
                    acc += (double)pi[iz * nz + zp] * V[zp * nk + j];
                }
                EV[iz * nk + j] = acc;
            }
        }
        double diff = 0.0;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            double zv = (double)z_grid[iz];
            for (uint32_t i = 0u; i < nk; i++) {
                double res = zv * k_pow[i] + (1.0 - delta) * (double)k_grid[i];
                double best = -1e300;
                uint32_t bj = 0u;
                for (uint32_t j = 0u; j < nk; j++) {
                    double c = res - (double)k_grid[j];
                    if (c <= 0.0) break;
                    double u = fabs(gamma - 1.0) < 1e-6
                                   ? log(c)
                                   : (pow(c, 1.0 - gamma) - 1.0) / (1.0 - gamma);
                    double val = u + beta * EV[iz * nk + j];
                    if (val > best) {
                        best = val;
                        bj = j;
                    }
                }
                Vn[iz * nk + i] = best;
                pol[iz * nk + i] = bj;
                double d = fabs(best - V[iz * nk + i]);
                if (d > diff) diff = d;
            }
        }
        memcpy(V, Vn, (size_t)nz * nk * sizeof(double));
        if (diff <= tol) break;
        for (uint32_t h = 0u; h < howard; h++) {
            for (uint32_t iz = 0u; iz < nz; iz++) {
                double zv = (double)z_grid[iz];
                for (uint32_t i = 0u; i < nk; i++) {
                    uint32_t j = pol[iz * nk + i];
                    double c = zv * k_pow[i] + (1.0 - delta) * (double)k_grid[i] -
                               (double)k_grid[j];
                    double u = fabs(gamma - 1.0) < 1e-6
                                   ? log(c)
                                   : (pow(c, 1.0 - gamma) - 1.0) / (1.0 - gamma);
                    double ev = 0.0;
                    for (uint32_t zp = 0u; zp < nz; zp++) {
                        ev += (double)pi[iz * nz + zp] * V[zp * nk + j];
                    }
                    Vn[iz * nk + i] = u + beta * ev;
                }
            }
            memcpy(V, Vn, (size_t)nz * nk * sizeof(double));
        }
    }
    for (size_t i = 0u; i < (size_t)nz * nk; i++) {
        v_out[i] = (float)V[i];
        pk_out[i] = k_grid[pol[i]];
    }
    free(V); free(Vn); free(EV); free(k_pow); free(pol);
}

static void test_cpu_vfi_proofs(void)
{
    // A. Analytical Brock-Mirman closed form (gamma = 1, delta = 1)
    uint32_t nk = 256u, nz = 5u;
    float *kg = (float *)malloc(nk * sizeof(float));
    float zg[5], pi[25];
    build_rouwenhorst(nz, 0.85, 0.12, zg, pi);
    double alpha = 0.36, beta = 0.90;
    double k_ss = pow(alpha * beta, 1.0 / (1.0 - alpha));
    build_curved_grid(nk, 0.20 * k_ss, 3.0 * k_ss, 1.4, kg);

    float ep_bm[4] = {(float)beta, 1.0f, (float)alpha, 1.0f};
    bm_econ_vfi_params vp = make_vfi_p(1u, nk, nz);
    vp.max_iters = 250u;
    vp.howard_steps = 20u;
    vp.tol = 1e-6f;

    float *v_bm = (float *)malloc(nz * nk * sizeof(float));
    float *pk_bm = (float *)malloc(nz * nk * sizeof(float));
    float *pc_bm = (float *)malloc(nz * nk * sizeof(float));
    uint32_t *pidx = (uint32_t *)malloc(nz * nk * sizeof(uint32_t));
    float resid[1] = {0.0f};
    bm_econ_info info;
    CHECK(bm_cpu_econ_vfi_f32(kg, zg, pi, ep_bm, NULL, v_bm, pk_bm, pidx, pc_bm,
                              resid, &vp, &info) == BM_OK,
          "vfi Brock-Mirman status");
    CHECK(resid[0] < 1e-5f, "vfi Brock-Mirman Bellman residual %.2e", resid[0]);

    // Closed-form V*(k, z) = A + B log(k) + C(z), where (I - beta Pi) C = log(z)/(1 - alpha*beta)
    double B_bm = alpha / (1.0 - alpha * beta);
    double A_bm = (log(1.0 - alpha * beta) +
                   (alpha * beta / (1.0 - alpha * beta)) * log(alpha * beta)) /
                  (1.0 - beta);
    double C_bm[5] = {0.0};
    for (int it = 0; it < 400; it++) {
        double Cn[5];
        for (uint32_t iz = 0u; iz < nz; iz++) {
            double ev = 0.0;
            for (uint32_t zp = 0u; zp < nz; zp++) ev += pi[iz * nz + zp] * C_bm[zp];
            Cn[iz] = (log((double)zg[iz]) / (1.0 - alpha * beta)) + beta * ev;
        }
        memcpy(C_bm, Cn, sizeof C_bm);
    }
    double max_v_rel = 0.0, max_k_rel = 0.0;
    for (uint32_t iz = 0u; iz < nz; iz++) {
        for (uint32_t i = 0u; i < nk; i++) {
            double v_ex = A_bm + B_bm * log((double)kg[i]) + C_bm[iz];
            double k_ex = alpha * beta * (double)zg[iz] * pow((double)kg[i], alpha);
            double vr = fabs((double)v_bm[iz * nk + i] - v_ex) / (1.0 + fabs(v_ex));
            double kr = fabs((double)pk_bm[iz * nk + i] - k_ex) / (double)kg[nk - 1u];
            if (vr > max_v_rel) max_v_rel = vr;
            if (kr > max_k_rel) max_k_rel = kr;
        }
    }
    CHECK(max_v_rel < 1e-3, "Brock-Mirman V* rel err %.2e", max_v_rel);
    CHECK(max_k_rel < 1e-2, "Brock-Mirman k'* rel err %.2e", max_k_rel);

    // B. Contraction Mapping Theorem: ||T(V1) - T(V2)||_inf <= beta * ||V1 - V2||_inf
    float *v_in1 = (float *)malloc(nz * nk * sizeof(float));
    float *v_in2 = (float *)malloc(nz * nk * sizeof(float));
    float *tv1 = (float *)malloc(nz * nk * sizeof(float));
    float *tv2 = (float *)malloc(nz * nk * sizeof(float));
    uint32_t seed = 18301u;
    double in_inf = 0.0;
    for (size_t i = 0u; i < (size_t)nz * nk; i++) {
        v_in1[i] = v_bm[i] + 0.4f * (rng_u01(&seed) - 0.5f);
        v_in2[i] = v_bm[i] + 1.2f * (rng_u01(&seed) - 0.5f);
        double d = fabs((double)v_in1[i] - (double)v_in2[i]);
        if (d > in_inf) in_inf = d;
    }
    bm_econ_vfi_params vp_1step = make_vfi_p(1u, nk, nz);
    vp_1step.max_iters = 1u;
    vp_1step.howard_steps = 0u;
    vp_1step.flags |= BM_ECON_VFI_FLAG_FIXED_ITERS;
    CHECK(bm_cpu_econ_vfi_f32(kg, zg, pi, ep_bm, v_in1, tv1, pk_bm, NULL, NULL,
                              NULL, &vp_1step, NULL) == BM_OK,
          "vfi T(V1)");
    CHECK(bm_cpu_econ_vfi_f32(kg, zg, pi, ep_bm, v_in2, tv2, pk_bm, NULL, NULL,
                              NULL, &vp_1step, NULL) == BM_OK,
          "vfi T(V2)");
    double out_inf = max_abs_diff(tv1, tv2, (size_t)nz * nk);
    CHECK(out_inf <= beta * in_inf + 1e-5,
          "Bellman contraction %.6f <= %.6f", out_inf, beta * in_inf);

    // C. Pure-double reference + 1T == 10T parity across CRRA gammas (1, 1.0002, 2, 3)
    uint32_t B = 8u, nks = 64u, nzs = 3u;
    float *kgs = (float *)malloc(nks * sizeof(float));
    float zgs[3], pis[9];
    build_rouwenhorst(nzs, 0.90, 0.15, zgs, pis);
    build_curved_grid(nks, 0.8, 12.0, 1.3, kgs);
    float ep_b[32];
    const float gams[4] = {1.0f, 1.0002f, 2.0f, 3.0f};
    for (uint32_t b = 0u; b < B; b++) {
        ep_b[b * 4u + 0u] = 0.92f + 0.005f * (float)(b % 4u);
        ep_b[b * 4u + 1u] = gams[b % 4u];
        ep_b[b * 4u + 2u] = 0.34f + 0.01f * (float)(b % 3u);
        ep_b[b * 4u + 3u] = 0.08f + 0.02f * (float)(b % 2u);
    }
    bm_econ_vfi_params vps = make_vfi_p(B, nks, nzs);
    vps.max_iters = 200u;
    vps.howard_steps = 12u;
    size_t tot = (size_t)B * nzs * nks;
    float *v1t = (float *)malloc(tot * sizeof(float));
    float *pk1t = (float *)malloc(tot * sizeof(float));
    float *v10t = (float *)malloc(tot * sizeof(float));
    float *pk10t = (float *)malloc(tot * sizeof(float));
    float *vref = (float *)malloc(tot * sizeof(float));
    float *pkref = (float *)malloc(tot * sizeof(float));
    vps.threads = 1u;
    CHECK(bm_cpu_econ_vfi_f32(kgs, zgs, pis, ep_b, NULL, v1t, pk1t, NULL, NULL,
                              NULL, &vps, NULL) == BM_OK,
          "vfi 1T");
    vps.threads = 0u;
    CHECK(bm_cpu_econ_vfi_f32(kgs, zgs, pis, ep_b, NULL, v10t, pk10t, NULL,
                              NULL, NULL, &vps, NULL) == BM_OK,
          "vfi 10T");
    for (uint32_t b = 0u; b < B; b++) {
        solve_vfi_double_ref(kgs, zgs, pis, ep_b + b * 4u, nks, nzs, 200u, 12u,
                             1e-6, vref + (size_t)b * nzs * nks,
                             pkref + (size_t)b * nzs * nks);
    }
    CHECK(rel_l2(v1t, v10t, tot) < 1e-6, "vfi 1T==10T V %.2e",
          rel_l2(v1t, v10t, tot));
    CHECK(rel_l2(v10t, vref, tot) < 1e-5, "vfi vs double ref V %.2e",
          rel_l2(v10t, vref, tot));

    free(kg); free(v_bm); free(pk_bm); free(pc_bm); free(pidx);
    free(v_in1); free(v_in2); free(tv1); free(tv2);
    free(kgs); free(v1t); free(pk1t); free(v10t); free(pk10t);
    free(vref); free(pkref);
}

// ---------------------------------------------------------------------------
// 3. Pillar 2: Carroll EGM Analytical PIH, Euler Residual, Double Ref & 1T==10T
// ---------------------------------------------------------------------------

static void solve_egm_double_ref(const float *a_grid, const float *z_grid,
                                 const float *pi, const float *ep, uint32_t na,
                                 uint32_t nz, uint32_t max_it, double tol,
                                 float *c_out, float *ap_out)
{
    double beta = ep[0], gamma = ep[1], r = ep[2], w = ep[3];
    double op_r = 1.0 + r, br = beta * op_r, a_min = a_grid[0], a_max = a_grid[na - 1u];
    double *C = (double *)malloc((size_t)nz * na * sizeof(double));
    double *Cn = (double *)malloc((size_t)nz * na * sizeof(double));
    double *mu = (double *)malloc((size_t)nz * na * sizeof(double));
    double *ae = (double *)malloc(na * sizeof(double));
    double *ce = (double *)malloc(na * sizeof(double));

    for (uint32_t iz = 0u; iz < nz; iz++) {
        double y = w * (double)z_grid[iz];
        for (uint32_t i = 0u; i < na; i++) {
            double c0 = r * (double)a_grid[i] + y;
            if (c0 < 1e-4) c0 = 1e-4;
            C[iz * na + i] = c0;
        }
    }
    for (uint32_t it = 0u; it < max_it; it++) {
        for (size_t i = 0u; i < (size_t)nz * na; i++) {
            mu[i] = pow(C[i], -gamma);
        }
        double diff = 0.0;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            double y = w * (double)z_grid[iz];
            for (uint32_t j = 0u; j < na; j++) {
                double emu = 0.0;
                for (uint32_t zp = 0u; zp < nz; zp++) {
                    emu += (double)pi[iz * nz + zp] * mu[zp * na + j];
                }
                double c_val = pow(br * emu, -1.0 / gamma);
                ce[j] = c_val;
                ae[j] = (c_val + (double)a_grid[j] - y) / op_r;
            }
            uint32_t k = 0u;
            for (uint32_t i = 0u; i < na; i++) {
                double ai = (double)a_grid[i];
                double ci;
                if (ai <= ae[0]) {
                    ci = op_r * ai + y - a_min;
                } else if (ai >= ae[na - 1u]) {
                    ci = op_r * ai + y - a_max;
                } else {
                    while (k + 2u < na && ae[k + 1u] < ai) k++;
                    double t = (ai - ae[k]) / fmax(ae[k + 1u] - ae[k], 1e-15);
                    ci = ce[k] + t * (ce[k + 1u] - ce[k]);
                }
                double c_hi = op_r * ai + y - a_min;
                double c_lo = op_r * ai + y - a_max;
                if (c_lo < 1e-12) c_lo = 1e-12;
                if (ci > c_hi) ci = c_hi;
                if (ci < c_lo) ci = c_lo;
                double d = fabs(ci - C[iz * na + i]) / (1.0 + fabs(C[iz * na + i]));
                if (d > diff) diff = d;
                Cn[iz * na + i] = ci;
            }
        }
        memcpy(C, Cn, (size_t)nz * na * sizeof(double));
        if (diff <= tol) break;
    }
    for (uint32_t iz = 0u; iz < nz; iz++) {
        double y = w * (double)z_grid[iz];
        for (uint32_t i = 0u; i < na; i++) {
            double c = C[iz * na + i];
            double ap = op_r * (double)a_grid[i] + y - c;
            if (ap < a_min) ap = a_min;
            if (ap > a_max) ap = a_max;
            c_out[iz * na + i] = (float)c;
            ap_out[iz * na + i] = (float)ap;
        }
    }
    free(C); free(Cn); free(mu); free(ae); free(ce);
}

static void test_cpu_egm_proofs(void)
{
    // A. Analytical Permanent-Income Hypothesis: beta*(1+r) = 1, certainty z=1
    // Exact flat optimal path: c*(a) = r*a + w, a'(a) = a!
    uint32_t na = 128u;
    float *ag = (float *)malloc(na * sizeof(float));
    build_curved_grid(na, 0.0, 40.0, 1.5, ag);
    float z1[1] = {1.0f}, pi1[1] = {1.0f};
    double r_pih = 0.04, beta_pih = 1.0 / (1.0 + r_pih), w_pih = 1.0;
    float ep_pih[4] = {(float)beta_pih, 2.0f, (float)r_pih, (float)w_pih};
    bm_econ_egm_params ep = make_egm_p(1u, na, 1u);
    ep.max_iters = 800u;
    ep.tol = 1e-7f;
    float *c_pih = (float *)malloc(na * sizeof(float));
    float *ap_pih = (float *)malloc(na * sizeof(float));
    float eu_pih[1] = {0.0f};
    CHECK(bm_cpu_econ_egm_f32(ag, z1, pi1, ep_pih, NULL, c_pih, ap_pih, eu_pih,
                              &ep, NULL) == BM_OK,
          "egm PIH status");
    double max_pih_err = 0.0;
    for (uint32_t i = 0u; i < na; i++) {
        double c_ex = r_pih * (double)ag[i] + w_pih;
        double err = fabs((double)c_pih[i] - c_ex) / c_ex;
        if (err > max_pih_err) max_pih_err = err;
    }
    CHECK(max_pih_err < 1e-4, "egm PIH exact flat consumption err=%.2e",
          max_pih_err);
    CHECK(eu_pih[0] < 1e-5f, "egm PIH Euler resid=%.2e", eu_pih[0]);

    // B. Incomplete markets with binding borrowing constraint, double ref & 1T==10T
    uint32_t B = 8u, nas = 192u, nzs = 5u;
    float *ags = (float *)malloc(nas * sizeof(float));
    build_curved_grid(nas, -0.5, 30.0, 1.8, ags);
    float zgs[5], pis[25];
    build_rouwenhorst(nzs, 0.90, 0.25, zgs, pis);
    float ep_b[32];
    const float gams[4] = {1.0f, 1.5f, 2.0f, 3.0f};
    for (uint32_t b = 0u; b < B; b++) {
        ep_b[b * 4u + 0u] = 0.94f + 0.004f * (float)(b % 4u);
        ep_b[b * 4u + 1u] = gams[b % 4u];
        ep_b[b * 4u + 2u] = 0.025f + 0.003f * (float)(b % 3u);
        ep_b[b * 4u + 3u] = 1.0f + 0.1f * (float)(b % 2u);
    }
    bm_econ_egm_params eps = make_egm_p(B, nas, nzs);
    eps.max_iters = 600u;
    eps.tol = 1e-7f;
    size_t tot = (size_t)B * nzs * nas;
    float *c1t = (float *)malloc(tot * sizeof(float));
    float *ap1t = (float *)malloc(tot * sizeof(float));
    float *c10t = (float *)malloc(tot * sizeof(float));
    float *ap10t = (float *)malloc(tot * sizeof(float));
    float *cref = (float *)malloc(tot * sizeof(float));
    float *apref = (float *)malloc(tot * sizeof(float));
    float eu[8];
    eps.threads = 1u;
    CHECK(bm_cpu_econ_egm_f32(ags, zgs, pis, ep_b, NULL, c1t, ap1t, eu, &eps,
                              NULL) == BM_OK,
          "egm 1T");
    eps.threads = 0u;
    CHECK(bm_cpu_econ_egm_f32(ags, zgs, pis, ep_b, NULL, c10t, ap10t, eu, &eps,
                              NULL) == BM_OK,
          "egm 10T");
    for (uint32_t b = 0u; b < B; b++) {
        CHECK(eu[b] < 1e-5f, "egm b=%u Euler resid %.2e", b, eu[b]);
        solve_egm_double_ref(ags, zgs, pis, ep_b + b * 4u, nas, nzs, 600u, 1e-7,
                             cref + (size_t)b * nzs * nas,
                             apref + (size_t)b * nzs * nas);
    }
    int constr_ok = 1;
    for (size_t i = 0u; i < tot; i++) {
        if (!(c10t[i] > 0.0f) || ap10t[i] < ags[0] - 1e-5f) constr_ok = 0;
    }
    CHECK(constr_ok, "egm strict c > 0 and a' >= a_min");
    CHECK(rel_l2(c1t, c10t, tot) < 1e-6, "egm 1T==10T %.2e",
          rel_l2(c1t, c10t, tot));
    CHECK(rel_l2(c10t, cref, tot) < 1e-5, "egm vs double ref c %.2e",
          rel_l2(c10t, cref, tot));
    CHECK(rel_l2(ap10t, apref, tot) < 1e-5, "egm vs double ref a' %.2e",
          rel_l2(ap10t, apref, tot));

    free(ag); free(c_pih); free(ap_pih);
    free(ags); free(c1t); free(ap1t); free(c10t); free(ap10t);
    free(cref); free(apref);
}

// ---------------------------------------------------------------------------
// 4. Pillar 3: Aiyagari Precautionary Savings, Complete-Markets Limit & Young
// ---------------------------------------------------------------------------

static void build_aiyagari_sample(uint32_t B, uint32_t na, uint32_t nz,
                                  float *ag, float *zg, float *pi, float *ep)
{
    build_curved_grid(na, 0.0, 50.0, 2.0, ag);
    build_rouwenhorst(nz, 0.90, 0.25, zg, pi);
    for (uint32_t b = 0u; b < B; b++) {
        ep[b * 5u + 0u] = 0.95f + 0.002f * (float)(b % 4u); // beta
        ep[b * 5u + 1u] = 1.5f + 0.5f * (float)(b % 3u);    // gamma
        ep[b * 5u + 2u] = 0.36f;                            // alpha
        ep[b * 5u + 3u] = 0.08f;                            // delta
        ep[b * 5u + 4u] = 1.0f + 0.05f * (float)(b % 2u);   // tfp_a
    }
}

static void test_cpu_aiyagari_proofs(void)
{
    uint32_t na = 128u, nz = 5u;
    float *ag = (float *)malloc(na * sizeof(float));
    build_curved_grid(na, 0.0, 60.0, 2.0, ag);

    // A. Complete-markets limit (sigma_z -> 0) vs Precautionary Savings Theorem (sigma_z > 0)
    float zg_cm[5], pi_cm[25], zg_lo[5], pi_lo[25], zg_hi[5], pi_hi[25];
    build_rouwenhorst(nz, 0.90, 1e-4, zg_cm, pi_cm);
    build_rouwenhorst(nz, 0.90, 0.20, zg_lo, pi_lo);
    build_rouwenhorst(nz, 0.90, 0.40, zg_hi, pi_hi);

    float ep1[5] = {0.96f, 2.0f, 0.36f, 0.08f, 1.0f};
    double r_cm_exact = 1.0 / 0.96 - 1.0; // 0.0416667

    bm_econ_aiyagari_params ap = make_aiy_p(1u, na, nz);
    ap.max_ge_iters = 40u;
    ap.max_egm_iters = 500u;
    ap.max_dist_iters = 6000u;
    ap.tol_ge = 1e-5f;
    ap.tol_egm = 1e-6f;
    ap.tol_dist = 1e-8f;

    float *g_cm = (float *)malloc(nz * na * sizeof(float));
    float *g_lo = (float *)malloc(nz * na * sizeof(float));
    float *g_hi = (float *)malloc(nz * na * sizeof(float));
    float *c_lo = (float *)malloc(nz * na * sizeof(float));
    float *ap_lo = (float *)malloc(nz * na * sizeof(float));
    float eq_cm[4], eq_lo[4], eq_hi[4], rs_cm[2], rs_lo[2], rs_hi[2];

    CHECK(bm_cpu_econ_aiyagari_f32(ag, zg_cm, pi_cm, ep1, NULL, g_cm, NULL,
                                   NULL, eq_cm, rs_cm, &ap, NULL) == BM_OK,
          "aiy complete-markets status");
    CHECK(bm_cpu_econ_aiyagari_f32(ag, zg_lo, pi_lo, ep1, NULL, g_lo, c_lo,
                                   ap_lo, eq_lo, rs_lo, &ap, NULL) == BM_OK,
          "aiy low-risk status");
    CHECK(bm_cpu_econ_aiyagari_f32(ag, zg_hi, pi_hi, ep1, NULL, g_hi, NULL,
                                   NULL, eq_hi, rs_hi, &ap, NULL) == BM_OK,
          "aiy high-risk status");

    // Check probability conservation & non-negativity & Gini bounds
    double sum_g = 0.0;
    int nonneg = 1;
    for (size_t i = 0u; i < (size_t)nz * na; i++) {
        if (g_lo[i] < 0.0f) nonneg = 0;
        sum_g += (double)g_lo[i];
    }
    CHECK(nonneg && fabs(sum_g - 1.0) < 1e-6,
          "aiy sum(g)=%.8f nonneg=%d", sum_g, nonneg);
    CHECK(rs_lo[0] < 1e-4f && rs_lo[1] < 1e-5f,
          "aiy resid ge=%.2e dist=%.2e", rs_lo[0], rs_lo[1]);
    CHECK(eq_lo[3] >= 0.0f && eq_lo[3] <= 1.0f, "aiy Gini=%.4f", eq_lo[3]);

    // Complete-markets limit r* -> 1/beta - 1 and Precautionary Savings r*(hi) < r*(lo) < 1/beta - 1
    CHECK(fabs((double)eq_cm[0] - r_cm_exact) < 2e-3,
          "aiy complete-markets r*=%.5f vs 1/beta-1=%.5f", eq_cm[0], r_cm_exact);
    CHECK((double)eq_lo[0] < r_cm_exact - 1e-4,
          "aiy precautionary savings r_lo=%.5f < %.5f", eq_lo[0], r_cm_exact);
    CHECK(eq_hi[0] < eq_lo[0],
          "aiy higher risk lowers r*: r_hi=%.5f < r_lo=%.5f", eq_hi[0], eq_lo[0]);

    // B. Independent Young lottery fixed-point check + DISTRIBUTION mode (monotone + non-monotone)
    bm_econ_aiyagari_params ap_d = make_aiy_p(1u, na, nz);
    ap_d.mode = BM_ECON_AIYAGARI_DISTRIBUTION;
    ap_d.max_dist_iters = 6000u;
    ap_d.tol_dist = 1e-8f;
    float *g_dist = (float *)malloc(nz * na * sizeof(float));
    float eq_d[4], rs_d[2];
    CHECK(bm_cpu_econ_aiyagari_f32(ag, NULL, pi_lo, NULL, ap_lo, g_dist, NULL,
                                   NULL, eq_d, rs_d, &ap_d, NULL) == BM_OK,
          "aiy DISTRIBUTION mode");
    CHECK(rel_l2(g_dist, g_lo, (size_t)nz * na) < 1e-5,
          "aiy DISTRIBUTION == EQUILIBRIUM g %.2e",
          rel_l2(g_dist, g_lo, (size_t)nz * na));
    CHECK(rs_d[1] < 1e-5f, "aiy DISTRIBUTION ||T*g-g||_1=%.2e", rs_d[1]);

    // Non-monotone policy in DISTRIBUTION mode
    float *ap_nm = (float *)malloc(nz * na * sizeof(float));
    for (uint32_t iz = 0u; iz < nz; iz++) {
        for (uint32_t i = 0u; i < na; i++) {
            double val = 0.5 * (double)ag[i] + 2.0 * (double)(iz + 1u) +
                         1.5 * sin(0.3 * (double)i);
            if (val < (double)ag[0]) val = (double)ag[0];
            if (val > (double)ag[na - 1u]) val = (double)ag[na - 1u];
            ap_nm[iz * na + i] = (float)val;
        }
    }
    CHECK(bm_cpu_econ_aiyagari_f32(ag, NULL, pi_lo, NULL, ap_nm, g_dist, NULL,
                                   NULL, eq_d, rs_d, &ap_d, NULL) == BM_OK,
          "aiy non-monotone DISTRIBUTION");
    double sum_nm = 0.0;
    for (size_t i = 0u; i < (size_t)nz * na; i++) sum_nm += (double)g_dist[i];
    CHECK(fabs(sum_nm - 1.0) < 1e-6 && rs_d[1] < 1e-5f,
          "aiy non-monotone sum=%.8f l1=%.2e", sum_nm, rs_d[1]);

    // C. 1T == 10T batch parity
    uint32_t B = 6u, nas = 64u, nzs = 5u;
    float *ags = (float *)malloc(nas * sizeof(float));
    float zgs[5], pis[25], ep_b[30];
    build_aiyagari_sample(B, nas, nzs, ags, zgs, pis, ep_b);
    bm_econ_aiyagari_params aps = make_aiy_p(B, nas, nzs);
    size_t tot = (size_t)B * nzs * nas;
    float *g1t = (float *)malloc(tot * sizeof(float));
    float *g10t = (float *)malloc(tot * sizeof(float));
    float eq1t[24], eq10t[24];
    aps.threads = 1u;
    CHECK(bm_cpu_econ_aiyagari_f32(ags, zgs, pis, ep_b, NULL, g1t, NULL, NULL,
                                   eq1t, NULL, &aps, NULL) == BM_OK,
          "aiy 1T");
    aps.threads = 0u;
    CHECK(bm_cpu_econ_aiyagari_f32(ags, zgs, pis, ep_b, NULL, g10t, NULL, NULL,
                                   eq10t, NULL, &aps, NULL) == BM_OK,
          "aiy 10T");
    CHECK(rel_l2(g1t, g10t, tot) < 1e-6 && rel_l2(eq1t, eq10t, B * 4u) < 1e-6,
          "aiy 1T==10T g=%.2e eq=%.2e", rel_l2(g1t, g10t, tot),
          rel_l2(eq1t, eq10t, B * 4u));

    free(ag); free(g_cm); free(g_lo); free(g_hi); free(c_lo); free(ap_lo);
    free(g_dist); free(ap_nm); free(ags); free(g1t); free(g10t);
}

// ---------------------------------------------------------------------------
// 5. Pillar 4: DSGE Klein QZ — Taylor Principle, Complex 2x2 Swaps, Lyapunov
// ---------------------------------------------------------------------------

// Canonical 3-equation New Keynesian model in state x_t = [a_t, v_t, y_t, pi_t]^T:
//   a_{t+1} = rho_a a_t + eps_a
//   v_{t+1} = rho_v v_t + eps_v
//   E_t[y_{t+1}] + (1/sigma) E_t[pi_{t+1}] = (1 + phi_y/sigma) y_t + (phi_pi/sigma) pi_t + (1/sigma) v_t - ((1-rho_a)/sigma) a_t
//   beta E_t[pi_{t+1}] = -kappa y_t + pi_t
// Taylor Principle: determinate iff phi_pi + ((1 - beta) / kappa) * phi_y > 1.
static void fill_nk_3eq(float *A, float *B, float *C, double beta, double sigma,
                        double kappa, double phi_pi, double phi_y,
                        double rho_a, double rho_v)
{
    memset(A, 0, 16u * sizeof(float));
    memset(B, 0, 16u * sizeof(float));
    memset(C, 0, 8u * sizeof(float));
    // Row 0: a_{t+1} = rho_a a_t + eps_a
    A[0 * 4 + 0] = 1.0f;
    B[0 * 4 + 0] = (float)rho_a;
    C[0 * 2 + 0] = 0.01f;
    // Row 1: v_{t+1} = rho_v v_t + eps_v
    A[1 * 4 + 1] = 1.0f;
    B[1 * 4 + 1] = (float)rho_v;
    C[1 * 2 + 1] = 0.005f;
    // Row 2: IS + Taylor rule
    A[2 * 4 + 2] = 1.0f;
    A[2 * 4 + 3] = (float)(1.0 / sigma);
    B[2 * 4 + 0] = (float)(-(1.0 - rho_a) / sigma);
    B[2 * 4 + 1] = (float)(1.0 / sigma);
    B[2 * 4 + 2] = (float)(1.0 + phi_y / sigma);
    B[2 * 4 + 3] = (float)(phi_pi / sigma);
    // Row 3: NKPC
    A[3 * 4 + 3] = (float)beta;
    B[3 * 4 + 2] = (float)(-kappa);
    B[3 * 4 + 3] = 1.0f;
}

// Construct a well-conditioned N x N DSGE pencil A E[x_{t+1}] = B x_t + C eps_t
// with exact known generalized eigenvalues (including complex-conjugate 2x2
// stable AND unstable pairs) conjugated by random orthogonal U, V!
static void build_dsge_pencil(uint32_t N, uint32_t n1, uint32_t ns,
                              uint32_t n_stable_want, int with_complex,
                              uint32_t *rng, float *A_out, float *B_out,
                              float *C_out)
{
    double S0[32 * 32], T0[32 * 32], U[32 * 32], V[32 * 32];
    memset(S0, 0, sizeof S0);
    memset(T0, 0, sizeof T0);
    memset(U, 0, sizeof U);
    memset(V, 0, sizeof V);
    for (uint32_t i = 0u; i < N; i++) {
        // Row-permuted U guarantees dense non-triangular (A, B) forcing full
        // 1x1, 1x2, 2x1, and 2x2 QZ block swaps while keeping Z_11 well-conditioned!
        uint32_t ui = (i + n1) % N;
        U[ui * N + i] = 1.0;
        V[i * N + i] = 1.0;
    }
    uint32_t n_unstab = N - n_stable_want;
    uint32_t pos = 0u;
    for (uint32_t s = 0u; s < n_stable_want;) {
        if (with_complex && s + 1u < n_stable_want && (s % 2u == 0u)) {
            double r = 0.55 + 0.25 * (double)rng_u01(rng);
            double th = 0.45 + 0.50 * (double)rng_u01(rng);
            S0[pos * N + pos] = 1.0;
            S0[(pos + 1u) * N + pos + 1u] = 1.0;
            T0[pos * N + pos] = r * cos(th);
            T0[pos * N + pos + 1u] = r * sin(th);
            T0[(pos + 1u) * N + pos] = -r * sin(th);
            T0[(pos + 1u) * N + pos + 1u] = r * cos(th);
            pos += 2u;
            s += 2u;
        } else {
            double r = 0.35 + 0.45 * (double)rng_u01(rng);
            S0[pos * N + pos] = 0.9 + 0.2 * (double)rng_u01(rng);
            T0[pos * N + pos] = r * S0[pos * N + pos];
            pos += 1u;
            s += 1u;
        }
    }
    for (uint32_t u = 0u; u < n_unstab;) {
        if (with_complex && u + 1u < n_unstab && (u % 2u == 0u)) {
            double r = 1.25 + 0.35 * (double)rng_u01(rng);
            double th = 0.55 + 0.40 * (double)rng_u01(rng);
            S0[pos * N + pos] = 1.0;
            S0[(pos + 1u) * N + pos + 1u] = 1.0;
            T0[pos * N + pos] = r * cos(th);
            T0[pos * N + pos + 1u] = r * sin(th);
            T0[(pos + 1u) * N + pos] = -r * sin(th);
            T0[(pos + 1u) * N + pos + 1u] = r * cos(th);
            pos += 2u;
            u += 2u;
        } else {
            double r = 1.20 + 0.60 * (double)rng_u01(rng);
            S0[pos * N + pos] = 0.9 + 0.2 * (double)rng_u01(rng);
            T0[pos * N + pos] = r * S0[pos * N + pos];
            pos += 1u;
            u += 1u;
        }
    }
    // Add modest upper-triangular coupling
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = i + 2u; j < N; j++) {
            S0[i * N + j] = 0.08 * ((double)rng_u01(rng) - 0.5);
            T0[i * N + j] = 0.08 * ((double)rng_u01(rng) - 0.5);
        }
    }
    // Apply random Givens rotations to U and V (keeping Z_11 well-conditioned!)
    for (uint32_t rot = 0u; rot < 2u * N; rot++) {
        uint32_t i = rng_next(rng) % N;
        uint32_t j = (i + 1u + (rng_next(rng) % (N - 1u))) % N;
        double ang_u = 0.6 * ((double)rng_u01(rng) - 0.5);
        double cu = cos(ang_u), su = sin(ang_u);
        for (uint32_t r = 0u; r < N; r++) {
            double a = U[r * N + i], b = U[r * N + j];
            U[r * N + i] = cu * a + su * b;
            U[r * N + j] = -su * a + cu * b;
        }
        // Keep V rotations moderate so Z_11 stays non-singular
        double ang_v = 0.22 * ((double)rng_u01(rng) - 0.5);
        double cv = cos(ang_v), sv = sin(ang_v);
        for (uint32_t r = 0u; r < N; r++) {
            double a = V[r * N + i], b = V[r * N + j];
            V[r * N + i] = cv * a + sv * b;
            V[r * N + j] = -sv * a + cv * b;
        }
    }
    // A = U * S0 * V^T, B = U * T0 * V^T
    double M1[32 * 32], M2[32 * 32];
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < N; j++) {
            double sa = 0.0, sb = 0.0;
            for (uint32_t k = 0u; k < N; k++) {
                sa += U[i * N + k] * S0[k * N + j];
                sb += U[i * N + k] * T0[k * N + j];
            }
            M1[i * N + j] = sa;
            M2[i * N + j] = sb;
        }
    }
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = 0u; j < N; j++) {
            double sa = 0.0, sb = 0.0;
            for (uint32_t k = 0u; k < N; k++) {
                sa += M1[i * N + k] * V[j * N + k];
                sb += M2[i * N + k] * V[j * N + k];
            }
            A_out[i * N + j] = (float)sa;
            B_out[i * N + j] = (float)sb;
        }
    }
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t s = 0u; s < ns; s++) {
            C_out[i * ns + s] =
                (i < n1 && s == (i % ns)) ? 0.15f : 0.03f * (rng_u01(rng) - 0.5f);
        }
    }
}

static void test_cpu_dsge_qz_proofs(void)
{
    // A. Exact 3-equation New Keynesian Taylor-Principle boundary
    float A_nk[3 * 16], B_nk[3 * 16], C_nk[3 * 8];
    // Economy 0: Determinate (phi_pi = 1.5, phi_y = 0.125 -> 1.506 > 1)
    fill_nk_3eq(A_nk + 0, B_nk + 0, C_nk + 0, 0.99, 1.0, 0.17, 1.5, 0.125, 0.9,
                0.5);
    // Economy 1: Indeterminate (phi_pi = 0.7, phi_y = 0.0 -> 0.7 < 1)
    fill_nk_3eq(A_nk + 16, B_nk + 16, C_nk + 8, 0.99, 1.0, 0.17, 0.7, 0.0, 0.9,
                0.5);
    // Economy 2: Explosive (rho_a = 1.25 -> only 1 stable root < n1 = 2)
    fill_nk_3eq(A_nk + 32, B_nk + 32, C_nk + 16, 0.99, 1.0, 0.17, 1.5, 0.125,
                1.25, 0.5);

    bm_econ_dsge_qz_params dp_nk = make_dsge_p(3u, 4u, 2u, 2u, 10u);
    float P_nk[3 * 16], Q_nk[3 * 8], irf_nk[3 * 10 * 8], cov_nk[3 * 16],
        res_nk[6];
    uint32_t bk_nk[3];
    bm_econ_info info;
    CHECK(bm_cpu_econ_dsge_qz_f32(A_nk, B_nk, C_nk, P_nk, Q_nk, bk_nk, irf_nk,
                                  cov_nk, res_nk, &dp_nk, &info) == BM_OK,
          "dsge NK status");
    CHECK(bk_nk[0] == BM_ECON_DSGE_DETERMINATE, "NK Taylor>1 det (%u)", bk_nk[0]);
    CHECK(bk_nk[1] == BM_ECON_DSGE_INDETERMINATE, "NK Taylor<1 indet (%u)",
          bk_nk[1]);
    CHECK(bk_nk[2] == BM_ECON_DSGE_EXPLOSIVE, "NK rho>1 explosive (%u)",
          bk_nk[2]);
    CHECK(info.aux_count == 1u, "NK det count=%u", info.aux_count);
    CHECK(res_nk[0] < 1e-5f && res_nk[1] < 1e-5f,
          "NK resid re=%.2e lyap=%.2e", res_nk[0], res_nk[1]);

    // Verify independent ||A*P*Q - B*Q||_inf and IRF R_h = P^h Q on Economy 0
    double max_apq = 0.0;
    for (uint32_t i = 0u; i < 4u; i++) {
        for (uint32_t s = 0u; s < 2u; s++) {
            double apq = 0.0, bq = 0.0;
            for (uint32_t k = 0u; k < 4u; k++) {
                double pq = 0.0;
                for (uint32_t j = 0u; j < 4u; j++) pq += (double)P_nk[k * 4 + j] * (double)Q_nk[j * 2 + s];
                apq += (double)A_nk[i * 4 + k] * pq;
                bq += (double)B_nk[i * 4 + k] * (double)Q_nk[k * 2 + s];
            }
            if (fabs(apq - bq) > max_apq) max_apq = fabs(apq - bq);
        }
    }
    CHECK(max_apq < 1e-5, "NK ||A*P*Q - B*Q||_inf=%.2e", max_apq);
    // IRF R_0 == Q and R_1 == P*Q
    CHECK(max_abs_diff(irf_nk, Q_nk, 8u) < 1e-6, "NK IRF R_0 == Q");
    float pq_chk[8] = {0};
    for (uint32_t i = 0u; i < 4u; i++) {
        for (uint32_t s = 0u; s < 2u; s++) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < 4u; k++) acc += (double)P_nk[i * 4 + k] * (double)Q_nk[k * 2 + s];
            pq_chk[i * 2 + s] = (float)acc;
        }
    }
    CHECK(max_abs_diff(irf_nk + 8u, pq_chk, 8u) < 1e-6, "NK IRF R_1 == P*Q");

    // B. Complex 2x2 Schur block reordering (1x2, 2x1, 2x2 swaps) on N=12 & N=24 + 1T==10T
    uint32_t B = 8u, N = 12u, n1 = 6u, ns = 4u, H = 8u;
    uint32_t seed = 18304u;
    float *Ab = (float *)malloc(B * N * N * sizeof(float));
    float *Bb = (float *)malloc(B * N * N * sizeof(float));
    float *Cb = (float *)malloc(B * N * ns * sizeof(float));
    for (uint32_t b = 0u; b < B; b++) {
        uint32_t want = (b < 6u) ? n1 : (b == 6u ? n1 + 1u : n1 - 1u);
        build_dsge_pencil(N, n1, ns, want, 1, &seed, Ab + b * N * N,
                          Bb + b * N * N, Cb + b * N * ns);
    }
    bm_econ_dsge_qz_params dp = make_dsge_p(B, N, n1, ns, H);
    float *P1 = (float *)malloc(B * N * N * sizeof(float));
    float *Q1 = (float *)malloc(B * N * ns * sizeof(float));
    float *P10 = (float *)malloc(B * N * N * sizeof(float));
    float *Q10 = (float *)malloc(B * N * ns * sizeof(float));
    float *cov10 = (float *)malloc(B * N * N * sizeof(float));
    float *irf10 = (float *)malloc(B * H * N * ns * sizeof(float));
    float *res10 = (float *)malloc(B * 2u * sizeof(float));
    uint32_t bk1[8], bk10[8];
    dp.threads = 1u;
    CHECK(bm_cpu_econ_dsge_qz_f32(Ab, Bb, Cb, P1, Q1, bk1, NULL, NULL, NULL,
                                  &dp, NULL) == BM_OK,
          "dsge N=12 1T");
    dp.threads = 0u;
    CHECK(bm_cpu_econ_dsge_qz_f32(Ab, Bb, Cb, P10, Q10, bk10, irf10, cov10,
                                  res10, &dp, NULL) == BM_OK,
          "dsge N=12 10T");
    for (uint32_t b = 0u; b < 6u; b++) {
        CHECK(bk10[b] == BM_ECON_DSGE_DETERMINATE, "dsge b=%u det", b);
        CHECK(res10[b * 2u] < 1e-5f && res10[b * 2u + 1u] < 1e-5f,
              "dsge b=%u complex QZ re=%.2e lyap=%.2e", b, res10[b * 2u],
              res10[b * 2u + 1u]);
    }
    CHECK(bk10[6] == BM_ECON_DSGE_INDETERMINATE &&
              bk10[7] == BM_ECON_DSGE_EXPLOSIVE,
          "dsge b=6,7 indet/expl");
    CHECK(rel_l2(P1, P10, (size_t)B * N * N) < 1e-6 &&
              rel_l2(Q1, Q10, (size_t)B * N * ns) < 1e-6,
          "dsge 1T==10T");

    // N = 24 test
    uint32_t N24 = 24u, n1_24 = 12u;
    float *A24 = (float *)malloc(N24 * N24 * sizeof(float));
    float *B24 = (float *)malloc(N24 * N24 * sizeof(float));
    float *C24 = (float *)malloc(N24 * ns * sizeof(float));
    float *P24 = (float *)malloc(N24 * N24 * sizeof(float));
    float *Q24 = (float *)malloc(N24 * ns * sizeof(float));
    float *cov24 = (float *)malloc(N24 * N24 * sizeof(float));
    float res24[2];
    uint32_t bk24[1];
    build_dsge_pencil(N24, n1_24, ns, n1_24, 1, &seed, A24, B24, C24);
    bm_econ_dsge_qz_params dp24 = make_dsge_p(1u, N24, n1_24, ns, 0u);
    CHECK(bm_cpu_econ_dsge_qz_f32(A24, B24, C24, P24, Q24, bk24, NULL, cov24,
                                  res24, &dp24, NULL) == BM_OK,
          "dsge N=24");
    CHECK(bk24[0] == BM_ECON_DSGE_DETERMINATE && res24[0] < 1e-5f &&
              res24[1] < 1e-5f,
          "dsge N=24 bk=%u re=%.2e lyap=%.2e", bk24[0], res24[0], res24[1]);

    free(Ab); free(Bb); free(Cb); free(P1); free(Q1); free(P10); free(Q10);
    free(cov10); free(irf10); free(res10);
    free(A24); free(B24); free(C24); free(P24); free(Q24); free(cov24);
}

// ---------------------------------------------------------------------------
// 6. Pillar 5: Achdou-Moll Continuous-Time MFG (HJB + Adjoint KFE) Proofs
// ---------------------------------------------------------------------------

static void build_poisson_gen(uint32_t nz, float rate, float *lam)
{
    memset(lam, 0, (size_t)nz * nz * sizeof(float));
    if (nz == 1u) return;
    for (uint32_t i = 0u; i < nz; i++) {
        double off = 0.0;
        if (i > 0u) {
            lam[i * nz + i - 1u] = rate;
            off += rate;
        }
        if (i + 1u < nz) {
            lam[i * nz + i + 1u] = rate;
            off += rate;
        }
        lam[i * nz + i] = (float)(-off);
    }
}

static void test_cpu_mfg_hjb_proofs(void)
{
    uint32_t B = 4u, na = 128u, nz = 4u;
    float *ag = (float *)malloc(na * sizeof(float));
    build_curved_grid(na, 0.0, 20.0, 1.4, ag);
    float zg[4] = {0.6f, 0.9f, 1.2f, 1.6f};
    float lam[16];
    build_poisson_gen(nz, 0.35f, lam);
    float ep[16];
    for (uint32_t b = 0u; b < B; b++) {
        ep[b * 4u + 0u] = 0.05f + 0.005f * (float)b; // rho
        ep[b * 4u + 1u] = (b % 2u == 0u) ? 2.0f : 1.5f; // gamma
        ep[b * 4u + 2u] = 0.03f;                     // r
        ep[b * 4u + 3u] = 1.0f;                      // w
    }
    bm_econ_mfg_hjb_params mp = make_mfg_p(B, na, nz);
    mp.max_hjb_iters = 80u;
    mp.max_kfe_iters = 300u;
    mp.dt_hjb = 200.0f;
    mp.dt_kfe = 50.0f;
    size_t nza = (size_t)nz * na;
    size_t tot = (size_t)B * nza;
    float *v1t = (float *)malloc(tot * sizeof(float));
    float *c1t = (float *)malloc(tot * sizeof(float));
    float *g1t = (float *)malloc(tot * sizeof(float));
    float *s1t = (float *)malloc(tot * sizeof(float));
    float *v10t = (float *)malloc(tot * sizeof(float));
    float *c10t = (float *)malloc(tot * sizeof(float));
    float *g10t = (float *)malloc(tot * sizeof(float));
    float *s10t = (float *)malloc(tot * sizeof(float));
    float res10[12];
    mp.threads = 1u;
    CHECK(bm_cpu_econ_mfg_hjb_f32(ag, zg, lam, ep, NULL, v1t, c1t, g1t, s1t,
                                  NULL, &mp, NULL) == BM_OK,
          "mfg 1T");
    mp.threads = 0u;
    CHECK(bm_cpu_econ_mfg_hjb_f32(ag, zg, lam, ep, NULL, v10t, c10t, g10t, s10t,
                                  res10, &mp, NULL) == BM_OK,
          "mfg 10T");
    CHECK(rel_l2(v1t, v10t, tot) < 1e-6 && rel_l2(g1t, g10t, tot) < 1e-6,
          "mfg 1T==10T v=%.2e g=%.2e", rel_l2(v1t, v10t, tot),
          rel_l2(g1t, g10t, tot));

    // Verify exact discrete adjoint conservation, HJB/KFE residuals, monotonicity, concavity, K_agg
    for (uint32_t b = 0u; b < B; b++) {
        CHECK(res10[b * 3u + 0u] < 1e-5f, "mfg b=%u HJB resid %.2e", b,
              res10[b * 3u + 0u]);
        CHECK(res10[b * 3u + 1u] < 1e-5f, "mfg b=%u KFE ||A^T g||_1 %.2e", b,
              res10[b * 3u + 1u]);
        const float *vb = v10t + b * nza;
        const float *gb = g10t + b * nza;
        const float *sb = s10t + b * nza;
        double sum_g = 0.0, k_agg = 0.0;
        int nonneg = 1, mono = 1, conc = 1;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t i = 0u; i < na; i++) {
                double gv = (double)gb[iz * na + i];
                if (gv < -1e-7) nonneg = 0;
                sum_g += gv;
                k_agg += gv * (double)ag[i];
                if (i + 1u < na && !(vb[iz * na + i + 1u] > vb[iz * na + i])) {
                    mono = 0;
                }
                if (i > 0u && i + 1u < na) {
                    double dv_b = ((double)vb[iz * na + i] - (double)vb[iz * na + i - 1u]) /
                                  ((double)ag[i] - (double)ag[i - 1u]);
                    double dv_f = ((double)vb[iz * na + i + 1u] - (double)vb[iz * na + i]) /
                                  ((double)ag[i + 1u] - (double)ag[i]);
                    if (dv_f > dv_b + 1e-4 * (1.0 + fabs(dv_b))) conc = 0;
                }
            }
        }
        CHECK(nonneg && fabs(sum_g - 1.0) < 1e-6,
              "mfg b=%u sum(g)=%.8f nonneg=%d", b, sum_g, nonneg);
        CHECK(mono && conc, "mfg b=%u M-matrix mono=%d conc=%d", b, mono, conc);
        CHECK(fabs(k_agg - (double)res10[b * 3u + 2u]) < 1e-4,
              "mfg b=%u K_agg consistency %.5f vs %.5f", b, k_agg,
              res10[b * 3u + 2u]);

        // Independent discrete adjoint check: 1^T * A^T == 0 => sum_row (A^T g)_row == 0
        double col_sum_atg = 0.0;
        for (uint32_t iz = 0u; iz < nz; iz++) {
            for (uint32_t i = 0u; i < na; i++) {
                double da_f = (i + 1u < na) ? ((double)ag[i + 1u] - (double)ag[i])
                                            : ((double)ag[na - 1u] - (double)ag[na - 2u]);
                double da_b = (i > 0u) ? ((double)ag[i] - (double)ag[i - 1u])
                                       : ((double)ag[1] - (double)ag[0]);
                double sv = (double)sb[iz * na + i];
                double ua = (i + 1u < na && sv > 0.0) ? sv / da_f : 0.0;
                double la = (i > 0u && sv < 0.0) ? (-sv) / da_b : 0.0;
                double row_sum = 0.0;
                if (i > 0u) row_sum += la;
                if (i + 1u < na) row_sum += ua;
                row_sum -= (la + ua);
                for (uint32_t zp = 0u; zp < nz; zp++) row_sum += (double)lam[iz * nz + zp];
                col_sum_atg += fabs(row_sum);
            }
        }
        CHECK(col_sum_atg < 1e-6, "mfg b=%u exact 1^T A^T == 0 (err=%.2e)", b,
              col_sum_atg);
    }

    // Exercise nz = 6 general block-Thomas path
    uint32_t nz6 = 6u;
    float zg6[6] = {0.5f, 0.7f, 0.9f, 1.1f, 1.4f, 1.8f};
    float lam6[36];
    build_poisson_gen(nz6, 0.3f, lam6);
    bm_econ_mfg_hjb_params mp6 = make_mfg_p(1u, 64u, nz6);
    float ag6[64];
    build_curved_grid(64u, 0.0, 20.0, 1.3, ag6);
    float *v6 = (float *)malloc(nz6 * 64u * sizeof(float));
    float *c6 = (float *)malloc(nz6 * 64u * sizeof(float));
    float *g6 = (float *)malloc(nz6 * 64u * sizeof(float));
    float r6[3];
    CHECK(bm_cpu_econ_mfg_hjb_f32(ag6, zg6, lam6, ep, NULL, v6, c6, g6, NULL,
                                  r6, &mp6, NULL) == BM_OK,
          "mfg nz=6 status");
    CHECK(r6[0] < 1e-5f && r6[1] < 1e-5f, "mfg nz=6 hjb=%.2e kfe=%.2e", r6[0],
          r6[1]);

    free(ag); free(v1t); free(c1t); free(g1t); free(s1t);
    free(v10t); free(c10t); free(g10t); free(s10t);
    free(v6); free(c6); free(g6);
}

// ---------------------------------------------------------------------------
// 7. Pillar 6: Walrasian Equilibrium — Walras's Law, Homogeneity, CD Perron
// ---------------------------------------------------------------------------

// Analytical Cobb-Douglas Perron-Frobenius equilibrium price solver in double:
// M_{j,k} = (1 / E_j) * sum_h alpha_{h,j} * e_{h,k}, solve M p* = p*, sum p* = 1.
static void solve_cd_perron_double(const float *alpha, const float *endow,
                                   uint32_t N, uint32_t H, double *p_exact)
{
    double E[128] = {0};
    double M[128 * 128];
    memset(M, 0, sizeof M);
    for (uint32_t h = 0u; h < H; h++) {
        double asum = 0.0;
        for (uint32_t j = 0u; j < N; j++) {
            asum += (double)alpha[h * N + j];
            E[j] += (double)endow[h * N + j];
        }
        for (uint32_t j = 0u; j < N; j++) {
            double sh = (double)alpha[h * N + j] / asum;
            for (uint32_t k = 0u; k < N; k++) {
                M[j * N + k] += sh * (double)endow[h * N + k];
            }
        }
    }
    for (uint32_t j = 0u; j < N; j++) {
        for (uint32_t k = 0u; k < N; k++) M[j * N + k] /= E[j];
    }
    // Power iteration on positive stochastic-similar matrix (converges geometrically!)
    double p_cur[128], p_nxt[128];
    for (uint32_t j = 0u; j < N; j++) p_cur[j] = 1.0 / (double)N;
    for (int it = 0; it < 500; it++) {
        double s = 0.0;
        for (uint32_t j = 0u; j < N; j++) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < N; k++) acc += M[j * N + k] * p_cur[k];
            p_nxt[j] = acc;
            s += acc;
        }
        double diff = 0.0;
        for (uint32_t j = 0u; j < N; j++) {
            p_nxt[j] /= s;
            double d = fabs(p_nxt[j] - p_cur[j]);
            if (d > diff) diff = d;
            p_cur[j] = p_nxt[j];
        }
        if (diff < 1e-14) break;
    }
    for (uint32_t j = 0u; j < N; j++) p_exact[j] = p_cur[j];
}

static void build_walras_batch(uint32_t B, uint32_t N, uint32_t H, int mode_cd,
                               uint32_t *rng, float *alpha, float *endow,
                               float *sigma)
{
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t h = 0u; h < H; h++) {
            double asum = 0.0;
            for (uint32_t j = 0u; j < N; j++) {
                float a = 0.2f + 1.8f * rng_u01(rng);
                alpha[(size_t)b * H * N + h * N + j] = a;
                asum += a;
                endow[(size_t)b * H * N + h * N + j] = 0.2f + 2.0f * rng_u01(rng);
            }
            for (uint32_t j = 0u; j < N; j++) {
                alpha[(size_t)b * H * N + h * N + j] =
                    (float)(alpha[(size_t)b * H * N + h * N + j] / asum);
            }
            if (mode_cd) {
                sigma[(size_t)b * H + h] = 1.0f;
            } else {
                // Mix of Cobb-Douglas, gross substitutes (>1), and complements (<1)
                uint32_t kind = (b + h) % 3u;
                sigma[(size_t)b * H + h] =
                    kind == 0u ? 1.0f : (kind == 1u ? (1.5f + 1.5f * rng_u01(rng))
                                                    : (0.45f + 0.35f * rng_u01(rng)));
            }
        }
    }
}

static void test_cpu_walras_proofs(void)
{
    uint32_t seed = 18306u;

    // A. Analytical Cobb-Douglas Perron-Frobenius closed form + degree-0 homogeneity
    uint32_t N_cd = 16u, H_cd = 24u;
    float *al_cd = (float *)malloc(H_cd * N_cd * sizeof(float));
    float *en_cd = (float *)malloc(H_cd * N_cd * sizeof(float));
    float *sg_cd = (float *)malloc(H_cd * sizeof(float));
    float p_cd[16], z_cd[16], st_cd[3];
    float p_init1[16], p_init2[16], p_cd2[16], z_cd2[16];
    build_walras_batch(1u, N_cd, H_cd, 1, &seed, al_cd, en_cd, sg_cd);
    for (uint32_t j = 0u; j < N_cd; j++) {
        p_init1[j] = 0.5f + rng_u01(&seed);
        p_init2[j] = 7.3f * p_init1[j]; // scaled by lambda = 7.3!
    }
    bm_econ_walras_params wp_cd = make_wal_p(1u, N_cd, H_cd);
    CHECK(bm_cpu_econ_walras_f32(al_cd, en_cd, sg_cd, p_init1, p_cd, z_cd,
                                 st_cd, &wp_cd, NULL) == BM_OK,
          "wal CD status");
    CHECK(bm_cpu_econ_walras_f32(al_cd, en_cd, sg_cd, p_init2, p_cd2, z_cd2,
                                 NULL, &wp_cd, NULL) == BM_OK,
          "wal CD scaled init status");
    double p_ex[16];
    solve_cd_perron_double(al_cd, en_cd, N_cd, H_cd, p_ex);
    double max_cd = 0.0, psum = 0.0;
    for (uint32_t j = 0u; j < N_cd; j++) {
        double d = fabs((double)p_cd[j] - p_ex[j]);
        if (d > max_cd) max_cd = d;
        psum += (double)p_cd[j];
    }
    CHECK(max_cd < 1e-5, "wal CD vs Perron-Frobenius err=%.2e", max_cd);
    CHECK(fabs(psum - 1.0) < 1e-6, "wal simplex sum=%.8f", psum);
    CHECK(st_cd[0] < 1e-5f && st_cd[1] < 1e-6f,
          "wal CD ||Z||_inf=%.2e |p.Z|=%.2e", st_cd[0], st_cd[1]);
    CHECK(max_abs_diff(p_cd, p_cd2, N_cd) < 1e-6,
          "wal degree-0 homogeneity %.2e", max_abs_diff(p_cd, p_cd2, N_cd));

    // B. Heterogeneous CES (substitutes + complements) on N=16 and N=40 + 1T==10T
    uint32_t B = 8u, N = 16u, H = 32u;
    float *al = (float *)malloc((size_t)B * H * N * sizeof(float));
    float *en = (float *)malloc((size_t)B * H * N * sizeof(float));
    float *sg = (float *)malloc((size_t)B * H * sizeof(float));
    build_walras_batch(B, N, H, 0, &seed, al, en, sg);
    bm_econ_walras_params wp = make_wal_p(B, N, H);
    float *p1 = (float *)malloc((size_t)B * N * sizeof(float));
    float *z1 = (float *)malloc((size_t)B * N * sizeof(float));
    float *p10 = (float *)malloc((size_t)B * N * sizeof(float));
    float *z10 = (float *)malloc((size_t)B * N * sizeof(float));
    float *st10 = (float *)malloc((size_t)B * 3u * sizeof(float));
    wp.threads = 1u;
    CHECK(bm_cpu_econ_walras_f32(al, en, sg, NULL, p1, z1, NULL, &wp, NULL) ==
              BM_OK,
          "wal CES 1T");
    wp.threads = 0u;
    CHECK(bm_cpu_econ_walras_f32(al, en, sg, NULL, p10, z10, st10, &wp, NULL) ==
              BM_OK,
          "wal CES 10T");
    CHECK(rel_l2(p1, p10, (size_t)B * N) < 1e-6, "wal 1T==10T");
    for (uint32_t b = 0u; b < B; b++) {
        CHECK(st10[b * 3u] < 1e-5f && st10[b * 3u + 1u] < 1e-6f,
              "wal CES b=%u ||Z||=%.2e |p.Z|=%.2e", b, st10[b * 3u],
              st10[b * 3u + 1u]);
    }

    // N = 40 test
    uint32_t N40 = 40u, H40 = 16u;
    float *al40 = (float *)malloc(H40 * N40 * sizeof(float));
    float *en40 = (float *)malloc(H40 * N40 * sizeof(float));
    float *sg40 = (float *)malloc(H40 * sizeof(float));
    float p40[40], z40[40], st40[3];
    build_walras_batch(1u, N40, H40, 0, &seed, al40, en40, sg40);
    bm_econ_walras_params wp40 = make_wal_p(1u, N40, H40);
    CHECK(bm_cpu_econ_walras_f32(al40, en40, sg40, NULL, p40, z40, st40, &wp40,
                                 NULL) == BM_OK,
          "wal N=40");
    CHECK(st40[0] < 1e-5f && st40[1] < 1e-6f, "wal N=40 ||Z||=%.2e |p.Z|=%.2e",
          st40[0], st40[1]);

    free(al_cd); free(en_cd); free(sg_cd);
    free(al); free(en); free(sg); free(p1); free(z1); free(p10); free(z10);
    free(st10); free(al40); free(en40); free(sg40);
}

// ---------------------------------------------------------------------------
// 8. 4-Thread CPU TSan Stress Across All 6 Pillars
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    int tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *raw)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)raw;
    uint32_t seed = 9001u + (uint32_t)a->tid * 7919u;

    // 1. VFI
    float kg[32], zg[3], pi[9], ep_v[8], vo[2 * 96], pk[2 * 96];
    build_curved_grid(32u, 0.8, 10.0, 1.3, kg);
    build_rouwenhorst(3u, 0.85, 0.15, zg, pi);
    for (int b = 0; b < 2; b++) {
        ep_v[b * 4 + 0] = 0.93f; ep_v[b * 4 + 1] = 1.5f;
        ep_v[b * 4 + 2] = 0.36f; ep_v[b * 4 + 3] = 0.1f;
    }
    bm_econ_vfi_params vp = make_vfi_p(2u, 32u, 3u);
    vp.max_iters = 60u;
    if (bm_cpu_econ_vfi_f32(kg, zg, pi, ep_v, NULL, vo, pk, NULL, NULL, NULL,
                            &vp, NULL) != BM_OK) a->fails++;

    // 2. EGM
    float ag[32], ep_e[8], co[2 * 96], ap_o[2 * 96];
    build_curved_grid(32u, 0.0, 20.0, 1.5, ag);
    for (int b = 0; b < 2; b++) {
        ep_e[b * 4 + 0] = 0.95f; ep_e[b * 4 + 1] = 2.0f;
        ep_e[b * 4 + 2] = 0.03f; ep_e[b * 4 + 3] = 1.0f;
    }
    bm_econ_egm_params ep = make_egm_p(2u, 32u, 3u);
    ep.max_iters = 100u;
    if (bm_cpu_econ_egm_f32(ag, zg, pi, ep_e, NULL, co, ap_o, NULL, &ep,
                            NULL) != BM_OK) a->fails++;

    // 3. Aiyagari
    float ep_a[5] = {0.95f, 2.0f, 0.36f, 0.08f, 1.0f}, go[96], eqo[4];
    bm_econ_aiyagari_params ap = make_aiy_p(1u, 32u, 3u);
    ap.max_ge_iters = 15u; ap.max_egm_iters = 120u; ap.max_dist_iters = 400u;
    if (bm_cpu_econ_aiyagari_f32(ag, zg, pi, ep_a, NULL, go, NULL, NULL, eqo,
                                 NULL, &ap, NULL) != BM_OK) a->fails++;

    // 4. DSGE QZ
    float Ad[64], Bd[64], Cd[16], Pd[64], Qd[16];
    uint32_t bk[1];
    build_dsge_pencil(8u, 4u, 2u, 4u, 1, &seed, Ad, Bd, Cd);
    bm_econ_dsge_qz_params dp = make_dsge_p(1u, 8u, 4u, 2u, 0u);
    if (bm_cpu_econ_dsge_qz_f32(Ad, Bd, Cd, Pd, Qd, bk, NULL, NULL, NULL, &dp,
                                NULL) != BM_OK) a->fails++;

    // 5. MFG
    float lam[9], ep_m[4] = {0.05f, 2.0f, 0.03f, 1.0f}, vm[96], cm[96], gm[96];
    build_poisson_gen(3u, 0.3f, lam);
    bm_econ_mfg_hjb_params mp = make_mfg_p(1u, 32u, 3u);
    mp.max_hjb_iters = 30u; mp.max_kfe_iters = 100u;
    if (bm_cpu_econ_mfg_hjb_f32(ag, zg, lam, ep_m, NULL, vm, cm, gm, NULL, NULL,
                                &mp, NULL) != BM_OK) a->fails++;

    // 6. Walras
    float wal_a[64], wal_e[64], wal_s[8], wal_p[8], wal_z[8];
    build_walras_batch(1u, 8u, 8u, 0, &seed, wal_a, wal_e, wal_s);
    bm_econ_walras_params wp = make_wal_p(1u, 8u, 8u);
    if (bm_cpu_econ_walras_f32(wal_a, wal_e, wal_s, NULL, wal_p, wal_z, NULL,
                               &wp, NULL) != BM_OK) a->fails++;
    return NULL;
}

static void test_cpu_tsan_stress(void)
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
        CHECK(args[i].fails == 0, "cpu tsan worker %d fails=%d", i,
              args[i].fails);
    }
}

// ---------------------------------------------------------------------------
// 9. Hardware (Metal GPU & Whole-Machine HETERO) Test Suite (`test_econ hw`)
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_sh(id<MTLDevice> dev, const void *src, size_t bytes)
{
    size_t len = bytes < 16u ? 16u : bytes;
    id<MTLBuffer> b =
        [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    if (src != NULL && bytes > 0u) memcpy(b.contents, src, bytes);
    else memset(b.contents, 0, len);
    return b;
}

static id<MTLBuffer> make_canary(id<MTLDevice> dev, const void *src,
                                 size_t bytes, size_t off)
{
    size_t tot = off + bytes + 64u;
    id<MTLBuffer> b =
        [dev newBufferWithLength:tot options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, tot);
    if (src != NULL && bytes > 0u) {
        memcpy((uint8_t *)b.contents + off, src, bytes);
    } else if (bytes > 0u) {
        memset((uint8_t *)b.contents + off, 0, bytes);
    }
    return b;
}

static int verify_canary(id<MTLBuffer> b, size_t off, size_t bytes)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    size_t end = off + bytes;
    for (size_t i = end; i < b.length; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    return 1;
}

static id<MTLBuffer> make_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                               const void *src, size_t bytes)
{
    size_t len = bytes < 16u ? 16u : bytes;
    id<MTLBuffer> p =
        [dev newBufferWithLength:len options:MTLResourceStorageModePrivate];
    if (src != NULL && bytes > 0u) {
        id<MTLBuffer> s = make_sh(dev, src, len);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:s sourceOffset:0 toBuffer:p destinationOffset:0 size:len];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }
    return p;
}

static void read_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                      id<MTLBuffer> priv, void *dst, size_t bytes)
{
    size_t len = bytes < 16u ? 16u : bytes;
    id<MTLBuffer> s =
        [dev newBufferWithLength:len options:MTLResourceStorageModeShared];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:priv sourceOffset:0 toBuffer:s destinationOffset:0 size:len];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, s.contents, bytes);
}

static inline bm_econ_buf ebuf(id<MTLBuffer> b, size_t off)
{
    bm_econ_buf r = {(__bridge void *)b, off};
    return r;
}

static inline bm_econ_buf enull(void)
{
    bm_econ_buf r = {NULL, 0u};
    return r;
}

// A. CPU == GPU == HETERO == AUTO Parity (SRAM Fast Paths + General Fallbacks)
static void test_hw_parity_all_six(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                   bm_gpu_econ *ctx_gpu, bm_gpu_econ *ctx_het,
                                   bm_gpu_econ *ctx_auto)
{
    uint32_t seed = 18311u;

    // 1. VFI: SRAM (B=16, nk=64, nz=5) and GEN (B=4, nk=520, nz=3)
    for (int pass = 0; pass < 2; pass++) {
        uint32_t B = pass == 0 ? 16u : 4u;
        uint32_t nk = pass == 0 ? 64u : 520u;
        uint32_t nz = pass == 0 ? 5u : 3u;
        size_t tot = (size_t)B * nz * nk;
        float *kg = (float *)malloc(nk * sizeof(float));
        float *zg = (float *)malloc(nz * sizeof(float));
        float *pi = (float *)malloc(nz * nz * sizeof(float));
        float *ep = (float *)malloc(B * 4u * sizeof(float));
        build_curved_grid(nk, 0.8, 12.0, 1.35, kg);
        build_rouwenhorst(nz, 0.88, 0.15, zg, pi);
        for (uint32_t b = 0u; b < B; b++) {
            ep[b * 4u + 0u] = 0.92f + 0.004f * (float)(b % 4u);
            ep[b * 4u + 1u] = (b % 3u == 0u) ? 1.0f : ((b % 3u == 1u) ? 2.0f : 1.5f);
            ep[b * 4u + 2u] = 0.35f;
            ep[b * 4u + 3u] = 0.10f;
        }
        bm_econ_vfi_params vp = make_vfi_p(B, nk, nz);
        vp.max_iters = pass == 0 ? 150u : 40u;
        vp.howard_steps = pass == 0 ? 12u : 8u;
        float *vc = (float *)malloc(tot * sizeof(float));
        float *pkc = (float *)malloc(tot * sizeof(float));
        float *rc = (float *)malloc(B * sizeof(float));
        bm_econ_info icpu;
        CHECK(bm_cpu_econ_vfi_f32(kg, zg, pi, ep, NULL, vc, pkc, NULL, NULL, rc,
                                  &vp, &icpu) == BM_OK,
              "hw vfi cpu pass=%d", pass);
        id<MTLBuffer> b_k = make_sh(dev, kg, nk * 4u);
        id<MTLBuffer> b_z = make_sh(dev, zg, nz * 4u);
        id<MTLBuffer> b_p = make_sh(dev, pi, nz * nz * 4u);
        id<MTLBuffer> b_e = make_sh(dev, ep, B * 16u);
        id<MTLBuffer> b_v = make_sh(dev, NULL, tot * 4u);
        id<MTLBuffer> b_pk = make_sh(dev, NULL, tot * 4u);
        id<MTLBuffer> b_r = make_sh(dev, NULL, B * 4u);
        bm_gpu_econ *ctxs[3] = {ctx_gpu, ctx_het, ctx_auto};
        for (int m = 0; m < 3; m++) {
            bm_econ_info ig;
            CHECK(bm_gpu_econ_vfi_f32(ctxs[m], ebuf(b_k, 0), ebuf(b_z, 0),
                                      ebuf(b_p, 0), ebuf(b_e, 0), enull(),
                                      ebuf(b_v, 0), ebuf(b_pk, 0), enull(),
                                      enull(), ebuf(b_r, 0), &vp, &ig) == BM_OK,
                  "hw vfi pass=%d mode=%d", pass, m);
            double err = rel_l2((const float *)b_v.contents, vc, tot);
            CHECK(err < 1e-5, "hw vfi pass=%d mode=%d V rel_l2=%.2e", pass, m,
                  err);
        }
        free(kg); free(zg); free(pi); free(ep); free(vc); free(pkc); free(rc);
    }

    // 2. EGM: SRAM (B=32, na=64, nz=5) and GEN (B=4, na=520, nz=3)
    for (int pass = 0; pass < 2; pass++) {
        uint32_t B = pass == 0 ? 32u : 4u;
        uint32_t na = pass == 0 ? 64u : 520u;
        uint32_t nz = pass == 0 ? 5u : 3u;
        size_t tot = (size_t)B * nz * na;
        float *ag = (float *)malloc(na * sizeof(float));
        float *zg = (float *)malloc(nz * sizeof(float));
        float *pi = (float *)malloc(nz * nz * sizeof(float));
        float *ep = (float *)malloc(B * 4u * sizeof(float));
        build_curved_grid(na, 0.0, 35.0, 1.8, ag);
        build_rouwenhorst(nz, 0.90, 0.25, zg, pi);
        for (uint32_t b = 0u; b < B; b++) {
            ep[b * 4u + 0u] = 0.94f + 0.003f * (float)(b % 4u);
            ep[b * 4u + 1u] = (b % 3u == 0u) ? 1.0f : ((b % 3u == 1u) ? 2.0f : 3.0f);
            ep[b * 4u + 2u] = 0.025f + 0.002f * (float)(b % 3u);
            ep[b * 4u + 3u] = 1.0f;
        }
        bm_econ_egm_params ep_p = make_egm_p(B, na, nz);
        ep_p.max_iters = pass == 0 ? 400u : 120u;
        float *cc = (float *)malloc(tot * sizeof(float));
        float *apc = (float *)malloc(tot * sizeof(float));
        float *euc = (float *)malloc(B * sizeof(float));
        CHECK(bm_cpu_econ_egm_f32(ag, zg, pi, ep, NULL, cc, apc, euc, &ep_p,
                                  NULL) == BM_OK,
              "hw egm cpu pass=%d", pass);
        id<MTLBuffer> b_a = make_sh(dev, ag, na * 4u);
        id<MTLBuffer> b_z = make_sh(dev, zg, nz * 4u);
        id<MTLBuffer> b_p = make_sh(dev, pi, nz * nz * 4u);
        id<MTLBuffer> b_e = make_sh(dev, ep, B * 16u);
        id<MTLBuffer> b_c = make_sh(dev, NULL, tot * 4u);
        id<MTLBuffer> b_ap = make_sh(dev, NULL, tot * 4u);
        id<MTLBuffer> b_eu = make_sh(dev, NULL, B * 4u);
        bm_gpu_econ *ctxs[3] = {ctx_gpu, ctx_het, ctx_auto};
        for (int m = 0; m < 3; m++) {
            CHECK(bm_gpu_econ_egm_f32(ctxs[m], ebuf(b_a, 0), ebuf(b_z, 0),
                                      ebuf(b_p, 0), ebuf(b_e, 0), enull(),
                                      ebuf(b_c, 0), ebuf(b_ap, 0),
                                      ebuf(b_eu, 0), &ep_p, NULL) == BM_OK,
                  "hw egm pass=%d mode=%d", pass, m);
            double ec = rel_l2((const float *)b_c.contents, cc, tot);
            double ea = rel_l2((const float *)b_ap.contents, apc, tot);
            CHECK(ec < 1e-5 && ea < 1e-5,
                  "hw egm pass=%d mode=%d c=%.2e ap=%.2e", pass, m, ec, ea);
        }
        free(ag); free(zg); free(pi); free(ep); free(cc); free(apc); free(euc);
    }

    // 3. Aiyagari: EQUILIBRIUM SRAM (B=8, na=64, nz=5), DISTRIBUTION non-monotone SRAM, EQUILIBRIUM GEN (na=520)
    for (int pass = 0; pass < 3; pass++) {
        uint32_t B = pass == 0 ? 8u : (pass == 1 ? 4u : 2u);
        uint32_t na = pass == 2 ? 520u : 64u;
        uint32_t nz = pass == 0 ? 5u : 3u;
        size_t tot = (size_t)B * nz * na;
        float *ag = (float *)malloc(na * sizeof(float));
        float *zg = (float *)malloc(nz * sizeof(float));
        float *pi = (float *)malloc(nz * nz * sizeof(float));
        float *ep = (float *)malloc(B * 5u * sizeof(float));
        float *api = (float *)malloc(tot * sizeof(float));
        build_aiyagari_sample(B, na, nz, ag, zg, pi, ep);
        bm_econ_aiyagari_params ap = make_aiy_p(B, na, nz);
        if (pass == 1) {
            ap.mode = BM_ECON_AIYAGARI_DISTRIBUTION;
            for (uint32_t b = 0u; b < B; b++) {
                for (uint32_t iz = 0u; iz < nz; iz++) {
                    for (uint32_t i = 0u; i < na; i++) {
                        double v = 0.4 * (double)ag[i] + 2.5 * (double)(iz + 1u) +
                                   2.0 * sin(0.35 * (double)(i + b));
                        if (v < (double)ag[0]) v = (double)ag[0];
                        if (v > (double)ag[na - 1u]) v = (double)ag[na - 1u];
                        api[(size_t)b * nz * na + iz * na + i] = (float)v;
                    }
                }
            }
        } else if (pass == 2) {
            ap.max_ge_iters = 36u;
            ap.max_egm_iters = 500u;
            ap.max_dist_iters = 4000u;
            ap.tol_egm = 1e-7f;
            ap.tol_dist = 1e-7f;
        }
        float *gc = (float *)malloc(tot * sizeof(float));
        float *eqc = (float *)malloc(B * 4u * sizeof(float));
        float *rsc = (float *)malloc(B * 2u * sizeof(float));
        CHECK(bm_cpu_econ_aiyagari_f32(ag, pass == 1 ? NULL : zg, pi,
                                       pass == 1 ? NULL : ep,
                                       pass == 1 ? api : NULL, gc, NULL, NULL,
                                       eqc, rsc, &ap, NULL) == BM_OK,
              "hw aiy cpu pass=%d", pass);
        id<MTLBuffer> b_a = make_sh(dev, ag, na * 4u);
        id<MTLBuffer> b_z = make_sh(dev, zg, nz * 4u);
        id<MTLBuffer> b_p = make_sh(dev, pi, nz * nz * 4u);
        id<MTLBuffer> b_e = make_sh(dev, ep, B * 20u);
        id<MTLBuffer> b_api = make_sh(dev, api, tot * 4u);
        id<MTLBuffer> b_g = make_sh(dev, NULL, tot * 4u);
        id<MTLBuffer> b_eq = make_sh(dev, NULL, B * 16u);
        id<MTLBuffer> b_rs = make_sh(dev, NULL, B * 8u);
        bm_gpu_econ *ctxs[3] = {ctx_gpu, ctx_het, ctx_auto};
        for (int m = 0; m < 3; m++) {
            CHECK(bm_gpu_econ_aiyagari_f32(
                      ctxs[m], ebuf(b_a, 0),
                      pass == 1 ? enull() : ebuf(b_z, 0), ebuf(b_p, 0),
                      pass == 1 ? enull() : ebuf(b_e, 0),
                      pass == 1 ? ebuf(b_api, 0) : enull(), ebuf(b_g, 0),
                      enull(), enull(), ebuf(b_eq, 0), ebuf(b_rs, 0), &ap,
                      NULL) == BM_OK,
                  "hw aiy pass=%d mode=%d", pass, m);
            double eg = rel_l2((const float *)b_g.contents, gc, tot);
            double eeq = rel_l2((const float *)b_eq.contents, eqc, B * 4u);
            CHECK(eg < 2e-4 && eeq < 1e-4,
                  "hw aiy pass=%d mode=%d g=%.2e eq=%.2e", pass, m, eg, eeq);
        }
        free(ag); free(zg); free(pi); free(ep); free(api);
        free(gc); free(eqc); free(rsc);
    }

    // 4. DSGE QZ: SG20 (B=32, N=12) and SG32 (B=8, N=24)
    for (int pass = 0; pass < 2; pass++) {
        uint32_t B = pass == 0 ? 32u : 8u;
        uint32_t N = pass == 0 ? 12u : 24u;
        uint32_t n1 = N / 2u, ns = 4u, H = pass == 0 ? 8u : 4u;
        size_t bn2 = (size_t)B * N * N, bnns = (size_t)B * N * ns;
        float *Ab = (float *)malloc(bn2 * 4u);
        float *Bb = (float *)malloc(bn2 * 4u);
        float *Cb = (float *)malloc(bnns * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            uint32_t want = (b + 2u < B) ? n1 : (b + 2u == B ? n1 + 1u : n1 - 1u);
            build_dsge_pencil(N, n1, ns, want, 1, &seed, Ab + (size_t)b * N * N,
                              Bb + (size_t)b * N * N, Cb + (size_t)b * N * ns);
        }
        bm_econ_dsge_qz_params dp = make_dsge_p(B, N, n1, ns, H);
        float *Pc = (float *)malloc(bn2 * 4u);
        float *Qc = (float *)malloc(bnns * 4u);
        float *Ic = (float *)malloc(bnns * H * 4u);
        float *Vc = (float *)malloc(bn2 * 4u);
        float *Rc = (float *)malloc(B * 8u);
        uint32_t *bkc = (uint32_t *)malloc(B * 4u);
        CHECK(bm_cpu_econ_dsge_qz_f32(Ab, Bb, Cb, Pc, Qc, bkc, Ic, Vc, Rc, &dp,
                                      NULL) == BM_OK,
              "hw dsge cpu pass=%d", pass);
        id<MTLBuffer> b_a = make_sh(dev, Ab, bn2 * 4u);
        id<MTLBuffer> b_b = make_sh(dev, Bb, bn2 * 4u);
        id<MTLBuffer> b_c = make_sh(dev, Cb, bnns * 4u);
        id<MTLBuffer> b_p = make_sh(dev, NULL, bn2 * 4u);
        id<MTLBuffer> b_q = make_sh(dev, NULL, bnns * 4u);
        id<MTLBuffer> b_bk = make_sh(dev, NULL, B * 4u);
        id<MTLBuffer> b_irf = make_sh(dev, NULL, bnns * H * 4u);
        id<MTLBuffer> b_cov = make_sh(dev, NULL, bn2 * 4u);
        id<MTLBuffer> b_rs = make_sh(dev, NULL, B * 8u);
        bm_gpu_econ *ctxs[3] = {ctx_gpu, ctx_het, ctx_auto};
        for (int m = 0; m < 3; m++) {
            CHECK(bm_gpu_econ_dsge_qz_f32(
                      ctxs[m], ebuf(b_a, 0), ebuf(b_b, 0), ebuf(b_c, 0),
                      ebuf(b_p, 0), ebuf(b_q, 0), ebuf(b_bk, 0),
                      ebuf(b_irf, 0), ebuf(b_cov, 0), ebuf(b_rs, 0), &dp,
                      NULL) == BM_OK,
                  "hw dsge pass=%d mode=%d", pass, m);
            CHECK(memcmp(b_bk.contents, bkc, B * 4u) == 0,
                  "hw dsge pass=%d mode=%d BK exact match", pass, m);
            double ep = rel_l2((const float *)b_p.contents, Pc, bn2);
            double eq = rel_l2((const float *)b_q.contents, Qc, bnns);
            double ec = rel_l2((const float *)b_cov.contents, Vc, bn2);
            double ei = rel_l2((const float *)b_irf.contents, Ic, bnns * H);
            CHECK(ep < 1e-5 && eq < 1e-5 && ec < 1e-5 && ei < 1e-5,
                  "hw dsge pass=%d mode=%d P=%.2e Q=%.2e cov=%.2e irf=%.2e",
                  pass, m, ep, eq, ec, ei);
        }
        free(Ab); free(Bb); free(Cb); free(Pc); free(Qc); free(Ic); free(Vc);
        free(Rc); free(bkc);
    }

    // 5. MFG HJB: SRAM (<128: 64x2, 32x4), SRAM (>=128 PCR: 256x4), GEN (64x5, 520x2)
    const uint32_t mfg_cfg[5][3] = {
        {16u, 64u, 2u}, {8u, 32u, 4u}, {8u, 256u, 4u}, {4u, 64u, 5u}, {2u, 520u, 2u}
    };
    for (int pass = 0; pass < 5; pass++) {
        uint32_t B = mfg_cfg[pass][0], na = mfg_cfg[pass][1],
                 nz = mfg_cfg[pass][2];
        size_t tot = (size_t)B * nz * na;
        float *ag = (float *)malloc(na * 4u);
        float *zg = (float *)malloc(nz * 4u);
        float *lm = (float *)malloc(nz * nz * 4u);
        float *ep = (float *)malloc(B * 16u);
        build_curved_grid(na, 0.0, 20.0, 1.4, ag);
        for (uint32_t iz = 0u; iz < nz; iz++) {
            zg[iz] = 0.6f + 1.0f * (float)iz / (float)(nz > 1u ? nz - 1u : 1u);
        }
        build_poisson_gen(nz, 0.35f, lm);
        for (uint32_t b = 0u; b < B; b++) {
            ep[b * 4u + 0u] = 0.05f + 0.004f * (float)(b % 4u);
            ep[b * 4u + 1u] = (b % 2u == 0u) ? 2.0f : 1.5f;
            ep[b * 4u + 2u] = 0.03f;
            ep[b * 4u + 3u] = 1.0f;
        }
        bm_econ_mfg_hjb_params mp = make_mfg_p(B, na, nz);
        mp.max_hjb_iters = 60u;
        mp.max_kfe_iters = 200u;
        float *vc = (float *)malloc(tot * 4u);
        float *cc = (float *)malloc(tot * 4u);
        float *gc = (float *)malloc(tot * 4u);
        float *sc = (float *)malloc(tot * 4u);
        float *rc = (float *)malloc(B * 12u);
        CHECK(bm_cpu_econ_mfg_hjb_f32(ag, zg, lm, ep, NULL, vc, cc, gc, sc, rc,
                                      &mp, NULL) == BM_OK,
              "hw mfg cpu pass=%d", pass);
        id<MTLBuffer> b_a = make_sh(dev, ag, na * 4u);
        id<MTLBuffer> b_z = make_sh(dev, zg, nz * 4u);
        id<MTLBuffer> b_l = make_sh(dev, lm, nz * nz * 4u);
        id<MTLBuffer> b_e = make_sh(dev, ep, B * 16u);
        id<MTLBuffer> b_v = make_sh(dev, NULL, tot * 4u);
        id<MTLBuffer> b_c = make_sh(dev, NULL, tot * 4u);
        id<MTLBuffer> b_g = make_sh(dev, NULL, tot * 4u);
        id<MTLBuffer> b_s = make_sh(dev, NULL, tot * 4u);
        id<MTLBuffer> b_r = make_sh(dev, NULL, B * 12u);
        bm_gpu_econ *ctxs[3] = {ctx_gpu, ctx_het, ctx_auto};
        for (int m = 0; m < 3; m++) {
            CHECK(bm_gpu_econ_mfg_hjb_f32(ctxs[m], ebuf(b_a, 0), ebuf(b_z, 0),
                                          ebuf(b_l, 0), ebuf(b_e, 0), enull(),
                                          ebuf(b_v, 0), ebuf(b_c, 0),
                                          ebuf(b_g, 0), ebuf(b_s, 0),
                                          ebuf(b_r, 0), &mp, NULL) == BM_OK,
                  "hw mfg pass=%d mode=%d", pass, m);
            double ev = rel_l2((const float *)b_v.contents, vc, tot);
            double eg = rel_l2((const float *)b_g.contents, gc, tot);
            CHECK(ev < 1e-5 && eg < 1e-4,
                  "hw mfg pass=%d mode=%d v=%.2e g=%.2e", pass, m, ev, eg);
        }
        free(ag); free(zg); free(lm); free(ep);
        free(vc); free(cc); free(gc); free(sc); free(rc);
    }

    // 6. Walras: SG32 (B=32, N=16, H=24) and GEN (B=8, N=40, H=16)
    for (int pass = 0; pass < 2; pass++) {
        uint32_t B = pass == 0 ? 32u : 8u;
        uint32_t N = pass == 0 ? 16u : 40u;
        uint32_t H = pass == 0 ? 24u : 16u;
        size_t bhn = (size_t)B * H * N, bn = (size_t)B * N;
        float *al = (float *)malloc(bhn * 4u);
        float *en = (float *)malloc(bhn * 4u);
        float *sg = (float *)malloc((size_t)B * H * 4u);
        build_walras_batch(B, N, H, 0, &seed, al, en, sg);
        bm_econ_walras_params wp = make_wal_p(B, N, H);
        float *pc = (float *)malloc(bn * 4u);
        float *zc = (float *)malloc(bn * 4u);
        float *stc = (float *)malloc(B * 12u);
        CHECK(bm_cpu_econ_walras_f32(al, en, sg, NULL, pc, zc, stc, &wp,
                                     NULL) == BM_OK,
              "hw wal cpu pass=%d", pass);
        id<MTLBuffer> b_a = make_sh(dev, al, bhn * 4u);
        id<MTLBuffer> b_e = make_sh(dev, en, bhn * 4u);
        id<MTLBuffer> b_s = make_sh(dev, sg, (size_t)B * H * 4u);
        id<MTLBuffer> b_p = make_sh(dev, NULL, bn * 4u);
        id<MTLBuffer> b_z = make_sh(dev, NULL, bn * 4u);
        id<MTLBuffer> b_st = make_sh(dev, NULL, B * 12u);
        bm_gpu_econ *ctxs[3] = {ctx_gpu, ctx_het, ctx_auto};
        for (int m = 0; m < 3; m++) {
            CHECK(bm_gpu_econ_walras_f32(ctxs[m], ebuf(b_a, 0), ebuf(b_e, 0),
                                         ebuf(b_s, 0), enull(), ebuf(b_p, 0),
                                         ebuf(b_z, 0), ebuf(b_st, 0), &wp,
                                         NULL) == BM_OK,
                  "hw wal pass=%d mode=%d", pass, m);
            double ep = rel_l2((const float *)b_p.contents, pc, bn);
            CHECK(ep < 1e-5, "hw wal pass=%d mode=%d p=%.2e", pass, m, ep);
        }
        free(al); free(en); free(sg); free(pc); free(zc); free(stc);
    }
    (void)q;
}

// B. Strict check_range Before CPU + 4-Mode MTLStorageModePrivate + NONFINITE > RANGE
static void test_hw_validation_and_private(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q,
                                           bm_gpu_econ *ctx_cpu,
                                           bm_gpu_econ *ctx_gpu,
                                           bm_gpu_econ *ctx_het,
                                           bm_gpu_econ *ctx_auto)
{
    // set_split validation
    CHECK(bm_gpu_econ_set_split(NULL, 0.5f) == BM_ERR_ARG, "set_split NULL");
    CHECK(bm_gpu_econ_set_split(ctx_het, NAN) == BM_ERR_NONFINITE,
          "set_split NaN");
    CHECK(bm_gpu_econ_set_split(ctx_het, -0.1f) == BM_ERR_RANGE,
          "set_split <0");
    CHECK(bm_gpu_econ_set_split(ctx_het, 1.0f) == BM_ERR_RANGE,
          "set_split ==1");
    CHECK(bm_gpu_econ_set_split(ctx_het, 0.0f) == BM_OK, "set_split 0");

    // 1. VFI private matrix + check_range before CPU + single-thread NaN > RANGE
    {
        uint32_t B = 1u, nk = 32u, nz = 3u;
        size_t tot = (size_t)B * nz * nk;
        float kg[32], zg[3], pi[9], ep[4] = {0.93f, 2.0f, 0.35f, 0.10f};
        build_curved_grid(nk, 0.8, 10.0, 1.3, kg);
        build_rouwenhorst(nz, 0.85, 0.15, zg, pi);
        bm_econ_vfi_params vp = make_vfi_p(B, nk, nz);
        vp.max_iters = 80u;
        float vc[96], pkc[96];
        bm_econ_info icpu;
        CHECK(bm_cpu_econ_vfi_f32(kg, zg, pi, ep, NULL, vc, pkc, NULL, NULL,
                                  NULL, &vp, &icpu) == BM_OK,
              "priv vfi cpu ref");

        id<MTLBuffer> sk = make_sh(dev, kg, nk * 4u);
        id<MTLBuffer> sz = make_sh(dev, zg, nz * 4u);
        id<MTLBuffer> sp = make_sh(dev, pi, nz * nz * 4u);
        id<MTLBuffer> se = make_sh(dev, ep, 16u);
        id<MTLBuffer> sv = make_sh(dev, NULL, tot * 4u);
        id<MTLBuffer> spk = make_sh(dev, NULL, tot * 4u);
        id<MTLBuffer> tiny = make_sh(dev, NULL, 16u);

        // Strict check_range BEFORE BM_ECON_CPU (undersized optional resid_out, misaligned off=2, wrap)
        CHECK(bm_gpu_econ_vfi_f32(ctx_cpu, ebuf(sk, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(sv, 0), ebuf(spk, 0), enull(), enull(),
                                  ebuf(tiny, 16u), &vp, NULL) == BM_ERR_ARG,
              "vfi CPU check_range undersized opt");
        CHECK(bm_gpu_econ_vfi_f32(ctx_cpu, ebuf(sk, 2u), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(sv, 0), ebuf(spk, 0), enull(), enull(),
                                  enull(), &vp, NULL) == BM_ERR_ARG,
              "vfi CPU misaligned off=2");
        CHECK(bm_gpu_econ_vfi_f32(ctx_cpu, ebuf(sk, SIZE_MAX - 8u), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(sv, 0), ebuf(spk, 0), enull(), enull(),
                                  enull(), &vp, NULL) == BM_ERR_ARG,
              "vfi CPU wrap off");

        id<MTLBuffer> pk_p = make_priv(dev, q, kg, nk * 4u);
        id<MTLBuffer> pv = make_priv(dev, q, NULL, tot * 4u);
        id<MTLBuffer> ppk = make_priv(dev, q, NULL, tot * 4u);
        CHECK(bm_gpu_econ_vfi_f32(ctx_cpu, ebuf(pk_p, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(pv, 0), ebuf(ppk, 0), enull(), enull(),
                                  enull(), &vp, NULL) == BM_ERR_ARG,
              "vfi priv CPU rejected");
        CHECK(bm_gpu_econ_vfi_f32(ctx_het, ebuf(pk_p, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(pv, 0), ebuf(ppk, 0), enull(), enull(),
                                  enull(), &vp, NULL) == BM_ERR_ARG,
              "vfi priv HETERO rejected");
        bm_econ_info ipriv;
        CHECK(bm_gpu_econ_vfi_f32(ctx_auto, ebuf(pk_p, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(pv, 0), ebuf(ppk, 0), enull(), enull(),
                                  enull(), &vp, &ipriv) == BM_OK,
              "vfi priv AUTO B=1 accepted");
        float vg[96];
        read_priv(dev, q, pv, vg, tot * 4u);
        CHECK(rel_l2(vg, vc, tot) < 1e-5, "vfi priv AUTO parity %.2e",
              rel_l2(vg, vc, tot));
        CHECK(fabs(ipriv.total_value - icpu.total_value) /
                      (1.0 + fabs(icpu.total_value)) <
                  1e-5,
              "vfi priv total_value parity");

        // Private NONFINITE > RANGE (single-thread NaN + range violation)
        float kg_bad[32];
        memcpy(kg_bad, kg, sizeof kg_bad);
        kg_bad[2] = kg_bad[1]; // RANGE (non-monotone)
        kg_bad[17] = NAN;      // single-thread NONFINITE
        id<MTLBuffer> pk_nan = make_priv(dev, q, kg_bad, nk * 4u);
        CHECK(bm_gpu_econ_vfi_f32(ctx_gpu, ebuf(pk_nan, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(pv, 0), ebuf(ppk, 0), enull(), enull(),
                                  enull(), &vp, NULL) == BM_ERR_NONFINITE,
              "vfi priv NONFINITE > RANGE (info==NULL)");
        kg_bad[17] = kg[17];
        id<MTLBuffer> pk_rng = make_priv(dev, q, kg_bad, nk * 4u);
        CHECK(bm_gpu_econ_vfi_f32(ctx_gpu, ebuf(pk_rng, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(pv, 0), ebuf(ppk, 0), enull(), enull(),
                                  enull(), &vp, &ipriv) == BM_ERR_RANGE,
              "vfi priv RANGE");
    }

    // 2. EGM private matrix + NONFINITE > RANGE
    {
        uint32_t B = 1u, na = 32u, nz = 3u;
        size_t tot = (size_t)B * nz * na;
        float ag[32], zg[3], pi[9], ep[4] = {0.95f, 2.0f, 0.03f, 1.0f};
        build_curved_grid(na, 0.0, 20.0, 1.5, ag);
        build_rouwenhorst(nz, 0.90, 0.25, zg, pi);
        bm_econ_egm_params ep_p = make_egm_p(B, na, nz);
        ep_p.max_iters = 200u;
        float cc[96], apc[96];
        CHECK(bm_cpu_econ_egm_f32(ag, zg, pi, ep, NULL, cc, apc, NULL, &ep_p,
                                  NULL) == BM_OK,
              "priv egm cpu ref");
        id<MTLBuffer> pa = make_priv(dev, q, ag, na * 4u);
        id<MTLBuffer> sz = make_sh(dev, zg, nz * 4u);
        id<MTLBuffer> sp = make_sh(dev, pi, nz * nz * 4u);
        id<MTLBuffer> se = make_sh(dev, ep, 16u);
        id<MTLBuffer> pc = make_priv(dev, q, NULL, tot * 4u);
        id<MTLBuffer> pap = make_priv(dev, q, NULL, tot * 4u);
        CHECK(bm_gpu_econ_egm_f32(ctx_cpu, ebuf(pa, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(pc, 0), ebuf(pap, 0), enull(), &ep_p,
                                  NULL) == BM_ERR_ARG,
              "egm priv CPU rejected");
        CHECK(bm_gpu_econ_egm_f32(ctx_het, ebuf(pa, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(pc, 0), ebuf(pap, 0), enull(), &ep_p,
                                  NULL) == BM_ERR_ARG,
              "egm priv HETERO rejected");
        CHECK(bm_gpu_econ_egm_f32(ctx_auto, ebuf(pa, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(pc, 0), ebuf(pap, 0), enull(), &ep_p,
                                  NULL) == BM_OK,
              "egm priv AUTO B=1");
        float cg[96];
        read_priv(dev, q, pc, cg, tot * 4u);
        CHECK(rel_l2(cg, cc, tot) < 1e-5, "egm priv AUTO parity %.2e",
              rel_l2(cg, cc, tot));
        float ep_bad[4] = {1.5f, 2.0f, 0.03f, NAN}; // RANGE + NONFINITE
        id<MTLBuffer> pe_bad = make_priv(dev, q, ep_bad, 16u);
        CHECK(bm_gpu_econ_egm_f32(ctx_gpu, ebuf(pa, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(pe_bad, 0), enull(),
                                  ebuf(pc, 0), ebuf(pap, 0), enull(), &ep_p,
                                  NULL) == BM_ERR_NONFINITE,
              "egm priv NONFINITE > RANGE");
    }

    // 3. Aiyagari private matrix + total_value parity + NONFINITE > RANGE
    {
        uint32_t B = 1u, na = 32u, nz = 3u;
        size_t tot = (size_t)B * nz * na;
        float ag[32], zg[3], pi[9], ep[5];
        build_aiyagari_sample(B, na, nz, ag, zg, pi, ep);
        bm_econ_aiyagari_params ap = make_aiy_p(B, na, nz);
        ap.max_ge_iters = 20u; ap.max_egm_iters = 200u; ap.max_dist_iters = 800u;
        float gc[96], eqc[4];
        bm_econ_info icpu, ipriv;
        CHECK(bm_cpu_econ_aiyagari_f32(ag, zg, pi, ep, NULL, gc, NULL, NULL,
                                       eqc, NULL, &ap, &icpu) == BM_OK,
              "priv aiy cpu ref");
        id<MTLBuffer> pa = make_priv(dev, q, ag, na * 4u);
        id<MTLBuffer> sz = make_sh(dev, zg, nz * 4u);
        id<MTLBuffer> sp = make_sh(dev, pi, nz * nz * 4u);
        id<MTLBuffer> se = make_sh(dev, ep, 20u);
        id<MTLBuffer> pg = make_priv(dev, q, NULL, tot * 4u);
        id<MTLBuffer> peq = make_priv(dev, q, NULL, 16u);
        CHECK(bm_gpu_econ_aiyagari_f32(ctx_cpu, ebuf(pa, 0), ebuf(sz, 0),
                                       ebuf(sp, 0), ebuf(se, 0), enull(),
                                       ebuf(pg, 0), enull(), enull(),
                                       ebuf(peq, 0), enull(), &ap, NULL) ==
                  BM_ERR_ARG,
              "aiy priv CPU rejected");
        CHECK(bm_gpu_econ_aiyagari_f32(ctx_het, ebuf(pa, 0), ebuf(sz, 0),
                                       ebuf(sp, 0), ebuf(se, 0), enull(),
                                       ebuf(pg, 0), enull(), enull(),
                                       ebuf(peq, 0), enull(), &ap, NULL) ==
                  BM_ERR_ARG,
              "aiy priv HETERO rejected");
        CHECK(bm_gpu_econ_aiyagari_f32(ctx_auto, ebuf(pa, 0), ebuf(sz, 0),
                                       ebuf(sp, 0), ebuf(se, 0), enull(),
                                       ebuf(pg, 0), enull(), enull(),
                                       ebuf(peq, 0), enull(), &ap, &ipriv) ==
                  BM_OK,
              "aiy priv AUTO B=1");
        float eqg[4];
        read_priv(dev, q, peq, eqg, 16u);
        CHECK(rel_l2(eqg, eqc, 4u) < 1e-4, "aiy priv eq parity %.2e",
              rel_l2(eqg, eqc, 4u));
        CHECK(fabs(ipriv.total_value - icpu.total_value) /
                      (1.0 + fabs(icpu.total_value)) <
                  1e-4,
              "aiy priv total_value (K^s) %.5f vs %.5f", ipriv.total_value,
              icpu.total_value);
        float ep_bad[5] = {-0.5f, 2.0f, 0.36f, 0.08f, NAN};
        id<MTLBuffer> pe_bad = make_priv(dev, q, ep_bad, 20u);
        CHECK(bm_gpu_econ_aiyagari_f32(ctx_gpu, ebuf(pa, 0), ebuf(sz, 0),
                                       ebuf(sp, 0), ebuf(pe_bad, 0), enull(),
                                       ebuf(pg, 0), enull(), enull(),
                                       ebuf(peq, 0), enull(), &ap, NULL) ==
                  BM_ERR_NONFINITE,
              "aiy priv NONFINITE > RANGE");
    }

    // 4. DSGE QZ private matrix + NONFINITE
    {
        uint32_t seed = 18344u;
        float A[64], B[64], C[16], Pc[64], Qc[16];
        uint32_t bkc[1];
        build_dsge_pencil(8u, 4u, 2u, 4u, 1, &seed, A, B, C);
        bm_econ_dsge_qz_params dp = make_dsge_p(1u, 8u, 4u, 2u, 0u);
        CHECK(bm_cpu_econ_dsge_qz_f32(A, B, C, Pc, Qc, bkc, NULL, NULL, NULL,
                                      &dp, NULL) == BM_OK,
              "priv dsge cpu ref");
        id<MTLBuffer> pa = make_priv(dev, q, A, 64u * 4u);
        id<MTLBuffer> pb = make_priv(dev, q, B, 64u * 4u);
        id<MTLBuffer> pc = make_priv(dev, q, C, 16u * 4u);
        id<MTLBuffer> pp = make_priv(dev, q, NULL, 64u * 4u);
        id<MTLBuffer> pq = make_priv(dev, q, NULL, 16u * 4u);
        id<MTLBuffer> pbk = make_priv(dev, q, NULL, 16u);
        CHECK(bm_gpu_econ_dsge_qz_f32(ctx_cpu, ebuf(pa, 0), ebuf(pb, 0),
                                      ebuf(pc, 0), ebuf(pp, 0), ebuf(pq, 0),
                                      ebuf(pbk, 0), enull(), enull(), enull(),
                                      &dp, NULL) == BM_ERR_ARG,
              "dsge priv CPU rejected");
        CHECK(bm_gpu_econ_dsge_qz_f32(ctx_het, ebuf(pa, 0), ebuf(pb, 0),
                                      ebuf(pc, 0), ebuf(pp, 0), ebuf(pq, 0),
                                      ebuf(pbk, 0), enull(), enull(), enull(),
                                      &dp, NULL) == BM_ERR_ARG,
              "dsge priv HETERO rejected");
        CHECK(bm_gpu_econ_dsge_qz_f32(ctx_auto, ebuf(pa, 0), ebuf(pb, 0),
                                      ebuf(pc, 0), ebuf(pp, 0), ebuf(pq, 0),
                                      ebuf(pbk, 0), enull(), enull(), enull(),
                                      &dp, NULL) == BM_OK,
              "dsge priv AUTO B=1");
        float Pg[64];
        read_priv(dev, q, pp, Pg, 64u * 4u);
        CHECK(rel_l2(Pg, Pc, 64u) < 1e-5, "dsge priv P parity %.2e",
              rel_l2(Pg, Pc, 64u));
        A[19] = NAN;
        id<MTLBuffer> pa_nan = make_priv(dev, q, A, 64u * 4u);
        CHECK(bm_gpu_econ_dsge_qz_f32(ctx_gpu, ebuf(pa_nan, 0), ebuf(pb, 0),
                                      ebuf(pc, 0), ebuf(pp, 0), ebuf(pq, 0),
                                      ebuf(pbk, 0), enull(), enull(), enull(),
                                      &dp, NULL) == BM_ERR_NONFINITE,
              "dsge priv single-thread NaN");
    }

    // 5. MFG private matrix + NONFINITE > RANGE
    {
        uint32_t B = 1u, na = 32u, nz = 2u;
        size_t tot = (size_t)B * nz * na;
        float ag[32], zg[2] = {0.7f, 1.3f}, lm[4], ep[4] = {0.05f, 2.0f, 0.03f, 1.0f};
        build_curved_grid(na, 0.0, 20.0, 1.4, ag);
        build_poisson_gen(nz, 0.35f, lm);
        bm_econ_mfg_hjb_params mp = make_mfg_p(B, na, nz);
        float vc[64], cc[64], gc[64];
        CHECK(bm_cpu_econ_mfg_hjb_f32(ag, zg, lm, ep, NULL, vc, cc, gc, NULL,
                                      NULL, &mp, NULL) == BM_OK,
              "priv mfg cpu ref");
        id<MTLBuffer> pa = make_priv(dev, q, ag, na * 4u);
        id<MTLBuffer> sz = make_sh(dev, zg, nz * 4u);
        id<MTLBuffer> sl = make_sh(dev, lm, nz * nz * 4u);
        id<MTLBuffer> se = make_sh(dev, ep, 16u);
        id<MTLBuffer> pv = make_priv(dev, q, NULL, tot * 4u);
        id<MTLBuffer> pc = make_priv(dev, q, NULL, tot * 4u);
        id<MTLBuffer> pg = make_priv(dev, q, NULL, tot * 4u);
        CHECK(bm_gpu_econ_mfg_hjb_f32(ctx_cpu, ebuf(pa, 0), ebuf(sz, 0),
                                      ebuf(sl, 0), ebuf(se, 0), enull(),
                                      ebuf(pv, 0), ebuf(pc, 0), ebuf(pg, 0),
                                      enull(), enull(), &mp, NULL) == BM_ERR_ARG,
              "mfg priv CPU rejected");
        CHECK(bm_gpu_econ_mfg_hjb_f32(ctx_het, ebuf(pa, 0), ebuf(sz, 0),
                                      ebuf(sl, 0), ebuf(se, 0), enull(),
                                      ebuf(pv, 0), ebuf(pc, 0), ebuf(pg, 0),
                                      enull(), enull(), &mp, NULL) == BM_ERR_ARG,
              "mfg priv HETERO rejected");
        CHECK(bm_gpu_econ_mfg_hjb_f32(ctx_auto, ebuf(pa, 0), ebuf(sz, 0),
                                      ebuf(sl, 0), ebuf(se, 0), enull(),
                                      ebuf(pv, 0), ebuf(pc, 0), ebuf(pg, 0),
                                      enull(), enull(), &mp, NULL) == BM_OK,
              "mfg priv AUTO B=1");
        float vg[64];
        read_priv(dev, q, pv, vg, tot * 4u);
        CHECK(rel_l2(vg, vc, tot) < 1e-5, "mfg priv V parity %.2e",
              rel_l2(vg, vc, tot));
        float lm_bad[4] = {0.5f, 0.5f, 0.35f, NAN};
        id<MTLBuffer> pl_bad = make_priv(dev, q, lm_bad, 16u);
        CHECK(bm_gpu_econ_mfg_hjb_f32(ctx_gpu, ebuf(pa, 0), ebuf(sz, 0),
                                      ebuf(pl_bad, 0), ebuf(se, 0), enull(),
                                      ebuf(pv, 0), ebuf(pc, 0), ebuf(pg, 0),
                                      enull(), enull(), &mp, NULL) ==
                  BM_ERR_NONFINITE,
              "mfg priv NONFINITE > RANGE");
    }

    // 6. Walras private matrix + NONFINITE > RANGE
    {
        uint32_t seed = 18366u;
        float al[64], en[64], sg[8], pc[8], zc[8];
        build_walras_batch(1u, 8u, 8u, 0, &seed, al, en, sg);
        bm_econ_walras_params wp = make_wal_p(1u, 8u, 8u);
        CHECK(bm_cpu_econ_walras_f32(al, en, sg, NULL, pc, zc, NULL, &wp,
                                     NULL) == BM_OK,
              "priv wal cpu ref");
        id<MTLBuffer> pa = make_priv(dev, q, al, 64u * 4u);
        id<MTLBuffer> pe = make_priv(dev, q, en, 64u * 4u);
        id<MTLBuffer> ps = make_priv(dev, q, sg, 8u * 4u);
        id<MTLBuffer> pp = make_priv(dev, q, NULL, 8u * 4u);
        id<MTLBuffer> pz = make_priv(dev, q, NULL, 8u * 4u);
        CHECK(bm_gpu_econ_walras_f32(ctx_cpu, ebuf(pa, 0), ebuf(pe, 0),
                                     ebuf(ps, 0), enull(), ebuf(pp, 0),
                                     ebuf(pz, 0), enull(), &wp, NULL) ==
                  BM_ERR_ARG,
              "wal priv CPU rejected");
        CHECK(bm_gpu_econ_walras_f32(ctx_het, ebuf(pa, 0), ebuf(pe, 0),
                                     ebuf(ps, 0), enull(), ebuf(pp, 0),
                                     ebuf(pz, 0), enull(), &wp, NULL) ==
                  BM_ERR_ARG,
              "wal priv HETERO rejected");
        CHECK(bm_gpu_econ_walras_f32(ctx_auto, ebuf(pa, 0), ebuf(pe, 0),
                                     ebuf(ps, 0), enull(), ebuf(pp, 0),
                                     ebuf(pz, 0), enull(), &wp, NULL) == BM_OK,
              "wal priv AUTO B=1");
        float pg[8];
        read_priv(dev, q, pp, pg, 8u * 4u);
        CHECK(rel_l2(pg, pc, 8u) < 1e-5, "wal priv P parity %.2e",
              rel_l2(pg, pc, 8u));
        al[0] = -1.0f; al[37] = NAN;
        id<MTLBuffer> pa_bad = make_priv(dev, q, al, 64u * 4u);
        CHECK(bm_gpu_econ_walras_f32(ctx_gpu, ebuf(pa_bad, 0), ebuf(pe, 0),
                                     ebuf(ps, 0), enull(), ebuf(pp, 0),
                                     ebuf(pz, 0), enull(), &wp, NULL) ==
                  BM_ERR_NONFINITE,
              "wal priv NONFINITE > RANGE");
    }
}

// C. Single-CB Chaining of All 6 _encode APIs at off4=4u Between 0xA5 Canaries
//    + Pre-Encoder Atomicity + 8 Concurrent In-Flight CBs
static void test_hw_single_cb_encode_and_inflight(id<MTLDevice> dev,
                                                  id<MTLCommandQueue> q,
                                                  bm_gpu_econ *ctx_gpu)
{
    const size_t off4 = 4u;
    uint32_t seed = 18388u;

    // Prepare CPU references for all 6 pillars
    float kg[32], ag[32], zg[3], pi[9], lam[9];
    build_curved_grid(32u, 0.8, 10.0, 1.3, kg);
    build_curved_grid(32u, 0.0, 20.0, 1.5, ag);
    build_rouwenhorst(3u, 0.88, 0.20, zg, pi);
    build_poisson_gen(3u, 0.35f, lam);

    // 1. VFI
    float ep_v[8] = {0.93f, 2.0f, 0.35f, 0.10f, 0.94f, 1.5f, 0.36f, 0.08f};
    bm_econ_vfi_params vp = make_vfi_p(2u, 32u, 3u);
    vp.max_iters = 80u;
    float v_ref[192], pk_ref[192];
    CHECK(bm_cpu_econ_vfi_f32(kg, zg, pi, ep_v, NULL, v_ref, pk_ref, NULL, NULL,
                              NULL, &vp, NULL) == BM_OK,
          "enc vfi ref");

    // 2. EGM
    float ep_e[8] = {0.95f, 2.0f, 0.03f, 1.0f, 0.94f, 1.5f, 0.025f, 1.0f};
    bm_econ_egm_params ep = make_egm_p(2u, 32u, 3u);
    ep.max_iters = 160u;
    float c_ref[192], ap_ref[192];
    CHECK(bm_cpu_econ_egm_f32(ag, zg, pi, ep_e, NULL, c_ref, ap_ref, NULL, &ep,
                              NULL) == BM_OK,
          "enc egm ref");

    // 3. Aiyagari (use separate ag_a, zg_a, pi_a so VFI/EGM/MFG inputs stay intact)
    float ag_a[32], zg_a[3], pi_a[9], ep_a[10];
    build_aiyagari_sample(2u, 32u, 3u, ag_a, zg_a, pi_a, ep_a);
    bm_econ_aiyagari_params ap = make_aiy_p(2u, 32u, 3u);
    ap.max_ge_iters = 20u; ap.max_egm_iters = 200u; ap.max_dist_iters = 600u;
    float g_ref[192], eq_ref[8];
    CHECK(bm_cpu_econ_aiyagari_f32(ag_a, zg_a, pi_a, ep_a, NULL, g_ref, NULL, NULL,
                                   eq_ref, NULL, &ap, NULL) == BM_OK,
          "enc aiy ref");

    // 4. DSGE QZ
    float Ad[2 * 64], Bd[2 * 64], Cd[2 * 16], P_ref[2 * 64], Q_ref[2 * 16];
    uint32_t bk_ref[2];
    build_dsge_pencil(8u, 4u, 2u, 4u, 1, &seed, Ad, Bd, Cd);
    build_dsge_pencil(8u, 4u, 2u, 4u, 1, &seed, Ad + 64, Bd + 64, Cd + 16);
    bm_econ_dsge_qz_params dp = make_dsge_p(2u, 8u, 4u, 2u, 0u);
    CHECK(bm_cpu_econ_dsge_qz_f32(Ad, Bd, Cd, P_ref, Q_ref, bk_ref, NULL, NULL,
                                  NULL, &dp, NULL) == BM_OK,
          "enc dsge ref");

    // 5. MFG
    float ep_m[8] = {0.05f, 2.0f, 0.03f, 1.0f, 0.055f, 1.5f, 0.03f, 1.0f};
    bm_econ_mfg_hjb_params mp = make_mfg_p(2u, 32u, 3u);
    mp.max_hjb_iters = 50u; mp.max_kfe_iters = 150u;
    float vm_ref[192], cm_ref[192], gm_ref[192];
    CHECK(bm_cpu_econ_mfg_hjb_f32(ag, zg, lam, ep_m, NULL, vm_ref, cm_ref,
                                  gm_ref, NULL, NULL, &mp, NULL) == BM_OK,
          "enc mfg ref");

    // 6. Walras
    float wal_a[2 * 64], wal_e[2 * 64], wal_s[2 * 8], wp_ref[16], wz_ref[16];
    build_walras_batch(2u, 8u, 8u, 0, &seed, wal_a, wal_e, wal_s);
    bm_econ_walras_params wp = make_wal_p(2u, 8u, 8u);
    CHECK(bm_cpu_econ_walras_f32(wal_a, wal_e, wal_s, NULL, wp_ref, wz_ref,
                                 NULL, &wp, NULL) == BM_OK,
          "enc wal ref");

    // Allocate off4=4u canary buffers for EVERY slot
    id<MTLBuffer> b_kg = make_canary(dev, kg, 32u * 4u, off4);
    id<MTLBuffer> b_ag = make_canary(dev, ag, 32u * 4u, off4);
    id<MTLBuffer> b_zg = make_canary(dev, zg, 3u * 4u, off4);
    id<MTLBuffer> b_pi = make_canary(dev, pi, 9u * 4u, off4);
    id<MTLBuffer> b_lm = make_canary(dev, lam, 9u * 4u, off4);

    id<MTLBuffer> b_epv = make_canary(dev, ep_v, 8u * 4u, off4);
    id<MTLBuffer> b_vo = make_canary(dev, NULL, 192u * 4u, off4);
    id<MTLBuffer> b_pko = make_canary(dev, NULL, 192u * 4u, off4);
    id<MTLBuffer> b_sv = make_canary(dev, NULL, 32u, off4);

    id<MTLBuffer> b_epe = make_canary(dev, ep_e, 8u * 4u, off4);
    id<MTLBuffer> b_co = make_canary(dev, NULL, 192u * 4u, off4);
    id<MTLBuffer> b_apo = make_canary(dev, NULL, 192u * 4u, off4);
    id<MTLBuffer> b_se = make_canary(dev, NULL, 32u, off4);

    id<MTLBuffer> b_aga = make_canary(dev, ag_a, 32u * 4u, off4);
    id<MTLBuffer> b_zga = make_canary(dev, zg_a, 3u * 4u, off4);
    id<MTLBuffer> b_pia = make_canary(dev, pi_a, 9u * 4u, off4);
    id<MTLBuffer> b_epa = make_canary(dev, ep_a, 10u * 4u, off4);
    id<MTLBuffer> b_go = make_canary(dev, NULL, 192u * 4u, off4);
    id<MTLBuffer> b_eqo = make_canary(dev, NULL, 8u * 4u, off4);
    id<MTLBuffer> b_sa = make_canary(dev, NULL, 32u, off4);

    id<MTLBuffer> b_ad = make_canary(dev, Ad, 128u * 4u, off4);
    id<MTLBuffer> b_bd = make_canary(dev, Bd, 128u * 4u, off4);
    id<MTLBuffer> b_cd = make_canary(dev, Cd, 32u * 4u, off4);
    id<MTLBuffer> b_po = make_canary(dev, NULL, 128u * 4u, off4);
    id<MTLBuffer> b_qo = make_canary(dev, NULL, 32u * 4u, off4);
    id<MTLBuffer> b_bko = make_canary(dev, NULL, 2u * 4u, off4);
    id<MTLBuffer> b_sd = make_canary(dev, NULL, 32u, off4);

    id<MTLBuffer> b_epm = make_canary(dev, ep_m, 8u * 4u, off4);
    id<MTLBuffer> b_vmo = make_canary(dev, NULL, 192u * 4u, off4);
    id<MTLBuffer> b_cmo = make_canary(dev, NULL, 192u * 4u, off4);
    id<MTLBuffer> b_gmo = make_canary(dev, NULL, 192u * 4u, off4);
    id<MTLBuffer> b_sm = make_canary(dev, NULL, 32u, off4);

    id<MTLBuffer> b_wa = make_canary(dev, wal_a, 128u * 4u, off4);
    id<MTLBuffer> b_we = make_canary(dev, wal_e, 128u * 4u, off4);
    id<MTLBuffer> b_ws = make_canary(dev, wal_s, 16u * 4u, off4);
    id<MTLBuffer> b_wpo = make_canary(dev, NULL, 16u * 4u, off4);
    id<MTLBuffer> b_wzo = make_canary(dev, NULL, 16u * 4u, off4);
    id<MTLBuffer> b_sw = make_canary(dev, NULL, 32u, off4);

    // Pre-encoder atomicity check: invalid encode must fail cleanly BEFORE opening encoder
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_econ_walras_f32_encode(ctx_gpu, (__bridge void *)cb,
                                        ebuf(b_wa, off4), ebuf(b_we, off4),
                                        ebuf(b_ws, off4), enull(),
                                        ebuf(b_wpo, off4), ebuf(b_wpo, off4),
                                        enull(), enull(), &wp) == BM_ERR_ARG,
          "encode overlap fails pre-encoder");

    // Chain ALL SIX _encode calls into ONE single MTLCommandBuffer!
    CHECK(bm_gpu_econ_vfi_f32_encode(
              ctx_gpu, (__bridge void *)cb, ebuf(b_kg, off4), ebuf(b_zg, off4),
              ebuf(b_pi, off4), ebuf(b_epv, off4), enull(), ebuf(b_vo, off4),
              ebuf(b_pko, off4), enull(), enull(), enull(), ebuf(b_sv, off4),
              &vp) == BM_OK,
          "single-CB encode vfi");
    CHECK(bm_gpu_econ_egm_f32_encode(
              ctx_gpu, (__bridge void *)cb, ebuf(b_ag, off4), ebuf(b_zg, off4),
              ebuf(b_pi, off4), ebuf(b_epe, off4), enull(), ebuf(b_co, off4),
              ebuf(b_apo, off4), enull(), ebuf(b_se, off4), &ep) == BM_OK,
          "single-CB encode egm");
    CHECK(bm_gpu_econ_aiyagari_f32_encode(
              ctx_gpu, (__bridge void *)cb, ebuf(b_aga, off4), ebuf(b_zga, off4),
              ebuf(b_pia, off4), ebuf(b_epa, off4), enull(), ebuf(b_go, off4),
              enull(), enull(), ebuf(b_eqo, off4), enull(), ebuf(b_sa, off4),
              &ap) == BM_OK,
          "single-CB encode aiy");
    CHECK(bm_gpu_econ_dsge_qz_f32_encode(
              ctx_gpu, (__bridge void *)cb, ebuf(b_ad, off4), ebuf(b_bd, off4),
              ebuf(b_cd, off4), ebuf(b_po, off4), ebuf(b_qo, off4),
              ebuf(b_bko, off4), enull(), enull(), enull(), ebuf(b_sd, off4),
              &dp) == BM_OK,
          "single-CB encode dsge");
    CHECK(bm_gpu_econ_mfg_hjb_f32_encode(
              ctx_gpu, (__bridge void *)cb, ebuf(b_ag, off4), ebuf(b_zg, off4),
              ebuf(b_lm, off4), ebuf(b_epm, off4), enull(), ebuf(b_vmo, off4),
              ebuf(b_cmo, off4), ebuf(b_gmo, off4), enull(), enull(),
              ebuf(b_sm, off4), &mp) == BM_OK,
          "single-CB encode mfg");
    CHECK(bm_gpu_econ_walras_f32_encode(
              ctx_gpu, (__bridge void *)cb, ebuf(b_wa, off4), ebuf(b_we, off4),
              ebuf(b_ws, off4), enull(), ebuf(b_wpo, off4), ebuf(b_wzo, off4),
              enull(), ebuf(b_sw, off4), &wp) == BM_OK,
          "single-CB encode walras");

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted,
          "single-CB completed cleanly");

    // Verify all 0xA5 guard canaries
    CHECK(verify_canary(b_vo, off4, 192u * 4u) &&
              verify_canary(b_pko, off4, 192u * 4u) &&
              verify_canary(b_sv, off4, 32u),
          "vfi off4 canaries intact");
    CHECK(verify_canary(b_co, off4, 192u * 4u) &&
              verify_canary(b_apo, off4, 192u * 4u) &&
              verify_canary(b_se, off4, 32u),
          "egm off4 canaries intact");
    CHECK(verify_canary(b_go, off4, 192u * 4u) &&
              verify_canary(b_eqo, off4, 8u * 4u) &&
              verify_canary(b_sa, off4, 32u),
          "aiy off4 canaries intact");
    CHECK(verify_canary(b_po, off4, 128u * 4u) &&
              verify_canary(b_qo, off4, 32u * 4u) &&
              verify_canary(b_bko, off4, 8u) &&
              verify_canary(b_sd, off4, 32u),
          "dsge off4 canaries intact");
    CHECK(verify_canary(b_vmo, off4, 192u * 4u) &&
              verify_canary(b_cmo, off4, 192u * 4u) &&
              verify_canary(b_gmo, off4, 192u * 4u) &&
              verify_canary(b_sm, off4, 32u),
          "mfg off4 canaries intact");
    CHECK(verify_canary(b_wpo, off4, 16u * 4u) &&
              verify_canary(b_wzo, off4, 16u * 4u) &&
              verify_canary(b_sw, off4, 32u),
          "wal off4 canaries intact");

    // Verify numerical parity + summary words on all 6 chained outputs
    CHECK(rel_l2((const float *)((const uint8_t *)b_vo.contents + off4), v_ref,
                 192u) < 1e-5,
          "chain vfi V");
    CHECK(rel_l2((const float *)((const uint8_t *)b_co.contents + off4), c_ref,
                 192u) < 1e-5,
          "chain egm C");
    CHECK(rel_l2((const float *)((const uint8_t *)b_eqo.contents + off4),
                 eq_ref, 8u) < 1e-4,
          "chain aiy eq");
    CHECK(rel_l2((const float *)((const uint8_t *)b_po.contents + off4), P_ref,
                 128u) < 1e-5,
          "chain dsge P");
    CHECK(rel_l2((const float *)((const uint8_t *)b_vmo.contents + off4),
                 vm_ref, 192u) < 1e-5,
          "chain mfg V");
    CHECK(rel_l2((const float *)((const uint8_t *)b_wpo.contents + off4),
                 wp_ref, 16u) < 1e-5,
          "chain wal P");

    id<MTLBuffer> sums[6] = {b_sv, b_se, b_sa, b_sd, b_sm, b_sw};
    for (int s = 0; s < 6; s++) {
        const uint32_t *w =
            (const uint32_t *)((const uint8_t *)sums[s].contents + off4);
        float code = 0.0f;
        memcpy(&code, &w[3], sizeof code);
        CHECK(code == 0.0f && w[4] == 2u && w[5] == 0u,
              "chain summary[%d] code=%.1f items=%u flags=%u", s, code, w[4],
              w[5]);
    }
    const uint32_t *w_dsge =
        (const uint32_t *)((const uint8_t *)b_sd.contents + off4);
    CHECK(w_dsge[7] == 2u, "chain dsge summary aux_count (det) = %u",
          w_dsge[7]);

    // 8 concurrent in-flight CBs exercising BmEconScratchPool
    id<MTLCommandBuffer> cbs[8];
    id<MTLBuffer> outs[8];
    for (int k = 0; k < 8; k++) {
        outs[k] = make_sh(dev, NULL, 16u * 4u);
        id<MTLBuffer> ztmp = make_sh(dev, NULL, 16u * 4u);
        cbs[k] = [q commandBuffer];
        CHECK(bm_gpu_econ_walras_f32_encode(
                  ctx_gpu, (__bridge void *)cbs[k], ebuf(b_wa, off4),
                  ebuf(b_we, off4), ebuf(b_ws, off4), enull(),
                  ebuf(outs[k], 0), ebuf(ztmp, 0), enull(), enull(), &wp) ==
                  BM_OK,
              "inflight CB %d encode", k);
        [cbs[k] commit];
    }
    for (int k = 0; k < 8; k++) {
        [cbs[k] waitUntilCompleted];
        CHECK(cbs[k].status == MTLCommandBufferStatusCompleted,
              "inflight CB %d completed", k);
        CHECK(rel_l2((const float *)outs[k].contents, wp_ref, 16u) < 1e-5,
              "inflight CB %d parity", k);
    }
}

// D. Extreme 0.01/0.50/0.99 HETERO Splits + Unaligned B=3 + 66-Call Recalibration
static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            bm_gpu_econ *ctx_het)
{
    uint32_t seed = 18399u;
    uint32_t B = 64u, N = 16u, H = 16u;
    size_t bhn = (size_t)B * H * N, bn = (size_t)B * N;
    float *al = (float *)malloc(bhn * 4u);
    float *en = (float *)malloc(bhn * 4u);
    float *sg = (float *)malloc((size_t)B * H * 4u);
    float *pc = (float *)malloc(bn * 4u);
    float *zc = (float *)malloc(bn * 4u);
    build_walras_batch(B, N, H, 0, &seed, al, en, sg);
    bm_econ_walras_params wp = make_wal_p(B, N, H);
    CHECK(bm_cpu_econ_walras_f32(al, en, sg, NULL, pc, zc, NULL, &wp, NULL) ==
              BM_OK,
          "het recal cpu ref");

    id<MTLBuffer> ba = make_sh(dev, al, bhn * 4u);
    id<MTLBuffer> be = make_sh(dev, en, bhn * 4u);
    id<MTLBuffer> bs = make_sh(dev, sg, (size_t)B * H * 4u);
    id<MTLBuffer> bp = make_sh(dev, NULL, bn * 4u);
    id<MTLBuffer> bz = make_sh(dev, NULL, bn * 4u);

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int s = 0; s < 3; s++) {
        CHECK(bm_gpu_econ_set_split(ctx_het, splits[s]) == BM_OK, "set_split");
        bm_econ_info info;
        CHECK(bm_gpu_econ_walras_f32(ctx_het, ebuf(ba, 0), ebuf(be, 0),
                                     ebuf(bs, 0), enull(), ebuf(bp, 0),
                                     ebuf(bz, 0), enull(), &wp, &info) == BM_OK,
              "het split %.2f", splits[s]);
        CHECK(info.gpu_items + info.cpu_items == B, "het split sum == B");
        CHECK(rel_l2((const float *)bp.contents, pc, bn) < 1e-5,
              "het split %.2f parity", splits[s]);
    }
    // Tiny B = 3 unaligned fallback
    bm_econ_walras_params wp3 = make_wal_p(3u, N, H);
    CHECK(bm_gpu_econ_set_split(ctx_het, 0.50f) == BM_OK, "set_split 0.5");
    CHECK(bm_gpu_econ_walras_f32(ctx_het, ebuf(ba, 0), ebuf(be, 0), ebuf(bs, 0),
                                 enull(), ebuf(bp, 0), ebuf(bz, 0), enull(),
                                 &wp3, NULL) == BM_OK,
          "het tiny B=3 unaligned fallback");
    CHECK(rel_l2((const float *)bp.contents, pc, 3u * N) < 1e-5,
          "het tiny B=3 parity");

    // 66-call steady info == NULL recalibration (hits initial probes, lock-in, and call-64 recal)
    CHECK(bm_gpu_econ_set_split(ctx_het, 0.0f) == BM_OK, "restore adaptive");
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_econ_walras_f32(ctx_het, ebuf(ba, 0), ebuf(be, 0),
                                     ebuf(bs, 0), enull(), ebuf(bp, 0),
                                     ebuf(bz, 0), enull(), &wp, NULL) == BM_OK,
              "het recal call %d", call);
    }
    CHECK(rel_l2((const float *)bp.contents, pc, bn) < 1e-5,
          "het 66-call recal final parity");

    free(al); free(en); free(sg); free(pc); free(zc);
}

// E. 4-Caller Shared-Handle GPU / HETERO / _encode TSan Stress
typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_econ *ctx_gpu;
    bm_gpu_econ *ctx_het;
    int tid;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_worker(void *raw)
{
    hw_tsan_arg *a = (hw_tsan_arg *)raw;
    @autoreleasepool {
        uint32_t seed = 31337u + (uint32_t)a->tid * 997u;
        uint32_t B = 16u, N = 8u, H = 8u;
        size_t bhn = (size_t)B * H * N, bn = (size_t)B * N;
        float *al = (float *)malloc(bhn * 4u);
        float *en = (float *)malloc(bhn * 4u);
        float *sg = (float *)malloc((size_t)B * H * 4u);
        build_walras_batch(B, N, H, 0, &seed, al, en, sg);
        id<MTLBuffer> ba = make_sh(a->dev, al, bhn * 4u);
        id<MTLBuffer> be = make_sh(a->dev, en, bhn * 4u);
        id<MTLBuffer> bs = make_sh(a->dev, sg, (size_t)B * H * 4u);
        id<MTLBuffer> bp = make_sh(a->dev, NULL, bn * 4u);
        id<MTLBuffer> bz = make_sh(a->dev, NULL, bn * 4u);
        bm_econ_walras_params wp = make_wal_p(B, N, H);

        for (int it = 0; it < 4; it++) {
            if (a->tid == 0) {
                bm_gpu_econ_set_split(a->ctx_het, (it & 1) ? 0.5f : 0.0f);
            }
            if (bm_gpu_econ_walras_f32(a->ctx_het, ebuf(ba, 0), ebuf(be, 0),
                                       ebuf(bs, 0), enull(), ebuf(bp, 0),
                                       ebuf(bz, 0), enull(), &wp, NULL) !=
                BM_OK) {
                a->fails++;
            }
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_econ_walras_f32_encode(
                    a->ctx_gpu, (__bridge void *)cb, ebuf(ba, 0), ebuf(be, 0),
                    ebuf(bs, 0), enull(), ebuf(bp, 0), ebuf(bz, 0), enull(),
                    enull(), &wp) != BM_OK) {
                a->fails++;
            } else {
                [cb commit];
                [cb waitUntilCompleted];
                if (cb.status != MTLCommandBufferStatusCompleted) a->fails++;
            }
        }
        free(al); free(en); free(sg);
    }
    return NULL;
}

static void test_hw_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                bm_gpu_econ *ctx_gpu, bm_gpu_econ *ctx_het)
{
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev;
        args[i].q = q;
        args[i].ctx_gpu = ctx_gpu;
        args[i].ctx_het = ctx_het;
        args[i].tid = i;
        args[i].fails = 0;
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0, "hw tsan worker %d fails=%d", i,
              args[i].fails);
    }
    bm_gpu_econ_set_split(ctx_het, 0.0f);
}

static void test_cpu_audit_hardening(void)
{
    // 1. EGM derived overflows: R*a_max overflow and subnormal gamma (1/gamma -> +inf)
    {
        float ag_big[16], zg[3], pi[9], co[48], ap[48];
        build_curved_grid(16u, 0.0, 1.0e38, 1.0, ag_big);
        build_rouwenhorst(3u, 0.85, 0.15, zg, pi);
        float ep_big[4] = {0.95f, 2.0f, 1.0f, 1.0f};
        bm_econ_egm_params ep_p = make_egm_p(1u, 16u, 3u);
        ep_p.max_iters = 4u;
        CHECK(bm_cpu_econ_egm_f32(ag_big, zg, pi, ep_big, NULL, co, ap, NULL,
                                  &ep_p, NULL) == BM_ERR_RANGE,
              "cpu egm R*a_max overflow -> RANGE");

        float ag_ok[16];
        build_curved_grid(16u, 0.0, 20.0, 1.5, ag_ok);
        float ep_sub[4] = {0.95f, 1.0e-40f, 0.03f, 1.0f};
        CHECK(bm_cpu_econ_egm_f32(ag_ok, zg, pi, ep_sub, NULL, co, ap, NULL,
                                  &ep_p, NULL) == BM_ERR_RANGE,
              "cpu egm subnormal gamma overflow -> RANGE");
    }

    // 2. DSGE QZ derived FP32 output overflow (determinate pencil, huge C / tiny A,B)
    for (int pass = 0; pass < 2; pass++) {
        uint32_t N = pass == 0 ? 8u : 22u;
        uint32_t n1 = N / 2u, ns = 2u;
        uint32_t seed = pass == 0 ? 183901u : 183902u;
        size_t n2 = (size_t)N * N, nns = (size_t)N * ns;
        float *A = (float *)malloc(n2 * sizeof(float));
        float *B = (float *)malloc(n2 * sizeof(float));
        float *C = (float *)malloc(nns * sizeof(float));
        float *Pout = (float *)malloc(n2 * sizeof(float));
        float *Qout = (float *)malloc(nns * sizeof(float));
        uint32_t bk[1] = {99u};
        build_dsge_pencil(N, n1, ns, n1, 1, &seed, A, B, C);
        for (size_t i = 0u; i < n2; i++) {
            A[i] *= 1.0e-10f;
            B[i] *= 1.0e-10f;
        }
        for (size_t i = 0u; i < nns; i++) C[i] = 1.0e38f;
        bm_econ_dsge_qz_params dp = make_dsge_p(1u, N, n1, ns, 0u);
        CHECK(bm_cpu_econ_dsge_qz_f32(A, B, C, Pout, Qout, bk, NULL, NULL, NULL,
                                      &dp, NULL) == BM_ERR_RANGE,
              "cpu dsge derived q_out FP32 overflow N=%u -> RANGE", N);
        free(A); free(B); free(C); free(Pout); free(Qout);
    }

    // 3. MFG HJB derived FP32 overflow (subnormal rho -> u(inc)/rho overflows FP32)
    {
        float ag[32], zg[2] = {0.8f, 1.2f}, lam[4] = {-0.3f, 0.3f, 0.3f, -0.3f};
        float ep[4] = {1.0e-40f, 2.0f, 0.03f, 1.0f};
        float vo[64], co[64], go[64];
        build_curved_grid(32u, 0.0, 20.0, 1.4, ag);
        bm_econ_mfg_hjb_params mp = make_mfg_p(1u, 32u, 2u);
        mp.max_hjb_iters = 4u;
        mp.max_kfe_iters = 4u;
        CHECK(bm_cpu_econ_mfg_hjb_f32(ag, zg, lam, ep, NULL, vo, co, go, NULL,
                                      NULL, &mp, NULL) == BM_ERR_RANGE,
              "cpu mfg subnormal rho FP32 overflow -> RANGE");
    }

    // 4. Walras derived overflow (aggregate endowment FP32 overflow -> RANGE)
    //    and extreme-sigma perfect-substitutes stability (sigma = 1e38f -> finite OK)
    {
        float alpha_ov[16], endow_ov[16], sigma_ov[4];
        for (uint32_t i = 0u; i < 16u; i++) {
            alpha_ov[i] = 0.25f;
            endow_ov[i] = 1.0e38f;
        }
        for (uint32_t h = 0u; h < 4u; h++) sigma_ov[h] = 1.5f;
        float pout[4], zout[4];
        bm_econ_walras_params wp_ov = make_wal_p(1u, 4u, 4u);
        wp_ov.max_iters = 4u;
        CHECK(bm_cpu_econ_walras_f32(alpha_ov, endow_ov, sigma_ov, NULL, pout,
                                     zout, NULL, &wp_ov, NULL) == BM_ERR_RANGE,
              "cpu walras aggregate endowment FP32 overflow -> RANGE");

        float alpha[8] = {0.6f, 0.2f, 0.1f, 0.1f, 0.1f, 0.6f, 0.2f, 0.1f};
        float endow[8] = {2.0f, 1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 1.0f, 1.0f};
        float sigma[2] = {1.0e38f, 1.0e38f};
        float pinit[4] = {100.0f, 0.01f, 5.0f, 1.0f};
        bm_econ_walras_params wp = make_wal_p(1u, 4u, 2u);
        wp.max_iters = 4u;
        CHECK(bm_cpu_econ_walras_f32(alpha, endow, sigma, pinit, pout, zout,
                                     NULL, &wp, NULL) == BM_OK,
              "cpu walras extreme sigma stays finite");
        for (uint32_t j = 0u; j < 4u; j++) {
            CHECK(isfinite(pout[j]) && pout[j] > 0.0f && isfinite(zout[j]),
                  "cpu walras extreme sigma finite j=%u", j);
        }
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                    bm_gpu_econ *ctx_gpu, bm_gpu_econ *ctx_het)
{
    // 1. EGM derived overflow on GPU shared & private (info==NULL and info!=NULL)
    {
        float ag_big[16], zg[3], pi[9];
        build_curved_grid(16u, 0.0, 1.0e38, 1.0, ag_big);
        build_rouwenhorst(3u, 0.85, 0.15, zg, pi);
        float ep_big[4] = {0.95f, 2.0f, 1.0f, 1.0f};
        bm_econ_egm_params ep_p = make_egm_p(1u, 16u, 3u);
        ep_p.max_iters = 4u;

        id<MTLBuffer> sa = make_sh(dev, ag_big, 16u * 4u);
        id<MTLBuffer> sz = make_sh(dev, zg, 3u * 4u);
        id<MTLBuffer> sp = make_sh(dev, pi, 9u * 4u);
        id<MTLBuffer> se = make_sh(dev, ep_big, 16u);
        id<MTLBuffer> sc = make_sh(dev, NULL, 48u * 4u);
        id<MTLBuffer> sap = make_sh(dev, NULL, 48u * 4u);
        bm_econ_info inf;
        CHECK(bm_gpu_econ_egm_f32(ctx_gpu, ebuf(sa, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(sc, 0), ebuf(sap, 0), enull(), &ep_p,
                                  NULL) == BM_ERR_RANGE,
              "gpu egm shared R*a_max overflow info=NULL -> RANGE");
        CHECK(bm_gpu_econ_egm_f32(ctx_gpu, ebuf(sa, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(sc, 0), ebuf(sap, 0), enull(), &ep_p,
                                  &inf) == BM_ERR_RANGE,
              "gpu egm shared R*a_max overflow info!=NULL -> RANGE");

        id<MTLBuffer> pa = make_priv(dev, q, ag_big, 16u * 4u);
        id<MTLBuffer> pc = make_priv(dev, q, NULL, 48u * 4u);
        id<MTLBuffer> pap = make_priv(dev, q, NULL, 48u * 4u);
        CHECK(bm_gpu_econ_egm_f32(ctx_gpu, ebuf(pa, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(pc, 0), ebuf(pap, 0), enull(), &ep_p,
                                  &inf) == BM_ERR_RANGE,
              "gpu egm priv R*a_max overflow info!=NULL -> RANGE");
    }

    // 2. EGM info->aux_value CPU == GPU == HETERO parity when euler_err_out == NULL
    {
        uint32_t B = 16u, na = 64u, nz = 3u;
        size_t tot = (size_t)B * nz * na;
        float ag[64], zg[3], pi[9], ep[64];
        build_curved_grid(na, 0.0, 35.0, 1.8, ag);
        build_rouwenhorst(nz, 0.88, 0.20, zg, pi);
        for (uint32_t b = 0u; b < B; b++) {
            ep[b * 4u + 0u] = 0.94f + 0.002f * (float)(b & 3u);
            ep[b * 4u + 1u] = 2.0f;
            ep[b * 4u + 2u] = 0.025f;
            ep[b * 4u + 3u] = 1.0f;
        }
        bm_econ_egm_params ep_p = make_egm_p(B, na, nz);
        ep_p.max_iters = 200u;
        float *cc = (float *)malloc(tot * sizeof(float));
        float *apc = (float *)malloc(tot * sizeof(float));
        bm_econ_info icpu, igpu, ihet;
        CHECK(bm_cpu_econ_egm_f32(ag, zg, pi, ep, NULL, cc, apc, NULL, &ep_p,
                                  &icpu) == BM_OK,
              "egm aux_value cpu");
        id<MTLBuffer> sa = make_sh(dev, ag, na * 4u);
        id<MTLBuffer> sz = make_sh(dev, zg, nz * 4u);
        id<MTLBuffer> sp = make_sh(dev, pi, nz * nz * 4u);
        id<MTLBuffer> se = make_sh(dev, ep, B * 16u);
        id<MTLBuffer> sc = make_sh(dev, NULL, tot * 4u);
        id<MTLBuffer> sap = make_sh(dev, NULL, tot * 4u);
        CHECK(bm_gpu_econ_egm_f32(ctx_gpu, ebuf(sa, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(sc, 0), ebuf(sap, 0), enull(), &ep_p,
                                  &igpu) == BM_OK,
              "egm aux_value gpu");
        CHECK(bm_gpu_econ_egm_f32(ctx_het, ebuf(sa, 0), ebuf(sz, 0),
                                  ebuf(sp, 0), ebuf(se, 0), enull(),
                                  ebuf(sc, 0), ebuf(sap, 0), enull(), &ep_p,
                                  &ihet) == BM_OK,
              "egm aux_value hetero");
        CHECK(icpu.aux_value > 0.0 && igpu.aux_value > 0.0 &&
                  ihet.aux_value > 0.0,
              "egm aux_value populated (cpu=%.2e gpu=%.2e het=%.2e)",
              icpu.aux_value, igpu.aux_value, ihet.aux_value);
        CHECK(fabs(igpu.aux_value - icpu.aux_value) <=
                  1e-3 + 0.1 * icpu.aux_value,
              "egm aux_value gpu vs cpu (%.2e vs %.2e)", igpu.aux_value,
              icpu.aux_value);
        CHECK(fabs(ihet.aux_value - icpu.aux_value) <=
                  1e-3 + 0.1 * icpu.aux_value,
              "egm aux_value hetero vs cpu (%.2e vs %.2e)", ihet.aux_value,
              icpu.aux_value);
        free(cc); free(apc);
    }

    // 3. DSGE QZ derived FP32 overflow on GPU (N=8 sg20 and N=22 sg32)
    for (int pass = 0; pass < 2; pass++) {
        uint32_t N = pass == 0 ? 8u : 22u;
        uint32_t n1 = N / 2u, ns = 2u;
        uint32_t seed = pass == 0 ? 183911u : 183912u;
        size_t n2 = (size_t)N * N, nns = (size_t)N * ns;
        float *A = (float *)malloc(n2 * sizeof(float));
        float *B = (float *)malloc(n2 * sizeof(float));
        float *C = (float *)malloc(nns * sizeof(float));
        build_dsge_pencil(N, n1, ns, n1, 1, &seed, A, B, C);
        for (size_t i = 0u; i < n2; i++) {
            A[i] *= 1.0e-10f;
            B[i] *= 1.0e-10f;
        }
        for (size_t i = 0u; i < nns; i++) C[i] = 1.0e38f;
        bm_econ_dsge_qz_params dp = make_dsge_p(1u, N, n1, ns, 0u);
        id<MTLBuffer> sa = make_sh(dev, A, n2 * 4u);
        id<MTLBuffer> sb = make_sh(dev, B, n2 * 4u);
        id<MTLBuffer> sc = make_sh(dev, C, nns * 4u);
        id<MTLBuffer> sp = make_sh(dev, NULL, n2 * 4u);
        id<MTLBuffer> sq = make_sh(dev, NULL, nns * 4u);
        id<MTLBuffer> sbk = make_sh(dev, NULL, 16u);
        bm_econ_info inf;
        CHECK(bm_gpu_econ_dsge_qz_f32(ctx_gpu, ebuf(sa, 0), ebuf(sb, 0),
                                      ebuf(sc, 0), ebuf(sp, 0), ebuf(sq, 0),
                                      ebuf(sbk, 0), enull(), enull(), enull(),
                                      &dp, NULL) == BM_ERR_RANGE,
              "gpu dsge derived q_out overflow N=%u info=NULL -> RANGE", N);
        CHECK(bm_gpu_econ_dsge_qz_f32(ctx_gpu, ebuf(sa, 0), ebuf(sb, 0),
                                      ebuf(sc, 0), ebuf(sp, 0), ebuf(sq, 0),
                                      ebuf(sbk, 0), enull(), enull(), enull(),
                                      &dp, &inf) == BM_ERR_RANGE,
              "gpu dsge derived q_out overflow N=%u info!=NULL -> RANGE", N);
        free(A); free(B); free(C);
    }

    // 4. MFG HJB & Walras derived FP32 overflow on GPU (info==NULL)
    {
        float ag[32], zg[2] = {0.8f, 1.2f}, lam[4] = {-0.3f, 0.3f, 0.3f, -0.3f};
        float ep[4] = {1.0e-40f, 2.0f, 0.03f, 1.0f};
        build_curved_grid(32u, 0.0, 20.0, 1.4, ag);
        bm_econ_mfg_hjb_params mp = make_mfg_p(1u, 32u, 2u);
        mp.max_hjb_iters = 4u;
        mp.max_kfe_iters = 4u;
        id<MTLBuffer> sa = make_sh(dev, ag, 32u * 4u);
        id<MTLBuffer> sz = make_sh(dev, zg, 2u * 4u);
        id<MTLBuffer> sl = make_sh(dev, lam, 4u * 4u);
        id<MTLBuffer> se = make_sh(dev, ep, 16u);
        id<MTLBuffer> sv = make_sh(dev, NULL, 64u * 4u);
        id<MTLBuffer> sc = make_sh(dev, NULL, 64u * 4u);
        id<MTLBuffer> sg = make_sh(dev, NULL, 64u * 4u);
        CHECK(bm_gpu_econ_mfg_hjb_f32(ctx_gpu, ebuf(sa, 0), ebuf(sz, 0),
                                      ebuf(sl, 0), ebuf(se, 0), enull(),
                                      ebuf(sv, 0), ebuf(sc, 0), ebuf(sg, 0),
                                      enull(), enull(), &mp, NULL) ==
                  BM_ERR_RANGE,
              "gpu mfg subnormal rho overflow info=NULL -> RANGE");

        float alpha_ov[16], endow_ov[16], sigma_ov[4];
        for (uint32_t i = 0u; i < 16u; i++) {
            alpha_ov[i] = 0.25f;
            endow_ov[i] = 1.0e38f;
        }
        for (uint32_t h = 0u; h < 4u; h++) sigma_ov[h] = 1.5f;
        bm_econ_walras_params wp_ov = make_wal_p(1u, 4u, 4u);
        wp_ov.max_iters = 4u;
        id<MTLBuffer> wao = make_sh(dev, alpha_ov, 16u * 4u);
        id<MTLBuffer> weo = make_sh(dev, endow_ov, 16u * 4u);
        id<MTLBuffer> wso = make_sh(dev, sigma_ov, 4u * 4u);
        id<MTLBuffer> wpo = make_sh(dev, NULL, 4u * 4u);
        id<MTLBuffer> wzo = make_sh(dev, NULL, 4u * 4u);
        CHECK(bm_gpu_econ_walras_f32(ctx_gpu, ebuf(wao, 0), ebuf(weo, 0),
                                     ebuf(wso, 0), enull(), ebuf(wpo, 0),
                                     ebuf(wzo, 0), enull(), &wp_ov, NULL) ==
                  BM_ERR_RANGE,
              "gpu walras aggregate endowment overflow info=NULL -> RANGE");

        float alpha[8] = {0.6f, 0.2f, 0.1f, 0.1f, 0.1f, 0.6f, 0.2f, 0.1f};
        float endow[8] = {2.0f, 1.0f, 1.0f, 1.0f, 1.0f, 2.0f, 1.0f, 1.0f};
        float sigma[2] = {1.0e38f, 1.0e38f};
        float pinit[4] = {100.0f, 0.01f, 5.0f, 1.0f};
        bm_econ_walras_params wp = make_wal_p(1u, 4u, 2u);
        wp.max_iters = 4u;
        id<MTLBuffer> wa = make_sh(dev, alpha, 8u * 4u);
        id<MTLBuffer> we = make_sh(dev, endow, 8u * 4u);
        id<MTLBuffer> ws = make_sh(dev, sigma, 2u * 4u);
        id<MTLBuffer> wi = make_sh(dev, pinit, 4u * 4u);
        CHECK(bm_gpu_econ_walras_f32(ctx_gpu, ebuf(wa, 0), ebuf(we, 0),
                                     ebuf(ws, 0), ebuf(wi, 0), ebuf(wpo, 0),
                                     ebuf(wzo, 0), enull(), &wp, NULL) ==
                  BM_OK,
              "gpu walras extreme sigma stays finite");
        const float *gp_w = (const float *)wpo.contents;
        const float *gz_w = (const float *)wzo.contents;
        for (uint32_t j = 0u; j < 4u; j++) {
            CHECK(isfinite(gp_w[j]) && gp_w[j] > 0.0f && isfinite(gz_w[j]),
                  "gpu walras extreme sigma finite j=%u", j);
        }
    }
}

// AUTO route for dsge_qz: below ECON_DSGE_GPU_MIN_WORK of per-call work the
// call must not touch the GPU (gpu_ns stays 0.0) and must return the CPU
// engine's own bytes; at 128 models and up the HETERO arm still owns the row.
// Route, not timing.
static void test_hw_dsge_auto_route(id<MTLDevice> dev, bm_gpu_econ *ctx_auto)
{
    // one model of work in the cut's units, for the shapes below
    const struct {
        uint32_t B, N, H;
        int expect_cpu;
    } cases[] = {
        {64u, 6u, 20u, 1},   // 13,824 work: was the GPU arm, now the CPU
        {96u, 16u, 20u, 1},  // 393,216 work: was the GPU arm, now the CPU
        {64u, 32u, 20u, 1},  // 2,097,152 work: was the GPU arm, now the CPU
        {128u, 6u, 20u, 0},  // 27,648 work: HETERO, unchanged
        {256u, 8u, 20u, 0},  // 131,072 work: HETERO, unchanged
    };
    const size_t n_cases = sizeof cases / sizeof cases[0];
    for (size_t ci = 0u; ci < n_cases; ci++) {
        const uint32_t B = cases[ci].B, N = cases[ci].N, H = cases[ci].H;
        const size_t n2 = (size_t)N * N, bn2 = (size_t)B * n2;
        const size_t bnns = (size_t)B * N * 3u;
        const size_t irf_n = (size_t)B * H * N * 3u;
        float *A = (float *)calloc(bn2, 4u);
        float *Bm = (float *)calloc(bn2, 4u);
        float *C = (float *)malloc(bnns * 4u);
        for (size_t i = 0u; i < B; i++) {
            for (uint32_t j = 0u; j < N; j++) {
                A[i * n2 + (size_t)j * N + j] = 1.0f;
                Bm[i * n2 + (size_t)j * N + j] = 0.9f;
            }
        }
        for (size_t i = 0u; i < bnns; i++) C[i] = 1.0f;

        id<MTLBuffer> ba = make_sh(dev, A, bn2 * 4u);
        id<MTLBuffer> bb = make_sh(dev, Bm, bn2 * 4u);
        id<MTLBuffer> bc = make_sh(dev, C, bnns * 4u);
        id<MTLBuffer> bp = make_sh(dev, NULL, bn2 * 4u);
        id<MTLBuffer> bq = make_sh(dev, NULL, bnns * 4u);
        id<MTLBuffer> bk = make_sh(dev, NULL, (size_t)B * 4u);
        id<MTLBuffer> birf = make_sh(dev, NULL, irf_n * 4u);

        bm_econ_dsge_qz_params dp = make_dsge_p(B, N, 1u, 3u, H);
        dp.qz_cutoff = 0.0f;
        CHECK(bm_econ_dsge_qz_params_check(&dp) == BM_OK,
              "dsge route B=%u N=%u params", B, N);

        float *p_cpu = (float *)malloc(bn2 * 4u);
        float *q_cpu = (float *)malloc(bnns * 4u);
        uint32_t *bk_cpu = (uint32_t *)malloc((size_t)B * 4u);
        float *irf_cpu = (float *)malloc(irf_n * 4u);
        CHECK(bm_cpu_econ_dsge_qz_f32(A, Bm, C, p_cpu, q_cpu, bk_cpu, irf_cpu,
                                      NULL, NULL, &dp, NULL) == BM_OK,
              "dsge route B=%u N=%u cpu ref", B, N);

        bm_econ_info info;
        memset(&info, 0, sizeof info);
        CHECK(bm_gpu_econ_dsge_qz_f32(ctx_auto, ebuf(ba, 0), ebuf(bb, 0),
                                      ebuf(bc, 0), ebuf(bp, 0), ebuf(bq, 0),
                                      ebuf(bk, 0), ebuf(birf, 0), enull(),
                                      enull(), &dp, &info) == BM_OK,
              "dsge route B=%u N=%u AUTO arm", B, N);
        if (cases[ci].expect_cpu) {
            CHECK(info.gpu_ns == 0.0,
                  "dsge B=%u N=%u AUTO must stay on the CPU (gpu_ns=%.1f)", B,
                  N, info.gpu_ns);
            CHECK(info.cpu_items == B,
                  "dsge B=%u N=%u AUTO cpu_items=%u", B, N, info.cpu_items);
            CHECK(memcmp(bp.contents, p_cpu, bn2 * 4u) == 0 &&
                      memcmp(bq.contents, q_cpu, bnns * 4u) == 0 &&
                      memcmp(bk.contents, bk_cpu, (size_t)B * 4u) == 0 &&
                      memcmp(birf.contents, irf_cpu, irf_n * 4u) == 0,
                  "dsge B=%u N=%u AUTO output must be the CPU engine's bytes",
                  B, N);
        } else {
            CHECK(info.gpu_items + info.cpu_items == B,
                  "dsge B=%u N=%u HETERO items %u+%u != %u", B, N,
                  info.gpu_items, info.cpu_items, B);
            CHECK(rel_l2((const float *)bp.contents, p_cpu, bn2) < 1e-5,
                  "dsge B=%u N=%u HETERO P parity", B, N);
        }
        free(A);
        free(Bm);
        free(C);
        free(p_cpu);
        free(q_cpu);
        free(bk_cpu);
        free(irf_cpu);
    }
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "No Metal device; skipping hw tests\n");
            return;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "Metal command queue");
        if (q == nil) return;

        char msg[4096] = "";
        bm_gpu_econ *ctx_cpu = NULL, *ctx_gpu = NULL, *ctx_het = NULL,
                    *ctx_auto = NULL;
        CHECK(bm_gpu_econ_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_ECON_GPU, NULL, msg, sizeof msg) ==
                  BM_ERR_ARG,
              "create NULL out");
        CHECK(bm_gpu_econ_create((__bridge void *)dev, (__bridge void *)q,
                                 (bm_econ_mode)9, &ctx_gpu, msg, sizeof msg) ==
                  BM_ERR_ARG,
              "create bad mode");
        CHECK(bm_gpu_econ_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_ECON_CPU, &ctx_cpu, msg, sizeof msg) ==
                  BM_OK,
              "create CPU: %s", msg);
        CHECK(bm_gpu_econ_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_ECON_GPU, &ctx_gpu, msg, sizeof msg) ==
                  BM_OK,
              "create GPU: %s", msg);
        CHECK(bm_gpu_econ_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_ECON_HETERO, &ctx_het, msg, sizeof msg) ==
                  BM_OK,
              "create HETERO: %s", msg);
        CHECK(bm_gpu_econ_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_ECON_AUTO, &ctx_auto, msg, sizeof msg) ==
                  BM_OK,
              "create AUTO: %s", msg);
        if (!ctx_cpu || !ctx_gpu || !ctx_het || !ctx_auto) {
            bm_gpu_econ_free(ctx_cpu);
            bm_gpu_econ_free(ctx_gpu);
            bm_gpu_econ_free(ctx_het);
            bm_gpu_econ_free(ctx_auto);
            return;
        }

        test_hw_parity_all_six(dev, q, ctx_gpu, ctx_het, ctx_auto);
        test_hw_validation_and_private(dev, q, ctx_cpu, ctx_gpu, ctx_het,
                                       ctx_auto);
        test_hw_single_cb_encode_and_inflight(dev, q, ctx_gpu);
        test_hw_hetero_splits_and_recal(dev, ctx_het);
        test_hw_dsge_auto_route(dev, ctx_auto);
        test_hw_tsan_stress(dev, q, ctx_gpu, ctx_het);
        test_hw_audit_hardening(dev, q, ctx_gpu, ctx_het);

        bm_gpu_econ_free(ctx_cpu);
        bm_gpu_econ_free(ctx_gpu);
        bm_gpu_econ_free(ctx_het);
        bm_gpu_econ_free(ctx_auto);
    }
}

int main(int argc, char **argv)
{
    int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        test_validation_all();
        test_cpu_vfi_proofs();
        test_cpu_egm_proofs();
        test_cpu_aiyagari_proofs();
        test_cpu_dsge_qz_proofs();
        test_cpu_mfg_hjb_proofs();
        test_cpu_walras_proofs();
        test_cpu_tsan_stress();
        test_cpu_audit_hardening();
    } else {
        run_hw_tests();
    }
    if (g_fails == 0) {
        printf("test_econ%s: ALL PASS\n", hw ? " hw" : "");
        return 0;
    }
    fprintf(stderr, "test_econ%s: %d FAILURE(S)\n", hw ? " hw" : "", g_fails);
    return 1;
}
