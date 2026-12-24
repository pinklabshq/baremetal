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

#define PT_PI 3.14159265358979323846264338327950288
#define PT_TWO_PI 6.28318530717958647692528676655900577

static int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            g_failures++;                                                    \
        }                                                                    \
    } while (0)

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

static double max_rel_err_f32(const float *ref, const float *got, size_t n,
                              double floor_val)
{
    double mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(ref[i]) || !isfinite(got[i])) return INFINITY;
        double r = fabs((double)ref[i]);
        double d = fabs((double)got[i] - (double)ref[i]);
        double den = r > floor_val ? r : floor_val;
        double e = d / den;
        if (e > mx) mx = e;
    }
    return mx;
}

// ---------------------------------------------------------------------------
// Deterministic Synthetic Fixture Generators
// ---------------------------------------------------------------------------

static void fill_beadspring_chains(float *pos, float *vel, uint32_t nc,
                                   uint32_t nb, float bond_len, float box_len,
                                   float vel_scale)
{
    for (uint32_t c = 0u; c < nc; c++) {
        double cx = box_len > 0.0f ? (0.15 + 0.7 * (double)((c * 37u) % 97u) / 97.0) * box_len
                                   : (double)c * 5.0;
        double cy = box_len > 0.0f ? (0.15 + 0.7 * (double)((c * 53u) % 89u) / 89.0) * box_len
                                   : 0.0;
        double cz = box_len > 0.0f ? (0.15 + 0.7 * (double)((c * 71u) % 83u) / 83.0) * box_len
                                   : 0.0;
        for (uint32_t i = 0u; i < nb; i++) {
            size_t idx = ((size_t)c * nb + i) * 3u;
            double ang = 0.4 * (double)i + 0.17 * (double)c;
            double r = 0.15 * (double)bond_len;
            pos[idx + 0u] = (float)(cx + (double)i * (double)bond_len * 0.92);
            pos[idx + 1u] = (float)(cy + r * sin(ang));
            pos[idx + 2u] = (float)(cz + r * cos(ang));
            vel[idx + 0u] = (float)(vel_scale * sin(1.3 * (double)(i + 1u) + 0.7 * (double)c));
            vel[idx + 1u] = (float)(vel_scale * cos(1.7 * (double)(i + 1u) - 0.5 * (double)c));
            vel[idx + 2u] = (float)(vel_scale * sin(2.1 * (double)(i + 1u) + 0.3 * (double)c));
        }
    }
}

static void fill_scft_fields(float *wa, float *wb, uint32_t nx, uint32_t ny,
                             uint32_t nz, float amp)
{
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                size_t idx = ((size_t)z * ny + y) * nx + x;
                double s = cos(PT_TWO_PI * (double)x / (double)nx);
                if (ny > 1u) s += 0.15 * cos(PT_TWO_PI * (double)y / (double)ny);
                if (nz > 1u) s += 0.10 * sin(PT_TWO_PI * (double)z / (double)nz);
                wa[idx] = (float)(amp * s);
                wb[idx] = (float)(-amp * s);
            }
        }
    }
}

static void fill_flory_batch(float *phi_in, float *n_len, float *chi,
                             uint32_t batch, uint32_t mc)
{
    for (uint32_t b = 0u; b < batch; b++) {
        double sum = 0.0;
        for (uint32_t i = 0u; i < mc; i++) {
            double v = 0.3 + 0.7 * (0.5 + 0.5 * sin(1.1 * (double)b + 1.9 * (double)i));
            phi_in[(size_t)b * mc + i] = (float)v;
            sum += v;
            n_len[(size_t)b * mc + i] = (i + 1u == mc) ? 1.0f : (float)(4.0 + 3.0 * (double)((i + b) % 5u));
        }
        for (uint32_t i = 0u; i < mc; i++) {
            phi_in[(size_t)b * mc + i] = (float)((double)phi_in[(size_t)b * mc + i] / sum);
        }
        float *cm = chi + (size_t)b * mc * mc;
        for (uint32_t i = 0u; i < mc; i++) {
            cm[(size_t)i * mc + i] = 0.0f;
            for (uint32_t j = i + 1u; j < mc; j++) {
                float cij = (float)(0.25 + 0.65 * (double)((b + i + 2u * j) % 7u) / 6.0);
                cm[(size_t)i * mc + j] = cij;
                cm[(size_t)j * mc + i] = cij;
            }
        }
    }
}

static void fill_rheology_batch(float *samples, float *omega, float *times,
                                uint32_t ns, uint32_t nf)
{
    for (uint32_t s = 0u; s < ns; s++) {
        float *row = samples + (size_t)s * 8u;
        uint32_t kind = s % 3u;
        row[0] = (float)kind;
        row[1] = 100.0f + 25.0f * (float)(s % 5u);
        row[2] = 0.5f * (1.0f + 0.25f * (float)(s % 4u));
        row[3] = (kind == BM_POLYMER_RHEO_ZIMM) ? 0.20f :
                 (kind == BM_POLYMER_RHEO_TUBE) ? (12.0f + 4.0f * (float)(s % 5u)) : 0.0f;
        row[4] = (kind == BM_POLYMER_RHEO_ZIMM) ? 0.55f :
                 (kind == BM_POLYMER_RHEO_TUBE) ? 0.8f : 0.0f;
        row[5] = (kind == BM_POLYMER_RHEO_TUBE) ? 1.0e-3f : 0.0f;
        row[6] = 0.0f;
        row[7] = 0.0f;
    }
    for (uint32_t j = 0u; j < nf; j++) {
        double frac = (double)j / (double)(nf > 1u ? nf - 1u : 1u);
        omega[j] = (float)(1.0e-2 * pow(10.0, 5.0 * frac));
        times[j] = (float)(1.0e-4 * pow(10.0, 5.0 * frac));
    }
}

static void fill_wlc_batch(float *qx, float *qf, float *pp, uint32_t n, int extensible)
{
    for (uint32_t i = 0u; i < n; i++) {
        double frac = 0.05 + (extensible ? 0.98 : 0.88) * (double)(i % 101u) / 100.0;
        qx[i] = (float)frac;
        if (qf != NULL) qf[i] = (float)(0.05 + 40.0 * (double)(i % 97u) / 96.0);
        if (pp != NULL) {
            pp[(size_t)i * 4u + 0u] = 40.0f + 5.0f * (float)(i % 4u);
            pp[(size_t)i * 4u + 1u] = 1000.0f;
            pp[(size_t)i * 4u + 2u] = extensible ? 1200.0f : 0.0f;
            pp[(size_t)i * 4u + 3u] = 1.0f;
        }
    }
}

static void fill_constitutive_batch(float *a_init, float *flow, float *mat,
                                    uint32_t nt)
{
    for (uint32_t t = 0u; t < nt; t++) {
        float *a = a_init + (size_t)t * 6u;
        a[0] = 1.0f; a[1] = 1.0f; a[2] = 1.0f;
        a[3] = 0.0f; a[4] = 0.0f; a[5] = 0.0f;

        float *fl = flow + (size_t)t * 12u;
        memset(fl, 0, 12u * sizeof(float));
        uint32_t fkind = t % 3u;
        if (fkind == 0u) {
            // Steady simple shear
            fl[1] = 2.5f;
            fl[10] = 2.5f;
        } else if (fkind == 1u) {
            // Uniaxial extension
            fl[0] = 0.35f; fl[4] = -0.175f; fl[8] = -0.175f;
            fl[11] = 0.35f;
        } else {
            // LAOS shear
            fl[1] = 3.0f; fl[9] = 1.5f; fl[10] = 3.0f;
        }

        float *m = mat + (size_t)t * 8u;
        uint32_t kind = t % 4u;
        m[0] = (float)kind;
        m[1] = 2.0f + 0.4f * (float)(t % 3u);
        m[2] = 1.0f + 0.25f * (float)(t % 4u);
        m[3] = (kind == BM_POLYMER_CONST_GIESEKUS) ? 0.2f : 0.0f;
        m[4] = (kind == BM_POLYMER_CONST_FENEP) ? 100.0f : 0.0f;
        m[5] = (kind == BM_POLYMER_CONST_ROLIE_POLY) ? 0.15f : 0.5f;
        m[6] = (kind == BM_POLYMER_CONST_ROLIE_POLY) ? 0.5f : 0.0f;
        m[7] = -0.5f;
    }
}

// ---------------------------------------------------------------------------
// 1. Strict Parameter & Data Validation (NONFINITE > RANGE > ARG + FTZ + Overlap)
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    // Pillar 1: Bead-Spring
    {
        bm_polymer_beadspring_params par = bm_polymer_beadspring_params_default(2u, 8u, 4u, 0.005f);
        CHECK(bm_polymer_beadspring_params_check(&par) == BM_OK);
        CHECK(bm_polymer_beadspring_params_check(NULL) == BM_ERR_ARG);
        bm_polymer_beadspring_params bad = par; bad.flags = 1u;
        CHECK(bm_polymer_beadspring_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.threads = BM_POLYMER_MAX_THREADS + 1u;
        CHECK(bm_polymer_beadspring_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.n_beads = 1u;
        CHECK(bm_polymer_beadspring_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.n_beads = 1u; bad.dt = NAN;
        CHECK(bm_polymer_beadspring_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.dt = FLT_MIN * 0.5f;
        CHECK(bm_polymer_beadspring_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.r0_fene = FLT_MIN * 0.5f;
        CHECK(bm_polymer_beadspring_params_check(&bad) == BM_ERR_RANGE);

        float pos[2 * 8 * 3], vel[2 * 8 * 3], pout[2 * 8 * 3], vout[2 * 8 * 3], obs[2 * 8], strs[2 * 6];
        fill_beadspring_chains(pos, vel, 2u, 8u, 0.96f, 0.0f, 0.1f);
        CHECK(bm_cpu_polymer_beadspring_f32(pos, vel, pos, vout, obs, NULL, &par, NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_polymer_beadspring_f32(pos, vel, pout, pout, obs, NULL, &par, NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_polymer_beadspring_f32(pos, vel, pout, vout, obs, strs, &par, NULL) == BM_OK);
        // FENE over-extension -> RANGE, beaten by NONFINITE
        pos[3] = pos[0] + 5.0f;
        CHECK(bm_cpu_polymer_beadspring_f32(pos, vel, pout, vout, obs, NULL, &par, NULL) == BM_ERR_RANGE);
        vel[2 * 8 * 3 - 1] = NAN;
        CHECK(bm_cpu_polymer_beadspring_f32(pos, vel, pout, vout, obs, NULL, &par, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 2: SCFT
    {
        bm_polymer_scft_params par = bm_polymer_scft_params_default(16u, 16u, 16u, 4u, 0.5f, 14.0f);
        CHECK(bm_polymer_scft_params_check(&par) == BM_OK);
        CHECK(bm_polymer_scft_params_check(NULL) == BM_ERR_ARG);
        bm_polymer_scft_params bad = par; bad.flags = 1u;
        CHECK(bm_polymer_scft_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.nx = 12u;
        CHECK(bm_polymer_scft_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.nx = 12u; bad.chi_n = INFINITY;
        CHECK(bm_polymer_scft_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.n_s = 15u;
        CHECK(bm_polymer_scft_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.lx = FLT_MIN * 0.5f;
        CHECK(bm_polymer_scft_params_check(&bad) == BM_ERR_RANGE);

        float wa[256] = {0}, wb[256] = {0}, wo_a[256], wo_b[256], pa[256], pb[256], met[8];
        CHECK(bm_cpu_polymer_scft_f32(wa, wb, wa, wo_b, pa, pb, NULL, &par, NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_polymer_scft_f32(wa, wb, wo_a, wo_b, pa, pb, met, &par, NULL) == BM_OK);
        wa[10] = NAN;
        CHECK(bm_cpu_polymer_scft_f32(wa, wb, wo_a, wo_b, pa, pb, met, &par, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 3: Flory-Huggins
    {
        bm_polymer_flory_params par = bm_polymer_flory_params_default(4u, 3u);
        CHECK(bm_polymer_flory_params_check(&par) == BM_OK);
        CHECK(bm_polymer_flory_params_check(NULL) == BM_ERR_ARG);
        bm_polymer_flory_params bad = par; bad.n_comp = 1u;
        CHECK(bm_polymer_flory_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.n_comp = 1u; bad.tol = NAN;
        CHECK(bm_polymer_flory_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.tol = FLT_MIN * 0.5f;
        CHECK(bm_polymer_flory_params_check(&bad) == BM_ERR_RANGE);

        float ph0[12], nl[12], chi[36], th[24], mu[12], pha[12], phb[12], hess[16];
        fill_flory_batch(ph0, nl, chi, 4u, 3u);
        CHECK(bm_cpu_polymer_flory_f32(ph0, nl, chi, ph0, mu, pha, phb, NULL, &par, NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_polymer_flory_f32(ph0, nl, chi, th, mu, pha, phb, hess, &par, NULL) == BM_OK);
        nl[0] = FLT_MIN * 0.5f;
        CHECK(bm_cpu_polymer_flory_f32(ph0, nl, chi, th, mu, pha, phb, NULL, &par, NULL) == BM_ERR_RANGE);
        chi[35] = NAN;
        CHECK(bm_cpu_polymer_flory_f32(ph0, nl, chi, th, mu, pha, phb, NULL, &par, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 4: Rheology
    {
        bm_polymer_rheology_params par = bm_polymer_rheology_params_default(4u, 8u, 16u);
        CHECK(bm_polymer_rheology_params_check(&par) == BM_OK);
        CHECK(bm_polymer_rheology_params_check(NULL) == BM_ERR_ARG);
        bm_polymer_rheology_params bad = par; bad.n_modes = 0u;
        CHECK(bm_polymer_rheology_params_check(&bad) == BM_ERR_RANGE);
        float smp[32], om[8], tm[8], gp[32], gpp[32], gt[32], eta[32], prp[16];
        fill_rheology_batch(smp, om, tm, 4u, 8u);
        CHECK(bm_cpu_polymer_rheology_f32(smp, om, tm, gp, gpp, gt, eta, prp, &par, NULL) == BM_OK);
        smp[1] = FLT_MIN * 0.5f;
        CHECK(bm_cpu_polymer_rheology_f32(smp, om, tm, gp, gpp, gt, NULL, NULL, &par, NULL) == BM_ERR_RANGE);
        om[7] = INFINITY;
        CHECK(bm_cpu_polymer_rheology_f32(smp, om, tm, gp, gpp, gt, NULL, NULL, &par, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 5: WLC
    {
        bm_polymer_wlc_params par = bm_polymer_wlc_params_default(8u, BM_POLYMER_WLC_MARKO_SIGGIA);
        CHECK(bm_polymer_wlc_params_check(&par) == BM_OK);
        CHECK(bm_polymer_wlc_params_check(NULL) == BM_ERR_ARG);
        bm_polymer_wlc_params bad = par; bad.model = 9u;
        CHECK(bm_polymer_wlc_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.l_p0 = FLT_MIN * 0.5f;
        CHECK(bm_polymer_wlc_params_check(&bad) == BM_ERR_RANGE);
        float qx[8], qf[8], fo[8], eo[8], co[8], wo[8], lo[8];
        fill_wlc_batch(qx, qf, NULL, 8u, 0);
        // ext_inv_out without query_f_in -> BM_ERR_ARG
        CHECK(bm_cpu_polymer_wlc_f32(qx, NULL, NULL, fo, eo, NULL, NULL, NULL, &par, NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_polymer_wlc_f32(qx, qf, NULL, fo, eo, co, wo, lo, &par, NULL) == BM_OK);
        par.k_stretch = 0.0f;
        qx[0] = 1.0f; // inextensible x >= 1 -> RANGE
        CHECK(bm_cpu_polymer_wlc_f32(qx, qf, NULL, fo, eo, NULL, NULL, NULL, &par, NULL) == BM_ERR_RANGE);
        qx[7] = NAN;
        CHECK(bm_cpu_polymer_wlc_f32(qx, qf, NULL, fo, eo, NULL, NULL, NULL, &par, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 6: Constitutive ODE
    {
        bm_polymer_constitutive_params par = bm_polymer_constitutive_params_default(4u, 16u, 0.01f);
        CHECK(bm_polymer_constitutive_params_check(&par) == BM_OK);
        CHECK(bm_polymer_constitutive_params_check(NULL) == BM_ERR_ARG);
        bm_polymer_constitutive_params bad = par; bad.dt = FLT_MIN * 0.5f;
        CHECK(bm_polymer_constitutive_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.n_steps = 0u; bad.dt = NAN;
        CHECK(bm_polymer_constitutive_params_check(&bad) == BM_ERR_NONFINITE);
        float a0[24], fl[48], mt[32], af[24], st[24], ob[24];
        fill_constitutive_batch(a0, fl, mt, 4u);
        CHECK(bm_cpu_polymer_constitutive_f32(a0, fl, mt, af, st, ob, NULL, &par, NULL) == BM_OK);
        a0[0] = -1.0f; // non-SPD initial A -> RANGE
        CHECK(bm_cpu_polymer_constitutive_f32(a0, fl, mt, af, st, NULL, NULL, &par, NULL) == BM_ERR_RANGE);
        mt[31] = NAN;
        CHECK(bm_cpu_polymer_constitutive_f32(a0, fl, mt, af, st, NULL, NULL, &par, NULL) == BM_ERR_NONFINITE);
    }
}

// ---------------------------------------------------------------------------
// 2. Pillar 1 Physics: Bead-Spring Gaussian, WLC, NVE Conservation, FD Gradient
// ---------------------------------------------------------------------------

static void test_beadspring_physics(void)
{
    // 2a. Exact Ideal Gaussian Chain: <Re^2> = (N-1)b^2, <Rg^2> = (N^2-1)/(6N)b^2, 2K/(3N) = T
    {
        const uint32_t nc = 512u, nb = 16u;
        bm_polymer_beadspring_params par = bm_polymer_beadspring_params_default(nc, nb, 600u, 0.04f);
        par.k_fene = 0.0f;
        par.k_harm = 3.0f;
        par.r0_harm = 0.0f;
        par.eps_wca = 0.0f;
        par.kappa_bend = 0.0f;
        par.gamma_lang = 1.0f;
        par.temp_kbt = 1.0f;
        par.box_len = 0.0f;
        par.seed = 19701u;

        float *pos = (float *)calloc((size_t)nc * nb * 3u, sizeof(float));
        float *vel = (float *)calloc((size_t)nc * nb * 3u, sizeof(float));
        float *pout = (float *)malloc((size_t)nc * nb * 3u * sizeof(float));
        float *vout = (float *)malloc((size_t)nc * nb * 3u * sizeof(float));
        float *obs = (float *)malloc((size_t)nc * 8u * sizeof(float));
        // Compact random-walk initial configurations so relaxation reaches exact equilibrium cleanly
        for (uint32_t c = 0u; c < nc; c++) {
            double rx = 0.0, ry = 0.0, rz = 0.0;
            for (uint32_t i = 0u; i < nb; i++) {
                size_t k = ((size_t)c * nb + i) * 3u;
                pos[k + 0u] = (float)rx; pos[k + 1u] = (float)ry; pos[k + 2u] = (float)rz;
                double th = 2.3999632 * (double)(c * nb + i + 1u);
                double cz = -1.0 + 2.0 * (double)(((c * 131u + i * 37u) % 997u)) / 996.0;
                double sz = sqrt(fmax(0.0, 1.0 - cz * cz));
                rx += sz * cos(th); ry += sz * sin(th); rz += cz;
            }
        }

        CHECK(bm_cpu_polymer_beadspring_f32(pos, vel, pout, vout, obs, NULL, &par, NULL) == BM_OK);
        double re2_sum = 0.0, rg2_sum = 0.0, t_sum = 0.0;
        for (uint32_t c = 0u; c < nc; c++) {
            re2_sum += obs[c * 8u + 0u];
            rg2_sum += obs[c * 8u + 1u];
            t_sum   += obs[c * 8u + 2u];
        }
        double re2_mean = re2_sum / (double)nc;
        double rg2_mean = rg2_sum / (double)nc;
        double t_mean   = t_sum / (double)nc;
        double re2_ex = (double)(nb - 1u);
        double rg2_ex = ((double)nb * (double)nb - 1.0) / (6.0 * (double)nb);
        CHECK(fabs(re2_mean - re2_ex) / re2_ex < 0.12);
        CHECK(fabs(rg2_mean - rg2_ex) / rg2_ex < 0.12);
        CHECK(fabs(t_mean - 1.0) < 0.06);
        free(pos); free(vel); free(pout); free(vout); free(obs);
    }

    // 2b. Kratky-Porod Semiflexible Chain: <Re^2> matches Porod-Kratky
    {
        const uint32_t nc = 256u, nb = 16u;
        bm_polymer_beadspring_params par = bm_polymer_beadspring_params_default(nc, nb, 900u, 0.015f);
        par.k_fene = 0.0f;
        par.k_harm = 80.0f;
        par.r0_harm = 1.0f;
        par.eps_wca = 0.0f;
        par.kappa_bend = 4.0f;
        par.gamma_lang = 1.0f;
        par.temp_kbt = 1.0f;
        par.box_len = 0.0f;
        par.seed = 19702u;

        float *pos = (float *)malloc((size_t)nc * nb * 3u * sizeof(float));
        float *vel = (float *)calloc((size_t)nc * nb * 3u, sizeof(float));
        float *pout = (float *)malloc((size_t)nc * nb * 3u * sizeof(float));
        float *vout = (float *)malloc((size_t)nc * nb * 3u * sizeof(float));
        float *obs = (float *)malloc((size_t)nc * 8u * sizeof(float));
        // Moderately curved initial arcs near equilibrium Re^2 ~ 85
        for (uint32_t c = 0u; c < nc; c++) {
            double rx = 0.0, ry = 0.0, rz = 0.0;
            double curv = 0.16 + 0.04 * sin(0.7 * (double)c);
            for (uint32_t i = 0u; i < nb; i++) {
                size_t k = ((size_t)c * nb + i) * 3u;
                pos[k + 0u] = (float)rx; pos[k + 1u] = (float)ry; pos[k + 2u] = (float)rz;
                double ang = curv * (double)i;
                rx += cos(ang); ry += sin(ang); rz += 0.05 * sin(0.5 * (double)i + (double)c);
            }
        }

        CHECK(bm_cpu_polymer_beadspring_f32(pos, vel, pout, vout, obs, NULL, &par, NULL) == BM_OK);
        double re2_sum = 0.0;
        for (uint32_t c = 0u; c < nc; c++) re2_sum += obs[c * 8u + 0u];
        double re2_mean = re2_sum / (double)nc;
        double lc = (double)(nb - 1u);
        double lp = 4.0;
        double re2_kp = 2.0 * lp * lc - 2.0 * lp * lp * (1.0 - exp(-lc / lp));
        CHECK(re2_mean > 2.5 * lc);
        CHECK(fabs(re2_mean - re2_kp) / re2_kp < 0.15);
        free(pos); free(vel); free(pout); free(vout); free(obs);
    }

    // 2c. Microcanonical NVE (gamma_lang = 0): Energy, Linear & Angular Momentum Conservation
    {
        const uint32_t nc = 4u, nb = 12u;
        bm_polymer_beadspring_params par = bm_polymer_beadspring_params_default(nc, nb, 200u, 0.001f);
        par.k_fene = 30.0f; par.r0_fene = 1.5f;
        par.eps_wca = 1.0f; par.sigma_wca = 1.0f;
        par.kappa_bend = 2.0f;
        par.gamma_lang = 0.0f;
        par.box_len = 0.0f;

        float pos[4 * 12 * 3], vel[4 * 12 * 3], pout[4 * 12 * 3], vout[4 * 12 * 3], obs0[4 * 8], obs1[4 * 8];
        fill_beadspring_chains(pos, vel, nc, nb, 0.96f, 0.0f, 0.25f);

        bm_polymer_beadspring_params p_init = par;
        p_init.n_steps = 0u;
        CHECK(bm_cpu_polymer_beadspring_f32(pos, vel, pout, vout, obs0, NULL, &p_init, NULL) == BM_OK);
        CHECK(bm_cpu_polymer_beadspring_f32(pos, vel, pout, vout, obs1, NULL, &par, NULL) == BM_OK);

        for (uint32_t c = 0u; c < nc; c++) {
            double e0 = (double)obs0[c * 8u + 4u];
            double e1 = (double)obs1[c * 8u + 4u];
            CHECK(fabs(e1 - e0) / (fabs(e0) + 1.0) < 1.0e-4);

            double lin0[3] = {0, 0, 0}, lin1[3] = {0, 0, 0};
            double ang0[3] = {0, 0, 0}, ang1[3] = {0, 0, 0};
            for (uint32_t i = 0u; i < nb; i++) {
                size_t k = ((size_t)c * nb + i) * 3u;
                for (int d = 0; d < 3; d++) {
                    lin0[d] += vel[k + (size_t)d];
                    lin1[d] += vout[k + (size_t)d];
                }
                ang0[0] += (double)pos[k + 1u] * vel[k + 2u] - (double)pos[k + 2u] * vel[k + 1u];
                ang0[1] += (double)pos[k + 2u] * vel[k + 0u] - (double)pos[k + 0u] * vel[k + 2u];
                ang0[2] += (double)pos[k + 0u] * vel[k + 1u] - (double)pos[k + 1u] * vel[k + 0u];
                ang1[0] += (double)pout[k + 1u] * vout[k + 2u] - (double)pout[k + 2u] * vout[k + 1u];
                ang1[1] += (double)pout[k + 2u] * vout[k + 0u] - (double)pout[k + 0u] * vout[k + 2u];
                ang1[2] += (double)pout[k + 0u] * vout[k + 1u] - (double)pout[k + 1u] * vout[k + 0u];
            }
            for (int d = 0; d < 3; d++) {
                CHECK(fabs(lin1[d] - lin0[d]) < 1.0e-5);
                CHECK(fabs(ang1[d] - ang0[d]) < 1.0e-4);
            }
        }
    }

    // 2d. Central-FD Force-Energy Gradient Parity & 1T == 10T
    {
        const uint32_t nb = 6u;
        bm_polymer_beadspring_params par = bm_polymer_beadspring_params_default(1u, nb, 1u, 1.0e-5f);
        par.k_fene = 30.0f; par.r0_fene = 1.5f;
        par.k_harm = 5.0f;  par.r0_harm = 0.9f;
        par.eps_wca = 1.0f; par.sigma_wca = 1.0f;
        par.kappa_bend = 3.0f; par.gamma_lang = 0.0f; par.box_len = 0.0f;

        float pos[6 * 3] = {
            0.00f, 0.00f, 0.00f,
            0.94f, 0.12f, 0.05f,
            1.78f, 0.56f, 0.10f,
            1.02f, 1.04f, 0.12f, // r(0,3) ~ 1.46, r(1,3) ~ 0.93 (active WCA), r(2,3) ~ 0.90 (moderate FENE)
            0.22f, 1.52f, 0.18f,
           -0.56f, 1.08f, 0.25f,
        };
        float vel[6 * 3] = {0}, pout[6 * 3], vout[6 * 3], obs[8];
        CHECK(bm_cpu_polymer_beadspring_f32(pos, vel, pout, vout, obs, NULL, &par, NULL) == BM_OK);

        double fsum[3] = {0, 0, 0};
        for (uint32_t i = 0u; i < nb; i++) {
            for (int d = 0; d < 3; d++) fsum[d] += (double)vout[i * 3u + (size_t)d] / (double)par.dt;
        }
        CHECK(fabs(fsum[0]) < 1.0e-4 && fabs(fsum[1]) < 1.0e-4 && fabs(fsum[2]) < 1.0e-4);

        const float h = 2.0e-3f;
        bm_polymer_beadspring_params p_eval = par;
        p_eval.n_steps = 0u;
        double max_fd_err = 0.0;
        for (uint32_t k = 0u; k < nb * 3u; k++) {
            float pp[6 * 3], pm[6 * 3], op[8], om[8];
            memcpy(pp, pos, sizeof pos); memcpy(pm, pos, sizeof pos);
            pp[k] += h; pm[k] -= h;
            CHECK(bm_cpu_polymer_beadspring_f32(pp, vel, pout, vout, op, NULL, &p_eval, NULL) == BM_OK);
            CHECK(bm_cpu_polymer_beadspring_f32(pm, vel, pout, vout, om, NULL, &p_eval, NULL) == BM_OK);
            double f_fd = -((double)op[3] - (double)om[3]) / (2.0 * (double)h);
            CHECK(bm_cpu_polymer_beadspring_f32(pos, vel, pout, vout, obs, NULL, &par, NULL) == BM_OK);
            double f_an = (double)vout[k] / (double)par.dt;
            double rel = fabs(f_an - f_fd) / (fabs(f_fd) + 1.0);
            if (rel > max_fd_err) max_fd_err = rel;
        }
        CHECK(max_fd_err < 1.0e-3);

        // 1T == 10T on periodic multi-chain melt (box_len > chain span so no self-wrap overlap)
        const uint32_t nc = 16u;
        bm_polymer_beadspring_params par1t = bm_polymer_beadspring_params_default(nc, 16u, 10u, 0.005f);
        par1t.threads = 1u; par1t.box_len = 16.0f; par1t.kappa_bend = 1.5f;
        bm_polymer_beadspring_params par10t = par1t; par10t.threads = 10u;
        float *p_i = (float *)malloc((size_t)nc * 16u * 3u * 4u);
        float *v_i = (float *)malloc((size_t)nc * 16u * 3u * 4u);
        float *p_o1 = (float *)malloc((size_t)nc * 16u * 3u * 4u);
        float *v_o1 = (float *)malloc((size_t)nc * 16u * 3u * 4u);
        float *o_1 = (float *)malloc((size_t)nc * 8u * 4u);
        float *s_1 = (float *)malloc((size_t)nc * 6u * 4u);
        float *p_o10 = (float *)malloc((size_t)nc * 16u * 3u * 4u);
        float *v_o10 = (float *)malloc((size_t)nc * 16u * 3u * 4u);
        float *o_10 = (float *)malloc((size_t)nc * 8u * 4u);
        float *s_10 = (float *)malloc((size_t)nc * 6u * 4u);
        fill_beadspring_chains(p_i, v_i, nc, 16u, 0.96f, 16.0f, 0.3f);
        CHECK(bm_cpu_polymer_beadspring_f32(p_i, v_i, p_o1, v_o1, o_1, s_1, &par1t, NULL) == BM_OK);
        CHECK(bm_cpu_polymer_beadspring_f32(p_i, v_i, p_o10, v_o10, o_10, s_10, &par10t, NULL) == BM_OK);
        CHECK(max_abs_diff(p_o1, p_o10, (size_t)nc * 16u * 3u) < 1.0e-6);
        CHECK(max_abs_diff(v_o1, v_o10, (size_t)nc * 16u * 3u) < 1.0e-6);
        CHECK(max_abs_diff(o_1, o_10, (size_t)nc * 8u) < 1.0e-6);
        CHECK(max_abs_diff(s_1, s_10, (size_t)nc * 6u) < 1.0e-6);
        free(p_i); free(v_i); free(p_o1); free(v_o1); free(o_1); free(s_1);
        free(p_o10); free(v_o10); free(o_10); free(s_10);
    }
}

// ---------------------------------------------------------------------------
// 3. Pillar 2 Physics: Diblock SCFT Homogeneous, Leibler ODT, Adjoint & 3D
// ---------------------------------------------------------------------------

static void test_scft_physics(void)
{
    // 3a. Exact Homogeneous Disordered Free Energy & Adjoint Symmetry
    {
        const uint32_t nx = 16u, ny = 16u;
        bm_polymer_scft_params par = bm_polymer_scft_params_default(nx, ny, 32u, 10u, 0.35f, 12.0f);
        float wa[256], wb[256], wao[256], wbo[256], pa[256], pb[256], met[8];
        for (uint32_t i = 0u; i < 256u; i++) { wa[i] = 1.2f; wb[i] = 0.7f; }
        CHECK(bm_cpu_polymer_scft_f32(wa, wb, wao, wbo, pa, pb, met, &par, NULL) == BM_OK);
        double f_hom = 12.0 * 0.35 * 0.65;
        CHECK(fabs((double)met[1] - f_hom) < 1.0e-5);
        CHECK(fabs((double)met[7] - f_hom) < 1.0e-6);
        CHECK(met[6] < 1.0e-5f); // max_adjoint_err
        CHECK(met[2] < 1.0e-5f); // max_incomp_err
        CHECK(fabs((double)met[4] - 0.35) < 1.0e-5);
        CHECK(fabs((double)met[5] - 0.65) < 1.0e-5);
        for (uint32_t i = 0u; i < 256u; i++) {
            CHECK(fabsf(pa[i] - 0.35f) < 1.0e-5f);
            CHECK(fabsf(pa[i] + pb[i] - 1.0f) < 1.0e-5f);
        }
    }

    // 3b. Exact Leibler Critical Point (chi*N_c = 10.495 at f_A = 0.5)
    {
        const uint32_t nx = 32u, ny = 16u;
        const size_t nv = (size_t)nx * ny;
        float *wa = (float *)malloc(nv * 4u), *wb = (float *)malloc(nv * 4u);
        float *wao = (float *)malloc(nv * 4u), *wbo = (float *)malloc(nv * 4u);
        float *pa = (float *)malloc(nv * 4u), *pb = (float *)malloc(nv * 4u);
        float met_dis[8], met_ord[8];

        // Below ODT: chi*N = 9.0 -> perturbation decays to homogeneous
        bm_polymer_scft_params p_dis = bm_polymer_scft_params_default(nx, ny, 32u, 80u, 0.5f, 9.0f);
        p_dis.lx = 3.3f; p_dis.ly = 3.3f; p_dis.tol = 1.0e-5f; p_dis.anderson_m = 6u;
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                double s = 0.25 * cos(PT_TWO_PI * (double)x / (double)nx);
                wa[y * nx + x] = (float)s;
                wb[y * nx + x] = (float)(-s);
            }
        }
        CHECK(bm_cpu_polymer_scft_f32(wa, wb, wao, wbo, pa, pb, met_dis, &p_dis, NULL) == BM_OK);
        float max_dev = 0.0f;
        for (size_t i = 0u; i < nv; i++) {
            float d = fabsf(pa[i] - 0.5f);
            if (d > max_dev) max_dev = d;
        }
        CHECK(max_dev < 1.0e-2f);
        CHECK(fabs((double)met_dis[1] - 9.0 * 0.25) < 1.0e-4);

        // Above ODT: chi*N = 14.0 -> lamellar phase separation with F_lam < F_hom
        bm_polymer_scft_params p_ord = p_dis;
        p_ord.chi_n = 14.0f; p_ord.n_iters = 120u; p_ord.tol = 1.0e-5f;
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                double s = 1.0 * cos(PT_TWO_PI * (double)x / (double)nx);
                wa[y * nx + x] = (float)s;
                wb[y * nx + x] = (float)(-s);
            }
        }
        CHECK(bm_cpu_polymer_scft_f32(wa, wb, wao, wbo, pa, pb, met_ord, &p_ord, NULL) == BM_OK);
        float pmin = 1.0f, pmax = 0.0f;
        double avg_a = 0.0;
        for (size_t i = 0u; i < nv; i++) {
            if (pa[i] < pmin) pmin = pa[i];
            if (pa[i] > pmax) pmax = pa[i];
            avg_a += pa[i];
        }
        CHECK(pmax > 0.72f && pmin < 0.28f);
        CHECK((double)met_ord[1] < 14.0 * 0.25 - 0.05);
        CHECK(fabs(avg_a / (double)nv - 0.5) < 1.0e-5);
        CHECK(met_ord[2] < 1.0e-4f);
        CHECK(met_ord[6] < 1.0e-5f);
        CHECK(met_ord[3] < 1.0e-3f);

        free(wa); free(wb); free(wao); free(wbo); free(pa); free(pb);
    }

    // 3c. 3D SCFT (16x16x8) + 1T == 10T Parity
    {
        const uint32_t nx = 16u, ny = 16u, nz = 8u;
        const size_t nv = (size_t)nx * ny * nz;
        float *wa = (float *)malloc(nv * 4u), *wb = (float *)malloc(nv * 4u);
        float *w1a = (float *)malloc(nv * 4u), *w1b = (float *)malloc(nv * 4u);
        float *p1a = (float *)malloc(nv * 4u), *p1b = (float *)malloc(nv * 4u);
        float *w10a = (float *)malloc(nv * 4u), *w10b = (float *)malloc(nv * 4u);
        float *p10a = (float *)malloc(nv * 4u), *p10b = (float *)malloc(nv * 4u);
        float m1[8], m10[8];
        fill_scft_fields(wa, wb, nx, ny, nz, 0.6f);

        bm_polymer_scft_params par1t = bm_polymer_scft_params_default(nx, ny, 16u, 8u, 0.5f, 15.0f);
        par1t.nz = nz; par1t.lz = 4.0f; par1t.threads = 1u;
        bm_polymer_scft_params par10t = par1t; par10t.threads = 10u;
        CHECK(bm_cpu_polymer_scft_f32(wa, wb, w1a, w1b, p1a, p1b, m1, &par1t, NULL) == BM_OK);
        CHECK(bm_cpu_polymer_scft_f32(wa, wb, w10a, w10b, p10a, p10b, m10, &par10t, NULL) == BM_OK);
        CHECK(max_abs_diff(p1a, p10a, nv) < 1.0e-5);
        CHECK(max_abs_diff(w1a, w10a, nv) < 1.0e-5);
        CHECK(m1[6] < 1.0e-5f);
        CHECK(fabs((double)m1[1] - (double)m10[1]) < 1.0e-5);

        free(wa); free(wb); free(w1a); free(w1b); free(p1a); free(p1b);
        free(w10a); free(w10b); free(p10a); free(p10b);
    }
}

// ---------------------------------------------------------------------------
// 4. Pillar 3 Physics: Flory-Huggins Critical Point, Binodal, Common-Tangent
// ---------------------------------------------------------------------------

static void test_flory_physics(void)
{
    // 4a. Exact Binary Analytical Critical Point:
    //     phi_c = sqrt(N2)/(sqrt(N1)+sqrt(N2)), chi_c = (sqrt(N1)+sqrt(N2))^2 / (2 N1 N2)
    {
        const double pairs[3][2] = {{100.0, 1.0}, {10.0, 10.0}, {25.0, 4.0}};
        bm_polymer_flory_params par = bm_polymer_flory_params_default(1u, 2u);
        for (int k = 0; k < 3; k++) {
            double n1 = pairs[k][0], n2 = pairs[k][1];
            double s1 = sqrt(n1), s2 = sqrt(n2);
            double phi_c = s2 / (s1 + s2);
            double chi_c = (s1 + s2) * (s1 + s2) / (2.0 * n1 * n2);
            float ph0[2] = {(float)phi_c, (float)(1.0 - phi_c)};
            float nl[2]  = {(float)n1, (float)n2};
            float th_c[6], th_lo[6], th_hi[6], mu[2];
            float chi_m[4] = {0.0f, (float)chi_c, (float)chi_c, 0.0f};
            CHECK(bm_cpu_polymer_flory_f32(ph0, nl, chi_m, th_c, mu, NULL, NULL, NULL, &par, NULL) == BM_OK);
            CHECK(fabs((double)th_c[2]) < 1.0e-5); // lambda_min(H) == 0 at critical point
            chi_m[1] = chi_m[2] = (float)(0.98 * chi_c);
            CHECK(bm_cpu_polymer_flory_f32(ph0, nl, chi_m, th_lo, mu, NULL, NULL, NULL, &par, NULL) == BM_OK);
            CHECK(th_lo[2] > 0.0f);
            chi_m[1] = chi_m[2] = (float)(1.02 * chi_c);
            CHECK(bm_cpu_polymer_flory_f32(ph0, nl, chi_m, th_hi, mu, NULL, NULL, NULL, &par, NULL) == BM_OK);
            CHECK(th_hi[2] < 0.0f);
        }
    }

    // 4b. Exact Symmetric Binary Binodal: chi*N = ln((1-phi)/phi) / (1 - 2*phi)
    {
        const float chi_n_vals[3] = {2.6f, 3.0f, 4.0f};
        bm_polymer_flory_params par = bm_polymer_flory_params_default(3u, 2u);
        float ph0[6], nl[6], chi[12], th[18], mu[6], pha[6], phb[6];
        for (int b = 0; b < 3; b++) {
            ph0[b * 2 + 0] = 0.5f; ph0[b * 2 + 1] = 0.5f;
            nl[b * 2 + 0] = 10.0f; nl[b * 2 + 1] = 10.0f;
            float c = chi_n_vals[b] / 10.0f;
            chi[b * 4 + 0] = 0.0f; chi[b * 4 + 1] = c;
            chi[b * 4 + 2] = c;    chi[b * 4 + 3] = 0.0f;
        }
        CHECK(bm_cpu_polymer_flory_f32(ph0, nl, chi, th, mu, pha, phb, NULL, &par, NULL) == BM_OK);
        for (int b = 0; b < 3; b++) {
            double phi = (double)pha[b * 2 + 0];
            CHECK(fabs(phi - 0.5) > 0.05);
            double cn_got = log((1.0 - phi) / phi) / (1.0 - 2.0 * phi);
            CHECK(fabs(cn_got - (double)chi_n_vals[b]) < 1.0e-4);
            CHECK(fabs((double)pha[b * 2 + 0] + (double)phb[b * 2 + 0] - 1.0) < 1.0e-5);
            CHECK(th[b * 6 + 3] < th[b * 6 + 0]); // f_2phase < f_1phase
            CHECK(th[b * 6 + 5] == 1.0f);         // is_two_phase == 1
        }
    }

    // 4c. Asymmetric & Multicomponent (M = 4, 8, 12): Common-Tangent, Mass Balance, Gibbs-Duhem, 1T==10T
    {
        const uint32_t m_list[3] = {4u, 8u, 12u};
        for (int mi = 0; mi < 3; mi++) {
            uint32_t mc = m_list[mi];
            uint32_t batch = 16u;
            float *ph0 = (float *)malloc((size_t)batch * mc * 4u);
            float *nl  = (float *)malloc((size_t)batch * mc * 4u);
            float *chi = (float *)malloc((size_t)batch * mc * mc * 4u);
            float *t1  = (float *)malloc((size_t)batch * 6u * 4u);
            float *m1  = (float *)malloc((size_t)batch * mc * 4u);
            float *pa1 = (float *)malloc((size_t)batch * mc * 4u);
            float *pb1 = (float *)malloc((size_t)batch * mc * 4u);
            float *h1  = (float *)malloc((size_t)batch * (mc - 1u) * (mc - 1u) * 4u);
            float *t10  = (float *)malloc((size_t)batch * 6u * 4u);
            float *m10  = (float *)malloc((size_t)batch * mc * 4u);
            float *pa10 = (float *)malloc((size_t)batch * mc * 4u);
            float *pb10 = (float *)malloc((size_t)batch * mc * 4u);
            fill_flory_batch(ph0, nl, chi, batch, mc);
            for (size_t k = 0u; k < (size_t)batch * mc * mc; k++) chi[k] *= 1.8f;

            bm_polymer_flory_params par1t = bm_polymer_flory_params_default(batch, mc);
            par1t.threads = 1u;
            bm_polymer_flory_params par10t = par1t; par10t.threads = 10u;
            CHECK(bm_cpu_polymer_flory_f32(ph0, nl, chi, t1, m1, pa1, pb1, h1, &par1t, NULL) == BM_OK);
            CHECK(bm_cpu_polymer_flory_f32(ph0, nl, chi, t10, m10, pa10, pb10, NULL, &par10t, NULL) == BM_OK);
            CHECK(max_abs_diff(pa1, pa10, (size_t)batch * mc) < 1.0e-6);
            CHECK(max_abs_diff(t1, t10, (size_t)batch * 6u) < 1.0e-6);
            CHECK(max_abs_diff(m1, m10, (size_t)batch * mc) < 1.0e-6);

            uint32_t n_split = 0u;
            for (uint32_t b = 0u; b < batch; b++) {
                const float *q0 = ph0 + (size_t)b * mc;
                const float *n_v = nl + (size_t)b * mc;
                const float *cm = chi + (size_t)b * mc * mc;
                const float *qa = pa1 + (size_t)b * mc;
                const float *qb = pb1 + (size_t)b * mc;
                double f1 = t1[b * 6u + 0u], pi_osm = t1[b * 6u + 1u];
                double f2 = t1[b * 6u + 3u], theta = t1[b * 6u + 4u];
                CHECK(f2 <= f1 + 1.0e-6);
                // Exact Gibbs-Duhem & osmotic pressure consistency at feed phi_in
                double gd_sum = 0.0;
                for (uint32_t i = 0u; i < mc; i++) gd_sum += (double)q0[i] * (double)m1[(size_t)b * mc + i];
                CHECK(fabs(gd_sum - f1) < 1.0e-5);
                CHECK(fabs(pi_osm - (-(double)m1[(size_t)b * mc + (mc - 1u)])) < 1.0e-5);

                double sa = 0.0, sb = 0.0;
                for (uint32_t i = 0u; i < mc; i++) {
                    sa += qa[i]; sb += qb[i];
                    CHECK(fabs(theta * qa[i] + (1.0 - theta) * qb[i] - q0[i]) < 1.0e-5);
                }
                CHECK(fabs(sa - 1.0) < 1.0e-5 && fabs(sb - 1.0) < 1.0e-5);

                if (t1[b * 6u + 5u] > 0.5f && theta > 1.0e-3 && theta < 1.0 - 1.0e-3) {
                    n_split++;
                    double fa = 0.0, fb = 0.0, ga[16], gb[16], pia = 0.0, pib = 0.0;
                    for (uint32_t i = 0u; i < mc; i++) {
                        double cqa = 0.0, cqb = 0.0;
                        for (uint32_t j = 0u; j < mc; j++) {
                            cqa += (double)cm[(size_t)i * mc + j] * qa[j];
                            cqb += (double)cm[(size_t)i * mc + j] * qb[j];
                        }
                        fa += (qa[i] / n_v[i]) * log((double)qa[i]) + 0.5 * qa[i] * cqa;
                        fb += (qb[i] / n_v[i]) * log((double)qb[i]) + 0.5 * qb[i] * cqb;
                        ga[i] = (log((double)qa[i]) + 1.0) / n_v[i] + cqa;
                        gb[i] = (log((double)qb[i]) + 1.0) / n_v[i] + cqb;
                        pia += qa[i] * ga[i];
                        pib += qb[i] * gb[i];
                    }
                    pia -= fa; pib -= fb;
                    double max_mu_diff = 0.0;
                    for (uint32_t i = 0u; i < mc; i++) {
                        double d = fabs((ga[i] - pia) - (gb[i] - pib));
                        if (d > max_mu_diff) max_mu_diff = d;
                    }
                    double pi_osm_diff = fabs(-(ga[mc - 1u] - pia) + (gb[mc - 1u] - pib));
                    CHECK(max_mu_diff < 5.0e-4);
                    CHECK(pi_osm_diff < 5.0e-4);
                }
            }
            CHECK(n_split > 0u);
            free(ph0); free(nl); free(chi); free(t1); free(m1); free(pa1); free(pb1); free(h1);
            free(t10); free(m10); free(pa10); free(pb10);
        }
    }
}

// ---------------------------------------------------------------------------
// 5. Pillar 4 Physics: Rouse, Zimm, Tube (Doi-Edwards, CLF, CR) Rheology
// ---------------------------------------------------------------------------

static void test_rheology_physics(void)
{
    const uint32_t nf = 96u, nm_modes = 256u;
    float om[96], tm[96];
    for (uint32_t j = 0u; j < nf; j++) {
        double f = (double)j / (double)(nf - 1u);
        om[j] = (float)(1.0e-3 * pow(10.0, 7.0 * f));
        tm[j] = (float)(1.0e-6 * pow(10.0, 8.0 * f));
    }

    // 0: Rouse, 1: Zimm (h*=0 -> Rouse), 2: Zimm (h*=0.25, nu=0.5 -> w^{2/3}),
    // 3: Pure Doi-Edwards (Z=0, c_cr=0), 4: Entangled Tube + CLF (Z=20) + CR (c_cr=1)
    float smp[5 * 8] = {
        (float)BM_POLYMER_RHEO_ROUSE, 100.0f, 1.0f,  0.0f,  0.0f, 0.0f, 0.0f, 0.0f,
        (float)BM_POLYMER_RHEO_ZIMM,  100.0f, 1.0f,  0.0f,  0.5f, 0.0f, 0.0f, 0.0f,
        (float)BM_POLYMER_RHEO_ZIMM,  100.0f, 1.0f,  0.25f, 0.5f, 0.0f, 0.0f, 0.0f,
        (float)BM_POLYMER_RHEO_TUBE,  500.0f, 10.0f, 0.0f,  0.0f, 0.0f, 0.0f, 0.0f,
        (float)BM_POLYMER_RHEO_TUBE,  500.0f, 10.0f, 20.0f, 1.0f, 0.0f, 0.0f, 0.0f,
    };
    float gp[5 * 96], gpp[5 * 96], gt[5 * 96], eta[5 * 96], prp[5 * 4];
    bm_polymer_rheology_params par = bm_polymer_rheology_params_default(5u, nf, nm_modes);
    CHECK(bm_cpu_polymer_rheology_f32(smp, om, tm, gp, gpp, gt, eta, prp, &par, NULL) == BM_OK);

    // 5a. Zimm h*=0 == Rouse identically
    CHECK(max_rel_err_f32(gt, gt + nf, nf, 1e-6) < 1e-6);
    CHECK(max_rel_err_f32(gp, gp + nf, nf, 1e-6) < 1e-6);
    CHECK(max_rel_err_f32(gpp, gpp + nf, nf, 1e-6) < 1e-6);

    // 5b. Exact Rouse Terminal Maxwell Limits & High-Frequency w^{1/2} Scaling
    double eta0_rouse_ex = 0.0;
    for (uint32_t k = 1u; k <= nm_modes; k++) {
        eta0_rouse_ex += 100.0 * (0.5 / ((double)k * (double)k));
    }
    CHECK(fabs((double)prp[0] - eta0_rouse_ex) / eta0_rouse_ex < 1.0e-5);
    CHECK(fabs((double)gpp[0] / (double)om[0] - eta0_rouse_ex) / eta0_rouse_ex < 1.0e-3);
    double r_w = (double)om[2] / (double)om[0];
    CHECK(fabs((double)gp[2] / (double)gp[0] - r_w * r_w) / (r_w * r_w) < 1.0e-3);
    // Intermediate Rouse scaling: 30 <= w <= 500 -> G' ~ G'' ~ w^{1/2}
    int ir1 = -1, ir2 = -1;
    for (uint32_t j = 0u; j < nf; j++) {
        if (ir1 < 0 && om[j] >= 30.0f) ir1 = (int)j;
        if (om[j] <= 500.0f) ir2 = (int)j;
    }
    CHECK(ir1 >= 0 && ir2 > ir1);
    double slope_r = log((double)gp[ir2] / (double)gp[ir1]) / log((double)om[ir2] / (double)om[ir1]);
    CHECK(slope_r > 0.46 && slope_r < 0.54);
    CHECK(fabs((double)gpp[ir1] / (double)gp[ir1] - 1.0) < 0.12);

    // 5c. Zimm h*=0.25 High-Frequency w^{2/3} Scaling
    int iz1 = -1, iz2 = -1;
    for (uint32_t j = 0u; j < nf; j++) {
        if (iz1 < 0 && om[j] >= 25.0f) iz1 = (int)j;
        if (om[j] <= 250.0f) iz2 = (int)j;
    }
    CHECK(iz1 >= 0 && iz2 > iz1);
    const float *gp_z = gp + 2u * nf, *gpp_z = gpp + 2u * nf;
    double slope_z = log((double)gp_z[iz2] / (double)gp_z[iz1]) / log((double)om[iz2] / (double)om[iz1]);
    CHECK(slope_z > 0.60 && slope_z < 0.72);
    CHECK((double)gpp_z[iz1] / (double)gp_z[iz1] > 1.45 && (double)gpp_z[iz1] / (double)gp_z[iz1] < 2.0);

    // 5d. Pure Doi-Edwards Exact Moment-Matched Sum: mu(0) = 1.0, eta0 = (pi^2/12) G_e tau_d
    double eta0_de_ex = (PT_PI * PT_PI / 12.0) * 500.0 * 10.0;
    CHECK(fabs((double)prp[3 * 4 + 0] - eta0_de_ex) / eta0_de_ex < 1.0e-5);
    CHECK(fabs((double)prp[3 * 4 + 2] - 500.0) / 500.0 < 1.0e-5); // G(0) == G_e identically!
    CHECK(fabs((double)gt[3 * nf + 0] - 500.0) / 500.0 < 1.0e-3);

    // 5e. Tube + CLF + CR: Viscosity Reduction, Positivity, Complete Monotonicity, |eta*| Identity
    CHECK(prp[4 * 4 + 0] < prp[3 * 4 + 0]);
    for (uint32_t s = 0u; s < 5u; s++) {
        for (uint32_t j = 0u; j < nf; j++) {
            CHECK(gt[s * nf + j] >= 0.0f);
            if (j > 0u) CHECK(gt[s * nf + j] <= gt[s * nf + j - 1u] * (1.0f + 1.0e-6f));
            CHECK(gp[s * nf + j] > 0.0f && gpp[s * nf + j] > 0.0f);
            double eta_ex = hypot((double)gp[s * nf + j], (double)gpp[s * nf + j]) / (double)om[j];
            CHECK(fabs((double)eta[s * nf + j] - eta_ex) / (eta_ex + 1e-12) < 1.0e-5);
        }
    }

    // 5f. 1T == 10T Parity
    bm_polymer_rheology_params par1t = par; par1t.threads = 1u;
    bm_polymer_rheology_params par10t = par; par10t.threads = 10u;
    float gp10[5 * 96], gpp10[5 * 96], gt10[5 * 96], eta10[5 * 96], prp10[5 * 4];
    CHECK(bm_cpu_polymer_rheology_f32(smp, om, tm, gp, gpp, gt, eta, prp, &par1t, NULL) == BM_OK);
    CHECK(bm_cpu_polymer_rheology_f32(smp, om, tm, gp10, gpp10, gt10, eta10, prp10, &par10t, NULL) == BM_OK);
    CHECK(max_abs_diff(gp, gp10, 5 * 96) < 1.0e-6);
    CHECK(max_abs_diff(gpp, gpp10, 5 * 96) < 1.0e-6);
    CHECK(max_abs_diff(gt, gt10, 5 * 96) < 1.0e-6);
}

// ---------------------------------------------------------------------------
// 6. Pillar 5 Physics: WLC / eWLC / FJC Asymptotics, Invertibility, OSF/Manning
// ---------------------------------------------------------------------------

static void test_wlc_physics(void)
{
    const uint32_t n = 64u;
    float qx[64], fo[64], eo[64], co[64], wo[64], lo[64];
    const uint32_t kinds[4] = {
        BM_POLYMER_WLC_MARKO_SIGGIA,
        BM_POLYMER_WLC_BOUCHIAT_EWLC,
        BM_POLYMER_WLC_BOUCHIAT_EWLC,
        BM_POLYMER_WLC_FJC,
    };

    for (int k = 0; k < 4; k++) {
        bm_polymer_wlc_params par = bm_polymer_wlc_params_default(n, kinds[k]);
        par.kbt = 4.114f; par.l_p0 = 50.0f; par.contour_len = 1000.0f;
        par.l_bjerrum = 0.0f;
        par.k_stretch = (k == 2) ? 1000.0f : 0.0f;
        for (uint32_t i = 0u; i < n; i++) {
            double frac = (k == 2) ? (0.001 + 1.06 * (double)i / (double)(n - 1u))
                                   : (0.001 + 0.989 * (double)i / (double)(n - 1u));
            qx[i] = (float)frac;
        }
        CHECK(bm_cpu_polymer_wlc_f32(qx, NULL, NULL, fo, NULL, co, wo, lo, &par, NULL) == BM_OK);

        // Low-force & high-force WLC asymptotics (Marko-Siggia)
        if (k == 0) {
            double f_lo_ex = (1.5 * 4.114 / 50.0) * 0.001;
            CHECK(fabs((double)fo[0] - f_lo_ex) / f_lo_ex < 2.0e-3);
            double x_hi = (double)qx[n - 1u]; // 0.990
            double f_hi = (double)fo[n - 1u];
            double omx_ex = 0.5 * sqrt(4.114 / (f_hi * 50.0));
            CHECK(fabs((1.0 - x_hi) - omx_ex) / omx_ex < 5.0e-3);
        }
        // Exact Langevin identity for FJC: coth(u) - 1/u == x (u = f * 2*l_p / kBT)
        if (k == 3) {
            for (uint32_t i = 0u; i < n; i++) {
                double u = (double)fo[i] * (2.0 * 50.0) / 4.114;
                double x_lang = 1.0 / tanh(u) - 1.0 / u;
                CHECK(fabs(x_lang - (double)qx[i]) < 1.0e-5);
            }
        }

        // Exact forward-inverse invertibility: x(f(x)) == x (disjoint force_out!)
        float fo_chk[64];
        CHECK(bm_cpu_polymer_wlc_f32(qx, fo, NULL, fo_chk, eo, NULL, NULL, NULL, &par, NULL) == BM_OK);
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(fabs((double)eo[i] - (double)qx[i]) / ((double)qx[i] + 0.01) < 1.0e-5);
        }

        // Exact work integral derivative: dW/dz == f(z) where z = L * x
        float xp[64], xm[64], fp[64], fm[64], wp[64], wm[64];
        const float dx = 5.0e-4f;
        for (uint32_t i = 1u; i + 1u < n; i++) { xp[i] = qx[i] + dx; xm[i] = qx[i] - dx; }
        xp[0] = qx[1]; xm[0] = qx[1]; xp[n - 1u] = qx[n - 2u]; xm[n - 1u] = qx[n - 2u];
        CHECK(bm_cpu_polymer_wlc_f32(xp, NULL, NULL, fp, NULL, NULL, wp, NULL, &par, NULL) == BM_OK);
        CHECK(bm_cpu_polymer_wlc_f32(xm, NULL, NULL, fm, NULL, NULL, wm, NULL, &par, NULL) == BM_OK);
        for (uint32_t i = 2u; i + 2u < n; i++) {
            double dwdz = ((double)wp[i] - (double)wm[i]) / (2.0 * (double)dx * 1000.0);
            CHECK(fabs(dwdz - (double)fo[i]) / (fabs((double)fo[i]) + 1.0e-3) < 2.0e-3);
            double dzdf_fd = (2.0 * (double)dx * 1000.0) / ((double)fp[i] - (double)fm[i]);
            CHECK(fabs((double)co[i] - dzdf_fd) / (fabs(dzdf_fd) + 1.0e-3) < 5.0e-3);
        }
    }

    // 6b. Exact OSF Persistence + Manning Condensation Threshold (xi < 1 vs xi > 1)
    {
        float qx2[2] = {0.5f, 0.5f}, fo2[2], lp_lo[2], lp_hi[2];
        bm_polymer_wlc_params p_lo = bm_polymer_wlc_params_default(2u, BM_POLYMER_WLC_MARKO_SIGGIA);
        p_lo.l_p0 = 30.0f; p_lo.l_bjerrum = 0.7f; p_lo.charge_spacing = 1.0f; p_lo.kappa_debye = 1.0f;
        CHECK(bm_cpu_polymer_wlc_f32(qx2, NULL, NULL, fo2, NULL, NULL, NULL, lp_lo, &p_lo, NULL) == BM_OK);
        CHECK(fabs((double)lp_lo[0] - (30.0 + 0.7 / 4.0)) < 1.0e-5);

        bm_polymer_wlc_params p_hi = p_lo;
        p_hi.charge_spacing = 0.17f; // xi = 0.7 / 0.17 > 1 -> Manning condenses b_eff = l_B
        CHECK(bm_cpu_polymer_wlc_f32(qx2, NULL, NULL, fo2, NULL, NULL, NULL, lp_hi, &p_hi, NULL) == BM_OK);
        CHECK(fabs((double)lp_hi[0] - (30.0 + 1.0 / (4.0 * 0.7))) < 1.0e-5);
    }

    // 6c. 1T == 10T (NEON fast path + multi-thread)
    {
        const uint32_t m = 512u;
        float *x_i = (float *)malloc(m * 4u), *f_i = (float *)malloc(m * 4u);
        float *o1 = (float *)malloc(m * 4u), *e1 = (float *)malloc(m * 4u);
        float *o10 = (float *)malloc(m * 4u), *e10 = (float *)malloc(m * 4u);
        fill_wlc_batch(x_i, f_i, NULL, m, 1);
        bm_polymer_wlc_params par1t = bm_polymer_wlc_params_default(m, BM_POLYMER_WLC_BOUCHIAT_EWLC);
        par1t.k_stretch = 1200.0f; par1t.threads = 1u;
        bm_polymer_wlc_params par10t = par1t; par10t.threads = 10u;
        CHECK(bm_cpu_polymer_wlc_f32(x_i, f_i, NULL, o1, e1, NULL, NULL, NULL, &par1t, NULL) == BM_OK);
        CHECK(bm_cpu_polymer_wlc_f32(x_i, f_i, NULL, o10, e10, NULL, NULL, NULL, &par10t, NULL) == BM_OK);
        CHECK(max_abs_diff(o1, o10, m) < 1.0e-6);
        CHECK(max_abs_diff(e1, e10, m) < 1.0e-6);
        free(x_i); free(f_i); free(o1); free(e1); free(o10); free(e10);
    }
}

// ---------------------------------------------------------------------------
// 7. Pillar 6 Physics: Constitutive ODEs (Oldroyd-B, Giesekus, FENE-P, Rolie-Poly)
// ---------------------------------------------------------------------------

static void test_constitutive_physics(void)
{
    // 7a. Exact Analytical Oldroyd-B Startup Shear & Uniaxial Extension (Wi = 0.25 < 0.5)
    {
        const uint32_t n_steps = 400u;
        const float dt = 0.01f;
        const double lam = 1.5, etap = 2.4, gdot = 3.0, edot = 0.25 / lam;
        float a0[12] = {1, 1, 1, 0, 0, 0,  1, 1, 1, 0, 0, 0};
        float fl[24] = {0};
        fl[1] = (float)gdot; fl[10] = (float)gdot;
        fl[12 + 0] = (float)edot; fl[12 + 4] = (float)(-0.5 * edot); fl[12 + 8] = (float)(-0.5 * edot);
        fl[12 + 11] = (float)edot;
        float mt[16] = {
            (float)BM_POLYMER_CONST_OLDROYD_B, (float)etap, (float)lam, 0, 0, 1.0f, 0, -0.5f,
            (float)BM_POLYMER_CONST_OLDROYD_B, (float)etap, (float)lam, 0, 0, 1.0f, 0, -0.5f,
        };
        float af[12], st[12], ob[12];
        bm_polymer_constitutive_params par = bm_polymer_constitutive_params_default(2u, n_steps, dt);
        CHECK(bm_cpu_polymer_constitutive_f32(a0, fl, mt, af, st, ob, NULL, &par, NULL) == BM_OK);

        double T = (double)n_steps * (double)dt;
        double eT = exp(-T / lam);
        double txy_ex = etap * gdot * (1.0 - eT);
        double n1_ex  = 2.0 * etap * lam * gdot * gdot * (1.0 - eT * (1.0 + T / lam));
        CHECK(fabs((double)st[3] - txy_ex) / txy_ex < 1.0e-5);
        CHECK(fabs((double)ob[0] - n1_ex) / n1_ex < 1.0e-5);
        CHECK(fabs((double)ob[1]) < 1.0e-5); // N2 == 0

        double wi = lam * edot;
        double axx_ex = (1.0 - 2.0 * wi * exp(-(1.0 - 2.0 * wi) * T / lam)) / (1.0 - 2.0 * wi);
        double ayy_ex = (1.0 + wi * exp(-(1.0 + wi) * T / lam)) / (1.0 + wi);
        double eta_e_ex = (etap / (lam * edot)) * (axx_ex - ayy_ex);
        CHECK(fabs((double)af[6] - axx_ex) / axx_ex < 1.0e-5);
        CHECK(fabs((double)af[7] - ayy_ex) / ayy_ex < 1.0e-5);
        CHECK(fabs((double)ob[6 + 3] - eta_e_ex) / eta_e_ex < 1.0e-5);
    }

    // 7b. Exact Giesekus Steady Shear Algebraic Residual + Shear Thinning + N2/N1 in (-0.5, 0)
    {
        const double lam = 1.0, etap = 2.0, alpha = 0.2, gdot = 5.0;
        float a0[6] = {1, 1, 1, 0, 0, 0};
        float fl[12] = {0}; fl[1] = (float)gdot; fl[10] = (float)gdot;
        float mt[8] = {(float)BM_POLYMER_CONST_GIESEKUS, (float)etap, (float)lam, (float)alpha, 0, 1.0f, 0, -0.5f};
        float af[6], st[6], ob[6];
        bm_polymer_constitutive_params par = bm_polymer_constitutive_params_default(1u, 1500u, 0.01f);
        CHECK(bm_cpu_polymer_constitutive_f32(a0, fl, mt, af, st, ob, NULL, &par, NULL) == BM_OK);

        double bxx = af[0] - 1.0, byy = af[1] - 1.0, bxy = af[3];
        double r_xx = bxx + alpha * (bxx * bxx + bxy * bxy) - 2.0 * lam * gdot * bxy;
        double r_yy = byy + alpha * (bxy * bxy + byy * byy);
        double r_xy = bxy + alpha * (bxx + byy) * bxy - lam * gdot * (byy + 1.0);
        CHECK(fabs(r_xx) < 1.0e-4 && fabs(r_yy) < 1.0e-4 && fabs(r_xy) < 1.0e-4);
        CHECK((double)ob[2] < etap * 0.6); // strong shear thinning
        double n2_n1 = (double)ob[1] / (double)ob[0];
        CHECK(n2_n1 < -0.05 && n2_n1 > -0.5);
    }

    // 7c. High-Weissenberg (Wi = 100) Strict SPD & FENE-P Bounded Trace + Rolie-Poly + LAOS
    {
        float a0[6 * 6], fl[6 * 12] = {0}, mt[6 * 8];
        for (int i = 0; i < 6; i++) {
            a0[i * 6 + 0] = 1.0f; a0[i * 6 + 1] = 1.0f; a0[i * 6 + 2] = 1.0f;
            a0[i * 6 + 3] = 0.0f; a0[i * 6 + 4] = 0.0f; a0[i * 6 + 5] = 0.0f;
        }
        // 0: Oldroyd-B Wi=100 shear
        fl[0 * 12 + 1] = 100.0f; fl[0 * 12 + 10] = 100.0f;
        // 1: Giesekus Wi=100 shear
        fl[1 * 12 + 1] = 100.0f; fl[1 * 12 + 10] = 100.0f;
        // 2: FENE-P Wi=100 shear
        fl[2 * 12 + 1] = 100.0f; fl[2 * 12 + 10] = 100.0f;
        // 3: FENE-P Wi=100 uniaxial extension
        fl[3 * 12 + 0] = 100.0f; fl[3 * 12 + 4] = -50.0f; fl[3 * 12 + 8] = -50.0f; fl[3 * 12 + 11] = 100.0f;
        // 4: Rolie-Poly Wi=100 shear
        fl[4 * 12 + 1] = 100.0f; fl[4 * 12 + 10] = 100.0f;
        // 5: Rolie-Poly LAOS
        fl[5 * 12 + 1] = 20.0f; fl[5 * 12 + 9] = 2.0f; fl[5 * 12 + 10] = 20.0f;

        float mt_init[6 * 8] = {
            (float)BM_POLYMER_CONST_OLDROYD_B,  1.0f, 1.0f, 0.0f,   0.0f,   1.0f, 0.0f, -0.5f,
            (float)BM_POLYMER_CONST_GIESEKUS,   1.0f, 1.0f, 0.15f,  0.0f,   1.0f, 0.0f, -0.5f,
            (float)BM_POLYMER_CONST_FENEP,      1.0f, 1.0f, 0.0f,   100.0f, 1.0f, 0.0f, -0.5f,
            (float)BM_POLYMER_CONST_FENEP,      1.0f, 1.0f, 0.0f,   100.0f, 1.0f, 0.0f, -0.5f,
            (float)BM_POLYMER_CONST_ROLIE_POLY, 1.0f, 1.0f, 0.0f,   0.0f,   0.1f, 0.5f, -0.5f,
            (float)BM_POLYMER_CONST_ROLIE_POLY, 1.0f, 1.0f, 0.0f,   0.0f,   0.2f, 0.5f, -0.5f,
        };
        memcpy(mt, mt_init, sizeof mt);

        float af[6 * 6], st[6 * 6], ob[6 * 6];
        bm_polymer_constitutive_params par = bm_polymer_constitutive_params_default(6u, 500u, 0.002f);
        CHECK(bm_cpu_polymer_constitutive_f32(a0, fl, mt, af, st, ob, NULL, &par, NULL) == BM_OK);
        for (uint32_t m = 0u; m < 6u; m++) {
            CHECK(ob[m * 6u + 4u] > 0.0f); // strict lambda_min(A) > 0 at Wi=100!
            CHECK(isfinite(ob[m * 6u + 5u]) && ob[m * 6u + 5u] >= 3.0f - 1.0e-3f);
        }
        CHECK(ob[2 * 6u + 5u] < 100.0f);
        CHECK(ob[3 * 6u + 5u] < 100.0f);

        // Rolie-Poly huge lambda_R -> Oldroyd-B limit
        float a_rp[12] = {1, 1, 1, 0, 0, 0,  1, 1, 1, 0, 0, 0};
        float fl_rp[24] = {0}; fl_rp[1] = 2.0f; fl_rp[10] = 2.0f; fl_rp[13] = 2.0f; fl_rp[22] = 2.0f;
        float mt_rp[16] = {
            (float)BM_POLYMER_CONST_OLDROYD_B,  2.0f, 1.0f, 0.0f, 0.0f, 1.0f,   0.0f, -0.5f,
            (float)BM_POLYMER_CONST_ROLIE_POLY, 2.0f, 1.0f, 0.0f, 0.0f, 1.0e6f, 0.0f, -0.5f,
        };
        float afr[12], str[12], obr[12];
        bm_polymer_constitutive_params pr = bm_polymer_constitutive_params_default(2u, 200u, 0.005f);
        CHECK(bm_cpu_polymer_constitutive_f32(a_rp, fl_rp, mt_rp, afr, str, obr, NULL, &pr, NULL) == BM_OK);
        CHECK(max_rel_err_f32(str, str + 6, 6u, 1e-2) < 1.0e-4);

        // 1T == 10T
        bm_polymer_constitutive_params par1t = par; par1t.threads = 1u;
        bm_polymer_constitutive_params par10t = par; par10t.threads = 10u;
        float af1[36], st1[36], af10[36], st10[36];
        CHECK(bm_cpu_polymer_constitutive_f32(a0, fl, mt, af1, st1, NULL, NULL, &par1t, NULL) == BM_OK);
        CHECK(bm_cpu_polymer_constitutive_f32(a0, fl, mt, af10, st10, NULL, NULL, &par10t, NULL) == BM_OK);
        CHECK(max_abs_diff(af1, af10, 36u) < 1.0e-6);
        CHECK(max_abs_diff(st1, st10, 36u) < 1.0e-6);
    }
}

// ---------------------------------------------------------------------------
// 8. CPU 4-Thread Concurrency Stress (TSan)
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    int role;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *raw)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)raw;
    for (int it = 0; it < 4; it++) {
        if (a->role == 0) {
            bm_polymer_beadspring_params par = bm_polymer_beadspring_params_default(8u, 12u, 6u, 0.005f);
            par.threads = 2u;
            float pi[8 * 12 * 3], vi[8 * 12 * 3], po[8 * 12 * 3], vo[8 * 12 * 3], ob[8 * 8];
            fill_beadspring_chains(pi, vi, 8u, 12u, 0.96f, 0.0f, 0.2f);
            if (bm_cpu_polymer_beadspring_f32(pi, vi, po, vo, ob, NULL, &par, NULL) != BM_OK) a->fails++;

            bm_polymer_scft_params ps = bm_polymer_scft_params_default(16u, 16u, 16u, 4u, 0.5f, 14.0f);
            ps.threads = 2u;
            float wa[256], wb[256], wao[256], wbo[256], pa[256], pb[256];
            fill_scft_fields(wa, wb, 16u, 16u, 1u, 0.3f);
            if (bm_cpu_polymer_scft_f32(wa, wb, wao, wbo, pa, pb, NULL, &ps, NULL) != BM_OK) a->fails++;
        } else if (a->role == 1) {
            bm_polymer_flory_params pf = bm_polymer_flory_params_default(16u, 4u);
            pf.threads = 2u;
            float q0[64], nl[64], ch[256], th[96], mu[64], pa[64], pb[64];
            fill_flory_batch(q0, nl, ch, 16u, 4u);
            if (bm_cpu_polymer_flory_f32(q0, nl, ch, th, mu, pa, pb, NULL, &pf, NULL) != BM_OK) a->fails++;
        } else if (a->role == 2) {
            bm_polymer_rheology_params pr = bm_polymer_rheology_params_default(12u, 16u, 32u);
            pr.threads = 2u;
            float sm[12 * 8], om[16], tm[16], gp[12 * 16], gpp[12 * 16], gt[12 * 16];
            fill_rheology_batch(sm, om, tm, 12u, 16u);
            if (bm_cpu_polymer_rheology_f32(sm, om, tm, gp, gpp, gt, NULL, NULL, &pr, NULL) != BM_OK) a->fails++;
        } else {
            bm_polymer_wlc_params pw = bm_polymer_wlc_params_default(64u, BM_POLYMER_WLC_BOUCHIAT_EWLC);
            pw.k_stretch = 1200.0f; pw.threads = 2u;
            float qx[64], qf[64], fo[64], eo[64];
            fill_wlc_batch(qx, qf, NULL, 64u, 1);
            if (bm_cpu_polymer_wlc_f32(qx, qf, NULL, fo, eo, NULL, NULL, NULL, &pw, NULL) != BM_OK) a->fails++;

            bm_polymer_constitutive_params pc = bm_polymer_constitutive_params_default(16u, 32u, 0.01f);
            pc.threads = 2u;
            float a0[16 * 6], fl[16 * 12], mt[16 * 8], af[16 * 6], st[16 * 6];
            fill_constitutive_batch(a0, fl, mt, 16u);
            if (bm_cpu_polymer_constitutive_f32(a0, fl, mt, af, st, NULL, NULL, &pc, NULL) != BM_OK) a->fails++;
        }
    }
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].role = i; args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }
}

// ---------------------------------------------------------------------------
// 9. Hardware GPU / HETERO Helpers & Test Suites
// ---------------------------------------------------------------------------

static id<MTLBuffer> make_shared_buf(id<MTLDevice> dev, size_t payload,
                                     size_t pre, size_t post)
{
    size_t total = pre + payload + post;
    id<MTLBuffer> buf = [dev newBufferWithLength:total > 0u ? total : 16u
                                         options:MTLResourceStorageModeShared];
    CHECK(buf != nil);
    memset(buf.contents, 0xA5, total);
    return buf;
}

static int check_guard_canaries(id<MTLBuffer> buf, size_t pre, size_t payload,
                                size_t post)
{
    const uint8_t *raw = (const uint8_t *)buf.contents;
    for (size_t i = 0u; i < pre; i++) {
        if (raw[i] != 0xA5u) return 0;
    }
    for (size_t i = 0u; i < post; i++) {
        if (raw[pre + payload + i] != 0xA5u) return 0;
    }
    return 1;
}

static id<MTLBuffer> copy_to_private(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                     const void *src, size_t bytes)
{
    id<MTLBuffer> stg = [dev newBufferWithBytes:src length:bytes options:MTLResourceStorageModeShared];
    id<MTLBuffer> prv = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:stg sourceOffset:0u toBuffer:prv destinationOffset:0u size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);
    return prv;
}

static void test_hw_parity_all_six(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_polymer *ctx_cpu = NULL, *ctx_gpu = NULL, *ctx_het = NULL, *ctx_auto = NULL;
    CHECK(bm_gpu_polymer_create((__bridge void *)dev, (__bridge void *)q, BM_POLYMER_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_polymer_create((__bridge void *)dev, (__bridge void *)q, BM_POLYMER_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_polymer_create((__bridge void *)dev, (__bridge void *)q, BM_POLYMER_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_polymer_create((__bridge void *)dev, (__bridge void *)q, BM_POLYMER_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK);
    bm_gpu_polymer *ctxs[4] = {ctx_cpu, ctx_gpu, ctx_het, ctx_auto};

    // 1a. Pillar 1 TG-SRAM path (nb = 32 <= 512)
    {
        const uint32_t nc = 64u, nb = 32u, nst = 8u;
        bm_polymer_beadspring_params par = bm_polymer_beadspring_params_default(nc, nb, nst, 0.005f);
        par.box_len = 36.0f; par.kappa_bend = 1.5f;
        size_t pv_bytes = (size_t)nc * nb * 3u * 4u, ob_bytes = (size_t)nc * 8u * 4u, st_bytes = (size_t)nc * 6u * 4u;
        id<MTLBuffer> bpi = make_shared_buf(dev, pv_bytes, 0u, 0u);
        id<MTLBuffer> bvi = make_shared_buf(dev, pv_bytes, 0u, 0u);
        id<MTLBuffer> bpo = make_shared_buf(dev, pv_bytes, 0u, 0u);
        id<MTLBuffer> bvo = make_shared_buf(dev, pv_bytes, 0u, 0u);
        id<MTLBuffer> bob = make_shared_buf(dev, ob_bytes, 0u, 0u);
        id<MTLBuffer> bst = make_shared_buf(dev, st_bytes, 0u, 0u);
        fill_beadspring_chains((float *)bpi.contents, (float *)bvi.contents, nc, nb, 0.96f, 36.0f, 0.3f);
        float *ref_p = (float *)malloc(pv_bytes), *ref_v = (float *)malloc(pv_bytes);
        float *ref_o = (float *)malloc(ob_bytes), *ref_s = (float *)malloc(st_bytes);
        CHECK(bm_cpu_polymer_beadspring_f32((float *)bpi.contents, (float *)bvi.contents, ref_p, ref_v, ref_o, ref_s, &par, NULL) == BM_OK);
        for (int c = 0; c < 4; c++) {
            bm_polymer_info inf = {0};
            CHECK(bm_gpu_polymer_beadspring_f32(ctxs[c],
                  (bm_polymer_buf){(__bridge void *)bpi, 0u}, (bm_polymer_buf){(__bridge void *)bvi, 0u},
                  (bm_polymer_buf){(__bridge void *)bpo, 0u}, (bm_polymer_buf){(__bridge void *)bvo, 0u},
                  (bm_polymer_buf){(__bridge void *)bob, 0u}, (bm_polymer_buf){(__bridge void *)bst, 0u},
                  &par, &inf) == BM_OK);
            CHECK(max_rel_err_f32(ref_p, (float *)bpo.contents, (size_t)nc * nb * 3u, 1e-2) < 1e-3);
            CHECK(max_rel_err_f32(ref_v, (float *)bvo.contents, (size_t)nc * nb * 3u, 0.5) < 2e-3);
            CHECK(max_rel_err_f32(ref_o, (float *)bob.contents, (size_t)nc * 8u, 1e-2) < 1e-3);
            CHECK(max_rel_err_f32(ref_s, (float *)bst.contents, (size_t)nc * 6u, 1e-2) < 1e-3);
            CHECK(inf.gpu_items + inf.cpu_items == nc);
        }
        free(ref_p); free(ref_v); free(ref_o); free(ref_s);
    }

    // 1b. Pillar 1 Device-Memory Fallback Path (nb = 600 > 512)
    {
        const uint32_t nc = 4u, nb = 600u, nst = 4u;
        bm_polymer_beadspring_params par = bm_polymer_beadspring_params_default(nc, nb, nst, 0.004f);
        par.box_len = 0.0f; par.kappa_bend = 1.0f;
        size_t pv_bytes = (size_t)nc * nb * 3u * 4u, ob_bytes = (size_t)nc * 8u * 4u;
        id<MTLBuffer> bpi = make_shared_buf(dev, pv_bytes, 0u, 0u);
        id<MTLBuffer> bvi = make_shared_buf(dev, pv_bytes, 0u, 0u);
        id<MTLBuffer> bpo = make_shared_buf(dev, pv_bytes, 0u, 0u);
        id<MTLBuffer> bvo = make_shared_buf(dev, pv_bytes, 0u, 0u);
        id<MTLBuffer> bob = make_shared_buf(dev, ob_bytes, 0u, 0u);
        fill_beadspring_chains((float *)bpi.contents, (float *)bvi.contents, nc, nb, 0.96f, 0.0f, 0.2f);
        float *ref_p = (float *)malloc(pv_bytes), *ref_v = (float *)malloc(pv_bytes), *ref_o = (float *)malloc(ob_bytes);
        CHECK(bm_cpu_polymer_beadspring_f32((float *)bpi.contents, (float *)bvi.contents, ref_p, ref_v, ref_o, NULL, &par, NULL) == BM_OK);
        CHECK(bm_gpu_polymer_beadspring_f32(ctx_gpu,
              (bm_polymer_buf){(__bridge void *)bpi, 0u}, (bm_polymer_buf){(__bridge void *)bvi, 0u},
              (bm_polymer_buf){(__bridge void *)bpo, 0u}, (bm_polymer_buf){(__bridge void *)bvo, 0u},
              (bm_polymer_buf){(__bridge void *)bob, 0u}, (bm_polymer_buf){NULL, 0u}, &par, NULL) == BM_OK);
        CHECK(max_rel_err_f32(ref_p, (float *)bpo.contents, (size_t)nc * nb * 3u, 1e-2) < 1e-3);
        CHECK(max_rel_err_f32(ref_o, (float *)bob.contents, (size_t)nc * 8u, 1e-2) < 1e-3);
        free(ref_p); free(ref_v); free(ref_o);
    }

    // 2. Pillar 2: 2D (32x32) & 3D (16x16x8) SCFT
    {
        const uint32_t grids[2][3] = {{32u, 32u, 1u}, {16u, 16u, 8u}};
        for (int g = 0; g < 2; g++) {
            uint32_t nx = grids[g][0], ny = grids[g][1], nz = grids[g][2];
            size_t nv = (size_t)nx * ny * nz, bytes = nv * 4u;
            bm_polymer_scft_params par = bm_polymer_scft_params_default(nx, ny, 16u, 8u, 0.5f, 14.0f);
            par.nz = nz; par.lz = 4.0f; par.anderson_m = 4u;
            id<MTLBuffer> bwa = make_shared_buf(dev, bytes, 0u, 0u);
            id<MTLBuffer> bwb = make_shared_buf(dev, bytes, 0u, 0u);
            id<MTLBuffer> bwoa = make_shared_buf(dev, bytes, 0u, 0u);
            id<MTLBuffer> bwob = make_shared_buf(dev, bytes, 0u, 0u);
            id<MTLBuffer> bpa = make_shared_buf(dev, bytes, 0u, 0u);
            id<MTLBuffer> bpb = make_shared_buf(dev, bytes, 0u, 0u);
            id<MTLBuffer> bmt = make_shared_buf(dev, 8u * 4u, 0u, 0u);
            fill_scft_fields((float *)bwa.contents, (float *)bwb.contents, nx, ny, nz, 0.7f);
            float *rwa = (float *)malloc(bytes), *rwb = (float *)malloc(bytes);
            float *rpa = (float *)malloc(bytes), *rpb = (float *)malloc(bytes);
            float rmt[8];
            CHECK(bm_cpu_polymer_scft_f32((float *)bwa.contents, (float *)bwb.contents,
                                          rwa, rwb, rpa, rpb, rmt, &par, NULL) == BM_OK);
            for (int c = 0; c < 4; c++) {
                bm_polymer_info inf = {0};
                CHECK(bm_gpu_polymer_scft_f32(ctxs[c],
                      (bm_polymer_buf){(__bridge void *)bwa, 0u}, (bm_polymer_buf){(__bridge void *)bwb, 0u},
                      (bm_polymer_buf){(__bridge void *)bwoa, 0u}, (bm_polymer_buf){(__bridge void *)bwob, 0u},
                      (bm_polymer_buf){(__bridge void *)bpa, 0u}, (bm_polymer_buf){(__bridge void *)bpb, 0u},
                      (bm_polymer_buf){(__bridge void *)bmt, 0u}, &par, &inf) == BM_OK);
                CHECK(max_rel_err_f32(rpa, (float *)bpa.contents, nv, 1e-2) < 5e-3);
                CHECK(max_rel_err_f32(rpb, (float *)bpb.contents, nv, 1e-2) < 5e-3);
                const float *gmt = (const float *)bmt.contents;
                CHECK(fabs((double)gmt[1] - (double)rmt[1]) < 5e-4);
                CHECK(gmt[6] < 1e-4f);
            }
            free(rwa); free(rwb); free(rpa); free(rpb);
        }
    }

    // 3. Pillar 3: Flory-Huggins (M = 4 & M = 8)
    {
        const uint32_t m_list[2] = {4u, 8u};
        for (int mi = 0; mi < 2; mi++) {
            uint32_t batch = 64u, mc = m_list[mi];
            bm_polymer_flory_params par = bm_polymer_flory_params_default(batch, mc);
            id<MTLBuffer> bp0 = make_shared_buf(dev, (size_t)batch * mc * 4u, 0u, 0u);
            id<MTLBuffer> bnl = make_shared_buf(dev, (size_t)batch * mc * 4u, 0u, 0u);
            id<MTLBuffer> bch = make_shared_buf(dev, (size_t)batch * mc * mc * 4u, 0u, 0u);
            id<MTLBuffer> bth = make_shared_buf(dev, (size_t)batch * 6u * 4u, 0u, 0u);
            id<MTLBuffer> bmu = make_shared_buf(dev, (size_t)batch * mc * 4u, 0u, 0u);
            id<MTLBuffer> bpa = make_shared_buf(dev, (size_t)batch * mc * 4u, 0u, 0u);
            id<MTLBuffer> bpb = make_shared_buf(dev, (size_t)batch * mc * 4u, 0u, 0u);
            id<MTLBuffer> bhs = make_shared_buf(dev, (size_t)batch * (mc - 1u) * (mc - 1u) * 4u, 0u, 0u);
            fill_flory_batch((float *)bp0.contents, (float *)bnl.contents, (float *)bch.contents, batch, mc);
            for (size_t k = 0u; k < (size_t)batch * mc * mc; k++) ((float *)bch.contents)[k] *= 1.6f;

            float *rth = (float *)malloc((size_t)batch * 6u * 4u);
            float *rmu = (float *)malloc((size_t)batch * mc * 4u);
            float *rpa = (float *)malloc((size_t)batch * mc * 4u);
            float *rpb = (float *)malloc((size_t)batch * mc * 4u);
            float *rhs = (float *)malloc((size_t)batch * (mc - 1u) * (mc - 1u) * 4u);
            CHECK(bm_cpu_polymer_flory_f32((float *)bp0.contents, (float *)bnl.contents,
                  (float *)bch.contents, rth, rmu, rpa, rpb, rhs, &par, NULL) == BM_OK);
            for (int c = 0; c < 4; c++) {
                bm_polymer_info inf = {0};
                CHECK(bm_gpu_polymer_flory_f32(ctxs[c],
                      (bm_polymer_buf){(__bridge void *)bp0, 0u}, (bm_polymer_buf){(__bridge void *)bnl, 0u},
                      (bm_polymer_buf){(__bridge void *)bch, 0u}, (bm_polymer_buf){(__bridge void *)bth, 0u},
                      (bm_polymer_buf){(__bridge void *)bmu, 0u}, (bm_polymer_buf){(__bridge void *)bpa, 0u},
                      (bm_polymer_buf){(__bridge void *)bpb, 0u}, (bm_polymer_buf){(__bridge void *)bhs, 0u},
                      &par, &inf) == BM_OK);
                CHECK(max_rel_err_f32(rth, (float *)bth.contents, (size_t)batch * 6u, 0.05) < 2e-2);
                CHECK(max_rel_err_f32(rmu, (float *)bmu.contents, (size_t)batch * mc, 1e-2) < 5e-3);
                CHECK(max_rel_err_f32(rhs, (float *)bhs.contents, (size_t)batch * (mc - 1u) * (mc - 1u), 1e-2) < 5e-3);
                CHECK(inf.gpu_items + inf.cpu_items == batch);
            }
            free(rth); free(rmu); free(rpa); free(rpb); free(rhs);
        }
    }

    // 4. Pillar 4: Rheology
    {
        const uint32_t ns = 64u, nf = 32u, nmd = 64u;
        bm_polymer_rheology_params par = bm_polymer_rheology_params_default(ns, nf, nmd);
        id<MTLBuffer> bsm = make_shared_buf(dev, (size_t)ns * 8u * 4u, 0u, 0u);
        id<MTLBuffer> bom = make_shared_buf(dev, (size_t)nf * 4u, 0u, 0u);
        id<MTLBuffer> btm = make_shared_buf(dev, (size_t)nf * 4u, 0u, 0u);
        id<MTLBuffer> bgp = make_shared_buf(dev, (size_t)ns * nf * 4u, 0u, 0u);
        id<MTLBuffer> bgpp = make_shared_buf(dev, (size_t)ns * nf * 4u, 0u, 0u);
        id<MTLBuffer> bgt = make_shared_buf(dev, (size_t)ns * nf * 4u, 0u, 0u);
        id<MTLBuffer> bet = make_shared_buf(dev, (size_t)ns * nf * 4u, 0u, 0u);
        id<MTLBuffer> bpr = make_shared_buf(dev, (size_t)ns * 4u * 4u, 0u, 0u);
        fill_rheology_batch((float *)bsm.contents, (float *)bom.contents, (float *)btm.contents, ns, nf);
        float *rgp = (float *)malloc((size_t)ns * nf * 4u);
        float *rgpp = (float *)malloc((size_t)ns * nf * 4u);
        float *rgt = (float *)malloc((size_t)ns * nf * 4u);
        float *ret = (float *)malloc((size_t)ns * nf * 4u);
        float *rpr = (float *)malloc((size_t)ns * 4u * 4u);
        CHECK(bm_cpu_polymer_rheology_f32((float *)bsm.contents, (float *)bom.contents,
              (float *)btm.contents, rgp, rgpp, rgt, ret, rpr, &par, NULL) == BM_OK);
        for (int c = 0; c < 4; c++) {
            bm_polymer_info inf = {0};
            CHECK(bm_gpu_polymer_rheology_f32(ctxs[c],
                  (bm_polymer_buf){(__bridge void *)bsm, 0u}, (bm_polymer_buf){(__bridge void *)bom, 0u},
                  (bm_polymer_buf){(__bridge void *)btm, 0u}, (bm_polymer_buf){(__bridge void *)bgp, 0u},
                  (bm_polymer_buf){(__bridge void *)bgpp, 0u}, (bm_polymer_buf){(__bridge void *)bgt, 0u},
                  (bm_polymer_buf){(__bridge void *)bet, 0u}, (bm_polymer_buf){(__bridge void *)bpr, 0u},
                  &par, &inf) == BM_OK);
            CHECK(max_rel_err_f32(rgp, (float *)bgp.contents, (size_t)ns * nf, 1e-3) < 5e-4);
            CHECK(max_rel_err_f32(rgpp, (float *)bgpp.contents, (size_t)ns * nf, 1e-3) < 5e-4);
            CHECK(max_rel_err_f32(rgt, (float *)bgt.contents, (size_t)ns * nf, 1e-3) < 5e-4);
            CHECK(max_rel_err_f32(ret, (float *)bet.contents, (size_t)ns * nf, 1e-3) < 5e-4);
            CHECK(max_rel_err_f32(rpr, (float *)bpr.contents, (size_t)ns * 4u, 1e-3) < 5e-4);
            CHECK(inf.gpu_items + inf.cpu_items == ns);
        }
        free(rgp); free(rgpp); free(rgt); free(ret); free(rpr);
    }

    // 5. Pillar 5: WLC (uniform + per-point + forward & inverse)
    {
        const uint32_t n = 1024u;
        bm_polymer_wlc_params par = bm_polymer_wlc_params_default(n, BM_POLYMER_WLC_BOUCHIAT_EWLC);
        par.k_stretch = 1200.0f; par.l_bjerrum = 0.7f; par.charge_spacing = 0.17f; par.kappa_debye = 1.0f;
        id<MTLBuffer> bqx = make_shared_buf(dev, n * 4u, 0u, 0u);
        id<MTLBuffer> bqf = make_shared_buf(dev, n * 4u, 0u, 0u);
        id<MTLBuffer> bpp = make_shared_buf(dev, n * 4u * 4u, 0u, 0u);
        id<MTLBuffer> bfo = make_shared_buf(dev, n * 4u, 0u, 0u);
        id<MTLBuffer> beo = make_shared_buf(dev, n * 4u, 0u, 0u);
        id<MTLBuffer> bco = make_shared_buf(dev, n * 4u, 0u, 0u);
        id<MTLBuffer> bwo = make_shared_buf(dev, n * 4u, 0u, 0u);
        id<MTLBuffer> blo = make_shared_buf(dev, n * 4u, 0u, 0u);
        fill_wlc_batch((float *)bqx.contents, (float *)bqf.contents, (float *)bpp.contents, n, 1);
        float *rfo = (float *)malloc(n * 4u), *reo = (float *)malloc(n * 4u);
        float *rco = (float *)malloc(n * 4u), *rwo = (float *)malloc(n * 4u), *rlo = (float *)malloc(n * 4u);
        CHECK(bm_cpu_polymer_wlc_f32((float *)bqx.contents, (float *)bqf.contents, (float *)bpp.contents,
                                     rfo, reo, rco, rwo, rlo, &par, NULL) == BM_OK);
        for (int c = 0; c < 4; c++) {
            bm_polymer_info inf = {0};
            CHECK(bm_gpu_polymer_wlc_f32(ctxs[c],
                  (bm_polymer_buf){(__bridge void *)bqx, 0u}, (bm_polymer_buf){(__bridge void *)bqf, 0u},
                  (bm_polymer_buf){(__bridge void *)bpp, 0u}, (bm_polymer_buf){(__bridge void *)bfo, 0u},
                  (bm_polymer_buf){(__bridge void *)beo, 0u}, (bm_polymer_buf){(__bridge void *)bco, 0u},
                  (bm_polymer_buf){(__bridge void *)bwo, 0u}, (bm_polymer_buf){(__bridge void *)blo, 0u},
                  &par, &inf) == BM_OK);
            CHECK(max_rel_err_f32(rfo, (float *)bfo.contents, n, 1e-4) < 5e-4);
            CHECK(max_rel_err_f32(reo, (float *)beo.contents, n, 1e-4) < 5e-4);
            CHECK(max_rel_err_f32(rco, (float *)bco.contents, n, 1e-4) < 1e-3);
            CHECK(max_rel_err_f32(rwo, (float *)bwo.contents, n, 1e-3) < 1e-3);
            CHECK(max_rel_err_f32(rlo, (float *)blo.contents, n, 1e-4) < 5e-4);
            CHECK(inf.gpu_items + inf.cpu_items == n);
        }
        free(rfo); free(reo); free(rco); free(rwo); free(rlo);
    }

    // 6. Pillar 6: Constitutive ODE
    {
        const uint32_t nt = 128u, nst = 64u;
        bm_polymer_constitutive_params par = bm_polymer_constitutive_params_default(nt, nst, 0.01f);
        id<MTLBuffer> ba0 = make_shared_buf(dev, (size_t)nt * 6u * 4u, 0u, 0u);
        id<MTLBuffer> bfl = make_shared_buf(dev, (size_t)nt * 12u * 4u, 0u, 0u);
        id<MTLBuffer> bmt = make_shared_buf(dev, (size_t)nt * 8u * 4u, 0u, 0u);
        id<MTLBuffer> baf = make_shared_buf(dev, (size_t)nt * 6u * 4u, 0u, 0u);
        id<MTLBuffer> bst = make_shared_buf(dev, (size_t)nt * 6u * 4u, 0u, 0u);
        id<MTLBuffer> bob = make_shared_buf(dev, (size_t)nt * 6u * 4u, 0u, 0u);
        fill_constitutive_batch((float *)ba0.contents, (float *)bfl.contents, (float *)bmt.contents, nt);
        float *raf = (float *)malloc((size_t)nt * 6u * 4u);
        float *rst = (float *)malloc((size_t)nt * 6u * 4u);
        float *rob = (float *)malloc((size_t)nt * 6u * 4u);
        CHECK(bm_cpu_polymer_constitutive_f32((float *)ba0.contents, (float *)bfl.contents,
              (float *)bmt.contents, raf, rst, rob, NULL, &par, NULL) == BM_OK);
        for (int c = 0; c < 4; c++) {
            bm_polymer_info inf = {0};
            CHECK(bm_gpu_polymer_constitutive_f32(ctxs[c],
                  (bm_polymer_buf){(__bridge void *)ba0, 0u}, (bm_polymer_buf){(__bridge void *)bfl, 0u},
                  (bm_polymer_buf){(__bridge void *)bmt, 0u}, (bm_polymer_buf){(__bridge void *)baf, 0u},
                  (bm_polymer_buf){(__bridge void *)bst, 0u}, (bm_polymer_buf){(__bridge void *)bob, 0u},
                  (bm_polymer_buf){NULL, 0u}, &par, &inf) == BM_OK);
            CHECK(max_rel_err_f32(raf, (float *)baf.contents, (size_t)nt * 6u, 1e-3) < 1e-3);
            CHECK(max_rel_err_f32(rst, (float *)bst.contents, (size_t)nt * 6u, 1e-3) < 1e-3);
            CHECK(max_rel_err_f32(rob, (float *)bob.contents, (size_t)nt * 6u, 1e-3) < 1e-3);
            CHECK(inf.gpu_items + inf.cpu_items == nt);
        }
        free(raf); free(rst); free(rob);
    }

    bm_gpu_polymer_free(ctx_cpu);
    bm_gpu_polymer_free(ctx_gpu);
    bm_gpu_polymer_free(ctx_het);
    bm_gpu_polymer_free(ctx_auto);
}

static void test_hw_range_and_private_matrix(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_polymer *ctx_cpu = NULL, *ctx_gpu = NULL, *ctx_het = NULL, *ctx_auto = NULL;
    CHECK(bm_gpu_polymer_create((__bridge void *)dev, (__bridge void *)q, BM_POLYMER_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_polymer_create((__bridge void *)dev, (__bridge void *)q, BM_POLYMER_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_polymer_create((__bridge void *)dev, (__bridge void *)q, BM_POLYMER_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_polymer_create((__bridge void *)dev, (__bridge void *)q, BM_POLYMER_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK);
    bm_polymer_buf nilb = {NULL, 0u};

    // 1. Strict check_range BEFORE BM_POLYMER_CPU dispatch (undersized / unaligned / overlap)
    {
        bm_polymer_wlc_params pw = bm_polymer_wlc_params_default(16u, BM_POLYMER_WLC_MARKO_SIGGIA);
        id<MTLBuffer> bi = make_shared_buf(dev, 16u * 4u, 0u, 0u);
        id<MTLBuffer> bo = make_shared_buf(dev, 16u * 4u, 0u, 0u);
        id<MTLBuffer> bsm = make_shared_buf(dev, 8u, 0u, 0u);
        fill_wlc_batch((float *)bi.contents, NULL, NULL, 16u, 0);
        CHECK(bm_gpu_polymer_wlc_f32(ctx_cpu, (bm_polymer_buf){(__bridge void *)bi, 0u}, nilb, nilb,
              (bm_polymer_buf){(__bridge void *)bsm, 0u}, nilb, nilb, nilb, nilb, &pw, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_polymer_wlc_f32(ctx_cpu, (bm_polymer_buf){(__bridge void *)bi, 0u}, nilb, nilb,
              (bm_polymer_buf){(__bridge void *)bo, 2u}, nilb, nilb, nilb, nilb, &pw, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_polymer_wlc_f32(ctx_cpu, (bm_polymer_buf){(__bridge void *)bi, 0u}, nilb, nilb,
              (bm_polymer_buf){(__bridge void *)bi, 0u}, nilb, nilb, nilb, nilb, &pw, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_polymer_wlc_f32(ctx_cpu, (bm_polymer_buf){(__bridge void *)bi, 0u}, nilb, nilb,
              (bm_polymer_buf){(__bridge void *)bo, 0u}, nilb, nilb, nilb, nilb, &pw, NULL) == BM_OK);
    }

    // 2. 4-mode MTLStorageModePrivate matrix + NONFINITE > RANGE + single-thread NaN zero-deadlock across all 6 pillars
    {
        // Pillar 1: Bead-Spring
        float pi[8 * 16 * 3], vi[8 * 16 * 3];
        fill_beadspring_chains(pi, vi, 8u, 16u, 0.96f, 0.0f, 0.2f);
        id<MTLBuffer> ppi = copy_to_private(dev, q, pi, sizeof pi);
        id<MTLBuffer> pvi = copy_to_private(dev, q, vi, sizeof vi);
        id<MTLBuffer> ppo = [dev newBufferWithLength:sizeof pi options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pvo = [dev newBufferWithLength:sizeof vi options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pob = [dev newBufferWithLength:8u * 8u * 4u options:MTLResourceStorageModePrivate];
        bm_polymer_beadspring_params pr = bm_polymer_beadspring_params_default(8u, 16u, 4u, 0.005f);
        bm_polymer_buf b1 = {(__bridge void *)ppi, 0u}, b2 = {(__bridge void *)pvi, 0u};
        bm_polymer_buf b3 = {(__bridge void *)ppo, 0u}, b4 = {(__bridge void *)pvo, 0u}, b5 = {(__bridge void *)pob, 0u};
        CHECK(bm_gpu_polymer_beadspring_f32(ctx_gpu,  b1, b2, b3, b4, b5, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_polymer_beadspring_f32(ctx_auto, b1, b2, b3, b4, b5, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_polymer_beadspring_f32(ctx_cpu,  b1, b2, b3, b4, b5, nilb, &pr, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_polymer_beadspring_f32(ctx_het,  b1, b2, b3, b4, b5, nilb, &pr, NULL) == BM_ERR_ARG);
        pi[3] = pi[0] + 5.0f;
        vi[8 * 16 * 3 - 1] = NAN;
        id<MTLBuffer> ppi_nf = copy_to_private(dev, q, pi, sizeof pi);
        id<MTLBuffer> pvi_nf = copy_to_private(dev, q, vi, sizeof vi);
        CHECK(bm_gpu_polymer_beadspring_f32(ctx_gpu, (bm_polymer_buf){(__bridge void *)ppi_nf, 0u},
              (bm_polymer_buf){(__bridge void *)pvi_nf, 0u}, b3, b4, b5, nilb, &pr, NULL) == BM_ERR_NONFINITE);
        vi[8 * 16 * 3 - 1] = 0.0f;
        id<MTLBuffer> pvi_ok = copy_to_private(dev, q, vi, sizeof vi);
        CHECK(bm_gpu_polymer_beadspring_f32(ctx_gpu, (bm_polymer_buf){(__bridge void *)ppi_nf, 0u},
              (bm_polymer_buf){(__bridge void *)pvi_ok, 0u}, b3, b4, b5, nilb, &pr, NULL) == BM_ERR_RANGE);
    }
    {
        // Pillar 2: SCFT
        float wa[256], wb[256];
        fill_scft_fields(wa, wb, 16u, 16u, 1u, 0.4f);
        id<MTLBuffer> pwa = copy_to_private(dev, q, wa, sizeof wa);
        id<MTLBuffer> pwb = copy_to_private(dev, q, wb, sizeof wb);
        id<MTLBuffer> pwoa = [dev newBufferWithLength:sizeof wa options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pwob = [dev newBufferWithLength:sizeof wb options:MTLResourceStorageModePrivate];
        id<MTLBuffer> ppa = [dev newBufferWithLength:sizeof wa options:MTLResourceStorageModePrivate];
        id<MTLBuffer> ppb = [dev newBufferWithLength:sizeof wb options:MTLResourceStorageModePrivate];
        bm_polymer_scft_params pr = bm_polymer_scft_params_default(16u, 16u, 16u, 4u, 0.5f, 14.0f);
        bm_polymer_buf b1 = {(__bridge void *)pwa, 0u}, b2 = {(__bridge void *)pwb, 0u};
        bm_polymer_buf b3 = {(__bridge void *)pwoa, 0u}, b4 = {(__bridge void *)pwob, 0u};
        bm_polymer_buf b5 = {(__bridge void *)ppa, 0u}, b6 = {(__bridge void *)ppb, 0u};
        CHECK(bm_gpu_polymer_scft_f32(ctx_gpu,  b1, b2, b3, b4, b5, b6, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_polymer_scft_f32(ctx_auto, b1, b2, b3, b4, b5, b6, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_polymer_scft_f32(ctx_cpu,  b1, b2, b3, b4, b5, b6, nilb, &pr, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_polymer_scft_f32(ctx_het,  b1, b2, b3, b4, b5, b6, nilb, &pr, NULL) == BM_ERR_ARG);
        wa[255] = NAN;
        id<MTLBuffer> pwa_nan = copy_to_private(dev, q, wa, sizeof wa);
        CHECK(bm_gpu_polymer_scft_f32(ctx_gpu, (bm_polymer_buf){(__bridge void *)pwa_nan, 0u},
              b2, b3, b4, b5, b6, nilb, &pr, NULL) == BM_ERR_NONFINITE);
    }
    {
        // Pillar 3: Flory-Huggins
        float q0[8 * 4], nl[8 * 4], ch[8 * 16];
        fill_flory_batch(q0, nl, ch, 8u, 4u);
        id<MTLBuffer> pq0 = copy_to_private(dev, q, q0, sizeof q0);
        id<MTLBuffer> pnl = copy_to_private(dev, q, nl, sizeof nl);
        id<MTLBuffer> pch = copy_to_private(dev, q, ch, sizeof ch);
        id<MTLBuffer> pth = [dev newBufferWithLength:8u * 6u * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pmu = [dev newBufferWithLength:sizeof q0 options:MTLResourceStorageModePrivate];
        bm_polymer_flory_params pr = bm_polymer_flory_params_default(8u, 4u);
        bm_polymer_buf b1 = {(__bridge void *)pq0, 0u}, b2 = {(__bridge void *)pnl, 0u};
        bm_polymer_buf b3 = {(__bridge void *)pch, 0u}, b4 = {(__bridge void *)pth, 0u}, b5 = {(__bridge void *)pmu, 0u};
        CHECK(bm_gpu_polymer_flory_f32(ctx_gpu,  b1, b2, b3, b4, b5, nilb, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_polymer_flory_f32(ctx_auto, b1, b2, b3, b4, b5, nilb, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_polymer_flory_f32(ctx_cpu,  b1, b2, b3, b4, b5, nilb, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_polymer_flory_f32(ctx_het,  b1, b2, b3, b4, b5, nilb, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        nl[0] = FLT_MIN * 0.5f;
        ch[8 * 16 - 1] = NAN;
        id<MTLBuffer> pnl_rg = copy_to_private(dev, q, nl, sizeof nl);
        id<MTLBuffer> pch_nf = copy_to_private(dev, q, ch, sizeof ch);
        CHECK(bm_gpu_polymer_flory_f32(ctx_gpu, b1, (bm_polymer_buf){(__bridge void *)pnl_rg, 0u},
              (bm_polymer_buf){(__bridge void *)pch_nf, 0u}, b4, b5, nilb, nilb, nilb, &pr, NULL) == BM_ERR_NONFINITE);
        CHECK(bm_gpu_polymer_flory_f32(ctx_gpu, b1, (bm_polymer_buf){(__bridge void *)pnl_rg, 0u},
              b3, b4, b5, nilb, nilb, nilb, &pr, NULL) == BM_ERR_RANGE);
    }
    {
        // Pillar 4: Rheology
        float sm[8 * 8], om[16], tm[16];
        fill_rheology_batch(sm, om, tm, 8u, 16u);
        id<MTLBuffer> psm = copy_to_private(dev, q, sm, sizeof sm);
        id<MTLBuffer> pom = copy_to_private(dev, q, om, sizeof om);
        id<MTLBuffer> ptm = copy_to_private(dev, q, tm, sizeof tm);
        id<MTLBuffer> pgp = [dev newBufferWithLength:8u * 16u * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pgpp = [dev newBufferWithLength:8u * 16u * 4u options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pgt = [dev newBufferWithLength:8u * 16u * 4u options:MTLResourceStorageModePrivate];
        bm_polymer_rheology_params pr = bm_polymer_rheology_params_default(8u, 16u, 32u);
        bm_polymer_buf b1 = {(__bridge void *)psm, 0u}, b2 = {(__bridge void *)pom, 0u};
        bm_polymer_buf b3 = {(__bridge void *)ptm, 0u}, b4 = {(__bridge void *)pgp, 0u};
        bm_polymer_buf b5 = {(__bridge void *)pgpp, 0u}, b6 = {(__bridge void *)pgt, 0u};
        CHECK(bm_gpu_polymer_rheology_f32(ctx_gpu,  b1, b2, b3, b4, b5, b6, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_polymer_rheology_f32(ctx_auto, b1, b2, b3, b4, b5, b6, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_polymer_rheology_f32(ctx_cpu,  b1, b2, b3, b4, b5, b6, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_polymer_rheology_f32(ctx_het,  b1, b2, b3, b4, b5, b6, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        sm[7 * 8 + 1] = NAN;
        id<MTLBuffer> psm_nan = copy_to_private(dev, q, sm, sizeof sm);
        CHECK(bm_gpu_polymer_rheology_f32(ctx_gpu, (bm_polymer_buf){(__bridge void *)psm_nan, 0u},
              b2, b3, b4, b5, b6, nilb, nilb, &pr, NULL) == BM_ERR_NONFINITE);
    }
    {
        // Pillar 5: WLC
        float qx[16];
        fill_wlc_batch(qx, NULL, NULL, 16u, 0);
        id<MTLBuffer> pqx = copy_to_private(dev, q, qx, sizeof qx);
        id<MTLBuffer> pfo = [dev newBufferWithLength:sizeof qx options:MTLResourceStorageModePrivate];
        bm_polymer_wlc_params pr = bm_polymer_wlc_params_default(16u, BM_POLYMER_WLC_MARKO_SIGGIA);
        pr.k_stretch = 0.0f;
        bm_polymer_buf b1 = {(__bridge void *)pqx, 0u}, b2 = {(__bridge void *)pfo, 0u};
        CHECK(bm_gpu_polymer_wlc_f32(ctx_gpu,  b1, nilb, nilb, b2, nilb, nilb, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_polymer_wlc_f32(ctx_auto, b1, nilb, nilb, b2, nilb, nilb, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_polymer_wlc_f32(ctx_cpu,  b1, nilb, nilb, b2, nilb, nilb, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_polymer_wlc_f32(ctx_het,  b1, nilb, nilb, b2, nilb, nilb, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        qx[0] = 1.0f; qx[15] = NAN;
        id<MTLBuffer> pqx_nf = copy_to_private(dev, q, qx, sizeof qx);
        CHECK(bm_gpu_polymer_wlc_f32(ctx_gpu, (bm_polymer_buf){(__bridge void *)pqx_nf, 0u},
              nilb, nilb, b2, nilb, nilb, nilb, nilb, &pr, NULL) == BM_ERR_NONFINITE);
        qx[15] = 0.5f;
        id<MTLBuffer> pqx_rg = copy_to_private(dev, q, qx, sizeof qx);
        CHECK(bm_gpu_polymer_wlc_f32(ctx_gpu, (bm_polymer_buf){(__bridge void *)pqx_rg, 0u},
              nilb, nilb, b2, nilb, nilb, nilb, nilb, &pr, NULL) == BM_ERR_RANGE);
    }
    {
        // Pillar 6: Constitutive
        float a0[8 * 6], fl[8 * 12], mt[8 * 8];
        fill_constitutive_batch(a0, fl, mt, 8u);
        id<MTLBuffer> pa0 = copy_to_private(dev, q, a0, sizeof a0);
        id<MTLBuffer> pfl = copy_to_private(dev, q, fl, sizeof fl);
        id<MTLBuffer> pmt = copy_to_private(dev, q, mt, sizeof mt);
        id<MTLBuffer> paf = [dev newBufferWithLength:sizeof a0 options:MTLResourceStorageModePrivate];
        id<MTLBuffer> pst = [dev newBufferWithLength:sizeof a0 options:MTLResourceStorageModePrivate];
        bm_polymer_constitutive_params pr = bm_polymer_constitutive_params_default(8u, 16u, 0.01f);
        bm_polymer_buf b1 = {(__bridge void *)pa0, 0u}, b2 = {(__bridge void *)pfl, 0u};
        bm_polymer_buf b3 = {(__bridge void *)pmt, 0u}, b4 = {(__bridge void *)paf, 0u}, b5 = {(__bridge void *)pst, 0u};
        CHECK(bm_gpu_polymer_constitutive_f32(ctx_gpu,  b1, b2, b3, b4, b5, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_polymer_constitutive_f32(ctx_auto, b1, b2, b3, b4, b5, nilb, nilb, &pr, NULL) == BM_OK);
        CHECK(bm_gpu_polymer_constitutive_f32(ctx_cpu,  b1, b2, b3, b4, b5, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_polymer_constitutive_f32(ctx_het,  b1, b2, b3, b4, b5, nilb, nilb, &pr, NULL) == BM_ERR_ARG);
        mt[7 * 8 + 1] = NAN;
        id<MTLBuffer> pmt_nan = copy_to_private(dev, q, mt, sizeof mt);
        CHECK(bm_gpu_polymer_constitutive_f32(ctx_gpu, b1, b2, (bm_polymer_buf){(__bridge void *)pmt_nan, 0u},
              b4, b5, nilb, nilb, &pr, NULL) == BM_ERR_NONFINITE);
    }

    bm_gpu_polymer_free(ctx_cpu);
    bm_gpu_polymer_free(ctx_gpu);
    bm_gpu_polymer_free(ctx_het);
    bm_gpu_polymer_free(ctx_auto);
}

static void test_hw_single_cb_compose_and_concurrency(id<MTLDevice> dev,
                                                      id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_polymer *ctx = NULL;
    CHECK(bm_gpu_polymer_create((__bridge void *)dev, (__bridge void *)q, BM_POLYMER_GPU, &ctx, msg, sizeof msg) == BM_OK);

    const size_t off4 = 4u, post = 64u, sbytes = BM_POLYMER_SUMMARY_WORDS * sizeof(uint32_t);
    bm_polymer_buf nilb = {NULL, 0u};

    // 1. Bead-Spring
    bm_polymer_beadspring_params pb = bm_polymer_beadspring_params_default(8u, 16u, 4u, 0.005f);
    size_t b_pv = 8u * 16u * 3u * 4u, b_ob = 8u * 8u * 4u, b_st = 8u * 6u * 4u;
    id<MTLBuffer> bs_pi = make_shared_buf(dev, b_pv, off4, post);
    id<MTLBuffer> bs_vi = make_shared_buf(dev, b_pv, off4, post);
    id<MTLBuffer> bs_po = make_shared_buf(dev, b_pv, off4, post);
    id<MTLBuffer> bs_vo = make_shared_buf(dev, b_pv, off4, post);
    id<MTLBuffer> bs_ob = make_shared_buf(dev, b_ob, off4, post);
    id<MTLBuffer> bs_st = make_shared_buf(dev, b_st, off4, post);
    id<MTLBuffer> bs_s  = make_shared_buf(dev, sbytes, off4, post);
    fill_beadspring_chains((float *)((uint8_t *)bs_pi.contents + off4),
                           (float *)((uint8_t *)bs_vi.contents + off4), 8u, 16u, 0.96f, 0.0f, 0.2f);

    // 2. SCFT
    bm_polymer_scft_params ps = bm_polymer_scft_params_default(16u, 16u, 16u, 4u, 0.5f, 14.0f);
    size_t s_nv = 256u * 4u;
    id<MTLBuffer> sc_wa = make_shared_buf(dev, s_nv, off4, post);
    id<MTLBuffer> sc_wb = make_shared_buf(dev, s_nv, off4, post);
    id<MTLBuffer> sc_woa = make_shared_buf(dev, s_nv, off4, post);
    id<MTLBuffer> sc_wob = make_shared_buf(dev, s_nv, off4, post);
    id<MTLBuffer> sc_pa = make_shared_buf(dev, s_nv, off4, post);
    id<MTLBuffer> sc_pb = make_shared_buf(dev, s_nv, off4, post);
    id<MTLBuffer> sc_mt = make_shared_buf(dev, 8u * 4u, off4, post);
    id<MTLBuffer> sc_s  = make_shared_buf(dev, sbytes, off4, post);
    fill_scft_fields((float *)((uint8_t *)sc_wa.contents + off4),
                     (float *)((uint8_t *)sc_wb.contents + off4), 16u, 16u, 1u, 0.4f);

    // 3. Flory
    bm_polymer_flory_params pf = bm_polymer_flory_params_default(16u, 4u);
    id<MTLBuffer> fl_q0 = make_shared_buf(dev, 64u * 4u, off4, post);
    id<MTLBuffer> fl_nl = make_shared_buf(dev, 64u * 4u, off4, post);
    id<MTLBuffer> fl_ch = make_shared_buf(dev, 256u * 4u, off4, post);
    id<MTLBuffer> fl_th = make_shared_buf(dev, 96u * 4u, off4, post);
    id<MTLBuffer> fl_mu = make_shared_buf(dev, 64u * 4u, off4, post);
    id<MTLBuffer> fl_pa = make_shared_buf(dev, 64u * 4u, off4, post);
    id<MTLBuffer> fl_pb = make_shared_buf(dev, 64u * 4u, off4, post);
    id<MTLBuffer> fl_s  = make_shared_buf(dev, sbytes, off4, post);
    fill_flory_batch((float *)((uint8_t *)fl_q0.contents + off4),
                     (float *)((uint8_t *)fl_nl.contents + off4),
                     (float *)((uint8_t *)fl_ch.contents + off4), 16u, 4u);

    // 4. Rheology
    bm_polymer_rheology_params pr = bm_polymer_rheology_params_default(16u, 16u, 32u);
    id<MTLBuffer> rh_m = make_shared_buf(dev, 128u * 4u, off4, post);
    id<MTLBuffer> rh_o = make_shared_buf(dev, 16u * 4u, off4, post);
    id<MTLBuffer> rh_t = make_shared_buf(dev, 16u * 4u, off4, post);
    id<MTLBuffer> rh_gp = make_shared_buf(dev, 256u * 4u, off4, post);
    id<MTLBuffer> rh_gpp = make_shared_buf(dev, 256u * 4u, off4, post);
    id<MTLBuffer> rh_gt = make_shared_buf(dev, 256u * 4u, off4, post);
    id<MTLBuffer> rh_et = make_shared_buf(dev, 256u * 4u, off4, post);
    id<MTLBuffer> rh_pr = make_shared_buf(dev, 64u * 4u, off4, post);
    id<MTLBuffer> rh_s  = make_shared_buf(dev, sbytes, off4, post);
    fill_rheology_batch((float *)((uint8_t *)rh_m.contents + off4),
                        (float *)((uint8_t *)rh_o.contents + off4),
                        (float *)((uint8_t *)rh_t.contents + off4), 16u, 16u);

    // 5. WLC
    bm_polymer_wlc_params pw = bm_polymer_wlc_params_default(64u, BM_POLYMER_WLC_BOUCHIAT_EWLC);
    pw.k_stretch = 1200.0f;
    id<MTLBuffer> wl_x = make_shared_buf(dev, 64u * 4u, off4, post);
    id<MTLBuffer> wl_f = make_shared_buf(dev, 64u * 4u, off4, post);
    id<MTLBuffer> wl_fo = make_shared_buf(dev, 64u * 4u, off4, post);
    id<MTLBuffer> wl_eo = make_shared_buf(dev, 64u * 4u, off4, post);
    id<MTLBuffer> wl_s  = make_shared_buf(dev, sbytes, off4, post);
    fill_wlc_batch((float *)((uint8_t *)wl_x.contents + off4),
                   (float *)((uint8_t *)wl_f.contents + off4), NULL, 64u, 1);

    // 6. Constitutive
    bm_polymer_constitutive_params pc = bm_polymer_constitutive_params_default(16u, 16u, 0.01f);
    id<MTLBuffer> co_a0 = make_shared_buf(dev, 96u * 4u, off4, post);
    id<MTLBuffer> co_fl = make_shared_buf(dev, 192u * 4u, off4, post);
    id<MTLBuffer> co_mt = make_shared_buf(dev, 128u * 4u, off4, post);
    id<MTLBuffer> co_af = make_shared_buf(dev, 96u * 4u, off4, post);
    id<MTLBuffer> co_st = make_shared_buf(dev, 96u * 4u, off4, post);
    id<MTLBuffer> co_ob = make_shared_buf(dev, 96u * 4u, off4, post);
    id<MTLBuffer> co_s  = make_shared_buf(dev, sbytes, off4, post);
    fill_constitutive_batch((float *)((uint8_t *)co_a0.contents + off4),
                            (float *)((uint8_t *)co_fl.contents + off4),
                            (float *)((uint8_t *)co_mt.contents + off4), 16u);

    id<MTLCommandBuffer> cb = [q commandBuffer];
    void *cb_p = (__bridge void *)cb;

    // Pre-encoder atomicity check: bad params MUST fail before opening an encoder
    bm_polymer_wlc_params bad_pw = pw; bad_pw.flags = 1u;
    CHECK(bm_gpu_polymer_wlc_f32_encode(ctx, cb_p,
          (bm_polymer_buf){(__bridge void *)wl_x, off4}, (bm_polymer_buf){(__bridge void *)wl_f, off4}, nilb,
          (bm_polymer_buf){(__bridge void *)wl_fo, off4}, (bm_polymer_buf){(__bridge void *)wl_eo, off4},
          nilb, nilb, nilb, (bm_polymer_buf){(__bridge void *)wl_s, off4}, &bad_pw) == BM_ERR_ARG);

    // Encode all 6 valid pillars into ONE single MTLCommandBuffer
    CHECK(bm_gpu_polymer_beadspring_f32_encode(ctx, cb_p,
          (bm_polymer_buf){(__bridge void *)bs_pi, off4}, (bm_polymer_buf){(__bridge void *)bs_vi, off4},
          (bm_polymer_buf){(__bridge void *)bs_po, off4}, (bm_polymer_buf){(__bridge void *)bs_vo, off4},
          (bm_polymer_buf){(__bridge void *)bs_ob, off4}, (bm_polymer_buf){(__bridge void *)bs_st, off4},
          (bm_polymer_buf){(__bridge void *)bs_s, off4}, &pb) == BM_OK);
    CHECK(bm_gpu_polymer_scft_f32_encode(ctx, cb_p,
          (bm_polymer_buf){(__bridge void *)sc_wa, off4}, (bm_polymer_buf){(__bridge void *)sc_wb, off4},
          (bm_polymer_buf){(__bridge void *)sc_woa, off4}, (bm_polymer_buf){(__bridge void *)sc_wob, off4},
          (bm_polymer_buf){(__bridge void *)sc_pa, off4}, (bm_polymer_buf){(__bridge void *)sc_pb, off4},
          (bm_polymer_buf){(__bridge void *)sc_mt, off4}, (bm_polymer_buf){(__bridge void *)sc_s, off4},
          &ps) == BM_OK);
    CHECK(bm_gpu_polymer_flory_f32_encode(ctx, cb_p,
          (bm_polymer_buf){(__bridge void *)fl_q0, off4}, (bm_polymer_buf){(__bridge void *)fl_nl, off4},
          (bm_polymer_buf){(__bridge void *)fl_ch, off4}, (bm_polymer_buf){(__bridge void *)fl_th, off4},
          (bm_polymer_buf){(__bridge void *)fl_mu, off4}, (bm_polymer_buf){(__bridge void *)fl_pa, off4},
          (bm_polymer_buf){(__bridge void *)fl_pb, off4}, nilb, (bm_polymer_buf){(__bridge void *)fl_s, off4},
          &pf) == BM_OK);
    CHECK(bm_gpu_polymer_rheology_f32_encode(ctx, cb_p,
          (bm_polymer_buf){(__bridge void *)rh_m, off4}, (bm_polymer_buf){(__bridge void *)rh_o, off4},
          (bm_polymer_buf){(__bridge void *)rh_t, off4}, (bm_polymer_buf){(__bridge void *)rh_gp, off4},
          (bm_polymer_buf){(__bridge void *)rh_gpp, off4}, (bm_polymer_buf){(__bridge void *)rh_gt, off4},
          (bm_polymer_buf){(__bridge void *)rh_et, off4}, (bm_polymer_buf){(__bridge void *)rh_pr, off4},
          (bm_polymer_buf){(__bridge void *)rh_s, off4}, &pr) == BM_OK);
    CHECK(bm_gpu_polymer_wlc_f32_encode(ctx, cb_p,
          (bm_polymer_buf){(__bridge void *)wl_x, off4}, (bm_polymer_buf){(__bridge void *)wl_f, off4}, nilb,
          (bm_polymer_buf){(__bridge void *)wl_fo, off4}, (bm_polymer_buf){(__bridge void *)wl_eo, off4},
          nilb, nilb, nilb, (bm_polymer_buf){(__bridge void *)wl_s, off4}, &pw) == BM_OK);
    CHECK(bm_gpu_polymer_constitutive_f32_encode(ctx, cb_p,
          (bm_polymer_buf){(__bridge void *)co_a0, off4}, (bm_polymer_buf){(__bridge void *)co_fl, off4},
          (bm_polymer_buf){(__bridge void *)co_mt, off4}, (bm_polymer_buf){(__bridge void *)co_af, off4},
          (bm_polymer_buf){(__bridge void *)co_st, off4}, (bm_polymer_buf){(__bridge void *)co_ob, off4},
          nilb, (bm_polymer_buf){(__bridge void *)co_s, off4}, &pc) == BM_OK);

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    id<MTLBuffer> sums[6] = {bs_s, sc_s, fl_s, rh_s, wl_s, co_s};
    for (int i = 0; i < 6; i++) {
        CHECK(check_guard_canaries(sums[i], off4, sbytes, post));
        const uint32_t *w = (const uint32_t *)((const uint8_t *)sums[i].contents + off4);
        CHECK(w[3] == 0u && w[11] == 0u);
    }
    CHECK(check_guard_canaries(bs_po, off4, b_pv, post));
    CHECK(check_guard_canaries(bs_ob, off4, b_ob, post));
    CHECK(check_guard_canaries(bs_st, off4, b_st, post));
    CHECK(check_guard_canaries(sc_pa, off4, s_nv, post));
    CHECK(check_guard_canaries(sc_mt, off4, 8u * 4u, post));
    CHECK(check_guard_canaries(fl_th, off4, 96u * 4u, post));
    CHECK(check_guard_canaries(rh_gp, off4, 256u * 4u, post));
    CHECK(check_guard_canaries(wl_fo, off4, 64u * 4u, post));
    CHECK(check_guard_canaries(co_st, off4, 96u * 4u, post));

    // 8 concurrent in-flight CBs exercising scratch-pool MTLSharedEvent recycling
    id<MTLCommandBuffer> cbs[8];
    id<MTLBuffer> out_pa[8];
    for (int i = 0; i < 8; i++) {
        out_pa[i] = make_shared_buf(dev, s_nv, 0u, 0u);
        id<MTLBuffer> tmp_woa = make_shared_buf(dev, s_nv, 0u, 0u);
        id<MTLBuffer> tmp_wob = make_shared_buf(dev, s_nv, 0u, 0u);
        id<MTLBuffer> tmp_pb  = make_shared_buf(dev, s_nv, 0u, 0u);
        cbs[i] = [q commandBuffer];
        CHECK(bm_gpu_polymer_scft_f32_encode(ctx, (__bridge void *)cbs[i],
              (bm_polymer_buf){(__bridge void *)sc_wa, off4}, (bm_polymer_buf){(__bridge void *)sc_wb, off4},
              (bm_polymer_buf){(__bridge void *)tmp_woa, 0u}, (bm_polymer_buf){(__bridge void *)tmp_wob, 0u},
              (bm_polymer_buf){(__bridge void *)out_pa[i], 0u}, (bm_polymer_buf){(__bridge void *)tmp_pb, 0u},
              nilb, nilb, &ps) == BM_OK);
        [cbs[i] commit];
    }
    for (int i = 0; i < 8; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
        CHECK(max_rel_err_f32((float *)((uint8_t *)sc_pa.contents + off4),
                              (float *)out_pa[i].contents, 256u, 1e-4) < 2e-5);
    }

    bm_gpu_polymer_free(ctx);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_polymer *ctx = NULL;
    CHECK(bm_gpu_polymer_create((__bridge void *)dev, (__bridge void *)q, BM_POLYMER_HETERO, &ctx, msg, sizeof msg) == BM_OK);
    bm_polymer_buf nilb = {NULL, 0u};

    CHECK(bm_gpu_polymer_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_polymer_set_split(ctx, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_polymer_set_split(ctx, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_polymer_set_split(ctx, 1.0f) == BM_ERR_RANGE);

    // 1. Extreme 0.01 / 0.50 / 0.99 splits + 66-call steady info == NULL recalibration
    const float splits[3] = {0.01f, 0.50f, 0.99f};
    {
        const uint32_t n = 2048u;
        bm_polymer_wlc_params pw = bm_polymer_wlc_params_default(n, BM_POLYMER_WLC_BOUCHIAT_EWLC);
        pw.k_stretch = 1200.0f;
        id<MTLBuffer> bi = make_shared_buf(dev, n * 4u, 0u, 0u);
        id<MTLBuffer> bo = make_shared_buf(dev, n * 4u, 0u, 0u);
        fill_wlc_batch((float *)bi.contents, NULL, NULL, n, 1);
        float *ref = (float *)malloc(n * 4u);
        CHECK(bm_cpu_polymer_wlc_f32((float *)bi.contents, NULL, NULL, ref, NULL, NULL, NULL, NULL, &pw, NULL) == BM_OK);
        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_polymer_set_split(ctx, splits[si]) == BM_OK);
            bm_polymer_info inf = {0};
            CHECK(bm_gpu_polymer_wlc_f32(ctx, (bm_polymer_buf){(__bridge void *)bi, 0u}, nilb, nilb,
                  (bm_polymer_buf){(__bridge void *)bo, 0u}, nilb, nilb, nilb, nilb, &pw, &inf) == BM_OK);
            CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u && inf.gpu_items + inf.cpu_items == n);
            CHECK(max_rel_err_f32(ref, (float *)bo.contents, n, 1e-4) < 5e-4);
        }
        CHECK(bm_gpu_polymer_set_split(ctx, 0.0f) == BM_OK);
        for (int it = 0; it < 66; it++) {
            CHECK(bm_gpu_polymer_wlc_f32(ctx, (bm_polymer_buf){(__bridge void *)bi, 0u}, nilb, nilb,
                  (bm_polymer_buf){(__bridge void *)bo, 0u}, nilb, nilb, nilb, nilb, &pw, NULL) == BM_OK);
        }
        CHECK(max_rel_err_f32(ref, (float *)bo.contents, n, 1e-4) < 5e-4);
        free(ref);
    }

    // 2. Unaligned off = 4u small prime batch + B = 1 fallback
    {
        const uint32_t nt = 7u;
        bm_polymer_constitutive_params pc = bm_polymer_constitutive_params_default(nt, 16u, 0.01f);
        id<MTLBuffer> ba0 = make_shared_buf(dev, nt * 6u * 4u, 4u, 64u);
        id<MTLBuffer> bfl = make_shared_buf(dev, nt * 12u * 4u, 4u, 64u);
        id<MTLBuffer> bmt = make_shared_buf(dev, nt * 8u * 4u, 4u, 64u);
        id<MTLBuffer> baf = make_shared_buf(dev, nt * 6u * 4u, 4u, 64u);
        id<MTLBuffer> bst = make_shared_buf(dev, nt * 6u * 4u, 4u, 64u);
        fill_constitutive_batch((float *)((uint8_t *)ba0.contents + 4u),
                                (float *)((uint8_t *)bfl.contents + 4u),
                                (float *)((uint8_t *)bmt.contents + 4u), nt);
        CHECK(bm_gpu_polymer_set_split(ctx, 0.5f) == BM_OK);
        bm_polymer_info inf = {0};
        CHECK(bm_gpu_polymer_constitutive_f32(ctx,
              (bm_polymer_buf){(__bridge void *)ba0, 4u}, (bm_polymer_buf){(__bridge void *)bfl, 4u},
              (bm_polymer_buf){(__bridge void *)bmt, 4u}, (bm_polymer_buf){(__bridge void *)baf, 4u},
              (bm_polymer_buf){(__bridge void *)bst, 4u}, nilb, nilb, &pc, &inf) == BM_OK);
        CHECK(inf.gpu_items == nt && inf.cpu_items == 0u);
        CHECK(check_guard_canaries(baf, 4u, nt * 6u * 4u, 64u));
        CHECK(check_guard_canaries(bst, 4u, nt * 6u * 4u, 64u));

        // B = 1 fallback
        bm_polymer_flory_params pf1 = bm_polymer_flory_params_default(1u, 4u);
        id<MTLBuffer> f0 = make_shared_buf(dev, 4u * 4u, 0u, 0u);
        id<MTLBuffer> fn = make_shared_buf(dev, 4u * 4u, 0u, 0u);
        id<MTLBuffer> fc = make_shared_buf(dev, 16u * 4u, 0u, 0u);
        id<MTLBuffer> ft = make_shared_buf(dev, 6u * 4u, 0u, 0u);
        id<MTLBuffer> fm = make_shared_buf(dev, 4u * 4u, 0u, 0u);
        fill_flory_batch((float *)f0.contents, (float *)fn.contents, (float *)fc.contents, 1u, 4u);
        bm_polymer_info inf1 = {0};
        CHECK(bm_gpu_polymer_flory_f32(ctx, (bm_polymer_buf){(__bridge void *)f0, 0u},
              (bm_polymer_buf){(__bridge void *)fn, 0u}, (bm_polymer_buf){(__bridge void *)fc, 0u},
              (bm_polymer_buf){(__bridge void *)ft, 0u}, (bm_polymer_buf){(__bridge void *)fm, 0u},
              nilb, nilb, nilb, &pf1, &inf1) == BM_OK);
        CHECK(inf1.gpu_items == 1u && inf1.cpu_items == 0u);
    }

    bm_gpu_polymer_free(ctx);
}

typedef struct gpu_tsan_arg {
    bm_gpu_polymer *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    int role;
    int fails;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *raw)
{
    @autoreleasepool {
        gpu_tsan_arg *a = (gpu_tsan_arg *)raw;
        const uint32_t n = 256u;
        bm_polymer_wlc_params pw = bm_polymer_wlc_params_default(n, BM_POLYMER_WLC_MARKO_SIGGIA);
        id<MTLBuffer> bi = make_shared_buf(a->dev, n * 4u, 0u, 0u);
        id<MTLBuffer> bo = make_shared_buf(a->dev, n * 4u, 0u, 0u);
        fill_wlc_batch((float *)bi.contents, NULL, NULL, n, 0);
        bm_polymer_buf b1 = {(__bridge void *)bi, 0u}, b2 = {(__bridge void *)bo, 0u}, nilb = {NULL, 0u};

        for (int it = 0; it < 10; it++) {
            if (a->role == 0 || a->role == 1) {
                if (bm_gpu_polymer_wlc_f32(a->ctx, b1, nilb, nilb, b2, nilb, nilb, nilb, nilb, &pw, NULL) != BM_OK) {
                    a->fails++;
                }
            } else if (a->role == 2) {
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                if (bm_gpu_polymer_wlc_f32_encode(a->ctx, (__bridge void *)cb,
                                                  b1, nilb, nilb, b2, nilb, nilb, nilb, nilb, nilb, &pw) != BM_OK) {
                    a->fails++;
                } else {
                    [cb commit];
                    [cb waitUntilCompleted];
                    if (cb.status != MTLCommandBufferStatusCompleted) a->fails++;
                }
            } else {
                float sp = (it & 1) ? 0.5f : 0.0f;
                if (bm_gpu_polymer_set_split(a->ctx, sp) != BM_OK) a->fails++;
                if (bm_gpu_polymer_wlc_f32(a->ctx, b1, nilb, nilb, b2, nilb, nilb, nilb, nilb, &pw, NULL) != BM_OK) {
                    a->fails++;
                }
            }
        }
    }
    return NULL;
}

static void test_hw_gpu_tsan_stress(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_polymer *ctx = NULL;
    CHECK(bm_gpu_polymer_create((__bridge void *)dev, (__bridge void *)q, BM_POLYMER_HETERO, &ctx, msg, sizeof msg) == BM_OK);
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].ctx = ctx; args[i].dev = dev; args[i].q = q;
        args[i].role = i; args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }
    bm_gpu_polymer_free(ctx);
}

static void test_cpu_audit_hardening(void)
{
    // 1. Rheology NEON fast path (c_cr==0 && g_fast==0) with g0=1e20f must not overflow eta_star
    {
        const uint32_t ns = 1u, nf = 8u;
        float samp[8] = {(float)BM_POLYMER_RHEO_ROUSE, 1.0e20f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float om[8] = {0.1f, 0.3f, 1.0f, 3.0f, 10.0f, 30.0f, 100.0f, 300.0f};
        float tm[8] = {0.01f, 0.05f, 0.1f, 0.5f, 1.0f, 2.0f, 5.0f, 10.0f};
        float gp[8], gpp[8], gt[8], est[8], props[4];
        bm_polymer_rheology_params pr = bm_polymer_rheology_params_default(ns, nf, 4u);
        CHECK(bm_cpu_polymer_rheology_f32(samp, om, tm, gp, gpp, gt, est, props, &pr, NULL) == BM_OK);
        for (uint32_t k = 0u; k < nf; k++) {
            double ref_est = hypot((double)gp[k], (double)gpp[k]) / (double)om[k];
            CHECK(isfinite(est[k]) && fabs((double)est[k] - ref_est) <= 1e-5 * ref_est);
        }
        CHECK(isfinite(props[1]) && props[1] > 0.0f);
    }

    // 2. Constitutive FENE-P Strang fallback with lmax_sq=1e20f (B-rescaled quadratic)
    {
        float a0[6] = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f};
        float fl[12] = {0.0f, 50.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 50.0f, 0.0f};
        float mt[8] = {(float)BM_POLYMER_CONST_FENEP, 10.0f, 0.1f, 0.0f, 1.0e20f, 0.0f, 0.0f, 0.0f};
        float af[6], st[6];
        bm_polymer_constitutive_params pc = bm_polymer_constitutive_params_default(1u, 8u, 0.05f);
        CHECK(bm_cpu_polymer_constitutive_f32(a0, fl, mt, af, st, NULL, NULL, &pc, NULL) == BM_OK);
        for (int k = 0; k < 6; k++) CHECK(isfinite(af[k]) && isfinite(st[k]));
    }

    // 3. Constitutive hist_out overflow at s == 0 must return BM_ERR_NONFINITE
    {
        float a0[6] = {10.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f};
        float fl[12] = {0.0f};
        float mt[8] = {(float)BM_POLYMER_CONST_OLDROYD_B, 1.0e37f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float af[6], st[6], hist[8];
        bm_polymer_constitutive_params pc = bm_polymer_constitutive_params_default(1u, 1u, 0.01f);
        CHECK(bm_cpu_polymer_constitutive_f32(a0, fl, mt, af, st, NULL, hist, &pc, NULL) == BM_ERR_NONFINITE);
    }

    // 4. Bead-spring periodic box wrap with huge coordinate must return BM_ERR_NONFINITE
    {
        const uint32_t nb = 4u;
        float pos[12] = {3.0e38f, 0.0f, 0.0f, 0.2f, 0.0f, 0.0f, 0.4f, 0.0f, 0.0f, 0.6f, 0.0f, 0.0f};
        float vel[12] = {0.0f};
        float po[12], vo[12], obs[8];
        bm_polymer_beadspring_params pb = bm_polymer_beadspring_params_default(1u, nb, 1u, 0.005f);
        pb.k_fene = 0.0f;
        pb.k_harm = 0.0f;
        pb.kappa_bend = 0.0f;
        pb.eps_wca = 1.0f;
        pb.sigma_wca = 0.2f;
        pb.box_len = 0.8f;
        CHECK(bm_cpu_polymer_beadspring_f32(pos, vel, po, vo, obs, NULL, &pb, NULL) == BM_ERR_NONFINITE);
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_polymer *ctx = NULL;
    CHECK(bm_gpu_polymer_create((__bridge void *)dev, (__bridge void *)q, BM_POLYMER_GPU, &ctx, msg, sizeof msg) == BM_OK);
    bm_polymer_buf nilb = {NULL, 0u};

    // 1. GPU Rheology g0=1e20f props_out je0 (no sum_gt*sum_gt overflow)
    {
        const uint32_t ns = 1u, nf = 8u;
        float samp[8] = {(float)BM_POLYMER_RHEO_ROUSE, 1.0e20f, 1.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float om[8] = {0.1f, 0.3f, 1.0f, 3.0f, 10.0f, 30.0f, 100.0f, 300.0f};
        float tm[8] = {0.01f, 0.05f, 0.1f, 0.5f, 1.0f, 2.0f, 5.0f, 10.0f};
        float c_gp[8], c_gpp[8], c_gt[8], c_est[8], c_pr[4];
        bm_polymer_rheology_params pr = bm_polymer_rheology_params_default(ns, nf, 4u);
        CHECK(bm_cpu_polymer_rheology_f32(samp, om, tm, c_gp, c_gpp, c_gt, c_est, c_pr, &pr, NULL) == BM_OK);
        id<MTLBuffer> bs = make_shared_buf(dev, sizeof samp, 0u, 0u);
        id<MTLBuffer> bo = make_shared_buf(dev, sizeof om, 0u, 0u);
        id<MTLBuffer> bt = make_shared_buf(dev, sizeof tm, 0u, 0u);
        id<MTLBuffer> bgp = make_shared_buf(dev, sizeof c_gp, 0u, 0u);
        id<MTLBuffer> bgpp = make_shared_buf(dev, sizeof c_gpp, 0u, 0u);
        id<MTLBuffer> bgt = make_shared_buf(dev, sizeof c_gt, 0u, 0u);
        id<MTLBuffer> bes = make_shared_buf(dev, sizeof c_est, 0u, 0u);
        id<MTLBuffer> bpr = make_shared_buf(dev, sizeof c_pr, 0u, 0u);
        memcpy(bs.contents, samp, sizeof samp);
        memcpy(bo.contents, om, sizeof om);
        memcpy(bt.contents, tm, sizeof tm);
        CHECK(bm_gpu_polymer_rheology_f32(ctx,
              (bm_polymer_buf){(__bridge void *)bs, 0u}, (bm_polymer_buf){(__bridge void *)bo, 0u},
              (bm_polymer_buf){(__bridge void *)bt, 0u}, (bm_polymer_buf){(__bridge void *)bgp, 0u},
              (bm_polymer_buf){(__bridge void *)bgpp, 0u}, (bm_polymer_buf){(__bridge void *)bgt, 0u},
              (bm_polymer_buf){(__bridge void *)bes, 0u}, (bm_polymer_buf){(__bridge void *)bpr, 0u},
              &pr, NULL) == BM_OK);
        const float *gpr = (const float *)bpr.contents;
        CHECK(isfinite(gpr[1]) && gpr[1] > 0.0f);
        CHECK(max_rel_err_f32(c_pr, gpr, 4u, 1e-30) < 1e-4);
        CHECK(max_rel_err_f32(c_est, (const float *)bes.contents, nf, 1e-4) < 1e-4);
    }

    // 2. GPU Constitutive FENE-P lmax_sq=1e20f + gp=Inf + hist_out s==0 overflow
    {
        float a0[6] = {1.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f};
        float fl[12] = {0.0f, 50.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 50.0f, 0.0f};
        float mt[8] = {(float)BM_POLYMER_CONST_FENEP, 10.0f, 0.1f, 0.0f, 1.0e20f, 0.0f, 0.0f, 0.0f};
        float c_af[6], c_st[6];
        bm_polymer_constitutive_params pc = bm_polymer_constitutive_params_default(1u, 8u, 0.05f);
        CHECK(bm_cpu_polymer_constitutive_f32(a0, fl, mt, c_af, c_st, NULL, NULL, &pc, NULL) == BM_OK);
        id<MTLBuffer> ba = make_shared_buf(dev, sizeof a0, 0u, 0u);
        id<MTLBuffer> bf = make_shared_buf(dev, sizeof fl, 0u, 0u);
        id<MTLBuffer> bm = make_shared_buf(dev, sizeof mt, 0u, 0u);
        id<MTLBuffer> bao = make_shared_buf(dev, sizeof c_af, 0u, 0u);
        id<MTLBuffer> bso = make_shared_buf(dev, sizeof c_st, 0u, 0u);
        id<MTLBuffer> bho = make_shared_buf(dev, 9u * 4u * 4u, 0u, 0u);
        memcpy(ba.contents, a0, sizeof a0);
        memcpy(bf.contents, fl, sizeof fl);
        memcpy(bm.contents, mt, sizeof mt);
        CHECK(bm_gpu_polymer_constitutive_f32(ctx,
              (bm_polymer_buf){(__bridge void *)ba, 0u}, (bm_polymer_buf){(__bridge void *)bf, 0u},
              (bm_polymer_buf){(__bridge void *)bm, 0u}, (bm_polymer_buf){(__bridge void *)bao, 0u},
              (bm_polymer_buf){(__bridge void *)bso, 0u}, nilb, nilb, &pc, NULL) == BM_OK);
        CHECK(max_rel_err_f32(c_af, (const float *)bao.contents, 6u, 1e-4) < 5e-3);

        // gp = eta_p / lam = Inf
        float mt_inf[8] = {(float)BM_POLYMER_CONST_OLDROYD_B, 1.0e37f, 0.01f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        memcpy(bm.contents, mt_inf, sizeof mt_inf);
        CHECK(bm_gpu_polymer_constitutive_f32(ctx,
              (bm_polymer_buf){(__bridge void *)ba, 0u}, (bm_polymer_buf){(__bridge void *)bf, 0u},
              (bm_polymer_buf){(__bridge void *)bm, 0u}, (bm_polymer_buf){(__bridge void *)bao, 0u},
              (bm_polymer_buf){(__bridge void *)bso, 0u}, nilb, nilb, &pc, NULL) == BM_ERR_NONFINITE);

        // hist_out s == 0 overflow
        float a0_big[6] = {10.0f, 1.0f, 1.0f, 0.0f, 0.0f, 0.0f};
        float fl_z[12] = {0.0f};
        float mt_h[8] = {(float)BM_POLYMER_CONST_OLDROYD_B, 1.0e37f, 0.25f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        memcpy(ba.contents, a0_big, sizeof a0_big);
        memcpy(bf.contents, fl_z, sizeof fl_z);
        memcpy(bm.contents, mt_h, sizeof mt_h);
        bm_polymer_constitutive_params pc1 = bm_polymer_constitutive_params_default(1u, 1u, 0.01f);
        CHECK(bm_gpu_polymer_constitutive_f32(ctx,
              (bm_polymer_buf){(__bridge void *)ba, 0u}, (bm_polymer_buf){(__bridge void *)bf, 0u},
              (bm_polymer_buf){(__bridge void *)bm, 0u}, (bm_polymer_buf){(__bridge void *)bao, 0u},
              (bm_polymer_buf){(__bridge void *)bso, 0u}, nilb, (bm_polymer_buf){(__bridge void *)bho, 0u},
              &pc1, NULL) == BM_ERR_NONFINITE);
    }

    // 3. GPU Bead-spring nb = 520 (k_bs_dev_force_step) parity + nonfinite + k_bs_sram periodic wrap
    {
        const uint32_t nb = 520u;
        size_t pv_bytes = (size_t)nb * 3u * sizeof(float);
        float *pos = (float *)malloc(pv_bytes);
        float *vel = (float *)malloc(pv_bytes);
        float *c_po = (float *)malloc(pv_bytes);
        float *c_vo = (float *)malloc(pv_bytes);
        float c_ob[8], c_st[6];
        fill_beadspring_chains(pos, vel, 1u, nb, 0.96f, 0.0f, 0.1f);
        bm_polymer_beadspring_params pb = bm_polymer_beadspring_params_default(1u, nb, 2u, 0.002f);
        pb.kappa_bend = 1.5f;
        pb.eps_wca = 1.0f;
        pb.gamma_lang = 0.0f;
        pb.box_len = 0.0f;
        CHECK(bm_cpu_polymer_beadspring_f32(pos, vel, c_po, c_vo, c_ob, c_st, &pb, NULL) == BM_OK);
        id<MTLBuffer> bpi = make_shared_buf(dev, pv_bytes, 0u, 0u);
        id<MTLBuffer> bvi = make_shared_buf(dev, pv_bytes, 0u, 0u);
        id<MTLBuffer> bpo = make_shared_buf(dev, pv_bytes, 0u, 0u);
        id<MTLBuffer> bvo = make_shared_buf(dev, pv_bytes, 0u, 0u);
        id<MTLBuffer> bob = make_shared_buf(dev, 8u * 4u, 0u, 0u);
        id<MTLBuffer> bst = make_shared_buf(dev, 6u * 4u, 0u, 0u);
        memcpy(bpi.contents, pos, pv_bytes);
        memcpy(bvi.contents, vel, pv_bytes);
        CHECK(bm_gpu_polymer_beadspring_f32(ctx,
              (bm_polymer_buf){(__bridge void *)bpi, 0u}, (bm_polymer_buf){(__bridge void *)bvi, 0u},
              (bm_polymer_buf){(__bridge void *)bpo, 0u}, (bm_polymer_buf){(__bridge void *)bvo, 0u},
              (bm_polymer_buf){(__bridge void *)bob, 0u}, (bm_polymer_buf){(__bridge void *)bst, 0u},
              &pb, NULL) == BM_OK);
        CHECK(max_rel_err_f32(c_ob, (const float *)bob.contents, 8u, 1e-3) < 5e-3);

        // Overflow inside k_bs_dev_force_step (nb = 520)
        ((float *)bpi.contents)[0] = 1.0e30f;
        CHECK(bm_gpu_polymer_beadspring_f32(ctx,
              (bm_polymer_buf){(__bridge void *)bpi, 0u}, (bm_polymer_buf){(__bridge void *)bvi, 0u},
              (bm_polymer_buf){(__bridge void *)bpo, 0u}, (bm_polymer_buf){(__bridge void *)bvo, 0u},
              (bm_polymer_buf){(__bridge void *)bob, 0u}, nilb, &pb, NULL) == BM_ERR_NONFINITE);
        free(pos); free(vel); free(c_po); free(c_vo);

        // Periodic box wrap overflow inside k_bs_sram (nb = 4)
        float sm_pos[12] = {3.0e38f, 0.0f, 0.0f, 0.2f, 0.0f, 0.0f, 0.4f, 0.0f, 0.0f, 0.6f, 0.0f, 0.0f};
        float sm_vel[12] = {0.0f};
        id<MTLBuffer> sp1 = make_shared_buf(dev, sizeof sm_pos, 0u, 0u);
        id<MTLBuffer> sv1 = make_shared_buf(dev, sizeof sm_vel, 0u, 0u);
        id<MTLBuffer> sp2 = make_shared_buf(dev, sizeof sm_pos, 0u, 0u);
        id<MTLBuffer> sv2 = make_shared_buf(dev, sizeof sm_vel, 0u, 0u);
        memcpy(sp1.contents, sm_pos, sizeof sm_pos);
        memcpy(sv1.contents, sm_vel, sizeof sm_vel);
        bm_polymer_beadspring_params pbs = bm_polymer_beadspring_params_default(1u, 4u, 1u, 0.005f);
        pbs.k_fene = 0.0f; pbs.k_harm = 0.0f; pbs.kappa_bend = 0.0f;
        pbs.eps_wca = 1.0f; pbs.sigma_wca = 0.2f; pbs.box_len = 0.8f;
        CHECK(bm_gpu_polymer_beadspring_f32(ctx,
              (bm_polymer_buf){(__bridge void *)sp1, 0u}, (bm_polymer_buf){(__bridge void *)sv1, 0u},
              (bm_polymer_buf){(__bridge void *)sp2, 0u}, (bm_polymer_buf){(__bridge void *)sv2, 0u},
              (bm_polymer_buf){(__bridge void *)bob, 0u}, nilb, &pbs, NULL) == BM_ERR_NONFINITE);
    }

    // 4. GPU SCFT extreme fields with metrics_out == NULL must return BM_ERR_NONFINITE
    {
        const uint32_t nx = 16u, ny = 16u, ngrid = nx * ny;
        id<MTLBuffer> bwa = make_shared_buf(dev, ngrid * 4u, 0u, 0u);
        id<MTLBuffer> bwb = make_shared_buf(dev, ngrid * 4u, 0u, 0u);
        id<MTLBuffer> bwoa = make_shared_buf(dev, ngrid * 4u, 0u, 0u);
        id<MTLBuffer> bwob = make_shared_buf(dev, ngrid * 4u, 0u, 0u);
        id<MTLBuffer> bpa = make_shared_buf(dev, ngrid * 4u, 0u, 0u);
        id<MTLBuffer> bpb = make_shared_buf(dev, ngrid * 4u, 0u, 0u);
        float *wa = (float *)bwa.contents, *wb = (float *)bwb.contents;
        for (uint32_t i = 0u; i < ngrid; i++) {
            wa[i] = (i & 1u) ? 1.0e20f : -1.0e20f;
            wb[i] = -wa[i];
        }
        bm_polymer_scft_params ps = bm_polymer_scft_params_default(nx, ny, 16u, 2u, 0.5f, 18.0f);
        CHECK(bm_gpu_polymer_scft_f32(ctx,
              (bm_polymer_buf){(__bridge void *)bwa, 0u}, (bm_polymer_buf){(__bridge void *)bwb, 0u},
              (bm_polymer_buf){(__bridge void *)bwoa, 0u}, (bm_polymer_buf){(__bridge void *)bwob, 0u},
              (bm_polymer_buf){(__bridge void *)bpa, 0u}, (bm_polymer_buf){(__bridge void *)bpb, 0u},
              nilb, &ps, NULL) == BM_ERR_NONFINITE);
    }

    // 5. GPU Flory-Huggins hess_out == NULL nonfinite guard (m=4 & m=7) + m=7 symmetrized chi parity
    {
        float phi4[4] = {0.01f, 0.33f, 0.33f, 0.33f};
        float nch4[4] = {1.0e-37f, 1.0f, 1.0f, 1.0f};
        float chi4[16] = {0.0f};
        id<MTLBuffer> bp = make_shared_buf(dev, sizeof phi4, 0u, 0u);
        id<MTLBuffer> bn = make_shared_buf(dev, sizeof nch4, 0u, 0u);
        id<MTLBuffer> bc = make_shared_buf(dev, sizeof chi4, 0u, 0u);
        id<MTLBuffer> bt = make_shared_buf(dev, 6u * 4u, 0u, 0u);
        id<MTLBuffer> bm = make_shared_buf(dev, 4u * 4u, 0u, 0u);
        memcpy(bp.contents, phi4, sizeof phi4);
        memcpy(bn.contents, nch4, sizeof nch4);
        memcpy(bc.contents, chi4, sizeof chi4);
        bm_polymer_flory_params pf4 = bm_polymer_flory_params_default(1u, 4u);
        CHECK(bm_gpu_polymer_flory_f32(ctx,
              (bm_polymer_buf){(__bridge void *)bp, 0u}, (bm_polymer_buf){(__bridge void *)bn, 0u},
              (bm_polymer_buf){(__bridge void *)bc, 0u}, (bm_polymer_buf){(__bridge void *)bt, 0u},
              (bm_polymer_buf){(__bridge void *)bm, 0u}, nilb, nilb, nilb, &pf4, NULL) == BM_ERR_NONFINITE);

        // m = 7 symmetrized chi parity between CPU and GPU
        const uint32_t m7 = 7u, d7 = 6u;
        float phi7[7], nch7[7], chi7[49], c_th[6], c_mu[7], c_he[36];
        fill_flory_batch(phi7, nch7, chi7, 1u, m7);
        chi7[0u * m7 + 1u] += 2.0e-5f; // within 1e-4 tolerance, tests symmetrization
        bm_polymer_flory_params pf7 = bm_polymer_flory_params_default(1u, m7);
        CHECK(bm_cpu_polymer_flory_f32(phi7, nch7, chi7, c_th, c_mu, NULL, NULL, c_he, &pf7, NULL) == BM_OK);
        id<MTLBuffer> bp7 = make_shared_buf(dev, sizeof phi7, 0u, 0u);
        id<MTLBuffer> bn7 = make_shared_buf(dev, sizeof nch7, 0u, 0u);
        id<MTLBuffer> bc7 = make_shared_buf(dev, sizeof chi7, 0u, 0u);
        id<MTLBuffer> bt7 = make_shared_buf(dev, sizeof c_th, 0u, 0u);
        id<MTLBuffer> bm7 = make_shared_buf(dev, sizeof c_mu, 0u, 0u);
        id<MTLBuffer> bh7 = make_shared_buf(dev, sizeof c_he, 0u, 0u);
        memcpy(bp7.contents, phi7, sizeof phi7);
        memcpy(bn7.contents, nch7, sizeof nch7);
        memcpy(bc7.contents, chi7, sizeof chi7);
        CHECK(bm_gpu_polymer_flory_f32(ctx,
              (bm_polymer_buf){(__bridge void *)bp7, 0u}, (bm_polymer_buf){(__bridge void *)bn7, 0u},
              (bm_polymer_buf){(__bridge void *)bc7, 0u}, (bm_polymer_buf){(__bridge void *)bt7, 0u},
              (bm_polymer_buf){(__bridge void *)bm7, 0u}, nilb, nilb,
              (bm_polymer_buf){(__bridge void *)bh7, 0u}, &pf7, NULL) == BM_OK);
        const float *gh7 = (const float *)bh7.contents;
        CHECK(max_rel_err_f32(c_he, gh7, d7 * d7, 1e-4) < 1e-4);
        CHECK(fabsf(gh7[0u * d7 + 1u] - gh7[1u * d7 + 0u]) < 1e-6f);
    }

    // 6. GPU WLC huge f0/kst extensible work_val & comp_val (no f_val*f_val overflow)
    {
        float qx[4] = {0.2f, 0.5f, 0.8f, 0.95f};
        float c_f[4], c_cp[4], c_wk[4];
        bm_polymer_wlc_params pw = bm_polymer_wlc_params_default(4u, BM_POLYMER_WLC_MARKO_SIGGIA);
        pw.kbt = 1.0e20f;
        pw.l_p0 = 1.0f;
        pw.contour_len = 1.0f;
        pw.k_stretch = 1.0e25f;
        CHECK(bm_cpu_polymer_wlc_f32(qx, NULL, NULL, c_f, NULL, c_cp, c_wk, NULL, &pw, NULL) == BM_OK);
        id<MTLBuffer> bx = make_shared_buf(dev, sizeof qx, 0u, 0u);
        id<MTLBuffer> bf = make_shared_buf(dev, sizeof c_f, 0u, 0u);
        id<MTLBuffer> bcp = make_shared_buf(dev, sizeof c_cp, 0u, 0u);
        id<MTLBuffer> bwk = make_shared_buf(dev, sizeof c_wk, 0u, 0u);
        memcpy(bx.contents, qx, sizeof qx);
        CHECK(bm_gpu_polymer_wlc_f32(ctx,
              (bm_polymer_buf){(__bridge void *)bx, 0u}, nilb, nilb,
              (bm_polymer_buf){(__bridge void *)bf, 0u}, nilb,
              (bm_polymer_buf){(__bridge void *)bcp, 0u}, (bm_polymer_buf){(__bridge void *)bwk, 0u},
              nilb, &pw, NULL) == BM_OK);
        CHECK(max_rel_err_f32(c_cp, (const float *)bcp.contents, 4u, 1e-30) < 1e-4);
        CHECK(max_rel_err_f32(c_wk, (const float *)bwk.contents, 4u, 1e-4) < 1e-4);
    }

    bm_gpu_polymer_free(ctx);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int do_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!do_hw) {
            test_validation();
            test_beadspring_physics();
            test_scft_physics();
            test_flory_physics();
            test_rheology_physics();
            test_wlc_physics();
            test_constitutive_physics();
            test_cpu_tsan();
            test_cpu_audit_hardening();
        } else {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "test_polymer(hw): no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            test_hw_parity_all_six(dev, q);
            test_hw_range_and_private_matrix(dev, q);
            test_hw_single_cb_compose_and_concurrency(dev, q);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_gpu_tsan_stress(dev, q);
            test_hw_audit_hardening(dev, q);
        }
        if (g_failures > 0) {
            fprintf(stderr, "test_polymer(%s): %d failure(s)\n",
                    do_hw ? "hw" : "cpu", g_failures);
            return 1;
        }
        printf("test_polymer(%s): PASS\n", do_hw ? "hw" : "cpu");
        return 0;
    }
}
