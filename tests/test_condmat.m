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

#include <baremetal/condmat.h>

#define CM_T_PI 3.14159265358979323846264338327950288
#define CM_T_TWO_PI 6.28318530717958647692528676655900577

static int g_failures = 0;

#define CHECK(cond)                                                          \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);  \
            g_failures++;                                                    \
        }                                                                    \
    } while (0)

static uint64_t rng_next(uint64_t *st)
{
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 2685821657736338717ull;
}

static double rng_u01(uint64_t *st)
{
    return (double)(rng_next(st) >> 11) * (1.0 / 9007199254740992.0);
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

static double rel_l2_diff(const float *a, const float *b, size_t n)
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

// Complete elliptic integral of the first kind K(k) via pure-double AGM
static double elliptic_k_d(double k)
{
    double a = 1.0, b = sqrt(fmax(0.0, 1.0 - k * k));
    for (int it = 0; it < 40; it++) {
        double an = 0.5 * (a + b);
        double bn = sqrt(a * b);
        if (fabs(an - bn) <= 1e-15 * an) {
            a = an;
            break;
        }
        a = an;
        b = bn;
    }
    return CM_T_PI / (2.0 * a);
}

// Helper: build QWZ 2-band Chern insulator H(R) for 5 lattice vectors:
// R = {(0,0), (1,0), (-1,0), (0,1), (0,-1)}
static void fill_qwz_model(float rvecs[10], float *h_r_sweep, float mass)
{
    rvecs[0] = 0.0f;  rvecs[1] = 0.0f;
    rvecs[2] = 1.0f;  rvecs[3] = 0.0f;
    rvecs[4] = -1.0f; rvecs[5] = 0.0f;
    rvecs[6] = 0.0f;  rvecs[7] = 1.0f;
    rvecs[8] = 0.0f;  rvecs[9] = -1.0f;
    memset(h_r_sweep, 0, 5u * 4u * 2u * sizeof(float));
    // R0 = (0,0): mass * sigma_z
    h_r_sweep[0u * 8u + 0u * 2u + 0u] = mass;
    h_r_sweep[0u * 8u + 3u * 2u + 0u] = -mass;
    // R1 = (1,0): 0.5 * sigma_z - 0.5i * sigma_x
    h_r_sweep[1u * 8u + 0u * 2u + 0u] = 0.5f;
    h_r_sweep[1u * 8u + 3u * 2u + 0u] = -0.5f;
    h_r_sweep[1u * 8u + 1u * 2u + 1u] = -0.5f;
    h_r_sweep[1u * 8u + 2u * 2u + 1u] = -0.5f;
    // R2 = (-1,0): 0.5 * sigma_z + 0.5i * sigma_x
    h_r_sweep[2u * 8u + 0u * 2u + 0u] = 0.5f;
    h_r_sweep[2u * 8u + 3u * 2u + 0u] = -0.5f;
    h_r_sweep[2u * 8u + 1u * 2u + 1u] = 0.5f;
    h_r_sweep[2u * 8u + 2u * 2u + 1u] = 0.5f;
    // R3 = (0,1): 0.5 * sigma_z - 0.5i * sigma_y = [0.5, -0.5; +0.5, -0.5]
    // Wait: sigma_y = [0, -i; i, 0], so -0.5i * sigma_y = [0, -0.5; 0.5, 0]
    h_r_sweep[3u * 8u + 0u * 2u + 0u] = 0.5f;
    h_r_sweep[3u * 8u + 3u * 2u + 0u] = -0.5f;
    h_r_sweep[3u * 8u + 1u * 2u + 0u] = -0.5f;
    h_r_sweep[3u * 8u + 2u * 2u + 0u] = 0.5f;
    // R4 = (0,-1): 0.5 * sigma_z + 0.5i * sigma_y = [0.5, 0.5; -0.5, -0.5]
    h_r_sweep[4u * 8u + 0u * 2u + 0u] = 0.5f;
    h_r_sweep[4u * 8u + 3u * 2u + 0u] = -0.5f;
    h_r_sweep[4u * 8u + 1u * 2u + 0u] = 0.5f;
    h_r_sweep[4u * 8u + 2u * 2u + 0u] = -0.5f;
}

// Helper: Haldane honeycomb model on 2D reciprocal basis (k1, k2) in [0, 2pi)^2
// R = {(0,0), (1,0), (-1,0), (0,1), (0,-1), (1,-1), (-1,1)}
static void fill_haldane_model(float rvecs[14], float *h_r_sweep, float t1,
                               float t2, float phi, float mass)
{
    rvecs[0] = 0.0f;  rvecs[1] = 0.0f;
    rvecs[2] = 1.0f;  rvecs[3] = 0.0f;
    rvecs[4] = -1.0f; rvecs[5] = 0.0f;
    rvecs[6] = 0.0f;  rvecs[7] = 1.0f;
    rvecs[8] = 0.0f;  rvecs[9] = -1.0f;
    rvecs[10] = 1.0f; rvecs[11] = -1.0f;
    rvecs[12] = -1.0f; rvecs[13] = 1.0f;
    memset(h_r_sweep, 0, 7u * 4u * 2u * sizeof(float));
    float cp = cosf(phi), sp = sinf(phi);
    // On-site mass * sigma_z + intra-cell NN t1 * sigma_x
    h_r_sweep[0u * 8u + 0u * 2u + 0u] = mass;
    h_r_sweep[0u * 8u + 3u * 2u + 0u] = -mass;
    h_r_sweep[0u * 8u + 1u * 2u + 0u] = t1;
    h_r_sweep[0u * 8u + 2u * 2u + 0u] = t1;
    // NN inter-cell: A->B at (-1,0) and (0,-1); B->A at (1,0) and (0,1)
    h_r_sweep[2u * 8u + 1u * 2u + 0u] = t1; // H_AB(-1,0)
    h_r_sweep[1u * 8u + 2u * 2u + 0u] = t1; // H_BA(+1,0)
    h_r_sweep[4u * 8u + 1u * 2u + 0u] = t1; // H_AB(0,-1)
    h_r_sweep[3u * 8u + 2u * 2u + 0u] = t1; // H_BA(0,+1)
    // NNN hopping on sublattice A (+phi along +a1, -a2, -a1+a2) and B (-phi)
    // For A: +e^{i phi} at (1,0), (0,-1), (-1,1); +e^{-i phi} at (-1,0), (0,1), (1,-1)
    // R1=(1,0): A gets t2 e^{+i phi}, B gets t2 e^{-i phi}
    h_r_sweep[1u * 8u + 0u * 2u + 0u] = t2 * cp;
    h_r_sweep[1u * 8u + 0u * 2u + 1u] = t2 * sp;
    h_r_sweep[1u * 8u + 3u * 2u + 0u] = t2 * cp;
    h_r_sweep[1u * 8u + 3u * 2u + 1u] = -t2 * sp;
    // R2=(-1,0): conjugate of R1
    h_r_sweep[2u * 8u + 0u * 2u + 0u] = t2 * cp;
    h_r_sweep[2u * 8u + 0u * 2u + 1u] = -t2 * sp;
    h_r_sweep[2u * 8u + 3u * 2u + 0u] = t2 * cp;
    h_r_sweep[2u * 8u + 3u * 2u + 1u] = t2 * sp;
    // R4=(0,-1): A gets t2 e^{+i phi}, B gets t2 e^{-i phi}
    h_r_sweep[4u * 8u + 0u * 2u + 0u] = t2 * cp;
    h_r_sweep[4u * 8u + 0u * 2u + 1u] = t2 * sp;
    h_r_sweep[4u * 8u + 3u * 2u + 0u] = t2 * cp;
    h_r_sweep[4u * 8u + 3u * 2u + 1u] = -t2 * sp;
    // R3=(0,1): conjugate of R4
    h_r_sweep[3u * 8u + 0u * 2u + 0u] = t2 * cp;
    h_r_sweep[3u * 8u + 0u * 2u + 1u] = -t2 * sp;
    h_r_sweep[3u * 8u + 3u * 2u + 0u] = t2 * cp;
    h_r_sweep[3u * 8u + 3u * 2u + 1u] = t2 * sp;
    // R6=(-1,1): A gets t2 e^{+i phi}, B gets t2 e^{-i phi}
    h_r_sweep[6u * 8u + 0u * 2u + 0u] = t2 * cp;
    h_r_sweep[6u * 8u + 0u * 2u + 1u] = t2 * sp;
    h_r_sweep[6u * 8u + 3u * 2u + 0u] = t2 * cp;
    h_r_sweep[6u * 8u + 3u * 2u + 1u] = -t2 * sp;
    // R5=(1,-1): conjugate of R6
    h_r_sweep[5u * 8u + 0u * 2u + 0u] = t2 * cp;
    h_r_sweep[5u * 8u + 0u * 2u + 1u] = -t2 * sp;
    h_r_sweep[5u * 8u + 3u * 2u + 0u] = t2 * cp;
    h_r_sweep[5u * 8u + 3u * 2u + 1u] = t2 * sp;
}

// ---------------------------------------------------------------------------
// 1. Parameter & Data Validation (NONFINITE > RANGE > ARG + Subnormal + Overlap)
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    // Pillar 1: Bands
    {
        bm_condmat_bands_params par = bm_condmat_bands_params_default(8u, 4u, 3u);
        CHECK(bm_condmat_bands_params_check(&par) == BM_OK);
        CHECK(bm_condmat_bands_params_check(NULL) == BM_ERR_ARG);
        bm_condmat_bands_params bad = par;
        bad.flags = 1u;
        CHECK(bm_condmat_bands_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.threads = BM_CONDMAT_MAX_THREADS + 1u;
        CHECK(bm_condmat_bands_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.n_orb = 0u; bad.fermi_energy = NAN;
        CHECK(bm_condmat_bands_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.n_orb = BM_CONDMAT_MAX_BANDS_ORB + 1u;
        CHECK(bm_condmat_bands_params_check(&bad) == BM_ERR_RANGE);

        float kpts[24] = {0}, rvecs[9] = {0}, hr[3u * 16u * 2u] = {0};
        float evals[32] = {0}, vel[96] = {0};
        CHECK(bm_cpu_condmat_bands_f32(kpts, rvecs, hr, kpts, NULL, NULL, &par, NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_condmat_bands_f32(kpts, rvecs, hr, evals, evals, NULL, &par, NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_condmat_bands_f32(kpts, rvecs, hr, evals, vel, NULL, &par, NULL) == BM_OK);
        kpts[23] = NAN;
        CHECK(bm_cpu_condmat_bands_f32(kpts, rvecs, hr, evals, NULL, NULL, &par, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 2: Chern
    {
        bm_condmat_chern_params par = bm_condmat_chern_params_default(2u, 4u, 4u, 2u, 5u, 1u);
        CHECK(bm_condmat_chern_params_check(&par) == BM_OK);
        CHECK(bm_condmat_chern_params_check(NULL) == BM_ERR_ARG);
        bm_condmat_chern_params bad = par;
        bad.flags = 1u;
        CHECK(bm_condmat_chern_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.nx = 1u;
        CHECK(bm_condmat_chern_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.band_start = 1u; bad.n_occ = 2u;
        CHECK(bm_condmat_chern_params_check(&bad) == BM_ERR_RANGE);

        float rv[10], hr[2u * 5u * 8u], ch[2];
        fill_qwz_model(rv, hr, 1.0f);
        fill_qwz_model(rv, hr + 40u, -1.0f);
        CHECK(bm_cpu_condmat_chern_f32(rv, hr, NULL, hr, NULL, NULL, &par, NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_condmat_chern_f32(rv, hr, NULL, ch, NULL, NULL, &par, NULL) == BM_OK);
        hr[79] = NAN;
        CHECK(bm_cpu_condmat_chern_f32(rv, hr, NULL, ch, NULL, NULL, &par, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 3: KPM
    {
        bm_condmat_kpm_params par =
            bm_condmat_kpm_params_default(8u, 16u, 16u, 4u, 4u, 3.0f, 0.0f, 191ull);
        CHECK(bm_condmat_kpm_params_check(&par) == BM_OK);
        CHECK(bm_condmat_kpm_params_check(NULL) == BM_ERR_ARG);
        bm_condmat_kpm_params bad = par;
        bad.kernel = (bm_condmat_kpm_kernel)7;
        CHECK(bm_condmat_kpm_params_check(&bad) == BM_ERR_ARG);
        bad = par; bad.n_sites = 0u; bad.e_scale = NAN;
        CHECK(bm_condmat_kpm_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.e_scale = FLT_MIN * 0.5f; // subnormal FTZ guard
        CHECK(bm_condmat_kpm_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.kernel = BM_CONDMAT_KPM_LORENTZ; bad.lorentz_lambda = 90.0f;
        CHECK(bm_condmat_kpm_params_check(&bad) == BM_ERR_RANGE);

        uint32_t rp[9] = {0, 2, 4, 6, 8, 10, 12, 14, 16};
        uint32_t ci[16] = {1, 7, 0, 2, 1, 3, 2, 4, 3, 5, 4, 6, 5, 7, 6, 0};
        float vals[16];
        for (int i = 0; i < 16; i++) vals[i] = -1.0f;
        float en[4] = {-1.5f, -0.5f, 0.5f, 1.5f};
        float mom[16], dos[4];
        CHECK(bm_cpu_condmat_kpm_f32(rp, ci, vals, NULL, en, mom, dos, NULL, &par, NULL) == BM_OK);
        CHECK(bm_cpu_condmat_kpm_f32(rp, ci, vals, NULL, en, dos, dos, NULL, &par, NULL) == BM_ERR_ARG);
        // NONFINITE > RANGE on data: bad CSR + NaN val -> NONFINITE wins
        rp[8] = 15u;
        CHECK(bm_cpu_condmat_kpm_f32(rp, ci, vals, NULL, en, mom, dos, NULL, &par, NULL) == BM_ERR_RANGE);
        vals[15] = NAN;
        CHECK(bm_cpu_condmat_kpm_f32(rp, ci, vals, NULL, en, mom, dos, NULL, &par, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 4: NEGF
    {
        bm_condmat_negf_params par = bm_condmat_negf_params_default(4u, 2u, 2u, 1e-5f);
        CHECK(bm_condmat_negf_params_check(&par) == BM_OK);
        bm_condmat_negf_params bad = par;
        bad.n_ch = 0u; bad.eta = NAN;
        CHECK(bm_condmat_negf_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.eta = FLT_MIN * 0.5f;
        CHECK(bm_condmat_negf_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.sr_tol = -1e-6f;
        CHECK(bm_condmat_negf_params_check(&bad) == BM_ERR_RANGE);

        float en[4] = {-1.0f, 0.0f, 0.5f, 1.0f};
        float h0[8] = {0}, vl[8] = {-1, 0, 0, 0, 0, 0, -1, 0};
        float hd[16] = {0}, vd[8] = {-1, 0, 0, 0, 0, 0, -1, 0};
        float tr[4];
        CHECK(bm_cpu_condmat_negf_f32(en, h0, vl, h0, vl, hd, vd, NULL, en, NULL, NULL, &par, NULL) == BM_ERR_ARG);
        CHECK(bm_cpu_condmat_negf_f32(en, h0, vl, h0, vl, hd, vd, NULL, tr, NULL, NULL, &par, NULL) == BM_OK);
        en[3] = INFINITY;
        CHECK(bm_cpu_condmat_negf_f32(en, h0, vl, h0, vl, hd, vd, NULL, tr, NULL, NULL, &par, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 5: Phonon
    {
        bm_condmat_phonon_params par = bm_condmat_phonon_params_default(4u, 2u, 1u, 3u, 2u);
        CHECK(bm_condmat_phonon_params_check(&par) == BM_OK);
        bm_condmat_phonon_params bad = par;
        bad.n_atoms = 0u; bad.hbar = NAN;
        CHECK(bm_condmat_phonon_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.dof = 4u;
        CHECK(bm_condmat_phonon_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.hbar = FLT_MIN * 0.5f;
        CHECK(bm_condmat_phonon_params_check(&bad) == BM_ERR_RANGE);

        float qpts[12] = {0}, rv[9] = {0, 0, 0, 1, 0, 0, -1, 0, 0};
        float fc[12] = {2, -1, -1, 2, 0, -1, 0, 0, 0, 0, -1, 0};
        float masses[2] = {1.0f, 2.0f}, temps[2] = {1.0f, 10.0f};
        float om[8], th[8];
        CHECK(bm_cpu_condmat_phonon_f32(qpts, rv, fc, masses, temps, om, NULL, th, &par, NULL) == BM_OK);
        CHECK(bm_cpu_condmat_phonon_f32(qpts, rv, fc, masses, temps, om, NULL, om, &par, NULL) == BM_ERR_ARG);
        masses[0] = -1.0f;
        CHECK(bm_cpu_condmat_phonon_f32(qpts, rv, fc, masses, temps, om, NULL, th, &par, NULL) == BM_ERR_RANGE);
        qpts[11] = NAN; // NONFINITE > RANGE
        CHECK(bm_cpu_condmat_phonon_f32(qpts, rv, fc, masses, temps, om, NULL, th, &par, NULL) == BM_ERR_NONFINITE);
    }

    // Pillar 6: BdG
    {
        bm_condmat_bdg_params par = bm_condmat_bdg_params_default(2u, 4u, 32u);
        CHECK(bm_condmat_bdg_params_check(&par) == BM_OK);
        bm_condmat_bdg_params bad = par;
        bad.n_sites = 0u; bad.mix_beta = NAN;
        CHECK(bm_condmat_bdg_params_check(&bad) == BM_ERR_NONFINITE);
        bad = par; bad.mix_beta = 1.5f;
        CHECK(bm_condmat_bdg_params_check(&bad) == BM_ERR_RANGE);
        bad = par; bad.anderson_m = 5u;
        CHECK(bm_condmat_bdg_params_check(&bad) == BM_ERR_RANGE);

        float h0[16] = {0};
        // Zero temperature & zero pairing safety (no 0 * Inf!)
        float sw[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.1f, 2.0f, 0.0f, 0.0f};
        float dout[8], met[8];
        CHECK(bm_cpu_condmat_bdg_f32(h0, sw, NULL, NULL, dout, NULL, NULL, met, &par, NULL) == BM_OK);
        CHECK(bm_cpu_condmat_bdg_f32(h0, sw, NULL, NULL, dout, NULL, NULL, dout, &par, NULL) == BM_ERR_ARG);
        sw[0] = -0.1f; // RANGE on item 0
        CHECK(bm_cpu_condmat_bdg_f32(h0, sw, NULL, NULL, dout, NULL, NULL, met, &par, NULL) == BM_ERR_RANGE);
        sw[5] = NAN; // NONFINITE on item 1 beats RANGE on item 0
        CHECK(bm_cpu_condmat_bdg_f32(h0, sw, NULL, NULL, dout, NULL, NULL, met, &par, NULL) == BM_ERR_NONFINITE);
    }
}

// ---------------------------------------------------------------------------
// 2. Pillar 1: Tight-Binding Bloch Bands, Graphene Dirac Cone & Hellmann-Feynman
// ---------------------------------------------------------------------------

static void test_bands_physics(void)
{
    // (a) Exact Analytical Honeycomb Graphene Dirac Dispersion & Fermi Velocity
    {
        const double a_lat = 2.46; // Angstrom
        const double t_hop = 2.7;  // eV
        // Primitive lattice vectors a1 = (a/2)(sqrt(3), 1), a2 = (a/2)(sqrt(3), -1)
        const double a1x = 0.5 * sqrt(3.0) * a_lat, a1y = 0.5 * a_lat;
        const double a2x = 0.5 * sqrt(3.0) * a_lat, a2y = -0.5 * a_lat;
        // R = {(0,0,0), a1, a2, -a1, -a2}
        float rvecs[15] = {
            0.0f, 0.0f, 0.0f,
            (float)a1x, (float)a1y, 0.0f,
            (float)a2x, (float)a2y, 0.0f,
            (float)(-a1x), (float)(-a1y), 0.0f,
            (float)(-a2x), (float)(-a2y), 0.0f,
        };
        float hr[5u * 4u * 2u];
        memset(hr, 0, sizeof hr);
        // R0=(0,0): AB = BA = -t
        hr[0u * 8u + 1u * 2u] = (float)(-t_hop);
        hr[0u * 8u + 2u * 2u] = (float)(-t_hop);
        // A->B at -a1, -a2; B->A at +a1, +a2
        hr[3u * 8u + 1u * 2u] = (float)(-t_hop);
        hr[4u * 8u + 1u * 2u] = (float)(-t_hop);
        hr[1u * 8u + 2u * 2u] = (float)(-t_hop);
        hr[2u * 8u + 2u * 2u] = (float)(-t_hop);

        const uint32_t nk = 64u;
        float kpts[64u * 3u], ev[64u * 2u], vel[64u * 6u], ec[64u * 8u];
        // Include Dirac point K = (0, 4*pi / (3*a)) + small offsets + general BZ points
        double k_dirac_x = 0.0;
        double k_dirac_y = (4.0 * CM_T_PI) / (3.0 * a_lat);
        uint64_t seed = 19101ull;
        for (uint32_t k = 0u; k < nk; k++) {
            if (k == 0u) {
                kpts[3u * k + 0u] = (float)k_dirac_x;
                kpts[3u * k + 1u] = (float)k_dirac_y;
            } else if (k == 1u) {
                kpts[3u * k + 0u] = (float)(k_dirac_x + 1e-3);
                kpts[3u * k + 1u] = (float)k_dirac_y;
            } else if (k == 2u) {
                kpts[3u * k + 0u] = (float)k_dirac_x;
                kpts[3u * k + 1u] = (float)(k_dirac_y + 1e-3);
            } else {
                kpts[3u * k + 0u] = (float)((2.0 * rng_u01(&seed) - 1.0) * 3.0);
                kpts[3u * k + 1u] = (float)((2.0 * rng_u01(&seed) - 1.0) * 3.0);
            }
            kpts[3u * k + 2u] = 0.0f;
        }
        bm_condmat_bands_params par = bm_condmat_bands_params_default(nk, 2u, 5u);
        bm_condmat_info info;
        CHECK(bm_cpu_condmat_bands_f32(kpts, rvecs, hr, ev, vel, ec, &par, &info) == BM_OK);
        // Verify exact analytical Dirac dispersion across all 64 k-points
        double max_e_err = 0.0;
        for (uint32_t k = 0u; k < nk; k++) {
            double kx = kpts[3u * k + 0u], ky = kpts[3u * k + 1u];
            double ka1 = kx * a1x + ky * a1y;
            double ka2 = kx * a2x + ky * a2y;
            double rad = t_hop * sqrt(fmax(0.0, 3.0 + 2.0 * cos(ka1) + 2.0 * cos(ka2) +
                                                2.0 * cos(ka1 - ka2)));
            double e0 = fabs((double)ev[2u * k + 0u] - (-rad));
            double e1 = fabs((double)ev[2u * k + 1u] - rad);
            if (e0 > max_e_err) max_e_err = e0;
            if (e1 > max_e_err) max_e_err = e1;
        }
        CHECK(max_e_err < 1e-5);
        // Dirac point gap vanishes
        CHECK(fabs((double)ev[1] - (double)ev[0]) < 1e-5);
        // Exact Dirac point Fermi velocity |v_F| = (sqrt(3) / 2) * a * t
        double vf_exact = 0.5 * sqrt(3.0) * a_lat * t_hop;
        double vf_x = hypot((double)vel[1u * 6u + 3u], (double)vel[1u * 6u + 4u]);
        double vf_y = hypot((double)vel[2u * 6u + 3u], (double)vel[2u * 6u + 4u]);
        CHECK(fabs(vf_x - vf_exact) / vf_exact < 2e-3);
        CHECK(fabs(vf_y - vf_exact) / vf_exact < 2e-3);
        // Exact analytic gradient at K + (1e-3, 0): v_F to < 1e-5 vs exact analytical derivative
        double kx1 = kpts[3u], ky1 = kpts[4u];
        double dk = 1e-6;
        double ep = t_hop * sqrt(3.0 + 2.0 * cos((kx1 + dk) * a1x + ky1 * a1y) +
                                 2.0 * cos((kx1 + dk) * a2x + ky1 * a2y) +
                                 2.0 * cos((kx1 + dk) * (a1x - a2x) + ky1 * (a1y - a2y)));
        double em = t_hop * sqrt(3.0 + 2.0 * cos((kx1 - dk) * a1x + ky1 * a1y) +
                                 2.0 * cos((kx1 - dk) * a2x + ky1 * a2y) +
                                 2.0 * cos((kx1 - dk) * (a1x - a2x) + ky1 * (a1y - a2y)));
        double fd_vx = (ep - em) / (2.0 * dk);
        CHECK(fabs((double)vel[1u * 6u + 3u] - fd_vx) < 1e-5);
    }

    // (b) Exact 3D Simple-Cubic Tight-Binding Dispersion
    {
        float rvecs[18] = {
            1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1
        };
        float hr[12];
        for (int r = 0; r < 6; r++) { hr[2 * r] = -1.25f; hr[2 * r + 1] = 0.0f; }
        float kpts[30 * 3], ev[30], vel[30 * 3];
        uint64_t seed = 19102ull;
        for (int k = 0; k < 30; k++) {
            kpts[3 * k + 0] = (float)(CM_T_TWO_PI * rng_u01(&seed));
            kpts[3 * k + 1] = (float)(CM_T_TWO_PI * rng_u01(&seed));
            kpts[3 * k + 2] = (float)(CM_T_TWO_PI * rng_u01(&seed));
        }
        bm_condmat_bands_params par = bm_condmat_bands_params_default(30u, 1u, 6u);
        CHECK(bm_cpu_condmat_bands_f32(kpts, rvecs, hr, ev, vel, NULL, &par, NULL) == BM_OK);
        for (int k = 0; k < 30; k++) {
            double kx = kpts[3 * k], ky = kpts[3 * k + 1], kz = kpts[3 * k + 2];
            double e_ex = -2.5 * (cos(kx) + cos(ky) + cos(kz));
            CHECK(fabs((double)ev[k] - e_ex) < 1e-5);
            CHECK(fabs((double)vel[3 * k + 0] - 2.5 * sin(kx)) < 1e-5);
            CHECK(fabs((double)vel[3 * k + 1] - 2.5 * sin(ky)) < 1e-5);
            CHECK(fabs((double)vel[3 * k + 2] - 2.5 * sin(kz)) < 1e-5);
        }
    }

    // (c) Multi-orbital M = 16 Hermitian Orthonormality, Hellmann-Feynman vs FD, & 1T == 10T
    {
        const uint32_t nk = 48u, m = 16u, nr = 5u;
        float rvecs[15] = {0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0};
        float *hr = (float *)calloc(nr * m * m * 2u, sizeof(float));
        uint64_t seed = 19103ull;
        // R0: Hermitian on-site with distinct diagonal to avoid degeneracy
        for (uint32_t i = 0u; i < m; i++) {
            hr[(i * m + i) * 2u] = -2.0f + 0.31f * (float)i;
            for (uint32_t j = i + 1u; j < m; j++) {
                float re = (float)(0.2 * (rng_u01(&seed) - 0.5));
                float im = (float)(0.2 * (rng_u01(&seed) - 0.5));
                hr[(i * m + j) * 2u + 0u] = re;
                hr[(i * m + j) * 2u + 1u] = im;
                hr[(j * m + i) * 2u + 0u] = re;
                hr[(j * m + i) * 2u + 1u] = -im;
            }
        }
        // Conjugate pairs (R1, R2) and (R3, R4)
        for (uint32_t pair = 0u; pair < 2u; pair++) {
            uint32_t rp = 1u + 2u * pair, rm = 2u + 2u * pair;
            for (uint32_t i = 0u; i < m; i++) {
                for (uint32_t j = 0u; j < m; j++) {
                    float re = (float)(0.18 * (rng_u01(&seed) - 0.5));
                    float im = (float)(0.18 * (rng_u01(&seed) - 0.5));
                    hr[(rp * m * m + i * m + j) * 2u + 0u] = re;
                    hr[(rp * m * m + i * m + j) * 2u + 1u] = im;
                    hr[(rm * m * m + j * m + i) * 2u + 0u] = re;
                    hr[(rm * m * m + j * m + i) * 2u + 1u] = -im;
                }
            }
        }
        float *kpts = (float *)malloc(nk * 3u * sizeof(float));
        for (uint32_t k = 0u; k < nk; k++) {
            kpts[3u * k + 0u] = (float)(CM_T_TWO_PI * rng_u01(&seed));
            kpts[3u * k + 1u] = (float)(CM_T_TWO_PI * rng_u01(&seed));
            kpts[3u * k + 2u] = (float)(CM_T_TWO_PI * rng_u01(&seed));
        }
        float *ev1 = (float *)malloc(nk * m * sizeof(float));
        float *vl1 = (float *)malloc(nk * m * 3u * sizeof(float));
        float *ec1 = (float *)malloc(nk * m * m * 2u * sizeof(float));
        float *ev10 = (float *)malloc(nk * m * sizeof(float));
        float *vl10 = (float *)malloc(nk * m * 3u * sizeof(float));
        float *ec10 = (float *)malloc(nk * m * m * 2u * sizeof(float));

        bm_condmat_bands_params par = bm_condmat_bands_params_default(nk, m, nr);
        par.threads = 1u;
        CHECK(bm_cpu_condmat_bands_f32(kpts, rvecs, hr, ev1, vl1, ec1, &par, NULL) == BM_OK);
        par.threads = 10u;
        CHECK(bm_cpu_condmat_bands_f32(kpts, rvecs, hr, ev10, vl10, ec10, &par, NULL) == BM_OK);
        CHECK(max_abs_diff(ev1, ev10, nk * m) == 0.0);
        CHECK(max_abs_diff(vl1, vl10, nk * m * 3u) == 0.0);
        CHECK(max_abs_diff(ec1, ec10, nk * m * m * 2u) == 0.0);

        // Check U^dag U = I to < 1e-5
        double max_orth = 0.0;
        for (uint32_t k = 0u; k < 4u; k++) {
            const float *uk = ec1 + (size_t)k * m * m * 2u;
            for (uint32_t a = 0u; a < m; a++) {
                for (uint32_t b = 0u; b < m; b++) {
                    double sr = 0.0, si = 0.0;
                    for (uint32_t o = 0u; o < m; o++) {
                        double ar = uk[(a * m + o) * 2u + 0u];
                        double ai = uk[(a * m + o) * 2u + 1u];
                        double br = uk[(b * m + o) * 2u + 0u];
                        double bi = uk[(b * m + o) * 2u + 1u];
                        sr += ar * br + ai * bi;
                        si += ar * bi - ai * br;
                    }
                    double err = hypot(sr - (a == b ? 1.0 : 0.0), si);
                    if (err > max_orth) max_orth = err;
                }
            }
        }
        CHECK(max_orth < 1e-5);

        // Centered finite-difference check of Hellmann-Feynman v_x, v_y
        float kp_fd[6] = {kpts[0] + 1e-3f, kpts[1], kpts[2],
                          kpts[0] - 1e-3f, kpts[1], kpts[2]};
        float ev_fd[64];
        bm_condmat_bands_params pfd = bm_condmat_bands_params_default(2u, m, nr);
        CHECK(bm_cpu_condmat_bands_f32(kp_fd, rvecs, hr, ev_fd, NULL, NULL, &pfd, NULL) == BM_OK);
        double max_fd_err = 0.0;
        for (uint32_t n = 0u; n < m; n++) {
            double fd = ((double)ev_fd[n] - (double)ev_fd[m + n]) / 2e-3;
            double d = fabs(fd - (double)vl1[3u * n + 0u]);
            if (d > max_fd_err) max_fd_err = d;
        }
        CHECK(max_fd_err < 1e-4);

        free(hr); free(kpts); free(ev1); free(vl1); free(ec1);
        free(ev10); free(vl10); free(ec10);
    }
}

// ---------------------------------------------------------------------------
// 3. Pillar 2: Fukui-Hatsugai QWZ, Haldane, Gauge Invariance & Band Sum Zero
// ---------------------------------------------------------------------------

static void test_chern_physics(void)
{
    // (a) Exact QWZ 2-Band Chern Insulator Topological Phase Diagram + Gauge Invariance
    {
        const float masses[6] = {-3.0f, -1.0f, -0.5f, 0.5f, 1.0f, 3.0f};
        const double expected[6] = {0.0, -1.0, -1.0, 1.0, 1.0, 0.0};
        float rvecs[10];
        float hr[6u * 5u * 8u];
        for (int s = 0; s < 6; s++) fill_qwz_model(rvecs, hr + s * 40, masses[s]);

        const uint32_t nx = 24u, ny = 24u;
        bm_condmat_chern_params par = bm_condmat_chern_params_default(6u, nx, ny, 2u, 5u, 1u);
        float chern0[6], berry0[6u * 24u * 24u], wilson0[6u * 24u];
        bm_condmat_info info;
        CHECK(bm_cpu_condmat_chern_f32(rvecs, hr, NULL, chern0, berry0, wilson0, &par, &info) == BM_OK);
        for (int s = 0; s < 6; s++) {
            CHECK(fabs((double)chern0[s] - expected[s]) < 1e-6);
        }
        CHECK(info.counts[0] == 4u);

        // Sum-over-all-bands zero Chern number: band 0 + band 1 == 0
        bm_condmat_chern_params par_hi = par;
        par_hi.band_start = 1u;
        float chern_hi[6];
        CHECK(bm_cpu_condmat_chern_f32(rvecs, hr, NULL, chern_hi, NULL, NULL, &par_hi, NULL) == BM_OK);
        for (int s = 0; s < 6; s++) {
            CHECK(fabs((double)chern0[s] + (double)chern_hi[s]) < 1e-6);
        }

        // Exact U(1) gauge invariance under random state phase rotations
        float gauge[6u * 24u * 24u];
        uint64_t seed = 19104ull;
        for (size_t i = 0u; i < 6u * nx * ny; i++) {
            gauge[i] = (float)((2.0 * rng_u01(&seed) - 1.0) * CM_T_PI);
        }
        float chern_g[6], berry_g[6u * 24u * 24u], wilson_g[6u * 24u];
        CHECK(bm_cpu_condmat_chern_f32(rvecs, hr, gauge, chern_g, berry_g, wilson_g, &par, NULL) == BM_OK);
        CHECK(max_abs_diff(chern0, chern_g, 6u) < 1e-6);
        CHECK(max_abs_diff(berry0, berry_g, 6u * nx * ny) < 1e-6);
        double max_wdiff = 0.0;
        for (size_t i = 0u; i < 6u * ny; i++) {
            double d = fabs(atan2(sin((double)wilson0[i] - (double)wilson_g[i]),
                                  cos((double)wilson0[i] - (double)wilson_g[i])));
            if (d > max_wdiff) max_wdiff = d;
        }
        CHECK(max_wdiff < 1e-5);
    }

    // (b) Exact Haldane Honeycomb Model Topological Phase Boundary |M/t2| = 3*sqrt(3)*|sin(phi)|
    {
        const float t1 = 1.0f, t2 = 0.25f;
        const float phi_p = (float)(0.5 * CM_T_PI); // boundary |M/t2| = 5.19615
        const float m_ratios[5] = {6.5f, 2.0f, 0.0f, -2.0f, -6.5f};
        float rvecs[14], hr[6u * 7u * 8u];
        for (int s = 0; s < 5; s++) {
            fill_haldane_model(rvecs, hr + s * 56, t1, t2, phi_p, m_ratios[s] * t2);
        }
        // 6th sweep: flip phi -> -pi/2 at M = 0 => Chern sign inverts!
        fill_haldane_model(rvecs, hr + 5 * 56, t1, t2, -phi_p, 0.0f);
        bm_condmat_chern_params par = bm_condmat_chern_params_default(6u, 24u, 24u, 2u, 7u, 1u);
        float ch[6];
        CHECK(bm_cpu_condmat_chern_f32(rvecs, hr, NULL, ch, NULL, NULL, &par, NULL) == BM_OK);
        CHECK(fabs((double)ch[0]) < 1e-6);
        CHECK(fabs(fabs((double)ch[1]) - 1.0) < 1e-6);
        CHECK(fabs((double)ch[1] - (double)ch[2]) < 1e-6);
        CHECK(fabs((double)ch[1] - (double)ch[3]) < 1e-6);
        CHECK(fabs((double)ch[4]) < 1e-6);
        CHECK(fabs((double)ch[5] + (double)ch[2]) < 1e-6); // opposite sign for -phi
    }

    // (c) Non-Abelian U(2) 4-band stacked QWZ (m1=+1, m2=+1 -> C_tot = +2; m1=+1, m2=-1 -> 0)
    {
        float rv[10], q_p[40], q_m[40];
        fill_qwz_model(rv, q_p, 1.0f);
        fill_qwz_model(rv, q_m, -1.0f);
        // 4x4 block-diagonal with small inter-layer coupling (preserves gap & Chern sum)
        float hr4[2u * 5u * 16u * 2u];
        memset(hr4, 0, sizeof hr4);
        for (int s = 0; s < 2; s++) {
            const float *b2 = (s == 0) ? q_p : q_m;
            for (int r = 0; r < 5; r++) {
                float *dst = hr4 + (s * 5 + r) * 32;
                const float *src1 = q_p + r * 8;
                const float *src2 = b2 + r * 8;
                for (int i = 0; i < 2; i++) {
                    for (int j = 0; j < 2; j++) {
                        // Top-left 2x2 (shifted down slightly to ensure bands 0,1 are occupied)
                        dst[(i * 4 + j) * 2 + 0] = src1[(i * 2 + j) * 2 + 0];
                        dst[(i * 4 + j) * 2 + 1] = src1[(i * 2 + j) * 2 + 1];
                        // Bottom-right 2x2
                        dst[((i + 2) * 4 + (j + 2)) * 2 + 0] = src2[(i * 2 + j) * 2 + 0];
                        dst[((i + 2) * 4 + (j + 2)) * 2 + 1] = src2[(i * 2 + j) * 2 + 1];
                    }
                }
                if (r == 0) {
                    // Weak Hermitian coupling between blocks so non-Abelian U(2) is non-trivial
                    dst[(0 * 4 + 2) * 2 + 0] = 0.08f;
                    dst[(2 * 4 + 0) * 2 + 0] = 0.08f;
                    dst[(1 * 4 + 3) * 2 + 1] = 0.05f;
                    dst[(3 * 4 + 1) * 2 + 1] = -0.05f;
                }
            }
        }
        bm_condmat_chern_params par = bm_condmat_chern_params_default(2u, 20u, 20u, 4u, 5u, 2u);
        float ch[2], ch_top[2];
        CHECK(bm_cpu_condmat_chern_f32(rv, hr4, NULL, ch, NULL, NULL, &par, NULL) == BM_OK);
        CHECK(fabs((double)ch[0] - 2.0) < 1e-5);
        CHECK(fabs((double)ch[1] - 0.0) < 1e-5);
        par.band_start = 2u;
        CHECK(bm_cpu_condmat_chern_f32(rv, hr4, NULL, ch_top, NULL, NULL, &par, NULL) == BM_OK);
        CHECK(fabs((double)ch[0] + (double)ch_top[0]) < 1e-5);
        CHECK(fabs((double)ch[1] + (double)ch_top[1]) < 1e-5);
    }
}

// ---------------------------------------------------------------------------
// 4. Pillar 3: KPM 1D Van Hove DOS, 2D Elliptic DOS, ED Parity & Kubo
// ---------------------------------------------------------------------------

static void test_kpm_physics(void)
{
    // (a) Exact Analytical 1D Tight-Binding Van Hove DOS + Total Normalization = 1
    {
        const uint32_t n = 16384u, nnz = 2u * n, m = 128u, r = 64u, ne = 512u;
        uint32_t *rp = (uint32_t *)malloc((n + 1u) * sizeof(uint32_t));
        uint32_t *ci = (uint32_t *)malloc(nnz * sizeof(uint32_t));
        float *vals = (float *)malloc(nnz * sizeof(float));
        float *vvals = (float *)malloc(nnz * sizeof(float));
        for (uint32_t i = 0u; i < n; i++) {
            rp[i] = 2u * i;
            ci[2u * i + 0u] = (i + 1u < n) ? (i + 1u) : 0u;
            ci[2u * i + 1u] = (i > 0u) ? (i - 1u) : (n - 1u);
            vals[2u * i + 0u] = -1.0f;
            vals[2u * i + 1u] = -1.0f;
            // Velocity V_ij = (x_j - x_i) H_ij: +1 * (-1) = -1 for right, +1 for left
            vvals[2u * i + 0u] = -1.0f;
            vvals[2u * i + 1u] = 1.0f;
        }
        rp[n] = nnz;

        float *energies = (float *)malloc(ne * sizeof(float));
        float *dos = (float *)malloc(ne * sizeof(float));
        float *cond = (float *)malloc(ne * sizeof(float));
        float mom1[128], mom10[128];
        const double e_lo = -2.20, e_hi = 2.20;
        const double de = (e_hi - e_lo) / (double)ne;
        for (uint32_t k = 0u; k < ne; k++) {
            energies[k] = (float)(e_lo + ((double)k + 0.5) * de);
        }

        bm_condmat_kpm_params par =
            bm_condmat_kpm_params_default(n, nnz, m, r, ne, 2.25f, 0.0f, 19105ull);
        par.threads = 1u;
        CHECK(bm_cpu_condmat_kpm_f32(rp, ci, vals, NULL, energies, mom1, dos, NULL, &par, NULL) == BM_OK);
        par.threads = 10u;
        CHECK(bm_cpu_condmat_kpm_f32(rp, ci, vals, NULL, energies, mom10, dos, NULL, &par, NULL) == BM_OK);
        CHECK(max_abs_diff(mom1, mom10, m) < 1e-5);
        CHECK(fabs((double)mom1[0] - 1.0) < 1e-6);

        // Total spectral normalization integral rho(E) dE == 1 to < 1e-3
        double norm = 0.0;
        for (uint32_t k = 0u; k < ne; k++) norm += (double)dos[k] * de;
        CHECK(fabs(norm - 1.0) < 1e-3);

        // Compare against exact 1D Van Hove DOS 1 / (pi * sqrt(4 - E^2)) in interior |E| <= 1.5
        double max_rel = 0.0;
        for (uint32_t k = 0u; k < ne; k++) {
            double e = energies[k];
            if (fabs(e) <= 1.5) {
                double ex = 1.0 / (CM_T_PI * sqrt(4.0 - e * e));
                double rel = fabs((double)dos[k] - ex) / ex;
                if (rel > max_rel) max_rel = rel;
            }
        }
        CHECK(max_rel < 0.025);

        // Kubo-Greenwood conductivity on 1D chain: positive peak at DC E = E_F = 0
        bm_condmat_kpm_params pk =
            bm_condmat_kpm_params_default(n, nnz, 64u, 8u, ne, 2.25f, 0.0f, 19105ull);
        pk.e_fermi = 0.0f;
        CHECK(bm_cpu_condmat_kpm_f32(rp, ci, vals, vvals, energies, mom1, dos, cond, &pk, NULL) == BM_OK);
        // DC peak near E = 0 should be strongly positive and finite
        CHECK(isfinite(cond[ne / 2u]) && cond[ne / 2u] > 0.1f);

        // Lorentz kernel test
        par.kernel = BM_CONDMAT_KPM_LORENTZ;
        par.lorentz_lambda = 4.0f;
        CHECK(bm_cpu_condmat_kpm_f32(rp, ci, vals, NULL, energies, mom1, dos, NULL, &par, NULL) == BM_OK);
        double norm_l = 0.0;
        for (uint32_t k = 0u; k < ne; k++) norm_l += (double)dos[k] * de;
        CHECK(fabs(norm_l - 1.0) < 0.02);

        free(rp); free(ci); free(vals); free(vvals);
        free(energies); free(dos); free(cond);
    }

    // (b) Exact 2D Square-Lattice Tight-Binding Complete Elliptic Integral DOS
    {
        const uint32_t lx = 128u, ly = 128u, n = lx * ly, nnz = 4u * n;
        uint32_t *rp = (uint32_t *)malloc((n + 1u) * sizeof(uint32_t));
        uint32_t *ci = (uint32_t *)malloc(nnz * sizeof(uint32_t));
        float *vals = (float *)malloc(nnz * sizeof(float));
        for (uint32_t y = 0u; y < ly; y++) {
            for (uint32_t x = 0u; x < lx; x++) {
                uint32_t i = y * lx + x;
                rp[i] = 4u * i;
                ci[4u * i + 0u] = y * lx + ((x + 1u) % lx);
                ci[4u * i + 1u] = y * lx + ((x + lx - 1u) % lx);
                ci[4u * i + 2u] = ((y + 1u) % ly) * lx + x;
                ci[4u * i + 3u] = ((y + ly - 1u) % ly) * lx + x;
                vals[4u * i + 0u] = -1.0f;
                vals[4u * i + 1u] = -1.0f;
                vals[4u * i + 2u] = -1.0f;
                vals[4u * i + 3u] = -1.0f;
            }
        }
        rp[n] = nnz;
        float en[8] = {-3.0f, -2.2f, -1.4f, -0.8f, 0.8f, 1.4f, 2.2f, 3.0f};
        float dos[8], mom[128];
        bm_condmat_kpm_params par =
            bm_condmat_kpm_params_default(n, nnz, 128u, 64u, 8u, 4.3f, 0.0f, 19106ull);
        CHECK(bm_cpu_condmat_kpm_f32(rp, ci, vals, NULL, en, mom, dos, NULL, &par, NULL) == BM_OK);
        for (int k = 0; k < 8; k++) {
            double e = en[k];
            double kk = sqrt(fmax(0.0, 1.0 - (e / 4.0) * (e / 4.0)));
            double ex = elliptic_k_d(kk) / (2.0 * CM_T_PI * CM_T_PI);
            CHECK(fabs((double)dos[k] - ex) / ex < 0.03);
        }
        free(rp); free(ci); free(vals);
    }

    // (c) Exact Diagonalization (ED) Parity on Finite Disordered Lattice (N = 24)
    {
        const uint32_t n = 24u, nnz = 3u * n;
        uint32_t rp[25], ci[72];
        float vals[72];
        uint64_t seed = 19107ull;
        // Build disordered 1D ring with on-site potentials + NN hopping
        float h_dense[24 * 24 * 2];
        memset(h_dense, 0, sizeof h_dense);
        for (uint32_t i = 0u; i < n; i++) {
            float on = (float)(1.2 * (rng_u01(&seed) - 0.5));
            uint32_t rgt = (i + 1u) % n, lft = (i + n - 1u) % n;
            rp[i] = 3u * i;
            ci[3u * i + 0u] = i;   vals[3u * i + 0u] = on;
            ci[3u * i + 1u] = rgt; vals[3u * i + 1u] = -1.0f;
            ci[3u * i + 2u] = lft; vals[3u * i + 2u] = -1.0f;
            h_dense[(i * n + i) * 2u] = on;
            h_dense[(i * n + rgt) * 2u] = -1.0f;
            h_dense[(i * n + lft) * 2u] = -1.0f;
        }
        rp[n] = nnz;
        // Exact eigenvalues via Pillar 1 at k=0
        float k0[3] = {0, 0, 0}, r0[3] = {0, 0, 0}, ed_evals[24];
        bm_condmat_bands_params pb = bm_condmat_bands_params_default(1u, n, 1u);
        CHECK(bm_cpu_condmat_bands_f32(k0, r0, h_dense, ed_evals, NULL, NULL, &pb, NULL) == BM_OK);

        // Compute exact Chebyshev moments from ED eigenvalues: mu_n = (1/N) sum T_n(E_j / a)
        const uint32_t m = 64u;
        const double a = 3.2;
        double mu_ed[64] = {0};
        for (uint32_t j = 0u; j < n; j++) {
            double x = (double)ed_evals[j] / a;
            double tm2 = 1.0, tm1 = x;
            mu_ed[0] += 1.0;
            mu_ed[1] += x;
            for (uint32_t k = 2u; k < m; k++) {
                double tn = 2.0 * x * tm1 - tm2;
                mu_ed[k] += tn;
                tm2 = tm1; tm1 = tn;
            }
        }
        for (uint32_t k = 0u; k < m; k++) mu_ed[k] /= (double)n;

        // Average KPM over 32 independent seeds x 64 vectors = 2048 Rademacher vectors
        double mu_avg[64] = {0};
        float mom[64];
        for (uint32_t s = 0u; s < 32u; s++) {
            bm_condmat_kpm_params pk =
                bm_condmat_kpm_params_default(n, nnz, m, 64u, 0u, (float)a, 0.0f, 191000ull + s);
            CHECK(bm_cpu_condmat_kpm_f32(rp, ci, vals, NULL, NULL, mom, NULL, NULL, &pk, NULL) == BM_OK);
            for (uint32_t k = 0u; k < m; k++) mu_avg[k] += (double)mom[k] / 32.0;
        }
        double max_ed_err = 0.0;
        for (uint32_t k = 0u; k < 16u; k++) {
            double d = fabs(mu_avg[k] - mu_ed[k]);
            if (d > max_ed_err) max_ed_err = d;
        }
        CHECK(max_ed_err < 0.015);
        CHECK(fabs(mu_avg[0] - 1.0) < 1e-6);
    }
}

// ---------------------------------------------------------------------------
// 5. Pillar 4: NEGF Quantized Plateaus, Breit-Wigner Peak, Unitarity, Onsager
// ---------------------------------------------------------------------------

static void test_negf_physics(void)
{
    // (a) Exact Quantized Ballistic Conductance Plateaus T(E) = N_open(E) in {0..4}
    {
        const uint32_t w = 4u, nl = 6u;
        float h0[4 * 4 * 2] = {0}, v0[4 * 4 * 2] = {0};
        for (uint32_t i = 0u; i < w; i++) {
            v0[(i * w + i) * 2u] = -1.0f;
            if (i + 1u < w) {
                h0[(i * w + (i + 1u)) * 2u] = -1.0f;
                h0[((i + 1u) * w + i) * 2u] = -1.0f;
            }
        }
        float h_dev[6 * 4 * 4 * 2], v_dev[5 * 4 * 4 * 2];
        for (uint32_t l = 0u; l < nl; l++) memcpy(h_dev + l * 32u, h0, 32u * sizeof(float));
        for (uint32_t l = 0u; l + 1u < nl; l++) memcpy(v_dev + l * 32u, v0, 32u * sizeof(float));

        // Subband centers eps_m = -2 cos(pi * m / 5) = {-1.6180, -0.6180, +0.6180, +1.6180}
        // Each subband spans [eps_m - 2, eps_m + 2].
        // Plateaus:
        // E = -4.0 -> 0; E = -3.1 -> 1; E = -2.0 -> 2; E = -0.8 -> 3; E = 0.0 -> 4
        float energies[6] = {-4.0f, -3.1f, -2.0f, -0.8f, 0.0f, 3.1f};
        double expected[6] = {0.0, 1.0, 2.0, 3.0, 4.0, 1.0};
        float trans[6], ldos[6 * 6], refl[6];

        bm_condmat_negf_params par = bm_condmat_negf_params_default(6u, w, nl, 1e-6f);
        par.max_sr_iters = 40u;
        par.sr_tol = 1e-7f;
        CHECK(bm_cpu_condmat_negf_f32(energies, h0, v0, h0, v0, h_dev, v_dev, NULL,
                                      trans, ldos, refl, &par, NULL) == BM_OK);
        for (int k = 0; k < 6; k++) {
            CHECK(fabs((double)trans[k] - expected[k]) < 1e-4);
            CHECK(trans[k] >= -1e-5f && trans[k] <= (float)w + 1e-5f);
            // Unitarity T + R == N_ch
            CHECK(fabs((double)trans[k] + (double)refl[k] - (double)w) < 1e-3);
            for (uint32_t l = 0u; l < nl; l++) CHECK(ldos[k * nl + l] >= -1e-6f);
        }
    }

    // (b) Exact 1D Double-Barrier Resonant Tunneling Breit-Wigner Unity Peak T(E_res) == 1.0
    {
        const uint32_t w = 1u, nl = 3u;
        float h0[2] = {0.0f, 0.0f}, v0[2] = {-1.0f, 0.0f};
        // Particle-hole symmetric weak-hopping double barrier (t_b = 0.3 coupling central well
        // site l=1 to contact sites l=0, l=2): exact Breit-Wigner unity resonance T(0) = 1.00000
        // and symmetric sharp off-resonance suppression T(-0.5) == T(+0.5) < 0.1!
        float h_dev[3 * 2] = {0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 0.0f};
        float v_dev[2 * 2] = {-0.3f, 0.0f, -0.3f, 0.0f};
        float en[3] = {-0.5f, 0.0f, 0.5f};
        float tr[3], rf[3];
        bm_condmat_negf_params par = bm_condmat_negf_params_default(3u, w, nl, 1e-7f);
        par.max_sr_iters = 40u;
        CHECK(bm_cpu_condmat_negf_f32(en, h0, v0, h0, v0, h_dev, v_dev, NULL, tr, NULL, rf, &par, NULL) == BM_OK);
        CHECK(fabs((double)tr[1] - 1.0) < 1e-5);
        CHECK(tr[0] < 0.2f && tr[2] < 0.2f);
        CHECK(fabs((double)tr[0] - (double)tr[2]) < 1e-5);
    }

    // (c) Exact Onsager Reciprocity T_LR(E) == T_RL(E) for asymmetric disordered multi-channel device
    {
        const uint32_t w = 3u, nl = 4u, ne = 16u;
        float h0[3 * 3 * 2] = {0}, v0[3 * 3 * 2] = {0};
        for (uint32_t i = 0u; i < w; i++) {
            v0[(i * w + i) * 2u] = -1.0f;
            if (i + 1u < w) {
                h0[(i * w + i + 1u) * 2u] = -0.8f;
                h0[((i + 1u) * w + i) * 2u] = -0.8f;
            }
        }
        float h_fwd[4 * 18], v_fwd[3 * 18], h_rev[4 * 18], v_rev[3 * 18];
        uint64_t seed = 19108ull;
        for (uint32_t l = 0u; l < nl; l++) {
            float *hl = h_fwd + l * 18u;
            memset(hl, 0, 18u * sizeof(float));
            for (uint32_t i = 0u; i < w; i++) {
                hl[(i * w + i) * 2u] = (float)(1.2 * (rng_u01(&seed) - 0.5));
                for (uint32_t j = i + 1u; j < w; j++) {
                    float re = (float)(0.6 * (rng_u01(&seed) - 0.5));
                    hl[(i * w + j) * 2u] = re;
                    hl[(j * w + i) * 2u] = re;
                }
            }
            // Reverse layer order
            memcpy(h_rev + (nl - 1u - l) * 18u, hl, 18u * sizeof(float));
        }
        for (uint32_t l = 0u; l + 1u < nl; l++) {
            float *vl = v_fwd + l * 18u;
            float *vr = v_rev + (nl - 2u - l) * 18u;
            for (uint32_t i = 0u; i < w; i++) {
                for (uint32_t j = 0u; j < w; j++) {
                    float re = (float)(-0.8 - 0.2 * rng_u01(&seed));
                    vl[(i * w + j) * 2u + 0u] = re;
                    vl[(i * w + j) * 2u + 1u] = 0.0f;
                    // Transpose for reversed direction
                    vr[(j * w + i) * 2u + 0u] = re;
                    vr[(j * w + i) * 2u + 1u] = 0.0f;
                }
            }
        }
        float en[16], tr_lr[16], tr_rl[16];
        for (uint32_t k = 0u; k < ne; k++) en[k] = -1.8f + 0.24f * (float)k;
        bm_condmat_negf_params par = bm_condmat_negf_params_default(ne, w, nl, 1e-5f);
        CHECK(bm_cpu_condmat_negf_f32(en, h0, v0, h0, v0, h_fwd, v_fwd, NULL, tr_lr, NULL, NULL, &par, NULL) == BM_OK);
        CHECK(bm_cpu_condmat_negf_f32(en, h0, v0, h0, v0, h_rev, v_rev, NULL, tr_rl, NULL, NULL, &par, NULL) == BM_OK);
        CHECK(max_abs_diff(tr_lr, tr_rl, ne) < 1e-5);
    }
}

// ---------------------------------------------------------------------------
// 6. Pillar 5: Phonon 1D Diatomic Chain, Goldstone Mode, Dulong-Petit & Debye T^3
// ---------------------------------------------------------------------------

static void test_phonon_physics(void)
{
    // (a) Exact 1D Diatomic Chain Acoustic & Optical Branches + Goldstone Zero Mode
    {
        const double k_spr = 2.5, m1 = 1.0, m2 = 3.0;
        // R = {(0,0,0), (1,0,0), (-1,0,0)}
        // Phi(0) = [2K, -K; -K, 2K], Phi(+1) = [0, 0; -K, 0], Phi(-1) = [0, -K; 0, 0]
        float rvecs[9] = {0, 0, 0, 1, 0, 0, -1, 0, 0};
        float fc[3 * 4] = {
            (float)(2.0 * k_spr), (float)(-k_spr), (float)(-k_spr), (float)(2.0 * k_spr),
            0.0f, 0.0f, (float)(-k_spr), 0.0f,
            0.0f, (float)(-k_spr), 0.0f, 0.0f,
        };
        float masses[2] = {(float)m1, (float)m2};
        const uint32_t nq = 64u;
        float qpts[64 * 3], om[64 * 2], pol[64 * 8];
        for (uint32_t q = 0u; q < nq; q++) {
            qpts[3u * q + 0u] = (float)((CM_T_PI * (double)q) / (double)(nq - 1u));
            qpts[3u * q + 1u] = 0.0f;
            qpts[3u * q + 2u] = 0.0f;
        }
        float temps[3] = {0.5f, 1.0f, 1000.0f};
        float thermo[12];
        bm_condmat_phonon_params par = bm_condmat_phonon_params_default(nq, 2u, 1u, 3u, 3u);
        CHECK(bm_cpu_condmat_phonon_f32(qpts, rvecs, fc, masses, temps, om, pol, thermo, &par, NULL) == BM_OK);

        // Exact Goldstone zero mode at q = 0
        CHECK(fabs((double)om[0]) < 1e-6);
        double max_err = 0.0;
        for (uint32_t q = 0u; q < nq; q++) {
            double qa = qpts[3u * q];
            double inv_sum = (1.0 / m1) + (1.0 / m2);
            double s = sin(0.5 * qa);
            double disc = sqrt(fmax(0.0, inv_sum * inv_sum - (4.0 * s * s) / (m1 * m2)));
            double wm = sqrt(fmax(0.0, k_spr * (inv_sum - disc)));
            double wp = sqrt(fmax(0.0, k_spr * (inv_sum + disc)));
            double e0 = fabs((double)om[2u * q + 0u] - wm);
            double e1 = fabs((double)om[2u * q + 1u] - wp);
            if (e0 > max_err) max_err = e0;
            if (e1 > max_err) max_err = e1;
        }
        CHECK(max_err < 1e-5);
    }

    // (b) 3D Simple-Cubic Crystal: Goldstone, Dulong-Petit (3 N k_B), Debye T^3, S = -dF/dT
    {
        // 1 atom/cell, dof = 3, isotropic NN springs along +/-x, +/-y, +/-z
        // R = {0, +x, -x, +y, -y, +z, -z}
        float rvecs[7 * 3] = {
            0, 0, 0,  1, 0, 0,  -1, 0, 0,  0, 1, 0,  0, -1, 0,  0, 0, 1,  0, 0, -1
        };
        float fc[7 * 9];
        memset(fc, 0, sizeof fc);
        // On-site +2K along all 3 axes (perturbed intentionally to test ASR enforcement!)
        fc[0 * 9 + 0] = 6.2f; fc[0 * 9 + 4] = 6.2f; fc[0 * 9 + 8] = 6.2f;
        for (int r = 1; r <= 6; r++) {
            fc[r * 9 + 0] = -1.0f;
            fc[r * 9 + 4] = -1.0f;
            fc[r * 9 + 8] = -1.0f;
        }
        float masses[1] = {1.0f};
        // Check exact Goldstone at q = 0 even when fc(0) had ASR violation (6.2 vs 6.0)!
        float q0[3] = {0.0f, 0.0f, 0.0f}, om0[3];
        bm_condmat_phonon_params p0 = bm_condmat_phonon_params_default(1u, 1u, 3u, 7u, 0u);
        CHECK(bm_cpu_condmat_phonon_f32(q0, rvecs, fc, masses, NULL, om0, NULL, NULL, &p0, NULL) == BM_OK);
        CHECK(fabs((double)om0[0]) < 1e-6 && fabs((double)om0[1]) < 1e-6 && fabs((double)om0[2]) < 1e-6);

        // Dense shifted 16x16x16 Monkhorst-Pack mesh (4096 q-points, no exact q=0)
        const uint32_t g = 16u, nq = g * g * g;
        float *qpts = (float *)malloc(nq * 3u * sizeof(float));
        float *om = (float *)malloc(nq * 3u * sizeof(float));
        uint32_t qi = 0u;
        for (uint32_t iz = 0u; iz < g; iz++) {
            for (uint32_t iy = 0u; iy < g; iy++) {
                for (uint32_t ix = 0u; ix < g; ix++) {
                    qpts[3u * qi + 0u] = (float)(CM_T_TWO_PI * ((double)ix + 0.5) / (double)g);
                    qpts[3u * qi + 1u] = (float)(CM_T_TWO_PI * ((double)iy + 0.5) / (double)g);
                    qpts[3u * qi + 2u] = (float)(CM_T_TWO_PI * ((double)iz + 0.5) / (double)g);
                    qi++;
                }
            }
        }
        // Temps: low-T Debye pair (0.25, 0.50), S=-dF/dT triad (1.99, 2.00, 2.01), high-T Dulong-Petit (500.0)
        float temps[6] = {0.25f, 0.50f, 1.99f, 2.00f, 2.01f, 500.0f};
        float th[6 * 4];
        bm_condmat_phonon_params par = bm_condmat_phonon_params_default(nq, 1u, 3u, 7u, 6u);
        CHECK(bm_cpu_condmat_phonon_f32(qpts, rvecs, fc, masses, temps, om, NULL, th, &par, NULL) == BM_OK);

        // High-T Dulong-Petit: C_V -> 3 * N_atoms * k_B = 3.0 to < 1e-4
        CHECK(fabs((double)th[5 * 4 + 2] - 3.0) < 1e-4);
        // Exact S = -dF/dT identity at T = 2.00
        double fd_s = -((double)th[4 * 4 + 0] - (double)th[2 * 4 + 0]) / 0.02;
        CHECK(fabs((double)th[3 * 4 + 1] - fd_s) < 1e-4);
        // Exact U = F + T * S identity
        CHECK(fabs((double)th[3 * 4 + 3] - ((double)th[3 * 4 + 0] + 2.0 * (double)th[3 * 4 + 1])) < 1e-5);
        // Low-T Debye T^3 scaling: C_V(2T) / C_V(T) ~ 2^3 = 8.0 (within discrete-mesh band-curvature tolerance)
        double debye_ratio = (double)th[1 * 4 + 2] / (double)th[0 * 4 + 2];
        CHECK(debye_ratio > 6.5 && debye_ratio < 9.5);

        free(qpts); free(om);
    }
}

// ---------------------------------------------------------------------------
// 7. Pillar 6: BdG BCS Ratio 3.528, Particle-Hole Symmetry, T > Tc & Coherence
// ---------------------------------------------------------------------------

static void test_bdg_physics(void)
{
    // (a) Translationally invariant 32-site flat-DOS antiperiodic circulant lattice:
    //     exact uniform BCS gap, 2*Delta_0 / (k_B T_c) = 3.528, Nambu particle-hole
    //     symmetry, coherence normalization, and normal-state T > T_c
    const uint32_t ns = 32u, m = 2u * ns;
    double flat_e[16];
    for (uint32_t k = 0u; k < 16u; k++) {
        flat_e[k] = -1.0 + 2.0 * ((double)k + 0.5) / 16.0;
    }
    float h0[32 * 32];
    for (uint32_t i = 0u; i < ns; i++) {
        for (uint32_t j = 0u; j < ns; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < 16u; k++) {
                double ang = (CM_T_TWO_PI * ((double)k + 0.5) *
                              ((double)i - (double)j)) / (double)ns;
                s += flat_e[k] * cos(ang);
            }
            h0[i * ns + j] = (float)((2.0 / (double)ns) * s);
        }
    }

    // Weak-coupling flat-DOS BCS at U = 0.70 (Delta_0 ~ 0.11495, k_B T_c ~ 0.06515 -> 3.5287)
    const float u_pair = 0.70f;
    const uint32_t n_sw = 20u;
    float sweeps[20 * 4];
    sweeps[0] = 0.0f;   sweeps[1] = u_pair; sweeps[2] = 0.0f; sweeps[3] = 0.0f; // T = 0
    sweeps[4] = 0.5f;   sweeps[5] = u_pair; sweeps[6] = 0.0f; sweeps[7] = 0.0f; // T >> Tc (normal state)
    // Fine scan across [0.045, 0.085] bracketing T_c ~ 0.06515 cleanly on both sides
    for (uint32_t s = 2u; s < n_sw; s++) {
        float tk = 0.045f + (0.040f * (float)(s - 2u)) / (float)(n_sw - 3u);
        sweeps[4u * s + 0u] = tk;
        sweeps[4u * s + 1u] = u_pair;
        sweeps[4u * s + 2u] = 0.0f;
        sweeps[4u * s + 3u] = 0.0f;
    }
    float *dout = (float *)malloc(n_sw * ns * sizeof(float));
    float *evals = (float *)malloc(n_sw * m * sizeof(float));
    float *evecs = (float *)malloc(n_sw * m * m * sizeof(float));
    float *met = (float *)malloc(n_sw * 4u * sizeof(float));

    bm_condmat_bdg_params par = bm_condmat_bdg_params_default(n_sw, ns, 256u);
    par.tol = 1e-6f;
    par.anderson_m = 4u;
    CHECK(bm_cpu_condmat_bdg_f32(h0, sweeps, NULL, NULL, dout, evals, evecs, met, &par, NULL) == BM_OK);

    // T = 0 converged uniform gap Delta_0 across all 32 sites
    double delta0 = (double)met[0];
    CHECK(delta0 > 0.10 && delta0 < 0.15);
    CHECK(met[1] < 1e-6f && met[3] == 1.0f);
    for (uint32_t i = 0u; i < ns; i++) {
        CHECK(fabs((double)dout[i] - delta0) < 1e-5);
    }

    // Normal state T = 0.5 >> T_c: Delta == 0 to < 1e-6
    CHECK(met[4] < 1e-6f && met[7] == 1.0f);

    // Exact Nambu particle-hole spectral symmetry E_{2N-1-n} == -E_n to < 1e-5
    double max_ph = 0.0;
    for (uint32_t n = 0u; n < m; n++) {
        double d = fabs((double)evals[n] + (double)evals[m - 1u - n]);
        if (d > max_ph) max_ph = d;
    }
    CHECK(max_ph < 1e-5);

    // Exact Bogoliubov coherence normalization sum_i (u_ni^2 + v_ni^2) == 1 to < 1e-5
    double max_norm = 0.0;
    for (uint32_t n = 0u; n < m; n++) {
        double s2 = 0.0;
        for (uint32_t c = 0u; c < m; c++) {
            double v = evecs[(size_t)n * m + c];
            s2 += v * v;
        }
        double err = fabs(s2 - 1.0);
        if (err > max_norm) max_norm = err;
    }
    CHECK(max_norm < 1e-5);

    // Exact T_c via linearized Thouless criterion on the same 32-site flat-DOS spectrum
    double t_lo = 0.01, t_hi = 0.30;
    for (int bi = 0; bi < 60; bi++) {
        double tm = 0.5 * (t_lo + t_hi);
        double lhs = 0.0;
        for (uint32_t k = 0u; k < 16u; k++) {
            double xi = flat_e[k];
            double term = fabs(xi) < 1e-12 ? (1.0 / (4.0 * tm))
                                           : (tanh(xi / (2.0 * tm)) / (2.0 * xi));
            lhs += 2.0 * term;
        }
        lhs *= (double)u_pair / (double)ns;
        if (lhs > 1.0) t_lo = tm;
        else t_hi = tm;
    }
    double tc_exact = 0.5 * (t_lo + t_hi);
    double bcs_ratio = (2.0 * delta0) / tc_exact;
    CHECK(fabs(bcs_ratio - 3.528) < 1e-2);

    // Verify BdG sweep shows non-zero gap below T_c and vanishing gap above T_c
    int saw_sc = 0, saw_norm = 0;
    for (uint32_t s = 2u; s < n_sw; s++) {
        double tk = sweeps[4u * s];
        double dm = met[4u * s];
        if (tk < tc_exact - 0.004) {
            CHECK(dm > 0.01);
            saw_sc = 1;
        } else if (tk > tc_exact + 0.004) {
            CHECK(dm < 1e-4);
            saw_norm = 1;
        }
    }
    CHECK(saw_sc && saw_norm);

    free(dout); free(evals); free(evecs); free(met);
}

// ---------------------------------------------------------------------------
// 8. 4-Thread Concurrent CPU TSan Stress
// ---------------------------------------------------------------------------

typedef struct cpu_tsan_arg {
    int tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *raw)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)raw;
    for (int it = 0; it < 4; it++) {
        // Bands
        float kpts[12] = {0.1f, 0.2f, 0.3f, 0.4f, 0.5f, 0.6f, 0.7f, 0.8f, 0.9f, 1.0f, 1.1f, 1.2f};
        float rv3[6] = {0, 0, 0, 1, 0, 0};
        float hr[2 * 4 * 2] = {1, 0, 0.2f, 0, 0.2f, 0, -1, 0, 0, 0, -0.5f, 0, -0.5f, 0, 0, 0};
        float ev[8], vel[24];
        bm_condmat_bands_params pb = bm_condmat_bands_params_default(4u, 2u, 2u);
        pb.threads = 2u;
        if (bm_cpu_condmat_bands_f32(kpts, rv3, hr, ev, vel, NULL, &pb, NULL) != BM_OK) a->fails++;

        // Chern
        float rv2[10], qwz[40], ch[1];
        fill_qwz_model(rv2, qwz, 1.0f);
        bm_condmat_chern_params pc = bm_condmat_chern_params_default(1u, 10u, 10u, 2u, 5u, 1u);
        pc.threads = 2u;
        if (bm_cpu_condmat_chern_f32(rv2, qwz, NULL, ch, NULL, NULL, &pc, NULL) != BM_OK ||
            fabs((double)ch[0] - 1.0) > 1e-4) a->fails++;

        // BdG
        float h0[16] = {0, -1, 0, -1, -1, 0, -1, 0, 0, -1, 0, -1, -1, 0, -1, 0};
        float sw[4] = {0.1f, 2.0f, 0.0f, 0.0f}, dout[4];
        bm_condmat_bdg_params pd = bm_condmat_bdg_params_default(1u, 4u, 32u);
        pd.threads = 1u;
        if (bm_cpu_condmat_bdg_f32(h0, sw, NULL, NULL, dout, NULL, NULL, NULL, &pd, NULL) != BM_OK) a->fails++;
    }
    return NULL;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = i;
        args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }
}

// ---------------------------------------------------------------------------
// 9. Hardware GPU / HETERO / AUTO / _encode / Private / TSan Tests
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 64u ? bytes : 64u
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> alloc_private(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:bytes > 64u ? bytes : 64u
                            options:MTLResourceStorageModePrivate];
}

static inline bm_condmat_buf mbuf(id<MTLBuffer> b, size_t off)
{
    return (bm_condmat_buf){(__bridge void *)b, off};
}

static inline bm_condmat_buf mnull(void)
{
    return (bm_condmat_buf){NULL, 0u};
}

static int check_canaries(const uint8_t *raw, size_t off, size_t payload,
                          size_t total)
{
    for (size_t i = 0u; i < off; i++) {
        if (raw[i] != 0xA5u) return 0;
    }
    for (size_t i = off + payload; i < total; i++) {
        if (raw[i] != 0xA5u) return 0;
    }
    return 1;
}

static void test_hw_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_condmat *ctx_gpu = NULL, *ctx_het = NULL, *ctx_auto = NULL, *ctx_cpu = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_condmat_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CONDMAT_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_condmat_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CONDMAT_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_condmat_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CONDMAT_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_condmat_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CONDMAT_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK);
    if (!ctx_gpu || !ctx_het || !ctx_auto || !ctx_cpu) return;

    uint64_t seed = 19110ull;

    // (1) Pillar 1: Bands across M in {2, 8, 16, 24}
    const uint32_t m_list[4] = {2u, 8u, 16u, 24u};
    for (int mi = 0; mi < 4; mi++) {
        uint32_t nk = 96u, m = m_list[mi], nr = 5u;
        id<MTLBuffer> bk = alloc_shared(dev, nk * 3u * sizeof(float));
        id<MTLBuffer> br = alloc_shared(dev, nr * 3u * sizeof(float));
        id<MTLBuffer> bh = alloc_shared(dev, nr * m * m * 2u * sizeof(float));
        id<MTLBuffer> be_c = alloc_shared(dev, nk * m * sizeof(float));
        id<MTLBuffer> bv_c = alloc_shared(dev, nk * m * 3u * sizeof(float));
        id<MTLBuffer> bu_c = alloc_shared(dev, nk * m * m * 2u * sizeof(float));
        id<MTLBuffer> be_g = alloc_shared(dev, nk * m * sizeof(float));
        id<MTLBuffer> bv_g = alloc_shared(dev, nk * m * 3u * sizeof(float));
        id<MTLBuffer> bu_g = alloc_shared(dev, nk * m * m * 2u * sizeof(float));

        float *kp = (float *)bk.contents;
        for (uint32_t i = 0u; i < nk * 3u; i++) kp[i] = (float)(CM_T_TWO_PI * rng_u01(&seed));
        float rv_init[15] = {0, 0, 0, 1, 0, 0, -1, 0, 0, 0, 1, 0, 0, -1, 0};
        memcpy(br.contents, rv_init, sizeof rv_init);
        float *hr = (float *)bh.contents;
        memset(hr, 0, nr * m * m * 2u * sizeof(float));
        for (uint32_t i = 0u; i < m; i++) {
            hr[(i * m + i) * 2u] = -1.5f + 0.27f * (float)i;
            for (uint32_t j = i + 1u; j < m; j++) {
                float re = (float)(0.15 * (rng_u01(&seed) - 0.5));
                float im = (float)(0.15 * (rng_u01(&seed) - 0.5));
                hr[(i * m + j) * 2u + 0u] = re; hr[(i * m + j) * 2u + 1u] = im;
                hr[(j * m + i) * 2u + 0u] = re; hr[(j * m + i) * 2u + 1u] = -im;
            }
        }
        for (uint32_t r = 1u; r < nr; r++) {
            for (uint32_t i = 0u; i < m * m; i++) {
                hr[(r * m * m + i) * 2u + 0u] = (float)(0.1 * (rng_u01(&seed) - 0.5));
                hr[(r * m * m + i) * 2u + 1u] = (float)(0.1 * (rng_u01(&seed) - 0.5));
            }
        }
        bm_condmat_bands_params par = bm_condmat_bands_params_default(nk, m, nr);
        bm_condmat_info info;
        CHECK(bm_gpu_condmat_bands_f32(ctx_cpu, mbuf(bk, 0), mbuf(br, 0), mbuf(bh, 0),
                                       mbuf(be_c, 0), mbuf(bv_c, 0), mbuf(bu_c, 0), &par, &info) == BM_OK);
        bm_gpu_condmat *ctxs[3] = {ctx_gpu, ctx_het, ctx_auto};
        for (int ci = 0; ci < 3; ci++) {
            memset(be_g.contents, 0, nk * m * sizeof(float));
            memset(bv_g.contents, 0, nk * m * 3u * sizeof(float));
            CHECK(bm_gpu_condmat_bands_f32(ctxs[ci], mbuf(bk, 0), mbuf(br, 0), mbuf(bh, 0),
                                           mbuf(be_g, 0), mbuf(bv_g, 0), mbuf(bu_g, 0), &par, &info) == BM_OK);
            CHECK(max_abs_diff((float *)be_c.contents, (float *)be_g.contents, nk * m) < 1e-5);
            CHECK(max_abs_diff((float *)bv_c.contents, (float *)bv_g.contents, nk * m * 3u) < 2e-5);
        }
    }

    // (2) Pillar 2: Chern across M = 2 (occ=1), M = 4 (occ=2), M = 10 (occ=2)
    {
        const uint32_t ns = 64u, nx = 16u, ny = 16u;
        id<MTLBuffer> br = alloc_shared(dev, 5u * 2u * sizeof(float));
        id<MTLBuffer> bh = alloc_shared(dev, ns * 5u * 4u * 2u * sizeof(float));
        id<MTLBuffer> bc_c = alloc_shared(dev, ns * sizeof(float));
        id<MTLBuffer> bb_c = alloc_shared(dev, ns * nx * ny * sizeof(float));
        id<MTLBuffer> bw_c = alloc_shared(dev, ns * ny * sizeof(float));
        id<MTLBuffer> bc_g = alloc_shared(dev, ns * sizeof(float));
        id<MTLBuffer> bb_g = alloc_shared(dev, ns * nx * ny * sizeof(float));
        id<MTLBuffer> bw_g = alloc_shared(dev, ns * ny * sizeof(float));
        for (uint32_t s = 0u; s < ns; s++) {
            float m_val = -2.5f + (5.0f * (float)s) / (float)(ns - 1u);
            if (fabsf(fabsf(m_val) - 2.0f) < 0.15f) m_val += 0.25f;
            if (fabsf(m_val) < 0.15f) m_val += 0.25f;
            fill_qwz_model((float *)br.contents, (float *)bh.contents + s * 40u, m_val);
        }
        bm_condmat_chern_params par = bm_condmat_chern_params_default(ns, nx, ny, 2u, 5u, 1u);
        CHECK(bm_gpu_condmat_chern_f32(ctx_cpu, mbuf(br, 0), mbuf(bh, 0), mnull(),
                                       mbuf(bc_c, 0), mbuf(bb_c, 0), mbuf(bw_c, 0), &par, NULL) == BM_OK);
        bm_gpu_condmat *ctxs[3] = {ctx_gpu, ctx_het, ctx_auto};
        for (int ci = 0; ci < 3; ci++) {
            bm_condmat_info info;
            CHECK(bm_gpu_condmat_chern_f32(ctxs[ci], mbuf(br, 0), mbuf(bh, 0), mnull(),
                                           mbuf(bc_g, 0), mbuf(bb_g, 0), mbuf(bw_g, 0), &par, &info) == BM_OK);
            CHECK(max_abs_diff((float *)bc_c.contents, (float *)bc_g.contents, ns) < 1e-5);
            CHECK(max_abs_diff((float *)bb_c.contents, (float *)bb_g.contents, ns * nx * ny) < 1e-5);
            {
                const float *wc = (const float *)bw_c.contents;
                const float *wg = (const float *)bw_g.contents;
                double mwd = 0.0;
                for (size_t wi = 0u; wi < (size_t)ns * ny; wi++) {
                    double d = fabs(atan2(sin((double)wc[wi] - (double)wg[wi]),
                                          cos((double)wc[wi] - (double)wg[wi])));
                    if (d > mwd) mwd = d;
                }
                CHECK(mwd < 1e-4);
            }
        }

        // Also test sg8 (M=4, occ=2) and sg16 (M=10, occ=2) tiers on GPU vs CPU
        const uint32_t m_tiers[2] = {4u, 10u};
        for (int ti = 0; ti < 2; ti++) {
            uint32_t mt = m_tiers[ti], nst = 4u, g = 8u;
            id<MTLBuffer> bht = alloc_shared(dev, nst * 5u * mt * mt * 2u * sizeof(float));
            id<MTLBuffer> bct_c = alloc_shared(dev, nst * sizeof(float));
            id<MTLBuffer> bct_g = alloc_shared(dev, nst * sizeof(float));
            float *ht = (float *)bht.contents;
            memset(ht, 0, nst * 5u * mt * mt * 2u * sizeof(float));
            float q_tmp[40];
            fill_qwz_model((float *)br.contents, q_tmp, 1.0f);
            for (uint32_t s = 0u; s < nst; s++) {
                for (uint32_t r = 0u; r < 5u; r++) {
                    float *dst = ht + (s * 5u + r) * mt * mt * 2u;
                    const float *src = q_tmp + r * 8u;
                    for (uint32_t i = 0u; i < 2u; i++)
                        for (uint32_t j = 0u; j < 2u; j++) {
                            dst[(i * mt + j) * 2u + 0u] = src[(i * 2u + j) * 2u + 0u];
                            dst[(i * mt + j) * 2u + 1u] = src[(i * 2u + j) * 2u + 1u];
                        }
                    if (r == 0u) {
                        for (uint32_t i = 2u; i < mt; i++) {
                            dst[(i * mt + i) * 2u] = 4.0f + 0.5f * (float)i;
                        }
                    }
                }
            }
            bm_condmat_chern_params pt = bm_condmat_chern_params_default(nst, g, g, mt, 5u, 1u);
            CHECK(bm_gpu_condmat_chern_f32(ctx_cpu, mbuf(br, 0), mbuf(bht, 0), mnull(),
                                           mbuf(bct_c, 0), mnull(), mnull(), &pt, NULL) == BM_OK);
            CHECK(bm_gpu_condmat_chern_f32(ctx_gpu, mbuf(br, 0), mbuf(bht, 0), mnull(),
                                           mbuf(bct_g, 0), mnull(), mnull(), &pt, NULL) == BM_OK);
            CHECK(max_abs_diff((float *)bct_c.contents, (float *)bct_g.contents, nst) < 1e-5);
        }
    }

    // (3) Pillar 3: KPM (R=3 scalar path + R=16 float4 path + Kubo conductivity + Lorentz)
    {
        const uint32_t n = 512u, nnz = 2u * n, m = 64u, ne = 16u;
        id<MTLBuffer> brp = alloc_shared(dev, (n + 1u) * sizeof(uint32_t));
        id<MTLBuffer> bci = alloc_shared(dev, nnz * sizeof(uint32_t));
        id<MTLBuffer> bva = alloc_shared(dev, nnz * sizeof(float));
        id<MTLBuffer> bvv = alloc_shared(dev, nnz * sizeof(float));
        id<MTLBuffer> ben = alloc_shared(dev, ne * sizeof(float));
        uint32_t *rp = (uint32_t *)brp.contents, *ci = (uint32_t *)bci.contents;
        float *va = (float *)bva.contents, *vv = (float *)bvv.contents, *en = (float *)ben.contents;
        for (uint32_t i = 0u; i < n; i++) {
            rp[i] = 2u * i;
            ci[2u * i + 0u] = (i + 1u) % n;
            ci[2u * i + 1u] = (i + n - 1u) % n;
            va[2u * i + 0u] = -1.0f; va[2u * i + 1u] = -1.0f;
            vv[2u * i + 0u] = -1.0f; vv[2u * i + 1u] = 1.0f;
        }
        rp[n] = nnz;
        for (uint32_t k = 0u; k < ne; k++) en[k] = -1.8f + (3.6f * (float)k) / (float)(ne - 1u);

        const uint32_t r_list[2] = {3u, 16u};
        for (int ri = 0; ri < 2; ri++) {
            id<MTLBuffer> bm_c = alloc_shared(dev, m * sizeof(float));
            id<MTLBuffer> bd_c = alloc_shared(dev, ne * sizeof(float));
            id<MTLBuffer> bk_c = alloc_shared(dev, ne * sizeof(float));
            id<MTLBuffer> bm_g = alloc_shared(dev, m * sizeof(float));
            id<MTLBuffer> bd_g = alloc_shared(dev, ne * sizeof(float));
            id<MTLBuffer> bk_g = alloc_shared(dev, ne * sizeof(float));
            bm_condmat_kpm_params par =
                bm_condmat_kpm_params_default(n, nnz, m, r_list[ri], ne, 2.25f, 0.0f, 19111ull);
            bm_condmat_info info;
            CHECK(bm_gpu_condmat_kpm_f32(ctx_cpu, mbuf(brp, 0), mbuf(bci, 0), mbuf(bva, 0),
                                         mbuf(bvv, 0), mbuf(ben, 0), mbuf(bm_c, 0),
                                         mbuf(bd_c, 0), mbuf(bk_c, 0), &par, &info) == BM_OK);
            CHECK(bm_gpu_condmat_kpm_f32(ctx_gpu, mbuf(brp, 0), mbuf(bci, 0), mbuf(bva, 0),
                                         mbuf(bvv, 0), mbuf(ben, 0), mbuf(bm_g, 0),
                                         mbuf(bd_g, 0), mbuf(bk_g, 0), &par, &info) == BM_OK);
            CHECK(max_abs_diff((float *)bm_c.contents, (float *)bm_g.contents, m) < 1e-5);
            CHECK(max_abs_diff((float *)bd_c.contents, (float *)bd_g.contents, ne) < 1e-5);
            CHECK(rel_l2_diff((float *)bk_c.contents, (float *)bk_g.contents, ne) < 1e-4);
        }
    }

    // (4) Pillar 4: NEGF across W = 4 (sg8) and W = 12 (sg16) with LDOS + Reflection + Disorder
    const uint32_t w_list[2] = {4u, 12u};
    for (int wi = 0; wi < 2; wi++) {
        uint32_t ne = 64u, w = w_list[wi], nl = 6u, ww2 = w * w * 2u;
        id<MTLBuffer> ben = alloc_shared(dev, ne * sizeof(float));
        id<MTLBuffer> bh0 = alloc_shared(dev, ww2 * sizeof(float));
        id<MTLBuffer> bv0 = alloc_shared(dev, ww2 * sizeof(float));
        id<MTLBuffer> bhd = alloc_shared(dev, nl * ww2 * sizeof(float));
        id<MTLBuffer> bvd = alloc_shared(dev, (nl - 1u) * ww2 * sizeof(float));
        id<MTLBuffer> bdi = alloc_shared(dev, ne * nl * w * sizeof(float));
        id<MTLBuffer> bt_c = alloc_shared(dev, ne * sizeof(float));
        id<MTLBuffer> bl_c = alloc_shared(dev, ne * nl * sizeof(float));
        id<MTLBuffer> br_c = alloc_shared(dev, ne * sizeof(float));
        id<MTLBuffer> bt_g = alloc_shared(dev, ne * sizeof(float));
        id<MTLBuffer> bl_g = alloc_shared(dev, ne * nl * sizeof(float));
        id<MTLBuffer> br_g = alloc_shared(dev, ne * sizeof(float));

        float *en = (float *)ben.contents;
        for (uint32_t k = 0u; k < ne; k++) en[k] = -3.0f + (6.0f * (float)k) / (float)(ne - 1u);
        float *h0 = (float *)bh0.contents, *v0 = (float *)bv0.contents;
        memset(h0, 0, ww2 * sizeof(float)); memset(v0, 0, ww2 * sizeof(float));
        for (uint32_t i = 0u; i < w; i++) {
            v0[(i * w + i) * 2u] = -1.0f;
            if (i + 1u < w) {
                h0[(i * w + i + 1u) * 2u] = -1.0f;
                h0[((i + 1u) * w + i) * 2u] = -1.0f;
            }
        }
        for (uint32_t l = 0u; l < nl; l++) memcpy((float *)bhd.contents + l * ww2, h0, ww2 * sizeof(float));
        for (uint32_t l = 0u; l + 1u < nl; l++) memcpy((float *)bvd.contents + l * ww2, v0, ww2 * sizeof(float));
        float *di = (float *)bdi.contents;
        for (uint32_t i = 0u; i < ne * nl * w; i++) di[i] = (float)(0.25 * (rng_u01(&seed) - 0.5));

        bm_condmat_negf_params par = bm_condmat_negf_params_default(ne, w, nl, 1e-4f);
        CHECK(bm_gpu_condmat_negf_f32(ctx_cpu, mbuf(ben, 0), mbuf(bh0, 0), mbuf(bv0, 0),
                                      mbuf(bh0, 0), mbuf(bv0, 0), mbuf(bhd, 0), mbuf(bvd, 0),
                                      mbuf(bdi, 0), mbuf(bt_c, 0), mbuf(bl_c, 0), mbuf(br_c, 0),
                                      &par, NULL) == BM_OK);
        bm_gpu_condmat *ctxs[3] = {ctx_gpu, ctx_het, ctx_auto};
        for (int ci = 0; ci < 3; ci++) {
            bm_condmat_info info;
            CHECK(bm_gpu_condmat_negf_f32(ctxs[ci], mbuf(ben, 0), mbuf(bh0, 0), mbuf(bv0, 0),
                                          mbuf(bh0, 0), mbuf(bv0, 0), mbuf(bhd, 0), mbuf(bvd, 0),
                                          mbuf(bdi, 0), mbuf(bt_g, 0), mbuf(bl_g, 0), mbuf(br_g, 0),
                                          &par, &info) == BM_OK);
            CHECK(rel_l2_diff((float *)bt_c.contents, (float *)bt_g.contents, ne) < 1e-4);
            CHECK(rel_l2_diff((float *)bl_c.contents, (float *)bl_g.contents, ne * nl) < 1e-4);
            CHECK(rel_l2_diff((float *)br_c.contents, (float *)br_g.contents, ne) < 1e-4);
        }
    }

    // (5) Pillar 5: Phonon across nm = 6 (sg8), nm = 12 (sg16), nm = 24 (sg32) + Thermo
    const uint32_t na_list[3] = {2u, 4u, 8u};
    for (int ni = 0; ni < 3; ni++) {
        uint32_t nq = 64u, na = na_list[ni], dof = 3u, nm = na * dof, nr = 3u, nt = 4u;
        id<MTLBuffer> bq = alloc_shared(dev, nq * 3u * sizeof(float));
        id<MTLBuffer> br = alloc_shared(dev, nr * 3u * sizeof(float));
        id<MTLBuffer> bf = alloc_shared(dev, nr * nm * nm * sizeof(float));
        id<MTLBuffer> bm = alloc_shared(dev, na * sizeof(float));
        id<MTLBuffer> bt = alloc_shared(dev, nt * sizeof(float));
        id<MTLBuffer> bo_c = alloc_shared(dev, nq * nm * sizeof(float));
        id<MTLBuffer> bp_c = alloc_shared(dev, nq * nm * nm * 2u * sizeof(float));
        id<MTLBuffer> bth_c = alloc_shared(dev, nt * 4u * sizeof(float));
        id<MTLBuffer> bo_g = alloc_shared(dev, nq * nm * sizeof(float));
        id<MTLBuffer> bp_g = alloc_shared(dev, nq * nm * nm * 2u * sizeof(float));
        id<MTLBuffer> bth_g = alloc_shared(dev, nt * 4u * sizeof(float));

        float *qp = (float *)bq.contents;
        for (uint32_t i = 0u; i < nq * 3u; i++) {
            qp[i] = (float)(0.05 + (CM_T_TWO_PI - 0.10) * rng_u01(&seed));
        }
        float rv_init[9] = {0, 0, 0, 1, 0, 0, -1, 0, 0};
        memcpy(br.contents, rv_init, sizeof rv_init);
        float *fc = (float *)bf.contents;
        memset(fc, 0, nr * nm * nm * sizeof(float));
        for (uint32_t i = 0u; i < nm; i++) {
            fc[i * nm + i] = 4.0f;
            uint32_t j = (i + dof) % nm;
            fc[i * nm + j] = -1.0f; fc[j * nm + i] = -1.0f;
            fc[1u * nm * nm + i * nm + j] = -1.0f;
            fc[2u * nm * nm + j * nm + i] = -1.0f;
        }
        float *ms = (float *)bm.contents;
        for (uint32_t a = 0u; a < na; a++) ms[a] = 1.0f + 0.35f * (float)a;
        float tv[4] = {0.5f, 1.5f, 5.0f, 50.0f};
        memcpy(bt.contents, tv, sizeof tv);

        bm_condmat_phonon_params par = bm_condmat_phonon_params_default(nq, na, dof, nr, nt);
        CHECK(bm_gpu_condmat_phonon_f32(ctx_cpu, mbuf(bq, 0), mbuf(br, 0), mbuf(bf, 0),
                                        mbuf(bm, 0), mbuf(bt, 0), mbuf(bo_c, 0),
                                        mbuf(bp_c, 0), mbuf(bth_c, 0), &par, NULL) == BM_OK);
        bm_gpu_condmat *ctxs[3] = {ctx_gpu, ctx_het, ctx_auto};
        for (int ci = 0; ci < 3; ci++) {
            bm_condmat_info info;
            CHECK(bm_gpu_condmat_phonon_f32(ctxs[ci], mbuf(bq, 0), mbuf(br, 0), mbuf(bf, 0),
                                            mbuf(bm, 0), mbuf(bt, 0), mbuf(bo_g, 0),
                                            mbuf(bp_g, 0), mbuf(bth_g, 0), &par, &info) == BM_OK);
            CHECK(max_abs_diff((float *)bo_c.contents, (float *)bo_g.contents, nq * nm) < 5e-5);
            {
                const float *oc = (const float *)bo_c.contents;
                const float *og = (const float *)bo_g.contents;
                double mxw2 = 0.0;
                for (size_t k = 0u; k < (size_t)nq * nm; k++) {
                    double d2 = fabs((double)oc[k] * (double)oc[k] -
                                     (double)og[k] * (double)og[k]);
                    if (d2 > mxw2) mxw2 = d2;
                }
                CHECK(mxw2 < 1e-5);
            }
            CHECK(rel_l2_diff((float *)bth_c.contents, (float *)bth_g.contents, nt * 4u) < 1e-5);
        }
    }

    // (6) Pillar 6: BdG across ns = 12 (sg32) and ns = 24 (tg64)
    const uint32_t ns_list[2] = {12u, 24u};
    for (int si = 0; si < 2; si++) {
        uint32_t nb = 32u, ns = ns_list[si], m = 2u * ns;
        id<MTLBuffer> bh0 = alloc_shared(dev, ns * ns * sizeof(float));
        id<MTLBuffer> bsw = alloc_shared(dev, nb * 4u * sizeof(float));
        id<MTLBuffer> bd_c = alloc_shared(dev, nb * ns * sizeof(float));
        id<MTLBuffer> be_c = alloc_shared(dev, nb * m * sizeof(float));
        id<MTLBuffer> bm_c = alloc_shared(dev, nb * 4u * sizeof(float));
        id<MTLBuffer> bd_g = alloc_shared(dev, nb * ns * sizeof(float));
        id<MTLBuffer> be_g = alloc_shared(dev, nb * m * sizeof(float));
        id<MTLBuffer> bm_g = alloc_shared(dev, nb * 4u * sizeof(float));

        float *h0 = (float *)bh0.contents;
        memset(h0, 0, ns * ns * sizeof(float));
        for (uint32_t i = 0u; i < ns; i++) {
            h0[i * ns + ((i + 1u) % ns)] = -1.0f;
            h0[i * ns + ((i + ns - 1u) % ns)] = -1.0f;
        }
        float *sw = (float *)bsw.contents;
        for (uint32_t s = 0u; s < nb; s++) {
            uint32_t ti = s % 8u;
            sw[4u * s + 0u] = (ti < 6u) ? (0.04f + 0.015f * (float)ti)
                                        : (0.30f + 0.05f * (float)(ti - 6u));
            sw[4u * s + 1u] = 1.8f + 0.1f * (float)(s / 8u);
            sw[4u * s + 2u] = -0.2f + 0.05f * (float)(s % 5u);
            sw[4u * s + 3u] = 0.0f;
        }
        bm_condmat_bdg_params par = bm_condmat_bdg_params_default(nb, ns, 128u);
        par.tol = 1e-6f;
        CHECK(bm_gpu_condmat_bdg_f32(ctx_cpu, mbuf(bh0, 0), mbuf(bsw, 0), mnull(), mnull(),
                                     mbuf(bd_c, 0), mbuf(be_c, 0), mnull(), mbuf(bm_c, 0),
                                     &par, NULL) == BM_OK);
        bm_gpu_condmat *ctxs[3] = {ctx_gpu, ctx_het, ctx_auto};
        for (int ci = 0; ci < 3; ci++) {
            bm_condmat_info info;
            CHECK(bm_gpu_condmat_bdg_f32(ctxs[ci], mbuf(bh0, 0), mbuf(bsw, 0), mnull(), mnull(),
                                         mbuf(bd_g, 0), mbuf(be_g, 0), mnull(), mbuf(bm_g, 0),
                                         &par, &info) == BM_OK);
            CHECK(max_abs_diff((float *)bd_c.contents, (float *)bd_g.contents, nb * ns) < 5e-5);
            CHECK(max_abs_diff((float *)be_c.contents, (float *)be_g.contents, nb * m) < 5e-5);
        }
    }

    bm_gpu_condmat_free(ctx_gpu);
    bm_gpu_condmat_free(ctx_het);
    bm_gpu_condmat_free(ctx_auto);
    bm_gpu_condmat_free(ctx_cpu);
}

static void test_hw_private_and_errors(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_condmat *ctxs[4] = {NULL};
    const bm_condmat_mode modes[4] = {
        BM_CONDMAT_AUTO, BM_CONDMAT_GPU, BM_CONDMAT_CPU, BM_CONDMAT_HETERO
    };
    char msg[256] = "";
    for (int i = 0; i < 4; i++) {
        CHECK(bm_gpu_condmat_create((__bridge void *)dev, (__bridge void *)q,
                                    modes[i], &ctxs[i], msg, sizeof msg) == BM_OK);
    }

    // Strict check_range BEFORE CPU dispatch (undersized / unaligned rejected even in CPU mode)
    {
        id<MTLBuffer> tiny = alloc_shared(dev, 8u);
        id<MTLBuffer> ok = alloc_shared(dev, 256u);
        bm_condmat_bands_params par = bm_condmat_bands_params_default(8u, 2u, 1u);
        CHECK(bm_gpu_condmat_bands_f32(ctxs[2], mbuf(tiny, 0), mbuf(ok, 0), mbuf(ok, 0),
                                       mbuf(ok, 0), mnull(), mnull(), &par, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_condmat_bands_f32(ctxs[2], mbuf(ok, 2u), mbuf(ok, 0), mbuf(ok, 0),
                                       mbuf(ok, 64u), mnull(), mnull(), &par, NULL) == BM_ERR_ARG);
    }

    // 4-mode MTLStorageModePrivate matrix (CPU & HETERO reject; GPU & AUTO accept!)
    {
        id<MTLBuffer> sh = alloc_shared(dev, 512u);
        memset(sh.contents, 0, 512u);
        id<MTLBuffer> pv = alloc_private(dev, 512u);
        // Zero-fill private buffer via blit
        id<MTLCommandBuffer> bcb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [bcb blitCommandEncoder];
        [bl copyFromBuffer:sh sourceOffset:0u toBuffer:pv destinationOffset:0u size:512u];
        [bl endEncoding];
        [bcb commit];
        [bcb waitUntilCompleted];

        // Bands with private output
        bm_condmat_bands_params pb = bm_condmat_bands_params_default(4u, 2u, 1u);
        CHECK(bm_gpu_condmat_bands_f32(ctxs[2], mbuf(sh, 0), mbuf(sh, 128), mbuf(sh, 256),
                                       mbuf(pv, 0), mnull(), mnull(), &pb, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_condmat_bands_f32(ctxs[3], mbuf(sh, 0), mbuf(sh, 128), mbuf(sh, 256),
                                       mbuf(pv, 0), mnull(), mnull(), &pb, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_condmat_bands_f32(ctxs[1], mbuf(sh, 0), mbuf(sh, 128), mbuf(sh, 256),
                                       mbuf(pv, 0), mnull(), mnull(), &pb, NULL) == BM_OK);
        CHECK(bm_gpu_condmat_bands_f32(ctxs[0], mbuf(sh, 0), mbuf(sh, 128), mbuf(sh, 256),
                                       mbuf(pv, 0), mnull(), mnull(), &pb, NULL) == BM_OK);
    }

    // GPU NONFINITE > RANGE with info == NULL + single-thread NaN zero-deadlock
    {
        id<MTLBuffer> bh0 = alloc_shared(dev, 16u * sizeof(float));
        id<MTLBuffer> bsw = alloc_shared(dev, 64u * 4u * sizeof(float));
        id<MTLBuffer> bdo = alloc_shared(dev, 64u * 4u * sizeof(float));
        memset(bh0.contents, 0, 16u * sizeof(float));
        float *sw = (float *)bsw.contents;
        for (int i = 0; i < 64; i++) {
            sw[4 * i + 0] = 0.1f; sw[4 * i + 1] = 1.5f; sw[4 * i + 2] = 0.0f; sw[4 * i + 3] = 0.0f;
        }
        sw[0] = -1.0f; // RANGE on sweep 0
        bm_condmat_bdg_params par = bm_condmat_bdg_params_default(64u, 4u, 16u);
        CHECK(bm_gpu_condmat_bdg_f32(ctxs[1], mbuf(bh0, 0), mbuf(bsw, 0), mnull(), mnull(),
                                     mbuf(bdo, 0), mnull(), mnull(), mnull(), &par, NULL) == BM_ERR_RANGE);
        sw[63 * 4 + 1] = NAN; // Single-thread NaN on last sweep -> NONFINITE beats RANGE, zero deadlock!
        CHECK(bm_gpu_condmat_bdg_f32(ctxs[1], mbuf(bh0, 0), mbuf(bsw, 0), mnull(), mnull(),
                                     mbuf(bdo, 0), mnull(), mnull(), mnull(), &par, NULL) == BM_ERR_NONFINITE);
    }

    for (int i = 0; i < 4; i++) bm_gpu_condmat_free(ctxs[i]);
}

static void test_hw_encode_single_cb(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_condmat *ctx = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_condmat_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CONDMAT_GPU, &ctx, msg, sizeof msg) == BM_OK);
    if (!ctx) return;

    const size_t off4 = 4u;
    const size_t sum_bytes = BM_CONDMAT_SUMMARY_WORDS * sizeof(uint32_t);
    const size_t pad = 32u;

    // Allocate all 6 pillar payloads + off4 canary-guarded outputs & summaries
    // 1. Bands (8 x 4, 2 rvecs)
    bm_condmat_bands_params p_b = bm_condmat_bands_params_default(8u, 4u, 2u);
    id<MTLBuffer> b1_k = alloc_shared(dev, off4 + 24u * 4u + pad);
    id<MTLBuffer> b1_r = alloc_shared(dev, off4 + 6u * 4u + pad);
    id<MTLBuffer> b1_h = alloc_shared(dev, off4 + 64u * 4u + pad);
    id<MTLBuffer> b1_e = alloc_shared(dev, off4 + 32u * 4u + pad);
    id<MTLBuffer> b1_s = alloc_shared(dev, off4 + sum_bytes + pad);
    memset(b1_k.contents, 0, b1_k.length); memset(b1_r.contents, 0, b1_r.length);
    memset(b1_h.contents, 0, b1_h.length);
    memset(b1_e.contents, 0xA5, b1_e.length); memset(b1_s.contents, 0xA5, b1_s.length);
    ((float *)((uint8_t *)b1_h.contents + off4))[0] = 1.0f;

    // 2. Chern (2 x 8 x 8, QWZ)
    bm_condmat_chern_params p_c = bm_condmat_chern_params_default(2u, 8u, 8u, 2u, 5u, 1u);
    id<MTLBuffer> b2_r = alloc_shared(dev, off4 + 10u * 4u + pad);
    id<MTLBuffer> b2_h = alloc_shared(dev, off4 + 80u * 4u + pad);
    id<MTLBuffer> b2_o = alloc_shared(dev, off4 + 2u * 4u + pad);
    id<MTLBuffer> b2_s = alloc_shared(dev, off4 + sum_bytes + pad);
    fill_qwz_model((float *)((uint8_t *)b2_r.contents + off4),
                   (float *)((uint8_t *)b2_h.contents + off4), 1.0f);
    fill_qwz_model((float *)((uint8_t *)b2_r.contents + off4),
                   (float *)((uint8_t *)b2_h.contents + off4) + 40u, -1.0f);
    memset(b2_o.contents, 0xA5, b2_o.length); memset(b2_s.contents, 0xA5, b2_s.length);

    // 3. KPM (32 sites, 16 moments, 4 vecs, 4 energies)
    bm_condmat_kpm_params p_k = bm_condmat_kpm_params_default(32u, 64u, 16u, 4u, 4u, 2.5f, 0.0f, 191ull);
    id<MTLBuffer> b3_rp = alloc_shared(dev, off4 + 33u * 4u + pad);
    id<MTLBuffer> b3_ci = alloc_shared(dev, off4 + 64u * 4u + pad);
    id<MTLBuffer> b3_va = alloc_shared(dev, off4 + 64u * 4u + pad);
    id<MTLBuffer> b3_en = alloc_shared(dev, off4 + 4u * 4u + pad);
    id<MTLBuffer> b3_mo = alloc_shared(dev, off4 + 16u * 4u + pad);
    id<MTLBuffer> b3_do = alloc_shared(dev, off4 + 4u * 4u + pad);
    id<MTLBuffer> b3_s = alloc_shared(dev, off4 + sum_bytes + pad);
    uint32_t *rp3 = (uint32_t *)((uint8_t *)b3_rp.contents + off4);
    uint32_t *ci3 = (uint32_t *)((uint8_t *)b3_ci.contents + off4);
    float *va3 = (float *)((uint8_t *)b3_va.contents + off4);
    float *en3 = (float *)((uint8_t *)b3_en.contents + off4);
    for (uint32_t i = 0u; i < 32u; i++) {
        rp3[i] = 2u * i;
        ci3[2u * i + 0u] = (i + 1u) % 32u; ci3[2u * i + 1u] = (i + 31u) % 32u;
        va3[2u * i + 0u] = -1.0f; va3[2u * i + 1u] = -1.0f;
    }
    rp3[32] = 64u;
    en3[0] = -1.0f; en3[1] = -0.3f; en3[2] = 0.3f; en3[3] = 1.0f;
    memset(b3_mo.contents, 0xA5, b3_mo.length);
    memset(b3_do.contents, 0xA5, b3_do.length);
    memset(b3_s.contents, 0xA5, b3_s.length);

    // 4. NEGF (4 energies, 2 channels, 2 layers)
    bm_condmat_negf_params p_n = bm_condmat_negf_params_default(4u, 2u, 2u, 1e-4f);
    id<MTLBuffer> b4_en = alloc_shared(dev, off4 + 4u * 4u + pad);
    id<MTLBuffer> b4_h0 = alloc_shared(dev, off4 + 8u * 4u + pad);
    id<MTLBuffer> b4_v0 = alloc_shared(dev, off4 + 8u * 4u + pad);
    id<MTLBuffer> b4_hd = alloc_shared(dev, off4 + 16u * 4u + pad);
    id<MTLBuffer> b4_vd = alloc_shared(dev, off4 + 8u * 4u + pad);
    id<MTLBuffer> b4_tr = alloc_shared(dev, off4 + 4u * 4u + pad);
    id<MTLBuffer> b4_s = alloc_shared(dev, off4 + sum_bytes + pad);
    memset(b4_h0.contents, 0, b4_h0.length); memset(b4_v0.contents, 0, b4_v0.length);
    memset(b4_hd.contents, 0, b4_hd.length); memset(b4_vd.contents, 0, b4_vd.length);
    float *en4 = (float *)((uint8_t *)b4_en.contents + off4);
    en4[0] = -1.0f; en4[1] = 0.0f; en4[2] = 0.5f; en4[3] = 1.0f;
    float *v4 = (float *)((uint8_t *)b4_v0.contents + off4);
    v4[0] = -1.0f; v4[6] = -1.0f;
    memcpy((uint8_t *)b4_vd.contents + off4, v4, 8u * 4u);
    memset(b4_tr.contents, 0xA5, b4_tr.length); memset(b4_s.contents, 0xA5, b4_s.length);

    // 5. Phonon (8 qpts, 2 atoms, dof=1, 3 rvecs, 2 temps)
    bm_condmat_phonon_params p_p = bm_condmat_phonon_params_default(8u, 2u, 1u, 3u, 2u);
    id<MTLBuffer> b5_q = alloc_shared(dev, off4 + 24u * 4u + pad);
    id<MTLBuffer> b5_r = alloc_shared(dev, off4 + 9u * 4u + pad);
    id<MTLBuffer> b5_f = alloc_shared(dev, off4 + 12u * 4u + pad);
    id<MTLBuffer> b5_m = alloc_shared(dev, off4 + 2u * 4u + pad);
    id<MTLBuffer> b5_t = alloc_shared(dev, off4 + 2u * 4u + pad);
    id<MTLBuffer> b5_o = alloc_shared(dev, off4 + 16u * 4u + pad);
    id<MTLBuffer> b5_th = alloc_shared(dev, off4 + 8u * 4u + pad);
    id<MTLBuffer> b5_s = alloc_shared(dev, off4 + sum_bytes + pad);
    memset(b5_q.contents, 0, b5_q.length);
    float rv5[9] = {0, 0, 0, 1, 0, 0, -1, 0, 0};
    float fc5[12] = {2, -1, -1, 2, 0, 0, -1, 0, 0, -1, 0, 0};
    float ms5[2] = {1.0f, 2.0f}, tp5[2] = {1.0f, 10.0f};
    memcpy((uint8_t *)b5_r.contents + off4, rv5, sizeof rv5);
    memcpy((uint8_t *)b5_f.contents + off4, fc5, sizeof fc5);
    memcpy((uint8_t *)b5_m.contents + off4, ms5, sizeof ms5);
    memcpy((uint8_t *)b5_t.contents + off4, tp5, sizeof tp5);
    memset(b5_o.contents, 0xA5, b5_o.length);
    memset(b5_th.contents, 0xA5, b5_th.length);
    memset(b5_s.contents, 0xA5, b5_s.length);

    // 6. BdG (4 sweeps, 4 sites, 16 iters)
    bm_condmat_bdg_params p_d = bm_condmat_bdg_params_default(4u, 4u, 16u);
    id<MTLBuffer> b6_h = alloc_shared(dev, off4 + 16u * 4u + pad);
    id<MTLBuffer> b6_sw = alloc_shared(dev, off4 + 16u * 4u + pad);
    id<MTLBuffer> b6_do = alloc_shared(dev, off4 + 16u * 4u + pad);
    id<MTLBuffer> b6_s = alloc_shared(dev, off4 + sum_bytes + pad);
    memset(b6_h.contents, 0, b6_h.length);
    float *sw6 = (float *)((uint8_t *)b6_sw.contents + off4);
    for (int i = 0; i < 4; i++) {
        sw6[4 * i + 0] = 0.1f; sw6[4 * i + 1] = 1.8f; sw6[4 * i + 2] = 0.0f; sw6[4 * i + 3] = 0.0f;
    }
    memset(b6_do.contents, 0xA5, b6_do.length); memset(b6_s.contents, 0xA5, b6_s.length);

    // Compose ALL 6 _encode calls into ONE SINGLE MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_condmat_bands_f32_encode(ctx, (__bridge void *)cb, mbuf(b1_k, off4),
                                          mbuf(b1_r, off4), mbuf(b1_h, off4), mbuf(b1_e, off4),
                                          mnull(), mnull(), mbuf(b1_s, off4), &p_b) == BM_OK);
    CHECK(bm_gpu_condmat_chern_f32_encode(ctx, (__bridge void *)cb, mbuf(b2_r, off4),
                                          mbuf(b2_h, off4), mnull(), mbuf(b2_o, off4),
                                          mnull(), mnull(), mbuf(b2_s, off4), &p_c) == BM_OK);
    CHECK(bm_gpu_condmat_kpm_f32_encode(ctx, (__bridge void *)cb, mbuf(b3_rp, off4),
                                        mbuf(b3_ci, off4), mbuf(b3_va, off4), mnull(),
                                        mbuf(b3_en, off4), mbuf(b3_mo, off4), mbuf(b3_do, off4),
                                        mnull(), mbuf(b3_s, off4), &p_k) == BM_OK);
    CHECK(bm_gpu_condmat_negf_f32_encode(ctx, (__bridge void *)cb, mbuf(b4_en, off4),
                                         mbuf(b4_h0, off4), mbuf(b4_v0, off4), mbuf(b4_h0, off4),
                                         mbuf(b4_v0, off4), mbuf(b4_hd, off4), mbuf(b4_vd, off4),
                                         mnull(), mbuf(b4_tr, off4), mnull(), mnull(),
                                         mbuf(b4_s, off4), &p_n) == BM_OK);
    CHECK(bm_gpu_condmat_phonon_f32_encode(ctx, (__bridge void *)cb, mbuf(b5_q, off4),
                                           mbuf(b5_r, off4), mbuf(b5_f, off4), mbuf(b5_m, off4),
                                           mbuf(b5_t, off4), mbuf(b5_o, off4), mnull(),
                                           mbuf(b5_th, off4), mbuf(b5_s, off4), &p_p) == BM_OK);
    CHECK(bm_gpu_condmat_bdg_f32_encode(ctx, (__bridge void *)cb, mbuf(b6_h, off4),
                                        mbuf(b6_sw, off4), mnull(), mnull(), mbuf(b6_do, off4),
                                        mnull(), mnull(), mnull(), mbuf(b6_s, off4), &p_d) == BM_OK);

    // Pre-encoder atomicity check: invalid call returns BM_ERR_ARG without corrupting CB
    CHECK(bm_gpu_condmat_bands_f32_encode(ctx, (__bridge void *)cb, mnull(),
                                          mbuf(b1_r, off4), mbuf(b1_h, off4), mbuf(b1_e, off4),
                                          mnull(), mnull(), mnull(), &p_b) == BM_ERR_ARG);

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Verify zero canary corruption across all 14 guarded buffers & valid outputs
    CHECK(check_canaries((uint8_t *)b1_e.contents, off4, 32u * 4u, b1_e.length));
    CHECK(check_canaries((uint8_t *)b1_s.contents, off4, sum_bytes, b1_s.length));
    CHECK(check_canaries((uint8_t *)b2_o.contents, off4, 2u * 4u, b2_o.length));
    CHECK(check_canaries((uint8_t *)b2_s.contents, off4, sum_bytes, b2_s.length));
    CHECK(check_canaries((uint8_t *)b3_mo.contents, off4, 16u * 4u, b3_mo.length));
    CHECK(check_canaries((uint8_t *)b3_do.contents, off4, 4u * 4u, b3_do.length));
    CHECK(check_canaries((uint8_t *)b3_s.contents, off4, sum_bytes, b3_s.length));
    CHECK(check_canaries((uint8_t *)b4_tr.contents, off4, 4u * 4u, b4_tr.length));
    CHECK(check_canaries((uint8_t *)b4_s.contents, off4, sum_bytes, b4_s.length));
    CHECK(check_canaries((uint8_t *)b5_o.contents, off4, 16u * 4u, b5_o.length));
    CHECK(check_canaries((uint8_t *)b5_th.contents, off4, 8u * 4u, b5_th.length));
    CHECK(check_canaries((uint8_t *)b5_s.contents, off4, sum_bytes, b5_s.length));
    CHECK(check_canaries((uint8_t *)b6_do.contents, off4, 16u * 4u, b6_do.length));
    CHECK(check_canaries((uint8_t *)b6_s.contents, off4, sum_bytes, b6_s.length));

    float *ch2 = (float *)((uint8_t *)b2_o.contents + off4);
    CHECK(fabs((double)ch2[0] - 1.0) < 1e-5 && fabs((double)ch2[1] + 1.0) < 1e-5);
    float *tr4 = (float *)((uint8_t *)b4_tr.contents + off4);
    CHECK(fabs((double)tr4[1] - 2.0) < 1e-3);

    // 8 concurrent in-flight CBs exercising scratch pool isolation
    id<MTLCommandBuffer> cbs[8];
    for (int i = 0; i < 8; i++) {
        cbs[i] = [q commandBuffer];
        CHECK(bm_gpu_condmat_bands_f32_encode(ctx, (__bridge void *)cbs[i], mbuf(b1_k, off4),
                                              mbuf(b1_r, off4), mbuf(b1_h, off4), mbuf(b1_e, off4),
                                              mnull(), mnull(), mnull(), &p_b) == BM_OK);
        [cbs[i] commit];
    }
    for (int i = 0; i < 8; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
    }

    bm_gpu_condmat_free(ctx);
}

static void test_hw_hetero_splits(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_condmat *ctx = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_condmat_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CONDMAT_HETERO, &ctx, msg, sizeof msg) == BM_OK);
    if (!ctx) return;

    // set_split validation
    CHECK(bm_gpu_condmat_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_condmat_set_split(ctx, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_condmat_set_split(ctx, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_condmat_set_split(ctx, 1.0f) == BM_ERR_RANGE);

    // Test extreme splits 0.01, 0.50, 0.99 + reset 0.0 + 66-call recalibration (info == NULL)
    const uint32_t nk = 128u, m = 4u, nr = 2u;
    id<MTLBuffer> bk = alloc_shared(dev, nk * 3u * sizeof(float));
    id<MTLBuffer> br = alloc_shared(dev, nr * 3u * sizeof(float));
    id<MTLBuffer> bh = alloc_shared(dev, nr * m * m * 2u * sizeof(float));
    id<MTLBuffer> be_ref = alloc_shared(dev, nk * m * sizeof(float));
    id<MTLBuffer> be_het = alloc_shared(dev, nk * m * sizeof(float));
    memset(bk.contents, 0, nk * 3u * sizeof(float));
    memset(br.contents, 0, nr * 3u * sizeof(float));
    memset(bh.contents, 0, nr * m * m * 2u * sizeof(float));
    ((float *)br.contents)[3] = 1.0f;
    for (uint32_t i = 0u; i < m; i++) ((float *)bh.contents)[(i * m + i) * 2u] = (float)i;
    for (uint32_t k = 0u; k < nk; k++) ((float *)bk.contents)[3u * k] = 0.05f * (float)k;

    bm_condmat_bands_params par = bm_condmat_bands_params_default(nk, m, nr);
    CHECK(bm_cpu_condmat_bands_f32((float *)bk.contents, (float *)br.contents,
                                   (float *)bh.contents, (float *)be_ref.contents,
                                   NULL, NULL, &par, NULL) == BM_OK);

    const float splits[4] = {0.01f, 0.50f, 0.99f, 0.0f};
    for (int si = 0; si < 4; si++) {
        CHECK(bm_gpu_condmat_set_split(ctx, splits[si]) == BM_OK);
        CHECK(bm_gpu_condmat_bands_f32(ctx, mbuf(bk, 0), mbuf(br, 0), mbuf(bh, 0),
                                       mbuf(be_het, 0), mnull(), mnull(), &par, NULL) == BM_OK);
        CHECK(max_abs_diff((float *)be_ref.contents, (float *)be_het.contents, nk * m) < 1e-5);
    }

    // Unaligned small prime batch size (no 128B split exists -> graceful solo fallback)
    bm_condmat_bands_params p_odd = bm_condmat_bands_params_default(5u, 4u, 2u);
    CHECK(bm_gpu_condmat_set_split(ctx, 0.5f) == BM_OK);
    CHECK(bm_gpu_condmat_bands_f32(ctx, mbuf(bk, 0), mbuf(br, 0), mbuf(bh, 0),
                                   mbuf(be_het, 0), mnull(), mnull(), &p_odd, NULL) == BM_OK);
    CHECK(bm_gpu_condmat_set_split(ctx, 0.0f) == BM_OK);

    // 66-call steady HETERO recalibration with info == NULL (covers ticks 0..65)
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_condmat_bands_f32(ctx, mbuf(bk, 0), mbuf(br, 0), mbuf(bh, 0),
                                       mbuf(be_het, 0), mnull(), mnull(), &par, NULL) == BM_OK);
    }
    CHECK(max_abs_diff((float *)be_ref.contents, (float *)be_het.contents, nk * m) < 1e-5);

    bm_gpu_condmat_free(ctx);
}

typedef struct gpu_tsan_arg {
    bm_gpu_condmat *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    int tid;
    int fails;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *raw)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)raw;
    @autoreleasepool {
        id<MTLBuffer> bk = alloc_shared(a->dev, 64u * 3u * sizeof(float));
        id<MTLBuffer> br = alloc_shared(a->dev, 2u * 3u * sizeof(float));
        id<MTLBuffer> bh = alloc_shared(a->dev, 2u * 16u * 2u * sizeof(float));
        id<MTLBuffer> be = alloc_shared(a->dev, 64u * 4u * sizeof(float));
        memset(bk.contents, 0, bk.length);
        memset(br.contents, 0, br.length);
        memset(bh.contents, 0, bh.length);
        ((float *)br.contents)[3] = 1.0f;
        bm_condmat_bands_params par = bm_condmat_bands_params_default(64u, 4u, 2u);
        for (int it = 0; it < 6; it++) {
            if ((a->tid & 1) == 0) {
                (void)bm_gpu_condmat_set_split(a->ctx, (it & 1) ? 0.5f : 0.0f);
                if (bm_gpu_condmat_bands_f32(a->ctx, mbuf(bk, 0), mbuf(br, 0), mbuf(bh, 0),
                                             mbuf(be, 0), mnull(), mnull(), &par, NULL) != BM_OK) {
                    a->fails++;
                }
            } else {
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                if (bm_gpu_condmat_bands_f32_encode(a->ctx, (__bridge void *)cb,
                                                    mbuf(bk, 0), mbuf(br, 0), mbuf(bh, 0),
                                                    mbuf(be, 0), mnull(), mnull(), mnull(),
                                                    &par) != BM_OK) {
                    a->fails++;
                } else {
                    [cb commit];
                    [cb waitUntilCompleted];
                }
            }
        }
    }
    return NULL;
}

static void test_hw_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_condmat *ctx = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_condmat_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CONDMAT_HETERO, &ctx, msg, sizeof msg) == BM_OK);
    if (!ctx) return;

    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].ctx = ctx; args[i].dev = dev; args[i].q = q; args[i].tid = i; args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }
    bm_gpu_condmat_free(ctx);
}

static void test_cpu_audit_hardening(void)
{
    // 1. Phonon extreme x = hbar * omega / (k_B * T) >= 750: zero-point energy finite, S = C_V = 0
    {
        float qpts[3] = {1.5707963f, 0.0f, 0.0f};
        float rvecs[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f};
        float fc[3] = {2.0f, -1.0f, -1.0f};
        float masses[1] = {1e-20f};
        float temps[1] = {1e-15f};
        float om[1] = {0.0f}, th[4] = {0.0f};
        bm_condmat_phonon_params par = bm_condmat_phonon_params_default(1u, 1u, 1u, 3u, 1u);
        par.hbar = 1e10f;
        par.k_b = 1.0f;
        CHECK(bm_cpu_condmat_phonon_f32(qpts, rvecs, fc, masses, temps, om, NULL, th, &par, NULL) == BM_OK);
        CHECK(isfinite(om[0]) && om[0] > 0.0f);
        CHECK(isfinite(th[0]) && th[0] > 0.0f);
        CHECK(th[1] == 0.0f && th[2] == 0.0f);
        CHECK(fabsf(th[3] - th[0]) <= 1e-6f * th[0]);
    }

    // 2. KPM huge e_scale > FLT_MAX / pi does not spuriously overflow DOS/Kubo denom
    {
        uint32_t rp[3] = {0u, 1u, 2u}, ci[2] = {1u, 0u};
        float vals[2] = {-1e37f, -1e37f};
        float en[2] = {0.0f, 5e36f};
        float mom[8] = {0.0f}, dos[2] = {0.0f};
        bm_condmat_kpm_params par =
            bm_condmat_kpm_params_default(2u, 2u, 8u, 4u, 2u, 2.0e38f, 0.0f, 19199ull);
        CHECK(bm_cpu_condmat_kpm_f32(rp, ci, vals, NULL, en, mom, dos, NULL, &par, NULL) == BM_OK);
        CHECK(isfinite(dos[0]) && isfinite(dos[1]) && dos[0] >= 0.0f);
    }

    // 3. BdG overflowing evals_out / metrics_out returns BM_ERR_NONFINITE
    {
        float h0[16];
        memset(h0, 0, sizeof h0);
        for (int i = 0; i < 4; i++) h0[i * 4 + i] = 3.0e38f;
        float sw[4] = {0.0f, 0.0f, -3.0e38f, 0.0f};
        float dout[4] = {0.0f}, ev[8] = {0.0f}, met[4] = {0.0f};
        bm_condmat_bdg_params par = bm_condmat_bdg_params_default(1u, 4u, 2u);
        CHECK(bm_cpu_condmat_bdg_f32(h0, sw, NULL, NULL, dout, ev, NULL, met, &par, NULL) == BM_ERR_NONFINITE);
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_condmat *ctx_gpu = NULL, *ctx_het = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_condmat_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CONDMAT_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_condmat_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CONDMAT_HETERO, &ctx_het, msg, sizeof msg) == BM_OK);
    if (!ctx_gpu || !ctx_het) return;

    // 1. Phonon extreme x = hbar * omega / (k_B * T) == +Inf in FP32 with finite hbar*omega:
    //    must match CPU (finite zero-point F=U=0.5*hbar*w, S=C_V=0) instead of Inf*0 = NaN!
    {
        id<MTLBuffer> bq = alloc_shared(dev, 3u * sizeof(float));
        id<MTLBuffer> br = alloc_shared(dev, 9u * sizeof(float));
        id<MTLBuffer> bf = alloc_shared(dev, 3u * sizeof(float));
        id<MTLBuffer> bm = alloc_shared(dev, sizeof(float));
        id<MTLBuffer> bt = alloc_shared(dev, sizeof(float));
        id<MTLBuffer> bo = alloc_shared(dev, sizeof(float));
        id<MTLBuffer> bth = alloc_shared(dev, 4u * sizeof(float));
        float qv[3] = {1.5707963f, 0.0f, 0.0f};
        float rv[9] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f};
        float fv[3] = {2.0f, -1.0f, -1.0f};
        memcpy(bq.contents, qv, sizeof qv);
        memcpy(br.contents, rv, sizeof rv);
        memcpy(bf.contents, fv, sizeof fv);
        ((float *)bm.contents)[0] = 1e-20f;
        ((float *)bt.contents)[0] = 1e-15f;
        bm_condmat_phonon_params par = bm_condmat_phonon_params_default(1u, 1u, 1u, 3u, 1u);
        par.hbar = 1e10f;
        par.k_b = 1.0f;
        CHECK(bm_gpu_condmat_phonon_f32(ctx_gpu, mbuf(bq, 0), mbuf(br, 0), mbuf(bf, 0),
                                        mbuf(bm, 0), mbuf(bt, 0), mbuf(bo, 0), mnull(),
                                        mbuf(bth, 0), &par, NULL) == BM_OK);
        const float *th = (const float *)bth.contents;
        CHECK(isfinite(th[0]) && th[0] > 0.0f);
        CHECK(th[1] == 0.0f && th[2] == 0.0f);
        CHECK(fabsf(th[3] - th[0]) <= 1e-5f * th[0]);
    }

    // 2. Chern overflowing H(k) on GPU must return BM_ERR_NONFINITE (never swallow NaN into 0.0)
    {
        id<MTLBuffer> br = alloc_shared(dev, 4u * sizeof(float));
        id<MTLBuffer> bh = alloc_shared(dev, 2u * 4u * 2u * sizeof(float));
        id<MTLBuffer> bo = alloc_shared(dev, sizeof(float));
        float rv[4] = {0.0f, 0.0f, 1.0f, 0.0f};
        memcpy(br.contents, rv, sizeof rv);
        float *hr = (float *)bh.contents;
        memset(hr, 0, 16u * sizeof(float));
        // Both R=0 and R=(1,0) have diagonal +3e38 => sum at k=0 overflows +Inf!
        hr[0] = 3.0e38f; hr[6] = -3.0e38f;
        hr[8] = 3.0e38f; hr[14] = -3.0e38f;
        bm_condmat_chern_params par = bm_condmat_chern_params_default(1u, 4u, 4u, 2u, 2u, 1u);
        CHECK(bm_gpu_condmat_chern_f32(ctx_gpu, mbuf(br, 0), mbuf(bh, 0), mnull(),
                                       mbuf(bo, 0), mnull(), mnull(), &par, NULL) == BM_ERR_NONFINITE);
    }

    // 3. KPM overflowing moments (want_stats == 0) must return BM_ERR_NONFINITE,
    //    and huge valid e_scale > FLT_MAX / pi must succeed finitely!
    {
        id<MTLBuffer> brp = alloc_shared(dev, 3u * sizeof(uint32_t));
        id<MTLBuffer> bci = alloc_shared(dev, 2u * sizeof(uint32_t));
        id<MTLBuffer> bva = alloc_shared(dev, 2u * sizeof(float));
        id<MTLBuffer> ben = alloc_shared(dev, 2u * sizeof(float));
        id<MTLBuffer> bmo = alloc_shared(dev, 8u * sizeof(float));
        id<MTLBuffer> bdo = alloc_shared(dev, 2u * sizeof(float));
        uint32_t rp[3] = {0u, 1u, 2u}, ci[2] = {1u, 0u};
        memcpy(brp.contents, rp, sizeof rp);
        memcpy(bci.contents, ci, sizeof ci);
        ((float *)bva.contents)[0] = -1e37f;
        ((float *)bva.contents)[1] = -1e37f;
        ((float *)ben.contents)[0] = 0.0f;
        ((float *)ben.contents)[1] = 5e36f;
        bm_condmat_kpm_params par =
            bm_condmat_kpm_params_default(2u, 2u, 8u, 4u, 2u, 2.0e38f, 0.0f, 19199ull);
        CHECK(bm_gpu_condmat_kpm_f32(ctx_gpu, mbuf(brp, 0), mbuf(bci, 0), mbuf(bva, 0),
                                     mnull(), mbuf(ben, 0), mbuf(bmo, 0), mbuf(bdo, 0),
                                     mnull(), &par, NULL) == BM_OK);
        const float *dos = (const float *)bdo.contents;
        CHECK(isfinite(dos[0]) && isfinite(dos[1]) && dos[0] >= 0.0f);

        // Overflow Chebyshev recurrence via huge vals / small e_scale -> BM_ERR_NONFINITE
        ((float *)bva.contents)[0] = 1e30f;
        ((float *)bva.contents)[1] = 1e30f;
        bm_condmat_kpm_params povf =
            bm_condmat_kpm_params_default(2u, 2u, 8u, 4u, 0u, 1.0f, 0.0f, 19199ull);
        CHECK(bm_gpu_condmat_kpm_f32(ctx_gpu, mbuf(brp, 0), mbuf(bci, 0), mbuf(bva, 0),
                                     mnull(), mnull(), mbuf(bmo, 0), mnull(),
                                     mnull(), &povf, NULL) == BM_ERR_NONFINITE);
    }

    // 4. BdG large-scale finite H0 (~1e38) does not overflow tred2 scale or return false conv on NaN
    {
        id<MTLBuffer> bh0 = alloc_shared(dev, 16u * sizeof(float));
        id<MTLBuffer> bsw = alloc_shared(dev, 4u * sizeof(float));
        id<MTLBuffer> bdo = alloc_shared(dev, 4u * sizeof(float));
        id<MTLBuffer> bev = alloc_shared(dev, 8u * sizeof(float));
        id<MTLBuffer> bme = alloc_shared(dev, 4u * sizeof(float));
        float *h0 = (float *)bh0.contents;
        memset(h0, 0, 16u * sizeof(float));
        for (int i = 0; i < 4; i++) h0[i * 4 + i] = 3.0e38f;
        float sw[4] = {0.0f, 0.0f, -3.0e38f, 0.0f};
        memcpy(bsw.contents, sw, sizeof sw);
        bm_condmat_bdg_params par = bm_condmat_bdg_params_default(1u, 4u, 2u);
        CHECK(bm_gpu_condmat_bdg_f32(ctx_gpu, mbuf(bh0, 0), mbuf(bsw, 0), mnull(), mnull(),
                                     mbuf(bdo, 0), mbuf(bev, 0), mnull(), mbuf(bme, 0),
                                     &par, NULL) == BM_ERR_NONFINITE);
    }

    // 5. Bands m=2 extreme scale (+/- 2e38) does not overflow 0.5*(a+b) / 0.5*(a-b)
    {
        id<MTLBuffer> bk = alloc_shared(dev, 3u * sizeof(float));
        id<MTLBuffer> br = alloc_shared(dev, 3u * sizeof(float));
        id<MTLBuffer> bh = alloc_shared(dev, 8u * sizeof(float));
        id<MTLBuffer> be = alloc_shared(dev, 2u * sizeof(float));
        memset(bk.contents, 0, 3u * sizeof(float));
        memset(br.contents, 0, 3u * sizeof(float));
        float *hr = (float *)bh.contents;
        memset(hr, 0, 8u * sizeof(float));
        hr[0] = 2.0e38f;
        hr[6] = -2.0e38f;
        bm_condmat_bands_params par = bm_condmat_bands_params_default(1u, 2u, 1u);
        CHECK(bm_gpu_condmat_bands_f32(ctx_gpu, mbuf(bk, 0), mbuf(br, 0), mbuf(bh, 0),
                                       mbuf(be, 0), mnull(), mnull(), &par, NULL) == BM_OK);
        const float *ev = (const float *)be.contents;
        CHECK(isfinite(ev[0]) && isfinite(ev[1]));
        CHECK(fabsf(ev[0] + 2.0e38f) < 1e33f && fabsf(ev[1] - 2.0e38f) < 1e33f);
    }

    bm_gpu_condmat_free(ctx_gpu);
    bm_gpu_condmat_free(ctx_het);
}

// AUTO picks an engine; these assert which one, and that the numbers are that
// engine's numbers. info.gpu_ns is 0.0 exactly when no command buffer ran, so it
// reports the route without relying on the clock.
static void test_hw_auto_routes(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_condmat *ctx_cpu = NULL, *ctx_auto = NULL;
    CHECK(bm_gpu_condmat_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CONDMAT_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_condmat_create((__bridge void *)dev, (__bridge void *)q,
                                BM_CONDMAT_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK);
    if (!ctx_cpu || !ctx_auto) return;

    // 1. KPM: 4096 sites x 64 moments x 4 vectors is CPU work, 65536 x 128 x 8
    //    is GPU work.
    {
        const uint32_t ns = 4096u, nmom = 64u, nrv = 4u;
        const uint32_t nnz = 3u * ns;
        id<MTLBuffer> bro = alloc_shared(dev, ((size_t)ns + 1u) * sizeof(uint32_t));
        id<MTLBuffer> bci = alloc_shared(dev, (size_t)nnz * sizeof(uint32_t));
        id<MTLBuffer> bva = alloc_shared(dev, (size_t)nnz * sizeof(float));
        id<MTLBuffer> bmo = alloc_shared(dev, (size_t)nmom * sizeof(float));
        id<MTLBuffer> bmc = alloc_shared(dev, (size_t)nmom * sizeof(float));
        uint32_t *rop = (uint32_t *)bro.contents, *cip = (uint32_t *)bci.contents;
        float *vap = (float *)bva.contents;
        for (uint32_t i = 0u; i < ns; i++) {
            rop[i] = 3u * i;
            cip[3u * i + 0u] = i;
            cip[3u * i + 1u] = (i + 1u) % ns;
            cip[3u * i + 2u] = (i + ns - 1u) % ns;
            vap[3u * i + 0u] = 0.5f * (float)(i % 5u) - 1.0f;
            vap[3u * i + 1u] = -1.0f;
            vap[3u * i + 2u] = -1.0f;
        }
        rop[ns] = nnz;
        bm_condmat_kpm_params par = bm_condmat_kpm_params_default(
            ns, nnz, nmom, nrv, 0u, 2.0f, 0.0f, 42ull);
        bm_condmat_info ai, ci;
        CHECK(bm_gpu_condmat_kpm_f32(ctx_auto, mbuf(bro, 0), mbuf(bci, 0),
                                     mbuf(bva, 0), mnull(), mnull(), mbuf(bmo, 0),
                                     mnull(), mnull(), &par, &ai) == BM_OK);
        CHECK(ai.gpu_ns == 0.0);
        CHECK(bm_gpu_condmat_kpm_f32(ctx_cpu, mbuf(bro, 0), mbuf(bci, 0),
                                     mbuf(bva, 0), mnull(), mnull(), mbuf(bmc, 0),
                                     mnull(), mnull(), &par, &ci) == BM_OK);
        CHECK(memcmp(bmo.contents, bmc.contents, nmom * sizeof(float)) == 0);
    }
    {
        const uint32_t ns = 65536u, nmom = 128u, nrv = 8u;
        const uint32_t nnz = 3u * ns;
        id<MTLBuffer> bro = alloc_shared(dev, ((size_t)ns + 1u) * sizeof(uint32_t));
        id<MTLBuffer> bci = alloc_shared(dev, (size_t)nnz * sizeof(uint32_t));
        id<MTLBuffer> bva = alloc_shared(dev, (size_t)nnz * sizeof(float));
        id<MTLBuffer> bmo = alloc_shared(dev, (size_t)nmom * sizeof(float));
        uint32_t *rop = (uint32_t *)bro.contents, *cip = (uint32_t *)bci.contents;
        float *vap = (float *)bva.contents;
        for (uint32_t i = 0u; i < ns; i++) {
            rop[i] = 3u * i;
            cip[3u * i + 0u] = i;
            cip[3u * i + 1u] = (i + 1u) % ns;
            cip[3u * i + 2u] = (i + ns - 1u) % ns;
            vap[3u * i + 0u] = 0.5f * (float)(i % 5u) - 1.0f;
            vap[3u * i + 1u] = -1.0f;
            vap[3u * i + 2u] = -1.0f;
        }
        rop[ns] = nnz;
        bm_condmat_kpm_params par = bm_condmat_kpm_params_default(
            ns, nnz, nmom, nrv, 0u, 2.0f, 0.0f, 42ull);
        bm_condmat_info ai;
        CHECK(bm_gpu_condmat_kpm_f32(ctx_auto, mbuf(bro, 0), mbuf(bci, 0),
                                     mbuf(bva, 0), mnull(), mnull(), mbuf(bmo, 0),
                                     mnull(), mnull(), &par, &ai) == BM_OK);
        CHECK(ai.gpu_ns > 0.0);
    }

    bm_gpu_condmat_free(ctx_cpu);
    bm_gpu_condmat_free(ctx_auto);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int do_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!do_hw) {
            test_validation();
            test_bands_physics();
            test_chern_physics();
            test_kpm_physics();
            test_negf_physics();
            test_phonon_physics();
            test_bdg_physics();
            test_cpu_tsan();
            test_cpu_audit_hardening();
        } else {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "No Metal device; skipping hw tests.\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (q != nil) {
                test_hw_parity(dev, q);
                test_hw_private_and_errors(dev, q);
                test_hw_auto_routes(dev, q);
                test_hw_encode_single_cb(dev, q);
                test_hw_hetero_splits(dev, q);
                test_hw_tsan(dev, q);
                test_hw_audit_hardening(dev, q);
            }
        }
        if (g_failures > 0) {
            fprintf(stderr, "test_condmat(%s): %d failure(s)\n",
                    do_hw ? "hw" : "cpu", g_failures);
            return 1;
        }
        printf("test_condmat(%s): PASS\n", do_hw ? "hw" : "cpu");
        return 0;
    }
}
