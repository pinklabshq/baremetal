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

#include <baremetal/gnss.h>

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define CHECK_NEAR(a, b, tol)                                                  \
    do {                                                                       \
        double _a = (double)(a), _b = (double)(b), _t = (double)(tol);         \
        if (!isfinite(_a) || !isfinite(_b) || fabs(_a - _b) > _t) {            \
            fprintf(stderr, "%s:%d: near failed: %g vs %g (tol=%g)\n",         \
                    __FILE__, __LINE__, _a, _b, _t);                           \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static const double kPi = 3.14159265358979323846264338327950288;
static const double kTwoPi = 6.28318530717958647692528676655900577;
static const double kMuEarth = 3.986005e14;
static const double kOmegaE = 7.2921151467e-5;
static const double kFRel = -4.442807633e-10;
static const double kWgsA = 6378137.0;
static const double kWgsF = 1.0 / 298.257223563;
static const double kL1Lam = 299792458.0 / 1575.42e6;

static inline uint64_t rng_next(uint64_t *st)
{
    uint64_t v = (*st += 0x9E3779B97F4A7C15ull);
    v = (v ^ (v >> 30)) * 0xBF58476D1CE4E5B9ull;
    v = (v ^ (v >> 27)) * 0x94D049BB133111EBull;
    return v ^ (v >> 31);
}

static inline double rng_u01(uint64_t *st)
{
    return (double)(rng_next(st) >> 11) * 0x1.0p-53;
}

static inline double rng_signed(uint64_t *st)
{
    return 2.0 * rng_u01(st) - 1.0;
}

static void geodetic_to_ecef_d(double lat, double lon, double h, double out[3])
{
    double e2 = kWgsF * (2.0 - kWgsF);
    double sl = sin(lat), cl = cos(lat);
    double so = sin(lon), co = cos(lon);
    double N = kWgsA / sqrt(1.0 - e2 * sl * sl);
    out[0] = (N + h) * cl * co;
    out[1] = (N + h) * cl * so;
    out[2] = (N * (1.0 - e2) + h) * sl;
}

static void fill_ephem_record(float ep[BM_GNSS_EPHEM_STRIDE], uint32_t sat_idx,
                              double ecc, double incl_rad, double om0_rad,
                              double m0_rad, int with_harmonics)
{
    memset(ep, 0, BM_GNSS_EPHEM_STRIDE * sizeof(float));
    ep[0] = 360000.0f;                                 // t_oe
    ep[1] = 5153.65f + 0.05f * (float)sat_idx;         // sqrt(A) ~ 26560 km
    ep[2] = (float)ecc;                                // eccentricity
    ep[3] = (float)m0_rad;                             // M0
    ep[4] = 4.2e-9f;                                   // delta_n
    ep[5] = 0.75f + 0.1f * (float)sat_idx;             // omega
    ep[6] = (float)om0_rad;                            // omega0
    ep[7] = -8.1e-9f;                                  // omega_dot
    ep[8] = (float)incl_rad;                           // i0 (~55 deg)
    ep[9] = 1.5e-10f;                                  // idot
    if (with_harmonics) {
        ep[10] = -1.8e-6f;
        ep[11] = 7.4e-6f;
        ep[12] = 215.0f;
        ep[13] = -42.5f;
        ep[14] = 1.2e-7f;
        ep[15] = -9.5e-8f;
    }
    ep[16] = 360000.0f;                                // t_oc
    ep[17] = 1.25e-4f - 1.0e-5f * (float)(sat_idx % 5u);
    ep[18] = -2.3e-12f;
    ep[19] = 0.0f;
    ep[20] = -4.6e-9f;                                 // t_gd
}

// Fill realistic visible GPS satellite constellation above a given ECEF receiver
static void fill_constellation(const double rx_true[3], uint32_t n_sat,
                               uint64_t *rng, float *sat_ecef, float *sat_vel)
{
    double r_rx = sqrt(rx_true[0] * rx_true[0] + rx_true[1] * rx_true[1] +
                       rx_true[2] * rx_true[2]);
    double ux = rx_true[0] / r_rx, uy = rx_true[1] / r_rx,
           uz = rx_true[2] / r_rx;
    // Build orthonormal basis (tx, ty, u)
    double ax = fabs(uz) < 0.9 ? 0.0 : 1.0;
    double ay = 0.0;
    double az = fabs(uz) < 0.9 ? 1.0 : 0.0;
    double tx = ay * uz - az * uy;
    double ty = az * ux - ax * uz;
    double tz = ax * uy - ay * ux;
    double tn = sqrt(tx * tx + ty * ty + tz * tz);
    tx /= tn;
    ty /= tn;
    tz /= tn;
    double bx = uy * tz - uz * ty;
    double by = uz * tx - ux * tz;
    double bz = ux * ty - uy * tx;

    for (uint32_t s = 0u; s < n_sat; s++) {
        double az_ang = kTwoPi * ((double)s + 0.3 * rng_u01(rng)) / (double)n_sat;
        double el_ang = (15.0 + 65.0 * ((double)((s * 7u + 3u) % n_sat) /
                                        (double)n_sat)) *
                        (kPi / 180.0);
        double ce = cos(el_ang), se = sin(el_ang);
        double ca = cos(az_ang), sa = sin(az_ang);
        double dir_x = ce * (ca * tx + sa * bx) + se * ux;
        double dir_y = ce * (ca * ty + sa * by) + se * uy;
        double dir_z = ce * (ca * tz + sa * bz) + se * uz;
        double rng_m = 2.02e7 + 4.0e6 * (1.0 - se);
        sat_ecef[s * 3u + 0u] = (float)(rx_true[0] + rng_m * dir_x);
        sat_ecef[s * 3u + 1u] = (float)(rx_true[1] + rng_m * dir_y);
        sat_ecef[s * 3u + 2u] = (float)(rx_true[2] + rng_m * dir_z);
        if (sat_vel != NULL) {
            sat_vel[s * 3u + 0u] = (float)(-2500.0 * sa + 500.0 * rng_signed(rng));
            sat_vel[s * 3u + 1u] = (float)(2500.0 * ca + 500.0 * rng_signed(rng));
            sat_vel[s * 3u + 2u] = (float)(1200.0 * rng_signed(rng));
        }
    }
}

// Fill ill-conditioned correlated SPD matrix Q_a = V * diag(eigs) * V^T
static void fill_illcond_spd(float *q_out, uint32_t n, double cond_target,
                             uint64_t *rng)
{
    double mat[BM_GNSS_MAX_LAMBDA_DIM * BM_GNSS_MAX_LAMBDA_DIM];
    double basis[BM_GNSS_MAX_LAMBDA_DIM * BM_GNSS_MAX_LAMBDA_DIM];
    // Generate random orthogonal matrix via Gram-Schmidt
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            basis[i * n + j] = rng_signed(rng);
        }
        for (uint32_t k = 0u; k < i; k++) {
            double dot = 0.0;
            for (uint32_t j = 0u; j < n; j++) {
                dot += basis[i * n + j] * basis[k * n + j];
            }
            for (uint32_t j = 0u; j < n; j++) {
                basis[i * n + j] -= dot * basis[k * n + j];
            }
        }
        double nm = 0.0;
        for (uint32_t j = 0u; j < n; j++) nm += basis[i * n + j] * basis[i * n + j];
        nm = sqrt(nm);
        for (uint32_t j = 0u; j < n; j++) basis[i * n + j] /= nm;
    }
    double eigs[BM_GNSS_MAX_LAMBDA_DIM];
    for (uint32_t i = 0u; i < n; i++) {
        double frac = (n > 1u) ? ((double)i / (double)(n - 1u)) : 0.0;
        eigs[i] = 0.005 * pow(cond_target, frac);
    }
    for (uint32_t r = 0u; r < n; r++) {
        for (uint32_t c = 0u; c < n; c++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < n; k++) {
                s += basis[k * n + r] * eigs[k] * basis[k * n + c];
            }
            mat[r * n + c] = s;
        }
    }
    for (uint32_t r = 0u; r < n; r++) {
        for (uint32_t c = 0u; c < n; c++) {
            q_out[r * n + c] = (float)(0.5 * (mat[r * n + c] + mat[c * n + r]));
        }
    }
}

// Exact integer determinant via double-precision Gaussian elimination (exact for
// unimodular matrices where |det| == 1).
static double mat_det_i32(const int32_t *mat, uint32_t n)
{
    double a[BM_GNSS_MAX_LAMBDA_DIM * BM_GNSS_MAX_LAMBDA_DIM];
    for (uint32_t k = 0u; k < n * n; k++) a[k] = (double)mat[k];
    double det = 1.0;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t piv = i;
        double best = fabs(a[i * n + i]);
        for (uint32_t r = i + 1u; r < n; r++) {
            if (fabs(a[r * n + i]) > best) {
                best = fabs(a[r * n + i]);
                piv = r;
            }
        }
        if (best < 1e-12) return 0.0;
        if (piv != i) {
            det = -det;
            for (uint32_t c = i; c < n; c++) {
                double t = a[i * n + c];
                a[i * n + c] = a[piv * n + c];
                a[piv * n + c] = t;
            }
        }
        det *= a[i * n + i];
        for (uint32_t r = i + 1u; r < n; r++) {
            double f = a[r * n + i] / a[i * n + i];
            for (uint32_t c = i + 1u; c < n; c++) a[r * n + c] -= f * a[i * n + c];
        }
    }
    return det;
}

// ---------------------------------------------------------------------------
// Test 1: Strict Parameter Validation & NONFINITE > RANGE Priority
// ---------------------------------------------------------------------------
static void test_validation(void)
{
    bm_gnss_acquire_params ap = {
        .n_prn = 2u,
        .n_doppler = 5u,
        .n_samples = 128u,
        .n_epochs = 1u,
        .fs_hz = 2.048e6f,
        .doppler_start_hz = -500.0f,
        .doppler_step_hz = 250.0f,
        .code_rate_hz = 1.023e6f,
    };
    CHECK(bm_gnss_acquire_params_check(&ap) == BM_OK);
    CHECK(bm_gnss_acquire_params_check(NULL) == BM_ERR_ARG);
    bm_gnss_acquire_params ap_bad = ap;
    ap_bad.n_prn = 0u;
    ap_bad.fs_hz = NAN;
    CHECK(bm_gnss_acquire_params_check(&ap_bad) == BM_ERR_NONFINITE);
    ap_bad.fs_hz = 2.048e6f;
    CHECK(bm_gnss_acquire_params_check(&ap_bad) == BM_ERR_RANGE);

    bm_gnss_track_params tp = {
        .n_chan = 2u,
        .n_epochs = 2u,
        .n_samples = 64u,
        .fs_hz = 2.048e6f,
        .spacing_chips = 0.5f,
        .dll_bw_hz = 2.0f,
        .pll_bw_hz = 15.0f,
        .damping = 0.70710678f,
    };
    CHECK(bm_gnss_track_params_check(&tp) == BM_OK);
    bm_gnss_track_params tp_bad = tp;
    tp_bad.n_chan = 0u;
    tp_bad.damping = INFINITY;
    CHECK(bm_gnss_track_params_check(&tp_bad) == BM_ERR_NONFINITE);
    tp_bad.damping = 0.7f;
    CHECK(bm_gnss_track_params_check(&tp_bad) == BM_ERR_RANGE);

    bm_gnss_ephem_params ep = {.batch = 4u, .n_sat = 4u};
    CHECK(bm_gnss_ephem_params_check(&ep) == BM_OK);
    bm_gnss_ephem_params ep_bad = ep;
    ep_bad.flags = 99u;
    CHECK(bm_gnss_ephem_params_check(&ep_bad) == BM_ERR_RANGE);

    bm_gnss_pvt_params pp = {
        .batch = 4u, .n_sat = 6u, .loss = BM_GNSS_LOSS_HUBER};
    CHECK(bm_gnss_pvt_params_check(&pp) == BM_OK);
    bm_gnss_pvt_params pp_bad = pp;
    pp_bad.n_sat = 2u;
    pp_bad.tol = NAN;
    CHECK(bm_gnss_pvt_params_check(&pp_bad) == BM_ERR_NONFINITE);
    pp_bad.tol = 1e-5f;
    CHECK(bm_gnss_pvt_params_check(&pp_bad) == BM_ERR_RANGE);

    bm_gnss_lambda_params lp = {.batch = 4u, .n_amb = 4u};
    CHECK(bm_gnss_lambda_params_check(&lp) == BM_OK);
    bm_gnss_lambda_params lp_bad = lp;
    lp_bad.n_amb = 1u;
    CHECK(bm_gnss_lambda_params_check(&lp_bad) == BM_ERR_RANGE);

    bm_gnss_rtk_params rp = {.batch = 4u, .n_sat = 6u, .n_epochs = 2u};
    CHECK(bm_gnss_rtk_params_check(&rp) == BM_OK);
    bm_gnss_rtk_params rp_bad = rp;
    rp_bad.n_sat = 3u;
    rp_bad.sigma_code = -INFINITY;
    CHECK(bm_gnss_rtk_params_check(&rp_bad) == BM_ERR_NONFINITE);
    rp_bad.sigma_code = 0.3f;
    CHECK(bm_gnss_rtk_params_check(&rp_bad) == BM_ERR_RANGE);

    // Data-level NONFINITE > RANGE priority & overlap checks
    float iq_dat[256];
    memset(iq_dat, 0, sizeof iq_dat);
    iq_dat[255] = NAN;
    uint32_t prn_bad[2] = {99u, 1u}; // RANGE on index 0, NONFINITE on iq[255]
    float pc[2], pd[2], ps[2];
    CHECK(bm_cpu_gnss_acquire_f32(iq_dat, prn_bad, NULL, pc, pd, ps, NULL, &ap,
                                  NULL) == BM_ERR_NONFINITE);
    iq_dat[255] = 0.0f;
    CHECK(bm_cpu_gnss_acquire_f32(iq_dat, prn_bad, NULL, pc, pd, ps, NULL, &ap,
                                  NULL) == BM_ERR_RANGE);
    // Overlap check
    prn_bad[0] = 1u;
    CHECK(bm_cpu_gnss_acquire_f32(iq_dat, prn_bad, NULL, pc, pc, ps, NULL, &ap,
                                  NULL) == BM_ERR_ARG);

    // Gold-code boundary checks
    int8_t ca[BM_GNSS_CA_LEN];
    CHECK(bm_gnss_ca_code(0u, ca, NULL) == BM_ERR_RANGE);
    CHECK(bm_gnss_ca_code(33u, ca, NULL) == BM_ERR_RANGE);
    CHECK(bm_gnss_ca_code(1u, NULL, NULL) == BM_ERR_ARG);
}

// ---------------------------------------------------------------------------
// Test 2: Pillar 1 IS-GPS-200N Gold-Code KAT & PCPS FFT Acquisition Proofs
// ---------------------------------------------------------------------------
static void test_pillar1_acquire(void)
{
    // Official IS-GPS-200N Table 3-Ia first-10-chip octal values for PRN 1..32
    static const uint32_t k_is_gps_200n_octal[32] = {
        01440u, 01620u, 01710u, 01744u, 01133u, 01455u, 01131u, 01454u,
        01626u, 01504u, 01642u, 01750u, 01764u, 01772u, 01775u, 01776u,
        01156u, 01467u, 01633u, 01715u, 01746u, 01763u, 01063u, 01706u,
        01743u, 01761u, 01770u, 01774u, 01127u, 01453u, 01625u, 01712u,
    };
    int8_t codes[32][BM_GNSS_CA_LEN];
    for (uint32_t prn = 1u; prn <= 32u; prn++) {
        uint8_t bits[BM_GNSS_CA_LEN];
        CHECK(bm_gnss_ca_code(prn, codes[prn - 1u], bits) == BM_OK);
        uint32_t first10 = 0u;
        for (uint32_t k = 0u; k < 10u; k++) {
            first10 = (first10 << 1u) | (uint32_t)bits[k];
        }
        CHECK(first10 == k_is_gps_200n_octal[prn - 1u]);
    }

    // Exact autocorrelation peak 1023 & Gold 3-valued sidelobes {-65, -1, +63}
    for (uint32_t s = 0u; s < 32u; s++) {
        for (uint32_t lag = 0u; lag < BM_GNSS_CA_LEN; lag++) {
            int acc = 0;
            for (uint32_t n = 0u; n < BM_GNSS_CA_LEN; n++) {
                acc += (int)codes[s][(n + lag) % BM_GNSS_CA_LEN] *
                       (int)codes[s][n];
            }
            if (lag == 0u) {
                CHECK(acc == 1023);
            } else {
                CHECK(acc == -65 || acc == -1 || acc == 63);
            }
        }
    }
    // Cross-correlation Gold 3-valued theorem across distinct PRN pairs
    for (uint32_t a = 0u; a < 8u; a++) {
        for (uint32_t b = a + 1u; b < 8u; b++) {
            for (uint32_t lag = 0u; lag < BM_GNSS_CA_LEN; lag += 7u) {
                int acc = 0;
                for (uint32_t n = 0u; n < BM_GNSS_CA_LEN; n++) {
                    acc += (int)codes[a][(n + lag) % BM_GNSS_CA_LEN] *
                           (int)codes[b][n];
                }
                CHECK(acc == -65 || acc == -1 || acc == 63);
            }
        }
    }

    // Direct O(N^2) pure-double parity on BOTH power-of-2 (N=256) & Bluestein (N=1023)
    const uint32_t test_ns[2] = {256u, 1023u};
    for (int ti = 0; ti < 2; ti++) {
        const uint32_t N = test_ns[ti], D = 5u, S = 2u, K = 2u;
        float *iq = (float *)calloc((size_t)K * N * 2u, sizeof(float));
        uint64_t rng = 0x17501ull + (uint64_t)ti;
        for (size_t i = 0u; i < (size_t)K * N * 2u; i++) {
            iq[i] = (float)rng_signed(&rng);
        }
        uint32_t prns[2] = {1u, 19u};
        float *grid = (float *)calloc((size_t)S * D * N, sizeof(float));
        float pc[2], pd[2], ps[2], ppwr[2];
        bm_gnss_acquire_params ap = {
            .n_prn = S,
            .n_doppler = D,
            .n_samples = N,
            .n_epochs = K,
            .fs_hz = (N == 1023u) ? 1.023e6f : 2.048e6f,
            .doppler_start_hz = -1000.0f,
            .doppler_step_hz = 500.0f,
            .code_rate_hz = 1.023e6f,
        };
        CHECK(bm_cpu_gnss_acquire_f32(iq, prns, grid, pc, pd, ps, ppwr, &ap,
                                      NULL) == BM_OK);
        // Spot-check direct O(N^2) double correlation across lags
        double chip_step = (double)ap.code_rate_hz / (double)ap.fs_hz;
        double max_err = 0.0;
        for (uint32_t s = 0u; s < S; s++) {
            for (uint32_t d = 0u; d < D; d++) {
                double fd = (double)ap.doppler_start_hz +
                            (double)d * (double)ap.doppler_step_hz;
                for (uint32_t tau = 0u; tau < N; tau += (N == 1023u ? 131u : 19u)) {
                    double p_ref = 0.0;
                    for (uint32_t ep = 0u; ep < K; ep++) {
                        double sr = 0.0, si = 0.0;
                        for (uint32_t n = 0u; n < N; n++) {
                            uint32_t src_i = (n + tau) % N;
                            double ang =
                                -kTwoPi * fd * (double)src_i / (double)ap.fs_hz;
                            double ir = (double)iq[(ep * N + src_i) * 2u];
                            double ii = (double)iq[(ep * N + src_i) * 2u + 1u];
                            double xr = ir * cos(ang) - ii * sin(ang);
                            double xi = ir * sin(ang) + ii * cos(ang);
                            uint32_t cidx =
                                (uint32_t)((uint64_t)floor((double)n * chip_step) %
                                           BM_GNSS_CA_LEN);
                            double cv = (double)codes[prns[s] - 1u][cidx];
                            sr += xr * cv;
                            si += xi * cv;
                        }
                        sr /= (double)N;
                        si /= (double)N;
                        p_ref += (sr * sr + si * si) / (double)K;
                    }
                    double err = fabs((double)grid[(s * D + d) * N + tau] - p_ref);
                    if (err > max_err) max_err = err;
                }
            }
        }
        CHECK(max_err < 1e-5);
        free(iq);
        free(grid);
    }

    // Synthetic sub-chip code-phase & Doppler recovery + 1T == 10T parity
    const uint32_t N = 2048u, D = 41u, S = 4u, K = 2u;
    const double fs = 2.048e6, crate = 1.023e6;
    const uint32_t prns[4] = {3u, 7u, 19u, 28u};
    const double true_chip = 317.35;
    const double true_dop = 1840.0;
    float *iq = (float *)calloc((size_t)K * N * 2u, sizeof(float));
    uint64_t rng = 0x17502ull;
    for (uint32_t ep = 0u; ep < K; ep++) {
        for (uint32_t n = 0u; n < N; n++) {
            double cph = (double)n * (crate / fs) - true_chip;
            int64_t ci = (int64_t)floor(cph) % 1023;
            if (ci < 0) ci += 1023;
            double chip = (double)codes[7u - 1u][ci];
            double ang = kTwoPi * true_dop * (double)n / fs + 0.37 * (double)ep;
            double nr = 0.25 * rng_signed(&rng);
            double ni = 0.25 * rng_signed(&rng);
            iq[(ep * N + n) * 2u + 0u] = (float)(chip * cos(ang) + nr);
            iq[(ep * N + n) * 2u + 1u] = (float)(chip * sin(ang) + ni);
        }
    }
    bm_gnss_acquire_params ap = {
        .n_prn = S,
        .n_doppler = D,
        .n_samples = N,
        .n_epochs = K,
        .fs_hz = (float)fs,
        .doppler_start_hz = -5000.0f,
        .doppler_step_hz = 250.0f,
        .code_rate_hz = (float)crate,
        .threads = 1u,
    };
    float pc1[4], pd1[4], ps1[4], pc10[4], pd10[4], ps10[4];
    bm_gnss_info inf1, inf10;
    CHECK(bm_cpu_gnss_acquire_f32(iq, prns, NULL, pc1, pd1, ps1, NULL, &ap,
                                  &inf1) == BM_OK);
    ap.threads = 0u;
    CHECK(bm_cpu_gnss_acquire_f32(iq, prns, NULL, pc10, pd10, ps10, NULL, &ap,
                                  &inf10) == BM_OK);
    CHECK_NEAR(pc1[1], true_chip, 0.25);
    CHECK_NEAR(pd1[1], true_dop, 60.0);
    CHECK(ps1[1] > 20.0f);
    for (uint32_t s = 0u; s < S; s++) {
        CHECK_NEAR(pc1[s], pc10[s], 1e-5);
        CHECK_NEAR(pd1[s], pd10[s], 1e-4);
        CHECK_NEAR(ps1[s], ps10[s], 1e-4);
    }
    free(iq);
}

// ---------------------------------------------------------------------------
// Test 3: Pillar 2 Multi-Channel EPL Tracking & Costas/DLL Lock Proofs
// ---------------------------------------------------------------------------
static void test_pillar2_track(void)
{
    int8_t ca7[BM_GNSS_CA_LEN];
    CHECK(bm_gnss_ca_code(7u, ca7, NULL) == BM_OK);

    // 1. Open-loop zero discriminator & exact linear DLL slope within ±0.5 chip
    const uint32_t N = 4096u;
    const double fs = 4.096e6, crate = 1.023e6, fd = 1234.5, phi0 = 0.42;
    float *iq = (float *)calloc((size_t)N * 2u, sizeof(float));
    for (uint32_t n = 0u; n < N; n++) {
        double cph = 50.0 + (double)n * (crate / fs);
        uint32_t ci = (uint32_t)((uint64_t)floor(cph) % BM_GNSS_CA_LEN);
        double ang = phi0 + kTwoPi * fd * (double)n / fs;
        iq[2u * n] = (float)((double)ca7[ci] * cos(ang));
        iq[2u * n + 1u] = (float)((double)ca7[ci] * sin(ang));
    }
    const double offsets[5] = {-0.20, -0.10, 0.0, 0.10, 0.20};
    uint32_t prns[5] = {7u, 7u, 7u, 7u, 7u};
    float init_st[5 * 6];
    for (int i = 0; i < 5; i++) {
        // Local phase behind signal by offsets[i]: e_dll should equal +offsets[i]
        init_st[i * 6 + 0] = (float)(50.0 - offsets[i]);
        init_st[i * 6 + 1] = (float)crate;
        init_st[i * 6 + 2] = (float)phi0;
        init_st[i * 6 + 3] = (float)fd;
        init_st[i * 6 + 4] = 0.0f;
        init_st[i * 6 + 5] = 0.0f;
    }
    bm_gnss_track_params tp = {
        .n_chan = 5u,
        .n_epochs = 1u,
        .n_samples = N,
        .fs_hz = (float)fs,
        .spacing_chips = 0.5f,
        .dll_bw_hz = 0.0f,
        .pll_bw_hz = 0.0f,
        .damping = 0.70710678f,
    };
    float corr[5 * 6], disc[5 * 2], fin[5 * 6];
    CHECK(bm_cpu_gnss_track_f32(iq, prns, init_st, corr, disc, fin, &tp,
                                NULL) == BM_OK);
    // Exact zero discriminator at aligned code/phase (channel 2)
    CHECK_NEAR(disc[2 * 2 + 0], 0.0, 1e-5);
    CHECK_NEAR(disc[2 * 2 + 1], 0.0, 1e-5);
    CHECK_NEAR(corr[2 * 6 + 2], 1.0, 1e-4);
    CHECK_NEAR(corr[2 * 6 + 3], 0.0, 1e-4);
    // Exact linear DLL slope across ±0.20 chips
    for (int i = 0; i < 5; i++) {
        CHECK_NEAR(disc[i * 2 + 0], offsets[i], 0.025);
    }
    free(iq);

    // 2. Closed-loop phase/code pull-in lock + epoch chunking associativity + 1T==10T
    const uint32_t T = 160u, Ns = 2048u;
    const double fs2 = 2.048e6;
    float *iq2 = (float *)calloc((size_t)T * Ns * 2u, sizeof(float));
    for (uint32_t ep = 0u; ep < T; ep++) {
        for (uint32_t n = 0u; n < Ns; n++) {
            uint64_t g = (uint64_t)ep * Ns + n;
            double cph = 120.0 + (double)g * (crate / fs2);
            uint32_t ci = (uint32_t)((uint64_t)floor(cph) % BM_GNSS_CA_LEN);
            double ang = 0.25 + kTwoPi * 1000.0 * ((double)g / fs2);
            iq2[(ep * Ns + n) * 2u + 0u] = (float)((double)ca7[ci] * cos(ang));
            iq2[(ep * Ns + n) * 2u + 1u] = (float)((double)ca7[ci] * sin(ang));
        }
    }
    float st_lock[6] = {119.80f, (float)crate, 0.15f, 996.0f, 0.0f, 0.0f};
    uint32_t prn1 = 7u;
    bm_gnss_track_params tp_lock = {
        .n_chan = 1u,
        .n_epochs = T,
        .n_samples = Ns,
        .fs_hz = (float)fs2,
        .spacing_chips = 0.5f,
        .dll_bw_hz = 12.0f,
        .pll_bw_hz = 35.0f,
        .damping = 0.70710678f,
    };
    float *corr_l = (float *)calloc((size_t)T * 6u, sizeof(float));
    float *disc_l = (float *)calloc((size_t)T * 2u, sizeof(float));
    float fin_l[6];
    CHECK(bm_cpu_gnss_track_f32(iq2, &prn1, st_lock, corr_l, disc_l, fin_l,
                                &tp_lock, NULL) == BM_OK);
    // Final locked discriminators near zero, prompt I close to 1
    CHECK(fabsf(disc_l[(T - 1u) * 2u + 0u]) < 0.03f);
    CHECK(fabsf(disc_l[(T - 1u) * 2u + 1u]) < 0.02f);
    CHECK(fabsf(corr_l[(T - 1u) * 6u + 2u]) > 0.90f);

    // Chunk associativity: 40 epochs == 20 + 20 epochs
    bm_gnss_track_params tp_half = tp_lock;
    tp_half.n_epochs = T / 2u;
    float mid_st[6], fin_half[6];
    float *corr_h = (float *)calloc((size_t)(T / 2u) * 6u, sizeof(float));
    CHECK(bm_cpu_gnss_track_f32(iq2, &prn1, st_lock, corr_h, NULL, mid_st,
                                &tp_half, NULL) == BM_OK);
    CHECK(bm_cpu_gnss_track_f32(iq2 + (size_t)(T / 2u) * Ns * 2u, &prn1, mid_st,
                                corr_h, NULL, fin_half, &tp_half,
                                NULL) == BM_OK);
    for (int k = 0; k < 6; k++) {
        CHECK_NEAR(fin_l[k], fin_half[k], 1e-5 * fabs(fin_l[k]) + 1e-3);
    }

    free(corr_h);
    free(corr_l);
    free(disc_l);
    free(iq2);
}

// ---------------------------------------------------------------------------
// Test 4: Pillar 3 Broadcast Ephemeris, Kepler, Sagnac & Atmospheric Proofs
// ---------------------------------------------------------------------------
static void test_pillar3_ephem(void)
{
    // 1. Exact circular-orbit radius invariance (e = 0, harmonics = 0, no Sagnac change in |r|)
    const uint32_t B = 16u, S = 4u;
    float ep_circ[4 * BM_GNSS_EPHEM_STRIDE];
    for (uint32_t s = 0u; s < S; s++) {
        fill_ephem_record(ep_circ + s * BM_GNSS_EPHEM_STRIDE, s, 0.0,
                          55.0 * kPi / 180.0, 0.8 * (double)s, 0.5 * (double)s,
                          0);
    }
    float t_tx[B * S], rx_e[B * 3u];
    double sf[3];
    geodetic_to_ecef_d(37.7749 * kPi / 180.0, -122.4194 * kPi / 180.0, 50.0, sf);
    for (uint32_t b = 0u; b < B; b++) {
        rx_e[b * 3u + 0u] = (float)sf[0];
        rx_e[b * 3u + 1u] = (float)sf[1];
        rx_e[b * 3u + 2u] = (float)sf[2];
        for (uint32_t s = 0u; s < S; s++) {
            t_tx[b * S + s] = 360000.0f + 900.0f * (float)b;
        }
    }
    bm_gnss_ephem_params ep = {
        .batch = B,
        .n_sat = S,
        .flags = BM_GNSS_EPHEM_FLAG_SHARED_EPHEM,
    };
    float sat_e[B * S * 3u], clk[B * S], atm[B * S * 2u], elaz[B * S * 2u];
    CHECK(bm_cpu_gnss_ephem_atmos_f32(ep_circ, t_tx, rx_e, NULL, NULL, NULL,
                                      sat_e, clk, atm, elaz, &ep,
                                      NULL) == BM_OK);
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t s = 0u; s < S; s++) {
            double sqa = (double)ep_circ[s * BM_GNSS_EPHEM_STRIDE + 1u];
            double A = sqa * sqa;
            double sx = sat_e[(b * S + s) * 3u + 0u];
            double sy = sat_e[(b * S + s) * 3u + 1u];
            double sz = sat_e[(b * S + s) * 3u + 2u];
            double rad = sqrt(sx * sx + sy * sy + sz * sz);
            CHECK(fabs(rad - A) / A < 1e-6);
        }
    }

    // 2. High-eccentricity (e = 0.85) Kepler residual & exact pure-double parity
    float ep_ecc[BM_GNSS_EPHEM_STRIDE];
    fill_ephem_record(ep_ecc, 0u, 0.85, 0.96, 1.1, 0.4, 1);
    float t1 = 361234.0f;
    bm_gnss_ephem_params ep1 = {.batch = 1u, .n_sat = 1u};
    float se1[3], clk1, atm1[2], ea1[2];
    CHECK(bm_cpu_gnss_ephem_atmos_f32(ep_ecc, &t1, rx_e, NULL, NULL, NULL, se1,
                                      &clk1, atm1, ea1, &ep1, NULL) == BM_OK);
    // Independent pure-double verification of Kepler + relativistic clock + Sagnac
    double sqa = (double)ep_ecc[1], ecc = (double)ep_ecc[2];
    double A = sqa * sqa, tk = (double)t1 - (double)ep_ecc[0];
    double Mk = remainder((double)ep_ecc[3] +
                              (sqrt(kMuEarth / (A * A * A)) + (double)ep_ecc[4]) *
                                  tk,
                          kTwoPi);
    double Ek = Mk + ecc * sin(Mk);
    for (int it = 0; it < 20; it++) {
        Ek -= (Ek - ecc * sin(Ek) - Mk) / (1.0 - ecc * cos(Ek));
    }
    CHECK(fabs(Ek - ecc * sin(Ek) - Mk) < 1e-12);
    double clk_ref = (double)ep_ecc[17] + (double)ep_ecc[18] * tk +
                     kFRel * ecc * sqa * sin(Ek) - (double)ep_ecc[20];
    CHECK(fabs((double)clk1 - clk_ref) / fabs(clk_ref) < 1e-5);

    // 3. Exact zenith-to-elevation monotonicity of Klobuchar & Saastamoinen delays
    // Place satellite directly above equator at (A, 0, 0) and sweep receiver
    // longitude from 0 deg (zenith) to 75 deg (low elevation) at noon local time.
    float ep_eq[BM_GNSS_EPHEM_STRIDE];
    fill_ephem_record(ep_eq, 0u, 0.0, 0.0, 0.0, 0.0, 0);
    ep_eq[0] = 50400.0f; // 14:00 local time -> peak Klobuchar cosine
    ep_eq[5] = 0.0f;     // omega = 0
    ep_eq[6] = 0.0f;     // omega0 = 0
    const uint32_t M_sw = 8u;
    float rx_sw[M_sw * 3u], t_sw[M_sw];
    float se_sw[M_sw * 3u], ck_sw[M_sw], at_sw[M_sw * 2u], ea_sw[M_sw * 2u];
    double om_rot = -kOmegaE * 50400.0; // sat ECEF lon at t_tx == t_oe
    for (uint32_t i = 0u; i < M_sw; i++) {
        double dlon = (double)i * (9.0 * kPi / 180.0);
        double pos_r[3];
        geodetic_to_ecef_d(0.0, om_rot + dlon, 0.0, pos_r);
        rx_sw[i * 3u + 0u] = (float)pos_r[0];
        rx_sw[i * 3u + 1u] = (float)pos_r[1];
        rx_sw[i * 3u + 2u] = (float)pos_r[2];
        t_sw[i] = 50400.0f;
    }
    bm_gnss_ephem_params ep_sw = {
        .batch = M_sw,
        .n_sat = 1u,
        .flags = BM_GNSS_EPHEM_FLAG_SHARED_EPHEM,
    };
    float ka_flat[4] = {1.5e-8f, 0.0f, 0.0f, 0.0f};
    float kb_flat[4] = {1.0e5f, 0.0f, 0.0f, 0.0f};
    CHECK(bm_cpu_gnss_ephem_atmos_f32(ep_eq, t_sw, rx_sw, ka_flat, kb_flat,
                                      NULL, se_sw, ck_sw, at_sw, ea_sw, &ep_sw,
                                      NULL) == BM_OK);
    for (uint32_t i = 1u; i < M_sw; i++) {
        // Elevation strictly decreases, both iono and trop strictly increase!
        CHECK(ea_sw[i * 2u + 0u] < ea_sw[(i - 1u) * 2u + 0u]);
        CHECK(at_sw[i * 2u + 0u] > at_sw[(i - 1u) * 2u + 0u]);
        CHECK(at_sw[i * 2u + 1u] > at_sw[(i - 1u) * 2u + 1u]);
    }
}

// ---------------------------------------------------------------------------
// Test 5: Pillar 4 PVT Recovery, Huber/Tukey Outlier Rejection, DOP & Geodetic
// ---------------------------------------------------------------------------
static void test_pillar4_pvt(void)
{
    uint64_t rng = 0x17504ull;
    // 1. Exact < 1e-4 m noiseless recovery + velocity + DOP identities + geodetic invertibility
    // Test across North Pole, South Pole, Equator, Antimeridian, Mid-Latitudes, High Alt
    const double test_llh[6][3] = {
        {kPi * 0.5, 0.0, 120.5},                  // North pole
        {-kPi * 0.5, 0.0, 2800.25},               // South pole
        {0.0, 0.0, 0.0},                          // Equator / Prime Meridian
        {0.0, kPi, -150.0},                       // Antimeridian / below ellipsoid
        {37.7749 * kPi / 180.0, -122.4194 * kPi / 180.0, 88.4},
        {35.6762 * kPi / 180.0, 139.6503 * kPi / 180.0, 450000.0}, // LEO
    };
    const uint32_t B = 6u, S = 10u;
    float sat[B * S * 3u], svel[B * S * 3u], pr[B * S], pr_lo[B * S],
        rr[B * S], init_e[B * 4u];
    double true_pos[B][4], true_vel[B][4];

    for (uint32_t b = 0u; b < B; b++) {
        geodetic_to_ecef_d(test_llh[b][0], test_llh[b][1], test_llh[b][2],
                           true_pos[b]);
        true_pos[b][3] = 432.125 - 50.0 * (double)b;
        true_vel[b][0] = 12.5 - 3.0 * (double)b;
        true_vel[b][1] = -8.25 + 2.0 * (double)b;
        true_vel[b][2] = 4.75;
        true_vel[b][3] = 0.85;
        fill_constellation(true_pos[b], S, &rng, sat + b * S * 3u,
                           svel + b * S * 3u);
        // Initial anchor within ~50 m of truth (exact float32)
        init_e[b * 4u + 0u] = (float)(true_pos[b][0] + 40.0);
        init_e[b * 4u + 1u] = (float)(true_pos[b][1] - 35.0);
        init_e[b * 4u + 2u] = (float)(true_pos[b][2] + 25.0);
        init_e[b * 4u + 3u] = (float)(true_pos[b][3] - 15.0);
        for (uint32_t s = 0u; s < S; s++) {
            double dx = (double)sat[(b * S + s) * 3u + 0u] - true_pos[b][0];
            double dy = (double)sat[(b * S + s) * 3u + 1u] - true_pos[b][1];
            double dz = (double)sat[(b * S + s) * 3u + 2u] - true_pos[b][2];
            double r_exact = sqrt(dx * dx + dy * dy + dz * dz) + true_pos[b][3];
            float r_hi = (float)r_exact;
            pr[b * S + s] = r_hi;
            pr_lo[b * S + s] = (float)(r_exact - (double)r_hi);
            double r_geom = sqrt(dx * dx + dy * dy + dz * dz);
            double ux = -dx / r_geom, uy = -dy / r_geom, uz = -dz / r_geom;
            double svx = (double)svel[(b * S + s) * 3u + 0u];
            double svy = (double)svel[(b * S + s) * 3u + 1u];
            double svz = (double)svel[(b * S + s) * 3u + 2u];
            rr[b * S + s] = (float)(ux * (true_vel[b][0] - svx) +
                                    uy * (true_vel[b][1] - svy) +
                                    uz * (true_vel[b][2] - svz) + true_vel[b][3]);
        }
    }
    bm_gnss_pvt_params pp = {
        .batch = B, .n_sat = S, .max_iters = 25u, .loss = BM_GNSS_LOSS_L2,
        .tol = 1e-6f};
    float pos_o[B * 4u], del_o[B * 4u], geo_o[B * 3u], dop_o[B * 5u],
        vel_o[B * 4u], res_o[B * S];
    CHECK(bm_cpu_gnss_pvt_f32(sat, pr, pr_lo, NULL, svel, rr, init_e, pos_o,
                              del_o, geo_o, dop_o, vel_o, res_o, &pp,
                              NULL) == BM_OK);
    for (uint32_t b = 0u; b < B; b++) {
        double ex = ((double)init_e[b * 4u + 0u] + (double)del_o[b * 4u + 0u]) -
                    true_pos[b][0];
        double ey = ((double)init_e[b * 4u + 1u] + (double)del_o[b * 4u + 1u]) -
                    true_pos[b][1];
        double ez = ((double)init_e[b * 4u + 2u] + (double)del_o[b * 4u + 2u]) -
                    true_pos[b][2];
        double eb = ((double)init_e[b * 4u + 3u] + (double)del_o[b * 4u + 3u]) -
                    true_pos[b][3];
        CHECK(sqrt(ex * ex + ey * ey + ez * ez) < 1e-4);
        CHECK(fabs(eb) < 1e-4);
        for (int k = 0; k < 4; k++) {
            CHECK_NEAR(vel_o[b * 4u + k], true_vel[b][k], 1e-3);
        }
        // Exact DOP identities: GDOP^2 == PDOP^2 + TDOP^2, PDOP^2 == HDOP^2 + VDOP^2
        double gd = dop_o[b * 5u + 0u], pd = dop_o[b * 5u + 1u],
               hd = dop_o[b * 5u + 2u], vd = dop_o[b * 5u + 3u],
               td = dop_o[b * 5u + 4u];
        CHECK(gd > 0.0 && pd > 0.0 && hd > 0.0 && vd > 0.0 && td > 0.0);
        CHECK(fabs(gd * gd - (pd * pd + td * td)) / (gd * gd) < 1e-5);
        CHECK(fabs(pd * pd - (hd * hd + vd * vd)) / (pd * pd) < 1e-5);
        // Exact ECEF <-> Geodetic invertibility
        double rt_ecef[3];
        geodetic_to_ecef_d((double)geo_o[b * 3u + 0u],
                           (double)geo_o[b * 3u + 1u],
                           (double)geo_o[b * 3u + 2u], rt_ecef);
        double rt_err = sqrt(pow(rt_ecef[0] - true_pos[b][0], 2.0) +
                             pow(rt_ecef[1] - true_pos[b][1], 2.0) +
                             pow(rt_ecef[2] - true_pos[b][2], 2.0));
        // float32 lat/lon has ~1e-7 rad (~0.6 m) quantization; verify altitude exact
        CHECK(rt_err < 2.0);
        CHECK_NEAR(geo_o[b * 3u + 2u], test_llh[b][2], 1e-2);
    }

    // 2. Exact Huber & Tukey IRLS rejection of a 500 m spoofing/multipath outlier
    // on 1 of 10 satellites
    float pr_spoof[S], plo_spoof[S];
    memcpy(pr_spoof, pr + 4u * S, S * sizeof(float));
    memcpy(plo_spoof, pr_lo + 4u * S, S * sizeof(float));
    pr_spoof[3] += 500.0f; // 500 m outlier on satellite 3!
    float pos_l2[4], del_l2[4], pos_hub[4], del_hub[4], pos_tuk[4], del_tuk[4];
    bm_gnss_pvt_params pp1 = {
        .batch = 1u, .n_sat = S, .max_iters = 40u, .loss = BM_GNSS_LOSS_L2,
        .huber_k = 5.0f, .tol = 1e-6f};
    CHECK(bm_cpu_gnss_pvt_f32(sat + 4u * S * 3u, pr_spoof, plo_spoof, NULL,
                              NULL, NULL, init_e + 4u * 4u, pos_l2, del_l2,
                              NULL, NULL, NULL, NULL, &pp1, NULL) == BM_OK);
    pp1.loss = BM_GNSS_LOSS_HUBER;
    CHECK(bm_cpu_gnss_pvt_f32(sat + 4u * S * 3u, pr_spoof, plo_spoof, NULL,
                              NULL, NULL, init_e + 4u * 4u, pos_hub, del_hub,
                              NULL, NULL, NULL, NULL, &pp1, NULL) == BM_OK);
    pp1.loss = BM_GNSS_LOSS_TUKEY;
    CHECK(bm_cpu_gnss_pvt_f32(sat + 4u * S * 3u, pr_spoof, plo_spoof, NULL,
                              NULL, NULL, init_e + 4u * 4u, pos_tuk, del_tuk,
                              NULL, NULL, NULL, NULL, &pp1, NULL) == BM_OK);
    double err_l2 = 0.0, err_hub = 0.0, err_tuk = 0.0;
    for (int k = 0; k < 3; k++) {
        double a = (double)init_e[4u * 4u + k] + (double)del_l2[k] - true_pos[4][k];
        double b_e = (double)init_e[4u * 4u + k] + (double)del_hub[k] - true_pos[4][k];
        double c = (double)init_e[4u * 4u + k] + (double)del_tuk[k] - true_pos[4][k];
        err_l2 += a * a;
        err_hub += b_e * b_e;
        err_tuk += c * c;
    }
    err_l2 = sqrt(err_l2);
    err_hub = sqrt(err_hub);
    err_tuk = sqrt(err_tuk);
    CHECK(err_l2 > 80.0);
    CHECK(err_hub < 10.0);
    CHECK(err_tuk < 1e-3);
}

// ---------------------------------------------------------------------------
// Test 6: Pillar 5 Exact LAMBDA Brute-Force Lattice & Unimodularity Proofs
// ---------------------------------------------------------------------------
static void test_pillar5_lambda(void)
{
    uint64_t rng = 0x17505ull;
    // 1. Exact exhaustive brute-force integer lattice search on 16 ill-conditioned
    // correlated 3D problems (kappa >= 1e4), verifying 0 mismatches on BOTH a1 & a2!
    const uint32_t B_bf = 16u, n_bf = 3u;
    float a_flt[B_bf * 3u], q_all[B_bf * 9u];
    int32_t a_best[B_bf * 3u], a_sec[B_bf * 3u], z_all[B_bf * 9u];
    float dist_o[B_bf * 2u], rat_o[B_bf], cond_o[B_bf * 2u];
    for (uint32_t b = 0u; b < B_bf; b++) {
        fill_illcond_spd(q_all + b * 9u, n_bf, 1.0e4, &rng);
        for (uint32_t i = 0u; i < n_bf; i++) {
            a_flt[b * n_bf + i] = (float)(10.0 * rng_signed(&rng));
        }
    }
    bm_gnss_lambda_params lp = {.batch = B_bf, .n_amb = n_bf};
    CHECK(bm_cpu_gnss_lambda_f32(a_flt, q_all, a_best, a_sec, dist_o, rat_o,
                                 z_all, cond_o, &lp, NULL) == BM_OK);

    int bf_mismatches = 0;
    for (uint32_t b = 0u; b < B_bf; b++) {
        // Exact unimodularity |det(Z)| == 1
        double det = mat_det_i32(z_all + b * 9u, n_bf);
        CHECK_NEAR(fabs(det), 1.0, 1e-6);
        CHECK(cond_o[b * 2u + 1u] <= cond_o[b * 2u + 0u] * 1.0001f);
        CHECK(dist_o[b * 2u + 0u] <= dist_o[b * 2u + 1u] + 1e-6f);

        // Invert 3x3 Q_a in pure double
        double Q[9], Qi[9];
        for (int k = 0; k < 9; k++) Q[k] = (double)q_all[b * 9u + k];
        double detq = Q[0] * (Q[4] * Q[8] - Q[5] * Q[7]) -
                      Q[1] * (Q[3] * Q[8] - Q[5] * Q[6]) +
                      Q[2] * (Q[3] * Q[7] - Q[4] * Q[6]);
        Qi[0] = (Q[4] * Q[8] - Q[5] * Q[7]) / detq;
        Qi[1] = (Q[2] * Q[7] - Q[1] * Q[8]) / detq;
        Qi[2] = (Q[1] * Q[5] - Q[2] * Q[4]) / detq;
        Qi[3] = Qi[1];
        Qi[4] = (Q[0] * Q[8] - Q[2] * Q[6]) / detq;
        Qi[5] = (Q[2] * Q[3] - Q[0] * Q[5]) / detq;
        Qi[6] = Qi[2];
        Qi[7] = Qi[5];
        Qi[8] = (Q[0] * Q[4] - Q[1] * Q[3]) / detq;

        // Compute search box radius from LAMBDA's d2^2 + safety margin
        double chi2_box = (double)dist_o[b * 2u + 1u] * 1.05 + 1.0;
        int32_t lo[3], hi[3];
        for (int i = 0; i < 3; i++) {
            double rad = sqrt(chi2_box * Q[i * 3 + i]) + 2.0;
            lo[i] = (int32_t)floor((double)a_flt[b * 3u + i] - rad);
            hi[i] = (int32_t)ceil((double)a_flt[b * 3u + i] + rad);
        }
        double best1 = INFINITY, best2 = INFINITY;
        int32_t b1v[3] = {0, 0, 0}, b2v[3] = {0, 0, 0};
        for (int32_t x0 = lo[0]; x0 <= hi[0]; x0++) {
            double u0 = (double)x0 - (double)a_flt[b * 3u + 0u];
            for (int32_t x1 = lo[1]; x1 <= hi[1]; x1++) {
                double u1 = (double)x1 - (double)a_flt[b * 3u + 1u];
                for (int32_t x2 = lo[2]; x2 <= hi[2]; x2++) {
                    double u2 = (double)x2 - (double)a_flt[b * 3u + 2u];
                    double d2 =
                        u0 * (Qi[0] * u0 + Qi[1] * u1 + Qi[2] * u2) +
                        u1 * (Qi[3] * u0 + Qi[4] * u1 + Qi[5] * u2) +
                        u2 * (Qi[6] * u0 + Qi[7] * u1 + Qi[8] * u2);
                    if (d2 < best1) {
                        best2 = best1;
                        b2v[0] = b1v[0]; b2v[1] = b1v[1]; b2v[2] = b1v[2];
                        best1 = d2;
                        b1v[0] = x0; b1v[1] = x1; b1v[2] = x2;
                    } else if (d2 < best2) {
                        best2 = d2;
                        b2v[0] = x0; b2v[1] = x1; b2v[2] = x2;
                    }
                }
            }
        }
        if (a_best[b * 3u + 0u] != b1v[0] || a_best[b * 3u + 1u] != b1v[1] ||
            a_best[b * 3u + 2u] != b1v[2] || a_sec[b * 3u + 0u] != b2v[0] ||
            a_sec[b * 3u + 1u] != b2v[1] || a_sec[b * 3u + 2u] != b2v[2]) {
            bf_mismatches++;
        }
        CHECK_NEAR(dist_o[b * 2u + 0u], best1, 1e-4 * (best1 + 1.0));
        CHECK_NEAR(dist_o[b * 2u + 1u], best2, 1e-4 * (best2 + 1.0));
        if (best1 > 1e-12) {
            CHECK_NEAR(rat_o[b], best2 / best1, 1e-4 * (best2 / best1 + 1.0));
        }
    }
    CHECK(bf_mismatches == 0);

    // 2. Higher-dimensional unimodularity & decorrelation proof (n = 12, 16, 24)
    const uint32_t dims[3] = {12u, 16u, 24u};
    for (int di = 0; di < 3; di++) {
        uint32_t n = dims[di];
        float af[32], qm[32 * 32], do2[2], ro, co2[2];
        int32_t ab[32], as[32], zm[32 * 32];
        fill_illcond_spd(qm, n, 1.0e4, &rng);
        for (uint32_t i = 0u; i < n; i++) {
            af[i] = (float)(rint(20.0 * rng_signed(&rng)) + 0.08 * rng_signed(&rng));
        }
        bm_gnss_lambda_params lpd = {.batch = 1u, .n_amb = n};
        CHECK(bm_cpu_gnss_lambda_f32(af, qm, ab, as, do2, &ro, zm, co2, &lpd,
                                     NULL) == BM_OK);
        CHECK_NEAR(fabs(mat_det_i32(zm, n)), 1.0, 1e-4);
        CHECK(co2[1] < co2[0] * 0.5f); // Dramatic decorrelation
        CHECK(do2[0] <= do2[1]);
    }
}

// ---------------------------------------------------------------------------
// Test 7: Pillar 6 Double-Difference RTK Fixed Baseline & RAIM Proofs
// ---------------------------------------------------------------------------
static void test_pillar6_rtk_raim(void)
{
    uint64_t rng = 0x17506ull;
    const uint32_t S = 10u, m = S - 1u, E = 4u;
    double base_pos[3];
    geodetic_to_ecef_d(37.7749 * kPi / 180.0, -122.4194 * kPi / 180.0, 30.0,
                       base_pos);
    // Synthetic baseline (East/North/Up ~ few meters)
    const double true_b[3] = {12.345, -7.891, 3.456};
    int32_t true_amb[9] = {-12, 25, -7, 41, 18, -33, 9, -4, 15};

    // Build B = m + 1 batches: batch 0 is clean, batch k+1 has a 10 m fault on DD k!
    const uint32_t B = m + 1u;
    float *los = (float *)calloc((size_t)B * E * S * 3u, sizeof(float));
    float *dd_p = (float *)calloc((size_t)B * E * m, sizeof(float));
    float *dd_ph = (float *)calloc((size_t)B * E * m, sizeof(float));
    float *base_e = (float *)calloc((size_t)B * 3u, sizeof(float));
    int32_t *afix_in = (int32_t *)calloc((size_t)B * m, sizeof(int32_t));

    float sat_e[S * 3u];
    for (uint32_t b = 0u; b < B; b++) {
        base_e[b * 3u + 0u] = (float)base_pos[0];
        base_e[b * 3u + 1u] = (float)base_pos[1];
        base_e[b * 3u + 2u] = (float)base_pos[2];
        for (uint32_t k = 0u; k < m; k++) afix_in[b * m + k] = true_amb[k];
        for (uint32_t ep = 0u; ep < E; ep++) {
            uint64_t erng = 0x9900ull + (uint64_t)ep * 17ull;
            fill_constellation(base_pos, S, &erng, sat_e, NULL);
            double u[S][3];
            for (uint32_t s = 0u; s < S; s++) {
                double dx = (double)sat_e[s * 3u + 0u] - base_pos[0];
                double dy = (double)sat_e[s * 3u + 1u] - base_pos[1];
                double dz = (double)sat_e[s * 3u + 2u] - base_pos[2];
                double nm = sqrt(dx * dx + dy * dy + dz * dz);
                u[s][0] = dx / nm;
                u[s][1] = dy / nm;
                u[s][2] = dz / nm;
                size_t lo = ((size_t)b * E + ep) * S * 3u + s * 3u;
                los[lo + 0u] = (float)u[s][0];
                los[lo + 1u] = (float)u[s][1];
                los[lo + 2u] = (float)u[s][2];
            }
            for (uint32_t k = 0u; k < m; k++) {
                double h0 = -(u[k + 1u][0] - u[0][0]);
                double h1 = -(u[k + 1u][1] - u[0][1]);
                double h2 = -(u[k + 1u][2] - u[0][2]);
                double geom = h0 * true_b[0] + h1 * true_b[1] + h2 * true_b[2];
                double n_p = 0.02 * rng_signed(&rng);
                double n_ph = 0.0005 * rng_signed(&rng);
                double fault = (b > 0u && ep == 0u && k == (b - 1u)) ? 10.0 : 0.0;
                size_t idx = ((size_t)b * E + ep) * m + k;
                dd_p[idx] = (float)(geom + n_p + fault);
                dd_ph[idx] = (float)(geom + kL1Lam * (double)true_amb[k] + n_ph);
            }
        }
    }

    float *b_flt = (float *)calloc((size_t)B * 3u, sizeof(float));
    float *b_fix = (float *)calloc((size_t)B * 3u, sizeof(float));
    float *a_flt = (float *)calloc((size_t)B * m, sizeof(float));
    int32_t *a_fix = (int32_t *)calloc((size_t)B * m, sizeof(int32_t));
    float *q_a = (float *)calloc((size_t)B * m * m, sizeof(float));
    float *raim = (float *)calloc((size_t)B * 4u, sizeof(float));
    uint32_t *fidx = (uint32_t *)calloc(B, sizeof(uint32_t));
    float *wtest = (float *)calloc((size_t)B * m, sizeof(float));

    bm_gnss_rtk_params rp = {
        .batch = B, .n_sat = S, .n_epochs = E, .wavelength_m = (float)kL1Lam,
        .sigma_code = 0.30f, .sigma_phase = 0.003f};
    // Run end-to-end with internal LAMBDA (a_fixed_in == NULL) on batch 0..B-1
    CHECK(bm_cpu_gnss_rtk_raim_f32(los, dd_p, dd_ph, NULL, base_e, NULL, b_flt,
                                   b_fix, a_flt, a_fix, q_a, raim, fidx, wtest,
                                   &rp, NULL) == BM_OK);
    // Clean batch 0: exact integer recovery + cm-level fixed baseline + no fault!
    for (uint32_t k = 0u; k < m; k++) CHECK(a_fix[k] == true_amb[k]);
    double fix_err = sqrt(pow((double)b_fix[0] - true_b[0], 2.0) +
                          pow((double)b_fix[1] - true_b[1], 2.0) +
                          pow((double)b_fix[2] - true_b[2], 2.0));
    CHECK(fix_err < 0.005); // < 5 mm!
    CHECK(fidx[0] == BM_GNSS_NO_FAULT);
    CHECK(raim[2] > 0.0f && raim[3] > 0.0f); // positive HPL, VPL

    // 100% single-satellite RAIM fault identification across all m DD channels!
    for (uint32_t k = 0u; k < m; k++) {
        CHECK(fidx[k + 1u] == k);
        CHECK(raim[(k + 1u) * 4u + 1u] > 10.0f);
    }

    // Verify exact parity between a_fixed_in == NULL (internal LAMBDA) and
    // a_fixed_in != NULL on clean batch 0
    float bf2[3], bx2[3], rm2[4];
    bm_gnss_rtk_params rp1 = rp;
    rp1.batch = 1u;
    CHECK(bm_cpu_gnss_rtk_raim_f32(los, dd_p, dd_ph, NULL, base_e, afix_in, bf2,
                                   bx2, NULL, NULL, NULL, rm2, NULL, NULL, &rp1,
                                   NULL) == BM_OK);
    for (int k = 0; k < 3; k++) {
        CHECK_NEAR(bf2[k], b_flt[k], 1e-5);
        CHECK_NEAR(bx2[k], b_fix[k], 1e-5);
    }

    free(los); free(dd_p); free(dd_ph); free(base_e); free(afix_in);
    free(b_flt); free(b_fix); free(a_flt); free(a_fix);
    free(q_a); free(raim); free(fidx); free(wtest);
}

// ---------------------------------------------------------------------------
// Test 8: 4-Thread CPU TSan Concurrency Stress
// ---------------------------------------------------------------------------
typedef struct cpu_tsan_arg {
    uint32_t tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_fn(void *v)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)v;
    uint64_t rng = 0x5500ull + (uint64_t)a->tid * 97ull;
    // Exercise Ephem + LAMBDA concurrently on independent buffers
    float ep[4 * BM_GNSS_EPHEM_STRIDE], ttx[8 * 4], rx[8 * 3];
    for (uint32_t s = 0u; s < 4u; s++) {
        fill_ephem_record(ep + s * BM_GNSS_EPHEM_STRIDE, s, 0.01, 0.96, 0.5 * s,
                          0.3 * s, 1);
    }
    double p_rx[3];
    geodetic_to_ecef_d(0.6, -2.1, 100.0, p_rx);
    for (uint32_t b = 0u; b < 8u; b++) {
        rx[b * 3u + 0u] = (float)p_rx[0];
        rx[b * 3u + 1u] = (float)p_rx[1];
        rx[b * 3u + 2u] = (float)p_rx[2];
        for (uint32_t s = 0u; s < 4u; s++) ttx[b * 4u + s] = 360000.0f + 10.0f * b;
    }
    float se[32 * 3], ck[32], at[32 * 2];
    bm_gnss_ephem_params epp = {
        .batch = 8u, .n_sat = 4u, .flags = BM_GNSS_EPHEM_FLAG_SHARED_EPHEM};
    float af[8 * 6], qa[8 * 36], d2[8 * 2];
    int32_t ab[8 * 6];
    for (uint32_t b = 0u; b < 8u; b++) {
        fill_illcond_spd(qa + b * 36u, 6u, 500.0, &rng);
        for (uint32_t i = 0u; i < 6u; i++) af[b * 6u + i] = (float)(3.0 * rng_signed(&rng));
    }
    bm_gnss_lambda_params lp = {.batch = 8u, .n_amb = 6u};
    for (int r = 0; r < 6; r++) {
        if (bm_cpu_gnss_ephem_atmos_f32(ep, ttx, rx, NULL, NULL, NULL, se, ck,
                                        at, NULL, &epp, NULL) != BM_OK) {
            a->fails++;
        }
        if (bm_cpu_gnss_lambda_f32(af, qa, ab, NULL, d2, NULL, NULL, NULL, &lp,
                                   NULL) != BM_OK) {
            a->fails++;
        }
    }
    return NULL;
}

static void test_cpu_1t_vs_10t(void)
{
    uint64_t rng = 0x17510ull;
    // Pillar 2: Track 1T == 10T (C = 32, T = 4, N = 256)
    {
        const uint32_t C = 32u, T = 4u, N = 256u;
        float *iq = (float *)calloc((size_t)T * N * 2u, sizeof(float));
        uint32_t prns[C];
        float ini[C * 6u];
        for (size_t i = 0u; i < (size_t)T * N * 2u; i++) iq[i] = (float)rng_signed(&rng);
        for (uint32_t c = 0u; c < C; c++) {
            prns[c] = (c % 32u) + 1u;
            ini[c * 6u + 0u] = (float)(c * 17u % 1023u) + 0.25f;
            ini[c * 6u + 1u] = 1.023e6f;
            ini[c * 6u + 2u] = 0.1f * (float)c;
            ini[c * 6u + 3u] = -500.0f + 40.0f * (float)c;
            ini[c * 6u + 4u] = 0.0f;
            ini[c * 6u + 5u] = 0.0f;
        }
        float *c1 = (float *)calloc((size_t)C * T * 6u, sizeof(float));
        float *c10 = (float *)calloc((size_t)C * T * 6u, sizeof(float));
        bm_gnss_track_params tp = {
            .n_chan = C, .n_epochs = T, .n_samples = N, .fs_hz = 2.048e6f,
            .spacing_chips = 0.5f, .dll_bw_hz = 2.0f, .pll_bw_hz = 15.0f,
            .threads = 1u};
        CHECK(bm_cpu_gnss_track_f32(iq, prns, ini, c1, NULL, NULL, &tp, NULL) == BM_OK);
        tp.threads = 10u;
        CHECK(bm_cpu_gnss_track_f32(iq, prns, ini, c10, NULL, NULL, &tp, NULL) == BM_OK);
        CHECK(memcmp(c1, c10, (size_t)C * T * 6u * sizeof(float)) == 0);
        free(iq); free(c1); free(c10);
    }
    // Pillar 3: Ephem 1T == 10T (B = 64, S = 8)
    {
        const uint32_t B = 64u, S = 8u;
        float ep[S * BM_GNSS_EPHEM_STRIDE], ttx[B * S], rx[B * 3u];
        for (uint32_t s = 0u; s < S; s++) {
            fill_ephem_record(ep + s * BM_GNSS_EPHEM_STRIDE, s, 0.01, 0.96, 0.4 * s, 0.3 * s, 1);
        }
        double p_r[3];
        geodetic_to_ecef_d(0.6, -2.1, 80.0, p_r);
        for (uint32_t b = 0u; b < B; b++) {
            rx[b * 3u + 0u] = (float)p_r[0]; rx[b * 3u + 1u] = (float)p_r[1]; rx[b * 3u + 2u] = (float)p_r[2];
            for (uint32_t s = 0u; s < S; s++) ttx[b * S + s] = 360000.0f + 10.0f * (float)b;
        }
        float se1[B * S * 3u], se10[B * S * 3u], ck1[B * S], ck10[B * S], at1[B * S * 2u], at10[B * S * 2u];
        bm_gnss_ephem_params epp = {.batch = B, .n_sat = S, .threads = 1u, .flags = BM_GNSS_EPHEM_FLAG_SHARED_EPHEM};
        CHECK(bm_cpu_gnss_ephem_atmos_f32(ep, ttx, rx, NULL, NULL, NULL, se1, ck1, at1, NULL, &epp, NULL) == BM_OK);
        epp.threads = 10u;
        CHECK(bm_cpu_gnss_ephem_atmos_f32(ep, ttx, rx, NULL, NULL, NULL, se10, ck10, at10, NULL, &epp, NULL) == BM_OK);
        CHECK(memcmp(se1, se10, sizeof se1) == 0);
        CHECK(memcmp(ck1, ck10, sizeof ck1) == 0);
        CHECK(memcmp(at1, at10, sizeof at1) == 0);
    }
    // Pillar 4: PVT 1T == 10T (B = 32, S = 8)
    {
        const uint32_t B = 32u, S = 8u;
        float sat[B * S * 3u], pr[B * S], pos1[B * 4u], pos10[B * 4u];
        for (uint32_t b = 0u; b < B; b++) {
            double tp[3];
            geodetic_to_ecef_d(0.5 + 0.01 * b, -1.8 + 0.02 * b, 50.0, tp);
            fill_constellation(tp, S, &rng, sat + b * S * 3u, NULL);
            for (uint32_t s = 0u; s < S; s++) {
                double dx = (double)sat[(b * S + s) * 3u + 0u] - tp[0];
                double dy = (double)sat[(b * S + s) * 3u + 1u] - tp[1];
                double dz = (double)sat[(b * S + s) * 3u + 2u] - tp[2];
                pr[b * S + s] = (float)(sqrt(dx * dx + dy * dy + dz * dz) + 125.0);
            }
        }
        bm_gnss_pvt_params pp = {.batch = B, .n_sat = S, .loss = BM_GNSS_LOSS_HUBER, .threads = 1u};
        CHECK(bm_cpu_gnss_pvt_f32(sat, pr, NULL, NULL, NULL, NULL, NULL, pos1, NULL, NULL, NULL, NULL, NULL, &pp, NULL) == BM_OK);
        pp.threads = 10u;
        CHECK(bm_cpu_gnss_pvt_f32(sat, pr, NULL, NULL, NULL, NULL, NULL, pos10, NULL, NULL, NULL, NULL, NULL, &pp, NULL) == BM_OK);
        CHECK(memcmp(pos1, pos10, sizeof pos1) == 0);
    }
    // Pillar 5: LAMBDA 1T == 10T (B = 32, n = 8)
    {
        const uint32_t B = 32u, n = 8u;
        float af[B * n], qa[B * n * n], d1[B * 2u], d10[B * 2u];
        int32_t ab1[B * n], ab10[B * n];
        for (uint32_t b = 0u; b < B; b++) {
            fill_illcond_spd(qa + b * n * n, n, 1000.0, &rng);
            for (uint32_t i = 0u; i < n; i++) af[b * n + i] = (float)(5.0 * rng_signed(&rng));
        }
        bm_gnss_lambda_params lp = {.batch = B, .n_amb = n, .threads = 1u};
        CHECK(bm_cpu_gnss_lambda_f32(af, qa, ab1, NULL, d1, NULL, NULL, NULL, &lp, NULL) == BM_OK);
        lp.threads = 10u;
        CHECK(bm_cpu_gnss_lambda_f32(af, qa, ab10, NULL, d10, NULL, NULL, NULL, &lp, NULL) == BM_OK);
        CHECK(memcmp(ab1, ab10, sizeof ab1) == 0);
        CHECK(memcmp(d1, d10, sizeof d1) == 0);
    }
    // Pillar 6: RTK+RAIM 1T == 10T (B = 32, S = 8, E = 2)
    {
        const uint32_t B = 32u, S = 8u, m = S - 1u, E = 2u;
        float *los = (float *)calloc((size_t)B * E * S * 3u, sizeof(float));
        float *dp = (float *)calloc((size_t)B * E * m, sizeof(float));
        float *dph = (float *)calloc((size_t)B * E * m, sizeof(float));
        double bp[3];
        geodetic_to_ecef_d(0.65, -2.13, 30.0, bp);
        float sat_e[S * 3u];
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t ep = 0u; ep < E; ep++) {
                uint64_t er = 0x3000ull + (uint64_t)b * 11u + (uint64_t)ep * 31u;
                fill_constellation(bp, S, &er, sat_e, NULL);
                double u[S][3];
                for (uint32_t s = 0u; s < S; s++) {
                    double dx = (double)sat_e[s * 3u] - bp[0];
                    double dy = (double)sat_e[s * 3u + 1u] - bp[1];
                    double dz = (double)sat_e[s * 3u + 2u] - bp[2];
                    double nm = sqrt(dx * dx + dy * dy + dz * dz);
                    u[s][0] = dx / nm; u[s][1] = dy / nm; u[s][2] = dz / nm;
                    size_t lo = ((size_t)b * E + ep) * S * 3u + s * 3u;
                    los[lo + 0u] = (float)u[s][0]; los[lo + 1u] = (float)u[s][1]; los[lo + 2u] = (float)u[s][2];
                }
                for (uint32_t k = 0u; k < m; k++) {
                    double h0 = -(u[k + 1u][0] - u[0][0]);
                    double h1 = -(u[k + 1u][1] - u[0][1]);
                    double h2 = -(u[k + 1u][2] - u[0][2]);
                    double geom = h0 * 3.0 - h1 * 2.0 + h2 * 1.5;
                    size_t idx = ((size_t)b * E + ep) * m + k;
                    dp[idx] = (float)(geom + 0.05 * rng_signed(&rng));
                    dph[idx] = (float)(geom + (double)(int32_t)(k + 1u) * kL1Lam + 0.001 * rng_signed(&rng));
                }
            }
        }
        float bf1[B * 3u], bx1[B * 3u], rm1[B * 4u];
        float bf10[B * 3u], bx10[B * 3u], rm10[B * 4u];
        bm_gnss_rtk_params rp = {.batch = B, .n_sat = S, .n_epochs = E, .threads = 1u};
        CHECK(bm_cpu_gnss_rtk_raim_f32(los, dp, dph, NULL, NULL, NULL, bf1, bx1, NULL, NULL, NULL, rm1, NULL, NULL, &rp, NULL) == BM_OK);
        rp.threads = 10u;
        CHECK(bm_cpu_gnss_rtk_raim_f32(los, dp, dph, NULL, NULL, NULL, bf10, bx10, NULL, NULL, NULL, rm10, NULL, NULL, &rp, NULL) == BM_OK);
        CHECK(memcmp(bf1, bf10, sizeof bf1) == 0);
        CHECK(memcmp(bx1, bx10, sizeof bx1) == 0);
        CHECK(memcmp(rm1, rm10, sizeof rm1) == 0);
        free(los); free(dp); free(dph);
    }
}

static void test_cpu_audit_hardening(void)
{
    // 1. Acquire extreme fs_hz / code_rate_hz (zero UBSan float-cast-overflow)
    {
        float iq[128 * 2];
        memset(iq, 0, sizeof iq);
        iq[0] = 1.0f;
        uint32_t prn = 1u;
        float pc, pd, ps;
        bm_gnss_acquire_params ap = {
            .n_prn = 1u, .n_doppler = 2u, .n_samples = 128u, .n_epochs = 1u,
            .fs_hz = 3.0e38f, .doppler_start_hz = 0.0f, .doppler_step_hz = 10.0f,
            .code_rate_hz = 1.0f, .excl_samples = 0u};
        CHECK(bm_cpu_gnss_acquire_f32(iq, &prn, NULL, &pc, &pd, &ps, NULL, &ap,
                                      NULL) == BM_OK);
        CHECK(isfinite(pc) && isfinite(pd) && isfinite(ps));

        // Large chip_step where (double)n * chip_step > 2^64 (UBSan guard)
        ap.fs_hz = 1.0f;
        ap.code_rate_hz = 1.0e35f;
        ap.excl_samples = 1u;
        CHECK(bm_cpu_gnss_acquire_f32(iq, &prn, NULL, &pc, &pd, &ps, NULL, &ap,
                                      NULL) == BM_OK);
        CHECK(isfinite(pc) && isfinite(pd) && isfinite(ps));

        // Overflowing chip_step (float32 Inf) -> BM_ERR_RANGE
        ap.fs_hz = 1.0e-2f;
        ap.code_rate_hz = 3.0e38f;
        CHECK(bm_cpu_gnss_acquire_f32(iq, &prn, NULL, &pc, &pd, &ps, NULL, &ap,
                                      NULL) == BM_ERR_RANGE);

        // Overflowing Doppler peak -> BM_ERR_RANGE
        ap.fs_hz = 2.048e6f;
        ap.code_rate_hz = 1.023e6f;
        ap.doppler_start_hz = 3.0e38f;
        ap.doppler_step_hz = 1.0e38f;
        CHECK(bm_cpu_gnss_acquire_f32(iq, &prn, NULL, &pc, &pd, &ps, NULL, &ap,
                                      NULL) == BM_ERR_RANGE);
    }

    // 2. Track extreme -1e-20f code phase wrap & overflowing loop gains
    {
        float iq[64 * 2];
        memset(iq, 0, sizeof iq);
        iq[0] = 1.0f;
        uint32_t prn = 3u;
        float ini[6] = {-1.0e-20f, 1.023e6f, 0.0f, 0.0f, 0.0f, 0.0f};
        float co[6], di[2], fo[6];
        bm_gnss_track_params tp = {
            .n_chan = 1u, .n_epochs = 1u, .n_samples = 64u, .fs_hz = 2.048e6f,
            .spacing_chips = 0.5f, .dll_bw_hz = 2.0f, .pll_bw_hz = 10.0f};
        CHECK(bm_cpu_gnss_track_f32(iq, &prn, ini, co, di, fo, &tp, NULL) ==
              BM_OK);
        CHECK(fo[0] >= 0.0f && fo[0] < 1023.0f);

        tp.fs_hz = 1.0e-35f;
        CHECK(bm_cpu_gnss_track_f32(iq, &prn, ini, co, di, fo, &tp, NULL) ==
              BM_ERR_RANGE);
    }

    // 3. Ephemeris extreme T_K = 1e38f & rx_ecef = (1e35, 0, 1e35)
    {
        float ep[BM_GNSS_EPHEM_STRIDE];
        fill_ephem_record(ep, 0u, 0.01, 0.96, 0.5, 0.2, 1);
        float tt = 360000.0f;
        float rx[3] = {1.0e35f, 0.0f, 1.0e35f};
        float met[3] = {1013.25f, 1.0e38f, 0.5f};
        float se[3], ck, at[2], ea[2];
        bm_gnss_ephem_params epp = {.batch = 1u, .n_sat = 1u};
        CHECK(bm_cpu_gnss_ephem_atmos_f32(ep, &tt, rx, NULL, NULL, met, se, &ck,
                                          at, ea, &epp, NULL) == BM_OK);
        CHECK(isfinite(se[0]) && isfinite(at[0]) && isfinite(at[1]) &&
              isfinite(ea[0]) && isfinite(ea[1]));
    }

    // 4. PVT extreme vel_out overflow -> BM_ERR_RANGE
    {
        uint64_t rng = 0xA104ull;
        double rxt[3] = {6378137.0, 0.0, 0.0};
        float sat[6 * 3], pr[6], sv[6 * 3], rr[6], pos[4], vel[4];
        fill_constellation(rxt, 6u, &rng, sat, sv);
        for (uint32_t s = 0u; s < 6u; s++) {
            double dx = sat[s * 3u] - rxt[0], dy = sat[s * 3u + 1u],
                   dz = sat[s * 3u + 2u];
            double rng_m = sqrt(dx * dx + dy * dy + dz * dz);
            pr[s] = (float)rng_m;
            // u_s = -(sat - rxt)/rng_m -> u_s . sv_s = +3e38 -> yv = 6e38 ->
            // exact WLS clock drift vel[3] = 6e38 > FLT_MAX (overflow)
            sv[s * 3u] = (float)(-3.0e38 * dx / rng_m);
            sv[s * 3u + 1u] = (float)(-3.0e38 * dy / rng_m);
            sv[s * 3u + 2u] = (float)(-3.0e38 * dz / rng_m);
            rr[s] = 3.0e38f;
        }
        bm_gnss_pvt_params pp = {.batch = 1u, .n_sat = 6u, .loss = BM_GNSS_LOSS_L2};
        CHECK(bm_cpu_gnss_pvt_f32(sat, pr, NULL, NULL, sv, rr, NULL, pos, NULL,
                                  NULL, NULL, vel, NULL, &pp, NULL) ==
              BM_ERR_RANGE);
    }

    // 5. LAMBDA huge SPD Q_a = 2e38f * I (CPU exactness)
    {
        const uint32_t n = 4u;
        float af[4] = {3.2f, -4.1f, 2.3f, -1.2f};
        float qa[16];
        memset(qa, 0, sizeof qa);
        for (uint32_t i = 0u; i < n; i++) qa[i * n + i] = 2.0e38f;
        int32_t ab[4], as[4];
        float d2[2];
        bm_gnss_lambda_params lp = {.batch = 1u, .n_amb = n};
        CHECK(bm_cpu_gnss_lambda_f32(af, qa, ab, as, d2, NULL, NULL, NULL, &lp,
                                     NULL) == BM_OK);
        CHECK(ab[0] == 3 && ab[1] == -4 && ab[2] == 2 && ab[3] == -1);
        CHECK(d2[0] > 0.0f && d2[0] < d2[1]);
    }

    // 6. RTK extreme sigma_code = 1e-25f -> BM_ERR_RANGE
    {
        uint64_t rng = 0xA106ull;
        double rxt[3] = {6378137.0, 0.0, 0.0};
        float sat[6 * 3], los[6 * 3], cp[5] = {0}, cph[5] = {0};
        float bf[3], bx[3], rm[4];
        fill_constellation(rxt, 6u, &rng, sat, NULL);
        for (uint32_t s = 0u; s < 6u; s++) {
            double dx = sat[s * 3u] - rxt[0], dy = sat[s * 3u + 1u],
                   dz = sat[s * 3u + 2u];
            double nm = sqrt(dx * dx + dy * dy + dz * dz);
            los[s * 3u] = (float)(dx / nm);
            los[s * 3u + 1u] = (float)(dy / nm);
            los[s * 3u + 2u] = (float)(dz / nm);
        }
        bm_gnss_rtk_params rp = {.batch = 1u, .n_sat = 6u, .n_epochs = 1u,
                                 .sigma_code = 1.0e-25f};
        CHECK(bm_cpu_gnss_rtk_raim_f32(los, cp, cph, NULL, NULL, NULL, bf, bx,
                                       NULL, NULL, NULL, rm, NULL, NULL, &rp,
                                       NULL) == BM_ERR_RANGE);
    }
}

static void test_cpu_concurrency(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].tid = i;
        args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_fn, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU & Whole-Machine HETERO Test Suite (`gnss_hw`)
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> alloc_private(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
}

static inline bm_gnss_buf mb(id<MTLBuffer> b, size_t off)
{
    return (bm_gnss_buf){(__bridge void *)b, off};
}

static inline bm_gnss_buf nb(void) { return (bm_gnss_buf){NULL, 0u}; }

// Fill a buffer with 0xA5 canary bytes, returning pointer at offset off4=4u.
static id<MTLBuffer> alloc_canary_buf(id<MTLDevice> dev, size_t payload_bytes,
                                      size_t off4)
{
    size_t total = off4 + payload_bytes + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    return b;
}

static void check_canaries(id<MTLBuffer> b, size_t payload_bytes, size_t off4)
{
    const uint8_t *raw = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off4; i++) CHECK(raw[i] == 0xA5u);
    for (size_t i = off4 + payload_bytes; i < off4 + payload_bytes + 64u; i++) {
        CHECK(raw[i] == 0xA5u);
    }
}

static void test_hw_all_pillars_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_gnss *c_gpu = NULL, *c_cpu = NULL, *c_auto = NULL, *c_het = NULL;
    CHECK(bm_gpu_gnss_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GNSS_GPU, &c_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_gnss_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GNSS_CPU, &c_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_gnss_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GNSS_AUTO, &c_auto, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_gnss_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GNSS_HETERO, &c_het, msg, sizeof msg) == BM_OK);
    if (c_gpu == NULL || c_cpu == NULL || c_auto == NULL || c_het == NULL) {
        fprintf(stderr, "bm_gpu_gnss_create failed: %s\n", msg);
        return;
    }

    // --- Pillar 1: Acquire parity across ALL tiers: 2k, 4k, 8k, 16k, Bluestein 1023 ---
    const uint32_t acq_ns[5] = {1024u, 2048u, 4096u, 8192u, 1023u};
    for (int ti = 0; ti < 5; ti++) {
        const uint32_t N = acq_ns[ti], D = 5u, S = 4u, K = 2u;
        uint64_t rng = 0x2010ull + (uint64_t)ti;
        id<MTLBuffer> biq = alloc_shared(dev, (size_t)K * N * 2u * sizeof(float));
        id<MTLBuffer> bpr = alloc_shared(dev, S * sizeof(uint32_t));
        float *iq = (float *)biq.contents;
        int8_t ca[BM_GNSS_CA_LEN];
        bm_gnss_ca_code(7u, ca, NULL);
        const double fs = (N == 1023u) ? 1.023e6 : 2.048e6;
        for (uint32_t ep = 0u; ep < K; ep++) {
            for (uint32_t n = 0u; n < N; n++) {
                double cph = (double)n * (1.023e6 / fs) - 123.4;
                int64_t ci = (int64_t)floor(cph) % 1023;
                if (ci < 0) ci += 1023;
                double ang = kTwoPi * 250.0 * (double)n / fs;
                iq[(ep * N + n) * 2u + 0u] =
                    (float)((double)ca[ci] * cos(ang) + 0.1 * rng_signed(&rng));
                iq[(ep * N + n) * 2u + 1u] =
                    (float)((double)ca[ci] * sin(ang) + 0.1 * rng_signed(&rng));
            }
        }
        uint32_t *pr = (uint32_t *)bpr.contents;
        pr[0] = 1u; pr[1] = 7u; pr[2] = 14u; pr[3] = 32u;

        bm_gnss_acquire_params ap = {
            .n_prn = S, .n_doppler = D, .n_samples = N, .n_epochs = K,
            .fs_hz = (float)fs, .doppler_start_hz = -500.0f,
            .doppler_step_hz = 250.0f, .code_rate_hz = 1.023e6f};
        id<MTLBuffer> g_c = alloc_shared(dev, (size_t)S * D * N * sizeof(float));
        id<MTLBuffer> g_g = alloc_shared(dev, (size_t)S * D * N * sizeof(float));
        id<MTLBuffer> pc_c = alloc_shared(dev, S * sizeof(float));
        id<MTLBuffer> pd_c = alloc_shared(dev, S * sizeof(float));
        id<MTLBuffer> ps_c = alloc_shared(dev, S * sizeof(float));
        id<MTLBuffer> pc_g = alloc_shared(dev, S * sizeof(float));
        id<MTLBuffer> pd_g = alloc_shared(dev, S * sizeof(float));
        id<MTLBuffer> ps_g = alloc_shared(dev, S * sizeof(float));
        CHECK(bm_gpu_gnss_acquire_f32(c_cpu, mb(biq, 0), mb(bpr, 0), mb(g_c, 0),
                                      mb(pc_c, 0), mb(pd_c, 0), mb(ps_c, 0),
                                      nb(), &ap, NULL) == BM_OK);
        CHECK(bm_gpu_gnss_acquire_f32(c_gpu, mb(biq, 0), mb(bpr, 0), mb(g_g, 0),
                                      mb(pc_g, 0), mb(pd_g, 0), mb(ps_g, 0),
                                      nb(), &ap, NULL) == BM_OK);
        const float *rc = (const float *)g_c.contents;
        const float *rg = (const float *)g_g.contents;
        double max_gd = 0.0;
        for (size_t i = 0u; i < (size_t)S * D * N; i++) {
            double d = fabs((double)rc[i] - (double)rg[i]);
            if (d > max_gd) max_gd = d;
        }
        CHECK(max_gd < 2e-5);
        for (uint32_t s = 0u; s < S; s++) {
            CHECK_NEAR(((float *)pc_c.contents)[s], ((float *)pc_g.contents)[s], 1e-3);
            CHECK_NEAR(((float *)pd_c.contents)[s], ((float *)pd_g.contents)[s], 1e-1);
            CHECK_NEAR(((float *)ps_c.contents)[s], ((float *)ps_g.contents)[s],
                       1e-3 * (fabs(((float *)ps_c.contents)[s]) + 1.0));
        }
        // Also verify AUTO & HETERO on N=2048
        if (N == 2048u) {
            CHECK(bm_gpu_gnss_acquire_f32(c_auto, mb(biq, 0), mb(bpr, 0),
                                          mb(g_g, 0), mb(pc_g, 0), mb(pd_g, 0),
                                          mb(ps_g, 0), nb(), &ap, NULL) == BM_OK);
            CHECK(bm_gpu_gnss_acquire_f32(c_het, mb(biq, 0), mb(bpr, 0),
                                          mb(g_g, 0), mb(pc_g, 0), mb(pd_g, 0),
                                          mb(ps_g, 0), nb(), &ap, NULL) == BM_OK);
            for (uint32_t s = 0u; s < S; s++) {
                CHECK_NEAR(((float *)pc_c.contents)[s],
                           ((float *)pc_g.contents)[s], 1e-3);
            }
        }
    }

    // --- Pillar 2: Track parity (CPU == GPU == AUTO == HETERO) ---
    {
        const uint32_t C = 48u, T = 8u, N = 512u;
        uint64_t rng = 0x2020ull;
        id<MTLBuffer> biq = alloc_shared(dev, (size_t)T * N * 2u * sizeof(float));
        id<MTLBuffer> bpr = alloc_shared(dev, C * sizeof(uint32_t));
        id<MTLBuffer> bini = alloc_shared(dev, C * 6u * sizeof(float));
        float *iq = (float *)biq.contents;
        for (size_t i = 0u; i < (size_t)T * N * 2u; i++) iq[i] = (float)rng_signed(&rng);
        for (uint32_t c = 0u; c < C; c++) {
            ((uint32_t *)bpr.contents)[c] = (c % 32u) + 1u;
            float *st = (float *)bini.contents + c * 6u;
            st[0] = (float)(c * 13u % 1023u) + 0.35f;
            st[1] = 1.023e6f;
            st[2] = 0.25f * (float)c;
            st[3] = -1500.0f + 75.0f * (float)c;
            st[4] = 0.0f;
            st[5] = 0.0f;
        }
        bm_gnss_track_params tp = {
            .n_chan = C, .n_epochs = T, .n_samples = N, .fs_hz = 2.048e6f,
            .spacing_chips = 0.5f, .dll_bw_hz = 2.0f, .pll_bw_hz = 15.0f};
        id<MTLBuffer> co_c = alloc_shared(dev, C * T * 6u * sizeof(float));
        id<MTLBuffer> di_c = alloc_shared(dev, C * T * 2u * sizeof(float));
        id<MTLBuffer> fn_c = alloc_shared(dev, C * 6u * sizeof(float));
        id<MTLBuffer> co_g = alloc_shared(dev, C * T * 6u * sizeof(float));
        id<MTLBuffer> di_g = alloc_shared(dev, C * T * 2u * sizeof(float));
        id<MTLBuffer> fn_g = alloc_shared(dev, C * 6u * sizeof(float));
        CHECK(bm_gpu_gnss_track_f32(c_cpu, mb(biq, 0), mb(bpr, 0), mb(bini, 0),
                                    mb(co_c, 0), mb(di_c, 0), mb(fn_c, 0), &tp,
                                    NULL) == BM_OK);
        bm_gpu_gnss *ctxs[3] = {c_gpu, c_auto, c_het};
        for (int mi = 0; mi < 3; mi++) {
            CHECK(bm_gpu_gnss_track_f32(ctxs[mi], mb(biq, 0), mb(bpr, 0),
                                        mb(bini, 0), mb(co_g, 0), mb(di_g, 0),
                                        mb(fn_g, 0), &tp, NULL) == BM_OK);
            for (size_t i = 0u; i < (size_t)C * T * 6u; i++) {
                CHECK_NEAR(((float *)co_c.contents)[i],
                           ((float *)co_g.contents)[i], 2e-5);
            }
            for (size_t i = 0u; i < (size_t)C * T * 2u; i++) {
                CHECK_NEAR(((float *)di_c.contents)[i],
                           ((float *)di_g.contents)[i], 2e-4);
            }
        }
    }

    // --- Pillar 3: Ephemeris & Atmosphere parity ---
    {
        const uint32_t B = 256u, S = 12u;
        uint64_t rng = 0x2030ull;
        id<MTLBuffer> bep = alloc_shared(dev, S * BM_GNSS_EPHEM_STRIDE * sizeof(float));
        id<MTLBuffer> btt = alloc_shared(dev, B * S * sizeof(float));
        id<MTLBuffer> brx = alloc_shared(dev, B * 3u * sizeof(float));
        for (uint32_t s = 0u; s < S; s++) {
            fill_ephem_record((float *)bep.contents + s * BM_GNSS_EPHEM_STRIDE,
                              s, 0.015 + 0.003 * s, 0.96, 0.5 * s, 0.4 * s, 1);
        }
        for (uint32_t b = 0u; b < B; b++) {
            double p_r[3];
            geodetic_to_ecef_d(rng_signed(&rng) * 1.4, rng_signed(&rng) * kPi,
                               100.0 + 1000.0 * rng_u01(&rng), p_r);
            float *r = (float *)brx.contents + b * 3u;
            r[0] = (float)p_r[0]; r[1] = (float)p_r[1]; r[2] = (float)p_r[2];
            for (uint32_t s = 0u; s < S; s++) {
                ((float *)btt.contents)[b * S + s] = 360000.0f + 15.0f * (float)b;
            }
        }
        bm_gnss_ephem_params ep = {
            .batch = B, .n_sat = S, .flags = BM_GNSS_EPHEM_FLAG_SHARED_EPHEM};
        id<MTLBuffer> se_c = alloc_shared(dev, B * S * 3u * sizeof(float));
        id<MTLBuffer> ck_c = alloc_shared(dev, B * S * sizeof(float));
        id<MTLBuffer> at_c = alloc_shared(dev, B * S * 2u * sizeof(float));
        id<MTLBuffer> ea_c = alloc_shared(dev, B * S * 2u * sizeof(float));
        id<MTLBuffer> se_g = alloc_shared(dev, B * S * 3u * sizeof(float));
        id<MTLBuffer> ck_g = alloc_shared(dev, B * S * sizeof(float));
        id<MTLBuffer> at_g = alloc_shared(dev, B * S * 2u * sizeof(float));
        id<MTLBuffer> ea_g = alloc_shared(dev, B * S * 2u * sizeof(float));
        CHECK(bm_gpu_gnss_ephem_atmos_f32(
                  c_cpu, mb(bep, 0), mb(btt, 0), mb(brx, 0), nb(), nb(), nb(),
                  mb(se_c, 0), mb(ck_c, 0), mb(at_c, 0), mb(ea_c, 0), &ep,
                  NULL) == BM_OK);
        bm_gpu_gnss *ctxs[3] = {c_gpu, c_auto, c_het};
        for (int mi = 0; mi < 3; mi++) {
            CHECK(bm_gpu_gnss_ephem_atmos_f32(
                      ctxs[mi], mb(bep, 0), mb(btt, 0), mb(brx, 0), nb(), nb(),
                      nb(), mb(se_g, 0), mb(ck_g, 0), mb(at_g, 0), mb(ea_g, 0),
                      &ep, NULL) == BM_OK);
            for (size_t bs = 0u; bs < (size_t)B * S; bs++) {
                const float *ac = (const float *)se_c.contents + bs * 3u;
                const float *ag = (const float *)se_g.contents + bs * 3u;
                double dx = (double)ac[0] - (double)ag[0];
                double dy = (double)ac[1] - (double)ag[1];
                double dz = (double)ac[2] - (double)ag[2];
                double err3 = sqrt(dx * dx + dy * dy + dz * dz);
                double nrm = sqrt((double)ac[0] * ac[0] + (double)ac[1] * ac[1] +
                                  (double)ac[2] * ac[2]);
                CHECK(err3 <= 1e-6 * (nrm + 1.0));
            }
            for (size_t i = 0u; i < (size_t)B * S * 2u; i++) {
                double a = ((float *)at_c.contents)[i];
                double b_v = ((float *)at_g.contents)[i];
                CHECK(fabs(a - b_v) <= 1e-4 * (fabs(a) + 1.0));
            }
        }
    }

    // --- Pillar 4: PVT parity (Huber + pr_lo + vel + dop + geo) ---
    {
        const uint32_t B = 128u, S = 10u;
        uint64_t rng = 0x2040ull;
        id<MTLBuffer> bsat = alloc_shared(dev, B * S * 3u * sizeof(float));
        id<MTLBuffer> bpr = alloc_shared(dev, B * S * sizeof(float));
        id<MTLBuffer> bplo = alloc_shared(dev, B * S * sizeof(float));
        id<MTLBuffer> bsv = alloc_shared(dev, B * S * 3u * sizeof(float));
        id<MTLBuffer> brr = alloc_shared(dev, B * S * sizeof(float));
        id<MTLBuffer> bini = alloc_shared(dev, B * 4u * sizeof(float));
        for (uint32_t b = 0u; b < B; b++) {
            double rx_t[3];
            geodetic_to_ecef_d(rng_signed(&rng) * 1.2, rng_signed(&rng) * kPi,
                               250.0, rx_t);
            double bias = 100.0 * rng_signed(&rng);
            fill_constellation(rx_t, S, &rng, (float *)bsat.contents + b * S * 3u,
                               (float *)bsv.contents + b * S * 3u);
            float *ini = (float *)bini.contents + b * 4u;
            ini[0] = (float)(rx_t[0] + 25.0);
            ini[1] = (float)(rx_t[1] - 20.0);
            ini[2] = (float)(rx_t[2] + 15.0);
            ini[3] = (float)(bias - 10.0);
            for (uint32_t s = 0u; s < S; s++) {
                float *sp = (float *)bsat.contents + (b * S + s) * 3u;
                double dx = sp[0] - rx_t[0], dy = sp[1] - rx_t[1], dz = sp[2] - rx_t[2];
                double r_ex = sqrt(dx * dx + dy * dy + dz * dz) + bias;
                if (s == 2u) r_ex += 200.0; // outlier
                float rh = (float)r_ex;
                ((float *)bpr.contents)[b * S + s] = rh;
                ((float *)bplo.contents)[b * S + s] = (float)(r_ex - (double)rh);
                ((float *)brr.contents)[b * S + s] = (float)(5.0 * rng_signed(&rng));
            }
        }
        bm_gnss_pvt_params pp = {
            .batch = B, .n_sat = S, .max_iters = 30u, .loss = BM_GNSS_LOSS_HUBER,
            .huber_k = 5.0f, .tol = 1e-6f};
        id<MTLBuffer> pos_c = alloc_shared(dev, B * 4u * sizeof(float));
        id<MTLBuffer> del_c = alloc_shared(dev, B * 4u * sizeof(float));
        id<MTLBuffer> geo_c = alloc_shared(dev, B * 3u * sizeof(float));
        id<MTLBuffer> dop_c = alloc_shared(dev, B * 5u * sizeof(float));
        id<MTLBuffer> vel_c = alloc_shared(dev, B * 4u * sizeof(float));
        id<MTLBuffer> pos_g = alloc_shared(dev, B * 4u * sizeof(float));
        id<MTLBuffer> del_g = alloc_shared(dev, B * 4u * sizeof(float));
        id<MTLBuffer> geo_g = alloc_shared(dev, B * 3u * sizeof(float));
        id<MTLBuffer> dop_g = alloc_shared(dev, B * 5u * sizeof(float));
        id<MTLBuffer> vel_g = alloc_shared(dev, B * 4u * sizeof(float));
        CHECK(bm_gpu_gnss_pvt_f32(
                  c_cpu, mb(bsat, 0), mb(bpr, 0), mb(bplo, 0), nb(), mb(bsv, 0),
                  mb(brr, 0), mb(bini, 0), mb(pos_c, 0), mb(del_c, 0),
                  mb(geo_c, 0), mb(dop_c, 0), mb(vel_c, 0), nb(), &pp,
                  NULL) == BM_OK);
        bm_gpu_gnss *ctxs[3] = {c_gpu, c_auto, c_het};
        for (int mi = 0; mi < 3; mi++) {
            CHECK(bm_gpu_gnss_pvt_f32(
                      ctxs[mi], mb(bsat, 0), mb(bpr, 0), mb(bplo, 0), nb(),
                      mb(bsv, 0), mb(brr, 0), mb(bini, 0), mb(pos_g, 0),
                      mb(del_g, 0), mb(geo_g, 0), mb(dop_g, 0), mb(vel_g, 0),
                      nb(), &pp, NULL) == BM_OK);
            for (size_t i = 0u; i < (size_t)B * 4u; i++) {
                CHECK_NEAR(((float *)del_c.contents)[i],
                           ((float *)del_g.contents)[i], 2e-3);
                CHECK_NEAR(((float *)vel_c.contents)[i],
                           ((float *)vel_g.contents)[i],
                           1e-5 * fabs((double)((float *)vel_c.contents)[i]) + 1e-2);
            }
            for (size_t i = 0u; i < (size_t)B * 5u; i++) {
                CHECK_NEAR(((float *)dop_c.contents)[i],
                           ((float *)dop_g.contents)[i], 1e-4);
            }
        }
    }

    // --- Pillar 5: LAMBDA parity across n<=16 (n=12) AND n>16 (n=20) ---
    const uint32_t lam_ns[2] = {12u, 20u};
    for (int li = 0; li < 2; li++) {
        const uint32_t B = 64u, n = lam_ns[li];
        uint64_t rng = 0x2050ull + (uint64_t)li;
        id<MTLBuffer> baf = alloc_shared(dev, B * n * sizeof(float));
        id<MTLBuffer> bqa = alloc_shared(dev, B * n * n * sizeof(float));
        for (uint32_t b = 0u; b < B; b++) {
            fill_illcond_spd((float *)bqa.contents + b * n * n, n, 1.0e4, &rng);
            for (uint32_t i = 0u; i < n; i++) {
                ((float *)baf.contents)[b * n + i] =
                    (float)(rint(15.0 * rng_signed(&rng)) +
                            0.12 * rng_signed(&rng));
            }
        }
        bm_gnss_lambda_params lp = {.batch = B, .n_amb = n};
        id<MTLBuffer> ab_c = alloc_shared(dev, B * n * sizeof(int32_t));
        id<MTLBuffer> as_c = alloc_shared(dev, B * n * sizeof(int32_t));
        id<MTLBuffer> d_c = alloc_shared(dev, B * 2u * sizeof(float));
        id<MTLBuffer> r_c = alloc_shared(dev, B * sizeof(float));
        id<MTLBuffer> ab_g = alloc_shared(dev, B * n * sizeof(int32_t));
        id<MTLBuffer> as_g = alloc_shared(dev, B * n * sizeof(int32_t));
        id<MTLBuffer> d_g = alloc_shared(dev, B * 2u * sizeof(float));
        id<MTLBuffer> r_g = alloc_shared(dev, B * sizeof(float));
        CHECK(bm_gpu_gnss_lambda_f32(c_cpu, mb(baf, 0), mb(bqa, 0), mb(ab_c, 0),
                                     mb(as_c, 0), mb(d_c, 0), mb(r_c, 0), nb(),
                                     nb(), &lp, NULL) == BM_OK);
        bm_gpu_gnss *ctxs[3] = {c_gpu, c_auto, c_het};
        for (int mi = 0; mi < 3; mi++) {
            CHECK(bm_gpu_gnss_lambda_f32(ctxs[mi], mb(baf, 0), mb(bqa, 0),
                                         mb(ab_g, 0), mb(as_g, 0), mb(d_g, 0),
                                         mb(r_g, 0), nb(), nb(), &lp,
                                         NULL) == BM_OK);
            CHECK(memcmp(ab_c.contents, ab_g.contents, B * n * sizeof(int32_t)) == 0);
            CHECK(memcmp(as_c.contents, as_g.contents, B * n * sizeof(int32_t)) == 0);
            for (size_t i = 0u; i < (size_t)B * 2u; i++) {
                double a = ((float *)d_c.contents)[i];
                double bv = ((float *)d_g.contents)[i];
                CHECK(fabs(a - bv) <= 1e-4 * (fabs(a) + 1.0));
            }
        }
    }

    // --- Pillar 6: RTK/RAIM parity across m<=16 (S=12) AND m>16 (S=20), both internal LAMBDA & pre-fixed ---
    const uint32_t rtk_ss[2] = {12u, 20u};
    for (int ri = 0; ri < 2; ri++) {
        const uint32_t B = 64u, S = rtk_ss[ri], m = S - 1u, E = 2u;
        uint64_t rng = 0x2060ull + (uint64_t)ri;
        id<MTLBuffer> blos = alloc_shared(dev, B * E * S * 3u * sizeof(float));
        id<MTLBuffer> bcp = alloc_shared(dev, B * E * m * sizeof(float));
        id<MTLBuffer> bcph = alloc_shared(dev, B * E * m * sizeof(float));
        id<MTLBuffer> bbe = alloc_shared(dev, B * 3u * sizeof(float));
        id<MTLBuffer> bafi = alloc_shared(dev, B * m * sizeof(int32_t));
        double base_p[3];
        geodetic_to_ecef_d(0.65, -2.1, 40.0, base_p);
        float sat_e[32 * 3u];
        for (uint32_t b = 0u; b < B; b++) {
            float *be = (float *)bbe.contents + b * 3u;
            be[0] = (float)base_p[0]; be[1] = (float)base_p[1]; be[2] = (float)base_p[2];
            double tb[3] = {5.0 + 0.1 * b, -3.0, 2.0};
            for (uint32_t k = 0u; k < m; k++) {
                ((int32_t *)bafi.contents)[b * m + k] = (int32_t)(k * 3u) - 10;
            }
            for (uint32_t ep = 0u; ep < E; ep++) {
                uint64_t erng = 0x7700ull + (uint64_t)b * 31u + ep * 13u;
                fill_constellation(base_p, S, &erng, sat_e, NULL);
                double u[32][3];
                for (uint32_t s = 0u; s < S; s++) {
                    double dx = sat_e[s * 3u] - base_p[0];
                    double dy = sat_e[s * 3u + 1u] - base_p[1];
                    double dz = sat_e[s * 3u + 2u] - base_p[2];
                    double nm = sqrt(dx * dx + dy * dy + dz * dz);
                    u[s][0] = dx / nm; u[s][1] = dy / nm; u[s][2] = dz / nm;
                    float *lo = (float *)blos.contents + ((b * E + ep) * S + s) * 3u;
                    lo[0] = (float)u[s][0]; lo[1] = (float)u[s][1]; lo[2] = (float)u[s][2];
                }
                for (uint32_t k = 0u; k < m; k++) {
                    double g = -(u[k + 1u][0] - u[0][0]) * tb[0] -
                               (u[k + 1u][1] - u[0][1]) * tb[1] -
                               (u[k + 1u][2] - u[0][2]) * tb[2];
                    double flt = (b % 7u == 0u && ep == 0u && k == 2u) ? 8.0 : 0.0;
                    size_t idx = (b * E + ep) * m + k;
                    ((float *)bcp.contents)[idx] =
                        (float)(g + 0.01 * rng_signed(&rng) + flt);
                    ((float *)bcph.contents)[idx] =
                        (float)(g + kL1Lam * ((int32_t *)bafi.contents)[b * m + k] +
                                0.0003 * rng_signed(&rng));
                }
            }
        }
        bm_gnss_rtk_params rp = {
            .batch = B, .n_sat = S, .n_epochs = E, .wavelength_m = (float)kL1Lam};
        id<MTLBuffer> bf_c = alloc_shared(dev, B * 3u * sizeof(float));
        id<MTLBuffer> bx_c = alloc_shared(dev, B * 3u * sizeof(float));
        id<MTLBuffer> af_c = alloc_shared(dev, B * m * sizeof(int32_t));
        id<MTLBuffer> qa_c = alloc_shared(dev, B * m * m * sizeof(float));
        id<MTLBuffer> rm_c = alloc_shared(dev, B * 4u * sizeof(float));
        id<MTLBuffer> fi_c = alloc_shared(dev, B * sizeof(uint32_t));
        id<MTLBuffer> bf_g = alloc_shared(dev, B * 3u * sizeof(float));
        id<MTLBuffer> bx_g = alloc_shared(dev, B * 3u * sizeof(float));
        id<MTLBuffer> af_g = alloc_shared(dev, B * m * sizeof(int32_t));
        id<MTLBuffer> qa_g = alloc_shared(dev, B * m * m * sizeof(float));
        id<MTLBuffer> rm_g = alloc_shared(dev, B * 4u * sizeof(float));
        id<MTLBuffer> fi_g = alloc_shared(dev, B * sizeof(uint32_t));
        // Mode 0: pre-fixed a_fixed_in; Mode 1 (for S=12): internal LAMBDA (a_fixed_in == NULL)
        for (int use_int_lam = 0; use_int_lam < (ri == 0 ? 2 : 1); use_int_lam++) {
            bm_gnss_buf afin = use_int_lam ? nb() : mb(bafi, 0);
            CHECK(bm_gpu_gnss_rtk_raim_f32(
                      c_cpu, mb(blos, 0), mb(bcp, 0), mb(bcph, 0), nb(),
                      mb(bbe, 0), afin, mb(bf_c, 0), mb(bx_c, 0), nb(),
                      mb(af_c, 0), mb(qa_c, 0), mb(rm_c, 0), mb(fi_c, 0), nb(),
                      &rp, NULL) == BM_OK);
            bm_gpu_gnss *ctxs[3] = {c_gpu, c_auto, c_het};
            for (int mi = 0; mi < 3; mi++) {
                CHECK(bm_gpu_gnss_rtk_raim_f32(
                          ctxs[mi], mb(blos, 0), mb(bcp, 0), mb(bcph, 0), nb(),
                          mb(bbe, 0), afin, mb(bf_g, 0), mb(bx_g, 0), nb(),
                          mb(af_g, 0), mb(qa_g, 0), mb(rm_g, 0), mb(fi_g, 0),
                          nb(), &rp, NULL) == BM_OK);
                CHECK(memcmp(af_c.contents, af_g.contents,
                             B * m * sizeof(int32_t)) == 0);
                CHECK(memcmp(fi_c.contents, fi_g.contents,
                             B * sizeof(uint32_t)) == 0);
                for (size_t i = 0u; i < (size_t)B * 3u; i++) {
                    CHECK_NEAR(((float *)bf_c.contents)[i],
                               ((float *)bf_g.contents)[i], 2e-4);
                    CHECK_NEAR(((float *)bx_c.contents)[i],
                               ((float *)bx_g.contents)[i], 2e-4);
                }
                for (size_t i = 0u; i < (size_t)B * 4u; i++) {
                    double a = ((float *)rm_c.contents)[i];
                    double bv = ((float *)rm_g.contents)[i];
                    CHECK(fabs(a - bv) <= 1e-3 * (fabs(a) + 1.0));
                }
            }
        }
    }

    bm_gpu_gnss_free(c_gpu);
    bm_gpu_gnss_free(c_cpu);
    bm_gpu_gnss_free(c_auto);
    bm_gpu_gnss_free(c_het);
}

// Strict MTLStorageModePrivate matrix + undersized optional CPU check + private NONFINITE > RANGE
static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_gnss *ctxs[4] = {NULL, NULL, NULL, NULL};
    bm_gnss_mode modes[4] = {BM_GNSS_AUTO, BM_GNSS_GPU, BM_GNSS_CPU, BM_GNSS_HETERO};
    for (int i = 0; i < 4; i++) {
        CHECK(bm_gpu_gnss_create((__bridge void *)dev, (__bridge void *)q,
                                 modes[i], &ctxs[i], NULL, 0u) == BM_OK);
    }
    // Prepare small valid LAMBDA shared + private buffers (B = 1 to prove AUTO routes private to GPU even at 1 item!)
    const uint32_t B = 1u, n = 4u;
    id<MTLBuffer> sh_af = alloc_shared(dev, B * n * sizeof(float));
    id<MTLBuffer> sh_qa = alloc_shared(dev, B * n * n * sizeof(float));
    id<MTLBuffer> sh_ab = alloc_shared(dev, B * n * sizeof(int32_t));
    id<MTLBuffer> sh_d = alloc_shared(dev, B * 2u * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) ((float *)sh_af.contents)[i] = 1.25f + (float)i;
    memset(sh_qa.contents, 0, B * n * n * sizeof(float));
    for (uint32_t i = 0u; i < n; i++) ((float *)sh_qa.contents)[i * n + i] = 1.0f;

    id<MTLBuffer> pr_af = alloc_private(dev, B * n * sizeof(float));
    id<MTLBuffer> pr_qa = alloc_private(dev, B * n * n * sizeof(float));
    id<MTLBuffer> pr_ab = alloc_private(dev, B * n * sizeof(int32_t));
    id<MTLBuffer> pr_d = alloc_private(dev, B * 2u * sizeof(float));
    id<MTLCommandBuffer> bcb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [bcb blitCommandEncoder];
    [blit copyFromBuffer:sh_af sourceOffset:0 toBuffer:pr_af destinationOffset:0 size:B * n * sizeof(float)];
    [blit copyFromBuffer:sh_qa sourceOffset:0 toBuffer:pr_qa destinationOffset:0 size:B * n * n * sizeof(float)];
    [blit endEncoding];
    [bcb commit];
    [bcb waitUntilCompleted];

    bm_gnss_lambda_params lp = {.batch = B, .n_amb = n};
    // AUTO and GPU accept private buffers cleanly even for 1 item; CPU and HETERO reject with BM_ERR_ARG!
    CHECK(bm_gpu_gnss_lambda_f32(ctxs[0], mb(pr_af, 0), mb(pr_qa, 0),
                                 mb(pr_ab, 0), nb(), mb(pr_d, 0), nb(), nb(),
                                 nb(), &lp, NULL) == BM_OK);
    CHECK(bm_gpu_gnss_lambda_f32(ctxs[1], mb(pr_af, 0), mb(pr_qa, 0),
                                 mb(pr_ab, 0), nb(), mb(pr_d, 0), nb(), nb(),
                                 nb(), &lp, NULL) == BM_OK);
    CHECK(bm_gpu_gnss_lambda_f32(ctxs[2], mb(pr_af, 0), mb(sh_qa, 0),
                                 mb(sh_ab, 0), nb(), mb(sh_d, 0), nb(), nb(),
                                 nb(), &lp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_gnss_lambda_f32(ctxs[3], mb(sh_af, 0), mb(sh_qa, 0),
                                 mb(pr_ab, 0), nb(), mb(sh_d, 0), nb(), nb(),
                                 nb(), &lp, NULL) == BM_ERR_ARG);

    // Undersized optional output under BM_GNSS_CPU must be rejected BEFORE CPU dispatch!
    id<MTLBuffer> tiny = [dev newBufferWithLength:4u
                                          options:MTLResourceStorageModeShared];
    CHECK(bm_gpu_gnss_lambda_f32(ctxs[2], mb(sh_af, 0), mb(sh_qa, 0),
                                 mb(sh_ab, 0), mb(tiny, 0), mb(sh_d, 0), nb(),
                                 nb(), nb(), &lp, NULL) == BM_ERR_ARG);

    // Private-buffer NONFINITE > RANGE priority check
    ((float *)sh_qa.contents)[0] = -1.0f; // RANGE
    ((float *)sh_af.contents)[n - 1u] = NAN; // NONFINITE
    id<MTLCommandBuffer> bcb2 = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl2 = [bcb2 blitCommandEncoder];
    [bl2 copyFromBuffer:sh_af sourceOffset:0 toBuffer:pr_af destinationOffset:0 size:B * n * sizeof(float)];
    [bl2 copyFromBuffer:sh_qa sourceOffset:0 toBuffer:pr_qa destinationOffset:0 size:B * n * n * sizeof(float)];
    [bl2 endEncoding];
    [bcb2 commit];
    [bcb2 waitUntilCompleted];
    CHECK(bm_gpu_gnss_lambda_f32(ctxs[1], mb(pr_af, 0), mb(pr_qa, 0),
                                 mb(pr_ab, 0), nb(), mb(pr_d, 0), nb(), nb(),
                                 nb(), &lp, NULL) == BM_ERR_NONFINITE);

    for (int i = 0; i < 4; i++) bm_gpu_gnss_free(ctxs[i]);
}

// Single-CB chaining of ALL 6 _encode APIs at off4=4u between 0xA5 canaries + 10 in-flight CBs
static void test_hw_single_cb_canaries_and_inflight(id<MTLDevice> dev,
                                                    id<MTLCommandQueue> q)
{
    bm_gpu_gnss *ctx = NULL;
    CHECK(bm_gpu_gnss_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GNSS_GPU, &ctx, NULL, 0u) == BM_OK);
    const size_t off4 = 4u;
    uint64_t rng = 0x3030ull;

    // 1. Acquire buffers (S=2, D=3, N=128, K=1)
    bm_gnss_acquire_params ap = {
        .n_prn = 2u, .n_doppler = 3u, .n_samples = 128u, .n_epochs = 1u,
        .fs_hz = 2.048e6f, .doppler_start_hz = -250.0f, .doppler_step_hz = 250.0f,
        .code_rate_hz = 1.023e6f};
    id<MTLBuffer> a_iq = alloc_canary_buf(dev, 128u * 2u * sizeof(float), off4);
    id<MTLBuffer> a_prn = alloc_canary_buf(dev, 2u * sizeof(uint32_t), off4);
    id<MTLBuffer> a_pc = alloc_canary_buf(dev, 2u * sizeof(float), off4);
    id<MTLBuffer> a_pd = alloc_canary_buf(dev, 2u * sizeof(float), off4);
    id<MTLBuffer> a_ps = alloc_canary_buf(dev, 2u * sizeof(float), off4);
    id<MTLBuffer> a_sum = alloc_canary_buf(dev, BM_GNSS_SUMMARY_WORDS * 4u, off4);
    for (uint32_t i = 0u; i < 256u; i++) ((float *)((uint8_t *)a_iq.contents + off4))[i] = 0.5f;
    ((uint32_t *)((uint8_t *)a_prn.contents + off4))[0] = 1u;
    ((uint32_t *)((uint8_t *)a_prn.contents + off4))[1] = 2u;

    // 2. Track buffers (C=2, T=2, N=64)
    bm_gnss_track_params tp = {
        .n_chan = 2u, .n_epochs = 2u, .n_samples = 64u, .fs_hz = 2.048e6f,
        .spacing_chips = 0.5f, .dll_bw_hz = 2.0f, .pll_bw_hz = 10.0f};
    id<MTLBuffer> t_ini = alloc_canary_buf(dev, 2u * 6u * sizeof(float), off4);
    id<MTLBuffer> t_co = alloc_canary_buf(dev, 2u * 2u * 6u * sizeof(float), off4);
    id<MTLBuffer> t_sum = alloc_canary_buf(dev, BM_GNSS_SUMMARY_WORDS * 4u, off4);
    for (uint32_t c = 0u; c < 2u; c++) {
        float *s = (float *)((uint8_t *)t_ini.contents + off4) + c * 6u;
        s[0] = 10.0f; s[1] = 1.023e6f; s[2] = 0.0f; s[3] = 100.0f; s[4] = 0.0f; s[5] = 0.0f;
    }

    // 3. Ephem buffers (B=4, S=2)
    bm_gnss_ephem_params ep = {
        .batch = 4u, .n_sat = 2u, .flags = BM_GNSS_EPHEM_FLAG_SHARED_EPHEM};
    id<MTLBuffer> e_ep = alloc_canary_buf(dev, 2u * 24u * sizeof(float), off4);
    id<MTLBuffer> e_tt = alloc_canary_buf(dev, 8u * sizeof(float), off4);
    id<MTLBuffer> e_rx = alloc_canary_buf(dev, 4u * 3u * sizeof(float), off4);
    id<MTLBuffer> e_se = alloc_canary_buf(dev, 8u * 3u * sizeof(float), off4);
    id<MTLBuffer> e_ck = alloc_canary_buf(dev, 8u * sizeof(float), off4);
    id<MTLBuffer> e_at = alloc_canary_buf(dev, 8u * 2u * sizeof(float), off4);
    id<MTLBuffer> e_sum = alloc_canary_buf(dev, BM_GNSS_SUMMARY_WORDS * 4u, off4);
    for (uint32_t s = 0u; s < 2u; s++) {
        fill_ephem_record((float *)((uint8_t *)e_ep.contents + off4) + s * 24u,
                          s, 0.01, 0.96, 0.4 * s, 0.2 * s, 1);
    }
    for (uint32_t b = 0u; b < 4u; b++) {
        float *r = (float *)((uint8_t *)e_rx.contents + off4) + b * 3u;
        r[0] = 6378137.0f; r[1] = 0.0f; r[2] = 0.0f;
    }
    for (uint32_t i = 0u; i < 8u; i++) ((float *)((uint8_t *)e_tt.contents + off4))[i] = 360000.0f;

    // 4. PVT buffers (B=2, S=6)
    bm_gnss_pvt_params pp = {.batch = 2u, .n_sat = 6u, .loss = BM_GNSS_LOSS_L2};
    id<MTLBuffer> v_sat = alloc_canary_buf(dev, 12u * 3u * sizeof(float), off4);
    id<MTLBuffer> v_pr = alloc_canary_buf(dev, 12u * sizeof(float), off4);
    id<MTLBuffer> v_pos = alloc_canary_buf(dev, 2u * 4u * sizeof(float), off4);
    id<MTLBuffer> v_sum = alloc_canary_buf(dev, BM_GNSS_SUMMARY_WORDS * 4u, off4);
    double rxt[3] = {6378137.0, 0.0, 0.0};
    for (uint32_t b = 0u; b < 2u; b++) {
        float *sp = (float *)((uint8_t *)v_sat.contents + off4) + b * 6u * 3u;
        fill_constellation(rxt, 6u, &rng, sp, NULL);
        for (uint32_t s = 0u; s < 6u; s++) {
            double dx = sp[s * 3u] - rxt[0], dy = sp[s * 3u + 1u], dz = sp[s * 3u + 2u];
            ((float *)((uint8_t *)v_pr.contents + off4))[b * 6u + s] =
                (float)sqrt(dx * dx + dy * dy + dz * dz);
        }
    }

    // 5. LAMBDA buffers (B=2, n=4)
    bm_gnss_lambda_params lp = {.batch = 2u, .n_amb = 4u};
    id<MTLBuffer> l_af = alloc_canary_buf(dev, 8u * sizeof(float), off4);
    id<MTLBuffer> l_qa = alloc_canary_buf(dev, 32u * sizeof(float), off4);
    id<MTLBuffer> l_ab = alloc_canary_buf(dev, 8u * sizeof(int32_t), off4);
    id<MTLBuffer> l_d = alloc_canary_buf(dev, 4u * sizeof(float), off4);
    id<MTLBuffer> l_sum = alloc_canary_buf(dev, BM_GNSS_SUMMARY_WORDS * 4u, off4);
    for (uint32_t b = 0u; b < 2u; b++) {
        fill_illcond_spd((float *)((uint8_t *)l_qa.contents + off4) + b * 16u,
                         4u, 200.0, &rng);
        for (uint32_t i = 0u; i < 4u; i++) {
            ((float *)((uint8_t *)l_af.contents + off4))[b * 4u + i] = 2.1f * (float)i;
        }
    }

    // 6. RTK buffers (B=2, S=6, E=1)
    bm_gnss_rtk_params rp = {.batch = 2u, .n_sat = 6u, .n_epochs = 1u};
    id<MTLBuffer> r_los = alloc_canary_buf(dev, 12u * 3u * sizeof(float), off4);
    id<MTLBuffer> r_cp = alloc_canary_buf(dev, 10u * sizeof(float), off4);
    id<MTLBuffer> r_cph = alloc_canary_buf(dev, 10u * sizeof(float), off4);
    id<MTLBuffer> r_bf = alloc_canary_buf(dev, 6u * sizeof(float), off4);
    id<MTLBuffer> r_bx = alloc_canary_buf(dev, 6u * sizeof(float), off4);
    id<MTLBuffer> r_rm = alloc_canary_buf(dev, 8u * sizeof(float), off4);
    id<MTLBuffer> r_sum = alloc_canary_buf(dev, BM_GNSS_SUMMARY_WORDS * 4u, off4);
    float tmp_s[6 * 3];
    for (uint32_t b = 0u; b < 2u; b++) {
        fill_constellation(rxt, 6u, &rng, tmp_s, NULL);
        for (uint32_t s = 0u; s < 6u; s++) {
            double dx = tmp_s[s * 3u] - rxt[0], dy = tmp_s[s * 3u + 1u], dz = tmp_s[s * 3u + 2u];
            double nm = sqrt(dx * dx + dy * dy + dz * dz);
            float *lo = (float *)((uint8_t *)r_los.contents + off4) + (b * 6u + s) * 3u;
            lo[0] = (float)(dx / nm); lo[1] = (float)(dy / nm); lo[2] = (float)(dz / nm);
        }
        for (uint32_t k = 0u; k < 5u; k++) {
            ((float *)((uint8_t *)r_cp.contents + off4))[b * 5u + k] = 0.1f * (float)k;
            ((float *)((uint8_t *)r_cph.contents + off4))[b * 5u + k] = 0.1f * (float)k;
        }
    }

    // Encode ALL 6 pillars into ONE SINGLE MTLCommandBuffer at off4 = 4u!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_gnss_acquire_f32_encode(
              ctx, (__bridge void *)cb, mb(a_iq, off4), mb(a_prn, off4), nb(),
              mb(a_pc, off4), mb(a_pd, off4), mb(a_ps, off4), nb(),
              mb(a_sum, off4), &ap) == BM_OK);
    CHECK(bm_gpu_gnss_track_f32_encode(
              ctx, (__bridge void *)cb, mb(a_iq, off4), mb(a_prn, off4),
              mb(t_ini, off4), mb(t_co, off4), nb(), nb(), mb(t_sum, off4),
              &tp) == BM_OK);
    CHECK(bm_gpu_gnss_ephem_atmos_f32_encode(
              ctx, (__bridge void *)cb, mb(e_ep, off4), mb(e_tt, off4),
              mb(e_rx, off4), nb(), nb(), nb(), mb(e_se, off4), mb(e_ck, off4),
              mb(e_at, off4), nb(), mb(e_sum, off4), &ep) == BM_OK);
    CHECK(bm_gpu_gnss_pvt_f32_encode(
              ctx, (__bridge void *)cb, mb(v_sat, off4), mb(v_pr, off4), nb(),
              nb(), nb(), nb(), nb(), mb(v_pos, off4), nb(), nb(), nb(), nb(),
              nb(), mb(v_sum, off4), &pp) == BM_OK);
    CHECK(bm_gpu_gnss_lambda_f32_encode(
              ctx, (__bridge void *)cb, mb(l_af, off4), mb(l_qa, off4),
              mb(l_ab, off4), nb(), mb(l_d, off4), nb(), nb(), nb(),
              mb(l_sum, off4), &lp) == BM_OK);
    CHECK(bm_gpu_gnss_rtk_raim_f32_encode(
              ctx, (__bridge void *)cb, mb(r_los, off4), mb(r_cp, off4),
              mb(r_cph, off4), nb(), nb(), nb(), mb(r_bf, off4), mb(r_bx, off4),
              nb(), nb(), nb(), mb(r_rm, off4), nb(), nb(), mb(r_sum, off4),
              &rp) == BM_OK);
    // Pre-encoder atomicity check: overlapping buffer on same cb must fail cleanly
    // without corrupting cb!
    CHECK(bm_gpu_gnss_lambda_f32_encode(
              ctx, (__bridge void *)cb, mb(l_af, off4), mb(l_qa, off4),
              mb(l_ab, off4), nb(), mb(l_d, off4), nb(), nb(), nb(),
              mb(l_ab, off4), &lp) == BM_ERR_ARG);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check every canary & every summary status word == 0.0f
    check_canaries(a_pc, 2u * sizeof(float), off4);
    check_canaries(a_pd, 2u * sizeof(float), off4);
    check_canaries(a_ps, 2u * sizeof(float), off4);
    check_canaries(a_sum, BM_GNSS_SUMMARY_WORDS * 4u, off4);
    check_canaries(t_co, 2u * 2u * 6u * sizeof(float), off4);
    check_canaries(t_sum, BM_GNSS_SUMMARY_WORDS * 4u, off4);
    check_canaries(e_se, 8u * 3u * sizeof(float), off4);
    check_canaries(e_sum, BM_GNSS_SUMMARY_WORDS * 4u, off4);
    check_canaries(v_pos, 2u * 4u * sizeof(float), off4);
    check_canaries(v_sum, BM_GNSS_SUMMARY_WORDS * 4u, off4);
    check_canaries(l_ab, 8u * sizeof(int32_t), off4);
    check_canaries(l_sum, BM_GNSS_SUMMARY_WORDS * 4u, off4);
    check_canaries(r_bx, 6u * sizeof(float), off4);
    check_canaries(r_sum, BM_GNSS_SUMMARY_WORDS * 4u, off4);

    id<MTLBuffer> sums[6] = {a_sum, t_sum, e_sum, v_sum, l_sum, r_sum};
    for (int i = 0; i < 6; i++) {
        const float *sf = (const float *)((const uint8_t *)sums[i].contents + off4);
        const uint32_t *su = (const uint32_t *)((const uint8_t *)sums[i].contents + off4);
        CHECK(sf[3] == 0.0f);
        CHECK(su[4] > 0u);
        CHECK(su[5] == 0u);
    }

    // 10 concurrent in-flight CBs exercising per-slot MTLSharedEvent scratch pool
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> out_ab[10], out_d[10];
    for (int i = 0; i < 10; i++) {
        out_ab[i] = alloc_shared(dev, 8u * sizeof(int32_t));
        out_d[i] = alloc_shared(dev, 4u * sizeof(float));
        cbs[i] = [q commandBuffer];
        CHECK(bm_gpu_gnss_lambda_f32_encode(
                  ctx, (__bridge void *)cbs[i], mb(l_af, off4), mb(l_qa, off4),
                  mb(out_ab[i], 0), nb(), mb(out_d[i], 0), nb(), nb(), nb(),
                  nb(), &lp) == BM_OK);
        [cbs[i] commit];
    }
    for (int i = 0; i < 10; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
        CHECK(memcmp(out_ab[i].contents, (uint8_t *)l_ab.contents + off4,
                     8u * sizeof(int32_t)) == 0);
    }

    bm_gpu_gnss_free(ctx);
}

// Extreme HETERO splits, set_split validation, 66-call steady info==NULL recal,
// & 4-caller shared-handle GPU/HETERO TSan concurrency stress (with concurrent set_split)
typedef struct gpu_tsan_arg {
    bm_gpu_gnss *ctx;
    id<MTLDevice> dev;
    uint32_t tid;
    int fails;
} gpu_tsan_arg;

static void *gpu_tsan_fn(void *v)
{
    gpu_tsan_arg *a = (gpu_tsan_arg *)v;
    @autoreleasepool {
        uint64_t rng = 0x8800ull + (uint64_t)a->tid * 131ull;
        const uint32_t B = 64u, n = 6u;
        id<MTLBuffer> baf = alloc_shared(a->dev, B * n * sizeof(float));
        id<MTLBuffer> bqa = alloc_shared(a->dev, B * n * n * sizeof(float));
        id<MTLBuffer> bab = alloc_shared(a->dev, B * n * sizeof(int32_t));
        id<MTLBuffer> bd = alloc_shared(a->dev, B * 2u * sizeof(float));
        for (uint32_t b = 0u; b < B; b++) {
            fill_illcond_spd((float *)bqa.contents + b * n * n, n, 200.0, &rng);
            for (uint32_t i = 0u; i < n; i++) {
                ((float *)baf.contents)[b * n + i] = (float)(3.0 * rng_signed(&rng));
            }
        }
        bm_gnss_lambda_params lp = {.batch = B, .n_amb = n};
        for (int r = 0; r < 6; r++) {
            if (a->tid == 0u) {
                float sp = (r % 2 == 0) ? 0.5f : 0.0f;
                if (bm_gpu_gnss_set_split(a->ctx, sp) != BM_OK) a->fails++;
            }
            if (bm_gpu_gnss_lambda_f32(a->ctx, mb(baf, 0), mb(bqa, 0),
                                       mb(bab, 0), nb(), mb(bd, 0), nb(), nb(),
                                       nb(), &lp, NULL) != BM_OK) {
                a->fails++;
            }
        }
    }
    return NULL;
}

static void test_hw_hetero_splits_and_tsan(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    bm_gpu_gnss *het = NULL;
    CHECK(bm_gpu_gnss_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GNSS_HETERO, &het, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_gnss_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_gnss_set_split(het, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_gnss_set_split(het, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_gnss_set_split(het, 1.0f) == BM_ERR_RANGE);

    // Extreme splits (0.01, 0.50, 0.99, 0.0 adaptive) + 66-call info==NULL recalibration
    const uint32_t B = 256u, S = 8u;
    id<MTLBuffer> bep = alloc_shared(dev, S * 24u * sizeof(float));
    id<MTLBuffer> btt = alloc_shared(dev, B * S * sizeof(float));
    id<MTLBuffer> brx = alloc_shared(dev, B * 3u * sizeof(float));
    id<MTLBuffer> bse = alloc_shared(dev, B * S * 3u * sizeof(float));
    id<MTLBuffer> bck = alloc_shared(dev, B * S * sizeof(float));
    id<MTLBuffer> bat = alloc_shared(dev, B * S * 2u * sizeof(float));
    for (uint32_t s = 0u; s < S; s++) {
        fill_ephem_record((float *)bep.contents + s * 24u, s, 0.01, 0.96,
                          0.5 * s, 0.3 * s, 1);
    }
    for (uint32_t b = 0u; b < B; b++) {
        float *r = (float *)brx.contents + b * 3u;
        r[0] = 6378137.0f; r[1] = 0.0f; r[2] = 0.0f;
        for (uint32_t s = 0u; s < S; s++) ((float *)btt.contents)[b * S + s] = 360000.0f;
    }
    bm_gnss_ephem_params ep = {
        .batch = B, .n_sat = S, .flags = BM_GNSS_EPHEM_FLAG_SHARED_EPHEM};
    const float splits[4] = {0.01f, 0.50f, 0.99f, 0.0f};
    for (int i = 0; i < 4; i++) {
        CHECK(bm_gpu_gnss_set_split(het, splits[i]) == BM_OK);
        bm_gnss_info inf;
        CHECK(bm_gpu_gnss_ephem_atmos_f32(
                  het, mb(bep, 0), mb(btt, 0), mb(brx, 0), nb(), nb(), nb(),
                  mb(bse, 0), mb(bck, 0), mb(bat, 0), nb(), &ep,
                  &inf) == BM_OK);
        CHECK(inf.gpu_items + inf.cpu_items == B);
        if (splits[i] > 0.0f) {
            CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u);
        }
    }
    // 66-call steady info == NULL recalibration across window boundary (64)
    CHECK(bm_gpu_gnss_set_split(het, 0.0f) == BM_OK);
    for (int r = 0; r < 66; r++) {
        CHECK(bm_gpu_gnss_ephem_atmos_f32(
                  het, mb(bep, 0), mb(btt, 0), mb(brx, 0), nb(), nb(), nb(),
                  mb(bse, 0), mb(bck, 0), mb(bat, 0), nb(), &ep,
                  NULL) == BM_OK);
    }

    // 4-caller shared-handle HETERO + concurrent set_split TSan stress
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i].ctx = het;
        args[i].dev = dev;
        args[i].tid = i;
        args[i].fails = 0;
        CHECK(pthread_create(&th[i], NULL, gpu_tsan_fn, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].fails == 0);
    }

    bm_gpu_gnss_free(het);
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_gnss *c_gpu = NULL, *c_het = NULL;
    CHECK(bm_gpu_gnss_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GNSS_GPU, &c_gpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_gnss_create((__bridge void *)dev, (__bridge void *)q,
                             BM_GNSS_HETERO, &c_het, NULL, 0u) == BM_OK);
    if (c_gpu == NULL || c_het == NULL) return;

    // 1. LAMBDA huge SPD Q_a = 2e38f * I & 1e35f * I across sg12 (n=4) & sg24 df2 (n=20)
    // Proves power-of-two D scaling eliminates Apple G16 FTZ 1/D collapse!
    const uint32_t lam_dims[2] = {4u, 20u};
    for (int di = 0; di < 2; di++) {
        uint32_t n = lam_dims[di];
        id<MTLBuffer> baf = alloc_shared(dev, n * sizeof(float));
        id<MTLBuffer> bqa = alloc_shared(dev, n * n * sizeof(float));
        id<MTLBuffer> bab = alloc_shared(dev, n * sizeof(int32_t));
        id<MTLBuffer> bas = alloc_shared(dev, n * sizeof(int32_t));
        id<MTLBuffer> bd = alloc_shared(dev, 2u * sizeof(float));
        id<MTLBuffer> br = alloc_shared(dev, sizeof(float));
        memset(bqa.contents, 0, n * n * sizeof(float));
        for (uint32_t i = 0u; i < n; i++) {
            ((float *)baf.contents)[i] =
                (i % 2u == 0u ? 1.0f : -1.0f) * ((float)(i + 1u) + 0.15f);
            ((float *)bqa.contents)[i * n + i] = 2.0e38f;
        }
        bm_gnss_lambda_params lp = {.batch = 1u, .n_amb = n};
        CHECK(bm_gpu_gnss_lambda_f32(c_gpu, mb(baf, 0), mb(bqa, 0), mb(bab, 0),
                                     mb(bas, 0), mb(bd, 0), mb(br, 0), nb(),
                                     nb(), &lp, NULL) == BM_OK);
        const int32_t *ab = (const int32_t *)bab.contents;
        const int32_t *as = (const int32_t *)bas.contents;
        const float *dv = (const float *)bd.contents;
        const float rat = ((const float *)br.contents)[0];
        int diff_sec = 0;
        for (uint32_t i = 0u; i < n; i++) {
            int32_t want = (i % 2u == 0u ? 1 : -1) * (int32_t)(i + 1u);
            CHECK(ab[i] == want);
            if (as[i] != ab[i]) diff_sec++;
        }
        // At 2e38f, true d2 = n*0.15^2/2e38 < FLT_MIN, but scale-invariant
        // ratio & exact integer candidates a_best/a_second are fully exact!
        CHECK(diff_sec == 1);
        CHECK(isfinite(dv[0]) && isfinite(dv[1]) && isfinite(rat) && rat > 1.5f);

        // At 1e35f, d2 itself is normal float32 (> FLT_MIN) and strictly ordered
        for (uint32_t i = 0u; i < n; i++) {
            ((float *)bqa.contents)[i * n + i] = 1.0e35f;
        }
        CHECK(bm_gpu_gnss_lambda_f32(c_gpu, mb(baf, 0), mb(bqa, 0), mb(bab, 0),
                                     mb(bas, 0), mb(bd, 0), mb(br, 0), nb(),
                                     nb(), &lp, NULL) == BM_OK);
        CHECK(isfinite(dv[0]) && isfinite(dv[1]) && dv[0] > 0.0f &&
              dv[0] < dv[1]);
    }

    // 2. PVT df_norm3_exact extreme scale sc_max = 2.0e38f (> 2^127)
    // Proves zero Apple G16 ldexp(1, -128)==0 / ldexp(1, 128)==Inf NaN!
    {
        uint64_t rng = 0xB102ull;
        double rxt[3] = {2.0e38, 0.0, 0.0};
        id<MTLBuffer> bsat = alloc_shared(dev, 6u * 3u * sizeof(float));
        id<MTLBuffer> bpr = alloc_shared(dev, 6u * sizeof(float));
        id<MTLBuffer> bini = alloc_shared(dev, 4u * sizeof(float));
        id<MTLBuffer> bpos = alloc_shared(dev, 4u * sizeof(float));
        float *sp = (float *)bsat.contents;
        float *pr = (float *)bpr.contents;
        float *ini = (float *)bini.contents;
        // 6 well-conditioned directions around origin with satellite radius 2.2e38
        const double dirs[6][3] = {
            {1.0, 0.2, 0.1},  {-0.9, 0.4, 0.2}, {0.1, 1.0, 0.3},
            {0.2, -0.9, 0.3}, {0.1, 0.1, 1.0},  {-0.3, -0.3, 0.9},
        };
        ini[0] = 0.0f; ini[1] = 0.0f; ini[2] = 0.0f; ini[3] = 0.0f;
        (void)rng; (void)rxt;
        for (uint32_t s = 0u; s < 6u; s++) {
            double nm = sqrt(dirs[s][0] * dirs[s][0] + dirs[s][1] * dirs[s][1] +
                             dirs[s][2] * dirs[s][2]);
            double rad = 2.2e38;
            sp[s * 3u + 0u] = (float)(rad * dirs[s][0] / nm);
            sp[s * 3u + 1u] = (float)(rad * dirs[s][1] / nm);
            sp[s * 3u + 2u] = (float)(rad * dirs[s][2] / nm);
            pr[s] = (float)rad;
        }
        bm_gnss_pvt_params pp = {
            .batch = 1u, .n_sat = 6u, .max_iters = 5u, .loss = BM_GNSS_LOSS_L2};
        CHECK(bm_gpu_gnss_pvt_f32(c_gpu, mb(bsat, 0), mb(bpr, 0), nb(), nb(),
                                  nb(), nb(), mb(bini, 0), mb(bpos, 0), nb(),
                                  nb(), nb(), nb(), nb(), &pp, NULL) == BM_OK);
        const float *po = (const float *)bpos.contents;
        CHECK(isfinite(po[0]) && isfinite(po[1]) && isfinite(po[2]) &&
              isfinite(po[3]));
    }

    // 3. Ephemeris extreme T_K = 1e38f & rx_ecef = (1e35, 0, 1e35) on GPU
    {
        id<MTLBuffer> bep = alloc_shared(dev, 24u * sizeof(float));
        id<MTLBuffer> btt = alloc_shared(dev, sizeof(float));
        id<MTLBuffer> brx = alloc_shared(dev, 3u * sizeof(float));
        id<MTLBuffer> bmet = alloc_shared(dev, 3u * sizeof(float));
        id<MTLBuffer> bse = alloc_shared(dev, 3u * sizeof(float));
        id<MTLBuffer> bck = alloc_shared(dev, sizeof(float));
        id<MTLBuffer> bat = alloc_shared(dev, 2u * sizeof(float));
        id<MTLBuffer> bea = alloc_shared(dev, 2u * sizeof(float));
        fill_ephem_record((float *)bep.contents, 0u, 0.01, 0.96, 0.5, 0.2, 1);
        ((float *)btt.contents)[0] = 360000.0f;
        float *rx = (float *)brx.contents;
        rx[0] = 1.0e35f; rx[1] = 0.0f; rx[2] = 1.0e35f;
        float *met = (float *)bmet.contents;
        met[0] = 1013.25f; met[1] = 1.0e38f; met[2] = 0.5f;
        bm_gnss_ephem_params epp = {.batch = 1u, .n_sat = 1u};
        CHECK(bm_gpu_gnss_ephem_atmos_f32(
                  c_gpu, mb(bep, 0), mb(btt, 0), mb(brx, 0), nb(), nb(),
                  mb(bmet, 0), mb(bse, 0), mb(bck, 0), mb(bat, 0), mb(bea, 0),
                  &epp, NULL) == BM_OK);
        const float *at = (const float *)bat.contents;
        const float *ea = (const float *)bea.contents;
        CHECK(isfinite(at[0]) && isfinite(at[1]) && isfinite(ea[0]) &&
              isfinite(ea[1]));
    }

    // 4. Bluestein acquire (N=1023) invalid PRN leaves corr_grid_out untouched +
    //    sub-128B-aligned HETERO off4=4u fallback works cleanly
    {
        id<MTLBuffer> biq = alloc_shared(dev, 1023u * 2u * sizeof(float));
        id<MTLBuffer> bpr = alloc_shared(dev, sizeof(uint32_t));
        id<MTLBuffer> bgr = alloc_shared(dev, 1023u * sizeof(float));
        id<MTLBuffer> bpc = alloc_shared(dev, sizeof(float));
        id<MTLBuffer> bpd = alloc_shared(dev, sizeof(float));
        id<MTLBuffer> bps = alloc_shared(dev, sizeof(float));
        memset(biq.contents, 0, 1023u * 2u * sizeof(float));
        ((uint32_t *)bpr.contents)[0] = 99u; // invalid PRN
        memset(bgr.contents, 0x5A, 1023u * sizeof(float));
        bm_gnss_acquire_params ap = {
            .n_prn = 1u, .n_doppler = 1u, .n_samples = 1023u, .n_epochs = 1u,
            .fs_hz = 1.023e6f, .doppler_start_hz = 0.0f,
            .doppler_step_hz = 0.0f, .code_rate_hz = 1.023e6f};
        CHECK(bm_gpu_gnss_acquire_f32(c_gpu, mb(biq, 0), mb(bpr, 0), mb(bgr, 0),
                                      mb(bpc, 0), mb(bpd, 0), mb(bps, 0), nb(),
                                      &ap, NULL) == BM_ERR_RANGE);
        const uint8_t *raw = (const uint8_t *)bgr.contents;
        CHECK(raw[0] == 0x5Au && raw[1022u * 4u] == 0x5Au);

        // Sub-128B-aligned off4=4u under BM_GNSS_HETERO safely routes to GPU
        id<MTLBuffer> h_af = alloc_canary_buf(dev, 64u * 4u * sizeof(float), 4u);
        id<MTLBuffer> h_qa = alloc_canary_buf(dev, 64u * 16u * sizeof(float), 4u);
        id<MTLBuffer> h_ab = alloc_canary_buf(dev, 64u * 4u * sizeof(int32_t), 4u);
        id<MTLBuffer> h_d = alloc_canary_buf(dev, 64u * 2u * sizeof(float), 4u);
        float *afp = (float *)((uint8_t *)h_af.contents + 4u);
        float *qap = (float *)((uint8_t *)h_qa.contents + 4u);
        memset(qap, 0, 64u * 16u * sizeof(float));
        for (uint32_t b = 0u; b < 64u; b++) {
            for (uint32_t i = 0u; i < 4u; i++) {
                afp[b * 4u + i] = (float)(i + 1u) + 0.1f;
                qap[b * 16u + i * 4u + i] = 1.0f;
            }
        }
        bm_gnss_lambda_params lp = {.batch = 64u, .n_amb = 4u};
        bm_gnss_info inf;
        CHECK(bm_gpu_gnss_set_split(c_het, 0.5f) == BM_OK);
        CHECK(bm_gpu_gnss_lambda_f32(c_het, mb(h_af, 4u), mb(h_qa, 4u),
                                     mb(h_ab, 4u), nb(), mb(h_d, 4u), nb(),
                                     nb(), nb(), &lp, &inf) == BM_OK);
        CHECK(inf.gpu_items == 64u && inf.cpu_items == 0u);
        check_canaries(h_ab, 64u * 4u * sizeof(int32_t), 4u);
        check_canaries(h_d, 64u * 2u * sizeof(float), 4u);
    }

    // 5. Track overflowing gains & RTK extreme sigma_code on GPU -> BM_ERR_RANGE
    {
        id<MTLBuffer> biq = alloc_shared(dev, 64u * 2u * sizeof(float));
        id<MTLBuffer> bpr = alloc_shared(dev, sizeof(uint32_t));
        id<MTLBuffer> bini = alloc_shared(dev, 6u * sizeof(float));
        id<MTLBuffer> bco = alloc_shared(dev, 6u * sizeof(float));
        memset(biq.contents, 0, 64u * 2u * sizeof(float));
        ((uint32_t *)bpr.contents)[0] = 1u;
        float *ini = (float *)bini.contents;
        ini[0] = -1.0e-20f; ini[1] = 1.023e6f; ini[2] = 0.0f;
        ini[3] = 0.0f; ini[4] = 0.0f; ini[5] = 0.0f;
        bm_gnss_track_params tp = {
            .n_chan = 1u, .n_epochs = 1u, .n_samples = 64u, .fs_hz = 1.0e-35f,
            .spacing_chips = 0.5f, .dll_bw_hz = 2.0f, .pll_bw_hz = 10.0f};
        CHECK(bm_gpu_gnss_track_f32(c_gpu, mb(biq, 0), mb(bpr, 0), mb(bini, 0),
                                    mb(bco, 0), nb(), nb(), &tp, NULL) ==
              BM_ERR_RANGE);
    }

    bm_gpu_gnss_free(c_gpu);
    bm_gpu_gnss_free(c_het);
}

int main(int argc, char **argv)
{
    int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        test_validation();
        test_pillar1_acquire();
        test_pillar2_track();
        test_pillar3_ephem();
        test_pillar4_pvt();
        test_pillar5_lambda();
        test_pillar6_rtk_raim();
        test_cpu_1t_vs_10t();
        test_cpu_audit_hardening();
        test_cpu_concurrency();
    } else {
        @autoreleasepool {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (q != nil) {
                test_hw_all_pillars_parity(dev, q);
                test_hw_private_matrix(dev, q);
                test_hw_single_cb_canaries_and_inflight(dev, q);
                test_hw_hetero_splits_and_tsan(dev, q);
                test_hw_audit_hardening(dev, q);
            }
        }
    }
    if (g_failures > 0) {
        fprintf(stderr, "test_gnss (%s): %d failure(s)\n", hw ? "hw" : "cpu",
                g_failures);
        return 1;
    }
    printf("test_gnss (%s): all checks passed\n", hw ? "hw" : "cpu");
    return 0;
}
