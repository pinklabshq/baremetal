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

#include <baremetal/mol.h>
#include <baremetal/status.h>

#define PI_D 3.14159265358979323846264338327950288

static int g_failures = 0;

static void fail(const char *msg, int line)
{
    fprintf(stderr, "FAIL tests/test_mol.m:%d: %s\n", line, msg);
    g_failures++;
}

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) fail(#cond, __LINE__);                                    \
    } while (0)

static inline uint64_t sm64(uint64_t *st)
{
    uint64_t z = (*st += 0x9E3779B97F4A7C15ull);
    z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ull;
    z = (z ^ (z >> 27)) * 0x94D049BB133111EBull;
    return z ^ (z >> 31);
}

static inline double u01(uint64_t *st)
{
    return (double)(sm64(st) >> 11) * 0x1.0p-53;
}

static double rel_l2_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

static double rel_l2_f32_d64(const float *a, const double *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - b[i];
        num += d * d;
        den += b[i] * b[i];
    }
    return den > 0.0 ? sqrt(num / den) : sqrt(num);
}

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Implementations
// ---------------------------------------------------------------------------

static void ref_sasa_d64(const float *pos_rad, const float *gamma, uint32_t n,
                         uint32_t m, float probe, double *area_out,
                         uint32_t *exp_out, double *tot_a, double *tot_e)
{
    float pts4[BM_MOL_SASA_MAX_PTS * 4u];
    bm_mol_fibonacci_sphere(m, pts4);
    double ta = 0.0, te = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double xi = pos_rad[i * 4u + 0u];
        double yi = pos_rad[i * 4u + 1u];
        double zi = pos_rad[i * 4u + 2u];
        double ri = (double)pos_rad[i * 4u + 3u] + (double)probe;
        uint32_t exp_c = 0u;
        if (ri > 0.0) {
            for (uint32_t k = 0u; k < m; k++) {
                double px = xi + ri * (double)pts4[k * 4u + 0u];
                double py = yi + ri * (double)pts4[k * 4u + 1u];
                double pz = zi + ri * (double)pts4[k * 4u + 2u];
                int buried = 0;
                for (uint32_t j = 0u; j < n; j++) {
                    if (j == i) continue;
                    double rj = (double)pos_rad[j * 4u + 3u] + (double)probe;
                    if (rj <= 0.0) continue;
                    double dx = px - (double)pos_rad[j * 4u + 0u];
                    double dy = py - (double)pos_rad[j * 4u + 1u];
                    double dz = pz - (double)pos_rad[j * 4u + 2u];
                    if (dx * dx + dy * dy + dz * dz < rj * rj) {
                        buried = 1;
                        break;
                    }
                }
                if (!buried) exp_c++;
            }
        }
        double a = 4.0 * PI_D * ri * ri * ((double)exp_c / (double)m);
        area_out[i] = a;
        if (exp_out != NULL) exp_out[i] = exp_c;
        ta += a;
        if (gamma != NULL) te += (double)gamma[i] * a;
    }
    *tot_a = ta;
    *tot_e = te;
}

static double ref_hct_d64(double r, double a, double b)
{
    if (r + b <= a || r <= 0.0 || b <= 0.0) return 0.0;
    double U = r + b;
    double dr = fabs(r - b);
    double L = a > dr ? a : dr;
    double term = (1.0 / L - 1.0 / U) +
                  0.25 * (r - (b * b) / r) * (1.0 / (U * U) - 1.0 / (L * L)) +
                  (0.5 / r) * log(L / U);
    double h = 0.5 * term;
    if (a < b - r) h += (1.0 / a - 1.0 / L);
    return h;
}

static double ref_gbsa_energy_d64(const double *pos3, const double *r_raw,
                                  const double *q, const double *sc, uint32_t n,
                                  const bm_mol_gbsa_params *p, double *R_out)
{
    double *R = R_out != NULL ? R_out : (double *)malloc(n * sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        double rho_i = r_raw[i] - (double)p->radius_offset;
        double I = 0.0;
        for (uint32_t j = 0u; j < n; j++) {
            if (j == i) continue;
            double dx = pos3[i * 3u + 0u] - pos3[j * 3u + 0u];
            double dy = pos3[i * 3u + 1u] - pos3[j * 3u + 1u];
            double dz = pos3[i * 3u + 2u] - pos3[j * 3u + 2u];
            double r = sqrt(dx * dx + dy * dy + dz * dz);
            double b = sc[j] * (r_raw[j] - (double)p->radius_offset);
            I += ref_hct_d64(r, rho_i, b);
        }
        double psi = rho_i * I;
        double u = (double)p->obc_alpha * psi - (double)p->obc_beta * psi * psi +
                   (double)p->obc_gamma * psi * psi * psi;
        double inv_R = 1.0 / rho_i - tanh(u) / r_raw[i];
        R[i] = 1.0 / inv_R;
    }
    double tau = (double)p->coulomb_const *
                 (1.0 / (double)p->eps_in - 1.0 / (double)p->eps_out);
    double E = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        E += -0.5 * tau * (q[i] * q[i] / R[i]);
        for (uint32_t j = i + 1u; j < n; j++) {
            double dx = pos3[i * 3u + 0u] - pos3[j * 3u + 0u];
            double dy = pos3[i * 3u + 1u] - pos3[j * 3u + 1u];
            double dz = pos3[i * 3u + 2u] - pos3[j * 3u + 2u];
            double r2 = dx * dx + dy * dy + dz * dz;
            double RR = R[i] * R[j];
            double f = sqrt(r2 + RR * exp(-r2 / (4.0 * RR)));
            E += -tau * (q[i] * q[j] / f);
        }
    }
    if (R_out == NULL) free(R);
    return E;
}

static void make_rot_from_quat(double w, double x, double y, double z,
                               double R[9])
{
    double n = sqrt(w * w + x * x + y * y + z * z);
    w /= n; x /= n; y /= n; z /= n;
    R[0] = w * w + x * x - y * y - z * z;
    R[1] = 2.0 * (x * y - w * z);
    R[2] = 2.0 * (x * z + w * y);
    R[3] = 2.0 * (x * y + w * z);
    R[4] = w * w - x * x + y * y - z * z;
    R[5] = 2.0 * (y * z - w * x);
    R[6] = 2.0 * (x * z - w * y);
    R[7] = 2.0 * (y * z + w * x);
    R[8] = w * w - x * x - y * y + z * z;
}

static double det3_f32(const float R[9])
{
    double a = R[0], b = R[1], c = R[2];
    double d = R[3], e = R[4], f = R[5];
    double g = R[6], h = R[7], k = R[8];
    return a * (e * k - f * h) - b * (d * k - f * g) + c * (d * h - e * g);
}

// ---------------------------------------------------------------------------
// Non-HW CPU & Validation Tests
// ---------------------------------------------------------------------------

static void test_validation_and_priority(void)
{
    bm_mol_sasa_params sp = {4u, 64u, 1.4f, 0u, 0u};
    CHECK(bm_mol_sasa_params_check(&sp) == BM_OK);
    sp.flags = 1u;
    CHECK(bm_mol_sasa_params_check(&sp) == BM_ERR_ARG);
    sp.flags = 0u;
    sp.probe_radius = NAN;
    CHECK(bm_mol_sasa_params_check(&sp) == BM_ERR_NONFINITE);
    sp.probe_radius = -0.1f;
    CHECK(bm_mol_sasa_params_check(&sp) == BM_ERR_RANGE);
    sp.probe_radius = 1.4f;
    sp.n_sphere_pts = 16u;
    CHECK(bm_mol_sasa_params_check(&sp) == BM_ERR_RANGE);

    // NONFINITE > RANGE status priority on SASA inputs
    float pr_bad[8] = {NAN, 0.0f, 0.0f, -1.0f, 0.0f, 0.0f, 0.0f, -2.0f};
    float ar_bad[2];
    sp.n = 2u; sp.n_sphere_pts = 64u;
    CHECK(bm_cpu_mol_sasa_f32(pr_bad, NULL, ar_bad, NULL, NULL, NULL, &sp,
                              NULL) == BM_ERR_NONFINITE);
    pr_bad[0] = 0.0f;
    CHECK(bm_cpu_mol_sasa_f32(pr_bad, NULL, ar_bad, NULL, NULL, NULL, &sp,
                              NULL) == BM_ERR_RANGE);
    // Overlap rejection
    CHECK(bm_cpu_mol_sasa_f32(pr_bad, NULL, pr_bad, NULL, NULL, NULL, &sp,
                              NULL) == BM_ERR_ARG);

    // GBSA validation & NONFINITE > RANGE priority
    bm_mol_gbsa_params gp = bm_mol_gbsa_params_default(2u);
    CHECK(bm_mol_gbsa_params_check(&gp) == BM_OK);
    float q_bad[2] = {1.0f, NAN};
    float pr_g[8] = {0.0f, 0.0f, 0.0f, 0.01f, 3.0f, 0.0f, 0.0f, 1.5f};
    float br_g[2];
    CHECK(bm_cpu_mol_gbsa_f32(pr_g, q_bad, NULL, br_g, NULL, NULL, &gp, NULL) ==
          BM_ERR_NONFINITE);
    q_bad[1] = -1.0f;
    CHECK(bm_cpu_mol_gbsa_f32(pr_g, q_bad, NULL, br_g, NULL, NULL, &gp, NULL) ==
          BM_ERR_RANGE);

    // PB validation & NONFINITE > RANGE priority
    bm_mol_pb_params pbp = {4u, 4u, 4u, 0.5f, BM_MOL_PB_NONLINEAR, 2u, 2u, 2u,
                            8u, 0.0f, 0u, 0u};
    CHECK(bm_mol_pb_params_check(&pbp) == BM_OK);
    float e64[64], k64[64], r64[64], o64[64];
    for (int i = 0; i < 64; i++) {
        e64[i] = 1.0f; k64[i] = 0.0f; r64[i] = 0.0f;
    }
    e64[0] = -1.0f; r64[1] = NAN;
    CHECK(bm_cpu_mol_pb_solve_f32(e64, k64, r64, NULL, o64, NULL, &pbp, NULL) ==
          BM_ERR_NONFINITE);
    r64[1] = 0.0f;
    CHECK(bm_cpu_mol_pb_solve_f32(e64, k64, r64, NULL, o64, NULL, &pbp, NULL) ==
          BM_ERR_RANGE);

    // FFT dock validation
    bm_mol_fft_dock_params dp = {8u, 8u, 8u, 4u, 2u, 4u, 1.0f, 4.0f, 4.0f, 4.0f,
                                 0u, 0u};
    CHECK(bm_mol_fft_dock_params_check(&dp) == BM_OK);
    dp.nx = 12u; // non-pow2
    CHECK(bm_mol_fft_dock_params_check(&dp) == BM_ERR_RANGE);

    // Kabsch validation & NONFINITE > RANGE priority
    bm_mol_kabsch_params kp = {1u, 2u, 0u, 0u};
    float mob2[8] = {0, 0, 0, 0, 1, 0, 0, 0};
    float ref2[8] = {NAN, 0, 0, 0, 1, 0, 0, 0};
    float w2[2] = {-1.0f, 1.0f};
    float rot[9], tr[4], rm[1];
    CHECK(bm_cpu_mol_kabsch_rmsd_f32(mob2, ref2, w2, rot, tr, rm, NULL, &kp,
                                     NULL) == BM_ERR_NONFINITE);
    ref2[0] = 0.0f;
    CHECK(bm_cpu_mol_kabsch_rmsd_f32(mob2, ref2, w2, rot, tr, rm, NULL, &kp,
                                     NULL) == BM_ERR_RANGE);

    // Contact map validation
    bm_mol_contact_params cp = {1u, 4u, 6.0f, 5.0f, 12.0f, 16u, 0.0f, 0.0f,
                                0.0f, 0u, 0u};
    CHECK(bm_mol_contact_params_check(&cp) == BM_OK);
    CHECK(bm_cpu_mol_contact_map_f32(mob2, NULL, NULL, NULL, NULL, NULL, NULL,
                                     &cp, NULL) == BM_ERR_ARG);
}

static void test_cpu_sasa(void)
{
    // 1. Isolated sphere exact analytical area: A = 4 * pi * (r + r_p)^2
    float iso[4] = {1.5f, -2.0f, 3.25f, 1.7f};
    float g1[1] = {0.0054f};
    float a1 = 0.0f;
    uint32_t e1 = 0u;
    double ta = 0.0, te = 0.0;
    bm_mol_sasa_params sp = {1u, 256u, 1.4f, 1u, 0u};
    CHECK(bm_cpu_mol_sasa_f32(iso, g1, &a1, &e1, &ta, &te, &sp, NULL) == BM_OK);
    double R = 1.7 + 1.4;
    double expected_iso = 4.0 * PI_D * R * R;
    CHECK(e1 == 256u);
    CHECK(fabs(ta - expected_iso) / expected_iso < 1e-6);
    CHECK(fabs(te - 0.0054 * expected_iso) / (0.0054 * expected_iso) < 1e-6);

    // 2. Overlapping dimer converges monotonically to exact spherical-cap lens area
    double R1 = 2.0 + 1.4, R2 = 1.7 + 1.4, d = 3.5;
    double exact_a1 =
        2.0 * PI_D * R1 * (R1 + (d * d + R1 * R1 - R2 * R2) / (2.0 * d));
    float dimer[8] = {0.0f, 0.0f, 0.0f, 2.0f, (float)d, 0.0f, 0.0f, 1.7f};
    double prev_err = 1.0;
    uint32_t ms[3] = {64u, 256u, 1024u};
    for (int k = 0; k < 3; k++) {
        float da[2];
        sp.n = 2u; sp.n_sphere_pts = ms[k]; sp.threads = 0u;
        CHECK(bm_cpu_mol_sasa_f32(dimer, NULL, da, NULL, NULL, NULL, &sp,
                                  NULL) == BM_OK);
        double err = fabs((double)da[0] - exact_a1) / exact_a1;
        CHECK(err < prev_err);
        prev_err = err;
    }
    CHECK(prev_err < 5e-3);

    // 3. Completely buried atom gives exact 0 exposed points
    float bur[8] = {0.0f, 0.0f, 0.0f, 1.0f, 0.1f, 0.0f, 0.0f, 3.0f};
    float ba[2]; uint32_t be[2];
    sp.n = 2u; sp.n_sphere_pts = 128u;
    CHECK(bm_cpu_mol_sasa_f32(bur, NULL, ba, be, NULL, NULL, &sp, NULL) == BM_OK);
    CHECK(be[0] == 0u && ba[0] == 0.0f);

    // 4. 128-atom globular protein cluster: 0 mismatched exposed points & 1T == 10T
    const uint32_t N = 128u;
    float *pr = (float *)malloc(N * 4u * sizeof(float));
    float *gm = (float *)malloc(N * sizeof(float));
    float *a_1t = (float *)malloc(N * sizeof(float));
    float *a_mt = (float *)malloc(N * sizeof(float));
    uint32_t *e_1t = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint32_t *e_mt = (uint32_t *)malloc(N * sizeof(uint32_t));
    double *a_ref = (double *)malloc(N * sizeof(double));
    uint32_t *e_ref = (uint32_t *)malloc(N * sizeof(uint32_t));
    uint64_t rng = 0x16201ull;
    for (uint32_t i = 0u; i < N; i++) {
        pr[i * 4u + 0u] = (float)((u01(&rng) - 0.5) * 14.0);
        pr[i * 4u + 1u] = (float)((u01(&rng) - 0.5) * 14.0);
        pr[i * 4u + 2u] = (float)((u01(&rng) - 0.5) * 14.0);
        pr[i * 4u + 3u] = (float)(1.2 + 0.8 * u01(&rng));
        gm[i] = (float)(0.005 + 0.01 * u01(&rng));
    }
    sp.n = N; sp.n_sphere_pts = 128u; sp.probe_radius = 1.4f;
    sp.threads = 1u;
    double ta1 = 0, te1 = 0, tam = 0, tem = 0, tar = 0, ter = 0;
    CHECK(bm_cpu_mol_sasa_f32(pr, gm, a_1t, e_1t, &ta1, &te1, &sp, NULL) == BM_OK);
    sp.threads = 10u;
    CHECK(bm_cpu_mol_sasa_f32(pr, gm, a_mt, e_mt, &tam, &tem, &sp, NULL) == BM_OK);
    ref_sasa_d64(pr, gm, N, 128u, 1.4f, a_ref, e_ref, &tar, &ter);

    uint32_t mis_ref = 0u, mis_mt = 0u;
    for (uint32_t i = 0u; i < N; i++) {
        if (e_1t[i] != e_ref[i]) mis_ref++;
        if (e_1t[i] != e_mt[i]) mis_mt++;
    }
    CHECK(mis_mt == 0u);
    CHECK(mis_ref == 0u);
    CHECK(rel_l2_f32_d64(a_1t, a_ref, N) < 1e-6);
    CHECK(fabs(ta1 - tar) / tar < 1e-6);
    CHECK(fabs(te1 - ter) / ter < 1e-6);

    free(pr); free(gm); free(a_1t); free(a_mt);
    free(e_1t); free(e_mt); free(a_ref); free(e_ref);
}

static void test_cpu_gbsa(void)
{
    // 1. Exact Born ion analytical limit
    float ion_pr[4] = {0.0f, 0.0f, 0.0f, 1.8f};
    float ion_q[1] = {2.0f};
    float ion_br[1] = {0.0f};
    float ion_f[4] = {0};
    double ion_e = 0.0;
    bm_mol_gbsa_params gp = bm_mol_gbsa_params_default(1u);
    gp.radius_offset = 0.0f;
    CHECK(bm_cpu_mol_gbsa_f32(ion_pr, ion_q, NULL, ion_br, ion_f, &ion_e, &gp,
                              NULL) == BM_OK);
    double exact_born = -0.5 * (1.0 / 1.0 - 1.0 / 78.5) * (4.0 / 1.8);
    CHECK(fabs((double)ion_br[0] - 1.8) < 1e-6);
    CHECK(fabs(ion_e - exact_born) / fabs(exact_born) < 1e-6);
    CHECK(fabsf(ion_f[0]) == 0.0f && fabsf(ion_f[1]) == 0.0f &&
          fabsf(ion_f[2]) == 0.0f);

    // 2. Exact Central Finite-Difference Force Verification (Born-radius chain rule!)
    // Test BOTH offset = 0.09f (standard OBC-II) AND offset = 0.0f!
    const uint32_t M = 12u;
    uint64_t rng = 0x16202ull;
    float pr_f[M * 4u], q_f[M], sc_f[M], br_f[M], frc_f[M * 4u];
    double pos_d[M * 3u], r_d[M], q_d[M], sc_d[M], R_d[M];
    for (uint32_t i = 0u; i < M; i++) {
        // Spread atoms with both overlapping (d ~ 1.5 A) and distant pairs
        double x = (i % 3u) * 1.9 + (u01(&rng) - 0.5) * 0.7;
        double y = ((i / 3u) % 2u) * 2.1 + (u01(&rng) - 0.5) * 0.7;
        double z = (i / 6u) * 2.4 + (u01(&rng) - 0.5) * 0.7;
        double r = 1.2 + 0.7 * u01(&rng);
        double q = (u01(&rng) - 0.45) * 1.8;
        double s = 0.75 + 0.15 * u01(&rng);
        pr_f[i * 4u + 0u] = (float)x; pos_d[i * 3u + 0u] = (double)pr_f[i * 4u + 0u];
        pr_f[i * 4u + 1u] = (float)y; pos_d[i * 3u + 1u] = (double)pr_f[i * 4u + 1u];
        pr_f[i * 4u + 2u] = (float)z; pos_d[i * 3u + 2u] = (double)pr_f[i * 4u + 2u];
        pr_f[i * 4u + 3u] = (float)r; r_d[i] = (double)pr_f[i * 4u + 3u];
        q_f[i] = (float)q; q_d[i] = (double)q_f[i];
        sc_f[i] = (float)s; sc_d[i] = (double)sc_f[i];
    }

    float offsets[2] = {0.09f, 0.0f};
    for (int oi = 0; oi < 2; oi++) {
        gp = bm_mol_gbsa_params_default(M);
        gp.radius_offset = offsets[oi];
        gp.coulomb_const = 332.0637f;
        double E_got = 0.0;
        CHECK(bm_cpu_mol_gbsa_f32(pr_f, q_f, sc_f, br_f, frc_f, &E_got, &gp,
                                  NULL) == BM_OK);
        double E_ref = ref_gbsa_energy_d64(pos_d, r_d, q_d, sc_d, M, &gp, R_d);
        CHECK(fabs(E_got - E_ref) / fabs(E_ref) < 1e-5);
        CHECK(rel_l2_f32_d64(br_f, R_d, M) < 1e-5);

        // Central finite difference check on ALL 3*M components
        const double h = 1e-5;
        double max_f_rel = 0.0, f_norm = 0.0, err_sq = 0.0;
        for (uint32_t i = 0u; i < M; i++) {
            for (uint32_t ax = 0u; ax < 3u; ax++) {
                double orig = pos_d[i * 3u + ax];
                pos_d[i * 3u + ax] = orig + h;
                double ep = ref_gbsa_energy_d64(pos_d, r_d, q_d, sc_d, M, &gp, NULL);
                pos_d[i * 3u + ax] = orig - h;
                double em = ref_gbsa_energy_d64(pos_d, r_d, q_d, sc_d, M, &gp, NULL);
                pos_d[i * 3u + ax] = orig;
                double fd = -(ep - em) / (2.0 * h);
                double got = (double)frc_f[i * 4u + ax];
                double d = got - fd;
                err_sq += d * d;
                f_norm += fd * fd;
                double rerr = fabs(d) / (fabs(fd) + 1e-3);
                if (rerr > max_f_rel) max_f_rel = rerr;
            }
        }
        CHECK(sqrt(err_sq / f_norm) < 1e-5);
        CHECK(max_f_rel < 1e-4);

        // Exact Newton 3rd Law & zero net torque
        double sf[3] = {0, 0, 0}, stq[3] = {0, 0, 0}, sum_mag = 0.0, sum_rm = 0.0;
        for (uint32_t i = 0u; i < M; i++) {
            double fx = frc_f[i * 4u + 0u], fy = frc_f[i * 4u + 1u],
                   fz = frc_f[i * 4u + 2u];
            double x = pr_f[i * 4u + 0u], y = pr_f[i * 4u + 1u],
                   z = pr_f[i * 4u + 2u];
            sf[0] += fx; sf[1] += fy; sf[2] += fz;
            stq[0] += y * fz - z * fy;
            stq[1] += z * fx - x * fz;
            stq[2] += x * fy - y * fx;
            sum_mag += sqrt(fx * fx + fy * fy + fz * fz);
            sum_rm += sqrt(x * x + y * y + z * z) *
                      sqrt(fx * fx + fy * fy + fz * fz);
        }
        CHECK(sqrt(sf[0] * sf[0] + sf[1] * sf[1] + sf[2] * sf[2]) <
              1e-5 * sum_mag);
        CHECK(sqrt(stq[0] * stq[0] + stq[1] * stq[1] + stq[2] * stq[2]) <
              1e-5 * sum_rm);
    }

    // 3. 1T == 10T parity on 96-atom cluster
    const uint32_t N = 96u;
    float *pr = (float *)malloc(N * 4u * sizeof(float));
    float *q = (float *)malloc(N * sizeof(float));
    float *br1 = (float *)malloc(N * sizeof(float));
    float *brm = (float *)malloc(N * sizeof(float));
    float *f1 = (float *)malloc(N * 4u * sizeof(float));
    float *fm = (float *)malloc(N * 4u * sizeof(float));
    for (uint32_t i = 0u; i < N; i++) {
        pr[i * 4u + 0u] = (float)((u01(&rng) - 0.5) * 18.0);
        pr[i * 4u + 1u] = (float)((u01(&rng) - 0.5) * 18.0);
        pr[i * 4u + 2u] = (float)((u01(&rng) - 0.5) * 18.0);
        pr[i * 4u + 3u] = (float)(1.2 + 0.6 * u01(&rng));
        q[i] = (float)((u01(&rng) - 0.5) * 1.4);
    }
    gp = bm_mol_gbsa_params_default(N);
    double e1 = 0.0, em = 0.0;
    gp.threads = 1u;
    CHECK(bm_cpu_mol_gbsa_f32(pr, q, NULL, br1, f1, &e1, &gp, NULL) == BM_OK);
    gp.threads = 10u;
    CHECK(bm_cpu_mol_gbsa_f32(pr, q, NULL, brm, fm, &em, &gp, NULL) == BM_OK);
    CHECK(rel_l2_f32(br1, brm, N) < 1e-6);
    CHECK(rel_l2_f32(f1, fm, N * 4u) < 1e-6);
    CHECK(fabs(e1 - em) / fabs(e1) < 1e-6);
    free(pr); free(q); free(br1); free(brm); free(f1); free(fm);
}

static void test_cpu_pb_solve(void)
{
    // 1. Exact Kirkwood / Debye-Huckel Born Ion solvation energy & potential
    const uint32_t n = 32u;
    const size_t nv = (size_t)n * n * n;
    const float h = 0.5f;
    const float orig = -0.5f * (float)(n - 1u) * h;
    float ion_pr[4] = {0.0f, 0.0f, 0.0f, 2.0f};
    float ion_q[1] = {1.0f};
    float *eps_s = (float *)malloc(nv * sizeof(float));
    float *k2_s = (float *)malloc(nv * sizeof(float));
    float *rho_s = (float *)malloc(nv * sizeof(float));
    float *pi_s = (float *)malloc(nv * sizeof(float));
    float *phi_s = (float *)malloc(nv * sizeof(float));
    float *eps_v = (float *)malloc(nv * sizeof(float));
    float *k2_v = (float *)malloc(nv * sizeof(float));
    float *rho_v = (float *)malloc(nv * sizeof(float));
    float *pi_v = (float *)malloc(nv * sizeof(float));
    float *phi_v = (float *)malloc(nv * sizeof(float));

    const float eps_in = 2.0f, eps_out = 80.0f, kappa = 0.15f;
    CHECK(bm_mol_pb_setup_atoms_f32(ion_pr, ion_q, 1u, n, n, n, h, orig, orig,
                                    orig, eps_in, eps_out, kappa, 0.0f, eps_s,
                                    k2_s, rho_s, pi_s) == BM_OK);
    CHECK(bm_mol_pb_setup_atoms_f32(ion_pr, ion_q, 1u, n, n, n, h, orig, orig,
                                    orig, eps_in, eps_in, 0.0f, 0.0f, eps_v,
                                    k2_v, rho_v, pi_v) == BM_OK);

    // Check monotonic V-cycle residual decay on LPBE & NPBE
    bm_mol_pb_params pbp = {n, n, n, h, BM_MOL_PB_LINEAR, 1u, 2u, 2u, 32u,
                            0.0f, 0u, 0u};
    double res1 = 0.0, res10 = 0.0, res_v = 0.0;
    CHECK(bm_cpu_mol_pb_solve_f32(eps_s, k2_s, rho_s, pi_s, phi_s, &res1, &pbp,
                                  NULL) == BM_OK);
    pbp.n_vcycles = 12u;
    CHECK(bm_cpu_mol_pb_solve_f32(eps_s, k2_s, rho_s, pi_s, phi_s, &res10, &pbp,
                                  NULL) == BM_OK);
    CHECK(res10 < res1);
    CHECK(res10 < 1e-5);

    CHECK(bm_cpu_mol_pb_solve_f32(eps_v, k2_v, rho_v, pi_v, phi_v, &res_v, &pbp,
                                  NULL) == BM_OK);
    CHECK(res_v < 1e-5);

    // Reaction-field solvation energy DeltaG = 0.5 * h^3 * sum rho * (phi_solv - phi_vac)
    double dg_num = 0.0;
    double h3 = (double)h * h * h;
    for (size_t i = 0u; i < nv; i++) {
        dg_num += 0.5 * h3 * (double)rho_s[i] * ((double)phi_s[i] - (double)phi_v[i]);
    }
    double a = 2.0;
    double dg_kirkwood = (1.0 / (8.0 * PI_D * a)) *
                         (1.0 / ((double)eps_out * (1.0 + (double)kappa * a)) -
                          1.0 / (double)eps_in);
    // Discrete 32^3 h=0.5 cavity staircase matches analytical Kirkwood within ~5%
    CHECK(fabs(dg_num - dg_kirkwood) / fabs(dg_kirkwood) < 0.08);

    // Exterior Debye-Huckel potential at r = 5.0 A matches analytical formula
    uint32_t ix = (uint32_t)((5.0f - orig) / h + 0.5f);
    uint32_t ic = n / 2u;
    double rx = orig + ix * h, ry = orig + ic * h, rz = orig + ic * h;
    double r_pt = sqrt(rx * rx + ry * ry + rz * rz);
    double phi_dh = (1.0 / (4.0 * PI_D * eps_out * r_pt)) *
                    exp(-kappa * (r_pt - a)) / (1.0 + kappa * a);
    double phi_got = (double)phi_s[((size_t)ic * n + ic) * n + ix];
    CHECK(fabs(phi_got - phi_dh) / fabs(phi_dh) < 0.06);

    // 2. Nonlinear PB (NPBE) convergence + non-power-of-two 24^3 & odd 17^3 + huge phi overflow guard
    pbp.eq_type = BM_MOL_PB_NONLINEAR;
    pbp.n_vcycles = 12u;
    double res_nl = 0.0;
    // Scale charge up to drive genuine nonlinearity (|phi| ~ 2)
    for (size_t i = 0u; i < nv; i++) rho_s[i] *= 40.0f;
    CHECK(bm_cpu_mol_pb_solve_f32(eps_s, k2_s, rho_s, pi_s, phi_s, &res_nl,
                                  &pbp, NULL) == BM_OK);
    CHECK(res_nl < 1e-5);

    // Overflow-safe sinh(phi) guard with huge interior initial guess |phi_0| = 1000
    for (size_t i = 0u; i < nv; i++) {
        uint32_t z = (uint32_t)(i / ((size_t)n * n));
        uint32_t rem = (uint32_t)(i - (size_t)z * n * n);
        uint32_t y = rem / n, x = rem - y * n;
        if (x > 0u && x + 1u < n && y > 0u && y + 1u < n && z > 0u &&
            z + 1u < n) {
            pi_s[i] = ((x + y + z) & 1u) ? 1000.0f : -1000.0f;
        }
    }
    pbp.n_vcycles = 16u;
    CHECK(bm_cpu_mol_pb_solve_f32(eps_s, k2_s, rho_s, pi_s, phi_s, &res_nl,
                                  &pbp, NULL) == BM_OK);
    for (size_t i = 0u; i < nv; i++) CHECK(isfinite(phi_s[i]));

    // Odd vertex-centered 17^3 grid test
    const uint32_t no = 17u;
    const size_t nvo = (size_t)no * no * no;
    float *eo = (float *)malloc(nvo * sizeof(float));
    float *ko = (float *)malloc(nvo * sizeof(float));
    float *ro = (float *)malloc(nvo * sizeof(float));
    float *po = (float *)malloc(nvo * sizeof(float));
    for (size_t i = 0u; i < nvo; i++) {
        eo[i] = 4.0f; ko[i] = 0.5f; ro[i] = 0.0f;
    }
    ro[((size_t)8u * no + 8u) * no + 8u] = 10.0f;
    bm_mol_pb_params pb_odd = {no, no, no, 0.5f, BM_MOL_PB_NONLINEAR, 12u, 2u,
                               2u, 32u, 0.0f, 0u, 0u};
    double res_odd = 0.0;
    CHECK(bm_cpu_mol_pb_solve_f32(eo, ko, ro, NULL, po, &res_odd, &pb_odd,
                                  NULL) == BM_OK);
    CHECK(res_odd < 1e-5);

    free(eps_s); free(k2_s); free(rho_s); free(pi_s); free(phi_s);
    free(eps_v); free(k2_v); free(rho_v); free(pi_v); free(phi_v);
    free(eo); free(ko); free(ro); free(po);
}

static void test_cpu_fft_dock(void)
{
    // 1. Direct O(N^6) spatial correlation parity on 8x8x8
    const uint32_t nx = 8u, ny = 8u, nz = 8u;
    const size_t nv = (size_t)nx * ny * nz;
    float rec[512 * 2u], lig_grid[512 * 2u], corr[512 * 2u];
    uint64_t rng = 0x16203ull;
    for (size_t i = 0u; i < nv * 2u; i++) {
        rec[i] = (float)(u01(&rng) - 0.5);
    }
    const uint32_t n_lig = 16u;
    float lig_pos[16u * 4u], lig_val[16u * 2u];
    for (uint32_t a = 0u; a < n_lig; a++) {
        lig_pos[a * 4u + 0u] = (float)((u01(&rng) - 0.5) * 6.0);
        lig_pos[a * 4u + 1u] = (float)((u01(&rng) - 0.5) * 6.0);
        lig_pos[a * 4u + 2u] = (float)((u01(&rng) - 0.5) * 6.0);
        lig_pos[a * 4u + 3u] = 1.0f;
        lig_val[a * 2u + 0u] = (float)(u01(&rng) * 2.0 - 0.5);
        lig_val[a * 2u + 1u] = (float)(u01(&rng) - 0.5);
    }
    float rots[2u * 9u] = {1, 0, 0, 0, 1, 0, 0, 0, 1,
                           0, -1, 0, 1, 0, 0, 0, 0, 1};
    bm_mol_dock_pose poses[2u * 8u];
    bm_mol_fft_dock_params dp = {nx, ny, nz, n_lig, 2u, 8u, 1.0f, 4.0f, 4.0f,
                                 4.0f, 0u, 0u};
    CHECK(bm_cpu_mol_fft_dock_f32(rec, lig_pos, lig_val, rots, poses, corr, &dp,
                                  NULL) == BM_OK);

    // Direct O(N^6) spatial correlation for orientation 0 (identity rotation)
    CHECK(bm_mol_dock_voxelize_grid_f32(lig_pos, lig_val, n_lig, nx, ny, nz,
                                        1.0f, 4.0f, 4.0f, 4.0f,
                                        lig_grid) == BM_OK);
    double ref_c[512];
    for (uint32_t tz = 0u; tz < nz; tz++) {
        for (uint32_t ty = 0u; ty < ny; ty++) {
            for (uint32_t tx = 0u; tx < nx; tx++) {
                double s = 0.0;
                for (uint32_t z = 0u; z < nz; z++) {
                    uint32_t lz = (z + tz) & (nz - 1u);
                    for (uint32_t y = 0u; y < ny; y++) {
                        uint32_t ly = (y + ty) & (ny - 1u);
                        for (uint32_t x = 0u; x < nx; x++) {
                            uint32_t lx = (x + tx) & (nx - 1u);
                            size_t ri = ((size_t)z * ny + y) * nx + x;
                            size_t li = ((size_t)lz * ny + ly) * nx + lx;
                            s += (double)rec[ri * 2u] * (double)lig_grid[li * 2u] +
                                 (double)rec[ri * 2u + 1u] *
                                     (double)lig_grid[li * 2u + 1u];
                        }
                    }
                }
                ref_c[((size_t)tz * ny + ty) * nx + tx] = s;
            }
        }
    }
    CHECK(rel_l2_f32_d64(corr, ref_c, nv) < 1e-5);

    // 2. Exact Translated-Copy Peak Recovery on 16x16x16 with exact shift (5, 9, 11)
    const uint32_t m = 16u;
    const size_t mv = (size_t)m * m * m;
    float *rec16 = (float *)malloc(mv * 2u * sizeof(float));
    float lpos16[24u * 4u], lval16[24u * 2u];
    for (uint32_t a = 0u; a < 24u; a++) {
        lpos16[a * 4u + 0u] = (float)((int)(sm64(&rng) % 10u) - 5);
        lpos16[a * 4u + 1u] = (float)((int)(sm64(&rng) % 10u) - 5);
        lpos16[a * 4u + 2u] = (float)((int)(sm64(&rng) % 10u) - 5);
        lpos16[a * 4u + 3u] = 1.0f;
        lval16[a * 2u + 0u] = (float)(1.0 + u01(&rng));
        lval16[a * 2u + 1u] = (float)(0.5 - u01(&rng));
    }
    // Receptor centered at (8, 8, 8); ligand shifted by +(5, 9, 11) so
    // L(x + (5, 9, 11)) = R(x), producing an exact peak at (5, 9, 11).
    CHECK(bm_mol_dock_voxelize_grid_f32(lpos16, lval16, 24u, m, m, m, 1.0f,
                                        8.0f, 8.0f, 8.0f, rec16) == BM_OK);
    float eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    bm_mol_dock_pose poses16[4];
    bm_mol_fft_dock_params dp16 = {m, m, m, 24u, 1u, 4u, 1.0f, 13.0f, 17.0f,
                                   19.0f, 0u, 0u};
    CHECK(bm_cpu_mol_fft_dock_f32(rec16, lpos16, lval16, eye, poses16, NULL,
                                  &dp16, NULL) == BM_OK);
    CHECK(poses16[0].tx == 5u && poses16[0].ty == 9u && poses16[0].tz == 11u);
    free(rec16);
}

static void test_cpu_kabsch(void)
{
    const uint32_t B = 8u, N = 128u;
    float *ref = (float *)malloc(N * 4u * sizeof(float));
    float *mob = (float *)malloc((size_t)B * N * 4u * sizeof(float));
    float *aln = (float *)malloc((size_t)B * N * 4u * sizeof(float));
    float *w = (float *)malloc(N * sizeof(float));
    float rot[8u * 9u], tr[8u * 4u], rmsd[8u];
    double R_true[8u][9u];
    uint64_t rng = 0x16204ull;

    for (uint32_t i = 0u; i < N; i++) {
        ref[i * 4u + 0u] = (float)((u01(&rng) - 0.5) * 30.0);
        ref[i * 4u + 1u] = (float)((u01(&rng) - 0.5) * 20.0);
        ref[i * 4u + 2u] = (float)((u01(&rng) - 0.5) * 15.0);
        ref[i * 4u + 3u] = 0.0f;
        w[i] = (float)(0.5 + 2.0 * u01(&rng));
    }
    for (uint32_t b = 0u; b < B; b++) {
        make_rot_from_quat(u01(&rng) - 0.5, u01(&rng) - 0.5, u01(&rng) - 0.5,
                           u01(&rng) - 0.5, R_true[b]);
        double tx = (u01(&rng) - 0.5) * 50.0;
        double ty = (u01(&rng) - 0.5) * 50.0;
        double tz = (u01(&rng) - 0.5) * 50.0;
        // mob = R^T * (ref - t) so R * mob + t == ref!
        for (uint32_t i = 0u; i < N; i++) {
            double rx = ref[i * 4u + 0u] - tx;
            double ry = ref[i * 4u + 1u] - ty;
            double rz = ref[i * 4u + 2u] - tz;
            mob[((size_t)b * N + i) * 4u + 0u] =
                (float)(R_true[b][0] * rx + R_true[b][3] * ry + R_true[b][6] * rz);
            mob[((size_t)b * N + i) * 4u + 1u] =
                (float)(R_true[b][1] * rx + R_true[b][4] * ry + R_true[b][7] * rz);
            mob[((size_t)b * N + i) * 4u + 2u] =
                (float)(R_true[b][2] * rx + R_true[b][5] * ry + R_true[b][8] * rz);
            mob[((size_t)b * N + i) * 4u + 3u] = 0.0f;
        }
    }

    bm_mol_kabsch_params kp = {B, N, 0u, 0u};
    CHECK(bm_cpu_mol_kabsch_rmsd_f32(mob, ref, w, rot, tr, rmsd, aln, &kp,
                                     NULL) == BM_OK);
    for (uint32_t b = 0u; b < B; b++) {
        CHECK(rmsd[b] < 1e-5f);
        CHECK(fabs(det3_f32(&rot[b * 9u]) - 1.0) < 1e-5);
        double frob = 0.0;
        for (int k = 0; k < 9; k++) {
            double d = (double)rot[b * 9u + k] - R_true[b][k];
            frob += d * d;
        }
        CHECK(sqrt(frob) < 1e-5);
        CHECK(rel_l2_f32(&aln[(size_t)b * N * 4u], ref, N * 4u) < 1e-5);
    }

    // Also test exact RMSD < 1e-6 with aligned_out == NULL on well-conditioned coordinates
    float *mob1 = (float *)malloc(N * 4u * sizeof(float));
    double R0[9];
    make_rot_from_quat(0.7, -0.3, 0.5, 0.4, R0);
    for (uint32_t i = 0u; i < N; i++) {
        double rx = ref[i * 4u + 0u] - 3.0;
        double ry = ref[i * 4u + 1u] + 2.0;
        double rz = ref[i * 4u + 2u] - 1.5;
        mob1[i * 4u + 0u] = (float)(R0[0] * rx + R0[3] * ry + R0[6] * rz);
        mob1[i * 4u + 1u] = (float)(R0[1] * rx + R0[4] * ry + R0[7] * rz);
        mob1[i * 4u + 2u] = (float)(R0[2] * rx + R0[5] * ry + R0[8] * rz);
        mob1[i * 4u + 3u] = 0.0f;
    }
    kp.batch = 1u;
    CHECK(bm_cpu_mol_kabsch_rmsd_f32(mob1, ref, NULL, rot, tr, rmsd, NULL, &kp,
                                     NULL) == BM_OK);
    CHECK(rmsd[0] < 1e-6f);
    CHECK(fabs(det3_f32(rot) - 1.0) < 1e-6);

    // Improper mirror reflection test (z -> -z): MUST keep det(R) = +1, NOT -1!
    for (uint32_t i = 0u; i < N; i++) {
        mob1[i * 4u + 0u] = ref[i * 4u + 0u];
        mob1[i * 4u + 1u] = ref[i * 4u + 1u];
        mob1[i * 4u + 2u] = -ref[i * 4u + 2u];
        mob1[i * 4u + 3u] = 0.0f;
    }
    CHECK(bm_cpu_mol_kabsch_rmsd_f32(mob1, ref, NULL, rot, tr, rmsd, NULL, &kp,
                                     NULL) == BM_OK);
    CHECK(fabs(det3_f32(rot) - 1.0) < 1e-6);
    CHECK(rmsd[0] > 1.0f);

    // Extreme dynamic range: 1e-18f and 1e18f scales!
    float scales[2] = {1e-18f, 1e18f};
    float *ref_s = (float *)malloc(N * 4u * sizeof(float));
    float *mob_s = (float *)malloc(N * 4u * sizeof(float));
    for (int si = 0; si < 2; si++) {
        float sc = scales[si];
        for (uint32_t i = 0u; i < N; i++) {
            ref_s[i * 4u + 0u] = ref[i * 4u + 0u] * sc;
            ref_s[i * 4u + 1u] = ref[i * 4u + 1u] * sc;
            ref_s[i * 4u + 2u] = ref[i * 4u + 2u] * sc;
            ref_s[i * 4u + 3u] = 0.0f;
            mob_s[i * 4u + 0u] = (float)(R0[0] * ref[i * 4u + 0u] +
                                         R0[3] * ref[i * 4u + 1u] +
                                         R0[6] * ref[i * 4u + 2u]) *
                                 sc;
            mob_s[i * 4u + 1u] = (float)(R0[1] * ref[i * 4u + 0u] +
                                         R0[4] * ref[i * 4u + 1u] +
                                         R0[7] * ref[i * 4u + 2u]) *
                                 sc;
            mob_s[i * 4u + 2u] = (float)(R0[2] * ref[i * 4u + 0u] +
                                         R0[5] * ref[i * 4u + 1u] +
                                         R0[8] * ref[i * 4u + 2u]) *
                                 sc;
            mob_s[i * 4u + 3u] = 0.0f;
        }
        CHECK(bm_cpu_mol_kabsch_rmsd_f32(mob_s, ref_s, NULL, rot, tr, rmsd,
                                         NULL, &kp, NULL) == BM_OK);
        CHECK(isfinite(rmsd[0]) && rmsd[0] < 1e-4f * sc * 30.0f);
        CHECK(fabs(det3_f32(rot) - 1.0) < 1e-5);
        double frob = 0.0;
        for (int k = 0; k < 9; k++) {
            double d = (double)rot[k] - R0[k];
            frob += d * d;
        }
        CHECK(sqrt(frob) < 1e-5);
    }

    free(ref); free(mob); free(aln); free(w); free(mob1); free(ref_s); free(mob_s);
}

static void test_cpu_contact_map(void)
{
    const uint32_t B = 8u, N = 64u, nbins = 32u;
    const float L = 20.0f;
    float *coords = (float *)malloc((size_t)B * N * 4u * sizeof(float));
    float *mask = (float *)calloc((size_t)N * N, sizeof(float));
    float *dist = (float *)malloc((size_t)B * N * N * sizeof(float));
    float *cont = (float *)malloc((size_t)B * N * N * sizeof(float));
    float *q = (float *)malloc(B * sizeof(float));
    uint32_t rdf_c[32];
    float rdf_g[32];
    uint64_t rng = 0x16205ull;

    for (uint32_t i = 0u; i < B * N; i++) {
        coords[i * 4u + 0u] = (float)(u01(&rng) * L);
        coords[i * 4u + 1u] = (float)(u01(&rng) * L);
        coords[i * 4u + 2u] = (float)(u01(&rng) * L);
        coords[i * 4u + 3u] = 0.0f;
    }
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = i + 1u; j < N; j++) {
            if ((i + j) % 5u == 0u) {
                mask[i * N + j] = 1.0f;
                mask[j * N + i] = 1.0f;
            }
        }
    }

    bm_mol_contact_params cp = {B, N, 6.0f, 3.0f, 18.0f, nbins, L, L, L, 0u, 0u};
    CHECK(bm_cpu_mol_contact_map_f32(coords, mask, dist, cont, q, rdf_c, rdf_g,
                                     &cp, NULL) == BM_OK);

    // Exact symmetry, zero diagonal, and exact total pair conservation!
    uint64_t hsum = 0ull;
    for (uint32_t k = 0u; k < nbins; k++) hsum += rdf_c[k];
    // Max minimum-image distance in L=20 cube is sqrt(3)*10 = 17.32 < r_max = 18.0!
    CHECK(hsum == (uint64_t)B * ((uint64_t)N * (N - 1u) / 2ull));

    for (uint32_t b = 0u; b < B; b++) {
        const float *db = dist + (size_t)b * N * N;
        const float *cb = cont + (size_t)b * N * N;
        for (uint32_t i = 0u; i < N; i++) {
            CHECK(db[i * N + i] == 0.0f && cb[i * N + i] == 0.0f);
            for (uint32_t j = i + 1u; j < N; j++) {
                CHECK(db[i * N + j] == db[j * N + i]);
                CHECK(cb[i * N + j] == cb[j * N + i]);
            }
        }
    }

    // Pure-double reference parity on frame 0
    double *d_ref = (double *)calloc((size_t)N * N, sizeof(double));
    double *c_ref = (double *)calloc((size_t)N * N, sizeof(double));
    for (uint32_t i = 0u; i < N; i++) {
        for (uint32_t j = i + 1u; j < N; j++) {
            double dx = (double)coords[i * 4u + 0u] - (double)coords[j * 4u + 0u];
            double dy = (double)coords[i * 4u + 1u] - (double)coords[j * 4u + 1u];
            double dz = (double)coords[i * 4u + 2u] - (double)coords[j * 4u + 2u];
            dx -= L * rint(dx / L);
            dy -= L * rint(dy / L);
            dz -= L * rint(dz / L);
            double d = sqrt(dx * dx + dy * dy + dz * dz);
            double cv = 1.0 / (1.0 + exp(-3.0 * (6.0 - d)));
            d_ref[i * N + j] = d_ref[j * N + i] = d;
            c_ref[i * N + j] = c_ref[j * N + i] = cv;
        }
    }
    CHECK(rel_l2_f32_d64(dist, d_ref, (size_t)N * N) < 1e-6);
    CHECK(rel_l2_f32_d64(cont, c_ref, (size_t)N * N) < 1e-6);

    free(coords); free(mask); free(dist); free(cont);
    free(q); free(d_ref); free(c_ref);
}

static void *cpu_tsan_thread(void *arg)
{
    uint64_t seed = (uint64_t)(uintptr_t)arg + 0x16299ull;
    const uint32_t N = 32u;
    float pr[32u * 4u], q[32u], ar[32u], br[32u], frc[32u * 4u];
    for (uint32_t i = 0u; i < N; i++) {
        pr[i * 4u + 0u] = (float)((u01(&seed) - 0.5) * 10.0);
        pr[i * 4u + 1u] = (float)((u01(&seed) - 0.5) * 10.0);
        pr[i * 4u + 2u] = (float)((u01(&seed) - 0.5) * 10.0);
        pr[i * 4u + 3u] = (float)(1.3 + 0.5 * u01(&seed));
        q[i] = (float)(u01(&seed) - 0.5);
    }
    bm_mol_sasa_params sp = {N, 64u, 1.4f, 2u, 0u};
    bm_mol_gbsa_params gp = bm_mol_gbsa_params_default(N);
    gp.threads = 2u;
    for (int it = 0; it < 3; it++) {
        CHECK(bm_cpu_mol_sasa_f32(pr, NULL, ar, NULL, NULL, NULL, &sp, NULL) ==
              BM_OK);
        CHECK(bm_cpu_mol_gbsa_f32(pr, q, NULL, br, frc, NULL, &gp, NULL) ==
              BM_OK);
    }
    return NULL;
}

static void test_cpu_concurrency_tls(void)
{
    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_thread,
                             (void *)(uintptr_t)i) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU & Whole-Machine HETERO Tests (`test_mol hw`)
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_shared(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> alloc_private(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                            options:MTLResourceStorageModePrivate];
}

static id<MTLBuffer> alloc_canary(id<MTLDevice> dev, size_t off, size_t bytes)
{
    id<MTLBuffer> b = [dev newBufferWithLength:(off + bytes + 64u)
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, off + bytes + 64u);
    return b;
}

static void check_canary(id<MTLBuffer> b, size_t off, size_t bytes)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) CHECK(p[i] == 0xA5u);
    for (size_t i = 0u; i < 64u; i++) CHECK(p[off + bytes + i] == 0xA5u);
}

static inline bm_mol_buf mbuf(id<MTLBuffer> b, size_t off)
{
    return (bm_mol_buf){(__bridge void *)b, off};
}

static void test_hw_parity_all_ops(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mol *ctx[4] = {NULL, NULL, NULL, NULL};
    bm_mol_mode modes[4] = {BM_MOL_CPU, BM_MOL_GPU, BM_MOL_AUTO, BM_MOL_HETERO};
    char msg[256] = "";
    for (int m = 0; m < 4; m++) {
        CHECK(bm_gpu_mol_create((__bridge void *)dev, (__bridge void *)q,
                                modes[m], &ctx[m], msg, sizeof msg) == BM_OK);
    }

    uint64_t rng = 0x16210ull;

    // --- 1. SASA: CPU == GPU == AUTO == HETERO ---
    {
        const uint32_t N = 256u, M = 128u;
        id<MTLBuffer> b_pr = alloc_shared(dev, N * 16u);
        id<MTLBuffer> b_gm = alloc_shared(dev, N * 4u);
        float *pr = (float *)b_pr.contents;
        float *gm = (float *)b_gm.contents;
        for (uint32_t i = 0u; i < N; i++) {
            pr[i * 4u + 0u] = (float)((u01(&rng) - 0.5) * 18.0);
            pr[i * 4u + 1u] = (float)((u01(&rng) - 0.5) * 18.0);
            pr[i * 4u + 2u] = (float)((u01(&rng) - 0.5) * 18.0);
            pr[i * 4u + 3u] = (float)(1.2 + 0.7 * u01(&rng));
            gm[i] = (float)(0.004 + 0.008 * u01(&rng));
        }
        id<MTLBuffer> b_ar[4], b_ex[4];
        double ta[4] = {0}, te[4] = {0};
        bm_mol_sasa_params sp = {N, M, 1.4f, 0u, 0u};
        for (int m = 0; m < 4; m++) {
            b_ar[m] = alloc_shared(dev, N * 4u);
            b_ex[m] = alloc_shared(dev, N * 4u);
            bm_mol_info inf;
            CHECK(bm_gpu_mol_sasa_f32(ctx[m], mbuf(b_pr, 0), mbuf(b_gm, 0),
                                      mbuf(b_ar[m], 0), mbuf(b_ex[m], 0),
                                      &ta[m], &te[m], &sp, &inf) == BM_OK);
        }
        for (int m = 1; m < 4; m++) {
            const uint32_t *e0 = (const uint32_t *)b_ex[0].contents;
            const uint32_t *em = (const uint32_t *)b_ex[m].contents;
            uint32_t diff = 0u;
            for (uint32_t i = 0u; i < N; i++) {
                if (e0[i] != em[i]) diff++;
            }
            CHECK(diff == 0u);
            CHECK(rel_l2_f32((const float *)b_ar[m].contents,
                             (const float *)b_ar[0].contents, N) < 1e-6);
            CHECK(fabs(ta[m] - ta[0]) / ta[0] < 1e-5);
            CHECK(fabs(te[m] - te[0]) / te[0] < 1e-5);
        }
    }

    // --- 2. OBC-II GBSA: CPU == GPU == AUTO == HETERO ---
    {
        const uint32_t N = 160u;
        id<MTLBuffer> b_pr = alloc_shared(dev, N * 16u);
        id<MTLBuffer> b_q = alloc_shared(dev, N * 4u);
        id<MTLBuffer> b_sc = alloc_shared(dev, N * 4u);
        float *pr = (float *)b_pr.contents;
        float *qv = (float *)b_q.contents;
        float *sv = (float *)b_sc.contents;
        for (uint32_t i = 0u; i < N; i++) {
            pr[i * 4u + 0u] = (float)((u01(&rng) - 0.5) * 16.0);
            pr[i * 4u + 1u] = (float)((u01(&rng) - 0.5) * 16.0);
            pr[i * 4u + 2u] = (float)((u01(&rng) - 0.5) * 16.0);
            pr[i * 4u + 3u] = (float)(1.3 + 0.6 * u01(&rng));
            qv[i] = (float)((u01(&rng) - 0.5) * 1.5);
            sv[i] = (float)(0.78 + 0.12 * u01(&rng));
        }
        id<MTLBuffer> b_br[4], b_f[4];
        double en[4] = {0};
        bm_mol_gbsa_params gp = bm_mol_gbsa_params_default(N);
        gp.coulomb_const = 332.0637f;
        for (int m = 0; m < 4; m++) {
            b_br[m] = alloc_shared(dev, N * 4u);
            b_f[m] = alloc_shared(dev, N * 16u);
            bm_mol_info inf;
            CHECK(bm_gpu_mol_gbsa_f32(ctx[m], mbuf(b_pr, 0), mbuf(b_q, 0),
                                      mbuf(b_sc, 0), mbuf(b_br[m], 0),
                                      mbuf(b_f[m], 0), &en[m], &gp,
                                      &inf) == BM_OK);
        }
        for (int m = 1; m < 4; m++) {
            CHECK(rel_l2_f32((const float *)b_br[m].contents,
                             (const float *)b_br[0].contents, N) < 1e-5);
            CHECK(rel_l2_f32((const float *)b_f[m].contents,
                             (const float *)b_f[0].contents, N * 4u) < 1e-5);
            CHECK(fabs(en[m] - en[0]) / fabs(en[0]) < 1e-5);
        }
    }

    // --- 3. 3D NPBE Multigrid: CPU == GPU == AUTO + Overflow-Safe Guard ---
    {
        const uint32_t nx = 24u, ny = 24u, nz = 24u;
        const size_t nv = (size_t)nx * ny * nz;
        id<MTLBuffer> b_e = alloc_shared(dev, nv * 4u);
        id<MTLBuffer> b_k = alloc_shared(dev, nv * 4u);
        id<MTLBuffer> b_r = alloc_shared(dev, nv * 4u);
        id<MTLBuffer> b_pi = alloc_shared(dev, nv * 4u);
        float ion_pr[4] = {0.0f, 0.0f, 0.0f, 2.0f};
        float ion_q[1] = {30.0f};
        float orig = -0.5f * (float)(nx - 1u) * 0.5f;
        CHECK(bm_mol_pb_setup_atoms_f32(
                  ion_pr, ion_q, 1u, nx, ny, nz, 0.5f, orig, orig, orig, 2.0f,
                  80.0f, 0.15f, 0.0f, (float *)b_e.contents,
                  (float *)b_k.contents, (float *)b_r.contents,
                  (float *)b_pi.contents) == BM_OK);
        id<MTLBuffer> b_po[3];
        double rr[3] = {0};
        bm_mol_pb_params pbp = {nx, ny, nz, 0.5f, BM_MOL_PB_NONLINEAR, 12u, 2u,
                                2u, 32u, 0.0f, 0u, 0u};
        for (int m = 0; m < 3; m++) {
            b_po[m] = alloc_shared(dev, nv * 4u);
            bm_mol_info inf;
            CHECK(bm_gpu_mol_pb_solve_f32(ctx[m], mbuf(b_e, 0), mbuf(b_k, 0),
                                          mbuf(b_r, 0), mbuf(b_pi, 0),
                                          mbuf(b_po[m], 0), &rr[m], &pbp,
                                          &inf) == BM_OK);
            CHECK(rr[m] < 1e-5);
        }
        CHECK(rel_l2_f32((const float *)b_po[1].contents,
                         (const float *)b_po[0].contents, nv) < 1e-5);
        CHECK(rel_l2_f32((const float *)b_po[2].contents,
                         (const float *)b_po[0].contents, nv) < 1e-5);

        // Huge |phi_init| = 1000 overflow guard on GPU
        float *pi = (float *)b_pi.contents;
        for (uint32_t z = 1u; z + 1u < nz; z++) {
            for (uint32_t y = 1u; y + 1u < ny; y++) {
                for (uint32_t x = 1u; x + 1u < nx; x++) {
                    pi[((size_t)z * ny + y) * nx + x] =
                        ((x + y + z) & 1u) ? 1000.0f : -1000.0f;
                }
            }
        }
        pbp.n_vcycles = 16u;
        double rr_ovf = 0.0;
        CHECK(bm_gpu_mol_pb_solve_f32(ctx[1], mbuf(b_e, 0), mbuf(b_k, 0),
                                      mbuf(b_r, 0), mbuf(b_pi, 0),
                                      mbuf(b_po[1], 0), &rr_ovf, &pbp,
                                      NULL) == BM_OK);
        const float *po1 = (const float *)b_po[1].contents;
        for (size_t i = 0u; i < nv; i++) CHECK(isfinite(po1[i]));
    }

    // --- 4. 3D FFT Rigid-Body Docking: CPU == GPU == AUTO Exact Top-K ---
    {
        const uint32_t nx = 16u, ny = 16u, nz = 16u, B = 4u, nl = 32u, K = 8u;
        const size_t nv = (size_t)nx * ny * nz;
        id<MTLBuffer> b_rg = alloc_shared(dev, nv * 8u);
        id<MTLBuffer> b_lp = alloc_shared(dev, nl * 16u);
        id<MTLBuffer> b_lv = alloc_shared(dev, nl * 8u);
        id<MTLBuffer> b_rt = alloc_shared(dev, B * 36u);
        float *lp = (float *)b_lp.contents;
        float *lv = (float *)b_lv.contents;
        float *rt = (float *)b_rt.contents;
        for (uint32_t a = 0u; a < nl; a++) {
            lp[a * 4u + 0u] = (float)((int)(sm64(&rng) % 10u) - 5);
            lp[a * 4u + 1u] = (float)((int)(sm64(&rng) % 10u) - 5);
            lp[a * 4u + 2u] = (float)((int)(sm64(&rng) % 10u) - 5);
            lp[a * 4u + 3u] = 1.0f;
            lv[a * 2u + 0u] = (float)(1.0 + u01(&rng));
            lv[a * 2u + 1u] = (float)(u01(&rng) - 0.5);
        }
        CHECK(bm_mol_dock_voxelize_grid_f32(lp, lv, nl, nx, ny, nz, 1.0f, 8.0f,
                                            8.0f, 8.0f,
                                            (float *)b_rg.contents) == BM_OK);
        // Orientation 0 = identity (recovers exact shift (5, 9, 11)), others random SO(3)
        float eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        memcpy(rt, eye, sizeof eye);
        for (uint32_t b = 1u; b < B; b++) {
            double R[9];
            make_rot_from_quat(u01(&rng) - 0.5, u01(&rng) - 0.5,
                               u01(&rng) - 0.5, u01(&rng) - 0.5, R);
            for (int k = 0; k < 9; k++) rt[b * 9u + k] = (float)R[k];
        }
        bm_mol_fft_dock_params dp = {nx, ny, nz, nl, B, K, 1.0f, 13.0f, 17.0f,
                                     19.0f, 0u, 0u};
        id<MTLBuffer> b_tp[3], b_co[3];
        for (int m = 0; m < 3; m++) {
            b_tp[m] = alloc_shared(dev, B * K * 16u);
            b_co[m] = alloc_shared(dev, B * nv * 4u);
            bm_mol_info inf;
            CHECK(bm_gpu_mol_fft_dock_f32(ctx[m], mbuf(b_rg, 0), mbuf(b_lp, 0),
                                          mbuf(b_lv, 0), mbuf(b_rt, 0),
                                          mbuf(b_tp[m], 0), mbuf(b_co[m], 0),
                                          &dp, &inf) == BM_OK);
        }
        const bm_mol_dock_pose *poses0 =
            (const bm_mol_dock_pose *)b_tp[0].contents;
        CHECK(poses0[0].tx == 5u && poses0[0].ty == 9u && poses0[0].tz == 11u);
        for (int m = 1; m < 3; m++) {
            const bm_mol_dock_pose *pm =
                (const bm_mol_dock_pose *)b_tp[m].contents;
            // Exact Top-1 translated-copy peak recovery on b=0, and exact
            // Top-K indices on all asymmetric orientations (b = 1..B-1).
            CHECK(pm[0].tx == 5u && pm[0].ty == 9u && pm[0].tz == 11u);
            for (uint32_t i = 0u; i < B * K; i++) {
                if (i >= K) {
                    CHECK(pm[i].tx == poses0[i].tx &&
                          pm[i].ty == poses0[i].ty &&
                          pm[i].tz == poses0[i].tz);
                }
                CHECK(fabsf(pm[i].score - poses0[i].score) <=
                      1e-4f * (fabsf(poses0[i].score) + 1.0f));
            }
            CHECK(rel_l2_f32((const float *)b_co[m].contents,
                             (const float *)b_co[0].contents, B * nv) < 1e-5);
        }
    }

    // --- 5. Kabsch SO(3) & RMSD: CPU == GPU == AUTO == HETERO + Extreme Scales ---
    {
        const uint32_t B = 64u, N = 128u;
        id<MTLBuffer> b_ref = alloc_shared(dev, N * 16u);
        id<MTLBuffer> b_mob = alloc_shared(dev, B * N * 16u);
        float *rf = (float *)b_ref.contents;
        float *mb = (float *)b_mob.contents;
        for (uint32_t i = 0u; i < N; i++) {
            rf[i * 4u + 0u] = (float)((u01(&rng) - 0.5) * 20.0);
            rf[i * 4u + 1u] = (float)((u01(&rng) - 0.5) * 20.0);
            rf[i * 4u + 2u] = (float)((u01(&rng) - 0.5) * 20.0);
            rf[i * 4u + 3u] = 0.0f;
        }
        for (uint32_t b = 0u; b < B; b++) {
            double R[9];
            make_rot_from_quat(u01(&rng) - 0.5, u01(&rng) - 0.5,
                               u01(&rng) - 0.5, u01(&rng) - 0.5, R);
            double tx = (u01(&rng) - 0.5) * 30.0;
            double ty = (u01(&rng) - 0.5) * 30.0;
            double tz = (u01(&rng) - 0.5) * 30.0;
            for (uint32_t i = 0u; i < N; i++) {
                double rx = rf[i * 4u + 0u] - tx + (b == 0u ? 0.0 : (u01(&rng) - 0.5) * 0.5);
                double ry = rf[i * 4u + 1u] - ty + (b == 0u ? 0.0 : (u01(&rng) - 0.5) * 0.5);
                double rz = rf[i * 4u + 2u] - tz + (b == 0u ? 0.0 : (u01(&rng) - 0.5) * 0.5);
                if (b == 1u) rz = -rz; // mirror frame 1
                mb[((size_t)b * N + i) * 4u + 0u] =
                    (float)(R[0] * rx + R[3] * ry + R[6] * rz);
                mb[((size_t)b * N + i) * 4u + 1u] =
                    (float)(R[1] * rx + R[4] * ry + R[7] * rz);
                mb[((size_t)b * N + i) * 4u + 2u] =
                    (float)(R[2] * rx + R[5] * ry + R[8] * rz);
                mb[((size_t)b * N + i) * 4u + 3u] = 0.0f;
            }
        }
        bm_mol_kabsch_params kp = {B, N, 0u, 0u};
        id<MTLBuffer> b_rot[4], b_tr[4], b_rm[4], b_al[4];
        for (int m = 0; m < 4; m++) {
            b_rot[m] = alloc_shared(dev, B * 36u);
            b_tr[m] = alloc_shared(dev, B * 16u);
            b_rm[m] = alloc_shared(dev, B * 4u);
            b_al[m] = alloc_shared(dev, B * N * 16u);
            bm_mol_info inf;
            CHECK(bm_gpu_mol_kabsch_rmsd_f32(
                      ctx[m], mbuf(b_mob, 0), mbuf(b_ref, 0), mbuf(nil, 0),
                      mbuf(b_rot[m], 0), mbuf(b_tr[m], 0), mbuf(b_rm[m], 0),
                      mbuf(b_al[m], 0), &kp, &inf) == BM_OK);
            const float *rm = (const float *)b_rm[m].contents;
            const float *ro = (const float *)b_rot[m].contents;
            CHECK(rm[0] < 1e-5f);
            CHECK(fabs(det3_f32(&ro[9u]) - 1.0) < 1e-5); // mirror rejected!
        }
        for (int m = 1; m < 4; m++) {
            CHECK(rel_l2_f32((const float *)b_rm[m].contents,
                             (const float *)b_rm[0].contents, B) < 1e-5);
            CHECK(rel_l2_f32((const float *)b_rot[m].contents,
                             (const float *)b_rot[0].contents, B * 9u) < 1e-5);
            CHECK(rel_l2_f32((const float *)b_al[m].contents,
                             (const float *)b_al[0].contents, B * N * 4u) < 1e-5);
        }

        // Extreme 1e-18f and 1e18f scales across CPU, GPU, AUTO, HETERO!
        float ex_sc[2] = {1e-18f, 1e18f};
        id<MTLBuffer> b_refs = alloc_shared(dev, N * 16u);
        id<MTLBuffer> b_mobs = alloc_shared(dev, B * N * 16u);
        for (int si = 0; si < 2; si++) {
            float sc = ex_sc[si];
            float *rs = (float *)b_refs.contents;
            float *ms = (float *)b_mobs.contents;
            for (uint32_t i = 0u; i < N * 4u; i++) rs[i] = rf[i] * sc;
            for (uint32_t i = 0u; i < B * N * 4u; i++) ms[i] = mb[i] * sc;
            for (int m = 0; m < 4; m++) {
                CHECK(bm_gpu_mol_kabsch_rmsd_f32(
                          ctx[m], mbuf(b_mobs, 0), mbuf(b_refs, 0),
                          mbuf(nil, 0), mbuf(b_rot[m], 0), mbuf(b_tr[m], 0),
                          mbuf(b_rm[m], 0), mbuf(nil, 0), &kp, NULL) == BM_OK);
                const float *rm = (const float *)b_rm[m].contents;
                for (uint32_t b = 0u; b < B; b++) CHECK(isfinite(rm[b]));
            }
            for (int m = 1; m < 4; m++) {
                CHECK(rel_l2_f32((const float *)b_rm[m].contents,
                                 (const float *)b_rm[0].contents, B) < 1e-4);
            }
        }
    }

    // --- 6. Contact Maps & RDF: CPU == GPU == AUTO == HETERO ---
    {
        const uint32_t B = 64u, N = 64u, nbins = 32u;
        const float L = 20.0f;
        id<MTLBuffer> b_cr = alloc_shared(dev, B * N * 16u);
        id<MTLBuffer> b_nm = alloc_shared(dev, N * N * 4u);
        float *cr = (float *)b_cr.contents;
        float *nm = (float *)b_nm.contents;
        memset(nm, 0, N * N * 4u);
        for (uint32_t i = 0u; i < B * N; i++) {
            cr[i * 4u + 0u] = (float)(u01(&rng) * L);
            cr[i * 4u + 1u] = (float)(u01(&rng) * L);
            cr[i * 4u + 2u] = (float)(u01(&rng) * L);
            cr[i * 4u + 3u] = 0.0f;
        }
        for (uint32_t i = 0u; i < N; i++) {
            for (uint32_t j = i + 1u; j < N; j++) {
                if ((i + j) % 7u == 0u) nm[i * N + j] = nm[j * N + i] = 1.0f;
            }
        }
        bm_mol_contact_params cp = {B, N, 6.5f, 4.0f, 18.0f, nbins, L, L, L,
                                    0u, 0u};
        id<MTLBuffer> b_d[4], b_c[4], b_q[4], b_rc[4], b_rg[4];
        for (int m = 0; m < 4; m++) {
            b_d[m] = alloc_shared(dev, B * N * N * 4u);
            b_c[m] = alloc_shared(dev, B * N * N * 4u);
            b_q[m] = alloc_shared(dev, B * 4u);
            b_rc[m] = alloc_shared(dev, nbins * 4u);
            b_rg[m] = alloc_shared(dev, nbins * 4u);
            bm_mol_info inf;
            CHECK(bm_gpu_mol_contact_map_f32(
                      ctx[m], mbuf(b_cr, 0), mbuf(b_nm, 0), mbuf(b_d[m], 0),
                      mbuf(b_c[m], 0), mbuf(b_q[m], 0), mbuf(b_rc[m], 0),
                      mbuf(b_rg[m], 0), &cp, &inf) == BM_OK);
            uint64_t hsum = 0ull;
            const uint32_t *hc = (const uint32_t *)b_rc[m].contents;
            for (uint32_t k = 0u; k < nbins; k++) hsum += hc[k];
            CHECK(hsum == (uint64_t)B * ((uint64_t)N * (N - 1u) / 2ull));
        }
        for (int m = 1; m < 4; m++) {
            CHECK(rel_l2_f32((const float *)b_d[m].contents,
                             (const float *)b_d[0].contents, B * N * N) < 1e-5);
            CHECK(rel_l2_f32((const float *)b_c[m].contents,
                             (const float *)b_c[0].contents, B * N * N) < 1e-5);
            CHECK(rel_l2_f32((const float *)b_q[m].contents,
                             (const float *)b_q[0].contents, B) < 1e-5);
            CHECK(rel_l2_f32((const float *)b_rg[m].contents,
                             (const float *)b_rg[0].contents, nbins) < 1e-5);
        }
    }

    for (int m = 0; m < 4; m++) bm_gpu_mol_free(ctx[m]);
}

// Strict MTLStorageModePrivate matrix: CPU & HETERO reject with BM_ERR_ARG;
// GPU & AUTO accept cleanly even for tiny 1-atom / 2-atom inputs!
static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mol *ctx[4] = {NULL, NULL, NULL, NULL};
    bm_mol_mode modes[4] = {BM_MOL_CPU, BM_MOL_HETERO, BM_MOL_GPU, BM_MOL_AUTO};
    for (int m = 0; m < 4; m++) {
        CHECK(bm_gpu_mol_create((__bridge void *)dev, (__bridge void *)q,
                                modes[m], &ctx[m], NULL, 0u) == BM_OK);
    }

    // Populate small valid shared inputs and blit them to private buffers
    const uint32_t N = 4u, nv = 64u, dnv = 512u;
    id<MTLBuffer> s_pr = alloc_shared(dev, N * 16u);
    id<MTLBuffer> s_f1 = alloc_shared(dev, N * 4u);
    id<MTLBuffer> s_eps = alloc_shared(dev, nv * 4u);
    id<MTLBuffer> s_k2 = alloc_shared(dev, nv * 4u);
    id<MTLBuffer> s_rho = alloc_shared(dev, nv * 4u);
    id<MTLBuffer> s_rg = alloc_shared(dev, dnv * 8u);
    id<MTLBuffer> s_lv = alloc_shared(dev, N * 8u);
    id<MTLBuffer> s_rt = alloc_shared(dev, 36u);
    for (uint32_t i = 0u; i < N; i++) {
        float *p = (float *)s_pr.contents;
        p[i * 4u + 0u] = (float)i * 2.5f;
        p[i * 4u + 1u] = (float)(i & 1u) * 1.7f;
        p[i * 4u + 2u] = (float)(i >> 1) * 1.3f;
        p[i * 4u + 3u] = 1.5f;
        ((float *)s_f1.contents)[i] = (i & 1u) ? 0.5f : -0.5f;
        ((float *)s_lv.contents)[i * 2u] = 1.0f;
        ((float *)s_lv.contents)[i * 2u + 1u] = 0.0f;
    }
    for (uint32_t i = 0u; i < nv; i++) {
        ((float *)s_eps.contents)[i] = 4.0f;
        ((float *)s_k2.contents)[i] = 0.1f;
        ((float *)s_rho.contents)[i] = (i == 21u) ? 1.0f : 0.0f;
    }
    memset(s_rg.contents, 0, dnv * 8u);
    ((float *)s_rg.contents)[0] = 1.0f;
    float eye[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
    memcpy(s_rt.contents, eye, sizeof eye);

    id<MTLBuffer> p_pr = alloc_private(dev, N * 16u);
    id<MTLBuffer> p_f1 = alloc_private(dev, N * 4u);
    id<MTLBuffer> p_out = alloc_private(dev, 65536u);
    id<MTLBuffer> p_out2 = alloc_private(dev, 65536u);
    id<MTLBuffer> p_out3 = alloc_private(dev, 65536u);
    id<MTLBuffer> p_eps = alloc_private(dev, nv * 4u);
    id<MTLBuffer> p_k2 = alloc_private(dev, nv * 4u);
    id<MTLBuffer> p_rho = alloc_private(dev, nv * 4u);
    id<MTLBuffer> p_rg = alloc_private(dev, dnv * 8u);
    id<MTLBuffer> p_lv = alloc_private(dev, N * 8u);
    id<MTLBuffer> p_rt = alloc_private(dev, 36u);

    id<MTLCommandBuffer> bcb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [bcb blitCommandEncoder];
    [bl copyFromBuffer:s_pr sourceOffset:0 toBuffer:p_pr destinationOffset:0 size:N * 16u];
    [bl copyFromBuffer:s_f1 sourceOffset:0 toBuffer:p_f1 destinationOffset:0 size:N * 4u];
    [bl copyFromBuffer:s_eps sourceOffset:0 toBuffer:p_eps destinationOffset:0 size:nv * 4u];
    [bl copyFromBuffer:s_k2 sourceOffset:0 toBuffer:p_k2 destinationOffset:0 size:nv * 4u];
    [bl copyFromBuffer:s_rho sourceOffset:0 toBuffer:p_rho destinationOffset:0 size:nv * 4u];
    [bl copyFromBuffer:s_rg sourceOffset:0 toBuffer:p_rg destinationOffset:0 size:dnv * 8u];
    [bl copyFromBuffer:s_lv sourceOffset:0 toBuffer:p_lv destinationOffset:0 size:N * 8u];
    [bl copyFromBuffer:s_rt sourceOffset:0 toBuffer:p_rt destinationOffset:0 size:36u];
    [bl endEncoding];
    [bcb commit];
    [bcb waitUntilCompleted];

    bm_mol_sasa_params sp = {N, 64u, 1.4f, 0u, 0u};
    bm_mol_gbsa_params gp = bm_mol_gbsa_params_default(N);
    bm_mol_pb_params pbp = {4u, 4u, 4u, 0.5f, BM_MOL_PB_NONLINEAR, 2u, 2u, 2u,
                            8u, 0.0f, 0u, 0u};
    bm_mol_fft_dock_params dp = {8u, 8u, 8u, N, 1u, 4u, 1.0f, 4.0f, 4.0f, 4.0f,
                                 0u, 0u};
    bm_mol_kabsch_params kp = {1u, N, 0u, 0u};
    bm_mol_contact_params cp = {1u, N, 6.0f, 2.0f, 12.0f, 8u, 0.0f, 0.0f, 0.0f,
                                0u, 0u};

    for (int m = 0; m < 4; m++) {
        bm_status want = (m < 2) ? BM_ERR_ARG : BM_OK;
        CHECK(bm_gpu_mol_sasa_f32(ctx[m], mbuf(p_pr, 0), mbuf(nil, 0),
                                  mbuf(p_out, 0), mbuf(nil, 0), NULL, NULL,
                                  &sp, NULL) == want);
        CHECK(bm_gpu_mol_gbsa_f32(ctx[m], mbuf(p_pr, 0), mbuf(p_f1, 0),
                                  mbuf(nil, 0), mbuf(p_out, 0), mbuf(p_out2, 0),
                                  NULL, &gp, NULL) == want);
        CHECK(bm_gpu_mol_pb_solve_f32(ctx[m], mbuf(p_eps, 0), mbuf(p_k2, 0),
                                      mbuf(p_rho, 0), mbuf(nil, 0),
                                      mbuf(p_out, 0), NULL, &pbp, NULL) == want);
        CHECK(bm_gpu_mol_fft_dock_f32(ctx[m], mbuf(p_rg, 0), mbuf(p_pr, 0),
                                      mbuf(p_lv, 0), mbuf(p_rt, 0),
                                      mbuf(p_out, 0), mbuf(nil, 0), &dp,
                                      NULL) == want);
        CHECK(bm_gpu_mol_kabsch_rmsd_f32(
                  ctx[m], mbuf(p_pr, 0), mbuf(p_pr, 0), mbuf(nil, 0),
                  mbuf(p_out, 0), mbuf(p_out2, 0), mbuf(p_out3, 0),
                  mbuf(nil, 0), &kp, NULL) == want);
        CHECK(bm_gpu_mol_contact_map_f32(
                  ctx[m], mbuf(p_pr, 0), mbuf(nil, 0), mbuf(p_out, 0),
                  mbuf(p_out2, 0), mbuf(p_out3, 0), mbuf(nil, 0), mbuf(nil, 0),
                  &cp, NULL) == want);
    }
    for (int m = 0; m < 4; m++) bm_gpu_mol_free(ctx[m]);
}

// Single-CB chaining of ALL 6 _encode APIs at off4 = 4u between 0xA5 canaries,
// error atomicity, and 10 concurrent in-flight CBs!
static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_mol *ctx = NULL;
    CHECK(bm_gpu_mol_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MOL_GPU, &ctx, NULL, 0u) == BM_OK);
    const size_t off4 = 4u;
    const uint32_t N = 16u;

    // 1. SASA buffers at off4 = 4u
    id<MTLBuffer> s_pr = alloc_canary(dev, off4, N * 16u);
    id<MTLBuffer> s_gm = alloc_canary(dev, off4, N * 4u);
    id<MTLBuffer> s_ar = alloc_canary(dev, off4, N * 4u);
    id<MTLBuffer> s_ex = alloc_canary(dev, off4, N * 4u);
    id<MTLBuffer> s_sum = alloc_canary(dev, off4, 32u);
    uint64_t rng = 0x16255ull;
    float *pr = (float *)((uint8_t *)s_pr.contents + off4);
    float *gm = (float *)((uint8_t *)s_gm.contents + off4);
    for (uint32_t i = 0u; i < N; i++) {
        pr[i * 4u + 0u] = (float)((u01(&rng) - 0.5) * 8.0);
        pr[i * 4u + 1u] = (float)((u01(&rng) - 0.5) * 8.0);
        pr[i * 4u + 2u] = (float)((u01(&rng) - 0.5) * 8.0);
        pr[i * 4u + 3u] = (float)(1.3 + 0.5 * u01(&rng));
        gm[i] = 0.005f;
    }

    // 2. GBSA buffers at off4 = 4u
    id<MTLBuffer> g_q = alloc_canary(dev, off4, N * 4u);
    id<MTLBuffer> g_br = alloc_canary(dev, off4, N * 4u);
    id<MTLBuffer> g_f = alloc_canary(dev, off4, N * 16u);
    id<MTLBuffer> g_sum = alloc_canary(dev, off4, 32u);
    float *qv = (float *)((uint8_t *)g_q.contents + off4);
    for (uint32_t i = 0u; i < N; i++) qv[i] = (i & 1u) ? 0.5f : -0.5f;

    // 3. PB buffers at off4 = 4u (8^3)
    const size_t pb_nv = 512u;
    id<MTLBuffer> p_e = alloc_canary(dev, off4, pb_nv * 4u);
    id<MTLBuffer> p_k = alloc_canary(dev, off4, pb_nv * 4u);
    id<MTLBuffer> p_r = alloc_canary(dev, off4, pb_nv * 4u);
    id<MTLBuffer> p_pi = alloc_canary(dev, off4, pb_nv * 4u);
    id<MTLBuffer> p_po = alloc_canary(dev, off4, pb_nv * 4u);
    id<MTLBuffer> p_sum = alloc_canary(dev, off4, 32u);
    float *pe = (float *)((uint8_t *)p_e.contents + off4);
    float *pk = (float *)((uint8_t *)p_k.contents + off4);
    float *prh = (float *)((uint8_t *)p_r.contents + off4);
    float *ppi = (float *)((uint8_t *)p_pi.contents + off4);
    for (size_t i = 0u; i < pb_nv; i++) {
        pe[i] = 4.0f; pk[i] = 0.2f; prh[i] = (i == 292u) ? 5.0f : 0.0f;
        ppi[i] = 0.0f;
    }

    // 4. FFT Dock buffers at off4 = 4u (8^3, B=2, K=4)
    id<MTLBuffer> d_rg = alloc_canary(dev, off4, 512u * 8u);
    id<MTLBuffer> d_lv = alloc_canary(dev, off4, N * 8u);
    id<MTLBuffer> d_rt = alloc_canary(dev, off4, 2u * 36u);
    id<MTLBuffer> d_tp = alloc_canary(dev, off4, 2u * 4u * 16u);
    id<MTLBuffer> d_co = alloc_canary(dev, off4, 2u * 512u * 4u);
    id<MTLBuffer> d_sum = alloc_canary(dev, off4, 32u);
    memset((uint8_t *)d_rg.contents + off4, 0, 512u * 8u);
    ((float *)((uint8_t *)d_rg.contents + off4))[0] = 2.0f;
    float *dlv = (float *)((uint8_t *)d_lv.contents + off4);
    for (uint32_t i = 0u; i < N; i++) { dlv[i * 2u] = 1.0f; dlv[i * 2u + 1u] = 0.25f; }
    float rots2[18] = {1,0,0, 0,1,0, 0,0,1,  0,-1,0, 1,0,0, 0,0,1};
    memcpy((uint8_t *)d_rt.contents + off4, rots2, sizeof rots2);

    // 5. Kabsch buffers at off4 = 4u (B=2, N=16)
    id<MTLBuffer> k_mob = alloc_canary(dev, off4, 2u * N * 16u);
    id<MTLBuffer> k_rot = alloc_canary(dev, off4, 2u * 36u);
    id<MTLBuffer> k_tr = alloc_canary(dev, off4, 2u * 16u);
    id<MTLBuffer> k_rm = alloc_canary(dev, off4, 2u * 4u);
    id<MTLBuffer> k_al = alloc_canary(dev, off4, 2u * N * 16u);
    id<MTLBuffer> k_sum = alloc_canary(dev, off4, 32u);
    memcpy((uint8_t *)k_mob.contents + off4, pr, N * 16u);
    memcpy((uint8_t *)k_mob.contents + off4 + N * 16u, pr, N * 16u);

    // 6. Contact map buffers at off4 = 4u (B=2, N=16, bins=8)
    id<MTLBuffer> c_d = alloc_canary(dev, off4, 2u * N * N * 4u);
    id<MTLBuffer> c_c = alloc_canary(dev, off4, 2u * N * N * 4u);
    id<MTLBuffer> c_q = alloc_canary(dev, off4, 2u * 4u);
    id<MTLBuffer> c_rc = alloc_canary(dev, off4, 8u * 4u);
    id<MTLBuffer> c_rg = alloc_canary(dev, off4, 8u * 4u);
    id<MTLBuffer> c_sum = alloc_canary(dev, off4, 32u);

    bm_mol_sasa_params sp = {N, 64u, 1.4f, 0u, 0u};
    bm_mol_gbsa_params gp = bm_mol_gbsa_params_default(N);
    bm_mol_pb_params pbp = {8u, 8u, 8u, 0.5f, BM_MOL_PB_NONLINEAR, 6u, 2u, 2u,
                            16u, 0.0f, 0u, 0u};
    bm_mol_fft_dock_params dp = {8u, 8u, 8u, N, 2u, 4u, 1.0f, 4.0f, 4.0f, 4.0f,
                                 0u, 0u};
    bm_mol_kabsch_params kp = {2u, N, 0u, 0u};
    bm_mol_contact_params cp = {2u, N, 6.0f, 3.0f, 16.0f, 8u, 0.0f, 0.0f, 0.0f,
                                0u, 0u};

    // Pre-encoder error atomicity: invalid overlap leaves cb 100% untouched!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_mol_sasa_f32_encode(ctx, (__bridge void *)cb, mbuf(s_pr, off4),
                                     mbuf(s_gm, off4), mbuf(s_pr, off4),
                                     mbuf(s_ex, off4), mbuf(s_sum, off4),
                                     &sp) == BM_ERR_ARG);
    // Now chain ALL SIX valid _encode calls into the SAME single command buffer!
    CHECK(bm_gpu_mol_sasa_f32_encode(ctx, (__bridge void *)cb, mbuf(s_pr, off4),
                                     mbuf(s_gm, off4), mbuf(s_ar, off4),
                                     mbuf(s_ex, off4), mbuf(s_sum, off4),
                                     &sp) == BM_OK);
    CHECK(bm_gpu_mol_gbsa_f32_encode(ctx, (__bridge void *)cb, mbuf(s_pr, off4),
                                     mbuf(g_q, off4), mbuf(nil, 0),
                                     mbuf(g_br, off4), mbuf(g_f, off4),
                                     mbuf(g_sum, off4), &gp) == BM_OK);
    CHECK(bm_gpu_mol_pb_solve_f32_encode(
              ctx, (__bridge void *)cb, mbuf(p_e, off4), mbuf(p_k, off4),
              mbuf(p_r, off4), mbuf(p_pi, off4), mbuf(p_po, off4),
              mbuf(p_sum, off4), &pbp) == BM_OK);
    CHECK(bm_gpu_mol_fft_dock_f32_encode(
              ctx, (__bridge void *)cb, mbuf(d_rg, off4), mbuf(s_pr, off4),
              mbuf(d_lv, off4), mbuf(d_rt, off4), mbuf(d_tp, off4),
              mbuf(d_co, off4), mbuf(d_sum, off4), &dp) == BM_OK);
    CHECK(bm_gpu_mol_kabsch_rmsd_f32_encode(
              ctx, (__bridge void *)cb, mbuf(k_mob, off4), mbuf(s_pr, off4),
              mbuf(nil, 0), mbuf(k_rot, off4), mbuf(k_tr, off4),
              mbuf(k_rm, off4), mbuf(k_al, off4), mbuf(k_sum, off4),
              &kp) == BM_OK);
    CHECK(bm_gpu_mol_contact_map_f32_encode(
              ctx, (__bridge void *)cb, mbuf(k_mob, off4), mbuf(nil, 0),
              mbuf(c_d, off4), mbuf(c_c, off4), mbuf(c_q, off4),
              mbuf(c_rc, off4), mbuf(c_rg, off4), mbuf(c_sum, off4),
              &cp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check EVERY single 0xA5 guard canary!
    check_canary(s_ar, off4, N * 4u);
    check_canary(s_ex, off4, N * 4u);
    check_canary(s_sum, off4, 32u);
    check_canary(g_br, off4, N * 4u);
    check_canary(g_f, off4, N * 16u);
    check_canary(g_sum, off4, 32u);
    check_canary(p_po, off4, pb_nv * 4u);
    check_canary(p_sum, off4, 32u);
    check_canary(d_tp, off4, 2u * 4u * 16u);
    check_canary(d_co, off4, 2u * 512u * 4u);
    check_canary(d_sum, off4, 32u);
    check_canary(k_rot, off4, 2u * 36u);
    check_canary(k_tr, off4, 2u * 16u);
    check_canary(k_rm, off4, 2u * 4u);
    check_canary(k_al, off4, 2u * N * 16u);
    check_canary(k_sum, off4, 32u);
    check_canary(c_d, off4, 2u * N * N * 4u);
    check_canary(c_c, off4, 2u * N * N * 4u);
    check_canary(c_q, off4, 2u * 4u);
    check_canary(c_rc, off4, 8u * 4u);
    check_canary(c_rg, off4, 8u * 4u);
    check_canary(c_sum, off4, 32u);

    // Verify all 6 summary status words == 0.0f / 0u
    id<MTLBuffer> sums[6] = {s_sum, g_sum, p_sum, d_sum, k_sum, c_sum};
    for (int i = 0; i < 6; i++) {
        const uint32_t *w = (const uint32_t *)((uint8_t *)sums[i].contents + off4);
        CHECK(w[3] == 0u && w[5] == 0u);
    }

    // Launch 10 concurrent in-flight CBs to exercise per-slot MTLSharedEvent pool
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> ars[10];
    for (int i = 0; i < 10; i++) {
        ars[i] = alloc_shared(dev, N * 4u);
        cbs[i] = [q commandBuffer];
        CHECK(bm_gpu_mol_sasa_f32_encode(ctx, (__bridge void *)cbs[i],
                                         mbuf(s_pr, off4), mbuf(s_gm, off4),
                                         mbuf(ars[i], 0), mbuf(nil, 0),
                                         mbuf(nil, 0), &sp) == BM_OK);
        [cbs[i] commit];
    }
    for (int i = 0; i < 10; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
        CHECK(rel_l2_f32((const float *)ars[i].contents,
                         (const float *)((uint8_t *)s_ar.contents + off4),
                         N) < 1e-6);
    }
    bm_gpu_mol_free(ctx);
}

// Extreme HETERO splits (0.01, 0.50, 0.99, tiny unaligned fallback) +
// true 66-call steady info == NULL recalibration!
static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    bm_gpu_mol *ctx = NULL;
    CHECK(bm_gpu_mol_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MOL_HETERO, &ctx, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_mol_set_split(ctx, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_mol_set_split(ctx, 1.0f) == BM_ERR_RANGE);
    CHECK(bm_gpu_mol_set_split(ctx, NAN) == BM_ERR_NONFINITE);

    const uint32_t N = 256u;
    id<MTLBuffer> b_pr = alloc_shared(dev, N * 16u);
    id<MTLBuffer> b_ar = alloc_shared(dev, N * 4u);
    id<MTLBuffer> b_ar_ref = alloc_shared(dev, N * 4u);
    uint64_t rng = 0x16277ull;
    float *pr = (float *)b_pr.contents;
    for (uint32_t i = 0u; i < N; i++) {
        pr[i * 4u + 0u] = (float)((u01(&rng) - 0.5) * 16.0);
        pr[i * 4u + 1u] = (float)((u01(&rng) - 0.5) * 16.0);
        pr[i * 4u + 2u] = (float)((u01(&rng) - 0.5) * 16.0);
        pr[i * 4u + 3u] = (float)(1.2 + 0.6 * u01(&rng));
    }
    bm_mol_sasa_params sp = {N, 64u, 1.4f, 0u, 0u};
    CHECK(bm_cpu_mol_sasa_f32(pr, NULL, (float *)b_ar_ref.contents, NULL, NULL,
                              NULL, &sp, NULL) == BM_OK);

    // Extreme explicit splits
    float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int s = 0; s < 3; s++) {
        CHECK(bm_gpu_mol_set_split(ctx, splits[s]) == BM_OK);
        bm_mol_info inf;
        CHECK(bm_gpu_mol_sasa_f32(ctx, mbuf(b_pr, 0), mbuf(nil, 0),
                                  mbuf(b_ar, 0), mbuf(nil, 0), NULL, NULL, &sp,
                                  &inf) == BM_OK);
        CHECK((inf.gpu_items & 31u) == 0u); // 128B cache-line aligned!
        CHECK(rel_l2_f32((const float *)b_ar.contents,
                         (const float *)b_ar_ref.contents, N) < 1e-6);
    }

    // Tiny N = 13 (< 32, no 128B aligned split exists -> falls back cleanly!)
    bm_mol_sasa_params sp_tiny = {13u, 64u, 1.4f, 0u, 0u};
    CHECK(bm_gpu_mol_set_split(ctx, 0.50f) == BM_OK);
    CHECK(bm_gpu_mol_sasa_f32(ctx, mbuf(b_pr, 0), mbuf(nil, 0), mbuf(b_ar, 0),
                              mbuf(nil, 0), NULL, NULL, &sp_tiny,
                              NULL) == BM_OK);

    // True 66-call steady info == NULL adaptive recalibration loop!
    CHECK(bm_gpu_mol_set_split(ctx, 0.0f) == BM_OK);
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_mol_sasa_f32(ctx, mbuf(b_pr, 0), mbuf(nil, 0),
                                  mbuf(b_ar, 0), mbuf(nil, 0), NULL, NULL, &sp,
                                  NULL) == BM_OK);
    }
    CHECK(rel_l2_f32((const float *)b_ar.contents,
                     (const float *)b_ar_ref.contents, N) < 1e-6);
    bm_gpu_mol_free(ctx);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    bm_gpu_mol *ctx;
    uint32_t tid;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)varg;
        const uint32_t N = 128u;
        id<MTLBuffer> b_pr = alloc_shared(a->dev, N * 16u);
        id<MTLBuffer> b_q = alloc_shared(a->dev, N * 4u);
        id<MTLBuffer> b_ar = alloc_shared(a->dev, N * 4u);
        id<MTLBuffer> b_br = alloc_shared(a->dev, N * 4u);
        id<MTLBuffer> b_f = alloc_shared(a->dev, N * 16u);
        uint64_t rng = 0x162AAull + a->tid * 997ull;
        float *pr = (float *)b_pr.contents;
        float *qv = (float *)b_q.contents;
        for (uint32_t i = 0u; i < N; i++) {
            pr[i * 4u + 0u] = (float)((u01(&rng) - 0.5) * 14.0);
            pr[i * 4u + 1u] = (float)((u01(&rng) - 0.5) * 14.0);
            pr[i * 4u + 2u] = (float)((u01(&rng) - 0.5) * 14.0);
            pr[i * 4u + 3u] = (float)(1.3 + 0.5 * u01(&rng));
            qv[i] = (float)(u01(&rng) - 0.5);
        }
        bm_mol_sasa_params sp = {N, 64u, 1.4f, 2u, 0u};
        bm_mol_gbsa_params gp = bm_mol_gbsa_params_default(N);
        gp.threads = 2u;
        for (int it = 0; it < 3; it++) {
            CHECK(bm_gpu_mol_sasa_f32(a->ctx, mbuf(b_pr, 0), mbuf(nil, 0),
                                      mbuf(b_ar, 0), mbuf(nil, 0), NULL, NULL,
                                      &sp, NULL) == BM_OK);
            CHECK(bm_gpu_mol_gbsa_f32(a->ctx, mbuf(b_pr, 0), mbuf(b_q, 0),
                                      mbuf(nil, 0), mbuf(b_br, 0), mbuf(b_f, 0),
                                      NULL, &gp, NULL) == BM_OK);
        }
    }
    return NULL;
}

static void test_hw_shared_handle_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mol *ctx = NULL;
    CHECK(bm_gpu_mol_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MOL_HETERO, &ctx, NULL, 0u) == BM_OK);
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev;
        args[i].ctx = ctx;
        args[i].tid = (uint32_t)i;
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    bm_gpu_mol_free(ctx);
}

static void audit_make_rot_d(double w, double x, double y, double z, double R[9])
{
    double n = sqrt(w * w + x * x + y * y + z * z);
    if (n == 0.0) { w = 1.0; x = y = z = 0.0; }
    else { w /= n; x /= n; y /= n; z /= n; }
    R[0] = 1.0 - 2.0 * (y * y + z * z); R[1] = 2.0 * (x * y - z * w); R[2] = 2.0 * (x * z + y * w);
    R[3] = 2.0 * (x * y + z * w); R[4] = 1.0 - 2.0 * (x * x + z * z); R[5] = 2.0 * (y * z - x * w);
    R[6] = 2.0 * (x * z - y * w); R[7] = 2.0 * (y * z + x * w); R[8] = 1.0 - 2.0 * (x * x + y * y);
}

static void test_cpu_audit_hardening(void)
{
    // 1. Periodic docking voxelization with huge finite coords (no float->int UB)
    {
        const uint32_t gn = 8u;
        const size_t n_vox = (size_t)gn * gn * gn;
        float *rec = (float *)calloc(n_vox * 2u, sizeof(float));
        float lpos[8] = {1e25f, -1e25f, 1e25f, 1.0f, 1.25f, 2.5f, 3.75f, 1.0f};
        float lval[4] = {1.0f, 0.5f, 2.0f, -0.5f};
        CHECK(bm_mol_dock_voxelize_grid_f32(lpos, lval, 2u, gn, gn, gn, 1.0f,
                                            0.0f, 0.0f, 0.0f, rec) == BM_OK);
        double re_sum = 0.0;
        for (size_t i = 0u; i < n_vox; i++) {
            CHECK(isfinite(rec[i * 2u + 0u]) && isfinite(rec[i * 2u + 1u]));
            re_sum += (double)rec[i * 2u + 0u];
        }
        CHECK(fabs(re_sum - 3.0) < 1e-4);

        // NONFINITE > RANGE in bm_mol_dock_voxelize_grid_f32
        float bad_p[8] = {1e38f, 0.0f, 0.0f, 1.0f, NAN, 0.0f, 0.0f, 1.0f};
        CHECK(bm_mol_dock_voxelize_grid_f32(bad_p, lval, 2u, gn, gn, gn, 1e-10f,
                                            0.0f, 0.0f, 0.0f, rec) ==
              BM_ERR_NONFINITE);

        // Full CPU FFT dock with huge finite ligand coordinate
        float rot[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        bm_mol_dock_pose poses[4];
        bm_mol_fft_dock_params dp = {gn, gn, gn, 2u, 1u, 4u, 1.0f,
                                     0.0f, 0.0f, 0.0f, 2u, 0u};
        CHECK(bm_cpu_mol_fft_dock_f32(rec, lpos, lval, rot, poses, NULL, &dp,
                                      NULL) == BM_OK);
        CHECK(isfinite(poses[0].score) && poses[0].score > 0.0f);
        free(rec);
    }

    // 2. GBSA far-pair / tiny-radii (D >> 88 -> zero NaN) & scales*rho overflow
    {
        float pr[8] = {0.0f, 0.0f, 0.0f, 1e-20f, 100.0f, 0.0f, 0.0f, 1e-20f};
        float q[2] = {1.0f, -1.0f};
        float sc[2] = {0.85f, 0.85f};
        float br[2] = {0}, f[8] = {0};
        double e = 0.0;
        bm_mol_gbsa_params gp = bm_mol_gbsa_params_default(2u);
        gp.radius_offset = 0.0f;
        gp.threads = 2u;
        CHECK(bm_cpu_mol_gbsa_f32(pr, q, sc, br, f, &e, &gp, NULL) == BM_OK);
        CHECK(isfinite(e));
        for (int i = 0; i < 2; i++) CHECK(isfinite(br[i]) && br[i] > 0.0f);
        for (int i = 0; i < 8; i++) CHECK(isfinite(f[i]));

        float pr_ovf[8] = {0.0f, 0.0f, 0.0f, 1e25f, 10.0f, 0.0f, 0.0f, 1.5f};
        float sc_ovf[2] = {1e25f, 0.85f};
        CHECK(bm_cpu_mol_gbsa_f32(pr_ovf, q, sc_ovf, br, f, &e, &gp, NULL) ==
              BM_ERR_RANGE);
    }

    // 3. SASA buried huge-radius (exposed == 0 -> area == 0.0f, BM_OK)
    {
        float pr[8] = {0.0f, 0.0f, 0.0f, 1e20f, 0.0f, 0.0f, 0.0f, 2e20f};
        float ar[2] = {-1.0f, -1.0f};
        uint32_t ex[2] = {99u, 99u};
        bm_mol_sasa_params sp = {2u, 64u, 0.0f, 2u, 0u};
        // Atom 0 is completely buried (area=0), atom 1 is exposed with ri=2e20 -> area overflows -> RANGE
        CHECK(bm_cpu_mol_sasa_f32(pr, NULL, ar, ex, NULL, NULL, &sp, NULL) ==
              BM_ERR_RANGE);
        CHECK(ex[0] == 0u && ar[0] == 0.0f);

        // Two normal atoms at extreme +/-3e38f span (no bbox span overflow)
        float pr_span[8] = {-3e38f, 0.0f, 0.0f, 2.0f, 3e38f, 0.0f, 0.0f, 2.0f};
        CHECK(bm_cpu_mol_sasa_f32(pr_span, NULL, ar, ex, NULL, NULL, &sp,
                                  NULL) == BM_OK);
        CHECK(ex[0] == 64u && ex[1] == 64u);
        CHECK(fabsf(ar[0] - (float)(4.0 * 3.14159265358979323846 * 4.0)) < 1e-3f);
    }

    // 4. Kabsch extreme weights (1e25f and 1e-30f) + cross-input NONFINITE > RANGE
    {
        const uint32_t B = 4u, N = 16u;
        float ref[16u * 4u], mob[4u * 16u * 4u];
        float w1[16], w_hi[16], w_lo[16];
        uint64_t rng = 0x16299ull;
        for (uint32_t i = 0u; i < N; i++) {
            ref[i * 4u + 0u] = (float)(u01(&rng) * 10.0 - 5.0);
            ref[i * 4u + 1u] = (float)(u01(&rng) * 10.0 - 5.0);
            ref[i * 4u + 2u] = (float)(u01(&rng) * 10.0 - 5.0);
            ref[i * 4u + 3u] = 0.0f;
            float base_w = (float)(0.5 + 1.5 * u01(&rng));
            w1[i] = base_w;
            w_hi[i] = base_w * 1e25f;
            w_lo[i] = base_w * 1e-30f;
        }
        for (uint32_t b = 0u; b < B; b++) {
            double R[9];
            audit_make_rot_d(u01(&rng) - 0.5, u01(&rng) - 0.5, u01(&rng) - 0.5,
                             u01(&rng) - 0.5, R);
            for (uint32_t i = 0u; i < N; i++) {
                double x = ref[i * 4u + 0u], y = ref[i * 4u + 1u],
                       z = ref[i * 4u + 2u];
                mob[(b * N + i) * 4u + 0u] =
                    (float)(R[0] * x + R[1] * y + R[2] * z + 3.0);
                mob[(b * N + i) * 4u + 1u] =
                    (float)(R[3] * x + R[4] * y + R[5] * z - 2.0);
                mob[(b * N + i) * 4u + 2u] =
                    (float)(R[6] * x + R[7] * y + R[8] * z + 1.5);
                mob[(b * N + i) * 4u + 3u] = 0.0f;
            }
        }
        float R1[36], T1[16], D1[4], Rh[36], Th[16], Dh[4], Rl[36], Tl[16], Dl[4];
        bm_mol_kabsch_params kp = {B, N, 2u, 0u};
        CHECK(bm_cpu_mol_kabsch_rmsd_f32(mob, ref, w1, R1, T1, D1, NULL, &kp,
                                         NULL) == BM_OK);
        CHECK(bm_cpu_mol_kabsch_rmsd_f32(mob, ref, w_hi, Rh, Th, Dh, NULL, &kp,
                                         NULL) == BM_OK);
        CHECK(bm_cpu_mol_kabsch_rmsd_f32(mob, ref, w_lo, Rl, Tl, Dl, NULL, &kp,
                                         NULL) == BM_OK);
        for (uint32_t k = 0u; k < 36u; k++) {
            CHECK(fabsf(Rh[k] - R1[k]) < 1e-4f);
            CHECK(fabsf(Rl[k] - R1[k]) < 1e-4f);
        }
        for (uint32_t b = 0u; b < B; b++) {
            CHECK(Dh[b] < 1e-3f && Dl[b] < 1e-3f);
        }
        // Cross-input NONFINITE > RANGE: weights[0] < 0 AND mobile has NaN
        float w_neg[16];
        memcpy(w_neg, w1, sizeof w_neg);
        w_neg[0] = -1.0f;
        mob[5] = NAN;
        CHECK(bm_cpu_mol_kabsch_rmsd_f32(mob, ref, w_neg, Rh, Th, Dh, NULL, &kp,
                                         NULL) == BM_ERR_NONFINITE);
    }

    // 5. Contact/RDF extreme rdf_r_max (1e-37f and 1e20f) with zero FTZ/ovf
    {
        float coords_lo[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.5e-37f, 0.0f, 0.0f, 0.0f};
        uint32_t rc_lo[1000];
        float gr_lo[1000];
        bm_mol_contact_params cp_lo = {1u, 2u, 1e-37f, 0.0f, 1e-37f, 1000u,
                                       0.0f, 0.0f, 0.0f, 2u, 0u};
        CHECK(bm_cpu_mol_contact_map_f32(coords_lo, NULL, NULL, NULL, NULL,
                                         rc_lo, gr_lo, &cp_lo, NULL) == BM_OK);
        uint32_t tot = 0u;
        for (uint32_t k = 0u; k < 1000u; k++) {
            tot += rc_lo[k];
            CHECK(isfinite(gr_lo[k]));
        }
        CHECK(tot == 1u && rc_lo[500] == 1u && gr_lo[500] > 0.0f);

        float coords_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.5e20f, 0.0f, 0.0f, 0.0f};
        uint32_t rc_hi[64];
        float gr_hi[64];
        bm_mol_contact_params cp_hi = {1u, 2u, 1e20f, 0.0f, 1e20f, 64u,
                                       0.0f, 0.0f, 0.0f, 2u, 0u};
        CHECK(bm_cpu_mol_contact_map_f32(coords_hi, NULL, NULL, NULL, NULL,
                                         rc_hi, gr_hi, &cp_hi, NULL) == BM_OK);
        CHECK(rc_hi[32] == 1u && isfinite(gr_hi[32]) && gr_hi[32] > 0.0f);
    }

    // 6. PB extreme h rejected cleanly + pb_setup NONFINITE > RANGE
    {
        bm_mol_pb_params pp = {8u, 8u, 8u, 1e-25f, BM_MOL_PB_LINEAR, 2u, 1u, 1u,
                               8u, 0.0f, 1u, 0u};
        CHECK(bm_mol_pb_params_check(&pp) == BM_ERR_RANGE);
        pp.h = 1e20f;
        CHECK(bm_mol_pb_params_check(&pp) == BM_ERR_RANGE);

        float ap[8] = {1.0f, 1.0f, 1.0f, -1.0f, NAN, 1.0f, 1.0f, 1.0f};
        float aq[2] = {1.0f, -1.0f};
        float tmp[512];
        CHECK(bm_mol_pb_setup_atoms_f32(ap, aq, 2u, 8u, 8u, 8u, 0.5f, 0.0f,
                                        0.0f, 0.0f, 2.0f, 78.5f, 0.1f, 1.0f,
                                        tmp, tmp, tmp, tmp) == BM_ERR_NONFINITE);
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_mol *ctx_g = NULL, *ctx_h = NULL;
    CHECK(bm_gpu_mol_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MOL_GPU, &ctx_g, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_mol_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MOL_HETERO, &ctx_h, NULL, 0u) == BM_OK);

    // 1. GPU FFT docking with huge finite coords (1e25f / -1e25f) matches CPU
    {
        const uint32_t gn = 8u;
        const size_t n_vox = (size_t)gn * gn * gn;
        id<MTLBuffer> b_rec = alloc_shared(dev, n_vox * 8u);
        id<MTLBuffer> b_lp = alloc_shared(dev, 2u * 16u);
        id<MTLBuffer> b_lv = alloc_shared(dev, 2u * 8u);
        id<MTLBuffer> b_rot = alloc_shared(dev, 36u);
        id<MTLBuffer> b_po = alloc_shared(dev, 4u * sizeof(bm_mol_dock_pose));
        float lpos[8] = {1e25f, -1e25f, 1e25f, 1.0f, 1.25f, 2.5f, 3.75f, 1.0f};
        float lval[4] = {1.0f, 0.5f, 2.0f, -0.5f};
        float rot[9] = {1, 0, 0, 0, 1, 0, 0, 0, 1};
        memcpy(b_lp.contents, lpos, sizeof lpos);
        memcpy(b_lv.contents, lval, sizeof lval);
        memcpy(b_rot.contents, rot, sizeof rot);
        CHECK(bm_mol_dock_voxelize_grid_f32(lpos, lval, 2u, gn, gn, gn, 1.0f,
                                            0.0f, 0.0f, 0.0f,
                                            (float *)b_rec.contents) == BM_OK);
        bm_mol_fft_dock_params dp = {gn, gn, gn, 2u, 1u, 4u, 1.0f,
                                     0.0f, 0.0f, 0.0f, 2u, 0u};
        bm_mol_dock_pose cpu_p[4];
        CHECK(bm_cpu_mol_fft_dock_f32((const float *)b_rec.contents, lpos, lval,
                                      rot, cpu_p, NULL, &dp, NULL) == BM_OK);
        CHECK(bm_gpu_mol_fft_dock_f32(ctx_g, mbuf(b_rec, 0), mbuf(b_lp, 0),
                                      mbuf(b_lv, 0), mbuf(b_rot, 0),
                                      mbuf(b_po, 0), mbuf(nil, 0), &dp,
                                      NULL) == BM_OK);
        const bm_mol_dock_pose *gp = (const bm_mol_dock_pose *)b_po.contents;
        CHECK(gp[0].tx == cpu_p[0].tx && gp[0].ty == cpu_p[0].ty &&
              gp[0].tz == cpu_p[0].tz);
        CHECK(fabsf(gp[0].score - cpu_p[0].score) < 1e-3f);
    }

    // 2. GPU & HETERO GBSA tiny-radii far pairs (D >> 88 -> zero NaN)
    {
        const uint32_t N = 64u;
        id<MTLBuffer> b_pr = alloc_shared(dev, N * 16u);
        id<MTLBuffer> b_q = alloc_shared(dev, N * 4u);
        id<MTLBuffer> b_br = alloc_shared(dev, N * 4u);
        id<MTLBuffer> b_f = alloc_shared(dev, N * 16u);
        float *pr = (float *)b_pr.contents;
        float *qv = (float *)b_q.contents;
        for (uint32_t i = 0u; i < N; i++) {
            pr[i * 4u + 0u] = (float)i * 50.0f;
            pr[i * 4u + 1u] = 0.0f;
            pr[i * 4u + 2u] = 0.0f;
            pr[i * 4u + 3u] = 1e-20f;
            qv[i] = (i & 1u) ? 1.0f : -1.0f;
        }
        bm_mol_gbsa_params gp = bm_mol_gbsa_params_default(N);
        gp.radius_offset = 0.0f;
        double eg = 0.0, eh = 0.0;
        CHECK(bm_gpu_mol_gbsa_f32(ctx_g, mbuf(b_pr, 0), mbuf(b_q, 0),
                                  mbuf(nil, 0), mbuf(b_br, 0), mbuf(b_f, 0),
                                  &eg, &gp, NULL) == BM_OK);
        CHECK(isfinite(eg));
        for (uint32_t i = 0u; i < N * 4u; i++) {
            CHECK(isfinite(((const float *)b_f.contents)[i]));
        }
        CHECK(bm_gpu_mol_gbsa_f32(ctx_h, mbuf(b_pr, 0), mbuf(b_q, 0),
                                  mbuf(nil, 0), mbuf(b_br, 0), mbuf(b_f, 0),
                                  &eh, &gp, NULL) == BM_OK);
        CHECK(isfinite(eh) && fabs(eh - eg) / (fabs(eg) + 1.0) < 1e-4);
    }

    // 3. GPU SASA extreme +/-3e38f span & buried huge-radius parity
    {
        id<MTLBuffer> b_pr = alloc_shared(dev, 2u * 16u);
        id<MTLBuffer> b_ar = alloc_shared(dev, 2u * 4u);
        id<MTLBuffer> b_ex = alloc_shared(dev, 2u * 4u);
        float pr_span[8] = {-3e38f, 0.0f, 0.0f, 2.0f, 3e38f, 0.0f, 0.0f, 2.0f};
        memcpy(b_pr.contents, pr_span, sizeof pr_span);
        bm_mol_sasa_params sp = {2u, 64u, 0.0f, 2u, 0u};
        CHECK(bm_gpu_mol_sasa_f32(ctx_g, mbuf(b_pr, 0), mbuf(nil, 0),
                                  mbuf(b_ar, 0), mbuf(b_ex, 0), NULL, NULL,
                                  &sp, NULL) == BM_OK);
        const uint32_t *ex = (const uint32_t *)b_ex.contents;
        const float *ar = (const float *)b_ar.contents;
        CHECK(ex[0] == 64u && ex[1] == 64u);
        CHECK(fabsf(ar[0] - (float)(4.0 * 3.14159265358979323846 * 4.0)) < 1e-3f);

        // Atom 0 completely buried inside Atom 1 (ri=1e20, rj=2e20) -> ex[0]==0, ar[0]==0
        float pr_bur[8] = {0.0f, 0.0f, 0.0f, 1e20f, 0.0f, 0.0f, 0.0f, 2e20f};
        memcpy(b_pr.contents, pr_bur, sizeof pr_bur);
        CHECK(bm_gpu_mol_sasa_f32(ctx_g, mbuf(b_pr, 0), mbuf(nil, 0),
                                  mbuf(b_ar, 0), mbuf(b_ex, 0), NULL, NULL,
                                  &sp, NULL) == BM_ERR_RANGE);
        CHECK(ex[0] == 0u && ar[0] == 0.0f);
    }

    // 4. GPU & HETERO Kabsch extreme weights + cross-input NONFINITE > RANGE
    {
        const uint32_t B = 64u, N = 32u;
        id<MTLBuffer> b_mob = alloc_shared(dev, B * N * 16u);
        id<MTLBuffer> b_ref = alloc_shared(dev, N * 16u);
        id<MTLBuffer> b_w = alloc_shared(dev, N * 4u);
        id<MTLBuffer> b_rot = alloc_shared(dev, B * 36u);
        id<MTLBuffer> b_tr = alloc_shared(dev, B * 16u);
        id<MTLBuffer> b_rm = alloc_shared(dev, B * 4u);
        uint64_t rng = 0x162BBull;
        float *ref = (float *)b_ref.contents;
        float *w = (float *)b_w.contents;
        for (uint32_t i = 0u; i < N; i++) {
            ref[i * 4u + 0u] = (float)(u01(&rng) * 10.0 - 5.0);
            ref[i * 4u + 1u] = (float)(u01(&rng) * 10.0 - 5.0);
            ref[i * 4u + 2u] = (float)(u01(&rng) * 10.0 - 5.0);
            ref[i * 4u + 3u] = 0.0f;
            w[i] = (float)(0.5 + u01(&rng)) * 1e25f;
        }
        float *mob = (float *)b_mob.contents;
        for (uint32_t b = 0u; b < B; b++) {
            double R[9];
            audit_make_rot_d(u01(&rng) - 0.5, u01(&rng) - 0.5, u01(&rng) - 0.5,
                             u01(&rng) - 0.5, R);
            for (uint32_t i = 0u; i < N; i++) {
                double x = ref[i * 4u + 0u], y = ref[i * 4u + 1u],
                       z = ref[i * 4u + 2u];
                mob[(b * N + i) * 4u + 0u] =
                    (float)(R[0] * x + R[1] * y + R[2] * z + 2.0);
                mob[(b * N + i) * 4u + 1u] =
                    (float)(R[3] * x + R[4] * y + R[5] * z - 1.0);
                mob[(b * N + i) * 4u + 2u] =
                    (float)(R[6] * x + R[7] * y + R[8] * z + 0.5);
                mob[(b * N + i) * 4u + 3u] = 0.0f;
            }
        }
        bm_mol_kabsch_params kp = {B, N, 2u, 0u};
        CHECK(bm_gpu_mol_kabsch_rmsd_f32(ctx_g, mbuf(b_mob, 0), mbuf(b_ref, 0),
                                         mbuf(b_w, 0), mbuf(b_rot, 0),
                                         mbuf(b_tr, 0), mbuf(b_rm, 0),
                                         mbuf(nil, 0), &kp, NULL) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            CHECK(isfinite(((const float *)b_rm.contents)[b]) &&
                  ((const float *)b_rm.contents)[b] < 1e-3f);
        }
        for (uint32_t i = 0u; i < N; i++) w[i] = (float)(0.5 + u01(&rng)) * 1e-30f;
        CHECK(bm_gpu_mol_kabsch_rmsd_f32(ctx_h, mbuf(b_mob, 0), mbuf(b_ref, 0),
                                         mbuf(b_w, 0), mbuf(b_rot, 0),
                                         mbuf(b_tr, 0), mbuf(b_rm, 0),
                                         mbuf(nil, 0), &kp, NULL) == BM_OK);
        for (uint32_t b = 0u; b < B; b++) {
            CHECK(isfinite(((const float *)b_rm.contents)[b]) &&
                  ((const float *)b_rm.contents)[b] < 1e-3f);
        }
        // Cross-input NONFINITE > RANGE on GPU & HETERO
        w[0] = -1.0f;
        mob[(B - 1u) * N * 4u] = NAN;
        CHECK(bm_gpu_mol_kabsch_rmsd_f32(ctx_g, mbuf(b_mob, 0), mbuf(b_ref, 0),
                                         mbuf(b_w, 0), mbuf(b_rot, 0),
                                         mbuf(b_tr, 0), mbuf(b_rm, 0),
                                         mbuf(nil, 0), &kp, NULL) ==
              BM_ERR_NONFINITE);
        CHECK(bm_gpu_mol_kabsch_rmsd_f32(ctx_h, mbuf(b_mob, 0), mbuf(b_ref, 0),
                                         mbuf(b_w, 0), mbuf(b_rot, 0),
                                         mbuf(b_tr, 0), mbuf(b_rm, 0),
                                         mbuf(nil, 0), &kp, NULL) ==
              BM_ERR_NONFINITE);
    }

    // 5. GPU & HETERO Contact/RDF tiny (1e-37f, 1000 bins) & huge (1e20f) r_max
    {
        id<MTLBuffer> b_c = alloc_shared(dev, 2u * 16u);
        id<MTLBuffer> b_rc = alloc_shared(dev, 1000u * 4u);
        id<MTLBuffer> b_gr = alloc_shared(dev, 1000u * 4u);
        float coords_lo[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.5e-37f, 0.0f, 0.0f, 0.0f};
        memcpy(b_c.contents, coords_lo, sizeof coords_lo);
        bm_mol_contact_params cp_lo = {1u, 2u, 1e-37f, 0.0f, 1e-37f, 1000u,
                                       0.0f, 0.0f, 0.0f, 2u, 0u};
        CHECK(bm_gpu_mol_contact_map_f32(ctx_g, mbuf(b_c, 0), mbuf(nil, 0),
                                         mbuf(nil, 0), mbuf(nil, 0),
                                         mbuf(nil, 0), mbuf(b_rc, 0),
                                         mbuf(b_gr, 0), &cp_lo, NULL) == BM_OK);
        const uint32_t *rc = (const uint32_t *)b_rc.contents;
        const float *gr = (const float *)b_gr.contents;
        CHECK(rc[500] == 1u && isfinite(gr[500]) && gr[500] > 0.0f);

        float coords_hi[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.5e20f, 0.0f, 0.0f, 0.0f};
        memcpy(b_c.contents, coords_hi, sizeof coords_hi);
        bm_mol_contact_params cp_hi = {1u, 2u, 1e20f, 0.0f, 1e20f, 64u,
                                       0.0f, 0.0f, 0.0f, 2u, 0u};
        CHECK(bm_gpu_mol_contact_map_f32(ctx_g, mbuf(b_c, 0), mbuf(nil, 0),
                                         mbuf(nil, 0), mbuf(nil, 0),
                                         mbuf(nil, 0), mbuf(b_rc, 0),
                                         mbuf(b_gr, 0), &cp_hi, NULL) == BM_OK);
        CHECK(rc[32] == 1u && isfinite(gr[32]) && gr[32] > 0.0f);
    }

    bm_gpu_mol_free(ctx_g);
    bm_gpu_mol_free(ctx_h);
}

#define MOL_AUTO_CHECK(cond, msg, ...)                                        \
    do {                                                                     \
        if (!(cond)) {                                                       \
            fprintf(stderr, "FAIL %s:%d: " msg "\n", __FILE__, __LINE__,      \
                    ##__VA_ARGS__);                                          \
            g_failures++;                                                    \
        }                                                                    \
    } while (0)

// AUTO keeps a small batched Kabsch and a small contact map on the CPU and a
// large one on the GPU or the split. The route is asserted on the engine's own
// gpu_ns (0.0 when no command buffer ran) and the bytes are compared against
// the explicit engine, never on timing.
static void test_hw_auto_kabsch_contact_route(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    char msg[256] = {0};
    bm_gpu_mol *e_cpu = NULL, *e_gpu = NULL, *e_auto = NULL;
    CHECK(bm_gpu_mol_create((__bridge void *)dev, (__bridge void *)q, BM_MOL_CPU,
                            &e_cpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_mol_create((__bridge void *)dev, (__bridge void *)q, BM_MOL_GPU,
                            &e_gpu, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_mol_create((__bridge void *)dev, (__bridge void *)q,
                            BM_MOL_AUTO, &e_auto, msg, sizeof msg) == BM_OK);
    const bm_mol_buf nil_b = {NULL, 0u};
    const uint64_t seed = 20261228ull;

    // 1. kabsch_rmsd: 64 x 1,024 (65,536 atom-frames) is CPU work, 32 x 16,384
    //    is 524,288 and belongs to the GPU because the batch is under 64.
    {
        struct {
            uint32_t B, N;
            int cpu;
        } rows[] = {
            {8u, 256u, 1},       // 2,048: below the old cut, still CPU
            {64u, 1024u, 1},     // 65,536: at the old cut, and a 7x GPU loss
            {128u, 2048u, 1},    // 262,144: still CPU
            {32u, 16384u, 0},    // 524,288 with B < 64: GPU
        };
        for (size_t r = 0u; r < sizeof rows / sizeof rows[0]; r++) {
            const uint32_t B = rows[r].B, N = rows[r].N;
            float *mob = (float *)calloc((size_t)B * N * 4u, sizeof(float));
            float *ref = (float *)calloc((size_t)N * 4u, sizeof(float));
            CHECK(mob != NULL && ref != NULL);
            uint64_t st = seed;
            for (size_t i = 0u; i < (size_t)B * N; i++) {
                mob[4u * i] = (float)u01(&st) * 2.0f - 1.0f;
                mob[4u * i + 1u] = (float)u01(&st) * 2.0f - 1.0f;
                mob[4u * i + 2u] = (float)u01(&st) * 2.0f - 1.0f;
                mob[4u * i + 3u] = 1.0f;
            }
            for (size_t i = 0u; i < N; i++) {
                ref[4u * i] = mob[4u * i] + 0.1f;
                ref[4u * i + 1u] = mob[4u * i + 1u] - 0.1f;
                ref[4u * i + 2u] = mob[4u * i + 2u] + 0.05f;
                ref[4u * i + 3u] = 1.0f;
            }
            id<MTLBuffer> b_mob = alloc_shared(dev, (size_t)B * N * 16u);
            id<MTLBuffer> b_ref = alloc_shared(dev, (size_t)N * 16u);
            id<MTLBuffer> b_rot_cpu = alloc_shared(dev, (size_t)B * 36u);
            id<MTLBuffer> b_rot_auto = alloc_shared(dev, (size_t)B * 36u);
            id<MTLBuffer> b_rot_gpu = alloc_shared(dev, (size_t)B * 36u);
            id<MTLBuffer> b_tr = alloc_shared(dev, (size_t)B * 16u);
            id<MTLBuffer> b_rms = alloc_shared(dev, (size_t)B * 4u);
            memcpy(b_mob.contents, mob, (size_t)B * N * 16u);
            memcpy(b_ref.contents, ref, (size_t)N * 16u);
            free(mob);
            free(ref);
            bm_mol_kabsch_params par;
            memset(&par, 0, sizeof par);
            par.batch = B;
            par.n_atoms = N;

            CHECK(bm_gpu_mol_kabsch_rmsd_f32(
                      e_cpu, mbuf(b_mob, 0u), mbuf(b_ref, 0u), nil_b,
                      mbuf(b_rot_cpu, 0u), mbuf(b_tr, 0u), mbuf(b_rms, 0u),
                      nil_b, &par, NULL) == BM_OK);
            bm_mol_info info;
            memset(&info, 0, sizeof info);
            info.gpu_ns = -1.0;
            CHECK(bm_gpu_mol_kabsch_rmsd_f32(
                      e_auto, mbuf(b_mob, 0u), mbuf(b_ref, 0u), nil_b,
                      mbuf(b_rot_auto, 0u), mbuf(b_tr, 0u), mbuf(b_rms, 0u),
                      nil_b, &par, &info) == BM_OK);
            if (rows[r].cpu) {
                MOL_AUTO_CHECK(info.gpu_ns == 0.0,
                      "kabsch %ux%u AUTO must stay on the CPU (gpu_ns %.0f)", B,
                      N, info.gpu_ns);
                MOL_AUTO_CHECK(memcmp(b_rot_cpu.contents, b_rot_auto.contents,
                             (size_t)B * 36u) == 0,
                      "kabsch %ux%u AUTO bytes match the CPU engine", B, N);
            } else {
                MOL_AUTO_CHECK(info.gpu_ns > 0.0,
                      "kabsch %ux%u AUTO must run on the GPU (gpu_ns %.0f)", B,
                      N, info.gpu_ns);
                CHECK(bm_gpu_mol_kabsch_rmsd_f32(
                          e_gpu, mbuf(b_mob, 0u), mbuf(b_ref, 0u), nil_b,
                          mbuf(b_rot_gpu, 0u), mbuf(b_tr, 0u), mbuf(b_rms, 0u),
                          nil_b, &par, NULL) == BM_OK);
                MOL_AUTO_CHECK(rel_l2_f32((const float *)b_rot_gpu.contents,
                                 (const float *)b_rot_auto.contents,
                                 (size_t)B * 9u) < 1e-5,
                      "kabsch %ux%u AUTO tracks the GPU engine", B, N);
            }
        }
    }

    // 2. contact_map: 256 atoms is 65,536 pairs and CPU work, 768 atoms is
    //    589,824 pairs and GPU work.
    {
        struct {
            uint32_t N;
            int cpu;
        } rows[] = {
            {256u, 1}, {512u, 1}, {768u, 0}, {1024u, 0},
        };
        for (size_t r = 0u; r < sizeof rows / sizeof rows[0]; r++) {
            const uint32_t N = rows[r].N;
            const uint32_t B = 1u;
            const size_t mat = (size_t)B * N * N * 4u;
            float *co = (float *)calloc((size_t)B * N * 4u, sizeof(float));
            CHECK(co != NULL);
            for (uint32_t i = 0u; i < N; i++) {
                co[4u * i] = 6.0f * (float)(i % 32u) / 32.0f;
                co[4u * i + 1u] = 6.0f * (float)((i / 32u) % 8u) / 8.0f;
                co[4u * i + 2u] = 6.0f * (float)((i / 256u) % 8u) / 8.0f;
                co[4u * i + 3u] = 1.0f;
            }
            id<MTLBuffer> b_co = alloc_shared(dev, (size_t)B * N * 16u);
            id<MTLBuffer> b_q = alloc_shared(dev, (size_t)B * 4u);
            id<MTLBuffer> b_cpu = alloc_shared(dev, mat);
            id<MTLBuffer> b_auto = alloc_shared(dev, mat);
            id<MTLBuffer> b_gpu = alloc_shared(dev, mat);
            memcpy(b_co.contents, co, (size_t)B * N * 16u);
            free(co);
            bm_mol_contact_params par;
            memset(&par, 0, sizeof par);
            par.batch = B;
            par.n_atoms = N;
            par.r0 = 8.0f;

            CHECK(bm_gpu_mol_contact_map_f32(
                      e_cpu, mbuf(b_co, 0u), nil_b, mbuf(b_cpu, 0u), nil_b,
                      mbuf(b_q, 0u), nil_b, nil_b, &par, NULL) == BM_OK);
            bm_mol_info info;
            memset(&info, 0, sizeof info);
            info.gpu_ns = -1.0;
            CHECK(bm_gpu_mol_contact_map_f32(
                      e_auto, mbuf(b_co, 0u), nil_b, mbuf(b_auto, 0u), nil_b,
                      mbuf(b_q, 0u), nil_b, nil_b, &par, &info) == BM_OK);
            if (rows[r].cpu) {
                MOL_AUTO_CHECK(info.gpu_ns == 0.0,
                      "contact 1x%u AUTO must stay on the CPU (gpu_ns %.0f)", N,
                      info.gpu_ns);
                MOL_AUTO_CHECK(memcmp(b_cpu.contents, b_auto.contents, mat) == 0,
                      "contact 1x%u AUTO bytes match the CPU engine", N);
            } else {
                MOL_AUTO_CHECK(info.gpu_ns > 0.0,
                      "contact 1x%u AUTO must run on the GPU (gpu_ns %.0f)", N,
                      info.gpu_ns);
                CHECK(bm_gpu_mol_contact_map_f32(
                          e_gpu, mbuf(b_co, 0u), nil_b, mbuf(b_gpu, 0u), nil_b,
                          mbuf(b_q, 0u), nil_b, nil_b, &par, NULL) == BM_OK);
                MOL_AUTO_CHECK(rel_l2_f32((const float *)b_gpu.contents,
                                 (const float *)b_auto.contents,
                                 (size_t)B * N * N) < 1e-5,
                      "contact 1x%u AUTO tracks the GPU engine", N);
            }
        }
    }

    bm_gpu_mol_free(e_auto);
    bm_gpu_mol_free(e_gpu);
    bm_gpu_mol_free(e_cpu);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "skip: no Metal device\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            test_hw_parity_all_ops(dev, q);
            test_hw_private_matrix(dev, q);
            test_hw_single_cb_encode_canaries(dev, q);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_shared_handle_tsan(dev, q);
            test_hw_audit_hardening(dev, q);
            test_hw_auto_kabsch_contact_route(dev, q);
        } else {
            test_validation_and_priority();
            test_cpu_sasa();
            test_cpu_gbsa();
            test_cpu_pb_solve();
            test_cpu_fft_dock();
            test_cpu_kabsch();
            test_cpu_contact_map();
            test_cpu_concurrency_tls();
            test_cpu_audit_hardening();
        }
        if (g_failures != 0) {
            fprintf(stderr, "test_mol: %d failure(s)\n", g_failures);
            return 1;
        }
        printf("test_mol %s: PASS\n", (argc > 1) ? argv[1] : "cpu");
        return 0;
    }
}
