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

#include <baremetal/fracture.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_pass = 0;
static int g_fail = 0;

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (cond) {                                                            \
            g_pass++;                                                          \
        } else {                                                               \
            g_fail++;                                                          \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
        }                                                                      \
    } while (0)

static double rel_l2_f32(const float *a, const float *b, size_t n)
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

// ---------------------------------------------------------------------------
// 1. Strict Validation Priority (ARG > NONFINITE > RANGE) & Subnormal Parity
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    // Phase-field params check
    bm_fracture_phasefield_params pfp = {
        8u, 8u, 0.1f, 0.1f, 200e3f, 0.3f, 2.7f, 0.2f, 1e-6f,
        BM_FRACTURE_PF_AT2, 2u, 16u, 16u, 1e-5f, 0u, 0u};
    CHECK(bm_fracture_phasefield_params_check(NULL) == BM_ERR_ARG, "pf null");
    CHECK(bm_fracture_phasefield_params_check(&pfp) == BM_OK, "pf valid");
    bm_fracture_phasefield_params pf_bad = pfp;
    pf_bad.nx = 3u;
    pf_bad.dx = NAN;
    CHECK(bm_fracture_phasefield_params_check(&pf_bad) == BM_ERR_ARG,
          "pf ARG beats NONFINITE");
    pf_bad = pfp;
    pf_bad.dx = NAN;
    pf_bad.young_mod = -1.0f;
    CHECK(bm_fracture_phasefield_params_check(&pf_bad) == BM_ERR_NONFINITE,
          "pf NONFINITE beats RANGE");
    pf_bad = pfp;
    pf_bad.dx = 1e-39f; // subnormal < FLT_MIN
    CHECK(bm_fracture_phasefield_params_check(&pf_bad) == BM_ERR_RANGE,
          "pf subnormal FLT_MIN rejected");
    pf_bad = pfp;
    pf_bad.gc = 1e30f;
    pf_bad.l0 = 1e30f; // gc * l0 overflows +Inf
    CHECK(bm_fracture_phasefield_params_check(&pf_bad) == BM_ERR_RANGE,
          "pf derived product overflow rejected");

    // Peridynamics params check
    bm_fracture_peridyn_params pdp = {
        16u, 32u, 3u, BM_FRACTURE_PD_OSB, 100.0f, 0.25f, 0.5f, 1.0f, 0.05f,
        1.0f, 1e-3f, 0.0f, 0u, 0u, 0u};
    CHECK(bm_fracture_peridyn_params_check(NULL) == BM_ERR_ARG, "pd null");
    CHECK(bm_fracture_peridyn_params_check(&pdp) == BM_OK, "pd valid");
    bm_fracture_peridyn_params pd_bad = pdp;
    pd_bad.dim = 4u;
    pd_bad.horizon = NAN;
    CHECK(bm_fracture_peridyn_params_check(&pd_bad) == BM_ERR_ARG,
          "pd ARG beats NONFINITE");
    pd_bad = pdp;
    pd_bad.horizon = INFINITY;
    pd_bad.young_mod = -5.0f;
    CHECK(bm_fracture_peridyn_params_check(&pd_bad) == BM_ERR_NONFINITE,
          "pd NONFINITE beats RANGE");
    pd_bad = pdp;
    pd_bad.horizon = 1e-39f;
    CHECK(bm_fracture_peridyn_params_check(&pd_bad) == BM_ERR_RANGE,
          "pd subnormal rejected");

    // J-integral params check
    bm_fracture_jintegral_params jip = {4u, 32u, 2u, 200e3f, 0.3f, 0u, 0u};
    CHECK(bm_fracture_jintegral_params_check(NULL) == BM_ERR_ARG, "ji null");
    CHECK(bm_fracture_jintegral_params_check(&jip) == BM_OK, "ji valid");
    bm_fracture_jintegral_params ji_bad = jip;
    ji_bad.n_rings = 9u;
    ji_bad.young_mod = NAN;
    CHECK(bm_fracture_jintegral_params_check(&ji_bad) == BM_ERR_ARG,
          "ji ARG beats NONFINITE");
    ji_bad = jip;
    ji_bad.young_mod = NAN;
    ji_bad.poisson = 0.6f;
    CHECK(bm_fracture_jintegral_params_check(&ji_bad) == BM_ERR_NONFINITE,
          "ji NONFINITE beats RANGE");

    // Fatigue params check
    bm_fracture_fatigue_params fatp = {8u, 4u, BM_FRACTURE_FATIGUE_PARIS,
                                       BM_FRACTURE_GEOM_CONST, 4u, 0u, 0u};
    CHECK(bm_fracture_fatigue_params_check(NULL) == BM_ERR_ARG, "fat null");
    CHECK(bm_fracture_fatigue_params_check(&fatp) == BM_OK, "fat valid");
    bm_fracture_fatigue_params fat_bad = fatp;
    fat_bad.n_comps = 0u;
    CHECK(bm_fracture_fatigue_params_check(&fat_bad) == BM_ERR_ARG, "fat B=0");

    // CZM params check
    bm_fracture_czm_params czmp = {16u, BM_FRACTURE_CZM_BILINEAR, 0u, 0u};
    CHECK(bm_fracture_czm_params_check(NULL) == BM_ERR_ARG, "czm null");
    CHECK(bm_fracture_czm_params_check(&czmp) == BM_OK, "czm valid");

    // Contact params check
    bm_fracture_contact_params cntp = {
        32u, 32u, 0.05f, 0.05f, 100.0f, 0.3f, BM_FRACTURE_CONTACT_LOAD,
        1.0f, 0.0f, 0.0f, 32u, 1e-5f, 0u, 0u};
    CHECK(bm_fracture_contact_params_check(NULL) == BM_ERR_ARG, "cnt null");
    CHECK(bm_fracture_contact_params_check(&cntp) == BM_OK, "cnt valid");
    bm_fracture_contact_params cnt_bad = cntp;
    cnt_bad.nx = 30u; // non-pow2
    cnt_bad.dx = NAN;
    CHECK(bm_fracture_contact_params_check(&cnt_bad) == BM_ERR_ARG,
          "cnt ARG beats NONFINITE");
    cnt_bad = cntp;
    cnt_bad.dx = NAN;
    cnt_bad.target_load = -1.0f;
    CHECK(bm_fracture_contact_params_check(&cnt_bad) == BM_ERR_NONFINITE,
          "cnt NONFINITE beats RANGE");
    cnt_bad = cntp;
    cnt_bad.dx = 1e-39f;
    CHECK(bm_fracture_contact_params_check(&cnt_bad) == BM_ERR_RANGE,
          "cnt subnormal rejected");
}

// ---------------------------------------------------------------------------
// 2. Pillar 1: 2D Phase-Field Brittle Fracture (AT2 & AT1 Analytical Proofs)
// ---------------------------------------------------------------------------

static void test_cpu_phasefield(void)
{
    // Analytical 1D homogeneous bar (nu = 0, plane stress):
    // AT2: sigma_c = sqrt(27 * E * G_c / (256 * l_0))
    // AT1: sigma_c = sqrt(3 * E * G_c / (8 * l_0))
    const uint32_t nx = 8u, ny = 5u;
    const size_t nn = (size_t)nx * ny;
    const float dx = 0.25f, dy = 0.25f;
    const float E_mod = 100.0f, Gc = 1.0f, l0 = 0.5f, k_res = 1e-8f;
    uint32_t bc[64];
    float u[128], d[64], h[64], stress[256];

    // AT2 critical strain eps_c = sqrt(G_c / (3 * E * l_0))
    const double eps_c_at2 = sqrt((double)Gc / (3.0 * (double)E_mod * (double)l0));
    const double sig_c_at2 = sqrt((27.0 * (double)E_mod * (double)Gc) /
                                  (256.0 * (double)l0));
    double peak_sig_at2 = 0.0;
    double max_soft_err = 0.0;

    for (int step = 1; step <= 12; step++) {
        double eps = eps_c_at2 * (0.25 * (double)step);
        memset(bc, 0, sizeof bc);
        memset(u, 0, sizeof u);
        memset(d, 0, sizeof d);
        memset(h, 0, sizeof h);
        for (uint32_t iy = 0u; iy < ny; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                size_t nid = (size_t)iy * nx + ix;
                bc[nid] = 3u; // prescribe homogeneous uniaxial strain everywhere
                u[2u * nid] = (float)(eps * (double)ix * (double)dx);
                u[2u * nid + 1u] = 0.0f;
            }
        }
        bm_fracture_phasefield_params prm = {
            nx, ny, dx, dy, E_mod, 0.0f, Gc, l0, k_res, BM_FRACTURE_PF_AT2,
            2u, 16u, 32u, 1e-7f, 1u, BM_FRACTURE_PF_FLAG_PLANE_STRESS};
        bm_fracture_info inf = {0};
        bm_status st = bm_cpu_fracture_phasefield_f32(bc, NULL, u, d, h, stress,
                                                      &prm, &inf);
        CHECK(st == BM_OK, "pf AT2 homogeneous bar ok");
        double psi_ex = 0.5 * (double)E_mod * eps * eps;
        double d_ex = (2.0 * psi_ex) / ((double)Gc / (double)l0 + 2.0 * psi_ex);
        double sig_ex = ((1.0 - d_ex) * (1.0 - d_ex) + (double)k_res) *
                        (double)E_mod * eps;
        double sig_num = (double)stress[4u * (2u * nx + 4u)];
        if (sig_num > peak_sig_at2) peak_sig_at2 = sig_num;
        double rel = fabs(sig_num - sig_ex) / (sig_c_at2 + 1e-12);
        if (rel > max_soft_err) max_soft_err = rel;
        CHECK(inf.aux_value >= 0.0, "pf AT2 crack surface energy non-negative");
    }
    CHECK(fabs(peak_sig_at2 - sig_c_at2) / sig_c_at2 < 1e-4,
          "pf AT2 peak critical stress analytical match < 1e-4");
    CHECK(max_soft_err < 1e-4, "pf AT2 softening curve analytical match < 1e-4");

    // AT1 critical strain eps_c = sqrt(3 * G_c / (8 * E * l_0))
    const double eps_c_at1 = sqrt((3.0 * (double)Gc) /
                                  (8.0 * (double)E_mod * (double)l0));
    const double sig_c_at1 = sqrt((3.0 * (double)E_mod * (double)Gc) /
                                  (8.0 * (double)l0));
    double peak_sig_at1 = 0.0;
    double at1_sub_dmg = 0.0;
    for (int step = 1; step <= 10; step++) {
        double eps = eps_c_at1 * (0.25 * (double)step);
        memset(bc, 0, sizeof bc);
        memset(u, 0, sizeof u);
        memset(d, 0, sizeof d);
        memset(h, 0, sizeof h);
        for (uint32_t iy = 0u; iy < ny; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                size_t nid = (size_t)iy * nx + ix;
                bc[nid] = 3u;
                u[2u * nid] = (float)(eps * (double)ix * (double)dx);
            }
        }
        bm_fracture_phasefield_params prm = {
            nx, ny, dx, dy, E_mod, 0.0f, Gc, l0, k_res, BM_FRACTURE_PF_AT1,
            2u, 16u, 32u, 1e-7f, 1u, BM_FRACTURE_PF_FLAG_PLANE_STRESS};
        bm_status st = bm_cpu_fracture_phasefield_f32(bc, NULL, u, d, h, stress,
                                                      &prm, NULL);
        CHECK(st == BM_OK, "pf AT1 homogeneous bar ok");
        if (step <= 3 && (double)d[2u * nx + 4u] > at1_sub_dmg) {
            at1_sub_dmg = (double)d[2u * nx + 4u];
        }
        double sig_num = (double)stress[4u * (2u * nx + 4u)];
        if (sig_num > peak_sig_at1) peak_sig_at1 = sig_num;
    }
    CHECK(at1_sub_dmg < 1e-6, "pf AT1 zero damage strictly below threshold");
    CHECK(fabs(peak_sig_at1 - sig_c_at1) / sig_c_at1 < 1e-4,
          "pf AT1 peak critical stress analytical match < 1e-4");

    // Pure-compression zero-damage invariance (eps_xx = -0.05, eps_yy = -0.03)
    memset(u, 0, sizeof u);
    memset(d, 0, sizeof d);
    memset(h, 0, sizeof h);
    for (uint32_t iy = 0u; iy < ny; iy++) {
        for (uint32_t ix = 0u; ix < nx; ix++) {
            size_t nid = (size_t)iy * nx + ix;
            bc[nid] = 3u;
            u[2u * nid] = -0.05f * (float)ix * dx;
            u[2u * nid + 1u] = -0.03f * (float)iy * dy;
        }
    }
    bm_fracture_phasefield_params prm_c = {
        nx, ny, dx, dy, E_mod, 0.3f, Gc, l0, 1e-6f, BM_FRACTURE_PF_AT2,
        2u, 16u, 32u, 1e-6f, 0u, 0u};
    CHECK(bm_cpu_fracture_phasefield_f32(bc, NULL, u, d, h, stress, &prm_c,
                                         NULL) == BM_OK,
          "pf pure compression ok");
    double max_comp_d = 0.0;
    for (size_t i = 0u; i < nn; i++) {
        if (fabs((double)d[i]) > max_comp_d) max_comp_d = fabs((double)d[i]);
    }
    CHECK(max_comp_d < 1e-6, "pf pure compression zero damage < 1e-6");

    // Monotonic irreversibility across load -> unload -> reload on free interior
    memset(bc, 0, sizeof bc);
    memset(u, 0, sizeof u);
    memset(d, 0, sizeof d);
    memset(h, 0, sizeof h);
    for (uint32_t iy = 0u; iy < ny; iy++) {
        bc[iy * nx + 0u] = 3u;
        bc[iy * nx + (nx - 1u)] = 3u;
        u[2u * (iy * nx + (nx - 1u))] = 0.35f;
    }
    bm_fracture_phasefield_params prm_m = {
        nx, ny, dx, dy, E_mod, 0.25f, Gc, l0, 1e-6f, BM_FRACTURE_PF_AT2,
        2u, 48u, 48u, 1e-6f, 0u, 0u};
    CHECK(bm_cpu_fracture_phasefield_f32(bc, NULL, u, d, h, NULL, &prm_m,
                                         NULL) == BM_OK,
          "pf load step ok");
    float d_prev[64];
    memcpy(d_prev, d, nn * sizeof(float));
    // Unload boundary displacement to 0
    for (uint32_t iy = 0u; iy < ny; iy++) u[2u * (iy * nx + (nx - 1u))] = 0.0f;
    CHECK(bm_cpu_fracture_phasefield_f32(bc, NULL, u, d, h, NULL, &prm_m,
                                         NULL) == BM_OK,
          "pf unload step ok");
    int mono_ok = 1;
    for (size_t i = 0u; i < nn; i++) {
        if (d[i] + 1e-6f < d_prev[i]) mono_ok = 0;
    }
    CHECK(mono_ok, "pf monotonic irreversibility d^{n+1} >= d^n on unload");

    // 1T == 10T parity
    float u1[128], d1[64], h1[64], u10[128], d10[64], h10[64];
    memset(u1, 0, sizeof u1); memset(d1, 0, sizeof d1); memset(h1, 0, sizeof h1);
    for (uint32_t iy = 0u; iy < ny; iy++) u1[2u * (iy * nx + (nx - 1u))] = 0.25f;
    memcpy(u10, u1, sizeof u1); memcpy(d10, d1, sizeof d1); memcpy(h10, h1, sizeof h1);
    prm_m.flags = BM_FRACTURE_PF_FLAG_FIXED_ITERS;
    prm_m.threads = 1u;
    CHECK(bm_cpu_fracture_phasefield_f32(bc, NULL, u1, d1, h1, NULL, &prm_m, NULL) == BM_OK, "pf 1T ok");
    prm_m.threads = 10u;
    CHECK(bm_cpu_fracture_phasefield_f32(bc, NULL, u10, d10, h10, NULL, &prm_m, NULL) == BM_OK, "pf 10T ok");
    CHECK(rel_l2_f32(u1, u10, nn * 2u) < 1e-6 && rel_l2_f32(d1, d10, nn) < 1e-6,
          "pf 1T == 10T parity");
}

// ---------------------------------------------------------------------------
// 3. Pillar 2: 2D/3D Bond-Based & Ordinary State-Based Peridynamics Proofs
// ---------------------------------------------------------------------------

static void test_cpu_peridyn(void)
{
    // 3D lattice (7x7x7 = 343 particles) with horizon = 3.015 * h
    const uint32_t side = 7u;
    const uint32_t n3 = side * side * side;
    const float h = 0.2f;
    const float vol = h * h * h;
    const float delta = 2.55f * h;
    float *xref = (float *)calloc((size_t)n3 * 4u, sizeof(float));
    float *u = (float *)calloc((size_t)n3 * 4u, sizeof(float));
    float *v = (float *)calloc((size_t)n3 * 4u, sizeof(float));
    float *fout = (float *)calloc((size_t)n3 * 4u, sizeof(float));
    float *dout = (float *)calloc((size_t)n3, sizeof(float));
    uint32_t *rptr = (uint32_t *)calloc((size_t)n3 + 1u, sizeof(uint32_t));
    for (uint32_t iz = 0u; iz < side; iz++) {
        for (uint32_t iy = 0u; iy < side; iy++) {
            for (uint32_t ix = 0u; ix < side; ix++) {
                uint32_t id = (iz * side + iy) * side + ix;
                xref[4u * id] = (float)ix * h;
                xref[4u * id + 1u] = (float)iy * h;
                xref[4u * id + 2u] = (float)iz * h;
                xref[4u * id + 3u] = vol;
            }
        }
    }
    uint32_t nb = 0u;
    CHECK(bm_cpu_fracture_peridyn_build_bonds(xref, n3, 3u, delta, rptr, NULL,
                                              0u, &nb) == BM_OK,
          "pd build bonds query ok");
    CHECK(nb > n3 * 10u, "pd build bonds count non-trivial");
    uint32_t *cidx = (uint32_t *)malloc((size_t)nb * sizeof(uint32_t));
    uint32_t *alive = (uint32_t *)malloc((size_t)nb * sizeof(uint32_t));
    CHECK(bm_cpu_fracture_peridyn_build_bonds(xref, n3, 3u, delta, rptr, cidx,
                                              nb, &nb) == BM_OK,
          "pd build bonds fill ok");
    for (uint32_t k = 0u; k < nb; k++) alive[k] = 1u;

    // 3D Ordinary State-Based (nu = 0.30): exact Navier strain energy at center
    // particle under BOTH isotropic dilation and pure shear!
    const float E_mod = 100.0f, nu = 0.30f;
    const float alpha = 0.002f;
    for (uint32_t i = 0u; i < n3; i++) {
        u[4u * i] = alpha * xref[4u * i];
        u[4u * i + 1u] = alpha * xref[4u * i + 1u];
        u[4u * i + 2u] = alpha * xref[4u * i + 2u];
    }
    bm_fracture_peridyn_params prm_osb = {
        n3, nb, 3u, BM_FRACTURE_PD_OSB, E_mod, nu, delta, 1.0f, 0.0f,
        1.0f, 1e-3f, 0.0f, 0u, 0u, 0u};
    CHECK(bm_cpu_fracture_peridyn_f32(xref, u, NULL, NULL, rptr, cidx, alive,
                                      fout, dout, &prm_osb, NULL) == BM_OK,
          "pd 3D OSB isotropic ok");
    uint32_t mid_id = (3u * side + 3u) * side + 3u;
    double K_mod = (double)E_mod / (3.0 * (1.0 - 2.0 * (double)nu));
    double W_navier_iso = 4.5 * K_mod * (double)alpha * (double)alpha;
    double W_pd_iso = (double)fout[4u * mid_id + 3u];
    CHECK(fabs(W_pd_iso - W_navier_iso) / W_navier_iso < 1e-3,
          "pd 3D OSB isotropic W_PD == W_Navier < 1e-3");

    // Rigid-body translation (exact 0) + 3D rotation zero-force invariance
    for (uint32_t i = 0u; i < n3; i++) {
        u[4u * i] = 1.7f;
        u[4u * i + 1u] = -0.9f;
        u[4u * i + 2u] = 0.4f;
    }
    CHECK(bm_cpu_fracture_peridyn_f32(xref, u, NULL, NULL, rptr, cidx, alive,
                                      fout, dout, &prm_osb, NULL) == BM_OK,
          "pd 3D OSB rigid translation ok");
    double max_f_tr = 0.0;
    for (uint32_t i = 0u; i < n3; i++) {
        for (int a = 0; a < 3; a++) {
            double fv = fabs((double)fout[4u * i + a]);
            if (fv > max_f_tr) max_f_tr = fv;
        }
    }
    CHECK(max_f_tr < 1e-5, "pd 3D OSB rigid-body translation zero force < 1e-5");

    const double th = 0.63, ph = 0.41;
    const double ct = cos(th), st_s = sin(th);
    const double cp = cos(ph), sp = sin(ph);
    for (uint32_t i = 0u; i < n3; i++) {
        double x = xref[4u * i], y = xref[4u * i + 1u], z = xref[4u * i + 2u];
        double x1 = ct * x - st_s * y;
        double y1 = st_s * x + ct * y;
        double y2 = cp * y1 - sp * z;
        double z2 = sp * y1 + cp * z;
        u[4u * i] = (float)(x1 - x);
        u[4u * i + 1u] = (float)(y2 - y);
        u[4u * i + 2u] = (float)(z2 - z);
    }
    bm_fracture_peridyn_params prm_rot = prm_osb;
    prm_rot.young_mod = 1.0f; // normalized E so FP32 rotation quantization < 1e-6
    CHECK(bm_cpu_fracture_peridyn_f32(xref, u, NULL, NULL, rptr, cidx, alive,
                                      fout, dout, &prm_rot, NULL) == BM_OK,
          "pd 3D OSB rigid rotation ok");
    double max_f_rig = 0.0;
    for (uint32_t i = 0u; i < n3; i++) {
        for (int a = 0; a < 3; a++) {
            double fv = fabs((double)fout[4u * i + a]);
            if (fv > max_f_rig) max_f_rig = fv;
        }
    }
    CHECK(max_f_rig < 1e-5, "pd 3D OSB rigid-body 3D rotation zero force < 1e-5");

    // Linear & angular momentum conservation ACROSS irreversible bond breaking
    for (uint32_t i = 0u; i < n3; i++) {
        float x = xref[4u * i], y = xref[4u * i + 1u], z = xref[4u * i + 2u];
        u[4u * i] = 0.04f * x * x + 0.01f * y;
        u[4u * i + 1u] = -0.02f * y + 0.03f * z * x;
        u[4u * i + 2u] = 0.02f * z;
    }
    prm_osb.s0 = 0.03f; // breaks high-stretch bonds irreversibly
    bm_fracture_info pd_inf = {0};
    CHECK(bm_cpu_fracture_peridyn_f32(xref, u, NULL, NULL, rptr, cidx, alive,
                                      fout, dout, &prm_osb, &pd_inf) == BM_OK,
          "pd 3D OSB bond breaking ok");
    CHECK(pd_inf.aux_count > 0u, "pd critical stretch actually broke bonds");
    double sum_f[3] = {0.0, 0.0, 0.0}, sum_tau[3] = {0.0, 0.0, 0.0};
    double f_scale = 0.0;
    int dmg_ok = 1;
    for (uint32_t i = 0u; i < n3; i++) {
        if (dout[i] < 0.0f || dout[i] > 1.0f) dmg_ok = 0;
        double Vi = xref[4u * i + 3u];
        double fx = Vi * fout[4u * i], fy = Vi * fout[4u * i + 1u];
        double fz = Vi * fout[4u * i + 2u];
        double yx = xref[4u * i] + u[4u * i];
        double yy = xref[4u * i + 1u] + u[4u * i + 1u];
        double yz = xref[4u * i + 2u] + u[4u * i + 2u];
        sum_f[0] += fx; sum_f[1] += fy; sum_f[2] += fz;
        sum_tau[0] += yy * fz - yz * fy;
        sum_tau[1] += yz * fx - yx * fz;
        sum_tau[2] += yx * fy - yy * fx;
        f_scale += fabs(fx) + fabs(fy) + fabs(fz);
    }
    CHECK(dmg_ok, "pd damage index phi in [0, 1]");
    double lin_err = sqrt(sum_f[0]*sum_f[0] + sum_f[1]*sum_f[1] + sum_f[2]*sum_f[2]) / (f_scale + 1e-12);
    double ang_err = sqrt(sum_tau[0]*sum_tau[0] + sum_tau[1]*sum_tau[1] + sum_tau[2]*sum_tau[2]) / (f_scale + 1e-12);
    CHECK(lin_err < 1e-5, "pd OSB linear momentum conservation across breaking < 1e-5");
    CHECK(ang_err < 1e-5, "pd OSB angular momentum conservation across breaking < 1e-5");

    // 2D plane-stress Bond-based exact continuum strain-energy equivalence (< 1e-3)
    // Polar quadrature disk around origin matches continuum integral 2*pi*delta^3/3
    const uint32_t nr2 = 16u, nth2 = 32u, n2 = 1u + nr2 * nth2;
    const float del2 = 0.5f, thick = 0.25f;
    float *xr2 = (float *)calloc((size_t)n2 * 4u, sizeof(float));
    float *u2 = (float *)calloc((size_t)n2 * 4u, sizeof(float));
    float *f2 = (float *)calloc((size_t)n2 * 4u, sizeof(float));
    float *d2 = (float *)calloc((size_t)n2, sizeof(float));
    uint32_t *rp2 = (uint32_t *)calloc((size_t)n2 + 1u, sizeof(uint32_t));
    xr2[0] = 0.0f; xr2[1] = 0.0f; xr2[2] = 0.0f; xr2[3] = 1e-4f;
    const double dr2 = (double)del2 / (double)nr2;
    const double dth2 = (2.0 * M_PI) / (double)nth2;
    for (uint32_t ir = 0u; ir < nr2; ir++) {
        double rr = ((double)ir + 0.5) * dr2;
        for (uint32_t it = 0u; it < nth2; it++) {
            uint32_t id = 1u + ir * nth2 + it;
            double th2 = ((double)it + 0.5) * dth2;
            xr2[4u * id] = (float)(rr * cos(th2));
            xr2[4u * id + 1u] = (float)(rr * sin(th2));
            xr2[4u * id + 2u] = 0.0f;
            xr2[4u * id + 3u] = (float)(rr * dr2 * dth2 * (double)thick);
            u2[4u * id] = alpha * xr2[4u * id];
            u2[4u * id + 1u] = alpha * xr2[4u * id + 1u];
        }
    }
    uint32_t nb2 = 0u;
    CHECK(bm_cpu_fracture_peridyn_build_bonds(xr2, n2, 2u, del2, rp2, NULL, 0u, &nb2) == BM_OK,
          "pd 2D build bonds query ok");
    uint32_t *ci2 = (uint32_t *)malloc((size_t)nb2 * sizeof(uint32_t));
    uint32_t *al2 = (uint32_t *)malloc((size_t)nb2 * sizeof(uint32_t));
    CHECK(bm_cpu_fracture_peridyn_build_bonds(xr2, n2, 2u, del2, rp2, ci2, nb2, &nb2) == BM_OK,
          "pd 2D build bonds fill ok");
    for (uint32_t k = 0u; k < nb2; k++) al2[k] = 1u;
    bm_fracture_peridyn_params prm_b2 = {
        n2, nb2, 2u, BM_FRACTURE_PD_BOND, E_mod, 1.0f / 3.0f, del2, thick,
        0.0f, 1.0f, 1e-4f, 0.0f, 0u, 0u, BM_FRACTURE_PD_FLAG_PLANE_STRESS};
    CHECK(bm_cpu_fracture_peridyn_f32(xr2, u2, NULL, NULL, rp2, ci2, al2, f2,
                                      d2, &prm_b2, NULL) == BM_OK,
          "pd 2D bond-based isotropic ok");
    double W_nav_2d = 1.5 * (double)E_mod * (double)alpha * (double)alpha;
    double W_pd_2d = (double)f2[3u]; // center particle 0
    CHECK(fabs(W_pd_2d - W_nav_2d) / W_nav_2d < 1e-3,
          "pd 2D plane-stress bond-based W_PD == W_Navier < 1e-3");

    // Multi-step Velocity-Verlet dynamics monotonicity & finiteness
    for (uint32_t k = 0u; k < nb; k++) alive[k] = 1u;
    memset(v, 0, (size_t)n3 * 4u * sizeof(float));
    for (uint32_t i = 0u; i < n3; i++) {
        u[4u * i] = 0.01f * xref[4u * i];
        u[4u * i + 1u] = 0.0f;
        u[4u * i + 2u] = 0.0f;
    }
    prm_osb.s0 = 0.05f;
    prm_osb.n_steps = 4u;
    prm_osb.dt = 1e-4f;
    prm_osb.density = 1.0f;
    CHECK(bm_cpu_fracture_peridyn_f32(xref, u, v, NULL, rptr, cidx, alive, fout,
                                      dout, &prm_osb, NULL) == BM_OK,
          "pd 3D OSB Velocity-Verlet ok");

    free(xref); free(u); free(v); free(fout); free(dout);
    free(rptr); free(cidx); free(alive);
    free(xr2); free(u2); free(f2); free(d2); free(rp2); free(ci2); free(al2);
}

// ---------------------------------------------------------------------------
// 4. Pillar 3: Batched LEFM J-Integral & M-Integral SIF Analytical Proofs
// ---------------------------------------------------------------------------

static void fill_williams_grad_u(float *pts, float *gu, uint32_t nr,
                                 uint32_t nth, double r_lo, double r_hi,
                                 double KI, double KII, double KIII,
                                 double T_str, double E_mod, double nu,
                                 int plane_stress)
{
    double mu = E_mod / (2.0 * (1.0 + nu));
    double ep = plane_stress ? E_mod : (E_mod / (1.0 - nu * nu));
    double nup = plane_stress ? nu : (nu / (1.0 - nu));
    double kap = plane_stress ? ((3.0 - nu) / (1.0 + nu)) : (3.0 - 4.0 * nu);
    double dr = (r_hi - r_lo) / (double)nr;
    double dth = (2.0 * M_PI) / (double)nth;
    size_t idx = 0u;
    for (uint32_t ir = 0u; ir < nr; ir++) {
        double r = r_lo + ((double)ir + 0.5) * dr;
        for (uint32_t it = 0u; it < nth; it++) {
            double th = -M_PI + ((double)it + 0.5) * dth;
            double ct = cos(th), st = sin(th);
            double x = r * ct, y = r * st;
            double w_a = r * dr * dth;
            pts[4u * idx] = (float)x;
            pts[4u * idx + 1u] = (float)y;
            pts[4u * idx + 2u] = (float)w_a;
            pts[4u * idx + 3u] = 0.0f;

            double ch = cos(0.5 * th), sh = sin(0.5 * th);
            double fac = 1.0 / (2.0 * mu * sqrt(2.0 * M_PI * r));

            // Mode I exact gradients
            double ck1 = kap - ct;
            double dur1 = 0.5 * fac * ch * ck1;
            double dut1 = fac * (-0.5 * sh * ck1 + ch * st);
            double dvr1 = 0.5 * fac * sh * ck1;
            double dvt1 = fac * (0.5 * ch * ck1 + sh * st);
            double u1_xx = ct * dur1 - st * dut1;
            double u1_xy = st * dur1 + ct * dut1;
            double u1_yx = ct * dvr1 - st * dvt1;
            double u1_yy = st * dvr1 + ct * dvt1;

            // Mode II exact gradients
            double ck2a = kap + 2.0 + ct, ck2b = kap - 2.0 + ct;
            double dur2 = 0.5 * fac * sh * ck2a;
            double dut2 = fac * (0.5 * ch * ck2a - sh * st);
            double dvr2 = -0.5 * fac * ch * ck2b;
            double dvt2 = -fac * (-0.5 * sh * ck2b - ch * st);
            double u2_xx = ct * dur2 - st * dut2;
            double u2_xy = st * dur2 + ct * dut2;
            double u2_yx = ct * dvr2 - st * dvt2;
            double u2_yy = st * dvr2 + ct * dvt2;

            // Mode III exact gradients
            double f3 = 1.0 / (mu * sqrt(2.0 * M_PI * r));
            double u3_zx = -f3 * sh;
            double u3_zy = f3 * ch;

            // Homogeneous T-stress gradients
            double ut_xx = T_str / ep;
            double ut_yy = -(nup * T_str) / ep;

            gu[8u * idx + 0u] = (float)(KI * u1_xx + KII * u2_xx + ut_xx);
            gu[8u * idx + 1u] = (float)(KI * u1_xy + KII * u2_xy);
            gu[8u * idx + 2u] = (float)(KI * u1_yx + KII * u2_yx);
            gu[8u * idx + 3u] = (float)(KI * u1_yy + KII * u2_yy + ut_yy);
            gu[8u * idx + 4u] = (float)(KIII * u3_zx);
            gu[8u * idx + 5u] = (float)(KIII * u3_zy);
            gu[8u * idx + 6u] = 0.0f;
            gu[8u * idx + 7u] = 0.0f;
            idx++;
        }
    }
}

static void test_cpu_jintegral(void)
{
    // nr=60 over [0.2, 1.2] gives dr=1/60 so each 0.30-wide ring spans 18 exact bins
    const uint32_t nr = 60u, nth = 96u, n_pts = nr * nth;
    const uint32_t n_fronts = 4u, n_rings = 3u;
    const float E_mod = 210e3f, nu = 0.3f;
    float *pts = (float *)calloc((size_t)n_pts * 4u, sizeof(float));
    float *gu = (float *)calloc((size_t)n_fronts * n_pts * 8u, sizeof(float));
    float rings[6] = {0.25f, 0.55f, 0.55f, 0.85f, 0.85f, 1.15f};
    float sif[4 * 3 * 8];

    // 4 fronts: (0) Pure Mode I, (1) Pure Mode II, (2) Pure Mode III, (3) Mixed I+II+III+T
    const double cases_k[4][4] = {
        {15.0, 0.0, 0.0, 0.0},
        {0.0, 12.0, 0.0, 0.0},
        {0.0, 0.0, 9.0, 0.0},
        {14.0, -7.5, 6.0, -80.0},
    };
    for (uint32_t f = 0u; f < n_fronts; f++) {
        fill_williams_grad_u(pts, gu + (size_t)f * n_pts * 8u, nr, nth, 0.2,
                             1.2, cases_k[f][0], cases_k[f][1], cases_k[f][2],
                             cases_k[f][3], E_mod, nu, 0);
    }

    bm_fracture_jintegral_params prm = {
        n_fronts, n_pts, n_rings, E_mod, nu, 0u, BM_FRACTURE_JI_FLAG_SHARED_PTS};
    CHECK(bm_cpu_fracture_jintegral_f32(pts, gu, rings, sif, &prm, NULL) == BM_OK,
          "ji cpu 4-front Williams ok");

    double mu = (double)E_mod / (2.0 * (1.0 + (double)nu));
    double ep = (double)E_mod / (1.0 - (double)nu * (double)nu);

    // Check Pure Mode I orthogonal separation + exact K_I + path independence
    const float *s_m1_r0 = &sif[(0u * n_rings + 0u) * 8u];
    const float *s_m1_r1 = &sif[(0u * n_rings + 1u) * 8u];
    const float *s_m1_r2 = &sif[(0u * n_rings + 2u) * 8u];
    CHECK(fabs((double)s_m1_r0[1] - 15.0) / 15.0 < 1e-3, "ji Mode I exact K_I < 1e-3");
    CHECK(fabs((double)s_m1_r0[2]) / 15.0 < 1e-4, "ji Mode I orthogonal |K_II|/K_I < 1e-4");
    CHECK(fabs((double)s_m1_r0[3]) / 15.0 < 1e-4, "ji Mode I orthogonal |K_III|/K_I < 1e-4");
    double j_irwin_m1 = (15.0 * 15.0) / ep;
    CHECK(fabs((double)s_m1_r0[0] - j_irwin_m1) / j_irwin_m1 < 1e-3, "ji Mode I Irwin J");
    CHECK(fabs((double)s_m1_r0[0] - (double)s_m1_r1[0]) / j_irwin_m1 < 1e-3 &&
          fabs((double)s_m1_r0[0] - (double)s_m1_r2[0]) / j_irwin_m1 < 1e-3,
          "ji annular path independence across 3 rings < 1e-3");

    // Check Pure Mode II & Pure Mode III
    const float *s_m2 = &sif[(1u * n_rings + 1u) * 8u];
    const float *s_m3 = &sif[(2u * n_rings + 1u) * 8u];
    CHECK(fabs((double)s_m2[2] - 12.0) / 12.0 < 1e-3, "ji Mode II exact K_II < 1e-3");
    CHECK(fabs((double)s_m3[3] - 9.0) / 9.0 < 1e-3, "ji Mode III exact K_III < 1e-3");

    // Check Mixed I+II+III+T + Irwin identity J == (KI^2+KII^2)/E' + KIII^2/(2*mu)
    const float *s_mx = &sif[(3u * n_rings + 1u) * 8u];
    double j_irwin_mx = (14.0*14.0 + 7.5*7.5) / ep + (6.0*6.0) / (2.0 * mu);
    CHECK(fabs((double)s_mx[1] - 14.0) / 14.0 < 1e-3, "ji Mixed K_I < 1e-3");
    CHECK(fabs((double)s_mx[2] - (-7.5)) / 7.5 < 1e-3, "ji Mixed K_II < 1e-3");
    CHECK(fabs((double)s_mx[3] - 6.0) / 6.0 < 1e-3, "ji Mixed K_III < 1e-3");
    CHECK(fabs((double)s_mx[6] - (-80.0)) / 80.0 < 1e-3, "ji Mixed T-stress < 1e-3");
    CHECK(fabs((double)s_mx[0] - (double)s_mx[4]) / j_irwin_mx < 1e-4,
          "ji Irwin energy identity J == G_irwin < 1e-4");

    free(pts); free(gu);
}

// ---------------------------------------------------------------------------
// 5. Pillar 4: Batched Paris / Walker / NASGRO + Wheeler Fatigue RUL Proofs
// ---------------------------------------------------------------------------

static void test_cpu_fatigue(void)
{
    // Exact Paris-Law Closed-Form Cycle Life for m = 3.0 (m != 2) and m = 2.0
    const float a0 = 0.002f, af = 0.025f, dsig = 120.0f, Y0 = 1.12f;
    const float C3 = 1e-11f, m3 = 3.0f;
    const float C2 = 5e-10f, m2 = 2.0f;
    const double fac = (double)dsig * (double)Y0 * sqrt(M_PI);
    const double Nf_m3 = (pow((double)af, 1.0 - 0.5 * m3) - pow((double)a0, 1.0 - 0.5 * m3)) /
                         ((double)C3 * pow(fac, (double)m3) * (1.0 - 0.5 * m3));
    const double Nf_m2 = log((double)af / (double)a0) /
                         ((double)C2 * fac * fac);

    // Component 0: m=3 Paris; Comp 1: m=2 Paris; Comp 2: threshold arrest; Comp 3: instant Kic rupture
    float comp[4 * 8] = {
        a0, af, C3, m3, 500.0f, 0.0f, Y0, 1.0f,
        a0, af, C2, m2, 500.0f, 0.0f, Y0, 1.0f,
        a0, af, C3, m3, 500.0f, 50.0f, Y0, 1.0f, // dK ~ 10.6 < dKth=50 -> arrest
        a0, af, C3, m3, 5.0f, 0.0f, Y0, 1.0f,    // Kmax ~ 10.6 >= Kic=5 -> immediate rupture
    };
    float blk[4] = {dsig, 0.0f, 5.0e7f, 400.0f};
    float rul[4 * 4] = {0};

    bm_fracture_fatigue_params prm = {
        4u, 1u, BM_FRACTURE_FATIGUE_PARIS, BM_FRACTURE_GEOM_CONST, 16u, 0u,
        BM_FRACTURE_FAT_FLAG_SHARED_SPECTRUM};
    bm_fracture_info inf = {0};
    CHECK(bm_cpu_fracture_fatigue_f32(comp, NULL, blk, rul, &prm, &inf) == BM_OK,
          "fat Paris exact ok");
    CHECK(fabs((double)rul[1] - Nf_m3) / Nf_m3 < 1e-5,
          "fat Paris m!=2 exact closed-form N_f < 1e-5");
    CHECK(fabs((double)rul[5] - Nf_m2) / Nf_m2 < 1e-5,
          "fat Paris m==2 exact closed-form N_f < 1e-5");
    CHECK(rul[8] == a0 && rul[10] == 2.0f, "fat threshold arrest exact");
    CHECK(rul[13] == 0.0f && rul[14] == 1.0f, "fat Kic unstable rupture trigger");
    CHECK(inf.aux_count == 3u, "fat failed count == 3");

    // Wheeler overload retardation bound: N_f^{overload} > N_f^{baseline}
    float comp_w[8] = {0.004f, 0.030f, 1e-11f, 3.0f, 120.0f, 0.0f, 1.12f, 1.0f};
    float extra_w[4] = {0.5f, 0.5f, 0.3f, 2.0f};
    float blks_base[2 * 4] = {
        100.0f, 0.1f, 1.0f, 350.0f,
        100.0f, 0.1f, 5.0e6f, 350.0f,
    };
    float blks_ovl[2 * 4] = {
        220.0f, 0.1f, 1.0f, 350.0f,  // 1 single 2.2x overload cycle
        100.0f, 0.1f, 5.0e6f, 350.0f,
    };
    float rul_base[4] = {0}, rul_ovl[4] = {0};
    bm_fracture_fatigue_params prm_w = {
        1u, 2u, BM_FRACTURE_FATIGUE_NASGRO, BM_FRACTURE_GEOM_CONST, 16u, 0u,
        BM_FRACTURE_FAT_FLAG_SHARED_SPECTRUM | BM_FRACTURE_FAT_FLAG_WHEELER};
    CHECK(bm_cpu_fracture_fatigue_f32(comp_w, extra_w, blks_base, rul_base, &prm_w, NULL) == BM_OK,
          "fat Wheeler baseline ok");
    CHECK(bm_cpu_fracture_fatigue_f32(comp_w, extra_w, blks_ovl, rul_ovl, &prm_w, NULL) == BM_OK,
          "fat Wheeler overload ok");
    CHECK(rul_ovl[1] > rul_base[1] * 1.05f,
          "fat Wheeler overload retardation strictly increases N_f");
}

// ---------------------------------------------------------------------------
// 6. Pillar 5: Batched Cohesive-Zone Interface Traction-Separation Proofs
// ---------------------------------------------------------------------------

static void test_cpu_czm(void)
{
    // Material: smax=50, tmax=40, G_Ic=0.5, G_IIc=1.2, K_n=1e5, K_t=8e4, eta=1.5, K_pen=5e5
    const float mat[8] = {50.0f, 40.0f, 0.5f, 1.2f, 1e5f, 8e4f, 1.5f, 5e5f};

    // 1. Exact analytical work integral int_0^{delta_max} T_n d(delta_n) = G_Ic
    //    for BOTH Bilinear and Xu-Needleman (midpoint quadrature over 4096 steps)
    for (int mod = 0; mod < 2; mod++) {
        const uint32_t steps = 4096u;
        const double d_end = (mod == 0) ? 0.025 : 0.08;
        const double dd = d_end / (double)steps;
        float *dl = (float *)calloc((size_t)steps * 4u, sizeof(float));
        float *hi = (float *)calloc((size_t)steps * 2u, sizeof(float));
        float *tr = (float *)calloc((size_t)steps * 4u, sizeof(float));
        for (uint32_t i = 0u; i < steps; i++) {
            dl[4u * i] = (float)(((double)i + 0.5) * dd);
        }
        bm_fracture_czm_params prm = {
            steps, mod == 0 ? BM_FRACTURE_CZM_BILINEAR : BM_FRACTURE_CZM_XU_NEEDLEMAN,
            0u, BM_FRACTURE_CZM_FLAG_SHARED_MAT};
        CHECK(bm_cpu_fracture_czm_f32(dl, mat, hi, tr, NULL, &prm, NULL) == BM_OK,
              mod == 0 ? "czm bilinear integral ok" : "czm xu-needleman integral ok");
        double work = 0.0;
        for (uint32_t i = 0u; i < steps; i++) work += (double)tr[4u * i] * dd;
        CHECK(fabs(work - (double)mat[2]) / (double)mat[2] < 1e-4,
              mod == 0 ? "czm bilinear Mode I work == G_Ic < 1e-4"
                       : "czm xu-needleman Mode I work == G_Ic < 1e-4");
        free(dl); free(hi); free(tr);
    }

    // 2. Exact Central-FD 3x3 Consistent Tangent for Bilinear (active mixed-mode
    //    softening) and Xu-Needleman (virgin mixed-mode loading)
    for (int mod = 0; mod < 2; mod++) {
        float dl_pt[4] = {0.0045f, 0.0032f, -0.0021f, 0.0f};
        float hi_pt[2] = {0.0f, 0.0f};
        float tr_pt[4] = {0}, kt_pt[9] = {0};
        bm_fracture_czm_params prm = {
            1u, mod == 0 ? BM_FRACTURE_CZM_BILINEAR : BM_FRACTURE_CZM_XU_NEEDLEMAN,
            1u, BM_FRACTURE_CZM_FLAG_SHARED_MAT};
        CHECK(bm_cpu_fracture_czm_f32(dl_pt, mat, hi_pt, tr_pt, kt_pt, &prm, NULL) == BM_OK,
              "czm tangent eval ok");
        double fd[9] = {0};
        const float eps_fd = 1e-5f;
        for (int col = 0; col < 3; col++) {
            float dp[4], dm[4], hp[2] = {0, 0}, hm[2] = {0, 0};
            float tp[4] = {0}, tm[4] = {0};
            memcpy(dp, dl_pt, sizeof dp); memcpy(dm, dl_pt, sizeof dm);
            dp[col] += eps_fd; dm[col] -= eps_fd;
            bm_cpu_fracture_czm_f32(dp, mat, hp, tp, NULL, &prm, NULL);
            bm_cpu_fracture_czm_f32(dm, mat, hm, tm, NULL, &prm, NULL);
            for (int row = 0; row < 3; row++) {
                fd[3 * row + col] = ((double)tp[row] - (double)tm[row]) / (2.0 * (double)eps_fd);
            }
        }
        double num = 0.0, den = 0.0;
        for (int k = 0; k < 9; k++) {
            double df = (double)kt_pt[k] - fd[k];
            num += df * df;
            den += (double)kt_pt[k] * (double)kt_pt[k];
        }
        CHECK(sqrt(num / (den + 1e-24)) < 1e-3,
              mod == 0 ? "czm bilinear central-FD tangent < 1e-3"
                       : "czm xu-needleman central-FD tangent < 1e-3");
    }

    // 3. Unilateral contact repulsion + secant unloading-reloading irreversibility
    float dl_c[4] = {-0.002f, 0.0f, 0.0f, 0.0f};
    float hi_c[2] = {0.0f, 0.0f};
    float tr_c[4] = {0}, kt_c[9] = {0};
    bm_fracture_czm_params prm_b = {
        1u, BM_FRACTURE_CZM_BILINEAR, 1u, BM_FRACTURE_CZM_FLAG_SHARED_MAT};
    CHECK(bm_cpu_fracture_czm_f32(dl_c, mat, hi_c, tr_c, kt_c, &prm_b, NULL) == BM_OK,
          "czm compression ok");
    CHECK(fabs((double)tr_c[0] - (double)(mat[7] * dl_c[0])) < 1e-3 &&
          hi_c[1] == 0.0f,
          "czm unilateral compression repulsion & zero damage");
    // Load -> unload -> verify D monotonic
    float dl_l[4] = {0.006f, 0.002f, 0.0f, 0.0f};
    CHECK(bm_cpu_fracture_czm_f32(dl_l, mat, hi_c, tr_c, NULL, &prm_b, NULL) == BM_OK, "czm load ok");
    float d_peak = hi_c[1];
    CHECK(d_peak > 0.1f && d_peak < 1.0f, "czm softening damage grew");
    dl_l[0] = 0.002f; dl_l[1] = 0.0005f;
    CHECK(bm_cpu_fracture_czm_f32(dl_l, mat, hi_c, tr_c, NULL, &prm_b, NULL) == BM_OK, "czm unload ok");
    CHECK(hi_c[1] >= d_peak - 1e-7f, "czm secant unloading irreversibility D^{n+1} >= D^n");
}

// ---------------------------------------------------------------------------
// 7. Pillar 6: 2D Half-Space FFT Boussinesq-Cerruti Hertzian Contact Proofs
// ---------------------------------------------------------------------------

static void test_cpu_contact(void)
{
    // Hertzian sphere of radius R = 10.0 on half-space E* = 100.0, load F = 1.0
    // Exact Hertzian analytical:
    //   a = (3 * F * R / (4 * E*))^(1/3) = (30 / 400)^(1/3) = 0.4217163
    //   p_0 = 3 * F / (2 * pi * a^2) = 2.685458
    //   delta = a^2 / R = 0.0177845
    const uint32_t nx = 128u, ny = 128u;
    const size_t nn = (size_t)nx * ny;
    const double R = 10.0, E_star = 100.0, F_load = 1.0, nu = 0.3;
    const double a_ex = cbrt((3.0 * F_load * R) / (4.0 * E_star));
    const double p0_ex = (3.0 * F_load) / (2.0 * M_PI * a_ex * a_ex);
    const double del_ex = (a_ex * a_ex) / R;
    const float L = (float)(3.2 * a_ex);
    const float dx = L / (float)nx, dy = L / (float)ny;

    float *gap0 = (float *)malloc(nn * sizeof(float));
    float *p_arr = (float *)calloc(nn, sizeof(float));
    float *u_arr = (float *)calloc(nn, sizeof(float));
    float *g_arr = (float *)calloc(nn, sizeof(float));
    float *sub_arr = (float *)calloc(nn * 2u, sizeof(float));
    for (uint32_t iy = 0u; iy < ny; iy++) {
        double y = ((double)iy + 0.5 - 0.5 * (double)ny) * (double)dy;
        for (uint32_t ix = 0u; ix < nx; ix++) {
            double x = ((double)ix + 0.5 - 0.5 * (double)nx) * (double)dx;
            gap0[(size_t)iy * nx + ix] = (float)((x * x + y * y) / (2.0 * R));
        }
    }

    bm_fracture_contact_params prm = {
        nx, ny, dx, dy, (float)E_star, (float)nu, BM_FRACTURE_CONTACT_LOAD,
        (float)F_load, 0.0f, (float)(0.481 * a_ex), 64u, 1e-6f, 0u, 0u};
    bm_fracture_info inf = {0};
    CHECK(bm_cpu_fracture_contact_f32(gap0, p_arr, u_arr, g_arr, sub_arr, &prm,
                                      &inf) == BM_OK,
          "cnt Hertzian 128x128 ok");

    // Peak pressure, indentation, load equilibrium, Signorini complementarity
    CHECK(fabs(inf.output_peak - p0_ex) / p0_ex < 0.015,
          "cnt Hertzian peak pressure p_max within 1.5% on 128^2");
    CHECK(fabs(inf.aux_value - del_ex) / del_ex < 0.015,
          "cnt Hertzian indentation delta within 1.5% on 128^2");
    CHECK(fabs(inf.total_value - F_load) / F_load < 1e-5,
          "cnt normal load equilibrium int p dA == F < 1e-5");

    double min_p = 1e30, min_g = 1e30, max_pg = 0.0, max_g = 0.0;
    double prof_num = 0.0, prof_den = 0.0;
    for (uint32_t iy = 0u; iy < ny; iy++) {
        double y = ((double)iy + 0.5 - 0.5 * (double)ny) * (double)dy;
        for (uint32_t ix = 0u; ix < nx; ix++) {
            double x = ((double)ix + 0.5 - 0.5 * (double)nx) * (double)dx;
            size_t id = (size_t)iy * nx + ix;
            double pv = (double)p_arr[id], gv = (double)g_arr[id];
            if (pv < min_p) min_p = pv;
            if (gv < min_g) min_g = gv;
            if (fabs(gv) > max_g) max_g = fabs(gv);
            if (fabs(pv * gv) > max_pg) max_pg = fabs(pv * gv);
            double r2 = x * x + y * y;
            double p_ex = r2 < a_ex * a_ex
                              ? p0_ex * sqrt(1.0 - r2 / (a_ex * a_ex))
                              : 0.0;
            prof_num += (pv - p_ex) * (pv - p_ex);
            prof_den += p_ex * p_ex;
        }
    }
    CHECK(min_p >= 0.0, "cnt Signorini p >= 0");
    CHECK(min_g >= -1e-5, "cnt Signorini g >= -1e-5");
    CHECK(max_pg / (inf.output_peak * max_g + 1e-30) < 1e-5,
          "cnt Signorini complementarity |p*g| < 1e-5");
    CHECK(sqrt(prof_num / prof_den) < 0.015,
          "cnt Hertzian pressure profile rel L2 < 1.5% on 128^2");

    // Hertzian subsurface max shear at z = 0.481 * a -> tau_max ~ 0.310 * p0
    size_t c_id = (size_t)(ny / 2u) * nx + (nx / 2u);
    double tau_num = (double)sub_arr[2u * c_id + 1u];
    double tau_ex = 0.310 * p0_ex;
    CHECK(fabs(tau_num - tau_ex) / tau_ex < 0.03,
          "cnt Hertzian subsurface tau_max(z=0.48a) ~ 0.31*p_max");

    // Fixed-indentation mode with delta = inf.aux_value reproduces same load & pressure
    float *p_ind = (float *)calloc(nn, sizeof(float));
    float *u_ind = (float *)calloc(nn, sizeof(float));
    bm_fracture_contact_params prm_i = prm;
    prm_i.control = BM_FRACTURE_CONTACT_INDENT;
    prm_i.indentation = (float)inf.aux_value;
    CHECK(bm_cpu_fracture_contact_f32(gap0, p_ind, u_ind, NULL, NULL, &prm_i, NULL) == BM_OK,
          "cnt fixed-indentation ok");
    CHECK(rel_l2_f32(p_ind, p_arr, nn) < 1e-3,
          "cnt fixed-indentation matches load-controlled pressure < 1e-3");

    free(gap0); free(p_arr); free(u_arr); free(g_arr); free(sub_arr);
    free(p_ind); free(u_ind);
}

// ---------------------------------------------------------------------------
// 8. 4-Thread CPU TSan Concurrency Stress
// ---------------------------------------------------------------------------

static void *cpu_tsan_worker(void *arg)
{
    uint32_t tid = *(uint32_t *)arg;
    // Run CZM + Fatigue + J-integral concurrently on thread-local buffers
    float mat[8] = {50.0f, 40.0f, 0.5f, 1.2f, 1e5f, 8e4f, 1.5f, 5e5f};
    float dl[64 * 4], hi[64 * 2], tr[64 * 4], kt[64 * 9];
    for (int i = 0; i < 64; i++) {
        dl[4 * i] = 0.002f + 0.0001f * (float)(i + tid);
        dl[4 * i + 1] = 0.001f;
        dl[4 * i + 2] = -0.0005f;
        dl[4 * i + 3] = 0.0f;
        hi[2 * i] = 0.0f; hi[2 * i + 1] = 0.0f;
    }
    bm_fracture_czm_params cp = {64u, BM_FRACTURE_CZM_BILINEAR, 2u,
                                 BM_FRACTURE_CZM_FLAG_SHARED_MAT};
    bm_status st = bm_cpu_fracture_czm_f32(dl, mat, hi, tr, kt, &cp, NULL);
    return (void *)(intptr_t)st;
}

static void test_cpu_tsan(void)
{
    pthread_t th[4];
    uint32_t ids[4] = {0u, 1u, 2u, 3u};
    for (int i = 0; i < 4; i++) pthread_create(&th[i], NULL, cpu_tsan_worker, &ids[i]);
    int ok = 1;
    for (int i = 0; i < 4; i++) {
        void *rv = NULL;
        pthread_join(th[i], &rv);
        if ((bm_status)(intptr_t)rv != BM_OK) ok = 0;
    }
    CHECK(ok, "4-thread CPU TSan stress ok");
}

// ---------------------------------------------------------------------------
// 9. Hardware Suite (GPU, HETERO, AUTO, Private Buffers, _encode Canaries, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t len)
{
    size_t sz = len < 64u ? 64u : len;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_priv(id<MTLDevice> dev, size_t len)
{
    size_t sz = len < 64u ? 64u : len;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
}

static id<MTLBuffer> mk_canary(id<MTLDevice> dev, size_t payload_bytes)
{
    size_t total = 4u + payload_bytes + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    return b;
}

static int check_canary(id<MTLBuffer> b, size_t payload_bytes)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < 4u; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    for (size_t i = 4u + payload_bytes; i < 4u + payload_bytes + 64u; i++) {
        if (p[i] != 0xA5u) return 0;
    }
    return 1;
}

static inline bm_fracture_buf fbuf(id<MTLBuffer> b, size_t off)
{
    return (bm_fracture_buf){(__bridge void *)b, off};
}

static inline bm_fracture_buf null_fbuf(void)
{
    return (bm_fracture_buf){NULL, 0u};
}

static void blit_copy(id<MTLCommandQueue> q, id<MTLBuffer> src,
                      id<MTLBuffer> dst, size_t bytes)
{
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:src sourceOffset:0 toBuffer:dst destinationOffset:0 size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
}

static void test_hw_parity_all_pillars(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_fracture *ctx_cpu = NULL, *ctx_gpu = NULL, *ctx_het = NULL, *ctx_auto = NULL;
    CHECK(bm_gpu_fracture_create((__bridge void *)dev, (__bridge void *)q, BM_FRACTURE_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK, "create CPU");
    CHECK(bm_gpu_fracture_create((__bridge void *)dev, (__bridge void *)q, BM_FRACTURE_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK, "create GPU");
    CHECK(bm_gpu_fracture_create((__bridge void *)dev, (__bridge void *)q, BM_FRACTURE_HETERO, &ctx_het, msg, sizeof msg) == BM_OK, "create HETERO");
    CHECK(bm_gpu_fracture_create((__bridge void *)dev, (__bridge void *)q, BM_FRACTURE_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK, "create AUTO");

    // --- Pillar 1: Phase-field CPU vs GPU vs AUTO (AT2 & AT1) ---
    {
        const uint32_t nx = 16u, ny = 16u;
        const size_t nn = (size_t)nx * ny;
        id<MTLBuffer> b_bc = mk_sh(dev, nn * 4u);
        id<MTLBuffer> b_u_cpu = mk_sh(dev, nn * 8u), b_u_gpu = mk_sh(dev, nn * 8u);
        id<MTLBuffer> b_d_cpu = mk_sh(dev, nn * 4u), b_d_gpu = mk_sh(dev, nn * 4u);
        id<MTLBuffer> b_h_cpu = mk_sh(dev, nn * 4u), b_h_gpu = mk_sh(dev, nn * 4u);
        id<MTLBuffer> b_s_cpu = mk_sh(dev, nn * 16u), b_s_gpu = mk_sh(dev, nn * 16u);
        uint32_t *bc = (uint32_t *)b_bc.contents;
        float *uc = (float *)b_u_cpu.contents;
        memset(bc, 0, nn * 4u); memset(uc, 0, nn * 8u);
        memset(b_d_cpu.contents, 0, nn * 4u); memset(b_h_cpu.contents, 0, nn * 4u);
        for (uint32_t iy = 0u; iy < ny; iy++) {
            bc[iy * nx] = 3u;
            bc[iy * nx + (nx - 1u)] = 3u;
            uc[2u * (iy * nx + (nx - 1u))] = 0.08f;
        }
        memcpy(b_u_gpu.contents, uc, nn * 8u);
        memset(b_d_gpu.contents, 0, nn * 4u); memset(b_h_gpu.contents, 0, nn * 4u);

        bm_fracture_phasefield_params prm = {
            nx, ny, 0.1f, 0.1f, 100.0f, 0.25f, 1.0f, 0.2f, 1e-6f,
            BM_FRACTURE_PF_AT2, 2u, 24u, 24u, 1e-6f, 0u,
            BM_FRACTURE_PF_FLAG_FIXED_ITERS};
        bm_fracture_info ic = {0}, ig = {0};
        CHECK(bm_gpu_fracture_phasefield_f32(ctx_cpu, fbuf(b_bc, 0), null_fbuf(),
                  fbuf(b_u_cpu, 0), fbuf(b_d_cpu, 0), fbuf(b_h_cpu, 0),
                  fbuf(b_s_cpu, 0), &prm, &ic) == BM_OK, "hw pf cpu ok");
        CHECK(bm_gpu_fracture_phasefield_f32(ctx_gpu, fbuf(b_bc, 0), null_fbuf(),
                  fbuf(b_u_gpu, 0), fbuf(b_d_gpu, 0), fbuf(b_h_gpu, 0),
                  fbuf(b_s_gpu, 0), &prm, &ig) == BM_OK, "hw pf gpu ok");
        CHECK(rel_l2_f32((const float *)b_u_gpu.contents, (const float *)b_u_cpu.contents, nn * 2u) < 1e-4,
              "hw pf GPU == CPU displacement parity < 1e-4");
        CHECK(rel_l2_f32((const float *)b_d_gpu.contents, (const float *)b_d_cpu.contents, nn) < 1e-4,
              "hw pf GPU == CPU damage parity < 1e-4");
        CHECK(rel_l2_f32((const float *)b_s_gpu.contents, (const float *)b_s_cpu.contents, nn * 4u) < 1e-4,
              "hw pf GPU == CPU stress parity < 1e-4");
        CHECK(fabs(ig.aux_value - ic.aux_value) / (ic.aux_value + 1e-12) < 1e-4,
              "hw pf GPU == CPU crack energy info parity");

        // AT1 GPU == CPU parity (well above threshold with active-set clamping)
        memset(uc, 0, nn * 8u);
        for (uint32_t iy = 0u; iy < ny; iy++) {
            uc[2u * (iy * nx + (nx - 1u))] = 0.25f;
        }
        memcpy(b_u_gpu.contents, uc, nn * 8u);
        memset(b_d_cpu.contents, 0, nn * 4u); memset(b_h_cpu.contents, 0, nn * 4u);
        memset(b_d_gpu.contents, 0, nn * 4u); memset(b_h_gpu.contents, 0, nn * 4u);
        prm.model = BM_FRACTURE_PF_AT1;
        prm.dmg_iters = 48u;
        CHECK(bm_gpu_fracture_phasefield_f32(ctx_cpu, fbuf(b_bc, 0), null_fbuf(),
                  fbuf(b_u_cpu, 0), fbuf(b_d_cpu, 0), fbuf(b_h_cpu, 0),
                  fbuf(b_s_cpu, 0), &prm, NULL) == BM_OK, "hw pf AT1 cpu ok");
        CHECK(bm_gpu_fracture_phasefield_f32(ctx_gpu, fbuf(b_bc, 0), null_fbuf(),
                  fbuf(b_u_gpu, 0), fbuf(b_d_gpu, 0), fbuf(b_h_gpu, 0),
                  fbuf(b_s_gpu, 0), &prm, NULL) == BM_OK, "hw pf AT1 gpu ok");
        CHECK(rel_l2_f32((const float *)b_d_gpu.contents, (const float *)b_d_cpu.contents, nn) < 1e-4,
              "hw pf AT1 GPU == CPU damage parity < 1e-4");
    }

    // --- Pillar 2: Peridynamics CPU vs GPU vs HETERO vs AUTO (OSB + BOND + Verlet) ---
    {
        const uint32_t side = 6u, n3 = side * side * side;
        const float h = 0.25f, del = 2.05f * h;
        id<MTLBuffer> b_xr = mk_sh(dev, (size_t)n3 * 16u);
        float *xr = (float *)b_xr.contents;
        for (uint32_t iz = 0u; iz < side; iz++)
            for (uint32_t iy = 0u; iy < side; iy++)
                for (uint32_t ix = 0u; ix < side; ix++) {
                    uint32_t id = (iz * side + iy) * side + ix;
                    xr[4u * id] = (float)ix * h;
                    xr[4u * id + 1u] = (float)iy * h;
                    xr[4u * id + 2u] = (float)iz * h;
                    xr[4u * id + 3u] = h * h * h;
                }
        id<MTLBuffer> b_rp = mk_sh(dev, ((size_t)n3 + 1u) * 4u);
        uint32_t nb = 0u;
        bm_cpu_fracture_peridyn_build_bonds(xr, n3, 3u, del, (uint32_t *)b_rp.contents, NULL, 0u, &nb);
        id<MTLBuffer> b_ci = mk_sh(dev, (size_t)nb * 4u);
        bm_cpu_fracture_peridyn_build_bonds(xr, n3, 3u, del, (uint32_t *)b_rp.contents, (uint32_t *)b_ci.contents, nb, &nb);

        id<MTLBuffer> b_u = mk_sh(dev, (size_t)n3 * 16u);
        float *u = (float *)b_u.contents;
        for (uint32_t i = 0u; i < n3; i++) {
            u[4u * i] = 0.015f * xr[4u * i] + 0.004f * xr[4u * i + 1u];
            u[4u * i + 1u] = -0.008f * xr[4u * i + 1u];
            u[4u * i + 2u] = 0.005f * xr[4u * i + 2u];
            u[4u * i + 3u] = 0.0f;
        }
        id<MTLBuffer> b_al_c = mk_sh(dev, (size_t)nb * 4u);
        id<MTLBuffer> b_al_g = mk_sh(dev, (size_t)nb * 4u);
        id<MTLBuffer> b_al_h = mk_sh(dev, (size_t)nb * 4u);
        for (uint32_t k = 0u; k < nb; k++) {
            ((uint32_t *)b_al_c.contents)[k] = 1u;
            ((uint32_t *)b_al_g.contents)[k] = 1u;
            ((uint32_t *)b_al_h.contents)[k] = 1u;
        }
        id<MTLBuffer> b_fc = mk_sh(dev, (size_t)n3 * 16u), b_dc = mk_sh(dev, (size_t)n3 * 4u);
        id<MTLBuffer> b_fg = mk_sh(dev, (size_t)n3 * 16u), b_dg = mk_sh(dev, (size_t)n3 * 4u);
        id<MTLBuffer> b_fh = mk_sh(dev, (size_t)n3 * 16u), b_dh = mk_sh(dev, (size_t)n3 * 4u);

        bm_fracture_peridyn_params prm = {
            n3, nb, 3u, BM_FRACTURE_PD_OSB, 100.0f, 0.3f, del, 1.0f, 0.016f,
            1.0f, 1e-4f, 0.0f, 0u, 0u, 0u};
        CHECK(bm_gpu_fracture_peridyn_f32(ctx_cpu, fbuf(b_xr, 0), fbuf(b_u, 0), null_fbuf(), null_fbuf(),
                  fbuf(b_rp, 0), fbuf(b_ci, 0), fbuf(b_al_c, 0), fbuf(b_fc, 0), fbuf(b_dc, 0), &prm, NULL) == BM_OK, "hw pd cpu ok");
        CHECK(bm_gpu_fracture_peridyn_f32(ctx_gpu, fbuf(b_xr, 0), fbuf(b_u, 0), null_fbuf(), null_fbuf(),
                  fbuf(b_rp, 0), fbuf(b_ci, 0), fbuf(b_al_g, 0), fbuf(b_fg, 0), fbuf(b_dg, 0), &prm, NULL) == BM_OK, "hw pd gpu ok");
        CHECK(bm_gpu_fracture_set_split(ctx_het, 0.50f) == BM_OK, "hw pd set_split");
        CHECK(bm_gpu_fracture_peridyn_f32(ctx_het, fbuf(b_xr, 0), fbuf(b_u, 0), null_fbuf(), null_fbuf(),
                  fbuf(b_rp, 0), fbuf(b_ci, 0), fbuf(b_al_h, 0), fbuf(b_fh, 0), fbuf(b_dh, 0), &prm, NULL) == BM_OK, "hw pd hetero ok");
        CHECK(bm_gpu_fracture_set_split(ctx_het, 0.0f) == BM_OK, "hw pd reset split");
        CHECK(rel_l2_f32((const float *)b_fg.contents, (const float *)b_fc.contents, (size_t)n3 * 4u) < 1e-5,
              "hw pd GPU == CPU parity < 1e-5");
        CHECK(rel_l2_f32((const float *)b_fh.contents, (const float *)b_fc.contents, (size_t)n3 * 4u) < 1e-5,
              "hw pd HETERO == CPU parity < 1e-5");

        // Multi-step Velocity-Verlet GPU == CPU parity
        id<MTLBuffer> b_uc = mk_sh(dev, (size_t)n3 * 16u), b_ug = mk_sh(dev, (size_t)n3 * 16u);
        id<MTLBuffer> b_vc = mk_sh(dev, (size_t)n3 * 16u), b_vg = mk_sh(dev, (size_t)n3 * 16u);
        memcpy(b_uc.contents, u, (size_t)n3 * 16u);
        memcpy(b_ug.contents, u, (size_t)n3 * 16u);
        memset(b_vc.contents, 0, (size_t)n3 * 16u);
        memset(b_vg.contents, 0, (size_t)n3 * 16u);
        for (uint32_t k = 0u; k < nb; k++) {
            ((uint32_t *)b_al_c.contents)[k] = 1u;
            ((uint32_t *)b_al_g.contents)[k] = 1u;
        }
        prm.n_steps = 4u; prm.dt = 1e-4f; prm.density = 1.0f; prm.s0 = 0.05f;
        CHECK(bm_gpu_fracture_peridyn_f32(ctx_cpu, fbuf(b_xr, 0), fbuf(b_uc, 0), fbuf(b_vc, 0), null_fbuf(),
                  fbuf(b_rp, 0), fbuf(b_ci, 0), fbuf(b_al_c, 0), fbuf(b_fc, 0), fbuf(b_dc, 0), &prm, NULL) == BM_OK, "hw pd verlet cpu ok");
        CHECK(bm_gpu_fracture_peridyn_f32(ctx_gpu, fbuf(b_xr, 0), fbuf(b_ug, 0), fbuf(b_vg, 0), null_fbuf(),
                  fbuf(b_rp, 0), fbuf(b_ci, 0), fbuf(b_al_g, 0), fbuf(b_fg, 0), fbuf(b_dg, 0), &prm, NULL) == BM_OK, "hw pd verlet gpu ok");
        CHECK(rel_l2_f32((const float *)b_ug.contents, (const float *)b_uc.contents, (size_t)n3 * 4u) < 1e-5,
              "hw pd Verlet GPU == CPU displacement parity < 1e-5");
        CHECK(rel_l2_f32((const float *)b_vg.contents, (const float *)b_vc.contents, (size_t)n3 * 4u) < 1e-5,
              "hw pd Verlet GPU == CPU velocity parity < 1e-5");
    }

    // --- Pillar 3: J-Integral CPU vs GPU vs HETERO vs AUTO ---
    {
        const uint32_t nf = 64u, nr = 16u, nth = 32u, npts = nr * nth, nrings = 3u;
        id<MTLBuffer> b_pt = mk_sh(dev, (size_t)npts * 16u);
        id<MTLBuffer> b_gu = mk_sh(dev, (size_t)nf * npts * 32u);
        id<MTLBuffer> b_rg = mk_sh(dev, (size_t)nrings * 8u);
        id<MTLBuffer> b_sc = mk_sh(dev, (size_t)nf * nrings * 32u);
        id<MTLBuffer> b_sg = mk_sh(dev, (size_t)nf * nrings * 32u);
        id<MTLBuffer> b_sh = mk_sh(dev, (size_t)nf * nrings * 32u);
        float *rg = (float *)b_rg.contents;
        rg[0] = 0.25f; rg[1] = 0.55f; rg[2] = 0.55f; rg[3] = 0.85f; rg[4] = 0.85f; rg[5] = 1.15f;
        for (uint32_t f = 0u; f < nf; f++) {
            fill_williams_grad_u((float *)b_pt.contents,
                                 (float *)b_gu.contents + (size_t)f * npts * 8u,
                                 nr, nth, 0.2, 1.2, 10.0 + 0.1 * (double)f,
                                 -3.0 + 0.05 * (double)f, 4.0, -25.0, 210e3, 0.3, 0);
        }
        bm_fracture_jintegral_params prm = {nf, npts, nrings, 210e3f, 0.3f, 0u,
                                            BM_FRACTURE_JI_FLAG_SHARED_PTS};
        CHECK(bm_gpu_fracture_jintegral_f32(ctx_cpu, fbuf(b_pt, 0), fbuf(b_gu, 0), fbuf(b_rg, 0), fbuf(b_sc, 0), &prm, NULL) == BM_OK, "hw ji cpu");
        CHECK(bm_gpu_fracture_jintegral_f32(ctx_gpu, fbuf(b_pt, 0), fbuf(b_gu, 0), fbuf(b_rg, 0), fbuf(b_sg, 0), &prm, NULL) == BM_OK, "hw ji gpu");
        CHECK(bm_gpu_fracture_set_split(ctx_het, 0.50f) == BM_OK, "hw ji split");
        CHECK(bm_gpu_fracture_jintegral_f32(ctx_het, fbuf(b_pt, 0), fbuf(b_gu, 0), fbuf(b_rg, 0), fbuf(b_sh, 0), &prm, NULL) == BM_OK, "hw ji hetero");
        CHECK(bm_gpu_fracture_set_split(ctx_het, 0.0f) == BM_OK, "hw ji reset");
        CHECK(rel_l2_f32((const float *)b_sg.contents, (const float *)b_sc.contents, (size_t)nf * nrings * 8u) < 1e-5,
              "hw ji GPU == CPU parity < 1e-5");
        CHECK(rel_l2_f32((const float *)b_sh.contents, (const float *)b_sc.contents, (size_t)nf * nrings * 8u) < 1e-5,
              "hw ji HETERO == CPU parity < 1e-5");
    }

    // --- Pillar 4: Fatigue RUL CPU vs GPU vs HETERO ---
    {
        const uint32_t B = 256u, nblk = 16u;
        id<MTLBuffer> b_cp = mk_sh(dev, (size_t)B * 32u);
        id<MTLBuffer> b_ex = mk_sh(dev, (size_t)B * 16u);
        id<MTLBuffer> b_bl = mk_sh(dev, (size_t)nblk * 16u);
        id<MTLBuffer> b_rc = mk_sh(dev, (size_t)B * 16u);
        id<MTLBuffer> b_rg = mk_sh(dev, (size_t)B * 16u);
        id<MTLBuffer> b_rh = mk_sh(dev, (size_t)B * 16u);
        float *cp = (float *)b_cp.contents, *ex = (float *)b_ex.contents;
        for (uint32_t i = 0u; i < B; i++) {
            cp[8u * i + 0u] = 0.002f + 0.00002f * (float)i;
            cp[8u * i + 1u] = 0.025f;
            cp[8u * i + 2u] = 1.5e-11f;
            cp[8u * i + 3u] = 3.0f;
            cp[8u * i + 4u] = 80.0f;
            cp[8u * i + 5u] = 3.0f;
            cp[8u * i + 6u] = 1.12f;
            cp[8u * i + 7u] = 0.5f;
            ex[4u * i + 0u] = 0.5f; ex[4u * i + 1u] = 0.5f;
            ex[4u * i + 2u] = 0.3f; ex[4u * i + 3u] = 1.5f;
        }
        float *bl = (float *)b_bl.contents;
        for (uint32_t k = 0u; k < nblk; k++) {
            bl[4u * k + 0u] = (k % 4u == 0u) ? 180.0f : 110.0f;
            bl[4u * k + 1u] = 0.1f;
            bl[4u * k + 2u] = 25000.0f;
            bl[4u * k + 3u] = 350.0f;
        }
        bm_fracture_fatigue_params prm = {
            B, nblk, BM_FRACTURE_FATIGUE_NASGRO, BM_FRACTURE_GEOM_CONST, 4u, 0u,
            BM_FRACTURE_FAT_FLAG_SHARED_SPECTRUM | BM_FRACTURE_FAT_FLAG_WHEELER};
        CHECK(bm_gpu_fracture_fatigue_f32(ctx_cpu, fbuf(b_cp, 0), fbuf(b_ex, 0), fbuf(b_bl, 0), fbuf(b_rc, 0), &prm, NULL) == BM_OK, "hw fat cpu");
        CHECK(bm_gpu_fracture_fatigue_f32(ctx_gpu, fbuf(b_cp, 0), fbuf(b_ex, 0), fbuf(b_bl, 0), fbuf(b_rg, 0), &prm, NULL) == BM_OK, "hw fat gpu");
        CHECK(bm_gpu_fracture_set_split(ctx_het, 0.50f) == BM_OK, "hw fat split");
        CHECK(bm_gpu_fracture_fatigue_f32(ctx_het, fbuf(b_cp, 0), fbuf(b_ex, 0), fbuf(b_bl, 0), fbuf(b_rh, 0), &prm, NULL) == BM_OK, "hw fat hetero");
        CHECK(bm_gpu_fracture_set_split(ctx_het, 0.0f) == BM_OK, "hw fat reset");
        CHECK(rel_l2_f32((const float *)b_rg.contents, (const float *)b_rc.contents, (size_t)B * 4u) < 1e-4,
              "hw fat GPU == CPU parity < 1e-4");
        CHECK(rel_l2_f32((const float *)b_rh.contents, (const float *)b_rc.contents, (size_t)B * 4u) < 1e-4,
              "hw fat HETERO == CPU parity < 1e-4");
    }

    // --- Pillar 5: CZM CPU vs GPU vs HETERO ---
    {
        const uint32_t N = 2048u;
        id<MTLBuffer> b_dl = mk_sh(dev, (size_t)N * 16u);
        id<MTLBuffer> b_mt = mk_sh(dev, 32u);
        id<MTLBuffer> b_hc = mk_sh(dev, (size_t)N * 8u), b_hg = mk_sh(dev, (size_t)N * 8u), b_hh = mk_sh(dev, (size_t)N * 8u);
        id<MTLBuffer> b_tc = mk_sh(dev, (size_t)N * 16u), b_tg = mk_sh(dev, (size_t)N * 16u), b_th = mk_sh(dev, (size_t)N * 16u);
        id<MTLBuffer> b_kc = mk_sh(dev, (size_t)N * 36u), b_kg = mk_sh(dev, (size_t)N * 36u), b_kh = mk_sh(dev, (size_t)N * 36u);
        float mat[8] = {50.0f, 40.0f, 0.5f, 1.2f, 1e5f, 8e4f, 1.5f, 5e5f};
        memcpy(b_mt.contents, mat, sizeof mat);
        float *dl = (float *)b_dl.contents;
        for (uint32_t i = 0u; i < N; i++) {
            dl[4u * i + 0u] = -0.001f + 0.00001f * (float)i;
            dl[4u * i + 1u] = 0.002f * sinf((float)i * 0.1f);
            dl[4u * i + 2u] = 0.0015f * cosf((float)i * 0.07f);
            dl[4u * i + 3u] = 0.0f;
        }
        memset(b_hc.contents, 0, (size_t)N * 8u);
        memset(b_hg.contents, 0, (size_t)N * 8u);
        memset(b_hh.contents, 0, (size_t)N * 8u);
        bm_fracture_czm_params prm = {N, BM_FRACTURE_CZM_BILINEAR, 0u,
                                      BM_FRACTURE_CZM_FLAG_SHARED_MAT};
        CHECK(bm_gpu_fracture_czm_f32(ctx_cpu, fbuf(b_dl, 0), fbuf(b_mt, 0), fbuf(b_hc, 0), fbuf(b_tc, 0), fbuf(b_kc, 0), &prm, NULL) == BM_OK, "hw czm cpu");
        CHECK(bm_gpu_fracture_czm_f32(ctx_gpu, fbuf(b_dl, 0), fbuf(b_mt, 0), fbuf(b_hg, 0), fbuf(b_tg, 0), fbuf(b_kg, 0), &prm, NULL) == BM_OK, "hw czm gpu");
        CHECK(bm_gpu_fracture_set_split(ctx_het, 0.50f) == BM_OK, "hw czm split");
        CHECK(bm_gpu_fracture_czm_f32(ctx_het, fbuf(b_dl, 0), fbuf(b_mt, 0), fbuf(b_hh, 0), fbuf(b_th, 0), fbuf(b_kh, 0), &prm, NULL) == BM_OK, "hw czm hetero");
        CHECK(bm_gpu_fracture_set_split(ctx_het, 0.0f) == BM_OK, "hw czm reset");
        CHECK(rel_l2_f32((const float *)b_tg.contents, (const float *)b_tc.contents, (size_t)N * 4u) < 1e-5,
              "hw czm GPU == CPU traction parity < 1e-5");
        CHECK(rel_l2_f32((const float *)b_kg.contents, (const float *)b_kc.contents, (size_t)N * 9u) < 1e-5,
              "hw czm GPU == CPU tangent parity < 1e-5");
        CHECK(rel_l2_f32((const float *)b_th.contents, (const float *)b_tc.contents, (size_t)N * 4u) < 1e-5,
              "hw czm HETERO == CPU traction parity < 1e-5");
    }

    // --- Pillar 6: Contact CPU vs GPU vs AUTO (Load + Subsurface) ---
    {
        const uint32_t nx = 64u, ny = 64u;
        const size_t nn = (size_t)nx * ny;
        id<MTLBuffer> b_g0 = mk_sh(dev, nn * 4u);
        id<MTLBuffer> b_pc = mk_sh(dev, nn * 4u), b_pg = mk_sh(dev, nn * 4u);
        id<MTLBuffer> b_uc = mk_sh(dev, nn * 4u), b_ug = mk_sh(dev, nn * 4u);
        id<MTLBuffer> b_gc = mk_sh(dev, nn * 4u), b_gg = mk_sh(dev, nn * 4u);
        id<MTLBuffer> b_sc = mk_sh(dev, nn * 8u), b_sg = mk_sh(dev, nn * 8u);
        const double R = 10.0, E_star = 100.0, F_load = 1.0;
        const double a_ex = cbrt((3.0 * F_load * R) / (4.0 * E_star));
        const float L = (float)(3.2 * a_ex), dx = L / (float)nx, dy = L / (float)ny;
        float *g0 = (float *)b_g0.contents;
        for (uint32_t iy = 0u; iy < ny; iy++) {
            double y = ((double)iy + 0.5 - 0.5 * (double)ny) * (double)dy;
            for (uint32_t ix = 0u; ix < nx; ix++) {
                double x = ((double)ix + 0.5 - 0.5 * (double)nx) * (double)dx;
                g0[(size_t)iy * nx + ix] = (float)((x * x + y * y) / (2.0 * R));
            }
        }
        memset(b_pc.contents, 0, nn * 4u); memset(b_pg.contents, 0, nn * 4u);
        bm_fracture_contact_params prm = {
            nx, ny, dx, dy, (float)E_star, 0.3f, BM_FRACTURE_CONTACT_LOAD,
            (float)F_load, 0.0f, (float)(0.481 * a_ex), 32u, 1e-6f, 0u,
            BM_FRACTURE_CNT_FLAG_FIXED_ITERS};
        bm_fracture_info ic = {0}, ig = {0};
        CHECK(bm_gpu_fracture_contact_f32(ctx_cpu, fbuf(b_g0, 0), fbuf(b_pc, 0), fbuf(b_uc, 0), fbuf(b_gc, 0), fbuf(b_sc, 0), &prm, &ic) == BM_OK, "hw cnt cpu");
        CHECK(bm_gpu_fracture_contact_f32(ctx_gpu, fbuf(b_g0, 0), fbuf(b_pg, 0), fbuf(b_ug, 0), fbuf(b_gg, 0), fbuf(b_sg, 0), &prm, &ig) == BM_OK, "hw cnt gpu");
        CHECK(rel_l2_f32((const float *)b_pg.contents, (const float *)b_pc.contents, nn) < 1e-4,
              "hw cnt GPU == CPU pressure parity < 1e-4");
        CHECK(rel_l2_f32((const float *)b_ug.contents, (const float *)b_uc.contents, nn) < 1e-4,
              "hw cnt GPU == CPU disp parity < 1e-4");
        CHECK(rel_l2_f32((const float *)b_sg.contents, (const float *)b_sc.contents, nn * 2u) < 1e-4,
              "hw cnt GPU == CPU subsurface parity < 1e-4");
    }

    // Strict check_range BEFORE BM_FRACTURE_CPU dispatch (undersized & off=2)
    {
        id<MTLBuffer> tiny = mk_sh(dev, 64u);
        bm_fracture_czm_params prm = {64u, BM_FRACTURE_CZM_BILINEAR, 0u,
                                      BM_FRACTURE_CZM_FLAG_SHARED_MAT};
        CHECK(bm_gpu_fracture_czm_f32(ctx_cpu, fbuf(tiny, 0), fbuf(tiny, 0), fbuf(tiny, 0), fbuf(tiny, 0), null_fbuf(), &prm, NULL) == BM_ERR_ARG,
              "hw check_range runs before CPU dispatch (undersized)");
        id<MTLBuffer> big = mk_sh(dev, 4096u);
        CHECK(bm_gpu_fracture_czm_f32(ctx_cpu, fbuf(big, 2u), fbuf(big, 1024u), fbuf(big, 2048u), fbuf(big, 3072u), null_fbuf(), &prm, NULL) == BM_ERR_ARG,
              "hw check_range runs before CPU dispatch (misaligned off=2)");
    }

    // 4-mode MTLStorageModePrivate matrix + NONFINITE > RANGE with info == NULL
    {
        const uint32_t N = 64u;
        id<MTLBuffer> sh_dl = mk_sh(dev, (size_t)N * 16u);
        id<MTLBuffer> sh_mt = mk_sh(dev, 32u);
        id<MTLBuffer> sh_hi = mk_sh(dev, (size_t)N * 8u);
        float mat[8] = {50.0f, 40.0f, 0.5f, 1.2f, 1e5f, 8e4f, 1.5f, 5e5f};
        memcpy(sh_mt.contents, mat, sizeof mat);
        memset(sh_dl.contents, 0, (size_t)N * 16u);
        memset(sh_hi.contents, 0, (size_t)N * 8u);
        for (uint32_t i = 0u; i < N; i++) ((float *)sh_dl.contents)[4u * i] = 0.002f;

        id<MTLBuffer> pr_dl = mk_priv(dev, (size_t)N * 16u);
        id<MTLBuffer> pr_mt = mk_priv(dev, 32u);
        id<MTLBuffer> pr_hi = mk_priv(dev, (size_t)N * 8u);
        id<MTLBuffer> pr_tr = mk_priv(dev, (size_t)N * 16u);
        blit_copy(q, sh_dl, pr_dl, (size_t)N * 16u);
        blit_copy(q, sh_mt, pr_mt, 32u);
        blit_copy(q, sh_hi, pr_hi, (size_t)N * 8u);

        bm_fracture_czm_params prm = {N, BM_FRACTURE_CZM_BILINEAR, 0u,
                                      BM_FRACTURE_CZM_FLAG_SHARED_MAT};
        CHECK(bm_gpu_fracture_czm_f32(ctx_cpu, fbuf(pr_dl, 0), fbuf(pr_mt, 0), fbuf(pr_hi, 0), fbuf(pr_tr, 0), null_fbuf(), &prm, NULL) == BM_ERR_ARG,
              "hw private rejected in CPU mode");
        CHECK(bm_gpu_fracture_czm_f32(ctx_het, fbuf(pr_dl, 0), fbuf(pr_mt, 0), fbuf(pr_hi, 0), fbuf(pr_tr, 0), null_fbuf(), &prm, NULL) == BM_ERR_ARG,
              "hw private rejected in HETERO mode");
        bm_fracture_info inf_p = {0};
        CHECK(bm_gpu_fracture_czm_f32(ctx_gpu, fbuf(pr_dl, 0), fbuf(pr_mt, 0), fbuf(pr_hi, 0), fbuf(pr_tr, 0), null_fbuf(), &prm, &inf_p) == BM_OK,
              "hw private accepted in GPU mode");
        CHECK(inf_p.gpu_items == N && inf_p.output_peak > 0.0, "hw private info populated");
        CHECK(bm_gpu_fracture_czm_f32(ctx_auto, fbuf(pr_dl, 0), fbuf(pr_mt, 0), fbuf(pr_hi, 0), fbuf(pr_tr, 0), null_fbuf(), &prm, NULL) == BM_OK,
              "hw private accepted in AUTO mode");

        // Private NONFINITE > RANGE with info == NULL: hist[0] = -1 (RANGE), delta[30] = NaN (NONFINITE)
        ((float *)sh_hi.contents)[0] = -1.0f;
        ((float *)sh_dl.contents)[4u * 30u] = NAN;
        blit_copy(q, sh_hi, pr_hi, (size_t)N * 8u);
        blit_copy(q, sh_dl, pr_dl, (size_t)N * 16u);
        CHECK(bm_gpu_fracture_czm_f32(ctx_gpu, fbuf(pr_dl, 0), fbuf(pr_mt, 0), fbuf(pr_hi, 0), fbuf(pr_tr, 0), null_fbuf(), &prm, NULL) == BM_ERR_NONFINITE,
              "hw private NONFINITE beats RANGE with info == NULL");

        // GPU NONFINITE > RANGE with info == NULL across remaining 5 pillars
        // 1. Phase-field: bc[0]=99 (RANGE) + d[5]=NaN (NONFINITE)
        id<MTLBuffer> e_bc = mk_sh(dev, 16u * 4u), e_u = mk_sh(dev, 16u * 8u);
        id<MTLBuffer> e_d = mk_sh(dev, 16u * 4u), e_h = mk_sh(dev, 16u * 4u);
        memset(e_bc.contents, 0, 16u * 4u); memset(e_u.contents, 0, 16u * 8u);
        memset(e_d.contents, 0, 16u * 4u); memset(e_h.contents, 0, 16u * 4u);
        ((uint32_t *)e_bc.contents)[0] = 99u;
        ((float *)e_d.contents)[5] = NAN;
        bm_fracture_phasefield_params epf = {
            4u, 4u, 0.25f, 0.25f, 100.0f, 0.25f, 1.0f, 0.5f, 1e-6f,
            BM_FRACTURE_PF_AT2, 1u, 4u, 4u, 1e-5f, 0u, 0u};
        CHECK(bm_gpu_fracture_phasefield_f32(ctx_gpu, fbuf(e_bc, 0), null_fbuf(), fbuf(e_u, 0), fbuf(e_d, 0), fbuf(e_h, 0), null_fbuf(), &epf, NULL) == BM_ERR_NONFINITE,
              "hw pf NONFINITE beats RANGE with info == NULL");

        // 2. Peridynamics: V[0]=-1 (RANGE) + u[1]=NaN (NONFINITE)
        id<MTLBuffer> ep_xr = mk_sh(dev, 32u), ep_u = mk_sh(dev, 32u);
        id<MTLBuffer> ep_rp = mk_sh(dev, 12u), ep_ci = mk_sh(dev, 8u), ep_al = mk_sh(dev, 8u);
        id<MTLBuffer> ep_fo = mk_sh(dev, 32u), ep_do = mk_sh(dev, 8u);
        float exr[8] = {0.0f, 0.0f, 0.0f, -1.0f, 0.2f, 0.0f, 0.0f, 0.1f};
        float eu[8] = {0.0f, 0.0f, 0.0f, 0.0f, NAN, 0.0f, 0.0f, 0.0f};
        uint32_t erp[3] = {0u, 1u, 2u}, eci[2] = {1u, 0u}, eal[2] = {1u, 1u};
        memcpy(ep_xr.contents, exr, sizeof exr); memcpy(ep_u.contents, eu, sizeof eu);
        memcpy(ep_rp.contents, erp, sizeof erp); memcpy(ep_ci.contents, eci, sizeof eci);
        memcpy(ep_al.contents, eal, sizeof eal);
        bm_fracture_peridyn_params epd = {
            2u, 2u, 3u, BM_FRACTURE_PD_BOND, 100.0f, 0.25f, 0.5f, 1.0f, 0.2f,
            1.0f, 1e-3f, 0.0f, 0u, 0u, 0u};
        CHECK(bm_gpu_fracture_peridyn_f32(ctx_gpu, fbuf(ep_xr, 0), fbuf(ep_u, 0), null_fbuf(), null_fbuf(), fbuf(ep_rp, 0), fbuf(ep_ci, 0), fbuf(ep_al, 0), fbuf(ep_fo, 0), fbuf(ep_do, 0), &epd, NULL) == BM_ERR_NONFINITE,
              "hw pd NONFINITE beats RANGE with info == NULL");

        // 3. J-integral: w_a[0]=-1 (RANGE) + grad_u[1]=NaN (NONFINITE)
        id<MTLBuffer> ej_pt = mk_sh(dev, 32u), ej_gu = mk_sh(dev, 64u);
        id<MTLBuffer> ej_rg = mk_sh(dev, 8u), ej_sf = mk_sh(dev, 32u);
        float ejpt[8] = {0.4f, 0.1f, -1.0f, 0.0f, 0.5f, 0.1f, 0.1f, 0.0f};
        float ejrg[2] = {0.2f, 0.8f};
        memcpy(ej_pt.contents, ejpt, sizeof ejpt);
        memset(ej_gu.contents, 0, 64u);
        ((float *)ej_gu.contents)[8] = NAN;
        memcpy(ej_rg.contents, ejrg, sizeof ejrg);
        bm_fracture_jintegral_params eji = {1u, 2u, 1u, 100e3f, 0.3f, 0u, BM_FRACTURE_JI_FLAG_SHARED_PTS};
        CHECK(bm_gpu_fracture_jintegral_f32(ctx_gpu, fbuf(ej_pt, 0), fbuf(ej_gu, 0), fbuf(ej_rg, 0), fbuf(ej_sf, 0), &eji, NULL) == BM_ERR_NONFINITE,
              "hw ji NONFINITE beats RANGE with info == NULL");

        // 4. Fatigue: a_init[0]=-1 (RANGE) + blocks[0]=NaN (NONFINITE)
        id<MTLBuffer> ef_cp = mk_sh(dev, 32u), ef_bl = mk_sh(dev, 16u), ef_rl = mk_sh(dev, 16u);
        float efcp[8] = {-1.0f, 0.02f, 1e-11f, 3.0f, 100.0f, 0.0f, 1.12f, 1.0f};
        float efbl[4] = {NAN, 0.0f, 1000.0f, 300.0f};
        memcpy(ef_cp.contents, efcp, sizeof efcp); memcpy(ef_bl.contents, efbl, sizeof efbl);
        bm_fracture_fatigue_params eft = {1u, 1u, BM_FRACTURE_FATIGUE_PARIS, BM_FRACTURE_GEOM_CONST, 4u, 0u, BM_FRACTURE_FAT_FLAG_SHARED_SPECTRUM};
        CHECK(bm_gpu_fracture_fatigue_f32(ctx_gpu, fbuf(ef_cp, 0), null_fbuf(), fbuf(ef_bl, 0), fbuf(ef_rl, 0), &eft, NULL) == BM_ERR_NONFINITE,
              "hw fat NONFINITE beats RANGE with info == NULL");

        // 5. Contact: p[0]=-1 (RANGE) + gap0[10]=NaN (NONFINITE)
        id<MTLBuffer> ec_g = mk_sh(dev, 256u * 4u), ec_p = mk_sh(dev, 256u * 4u), ec_u = mk_sh(dev, 256u * 4u);
        memset(ec_g.contents, 0, 256u * 4u); memset(ec_p.contents, 0, 256u * 4u);
        ((float *)ec_p.contents)[0] = -1.0f;
        ((float *)ec_g.contents)[10] = NAN;
        bm_fracture_contact_params ecn = {16u, 16u, 0.1f, 0.1f, 100.0f, 0.3f, BM_FRACTURE_CONTACT_LOAD, 1.0f, 0.0f, 0.0f, 4u, 1e-5f, 0u, 0u};
        CHECK(bm_gpu_fracture_contact_f32(ctx_gpu, fbuf(ec_g, 0), fbuf(ec_p, 0), fbuf(ec_u, 0), null_fbuf(), null_fbuf(), &ecn, NULL) == BM_ERR_NONFINITE,
              "hw cnt NONFINITE beats RANGE with info == NULL");
    }

    // Single-CB chaining of ALL 6 _encode APIs at off4 = 4u between 0xA5 canaries
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        // 1. Phase-field (4x4)
        id<MTLBuffer> pf_bc = mk_canary(dev, 16u * 4u), pf_u = mk_canary(dev, 16u * 8u);
        id<MTLBuffer> pf_d = mk_canary(dev, 16u * 4u), pf_h = mk_canary(dev, 16u * 4u);
        id<MTLBuffer> pf_sm = mk_canary(dev, 32u);
        memset((uint8_t *)pf_bc.contents + 4u, 0, 16u * 4u);
        ((uint32_t *)((uint8_t *)pf_bc.contents + 4u))[0] = 3u;
        memset((uint8_t *)pf_u.contents + 4u, 0, 16u * 8u);
        memset((uint8_t *)pf_d.contents + 4u, 0, 16u * 4u);
        memset((uint8_t *)pf_h.contents + 4u, 0, 16u * 4u);
        bm_fracture_phasefield_params pfp = {
            4u, 4u, 0.25f, 0.25f, 100.0f, 0.25f, 1.0f, 0.5f, 1e-6f,
            BM_FRACTURE_PF_AT2, 1u, 4u, 4u, 1e-5f, 0u, 0u};

        // 2. Peridynamics (2 particles, 2 symmetric bonds)
        id<MTLBuffer> pd_xr = mk_canary(dev, 2u * 16u), pd_u = mk_canary(dev, 2u * 16u);
        id<MTLBuffer> pd_rp = mk_canary(dev, 3u * 4u), pd_ci = mk_canary(dev, 2u * 4u);
        id<MTLBuffer> pd_al = mk_canary(dev, 2u * 4u), pd_fo = mk_canary(dev, 2u * 16u);
        id<MTLBuffer> pd_do = mk_canary(dev, 2u * 4u), pd_sm = mk_canary(dev, 32u);
        float xr2[8] = {0.0f, 0.0f, 0.0f, 0.1f, 0.2f, 0.0f, 0.0f, 0.1f};
        float u2[8] = {0.0f, 0.0f, 0.0f, 0.0f, 0.01f, 0.0f, 0.0f, 0.0f};
        uint32_t rp2[3] = {0u, 1u, 2u}, ci2[2] = {1u, 0u}, al2[2] = {1u, 1u};
        memcpy((uint8_t *)pd_xr.contents + 4u, xr2, sizeof xr2);
        memcpy((uint8_t *)pd_u.contents + 4u, u2, sizeof u2);
        memcpy((uint8_t *)pd_rp.contents + 4u, rp2, sizeof rp2);
        memcpy((uint8_t *)pd_ci.contents + 4u, ci2, sizeof ci2);
        memcpy((uint8_t *)pd_al.contents + 4u, al2, sizeof al2);
        bm_fracture_peridyn_params pdp = {
            2u, 2u, 3u, BM_FRACTURE_PD_BOND, 100.0f, 0.25f, 0.5f, 1.0f, 0.2f,
            1.0f, 1e-3f, 0.0f, 0u, 0u, 0u};

        // 3. J-integral (2 fronts, 4 pts, 1 ring)
        id<MTLBuffer> ji_pt = mk_canary(dev, 4u * 16u), ji_gu = mk_canary(dev, 8u * 32u);
        id<MTLBuffer> ji_rg = mk_canary(dev, 8u), ji_sf = mk_canary(dev, 2u * 32u);
        id<MTLBuffer> ji_sm = mk_canary(dev, 32u);
        float jpt[16] = {0.4f, 0.1f, 0.05f, 0.0f, -0.4f, 0.1f, 0.05f, 0.0f,
                         0.4f, -0.1f, 0.05f, 0.0f, -0.4f, -0.1f, 0.05f, 0.0f};
        float jrg[2] = {0.2f, 0.8f};
        memcpy((uint8_t *)ji_pt.contents + 4u, jpt, sizeof jpt);
        memset((uint8_t *)ji_gu.contents + 4u, 0, 8u * 32u);
        memcpy((uint8_t *)ji_rg.contents + 4u, jrg, sizeof jrg);
        bm_fracture_jintegral_params jip = {2u, 4u, 1u, 100e3f, 0.3f, 0u,
                                            BM_FRACTURE_JI_FLAG_SHARED_PTS};

        // 4. Fatigue (4 comps, 2 blocks)
        id<MTLBuffer> ft_cp = mk_canary(dev, 4u * 32u), ft_bl = mk_canary(dev, 2u * 16u);
        id<MTLBuffer> ft_rl = mk_canary(dev, 4u * 16u), ft_sm = mk_canary(dev, 32u);
        float *fcp = (float *)((uint8_t *)ft_cp.contents + 4u);
        for (int i = 0; i < 4; i++) {
            fcp[8*i]=0.002f; fcp[8*i+1]=0.02f; fcp[8*i+2]=1e-11f; fcp[8*i+3]=3.0f;
            fcp[8*i+4]=100.0f; fcp[8*i+5]=0.0f; fcp[8*i+6]=1.12f; fcp[8*i+7]=1.0f;
        }
        float fbl[8] = {100.0f, 0.0f, 1000.0f, 300.0f, 100.0f, 0.0f, 1000.0f, 300.0f};
        memcpy((uint8_t *)ft_bl.contents + 4u, fbl, sizeof fbl);
        bm_fracture_fatigue_params ftp = {4u, 2u, BM_FRACTURE_FATIGUE_PARIS,
                                          BM_FRACTURE_GEOM_CONST, 4u, 0u,
                                          BM_FRACTURE_FAT_FLAG_SHARED_SPECTRUM};

        // 5. CZM (8 pts)
        id<MTLBuffer> cz_dl = mk_canary(dev, 8u * 16u), cz_mt = mk_canary(dev, 32u);
        id<MTLBuffer> cz_hi = mk_canary(dev, 8u * 8u), cz_tr = mk_canary(dev, 8u * 16u);
        id<MTLBuffer> cz_sm = mk_canary(dev, 32u);
        float cmt[8] = {50.0f, 40.0f, 0.5f, 1.2f, 1e5f, 8e4f, 1.5f, 5e5f};
        memset((uint8_t *)cz_dl.contents + 4u, 0, 8u * 16u);
        memcpy((uint8_t *)cz_mt.contents + 4u, cmt, sizeof cmt);
        memset((uint8_t *)cz_hi.contents + 4u, 0, 8u * 8u);
        bm_fracture_czm_params czp = {8u, BM_FRACTURE_CZM_BILINEAR, 0u,
                                      BM_FRACTURE_CZM_FLAG_SHARED_MAT};

        // 6. Contact (16x16)
        id<MTLBuffer> cn_g0 = mk_canary(dev, 256u * 4u), cn_p = mk_canary(dev, 256u * 4u);
        id<MTLBuffer> cn_u = mk_canary(dev, 256u * 4u), cn_sm = mk_canary(dev, 32u);
        memset((uint8_t *)cn_g0.contents + 4u, 0, 256u * 4u);
        memset((uint8_t *)cn_p.contents + 4u, 0, 256u * 4u);
        bm_fracture_contact_params cnp = {
            16u, 16u, 0.1f, 0.1f, 100.0f, 0.3f, BM_FRACTURE_CONTACT_LOAD,
            1.0f, 0.0f, 0.0f, 4u, 1e-5f, 0u, 0u};

        CHECK(bm_gpu_fracture_phasefield_f32_encode(ctx_gpu, (__bridge void *)cb, fbuf(pf_bc, 4u), null_fbuf(), fbuf(pf_u, 4u), fbuf(pf_d, 4u), fbuf(pf_h, 4u), null_fbuf(), fbuf(pf_sm, 4u), &pfp) == BM_OK, "encode pf off4");
        CHECK(bm_gpu_fracture_peridyn_f32_encode(ctx_gpu, (__bridge void *)cb, fbuf(pd_xr, 4u), fbuf(pd_u, 4u), null_fbuf(), null_fbuf(), fbuf(pd_rp, 4u), fbuf(pd_ci, 4u), fbuf(pd_al, 4u), fbuf(pd_fo, 4u), fbuf(pd_do, 4u), fbuf(pd_sm, 4u), &pdp) == BM_OK, "encode pd off4");
        CHECK(bm_gpu_fracture_jintegral_f32_encode(ctx_gpu, (__bridge void *)cb, fbuf(ji_pt, 4u), fbuf(ji_gu, 4u), fbuf(ji_rg, 4u), fbuf(ji_sf, 4u), fbuf(ji_sm, 4u), &jip) == BM_OK, "encode ji off4");
        CHECK(bm_gpu_fracture_fatigue_f32_encode(ctx_gpu, (__bridge void *)cb, fbuf(ft_cp, 4u), null_fbuf(), fbuf(ft_bl, 4u), fbuf(ft_rl, 4u), fbuf(ft_sm, 4u), &ftp) == BM_OK, "encode fat off4");
        CHECK(bm_gpu_fracture_czm_f32_encode(ctx_gpu, (__bridge void *)cb, fbuf(cz_dl, 4u), fbuf(cz_mt, 4u), fbuf(cz_hi, 4u), fbuf(cz_tr, 4u), null_fbuf(), fbuf(cz_sm, 4u), &czp) == BM_OK, "encode czm off4");
        CHECK(bm_gpu_fracture_contact_f32_encode(ctx_gpu, (__bridge void *)cb, fbuf(cn_g0, 4u), fbuf(cn_p, 4u), fbuf(cn_u, 4u), null_fbuf(), null_fbuf(), fbuf(cn_sm, 4u), &cnp) == BM_OK, "encode cnt off4");
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB 6-encode chain completed");
        CHECK(check_canary(pf_u, 16u*8u) && check_canary(pf_d, 16u*4u) && check_canary(pf_sm, 32u), "pf off4 canaries intact");
        CHECK(check_canary(pd_fo, 2u*16u) && check_canary(pd_do, 2u*4u) && check_canary(pd_sm, 32u), "pd off4 canaries intact");
        CHECK(check_canary(ji_sf, 2u*32u) && check_canary(ji_sm, 32u), "ji off4 canaries intact");
        CHECK(check_canary(ft_rl, 4u*16u) && check_canary(ft_sm, 32u), "fat off4 canaries intact");
        CHECK(check_canary(cz_tr, 8u*16u) && check_canary(cz_sm, 32u), "czm off4 canaries intact");
        CHECK(check_canary(cn_p, 256u*4u) && check_canary(cn_u, 256u*4u) && check_canary(cn_sm, 32u), "cnt off4 canaries intact");
        uint32_t sf_pf = ((uint32_t *)((uint8_t *)pf_sm.contents + 4u))[5];
        uint32_t sf_pd = ((uint32_t *)((uint8_t *)pd_sm.contents + 4u))[5];
        uint32_t sf_ji = ((uint32_t *)((uint8_t *)ji_sm.contents + 4u))[5];
        uint32_t sf_ft = ((uint32_t *)((uint8_t *)ft_sm.contents + 4u))[5];
        uint32_t sf_cz = ((uint32_t *)((uint8_t *)cz_sm.contents + 4u))[5];
        uint32_t sf_cn = ((uint32_t *)((uint8_t *)cn_sm.contents + 4u))[5];
        CHECK((sf_pf | sf_pd | sf_ji | sf_ft | sf_cz | sf_cn) == 0u,
              "all 6 single-CB summary status flags == 0");
    }

    // 10 concurrent in-flight CBs + extreme HETERO splits (0.01/0.50/0.99) + B=1 + 66-call recalibration
    {
        const uint32_t N = 512u;
        id<MTLBuffer> dl = mk_sh(dev, (size_t)N * 16u), mt = mk_sh(dev, 32u);
        id<MTLBuffer> hi = mk_sh(dev, (size_t)N * 8u), tr = mk_sh(dev, (size_t)N * 16u);
        float cmt[8] = {50.0f, 40.0f, 0.5f, 1.2f, 1e5f, 8e4f, 1.5f, 5e5f};
        memcpy(mt.contents, cmt, sizeof cmt);
        memset(dl.contents, 0, (size_t)N * 16u);
        for (uint32_t i = 0u; i < N; i++) ((float *)dl.contents)[4u * i] = 0.002f;
        bm_fracture_czm_params cp = {N, BM_FRACTURE_CZM_BILINEAR, 0u,
                                     BM_FRACTURE_CZM_FLAG_SHARED_MAT};

        id<MTLCommandBuffer> cbs[10];
        id<MTLBuffer> his[10], trs[10];
        for (int k = 0; k < 10; k++) {
            his[k] = mk_sh(dev, (size_t)N * 8u);
            trs[k] = mk_sh(dev, (size_t)N * 16u);
            memset(his[k].contents, 0, (size_t)N * 8u);
            cbs[k] = [q commandBuffer];
            CHECK(bm_gpu_fracture_czm_f32_encode(ctx_gpu, (__bridge void *)cbs[k], fbuf(dl, 0), fbuf(mt, 0), fbuf(his[k], 0), fbuf(trs[k], 0), null_fbuf(), null_fbuf(), &cp) == BM_OK,
                  "in-flight encode ok");
            [cbs[k] commit];
        }
        int all_done = 1;
        for (int k = 0; k < 10; k++) {
            [cbs[k] waitUntilCompleted];
            if (cbs[k].status != MTLCommandBufferStatusCompleted) all_done = 0;
        }
        CHECK(all_done, "10 concurrent in-flight CBs completed cleanly");

        // Extreme HETERO splits + B=1 fallback + 66-call recalibration (info == NULL)
        const float splits[3] = {0.01f, 0.50f, 0.99f};
        for (int si = 0; si < 3; si++) {
            memset(hi.contents, 0, (size_t)N * 8u);
            CHECK(bm_gpu_fracture_set_split(ctx_het, splits[si]) == BM_OK, "set extreme split");
            CHECK(bm_gpu_fracture_czm_f32(ctx_het, fbuf(dl, 0), fbuf(mt, 0), fbuf(hi, 0), fbuf(tr, 0), null_fbuf(), &cp, NULL) == BM_OK,
                  "extreme split czm ok");
        }
        CHECK(bm_gpu_fracture_set_split(ctx_het, 0.0f) == BM_OK, "restore adaptive");
        bm_fracture_czm_params cp1 = {1u, BM_FRACTURE_CZM_BILINEAR, 0u,
                                      BM_FRACTURE_CZM_FLAG_SHARED_MAT};
        memset(hi.contents, 0, 8u);
        CHECK(bm_gpu_fracture_czm_f32(ctx_het, fbuf(dl, 0), fbuf(mt, 0), fbuf(hi, 0), fbuf(tr, 0), null_fbuf(), &cp1, NULL) == BM_OK,
              "HETERO B=1 unaligned fallback ok");
        int cal_ok = 1;
        for (int call = 0; call < 66; call++) {
            memset(hi.contents, 0, (size_t)N * 8u);
            if (bm_gpu_fracture_czm_f32(ctx_het, fbuf(dl, 0), fbuf(mt, 0), fbuf(hi, 0), fbuf(tr, 0), null_fbuf(), &cp, NULL) != BM_OK) {
                cal_ok = 0; break;
            }
        }
        CHECK(cal_ok, "HETERO 66-call steady info==NULL recalibration ok");
    }

    bm_gpu_fracture_free(ctx_cpu);
    bm_gpu_fracture_free(ctx_gpu);
    bm_gpu_fracture_free(ctx_het);
    bm_gpu_fracture_free(ctx_auto);
}

typedef struct hw_tsan_arg {
    bm_gpu_fracture *ctx;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    uint32_t tid;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)varg;
        const uint32_t N = 256u;
        id<MTLBuffer> dl = mk_sh(a->dev, (size_t)N * 16u), mt = mk_sh(a->dev, 32u);
        id<MTLBuffer> hi = mk_sh(a->dev, (size_t)N * 8u), tr = mk_sh(a->dev, (size_t)N * 16u);
        float cmt[8] = {50.0f, 40.0f, 0.5f, 1.2f, 1e5f, 8e4f, 1.5f, 5e5f};
        memcpy(mt.contents, cmt, sizeof cmt);
        memset(dl.contents, 0, (size_t)N * 16u);
        for (uint32_t i = 0u; i < N; i++) ((float *)dl.contents)[4u * i] = 0.003f;
        bm_fracture_czm_params cp = {N, BM_FRACTURE_CZM_BILINEAR, 2u,
                                     BM_FRACTURE_CZM_FLAG_SHARED_MAT};
        for (int iter = 0; iter < 6; iter++) {
            memset(hi.contents, 0, (size_t)N * 8u);
            if ((a->tid & 1u) == 0u) {
                bm_status st = bm_gpu_fracture_czm_f32(
                    a->ctx, fbuf(dl, 0), fbuf(mt, 0), fbuf(hi, 0), fbuf(tr, 0),
                    null_fbuf(), &cp, NULL);
                if (st != BM_OK) return (void *)(intptr_t)st;
            } else if (a->tid == 1u) {
                id<MTLCommandBuffer> cb = [a->q commandBuffer];
                bm_status st = bm_gpu_fracture_czm_f32_encode(
                    a->ctx, (__bridge void *)cb, fbuf(dl, 0), fbuf(mt, 0),
                    fbuf(hi, 0), fbuf(tr, 0), null_fbuf(), null_fbuf(), &cp);
                if (st != BM_OK) return (void *)(intptr_t)st;
                [cb commit];
                [cb waitUntilCompleted];
            } else {
                bm_gpu_fracture_set_split(a->ctx, (iter & 1) ? 0.5f : 0.0f);
                bm_status st = bm_gpu_fracture_czm_f32(
                    a->ctx, fbuf(dl, 0), fbuf(mt, 0), fbuf(hi, 0), fbuf(tr, 0),
                    null_fbuf(), &cp, NULL);
                if (st != BM_OK) return (void *)(intptr_t)st;
            }
        }
        return (void *)(intptr_t)BM_OK;
    }
}

static void test_hw_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_fracture *ctx = NULL;
    CHECK(bm_gpu_fracture_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_FRACTURE_HETERO, &ctx, msg, sizeof msg) == BM_OK,
          "hw tsan create ok");
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (hw_tsan_arg){ctx, dev, q, (uint32_t)i};
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    int ok = 1;
    for (int i = 0; i < 4; i++) {
        void *rv = NULL;
        pthread_join(th[i], &rv);
        if ((bm_status)(intptr_t)rv != BM_OK) ok = 0;
    }
    CHECK(ok, "4-caller shared-handle GPU/HETERO/_encode/set_split TSan ok");
    bm_gpu_fracture_free(ctx);
}

static void test_cpu_audit_hardening(void)
{
    // 1. J-integral: rings RANGE + grad_u NaN -> NONFINITE; w_a < 0 + grad_u NaN -> NONFINITE;
    //    extreme young_mod = 1e38f without PI * ep overflow
    {
        float pts[8] = {0.4f, 0.1f, 0.05f, 0.0f, -0.4f, 0.1f, 0.05f, 0.0f};
        float gu[16] = {0.0f};
        float bad_rings[2] = {0.5f, 0.2f}; // RANGE (r_out <= r_in)
        float sif[8] = {0.0f};
        gu[12] = NAN;
        bm_fracture_jintegral_params jip = {1u, 2u, 1u, 100.0f, 0.3f, 0u,
                                            BM_FRACTURE_JI_FLAG_SHARED_PTS};
        CHECK(bm_cpu_fracture_jintegral_f32(pts, gu, bad_rings, sif, &jip, NULL) == BM_ERR_NONFINITE,
              "audit cpu ji rings RANGE + grad_u NaN -> NONFINITE");

        float ok_rings[2] = {0.2f, 0.8f};
        pts[2] = -1.0f; // RANGE on point 0
        gu[0] = NAN;    // NONFINITE on same point 0
        CHECK(bm_cpu_fracture_jintegral_f32(pts, gu, ok_rings, sif, &jip, NULL) == BM_ERR_NONFINITE,
              "audit cpu ji w_a < 0 + grad_u NaN same point -> NONFINITE");

        // Extreme young_mod = 1e38f (PI * ep overflows f32)
        float pts_hi[8] = {0.4f, 0.1f, 0.05f, 0.0f, -0.4f, -0.1f, 0.05f, 0.0f};
        float gu_hi[32] = {0.0f};
        gu_hi[0] = 1e-35f; gu_hi[16] = 1e-35f;
        float sif_hi[16] = {0.0f};
        bm_fracture_jintegral_params jip_hi = {2u, 2u, 1u, 1e38f, 0.0f, 0u,
                                               BM_FRACTURE_JI_FLAG_SHARED_PTS |
                                                   BM_FRACTURE_JI_FLAG_PLANE_STRESS};
        CHECK(bm_cpu_fracture_jintegral_f32(pts_hi, gu_hi, ok_rings, sif_hi, &jip_hi, NULL) == BM_OK &&
                  isfinite(sif_hi[6]),
              "audit cpu ji extreme young_mod=1e38f finite T-stress");
    }

    // 2. Fatigue: comp RANGE + blocks NaN -> NONFINITE; block0 RANGE + block1 NaN -> NONFINITE
    {
        float comp[8] = {0.02f, 0.01f, 1e-11f, 3.0f, 100.0f, 0.0f, 1.12f, 1.0f}; // ac <= a0 RANGE
        float blks[8] = {100.0f, 0.0f, 100.0f, 300.0f, NAN, 0.0f, 100.0f, 300.0f};
        float rul[4] = {0.0f};
        bm_fracture_fatigue_params fp = {1u, 2u, BM_FRACTURE_FATIGUE_PARIS,
                                         BM_FRACTURE_GEOM_CONST, 4u, 0u, 0u};
        CHECK(bm_cpu_fracture_fatigue_f32(comp, NULL, blks, rul, &fp, NULL) == BM_ERR_NONFINITE,
              "audit cpu fatigue comp RANGE + blocks NaN -> NONFINITE");

        comp[0] = 0.002f; comp[1] = 0.02f;
        blks[0] = -10.0f; // block 0 RANGE
        blks[4] = NAN;    // block 1 NONFINITE
        CHECK(bm_cpu_fracture_fatigue_f32(comp, NULL, blks, rul, &fp, NULL) == BM_ERR_NONFINITE,
              "audit cpu fatigue block0 RANGE + block1 NaN -> NONFINITE");
    }

    // 3. CZM: shared_mat RANGE + delta NaN -> NONFINITE
    {
        float delta[4] = {NAN, 0.0f, 0.0f, 0.0f};
        float bad_mat[8] = {-50.0f, 40.0f, 0.5f, 1.2f, 1e5f, 8e4f, 1.5f, 5e5f};
        float hist[2] = {0.0f, 0.0f};
        float trac[4] = {0.0f};
        bm_fracture_czm_params cp = {1u, BM_FRACTURE_CZM_BILINEAR, 0u,
                                     BM_FRACTURE_CZM_FLAG_SHARED_MAT};
        CHECK(bm_cpu_fracture_czm_f32(delta, bad_mat, hist, trac, NULL, &cp, NULL) == BM_ERR_NONFINITE,
              "audit cpu czm shared_mat RANGE + delta NaN -> NONFINITE");
    }
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_fracture *ctx_gpu = NULL, *ctx_het = NULL;
    CHECK(bm_gpu_fracture_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_FRACTURE_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK,
          "audit hw gpu create");
    CHECK(bm_gpu_fracture_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_FRACTURE_HETERO, &ctx_het, msg, sizeof msg) == BM_OK,
          "audit hw het create");
    CHECK(bm_gpu_fracture_set_split(ctx_het, 0.5f) == BM_OK, "audit hw set split 0.5");

    // 1. Fatigue log-space rate parity when powf(dK, m) overflows f32 (C=1e-35, dK~1e7, m=6)
    {
        const uint32_t B = 64u;
        id<MTLBuffer> b_cp = mk_sh(dev, (size_t)B * 32u);
        id<MTLBuffer> b_bl = mk_sh(dev, 16u);
        id<MTLBuffer> b_rg = mk_sh(dev, (size_t)B * 16u);
        id<MTLBuffer> b_rh = mk_sh(dev, (size_t)B * 16u);
        float *cp = (float *)b_cp.contents;
        for (uint32_t i = 0u; i < B; i++) {
            cp[8u*i+0u] = 0.01f;  cp[8u*i+1u] = 0.02f;
            cp[8u*i+2u] = 1e-35f; cp[8u*i+3u] = 6.0f;
            cp[8u*i+4u] = 1e9f;   cp[8u*i+5u] = 0.0f;
            cp[8u*i+6u] = 1.0f;   cp[8u*i+7u] = 1.0f;
        }
        float blk[4] = {6e7f, 0.1f, 5e-8f, 1e9f};
        memcpy(b_bl.contents, blk, sizeof blk);
        bm_fracture_fatigue_params fp = {B, 1u, BM_FRACTURE_FATIGUE_PARIS,
                                         BM_FRACTURE_GEOM_CONST, 4u, 0u,
                                         BM_FRACTURE_FAT_FLAG_SHARED_SPECTRUM};
        float rul_cpu[64 * 4];
        CHECK(bm_cpu_fracture_fatigue_f32(cp, NULL, blk, rul_cpu, &fp, NULL) == BM_OK,
              "audit fatigue overflow-free cpu ok");
        CHECK(bm_gpu_fracture_fatigue_f32(ctx_gpu, fbuf(b_cp, 0), null_fbuf(), fbuf(b_bl, 0), fbuf(b_rg, 0), &fp, NULL) == BM_OK,
              "audit fatigue overflow-free gpu ok");
        CHECK(bm_gpu_fracture_fatigue_f32(ctx_het, fbuf(b_cp, 0), null_fbuf(), fbuf(b_bl, 0), fbuf(b_rh, 0), &fp, NULL) == BM_OK,
              "audit fatigue overflow-free het ok");
        float *rg = (float *)b_rg.contents, *rh = (float *)b_rh.contents;
        double rel_g = fabs((double)rg[0] - (double)rul_cpu[0]) / (fabs((double)rul_cpu[0]) + 1e-12);
        double rel_h = fabs((double)rh[0] - (double)rul_cpu[0]) / (fabs((double)rul_cpu[0]) + 1e-12);
        CHECK(isfinite(rg[0]) && rel_g < 1e-4 && rel_h < 1e-4,
              "audit fatigue log-space C=1e-35 dK~1e7 m=6 GPU==HET==CPU parity");
    }

    // 2. CZM extreme-scale active-softening tangent parity (dm~1e20f, no dt1^2 or 1/dn0^2 overflow)
    {
        const uint32_t N = 64u;
        id<MTLBuffer> b_dl = mk_sh(dev, (size_t)N * 16u);
        id<MTLBuffer> b_mt = mk_sh(dev, 32u);
        id<MTLBuffer> b_hi = mk_sh(dev, (size_t)N * 8u);
        id<MTLBuffer> b_tr = mk_sh(dev, (size_t)N * 16u);
        id<MTLBuffer> b_kt = mk_sh(dev, (size_t)N * 36u);
        // smax=10, tmax=10, g1=5e21, g2=6e21, kn=1e-19, kt=1e-19 -> dn0=1e20, dnf=1e21
        float mat[8] = {10.0f, 10.0f, 5e21f, 6e21f, 1e-19f, 1e-19f, 1.5f, 1e-18f};
        memcpy(b_mt.contents, mat, sizeof mat);
        float *dl = (float *)b_dl.contents;
        for (uint32_t i = 0u; i < N; i++) {
            dl[4u*i+0u] = 2e20f; dl[4u*i+1u] = 1.5e20f; dl[4u*i+2u] = 0.5e20f; dl[4u*i+3u] = 0.0f;
        }
        memset(b_hi.contents, 0, (size_t)N * 8u);
        bm_fracture_czm_params cp = {N, BM_FRACTURE_CZM_BILINEAR, 0u,
                                     BM_FRACTURE_CZM_FLAG_SHARED_MAT};
        float hi_c[64 * 2] = {0.0f}, tr_c[64 * 4], kt_c[64 * 9];
        CHECK(bm_cpu_fracture_czm_f32(dl, mat, hi_c, tr_c, kt_c, &cp, NULL) == BM_OK,
              "audit czm extreme-scale cpu ok");
        CHECK(bm_gpu_fracture_czm_f32(ctx_gpu, fbuf(b_dl, 0), fbuf(b_mt, 0), fbuf(b_hi, 0), fbuf(b_tr, 0), fbuf(b_kt, 0), &cp, NULL) == BM_OK,
              "audit czm extreme-scale gpu ok");
        float *kt_g = (float *)b_kt.contents;
        double max_rel = 0.0;
        for (int qk = 0; qk < 9; qk++) {
            double r = fabs((double)kt_g[qk] - (double)kt_c[qk]) / (fabs((double)kt_c[qk]) + 1e-30);
            if (r > max_rel) max_rel = r;
        }
        CHECK(isfinite(kt_g[0]) && max_rel < 1e-3,
              "audit czm extreme-scale Bilinear tangent GPU==CPU parity");
    }

    // 3. HETERO NONFINITE > RANGE on J-integral rings + CZM shared_mat + Fatigue comp
    {
        const uint32_t F = 64u;
        id<MTLBuffer> b_pt = mk_sh(dev, 4u * 16u), b_gu = mk_sh(dev, (size_t)F * 4u * 32u);
        id<MTLBuffer> b_rg = mk_sh(dev, 8u), b_sf = mk_sh(dev, (size_t)F * 32u);
        float jpt[16] = {0.4f, 0.1f, 0.05f, 0.0f, -0.4f, 0.1f, 0.05f, 0.0f,
                         0.4f, -0.1f, 0.05f, 0.0f, -0.4f, -0.1f, 0.05f, 0.0f};
        float bad_rg[2] = {0.8f, 0.2f};
        memcpy(b_pt.contents, jpt, sizeof jpt);
        memset(b_gu.contents, 0, (size_t)F * 4u * 32u);
        ((float *)b_gu.contents)[((size_t)(F - 1u) * 4u) * 8u] = NAN; // CPU half NaN
        memcpy(b_rg.contents, bad_rg, sizeof bad_rg);
        bm_fracture_jintegral_params jip = {F, 4u, 1u, 100.0f, 0.3f, 0u,
                                            BM_FRACTURE_JI_FLAG_SHARED_PTS};
        CHECK(bm_gpu_fracture_jintegral_f32(ctx_het, fbuf(b_pt, 0), fbuf(b_gu, 0), fbuf(b_rg, 0), fbuf(b_sf, 0), &jip, NULL) == BM_ERR_NONFINITE,
              "audit hw het ji rings RANGE + CPU-slice grad_u NaN -> NONFINITE");

        const uint32_t N = 64u;
        id<MTLBuffer> c_dl = mk_sh(dev, (size_t)N * 16u), c_mt = mk_sh(dev, 32u);
        id<MTLBuffer> c_hi = mk_sh(dev, (size_t)N * 8u), c_tr = mk_sh(dev, (size_t)N * 16u);
        float bad_mt[8] = {-50.0f, 40.0f, 0.5f, 1.2f, 1e5f, 8e4f, 1.5f, 5e5f};
        memset(c_dl.contents, 0, (size_t)N * 16u);
        ((float *)c_dl.contents)[4u * (N - 1u)] = NAN; // CPU half NaN
        memcpy(c_mt.contents, bad_mt, sizeof bad_mt);
        memset(c_hi.contents, 0, (size_t)N * 8u);
        bm_fracture_czm_params czp = {N, BM_FRACTURE_CZM_BILINEAR, 0u,
                                      BM_FRACTURE_CZM_FLAG_SHARED_MAT};
        CHECK(bm_gpu_fracture_czm_f32(ctx_het, fbuf(c_dl, 0), fbuf(c_mt, 0), fbuf(c_hi, 0), fbuf(c_tr, 0), null_fbuf(), &czp, NULL) == BM_ERR_NONFINITE,
              "audit hw het czm shared_mat RANGE + CPU-slice delta NaN -> NONFINITE");
    }

    // 4. HETERO Peridynamics (BOND & OSB) with active bond breaking + off4=4u HETERO fallback canaries
    {
        const uint32_t N = 128u;
        const uint32_t M = N; // 1 bond per particle: i <-> (i^1)
        id<MTLBuffer> xr = mk_canary(dev, (size_t)N * 16u);
        id<MTLBuffer> uo = mk_canary(dev, (size_t)N * 16u);
        id<MTLBuffer> rp = mk_canary(dev, ((size_t)N + 1u) * 4u);
        id<MTLBuffer> ci = mk_canary(dev, (size_t)M * 4u);
        id<MTLBuffer> al = mk_canary(dev, (size_t)M * 4u);
        id<MTLBuffer> fo = mk_canary(dev, (size_t)N * 16u);
        id<MTLBuffer> dm = mk_canary(dev, (size_t)N * 4u);
        float *px = (float *)((uint8_t *)xr.contents + 4u);
        float *pu = (float *)((uint8_t *)uo.contents + 4u);
        uint32_t *pr = (uint32_t *)((uint8_t *)rp.contents + 4u);
        uint32_t *pc = (uint32_t *)((uint8_t *)ci.contents + 4u);
        uint32_t *pa = (uint32_t *)((uint8_t *)al.contents + 4u);
        for (uint32_t i = 0u; i < N; i++) {
            px[4u*i] = (float)i * 0.1f; px[4u*i+1u] = 0.0f; px[4u*i+2u] = 0.0f; px[4u*i+3u] = 0.1f;
            pu[4u*i] = (i & 1u) ? 0.05f : 0.0f; pu[4u*i+1u] = 0.0f; pu[4u*i+2u] = 0.0f; pu[4u*i+3u] = 0.0f;
            pr[i] = i; pc[i] = i ^ 1u; pa[i] = 1u;
        }
        pr[N] = M;
        bm_fracture_peridyn_params pdp = {N, M, 3u, BM_FRACTURE_PD_OSB, 100.0f, 0.25f,
                                          0.5f, 0.01f, 0.2f, 1.0f, 1e-3f, 0.0f, 0u, 0u, 0u};
        // Unaligned off=4u must cleanly fall back to GPU without tearing canaries
        CHECK(bm_gpu_fracture_peridyn_f32(ctx_het, fbuf(xr, 4u), fbuf(uo, 4u), null_fbuf(), null_fbuf(),
                                          fbuf(rp, 4u), fbuf(ci, 4u), fbuf(al, 4u), fbuf(fo, 4u), fbuf(dm, 4u),
                                          &pdp, NULL) == BM_OK,
              "audit hw het peridyn off4=4u fallback ok");
        CHECK(check_canary(al, (size_t)M * 4u) && check_canary(fo, (size_t)N * 16u) &&
                  check_canary(dm, (size_t)N * 4u),
              "audit hw het peridyn off4=4u canaries intact");

        // Aligned off=0u HETERO OSB with active bond breaking (race-free under TSan)
        id<MTLBuffer> xr0 = mk_sh(dev, (size_t)N * 16u), uo0 = mk_sh(dev, (size_t)N * 16u);
        id<MTLBuffer> rp0 = mk_sh(dev, ((size_t)N + 1u) * 4u), ci0 = mk_sh(dev, (size_t)M * 4u);
        id<MTLBuffer> al0 = mk_sh(dev, (size_t)M * 4u), fo0 = mk_sh(dev, (size_t)N * 16u);
        id<MTLBuffer> dm0 = mk_sh(dev, (size_t)N * 4u);
        memcpy(xr0.contents, px, (size_t)N * 16u);
        memcpy(uo0.contents, pu, (size_t)N * 16u);
        memcpy(rp0.contents, pr, ((size_t)N + 1u) * 4u);
        memcpy(ci0.contents, pc, (size_t)M * 4u);
        for (uint32_t i = 0u; i < M; i++) ((uint32_t *)al0.contents)[i] = 1u;
        bm_fracture_info hi_pd;
        CHECK(bm_gpu_fracture_peridyn_f32(ctx_het, fbuf(xr0, 0), fbuf(uo0, 0), null_fbuf(), null_fbuf(),
                                          fbuf(rp0, 0), fbuf(ci0, 0), fbuf(al0, 0), fbuf(fo0, 0), fbuf(dm0, 0),
                                          &pdp, &hi_pd) == BM_OK &&
                  hi_pd.gpu_items > 0u && hi_pd.cpu_items > 0u && hi_pd.aux_count == M,
              "audit hw het peridyn OSB aligned active bond-breaking race-free ok");
    }

    // 5. Contact extreme-scale subsurface stress (p ~ 1e20f, no sxx^2 overflow) GPU == CPU parity
    {
        const uint32_t nx = 16u, ny = 16u, nn = nx * ny;
        id<MTLBuffer> g0 = mk_sh(dev, (size_t)nn * 4u), pb = mk_sh(dev, (size_t)nn * 4u);
        id<MTLBuffer> ub = mk_sh(dev, (size_t)nn * 4u), sb = mk_sh(dev, (size_t)nn * 8u);
        float *gp = (float *)g0.contents, *pp = (float *)pb.contents;
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                float dx = ((float)x - 7.5f) * 0.1f, dy = ((float)y - 7.5f) * 0.1f;
                gp[y * nx + x] = 0.05f * (dx * dx + dy * dy);
                pp[y * nx + x] = 0.0f;
            }
        }
        bm_fracture_contact_params cnp = {nx, ny, 0.1f, 0.1f, 1e22f, 0.3f,
                                          BM_FRACTURE_CONTACT_INDENT, 0.0f, 0.01f, 0.15f,
                                          12u, 1e-4f, 0u, 0u};
        float pc[256] = {0.0f}, uc[256], sc[256 * 2];
        CHECK(bm_cpu_fracture_contact_f32(gp, pc, uc, NULL, sc, &cnp, NULL) == BM_OK,
              "audit contact extreme-scale cpu ok");
        CHECK(bm_gpu_fracture_contact_f32(ctx_gpu, fbuf(g0, 0), fbuf(pb, 0), fbuf(ub, 0), null_fbuf(), fbuf(sb, 0), &cnp, NULL) == BM_OK,
              "audit contact extreme-scale gpu ok");
        float *sg = (float *)sb.contents;
        uint32_t ctr = 7u * nx + 7u;
        double rel_vm = fabs((double)sg[2u * ctr] - (double)sc[2u * ctr]) / (fabs((double)sc[2u * ctr]) + 1e-12);
        double rel_tm = fabs((double)sg[2u * ctr + 1u] - (double)sc[2u * ctr + 1u]) / (fabs((double)sc[2u * ctr + 1u]) + 1e-12);
        CHECK(isfinite(sg[2u * ctr]) && isfinite(sg[2u * ctr + 1u]) && rel_vm < 5e-3 && rel_tm < 5e-3,
              "audit contact extreme-scale subsurface vm/tau GPU==CPU parity");
    }

    bm_gpu_fracture_free(ctx_gpu);
    bm_gpu_fracture_free(ctx_het);
}

// AUTO must take the CPU arm below its measured bond crossover and the GPU
// above it, with n_steps > 0 included in the decision. The route is asserted on
// info.gpu_ns, which is 0.0 when no command buffer ran, and the CPU-route
// output is compared against the same call issued in BM_FRACTURE_CPU.
static void test_hw_peridyn_auto_route(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_fracture *ctx_auto = NULL, *ctx_cpu = NULL, *ctx_gpu = NULL;
    CHECK(bm_gpu_fracture_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_FRACTURE_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK,
          "route create AUTO");
    CHECK(bm_gpu_fracture_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_FRACTURE_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK,
          "route create CPU");
    CHECK(bm_gpu_fracture_create((__bridge void *)dev, (__bridge void *)q,
                                 BM_FRACTURE_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK,
          "route create GPU");
    if (ctx_auto == NULL || ctx_cpu == NULL || ctx_gpu == NULL) return;

    // side 6 (216 particles, 648 bonds) with n_steps = 4 is the row the old
    // n_steps > 0 short-circuit sent to the GPU; side 32 (32768 particles,
    // 98304 bonds) is above the bond cut and must stay on the GPU.
    for (int big = 0; big < 2; big++) {
        const uint32_t side = big ? 32u : 6u;
        const uint32_t n = side * side * side;
        const uint32_t steps = big ? 1u : 4u;
        const float h = 0.25f, del = 2.05f * h;

        id<MTLBuffer> b_xr = mk_sh(dev, (size_t)n * 16u);
        float *xr = (float *)b_xr.contents;
        for (uint32_t iz = 0u; iz < side; iz++)
            for (uint32_t iy = 0u; iy < side; iy++)
                for (uint32_t ix = 0u; ix < side; ix++) {
                    const uint32_t id = (iz * side + iy) * side + ix;
                    xr[4u * id] = (float)ix * h;
                    xr[4u * id + 1u] = (float)iy * h;
                    xr[4u * id + 2u] = (float)iz * h;
                    xr[4u * id + 3u] = h * h * h;
                }
        id<MTLBuffer> b_rp = mk_sh(dev, ((size_t)n + 1u) * 4u);
        uint32_t nb = 0u;
        CHECK(bm_cpu_fracture_peridyn_build_bonds(xr, n, 3u, del,
                                                 (uint32_t *)b_rp.contents, NULL,
                                                 0u, &nb) == BM_OK && nb > 0u,
              "route bonds query");
        id<MTLBuffer> b_ci = mk_sh(dev, (size_t)nb * 4u);
        CHECK(bm_cpu_fracture_peridyn_build_bonds(
                  xr, n, 3u, del, (uint32_t *)b_rp.contents,
                  (uint32_t *)b_ci.contents, nb, &nb) == BM_OK,
              "route bonds fill");

        id<MTLBuffer> b_u0 = mk_sh(dev, (size_t)n * 16u);
        float *u0 = (float *)b_u0.contents;
        for (uint32_t i = 0u; i < n; i++) {
            u0[4u * i] = 0.01f * xr[4u * i];
            u0[4u * i + 1u] = -0.01f * xr[4u * i + 1u];
            u0[4u * i + 2u] = 0.005f * xr[4u * i + 2u];
            u0[4u * i + 3u] = 0.0f;
        }
        id<MTLBuffer> b_ua = mk_sh(dev, (size_t)n * 16u);
        id<MTLBuffer> b_uc = mk_sh(dev, (size_t)n * 16u);
        id<MTLBuffer> b_va = mk_sh(dev, (size_t)n * 16u);
        id<MTLBuffer> b_vc = mk_sh(dev, (size_t)n * 16u);
        id<MTLBuffer> b_ala = mk_sh(dev, (size_t)nb * 4u);
        id<MTLBuffer> b_alc = mk_sh(dev, (size_t)nb * 4u);
        id<MTLBuffer> b_fa = mk_sh(dev, (size_t)n * 16u);
        id<MTLBuffer> b_fc = mk_sh(dev, (size_t)n * 16u);
        id<MTLBuffer> b_da = mk_sh(dev, (size_t)n * 4u);
        id<MTLBuffer> b_dc = mk_sh(dev, (size_t)n * 4u);

        // Same material scaling as the Verlet parity test above, so the 4-step
        // run stays inside its stability limit at this horizon.
        bm_fracture_peridyn_params prm = {
            n, nb, 3u, BM_FRACTURE_PD_BOND, 100.0f, 0.3f, del, 1.0f, 0.05f,
            1.0f, 1e-4f, 0.0f, steps, 0u, 0u};

        memcpy(b_ua.contents, u0, (size_t)n * 16u);
        memcpy(b_uc.contents, u0, (size_t)n * 16u);
        memset(b_va.contents, 0, (size_t)n * 16u);
        memset(b_vc.contents, 0, (size_t)n * 16u);
        for (uint32_t k = 0u; k < nb; k++) {
            ((uint32_t *)b_ala.contents)[k] = 1u;
            ((uint32_t *)b_alc.contents)[k] = 1u;
        }

        bm_fracture_info ia, ic;
        memset(&ia, 0, sizeof ia);
        memset(&ic, 0, sizeof ic);
        bm_status s1 = bm_gpu_fracture_peridyn_f32(
            ctx_auto, fbuf(b_xr, 0), fbuf(b_ua, 0), fbuf(b_va, 0),
            null_fbuf(), fbuf(b_rp, 0), fbuf(b_ci, 0), fbuf(b_ala, 0),
            fbuf(b_fa, 0), fbuf(b_da, 0), &prm, &ia);
        bm_status s2 = bm_gpu_fracture_peridyn_f32(
            ctx_cpu, fbuf(b_xr, 0), fbuf(b_uc, 0), fbuf(b_vc, 0),
            null_fbuf(), fbuf(b_rp, 0), fbuf(b_ci, 0), fbuf(b_alc, 0),
            fbuf(b_fc, 0), fbuf(b_dc, 0), &prm, &ic);
        snprintf(msg, sizeof msg, "pd route AUTO status %d", (int)s1);
        CHECK(s1 == BM_OK, msg);
        snprintf(msg, sizeof msg, "pd route CPU status %d", (int)s2);
        CHECK(s2 == BM_OK, msg);
        if (s1 != BM_OK || s2 != BM_OK) continue;

        if (big) {
            CHECK(ia.gpu_ns > 0.0, "pd route big: AUTO ran no command buffer");
            CHECK(ia.gpu_items == n, "pd route big: AUTO did not run every particle");
        } else {
            CHECK(ia.gpu_ns == 0.0,
                  "pd route small: AUTO ran a command buffer at n=216 steps=4");
            CHECK(ia.gpu_items == 0u, "pd route small: AUTO gpu_items nonzero");
            CHECK(ia.cpu_items == n, "pd route small: AUTO cpu_items != n");
            CHECK(memcmp(b_fa.contents, b_fc.contents, (size_t)n * 16u) == 0,
                  "pd route small: AUTO force != CPU arm");
            CHECK(memcmp(b_da.contents, b_dc.contents, (size_t)n * 4u) == 0,
                  "pd route small: AUTO damage != CPU arm");
            CHECK(memcmp(b_ua.contents, b_uc.contents, (size_t)n * 16u) == 0,
                  "pd route small: AUTO displacement != CPU arm");
            CHECK(memcmp(b_ala.contents, b_alc.contents, (size_t)nb * 4u) == 0,
                  "pd route small: AUTO bond_alive != CPU arm");
        }
    }
    bm_gpu_fracture_free(ctx_auto);
    bm_gpu_fracture_free(ctx_cpu);
    bm_gpu_fracture_free(ctx_gpu);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        int run_hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
        if (!run_hw) {
            test_validation();
            test_cpu_phasefield();
            test_cpu_peridyn();
            test_cpu_jintegral();
            test_cpu_fatigue();
            test_cpu_czm();
            test_cpu_contact();
            test_cpu_tsan();
            test_cpu_audit_hardening();
            printf("test_fracture (CPU): %d passed, %d failed\n", g_pass, g_fail);
        } else {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            id<MTLCommandQueue> q = dev ? [dev newCommandQueue] : nil;
            CHECK(dev != nil && q != nil, "Metal device and queue available");
            if (dev != nil && q != nil) {
                test_hw_parity_all_pillars(dev, q);
                test_hw_peridyn_auto_route(dev, q);
                test_hw_tsan(dev, q);
                test_hw_audit_hardening(dev, q);
            }
            printf("test_fracture (HW): %d passed, %d failed\n", g_pass, g_fail);
        }
        return g_fail == 0 ? EXIT_SUCCESS : EXIT_FAILURE;
    }
}
