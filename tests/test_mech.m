// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/mech.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

static int g_fail = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            g_fail++;                                                          \
        }                                                                      \
    } while (0)

static double rel_l2(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        if (!isfinite(a[i]) || !isfinite(b[i])) return INFINITY;
        double diff = (double)a[i] - (double)b[i];
        num += diff * diff;
        den += (double)b[i] * (double)b[i];
    }
    return den > 1e-24 ? sqrt(num / den) : sqrt(num);
}

static uint64_t rng_next(uint64_t *st)
{
    uint64_t x = *st;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *st = x;
    return x * 0x2545F4914F6CDD1Dull;
}

static float rng_u01(uint64_t *st)
{
    return (float)((rng_next(st) >> 40) * (1.0 / 16777216.0));
}

// Builds a standard 3D braced space frame (N nodes, M elements) for tests.
static void make_test_frame(uint32_t n_nodes, uint32_t n_elems, uint64_t *seed,
                            float *xyz, uint32_t *enodes, float *eprops,
                            uint32_t *bcm, float *loads)
{
    // 2x2 plan tower of n_nodes/4 stories (or chain for small n_nodes)
    uint32_t stories = n_nodes >= 8u ? (n_nodes / 4u) : 1u;
    for (uint32_t i = 0u; i < n_nodes; i++) {
        if (n_nodes >= 8u) {
            uint32_t st = i / 4u, c = i % 4u;
            xyz[i * 3u + 0u] = (c & 1u) ? 4.0f : 0.0f;
            xyz[i * 3u + 1u] = (c & 2u) ? 3.5f : 0.0f;
            xyz[i * 3u + 2u] = (float)st * 3.0f;
        } else {
            xyz[i * 3u + 0u] = (float)i * 2.0f;
            xyz[i * 3u + 1u] = 0.0f;
            xyz[i * 3u + 2u] = 0.0f;
        }
        for (uint32_t d = 0u; d < 6u; d++) {
            uint32_t fix = (n_nodes >= 8u) ? (i < 4u ? 1u : 0u) : (i == 0u ? 1u : 0u);
            bcm[i * 6u + d] = fix;
            loads[i * 6u + d] =
                fix ? 0.0f : ((rng_u01(seed) - 0.5f) * (d < 3u ? 20e3f : 5e3f));
        }
    }
    uint32_t e = 0u;
    if (n_nodes >= 8u) {
        for (uint32_t st = 0u; st + 1u < stories && e < n_elems; st++) {
            uint32_t base = st * 4u, top = (st + 1u) * 4u;
            for (uint32_t c = 0u; c < 4u && e < n_elems; c++) {
                enodes[e * 2u] = base + c;
                enodes[e * 2u + 1u] = top + c;
                e++;
            }
            const uint32_t edges[4][2] = {{0, 1}, {1, 3}, {3, 2}, {2, 0}};
            for (uint32_t k = 0u; k < 4u && e < n_elems; k++) {
                enodes[e * 2u] = top + edges[k][0];
                enodes[e * 2u + 1u] = top + edges[k][1];
                e++;
            }
            if (e < n_elems) {
                enodes[e * 2u] = base + 0u;
                enodes[e * 2u + 1u] = top + 1u;
                e++;
            }
            if (e < n_elems) {
                enodes[e * 2u] = base + 2u;
                enodes[e * 2u + 1u] = top + 3u;
                e++;
            }
        }
        // Connect any remaining nodes
        for (uint32_t i = stories * 4u; i < n_nodes && e < n_elems; i++) {
            enodes[e * 2u] = i - 4u;
            enodes[e * 2u + 1u] = i;
            e++;
        }
    }
    while (e < n_elems) {
        uint32_t a = e % (n_nodes - 1u);
        enodes[e * 2u] = a;
        enodes[e * 2u + 1u] = a + 1u;
        e++;
    }
    for (uint32_t k = 0u; k < n_elems; k++) {
        float *pr = eprops + (size_t)k * 12u;
        pr[0] = 2.1e11f * (0.9f + 0.2f * rng_u01(seed)); // E
        pr[1] = 8.1e10f * (0.9f + 0.2f * rng_u01(seed)); // G
        pr[2] = 0.012f;  // A
        pr[3] = 1.8e-4f; // Iy
        pr[4] = 2.4e-4f; // Iz
        pr[5] = 8.0e-5f; // J
        pr[6] = 0.8333333f;
        pr[7] = 0.8333333f;
        pr[8] = 0.15f;
        pr[9] = 0.12f;
        pr[10] = 0.1f * (rng_u01(seed) - 0.5f);
        pr[11] = 0.10f;
    }
}

// Assemble exact Hermite cubic Euler column Ke and consistent Kg for 4 BCs:
// bc_kind: 0=pinned-pinned (K=1), 1=fixed-free (K=2),
//          2=fixed-fixed (K=0.5), 3=fixed-pinned (K=0.699156)
static uint32_t make_euler_column(uint32_t n_elems, double L, double EI,
                                  int bc_kind, float *ke_out, float *kg_out)
{
    uint32_t n_nodes = n_elems + 1u;
    uint32_t raw_d = 2u * n_nodes;
    int fix[64];
    memset(fix, 0, sizeof fix);
    if (bc_kind == 0) { // pinned-pinned: w(0)=0, w(L)=0
        fix[0] = 1; fix[2u * n_elems] = 1;
    } else if (bc_kind == 1) { // fixed-free: w(0)=0, th(0)=0
        fix[0] = 1; fix[1] = 1;
    } else if (bc_kind == 2) { // fixed-fixed: w(0)=th(0)=w(L)=th(L)=0
        fix[0] = 1; fix[1] = 1; fix[2u * n_elems] = 1; fix[2u * n_elems + 1u] = 1;
    } else { // fixed-pinned: w(0)=th(0)=w(L)=0
        fix[0] = 1; fix[1] = 1; fix[2u * n_elems] = 1;
    }
    int dof_map[64];
    uint32_t n_free = 0u;
    for (uint32_t d = 0u; d < raw_d; d++) {
        dof_map[d] = fix[d] ? -1 : (int)(n_free++);
    }
    double *Ke = (double *)calloc((size_t)n_free * n_free, sizeof(double));
    double *Kg = (double *)calloc((size_t)n_free * n_free, sizeof(double));
    double le = L / (double)n_elems;
    double ke_loc[4][4] = {
        {12.0, 6.0 * le, -12.0, 6.0 * le},
        {6.0 * le, 4.0 * le * le, -6.0 * le, 2.0 * le * le},
        {-12.0, -6.0 * le, 12.0, -6.0 * le},
        {6.0 * le, 2.0 * le * le, -6.0 * le, 4.0 * le * le},
    };
    double kg_loc[4][4] = {
        {36.0, 3.0 * le, -36.0, 3.0 * le},
        {3.0 * le, 4.0 * le * le, -3.0 * le, -le * le},
        {-36.0, -3.0 * le, 36.0, -3.0 * le},
        {3.0 * le, -le * le, -3.0 * le, 4.0 * le * le},
    };
    double c_ke = EI / (le * le * le);
    double c_kg = 1.0 / (30.0 * le);
    for (uint32_t e = 0u; e < n_elems; e++) {
        uint32_t gidx[4] = {2u * e, 2u * e + 1u, 2u * e + 2u, 2u * e + 3u};
        for (int a = 0; a < 4; a++) {
            int ra = dof_map[gidx[a]];
            if (ra < 0) continue;
            for (int b = 0; b < 4; b++) {
                int cb = dof_map[gidx[b]];
                if (cb < 0) continue;
                Ke[(size_t)ra * n_free + (size_t)cb] += c_ke * ke_loc[a][b];
                Kg[(size_t)ra * n_free + (size_t)cb] += c_kg * kg_loc[a][b];
            }
        }
    }
    for (size_t i = 0u; i < (size_t)n_free * n_free; i++) {
        ke_out[i] = (float)Ke[i];
        kg_out[i] = (float)Kg[i];
    }
    free(Ke);
    free(Kg);
    return n_free;
}

// ---------------------------------------------------------------------------
// CPU Analytical Proofs & Validation Tests
// ---------------------------------------------------------------------------

static void test_validation_cpu(void)
{
    printf("  [cpu] strict ARG -> NONFINITE -> RANGE validation...\n");
    CHECK(bm_mech_frame3d_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_mech_plate_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_mech_seismic_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_mech_buckling_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_mech_topopt_params_check(NULL) == BM_ERR_ARG);
    CHECK(bm_mech_resp_spec_params_check(NULL) == BM_ERR_ARG);

    bm_mech_plate_params pp = {
        .nx = 9u, .ny = 9u, .lx = -1.0f, .ly = NAN, .thickness = 0.1f,
        .young_e = 1e9f, .poisson_nu = 0.3f, .shear_kappa = 0.833f,
        .bc_edges = {0, 0, 0, 0}, .max_iters = 20u, .tol = 1e-6f
    };
    CHECK(bm_mech_plate_params_check(&pp) == BM_ERR_NONFINITE);
    pp.ly = 1.0f;
    CHECK(bm_mech_plate_params_check(&pp) == BM_ERR_RANGE);
    pp.lx = 1.0f;
    pp.bc_edges[0] = pp.bc_edges[1] = pp.bc_edges[2] = pp.bc_edges[3] =
        BM_MECH_PLATE_BC_FREE;
    CHECK(bm_mech_plate_params_check(&pp) == BM_ERR_RANGE);
    // Derived overflow check (1e38 thickness)
    pp.bc_edges[0] = BM_MECH_PLATE_BC_CLAMPED;
    pp.thickness = 1e30f;
    CHECK(bm_mech_plate_params_check(&pp) == BM_ERR_RANGE);

    bm_mech_seismic_params sp = {
        .batch = 1u, .n_stories = 2u, .n_steps = 10u, .dt = -0.1f,
        .rayleigh_m = INFINITY, .rayleigh_k = 0.0f, .hht_alpha = 0.0f
    };
    CHECK(bm_mech_seismic_params_check(&sp) == BM_ERR_NONFINITE);
    sp.rayleigh_m = 0.0f;
    CHECK(bm_mech_seismic_params_check(&sp) == BM_ERR_RANGE);
    sp.dt = 1e-25f; // c0 = 1/(0.25 * dt^2) overflows float32 -> RANGE
    CHECK(bm_mech_seismic_params_check(&sp) == BM_ERR_RANGE);

    bm_mech_topopt_params tp = {
        .nx = 8u, .ny = 4u, .nz = 1u, .young_e0 = 1.0f, .young_emin = 2.0f,
        .poisson_nu = NAN, .penal = 3.0f, .volfrac = 0.5f, .n_iters = 2u
    };
    CHECK(bm_mech_topopt_params_check(&tp) == BM_ERR_NONFINITE);
    tp.poisson_nu = 0.3f;
    CHECK(bm_mech_topopt_params_check(&tp) == BM_ERR_RANGE);

    bm_mech_resp_spec_params rp = {
        .batch = 1u, .n_steps = 16u, .n_periods = 4u, .n_modes = 0u,
        .dt = -1.0f, .default_damping = NAN
    };
    CHECK(bm_mech_resp_spec_params_check(&rp) == BM_ERR_NONFINITE);
    rp.default_damping = 0.05f;
    CHECK(bm_mech_resp_spec_params_check(&rp) == BM_ERR_RANGE);

    // NONFINITE > RANGE in data buffers (index 0 has RANGE, last has NaN)
    float per[4] = {-1.0f, 0.2f, 0.5f, NAN};
    float ag[16] = {0};
    float sa[4] = {0};
    rp.dt = 0.01f;
    CHECK(bm_cpu_mech_resp_spec_f32(ag, per, NULL, NULL, NULL, sa, NULL, NULL,
                                    NULL, NULL, &rp, NULL) == BM_ERR_NONFINITE);
    per[3] = 1.0f;
    CHECK(bm_cpu_mech_resp_spec_f32(ag, per, NULL, NULL, NULL, sa, NULL, NULL,
                                    NULL, NULL, &rp, NULL) == BM_ERR_RANGE);
    // Overlap check -> BM_ERR_ARG
    CHECK(bm_cpu_mech_resp_spec_f32(ag, per, NULL, NULL, NULL, ag, NULL, NULL,
                                    NULL, NULL, &rp, NULL) == BM_ERR_ARG);
}

static void test_frame3d_cpu(void)
{
    printf("  [cpu] Pillar 1: 3D Timoshenko cantilever, Euler limit, propped cantilever, equilibrium...\n");
    // 1. Exact Timoshenko cantilever (1 element along +X, tip load Py and Pz)
    const float L = 2.5f, E = 2.0e11f, G = 8.0e10f, A = 0.04f;
    const float Iy = 1.2e-4f, Iz = 1.6e-4f, J = 2.0e-4f;
    const float ky = 5.0f / 6.0f, kz = 0.75f;
    const float Py = 15000.0f, Pz = -9000.0f;
    float xyz[6] = {0, 0, 0, L, 0, 0};
    uint32_t en[2] = {0, 1};
    float ep[12] = {E, G, A, Iy, Iz, J, ky, kz, 0.1f, 0.1f, 0.0f, 0.1f};
    uint32_t bcm[12] = {1, 1, 1, 1, 1, 1, 0, 0, 0, 0, 0, 0};
    float ld[12] = {0, 0, 0, 0, 0, 0, 0, Py, Pz, 0, 0, 0};
    float dp[12], ef[12], es[1], rc[12];
    bm_mech_frame3d_params fp = {1u, 2u, 1u, 1u, 0u};
    CHECK(bm_cpu_mech_frame3d_f32(xyz, en, ep, bcm, ld, dp, ef, es, rc, &fp,
                                  NULL) == BM_OK);

    double wy_exact = (double)Py * L * L * L / (3.0 * E * Iz) +
                      (double)Py * L / ((double)ky * G * A);
    double tz_exact = (double)Py * L * L / (2.0 * E * Iz);
    double wz_exact = (double)Pz * L * L * L / (3.0 * E * Iy) +
                      (double)Pz * L / ((double)kz * G * A);
    double ty_exact = -(double)Pz * L * L / (2.0 * E * Iy);
    double err_wy = fabs((double)dp[7] - wy_exact) / fabs(wy_exact);
    double err_tz = fabs((double)dp[11] - tz_exact) / fabs(tz_exact);
    double err_wz = fabs((double)dp[8] - wz_exact) / fabs(wz_exact);
    double err_ty = fabs((double)dp[10] - ty_exact) / fabs(ty_exact);
    CHECK(err_wy < 1e-5);
    CHECK(err_tz < 1e-5);
    CHECK(err_wz < 1e-5);
    CHECK(err_ty < 1e-5);
    // Exact global force & moment equilibrium
    CHECK(fabs((double)rc[1] + (double)Py) < 1e-3 * fabs((double)Py));
    CHECK(fabs((double)rc[2] + (double)Pz) < 1e-3 * fabs((double)Pz));
    CHECK(fabs((double)rc[5] + (double)L * (double)Py) < 1e-3 * fabs((double)L * Py));
    CHECK(fabs((double)rc[4] - (double)L * (double)Pz) < 1e-3 * fabs((double)L * Pz));

    // 2. Exact Euler-Bernoulli limit (ky = kz = 0 AND ky = kz = 1e10)
    ep[6] = 0.0f; ep[7] = 0.0f;
    CHECK(bm_cpu_mech_frame3d_f32(xyz, en, ep, bcm, ld, dp, NULL, NULL, NULL,
                                  &fp, NULL) == BM_OK);
    double wy_eb = (double)Py * L * L * L / (3.0 * E * Iz);
    CHECK(fabs((double)dp[7] - wy_eb) / fabs(wy_eb) < 1e-5);
    ep[6] = 1e10f; ep[7] = 1e10f;
    CHECK(bm_cpu_mech_frame3d_f32(xyz, en, ep, bcm, ld, dp, NULL, NULL, NULL,
                                  &fp, NULL) == BM_OK);
    CHECK(fabs((double)dp[7] - wy_eb) / fabs(wy_eb) < 1e-5);

    // 3. Statically indeterminate propped cantilever (uniform load q -> R_B = 3/8 q L)
    const uint32_t ne_pc = 4u, nn_pc = 5u;
    const double q_udl = -12000.0, L_pc = 8.0, le_pc = L_pc / ne_pc;
    float xyz_pc[15] = {0}, ep_pc[48] = {0}, ld_pc[30] = {0}, dp_pc[30], rc_pc[30];
    uint32_t en_pc[8], bc_pc[30] = {0};
    for (uint32_t i = 0u; i < nn_pc; i++) xyz_pc[i * 3u] = (float)(i * le_pc);
    // Node 0 fixed (all 6), node 4 pinned in uy (DOF 1)
    for (uint32_t d = 0u; d < 6u; d++) bc_pc[d] = 1u;
    bc_pc[(nn_pc - 1u) * 6u + 1u] = 1u;
    // Exact work-equivalent consistent nodal loads for UDL q along +y
    for (uint32_t e = 0u; e < ne_pc; e++) {
        en_pc[e * 2u] = e; en_pc[e * 2u + 1u] = e + 1u;
        float *pr = ep_pc + e * 12u;
        pr[0] = E; pr[1] = G; pr[2] = A; pr[3] = Iy; pr[4] = Iz; pr[5] = J;
        pr[6] = 0.0f; pr[7] = 0.0f; // Euler-Bernoulli exact propped cantilever
        ld_pc[e * 6u + 1u] += (float)(0.5 * q_udl * le_pc);
        ld_pc[e * 6u + 5u] += (float)(q_udl * le_pc * le_pc / 12.0);
        ld_pc[(e + 1u) * 6u + 1u] += (float)(0.5 * q_udl * le_pc);
        ld_pc[(e + 1u) * 6u + 5u] += (float)(-q_udl * le_pc * le_pc / 12.0);
    }
    bm_mech_frame3d_params fpc = {1u, nn_pc, ne_pc, 1u, 0u};
    CHECK(bm_cpu_mech_frame3d_f32(xyz_pc, en_pc, ep_pc, bc_pc, ld_pc, dp_pc,
                                  NULL, NULL, rc_pc, &fpc, NULL) == BM_OK);
    // Reaction at B (node 4, Fy): R_B = -3/8 * q_udl * L_pc (upward resisting downward q)
    double rb_exact = -0.375 * q_udl * L_pc;
    double ra_exact = -0.625 * q_udl * L_pc;
    double ma_exact = -0.125 * q_udl * L_pc * L_pc;
    CHECK(fabs((double)rc_pc[(nn_pc - 1u) * 6u + 1u] - rb_exact) / fabs(rb_exact) < 1e-5);
    CHECK(fabs((double)rc_pc[1] - ra_exact) / fabs(ra_exact) < 1e-5);
    CHECK(fabs((double)rc_pc[5] - ma_exact) / fabs(ma_exact) < 1e-5);

    // 4. Batched 3D braced space frame: global equilibrium & 1T == 10T parity
    const uint32_t B = 16u, N = 12u, M = 24u, D = 6u * N;
    float *b_xyz = (float *)malloc((size_t)B * N * 12u);
    uint32_t *b_en = (uint32_t *)malloc((size_t)B * M * 8u);
    float *b_ep = (float *)malloc((size_t)B * M * 48u);
    uint32_t *b_bc = (uint32_t *)malloc((size_t)B * D * 4u);
    float *b_ld = (float *)malloc((size_t)B * D * 4u);
    float *d1 = (float *)malloc((size_t)B * D * 4u);
    float *d10 = (float *)malloc((size_t)B * D * 4u);
    float *rc1 = (float *)malloc((size_t)B * D * 4u);
    uint64_t seed = 0x187F01ull;
    for (uint32_t b = 0u; b < B; b++) {
        make_test_frame(N, M, &seed, b_xyz + (size_t)b * N * 3u,
                        b_en + (size_t)b * M * 2u, b_ep + (size_t)b * M * 12u,
                        b_bc + (size_t)b * D, b_ld + (size_t)b * D);
    }
    bm_mech_frame3d_params f1 = {B, N, M, 1u, 0u};
    bm_mech_frame3d_params f10 = {B, N, M, 10u, 0u};
    CHECK(bm_cpu_mech_frame3d_f32(b_xyz, b_en, b_ep, b_bc, b_ld, d1, NULL, NULL,
                                  rc1, &f1, NULL) == BM_OK);
    CHECK(bm_cpu_mech_frame3d_f32(b_xyz, b_en, b_ep, b_bc, b_ld, d10, NULL,
                                  NULL, NULL, &f10, NULL) == BM_OK);
    CHECK(rel_l2(d1, d10, (size_t)B * D) < 1e-6);

    // Check global force and moment equilibrium on frame 0
    double sf[3] = {0}, sm[3] = {0}, fnrm = 0.0;
    for (uint32_t i = 0u; i < N; i++) {
        double fx = (double)b_ld[i * 6u + 0u] + (double)rc1[i * 6u + 0u];
        double fy = (double)b_ld[i * 6u + 1u] + (double)rc1[i * 6u + 1u];
        double fz = (double)b_ld[i * 6u + 2u] + (double)rc1[i * 6u + 2u];
        double mx = (double)b_ld[i * 6u + 3u] + (double)rc1[i * 6u + 3u];
        double my = (double)b_ld[i * 6u + 4u] + (double)rc1[i * 6u + 4u];
        double mz = (double)b_ld[i * 6u + 5u] + (double)rc1[i * 6u + 5u];
        double px = b_xyz[i * 3u], py = b_xyz[i * 3u + 1u], pz = b_xyz[i * 3u + 2u];
        sf[0] += fx; sf[1] += fy; sf[2] += fz;
        sm[0] += mx + (py * fz - pz * fy);
        sm[1] += my + (pz * fx - px * fz);
        sm[2] += mz + (px * fy - py * fx);
        fnrm += fabs(b_ld[i * 6u]) + fabs(b_ld[i * 6u + 1u]) + fabs(b_ld[i * 6u + 2u]);
    }
    CHECK(sqrt(sf[0] * sf[0] + sf[1] * sf[1] + sf[2] * sf[2]) < 1e-4 * fnrm);
    CHECK(sqrt(sm[0] * sm[0] + sm[1] * sm[1] + sm[2] * sm[2]) < 1e-4 * fnrm * 10.0);

    free(b_xyz); free(b_en); free(b_ep); free(b_bc);
    free(b_ld); free(d1); free(d10); free(rc1);
}

static void test_plate_cpu(void)
{
    printf("  [cpu] Pillar 2: Mindlin-Reissner Navier (thin h/a=0.01 & thick h/a=0.20), symmetry, rest...\n");
    const uint32_t nx = 33u, ny = 33u;
    const size_t nn = (size_t)nx * ny;
    float *q = (float *)malloc(nn * 4u);
    float *u1 = (float *)malloc(3u * nn * 4u);
    float *u10 = (float *)malloc(3u * nn * 4u);
    float *mom = (float *)malloc(3u * nn * 4u);
    float *shr = (float *)malloc(2u * nn * 4u);

    // 1. Zero-load rest state
    memset(q, 0, nn * 4u);
    bm_mech_plate_params pp = {
        .nx = nx, .ny = ny, .lx = 2.0f, .ly = 2.0f, .thickness = 0.02f,
        .young_e = 2.0e11f, .poisson_nu = 0.3f, .shear_kappa = 5.0f / 6.0f,
        .bc_edges = {0, 0, 0, 0}, .max_iters = 64u, .tol = 1e-6f,
        .threads = 1u, .flags = BM_MECH_PLATE_FLAG_MG
    };
    CHECK(bm_cpu_mech_plate_f32(q, u1, mom, shr, &pp, NULL) == BM_OK);
    double max_rest = 0.0;
    for (size_t i = 0u; i < 3u * nn; i++) {
        if (fabs((double)u1[i]) > max_rest) max_rest = fabs((double)u1[i]);
        if (fabs((double)mom[i]) > max_rest) max_rest = fabs((double)mom[i]);
    }
    CHECK(max_rest == 0.0);

    // 2. Thin Kirchhoff plate h/a = 0.01 (a = 2.0, b = 2.0, h = 0.02)
    const double q0 = 1000.0;
    for (uint32_t iy = 0u; iy < ny; iy++) {
        double y = (double)iy * pp.ly / (double)(ny - 1u);
        for (uint32_t ix = 0u; ix < nx; ix++) {
            double x = (double)ix * pp.lx / (double)(nx - 1u);
            q[(size_t)iy * nx + ix] =
                (float)(q0 * sin(M_PI * x / pp.lx) * sin(M_PI * y / pp.ly));
        }
    }
    pp.max_iters = 200u;
    pp.tol = 1e-6f;
    CHECK(bm_cpu_mech_plate_f32(q, u1, mom, shr, &pp, NULL) == BM_OK);
    double D_thin = (double)pp.young_e * pow(pp.thickness, 3.0) /
                    (12.0 * (1.0 - pp.poisson_nu * pp.poisson_nu));
    double G_thin = (double)pp.young_e / (2.0 * (1.0 + pp.poisson_nu));
    double S_thin = (double)pp.shear_kappa * G_thin * pp.thickness;
    double ab2 = 1.0 / (pp.lx * pp.lx) + 1.0 / (pp.ly * pp.ly);
    double w_thin_exact =
        (q0 / (D_thin * pow(M_PI, 4.0) * ab2 * ab2)) *
        (1.0 + (D_thin * M_PI * M_PI * ab2) / S_thin);
    double w_thin_mid = (double)u1[(size_t)(ny / 2u) * nx + (nx / 2u)];
    double err_thin = fabs(w_thin_mid - w_thin_exact) / w_thin_exact;
    CHECK(err_thin < 5e-3); // Zero shear locking! (O(h_x^2) ~ 0.16% on 33x33)

    // Symmetry check: w(x, y) == w(a-x, y) == w(x, b-y)
    double sym_err = 0.0;
    for (uint32_t iy = 0u; iy < ny; iy++) {
        for (uint32_t ix = 0u; ix < nx; ix++) {
            double v0 = u1[(size_t)iy * nx + ix];
            double vx = u1[(size_t)iy * nx + (nx - 1u - ix)];
            double vy = u1[(size_t)(ny - 1u - iy) * nx + ix];
            sym_err = fmax(sym_err, fmax(fabs(v0 - vx), fabs(v0 - vy)));
        }
    }
    CHECK(sym_err / w_thin_exact < 2e-4);

    // 3. Thick Mindlin rectangular plate h/a = 0.20 (a = 2.0, b = 3.0, h = 0.40)
    pp.ly = 3.0f; pp.thickness = 0.40f;
    for (uint32_t iy = 0u; iy < ny; iy++) {
        double y = (double)iy * pp.ly / (double)(ny - 1u);
        for (uint32_t ix = 0u; ix < nx; ix++) {
            double x = (double)ix * pp.lx / (double)(nx - 1u);
            q[(size_t)iy * nx + ix] =
                (float)(q0 * sin(M_PI * x / pp.lx) * sin(M_PI * y / pp.ly));
        }
    }
    CHECK(bm_cpu_mech_plate_f32(q, u1, NULL, NULL, &pp, NULL) == BM_OK);
    pp.threads = 10u;
    CHECK(bm_cpu_mech_plate_f32(q, u10, NULL, NULL, &pp, NULL) == BM_OK);
    CHECK(rel_l2(u1, u10, 3u * nn) < 1e-6);

    double D_thk = (double)pp.young_e * pow(pp.thickness, 3.0) /
                   (12.0 * (1.0 - pp.poisson_nu * pp.poisson_nu));
    double S_thk = (double)pp.shear_kappa * G_thin * pp.thickness;
    double ab2_r = 1.0 / (pp.lx * pp.lx) + 1.0 / (pp.ly * pp.ly);
    double w_thk_exact =
        (q0 / (D_thk * pow(M_PI, 4.0) * ab2_r * ab2_r)) *
        (1.0 + (D_thk * M_PI * M_PI * ab2_r) / S_thk);
    double w_thk_mid = (double)u1[(size_t)(ny / 2u) * nx + (nx / 2u)];
    CHECK(fabs(w_thk_mid - w_thk_exact) / w_thk_exact < 3e-3);

    free(q); free(u1); free(u10); free(mom); free(shr);
}

static void test_seismic_cpu(void)
{
    printf("  [cpu] Pillar 3: Undamped energy conservation, Duhamel harmonic, Bouc-Wen z_max, energy balance...\n");
    // 1. Undamped linear free vibration energy conservation (Newmark avg accel)
    const uint32_t Nt_fv = 400u;
    float ag_zero[400] = {0};
    float props_sdof[8] = {2.0f, 50.0f, 1.0f, 1.0f, 0.5f, 0.5f, 2.0f, 0.1f};
    float init_fv[2] = {1.0f, 0.0f};
    float sum_fv[4], fd_fv[1], fv_fv[1], eng_fv[5];
    bm_mech_seismic_params sp = {
        .batch = 1u, .n_stories = 1u, .n_steps = Nt_fv, .dt = 0.005f,
        .rayleigh_m = 0.0f, .rayleigh_k = 0.0f, .hht_alpha = 0.0f,
        .max_newton = 8u, .newton_tol = 1e-7f, .threads = 1u, .flags = 0u
    };
    CHECK(bm_cpu_mech_seismic_f32(props_sdof, ag_zero, init_fv, sum_fv, fd_fv,
                                  fv_fv, NULL, eng_fv, &sp, NULL) == BM_OK);
    double E0 = 0.5 * 50.0 * 1.0 * 1.0;
    double E_end = (double)eng_fv[1] + (double)eng_fv[2];
    CHECK(fabs(E_end - E0) / E0 < 1e-5);

    // 2. Exact Duhamel linear harmonic steady-state amplification |H(r)|
    // Use smooth adiabatic tanh ramp envelope so transient overshoot vanishes cleanly.
    const double wn = sqrt(50.0 / 2.0); // 5 rad/s
    const double zeta = 0.25;
    const double r_freq = 0.8;
    const double wf = r_freq * wn;
    const uint32_t Nt_h = 4000u;
    float *ag_h = (float *)malloc(Nt_h * 4u);
    for (uint32_t k = 0u; k < Nt_h; k++) {
        double t = (double)k * 0.005;
        double env = tanh(t / 3.0);
        ag_h[k] = (float)(env * sin(wf * t));
    }
    sp.n_steps = Nt_h;
    sp.rayleigh_m = (float)(2.0 * zeta * wn);
    CHECK(bm_cpu_mech_seismic_f32(props_sdof, ag_h, NULL, sum_fv, NULL, NULL,
                                  NULL, NULL, &sp, NULL) == BM_OK);
    double H_exact = 1.0 / sqrt(pow(1.0 - r_freq * r_freq, 2.0) +
                                pow(2.0 * zeta * r_freq, 2.0));
    double H_num = (double)sum_fv[0] * wn * wn;
    CHECK(fabs(H_num - H_exact) / H_exact < 5e-3);
    free(ag_h);

    // 3. Bouc-Wen ultimate yield strength limit z_max = (A / (beta + gamma))^(1/n)
    const uint32_t Nt_bw = 800u;
    float ag_ramp[800];
    for (uint32_t k = 0u; k < Nt_bw; k++) ag_ramp[k] = -120.0f; // push well past yield (47.5)
    float props_bw[8] = {1.0f, 100.0f, 0.05f, 1.0f, 3.0f, 1.0f, 2.0f, 0.5f};
    // z_max = (1 / 4)^(1/2) = 0.5 -> hysteretic restoring force saturates at (1-alpha)*k*z_max = 47.5
    sp.n_steps = Nt_bw; sp.dt = 0.005f;
    sp.rayleigh_m = 20.0f; // overdamped so velocity settles while drifting monotonically
    float sum_bw[4], fd_bw[1], eng_bw[5];
    CHECK(bm_cpu_mech_seismic_f32(props_bw, ag_ramp, NULL, sum_bw, fd_bw, NULL,
                                  NULL, eng_bw, &sp, NULL) == BM_OK);
    double z_max_exact = pow(1.0 / (3.0 + 1.0), 1.0 / 2.0);
    // At large drift u_end, base shear = alpha*k*u + (1-alpha)*k*z_max
    double bs_expected = 0.05 * 100.0 * fabs((double)fd_bw[0]) +
                         0.95 * 100.0 * z_max_exact;
    CHECK(fabs((double)sum_bw[1] - bs_expected) / bs_expected < 1e-2);

    // 4. Exact energy balance E_in = E_k + E_e + E_d + E_h on 6-story hysteretic building + 1T == 10T
    const uint32_t B = 16u, Ns = 6u, Nt = 256u;
    float *pr = (float *)malloc((size_t)B * Ns * 32u);
    float *ag = (float *)malloc((size_t)Nt * 4u);
    float *s1 = (float *)malloc((size_t)B * 16u);
    float *s10 = (float *)malloc((size_t)B * 16u);
    float *en1 = (float *)malloc((size_t)B * 20u);
    uint64_t seed = 0x187E03ull;
    for (uint32_t k = 0u; k < Nt; k++) {
        double t = (double)k * 0.01;
        ag[k] = (float)(6.0 * sin(8.0 * t) * exp(-0.4 * t) +
                        3.0 * sin(19.0 * t) * exp(-0.6 * t));
    }
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t st_i = 0u; st_i < Ns; st_i++) {
            float *q = pr + ((size_t)b * Ns + st_i) * 8u;
            q[0] = 1.0e5f * (0.9f + 0.2f * rng_u01(&seed));
            q[1] = 2.0e7f * (1.2f - 0.1f * (float)st_i);
            q[2] = 0.10f;
            q[3] = 1.0f;
            q[4] = 120.0f;
            q[5] = 40.0f;
            q[6] = 2.0f;
            q[7] = 0.04f;
        }
    }
    bm_mech_seismic_params sm = {
        .batch = B, .n_stories = Ns, .n_steps = Nt, .dt = 0.01f,
        .rayleigh_m = 0.4f, .rayleigh_k = 0.002f, .hht_alpha = 0.0f,
        .max_newton = 10u, .newton_tol = 1e-6f, .threads = 1u,
        .flags = BM_MECH_SEISMIC_FLAG_SHARED_AG
    };
    CHECK(bm_cpu_mech_seismic_f32(pr, ag, NULL, s1, NULL, NULL, NULL, en1, &sm,
                                  NULL) == BM_OK);
    sm.threads = 10u;
    CHECK(bm_cpu_mech_seismic_f32(pr, ag, NULL, s10, NULL, NULL, NULL, NULL,
                                  &sm, NULL) == BM_OK);
    CHECK(rel_l2(s1, s10, (size_t)B * 4u) < 1e-6);

    for (uint32_t b = 0u; b < B; b++) {
        double ein = en1[b * 5u + 0u];
        double esum = (double)en1[b * 5u + 1u] + (double)en1[b * 5u + 2u] +
                      (double)en1[b * 5u + 3u] + (double)en1[b * 5u + 4u];
        CHECK(fabs(ein - esum) / fmax(fabs(ein), 1.0) < 1e-4);
        CHECK(en1[b * 5u + 4u] > 0.0f); // positive hysteretic dissipation
    }
    free(pr); free(ag); free(s1); free(s10); free(en1);
}

static void test_buckling_cpu(void)
{
    printf("  [cpu] Pillar 4: All 4 Euler column BCs, Kg-orthogonality, Rayleigh quotient, modal...\n");
    const double L = 4.0, EI = 2.0e6;
    const double K_eff[4] = {1.0, 2.0, 0.5, 0.6991556596428412};
    for (int bc = 0; bc < 4; bc++) {
        float Ke[32 * 32], Kg[32 * 32];
        uint32_t N = make_euler_column(14u, L, EI, bc, Ke, Kg);
        float lam[32], modes[32 * 32], resid[32];
        bm_mech_buckling_params bp = {1u, N, N, BM_MECH_BUCKLING_GEOMETRIC, 1u, 0u};
        CHECK(bm_cpu_mech_buckling_f32(Ke, Kg, lam, modes, resid, &bp, NULL) ==
              BM_OK);
        double pcr_exact = M_PI * M_PI * EI / pow(K_eff[bc] * L, 2.0);
        double err_cr = fabs((double)lam[0] - pcr_exact) / pcr_exact;
        CHECK(err_cr < 1e-4);
        // Check Kg-orthonormality and Rayleigh quotient on first 4 modes
        for (uint32_t i = 0u; i < 4u; i++) {
            for (uint32_t j = 0u; j < 4u; j++) {
                double q_kg = 0.0, q_ke = 0.0;
                for (uint32_t r = 0u; r < N; r++) {
                    for (uint32_t c = 0u; c < N; c++) {
                        double pr = modes[i * N + r], pc = modes[j * N + c];
                        q_kg += pr * (double)Kg[r * N + c] * pc;
                        q_ke += pr * (double)Ke[r * N + c] * pc;
                    }
                }
                double target_kg = (i == j) ? 1.0 : 0.0;
                CHECK(fabs(q_kg - target_kg) < 1e-4);
                if (i == j) {
                    double rq = q_ke / q_kg;
                    CHECK(fabs(rq - (double)lam[i]) / fabs((double)lam[i]) < 1e-5);
                }
            }
            CHECK(resid[i] < 1e-5f);
        }
    }

    // Free-vibration MODAL test on 8-DOF uniform spring-mass chain (exact closed form)
    const uint32_t Nm = 8u;
    float K_m[64] = {0}, M_m[64] = {0}, lam_m[8];
    const double km = 100.0, mm = 2.0;
    for (uint32_t i = 0u; i < Nm; i++) {
        M_m[i * Nm + i] = (float)mm;
        K_m[i * Nm + i] = (float)(i + 1u < Nm ? 2.0 * km : km);
        if (i + 1u < Nm) {
            K_m[i * Nm + i + 1u] = (float)(-km);
            K_m[(i + 1u) * Nm + i] = (float)(-km);
        }
    }
    bm_mech_buckling_params bmp = {1u, Nm, Nm, BM_MECH_BUCKLING_MODAL, 1u, 0u};
    CHECK(bm_cpu_mech_buckling_f32(K_m, M_m, lam_m, NULL, NULL, &bmp, NULL) ==
          BM_OK);
    for (uint32_t k = 0u; k < Nm; k++) {
        double w_ex =
            2.0 * sqrt(km / mm) * sin((2.0 * (double)k + 1.0) * M_PI / (2.0 * (2.0 * Nm + 1.0)));
        double w2_ex = w_ex * w_ex;
        CHECK(fabs((double)lam_m[k] - w2_ex) / w2_ex < 1e-5);
    }
}

static void test_topopt_cpu(void)
{
    printf("  [cpu] Pillar 5: SIMP exact FD gradient, volume fraction, monotonic compliance (2D & 3D)...\n");
    // 1. Exact central finite-difference sensitivity gradient identity on 2D Q4 (6x4)
    const uint32_t nx = 6u, ny = 4u;
    const size_t ne = (size_t)nx * ny;
    const size_t nn = (size_t)(nx + 1u) * (ny + 1u), nd = 2u * nn;
    uint32_t *bcm = (uint32_t *)calloc(nd, sizeof(uint32_t));
    float *ld = (float *)calloc(nd, sizeof(float));
    float *rho0 = (float *)malloc(ne * 4u);
    float *rho_o = (float *)malloc(ne * 4u);
    float *sens = (float *)malloc(ne * 4u);
    float ch[1];
    // Cantilever: left edge ix == 0 fixed in u and v; downward load at right mid-height
    for (uint32_t iy = 0u; iy <= ny; iy++) {
        bcm[(size_t)iy * (nx + 1u)] = 1u;
        bcm[nn + (size_t)iy * (nx + 1u)] = 1u;
    }
    ld[nn + (size_t)(ny / 2u) * (nx + 1u) + nx] = -1.0f;
    uint64_t seed = 0x18705ull;
    for (size_t e = 0u; e < ne; e++) rho0[e] = 0.55f + 0.30f * rng_u01(&seed);

    bm_mech_topopt_params tp = {
        .nx = nx, .ny = ny, .nz = 1u, .young_e0 = 1.0f, .young_emin = 1e-9f,
        .poisson_nu = 0.3f, .penal = 3.0f, .volfrac = 0.5f, .rho_min = 1e-3f,
        .r_min = 0.0f, .move_limit = 0.2f, .n_iters = 1u, .cg_iters = 200u,
        .cg_tol = 1e-7f, .threads = 1u,
        .flags = BM_MECH_TOPOPT_FLAG_NO_UPDATE | BM_MECH_TOPOPT_FLAG_FIXED_CG
    };
    CHECK(bm_cpu_mech_topopt_f32(bcm, ld, rho0, rho_o, NULL, sens, ch, &tp,
                                 NULL) == BM_OK);
    const float eps = 5e-3f;
    const size_t probe_elems[4] = {0u, 7u, 14u, ne - 2u};
    for (int k = 0; k < 4; k++) {
        size_t pe = probe_elems[k];
        float saved = rho0[pe];
        bm_mech_info ip, im;
        rho0[pe] = saved + eps;
        CHECK(bm_cpu_mech_topopt_f32(bcm, ld, rho0, rho_o, NULL, NULL, NULL, &tp,
                                     &ip) == BM_OK);
        rho0[pe] = saved - eps;
        CHECK(bm_cpu_mech_topopt_f32(bcm, ld, rho0, rho_o, NULL, NULL, NULL, &tp,
                                     &im) == BM_OK);
        rho0[pe] = saved;
        double fd = (ip.total_value - im.total_value) / (2.0 * (double)eps);
        double rel_g = fabs(fd - (double)sens[pe]) / fmax(fabs(fd), 1e-6);
        CHECK(rel_g < 5e-3);
    }

    // 2. Classic 2D MBB beam: monotonic compliance reduction, exact Vf, box bounds
    tp.nx = 24u; tp.ny = 12u; tp.r_min = 1.5f; tp.n_iters = 8u;
    tp.cg_iters = 120u; tp.cg_tol = 1e-5f; tp.flags = 0u;
    size_t ne2 = (size_t)tp.nx * tp.ny;
    size_t nn2 = (size_t)(tp.nx + 1u) * (tp.ny + 1u), nd2 = 2u * nn2;
    uint32_t *bc2 = (uint32_t *)calloc(nd2, sizeof(uint32_t));
    float *ld2 = (float *)calloc(nd2, sizeof(float));
    float *ro2 = (float *)malloc(ne2 * 4u);
    float ch2[8];
    for (uint32_t iy = 0u; iy <= tp.ny; iy++) bc2[(size_t)iy * (tp.nx + 1u)] = 1u;
    bc2[nn2 + tp.nx] = 1u; // roller at bottom-right
    ld2[nn2 + (size_t)tp.ny * (tp.nx + 1u)] = -1.0f; // load at top-left
    CHECK(bm_cpu_mech_topopt_f32(bc2, ld2, NULL, ro2, NULL, NULL, ch2, &tp,
                                 NULL) == BM_OK);
    double vsum = 0.0;
    for (size_t e = 0u; e < ne2; e++) {
        CHECK(ro2[e] >= tp.rho_min - 1e-6f && ro2[e] <= 1.0f + 1e-6f);
        vsum += (double)ro2[e];
    }
    CHECK(fabs(vsum / (double)ne2 - (double)tp.volfrac) < 1e-5);
    CHECK(ch2[7] < ch2[0] * 0.75f);
    for (int it = 1; it < 8; it++) CHECK(ch2[it] <= ch2[it - 1] * 1.01f);

    // 3. 3D H8 Cantilever compliance reduction + Vf
    bm_mech_topopt_params tp3 = {
        .nx = 8u, .ny = 4u, .nz = 3u, .young_e0 = 1.0f, .young_emin = 1e-6f,
        .poisson_nu = 0.3f, .penal = 3.0f, .volfrac = 0.4f, .rho_min = 1e-3f,
        .r_min = 1.3f, .move_limit = 0.2f, .n_iters = 5u, .cg_iters = 80u,
        .cg_tol = 1e-5f, .threads = 4u, .flags = 0u
    };
    size_t ne3 = 8u * 4u * 3u, nn3 = 9u * 5u * 4u, nd3 = 3u * nn3;
    uint32_t *bc3 = (uint32_t *)calloc(nd3, sizeof(uint32_t));
    float *ld3 = (float *)calloc(nd3, sizeof(float));
    float *ro3 = (float *)malloc(ne3 * 4u);
    float ch3[5];
    for (uint32_t iz = 0u; iz <= 3u; iz++) {
        for (uint32_t iy = 0u; iy <= 4u; iy++) {
            size_t ni = ((size_t)iz * 5u + iy) * 9u;
            bc3[ni] = bc3[nn3 + ni] = bc3[2u * nn3 + ni] = 1u;
        }
    }
    for (uint32_t iz = 0u; iz <= 3u; iz++) {
        size_t ni = ((size_t)iz * 5u + 2u) * 9u + 8u;
        ld3[nn3 + ni] = -1.0f;
    }
    CHECK(bm_cpu_mech_topopt_f32(bc3, ld3, NULL, ro3, NULL, NULL, ch3, &tp3,
                                 NULL) == BM_OK);
    double v3 = 0.0;
    for (size_t e = 0u; e < ne3; e++) v3 += (double)ro3[e];
    CHECK(fabs(v3 / (double)ne3 - 0.4) < 1e-5);
    CHECK(ch3[4] < ch3[0] * 0.85f);

    free(bcm); free(ld); free(rho0); free(rho_o); free(sens);
    free(bc2); free(ld2); free(ro2); free(bc3); free(ld3); free(ro3);
}

static void test_resp_spec_cpu(void)
{
    printf("  [cpu] Pillar 6: PGA rigid limit, PGD long-period limit, CQC PSD/SRSS/coherent...\n");
    const uint32_t Nt = 512u;
    const float dt = 0.01f;
    float ag[512];
    double pga = 0.0, ug = 0.0, vg = 0.0, pgd = 0.0;
    // Smooth zero-mean Ricker-like acceleration pulse
    for (uint32_t k = 0u; k < Nt; k++) {
        double t = (double)k * dt - 1.5;
        double a = (1.0 - 16.0 * t * t) * exp(-8.0 * t * t) * 5.0;
        if (k == 0u) a = 0.0;
        ag[k] = (float)a;
        if (fabs((double)ag[k]) > pga) pga = fabs((double)ag[k]);
        if (k > 0u) {
            double ak = (double)ag[k - 1u], ak1 = (double)ag[k];
            ug += dt * vg + (dt * dt / 6.0) * (2.0 * ak + ak1);
            vg += 0.5 * dt * (ak + ak1);
            if (fabs(ug) > pgd) pgd = fabs(ug);
        }
    }
    // Periods: rigid (1e-3), modes (0.2, 0.205, 0.5, 2.0, 2.0), long-period (1e4)
    float periods[7] = {1e-3f, 0.20f, 0.205f, 0.50f, 2.0f, 2.0f, 1e4f};
    float damp[7] = {0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f, 0.05f};
    uint32_t midx_coh[2] = {4u, 5u}; // identical periods & damping -> rho_01 = 1!
    float mw_coh[2] = {1.0f, 1.0f};
    float sa[7], sv[7], sd[7], rho4[4], mc[2];
    bm_mech_resp_spec_params rp = {
        .batch = 1u, .n_steps = Nt, .n_periods = 7u, .n_modes = 2u, .dt = dt,
        .default_damping = 0.05f, .threads = 1u,
        .flags = BM_MECH_RESP_SPEC_FLAG_SHARED_MODES
    };
    CHECK(bm_cpu_mech_resp_spec_f32(ag, periods, damp, midx_coh, mw_coh, sa, sv,
                                    sd, rho4, mc, &rp, NULL) == BM_OK);
    // Rigid PGA limit (T = 1e-3s) & Long-period PGD limit (T = 1e4s)
    CHECK(fabs((double)sa[0] - pga) / pga < 2e-3);
    CHECK(fabs((double)sd[6] - pgd) / pgd < 2e-4);
    // Coherent-sum limit: r = 1, zeta_i = zeta_j -> rho = [[1,1],[1,1]], CQC = 2*Sa, SRSS = sqrt(2)*Sa
    CHECK(fabs(rho4[0] - 1.0f) < 1e-6f && fabs(rho4[1] - 1.0f) < 1e-6f &&
          fabs(rho4[2] - 1.0f) < 1e-6f && fabs(rho4[3] - 1.0f) < 1e-6f);
    CHECK(fabs((double)mc[0] - 2.0 * (double)sa[4]) / (2.0 * sa[4]) < 1e-5);
    CHECK(fabs((double)mc[1] - sqrt(2.0) * (double)sa[4]) / (sqrt(2.0) * sa[4]) < 1e-5);

    // Well-separated SRSS limit + 5x5 CQC symmetry & PSD check
    uint32_t midx5[5] = {0u, 1u, 2u, 3u, 6u};
    float rho25[25], mc5[2];
    rp.n_modes = 5u;
    CHECK(bm_cpu_mech_resp_spec_f32(ag, periods, damp, midx5, NULL, sa, NULL,
                                    NULL, rho25, mc5, &rp, NULL) == BM_OK);
    for (int i = 0; i < 5; i++) {
        CHECK(fabs(rho25[i * 5 + i] - 1.0f) < 1e-6f);
        for (int j = 0; j < 5; j++) {
            CHECK(fabs(rho25[i * 5 + j] - rho25[j * 5 + i]) < 1e-6f);
            CHECK(rho25[i * 5 + j] >= 0.0f && rho25[i * 5 + j] <= 1.0f + 1e-6f);
        }
    }
    // Well-separated modes (T=1e-3 vs T=1e4): rho -> 0
    CHECK(rho25[0 * 5 + 4] < 1e-6f);
    // Closely-spaced modes (0.20 vs 0.205): significant positive cross-correlation
    CHECK(rho25[1 * 5 + 2] > 0.8f);
    // PSD check via Cholesky on rho25 + 1e-6*I
    double L[25] = {0};
    int psd_ok = 1;
    for (int i = 0; i < 5; i++) {
        for (int j = 0; j <= i; j++) {
            double s = (double)rho25[i * 5 + j] + (i == j ? 1e-6 : 0.0);
            for (int k = 0; k < j; k++) s -= L[i * 5 + k] * L[j * 5 + k];
            if (i == j) { if (s <= 0.0) psd_ok = 0; else L[i * 5 + j] = sqrt(s); }
            else L[i * 5 + j] = s / L[j * 5 + j];
        }
    }
    CHECK(psd_ok);
}

static void *cpu_tsan_worker(void *arg)
{
    uint32_t tid = (uint32_t)(uintptr_t)arg;
    uint64_t seed = 0x518700ull + tid * 97ull;
    // Frame3D + Seismic + Buckling + RespSpec concurrently on disjoint memory
    float xyz[24], ep[144], ld[48], dp[48];
    uint32_t en[24], bc[48];
    make_test_frame(8u, 12u, &seed, xyz, en, ep, bc, ld);
    bm_mech_frame3d_params fp = {1u, 8u, 12u, 2u, 0u};
    for (int r = 0; r < 6; r++) {
        CHECK(bm_cpu_mech_frame3d_f32(xyz, en, ep, bc, ld, dp, NULL, NULL, NULL,
                                      &fp, NULL) == BM_OK);
    }
    float ke[64], kg[64], lam[8];
    uint32_t nb = make_euler_column(4u, 3.0, 1e6, 0, ke, kg);
    bm_mech_buckling_params bp = {1u, nb, nb, BM_MECH_BUCKLING_GEOMETRIC, 2u, 0u};
    for (int r = 0; r < 6; r++) {
        CHECK(bm_cpu_mech_buckling_f32(ke, kg, lam, NULL, NULL, &bp, NULL) ==
              BM_OK);
    }
    float ag[64] = {0}, per[8] = {0.1f, 0.2f, 0.3f, 0.5f, 0.8f, 1.0f, 1.5f, 2.0f};
    float sa[8];
    for (int k = 1; k < 64; k++) ag[k] = sinf(0.2f * (float)k);
    bm_mech_resp_spec_params rp = {1u, 64u, 8u, 4u, 0.01f, 0.05f, 2u, 0u};
    for (int r = 0; r < 6; r++) {
        CHECK(bm_cpu_mech_resp_spec_f32(ag, per, NULL, NULL, NULL, sa, NULL,
                                        NULL, NULL, NULL, &rp, NULL) == BM_OK);
    }
    return NULL;
}

static void test_cpu_audit_hardening(void)
{
    printf("  [cpu] Audit hardening: TopOpt extreme E0/Emin, Seismic FIXED_NEWTON, RespSpec high-w & huge-R...\n");
    // 1. TopOpt extreme Young's modulus bounds -> BM_ERR_RANGE (no silent diag=0 or Inf)
    bm_mech_topopt_params tp = {
        .nx = 4u, .ny = 4u, .nz = 1u, .young_e0 = 1e38f, .young_emin = 1.0f,
        .poisson_nu = 0.3f, .penal = 3.0f, .volfrac = 0.5f, .n_iters = 1u
    };
    CHECK(bm_mech_topopt_params_check(&tp) == BM_ERR_RANGE);
    tp.young_e0 = 1.0f;
    tp.young_emin = 1e-38f;
    CHECK(bm_mech_topopt_params_check(&tp) == BM_ERR_RANGE);

    // 2. Seismic FIXED_NEWTON final iterate consistency (u, v, z, R, Cv synchronized)
    float pr_fn[8] = {1.0e5f, 2.0e7f, 0.10f, 1.0f, 80.0f, 25.0f, 2.0f, 0.04f};
    float ag_fn[128];
    for (uint32_t k = 0u; k < 128u; k++) {
        ag_fn[k] = 5.0f * sinf(0.12f * (float)k) * expf(-0.004f * (float)k);
    }
    float su_fn[4], en_fn[5], su_ad[4], en_ad[5];
    bm_mech_seismic_params sf = {
        .batch = 1u, .n_stories = 1u, .n_steps = 128u, .dt = 0.01f,
        .rayleigh_m = 0.3f, .rayleigh_k = 0.002f, .hht_alpha = 0.0f,
        .max_newton = 6u, .newton_tol = 1e-6f, .threads = 1u,
        .flags = BM_MECH_SEISMIC_FLAG_FIXED_NEWTON
    };
    CHECK(bm_cpu_mech_seismic_f32(pr_fn, ag_fn, NULL, su_fn, NULL, NULL, NULL,
                                  en_fn, &sf, NULL) == BM_OK);
    sf.flags = 0u;
    CHECK(bm_cpu_mech_seismic_f32(pr_fn, ag_fn, NULL, su_ad, NULL, NULL, NULL,
                                  en_ad, &sf, NULL) == BM_OK);
    CHECK(rel_l2(su_fn, su_ad, 4u) < 1e-4);
    double ein_fn = (double)en_fn[0];
    double esum_fn = (double)en_fn[1] + (double)en_fn[2] + (double)en_fn[3] +
                     (double)en_fn[4];
    CHECK(fabs(ein_fn - esum_fn) / fmax(fabs(ein_fn), 1.0) < 1e-4);

    // 3. RespSpec high-frequency (w ~ 6.28e13, w^3 > FLT_MAX) & huge-amplitude CQC/SRSS
    float ag_hi[16];
    for (uint32_t k = 0u; k < 16u; k++) ag_hi[k] = sinf(0.4f * (float)k);
    float per_hi[2] = {1e-13f, 2e-13f};
    float sa_hi[2], mc_hi[2];
    bm_mech_resp_spec_params rhi = {
        .batch = 1u, .n_steps = 16u, .n_periods = 2u, .n_modes = 2u,
        .dt = 1e-12f, .default_damping = 0.05f, .threads = 1u, .flags = 0u
    };
    CHECK(bm_cpu_mech_resp_spec_f32(ag_hi, per_hi, NULL, NULL, NULL, sa_hi,
                                    NULL, NULL, NULL, mc_hi, &rhi, NULL) ==
          BM_OK);
    CHECK(isfinite(sa_hi[0]) && isfinite(sa_hi[1]) && isfinite(mc_hi[0]) &&
          isfinite(mc_hi[1]));
    float ag_big[16];
    for (uint32_t k = 0u; k < 16u; k++) ag_big[k] = 1e24f * sinf(0.4f * (float)k);
    float per_big[2] = {0.2f, 0.25f};
    bm_mech_resp_spec_params rbig = {
        .batch = 1u, .n_steps = 16u, .n_periods = 2u, .n_modes = 2u,
        .dt = 0.01f, .default_damping = 0.05f, .threads = 1u, .flags = 0u
    };
    CHECK(bm_cpu_mech_resp_spec_f32(ag_big, per_big, NULL, NULL, NULL, sa_hi,
                                    NULL, NULL, NULL, mc_hi, &rbig, NULL) ==
          BM_OK);
    CHECK(isfinite(mc_hi[0]) && mc_hi[0] > 1e23f && isfinite(mc_hi[1]) &&
          mc_hi[1] > 1e23f);
}

static void test_cpu_concurrency(void)
{
    printf("  [cpu] 4-thread CPU TSan concurrency stress...\n");
    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker,
                             (void *)(uintptr_t)i) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}

// ===========================================================================
// Hardware Test Suite (GPU, HETERO, AUTO, Private, Single-CB Encode, TSan)
// ===========================================================================

static id<MTLBuffer> new_shared_buf(id<MTLDevice> dev, size_t bytes,
                                    const void *src)
{
    size_t sz = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> b = [dev newBufferWithLength:sz
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    if (src && bytes > 0u) memcpy(b.contents, src, bytes);
    else memset(b.contents, 0, sz);
    return b;
}

static id<MTLBuffer> new_canary_buf(id<MTLDevice> dev, size_t payload_bytes,
                                    size_t off, const void *src)
{
    size_t total = off + payload_bytes + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    CHECK(b != nil);
    uint8_t *raw = (uint8_t *)b.contents;
    memset(raw, 0xA5, total);
    if (src && payload_bytes > 0u) memcpy(raw + off, src, payload_bytes);
    else if (payload_bytes > 0u) memset(raw + off, 0, payload_bytes);
    return b;
}

static void check_canaries(id<MTLBuffer> b, size_t off, size_t payload_bytes)
{
    const uint8_t *raw = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        CHECK(raw[i] == 0xA5u);
    }
    for (size_t i = 0u; i < 64u; i++) {
        CHECK(raw[off + payload_bytes + i] == 0xA5u);
    }
}

static id<MTLBuffer> make_private_copy(id<MTLDevice> dev,
                                       id<MTLCommandQueue> q,
                                       const void *src, size_t bytes)
{
    size_t sz = bytes > 0u ? bytes : 4u;
    id<MTLBuffer> pbuf =
        [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    CHECK(pbuf != nil);
    if (src && bytes > 0u) {
        id<MTLBuffer> stg = new_shared_buf(dev, sz, src);
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:stg
              sourceOffset:0u
                  toBuffer:pbuf
         destinationOffset:0u
                      size:bytes];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
        CHECK(cb.status == MTLCommandBufferStatusCompleted);
    }
    return pbuf;
}

static void read_private_buf(id<MTLDevice> dev, id<MTLCommandQueue> q,
                             id<MTLBuffer> pbuf, void *dst, size_t bytes)
{
    id<MTLBuffer> stg =
        [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    CHECK(stg != nil);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pbuf
          sourceOffset:0u
              toBuffer:stg
     destinationOffset:0u
                  size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);
    memcpy(dst, stg.contents, bytes);
}

static inline bm_mech_buf mbuf(id<MTLBuffer> b, size_t off)
{
    bm_mech_buf r = {(__bridge void *)b, off};
    return r;
}

static inline bm_mech_buf mbuf_null(void)
{
    bm_mech_buf r = {NULL, 0u};
    return r;
}

static void test_hw_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] Parity across 1T/10T/CPU/GPU/HETERO/AUTO and all kernel tiers...\n");
    char msg[2048] = {0};
    bm_gpu_mech *ctx_gpu = NULL, *ctx_cpu = NULL, *ctx_het = NULL, *ctx_auto = NULL;
    bm_status cst = bm_gpu_mech_create((__bridge void *)dev, (__bridge void *)q,
                                       BM_MECH_GPU, &ctx_gpu, msg, sizeof(msg));
    if (cst != BM_OK) {
        fprintf(stderr, "bm_gpu_mech_create(GPU) failed (%d): %s\n", (int)cst, msg);
        g_fail++;
        return;
    }
    CHECK(bm_gpu_mech_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MECH_CPU, &ctx_cpu, msg, sizeof(msg)) == BM_OK);
    CHECK(bm_gpu_mech_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MECH_HETERO, &ctx_het, msg, sizeof(msg)) == BM_OK);
    CHECK(bm_gpu_mech_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MECH_AUTO, &ctx_auto, msg, sizeof(msg)) == BM_OK);
    bm_gpu_mech *ctxs[4] = {ctx_cpu, ctx_gpu, ctx_het, ctx_auto};

    // --- Pillar 1: frame3d (Tier A banded SRAM + Tier B wide dense fallback) ---
    for (int tier = 0; tier < 2; tier++) {
        uint32_t B = (tier == 0) ? 16u : 4u;
        uint32_t N = (tier == 0) ? 12u : 32u;
        uint32_t M = (tier == 0) ? 20u : 72u;
        uint32_t D = 6u * N;
        uint32_t flags = (tier == 0) ? 0u : BM_MECH_FRAME3D_FLAG_SHARED_TOPO;
        uint32_t topo_b = (flags & BM_MECH_FRAME3D_FLAG_SHARED_TOPO) ? 1u : B;
        float *xyz = (float *)malloc((size_t)topo_b * N * 3u * 4u);
        uint32_t *en = (uint32_t *)malloc((size_t)topo_b * M * 2u * 4u);
        float *ep = (float *)malloc((size_t)B * M * 12u * 4u);
        uint32_t *bc = (uint32_t *)malloc((size_t)topo_b * D * 4u);
        float *ld = (float *)malloc((size_t)B * D * 4u);
        float *dp_ref = (float *)malloc((size_t)B * D * 4u);
        float *ef_ref = (float *)malloc((size_t)B * M * 12u * 4u);
        float *es_ref = (float *)malloc((size_t)B * M * 4u);
        float *rx_ref = (float *)malloc((size_t)B * D * 4u);
        uint64_t seed = 0x187F01ull + (uint64_t)tier * 77u;
        for (uint32_t b = 0u; b < B; b++) {
            float *bx = (b < topo_b) ? xyz + (size_t)b * N * 3u : NULL;
            uint32_t *be = (b < topo_b) ? en + (size_t)b * M * 2u : NULL;
            uint32_t *bb = (b < topo_b) ? bc + (size_t)b * D : NULL;
            float tmp_x[64 * 3]; uint32_t tmp_e[256 * 2]; uint32_t tmp_b[384];
            make_test_frame(N, M, &seed, bx ? bx : tmp_x, be ? be : tmp_e,
                            ep + (size_t)b * M * 12u, bb ? bb : tmp_b,
                            ld + (size_t)b * D);
            if (tier == 1 && b == 0u && be) {
                // Force wide bandwidth > SRAM limit: connect node 0 to node N-1
                be[(M - 1u) * 2u + 0u] = 0u;
                be[(M - 1u) * 2u + 1u] = N - 1u;
            }
        }
        bm_mech_frame3d_params fp = {B, N, M, 1u, flags};
        bm_mech_info ref_info;
        CHECK(bm_cpu_mech_frame3d_f32(xyz, en, ep, bc, ld, dp_ref, ef_ref,
                                      es_ref, rx_ref, &fp, &ref_info) == BM_OK);
        fp.threads = 0u;
        id<MTLBuffer> b_xyz = new_shared_buf(dev, (size_t)topo_b * N * 12u, xyz);
        id<MTLBuffer> b_en = new_shared_buf(dev, (size_t)topo_b * M * 8u, en);
        id<MTLBuffer> b_ep = new_shared_buf(dev, (size_t)B * M * 48u, ep);
        id<MTLBuffer> b_bc = new_shared_buf(dev, (size_t)topo_b * D * 4u, bc);
        id<MTLBuffer> b_ld = new_shared_buf(dev, (size_t)B * D * 4u, ld);
        id<MTLBuffer> b_dp = new_shared_buf(dev, (size_t)B * D * 4u, NULL);
        id<MTLBuffer> b_ef = new_shared_buf(dev, (size_t)B * M * 48u, NULL);
        id<MTLBuffer> b_es = new_shared_buf(dev, (size_t)B * M * 4u, NULL);
        id<MTLBuffer> b_rx = new_shared_buf(dev, (size_t)B * D * 4u, NULL);
        for (int cm = 0; cm < 4; cm++) {
            memset(b_dp.contents, 0, (size_t)B * D * 4u);
            memset(b_ef.contents, 0, (size_t)B * M * 48u);
            memset(b_es.contents, 0, (size_t)B * M * 4u);
            memset(b_rx.contents, 0, (size_t)B * D * 4u);
            bm_mech_info hi;
            CHECK(bm_gpu_mech_frame3d_f32(ctxs[cm], mbuf(b_xyz, 0), mbuf(b_en, 0),
                                          mbuf(b_ep, 0), mbuf(b_bc, 0),
                                          mbuf(b_ld, 0), mbuf(b_dp, 0),
                                          mbuf(b_ef, 0), mbuf(b_es, 0),
                                          mbuf(b_rx, 0), &fp, &hi) == BM_OK);
            CHECK(hi.gpu_items + hi.cpu_items == B);
            CHECK(rel_l2((const float *)b_dp.contents, dp_ref, (size_t)B * D) < 5e-4);
            CHECK(rel_l2((const float *)b_ef.contents, ef_ref, (size_t)B * M * 12u) < 5e-4);
            CHECK(rel_l2((const float *)b_es.contents, es_ref, (size_t)B * M) < 5e-4);
            CHECK(rel_l2((const float *)b_rx.contents, rx_ref, (size_t)B * D) < 5e-4);
            CHECK(fabs(hi.total_value - ref_info.total_value) /
                  fmax(fabs(ref_info.total_value), 1e-6) < 1e-3);
        }
        free(xyz); free(en); free(ep); free(bc); free(ld);
        free(dp_ref); free(ef_ref); free(es_ref); free(rx_ref);
    }

    // --- Pillar 2: plate (Block-Jacobi PCG + Geometric Multigrid PCG) ---
    for (int use_mg = 0; use_mg < 2; use_mg++) {
        uint32_t nx = 33u, ny = (use_mg == 0) ? 25u : 33u;
        size_t nn = (size_t)nx * ny;
        float *q_in = (float *)malloc(nn * 4u);
        float *d_ref = (float *)malloc(3u * nn * 4u);
        float *m_ref = (float *)malloc(3u * nn * 4u);
        float *s_ref = (float *)malloc(2u * nn * 4u);
        for (uint32_t iy = 0u; iy < ny; iy++) {
            for (uint32_t ix = 0u; ix < nx; ix++) {
                double sx = sin(M_PI * (double)ix / (double)(nx - 1u));
                double sy = sin(M_PI * (double)iy / (double)(ny - 1u));
                q_in[(size_t)iy * nx + ix] = (float)(1000.0 * (0.5 + sx * sy));
            }
        }
        bm_mech_plate_params plp = {
            .nx = nx, .ny = ny, .lx = 4.0f, .ly = 3.2f, .thickness = 0.25f,
            .young_e = 30e9f, .poisson_nu = 0.25f, .shear_kappa = 5.0f / 6.0f,
            .bc_edges = {BM_MECH_PLATE_BC_CLAMPED,
                         BM_MECH_PLATE_BC_SIMPLY_SUPPORTED,
                         BM_MECH_PLATE_BC_SIMPLY_SUPPORTED,
                         (use_mg == 0) ? BM_MECH_PLATE_BC_FREE
                                       : BM_MECH_PLATE_BC_CLAMPED},
            .max_iters = 160u, .tol = 1e-6f, .threads = 1u,
            .flags = use_mg ? BM_MECH_PLATE_FLAG_MG : 0u
        };
        bm_mech_info ref_info;
        CHECK(bm_cpu_mech_plate_f32(q_in, d_ref, m_ref, s_ref, &plp, &ref_info) ==
              BM_OK);
        plp.threads = 0u;
        id<MTLBuffer> b_q = new_shared_buf(dev, nn * 4u, q_in);
        id<MTLBuffer> b_d = new_shared_buf(dev, 3u * nn * 4u, NULL);
        id<MTLBuffer> b_m = new_shared_buf(dev, 3u * nn * 4u, NULL);
        id<MTLBuffer> b_s = new_shared_buf(dev, 2u * nn * 4u, NULL);
        for (int cm = 0; cm < 4; cm++) {
            memset(b_d.contents, 0, 3u * nn * 4u);
            memset(b_m.contents, 0, 3u * nn * 4u);
            memset(b_s.contents, 0, 2u * nn * 4u);
            bm_mech_info hi;
            CHECK(bm_gpu_mech_plate_f32(ctxs[cm], mbuf(b_q, 0), mbuf(b_d, 0),
                                        mbuf(b_m, 0), mbuf(b_s, 0), &plp,
                                        &hi) == BM_OK);
            CHECK(rel_l2((const float *)b_d.contents, d_ref, 3u * nn) < 2e-3);
            CHECK(rel_l2((const float *)b_m.contents, m_ref, 3u * nn) < 5e-3);
            CHECK(rel_l2((const float *)b_s.contents, s_ref, 2u * nn) < 5e-3);
        }
        free(q_in); free(d_ref); free(m_ref); free(s_ref);
    }

    // --- Pillar 3: seismic (fast SHARED_AG, fast transposed ag_T, gen Ns=16) ---
    for (int tier = 0; tier < 3; tier++) {
        uint32_t B = (tier == 0) ? 48u : (tier == 1) ? 72u : 16u;
        uint32_t Ns = (tier == 0) ? 6u : (tier == 1) ? 4u : 16u;
        uint32_t Nt = (tier == 0) ? 180u : (tier == 1) ? 128u : 80u;
        uint32_t flags = (tier == 0) ? BM_MECH_SEISMIC_FLAG_SHARED_AG : 0u;
        uint32_t ag_b = (flags & BM_MECH_SEISMIC_FLAG_SHARED_AG) ? 1u : B;
        float *pr = (float *)malloc((size_t)B * Ns * 32u);
        float *ag = (float *)malloc((size_t)ag_b * Nt * 4u);
        float *in_st = (float *)malloc((size_t)B * Ns * 8u);
        float *s_ref = (float *)malloc((size_t)B * 16u);
        float *fd_ref = (float *)malloc((size_t)B * Ns * 4u);
        float *fv_ref = (float *)malloc((size_t)B * Ns * 4u);
        float *pk_ref = (float *)malloc((size_t)B * Ns * 4u);
        float *en_ref = (float *)malloc((size_t)B * 20u);
        uint64_t seed = 0x187300ull + (uint64_t)tier * 31u;
        for (uint32_t b = 0u; b < ag_b; b++) {
            float ph = 0.2f * (float)b;
            for (uint32_t k = 0u; k < Nt; k++) {
                float t = (float)k * 0.01f;
                ag[(size_t)b * Nt + k] =
                    5.0f * sinf(9.0f * t + ph) * expf(-0.3f * t);
            }
        }
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t st_i = 0u; st_i < Ns; st_i++) {
                float *q = pr + ((size_t)b * Ns + st_i) * 8u;
                q[0] = 1.0e5f * (0.85f + 0.3f * rng_u01(&seed));
                q[1] = 2.0e7f * (1.25f - 0.03f * (float)st_i);
                q[2] = 0.12f; q[3] = 1.0f; q[4] = 80.0f; q[5] = 25.0f;
                q[6] = 2.0f; q[7] = 0.04f;
                in_st[((size_t)b * Ns + st_i) * 2u + 0u] =
                    0.002f * (rng_u01(&seed) - 0.5f);
                in_st[((size_t)b * Ns + st_i) * 2u + 1u] =
                    0.01f * (rng_u01(&seed) - 0.5f);
            }
        }
        bm_mech_seismic_params sm = {
            .batch = B, .n_stories = Ns, .n_steps = Nt, .dt = 0.01f,
            .rayleigh_m = 0.35f, .rayleigh_k = 0.002f,
            .hht_alpha = (tier == 1) ? -0.1f : 0.0f,
            .max_newton = 10u, .newton_tol = 1e-6f, .threads = 1u,
            .flags = flags
        };
        bm_mech_info ref_info;
        CHECK(bm_cpu_mech_seismic_f32(pr, ag, in_st, s_ref, fd_ref, fv_ref,
                                      pk_ref, en_ref, &sm, &ref_info) == BM_OK);
        sm.threads = 0u;
        id<MTLBuffer> b_pr = new_shared_buf(dev, (size_t)B * Ns * 32u, pr);
        id<MTLBuffer> b_ag = new_shared_buf(dev, (size_t)ag_b * Nt * 4u, ag);
        id<MTLBuffer> b_in = new_shared_buf(dev, (size_t)B * Ns * 8u, in_st);
        id<MTLBuffer> b_su = new_shared_buf(dev, (size_t)B * 16u, NULL);
        id<MTLBuffer> b_fd = new_shared_buf(dev, (size_t)B * Ns * 4u, NULL);
        id<MTLBuffer> b_fv = new_shared_buf(dev, (size_t)B * Ns * 4u, NULL);
        id<MTLBuffer> b_pk = new_shared_buf(dev, (size_t)B * Ns * 4u, NULL);
        id<MTLBuffer> b_en = new_shared_buf(dev, (size_t)B * 20u, NULL);
        for (int cm = 0; cm < 4; cm++) {
            memset(b_su.contents, 0, (size_t)B * 16u);
            memset(b_en.contents, 0, (size_t)B * 20u);
            bm_mech_info hi;
            CHECK(bm_gpu_mech_seismic_f32(ctxs[cm], mbuf(b_pr, 0), mbuf(b_ag, 0),
                                          mbuf(b_in, 0), mbuf(b_su, 0),
                                          mbuf(b_fd, 0), mbuf(b_fv, 0),
                                          mbuf(b_pk, 0), mbuf(b_en, 0), &sm,
                                          &hi) == BM_OK);
            CHECK(hi.gpu_items + hi.cpu_items == B);
            CHECK(rel_l2((const float *)b_su.contents, s_ref, (size_t)B * 4u) < 5e-4);
            CHECK(rel_l2((const float *)b_fd.contents, fd_ref, (size_t)B * Ns) < 1e-3);
            CHECK(rel_l2((const float *)b_fv.contents, fv_ref, (size_t)B * Ns) < 1e-3);
            CHECK(rel_l2((const float *)b_pk.contents, pk_ref, (size_t)B * Ns) < 5e-4);
            CHECK(rel_l2((const float *)b_en.contents, en_ref, (size_t)B * 5u) < 1e-3);
            CHECK(fabs(hi.total_value - ref_info.total_value) /
                  fmax(fabs(ref_info.total_value), 1e-6) < 1e-3);
        }
        free(pr); free(ag); free(in_st); free(s_ref); free(fd_ref);
        free(fv_ref); free(pk_ref); free(en_ref);
    }

    // --- Pillar 4: buckling (sg32 GEOMETRIC, sg32 MODAL, tg64 GEOMETRIC) ---
    for (int tier = 0; tier < 3; tier++) {
        uint32_t B = (tier == 2) ? 8u : 20u;
        uint32_t N = (tier == 0) ? 16u : (tier == 1) ? 14u : 40u;
        uint32_t Nm = (tier == 2) ? 12u : N;
        bm_mech_buckling_mode bmode =
            (tier == 1) ? BM_MECH_BUCKLING_MODAL : BM_MECH_BUCKLING_GEOMETRIC;
        float *ke = (float *)malloc((size_t)B * N * N * 4u);
        float *kg = (float *)malloc((size_t)B * N * N * 4u);
        float *la_ref = (float *)malloc((size_t)B * Nm * 4u);
        float *mo_ref = (float *)malloc((size_t)B * Nm * N * 4u);
        float *rs_ref = (float *)malloc((size_t)B * Nm * 4u);
        uint64_t seed = 0x187400ull + (uint64_t)tier * 53u;
        for (uint32_t b = 0u; b < B; b++) {
            float *K1 = ke + (size_t)b * N * N;
            float *K2 = kg + (size_t)b * N * N;
            memset(K1, 0, (size_t)N * N * 4u);
            memset(K2, 0, (size_t)N * N * 4u);
            for (uint32_t i = 0u; i < N; i++) {
                float d1 = 8.0f + 0.5f * (float)i + rng_u01(&seed);
                float d2 = 2.0f + 0.1f * (float)i + 0.5f * rng_u01(&seed);
                K1[i * N + i] = d1;
                K2[i * N + i] = d2;
                if (i + 1u < N) {
                    float c1 = -1.5f - 0.2f * rng_u01(&seed);
                    float c2 = (bmode == BM_MECH_BUCKLING_MODAL) ? 0.15f : 0.25f;
                    K1[i * N + (i + 1u)] = K1[(i + 1u) * N + i] = c1;
                    K2[i * N + (i + 1u)] = K2[(i + 1u) * N + i] = c2;
                }
            }
        }
        bm_mech_buckling_params bp = {B, N, Nm, bmode, 1u, 0u};
        bm_mech_info ref_info;
        CHECK(bm_cpu_mech_buckling_f32(ke, kg, la_ref, mo_ref, rs_ref, &bp,
                                       &ref_info) == BM_OK);
        bp.threads = 0u;
        id<MTLBuffer> b_ke = new_shared_buf(dev, (size_t)B * N * N * 4u, ke);
        id<MTLBuffer> b_kg = new_shared_buf(dev, (size_t)B * N * N * 4u, kg);
        id<MTLBuffer> b_la = new_shared_buf(dev, (size_t)B * Nm * 4u, NULL);
        id<MTLBuffer> b_mo = new_shared_buf(dev, (size_t)B * Nm * N * 4u, NULL);
        id<MTLBuffer> b_rs = new_shared_buf(dev, (size_t)B * Nm * 4u, NULL);
        for (int cm = 0; cm < 4; cm++) {
            memset(b_la.contents, 0, (size_t)B * Nm * 4u);
            memset(b_mo.contents, 0, (size_t)B * Nm * N * 4u);
            memset(b_rs.contents, 0, (size_t)B * Nm * 4u);
            bm_mech_info hi;
            CHECK(bm_gpu_mech_buckling_f32(ctxs[cm], mbuf(b_ke, 0),
                                           mbuf(b_kg, 0), mbuf(b_la, 0),
                                           mbuf(b_mo, 0), mbuf(b_rs, 0), &bp,
                                           &hi) == BM_OK);
            CHECK(hi.gpu_items + hi.cpu_items == B);
            CHECK(rel_l2((const float *)b_la.contents, la_ref, (size_t)B * Nm) < 5e-4);
            const float *rs_out = (const float *)b_rs.contents;
            for (size_t k = 0u; k < (size_t)B * Nm; k++) {
                CHECK(rs_out[k] < 1e-3f);
            }
            CHECK(fabs(hi.total_value - ref_info.total_value) /
                  fmax(fabs(ref_info.total_value), 1e-6) < 1e-3);
        }
        free(ke); free(kg); free(la_ref); free(mo_ref); free(rs_ref);
    }

    // --- Pillar 5: topopt (2D Q4 + 3D H8) ---
    for (int is3d = 0; is3d < 2; is3d++) {
        uint32_t nx = is3d ? 8u : 24u;
        uint32_t ny = is3d ? 4u : 12u;
        uint32_t nz = is3d ? 3u : 1u;
        uint32_t dim = is3d ? 3u : 2u;
        size_t ne = (size_t)nx * ny * nz;
        size_t nn = (size_t)(nx + 1u) * (ny + 1u) * (is3d ? (nz + 1u) : 1u);
        size_t nd = dim * nn;
        uint32_t *bcm = (uint32_t *)calloc(nd, sizeof(uint32_t));
        float *ld = (float *)calloc(nd, sizeof(float));
        if (!is3d) {
            for (uint32_t iy = 0u; iy <= ny; iy++) bcm[(size_t)iy * (nx + 1u)] = 1u;
            bcm[nn + nx] = 1u;
            ld[nn + (size_t)ny * (nx + 1u)] = -1.0f;
        } else {
            for (uint32_t iz = 0u; iz <= nz; iz++) {
                for (uint32_t iy = 0u; iy <= ny; iy++) {
                    size_t ni = ((size_t)iz * (ny + 1u) + iy) * (nx + 1u);
                    bcm[ni] = bcm[nn + ni] = bcm[2u * nn + ni] = 1u;
                }
            }
            for (uint32_t iz = 0u; iz <= nz; iz++) {
                size_t ni = ((size_t)iz * (ny + 1u) + ny / 2u) * (nx + 1u) + nx;
                ld[nn + ni] = -1.0f;
            }
        }
        uint32_t nit = is3d ? 4u : 6u;
        bm_mech_topopt_params tp = {
            .nx = nx, .ny = ny, .nz = nz, .young_e0 = 1.0f, .young_emin = 1e-6f,
            .poisson_nu = 0.3f, .penal = 3.0f, .volfrac = is3d ? 0.4f : 0.5f,
            .rho_min = 1e-3f, .r_min = 1.4f, .move_limit = 0.2f,
            .n_iters = nit, .cg_iters = is3d ? 60u : 80u, .cg_tol = 1e-5f,
            .threads = 1u, .flags = BM_MECH_TOPOPT_FLAG_FIXED_CG
        };
        float *ro_ref = (float *)malloc(ne * 4u);
        float *dp_ref = (float *)malloc(nd * 4u);
        float *sn_ref = (float *)malloc(ne * 4u);
        float ch_ref[8];
        bm_mech_info ref_info;
        CHECK(bm_cpu_mech_topopt_f32(bcm, ld, NULL, ro_ref, dp_ref, sn_ref,
                                     ch_ref, &tp, &ref_info) == BM_OK);
        tp.threads = 0u;
        id<MTLBuffer> b_bc = new_shared_buf(dev, nd * 4u, bcm);
        id<MTLBuffer> b_ld = new_shared_buf(dev, nd * 4u, ld);
        id<MTLBuffer> b_ro = new_shared_buf(dev, ne * 4u, NULL);
        id<MTLBuffer> b_dp = new_shared_buf(dev, nd * 4u, NULL);
        id<MTLBuffer> b_sn = new_shared_buf(dev, ne * 4u, NULL);
        id<MTLBuffer> b_ch = new_shared_buf(dev, nit * 4u, NULL);
        for (int cm = 0; cm < 4; cm++) {
            memset(b_ro.contents, 0, ne * 4u);
            memset(b_ch.contents, 0, nit * 4u);
            bm_mech_info hi;
            CHECK(bm_gpu_mech_topopt_f32(ctxs[cm], mbuf(b_bc, 0), mbuf(b_ld, 0),
                                         mbuf_null(), mbuf(b_ro, 0),
                                         mbuf(b_dp, 0), mbuf(b_sn, 0),
                                         mbuf(b_ch, 0), &tp, &hi) == BM_OK);
            CHECK(rel_l2((const float *)b_ro.contents, ro_ref, ne) < 5e-3);
            CHECK(rel_l2((const float *)b_ch.contents, ch_ref, nit) < 5e-3);
            CHECK(fabs(hi.total_value - ref_info.total_value) /
                  fmax(fabs(ref_info.total_value), 1e-6) < 5e-3);
        }
        free(bcm); free(ld); free(ro_ref); free(dp_ref); free(sn_ref);
    }

    // --- Pillar 6: resp_spec (standard + >128 multi-tile odd period count) ---
    for (int tier = 0; tier < 2; tier++) {
        uint32_t B = (tier == 0) ? 48u : 17u;
        uint32_t Nt = (tier == 0) ? 256u : 300u;
        uint32_t Np = (tier == 0) ? 64u : 135u;
        uint32_t Nm = 8u;
        uint32_t flags = (tier == 0) ? BM_MECH_RESP_SPEC_FLAG_SHARED_MODES : 0u;
        float *ag = (float *)malloc((size_t)B * Nt * 4u);
        float *per = (float *)malloc((size_t)Np * 4u);
        float *dmp = (float *)malloc((size_t)Np * 4u);
        uint32_t midx[8] = {0u, 3u, 7u, 12u, 20u, 31u, 45u, 60u};
        uint32_t w_cnt = (flags & BM_MECH_RESP_SPEC_FLAG_SHARED_MODES) ? Nm : B * Nm;
        float *mw = (float *)malloc((size_t)w_cnt * 4u);
        uint64_t seed = 0x187600ull + (uint64_t)tier * 91u;
        for (uint32_t b = 0u; b < B; b++) {
            float f1 = 5.0f + 0.2f * (float)b;
            for (uint32_t k = 0u; k < Nt; k++) {
                float t = (float)k * 0.01f;
                ag[(size_t)b * Nt + k] =
                    4.0f * sinf(f1 * t) * expf(-0.35f * t) +
                    2.0f * cosf(17.0f * t) * expf(-0.5f * t);
            }
        }
        for (uint32_t i = 0u; i < Np; i++) {
            per[i] = 0.02f * powf(200.0f, (float)i / (float)(Np - 1u));
            dmp[i] = 0.02f + 0.08f * ((float)i / (float)Np);
        }
        for (uint32_t i = 0u; i < w_cnt; i++) mw[i] = 0.5f + rng_u01(&seed);
        float *sa_ref = (float *)malloc((size_t)B * Np * 4u);
        float *sv_ref = (float *)malloc((size_t)B * Np * 4u);
        float *sd_ref = (float *)malloc((size_t)B * Np * 4u);
        float rho_ref[64];
        float *mc_ref = (float *)malloc((size_t)B * 8u);
        bm_mech_resp_spec_params rp = {B, Nt, Np, Nm, 0.01f, 0.05f, 1u, flags};
        bm_mech_info ref_info;
        CHECK(bm_cpu_mech_resp_spec_f32(ag, per, dmp, midx, mw, sa_ref, sv_ref,
                                        sd_ref, rho_ref, mc_ref, &rp,
                                        &ref_info) == BM_OK);
        rp.threads = 0u;
        id<MTLBuffer> b_ag = new_shared_buf(dev, (size_t)B * Nt * 4u, ag);
        id<MTLBuffer> b_per = new_shared_buf(dev, (size_t)Np * 4u, per);
        id<MTLBuffer> b_dmp = new_shared_buf(dev, (size_t)Np * 4u, dmp);
        id<MTLBuffer> b_mi = new_shared_buf(dev, (size_t)Nm * 4u, midx);
        id<MTLBuffer> b_mw = new_shared_buf(dev, (size_t)w_cnt * 4u, mw);
        id<MTLBuffer> b_sa = new_shared_buf(dev, (size_t)B * Np * 4u, NULL);
        id<MTLBuffer> b_sv = new_shared_buf(dev, (size_t)B * Np * 4u, NULL);
        id<MTLBuffer> b_sd = new_shared_buf(dev, (size_t)B * Np * 4u, NULL);
        id<MTLBuffer> b_rh = new_shared_buf(dev, (size_t)Nm * Nm * 4u, NULL);
        id<MTLBuffer> b_mc = new_shared_buf(dev, (size_t)B * 8u, NULL);
        for (int cm = 0; cm < 4; cm++) {
            memset(b_sa.contents, 0, (size_t)B * Np * 4u);
            memset(b_mc.contents, 0, (size_t)B * 8u);
            bm_mech_info hi;
            CHECK(bm_gpu_mech_resp_spec_f32(ctxs[cm], mbuf(b_ag, 0),
                                            mbuf(b_per, 0), mbuf(b_dmp, 0),
                                            mbuf(b_mi, 0), mbuf(b_mw, 0),
                                            mbuf(b_sa, 0), mbuf(b_sv, 0),
                                            mbuf(b_sd, 0), mbuf(b_rh, 0),
                                            mbuf(b_mc, 0), &rp, &hi) == BM_OK);
            CHECK(hi.gpu_items + hi.cpu_items == B);
            CHECK(rel_l2((const float *)b_sa.contents, sa_ref, (size_t)B * Np) < 5e-4);
            CHECK(rel_l2((const float *)b_sv.contents, sv_ref, (size_t)B * Np) < 5e-4);
            CHECK(rel_l2((const float *)b_sd.contents, sd_ref, (size_t)B * Np) < 5e-4);
            CHECK(rel_l2((const float *)b_rh.contents, rho_ref, (size_t)Nm * Nm) < 1e-5);
            CHECK(rel_l2((const float *)b_mc.contents, mc_ref, (size_t)B * 2u) < 5e-4);
            CHECK(fabs(hi.total_value - ref_info.total_value) /
                  fmax(fabs(ref_info.total_value), 1e-6) < 1e-3);
        }
        free(ag); free(per); free(dmp); free(mw);
        free(sa_ref); free(sv_ref); free(sd_ref); free(mc_ref);
    }

    bm_gpu_mech_free(ctx_gpu);
    bm_gpu_mech_free(ctx_cpu);
    bm_gpu_mech_free(ctx_het);
    bm_gpu_mech_free(ctx_auto);
}

static void test_hw_private_and_validation(id<MTLDevice> dev,
                                           id<MTLCommandQueue> q)
{
    printf("  [hw] check_range before CPU, 4-mode MTLStorageModePrivate matrix, NONFINITE > RANGE (info == NULL)...\n");
    char msg[2048] = {0};
    bm_gpu_mech *ctx_gpu = NULL, *ctx_cpu = NULL, *ctx_het = NULL, *ctx_auto = NULL;
    bm_status cst = bm_gpu_mech_create((__bridge void *)dev, (__bridge void *)q,
                                       BM_MECH_GPU, &ctx_gpu, msg, sizeof(msg));
    if (cst != BM_OK) {
        fprintf(stderr, "bm_gpu_mech_create(GPU) failed (%d): %s\n", (int)cst, msg);
        g_fail++;
        return;
    }
    CHECK(bm_gpu_mech_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MECH_CPU, &ctx_cpu, msg, sizeof(msg)) == BM_OK);
    CHECK(bm_gpu_mech_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MECH_HETERO, &ctx_het, msg, sizeof(msg)) == BM_OK);
    CHECK(bm_gpu_mech_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MECH_AUTO, &ctx_auto, msg, sizeof(msg)) == BM_OK);

    // 1. Frame3D 4-mode private matrix + check_range before CPU + NONFINITE > RANGE
    {
        float xyz[18], ep[96], ld[36], dp_ref[36], dp_out[36];
        uint32_t en[16], bc[36];
        uint64_t seed = 0x901ull;
        make_test_frame(6u, 8u, &seed, xyz, en, ep, bc, ld);
        bm_mech_frame3d_params fp = {1u, 6u, 8u, 0u, 0u};
        CHECK(bm_cpu_mech_frame3d_f32(xyz, en, ep, bc, ld, dp_ref, NULL, NULL,
                                      NULL, &fp, NULL) == BM_OK);
        id<MTLBuffer> s_xyz = new_shared_buf(dev, sizeof(xyz), xyz);
        id<MTLBuffer> s_en = new_shared_buf(dev, sizeof(en), en);
        id<MTLBuffer> s_ep = new_shared_buf(dev, sizeof(ep), ep);
        id<MTLBuffer> s_bc = new_shared_buf(dev, sizeof(bc), bc);
        id<MTLBuffer> s_ld = new_shared_buf(dev, sizeof(ld), ld);
        id<MTLBuffer> s_dp = new_shared_buf(dev, sizeof(dp_ref), NULL);
        id<MTLBuffer> p_xyz = make_private_copy(dev, q, xyz, sizeof(xyz));
        id<MTLBuffer> p_en = make_private_copy(dev, q, en, sizeof(en));
        id<MTLBuffer> p_ep = make_private_copy(dev, q, ep, sizeof(ep));
        id<MTLBuffer> p_bc = make_private_copy(dev, q, bc, sizeof(bc));
        id<MTLBuffer> p_ld = make_private_copy(dev, q, ld, sizeof(ld));
        id<MTLBuffer> p_dp = make_private_copy(dev, q, NULL, sizeof(dp_ref));

        // check_range BEFORE CPU dispatch: undersized, misaligned, overlap, wrap
        id<MTLBuffer> tiny = new_shared_buf(dev, 8u, NULL);
        CHECK(bm_gpu_mech_frame3d_f32(ctx_cpu, mbuf(tiny, 0), mbuf(s_en, 0),
                                      mbuf(s_ep, 0), mbuf(s_bc, 0),
                                      mbuf(s_ld, 0), mbuf(s_dp, 0),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &fp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_mech_frame3d_f32(ctx_cpu, mbuf(s_xyz, 2u), mbuf(s_en, 0),
                                      mbuf(s_ep, 0), mbuf(s_bc, 0),
                                      mbuf(s_ld, 0), mbuf(s_dp, 0),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &fp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_mech_frame3d_f32(ctx_cpu, mbuf(s_xyz, 0), mbuf(s_en, 0),
                                      mbuf(s_ep, 0), mbuf(s_bc, 0),
                                      mbuf(s_ld, 0), mbuf(s_ld, 0),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &fp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_mech_frame3d_f32(ctx_cpu, mbuf(s_xyz, SIZE_MAX - 3u),
                                      mbuf(s_en, 0), mbuf(s_ep, 0),
                                      mbuf(s_bc, 0), mbuf(s_ld, 0),
                                      mbuf(s_dp, 0), mbuf_null(), mbuf_null(),
                                      mbuf_null(), &fp, NULL) == BM_ERR_ARG);

        // Private rejected under CPU and HETERO (input slot AND output slot)
        CHECK(bm_gpu_mech_frame3d_f32(ctx_cpu, mbuf(p_xyz, 0), mbuf(s_en, 0),
                                      mbuf(s_ep, 0), mbuf(s_bc, 0),
                                      mbuf(s_ld, 0), mbuf(s_dp, 0),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &fp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_mech_frame3d_f32(ctx_het, mbuf(s_xyz, 0), mbuf(s_en, 0),
                                      mbuf(s_ep, 0), mbuf(s_bc, 0),
                                      mbuf(s_ld, 0), mbuf(p_dp, 0),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &fp, NULL) == BM_ERR_ARG);

        // Private accepted under GPU and AUTO
        CHECK(bm_gpu_mech_frame3d_f32(ctx_gpu, mbuf(p_xyz, 0), mbuf(p_en, 0),
                                      mbuf(p_ep, 0), mbuf(p_bc, 0),
                                      mbuf(p_ld, 0), mbuf(p_dp, 0),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &fp, NULL) == BM_OK);
        read_private_buf(dev, q, p_dp, dp_out, sizeof(dp_out));
        CHECK(rel_l2(dp_out, dp_ref, 36u) < 5e-4);
        CHECK(bm_gpu_mech_frame3d_f32(ctx_auto, mbuf(p_xyz, 0), mbuf(p_en, 0),
                                      mbuf(p_ep, 0), mbuf(p_bc, 0),
                                      mbuf(p_ld, 0), mbuf(p_dp, 0),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &fp, NULL) == BM_OK);

        // Private RANGE only -> BM_ERR_RANGE (info == NULL)
        ep[0] = -1.0f;
        id<MTLBuffer> p_ep_rng = make_private_copy(dev, q, ep, sizeof(ep));
        CHECK(bm_gpu_mech_frame3d_f32(ctx_gpu, mbuf(p_xyz, 0), mbuf(p_en, 0),
                                      mbuf(p_ep_rng, 0), mbuf(p_bc, 0),
                                      mbuf(p_ld, 0), mbuf(p_dp, 0),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &fp, NULL) == BM_ERR_RANGE);
        // Private RANGE + NaN on a later element -> NONFINITE wins (info == NULL)!
        ep[7u * 12u + 2u] = NAN;
        id<MTLBuffer> p_ep_nan = make_private_copy(dev, q, ep, sizeof(ep));
        CHECK(bm_gpu_mech_frame3d_f32(ctx_gpu, mbuf(p_xyz, 0), mbuf(p_en, 0),
                                      mbuf(p_ep_nan, 0), mbuf(p_bc, 0),
                                      mbuf(p_ld, 0), mbuf(p_dp, 0),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &fp, NULL) == BM_ERR_NONFINITE);
    }

    // 2. Plate 4-mode private + NaN private with info == NULL
    {
        float q_in[9 * 9];
        for (int i = 0; i < 81; i++) q_in[i] = 100.0f;
        bm_mech_plate_params plp = {
            9u, 9u, 2.0f, 2.0f, 0.2f, 20e9f, 0.25f, 0.0f,
            {0u, 0u, 0u, 0u}, 40u, 1e-5f, 0u, 0u
        };
        float d_ref[3 * 81], d_out[3 * 81];
        CHECK(bm_cpu_mech_plate_f32(q_in, d_ref, NULL, NULL, &plp, NULL) == BM_OK);
        id<MTLBuffer> s_q = new_shared_buf(dev, sizeof(q_in), q_in);
        id<MTLBuffer> s_d = new_shared_buf(dev, sizeof(d_ref), NULL);
        id<MTLBuffer> p_q = make_private_copy(dev, q, q_in, sizeof(q_in));
        id<MTLBuffer> p_d = make_private_copy(dev, q, NULL, sizeof(d_ref));
        CHECK(bm_gpu_mech_plate_f32(ctx_cpu, mbuf(p_q, 0), mbuf(s_d, 0),
                                    mbuf_null(), mbuf_null(), &plp, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_gpu_mech_plate_f32(ctx_het, mbuf(s_q, 0), mbuf(p_d, 0),
                                    mbuf_null(), mbuf_null(), &plp, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_gpu_mech_plate_f32(ctx_gpu, mbuf(p_q, 0), mbuf(p_d, 0),
                                    mbuf_null(), mbuf_null(), &plp, NULL) ==
              BM_OK);
        read_private_buf(dev, q, p_d, d_out, sizeof(d_out));
        CHECK(rel_l2(d_out, d_ref, 3u * 81u) < 2e-3);
        CHECK(bm_gpu_mech_plate_f32(ctx_auto, mbuf(p_q, 0), mbuf(p_d, 0),
                                    mbuf_null(), mbuf_null(), &plp, NULL) ==
              BM_OK);
        q_in[40] = NAN;
        id<MTLBuffer> p_q_nan = make_private_copy(dev, q, q_in, sizeof(q_in));
        CHECK(bm_gpu_mech_plate_f32(ctx_gpu, mbuf(p_q_nan, 0), mbuf(p_d, 0),
                                    mbuf_null(), mbuf_null(), &plp, NULL) ==
              BM_ERR_NONFINITE);
    }

    // 3. Seismic 4-mode private + NONFINITE > RANGE (info == NULL)
    {
        float pr[2 * 8] = {
            1e5f, 2e7f, 0.1f, 1.0f, 50.0f, 10.0f, 2.0f, 0.05f,
            1e5f, 2e7f, 0.1f, 1.0f, 50.0f, 10.0f, 2.0f, 0.05f
        };
        float ag[32];
        for (int i = 0; i < 32; i++) ag[i] = sinf(0.3f * (float)i);
        bm_mech_seismic_params sm = {
            1u, 2u, 32u, 0.01f, 0.2f, 0.001f, 0.0f, 8u, 1e-6f, 0u,
            BM_MECH_SEISMIC_FLAG_SHARED_AG
        };
        float su_ref[4], su_out[4];
        CHECK(bm_cpu_mech_seismic_f32(pr, ag, NULL, su_ref, NULL, NULL, NULL,
                                      NULL, &sm, NULL) == BM_OK);
        id<MTLBuffer> s_pr = new_shared_buf(dev, sizeof(pr), pr);
        id<MTLBuffer> s_ag = new_shared_buf(dev, sizeof(ag), ag);
        id<MTLBuffer> s_su = new_shared_buf(dev, sizeof(su_ref), NULL);
        id<MTLBuffer> p_pr = make_private_copy(dev, q, pr, sizeof(pr));
        id<MTLBuffer> p_ag = make_private_copy(dev, q, ag, sizeof(ag));
        id<MTLBuffer> p_su = make_private_copy(dev, q, NULL, sizeof(su_ref));
        CHECK(bm_gpu_mech_seismic_f32(ctx_cpu, mbuf(p_pr, 0), mbuf(s_ag, 0),
                                      mbuf_null(), mbuf(s_su, 0), mbuf_null(),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &sm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_mech_seismic_f32(ctx_het, mbuf(s_pr, 0), mbuf(p_ag, 0),
                                      mbuf_null(), mbuf(s_su, 0), mbuf_null(),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &sm, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_mech_seismic_f32(ctx_gpu, mbuf(p_pr, 0), mbuf(p_ag, 0),
                                      mbuf_null(), mbuf(p_su, 0), mbuf_null(),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &sm, NULL) == BM_OK);
        read_private_buf(dev, q, p_su, su_out, sizeof(su_out));
        CHECK(rel_l2(su_out, su_ref, 4u) < 5e-4);
        CHECK(bm_gpu_mech_seismic_f32(ctx_auto, mbuf(p_pr, 0), mbuf(p_ag, 0),
                                      mbuf_null(), mbuf(p_su, 0), mbuf_null(),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &sm, NULL) == BM_OK);
        pr[0] = -1.0f; // RANGE error on story 0
        id<MTLBuffer> p_pr_rng = make_private_copy(dev, q, pr, sizeof(pr));
        CHECK(bm_gpu_mech_seismic_f32(ctx_gpu, mbuf(p_pr_rng, 0), mbuf(p_ag, 0),
                                      mbuf_null(), mbuf(p_su, 0), mbuf_null(),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      &sm, NULL) == BM_ERR_RANGE);
        ag[29] = INFINITY; // NONFINITE in ag -> overrides RANGE!
        id<MTLBuffer> p_ag_inf = make_private_copy(dev, q, ag, sizeof(ag));
        CHECK(bm_gpu_mech_seismic_f32(ctx_gpu, mbuf(p_pr_rng, 0),
                                      mbuf(p_ag_inf, 0), mbuf_null(),
                                      mbuf(p_su, 0), mbuf_null(), mbuf_null(),
                                      mbuf_null(), mbuf_null(), &sm, NULL) ==
              BM_ERR_NONFINITE);
    }

    // 4. Buckling 4-mode private + NONFINITE > RANGE (info == NULL)
    {
        float ke[16] = {
            4, -1, 0, 0,
            -1, 4, -1, 0,
            0, -1, 4, -1,
            0, 0, -1, 4
        };
        float kg[16] = {
            1, 0, 0, 0,
            0, 1, 0, 0,
            0, 0, 1, 0,
            0, 0, 0, 1
        };
        bm_mech_buckling_params bp = {1u, 4u, 4u, BM_MECH_BUCKLING_GEOMETRIC, 0u, 0u};
        float la_ref[4], la_out[4];
        CHECK(bm_cpu_mech_buckling_f32(ke, kg, la_ref, NULL, NULL, &bp, NULL) ==
              BM_OK);
        id<MTLBuffer> s_ke = new_shared_buf(dev, sizeof(ke), ke);
        id<MTLBuffer> s_kg = new_shared_buf(dev, sizeof(kg), kg);
        id<MTLBuffer> s_la = new_shared_buf(dev, sizeof(la_ref), NULL);
        id<MTLBuffer> p_ke = make_private_copy(dev, q, ke, sizeof(ke));
        id<MTLBuffer> p_kg = make_private_copy(dev, q, kg, sizeof(kg));
        id<MTLBuffer> p_la = make_private_copy(dev, q, NULL, sizeof(la_ref));
        CHECK(bm_gpu_mech_buckling_f32(ctx_cpu, mbuf(p_ke, 0), mbuf(s_kg, 0),
                                       mbuf(s_la, 0), mbuf_null(), mbuf_null(),
                                       &bp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_mech_buckling_f32(ctx_het, mbuf(s_ke, 0), mbuf(s_kg, 0),
                                       mbuf(p_la, 0), mbuf_null(), mbuf_null(),
                                       &bp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_mech_buckling_f32(ctx_gpu, mbuf(p_ke, 0), mbuf(p_kg, 0),
                                       mbuf(p_la, 0), mbuf_null(), mbuf_null(),
                                       &bp, NULL) == BM_OK);
        read_private_buf(dev, q, p_la, la_out, sizeof(la_out));
        CHECK(rel_l2(la_out, la_ref, 4u) < 5e-4);
        CHECK(bm_gpu_mech_buckling_f32(ctx_auto, mbuf(p_ke, 0), mbuf(p_kg, 0),
                                       mbuf(p_la, 0), mbuf_null(), mbuf_null(),
                                       &bp, NULL) == BM_OK);
        ke[0] = -5.0f; // non-SPD -> RANGE
        id<MTLBuffer> p_ke_rng = make_private_copy(dev, q, ke, sizeof(ke));
        CHECK(bm_gpu_mech_buckling_f32(ctx_gpu, mbuf(p_ke_rng, 0), mbuf(p_kg, 0),
                                       mbuf(p_la, 0), mbuf_null(), mbuf_null(),
                                       &bp, NULL) == BM_ERR_RANGE);
        kg[15] = NAN; // NONFINITE overrides RANGE
        id<MTLBuffer> p_kg_nan = make_private_copy(dev, q, kg, sizeof(kg));
        CHECK(bm_gpu_mech_buckling_f32(ctx_gpu, mbuf(p_ke_rng, 0),
                                       mbuf(p_kg_nan, 0), mbuf(p_la, 0),
                                       mbuf_null(), mbuf_null(), &bp, NULL) ==
              BM_ERR_NONFINITE);
    }

    // 5. TopOpt 4-mode private + NONFINITE > RANGE (info == NULL)
    {
        uint32_t bcm[2 * 7 * 4] = {0};
        float ld[2 * 7 * 4] = {0};
        for (uint32_t iy = 0u; iy <= 3u; iy++) bcm[iy * 7u] = 1u;
        bcm[28u + 6u] = 1u;
        ld[28u + 3u * 7u] = -1.0f;
        float ri[18];
        for (int i = 0; i < 18; i++) ri[i] = 0.5f;
        bm_mech_topopt_params tp = {
            6u, 3u, 1u, 1.0f, 1e-6f, 0.3f, 3.0f, 0.5f, 1e-3f, 1.2f, 0.2f,
            2u, 30u, 1e-5f, 0u, 0u
        };
        float ro_ref[18], ro_out[18];
        CHECK(bm_cpu_mech_topopt_f32(bcm, ld, ri, ro_ref, NULL, NULL, NULL, &tp,
                                     NULL) == BM_OK);
        id<MTLBuffer> s_bc = new_shared_buf(dev, sizeof(bcm), bcm);
        id<MTLBuffer> s_ld = new_shared_buf(dev, sizeof(ld), ld);
        id<MTLBuffer> s_ri = new_shared_buf(dev, sizeof(ri), ri);
        id<MTLBuffer> s_ro = new_shared_buf(dev, sizeof(ro_ref), NULL);
        id<MTLBuffer> p_bc = make_private_copy(dev, q, bcm, sizeof(bcm));
        id<MTLBuffer> p_ld = make_private_copy(dev, q, ld, sizeof(ld));
        id<MTLBuffer> p_ri = make_private_copy(dev, q, ri, sizeof(ri));
        id<MTLBuffer> p_ro = make_private_copy(dev, q, NULL, sizeof(ro_ref));
        CHECK(bm_gpu_mech_topopt_f32(ctx_cpu, mbuf(p_bc, 0), mbuf(s_ld, 0),
                                     mbuf(s_ri, 0), mbuf(s_ro, 0), mbuf_null(),
                                     mbuf_null(), mbuf_null(), &tp, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_gpu_mech_topopt_f32(ctx_het, mbuf(s_bc, 0), mbuf(s_ld, 0),
                                     mbuf(s_ri, 0), mbuf(p_ro, 0), mbuf_null(),
                                     mbuf_null(), mbuf_null(), &tp, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_gpu_mech_topopt_f32(ctx_gpu, mbuf(p_bc, 0), mbuf(p_ld, 0),
                                     mbuf(p_ri, 0), mbuf(p_ro, 0), mbuf_null(),
                                     mbuf_null(), mbuf_null(), &tp, NULL) ==
              BM_OK);
        read_private_buf(dev, q, p_ro, ro_out, sizeof(ro_out));
        CHECK(rel_l2(ro_out, ro_ref, 18u) < 5e-3);
        CHECK(bm_gpu_mech_topopt_f32(ctx_auto, mbuf(p_bc, 0), mbuf(p_ld, 0),
                                     mbuf(p_ri, 0), mbuf(p_ro, 0), mbuf_null(),
                                     mbuf_null(), mbuf_null(), &tp, NULL) ==
              BM_OK);
        ri[0] = 1.5f; // out of [rho_min, 1] -> RANGE
        id<MTLBuffer> p_ri_rng = make_private_copy(dev, q, ri, sizeof(ri));
        CHECK(bm_gpu_mech_topopt_f32(ctx_gpu, mbuf(p_bc, 0), mbuf(p_ld, 0),
                                     mbuf(p_ri_rng, 0), mbuf(p_ro, 0),
                                     mbuf_null(), mbuf_null(), mbuf_null(), &tp,
                                     NULL) == BM_ERR_RANGE);
        ld[1] = NAN; // NONFINITE beats RANGE
        id<MTLBuffer> p_ld_nan = make_private_copy(dev, q, ld, sizeof(ld));
        CHECK(bm_gpu_mech_topopt_f32(ctx_gpu, mbuf(p_bc, 0), mbuf(p_ld_nan, 0),
                                     mbuf(p_ri_rng, 0), mbuf(p_ro, 0),
                                     mbuf_null(), mbuf_null(), mbuf_null(), &tp,
                                     NULL) == BM_ERR_NONFINITE);
    }

    // 6. RespSpec 4-mode private + NONFINITE > RANGE (info == NULL)
    {
        float ag[32], per[4] = {0.1f, 0.3f, 0.8f, 2.0f};
        for (int i = 0; i < 32; i++) ag[i] = sinf(0.4f * (float)i);
        bm_mech_resp_spec_params rp = {1u, 32u, 4u, 0u, 0.01f, 0.05f, 0u, 0u};
        float sa_ref[4], sa_out[4];
        CHECK(bm_cpu_mech_resp_spec_f32(ag, per, NULL, NULL, NULL, sa_ref, NULL,
                                        NULL, NULL, NULL, &rp, NULL) == BM_OK);
        id<MTLBuffer> s_ag = new_shared_buf(dev, sizeof(ag), ag);
        id<MTLBuffer> s_per = new_shared_buf(dev, sizeof(per), per);
        id<MTLBuffer> s_sa = new_shared_buf(dev, sizeof(sa_ref), NULL);
        id<MTLBuffer> p_ag = make_private_copy(dev, q, ag, sizeof(ag));
        id<MTLBuffer> p_per = make_private_copy(dev, q, per, sizeof(per));
        id<MTLBuffer> p_sa = make_private_copy(dev, q, NULL, sizeof(sa_ref));
        CHECK(bm_gpu_mech_resp_spec_f32(ctx_cpu, mbuf(p_ag, 0), mbuf(s_per, 0),
                                        mbuf_null(), mbuf_null(), mbuf_null(),
                                        mbuf(s_sa, 0), mbuf_null(), mbuf_null(),
                                        mbuf_null(), mbuf_null(), &rp, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_gpu_mech_resp_spec_f32(ctx_het, mbuf(s_ag, 0), mbuf(s_per, 0),
                                        mbuf_null(), mbuf_null(), mbuf_null(),
                                        mbuf(p_sa, 0), mbuf_null(), mbuf_null(),
                                        mbuf_null(), mbuf_null(), &rp, NULL) ==
              BM_ERR_ARG);
        CHECK(bm_gpu_mech_resp_spec_f32(ctx_gpu, mbuf(p_ag, 0), mbuf(p_per, 0),
                                        mbuf_null(), mbuf_null(), mbuf_null(),
                                        mbuf(p_sa, 0), mbuf_null(), mbuf_null(),
                                        mbuf_null(), mbuf_null(), &rp, NULL) ==
              BM_OK);
        read_private_buf(dev, q, p_sa, sa_out, sizeof(sa_out));
        CHECK(rel_l2(sa_out, sa_ref, 4u) < 5e-4);
        CHECK(bm_gpu_mech_resp_spec_f32(ctx_auto, mbuf(p_ag, 0), mbuf(p_per, 0),
                                        mbuf_null(), mbuf_null(), mbuf_null(),
                                        mbuf(p_sa, 0), mbuf_null(), mbuf_null(),
                                        mbuf_null(), mbuf_null(), &rp, NULL) ==
              BM_OK);
        per[0] = 0.0f; // RANGE
        id<MTLBuffer> p_per_rng = make_private_copy(dev, q, per, sizeof(per));
        CHECK(bm_gpu_mech_resp_spec_f32(ctx_gpu, mbuf(p_ag, 0),
                                        mbuf(p_per_rng, 0), mbuf_null(),
                                        mbuf_null(), mbuf_null(), mbuf(p_sa, 0),
                                        mbuf_null(), mbuf_null(), mbuf_null(),
                                        mbuf_null(), &rp, NULL) == BM_ERR_RANGE);
        ag[31] = NAN; // NONFINITE beats RANGE
        id<MTLBuffer> p_ag_nan = make_private_copy(dev, q, ag, sizeof(ag));
        CHECK(bm_gpu_mech_resp_spec_f32(ctx_gpu, mbuf(p_ag_nan, 0),
                                        mbuf(p_per_rng, 0), mbuf_null(),
                                        mbuf_null(), mbuf_null(), mbuf(p_sa, 0),
                                        mbuf_null(), mbuf_null(), mbuf_null(),
                                        mbuf_null(), &rp, NULL) ==
              BM_ERR_NONFINITE);
    }

    bm_gpu_mech_free(ctx_gpu);
    bm_gpu_mech_free(ctx_cpu);
    bm_gpu_mech_free(ctx_het);
    bm_gpu_mech_free(ctx_auto);
}

static void test_hw_single_cb_encode(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] Single-CB chaining of all 6 _encode APIs at off4=4u + 0xA5 canaries + 10 in-flight CBs...\n");
    char msg[256] = {0};
    bm_gpu_mech *ctx = NULL;
    CHECK(bm_gpu_mech_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MECH_GPU, &ctx, msg, sizeof(msg)) == BM_OK);
    const size_t off4 = 4u;
    const size_t sum_sz = BM_MECH_SUMMARY_WORDS * sizeof(uint32_t);

    // Prepare all 6 problems + CPU references
    // 1. Frame3D
    float f_xyz[4 * 8 * 3], f_ep[4 * 12 * 12], f_ld[4 * 48], f_dp_ref[4 * 48];
    uint32_t f_en[4 * 12 * 2], f_bc[4 * 48];
    uint64_t seed = 0xCB01ull;
    for (uint32_t b = 0u; b < 4u; b++) {
        make_test_frame(8u, 12u, &seed, f_xyz + b * 24u, f_en + b * 24u,
                        f_ep + b * 144u, f_bc + b * 48u, f_ld + b * 48u);
    }
    bm_mech_frame3d_params fp = {4u, 8u, 12u, 1u, 0u};
    CHECK(bm_cpu_mech_frame3d_f32(f_xyz, f_en, f_ep, f_bc, f_ld, f_dp_ref, NULL,
                                  NULL, NULL, &fp, NULL) == BM_OK);

    // 2. Plate
    float pl_q[17 * 17], pl_d_ref[3 * 17 * 17];
    for (int i = 0; i < 17 * 17; i++) pl_q[i] = 500.0f;
    bm_mech_plate_params plp = {
        17u, 17u, 3.0f, 3.0f, 0.25f, 30e9f, 0.25f, 0.0f,
        {0u, 0u, 0u, 0u}, 60u, 1e-5f, 1u, BM_MECH_PLATE_FLAG_MG
    };
    CHECK(bm_cpu_mech_plate_f32(pl_q, pl_d_ref, NULL, NULL, &plp, NULL) == BM_OK);

    // 3. Seismic
    float s_pr[8 * 4 * 8], s_ag[64], s_su_ref[8 * 4];
    for (int k = 0; k < 64; k++) s_ag[k] = 4.0f * sinf(0.15f * (float)k);
    for (int i = 0; i < 32; i++) {
        float *qst = s_pr + i * 8;
        qst[0] = 1e5f; qst[1] = 2e7f; qst[2] = 0.1f; qst[3] = 1.0f;
        qst[4] = 60.0f; qst[5] = 20.0f; qst[6] = 2.0f; qst[7] = 0.04f;
    }
    bm_mech_seismic_params sm = {
        8u, 4u, 64u, 0.01f, 0.3f, 0.002f, 0.0f, 8u, 1e-6f, 1u,
        BM_MECH_SEISMIC_FLAG_SHARED_AG
    };
    CHECK(bm_cpu_mech_seismic_f32(s_pr, s_ag, NULL, s_su_ref, NULL, NULL, NULL,
                                  NULL, &sm, NULL) == BM_OK);

    // 4. Buckling
    float bk_ke[4 * 64], bk_kg[4 * 64], bk_la_ref[4 * 8];
    for (uint32_t b = 0u; b < 4u; b++) {
        uint32_t nb = make_euler_column(4u, 3.0 + 0.2 * (double)b, 1e6, 0,
                                        bk_ke + b * 64u, bk_kg + b * 64u);
        CHECK(nb == 8u);
    }
    bm_mech_buckling_params bp = {4u, 8u, 8u, BM_MECH_BUCKLING_GEOMETRIC, 1u, 0u};
    CHECK(bm_cpu_mech_buckling_f32(bk_ke, bk_kg, bk_la_ref, NULL, NULL, &bp,
                                   NULL) == BM_OK);

    // 5. TopOpt
    uint32_t to_bc[2 * 13 * 7] = {0};
    float to_ld[2 * 13 * 7] = {0}, to_ro_ref[12 * 6];
    for (uint32_t iy = 0u; iy <= 6u; iy++) to_bc[iy * 13u] = 1u;
    to_bc[91u + 12u] = 1u;
    to_ld[91u + 6u * 13u] = -1.0f;
    bm_mech_topopt_params tp = {
        12u, 6u, 1u, 1.0f, 1e-6f, 0.3f, 3.0f, 0.5f, 1e-3f, 1.4f, 0.2f,
        3u, 40u, 1e-5f, 1u, BM_MECH_TOPOPT_FLAG_FIXED_CG
    };
    CHECK(bm_cpu_mech_topopt_f32(to_bc, to_ld, NULL, to_ro_ref, NULL, NULL,
                                 NULL, &tp, NULL) == BM_OK);

    // 6. RespSpec
    float rs_ag[6 * 64], rs_per[16], rs_sa_ref[6 * 16];
    for (int i = 0; i < 6 * 64; i++) rs_ag[i] = 3.0f * sinf(0.11f * (float)i);
    for (int i = 0; i < 16; i++) rs_per[i] = 0.05f + 0.15f * (float)i;
    bm_mech_resp_spec_params rp = {6u, 64u, 16u, 0u, 0.01f, 0.05f, 1u, 0u};
    CHECK(bm_cpu_mech_resp_spec_f32(rs_ag, rs_per, NULL, NULL, NULL, rs_sa_ref,
                                    NULL, NULL, NULL, NULL, &rp, NULL) == BM_OK);

    // Allocate canary buffers at off4 = 4u for every slot
    id<MTLBuffer> bf_xyz = new_canary_buf(dev, sizeof(f_xyz), off4, f_xyz);
    id<MTLBuffer> bf_en = new_canary_buf(dev, sizeof(f_en), off4, f_en);
    id<MTLBuffer> bf_ep = new_canary_buf(dev, sizeof(f_ep), off4, f_ep);
    id<MTLBuffer> bf_bc = new_canary_buf(dev, sizeof(f_bc), off4, f_bc);
    id<MTLBuffer> bf_ld = new_canary_buf(dev, sizeof(f_ld), off4, f_ld);
    id<MTLBuffer> bf_dp = new_canary_buf(dev, sizeof(f_dp_ref), off4, NULL);
    id<MTLBuffer> bf_sm = new_canary_buf(dev, sum_sz, off4, NULL);

    id<MTLBuffer> bpl_q = new_canary_buf(dev, sizeof(pl_q), off4, pl_q);
    id<MTLBuffer> bpl_d = new_canary_buf(dev, sizeof(pl_d_ref), off4, NULL);
    id<MTLBuffer> bpl_sm = new_canary_buf(dev, sum_sz, off4, NULL);

    id<MTLBuffer> bs_pr = new_canary_buf(dev, sizeof(s_pr), off4, s_pr);
    id<MTLBuffer> bs_ag = new_canary_buf(dev, sizeof(s_ag), off4, s_ag);
    id<MTLBuffer> bs_su = new_canary_buf(dev, sizeof(s_su_ref), off4, NULL);
    id<MTLBuffer> bs_sm = new_canary_buf(dev, sum_sz, off4, NULL);

    id<MTLBuffer> bbk_ke = new_canary_buf(dev, sizeof(bk_ke), off4, bk_ke);
    id<MTLBuffer> bbk_kg = new_canary_buf(dev, sizeof(bk_kg), off4, bk_kg);
    id<MTLBuffer> bbk_la = new_canary_buf(dev, sizeof(bk_la_ref), off4, NULL);
    id<MTLBuffer> bbk_sm = new_canary_buf(dev, sum_sz, off4, NULL);

    id<MTLBuffer> bto_bc = new_canary_buf(dev, sizeof(to_bc), off4, to_bc);
    id<MTLBuffer> bto_ld = new_canary_buf(dev, sizeof(to_ld), off4, to_ld);
    id<MTLBuffer> bto_ro = new_canary_buf(dev, sizeof(to_ro_ref), off4, NULL);
    id<MTLBuffer> bto_sm = new_canary_buf(dev, sum_sz, off4, NULL);

    id<MTLBuffer> brs_ag = new_canary_buf(dev, sizeof(rs_ag), off4, rs_ag);
    id<MTLBuffer> brs_per = new_canary_buf(dev, sizeof(rs_per), off4, rs_per);
    id<MTLBuffer> brs_sa = new_canary_buf(dev, sizeof(rs_sa_ref), off4, NULL);
    id<MTLBuffer> brs_sm = new_canary_buf(dev, sum_sz, off4, NULL);

    // Chain ALL 6 _encode calls into ONE single MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(cb != nil);
    void *cb_ptr = (__bridge void *)cb;
    CHECK(bm_gpu_mech_frame3d_f32_encode(
              ctx, cb_ptr, mbuf(bf_xyz, off4), mbuf(bf_en, off4),
              mbuf(bf_ep, off4), mbuf(bf_bc, off4), mbuf(bf_ld, off4),
              mbuf(bf_dp, off4), mbuf_null(), mbuf_null(), mbuf_null(),
              mbuf(bf_sm, off4), &fp) == BM_OK);
    CHECK(bm_gpu_mech_plate_f32_encode(
              ctx, cb_ptr, mbuf(bpl_q, off4), mbuf(bpl_d, off4), mbuf_null(),
              mbuf_null(), mbuf(bpl_sm, off4), &plp) == BM_OK);
    CHECK(bm_gpu_mech_seismic_f32_encode(
              ctx, cb_ptr, mbuf(bs_pr, off4), mbuf(bs_ag, off4), mbuf_null(),
              mbuf(bs_su, off4), mbuf_null(), mbuf_null(), mbuf_null(),
              mbuf_null(), mbuf(bs_sm, off4), &sm) == BM_OK);
    CHECK(bm_gpu_mech_buckling_f32_encode(
              ctx, cb_ptr, mbuf(bbk_ke, off4), mbuf(bbk_kg, off4),
              mbuf(bbk_la, off4), mbuf_null(), mbuf_null(),
              mbuf(bbk_sm, off4), &bp) == BM_OK);
    CHECK(bm_gpu_mech_topopt_f32_encode(
              ctx, cb_ptr, mbuf(bto_bc, off4), mbuf(bto_ld, off4), mbuf_null(),
              mbuf(bto_ro, off4), mbuf_null(), mbuf_null(), mbuf_null(),
              mbuf(bto_sm, off4), &tp) == BM_OK);
    CHECK(bm_gpu_mech_resp_spec_f32_encode(
              ctx, cb_ptr, mbuf(brs_ag, off4), mbuf(brs_per, off4), mbuf_null(),
              mbuf_null(), mbuf_null(), mbuf(brs_sa, off4), mbuf_null(),
              mbuf_null(), mbuf_null(), mbuf_null(), mbuf(brs_sm, off4),
              &rp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check every output + every summary + every 0xA5 canary
    CHECK(rel_l2((const float *)((const uint8_t *)bf_dp.contents + off4),
                 f_dp_ref, 4u * 48u) < 5e-4);
    CHECK(rel_l2((const float *)((const uint8_t *)bpl_d.contents + off4),
                 pl_d_ref, 3u * 17u * 17u) < 2e-3);
    CHECK(rel_l2((const float *)((const uint8_t *)bs_su.contents + off4),
                 s_su_ref, 8u * 4u) < 5e-4);
    CHECK(rel_l2((const float *)((const uint8_t *)bbk_la.contents + off4),
                 bk_la_ref, 4u * 8u) < 5e-4);
    CHECK(rel_l2((const float *)((const uint8_t *)bto_ro.contents + off4),
                 to_ro_ref, 12u * 6u) < 5e-3);
    CHECK(rel_l2((const float *)((const uint8_t *)brs_sa.contents + off4),
                 rs_sa_ref, 6u * 16u) < 5e-4);

    id<MTLBuffer> sum_bufs[6] = {bf_sm, bpl_sm, bs_sm, bbk_sm, bto_sm, brs_sm};
    uint32_t exp_items[6] = {4u, 17u * 17u, 8u, 4u, 12u * 6u, 6u};
    for (int k = 0; k < 6; k++) {
        check_canaries(sum_bufs[k], off4, sum_sz);
        const uint32_t *w =
            (const uint32_t *)((const uint8_t *)sum_bufs[k].contents + off4);
        CHECK(w[3] == 0u && w[5] == 0u);
        CHECK(w[4] == exp_items[k]);
    }
    check_canaries(bf_dp, off4, sizeof(f_dp_ref));
    check_canaries(bpl_d, off4, sizeof(pl_d_ref));
    check_canaries(bs_su, off4, sizeof(s_su_ref));
    check_canaries(bbk_la, off4, sizeof(bk_la_ref));
    check_canaries(bto_ro, off4, sizeof(to_ro_ref));
    check_canaries(brs_sa, off4, sizeof(rs_sa_ref));

    // Pre-encoder atomicity: failed _encode leaves CB clean and committable
    id<MTLCommandBuffer> cb_atom = [q commandBuffer];
    void *cba = (__bridge void *)cb_atom;
    memset((uint8_t *)brs_sa.contents + off4, 0, sizeof(rs_sa_ref));
    CHECK(bm_gpu_mech_resp_spec_f32_encode(
              ctx, cba, mbuf(brs_ag, off4), mbuf(brs_per, off4), mbuf_null(),
              mbuf_null(), mbuf_null(), mbuf(brs_sa, off4), mbuf_null(),
              mbuf_null(), mbuf_null(), mbuf_null(), mbuf_null(), &rp) == BM_OK);
    // Now pass an invalid undersized buffer to all 6 _encode calls -> fail cleanly
    id<MTLBuffer> tiny = new_shared_buf(dev, 4u, NULL);
    CHECK(bm_gpu_mech_frame3d_f32_encode(
              ctx, cba, mbuf(tiny, 0), mbuf(bf_en, off4), mbuf(bf_ep, off4),
              mbuf(bf_bc, off4), mbuf(bf_ld, off4), mbuf(bf_dp, off4),
              mbuf_null(), mbuf_null(), mbuf_null(), mbuf_null(), &fp) ==
          BM_ERR_ARG);
    CHECK(bm_gpu_mech_plate_f32_encode(ctx, cba, mbuf(tiny, 0),
                                       mbuf(bpl_d, off4), mbuf_null(),
                                       mbuf_null(), mbuf_null(), &plp) ==
          BM_ERR_ARG);
    CHECK(bm_gpu_mech_seismic_f32_encode(
              ctx, cba, mbuf(tiny, 0), mbuf(bs_ag, off4), mbuf_null(),
              mbuf(bs_su, off4), mbuf_null(), mbuf_null(), mbuf_null(),
              mbuf_null(), mbuf_null(), &sm) == BM_ERR_ARG);
    CHECK(bm_gpu_mech_buckling_f32_encode(ctx, cba, mbuf(tiny, 0),
                                          mbuf(bbk_kg, off4), mbuf(bbk_la, off4),
                                          mbuf_null(), mbuf_null(), mbuf_null(),
                                          &bp) == BM_ERR_ARG);
    CHECK(bm_gpu_mech_topopt_f32_encode(
              ctx, cba, mbuf(tiny, 0), mbuf(bto_ld, off4), mbuf_null(),
              mbuf(bto_ro, off4), mbuf_null(), mbuf_null(), mbuf_null(),
              mbuf_null(), &tp) == BM_ERR_ARG);
    CHECK(bm_gpu_mech_resp_spec_f32_encode(
              ctx, cba, mbuf(tiny, 0), mbuf(brs_per, off4), mbuf_null(),
              mbuf_null(), mbuf_null(), mbuf(brs_sa, off4), mbuf_null(),
              mbuf_null(), mbuf_null(), mbuf_null(), mbuf_null(), &rp) ==
          BM_ERR_ARG);
    [cb_atom commit];
    [cb_atom waitUntilCompleted];
    CHECK(cb_atom.status == MTLCommandBufferStatusCompleted);
    CHECK(rel_l2((const float *)((const uint8_t *)brs_sa.contents + off4),
                 rs_sa_ref, 6u * 16u) < 5e-4);

    // 10 concurrent in-flight CBs sharing ctx (stresses per-slot MTLSharedEvent pool)
    NSMutableArray<id<MTLCommandBuffer>> *cbs = [NSMutableArray arrayWithCapacity:10];
    NSMutableArray<id<MTLBuffer>> *outs_d = [NSMutableArray arrayWithCapacity:10];
    NSMutableArray<id<MTLBuffer>> *outs_r = [NSMutableArray arrayWithCapacity:10];
    for (int i = 0; i < 10; i++) {
        id<MTLBuffer> od = new_shared_buf(dev, sizeof(pl_d_ref), NULL);
        id<MTLBuffer> orho = new_shared_buf(dev, sizeof(to_ro_ref), NULL);
        id<MTLCommandBuffer> cbi = [q commandBuffer];
        CHECK(bm_gpu_mech_plate_f32_encode(ctx, (__bridge void *)cbi,
                                           mbuf(bpl_q, off4), mbuf(od, 0),
                                           mbuf_null(), mbuf_null(),
                                           mbuf_null(), &plp) == BM_OK);
        CHECK(bm_gpu_mech_topopt_f32_encode(
                  ctx, (__bridge void *)cbi, mbuf(bto_bc, off4),
                  mbuf(bto_ld, off4), mbuf_null(), mbuf(orho, 0), mbuf_null(),
                  mbuf_null(), mbuf_null(), mbuf_null(), &tp) == BM_OK);
        [cbi commit];
        [cbs addObject:cbi];
        [outs_d addObject:od];
        [outs_r addObject:orho];
    }
    for (int i = 0; i < 10; i++) {
        [cbs[i] waitUntilCompleted];
        CHECK(cbs[i].status == MTLCommandBufferStatusCompleted);
        CHECK(rel_l2((const float *)outs_d[i].contents, pl_d_ref, 3u * 17u * 17u) < 2e-3);
        CHECK(rel_l2((const float *)outs_r[i].contents, to_ro_ref, 12u * 6u) < 5e-3);
    }

    bm_gpu_mech_free(ctx);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    printf("  [hw] HETERO 0.01/0.50/0.99 splits, unaligned off4, 66-call info==NULL recalibration...\n");
    char msg[256] = {0};
    bm_gpu_mech *ctx = NULL;
    CHECK(bm_gpu_mech_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MECH_HETERO, &ctx, msg, sizeof(msg)) == BM_OK);

    // set_split validation
    CHECK(bm_gpu_mech_set_split(NULL, 0.5f) == BM_ERR_ARG);
    CHECK(bm_gpu_mech_set_split(ctx, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_mech_set_split(ctx, INFINITY) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_mech_set_split(ctx, -0.01f) == BM_ERR_RANGE);
    CHECK(bm_gpu_mech_set_split(ctx, 1.0f) == BM_ERR_RANGE);
    CHECK(bm_gpu_mech_set_split(ctx, 0.0f) == BM_OK);

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    const size_t off4 = 4u;

    // 1. Frame3D extreme splits + off4
    {
        uint32_t B = 24u, N = 8u, M = 12u, D = 48u;
        float *xyz = (float *)malloc((size_t)B * N * 12u);
        uint32_t *en = (uint32_t *)malloc((size_t)B * M * 8u);
        float *ep = (float *)malloc((size_t)B * M * 48u);
        uint32_t *bc = (uint32_t *)malloc((size_t)B * D * 4u);
        float *ld = (float *)malloc((size_t)B * D * 4u);
        float *dp_ref = (float *)malloc((size_t)B * D * 4u);
        uint64_t seed = 0x5187A1ull;
        for (uint32_t b = 0u; b < B; b++) {
            make_test_frame(N, M, &seed, xyz + b * N * 3u, en + b * M * 2u,
                            ep + b * M * 12u, bc + b * D, ld + b * D);
        }
        bm_mech_frame3d_params fp = {B, N, M, 0u, 0u};
        CHECK(bm_cpu_mech_frame3d_f32(xyz, en, ep, bc, ld, dp_ref, NULL, NULL,
                                      NULL, &fp, NULL) == BM_OK);
        id<MTLBuffer> b_xyz = new_canary_buf(dev, (size_t)B * N * 12u, off4, xyz);
        id<MTLBuffer> b_en = new_canary_buf(dev, (size_t)B * M * 8u, off4, en);
        id<MTLBuffer> b_ep = new_canary_buf(dev, (size_t)B * M * 48u, off4, ep);
        id<MTLBuffer> b_bc = new_canary_buf(dev, (size_t)B * D * 4u, off4, bc);
        id<MTLBuffer> b_ld = new_canary_buf(dev, (size_t)B * D * 4u, off4, ld);
        id<MTLBuffer> b_dp = new_canary_buf(dev, (size_t)B * D * 4u, off4, NULL);
        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_mech_set_split(ctx, splits[si]) == BM_OK);
            bm_mech_info hi;
            CHECK(bm_gpu_mech_frame3d_f32(ctx, mbuf(b_xyz, off4), mbuf(b_en, off4),
                                          mbuf(b_ep, off4), mbuf(b_bc, off4),
                                          mbuf(b_ld, off4), mbuf(b_dp, off4),
                                          mbuf_null(), mbuf_null(), mbuf_null(),
                                          &fp, &hi) == BM_OK);
            CHECK(hi.gpu_items > 0u && hi.cpu_items > 0u &&
                  hi.gpu_items + hi.cpu_items == B);
            check_canaries(b_dp, off4, (size_t)B * D * 4u);
            CHECK(rel_l2((const float *)((const uint8_t *)b_dp.contents + off4),
                         dp_ref, (size_t)B * D) < 5e-4);
        }
        free(xyz); free(en); free(ep); free(bc); free(ld); free(dp_ref);
    }

    // 2. Seismic extreme splits + off4 + 66-call steady info == NULL recalibration
    {
        uint32_t B = 32u, Ns = 4u, Nt = 64u;
        float *pr = (float *)malloc((size_t)B * Ns * 32u);
        float ag[64];
        float *su_ref = (float *)malloc((size_t)B * 16u);
        for (uint32_t k = 0u; k < Nt; k++) ag[k] = 3.0f * sinf(0.15f * (float)k);
        for (uint32_t i = 0u; i < B * Ns; i++) {
            float *qst = pr + i * 8u;
            qst[0] = 1e5f; qst[1] = 2e7f; qst[2] = 0.1f; qst[3] = 1.0f;
            qst[4] = 50.0f; qst[5] = 15.0f; qst[6] = 2.0f; qst[7] = 0.04f;
        }
        bm_mech_seismic_params sm = {
            B, Ns, Nt, 0.01f, 0.3f, 0.002f, 0.0f, 8u, 1e-6f, 0u,
            BM_MECH_SEISMIC_FLAG_SHARED_AG
        };
        CHECK(bm_cpu_mech_seismic_f32(pr, ag, NULL, su_ref, NULL, NULL, NULL,
                                      NULL, &sm, NULL) == BM_OK);
        id<MTLBuffer> b_pr = new_canary_buf(dev, (size_t)B * Ns * 32u, off4, pr);
        id<MTLBuffer> b_ag = new_canary_buf(dev, sizeof(ag), off4, ag);
        id<MTLBuffer> b_su = new_canary_buf(dev, (size_t)B * 16u, off4, NULL);
        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_mech_set_split(ctx, splits[si]) == BM_OK);
            bm_mech_info hi;
            CHECK(bm_gpu_mech_seismic_f32(ctx, mbuf(b_pr, off4), mbuf(b_ag, off4),
                                          mbuf_null(), mbuf(b_su, off4),
                                          mbuf_null(), mbuf_null(), mbuf_null(),
                                          mbuf_null(), &sm, &hi) == BM_OK);
            CHECK(hi.gpu_items > 0u && hi.cpu_items > 0u &&
                  hi.gpu_items + hi.cpu_items == B);
            check_canaries(b_su, off4, (size_t)B * 16u);
            CHECK(rel_l2((const float *)((const uint8_t *)b_su.contents + off4),
                         su_ref, (size_t)B * 4u) < 5e-4);
        }

        // Restore adaptive calibration (0.0f) and run 66 calls with info == NULL
        CHECK(bm_gpu_mech_set_split(ctx, 0.0f) == BM_OK);
        for (int call = 0; call < 66; call++) {
            CHECK(bm_gpu_mech_seismic_f32(ctx, mbuf(b_pr, off4), mbuf(b_ag, off4),
                                          mbuf_null(), mbuf(b_su, off4),
                                          mbuf_null(), mbuf_null(), mbuf_null(),
                                          mbuf_null(), &sm, NULL) == BM_OK);
        }
        bm_mech_info final_hi;
        CHECK(bm_gpu_mech_seismic_f32(ctx, mbuf(b_pr, off4), mbuf(b_ag, off4),
                                      mbuf_null(), mbuf(b_su, off4),
                                      mbuf_null(), mbuf_null(), mbuf_null(),
                                      mbuf_null(), &sm, &final_hi) == BM_OK);
        CHECK(final_hi.gpu_items + final_hi.cpu_items == B);
        CHECK(rel_l2((const float *)((const uint8_t *)b_su.contents + off4),
                     su_ref, (size_t)B * 4u) < 5e-4);
        free(pr); free(su_ref);
    }

    // 3. Buckling + RespSpec extreme splits
    {
        uint32_t B = 20u, N = 8u;
        float *ke = (float *)malloc((size_t)B * 64u * 4u);
        float *kg = (float *)malloc((size_t)B * 64u * 4u);
        float *la_ref = (float *)malloc((size_t)B * 8u * 4u);
        for (uint32_t b = 0u; b < B; b++) {
            make_euler_column(4u, 3.0 + 0.05 * (double)b, 1e6, 0,
                              ke + b * 64u, kg + b * 64u);
        }
        bm_mech_buckling_params bp = {B, N, N, BM_MECH_BUCKLING_GEOMETRIC, 0u, 0u};
        CHECK(bm_cpu_mech_buckling_f32(ke, kg, la_ref, NULL, NULL, &bp, NULL) ==
              BM_OK);
        id<MTLBuffer> b_ke = new_canary_buf(dev, (size_t)B * 256u, off4, ke);
        id<MTLBuffer> b_kg = new_canary_buf(dev, (size_t)B * 256u, off4, kg);
        id<MTLBuffer> b_la = new_canary_buf(dev, (size_t)B * 32u, off4, NULL);
        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_mech_set_split(ctx, splits[si]) == BM_OK);
            bm_mech_info hi;
            CHECK(bm_gpu_mech_buckling_f32(ctx, mbuf(b_ke, off4),
                                           mbuf(b_kg, off4), mbuf(b_la, off4),
                                           mbuf_null(), mbuf_null(), &bp,
                                           &hi) == BM_OK);
            CHECK(hi.gpu_items > 0u && hi.cpu_items > 0u &&
                  hi.gpu_items + hi.cpu_items == B);
            check_canaries(b_la, off4, (size_t)B * 32u);
            CHECK(rel_l2((const float *)((const uint8_t *)b_la.contents + off4),
                         la_ref, (size_t)B * 8u) < 5e-4);
        }
        free(ke); free(kg); free(la_ref);
    }
    {
        uint32_t B = 24u, Nt = 64u, Np = 32u;
        float *ag = (float *)malloc((size_t)B * Nt * 4u);
        float per[32];
        float *sa_ref = (float *)malloc((size_t)B * Np * 4u);
        for (uint32_t i = 0u; i < B * Nt; i++) ag[i] = 2.0f * sinf(0.09f * (float)i);
        for (uint32_t i = 0u; i < Np; i++) per[i] = 0.05f + 0.1f * (float)i;
        bm_mech_resp_spec_params rp = {B, Nt, Np, 0u, 0.01f, 0.05f, 0u, 0u};
        CHECK(bm_cpu_mech_resp_spec_f32(ag, per, NULL, NULL, NULL, sa_ref, NULL,
                                        NULL, NULL, NULL, &rp, NULL) == BM_OK);
        id<MTLBuffer> b_ag = new_canary_buf(dev, (size_t)B * Nt * 4u, off4, ag);
        id<MTLBuffer> b_per = new_canary_buf(dev, sizeof(per), off4, per);
        id<MTLBuffer> b_sa = new_canary_buf(dev, (size_t)B * Np * 4u, off4, NULL);
        for (int si = 0; si < 3; si++) {
            CHECK(bm_gpu_mech_set_split(ctx, splits[si]) == BM_OK);
            bm_mech_info hi;
            CHECK(bm_gpu_mech_resp_spec_f32(ctx, mbuf(b_ag, off4),
                                            mbuf(b_per, off4), mbuf_null(),
                                            mbuf_null(), mbuf_null(),
                                            mbuf(b_sa, off4), mbuf_null(),
                                            mbuf_null(), mbuf_null(),
                                            mbuf_null(), &rp, &hi) == BM_OK);
            CHECK(hi.gpu_items > 0u && hi.cpu_items > 0u &&
                  hi.gpu_items + hi.cpu_items == B);
            check_canaries(b_sa, off4, (size_t)B * Np * 4u);
            CHECK(rel_l2((const float *)((const uint8_t *)b_sa.contents + off4),
                         sa_ref, (size_t)B * Np) < 5e-4);
        }
        free(ag); free(sa_ref);
    }

    bm_gpu_mech_free(ctx);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_mech *ctx_het;
    bm_gpu_mech *ctx_gpu;
    uint32_t tid;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)varg;
        uint32_t B = 16u, Nt = 64u, Np = 32u;
        float *ag = (float *)malloc((size_t)B * Nt * 4u);
        float per[32];
        for (uint32_t i = 0u; i < B * Nt; i++) {
            ag[i] = sinf(0.1f * (float)(i + a->tid * 7u));
        }
        for (uint32_t i = 0u; i < Np; i++) per[i] = 0.05f + 0.1f * (float)i;
        id<MTLBuffer> b_ag = new_shared_buf(a->dev, (size_t)B * Nt * 4u, ag);
        id<MTLBuffer> b_per = new_shared_buf(a->dev, sizeof(per), per);
        id<MTLBuffer> b_sa = new_shared_buf(a->dev, (size_t)B * Np * 4u, NULL);
        bm_mech_resp_spec_params rp = {B, Nt, Np, 0u, 0.01f, 0.05f, 2u, 0u};

        float ke[4 * 64], kg[4 * 64];
        for (uint32_t b = 0u; b < 4u; b++) {
            make_euler_column(4u, 3.0 + 0.1 * (double)b, 1e6, 0,
                              ke + b * 64u, kg + b * 64u);
        }
        id<MTLBuffer> b_ke = new_shared_buf(a->dev, sizeof(ke), ke);
        id<MTLBuffer> b_kg = new_shared_buf(a->dev, sizeof(kg), kg);
        id<MTLBuffer> b_la = new_shared_buf(a->dev, 4u * 8u * 4u, NULL);
        bm_mech_buckling_params bp = {4u, 8u, 8u, BM_MECH_BUCKLING_GEOMETRIC, 2u, 0u};

        for (int it = 0; it < 6; it++) {
            float frac = (it % 3 == 0) ? 0.0f : (it % 3 == 1 ? 0.35f : 0.70f);
            CHECK(bm_gpu_mech_set_split(a->ctx_het, frac) == BM_OK);
            CHECK(bm_gpu_mech_resp_spec_f32(a->ctx_het, mbuf(b_ag, 0),
                                            mbuf(b_per, 0), mbuf_null(),
                                            mbuf_null(), mbuf_null(),
                                            mbuf(b_sa, 0), mbuf_null(),
                                            mbuf_null(), mbuf_null(),
                                            mbuf_null(), &rp, NULL) == BM_OK);
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            CHECK(bm_gpu_mech_buckling_f32_encode(
                      a->ctx_gpu, (__bridge void *)cb, mbuf(b_ke, 0),
                      mbuf(b_kg, 0), mbuf(b_la, 0), mbuf_null(), mbuf_null(),
                      mbuf_null(), &bp) == BM_OK);
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted);
        }
        free(ag);
    }
    return NULL;
}

static void test_hw_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] 4-caller shared-handle GPU/HETERO/_encode/set_split TSan stress...\n");
    char msg[256] = {0};
    bm_gpu_mech *ctx_het = NULL, *ctx_gpu = NULL;
    CHECK(bm_gpu_mech_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MECH_HETERO, &ctx_het, msg, sizeof(msg)) == BM_OK);
    CHECK(bm_gpu_mech_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MECH_GPU, &ctx_gpu, msg, sizeof(msg)) == BM_OK);
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (hw_tsan_arg){dev, q, ctx_het, ctx_gpu, i};
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) pthread_join(th[i], NULL);
    bm_gpu_mech_free(ctx_het);
    bm_gpu_mech_free(ctx_gpu);
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    printf("  [hw] Audit hardening: tg64 shift/scale, sg32 extreme scale, FIXED_NEWTON, resp_spec w^3/R^2, private topopt aux_value...\n");
    char msg[256] = {0};
    bm_gpu_mech *ctx = NULL;
    CHECK(bm_gpu_mech_create((__bridge void *)dev, (__bridge void *)q,
                             BM_MECH_GPU, &ctx, msg, sizeof(msg)) == BM_OK);

    // 1. Buckling sg32 (N=16) and tg64 (N=40) extreme scale (Ke ~ 1e25, Kg ~ 1e24) + tg64 race stress
    const uint32_t b_dims[2] = {16u, 40u};
    for (int k = 0; k < 2; k++) {
        uint32_t B = 8u, N = b_dims[k], Nm = 8u;
        float *ke = (float *)calloc((size_t)B * N * N, sizeof(float));
        float *kg = (float *)calloc((size_t)B * N * N, sizeof(float));
        float *la_ref = (float *)malloc((size_t)B * Nm * sizeof(float));
        float *rs_ref = (float *)malloc((size_t)B * Nm * sizeof(float));
        for (uint32_t b = 0u; b < B; b++) {
            float *Ke = ke + (size_t)b * N * N;
            float *Kg = kg + (size_t)b * N * N;
            for (uint32_t i = 0u; i < N; i++) {
                Ke[i * N + i] = (8.0f + 0.3f * (float)i + 0.1f * (float)b) * 1e25f;
                Kg[i * N + i] = (2.0f + 0.05f * (float)i) * 1e24f;
                if (i + 1u < N) {
                    Ke[i * N + (i + 1u)] = Ke[(i + 1u) * N + i] = -1.5e25f;
                    Kg[i * N + (i + 1u)] = Kg[(i + 1u) * N + i] = 0.2e24f;
                }
            }
        }
        bm_mech_buckling_params bp = {B, N, Nm, BM_MECH_BUCKLING_GEOMETRIC, 1u, 0u};
        CHECK(bm_cpu_mech_buckling_f32(ke, kg, la_ref, NULL, rs_ref, &bp, NULL) == BM_OK);
        id<MTLBuffer> b_ke = new_shared_buf(dev, (size_t)B * N * N * 4u, ke);
        id<MTLBuffer> b_kg = new_shared_buf(dev, (size_t)B * N * N * 4u, kg);
        id<MTLBuffer> b_la = new_shared_buf(dev, (size_t)B * Nm * 4u, NULL);
        id<MTLBuffer> b_mo = new_shared_buf(dev, (size_t)B * Nm * N * 4u, NULL);
        id<MTLBuffer> b_rs = new_shared_buf(dev, (size_t)B * Nm * 4u, NULL);
        CHECK(bm_gpu_mech_buckling_f32(ctx, mbuf(b_ke, 0), mbuf(b_kg, 0),
                                       mbuf(b_la, 0), mbuf(b_mo, 0),
                                       mbuf(b_rs, 0), &bp, NULL) == BM_OK);
        CHECK(rel_l2((const float *)b_la.contents, la_ref, (size_t)B * Nm) < 5e-4);
        const float *rs_gpu = (const float *)b_rs.contents;
        for (size_t i = 0u; i < (size_t)B * Nm; i++) {
            CHECK(isfinite(rs_gpu[i]) && rs_gpu[i] < 1e-3f);
        }
        free(ke); free(kg); free(la_ref); free(rs_ref);
    }

    // 2. Seismic k_seis_fast FIXED_NEWTON CPU/GPU parity & energy balance
    {
        float pr_fn[4 * 8];
        for (uint32_t s_i = 0u; s_i < 4u; s_i++) {
            float *qst = pr_fn + s_i * 8u;
            qst[0] = 1.0e5f; qst[1] = 2.0e7f; qst[2] = 0.10f; qst[3] = 1.0f;
            qst[4] = 80.0f; qst[5] = 25.0f; qst[6] = 2.0f; qst[7] = 0.04f;
        }
        float ag_fn[128];
        for (uint32_t k = 0u; k < 128u; k++) {
            ag_fn[k] = 5.5f * sinf(0.11f * (float)k) * expf(-0.004f * (float)k);
        }
        float su_ref[4], en_ref[5];
        bm_mech_seismic_params sf = {
            .batch = 1u, .n_stories = 4u, .n_steps = 128u, .dt = 0.01f,
            .rayleigh_m = 0.35f, .rayleigh_k = 0.002f, .hht_alpha = 0.0f,
            .max_newton = 6u, .newton_tol = 1e-6f, .threads = 1u,
            .flags = BM_MECH_SEISMIC_FLAG_SHARED_AG | BM_MECH_SEISMIC_FLAG_FIXED_NEWTON
        };
        CHECK(bm_cpu_mech_seismic_f32(pr_fn, ag_fn, NULL, su_ref, NULL, NULL,
                                      NULL, en_ref, &sf, NULL) == BM_OK);
        id<MTLBuffer> b_pr = new_shared_buf(dev, sizeof(pr_fn), pr_fn);
        id<MTLBuffer> b_ag = new_shared_buf(dev, sizeof(ag_fn), ag_fn);
        id<MTLBuffer> b_su = new_shared_buf(dev, sizeof(su_ref), NULL);
        id<MTLBuffer> b_en = new_shared_buf(dev, sizeof(en_ref), NULL);
        CHECK(bm_gpu_mech_seismic_f32(ctx, mbuf(b_pr, 0), mbuf(b_ag, 0),
                                      mbuf_null(), mbuf(b_su, 0), mbuf_null(),
                                      mbuf_null(), mbuf_null(), mbuf(b_en, 0),
                                      &sf, NULL) == BM_OK);
        CHECK(rel_l2((const float *)b_su.contents, su_ref, 4u) < 5e-4);
        CHECK(rel_l2((const float *)b_en.contents, en_ref, 5u) < 1e-3);
        const float *eg = (const float *)b_en.contents;
        double e_in_g = (double)eg[0];
        double e_sum_g = (double)eg[1] + (double)eg[2] + (double)eg[3] + (double)eg[4];
        CHECK(fabs(e_in_g - e_sum_g) / fmax(fabs(e_in_g), 1.0) < 1e-3);
    }

    // 3. RespSpec GPU high-w (w^3 > FLT_MAX) & huge-R (R^2 > FLT_MAX) CPU/GPU parity
    {
        float ag_hi[16];
        for (uint32_t k = 0u; k < 16u; k++) ag_hi[k] = sinf(0.4f * (float)k);
        float per_hi[2] = {1e-13f, 2e-13f};
        float sa_ref[2], mc_ref[2];
        bm_mech_resp_spec_params rhi = {
            .batch = 1u, .n_steps = 16u, .n_periods = 2u, .n_modes = 2u,
            .dt = 1e-12f, .default_damping = 0.05f, .threads = 1u, .flags = 0u
        };
        CHECK(bm_cpu_mech_resp_spec_f32(ag_hi, per_hi, NULL, NULL, NULL, sa_ref,
                                        NULL, NULL, NULL, mc_ref, &rhi, NULL) == BM_OK);
        id<MTLBuffer> b_ag = new_shared_buf(dev, sizeof(ag_hi), ag_hi);
        id<MTLBuffer> b_pr = new_shared_buf(dev, sizeof(per_hi), per_hi);
        id<MTLBuffer> b_sa = new_shared_buf(dev, sizeof(sa_ref), NULL);
        id<MTLBuffer> b_mc = new_shared_buf(dev, sizeof(mc_ref), NULL);
        CHECK(bm_gpu_mech_resp_spec_f32(ctx, mbuf(b_ag, 0), mbuf(b_pr, 0),
                                        mbuf_null(), mbuf_null(), mbuf_null(),
                                        mbuf(b_sa, 0), mbuf_null(), mbuf_null(),
                                        mbuf_null(), mbuf(b_mc, 0), &rhi, NULL) == BM_OK);
        CHECK(rel_l2((const float *)b_sa.contents, sa_ref, 2u) < 5e-4);
        CHECK(rel_l2((const float *)b_mc.contents, mc_ref, 2u) < 5e-4);

        float ag_big[16];
        for (uint32_t k = 0u; k < 16u; k++) ag_big[k] = 1e24f * sinf(0.4f * (float)k);
        float per_big[2] = {0.2f, 0.25f};
        bm_mech_resp_spec_params rbig = {
            .batch = 1u, .n_steps = 16u, .n_periods = 2u, .n_modes = 2u,
            .dt = 0.01f, .default_damping = 0.05f, .threads = 1u, .flags = 0u
        };
        CHECK(bm_cpu_mech_resp_spec_f32(ag_big, per_big, NULL, NULL, NULL, sa_ref,
                                        NULL, NULL, NULL, mc_ref, &rbig, NULL) == BM_OK);
        memcpy(b_ag.contents, ag_big, sizeof(ag_big));
        memcpy(b_pr.contents, per_big, sizeof(per_big));
        CHECK(bm_gpu_mech_resp_spec_f32(ctx, mbuf(b_ag, 0), mbuf(b_pr, 0),
                                        mbuf_null(), mbuf_null(), mbuf_null(),
                                        mbuf(b_sa, 0), mbuf_null(), mbuf_null(),
                                        mbuf_null(), mbuf(b_mc, 0), &rbig, NULL) == BM_OK);
        CHECK(rel_l2((const float *)b_mc.contents, mc_ref, 2u) < 5e-4);
    }

    // 4. Private TopOpt NO_UPDATE info->aux_value matches actual mean(rho_init), not params->volfrac
    {
        uint32_t bcm[2 * 5 * 4] = {0};
        float ld[2 * 5 * 4] = {0};
        for (uint32_t iy = 0u; iy <= 3u; iy++) bcm[iy * 5u] = 1u;
        bcm[20u + 4u] = 1u;
        ld[20u + 3u * 5u] = -1.0f;
        float ri[12];
        for (int i = 0; i < 12; i++) ri[i] = 0.72f;
        bm_mech_topopt_params tp = {
            4u, 3u, 1u, 1.0f, 1e-6f, 0.3f, 3.0f, 0.40f, 1e-3f, 0.0f, 0.2f,
            1u, 20u, 1e-5f, 0u, BM_MECH_TOPOPT_FLAG_NO_UPDATE
        };
        id<MTLBuffer> p_bc = make_private_copy(dev, q, bcm, sizeof(bcm));
        id<MTLBuffer> p_ld = make_private_copy(dev, q, ld, sizeof(ld));
        id<MTLBuffer> p_ri = make_private_copy(dev, q, ri, sizeof(ri));
        id<MTLBuffer> p_ro = make_private_copy(dev, q, NULL, sizeof(ri));
        bm_mech_info hi;
        CHECK(bm_gpu_mech_topopt_f32(ctx, mbuf(p_bc, 0), mbuf(p_ld, 0),
                                     mbuf(p_ri, 0), mbuf(p_ro, 0), mbuf_null(),
                                     mbuf_null(), mbuf_null(), &tp, &hi) == BM_OK);
        CHECK(fabs(hi.aux_value - 0.72) < 1e-5);
    }

    bm_gpu_mech_free(ctx);
}

static void run_hw_suite(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (!dev) {
            fprintf(stderr, "No Metal device available\n");
            exit(77);
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil);
        test_hw_parity(dev, q);
        test_hw_private_and_validation(dev, q);
        test_hw_single_cb_encode(dev, q);
        test_hw_hetero_splits_and_recal(dev, q);
        test_hw_concurrency(dev, q);
        test_hw_audit_hardening(dev, q);
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        printf("Running mech hardware suite...\n");
        run_hw_suite();
        if (g_fail != 0) {
            fprintf(stderr, "FAIL: mech_hw (%d failures)\n", g_fail);
            return 1;
        }
        printf("PASS: mech_hw\n");
        return 0;
    }
    printf("Running mech CPU suite...\n");
    test_validation_cpu();
    test_frame3d_cpu();
    test_plate_cpu();
    test_seismic_cpu();
    test_buckling_cpu();
    test_topopt_cpu();
    test_resp_spec_cpu();
    test_cpu_audit_hardening();
    test_cpu_concurrency();
    if (g_fail != 0) {
        fprintf(stderr, "FAIL: test_mech (%d failures)\n", g_fail);
        return 1;
    }
    printf("PASS: test_mech\n");
    return 0;
}
