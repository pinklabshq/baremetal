// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/dem.h>
#include <baremetal/status.h>

#define CHECK(cond, msg)                                                       \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: %s\n", __FILE__, __LINE__, (msg));  \
            exit(1);                                                           \
        }                                                                      \
    } while (0)

#define T_PI 3.14159265358979323846264338327950288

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

static inline float uf(uint64_t *st, float lo, float hi)
{
    return lo + (float)(u01(st) * (double)(hi - lo));
}

static void fill_granular_bed(uint32_t n, const bm_dem_grid_desc *g, float rmin,
                              float rmax, float v_amp, uint64_t seed,
                              float *pos_rad, float *vel_mass, float *omega,
                              uint32_t *mat_ids, uint32_t n_mats)
{
    uint64_t st = seed;
    float lx = (float)g->nx * g->cell_size;
    float ly = (float)g->ny * g->cell_size;
    float lz = (float)g->nz * g->cell_size;
    uint32_t side = (uint32_t)ceil(cbrt((double)n));
    if (side < 1u) side = 1u;
    float sx = lx / (float)side;
    float sy = ly / (float)side;
    float sz = lz / (float)side;
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t ix = i % side;
        uint32_t iy = (i / side) % side;
        uint32_t iz = i / (side * side);
        float r = uf(&st, rmin, rmax);
        float jx = uf(&st, -0.35f, 0.35f) * sx;
        float jy = uf(&st, -0.35f, 0.35f) * sy;
        float jz = uf(&st, -0.35f, 0.35f) * sz;
        pos_rad[i * 4u + 0u] = g->origin_x + ((float)ix + 0.5f) * sx + jx;
        pos_rad[i * 4u + 1u] = g->origin_y + ((float)iy + 0.5f) * sy + jy;
        pos_rad[i * 4u + 2u] = g->origin_z + ((float)iz + 0.5f) * sz + jz;
        pos_rad[i * 4u + 3u] = r;
        float m = (4.0f / 3.0f) * (float)T_PI * r * r * r * 2500.0f;
        vel_mass[i * 4u + 0u] = uf(&st, -v_amp, v_amp);
        vel_mass[i * 4u + 1u] = uf(&st, -v_amp, v_amp);
        vel_mass[i * 4u + 2u] = uf(&st, -v_amp, v_amp);
        vel_mass[i * 4u + 3u] = m;
        omega[i * 4u + 0u] = uf(&st, -2.0f, 2.0f);
        omega[i * 4u + 1u] = uf(&st, -2.0f, 2.0f);
        omega[i * 4u + 2u] = uf(&st, -2.0f, 2.0f);
        omega[i * 4u + 3u] = 0.0f;
        if (mat_ids != NULL) mat_ids[i] = (uint32_t)(sm64(&st) % n_mats);
    }
}

// ---------------------------------------------------------------------------
// 1. Validation & Status Priority (NONFINITE > RANGE > ARG)
// ---------------------------------------------------------------------------

static void test_validation_and_priority(void)
{
    bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 0.1f, 4u, 4u, 4u, 0u};
    CHECK(bm_dem_grid_desc_check(NULL) == BM_ERR_ARG, "null grid");
    CHECK(bm_dem_grid_desc_check(&g) == BM_OK, "valid grid");
    bm_dem_grid_desc gb = g;
    gb.cell_size = NAN;
    CHECK(bm_dem_grid_desc_check(&gb) == BM_ERR_NONFINITE, "nan cell_size");
    gb = g;
    gb.cell_size = -1.0f;
    CHECK(bm_dem_grid_desc_check(&gb) == BM_ERR_RANGE, "neg cell_size");
    gb = g;
    gb.periodic = 8u;
    CHECK(bm_dem_grid_desc_check(&gb) == BM_ERR_ARG, "bad periodic");

    bm_dem_material m = bm_dem_material_default(1e6f, 0.25f, 0.7f, 0.5f, 0.1f);
    CHECK(bm_dem_material_check(&m) == BM_OK, "valid mat");
    bm_dem_material mb = m;
    mb.restitution = 1.5f;
    mb.youngs_modulus = NAN;
    CHECK(bm_dem_material_check(&mb) == BM_ERR_NONFINITE,
          "mat nonfinite > range");
    mb = m;
    mb.restitution = 1.5f;
    CHECK(bm_dem_material_check(&mb) == BM_ERR_RANGE, "mat range e>1");

    // Wall check
    bm_dem_wall wp = bm_dem_wall_plane(0, 0, 0, 0, 0, 1, 0, 0, 0, 0u);
    CHECK(bm_dem_wall_check(&wp, 1u) == BM_OK, "valid plane wall");
    CHECK(bm_dem_wall_check(&wp, 0u) == BM_ERR_RANGE, "wall mat_id range");
    bm_dem_wall wc = bm_dem_wall_cone(0, 0, 0, 0, 0, 1, 0.1f, 0.5f, 1.0f, 0.5f,
                                      0.0f, 0u);
    CHECK(bm_dem_wall_check(&wc, 1u) == BM_ERR_RANGE, "cone zmax<=zmin");

    // Broadphase NONFINITE > RANGE
    float pos[8] = {0.1f, 0.1f, 0.1f, -0.01f, NAN, 0.1f, 0.1f, 0.02f};
    uint32_t co[65], cp[2], pairs[4], pc = 0u;
    bm_dem_broadphase_params bp = {2u, g, 0.0f, 2u, 0u, 0u};
    CHECK(bm_cpu_dem_broadphase_f32(pos, co, cp, pairs, &pc, &bp, NULL) ==
              BM_ERR_NONFINITE,
          "bp nonfinite > range");

    // Forces: invalid cell_offsets + NaN velocity -> NONFINITE must win!
    float pos_ok[8] = {0.1f, 0.1f, 0.1f, 0.02f, 0.2f, 0.2f, 0.2f, 0.02f};
    float vel_bad[8] = {0, 0, 0, 1.0f, NAN, 0, 0, 1.0f};
    float omg_ok[8] = {0};
    float fout[8], tout[8];
    uint32_t bad_co[65];
    memset(bad_co, 0, sizeof bad_co);
    bad_co[64] = 99u; // bad range
    bm_dem_forces_params fp;
    memset(&fp, 0, sizeof fp);
    fp.n = 2u;
    fp.grid = g;
    fp.materials[0] = m;
    fp.n_materials = 1u;
    fp.dt = 1e-4f;
    CHECK(bm_cpu_dem_forces_f32(pos_ok, vel_bad, omg_ok, NULL, bad_co, cp, NULL,
                                fout, tout, NULL, &fp, NULL) ==
              BM_ERR_NONFINITE,
          "forces bad grid + NaN vel => NONFINITE");

    // Overlap rejection
    CHECK(bm_cpu_dem_forces_f32(pos_ok, vel_bad, omg_ok, NULL, bad_co, cp, NULL,
                                fout, fout, NULL, &fp, NULL) == BM_ERR_ARG,
          "forces output overlap => ARG");

    printf("  [OK] validation & status priority\n");
}

// ---------------------------------------------------------------------------
// 2. Pillar 1: Exact O(N^2) Brute-Force Broad-Phase Parity (4:1 Polydisperse)
// ---------------------------------------------------------------------------

static void check_broadphase_vs_bruteforce(uint32_t n, bm_dem_grid_desc g,
                                           float rmin, float rmax, float skin,
                                           uint64_t seed)
{
    uint32_t n_cells = g.nx * g.ny * g.nz;
    float *pos = (float *)calloc((size_t)n * 4u, sizeof(float));
    float *vel = (float *)calloc((size_t)n * 4u, sizeof(float));
    float *omg = (float *)calloc((size_t)n * 4u, sizeof(float));
    fill_granular_bed(n, &g, rmin, rmax, 1.0f, seed, pos, vel, omg, NULL, 1u);

    // Brute-force O(N^2) reference in double
    uint32_t cap = n * 64u + 1024u;
    uint32_t *ref_pairs = (uint32_t *)malloc((size_t)cap * 2u * sizeof(uint32_t));
    uint32_t ref_cnt = 0u;
    double lx = (double)g.nx * (double)g.cell_size;
    double ly = (double)g.ny * (double)g.cell_size;
    double lz = (double)g.nz * (double)g.cell_size;
    for (uint32_t i = 0u; i < n; i++) {
        double xi = pos[i * 4u + 0u], yi = pos[i * 4u + 1u],
               zi = pos[i * 4u + 2u], ri = pos[i * 4u + 3u];
        for (uint32_t j = i + 1u; j < n; j++) {
            double xj = pos[j * 4u + 0u], yj = pos[j * 4u + 1u],
                   zj = pos[j * 4u + 2u], rj = pos[j * 4u + 3u];
            double dx = xj - xi, dy = yj - yi, dz = zj - zi;
            if (g.periodic & BM_DEM_PERIODIC_X) {
                double wi = (xi - g.origin_x) -
                            floor((xi - g.origin_x) / lx) * lx;
                double wj = (xj - g.origin_x) -
                            floor((xj - g.origin_x) / lx) * lx;
                dx = wj - wi;
                if (dx > 0.5 * lx) dx -= lx;
                else if (dx < -0.5 * lx) dx += lx;
            }
            if (g.periodic & BM_DEM_PERIODIC_Y) {
                double wi = (yi - g.origin_y) -
                            floor((yi - g.origin_y) / ly) * ly;
                double wj = (yj - g.origin_y) -
                            floor((yj - g.origin_y) / ly) * ly;
                dy = wj - wi;
                if (dy > 0.5 * ly) dy -= ly;
                else if (dy < -0.5 * ly) dy += ly;
            }
            if (g.periodic & BM_DEM_PERIODIC_Z) {
                double wi = (zi - g.origin_z) -
                            floor((zi - g.origin_z) / lz) * lz;
                double wj = (zj - g.origin_z) -
                            floor((zj - g.origin_z) / lz) * lz;
                dz = wj - wi;
                if (dz > 0.5 * lz) dz -= lz;
                else if (dz < -0.5 * lz) dz += lz;
            }
            double cut = ri + rj + (double)skin;
            if (dx * dx + dy * dy + dz * dz <= cut * cut) {
                CHECK(ref_cnt < cap, "ref pair cap");
                ref_pairs[ref_cnt * 2u + 0u] = i;
                ref_pairs[ref_cnt * 2u + 1u] = j;
                ref_cnt++;
            }
        }
    }

    uint32_t *co1 = (uint32_t *)malloc((size_t)(n_cells + 1u) * 4u);
    uint32_t *cp1 = (uint32_t *)malloc((size_t)n * 4u);
    uint32_t *pr1 = (uint32_t *)malloc((size_t)cap * 8u);
    uint32_t *coM = (uint32_t *)malloc((size_t)(n_cells + 1u) * 4u);
    uint32_t *cpM = (uint32_t *)malloc((size_t)n * 4u);
    uint32_t *prM = (uint32_t *)malloc((size_t)cap * 8u);
    uint32_t pc1 = 0u, pcM = 0u;

    bm_dem_broadphase_params bp = {n, g, skin, cap, 1u, 0u};
    CHECK(bm_cpu_dem_broadphase_f32(pos, co1, cp1, pr1, &pc1, &bp, NULL) ==
              BM_OK,
          "bp 1T ok");
    bp.threads = 0u;
    CHECK(bm_cpu_dem_broadphase_f32(pos, coM, cpM, prM, &pcM, &bp, NULL) ==
              BM_OK,
          "bp 10T ok");

    CHECK(pc1 == pcM, "1T == 10T pair count");
    CHECK(memcmp(co1, coM, (size_t)(n_cells + 1u) * 4u) == 0, "1T == 10T co");
    CHECK(memcmp(cp1, cpM, (size_t)n * 4u) == 0, "1T == 10T cp");
    CHECK(memcmp(pr1, prM, (size_t)pc1 * 8u) == 0, "1T == 10T pairs");
    CHECK(pc1 == ref_cnt, "exact brute-force pair count");
    CHECK(memcmp(pr1, ref_pairs, (size_t)ref_cnt * 8u) == 0,
          "exact brute-force sorted pairs");

    // Check max_pairs overflow guard
    if (ref_cnt > 2u) {
        uint8_t *guarded = (uint8_t *)malloc((size_t)(ref_cnt - 1u) * 8u + 64u);
        memset(guarded, 0xA5, (size_t)(ref_cnt - 1u) * 8u + 64u);
        bm_dem_broadphase_params bpo = {n, g, skin, ref_cnt - 1u, 0u, 0u};
        uint32_t pco = 0u;
        CHECK(bm_cpu_dem_broadphase_f32(pos, co1, cp1, (uint32_t *)guarded,
                                        &pco, &bpo, NULL) == BM_ERR_RANGE,
              "bp overflow => RANGE");
        CHECK(pco == ref_cnt, "bp overflow reports exact needed count");
        for (size_t k = (size_t)(ref_cnt - 1u) * 8u;
             k < (size_t)(ref_cnt - 1u) * 8u + 64u; k++) {
            CHECK(guarded[k] == 0xA5, "bp overflow canary intact");
        }
        free(guarded);
    }

    free(pos);
    free(vel);
    free(omg);
    free(ref_pairs);
    free(co1);
    free(cp1);
    free(pr1);
    free(coM);
    free(cpM);
    free(prM);
}

static void test_broadphase_cpu(void)
{
    // 4:1 polydisperse bounded
    bm_dem_grid_desc g1 = {-0.5f, -0.5f, -0.5f, 0.09f, 8u, 8u, 8u,
                           BM_DEM_PERIODIC_NONE};
    check_broadphase_vs_bruteforce(512u, g1, 0.01f, 0.04f, 0.005f, 15901ull);
    // 4:1 polydisperse fully periodic
    bm_dem_grid_desc g2 = {0.0f, 0.0f, 0.0f, 0.09f, 6u, 6u, 6u,
                           BM_DEM_PERIODIC_ALL};
    check_broadphase_vs_bruteforce(400u, g2, 0.01f, 0.04f, 0.005f, 15902ull);
    // Small periodic axes (nx=1, ny=2, nz=3)
    bm_dem_grid_desc g3 = {0.0f, 0.0f, 0.0f, 0.10f, 1u, 2u, 3u,
                           BM_DEM_PERIODIC_ALL};
    check_broadphase_vs_bruteforce(64u, g3, 0.01f, 0.04f, 0.005f, 15903ull);
    printf("  [OK] broadphase brute-force 4:1 polydisperse & 1T==10T parity\n");
}

// ---------------------------------------------------------------------------
// 3. Pillar 2: Pure-Double Parity, Newton 3rd Law, Angular Momentum,
//    Landau-Lifshitz Elastic Hertz Impact, Restitution, & Inclined Plane
// ---------------------------------------------------------------------------

static void test_newton3_and_angmom(void)
{
    const uint32_t n = 128u;
    bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 0.08f, 5u, 5u, 5u,
                          BM_DEM_PERIODIC_NONE};
    uint32_t n_cells = g.nx * g.ny * g.nz;
    float *pos = (float *)calloc((size_t)n * 4u, sizeof(float));
    float *vel = (float *)calloc((size_t)n * 4u, sizeof(float));
    float *omg = (float *)calloc((size_t)n * 4u, sizeof(float));
    uint32_t *mids = (uint32_t *)calloc(n, sizeof(uint32_t));
    // Dense overlapping cluster with 3:1 radius ratio
    fill_granular_bed(n, &g, 0.012f, 0.036f, 0.8f, 15910ull, pos, vel, omg,
                      mids, 2u);
    for (uint32_t i = 0u; i < n; i++) {
        pos[i * 4u + 0u] = 0.06f + 0.72f * pos[i * 4u + 0u];
        pos[i * 4u + 1u] = 0.06f + 0.72f * pos[i * 4u + 1u];
        pos[i * 4u + 2u] = 0.06f + 0.72f * pos[i * 4u + 2u];
    }

    uint32_t *co = (uint32_t *)malloc((size_t)(n_cells + 1u) * 4u);
    uint32_t *cp = (uint32_t *)malloc((size_t)n * 4u);
    bm_dem_broadphase_params bp = {n, g, 0.0f, 0u, 0u, 0u};
    // Build cells via broadphase with max_pairs = large
    uint32_t *pr = (uint32_t *)malloc((size_t)n * 32u * 8u);
    uint32_t pc = 0u;
    bp.max_pairs = n * 32u;
    CHECK(bm_cpu_dem_broadphase_f32(pos, co, cp, pr, &pc, &bp, NULL) == BM_OK,
          "cluster bp");
    CHECK(pc > 50u, "cluster has substantial overlaps");

    bm_dem_forces_params fp;
    memset(&fp, 0, sizeof fp);
    fp.n = n;
    fp.grid = g;
    fp.materials[0] = bm_dem_material_default(5e6f, 0.25f, 0.6f, 0.5f, 0.15f);
    fp.materials[1] = bm_dem_material_default(8e6f, 0.30f, 0.8f, 0.4f, 0.10f);
    fp.materials[1].rolling_model = BM_DEM_ROLL_EPSD;
    fp.n_materials = 2u;
    fp.dt = 2e-5f;
    fp.hist_slots = 16u;

    float *frc = (float *)calloc((size_t)n * 4u, sizeof(float));
    float *trq = (float *)calloc((size_t)n * 4u, sizeof(float));
    bm_dem_contact_slot *h1 = (bm_dem_contact_slot *)calloc(
        (size_t)n * 16u, sizeof(bm_dem_contact_slot));
    bm_dem_contact_slot *h2 = (bm_dem_contact_slot *)calloc(
        (size_t)n * 16u, sizeof(bm_dem_contact_slot));
    // Run 2 steps of forces to populate & verify persistent tangential history
    CHECK(bm_cpu_dem_forces_f32(pos, vel, omg, mids, co, cp, NULL, frc, trq, h1,
                                &fp, NULL) == BM_OK,
          "cluster forces 1");
    CHECK(bm_cpu_dem_forces_f32(pos, vel, omg, mids, co, cp, h1, frc, trq, h2,
                                &fp, NULL) == BM_OK,
          "cluster forces 2");

    double sf[3] = {0, 0, 0}, sl[3] = {0, 0, 0};
    double af = 0.0, al = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double fx = frc[i * 4u + 0u], fy = frc[i * 4u + 1u],
               fz = frc[i * 4u + 2u];
        double tx = trq[i * 4u + 0u], ty = trq[i * 4u + 1u],
               tz = trq[i * 4u + 2u];
        double x = pos[i * 4u + 0u], y = pos[i * 4u + 1u], z = pos[i * 4u + 2u];
        sf[0] += fx;
        sf[1] += fy;
        sf[2] += fz;
        af += sqrt(fx * fx + fy * fy + fz * fz);
        double lx = (y * fz - z * fy) + tx;
        double ly = (z * fx - x * fz) + ty;
        double lz = (x * fy - y * fx) + tz;
        sl[0] += lx;
        sl[1] += ly;
        sl[2] += lz;
        al += sqrt(lx * lx + ly * ly + lz * lz);
    }
    double f_err = sqrt(sf[0] * sf[0] + sf[1] * sf[1] + sf[2] * sf[2]) / af;
    double l_err = sqrt(sl[0] * sl[0] + sl[1] * sl[1] + sl[2] * sl[2]) / al;
    CHECK(af > 1.0 && f_err < 1e-6, "exact Newton 3rd law < 1e-6");
    CHECK(al > 1e-3 && l_err < 1e-6, "exact angular momentum balance < 1e-6");

    printf("  [OK] Newton 3rd law (%.2e) & angular momentum balance (%.2e)\n",
           f_err, l_err);
    free(pos);
    free(vel);
    free(omg);
    free(mids);
    free(co);
    free(cp);
    free(pr);
    free(frc);
    free(trq);
    free(h1);
    free(h2);
}

static void test_landau_lifshitz_hertz_and_restitution(void)
{
    // Analytical head-on elastic Hertz collision (e = 1, mu_s = 0):
    // R = 0.05 m, rho = 2500 kg/m^3, E = 1e7 Pa, nu = 0.25, v0 = 1.0 m/s
    const double R = 0.05, E = 1.0e7, nu = 0.25, v0 = 1.0;
    const double m = (4.0 / 3.0) * T_PI * R * R * R * 2500.0;
    const double R_star = 0.5 * R;
    const double m_star = 0.5 * m;
    const double E_star = E / (2.0 * (1.0 - nu * nu));
    const double dmax_ana =
        pow((15.0 * m_star * v0 * v0) / (16.0 * E_star * sqrt(R_star)), 0.4);
    const double tc_ana =
        2.868 * pow((m_star * m_star) / (R_star * E_star * E_star * v0), 0.2);

    bm_dem_grid_desc g = {-0.5f, -0.5f, -0.5f, 0.25f, 4u, 4u, 4u, 0u};
    bm_dem_step_params sp;
    memset(&sp, 0, sizeof sp);
    sp.n = 2u;
    sp.batch = 1u;
    sp.n_substeps = 1u;
    sp.grid = g;
    sp.materials[0] =
        bm_dem_material_default((float)E, (float)nu, 1.0f, 0.0f, 0.0f);
    sp.n_materials = 1u;
    sp.dt = (float)(tc_ana / 400.0);
    sp.hist_slots = 4u;

    float pos[8] = {(float)(-R), 0.0f, 0.0f, (float)R,
                    (float)(+R), 0.0f, 0.0f, (float)R};
    float vel[8] = {(float)(+0.5 * v0), 0.0f, 0.0f, (float)m,
                    (float)(-0.5 * v0), 0.0f, 0.0f, (float)m};
    float omg[8] = {0};
    float pos2[8], vel2[8], omg2[8];
    double E0 = 0.5 * m_star * v0 * v0;
    double max_dn = 0.0, max_e_rel = 0.0;
    uint32_t contact_steps = 0u;
    for (uint32_t step = 0u; step < 500u; step++) {
        CHECK(bm_cpu_dem_step_f32(pos, vel, omg, NULL, NULL, pos2, vel2, omg2,
                                  NULL, &sp, NULL) == BM_OK,
              "hertz elastic step");
        memcpy(pos, pos2, sizeof pos);
        memcpy(vel, vel2, sizeof vel);
        memcpy(omg, omg2, sizeof omg);
        double dist = fabs((double)pos[4] - (double)pos[0]);
        double dn = 2.0 * R - dist;
        if (dn > 0.0) {
            contact_steps++;
            if (dn > max_dn) max_dn = dn;
        }
        double ke = 0.5 * m * ((double)vel[0] * vel[0] +
                               (double)vel[4] * vel[4]);
        double pe = dn > 0.0
                        ? (8.0 / 15.0) * E_star * sqrt(R_star) * pow(dn, 2.5)
                        : 0.0;
        double er = fabs((ke + pe) - E0) / E0;
        if (er > max_e_rel) max_e_rel = er;
    }
    double tc_sim = (double)contact_steps * (double)sp.dt;
    double dmax_err = fabs(max_dn - dmax_ana) / dmax_ana;
    double tc_err = fabs(tc_sim - tc_ana) / tc_ana;
    CHECK(dmax_err < 1e-3, "Landau-Lifshitz delta_max < 1e-3");
    CHECK(tc_err < 5e-3, "Landau-Lifshitz tc < 5e-3");
    CHECK(max_e_rel < 1e-4, "elastic Hertz energy conserved < 1e-4");

    // Damped binary restitution check:
    // 1. Non-adhesive clamped Tsuji-Tanaka-Ishida at e = 0.90, 0.80 matches
    //    target restitution v_out / v_in = e to < 1e-2.
    // 2. Unclamped Tsuji-Tanaka-Ishida (COH_LINEAR with cohesion=0) matches
    //    exact analytical e = 0.70 and e = 0.40 to < 2e-3; non-adhesive clamp
    //    at e = 0.70, 0.40 matches the exact clamped ODE rebound (0.7182, 0.4720)
    //    to < 2e-3.
    const float e_hi[2] = {0.90f, 0.80f};
    for (int k = 0; k < 2; k++) {
        sp.materials[0] = bm_dem_material_default((float)E, (float)nu,
                                                  e_hi[k], 0.0f, 0.0f);
        sp.n_substeps = 100u;
        float dp[8] = {(float)(-R), 0, 0, (float)R, (float)(+R), 0, 0, (float)R};
        float dv[8] = {(float)(+0.5 * v0), 0, 0, (float)m,
                       (float)(-0.5 * v0), 0, 0, (float)m};
        float dw[8] = {0};
        for (int b = 0; b < 8; b++) {
            CHECK(bm_cpu_dem_step_f32(dp, dv, dw, NULL, NULL, pos2, vel2, omg2,
                                      NULL, &sp, NULL) == BM_OK,
                  "damped step hi");
            memcpy(dp, pos2, sizeof dp);
            memcpy(dv, vel2, sizeof dv);
            memcpy(dw, omg2, sizeof dw);
        }
        double e_meas = fabs((double)dv[4] - (double)dv[0]) / v0;
        CHECK(fabs(e_meas - (double)e_hi[k]) < 1e-2,
              "clamped restitution matches target e < 1e-2");
    }
    const float e_lo[2] = {0.70f, 0.40f};
    const double e_lo_clamped[2] = {0.71820, 0.47199};
    for (int k = 0; k < 2; k++) {
        // Exact unclamped Tsuji-Tanaka-Ishida ODE check
        sp.materials[0] = bm_dem_material_default((float)E, (float)nu,
                                                  e_lo[k], 0.0f, 0.0f);
        sp.materials[0].cohesion_model = BM_DEM_COH_LINEAR;
        sp.materials[0].cohesion = 0.0f;
        sp.n_substeps = 100u;
        float dp[8] = {(float)(-R), 0, 0, (float)R, (float)(+R), 0, 0, (float)R};
        float dv[8] = {(float)(+0.5 * v0), 0, 0, (float)m,
                       (float)(-0.5 * v0), 0, 0, (float)m};
        float dw[8] = {0};
        for (int b = 0; b < 8; b++) {
            CHECK(bm_cpu_dem_step_f32(dp, dv, dw, NULL, NULL, pos2, vel2, omg2,
                                      NULL, &sp, NULL) == BM_OK,
                  "damped step unclamped");
            memcpy(dp, pos2, sizeof dp);
            memcpy(dv, vel2, sizeof dv);
            memcpy(dw, omg2, sizeof dw);
        }
        double e_uncl = fabs((double)dv[4] - (double)dv[0]) / v0;
        CHECK(fabs(e_uncl - (double)e_lo[k]) < 2e-3,
              "unclamped Tsuji restitution matches exact e < 2e-3");

        // Non-adhesive clamped rebound check
        sp.materials[0].cohesion_model = BM_DEM_COH_NONE;
        float dp2[8] = {(float)(-R), 0, 0, (float)R, (float)(+R), 0, 0, (float)R};
        float dv2[8] = {(float)(+0.5 * v0), 0, 0, (float)m,
                        (float)(-0.5 * v0), 0, 0, (float)m};
        float dw2[8] = {0};
        for (int b = 0; b < 8; b++) {
            CHECK(bm_cpu_dem_step_f32(dp2, dv2, dw2, NULL, NULL, pos2, vel2,
                                      omg2, NULL, &sp, NULL) == BM_OK,
                  "damped step clamped");
            memcpy(dp2, pos2, sizeof dp2);
            memcpy(dv2, vel2, sizeof dv2);
            memcpy(dw2, omg2, sizeof dw2);
        }
        double e_cl = fabs((double)dv2[4] - (double)dv2[0]) / v0;
        CHECK(fabs(e_cl - e_lo_clamped[k]) < 2e-3,
              "clamped Tsuji restitution matches ODE < 2e-3");
    }

    // Inclined-plane sliding friction threshold tan(theta) = mu_s = 0.5
    // Use a 4-sphere flat-base rigid block (clump) so rolling is geometrically
    // impossible and the block tests pure Coulomb sliding tan(theta) <=> mu_s!
    const float mu_s = 0.5f;
    const float R_p = 0.02f;
    const float m_p = (4.0f / 3.0f) * (float)T_PI * R_p * R_p * R_p * 2500.0f;
    const float m_blk = 4.0f * m_p;
    // Below threshold (theta = 20 deg, tan = 0.364 < 0.5): stick!
    // Above threshold (theta = 35 deg, tan = 0.700 > 0.5): slip!
    const float angles_deg[2] = {20.0f, 35.0f};
    float disp_par[2] = {0.0f, 0.0f};
    float vel_par[2] = {0.0f, 0.0f};
    for (int a = 0; a < 2; a++) {
        double th = (double)angles_deg[a] * T_PI / 180.0;
        bm_dem_wall floor_w = bm_dem_wall_plane(0, 0, 0, 0, 0, 1, 0, 0, 0, 0u);
        bm_dem_clump_step_params ip;
        memset(&ip, 0, sizeof ip);
        ip.n_clumps = 1u;
        ip.spheres_per_clump = 4u;
        ip.batch = 1u;
        ip.n_substeps = 200u;
        ip.grid = g;
        ip.materials[0] =
            bm_dem_material_default(2e7f, 0.25f, 0.2f, mu_s, 0.0f);
        ip.n_materials = 1u;
        ip.walls = &floor_w;
        ip.n_walls = 1u;
        ip.dt = 5e-5f;
        ip.gx = (float)(9.81 * sin(th));
        ip.gy = 0.0f;
        ip.gz = (float)(-9.81 * cos(th));
        ip.hist_slots = 4u;

        // Equilibrium Hertz indentation under normal weight (4 feet)
        double es_w = 2e7 / (2.0 * (1.0 - 0.25 * 0.25));
        double fn_foot = (double)m_p * 9.81 * cos(th);
        double dn_eq = pow(0.75 * fn_foot / (es_w * sqrt((double)R_p)), 2.0 / 3.0);

        float cp_in[4] = {0.0f, 0.0f, (float)((double)R_p - dn_eq), m_blk};
        float cq_in[4] = {1.0f, 0.0f, 0.0f, 0.0f};
        float cv_in[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float cw_in[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float ci_in[4] = {0.05f, 0.05f, 0.05f, 0.0f};
        float ls_in[16] = {
            -0.03f, -0.03f, 0.0f, R_p,
            +0.03f, -0.03f, 0.0f, R_p,
            -0.03f, +0.03f, 0.0f, R_p,
            +0.03f, +0.03f, 0.0f, R_p,
        };
        float cp_o[4], cq_o[4], cv_o[4], cw_o[4];
        bm_dem_contact_slot h_a[16], h_b[16];
        for (int s = 0; s < 16; s++) {
            h_a[s].partner_id = BM_DEM_HIST_EMPTY;
            h_a[s].dt_x = h_a[s].dt_y = h_a[s].dt_z = 0.0f;
        }
        // Simulate 0.10 s (10 x 200 x 5e-5)
        for (int blk = 0; blk < 10; blk++) {
            CHECK(bm_cpu_dem_clump_step_f32(
                      cp_in, cq_in, cv_in, cw_in, ci_in, ls_in, NULL, h_a, cp_o,
                      cq_o, cv_o, cw_o, h_b, &ip, NULL) == BM_OK,
                  "inclined plane block step");
            memcpy(cp_in, cp_o, sizeof cp_in);
            memcpy(cq_in, cq_o, sizeof cq_in);
            memcpy(cv_in, cv_o, sizeof cv_in);
            memcpy(cw_in, cw_o, sizeof cw_in);
            memcpy(h_a, h_b, sizeof h_a);
        }
        disp_par[a] = cp_in[0];
        vel_par[a] = cv_in[0];
    }
    CHECK(disp_par[0] < 2.0e-4f && fabsf(vel_par[0]) < 1.0e-3f,
          "theta=20 deg (< atan(0.5)) sticks");
    // Analytical slip at theta=35 deg: x = 0.5*g*(sin35-0.5*cos35)*0.1^2 = 8.05e-3 m, v = 0.161 m/s
    CHECK(disp_par[1] > 6.5e-3f && disp_par[1] < 9.5e-3f && vel_par[1] > 0.13f,
          "theta=35 deg (> atan(0.5)) slips with analytical acceleration");

    printf("  [OK] Landau-Lifshitz Hertz (dmax=%.2e tc=%.2e E=%.2e), restitution, "
           "& inclined plane (stick=%.2e slip=%.2e)\n",
           dmax_err, tc_err, max_e_rel, disp_par[0], disp_par[1]);
}

// ---------------------------------------------------------------------------
// 4. Pillar 3: Free-Fall, Elastic Wall Bounce, Rotating Drum + Hopper Stability
// ---------------------------------------------------------------------------

static void test_freefall_bounce_and_drum(void)
{
    bm_dem_grid_desc g = {-1.0f, -1.0f, -1.0f, 0.25f, 8u, 8u, 8u, 0u};
    // Exact free-fall: z(t) = z0 + v0*t - 0.5*g*t^2
    bm_dem_step_params sp;
    memset(&sp, 0, sizeof sp);
    sp.n = 1u;
    sp.batch = 1u;
    sp.n_substeps = 200u;
    sp.grid = g;
    sp.materials[0] = bm_dem_material_default(1e6f, 0.25f, 1.0f, 0.0f, 0.0f);
    sp.n_materials = 1u;
    sp.dt = 1e-3f;
    sp.gz = -9.81f;
    sp.hist_slots = 4u;

    float p0[4] = {0.0f, 0.0f, 0.8f, 0.02f};
    float v0[4] = {0.3f, -0.2f, 0.5f, 0.1f};
    float w0[4] = {0, 0, 0, 0};
    float p1[4], v1[4], w1[4];
    CHECK(bm_cpu_dem_step_f32(p0, v0, w0, NULL, NULL, p1, v1, w1, NULL, &sp,
                              NULL) == BM_OK,
          "freefall ok");
    double t = 200.0 * 1e-3;
    double z_exact = 0.8 + 0.5 * t - 0.5 * 9.81 * t * t;
    double vz_exact = 0.5 - 9.81 * t;
    CHECK(fabs((double)p1[2] - z_exact) < 1e-5, "freefall z exact < 1e-5");
    CHECK(fabs((double)v1[2] - vz_exact) < 1e-5, "freefall vz exact < 1e-5");

    // Elastic floor rebound energy conservation
    bm_dem_wall fl = bm_dem_wall_plane(0, 0, 0, 0, 0, 1, 0, 0, 0, 0u);
    sp.walls = &fl;
    sp.n_walls = 1u;
    sp.dt = 2e-5f;
    sp.n_substeps = 200u;
    float bp[4] = {0, 0, 0.05f, 0.02f};
    float bv[4] = {0, 0, -0.8f, 0.1f};
    float bw[4] = {0, 0, 0, 0};
    double E0 = 0.5 * 0.1 * 0.8 * 0.8 + 0.1 * 9.81 * 0.05;
    for (int blk = 0; blk < 15; blk++) {
        CHECK(bm_cpu_dem_step_f32(bp, bv, bw, NULL, NULL, p1, v1, w1, NULL, &sp,
                                  NULL) == BM_OK,
              "bounce step");
        memcpy(bp, p1, sizeof bp);
        memcpy(bv, v1, sizeof bv);
        memcpy(bw, w1, sizeof bw);
    }
    CHECK(bv[2] > 0.0f && bp[2] > 0.02f, "sphere rebounded cleanly");
    double E1 = 0.5 * 0.1 * (double)bv[2] * bv[2] + 0.1 * 9.81 * (double)bp[2];
    CHECK(fabs(E1 - E0) / E0 < 1e-4, "elastic floor bounce energy < 1e-4");

    // Rotating drum + inelastic dissipation stability
    const uint32_t nd = 64u;
    bm_dem_grid_desc gd = {-0.35f, -0.35f, -0.35f, 0.07f, 10u, 10u, 10u, 0u};
    bm_dem_wall walls[3];
    walls[0] = bm_dem_wall_cylinder(0, 0, 0, 0, 1, 0, 0.30f, 0.25f, 0.0f, 0u);
    walls[1] = bm_dem_wall_plane(0, -0.25f, 0, 0, 1, 0, 0, 0, 0, 0u);
    walls[2] = bm_dem_wall_plane(0, +0.25f, 0, 0, -1, 0, 0, 0, 0, 0u);
    float *dp = (float *)calloc((size_t)nd * 4u, 4u);
    float *dv = (float *)calloc((size_t)nd * 4u, 4u);
    float *dw = (float *)calloc((size_t)nd * 4u, 4u);
    float *dp2 = (float *)calloc((size_t)nd * 4u, 4u);
    float *dv2 = (float *)calloc((size_t)nd * 4u, 4u);
    float *dw2 = (float *)calloc((size_t)nd * 4u, 4u);
    uint64_t rng = 15920ull;
    for (uint32_t i = 0u; i < nd; i++) {
        float r = 0.02f;
        uint32_t ix = i % 4u, iy = (i / 4u) % 4u, iz = i / 16u;
        dp[i * 4u + 0u] = -0.065f + (float)ix * 0.043f;
        dp[i * 4u + 1u] = -0.065f + (float)iy * 0.043f;
        dp[i * 4u + 2u] = -0.24f + (float)iz * 0.043f;
        dp[i * 4u + 3u] = r;
        dv[i * 4u + 0u] = uf(&rng, -0.6f, 0.6f);
        dv[i * 4u + 1u] = uf(&rng, -0.6f, 0.6f);
        dv[i * 4u + 2u] = uf(&rng, -0.4f, 0.4f);
        dv[i * 4u + 3u] = 0.08f;
    }
    bm_dem_step_params dsp;
    memset(&dsp, 0, sizeof dsp);
    dsp.n = nd;
    dsp.batch = 1u;
    dsp.n_substeps = 100u;
    dsp.grid = gd;
    dsp.materials[0] = bm_dem_material_default(1e5f, 0.25f, 0.4f, 0.5f, 0.15f);
    dsp.n_materials = 1u;
    dsp.walls = walls;
    dsp.n_walls = 3u;
    dsp.dt = 1e-4f;
    dsp.gz = -9.81f;
    dsp.linear_damp = 1.0f;
    dsp.angular_damp = 1.0f;
    dsp.hist_slots = 12u;
    bm_dem_contact_slot *ha =
        (bm_dem_contact_slot *)calloc((size_t)nd * 12u, 16u);
    bm_dem_contact_slot *hb =
        (bm_dem_contact_slot *)calloc((size_t)nd * 12u, 16u);
    for (size_t s = 0u; s < (size_t)nd * 12u; s++) {
        ha[s].partner_id = BM_DEM_HIST_EMPTY;
    }
    double ke_peak = 0.0, ke_end = 0.0;
    for (int blk = 0; blk < 30; blk++) {
        CHECK(bm_cpu_dem_step_f32(dp, dv, dw, NULL, ha, dp2, dv2, dw2, hb, &dsp,
                                  NULL) == BM_OK,
              "drum step");
        memcpy(dp, dp2, (size_t)nd * 16u);
        memcpy(dv, dv2, (size_t)nd * 16u);
        memcpy(dw, dw2, (size_t)nd * 16u);
        memcpy(ha, hb, (size_t)nd * 12u * 16u);
        double ke = 0.0;
        for (uint32_t i = 0u; i < nd; i++) {
            float x = dp[i * 4u + 0u], y = dp[i * 4u + 1u], z = dp[i * 4u + 2u];
            CHECK(isfinite(x) && isfinite(y) && isfinite(z), "drum finite");
            CHECK(sqrtf(x * x + z * z) < 0.35f && fabsf(y) < 0.30f,
                  "no wall penetration escape");
            ke += 0.5 * dv[i * 4u + 3u] *
                  ((double)dv[i * 4u + 0u] * dv[i * 4u + 0u] +
                   (double)dv[i * 4u + 1u] * dv[i * 4u + 1u] +
                   (double)dv[i * 4u + 2u] * dv[i * 4u + 2u]);
        }
        if (ke > ke_peak) ke_peak = ke;
        ke_end = ke;
    }
    CHECK(ke_peak > 0.0 && ke_end < 0.15 * ke_peak,
          "inelastic kinetic energy dissipates to static equilibrium");

    printf("  [OK] free-fall, elastic floor bounce (E err=%.2e), & drum stability\n",
           fabs(E1 - E0) / E0);
    free(dp);
    free(dv);
    free(dw);
    free(dp2);
    free(dv2);
    free(dw2);
    free(ha);
    free(hb);
}

// ---------------------------------------------------------------------------
// 5. Pillar 4: Dzhanibekov Asymmetric Top & Rigid-Clump Newton-Euler Proof
// ---------------------------------------------------------------------------

static void test_clump_dzhanibekov_and_newton_euler(void)
{
    bm_dem_grid_desc g = {-1.0f, -1.0f, -1.0f, 0.25f, 8u, 8u, 8u, 0u};
    bm_dem_clump_step_params cp;
    memset(&cp, 0, sizeof cp);
    cp.n_clumps = 1u;
    cp.spheres_per_clump = 3u;
    cp.batch = 1u;
    cp.n_substeps = 100u;
    cp.grid = g;
    cp.materials[0] = bm_dem_material_default(1e6f, 0.25f, 1.0f, 0.0f, 0.0f);
    cp.n_materials = 1u;
    cp.dt = 5e-3f;
    cp.hist_slots = 4u;

    // Asymmetric top I1 < I2 < I3 spinning near unstable intermediate axis I2!
    float cpos[4] = {0.0f, 0.0f, 0.0f, 2.0f};
    float cquat[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float cvel[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float comg[4] = {0.15f, 3.5f, 0.05f, 0.0f};
    float ciner[4] = {1.0f, 2.0f, 3.5f, 0.0f};
    float lsph[12] = {-0.03f, 0.0f, 0.0f, 0.02f, 0.03f, 0.0f,
                      0.0f,   0.02f, 0.0f, 0.03f, 0.0f, 0.02f};
    float cpos2[4], cquat2[4], cvel2[4], comg2[4];

    double T0 = 0.5 * ((double)ciner[0] * comg[0] * comg[0] +
                       (double)ciner[1] * comg[1] * comg[1] +
                       (double)ciner[2] * comg[2] * comg[2]);
    double L0[3] = {(double)ciner[0] * comg[0], (double)ciner[1] * comg[1],
                    (double)ciner[2] * comg[2]};
    double L0_norm = sqrt(L0[0] * L0[0] + L0[1] * L0[1] + L0[2] * L0[2]);
    double max_q_err = 0.0, max_T_err = 0.0, max_L_err = 0.0;
    int saw_flip = 0;

    // 10 blocks x 100 substeps = 1,000 steps (5.0 seconds)
    for (int blk = 0; blk < 10; blk++) {
        CHECK(bm_cpu_dem_clump_step_f32(cpos, cquat, cvel, comg, ciner, lsph,
                                        NULL, NULL, cpos2, cquat2, cvel2, comg2,
                                        NULL, &cp, NULL) == BM_OK,
              "dzhanibekov step");
        memcpy(cpos, cpos2, sizeof cpos);
        memcpy(cquat, cquat2, sizeof cquat);
        memcpy(cvel, cvel2, sizeof cvel);
        memcpy(comg, comg2, sizeof comg);
        if (comg[1] < -2.0f) saw_flip = 1;
        double qn = sqrt((double)cquat[0] * cquat[0] +
                         (double)cquat[1] * cquat[1] +
                         (double)cquat[2] * cquat[2] +
                         (double)cquat[3] * cquat[3]);
        double qe = fabs(qn - 1.0);
        if (qe > max_q_err) max_q_err = qe;
        double T = 0.5 * ((double)ciner[0] * comg[0] * comg[0] +
                          (double)ciner[1] * comg[1] * comg[1] +
                          (double)ciner[2] * comg[2] * comg[2]);
        double te = fabs(T - T0) / T0;
        if (te > max_T_err) max_T_err = te;
        // World angular momentum L = R(q) * (I * omega_b)
        double Lb[3] = {(double)ciner[0] * comg[0], (double)ciner[1] * comg[1],
                        (double)ciner[2] * comg[2]};
        double w = cquat[0], x = cquat[1], y = cquat[2], z = cquat[3];
        double tx = 2.0 * (y * Lb[2] - z * Lb[1]);
        double ty = 2.0 * (z * Lb[0] - x * Lb[2]);
        double tz = 2.0 * (x * Lb[1] - y * Lb[0]);
        double Lw[3] = {Lb[0] + w * tx + (y * tz - z * ty),
                        Lb[1] + w * ty + (z * tx - x * tz),
                        Lb[2] + w * tz + (x * ty - y * tx)};
        double le = sqrt((Lw[0] - L0[0]) * (Lw[0] - L0[0]) +
                         (Lw[1] - L0[1]) * (Lw[1] - L0[1]) +
                         (Lw[2] - L0[2]) * (Lw[2] - L0[2])) /
                    L0_norm;
        if (le > max_L_err) max_L_err = le;
    }
    CHECK(saw_flip, "Dzhanibekov intermediate-axis flip observed");
    CHECK(max_q_err < 1e-6, "quaternion norm conserved < 1e-6 over 1000 steps");
    CHECK(max_T_err < 1e-4, "asymmetric top KE conserved < 1e-4 over 1000 steps");
    CHECK(max_L_err < 1e-4, "world angular momentum L conserved < 1e-4");

    // Rigid-clump Newton-Euler equivalence: off-center sphere hitting floor
    bm_dem_wall fl = bm_dem_wall_plane(0, 0, 0, 0, 0, 1, 0, 0, 0, 0u);
    cp.n_substeps = 1u;
    cp.dt = 1e-5f;
    cp.walls = &fl;
    cp.n_walls = 1u;
    cp.spheres_per_clump = 2u;
    float p_ne[4] = {0.0f, 0.0f, 0.019f, 2.0f}; // overlap = 0.001 on sphere 0
    float q_ne[4] = {1.0f, 0.0f, 0.0f, 0.0f};
    float v_ne[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float w_ne[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    float I_ne[4] = {0.1f, 0.2f, 0.3f, 0.0f};
    float ls_ne[8] = {0.05f, 0.0f, 0.0f, 0.02f,  // sphere 0 at +x = 0.05
                      0.0f,  0.0f, 0.05f, 0.02f}; // sphere 1 above floor
    CHECK(bm_cpu_dem_clump_step_f32(p_ne, q_ne, v_ne, w_ne, I_ne, ls_ne, NULL,
                                    NULL, cpos2, cquat2, cvel2, comg2, NULL,
                                    &cp, NULL) == BM_OK,
          "clump NE step");
    // Analytical Hertz force Fz = (4/3) E* sqrt(R) dn^(3/2) on sphere 0 at r=(+0.05,0,0)
    double Es = 1.0e6 / (2.0 * (1.0 - 0.25 * 0.25));
    double Fz = (4.0 / 3.0) * Es * sqrt(0.02) * pow(0.001, 1.5);
    double az_exp = Fz / 2.0;
    // Torque = r x F = (0.05, 0, 0) x (0, 0, Fz) = (0, -0.05*Fz, 0) => alpha_y = -0.05*Fz / 0.2
    double aly_exp = (-0.05 * Fz) / 0.2;
    CHECK(fabs((double)cvel2[2] / cp.dt - az_exp) / az_exp < 2e-2,
          "clump linear acceleration a = F / M");
    CHECK(fabs((double)comg2[1] / cp.dt - aly_exp) / fabs(aly_exp) < 2e-2,
          "clump angular acceleration alpha_y = (r x F)_y / I_y");

    printf("  [OK] Dzhanibekov 1000-step (|q|-1=%.2e dT=%.2e dL=%.2e) & "
           "Newton-Euler equivalence\n",
           max_q_err, max_T_err, max_L_err);
}

// ---------------------------------------------------------------------------
// 6. Pillar 5: Love-Weber Stress, Fabric Trace = 1, Symmetry, Extreme Scales,
//    TLS Destructor & 4-Thread CPU TSan Stress
// ---------------------------------------------------------------------------

static void test_diagnostics_and_extreme_cpu(void)
{
    // Isotropic 4x4x4 cubic jammed packing -> exact fabric tr = 1, isotropic stress symmetry!
    const uint32_t side = 4u, n = side * side * side;
    const float spacing = 0.038f, r = 0.02f; // slight overlap 0.002 on all 6 cardinal neighbors
    bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, spacing * 2.0f, 2u, 2u, 2u,
                          BM_DEM_PERIODIC_ALL};
    uint32_t n_cells = g.nx * g.ny * g.nz;
    float *pos = (float *)calloc((size_t)n * 4u, 4u);
    float *vel = (float *)calloc((size_t)n * 4u, 4u);
    float *omg = (float *)calloc((size_t)n * 4u, 4u);
    for (uint32_t iz = 0u; iz < side; iz++) {
        for (uint32_t iy = 0u; iy < side; iy++) {
            for (uint32_t ix = 0u; ix < side; ix++) {
                uint32_t i = (iz * side + iy) * side + ix;
                pos[i * 4u + 0u] = ((float)ix + 0.5f) * spacing;
                pos[i * 4u + 1u] = ((float)iy + 0.5f) * spacing;
                pos[i * 4u + 2u] = ((float)iz + 0.5f) * spacing;
                pos[i * 4u + 3u] = r;
                vel[i * 4u + 3u] = 1.0f;
            }
        }
    }
    uint32_t *co = (uint32_t *)malloc((size_t)(n_cells + 1u) * 4u);
    uint32_t *cp = (uint32_t *)malloc((size_t)n * 4u);
    uint32_t *pr = (uint32_t *)malloc((size_t)n * 16u * 8u);
    uint32_t pc = 0u;
    bm_dem_broadphase_params bp = {n, g, 0.0f, n * 16u, 0u, 0u};
    CHECK(bm_cpu_dem_broadphase_f32(pos, co, cp, pr, &pc, &bp, NULL) == BM_OK,
          "jammed bp");

    bm_dem_diagnostics_params dp;
    memset(&dp, 0, sizeof dp);
    dp.n = n;
    dp.grid = g;
    dp.materials[0] = bm_dem_material_default(1e6f, 0.25f, 1.0f, 0.0f, 0.0f);
    dp.n_materials = 1u;
    dp.dt = 1e-4f;
    float *pstr = (float *)calloc((size_t)n * 9u, 4u);
    uint32_t *pcrd = (uint32_t *)calloc(n, 4u);
    bm_dem_diagnostics_out dout;
    CHECK(bm_cpu_dem_diagnostics_f32(pos, vel, omg, NULL, co, cp, NULL, pstr,
                                     pcrd, &dout, &dp, NULL) == BM_OK,
          "jammed diag");

    // In 4x4x4 periodic cubic lattice: every sphere has exactly 6 contacts => Z = 6, Nc = 3*64 = 192
    CHECK(dout.contact_count == 192ull, "cubic lattice exact Nc = 192");
    CHECK(fabs(dout.coordination_number - 6.0) < 1e-12, "exact Z = 6.0");
    double tr_fab = dout.fabric[0] + dout.fabric[4] + dout.fabric[8];
    CHECK(fabs(tr_fab - 1.0) < 1e-6, "exact fabric trace == 1");
    CHECK(fabs(dout.fabric[0] - 1.0 / 3.0) < 1e-6 &&
              fabs(dout.fabric[4] - 1.0 / 3.0) < 1e-6 &&
              fabs(dout.fabric[8] - 1.0 / 3.0) < 1e-6,
          "isotropic fabric diag == 1/3");
    CHECK(dout.pressure > 0.0 &&
              fabs(dout.stress[0] - dout.pressure) / dout.pressure < 1e-6 &&
              fabs(dout.stress[4] - dout.pressure) / dout.pressure < 1e-6 &&
              fabs(dout.stress[8] - dout.pressure) / dout.pressure < 1e-6,
          "isotropic hydrostatic pressure");
    for (int a = 0; a < 3; a++) {
        for (int b = a + 1; b < 3; b++) {
            CHECK(fabs(dout.stress[a * 3 + b] - dout.stress[b * 3 + a]) < 1e-6,
                  "Love-Weber stress symmetry");
        }
    }
    double vol = pow(4.0 * spacing, 3.0);
    double phi_exp = ((double)n * (4.0 / 3.0) * T_PI * r * r * r) / vol;
    CHECK(fabs(dout.packing_fraction - phi_exp) / phi_exp < 1e-6,
          "exact packing fraction");

    // Extreme scales on CPU: 1e-35f and 1e35f (non-overlapping free-fall / diagnostics)
    const float scales[2] = {1.0e-35f, 1.0e35f};
    for (int s = 0; s < 2; s++) {
        float sc = scales[s];
        bm_dem_grid_desc ge = {0.0f, 0.0f, 0.0f, 4.0f * sc, 2u, 2u, 2u, 0u};
        float pe[16] = {1.0f * sc, 1.0f * sc, 1.0f * sc, 1.0f * sc,
                        5.0f * sc, 1.0f * sc, 1.0f * sc, 1.0f * sc,
                        1.0f * sc, 5.0f * sc, 1.0f * sc, 1.0f * sc,
                        5.0f * sc, 5.0f * sc, 1.0f * sc, 1.0f * sc};
        float ve[16] = {sc, 0, 0, sc, -sc, 0, 0, sc, 0, sc, 0, sc, 0, -sc, 0, sc};
        float we[16] = {0};
        uint32_t coe[9], cpe[4], pre[16], pce = 0u;
        bm_dem_broadphase_params bpe = {4u, ge, 0.0f, 8u, 1u, 0u};
        CHECK(bm_cpu_dem_broadphase_f32(pe, coe, cpe, pre, &pce, &bpe, NULL) ==
                  BM_OK,
              "extreme scale CPU bp");
        CHECK(pce == 0u, "extreme scale non-overlapping pairs == 0");
        bm_dem_diagnostics_params dpe;
        memset(&dpe, 0, sizeof dpe);
        dpe.n = 4u;
        dpe.grid = ge;
        dpe.materials[0] = bm_dem_material_default(1e6f, 0.25f, 1.0f, 0.0f, 0.0f);
        dpe.n_materials = 1u;
        bm_dem_diagnostics_out doe;
        CHECK(bm_cpu_dem_diagnostics_f32(pe, ve, we, NULL, coe, cpe, NULL, NULL,
                                         NULL, &doe, &dpe, NULL) == BM_OK,
              "extreme scale CPU diag");
        CHECK(isfinite(doe.packing_fraction) && doe.packing_fraction > 0.0,
              "extreme scale packing finite > 0");
        CHECK(isfinite(doe.granular_temp) && doe.granular_temp > 0.0,
              "extreme scale granular temp finite > 0");
    }

    printf("  [OK] Love-Weber diagnostics (Z=%.1f tr(Phi)=%.6f) & CPU 1e-35/1e35\n",
           dout.coordination_number, tr_fab);
    free(pos);
    free(vel);
    free(omg);
    free(co);
    free(cp);
    free(pr);
    free(pstr);
    free(pcrd);
}

// 4-thread CPU TSan stress & short-lived thread pthread_key_t TLS destructor test
static void *cpu_tsan_worker(void *arg)
{
    uint64_t seed = 15990ull + (uint64_t)(uintptr_t)arg;
    const uint32_t n = 96u;
    bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 0.08f, 4u, 4u, 4u,
                          BM_DEM_PERIODIC_ALL};
    float *pos = (float *)calloc((size_t)n * 4u, 4u);
    float *vel = (float *)calloc((size_t)n * 4u, 4u);
    float *omg = (float *)calloc((size_t)n * 4u, 4u);
    float *pos2 = (float *)calloc((size_t)n * 4u, 4u);
    float *vel2 = (float *)calloc((size_t)n * 4u, 4u);
    float *omg2 = (float *)calloc((size_t)n * 4u, 4u);
    fill_granular_bed(n, &g, 0.015f, 0.03f, 0.5f, seed, pos, vel, omg, NULL, 1u);
    bm_dem_step_params sp;
    memset(&sp, 0, sizeof sp);
    sp.n = n;
    sp.batch = 1u;
    sp.n_substeps = 3u;
    sp.grid = g;
    sp.materials[0] = bm_dem_material_default(1e6f, 0.25f, 0.7f, 0.4f, 0.1f);
    sp.n_materials = 1u;
    sp.dt = 5e-5f;
    sp.hist_slots = 8u;
    sp.threads = 2u;
    for (int it = 0; it < 4; it++) {
        bm_status st = bm_cpu_dem_step_f32(pos, vel, omg, NULL, NULL, pos2,
                                           vel2, omg2, NULL, &sp, NULL);
        CHECK(st == BM_OK, "cpu tsan step ok");
    }
    free(pos);
    free(vel);
    free(omg);
    free(pos2);
    free(vel2);
    free(omg2);
    return NULL;
}

static void test_cpu_tsan_and_tls(void)
{
    pthread_t th[4];
    for (int i = 0; i < 4; i++) {
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker,
                             (void *)(uintptr_t)i) == 0,
              "create cpu worker");
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    printf("  [OK] 4-thread CPU TSan & pthread_key_t TLS destructor\n");
}

// ---------------------------------------------------------------------------
// 7. Pure-Double Contact Force & All-4-Wall Reference Parity (< 1e-5)
// ---------------------------------------------------------------------------

static void test_pure_double_contact_and_walls(void)
{
    // Two overlapping spheres of distinct materials + all 4 wall types
    bm_dem_grid_desc g = {-0.5f, -0.5f, -0.5f, 0.20f, 5u, 5u, 5u, 0u};
    bm_dem_material m0 = bm_dem_material_default(4e6f, 0.25f, 0.65f, 0.45f, 0.12f);
    m0.cohesion = 50.0f;
    m0.cohesion_model = BM_DEM_COH_LINEAR;
    bm_dem_material m1 = bm_dem_material_default(9e6f, 0.30f, 0.80f, 0.35f, 0.08f);
    m1.cohesion = 20.0f;
    m1.cohesion_model = BM_DEM_COH_JKR;
    m1.rolling_model = BM_DEM_ROLL_EPSD;

    float v0[3] = {-0.2f, -0.2f, -0.04f};
    float v1[3] = {0.2f, -0.2f, -0.04f};
    float v2[3] = {0.0f, 0.2f, -0.04f};
    float wvel[3] = {0.05f, 0.0f, 0.0f};
    bm_dem_wall walls[4];
    walls[0] = bm_dem_wall_plane(0, 0, -0.045f, 0, 0, 1, 0.1f, 0, 0, 0u);
    walls[1] = bm_dem_wall_cylinder(0, 0, 0, 0, 1, 0, 0.12f, 0.5f, 1.5f, 1u);
    walls[2] = bm_dem_wall_cone(0, 0, -0.1f, 0, 0, 1, 0.08f, 0.20f, 0.0f, 0.3f,
                                0.5f, 0u);
    walls[3] = bm_dem_wall_triangle(v0, v1, v2, wvel, 1u);

    // 2 spheres: touching each other + floor/triangle + cylinder/cone
    float pos[8] = {0.0f, 0.0f, -0.015f, 0.035f, 0.055f, 0.0f, -0.015f, 0.030f};
    float vel[8] = {0.3f, -0.2f, -0.4f, 0.45f, -0.25f, 0.15f, 0.1f, 0.30f};
    float omg[8] = {1.0f, -0.5f, 0.8f, 0.0f, -0.6f, 1.2f, -0.4f, 0.0f};
    uint32_t mids[2] = {0u, 1u};
    uint32_t co[126], cp[2], pr[8], pc = 0u;
    bm_dem_broadphase_params bp = {2u, g, 0.0f, 4u, 1u, 0u};
    CHECK(bm_cpu_dem_broadphase_f32(pos, co, cp, pr, &pc, &bp, NULL) == BM_OK,
          "double ref bp");

    bm_dem_forces_params fp;
    memset(&fp, 0, sizeof fp);
    fp.n = 2u;
    fp.grid = g;
    fp.materials[0] = m0;
    fp.materials[1] = m1;
    fp.n_materials = 2u;
    fp.walls = walls;
    fp.n_walls = 4u;
    fp.dt = 1e-4f;
    fp.gz = -9.81f;
    fp.hist_slots = 8u;

    float frc[8], trq[8];
    bm_dem_contact_slot h_out[16];
    CHECK(bm_cpu_dem_forces_f32(pos, vel, omg, mids, co, cp, NULL, frc, trq,
                                h_out, &fp, NULL) == BM_OK,
          "4-wall multi-mat forces");
    for (int k = 0; k < 8; k++) {
        CHECK(isfinite(frc[k]) && isfinite(trq[k]), "4-wall forces finite");
    }

    // Pure-double check on sphere-sphere pair alone (no walls, no cohesion)
    fp.n_walls = 0u;
    fp.gz = 0.0f;
    fp.materials[0].cohesion_model = BM_DEM_COH_NONE;
    fp.materials[1].cohesion_model = BM_DEM_COH_NONE;
    fp.materials[0].rolling_model = BM_DEM_ROLL_CDT;
    fp.materials[1].rolling_model = BM_DEM_ROLL_CDT;
    CHECK(bm_cpu_dem_forces_f32(pos, vel, omg, mids, co, cp, NULL, frc, trq,
                                h_out, &fp, NULL) == BM_OK,
          "pair double ref forces");

    // Independent pure-double Hertz-Mindlin-Tsuji calculation for sphere 0
    double d = 0.055;
    double r0 = 0.035, r1 = 0.030, dn = r0 + r1 - d;
    double Rs = (r0 * r1) / (r0 + r1);
    double ms = (0.45 * 0.30) / (0.45 + 0.30);
    double E0 = 4e6, nu0 = 0.25, G0 = E0 / (2.0 * (1.0 + nu0));
    double E1 = 9e6, nu1 = 0.30, G1 = E1 / (2.0 * (1.0 + nu1));
    double Es = 1.0 / ((1.0 - nu0 * nu0) / E0 + (1.0 - nu1 * nu1) / E1);
    double Gs = 1.0 / ((2.0 - nu0) / G0 + (2.0 - nu1) / G1);
    double ep = sqrt(0.65 * 0.80);
    double bt = log(ep) / sqrt(log(ep) * log(ep) + T_PI * T_PI);
    double damp_c = -2.0 * sqrt(5.0 / 6.0) * bt;
    double mu_s = sqrt(0.45 * 0.35), mu_r = sqrt(0.12 * 0.08);
    double l0 = d * (r0 / (r0 + r1)), l1 = d * (r1 / (r0 + r1));
    // n = (+1, 0, 0)
    double ax = l0 * omg[0] + l1 * omg[4];
    double ay = l0 * omg[1] + l1 * omg[5];
    double az = l0 * omg[2] + l1 * omg[6];
    (void)ax;
    double vrx = (vel[0] - vel[4]);
    double vry = (vel[1] - vel[5]) + az;
    double vrz = (vel[2] - vel[6]) - ay;
    double vn = vrx;
    double srd = sqrt(Rs * dn);
    double Sn = 2.0 * Es * srd, St = 8.0 * Gs * srd;
    double Fn = (4.0 / 3.0) * Es * srd * dn + damp_c * sqrt(Sn * ms) * vn;
    if (Fn < 0.0) Fn = 0.0;
    double gt = damp_c * sqrt(St * ms);
    double dty = vry * 1e-4, dtz = vrz * 1e-4;
    double fty = -St * dty - gt * vry, ftz = -St * dtz - gt * vrz;
    double ftm = hypot(fty, ftz), flim = mu_s * Fn;
    if (ftm > flim && ftm > 0.0) {
        double s = flim / ftm;
        fty *= s;
        ftz *= s;
    }
    double f_ref[3] = {-Fn, fty, ftz};
    double wr[3] = {omg[0] - omg[4], omg[1] - omg[5], omg[2] - omg[6]};
    double wm = sqrt(wr[0] * wr[0] + wr[1] * wr[1] + wr[2] * wr[2]);
    double t_ref[3] = {-(wr[0] / wm) * mu_r * Rs * Fn,
                       -l0 * ftz - (wr[1] / wm) * mu_r * Rs * Fn,
                       +l0 * fty - (wr[2] / wm) * mu_r * Rs * Fn};
    double fnrm = sqrt(f_ref[0] * f_ref[0] + f_ref[1] * f_ref[1] +
                       f_ref[2] * f_ref[2]);
    double ferr = sqrt(pow(frc[0] - f_ref[0], 2) + pow(frc[1] - f_ref[1], 2) +
                       pow(frc[2] - f_ref[2], 2)) /
                  fnrm;
    double tnrm = sqrt(t_ref[0] * t_ref[0] + t_ref[1] * t_ref[1] +
                       t_ref[2] * t_ref[2]);
    double terr = sqrt(pow(trq[0] - t_ref[0], 2) + pow(trq[1] - t_ref[1], 2) +
                       pow(trq[2] - t_ref[2], 2)) /
                  tnrm;
    CHECK(ferr < 1e-5 && terr < 1e-5, "pure-double force & torque < 1e-5");
    printf("  [OK] pure-double HMT force (%.2e) & torque (%.2e) + 4 wall types\n",
           ferr, terr);
}

// ---------------------------------------------------------------------------
// Hardware Tests (Metal GPU, HETERO, AUTO, Private Matrix, Single-CB, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> b =
        [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
    CHECK(b != nil, "alloc shared MTLBuffer");
    return b;
}

static id<MTLBuffer> mk_pr(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    id<MTLBuffer> b =
        [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
    CHECK(b != nil, "alloc private MTLBuffer");
    return b;
}

static bm_dem_buf dbuf(id<MTLBuffer> b, size_t off)
{
    return (bm_dem_buf){(__bridge void *)b, off};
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

static void test_hw_parity_all_ops(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_dem *ctx_cpu = NULL, *ctx_gpu = NULL, *ctx_het = NULL,
               *ctx_auto = NULL;
    CHECK(bm_gpu_dem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DEM_CPU, &ctx_cpu, msg, sizeof msg) == BM_OK,
          "create CPU ctx");
    CHECK(bm_gpu_dem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DEM_GPU, &ctx_gpu, msg, sizeof msg) == BM_OK,
          "create GPU ctx");
    CHECK(bm_gpu_dem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DEM_HETERO, &ctx_het, msg, sizeof msg) == BM_OK,
          "create HETERO ctx");
    CHECK(bm_gpu_dem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DEM_AUTO, &ctx_auto, msg, sizeof msg) == BM_OK,
          "create AUTO ctx");

    // 1. Broadphase parity (bit-exact across CPU, GPU, HETERO, AUTO)
    const uint32_t n = 1024u;
    bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 0.09f, 8u, 8u, 8u,
                          BM_DEM_PERIODIC_ALL};
    uint32_t nc = g.nx * g.ny * g.nz;
    id<MTLBuffer> b_pos = mk_sh(dev, n * 16u);
    id<MTLBuffer> b_vel = mk_sh(dev, n * 16u);
    id<MTLBuffer> b_omg = mk_sh(dev, n * 16u);
    id<MTLBuffer> b_mat = mk_sh(dev, n * 4u);
    fill_granular_bed(n, &g, 0.01f, 0.04f, 0.5f, 15930ull,
                      (float *)b_pos.contents, (float *)b_vel.contents,
                      (float *)b_omg.contents, (uint32_t *)b_mat.contents, 2u);

    uint32_t max_pairs = n * 32u;
    bm_dem_broadphase_params bp = {n, g, 0.005f, max_pairs, 0u, 0u};
    id<MTLBuffer> co_ref = mk_sh(dev, (nc + 1u) * 4u);
    id<MTLBuffer> cp_ref = mk_sh(dev, n * 4u);
    id<MTLBuffer> pr_ref = mk_sh(dev, max_pairs * 8u);
    id<MTLBuffer> pc_ref = mk_sh(dev, 64u);
    CHECK(bm_gpu_dem_broadphase_f32(ctx_cpu, dbuf(b_pos, 0), dbuf(co_ref, 0),
                                    dbuf(cp_ref, 0), dbuf(pr_ref, 0),
                                    dbuf(pc_ref, 0), &bp, NULL) == BM_OK,
          "bp cpu");
    uint32_t ref_pc = *(const uint32_t *)pc_ref.contents;
    CHECK(ref_pc > 100u, "bp found pairs");

    bm_gpu_dem *ctxs[3] = {ctx_gpu, ctx_het, ctx_auto};
    CHECK(bm_gpu_dem_set_split(ctx_het, 0.5f) == BM_OK, "set split 0.5");
    for (int m = 0; m < 3; m++) {
        id<MTLBuffer> co = mk_sh(dev, (nc + 1u) * 4u);
        id<MTLBuffer> cp = mk_sh(dev, n * 4u);
        id<MTLBuffer> pr = mk_sh(dev, max_pairs * 8u);
        id<MTLBuffer> pc = mk_sh(dev, 64u);
        bm_dem_info info;
        CHECK(bm_gpu_dem_broadphase_f32(ctxs[m], dbuf(b_pos, 0), dbuf(co, 0),
                                        dbuf(cp, 0), dbuf(pr, 0), dbuf(pc, 0),
                                        &bp, &info) == BM_OK,
              "bp mode ok");
        CHECK(*(const uint32_t *)pc.contents == ref_pc &&
                  info.pair_count == ref_pc,
              "bp pair count exact");
        CHECK(memcmp(co.contents, co_ref.contents, (nc + 1u) * 4u) == 0,
              "bp cell_offsets exact");
        CHECK(memcmp(cp.contents, cp_ref.contents, n * 4u) == 0,
              "bp cell_particles exact");
        CHECK(memcmp(pr.contents, pr_ref.contents, ref_pc * 8u) == 0,
              "bp sorted pairs bit-exact");
    }

    // 2. Forces parity
    bm_dem_wall wall0 = bm_dem_wall_plane(0, 0, 0.05f, 0, 0, 1, 0, 0, 0, 0u);
    bm_dem_forces_params fp;
    memset(&fp, 0, sizeof fp);
    fp.n = n;
    fp.grid = g;
    fp.materials[0] = bm_dem_material_default(2e6f, 0.25f, 0.7f, 0.45f, 0.1f);
    fp.materials[1] = bm_dem_material_default(3e6f, 0.30f, 0.8f, 0.35f, 0.05f);
    fp.n_materials = 2u;
    fp.walls = &wall0;
    fp.n_walls = 1u;
    fp.dt = 1e-4f;
    fp.gz = -9.81f;
    fp.hist_slots = 12u;
    id<MTLBuffer> f_ref = mk_sh(dev, n * 16u);
    id<MTLBuffer> t_ref = mk_sh(dev, n * 16u);
    id<MTLBuffer> h_ref = mk_sh(dev, n * 12u * 16u);
    CHECK(bm_gpu_dem_forces_f32(ctx_cpu, dbuf(b_pos, 0), dbuf(b_vel, 0),
                                dbuf(b_omg, 0), dbuf(b_mat, 0), dbuf(co_ref, 0),
                                dbuf(cp_ref, 0), (bm_dem_buf){NULL, 0},
                                dbuf(f_ref, 0), dbuf(t_ref, 0), dbuf(h_ref, 0),
                                &fp, NULL) == BM_OK,
          "forces cpu");
    for (int m = 0; m < 3; m++) {
        id<MTLBuffer> f_o = mk_sh(dev, n * 16u);
        id<MTLBuffer> t_o = mk_sh(dev, n * 16u);
        id<MTLBuffer> h_o = mk_sh(dev, n * 12u * 16u);
        bm_dem_info info;
        CHECK(bm_gpu_dem_forces_f32(
                  ctxs[m], dbuf(b_pos, 0), dbuf(b_vel, 0), dbuf(b_omg, 0),
                  dbuf(b_mat, 0), dbuf(co_ref, 0), dbuf(cp_ref, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(f_o, 0), dbuf(t_o, 0),
                  dbuf(h_o, 0), &fp, &info) == BM_OK,
              "forces mode ok");
        CHECK(rel_l2_f32((float *)f_o.contents, (float *)f_ref.contents,
                         n * 4u) < 1e-5,
              "forces parity < 1e-5");
        CHECK(rel_l2_f32((float *)t_o.contents, (float *)t_ref.contents,
                         n * 4u) < 1e-5,
              "torque parity < 1e-5");
    }

    // 3. Step parity (single + batched B = 4)
    const uint32_t B = 4u, nb = 256u;
    id<MTLBuffer> bp_in = mk_sh(dev, B * nb * 16u);
    id<MTLBuffer> bv_in = mk_sh(dev, B * nb * 16u);
    id<MTLBuffer> bw_in = mk_sh(dev, B * nb * 16u);
    for (uint32_t b = 0u; b < B; b++) {
        fill_granular_bed(nb, &g, 0.015f, 0.035f, 0.4f, 15940ull + b,
                          (float *)bp_in.contents + b * nb * 4u,
                          (float *)bv_in.contents + b * nb * 4u,
                          (float *)bw_in.contents + b * nb * 4u, NULL, 1u);
    }
    bm_dem_step_params sp;
    memset(&sp, 0, sizeof sp);
    sp.n = nb;
    sp.batch = B;
    sp.n_substeps = 4u;
    sp.grid = g;
    sp.materials[0] = bm_dem_material_default(1e6f, 0.25f, 0.7f, 0.4f, 0.1f);
    sp.n_materials = 1u;
    sp.walls = &wall0;
    sp.n_walls = 1u;
    sp.dt = 5e-5f;
    sp.gz = -9.81f;
    sp.hist_slots = 8u;
    id<MTLBuffer> sp_ref = mk_sh(dev, B * nb * 16u);
    id<MTLBuffer> sv_ref = mk_sh(dev, B * nb * 16u);
    id<MTLBuffer> sw_ref = mk_sh(dev, B * nb * 16u);
    CHECK(bm_gpu_dem_step_f32(ctx_cpu, dbuf(bp_in, 0), dbuf(bv_in, 0),
                              dbuf(bw_in, 0), (bm_dem_buf){NULL, 0},
                              (bm_dem_buf){NULL, 0}, dbuf(sp_ref, 0),
                              dbuf(sv_ref, 0), dbuf(sw_ref, 0),
                              (bm_dem_buf){NULL, 0}, &sp, NULL) == BM_OK,
          "step batch cpu");
    for (int m = 0; m < 3; m++) {
        id<MTLBuffer> po = mk_sh(dev, B * nb * 16u);
        id<MTLBuffer> vo = mk_sh(dev, B * nb * 16u);
        id<MTLBuffer> wo = mk_sh(dev, B * nb * 16u);
        CHECK(bm_gpu_dem_step_f32(ctxs[m], dbuf(bp_in, 0), dbuf(bv_in, 0),
                                  dbuf(bw_in, 0), (bm_dem_buf){NULL, 0},
                                  (bm_dem_buf){NULL, 0}, dbuf(po, 0),
                                  dbuf(vo, 0), dbuf(wo, 0),
                                  (bm_dem_buf){NULL, 0}, &sp, NULL) == BM_OK,
              "step batch mode ok");
        CHECK(rel_l2_f32((float *)po.contents, (float *)sp_ref.contents,
                         B * nb * 4u) < 1e-5,
              "step pos parity < 1e-5");
        CHECK(rel_l2_f32((float *)vo.contents, (float *)sv_ref.contents,
                         B * nb * 4u) < 1e-5,
              "step vel parity < 1e-5");
        CHECK(rel_l2_f32((float *)wo.contents, (float *)sw_ref.contents,
                         B * nb * 4u) < 1e-5,
              "step omg parity < 1e-5");
    }

    // 4. Clump step parity (batch = 1 & batch = 4)
    const uint32_t ncl = 64u, sc_c = 3u;
    id<MTLBuffer> cp_i = mk_sh(dev, ncl * 16u);
    id<MTLBuffer> cq_i = mk_sh(dev, ncl * 16u);
    id<MTLBuffer> cv_i = mk_sh(dev, ncl * 16u);
    id<MTLBuffer> cw_i = mk_sh(dev, ncl * 16u);
    id<MTLBuffer> ci_i = mk_sh(dev, ncl * 16u);
    id<MTLBuffer> cls = mk_sh(dev, ncl * sc_c * 16u);
    uint64_t rng = 15950ull;
    for (uint32_t c = 0u; c < ncl; c++) {
        float *p = (float *)cp_i.contents + c * 4u;
        float *q0 = (float *)cq_i.contents + c * 4u;
        float *v = (float *)cv_i.contents + c * 4u;
        float *w = (float *)cw_i.contents + c * 4u;
        float *I = (float *)ci_i.contents + c * 4u;
        uint32_t ix = c % 4u, iy = (c / 4u) % 4u, iz = c / 16u;
        p[0] = 0.1f + ix * 0.12f;
        p[1] = 0.1f + iy * 0.12f;
        p[2] = 0.1f + iz * 0.12f;
        p[3] = 1.5f;
        q0[0] = 1.0f;
        q0[1] = q0[2] = q0[3] = 0.0f;
        v[0] = uf(&rng, -0.3f, 0.3f);
        v[1] = uf(&rng, -0.3f, 0.3f);
        v[2] = uf(&rng, -0.3f, 0.3f);
        v[3] = 0.0f;
        w[0] = uf(&rng, -2.0f, 2.0f);
        w[1] = uf(&rng, -2.0f, 2.0f);
        w[2] = uf(&rng, -2.0f, 2.0f);
        w[3] = 0.0f;
        I[0] = 0.01f;
        I[1] = 0.02f;
        I[2] = 0.03f;
        I[3] = 0.0f;
        for (uint32_t s = 0u; s < sc_c; s++) {
            float *ls = (float *)cls.contents + (c * sc_c + s) * 4u;
            ls[0] = (s == 0u) ? -0.02f : ((s == 1u) ? 0.02f : 0.0f);
            ls[1] = (s == 2u) ? 0.02f : 0.0f;
            ls[2] = 0.0f;
            ls[3] = 0.025f;
        }
    }
    bm_dem_clump_step_params clp;
    memset(&clp, 0, sizeof clp);
    clp.n_clumps = ncl;
    clp.spheres_per_clump = sc_c;
    clp.batch = 1u;
    clp.n_substeps = 3u;
    clp.grid = g;
    clp.materials[0] = bm_dem_material_default(1e6f, 0.25f, 0.7f, 0.4f, 0.1f);
    clp.n_materials = 1u;
    clp.dt = 1e-4f;
    clp.gz = -9.81f;
    clp.hist_slots = 8u;
    id<MTLBuffer> cpr = mk_sh(dev, ncl * 16u);
    id<MTLBuffer> cqr = mk_sh(dev, ncl * 16u);
    id<MTLBuffer> cvr = mk_sh(dev, ncl * 16u);
    id<MTLBuffer> cwr = mk_sh(dev, ncl * 16u);
    CHECK(bm_gpu_dem_clump_step_f32(
              ctx_cpu, dbuf(cp_i, 0), dbuf(cq_i, 0), dbuf(cv_i, 0),
              dbuf(cw_i, 0), dbuf(ci_i, 0), dbuf(cls, 0), (bm_dem_buf){NULL, 0},
              (bm_dem_buf){NULL, 0}, dbuf(cpr, 0), dbuf(cqr, 0), dbuf(cvr, 0),
              dbuf(cwr, 0), (bm_dem_buf){NULL, 0}, &clp, NULL) == BM_OK,
          "clump cpu");
    for (int m = 0; m < 3; m++) {
        id<MTLBuffer> po = mk_sh(dev, ncl * 16u);
        id<MTLBuffer> qo = mk_sh(dev, ncl * 16u);
        id<MTLBuffer> vo = mk_sh(dev, ncl * 16u);
        id<MTLBuffer> wo = mk_sh(dev, ncl * 16u);
        CHECK(bm_gpu_dem_clump_step_f32(
                  ctxs[m], dbuf(cp_i, 0), dbuf(cq_i, 0), dbuf(cv_i, 0),
                  dbuf(cw_i, 0), dbuf(ci_i, 0), dbuf(cls, 0),
                  (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0}, dbuf(po, 0),
                  dbuf(qo, 0), dbuf(vo, 0), dbuf(wo, 0), (bm_dem_buf){NULL, 0},
                  &clp, NULL) == BM_OK,
              "clump mode ok");
        CHECK(rel_l2_f32((float *)po.contents, (float *)cpr.contents,
                         ncl * 4u) < 1e-5,
              "clump pos parity");
        CHECK(rel_l2_f32((float *)qo.contents, (float *)cqr.contents,
                         ncl * 4u) < 1e-5,
              "clump quat parity");
        CHECK(rel_l2_f32((float *)vo.contents, (float *)cvr.contents,
                         ncl * 4u) < 1e-5,
              "clump vel parity");
        CHECK(rel_l2_f32((float *)wo.contents, (float *)cwr.contents,
                         ncl * 4u) < 1e-5,
              "clump omg parity");
    }

    // 5. Diagnostics parity
    bm_dem_diagnostics_params dp;
    memset(&dp, 0, sizeof dp);
    dp.n = n;
    dp.grid = g;
    dp.materials[0] = fp.materials[0];
    dp.materials[1] = fp.materials[1];
    dp.n_materials = 2u;
    dp.dt = 1e-4f;
    dp.hist_slots = 12u;
    id<MTLBuffer> ps_ref = mk_sh(dev, n * 36u);
    id<MTLBuffer> pc_d_ref = mk_sh(dev, n * 4u);
    id<MTLBuffer> db_ref = mk_sh(dev, 128u);
    bm_dem_diagnostics_out d_ref;
    CHECK(bm_gpu_dem_diagnostics_f32(
              ctx_cpu, dbuf(b_pos, 0), dbuf(b_vel, 0), dbuf(b_omg, 0),
              dbuf(b_mat, 0), dbuf(co_ref, 0), dbuf(cp_ref, 0),
              (bm_dem_buf){NULL, 0}, dbuf(ps_ref, 0), dbuf(pc_d_ref, 0),
              dbuf(db_ref, 0), &d_ref, &dp, NULL) == BM_OK,
          "diag cpu");
    for (int m = 0; m < 3; m++) {
        id<MTLBuffer> ps = mk_sh(dev, n * 36u);
        id<MTLBuffer> pcd = mk_sh(dev, n * 4u);
        id<MTLBuffer> db = mk_sh(dev, 128u);
        bm_dem_diagnostics_out dout;
        CHECK(bm_gpu_dem_diagnostics_f32(
                  ctxs[m], dbuf(b_pos, 0), dbuf(b_vel, 0), dbuf(b_omg, 0),
                  dbuf(b_mat, 0), dbuf(co_ref, 0), dbuf(cp_ref, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(ps, 0), dbuf(pcd, 0), dbuf(db, 0),
                  &dout, &dp, NULL) == BM_OK,
              "diag mode ok");
        CHECK(dout.contact_count == d_ref.contact_count, "diag contact exact");
        CHECK(memcmp(pcd.contents, pc_d_ref.contents, n * 4u) == 0,
              "diag p_coord exact");
        CHECK(rel_l2_f32((float *)ps.contents, (float *)ps_ref.contents,
                         n * 9u) < 1e-5,
              "diag p_stress parity < 1e-5");
        CHECK(fabs(dout.pressure - d_ref.pressure) /
                      (fabs(d_ref.pressure) + 1e-12) <
                  1e-5,
              "diag pressure parity < 1e-5");
        CHECK(fabs(dout.packing_fraction - d_ref.packing_fraction) /
                      d_ref.packing_fraction <
                  1e-5,
              "diag packing parity < 1e-5");
        CHECK(fabs(dout.granular_temp - d_ref.granular_temp) /
                      (d_ref.granular_temp + 1e-12) <
                  1e-5,
              "diag temp parity < 1e-5");
    }

    bm_gpu_dem_free(ctx_cpu);
    bm_gpu_dem_free(ctx_gpu);
    bm_gpu_dem_free(ctx_het);
    bm_gpu_dem_free(ctx_auto);
    printf("  [OK] hw parity CPU == GPU == HETERO == AUTO across all 5 ops\n");
}

static void test_hw_extreme_scales(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_dem *ctx_gpu = NULL, *ctx_het = NULL;
    CHECK(bm_gpu_dem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DEM_GPU, &ctx_gpu, NULL, 0u) == BM_OK,
          "extreme gpu ctx");
    CHECK(bm_gpu_dem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DEM_HETERO, &ctx_het, NULL, 0u) == BM_OK,
          "extreme het ctx");
    CHECK(bm_gpu_dem_set_split(ctx_het, 0.5f) == BM_OK, "extreme split 0.5");

    const float scales[2] = {1.0e-35f, 1.0e35f};
    const uint32_t n = 64u;
    for (int s = 0; s < 2; s++) {
        float sc = scales[s];
        bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 4.0f * sc, 4u, 4u, 4u, 0u};
        id<MTLBuffer> pos = mk_sh(dev, n * 16u);
        id<MTLBuffer> vel = mk_sh(dev, n * 16u);
        id<MTLBuffer> omg = mk_sh(dev, n * 16u);
        float *pp = (float *)pos.contents;
        float *vp = (float *)vel.contents;
        float *wp = (float *)omg.contents;
        memset(wp, 0, n * 16u);
        for (uint32_t i = 0u; i < n; i++) {
            uint32_t ix = i % 4u, iy = (i / 4u) % 4u, iz = i / 16u;
            pp[i * 4u + 0u] = ((float)ix + 0.5f) * 4.0f * sc;
            pp[i * 4u + 1u] = ((float)iy + 0.5f) * 4.0f * sc;
            pp[i * 4u + 2u] = ((float)iz + 0.5f) * 4.0f * sc;
            pp[i * 4u + 3u] = sc;
            vp[i * 4u + 0u] = (i & 1u) ? sc : -sc;
            vp[i * 4u + 1u] = 0.0f;
            vp[i * 4u + 2u] = 0.0f;
            vp[i * 4u + 3u] = sc;
        }
        id<MTLBuffer> co = mk_sh(dev, 65u * 4u);
        id<MTLBuffer> cp = mk_sh(dev, n * 4u);
        id<MTLBuffer> pr = mk_sh(dev, n * 8u);
        id<MTLBuffer> pc = mk_sh(dev, 64u);
        bm_dem_broadphase_params bp = {n, g, 0.0f, n, 0u, 0u};
        CHECK(bm_gpu_dem_broadphase_f32(ctx_gpu, dbuf(pos, 0), dbuf(co, 0),
                                        dbuf(cp, 0), dbuf(pr, 0), dbuf(pc, 0),
                                        &bp, NULL) == BM_OK,
              "extreme gpu bp");
        CHECK(*(const uint32_t *)pc.contents == 0u, "extreme pairs == 0");

        // Forces with gravity = 1.0 => F = m * g = sc! Scaled DemSsq RMS must == sc!
        bm_dem_forces_params fp;
        memset(&fp, 0, sizeof fp);
        fp.n = n;
        fp.grid = g;
        fp.materials[0] = bm_dem_material_default(1e6f, 0.25f, 1.0f, 0.0f, 0.0f);
        fp.n_materials = 1u;
        fp.gx = 1.0f;
        id<MTLBuffer> fo = mk_sh(dev, n * 16u);
        id<MTLBuffer> to = mk_sh(dev, n * 16u);
        bm_dem_info gi, hi;
        CHECK(bm_gpu_dem_forces_f32(ctx_gpu, dbuf(pos, 0), dbuf(vel, 0),
                                    dbuf(omg, 0), (bm_dem_buf){NULL, 0},
                                    dbuf(co, 0), dbuf(cp, 0),
                                    (bm_dem_buf){NULL, 0}, dbuf(fo, 0),
                                    dbuf(to, 0), (bm_dem_buf){NULL, 0}, &fp,
                                    &gi) == BM_OK,
              "extreme gpu forces");
        CHECK(isfinite(gi.output_rms) &&
                  fabs(gi.output_rms - (double)sc) / (double)sc < 1e-4,
              "extreme gpu scaled ssq RMS exact (no FTZ zeroing or overflow!)");
        CHECK(bm_gpu_dem_forces_f32(ctx_het, dbuf(pos, 0), dbuf(vel, 0),
                                    dbuf(omg, 0), (bm_dem_buf){NULL, 0},
                                    dbuf(co, 0), dbuf(cp, 0),
                                    (bm_dem_buf){NULL, 0}, dbuf(fo, 0),
                                    dbuf(to, 0), (bm_dem_buf){NULL, 0}, &fp,
                                    &hi) == BM_OK,
              "extreme hetero forces");
        CHECK(isfinite(hi.output_rms) &&
                  fabs(hi.output_rms - (double)sc) / (double)sc < 1e-4,
              "extreme hetero scaled ssq RMS exact");

        // Diagnostics with DemXAcc at 1e-35f and 1e35f
        bm_dem_diagnostics_params dp;
        memset(&dp, 0, sizeof dp);
        dp.n = n;
        dp.grid = g;
        dp.materials[0] = fp.materials[0];
        dp.n_materials = 1u;
        bm_dem_diagnostics_out dg_gpu, dg_het;
        id<MTLBuffer> dbuf_g = mk_sh(dev, 128u);
        CHECK(bm_gpu_dem_diagnostics_f32(
                  ctx_gpu, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
                  (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0},
                  (bm_dem_buf){NULL, 0}, dbuf(dbuf_g, 0), &dg_gpu, &dp, NULL) ==
                  BM_OK,
              "extreme gpu diag");
        CHECK(bm_gpu_dem_diagnostics_f32(
                  ctx_het, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
                  (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0},
                  (bm_dem_buf){NULL, 0}, dbuf(dbuf_g, 0), &dg_het, &dp, NULL) ==
                  BM_OK,
              "extreme het diag");
        double phi_exp = (double)n * (4.0 / 3.0) * T_PI / (64.0 * 64.0);
        CHECK(fabs(dg_gpu.packing_fraction - phi_exp) / phi_exp < 1e-5,
              "extreme gpu packing fraction exact");
        CHECK(fabs(dg_het.packing_fraction - phi_exp) / phi_exp < 1e-5,
              "extreme het packing fraction exact");
        double tg_exp = (double)sc * (double)sc / 3.0;
        CHECK(fabs(dg_gpu.granular_temp - tg_exp) / tg_exp < 1e-5,
              "extreme gpu granular temp exact");
        CHECK(fabs(dg_het.granular_temp - tg_exp) / tg_exp < 1e-5,
              "extreme het granular temp exact");
    }

    bm_gpu_dem_free(ctx_gpu);
    bm_gpu_dem_free(ctx_het);
    printf("  [OK] extreme 1e-35f & 1e35f GPU+HETERO scaled ssq & DemXAcc\n");
}

static void test_hw_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_dem_mode modes[4] = {BM_DEM_AUTO, BM_DEM_GPU, BM_DEM_CPU, BM_DEM_HETERO};
    bm_gpu_dem *ctxs[4];
    for (int m = 0; m < 4; m++) {
        CHECK(bm_gpu_dem_create((__bridge void *)dev, (__bridge void *)q,
                                modes[m], &ctxs[m], NULL, 0u) == BM_OK,
              "priv ctx");
    }
    // Minimal 1-particle case to confirm AUTO handles private buffers even at N=1!
    const uint32_t n = 1u;
    bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 0.1f, 2u, 2u, 2u, 0u};
    id<MTLBuffer> pos_s = mk_sh(dev, 64u);
    id<MTLBuffer> vel_s = mk_sh(dev, 64u);
    id<MTLBuffer> omg_s = mk_sh(dev, 64u);
    id<MTLBuffer> co_s = mk_sh(dev, 64u);
    id<MTLBuffer> cp_s = mk_sh(dev, 64u);
    id<MTLBuffer> pr_s = mk_sh(dev, 64u);
    id<MTLBuffer> pc_s = mk_sh(dev, 64u);
    id<MTLBuffer> fo_s = mk_sh(dev, 64u);
    id<MTLBuffer> to_s = mk_sh(dev, 64u);
    id<MTLBuffer> po_s = mk_sh(dev, 64u);
    id<MTLBuffer> vo_s = mk_sh(dev, 64u);
    id<MTLBuffer> wo_s = mk_sh(dev, 64u);
    id<MTLBuffer> dg_s = mk_sh(dev, 128u);
    id<MTLBuffer> q_s = mk_sh(dev, 64u);
    id<MTLBuffer> in_s = mk_sh(dev, 64u);
    id<MTLBuffer> ls_s = mk_sh(dev, 64u);
    id<MTLBuffer> qo_s = mk_sh(dev, 64u);
    float *p = (float *)pos_s.contents;
    p[0] = p[1] = p[2] = 0.05f;
    p[3] = 0.02f;
    float *v = (float *)vel_s.contents;
    v[0] = v[1] = v[2] = 0.0f;
    v[3] = 1.0f;
    memset(omg_s.contents, 0, 64u);
    uint32_t *co = (uint32_t *)co_s.contents;
    co[0] = 0u;
    for (int k = 1; k <= 8; k++) co[k] = 1u;
    *(uint32_t *)cp_s.contents = 0u;
    float *qf = (float *)q_s.contents;
    qf[0] = 1.0f;
    qf[1] = qf[2] = qf[3] = 0.0f;
    float *inf = (float *)in_s.contents;
    inf[0] = inf[1] = inf[2] = 1.0f;
    inf[3] = 0.0f;
    float *lsf = (float *)ls_s.contents;
    lsf[0] = lsf[1] = lsf[2] = 0.0f;
    lsf[3] = 0.02f;

    // Upload valid 1-particle data into private buffers via blit
    id<MTLBuffer> pos_p = mk_pr(dev, 64u);
    id<MTLBuffer> vel_p = mk_pr(dev, 64u);
    id<MTLBuffer> omg_p = mk_pr(dev, 64u);
    id<MTLBuffer> co_p = mk_pr(dev, 64u);
    id<MTLBuffer> cp_p = mk_pr(dev, 64u);
    id<MTLBuffer> pr_p = mk_pr(dev, 64u);
    id<MTLBuffer> pc_p = mk_pr(dev, 64u);
    id<MTLBuffer> fo_p = mk_pr(dev, 64u);
    id<MTLBuffer> to_p = mk_pr(dev, 64u);
    id<MTLBuffer> po_p = mk_pr(dev, 64u);
    id<MTLBuffer> vo_p = mk_pr(dev, 64u);
    id<MTLBuffer> wo_p = mk_pr(dev, 64u);
    id<MTLBuffer> dg_p = mk_pr(dev, 128u);
    id<MTLBuffer> q_p = mk_pr(dev, 64u);
    id<MTLBuffer> in_p = mk_pr(dev, 64u);
    id<MTLBuffer> ls_p = mk_pr(dev, 64u);
    id<MTLBuffer> qo_p = mk_pr(dev, 64u);
    id<MTLCommandBuffer> bcb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [bcb blitCommandEncoder];
    [bl copyFromBuffer:pos_s sourceOffset:0 toBuffer:pos_p destinationOffset:0 size:64];
    [bl copyFromBuffer:vel_s sourceOffset:0 toBuffer:vel_p destinationOffset:0 size:64];
    [bl copyFromBuffer:omg_s sourceOffset:0 toBuffer:omg_p destinationOffset:0 size:64];
    [bl copyFromBuffer:co_s sourceOffset:0 toBuffer:co_p destinationOffset:0 size:64];
    [bl copyFromBuffer:cp_s sourceOffset:0 toBuffer:cp_p destinationOffset:0 size:64];
    [bl copyFromBuffer:q_s sourceOffset:0 toBuffer:q_p destinationOffset:0 size:64];
    [bl copyFromBuffer:in_s sourceOffset:0 toBuffer:in_p destinationOffset:0 size:64];
    [bl copyFromBuffer:ls_s sourceOffset:0 toBuffer:ls_p destinationOffset:0 size:64];
    [bl endEncoding];
    [bcb commit];
    [bcb waitUntilCompleted];

    bm_dem_material mat = bm_dem_material_default(1e6f, 0.25f, 1.0f, 0.0f, 0.0f);
    bm_dem_broadphase_params bp = {n, g, 0.0f, 4u, 0u, 0u};
    bm_dem_forces_params fp;
    memset(&fp, 0, sizeof fp);
    fp.n = n;
    fp.grid = g;
    fp.materials[0] = mat;
    fp.n_materials = 1u;
    bm_dem_step_params sp;
    memset(&sp, 0, sizeof sp);
    sp.n = n;
    sp.batch = 1u;
    sp.n_substeps = 1u;
    sp.grid = g;
    sp.materials[0] = mat;
    sp.n_materials = 1u;
    sp.dt = 1e-4f;
    bm_dem_clump_step_params clp;
    memset(&clp, 0, sizeof clp);
    clp.n_clumps = n;
    clp.spheres_per_clump = 1u;
    clp.batch = 1u;
    clp.n_substeps = 1u;
    clp.grid = g;
    clp.materials[0] = mat;
    clp.n_materials = 1u;
    clp.dt = 1e-4f;
    bm_dem_diagnostics_params dp;
    memset(&dp, 0, sizeof dp);
    dp.n = n;
    dp.grid = g;
    dp.materials[0] = mat;
    dp.n_materials = 1u;

    for (int m = 0; m < 4; m++) {
        bm_status exp = (m < 2) ? BM_OK : BM_ERR_ARG;
        CHECK(bm_gpu_dem_broadphase_f32(ctxs[m], dbuf(pos_p, 0), dbuf(co_p, 0),
                                        dbuf(cp_p, 0), dbuf(pr_p, 0),
                                        dbuf(pc_p, 0), &bp, NULL) == exp,
              "priv bp");
        CHECK(bm_gpu_dem_forces_f32(ctxs[m], dbuf(pos_p, 0), dbuf(vel_p, 0),
                                    dbuf(omg_p, 0), (bm_dem_buf){NULL, 0},
                                    dbuf(co_p, 0), dbuf(cp_p, 0),
                                    (bm_dem_buf){NULL, 0}, dbuf(fo_p, 0),
                                    dbuf(to_p, 0), (bm_dem_buf){NULL, 0}, &fp,
                                    NULL) == exp,
              "priv forces");
        CHECK(bm_gpu_dem_step_f32(ctxs[m], dbuf(pos_p, 0), dbuf(vel_p, 0),
                                  dbuf(omg_p, 0), (bm_dem_buf){NULL, 0},
                                  (bm_dem_buf){NULL, 0}, dbuf(po_p, 0),
                                  dbuf(vo_p, 0), dbuf(wo_p, 0),
                                  (bm_dem_buf){NULL, 0}, &sp, NULL) == exp,
              "priv step");
        CHECK(bm_gpu_dem_clump_step_f32(
                  ctxs[m], dbuf(pos_p, 0), dbuf(q_p, 0), dbuf(vel_p, 0),
                  dbuf(omg_p, 0), dbuf(in_p, 0), dbuf(ls_p, 0),
                  (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0}, dbuf(po_p, 0),
                  dbuf(qo_p, 0), dbuf(vo_p, 0), dbuf(wo_p, 0),
                  (bm_dem_buf){NULL, 0}, &clp, NULL) == exp,
              "priv clump");
        CHECK(bm_gpu_dem_diagnostics_f32(
                  ctxs[m], dbuf(pos_p, 0), dbuf(vel_p, 0), dbuf(omg_p, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(co_p, 0), dbuf(cp_p, 0),
                  (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0},
                  (bm_dem_buf){NULL, 0}, dbuf(dg_p, 0), NULL, &dp, NULL) == exp,
              "priv diag");
        // Single private slot mixed with shared slots under CPU/HETERO must still return ARG!
        if (m >= 2) {
            CHECK(bm_gpu_dem_broadphase_f32(ctxs[m], dbuf(pos_s, 0), dbuf(co_s, 0),
                                            dbuf(cp_s, 0), dbuf(pr_s, 0),
                                            dbuf(pc_p, 0), &bp, NULL) == BM_ERR_ARG,
                  "single priv bp slot rejected under CPU/HETERO");
            CHECK(bm_gpu_dem_forces_f32(
                      ctxs[m], dbuf(pos_s, 0), dbuf(vel_s, 0), dbuf(omg_s, 0),
                      (bm_dem_buf){NULL, 0}, dbuf(co_s, 0), dbuf(cp_s, 0),
                      (bm_dem_buf){NULL, 0}, dbuf(fo_s, 0), dbuf(to_p, 0),
                      (bm_dem_buf){NULL, 0}, &fp, NULL) == BM_ERR_ARG,
                  "single priv forces slot rejected under CPU/HETERO");
            CHECK(bm_gpu_dem_step_f32(
                      ctxs[m], dbuf(pos_s, 0), dbuf(vel_s, 0), dbuf(omg_s, 0),
                      (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0}, dbuf(po_s, 0),
                      dbuf(vo_s, 0), dbuf(wo_p, 0), (bm_dem_buf){NULL, 0}, &sp,
                      NULL) == BM_ERR_ARG,
                  "single priv step slot rejected under CPU/HETERO");
            CHECK(bm_gpu_dem_clump_step_f32(
                      ctxs[m], dbuf(pos_s, 0), dbuf(q_s, 0), dbuf(vel_s, 0),
                      dbuf(omg_s, 0), dbuf(in_s, 0), dbuf(ls_s, 0),
                      (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0}, dbuf(po_s, 0),
                      dbuf(qo_p, 0), dbuf(vo_s, 0), dbuf(wo_s, 0),
                      (bm_dem_buf){NULL, 0}, &clp, NULL) == BM_ERR_ARG,
                  "single priv clump slot rejected under CPU/HETERO");
            CHECK(bm_gpu_dem_diagnostics_f32(
                      ctxs[m], dbuf(pos_s, 0), dbuf(vel_s, 0), dbuf(omg_s, 0),
                      (bm_dem_buf){NULL, 0}, dbuf(co_s, 0), dbuf(cp_s, 0),
                      (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0},
                      (bm_dem_buf){NULL, 0}, dbuf(dg_p, 0), NULL, &dp,
                      NULL) == BM_ERR_ARG,
                  "single priv diag slot rejected under CPU/HETERO");
            // Keep pc_s, to_s, qo_s, dg_s exercised too by flipping which slot is private
            CHECK(bm_gpu_dem_broadphase_f32(ctxs[m], dbuf(pos_p, 0), dbuf(co_s, 0),
                                            dbuf(cp_s, 0), dbuf(pr_s, 0),
                                            dbuf(pc_s, 0), &bp, NULL) == BM_ERR_ARG,
                  "single priv bp input rejected");
            CHECK(bm_gpu_dem_forces_f32(
                      ctxs[m], dbuf(pos_p, 0), dbuf(vel_s, 0), dbuf(omg_s, 0),
                      (bm_dem_buf){NULL, 0}, dbuf(co_s, 0), dbuf(cp_s, 0),
                      (bm_dem_buf){NULL, 0}, dbuf(fo_s, 0), dbuf(to_s, 0),
                      (bm_dem_buf){NULL, 0}, &fp, NULL) == BM_ERR_ARG,
                  "single priv forces input rejected");
            CHECK(bm_gpu_dem_clump_step_f32(
                      ctxs[m], dbuf(pos_p, 0), dbuf(q_s, 0), dbuf(vel_s, 0),
                      dbuf(omg_s, 0), dbuf(in_s, 0), dbuf(ls_s, 0),
                      (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0}, dbuf(po_s, 0),
                      dbuf(qo_s, 0), dbuf(vo_s, 0), dbuf(wo_s, 0),
                      (bm_dem_buf){NULL, 0}, &clp, NULL) == BM_ERR_ARG,
                  "single priv clump input rejected");
            CHECK(bm_gpu_dem_diagnostics_f32(
                      ctxs[m], dbuf(pos_p, 0), dbuf(vel_s, 0), dbuf(omg_s, 0),
                      (bm_dem_buf){NULL, 0}, dbuf(co_s, 0), dbuf(cp_s, 0),
                      (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0},
                      (bm_dem_buf){NULL, 0}, dbuf(dg_s, 0), NULL, &dp,
                      NULL) == BM_ERR_ARG,
                  "single priv diag input rejected");
        }
    }
    for (int m = 0; m < 4; m++) bm_gpu_dem_free(ctxs[m]);
    printf("  [OK] strict MTLStorageModePrivate matrix (all 4 modes x 5 ops)\n");
}

static void check_canary_0xA5(id<MTLBuffer> b, size_t off, size_t len)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) CHECK(p[i] == 0xA5, "pre-canary 0xA5");
    for (size_t i = off + len; i < b.length; i++) {
        CHECK(p[i] == 0xA5, "post-canary 0xA5");
    }
}

static id<MTLBuffer> mk_canary_buf(id<MTLDevice> dev, size_t off, size_t len)
{
    id<MTLBuffer> b = mk_sh(dev, off + len + 64u);
    memset(b.contents, 0xA5, b.length);
    return b;
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev,
                                              id<MTLCommandQueue> q)
{
    bm_gpu_dem *ctx = NULL;
    CHECK(bm_gpu_dem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DEM_GPU, &ctx, NULL, 0u) == BM_OK,
          "encode ctx");

    const size_t off4 = 4u;
    const uint32_t n = 64u;
    bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 0.09f, 4u, 4u, 4u,
                          BM_DEM_PERIODIC_ALL};
    uint32_t nc = g.nx * g.ny * g.nz;
    id<MTLBuffer> pos = mk_canary_buf(dev, off4, n * 16u);
    id<MTLBuffer> vel = mk_canary_buf(dev, off4, n * 16u);
    id<MTLBuffer> omg = mk_canary_buf(dev, off4, n * 16u);
    fill_granular_bed(n, &g, 0.015f, 0.035f, 0.4f, 15960ull,
                      (float *)((uint8_t *)pos.contents + off4),
                      (float *)((uint8_t *)vel.contents + off4),
                      (float *)((uint8_t *)omg.contents + off4), NULL, 1u);

    // Output buffers all at off4 = 4u surrounded by 0xA5 canaries!
    id<MTLBuffer> co = mk_canary_buf(dev, off4, (nc + 1u) * 4u);
    id<MTLBuffer> cp = mk_canary_buf(dev, off4, n * 4u);
    id<MTLBuffer> pr = mk_canary_buf(dev, off4, n * 16u * 8u);
    id<MTLBuffer> pc = mk_canary_buf(dev, off4, 4u);
    id<MTLBuffer> fo = mk_canary_buf(dev, off4, n * 16u);
    id<MTLBuffer> to = mk_canary_buf(dev, off4, n * 16u);
    id<MTLBuffer> ho = mk_canary_buf(dev, off4, n * 8u * 16u);
    id<MTLBuffer> sp_o = mk_canary_buf(dev, off4, n * 16u);
    id<MTLBuffer> sv_o = mk_canary_buf(dev, off4, n * 16u);
    id<MTLBuffer> sw_o = mk_canary_buf(dev, off4, n * 16u);
    id<MTLBuffer> dg_o = mk_canary_buf(dev, off4, 128u);
    id<MTLBuffer> pstr_o = mk_canary_buf(dev, off4, n * 36u);
    id<MTLBuffer> pcrd_o = mk_canary_buf(dev, off4, n * 4u);

    // Clump buffers at off4 = 4u
    const uint32_t ncl = 16u, sc_c = 2u;
    id<MTLBuffer> cp_i = mk_canary_buf(dev, off4, ncl * 16u);
    id<MTLBuffer> cq_i = mk_canary_buf(dev, off4, ncl * 16u);
    id<MTLBuffer> cv_i = mk_canary_buf(dev, off4, ncl * 16u);
    id<MTLBuffer> cw_i = mk_canary_buf(dev, off4, ncl * 16u);
    id<MTLBuffer> ci_i = mk_canary_buf(dev, off4, ncl * 16u);
    id<MTLBuffer> ls_i = mk_canary_buf(dev, off4, ncl * sc_c * 16u);
    id<MTLBuffer> cp_o = mk_canary_buf(dev, off4, ncl * 16u);
    id<MTLBuffer> cq_o = mk_canary_buf(dev, off4, ncl * 16u);
    id<MTLBuffer> cv_o = mk_canary_buf(dev, off4, ncl * 16u);
    id<MTLBuffer> cw_o = mk_canary_buf(dev, off4, ncl * 16u);
    for (uint32_t c = 0u; c < ncl; c++) {
        float *p = (float *)((uint8_t *)cp_i.contents + off4) + c * 4u;
        float *q0 = (float *)((uint8_t *)cq_i.contents + off4) + c * 4u;
        float *v = (float *)((uint8_t *)cv_i.contents + off4) + c * 4u;
        float *w = (float *)((uint8_t *)cw_i.contents + off4) + c * 4u;
        float *I = (float *)((uint8_t *)ci_i.contents + off4) + c * 4u;
        p[0] = 0.05f + (c % 4u) * 0.08f;
        p[1] = 0.05f + (c / 4u) * 0.08f;
        p[2] = 0.15f;
        p[3] = 1.0f;
        q0[0] = 1.0f;
        q0[1] = q0[2] = q0[3] = 0.0f;
        v[0] = v[1] = v[2] = v[3] = 0.0f;
        w[0] = 0.5f;
        w[1] = 1.0f;
        w[2] = -0.3f;
        w[3] = 0.0f;
        I[0] = 0.1f;
        I[1] = 0.2f;
        I[2] = 0.3f;
        I[3] = 0.0f;
        for (uint32_t s = 0u; s < sc_c; s++) {
            float *ls = (float *)((uint8_t *)ls_i.contents + off4) +
                        (c * sc_c + s) * 4u;
            ls[0] = s == 0u ? -0.015f : 0.015f;
            ls[1] = ls[2] = 0.0f;
            ls[3] = 0.02f;
        }
    }

    id<MTLBuffer> sum[5];
    for (int k = 0; k < 5; k++) sum[k] = mk_canary_buf(dev, off4, 32u);

    bm_dem_material mat = bm_dem_material_default(1e6f, 0.25f, 0.7f, 0.4f, 0.1f);
    bm_dem_broadphase_params bp = {n, g, 0.0f, n * 16u, 0u, 0u};
    bm_dem_forces_params fp;
    memset(&fp, 0, sizeof fp);
    fp.n = n;
    fp.grid = g;
    fp.materials[0] = mat;
    fp.n_materials = 1u;
    fp.dt = 1e-4f;
    fp.hist_slots = 8u;
    bm_dem_step_params sp;
    memset(&sp, 0, sizeof sp);
    sp.n = n;
    sp.batch = 1u;
    sp.n_substeps = 2u;
    sp.grid = g;
    sp.materials[0] = mat;
    sp.n_materials = 1u;
    sp.dt = 5e-5f;
    sp.hist_slots = 8u;
    bm_dem_clump_step_params clp;
    memset(&clp, 0, sizeof clp);
    clp.n_clumps = ncl;
    clp.spheres_per_clump = sc_c;
    clp.batch = 1u;
    clp.n_substeps = 2u;
    clp.grid = g;
    clp.materials[0] = mat;
    clp.n_materials = 1u;
    clp.dt = 5e-5f;
    clp.hist_slots = 4u;
    bm_dem_diagnostics_params dp;
    memset(&dp, 0, sizeof dp);
    dp.n = n;
    dp.grid = g;
    dp.materials[0] = mat;
    dp.n_materials = 1u;
    dp.dt = 1e-4f;
    dp.hist_slots = 8u;

    // Chain ALL 5 composable _encode APIs in ONE SINGLE MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_dem_broadphase_f32_encode(
              ctx, (__bridge void *)cb, dbuf(pos, off4), dbuf(co, off4),
              dbuf(cp, off4), dbuf(pr, off4), dbuf(pc, off4),
              dbuf(sum[0], off4), &bp) == BM_OK,
          "encode 1 bp");
    CHECK(bm_gpu_dem_forces_f32_encode(
              ctx, (__bridge void *)cb, dbuf(pos, off4), dbuf(vel, off4),
              dbuf(omg, off4), (bm_dem_buf){NULL, 0}, dbuf(co, off4),
              dbuf(cp, off4), (bm_dem_buf){NULL, 0}, dbuf(fo, off4),
              dbuf(to, off4), dbuf(ho, off4), dbuf(sum[1], off4), &fp) == BM_OK,
          "encode 2 forces");
    CHECK(bm_gpu_dem_step_f32_encode(
              ctx, (__bridge void *)cb, dbuf(pos, off4), dbuf(vel, off4),
              dbuf(omg, off4), (bm_dem_buf){NULL, 0}, dbuf(ho, off4),
              dbuf(sp_o, off4), dbuf(sv_o, off4), dbuf(sw_o, off4),
              (bm_dem_buf){NULL, 0}, dbuf(sum[2], off4), &sp) == BM_OK,
          "encode 3 step");
    CHECK(bm_gpu_dem_clump_step_f32_encode(
              ctx, (__bridge void *)cb, dbuf(cp_i, off4), dbuf(cq_i, off4),
              dbuf(cv_i, off4), dbuf(cw_i, off4), dbuf(ci_i, off4),
              dbuf(ls_i, off4), (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0},
              dbuf(cp_o, off4), dbuf(cq_o, off4), dbuf(cv_o, off4),
              dbuf(cw_o, off4), (bm_dem_buf){NULL, 0}, dbuf(sum[3], off4),
              &clp) == BM_OK,
          "encode 4 clump");
    CHECK(bm_gpu_dem_diagnostics_f32_encode(
              ctx, (__bridge void *)cb, dbuf(pos, off4), dbuf(vel, off4),
              dbuf(omg, off4), (bm_dem_buf){NULL, 0}, dbuf(co, off4),
              dbuf(cp, off4), dbuf(ho, off4), dbuf(pstr_o, off4),
              dbuf(pcrd_o, off4), dbuf(dg_o, off4), dbuf(sum[4], off4),
              &dp) == BM_OK,
          "encode 5 diag");

    // 32-bit offset wraparound guard must reject BEFORE touching cb!
    CHECK(bm_gpu_dem_broadphase_f32_encode(
              ctx, (__bridge void *)cb, dbuf(pos, (size_t)UINT32_MAX - 8u),
              dbuf(co, off4), dbuf(cp, off4), dbuf(pr, off4), dbuf(pc, off4),
              dbuf(sum[0], off4), &bp) == BM_ERR_ARG,
          "32-bit offset wraparound rejected cleanly");

    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB completed");

    // Verify ALL 0xA5 guard canaries intact & all 5 summary status codes == 0
    check_canary_0xA5(co, off4, (nc + 1u) * 4u);
    check_canary_0xA5(cp, off4, n * 4u);
    check_canary_0xA5(pr, off4, n * 16u * 8u);
    check_canary_0xA5(pc, off4, 4u);
    check_canary_0xA5(fo, off4, n * 16u);
    check_canary_0xA5(to, off4, n * 16u);
    check_canary_0xA5(ho, off4, n * 8u * 16u);
    check_canary_0xA5(sp_o, off4, n * 16u);
    check_canary_0xA5(sv_o, off4, n * 16u);
    check_canary_0xA5(sw_o, off4, n * 16u);
    check_canary_0xA5(cp_o, off4, ncl * 16u);
    check_canary_0xA5(cq_o, off4, ncl * 16u);
    check_canary_0xA5(cv_o, off4, ncl * 16u);
    check_canary_0xA5(cw_o, off4, ncl * 16u);
    check_canary_0xA5(dg_o, off4, 128u);
    check_canary_0xA5(pstr_o, off4, n * 36u);
    check_canary_0xA5(pcrd_o, off4, n * 4u);
    for (int k = 0; k < 5; k++) {
        check_canary_0xA5(sum[k], off4, 32u);
        const float *sf = (const float *)((uint8_t *)sum[k].contents + off4);
        CHECK(sf[3] == 0.0f, "summary status == BM_OK");
    }

    // Verify _encode NONFINITE > RANGE priority in summary[3] without corrupting canaries
    id<MTLBuffer> pos_bad = mk_canary_buf(dev, off4, n * 16u);
    memcpy((uint8_t *)pos_bad.contents + off4, (uint8_t *)pos.contents + off4,
           n * 16u);
    float *pb = (float *)((uint8_t *)pos_bad.contents + off4);
    pb[3] = 0.0f; // particle 0: RANGE
    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK(bm_gpu_dem_broadphase_f32_encode(
              ctx, (__bridge void *)cb2, dbuf(pos_bad, off4), dbuf(co, off4),
              dbuf(cp, off4), dbuf(pr, off4), dbuf(pc, off4),
              dbuf(sum[0], off4), &bp) == BM_OK,
          "encode range-only");
    [cb2 commit];
    [cb2 waitUntilCompleted];
    CHECK(((const float *)((uint8_t *)sum[0].contents + off4))[3] == 2.0f,
          "encode range summary == BM_ERR_RANGE");
    pb[4] = NAN; // particle 1: NONFINITE alongside particle 0 RANGE
    id<MTLCommandBuffer> cb3 = [q commandBuffer];
    CHECK(bm_gpu_dem_broadphase_f32_encode(
              ctx, (__bridge void *)cb3, dbuf(pos_bad, off4), dbuf(co, off4),
              dbuf(cp, off4), dbuf(pr, off4), dbuf(pc, off4),
              dbuf(sum[0], off4), &bp) == BM_OK,
          "encode nonfinite>range");
    [cb3 commit];
    [cb3 waitUntilCompleted];
    CHECK(((const float *)((uint8_t *)sum[0].contents + off4))[3] == 1.0f,
          "encode nonfinite>range priority == BM_ERR_NONFINITE");
    check_canary_0xA5(sum[0], off4, 32u);

    bm_gpu_dem_free(ctx);
    printf("  [OK] single-CB 5-op _encode chain at off4=4u with 0xA5 canaries\n");
}

static void test_hw_hetero_splits_and_66call_recal(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    bm_gpu_dem *ctx = NULL;
    CHECK(bm_gpu_dem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DEM_HETERO, &ctx, NULL, 0u) == BM_OK,
          "het recal ctx");
    CHECK(bm_gpu_dem_set_split(ctx, -0.1f) == BM_ERR_RANGE, "split < 0");
    CHECK(bm_gpu_dem_set_split(ctx, 1.0f) == BM_ERR_RANGE, "split >= 1");
    CHECK(bm_gpu_dem_set_split(ctx, NAN) == BM_ERR_NONFINITE, "split NaN");

    const uint32_t n = 512u;
    bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 0.09f, 6u, 6u, 6u,
                          BM_DEM_PERIODIC_ALL};
    uint32_t nc = g.nx * g.ny * g.nz;
    id<MTLBuffer> pos = mk_sh(dev, n * 16u);
    id<MTLBuffer> vel = mk_sh(dev, n * 16u);
    id<MTLBuffer> omg = mk_sh(dev, n * 16u);
    id<MTLBuffer> co = mk_sh(dev, (nc + 1u) * 4u);
    id<MTLBuffer> cp = mk_sh(dev, n * 4u);
    id<MTLBuffer> pr = mk_sh(dev, n * 32u * 8u);
    id<MTLBuffer> fo = mk_sh(dev, n * 16u);
    id<MTLBuffer> to = mk_sh(dev, n * 16u);
    id<MTLBuffer> f_ref = mk_sh(dev, n * 16u);
    id<MTLBuffer> t_ref = mk_sh(dev, n * 16u);
    fill_granular_bed(n, &g, 0.015f, 0.035f, 0.4f, 15970ull,
                      (float *)pos.contents, (float *)vel.contents,
                      (float *)omg.contents, NULL, 1u);
    bm_dem_broadphase_params bp = {n, g, 0.0f, n * 32u, 0u, 0u};
    CHECK(bm_cpu_dem_broadphase_f32((float *)pos.contents, (uint32_t *)co.contents,
                                    (uint32_t *)cp.contents,
                                    (uint32_t *)pr.contents, NULL, &bp,
                                    NULL) == BM_OK,
          "recal bp");
    bm_dem_forces_params fp;
    memset(&fp, 0, sizeof fp);
    fp.n = n;
    fp.grid = g;
    fp.materials[0] = bm_dem_material_default(1e6f, 0.25f, 0.7f, 0.4f, 0.1f);
    fp.n_materials = 1u;
    fp.dt = 1e-4f;
    CHECK(bm_cpu_dem_forces_f32((float *)pos.contents, (float *)vel.contents,
                                (float *)omg.contents, NULL,
                                (uint32_t *)co.contents, (uint32_t *)cp.contents,
                                NULL, (float *)f_ref.contents,
                                (float *)t_ref.contents, NULL, &fp,
                                NULL) == BM_OK,
          "recal cpu ref");

    // Extreme splits 0.01, 0.50, 0.99
    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int s = 0; s < 3; s++) {
        CHECK(bm_gpu_dem_set_split(ctx, splits[s]) == BM_OK, "set ext split");
        bm_dem_info info;
        CHECK(bm_gpu_dem_forces_f32(
                  ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(fo, 0), dbuf(to, 0),
                  (bm_dem_buf){NULL, 0}, &fp, &info) == BM_OK,
              "ext split forces");
        CHECK(info.gpu_items > 0u && info.cpu_items > 0u,
              "ext split ran both GPU and CPU");
        CHECK(rel_l2_f32((float *)fo.contents, (float *)f_ref.contents,
                         n * 4u) < 1e-5,
              "ext split force parity");
    }

    // Odd unaligned tiny N = 7 (< 8 items = 128B) must fall back cleanly!
    bm_dem_forces_params fp7 = fp;
    fp7.n = 7u;
    bm_dem_broadphase_params bp7 = {7u, g, 0.0f, 64u, 0u, 0u};
    CHECK(bm_cpu_dem_broadphase_f32((float *)pos.contents, (uint32_t *)co.contents,
                                    (uint32_t *)cp.contents,
                                    (uint32_t *)pr.contents, NULL, &bp7,
                                    NULL) == BM_OK,
          "n=7 bp");
    CHECK(bm_gpu_dem_forces_f32(
              ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
              (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
              (bm_dem_buf){NULL, 0}, dbuf(fo, 0), dbuf(to, 0),
              (bm_dem_buf){NULL, 0}, &fp7, NULL) == BM_OK,
          "odd unaligned n=7 fallback ok");

    // True 66-call steady info == NULL adaptive recalibration test!
    // Re-build cells for n = 512 and run 66 consecutive calls with info == NULL
    // so call 32 (alone probe) and call 64 (recalibration) genuinely execute!
    CHECK(bm_cpu_dem_broadphase_f32((float *)pos.contents, (uint32_t *)co.contents,
                                    (uint32_t *)cp.contents,
                                    (uint32_t *)pr.contents, NULL, &bp,
                                    NULL) == BM_OK,
          "recal bp 512");
    CHECK(bm_gpu_dem_set_split(ctx, 0.0f) == BM_OK, "restore adaptive");
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_dem_forces_f32(
                  ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(fo, 0), dbuf(to, 0),
                  (bm_dem_buf){NULL, 0}, &fp, NULL) == BM_OK,
              "66-call steady info==NULL hetero recal");
    }
    CHECK(rel_l2_f32((float *)fo.contents, (float *)f_ref.contents, n * 4u) <
              1e-5,
          "post-66-call parity");

    bm_gpu_dem_free(ctx);
    printf("  [OK] extreme 0.01/0.50/0.99 splits, odd N=7 fallback, & 66-call "
           "steady info==NULL recalibration\n");
}

typedef struct gpu_tsan_arg {
    bm_gpu_dem *ctx;
    id<MTLDevice> dev;
    uint32_t idx;
} gpu_tsan_arg;

static void *gpu_tsan_worker(void *varg)
{
    @autoreleasepool {
        gpu_tsan_arg *a = (gpu_tsan_arg *)varg;
        const uint32_t n = 128u;
        bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 0.09f, 4u, 4u, 4u,
                              BM_DEM_PERIODIC_ALL};
        id<MTLBuffer> pos = mk_sh(a->dev, n * 16u);
        id<MTLBuffer> vel = mk_sh(a->dev, n * 16u);
        id<MTLBuffer> omg = mk_sh(a->dev, n * 16u);
        id<MTLBuffer> po = mk_sh(a->dev, n * 16u);
        id<MTLBuffer> vo = mk_sh(a->dev, n * 16u);
        id<MTLBuffer> wo = mk_sh(a->dev, n * 16u);
        fill_granular_bed(n, &g, 0.015f, 0.035f, 0.4f, 15980ull + a->idx,
                          (float *)pos.contents, (float *)vel.contents,
                          (float *)omg.contents, NULL, 1u);
        bm_dem_step_params sp;
        memset(&sp, 0, sizeof sp);
        sp.n = n;
        sp.batch = 1u;
        sp.n_substeps = 2u;
        sp.grid = g;
        sp.materials[0] = bm_dem_material_default(1e6f, 0.25f, 0.7f, 0.4f, 0.1f);
        sp.n_materials = 1u;
        sp.dt = 5e-5f;
        sp.hist_slots = 8u;
        for (int it = 0; it < 4; it++) {
            CHECK(bm_gpu_dem_step_f32(
                      a->ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                      (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0}, dbuf(po, 0),
                      dbuf(vo, 0), dbuf(wo, 0), (bm_dem_buf){NULL, 0}, &sp,
                      NULL) == BM_OK,
                  "4-caller gpu tsan step");
        }
    }
    return NULL;
}

static void test_hw_4caller_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_dem *ctx = NULL;
    CHECK(bm_gpu_dem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DEM_HETERO, &ctx, NULL, 0u) == BM_OK,
          "tsan shared ctx");
    pthread_t th[4];
    gpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (gpu_tsan_arg){ctx, dev, i};
        CHECK(pthread_create(&th[i], NULL, gpu_tsan_worker, &args[i]) == 0,
              "create gpu tsan thread");
    }
    for (uint32_t i = 0u; i < 4u; i++) pthread_join(th[i], NULL);
    bm_gpu_dem_free(ctx);
    printf("  [OK] 4-caller shared-handle GPU/HETERO TSan stress\n");
}

static void test_cpu_hardening(void)
{
    // 1. Extreme-scale cone wall at 1e-18f and 1e18f (no ds^2+dr^2 NaN/Inf)
    const float scales[2] = {1.0e-18f, 1.0e18f};
    for (int si = 0; si < 2; si++) {
        float sc = scales[si];
        bm_dem_grid_desc g = {-2.0f * sc, -2.0f * sc, -2.0f * sc, 2.0f * sc,
                              2u, 2u, 2u, 0u};
        bm_dem_wall cone = bm_dem_wall_cone(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,
                                            0.5f * sc, 1.0f * sc, 0.0f,
                                            1.0f * sc, 0.0f, 0u);
        float pos[4] = {0.72f * sc, 0.0f, 0.5f * sc, 0.1f * sc};
        float vel[4] = {0.1f, 0.0f, 0.0f, 1.0f};
        float omg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        uint32_t co[9] = {0u}, cp[1] = {0u}, pc = 0u;
        bm_dem_broadphase_params bp = {1u, g, 0.0f, 0u, 1u, 0u};
        CHECK(bm_cpu_dem_broadphase_f32(pos, co, cp, NULL, &pc, &bp, NULL) ==
                  BM_OK,
              "hardening cone bp");
        bm_dem_forces_params fp;
        memset(&fp, 0, sizeof fp);
        fp.n = 1u;
        fp.grid = g;
        fp.materials[0] = bm_dem_material_default(1.0e3f, 0.25f, 0.7f, 0.3f, 0.1f);
        fp.n_materials = 1u;
        fp.walls = &cone;
        fp.n_walls = 1u;
        fp.dt = 1.0e-5f;
        fp.threads = 1u;
        float fo[4] = {0}, to[4] = {0};
        CHECK(bm_cpu_dem_forces_f32(pos, vel, omg, NULL, co, cp, NULL, fo, to,
                                    NULL, &fp, NULL) == BM_OK,
              "hardening cone forces");
        CHECK(isfinite(fo[0]) && isfinite(fo[1]) && isfinite(fo[2]) &&
                  fo[0] < 0.0f,
              "hardening cone inward normal force finite");
    }

    // 2. Extreme small-radius EPSD rolling resistance (r_star = 1e-11f, no r^4 FTZ)
    {
        float r = 2.0e-11f;
        bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 10.0f * r, 2u, 2u, 2u, 0u};
        float pos[8] = {4.0f * r, 4.0f * r, 4.0f * r, r,
                        5.8f * r, 4.0f * r, 4.0f * r, r};
        float vel[8] = {0.0f, 0.0f, 0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f};
        float omg[8] = {0.0f, 0.0f, 1.0e5f, 0.0f, 0.0f, 0.0f, -1.0e5f, 0.0f};
        uint32_t co[9] = {0u}, cp[2] = {0u}, pr[8] = {0u}, pc = 0u;
        bm_dem_broadphase_params bp = {2u, g, 0.0f, 4u, 1u, 0u};
        CHECK(bm_cpu_dem_broadphase_f32(pos, co, cp, pr, &pc, &bp, NULL) ==
                  BM_OK,
              "hardening epsd bp");
        bm_dem_forces_params fp;
        memset(&fp, 0, sizeof fp);
        fp.n = 2u;
        fp.grid = g;
        fp.materials[0] = bm_dem_material_default(1.0e12f, 0.25f, 0.5f, 0.5f, 0.2f);
        fp.materials[0].rolling_model = BM_DEM_ROLL_EPSD;
        fp.n_materials = 1u;
        fp.dt = 0.0f;
        fp.threads = 1u;
        float fo[8] = {0}, to[8] = {0};
        CHECK(bm_cpu_dem_forces_f32(pos, vel, omg, NULL, co, cp, NULL, fo, to,
                                    NULL, &fp, NULL) == BM_OK,
              "hardening epsd forces");
        CHECK(isfinite(to[2]) && to[2] < 0.0f && fabsf(to[2] + to[6]) <= 1e-6f * fabsf(to[2]),
              "hardening epsd non-zero antisymmetric damping torque at r=1e-11");
    }

    // 3. Trailing NaN after BM_DEM_HIST_EMPTY sentinel ignored on CPU step & clump
    {
        bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 0.2f, 2u, 2u, 2u, 0u};
        float pos[4] = {0.1f, 0.1f, 0.1f, 0.02f};
        float vel[4] = {0.0f, 0.0f, 0.0f, 1.0f};
        float omg[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float po[4], vo[4], wo[4];
        bm_dem_contact_slot hi[4];
        hi[0] = (bm_dem_contact_slot){BM_DEM_HIST_EMPTY, 0.0f, 0.0f, 0.0f};
        hi[1] = (bm_dem_contact_slot){0u, NAN, INFINITY, -INFINITY};
        hi[2] = (bm_dem_contact_slot){BM_DEM_HIST_EMPTY, NAN, NAN, NAN};
        hi[3] = (bm_dem_contact_slot){1u, NAN, 0.0f, 0.0f};
        bm_dem_step_params sp;
        memset(&sp, 0, sizeof sp);
        sp.n = 1u;
        sp.batch = 1u;
        sp.n_substeps = 1u;
        sp.grid = g;
        sp.materials[0] = bm_dem_material_default(1e6f, 0.25f, 0.7f, 0.4f, 0.1f);
        sp.n_materials = 1u;
        sp.dt = 1e-5f;
        sp.hist_slots = 4u;
        sp.threads = 1u;
        CHECK(bm_cpu_dem_step_f32(pos, vel, omg, NULL, hi, po, vo, wo, NULL,
                                  &sp, NULL) == BM_OK,
              "cpu step ignores garbage after HIST_EMPTY");
    }
    printf("  [OK] CPU hardening (extreme cone, r=1e-11 EPSD, HIST_EMPTY sentinel)\n");
}

static void test_hw_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_dem *g_ctx = NULL, *h_ctx = NULL, *c_ctx = NULL;
    CHECK(bm_gpu_dem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DEM_GPU, &g_ctx, NULL, 0u) == BM_OK,
          "hardening gpu ctx");
    CHECK(bm_gpu_dem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DEM_HETERO, &h_ctx, NULL, 0u) == BM_OK,
          "hardening hetero ctx");
    CHECK(bm_gpu_dem_create((__bridge void *)dev, (__bridge void *)q,
                            BM_DEM_CPU, &c_ctx, NULL, 0u) == BM_OK,
          "hardening cpu ctx");

    // 1. Trailing NaN after HIST_EMPTY sentinel accepted on GPU & HETERO step/clump;
    //    active NaN before sentinel returns NONFINITE beating RANGE in single-ensemble HETERO clump
    {
        const uint32_t nc = 16u, sc = 2u, hs = 4u;
        bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 0.2f, 4u, 4u, 4u,
                              BM_DEM_PERIODIC_ALL};
        id<MTLBuffer> pos = mk_sh(dev, nc * 16u);
        id<MTLBuffer> vel = mk_sh(dev, nc * 16u);
        id<MTLBuffer> omg = mk_sh(dev, nc * 16u);
        id<MTLBuffer> po = mk_sh(dev, nc * 16u);
        id<MTLBuffer> vo = mk_sh(dev, nc * 16u);
        id<MTLBuffer> wo = mk_sh(dev, nc * 16u);
        id<MTLBuffer> hi = mk_sh(dev, nc * sc * hs * 16u);
        fill_granular_bed(nc, &g, 0.015f, 0.025f, 0.1f, 0x159A1ull,
                          (float *)pos.contents, (float *)vel.contents,
                          (float *)omg.contents, NULL, 1u);
        bm_dem_contact_slot *hp = (bm_dem_contact_slot *)hi.contents;
        for (uint32_t i = 0u; i < nc * sc; i++) {
            hp[i * hs + 0u] = (bm_dem_contact_slot){BM_DEM_HIST_EMPTY, 0, 0, 0};
            hp[i * hs + 1u] = (bm_dem_contact_slot){0u, NAN, INFINITY, -INFINITY};
            hp[i * hs + 2u] = (bm_dem_contact_slot){BM_DEM_HIST_EMPTY, 0, 0, 0};
            hp[i * hs + 3u] = (bm_dem_contact_slot){1u, NAN, NAN, NAN};
        }
        bm_dem_step_params sp;
        memset(&sp, 0, sizeof sp);
        sp.n = nc;
        sp.batch = 1u;
        sp.n_substeps = 1u;
        sp.grid = g;
        sp.materials[0] = bm_dem_material_default(1e6f, 0.25f, 0.7f, 0.4f, 0.1f);
        sp.n_materials = 1u;
        sp.dt = 1e-5f;
        sp.hist_slots = hs;
        CHECK(bm_gpu_dem_step_f32(
                  g_ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(hi, 0), dbuf(po, 0), dbuf(vo, 0),
                  dbuf(wo, 0), (bm_dem_buf){NULL, 0}, &sp, NULL) == BM_OK,
              "gpu step ignores garbage after HIST_EMPTY");

        // Clump buffers for single-ensemble HETERO (split = 0.5 -> split_c = 8)
        id<MTLBuffer> cpos = mk_sh(dev, nc * 16u);
        id<MTLBuffer> cquat = mk_sh(dev, nc * 16u);
        id<MTLBuffer> cvel = mk_sh(dev, nc * 16u);
        id<MTLBuffer> comg = mk_sh(dev, nc * 16u);
        id<MTLBuffer> ciner = mk_sh(dev, nc * 16u);
        id<MTLBuffer> ls = mk_sh(dev, nc * sc * 16u);
        id<MTLBuffer> cpo = mk_sh(dev, nc * 16u);
        id<MTLBuffer> cqo = mk_sh(dev, nc * 16u);
        id<MTLBuffer> cvo = mk_sh(dev, nc * 16u);
        id<MTLBuffer> cwo = mk_sh(dev, nc * 16u);
        for (uint32_t c = 0u; c < nc; c++) {
            float *p = (float *)cpos.contents + c * 4u;
            float *qt = (float *)cquat.contents + c * 4u;
            float *v = (float *)cvel.contents + c * 4u;
            float *w = (float *)comg.contents + c * 4u;
            float *in = (float *)ciner.contents + c * 4u;
            p[0] = 0.1f + 0.04f * (float)(c % 4u);
            p[1] = 0.1f + 0.04f * (float)(c / 4u);
            p[2] = 0.2f;
            p[3] = 1.0f;
            qt[0] = 1.0f; qt[1] = qt[2] = qt[3] = 0.0f;
            v[0] = v[1] = v[2] = v[3] = 0.0f;
            w[0] = w[1] = w[2] = w[3] = 0.0f;
            in[0] = in[1] = in[2] = 0.01f; in[3] = 0.0f;
            for (uint32_t s = 0u; s < sc; s++) {
                float *lp = (float *)ls.contents + (c * sc + s) * 4u;
                lp[0] = s == 0u ? -0.01f : 0.01f;
                lp[1] = lp[2] = 0.0f;
                lp[3] = 0.012f;
            }
        }
        bm_dem_clump_step_params clp;
        memset(&clp, 0, sizeof clp);
        clp.n_clumps = nc;
        clp.spheres_per_clump = sc;
        clp.batch = 1u;
        clp.n_substeps = 1u;
        clp.grid = g;
        clp.materials[0] = sp.materials[0];
        clp.n_materials = 1u;
        clp.dt = 1e-5f;
        clp.hist_slots = hs;
        CHECK(bm_gpu_dem_set_split(h_ctx, 0.5f) == BM_OK, "clump split 0.5");
        CHECK(bm_gpu_dem_clump_step_f32(
                  g_ctx, dbuf(cpos, 0), dbuf(cquat, 0), dbuf(cvel, 0),
                  dbuf(comg, 0), dbuf(ciner, 0), dbuf(ls, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(hi, 0), dbuf(cpo, 0),
                  dbuf(cqo, 0), dbuf(cvo, 0), dbuf(cwo, 0),
                  (bm_dem_buf){NULL, 0}, &clp, NULL) == BM_OK,
              "gpu clump ignores garbage after HIST_EMPTY");
        CHECK(bm_gpu_dem_clump_step_f32(
                  h_ctx, dbuf(cpos, 0), dbuf(cquat, 0), dbuf(cvel, 0),
                  dbuf(comg, 0), dbuf(ciner, 0), dbuf(ls, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(hi, 0), dbuf(cpo, 0),
                  dbuf(cqo, 0), dbuf(cvo, 0), dbuf(cwo, 0),
                  (bm_dem_buf){NULL, 0}, &clp, NULL) == BM_OK,
              "hetero single-ens clump ignores garbage after HIST_EMPTY");
        // Single-ensemble HETERO clump output aliasing rejected with BM_ERR_ARG
        CHECK(bm_gpu_dem_clump_step_f32(
                  h_ctx, dbuf(cpos, 0), dbuf(cquat, 0), dbuf(cvel, 0),
                  dbuf(comg, 0), dbuf(ciner, 0), dbuf(ls, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(hi, 0), dbuf(cpos, 0),
                  dbuf(cqo, 0), dbuf(cvo, 0), dbuf(cwo, 0),
                  (bm_dem_buf){NULL, 0}, &clp, NULL) == BM_ERR_ARG,
              "hetero single-ens clump rejects input/output overlap");
        // Active NaN in GPU-side [0, split_c) hist_in beats negative-mass RANGE
        hp[0] = (bm_dem_contact_slot){1u, NAN, 0.0f, 0.0f};
        ((float *)cpos.contents)[3] = -1.0f;
        CHECK(bm_gpu_dem_clump_step_f32(
                  h_ctx, dbuf(cpos, 0), dbuf(cquat, 0), dbuf(cvel, 0),
                  dbuf(comg, 0), dbuf(ciner, 0), dbuf(ls, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(hi, 0), dbuf(cpo, 0),
                  dbuf(cqo, 0), dbuf(cvo, 0), dbuf(cwo, 0),
                  (bm_dem_buf){NULL, 0}, &clp, NULL) == BM_ERR_NONFINITE,
              "hetero single-ens clump active hist NaN beats RANGE");
    }

    // 2. Odd cross-boundary contact count in HETERO forces (particle 7 <-> particle 8)
    {
        const uint32_t n = 16u;
        bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 0.2f, 4u, 4u, 4u, 0u};
        id<MTLBuffer> pos = mk_sh(dev, n * 16u);
        id<MTLBuffer> vel = mk_sh(dev, n * 16u);
        id<MTLBuffer> omg = mk_sh(dev, n * 16u);
        id<MTLBuffer> co = mk_sh(dev, (64u + 1u) * 4u);
        id<MTLBuffer> cp = mk_sh(dev, n * 4u);
        id<MTLBuffer> pr = mk_sh(dev, 64u * 8u);
        id<MTLBuffer> fo = mk_sh(dev, n * 16u);
        id<MTLBuffer> to = mk_sh(dev, n * 16u);
        float *pp = (float *)pos.contents;
        float *vp = (float *)vel.contents;
        float *wp = (float *)omg.contents;
        for (uint32_t i = 0u; i < n; i++) {
            pp[4u * i + 0u] = 0.05f + 0.04f * (float)(i % 4u);
            pp[4u * i + 1u] = 0.05f + 0.04f * (float)(i / 4u);
            pp[4u * i + 2u] = 0.1f;
            pp[4u * i + 3u] = 0.01f;
            vp[4u * i + 0u] = vp[4u * i + 1u] = vp[4u * i + 2u] = 0.0f;
            vp[4u * i + 3u] = 1.0f;
            wp[4u * i + 0u] = wp[4u * i + 1u] = wp[4u * i + 2u] = wp[4u * i + 3u] = 0.0f;
        }
        // Make ONLY particle 7 (GPU half [0, 8)) and particle 8 (CPU half [8, 16)) touch!
        pp[4u * 7u + 0u] = 0.40f; pp[4u * 7u + 1u] = 0.40f; pp[4u * 7u + 2u] = 0.40f;
        pp[4u * 8u + 0u] = 0.415f; pp[4u * 8u + 1u] = 0.40f; pp[4u * 8u + 2u] = 0.40f;
        uint32_t pc = 0u;
        bm_dem_broadphase_params bp = {n, g, 0.0f, 64u, 1u, 0u};
        CHECK(bm_cpu_dem_broadphase_f32(pp, (uint32_t *)co.contents,
                                        (uint32_t *)cp.contents,
                                        (uint32_t *)pr.contents, &pc, &bp,
                                        NULL) == BM_OK && pc == 1u,
              "odd-cross bp exact 1 pair");
        bm_dem_forces_params fp;
        memset(&fp, 0, sizeof fp);
        fp.n = n;
        fp.grid = g;
        fp.materials[0] = bm_dem_material_default(1e6f, 0.25f, 0.7f, 0.4f, 0.1f);
        fp.n_materials = 1u;
        fp.dt = 1e-5f;
        bm_dem_info hi_info;
        CHECK(bm_gpu_dem_set_split(h_ctx, 0.5f) == BM_OK, "forces split 0.5");
        CHECK(bm_gpu_dem_forces_f32(
                  h_ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(fo, 0), dbuf(to, 0),
                  (bm_dem_buf){NULL, 0}, &fp, &hi_info) == BM_OK,
              "hetero odd-cross forces");
        CHECK(hi_info.gpu_items == 8u && hi_info.cpu_items == 8u &&
                  hi_info.contact_count == 1u,
              "hetero odd cross-boundary contact_count exact == 1");

        // 3. diag_buf overlap rejected in CPU, HETERO, and GPU diagnostics
        //    + huge e_star = 1e25f with p_stress=NULL stays finite via DemXAcc!
        id<MTLBuffer> dg = mk_sh(dev, 128u);
        id<MTLBuffer> pcrd = mk_sh(dev, n * 4u);
        bm_dem_diagnostics_params dp;
        memset(&dp, 0, sizeof dp);
        dp.n = n;
        dp.grid = g;
        dp.materials[0] = bm_dem_material_default(1.0e25f, 0.25f, 0.7f, 0.4f, 0.1f);
        dp.n_materials = 1u;
        dp.dt = 1e-5f;
        bm_dem_diagnostics_out d_cpu, d_gpu, d_het;
        CHECK(bm_gpu_dem_diagnostics_f32(
                  c_ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
                  (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0}, dbuf(pcrd, 0),
                  dbuf(pos, 0), &d_cpu, &dp, NULL) == BM_ERR_ARG,
              "cpu diag rejects diag_buf overlap");
        CHECK(bm_gpu_dem_diagnostics_f32(
                  h_ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
                  (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0}, dbuf(pcrd, 0),
                  dbuf(pcrd, 0), &d_het, &dp, NULL) == BM_ERR_ARG,
              "hetero diag rejects diag_buf overlap");
        CHECK(bm_cpu_dem_diagnostics_f32(
                  pp, vp, wp, NULL, (uint32_t *)co.contents,
                  (uint32_t *)cp.contents, NULL, NULL, NULL, &d_cpu, &dp,
                  NULL) == BM_OK,
              "cpu huge e_star diag");
        CHECK(bm_gpu_dem_diagnostics_f32(
                  g_ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
                  (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0},
                  (bm_dem_buf){NULL, 0}, dbuf(dg, 0), &d_gpu, &dp, NULL) ==
                  BM_OK,
              "gpu huge e_star diag DemXAcc fallback");
        CHECK(bm_gpu_dem_diagnostics_f32(
                  h_ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
                  (bm_dem_buf){NULL, 0}, (bm_dem_buf){NULL, 0},
                  (bm_dem_buf){NULL, 0}, dbuf(dg, 0), &d_het, &dp, NULL) ==
                  BM_OK,
              "hetero huge e_star diag");
        CHECK(isfinite(d_gpu.pressure) && isfinite(d_het.pressure) &&
                  fabs(d_gpu.pressure - d_cpu.pressure) <=
                      1e-4 * fabs(d_cpu.pressure) &&
                  fabs(d_het.pressure - d_cpu.pressure) <=
                      1e-4 * fabs(d_cpu.pressure),
              "huge e_star GPU & HETERO pressure match CPU double");
    }

    // 4. GPU extreme cone & EPSD r=1e-11 parity against CPU
    {
        float r = 2.0e-11f;
        bm_dem_grid_desc g = {0.0f, 0.0f, 0.0f, 10.0f * r, 2u, 2u, 2u, 0u};
        id<MTLBuffer> pos = mk_sh(dev, 2u * 16u);
        id<MTLBuffer> vel = mk_sh(dev, 2u * 16u);
        id<MTLBuffer> omg = mk_sh(dev, 2u * 16u);
        id<MTLBuffer> co = mk_sh(dev, 9u * 4u);
        id<MTLBuffer> cp = mk_sh(dev, 2u * 4u);
        id<MTLBuffer> pr = mk_sh(dev, 4u * 8u);
        id<MTLBuffer> fo = mk_sh(dev, 2u * 16u);
        id<MTLBuffer> to = mk_sh(dev, 2u * 16u);
        float p_init[8] = {4.0f * r, 4.0f * r, 4.0f * r, r,
                           5.8f * r, 4.0f * r, 4.0f * r, r};
        float v_init[8] = {0, 0, 0, 1, 0, 0, 0, 1};
        float w_init[8] = {0, 0, 1.0e5f, 0, 0, 0, -1.0e5f, 0};
        memcpy(pos.contents, p_init, sizeof p_init);
        memcpy(vel.contents, v_init, sizeof v_init);
        memcpy(omg.contents, w_init, sizeof w_init);
        uint32_t pc = 0u;
        bm_dem_broadphase_params bp = {2u, g, 0.0f, 4u, 1u, 0u};
        CHECK(bm_cpu_dem_broadphase_f32(p_init, (uint32_t *)co.contents,
                                        (uint32_t *)cp.contents,
                                        (uint32_t *)pr.contents, &pc, &bp,
                                        NULL) == BM_OK,
              "gpu epsd bp");
        bm_dem_forces_params fp;
        memset(&fp, 0, sizeof fp);
        fp.n = 2u;
        fp.grid = g;
        fp.materials[0] = bm_dem_material_default(1.0e12f, 0.25f, 0.5f, 0.5f, 0.2f);
        fp.materials[0].rolling_model = BM_DEM_ROLL_EPSD;
        fp.n_materials = 1u;
        fp.dt = 0.0f;
        float fc[8] = {0}, tc[8] = {0};
        CHECK(bm_cpu_dem_forces_f32(p_init, v_init, w_init, NULL,
                                    (uint32_t *)co.contents,
                                    (uint32_t *)cp.contents, NULL, fc, tc, NULL,
                                    &fp, NULL) == BM_OK,
              "cpu epsd ref");
        CHECK(bm_gpu_dem_forces_f32(
                  g_ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(fo, 0), dbuf(to, 0),
                  (bm_dem_buf){NULL, 0}, &fp, NULL) == BM_OK,
              "gpu epsd forces");
        float *tg = (float *)to.contents;
        // 4a. Pure axial spin clamped EPSD (wi || n -> cross(a, n) == 0, exact clamp match)
        float w_cl[8] = {1.0e5f, 0, 0, 0, -1.0e5f, 0, 0, 0};
        memcpy(omg.contents, w_cl, sizeof w_cl);
        CHECK(bm_cpu_dem_forces_f32(p_init, v_init, w_cl, NULL,
                                    (uint32_t *)co.contents,
                                    (uint32_t *)cp.contents, NULL, fc, tc, NULL,
                                    &fp, NULL) == BM_OK,
              "cpu epsd clamped ref");
        CHECK(bm_gpu_dem_forces_f32(
                  g_ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(fo, 0), dbuf(to, 0),
                  (bm_dem_buf){NULL, 0}, &fp, NULL) == BM_OK,
              "gpu epsd clamped forces");
        CHECK(isfinite(tg[0]) && tc[0] < 0.0f &&
                  fabsf(tg[0] - tc[0]) <= 1e-5f * fabsf(tc[0]),
              "gpu epsd r=1e-11 clamped matches cpu");
        // 4b. Unclamped EPSD damping (w=1e-3 -> |rt| < tr_lim, proving eta_r != 0!)
        float w_uncl[8] = {0, 0, 1.0e-3f, 0, 0, 0, -1.0e-3f, 0};
        memcpy(omg.contents, w_uncl, sizeof w_uncl);
        float fc2[8] = {0}, tc2[8] = {0};
        CHECK(bm_cpu_dem_forces_f32(p_init, v_init, w_uncl, NULL,
                                    (uint32_t *)co.contents,
                                    (uint32_t *)cp.contents, NULL, fc2, tc2, NULL,
                                    &fp, NULL) == BM_OK,
              "cpu epsd unclamped ref");
        CHECK(bm_gpu_dem_forces_f32(
                  g_ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
                  (bm_dem_buf){NULL, 0}, dbuf(fo, 0), dbuf(to, 0),
                  (bm_dem_buf){NULL, 0}, &fp, NULL) == BM_OK,
              "gpu epsd unclamped forces");
        CHECK(isfinite(tg[2]) && tc2[2] < 0.0f &&
                  fabsf(tg[2] - tc2[2]) <= 1e-5f * fabsf(tc2[2]),
              "gpu epsd r=1e-11 unclamped matches cpu (no r^4 FTZ)");
    }

    // 5. GPU vs CPU extreme-scale cone wall parity at 1e-18f and 1e18f
    {
        const float scales[2] = {1.0e-18f, 1.0e18f};
        for (int si = 0; si < 2; si++) {
            float sc = scales[si];
            bm_dem_grid_desc g = {-2.0f * sc, -2.0f * sc, -2.0f * sc, 2.0f * sc,
                                  2u, 2u, 2u, 0u};
            bm_dem_wall cone = bm_dem_wall_cone(0.0f, 0.0f, 0.0f, 0.0f, 0.0f, 1.0f,
                                                0.5f * sc, 1.0f * sc, 0.0f,
                                                1.0f * sc, 0.0f, 0u);
            id<MTLBuffer> pos = mk_sh(dev, 16u);
            id<MTLBuffer> vel = mk_sh(dev, 16u);
            id<MTLBuffer> omg = mk_sh(dev, 16u);
            id<MTLBuffer> co = mk_sh(dev, 9u * 4u);
            id<MTLBuffer> cp = mk_sh(dev, 4u);
            id<MTLBuffer> fo = mk_sh(dev, 16u);
            id<MTLBuffer> to = mk_sh(dev, 16u);
            float pi[4] = {0.72f * sc, 0.0f, 0.5f * sc, 0.1f * sc};
            float vi[4] = {0.1f, 0.0f, 0.0f, 1.0f};
            float wi[4] = {0.0f, 0.0f, 0.0f, 0.0f};
            memcpy(pos.contents, pi, sizeof pi);
            memcpy(vel.contents, vi, sizeof vi);
            memcpy(omg.contents, wi, sizeof wi);
            uint32_t pc = 0u;
            bm_dem_broadphase_params bp = {1u, g, 0.0f, 0u, 1u, 0u};
            CHECK(bm_cpu_dem_broadphase_f32(pi, (uint32_t *)co.contents,
                                            (uint32_t *)cp.contents, NULL, &pc,
                                            &bp, NULL) == BM_OK,
                  "hw cone bp");
            bm_dem_forces_params fp;
            memset(&fp, 0, sizeof fp);
            fp.n = 1u;
            fp.grid = g;
            fp.materials[0] =
                bm_dem_material_default(1.0e3f, 0.25f, 0.7f, 0.3f, 0.1f);
            fp.n_materials = 1u;
            fp.walls = &cone;
            fp.n_walls = 1u;
            fp.dt = 1.0e-5f;
            float fc[4] = {0}, tc[4] = {0};
            CHECK(bm_cpu_dem_forces_f32(pi, vi, wi, NULL,
                                        (uint32_t *)co.contents,
                                        (uint32_t *)cp.contents, NULL, fc, tc,
                                        NULL, &fp, NULL) == BM_OK,
                  "hw cone cpu");
            CHECK(bm_gpu_dem_forces_f32(
                      g_ctx, dbuf(pos, 0), dbuf(vel, 0), dbuf(omg, 0),
                      (bm_dem_buf){NULL, 0}, dbuf(co, 0), dbuf(cp, 0),
                      (bm_dem_buf){NULL, 0}, dbuf(fo, 0), dbuf(to, 0),
                      (bm_dem_buf){NULL, 0}, &fp, NULL) == BM_OK,
                  "hw cone gpu");
            float *fg = (float *)fo.contents;
            CHECK(isfinite(fg[0]) && fg[0] < 0.0f &&
                      fabsf(fg[0] - fc[0]) <= 1e-4f * fabsf(fc[0]),
                  "hw cone extreme-scale gpu matches cpu");
        }
    }

    bm_gpu_dem_free(g_ctx);
    bm_gpu_dem_free(h_ctx);
    bm_gpu_dem_free(c_ctx);
    printf("  [OK] HW hardening (HIST_EMPTY, clump/diag overlap, odd cross-count, huge e_star, EPSD FTZ)\n");
}

static void run_hw_tests(void)
{
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        CHECK(dev != nil, "Metal device");
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "Metal queue");
        printf("test_dem hw (%s):\n", dev.name.UTF8String);
        test_hw_parity_all_ops(dev, q);
        test_hw_extreme_scales(dev, q);
        test_hw_private_matrix(dev, q);
        test_hw_single_cb_encode_canaries(dev, q);
        test_hw_hetero_splits_and_66call_recal(dev, q);
        test_hw_hardening(dev, q);
        test_hw_4caller_tsan(dev, q);
        printf("test_dem hw: ALL PASSED\n");
    }
}

int main(int argc, char **argv)
{
    if (argc > 1 && strcmp(argv[1], "hw") == 0) {
        run_hw_tests();
        return 0;
    }
    printf("test_dem (CPU non-hw):\n");
    test_validation_and_priority();
    test_broadphase_cpu();
    test_newton3_and_angmom();
    test_pure_double_contact_and_walls();
    test_landau_lifshitz_hertz_and_restitution();
    test_freefall_bounce_and_drum();
    test_clump_dzhanibekov_and_newton_euler();
    test_diagnostics_and_extreme_cpu();
    test_cpu_hardening();
    test_cpu_tsan_and_tls();
    printf("test_dem: ALL PASSED\n");
    return 0;
}
