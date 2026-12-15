// SPDX-License-Identifier: Apache-2.0
#import <Accelerate/Accelerate.h>
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>
#import <MetalPerformanceShaders/MetalPerformanceShaders.h>
#import <MetalPerformanceShadersGraph/MetalPerformanceShadersGraph.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/nbody.h>

#define TEST_PI 3.14159265358979323846264338327950288

static int g_failures = 0;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL %s:%d: %s\n", __FILE__, __LINE__, #cond);    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t splitmix64(uint64_t *s)
{
    uint64_t z = (*s += 0x9e3779b97f4a7c15ull);
    z = (z ^ (z >> 30)) * 0xbf58476d1ce4e5b9ull;
    z = (z ^ (z >> 27)) * 0x94d049bb133111ebull;
    return z ^ (z >> 31);
}

static double rng_u01(uint64_t *s)
{
    return (double)(splitmix64(s) >> 11) * 0x1.0p-53;
}

static void fill_plummer_f32(bm_nbody_vec4f *p, uint32_t n, uint64_t seed)
{
    uint64_t s = seed;
    for (uint32_t i = 0u; i < n; i++) {
        double u = 0.05 + 0.90 * rng_u01(&s);
        double r = 1.0 / sqrt(pow(u, -2.0 / 3.0) - 1.0);
        if (r > 5.0) r = 5.0 * rng_u01(&s);
        double z = 2.0 * rng_u01(&s) - 1.0;
        double phi = 2.0 * TEST_PI * rng_u01(&s);
        double sq = sqrt(fmax(0.0, 1.0 - z * z));
        double m = (0.5 + rng_u01(&s)) / (double)n;
        p[i] = (bm_nbody_vec4f){(float)(r * sq * cos(phi)),
                                (float)(r * sq * sin(phi)), (float)(r * z),
                                (float)m};
    }
}

static void fill_plummer_f64(bm_nbody_vec4d *p, uint32_t n, uint64_t seed)
{
    uint64_t s = seed;
    for (uint32_t i = 0u; i < n; i++) {
        double u = 0.05 + 0.90 * rng_u01(&s);
        double r = 1.0 / sqrt(pow(u, -2.0 / 3.0) - 1.0);
        if (r > 5.0) r = 5.0 * rng_u01(&s);
        double z = 2.0 * rng_u01(&s) - 1.0;
        double phi = 2.0 * TEST_PI * rng_u01(&s);
        double sq = sqrt(fmax(0.0, 1.0 - z * z));
        double m = (0.5 + rng_u01(&s)) / (double)n;
        p[i] = (bm_nbody_vec4d){r * sq * cos(phi), r * sq * sin(phi), r * z, m};
    }
}

static void fill_lj_lattice_f32(bm_nbody_vec4f *p, uint32_t n, float lx,
                                float ly, float lz, uint64_t seed,
                                int include_unwrapped)
{
    uint64_t s = seed;
    uint32_t side = 1u;
    while (side * side * side < n) {
        side++;
    }
    double dx = (double)lx / (double)side;
    double dy = (double)ly / (double)side;
    double dz = (double)lz / (double)side;
    double jx = fmin(0.10, 0.12 * dx);
    double jy = fmin(0.10, 0.12 * dy);
    double jz = fmin(0.10, 0.12 * dz);
    uint32_t idx = 0u;
    for (uint32_t gz = 0u; gz < side && idx < n; gz++) {
        for (uint32_t gy = 0u; gy < side && idx < n; gy++) {
            for (uint32_t gx = 0u; gx < side && idx < n; gx++) {
                double x = ((double)gx + 0.5) * dx + (2.0 * rng_u01(&s) - 1.0) * jx;
                double y = ((double)gy + 0.5) * dy + (2.0 * rng_u01(&s) - 1.0) * jy;
                double z = ((double)gz + 0.5) * dz + (2.0 * rng_u01(&s) - 1.0) * jz;
                if (include_unwrapped) {
                    if ((idx % 7u) == 0u) x += (double)lx;
                    if ((idx % 11u) == 0u) y -= (double)ly;
                    if ((idx % 13u) == 0u) z += 2.0 * (double)lz;
                }
                p[idx++] = (bm_nbody_vec4f){(float)x, (float)y, (float)z, 1.0f};
            }
        }
    }
}

// ---------------------------------------------------------------------------
// Pure-Double Independent References (Zero Shared Code with Engine)
// ---------------------------------------------------------------------------

static void ref_direct_f32(const bm_nbody_direct_desc *d,
                           const bm_nbody_vec4f *pos, bm_nbody_vec4d *out,
                           double *cond_a, double *cond_p)
{
    double eps2 = (double)(float)d->eps * (double)(float)d->eps;
    double G = (double)(float)d->G;
    for (uint32_t i = 0u; i < d->n; i++) {
        double xi = pos[i].x, yi = pos[i].y, zi = pos[i].z;
        double ax = 0.0, ay = 0.0, az = 0.0, pot = 0.0;
        double ca = 0.0, cp = 0.0;
        for (uint32_t j = 0u; j < d->n; j++) {
            double dx = (double)pos[j].x - xi;
            double dy = (double)pos[j].y - yi;
            double dz = (double)pos[j].z - zi;
            double r2 = dx * dx + dy * dy + dz * dz + eps2;
            double inv_r = 1.0 / sqrt(r2);
            double mj = (double)pos[j].w;
            double s = mj * inv_r * inv_r * inv_r;
            ax += dx * s;
            ay += dy * s;
            az += dz * s;
            ca += fabs(G) * (fabs(dx) + fabs(dy) + fabs(dz)) * fabs(s);
            if (d->compute_potential && j != i) {
                pot += mj * inv_r;
                cp += fabs(G * mj * inv_r);
            }
        }
        out[i] = (bm_nbody_vec4d){G * ax, G * ay, G * az,
                                  d->compute_potential ? (-G * pot) : 0.0};
        if (cond_a) cond_a[i] = ca;
        if (cond_p) cond_p[i] = cp;
    }
}

static void ref_direct_f64(const bm_nbody_direct_desc *d,
                           const bm_nbody_vec4d *pos, bm_nbody_vec4d *out,
                           double *cond_a, double *cond_p)
{
    double eps2 = d->eps * d->eps;
    double G = d->G;
    for (uint32_t i = 0u; i < d->n; i++) {
        double xi = pos[i].x, yi = pos[i].y, zi = pos[i].z;
        double ax = 0.0, ay = 0.0, az = 0.0, pot = 0.0;
        double ca = 0.0, cp = 0.0;
        for (uint32_t j = 0u; j < d->n; j++) {
            double dx = pos[j].x - xi;
            double dy = pos[j].y - yi;
            double dz = pos[j].z - zi;
            double r2 = dx * dx + dy * dy + dz * dz + eps2;
            double inv_r = 1.0 / sqrt(r2);
            double mj = pos[j].w;
            double s = mj * inv_r * inv_r * inv_r;
            ax += dx * s;
            ay += dy * s;
            az += dz * s;
            ca += fabs(G) * (fabs(dx) + fabs(dy) + fabs(dz)) * fabs(s);
            if (d->compute_potential && j != i) {
                pot += mj * inv_r;
                cp += fabs(G * mj * inv_r);
            }
        }
        out[i] = (bm_nbody_vec4d){G * ax, G * ay, G * az,
                                  d->compute_potential ? (-G * pot) : 0.0};
        if (cond_a) cond_a[i] = ca;
        if (cond_p) cond_p[i] = cp;
    }
}

static double ref_wrap_d(double x, double L)
{
    double w = x - L * floor(x / L);
    if (w >= L || w < 0.0) w = 0.0;
    return w;
}

static double ref_min_img_d(double d, double L)
{
    double h = 0.5 * L;
    if (d > h) d -= L;
    else if (d < -h) d += L;
    return d;
}

// Brute-force O(N^2) periodic minimum-image LJ 12-6 reference
static void ref_lj_bruteforce(const bm_nbody_lj_desc *d,
                              const bm_nbody_vec4f *pos, bm_nbody_vec4d *out,
                              bm_nbody_lj_thermo *thermo)
{
    double lx = d->lx, ly = d->ly, lz = d->lz;
    double sig = d->sigma, sig2 = sig * sig;
    double eps = d->eps;
    double rc = (d->r_cut == 0.0f) ? (2.5 * sig) : (double)d->r_cut;
    double rc2 = rc * rc;
    double sr_c = sig / rc;
    double sr6_c = pow(sr_c, 6.0);
    double sr12_c = sr6_c * sr6_c;
    double vc = (d->shift_mode == BM_NBODY_LJ_SHIFT_NONE)
                    ? 0.0
                    : 4.0 * eps * (sr12_c - sr6_c);
    double fc = (d->shift_mode == BM_NBODY_LJ_SHIFT_FORCE)
                    ? 24.0 * eps * (2.0 * sr12_c - sr6_c) / rc
                    : 0.0;

    double *wx = malloc(d->n * sizeof(double));
    double *wy = malloc(d->n * sizeof(double));
    double *wz = malloc(d->n * sizeof(double));
    for (uint32_t i = 0u; i < d->n; i++) {
        wx[i] = ref_wrap_d((double)pos[i].x, lx);
        wy[i] = ref_wrap_d((double)pos[i].y, ly);
        wz[i] = ref_wrap_d((double)pos[i].z, lz);
    }

    memset(thermo, 0, sizeof *thermo);
    for (uint32_t i = 0u; i < d->n; i++) {
        double fx = 0.0, fy = 0.0, fz = 0.0, pot = 0.0;
        for (uint32_t j = 0u; j < d->n; j++) {
            if (j == i) continue;
            double dx = ref_min_img_d(wx[i] - wx[j], lx);
            double dy = ref_min_img_d(wy[i] - wy[j], ly);
            double dz = ref_min_img_d(wz[i] - wz[j], lz);
            double r2 = dx * dx + dy * dy + dz * dz;
            if (r2 > 0.0 && r2 < rc2) {
                double r = sqrt(r2);
                double inv_r2 = 1.0 / r2;
                double sr2 = sig2 * inv_r2;
                double sr6 = sr2 * sr2 * sr2;
                double fs = 24.0 * eps * sr6 * (2.0 * sr6 - 1.0) * inv_r2;
                double v = 4.0 * eps * sr6 * (sr6 - 1.0) - vc;
                if (d->shift_mode == BM_NBODY_LJ_SHIFT_FORCE) {
                    fs -= fc / r;
                    v += fc * (r - rc);
                }
                double lfx = fs * dx, lfy = fs * dy, lfz = fs * dz;
                fx += lfx;
                fy += lfy;
                fz += lfz;
                pot += v;
                thermo->virial[0] += 0.5 * dx * lfx;
                thermo->virial[1] += 0.5 * dy * lfy;
                thermo->virial[2] += 0.5 * dz * lfz;
                thermo->virial[3] += 0.5 * dx * lfy;
                thermo->virial[4] += 0.5 * dx * lfz;
                thermo->virial[5] += 0.5 * dy * lfz;
            }
        }
        out[i] = (bm_nbody_vec4d){fx, fy, fz, 0.5 * pot};
        thermo->potential_energy += 0.5 * pot;
    }
    free(wx);
    free(wy);
    free(wz);
}

static void ref_kde_bruteforce(const bm_nbody_kde_desc *d,
                               const bm_nbody_vec4f *pos, double *rho_out)
{
    double h = d->h, inv_h2 = 1.0 / (h * h);
    double h3 = h * h * h;
    double norm;
    if (d->kernel == BM_NBODY_KDE_GAUSSIAN) {
        double s = h * sqrt(2.0 * TEST_PI);
        norm = 1.0 / (s * s * s);
    } else if (d->kernel == BM_NBODY_KDE_EPANECHNIKOV) {
        norm = 15.0 / (8.0 * TEST_PI * h3);
    } else {
        norm = 1.0 / (TEST_PI * h3);
    }
    int periodic = (d->lx > 0.0f);
    for (uint32_t i = 0u; i < d->n; i++) {
        double xi = periodic ? ref_wrap_d(pos[i].x, d->lx) : (double)pos[i].x;
        double yi = periodic ? ref_wrap_d(pos[i].y, d->ly) : (double)pos[i].y;
        double zi = periodic ? ref_wrap_d(pos[i].z, d->lz) : (double)pos[i].z;
        double acc = 0.0;
        for (uint32_t j = 0u; j < d->n; j++) {
            double xj =
                periodic ? ref_wrap_d(pos[j].x, d->lx) : (double)pos[j].x;
            double yj =
                periodic ? ref_wrap_d(pos[j].y, d->ly) : (double)pos[j].y;
            double zj =
                periodic ? ref_wrap_d(pos[j].z, d->lz) : (double)pos[j].z;
            double dx = periodic ? ref_min_img_d(xi - xj, d->lx) : (xi - xj);
            double dy = periodic ? ref_min_img_d(yi - yj, d->ly) : (yi - yj);
            double dz = periodic ? ref_min_img_d(zi - zj, d->lz) : (zi - zj);
            double q2 = (dx * dx + dy * dy + dz * dz) * inv_h2;
            double w = 0.0;
            if (d->kernel == BM_NBODY_KDE_GAUSSIAN) {
                w = exp(-0.5 * q2);
            } else if (d->kernel == BM_NBODY_KDE_EPANECHNIKOV) {
                w = (q2 < 1.0) ? (1.0 - q2) : 0.0;
            } else if (q2 < 4.0) {
                double q = sqrt(q2);
                if (q < 1.0) {
                    w = 1.0 - 1.5 * q2 + 0.75 * q2 * q;
                } else {
                    double t = 2.0 - q;
                    w = 0.25 * t * t * t;
                }
            }
            acc += (double)pos[j].w * w;
        }
        rho_out[i] = norm * acc;
    }
}

static void check_direct_f32_parity(const bm_nbody_vec4f *got,
                                    const bm_nbody_vec4d *ref,
                                    const double *cond_a, const double *cond_p,
                                    uint32_t n, uint32_t check_pot)
{
    double u = ldexp(1.0, -24);
    double c_mult = 64.0 * sqrt((double)n + 1.0);
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(isfinite(got[i].x) && isfinite(got[i].y) && isfinite(got[i].z) &&
              isfinite(got[i].w));
        double ta = c_mult * u * (cond_a[i] + 1.0) + 1e-6;
        CHECK(fabs((double)got[i].x - ref[i].x) <= ta);
        CHECK(fabs((double)got[i].y - ref[i].y) <= ta);
        CHECK(fabs((double)got[i].z - ref[i].z) <= ta);
        if (check_pot) {
            double tp = c_mult * u * (cond_p[i] + 1.0) + 1e-6;
            CHECK(fabs((double)got[i].w - ref[i].w) <= tp);
        } else {
            CHECK(got[i].w == 0.0f);
        }
    }
}

// ---------------------------------------------------------------------------
// Non-HW CPU Tests
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    bm_nbody_direct_desc dd = {.n = 16u, .G = 1.0, .eps = 0.05};
    CHECK(bm_nbody_direct_desc_check(NULL) == BM_ERR_ARG);
    CHECK(bm_nbody_direct_desc_check(&dd) == BM_OK);
    dd.n = 0u;
    CHECK(bm_nbody_direct_desc_check(&dd) == BM_ERR_ARG);
    dd.n = 16u;
    dd.eps = 0.0;
    CHECK(bm_nbody_direct_desc_check(&dd) == BM_ERR_ARG);
    dd.eps = -1.0;
    CHECK(bm_nbody_direct_desc_check(&dd) == BM_ERR_ARG);
    dd.eps = NAN;
    CHECK(bm_nbody_direct_desc_check(&dd) == BM_ERR_ARG);
    dd.eps = 0.05;
    dd.G = INFINITY;
    CHECK(bm_nbody_direct_desc_check(&dd) == BM_ERR_ARG);
    dd.G = 1.0;
    dd.compute_potential = 2u;
    CHECK(bm_nbody_direct_desc_check(&dd) == BM_ERR_ARG);

    bm_nbody_verlet_desc vd = {
        .n = 16u, .n_steps = 4u, .G = 1.0, .eps = 0.05, .dt = 0.01};
    CHECK(bm_nbody_verlet_desc_check(&vd) == BM_OK);
    vd.n_steps = 0u;
    CHECK(bm_nbody_verlet_desc_check(&vd) == BM_ERR_ARG);
    vd.n_steps = 4u;
    vd.dt = 0.0;
    CHECK(bm_nbody_verlet_desc_check(&vd) == BM_ERR_ARG);
    vd.dt = -0.01; // Time-reversal allowed
    CHECK(bm_nbody_verlet_desc_check(&vd) == BM_OK);

    bm_nbody_lj_desc ld = {.n = 64u,
                           .lx = 10.0f,
                           .ly = 10.0f,
                           .lz = 10.0f,
                           .sigma = 1.0f,
                           .eps = 1.0f,
                           .r_cut = 2.5f,
                           .shift_mode = BM_NBODY_LJ_SHIFT_FORCE};
    CHECK(bm_nbody_lj_desc_check(&ld) == BM_OK);
    ld.r_cut = 0.0f; // Default 2.5 * sigma
    CHECK(bm_nbody_lj_desc_check(&ld) == BM_OK);
    ld.lx = 4.9f; // < 2 * 2.5
    CHECK(bm_nbody_lj_desc_check(&ld) == BM_ERR_ARG);
    ld.lx = 10.0f;
    ld.shift_mode = (bm_nbody_lj_shift)9;
    CHECK(bm_nbody_lj_desc_check(&ld) == BM_ERR_ARG);

    bm_nbody_lj_verlet_desc lvd = {.lj = ld, .n_steps = 4u, .dt = 0.005f};
    lvd.lj.shift_mode = BM_NBODY_LJ_SHIFT_FORCE;
    CHECK(bm_nbody_lj_verlet_desc_check(&lvd) == BM_OK);
    lvd.skin = -0.1f;
    CHECK(bm_nbody_lj_verlet_desc_check(&lvd) == BM_ERR_ARG);

    bm_nbody_kde_desc kd = {.n = 32u, .h = 1.0f, .kernel = BM_NBODY_KDE_GAUSSIAN};
    CHECK(bm_nbody_kde_desc_check(&kd) == BM_OK);
    kd.lx = 10.0f; // Mixed zero/non-zero box
    CHECK(bm_nbody_kde_desc_check(&kd) == BM_ERR_ARG);
    kd.ly = 10.0f;
    kd.lz = 10.0f; // Periodic Gaussian forbidden
    CHECK(bm_nbody_kde_desc_check(&kd) == BM_ERR_ARG);
    kd.kernel = BM_NBODY_KDE_SPH_CUBIC;
    CHECK(bm_nbody_kde_desc_check(&kd) == BM_OK);
    kd.lx = 3.9f; // < 2 * (2 * h)
    CHECK(bm_nbody_kde_desc_check(&kd) == BM_ERR_ARG);

    // NULL / overlap / thread range rejections
    bm_nbody_vec4f tmp[16] = {0};
    bm_nbody_direct_desc okd = {.n = 16u, .G = 1.0, .eps = 0.1};
    CHECK(bm_cpu_nbody_direct(&okd, NULL, tmp, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_nbody_direct(&okd, tmp, tmp, 0u) == BM_ERR_ARG);
    CHECK(bm_cpu_nbody_direct(&okd, tmp, tmp + 4, BM_NBODY_MAX_THREADS + 1u) ==
          BM_ERR_RANGE);
}

static void test_cpu_direct_f32_and_f64(void)
{
    static const uint32_t k_sizes[] = {1u, 7u, 63u, 257u, 2048u};
    for (size_t s = 0u; s < sizeof k_sizes / sizeof k_sizes[0]; s++) {
        uint32_t n = k_sizes[s];
        bm_nbody_vec4f *pf = malloc(n * sizeof(bm_nbody_vec4f));
        bm_nbody_vec4f *af = malloc(n * sizeof(bm_nbody_vec4f));
        bm_nbody_vec4d *pd = malloc(n * sizeof(bm_nbody_vec4d));
        bm_nbody_vec4d *ad = malloc(n * sizeof(bm_nbody_vec4d));
        bm_nbody_vec4d *rf = malloc(n * sizeof(bm_nbody_vec4d));
        bm_nbody_vec4d *rd = malloc(n * sizeof(bm_nbody_vec4d));
        double *ca = malloc(n * sizeof(double));
        double *cp = malloc(n * sizeof(double));

        fill_plummer_f32(pf, n, 0x1030ull + s);
        fill_plummer_f64(pd, n, 0x2030ull + s);

        for (uint32_t pot = 0u; pot <= 1u; pot++) {
            bm_nbody_direct_desc d = {
                .n = n,
                .G = (s & 1u) ? -1.75 : 2.5, // Test repulsive Coulomb & gravity
                .eps = 0.05,
                .compute_potential = pot,
            };
            ref_direct_f32(&d, pf, rf, ca, cp);
            CHECK(bm_cpu_nbody_direct(&d, pf, af, 0u) == BM_OK);
            check_direct_f32_parity(af, rf, ca, cp, n, pot);

            // Newton's 3rd Law momentum conservation: sum(m_i * a_i) == 0
            double px = 0.0, py = 0.0, pz = 0.0, pmag = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double m = pf[i].w;
                px += m * af[i].x;
                py += m * af[i].y;
                pz += m * af[i].z;
                pmag += fabs(m) * (fabs(af[i].x) + fabs(af[i].y) + fabs(af[i].z));
            }
            CHECK(sqrt(px * px + py * py + pz * pz) <= 1e-5 * (pmag + 1.0));

            // FP64 strict bound=acc_f64
            ref_direct_f64(&d, pd, rd, ca, cp);
            CHECK(bm_cpu_nbody_direct_f64(&d, pd, ad, 0u) == BM_OK);
            double u64 = ldexp(1.0, -53);
            double mult64 = 64.0 * sqrt((double)n + 1.0);
            double dx_m = 0.0, dy_m = 0.0, dz_m = 0.0, dm_mag = 0.0;
            for (uint32_t i = 0u; i < n; i++) {
                double ta = mult64 * u64 * (ca[i] + 1.0) + 1e-14;
                CHECK(fabs(ad[i].x - rd[i].x) <= ta);
                CHECK(fabs(ad[i].y - rd[i].y) <= ta);
                CHECK(fabs(ad[i].z - rd[i].z) <= ta);
                if (pot) {
                    double tp = mult64 * u64 * (cp[i] + 1.0) + 1e-14;
                    CHECK(fabs(ad[i].w - rd[i].w) <= tp);
                } else {
                    CHECK(ad[i].w == 0.0);
                }
                double m = pd[i].w;
                dx_m += m * ad[i].x;
                dy_m += m * ad[i].y;
                dz_m += m * ad[i].z;
                dm_mag += fabs(m) * (fabs(ad[i].x) + fabs(ad[i].y) + fabs(ad[i].z));
            }
            CHECK(sqrt(dx_m * dx_m + dy_m * dy_m + dz_m * dz_m) <=
                  1e-13 * (dm_mag + 1.0));
        }

        // Cross-check FP64 against Accelerate vForce vvrsqrt + vDSP on N=257
        if (n == 257u) {
            bm_nbody_direct_desc d = {
                .n = n, .G = 1.0, .eps = 0.05, .compute_potential = 0u};
            CHECK(bm_cpu_nbody_direct_f64(&d, pd, ad, 0u) == BM_OK);
            double *sx = malloc(n * sizeof(double));
            double *sy = malloc(n * sizeof(double));
            double *sz = malloc(n * sizeof(double));
            double *sm = malloc(n * sizeof(double));
            double *tx = malloc(n * sizeof(double));
            double *ty = malloc(n * sizeof(double));
            double *tz = malloc(n * sizeof(double));
            double *r2 = malloc(n * sizeof(double));
            double *inv = malloc(n * sizeof(double));
            double *w = malloc(n * sizeof(double));
            for (uint32_t i = 0u; i < n; i++) {
                sx[i] = pd[i].x; sy[i] = pd[i].y; sz[i] = pd[i].z; sm[i] = pd[i].w;
            }
            int in_n = (int)n;
            double eps2 = d.eps * d.eps;
            for (uint32_t i = 0u; i < n; i++) {
                double nxi = -sx[i], nyi = -sy[i], nzi = -sz[i];
                vDSP_vsaddD(sx, 1, &nxi, tx, 1, n);
                vDSP_vsaddD(sy, 1, &nyi, ty, 1, n);
                vDSP_vsaddD(sz, 1, &nzi, tz, 1, n);
                vDSP_vsqD(tx, 1, r2, 1, n);
                vDSP_vmaD(ty, 1, ty, 1, r2, 1, r2, 1, n);
                vDSP_vmaD(tz, 1, tz, 1, r2, 1, r2, 1, n);
                vDSP_vsaddD(r2, 1, &eps2, r2, 1, n);
                vvrsqrt(inv, r2, &in_n);
                vDSP_vmulD(inv, 1, inv, 1, w, 1, n);
                vDSP_vmulD(w, 1, inv, 1, w, 1, n);
                vDSP_vmulD(w, 1, sm, 1, w, 1, n);
                double ax = 0.0, ay = 0.0, az = 0.0;
                vDSP_dotprD(tx, 1, w, 1, &ax, n);
                vDSP_dotprD(ty, 1, w, 1, &ay, n);
                vDSP_dotprD(tz, 1, w, 1, &az, n);
                CHECK(fabs(ad[i].x - ax) <= 1e-12 * (fabs(ax) + 1.0));
                CHECK(fabs(ad[i].y - ay) <= 1e-12 * (fabs(ay) + 1.0));
                CHECK(fabs(ad[i].z - az) <= 1e-12 * (fabs(az) + 1.0));
            }
            free(sx); free(sy); free(sz); free(sm);
            free(tx); free(ty); free(tz); free(r2); free(inv); free(w);
        }

        free(pf); free(af); free(pd); free(ad);
        free(rf); free(rd); free(ca); free(cp);
    }
}

static double total_nbody_energy_f64(const bm_nbody_vec4d *pos,
                                     const bm_nbody_vec4d *vel,
                                     const bm_nbody_vec4d *acc_pot, uint32_t n)
{
    double ek = 0.0, ep = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double m = pos[i].w;
        ek += 0.5 * m *
              (vel[i].x * vel[i].x + vel[i].y * vel[i].y + vel[i].z * vel[i].z);
        ep += 0.5 * m * acc_pot[i].w;
    }
    return ek + ep;
}

static double total_nbody_energy_f32(const bm_nbody_vec4f *pos,
                                     const bm_nbody_vec4f *vel,
                                     const bm_nbody_vec4f *acc_pot, uint32_t n)
{
    double ek = 0.0, ep = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        double m = pos[i].w;
        ek += 0.5 * m *
              ((double)vel[i].x * vel[i].x + (double)vel[i].y * vel[i].y +
               (double)vel[i].z * vel[i].z);
        ep += 0.5 * m * (double)acc_pot[i].w;
    }
    return ek + ep;
}

static void test_cpu_verlet_conservation(void)
{
    // 1. 2-body Kepler circular orbit over 100 steps in FP32 and FP64
    bm_nbody_vec4f p2f[2] = {{-0.5f, 0.0f, 0.0f, 1.0f},
                             {0.5f, 0.0f, 0.0f, 1.0f}};
    double eps = 1e-3;
    double r = 1.0;
    double v_circ = sqrt(0.5 * r * r / pow(r * r + eps * eps, 1.5));
    bm_nbody_vec4f v2f[2] = {{0.0f, (float)(-v_circ), 0.0f, 0.0f},
                             {0.0f, (float)(+v_circ), 0.0f, 0.0f}};
    bm_nbody_vec4f a0f[2], pf[2], vf[2], af[2];

    bm_nbody_direct_desc dd = {
        .n = 2u, .G = 1.0, .eps = eps, .compute_potential = 1u};
    CHECK(bm_cpu_nbody_direct(&dd, p2f, a0f, 0u) == BM_OK);
    double e0_f32 = total_nbody_energy_f32(p2f, v2f, a0f, 2u);

    bm_nbody_verlet_desc vd = {.n = 2u,
                               .n_steps = 100u,
                               .G = 1.0,
                               .eps = eps,
                               .dt = 0.005,
                               .compute_potential = 1u};
    CHECK(bm_cpu_nbody_verlet_steps(&vd, p2f, v2f, NULL, pf, vf, af, 0u) ==
          BM_OK);
    double e1_f32 = total_nbody_energy_f32(pf, vf, af, 2u);
    CHECK(fabs(e1_f32 - e0_f32) / fabs(e0_f32) < 1e-4);

    // Chaining 50 + 50 steps with acc_out -> acc_in must match 100 steps
    bm_nbody_vec4f pos50[2], v50[2], a50[2], pos100[2], v100[2], a100[2];
    vd.n_steps = 50u;
    CHECK(bm_cpu_nbody_verlet_steps(&vd, p2f, v2f, NULL, pos50, v50, a50, 0u) ==
          BM_OK);
    CHECK(bm_cpu_nbody_verlet_steps(&vd, pos50, v50, a50, pos100, v100, a100,
                                    0u) == BM_OK);
    for (int i = 0; i < 2; i++) {
        CHECK(fabsf(pos100[i].x - pf[i].x) < 1e-6f);
        CHECK(fabsf(pos100[i].y - pf[i].y) < 1e-6f);
        CHECK(fabsf(v100[i].x - vf[i].x) < 1e-6f);
        CHECK(fabsf(v100[i].y - vf[i].y) < 1e-6f);
    }

    // 2. 64-body bound Plummer cluster over 100 steps in FP64 + momentum &
    // time-reversibility
    uint32_t n = 64u;
    bm_nbody_vec4d *pos0 = malloc(n * sizeof(bm_nbody_vec4d));
    bm_nbody_vec4d *v0 = malloc(n * sizeof(bm_nbody_vec4d));
    bm_nbody_vec4d *a0 = malloc(n * sizeof(bm_nbody_vec4d));
    bm_nbody_vec4d *pos1 = malloc(n * sizeof(bm_nbody_vec4d));
    bm_nbody_vec4d *v1 = malloc(n * sizeof(bm_nbody_vec4d));
    bm_nbody_vec4d *a1 = malloc(n * sizeof(bm_nbody_vec4d));
    fill_plummer_f64(pos0, n, 0x7777ull);
    uint64_t rng = 0x8888ull;
    double mx = 0.0, my = 0.0, mz = 0.0, mtot = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        v0[i] = (bm_nbody_vec4d){0.2 * (rng_u01(&rng) - 0.5),
                                 0.2 * (rng_u01(&rng) - 0.5),
                                 0.2 * (rng_u01(&rng) - 0.5), 0.0};
        mx += pos0[i].w * v0[i].x;
        my += pos0[i].w * v0[i].y;
        mz += pos0[i].w * v0[i].z;
        mtot += pos0[i].w;
    }
    for (uint32_t i = 0u; i < n; i++) {
        v0[i].x -= mx / mtot;
        v0[i].y -= my / mtot;
        v0[i].z -= mz / mtot;
    }

    bm_nbody_direct_desc dd64 = {
        .n = n, .G = 1.0, .eps = 0.15, .compute_potential = 1u};
    CHECK(bm_cpu_nbody_direct_f64(&dd64, pos0, a0, 0u) == BM_OK);
    double e0_64 = total_nbody_energy_f64(pos0, v0, a0, n);

    bm_nbody_verlet_desc vd64 = {.n = n,
                                 .n_steps = 100u,
                                 .G = 1.0,
                                 .eps = 0.15,
                                 .dt = 0.002,
                                 .compute_potential = 1u};
    CHECK(bm_cpu_nbody_verlet_steps_f64(&vd64, pos0, v0, NULL, pos1, v1, a1,
                                        0u) == BM_OK);
    double e1_64 = total_nbody_energy_f64(pos1, v1, a1, n);
    CHECK(fabs(e1_64 - e0_64) / fabs(e0_64) < 1e-5);

    // Exact linear momentum conservation
    double px1 = 0.0, py1 = 0.0, pz1 = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        px1 += pos1[i].w * v1[i].x;
        py1 += pos1[i].w * v1[i].y;
        pz1 += pos1[i].w * v1[i].z;
    }
    CHECK(sqrt(px1 * px1 + py1 * py1 + pz1 * pz1) < 1e-13);

    // Time-reversibility: integrate -dt for 100 steps in-place -> recover pos0, v0
    vd64.dt = -0.002;
    CHECK(bm_cpu_nbody_verlet_steps_f64(&vd64, pos1, v1, a1, pos1, v1, a1,
                                        0u) == BM_OK);
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(fabs(pos1[i].x - pos0[i].x) < 1e-12);
        CHECK(fabs(pos1[i].y - pos0[i].y) < 1e-12);
        CHECK(fabs(pos1[i].z - pos0[i].z) < 1e-12);
        CHECK(fabs(v1[i].x - v0[i].x) < 1e-12);
        CHECK(fabs(v1[i].y - v0[i].y) < 1e-12);
        CHECK(fabs(v1[i].z - v0[i].z) < 1e-12);
    }

    free(pos0); free(v0); free(a0); free(pos1); free(v1); free(a1);
}

static void test_cpu_lj_and_md(void)
{
    // Test all 3 shift modes, tiny 2-cell boxes (nx=2), general boxes, and
    // unwrapped boundary-wrapping particles against brute-force O(N^2) double ref
    struct {
        uint32_t n;
        float lx, ly, lz;
        bm_nbody_lj_shift shift;
        int unwrapped;
    } cases[] = {
        {1u, 6.0f, 6.0f, 6.0f, BM_NBODY_LJ_SHIFT_FORCE, 0},
        {32u, 5.2f, 5.2f, 5.2f, BM_NBODY_LJ_SHIFT_FORCE, 1}, // nx=2 tiny box!
        {125u, 7.0f, 8.0f, 9.0f, BM_NBODY_LJ_SHIFT_NONE, 1},
        {257u, 8.5f, 8.5f, 8.5f, BM_NBODY_LJ_SHIFT_POTENTIAL, 1},
        {512u, 9.2f, 10.5f, 11.1f, BM_NBODY_LJ_SHIFT_FORCE, 1},
    };

    for (size_t c = 0u; c < sizeof cases / sizeof cases[0]; c++) {
        uint32_t n = cases[c].n;
        bm_nbody_lj_desc ld = {.n = n,
                               .lx = cases[c].lx,
                               .ly = cases[c].ly,
                               .lz = cases[c].lz,
                               .sigma = 1.0f,
                               .eps = 1.0f,
                               .r_cut = 2.5f,
                               .shift_mode = cases[c].shift};
        bm_nbody_vec4f *pos = malloc(n * sizeof(bm_nbody_vec4f));
        bm_nbody_vec4f *got = malloc(n * sizeof(bm_nbody_vec4f));
        bm_nbody_vec4d *ref = malloc(n * sizeof(bm_nbody_vec4d));
        fill_lj_lattice_f32(pos, n, ld.lx, ld.ly, ld.lz, 0x3100ull + c,
                            cases[c].unwrapped);

        bm_nbody_lj_thermo th_got = {0}, th_ref = {0};
        ref_lj_bruteforce(&ld, pos, ref, &th_ref);
        CHECK(bm_cpu_nbody_lj_forces(&ld, pos, got, &th_got, 0u) == BM_OK);

        double fsum_x = 0.0, fsum_y = 0.0, fsum_z = 0.0, fmag = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            double mag = fabs(ref[i].x) + fabs(ref[i].y) + fabs(ref[i].z) + 1.0;
            double tol = 5e-5 * mag + 1e-4;
            CHECK(fabs((double)got[i].x - ref[i].x) <= tol);
            CHECK(fabs((double)got[i].y - ref[i].y) <= tol);
            CHECK(fabs((double)got[i].z - ref[i].z) <= tol);
            CHECK(fabs((double)got[i].w - ref[i].w) <=
                  5e-5 * (fabs(ref[i].w) + 1.0) + 1e-4);
            fsum_x += got[i].x;
            fsum_y += got[i].y;
            fsum_z += got[i].z;
            fmag += fabs(got[i].x) + fabs(got[i].y) + fabs(got[i].z);
        }
        CHECK(sqrt(fsum_x * fsum_x + fsum_y * fsum_y + fsum_z * fsum_z) <=
              2e-5 * (fmag + 1.0));
        CHECK(fabs(th_got.potential_energy - th_ref.potential_energy) <=
              5e-5 * (fabs(th_ref.potential_energy) + 1.0) + 1e-3);
        for (int k = 0; k < 6; k++) {
            CHECK(fabs(th_got.virial[k] - th_ref.virial[k]) <=
                  5e-5 * (fabs(th_ref.virial[k]) + 1.0) + 1e-3);
        }
        free(pos); free(got); free(ref);
    }

    // Multi-step LJ Velocity-Verlet energy conservation & skin=0 vs skin=0.35
    // exact parity
    uint32_t n = 216u;
    bm_nbody_lj_verlet_desc lvd = {
        .lj = {.n = n,
               .lx = 8.0f,
               .ly = 8.0f,
               .lz = 8.0f,
               .sigma = 1.0f,
               .eps = 1.0f,
               .r_cut = 2.5f,
               .shift_mode = BM_NBODY_LJ_SHIFT_FORCE},
        .n_steps = 40u,
        .dt = 0.002f,
        .skin = 0.0f,
    };
    bm_nbody_vec4f *pos0 = malloc(n * sizeof(bm_nbody_vec4f));
    bm_nbody_vec4f *v0 = malloc(n * sizeof(bm_nbody_vec4f));
    bm_nbody_vec4f *f0 = malloc(n * sizeof(bm_nbody_vec4f));
    bm_nbody_vec4f *pa = malloc(n * sizeof(bm_nbody_vec4f));
    bm_nbody_vec4f *va = malloc(n * sizeof(bm_nbody_vec4f));
    bm_nbody_vec4f *fa = malloc(n * sizeof(bm_nbody_vec4f));
    bm_nbody_vec4f *pb = malloc(n * sizeof(bm_nbody_vec4f));
    bm_nbody_vec4f *vb = malloc(n * sizeof(bm_nbody_vec4f));
    bm_nbody_vec4f *fb = malloc(n * sizeof(bm_nbody_vec4f));
    fill_lj_lattice_f32(pos0, n, 8.0f, 8.0f, 8.0f, 0x4242ull, 0);
    uint64_t rng = 0x5353ull;
    for (uint32_t i = 0u; i < n; i++) {
        v0[i] = (bm_nbody_vec4f){(float)(rng_u01(&rng) - 0.5),
                                 (float)(rng_u01(&rng) - 0.5),
                                 (float)(rng_u01(&rng) - 0.5), 0.0f};
    }

    bm_nbody_lj_thermo th0 = {0}, tha = {0}, thb = {0};
    CHECK(bm_cpu_nbody_lj_forces(&lvd.lj, pos0, f0, &th0, 0u) == BM_OK);
    double ek0 = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        ek0 += 0.5 * ((double)v0[i].x * v0[i].x + (double)v0[i].y * v0[i].y +
                      (double)v0[i].z * v0[i].z);
    }
    double e0 = ek0 + th0.potential_energy;

    CHECK(bm_cpu_nbody_lj_verlet_steps(&lvd, pos0, v0, NULL, pa, va, fa, &tha,
                                       0u) == BM_OK);
    lvd.skin = 0.35f;
    CHECK(bm_cpu_nbody_lj_verlet_steps(&lvd, pos0, v0, NULL, pb, vb, fb, &thb,
                                       0u) == BM_OK);

    double eka = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        eka += 0.5 * ((double)va[i].x * va[i].x + (double)va[i].y * va[i].y +
                      (double)va[i].z * va[i].z);
        CHECK(fabsf(pa[i].x - pb[i].x) < 1e-4f);
        CHECK(fabsf(pa[i].y - pb[i].y) < 1e-4f);
        CHECK(fabsf(pa[i].z - pb[i].z) < 1e-4f);
        CHECK(fabsf(va[i].x - vb[i].x) < 1e-4f);
        CHECK(fabsf(va[i].y - vb[i].y) < 1e-4f);
        CHECK(fabsf(va[i].z - vb[i].z) < 1e-4f);
    }
    double ea = eka + tha.potential_energy;
    CHECK(fabs(ea - e0) / (fabs(e0) + 1.0) < 5e-4);

    free(pos0); free(v0); free(f0);
    free(pa); free(va); free(fa);
    free(pb); free(vb); free(fb);
}

static void test_cpu_kde(void)
{
    static const uint32_t k_ns[] = {1u, 7u, 63u, 257u};
    for (size_t s = 0u; s < sizeof k_ns / sizeof k_ns[0]; s++) {
        uint32_t n = k_ns[s];
        bm_nbody_vec4f *pos = malloc(n * sizeof(bm_nbody_vec4f));
        float *got = malloc(n * sizeof(float));
        double *ref = malloc(n * sizeof(double));
        fill_plummer_f32(pos, n, 0x6100ull + s);
        for (uint32_t i = 0u; i < n; i++) {
            pos[i].w = 1.0f;
        }
        for (int k = 0; k <= 2; k++) {
            bm_nbody_kde_desc kd = {
                .n = n, .h = 0.8f, .kernel = (bm_nbody_kde_kernel)k};
            ref_kde_bruteforce(&kd, pos, ref);
            CHECK(bm_cpu_nbody_kde(&kd, pos, got, 0u) == BM_OK);
            for (uint32_t i = 0u; i < n; i++) {
                CHECK(fabs((double)got[i] - ref[i]) <=
                      2e-5 * (fabs(ref[i]) + 1.0));
            }
        }
        // Periodic Epanechnikov & SPH Cubic
        fill_lj_lattice_f32(pos, n, 8.0f, 8.0f, 8.0f, 0x6200ull + s, 1);
        for (int k = 1; k <= 2; k++) {
            bm_nbody_kde_desc kd = {.n = n,
                                    .h = 1.2f,
                                    .kernel = (bm_nbody_kde_kernel)k,
                                    .lx = 8.0f,
                                    .ly = 8.0f,
                                    .lz = 8.0f};
            ref_kde_bruteforce(&kd, pos, ref);
            CHECK(bm_cpu_nbody_kde(&kd, pos, got, 0u) == BM_OK);
            for (uint32_t i = 0u; i < n; i++) {
                CHECK(fabs((double)got[i] - ref[i]) <=
                      2e-5 * (fabs(ref[i]) + 1.0));
            }
        }
        free(pos); free(got); free(ref);
    }
}

typedef struct cpu_tsan_arg {
    uint32_t tid;
    int fails;
} cpu_tsan_arg;

static void *cpu_tsan_thread(void *arg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)arg;
    uint32_t n = 128u;
    bm_nbody_vec4f *pos = malloc(n * sizeof(bm_nbody_vec4f));
    bm_nbody_vec4f *vel = calloc(n, sizeof(bm_nbody_vec4f));
    bm_nbody_vec4f *out = malloc(n * sizeof(bm_nbody_vec4f));
    bm_nbody_vec4f *pout = malloc(n * sizeof(bm_nbody_vec4f));
    bm_nbody_vec4f *vout = malloc(n * sizeof(bm_nbody_vec4f));
    float *rho = malloc(n * sizeof(float));
    fill_lj_lattice_f32(pos, n, 8.0f, 8.0f, 8.0f, 0x9000ull + a->tid, 0);

    bm_nbody_direct_desc dd = {
        .n = n, .G = 1.0, .eps = 0.1, .compute_potential = 1u};
    bm_nbody_verlet_desc vd = {.n = n,
                               .n_steps = 4u,
                               .G = 1.0,
                               .eps = 0.1,
                               .dt = 0.005,
                               .compute_potential = 0u};
    bm_nbody_lj_desc ld = {.n = n,
                           .lx = 8.0f,
                           .ly = 8.0f,
                           .lz = 8.0f,
                           .sigma = 1.0f,
                           .eps = 1.0f,
                           .r_cut = 2.5f,
                           .shift_mode = BM_NBODY_LJ_SHIFT_FORCE};
    bm_nbody_kde_desc kd = {
        .n = n, .h = 1.0f, .kernel = BM_NBODY_KDE_SPH_CUBIC};

    for (int it = 0; it < 4; it++) {
        bm_nbody_lj_thermo th = {0};
        if (bm_cpu_nbody_direct(&dd, pos, out, 0u) != BM_OK) a->fails++;
        if (bm_cpu_nbody_verlet_steps(&vd, pos, vel, NULL, pout, vout, NULL,
                                      0u) != BM_OK) {
            a->fails++;
        }
        if (bm_cpu_nbody_lj_forces(&ld, pos, out, &th, 0u) != BM_OK) a->fails++;
        if (bm_cpu_nbody_kde(&kd, pos, rho, 0u) != BM_OK) a->fails++;
    }
    free(pos); free(vel); free(out); free(pout); free(vout); free(rho);
    return NULL;
}

static void test_cpu_concurrency(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (cpu_tsan_arg){.tid = i, .fails = 0};
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_thread, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(args[i].fails == 0);
    }
}

// ---------------------------------------------------------------------------
// Hardware Metal GPU, HETERO, Private Matrix, Canaries, MPSGraph, & TSan Tests
// ---------------------------------------------------------------------------

static int check_canary(const uint8_t *p, size_t len)
{
    for (size_t i = 0u; i < len; i++) {
        if (p[i] != 0xA5u) {
            return 0;
        }
    }
    return 1;
}

static void test_hw_direct_and_hetero(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_nbody *eg = NULL, *eh = NULL, *ea = NULL, *ec = NULL;
    char msg[256] = {0};
    if (bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                            BM_NBODY_GPU, &eg, msg, sizeof msg) != BM_OK) {
        fprintf(stderr, "bm_gpu_nbody_create failed: %s\n", msg);
        CHECK(0);
        return;
    }
    CHECK(bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NBODY_HETERO, &eh, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NBODY_AUTO, &ea, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NBODY_CPU, &ec, msg, sizeof msg) == BM_OK);

    // Split validation
    CHECK(bm_gpu_nbody_set_split(eh, -0.1f) == BM_ERR_ARG);
    CHECK(bm_gpu_nbody_set_split(eh, 1.0f) == BM_ERR_ARG);
    CHECK(bm_gpu_nbody_set_split(eh, NAN) == BM_ERR_ARG);
    CHECK(bm_gpu_nbody_set_split(eh, 0.5f) == BM_OK);
    CHECK(bm_gpu_nbody_set_split(eh, 0.0f) == BM_OK);

    // Test across odd/small/Split-J/t64_r2/t64_r4 tiers + extreme pinned splits
    static const uint32_t k_ns[] = {1u, 7u, 13u, 63u, 257u, 2048u, 4096u};
    for (size_t s = 0u; s < sizeof k_ns / sizeof k_ns[0]; s++) {
        uint32_t n = k_ns[s];
        size_t bytes = (size_t)n * sizeof(bm_nbody_vec4f);
        id<MTLBuffer> pb =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> ab =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        fill_plummer_f32((bm_nbody_vec4f *)pb.contents, n, 0xA100ull + s);

        bm_nbody_vec4d *ref = malloc(n * sizeof(bm_nbody_vec4d));
        double *ca = malloc(n * sizeof(double));
        double *cp = malloc(n * sizeof(double));

        for (uint32_t pot = 0u; pot <= 1u; pot++) {
            bm_nbody_direct_desc d = {
                .n = n, .G = 1.5, .eps = 0.05, .compute_potential = pot};
            ref_direct_f32(&d, (const bm_nbody_vec4f *)pb.contents, ref, ca, cp);

            double gns = 0.0;
            memset(ab.contents, 0, bytes);
            CHECK(bm_gpu_nbody_direct(eg, &d, (__bridge void *)pb,
                                      (__bridge void *)ab, &gns) == BM_OK);
            CHECK(gns > 0.0);
            check_direct_f32_parity((const bm_nbody_vec4f *)ab.contents, ref,
                                    ca, cp, n, pot);

            // HETERO auto + extreme pinned splits (0.01 / 0.99 cache-line safety!)
            static const float k_splits[] = {0.0f, 0.01f, 0.50f, 0.99f};
            for (size_t sp = 0u; sp < 4u; sp++) {
                CHECK(bm_gpu_nbody_set_split(eh, k_splits[sp]) == BM_OK);
                memset(ab.contents, 0, bytes);
                CHECK(bm_gpu_nbody_direct(eh, &d, (__bridge void *)pb,
                                          (__bridge void *)ab, NULL) == BM_OK);
                check_direct_f32_parity((const bm_nbody_vec4f *)ab.contents,
                                        ref, ca, cp, n, pot);
            }
            CHECK(bm_gpu_nbody_set_split(eh, 0.0f) == BM_OK);

            // AUTO and CPU modes
            memset(ab.contents, 0, bytes);
            CHECK(bm_gpu_nbody_direct(ea, &d, (__bridge void *)pb,
                                      (__bridge void *)ab, NULL) == BM_OK);
            check_direct_f32_parity((const bm_nbody_vec4f *)ab.contents, ref,
                                    ca, cp, n, pot);
            memset(ab.contents, 0, bytes);
            CHECK(bm_gpu_nbody_direct(ec, &d, (__bridge void *)pb,
                                      (__bridge void *)ab, &gns) == BM_OK);
            CHECK(gns == 0.0);
            check_direct_f32_parity((const bm_nbody_vec4f *)ab.contents, ref,
                                    ca, cp, n, pot);
        }
        free(ref); free(ca); free(cp);
    }

    // Exercise t64_r4 tier (N=16384) against CPU NEON parity
    {
        uint32_t n = 16384u;
        size_t bytes = (size_t)n * sizeof(bm_nbody_vec4f);
        id<MTLBuffer> pb =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> ag =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> ah =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        bm_nbody_vec4f *ac = malloc(bytes);
        fill_plummer_f32((bm_nbody_vec4f *)pb.contents, n, 0xB16384ull);
        bm_nbody_direct_desc d = {
            .n = n, .G = 1.0, .eps = 0.05, .compute_potential = 0u};
        CHECK(bm_cpu_nbody_direct(&d, (const bm_nbody_vec4f *)pb.contents, ac,
                                  0u) == BM_OK);
        CHECK(bm_gpu_nbody_direct(eg, &d, (__bridge void *)pb,
                                  (__bridge void *)ag, NULL) == BM_OK);
        // Run 8 calls on HETERO to exercise cal_wait calls 0..5 -> steady-state
        // MTLSharedEvent spin-wait calls 6..7.
        for (int it = 0; it < 8; it++) {
            CHECK(bm_gpu_nbody_direct(eh, &d, (__bridge void *)pb,
                                      (__bridge void *)ah, NULL) == BM_OK);
        }
        const bm_nbody_vec4f *gp = (const bm_nbody_vec4f *)ag.contents;
        const bm_nbody_vec4f *hp = (const bm_nbody_vec4f *)ah.contents;
        for (uint32_t i = 0u; i < n; i++) {
            float scale = fabsf(ac[i].x) + fabsf(ac[i].y) + fabsf(ac[i].z) + 1.0f;
            CHECK(fabsf(gp[i].x - ac[i].x) <= 2e-4f * scale);
            CHECK(fabsf(gp[i].y - ac[i].y) <= 2e-4f * scale);
            CHECK(fabsf(gp[i].z - ac[i].z) <= 2e-4f * scale);
            CHECK(fabsf(hp[i].x - ac[i].x) <= 2e-4f * scale);
            CHECK(fabsf(hp[i].y - ac[i].y) <= 2e-4f * scale);
            CHECK(fabsf(hp[i].z - ac[i].z) <= 2e-4f * scale);
        }
        free(ac);
    }

    bm_gpu_nbody_free(eg);
    bm_gpu_nbody_free(eh);
    bm_gpu_nbody_free(ea);
    bm_gpu_nbody_free(ec);
}

static void test_hw_verlet_lj_kde(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_nbody *eg = NULL, *eh = NULL;
    CHECK(bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NBODY_GPU, &eg, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NBODY_HETERO, &eh, NULL, 0u) == BM_OK);

    // 1. 100-step GPU Kepler Velocity-Verlet energy conservation + HETERO parity
    {
        uint32_t n = 64u;
        size_t bytes = (size_t)n * sizeof(bm_nbody_vec4f);
        id<MTLBuffer> pi =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> vi =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> po =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> vo =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> ao =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        fill_plummer_f32((bm_nbody_vec4f *)pi.contents, n, 0xC001ull);
        uint64_t rng = 0xC002ull;
        bm_nbody_vec4f *vip = (bm_nbody_vec4f *)vi.contents;
        for (uint32_t i = 0u; i < n; i++) {
            vip[i] = (bm_nbody_vec4f){(float)(0.2 * (rng_u01(&rng) - 0.5)),
                                      (float)(0.2 * (rng_u01(&rng) - 0.5)),
                                      (float)(0.2 * (rng_u01(&rng) - 0.5)),
                                      0.0f};
        }
        bm_nbody_vec4f *a0 = malloc(bytes);
        bm_nbody_vec4f *pc = malloc(bytes);
        bm_nbody_vec4f *vc = malloc(bytes);
        bm_nbody_vec4f *ac = malloc(bytes);

        bm_nbody_direct_desc dd = {
            .n = n, .G = 1.0, .eps = 0.15, .compute_potential = 1u};
        CHECK(bm_cpu_nbody_direct(&dd, (const bm_nbody_vec4f *)pi.contents, a0,
                                  0u) == BM_OK);
        double e0 = total_nbody_energy_f32((const bm_nbody_vec4f *)pi.contents,
                                           vip, a0, n);

        bm_nbody_verlet_desc vd = {.n = n,
                                   .n_steps = 100u,
                                   .G = 1.0,
                                   .eps = 0.15,
                                   .dt = 0.002,
                                   .compute_potential = 1u};
        CHECK(bm_cpu_nbody_verlet_steps(&vd, (const bm_nbody_vec4f *)pi.contents,
                                        vip, NULL, pc, vc, ac, 0u) == BM_OK);
        CHECK(bm_gpu_nbody_verlet_steps(
                  eg, &vd, (__bridge void *)pi, (__bridge void *)vi, NULL,
                  (__bridge void *)po, (__bridge void *)vo, (__bridge void *)ao,
                  NULL) == BM_OK);
        double e1 = total_nbody_energy_f32((const bm_nbody_vec4f *)po.contents,
                                           (const bm_nbody_vec4f *)vo.contents,
                                           (const bm_nbody_vec4f *)ao.contents,
                                           n);
        CHECK(fabs(e1 - e0) / fabs(e0) < 1e-4);

        const bm_nbody_vec4f *pop = (const bm_nbody_vec4f *)po.contents;
        const bm_nbody_vec4f *vop = (const bm_nbody_vec4f *)vo.contents;
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(fabsf(pop[i].x - pc[i].x) < 1e-4f);
            CHECK(fabsf(pop[i].y - pc[i].y) < 1e-4f);
            CHECK(fabsf(pop[i].z - pc[i].z) < 1e-4f);
            CHECK(fabsf(vop[i].x - vc[i].x) < 1e-4f);
            CHECK(fabsf(vop[i].y - vc[i].y) < 1e-4f);
            CHECK(fabsf(vop[i].z - vc[i].z) < 1e-4f);
        }

        // HETERO Verlet parity + in-place GPU Verlet
        vd.n_steps = 10u;
        CHECK(bm_cpu_nbody_verlet_steps(&vd, (const bm_nbody_vec4f *)pi.contents,
                                        vip, NULL, pc, vc, ac, 0u) == BM_OK);
        CHECK(bm_gpu_nbody_verlet_steps(
                  eh, &vd, (__bridge void *)pi, (__bridge void *)vi, NULL,
                  (__bridge void *)po, (__bridge void *)vo, (__bridge void *)ao,
                  NULL) == BM_OK);
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(fabsf(pop[i].x - pc[i].x) < 1e-4f);
            CHECK(fabsf(vop[i].x - vc[i].x) < 1e-4f);
        }

        // In-place GPU Verlet
        memcpy(po.contents, pi.contents, bytes);
        memcpy(vo.contents, vi.contents, bytes);
        CHECK(bm_gpu_nbody_verlet_steps(
                  eg, &vd, (__bridge void *)po, (__bridge void *)vo, NULL,
                  (__bridge void *)po, (__bridge void *)vo, NULL, NULL) == BM_OK);
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(fabsf(pop[i].x - pc[i].x) < 1e-4f);
            CHECK(fabsf(vop[i].x - vc[i].x) < 1e-4f);
        }

        free(a0); free(pc); free(vc); free(ac);
    }

    // 2. Periodic LJ 12-6 GPU & HETERO parity vs brute-force O(N^2) double ref
    {
        uint32_t n = 512u;
        size_t bytes = (size_t)n * sizeof(bm_nbody_vec4f);
        bm_nbody_lj_desc ld = {.n = n,
                               .lx = 9.0f,
                               .ly = 9.5f,
                               .lz = 10.2f,
                               .sigma = 1.0f,
                               .eps = 1.0f,
                               .r_cut = 2.5f,
                               .shift_mode = BM_NBODY_LJ_SHIFT_FORCE};
        id<MTLBuffer> pb =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> fb =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        fill_lj_lattice_f32((bm_nbody_vec4f *)pb.contents, n, ld.lx, ld.ly,
                            ld.lz, 0xD100ull, 1);

        bm_nbody_vec4d *ref = malloc(n * sizeof(bm_nbody_vec4d));
        bm_nbody_lj_thermo th_ref = {0}, th_g = {0}, th_h = {0};
        ref_lj_bruteforce(&ld, (const bm_nbody_vec4f *)pb.contents, ref,
                          &th_ref);

        CHECK(bm_gpu_nbody_lj_forces(eg, &ld, (__bridge void *)pb,
                                     (__bridge void *)fb, &th_g, NULL) == BM_OK);
        const bm_nbody_vec4f *gp = (const bm_nbody_vec4f *)fb.contents;
        for (uint32_t i = 0u; i < n; i++) {
            double mag = fabs(ref[i].x) + fabs(ref[i].y) + fabs(ref[i].z) + 1.0;
            double tol = 5e-5 * mag + 1e-4;
            CHECK(fabs((double)gp[i].x - ref[i].x) <= tol);
            CHECK(fabs((double)gp[i].y - ref[i].y) <= tol);
            CHECK(fabs((double)gp[i].z - ref[i].z) <= tol);
            CHECK(fabs((double)gp[i].w - ref[i].w) <=
                  5e-5 * (fabs(ref[i].w) + 1.0) + 1e-4);
        }
        CHECK(fabs(th_g.potential_energy - th_ref.potential_energy) <=
              5e-5 * (fabs(th_ref.potential_energy) + 1.0) + 1e-3);
        for (int k = 0; k < 6; k++) {
            CHECK(fabs(th_g.virial[k] - th_ref.virial[k]) <=
                  5e-5 * (fabs(th_ref.virial[k]) + 1.0) + 1e-3);
        }

        // HETERO LJ across auto + extreme pinned splits (0.01 / 0.99)
        static const float k_sp[] = {0.0f, 0.01f, 0.50f, 0.99f};
        for (size_t sp = 0u; sp < 4u; sp++) {
            CHECK(bm_gpu_nbody_set_split(eh, k_sp[sp]) == BM_OK);
            memset(fb.contents, 0, bytes);
            CHECK(bm_gpu_nbody_lj_forces(eh, &ld, (__bridge void *)pb,
                                         (__bridge void *)fb, &th_h, NULL) ==
                  BM_OK);
            for (uint32_t i = 0u; i < n; i++) {
                double mag =
                    fabs(ref[i].x) + fabs(ref[i].y) + fabs(ref[i].z) + 1.0;
                double tol = 5e-5 * mag + 1e-4;
                CHECK(fabs((double)gp[i].x - ref[i].x) <= tol);
                CHECK(fabs((double)gp[i].y - ref[i].y) <= tol);
                CHECK(fabs((double)gp[i].z - ref[i].z) <= tol);
            }
            CHECK(fabs(th_h.potential_energy - th_ref.potential_energy) <=
                  5e-5 * (fabs(th_ref.potential_energy) + 1.0) + 1e-3);
        }
        CHECK(bm_gpu_nbody_set_split(eh, 0.0f) == BM_OK);

        // Odd-N (523) HETERO LJ: extreme pinned splits (0.01/0.99) + 8-call
        // steady-state loop exercising cal_wait==0 two-CB MTLSharedEvent spin.
        {
            uint32_t on = 523u;
            size_t obytes = (size_t)on * sizeof(bm_nbody_vec4f);
            bm_nbody_lj_desc old = ld;
            old.n = on;
            id<MTLBuffer> opb =
                [dev newBufferWithLength:obytes
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> ofb =
                [dev newBufferWithLength:obytes
                                 options:MTLResourceStorageModeShared];
            fill_lj_lattice_f32((bm_nbody_vec4f *)opb.contents, on, old.lx,
                                old.ly, old.lz, 0xD1523ull, 1);
            bm_nbody_vec4d *oref = malloc(on * sizeof(bm_nbody_vec4d));
            bm_nbody_lj_thermo oth_ref = {0}, oth_h = {0};
            ref_lj_bruteforce(&old, (const bm_nbody_vec4f *)opb.contents, oref,
                              &oth_ref);
            static const float k_osp[] = {0.01f, 0.99f};
            const bm_nbody_vec4f *ogp = (const bm_nbody_vec4f *)ofb.contents;
            for (size_t sp = 0u; sp < 2u; sp++) {
                CHECK(bm_gpu_nbody_set_split(eh, k_osp[sp]) == BM_OK);
                memset(ofb.contents, 0, obytes);
                CHECK(bm_gpu_nbody_lj_forces(eh, &old, (__bridge void *)opb,
                                             (__bridge void *)ofb, &oth_h,
                                             NULL) == BM_OK);
                for (uint32_t i = 0u; i < on; i++) {
                    double mag = fabs(oref[i].x) + fabs(oref[i].y) +
                                 fabs(oref[i].z) + 1.0;
                    double tol = 5e-5 * mag + 1e-4;
                    CHECK(fabs((double)ogp[i].x - oref[i].x) <= tol);
                    CHECK(fabs((double)ogp[i].y - oref[i].y) <= tol);
                    CHECK(fabs((double)ogp[i].z - oref[i].z) <= tol);
                }
            }
            CHECK(bm_gpu_nbody_set_split(eh, 0.0f) == BM_OK);
            free(oref);

            // Odd N=16397 (>= 16384 HETERO threshold) over 8 calls: exercises
            // cal_wait calls 0..5 -> steady-state two-CB spin-wait calls 6..7.
            uint32_t ln = 16397u;
            size_t lbytes = (size_t)ln * sizeof(bm_nbody_vec4f);
            float lbox = (float)cbrt((double)ln / 0.80);
            bm_nbody_lj_desc lld = {.n = ln,
                                    .lx = lbox,
                                    .ly = lbox,
                                    .lz = lbox,
                                    .sigma = 1.0f,
                                    .eps = 1.0f,
                                    .r_cut = 2.5f,
                                    .shift_mode = BM_NBODY_LJ_SHIFT_FORCE};
            id<MTLBuffer> lpb =
                [dev newBufferWithLength:lbytes
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> lfb =
                [dev newBufferWithLength:lbytes
                                 options:MTLResourceStorageModeShared];
            bm_nbody_vec4f *lcpu = malloc(lbytes);
            fill_lj_lattice_f32((bm_nbody_vec4f *)lpb.contents, ln, lbox, lbox,
                                lbox, 0xD16397ull, 1);
            bm_nbody_lj_thermo lth_c = {0}, lth_h = {0};
            CHECK(bm_cpu_nbody_lj_forces(&lld,
                                         (const bm_nbody_vec4f *)lpb.contents,
                                         lcpu, &lth_c, 0u) == BM_OK);
            for (int it = 0; it < 8; it++) {
                CHECK(bm_gpu_nbody_lj_forces(eh, &lld, (__bridge void *)lpb,
                                             (__bridge void *)lfb, &lth_h,
                                             NULL) == BM_OK);
            }
            const bm_nbody_vec4f *lgp = (const bm_nbody_vec4f *)lfb.contents;
            for (uint32_t i = 0u; i < ln; i++) {
                float mag = fabsf(lcpu[i].x) + fabsf(lcpu[i].y) +
                            fabsf(lcpu[i].z) + 1.0f;
                float tol = 1e-4f * mag + 2e-4f;
                CHECK(fabsf(lgp[i].x - lcpu[i].x) <= tol);
                CHECK(fabsf(lgp[i].y - lcpu[i].y) <= tol);
                CHECK(fabsf(lgp[i].z - lcpu[i].z) <= tol);
            }
            CHECK(fabs(lth_h.potential_energy - lth_c.potential_energy) <=
                  2e-4 * (fabs(lth_c.potential_energy) + 1.0) + 1e-1);
            free(lcpu);
        }

        // Multi-step GPU LJ Velocity-Verlet (skin=0.35) vs CPU exact parity
        bm_nbody_lj_verlet_desc lvd = {
            .lj = ld, .n_steps = 20u, .dt = 0.002f, .skin = 0.35f};
        id<MTLBuffer> vi =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> po =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> vo =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> fo =
            [dev newBufferWithLength:bytes
                             options:MTLResourceStorageModeShared];
        uint64_t rng = 0xD200ull;
        bm_nbody_vec4f *vip = (bm_nbody_vec4f *)vi.contents;
        for (uint32_t i = 0u; i < n; i++) {
            vip[i] = (bm_nbody_vec4f){(float)(rng_u01(&rng) - 0.5),
                                      (float)(rng_u01(&rng) - 0.5),
                                      (float)(rng_u01(&rng) - 0.5), 0.0f};
        }
        bm_nbody_vec4f *pc = malloc(bytes);
        bm_nbody_vec4f *vc = malloc(bytes);
        bm_nbody_vec4f *fc = malloc(bytes);
        bm_nbody_lj_thermo thc = {0}, thv = {0};
        CHECK(bm_cpu_nbody_lj_verlet_steps(
                  &lvd, (const bm_nbody_vec4f *)pb.contents, vip, NULL, pc, vc,
                  fc, &thc, 0u) == BM_OK);
        CHECK(bm_gpu_nbody_lj_verlet_steps(
                  eg, &lvd, (__bridge void *)pb, (__bridge void *)vi, NULL,
                  (__bridge void *)po, (__bridge void *)vo, (__bridge void *)fo,
                  &thv, NULL) == BM_OK);
        const bm_nbody_vec4f *pop = (const bm_nbody_vec4f *)po.contents;
        const bm_nbody_vec4f *vop = (const bm_nbody_vec4f *)vo.contents;
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(fabsf(pop[i].x - pc[i].x) < 2e-4f);
            CHECK(fabsf(pop[i].y - pc[i].y) < 2e-4f);
            CHECK(fabsf(pop[i].z - pc[i].z) < 2e-4f);
            CHECK(fabsf(vop[i].x - vc[i].x) < 2e-4f);
            CHECK(fabsf(vop[i].y - vc[i].y) < 2e-4f);
            CHECK(fabsf(vop[i].z - vc[i].z) < 2e-4f);
        }
        CHECK(fabs(thv.potential_energy - thc.potential_energy) <=
              2e-4 * (fabs(thc.potential_energy) + 1.0) + 1e-2);

        free(ref); free(pc); free(vc); free(fc);
    }

    // 3. Open and Periodic KDE/SPH GPU & HETERO parity (including odd N=100,
    // pinned_split=0.01/0.99 with 32-float 128B cache-line alignment!)
    {
        uint32_t n = 100u;
        size_t pbytes = (size_t)n * sizeof(bm_nbody_vec4f);
        size_t rbytes = (size_t)n * sizeof(float);
        id<MTLBuffer> pb =
            [dev newBufferWithLength:pbytes
                             options:MTLResourceStorageModeShared];
        id<MTLBuffer> rb =
            [dev newBufferWithLength:rbytes
                             options:MTLResourceStorageModeShared];
        double *ref = malloc(n * sizeof(double));
        fill_lj_lattice_f32((bm_nbody_vec4f *)pb.contents, n, 8.0f, 8.0f, 8.0f,
                            0xE100ull, 1);

        for (int k = 0; k <= 2; k++) {
            bm_nbody_kde_desc kd = {
                .n = n, .h = 1.2f, .kernel = (bm_nbody_kde_kernel)k};
            ref_kde_bruteforce(&kd, (const bm_nbody_vec4f *)pb.contents, ref);
            CHECK(bm_gpu_nbody_kde(eg, &kd, (__bridge void *)pb,
                                   (__bridge void *)rb, NULL) == BM_OK);
            const float *rp = (const float *)rb.contents;
            for (uint32_t i = 0u; i < n; i++) {
                CHECK(fabs((double)rp[i] - ref[i]) <=
                      2e-5 * (fabs(ref[i]) + 1.0));
            }
            CHECK(bm_gpu_nbody_set_split(eh, 0.99f) == BM_OK);
            memset(rb.contents, 0, rbytes);
            CHECK(bm_gpu_nbody_kde(eh, &kd, (__bridge void *)pb,
                                   (__bridge void *)rb, NULL) == BM_OK);
            for (uint32_t i = 0u; i < n; i++) {
                CHECK(fabs((double)rp[i] - ref[i]) <=
                      2e-5 * (fabs(ref[i]) + 1.0));
            }
            CHECK(bm_gpu_nbody_set_split(eh, 0.0f) == BM_OK);
        }
        // Periodic SPH Cubic GPU + HETERO
        bm_nbody_kde_desc pkd = {.n = n,
                                 .h = 1.2f,
                                 .kernel = BM_NBODY_KDE_SPH_CUBIC,
                                 .lx = 8.0f,
                                 .ly = 8.0f,
                                 .lz = 8.0f};
        ref_kde_bruteforce(&pkd, (const bm_nbody_vec4f *)pb.contents, ref);
        CHECK(bm_gpu_nbody_kde(eg, &pkd, (__bridge void *)pb,
                               (__bridge void *)rb, NULL) == BM_OK);
        const float *rp = (const float *)rb.contents;
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(fabs((double)rp[i] - ref[i]) <= 2e-5 * (fabs(ref[i]) + 1.0));
        }
        memset(rb.contents, 0, rbytes);
        CHECK(bm_gpu_nbody_kde(eh, &pkd, (__bridge void *)pb,
                               (__bridge void *)rb, NULL) == BM_OK);
        for (uint32_t i = 0u; i < n; i++) {
            CHECK(fabs((double)rp[i] - ref[i]) <= 2e-5 * (fabs(ref[i]) + 1.0));
        }
        free(ref);
    }

    bm_gpu_nbody_free(eg);
    bm_gpu_nbody_free(eh);
}

static void test_hw_canaries_and_single_cb_chaining(id<MTLDevice> dev,
                                                    id<MTLCommandQueue> q)
{
    bm_gpu_nbody *eg = NULL;
    CHECK(bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NBODY_GPU, &eg, NULL, 0u) == BM_OK);

    const uint32_t n = 97u;
    const size_t pad = 64u;
    const size_t v4b = (size_t)n * sizeof(bm_nbody_vec4f);
    const size_t f1b = (size_t)n * sizeof(float);
    const size_t thb = BM_NBODY_LJ_THERMO_FLOATS * sizeof(float);
    const size_t off16 = 48u; // Non-zero 16-byte aligned offset
    const size_t off4 = 20u;  // Non-zero 4-byte aligned offset

    id<MTLBuffer> pos_b =
        [dev newBufferWithLength:off16 + v4b + pad
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> vel_b =
        [dev newBufferWithLength:off16 + v4b + pad
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> acc_b =
        [dev newBufferWithLength:off16 + v4b + pad
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> vpos_b =
        [dev newBufferWithLength:off16 + v4b + pad
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> vvel_b =
        [dev newBufferWithLength:off16 + v4b + pad
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> ljf_b =
        [dev newBufferWithLength:off16 + v4b + pad
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> th_b =
        [dev newBufferWithLength:off4 + thb + pad
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> rho_b =
        [dev newBufferWithLength:off4 + f1b + pad
                         options:MTLResourceStorageModeShared];

    memset(pos_b.contents, 0xA5, pos_b.length);
    memset(vel_b.contents, 0xA5, vel_b.length);
    memset(acc_b.contents, 0xA5, acc_b.length);
    memset(vpos_b.contents, 0xA5, vpos_b.length);
    memset(vvel_b.contents, 0xA5, vvel_b.length);
    memset(ljf_b.contents, 0xA5, ljf_b.length);
    memset(th_b.contents, 0xA5, th_b.length);
    memset(rho_b.contents, 0xA5, rho_b.length);

    bm_nbody_vec4f *p_in = (bm_nbody_vec4f *)((uint8_t *)pos_b.contents + off16);
    bm_nbody_vec4f *v_in = (bm_nbody_vec4f *)((uint8_t *)vel_b.contents + off16);
    fill_lj_lattice_f32(p_in, n, 8.0f, 8.0f, 8.0f, 0xF100ull, 0);
    memset(v_in, 0, v4b);

    bm_nbody_direct_desc dd = {
        .n = n, .G = 1.0, .eps = 0.1, .compute_potential = 1u};
    bm_nbody_verlet_desc vd = {.n = n,
                               .n_steps = 3u,
                               .G = 1.0,
                               .eps = 0.1,
                               .dt = 0.002,
                               .compute_potential = 0u};
    bm_nbody_lj_desc ld = {.n = n,
                           .lx = 8.0f,
                           .ly = 8.0f,
                           .lz = 8.0f,
                           .sigma = 1.0f,
                           .eps = 1.0f,
                           .r_cut = 2.5f,
                           .shift_mode = BM_NBODY_LJ_SHIFT_FORCE};
    bm_nbody_kde_desc kd = {.n = n,
                            .h = 1.2f,
                            .kernel = BM_NBODY_KDE_SPH_CUBIC,
                            .lx = 8.0f,
                            .ly = 8.0f,
                            .lz = 8.0f};

    // Chain direct -> verlet (consuming direct's acc_b!) -> lj_forces -> kde
    // ALL inside ONE single MTLCommandBuffer!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_nbody_direct_encode(eg, (__bridge void *)cb, &dd,
                                     (__bridge void *)pos_b, off16,
                                     (__bridge void *)acc_b, off16) == BM_OK);
    CHECK(bm_gpu_nbody_verlet_steps_encode(
              eg, (__bridge void *)cb, &vd, (__bridge void *)pos_b, off16,
              (__bridge void *)vel_b, off16, (__bridge void *)acc_b, off16,
              (__bridge void *)vpos_b, off16, (__bridge void *)vvel_b, off16,
              NULL, 0u) == BM_OK);
    CHECK(bm_gpu_nbody_lj_forces_encode(
              eg, (__bridge void *)cb, &ld, (__bridge void *)vpos_b, off16,
              (__bridge void *)ljf_b, off16, (__bridge void *)th_b, off4) ==
          BM_OK);
    CHECK(bm_gpu_nbody_kde_encode(eg, (__bridge void *)cb, &kd,
                                  (__bridge void *)vpos_b, off16,
                                  (__bridge void *)rho_b, off4) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Verify 0xA5 guard bands untouched on every output buffer
    CHECK(check_canary((const uint8_t *)acc_b.contents, off16));
    CHECK(check_canary((const uint8_t *)acc_b.contents + off16 + v4b, pad));
    CHECK(check_canary((const uint8_t *)vpos_b.contents, off16));
    CHECK(check_canary((const uint8_t *)vpos_b.contents + off16 + v4b, pad));
    CHECK(check_canary((const uint8_t *)vvel_b.contents, off16));
    CHECK(check_canary((const uint8_t *)vvel_b.contents + off16 + v4b, pad));
    CHECK(check_canary((const uint8_t *)ljf_b.contents, off16));
    CHECK(check_canary((const uint8_t *)ljf_b.contents + off16 + v4b, pad));
    CHECK(check_canary((const uint8_t *)th_b.contents, off4));
    CHECK(check_canary((const uint8_t *)th_b.contents + off4 + thb, pad));
    CHECK(check_canary((const uint8_t *)rho_b.contents, off4));
    CHECK(check_canary((const uint8_t *)rho_b.contents + off4 + f1b, pad));

    // Verify chained outputs match sequential CPU execution
    bm_nbody_vec4f *c_acc = malloc(v4b);
    bm_nbody_vec4f *c_vp = malloc(v4b);
    bm_nbody_vec4f *c_vv = malloc(v4b);
    bm_nbody_vec4f *c_ljf = malloc(v4b);
    float *c_rho = malloc(f1b);
    bm_nbody_lj_thermo c_th = {0};
    CHECK(bm_cpu_nbody_direct(&dd, p_in, c_acc, 0u) == BM_OK);
    CHECK(bm_cpu_nbody_verlet_steps(&vd, p_in, v_in, c_acc, c_vp, c_vv, NULL,
                                    0u) == BM_OK);
    CHECK(bm_cpu_nbody_lj_forces(&ld, c_vp, c_ljf, &c_th, 0u) == BM_OK);
    CHECK(bm_cpu_nbody_kde(&kd, c_vp, c_rho, 0u) == BM_OK);

    const bm_nbody_vec4f *g_ljf =
        (const bm_nbody_vec4f *)((const uint8_t *)ljf_b.contents + off16);
    const float *g_th = (const float *)((const uint8_t *)th_b.contents + off4);
    const float *g_rho = (const float *)((const uint8_t *)rho_b.contents + off4);
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(fabsf(g_ljf[i].x - c_ljf[i].x) <=
              2e-4f * (fabsf(c_ljf[i].x) + 1.0f));
        CHECK(fabsf(g_rho[i] - c_rho[i]) <= 1e-4f * (fabsf(c_rho[i]) + 1.0f));
    }
    CHECK(fabs((double)g_th[0] - c_th.potential_energy) <=
          5e-4 * (fabs(c_th.potential_energy) + 1.0) + 1e-2);

    // Misaligned offset must return BM_ERR_ARG
    id<MTLCommandBuffer> cb2 = [q commandBuffer];
    CHECK(bm_gpu_nbody_direct_encode(eg, (__bridge void *)cb2, &dd,
                                     (__bridge void *)pos_b, 4u,
                                     (__bridge void *)acc_b, off16) ==
          BM_ERR_ARG);
    CHECK(bm_gpu_nbody_kde_encode(eg, (__bridge void *)cb2, &kd,
                                  (__bridge void *)pos_b, off16,
                                  (__bridge void *)rho_b, 2u) == BM_ERR_ARG);

    free(c_acc); free(c_vp); free(c_vv); free(c_ljf); free(c_rho);
    bm_gpu_nbody_free(eg);
}

static void test_hw_private_buffer_matrix(id<MTLDevice> dev,
                                          id<MTLCommandQueue> q)
{
    bm_gpu_nbody *ec = NULL, *eh = NULL, *eg = NULL, *ea = NULL;
    CHECK(bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NBODY_CPU, &ec, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NBODY_HETERO, &eh, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NBODY_GPU, &eg, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NBODY_AUTO, &ea, NULL, 0u) == BM_OK);

    // Note: allocate >= 32 KiB private buffers too, plus small 1 KiB buffers
    // to verify explicit storageMode == MTLStorageModePrivate check!
    uint32_t n = 64u;
    size_t v4b = (size_t)n * sizeof(bm_nbody_vec4f);
    size_t f1b = (size_t)n * sizeof(float);
    id<MTLBuffer> sh[6], pr[6];
    for (int i = 0; i < 6; i++) {
        sh[i] = [dev newBufferWithLength:v4b
                                 options:MTLResourceStorageModeShared];
        pr[i] = [dev newBufferWithLength:v4b
                                 options:MTLResourceStorageModePrivate];
        memset(sh[i].contents, 0, v4b);
    }
    fill_lj_lattice_f32((bm_nbody_vec4f *)sh[0].contents, n, 8.0f, 8.0f, 8.0f,
                        0x7100ull, 0);
    id<MTLBuffer> sh_f = [dev newBufferWithLength:f1b
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> pr_f = [dev newBufferWithLength:f1b
                                          options:MTLResourceStorageModePrivate];
    id<MTLBuffer> pr_th =
        [dev newBufferWithLength:BM_NBODY_LJ_THERMO_FLOATS * sizeof(float)
                         options:MTLResourceStorageModePrivate];

    // Copy initialized data into pr[0] for GPU/AUTO execution checks
    {
        id<MTLCommandBuffer> cb = [q commandBuffer];
        id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
        [bl copyFromBuffer:sh[0]
              sourceOffset:0u
                  toBuffer:pr[0]
         destinationOffset:0u
                      size:v4b];
        [bl copyFromBuffer:sh[1]
              sourceOffset:0u
                  toBuffer:pr[1]
         destinationOffset:0u
                      size:v4b];
        [bl copyFromBuffer:sh[2]
              sourceOffset:0u
                  toBuffer:pr[2]
         destinationOffset:0u
                      size:v4b];
        [bl endEncoding];
        [cb commit];
        [cb waitUntilCompleted];
    }

    bm_nbody_direct_desc dd = {.n = n, .G = 1.0, .eps = 0.1};
    bm_nbody_verlet_desc vd = {
        .n = n, .n_steps = 2u, .G = 1.0, .eps = 0.1, .dt = 0.002};
    bm_nbody_lj_desc ld = {.n = n,
                           .lx = 8.0f,
                           .ly = 8.0f,
                           .lz = 8.0f,
                           .sigma = 1.0f,
                           .eps = 1.0f,
                           .r_cut = 2.5f,
                           .shift_mode = BM_NBODY_LJ_SHIFT_FORCE};
    bm_nbody_lj_verlet_desc lvd = {.lj = ld, .n_steps = 2u, .dt = 0.002f};
    bm_nbody_kde_desc kd = {
        .n = n, .h = 1.0f, .kernel = BM_NBODY_KDE_GAUSSIAN};

    bm_gpu_nbody *reject_engs[2] = {ec, eh};
    for (int e = 0; e < 2; e++) {
        bm_gpu_nbody *eng = reject_engs[e];
        // Direct: 2 slots
        for (int s = 0; s < 2; s++) {
            CHECK(bm_gpu_nbody_direct(
                      eng, &dd, (__bridge void *)(s == 0 ? pr[0] : sh[0]),
                      (__bridge void *)(s == 1 ? pr[1] : sh[1]), NULL) ==
                  BM_ERR_ARG);
        }
        // Verlet: 6 active slots (pi, vi, ai, po, vo, ao)
        for (int s = 0; s < 6; s++) {
            CHECK(bm_gpu_nbody_verlet_steps(
                      eng, &vd, (__bridge void *)(s == 0 ? pr[0] : sh[0]),
                      (__bridge void *)(s == 1 ? pr[1] : sh[1]),
                      (__bridge void *)(s == 2 ? pr[2] : sh[2]),
                      (__bridge void *)(s == 3 ? pr[3] : sh[3]),
                      (__bridge void *)(s == 4 ? pr[4] : sh[4]),
                      (__bridge void *)(s == 5 ? pr[5] : sh[5]), NULL) ==
                  BM_ERR_ARG);
        }
        // LJ forces: 2 slots
        for (int s = 0; s < 2; s++) {
            CHECK(bm_gpu_nbody_lj_forces(
                      eng, &ld, (__bridge void *)(s == 0 ? pr[0] : sh[0]),
                      (__bridge void *)(s == 1 ? pr[1] : sh[1]), NULL, NULL) ==
                  BM_ERR_ARG);
        }
        // LJ Verlet: 6 active slots
        for (int s = 0; s < 6; s++) {
            CHECK(bm_gpu_nbody_lj_verlet_steps(
                      eng, &lvd, (__bridge void *)(s == 0 ? pr[0] : sh[0]),
                      (__bridge void *)(s == 1 ? pr[1] : sh[1]),
                      (__bridge void *)(s == 2 ? pr[2] : sh[2]),
                      (__bridge void *)(s == 3 ? pr[3] : sh[3]),
                      (__bridge void *)(s == 4 ? pr[4] : sh[4]),
                      (__bridge void *)(s == 5 ? pr[5] : sh[5]), NULL, NULL) ==
                  BM_ERR_ARG);
        }
        // KDE: 2 slots
        CHECK(bm_gpu_nbody_kde(eng, &kd, (__bridge void *)pr[0],
                               (__bridge void *)sh_f, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_nbody_kde(eng, &kd, (__bridge void *)sh[0],
                               (__bridge void *)pr_f, NULL) == BM_ERR_ARG);
    }

    // GPU and AUTO accept all-private buffers cleanly
    bm_gpu_nbody *accept_engs[2] = {eg, ea};
    for (int e = 0; e < 2; e++) {
        bm_gpu_nbody *eng = accept_engs[e];
        CHECK(bm_gpu_nbody_direct(eng, &dd, (__bridge void *)pr[0],
                                  (__bridge void *)pr[3], NULL) == BM_OK);
        CHECK(bm_gpu_nbody_verlet_steps(
                  eng, &vd, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  (__bridge void *)pr[2], (__bridge void *)pr[3],
                  (__bridge void *)pr[4], (__bridge void *)pr[5], NULL) ==
              BM_OK);
        bm_nbody_lj_thermo th = {0};
        CHECK(bm_gpu_nbody_lj_forces(eng, &ld, (__bridge void *)pr[0],
                                     (__bridge void *)pr[3], &th, NULL) ==
              BM_OK);
        CHECK(bm_gpu_nbody_lj_verlet_steps(
                  eng, &lvd, (__bridge void *)pr[0], (__bridge void *)pr[1],
                  NULL, (__bridge void *)pr[3], (__bridge void *)pr[4],
                  (__bridge void *)pr[5], &th, NULL) == BM_OK);
        CHECK(bm_gpu_nbody_kde(eng, &kd, (__bridge void *)pr[0],
                               (__bridge void *)pr_f, NULL) == BM_OK);
    }

    // All _encode APIs accept all-private buffers in one CB
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_nbody_direct_encode(eg, (__bridge void *)cb, &dd,
                                     (__bridge void *)pr[0], 0u,
                                     (__bridge void *)pr[3], 0u) == BM_OK);
    CHECK(bm_gpu_nbody_verlet_steps_encode(
              eg, (__bridge void *)cb, &vd, (__bridge void *)pr[0], 0u,
              (__bridge void *)pr[1], 0u, NULL, 0u, (__bridge void *)pr[3], 0u,
              (__bridge void *)pr[4], 0u, (__bridge void *)pr[5], 0u) == BM_OK);
    CHECK(bm_gpu_nbody_lj_forces_encode(
              eg, (__bridge void *)cb, &ld, (__bridge void *)pr[0], 0u,
              (__bridge void *)pr[3], 0u, (__bridge void *)pr_th, 0u) == BM_OK);
    CHECK(bm_gpu_nbody_lj_verlet_steps_encode(
              eg, (__bridge void *)cb, &lvd, (__bridge void *)pr[0], 0u,
              (__bridge void *)pr[1], 0u, NULL, 0u, (__bridge void *)pr[3], 0u,
              (__bridge void *)pr[4], 0u, (__bridge void *)pr[5], 0u,
              (__bridge void *)pr_th, 0u) == BM_OK);
    CHECK(bm_gpu_nbody_kde_encode(eg, (__bridge void *)cb, &kd,
                                  (__bridge void *)pr[0], 0u,
                                  (__bridge void *)pr_f, 0u) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    bm_gpu_nbody_free(ec);
    bm_gpu_nbody_free(eh);
    bm_gpu_nbody_free(eg);
    bm_gpu_nbody_free(ea);
}

static void test_hw_mpsgraph_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    uint32_t n = 256u;
    float G = 1.25f, eps = 0.05f;
    size_t v4b = (size_t)n * sizeof(bm_nbody_vec4f);
    id<MTLBuffer> pb = [dev newBufferWithLength:v4b
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> ab = [dev newBufferWithLength:v4b
                                        options:MTLResourceStorageModeShared];
    fill_plummer_f32((bm_nbody_vec4f *)pb.contents, n, 0x8100ull);

    bm_gpu_nbody *eg = NULL;
    CHECK(bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NBODY_GPU, &eg, NULL, 0u) == BM_OK);
    bm_nbody_direct_desc dd = {
        .n = n, .G = G, .eps = eps, .compute_potential = 0u};
    CHECK(bm_gpu_nbody_direct(eg, &dd, (__bridge void *)pb, (__bridge void *)ab,
                              NULL) == BM_OK);

    // Build independent Apple MPSGraph direct N-Body [N, 3] + [N, 1]
    id<MTLBuffer> xb = [dev newBufferWithLength:(size_t)n * 3u * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> mb = [dev newBufferWithLength:(size_t)n * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> ob = [dev newBufferWithLength:(size_t)n * 3u * sizeof(float)
                                        options:MTLResourceStorageModeShared];
    const bm_nbody_vec4f *pp = (const bm_nbody_vec4f *)pb.contents;
    float *xp = (float *)xb.contents;
    float *mp = (float *)mb.contents;
    for (uint32_t i = 0u; i < n; i++) {
        xp[3u * i + 0u] = pp[i].x;
        xp[3u * i + 1u] = pp[i].y;
        xp[3u * i + 2u] = pp[i].z;
        mp[i] = pp[i].w;
    }

    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *tx = [g placeholderWithShape:@[ @(n), @3 ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"x"];
    MPSGraphTensor *tm = [g placeholderWithShape:@[ @1, @(n) ]
                                        dataType:MPSDataTypeFloat32
                                            name:@"m"];
    MPSGraphTensor *xi = [g reshapeTensor:tx withShape:@[ @(n), @1, @3 ] name:nil];
    MPSGraphTensor *xj = [g reshapeTensor:tx withShape:@[ @1, @(n), @3 ] name:nil];
    MPSGraphTensor *diff = [g subtractionWithPrimaryTensor:xj
                                           secondaryTensor:xi
                                                      name:nil];
    MPSGraphTensor *d2 = [g squareWithTensor:diff name:nil];
    MPSGraphTensor *r2 = [g reductionSumWithTensor:d2 axis:2 name:nil];
    r2 = [g reshapeTensor:r2 withShape:@[ @(n), @(n) ] name:nil];
    MPSGraphTensor *c_eps2 = [g constantWithScalar:(double)(eps * eps)
                                          dataType:MPSDataTypeFloat32];
    MPSGraphTensor *r2s = [g additionWithPrimaryTensor:r2
                                       secondaryTensor:c_eps2
                                                  name:nil];
    MPSGraphTensor *inv = [g reciprocalSquareRootWithTensor:r2s name:nil];
    MPSGraphTensor *inv2 = [g squareWithTensor:inv name:nil];
    MPSGraphTensor *inv3 = [g multiplicationWithPrimaryTensor:inv
                                              secondaryTensor:inv2
                                                         name:nil];
    MPSGraphTensor *c_G = [g constantWithScalar:(double)G
                                       dataType:MPSDataTypeFloat32];
    MPSGraphTensor *gm = [g multiplicationWithPrimaryTensor:tm
                                            secondaryTensor:c_G
                                                       name:nil];
    MPSGraphTensor *w = [g multiplicationWithPrimaryTensor:inv3
                                           secondaryTensor:gm
                                                      name:nil];
    MPSGraphTensor *w3 = [g reshapeTensor:w withShape:@[ @(n), @(n), @1 ] name:nil];
    MPSGraphTensor *fij = [g multiplicationWithPrimaryTensor:diff
                                             secondaryTensor:w3
                                                        name:nil];
    MPSGraphTensor *acc = [g reductionSumWithTensor:fij axis:1 name:nil];
    acc = [g reshapeTensor:acc withShape:@[ @(n), @3 ] name:nil];

    MPSGraphTensorData *tdx =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:xb
                                                shape:@[ @(n), @3 ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdm =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:mb
                                                shape:@[ @1, @(n) ]
                                             dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdo =
        [[MPSGraphTensorData alloc] initWithMTLBuffer:ob
                                                shape:@[ @(n), @3 ]
                                             dataType:MPSDataTypeFloat32];

    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
    [g encodeToCommandBuffer:mcb
                       feeds:@{tx : tdx, tm : tdm}
            targetOperations:nil
           resultsDictionary:@{acc : tdo}
         executionDescriptor:nil];
    [mcb commit];
    [mcb waitUntilCompleted];
    CHECK(mcb.status == MTLCommandBufferStatusCompleted);

    const bm_nbody_vec4f *gp = (const bm_nbody_vec4f *)ab.contents;
    const float *ap = (const float *)ob.contents;
    for (uint32_t i = 0u; i < n; i++) {
        float sc = fabsf(ap[3u * i]) + fabsf(ap[3u * i + 1u]) +
                   fabsf(ap[3u * i + 2u]) + 1.0f;
        CHECK(fabsf(gp[i].x - ap[3u * i + 0u]) <= 1e-4f * sc);
        CHECK(fabsf(gp[i].y - ap[3u * i + 1u]) <= 1e-4f * sc);
        CHECK(fabsf(gp[i].z - ap[3u * i + 2u]) <= 1e-4f * sc);
    }

    bm_gpu_nbody_free(eg);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_nbody *eg;
    bm_gpu_nbody *eh;
    uint32_t tid;
    int fails;
} hw_tsan_arg;

static void *hw_tsan_thread(void *arg)
{
    hw_tsan_arg *a = (hw_tsan_arg *)arg;
    @autoreleasepool {
        uint32_t n = 256u;
        size_t v4b = (size_t)n * sizeof(bm_nbody_vec4f);
        size_t f1b = (size_t)n * sizeof(float);
        id<MTLBuffer> pb =
            [a->dev newBufferWithLength:v4b
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> vb =
            [a->dev newBufferWithLength:v4b
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> ob =
            [a->dev newBufferWithLength:v4b
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> pob =
            [a->dev newBufferWithLength:v4b
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> vob =
            [a->dev newBufferWithLength:v4b
                                options:MTLResourceStorageModeShared];
        id<MTLBuffer> rb =
            [a->dev newBufferWithLength:f1b
                                options:MTLResourceStorageModeShared];
        fill_lj_lattice_f32((bm_nbody_vec4f *)pb.contents, n, 8.0f, 8.0f, 8.0f,
                            0x9900ull + a->tid, 0);
        memset(vb.contents, 0, v4b);

        bm_nbody_direct_desc dd = {
            .n = n, .G = 1.0, .eps = 0.1, .compute_potential = 0u};
        bm_nbody_verlet_desc vd = {.n = n,
                                   .n_steps = 2u,
                                   .G = 1.0,
                                   .eps = 0.1,
                                   .dt = 0.002};
        bm_nbody_lj_desc ld = {.n = n,
                               .lx = 8.0f,
                               .ly = 8.0f,
                               .lz = 8.0f,
                               .sigma = 1.0f,
                               .eps = 1.0f,
                               .r_cut = 2.5f,
                               .shift_mode = BM_NBODY_LJ_SHIFT_FORCE};
        bm_nbody_kde_desc kd = {.n = n,
                                .h = 1.2f,
                                .kernel = BM_NBODY_KDE_SPH_CUBIC,
                                .lx = 8.0f,
                                .ly = 8.0f,
                                .lz = 8.0f};

        for (int it = 0; it < 4; it++) {
            bm_nbody_lj_thermo th = {0};
            // Shared-handle blocking GPU & HETERO calls
            if (bm_gpu_nbody_direct(a->eg, &dd, (__bridge void *)pb,
                                    (__bridge void *)ob, NULL) != BM_OK) {
                a->fails++;
            }
            if (bm_gpu_nbody_direct(a->eh, &dd, (__bridge void *)pb,
                                    (__bridge void *)ob, NULL) != BM_OK) {
                a->fails++;
            }
            if (bm_gpu_nbody_lj_forces(a->eh, &ld, (__bridge void *)pb,
                                       (__bridge void *)ob, &th, NULL) !=
                BM_OK) {
                a->fails++;
            }
            // Shared-handle concurrent composable _encode calls (per-slot
            // MTLSharedEvent scratch pool stress — zero TSan races!)
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_nbody_verlet_steps_encode(
                    a->eg, (__bridge void *)cb, &vd, (__bridge void *)pb, 0u,
                    (__bridge void *)vb, 0u, NULL, 0u, (__bridge void *)pob, 0u,
                    (__bridge void *)vob, 0u, NULL, 0u) != BM_OK) {
                a->fails++;
            }
            if (bm_gpu_nbody_lj_forces_encode(
                    a->eg, (__bridge void *)cb, &ld, (__bridge void *)pob, 0u,
                    (__bridge void *)ob, 0u, NULL, 0u) != BM_OK) {
                a->fails++;
            }
            if (bm_gpu_nbody_kde_encode(a->eg, (__bridge void *)cb, &kd,
                                        (__bridge void *)pob, 0u,
                                        (__bridge void *)rb, 0u) != BM_OK) {
                a->fails++;
            }
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) {
                a->fails++;
            }
        }
    }
    return NULL;
}

static void test_hw_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_nbody *eg = NULL, *eh = NULL;
    CHECK(bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NBODY_GPU, &eg, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_nbody_create((__bridge void *)dev, (__bridge void *)q,
                              BM_NBODY_HETERO, &eh, NULL, 0u) == BM_OK);

    pthread_t th[4];
    hw_tsan_arg args[4];
    for (uint32_t i = 0u; i < 4u; i++) {
        args[i] = (hw_tsan_arg){
            .dev = dev, .q = q, .eg = eg, .eh = eh, .tid = i, .fails = 0};
        CHECK(pthread_create(&th[i], NULL, hw_tsan_thread, &args[i]) == 0);
    }
    for (uint32_t i = 0u; i < 4u; i++) {
        CHECK(pthread_join(th[i], NULL) == 0);
        CHECK(args[i].fails == 0);
    }

    bm_gpu_nbody_free(eg);
    bm_gpu_nbody_free(eh);
}

int main(int argc, char **argv)
{
    @autoreleasepool {
        if (argc > 1 && strcmp(argv[1], "hw") == 0) {
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "no Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            CHECK(q != nil);
            if (q != nil) {
                test_hw_direct_and_hetero(dev, q);
                test_hw_verlet_lj_kde(dev, q);
                test_hw_canaries_and_single_cb_chaining(dev, q);
                test_hw_private_buffer_matrix(dev, q);
                test_hw_mpsgraph_parity(dev, q);
                test_hw_concurrency(dev, q);
            }
        } else {
            test_validation();
            test_cpu_direct_f32_and_f64();
            test_cpu_verlet_conservation();
            test_cpu_lj_and_md();
            test_cpu_kde();
            test_cpu_concurrency();
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "test_nbody: %d check(s) failed\n", g_failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
