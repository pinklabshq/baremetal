// SPDX-License-Identifier: Apache-2.0
#import <Foundation/Foundation.h>
#import <Metal/Metal.h>

#include <math.h>
#include <pthread.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#include <baremetal/chem.h>
#include <baremetal/eigen.h>

#define CHEM_TEST_PI 3.14159265358979323846264338327950288
#define CHEM_TEST_SQRT_PI 1.77245385090551602729816748334114518
#define CHEM_TEST_TWO_PI_5_2 34.9868366552497256933106669201493263
#define CHEM_TEST_INV_SQRT3 0.577350269189625764509148780501957456

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Implementation (Boys, 1e, ERI, Fock, SCF, DFT)
// ---------------------------------------------------------------------------

static const uint8_t k_ref_lx[3][6] = {
    {0, 0, 0, 0, 0, 0}, {1, 0, 0, 0, 0, 0}, {2, 1, 1, 0, 0, 0}};
static const uint8_t k_ref_ly[3][6] = {
    {0, 0, 0, 0, 0, 0}, {0, 1, 0, 0, 0, 0}, {0, 1, 0, 2, 1, 0}};
static const uint8_t k_ref_lz[3][6] = {
    {0, 0, 0, 0, 0, 0}, {0, 0, 1, 0, 0, 0}, {0, 0, 1, 0, 1, 2}};
static const double k_ref_cnorm[3][6] = {
    {1.0, 1.0, 1.0, 1.0, 1.0, 1.0},
    {1.0, 1.0, 1.0, 1.0, 1.0, 1.0},
    {CHEM_TEST_INV_SQRT3, 1.0, 1.0, CHEM_TEST_INV_SQRT3, 1.0,
     CHEM_TEST_INV_SQRT3}};

static double ref_boys_f64(uint32_t m, double T)
{
    if (T == 0.0) return 1.0 / (double)(2u * m + 1u);
    if (T < 65.0) {
        double d = (double)(2u * m + 1u);
        double term = 1.0 / d;
        double sum = term;
        for (uint32_t k = 1u; k < 400u; k++) {
            d += 2.0;
            term *= (2.0 * T) / d;
            sum += term;
            if (term <= sum * 1.0e-17) break;
        }
        return sum * exp(-T);
    }
    double df = 1.0;
    for (uint32_t k = 1u; k <= m; k++) df *= (double)(2u * k - 1u);
    return (df / pow(2.0, (double)(m + 1u))) * sqrt(CHEM_TEST_PI / pow(T, (double)(2u * m + 1u)));
}

static uint32_t ulp_dist_f32(float a, float b)
{
    if (a == b) return 0u;
    if (isnan(a) || isnan(b) || isinf(a) || isinf(b)) return UINT32_MAX;
    uint32_t ua = 0u, ub = 0u;
    memcpy(&ua, &a, sizeof ua);
    memcpy(&ub, &b, sizeof ub);
    int32_t ia = (ua & 0x80000000u) ? (int32_t)(0x80000000u - ua) : (int32_t)ua;
    int32_t ib = (ub & 0x80000000u) ? (int32_t)(0x80000000u - ub) : (int32_t)ub;
    int64_t diff = (int64_t)ia - (int64_t)ib;
    return (uint32_t)(diff < 0 ? -diff : diff);
}

static double rel_l2_f32_vs_f64(const float *got, const double *ref, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)got[i] - ref[i];
        num += d * d;
        den += ref[i] * ref[i];
    }
    if (den == 0.0) return sqrt(num);
    return sqrt(num / den);
}

static double rel_l2_f32_vs_f32(const float *a, const float *b, size_t n)
{
    double num = 0.0, den = 0.0;
    for (size_t i = 0u; i < n; i++) {
        double d = (double)a[i] - (double)b[i];
        num += d * d;
        den += (double)b[i] * (double)b[i];
    }
    if (den == 0.0) return sqrt(num);
    return sqrt(num / den);
}

// Pure-double McMurchie-Davidson E(i, j, t)
static double ref_e1d(int i, int j, int t, double pa, double pb, double p_inv)
{
    if (t < 0 || t > i + j) return 0.0;
    if (i == 0 && j == 0) return (t == 0) ? 1.0 : 0.0;
    if (j == 0) {
        return p_inv * ref_e1d(i - 1, 0, t - 1, pa, pb, p_inv) +
               pa * ref_e1d(i - 1, 0, t, pa, pb, p_inv) +
               (double)(t + 1) * ref_e1d(i - 1, 0, t + 1, pa, pb, p_inv);
    }
    return p_inv * ref_e1d(i, j - 1, t - 1, pa, pb, p_inv) +
           pb * ref_e1d(i, j - 1, t, pa, pb, p_inv) +
           (double)(t + 1) * ref_e1d(i, j - 1, t + 1, pa, pb, p_inv);
}

static double ref_r3d(int t, int u, int v, int m, double p, double x, double y,
                      double z)
{
    if (t == 0 && u == 0 && v == 0) {
        double T = p * (x * x + y * y + z * z);
        return pow(-2.0 * p, (double)m) * ref_boys_f64((uint32_t)m, T);
    }
    if (t > 0) {
        double r = x * ref_r3d(t - 1, u, v, m + 1, p, x, y, z);
        if (t > 1) r += (double)(t - 1) * ref_r3d(t - 2, u, v, m + 1, p, x, y, z);
        return r;
    }
    if (u > 0) {
        double r = y * ref_r3d(0, u - 1, v, m + 1, p, x, y, z);
        if (u > 1) r += (double)(u - 1) * ref_r3d(0, u - 2, v, m + 1, p, x, y, z);
        return r;
    }
    double r = z * ref_r3d(0, 0, v - 1, m + 1, p, x, y, z);
    if (v > 1) r += (double)(v - 1) * ref_r3d(0, 0, v - 2, m + 1, p, x, y, z);
    return r;
}

typedef struct test_mol {
    bm_chem_basis_desc basis;
    float *atoms;
    float *sgeom;
    uint32_t *smeta;
    float *prims;
    uint32_t n_electrons;
} test_mol;

static void test_mol_free(test_mol *m)
{
    free(m->atoms);
    free(m->sgeom);
    free(m->smeta);
    free(m->prims);
    memset(m, 0, sizeof *m);
}

static void add_shell(test_mol *m, uint32_t *s_cur, uint32_t *p_cur,
                      uint32_t *bf_cur, float x, float y, float z, uint32_t L,
                      uint32_t n_prim, const float *al, const float *raw_c)
{
    float eff[BM_CHEM_MAX_PRIM];
    bm_status st = bm_chem_shell_normalize_f32(L, n_prim, al, raw_c, eff);
    CHECK(st == BM_OK, "shell_normalize failed: %d", (int)st);
    const uint32_t s = (*s_cur)++;
    m->sgeom[4u * s + 0u] = x;
    m->sgeom[4u * s + 1u] = y;
    m->sgeom[4u * s + 2u] = z;
    m->sgeom[4u * s + 3u] = 0.0f;
    m->smeta[4u * s + 0u] = L;
    m->smeta[4u * s + 1u] = *p_cur;
    m->smeta[4u * s + 2u] = n_prim;
    m->smeta[4u * s + 3u] = *bf_cur;
    for (uint32_t p = 0u; p < n_prim; p++) {
        m->prims[2u * (*p_cur) + 0u] = al[p];
        m->prims[2u * (*p_cur) + 1u] = eff[p];
        (*p_cur)++;
    }
    *bf_cur += bm_chem_shell_ncart(L);
}

// STO-3G basis data (Hehre, Stewart, Pople 1969)
static const float k_sto3g_h1s_a[3] = {3.425250914f, 0.6239137298f,
                                       0.1688554040f};
static const float k_sto3g_h1s_c[3] = {0.1543289673f, 0.5353281423f,
                                       0.4446345422f};
static const float k_sto3g_he1s_a[3] = {6.36242139f, 1.15892300f, 0.31364979f};
static const float k_sto3g_he1s_c[3] = {0.15432897f, 0.53532814f, 0.44463454f};
static const float k_sto3g_o1s_a[3] = {130.7093214f, 23.80886605f,
                                       6.443608313f};
static const float k_sto3g_o1s_c[3] = {0.1543289673f, 0.5353281423f,
                                       0.4446345422f};
static const float k_sto3g_o2s_a[3] = {5.033151319f, 1.169596125f,
                                       0.3803889600f};
static const float k_sto3g_o2s_c[3] = {-0.09996722919f, 0.3995128261f,
                                       0.7001154689f};
static const float k_sto3g_o2p_c[3] = {0.1559162750f, 0.6076837186f,
                                       0.3919573931f};
static const float k_pol_o3d_a[1] = {0.80f};
static const float k_pol_o3d_c[1] = {1.0f};

static test_mol make_h2_sto3g(void)
{
    test_mol m;
    memset(&m, 0, sizeof m);
    m.basis = (bm_chem_basis_desc){2u, 2u, 2u, 6u};
    m.n_electrons = 2u;
    m.atoms = (float *)calloc(2u * 4u, sizeof(float));
    m.sgeom = (float *)calloc(2u * 4u, sizeof(float));
    m.smeta = (uint32_t *)calloc(2u * 4u, sizeof(uint32_t));
    m.prims = (float *)calloc(6u * 2u, sizeof(float));
    m.atoms[0] = 0.0f; m.atoms[1] = 0.0f; m.atoms[2] = 0.0f; m.atoms[3] = 1.0f;
    m.atoms[4] = 0.0f; m.atoms[5] = 0.0f; m.atoms[6] = 1.4f; m.atoms[7] = 1.0f;
    uint32_t sc = 0u, pc = 0u, bc = 0u;
    add_shell(&m, &sc, &pc, &bc, 0.0f, 0.0f, 0.0f, 0u, 3u, k_sto3g_h1s_a, k_sto3g_h1s_c);
    add_shell(&m, &sc, &pc, &bc, 0.0f, 0.0f, 1.4f, 0u, 3u, k_sto3g_h1s_a, k_sto3g_h1s_c);
    return m;
}

static test_mol make_max_prim_mol(void)
{
    test_mol m;
    memset(&m, 0, sizeof m);
    const uint32_t np = BM_CHEM_MAX_PRIM; // 16 -> 16*16 = 256 primitive pairs
    m.basis = (bm_chem_basis_desc){2u, 2u, 2u, 2u * np};
    m.n_electrons = 2u;
    m.atoms = (float *)calloc(2u * 4u, sizeof(float));
    m.sgeom = (float *)calloc(2u * 4u, sizeof(float));
    m.smeta = (uint32_t *)calloc(2u * 4u, sizeof(uint32_t));
    m.prims = (float *)calloc(2u * np * 2u, sizeof(float));
    m.atoms[0] = 0.0f; m.atoms[1] = 0.0f; m.atoms[2] = 0.0f; m.atoms[3] = 1.0f;
    m.atoms[4] = 0.0f; m.atoms[5] = 0.0f; m.atoms[6] = 0.9f; m.atoms[7] = 1.0f;
    float al[BM_CHEM_MAX_PRIM], cc[BM_CHEM_MAX_PRIM];
    for (uint32_t p = 0u; p < np; p++) {
        al[p] = 0.15f + 0.18f * (float)p;
        cc[p] = 1.0f / (float)np;
    }
    uint32_t sc = 0u, pc = 0u, bc = 0u;
    add_shell(&m, &sc, &pc, &bc, 0.0f, 0.0f, 0.0f, 0u, np, al, cc);
    add_shell(&m, &sc, &pc, &bc, 0.0f, 0.0f, 0.9f, 0u, np, al, cc);
    return m;
}

static test_mol make_hehp_sto3g(void)
{
    test_mol m;
    memset(&m, 0, sizeof m);
    m.basis = (bm_chem_basis_desc){2u, 2u, 2u, 6u};
    m.n_electrons = 2u;
    m.atoms = (float *)calloc(2u * 4u, sizeof(float));
    m.sgeom = (float *)calloc(2u * 4u, sizeof(float));
    m.smeta = (uint32_t *)calloc(2u * 4u, sizeof(uint32_t));
    m.prims = (float *)calloc(6u * 2u, sizeof(float));
    m.atoms[0] = 0.0f; m.atoms[1] = 0.0f; m.atoms[2] = 0.0f; m.atoms[3] = 2.0f;
    m.atoms[4] = 0.0f; m.atoms[5] = 0.0f; m.atoms[6] = 1.4632f; m.atoms[7] = 1.0f;
    uint32_t sc = 0u, pc = 0u, bc = 0u;
    add_shell(&m, &sc, &pc, &bc, 0.0f, 0.0f, 0.0f, 0u, 3u, k_sto3g_he1s_a, k_sto3g_he1s_c);
    add_shell(&m, &sc, &pc, &bc, 0.0f, 0.0f, 1.4632f, 0u, 3u, k_sto3g_h1s_a, k_sto3g_h1s_c);
    return m;
}

static test_mol make_h2o_sto3g(int add_d_pol)
{
    // Standard H2O geometry: R_OH = 1.809 Bohr, angle = 104.52 deg.
    const double r_oh = 1.809;
    const double half = 0.5 * 104.52 * CHEM_TEST_PI / 180.0;
    const float hx = (float)(r_oh * sin(half));
    const float hz = (float)(r_oh * cos(half));

    test_mol m;
    memset(&m, 0, sizeof m);
    uint32_t ns = add_d_pol ? 6u : 5u;
    uint32_t nbf = add_d_pol ? 13u : 7u;
    uint32_t npr = add_d_pol ? 16u : 15u;
    m.basis = (bm_chem_basis_desc){3u, ns, nbf, npr};
    m.n_electrons = 10u;
    m.atoms = (float *)calloc(3u * 4u, sizeof(float));
    m.sgeom = (float *)calloc(ns * 4u, sizeof(float));
    m.smeta = (uint32_t *)calloc(ns * 4u, sizeof(uint32_t));
    m.prims = (float *)calloc(npr * 2u, sizeof(float));

    m.atoms[0] = 0.0f; m.atoms[1] = 0.0f; m.atoms[2] = 0.0f; m.atoms[3] = 8.0f;
    m.atoms[4] = hx;   m.atoms[5] = 0.0f; m.atoms[6] = hz;   m.atoms[7] = 1.0f;
    m.atoms[8] = -hx;  m.atoms[9] = 0.0f; m.atoms[10] = hz;  m.atoms[11] = 1.0f;

    uint32_t sc = 0u, pc = 0u, bc = 0u;
    add_shell(&m, &sc, &pc, &bc, 0.0f, 0.0f, 0.0f, 0u, 3u, k_sto3g_o1s_a, k_sto3g_o1s_c);
    add_shell(&m, &sc, &pc, &bc, 0.0f, 0.0f, 0.0f, 0u, 3u, k_sto3g_o2s_a, k_sto3g_o2s_c);
    add_shell(&m, &sc, &pc, &bc, 0.0f, 0.0f, 0.0f, 1u, 3u, k_sto3g_o2s_a, k_sto3g_o2p_c);
    add_shell(&m, &sc, &pc, &bc, hx, 0.0f, hz, 0u, 3u, k_sto3g_h1s_a, k_sto3g_h1s_c);
    add_shell(&m, &sc, &pc, &bc, -hx, 0.0f, hz, 0u, 3u, k_sto3g_h1s_a, k_sto3g_h1s_c);
    if (add_d_pol) {
        add_shell(&m, &sc, &pc, &bc, 0.0f, 0.0f, 0.0f, 2u, 1u, k_pol_o3d_a, k_pol_o3d_c);
    }
    return m;
}

static test_mol make_water_cluster(uint32_t n_waters)
{
    const double r_oh = 1.809;
    const double half = 0.5 * 104.52 * CHEM_TEST_PI / 180.0;
    const float hx = (float)(r_oh * sin(half));
    const float hz = (float)(r_oh * cos(half));

    test_mol m;
    memset(&m, 0, sizeof m);
    uint32_t na = n_waters * 3u;
    uint32_t ns = n_waters * 5u;
    uint32_t nbf = n_waters * 7u;
    uint32_t npr = n_waters * 15u;
    m.basis = (bm_chem_basis_desc){na, ns, nbf, npr};
    m.n_electrons = n_waters * 10u;
    m.atoms = (float *)calloc(na * 4u, sizeof(float));
    m.sgeom = (float *)calloc(ns * 4u, sizeof(float));
    m.smeta = (uint32_t *)calloc(ns * 4u, sizeof(uint32_t));
    m.prims = (float *)calloc(npr * 2u, sizeof(float));

    uint32_t sc = 0u, pc = 0u, bc = 0u;
    for (uint32_t w = 0u; w < n_waters; w++) {
        float ox = (float)(w % 3u) * 5.6f;
        float oy = (float)((w / 3u) % 3u) * 5.6f;
        float oz = (float)(w / 9u) * 5.6f;
        uint32_t a0 = 3u * w;
        m.atoms[4u * (a0 + 0u) + 0u] = ox;
        m.atoms[4u * (a0 + 0u) + 1u] = oy;
        m.atoms[4u * (a0 + 0u) + 2u] = oz;
        m.atoms[4u * (a0 + 0u) + 3u] = 8.0f;
        m.atoms[4u * (a0 + 1u) + 0u] = ox + hx;
        m.atoms[4u * (a0 + 1u) + 1u] = oy;
        m.atoms[4u * (a0 + 1u) + 2u] = oz + hz;
        m.atoms[4u * (a0 + 1u) + 3u] = 1.0f;
        m.atoms[4u * (a0 + 2u) + 0u] = ox - hx;
        m.atoms[4u * (a0 + 2u) + 1u] = oy;
        m.atoms[4u * (a0 + 2u) + 2u] = oz + hz;
        m.atoms[4u * (a0 + 2u) + 3u] = 1.0f;

        add_shell(&m, &sc, &pc, &bc, ox, oy, oz, 0u, 3u, k_sto3g_o1s_a, k_sto3g_o1s_c);
        add_shell(&m, &sc, &pc, &bc, ox, oy, oz, 0u, 3u, k_sto3g_o2s_a, k_sto3g_o2s_c);
        add_shell(&m, &sc, &pc, &bc, ox, oy, oz, 1u, 3u, k_sto3g_o2s_a, k_sto3g_o2p_c);
        add_shell(&m, &sc, &pc, &bc, ox + hx, oy, oz + hz, 0u, 3u, k_sto3g_h1s_a, k_sto3g_h1s_c);
        add_shell(&m, &sc, &pc, &bc, ox - hx, oy, oz + hz, 0u, 3u, k_sto3g_h1s_a, k_sto3g_h1s_c);
    }
    return m;
}

static void ref_one_electron_f64(const test_mol *m, double *s_ref,
                                 double *t_ref, double *v_ref)
{
    const uint32_t n = m->basis.n_bf;
    memset(s_ref, 0, (size_t)n * n * sizeof(double));
    memset(t_ref, 0, (size_t)n * n * sizeof(double));
    memset(v_ref, 0, (size_t)n * n * sizeof(double));
    for (uint32_t sa = 0u; sa < m->basis.n_shells; sa++) {
        uint32_t la = m->smeta[4u * sa + 0u], pa = m->smeta[4u * sa + 1u],
                 nap = m->smeta[4u * sa + 2u], bfa = m->smeta[4u * sa + 3u];
        uint32_t nca = bm_chem_shell_ncart(la);
        double ax = m->sgeom[4u * sa + 0u], ay = m->sgeom[4u * sa + 1u],
               az = m->sgeom[4u * sa + 2u];
        for (uint32_t sb = 0u; sb < m->basis.n_shells; sb++) {
            uint32_t lb = m->smeta[4u * sb + 0u], pb = m->smeta[4u * sb + 1u],
                     nbp = m->smeta[4u * sb + 2u], bfb = m->smeta[4u * sb + 3u];
            uint32_t ncb = bm_chem_shell_ncart(lb);
            double bx = m->sgeom[4u * sb + 0u], by = m->sgeom[4u * sb + 1u],
                   bz = m->sgeom[4u * sb + 2u];
            double r2 = (ax - bx) * (ax - bx) + (ay - by) * (ay - by) +
                        (az - bz) * (az - bz);
            for (uint32_t ip = 0u; ip < nap; ip++) {
                double al = m->prims[2u * (pa + ip) + 0u];
                double ca = m->prims[2u * (pa + ip) + 1u];
                for (uint32_t jp = 0u; jp < nbp; jp++) {
                    double be = m->prims[2u * (pb + jp) + 0u];
                    double cb = m->prims[2u * (pb + jp) + 1u];
                    double g = al + be;
                    double pinv = 0.5 / g;
                    double kab = exp(-(al * be / g) * r2);
                    double px = (al * ax + be * bx) / g;
                    double py = (al * ay + be * by) / g;
                    double pz = (al * az + be * bz) / g;
                    double pref_st = ca * cb * kab * pow(CHEM_TEST_PI / g, 1.5);
                    double pref_v = ca * cb * kab * (2.0 * CHEM_TEST_PI / g);
                    for (uint32_t ia = 0u; ia < nca; ia++) {
                        int lxa = k_ref_lx[la][ia], lya = k_ref_ly[la][ia],
                            lza = k_ref_lz[la][ia];
                        for (uint32_t ib = 0u; ib < ncb; ib++) {
                            int lxb = k_ref_lx[lb][ib], lyb = k_ref_ly[lb][ib],
                                lzb = k_ref_lz[lb][ib];
                            double nc = k_ref_cnorm[la][ia] * k_ref_cnorm[lb][ib];
                            double sx = ref_e1d(lxa, lxb, 0, px - ax, px - bx, pinv);
                            double sy = ref_e1d(lya, lyb, 0, py - ay, py - by, pinv);
                            double sz = ref_e1d(lza, lzb, 0, pz - az, pz - bz, pinv);
                            double tx = be * (2 * lxb + 1) * sx -
                                        2.0 * be * be * ref_e1d(lxa, lxb + 2, 0, px - ax, px - bx, pinv) -
                                        (lxb >= 2 ? 0.5 * lxb * (lxb - 1) * ref_e1d(lxa, lxb - 2, 0, px - ax, px - bx, pinv) : 0.0);
                            double ty = be * (2 * lyb + 1) * sy -
                                        2.0 * be * be * ref_e1d(lya, lyb + 2, 0, py - ay, py - by, pinv) -
                                        (lyb >= 2 ? 0.5 * lyb * (lyb - 1) * ref_e1d(lya, lyb - 2, 0, py - ay, py - by, pinv) : 0.0);
                            double tz = be * (2 * lzb + 1) * sz -
                                        2.0 * be * be * ref_e1d(lza, lzb + 2, 0, pz - az, pz - bz, pinv) -
                                        (lzb >= 2 ? 0.5 * lzb * (lzb - 1) * ref_e1d(lza, lzb - 2, 0, pz - az, pz - bz, pinv) : 0.0);
                            size_t idx = (size_t)(bfa + ia) * n + (bfb + ib);
                            s_ref[idx] += nc * pref_st * sx * sy * sz;
                            t_ref[idx] += nc * pref_st * (tx * sy * sz + sx * ty * sz + sx * sy * tz);
                            double vsum = 0.0;
                            for (uint32_t at = 0u; at < m->basis.n_atoms; at++) {
                                double zc = m->atoms[4u * at + 3u];
                                double pcx = px - m->atoms[4u * at + 0u];
                                double pcy = py - m->atoms[4u * at + 1u];
                                double pcz = pz - m->atoms[4u * at + 2u];
                                for (int t = 0; t <= lxa + lxb; t++) {
                                    double ex = ref_e1d(lxa, lxb, t, px - ax, px - bx, pinv);
                                    for (int u = 0; u <= lya + lyb; u++) {
                                        double ey = ref_e1d(lya, lyb, u, py - ay, py - by, pinv);
                                        for (int v = 0; v <= lza + lzb; v++) {
                                            double ez = ref_e1d(lza, lzb, v, pz - az, pz - bz, pinv);
                                            vsum -= zc * ex * ey * ez *
                                                    ref_r3d(t, u, v, 0, g, pcx, pcy, pcz);
                                        }
                                    }
                                }
                            }
                            v_ref[idx] += nc * pref_v * vsum;
                        }
                    }
                }
            }
        }
    }
}

static double ref_eri_bf_f64(const test_mol *m, uint32_t mu, uint32_t nu,
                             uint32_t lam, uint32_t sig)
{
    uint32_t sa = 0u, ca = 0u, sb = 0u, cb = 0u, sc = 0u, cc = 0u, sd = 0u, cd = 0u;
    for (uint32_t s = 0u; s < m->basis.n_shells; s++) {
        uint32_t off = m->smeta[4u * s + 3u];
        uint32_t nc = bm_chem_shell_ncart(m->smeta[4u * s + 0u]);
        if (mu >= off && mu < off + nc) { sa = s; ca = mu - off; }
        if (nu >= off && nu < off + nc) { sb = s; cb = nu - off; }
        if (lam >= off && lam < off + nc) { sc = s; cc = lam - off; }
        if (sig >= off && sig < off + nc) { sd = s; cd = sig - off; }
    }
    uint32_t la = m->smeta[4u * sa + 0u], pa = m->smeta[4u * sa + 1u], nap = m->smeta[4u * sa + 2u];
    uint32_t lb = m->smeta[4u * sb + 0u], pb = m->smeta[4u * sb + 1u], nbp = m->smeta[4u * sb + 2u];
    uint32_t lc = m->smeta[4u * sc + 0u], pc = m->smeta[4u * sc + 1u], ncp = m->smeta[4u * sc + 2u];
    uint32_t ld = m->smeta[4u * sd + 0u], pd = m->smeta[4u * sd + 1u], ndp = m->smeta[4u * sd + 2u];

    int lxa = k_ref_lx[la][ca], lya = k_ref_ly[la][ca], lza = k_ref_lz[la][ca];
    int lxb = k_ref_lx[lb][cb], lyb = k_ref_ly[lb][cb], lzb = k_ref_lz[lb][cb];
    int lxc = k_ref_lx[lc][cc], lyc = k_ref_ly[lc][cc], lzc = k_ref_lz[lc][cc];
    int lxd = k_ref_lx[ld][cd], lyd = k_ref_ly[ld][cd], lzd = k_ref_lz[ld][cd];

    double ax = m->sgeom[4u * sa + 0u], ay = m->sgeom[4u * sa + 1u], az = m->sgeom[4u * sa + 2u];
    double bx = m->sgeom[4u * sb + 0u], by = m->sgeom[4u * sb + 1u], bz = m->sgeom[4u * sb + 2u];
    double cx = m->sgeom[4u * sc + 0u], cy = m->sgeom[4u * sc + 1u], cz = m->sgeom[4u * sc + 2u];
    double dx = m->sgeom[4u * sd + 0u], dy = m->sgeom[4u * sd + 1u], dz = m->sgeom[4u * sd + 2u];
    double r2_ab = (ax - bx) * (ax - bx) + (ay - by) * (ay - by) + (az - bz) * (az - bz);
    double r2_cd = (cx - dx) * (cx - dx) + (cy - dy) * (cy - dy) + (cz - dz) * (cz - dz);
    double nc_all = k_ref_cnorm[la][ca] * k_ref_cnorm[lb][cb] *
                    k_ref_cnorm[lc][cc] * k_ref_cnorm[ld][cd];

    double total = 0.0;
    for (uint32_t ip = 0u; ip < nap; ip++) {
        double al = m->prims[2u * (pa + ip) + 0u], c_a = m->prims[2u * (pa + ip) + 1u];
        for (uint32_t jp = 0u; jp < nbp; jp++) {
            double be = m->prims[2u * (pb + jp) + 0u], c_b = m->prims[2u * (pb + jp) + 1u];
            double gp = al + be;
            double kab = exp(-(al * be / gp) * r2_ab);
            double px = (al * ax + be * bx) / gp, py = (al * ay + be * by) / gp, pz = (al * az + be * bz) / gp;
            for (uint32_t kp = 0u; kp < ncp; kp++) {
                double ga = m->prims[2u * (pc + kp) + 0u], c_c = m->prims[2u * (pc + kp) + 1u];
                for (uint32_t lp = 0u; lp < ndp; lp++) {
                    double de = m->prims[2u * (pd + lp) + 0u], c_d = m->prims[2u * (pd + lp) + 1u];
                    double gq = ga + de;
                    double kcd = exp(-(ga * de / gq) * r2_cd);
                    double qx = (ga * cx + de * dx) / gq, qy = (ga * cy + de * dy) / gq, qz = (ga * cz + de * dz) / gq;
                    double rho = (gp * gq) / (gp + gq);
                    double pref = (CHEM_TEST_TWO_PI_5_2 / (gp * gq * sqrt(gp + gq))) *
                                  c_a * c_b * c_c * c_d * kab * kcd;
                    double ssum = 0.0;
                    for (int t = 0; t <= lxa + lxb; t++) {
                        double ex1 = ref_e1d(lxa, lxb, t, px - ax, px - bx, 0.5 / gp);
                        for (int u = 0; u <= lya + lyb; u++) {
                            double ey1 = ref_e1d(lya, lyb, u, py - ay, py - by, 0.5 / gp);
                            for (int v = 0; v <= lza + lzb; v++) {
                                double ez1 = ref_e1d(lza, lzb, v, pz - az, pz - bz, 0.5 / gp);
                                double b1 = ex1 * ey1 * ez1;
                                for (int tau = 0; tau <= lxc + lxd; tau++) {
                                    double ex2 = ref_e1d(lxc, lxd, tau, qx - cx, qx - dx, 0.5 / gq);
                                    for (int nu_i = 0; nu_i <= lyc + lyd; nu_i++) {
                                        double ey2 = ref_e1d(lyc, lyd, nu_i, qy - cy, qy - dy, 0.5 / gq);
                                        for (int phi = 0; phi <= lzc + lzd; phi++) {
                                            double ez2 = ref_e1d(lzc, lzd, phi, qz - cz, qz - dz, 0.5 / gq);
                                            double sgn = ((tau + nu_i + phi) & 1) ? -1.0 : 1.0;
                                            ssum += b1 * sgn * ex2 * ey2 * ez2 *
                                                    ref_r3d(t + tau, u + nu_i, v + phi, 0,
                                                            rho, px - qx, py - qy, pz - qz);
                                        }
                                    }
                                }
                            }
                        }
                    }
                    total += pref * ssum;
                }
            }
        }
    }
    return total * nc_all;
}

// Pure-double reference RHF-SCF using baremetal bm_cpu_eigen_dsyevd.
static double ref_rhf_scf_f64(const test_mol *m, double *P_out)
{
    const uint32_t n = m->basis.n_bf;
    const uint32_t nn = n * n;
    const uint32_t n_occ = m->n_electrons / 2u;
    double *S = (double *)calloc(nn, sizeof(double));
    double *T = (double *)calloc(nn, sizeof(double));
    double *V = (double *)calloc(nn, sizeof(double));
    double *H = (double *)calloc(nn, sizeof(double));
    double *X = (double *)calloc(nn, sizeof(double));
    double *U = (double *)calloc(nn, sizeof(double));
    double *W = (double *)calloc(nn, sizeof(double));
    double *F = (double *)calloc(nn, sizeof(double));
    double *P = (double *)calloc(nn, sizeof(double));
    double *C = (double *)calloc(nn, sizeof(double));
    double *eig = (double *)calloc(n, sizeof(double));
    double *eri = (double *)calloc((size_t)nn * nn, sizeof(double));

    ref_one_electron_f64(m, S, T, V);
    for (uint32_t i = 0u; i < nn; i++) H[i] = T[i] + V[i];
    for (uint32_t a = 0u; a < n; a++)
        for (uint32_t b = 0u; b < n; b++)
            for (uint32_t c = 0u; c < n; c++)
                for (uint32_t d = 0u; d < n; d++)
                    eri[((size_t)(a * n + b)) * nn + (c * n + d)] =
                        ref_eri_bf_f64(m, a, b, c, d);

    double e_nuc = 0.0;
    for (uint32_t a = 0u; a < m->basis.n_atoms; a++) {
        for (uint32_t c = a + 1u; c < m->basis.n_atoms; c++) {
            double dx = m->atoms[4u * a + 0u] - m->atoms[4u * c + 0u];
            double dy = m->atoms[4u * a + 1u] - m->atoms[4u * c + 1u];
            double dz = m->atoms[4u * a + 2u] - m->atoms[4u * c + 2u];
            e_nuc += ((double)m->atoms[4u * a + 3u] * (double)m->atoms[4u * c + 3u]) /
                     sqrt(dx * dx + dy * dy + dz * dz);
        }
    }

    memcpy(U, S, nn * sizeof(double));
    bm_cpu_eigen_dsyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n, U, n, eig, 1u);
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            double acc = 0.0;
            for (uint32_t k = 0u; k < n; k++) {
                acc += U[i * n + k] * U[j * n + k] / sqrt(eig[k]);
            }
            X[i * n + j] = acc;
        }
    }

    // Core guess
    for (uint32_t i = 0u; i < n; i++)
        for (uint32_t j = 0u; j < n; j++) {
            double s = 0.0;
            for (uint32_t p = 0u; p < n; p++)
                for (uint32_t q = 0u; q < n; q++)
                    s += X[i * n + p] * H[p * n + q] * X[q * n + j];
            W[i * n + j] = s;
        }
    bm_cpu_eigen_dsyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n, W, n, eig, 1u);
    for (uint32_t i = 0u; i < n; i++)
        for (uint32_t j = 0u; j < n; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < n; k++) s += X[i * n + k] * W[k * n + j];
            C[i * n + j] = s;
        }
    for (uint32_t i = 0u; i < n; i++)
        for (uint32_t j = 0u; j < n; j++) {
            double s = 0.0;
            for (uint32_t k = 0u; k < n_occ; k++) s += 2.0 * C[i * n + k] * C[j * n + k];
            P[i * n + j] = s;
        }

    double e_elec = 0.0, e_prev = 0.0;
    for (uint32_t it = 0u; it < 80u; it++) {
        for (uint32_t a = 0u; a < n; a++) {
            for (uint32_t b = 0u; b < n; b++) {
                double g = 0.0;
                for (uint32_t c = 0u; c < n; c++) {
                    for (uint32_t d = 0u; d < n; d++) {
                        double jv = eri[((size_t)(a * n + b)) * nn + (c * n + d)];
                        double kv = eri[((size_t)(a * n + c)) * nn + (b * n + d)];
                        g += P[c * n + d] * (jv - 0.5 * kv);
                    }
                }
                F[a * n + b] = H[a * n + b] + g;
            }
        }
        e_elec = 0.0;
        for (uint32_t i = 0u; i < nn; i++) e_elec += 0.5 * P[i] * (H[i] + F[i]);
        if (it > 0u && fabs(e_elec - e_prev) < 1.0e-12) break;
        e_prev = e_elec;

        for (uint32_t i = 0u; i < n; i++)
            for (uint32_t j = 0u; j < n; j++) {
                double s = 0.0;
                for (uint32_t p = 0u; p < n; p++)
                    for (uint32_t q = 0u; q < n; q++)
                        s += X[i * n + p] * F[p * n + q] * X[q * n + j];
                W[i * n + j] = s;
            }
        bm_cpu_eigen_dsyevd(BM_EIGEN_VECTORS, BM_EIGEN_LOWER, n, W, n, eig, 1u);
        for (uint32_t i = 0u; i < n; i++)
            for (uint32_t j = 0u; j < n; j++) {
                double s = 0.0;
                for (uint32_t k = 0u; k < n; k++) s += X[i * n + k] * W[k * n + j];
                C[i * n + j] = s;
            }
        for (uint32_t i = 0u; i < n; i++)
            for (uint32_t j = 0u; j < n; j++) {
                double s = 0.0;
                for (uint32_t k = 0u; k < n_occ; k++) s += 2.0 * C[i * n + k] * C[j * n + k];
                P[i * n + j] = s;
            }
    }
    if (P_out != NULL) memcpy(P_out, P, nn * sizeof(double));
    free(S); free(T); free(V); free(H); free(X); free(U);
    free(W); free(F); free(P); free(C); free(eig); free(eri);
    return e_elec + e_nuc;
}

// Builds a deterministic 3D Cartesian/product quadrature grid around molecule
// for exact DFT density normalization & functional derivative tests.
static float *make_mol_grid(uint32_t n_side, float half_box, uint32_t *n_out)
{
    const uint32_t ng = n_side * n_side * n_side;
    float *g = (float *)malloc((size_t)ng * 4u * sizeof(float));
    const float h = (2.0f * half_box) / (float)n_side;
    const float dv = h * h * h;
    uint32_t idx = 0u;
    for (uint32_t iz = 0u; iz < n_side; iz++) {
        float z = -half_box + ((float)iz + 0.5f) * h;
        for (uint32_t iy = 0u; iy < n_side; iy++) {
            float y = -half_box + ((float)iy + 0.5f) * h;
            for (uint32_t ix = 0u; ix < n_side; ix++) {
                float x = -half_box + ((float)ix + 0.5f) * h;
                g[4u * idx + 0u] = x;
                g[4u * idx + 1u] = y;
                g[4u * idx + 2u] = z;
                g[4u * idx + 3u] = dv;
                idx++;
            }
        }
    }
    *n_out = ng;
    return g;
}

// ---------------------------------------------------------------------------
// Non-HW CPU Verification Tests
// ---------------------------------------------------------------------------

static void test_cpu_validation_and_priority(void)
{
    CHECK(bm_chem_shell_ncart(0u) == 1u, "ncart(0)");
    CHECK(bm_chem_shell_ncart(1u) == 3u, "ncart(1)");
    CHECK(bm_chem_shell_ncart(2u) == 6u, "ncart(2)");
    CHECK(bm_chem_shell_ncart(3u) == 0u, "ncart(3)");

    float out[9];
    CHECK(bm_chem_boys_f32(0u, 1.0f, NULL) == BM_ERR_ARG, "boys NULL");
    CHECK(bm_chem_boys_f32(9u, 1.0f, out) == BM_ERR_RANGE, "boys m>8");
    CHECK(bm_chem_boys_f32(0u, -0.1f, out) == BM_ERR_RANGE, "boys T<0");
    CHECK(bm_chem_boys_f32(0u, NAN, out) == BM_ERR_NONFINITE, "boys NaN");
    CHECK(bm_chem_boys_f32(0u, INFINITY, out) == BM_ERR_NONFINITE, "boys +Inf");

    // Simultaneous NONFINITE + RANGE priority on shell_normalize & 1e & ERI & DFT
    float al_bad[2] = {-1.0f, NAN};
    float rc_ok[2] = {1.0f, 1.0f};
    float eff[2];
    CHECK(bm_chem_shell_normalize_f32(0u, 2u, al_bad, rc_ok, eff) ==
              BM_ERR_NONFINITE,
          "normalize NONFINITE overrides RANGE");

    test_mol h2 = make_h2_sto3g();
    float s_m[4], t_m[4], v_m[4];
    bm_chem_one_electron_params oep = {h2.basis, 0u, 0u};
    // Overlap rejection
    CHECK(bm_cpu_chem_one_electron_f32(h2.atoms, h2.sgeom, h2.smeta, h2.prims,
                                       s_m, s_m, v_m, &oep, NULL) == BM_ERR_ARG,
          "1e output overlap");
    // Unknown flag
    oep.flags = 1u;
    CHECK(bm_cpu_chem_one_electron_f32(h2.atoms, h2.sgeom, h2.smeta, h2.prims,
                                       s_m, t_m, v_m, &oep, NULL) == BM_ERR_ARG,
          "1e unknown flag");
    oep.flags = 0u;
    // Simultaneous invalid L (RANGE) + NaN coordinate (NONFINITE)
    h2.smeta[0] = 9u;
    h2.atoms[0] = NAN;
    CHECK(bm_cpu_chem_one_electron_f32(h2.atoms, h2.sgeom, h2.smeta, h2.prims,
                                       s_m, t_m, v_m, &oep, NULL) ==
              BM_ERR_NONFINITE,
          "1e NONFINITE > RANGE");
    // Fix NaN -> now RANGE
    h2.atoms[0] = 0.0f;
    CHECK(bm_cpu_chem_one_electron_f32(h2.atoms, h2.sgeom, h2.smeta, h2.prims,
                                       s_m, t_m, v_m, &oep, NULL) ==
              BM_ERR_RANGE,
          "1e invalid L -> RANGE");

    // ERI simultaneous out-of-range quartet + NaN prim -> NONFINITE
    h2.smeta[0] = 0u;
    h2.prims[0] = NAN;
    uint32_t bad_q[4] = {99u, 0u, 0u, 0u};
    float eri_v[1];
    bm_chem_eri_params erip = {h2.basis, 1u, 0.0f, 0u, 0u};
    CHECK(bm_cpu_chem_eri_f32(h2.sgeom, h2.smeta, h2.prims, bad_q, eri_v, &erip,
                              NULL) == BM_ERR_NONFINITE,
          "ERI NONFINITE > RANGE");
    h2.prims[0] = k_sto3g_h1s_a[0];
    CHECK(bm_cpu_chem_eri_f32(h2.sgeom, h2.smeta, h2.prims, bad_q, eri_v, &erip,
                              NULL) == BM_ERR_RANGE,
          "ERI OOB quartet -> RANGE");

    // DFT simultaneous negative weight + NaN grid coord -> NONFINITE
    float grid_bad[8] = {0.0f, 0.0f, 0.0f, -1.0f, NAN, 0.0f, 0.0f, 1.0f};
    float P[4] = {1.0f, 0.0f, 0.0f, 1.0f}, vxc[4];
    bm_chem_dft_xc_params dftp = {h2.basis, 2u, BM_CHEM_XC_PBE, 0.0f, 0u, 0u};
    CHECK(bm_cpu_chem_dft_xc_f32(h2.sgeom, h2.smeta, h2.prims, grid_bad, P, vxc,
                                 NULL, &dftp, NULL) == BM_ERR_NONFINITE,
          "DFT NONFINITE > RANGE");
    grid_bad[4] = 0.0f;
    CHECK(bm_cpu_chem_dft_xc_f32(h2.sgeom, h2.smeta, h2.prims, grid_bad, P, vxc,
                                 NULL, &dftp, NULL) == BM_ERR_RANGE,
          "DFT neg weight -> RANGE");

    // SCF coincident nuclei -> RANGE
    h2.atoms[6] = 0.0f;
    float eps[2];
    bm_chem_rhf_scf_params scfp = {h2.basis, 2u, 10u, 0u, 0.0f, 0.0f, 0.0f, 0u, 0u};
    CHECK(bm_cpu_chem_rhf_scf_f32(h2.atoms, h2.sgeom, h2.smeta, h2.prims, vxc,
                                  NULL, eps, NULL, NULL, &scfp, NULL) ==
              BM_ERR_RANGE,
          "SCF coincident nuclei -> RANGE");
    test_mol_free(&h2);
}

static void test_cpu_boys_accuracy(void)
{
    uint32_t worst_ulp = 0u;
    double worst_t = 0.0;
    uint32_t worst_m = 0u;

    // Dense stratified sweep across [0, 36] + boundary + asymptotic up to 1e35.
    double ts[2048];
    uint32_t nt = 0u;
    ts[nt++] = 0.0;
    ts[nt++] = 1.0e-7;
    ts[nt++] = 1.0e-4;
    for (uint32_t i = 0u; i < 1440u; i++) {
        ts[nt++] = 36.0 * ((double)i + 0.37) / 1440.0;
    }
    ts[nt++] = 35.9999;
    ts[nt++] = 36.0;
    ts[nt++] = 36.0001;
    for (int e = 2; e <= 35; e++) {
        ts[nt++] = pow(10.0, (double)e);
        ts[nt++] = 3.7 * pow(10.0, (double)e);
    }

    for (uint32_t i = 0u; i < nt; i++) {
        float Tf = (float)ts[i];
        float f32[9];
        double f64[9];
        CHECK(bm_chem_boys_f32(8u, Tf, f32) == BM_OK, "boys_f32 T=%g", ts[i]);
        CHECK(bm_chem_boys_f64(8u, (double)Tf, f64) == BM_OK, "boys_f64 T=%g", ts[i]);
        for (uint32_t m = 0u; m <= 8u; m++) {
            double exact = ref_boys_f64(m, (double)Tf);
            float exact_f = (float)exact;
            uint32_t u = ulp_dist_f32(f32[m], exact_f);
            if (exact_f > FLT_MIN && u > worst_ulp) {
                worst_ulp = u;
                worst_t = (double)Tf;
                worst_m = m;
            }
            CHECK(exact_f <= FLT_MIN || u <= 2u,
                  "boys_f32 ULP=%u > 2 at m=%u T=%g (got=%.8e ref=%.8e)", u, m,
                  (double)Tf, f32[m], exact_f);
            if (exact > 1.0e-300) {
                double rel64 = fabs(f64[m] - exact) / exact;
                CHECK(rel64 < 1.0e-14, "boys_f64 rel=%g at m=%u T=%g", rel64, m,
                      (double)Tf);
            }
        }
    }
    printf("  [PASS] Boys F_m(T) m=0..8 across %u points: max_ulp=%u (at m=%u T=%g)\n",
           nt, worst_ulp, worst_m, worst_t);
}

static void test_cpu_one_electron_and_eri_and_fock(void)
{
    // Polarized H2O + d-shell on O (s, p, d shells, n_bf = 13).
    test_mol mol = make_h2o_sto3g(1);
    const uint32_t n = mol.basis.n_bf;
    const size_t nn = (size_t)n * n;

    float *S = (float *)calloc(nn, sizeof(float));
    float *T = (float *)calloc(nn, sizeof(float));
    float *V = (float *)calloc(nn, sizeof(float));
    double *S_ref = (double *)calloc(nn, sizeof(double));
    double *T_ref = (double *)calloc(nn, sizeof(double));
    double *V_ref = (double *)calloc(nn, sizeof(double));

    bm_chem_one_electron_params oep = {mol.basis, 0u, 0u};
    bm_chem_info info;
    CHECK(bm_cpu_chem_one_electron_f32(mol.atoms, mol.sgeom, mol.smeta,
                                       mol.prims, S, T, V, &oep, &info) ==
              BM_OK,
          "cpu 1e H2O+d");
    ref_one_electron_f64(&mol, S_ref, T_ref, V_ref);

    double err_s = rel_l2_f32_vs_f64(S, S_ref, nn);
    double err_t = rel_l2_f32_vs_f64(T, T_ref, nn);
    double err_v = rel_l2_f32_vs_f64(V, V_ref, nn);
    CHECK(err_s < 1.0e-5 && err_t < 1.0e-5 && err_v < 1.0e-5,
          "1e parity S=%g T=%g V=%g", err_s, err_t, err_v);

    // Exact symmetry, unity diagonal S_mm = 1, V_mm < 0, SPD S and T.
    for (uint32_t i = 0u; i < n; i++) {
        CHECK(fabsf(S[i * n + i] - 1.0f) < 1.0e-5f, "S[%u,%u]=%g != 1", i, i,
              S[i * n + i]);
        CHECK(V[i * n + i] < 0.0f, "V[%u,%u]=%g >= 0", i, i, V[i * n + i]);
        for (uint32_t j = i + 1u; j < n; j++) {
            CHECK(S[i * n + j] == S[j * n + i], "S symmetry");
            CHECK(T[i * n + j] == T[j * n + i], "T symmetry");
            CHECK(V[i * n + j] == V[j * n + i], "V symmetry");
        }
    }
    float *eig_buf = (float *)malloc(nn * sizeof(float));
    float *w = (float *)malloc(n * sizeof(float));
    memcpy(eig_buf, S, nn * sizeof(float));
    CHECK(bm_cpu_eigen_ssyevd(BM_EIGEN_VALUES_ONLY, BM_EIGEN_LOWER, n, eig_buf,
                              n, w, 1u) == BM_OK,
          "S eig");
    CHECK(w[0] > 0.0f, "S min eig=%g <= 0", w[0]);
    memcpy(eig_buf, T, nn * sizeof(float));
    CHECK(bm_cpu_eigen_ssyevd(BM_EIGEN_VALUES_ONLY, BM_EIGEN_LOWER, n, eig_buf,
                              n, w, 1u) == BM_OK,
          "T eig");
    CHECK(w[0] > 0.0f, "T min eig=%g <= 0", w[0]);
    printf("  [PASS] 1e (s/p/d n_bf=%u): rel_l2 S=%.2e T=%.2e V=%.2e, SPD & diag=1\n",
           n, err_s, err_t, err_v);

    // 4-Center ERI: test all 8-fold permutations + mixed (dd|dd), (dp|pd), (ss|ss).
    uint32_t q_list[128 * 4];
    uint32_t nq = 0u;
    // Representative quartets spanning s (0,1,5,6), p (2,3,4), d (7..12).
    const uint32_t reps[6][4] = {
        {0u, 0u, 0u, 0u}, // (ss|ss)
        {0u, 5u, 1u, 6u}, // 4-center (ss|ss)
        {2u, 3u, 4u, 2u}, // (pp|pp)
        {7u, 8u, 9u, 10u}, // (dd|dd)
        {7u, 2u, 8u, 5u}, // (dp|ds)
        {11u, 4u, 12u, 3u}, // (dp|dp)
    };
    for (uint32_t r = 0u; r < 6u; r++) {
        uint32_t a = reps[r][0], b = reps[r][1], c = reps[r][2], d = reps[r][3];
        uint32_t perms[8][4] = {
            {a, b, c, d}, {b, a, c, d}, {a, b, d, c}, {b, a, d, c},
            {c, d, a, b}, {d, c, a, b}, {c, d, b, a}, {d, c, b, a}};
        for (uint32_t p = 0u; p < 8u; p++) {
            q_list[4u * nq + 0u] = perms[p][0];
            q_list[4u * nq + 1u] = perms[p][1];
            q_list[4u * nq + 2u] = perms[p][2];
            q_list[4u * nq + 3u] = perms[p][3];
            nq++;
        }
    }
    // Add self-repulsion diagonal quartets (mu nu | mu nu) > 0.
    for (uint32_t i = 0u; i < n; i++) {
        uint32_t j = (i + 3u) % n;
        q_list[4u * nq + 0u] = i;
        q_list[4u * nq + 1u] = j;
        q_list[4u * nq + 2u] = i;
        q_list[4u * nq + 3u] = j;
        nq++;
    }
    float *eri_got = (float *)calloc(nq, sizeof(float));
    double *eri_ref = (double *)calloc(nq, sizeof(double));
    bm_chem_eri_params erip = {mol.basis, nq, 0.0f, 0u, 0u};
    CHECK(bm_cpu_chem_eri_f32(mol.sgeom, mol.smeta, mol.prims, q_list, eri_got,
                              &erip, &info) == BM_OK,
          "cpu ERI H2O+d");
    for (uint32_t q = 0u; q < nq; q++) {
        eri_ref[q] = ref_eri_bf_f64(&mol, q_list[4u * q + 0u], q_list[4u * q + 1u],
                                    q_list[4u * q + 2u], q_list[4u * q + 3u]);
    }
    double err_eri = rel_l2_f32_vs_f64(eri_got, eri_ref, nq);
    CHECK(err_eri < 1.0e-5, "ERI rel_l2=%g", err_eri);
    // Check exact 8-fold symmetry
    for (uint32_t r = 0u; r < 6u; r++) {
        float v0 = eri_got[8u * r];
        for (uint32_t p = 1u; p < 8u; p++) {
            float vp = eri_got[8u * r + p];
            CHECK(fabsf(vp - v0) <= 1.0e-5f * (1.0f + fabsf(v0)),
                  "8-fold sym r=%u p=%u got=%g base=%g", r, p, vp, v0);
        }
    }
    // Check self-repulsion positivity
    for (uint32_t q = 48u; q < nq; q++) {
        CHECK(eri_got[q] > 0.0f, "self-repulsion (%u) = %g <= 0", q, eri_got[q]);
    }
    // Check exact analytical closed-form single-primitive (ss|ss)
    {
        float ag[4] = {0.0f, 0.0f, 0.0f, 0.0f};
        float bg[4] = {0.5f, -0.3f, 0.2f, 0.0f};
        float cg[4] = {-0.2f, 0.7f, -0.1f, 0.0f};
        float dg[4] = {0.4f, 0.1f, -0.6f, 0.0f};
        float sg4[16];
        memcpy(sg4 + 0, ag, 16); memcpy(sg4 + 4, bg, 16);
        memcpy(sg4 + 8, cg, 16); memcpy(sg4 + 12, dg, 16);
        uint32_t sm4[16] = {0u, 0u, 1u, 0u, 0u, 1u, 1u, 1u,
                            0u, 2u, 1u, 2u, 0u, 3u, 1u, 3u};
        float als[4] = {0.9f, 1.3f, 0.7f, 1.1f};
        float pr4[8];
        for (int k = 0; k < 4; k++) {
            float one = 1.0f, ef = 0.0f;
            bm_chem_shell_normalize_f32(0u, 1u, &als[k], &one, &ef);
            pr4[2 * k] = als[k];
            pr4[2 * k + 1] = ef;
        }
        uint32_t q1[4] = {0u, 1u, 2u, 3u};
        float got1 = 0.0f;
        bm_chem_eri_params p1 = {{0u, 4u, 4u, 4u}, 1u, 0.0f, 1u, 0u};
        CHECK(bm_cpu_chem_eri_f32(sg4, sm4, pr4, q1, &got1, &p1, NULL) == BM_OK,
              "closed-form (ss|ss)");
        double gp = als[0] + als[1], gq = als[2] + als[3];
        double r2ab = 0.5*0.5 + 0.3*0.3 + 0.2*0.2;
        double r2cd = (-0.6)*(-0.6) + 0.6*0.6 + 0.5*0.5;
        double px = (als[1]*0.5)/gp, py = (als[1]*(-0.3))/gp, pz = (als[1]*0.2)/gp;
        double qx = (als[2]*(-0.2)+als[3]*0.4)/gq, qy = (als[2]*0.7+als[3]*0.1)/gq, qz = (als[2]*(-0.1)+als[3]*(-0.6))/gq;
        double rho = (gp*gq)/(gp+gq);
        double T_v = rho*((px-qx)*(px-qx) + (py-qy)*(py-qy) + (pz-qz)*(pz-qz));
        double closed = (CHEM_TEST_TWO_PI_5_2 / (gp * gq * sqrt(gp + gq))) *
                        exp(-(als[0]*als[1]/gp)*r2ab) * exp(-(als[2]*als[3]/gq)*r2cd) *
                        (double)pr4[1] * (double)pr4[3] * (double)pr4[5] * (double)pr4[7] *
                        ref_boys_f64(0u, T_v);
        CHECK(fabs((double)got1 - closed) / fabs(closed) < 1.0e-6,
              "(ss|ss) closed form got=%g ref=%g", got1, closed);
    }
    printf("  [PASS] ERI (s/p/d + closed-form (ss|ss) + 8-fold sym): rel_l2=%.2e\n",
           err_eri);

    // Direct J & K Fock build vs dense O(N^4) pure-double contraction
    float *P = (float *)calloc(nn, sizeof(float));
    float *J_got = (float *)calloc(nn, sizeof(float));
    float *K_got = (float *)calloc(nn, sizeof(float));
    double *J_ref = (double *)calloc(nn, sizeof(double));
    double *K_ref = (double *)calloc(nn, sizeof(double));
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = i; j < n; j++) {
            float v = (i == j) ? (0.4f + 0.05f * (float)i)
                               : (0.08f * sinf((float)(i * 7u + j * 13u + 1u)));
            P[i * n + j] = v;
            P[j * n + i] = v;
        }
    }
    bm_chem_fock_params fp = {mol.basis, 1.0e-10f, 0u, 0u};
    CHECK(bm_cpu_chem_fock_build_f32(mol.sgeom, mol.smeta, mol.prims, P, J_got,
                                     K_got, &fp, &info) == BM_OK,
          "cpu Fock H2O+d");
    for (uint32_t a = 0u; a < n; a++) {
        for (uint32_t b = a; b < n; b++) {
            double ja = 0.0, ka = 0.0;
            for (uint32_t c = 0u; c < n; c++) {
                for (uint32_t d = 0u; d < n; d++) {
                    double pv = (double)P[c * n + d];
                    ja += ref_eri_bf_f64(&mol, a, b, c, d) * pv;
                    ka += ref_eri_bf_f64(&mol, a, c, b, d) * pv;
                }
            }
            J_ref[a * n + b] = J_ref[b * n + a] = ja;
            K_ref[a * n + b] = K_ref[b * n + a] = ka;
        }
    }
    double err_j = rel_l2_f32_vs_f64(J_got, J_ref, nn);
    double err_k = rel_l2_f32_vs_f64(K_got, K_ref, nn);
    CHECK(err_j < 1.0e-5 && err_k < 1.0e-5, "Fock parity J=%g K=%g", err_j, err_k);
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = i + 1u; j < n; j++) {
            CHECK(J_got[i * n + j] == J_got[j * n + i], "J symmetry");
            CHECK(K_got[i * n + j] == K_got[j * n + i], "K symmetry");
        }
    }
    printf("  [PASS] Direct J/K Fock vs dense O(N^4) (s/p/d n_bf=%u): J=%.2e K=%.2e\n",
           n, err_j, err_k);

    // Regression: BM_CHEM_MAX_PRIM = 16 -> 16*16 = 256 primitive pairs (no uint8 wrap)
    {
        test_mol mp = make_max_prim_mol();
        float P16[4] = {1.0f, 0.25f, 0.25f, 1.0f};
        float J16[4] = {0}, K16[4] = {0};
        double J16_ref[4] = {0}, K16_ref[4] = {0};
        bm_chem_fock_params fp16 = {mp.basis, 0.0f, 0u, 0u};
        CHECK(bm_cpu_chem_fock_build_f32(mp.sgeom, mp.smeta, mp.prims, P16,
                                         J16, K16, &fp16, NULL) == BM_OK,
              "cpu Fock max-prim (16x16=256)");
        for (uint32_t a = 0u; a < 2u; a++) {
            for (uint32_t b = 0u; b < 2u; b++) {
                double ja = 0.0, ka = 0.0;
                for (uint32_t c = 0u; c < 2u; c++) {
                    for (uint32_t d = 0u; d < 2u; d++) {
                        ja += ref_eri_bf_f64(&mp, a, b, c, d) * (double)P16[c * 2u + d];
                        ka += ref_eri_bf_f64(&mp, a, c, b, d) * (double)P16[c * 2u + d];
                    }
                }
                J16_ref[a * 2u + b] = ja;
                K16_ref[a * 2u + b] = ka;
            }
        }
        CHECK(J16[0] > 0.1f && K16[0] > 0.1f, "cpu max-prim non-zero J=%g K=%g",
              J16[0], K16[0]);
        CHECK(rel_l2_f32_vs_f64(J16, J16_ref, 4u) < 1.0e-5 &&
                  rel_l2_f32_vs_f64(K16, K16_ref, 4u) < 1.0e-5,
              "cpu max-prim Fock parity");
        test_mol_free(&mp);
    }

    free(S); free(T); free(V); free(S_ref); free(T_ref); free(V_ref);
    free(eig_buf); free(w); free(eri_got); free(eri_ref);
    free(P); free(J_got); free(K_got); free(J_ref); free(K_ref);
    test_mol_free(&mol);
}

static void check_scf_invariants(const char *label, const test_mol *m,
                                 const float *P, const float *F,
                                 const bm_chem_info *info, double e_ref,
                                 double tol_e)
{
    const uint32_t n = m->basis.n_bf;
    const size_t nn = (size_t)n * n;
    double *S_ref = (double *)calloc(nn, sizeof(double));
    double *T_ref = (double *)calloc(nn, sizeof(double));
    double *V_ref = (double *)calloc(nn, sizeof(double));
    ref_one_electron_f64(m, S_ref, T_ref, V_ref);

    // 1. Electron count Tr(P S) = N_e
    double tr_ps = 0.0;
    for (uint32_t i = 0u; i < n; i++)
        for (uint32_t j = 0u; j < n; j++)
            tr_ps += (double)P[i * n + j] * S_ref[j * n + i];

    // 2. Idempotency ||P S P - 2 P||_F
    double idemp2 = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            double psp = 0.0;
            for (uint32_t a = 0u; a < n; a++)
                for (uint32_t b = 0u; b < n; b++)
                    psp += (double)P[i * n + a] * S_ref[a * n + b] * (double)P[b * n + j];
            double d = psp - 2.0 * (double)P[i * n + j];
            idemp2 += d * d;
        }
    }
    double idemp = sqrt(idemp2);

    // 3. Commutator ||F P S - S P F||_F
    double comm2 = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = 0u; j < n; j++) {
            double fps = 0.0, spf = 0.0;
            for (uint32_t a = 0u; a < n; a++) {
                for (uint32_t b = 0u; b < n; b++) {
                    fps += (double)F[i * n + a] * (double)P[a * n + b] * S_ref[b * n + j];
                    spf += S_ref[i * n + a] * (double)P[a * n + b] * (double)F[b * n + j];
                }
            }
            double d = fps - spf;
            comm2 += d * d;
        }
    }
    double comm = sqrt(comm2);

    CHECK(info->scf_converged == 1, "%s did not converge", label);
    CHECK(fabs(info->e_tot - e_ref) < tol_e,
          "%s E_tot=%.8f vs ref=%.8f (diff=%.2e)", label, info->e_tot, e_ref,
          fabs(info->e_tot - e_ref));
    CHECK(fabs(tr_ps - (double)m->n_electrons) < 1.0e-4,
          "%s Tr(PS)=%.6f vs Ne=%u", label, tr_ps, m->n_electrons);
    CHECK(idemp < 1.0e-4, "%s ||PSP-2P||=%.2e", label, idemp);
    CHECK(comm < 2.0e-4, "%s ||FPS-SPF||=%.2e", label, comm);
    printf("  [PASS] RHF-SCF %-10s: E_tot=%.6f Ha (ref=%.6f) iters=%u Tr(PS)=%.5f idemp=%.1e comm=%.1e\n",
           label, info->e_tot, e_ref, info->scf_iters, tr_ps, idemp, comm);

    free(S_ref); free(T_ref); free(V_ref);
}

static void test_cpu_rhf_scf_molecules(void)
{
    // 1. H2 STO-3G (-1.1167 Ha)
    {
        test_mol h2 = make_h2_sto3g();
        double e_ref = ref_rhf_scf_f64(&h2, NULL);
        CHECK(fabs(e_ref - (-1.1167143)) < 2.0e-4, "H2 published ref=%.6f", e_ref);
        float P[4], F[4], eps[2], C[4], en[4];
        bm_chem_rhf_scf_params sp = {h2.basis, 2u, 30u, 8u, 1e-6f, 1e-5f, 1e-10f, 0u, 0u};
        bm_chem_info info;
        CHECK(bm_cpu_chem_rhf_scf_f32(h2.atoms, h2.sgeom, h2.smeta, h2.prims,
                                      P, F, eps, C, en, &sp, &info) == BM_OK,
              "cpu SCF H2");
        check_scf_invariants("H2", &h2, P, F, &info, e_ref, 1.0e-5);
        test_mol_free(&h2);
    }
    // 2. HeH+ STO-3G (Hehre-Stewart-Pople zeta_He=1.69, R=1.4632 Bohr -> -2.8418 Ha)
    {
        test_mol heh = make_hehp_sto3g();
        double e_ref = ref_rhf_scf_f64(&heh, NULL);
        CHECK(fabs(e_ref - (-2.841837)) < 1.0e-4, "HeH+ published ref=%.6f", e_ref);
        float P[4], F[4], eps[2], C[4], en[4];
        bm_chem_rhf_scf_params sp = {heh.basis, 2u, 30u, 8u, 1e-6f, 1e-5f, 1e-10f, 0u, 0u};
        bm_chem_info info;
        CHECK(bm_cpu_chem_rhf_scf_f32(heh.atoms, heh.sgeom, heh.smeta, heh.prims,
                                      P, F, eps, C, en, &sp, &info) == BM_OK,
              "cpu SCF HeH+");
        check_scf_invariants("HeH+", &heh, P, F, &info, e_ref, 1.0e-5);
        test_mol_free(&heh);
    }
    // 3. H2O STO-3G (-74.9629 Ha) + DIIS vs NO_DIIS comparison
    {
        test_mol h2o = make_h2o_sto3g(0);
        double e_ref = ref_rhf_scf_f64(&h2o, NULL);
        CHECK(fabs(e_ref - (-74.9629)) < 1.0e-3, "H2O published ref=%.6f", e_ref);
        float P[49], F[49], eps[7], C[49], en[4];
        bm_chem_rhf_scf_params sp = {h2o.basis, 10u, 50u, 8u, 1e-5f, 1e-5f, 1e-10f, 0u, 0u};
        bm_chem_info info_diis, info_plain;
        CHECK(bm_cpu_chem_rhf_scf_f32(h2o.atoms, h2o.sgeom, h2o.smeta, h2o.prims,
                                      P, F, eps, C, en, &sp, &info_diis) == BM_OK,
              "cpu SCF H2O DIIS");
        check_scf_invariants("H2O", &h2o, P, F, &info_diis, e_ref, 1.0e-4);

        sp.flags = BM_CHEM_FLAG_SCF_NO_DIIS;
        CHECK(bm_cpu_chem_rhf_scf_f32(h2o.atoms, h2o.sgeom, h2o.smeta, h2o.prims,
                                      P, F, eps, C, en, &sp, &info_plain) == BM_OK,
              "cpu SCF H2O plain");
        CHECK(info_diis.scf_iters <= info_plain.scf_iters,
              "DIIS iters=%u > plain=%u", info_diis.scf_iters, info_plain.scf_iters);
        test_mol_free(&h2o);
    }
    // 4. H2O + d-pol (s/p/d, n_bf=13)
    {
        test_mol h2od = make_h2o_sto3g(1);
        double e_ref = ref_rhf_scf_f64(&h2od, NULL);
        float P[169], F[169], eps[13], C[169], en[4];
        bm_chem_rhf_scf_params sp = {h2od.basis, 10u, 50u, 8u, 1e-6f, 1e-5f, 1e-10f, 0u, 0u};
        bm_chem_info info;
        CHECK(bm_cpu_chem_rhf_scf_f32(h2od.atoms, h2od.sgeom, h2od.smeta, h2od.prims,
                                      P, F, eps, C, en, &sp, &info) == BM_OK,
              "cpu SCF H2O+d");
        check_scf_invariants("H2O+d", &h2od, P, F, &info, e_ref, 2.0e-4);
        test_mol_free(&h2od);
    }
}

static void test_cpu_dft_xc_lda_pbe(void)
{
    // 1. Density normalization on H2 STO-3G over a 3D quadrature box [-5, 5]^3.
    {
        test_mol h2 = make_h2_sto3g();
        float P[4], F[4], eps[2];
        bm_chem_rhf_scf_params sp = {h2.basis, 2u, 30u, 8u, 1e-6f, 1e-5f, 1e-10f, 0u, 0u};
        CHECK(bm_cpu_chem_rhf_scf_f32(h2.atoms, h2.sgeom, h2.smeta, h2.prims,
                                      P, F, eps, NULL, NULL, &sp, NULL) == BM_OK,
              "H2 SCF for DFT");
        uint32_t ng = 0u;
        float *grid = make_mol_grid(28u, 5.5f, &ng);
        float vxc_lda[4], vxc_pbe[4], en_lda[2], en_pbe[2];
        bm_chem_info inf_lda, inf_pbe;
        bm_chem_dft_xc_params dp_lda = {h2.basis, ng, BM_CHEM_XC_LDA, 1e-12f, 0u, 0u};
        bm_chem_dft_xc_params dp_pbe = {h2.basis, ng, BM_CHEM_XC_PBE, 1e-12f, 0u, 0u};
        CHECK(bm_cpu_chem_dft_xc_f32(h2.sgeom, h2.smeta, h2.prims, grid, P,
                                     vxc_lda, en_lda, &dp_lda, &inf_lda) == BM_OK,
              "H2 DFT LDA");
        CHECK(bm_cpu_chem_dft_xc_f32(h2.sgeom, h2.smeta, h2.prims, grid, P,
                                     vxc_pbe, en_pbe, &dp_pbe, &inf_pbe) == BM_OK,
              "H2 DFT PBE");
        CHECK(fabs(inf_lda.n_elec_grid - 2.0) < 0.02,
              "H2 DFT N_e=%.5f vs 2.0", inf_lda.n_elec_grid);
        CHECK(inf_lda.e_xc < 0.0 && inf_pbe.e_xc < 0.0,
              "H2 E_xc negative: lda=%g pbe=%g", inf_lda.e_xc, inf_pbe.e_xc);
        printf("  [PASS] DFT H2 norm: N_e=%.5f E_xc(LDA)=%.5f E_xc(PBE)=%.5f Ha\n",
               inf_lda.n_elec_grid, inf_lda.e_xc, inf_pbe.e_xc);
        free(grid);
        test_mol_free(&h2);
    }

    // 2. Central finite-difference functional derivative parity dE_xc/dP_{mu,nu} == V^xc_{mu,nu}
    //    for BOTH LDA and PBE on mixed s/p/d H2O+d basis!
    {
        test_mol mol = make_h2o_sto3g(1);
        const uint32_t n = mol.basis.n_bf;
        const size_t nn = (size_t)n * n;
        float *P = (float *)calloc(nn, sizeof(float));
        float *P_pert = (float *)calloc(nn, sizeof(float));
        float *vxc = (float *)calloc(nn, sizeof(float));
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t j = i; j < n; j++) {
                float v = (i == j) ? (0.6f + 0.04f * (float)i)
                                   : (0.04f * cosf((float)(i * 5u + j * 11u)));
                P[i * n + j] = P[j * n + i] = v;
            }
        }
        uint32_t ng = 0u;
        float *grid = make_mol_grid(10u, 3.0f, &ng);
        const bm_chem_xc_functional funcs[2] = {BM_CHEM_XC_LDA, BM_CHEM_XC_PBE};
        const char *names[2] = {"LDA", "PBE"};
        for (int f = 0; f < 2; f++) {
            bm_chem_dft_xc_params dp = {mol.basis, ng, funcs[f], 1e-12f, 0u, 0u};
            bm_chem_info inf0;
            CHECK(bm_cpu_chem_dft_xc_f32(mol.sgeom, mol.smeta, mol.prims, grid,
                                         P, vxc, NULL, &dp, &inf0) == BM_OK,
                  "DFT FD base %s", names[f]);
            // Exact symmetry V^xc = (V^xc)^T
            for (uint32_t i = 0u; i < n; i++) {
                for (uint32_t j = i + 1u; j < n; j++) {
                    CHECK(vxc[i * n + j] == vxc[j * n + i], "Vxc symmetry %s", names[f]);
                }
            }
            // Test diagonal & off-diagonal pairs across s (0), p (2), d (7, 8)
            const uint32_t pairs[6][2] = {
                {0u, 0u}, {2u, 2u}, {7u, 7u}, {8u, 8u}, {1u, 2u}, {2u, 8u}};
            double max_rel = 0.0;
            const float delta = 5.0e-3f;
            for (int k = 0; k < 6; k++) {
                uint32_t mu = pairs[k][0], nu = pairs[k][1];
                memcpy(P_pert, P, nn * sizeof(float));
                P_pert[mu * n + nu] += delta;
                if (mu != nu) P_pert[nu * n + mu] += delta;
                bm_chem_info ip, im;
                float *dummy = (float *)malloc(nn * sizeof(float));
                bm_cpu_chem_dft_xc_f32(mol.sgeom, mol.smeta, mol.prims, grid,
                                       P_pert, dummy, NULL, &dp, &ip);
                memcpy(P_pert, P, nn * sizeof(float));
                P_pert[mu * n + nu] -= delta;
                if (mu != nu) P_pert[nu * n + mu] -= delta;
                bm_cpu_chem_dft_xc_f32(mol.sgeom, mol.smeta, mol.prims, grid,
                                       P_pert, dummy, NULL, &dp, &im);
                free(dummy);
                // Symmetric perturbation (E_{mu,nu} + E_{nu,mu}) yields 2*V_{mu,nu} for mu != nu.
                double fd = (ip.e_xc - im.e_xc) / (2.0 * (double)delta);
                double analytic = (mu == nu) ? (double)vxc[mu * n + nu]
                                             : 2.0 * (double)vxc[mu * n + nu];
                double rel = fabs(fd - analytic) / (fabs(analytic) + 1.0e-4);
                if (rel > max_rel) max_rel = rel;
                CHECK(rel < 2.0e-3, "DFT FD %s (%u,%u): fd=%.6f an=%.6f rel=%.2e",
                      names[f], mu, nu, fd, analytic, rel);
            }
            printf("  [PASS] DFT %s central-FD dE_xc/dP == V^xc (s/p/d): max_rel=%.2e\n",
                   names[f], max_rel);
        }
        free(grid); free(P); free(P_pert); free(vxc);
        test_mol_free(&mol);
    }
}

typedef struct cpu_tsan_arg {
    const test_mol *mol;
    const float *grid;
    uint32_t ng;
    int tid;
    int ok;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *v)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)v;
    const uint32_t n = a->mol->basis.n_bf;
    const size_t nn = (size_t)n * n;
    float *S = (float *)calloc(nn, sizeof(float));
    float *T = (float *)calloc(nn, sizeof(float));
    float *V = (float *)calloc(nn, sizeof(float));
    float *P = (float *)calloc(nn, sizeof(float));
    float *J = (float *)calloc(nn, sizeof(float));
    float *K = (float *)calloc(nn, sizeof(float));
    float *eps = (float *)calloc(n, sizeof(float));
    uint32_t qs[16] = {0, 0, 0, 0, 1, 2, 3, 4, 2, 3, 5, 6, 4, 5, 6, 0};
    float ev[4];
    int ok = 1;

    bm_chem_one_electron_params oep = {a->mol->basis, 2u, 0u};
    bm_chem_eri_params erip = {a->mol->basis, 4u, 1e-10f, 2u, 0u};
    bm_chem_fock_params fp = {a->mol->basis, 1e-10f, 2u, 0u};
    bm_chem_rhf_scf_params sp = {a->mol->basis, a->mol->n_electrons, 25u, 8u,
                                 1e-6f, 1e-5f, 1e-10f, 2u, 0u};
    bm_chem_dft_xc_params dp = {a->mol->basis, a->ng, BM_CHEM_XC_PBE, 1e-12f,
                                2u, 0u};

    for (int r = 0; r < 2; r++) {
        if (bm_cpu_chem_one_electron_f32(a->mol->atoms, a->mol->sgeom,
                                         a->mol->smeta, a->mol->prims, S, T, V,
                                         &oep, NULL) != BM_OK) ok = 0;
        if (bm_cpu_chem_eri_f32(a->mol->sgeom, a->mol->smeta, a->mol->prims, qs,
                                ev, &erip, NULL) != BM_OK) ok = 0;
        if (bm_cpu_chem_rhf_scf_f32(a->mol->atoms, a->mol->sgeom, a->mol->smeta,
                                    a->mol->prims, P, NULL, eps, NULL, NULL,
                                    &sp, NULL) != BM_OK) ok = 0;
        if (bm_cpu_chem_fock_build_f32(a->mol->sgeom, a->mol->smeta,
                                       a->mol->prims, P, J, K, &fp, NULL) != BM_OK) ok = 0;
        if (bm_cpu_chem_dft_xc_f32(a->mol->sgeom, a->mol->smeta, a->mol->prims,
                                   a->grid, P, J, NULL, &dp, NULL) != BM_OK) ok = 0;
    }
    free(S); free(T); free(V); free(P); free(J); free(K); free(eps);
    a->ok = ok;
    return NULL;
}

static void test_cpu_concurrency_tsan(void)
{
    test_mol h2o = make_h2o_sto3g(0);
    uint32_t ng = 0u;
    float *grid = make_mol_grid(6u, 3.0f, &ng);
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (cpu_tsan_arg){&h2o, grid, ng, i, 0};
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1, "CPU TSan thread %d failed", i);
    }
    printf("  [PASS] 4-thread CPU TSan stress across all 5 pillars\n");
    free(grid);
    test_mol_free(&h2o);
}

// ---------------------------------------------------------------------------
// Hardware GPU & Whole-Machine HETERO Tests (`test_chem hw`)
// ---------------------------------------------------------------------------

static id<MTLBuffer> mk_sh(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> mk_sh_copy(id<MTLDevice> dev, const void *src,
                                size_t bytes)
{
    id<MTLBuffer> b = mk_sh(dev, bytes);
    if (b != nil && src != NULL && bytes > 0u) memcpy(b.contents, src, bytes);
    return b;
}

static id<MTLBuffer> mk_priv(id<MTLDevice> dev, size_t bytes)
{
    size_t sz = bytes > 64u ? bytes : 64u;
    return [dev newBufferWithLength:sz options:MTLResourceStorageModePrivate];
}

static id<MTLBuffer> mk_priv_copy(id<MTLDevice> dev, id<MTLCommandQueue> q,
                                  const void *src, size_t bytes)
{
    id<MTLBuffer> st = mk_sh_copy(dev, src, bytes);
    id<MTLBuffer> pr = mk_priv(dev, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:st sourceOffset:0u toBuffer:pr destinationOffset:0u size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return pr;
}

static void read_priv(id<MTLDevice> dev, id<MTLCommandQueue> q,
                      id<MTLBuffer> pr, size_t off, void *dst, size_t bytes)
{
    id<MTLBuffer> st = mk_sh(dev, bytes);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:pr sourceOffset:off toBuffer:st destinationOffset:0u size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    memcpy(dst, st.contents, bytes);
}

static id<MTLBuffer> mk_canary_buf(id<MTLDevice> dev, size_t off,
                                   size_t payload_bytes, const void *src)
{
    const size_t total = off + payload_bytes + 64u;
    id<MTLBuffer> b = [dev newBufferWithLength:total
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, 0xA5, total);
    if (src != NULL && payload_bytes > 0u) {
        memcpy((uint8_t *)b.contents + off, src, payload_bytes);
    }
    return b;
}

static void check_canary_buf(const char *name, id<MTLBuffer> b, size_t off,
                             size_t payload_bytes)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        CHECK(p[i] == 0xA5u, "canary pre-guard corrupted in %s at %zu (got=0x%02x)",
              name, i, p[i]);
        if (p[i] != 0xA5u) break;
    }
    for (size_t i = off + payload_bytes; i < off + payload_bytes + 64u; i++) {
        CHECK(p[i] == 0xA5u, "canary post-guard corrupted in %s at %zu (got=0x%02x)",
              name, i, p[i]);
        if (p[i] != 0xA5u) break;
    }
}

static void test_hw_gpu_parity_and_scf(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_chem *eng = NULL;
    CHECK(bm_gpu_chem_create((__bridge void *)dev, (__bridge void *)q,
                             BM_CHEM_GPU, &eng, msg, sizeof msg) == BM_OK,
          "create GPU chem: %s", msg);
    if (eng == NULL) return;

    // 1. Polarized H2O+d (s/p/d, n_bf=13): all 5 pillars GPU vs CPU!
    {
        test_mol mol = make_h2o_sto3g(1);
        const uint32_t n = mol.basis.n_bf;
        const size_t nn = (size_t)n * n;
        const size_t mb = nn * sizeof(float);

        id<MTLBuffer> b_at = mk_sh_copy(dev, mol.atoms, mol.basis.n_atoms * 16u);
        id<MTLBuffer> b_sg = mk_sh_copy(dev, mol.sgeom, mol.basis.n_shells * 16u);
        id<MTLBuffer> b_sm = mk_sh_copy(dev, mol.smeta, mol.basis.n_shells * 16u);
        id<MTLBuffer> b_pr = mk_sh_copy(dev, mol.prims, mol.basis.n_prims * 8u);
        id<MTLBuffer> b_S = mk_sh(dev, mb), b_T = mk_sh(dev, mb), b_V = mk_sh(dev, mb);

        float *cS = (float *)calloc(nn, sizeof(float));
        float *cT = (float *)calloc(nn, sizeof(float));
        float *cV = (float *)calloc(nn, sizeof(float));
        bm_chem_one_electron_params oep = {mol.basis, 0u, 0u};
        bm_chem_info inf;
        CHECK(bm_cpu_chem_one_electron_f32(mol.atoms, mol.sgeom, mol.smeta,
                                           mol.prims, cS, cT, cV, &oep, NULL) == BM_OK,
              "cpu 1e");
        CHECK(bm_gpu_chem_one_electron_f32(eng, (__bridge void *)b_at,
                                           (__bridge void *)b_sg, (__bridge void *)b_sm,
                                           (__bridge void *)b_pr, (__bridge void *)b_S,
                                           (__bridge void *)b_T, (__bridge void *)b_V,
                                           &oep, &inf) == BM_OK,
              "gpu 1e");
        double eS = rel_l2_f32_vs_f32((const float *)b_S.contents, cS, nn);
        double eT = rel_l2_f32_vs_f32((const float *)b_T.contents, cT, nn);
        double eV = rel_l2_f32_vs_f32((const float *)b_V.contents, cV, nn);
        CHECK(eS < 1e-5 && eT < 1e-5 && eV < 1e-5,
              "gpu vs cpu 1e: S=%g T=%g V=%g", eS, eT, eV);

        // Batched ERI (256 quartets covering s, p, d)
        const uint32_t nq = 256u;
        uint32_t *qs = (uint32_t *)malloc(nq * 4u * sizeof(uint32_t));
        for (uint32_t i = 0u; i < nq; i++) {
            qs[4u * i + 0u] = (i * 3u) % n;
            qs[4u * i + 1u] = (i * 5u + 1u) % n;
            qs[4u * i + 2u] = (i * 7u + 2u) % n;
            qs[4u * i + 3u] = (i * 11u + 3u) % n;
        }
        id<MTLBuffer> b_qs = mk_sh_copy(dev, qs, nq * 16u);
        id<MTLBuffer> b_eo = mk_sh(dev, nq * 4u);
        float *c_eri = (float *)calloc(nq, sizeof(float));
        bm_chem_eri_params erip = {mol.basis, nq, 1e-10f, 0u, 0u};
        CHECK(bm_cpu_chem_eri_f32(mol.sgeom, mol.smeta, mol.prims, qs, c_eri, &erip, NULL) == BM_OK, "cpu eri");
        CHECK(bm_gpu_chem_eri_f32(eng, (__bridge void *)b_sg, (__bridge void *)b_sm,
                                  (__bridge void *)b_pr, (__bridge void *)b_qs,
                                  (__bridge void *)b_eo, &erip, &inf) == BM_OK,
              "gpu eri");
        double eEri = rel_l2_f32_vs_f32((const float *)b_eo.contents, c_eri, nq);
        CHECK(eEri < 1e-5, "gpu vs cpu ERI=%g", eEri);

        // RHF-SCF (H2O+d s/p/d) GPU vs CPU & pure-double ref!
        double e_ref = ref_rhf_scf_f64(&mol, NULL);
        id<MTLBuffer> b_P = mk_sh(dev, mb), b_F = mk_sh(dev, mb);
        id<MTLBuffer> b_eps = mk_sh(dev, n * 4u), b_C = mk_sh(dev, mb);
        id<MTLBuffer> b_en = mk_sh(dev, 16u);
        bm_chem_rhf_scf_params scfp = {mol.basis, mol.n_electrons, 40u, 8u,
                                       1e-6f, 1e-5f, 1e-10f, 0u, 0u};
        CHECK(bm_gpu_chem_rhf_scf_f32(eng, (__bridge void *)b_at,
                                      (__bridge void *)b_sg, (__bridge void *)b_sm,
                                      (__bridge void *)b_pr, (__bridge void *)b_P,
                                      (__bridge void *)b_F, (__bridge void *)b_eps,
                                      (__bridge void *)b_C, (__bridge void *)b_en,
                                      &scfp, &inf) == BM_OK,
              "gpu SCF H2O+d");
        check_scf_invariants("GPU H2O+d", &mol, (const float *)b_P.contents,
                             (const float *)b_F.contents, &inf, e_ref, 2.0e-4);

        // Direct Fock build GPU vs CPU using converged density P
        id<MTLBuffer> b_J = mk_sh(dev, mb), b_K = mk_sh(dev, mb);
        float *cJ = (float *)calloc(nn, sizeof(float));
        float *cK = (float *)calloc(nn, sizeof(float));
        bm_chem_fock_params fp = {mol.basis, 1e-10f, 0u, 0u};
        CHECK(bm_cpu_chem_fock_build_f32(mol.sgeom, mol.smeta, mol.prims,
                                         (const float *)b_P.contents, cJ, cK,
                                         &fp, NULL) == BM_OK,
              "cpu fock");
        CHECK(bm_gpu_chem_fock_build_f32(eng, (__bridge void *)b_sg,
                                         (__bridge void *)b_sm, (__bridge void *)b_pr,
                                         (__bridge void *)b_P, (__bridge void *)b_J,
                                         (__bridge void *)b_K, &fp, &inf) == BM_OK,
              "gpu fock");
        double eJ = rel_l2_f32_vs_f32((const float *)b_J.contents, cJ, nn);
        double eK = rel_l2_f32_vs_f32((const float *)b_K.contents, cK, nn);
        CHECK(eJ < 1e-5 && eK < 1e-5, "gpu vs cpu Fock J=%g K=%g", eJ, eK);

        // DFT XC (both LDA and PBE) GPU vs CPU
        uint32_t ng = 0u;
        float *grid = make_mol_grid(12u, 3.5f, &ng);
        id<MTLBuffer> b_gr = mk_sh_copy(dev, grid, ng * 16u);
        id<MTLBuffer> b_vx = mk_sh(dev, mb), b_ex = mk_sh(dev, 8u);
        float *cVx = (float *)calloc(nn, sizeof(float));
        const bm_chem_xc_functional fns[2] = {BM_CHEM_XC_LDA, BM_CHEM_XC_PBE};
        for (int f = 0; f < 2; f++) {
            bm_chem_dft_xc_params dp = {mol.basis, ng, fns[f], 1e-12f, 0u, 0u};
            bm_chem_info ci, gi;
            CHECK(bm_cpu_chem_dft_xc_f32(mol.sgeom, mol.smeta, mol.prims, grid,
                                         (const float *)b_P.contents, cVx, NULL,
                                         &dp, &ci) == BM_OK,
                  "cpu dft f=%d", f);
            CHECK(bm_gpu_chem_dft_xc_f32(eng, (__bridge void *)b_sg,
                                         (__bridge void *)b_sm, (__bridge void *)b_pr,
                                         (__bridge void *)b_gr, (__bridge void *)b_P,
                                         (__bridge void *)b_vx, (__bridge void *)b_ex,
                                         &dp, &gi) == BM_OK,
                  "gpu dft f=%d", f);
            double eVx = rel_l2_f32_vs_f32((const float *)b_vx.contents, cVx, nn);
            double eExc = fabs(gi.e_xc - ci.e_xc) / (fabs(ci.e_xc) + 1e-6);
            double eNe = fabs(gi.n_elec_grid - ci.n_elec_grid) / (ci.n_elec_grid + 1e-6);
            CHECK(eVx < 1e-4 && eExc < 1e-4 && eNe < 1e-4,
                  "gpu vs cpu DFT f=%d Vxc=%g Exc=%g Ne=%g", f, eVx, eExc, eNe);
        }
        printf("  [PASS] GPU vs CPU 5-pillar parity (s/p/d n_bf=%u): 1e=%.1e ERI=%.1e Fock=%.1e/%.1e\n",
               n, eV, eEri, eJ, eK);

        free(cS); free(cT); free(cV); free(qs); free(c_eri);
        free(cJ); free(cK); free(grid); free(cVx);
        test_mol_free(&mol);
    }

    // 2. Classic H2, HeH+, H2O STO-3G GPU RHF-SCF (-1.1167, -2.8607, -74.9629 Ha)
    test_mol mols[3] = {make_h2_sto3g(), make_hehp_sto3g(), make_h2o_sto3g(0)};
    const char *mnames[3] = {"GPU H2", "GPU HeH+", "GPU H2O"};
    for (int k = 0; k < 3; k++) {
        test_mol *m = &mols[k];
        double e_ref = ref_rhf_scf_f64(m, NULL);
        uint32_t n = m->basis.n_bf;
        size_t mb = (size_t)n * n * 4u;
        id<MTLBuffer> b_at = mk_sh_copy(dev, m->atoms, m->basis.n_atoms * 16u);
        id<MTLBuffer> b_sg = mk_sh_copy(dev, m->sgeom, m->basis.n_shells * 16u);
        id<MTLBuffer> b_sm = mk_sh_copy(dev, m->smeta, m->basis.n_shells * 16u);
        id<MTLBuffer> b_pr = mk_sh_copy(dev, m->prims, m->basis.n_prims * 8u);
        id<MTLBuffer> b_P = mk_sh(dev, mb), b_F = mk_sh(dev, mb);
        id<MTLBuffer> b_eps = mk_sh(dev, n * 4u), b_C = mk_sh(dev, mb);
        id<MTLBuffer> b_en = mk_sh(dev, 16u);
        bm_chem_rhf_scf_params sp = {m->basis, m->n_electrons, 40u, 8u,
                                     (k == 2) ? 1e-5f : 1e-6f, 1e-5f, 1e-10f, 0u, 0u};
        bm_chem_info inf;
        CHECK(bm_gpu_chem_rhf_scf_f32(eng, (__bridge void *)b_at,
                                      (__bridge void *)b_sg, (__bridge void *)b_sm,
                                      (__bridge void *)b_pr, (__bridge void *)b_P,
                                      (__bridge void *)b_F, (__bridge void *)b_eps,
                                      (__bridge void *)b_C, (__bridge void *)b_en,
                                      &sp, &inf) == BM_OK,
              "%s SCF", mnames[k]);
        check_scf_invariants(mnames[k], m, (const float *)b_P.contents,
                             (const float *)b_F.contents, &inf, e_ref, 1.0e-4);
        test_mol_free(m);
    }

    // 3. Multi-water cluster (n_bf = 35, odd!) GPU vs CPU SCF + FIXED_ITERS
    {
        test_mol cl = make_water_cluster(5u);
        uint32_t n = cl.basis.n_bf;
        size_t mb = (size_t)n * n * 4u;
        id<MTLBuffer> b_at = mk_sh_copy(dev, cl.atoms, cl.basis.n_atoms * 16u);
        id<MTLBuffer> b_sg = mk_sh_copy(dev, cl.sgeom, cl.basis.n_shells * 16u);
        id<MTLBuffer> b_sm = mk_sh_copy(dev, cl.smeta, cl.basis.n_shells * 16u);
        id<MTLBuffer> b_pr = mk_sh_copy(dev, cl.prims, cl.basis.n_prims * 8u);
        id<MTLBuffer> b_P = mk_sh(dev, mb), b_eps = mk_sh(dev, n * 4u);
        float *cP = (float *)calloc((size_t)n * n, sizeof(float));
        float *cEps = (float *)calloc(n, sizeof(float));
        bm_chem_rhf_scf_params sp = {cl.basis, cl.n_electrons, 20u, 8u,
                                     1e-5f, 1e-4f, 1e-10f, 0u, 0u};
        bm_chem_info ci, gi;
        CHECK(bm_cpu_chem_rhf_scf_f32(cl.atoms, cl.sgeom, cl.smeta, cl.prims,
                                      cP, NULL, cEps, NULL, NULL, &sp, &ci) == BM_OK,
              "cpu 5-water SCF");
        CHECK(bm_gpu_chem_rhf_scf_f32(eng, (__bridge void *)b_at,
                                      (__bridge void *)b_sg, (__bridge void *)b_sm,
                                      (__bridge void *)b_pr, (__bridge void *)b_P,
                                      nil, (__bridge void *)b_eps, nil, nil,
                                      &sp, &gi) == BM_OK,
              "gpu 5-water SCF");
        CHECK(fabs(gi.e_tot - ci.e_tot) < 5.0e-4,
              "5-water SCF E_tot gpu=%.6f cpu=%.6f", gi.e_tot, ci.e_tot);
        printf("  [PASS] 5-water cluster (n_bf=%u) GPU vs CPU SCF: E=%.5f vs %.5f Ha\n",
               n, gi.e_tot, ci.e_tot);
        free(cP); free(cEps);
        test_mol_free(&cl);
    }

    bm_gpu_chem_free(eng);
}

static void test_hw_error_codes_and_private_matrix(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_chem *g_gpu = NULL, *g_auto = NULL, *g_cpu = NULL, *g_het = NULL;
    CHECK(bm_gpu_chem_create((__bridge void *)dev, (__bridge void *)q, BM_CHEM_GPU, &g_gpu, msg, sizeof msg) == BM_OK, "gpu");
    CHECK(bm_gpu_chem_create((__bridge void *)dev, (__bridge void *)q, BM_CHEM_AUTO, &g_auto, msg, sizeof msg) == BM_OK, "auto");
    CHECK(bm_gpu_chem_create((__bridge void *)dev, (__bridge void *)q, BM_CHEM_CPU, &g_cpu, msg, sizeof msg) == BM_OK, "cpu");
    CHECK(bm_gpu_chem_create((__bridge void *)dev, (__bridge void *)q, BM_CHEM_HETERO, &g_het, msg, sizeof msg) == BM_OK, "het");

    // 1. Minimal N=1 private-buffer acceptance on GPU & AUTO, and per-slot
    //    rejection on CPU & HETERO across all 5 ops!
    test_mol h2 = make_h2_sto3g();
    uint32_t q1[4] = {0u, 1u, 0u, 1u};
    float g1[4] = {0.1f, 0.2f, 0.3f, 0.5f};
    float P0[4] = {0.8f, 0.2f, 0.2f, 0.8f};

    id<MTLBuffer> sh_at = mk_sh_copy(dev, h2.atoms, 32u);
    id<MTLBuffer> sh_sg = mk_sh_copy(dev, h2.sgeom, 32u);
    id<MTLBuffer> sh_sm = mk_sh_copy(dev, h2.smeta, 32u);
    id<MTLBuffer> sh_pr = mk_sh_copy(dev, h2.prims, 48u);
    id<MTLBuffer> sh_q1 = mk_sh_copy(dev, q1, 16u);
    id<MTLBuffer> sh_g1 = mk_sh_copy(dev, g1, 16u);
    id<MTLBuffer> sh_P = mk_sh_copy(dev, P0, 16u);
    id<MTLBuffer> sh_o1 = mk_sh(dev, 64u), sh_o2 = mk_sh(dev, 64u), sh_o3 = mk_sh(dev, 64u);

    id<MTLBuffer> pr_at = mk_priv_copy(dev, q, h2.atoms, 32u);
    id<MTLBuffer> pr_sg = mk_priv_copy(dev, q, h2.sgeom, 32u);
    id<MTLBuffer> pr_sm = mk_priv_copy(dev, q, h2.smeta, 32u);
    id<MTLBuffer> pr_pr = mk_priv_copy(dev, q, h2.prims, 48u);
    id<MTLBuffer> pr_q1 = mk_priv_copy(dev, q, q1, 16u);
    id<MTLBuffer> pr_g1 = mk_priv_copy(dev, q, g1, 16u);
    id<MTLBuffer> pr_P = mk_priv_copy(dev, q, P0, 16u);
    id<MTLBuffer> pr_o1 = mk_priv(dev, 64u), pr_o2 = mk_priv(dev, 64u), pr_o3 = mk_priv(dev, 64u);
    id<MTLBuffer> pr_o4 = mk_priv(dev, 64u), pr_o5 = mk_priv(dev, 64u);

    bm_chem_one_electron_params oep = {h2.basis, 0u, 0u};
    bm_chem_eri_params erip = {h2.basis, 1u, 1e-10f, 0u, 0u};
    bm_chem_fock_params fp = {h2.basis, 1e-10f, 0u, 0u};
    bm_chem_rhf_scf_params sp = {h2.basis, 2u, 15u, 8u, 1e-6f, 1e-5f, 1e-10f, 0u, 0u};
    bm_chem_dft_xc_params dp = {h2.basis, 1u, BM_CHEM_XC_PBE, 1e-12f, 0u, 0u};

    // Full private buffers accepted on GPU and AUTO (even at minimal 1-quartet / 1-grid!)
    bm_gpu_chem *accepts[2] = {g_gpu, g_auto};
    for (int m = 0; m < 2; m++) {
        CHECK(bm_gpu_chem_one_electron_f32(accepts[m], (__bridge void *)pr_at,
                                           (__bridge void *)pr_sg, (__bridge void *)pr_sm,
                                           (__bridge void *)pr_pr, (__bridge void *)pr_o1,
                                           (__bridge void *)pr_o2, (__bridge void *)pr_o3,
                                           &oep, NULL) == BM_OK,
              "priv 1e mode=%d", m);
        CHECK(bm_gpu_chem_eri_f32(accepts[m], (__bridge void *)pr_sg, (__bridge void *)pr_sm,
                                  (__bridge void *)pr_pr, (__bridge void *)pr_q1,
                                  (__bridge void *)pr_o1, &erip, NULL) == BM_OK,
              "priv eri mode=%d", m);
        CHECK(bm_gpu_chem_fock_build_f32(accepts[m], (__bridge void *)pr_sg, (__bridge void *)pr_sm,
                                         (__bridge void *)pr_pr, (__bridge void *)pr_P,
                                         (__bridge void *)pr_o1, (__bridge void *)pr_o2,
                                         &fp, NULL) == BM_OK,
              "priv fock mode=%d", m);
        CHECK(bm_gpu_chem_rhf_scf_f32(accepts[m], (__bridge void *)pr_at, (__bridge void *)pr_sg,
                                      (__bridge void *)pr_sm, (__bridge void *)pr_pr,
                                      (__bridge void *)pr_o1, (__bridge void *)pr_o2,
                                      (__bridge void *)pr_o3, (__bridge void *)pr_o4,
                                      (__bridge void *)pr_o5, &sp, NULL) == BM_OK,
              "priv scf mode=%d", m);
        CHECK(bm_gpu_chem_dft_xc_f32(accepts[m], (__bridge void *)pr_sg, (__bridge void *)pr_sm,
                                     (__bridge void *)pr_pr, (__bridge void *)pr_g1,
                                     (__bridge void *)pr_P, (__bridge void *)pr_o1,
                                     (__bridge void *)pr_o2, &dp, NULL) == BM_OK,
              "priv dft mode=%d", m);
    }
    // Verify private SCF energies readback matches H2 -1.1167 Ha!
    float priv_en[4] = {0};
    read_priv(dev, q, pr_o5, 0u, priv_en, 16u);
    CHECK(fabs(priv_en[0] - (-1.1167143)) < 1.0e-4, "priv H2 E_tot=%.6f", priv_en[0]);

    // Every single slot individually private MUST be rejected with BM_ERR_ARG under CPU & HETERO
    bm_gpu_chem *rejects[2] = {g_cpu, g_het};
    for (int m = 0; m < 2; m++) {
        for (int s = 0; s < 7; s++) {
            CHECK(bm_gpu_chem_one_electron_f32(
                      rejects[m], (__bridge void *)(s == 0 ? pr_at : sh_at),
                      (__bridge void *)(s == 1 ? pr_sg : sh_sg),
                      (__bridge void *)(s == 2 ? pr_sm : sh_sm),
                      (__bridge void *)(s == 3 ? pr_pr : sh_pr),
                      (__bridge void *)(s == 4 ? pr_o1 : sh_o1),
                      (__bridge void *)(s == 5 ? pr_o2 : sh_o2),
                      (__bridge void *)(s == 6 ? pr_o3 : sh_o3), &oep, NULL) == BM_ERR_ARG,
                  "1e priv reject m=%d slot=%d", m, s);
        }
        for (int s = 0; s < 5; s++) {
            CHECK(bm_gpu_chem_eri_f32(
                      rejects[m], (__bridge void *)(s == 0 ? pr_sg : sh_sg),
                      (__bridge void *)(s == 1 ? pr_sm : sh_sm),
                      (__bridge void *)(s == 2 ? pr_pr : sh_pr),
                      (__bridge void *)(s == 3 ? pr_q1 : sh_q1),
                      (__bridge void *)(s == 4 ? pr_o1 : sh_o1), &erip, NULL) == BM_ERR_ARG,
                  "eri priv reject m=%d slot=%d", m, s);
        }
        for (int s = 0; s < 6; s++) {
            CHECK(bm_gpu_chem_fock_build_f32(
                      rejects[m], (__bridge void *)(s == 0 ? pr_sg : sh_sg),
                      (__bridge void *)(s == 1 ? pr_sm : sh_sm),
                      (__bridge void *)(s == 2 ? pr_pr : sh_pr),
                      (__bridge void *)(s == 3 ? pr_P : sh_P),
                      (__bridge void *)(s == 4 ? pr_o1 : sh_o1),
                      (__bridge void *)(s == 5 ? pr_o2 : sh_o2), &fp, NULL) == BM_ERR_ARG,
                  "fock priv reject m=%d slot=%d", m, s);
        }
        for (int s = 0; s < 7; s++) {
            CHECK(bm_gpu_chem_dft_xc_f32(
                      rejects[m], (__bridge void *)(s == 0 ? pr_sg : sh_sg),
                      (__bridge void *)(s == 1 ? pr_sm : sh_sm),
                      (__bridge void *)(s == 2 ? pr_pr : sh_pr),
                      (__bridge void *)(s == 3 ? pr_g1 : sh_g1),
                      (__bridge void *)(s == 4 ? pr_P : sh_P),
                      (__bridge void *)(s == 5 ? pr_o1 : sh_o1),
                      (__bridge void *)(s == 6 ? pr_o2 : sh_o2), &dp, NULL) == BM_ERR_ARG,
                  "dft priv reject m=%d slot=%d", m, s);
        }
    }

    // 2. Distinct GPU error priority: NONFINITE (1.0f) > RANGE (2.0f)
    {
        id<MTLBuffer> bad_sm = mk_sh_copy(dev, h2.smeta, 32u);
        id<MTLBuffer> bad_pr = mk_sh_copy(dev, h2.prims, 48u);
        ((uint32_t *)bad_sm.contents)[0] = 9u; // RANGE
        ((float *)bad_pr.contents)[0] = NAN;   // NONFINITE
        CHECK(bm_gpu_chem_one_electron_f32(g_gpu, (__bridge void *)sh_at,
                                           (__bridge void *)sh_sg, (__bridge void *)bad_sm,
                                           (__bridge void *)bad_pr, (__bridge void *)sh_o1,
                                           (__bridge void *)sh_o2, (__bridge void *)sh_o3,
                                           &oep, NULL) == BM_ERR_NONFINITE,
              "GPU 1e NONFINITE > RANGE");
        ((float *)bad_pr.contents)[0] = k_sto3g_h1s_a[0];
        CHECK(bm_gpu_chem_one_electron_f32(g_gpu, (__bridge void *)sh_at,
                                           (__bridge void *)sh_sg, (__bridge void *)bad_sm,
                                           (__bridge void *)bad_pr, (__bridge void *)sh_o1,
                                           (__bridge void *)sh_o2, (__bridge void *)sh_o3,
                                           &oep, NULL) == BM_ERR_RANGE,
              "GPU 1e RANGE");
        // Overflowing huge density in Fock -> pure GPU returns BM_ERR_NONFINITE
        id<MTLBuffer> huge_P = mk_sh(dev, 16u);
        for (int i = 0; i < 4; i++) ((float *)huge_P.contents)[i] = 3.0e38f;
        bm_chem_info gi;
        CHECK(bm_gpu_chem_fock_build_f32(g_gpu, (__bridge void *)sh_sg,
                                         (__bridge void *)sh_sm, (__bridge void *)sh_pr,
                                         (__bridge void *)huge_P, (__bridge void *)sh_o1,
                                         (__bridge void *)sh_o2, &fp, &gi) == BM_ERR_NONFINITE,
              "GPU Fock overflow -> NONFINITE");

        // Regression: BM_CHEM_MAX_PRIM = 16 -> 256 primitive pairs on GPU & HETERO
        {
            test_mol mp = make_max_prim_mol();
            float P16[4] = {1.0f, 0.25f, 0.25f, 1.0f};
            float J16_cpu[4] = {0}, K16_cpu[4] = {0};
            bm_chem_fock_params fp16 = {mp.basis, 0.0f, 0u, 0u};
            CHECK(bm_cpu_chem_fock_build_f32(mp.sgeom, mp.smeta, mp.prims, P16,
                                             J16_cpu, K16_cpu, &fp16, NULL) == BM_OK,
                  "cpu ref max-prim");
            id<MTLBuffer> m_sg = mk_sh_copy(dev, mp.sgeom, mp.basis.n_shells * 16u);
            id<MTLBuffer> m_sm = mk_sh_copy(dev, mp.smeta, mp.basis.n_shells * 16u);
            id<MTLBuffer> m_pr = mk_sh_copy(dev, mp.prims, mp.basis.n_prims * 8u);
            id<MTLBuffer> m_P = mk_sh_copy(dev, P16, 16u);
            id<MTLBuffer> m_J = mk_sh(dev, 16u);
            id<MTLBuffer> m_K = mk_sh(dev, 16u);
            CHECK(bm_gpu_chem_fock_build_f32(g_gpu, (__bridge void *)m_sg,
                                             (__bridge void *)m_sm, (__bridge void *)m_pr,
                                             (__bridge void *)m_P, (__bridge void *)m_J,
                                             (__bridge void *)m_K, &fp16, NULL) == BM_OK,
                  "GPU max-prim Fock");
            CHECK(((float *)m_J.contents)[0] > 0.1f &&
                      rel_l2_f32_vs_f32((const float *)m_J.contents, J16_cpu, 4u) < 1.0e-5 &&
                      rel_l2_f32_vs_f32((const float *)m_K.contents, K16_cpu, 4u) < 1.0e-5,
                  "GPU max-prim Fock parity");
            CHECK(bm_gpu_chem_fock_build_f32(g_het, (__bridge void *)m_sg,
                                             (__bridge void *)m_sm, (__bridge void *)m_pr,
                                             (__bridge void *)m_P, (__bridge void *)m_J,
                                             (__bridge void *)m_K, &fp16, NULL) == BM_OK,
                  "HETERO max-prim Fock");
            CHECK(((float *)m_J.contents)[0] > 0.1f &&
                      rel_l2_f32_vs_f32((const float *)m_J.contents, J16_cpu, 4u) < 1.0e-5 &&
                      rel_l2_f32_vs_f32((const float *)m_K.contents, K16_cpu, 4u) < 1.0e-5,
                  "HETERO max-prim Fock parity");
            test_mol_free(&mp);
        }

        // Regression: HETERO DFT NONFINITE > RANGE across basis+grid & CPU-tail grid errors
        {
            const uint32_t ng_e = 128u;
            id<MTLBuffer> g_buf = mk_sh(dev, ng_e * 16u);
            float *gp = (float *)g_buf.contents;
            for (uint32_t i = 0u; i < ng_e; i++) {
                gp[4u * i + 0u] = 0.05f * (float)(i & 7u);
                gp[4u * i + 1u] = 0.05f * (float)((i >> 3) & 3u);
                gp[4u * i + 2u] = 0.1f * (float)(i >> 5);
                gp[4u * i + 3u] = 0.01f;
            }
            bm_chem_dft_xc_params dp_e = {h2.basis, ng_e, BM_CHEM_XC_LDA, 1e-10f, 0u, 0u};
            CHECK(bm_gpu_chem_set_split(g_het, 0.5f) == BM_OK, "set_split 0.5");

            // Simultaneous basis RANGE (alpha <= 0) + grid NONFINITE -> BM_ERR_NONFINITE
            id<MTLBuffer> bad_pr_r = mk_sh_copy(dev, h2.prims, 48u);
            ((float *)bad_pr_r.contents)[0] = -1.0f;
            gp[4u * (ng_e - 1u) + 0u] = NAN;
            CHECK(bm_gpu_chem_dft_xc_f32(g_het, (__bridge void *)sh_sg,
                                         (__bridge void *)sh_sm, (__bridge void *)bad_pr_r,
                                         (__bridge void *)g_buf, (__bridge void *)sh_P,
                                         (__bridge void *)sh_o1, (__bridge void *)sh_o2,
                                         &dp_e, NULL) == BM_ERR_NONFINITE,
                  "HETERO DFT basis RANGE + grid NONFINITE -> NONFINITE");

            // Valid basis + negative weight strictly in CPU tail [64, 128) -> BM_ERR_RANGE
            gp[4u * (ng_e - 1u) + 0u] = 100.0f; // far from atoms (rho <= rtol)
            gp[4u * (ng_e - 1u) + 3u] = -1.0f;
            CHECK(bm_gpu_chem_dft_xc_f32(g_het, (__bridge void *)sh_sg,
                                         (__bridge void *)sh_sm, (__bridge void *)sh_pr,
                                         (__bridge void *)g_buf, (__bridge void *)sh_P,
                                         (__bridge void *)sh_o1, (__bridge void *)sh_o2,
                                         &dp_e, NULL) == BM_ERR_RANGE,
                  "HETERO DFT CPU-tail negative weight -> RANGE");

            // Valid basis + NaN weight strictly in CPU tail (even with rho <= rtol) -> NONFINITE
            gp[4u * (ng_e - 1u) + 3u] = NAN;
            CHECK(bm_gpu_chem_dft_xc_f32(g_het, (__bridge void *)sh_sg,
                                         (__bridge void *)sh_sm, (__bridge void *)sh_pr,
                                         (__bridge void *)g_buf, (__bridge void *)sh_P,
                                         (__bridge void *)sh_o1, (__bridge void *)sh_o2,
                                         &dp_e, NULL) == BM_ERR_NONFINITE,
                  "HETERO DFT CPU-tail NaN weight -> NONFINITE");
            CHECK(bm_gpu_chem_set_split(g_het, 0.0f) == BM_OK, "restore adaptive split");
        }
    }

    printf("  [PASS] Private-buffer matrix & GPU NONFINITE > RANGE priority verified\n");
    test_mol_free(&h2);
    bm_gpu_chem_free(g_gpu); bm_gpu_chem_free(g_auto);
    bm_gpu_chem_free(g_cpu); bm_gpu_chem_free(g_het);
}

static void test_hw_single_cb_encode_off4_canaries(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_chem *eng = NULL;
    CHECK(bm_gpu_chem_create((__bridge void *)dev, (__bridge void *)q,
                             BM_CHEM_GPU, &eng, msg, sizeof msg) == BM_OK,
          "create encode chem");
    if (eng == NULL) return;

    test_mol h2o = make_h2o_sto3g(0);
    const uint32_t n = h2o.basis.n_bf; // 7
    const size_t mb = (size_t)n * n * 4u;
    const size_t off4 = 4u;

    uint32_t qs[16] = {0, 0, 0, 0, 1, 2, 3, 4, 2, 3, 5, 6, 5, 6, 5, 6};
    uint32_t ng = 0u;
    float *grid = make_mol_grid(6u, 3.0f, &ng);

    // Every single buffer starts at off4 = 4u with 0xA5 guard bytes before & after!
    id<MTLBuffer> b_at = mk_canary_buf(dev, off4, h2o.basis.n_atoms * 16u, h2o.atoms);
    id<MTLBuffer> b_sg = mk_canary_buf(dev, off4, h2o.basis.n_shells * 16u, h2o.sgeom);
    id<MTLBuffer> b_sm = mk_canary_buf(dev, off4, h2o.basis.n_shells * 16u, h2o.smeta);
    id<MTLBuffer> b_pr = mk_canary_buf(dev, off4, h2o.basis.n_prims * 8u, h2o.prims);
    id<MTLBuffer> b_qs = mk_canary_buf(dev, off4, 4u * 16u, qs);
    id<MTLBuffer> b_gr = mk_canary_buf(dev, off4, ng * 16u, grid);

    id<MTLBuffer> o_S = mk_canary_buf(dev, off4, mb, NULL);
    id<MTLBuffer> o_T = mk_canary_buf(dev, off4, mb, NULL);
    id<MTLBuffer> o_V = mk_canary_buf(dev, off4, mb, NULL);
    id<MTLBuffer> o_eri = mk_canary_buf(dev, off4, 4u * 4u, NULL);
    id<MTLBuffer> o_P = mk_canary_buf(dev, off4, mb, NULL);
    id<MTLBuffer> o_F = mk_canary_buf(dev, off4, mb, NULL);
    id<MTLBuffer> o_eps = mk_canary_buf(dev, off4, n * 4u, NULL);
    id<MTLBuffer> o_C = mk_canary_buf(dev, off4, mb, NULL);
    id<MTLBuffer> o_en = mk_canary_buf(dev, off4, 16u, NULL);
    id<MTLBuffer> o_J = mk_canary_buf(dev, off4, mb, NULL);
    id<MTLBuffer> o_K = mk_canary_buf(dev, off4, mb, NULL);
    id<MTLBuffer> o_Vxc = mk_canary_buf(dev, off4, mb, NULL);
    id<MTLBuffer> o_Exc = mk_canary_buf(dev, off4, 8u, NULL);
    id<MTLBuffer> s1 = mk_canary_buf(dev, off4, 16u, NULL);
    id<MTLBuffer> s2 = mk_canary_buf(dev, off4, 16u, NULL);
    id<MTLBuffer> s3 = mk_canary_buf(dev, off4, 16u, NULL);
    id<MTLBuffer> s4 = mk_canary_buf(dev, off4, 16u, NULL);
    id<MTLBuffer> s5 = mk_canary_buf(dev, off4, 16u, NULL);

    bm_chem_one_electron_params oep = {h2o.basis, 0u, 0u};
    bm_chem_eri_params erip = {h2o.basis, 4u, 1e-10f, 0u, 0u};
    bm_chem_rhf_scf_params scfp = {h2o.basis, 10u, 30u, 8u, 1e-6f, 1e-5f, 1e-10f, 0u, 0u};
    bm_chem_fock_params fp = {h2o.basis, 1e-10f, 0u, 0u};
    bm_chem_dft_xc_params dp = {h2o.basis, ng, BM_CHEM_XC_PBE, 1e-12f, 0u, 0u};

    // Chain ALL 5 pillars into ONE single command buffer (SCF feeds Fock & DFT)!
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_chem_one_electron_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_at, off4,
              (__bridge void *)b_sg, off4, (__bridge void *)b_sm, off4,
              (__bridge void *)b_pr, off4, (__bridge void *)o_S, off4,
              (__bridge void *)o_T, off4, (__bridge void *)o_V, off4,
              (__bridge void *)s1, off4, &oep) == BM_OK,
          "encode 1e");
    CHECK(bm_gpu_chem_eri_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_sg, off4,
              (__bridge void *)b_sm, off4, (__bridge void *)b_pr, off4,
              (__bridge void *)b_qs, off4, (__bridge void *)o_eri, off4,
              (__bridge void *)s2, off4, &erip) == BM_OK,
          "encode eri");
    CHECK(bm_gpu_chem_rhf_scf_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_at, off4,
              (__bridge void *)b_sg, off4, (__bridge void *)b_sm, off4,
              (__bridge void *)b_pr, off4, (__bridge void *)o_P, off4,
              (__bridge void *)o_F, off4, (__bridge void *)o_eps, off4,
              (__bridge void *)o_C, off4, (__bridge void *)o_en, off4,
              (__bridge void *)s3, off4, &scfp) == BM_OK,
          "encode scf");
    CHECK(bm_gpu_chem_fock_build_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_sg, off4,
              (__bridge void *)b_sm, off4, (__bridge void *)b_pr, off4,
              (__bridge void *)o_P, off4, (__bridge void *)o_J, off4,
              (__bridge void *)o_K, off4, (__bridge void *)s4, off4, &fp) == BM_OK,
          "encode fock");
    CHECK(bm_gpu_chem_dft_xc_f32_encode(
              eng, (__bridge void *)cb, (__bridge void *)b_sg, off4,
              (__bridge void *)b_sm, off4, (__bridge void *)b_pr, off4,
              (__bridge void *)b_gr, off4, (__bridge void *)o_P, off4,
              (__bridge void *)o_Vxc, off4, (__bridge void *)o_Exc, off4,
              (__bridge void *)s5, off4, &dp) == BM_OK,
          "encode dft");
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "single-CB status");

    check_canary_buf("o_S", o_S, off4, mb);
    check_canary_buf("o_T", o_T, off4, mb);
    check_canary_buf("o_V", o_V, off4, mb);
    check_canary_buf("o_eri", o_eri, off4, 16u);
    check_canary_buf("o_P", o_P, off4, mb);
    check_canary_buf("o_F", o_F, off4, mb);
    check_canary_buf("o_eps", o_eps, off4, n * 4u);
    check_canary_buf("o_C", o_C, off4, mb);
    check_canary_buf("o_en", o_en, off4, 16u);
    check_canary_buf("o_J", o_J, off4, mb);
    check_canary_buf("o_K", o_K, off4, mb);
    check_canary_buf("o_Vxc", o_Vxc, off4, mb);
    check_canary_buf("o_Exc", o_Exc, off4, 8u);
    check_canary_buf("s1", s1, off4, 16u);
    check_canary_buf("s2", s2, off4, 16u);
    check_canary_buf("s3", s3, off4, 16u);
    check_canary_buf("s4", s4, off4, 16u);
    check_canary_buf("s5", s5, off4, 16u);

    const float *en_f = (const float *)((const uint8_t *)o_en.contents + off4);
    const float *s1f = (const float *)((const uint8_t *)s1.contents + off4);
    const float *s2f = (const float *)((const uint8_t *)s2.contents + off4);
    const float *s3f = (const float *)((const uint8_t *)s3.contents + off4);
    const float *s4f = (const float *)((const uint8_t *)s4.contents + off4);
    const float *s5f = (const float *)((const uint8_t *)s5.contents + off4);
    CHECK(s1f[3] == 0.0f && s2f[3] == 0.0f && s3f[3] == 0.0f &&
              s4f[3] == 0.0f && s5f[3] == 0.0f,
          "summary status codes non-zero");
    CHECK(fabs(en_f[0] - (-74.9629)) < 1.0e-3,
          "chained single-CB H2O E_tot=%.6f", en_f[0]);
    printf("  [PASS] Single-CB 5-pillar _encode chain with off4=4u & 0xA5 canaries: H2O E_tot=%.5f Ha\n",
           en_f[0]);

    free(grid);
    test_mol_free(&h2o);
    bm_gpu_chem_free(eng);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_chem *het = NULL;
    CHECK(bm_gpu_chem_create((__bridge void *)dev, (__bridge void *)q,
                             BM_CHEM_HETERO, &het, msg, sizeof msg) == BM_OK,
          "create HETERO");
    if (het == NULL) return;

    // 9-water cluster (n_bf = 63, odd!) + 4096 ERI quartets + 4096 DFT grid points
    test_mol cl = make_water_cluster(9u);
    const uint32_t n = cl.basis.n_bf; // 63
    const size_t nn = (size_t)n * n;
    const size_t mb = nn * 4u;

    id<MTLBuffer> b_at = mk_sh_copy(dev, cl.atoms, cl.basis.n_atoms * 16u);
    id<MTLBuffer> b_sg = mk_sh_copy(dev, cl.sgeom, cl.basis.n_shells * 16u);
    id<MTLBuffer> b_sm = mk_sh_copy(dev, cl.smeta, cl.basis.n_shells * 16u);
    id<MTLBuffer> b_pr = mk_sh_copy(dev, cl.prims, cl.basis.n_prims * 8u);
    id<MTLBuffer> b_S = mk_sh(dev, mb), b_T = mk_sh(dev, mb), b_V = mk_sh(dev, mb);

    float *cS = (float *)calloc(nn, sizeof(float));
    float *cT = (float *)calloc(nn, sizeof(float));
    float *cV = (float *)calloc(nn, sizeof(float));
    bm_chem_one_electron_params oep = {cl.basis, 0u, 0u};
    CHECK(bm_cpu_chem_one_electron_f32(cl.atoms, cl.sgeom, cl.smeta, cl.prims,
                                       cS, cT, cV, &oep, NULL) == BM_OK,
          "cpu 1e 9-water");

    const uint32_t nq = 2048u;
    uint32_t *qs = (uint32_t *)malloc(nq * 4u * sizeof(uint32_t));
    for (uint32_t i = 0u; i < nq; i++) {
        qs[4u * i + 0u] = (i * 3u) % n;
        qs[4u * i + 1u] = (i * 5u + 1u) % n;
        qs[4u * i + 2u] = (i * 7u + 2u) % n;
        qs[4u * i + 3u] = (i * 11u + 3u) % n;
    }
    id<MTLBuffer> b_qs = mk_sh_copy(dev, qs, nq * 16u);
    id<MTLBuffer> b_eo = mk_sh(dev, nq * 4u);
    float *cEri = (float *)calloc(nq, sizeof(float));
    bm_chem_eri_params erip = {cl.basis, nq, 1e-10f, 0u, 0u};
    CHECK(bm_cpu_chem_eri_f32(cl.sgeom, cl.smeta, cl.prims, qs, cEri, &erip, NULL) == BM_OK,
          "cpu eri 9-water");

    float *P = (float *)calloc(nn, sizeof(float));
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = i; j < n; j++) {
            float v = (i == j) ? 0.5f : (0.02f * sinf((float)(i + j * 3u)));
            P[i * n + j] = P[j * n + i] = v;
        }
    }
    id<MTLBuffer> b_P = mk_sh_copy(dev, P, mb);
    id<MTLBuffer> b_J = mk_sh(dev, mb), b_K = mk_sh(dev, mb);
    float *cJ = (float *)calloc(nn, sizeof(float));
    float *cK = (float *)calloc(nn, sizeof(float));
    bm_chem_fock_params fp = {cl.basis, 1e-8f, 0u, 0u};
    CHECK(bm_cpu_chem_fock_build_f32(cl.sgeom, cl.smeta, cl.prims, P, cJ, cK, &fp, NULL) == BM_OK,
          "cpu fock 9-water");

    uint32_t ng = 0u;
    float *grid = make_mol_grid(12u, 6.0f, &ng);
    id<MTLBuffer> b_gr = mk_sh_copy(dev, grid, ng * 16u);
    id<MTLBuffer> b_Vx = mk_sh(dev, mb), b_Ex = mk_sh(dev, 8u);
    float *cVx = (float *)calloc(nn, sizeof(float));
    bm_chem_dft_xc_params dp = {cl.basis, ng, BM_CHEM_XC_PBE, 1e-12f, 0u, 0u};
    CHECK(bm_cpu_chem_dft_xc_f32(cl.sgeom, cl.smeta, cl.prims, grid, P, cVx,
                                 NULL, &dp, NULL) == BM_OK,
          "cpu dft 9-water");

    const float splits[4] = {0.01f, 0.50f, 0.99f, 0.0f};
    for (int s = 0; s < 4; s++) {
        CHECK(bm_gpu_chem_set_split(het, splits[s]) == BM_OK, "set_split %g", splits[s]);
        bm_chem_info inf;
        CHECK(bm_gpu_chem_one_electron_f32(het, (__bridge void *)b_at, (__bridge void *)b_sg,
                                           (__bridge void *)b_sm, (__bridge void *)b_pr,
                                           (__bridge void *)b_S, (__bridge void *)b_T,
                                           (__bridge void *)b_V, &oep, &inf) == BM_OK,
              "het 1e s=%g", splits[s]);
        CHECK(rel_l2_f32_vs_f32((const float *)b_V.contents, cV, nn) < 1e-5,
              "het 1e parity s=%g", splits[s]);

        CHECK(bm_gpu_chem_eri_f32(het, (__bridge void *)b_sg, (__bridge void *)b_sm,
                                  (__bridge void *)b_pr, (__bridge void *)b_qs,
                                  (__bridge void *)b_eo, &erip, &inf) == BM_OK,
              "het eri s=%g", splits[s]);
        double eri_rel = rel_l2_f32_vs_f32((const float *)b_eo.contents, cEri, nq);
        CHECK(eri_rel < 1e-5,
              "het eri parity s=%g rel=%.3e", splits[s], eri_rel);

        CHECK(bm_gpu_chem_fock_build_f32(het, (__bridge void *)b_sg, (__bridge void *)b_sm,
                                         (__bridge void *)b_pr, (__bridge void *)b_P,
                                         (__bridge void *)b_J, (__bridge void *)b_K,
                                         &fp, &inf) == BM_OK,
              "het fock s=%g", splits[s]);
        CHECK(rel_l2_f32_vs_f32((const float *)b_J.contents, cJ, nn) < 1e-5 &&
                  rel_l2_f32_vs_f32((const float *)b_K.contents, cK, nn) < 1e-5,
              "het fock parity s=%g", splits[s]);

        CHECK(bm_gpu_chem_dft_xc_f32(het, (__bridge void *)b_sg, (__bridge void *)b_sm,
                                     (__bridge void *)b_pr, (__bridge void *)b_gr,
                                     (__bridge void *)b_P, (__bridge void *)b_Vx,
                                     (__bridge void *)b_Ex, &dp, &inf) == BM_OK,
              "het dft s=%g", splits[s]);
        CHECK(rel_l2_f32_vs_f32((const float *)b_Vx.contents, cVx, nn) < 1e-4,
              "het dft parity s=%g", splits[s]);
    }

    // 66-call periodic recalibration stress with info == NULL (exercises 64-call
    // recalibration + CPU fallback probe path cleanly!).
    CHECK(bm_gpu_chem_set_split(het, 0.0f) == BM_OK, "reset auto split");
    for (int r = 0; r < 66; r++) {
        CHECK(bm_gpu_chem_eri_f32(het, (__bridge void *)b_sg, (__bridge void *)b_sm,
                                  (__bridge void *)b_pr, (__bridge void *)b_qs,
                                  (__bridge void *)b_eo, &erip, NULL) == BM_OK,
              "66-call recal ERI iter=%d", r);
    }
    CHECK(rel_l2_f32_vs_f32((const float *)b_eo.contents, cEri, nq) < 1e-5,
          "66-call recal ERI final parity");
    // Tiny problem that falls back to frac <= 0.0 CPU on calibration, exercised 66x!
    {
        test_mol h2 = make_h2_sto3g();
        uint32_t q64[64 * 4];
        for (uint32_t i = 0u; i < 64u; i++) {
            q64[4u * i + 0u] = i & 1u; q64[4u * i + 1u] = (i >> 1) & 1u;
            q64[4u * i + 2u] = 0u; q64[4u * i + 3u] = 1u;
        }
        id<MTLBuffer> hsg = mk_sh_copy(dev, h2.sgeom, 32u);
        id<MTLBuffer> hsm = mk_sh_copy(dev, h2.smeta, 32u);
        id<MTLBuffer> hpr = mk_sh_copy(dev, h2.prims, 48u);
        id<MTLBuffer> hq = mk_sh_copy(dev, q64, sizeof q64);
        id<MTLBuffer> ho = mk_sh(dev, 64u * 4u);
        bm_chem_eri_params hp = {h2.basis, 64u, 0.0f, 0u, 0u};
        for (int r = 0; r < 66; r++) {
            CHECK(bm_gpu_chem_eri_f32(het, (__bridge void *)hsg, (__bridge void *)hsm,
                                      (__bridge void *)hpr, (__bridge void *)hq,
                                      (__bridge void *)ho, &hp, NULL) == BM_OK,
                  "66-call tiny CPU-fallback ERI iter=%d", r);
        }
        test_mol_free(&h2);
    }
    printf("  [PASS] Extreme HETERO splits (0.01/0.50/0.99/auto) + 66-call recalibration verified\n");

    free(cS); free(cT); free(cV); free(qs); free(cEri);
    free(P); free(cJ); free(cK); free(grid); free(cVx);
    test_mol_free(&cl);
    bm_gpu_chem_free(het);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    bm_gpu_chem *eng_gpu;
    bm_gpu_chem *eng_het;
    const test_mol *mol;
    const float *grid;
    uint32_t ng;
    int tid;
    int ok;
} hw_tsan_arg;

static void *hw_tsan_worker(void *v)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)v;
        const uint32_t n = a->mol->basis.n_bf;
        const size_t mb = (size_t)n * n * 4u;
        id<MTLBuffer> b_at = mk_sh_copy(a->dev, a->mol->atoms, a->mol->basis.n_atoms * 16u);
        id<MTLBuffer> b_sg = mk_sh_copy(a->dev, a->mol->sgeom, a->mol->basis.n_shells * 16u);
        id<MTLBuffer> b_sm = mk_sh_copy(a->dev, a->mol->smeta, a->mol->basis.n_shells * 16u);
        id<MTLBuffer> b_pr = mk_sh_copy(a->dev, a->mol->prims, a->mol->basis.n_prims * 8u);
        id<MTLBuffer> b_gr = mk_sh_copy(a->dev, a->grid, a->ng * 16u);
        id<MTLBuffer> b_P = mk_sh(a->dev, mb), b_eps = mk_sh(a->dev, n * 4u);
        id<MTLBuffer> b_J = mk_sh(a->dev, mb), b_K = mk_sh(a->dev, mb);
        id<MTLBuffer> b_Vx = mk_sh(a->dev, mb);

        bm_chem_rhf_scf_params sp = {a->mol->basis, a->mol->n_electrons, 20u,
                                     8u, 1e-6f, 1e-5f, 1e-10f, 2u, 0u};
        bm_chem_fock_params fp = {a->mol->basis, 1e-10f, 2u, 0u};
        bm_chem_dft_xc_params dp = {a->mol->basis, a->ng, BM_CHEM_XC_PBE,
                                    1e-12f, 2u, 0u};
        int ok = 1;
        for (int r = 0; r < 2; r++) {
            if (bm_gpu_chem_rhf_scf_f32(a->eng_gpu, (__bridge void *)b_at,
                                        (__bridge void *)b_sg, (__bridge void *)b_sm,
                                        (__bridge void *)b_pr, (__bridge void *)b_P,
                                        nil, (__bridge void *)b_eps, nil, nil,
                                        &sp, NULL) != BM_OK) ok = 0;
            if (bm_gpu_chem_fock_build_f32(a->eng_het, (__bridge void *)b_sg,
                                           (__bridge void *)b_sm, (__bridge void *)b_pr,
                                           (__bridge void *)b_P, (__bridge void *)b_J,
                                           (__bridge void *)b_K, &fp, NULL) != BM_OK) ok = 0;
            id<MTLCommandBuffer> cb = [a->q commandBuffer];
            if (bm_gpu_chem_dft_xc_f32_encode(
                    a->eng_gpu, (__bridge void *)cb, (__bridge void *)b_sg, 0u,
                    (__bridge void *)b_sm, 0u, (__bridge void *)b_pr, 0u,
                    (__bridge void *)b_gr, 0u, (__bridge void *)b_P, 0u,
                    (__bridge void *)b_Vx, 0u, nil, 0u, nil, 0u, &dp) != BM_OK) ok = 0;
            [cb commit];
            [cb waitUntilCompleted];
            if (cb.status != MTLCommandBufferStatusCompleted) ok = 0;
        }
        a->ok = ok;
    }
    return NULL;
}

static void test_hw_concurrency_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_gpu_chem *g_gpu = NULL, *g_het = NULL;
    CHECK(bm_gpu_chem_create((__bridge void *)dev, (__bridge void *)q, BM_CHEM_GPU, &g_gpu, msg, sizeof msg) == BM_OK, "gpu");
    CHECK(bm_gpu_chem_create((__bridge void *)dev, (__bridge void *)q, BM_CHEM_HETERO, &g_het, msg, sizeof msg) == BM_OK, "het");
    test_mol h2o = make_h2o_sto3g(0);
    uint32_t ng = 0u;
    float *grid = make_mol_grid(6u, 3.0f, &ng);
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (hw_tsan_arg){dev, q, g_gpu, g_het, &h2o, grid, ng, i, 0};
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok == 1, "HW TSan thread %d failed", i);
    }
    printf("  [PASS] 4-caller shared-handle GPU/HETERO/_encode TSan stress\n");
    free(grid);
    test_mol_free(&h2o);
    bm_gpu_chem_free(g_gpu);
    bm_gpu_chem_free(g_het);
}

int main(int argc, char **argv)
{
    const int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        printf("Running test_chem (CPU)...\n");
        test_cpu_validation_and_priority();
        test_cpu_boys_accuracy();
        test_cpu_one_electron_and_eri_and_fock();
        test_cpu_rhf_scf_molecules();
        test_cpu_dft_xc_lda_pbe();
        test_cpu_concurrency_tsan();
    } else {
        @autoreleasepool {
            printf("Running test_chem hw (Metal GPU + HETERO)...\n");
            id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
            if (dev == nil) {
                fprintf(stderr, "No Metal device available\n");
                return 77;
            }
            id<MTLCommandQueue> q = [dev newCommandQueue];
            test_hw_gpu_parity_and_scf(dev, q);
            test_hw_error_codes_and_private_matrix(dev, q);
            test_hw_single_cb_encode_off4_canaries(dev, q);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_concurrency_tsan(dev, q);
        }
    }
    if (g_failures > 0) {
        fprintf(stderr, "test_chem FAILED with %d failure(s)\n", g_failures);
        return 1;
    }
    printf("test_chem %sPASSED!\n", hw ? "hw " : "");
    return 0;
}
