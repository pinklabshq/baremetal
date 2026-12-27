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

#include <baremetal/status.h>
#include <baremetal/tda.h>

#define PI_D 3.14159265358979323846264338327950288

static int g_failures = 0;

static void fail(const char *msg, int line)
{
    fprintf(stderr, "FAIL tests/test_tda.m:%d: %s\n", line, msg);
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

// ---------------------------------------------------------------------------
// Independent Pure-Double Reference Implementations
// ---------------------------------------------------------------------------

typedef struct ref_e {
    double w;
    uint32_t u, v;
} ref_e;

static int cmp_ref_e(const void *pa, const void *pb)
{
    const ref_e *a = (const ref_e *)pa, *b = (const ref_e *)pb;
    if (a->w < b->w) return -1;
    if (a->w > b->w) return 1;
    if (a->u < b->u) return -1;
    if (a->u > b->u) return 1;
    return (a->v > b->v) - (a->v < b->v);
}

static uint32_t ref_uf_find(uint32_t *p, uint32_t x)
{
    while (p[x] != x) { p[x] = p[p[x]]; x = p[x]; }
    return x;
}

static void ref_kruskal_points_d64(const float *pts, uint32_t n, uint32_t dim,
                                   int use_r, double max_r, double *deaths_out,
                                   uint32_t *beta0_out, double *tot_out)
{
    size_t m = ((size_t)n * (n - 1u)) / 2u;
    ref_e *es = (ref_e *)malloc(m * sizeof(ref_e));
    size_t w = 0u;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t j = i + 1u; j < n; j++) {
            double s = 0.0;
            for (uint32_t d = 0u; d < dim; d++) {
                double df = (double)pts[i * dim + d] - (double)pts[j * dim + d];
                s += df * df;
            }
            double dist = sqrt(s);
            if (!use_r || dist <= max_r) {
                es[w++] = (ref_e){dist, i, j};
            }
        }
    }
    qsort(es, w, sizeof(ref_e), cmp_ref_e);
    uint32_t *par = (uint32_t *)malloc(n * sizeof(uint32_t));
    for (uint32_t i = 0u; i < n; i++) par[i] = i;
    uint32_t k = 0u;
    double tot = 0.0;
    for (size_t i = 0u; i < w && k < n - 1u; i++) {
        uint32_t ru = ref_uf_find(par, es[i].u), rv = ref_uf_find(par, es[i].v);
        if (ru == rv) continue;
        if (ru < rv) par[rv] = ru; else par[ru] = rv;
        deaths_out[k++] = es[i].w;
        tot += es[i].w;
    }
    for (uint32_t i = k; i < n - 1u; i++) deaths_out[i] = 0.0;
    *beta0_out = n - k;
    *tot_out = tot;
    free(es);
    free(par);
}

// Independent exact standard-algorithm left-to-right F2 reduction reference
static void ref_std_f2_reduce(const uint32_t *bdy, uint32_t n_rows,
                              uint32_t n_cols, uint32_t k_bdy,
                              uint32_t *pairs_out, uint32_t *n_pairs_out)
{
    uint32_t **cols = (uint32_t **)calloc(n_cols > 0u ? n_cols : 1u, sizeof(uint32_t *));
    uint32_t *clen = (uint32_t *)calloc(n_cols > 0u ? n_cols : 1u, sizeof(uint32_t));
    uint32_t *piv = (uint32_t *)malloc((n_rows > 0u ? n_rows : 1u) * sizeof(uint32_t));
    for (uint32_t r = 0u; r < n_rows; r++) piv[r] = UINT32_MAX;
    uint32_t np = 0u;
    for (uint32_t c = 0u; c < n_cols; c++) {
        uint32_t *cur = (uint32_t *)malloc(k_bdy * sizeof(uint32_t));
        uint32_t cn = k_bdy;
        for (uint32_t j = 0u; j < k_bdy; j++) cur[j] = bdy[c * k_bdy + j];
        for (uint32_t a = 0u; a < k_bdy; a++)
            for (uint32_t b = a + 1u; b < k_bdy; b++)
                if (cur[a] > cur[b]) { uint32_t t = cur[a]; cur[a] = cur[b]; cur[b] = t; }
        while (cn > 0u) {
            uint32_t low = cur[cn - 1u];
            uint32_t p = piv[low];
            if (p == UINT32_MAX) {
                piv[low] = c;
                cols[c] = cur;
                clen[c] = cn;
                pairs_out[np * 2u + 0u] = low;
                pairs_out[np * 2u + 1u] = c;
                np++;
                cur = NULL;
                break;
            }
            uint32_t pn = clen[p];
            uint32_t *nxt = (uint32_t *)malloc((cn + pn) * sizeof(uint32_t));
            uint32_t ia = 0u, ib = 0u, k = 0u;
            while (ia < cn && ib < pn) {
                if (cur[ia] < cols[p][ib]) nxt[k++] = cur[ia++];
                else if (cols[p][ib] < cur[ia]) nxt[k++] = cols[p][ib++];
                else { ia++; ib++; }
            }
            while (ia < cn) nxt[k++] = cur[ia++];
            while (ib < pn) nxt[k++] = cols[p][ib++];
            free(cur);
            cur = nxt;
            cn = k;
        }
        free(cur);
    }
    *n_pairs_out = np;
    for (uint32_t c = 0u; c < n_cols; c++) free(cols[c]);
    free(cols);
    free(clen);
    free(piv);
}

// Independent full-grid cubical Euler characteristic at sublevel threshold t
static int64_t ref_cubical_euler_sublevel(const float *f, uint32_t nx,
                                          uint32_t ny, uint32_t nz, float t)
{
    uint32_t pl = nx * ny;
    int64_t c0 = 0, c1 = 0, c2 = 0, c3 = 0;
    for (uint32_t z = 0u; z < nz; z++) {
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                uint32_t v = z * pl + y * nx + x;
                if (f[v] <= t) c0++;
                if (x + 1u < nx && f[v] <= t && f[v + 1u] <= t) c1++;
                if (y + 1u < ny && f[v] <= t && f[v + nx] <= t) c1++;
                if (z + 1u < nz && f[v] <= t && f[v + pl] <= t) c1++;
                if (x + 1u < nx && y + 1u < ny && f[v] <= t && f[v + 1u] <= t &&
                    f[v + nx] <= t && f[v + nx + 1u] <= t) c2++;
                if (x + 1u < nx && z + 1u < nz && f[v] <= t && f[v + 1u] <= t &&
                    f[v + pl] <= t && f[v + pl + 1u] <= t) c2++;
                if (y + 1u < ny && z + 1u < nz && f[v] <= t && f[v + nx] <= t &&
                    f[v + pl] <= t && f[v + pl + nx] <= t) c2++;
                if (x + 1u < nx && y + 1u < ny && z + 1u < nz &&
                    f[v] <= t && f[v + 1u] <= t && f[v + nx] <= t &&
                    f[v + nx + 1u] <= t && f[v + pl] <= t && f[v + pl + 1u] <= t &&
                    f[v + pl + nx] <= t && f[v + pl + nx + 1u] <= t) c3++;
            }
        }
    }
    return c0 - c1 + c2 - c3;
}

// Independent full-grid (m+n)x(m+n) pure-double Hungarian reference for W_p
static double ref_augmented_wass_d64(const float *X, uint32_t m, const float *Y,
                                     uint32_t n, int p_ord)
{
    uint32_t N = m + n;
    if (N == 0u) return 0.0;
    double *C = (double *)calloc((size_t)N * N, sizeof(double));
    for (uint32_t i = 0u; i < m; i++) {
        double bx = X[i * 2u], dx = X[i * 2u + 1u];
        double diag = 0.5 * (dx - bx);
        double dp = p_ord == 2 ? diag * diag : diag;
        for (uint32_t j = 0u; j < n; j++) {
            double c = fmax(fabs(bx - Y[j * 2u]), fabs(dx - Y[j * 2u + 1u]));
            C[i * N + j] = p_ord == 2 ? c * c : c;
        }
        for (uint32_t j = 0u; j < m; j++) C[i * N + n + j] = dp;
    }
    for (uint32_t j = 0u; j < n; j++) {
        double by = Y[j * 2u], dy = Y[j * 2u + 1u];
        double diag = 0.5 * (dy - by);
        double dp = p_ord == 2 ? diag * diag : diag;
        for (uint32_t i = 0u; i < n; i++) C[(m + i) * N + j] = dp;
    }
    double *u = (double *)calloc(N + 1u, sizeof(double));
    double *v = (double *)calloc(N + 1u, sizeof(double));
    uint32_t *p = (uint32_t *)calloc(N + 1u, sizeof(uint32_t));
    uint32_t *way = (uint32_t *)calloc(N + 1u, sizeof(uint32_t));
    double *minv = (double *)malloc((N + 1u) * sizeof(double));
    uint8_t *used = (uint8_t *)malloc(N + 1u);
    for (uint32_t i = 1u; i <= N; i++) {
        p[0] = i;
        uint32_t j0 = 0u;
        for (uint32_t j = 0u; j <= N; j++) { minv[j] = DBL_MAX; used[j] = 0u; }
        do {
            used[j0] = 1u;
            uint32_t i0 = p[j0], j1 = 0u;
            double delta = DBL_MAX;
            for (uint32_t j = 1u; j <= N; j++) {
                if (used[j]) continue;
                double cur = C[(i0 - 1u) * N + (j - 1u)] - u[i0] - v[j];
                if (cur < minv[j]) { minv[j] = cur; way[j] = j0; }
                if (minv[j] < delta) { delta = minv[j]; j1 = j; }
            }
            for (uint32_t j = 0u; j <= N; j++) {
                if (used[j]) { u[p[j]] += delta; v[j] -= delta; }
                else minv[j] -= delta;
            }
            j0 = j1;
        } while (p[j0] != 0u);
        do { uint32_t j1 = way[j0]; p[j0] = p[j1]; j0 = j1; } while (j0 != 0u);
    }
    double tot = 0.0;
    for (uint32_t j = 1u; j <= N; j++) tot += C[(p[j] - 1u) * N + (j - 1u)];
    free(C); free(u); free(v); free(p); free(way); free(minv); free(used);
    return p_ord == 2 ? sqrt(tot > 0.0 ? tot : 0.0) : tot;
}

// ---------------------------------------------------------------------------
// Non-HW CPU & Validation Tests
// ---------------------------------------------------------------------------

static void test_validation_and_priority(void)
{
    // 1. H0 descriptor validation + NONFINITE > RANGE on descriptor AND data
    bm_tda_h0_params hp = {2u, 4u, 3u, 0u, BM_TDA_H0_POINTS, 0u, 0.0f, 0u, 0u};
    CHECK(bm_tda_h0_params_check(&hp) == BM_OK);
    hp.flags = 1u; CHECK(bm_tda_h0_params_check(&hp) == BM_ERR_ARG);
    hp.flags = 0u; hp.n_points = 1u; hp.max_radius = NAN;
    CHECK(bm_tda_h0_params_check(&hp) == BM_ERR_NONFINITE);
    hp.max_radius = -1.0f; CHECK(bm_tda_h0_params_check(&hp) == BM_ERR_RANGE);

    // Data NONFINITE > RANGE in EDGES mode (edge 0 out-of-range u=99, edge 1 NaN weight)
    bm_tda_h0_params he = {1u, 4u, 0u, 2u, BM_TDA_H0_EDGES, 0u, 0.0f, 0u, 0u};
    uint32_t euv_bad[4] = {99u, 0u, 1u, 2u};
    float ew_bad[2] = {-5.0f, NAN};
    float d_out[3]; uint32_t b0_out[1];
    CHECK(bm_cpu_tda_h0_persistence_f32(NULL, euv_bad, ew_bad, d_out, b0_out,
                                        NULL, NULL, &he, NULL) == BM_ERR_NONFINITE);
    ew_bad[1] = 1.0f;
    CHECK(bm_cpu_tda_h0_persistence_f32(NULL, euv_bad, ew_bad, d_out, b0_out,
                                        NULL, NULL, &he, NULL) == BM_ERR_RANGE);

    // 2. Rips descriptor NONFINITE > RANGE & overlap & capacity overflow
    bm_tda_rips_params rp = {4u, 2u, 2.0f, 1u, 0u, 0u, 0u};
    CHECK(bm_tda_rips_params_check(&rp) == BM_OK);
    rp.dim = 0u; rp.max_radius = INFINITY;
    CHECK(bm_tda_rips_params_check(&rp) == BM_ERR_NONFINITE);
    rp.dim = 2u; rp.max_radius = 2.0f;
    float rpts[8] = {0, 0, 1, 0, 0, 1, NAN, 1};
    uint32_t rcnt[3], reb[2]; float red[1];
    // Capacity max_edges=1 would overflow, but NaN in points MUST return NONFINITE!
    CHECK(bm_cpu_tda_rips_build_f32(rpts, rcnt, reb, red, NULL, NULL, NULL,
                                    NULL, NULL, &rp, NULL) == BM_ERR_NONFINITE);
    rpts[6] = 1.0f;
    CHECK(bm_cpu_tda_rips_build_f32(rpts, rcnt, reb, red, NULL, NULL, NULL,
                                    NULL, NULL, &rp, NULL) == BM_ERR_RANGE);
    // Overlap rejection
    CHECK(bm_cpu_tda_rips_build_f32(rpts, rcnt, (uint32_t *)rpts, red, NULL,
                                    NULL, NULL, NULL, NULL, &rp, NULL) == BM_ERR_ARG);

    // 3. PH validation
    bm_tda_ph_params php = {3u, 3u, 1u, 0u, 3u, 1u, 0u, 0u, 0u};
    CHECK(bm_tda_ph_params_check(&php) == BM_OK);
    uint32_t eb3[6] = {0, 1, 1, 2, 0, 0}; // duplicate vertex in edge 2 -> RANGE
    uint32_t tb3[3] = {0, 1, 2};
    uint32_t bo[3], pco[3];
    CHECK(bm_cpu_tda_ph_reduce_u32(eb3, tb3, NULL, bo, pco, NULL, NULL, NULL,
                                   &php, NULL) == BM_ERR_RANGE);

    // 4. Cubical descriptor NONFINITE > RANGE
    bm_tda_cubical_params cp = {4u, 4u, 1u, 16u, 16u, 0u, 0.0f, 0u, 0u};
    CHECK(bm_tda_cubical_params_check(&cp) == BM_OK);
    cp.nx = 1u; cp.min_persistence = NAN;
    CHECK(bm_tda_cubical_params_check(&cp) == BM_ERR_NONFINITE);

    // 5. Vectorize descriptor & data NONFINITE > RANGE
    bm_tda_vec_params vp = bm_tda_vec_params_default(1u, 2u);
    CHECK(bm_tda_vec_params_check(&vp) == BM_OK);
    vp.batch = 0u; vp.pi_sigma = NAN;
    CHECK(bm_tda_vec_params_check(&vp) == BM_ERR_NONFINITE);
    vp = bm_tda_vec_params_default(1u, 2u);
    vp.pi_h = 4u; vp.pi_w = 4u; vp.pl_layers = 0u; vp.grid_n = 0u;
    float bad_dg[4] = {2.0f, 1.0f, NAN, 3.0f}; // bar 0 d<b (RANGE), bar 1 NaN (NONFINITE)
    float pi_buf[16];
    CHECK(bm_cpu_tda_vectorize_f32(bad_dg, NULL, pi_buf, NULL, NULL, &vp, NULL) ==
          BM_ERR_NONFINITE);
    bad_dg[2] = 1.0f;
    CHECK(bm_cpu_tda_vectorize_f32(bad_dg, NULL, pi_buf, NULL, NULL, &vp, NULL) ==
          BM_ERR_RANGE);

    // 6. Diagram dist NONFINITE > RANGE
    bm_tda_dist_params dp = {2u, 2u, BM_TDA_DIST_BOTTLENECK, 0u, 0u};
    float bad_dg2[8] = {2.0f, 1.0f, 0.0f, 1.0f, 0.0f, NAN, 0.0f, 1.0f};
    float dist4[4];
    CHECK(bm_cpu_tda_diagram_dist_f32(bad_dg2, NULL, dist4, &dp, NULL) ==
          BM_ERR_NONFINITE);
    bad_dg2[5] = 1.0f;
    CHECK(bm_cpu_tda_diagram_dist_f32(bad_dg2, NULL, dist4, &dp, NULL) ==
          BM_ERR_RANGE);
}

static void test_cpu_h0(void)
{
    uint64_t rng = 0x16501ull;
    // 1. Pure-double Kruskal parity across multiple D (1, 3, 16, 64) + 1T==10T
    const uint32_t dims[4] = {1u, 3u, 16u, 64u};
    for (int di = 0; di < 4; di++) {
        const uint32_t B = 6u, N = 37u, D = dims[di];
        float *pts = (float *)malloc((size_t)B * N * D * sizeof(float));
        for (size_t i = 0u; i < (size_t)B * N * D; i++) {
            pts[i] = (float)(2.0 * u01(&rng) - 1.0);
        }
        float *d1 = (float *)malloc((size_t)B * (N - 1u) * sizeof(float));
        float *d10 = (float *)malloc((size_t)B * (N - 1u) * sizeof(float));
        uint32_t *b01 = (uint32_t *)malloc(B * sizeof(uint32_t));
        uint32_t *b010 = (uint32_t *)malloc(B * sizeof(uint32_t));
        float *tp1 = (float *)malloc(B * sizeof(float));
        uint32_t *e1 = (uint32_t *)malloc((size_t)B * (N - 1u) * 2u * sizeof(uint32_t));
        uint32_t *e10 = (uint32_t *)malloc((size_t)B * (N - 1u) * 2u * sizeof(uint32_t));

        bm_tda_h0_params p = {B, N, D, 0u, BM_TDA_H0_POINTS, 0u, 0.0f, 1u, 0u};
        CHECK(bm_cpu_tda_h0_persistence_f32(pts, NULL, NULL, d1, b01, tp1, e1, &p, NULL) == BM_OK);
        p.threads = 0u;
        CHECK(bm_cpu_tda_h0_persistence_f32(pts, NULL, NULL, d10, b010, NULL, e10, &p, NULL) == BM_OK);
        CHECK(memcmp(d1, d10, (size_t)B * (N - 1u) * sizeof(float)) == 0);
        CHECK(memcmp(b01, b010, B * sizeof(uint32_t)) == 0);
        CHECK(memcmp(e1, e10, (size_t)B * (N - 1u) * 2u * sizeof(uint32_t)) == 0);

        double *ref_d = (double *)malloc((N - 1u) * sizeof(double));
        for (uint32_t b = 0u; b < B; b++) {
            uint32_t rb0 = 0u; double rtot = 0.0;
            ref_kruskal_points_d64(pts + (size_t)b * N * D, N, D, 0, 0.0,
                                   ref_d, &rb0, &rtot);
            CHECK(b01[b] == rb0);
            CHECK(fabs((double)tp1[b] - rtot) / (rtot + 1e-12) < 1e-5);
            CHECK(rel_l2_f32_d64(d1 + (size_t)b * (N - 1u), ref_d, N - 1u) < 1e-6);
        }
        free(ref_d); free(pts); free(d1); free(d10); free(b01); free(b010);
        free(tp1); free(e1); free(e10);
    }

    // 2. Analytical K=5 well-separated clusters & Bottleneck Stability theorem
    {
        const uint32_t K = 5u, per_k = 10u, N = K * per_k, D = 3u;
        float pts_x[50 * 3], pts_y[50 * 3];
        const float eps = 0.05f;
        for (uint32_t k = 0u; k < K; k++) {
            float cx = (float)k * 10.0f;
            for (uint32_t j = 0u; j < per_k; j++) {
                uint32_t i = k * per_k + j;
                pts_x[i * 3u + 0u] = cx + (float)(0.2 * u01(&rng));
                pts_x[i * 3u + 1u] = (float)(0.2 * u01(&rng));
                pts_x[i * 3u + 2u] = (float)(0.2 * u01(&rng));
                // Perturb within ball of radius eps
                pts_y[i * 3u + 0u] = pts_x[i * 3u + 0u] + eps * (float)(u01(&rng) - 0.5);
                pts_y[i * 3u + 1u] = pts_x[i * 3u + 1u] + eps * (float)(u01(&rng) - 0.5);
                pts_y[i * 3u + 2u] = pts_x[i * 3u + 2u] + eps * (float)(u01(&rng) - 0.5);
            }
        }
        float dx[49], dy[49]; uint32_t b0x[1], b0y[1];
        bm_tda_h0_params p_cut = {1u, N, D, 0u, BM_TDA_H0_POINTS, 1u, 1.0f, 0u, 0u};
        CHECK(bm_cpu_tda_h0_persistence_f32(pts_x, NULL, NULL, dx, b0x, NULL, NULL, &p_cut, NULL) == BM_OK);
        CHECK(b0x[0] == K); // Exactly K=5 connected clusters at r=1.0!

        bm_tda_h0_params p_full = {1u, N, D, 0u, BM_TDA_H0_POINTS, 0u, 0.0f, 0u, 0u};
        CHECK(bm_cpu_tda_h0_persistence_f32(pts_x, NULL, NULL, dx, b0x, NULL, NULL, &p_full, NULL) == BM_OK);
        CHECK(bm_cpu_tda_h0_persistence_f32(pts_y, NULL, NULL, dy, b0y, NULL, NULL, &p_full, NULL) == BM_OK);
        CHECK(b0x[0] == 1u && b0y[0] == 1u);
        // Exactly K-1=4 inter-cluster deaths > 9.0, rest < 0.5
        uint32_t long_bars = 0u;
        for (uint32_t i = 0u; i < N - 1u; i++) if (dx[i] > 9.0f) long_bars++;
        CHECK(long_bars == K - 1u);

        // Verify exact Bottleneck Stability d_inf(Dgm0(X), Dgm0(Y)) <= 2 * d_H(X, Y) <= 2 * eps
        float dgms[2 * 49 * 2];
        for (uint32_t i = 0u; i < 49u; i++) {
            dgms[i * 2u + 0u] = 0.0f; dgms[i * 2u + 1u] = dx[i];
            dgms[(49u + i) * 2u + 0u] = 0.0f; dgms[(49u + i) * 2u + 1u] = dy[i];
        }
        float dmat[4];
        bm_tda_dist_params dp = {2u, 49u, BM_TDA_DIST_BOTTLENECK, 0u, 0u};
        CHECK(bm_cpu_tda_diagram_dist_f32(dgms, NULL, dmat, &dp, NULL) == BM_OK);
        CHECK(dmat[1] <= 2.0f * eps + 1e-5f);
    }

    // 3. Explicit sparse weighted edge lists + equal-weight tie-breaking + extreme scale
    {
        uint32_t euv[12] = {0, 1, 1, 2, 2, 3, 0, 3, 0, 2, 2, 2}; // 6 edges incl. self-loop
        float ew[6] = {1.0f, 1.0f, 1.0f, 1.0f, 0.5f, 0.1f};
        float d[3]; uint32_t b0[1], eo[6];
        bm_tda_h0_params pe = {1u, 4u, 0u, 6u, BM_TDA_H0_EDGES, 0u, 0.0f, 0u, 0u};
        CHECK(bm_cpu_tda_h0_persistence_f32(NULL, euv, ew, d, b0, NULL, eo, &pe, NULL) == BM_OK);
        CHECK(b0[0] == 1u);
        CHECK(fabsf(d[0] - 0.5f) < 1e-6f && fabsf(d[1] - 1.0f) < 1e-6f && fabsf(d[2] - 1.0f) < 1e-6f);
        CHECK(eo[0] == 0u && eo[1] == 2u); // (0, 2) first, then (0, 1), then (0, 3)
        CHECK(eo[2] == 0u && eo[3] == 1u && eo[4] == 0u && eo[5] == 3u);

        // Extreme scales 1e-20f and 1e20f
        float p_lo[12] = {0,0,0, 1e-20f,0,0, 0,2e-20f,0, 1e-20f,2e-20f,0};
        float p_hi[12] = {0,0,0, 1e20f,0,0, 0,2e20f,0, 1e20f,2e20f,0};
        bm_tda_h0_params px = {1u, 4u, 3u, 0u, BM_TDA_H0_POINTS, 0u, 0.0f, 0u, 0u};
        CHECK(bm_cpu_tda_h0_persistence_f32(p_lo, NULL, NULL, d, b0, NULL, NULL, &px, NULL) == BM_OK);
        CHECK(b0[0] == 1u && fabsf(d[0] - 1e-20f) < 1e-25f && fabsf(d[2] - 2e-20f) < 1e-25f);
        CHECK(bm_cpu_tda_h0_persistence_f32(p_hi, NULL, NULL, d, b0, NULL, NULL, &px, NULL) == BM_OK);
        CHECK(b0[0] == 1u && fabsf(d[0] - 1e20f) / 1e20f < 1e-5f && fabsf(d[2] - 2e20f) / 2e20f < 1e-5f);
    }
}

static void test_cpu_rips_and_ph_manifolds(void)
{
    uint64_t rng = 0x16502ull;
    // 1. Exhaustive pure-double clique parity + exact d_1 o d_2 = 0 (mod 2)
    {
        const uint32_t N = 28u, D = 4u;
        float pts[28 * 4];
        for (uint32_t i = 0u; i < N * D; i++) pts[i] = (float)(u01(&rng));
        const float rmax = 0.72f;
        bm_tda_rips_params rp = {N, D, rmax, 400u, 4000u, 0u, 0u};
        uint32_t cnt1[3], cnt10[3];
        uint32_t *eb1 = (uint32_t *)malloc(400u * 8u);
        uint32_t *eb10 = (uint32_t *)malloc(400u * 8u);
        float *ed1 = (float *)malloc(400u * 4u);
        float *ed10 = (float *)malloc(400u * 4u);
        uint64_t *em1 = (uint64_t *)malloc(400u * 8u);
        uint32_t *tb1 = (uint32_t *)malloc(4000u * 12u);
        uint32_t *tb10 = (uint32_t *)malloc(4000u * 12u);
        float *td1 = (float *)malloc(4000u * 4u);
        uint32_t *tv1 = (uint32_t *)malloc(4000u * 12u);
        uint64_t *tm1 = (uint64_t *)malloc(4000u * 8u);

        rp.threads = 1u;
        CHECK(bm_cpu_tda_rips_build_f32(pts, cnt1, eb1, ed1, em1, tb1, td1, tv1, tm1, &rp, NULL) == BM_OK);
        rp.threads = 0u;
        CHECK(bm_cpu_tda_rips_build_f32(pts, cnt10, eb10, ed10, NULL, tb10, NULL, NULL, NULL, &rp, NULL) == BM_OK);
        CHECK(cnt1[0] == N && cnt1[1] == cnt10[1] && cnt1[2] == cnt10[2]);
        CHECK(memcmp(eb1, eb10, cnt1[1] * 8u) == 0);
        CHECK(memcmp(tb1, tb10, cnt1[2] * 12u) == 0);

        // Independent exhaustive pure-double clique count & diameter verification
        uint32_t ref_E = 0u, ref_F = 0u;
        double dmat[28][28];
        for (uint32_t i = 0u; i < N; i++) {
            for (uint32_t j = i + 1u; j < N; j++) {
                double s = 0.0;
                for (uint32_t d = 0u; d < D; d++) {
                    double df = (double)pts[i * D + d] - (double)pts[j * D + d];
                    s += df * df;
                }
                dmat[i][j] = sqrt(s);
                if (dmat[i][j] <= (double)rmax) ref_E++;
            }
        }
        for (uint32_t i = 0u; i < N; i++)
            for (uint32_t j = i + 1u; j < N; j++)
                if (dmat[i][j] <= (double)rmax)
                    for (uint32_t k = j + 1u; k < N; k++)
                        if (dmat[i][k] <= (double)rmax && dmat[j][k] <= (double)rmax) ref_F++;
        CHECK(cnt1[1] == ref_E && cnt1[2] == ref_F);
        CHECK(ref_E > 20u && ref_F > 20u);

        // Verify exact Macaulay order + d_1 o d_2 = 0 (mod 2) on EVERY triangle!
        for (uint32_t e = 0u; e < cnt1[1]; e++) {
            uint32_t u = eb1[e * 2u], v = eb1[e * 2u + 1u];
            CHECK(u < v && em1[e] == bm_tda_macaulay_edge(u, v));
            CHECK(fabs((double)ed1[e] - dmat[u][v]) < 1e-6);
            if (e > 0u) CHECK(ed1[e] > ed1[e - 1u] || (ed1[e] == ed1[e - 1u] && em1[e] > em1[e - 1u]));
        }
        for (uint32_t t = 0u; t < cnt1[2]; t++) {
            uint32_t e0 = tb1[t * 3u], e1 = tb1[t * 3u + 1u], e2 = tb1[t * 3u + 2u];
            CHECK(e0 < e1 && e1 < e2 && e2 < cnt1[1]);
            // XOR of the 6 boundary vertex IDs must cancel identically (each vertex appears twice)!
            uint32_t v0 = eb1[e0 * 2u], v1 = eb1[e0 * 2u + 1u];
            uint32_t v2 = eb1[e1 * 2u], v3 = eb1[e1 * 2u + 1u];
            uint32_t v4 = eb1[e2 * 2u], v5 = eb1[e2 * 2u + 1u];
            CHECK((v0 ^ v1 ^ v2 ^ v3 ^ v4 ^ v5) == 0u);
            uint32_t ti = tv1[t * 3u], tj = tv1[t * 3u + 1u], tk = tv1[t * 3u + 2u];
            CHECK(tm1[t] == bm_tda_macaulay_tri(ti, tj, tk));
            double rdm = fmax(dmat[ti][tj], fmax(dmat[ti][tk], dmat[tj][tk]));
            CHECK(fabs((double)td1[t] - rdm) < 1e-6);
            if (t > 0u) CHECK(td1[t] > td1[t - 1u] || (td1[t] == td1[t - 1u] && tm1[t] > tm1[t - 1u]));
        }

        // Feed straight into ph_reduce and compare bit-exact against standard F2 reference!
        bm_tda_ph_params php = {N, cnt1[1], cnt1[2], 0u, cnt1[1], cnt1[2], 0u, 0u, 0u};
        uint32_t betti[3], pcnt[3];
        uint32_t *h0p = (uint32_t *)malloc(cnt1[1] * 8u);
        uint32_t *h1p = (uint32_t *)malloc(cnt1[2] * 8u);
        uint32_t *ref_h0 = (uint32_t *)malloc(cnt1[1] * 8u);
        uint32_t *ref_h1 = (uint32_t *)malloc(cnt1[2] * 8u);
        uint32_t rn0 = 0u, rn1 = 0u;
        bm_tda_info pinfo;
        CHECK(bm_cpu_tda_ph_reduce_u32(eb1, tb1, NULL, betti, pcnt, h0p, h1p, NULL, &php, &pinfo) == BM_OK);
        ref_std_f2_reduce(eb1, N, cnt1[1], 2u, ref_h0, &rn0);
        ref_std_f2_reduce(tb1, cnt1[1], cnt1[2], 3u, ref_h1, &rn1);
        CHECK(pcnt[0] == rn0 && pcnt[1] == rn1 && pcnt[2] == 0u);
        CHECK(memcmp(h0p, ref_h0, rn0 * 8u) == 0);
        CHECK(memcmp(h1p, ref_h1, rn1 * 8u) == 0);
        // Exact Euler-Poincare identity: b0 - b1 + b2 == V - E + F
        CHECK((int64_t)betti[0] - (int64_t)betti[1] + (int64_t)betti[2] ==
              (int64_t)N - (int64_t)cnt1[1] + (int64_t)cnt1[2]);
        CHECK(pinfo.apparent_pairs > 0u && pinfo.cleared_cols > 0u);

        free(eb1); free(eb10); free(ed1); free(ed10); free(em1);
        free(tb1); free(tb10); free(td1); free(tv1); free(tm1);
        free(h0p); free(h1p); free(ref_h0); free(ref_h1);
    }

    // 2. Canonical Manifold Proofs:
    // (a) Sampled Circle S^1 via Rips -> beta = (1, 1, 0)
    {
        const uint32_t N = 24u;
        float s1[24 * 2];
        for (uint32_t i = 0u; i < N; i++) {
            double th = 2.0 * PI_D * (double)i / (double)N;
            s1[i * 2u + 0u] = (float)cos(th);
            s1[i * 2u + 1u] = (float)sin(th);
        }
        uint32_t cnt[3], eb[300 * 2], tb[1000 * 3]; float ed[300];
        // Chord lengths on N=24 radius-1 circle: k=1 -> 0.261, k=2 -> 0.518, k=3 -> 0.765.
        // r = 0.55 includes k=1,2 (triangles) and excludes k=3 (unfilled 4-cliques).
        bm_tda_rips_params rp = {N, 2u, 0.55f, 300u, 1000u, 0u, 0u};
        CHECK(bm_cpu_tda_rips_build_f32(s1, cnt, eb, ed, NULL, tb, NULL, NULL, NULL, &rp, NULL) == BM_OK);
        bm_tda_ph_params php = {N, cnt[1], cnt[2], 0u, 0u, 0u, 0u, 0u, 0u};
        uint32_t b[3], pc[3];
        CHECK(bm_cpu_tda_ph_reduce_u32(eb, tb, NULL, b, pc, NULL, NULL, NULL, &php, NULL) == BM_OK);
        CHECK(b[0] == 1u && b[1] == 1u && b[2] == 0u);
        // 1-skeleton Euler-Poincare identity: b0 - b1 == V - E
        bm_tda_ph_params php1 = {N, cnt[1], 0u, 0u, 0u, 0u, 0u, 0u, 0u};
        uint32_t b1s[3], pc1s[3];
        CHECK(bm_cpu_tda_ph_reduce_u32(eb, NULL, NULL, b1s, pc1s, NULL, NULL, NULL, &php1, NULL) == BM_OK);
        CHECK((int64_t)b1s[0] - (int64_t)b1s[1] == (int64_t)N - (int64_t)cnt[1]);
    }
    // (b) Triangulated Octahedron S^2: V=6, E=12, F=8 -> beta = (1, 0, 1)
    {
        uint32_t eb[12 * 2] = {0,2, 0,3, 0,4, 0,5, 1,2, 1,3, 1,4, 1,5, 2,4, 4,3, 3,5, 5,2};
        uint32_t tb[8 * 3] = {0,2,8, 2,1,9, 1,3,10, 3,0,11, 4,6,8, 6,5,9, 5,7,10, 7,4,11};
        bm_tda_ph_params php = {6u, 12u, 8u, 0u, 0u, 0u, 0u, 0u, 0u};
        uint32_t b[3], pc[3];
        CHECK(bm_cpu_tda_ph_reduce_u32(eb, tb, NULL, b, pc, NULL, NULL, NULL, &php, NULL) == BM_OK);
        CHECK(b[0] == 1u && b[1] == 0u && b[2] == 1u);
    }
    // (c) Triangulated Flat Torus T^2 (4x4 periodic grid: V=16, E=48, F=32 -> beta = (1, 2, 1))
    {
        const uint32_t G = 4u, V = 16u, E = 48u, F = 32u;
        uint32_t eb[48 * 2], tb[32 * 3];
        uint32_t h_id[16], v_id[16], d_id[16];
        uint32_t ei = 0u, fi = 0u;
        for (uint32_t y = 0u; y < G; y++) {
            for (uint32_t x = 0u; x < G; x++) {
                uint32_t u = y * G + x;
                uint32_t xr = y * G + ((x + 1u) % G);
                uint32_t yd = ((y + 1u) % G) * G + x;
                uint32_t dr = ((y + 1u) % G) * G + ((x + 1u) % G);
                h_id[u] = ei; eb[ei * 2u] = u; eb[ei * 2u + 1u] = xr; ei++;
                v_id[u] = ei; eb[ei * 2u] = u; eb[ei * 2u + 1u] = yd; ei++;
                d_id[u] = ei; eb[ei * 2u] = u; eb[ei * 2u + 1u] = dr; ei++;
            }
        }
        for (uint32_t y = 0u; y < G; y++) {
            for (uint32_t x = 0u; x < G; x++) {
                uint32_t u = y * G + x;
                uint32_t xr = y * G + ((x + 1u) % G);
                uint32_t yd = ((y + 1u) % G) * G + x;
                tb[fi * 3u] = h_id[u]; tb[fi * 3u + 1u] = v_id[xr]; tb[fi * 3u + 2u] = d_id[u]; fi++;
                tb[fi * 3u] = v_id[u]; tb[fi * 3u + 1u] = h_id[yd]; tb[fi * 3u + 2u] = d_id[u]; fi++;
            }
        }
        bm_tda_ph_params php = {V, E, F, 0u, E, F, 0u, 0u, 0u};
        uint32_t b[3], pc[3], h0p[48 * 2], h1p[32 * 2];
        CHECK(bm_cpu_tda_ph_reduce_u32(eb, tb, NULL, b, pc, h0p, h1p, NULL, &php, NULL) == BM_OK);
        CHECK(b[0] == 1u && b[1] == 2u && b[2] == 1u);
        CHECK((int64_t)b[0] - (int64_t)b[1] + (int64_t)b[2] == (int64_t)V - (int64_t)E + (int64_t)F);
    }
    // (d) Solid Tetrahedron with d_3 (V=4, E=6, F=4, T=1) -> beta = (1, 0, 0, 0), 1 H2 pair!
    {
        uint32_t eb[6 * 2] = {0,1, 0,2, 1,2, 0,3, 1,3, 2,3};
        uint32_t tb[4 * 3] = {0,1,2, 0,3,4, 1,3,5, 2,4,5};
        uint32_t qb[1 * 4] = {0,1,2,3};
        bm_tda_ph_params php = {4u, 6u, 4u, 1u, 6u, 4u, 1u, 0u, 0u};
        uint32_t b[3], pc[3], h0p[12], h1p[8], h2p[2];
        bm_tda_info info;
        CHECK(bm_cpu_tda_ph_reduce_u32(eb, tb, qb, b, pc, h0p, h1p, h2p, &php, &info) == BM_OK);
        CHECK(b[0] == 1u && b[1] == 0u && b[2] == 0u && info.counts[3] == 0u);
        CHECK(pc[0] == 3u && pc[1] == 3u && pc[2] == 1u);
        CHECK(h2p[0] == 3u && h2p[1] == 0u);
    }
    // (e) Disjoint union S^1 (cycle 6) U S^2 (octahedron) U T^2 (4x4 torus):
    //     beta = (1,1,0) + (1,0,1) + (1,2,1) = (3, 3, 2)
    {
        const uint32_t V = 6u + 6u + 16u;
        const uint32_t E = 6u + 12u + 48u;
        const uint32_t F = 0u + 8u + 32u;
        uint32_t eb[66 * 2], tb[40 * 3];
        uint32_t ei = 0u, fi = 0u;
        // S^1: vertices 0..5, edges 0..5
        for (uint32_t i = 0u; i < 6u; i++) {
            eb[ei * 2u] = i; eb[ei * 2u + 1u] = (i + 1u) % 6u; ei++;
        }
        // S^2: vertices 6..11, edges 6..17, faces 0..7
        const uint32_t s2_eb[12 * 2] = {0,2, 0,3, 0,4, 0,5, 1,2, 1,3, 1,4, 1,5, 2,4, 4,3, 3,5, 5,2};
        const uint32_t s2_tb[8 * 3] = {0,2,8, 2,1,9, 1,3,10, 3,0,11, 4,6,8, 6,5,9, 5,7,10, 7,4,11};
        const uint32_t e_s2 = ei;
        for (uint32_t i = 0u; i < 12u; i++) {
            eb[ei * 2u] = s2_eb[i * 2u] + 6u; eb[ei * 2u + 1u] = s2_eb[i * 2u + 1u] + 6u; ei++;
        }
        for (uint32_t i = 0u; i < 8u; i++) {
            tb[fi * 3u] = s2_tb[i * 3u] + e_s2;
            tb[fi * 3u + 1u] = s2_tb[i * 3u + 1u] + e_s2;
            tb[fi * 3u + 2u] = s2_tb[i * 3u + 2u] + e_s2;
            fi++;
        }
        // T^2: vertices 12..27, edges 18..65, faces 8..39
        const uint32_t G = 4u, v_t2 = 12u;
        uint32_t h_id[16], v_id[16], d_id[16];
        for (uint32_t y = 0u; y < G; y++) {
            for (uint32_t x = 0u; x < G; x++) {
                uint32_t u = y * G + x;
                uint32_t xr = y * G + ((x + 1u) % G);
                uint32_t yd = ((y + 1u) % G) * G + x;
                uint32_t dr = ((y + 1u) % G) * G + ((x + 1u) % G);
                h_id[u] = ei; eb[ei * 2u] = v_t2 + u; eb[ei * 2u + 1u] = v_t2 + xr; ei++;
                v_id[u] = ei; eb[ei * 2u] = v_t2 + u; eb[ei * 2u + 1u] = v_t2 + yd; ei++;
                d_id[u] = ei; eb[ei * 2u] = v_t2 + u; eb[ei * 2u + 1u] = v_t2 + dr; ei++;
            }
        }
        for (uint32_t y = 0u; y < G; y++) {
            for (uint32_t x = 0u; x < G; x++) {
                uint32_t u = y * G + x;
                uint32_t xr = y * G + ((x + 1u) % G);
                uint32_t yd = ((y + 1u) % G) * G + x;
                tb[fi * 3u] = h_id[u]; tb[fi * 3u + 1u] = v_id[xr]; tb[fi * 3u + 2u] = d_id[u]; fi++;
                tb[fi * 3u] = v_id[u]; tb[fi * 3u + 1u] = h_id[yd]; tb[fi * 3u + 2u] = d_id[u]; fi++;
            }
        }
        bm_tda_ph_params php = {V, E, F, 0u, 0u, 0u, 0u, 0u, 0u};
        uint32_t b[3], pc[3];
        CHECK(bm_cpu_tda_ph_reduce_u32(eb, tb, NULL, b, pc, NULL, NULL, NULL, &php, NULL) == BM_OK);
        CHECK(b[0] == 3u && b[1] == 3u && b[2] == 2u);
        CHECK((int64_t)b[0] - (int64_t)b[1] + (int64_t)b[2] == (int64_t)V - (int64_t)E + (int64_t)F);
    }
}

static void test_cpu_cubical(void)
{
    uint64_t rng = 0x16503ull;
    // 1. 2D Multi-Bump Analytical Field: exact Morse Euler = 1, sublevel Euler,
    //    exact H0 & H1 bars, and exact Bottleneck Stability d_inf <= eps!
    {
        const uint32_t nx = 24u, ny = 24u;
        float f[24 * 24], f_pert[24 * 24];
        const float eps = 0.04f;
        for (uint32_t y = 0u; y < ny; y++) {
            for (uint32_t x = 0u; x < nx; x++) {
                double xx = (double)x / (double)(nx - 1u);
                double yy = (double)y / (double)(ny - 1u);
                double val = sin(2.5 * PI_D * xx) * cos(2.5 * PI_D * yy) +
                             0.15 * xx - 0.1 * yy;
                f[y * nx + x] = (float)val;
                f_pert[y * nx + x] = (float)val + eps * (float)(2.0 * u01(&rng) - 1.0);
            }
        }
        uint32_t cc[4], pc[3], cc_p[4], pc_p[3];
        float h0[512 * 2], h1[512 * 2], h0_p[512 * 2], h1_p[512 * 2];
        bm_tda_cubical_params cp = {nx, ny, 1u, 512u, 512u, 0u, 0.0f, 0u, 0u};
        CHECK(bm_cpu_tda_cubical_ph_f32(f, cc, pc, h0, h1, NULL, &cp, NULL) == BM_OK);
        CHECK(bm_cpu_tda_cubical_ph_f32(f_pert, cc_p, pc_p, h0_p, h1_p, NULL, &cp, NULL) == BM_OK);
        // Exact Discrete Morse Homology Theorem on contractible 2D box: c0 - c1 + c2 == 1
        CHECK(cc[3] == 0u);
        CHECK((int64_t)cc[0] - (int64_t)cc[1] + (int64_t)cc[2] == 1);
        CHECK((int64_t)cc_p[0] - (int64_t)cc_p[1] + (int64_t)cc_p[2] == 1);
        CHECK(pc[0] > 0u && pc[1] > 0u);

        // Verify exact sublevel Euler characteristic from persistence bars:
        // chi(K_t) = beta_0(t) - beta_1(t) = 1 + |{H0 bar: b <= t < d}| - |{H1 bar: b <= t < d}|
        // (for t >= min(f)!)
        float fmin = f[0];
        for (uint32_t i = 1u; i < nx * ny; i++) if (f[i] < fmin) fmin = f[i];
        const float ts[5] = {fmin + 0.1f, -0.5f, 0.0f, 0.4f, 0.85f};
        for (int ti = 0; ti < 5; ti++) {
            float t = ts[ti];
            int64_t ref_chi = ref_cubical_euler_sublevel(f, nx, ny, 1u, t);
            int64_t b0_t = (t >= fmin) ? 1 : 0;
            for (uint32_t i = 0u; i < pc[0]; i++)
                if (h0[i * 2u] <= t && t < h0[i * 2u + 1u]) b0_t++;
            int64_t b1_t = 0;
            for (uint32_t i = 0u; i < pc[1]; i++)
                if (h1[i * 2u] <= t && t < h1[i * 2u + 1u]) b1_t++;
            CHECK(b0_t - b1_t == ref_chi);
        }

        // Verify exact Bottleneck Stability Theorem: d_inf(Dgm(f), Dgm(f+delta)) <= eps!
        uint32_t m0 = pc[0] > pc_p[0] ? pc[0] : pc_p[0];
        if (m0 > 0u && m0 <= BM_TDA_DIST_MAX_BARS) {
            float *dgms = (float *)calloc((size_t)2u * m0 * 2u, sizeof(float));
            memcpy(dgms, h0, pc[0] * 8u);
            memcpy(dgms + m0 * 2u, h0_p, pc_p[0] * 8u);
            uint32_t bc[2] = {pc[0], pc_p[0]};
            float dm[4];
            bm_tda_dist_params dp = {2u, m0, BM_TDA_DIST_BOTTLENECK, 0u, 0u};
            CHECK(bm_cpu_tda_diagram_dist_f32(dgms, bc, dm, &dp, NULL) == BM_OK);
            CHECK(dm[1] <= eps + 1e-5f);
            free(dgms);
        }
        uint32_t m1 = pc[1] > pc_p[1] ? pc[1] : pc_p[1];
        if (m1 > 0u && m1 <= BM_TDA_DIST_MAX_BARS) {
            float *dgms = (float *)calloc((size_t)2u * m1 * 2u, sizeof(float));
            memcpy(dgms, h1, pc[1] * 8u);
            memcpy(dgms + m1 * 2u, h1_p, pc_p[1] * 8u);
            uint32_t bc[2] = {pc[1], pc_p[1]};
            float dm[4];
            bm_tda_dist_params dp = {2u, m1, BM_TDA_DIST_BOTTLENECK, 0u, 0u};
            CHECK(bm_cpu_tda_diagram_dist_f32(dgms, bc, dm, &dp, NULL) == BM_OK);
            CHECK(dm[1] <= eps + 1e-5f);
            free(dgms);
        }
    }

    // 2. 3D Volume with Ring-Trough (H1), Two Wells (H0), & Interior Cavity (H2):
    //    exact Morse Euler = 1 AND exact sublevel Euler across H0, H1, H2!
    {
        const uint32_t nx = 12u, ny = 12u, nz = 12u;
        float f[12 * 12 * 12];
        for (uint32_t z = 0u; z < nz; z++) {
            for (uint32_t y = 0u; y < ny; y++) {
                for (uint32_t x = 0u; x < nx; x++) {
                    double dx = (double)x - 5.5, dy = (double)y - 5.5, dz = (double)z - 5.5;
                    double r = sqrt(dx * dx + dy * dy + dz * dz);
                    // Spherical shell trough around r=3.5 (creates H2 void around center!)
                    // + sinusoidal modulation (creates H0 wells & H1 loops!)
                    double v = (r - 3.5) * (r - 3.5) + 0.35 * sin(0.9 * (double)x) * cos(0.9 * (double)y);
                    f[(z * ny + y) * nx + x] = (float)v;
                }
            }
        }
        uint32_t cc[4], pc[3];
        float h0[1024 * 2], h1[1024 * 2], h2[1024 * 2];
        bm_tda_cubical_params cp = {nx, ny, nz, 1024u, 1024u, 1024u, 0.0f, 0u, 0u};
        CHECK(bm_cpu_tda_cubical_ph_f32(f, cc, pc, h0, h1, h2, &cp, NULL) == BM_OK);
        CHECK((int64_t)cc[0] - (int64_t)cc[1] + (int64_t)cc[2] - (int64_t)cc[3] == 1);
        CHECK(pc[2] >= 1u); // Dominant H2 cavity at r=0!

        float fmin = f[0];
        for (uint32_t i = 1u; i < nx * ny * nz; i++) if (f[i] < fmin) fmin = f[i];
        const float ts[5] = {fmin + 0.2f, 0.8f, 2.0f, 5.0f, 10.0f};
        for (int ti = 0; ti < 5; ti++) {
            float t = ts[ti];
            int64_t ref_chi = ref_cubical_euler_sublevel(f, nx, ny, nz, t);
            int64_t b0 = (t >= fmin) ? 1 : 0, b1 = 0, b2 = 0;
            for (uint32_t i = 0u; i < pc[0]; i++) if (h0[i*2u] <= t && t < h0[i*2u+1u]) b0++;
            for (uint32_t i = 0u; i < pc[1]; i++) if (h1[i*2u] <= t && t < h1[i*2u+1u]) b1++;
            for (uint32_t i = 0u; i < pc[2]; i++) if (h2[i*2u] <= t && t < h2[i*2u+1u]) b2++;
            CHECK(b0 - b1 + b2 == ref_chi);
        }
    }
}

static void test_cpu_vectorize(void)
{
    uint64_t rng = 0x16504ull;
    const uint32_t B = 6u, M = 32u, H = 16u, W = 20u, K = 4u, G = 32u;
    float dgms[6 * 32 * 2];
    uint32_t bc[6];
    for (uint32_t b = 0u; b < B; b++) {
        bc[b] = (b == 0u) ? 0u : (5u + (b * 5u) % M);
        for (uint32_t i = 0u; i < M; i++) {
            float bi = (float)(0.8 * u01(&rng));
            float pi = (float)(0.05 + 0.7 * u01(&rng));
            dgms[(b * M + i) * 2u + 0u] = bi;
            dgms[(b * M + i) * 2u + 1u] = bi + pi;
        }
    }

    const bm_tda_weight_kind wkinds[3] = {BM_TDA_WEIGHT_LINEAR, BM_TDA_WEIGHT_RAMP,
                                         BM_TDA_WEIGHT_ARCTAN};
    for (int wi = 0; wi < 3; wi++) {
        bm_tda_vec_params vp = bm_tda_vec_params_default(B, M);
        vp.pi_h = H; vp.pi_w = W; vp.pi_sigma = 0.08f;
        vp.pi_weight = wkinds[wi]; vp.pi_weight_scale = 0.35f;
        vp.pl_layers = K; vp.grid_n = G; vp.grid_min = 0.0f; vp.grid_max = 1.6f;

        float *pi = (float *)malloc((size_t)B * H * W * sizeof(float));
        float *pl = (float *)malloc((size_t)B * K * G * sizeof(float));
        uint32_t *bt = (uint32_t *)malloc((size_t)B * G * sizeof(uint32_t));
        CHECK(bm_cpu_tda_vectorize_f32(dgms, bc, pi, pl, bt, &vp, NULL) == BM_OK);

        // Pure-double independent reference for PI, PL, and Betti
        double *ref_pi = (double *)calloc((size_t)B * H * W, sizeof(double));
        double *ref_pl = (double *)calloc((size_t)B * K * G, sizeof(double));
        for (uint32_t b = 0u; b < B; b++) {
            for (uint32_t y = 0u; y < H; y++) {
                double vy = vp.pi_p_min + (((double)y + 0.5) / H) * (vp.pi_p_max - vp.pi_p_min);
                for (uint32_t x = 0u; x < W; x++) {
                    double ux = vp.pi_b_min + (((double)x + 0.5) / W) * (vp.pi_b_max - vp.pi_b_min);
                    double s = 0.0;
                    for (uint32_t i = 0u; i < bc[b]; i++) {
                        double bi = dgms[(b * M + i) * 2u];
                        double pr = dgms[(b * M + i) * 2u + 1u] - bi;
                        double w = (wkinds[wi] == BM_TDA_WEIGHT_LINEAR) ? pr
                                 : (wkinds[wi] == BM_TDA_WEIGHT_RAMP) ? fmin(1.0, pr / vp.pi_weight_scale)
                                 : atan(pr / vp.pi_weight_scale);
                        double du = (ux - bi) / vp.pi_sigma;
                        double dv = (vy - pr) / vp.pi_sigma;
                        s += w * exp(-0.5 * (du * du + dv * dv));
                    }
                    ref_pi[(b * H + y) * W + x] = s;
                }
            }
            for (uint32_t j = 0u; j < G; j++) {
                double tj = vp.grid_min + ((double)j / (G - 1u)) * (vp.grid_max - vp.grid_min);
                uint32_t rbc = 0u;
                double vals[32];
                for (uint32_t i = 0u; i < bc[b]; i++) {
                    double bi = dgms[(b * M + i) * 2u], di = dgms[(b * M + i) * 2u + 1u];
                    if (bi <= tj && tj < di) rbc++;
                    double tv = fmax(0.0, fmin(tj - bi, di - tj));
                    vals[i] = tv;
                }
                CHECK(bt[b * G + j] == rbc);
                for (uint32_t i = 0u; i < bc[b]; i++)
                    for (uint32_t q = i + 1u; q < bc[b]; q++)
                        if (vals[q] > vals[i]) { double t = vals[i]; vals[i] = vals[q]; vals[q] = t; }
                for (uint32_t k = 0u; k < K; k++) {
                    ref_pl[(b * K + k) * G + j] = k < bc[b] ? vals[k] : 0.0;
                    // Exact non-negativity & monotone layer ordering!
                    float cur = pl[(b * K + k) * G + j];
                    CHECK(cur >= 0.0f);
                    if (k > 0u) CHECK(pl[(b * K + k - 1u) * G + j] >= cur);
                }
            }
        }
        CHECK(rel_l2_f32_d64(pi, ref_pi, (size_t)B * H * W) < 1e-6);
        CHECK(rel_l2_f32_d64(pl, ref_pl, (size_t)B * K * G) < 1e-6);
        free(pi); free(pl); free(bt); free(ref_pi); free(ref_pl);
    }

    // Extreme scale 1e18f and 1e-18f check
    {
        float dg_hi[2] = {0.5e18f, 1.0e18f};
        float pi_hi[16];
        bm_tda_vec_params vp = bm_tda_vec_params_default(1u, 1u);
        vp.pi_h = 4u; vp.pi_w = 4u; vp.pi_b_min = 0.0f; vp.pi_b_max = 1e18f;
        vp.pi_p_min = 0.0f; vp.pi_p_max = 1e18f; vp.pi_sigma = 0.2e18f;
        vp.pl_layers = 0u; vp.grid_n = 0u;
        CHECK(bm_cpu_tda_vectorize_f32(dg_hi, NULL, pi_hi, NULL, NULL, &vp, NULL) == BM_OK);
        for (int i = 0; i < 16; i++) CHECK(isfinite(pi_hi[i]) && pi_hi[i] >= 0.0f);
    }
}

static void test_cpu_diagram_dist(void)
{
    uint64_t rng = 0x16505ull;
    const uint32_t B = 8u, M = 18u;
    float dgms[8 * 18 * 2];
    uint32_t bc[8];
    for (uint32_t b = 0u; b < B; b++) {
        bc[b] = (b == 0u) ? 0u : (4u + (b * 3u) % (M - 4u));
        for (uint32_t i = 0u; i < M; i++) {
            float bi = (float)(2.0 * u01(&rng));
            float pi = (float)(0.05 + 1.2 * u01(&rng));
            dgms[(b * M + i) * 2u + 0u] = bi;
            dgms[(b * M + i) * 2u + 1u] = bi + pi;
        }
    }

    const bm_tda_dist_metric mets[3] = {BM_TDA_DIST_BOTTLENECK,
                                        BM_TDA_DIST_WASSERSTEIN_1,
                                        BM_TDA_DIST_WASSERSTEIN_2};
    for (int mi = 0; mi < 3; mi++) {
        float D[64];
        bm_tda_dist_params dp = {B, M, mets[mi], 0u, 0u};
        CHECK(bm_cpu_tda_diagram_dist_f32(dgms, bc, D, &dp, NULL) == BM_OK);
        // Exact Metric Axioms: D[a,a] == 0, D[a,b] == D[b,a], triangle inequality!
        for (uint32_t a = 0u; a < B; a++) {
            CHECK(D[a * B + a] == 0.0f);
            for (uint32_t b = 0u; b < B; b++) {
                CHECK(isfinite(D[a * B + b]) && D[a * B + b] >= 0.0f);
                CHECK(D[a * B + b] == D[b * B + a]);
                for (uint32_t c = 0u; c < B; c++) {
                    CHECK(D[a * B + c] <= D[a * B + b] + D[b * B + c] + 1e-5f);
                }
            }
        }
        // Independent augmented (m+n)x(m+n) Hungarian reference for W1 and W2!
        if (mets[mi] != BM_TDA_DIST_BOTTLENECK) {
            int pord = mets[mi] == BM_TDA_DIST_WASSERSTEIN_2 ? 2 : 1;
            for (uint32_t a = 0u; a < B; a++) {
                for (uint32_t b = a + 1u; b < B; b++) {
                    double ref = ref_augmented_wass_d64(
                        dgms + a * M * 2u, bc[a], dgms + b * M * 2u, bc[b], pord);
                    CHECK(fabs((double)D[a * B + b] - ref) < 1e-5);
                }
            }
        }
    }

    // Analytical known optimal matching: shifted diagram + tiny noise bar near diagonal
    {
        float dg[2 * 3 * 2] = {
            0.0f, 2.0f,  1.0f, 3.0f,  0.5f, 0.52f, // bar 2 has diag dist 0.01
            0.1f, 2.1f,  1.05f, 2.95f, 4.0f, 4.06f // shift=0.1, diag dist 0.03
        };
        float dm[4];
        bm_tda_dist_params dp = {2u, 3u, BM_TDA_DIST_BOTTLENECK, 0u, 0u};
        CHECK(bm_cpu_tda_diagram_dist_f32(dg, NULL, dm, &dp, NULL) == BM_OK);
        CHECK(fabsf(dm[1] - 0.1f) < 1e-6f);
        dp.metric = BM_TDA_DIST_WASSERSTEIN_1;
        CHECK(bm_cpu_tda_diagram_dist_f32(dg, NULL, dm, &dp, NULL) == BM_OK);
        // Optimal W1 = 0.1 + 0.05 + 0.01 + 0.03 = 0.19
        CHECK(fabsf(dm[1] - 0.19f) < 1e-5f);
        dp.metric = BM_TDA_DIST_WASSERSTEIN_2;
        CHECK(bm_cpu_tda_diagram_dist_f32(dg, NULL, dm, &dp, NULL) == BM_OK);
        double exp_w2 = sqrt(0.1*0.1 + 0.05*0.05 + 0.01*0.01 + 0.03*0.03);
        CHECK(fabs((double)dm[1] - exp_w2) < 1e-5);
    }

    // Extreme scale 1e-18f and 1e18f
    {
        float dg_lo[4] = {0.0f, 2e-18f, 0.5e-18f, 2.5e-18f};
        float dg_hi[4] = {0.0f, 2e18f, 0.5e18f, 2.5e18f};
        float dm[4];
        bm_tda_dist_params dp = {2u, 1u, BM_TDA_DIST_WASSERSTEIN_2, 0u, 0u};
        CHECK(bm_cpu_tda_diagram_dist_f32(dg_lo, NULL, dm, &dp, NULL) == BM_OK);
        CHECK(fabsf(dm[1] - 0.5e-18f) < 1e-23f);
        CHECK(bm_cpu_tda_diagram_dist_f32(dg_hi, NULL, dm, &dp, NULL) == BM_OK);
        CHECK(fabsf(dm[1] - 0.5e18f) / 0.5e18f < 1e-5f);
    }
}

typedef struct cpu_tsan_arg { uint32_t tid; } cpu_tsan_arg;

static void *cpu_tsan_worker(void *varg)
{
    cpu_tsan_arg *a = (cpu_tsan_arg *)varg;
    uint64_t rng = 0x16510ull + a->tid * 997ull;
    float pts[4 * 24 * 4];
    for (int i = 0; i < 4 * 24 * 4; i++) pts[i] = (float)u01(&rng);
    float d[4 * 23]; uint32_t b0[4];
    bm_tda_h0_params hp = {4u, 24u, 4u, 0u, BM_TDA_H0_POINTS, 0u, 0.0f, 2u, 0u};
    CHECK(bm_cpu_tda_h0_persistence_f32(pts, NULL, NULL, d, b0, NULL, NULL, &hp, NULL) == BM_OK);

    uint32_t cnt[3], eb[300 * 2], tb[1500 * 3]; float ed[300];
    bm_tda_rips_params rp = {24u, 4u, 0.65f, 300u, 1500u, 2u, 0u};
    CHECK(bm_cpu_tda_rips_build_f32(pts, cnt, eb, ed, NULL, tb, NULL, NULL, NULL, &rp, NULL) == BM_OK);

    bm_tda_ph_params php = {24u, cnt[1], cnt[2], 0u, 0u, 0u, 0u, 2u, 0u};
    uint32_t bt[3], pc[3];
    CHECK(bm_cpu_tda_ph_reduce_u32(eb, tb, NULL, bt, pc, NULL, NULL, NULL, &php, NULL) == BM_OK);

    float fld[8 * 8 * 8];
    for (int i = 0; i < 512; i++) fld[i] = (float)u01(&rng);
    uint32_t cc[4], cpc[3]; float ch0[256 * 2];
    bm_tda_cubical_params cp = {8u, 8u, 8u, 256u, 0u, 0u, 0.0f, 2u, 0u};
    CHECK(bm_cpu_tda_cubical_ph_f32(fld, cc, cpc, ch0, NULL, NULL, &cp, NULL) == BM_OK);

    float dg[4 * 8 * 2];
    for (int i = 0; i < 32; i++) {
        float b = (float)u01(&rng);
        dg[i * 2] = b; dg[i * 2 + 1] = b + 0.1f + (float)u01(&rng);
    }
    float pi[4 * 8 * 8], dm[16];
    bm_tda_vec_params vp = bm_tda_vec_params_default(4u, 8u);
    vp.pi_h = 8u; vp.pi_w = 8u; vp.pl_layers = 0u; vp.grid_n = 0u; vp.threads = 2u;
    CHECK(bm_cpu_tda_vectorize_f32(dg, NULL, pi, NULL, NULL, &vp, NULL) == BM_OK);
    bm_tda_dist_params dp = {4u, 8u, BM_TDA_DIST_WASSERSTEIN_2, 2u, 0u};
    CHECK(bm_cpu_tda_diagram_dist_f32(dg, NULL, dm, &dp, NULL) == BM_OK);
    return NULL;
}

static void test_cpu_audit_hardening(void)
{
    // 1. H0 total_pers_out float32 overflow returns BM_ERR_RANGE when non-NULL,
    //    while finite deaths succeed when total_pers_out == NULL (POINTS & EDGES).
    {
        float pts[6 * 2] = {
             0.90e38f,  0.00f,
             0.45e38f,  0.78e38f,
            -0.45e38f,  0.78e38f,
            -0.90e38f,  0.00f,
            -0.45e38f, -0.78e38f,
             0.45e38f, -0.78e38f
        };
        float d[5], tot[1];
        uint32_t b0[1];
        bm_tda_h0_params hp = {1u, 6u, 2u, 0u, BM_TDA_H0_POINTS, 0u, 0.0f, 0u, 0u};
        CHECK(bm_cpu_tda_h0_persistence_f32(pts, NULL, NULL, d, b0, NULL, NULL, &hp, NULL) == BM_OK);
        CHECK(bm_cpu_tda_h0_persistence_f32(pts, NULL, NULL, d, b0, tot, NULL, &hp, NULL) == BM_ERR_RANGE);

        uint32_t euv[8] = {0, 1, 1, 2, 2, 3, 3, 4};
        float ew[4] = {1.0e38f, 1.0e38f, 1.0e38f, 1.0e38f};
        bm_tda_h0_params he = {1u, 5u, 0u, 4u, BM_TDA_H0_EDGES, 0u, 0.0f, 0u, 0u};
        CHECK(bm_cpu_tda_h0_persistence_f32(NULL, euv, ew, d, b0, NULL, NULL, &he, NULL) == BM_OK);
        CHECK(bm_cpu_tda_h0_persistence_f32(NULL, euv, ew, d, b0, tot, NULL, &he, NULL) == BM_ERR_RANGE);
    }

    // 2. Cubical extreme [-3e38f, +3e38f] finite field emits valid finite bar
    //    without float32 (d - b) overflow corrupting persistence thresholding.
    {
        float fld[9] = {
            -3.0e38f, 3.0e38f, -2.5e38f,
             3.0e38f, 3.0e38f,  3.0e38f,
             3.0e38f, 3.0e38f,  3.0e38f
        };
        uint32_t cc[4], pc[3];
        float h0[16];
        bm_tda_cubical_params cp = {3u, 3u, 1u, 8u, 0u, 0u, 1.0e38f, 0u, 0u};
        bm_tda_info inf;
        CHECK(bm_cpu_tda_cubical_ph_f32(fld, cc, pc, h0, NULL, NULL, &cp, &inf) == BM_OK);
        CHECK(pc[0] == 1u && h0[0] == -2.5e38f && h0[1] == 3.0e38f);
        CHECK(isfinite(inf.total_value) && isfinite(inf.output_rms));
    }

    // 3. Vectorize wide [-3e38f, +3e38f] birth/persistence/landscape grid box
    //    stays 100% finite (no b_max - b_min = +Inf -> NaN grid coordinates).
    {
        float dg[2] = {-1.0e38f, 1.0e38f};
        float pi[16], pl[8];
        uint32_t bt[4];
        bm_tda_vec_params vp = bm_tda_vec_params_default(1u, 1u);
        vp.pi_h = 4u; vp.pi_w = 4u;
        vp.pi_b_min = -3.0e38f; vp.pi_b_max = 3.0e38f;
        vp.pi_p_min = -3.0e38f; vp.pi_p_max = 3.0e38f;
        vp.pi_sigma = 1.0e38f;
        vp.pi_weight = BM_TDA_WEIGHT_RAMP; vp.pi_weight_scale = 1.0e38f;
        vp.pl_layers = 2u; vp.grid_n = 4u;
        vp.grid_min = -3.0e38f; vp.grid_max = 3.0e38f;
        CHECK(bm_cpu_tda_vectorize_f32(dg, NULL, pi, pl, bt, &vp, NULL) == BM_OK);
        for (int i = 0; i < 16; i++) CHECK(isfinite(pi[i]) && pi[i] >= 0.0f);
        for (int i = 0; i < 8; i++) CHECK(isfinite(pl[i]) && pl[i] >= 0.0f);
    }

    // 4. Diagram distance W1 sum overflow returns BM_ERR_RANGE (never silent +Inf).
    {
        float dg[2 * 4 * 2] = {
            0.0f, 3.0e38f,  0.0f, 3.0e38f,  0.0f, 3.0e38f,  0.0f, 3.0e38f,
            0.0f, 0.0f,     0.0f, 0.0f,     0.0f, 0.0f,     0.0f, 0.0f
        };
        uint32_t bc[2] = {4u, 0u};
        float dm[4];
        bm_tda_dist_params dp = {2u, 4u, BM_TDA_DIST_WASSERSTEIN_1, 0u, 0u};
        CHECK(bm_cpu_tda_diagram_dist_f32(dg, bc, dm, &dp, NULL) == BM_ERR_RANGE);
        dp.metric = BM_TDA_DIST_BOTTLENECK;
        CHECK(bm_cpu_tda_diagram_dist_f32(dg, bc, dm, &dp, NULL) == BM_OK);
        CHECK(isfinite(dm[1]) && fabsf(dm[1] - 1.5e38f) / 1.5e38f < 1e-6f);
    }
}

static void test_cpu_concurrency_tls(void)
{
    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].tid = (uint32_t)i;
        CHECK(pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
}

// ---------------------------------------------------------------------------
// HW Tests (Metal GPU, AUTO, HETERO, Private Matrix, Single-CB Canaries, TSan)
// ---------------------------------------------------------------------------

static id<MTLBuffer> alloc_sh(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                            options:MTLResourceStorageModeShared];
}

static id<MTLBuffer> alloc_priv(id<MTLDevice> dev, size_t bytes)
{
    return [dev newBufferWithLength:(bytes > 64u ? bytes : 64u)
                            options:MTLResourceStorageModePrivate];
}

static inline bm_tda_buf mbuf(id<MTLBuffer> b, size_t off)
{
    return (bm_tda_buf){(__bridge void *)b, off};
}

static id<MTLBuffer> alloc_canary(id<MTLDevice> dev, size_t off, size_t payload,
                                  size_t tail)
{
    id<MTLBuffer> b = alloc_sh(dev, off + payload + tail);
    memset(b.contents, 0xA5, b.length);
    return b;
}

static void check_canary(id<MTLBuffer> b, size_t off, size_t payload, size_t tail)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) CHECK(p[i] == 0xA5u);
    for (size_t i = off + payload; i < off + payload + tail; i++) CHECK(p[i] == 0xA5u);
}

static void test_hw_parity_all_ops(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_tda *c_gpu = NULL, *c_cpu = NULL, *c_het = NULL, *c_auto = NULL;
    char cerr[4096] = "";
    bm_status cst = bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_GPU, &c_gpu, cerr, sizeof cerr);
    if (cst != BM_OK) fprintf(stderr, "tda_create GPU err (%s): %s\n", bm_status_str(cst), cerr);
    CHECK(cst == BM_OK);
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_CPU, &c_cpu, cerr, sizeof cerr) == BM_OK);
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_HETERO, &c_het, cerr, sizeof cerr) == BM_OK);
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_AUTO, &c_auto, cerr, sizeof cerr) == BM_OK);
    if (!c_gpu || !c_cpu || !c_het || !c_auto) return;

    uint64_t rng = 0x16520ull;

    // 1. H0 Persistence: sg32 (N=128), tg256 (N=600), and EDGES mode across GPU/CPU/HETERO/AUTO
    {
        const uint32_t B = 64u, N = 128u, D = 8u;
        id<MTLBuffer> b_pts = alloc_sh(dev, B * N * D * 4u);
        id<MTLBuffer> b_dc = alloc_sh(dev, B * (N - 1u) * 4u);
        id<MTLBuffer> b_dg = alloc_sh(dev, B * (N - 1u) * 4u);
        id<MTLBuffer> b_dh = alloc_sh(dev, B * (N - 1u) * 4u);
        id<MTLBuffer> b_b0c = alloc_sh(dev, B * 4u);
        id<MTLBuffer> b_b0g = alloc_sh(dev, B * 4u);
        id<MTLBuffer> b_b0h = alloc_sh(dev, B * 4u);
        id<MTLBuffer> b_ec = alloc_sh(dev, B * (N - 1u) * 8u);
        id<MTLBuffer> b_eg = alloc_sh(dev, B * (N - 1u) * 8u);
        float *pts = (float *)b_pts.contents;
        for (uint32_t i = 0u; i < B * N * D; i++) pts[i] = (float)(2.0 * u01(&rng) - 1.0);
        bm_tda_h0_params hp = {B, N, D, 0u, BM_TDA_H0_POINTS, 1u, 1.4f, 0u, 0u};
        bm_tda_info ic, ig, ih;
        CHECK(bm_gpu_tda_h0_persistence_f32(c_cpu, mbuf(b_pts,0), mbuf(nil,0), mbuf(nil,0), mbuf(b_dc,0), mbuf(b_b0c,0), mbuf(nil,0), mbuf(b_ec,0), &hp, &ic) == BM_OK);
        CHECK(bm_gpu_tda_h0_persistence_f32(c_gpu, mbuf(b_pts,0), mbuf(nil,0), mbuf(nil,0), mbuf(b_dg,0), mbuf(b_b0g,0), mbuf(nil,0), mbuf(b_eg,0), &hp, &ig) == BM_OK);
        CHECK(bm_gpu_tda_h0_persistence_f32(c_het, mbuf(b_pts,0), mbuf(nil,0), mbuf(nil,0), mbuf(b_dh,0), mbuf(b_b0h,0), mbuf(nil,0), mbuf(nil,0), &hp, &ih) == BM_OK);
        CHECK(memcmp(b_b0c.contents, b_b0g.contents, B * 4u) == 0);
        CHECK(memcmp(b_b0c.contents, b_b0h.contents, B * 4u) == 0);
        CHECK(rel_l2_f32((const float *)b_dg.contents, (const float *)b_dc.contents, B * (N - 1u)) < 1e-6);
        CHECK(rel_l2_f32((const float *)b_dh.contents, (const float *)b_dc.contents, B * (N - 1u)) < 1e-6);
        CHECK(ic.counts[0] == ig.counts[0] && ic.counts[1] == ig.counts[1] && ig.counts[0] == ih.counts[0]);

        // N > 512 path (tda_h0_prim_tg256)
        const uint32_t B2 = 2u, N2 = 540u, D2 = 4u;
        id<MTLBuffer> b_p2 = alloc_sh(dev, B2 * N2 * D2 * 4u);
        id<MTLBuffer> b_d2c = alloc_sh(dev, B2 * (N2 - 1u) * 4u);
        id<MTLBuffer> b_d2g = alloc_sh(dev, B2 * (N2 - 1u) * 4u);
        id<MTLBuffer> b_b2c = alloc_sh(dev, B2 * 4u);
        id<MTLBuffer> b_b2g = alloc_sh(dev, B2 * 4u);
        for (uint32_t i = 0u; i < B2 * N2 * D2; i++) ((float *)b_p2.contents)[i] = (float)u01(&rng);
        bm_tda_h0_params hp2 = {B2, N2, D2, 0u, BM_TDA_H0_POINTS, 0u, 0.0f, 0u, 0u};
        CHECK(bm_gpu_tda_h0_persistence_f32(c_cpu, mbuf(b_p2,0), mbuf(nil,0), mbuf(nil,0), mbuf(b_d2c,0), mbuf(b_b2c,0), mbuf(nil,0), mbuf(nil,0), &hp2, NULL) == BM_OK);
        CHECK(bm_gpu_tda_h0_persistence_f32(c_gpu, mbuf(b_p2,0), mbuf(nil,0), mbuf(nil,0), mbuf(b_d2g,0), mbuf(b_b2g,0), mbuf(nil,0), mbuf(nil,0), &hp2, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)b_d2g.contents, (const float *)b_d2c.contents, B2 * (N2 - 1u)) < 1e-6);

        // EDGES mode (Boruvka GPU vs Kruskal CPU)
        const uint32_t Be = 4u, Ne = 32u, Me = 120u;
        id<MTLBuffer> b_uv = alloc_sh(dev, Be * Me * 8u);
        id<MTLBuffer> b_ew = alloc_sh(dev, Be * Me * 4u);
        id<MTLBuffer> b_dec = alloc_sh(dev, Be * (Ne - 1u) * 4u);
        id<MTLBuffer> b_deg = alloc_sh(dev, Be * (Ne - 1u) * 4u);
        id<MTLBuffer> b_bec = alloc_sh(dev, Be * 4u);
        id<MTLBuffer> b_beg = alloc_sh(dev, Be * 4u);
        id<MTLBuffer> b_eec = alloc_sh(dev, Be * (Ne - 1u) * 8u);
        id<MTLBuffer> b_eeg = alloc_sh(dev, Be * (Ne - 1u) * 8u);
        uint32_t *uv = (uint32_t *)b_uv.contents; float *ew = (float *)b_ew.contents;
        for (uint32_t i = 0u; i < Be * Me; i++) {
            uv[i * 2u] = (uint32_t)(sm64(&rng) % Ne);
            uv[i * 2u + 1u] = (uint32_t)(sm64(&rng) % Ne);
            ew[i] = (float)((sm64(&rng) % 20u) * 0.25); // deliberate equal weights for tie-break test!
        }
        bm_tda_h0_params hpe = {Be, Ne, 0u, Me, BM_TDA_H0_EDGES, 0u, 0.0f, 0u, 0u};
        CHECK(bm_gpu_tda_h0_persistence_f32(c_cpu, mbuf(nil,0), mbuf(b_uv,0), mbuf(b_ew,0), mbuf(b_dec,0), mbuf(b_bec,0), mbuf(nil,0), mbuf(b_eec,0), &hpe, NULL) == BM_OK);
        CHECK(bm_gpu_tda_h0_persistence_f32(c_gpu, mbuf(nil,0), mbuf(b_uv,0), mbuf(b_ew,0), mbuf(b_deg,0), mbuf(b_beg,0), mbuf(nil,0), mbuf(b_eeg,0), &hpe, NULL) == BM_OK);
        CHECK(memcmp(b_bec.contents, b_beg.contents, Be * 4u) == 0);
        CHECK(memcmp(b_dec.contents, b_deg.contents, Be * (Ne - 1u) * 4u) == 0);
        CHECK(memcmp(b_eec.contents, b_eeg.contents, Be * (Ne - 1u) * 8u) == 0);
    }

    // 2. Rips Build + 3. PH Reduce Parity (CPU == GPU == AUTO)
    {
        const uint32_t N = 64u, D = 4u, ME = 2048u, MT = 16384u;
        id<MTLBuffer> b_pts = alloc_sh(dev, N * D * 4u);
        for (uint32_t i = 0u; i < N * D; i++) ((float *)b_pts.contents)[i] = (float)u01(&rng);
        id<MTLBuffer> b_cc = alloc_sh(dev, 12u), b_cg = alloc_sh(dev, 12u);
        id<MTLBuffer> b_ebc = alloc_sh(dev, ME * 8u), b_ebg = alloc_sh(dev, ME * 8u);
        id<MTLBuffer> b_edc = alloc_sh(dev, ME * 4u), b_edg = alloc_sh(dev, ME * 4u);
        id<MTLBuffer> b_emc = alloc_sh(dev, ME * 8u), b_emg = alloc_sh(dev, ME * 8u);
        id<MTLBuffer> b_tbc = alloc_sh(dev, MT * 12u), b_tbg = alloc_sh(dev, MT * 12u);
        id<MTLBuffer> b_tdc = alloc_sh(dev, MT * 4u), b_tdg = alloc_sh(dev, MT * 4u);
        bm_tda_rips_params rp = {N, D, 0.58f, ME, MT, 0u, 0u};
        CHECK(bm_gpu_tda_rips_build_f32(c_cpu, mbuf(b_pts,0), mbuf(b_cc,0), mbuf(b_ebc,0), mbuf(b_edc,0), mbuf(b_emc,0), mbuf(b_tbc,0), mbuf(b_tdc,0), mbuf(nil,0), mbuf(nil,0), &rp, NULL) == BM_OK);
        CHECK(bm_gpu_tda_rips_build_f32(c_gpu, mbuf(b_pts,0), mbuf(b_cg,0), mbuf(b_ebg,0), mbuf(b_edg,0), mbuf(b_emg,0), mbuf(b_tbg,0), mbuf(b_tdg,0), mbuf(nil,0), mbuf(nil,0), &rp, NULL) == BM_OK);
        uint32_t *cc = (uint32_t *)b_cc.contents, *cg = (uint32_t *)b_cg.contents;
        CHECK(cc[0] == cg[0] && cc[1] == cg[1] && cc[2] == cg[2] && cc[1] > 50u && cc[2] > 50u);
        CHECK(memcmp(b_ebc.contents, b_ebg.contents, cc[1] * 8u) == 0);
        CHECK(memcmp(b_emc.contents, b_emg.contents, cc[1] * 8u) == 0);
        CHECK(memcmp(b_tbc.contents, b_tbg.contents, cc[2] * 12u) == 0);
        CHECK(rel_l2_f32((const float *)b_edg.contents, (const float *)b_edc.contents, cc[1]) < 1e-6);
        CHECK(rel_l2_f32((const float *)b_tdg.contents, (const float *)b_tdc.contents, cc[2]) < 1e-6);

        // Run PH Reduce on this exact Rips complex on CPU & GPU -> bit-exact parity!
        bm_tda_ph_params php = {N, cc[1], cc[2], 0u, cc[1], cc[2], 0u, 0u, 0u};
        id<MTLBuffer> b_bc = alloc_sh(dev, 12u), b_bg = alloc_sh(dev, 12u);
        id<MTLBuffer> b_pcc = alloc_sh(dev, 12u), b_pcg = alloc_sh(dev, 12u);
        id<MTLBuffer> b_h0c = alloc_sh(dev, cc[1] * 8u), b_h0g = alloc_sh(dev, cc[1] * 8u);
        id<MTLBuffer> b_h1c = alloc_sh(dev, cc[2] * 8u), b_h1g = alloc_sh(dev, cc[2] * 8u);
        CHECK(bm_gpu_tda_ph_reduce_u32(c_cpu, mbuf(b_ebg,0), mbuf(b_tbg,0), mbuf(nil,0), mbuf(b_bc,0), mbuf(b_pcc,0), mbuf(b_h0c,0), mbuf(b_h1c,0), mbuf(nil,0), &php, NULL) == BM_OK);
        CHECK(bm_gpu_tda_ph_reduce_u32(c_gpu, mbuf(b_ebg,0), mbuf(b_tbg,0), mbuf(nil,0), mbuf(b_bg,0), mbuf(b_pcg,0), mbuf(b_h0g,0), mbuf(b_h1g,0), mbuf(nil,0), &php, NULL) == BM_OK);
        CHECK(memcmp(b_bc.contents, b_bg.contents, 12u) == 0);
        CHECK(memcmp(b_pcc.contents, b_pcg.contents, 12u) == 0);
        uint32_t *pcv = (uint32_t *)b_pcc.contents;
        CHECK(memcmp(b_h0c.contents, b_h0g.contents, pcv[0] * 8u) == 0);
        CHECK(memcmp(b_h1c.contents, b_h1g.contents, pcv[1] * 8u) == 0);

        // GPU d^2 (H2) parity on solid tetrahedron (V=4, E=6, F=4, T=1)
        const uint32_t teb[12] = {0,1, 0,2, 1,2, 0,3, 1,3, 2,3};
        const uint32_t ttb[12] = {0,1,2, 0,3,4, 1,3,5, 2,4,5};
        const uint32_t tqb[4] = {0,1,2,3};
        id<MTLBuffer> b_teb = alloc_sh(dev, sizeof teb), b_ttb = alloc_sh(dev, sizeof ttb);
        id<MTLBuffer> b_tqb = alloc_sh(dev, sizeof tqb), b_h2g = alloc_sh(dev, 8u);
        memcpy(b_teb.contents, teb, sizeof teb);
        memcpy(b_ttb.contents, ttb, sizeof ttb);
        memcpy(b_tqb.contents, tqb, sizeof tqb);
        bm_tda_ph_params php3 = {4u, 6u, 4u, 1u, 6u, 4u, 1u, 0u, 0u};
        bm_tda_info ig3;
        CHECK(bm_gpu_tda_ph_reduce_u32(c_gpu, mbuf(b_teb,0), mbuf(b_ttb,0), mbuf(b_tqb,0), mbuf(b_bg,0), mbuf(b_pcg,0), mbuf(b_h0g,0), mbuf(b_h1g,0), mbuf(b_h2g,0), &php3, &ig3) == BM_OK);
        uint32_t *bg3 = (uint32_t *)b_bg.contents, *pc3 = (uint32_t *)b_pcg.contents;
        uint32_t *h2g = (uint32_t *)b_h2g.contents;
        CHECK(bg3[0] == 1u && bg3[1] == 0u && bg3[2] == 0u && ig3.counts[3] == 0u);
        CHECK(pc3[0] == 3u && pc3[1] == 3u && pc3[2] == 1u && h2g[0] == 3u && h2g[1] == 0u);
    }

    // 4. Cubical Discrete Morse Persistence Parity (2D H0+H1 and 3D H0+H1+H2)
    {
        // 2D 32x32
        const uint32_t nx = 32u, ny = 32u;
        id<MTLBuffer> b_f = alloc_sh(dev, nx * ny * 4u);
        float *fp = (float *)b_f.contents;
        for (uint32_t y = 0u; y < ny; y++)
            for (uint32_t x = 0u; x < nx; x++)
                fp[y * nx + x] = (float)(sin(0.35 * x) * cos(0.35 * y) + 0.05 * u01(&rng));
        id<MTLBuffer> b_cc_c = alloc_sh(dev, 16u), b_cc_g = alloc_sh(dev, 16u);
        id<MTLBuffer> b_pc_c = alloc_sh(dev, 12u), b_pc_g = alloc_sh(dev, 12u);
        id<MTLBuffer> b_h0c = alloc_sh(dev, 512u * 8u), b_h0g = alloc_sh(dev, 512u * 8u);
        id<MTLBuffer> b_h1c = alloc_sh(dev, 512u * 8u), b_h1g = alloc_sh(dev, 512u * 8u);
        bm_tda_cubical_params cp = {nx, ny, 1u, 512u, 512u, 0u, 0.0f, 0u, 0u};
        CHECK(bm_gpu_tda_cubical_ph_f32(c_cpu, mbuf(b_f,0), mbuf(b_cc_c,0), mbuf(b_pc_c,0), mbuf(b_h0c,0), mbuf(b_h1c,0), mbuf(nil,0), &cp, NULL) == BM_OK);
        CHECK(bm_gpu_tda_cubical_ph_f32(c_gpu, mbuf(b_f,0), mbuf(b_cc_g,0), mbuf(b_pc_g,0), mbuf(b_h0g,0), mbuf(b_h1g,0), mbuf(nil,0), &cp, NULL) == BM_OK);
        CHECK(memcmp(b_cc_c.contents, b_cc_g.contents, 16u) == 0);
        CHECK(memcmp(b_pc_c.contents, b_pc_g.contents, 12u) == 0);
        uint32_t *pcv = (uint32_t *)b_pc_c.contents;
        CHECK(memcmp(b_h0c.contents, b_h0g.contents, pcv[0] * 8u) == 0);
        CHECK(memcmp(b_h1c.contents, b_h1g.contents, pcv[1] * 8u) == 0);

        // 3D 12x12x12 with H0 + H1 + H2!
        const uint32_t g3 = 12u;
        id<MTLBuffer> b_f3 = alloc_sh(dev, g3 * g3 * g3 * 4u);
        float *f3 = (float *)b_f3.contents;
        for (uint32_t z = 0u; z < g3; z++)
            for (uint32_t y = 0u; y < g3; y++)
                for (uint32_t x = 0u; x < g3; x++) {
                    double dx = x - 5.5, dy = y - 5.5, dz = z - 5.5;
                    double r = sqrt(dx*dx + dy*dy + dz*dz);
                    f3[(z*g3+y)*g3+x] = (float)((r - 3.2)*(r - 3.2) + 0.3 * sin(0.8*x)*cos(0.8*y));
                }
        id<MTLBuffer> b_h2c = alloc_sh(dev, 512u * 8u), b_h2g = alloc_sh(dev, 512u * 8u);
        bm_tda_cubical_params cp3 = {g3, g3, g3, 512u, 512u, 512u, 0.0f, 0u, 0u};
        CHECK(bm_gpu_tda_cubical_ph_f32(c_cpu, mbuf(b_f3,0), mbuf(b_cc_c,0), mbuf(b_pc_c,0), mbuf(b_h0c,0), mbuf(b_h1c,0), mbuf(b_h2c,0), &cp3, NULL) == BM_OK);
        CHECK(bm_gpu_tda_cubical_ph_f32(c_gpu, mbuf(b_f3,0), mbuf(b_cc_g,0), mbuf(b_pc_g,0), mbuf(b_h0g,0), mbuf(b_h1g,0), mbuf(b_h2g,0), &cp3, NULL) == BM_OK);
        CHECK(memcmp(b_cc_c.contents, b_cc_g.contents, 16u) == 0);
        CHECK(memcmp(b_pc_c.contents, b_pc_g.contents, 12u) == 0);
        pcv = (uint32_t *)b_pc_c.contents;
        CHECK(memcmp(b_h0c.contents, b_h0g.contents, pcv[0] * 8u) == 0);
        CHECK(memcmp(b_h1c.contents, b_h1g.contents, pcv[1] * 8u) == 0);
        CHECK(memcmp(b_h2c.contents, b_h2g.contents, pcv[2] * 8u) == 0);
    }

    // 5. Vectorize (PI + PL + Betti) Parity across CPU / GPU / HETERO / AUTO
    {
        const uint32_t B = 64u, M = 64u, H = 37u, W = 41u, K = 5u, G = 64u;
        id<MTLBuffer> b_dg = alloc_sh(dev, B * M * 8u);
        id<MTLBuffer> b_bc = alloc_sh(dev, B * 4u);
        float *dg = (float *)b_dg.contents; uint32_t *bc = (uint32_t *)b_bc.contents;
        for (uint32_t b = 0u; b < B; b++) {
            bc[b] = 10u + (b * 7u) % (M - 9u);
            for (uint32_t i = 0u; i < M; i++) {
                float bi = (float)(0.8 * u01(&rng));
                dg[(b * M + i) * 2u] = bi;
                dg[(b * M + i) * 2u + 1u] = bi + (float)(0.05 + 0.8 * u01(&rng));
            }
        }
        id<MTLBuffer> pi_c = alloc_sh(dev, B*H*W*4u), pi_g = alloc_sh(dev, B*H*W*4u), pi_h = alloc_sh(dev, B*H*W*4u);
        id<MTLBuffer> pl_c = alloc_sh(dev, B*K*G*4u), pl_g = alloc_sh(dev, B*K*G*4u), pl_h = alloc_sh(dev, B*K*G*4u);
        id<MTLBuffer> bt_c = alloc_sh(dev, B*G*4u), bt_g = alloc_sh(dev, B*G*4u), bt_h = alloc_sh(dev, B*G*4u);
        bm_tda_vec_params vp = bm_tda_vec_params_default(B, M);
        vp.pi_h = H; vp.pi_w = W; vp.pl_layers = K; vp.grid_n = G; vp.grid_max = 1.7f;
        CHECK(bm_gpu_tda_vectorize_f32(c_cpu, mbuf(b_dg,0), mbuf(b_bc,0), mbuf(pi_c,0), mbuf(pl_c,0), mbuf(bt_c,0), &vp, NULL) == BM_OK);
        CHECK(bm_gpu_tda_vectorize_f32(c_gpu, mbuf(b_dg,0), mbuf(b_bc,0), mbuf(pi_g,0), mbuf(pl_g,0), mbuf(bt_g,0), &vp, NULL) == BM_OK);
        CHECK(bm_gpu_tda_vectorize_f32(c_het, mbuf(b_dg,0), mbuf(b_bc,0), mbuf(pi_h,0), mbuf(pl_h,0), mbuf(bt_h,0), &vp, NULL) == BM_OK);
        CHECK(rel_l2_f32((const float *)pi_g.contents, (const float *)pi_c.contents, B*H*W) < 1e-5);
        CHECK(rel_l2_f32((const float *)pi_h.contents, (const float *)pi_c.contents, B*H*W) < 1e-5);
        CHECK(rel_l2_f32((const float *)pl_g.contents, (const float *)pl_c.contents, B*K*G) < 1e-6);
        CHECK(rel_l2_f32((const float *)pl_h.contents, (const float *)pl_c.contents, B*K*G) < 1e-6);
        CHECK(memcmp(bt_c.contents, bt_g.contents, B*G*4u) == 0);
        CHECK(memcmp(bt_c.contents, bt_h.contents, B*G*4u) == 0);
    }

    // 6. Diagram Distance Parity (Bottleneck, W1, W2) for M<=64 AND M=80 tiers
    {
        const uint32_t ms[2] = {24u, 80u};
        for (int ti = 0; ti < 2; ti++) {
            const uint32_t B = (ti == 0) ? 18u : 6u, M = ms[ti];
            id<MTLBuffer> b_dg = alloc_sh(dev, B * M * 8u);
            float *dg = (float *)b_dg.contents;
            for (uint32_t i = 0u; i < B * M; i++) {
                float bi = (float)(2.0 * u01(&rng));
                dg[i * 2u] = bi;
                dg[i * 2u + 1u] = bi + (float)(0.05 + 1.0 * u01(&rng));
            }
            id<MTLBuffer> dc = alloc_sh(dev, B*B*4u), dg_b = alloc_sh(dev, B*B*4u), dh = alloc_sh(dev, B*B*4u);
            const bm_tda_dist_metric mets[3] = {BM_TDA_DIST_BOTTLENECK,
                                                BM_TDA_DIST_WASSERSTEIN_1,
                                                BM_TDA_DIST_WASSERSTEIN_2};
            for (int mi = 0; mi < 3; mi++) {
                bm_tda_dist_params dp = {B, M, mets[mi], 0u, 0u};
                CHECK(bm_gpu_tda_diagram_dist_f32(c_cpu, mbuf(b_dg,0), mbuf(nil,0), mbuf(dc,0), &dp, NULL) == BM_OK);
                CHECK(bm_gpu_tda_diagram_dist_f32(c_gpu, mbuf(b_dg,0), mbuf(nil,0), mbuf(dg_b,0), &dp, NULL) == BM_OK);
                CHECK(bm_gpu_tda_diagram_dist_f32(c_het, mbuf(b_dg,0), mbuf(nil,0), mbuf(dh,0), &dp, NULL) == BM_OK);
                const float *fc = (const float *)dc.contents;
                const float *fg = (const float *)dg_b.contents;
                const float *fh = (const float *)dh.contents;
                for (uint32_t i = 0u; i < B * B; i++) {
                    CHECK(fabsf(fg[i] - fc[i]) < 1e-4f);
                    CHECK(fabsf(fh[i] - fc[i]) < 1e-4f);
                }
            }
        }
    }

    bm_gpu_tda_free(c_gpu); bm_gpu_tda_free(c_cpu);
    bm_gpu_tda_free(c_het); bm_gpu_tda_free(c_auto);
}

static void test_hw_private_matrix_and_info_counts(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_tda *c_gpu = NULL, *c_cpu = NULL, *c_het = NULL, *c_auto = NULL;
    char cerr[4096] = "";
    bm_status cst = bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_GPU, &c_gpu, cerr, sizeof cerr);
    if (cst != BM_OK) fprintf(stderr, "tda_create GPU err (%s): %s\n", bm_status_str(cst), cerr);
    CHECK(cst == BM_OK);
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_CPU, &c_cpu, cerr, sizeof cerr) == BM_OK);
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_HETERO, &c_het, cerr, sizeof cerr) == BM_OK);
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_AUTO, &c_auto, cerr, sizeof cerr) == BM_OK);
    if (!c_gpu || !c_cpu || !c_het || !c_auto) return;

    // Upload a tiny 6-point cloud into Private buffer via blit to test exact counts in info!
    float pts_h[6 * 2] = {0,0, 1,0, 0.5f,0.8f, 5,0, 6,0, 5.5f,0.8f};
    id<MTLBuffer> sh_pts = alloc_sh(dev, sizeof pts_h);
    memcpy(sh_pts.contents, pts_h, sizeof pts_h);
    id<MTLBuffer> pr_pts = alloc_priv(dev, sizeof pts_h);
    id<MTLBuffer> pr_d = alloc_priv(dev, 5u * 4u);
    id<MTLBuffer> pr_b0 = alloc_priv(dev, 4u);
    id<MTLBuffer> pr_cnt = alloc_priv(dev, 12u);
    id<MTLBuffer> pr_eb = alloc_priv(dev, 32u * 8u);
    id<MTLBuffer> pr_ed = alloc_priv(dev, 32u * 4u);
    id<MTLBuffer> pr_tb = alloc_priv(dev, 32u * 12u);
    id<MTLBuffer> pr_bt = alloc_priv(dev, 12u);
    id<MTLBuffer> pr_pc = alloc_priv(dev, 12u);
    id<MTLBuffer> sh_d = alloc_sh(dev, 5u * 4u);
    id<MTLBuffer> sh_b0 = alloc_sh(dev, 4u);

    id<MTLCommandBuffer> bcb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [bcb blitCommandEncoder];
    [bl copyFromBuffer:sh_pts sourceOffset:0 toBuffer:pr_pts destinationOffset:0 size:sizeof pts_h];
    [bl endEncoding];
    [bcb commit];
    [bcb waitUntilCompleted];

    // 1. H0: CPU & HETERO reject private on input OR output; GPU & AUTO succeed (even B=1!) with exact info counts!
    bm_tda_h0_params hp = {1u, 6u, 2u, 0u, BM_TDA_H0_POINTS, 1u, 1.5f, 0u, 0u};
    CHECK(bm_gpu_tda_h0_persistence_f32(c_cpu, mbuf(pr_pts,0), mbuf(nil,0), mbuf(nil,0), mbuf(sh_d,0), mbuf(sh_b0,0), mbuf(nil,0), mbuf(nil,0), &hp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_tda_h0_persistence_f32(c_het, mbuf(sh_pts,0), mbuf(nil,0), mbuf(nil,0), mbuf(sh_d,0), mbuf(pr_b0,0), mbuf(nil,0), mbuf(nil,0), &hp, NULL) == BM_ERR_ARG);
    bm_tda_info ig, ia;
    CHECK(bm_gpu_tda_h0_persistence_f32(c_gpu, mbuf(pr_pts,0), mbuf(nil,0), mbuf(nil,0), mbuf(pr_d,0), mbuf(pr_b0,0), mbuf(nil,0), mbuf(nil,0), &hp, &ig) == BM_OK);
    CHECK(bm_gpu_tda_h0_persistence_f32(c_auto, mbuf(pr_pts,0), mbuf(nil,0), mbuf(nil,0), mbuf(pr_d,0), mbuf(pr_b0,0), mbuf(nil,0), mbuf(nil,0), &hp, &ia) == BM_OK);
    // 2 separated triangles => exact beta0 = 2, finite bars = 4!
    CHECK(ig.counts[0] == 4u && ig.counts[1] == 2u && ia.counts[0] == 4u && ia.counts[1] == 2u);

    // 2. Rips + PH with 100% Private count buffers -> exact {V=6, E=6, F=2} and {beta0=2, beta1=0, beta2=0}!
    bm_tda_rips_params rp = {6u, 2u, 1.5f, 32u, 32u, 0u, 0u};
    CHECK(bm_gpu_tda_rips_build_f32(c_cpu, mbuf(pr_pts,0), mbuf(pr_cnt,0), mbuf(pr_eb,0), mbuf(pr_ed,0), mbuf(nil,0), mbuf(pr_tb,0), mbuf(nil,0), mbuf(nil,0), mbuf(nil,0), &rp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_tda_rips_build_f32(c_auto, mbuf(pr_pts,0), mbuf(pr_cnt,0), mbuf(pr_eb,0), mbuf(pr_ed,0), mbuf(nil,0), mbuf(pr_tb,0), mbuf(nil,0), mbuf(nil,0), mbuf(nil,0), &rp, &ia) == BM_OK);
    CHECK(ia.counts[0] == 6u && ia.counts[1] == 6u && ia.counts[2] == 2u);

    bm_tda_ph_params php = {6u, 6u, 2u, 0u, 0u, 0u, 0u, 0u, 0u};
    CHECK(bm_gpu_tda_ph_reduce_u32(c_het, mbuf(pr_eb,0), mbuf(pr_tb,0), mbuf(nil,0), mbuf(pr_bt,0), mbuf(pr_pc,0), mbuf(nil,0), mbuf(nil,0), mbuf(nil,0), &php, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_tda_ph_reduce_u32(c_auto, mbuf(pr_eb,0), mbuf(pr_tb,0), mbuf(nil,0), mbuf(pr_bt,0), mbuf(pr_pc,0), mbuf(nil,0), mbuf(nil,0), mbuf(nil,0), &php, &ia) == BM_OK);
    CHECK(ia.counts[0] == 2u && ia.counts[1] == 0u && ia.counts[2] == 0u);
    CHECK(ia.pair_counts[0] == 4u && ia.pair_counts[1] == 2u);

    // 3. Cubical with 100% Private buffers -> exact c0..c3 mirrored in info!
    float fld16[16];
    for (int i = 0; i < 16; i++) fld16[i] = (float)((i % 4 - 1.5)*(i % 4 - 1.5) + (i / 4 - 1.5)*(i / 4 - 1.5));
    id<MTLBuffer> sh_f = alloc_sh(dev, sizeof fld16), pr_f = alloc_priv(dev, sizeof fld16);
    id<MTLBuffer> pr_cc = alloc_priv(dev, 16u);
    memcpy(sh_f.contents, fld16, sizeof fld16);
    bcb = [q commandBuffer]; bl = [bcb blitCommandEncoder];
    [bl copyFromBuffer:sh_f sourceOffset:0 toBuffer:pr_f destinationOffset:0 size:sizeof fld16];
    [bl endEncoding]; [bcb commit]; [bcb waitUntilCompleted];
    bm_tda_cubical_params cp = {4u, 4u, 1u, 0u, 0u, 0u, 0.0f, 0u, 0u};
    CHECK(bm_gpu_tda_cubical_ph_f32(c_cpu, mbuf(pr_f,0), mbuf(pr_cc,0), mbuf(pr_pc,0), mbuf(nil,0), mbuf(nil,0), mbuf(nil,0), &cp, NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_tda_cubical_ph_f32(c_auto, mbuf(pr_f,0), mbuf(pr_cc,0), mbuf(pr_pc,0), mbuf(nil,0), mbuf(nil,0), mbuf(nil,0), &cp, &ia) == BM_OK);
    CHECK(ia.counts[0] == 1u && ia.counts[1] == 0u && ia.counts[2] == 0u); // single global minimum!

    // 4. Vectorize & Diagram Dist private checks
    id<MTLBuffer> pr_dg = alloc_priv(dev, 16u), pr_pi = alloc_priv(dev, 64u), pr_dm = alloc_priv(dev, 16u);
    bm_tda_vec_params vp = bm_tda_vec_params_default(1u, 2u);
    vp.pi_h = 4u; vp.pi_w = 4u; vp.pl_layers = 0u; vp.grid_n = 0u;
    CHECK(bm_gpu_tda_vectorize_f32(c_het, mbuf(pr_dg,0), mbuf(nil,0), mbuf(pr_pi,0), mbuf(nil,0), mbuf(nil,0), &vp, NULL) == BM_ERR_ARG);
    bm_tda_dist_params dp = {2u, 1u, BM_TDA_DIST_BOTTLENECK, 0u, 0u};
    CHECK(bm_gpu_tda_diagram_dist_f32(c_het, mbuf(pr_dg,0), mbuf(nil,0), mbuf(pr_dm,0), &dp, NULL) == BM_ERR_ARG);

    bm_gpu_tda_free(c_gpu); bm_gpu_tda_free(c_cpu);
    bm_gpu_tda_free(c_het); bm_gpu_tda_free(c_auto);
}

static void test_hw_single_cb_encode_canaries(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_tda *ctx = NULL;
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_GPU, &ctx, NULL, 0u) == BM_OK);

    const size_t off4 = 4u, tail = 16u;
    // Allocate off4=4u canary buffers for ALL 6 _encode ops chained into ONE SINGLE CB!
    // Op 1: H0 (B=2, N=6, D=2)
    float h0_pts[24] = {0,0, 1,0, 2,0, 0,2, 1,2, 2,2,  0,0, 3,0, 0,4, 3,4, 1.5f,2, 6,0};
    id<MTLBuffer> b1_in = alloc_canary(dev, off4, sizeof h0_pts, tail);
    memcpy((uint8_t *)b1_in.contents + off4, h0_pts, sizeof h0_pts);
    id<MTLBuffer> b1_d = alloc_canary(dev, off4, 2u * 5u * 4u, tail);
    id<MTLBuffer> b1_b0 = alloc_canary(dev, off4, 2u * 4u, tail);
    id<MTLBuffer> b1_s = alloc_canary(dev, off4, BM_TDA_SUMMARY_WORDS * 4u, tail);
    bm_tda_h0_params hp = {2u, 6u, 2u, 0u, BM_TDA_H0_POINTS, 0u, 0.0f, 0u, 0u};

    // Op 2: Rips (N=6, D=2, 2 triangles) -> feeds directly into Op 3 PH!
    float r_pts[12] = {0,0, 1,0, 0.5f,0.8f, 5,0, 6,0, 5.5f,0.8f};
    id<MTLBuffer> b2_in = alloc_canary(dev, off4, sizeof r_pts, tail);
    memcpy((uint8_t *)b2_in.contents + off4, r_pts, sizeof r_pts);
    id<MTLBuffer> b2_cnt = alloc_canary(dev, off4, 12u, tail);
    id<MTLBuffer> b2_eb = alloc_canary(dev, off4, 16u * 8u, tail);
    id<MTLBuffer> b2_ed = alloc_canary(dev, off4, 16u * 4u, tail);
    id<MTLBuffer> b2_tb = alloc_canary(dev, off4, 16u * 12u, tail);
    id<MTLBuffer> b2_s = alloc_canary(dev, off4, BM_TDA_SUMMARY_WORDS * 4u, tail);
    bm_tda_rips_params rp = {6u, 2u, 1.5f, 16u, 16u, 0u, 0u};

    // Op 3: PH Reduce directly consuming b2_eb & b2_tb in the SAME CB!
    id<MTLBuffer> b3_bt = alloc_canary(dev, off4, 12u, tail);
    id<MTLBuffer> b3_pc = alloc_canary(dev, off4, 12u, tail);
    id<MTLBuffer> b3_h0 = alloc_canary(dev, off4, 6u * 8u, tail);
    id<MTLBuffer> b3_h1 = alloc_canary(dev, off4, 2u * 8u, tail);
    id<MTLBuffer> b3_s = alloc_canary(dev, off4, BM_TDA_SUMMARY_WORDS * 4u, tail);
    bm_tda_ph_params php = {6u, 6u, 2u, 0u, 6u, 2u, 0u, 0u, 0u};

    // Op 4: Cubical (4x4 2D)
    float cf[16] = {3,2,2,3, 2,0,1,2, 2,1,0.5f,2, 3,2,2,3};
    id<MTLBuffer> b4_in = alloc_canary(dev, off4, sizeof cf, tail);
    memcpy((uint8_t *)b4_in.contents + off4, cf, sizeof cf);
    id<MTLBuffer> b4_cc = alloc_canary(dev, off4, 16u, tail);
    id<MTLBuffer> b4_pc = alloc_canary(dev, off4, 12u, tail);
    id<MTLBuffer> b4_h0 = alloc_canary(dev, off4, 16u * 8u, tail);
    id<MTLBuffer> b4_s = alloc_canary(dev, off4, BM_TDA_SUMMARY_WORDS * 4u, tail);
    bm_tda_cubical_params cp = {4u, 4u, 1u, 16u, 0u, 0u, 0.0f, 0u, 0u};

    // Op 5: Vectorize (B=2, M=4, 8x8 PI + 2x8 PL + 8 Betti)
    float vdg[16] = {0.1f,0.5f, 0.2f,0.8f, 0.3f,0.6f, 0.0f,0.4f,
                     0.0f,0.9f, 0.1f,0.3f, 0.4f,0.7f, 0.2f,0.5f};
    id<MTLBuffer> b5_in = alloc_canary(dev, off4, sizeof vdg, tail);
    memcpy((uint8_t *)b5_in.contents + off4, vdg, sizeof vdg);
    id<MTLBuffer> b5_pi = alloc_canary(dev, off4, 2u * 8u * 8u * 4u, tail);
    id<MTLBuffer> b5_pl = alloc_canary(dev, off4, 2u * 2u * 8u * 4u, tail);
    id<MTLBuffer> b5_bt = alloc_canary(dev, off4, 2u * 8u * 4u, tail);
    id<MTLBuffer> b5_s = alloc_canary(dev, off4, BM_TDA_SUMMARY_WORDS * 4u, tail);
    bm_tda_vec_params vp = bm_tda_vec_params_default(2u, 4u);
    vp.pi_h = 8u; vp.pi_w = 8u; vp.pl_layers = 2u; vp.grid_n = 8u;

    // Op 6: Diagram Dist (B=2, M=4, W2)
    id<MTLBuffer> b6_dm = alloc_canary(dev, off4, 4u * 4u, tail);
    id<MTLBuffer> b6_s = alloc_canary(dev, off4, BM_TDA_SUMMARY_WORDS * 4u, tail);
    bm_tda_dist_params dp = {2u, 4u, BM_TDA_DIST_WASSERSTEIN_2, 0u, 0u};

    id<MTLCommandBuffer> cb = [q commandBuffer];
    // Pre-encoder error atomicity: bad misaligned offset (off=2) must fail BEFORE opening encoder!
    CHECK(bm_gpu_tda_h0_persistence_f32_encode(ctx, (__bridge void *)cb, mbuf(b1_in, 2u), mbuf(nil,0), mbuf(nil,0), mbuf(b1_d, off4), mbuf(b1_b0, off4), mbuf(nil,0), mbuf(nil,0), mbuf(b1_s, off4), &hp) == BM_ERR_ARG);
    // All 6 valid _encode calls into the EXACT SAME CB!
    CHECK(bm_gpu_tda_h0_persistence_f32_encode(ctx, (__bridge void *)cb, mbuf(b1_in, off4), mbuf(nil,0), mbuf(nil,0), mbuf(b1_d, off4), mbuf(b1_b0, off4), mbuf(nil,0), mbuf(nil,0), mbuf(b1_s, off4), &hp) == BM_OK);
    CHECK(bm_gpu_tda_rips_build_f32_encode(ctx, (__bridge void *)cb, mbuf(b2_in, off4), mbuf(b2_cnt, off4), mbuf(b2_eb, off4), mbuf(b2_ed, off4), mbuf(nil,0), mbuf(b2_tb, off4), mbuf(nil,0), mbuf(nil,0), mbuf(nil,0), mbuf(b2_s, off4), &rp) == BM_OK);
    CHECK(bm_gpu_tda_ph_reduce_u32_encode(ctx, (__bridge void *)cb, mbuf(b2_eb, off4), mbuf(b2_tb, off4), mbuf(nil,0), mbuf(b3_bt, off4), mbuf(b3_pc, off4), mbuf(b3_h0, off4), mbuf(b3_h1, off4), mbuf(nil,0), mbuf(b3_s, off4), &php) == BM_OK);
    CHECK(bm_gpu_tda_cubical_ph_f32_encode(ctx, (__bridge void *)cb, mbuf(b4_in, off4), mbuf(b4_cc, off4), mbuf(b4_pc, off4), mbuf(b4_h0, off4), mbuf(nil,0), mbuf(nil,0), mbuf(b4_s, off4), &cp) == BM_OK);
    CHECK(bm_gpu_tda_vectorize_f32_encode(ctx, (__bridge void *)cb, mbuf(b5_in, off4), mbuf(nil,0), mbuf(b5_pi, off4), mbuf(b5_pl, off4), mbuf(b5_bt, off4), mbuf(b5_s, off4), &vp) == BM_OK);
    CHECK(bm_gpu_tda_diagram_dist_f32_encode(ctx, (__bridge void *)cb, mbuf(b5_in, off4), mbuf(nil,0), mbuf(b6_dm, off4), mbuf(b6_s, off4), &dp) == BM_OK);
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted);

    // Check EVERY canary byte is untouched!
    check_canary(b1_d, off4, 2u * 5u * 4u, tail);
    check_canary(b1_b0, off4, 2u * 4u, tail);
    check_canary(b1_s, off4, BM_TDA_SUMMARY_WORDS * 4u, tail);
    check_canary(b2_cnt, off4, 12u, tail);
    check_canary(b2_eb, off4, 16u * 8u, tail);
    check_canary(b2_ed, off4, 16u * 4u, tail);
    check_canary(b2_tb, off4, 16u * 12u, tail);
    check_canary(b2_s, off4, BM_TDA_SUMMARY_WORDS * 4u, tail);
    check_canary(b3_bt, off4, 12u, tail);
    check_canary(b3_pc, off4, 12u, tail);
    check_canary(b3_h0, off4, 6u * 8u, tail);
    check_canary(b3_h1, off4, 2u * 8u, tail);
    check_canary(b3_s, off4, BM_TDA_SUMMARY_WORDS * 4u, tail);
    check_canary(b4_cc, off4, 16u, tail);
    check_canary(b4_pc, off4, 12u, tail);
    check_canary(b4_h0, off4, 16u * 8u, tail);
    check_canary(b4_s, off4, BM_TDA_SUMMARY_WORDS * 4u, tail);
    check_canary(b5_pi, off4, 2u * 8u * 8u * 4u, tail);
    check_canary(b5_pl, off4, 2u * 2u * 8u * 4u, tail);
    check_canary(b5_bt, off4, 2u * 8u * 4u, tail);
    check_canary(b5_s, off4, BM_TDA_SUMMARY_WORDS * 4u, tail);
    check_canary(b6_dm, off4, 4u * 4u, tail);
    check_canary(b6_s, off4, BM_TDA_SUMMARY_WORDS * 4u, tail);

    // Verify chained Rips -> PH exact outputs & summary words!
    const uint32_t *s2 = (const uint32_t *)((const uint8_t *)b2_s.contents + off4);
    const uint32_t *s3 = (const uint32_t *)((const uint8_t *)b3_s.contents + off4);
    CHECK(s2[11] == 0u && s2[4] == 6u && s2[5] == 6u && s2[6] == 2u);
    CHECK(s3[11] == 0u && s3[4] == 2u && s3[5] == 0u && s3[6] == 0u);

    // 10 concurrent in-flight CBs exercising per-slot MTLSharedEvent scratch pool
    id<MTLCommandBuffer> cbs[10];
    id<MTLBuffer> outs[10];
    for (int k = 0; k < 10; k++) {
        outs[k] = alloc_sh(dev, 4u * 4u);
        cbs[k] = [q commandBuffer];
        CHECK(bm_gpu_tda_diagram_dist_f32_encode(ctx, (__bridge void *)cbs[k], mbuf(b5_in, off4), mbuf(nil,0), mbuf(outs[k], 0u), mbuf(nil,0), &dp) == BM_OK);
        [cbs[k] commit];
    }
    for (int k = 0; k < 10; k++) {
        [cbs[k] waitUntilCompleted];
        CHECK(cbs[k].status == MTLCommandBufferStatusCompleted);
        CHECK(memcmp(outs[k].contents, (const uint8_t *)b6_dm.contents + off4, 16u) == 0);
    }

    bm_gpu_tda_free(ctx);
}

static void test_hw_hetero_splits_and_recal(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_tda *ctx = NULL;
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_HETERO, &ctx, NULL, 0u) == BM_OK);

    // set_split validation (NONFINITE > RANGE)
    CHECK(bm_gpu_tda_set_split(ctx, NAN) == BM_ERR_NONFINITE);
    CHECK(bm_gpu_tda_set_split(ctx, -0.1f) == BM_ERR_RANGE);
    CHECK(bm_gpu_tda_set_split(ctx, 1.0f) == BM_ERR_RANGE);

    uint64_t rng = 0x16530ull;
    const uint32_t B = 64u, M = 32u, H = 16u, W = 16u;
    id<MTLBuffer> b_dg = alloc_sh(dev, B * M * 8u);
    id<MTLBuffer> b_pi = alloc_sh(dev, B * H * W * 4u);
    float *dg = (float *)b_dg.contents;
    for (uint32_t i = 0u; i < B * M; i++) {
        float bi = (float)(0.7 * u01(&rng));
        dg[i * 2u] = bi; dg[i * 2u + 1u] = bi + (float)(0.05 + 0.5 * u01(&rng));
    }
    bm_tda_vec_params vp = bm_tda_vec_params_default(B, M);
    vp.pi_h = H; vp.pi_w = W; vp.pl_layers = 0u; vp.grid_n = 0u;
    float *ref_pi = (float *)malloc((size_t)B * H * W * sizeof(float));
    CHECK(bm_cpu_tda_vectorize_f32(dg, NULL, ref_pi, NULL, NULL, &vp, NULL) == BM_OK);

    const float splits[3] = {0.01f, 0.50f, 0.99f};
    for (int si = 0; si < 3; si++) {
        CHECK(bm_gpu_tda_set_split(ctx, splits[si]) == BM_OK);
        bm_tda_info inf;
        CHECK(bm_gpu_tda_vectorize_f32(ctx, mbuf(b_dg,0), mbuf(nil,0), mbuf(b_pi,0), mbuf(nil,0), mbuf(nil,0), &vp, &inf) == BM_OK);
        CHECK(inf.gpu_items > 0u && inf.cpu_items > 0u && inf.gpu_items + inf.cpu_items == B);
        CHECK(rel_l2_f32((const float *)b_pi.contents, ref_pi, B * H * W) < 1e-5);
    }

    // Restore adaptive split & run TRUE 66-call steady info == NULL recalibration!
    CHECK(bm_gpu_tda_set_split(ctx, 0.0f) == BM_OK);
    for (int call = 0; call < 66; call++) {
        CHECK(bm_gpu_tda_vectorize_f32(ctx, mbuf(b_dg,0), mbuf(nil,0), mbuf(b_pi,0), mbuf(nil,0), mbuf(nil,0), &vp, NULL) == BM_OK);
    }
    CHECK(rel_l2_f32((const float *)b_pi.contents, ref_pi, B * H * W) < 1e-5);

    free(ref_pi);
    bm_gpu_tda_free(ctx);
}

typedef struct hw_tsan_arg {
    id<MTLDevice> dev;
    bm_gpu_tda *ctx;
    uint32_t tid;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    @autoreleasepool {
        hw_tsan_arg *a = (hw_tsan_arg *)varg;
        uint64_t rng = 0x16540ull + a->tid * 997ull;
        const uint32_t B = 32u, N = 32u, D = 4u;
        id<MTLBuffer> b_pts = alloc_sh(a->dev, B * N * D * 4u);
        id<MTLBuffer> b_d = alloc_sh(a->dev, B * (N - 1u) * 4u);
        id<MTLBuffer> b_b0 = alloc_sh(a->dev, B * 4u);
        id<MTLBuffer> b_dg = alloc_sh(a->dev, 16u * 16u * 8u);
        id<MTLBuffer> b_pi = alloc_sh(a->dev, 16u * 16u * 16u * 4u);
        id<MTLBuffer> b_dm = alloc_sh(a->dev, 16u * 16u * 4u);
        for (uint32_t i = 0u; i < B * N * D; i++) ((float *)b_pts.contents)[i] = (float)u01(&rng);
        for (uint32_t i = 0u; i < 256u; i++) {
            float b = (float)(0.5 * u01(&rng));
            ((float *)b_dg.contents)[i * 2u] = b;
            ((float *)b_dg.contents)[i * 2u + 1u] = b + 0.1f + (float)(0.4 * u01(&rng));
        }
        bm_tda_h0_params hp = {B, N, D, 0u, BM_TDA_H0_POINTS, 0u, 0.0f, 2u, 0u};
        bm_tda_vec_params vp = bm_tda_vec_params_default(16u, 16u);
        vp.pi_h = 16u; vp.pi_w = 16u; vp.pl_layers = 0u; vp.grid_n = 0u; vp.threads = 2u;
        bm_tda_dist_params dp = {16u, 16u, BM_TDA_DIST_BOTTLENECK, 2u, 0u};
        for (int it = 0; it < 3; it++) {
            CHECK(bm_gpu_tda_h0_persistence_f32(a->ctx, mbuf(b_pts,0), mbuf(nil,0), mbuf(nil,0), mbuf(b_d,0), mbuf(b_b0,0), mbuf(nil,0), mbuf(nil,0), &hp, NULL) == BM_OK);
            CHECK(bm_gpu_tda_vectorize_f32(a->ctx, mbuf(b_dg,0), mbuf(nil,0), mbuf(b_pi,0), mbuf(nil,0), mbuf(nil,0), &vp, NULL) == BM_OK);
            CHECK(bm_gpu_tda_diagram_dist_f32(a->ctx, mbuf(b_dg,0), mbuf(nil,0), mbuf(b_dm,0), &dp, NULL) == BM_OK);
        }
    }
    return NULL;
}

static void test_hw_audit_hardening(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_tda *c_gpu = NULL, *c_cpu = NULL, *c_het = NULL, *c_auto = NULL;
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_GPU, &c_gpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_CPU, &c_cpu, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_HETERO, &c_het, NULL, 0u) == BM_OK);
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_AUTO, &c_auto, NULL, 0u) == BM_OK);
    if (!c_gpu || !c_cpu || !c_het || !c_auto) return;

    // 1. Optional-output check_range under BM_TDA_CPU & BM_TDA_AUTO (too-small & off=2)
    {
        id<MTLBuffer> tiny = [dev newBufferWithLength:64u options:MTLResourceStorageModeShared];
        id<MTLBuffer> b_pts = alloc_sh(dev, 6u * 2u * 4u);
        id<MTLBuffer> b_cnt = alloc_sh(dev, 16u);
        id<MTLBuffer> b_eb = alloc_sh(dev, 32u * 8u);
        id<MTLBuffer> b_ed = alloc_sh(dev, 32u * 4u);
        id<MTLBuffer> b_tb = alloc_sh(dev, 32u * 12u);
        bm_tda_rips_params rp = {6u, 2u, 1.5f, 32u, 32u, 0u, 0u};
        CHECK(bm_gpu_tda_rips_build_f32(c_cpu, mbuf(b_pts,0), mbuf(b_cnt,0), mbuf(b_eb,0), mbuf(b_ed,0), mbuf(tiny,0), mbuf(b_tb,0), mbuf(nil,0), mbuf(nil,0), mbuf(nil,0), &rp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tda_rips_build_f32(c_auto, mbuf(b_pts,0), mbuf(b_cnt,0), mbuf(b_eb,0), mbuf(b_ed,0), mbuf(b_eb,2u), mbuf(b_tb,0), mbuf(nil,0), mbuf(nil,0), mbuf(nil,0), &rp, NULL) == BM_ERR_ARG);

        bm_tda_ph_params php = {4u, 3u, 1u, 0u, 32u, 32u, 0u, 0u, 0u};
        CHECK(bm_gpu_tda_ph_reduce_u32(c_cpu, mbuf(b_eb,0), mbuf(b_tb,0), mbuf(nil,0), mbuf(b_cnt,0), mbuf(b_ed,0), mbuf(tiny,0), mbuf(nil,0), mbuf(nil,0), &php, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tda_ph_reduce_u32(c_auto, mbuf(b_eb,0), mbuf(b_tb,0), mbuf(nil,0), mbuf(b_cnt,0), mbuf(b_ed,0), mbuf(b_eb,2u), mbuf(nil,0), mbuf(nil,0), &php, NULL) == BM_ERR_ARG);

        bm_tda_cubical_params cp = {4u, 4u, 1u, 32u, 0u, 0u, 0.0f, 0u, 0u};
        id<MTLBuffer> b_f = alloc_sh(dev, 64u);
        CHECK(bm_gpu_tda_cubical_ph_f32(c_cpu, mbuf(b_f,0), mbuf(b_cnt,0), mbuf(b_ed,0), mbuf(tiny,0), mbuf(nil,0), mbuf(nil,0), &cp, NULL) == BM_ERR_ARG);
        CHECK(bm_gpu_tda_cubical_ph_f32(c_auto, mbuf(b_f,0), mbuf(b_cnt,0), mbuf(b_ed,0), mbuf(b_eb,2u), mbuf(nil,0), mbuf(nil,0), &cp, NULL) == BM_ERR_ARG);
    }

    // 2. GPU H0 total_pers_out overflow (POINTS sg32 & EDGES Boruvka) -> BM_ERR_RANGE
    {
        float pts[6 * 2] = {
             0.90e38f,  0.00f,
             0.45e38f,  0.78e38f,
            -0.45e38f,  0.78e38f,
            -0.90e38f,  0.00f,
            -0.45e38f, -0.78e38f,
             0.45e38f, -0.78e38f
        };
        id<MTLBuffer> b_p = alloc_sh(dev, sizeof pts);
        memcpy(b_p.contents, pts, sizeof pts);
        id<MTLBuffer> b_d = alloc_sh(dev, 5u * 4u);
        id<MTLBuffer> b_b0 = alloc_sh(dev, 4u);
        id<MTLBuffer> b_tp = alloc_sh(dev, 4u);
        bm_tda_h0_params hp = {1u, 6u, 2u, 0u, BM_TDA_H0_POINTS, 0u, 0.0f, 0u, 0u};
        CHECK(bm_gpu_tda_h0_persistence_f32(c_gpu, mbuf(b_p,0), mbuf(nil,0), mbuf(nil,0), mbuf(b_d,0), mbuf(b_b0,0), mbuf(nil,0), mbuf(nil,0), &hp, NULL) == BM_OK);
        CHECK(bm_gpu_tda_h0_persistence_f32(c_gpu, mbuf(b_p,0), mbuf(nil,0), mbuf(nil,0), mbuf(b_d,0), mbuf(b_b0,0), mbuf(b_tp,0), mbuf(nil,0), &hp, NULL) == BM_ERR_RANGE);

        uint32_t euv[8] = {0, 1, 1, 2, 2, 3, 3, 4};
        float ew[4] = {1.0e38f, 1.0e38f, 1.0e38f, 1.0e38f};
        id<MTLBuffer> b_uv = alloc_sh(dev, sizeof euv), b_ew = alloc_sh(dev, sizeof ew);
        memcpy(b_uv.contents, euv, sizeof euv);
        memcpy(b_ew.contents, ew, sizeof ew);
        bm_tda_h0_params he = {1u, 5u, 0u, 4u, BM_TDA_H0_EDGES, 0u, 0.0f, 0u, 0u};
        CHECK(bm_gpu_tda_h0_persistence_f32(c_gpu, mbuf(nil,0), mbuf(b_uv,0), mbuf(b_ew,0), mbuf(b_d,0), mbuf(b_b0,0), mbuf(nil,0), mbuf(nil,0), &he, NULL) == BM_OK);
        CHECK(bm_gpu_tda_h0_persistence_f32(c_gpu, mbuf(nil,0), mbuf(b_uv,0), mbuf(b_ew,0), mbuf(b_d,0), mbuf(b_b0,0), mbuf(b_tp,0), mbuf(nil,0), &he, NULL) == BM_ERR_RANGE);
    }

    // 3. GPU Cubical extreme [-3e38f, +3e38f] field -> exact bar, zero NaN
    {
        float fld[9] = {-3.0e38f, 3.0e38f, -2.5e38f, 3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f, 3.0e38f};
        id<MTLBuffer> b_f = alloc_sh(dev, sizeof fld), b_cc = alloc_sh(dev, 16u), b_pc = alloc_sh(dev, 12u), b_h0 = alloc_sh(dev, 64u);
        memcpy(b_f.contents, fld, sizeof fld);
        bm_tda_cubical_params cp = {3u, 3u, 1u, 8u, 0u, 0u, 1.0e38f, 0u, 0u};
        bm_tda_info ig;
        CHECK(bm_gpu_tda_cubical_ph_f32(c_gpu, mbuf(b_f,0), mbuf(b_cc,0), mbuf(b_pc,0), mbuf(b_h0,0), mbuf(nil,0), mbuf(nil,0), &cp, &ig) == BM_OK);
        const uint32_t *pc = (const uint32_t *)b_pc.contents;
        const float *h0 = (const float *)b_h0.contents;
        CHECK(pc[0] == 1u && h0[0] == -2.5e38f && h0[1] == 3.0e38f);
        CHECK(!isnan(ig.output_rms) && !isnan(ig.total_value));
    }

    // 4. GPU Vectorize wide [-3e38f, +3e38f] grid box -> 100% finite
    {
        float dg[2] = {-1.0e38f, 1.0e38f};
        id<MTLBuffer> b_dg = alloc_sh(dev, sizeof dg), b_pi = alloc_sh(dev, 64u), b_pl = alloc_sh(dev, 32u), b_bt = alloc_sh(dev, 16u);
        memcpy(b_dg.contents, dg, sizeof dg);
        bm_tda_vec_params vp = bm_tda_vec_params_default(1u, 1u);
        vp.pi_h = 4u; vp.pi_w = 4u;
        vp.pi_b_min = -3.0e38f; vp.pi_b_max = 3.0e38f;
        vp.pi_p_min = -3.0e38f; vp.pi_p_max = 3.0e38f;
        vp.pi_sigma = 1.0e38f;
        vp.pi_weight = BM_TDA_WEIGHT_RAMP; vp.pi_weight_scale = 1.0e38f;
        vp.pl_layers = 2u; vp.grid_n = 4u;
        vp.grid_min = -3.0e38f; vp.grid_max = 3.0e38f;
        CHECK(bm_gpu_tda_vectorize_f32(c_gpu, mbuf(b_dg,0), mbuf(nil,0), mbuf(b_pi,0), mbuf(b_pl,0), mbuf(b_bt,0), &vp, NULL) == BM_OK);
        const float *pi = (const float *)b_pi.contents;
        const float *pl = (const float *)b_pl.contents;
        for (int i = 0; i < 16; i++) CHECK(isfinite(pi[i]) && pi[i] >= 0.0f);
        for (int i = 0; i < 8; i++) CHECK(isfinite(pl[i]) && pl[i] >= 0.0f);
    }

    // 5. GPU / HETERO / _encode W1 overflow (M<=64 sg32 AND M=65 tg256) -> BM_ERR_RANGE
    {
        const uint32_t ms[2] = {4u, 65u};
        for (int ti = 0; ti < 2; ti++) {
            uint32_t M = ms[ti];
            id<MTLBuffer> b_dg = alloc_sh(dev, 2u * M * 8u);
            id<MTLBuffer> b_bc = alloc_sh(dev, 8u);
            id<MTLBuffer> b_dm = alloc_sh(dev, 16u);
            id<MTLBuffer> b_sm = alloc_sh(dev, BM_TDA_SUMMARY_WORDS * 4u);
            memset(b_dg.contents, 0, 2u * M * 8u);
            float *dg = (float *)b_dg.contents;
            for (uint32_t i = 0u; i < 4u; i++) { dg[i * 2u] = 0.0f; dg[i * 2u + 1u] = 3.0e38f; }
            uint32_t *bc = (uint32_t *)b_bc.contents;
            bc[0] = 4u; bc[1] = 0u;
            bm_tda_dist_params dp = {2u, M, BM_TDA_DIST_WASSERSTEIN_1, 0u, 0u};
            CHECK(bm_gpu_tda_diagram_dist_f32(c_gpu, mbuf(b_dg,0), mbuf(b_bc,0), mbuf(b_dm,0), &dp, NULL) == BM_ERR_RANGE);
            CHECK(bm_gpu_tda_diagram_dist_f32(c_het, mbuf(b_dg,0), mbuf(b_bc,0), mbuf(b_dm,0), &dp, NULL) == BM_ERR_RANGE);
            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_tda_diagram_dist_f32_encode(c_gpu, (__bridge void *)cb, mbuf(b_dg,0), mbuf(b_bc,0), mbuf(b_dm,0), mbuf(b_sm,0), &dp) == BM_OK);
            [cb commit]; [cb waitUntilCompleted];
            const float *sf = (const float *)b_sm.contents;
            CHECK(sf[3] == 2.0f);
        }
    }

    bm_gpu_tda_free(c_gpu); bm_gpu_tda_free(c_cpu);
    bm_gpu_tda_free(c_het); bm_gpu_tda_free(c_auto);
}

// Boundary matrices of a g x h grid of triangles: horizontal edges, then
// vertical edges, then the diagonal of every cell, and two triangles per cell.
static void ph_grid_boundary(uint32_t g, uint32_t h, uint32_t *eb, uint32_t *tb)
{
    const uint32_t eh = (g - 1u) * h;
    const uint32_t ev = (h - 1u) * g;
    const uint32_t base_v = eh;
    const uint32_t base_d = eh + ev;
    uint32_t e = 0u;
    for (uint32_t y = 0u; y < h; y++) {
        for (uint32_t x = 0u; x + 1u < g; x++) {
            eb[e * 2u] = y * g + x;
            eb[e * 2u + 1u] = y * g + x + 1u;
            e++;
        }
    }
    for (uint32_t y = 0u; y + 1u < h; y++) {
        for (uint32_t x = 0u; x < g; x++) {
            eb[e * 2u] = y * g + x;
            eb[e * 2u + 1u] = (y + 1u) * g + x;
            e++;
        }
    }
    for (uint32_t y = 0u; y + 1u < h; y++) {
        for (uint32_t x = 0u; x + 1u < g; x++) {
            eb[e * 2u] = y * g + x;
            eb[e * 2u + 1u] = (y + 1u) * g + x + 1u;
            e++;
        }
    }
    uint32_t f = 0u;
    for (uint32_t y = 0u; y + 1u < h; y++) {
        for (uint32_t x = 0u; x + 1u < g; x++) {
            const uint32_t hx0 = y * (g - 1u) + x;
            const uint32_t hx1 = (y + 1u) * (g - 1u) + x;
            const uint32_t vx0 = base_v + y * g + x;
            const uint32_t vx1 = base_v + y * g + x + 1u;
            const uint32_t dg = base_d + y * (g - 1u) + x;
            tb[f * 3u] = hx0; tb[f * 3u + 1u] = vx1; tb[f * 3u + 2u] = dg;
            f++;
            tb[f * 3u] = dg; tb[f * 3u + 1u] = vx0; tb[f * 3u + 2u] = hx1;
            f++;
        }
    }
}

// AUTO mode must keep F2 reduction below the measured crossover on the CPU
// branch and hand larger complexes to the GPU, and private buffers must still
// go to the GPU whatever the size.
static void test_hw_auto_ph_cut(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_tda *c_auto = NULL, *c_cpu = NULL, *c_gpu = NULL;
    char cerr[256] = "";
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_AUTO,
                            &c_auto, cerr, sizeof cerr) == BM_OK);
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_CPU,
                            &c_cpu, cerr, sizeof cerr) == BM_OK);
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_GPU,
                            &c_gpu, cerr, sizeof cerr) == BM_OK);
    const uint32_t dims[2][2] = {{192u, 128u}, {256u, 128u}};
    for (int side = 0; side < 2; side++) {
        const uint32_t G = dims[side][0], Hh = dims[side][1];
        const uint32_t E = (G - 1u) * Hh + (Hh - 1u) * G + (G - 1u) * (Hh - 1u);
        const uint32_t F = 2u * (G - 1u) * (Hh - 1u);
        const uint32_t mp = E + 4u;
        uint32_t *eb = (uint32_t *)malloc((size_t)E * 8u);
        uint32_t *tb = (uint32_t *)malloc((size_t)F * 12u);
        CHECK(eb != NULL && tb != NULL);
        if (eb == NULL || tb == NULL) {
            free(eb); free(tb);
            continue;
        }
        ph_grid_boundary(G, Hh, eb, tb);
        id<MTLBuffer> b_eb = alloc_sh(dev, (size_t)E * 8u);
        id<MTLBuffer> b_tb = alloc_sh(dev, (size_t)F * 12u);
        memcpy(b_eb.contents, eb, (size_t)E * 8u);
        memcpy(b_tb.contents, tb, (size_t)F * 12u);
        id<MTLBuffer> b_ba = alloc_sh(dev, 12u), b_pca = alloc_sh(dev, 12u);
        id<MTLBuffer> b_h0a = alloc_sh(dev, (size_t)mp * 8u);
        id<MTLBuffer> b_h1a = alloc_sh(dev, (size_t)mp * 8u);
        id<MTLBuffer> b_bc = alloc_sh(dev, 12u), b_pcc = alloc_sh(dev, 12u);
        id<MTLBuffer> b_h0c = alloc_sh(dev, (size_t)mp * 8u);
        id<MTLBuffer> b_h1c = alloc_sh(dev, (size_t)mp * 8u);
        bm_tda_ph_params php = {G * Hh, E, F, 0u, mp, mp, 0u, 0u, 0u};
        bm_tda_info ia = {0};
        CHECK(bm_gpu_tda_ph_reduce_u32(c_auto, mbuf(b_eb, 0), mbuf(b_tb, 0),
                                       mbuf(nil, 0), mbuf(b_ba, 0), mbuf(b_pca, 0),
                                       mbuf(b_h0a, 0), mbuf(b_h1a, 0), mbuf(nil, 0),
                                       &php, &ia) == BM_OK);
        CHECK(bm_gpu_tda_ph_reduce_u32(c_cpu, mbuf(b_eb, 0), mbuf(b_tb, 0),
                                       mbuf(nil, 0), mbuf(b_bc, 0), mbuf(b_pcc, 0),
                                       mbuf(b_h0c, 0), mbuf(b_h1c, 0), mbuf(nil, 0),
                                       &php, NULL) == BM_OK);
        const uint64_t q_entries = (uint64_t)E + F;
        if (q_entries < 131072ull) {
            CHECK(ia.gpu_ns == 0.0);
        } else {
            CHECK(ia.gpu_ns > 0.0);
        }
        CHECK(memcmp(b_ba.contents, b_bc.contents, 12u) == 0);
        CHECK(memcmp(b_pca.contents, b_pcc.contents, 12u) == 0);
        const uint32_t *pcv = (const uint32_t *)b_pcc.contents;
        CHECK(memcmp(b_h0a.contents, b_h0c.contents, (size_t)pcv[0] * 8u) == 0);
        CHECK(memcmp(b_h1a.contents, b_h1c.contents, (size_t)pcv[1] * 8u) == 0);
        free(eb);
        free(tb);
    }

    // A complex carrying tets stays on the CPU at any size: AUTO must not send
    // 3-simplices to an engine that costs 28-37x more per tet column than the
    // CPU branch.
    {
        const uint32_t G = 256u, Hh = 64u;
        const uint32_t Ve = G * Hh;
        const uint32_t Ee = (G - 1u) * Hh + (Hh - 1u) * G + (G - 1u) * (Hh - 1u);
        const uint32_t Fe = 2u * (G - 1u) * (Hh - 1u);
        const uint32_t V2 = Ve + 1u, E2 = Ee + Ve, F2 = Fe + Ee, T2 = Fe;
        const uint32_t mp = E2 + 4u;
        uint32_t *eb = (uint32_t *)malloc((size_t)Ee * 8u);
        uint32_t *tb = (uint32_t *)malloc((size_t)Fe * 12u);
        uint32_t *eb2 = (uint32_t *)malloc((size_t)E2 * 8u);
        uint32_t *tb2 = (uint32_t *)malloc((size_t)F2 * 12u);
        uint32_t *q2 = (uint32_t *)malloc((size_t)T2 * 16u);
        CHECK(eb != NULL && tb != NULL && eb2 != NULL && tb2 != NULL && q2 != NULL);
        CHECK((uint64_t)E2 + F2 >= 131072ull);
        if (eb != NULL && tb != NULL && eb2 != NULL && tb2 != NULL && q2 != NULL) {
            ph_grid_boundary(G, Hh, eb, tb);
            memcpy(eb2, eb, (size_t)Ee * 8u);
            for (uint32_t u = 0u; u < Ve; u++) {
                eb2[(size_t)(Ee + u) * 2u] = u;
                eb2[(size_t)(Ee + u) * 2u + 1u] = Ve;
            }
            memcpy(tb2, tb, (size_t)Fe * 12u);
            for (uint32_t e = 0u; e < Ee; e++) {
                uint32_t *c = tb2 + (size_t)(Fe + e) * 3u;
                c[0] = e;
                c[1] = Ee + eb[e * 2u];
                c[2] = Ee + eb[e * 2u + 1u];
            }
            for (uint32_t t = 0u; t < Fe; t++) {
                uint32_t *c = q2 + (size_t)t * 4u;
                c[0] = t;
                c[1] = Fe + tb[t * 3u];
                c[2] = Fe + tb[t * 3u + 1u];
                c[3] = Fe + tb[t * 3u + 2u];
            }
            id<MTLBuffer> b_eb = alloc_sh(dev, (size_t)E2 * 8u);
            id<MTLBuffer> b_tb = alloc_sh(dev, (size_t)F2 * 12u);
            id<MTLBuffer> b_qb = alloc_sh(dev, (size_t)T2 * 16u);
            memcpy(b_eb.contents, eb2, (size_t)E2 * 8u);
            memcpy(b_tb.contents, tb2, (size_t)F2 * 12u);
            memcpy(b_qb.contents, q2, (size_t)T2 * 16u);
            id<MTLBuffer> b_ba = alloc_sh(dev, 12u), b_pca = alloc_sh(dev, 12u);
            id<MTLBuffer> b_h0a = alloc_sh(dev, (size_t)mp * 8u);
            id<MTLBuffer> b_h1a = alloc_sh(dev, (size_t)mp * 8u);
            id<MTLBuffer> b_h2a = alloc_sh(dev, (size_t)mp * 8u);
            id<MTLBuffer> b_bc = alloc_sh(dev, 12u), b_pcc = alloc_sh(dev, 12u);
            id<MTLBuffer> b_h0c = alloc_sh(dev, (size_t)mp * 8u);
            id<MTLBuffer> b_h1c = alloc_sh(dev, (size_t)mp * 8u);
            id<MTLBuffer> b_h2c = alloc_sh(dev, (size_t)mp * 8u);
            bm_tda_ph_params php = {V2, E2, F2, T2, mp, mp, mp, 0u, 0u};
            bm_tda_info ia = {0};
            CHECK(bm_gpu_tda_ph_reduce_u32(c_auto, mbuf(b_eb, 0), mbuf(b_tb, 0),
                                           mbuf(b_qb, 0), mbuf(b_ba, 0), mbuf(b_pca, 0),
                                           mbuf(b_h0a, 0), mbuf(b_h1a, 0), mbuf(b_h2a, 0),
                                           &php, &ia) == BM_OK);
            CHECK(bm_gpu_tda_ph_reduce_u32(c_cpu, mbuf(b_eb, 0), mbuf(b_tb, 0),
                                           mbuf(b_qb, 0), mbuf(b_bc, 0), mbuf(b_pcc, 0),
                                           mbuf(b_h0c, 0), mbuf(b_h1c, 0), mbuf(b_h2c, 0),
                                           &php, NULL) == BM_OK);
            CHECK(ia.gpu_ns == 0.0);
            CHECK(memcmp(b_ba.contents, b_bc.contents, 12u) == 0);
            CHECK(memcmp(b_pca.contents, b_pcc.contents, 12u) == 0);
            const uint32_t *pcv = (const uint32_t *)b_pcc.contents;
            CHECK(memcmp(b_h0a.contents, b_h0c.contents, (size_t)pcv[0] * 8u) == 0);
            CHECK(memcmp(b_h1a.contents, b_h1c.contents, (size_t)pcv[1] * 8u) == 0);
            CHECK(memcmp(b_h2a.contents, b_h2c.contents, (size_t)pcv[2] * 8u) == 0);
        }
        free(eb);
        free(tb);
        free(eb2);
        free(tb2);
        free(q2);
    }

    // Private buffers: the GPU-first rule still decides, not the size cut.
    {
        const uint32_t G = 8u, Hh = 8u;
        const uint32_t E = (G - 1u) * Hh + (Hh - 1u) * G + (G - 1u) * (Hh - 1u);
        const uint32_t F = 2u * (G - 1u) * (Hh - 1u);
        const uint32_t mp = E + 4u;
        uint32_t *eb = (uint32_t *)malloc((size_t)E * 8u);
        uint32_t *tb = (uint32_t *)malloc((size_t)F * 12u);
        CHECK(eb != NULL && tb != NULL);
        if (eb != NULL && tb != NULL) {
            ph_grid_boundary(G, Hh, eb, tb);
            id<MTLBuffer> s_eb = alloc_sh(dev, (size_t)E * 8u);
            id<MTLBuffer> s_tb = alloc_sh(dev, (size_t)F * 12u);
            memcpy(s_eb.contents, eb, (size_t)E * 8u);
            memcpy(s_tb.contents, tb, (size_t)F * 12u);
            id<MTLBuffer> p_eb = alloc_priv(dev, (size_t)E * 8u);
            id<MTLBuffer> p_tb = alloc_priv(dev, (size_t)F * 12u);
            id<MTLBuffer> p_ba = alloc_priv(dev, 12u), p_pca = alloc_priv(dev, 12u);
            id<MTLBuffer> p_h0 = alloc_priv(dev, (size_t)mp * 8u);
            id<MTLBuffer> p_h1 = alloc_priv(dev, (size_t)mp * 8u);
            id<MTLCommandBuffer> bcb = [q commandBuffer];
            id<MTLBlitCommandEncoder> bl = [bcb blitCommandEncoder];
            [bl copyFromBuffer:s_eb sourceOffset:0 toBuffer:p_eb destinationOffset:0
                          size:(size_t)E * 8u];
            [bl copyFromBuffer:s_tb sourceOffset:0 toBuffer:p_tb destinationOffset:0
                          size:(size_t)F * 12u];
            [bl endEncoding];
            [bcb commit];
            [bcb waitUntilCompleted];
            bm_tda_ph_params php = {G * Hh, E, F, 0u, mp, mp, 0u, 0u, 0u};
            bm_tda_info ia = {0};
            CHECK(bm_gpu_tda_ph_reduce_u32(c_auto, mbuf(p_eb, 0), mbuf(p_tb, 0),
                                           mbuf(nil, 0), mbuf(p_ba, 0), mbuf(p_pca, 0),
                                           mbuf(p_h0, 0), mbuf(p_h1, 0), mbuf(nil, 0),
                                           &php, &ia) == BM_OK);
            CHECK(ia.gpu_ns > 0.0);
            free(eb);
            free(tb);
        }
    }
    bm_gpu_tda_free(c_auto);
    bm_gpu_tda_free(c_cpu);
    bm_gpu_tda_free(c_gpu);
}

static void test_hw_shared_handle_tsan(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_tda *ctx = NULL;
    CHECK(bm_gpu_tda_create((__bridge void *)dev, (__bridge void *)q, BM_TDA_HETERO, &ctx, NULL, 0u) == BM_OK);
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i].dev = dev; args[i].ctx = ctx; args[i].tid = (uint32_t)i;
        CHECK(pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]) == 0);
    }
    for (int i = 0; i < 4; i++) pthread_join(th[i], NULL);
    bm_gpu_tda_free(ctx);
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
            test_hw_auto_ph_cut(dev, q);
            test_hw_private_matrix_and_info_counts(dev, q);
            test_hw_single_cb_encode_canaries(dev, q);
            test_hw_hetero_splits_and_recal(dev, q);
            test_hw_audit_hardening(dev, q);
            test_hw_shared_handle_tsan(dev, q);
        } else {
            test_validation_and_priority();
            test_cpu_h0();
            test_cpu_rips_and_ph_manifolds();
            test_cpu_cubical();
            test_cpu_vectorize();
            test_cpu_diagram_dist();
            test_cpu_audit_hardening();
            test_cpu_concurrency_tls();
        }
        if (g_failures != 0) {
            fprintf(stderr, "test_tda: %d failure(s)\n", g_failures);
            return 1;
        }
        printf("test_tda %s: PASS\n", (argc > 1) ? argv[1] : "cpu");
        return 0;
    }
}
