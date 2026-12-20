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

#include <baremetal/dss.h>

static int g_failures = 0;

#define CHECK(cond, fmt, ...)                                                  \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "FAIL [%s:%d]: " fmt "\n", __FILE__, __LINE__,     \
                    ##__VA_ARGS__);                                            \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

#define CHECK_OK(st, msg)                                                      \
    do {                                                                       \
        bm_status _s = (st);                                                   \
        if (_s != BM_OK) {                                                     \
            fprintf(stderr, "FAIL [%s:%d]: %s returned %d\n", __FILE__,        \
                    __LINE__, (msg), (int)_s);                                 \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

// ---------------------------------------------------------------------------
// Deterministic matrices
// ---------------------------------------------------------------------------

typedef struct rng64 {
    uint64_t s;
} rng64;

static uint64_t rng_u64(rng64 *r)
{
    uint64_t x = r->s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    r->s = x;
    return x * 2685821657736338717ull;
}

static double rng_unit(rng64 *r)
{
    return (double)(rng_u64(r) >> 11) * (1.0 / 9007199254740992.0);
}

// CSR with sorted, unique column indices; symmetric kinds keep the lower
// triangle only.
typedef struct mat {
    uint32_t n;
    uint32_t nnz;
    uint32_t *rp;
    uint32_t *ci;
    float *v;
    int sym;
} mat;

typedef struct tri {
    uint32_t i, j;
    float v;
} tri;

typedef struct builder {
    tri *t;
    size_t n, cap;
} builder;

static void bld_add(builder *b, uint32_t i, uint32_t j, float v)
{
    if (b->n == b->cap) {
        b->cap = b->cap ? b->cap * 2u : 1024u;
        b->t = (tri *)realloc(b->t, b->cap * sizeof(tri));
    }
    b->t[b->n++] = (tri){i, j, v};
}

static int tri_cmp(const void *a, const void *b)
{
    const tri *x = (const tri *)a, *y = (const tri *)b;
    if (x->i != y->i) return x->i < y->i ? -1 : 1;
    if (x->j != y->j) return x->j < y->j ? -1 : 1;
    return 0;
}

static mat bld_done(builder *b, uint32_t n, int sym)
{
    qsort(b->t, b->n, sizeof(tri), tri_cmp);
    mat m;
    m.n = n;
    m.sym = sym;
    m.rp = (uint32_t *)calloc(n + 1u, sizeof(uint32_t));
    m.ci = (uint32_t *)malloc((b->n + 1u) * sizeof(uint32_t));
    m.v = (float *)malloc((b->n + 1u) * sizeof(float));
    uint32_t k = 0u;
    for (size_t t = 0u; t < b->n; t++) {
        if (k > 0u && m.ci[k - 1u] == b->t[t].j && t > 0u && b->t[t - 1u].i == b->t[t].i) {
            m.v[k - 1u] += b->t[t].v;
            continue;
        }
        m.ci[k] = b->t[t].j;
        m.v[k] = b->t[t].v;
        m.rp[b->t[t].i + 1u]++;
        k++;
    }
    for (uint32_t i = 0u; i < n; i++) m.rp[i + 1u] += m.rp[i];
    m.nnz = k;
    free(b->t);
    return m;
}

static void mat_free(mat *m)
{
    free(m->rp);
    free(m->ci);
    free(m->v);
    memset(m, 0, sizeof *m);
}

// 9-point SPD grid: off-diagonals in [-1.2, -0.8], diagonal 10 * scale.
static mat grid2d_spd(uint32_t m, rng64 *r, float scale)
{
    builder b = {0};
    for (uint32_t i = 0u; i < m * m; i++) {
        const int x = (int)(i % m), y = (int)(i / m);
        bld_add(&b, i, i, 10.0f * scale);
        for (int dy = -1; dy <= 0; dy++) {
            for (int dx = -1; dx <= 1; dx++) {
                if (dy == 0 && dx >= 0) continue;
                const int X = x + dx, Y = y + dy;
                if (X < 0 || Y < 0 || X >= (int)m) continue;
                bld_add(&b, i, (uint32_t)(Y * (int)m + X), -(float)(0.8 + 0.4 * rng_unit(r)) * scale);
            }
        }
    }
    return bld_done(&b, m * m, 1);
}

static mat grid3d_spd(uint32_t m, rng64 *r)
{
    builder b = {0};
    const uint32_t n = m * m * m;
    for (uint32_t i = 0u; i < n; i++) {
        const uint32_t x = i % m, y = (i / m) % m, z = i / (m * m);
        bld_add(&b, i, i, 7.5f);
        if (x > 0u) bld_add(&b, i, i - 1u, -(float)(0.8 + 0.4 * rng_unit(r)));
        if (y > 0u) bld_add(&b, i, i - m, -(float)(0.8 + 0.4 * rng_unit(r)));
        if (z > 0u) bld_add(&b, i, i - m * m, -(float)(0.8 + 0.4 * rng_unit(r)));
    }
    return bld_done(&b, n, 1);
}

// 5-point Helmholtz operator: eigenvalues 4 - k2 - 2 cos(pi i / (m + 1))
// - 2 cos(pi j / (m + 1)).
static mat helmholtz(uint32_t m, float k2)
{
    builder b = {0};
    for (uint32_t i = 0u; i < m * m; i++) {
        const uint32_t x = i % m, y = i / m;
        bld_add(&b, i, i, 4.0f - k2);
        if (x > 0u) bld_add(&b, i, i - 1u, -1.0f);
        if (y > 0u) bld_add(&b, i, i - m, -1.0f);
    }
    return bld_done(&b, m * m, 1);
}

static void helmholtz_exact(uint32_t m, float k2, uint32_t *npos, uint32_t *nneg,
                            double *logdet, int *sign)
{
    const double h = M_PI / (double)(m + 1u);
    double ld = 0.0;
    uint32_t p = 0u, q = 0u;
    for (uint32_t i = 1u; i <= m; i++) {
        for (uint32_t j = 1u; j <= m; j++) {
            const double lam = 4.0 - (double)k2 - 2.0 * cos(h * i) - 2.0 * cos(h * j);
            if (lam > 0.0) p++; else q++;
            ld += log(fabs(lam));
        }
    }
    *npos = p;
    *nneg = q;
    *logdet = ld;
    *sign = (q & 1u) ? -1 : 1;
}

// Saddle point [H C^T; C 0] with H a 5-point SPD grid and nc independent
// constraint rows: inertia (m^2, nc, 0), zero diagonal in the second block.
static mat kkt_saddle(uint32_t m, uint32_t nc)
{
    builder b = {0};
    const uint32_t nh = m * m;
    for (uint32_t i = 0u; i < nh; i++) {
        const uint32_t x = i % m, y = i / m;
        bld_add(&b, i, i, 4.2f);
        if (x > 0u) bld_add(&b, i, i - 1u, -1.0f);
        if (y > 0u) bld_add(&b, i, i - m, -1.0f);
    }
    for (uint32_t c = 0u; c < nc; c++) {
        // Each constraint owns column j1, so B has full row rank and the
        // saddle point is nonsingular with inertia (nh, nc, 0).
        const uint32_t j1 = c * (nh / nc), j2 = j1 + 1u;
        bld_add(&b, nh + c, j1, 1.0f);
        bld_add(&b, nh + c, j2, -0.5f);
    }
    return bld_done(&b, nh + nc, 1);
}

// Upwinded convection-diffusion, full pattern.
static mat convdiff(uint32_t m, float pe)
{
    builder b = {0};
    for (uint32_t i = 0u; i < m * m; i++) {
        const uint32_t x = i % m, y = i / m;
        bld_add(&b, i, i, 4.0f);
        if (x > 0u) bld_add(&b, i, i - 1u, -1.0f - pe);
        if (x + 1u < m) bld_add(&b, i, i + 1u, -1.0f + pe);
        if (y > 0u) bld_add(&b, i, i - m, -1.0f - 0.5f * pe);
        if (y + 1u < m) bld_add(&b, i, i + m, -1.0f + 0.5f * pe);
    }
    return bld_done(&b, m * m, 0);
}

static double *to_dense(const mat *a, const float *v)
{
    const size_t n = a->n;
    double *D = (double *)calloc(n * n, sizeof(double));
    for (uint32_t i = 0u; i < a->n; i++) {
        for (uint32_t t = a->rp[i]; t < a->rp[i + 1u]; t++) {
            const uint32_t j = a->ci[t];
            D[(size_t)i * n + j] = v[t];
            if (a->sym) D[(size_t)j * n + i] = v[t];
        }
    }
    return D;
}

static void dense_logdet(double *A, uint32_t n, double *ld, int *sg)
{
    double l = 0.0;
    int s = 1;
    for (uint32_t k = 0u; k < n; k++) {
        uint32_t p = k;
        for (uint32_t i = k + 1u; i < n; i++) {
            if (fabs(A[(size_t)i * n + k]) > fabs(A[(size_t)p * n + k])) p = i;
        }
        if (p != k) {
            s = -s;
            for (uint32_t j = 0u; j < n; j++) {
                const double t = A[(size_t)k * n + j];
                A[(size_t)k * n + j] = A[(size_t)p * n + j];
                A[(size_t)p * n + j] = t;
            }
        }
        const double d = A[(size_t)k * n + k];
        if (d < 0.0) s = -s;
        l += log(fabs(d));
        for (uint32_t i = k + 1u; i < n; i++) {
            const double f = A[(size_t)i * n + k] / d;
            if (f == 0.0) continue;
            for (uint32_t j = k; j < n; j++) A[(size_t)i * n + j] -= f * A[(size_t)k * n + j];
        }
    }
    *ld = l;
    *sg = s;
}

// |b - A x| / (|A|_F |x| + |b|) in double.
static double backward_error(const mat *a, const float *v, const float *x, const float *b)
{
    const uint32_t n = a->n;
    double *y = (double *)calloc(n, sizeof(double));
    double af = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        for (uint32_t t = a->rp[i]; t < a->rp[i + 1u]; t++) {
            const uint32_t j = a->ci[t];
            y[i] += (double)v[t] * x[j];
            af += (double)v[t] * v[t];
            if (a->sym && j != i) {
                y[j] += (double)v[t] * x[i];
                af += (double)v[t] * v[t];
            }
        }
    }
    double rn = 0.0, xn = 0.0, bn = 0.0;
    for (uint32_t i = 0u; i < n; i++) {
        rn += (b[i] - y[i]) * (b[i] - y[i]);
        xn += (double)x[i] * x[i];
        bn += (double)b[i] * b[i];
    }
    free(y);
    return sqrt(rn) / (sqrt(af) * sqrt(xn) + sqrt(bn));
}

static double max_rel_diff(const float *a, const float *b, size_t n)
{
    double md = 0.0, mx = 0.0;
    for (size_t i = 0u; i < n; i++) {
        const double d = fabs((double)a[i] - (double)b[i]);
        if (!(d <= md)) md = d;
        if (fabs((double)a[i]) > mx) mx = fabs((double)a[i]);
    }
    return mx > 0.0 ? md / mx : md;
}

static bm_dss_symbolic *analyze(const mat *a, uint32_t kind, uint32_t order)
{
    bm_dss_analyze_desc d = {a->n, kind, order, 0u, 0u};
    bm_dss_symbolic *s = NULL;
    bm_status st = bm_dss_analyze_f32(&d, a->rp, a->ci, NULL, &s);
    CHECK(st == BM_OK, "analyze n=%u kind=%u order=%u: %d", a->n, kind, order, (int)st);
    return st == BM_OK ? s : NULL;
}

static bm_status cpu_factor(uint32_t kind, const bm_dss_symbolic *s, uint32_t B, const float *vals,
                            float *fac, int32_t *piv, float *det, uint32_t *inert,
                            uint32_t flags, float shift, bm_dss_info *info, uint32_t threads)
{
    const bm_dss_factor_desc fd = {B, shift, 0.0f, flags};
    const bm_dss_params pr = {threads, 0u};
    if (kind == BM_DSS_KIND_SPD) return bm_cpu_dss_chol_factor_f32(s, &fd, vals, fac, det, &pr, info);
    if (kind == BM_DSS_KIND_SYM) {
        return bm_cpu_dss_ldlt_factor_f32(s, &fd, vals, fac, piv, det, inert, &pr, info);
    }
    return bm_cpu_dss_lu_factor_f32(s, &fd, vals, fac, piv, det, &pr, info);
}

static bm_status cpu_solve(uint32_t kind, const bm_dss_symbolic *s, uint32_t B, uint32_t K,
                           uint32_t refine, const float *fac, const int32_t *piv,
                           const float *vals, const float *b, float *x, bm_dss_info *info,
                           uint32_t threads)
{
    const bm_dss_solve_desc sd = {B, K, refine, 0u};
    const bm_dss_params pr = {threads, 0u};
    if (kind == BM_DSS_KIND_SPD) return bm_cpu_dss_chol_solve_f32(s, &sd, fac, vals, b, x, &pr, info);
    if (kind == BM_DSS_KIND_SYM) {
        return bm_cpu_dss_ldlt_solve_f32(s, &sd, fac, piv, vals, b, x, &pr, info);
    }
    return bm_cpu_dss_lu_solve_f32(s, &sd, fac, piv, vals, b, x, &pr, info);
}

// ---------------------------------------------------------------------------
// Validation
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    rng64 r = {0x155000001ull};
    mat a = grid2d_spd(6, &r, 1.0f);
    bm_dss_symbolic *s = NULL;
    bm_dss_analyze_desc d = {a.n, BM_DSS_KIND_SPD, BM_DSS_ORDER_AMD, 0u, 0u};
    CHECK(bm_dss_analyze_f32(NULL, a.rp, a.ci, NULL, &s) == BM_ERR_ARG, "null desc");
    CHECK(bm_dss_analyze_f32(&d, NULL, a.ci, NULL, &s) == BM_ERR_ARG, "null rowptr");
    CHECK(bm_dss_analyze_f32(&d, a.rp, a.ci, NULL, NULL) == BM_ERR_ARG, "null out");
    d.n = 0u;
    CHECK(bm_dss_analyze_f32(&d, a.rp, a.ci, NULL, &s) == BM_ERR_ARG, "n=0");
    d.n = BM_DSS_MAX_N + 1u;
    CHECK(bm_dss_analyze_f32(&d, a.rp, a.ci, NULL, &s) == BM_ERR_RANGE, "n past limit");
    d.n = a.n;
    d.kind = 3u;
    CHECK(bm_dss_analyze_f32(&d, a.rp, a.ci, NULL, &s) == BM_ERR_ARG, "bad kind");
    d.kind = BM_DSS_KIND_SPD;
    d.order = 5u;
    CHECK(bm_dss_analyze_f32(&d, a.rp, a.ci, NULL, &s) == BM_ERR_ARG, "bad order");
    d.order = BM_DSS_ORDER_USER;
    CHECK(bm_dss_analyze_f32(&d, a.rp, a.ci, NULL, &s) == BM_ERR_ARG, "user order needs perm");
    uint32_t *bad = (uint32_t *)malloc(a.n * sizeof(uint32_t));
    for (uint32_t i = 0u; i < a.n; i++) bad[i] = i;
    bad[3] = 4u;
    CHECK(bm_dss_analyze_f32(&d, a.rp, a.ci, bad, &s) == BM_ERR_ARG, "user perm not a permutation");
    d.order = BM_DSS_ORDER_AMD;
    d.flags = 1u;
    CHECK(bm_dss_analyze_f32(&d, a.rp, a.ci, NULL, &s) == BM_ERR_ARG, "flags");
    d.flags = 0u;
    // Patterns: unsorted, duplicate, above the diagonal, past n.
    uint32_t *ci = (uint32_t *)malloc(a.nnz * sizeof(uint32_t));
    memcpy(ci, a.ci, a.nnz * sizeof(uint32_t));
    const uint32_t r5 = a.rp[5];
    uint32_t t = ci[r5];
    ci[r5] = ci[r5 + 1u];
    ci[r5 + 1u] = t;
    CHECK(bm_dss_analyze_f32(&d, a.rp, ci, NULL, &s) == BM_ERR_FORMAT, "unsorted");
    memcpy(ci, a.ci, a.nnz * sizeof(uint32_t));
    ci[r5 + 1u] = ci[r5];
    CHECK(bm_dss_analyze_f32(&d, a.rp, ci, NULL, &s) == BM_ERR_FORMAT, "duplicate");
    memcpy(ci, a.ci, a.nnz * sizeof(uint32_t));
    ci[a.rp[6] - 1u] = 7u;
    CHECK(bm_dss_analyze_f32(&d, a.rp, ci, NULL, &s) == BM_ERR_FORMAT, "above diagonal");
    d.kind = BM_DSS_KIND_UNSYM;
    ci[a.rp[6] - 1u] = a.n + 3u;
    CHECK(bm_dss_analyze_f32(&d, a.rp, ci, NULL, &s) == BM_ERR_FORMAT, "index past n");
    d.kind = BM_DSS_KIND_SPD;
    uint32_t *rp = (uint32_t *)malloc((a.n + 1u) * sizeof(uint32_t));
    memcpy(rp, a.rp, (a.n + 1u) * sizeof(uint32_t));
    rp[0] = 1u;
    CHECK(bm_dss_analyze_f32(&d, rp, a.ci, NULL, &s) == BM_ERR_FORMAT, "rowptr[0] != 0");
    free(rp);
    free(ci);
    free(bad);
    s = analyze(&a, BM_DSS_KIND_SPD, BM_DSS_ORDER_AMD);
    bm_dss_symbolic_info in;
    CHECK(bm_dss_symbolic_get_info(NULL, &in) == BM_ERR_ARG, "info null sym");
    CHECK(bm_dss_symbolic_get_info(s, NULL) == BM_ERR_ARG, "info null out");
    CHECK_OK(bm_dss_symbolic_get_info(s, &in), "info");
    // Descriptors and params.
    bm_dss_factor_desc fd = {0u, 0.0f, 0.0f, 0u};
    CHECK(bm_dss_factor_desc_check(&fd) == BM_ERR_ARG, "batch 0");
    fd.batch = BM_DSS_MAX_BATCH + 1u;
    CHECK(bm_dss_factor_desc_check(&fd) == BM_ERR_RANGE, "batch past limit");
    fd.batch = 1u;
    fd.pivot_tau = 1.5f;
    CHECK(bm_dss_factor_desc_check(&fd) == BM_ERR_ARG, "tau > 1");
    fd.pivot_tau = NAN;
    CHECK(bm_dss_factor_desc_check(&fd) == BM_ERR_ARG, "tau NaN");
    fd.pivot_tau = 0.0f;
    fd.flags = 4u;
    CHECK(bm_dss_factor_desc_check(&fd) == BM_ERR_ARG, "factor flags");
    bm_dss_solve_desc sd = {1u, 0u, 0u, 0u};
    CHECK(bm_dss_solve_desc_check(&sd) == BM_ERR_ARG, "nrhs 0");
    sd.nrhs = BM_DSS_MAX_RHS + 1u;
    CHECK(bm_dss_solve_desc_check(&sd) == BM_ERR_RANGE, "nrhs past limit");
    sd.nrhs = 1u;
    sd.refine = BM_DSS_MAX_REFINE + 1u;
    CHECK(bm_dss_solve_desc_check(&sd) == BM_ERR_RANGE, "refine past limit");
    bm_dss_trsv_desc td = {1u, 1u, 3u, 0u, 0u};
    CHECK(bm_dss_trsv_desc_check(&td) == BM_ERR_ARG, "trsv op");
    bm_dss_params pr = {BM_DSS_MAX_THREADS + 1u, 0u};
    CHECK(bm_dss_params_check(&pr) == BM_ERR_RANGE, "threads past limit");
    pr.threads = 0u;
    pr.flags = 0x100u;
    CHECK(bm_dss_params_check(&pr) == BM_ERR_ARG, "params flags");
    // Kind mismatches, singular flag outside LDL^T, U on a Cholesky factor.
    float *fac = (float *)calloc(in.factor_floats, sizeof(float));
    int32_t piv[64];
    fd.flags = 0u;
    CHECK(bm_cpu_dss_lu_factor_f32(s, &fd, a.v, fac, piv, NULL, NULL, NULL) == BM_ERR_ARG,
          "LU on an SPD analysis");
    fd.flags = BM_DSS_FLAG_ALLOW_SINGULAR;
    CHECK(bm_cpu_dss_chol_factor_f32(s, &fd, a.v, fac, NULL, NULL, NULL) == BM_ERR_ARG,
          "singular flag on Cholesky");
    fd.flags = 0u;
    CHECK(bm_cpu_dss_chol_factor_f32(s, &fd, NULL, fac, NULL, NULL, NULL) == BM_ERR_ARG,
          "null values");
    td.op = BM_DSS_TRSV_U;
    float x[64], b[64] = {0};
    CHECK(bm_cpu_dss_trsv_f32(s, &td, fac, NULL, b, x, NULL, NULL) == BM_ERR_ARG,
          "U on a Cholesky factor");
    sd.refine = 1u;
    CHECK(bm_cpu_dss_chol_solve_f32(s, &sd, fac, NULL, b, x, NULL, NULL) == BM_ERR_ARG,
          "refinement needs values");
    // RAM cap before any access.
    fd.batch = BM_DSS_MAX_BATCH;
    bm_dss_symbolic *big = NULL;
    rng64 r2 = {0x155000002ull};
    mat g = grid2d_spd(64, &r2, 1.0f);
    big = analyze(&g, BM_DSS_KIND_SPD, BM_DSS_ORDER_ND);
    CHECK(bm_cpu_dss_chol_factor_f32(big, &fd, a.v, fac, NULL, NULL, NULL) == BM_ERR_RANGE,
          "6 GiB cap");
    bm_dss_symbolic_free(big);
    mat_free(&g);
    free(fac);
    bm_dss_symbolic_free(s);
    bm_dss_symbolic_free(NULL);
    mat_free(&a);
}

// ---------------------------------------------------------------------------
// Symbolic analysis
// ---------------------------------------------------------------------------

static void test_symbolic(void)
{
    rng64 r = {0x155000010ull};
    mat a = grid2d_spd(12, &r, 1.0f);
    const uint32_t n = a.n;
    for (uint32_t order = 0u; order <= BM_DSS_ORDER_NATURAL; order++) {
        bm_dss_symbolic *s = analyze(&a, BM_DSS_KIND_SPD, order);
        if (s == NULL) continue;
        bm_dss_symbolic_info in;
        CHECK_OK(bm_dss_symbolic_get_info(s, &in), "info");
        uint32_t *perm = (uint32_t *)malloc(n * 4u), *iperm = (uint32_t *)malloc(n * 4u);
        int32_t *par = (int32_t *)malloc(n * 4u);
        uint32_t *cc = (uint32_t *)malloc(n * 4u);
        CHECK_OK(bm_dss_symbolic_get_perm(s, perm, iperm), "perm");
        CHECK_OK(bm_dss_symbolic_get_etree(s, par, cc), "etree");
        uint64_t sum = 0u;
        int ok = 1;
        for (uint32_t i = 0u; i < n; i++) {
            ok &= perm[i] < n && iperm[perm[i]] == i;
            ok &= par[i] == -1 || (uint32_t)par[i] > i;
            sum += cc[i];
        }
        CHECK(ok, "order %u: permutation and parent > child", order);
        CHECK(sum == in.nnz_l, "order %u: column counts sum %llu vs nnz_l %llu", order,
              (unsigned long long)sum, (unsigned long long)in.nnz_l);
        // Exact pattern of L against a dense symbolic elimination of P A P^T.
        uint32_t *lrp = (uint32_t *)malloc((n + 1u) * 4u);
        uint32_t *lci = (uint32_t *)malloc(in.nnz_l * 4u);
        CHECK_OK(bm_dss_symbolic_get_pattern(s, lrp, lci), "pattern");
        uint8_t *P = (uint8_t *)calloc((size_t)n * n, 1u);
        for (uint32_t i = 0u; i < n; i++) {
            for (uint32_t t = a.rp[i]; t < a.rp[i + 1u]; t++) {
                const uint32_t pi = iperm[i], pj = iperm[a.ci[t]];
                const uint32_t hi = pi > pj ? pi : pj, lo = pi > pj ? pj : pi;
                P[(size_t)hi * n + lo] = 1u;
            }
        }
        for (uint32_t k = 0u; k < n; k++) {
            for (uint32_t i = k + 1u; i < n; i++) {
                if (!P[(size_t)i * n + k]) continue;
                for (uint32_t j = k + 1u; j <= i; j++) {
                    if (P[(size_t)j * n + k]) P[(size_t)i * n + j] = 1u;
                }
            }
        }
        uint64_t cnt = 0u;
        int same = lrp[n] == in.nnz_l;
        for (uint32_t i = 0u; i < n && same; i++) {
            for (uint32_t t = lrp[i]; t < lrp[i + 1u]; t++) same &= P[(size_t)i * n + lci[t]] == 1u;
            for (uint32_t j = 0u; j <= i; j++) cnt += P[(size_t)i * n + j] || i == j;
        }
        CHECK(same && cnt == in.nnz_l, "order %u: L pattern matches dense fill", order);
        // Supernodes partition the columns in postorder, levels from leaves.
        uint32_t *ss = (uint32_t *)malloc((in.n_supernodes + 1u) * 4u);
        int32_t *sp = (int32_t *)malloc(in.n_supernodes * 4u);
        uint32_t *sl = (uint32_t *)malloc(in.n_supernodes * 4u);
        CHECK_OK(bm_dss_symbolic_get_supernodes(s, ss, sp, sl), "supernodes");
        ok = ss[0] == 0u && ss[in.n_supernodes] == n;
        uint32_t maxl = 0u;
        for (uint32_t q = 0u; q < in.n_supernodes; q++) {
            ok &= ss[q + 1u] > ss[q];
            ok &= sp[q] == -1 || (uint32_t)sp[q] > q;
            if (sp[q] >= 0) ok &= sl[sp[q]] > sl[q];
            if (sl[q] > maxl) maxl = sl[q];
        }
        CHECK(ok && maxl + 1u == in.n_levels, "order %u: supernode tree", order);
        CHECK(in.factor_floats % 32u == 0u && in.nnz_l_stored >= in.nnz_l &&
                  in.factor_flops > 0.0 && in.solve_flops > 0.0,
              "order %u: sizes", order);
        free(ss);
        free(sp);
        free(sl);
        free(P);
        free(lrp);
        free(lci);
        free(perm);
        free(iperm);
        free(par);
        free(cc);
        bm_dss_symbolic_free(s);
    }
    // User ordering is honoured.
    uint32_t *up = (uint32_t *)malloc(n * 4u);
    for (uint32_t i = 0u; i < n; i++) up[i] = n - 1u - i;
    bm_dss_analyze_desc d = {n, BM_DSS_KIND_SPD, BM_DSS_ORDER_USER, 1u, 0u};
    bm_dss_symbolic *s = NULL;
    CHECK_OK(bm_dss_analyze_f32(&d, a.rp, a.ci, up, &s), "user order");
    if (s != NULL) {
        uint32_t *perm = (uint32_t *)malloc(n * 4u);
        bm_dss_symbolic_get_perm(s, perm, NULL);
        int same = 1;
        for (uint32_t i = 0u; i < n; i++) same &= perm[i] == up[i];
        CHECK(same, "user perm kept");
        free(perm);
        bm_dss_symbolic_free(s);
    }
    free(up);
    // Fill: nested dissection beats natural order on a 2D grid.
    rng64 r2 = {0x155000011ull};
    mat g = grid2d_spd(40, &r2, 1.0f);
    bm_dss_symbolic *snd = analyze(&g, BM_DSS_KIND_SPD, BM_DSS_ORDER_ND);
    bm_dss_symbolic *snat = analyze(&g, BM_DSS_KIND_SPD, BM_DSS_ORDER_NATURAL);
    bm_dss_symbolic *samd = analyze(&g, BM_DSS_KIND_SPD, BM_DSS_ORDER_AMD);
    bm_dss_symbolic_info ind, inat, iamd;
    bm_dss_symbolic_get_info(snd, &ind);
    bm_dss_symbolic_get_info(snat, &inat);
    bm_dss_symbolic_get_info(samd, &iamd);
    CHECK(ind.nnz_l < inat.nnz_l && iamd.nnz_l < inat.nnz_l,
          "fill nd %llu amd %llu natural %llu", (unsigned long long)ind.nnz_l,
          (unsigned long long)iamd.nnz_l, (unsigned long long)inat.nnz_l);
    bm_dss_symbolic_free(snd);
    bm_dss_symbolic_free(snat);
    bm_dss_symbolic_free(samd);
    mat_free(&g);
    mat_free(&a);
}

// ---------------------------------------------------------------------------
// Numeric factorizations against dense and analytic references
// ---------------------------------------------------------------------------

typedef struct ref_case {
    const char *name;
    mat a;
    uint32_t kind;
    uint32_t order;
    int has_inertia;
    uint32_t npos, nneg;
    double logdet;
    int sign;
} ref_case;

static void run_ref_case(ref_case *c, uint32_t threads)
{
    bm_dss_symbolic *s = analyze(&c->a, c->kind, c->order);
    if (s == NULL) return;
    bm_dss_symbolic_info in;
    bm_dss_symbolic_get_info(s, &in);
    const uint32_t B = 2u, K = 3u, n = c->a.n;
    float *vals = (float *)malloc((size_t)B * c->a.nnz * 4u);
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t t = 0u; t < c->a.nnz; t++) vals[(size_t)b * c->a.nnz + t] = c->a.v[t] * (b ? 2.0f : 1.0f);
    }
    float *fac = (float *)malloc((size_t)B * in.factor_floats * 4u);
    int32_t *piv = in.piv_ints ? (int32_t *)malloc((size_t)B * in.piv_ints * 4u) : NULL;
    float det[4];
    uint32_t inert[6] = {0};
    bm_dss_info info;
    bm_status st = cpu_factor(c->kind, s, B, vals, fac, piv, det, inert, 0u, 0.0f, &info, threads);
    CHECK(st == BM_OK, "%s factor %d", c->name, (int)st);
    // Matrix 1 is 2 A: log|det| grows by n log 2.
    CHECK(fabs(det[0] - c->logdet) <= 2e-4 * fabs(c->logdet) + 1e-2 && (int)det[1] == c->sign,
          "%s logdet %.7g (%g) vs %.7g (%d)", c->name, det[0], det[1], c->logdet, c->sign);
    CHECK(fabs(det[2] - (c->logdet + n * log(2.0))) <= 2e-4 * fabs(c->logdet) + 1e-2,
          "%s logdet of 2A", c->name);
    CHECK(fabs(info.aux_value - det[0]) <= 1e-6 * fabs(det[0]) + 1e-6, "%s info logdet", c->name);
    if (c->has_inertia) {
        CHECK(inert[0] == c->npos && inert[1] == c->nneg && inert[2] == 0u,
              "%s inertia %u/%u/%u vs %u/%u", c->name, inert[0], inert[1], inert[2], c->npos,
              c->nneg);
        CHECK(info.n_pos == c->npos && info.n_neg == c->nneg, "%s info inertia", c->name);
    }
    rng64 r = {0x155000100ull + n};
    const size_t cols = (size_t)B * K * n;
    float *b = (float *)malloc(cols * 4u), *x = (float *)malloc(cols * 4u);
    for (size_t i = 0u; i < cols; i++) b[i] = (float)(2.0 * rng_unit(&r) - 1.0);
    double worst[2] = {0.0, 0.0};
    for (uint32_t rf = 0u; rf < 2u; rf++) {
        st = cpu_solve(c->kind, s, B, K, rf * 2u, fac, piv, vals, b, x, &info, threads);
        CHECK(st == BM_OK, "%s solve %d", c->name, (int)st);
        for (uint32_t q = 0u; q < B * K; q++) {
            mat ab = c->a;
            const double e = backward_error(&ab, vals + (size_t)(q / K) * c->a.nnz,
                                            x + (size_t)q * n, b + (size_t)q * n);
            if (!(e <= worst[rf])) worst[rf] = e;
        }
        if (rf == 1u) CHECK(info.aux_value < 1e-6, "%s refined residual %.3g", c->name, info.aux_value);
    }
    CHECK(worst[0] < 1e-5 && worst[1] < 1e-6, "%s backward error %.3g / %.3g", c->name, worst[0],
          worst[1]);
    // Triangular solves compose to the full solve in the factor's space.
    uint32_t *perm = (uint32_t *)malloc(n * 4u);
    bm_dss_symbolic_get_perm(s, perm, NULL);
    float *xs = (float *)malloc(n * 4u), *z = (float *)malloc(n * 4u), *w = (float *)malloc(n * 4u);
    float *pb = (float *)malloc(n * 4u);
    cpu_solve(c->kind, s, 1u, 1u, 0u, fac, piv, NULL, b, xs, NULL, threads);
    bm_dss_trsv_desc td = {1u, 1u, BM_DSS_TRSV_L, 0u, 0u};
    const bm_dss_params pr = {threads, 0u};
    if (c->kind != BM_DSS_KIND_SYM) {
        for (uint32_t i = 0u; i < n; i++) pb[i] = b[perm[i]];
        if (c->kind == BM_DSS_KIND_UNSYM) {
            for (uint32_t j = 0u; j < n; j++) {
                const uint32_t q = (uint32_t)piv[j];
                const float t = pb[j];
                pb[j] = pb[q];
                pb[q] = t;
            }
        }
        CHECK_OK(bm_cpu_dss_trsv_f32(s, &td, fac, piv, pb, z, &pr, NULL), "trsv L");
        td.op = c->kind == BM_DSS_KIND_SPD ? BM_DSS_TRSV_LT : BM_DSS_TRSV_U;
        CHECK_OK(bm_cpu_dss_trsv_f32(s, &td, fac, piv, z, w, &pr, NULL), "trsv 2");
        double md = 0.0, mx = 0.0;
        for (uint32_t i = 0u; i < n; i++) {
            md = fmax(md, fabs((double)w[i] - xs[perm[i]]));
            mx = fmax(mx, fabs((double)xs[i]));
        }
        CHECK(md <= 1e-5 * mx, "%s L then %s equals the solve: %.3g", c->name,
              c->kind == BM_DSS_KIND_SPD ? "L^T" : "U", md / mx);
    }
    for (uint32_t op = 0u; op < 3u; op++) {
        if ((op == BM_DSS_TRSV_U) != (c->kind == BM_DSS_KIND_UNSYM) && op != BM_DSS_TRSV_L) continue;
        td.op = op;
        td.refine = 2u;
        bm_dss_info ti;
        st = bm_cpu_dss_trsv_f32(s, &td, fac, piv, b, z, &pr, &ti);
        CHECK(st == BM_OK && ti.aux_value < 1e-6, "%s trsv op %u refined %.3g", c->name, op,
              ti.aux_value);
    }
    free(perm);
    free(xs);
    free(z);
    free(w);
    free(pb);
    free(b);
    free(x);
    free(vals);
    free(fac);
    free(piv);
    bm_dss_symbolic_free(s);
}

static void test_reference_factorizations(void)
{
    rng64 r = {0x155000020ull};
    ref_case cs[10];
    uint32_t nc = 0u;
    const char *on[] = {"amd", "nd", "rcm", "natural"};
    static char names[4][32];
    for (uint32_t o = 0u; o < 4u; o++) {
        snprintf(names[o], sizeof names[o], "spd2d-%s", on[o]);
        cs[nc] = (ref_case){names[o], grid2d_spd(14, &r, 1.0f), BM_DSS_KIND_SPD, o, 0, 0, 0, 0, 0};
        nc++;
    }
    cs[nc++] = (ref_case){"spd3d-nd", grid3d_spd(7, &r), BM_DSS_KIND_SPD, BM_DSS_ORDER_ND, 0, 0, 0, 0, 0};
    cs[nc++] = (ref_case){"helmholtz", helmholtz(16, 0.7f), BM_DSS_KIND_SYM, BM_DSS_ORDER_ND, 1, 0, 0, 0, 0};
    cs[nc++] = (ref_case){"kkt", kkt_saddle(14, 40), BM_DSS_KIND_SYM, BM_DSS_ORDER_AMD, 1, 196, 40, 0, 0};
    cs[nc++] = (ref_case){"convdiff-nd", convdiff(16, 0.4f), BM_DSS_KIND_UNSYM, BM_DSS_ORDER_ND, 0, 0, 0, 0, 0};
    cs[nc++] = (ref_case){"convdiff-amd", convdiff(15, 0.9f), BM_DSS_KIND_UNSYM, BM_DSS_ORDER_AMD, 0, 0, 0, 0, 0};
    for (uint32_t i = 0u; i < nc; i++) {
        double *D = to_dense(&cs[i].a, cs[i].a.v);
        dense_logdet(D, cs[i].a.n, &cs[i].logdet, &cs[i].sign);
        free(D);
    }
    // The Helmholtz inertia and determinant are known in closed form.
    double hl;
    int hs;
    helmholtz_exact(16, 0.7f, &cs[5].npos, &cs[5].nneg, &hl, &hs);
    CHECK(fabs(hl - cs[5].logdet) < 1e-6 * fabs(hl) && hs == cs[5].sign && cs[5].nneg > 0u,
          "closed-form Helmholtz spectrum");
    for (uint32_t th = 1u; th <= 10u; th += 9u) {
        for (uint32_t i = 0u; i < nc; i++) run_ref_case(&cs[i], th);
    }
    for (uint32_t i = 0u; i < nc; i++) mat_free(&cs[i].a);
}

// Scaled matrices keep their accuracy and statuses at the float extremes.
// Four or more right-hand sides solve with each row's values side by side:
// every column matches its one-column solve (the forward sweep bit for bit,
// with zero and nearly zero columns), and the result does not depend on the
// thread count.
static void test_multi_rhs_solves(void)
{
    rng64 r = {0x155000120ull};
    struct {
        const char *name;
        mat a;
        uint32_t kind;
    } cs[] = {
        {"multi-spd", grid3d_spd(9, &r), BM_DSS_KIND_SPD},
        {"multi-ldlt", kkt_saddle(14, 40), BM_DSS_KIND_SYM},
        {"multi-helmholtz", helmholtz(15, 2.9f), BM_DSS_KIND_SYM},
        {"multi-lu", convdiff(20, 0.5f), BM_DSS_KIND_UNSYM},
    };
    const uint32_t Ks[] = {4u, 7u, 16u, 37u}, ths[] = {1u, 3u, 0u}, KM = 37u;
    for (uint32_t c = 0u; c < 4u; c++) {
        const uint32_t n = cs[c].a.n, kind = cs[c].kind;
        bm_dss_symbolic *s = analyze(&cs[c].a, kind, BM_DSS_ORDER_ND);
        if (s == NULL) continue;
        bm_dss_symbolic_info in;
        bm_dss_symbolic_get_info(s, &in);
        float *fac = (float *)malloc(in.factor_floats * 4u);
        int32_t *piv = in.piv_ints ? (int32_t *)malloc(in.piv_ints * 4u) : NULL;
        CHECK_OK(cpu_factor(kind, s, 1u, cs[c].a.v, fac, piv, NULL, NULL, 0u, 0.0f, NULL, 0u),
                 "multi factor");
        const size_t all = (size_t)KM * n;
        float *b = (float *)malloc(all * 4u), *x1 = (float *)malloc(all * 4u);
        float *z1 = (float *)malloc(all * 4u), *w1 = (float *)malloc(all * 4u);
        float *xk[3], *zk[3], *wk[3];
        for (uint32_t t = 0u; t < 3u; t++) {
            xk[t] = (float *)malloc(all * 4u);
            zk[t] = (float *)malloc(all * 4u);
            wk[t] = (float *)malloc(all * 4u);
        }
        for (size_t i = 0u; i < all; i++) b[i] = (float)(2.0 * rng_unit(&r) - 1.0);
        memset(b + n, 0, (size_t)n * 4u);
        memset(b + 2u * n, 0, (size_t)n * 4u);
        b[2u * n + n / 2u] = 1.0f;
        const uint32_t op2 = kind == BM_DSS_KIND_UNSYM ? BM_DSS_TRSV_U : BM_DSS_TRSV_LT;
        const bm_dss_params p1 = {1u, 0u};
        for (uint32_t q = 0u; q < KM; q++) {
            const size_t o = (size_t)q * n;
            CHECK_OK(cpu_solve(kind, s, 1u, 1u, 0u, fac, piv, NULL, b + o, x1 + o, NULL, 1u),
                     "multi one-column solve");
            bm_dss_trsv_desc td = {1u, 1u, BM_DSS_TRSV_L, 0u, 0u};
            CHECK_OK(bm_cpu_dss_trsv_f32(s, &td, fac, piv, b + o, z1 + o, &p1, NULL), "multi trsv L");
            td.op = op2;
            CHECK_OK(bm_cpu_dss_trsv_f32(s, &td, fac, piv, b + o, w1 + o, &p1, NULL), "multi trsv 2");
        }
        for (uint32_t ki = 0u; ki < 4u; ki++) {
            const uint32_t K = Ks[ki];
            const size_t cnt = (size_t)K * n;
            for (uint32_t t = 0u; t < 3u; t++) {
                const bm_dss_params pr = {ths[t], 0u};
                CHECK_OK(cpu_solve(kind, s, 1u, K, 0u, fac, piv, NULL, b, xk[t], NULL, ths[t]),
                         "multi solve");
                bm_dss_trsv_desc td = {1u, K, BM_DSS_TRSV_L, 0u, 0u};
                CHECK_OK(bm_cpu_dss_trsv_f32(s, &td, fac, piv, b, zk[t], &pr, NULL), "multi L");
                td.op = op2;
                CHECK_OK(bm_cpu_dss_trsv_f32(s, &td, fac, piv, b, wk[t], &pr, NULL), "multi op2");
                if (t > 0u) {
                    CHECK(memcmp(xk[t], xk[0], cnt * 4u) == 0 && memcmp(zk[t], zk[0], cnt * 4u) == 0 &&
                              memcmp(wk[t], wk[0], cnt * 4u) == 0,
                          "%s K=%u threads %u vs 1 bitwise", cs[c].name, K, ths[t]);
                }
            }
            CHECK(memcmp(zk[0], z1, cnt * 4u) == 0, "%s K=%u forward sweep bitwise", cs[c].name, K);
            CHECK(max_rel_diff(x1, xk[0], cnt) < 1e-3 && max_rel_diff(w1, wk[0], cnt) < 1e-3,
                  "%s K=%u columns match: %.3g %.3g", cs[c].name, K, max_rel_diff(x1, xk[0], cnt),
                  max_rel_diff(w1, wk[0], cnt));
            double worst = 0.0;
            for (uint32_t q = 0u; q < K; q++) {
                const double e = backward_error(&cs[c].a, cs[c].a.v, xk[0] + (size_t)q * n, b + (size_t)q * n);
                if (!(e <= worst)) worst = e;
            }
            CHECK(worst < 1e-5, "%s K=%u backward error %.3g", cs[c].name, K, worst);
            CHECK(xk[0][n] == 0.0f && xk[0][2u * n - 1u] == 0.0f, "%s K=%u zero column", cs[c].name, K);
        }
        bm_dss_info info;
        CHECK_OK(cpu_solve(kind, s, 1u, 16u, 2u, fac, piv, cs[c].a.v, b, xk[0], &info, 0u), "multi refine");
        CHECK(info.aux_value < 1e-6, "%s refined residual %.3g", cs[c].name, info.aux_value);
        for (uint32_t t = 0u; t < 3u; t++) {
            free(xk[t]);
            free(zk[t]);
            free(wk[t]);
        }
        free(b);
        free(x1);
        free(z1);
        free(w1);
        free(fac);
        free(piv);
        bm_dss_symbolic_free(s);
        mat_free(&cs[c].a);
    }
}

static void test_extremes(void)
{
    const float scales[2] = {1e-35f, 1e35f};
    for (int k = 0; k < 2; k++) {
        rng64 r = {0x155000030ull};
        mat a = grid2d_spd(10, &r, scales[k]);
        bm_dss_symbolic *s = analyze(&a, BM_DSS_KIND_SPD, BM_DSS_ORDER_ND);
        bm_dss_symbolic_info in;
        bm_dss_symbolic_get_info(s, &in);
        float *fac = (float *)malloc(in.factor_floats * 4u);
        float det[2];
        bm_dss_info info;
        CHECK_OK(cpu_factor(BM_DSS_KIND_SPD, s, 1u, a.v, fac, NULL, det, NULL, 0u, 0.0f, &info, 0u),
                 "extreme factor");
        CHECK(isfinite(info.output_rms) && isfinite(info.output_peak) && isfinite(det[0]),
              "extreme %g summary finite", scales[k]);
        float *b = (float *)malloc(a.n * 4u), *x = (float *)malloc(a.n * 4u);
        for (uint32_t i = 0u; i < a.n; i++) b[i] = (float)(rng_unit(&r) - 0.5) * scales[k];
        CHECK_OK(cpu_solve(BM_DSS_KIND_SPD, s, 1u, 1u, 1u, fac, NULL, a.v, b, x, &info, 0u),
                 "extreme solve");
        const double e = backward_error(&a, a.v, x, b);
        CHECK(e < 1e-5, "extreme %g backward error %.3g", scales[k], e);
        free(fac);
        free(b);
        free(x);
        bm_dss_symbolic_free(s);
        mat_free(&a);
    }
}

// NONFINITE outranks RANGE across a batch, with and without info.
static void test_error_priority(void)
{
    rng64 r = {0x155000040ull};
    mat a = grid2d_spd(8, &r, 1.0f);
    bm_dss_symbolic *s = analyze(&a, BM_DSS_KIND_SPD, BM_DSS_ORDER_AMD);
    bm_dss_symbolic_info in;
    bm_dss_symbolic_get_info(s, &in);
    const uint32_t B = 3u;
    float *vals = (float *)malloc((size_t)B * a.nnz * 4u);
    for (uint32_t b = 0u; b < B; b++) memcpy(vals + (size_t)b * a.nnz, a.v, a.nnz * 4u);
    float *fac = (float *)malloc((size_t)B * in.factor_floats * 4u);
    bm_dss_info info;
    // Matrix 1 indefinite (RANGE), matrix 2 with a NaN (NONFINITE).
    for (uint32_t t = 0u; t < a.nnz; t++) vals[a.nnz + t] = -a.v[t];
    for (int with = 0; with < 2; with++) {
        CHECK(cpu_factor(0u, s, 2u, vals, fac, NULL, NULL, NULL, 0u, 0.0f, with ? &info : NULL, 0u) ==
                  BM_ERR_RANGE,
              "RANGE alone (info %d)", with);
    }
    vals[2u * a.nnz + 5u] = NAN;
    for (int with = 0; with < 2; with++) {
        for (uint32_t th = 1u; th <= 10u; th += 9u) {
            CHECK(cpu_factor(0u, s, B, vals, fac, NULL, NULL, NULL, 0u, 0.0f, with ? &info : NULL, th) ==
                      BM_ERR_NONFINITE,
                  "NONFINITE over RANGE (info %d, threads %u)", with, th);
        }
    }
    CHECK(cpu_factor(0u, s, 1u, a.v, fac, NULL, NULL, NULL, 0u, INFINITY, NULL, 0u) == BM_ERR_NONFINITE,
          "infinite shift");
    CHECK(cpu_factor(0u, s, 1u, a.v, fac, NULL, NULL, NULL, 0u, -100.0f, NULL, 0u) == BM_ERR_RANGE,
          "shift makes it indefinite");
    CHECK_OK(cpu_factor(0u, s, 1u, a.v, fac, NULL, NULL, NULL, 0u, 0.0f, NULL, 0u), "clean");
    float *b = (float *)calloc(a.n, 4u), *x = (float *)malloc(a.n * 4u);
    b[3] = NAN;
    CHECK(cpu_solve(0u, s, 1u, 1u, 0u, fac, NULL, NULL, b, x, NULL, 0u) == BM_ERR_NONFINITE,
          "NaN right-hand side");
    // LDL^T: a singular matrix is RANGE unless zero pivots are allowed. The
    // Laplacian of a path in natural order eliminates exactly: every pivot
    // is 1 until the last, which is exactly 0.
    builder hb = {0};
    for (uint32_t i = 0u; i < 36u; i++) {
        if (i > 0u) bld_add(&hb, i, i - 1u, -1.0f);
        bld_add(&hb, i, i, (i == 0u || i == 35u) ? 1.0f : 2.0f);
    }
    mat h = bld_done(&hb, 36u, 1);
    bm_dss_symbolic *sh = analyze(&h, BM_DSS_KIND_SYM, BM_DSS_ORDER_NATURAL);
    bm_dss_symbolic_info ih;
    bm_dss_symbolic_get_info(sh, &ih);
    float *fh = (float *)malloc(ih.factor_floats * 4u);
    int32_t *ph = (int32_t *)malloc(ih.piv_ints * 4u);
    uint32_t inert[3];
    float det[2];
    CHECK(cpu_factor(1u, sh, 1u, h.v, fh, ph, det, inert, 0u, 0.0f, NULL, 0u) == BM_ERR_RANGE,
          "singular Laplacian is RANGE");
    CHECK_OK(cpu_factor(1u, sh, 1u, h.v, fh, ph, det, inert, BM_DSS_FLAG_ALLOW_SINGULAR, 0.0f, NULL, 0u),
             "singular allowed");
    CHECK(inert[2] == 1u && inert[0] == h.n - 1u && det[1] == 0.0f && isinf(det[0]) && det[0] < 0.0f,
          "Laplacian inertia %u/%u/%u det %g sign %g", inert[0], inert[1], inert[2], det[0], det[1]);
    // LU: a zero column stays zero through elimination, so its pivot is
    // exactly zero whatever rows are swapped.
    mat u = convdiff(10, 0.5f);
    bm_dss_symbolic *su = analyze(&u, BM_DSS_KIND_UNSYM, BM_DSS_ORDER_ND);
    bm_dss_symbolic_info iu;
    bm_dss_symbolic_get_info(su, &iu);
    float *uv = (float *)malloc(2u * (size_t)u.nnz * 4u);
    memcpy(uv, u.v, u.nnz * 4u);
    memcpy(uv + u.nnz, u.v, u.nnz * 4u);
    for (uint32_t t = 0u; t < u.nnz; t++) {
        if (u.ci[t] == 37u) uv[u.nnz + t] = 0.0f;
    }
    float *fu = (float *)malloc(2u * iu.factor_floats * 4u);
    int32_t *pu = (int32_t *)malloc(2u * iu.piv_ints * 4u);
    for (int with = 0; with < 2; with++) {
        CHECK(cpu_factor(2u, su, 2u, uv, fu, pu, NULL, NULL, 0u, 0.0f, with ? &info : NULL, 0u) ==
                  BM_ERR_RANGE,
              "singular LU is RANGE (info %d)", with);
    }
    uv[3] = NAN;
    CHECK(cpu_factor(2u, su, 2u, uv, fu, pu, NULL, NULL, 0u, 0.0f, NULL, 0u) == BM_ERR_NONFINITE,
          "LU NONFINITE over RANGE");
    free(uv);
    free(fu);
    free(pu);
    bm_dss_symbolic_free(su);
    mat_free(&u);
    free(fh);
    free(ph);
    bm_dss_symbolic_free(sh);
    mat_free(&h);
    free(b);
    free(x);
    free(vals);
    free(fac);
    bm_dss_symbolic_free(s);
    mat_free(&a);
}

typedef struct tsan_job {
    const bm_dss_symbolic *s;
    const mat *a;
    int id;
    int ok;
} tsan_job;

static void *tsan_worker(void *p)
{
    tsan_job *j = (tsan_job *)p;
    bm_dss_symbolic_info in;
    bm_dss_symbolic_get_info(j->s, &in);
    float *fac = (float *)malloc(in.factor_floats * 4u);
    int32_t *piv = (int32_t *)malloc(in.piv_ints * 4u + 4u);
    float *b = (float *)malloc(j->a->n * 4u), *x = (float *)malloc(j->a->n * 4u);
    rng64 r = {0x155000050ull + (uint64_t)j->id};
    j->ok = 1;
    for (int it = 0; it < 6; it++) {
        for (uint32_t i = 0u; i < j->a->n; i++) b[i] = (float)(rng_unit(&r) - 0.5);
        bm_status st = cpu_factor(BM_DSS_KIND_SYM, j->s, 1u, j->a->v, fac, piv, NULL, NULL, 0u, 0.0f,
                                  NULL, 1u + (uint32_t)(j->id % 3));
        st = st == BM_OK ? cpu_solve(BM_DSS_KIND_SYM, j->s, 1u, 1u, 1u, fac, piv, j->a->v, b, x, NULL, 2u)
                         : st;
        if (st != BM_OK || backward_error(j->a, j->a->v, x, b) > 1e-6) j->ok = 0;
    }
    free(fac);
    free(piv);
    free(b);
    free(x);
    return NULL;
}

static void test_cpu_tsan_4thread(void)
{
    mat a = helmholtz(20, 0.5f);
    bm_dss_symbolic *s = analyze(&a, BM_DSS_KIND_SYM, BM_DSS_ORDER_ND);
    pthread_t th[4];
    tsan_job jobs[4];
    for (int i = 0; i < 4; i++) {
        jobs[i] = (tsan_job){s, &a, i, 0};
        pthread_create(&th[i], NULL, tsan_worker, &jobs[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(jobs[i].ok, "4-thread CPU worker %d", i);
    }
    bm_dss_symbolic_free(s);
    mat_free(&a);
}

// ---------------------------------------------------------------------------
// Metal and whole-machine engine
// ---------------------------------------------------------------------------

static id<MTLBuffer> shared_buf(id<MTLDevice> dev, size_t bytes, const void *init)
{
    if (bytes < 16u) bytes = 16u;
    id<MTLBuffer> b = [dev newBufferWithLength:bytes options:MTLResourceStorageModeShared];
    if (b != nil) {
        if (init != NULL) memcpy(b.contents, init, bytes);
        else memset(b.contents, 0, bytes);
    }
    return b;
}

static id<MTLBuffer> private_copy(id<MTLDevice> dev, id<MTLCommandQueue> q, const void *src,
                                  size_t bytes)
{
    if (bytes < 16u) bytes = 16u;
    id<MTLBuffer> st = shared_buf(dev, bytes, src);
    id<MTLBuffer> pv = [dev newBufferWithLength:bytes options:MTLResourceStorageModePrivate];
    id<MTLCommandBuffer> cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> bl = [cb blitCommandEncoder];
    [bl copyFromBuffer:st sourceOffset:0u toBuffer:pv destinationOffset:0u size:bytes];
    [bl endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    return pv;
}

#define CANARY 0xA5u
#define CANARY_PAD 256u

// [off4 canary bytes][payload][CANARY_PAD canary bytes]
static id<MTLBuffer> canary_buf(id<MTLDevice> dev, size_t off, size_t bytes, const void *init)
{
    id<MTLBuffer> b = [dev newBufferWithLength:off + bytes + CANARY_PAD
                                       options:MTLResourceStorageModeShared];
    memset(b.contents, CANARY, b.length);
    if (init != NULL) memcpy((uint8_t *)b.contents + off, init, bytes);
    return b;
}

static int canary_intact(id<MTLBuffer> b, size_t off, size_t bytes)
{
    const uint8_t *p = (const uint8_t *)b.contents;
    for (size_t i = 0u; i < off; i++) {
        if (p[i] != CANARY) return 0;
    }
    for (size_t i = off + bytes; i < b.length; i++) {
        if (p[i] != CANARY) return 0;
    }
    return 1;
}

static bm_gpu_dss *make_engine(id<MTLDevice> dev, id<MTLCommandQueue> q, bm_dss_mode mode)
{
    bm_gpu_dss *e = NULL;
    char msg[256] = {0};
    bm_status st = bm_gpu_dss_create((__bridge void *)dev, (__bridge void *)q, mode, &e, msg, sizeof msg);
    CHECK(st == BM_OK, "create mode %d: %d %s", (int)mode, (int)st, msg);
    return e;
}

typedef struct gcase {
    const char *name;
    mat a;
    uint32_t kind;
    uint32_t order;
    uint32_t B;
    uint32_t K;
} gcase;

static bm_status gpu_factor(bm_gpu_dss *e, uint32_t kind, const bm_dss_symbolic *s, uint32_t B,
                            id<MTLBuffer> v, id<MTLBuffer> f, id<MTLBuffer> p, id<MTLBuffer> d,
                            id<MTLBuffer> in, bm_dss_info *info)
{
    const bm_dss_factor_desc fd = {B, 0.0f, 0.0f, 0u};
    if (kind == BM_DSS_KIND_SPD) {
        return bm_gpu_dss_chol_factor_f32(e, s, &fd, (__bridge void *)v, (__bridge void *)f,
                                          (__bridge void *)d, NULL, info);
    }
    if (kind == BM_DSS_KIND_SYM) {
        return bm_gpu_dss_ldlt_factor_f32(e, s, &fd, (__bridge void *)v, (__bridge void *)f,
                                          (__bridge void *)p, (__bridge void *)d,
                                          (__bridge void *)in, NULL, info);
    }
    return bm_gpu_dss_lu_factor_f32(e, s, &fd, (__bridge void *)v, (__bridge void *)f,
                                    (__bridge void *)p, (__bridge void *)d, NULL, info);
}

static bm_status gpu_solve(bm_gpu_dss *e, uint32_t kind, const bm_dss_symbolic *s, uint32_t B,
                           uint32_t K, uint32_t refine, id<MTLBuffer> f, id<MTLBuffer> p,
                           id<MTLBuffer> v, id<MTLBuffer> b, id<MTLBuffer> x, bm_dss_info *info)
{
    const bm_dss_solve_desc sd = {B, K, refine, 0u};
    if (kind == BM_DSS_KIND_SPD) {
        return bm_gpu_dss_chol_solve_f32(e, s, &sd, (__bridge void *)f, (__bridge void *)v,
                                         (__bridge void *)b, (__bridge void *)x, NULL, info);
    }
    if (kind == BM_DSS_KIND_SYM) {
        return bm_gpu_dss_ldlt_solve_f32(e, s, &sd, (__bridge void *)f, (__bridge void *)p,
                                         (__bridge void *)v, (__bridge void *)b, (__bridge void *)x,
                                         NULL, info);
    }
    return bm_gpu_dss_lu_solve_f32(e, s, &sd, (__bridge void *)f, (__bridge void *)p,
                                   (__bridge void *)v, (__bridge void *)b, (__bridge void *)x, NULL,
                                   info);
}

// Every engine mode against the CPU: factor, determinant, inertia, pivots,
// refined and plain solves, and all triangular solves.
static void parity_case(id<MTLDevice> dev, id<MTLCommandQueue> q, gcase *c, bm_dss_mode mode,
                        float split)
{
    bm_gpu_dss *e = make_engine(dev, q, mode);
    if (e == NULL) return;
    if (split > 0.0f) CHECK_OK(bm_gpu_dss_set_split(e, split), "split");
    bm_dss_symbolic *s = analyze(&c->a, c->kind, c->order);
    bm_dss_symbolic_info in;
    bm_dss_symbolic_get_info(s, &in);
    const uint32_t B = c->B, K = c->K, n = c->a.n;
    const size_t nv = (size_t)B * c->a.nnz, nf = (size_t)B * in.factor_floats;
    const size_t np = (size_t)B * in.piv_ints, cols = (size_t)B * K * n;
    float *vals = (float *)malloc(nv * 4u);
    for (uint32_t b = 0u; b < B; b++) {
        for (uint32_t t = 0u; t < c->a.nnz; t++) vals[(size_t)b * c->a.nnz + t] = c->a.v[t] * (1.0f + 0.125f * b);
    }
    float *fc = (float *)malloc(nf * 4u);
    int32_t *pc = (int32_t *)malloc(np * 4u + 4u);
    float *dc = (float *)malloc((size_t)B * 8u);
    uint32_t *ic = (uint32_t *)malloc((size_t)B * 12u);
    bm_dss_info ci, gi;
    CHECK_OK(cpu_factor(c->kind, s, B, vals, fc, pc, dc, c->kind == 1u ? ic : NULL, 0u, 0.0f, &ci, 0u),
             "cpu factor");
    id<MTLBuffer> bv = shared_buf(dev, nv * 4u, vals), bf = shared_buf(dev, nf * 4u, NULL);
    id<MTLBuffer> bp = shared_buf(dev, np * 4u, NULL), bd = shared_buf(dev, (size_t)B * 8u, NULL);
    id<MTLBuffer> bi = shared_buf(dev, (size_t)B * 12u, NULL);
    bm_status st = gpu_factor(e, c->kind, s, B, bv, bf, bp, bd, bi, &gi);
    CHECK(st == BM_OK, "%s mode %d factor %d", c->name, (int)mode, (int)st);
    const float *gd = (const float *)bd.contents;
    double dd = 0.0;
    int signs = 1;
    for (uint32_t b = 0u; b < B; b++) {
        dd = fmax(dd, fabs((double)gd[2u * b] - dc[2u * b]) / (fabs((double)dc[2u * b]) + 1.0));
        signs &= gd[2u * b + 1u] == dc[2u * b + 1u];
    }
    // The determinant, the inertia and the solutions do not depend on the
    // pivots. The pivots themselves (and with them the diagonal's RMS) can
    // differ where a different summation order turns a near tie, so they
    // are compared only between paths that share the CPU's arithmetic.
    CHECK(dd < 1e-4 && signs, "%s mode %d determinants %.3g", c->name, (int)mode, dd);
    const int same_piv = np == 0u || memcmp(pc, bp.contents, np * 4u) == 0;
    if (mode == BM_DSS_CPU) CHECK(same_piv, "%s mode %d pivots", c->name, (int)mode);
    if (c->kind == BM_DSS_KIND_SYM) {
        CHECK(memcmp(ic, bi.contents, (size_t)B * 12u) == 0, "%s mode %d inertia", c->name, (int)mode);
        CHECK(gi.n_pos == ci.n_pos && gi.n_neg == ci.n_neg, "%s mode %d info inertia", c->name,
              (int)mode);
    }
    CHECK(fabs(gi.aux_value - ci.aux_value) <= 1e-4 * (fabs(ci.aux_value) + 1.0),
          "%s mode %d info aux %.7g/%.7g", c->name, (int)mode, gi.aux_value, ci.aux_value);
    if (same_piv) {
        CHECK(fabs(gi.output_rms - ci.output_rms) <= 1e-4 * ci.output_rms,
              "%s mode %d info rms %.7g/%.7g", c->name, (int)mode, gi.output_rms, ci.output_rms);
    }
    CHECK(gi.gpu_items + gi.cpu_items >= 1u, "%s items", c->name);
    // Solves on the GPU's factor; the CPU solve on the CPU's factor is the
    // reference.
    rng64 r = {0x155000200ull + n};
    float *b = (float *)malloc(cols * 4u), *xc = (float *)malloc(cols * 4u);
    for (size_t i = 0u; i < cols; i++) b[i] = (float)(2.0 * rng_unit(&r) - 1.0);
    id<MTLBuffer> bb = shared_buf(dev, cols * 4u, b), bx = shared_buf(dev, cols * 4u, NULL);
    for (uint32_t rf = 0u; rf < 2u; rf++) {
        CHECK_OK(cpu_solve(c->kind, s, B, K, rf * 2u, fc, pc, vals, b, xc, &ci, 0u), "cpu solve");
        st = gpu_solve(e, c->kind, s, B, K, rf * 2u, bf, bp, bv, bb, bx, &gi);
        CHECK(st == BM_OK, "%s mode %d solve %d", c->name, (int)mode, (int)st);
        const double d = max_rel_diff(xc, (const float *)bx.contents, cols);
        CHECK(d < (rf ? 1e-5 : 2e-3), "%s mode %d solve refine %u diff %.3g", c->name, (int)mode,
              rf * 2u, d);
        if (rf) {
            CHECK(gi.aux_value < 1e-5 && fabs(gi.output_rms - ci.output_rms) <= 1e-4 * ci.output_rms,
                  "%s mode %d refined info aux %.3g rms %.7g/%.7g", c->name, (int)mode, gi.aux_value,
                  gi.output_rms, ci.output_rms);
            CHECK(gi.gpu_items + gi.cpu_items == B * K, "%s mode %d solve items %u+%u", c->name,
                  (int)mode, gi.gpu_items, gi.cpu_items);
        }
    }
    for (uint32_t op = 0u; op < 3u; op++) {
        if (op == BM_DSS_TRSV_U && c->kind != BM_DSS_KIND_UNSYM) continue;
        if (op == BM_DSS_TRSV_LT && c->kind == BM_DSS_KIND_UNSYM) continue;
        for (uint32_t rf = 0u; rf < 2u; rf++) {
            for (uint32_t fl = 0u; fl <= (c->kind == BM_DSS_KIND_SYM ? 0u : BM_DSS_FLAG_UNIT_DIAG);
                 fl += BM_DSS_FLAG_UNIT_DIAG) {
                const bm_dss_trsv_desc td = {B, K, op, rf * 2u, fl};
                CHECK_OK(bm_cpu_dss_trsv_f32(s, &td, bf.contents, np ? bp.contents : NULL, b, xc, NULL, &ci),
                         "cpu trsv");
                st = bm_gpu_dss_trsv_f32(e, s, &td, (__bridge void *)bf, np ? (__bridge void *)bp : NULL,
                                         (__bridge void *)bb, (__bridge void *)bx, NULL, &gi);
                CHECK(st == BM_OK, "%s mode %d trsv %u %d", c->name, (int)mode, op, (int)st);
                const double d = max_rel_diff(xc, (const float *)bx.contents, cols);
                CHECK(d < (rf ? 1e-5 : 2e-3), "%s mode %d trsv op %u flags %u refine %u diff %.3g",
                      c->name, (int)mode, op, fl, rf * 2u, d);
                if (rf && fl == 0u) {
                    CHECK(gi.aux_value < 1e-5, "%s mode %d trsv op %u refined %.3g", c->name,
                          (int)mode, op, gi.aux_value);
                }
            }
        }
    }
    free(b);
    free(xc);
    free(vals);
    free(fc);
    free(pc);
    free(dc);
    free(ic);
    bm_dss_symbolic_free(s);
    bm_gpu_dss_free(e);
}

static void test_gpu_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    rng64 r = {0x155000060ull};
    gcase cs[] = {
        {"spd2d-b3", grid2d_spd(24, &r, 1.0f), BM_DSS_KIND_SPD, BM_DSS_ORDER_ND, 3u, 4u},
        {"spd3d", grid3d_spd(12, &r), BM_DSS_KIND_SPD, BM_DSS_ORDER_ND, 1u, 8u},
        {"spd2d-amd", grid2d_spd(40, &r, 1.0f), BM_DSS_KIND_SPD, BM_DSS_ORDER_AMD, 1u, 2u},
        {"helmholtz", helmholtz(30, 0.6f), BM_DSS_KIND_SYM, BM_DSS_ORDER_ND, 2u, 3u},
        {"kkt", kkt_saddle(18, 50), BM_DSS_KIND_SYM, BM_DSS_ORDER_ND, 1u, 5u},
        {"convdiff", convdiff(32, 0.5f), BM_DSS_KIND_UNSYM, BM_DSS_ORDER_ND, 2u, 3u},
        {"convdiff-rcm", convdiff(20, 0.8f), BM_DSS_KIND_UNSYM, BM_DSS_ORDER_RCM, 1u, 1u},
        {"spd-b40", grid2d_spd(6, &r, 1.0f), BM_DSS_KIND_SPD, BM_DSS_ORDER_AMD, 40u, 2u},
    };
    const uint32_t nc = sizeof cs / sizeof cs[0];
    const bm_dss_mode modes[4] = {BM_DSS_GPU, BM_DSS_AUTO, BM_DSS_CPU, BM_DSS_HETERO};
    for (uint32_t i = 0u; i < nc; i++) {
        for (int m = 0; m < 4; m++) parity_case(dev, q, &cs[i], modes[m], 0.0f);
    }
    for (uint32_t i = 0u; i < nc; i++) mat_free(&cs[i].a);
}

// CPU and HETERO refuse private buffers in every slot; GPU and AUTO take
// them.
static void test_gpu_private_matrix(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_dss *eg = make_engine(dev, q, BM_DSS_GPU), *ea = make_engine(dev, q, BM_DSS_AUTO);
    bm_gpu_dss *ec = make_engine(dev, q, BM_DSS_CPU), *eh = make_engine(dev, q, BM_DSS_HETERO);
    mat a = helmholtz(8, 0.5f);
    bm_dss_symbolic *s = analyze(&a, BM_DSS_KIND_SYM, BM_DSS_ORDER_AMD);
    bm_dss_symbolic_info in;
    bm_dss_symbolic_get_info(s, &in);
    float *fac = (float *)malloc(in.factor_floats * 4u);
    int32_t *piv = (int32_t *)malloc(in.piv_ints * 4u);
    CHECK_OK(cpu_factor(1u, s, 1u, a.v, fac, piv, NULL, NULL, 0u, 0.0f, NULL, 0u), "factor");
    float *b = (float *)malloc(a.n * 4u);
    for (uint32_t i = 0u; i < a.n; i++) b[i] = (float)i / (float)a.n - 0.5f;
    const size_t fsz[5] = {a.nnz * 4u, in.factor_floats * 4u, in.piv_ints * 4u, 8u, 12u};
    const void *fin[5] = {a.v, NULL, NULL, NULL, NULL};
    for (int slot = 0; slot < 5; slot++) {
        id<MTLBuffer> u[5];
        for (int j = 0; j < 5; j++) {
            u[j] = j == slot ? private_copy(dev, q, fin[j], fsz[j]) : shared_buf(dev, fsz[j], fin[j]);
        }
        bm_gpu_dss *es[4] = {ec, eh, eg, ea};
        for (int k = 0; k < 4; k++) {
            const bm_status st = gpu_factor(es[k], 1u, s, 1u, u[0], u[1], u[2], u[3], u[4], NULL);
            if (k < 2) {
                CHECK(st == BM_ERR_ARG, "factor engine %d rejects private slot %d: %d", k, slot, (int)st);
            } else {
                CHECK(st == BM_OK, "factor engine %d takes private slot %d: %d", k, slot, (int)st);
            }
        }
    }
    const size_t ssz[5] = {in.factor_floats * 4u, in.piv_ints * 4u, a.nnz * 4u, a.n * 4u, a.n * 4u};
    const void *sin[5] = {fac, piv, a.v, b, NULL};
    for (int slot = 0; slot < 5; slot++) {
        id<MTLBuffer> u[5];
        for (int j = 0; j < 5; j++) {
            u[j] = j == slot ? private_copy(dev, q, sin[j], ssz[j]) : shared_buf(dev, ssz[j], sin[j]);
        }
        bm_gpu_dss *es[4] = {ec, eh, eg, ea};
        for (int k = 0; k < 4; k++) {
            bm_status st = gpu_solve(es[k], 1u, s, 1u, 1u, 1u, u[0], u[1], u[2], u[3], u[4], NULL);
            const bm_dss_trsv_desc td = {1u, 1u, BM_DSS_TRSV_LT, 1u, 0u};
            const bm_status st2 =
                slot == 2 ? (k < 2 ? BM_ERR_ARG : BM_OK)
                          : bm_gpu_dss_trsv_f32(es[k], s, &td, (__bridge void *)u[0], (__bridge void *)u[1],
                                                (__bridge void *)u[3], (__bridge void *)u[4], NULL, NULL);
            if (k < 2) {
                CHECK(st == BM_ERR_ARG && st2 == BM_ERR_ARG, "solve engine %d rejects private slot %d: %d/%d",
                      k, slot, (int)st, (int)st2);
            } else {
                CHECK(st == BM_OK && st2 == BM_OK, "solve engine %d takes private slot %d: %d/%d", k,
                      slot, (int)st, (int)st2);
            }
        }
    }
    free(fac);
    free(piv);
    free(b);
    bm_dss_symbolic_free(s);
    mat_free(&a);
    bm_gpu_dss_free(eg);
    bm_gpu_dss_free(ea);
    bm_gpu_dss_free(ec);
    bm_gpu_dss_free(eh);
}

// NONFINITE outranks RANGE on every path and every encoder, whether or not
// info is asked for; argument errors come before any work.
static void test_gpu_error_priority(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    rng64 r = {0x155000070ull};
    mat a = grid2d_spd(10, &r, 1.0f);
    bm_dss_symbolic *s = analyze(&a, BM_DSS_KIND_SPD, BM_DSS_ORDER_ND);
    bm_dss_symbolic_info in;
    bm_dss_symbolic_get_info(s, &in);
    const uint32_t B = 4u;
    float *vals = (float *)malloc((size_t)B * a.nnz * 4u);
    for (uint32_t b = 0u; b < B; b++) memcpy(vals + (size_t)b * a.nnz, a.v, a.nnz * 4u);
    for (uint32_t t = 0u; t < a.nnz; t++) vals[a.nnz + t] = -a.v[t];
    float *both = (float *)malloc((size_t)B * a.nnz * 4u);
    memcpy(both, vals, (size_t)B * a.nnz * 4u);
    both[3u * a.nnz + 7u] = NAN;
    id<MTLBuffer> vr = shared_buf(dev, (size_t)B * a.nnz * 4u, vals);
    id<MTLBuffer> vb = shared_buf(dev, (size_t)B * a.nnz * 4u, both);
    id<MTLBuffer> vbp = private_copy(dev, q, both, (size_t)B * a.nnz * 4u);
    id<MTLBuffer> f = shared_buf(dev, (size_t)B * in.factor_floats * 4u, NULL);
    // A zero column makes the second LU matrix exactly singular.
    mat u = convdiff(10, 0.5f);
    bm_dss_symbolic *su = analyze(&u, BM_DSS_KIND_UNSYM, BM_DSS_ORDER_ND);
    bm_dss_symbolic_info iu;
    bm_dss_symbolic_get_info(su, &iu);
    id<MTLBuffer> uvb = shared_buf(dev, 2u * (size_t)u.nnz * 4u, NULL);
    float *uv = (float *)uvb.contents;
    memcpy(uv, u.v, u.nnz * 4u);
    memcpy(uv + u.nnz, u.v, u.nnz * 4u);
    for (uint32_t t = 0u; t < u.nnz; t++) {
        if (u.ci[t] == 37u) uv[u.nnz + t] = 0.0f;
    }
    id<MTLBuffer> fu = shared_buf(dev, 2u * iu.factor_floats * 4u, NULL);
    id<MTLBuffer> pu = shared_buf(dev, 2u * iu.piv_ints * 4u, NULL);
    const bm_dss_mode modes[4] = {BM_DSS_GPU, BM_DSS_AUTO, BM_DSS_CPU, BM_DSS_HETERO};
    for (int m = 0; m < 4; m++) {
        bm_gpu_dss *e = make_engine(dev, q, modes[m]);
        for (int with = 0; with < 2; with++) {
            bm_dss_info ui;
            CHECK(gpu_factor(e, 2u, su, 2u, uvb, fu, pu, nil, nil, with ? &ui : NULL) == BM_ERR_RANGE,
                  "mode %d singular LU (info %d)", (int)modes[m], with);
        }
        for (int with = 0; with < 2; with++) {
            bm_dss_info info;
            CHECK(gpu_factor(e, 0u, s, B, vr, f, nil, nil, nil, with ? &info : NULL) == BM_ERR_RANGE,
                  "mode %d RANGE (info %d)", (int)modes[m], with);
            CHECK(gpu_factor(e, 0u, s, B, vb, f, nil, nil, nil, with ? &info : NULL) == BM_ERR_NONFINITE,
                  "mode %d NONFINITE over RANGE (info %d)", (int)modes[m], with);
            if (modes[m] == BM_DSS_GPU || modes[m] == BM_DSS_AUTO) {
                CHECK(gpu_factor(e, 0u, s, B, vbp, f, nil, nil, nil, with ? &info : NULL) ==
                          BM_ERR_NONFINITE,
                      "mode %d private NONFINITE (info %d)", (int)modes[m], with);
            }
        }
        if (modes[m] == BM_DSS_HETERO) {
            for (int k = 0; k < 2; k++) {
                CHECK_OK(bm_gpu_dss_set_split(e, k ? 0.99f : 0.01f), "split");
                CHECK(gpu_factor(e, 0u, s, B, vb, f, nil, nil, nil, NULL) == BM_ERR_NONFINITE,
                      "HETERO split %d NONFINITE", k);
                CHECK(gpu_factor(e, 0u, s, 1u, vr, f, nil, nil, nil, NULL) == BM_OK, "HETERO B=1 ok");
            }
        }
        // Argument errors.
        const bm_dss_factor_desc fd = {B, 0.0f, 0.0f, 0u};
        CHECK(bm_gpu_dss_chol_factor_f32(e, s, &fd, NULL, (__bridge void *)f, NULL, NULL, NULL) ==
                  BM_ERR_ARG,
              "null values");
        id<MTLBuffer> small = shared_buf(dev, 64u, NULL);
        CHECK(bm_gpu_dss_chol_factor_f32(e, s, &fd, (__bridge void *)vr, (__bridge void *)small, NULL,
                                         NULL, NULL) == BM_ERR_ARG,
              "factor buffer too small");
        CHECK(bm_gpu_dss_chol_factor_f32(e, s, &fd, (__bridge void *)vr, (__bridge void *)vr, NULL,
                                         NULL, NULL) == BM_ERR_ARG,
              "factor overlaps values");
        bm_gpu_dss_free(e);
    }
    // Encoders write the same statuses into the summary.
    bm_gpu_dss *e = make_engine(dev, q, BM_DSS_GPU);
    id<MTLBuffer> sm = shared_buf(dev, 64u, NULL);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    const bm_dss_factor_desc fd = {B, 0.0f, 0.0f, 0u};
    CHECK_OK(bm_gpu_dss_chol_factor_f32_encode(e, (__bridge void *)cb, s, &fd, (__bridge void *)vr, 0u,
                                               (__bridge void *)f, 0u, NULL, 0u, (__bridge void *)sm, 0u,
                                               NULL),
             "encode RANGE");
    CHECK_OK(bm_gpu_dss_chol_factor_f32_encode(e, (__bridge void *)cb, s, &fd, (__bridge void *)vb, 0u,
                                               (__bridge void *)f, 0u, NULL, 0u, (__bridge void *)sm, 16u,
                                               NULL),
             "encode NONFINITE");
    [cb commit];
    [cb waitUntilCompleted];
    const float *sv = (const float *)sm.contents;
    CHECK(sv[3] == 2.0f && sv[7] == 1.0f, "summary status %g %g", sv[3], sv[7]);
    CHECK(bm_gpu_dss_chol_factor_f32_encode(e, NULL, s, &fd, (__bridge void *)vr, 0u, (__bridge void *)f,
                                            0u, NULL, 0u, NULL, 0u, NULL) == BM_ERR_ARG,
          "encode needs a command buffer");
    CHECK(bm_gpu_dss_set_split(e, -0.1f) == BM_ERR_ARG && bm_gpu_dss_set_split(e, 1.0f) == BM_ERR_ARG &&
              bm_gpu_dss_set_split(e, NAN) == BM_ERR_ARG && bm_gpu_dss_set_split(NULL, 0.5f) == BM_ERR_ARG,
          "split arguments");
    bm_gpu_dss_free(e);
    bm_gpu_dss_free(NULL);
    bm_gpu_dss *bad = NULL;
    CHECK(bm_gpu_dss_create(NULL, NULL, (bm_dss_mode)7, &bad, NULL, 0) == BM_ERR_ARG, "create mode");
    CHECK(bm_gpu_dss_create(NULL, NULL, BM_DSS_GPU, NULL, NULL, 0) == BM_ERR_ARG, "create out");
    free(vals);
    free(both);
    bm_dss_symbolic_free(su);
    mat_free(&u);
    bm_dss_symbolic_free(s);
    mat_free(&a);
}

// One command buffer: factor, solve with refinement and triangular solves
// of all three kinds, every buffer at a 4-byte offset inside 0xA5 guards.
static void test_single_cb_encode_canaries(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_dss *e = make_engine(dev, q, BM_DSS_GPU);
    const size_t off4 = 4u;
    rng64 r = {0x155000080ull};
    mat ms[3] = {grid2d_spd(20, &r, 1.0f), kkt_saddle(12, 30), convdiff(18, 0.6f)};
    id<MTLCommandBuffer> cb = [q commandBuffer];
    struct {
        bm_dss_symbolic *s;
        bm_dss_symbolic_info in;
        id<MTLBuffer> v, f, p, d, i, b, x, t, sf, ss, st;
        size_t vb, fb, pb, cb;
        float *ref_x, *ref_t;
        float ref_det[2];
    } k[3];
    const uint32_t K = 3u;
    for (uint32_t c = 0u; c < 3u; c++) {
        mat *a = &ms[c];
        k[c].s = analyze(a, c, BM_DSS_ORDER_ND);
        bm_dss_symbolic_get_info(k[c].s, &k[c].in);
        k[c].vb = a->nnz * 4u;
        k[c].fb = k[c].in.factor_floats * 4u;
        k[c].pb = k[c].in.piv_ints * 4u;
        k[c].cb = (size_t)K * a->n * 4u;
        float *b = (float *)malloc(k[c].cb);
        for (size_t i = 0u; i < k[c].cb / 4u; i++) b[i] = (float)(rng_unit(&r) - 0.5);
        k[c].v = canary_buf(dev, off4, k[c].vb, a->v);
        k[c].f = canary_buf(dev, off4, k[c].fb, NULL);
        k[c].p = canary_buf(dev, off4, k[c].pb, NULL);
        k[c].d = canary_buf(dev, off4, 8u, NULL);
        k[c].i = canary_buf(dev, off4, 12u, NULL);
        k[c].b = canary_buf(dev, off4, k[c].cb, b);
        k[c].x = canary_buf(dev, off4, k[c].cb, NULL);
        k[c].t = canary_buf(dev, off4, k[c].cb, NULL);
        k[c].sf = canary_buf(dev, off4, 16u, NULL);
        k[c].ss = canary_buf(dev, off4, 16u, NULL);
        k[c].st = canary_buf(dev, off4, 16u, NULL);
        // References on the CPU.
        float *fac = (float *)malloc(k[c].fb);
        int32_t *piv = (int32_t *)malloc(k[c].pb + 4u);
        k[c].ref_x = (float *)malloc(k[c].cb);
        k[c].ref_t = (float *)malloc(k[c].cb);
        CHECK_OK(cpu_factor(c, k[c].s, 1u, a->v, fac, piv, k[c].ref_det, NULL, 0u, 0.0f, NULL, 0u), "ref factor");
        CHECK_OK(cpu_solve(c, k[c].s, 1u, K, 1u, fac, piv, a->v, b, k[c].ref_x, NULL, 0u), "ref solve");
        const bm_dss_trsv_desc td = {1u, K, c == 2u ? BM_DSS_TRSV_U : BM_DSS_TRSV_LT, 1u, 0u};
        CHECK_OK(bm_cpu_dss_trsv_f32(k[c].s, &td, fac, piv, b, k[c].ref_t, NULL, NULL), "ref trsv");
        free(fac);
        free(piv);
        free(b);
        const bm_dss_factor_desc fd = {1u, 0.0f, 0.0f, 0u};
        const bm_dss_solve_desc sd = {1u, K, 1u, 0u};
        bm_status st;
        void *CB = (__bridge void *)cb;
        if (c == 0u) {
            st = bm_gpu_dss_chol_factor_f32_encode(e, CB, k[c].s, &fd, (__bridge void *)k[c].v, off4,
                                                   (__bridge void *)k[c].f, off4, (__bridge void *)k[c].d,
                                                   off4, (__bridge void *)k[c].sf, off4, NULL);
            CHECK_OK(st, "chol factor encode");
            st = bm_gpu_dss_chol_solve_f32_encode(e, CB, k[c].s, &sd, (__bridge void *)k[c].f, off4,
                                                  (__bridge void *)k[c].v, off4, (__bridge void *)k[c].b,
                                                  off4, (__bridge void *)k[c].x, off4,
                                                  (__bridge void *)k[c].ss, off4, NULL);
            CHECK_OK(st, "chol solve encode");
        } else if (c == 1u) {
            st = bm_gpu_dss_ldlt_factor_f32_encode(e, CB, k[c].s, &fd, (__bridge void *)k[c].v, off4,
                                                   (__bridge void *)k[c].f, off4, (__bridge void *)k[c].p,
                                                   off4, (__bridge void *)k[c].d, off4,
                                                   (__bridge void *)k[c].i, off4, (__bridge void *)k[c].sf,
                                                   off4, NULL);
            CHECK_OK(st, "ldlt factor encode");
            st = bm_gpu_dss_ldlt_solve_f32_encode(e, CB, k[c].s, &sd, (__bridge void *)k[c].f, off4,
                                                  (__bridge void *)k[c].p, off4, (__bridge void *)k[c].v,
                                                  off4, (__bridge void *)k[c].b, off4,
                                                  (__bridge void *)k[c].x, off4, (__bridge void *)k[c].ss,
                                                  off4, NULL);
            CHECK_OK(st, "ldlt solve encode");
        } else {
            st = bm_gpu_dss_lu_factor_f32_encode(e, CB, k[c].s, &fd, (__bridge void *)k[c].v, off4,
                                                 (__bridge void *)k[c].f, off4, (__bridge void *)k[c].p,
                                                 off4, (__bridge void *)k[c].d, off4,
                                                 (__bridge void *)k[c].sf, off4, NULL);
            CHECK_OK(st, "lu factor encode");
            st = bm_gpu_dss_lu_solve_f32_encode(e, CB, k[c].s, &sd, (__bridge void *)k[c].f, off4,
                                                (__bridge void *)k[c].p, off4, (__bridge void *)k[c].v,
                                                off4, (__bridge void *)k[c].b, off4,
                                                (__bridge void *)k[c].x, off4, (__bridge void *)k[c].ss,
                                                off4, NULL);
            CHECK_OK(st, "lu solve encode");
        }
        st = bm_gpu_dss_trsv_f32_encode(e, CB, k[c].s, &td, (__bridge void *)k[c].f, off4,
                                        c ? (__bridge void *)k[c].p : NULL, off4, (__bridge void *)k[c].b,
                                        off4, (__bridge void *)k[c].t, off4, (__bridge void *)k[c].st, off4,
                                        NULL);
        CHECK_OK(st, "trsv encode");
    }
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(cb.status == MTLCommandBufferStatusCompleted, "command buffer");
    for (uint32_t c = 0u; c < 3u; c++) {
        const uint8_t *base = (const uint8_t *)k[c].x.contents + off4;
        const double dx = max_rel_diff(k[c].ref_x, (const float *)base, k[c].cb / 4u);
        const double dt = max_rel_diff(k[c].ref_t, (const float *)((const uint8_t *)k[c].t.contents + off4),
                                       k[c].cb / 4u);
        const float *det = (const float *)((const uint8_t *)k[c].d.contents + off4);
        const float *sf = (const float *)((const uint8_t *)k[c].sf.contents + off4);
        const float *ss = (const float *)((const uint8_t *)k[c].ss.contents + off4);
        CHECK(dx < 1e-5 && dt < 1e-5, "kind %u chained solve %.3g trsv %.3g", c, dx, dt);
        CHECK(fabs(det[0] - k[c].ref_det[0]) < 1e-4 * fabs(k[c].ref_det[0]) && det[1] == k[c].ref_det[1],
              "kind %u chained determinant", c);
        CHECK(sf[3] == 0.0f && ss[3] == 0.0f && ss[2] < 1e-5f && fabs(sf[2] - det[0]) < 1e-3f,
              "kind %u summaries %g %g %g", c, sf[3], ss[3], ss[2]);
        int ok = canary_intact(k[c].v, off4, k[c].vb) && canary_intact(k[c].f, off4, k[c].fb) &&
                 canary_intact(k[c].d, off4, 8u) && canary_intact(k[c].b, off4, k[c].cb) &&
                 canary_intact(k[c].x, off4, k[c].cb) && canary_intact(k[c].t, off4, k[c].cb) &&
                 canary_intact(k[c].sf, off4, 16u) && canary_intact(k[c].ss, off4, 16u) &&
                 canary_intact(k[c].st, off4, 16u);
        if (c > 0u) ok &= canary_intact(k[c].p, off4, k[c].pb);
        ok &= canary_intact(k[c].i, off4, c == 1u ? 12u : 0u);
        CHECK(ok, "kind %u 0xA5 guards intact", c);
        free(k[c].ref_x);
        free(k[c].ref_t);
        bm_dss_symbolic_free(k[c].s);
        mat_free(&ms[c]);
    }
    bm_gpu_dss_free(e);
}

// Fixed extreme splits by batch, by subtrees and by right-hand sides, then
// 66 calibrated calls through a recalibration.
static void test_hetero_splits_and_recal(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    rng64 r = {0x155000090ull};
    gcase cs[] = {
        {"hetero-batch", grid2d_spd(16, &r, 1.0f), BM_DSS_KIND_SPD, BM_DSS_ORDER_ND, 8u, 2u},
        {"hetero-tree-spd", grid3d_spd(14, &r), BM_DSS_KIND_SPD, BM_DSS_ORDER_ND, 1u, 64u},
        {"hetero-tree-ldlt", kkt_saddle(26, 90), BM_DSS_KIND_SYM, BM_DSS_ORDER_ND, 1u, 33u},
        {"hetero-tree-lu", convdiff(48, 0.5f), BM_DSS_KIND_UNSYM, BM_DSS_ORDER_ND, 1u, 40u},
    };
    const float fr[2] = {0.01f, 0.99f};
    for (uint32_t i = 0u; i < 4u; i++) {
        for (int f = 0; f < 2; f++) parity_case(dev, q, &cs[i], BM_DSS_HETERO, fr[f]);
    }
    // Calibrated: 66 calls with info only on the last.
    bm_gpu_dss *e = make_engine(dev, q, BM_DSS_HETERO);
    gcase *c = &cs[1];
    bm_dss_symbolic *s = analyze(&c->a, c->kind, c->order);
    bm_dss_symbolic_info in;
    bm_dss_symbolic_get_info(s, &in);
    float *fc = (float *)malloc(in.factor_floats * 4u);
    float det[2];
    CHECK_OK(cpu_factor(0u, s, 1u, c->a.v, fc, NULL, det, NULL, 0u, 0.0f, NULL, 0u), "ref");
    id<MTLBuffer> bv = shared_buf(dev, c->a.nnz * 4u, c->a.v);
    id<MTLBuffer> bf = shared_buf(dev, in.factor_floats * 4u, NULL), bd = shared_buf(dev, 8u, NULL);
    const size_t cols = (size_t)c->K * c->a.n;
    float *b = (float *)malloc(cols * 4u), *xc = (float *)malloc(cols * 4u);
    for (size_t i = 0u; i < cols; i++) b[i] = (float)(rng_unit(&r) - 0.5);
    CHECK_OK(cpu_solve(0u, s, 1u, c->K, 0u, fc, NULL, NULL, b, xc, NULL, 0u), "ref solve");
    id<MTLBuffer> bb = shared_buf(dev, cols * 4u, b), bx = shared_buf(dev, cols * 4u, NULL);
    for (int call = 0; call < 66; call++) {
        bm_dss_info info;
        CHECK_OK(gpu_factor(e, 0u, s, 1u, bv, bf, nil, bd, nil, call == 65 ? &info : NULL), "recal factor");
        CHECK_OK(gpu_solve(e, 0u, s, 1u, c->K, 0u, bf, nil, nil, bb, bx, call == 65 ? &info : NULL),
                 "recal solve");
        // The timed configurations (CPU alone, split, GPU alone) all agree.
        CHECK(max_rel_diff(xc, (const float *)bx.contents, cols) < 2e-3, "call %d solve parity", call);
        if (call == 65) {
            const float *gd = (const float *)bd.contents;
            CHECK(fabs(gd[0] - det[0]) < 1e-4 * fabs(det[0]) &&
                      max_rel_diff(xc, (const float *)bx.contents, cols) < 2e-3 &&
                      info.gpu_items + info.cpu_items == c->K,
                  "call 66 parity gpu=%u cpu=%u", info.gpu_items, info.cpu_items);
        }
    }
    // A batch times the same three configurations, and each gives the CPU's
    // determinants.
    gcase *cg = &cs[0];
    bm_dss_symbolic *sg = analyze(&cg->a, cg->kind, cg->order);
    bm_dss_symbolic_info ig;
    bm_dss_symbolic_get_info(sg, &ig);
    const uint32_t nb = cg->B;
    float *vg = (float *)malloc((size_t)nb * cg->a.nnz * 4u);
    for (uint32_t m = 0u; m < nb; m++) {
        for (uint32_t t = 0u; t < cg->a.nnz; t++) {
            vg[(size_t)m * cg->a.nnz + t] = cg->a.v[t] * (1.0f + 0.05f * (float)m);
        }
    }
    float *fg = (float *)malloc((size_t)nb * ig.factor_floats * 4u);
    float *dg = (float *)malloc((size_t)nb * 8u);
    CHECK_OK(cpu_factor(0u, sg, nb, vg, fg, NULL, dg, NULL, 0u, 0.0f, NULL, 0u), "batch ref");
    id<MTLBuffer> bvg = shared_buf(dev, (size_t)nb * cg->a.nnz * 4u, vg);
    id<MTLBuffer> bfg = shared_buf(dev, (size_t)nb * ig.factor_floats * 4u, NULL);
    id<MTLBuffer> bdg = shared_buf(dev, (size_t)nb * 8u, NULL);
    for (int call = 0; call < 8; call++) {
        bm_dss_info info;
        CHECK_OK(gpu_factor(e, 0u, sg, nb, bvg, bfg, nil, bdg, nil, call == 7 ? &info : NULL),
                 "batch recal factor");
        const float *gd = (const float *)bdg.contents;
        double dd = 0.0;
        for (uint32_t m = 0u; m < nb; m++) {
            dd = fmax(dd, fabs((double)gd[2u * m] - dg[2u * m]) / fabs((double)dg[2u * m]));
        }
        CHECK(dd < 1e-4, "batch call %d determinants %.3g", call, dd);
        if (call == 7) {
            CHECK(info.gpu_items + info.cpu_items == nb, "batch call 8 items %u+%u", info.gpu_items,
                  info.cpu_items);
        }
    }
    free(vg);
    free(fg);
    free(dg);
    bm_dss_symbolic_free(sg);
    free(fc);
    free(b);
    free(xc);
    bm_dss_symbolic_free(s);
    bm_gpu_dss_free(e);
    for (uint32_t i = 0u; i < 4u; i++) mat_free(&cs[i].a);
}

typedef struct gpu_job {
    bm_gpu_dss *e;
    id<MTLDevice> dev;
    id<MTLCommandQueue> q;
    const bm_dss_symbolic *s;
    const mat *a;
    const float *ref;
    int id;
    int ok;
} gpu_job;

static void *gpu_worker(void *p)
{
    gpu_job *j = (gpu_job *)p;
    @autoreleasepool {
        bm_dss_symbolic_info in;
        bm_dss_symbolic_get_info(j->s, &in);
        id<MTLBuffer> v = shared_buf(j->dev, j->a->nnz * 4u, j->a->v);
        id<MTLBuffer> f = shared_buf(j->dev, in.factor_floats * 4u, NULL);
        id<MTLBuffer> pv = shared_buf(j->dev, in.piv_ints * 4u, NULL);
        id<MTLBuffer> b = shared_buf(j->dev, j->a->n * 4u, NULL), x = shared_buf(j->dev, j->a->n * 4u, NULL);
        id<MTLBuffer> sm = shared_buf(j->dev, 16u, NULL);
        for (uint32_t i = 0u; i < j->a->n; i++) ((float *)b.contents)[i] = 1.0f + 0.001f * (float)i;
        j->ok = 1;
        for (int it = 0; it < 8; it++) {
            bm_status st;
            if ((it + j->id) & 1) {
                st = gpu_factor(j->e, 1u, j->s, 1u, v, f, pv, nil, nil, NULL);
                if (st == BM_OK) st = gpu_solve(j->e, 1u, j->s, 1u, 1u, 1u, f, pv, v, b, x, NULL);
            } else {
                id<MTLCommandBuffer> cb = [j->q commandBuffer];
                const bm_dss_factor_desc fd = {1u, 0.0f, 0.0f, 0u};
                const bm_dss_solve_desc sd = {1u, 1u, 1u, 0u};
                st = bm_gpu_dss_ldlt_factor_f32_encode(j->e, (__bridge void *)cb, j->s, &fd, (__bridge void *)v, 0u,
                                                       (__bridge void *)f, 0u, (__bridge void *)pv, 0u, NULL, 0u,
                                                       NULL, 0u, NULL, 0u, NULL);
                if (st == BM_OK) {
                    st = bm_gpu_dss_ldlt_solve_f32_encode(j->e, (__bridge void *)cb, j->s, &sd, (__bridge void *)f,
                                                          0u, (__bridge void *)pv, 0u, (__bridge void *)v, 0u,
                                                          (__bridge void *)b, 0u, (__bridge void *)x, 0u,
                                                          (__bridge void *)sm, 0u, NULL);
                }
                [cb commit];
                [cb waitUntilCompleted];
            }
            if (st != BM_OK || max_rel_diff(j->ref, (const float *)x.contents, j->a->n) > 1e-5) j->ok = 0;
        }
    }
    return NULL;
}

static void test_gpu_tsan_4caller(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_gpu_dss *e = make_engine(dev, q, BM_DSS_GPU);
    mat a = helmholtz(22, 0.5f);
    bm_dss_symbolic *s = analyze(&a, BM_DSS_KIND_SYM, BM_DSS_ORDER_ND);
    bm_dss_symbolic_info in;
    bm_dss_symbolic_get_info(s, &in);
    float *fac = (float *)malloc(in.factor_floats * 4u);
    int32_t *piv = (int32_t *)malloc(in.piv_ints * 4u);
    float *b = (float *)malloc(a.n * 4u), *ref = (float *)malloc(a.n * 4u);
    for (uint32_t i = 0u; i < a.n; i++) b[i] = 1.0f + 0.001f * (float)i;
    CHECK_OK(cpu_factor(1u, s, 1u, a.v, fac, piv, NULL, NULL, 0u, 0.0f, NULL, 0u), "ref");
    CHECK_OK(cpu_solve(1u, s, 1u, 1u, 1u, fac, piv, a.v, b, ref, NULL, 0u), "ref solve");
    pthread_t th[4];
    gpu_job jobs[4];
    for (int i = 0; i < 4; i++) {
        jobs[i] = (gpu_job){e, dev, q, s, &a, ref, i, 0};
        pthread_create(&th[i], NULL, gpu_worker, &jobs[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(jobs[i].ok, "4-caller shared handle worker %d", i);
    }
    free(fac);
    free(piv);
    free(b);
    free(ref);
    bm_dss_symbolic_free(s);
    mat_free(&a);
    bm_gpu_dss_free(e);
}

static void test_gpu_extremes_and_singular(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    const float scales[2] = {1e-35f, 1e35f};
    const bm_dss_mode modes[3] = {BM_DSS_GPU, BM_DSS_AUTO, BM_DSS_HETERO};
    for (int k = 0; k < 2; k++) {
        rng64 r = {0x155000031ull + (uint64_t)k};
        mat a = grid2d_spd(10, &r, scales[k]);
        bm_dss_symbolic *s = analyze(&a, BM_DSS_KIND_SPD, BM_DSS_ORDER_ND);
        bm_dss_symbolic_info in;
        bm_dss_symbolic_get_info(s, &in);
        const uint32_t K = 2u;
        float *fc = (float *)malloc(in.factor_floats * 4u);
        float dc[2];
        bm_dss_info cif, cis;
        CHECK_OK(cpu_factor(BM_DSS_KIND_SPD, s, 1u, a.v, fc, NULL, dc, NULL, 0u, 0.0f, &cif, 0u),
                 "gpu extreme cpu factor");
        float *b = (float *)malloc((size_t)K * a.n * 4u);
        float *xc = (float *)malloc((size_t)K * a.n * 4u);
        for (size_t i = 0u; i < (size_t)K * a.n; i++) {
            b[i] = (float)(rng_unit(&r) - 0.5) * scales[k];
        }
        CHECK_OK(cpu_solve(BM_DSS_KIND_SPD, s, 1u, K, 1u, fc, NULL, a.v, b, xc, &cis, 0u),
                 "gpu extreme cpu solve");
        id<MTLBuffer> bv = shared_buf(dev, a.nnz * 4u, a.v);
        id<MTLBuffer> bf = shared_buf(dev, in.factor_floats * 4u, NULL);
        id<MTLBuffer> bd = shared_buf(dev, 8u, NULL);
        id<MTLBuffer> bb = shared_buf(dev, (size_t)K * a.n * 4u, b);
        id<MTLBuffer> bx = shared_buf(dev, (size_t)K * a.n * 4u, NULL);
        for (int m = 0; m < 3; m++) {
            bm_gpu_dss *e = make_engine(dev, q, modes[m]);
            bm_dss_info gif, gis;
            CHECK_OK(gpu_factor(e, BM_DSS_KIND_SPD, s, 1u, bv, bf, nil, bd, nil, &gif),
                     "gpu extreme factor");
            CHECK(isfinite(gif.output_rms) && gif.output_rms > 0.0 && isfinite(gif.output_peak) &&
                      fabs(gif.output_rms - cif.output_rms) <= 1e-3 * cif.output_rms,
                  "gpu extreme %g mode %d factor rms %.3g/%.3g peak %.3g", scales[k], (int)modes[m],
                  gif.output_rms, cif.output_rms, gif.output_peak);
            CHECK_OK(gpu_solve(e, BM_DSS_KIND_SPD, s, 1u, K, 1u, bf, nil, bv, bb, bx, &gis),
                     "gpu extreme solve");
            CHECK(isfinite(gis.output_rms) && gis.output_rms > 0.0 && isfinite(gis.output_peak) &&
                      isfinite(gis.aux_value) && gis.aux_value < 1e-5 &&
                      fabs(gis.output_rms - cis.output_rms) <= 1e-3 * cis.output_rms,
                  "gpu extreme %g mode %d solve rms %.3g/%.3g aux %.3g", scales[k], (int)modes[m],
                  gis.output_rms, cis.output_rms, gis.aux_value);
            for (uint32_t col = 0u; col < K; col++) {
                const double be = backward_error(&a, a.v, (const float *)bx.contents + (size_t)col * a.n,
                                                 b + (size_t)col * a.n);
                CHECK(be < 1e-5, "gpu extreme %g mode %d col %u be %.3g", scales[k], (int)modes[m],
                      col, be);
            }
            bm_gpu_dss_free(e);
        }
        free(fc);
        free(b);
        free(xc);
        bm_dss_symbolic_free(s);
        mat_free(&a);
    }
    // Singular multi-panel LDL^T (two zero diagonal pivots on a multi-panel
    // front): must report BM_ERR_RANGE (never BM_ERR_NONFINITE) without
    // ALLOW_SINGULAR, and clean -INFINITY log|det| + exact n_zero = 2 with
    // ALLOW_SINGULAR across CPU, GPU, AUTO, and HETERO.
    builder sb = {0};
    const uint32_t n = 48u;
    for (uint32_t i = 0u; i < n; i++) {
        if (i == 0u || i == 1u) {
            bld_add(&sb, i, i, 0.0f);
            if (i == 1u) bld_add(&sb, 1u, 0u, 0.0f);
        } else {
            bld_add(&sb, i, i, 4.0f);
            if (i > 2u) bld_add(&sb, i, i - 1u, -1.0f);
        }
    }
    for (uint32_t i = 2u; i < 6u; i++) {
        bld_add(&sb, i, 0u, 0.0f);
        bld_add(&sb, i, 1u, 0.0f);
    }
    mat sm = bld_done(&sb, n, 1);
    bm_dss_symbolic *ss = analyze(&sm, BM_DSS_KIND_SYM, BM_DSS_ORDER_NATURAL);
    bm_dss_symbolic_info si;
    bm_dss_symbolic_get_info(ss, &si);
    float *fc = (float *)malloc(si.factor_floats * 4u);
    int32_t *pc = (int32_t *)malloc(si.piv_ints * 4u);
    float dc[2];
    uint32_t ic[3];
    CHECK(cpu_factor(BM_DSS_KIND_SYM, ss, 1u, sm.v, fc, pc, dc, ic, 0u, 0.0f, NULL, 0u) ==
              BM_ERR_RANGE,
          "cpu singular multi-panel LDL^T returns RANGE");
    CHECK_OK(cpu_factor(BM_DSS_KIND_SYM, ss, 1u, sm.v, fc, pc, dc, ic, BM_DSS_FLAG_ALLOW_SINGULAR,
                        0.0f, NULL, 0u),
             "cpu singular multi-panel ALLOW_SINGULAR");
    CHECK(ic[2] == 2u && isinf(dc[0]) && dc[0] < 0.0f && dc[1] == 0.0f,
          "cpu singular multi-panel inertia %u/%u/%u det %g/%g", ic[0], ic[1], ic[2], dc[0], dc[1]);
    id<MTLBuffer> sv = shared_buf(dev, sm.nnz * 4u, sm.v);
    id<MTLBuffer> sf = shared_buf(dev, si.factor_floats * 4u, NULL);
    id<MTLBuffer> sp = shared_buf(dev, si.piv_ints * 4u, NULL);
    id<MTLBuffer> sd = shared_buf(dev, 8u, NULL);
    id<MTLBuffer> sin = shared_buf(dev, 12u, NULL);
    for (int m = 0; m < 3; m++) {
        bm_gpu_dss *e = make_engine(dev, q, modes[m]);
        const bm_dss_factor_desc fd_strict = {1u, 0.0f, 0.0f, 0u};
        const bm_dss_factor_desc fd_allow = {1u, 0.0f, 0.0f, BM_DSS_FLAG_ALLOW_SINGULAR};
        CHECK(bm_gpu_dss_ldlt_factor_f32(e, ss, &fd_strict, (__bridge void *)sv, (__bridge void *)sf,
                                         (__bridge void *)sp, (__bridge void *)sd,
                                         (__bridge void *)sin, NULL, NULL) == BM_ERR_RANGE,
              "gpu mode %d singular multi-panel LDL^T returns RANGE", (int)modes[m]);
        CHECK_OK(bm_gpu_dss_ldlt_factor_f32(e, ss, &fd_allow, (__bridge void *)sv, (__bridge void *)sf,
                                            (__bridge void *)sp, (__bridge void *)sd,
                                            (__bridge void *)sin, NULL, NULL),
                 "gpu singular multi-panel ALLOW_SINGULAR");
        const float *gd = (const float *)sd.contents;
        const uint32_t *gi = (const uint32_t *)sin.contents;
        CHECK(gi[2] == 2u && isinf(gd[0]) && gd[0] < 0.0f && gd[1] == 0.0f,
              "gpu mode %d singular multi-panel inertia %u/%u/%u det %g/%g", (int)modes[m], gi[0],
              gi[1], gi[2], gd[0], gd[1]);
        bm_gpu_dss_free(e);
    }
    free(fc);
    free(pc);
    bm_dss_symbolic_free(ss);
    mat_free(&sm);
}

int main(int argc, char **argv)
{
    const int hw = (argc > 1 && strcmp(argv[1], "hw") == 0);
    if (!hw) {
        test_validation();
        test_symbolic();
        test_reference_factorizations();
        test_multi_rhs_solves();
        test_extremes();
        test_error_priority();
        test_cpu_tsan_4thread();
        printf("test_dss (non-hw): %s (%d failures)\n", g_failures == 0 ? "PASS" : "FAIL",
               g_failures);
        return g_failures == 0 ? 0 : 1;
    }
    @autoreleasepool {
        id<MTLDevice> dev = MTLCreateSystemDefaultDevice();
        if (dev == nil) {
            fprintf(stderr, "No Metal device available\n");
            return 77;
        }
        id<MTLCommandQueue> q = [dev newCommandQueue];
        CHECK(q != nil, "command queue");
        if (q != nil) {
            test_gpu_parity(dev, q);
            test_gpu_private_matrix(dev, q);
            test_gpu_error_priority(dev, q);
            test_gpu_extremes_and_singular(dev, q);
            test_single_cb_encode_canaries(dev, q);
            test_hetero_splits_and_recal(dev, q);
            test_gpu_tsan_4caller(dev, q);
        }
        printf("test_dss (hw): %s (%d failures)\n", g_failures == 0 ? "PASS" : "FAIL", g_failures);
        return g_failures == 0 ? 0 : 1;
    }
}
