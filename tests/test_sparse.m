// SPDX-License-Identifier: Apache-2.0
#define ACCELERATE_NEW_LAPACK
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

#include <baremetal/sme.h>
#include <baremetal/sparse.h>

static int g_failures;

#define CHECK(cond)                                                            \
    do {                                                                       \
        if (!(cond)) {                                                         \
            fprintf(stderr, "%s:%d: check failed: %s\n", __FILE__, __LINE__,   \
                    #cond);                                                    \
            g_failures++;                                                      \
        }                                                                      \
    } while (0)

static uint64_t xorshift64(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x >> 12;
    x ^= x << 25;
    x ^= x >> 27;
    *s = x;
    return x * 2685821657736338717ULL;
}

static inline uint16_t f32_to_f16(float v)
{
    _Float16 h = (_Float16)v;
    uint16_t b;
    memcpy(&b, &h, 2);
    return b;
}

static inline float f16_to_f32(uint16_t b)
{
    _Float16 h;
    memcpy(&h, &b, 2);
    return (float)h;
}

static size_t elem_size(bm_sparse_dtype dt)
{
    if (dt == BM_SPARSE_F32) {
        return 4u;
    }
    if (dt == BM_SPARSE_F16) {
        return 2u;
    }
    return 8u;
}

static double read_elem(const void *buf, size_t idx, bm_sparse_dtype dt)
{
    if (dt == BM_SPARSE_F64) {
        return ((const double *)buf)[idx];
    }
    if (dt == BM_SPARSE_F32) {
        return (double)((const float *)buf)[idx];
    }
    return (double)f16_to_f32(((const uint16_t *)buf)[idx]);
}

static void write_elem(void *buf, size_t idx, bm_sparse_dtype dt, double v)
{
    if (dt == BM_SPARSE_F64) {
        ((double *)buf)[idx] = v;
    } else if (dt == BM_SPARSE_F32) {
        ((float *)buf)[idx] = (float)v;
    } else {
        ((uint16_t *)buf)[idx] = f32_to_f16((float)v);
    }
}

static void fill_rand(void *buf, size_t count, bm_sparse_dtype dt,
                      uint64_t seed, double scale)
{
    uint64_t s = seed | 1ULL;
    for (size_t i = 0u; i < count; i++) {
        int iv = (int)((xorshift64(&s) >> 48) % 2001u) - 1000;
        write_elem(buf, i, dt, ((double)iv / 1000.0) * scale);
    }
}

static void fill_nan(void *buf, size_t count, bm_sparse_dtype dt)
{
    if (dt == BM_SPARSE_F64) {
        double *p = buf;
        for (size_t i = 0u; i < count; i++) {
            p[i] = NAN;
        }
    } else if (dt == BM_SPARSE_F32) {
        float *p = buf;
        for (size_t i = 0u; i < count; i++) {
            p[i] = NAN;
        }
    } else {
        uint16_t *p = buf;
        for (size_t i = 0u; i < count; i++) {
            p[i] = 0x7e00u;
        }
    }
}

// Pure-double reference computing C_ref = alpha * A * B + beta * C0 along with
// per-element |a*b| sum and effective k_eff for strict accuracy bounds.
static void ref_sparse(const bm_sparse_desc *d, const uint32_t *rp,
                       const uint32_t *ci, const void *vals, double alpha,
                       double beta, const void *b, const void *c0,
                       double *ref_out, double *abs_out, uint32_t *keff_out)
{
    uint32_t bs = d->block_size;
    uint32_t mb = d->m / bs;
    size_t blk_el = (size_t)bs * bs;
    for (uint32_t br = 0u; br < mb; br++) {
        uint32_t s = rp[br];
        uint32_t e = rp[br + 1u];
        uint32_t k_eff = (e - s) * bs;
        for (uint32_t lr = 0u; lr < bs; lr++) {
            uint32_t row = br * bs + lr;
            for (uint32_t j = 0u; j < d->n; j++) {
                double sum = 0.0;
                double abss = 0.0;
                for (uint32_t p = s; p < e; p++) {
                    uint32_t cb = ci[p];
                    for (uint32_t lk = 0u; lk < bs; lk++) {
                        double av = read_elem(
                            vals, (size_t)p * blk_el + (size_t)lr * bs + lk,
                            d->dtype);
                        double bv = read_elem(
                            b, (size_t)(cb * bs + lk) * d->n + j, d->dtype);
                        sum += av * bv;
                        abss += fabs(av * bv);
                    }
                }
                size_t oi = (size_t)row * d->n + j;
                double c_old =
                    (beta == 0.0) ? 0.0 : read_elem(c0, oi, d->dtype);
                ref_out[oi] = alpha * sum + beta * c_old;
                abs_out[oi] = fabs(alpha) * abss;
                keff_out[oi] = k_eff;
            }
        }
    }
}

static int verify_strict(const bm_sparse_desc *d, double beta, const void *got,
                         const void *c0, const double *ref, const double *abss,
                         const uint32_t *keff, const char *label)
{
    size_t total = (size_t)d->m * d->n;
    double worst_ratio = 0.0;
    size_t worst_idx = 0u;
    double worst_err = 0.0;
    double worst_tol = 0.0;
    int bad = 0;

    for (size_t i = 0u; i < total; i++) {
        double g = read_elem(got, i, d->dtype);
        double r = ref[i];
        if (!isfinite(g)) {
            fprintf(stderr, "%s: non-finite output at idx=%zu (ref=%g)\n",
                    label, i, r);
            return 0;
        }
        double err = fabs(g - r);
        double c_term =
            (beta == 0.0) ? 0.0 : fabs(beta * read_elem(c0, i, d->dtype));
        double tol = 0.0;
        if (d->dtype == BM_SPARSE_F64) {
            double u = ldexp(1.0, -52);
            tol = (double)keff[i] * u * abss[i] + u * (c_term + fabs(r));
            if (tol < 1e-12) {
                tol = 1e-12;
            }
        } else if (d->dtype == BM_SPARSE_F32) {
            double u = ldexp(1.0, -23);
            tol = (double)keff[i] * u * abss[i] + u * (c_term + fabs(r)) +
                  1e-6;
        } else {
            // Strict float32 accumulation bound (bound=acc_f32):
            double u_acc = ldexp(1.0, -24);
            double u_out = ldexp(1.0, -11);
            tol = (double)keff[i] * u_acc * abss[i] +
                  u_acc * c_term + u_out * fabs(r) + 1e-7;
        }
        double ratio = tol > 0.0 ? err / tol : (err > 0.0 ? INFINITY : 0.0);
        if (ratio > worst_ratio) {
            worst_ratio = ratio;
            worst_idx = i;
            worst_err = err;
            worst_tol = tol;
        }
        if (err > tol) {
            bad = 1;
        }
    }
    if (bad) {
        fprintf(stderr,
                "%s: FAIL idx=%zu err=%.4e tol=%.4e (ratio=%.3f) got=%g ref=%g\n",
                label, worst_idx, worst_err, worst_tol, worst_ratio,
                read_elem(got, worst_idx, d->dtype), ref[worst_idx]);
        return 0;
    }
    return 1;
}

static int cmp_u32(const void *a, const void *b)
{
    uint32_t x = *(const uint32_t *)a, y = *(const uint32_t *)b;
    return (x > y) - (x < y);
}

// Helper: build random CSR or BSR matrix (optionally with empty rows or
// unsorted/duplicate columns).
static void make_random_matrix(const bm_sparse_desc *tpl, uint32_t avg_deg,
                               int allow_dups_unsorted, int empty_rows,
                               uint64_t seed, bm_sparse_desc *out_d,
                               uint32_t **rp_out, uint32_t **ci_out,
                               void **val_out)
{
    uint64_t s = seed | 1ULL;
    uint32_t bs = tpl->block_size;
    uint32_t mb = tpl->m / bs;
    uint32_t kb = tpl->k / bs;
    uint32_t *rp = calloc((size_t)mb + 1u, 4u);
    uint32_t *deg = calloc(mb, 4u);
    uint32_t tot = 0u;
    for (uint32_t r = 0u; r < mb; r++) {
        if (empty_rows && (r == 0u || r == mb / 2u || r + 1u == mb)) {
            deg[r] = 0u;
        } else {
            uint32_t d = (uint32_t)(xorshift64(&s) % (avg_deg + 1u));
            if (!empty_rows && d == 0u && avg_deg > 0u) {
                d = 1u;
            }
            if (!allow_dups_unsorted && d > kb) {
                d = kb;
            }
            deg[r] = d;
        }
        tot += deg[r];
    }
    uint32_t *ci = tot > 0u ? malloc((size_t)tot * 4u) : NULL;
    uint32_t off = 0u;
    for (uint32_t r = 0u; r < mb; r++) {
        rp[r] = off;
        uint32_t d = deg[r];
        for (uint32_t j = 0u; j < d; j++) {
            ci[off + j] = (uint32_t)(xorshift64(&s) % kb);
        }
        if (!allow_dups_unsorted && d > 1u) {
            qsort(ci + off, d, 4u, cmp_u32);
            uint32_t u = 0u;
            for (uint32_t j = 0u; j < d; j++) {
                if (u == 0u || ci[off + j] != ci[off + u - 1u]) {
                    ci[off + u++] = ci[off + j];
                }
            }
            d = u;
        }
        off += d;
    }
    rp[mb] = off;
    *out_d = *tpl;
    out_d->nnz = off;
    size_t vbytes = bm_sparse_values_bytes(out_d);
    void *vals = vbytes > 0u ? malloc(vbytes) : NULL;
    if (vals != NULL) {
        fill_rand(vals, (size_t)off * bs * bs, tpl->dtype, seed ^ 0x55aau, 0.5);
    }
    free(deg);
    *rp_out = rp;
    *ci_out = ci;
    *val_out = vals;
}

// ---------------------------------------------------------------------------
// NON-HW TESTS
// ---------------------------------------------------------------------------

static void test_validation(void)
{
    CHECK(bm_sparse_desc_check(NULL) == BM_ERR_ARG);
    bm_sparse_desc bad = {BM_SPARSE_CSR, BM_SPARSE_F32, 0, 8, 1, 0, 1};
    CHECK(bm_sparse_desc_check(&bad) == BM_ERR_ARG);
    bad = (bm_sparse_desc){BM_SPARSE_CSR, BM_SPARSE_F32, 8, 0, 1, 0, 1};
    CHECK(bm_sparse_desc_check(&bad) == BM_ERR_ARG);
    bad = (bm_sparse_desc){BM_SPARSE_CSR, BM_SPARSE_F32, 8, 8, 0, 0, 1};
    CHECK(bm_sparse_desc_check(&bad) == BM_ERR_ARG);
    bad = (bm_sparse_desc){(bm_sparse_format)9, BM_SPARSE_F32, 8, 8, 1, 0, 1};
    CHECK(bm_sparse_desc_check(&bad) == BM_ERR_ARG);
    bad = (bm_sparse_desc){BM_SPARSE_CSR, (bm_sparse_dtype)9, 8, 8, 1, 0, 1};
    CHECK(bm_sparse_desc_check(&bad) == BM_ERR_ARG);
    bad = (bm_sparse_desc){BM_SPARSE_CSR, BM_SPARSE_F32, 8, 8, 1, 0, 8};
    CHECK(bm_sparse_desc_check(&bad) == BM_ERR_ARG);
    bad = (bm_sparse_desc){BM_SPARSE_BSR, BM_SPARSE_F32, 16, 16, 4, 1, 4};
    CHECK(bm_sparse_desc_check(&bad) == BM_ERR_ARG);
    bad = (bm_sparse_desc){BM_SPARSE_BSR, BM_SPARSE_F32, 18, 16, 4, 1, 8};
    CHECK(bm_sparse_desc_check(&bad) == BM_ERR_ARG);
    bad = (bm_sparse_desc){BM_SPARSE_BSR, BM_SPARSE_F32, 16, 18, 4, 1, 8};
    CHECK(bm_sparse_desc_check(&bad) == BM_ERR_ARG);
    CHECK(bm_sparse_values_bytes(&bad) == 0u);

    bm_sparse_desc ok = {BM_SPARSE_CSR, BM_SPARSE_F32, 4, 5, 2, 3, 1};
    CHECK(bm_sparse_desc_check(&ok) == BM_OK);
    CHECK(bm_sparse_values_bytes(&ok) == 12u);

    uint32_t rp_bad0[5] = {1, 1, 2, 3, 3};
    uint32_t rp_nonmono[5] = {0, 2, 1, 3, 3};
    uint32_t rp_badend[5] = {0, 1, 2, 2, 2};
    uint32_t rp_ok[5] = {0, 1, 2, 3, 3};
    uint32_t ci_oob[3] = {0, 5, 2};
    uint32_t ci_ok[3] = {0, 4, 2};
    CHECK(bm_sparse_structure_check(&ok, NULL, ci_ok) == BM_ERR_ARG);
    CHECK(bm_sparse_structure_check(&ok, rp_ok, NULL) == BM_ERR_ARG);
    CHECK(bm_sparse_structure_check(&ok, rp_bad0, ci_ok) == BM_ERR_ARG);
    CHECK(bm_sparse_structure_check(&ok, rp_nonmono, ci_ok) == BM_ERR_ARG);
    CHECK(bm_sparse_structure_check(&ok, rp_badend, ci_ok) == BM_ERR_ARG);
    CHECK(bm_sparse_structure_check(&ok, rp_ok, ci_oob) == BM_ERR_ARG);
    CHECK(bm_sparse_structure_check(&ok, rp_ok, ci_ok) == BM_OK);

    // Empty matrix (nnz == 0) accepts NULL col_idx and NULL values.
    bm_sparse_desc emp = {BM_SPARSE_CSR, BM_SPARSE_F64, 4, 5, 1, 0, 1};
    uint32_t rp_emp[5] = {0, 0, 0, 0, 0};
    CHECK(bm_sparse_structure_check(&emp, rp_emp, NULL) == BM_OK);
    CHECK(bm_sparse_values_bytes(&emp) == 0u);

    bm_cpu_sparse *plan = (bm_cpu_sparse *)(uintptr_t)0x1;
    CHECK(bm_cpu_sparse_create(&ok, rp_ok, ci_ok, NULL, 0u, &plan) ==
          BM_ERR_ARG);
    CHECK(plan == (bm_cpu_sparse *)(uintptr_t)0x1);
    float vals[3] = {1.0f, 2.0f, 3.0f};
    CHECK(bm_cpu_sparse_create(&ok, rp_ok, ci_ok, vals,
                               BM_SME_MAX_THREADS + 1u, &plan) == BM_ERR_RANGE);
    CHECK(bm_cpu_sparse_create(&ok, rp_ok, ci_ok, vals, 0u, NULL) ==
          BM_ERR_ARG);

    // Valid create + run argument validation.
    plan = NULL;
    CHECK(bm_cpu_sparse_create(&ok, rp_ok, ci_ok, vals, 0u, &plan) == BM_OK);
    float b[10] = {0}, c[8] = {0};
    CHECK(bm_cpu_sparse_run(NULL, 1.0, 0.0, b, c) == BM_ERR_ARG);
    CHECK(bm_cpu_sparse_run(plan, 1.0, 0.0, NULL, c) == BM_ERR_ARG);
    CHECK(bm_cpu_sparse_run(plan, 1.0, 0.0, b, NULL) == BM_ERR_ARG);
    CHECK(bm_cpu_sparse_run(plan, 1.0, 0.0, b, b) == BM_ERR_ARG);
    CHECK(bm_cpu_sparse_run(plan, NAN, 0.0, b, c) == BM_ERR_ARG);
    CHECK(bm_cpu_sparse_run(plan, 1.0, INFINITY, b, c) == BM_ERR_ARG);
    CHECK(bm_cpu_sparse_run_rows(plan, 1.0, 0.0, b, c, 5u, 1u) == BM_ERR_ARG);
    CHECK(bm_cpu_sparse_run_rows(plan, 1.0, 0.0, b, c, 3u, 2u) == BM_ERR_ARG);
    CHECK(bm_cpu_sparse_run_rows(plan, 1.0, 0.0, b, c, 4u, 0u) == BM_OK);
    bm_cpu_sparse_free(plan);
    bm_cpu_sparse_free(NULL);

    // BSR row-slice alignment check.
    bm_sparse_desc bd = {BM_SPARSE_BSR, BM_SPARSE_F32, 16, 16, 4, 0, 8};
    uint32_t brp[3] = {0, 0, 0};
    CHECK(bm_cpu_sparse_create(&bd, brp, NULL, NULL, 0u, &plan) == BM_OK);
    float bb[64] = {0}, bc[64] = {0};
    CHECK(bm_cpu_sparse_run_rows(plan, 1.0, 0.0, bb, bc, 4u, 8u) == BM_ERR_ARG);
    CHECK(bm_cpu_sparse_run_rows(plan, 1.0, 0.0, bb, bc, 0u, 4u) == BM_ERR_ARG);
    CHECK(bm_cpu_sparse_run_rows(plan, 1.0, 0.0, bb, bc, 8u, 8u) == BM_OK);
    bm_cpu_sparse_free(plan);
}

static void check_cpu_case(const bm_sparse_desc *d, const uint32_t *rp,
                           const uint32_t *ci, const void *vals, double alpha,
                           double beta, int nan_c_when_beta0, uint32_t threads,
                           uint64_t seed, const char *label)
{
    size_t eb = elem_size(d->dtype);
    size_t b_el = (size_t)d->k * d->n;
    size_t c_el = (size_t)d->m * d->n;
    void *b = malloc(b_el * eb);
    void *c0 = malloc(c_el * eb);
    void *c = malloc(c_el * eb);
    double *ref = malloc(c_el * sizeof(double));
    double *abss = malloc(c_el * sizeof(double));
    uint32_t *keff = malloc(c_el * sizeof(uint32_t));
    fill_rand(b, b_el, d->dtype, seed ^ 0x1111ULL, 0.75);
    if (beta == 0.0 && nan_c_when_beta0) {
        fill_nan(c0, c_el, d->dtype);
    } else {
        fill_rand(c0, c_el, d->dtype, seed ^ 0x2222ULL, 0.5);
    }
    memcpy(c, c0, c_el * eb);

    ref_sparse(d, rp, ci, vals, alpha, beta, b, c0, ref, abss, keff);

    bm_cpu_sparse *plan = NULL;
    CHECK(bm_cpu_sparse_create(d, rp, ci, vals, threads, &plan) == BM_OK);
    if (plan != NULL) {
        CHECK(bm_cpu_sparse_run(plan, alpha, beta, b, c) == BM_OK);
        CHECK(verify_strict(d, beta, c, c0, ref, abss, keff, label));
        bm_cpu_sparse_free(plan);
    }
    free(b);
    free(c0);
    free(c);
    free(ref);
    free(abss);
    free(keff);
}

static void test_cpu_csr_and_adversarial(void)
{
    bm_sparse_dtype dts[3] = {BM_SPARSE_F64, BM_SPARSE_F32, BM_SPARSE_F16};
    const char *dnames[3] = {"f64", "f32", "f16"};

    for (int di = 0; di < 3; di++) {
        bm_sparse_dtype dt = dts[di];
        char tag[96];

        // 1. Empty matrix (nnz == 0) with beta == 0 (NaN poison), 1, -0.5.
        bm_sparse_desc emp = {BM_SPARSE_CSR, dt, 19, 23, 7, 0, 1};
        uint32_t rp_e[20] = {0};
        snprintf(tag, sizeof tag, "cpu_empty_%s_b0", dnames[di]);
        check_cpu_case(&emp, rp_e, NULL, NULL, 1.5, 0.0, 1, 0u, 100 + di, tag);
        snprintf(tag, sizeof tag, "cpu_empty_%s_b1", dnames[di]);
        check_cpu_case(&emp, rp_e, NULL, NULL, 1.5, 1.0, 0, 0u, 110 + di, tag);
        snprintf(tag, sizeof tag, "cpu_empty_%s_bm", dnames[di]);
        check_cpu_case(&emp, rp_e, NULL, NULL, 1.5, -0.5, 0, 0u, 120 + di, tag);

        // 2. Single-element 1x1 (SpMV and SpMM).
        bm_sparse_desc one = {BM_SPARSE_CSR, dt, 1, 1, 1, 1, 1};
        uint32_t rp1[2] = {0, 1}, ci1[1] = {0};
        uint8_t v1[8] = {0};
        write_elem(v1, 0, dt, -1.25);
        snprintf(tag, sizeof tag, "cpu_1x1_%s", dnames[di]);
        check_cpu_case(&one, rp1, ci1, v1, 2.0, -0.5, 0, 0u, 130 + di, tag);
        one.n = 7u;
        check_cpu_case(&one, rp1, ci1, v1, 0.0, 0.0, 1, 0u, 135 + di, tag);

        // 3. Prime/odd dimensions with empty rows & duplicate/unsorted columns.
        uint32_t ns[] = {1, 3, 7, 17, 33, 65, 129};
        for (size_t ni = 0u; ni < sizeof ns / sizeof ns[0]; ni++) {
            bm_sparse_desc tpl = {BM_SPARSE_CSR, dt, 17, 31, ns[ni], 0, 1};
            bm_sparse_desc d;
            uint32_t *rp = NULL, *ci = NULL;
            void *vals = NULL;
            make_random_matrix(&tpl, 12, 1, 1, 200 + di * 32 + ni, &d, &rp, &ci,
                               &vals);
            snprintf(tag, sizeof tag, "cpu_csr_odd_%s_n%u_b0", dnames[di],
                     ns[ni]);
            check_cpu_case(&d, rp, ci, vals, 1.25, 0.0, 1, 0u, 300 + ni, tag);
            snprintf(tag, sizeof tag, "cpu_csr_odd_%s_n%u_bm", dnames[di],
                     ns[ni]);
            check_cpu_case(&d, rp, ci, vals, -0.75, -0.5, 0, 0u, 350 + ni, tag);
            free(rp);
            free(ci);
            free(vals);
        }

        // 4. Larger odd 129x257 with alpha = 0 and alpha = 1, beta = 1.
        {
            bm_sparse_desc tpl = {BM_SPARSE_CSR, dt, 129, 257, 37, 0, 1};
            bm_sparse_desc d;
            uint32_t *rp = NULL, *ci = NULL;
            void *vals = NULL;
            make_random_matrix(&tpl, 24, 0, 1, 400 + di, &d, &rp, &ci, &vals);
            snprintf(tag, sizeof tag, "cpu_csr_129_%s", dnames[di]);
            check_cpu_case(&d, rp, ci, vals, 1.0, 1.0, 0, 0u, 410 + di, tag);
            check_cpu_case(&d, rp, ci, vals, 0.0, -0.5, 0, 0u, 420 + di, tag);
            free(rp);
            free(ci);
            free(vals);
        }

        // 5. Extreme power-law hub-row matrix: row 0 has 16,384 nonzeros,
        //    rows 1..4095 have 0..4 nonzeros (SpMV + SpMM)!
        {
            uint32_t m = 4096u, k = 16384u;
            uint32_t *rp = calloc((size_t)m + 1u, 4u);
            uint64_t s = 9090ULL + di;
            uint32_t tot = 16384u;
            uint32_t *deg = calloc(m, 4u);
            deg[0] = 16384u;
            for (uint32_t r = 1u; r < m; r++) {
                deg[r] = (uint32_t)(xorshift64(&s) % 5u);
                tot += deg[r];
            }
            uint32_t *ci = malloc((size_t)tot * 4u);
            uint32_t off = 0u;
            for (uint32_t r = 0u; r < m; r++) {
                rp[r] = off;
                if (r == 0u) {
                    for (uint32_t j = 0u; j < 16384u; j++) {
                        ci[off + j] = j;
                    }
                } else {
                    for (uint32_t j = 0u; j < deg[r]; j++) {
                        ci[off + j] = (uint32_t)(xorshift64(&s) % k);
                    }
                }
                off += deg[r];
            }
            rp[m] = off;
            bm_sparse_desc d_mv = {BM_SPARSE_CSR, dt, m, k, 1, off, 1};
            void *vals = malloc(bm_sparse_values_bytes(&d_mv));
            fill_rand(vals, off, dt, 9100ULL + di, 0.25);
            snprintf(tag, sizeof tag, "cpu_powerlaw_spmv_%s", dnames[di]);
            check_cpu_case(&d_mv, rp, ci, vals, 1.0, 0.0, 1, 0u, 9110 + di, tag);
            snprintf(tag, sizeof tag, "cpu_powerlaw_spmv_%s_b1", dnames[di]);
            check_cpu_case(&d_mv, rp, ci, vals, 0.5, -0.25, 0, 0u, 9120 + di,
                           tag);

            bm_sparse_desc d_mm = {BM_SPARSE_CSR, dt, m, k, 17, off, 1};
            snprintf(tag, sizeof tag, "cpu_powerlaw_spmm_%s", dnames[di]);
            check_cpu_case(&d_mm, rp, ci, vals, 1.0, 0.0, 1, 0u, 9130 + di, tag);
            free(deg);
            free(rp);
            free(ci);
            free(vals);
        }
    }
}

// Adversarial FP16 canceling-sum trap: 256*(+4.0) + 0.125 + 256*(-4.0) = 0.125.
// FP16 accumulation loses 0.125 completely once sum reaches 1024.0 (ULP=1.0),
// whereas strict float32 accumulation recovers 0.125 exactly!
static void test_cpu_f16_canceling_trap(void)
{
    // CSR canceling trap (SpMV and SpMM)
    uint32_t k = 513u;
    uint32_t rp[2] = {0, k};
    uint32_t ci[513];
    uint16_t vals[513];
    uint16_t x[513];
    for (uint32_t j = 0u; j < k; j++) {
        ci[j] = j;
        x[j] = f32_to_f16(1.0f);
        if (j < 256u) {
            vals[j] = f32_to_f16(4.0f);
        } else if (j == 256u) {
            vals[j] = f32_to_f16(0.125f);
        } else {
            vals[j] = f32_to_f16(-4.0f);
        }
    }
    bm_sparse_desc d_mv = {BM_SPARSE_CSR, BM_SPARSE_F16, 1, k, 1, k, 1};
    bm_cpu_sparse *plan = NULL;
    uint16_t y[1] = {0x7e00u};
    CHECK(bm_cpu_sparse_create(&d_mv, rp, ci, vals, 0u, &plan) == BM_OK);
    CHECK(bm_cpu_sparse_run(plan, 1.0, 0.0, x, y) == BM_OK);
    CHECK(fabsf(f16_to_f32(y[0]) - 0.125f) < 1e-4f);
    bm_cpu_sparse_free(plan);

    // BSR 32x32 and 16x16 canceling trap (18 blocks: 8*(+4) + 1*(0.125/32) + 8*(-4))
    uint32_t bss[3] = {8u, 16u, 32u};
    for (int bi = 0; bi < 3; bi++) {
        uint32_t bs = bss[bi];
        uint32_t nb = 17u; // 8*(+4) + 1*(small) + 8*(-4)
        uint32_t kk = nb * bs;
        uint32_t nn = 64u;
        uint32_t brp[2] = {0, nb};
        uint32_t bci[17];
        size_t blk_el = (size_t)bs * bs;
        uint16_t *bvals = calloc(nb * blk_el, 2u);
        uint16_t *B = malloc((size_t)kk * nn * 2u);
        uint16_t *C = malloc((size_t)bs * nn * 2u);
        fill_nan(C, (size_t)bs * nn, BM_SPARSE_F16);
        for (size_t i = 0u; i < (size_t)kk * nn; i++) {
            B[i] = f32_to_f16(1.0f);
        }
        for (uint32_t b = 0u; b < nb; b++) {
            bci[b] = b;
            float v = (b < 8u) ? 4.0f : (b == 8u ? (0.125f / (float)bs) : -4.0f);
            for (size_t e = 0u; e < blk_el; e++) {
                bvals[(size_t)b * blk_el + e] = f32_to_f16(v);
            }
        }
        bm_sparse_desc bd = {BM_SPARSE_BSR, BM_SPARSE_F16, bs, kk, nn, nb, bs};
        CHECK(bm_cpu_sparse_create(&bd, brp, bci, bvals, 0u, &plan) == BM_OK);
        CHECK(bm_cpu_sparse_run(plan, 1.0, 0.0, B, C) == BM_OK);
        for (size_t i = 0u; i < (size_t)bs * nn; i++) {
            if (fabsf(f16_to_f32(C[i]) - 0.125f) > 1e-3f) {
                fprintf(stderr, "cpu bsr%u f16 cancel fail at %zu: got=%g\n",
                        bs, i, f16_to_f32(C[i]));
                g_failures++;
                break;
            }
        }
        bm_cpu_sparse_free(plan);
        free(bvals);
        free(B);
        free(C);
    }
}

static void test_cpu_bsr_all(void)
{
    bm_sparse_dtype dts[3] = {BM_SPARSE_F32, BM_SPARSE_F16, BM_SPARSE_F64};
    const char *dnames[3] = {"f32", "f16", "f64"};
    uint32_t bss[3] = {8u, 16u, 32u};
    uint32_t ns[] = {1, 7, 17, 32, 33, 64, 65, 129, 320};

    for (int di = 0; di < 3; di++) {
        for (int bi = 0; bi < 3; bi++) {
            uint32_t bs = bss[bi];
            uint32_t m = bs * 5u;
            uint32_t k = bs * 6u;
            for (size_t ni = 0u; ni < sizeof ns / sizeof ns[0]; ni++) {
                bm_sparse_desc tpl = {BM_SPARSE_BSR, dts[di], m, k, ns[ni], 0,
                                      bs};
                bm_sparse_desc d;
                uint32_t *rp = NULL, *ci = NULL;
                void *vals = NULL;
                make_random_matrix(&tpl, 4, (ni == 2u), (ni == 1u),
                                   500 + di * 100 + bi * 20 + ni, &d, &rp, &ci,
                                   &vals);
                char tag[96];
                snprintf(tag, sizeof tag, "cpu_bsr%u_%s_n%u_b0", bs, dnames[di],
                         ns[ni]);
                check_cpu_case(&d, rp, ci, vals, 1.0, 0.0, 1, 0u, 600 + ni,
                               tag);
                snprintf(tag, sizeof tag, "cpu_bsr%u_%s_n%u_ab", bs, dnames[di],
                         ns[ni]);
                check_cpu_case(&d, rp, ci, vals, 1.25, -0.5, 0, 0u, 700 + ni,
                               tag);
                free(rp);
                free(ci);
                free(vals);
            }
        }
    }

    // Exercise multi-strip async 2-slot SME2 B-pack ring (n_strips >= 2):
    // K = 2048, N = 1024 -> 8 MiB B -> >= 2 strips of <= 4 MiB each!
    for (int di = 0; di < 3; di++) {
        bm_sparse_desc tpl = {BM_SPARSE_BSR, dts[di], 128, 2048, 1024, 0, 32};
        bm_sparse_desc d;
        uint32_t *rp = NULL, *ci = NULL;
        void *vals = NULL;
        make_random_matrix(&tpl, 8, 0, 0, 800 + di, &d, &rp, &ci, &vals);
        char tag[96];
        snprintf(tag, sizeof tag, "cpu_bsr32_ring_%s", dnames[di]);
        check_cpu_case(&d, rp, ci, vals, 1.0, 0.0, 1, 0u, 810 + di, tag);
        free(rp);
        free(ci);
        free(vals);
    }
}

// Partial-row slice canary test (0xA5 guard bytes outside [row_start, row_end))
static void test_cpu_row_slice_canaries(void)
{
    // CSR canary
    {
        bm_sparse_desc tpl = {BM_SPARSE_CSR, BM_SPARSE_F32, 64, 48, 19, 0, 1};
        bm_sparse_desc d;
        uint32_t *rp = NULL, *ci = NULL;
        void *vals = NULL;
        make_random_matrix(&tpl, 8, 0, 1, 1001, &d, &rp, &ci, &vals);
        float *b = malloc((size_t)d.k * d.n * 4u);
        float *c_full = calloc((size_t)d.m * d.n, 4u);
        float *c_sl = malloc((size_t)d.m * d.n * 4u);
        fill_rand(b, (size_t)d.k * d.n, BM_SPARSE_F32, 1002, 1.0);
        memset(c_sl, 0xA5, (size_t)d.m * d.n * 4u);
        bm_cpu_sparse *plan = NULL;
        CHECK(bm_cpu_sparse_create(&d, rp, ci, vals, 0u, &plan) == BM_OK);
        CHECK(bm_cpu_sparse_run(plan, 1.5, 0.0, b, c_full) == BM_OK);
        uint32_t r0 = 17u, rc = 23u;
        CHECK(bm_cpu_sparse_run_rows(plan, 1.5, 0.0, b, c_sl, r0, rc) == BM_OK);
        const uint8_t *raw = (const uint8_t *)c_sl;
        size_t lo_b = (size_t)r0 * d.n * 4u;
        size_t hi_b = (size_t)(r0 + rc) * d.n * 4u;
        size_t tot_b = (size_t)d.m * d.n * 4u;
        int canary_ok = 1;
        for (size_t i = 0u; i < lo_b; i++) {
            if (raw[i] != 0xA5u) canary_ok = 0;
        }
        for (size_t i = hi_b; i < tot_b; i++) {
            if (raw[i] != 0xA5u) canary_ok = 0;
        }
        CHECK(canary_ok);
        for (uint32_t r = r0; r < r0 + rc; r++) {
            for (uint32_t j = 0u; j < d.n; j++) {
                float diff = fabsf(c_sl[(size_t)r * d.n + j] -
                                   c_full[(size_t)r * d.n + j]);
                if (diff > 1e-5f) {
                    g_failures++;
                    break;
                }
            }
        }
        bm_cpu_sparse_free(plan);
        free(b);
        free(c_full);
        free(c_sl);
        free(rp);
        free(ci);
        free(vals);
    }

    // BSR 16x16 FP16 canary
    {
        bm_sparse_desc tpl = {BM_SPARSE_BSR, BM_SPARSE_F16, 64, 64, 65, 0, 16};
        bm_sparse_desc d;
        uint32_t *rp = NULL, *ci = NULL;
        void *vals = NULL;
        make_random_matrix(&tpl, 3, 0, 0, 1011, &d, &rp, &ci, &vals);
        uint16_t *b = malloc((size_t)d.k * d.n * 2u);
        uint16_t *c_full = calloc((size_t)d.m * d.n, 2u);
        uint16_t *c_sl = malloc((size_t)d.m * d.n * 2u);
        fill_rand(b, (size_t)d.k * d.n, BM_SPARSE_F16, 1012, 1.0);
        memset(c_sl, 0xA5, (size_t)d.m * d.n * 2u);
        bm_cpu_sparse *plan = NULL;
        CHECK(bm_cpu_sparse_create(&d, rp, ci, vals, 0u, &plan) == BM_OK);
        CHECK(bm_cpu_sparse_run(plan, 1.0, 0.0, b, c_full) == BM_OK);
        uint32_t r0 = 16u, rc = 32u;
        CHECK(bm_cpu_sparse_run_rows(plan, 1.0, 0.0, b, c_sl, r0, rc) == BM_OK);
        const uint8_t *raw = (const uint8_t *)c_sl;
        size_t lo_b = (size_t)r0 * d.n * 2u;
        size_t hi_b = (size_t)(r0 + rc) * d.n * 2u;
        size_t tot_b = (size_t)d.m * d.n * 2u;
        int canary_ok = 1;
        for (size_t i = 0u; i < lo_b; i++) {
            if (raw[i] != 0xA5u) canary_ok = 0;
        }
        for (size_t i = hi_b; i < tot_b; i++) {
            if (raw[i] != 0xA5u) canary_ok = 0;
        }
        CHECK(canary_ok);
        CHECK(memcmp(c_sl + (size_t)r0 * d.n, c_full + (size_t)r0 * d.n,
                     (size_t)rc * d.n * 2u) == 0);
        bm_cpu_sparse_free(plan);
        free(b);
        free(c_full);
        free(c_sl);
        free(rp);
        free(ci);
        free(vals);
    }
}

// Direct parity against Apple Accelerate Sparse BLAS (CSR point & BSR block!)
static void test_cpu_apple_sparse_blas_parity(void)
{
    // 1. FP64 CSR SpMV vs sparse_matrix_vector_product_dense_double
    {
        bm_sparse_desc tpl = {BM_SPARSE_CSR, BM_SPARSE_F64, 128, 128, 1, 0, 1};
        bm_sparse_desc d;
        uint32_t *rp = NULL, *ci = NULL;
        void *vals = NULL;
        make_random_matrix(&tpl, 16, 0, 1, 1101, &d, &rp, &ci, &vals);
        double *x = malloc(d.k * 8u);
        double *y_ours = calloc(d.m, 8u);
        double *y_app = calloc(d.m, 8u);
        fill_rand(x, d.k, BM_SPARSE_F64, 1102, 1.0);
        bm_cpu_sparse *plan = NULL;
        CHECK(bm_cpu_sparse_create(&d, rp, ci, vals, 0u, &plan) == BM_OK);
        CHECK(bm_cpu_sparse_run(plan, 1.75, 0.0, x, y_ours) == BM_OK);

        sparse_matrix_double M = sparse_matrix_create_double(d.m, d.k);
        sparse_index *jb = malloc(d.k * sizeof(sparse_index));
        for (uint32_t r = 0u; r < d.m; r++) {
            uint32_t s = rp[r], e = rp[r + 1u];
            if (e == s) continue;
            for (uint32_t p = s; p < e; p++) jb[p - s] = (sparse_index)ci[p];
            sparse_insert_row_double(M, r, e - s, (const double *)vals + s, jb);
        }
        sparse_commit(M);
        CHECK(sparse_matrix_vector_product_dense_double(
                  CblasNoTrans, 1.75, M, x, 1, y_app, 1) == SPARSE_SUCCESS);
        double maxe = 0.0;
        for (uint32_t r = 0u; r < d.m; r++) {
            double e = fabs(y_ours[r] - y_app[r]);
            if (e > maxe) maxe = e;
        }
        CHECK(maxe < 1e-12);
        sparse_matrix_destroy(M);
        bm_cpu_sparse_free(plan);
        free(jb);
        free(x);
        free(y_ours);
        free(y_app);
        free(rp);
        free(ci);
        free(vals);
    }

    // 2. FP32 BSR 32x32 SpMM vs sparse_matrix_block_create_float
    {
        bm_sparse_desc tpl = {BM_SPARSE_BSR, BM_SPARSE_F32, 96, 128, 72, 0, 32};
        bm_sparse_desc d;
        uint32_t *rp = NULL, *ci = NULL;
        void *vals = NULL;
        make_random_matrix(&tpl, 3, 0, 0, 1111, &d, &rp, &ci, &vals);
        float *B = malloc((size_t)d.k * d.n * 4u);
        float *C_ours = calloc((size_t)d.m * d.n, 4u);
        float *C_app = calloc((size_t)d.m * d.n, 4u);
        fill_rand(B, (size_t)d.k * d.n, BM_SPARSE_F32, 1112, 0.5);
        bm_cpu_sparse *plan = NULL;
        CHECK(bm_cpu_sparse_create(&d, rp, ci, vals, 0u, &plan) == BM_OK);
        CHECK(bm_cpu_sparse_run(plan, 1.25, 0.0, B, C_ours) == BM_OK);

        sparse_matrix_float M =
            sparse_matrix_block_create_float(d.m / 32u, d.k / 32u, 32u, 32u);
        for (uint32_t br = 0u; br < d.m / 32u; br++) {
            for (uint32_t p = rp[br]; p < rp[br + 1u]; p++) {
                sparse_insert_block_float(M, (const float *)vals + (size_t)p * 1024u,
                                          32u, 1u, br, ci[p]);
            }
        }
        sparse_commit(M);
        CHECK(sparse_matrix_product_dense_float(CblasRowMajor, CblasNoTrans,
                                                d.n, 1.25f, M, B, d.n, C_app,
                                                d.n) == SPARSE_SUCCESS);
        double maxe = 0.0;
        for (size_t i = 0u; i < (size_t)d.m * d.n; i++) {
            double e = fabs((double)C_ours[i] - (double)C_app[i]);
            if (e > maxe) maxe = e;
        }
        CHECK(maxe < 1e-4);
        sparse_matrix_destroy(M);
        bm_cpu_sparse_free(plan);
        free(B);
        free(C_ours);
        free(C_app);
        free(rp);
        free(ci);
        free(vals);
    }
}

typedef struct {
    bm_cpu_sparse *plan;
    const void *b;
    const void *ref_c;
    size_t c_bytes;
    int id;
    int ok;
} cpu_tsan_arg;

static void *cpu_tsan_worker(void *arg)
{
    cpu_tsan_arg *a = arg;
    void *c = calloc(1u, a->c_bytes);
    a->ok = 1;
    for (int it = 0; it < 6; it++) {
        if (bm_cpu_sparse_run(a->plan, 1.0, 0.0, a->b, c) != BM_OK) {
            a->ok = 0;
            break;
        }
        if (memcmp(c, a->ref_c, a->c_bytes) != 0) {
            a->ok = 0;
            break;
        }
    }
    free(c);
    return NULL;
}

static void test_cpu_tsan_concurrency(void)
{
    // Share ONE multi-strip SME2 BSR plan across 4 concurrent threads (0 races!)
    bm_sparse_desc tpl = {BM_SPARSE_BSR, BM_SPARSE_F32, 64, 512, 320, 0, 32};
    bm_sparse_desc d;
    uint32_t *rp = NULL, *ci = NULL;
    void *vals = NULL;
    make_random_matrix(&tpl, 6, 0, 0, 1201, &d, &rp, &ci, &vals);
    size_t b_bytes = (size_t)d.k * d.n * 4u;
    size_t c_bytes = (size_t)d.m * d.n * 4u;
    float *b = malloc(b_bytes);
    float *c_ref = calloc(1u, c_bytes);
    fill_rand(b, (size_t)d.k * d.n, BM_SPARSE_F32, 1202, 0.5);
    bm_cpu_sparse *plan = NULL;
    CHECK(bm_cpu_sparse_create(&d, rp, ci, vals, 0u, &plan) == BM_OK);
    CHECK(bm_cpu_sparse_run(plan, 1.0, 0.0, b, c_ref) == BM_OK);

    pthread_t th[4];
    cpu_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (cpu_tsan_arg){plan, b, c_ref, c_bytes, i, 0};
        pthread_create(&th[i], NULL, cpu_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok);
    }
    bm_cpu_sparse_free(plan);
    free(b);
    free(c_ref);
    free(rp);
    free(ci);
    free(vals);
}

// ---------------------------------------------------------------------------
// HW TESTS (Metal GPU + Whole-Machine HETERO + Apple Parity + TSan)
// ---------------------------------------------------------------------------

static void check_gpu_case(id<MTLDevice> dev, id<MTLCommandQueue> q,
                           const bm_sparse_desc *d, const uint32_t *rp,
                           const uint32_t *ci, const void *vals, double alpha,
                           double beta, int nan_c_when_beta0,
                           bm_sparse_mode mode, uint64_t seed,
                           const char *label)
{
    size_t eb = elem_size(d->dtype);
    size_t b_el = (size_t)d->k * d->n;
    size_t c_el = (size_t)d->m * d->n;
    id<MTLBuffer> bb = [dev newBufferWithLength:b_el * eb
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bc = [dev newBufferWithLength:c_el * eb
                                        options:MTLResourceStorageModeShared];
    void *c0 = malloc(c_el * eb);
    double *ref = malloc(c_el * sizeof(double));
    double *abss = malloc(c_el * sizeof(double));
    uint32_t *keff = malloc(c_el * sizeof(uint32_t));
    fill_rand(bb.contents, b_el, d->dtype, seed ^ 0x3333ULL, 0.75);
    if (beta == 0.0 && nan_c_when_beta0) {
        fill_nan(c0, c_el, d->dtype);
    } else {
        fill_rand(c0, c_el, d->dtype, seed ^ 0x4444ULL, 0.5);
    }
    memcpy(bc.contents, c0, c_el * eb);
    ref_sparse(d, rp, ci, vals, alpha, beta, bb.contents, c0, ref, abss, keff);

    bm_gpu_sparse *plan = NULL;
    char msg[256] = "";
    CHECK(bm_gpu_sparse_create((__bridge void *)dev, (__bridge void *)q, d, rp,
                               ci, vals, &plan, msg, sizeof msg) == BM_OK);
    if (plan != NULL) {
        CHECK(bm_gpu_sparse_prepare(plan, mode, msg, sizeof msg) == BM_OK);
        double gpu_ns = -1.0;
        CHECK(bm_gpu_sparse_run(plan, alpha, beta, (__bridge void *)bb,
                                (__bridge void *)bc, mode, &gpu_ns) == BM_OK);
        if (mode == BM_SPARSE_GPU && d->nnz > 0u && alpha != 0.0) {
            CHECK(gpu_ns > 0.0);
        }
        CHECK(verify_strict(d, beta, bc.contents, c0, ref, abss, keff, label));
        bm_gpu_sparse_free(plan);
    }
    free(c0);
    free(ref);
    free(abss);
    free(keff);
}

static void test_hw_fp64_and_private_buffers(id<MTLDevice> dev,
                                             id<MTLCommandQueue> q)
{
    // 1. FP64 rejected on GPU/HETERO/encode, accepted on CPU/AUTO.
    bm_sparse_desc d64 = {BM_SPARSE_CSR, BM_SPARSE_F64, 8, 8, 1, 2, 1};
    uint32_t rp64[9] = {0, 1, 1, 2, 2, 2, 2, 2, 2};
    uint32_t ci64[2] = {0, 7};
    double val64[2] = {2.0, -3.0};
    bm_gpu_sparse *p64 = NULL;
    char msg[128] = "";
    CHECK(bm_gpu_sparse_create((__bridge void *)dev, (__bridge void *)q, &d64,
                               rp64, ci64, val64, &p64, msg,
                               sizeof msg) == BM_OK);
    CHECK(bm_gpu_sparse_prepare(p64, BM_SPARSE_GPU, msg, sizeof msg) ==
          BM_ERR_UNSUPPORTED);
    CHECK(bm_gpu_sparse_prepare(p64, BM_SPARSE_HETERO, msg, sizeof msg) ==
          BM_ERR_UNSUPPORTED);
    CHECK(bm_gpu_sparse_prepare(p64, BM_SPARSE_CPU, msg, sizeof msg) == BM_OK);
    id<MTLBuffer> b64 = [dev newBufferWithLength:64
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> c64 = [dev newBufferWithLength:64
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> priv64 =
        [dev newBufferWithLength:64 options:MTLResourceStorageModePrivate];
    double *bp = b64.contents;
    for (int i = 0; i < 8; i++) bp[i] = (double)(i + 1);
    id<MTLCommandBuffer> cb = [q commandBuffer];
    CHECK(bm_gpu_sparse_encode(p64, (__bridge void *)cb, 1.0, 0.0,
                               (__bridge void *)b64, 0u, (__bridge void *)c64,
                               0u) == BM_ERR_UNSUPPORTED);
    CHECK(bm_gpu_sparse_run(p64, 1.0, 0.0, (__bridge void *)b64,
                            (__bridge void *)c64, BM_SPARSE_GPU,
                            NULL) == BM_ERR_UNSUPPORTED);
    CHECK(bm_gpu_sparse_run(p64, 1.0, 0.0, (__bridge void *)b64,
                            (__bridge void *)c64, BM_SPARSE_HETERO,
                            NULL) == BM_ERR_UNSUPPORTED);
    CHECK(bm_gpu_sparse_run(p64, 1.0, 0.0, (__bridge void *)priv64,
                            (__bridge void *)c64, BM_SPARSE_AUTO,
                            NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_sparse_run(p64, 1.0, 0.0, (__bridge void *)b64,
                            (__bridge void *)c64, BM_SPARSE_AUTO,
                            NULL) == BM_OK);
    double *cp = c64.contents;
    CHECK(fabs(cp[0] - 2.0) < 1e-12 && fabs(cp[2] - (-24.0)) < 1e-12);
    bm_gpu_sparse_free(p64);

    // 2. MTLStorageModePrivate: ACCEPTED on GPU/AUTO, REJECTED on every active
    //    slot for CPU/HETERO!
    bm_sparse_desc tpl = {BM_SPARSE_BSR, BM_SPARSE_F32, 64, 64, 64, 0, 32};
    bm_sparse_desc d;
    uint32_t *rp = NULL, *ci = NULL;
    void *vals = NULL;
    make_random_matrix(&tpl, 2, 0, 0, 2001, &d, &rp, &ci, &vals);
    size_t b_bytes = (size_t)d.k * d.n * 4u;
    size_t c_bytes = (size_t)d.m * d.n * 4u;
    id<MTLBuffer> bs_sh = [dev newBufferWithLength:b_bytes
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> cs_sh = [dev newBufferWithLength:c_bytes
                                           options:MTLResourceStorageModeShared];
    id<MTLBuffer> bs_pr = [dev newBufferWithLength:b_bytes
                                           options:MTLResourceStorageModePrivate];
    id<MTLBuffer> cs_pr = [dev newBufferWithLength:c_bytes
                                           options:MTLResourceStorageModePrivate];
    fill_rand(bs_sh.contents, (size_t)d.k * d.n, BM_SPARSE_F32, 2002, 0.5);

    // Blit shared B -> private B.
    cb = [q commandBuffer];
    id<MTLBlitCommandEncoder> blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:bs_sh sourceOffset:0 toBuffer:bs_pr destinationOffset:0 size:b_bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];

    bm_gpu_sparse *plan = NULL;
    CHECK(bm_gpu_sparse_create((__bridge void *)dev, (__bridge void *)q, &d, rp,
                               ci, vals, &plan, msg, sizeof msg) == BM_OK);
    // Strict rejection on CPU & HETERO across EVERY active slot combination!
    CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)bs_pr,
                            (__bridge void *)cs_sh, BM_SPARSE_CPU,
                            NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)bs_sh,
                            (__bridge void *)cs_pr, BM_SPARSE_CPU,
                            NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)bs_pr,
                            (__bridge void *)cs_pr, BM_SPARSE_CPU,
                            NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)bs_pr,
                            (__bridge void *)cs_sh, BM_SPARSE_HETERO,
                            NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)bs_sh,
                            (__bridge void *)cs_pr, BM_SPARSE_HETERO,
                            NULL) == BM_ERR_ARG);
    CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)bs_pr,
                            (__bridge void *)cs_pr, BM_SPARSE_HETERO,
                            NULL) == BM_ERR_ARG);

    // Private buffers ACCEPTED on GPU & AUTO and match shared output!
    CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)bs_sh,
                            (__bridge void *)cs_sh, BM_SPARSE_GPU,
                            NULL) == BM_OK);
    CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)bs_pr,
                            (__bridge void *)cs_pr, BM_SPARSE_AUTO,
                            NULL) == BM_OK);
    id<MTLBuffer> cs_rb = [dev newBufferWithLength:c_bytes
                                           options:MTLResourceStorageModeShared];
    cb = [q commandBuffer];
    blit = [cb blitCommandEncoder];
    [blit copyFromBuffer:cs_pr sourceOffset:0 toBuffer:cs_rb destinationOffset:0 size:c_bytes];
    [blit endEncoding];
    [cb commit];
    [cb waitUntilCompleted];
    CHECK(memcmp(cs_sh.contents, cs_rb.contents, c_bytes) == 0);

    bm_gpu_sparse_free(plan);
    free(rp);
    free(ci);
    free(vals);
}

// AUTO must route by measured cost, not by size alone: a 262144-row CSR matrix
// at 8 non-zeros per row is 2.5x faster on the CPU engine for SpMV (n == 1) and
// 2.5x faster on the GPU at n == 64, and the same matrix at n == 16 is still the
// CPU's (nnz*n = 3.4e7).
static void test_hw_auto_routing(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    char msg[256] = "";
    bm_sparse_desc tpl = {BM_SPARSE_CSR, BM_SPARSE_F32, 262144, 262144, 1u, 0u, 1u};
    bm_sparse_desc d;
    uint32_t *rp = NULL, *ci = NULL;
    void *vals = NULL;
    make_random_matrix(&tpl, 16, 0, 1, 7001, &d, &rp, &ci, &vals);
    CHECK(d.nnz > 1800000u && d.nnz < 2300000u);

    size_t b_bytes = (size_t)d.k * 4u;
    size_t c_bytes = (size_t)d.m * 4u;
    id<MTLBuffer> b_1 = [dev newBufferWithLength:b_bytes
                                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> c_auto = [dev newBufferWithLength:c_bytes
                                            options:MTLResourceStorageModeShared];
    id<MTLBuffer> c_cpu = [dev newBufferWithLength:c_bytes
                                           options:MTLResourceStorageModeShared];
    fill_rand(b_1.contents, (size_t)d.k, BM_SPARSE_F32, 7002, 0.75);
    fill_rand(c_auto.contents, (size_t)d.m, BM_SPARSE_F32, 7003, 0.5);
    memcpy(c_cpu.contents, c_auto.contents, c_bytes);

    // SpMV: the CPU engine is the measured winner, so AUTO must run it and
    // produce the CPU engine's own output.
    bm_gpu_sparse *plan = NULL;
    CHECK(bm_gpu_sparse_create((__bridge void *)dev, (__bridge void *)q, &d, rp,
                               ci, vals, &plan, msg, sizeof msg) == BM_OK);
    if (plan != NULL) {
        CHECK(bm_gpu_sparse_prepare(plan, BM_SPARSE_AUTO, msg,
                                    sizeof msg) == BM_OK);
        double gpu_ns = -1.0;
        CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)b_1,
                                (__bridge void *)c_auto, BM_SPARSE_AUTO,
                                &gpu_ns) == BM_OK);
        CHECK(gpu_ns == 0.0);
        CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)b_1,
                                (__bridge void *)c_cpu, BM_SPARSE_CPU,
                                NULL) == BM_OK);
        if (gpu_ns == 0.0) {
            CHECK(memcmp(c_auto.contents, c_cpu.contents, c_bytes) == 0);
        }
        bm_gpu_sparse_free(plan);
    }

    // SpMM at n == 16: nnz*n = 3.4e7 is under the GPU's measured crossing, so
    // the CPU engine stays; its output must match the CPU engine exactly.
    bm_sparse_desc d16 = d;
    d16.n = 16u;
    b_bytes = (size_t)d16.k * d16.n * 4u;
    c_bytes = (size_t)d16.m * d16.n * 4u;
    id<MTLBuffer> b_16 = [dev newBufferWithLength:b_bytes
                                          options:MTLResourceStorageModeShared];
    id<MTLBuffer> c16_auto = [dev newBufferWithLength:c_bytes
                                              options:MTLResourceStorageModeShared];
    id<MTLBuffer> c16_cpu = [dev newBufferWithLength:c_bytes
                                             options:MTLResourceStorageModeShared];
    fill_rand(b_16.contents, (size_t)d16.k * d16.n, BM_SPARSE_F32, 7004, 0.75);
    fill_rand(c16_auto.contents, (size_t)d16.m * d16.n, BM_SPARSE_F32, 7005, 0.5);
    memcpy(c16_cpu.contents, c16_auto.contents, c_bytes);
    CHECK((double)d16.nnz * (double)d16.n < 1.0e8);

    plan = NULL;
    CHECK(bm_gpu_sparse_create((__bridge void *)dev, (__bridge void *)q, &d16,
                               rp, ci, vals, &plan, msg, sizeof msg) == BM_OK);
    if (plan != NULL) {
        CHECK(bm_gpu_sparse_prepare(plan, BM_SPARSE_AUTO, msg,
                                    sizeof msg) == BM_OK);
        double gpu_ns = -1.0;
        CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)b_16,
                                (__bridge void *)c16_auto, BM_SPARSE_AUTO,
                                &gpu_ns) == BM_OK);
        CHECK(gpu_ns == 0.0);
        CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)b_16,
                                (__bridge void *)c16_cpu, BM_SPARSE_CPU,
                                NULL) == BM_OK);
        if (gpu_ns == 0.0) {
            CHECK(memcmp(c16_auto.contents, c16_cpu.contents, c_bytes) == 0);
        }
        bm_gpu_sparse_free(plan);
    }
    free(rp);
    free(ci);
    free(vals);

    // SpMM past the crossing: nnz*n = 1.6e8 belongs to the GPU, and its output
    // must satisfy the same strict bound the other GPU cases are held to.
    bm_sparse_desc tp2 = {BM_SPARSE_CSR, BM_SPARSE_F32, 1024, 1024, 256u, 0u, 1u};
    bm_sparse_desc d2;
    rp = NULL; ci = NULL; vals = NULL;
    make_random_matrix(&tp2, 2048, 0, 1, 7101, &d2, &rp, &ci, &vals);
    CHECK((double)d2.nnz * (double)d2.n >= 5.0e7);
    b_bytes = (size_t)d2.k * d2.n * 4u;
    c_bytes = (size_t)d2.m * d2.n * 4u;
    id<MTLBuffer> b2 = [dev newBufferWithLength:b_bytes
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> c2 = [dev newBufferWithLength:c_bytes
                                        options:MTLResourceStorageModeShared];
    fill_rand(b2.contents, (size_t)d2.k * d2.n, BM_SPARSE_F32, 7102, 0.75);
    fill_rand(c2.contents, (size_t)d2.m * d2.n, BM_SPARSE_F32, 7103, 0.5);
    void *c2_0 = malloc(c_bytes);
    memcpy(c2_0, c2.contents, c_bytes);
    double *ref = malloc(c_bytes / 4u * sizeof(double));
    double *abss = malloc(c_bytes / 4u * sizeof(double));
    uint32_t *keff = malloc(c_bytes / 4u * sizeof(uint32_t));
    ref_sparse(&d2, rp, ci, vals, 1.0, 0.0, b2.contents, c2_0, ref, abss, keff);

    plan = NULL;
    CHECK(bm_gpu_sparse_create((__bridge void *)dev, (__bridge void *)q, &d2, rp,
                               ci, vals, &plan, msg, sizeof msg) == BM_OK);
    if (plan != NULL) {
        CHECK(bm_gpu_sparse_prepare(plan, BM_SPARSE_AUTO, msg,
                                    sizeof msg) == BM_OK);
        double gpu_ns = 0.0;
        CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)b2,
                                (__bridge void *)c2, BM_SPARSE_AUTO,
                                &gpu_ns) == BM_OK);
        CHECK(gpu_ns > 0.0);
        CHECK(verify_strict(&d2, 0.0, c2.contents, c2_0, ref, abss, keff,
                            "auto_spmm_gpu"));
        bm_gpu_sparse_free(plan);
    }
    free(c2_0);
    free(ref);
    free(abss);
    free(keff);
    free(rp);
    free(ci);
    free(vals);
}

static void test_hw_encode_offsets_canaries(id<MTLDevice> dev,
                                            id<MTLCommandQueue> q)
{
    size_t offsets[3] = {4u, 16u, 64u};
    bm_sparse_desc specs[] = {
        {BM_SPARSE_CSR, BM_SPARSE_F32, 64, 48, 1, 0, 1},
        {BM_SPARSE_CSR, BM_SPARSE_F32, 32, 32, 128, 0, 1},
        {BM_SPARSE_CSR, BM_SPARSE_F16, 33, 41, 33, 0, 1},
        {BM_SPARSE_BSR, BM_SPARSE_F32, 32, 32, 64, 0, 16},
        {BM_SPARSE_BSR, BM_SPARSE_F16, 64, 64, 64, 0, 32},
        {BM_SPARSE_BSR, BM_SPARSE_F16, 24, 32, 33, 0, 8},
    };
    for (size_t si = 0u; si < sizeof specs / sizeof specs[0]; si++) {
        bm_sparse_desc d;
        uint32_t *rp = NULL, *ci = NULL;
        void *vals = NULL;
        make_random_matrix(&specs[si], 6, 0, 0, 2100 + si, &d, &rp, &ci, &vals);
        size_t eb = elem_size(d.dtype);
        size_t b_bytes = (size_t)d.k * d.n * eb;
        size_t c_bytes = (size_t)d.m * d.n * eb;
        bm_gpu_sparse *plan = NULL;
        char msg[128] = "";
        CHECK(bm_gpu_sparse_create((__bridge void *)dev, (__bridge void *)q, &d,
                                   rp, ci, vals, &plan, msg,
                                   sizeof msg) == BM_OK);

        for (int oi = 0; oi < 3; oi++) {
            size_t off = offsets[oi];
            size_t tail = 64u;
            id<MTLBuffer> bb =
                [dev newBufferWithLength:off + b_bytes + tail
                                 options:MTLResourceStorageModeShared];
            id<MTLBuffer> bc =
                [dev newBufferWithLength:off + c_bytes + tail
                                 options:MTLResourceStorageModeShared];
            memset(bb.contents, 0xA5, bb.length);
            memset(bc.contents, 0xA5, bc.length);
            uint8_t *bp = (uint8_t *)bb.contents + off;
            uint8_t *cp = (uint8_t *)bc.contents + off;
            fill_rand(bp, (size_t)d.k * d.n, d.dtype, 2200 + si * 8 + oi, 0.5);
            fill_nan(cp, (size_t)d.m * d.n, d.dtype);

            double *ref = malloc((size_t)d.m * d.n * sizeof(double));
            double *abss = malloc((size_t)d.m * d.n * sizeof(double));
            uint32_t *keff = malloc((size_t)d.m * d.n * sizeof(uint32_t));
            ref_sparse(&d, rp, ci, vals, 1.0, 0.0, bp, cp, ref, abss, keff);

            id<MTLCommandBuffer> cb = [q commandBuffer];
            CHECK(bm_gpu_sparse_encode(plan, (__bridge void *)cb, 1.0, 0.0,
                                       (__bridge void *)bb, off,
                                       (__bridge void *)bc, off) == BM_OK);
            [cb commit];
            [cb waitUntilCompleted];
            CHECK(cb.status == MTLCommandBufferStatusCompleted);

            // Verify 0xA5 guard canaries before & after C!
            const uint8_t *raw = bc.contents;
            int canary_ok = 1;
            for (size_t i = 0u; i < off; i++) {
                if (raw[i] != 0xA5u) canary_ok = 0;
            }
            for (size_t i = off + c_bytes; i < bc.length; i++) {
                if (raw[i] != 0xA5u) canary_ok = 0;
            }
            CHECK(canary_ok);
            char tag[64];
            snprintf(tag, sizeof tag, "hw_off_s%zu_o%zu", si, off);
            CHECK(verify_strict(&d, 0.0, cp, cp, ref, abss, keff, tag));

            // Reject misaligned offset (2 B) and overlapping same-buffer slice.
            if (oi == 0) {
                id<MTLCommandBuffer> cb2 = [q commandBuffer];
                CHECK(bm_gpu_sparse_encode(plan, (__bridge void *)cb2, 1.0, 0.0,
                                           (__bridge void *)bb, 2u,
                                           (__bridge void *)bc,
                                           0u) == BM_ERR_ARG);
                CHECK(bm_gpu_sparse_encode(plan, (__bridge void *)cb2, 1.0, 0.0,
                                           (__bridge void *)bc, off,
                                           (__bridge void *)bc,
                                           off) == BM_ERR_ARG);
            }
            free(ref);
            free(abss);
            free(keff);
        }
        bm_gpu_sparse_free(plan);
        free(rp);
        free(ci);
        free(vals);
    }
}

static void test_hw_kernels_powerlaw_and_canceling(id<MTLDevice> dev,
                                                   id<MTLCommandQueue> q)
{
    // 1. CSR SpMV + SpMM across FP32 & FP16 (direct, mixed, empty, odd N, aligned N)
    bm_sparse_dtype dts[2] = {BM_SPARSE_F32, BM_SPARSE_F16};
    const char *dn[2] = {"f32", "f16"};
    for (int di = 0; di < 2; di++) {
        bm_sparse_dtype dt = dts[di];
        char tag[96];

        // Empty matrix
        bm_sparse_desc emp = {BM_SPARSE_CSR, dt, 32, 32, 16, 0, 1};
        uint32_t rpe[33] = {0};
        snprintf(tag, sizeof tag, "hw_empty_%s", dn[di]);
        check_gpu_case(dev, q, &emp, rpe, NULL, NULL, 1.0, 0.0, 1,
                       BM_SPARSE_GPU, 3000 + di, tag);

        // Uniform deg=32 (hits spmv_vec_direct fast path!)
        {
            uint32_t m = 256u, k = 256u, deg = 32u;
            uint32_t *rp = calloc(m + 1u, 4u);
            uint32_t *ci = malloc((size_t)m * deg * 4u);
            for (uint32_t r = 0u; r < m; r++) {
                rp[r] = r * deg;
                for (uint32_t j = 0u; j < deg; j++) ci[r * deg + j] = (r + j * 7u) % k;
            }
            rp[m] = m * deg;
            bm_sparse_desc d = {BM_SPARSE_CSR, dt, m, k, 1, m * deg, 1};
            void *vals = malloc(bm_sparse_values_bytes(&d));
            fill_rand(vals, d.nnz, dt, 3010 + di, 0.5);
            snprintf(tag, sizeof tag, "hw_spmv_direct_%s", dn[di]);
            check_gpu_case(dev, q, &d, rp, ci, vals, 1.25, -0.5, 0,
                           BM_SPARSE_GPU, 3020 + di, tag);
            free(rp);
            free(ci);
            free(vals);
        }

        // Extreme power-law hub-row matrix (row 0 = 16,384 nnz, rows 1..4095 = 0..4 nnz)
        {
            uint32_t m = 4096u, k = 16384u;
            uint32_t *rp = calloc((size_t)m + 1u, 4u);
            uint32_t *deg = calloc(m, 4u);
            uint64_t s = 3100ULL + di;
            deg[0] = 16384u;
            uint32_t tot = 16384u;
            for (uint32_t r = 1u; r < m; r++) {
                deg[r] = (uint32_t)(xorshift64(&s) % 5u);
                tot += deg[r];
            }
            uint32_t *ci = malloc((size_t)tot * 4u);
            uint32_t off = 0u;
            for (uint32_t r = 0u; r < m; r++) {
                rp[r] = off;
                if (r == 0u) {
                    for (uint32_t j = 0u; j < 16384u; j++) ci[off + j] = j;
                } else {
                    for (uint32_t j = 0u; j < deg[r]; j++) {
                        ci[off + j] = (uint32_t)(xorshift64(&s) % k);
                    }
                }
                off += deg[r];
            }
            rp[m] = off;
            bm_sparse_desc d_mv = {BM_SPARSE_CSR, dt, m, k, 1, off, 1};
            void *vals = malloc(bm_sparse_values_bytes(&d_mv));
            fill_rand(vals, off, dt, 3110 + di, 0.25);
            snprintf(tag, sizeof tag, "hw_pl_spmv_gpu_%s", dn[di]);
            check_gpu_case(dev, q, &d_mv, rp, ci, vals, 1.0, 0.0, 1,
                           BM_SPARSE_GPU, 3120 + di, tag);
            snprintf(tag, sizeof tag, "hw_pl_spmv_het_%s", dn[di]);
            check_gpu_case(dev, q, &d_mv, rp, ci, vals, 1.0, -0.25, 0,
                           BM_SPARSE_HETERO, 3130 + di, tag);

            bm_sparse_desc d_mm = {BM_SPARSE_CSR, dt, m, k, 64, off, 1};
            snprintf(tag, sizeof tag, "hw_pl_spmm_gpu_%s", dn[di]);
            check_gpu_case(dev, q, &d_mm, rp, ci, vals, 1.0, 0.0, 1,
                           BM_SPARSE_GPU, 3140 + di, tag);
            free(deg);
            free(rp);
            free(ci);
            free(vals);
        }

        // CSR SpMM across BN32 / BN64 / BN128 / BN256 + odd N
        uint32_t csr_ns[] = {3, 33, 64, 128, 256};
        for (size_t ni = 0u; ni < 5u; ni++) {
            bm_sparse_desc tpl = {BM_SPARSE_CSR, dt, 47, 53, csr_ns[ni], 0, 1};
            bm_sparse_desc d;
            uint32_t *rp = NULL, *ci = NULL;
            void *vals = NULL;
            make_random_matrix(&tpl, 14, (ni == 0u), 1, 3200 + di * 16 + ni,
                               &d, &rp, &ci, &vals);
            snprintf(tag, sizeof tag, "hw_csr_spmm_%s_n%u", dn[di], csr_ns[ni]);
            check_gpu_case(dev, q, &d, rp, ci, vals, 1.5, -0.5, 0,
                           BM_SPARSE_GPU, 3250 + ni, tag);
            free(rp);
            free(ci);
            free(vals);
        }

        // BSR 8/16/32 across aligned and ragged N, GPU + HETERO + AUTO
        uint32_t bss[3] = {8u, 16u, 32u};
        uint32_t bsr_ns[] = {1, 17, 32, 33, 64, 65, 128};
        for (int bi = 0; bi < 3; bi++) {
            uint32_t bs = bss[bi];
            for (size_t ni = 0u; ni < sizeof bsr_ns / sizeof bsr_ns[0]; ni++) {
                bm_sparse_desc tpl = {BM_SPARSE_BSR, dt, bs * 6u, bs * 6u,
                                      bsr_ns[ni], 0, bs};
                bm_sparse_desc d;
                uint32_t *rp = NULL, *ci = NULL;
                void *vals = NULL;
                make_random_matrix(&tpl, 3, (ni == 1u), (ni == 0u),
                                   3300 + di * 64 + bi * 16 + ni, &d, &rp, &ci,
                                   &vals);
                snprintf(tag, sizeof tag, "hw_bsr%u_%s_n%u_gpu", bs, dn[di],
                         bsr_ns[ni]);
                check_gpu_case(dev, q, &d, rp, ci, vals, 1.0, 0.0, 1,
                               BM_SPARSE_GPU, 3400 + ni, tag);
                if (ni == 4u || ni == 5u) {
                    snprintf(tag, sizeof tag, "hw_bsr%u_%s_n%u_het", bs, dn[di],
                             bsr_ns[ni]);
                    check_gpu_case(dev, q, &d, rp, ci, vals, 1.25, -0.5, 0,
                                   BM_SPARSE_HETERO, 3450 + ni, tag);
                }
                free(rp);
                free(ci);
                free(vals);
            }
        }
    }

    // 2. GPU & HETERO FP16 canceling-sum trap (BSR 32x32 and CSR SpMV/SpMM!)
    {
        uint32_t bs = 32u, nb = 17u, kk = nb * bs, nn = 64u, mb = 4u;
        uint32_t brp[5] = {0, nb, 2u * nb, 3u * nb, 4u * nb};
        uint32_t *bci = malloc(4u * nb * 4u);
        size_t blk_el = (size_t)bs * bs;
        uint16_t *bvals = calloc(4u * nb * blk_el, 2u);
        for (uint32_t r = 0u; r < mb; r++) {
            for (uint32_t b = 0u; b < nb; b++) {
                uint32_t idx = r * nb + b;
                bci[idx] = b;
                float v = (b < 8u) ? 4.0f
                                   : (b == 8u ? (0.125f / (float)bs) : -4.0f);
                for (size_t e = 0u; e < blk_el; e++) {
                    bvals[(size_t)idx * blk_el + e] = f32_to_f16(v);
                }
            }
        }
        bm_sparse_desc bd = {BM_SPARSE_BSR, BM_SPARSE_F16, mb * bs, kk, nn,
                             mb * nb, bs};
        id<MTLBuffer> bB = [dev newBufferWithLength:(size_t)kk * nn * 2u
                                            options:MTLResourceStorageModeShared];
        id<MTLBuffer> bC = [dev newBufferWithLength:(size_t)mb * bs * nn * 2u
                                            options:MTLResourceStorageModeShared];
        uint16_t *Bp = bB.contents;
        for (size_t i = 0u; i < (size_t)kk * nn; i++) Bp[i] = f32_to_f16(1.0f);
        bm_gpu_sparse *plan = NULL;
        char msg[128] = "";
        CHECK(bm_gpu_sparse_create((__bridge void *)dev, (__bridge void *)q,
                                   &bd, brp, bci, bvals, &plan, msg,
                                   sizeof msg) == BM_OK);
        bm_sparse_mode modes[2] = {BM_SPARSE_GPU, BM_SPARSE_HETERO};
        for (int mi = 0; mi < 2; mi++) {
            fill_nan(bC.contents, (size_t)mb * bs * nn, BM_SPARSE_F16);
            CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)bB,
                                    (__bridge void *)bC, modes[mi],
                                    NULL) == BM_OK);
            uint16_t *Cp = bC.contents;
            for (size_t i = 0u; i < (size_t)mb * bs * nn; i++) {
                if (fabsf(f16_to_f32(Cp[i]) - 0.125f) > 1e-3f) {
                    fprintf(stderr, "hw bsr32 f16 cancel mode=%d fail at %zu: %g\n",
                            mi, i, f16_to_f32(Cp[i]));
                    g_failures++;
                    break;
                }
            }
        }
        bm_gpu_sparse_free(plan);
        free(bci);
        free(bvals);
    }
}

// Direct parity against Apple Accelerate Sparse BLAS AND MPSGraph dense matmul!
static void test_hw_apple_parity(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_sparse_desc tpl = {BM_SPARSE_BSR, BM_SPARSE_F32, 128, 128, 64, 0, 16};
    bm_sparse_desc d;
    uint32_t *rp = NULL, *ci = NULL;
    void *vals = NULL;
    make_random_matrix(&tpl, 3, 0, 0, 4001, &d, &rp, &ci, &vals);

    id<MTLBuffer> bB = [dev newBufferWithLength:(size_t)d.k * d.n * 4u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bC_gpu =
        [dev newBufferWithLength:(size_t)d.m * d.n * 4u
                         options:MTLResourceStorageModeShared];
    id<MTLBuffer> bC_het =
        [dev newBufferWithLength:(size_t)d.m * d.n * 4u
                         options:MTLResourceStorageModeShared];
    fill_rand(bB.contents, (size_t)d.k * d.n, BM_SPARSE_F32, 4002, 0.5);

    bm_gpu_sparse *plan = NULL;
    char msg[128] = "";
    CHECK(bm_gpu_sparse_create((__bridge void *)dev, (__bridge void *)q, &d, rp,
                               ci, vals, &plan, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)bB,
                            (__bridge void *)bC_gpu, BM_SPARSE_GPU,
                            NULL) == BM_OK);
    // Run HETERO 6 times to also exercise adaptive calibration & rebalance!
    for (int it = 0; it < 6; it++) {
        CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)bB,
                                (__bridge void *)bC_het, BM_SPARSE_HETERO,
                                NULL) == BM_OK);
    }

    // 1. Accelerate Sparse BLAS native block matrix
    sparse_matrix_float M =
        sparse_matrix_block_create_float(d.m / 16u, d.k / 16u, 16u, 16u);
    for (uint32_t br = 0u; br < d.m / 16u; br++) {
        for (uint32_t p = rp[br]; p < rp[br + 1u]; p++) {
            sparse_insert_block_float(M, (const float *)vals + (size_t)p * 256u,
                                      16u, 1u, br, ci[p]);
        }
    }
    sparse_commit(M);
    float *c_acc = calloc((size_t)d.m * d.n, 4u);
    CHECK(sparse_matrix_product_dense_float(CblasRowMajor, CblasNoTrans, d.n,
                                            1.0f, M, bB.contents, d.n, c_acc,
                                            d.n) == SPARSE_SUCCESS);
    sparse_matrix_destroy(M);

    // 2. MPSGraph dense matmul on materialized dense A
    id<MTLBuffer> bA_dense =
        [dev newBufferWithLength:(size_t)d.m * d.k * 4u
                         options:MTLResourceStorageModeShared];
    memset(bA_dense.contents, 0, bA_dense.length);
    float *Ad = bA_dense.contents;
    for (uint32_t br = 0u; br < d.m / 16u; br++) {
        for (uint32_t p = rp[br]; p < rp[br + 1u]; p++) {
            const float *blk = (const float *)vals + (size_t)p * 256u;
            for (uint32_t lr = 0u; lr < 16u; lr++) {
                for (uint32_t lk = 0u; lk < 16u; lk++) {
                    Ad[(size_t)(br * 16u + lr) * d.k + ci[p] * 16u + lk] +=
                        blk[(size_t)lr * 16u + lk];
                }
            }
        }
    }
    id<MTLBuffer> bC_mps =
        [dev newBufferWithLength:(size_t)d.m * d.n * 4u
                         options:MTLResourceStorageModeShared];
    MPSGraph *g = [MPSGraph new];
    MPSGraphTensor *tA =
        [g placeholderWithShape:@[ @(d.m), @(d.k) ] dataType:MPSDataTypeFloat32 name:@"A"];
    MPSGraphTensor *tB =
        [g placeholderWithShape:@[ @(d.k), @(d.n) ] dataType:MPSDataTypeFloat32 name:@"B"];
    MPSGraphTensor *tC =
        [g matrixMultiplicationWithPrimaryTensor:tA secondaryTensor:tB name:@"C"];
    MPSGraphTensorData *tdA = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:bA_dense
                    shape:@[ @(d.m), @(d.k) ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdB = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:bB
                    shape:@[ @(d.k), @(d.n) ]
                 dataType:MPSDataTypeFloat32];
    MPSGraphTensorData *tdC = [[MPSGraphTensorData alloc]
        initWithMTLBuffer:bC_mps
                    shape:@[ @(d.m), @(d.n) ]
                 dataType:MPSDataTypeFloat32];
    MPSCommandBuffer *mcb = [MPSCommandBuffer commandBufferFromCommandQueue:q];
    [g encodeToCommandBuffer:mcb
                       feeds:@{tA : tdA, tB : tdB}
             targetOperations:nil
            resultsDictionary:@{tC : tdC}
          executionDescriptor:nil];
    [mcb commit];
    [mcb waitUntilCompleted];

    const float *cg = bC_gpu.contents;
    const float *ch = bC_het.contents;
    const float *cm = bC_mps.contents;
    double max_acc = 0.0, max_mps = 0.0, max_het = 0.0;
    for (size_t i = 0u; i < (size_t)d.m * d.n; i++) {
        double e1 = fabs((double)cg[i] - (double)c_acc[i]);
        double e2 = fabs((double)cg[i] - (double)cm[i]);
        double e3 = fabs((double)ch[i] - (double)cm[i]);
        if (e1 > max_acc) max_acc = e1;
        if (e2 > max_mps) max_mps = e2;
        if (e3 > max_het) max_het = e3;
    }
    CHECK(max_acc < 1e-4);
    CHECK(max_mps < 1e-4);
    CHECK(max_het < 1e-4);

    bm_gpu_sparse_free(plan);
    free(c_acc);
    free(rp);
    free(ci);
    free(vals);
}

typedef struct {
    bm_gpu_sparse *plan;
    id<MTLDevice> dev;
    id<MTLBuffer> bB;
    const float *ref;
    size_t c_elems;
    bm_sparse_mode mode;
    int ok;
} hw_tsan_arg;

static void *hw_tsan_worker(void *varg)
{
    hw_tsan_arg *a = varg;
    @autoreleasepool {
        id<MTLBuffer> bC =
            [a->dev newBufferWithLength:a->c_elems * 4u
                                options:MTLResourceStorageModeShared];
        a->ok = 1;
        for (int it = 0; it < 8; it++) {
            if (bm_gpu_sparse_run(a->plan, 1.0, 0.0, (__bridge void *)a->bB,
                                  (__bridge void *)bC, a->mode, NULL) != BM_OK) {
                a->ok = 0;
                break;
            }
            const float *got = bC.contents;
            for (size_t i = 0u; i < a->c_elems; i++) {
                if (fabsf(got[i] - a->ref[i]) > 1e-4f) {
                    a->ok = 0;
                    break;
                }
            }
            if (!a->ok) break;
        }
    }
    return NULL;
}

static void test_hw_tsan_concurrency(id<MTLDevice> dev, id<MTLCommandQueue> q)
{
    bm_sparse_desc tpl = {BM_SPARSE_BSR, BM_SPARSE_F32, 128, 128, 64, 0, 32};
    bm_sparse_desc d;
    uint32_t *rp = NULL, *ci = NULL;
    void *vals = NULL;
    make_random_matrix(&tpl, 3, 0, 0, 5001, &d, &rp, &ci, &vals);
    id<MTLBuffer> bB = [dev newBufferWithLength:(size_t)d.k * d.n * 4u
                                        options:MTLResourceStorageModeShared];
    id<MTLBuffer> bC_ref =
        [dev newBufferWithLength:(size_t)d.m * d.n * 4u
                         options:MTLResourceStorageModeShared];
    fill_rand(bB.contents, (size_t)d.k * d.n, BM_SPARSE_F32, 5002, 0.5);

    bm_gpu_sparse *plan = NULL;
    char msg[128] = "";
    CHECK(bm_gpu_sparse_create((__bridge void *)dev, (__bridge void *)q, &d, rp,
                               ci, vals, &plan, msg, sizeof msg) == BM_OK);
    CHECK(bm_gpu_sparse_run(plan, 1.0, 0.0, (__bridge void *)bB,
                            (__bridge void *)bC_ref, BM_SPARSE_GPU,
                            NULL) == BM_OK);

    bm_sparse_mode modes[4] = {BM_SPARSE_GPU, BM_SPARSE_CPU, BM_SPARSE_HETERO,
                               BM_SPARSE_AUTO};
    pthread_t th[4];
    hw_tsan_arg args[4];
    for (int i = 0; i < 4; i++) {
        args[i] = (hw_tsan_arg){plan, dev, bB, bC_ref.contents,
                                (size_t)d.m * d.n, modes[i], 0};
        pthread_create(&th[i], NULL, hw_tsan_worker, &args[i]);
    }
    for (int i = 0; i < 4; i++) {
        pthread_join(th[i], NULL);
        CHECK(args[i].ok);
    }
    bm_gpu_sparse_free(plan);
    free(rp);
    free(ci);
    free(vals);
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
                test_hw_fp64_and_private_buffers(dev, q);
                test_hw_auto_routing(dev, q);
                test_hw_encode_offsets_canaries(dev, q);
                test_hw_kernels_powerlaw_and_canceling(dev, q);
                test_hw_apple_parity(dev, q);
                test_hw_tsan_concurrency(dev, q);
            }
        } else {
            test_validation();
            test_cpu_csr_and_adversarial();
            test_cpu_f16_canceling_trap();
            test_cpu_bsr_all();
            test_cpu_row_slice_canaries();
            test_cpu_apple_sparse_blas_parity();
            test_cpu_tsan_concurrency();
        }
    }
    if (g_failures != 0) {
        fprintf(stderr, "%d check(s) failed\n", g_failures);
        return EXIT_FAILURE;
    }
    return EXIT_SUCCESS;
}
